"""``generate`` under a prompt-learning adapter gives one answer whatever cache it runs with.

The virtual tokens are rows of the key/value cache and take positions ahead of the
prompt's (LCD-1253), so the sites that add them say how many, and ``generate`` sizes
the static buffer, numbers the compiled step and checks the position table with that
count.  ``use_cache=False`` re-reads the whole sequence each step and is the answer the
caches have to match.
"""

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import (
    LoraConfig,
    MultitaskPromptTuningConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptLearningConfig,
    PromptTuningConfig,
    get_peft_model,
)

_CACHES = ("dynamic", "static", "compiled")
_METHODS = ("prompt", "p-tuning", "prefix", "multitask")
_PROMPT = [[3, 5, 7, 2], [1, 9, 4, 6]]
_NEW = 6
_TINY = dict(
    vocab_size=23,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    eos_token_id=None,
    pad_token_id=0,
)


def _host(family: str, positions: int = 32) -> tuple[nn.Module, str]:
    """A tiny decoder of ``family`` and the task its adapter is for."""
    if family == "t5":
        model = create_model(
            "t5_small_seq2seq", num_decoder_layers=1, head_dim=8, decoder_start_token_id=0, **_TINY
        )
        return model, "SEQ_2_SEQ_LM"
    name = "gpt_lm" if family == "gpt" else "gpt2_small_lm"
    model = create_model(name, max_position_embeddings=positions, bos_token_id=1, **_TINY)
    return model, "CAUSAL_LM"


def _config(method: str, virtual: int, task: str) -> PromptLearningConfig:
    sizes = {"num_virtual_tokens": virtual, "task_type": task}
    if method == "prompt":
        return PromptTuningConfig(**sizes)
    if method == "p-tuning":
        return PromptEncoderConfig(encoder_hidden_size=8, **sizes)
    if method == "prefix":
        return PrefixTuningConfig(**sizes)
    return MultitaskPromptTuningConfig(num_tasks=1, num_ranks=1, **sizes)


def _adapted(
    family: str, method: str, virtual: int, device: str = "cpu", positions: int = 32
) -> PeftModel:
    lucid.manual_seed(virtual)
    model, task = _host(family, positions)
    peft = get_peft_model(model, _config(method, virtual, task))
    _shake(peft)
    return peft.eval().to(device)


def _shake(peft: PeftModel) -> None:
    """Give the trainable prompt weights large enough to move the argmax."""
    for param in peft.parameters():
        if param.requires_grad:
            param.data = lucid.randn(param.shape, device=param.device.type) * 2


def _ids(device: str, rows: list[list[int]] = _PROMPT) -> lucid.Tensor:
    return lucid.tensor(rows, dtype=lucid.int64, device=device)


def _generate(peft: nn.Module, device: str, method: str = "prompt", **kwargs: object) -> list[int]:
    kwargs.setdefault("max_new_tokens", _NEW)
    if method == "multitask":
        kwargs["task_ids"] = _ids(device, [[0, 0]])[0]
    return peft.generate(input_ids=_ids(device), **kwargs).tolist()


@pytest.mark.parametrize("virtual", [1, 2, 4])
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("family", ["gpt", "gpt2", "t5"])
@pytest.mark.parametrize("padded", [False, True])
def test_every_cache_gives_the_uncached_tokens(
    family: str, method: str, virtual: int, padded: bool, device: str
) -> None:
    peft = _adapted(family, method, virtual, device)
    kwargs: dict[str, object] = {}
    if padded:
        kwargs["attention_mask"] = _ids(device, [[1, 1, 1, 1], [0, 1, 1, 1]])
    expected = _generate(peft, device, method, use_cache=False, **kwargs)
    # A causal model refuses a padding mask with the compiled step.
    caches = _CACHES[:2] if padded and family != "t5" else _CACHES
    for cache in caches:
        got = _generate(peft, device, method, cache_implementation=cache, **kwargs)
        assert got == expected, cache


@pytest.mark.parametrize("family", ["gpt", "gpt2", "t5"])
def test_the_count_follows_the_adapter_in_use(family: str, device: str) -> None:
    # A decoder's cache holds a prefix, not the prompt rows its encoder reads.
    method = "prefix" if family == "t5" else "prompt"
    peft = _adapted(family, method, 1, device)
    task = peft.peft_config["default"].task_type
    peft.add_adapter("long", _config(method, 4, str(task)))
    peft.set_adapter("long")
    _shake(peft)

    def check() -> None:
        expected = _generate(peft, device, use_cache=False)
        for cache in _CACHES:
            assert _generate(peft, device, cache_implementation=cache) == expected, cache

    for name in ("default", "long", "default"):
        peft.set_adapter(name)
        check()
    with peft.disable_adapter():
        check()
    check()


@pytest.mark.parametrize("method", ["prompt", "prefix"])
@pytest.mark.parametrize("family", ["gpt", "gpt2"])
def test_the_virtual_tokens_count_against_the_position_table(family: str, method: str) -> None:
    virtual = 3
    fed = len(_PROMPT[0]) + _NEW - 1
    peft = _adapted(family, method, virtual, positions=virtual + fed)
    expected = _generate(peft, "cpu", use_cache=False)
    for cache in _CACHES:
        assert _generate(peft, "cpu", cache_implementation=cache) == expected, cache
        with pytest.raises(ValueError, match="max_position_embeddings"):
            _generate(peft, "cpu", cache_implementation=cache, max_new_tokens=_NEW + 1)


@pytest.mark.parametrize("method", ["prompt", "prefix"])
@pytest.mark.parametrize("family", ["gpt2", "t5"])
def test_max_cache_len_counts_the_sequence_only(family: str, method: str) -> None:
    peft = _adapted(family, method, 4)
    # A causal model is fed its prompt and all but the last new token; a decoder its start token on.
    fed = _NEW if family == "t5" else len(_PROMPT[0]) + _NEW - 1
    new = {"max_new_tokens": _NEW}
    expected = _generate(peft, "cpu", use_cache=False, **new)
    for cache in ("static", "compiled"):
        got = _generate(peft, "cpu", cache_implementation=cache, max_cache_len=fed + 1, **new)
        assert got == expected, cache
        with pytest.raises(ValueError, match="max_cache_len"):
            _generate(peft, "cpu", cache_implementation=cache, max_cache_len=fed - 2, **new)


def test_an_adapter_that_adds_no_rows_leaves_the_cache_alone() -> None:
    lucid.manual_seed(0)
    model, task = _host("gpt2", positions=len(_PROMPT[0]) + _NEW - 1)
    peft = get_peft_model(model, LoraConfig(r=2, task_type=task)).eval()
    expected = _generate(peft, "cpu", use_cache=False)
    for cache in _CACHES:
        assert _generate(peft, "cpu", cache_implementation=cache) == expected, cache

