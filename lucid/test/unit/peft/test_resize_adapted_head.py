"""``resize_token_embeddings`` follows an adapted output head, or refuses first (LCD-1255).

A LoRA layer and ``modules_to_save`` hold linears as wide as the vocabulary; a resize
widens them with the table.  A wrapper that cannot say which of its parts follow the
vocabulary is refused before anything changes.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import PretrainedModel, create_model
from lucid.peft import IA3Config, LoraConfig, PeftConfig, PeftModel, get_peft_model

_TINY = dict(
    vocab_size=60,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
)
_HOSTS = {
    "gpt": ("gpt_lm", "lm_head", "CAUSAL_LM"),
    "gpt2": ("gpt2_small_lm", "lm_head", "CAUSAL_LM"),
    "t5": ("t5_small_seq2seq", "lm_head", "SEQ_2_SEQ_LM"),
    "bert": ("bert_base_mlm", "decoder", None),
}
_WRAPPERS = ("lora", "saved")
_NEW_SIZE = 80


def _model(family: str, tied: bool) -> tuple[PretrainedModel, str, str | None]:
    name, head, task = _HOSTS[family]
    sizes: dict[str, object] = dict(_TINY, tie_word_embeddings=tied)
    if family == "t5":
        sizes.update(num_decoder_layers=1, head_dim=8, eos_token_id=1, pad_token_id=0)
    else:
        sizes["max_position_embeddings"] = 32
    if family == "gpt2":
        sizes.update(bos_token_id=1, eos_token_id=1)
    lucid.manual_seed(0)
    return create_model(name, **sizes), head, task


def _config(wrapper: str, head: str, task: str | None, **extra: object) -> PeftConfig:
    if wrapper == "lora":
        return LoraConfig(r=2, target_modules=[head], task_type=task, **extra)
    # A second layer for LoRA to adapt, so there is an adapter besides the saved head.
    target = "q" if task == "SEQ_2_SEQ_LM" else "query" if task is None else "c_attn"
    return LoraConfig(
        r=2, target_modules=[target], modules_to_save=[head], task_type=task, **extra
    )


def _shake(peft: PeftModel) -> None:
    for name, param in peft.named_parameters():
        if "lora_" in name or "modules_to_save" in name:
            param.data = lucid.randn(param.shape, device=param.device.type) * 0.1


def _adapted(family: str, tied: bool, wrapper: str, device: str) -> PeftModel:
    model, head, task = _model(family, tied)
    peft = get_peft_model(model, _config(wrapper, head, task))
    _shake(peft)
    return peft.eval().to(device)


def _logits(model: nn.Module, ids: list[int], device: str) -> lucid.Tensor:
    tokens = lucid.tensor([ids], dtype=lucid.int64, device=device)
    if _is_seq2seq(model):
        return model(input_ids=tokens, decoder_input_ids=tokens).logits
    return model(input_ids=tokens).logits


def _is_seq2seq(model: nn.Module) -> bool:
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    return type(base).__name__.startswith("T5")


def _state(model: nn.Module) -> dict[str, tuple[int, ...]]:
    return {key: tuple(value.shape) for key, value in model.state_dict().items()}


@pytest.mark.filterwarnings("ignore:modules_to_save")
@pytest.mark.parametrize("wrapper", _WRAPPERS)
@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("family", sorted(_HOSTS))
class TestTheAdaptedHeadFollows:
    def test_the_old_rows_stay_and_the_new_ones_score(
        self, family: str, tied: bool, wrapper: str, device: str
    ) -> None:
        peft = _adapted(family, tied, wrapper, device)
        before = _logits(peft, [2, 3, 4], device)
        parameters = len(list(peft.parameters()))
        peft.resize_token_embeddings(_NEW_SIZE)
        after = _logits(peft, [2, 3, 4], device)
        assert peft.config.vocab_size == _NEW_SIZE
        assert after.shape[-1] == _NEW_SIZE
        assert len(list(peft.parameters())) == parameters  # the tie held
        assert lucid.allclose(after[..., : before.shape[-1]], before, atol=1e-4)
        assert _logits(peft, [2, 79], device).shape[-1] == _NEW_SIZE

    def test_the_adapter_file_loads_into_a_resized_base(
        self, family: str, tied: bool, wrapper: str, device: str, tmp_path: Path
    ) -> None:
        peft = _adapted(family, tied, wrapper, device)
        peft.resize_token_embeddings(_NEW_SIZE)
        expected = _logits(peft, [2, 3, 4], device)[..., :60]
        peft.save_pretrained(str(tmp_path))
        base = _model(family, tied)[0]
        base.resize_token_embeddings(_NEW_SIZE)
        loaded = PeftModel.from_pretrained(base.eval().to(device), str(tmp_path)).to(device)
        assert lucid.allclose(_logits(loaded, [2, 3, 4], device)[..., :60], expected, atol=1e-4)

    def test_a_merge_keeps_the_answer(
        self, family: str, tied: bool, wrapper: str, device: str, tmp_path: Path
    ) -> None:
        if tied:
            pytest.skip("a merged head cannot keep the tie, which merge_and_unload refuses")
        peft = _adapted(family, tied, wrapper, device)
        peft.resize_token_embeddings(_NEW_SIZE)
        expected = _logits(peft, [2, 3, 79], device)
        merged = peft.merge_and_unload()
        assert lucid.allclose(_logits(merged, [2, 3, 79], device), expected, atol=1e-4)
        merged.save_pretrained(str(tmp_path))
        loaded = type(merged).from_pretrained(str(tmp_path)).eval().to(device)
        assert lucid.allclose(_logits(loaded, [2, 3, 79], device), expected, atol=1e-4)


@pytest.mark.parametrize("tied", [True, False])
def test_every_adapter_is_resized(tied: bool) -> None:
    peft = _adapted("gpt", tied, "lora", "cpu")
    peft.add_adapter("other", _config("lora", "lm_head", "CAUSAL_LM"))
    peft.resize_token_embeddings(_NEW_SIZE)
    peft.set_adapter("other")
    assert _logits(peft, [2, 79], "cpu").shape[-1] == _NEW_SIZE


def test_set_input_embeddings_brings_a_tied_adapted_head_along() -> None:
    for wrapper in _WRAPPERS:
        peft = _adapted("gpt", True, wrapper, "cpu")
        peft.set_input_embeddings(nn.Embedding(_NEW_SIZE, 16))
        assert _logits(peft, [2, 79], "cpu").shape[-1] == _NEW_SIZE, wrapper


def _refusing(kind: str, tied: bool) -> PeftModel:
    model = _model("bert", tied)[0]
    if kind == "dora":
        config: PeftConfig = LoraConfig(r=2, target_modules=["decoder"], use_dora=True)
    elif kind == "ia3":
        config = IA3Config(target_modules=["decoder"], feedforward_modules=["decoder"])
    elif kind == "merged":
        config = LoraConfig(r=2, target_modules=["decoder"])
    else:  # a module above the head is trained in full
        config = LoraConfig(r=2, target_modules=["query"], modules_to_save=["cls"])
    peft = get_peft_model(model, config).eval()
    if kind == "merged":
        peft.merge_adapter()
    return peft


def _refused(peft: PeftModel, call: Callable[[], object]) -> None:
    """``call`` raises and leaves the model as it was."""
    before = _state(peft)
    table = peft.get_input_embeddings()
    logits = _logits(peft, [2, 3], "cpu")
    with pytest.raises(NotImplementedError):
        call()
    assert _state(peft) == before
    assert peft.get_input_embeddings() is table
    assert peft.config.vocab_size == 60
    assert lucid.allclose(_logits(peft, [2, 3], "cpu"), logits, atol=0.0, equal_nan=True)


@pytest.mark.filterwarnings("ignore:modules_to_save")
@pytest.mark.parametrize("kind", ["dora", "ia3", "merged", "subtree"])
def test_a_resize_of_a_head_that_cannot_follow_is_refused(kind: str) -> None:
    peft = _refusing(kind, tied=False)
    _refused(peft, lambda: peft.resize_token_embeddings(_NEW_SIZE))


# A merged head cannot be tied: the merge would write the input table.
@pytest.mark.filterwarnings("ignore:modules_to_save")
@pytest.mark.parametrize("kind", ["dora", "ia3", "subtree"])
def test_a_tied_head_that_cannot_follow_refuses_a_new_table_too(kind: str) -> None:
    peft = _refusing(kind, tied=True)
    _refused(peft, lambda: peft.resize_token_embeddings(_NEW_SIZE))
    _refused(peft, lambda: peft.set_input_embeddings(nn.Embedding(_NEW_SIZE, 16)))
