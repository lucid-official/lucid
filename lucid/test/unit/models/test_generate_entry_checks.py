"""The entry checks of ``generate`` (LCD-1252), shared by every text family.

A prompt that already fills ``max_length`` is an error, not a silent no-op; a static
cache accepts every length the dynamic one does, because the last token generated is
never fed back; and the source, its mask and the prompt are checked before any work.
"""

from collections.abc import Callable

import pytest

import lucid
from lucid.models import create_model
from lucid.models._base import PretrainedModel
from lucid.peft import PromptTuningConfig, get_peft_model
from lucid.test._default_device import metal_available

_V = 23
_TINY: dict[str, object] = dict(
    vocab_size=_V,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    max_position_embeddings=24,
    pad_token_id=0,
    eos_token_id=None,
)
_EXTRA: dict[str, dict[str, object]] = {
    "gpt_lm": dict(bos_token_id=1),
    "gpt2_small_lm": dict(bos_token_id=1),
    "t5_small_seq2seq": dict(num_decoder_layers=1, head_dim=8),
    # The default start token is the pad id, whose zero embedding gives all-zero logits.
    "transformer_base_seq2seq": dict(num_decoder_layers=1, bos_token_id=1),
}
_CAUSAL = ["gpt_lm", "gpt2_small_lm"]
_SEQ2SEQ = ["t5_small_seq2seq", "transformer_base_seq2seq"]
_MODELS = _CAUSAL + _SEQ2SEQ
_CACHES = ["dynamic", "static", "compiled"]
_DEVICES = [
    "cpu",
    pytest.param("metal", marks=pytest.mark.skipif(not metal_available(), reason="needs Metal")),
]


def _build(name: str, device: str = "cpu", **overrides: object) -> PretrainedModel:
    lucid.manual_seed(1)
    model = create_model(name, **{**_TINY, **_EXTRA[name], **overrides})
    return model.eval().to(device)


def _ones(shape: tuple[int, int], device: str = "cpu") -> lucid.Tensor:
    return lucid.ones(shape, dtype=lucid.int64, device=device)


@pytest.mark.parametrize("name", _CAUSAL)
def test_a_prompt_at_or_past_max_length_is_refused(name: str) -> None:
    model = _build(name)
    for length, cap in ((21, 20), (20, 20), (3, 2)):
        with pytest.raises(ValueError, match=f"length of input_ids is {length}, but max_length"):
            model.generate(_ones((1, length)), max_length=cap)
    assert tuple(model.generate(_ones((1, 19))).shape) == (1, 20)


@pytest.mark.parametrize("name", _SEQ2SEQ)
def test_a_seq2seq_max_length_that_is_the_start_token_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="length of decoder_input_ids is 1, but max_length"):
        _build(name).generate(_ones((1, 3)), max_length=1)


@pytest.mark.parametrize("name", _CAUSAL)
def test_no_new_tokens_returns_the_prompt(name: str) -> None:
    prompt = _ones((2, 30))
    out = _build(name).generate(prompt, max_new_tokens=0)
    assert out.tolist() == prompt.tolist()


@pytest.mark.parametrize("name", _SEQ2SEQ)
def test_no_new_tokens_returns_the_start_token(name: str) -> None:
    assert tuple(_build(name).generate(_ones((2, 3)), max_new_tokens=0).shape) == (2, 1)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("cache", _CACHES)
@pytest.mark.parametrize("name", _CAUSAL)
def test_every_cache_fills_the_position_table(name: str, cache: str, device: str) -> None:
    # 20 prompt tokens and 5 new ones feed 24 positions: the last token is never fed.
    model = _build(name, device)
    prompt = _ones((1, 20), device)
    dynamic = model.generate(prompt, max_new_tokens=5, repetition_penalty=50.0).tolist()
    got = model.generate(
        prompt, max_new_tokens=5, repetition_penalty=50.0, cache_implementation=cache
    )
    assert got.tolist() == dynamic
    with pytest.raises((ValueError, IndexError)):
        model.generate(prompt, max_new_tokens=6, cache_implementation=cache)


@pytest.mark.parametrize("cache", ["static", "compiled"])
@pytest.mark.parametrize("name", _MODELS)
def test_max_cache_len_holds_what_is_fed_and_no_less(name: str, cache: str) -> None:
    model = _build(name)
    source = _ones((1, 4))
    # Causal: 4 + 6 - 1 = 9 positions.  Seq2seq: the start token + 6 - 1 = 6.
    fed = 9 if name in _CAUSAL else 6
    kwargs = dict(max_new_tokens=6, cache_implementation=cache, repetition_penalty=50.0)
    out = model.generate(source, max_cache_len=fed, **kwargs)
    dynamic = model.generate(source, max_new_tokens=6, repetition_penalty=50.0)
    assert out.tolist() == dynamic.tolist()
    with pytest.raises(ValueError, match="max_cache_len"):
        model.generate(source, max_cache_len=fed - 1, **kwargs)


@pytest.mark.parametrize("name", _CAUSAL)
def test_a_compiled_buffer_larger_than_the_position_table_is_clamped(name: str) -> None:
    model = _build(name)
    out = model.generate(
        _ones((1, 3)), max_new_tokens=4, cache_implementation="compiled", max_cache_len=40
    )
    assert tuple(out.shape) == (1, 7)


@pytest.mark.parametrize("cache", ["static", "compiled"])
def test_a_transformer_static_cache_stays_within_the_position_table(cache: str) -> None:
    model = _build("transformer_base_seq2seq", max_position_embeddings=8)
    source = _ones((1, 3))
    assert tuple(model.generate(source, max_length=9, cache_implementation=cache).shape) == (1, 9)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model.generate(source, max_length=10, cache_implementation=cache)


@pytest.mark.parametrize("cache", ["static", "compiled"])
def test_t5_static_caches_run_past_max_position_embeddings_as_dynamic_does(cache: str) -> None:
    model = _build("t5_small_seq2seq", max_position_embeddings=8)
    source = _ones((1, 3))
    dynamic = model.generate(source, max_length=12).tolist()
    assert model.generate(source, max_length=12, cache_implementation=cache).tolist() == dynamic


def test_prompt_tuning_with_one_virtual_token_keeps_its_static_slot() -> None:
    lucid.manual_seed(1)
    model = get_peft_model(
        _build("gpt2_small_lm"), PromptTuningConfig(num_virtual_tokens=1, task_type="CAUSAL_LM")
    ).eval()
    prompt = _ones((1, 4))
    dynamic = model.generate(input_ids=prompt, max_new_tokens=5)
    static = model.generate(input_ids=prompt, max_new_tokens=5, cache_implementation="static")
    assert static.tolist() == dynamic.tolist()


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: _ones((1, 3))[0], ValueError, "must be 2-D"),
        (lambda: lucid.ones((1, 1, 3), dtype=lucid.int64), ValueError, "must be 2-D"),
        (lambda: lucid.ones((2, 0), dtype=lucid.int64), ValueError, "is empty"),
        (lambda: lucid.ones((1, 3)), TypeError, "integer token ids"),
        (lambda: _ones((1, 3)) > 0, TypeError, "integer token ids"),
        (lambda: [[1, 2]], TypeError, "must be a Tensor"),
    ],
    ids=["1-d", "3-d", "empty", "float", "bool", "list"],
)
@pytest.mark.parametrize("name", _MODELS)
def test_a_prompt_that_is_no_batch_of_ids_is_refused(
    name: str, make: Callable[[], object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _build(name).generate(make(), max_new_tokens=2)


@pytest.mark.parametrize("name", _MODELS)
def test_a_mask_of_the_wrong_shape_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="attention_mask must have the shape of input_ids"):
        _build(name).generate(_ones((1, 3)), attention_mask=_ones((1, 5)), max_new_tokens=2)


@pytest.mark.parametrize("name", _SEQ2SEQ)
def test_an_empty_batch_of_sources_still_has_an_empty_result(name: str) -> None:
    out = _build(name).generate(_ones((0, 3)), max_new_tokens=2)
    assert int(out.shape[0]) == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_a_pre_broadcast_source_mask_reads_as_its_2d_form(device: str) -> None:
    # T5 reads masks through ``extended_attention_mask``; the Transformer's encoder
    # takes 2-D key padding only and says so itself.
    model = _build("t5_small_seq2seq", device)
    source = lucid.tensor([[3, 5, 7, 9]], dtype=lucid.int64, device=device)
    mask = lucid.tensor([[1, 1, 1, 0]], dtype=lucid.int64, device=device)
    kwargs = dict(max_new_tokens=6, repetition_penalty=50.0)
    flat = model.generate(source, attention_mask=mask, **kwargs)
    broad = model.generate(source, attention_mask=mask.reshape(1, 1, 1, 4), **kwargs)
    assert broad.tolist() == flat.tolist()
