"""A hidden position stays hidden however large the scores are (LCD-1251).

The zoo hid positions with ``-1e4`` added to the scores, so once the visible
scores fell below about that, a hidden key won the softmax.  Each family is
run with its query and key weights scaled far up, where that shows: a padded
or future token must change nothing, and every decoding path must agree.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid.models._utils._attention_mask import attention_bias
from lucid.models._utils._text import extended_attention_mask
from lucid.models.text.bert._config import BERTConfig
from lucid.models.text.bert._model import BERTForCausalLM, BERTForMaskedLM
from lucid.models.text.gpt._config import GPTConfig
from lucid.models.text.gpt._model import GPTLMHeadModel
from lucid.models.text.gpt2._config import GPT2Config
from lucid.models.text.gpt2._model import GPT2LMHeadModel
from lucid.models.text.roformer._config import RoFormerConfig
from lucid.models.text.roformer._model import RoFormerForMaskedLM
from lucid.models.text.t5._config import T5Config
from lucid.models.text.t5._model import T5ForSeq2SeqLM
from lucid.models.text.transformer._config import TransformerConfig
from lucid.models.text.transformer._model import TransformerForSeq2SeqLM
from lucid.test._helpers.compare import assert_close
from lucid.test._helpers.special_tokens import NO_SPECIAL_TOKENS

#: Query and key weights this many times their initial size put the raw
#: scores far past the old constant.
_SHARPNESS = 1000.0

#: The names the query and key projections go by across the families.
_SCORING = ("c_attn.weight", "query.weight", "key.weight", "q_proj", "k_proj", ".q.weight",
            ".k.weight", "in_proj_weight")  # fmt: skip

_DTYPES = [lucid.float32, lucid.float16, lucid.bfloat16]
_SMALL = dict(
    vocab_size=40, hidden_size=32, num_attention_heads=2, num_hidden_layers=2, intermediate_size=64
)


def _sharpen(model: nn.Module, device: str, dtype: lucid.dtype) -> nn.Module:
    model = model.to(device).eval()
    scaled = 0
    with lucid.no_grad():
        for name, parameter in model.named_parameters():
            if any(part in name for part in _SCORING):
                parameter.mul_(_SHARPNESS)
                scaled += 1
    assert scaled, "no query/key weight found: the test would prove nothing"
    return model.to(dtype)


def _gpt() -> nn.Module:
    return GPTLMHeadModel(GPTConfig(**_SMALL, max_position_embeddings=32))


def _gpt2() -> nn.Module:
    return GPT2LMHeadModel(GPT2Config(**_SMALL, max_position_embeddings=32, **NO_SPECIAL_TOKENS))


def _bert_causal() -> nn.Module:
    return BERTForCausalLM(BERTConfig(**_SMALL, max_position_embeddings=32))


def _bert_mlm() -> nn.Module:
    return BERTForMaskedLM(BERTConfig(**_SMALL, max_position_embeddings=32))


def _roformer() -> nn.Module:
    return RoFormerForMaskedLM(RoFormerConfig(**_SMALL, max_position_embeddings=32))


def _t5() -> nn.Module:
    config = T5Config(**_SMALL, head_dim=16, num_decoder_layers=2)
    return T5ForSeq2SeqLM(config)


def _transformer() -> nn.Module:
    config = TransformerConfig(**_SMALL, num_decoder_layers=2, max_position_embeddings=32)
    return TransformerForSeq2SeqLM(config)


_CAUSAL = [pytest.param(_gpt, id="gpt"), pytest.param(_gpt2, id="gpt2"),
           pytest.param(_bert_causal, id="bert_causal")]  # fmt: skip
_ENCODERS = [pytest.param(_bert_mlm, id="bert"), pytest.param(_roformer, id="roformer")]
_SEQ2SEQ = [pytest.param(_t5, id="t5"), pytest.param(_transformer, id="transformer")]

_ROW = [5, 7, 9, 3, 4, 11]


def _tokens(row: list[int], device: str) -> lucid.Tensor:
    return lucid.tensor([row], device=device).long()


def _close(left: lucid.Tensor, right: lucid.Tensor, dtype: lucid.dtype) -> None:
    atol = 1e-5 if dtype == lucid.float32 else 2e-2
    assert_close(left.to(lucid.float32), right.to(lucid.float32), atol=atol)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("build", _CAUSAL)
def test_future_tokens_change_nothing(
    build: Callable[[], nn.Module], dtype: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    model = _sharpen(build(), device, dtype)
    with lucid.no_grad():
        whole = model(_tokens(_ROW, device)).logits
        for length in (1, 3):
            _close(model(_tokens(_ROW[:length], device)).logits, whole[:, :length], dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("build", _CAUSAL + _ENCODERS)
def test_padding_changes_nothing(
    build: Callable[[], nn.Module], dtype: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    model = _sharpen(build(), device, dtype)
    mask = lucid.tensor([[1, 1, 1, 1, 0, 0]], device=device)
    with lucid.no_grad():
        padded = model(_tokens(_ROW, device), attention_mask=mask).logits
        alone = model(_tokens(_ROW[:4], device)).logits
    _close(padded[:, :4], alone, dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("build", _SEQ2SEQ)
def test_source_padding_and_future_targets_change_nothing(
    build: Callable[[], nn.Module], dtype: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    model = _sharpen(build(), device, dtype)
    source, target = _tokens(_ROW, device), _tokens([1, 8, 6, 2], device)
    mask = lucid.tensor([[1, 1, 1, 1, 0, 0]], device=device)
    with lucid.no_grad():
        padded = model(source, decoder_input_ids=target, attention_mask=mask).logits
        alone = model(source[:, :4], decoder_input_ids=target[:, :2]).logits
    _close(padded[:, :2], alone, dtype)


def _generate(model: nn.Module, batch: lucid.Tensor, **how: object) -> lucid.Tensor:
    out: lucid.Tensor = model.generate(  # type: ignore[operator]
        batch, max_new_tokens=4, do_sample=False, **how
    )
    return out


def _is_seq2seq(model: nn.Module) -> bool:
    return isinstance(model, T5ForSeq2SeqLM | TransformerForSeq2SeqLM)


def _assert_greedy(
    model: nn.Module, prompt: lucid.Tensor, out: lucid.Tensor, dtype: lucid.dtype
) -> None:
    """Every generated token has the top score of a plain forward over ``out``.

    Half precision ties two scores a rounding apart, so the paths are held to
    the score rather than to the token id.
    """
    with lucid.no_grad():
        if _is_seq2seq(model):
            logits = model(prompt, decoder_input_ids=out[:, :-1]).logits
            chosen = out[:, 1:]
        else:
            start = int(prompt.shape[1])
            logits = model(out).logits[:, start - 1 : -1]
            chosen = out[:, start:]
    logits = logits.to(lucid.float32)
    picked = lucid.take_along_dim(logits, chosen.unsqueeze(-1), dim=-1).squeeze(-1)
    slack = 1e-5 if dtype == lucid.float32 else 4e-3
    assert float((logits.amax(dim=-1) - picked).amax().item()) <= slack


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("build", _CAUSAL[:2] + _SEQ2SEQ)
def test_every_decoding_path_generates_greedily(
    build: Callable[[], nn.Module], dtype: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    model = _sharpen(build(), device, dtype)
    batch = lucid.tensor([[5, 7, 9], [3, 4, 11]], device=device).long()
    plain = _generate(model, batch, use_cache=False)
    _assert_greedy(model, batch, plain, dtype)
    for implementation in ("dynamic", "static", "compiled"):
        got = _generate(model, batch, cache_implementation=implementation)
        _assert_greedy(model, batch, got, dtype)
        if dtype == lucid.float32:
            assert got.tolist() == plain.tolist(), implementation


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("build", _CAUSAL[:2] + _SEQ2SEQ)
def test_left_padded_row_generates_as_it_does_alone(
    build: Callable[[], nn.Module], dtype: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    model = _sharpen(build(), device, dtype)
    batch = lucid.tensor([[0, 0, 5, 7], [3, 4, 11, 2]], device=device).long()
    mask = lucid.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], device=device)
    prompt = batch[:1, 2:]
    routes: list[dict[str, object]] = [
        {"use_cache": False},
        {"cache_implementation": "dynamic"},
        {"cache_implementation": "static"},
    ]
    if _is_seq2seq(model) and device == "metal":  # decoder-only compiled decoding takes no mask
        routes.append({"cache_implementation": "compiled"})
    for how in routes:
        row = _generate(model, batch, attention_mask=mask, **how)[:1]
        # A decoder-only row carries its pad slots in front of the prompt.
        _assert_greedy(model, prompt, row if _is_seq2seq(model) else row[:, 2:], dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("build", _CAUSAL + _ENCODERS + [_SEQ2SEQ[0]])
def test_a_row_of_padding_attends_as_if_it_had_none(
    build: Callable[[], nn.Module], dtype: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    model = _sharpen(build(), device, dtype)
    batch = lucid.tensor([_ROW, _ROW], device=device).long()
    mask = lucid.tensor([[1] * len(_ROW), [0] * len(_ROW)], device=device)
    target = {}
    if _is_seq2seq(model):
        target = {"decoder_input_ids": lucid.tensor([[1, 8], [1, 8]], device=device).long()}
    with lucid.no_grad():
        nothing = model(batch, attention_mask=mask, **target).logits
        everything = model(batch, **target).logits
    _close(nothing, everything, dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_a_row_of_padding_of_the_stock_transformer_is_finite(
    dtype: lucid.dtype, device: str
) -> None:
    """``nn.Transformer`` hides padding itself, and answers zeros for an empty row."""
    lucid.manual_seed(0)
    model = _sharpen(_transformer(), device, dtype)
    batch = lucid.tensor([_ROW, _ROW], device=device).long()
    mask = lucid.tensor([[1] * len(_ROW), [0] * len(_ROW)], device=device)
    with lucid.no_grad():
        logits = model(batch, decoder_input_ids=batch[:, :2], attention_mask=mask).logits
    assert bool(lucid.isfinite(logits).all().item())


def test_bias_is_zero_or_minus_infinity(device: str) -> None:
    keep = lucid.tensor([[True, False, True]], device=device)
    assert attention_bias(keep).tolist() == [[0.0, float("-inf"), 0.0]]


def test_a_row_with_no_key_falls_back_to_the_mask_it_is_within(device: str) -> None:
    causal = lucid.tril(lucid.ones(3, 3, dtype=lucid.bool_, device=device))
    padding = lucid.tensor([[False, False, True]], device=device)
    hidden = float("-inf")
    assert attention_bias(padding, within=causal).tolist() == [
        [0.0, hidden, hidden],
        [0.0, 0.0, hidden],
        [hidden, hidden, 0.0],
    ]


def test_a_mask_of_no_keys_is_empty(device: str) -> None:
    keep = lucid.ones(2, 0, dtype=lucid.bool_, device=device)
    assert attention_bias(keep).shape == (2, 0)


def test_extended_mask_keeps_a_padded_row(device: str) -> None:
    mask = lucid.tensor([[1, 0], [0, 0]], device=device)
    assert extended_attention_mask(mask, (2, 2)).tolist() == [
        [[[0.0, float("-inf")]]],
        [[[0.0, 0.0]]],
    ]
