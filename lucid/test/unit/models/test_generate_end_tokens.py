"""The end and pad tokens of ``generate`` (LCD-1250), for every text family that has one.

``eos_token_id`` names one token or several; a row stops at any of them.  The ids are
checked once, where ``_SamplingParams`` is built, so the four ``generate`` methods
(GPT, GPT-2, T5, Transformer) agree.  The expected rows are worked out from an
unstopped run of the same model: cut after the first end token, pad to the width the
longest row needs.

Devices are named explicitly because the comparison against several ids is a
different path from the one-id comparison and both have to hold on each.
"""

import warnings
from pathlib import Path

import pytest

import lucid
from lucid.models import create_model
from lucid.models._base import PretrainedModel
from lucid.models._sampling import _SamplingParams
from lucid.test._default_device import metal_available

_V = 23
_TINY: dict[str, object] = dict(
    vocab_size=_V,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    max_position_embeddings=24,
    initializer_range=1.0,
    pad_token_id=0,
    eos_token_id=None,
)
_EXTRA: dict[str, dict[str, object]] = {
    "gpt_lm": dict(bos_token_id=1),
    "gpt2_small_lm": dict(bos_token_id=1),
    "t5_small_seq2seq": dict(num_decoder_layers=1, head_dim=8),
    "transformer_base_seq2seq": dict(num_decoder_layers=1),
}
_CAUSAL = ["gpt_lm", "gpt2_small_lm"]
_SEQ2SEQ = ["t5_small_seq2seq", "transformer_base_seq2seq"]
_MODELS = _CAUSAL + _SEQ2SEQ
_CACHES = ["dynamic", "static", "compiled"]
_DEVICES = [
    "cpu",
    pytest.param("metal", marks=pytest.mark.skipif(not metal_available(), reason="needs Metal")),
]
_PROMPT = [[3, 5, 7], [2, 4, 6]]
_NEW = 8


def _build(name: str, device: str = "cpu", **overrides: object) -> PretrainedModel:
    lucid.manual_seed(1)
    model = create_model(name, **{**_TINY, **_EXTRA[name], **overrides})
    return model.eval().to(device)


def _ids(rows: list[list[int]], device: str = "cpu") -> lucid.Tensor:
    return lucid.tensor(rows, dtype=lucid.int64, device=device)


def _run(model: PretrainedModel, name: str, device: str = "cpu", **kw: object) -> list[list[int]]:
    # The penalty keeps a tiny random model from repeating one token, so rows have
    # distinct ids to stop at.
    out = model.generate(_ids(_PROMPT, device), max_new_tokens=_NEW, repetition_penalty=50.0, **kw)
    rows: list[list[int]] = out.tolist()
    return rows


def _prompt_length(name: str) -> int:
    return 1 if name in _SEQ2SEQ else len(_PROMPT[0])


def _stopped(base: list[list[int]], start: int, ends: set[int], pad: int) -> list[list[int]]:
    """What stopping each row of ``base`` at ``ends`` gives."""
    cuts = [next((i + 1 for i in range(start, len(row)) if row[i] in ends), None) for row in base]
    width = len(base[0]) if None in cuts else max(c for c in cuts if c is not None)
    return [
        (row[: cut if cut is not None else width] + [pad] * width)[:width]
        for row, cut in zip(base, cuts, strict=True)
    ]


def _two_ends(base: list[list[int]], start: int) -> list[int]:
    """Two ids, one met early in row 0 and another early in row 1."""
    first = base[0][start + 1]
    second = next(t for t in base[1][start:] if t != first)
    return [first, second]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("cache", _CACHES)
@pytest.mark.parametrize("name", _MODELS)
def test_a_row_stops_at_any_of_the_end_ids(name: str, cache: str, device: str) -> None:
    model = _build(name, device)
    base = _run(model, name, device, cache_implementation=cache)
    start = _prompt_length(name)
    ends = _two_ends(base, start)
    got = _run(model, name, device, eos_token_id=ends, cache_implementation=cache)
    assert got == _stopped(base, start, set(ends), 0)
    assert got != base


@pytest.mark.parametrize(
    "form",
    [list, tuple, set, lambda ids: lucid.tensor(ids, dtype=lucid.int64), lambda ids: ids + ids],
    ids=["list", "tuple", "set", "tensor", "duplicates"],
)
@pytest.mark.parametrize("name", _MODELS)
def test_every_collection_form_is_the_same_set_of_ends(name: str, form: object) -> None:
    model = _build(name)
    base = _run(model, name)
    ends = _two_ends(base, _prompt_length(name))
    expected = _run(model, name, eos_token_id=ends)
    assert _run(model, name, eos_token_id=form(ends)) == expected  # type: ignore[operator]


@pytest.mark.parametrize("name", _MODELS)
def test_one_id_stops_as_a_one_element_collection_does(name: str) -> None:
    model = _build(name)
    end = _run(model, name)[0][_prompt_length(name) + 1]
    expected = _run(model, name, eos_token_id=end)
    for given in ([end], lucid.tensor(end, dtype=lucid.int64)):
        assert _run(model, name, eos_token_id=given) == expected


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("x", TypeError),
        (15.0, TypeError),
        (True, TypeError),
        ([1.0], TypeError),
        ([True], TypeError),
        ([[1]], TypeError),
        (lucid.tensor([1.0]), TypeError),
        ([], ValueError),
        ((), ValueError),
        (set(), ValueError),
        (lucid.tensor([[1]]), ValueError),
        (_V, ValueError),
        (-1, ValueError),
        ([1, _V], ValueError),
    ],
    ids=repr,
)
@pytest.mark.parametrize("name", _MODELS)
def test_an_end_id_that_names_no_token_is_refused(
    name: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="eos_token_id"):
        _run(_build(name), name, eos_token_id=value)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([1, 2], TypeError),
        (1.0, TypeError),
        (True, TypeError),
        ("a", TypeError),
        (_V, ValueError),
        (-1, ValueError),
    ],
    ids=repr,
)
@pytest.mark.parametrize("name", _MODELS)
def test_a_pad_id_that_names_no_token_is_refused(
    name: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="pad_token_id"):
        _run(_build(name), name, pad_token_id=value)


@pytest.mark.parametrize("name", _MODELS)
def test_with_no_pad_id_the_first_end_id_pads_and_a_batch_is_warned(name: str) -> None:
    model = _build(name, pad_token_id=None)
    base = _run(model, name)
    start = _prompt_length(name)
    ends = _two_ends(base, start)
    with pytest.warns(UserWarning, match=f"padded with the end token {ends[0]}"):
        got = _run(model, name, eos_token_id=ends)
    assert got == _stopped(base, start, set(ends), ends[0])


def test_the_pad_warning_needs_a_batch_no_mask_and_an_end_id() -> None:
    model = _build("gpt_lm", pad_token_id=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.generate(_ids(_PROMPT[:1]), max_new_tokens=2, eos_token_id=1)
        model.generate(
            _ids(_PROMPT),
            attention_mask=_ids([[1, 1, 1], [1, 1, 1]]),
            max_new_tokens=2,
            eos_token_id=1,
        )
        model.generate(_ids(_PROMPT), max_new_tokens=2)
        model.generate(_ids(_PROMPT), max_new_tokens=2, eos_token_id=1, pad_token_id=2)


@pytest.mark.parametrize("device", _DEVICES)
def test_several_end_ids_sync_the_host_no_more_than_one(device: str, host_reads: object) -> None:
    model = _build("gpt_lm", device)
    one = host_reads(lambda: _run(model, "gpt_lm", device, eos_token_id=1))  # type: ignore[operator]
    several = host_reads(  # type: ignore[operator]
        lambda: _run(model, "gpt_lm", device, eos_token_id=[1, 2, 3])
    )
    assert len(several) <= len(one) + 1  # the result's own ``tolist``


@pytest.mark.parametrize("name", _MODELS)
def test_a_config_keeps_several_end_ids_and_generate_uses_them(name: str) -> None:
    plain = _build(name)
    base = _run(plain, name)
    start = _prompt_length(name)
    ends = _two_ends(base, start)
    model = _build(name, eos_token_id=ends)
    assert model.config.eos_token_id == tuple(ends)
    assert _run(model, name) == _stopped(base, start, set(ends), 0)


@pytest.mark.parametrize("name", _MODELS)
def test_several_end_ids_survive_save_and_load(name: str, tmp_path: Path) -> None:
    model = _build(name, eos_token_id=[5, 2])
    model.save_pretrained(str(tmp_path))
    loaded = type(model).from_pretrained(str(tmp_path))
    assert loaded.config == model.config
    assert loaded.config.eos_token_id == (5, 2)


def test_resize_moves_several_end_ids() -> None:
    model = _build("gpt_lm", eos_token_id=[5, 20])
    with pytest.raises(ValueError, match="eos_token_id"):
        model.resize_token_embeddings(10)
    assert model.config.eos_token_id == (5, 20)
    model.resize_token_embeddings(10, eos_token_id=(5, 9))  # type: ignore[arg-type]
    assert model.config.eos_token_id == (5, 9)


def test_a_config_refuses_an_id_outside_the_vocabulary_among_several() -> None:
    with pytest.raises(ValueError, match=r"eos_token_id must be a token id in \[0, 23\)"):
        _build("gpt_lm", eos_token_id=[5, _V])
    with pytest.raises(TypeError, match="pad_token_id must be an int token id"):
        _build("gpt_lm", pad_token_id=[1, 2])


def test_sampling_params_dedupe_in_order() -> None:
    params = _SamplingParams(
        do_sample=False,
        temperature=1.0,
        top_k=None,
        top_p=None,
        repetition_penalty=1.0,
        eos_token_id=[7, 3, 7],
        pad_token_id=None,
        dev="cpu",
        cache_implementation="dynamic",
    )
    assert params.eos_ids == (7, 3)
    assert params.pad_id == 7
