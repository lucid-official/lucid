"""Beam search, several sequences and a minimum length for encoder-decoders (LCD-1318).

The search is the decoder-only one, so what is pinned here is what an encoder adds:
it runs once, its output and mask cover every row of a source, both caches follow
the beams, and lengths count the start token.  The ``parity`` class copies a tiny
T5 from the reference and compares the ids.
"""

import random
from types import ModuleType

import pytest

import lucid
from lucid.models import create_model
from lucid.models._base import PretrainedModel
from lucid.peft._convert._t5 import t5_reference_name
from lucid.test._fixtures.devices import _device_params

_SOURCES = [[3, 4, 5, 0], [5, 6, 7, 8]]
_MASK = [[1, 1, 1, 0], [1, 1, 1, 1]]
_FAMILIES = ["t5", "transformer"]
_SIZES: dict[str, object] = dict(
    vocab_size=32,
    hidden_size=16,
    num_hidden_layers=2,
    num_decoder_layers=2,
    num_attention_heads=2,
    intermediate_size=32,
    eos_token_id=1,
    pad_token_id=0,
)


def _tiny(family: str, device: str = "cpu", **overrides: object) -> PretrainedModel:
    lucid.manual_seed(0)
    if family == "t5":
        name, own = "t5_small_seq2seq", dict(head_dim=8, decoder_start_token_id=0)
    else:
        name, own = "transformer_base_seq2seq", dict(max_position_embeddings=64, bos_token_id=2)
    model = create_model(name, **{**_SIZES, **own, **overrides})
    return model.eval().to(device=device)


@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize(
    "search",
    [
        {"num_beams": 4, "num_return_sequences": 3},
        {"num_beams": 3, "do_sample": True, "top_k": 5, "early_stopping": True},
        {"num_return_sequences": 2, "do_sample": True},
    ],
)
def test_every_cache_gives_the_uncached_targets(
    device: str, family: str, search: dict[str, object]
) -> None:
    model = _tiny(family, device)
    sources = lucid.tensor(_SOURCES, device=device).long()
    mask = lucid.tensor(_MASK, device=device).long()
    for attention_mask in (None, mask):
        caches: list[dict[str, object]] = [
            {"use_cache": False},
            {},
            {"cache_implementation": "static"},
        ]
        if device == "metal":
            caches.append({"cache_implementation": "compiled"})
        runs = []
        for cache in caches:
            lucid.manual_seed(1)
            out = model.generate(
                sources, attention_mask=attention_mask, max_new_tokens=10, **search, **cache
            )
            runs.append(out.tolist())
        assert all(run == runs[0] for run in runs[1:])


@pytest.mark.parametrize("family", _FAMILIES)
def test_the_encoder_runs_once(family: str) -> None:
    model = _tiny(family)
    encoder = model.get_encoder()
    rows: list[int] = []
    encoder.register_forward_hook(lambda m, args, out: rows.append(int(out.shape[0])))
    out = model.generate(
        lucid.tensor(_SOURCES).long(), max_new_tokens=4, num_beams=3, num_return_sequences=2
    )
    assert rows == [2] and int(out.shape[0]) == 4


@pytest.mark.parametrize("beams", [1, 3])
@pytest.mark.parametrize("floor", [{"min_length": 5}, {"min_new_tokens": 4}])
def test_the_minimum_length_counts_the_start_token(beams: int, floor: dict[str, int]) -> None:
    ends = list(range(1, 20))
    out = _tiny("t5").generate(
        lucid.tensor(_SOURCES).long(),
        max_new_tokens=8,
        num_beams=beams,
        eos_token_id=ends,
        pad_token_id=0,
        **floor,
    )
    for row in out.tolist():
        first_end = next((i for i, t in enumerate(row) if i and t in ends), len(row))
        assert first_end >= 4


@pytest.mark.parametrize("family", _FAMILIES)
def test_an_empty_batch_and_nothing_to_generate(family: str) -> None:
    model = _tiny(family)
    kwargs = dict(num_beams=3, num_return_sequences=2)
    empty = model.generate(lucid.zeros((0, 4), dtype=lucid.int64), max_new_tokens=3, **kwargs)
    assert tuple(empty.shape) == (0, 4)
    starts = model.generate(lucid.tensor(_SOURCES).long(), max_new_tokens=0, **kwargs)
    assert tuple(starts.shape) == (4, 1)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize(
    ("kwargs", "named"),
    [
        ({"num_beams": 0}, "num_beams"),
        ({"num_return_sequences": 2}, "num_return_sequences"),
        ({"num_beams": 2, "num_return_sequences": 3}, "num_return_sequences"),
        ({"early_stopping": "sometimes"}, "early_stopping"),
        ({"length_penalty": float("inf")}, "length_penalty"),
        ({"min_length": -1}, "min_length"),
        ({"min_new_tokens": -1}, "min_new_tokens"),
    ],
)
def test_a_bad_argument_is_named_before_encoding(
    family: str, kwargs: dict[str, object], named: str
) -> None:
    model = _tiny(family)
    model.get_encoder().register_forward_pre_hook(lambda m, args: pytest.fail("encoded"))
    with pytest.raises(ValueError, match=named):
        model.generate(lucid.tensor(_SOURCES).long(), max_new_tokens=3, **kwargs)


def _settings(draw: random.Random) -> dict[str, object]:
    beams = draw.choice([1, 2, 3, 4])
    kwargs: dict[str, object] = dict(
        max_new_tokens=draw.choice([3, 6, 9]),
        num_beams=beams,
        repetition_penalty=draw.choice([1.0, 1.3]),
        eos_token_id=draw.choice([1, [2, 5], [1, 3, 7]]),
        pad_token_id=4,
    )
    if beams > 1:
        kwargs["num_return_sequences"] = draw.randrange(1, beams + 1)
        kwargs["length_penalty"] = draw.choice([-1.0, 0.0, 1.0, 2.0])
        kwargs["early_stopping"] = draw.choice([True, False, "never"])
    floor = draw.choice([None, "min_length", "min_new_tokens"])
    if floor is not None:
        kwargs[floor] = draw.randrange(0, 6)
    return kwargs


@pytest.mark.parity
class TestAgainstTheReference:
    """A tiny T5 with the reference's weights, decoded by both."""

    @pytest.mark.parametrize("seed", range(6))
    def test_a_padded_batch_gets_the_same_ids(self, ref: ModuleType, seed: int) -> None:
        transformers = pytest.importorskip(
            "transformers", reason="the reference text-generation library"
        )
        ref.manual_seed(seed)
        tied = bool(seed % 2)
        theirs = transformers.T5ForConditionalGeneration(
            transformers.T5Config(
                vocab_size=32,
                d_model=16,
                d_kv=8,
                d_ff=32,
                num_layers=2,
                num_decoder_layers=2,
                num_heads=2,
                dropout_rate=0.0,
                feed_forward_proj="relu",
                decoder_start_token_id=0,
                pad_token_id=0,
                eos_token_id=1,
                tie_word_embeddings=tied,
                initializer_factor=3.0,
            )
        ).eval()
        ours = _tiny("t5", tie_word_embeddings=tied)
        weights = {
            t5_reference_name(key, trunked=True): lucid.tensor(value.tolist())
            for key, value in theirs.state_dict().items()
            if not key.endswith(".embed_tokens.weight")
        }
        ours.load_state_dict(weights)
        draw = random.Random(seed)
        for _ in range(8):
            lengths = [draw.randrange(1, 6) for _ in range(draw.choice([1, 2, 3]))]
            sources = [[draw.randrange(2, 32) for _ in range(n)] + [0] * (5 - n) for n in lengths]
            mask = [[1] * n + [0] * (5 - n) for n in lengths]
            kwargs = _settings(draw)
            got = ours.generate(
                lucid.tensor(sources).long(), attention_mask=lucid.tensor(mask).long(), **kwargs
            )
            want = theirs.generate(
                ref.tensor(sources), attention_mask=ref.tensor(mask), do_sample=False, **kwargs
            )
            _assert_same_ids(ref, theirs, sources, mask, got.tolist(), want.tolist(), kwargs)


def _score(
    ref: ModuleType,
    model: object,
    source: list[int],
    mask: list[int],
    target: list[int],
    kwargs: dict[str, object],
) -> float:
    """The beam score of ``target`` from the reference's logits, the penalty applied."""
    eos = kwargs["eos_token_id"]
    ends = [eos] if isinstance(eos, int) else list(eos)
    stop = next((i for i, t in enumerate(target) if i and t in ends), len(target) - 1)
    ids = ref.tensor([target[: stop + 1]])
    with ref.no_grad():
        logits = model(
            input_ids=ref.tensor([source]),
            attention_mask=ref.tensor([mask]),
            decoder_input_ids=ids[:, :-1],
        ).logits.log_softmax(-1)
    penalty = float(kwargs["repetition_penalty"])
    total = sum(
        float(logits[0, i, t]) * (penalty if t in target[: i + 1] else 1.0)
        for i, t in enumerate(target[1 : stop + 1])
    )
    return total / stop ** float(kwargs.get("length_penalty", 1.0))


def _assert_same_ids(
    ref: ModuleType,
    model: object,
    sources: list[list[int]],
    mask: list[list[int]],
    got: list[list[int]],
    want: list[list[int]],
    kwargs: dict[str, object],
) -> None:
    """Equal ids; where two rows differ, only as sequences that tie.

    A T5 scores sequences that reorder the same far-apart tokens alike, and which of
    two equal sums comes first is rounding.
    """
    assert len(got) == len(want), (sources, kwargs)
    per_source = len(got) // len(sources)
    for i, (ours, theirs) in enumerate(zip(got, want)):
        if ours == theirs:
            continue
        source = i // per_source
        scores = [
            _score(ref, model, sources[source], mask[source], row, kwargs) for row in (ours, theirs)
        ]
        assert abs(scores[0] - scores[1]) <= 2e-5 * abs(scores[1]), (ours, theirs, scores, kwargs)
