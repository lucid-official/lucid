"""``CausalLMMixin.generate`` with beams, several sequences and a minimum length (LCD-1299).

The oracle without the reference is exhaustive: a toy decoder whose scores depend
on the last two tokens, a beam wide enough to hold every sequence, and the list of
all of them scored by hand.  The ``parity`` class runs the same toy decoder in the
reference and compares the ids.
"""

import itertools
import math
import random
from types import ModuleType

import pytest

import lucid
from lucid.models import create_model
from lucid.models._base import PretrainedModel
from lucid.models._mixins import CausalLMMixin
from lucid.models._output import CausalLMOutput
from lucid.models._sampling import _processed_scores, _SamplingParams
from lucid.models.text import LanguageModelConfig
from lucid.test._fixtures.devices import _device_params

_VOCAB = 7


def _table(seed: int) -> list[list[float]]:
    """``vocab ** 2`` rows of logits, one per (previous, last) pair of tokens."""
    draw = random.Random(seed)
    return [[draw.uniform(-3, 3) for _ in range(_VOCAB)] for _ in range(_VOCAB * _VOCAB)]


class _Toy(PretrainedModel, CausalLMMixin):
    """A decoder that is a lookup table: no cache, so ``generate`` re-encodes the prefix."""

    config_class = LanguageModelConfig

    def __init__(self, seed: int = 0, device: str = "cpu") -> None:
        super().__init__(
            LanguageModelConfig(
                vocab_size=_VOCAB, eos_token_id=None, pad_token_id=None, bos_token_id=None
            )
        )
        self.table = lucid.tensor(_table(seed), device=device)

    def forward(self, input_ids: lucid.Tensor) -> CausalLMOutput:
        batch, length = (int(d) for d in input_ids.shape)
        previous = lucid.cat([lucid.zeros_like(input_ids[:, :1]), input_ids[:, :-1]], dim=1)
        rows = (previous * _VOCAB + input_ids).reshape(-1)
        logits = self.table.index_select(0, rows).reshape(batch, length, _VOCAB)
        return CausalLMOutput(logits=logits)


def _log_probs(row: list[float]) -> list[float]:
    total = math.log(sum(math.exp(v) for v in row))
    return [v - total for v in row]


def _every_sequence(
    seed: int, prompt: int, new: int, eos: int | None, penalty: float
) -> list[list[int]]:
    """All sequences of at most ``new`` tokens after ``prompt``, best first."""
    table = _table(seed)
    scored: dict[tuple[int, ...], float] = {}
    for tail in itertools.product(range(_VOCAB), repeat=new):
        cut = tail[: tail.index(eos) + 1] if eos is not None and eos in tail else tail
        previous, last, total = 0, prompt, 0.0
        for token in cut:
            total += _log_probs(table[previous * _VOCAB + last])[token]
            previous, last = last, token
        scored[cut] = total / len(cut) ** penalty
    return [[prompt, *seq] for seq in sorted(scored, key=lambda s: -scored[s])]


@pytest.mark.parametrize("penalty", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("eos", [None, 2])
def test_a_beam_that_holds_everything_returns_the_best_sequences(
    eos: int | None, penalty: float
) -> None:
    out = _Toy(seed=3).generate(
        lucid.tensor([[4]]).long(),
        max_new_tokens=3,
        num_beams=_VOCAB**2,
        num_return_sequences=4,
        early_stopping="never",
        length_penalty=penalty,
        eos_token_id=eos,
        pad_token_id=5,
    )
    want = _every_sequence(3, 4, 3, eos, penalty)[:4]
    width = max(map(len, want))
    assert out.tolist() == [s + [5] * (width - len(s)) for s in want]


@pytest.mark.parametrize("beams", [1, 3])
@pytest.mark.parametrize(
    ("floor", "shortest"), [({"min_length": 5}, 5), ({"min_new_tokens": 5}, 7)]
)
def test_no_sequence_ends_below_the_minimum(
    beams: int, floor: dict[str, int], shortest: int
) -> None:
    """``min_length`` counts the prompt, ``min_new_tokens`` does not; both end ids are held."""
    prompts = lucid.tensor([[4, 1], [3, 6]]).long()
    for seed in range(6):
        out = _Toy(seed).generate(
            prompts,
            max_new_tokens=8,
            num_beams=beams,
            eos_token_id=[0, 2, 5],
            pad_token_id=1,
            **floor,
        )
        for row in out.tolist():
            generated = row[2:]
            ends = [i for i, t in enumerate(generated) if t in (0, 2, 5)]
            if ends:
                assert ends[0] + 3 >= shortest
                assert generated[ends[0] + 1 :] == [1] * (len(generated) - ends[0] - 1)


def test_min_new_tokens_takes_precedence_over_min_length() -> None:
    model, prompt = _Toy(1), lucid.tensor([[4, 1]]).long()
    kwargs = dict(max_new_tokens=8, eos_token_id=list(range(1, _VOCAB)), pad_token_id=0)
    both = model.generate(prompt, min_length=9, min_new_tokens=2, **kwargs)
    assert both.tolist() == model.generate(prompt, min_new_tokens=2, **kwargs).tolist()


def test_sampled_sequences_are_the_rows_of_an_expanded_batch() -> None:
    model = _Toy(2)
    prompts = lucid.tensor([[4], [3]]).long()
    lucid.manual_seed(5)
    out = model.generate(prompts, max_new_tokens=6, do_sample=True, num_return_sequences=3)
    lucid.manual_seed(5)
    wide = lucid.repeat_interleave(prompts, 3, dim=0)
    assert out.tolist() == model.generate(wide, max_new_tokens=6, do_sample=True).tolist()


def test_sampled_beams_follow_the_seed() -> None:
    model = _Toy(2)
    prompt = lucid.tensor([[4]]).long()
    runs = []
    for seed in (1, 1, 2, 3, 4):
        lucid.manual_seed(seed)
        out = model.generate(prompt, max_new_tokens=8, num_beams=3, do_sample=True)
        runs.append(out.tolist())
    assert runs[0] == runs[1]
    assert any(run != runs[0] for run in runs[2:])


@pytest.mark.parametrize(("eos", "kept"), [(1, 2), ([1, 2, 3], 4)])
def test_a_filter_under_beams_keeps_tokens_to_spare(eos: int | list[int], kept: int) -> None:
    for filters in ({"top_k": 1}, {"top_p": 0.0}):
        params = _SamplingParams(
            do_sample=True,
            temperature=1.0,
            top_k=filters.get("top_k"),
            top_p=filters.get("top_p"),
            repetition_penalty=1.0,
            eos_token_id=eos,
            pad_token_id=0,
            dev="cpu",
            cache_implementation="dynamic",
            beams=True,
        )
        scores = lucid.arange(10).float().reshape(1, 10)
        out = _processed_scores(scores, lambda: scores, 1, params)
        assert int((out > -1.0e8).sum().item()) == kept


@pytest.mark.parametrize(
    "shape", [{"num_beams": 3, "num_return_sequences": 2}, {"num_return_sequences": 2}]
)
def test_an_empty_batch_gives_no_sequences(shape: dict[str, int]) -> None:
    out = _Toy().generate(
        lucid.zeros((0, 3), dtype=lucid.int64), max_new_tokens=4, do_sample=True, **shape
    )
    assert tuple(out.shape) == (0, 7)


def test_nothing_to_generate_still_returns_each_prompt_as_asked() -> None:
    out = _Toy().generate(
        lucid.tensor([[1, 2], [3, 4]]).long(), max_new_tokens=0, num_beams=4, num_return_sequences=2
    )
    assert out.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4]]


class _Unrunnable(_Toy):
    def forward(self, input_ids: lucid.Tensor) -> CausalLMOutput:
        raise AssertionError("forward ran")


@pytest.mark.parametrize(
    ("kwargs", "named"),
    [
        ({"num_beams": 0}, "num_beams"),
        ({"num_beams": 2.0}, "num_beams"),
        ({"num_beams": True}, "num_beams"),
        ({"num_return_sequences": 0}, "num_return_sequences"),
        ({"num_return_sequences": 2}, "num_return_sequences"),
        ({"num_beams": 2, "num_return_sequences": 3}, "num_return_sequences"),
        ({"early_stopping": "sometimes"}, "early_stopping"),
        ({"early_stopping": 1}, "early_stopping"),
        ({"length_penalty": float("nan")}, "length_penalty"),
        ({"length_penalty": "1"}, "length_penalty"),
        ({"min_length": -1}, "min_length"),
        ({"min_new_tokens": 1.5}, "min_new_tokens"),
    ],
)
def test_a_bad_argument_is_named_before_any_forward(kwargs: dict[str, object], named: str) -> None:
    with pytest.raises(ValueError, match=named):
        _Unrunnable().generate(lucid.tensor([[1]]).long(), max_new_tokens=3, **kwargs)


def _small(name: str, device: str) -> PretrainedModel:
    lucid.manual_seed(0)
    model = create_model(
        name,
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        eos_token_id=1,
        bos_token_id=None,
        pad_token_id=0,
    )
    return model.eval().to(device=device)


@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("name", ["gpt_lm", "gpt2_small_lm"])
@pytest.mark.parametrize(
    "search",
    [
        {"num_beams": 4, "num_return_sequences": 3},
        {"num_beams": 3, "do_sample": True, "top_k": 5, "early_stopping": True},
        {"num_return_sequences": 2, "do_sample": True},
    ],
)
def test_every_cache_gives_the_uncached_sequences(
    device: str, name: str, search: dict[str, object]
) -> None:
    """The cache rows follow the beams, with and without a left-padded prompt."""
    model = _small(name, device)
    prompts = lucid.tensor([[0, 0, 3, 4], [5, 6, 7, 8]], device=device).long()
    mask = lucid.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], device=device).long()
    for attention_mask in (None, mask):
        caches: list[dict[str, object]] = [
            {"use_cache": False},
            {},
            {"cache_implementation": "static"},
        ]
        if device == "metal" and attention_mask is None:
            caches.append({"cache_implementation": "compiled"})
        runs = []
        for cache in caches:
            lucid.manual_seed(1)
            out = model.generate(
                prompts, attention_mask=attention_mask, max_new_tokens=12, **search, **cache
            )
            runs.append(out.tolist())
        assert all(run == runs[0] for run in runs[1:])


@pytest.mark.parametrize("device", _device_params())
def test_a_padded_prompt_searches_as_it_would_alone(device: str) -> None:
    model = _small("gpt2_small_lm", device)
    prompts = lucid.tensor([[0, 0, 3, 4], [5, 6, 7, 8]], device=device).long()
    mask = lucid.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], device=device).long()
    kwargs = dict(max_new_tokens=8, num_beams=4, eos_token_id=None)
    batched = model.generate(prompts, attention_mask=mask, **kwargs)
    alone = model.generate(prompts[:1, 2:], **kwargs)
    assert batched[0, 2:].tolist() == alone[0].tolist()


@pytest.mark.parity
class TestAgainstTheReference:
    """The same table, decoded by the reference's ``generate``."""

    @pytest.fixture
    def twin(self, ref: ModuleType) -> object:
        transformers = pytest.importorskip(
            "transformers", reason="the reference text-generation library"
        )
        outputs = pytest.importorskip("transformers.modeling_outputs")

        class Twin(transformers.PreTrainedModel, transformers.GenerationMixin):
            config_class = transformers.PretrainedConfig

            def __init__(self, seed: int) -> None:
                super().__init__(transformers.PretrainedConfig(vocab_size=_VOCAB, is_decoder=True))
                self.table = ref.nn.Parameter(ref.zeros(_VOCAB * _VOCAB, _VOCAB))
                self.post_init()
                self.table.data = ref.tensor(_table(seed))

            def forward(self, input_ids: object = None, **kwargs: object) -> object:
                previous = ref.cat([ref.zeros_like(input_ids[:, :1]), input_ids[:, :-1]], 1)
                return outputs.CausalLMOutput(logits=self.table[previous * _VOCAB + input_ids])

            def prepare_inputs_for_generation(
                self, input_ids: object, **kwargs: object
            ) -> dict[str, object]:
                return {"input_ids": input_ids}

        def build(seed: int) -> object:
            return Twin(seed).eval()

        return build

    @pytest.mark.parametrize("early", [False, True, "never"])
    @pytest.mark.parametrize("penalty", [-1.0, 0.0, 1.0, 2.0])
    def test_beam_search_writes_the_same_ids(
        self, ref: ModuleType, twin: object, early: bool | str, penalty: float
    ) -> None:
        for seed in range(12):
            prompts = [[1 + seed % 5, 2], [3, 1 + seed % 4]]
            kwargs: dict[str, object] = dict(
                max_new_tokens=(3, 6, 9)[seed % 3],
                num_beams=2 + seed % 3,
                num_return_sequences=1 + seed % 2,
                length_penalty=penalty,
                early_stopping=early,
                eos_token_id=[None, 0, [2, 5]][seed // 4],
                pad_token_id=4,
            )
            if seed % 2:
                kwargs["min_new_tokens"] = seed % 5
            else:
                kwargs["repetition_penalty"] = 1.4
            if kwargs["eos_token_id"] is None:
                del kwargs["eos_token_id"]
            ours = _Toy(seed).generate(lucid.tensor(prompts).long(), **kwargs)
            theirs = twin(seed).generate(
                ref.tensor(prompts), do_sample=False, use_cache=False, **kwargs
            )
            assert ours.tolist() == theirs.tolist(), (seed, kwargs)

    @pytest.mark.parametrize("filters", [{"top_k": 1}, {"top_p": 0.3}, {"top_k": 4, "top_p": 0.9}])
    def test_the_filters_of_sampled_beams_keep_the_same_tokens(
        self, ref: ModuleType, filters: dict[str, float]
    ) -> None:
        processors = pytest.importorskip("transformers.generation.logits_process")
        rows = _table(9)[:5]
        theirs = ref.tensor(rows)
        if "top_k" in filters:
            theirs = processors.TopKLogitsWarper(int(filters["top_k"]), min_tokens_to_keep=3)(
                None, theirs
            )
        if "top_p" in filters:
            theirs = processors.TopPLogitsWarper(filters["top_p"], min_tokens_to_keep=3)(
                None, theirs
            )
        params = _SamplingParams(
            do_sample=True,
            temperature=1.0,
            top_k=int(filters["top_k"]) if "top_k" in filters else None,
            top_p=filters.get("top_p"),
            repetition_penalty=1.0,
            eos_token_id=[0, 1],
            pad_token_id=0,
            dev="cpu",
            cache_implementation="dynamic",
            beams=True,
        )
        ours = _processed_scores(lucid.tensor(rows), lambda: lucid.tensor(rows), 1, params)
        assert (ours > -1.0e8).tolist() == ref.isfinite(theirs).tolist()
