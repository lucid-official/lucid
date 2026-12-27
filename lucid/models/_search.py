"""The search loops of a decoder-only ``generate``: one row per sequence, or beam search.

:class:`_SearchParams` checks the arguments that shape a search (beams, how many
sequences to return, the minimum length) and picks the :class:`_DecodeSearch` that
runs it.  A search sees the model only through a :class:`_StepDecoder` -- the
logits after the last token, and a reorder of the cached rows -- so it knows
nothing about caches, masks or compilation.

The scores of both searches go through the same
:func:`~lucid.models._sampling._processed_scores`; beam search hands it
log-probabilities, as the reference does.  Its bookkeeping (the running beams, the
finished hypotheses, the three ``early_stopping`` rules) follows the reference's,
tie by tie.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, final, override

import lucid
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models._sampling import (
    _SamplingParams,
    _is_real,
    _processed_scores,
    _select_next_ondevice,
)

#: Added to a score to take it out of the running, as the reference does.
_OUT: float = -1.0e9


class _StepDecoder(Protocol):
    """What a search needs of the model it extends sequences with."""

    def next_logits(self, step: int, model_input: Tensor, prefix: Callable[[], Tensor]) -> Tensor:
        """``(rows, vocab)`` logits after ``model_input``, the prompt at step 0."""
        ...

    def reorder(self, parents: Tensor) -> None:
        """Make row ``i`` of the cache the row ``parents[i]`` was."""
        ...


def _check_count(name: str, value: object, least: int) -> None:
    """Refuse a count that is not an ``int`` of at least ``least`` (0 or 1)."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= least:
        return
    kind = "strictly positive" if least else "non-negative"
    raise ValueError(f"`{name}` has to be a {kind} integer, but is {value}.")


@dataclass(frozen=True, slots=True)
class _SearchParams:
    """The arguments of ``generate`` that shape its search, checked where they are built."""

    do_sample: bool
    num_beams: int = 1
    num_return_sequences: int = 1
    length_penalty: float = 1.0
    early_stopping: bool | str = False
    min_length: int = 0
    min_new_tokens: int | None = None

    def __post_init__(self) -> None:
        _check_count("num_beams", self.num_beams, 1)
        _check_count("num_return_sequences", self.num_return_sequences, 1)
        _check_count("min_length", self.min_length, 0)
        if self.min_new_tokens is not None:
            _check_count("min_new_tokens", self.min_new_tokens, 0)
        early = self.early_stopping
        if not (isinstance(early, bool) or early == "never"):
            raise ValueError(f"`early_stopping` must be a boolean or 'never', but is {early}.")
        if not (_is_real(self.length_penalty) and math.isfinite(self.length_penalty)):
            raise ValueError(
                f"`length_penalty` has to be a finite number, but is {self.length_penalty}."
            )
        self._check_returned()

    def _check_returned(self) -> None:
        """``num_return_sequences`` must be something the chosen search can return."""
        wanted, beams = self.num_return_sequences, self.num_beams
        if wanted > 1 and beams == 1 and not self.do_sample:
            raise ValueError(
                "Greedy methods (do_sample != True) without beam search do not support "
                f"`num_return_sequences` different than 1 (got {wanted})."
            )
        if wanted > beams > 1:
            raise ValueError(
                f"`num_return_sequences` ({wanted}) has to be smaller or equal to "
                f"`num_beams` ({beams})."
            )

    @property
    def rows_per_prompt(self) -> int:
        """Batch rows each prompt is run as: its beams, or its sampled sequences."""
        return max(self.num_beams, self.num_return_sequences)

    def min_length_floor(self, prompt_length: int) -> int:
        """The length below which no sequence may end; ``min_new_tokens`` takes precedence."""
        if self.min_new_tokens is None:
            return self.min_length
        return prompt_length + self.min_new_tokens

    def repeat_rows(self, rows: Tensor, times: int | None = None) -> Tensor:
        """``rows`` with each one repeated ``times`` (:attr:`rows_per_prompt`) in place."""
        times = self.rows_per_prompt if times is None else times
        return rows if times == 1 else lucid.repeat_interleave(rows, times, dim=0)

    def strategy(self, sampling: _SamplingParams) -> _DecodeSearch:
        """The loop that runs this search."""
        if self.num_beams == 1:
            return _RowSearch(sampling)
        return _BeamSearch(sampling, self)


class _DecodeSearch(ABC):
    """A way of extending prompts, token by token, up to a total length."""

    @abstractmethod
    def run(self, decoder: _StepDecoder, prompts: Tensor, stop_length: int) -> Tensor:
        """Extend ``prompts`` (``rows_per_prompt`` rows each) to at most ``stop_length``."""


@final
class _RowSearch(_DecodeSearch):
    """Greedy or sampled decoding: every row is its own sequence."""

    __slots__ = ("_sampling",)

    def __init__(self, sampling: _SamplingParams) -> None:
        self._sampling = sampling

    @override
    def run(self, decoder: _StepDecoder, prompts: Tensor, stop_length: int) -> Tensor:
        rows, length = (int(d) for d in prompts.shape)
        finished: Tensor = lucid.zeros((rows,), device=prompts.device.type).bool()
        out_tokens: list[Tensor] = [prompts[:, t] for t in range(length)]
        model_input = prompts
        for step in range(stop_length - length):
            logits = decoder.next_logits(step, model_input, lambda: lucid.stack(out_tokens, dim=1))
            finished = _select_next_ondevice(logits, out_tokens, finished, self._sampling)
            if self._sampling.stops_early(finished):
                break
            model_input = out_tokens[-1].reshape(rows, 1)
        return lucid.stack(out_tokens, dim=1).long()


@dataclass(slots=True)
class _Candidates:
    """The best continuations of one step, ``(B, M)`` flattened, best first per prompt."""

    sequences: Tensor  # (B * M, length + 1)
    scores: Tensor  # (B, M) summed log-probabilities
    parents: Tensor  # (B * M,) running row each one extends
    ends: Tensor  # (B, M) bool: stops here (end token, or the length cap)


def _take(table: Tensor, picks: Tensor, width: int) -> Tensor:
    """Rows ``picks[b]`` of each prompt ``b`` from a ``(B * width, ...)`` table."""
    batch = int(picks.shape[0])
    offset = lucid.arange(batch, device=picks.device.type).long().reshape(batch, 1) * width
    return table.index_select(0, (picks + offset).reshape(-1))


@final
class _Hypotheses:
    """The best finished sequences of each prompt, ``num_beams`` of them."""

    __slots__ = ("sequences", "scores", "lengths", "done", "_pad_id")

    def __init__(self, running: Tensor, batch: int, beams: int, pad_id: int) -> None:
        device = running.device.type
        self.sequences = running  # (B * K, length)
        self.scores = lucid.full((batch, beams), _OUT, device=device)
        self.lengths = lucid.zeros((batch, beams), dtype=lucid.int64, device=device)
        self.done = lucid.zeros((batch, beams), dtype=lucid.int64, device=device).bool()
        self._pad_id = pad_id

    def offer(self, found: _Candidates, scores: Tensor, admitted: Tensor, generated: int) -> None:
        """Keep the best of what is held and ``found`` (``scores`` already length-normalised)."""
        batch, beams = (int(d) for d in self.scores.shape)
        offered = int(scores.shape[1])
        padding = lucid.full(
            (batch * beams, 1), self._pad_id, dtype=lucid.int64, device=scores.device.type
        )
        held = lucid.cat([self.sequences, padding], dim=1)
        width = int(held.shape[1])
        table = lucid.cat(
            [held.reshape(batch, beams, width), found.sequences.reshape(batch, offered, width)],
            dim=1,
        ).reshape(batch * (beams + offered), width)
        merged = lucid.cat([self.scores, scores], dim=1)
        best = lucid.topk(merged, beams, dim=-1).indices.long()
        both = beams + offered
        lengths = lucid.cat([self.lengths, admitted.long() * generated], dim=1)
        done = lucid.cat([self.done.long(), admitted.long()], dim=1)
        self.sequences = _take(table, best, both)
        self.scores = _take(merged.reshape(-1), best, both).reshape(batch, beams)
        self.lengths = _take(lengths.reshape(-1), best, both).reshape(batch, beams)
        self.done = _take(done.reshape(-1), best, both).reshape(batch, beams).bool()

    def can_be_beaten(self, best_running: Tensor) -> Tensor:
        """``(B,)`` bool: whether a ``(B,)`` running score still beats the worst held."""
        worst = self.scores.amin(dim=-1, keepdim=True)
        worst = lucid.where(self.done, worst, _OUT)
        return (best_running.reshape(-1, 1) > worst).any(dim=-1)

    def best(self, wanted: int, prompt_length: int) -> Tensor:
        """The ``wanted`` best of each prompt, as ``(B * wanted, T)``, padded after their ends."""
        batch, beams = (int(d) for d in self.scores.shape)
        first = lucid.arange(wanted, device=self.scores.device.type).long()
        first = first.reshape(1, wanted).broadcast_to((batch, wanted))
        longest = int(_take(self.lengths.reshape(-1), first, beams).max().item())
        return _take(self.sequences, first, beams)[:, : prompt_length + longest]


@final
class _BeamSearch(_DecodeSearch):
    """Beam search (sampled when ``do_sample``) with a length penalty and early stopping."""

    __slots__ = ("_sampling", "_params")

    def __init__(self, sampling: _SamplingParams, params: _SearchParams) -> None:
        self._sampling = sampling
        self._params = params

    def _extend(
        self,
        decoder: _StepDecoder,
        step: int,
        running: Tensor,
        running_scores: Tensor,
        stop_length: int,
    ) -> _Candidates:
        """The candidates of one step: enough that ``num_beams`` of them can go on.

        The model is shown the whole prompt at step 0 and one token after it.
        """
        model_input = running if step == 0 else running[:, -1:]
        logits = decoder.next_logits(step, model_input, lambda: running)
        batch, beams = (int(d) for d in running_scores.shape)
        length, vocab = int(running.shape[1]), int(logits.shape[-1])
        log_probs = F.log_softmax(logits.float(), dim=-1)
        log_probs = _processed_scores(log_probs, lambda: running, length, self._sampling)
        total = log_probs.reshape(batch, beams, vocab) + running_scores.reshape(batch, beams, 1)
        total = total.reshape(batch, beams * vocab)
        ends_at = self._sampling.eos_ids or ()
        keep = min(max(2, 1 + len(ends_at)) * beams, beams * vocab)
        ranked = total
        if self._sampling.do_sample:
            # Gumbel top-k: a draw without replacement, in the order drawn.
            uniform = lucid.rand(tuple(total.shape), device=total.device.type)
            ranked = total - lucid.log(-lucid.log(uniform))
        picked = lucid.topk(ranked, keep, dim=-1).indices.long()
        tokens = (picked % vocab).reshape(-1, 1)
        sources = _take(
            lucid.arange(batch * beams, device=picked.device.type).long(), picked // vocab, beams
        )
        ends = lucid.zeros_like(picked).bool()
        if length + 1 >= stop_length:
            ends = ~ends
        for end_id in ends_at:
            ends = ends | (picked % vocab == end_id)
        return _Candidates(
            sequences=lucid.cat([running.index_select(0, sources), tokens], dim=1),
            scores=_take(total.reshape(-1), picked, beams * vocab).reshape(batch, keep),
            parents=sources,
            ends=ends,
        )

    def _finish(
        self, held: _Hypotheses, found: _Candidates, open_rows: Tensor, generated: int
    ) -> None:
        """Offer the candidates that end here among each prompt's ``num_beams`` best."""
        keep = int(found.scores.shape[1])
        rank = lucid.arange(keep, device=found.scores.device.type).long()
        admitted = found.ends & (rank < self._params.num_beams).reshape(1, keep)
        scores = found.scores / (generated**self._params.length_penalty)
        if self._params.early_stopping is True:
            scores = scores + held.done.all(dim=-1, keepdim=True).float() * _OUT
        scores = scores + (~open_rows).float().reshape(-1, 1) * _OUT
        scores = scores + (~admitted).float() * _OUT
        held.offer(found, scores, admitted, generated)

    def _improvable(
        self, held: _Hypotheses, best_running: Tensor, generated: int, stop_new: int
    ) -> Tensor:
        """``(B,)`` bool: whether a running beam could still enter the finished ones."""
        penalty = self._params.length_penalty
        longest = generated
        if self._params.early_stopping == "never" and penalty > 0.0:
            longest = stop_new
        return held.can_be_beaten(best_running / (longest**penalty))

    @override
    def run(self, decoder: _StepDecoder, prompts: Tensor, stop_length: int) -> Tensor:
        beams, device = self._params.num_beams, prompts.device.type
        rows, prompt_length = (int(d) for d in prompts.shape)
        batch = rows // beams
        wanted = self._params.num_return_sequences
        if batch == 0:
            return lucid.zeros((0, stop_length), dtype=lucid.int64, device=device)
        running = prompts.long()
        # One beam starts alive per prompt, or every beam would pick the same tokens.
        first = lucid.arange(beams, device=device).long().reshape(1, beams) == 0
        running_scores = (~first).float().broadcast_to((batch, beams)) * _OUT
        held = _Hypotheses(running, batch, beams, self._sampling.pad_id)
        open_rows = lucid.ones((batch,), dtype=lucid.int64, device=device).bool()
        for step in range(stop_length - prompt_length):
            found = self._extend(decoder, step, running, running_scores, stop_length)
            keep, generated = int(found.scores.shape[1]), step + 1
            onward = found.scores + found.ends.float() * _OUT
            chosen = lucid.topk(onward, beams, dim=-1)
            picks = chosen.indices.long()
            running = _take(found.sequences, picks, keep)
            running_scores = chosen.values
            self._finish(held, found, open_rows, generated)
            open_rows = open_rows & self._improvable(
                held, running_scores[:, 0], generated, stop_length - prompt_length
            )
            going = open_rows.any() & ~found.ends.all()
            if self._params.early_stopping is True:
                going = going & ~held.done.all()
            if not bool(going.item()):
                break
            decoder.reorder(_take(found.parents, picks, keep))
        return held.best(wanted, prompt_length)
