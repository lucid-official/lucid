"""Shared next-token selection primitives for autoregressive generation.

These are the cache- and family-agnostic building blocks of every
:meth:`generate` loop in the model zoo — :class:`CausalLMMixin` (decoder-only)
and ``TransformerForSeq2SeqLM`` (encoder-decoder) both drive their token
selection through :func:`_select_next_ondevice`, so greedy / temperature /
top-k / top-p / repetition-penalty sampling behaves identically regardless of
model family or cache implementation.

Every primitive is fully on-device (no per-element CPU round-trip): the logit
filters, the multinomial draw, AND the finish/EOS/pad bookkeeping are single
fused tensor expressions.  :func:`_select_next_ondevice` keeps the running
``finished`` flags as a ``(B,)`` GPU bool tensor and emits the next token row
without ever pulling a scalar to the host — so a decode step costs a few tensor
ops and (only when an EOS id is set) a single all-finished reduction per step,
not ``B`` ``.item()`` syncs.  This matters most for batched generation, where the
old per-row ``.item()`` loop drained the GPU ``B`` times every token.

The module also owns the argument checks of those loops: the prompt and its
mask, the special-token ids and the sampling knobs.  They follow the
reference text-generation library's: what it rejects with a ``ValueError`` is
rejected here with its message, and what it reads as "off" (``top_k=0``,
``top_p=1.0``, ``temperature=1.0``, ``repetition_penalty=1.0``) is off here.
:class:`_SamplingParams` runs every check once, where the params are built --
first thing in each ``generate``, so a bad argument is refused before any work
and even when nothing is generated.
"""

import warnings
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import TypeGuard

import lucid
from lucid._operands import _promotion
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models._utils._token_ids import one_token_id, token_id_values

#: The ``cache_implementation`` names a decode loop knows how to build.
_CACHE_IMPLEMENTATIONS: tuple[str, ...] = ("dynamic", "static", "compiled")


def _is_real(value: object) -> TypeGuard[int | float]:
    """A number the sampling knobs take: an ``int`` or ``float``, never a ``bool``.

    The reference insists on ``float`` for ``temperature`` / ``repetition_penalty``
    and so refuses ``temperature=2``.  Here an ``int`` is as good as the ``float``
    the signature declares; a ``bool`` is a flag that landed in the wrong place.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_temperature(temperature: object) -> None:
    """Reject a ``temperature`` that is not a strictly positive number (NaN included)."""
    if _is_real(temperature) and temperature > 0:
        return
    message = (
        f"`temperature` (={temperature}) has to be a strictly positive float, "
        "otherwise your next token scores will be invalid."
    )
    if _is_real(temperature) and temperature == 0:
        message += " If you're looking for greedy decoding strategies, set `do_sample=False`."
    raise ValueError(message)


def _check_top_k(top_k: object) -> None:
    """Accept ``None`` and ``0`` (the filter is off) or a positive ``int``; reject the rest."""
    if top_k is None:
        return
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError(f"`top_k` has to be a strictly positive integer, but is {top_k}")


def _check_top_p(top_p: object) -> None:
    """Accept ``None`` or a number in ``[0, 1]`` (``1`` is off, ``0`` keeps only the argmax)."""
    if top_p is None:
        return
    if not (_is_real(top_p) and 0 <= top_p <= 1):  # NaN fails the comparison
        raise ValueError(f"`top_p` has to be a float > 0 and < 1, but is {top_p}")


def _check_repetition_penalty(penalty: object) -> None:
    """Reject a repetition penalty that is not a strictly positive number (NaN included)."""
    if not (_is_real(penalty) and penalty > 0):
        raise ValueError(f"`penalty` has to be a strictly positive float, but is {penalty}")


def _check_cache_implementation(cache_implementation: object) -> None:
    """Reject a ``cache_implementation`` the decode loops do not know.

    Checked whether or not a cache is used: a misspelt name is a mistake either way, and
    the reference refuses it at the same point.
    """
    if cache_implementation not in _CACHE_IMPLEMENTATIONS:
        raise ValueError(
            f"Invalid `cache_implementation` ({cache_implementation}). "
            f"Choose one of: {_CACHE_IMPLEMENTATIONS}"
        )


def _check_prompt_ids(name: str, ids: object) -> None:
    """Refuse a prompt (or source) that is not a ``(B, T)`` integer tensor with ``T >= 1``.

    A batch of no rows is a prompt: every generation of it is empty.  A row of no
    tokens is not: there is nothing to continue from.
    """
    if not isinstance(ids, Tensor):
        raise TypeError(f"generate(): {name} must be a Tensor, got {type(ids).__name__}")
    if ids.ndim != 2:
        raise ValueError(f"generate(): {name} must be 2-D (B, T), got shape {tuple(ids.shape)}")
    if not _promotion.is_integer(ids._impl.dtype):
        raise TypeError(f"generate(): {name} must hold integer token ids, got {ids.dtype}")
    if int(ids.shape[1]) == 0:
        raise ValueError(f"generate(): {name} is empty, shape {tuple(ids.shape)}")


def _check_attention_mask(
    name: str, ids: Tensor, attention_mask: Tensor | None, *, pre_broadcast: bool = False
) -> None:
    """Refuse a padding mask that is not the shape, or on the device, of ``ids``.

    With ``pre_broadcast`` a mask of rank above 2 keeps its shape unchecked: a model
    that reads masks through ``extended_attention_mask`` takes one already broadcast.
    """
    if attention_mask is None:
        return
    owned_elsewhere = pre_broadcast and attention_mask.ndim > 2
    if not owned_elsewhere and tuple(attention_mask.shape) != tuple(ids.shape):
        raise ValueError(
            f"generate(): attention_mask must have the shape of {name} "
            f"{tuple(ids.shape)}, got {tuple(attention_mask.shape)}"
        )
    if attention_mask.device.type != ids.device.type:
        raise ValueError(
            f"generate(): attention_mask is on {attention_mask.device.type} but "
            f"{name} is on {ids.device.type}"
        )


def _generation_vocab_size(config: object) -> int | None:
    """The number of rows the generated ids index, or ``None`` for a config that does not say."""
    size = getattr(config, "token_vocab_size", getattr(config, "vocab_size", None))
    return None if size is None else int(size)


def _check_token_range(name: str, ids: tuple[int, ...], vocab_size: int | None) -> None:
    """Refuse an id that is no row of the vocabulary: it would never be drawn, or not be embeddable."""
    if vocab_size is None or all(0 <= i < vocab_size for i in ids):
        return
    raise ValueError(f"generate(): {name} must be a token id in [0, {vocab_size}), got {ids}")


@dataclass(frozen=True, slots=True)
class _SamplingParams:
    r"""Bundle of the decode knobs shared by the eager and compiled loops (so
    both paths sample identically): next-token selection, and the name of the
    cache the loop decodes with.

    Built once per ``generate`` call, and the one place the knobs are checked
    (``ValueError``, with the reference's messages):

    * ``cache_implementation`` must be one of ``"dynamic"``, ``"static"`` and
      ``"compiled"``, whether or not a cache is used.
    * ``repetition_penalty`` must be a strictly positive number, greedy or not;
      ``1.0`` is off.
    * Under ``do_sample`` only: ``temperature`` strictly positive (``1.0`` is
      off); ``top_k`` ``None``, ``0`` (off) or a positive ``int``; ``top_p``
      ``None`` or in ``[0, 1]`` (``1.0`` is off, ``0.0`` keeps just the argmax).
      Greedy decoding never reads them, so it does not check them either.
    * ``eos_token_id`` is one id or a collection of them (see
      :func:`~lucid.models._utils._token_ids.token_id_values`); generation of a row
      stops at any.  ``pad_token_id`` is one id.  Both must be rows of
      ``vocab_size``.

    ``eos_ids`` and ``pad_id`` are what the loops read.  With no ``pad_token_id``
    the first end token pads, and ``pad_fallback`` when there is none either.
    ``pad_warning_depth`` is the ``stacklevel`` that reaches the caller of
    ``generate``; it is given to warn about the former, as the reference does for
    a batch with no attention mask.
    """

    do_sample: bool
    temperature: float
    top_k: int | None
    top_p: float | None
    repetition_penalty: float
    eos_token_id: int | Collection[int] | Tensor | None
    pad_token_id: int | None
    dev: str
    cache_implementation: str
    vocab_size: int | None = None
    pad_fallback: int = 0
    pad_warning_depth: int | None = None
    #: No row may end while its sequence is shorter than this.
    min_length: int = 0
    #: Whether beam search reads the scores: a filter then keeps tokens to spare.
    beams: bool = False
    eos_ids: tuple[int, ...] | None = field(init=False)
    pad_id: int = field(init=False)
    #: ``(1, k)`` on ``dev`` when there are several end tokens, so a step compares on device.
    eos_row: Tensor | None = field(init=False)

    def _set_token_ids(self) -> None:
        eos_ids: tuple[int, ...] | None = None
        if self.eos_token_id is not None:
            given = token_id_values("generate()", "eos_token_id", self.eos_token_id)
            eos_ids = tuple(dict.fromkeys(given if isinstance(given, tuple) else (given,)))
            _check_token_range("eos_token_id", eos_ids, self.vocab_size)
        if self.pad_token_id is not None:
            pad_id = one_token_id("generate()", "pad_token_id", self.pad_token_id)
            _check_token_range("pad_token_id", (pad_id,), self.vocab_size)
        elif eos_ids is None:
            pad_id = self.pad_fallback
        else:
            pad_id = eos_ids[0]
            if self.pad_warning_depth is not None:
                warnings.warn(
                    "generate(): neither attention_mask nor pad_token_id was given for a "
                    f"batched input; finished rows are padded with the end token {pad_id}. "
                    "Pass attention_mask if the prompts are padded.",
                    UserWarning,
                    stacklevel=self.pad_warning_depth,
                )
        eos_row = None
        if eos_ids is not None and len(eos_ids) > 1:
            eos_row = lucid.tensor([list(eos_ids)], dtype=lucid.int64, device=self.dev)
        object.__setattr__(self, "eos_ids", eos_ids)
        object.__setattr__(self, "pad_id", pad_id)
        object.__setattr__(self, "eos_row", eos_row)

    def __post_init__(self) -> None:
        self._set_token_ids()
        _check_cache_implementation(self.cache_implementation)
        _check_repetition_penalty(self.repetition_penalty)
        if not self.do_sample:
            return
        _check_temperature(self.temperature)
        _check_top_k(self.top_k)
        _check_top_p(self.top_p)

    @property
    def min_keep(self) -> int:
        """The fewest tokens a filter leaves: under beams, one more than there are end tokens."""
        return max(2, len(self.eos_ids or ()) + 1) if self.beams else 1

    def stops_early(self, finished: Tensor) -> bool:
        r"""Whether a decode loop may stop before its length cap, given the ``(B,)`` ``finished`` flags.

        It may once an end-of-sequence id is set and every row has emitted it.
        An empty batch has no row to wait for, and ``all`` of nothing is true, so
        it never stops early: it runs to the cap, as it does with no EOS id, and
        the shape of the result does not depend on whether one was given.
        """
        if self.eos_ids is None or int(finished.shape[0]) == 0:
            return False
        return bool(lucid.all(finished).item())


def _ban_tokens(scores: Tensor, ids: tuple[int, ...]) -> Tensor:
    """``scores`` with the columns ``ids`` set to ``-inf``."""
    position = lucid.arange(int(scores.shape[-1]), device=scores.device.type).long()
    banned = position == ids[0]
    for token_id in ids[1:]:
        banned = banned | (position == token_id)
    return lucid.where(banned.reshape(1, -1), lucid.full_like(scores, float("-inf")), scores)


def _processed_scores(
    scores: Tensor, prefix: Callable[[], Tensor], length: int, params: _SamplingParams
) -> Tensor:
    r"""Apply the repetition penalty, the minimum length and, under ``do_sample``, the filters.

    Parameters
    ----------
    scores : Tensor
        ``(B, vocab)`` logits, or log-probabilities under beam search.
    prefix : callable
        Returns the ``(B, length)`` tokens so far; only the penalty asks for them.
    length : int
        Length of the running sequences, prompt included.
    params : _SamplingParams
        Shared sampling configuration.

    Returns
    -------
    Tensor
        ``(B, vocab)`` scores to take the argmax of, or to sample from.
    """
    if params.repetition_penalty != 1.0:
        scores = _apply_repetition_penalty(scores, prefix(), params.repetition_penalty)
    if params.eos_ids is not None and length < params.min_length:
        scores = _ban_tokens(scores, params.eos_ids)
    if not params.do_sample:
        return scores
    if params.temperature != 1.0:
        scores = scores / params.temperature
    if params.top_k is not None and params.top_k != 0:  # 0 turns the filter off
        scores = _top_k_filter(scores, max(params.top_k, params.min_keep))
    if params.top_p is not None and params.top_p < 1.0:  # 1.0 keeps every token
        scores = _top_p_filter(scores, params.top_p, params.min_keep)
    return scores


def _next_token(next_logits: Tensor, out_tokens: list[Tensor], params: _SamplingParams) -> Tensor:
    r"""Compute the ``(B,)`` next-token ids (before finish/pad masking), on device.

    Processes the scores (see :func:`_processed_scores`), then takes the greedy
    ``argmax`` or draws one token.  Returns a ``(B,)`` long tensor; no host
    round-trip.

    Parameters
    ----------
    next_logits : Tensor
        ``(B, vocab)`` logits at the current step.
    out_tokens : list[Tensor]
        Running list of ``(B,)`` token rows.
    params : _SamplingParams
        Shared sampling configuration.

    Returns
    -------
    Tensor
        ``(B,)`` sampled / argmaxed token ids on ``params.dev``.
    """
    scores = _processed_scores(
        next_logits, lambda: lucid.stack(out_tokens, dim=1), len(out_tokens), params
    )
    if not params.do_sample:
        return lucid.argmax(scores, dim=-1)  # (B,)
    probs = F.softmax(scores, dim=-1)  # (B, vocab)
    return _multinomial_one(probs, device=params.dev)


def _select_next_ondevice(
    next_logits: Tensor, out_tokens: list[Tensor], finished: Tensor, params: _SamplingParams
) -> Tensor:
    r"""On-device next-token selection — append the row, return updated finished.

    Replaces the old per-row ``int(next_tok[b].item())`` loop with pure tensor
    ops: already-finished rows emit ``pad_id``; a row that newly draws one of
    ``eos_ids`` keeps that EOS token and is marked finished for the *next*
    step.  Appends the emitted ``(B,)`` row (a GPU tensor) to ``out_tokens`` and
    returns the updated ``(B,)`` bool ``finished`` tensor — no host sync.

    Parameters
    ----------
    next_logits : Tensor
        ``(B, vocab)`` logits at the current step.
    out_tokens : list[Tensor]
        Running list of ``(B,)`` token rows; the emitted row is appended.
    finished : Tensor
        ``(B,)`` bool tensor of per-row completion flags (before this step).
    params : _SamplingParams
        Shared sampling configuration.

    Returns
    -------
    Tensor
        Updated ``(B,)`` bool ``finished`` tensor.  The caller decides when to
        reduce it to a host bool for early-stop (only needed when an EOS id is
        set; otherwise generation runs the full length with zero per-step syncs).
    """
    next_tok = _next_token(next_logits, out_tokens, params)
    # Mask via integer arithmetic, not ``where``: a bool-condition ``where`` with
    # int64 branches is unsupported on the CPU backend, whereas int mul/add work
    # on both CPU and Metal.  ``keep`` is 1 on live rows, ``drop`` 1 on finished
    # rows ⇒ finished rows emit ``pad_token_id``, others emit their token.
    keep = (~finished).long()
    drop = finished.long()
    emit = next_tok * keep + params.pad_id * drop
    if params.eos_ids is not None:
        if params.eos_row is None:
            is_end = next_tok == params.eos_ids[0]
        else:
            is_end = (next_tok.reshape(-1, 1) == params.eos_row).any(dim=1)
        finished = finished | (is_end & (~finished))
    out_tokens.append(emit)
    return finished


def _apply_repetition_penalty(logits: Tensor, prefix: Tensor, penalty: float) -> Tensor:
    r"""Multiply logits of tokens already in ``prefix`` by ``1 / penalty``
    (or ``penalty`` if the logit is negative).

    Parameters
    ----------
    logits : Tensor
        ``(B, vocab)`` next-token logits.
    prefix : Tensor
        ``(B, T)`` int tokens generated so far.
    penalty : float
        Strictly positive float; ``> 1`` discourages repetition and
        ``< 1`` encourages it.

    Returns
    -------
    Tensor
        Adjusted ``(B, vocab)`` logits.

    Notes
    -----
    Convention popularised by the wider ML ecosystem: positive logits
    shrink toward 0, negative logits grow more negative — both directions
    push the affected token's probability down.

    ``prefix`` is every token of the running sequence, pad ids included, and
    no attention mask is consulted.  A left-padded prompt therefore penalises
    its pad id like any other seen token.  That is deliberate: the reference's
    processor takes the same ``input_ids`` (pads and all) and does the same, so a
    padded batch matches it row for row.

    Fully vectorised (no per-element CPU round-trip): the seen-token mask is
    built by scattering the prefix ids into a ``(B, vocab)`` indicator, then the
    penalty is applied with two element-wise ``where``s.
    """
    B = int(logits.shape[0])
    vocab = int(logits.shape[1])
    dev = logits.device.type
    # (B, vocab) indicator of tokens already present in the prefix.
    seen = lucid.scatter(
        lucid.zeros((B, vocab), device=dev), -1, prefix, lucid.ones_like(prefix).float()
    )
    penalized = lucid.where(logits > 0, logits / penalty, logits * penalty)
    return lucid.where(seen > 0, penalized, logits)


def _filtered_like(logits: Tensor) -> Tensor:
    """What a logit filter writes over a dropped token.

    ``-1e9``, or ``-inf`` for a dtype that cannot hold it (float16).
    """
    value = -1e9 if lucid.finfo(logits.dtype).max >= 1e9 else float("-inf")
    return lucid.full_like(logits, value)


def _top_k_filter(logits: Tensor, k: int) -> Tensor:
    r"""Set every logit outside the per-row top-K to ``-inf``.

    Parameters
    ----------
    logits : Tensor
        ``(B, vocab)`` logits.
    k : int
        Number of tokens to retain per row, ``>= 1`` (``_next_token`` never
        asks for ``0``, which switches the filter off).  If ``k >= vocab``,
        ``logits`` is returned unchanged.

    Returns
    -------
    Tensor
        Masked logits where non-top-K entries are replaced with a very
        large negative number (``-1e9``).
    """
    B = int(logits.shape[0])
    vocab = int(logits.shape[1])
    if k >= vocab:
        return logits
    # The k-th largest logit per row is the keep threshold; mask everything
    # strictly below it.  Vectorised — one ``topk`` + one ``where``.
    values, _ = lucid.topk(logits, k, dim=-1)
    threshold = values[:, k - 1 : k].broadcast_to((B, vocab))
    return lucid.where(logits >= threshold, logits, _filtered_like(logits))


def _top_p_filter(logits: Tensor, p: float, min_keep: int = 1) -> Tensor:
    r"""Nucleus (top-p) filtering — keep the smallest token set with
    cumulative softmax probability ≥ ``p``.

    Parameters
    ----------
    logits : Tensor
        ``(B, vocab)`` logits.
    p : float
        Cumulative probability threshold in ``[0, 1]``; ``0`` keeps only the
        most likely token.
    min_keep : int, default=1
        The most likely this many tokens are kept whatever ``p`` says.

    Returns
    -------
    Tensor
        Masked logits where tokens outside the nucleus are set to
        ``-1e9``.

    Notes
    -----
    Vectorised: sort descending, take the cumulative softmax, keep every token
    whose *exclusive-prefix* cumulative probability is ``< p`` (so the token
    that crosses the threshold is itself kept, and the highest-probability token
    is always kept), then scatter the mask back to the original token order via
    the inverse permutation.  The head of the sort has an empty prefix, so it is
    kept for every ``p``, ``0`` included, rather than leaving a row with nothing.
    """
    sorted_vals = lucid.flip(lucid.sort(logits, dim=-1).values, -1)
    sorted_idx = lucid.flip(lucid.argsort(logits, dim=-1), -1)
    sorted_probs = F.softmax(sorted_vals, dim=-1)
    exclusive_cdf = lucid.cumsum(sorted_probs, dim=-1) - sorted_probs
    keep = (exclusive_cdf < p) | (exclusive_cdf <= 0.0)
    if min_keep > 1:
        rank = lucid.arange(int(logits.shape[-1]), device=logits.device.type).long()
        keep = keep | (rank < min_keep).reshape(1, -1)
    masked = lucid.where(keep, sorted_vals, _filtered_like(sorted_vals))
    # Undo the sort: gather by the inverse permutation back to token order.
    inverse = lucid.argsort(sorted_idx, dim=-1)
    return lucid.gather(masked, -1, inverse)


def _multinomial_one(probs: Tensor, *, device: str) -> Tensor:
    r"""Draw exactly one token per row from a categorical distribution.

    Parameters
    ----------
    probs : Tensor
        ``(B, vocab)`` non-negative probability tensor — rows should sum
        to 1.
    device : str, keyword-only
        Device string to allocate the random draws on.

    Returns
    -------
    Tensor
        ``(B,)`` long tensor of sampled token ids.

    Notes
    -----
    Vectorised inverse-CDF on a single uniform draw per row, computed entirely
    on device: the sampled index is the first token of positive probability
    whose cumulative sum exceeds the draw.  A token of probability zero is
    never returned -- not at a draw of exactly 0, and not when the draw lands
    above a last cumulative value rounded below 1, which takes the last token
    of positive probability.
    """
    B = int(probs.shape[0])
    vocab = int(probs.shape[1])
    u = lucid.rand((B,), device=device).reshape(B, 1).broadcast_to((B, vocab))
    possible = probs > 0
    position = lucid.arange(vocab, device=device).long().reshape(1, vocab).broadcast_to((B, vocab))
    absent = lucid.full_like(position, vocab)
    hit = possible & (lucid.cumsum(probs, dim=-1) > u)
    first = lucid.where(hit, position, absent).amin(dim=-1)
    last = lucid.where(possible, position, lucid.zeros_like(position)).amax(dim=-1)
    return lucid.where(first < vocab, first, last)
