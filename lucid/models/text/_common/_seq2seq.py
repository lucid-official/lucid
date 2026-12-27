"""The decode loop the encoder-decoder text families share.

Transformer and T5 decode the same way once the encoder has run: seed
the target with a start token, ask the decoder for the next-token logits,
pick a token through the shared sampling primitives, and stop at the
length cap or when every row has emitted end-of-sequence.  What differs
is how a family turns a target prefix into logits, which it hands in as
a callable.
"""

from collections.abc import Callable, Collection
from typing import final

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models._mixins import _generation_token_ids, _validate_static_cache_bounds
from lucid.models._sampling import (
    _SamplingParams,
    _check_attention_mask,
    _check_prompt_ids,
    _check_token_range,
    _generation_vocab_size,
)
from lucid.models._search import _SearchParams
from lucid.models._utils._text import resolve_generation_length
from lucid.models._utils._token_ids import one_token_id
from lucid.models.text._common._config import LanguageModelConfig
from lucid.utils.cache import DynamicCache, EncoderDecoderCache, StaticCache

__all__ = ["NextTokenLogits", "seq2seq_generate", "seq2seq_entry", "seq2seq_expand"]

#: ``(tokens, cache, [cache_position]) -> (B, vocab)`` logits for the last target position.
#: With a cache ``tokens`` is the newest ``(B, 1)`` column and the cache
#: holds everything before it; without one it is the whole prefix.
type NextTokenLogits = Callable[..., Tensor]


def seq2seq_entry(
    config: LanguageModelConfig,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    *,
    max_length: int,
    max_new_tokens: int | None,
    use_cache: bool,
    max_cache_len: int | None,
    cache_implementation: str,
    fixed_positions: bool,
    added_rows: int,
    start_name: str,
    start_token_id: object,
    pads_with_start: bool,
    eos_token_id: int | Collection[int] | Tensor | None,
    pad_token_id: int | None,
    search: _SearchParams,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    repetition_penalty: float,
) -> tuple[int, int, _SamplingParams]:
    """Check an encoder-decoder ``generate`` call; return start id, length cap and sampling.

    The target starts as one token.  ``config`` fills in the end and pad ids the call
    left out, then the first end token pads, then the start token (``pads_with_start``)
    or 0.  A decoder with
    ``fixed_positions`` keeps a static cache within its position table.

    Parameters
    ----------
    config : LanguageModelConfig
        The model's config.
    input_ids, attention_mask : Tensor, Tensor or None
        The ``(B, S)`` source and its padding mask.
    max_length, max_new_tokens, cache_implementation : int, int or None, str
        As for ``generate``.
    start_name, start_token_id : str, int
        The first target token and the argument that names it.
    pads_with_start : bool
        Whether that token, not 0, is the pad of last resort.
    eos_token_id, pad_token_id : ids or None, int or None
        The end and pad ids of the call.
    search : _SearchParams
        The call's beams, sequences to return and minimum length, already checked.
    temperature, top_k, top_p, repetition_penalty : sampling knobs
        As for ``generate``.
    use_cache, max_cache_len, fixed_positions : bool, int or None, bool
        The KV cache, its capacity, and whether positions are bounded.
    added_rows : int
        Rows an adapter puts in front of the target in the decoder's cache.

    Returns
    -------
    tuple of (int, int, _SamplingParams)
        The start token, the target length (start included) and the sampling.

    Raises
    ------
    TypeError
        ``input_ids`` does not hold integers, or a token id is of the wrong type.
    ValueError
        The source is not ``(B, S)`` with ``S >= 1``, the mask does not match it,
        the cap leaves nothing to generate, a static cache cannot hold what is fed,
        or a knob or token id is out of range.
    """
    _check_prompt_ids("input_ids", input_ids)
    vocab_size = _generation_vocab_size(config)
    start = one_token_id("generate()", start_name, start_token_id)
    _check_token_range(start_name, (start,), vocab_size)
    eos, pad = _generation_token_ids(config, eos_token_id, pad_token_id)
    sampling = _SamplingParams(
        do_sample=search.do_sample, temperature=temperature, top_k=top_k, top_p=top_p,
        repetition_penalty=repetition_penalty, eos_token_id=eos, pad_token_id=pad,
        pad_fallback=start if pads_with_start else 0, dev=input_ids.device.type,
        cache_implementation=cache_implementation, vocab_size=vocab_size,
        # The target's one token is the prompt a minimum length counts from.
        min_length=search.min_length_floor(1), beams=search.num_beams > 1,
        # Up through the dataclass, this function, ``generate`` and ``no_grad``.
        pad_warning_depth=7 if int(input_ids.shape[0]) > 1 and attention_mask is None else None,
    )  # fmt: skip
    _check_attention_mask("input_ids", input_ids, attention_mask, pre_broadcast=True)
    cap = resolve_generation_length(max_length, max_new_tokens, 1, prompt_name="decoder_input_ids")
    if use_cache and cache_implementation in ("static", "compiled"):
        bounded = config if fixed_positions else None
        _validate_static_cache_bounds(bounded, max_cache_len, cap, added_rows)
    return start, cap, sampling


@final
class _Seq2SeqDecoder:
    """The decoder of an encoder-decoder as a search sees it: logits, and the cache rows."""

    __slots__ = ("_next_logits", "_cache", "_compiled", "_added_rows")

    def __init__(
        self,
        next_token_logits: NextTokenLogits,
        *,
        use_cache: bool,
        sampling: _SamplingParams,
        added_rows: int,
        capacity: int,
    ) -> None:
        cache_implementation = sampling.cache_implementation
        self._next_logits = next_token_logits
        self._added_rows = added_rows
        self._cache: EncoderDecoderCache | None = None
        self._compiled: Callable[[Tensor, Tensor], Tensor] | None = None
        if not use_cache:
            return
        self_cache = (
            StaticCache(max_cache_len=added_rows + capacity)
            if cache_implementation in ("static", "compiled")
            else DynamicCache()
        )
        cache = self._cache = EncoderDecoderCache(self_cache, DynamicCache())
        if cache_implementation == "compiled":
            from lucid.compile._entry.decode_step import compiled_decode_step

            self._compiled = compiled_decode_step(
                lambda tok, cp: next_token_logits(tok, cache, cp), cache
            )

    def next_logits(self, step: int, model_input: Tensor, prefix: Callable[[], Tensor]) -> Tensor:
        """``(B, vocab)`` logits for the token after the ``prefix()`` targets."""
        # The cache already holds every column but the newest.
        tokens = model_input if self._cache is not None else prefix()
        if self._compiled is None:
            return self._next_logits(tokens, self._cache)
        position = lucid.tensor([self._added_rows + step], device=tokens.device.type).long()
        return self._compiled(tokens, position)

    def reorder(self, parents: Tensor) -> None:
        """Make row ``i`` of both caches the row ``parents[i]`` was (beam search)."""
        if self._cache is not None:
            self._cache.reorder_cache(parents)


def seq2seq_expand(
    search: _SearchParams, memory: Tensor, attention_mask: Tensor | None
) -> tuple[Tensor, Tensor | None]:
    """The encoder output and source mask repeated for the rows each source is decoded as.

    Parameters
    ----------
    search : _SearchParams
        How many rows each source is run as.
    memory : Tensor
        ``(B, S, d)`` encoder output.
    attention_mask : Tensor or None
        Source padding mask.  One whose batch size is 1 already broadcasts over the
        rows and is left alone.

    Returns
    -------
    tuple of (Tensor, Tensor or None)
        The output and the mask over ``B * rows_per_prompt`` rows.
    """
    if attention_mask is not None and int(attention_mask.shape[0]) == int(memory.shape[0]):
        attention_mask = search.repeat_rows(attention_mask)
    return search.repeat_rows(memory), attention_mask


def seq2seq_generate(
    next_token_logits: NextTokenLogits,
    *,
    batch: int,
    device: str,
    start_token_id: int,
    max_length: int,
    use_cache: bool,
    sampling: _SamplingParams,
    search: _SearchParams,
    added_rows: int,
    max_cache_len: int | None = None,
) -> Tensor:
    """Unroll a decoder from ``start_token_id`` until ``max_length`` tokens.

    Parameters
    ----------
    next_token_logits : NextTokenLogits
        The family's decoder and head over the already-encoded source, its rows
        expanded by :func:`seq2seq_expand`.
    batch : int
        Number of sources.
    device : str
        Device the token rows live on.
    start_token_id : int
        First target token of every row.
    max_length : int
        Cap on the returned length, the start token included.
    use_cache : bool
        Decode one new token per step against an
        :class:`~lucid.utils.cache.EncoderDecoderCache` instead of
        re-reading the whole prefix.
    sampling : _SamplingParams
        Greedy or stochastic selection, end-of-sequence and padding ids, and the
        cache to decode with (``sampling.cache_implementation``): ``"dynamic"``
        uses :class:`~lucid.utils.cache.DynamicCache` for decoder
        self-attention; ``"static"`` uses a pre-allocated
        :class:`~lucid.utils.cache.StaticCache`; ``"compiled"`` pairs a
        self-attention :class:`~lucid.utils.cache.StaticCache` with
        :func:`~lucid.compile._entry.decode_step.compiled_decode_step` so
        each decode step runs through a single cached executable.
    search : _SearchParams
        Beams and sequences to return; picks the loop that runs.
    added_rows : int
        Rows an adapter puts in front of the target in the self-attention cache;
        the cache gets slots for them and each position counts past them.
    max_cache_len : int or None, optional, keyword-only
        Self-attention buffer capacity for ``"static"`` or ``"compiled"``,
        ``added_rows`` not counted; defaults to ``max_length``.

    Returns
    -------
    Tensor
        ``(batch * num_return_sequences, T_out)`` int64 target tokens,
        ``T_out <= max_length``.  A row that emitted end-of-sequence is padded
        with ``sampling.pad_token_id`` while the others finish.
    """
    decoder = _Seq2SeqDecoder(
        next_token_logits,
        use_cache=use_cache,
        sampling=sampling,
        added_rows=added_rows,
        capacity=max_length if max_cache_len is None else max_cache_len,
    )
    rows = batch * search.rows_per_prompt
    starts = lucid.full((rows, 1), start_token_id, dtype=lucid.int64, device=device)
    return search.strategy(sampling).run(decoder, starts, max_length)
