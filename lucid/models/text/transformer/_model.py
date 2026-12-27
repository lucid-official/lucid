"""Original Transformer model (Vaswani et al., 2017) — encoder-decoder seq2seq.

The bare paper architecture — six-layer encoder + six-layer decoder, sinusoidal
positional encoding, multi-head attention, position-wise FFN.  Public API
mirrors the rest of :mod:`lucid.models.text` (BERT / GPT / GPT-2 / RoFormer)
so callers move between families with no extra ceremony.

Task heads
----------
    TransformerModel                     — bare encoder-decoder trunk
    TransformerForSeq2SeqLM              — translation / summarisation head
    TransformerForSequenceClassification — encoder-only sentence classifier
    TransformerForTokenClassification    — encoder-only per-token classifier

Generation
----------
``TransformerForSeq2SeqLM.generate`` performs greedy / sampled decoding by
running the encoder once and unrolling the decoder one token at a time.  It
does **not** reuse :class:`lucid.models._mixins.CausalLMMixin` because that mixin
is decoder-only — encoder-decoder semantics differ enough to warrant a
local implementation.
"""

import math
from dataclasses import dataclass, replace
from collections.abc import Collection
from typing import ClassVar, Protocol, override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models._base import PretrainedModel
from lucid.models._tasks import (
    LanguageModelingModel,
    SequenceClassificationModel,
    TokenClassificationModel,
)
from lucid.models._mixins import MaskedLMMixin, _added_cache_rows
from lucid.models._search import _SearchParams
from lucid.models._output import (
    ModelOutput,
    TokenClassificationOutput,
    SequenceClassificationOutput,
    Seq2SeqLMOutput,
)
from lucid.models.text._common._seq2seq import seq2seq_entry, seq2seq_expand, seq2seq_generate
from lucid.models.text.transformer._config import _LAYER_ACTIVATIONS, TransformerConfig
from lucid.models._utils._attention_mask import attention_bias, causal_keep
from lucid.models._utils._classification import classification_loss
from lucid.nn.functional.attention import _causal_additive_mask
from lucid.utils.cache import Cache, EncoderDecoderCache, StaticCache

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _causal_mask(T: int, device: str) -> Tensor:
    """``(T, T)`` additive mask: ``0`` on / below the diagonal, ``-inf`` above.

    Plugs into :class:`lucid.nn.Transformer` as ``tgt_mask`` so the decoder
    cannot attend to future positions during training.
    """
    return attention_bias(causal_keep(T, device))


def _key_padding_to_kpm(mask: Tensor | None) -> Tensor | None:
    """Convert HF-style 0/1 padding mask to ``nn.Transformer`` key_padding_mask.

    HF convention: ``1`` = attend, ``0`` = ignore.
    nn.Transformer convention: ``True`` = ignore, ``False`` = attend.
    """
    if mask is None:
        return None
    return mask.float() == 0.0


def _activation(config: TransformerConfig) -> str:
    """``hidden_act`` mapped onto the set the stock encoder layers accept."""
    return _LAYER_ACTIVATIONS[config.hidden_act]


def _check_length(length: int, max_positions: int) -> None:
    if length > max_positions:
        raise ValueError(
            f"Sequence length {length} exceeds max_position_embeddings {max_positions}"
        )


type _Mask = Tensor | None


class _Position(Protocol):
    """How a trunk numbers the rows of a stack's input: ``position(embeddings, past, cache_position)``."""

    def __call__(
        self, embeddings: Tensor, past: int, cache_position: Tensor | None = None
    ) -> Tensor: ...


def _is_trunk_call(rows: _Mask, embeddings: _Mask, position: object, *others: object) -> bool:
    """Whether a stack is called as the trunk calls it, or as its ``lucid.nn`` parent is.

    The trunk gives ``embeddings`` with ``position``; the parent's call gives ``rows``
    (``src`` / ``tgt``) and none of the trunk's arguments.  Anything else is refused.
    """
    if rows is None and embeddings is not None and position is not None:
        return True
    if rows is None or any(value is not None for value in (embeddings, position, *others)):
        raise TypeError(
            "a Transformer stack takes its input rows as its lucid.nn class does, without "
            "embeddings, position, attention_mask or cache; those are for the model's own calls"
        )
    return False


class _Encoder(nn.TransformerEncoder):
    """``nn.TransformerEncoder`` that also takes rows the trunk has not numbered yet.

    With ``embeddings`` and ``position`` the call is the trunk's: ``embeddings`` are
    scaled token rows, positions and dropout are added here (so rows put in front of
    them are numbered with them), and ``attention_mask`` is ``(B, S)``, 1 for a token.
    Without them the call is ``nn.TransformerEncoder``'s own.
    """

    @override
    def forward(
        self,
        src: Tensor | None = None,
        mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool | None = None,
        *,
        embeddings: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position: _Position | None = None,
    ) -> Tensor:
        if _is_trunk_call(src, embeddings, position, attention_mask):
            assert embeddings is not None and position is not None
            src = position(embeddings, 0)
            src_key_padding_mask = _key_padding_to_kpm(attention_mask)
        assert src is not None
        return super().forward(src, mask, src_key_padding_mask, is_causal)


class _Decoder(nn.TransformerDecoder):
    """``nn.TransformerDecoder`` that also takes rows the trunk has not numbered yet.

    With ``embeddings`` and ``position`` the call is the trunk's: positions count on from the length of
    ``cache`` (a prefix's rows among them), the causal mask follows, and
    ``attention_mask`` and ``memory_mask`` are padding masks, 1 for a token.
    Without them the call is ``nn.TransformerDecoder``'s own.
    """

    #: How many positions the trunk's table holds; set where the stack is built.
    max_positions: int

    @override
    def forward(
        self,
        tgt: _Mask = None,
        memory: _Mask = None,
        tgt_mask: _Mask = None,
        memory_mask: _Mask = None,
        tgt_key_padding_mask: _Mask = None,
        memory_key_padding_mask: _Mask = None,
        tgt_is_causal: bool | None = None,
        memory_is_causal: bool = False,
        *,
        past_key_value: Cache | None = None,
        use_cache: bool = False,
        cache_position: Tensor | None = None,
        embeddings: _Mask = None,
        attention_mask: _Mask = None,
        cache: EncoderDecoderCache | None = None,
        position: _Position | None = None,
    ) -> Tensor:
        if memory is None:
            raise TypeError("the decoder needs memory, the encoder's output")
        if _is_trunk_call(tgt, embeddings, position, attention_mask, cache):
            assert embeddings is not None and position is not None
            past_key_value, use_cache = cache, cache is not None
            tgt, tgt_mask, cache_position = _numbered(
                embeddings, position, cache, cache_position, self.max_positions
            )
            tgt_key_padding_mask = _key_padding_to_kpm(attention_mask)
            memory_key_padding_mask = _key_padding_to_kpm(memory_mask)
            memory_mask = None
        assert tgt is not None
        return super().forward(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_is_causal,
            memory_is_causal,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
        )


def _numbered(
    embeddings: Tensor,
    position: _Position,
    cache: EncoderDecoderCache | None,
    cache_position: Tensor | None,
    max_positions: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """The decoder's input with positions, its causal mask, and where a static cache writes."""
    length = int(embeddings.shape[1])
    device = embeddings.device.type
    past = cache.get_seq_length() if cache is not None else 0
    self_cache = cache.self_attention_cache if cache is not None else None
    if isinstance(self_cache, StaticCache):
        from lucid._runtime._engine_scope import untraced
        from lucid.compile._entry.decode_step import is_compiled_decode_tracing

        if cache_position is None:
            _check_length(past + length, max_positions)
            cache_position = lucid.arange(past, past + length, device=device).long()
        rows = position(embeddings, past, cache_position)
        keys = self_cache.max_cache_len if is_compiled_decode_tracing() else past + length
        with untraced():
            every = _causal_additive_mask(self_cache.max_cache_len, keys, 0, rows.dtype, device)
        return rows, every.index_select(0, cache_position.reshape(-1)), cache_position
    rows = position(embeddings, past)
    mask: Tensor | None = None
    if past == 0:
        mask = _causal_mask(length, device=device)
    elif length > 1:  # one new token sees the whole cached history
        mask = _causal_additive_mask(length, past + length, past, rows.dtype, device)
    return rows, mask, cache_position


class _EncoderStack(nn.Module):
    """The encoder half of ``nn.Transformer``, for encoder-only heads.

    Holds the stack as ``encoder`` so its state-dict keys match the
    encoder-decoder trunk's ``transformer.encoder.*`` exactly.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.encoder = _encoder(config)


def _layer[L: (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)](
    kind: type[L], config: TransformerConfig
) -> L:
    return kind(
        d_model=config.hidden_size,
        nhead=config.num_attention_heads,
        dim_feedforward=config.intermediate_size,
        dropout=config.hidden_dropout,
        attention_dropout=config.attention_dropout,
        activation=_activation(config),
        batch_first=True,
        layer_norm_eps=config.layer_norm_eps,
    )


def _encoder(config: TransformerConfig) -> _Encoder:
    layer = _layer(nn.TransformerEncoderLayer, config)
    norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    return _Encoder(layer, config.num_hidden_layers, norm=norm)


def _decoder_stack(config: TransformerConfig) -> _Decoder:
    layer = _layer(nn.TransformerDecoderLayer, config)
    norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    decoder = _Decoder(layer, config.num_decoder_layers, norm=norm)
    decoder.max_positions = config.max_position_embeddings
    return decoder


# ─────────────────────────────────────────────────────────────────────────────
# Bare encoder-decoder trunk
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class TransformerModelOutput(ModelOutput):
    r"""Output of the bare encoder-decoder trunk (no LM head).

    Attributes
    ----------
    last_hidden_state : Tensor
        Decoder hidden states, shape ``(B, T_dec, d_model)``.
    encoder_last_hidden_state : Tensor
        Encoder memory, shape ``(B, T_src, d_model)``.

    Notes
    -----
    The trunk used to return :class:`Seq2SeqLMOutput` with the decoder
    hidden states parked in its ``logits`` field.  Those are activations
    of width ``d_model``, not scores over a vocabulary, and a caller that
    softmaxed them — as the name invites — got a distribution over
    hidden units.  :class:`TransformerForSeq2SeqLM` is the model that
    produces real logits.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.text.transformer._model import (
    ...     TransformerModelOutput,
    ... )
    >>> out = TransformerModelOutput(
    ...     last_hidden_state=lucid.zeros(1, 32, 512),
    ...     encoder_last_hidden_state=lucid.zeros(1, 128, 512),
    ... )
    >>> out.last_hidden_state.shape, out.encoder_last_hidden_state.shape
    ((1, 32, 512), (1, 128, 512))

    ``TransformerModel(cfg)(input_ids, decoder_input_ids)`` returns this
    type. The two lengths differ because the decoder is partway through a
    sequence the encoder has already read in full.
    """

    last_hidden_state: Tensor
    encoder_last_hidden_state: Tensor


class TransformerModel(PretrainedModel):
    r"""Bare Vaswani encoder-decoder Transformer trunk.

    Implements the canonical seq2seq architecture of Vaswani, Shazeer,
    Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin, 2017.  A
    stack of :math:`N` encoder layers (multi-head self-attention + FFN)
    processes the source ``input_ids``; a stack of :math:`N` decoder
    layers (masked self-attention + cross-attention + FFN) consumes the
    right-shifted ``decoder_input_ids`` and the encoder memory.  Token
    embeddings are scaled by :math:`\sqrt{d_{\text{model}}}` and combined
    with sinusoidal positional encodings before the trunk.

    Forward inputs / outputs follow the :class:`Seq2SeqLMOutput` contract.
    For task-specific outputs use the ``TransformerForXxx`` wrappers; this
    bare trunk is exposed so callers needing raw decoder hidden states
    (e.g. for custom heads) can skip the default LM projection.

    Parameters
    ----------
    config : TransformerConfig
        Hyperparameters controlling vocabularies, depth, width, head count,
        max sequence length, and the ``share_embeddings`` /
        ``tie_word_embeddings`` toggles.

    Attributes
    ----------
    src_tok_emb : nn.Embedding
        Source-side token embedding of shape ``(vocab_size, d_model)``.
    tgt_tok_emb : nn.Embedding
        Target-side token embedding.  Identical object as ``src_tok_emb``
        when ``config.share_embeddings`` is ``True``.
    positional_encoding : nn.SinusoidalEmbedding
        Fixed sinusoidal positional encoding of size
        ``(max_position_embeddings, d_model)`` (Vaswani 2017 §3.5).
    dropout : nn.Dropout
        Post-embedding dropout layer.
    transformer : nn.Transformer
        Underlying encoder-decoder stack built from
        ``nn.TransformerEncoder`` + ``nn.TransformerDecoder``.  With
        ``config.encoder_only`` it holds the encoder stack alone (same
        ``transformer.encoder.*`` keys, no decoder parameters).

    Notes
    -----
    Reference: Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser,
    and Polosukhin, *"Attention Is All You Need"*, NeurIPS, 2017
    (arXiv:1706.03762).

    Scaled dot-product attention:

    .. math::

        \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(
            \frac{Q K^{\top}}{\sqrt{d_k}}
        \right) V,

    with :math:`d_k = d_{\text{model}} / h`.  The decoder applies an
    additional lower-triangular causal mask on its self-attention so
    position :math:`t` cannot attend to positions :math:`> t`.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.text.transformer import TransformerConfig, TransformerModel
    >>> cfg = TransformerConfig(num_hidden_layers=2, num_decoder_layers=2,
    ...                         hidden_size=64, num_attention_heads=2,
    ...                         intermediate_size=128, vocab_size=1000)
    >>> model = TransformerModel(cfg).eval()
    >>> src = lucid.tensor([[1, 234, 567, 2]])
    >>> tgt = lucid.tensor([[1, 100, 200]])
    >>> out = model(src, decoder_input_ids=tgt)
    >>> out.last_hidden_state.shape   # (B=1, T_tgt=3, d_model=64)
    (1, 3, 64)
    >>> out.encoder_last_hidden_state.shape
    (1, 4, 64)
    """

    config_class: ClassVar[type[TransformerConfig]] = TransformerConfig
    base_model_prefix: ClassVar[str] = "transformer"
    _input_embeddings: ClassVar[str] = "src_tok_emb"

    config: TransformerConfig

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config)
        self._max_pos = config.max_position_embeddings
        self._d_model = config.hidden_size
        tgt_vocab = config.effective_decoder_vocab_size

        # Token embeddings.  When ``share_embeddings`` is True the two tables
        # are the same parameter (saves memory, requires identical vocabs).
        # ``encoder_only`` consumers (the classification heads) never touch
        # the target side either, so they alias it rather than allocating a
        # second table nothing will read.
        self.src_tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        if config.share_embeddings or config.encoder_only:
            self.tgt_tok_emb = self.src_tok_emb
        else:
            self.tgt_tok_emb = nn.Embedding(tgt_vocab, config.hidden_size)

        # Sinusoidal positional encoding from :mod:`lucid.nn`.
        self.positional_encoding = nn.SinusoidalEmbedding(
            num_positions=config.max_position_embeddings, embedding_dim=config.hidden_size
        )
        self.dropout = nn.Dropout(p=config.hidden_dropout)

        # A classification head consumes ``encode()`` only.  Even with zero
        # decoder layers, ``nn.Transformer`` (like the reference) still builds
        # the decoder's final norm, which then sat in every checkpoint as
        # weight no forward reads -- so build the encoder stack alone, under
        # the same ``transformer.encoder.*`` keys.
        self.transformer: nn.Transformer | _EncoderStack
        if config.encoder_only:
            self.transformer = _EncoderStack(config)
        else:
            self.transformer = nn.Transformer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                batch_first=True,
                # Declared and set to 0.3 by _CFG_LARGE, but nn.Transformer
                # used to drive both dropouts off one knob, so it never applied.
                custom_encoder=_encoder(config),
                custom_decoder=_decoder_stack(config),
            )

    @override
    def _install_input_embeddings(self, table: nn.Embedding) -> None:
        # With ``share_embeddings`` (or no decoder) the target side is the
        # source table under a second name.  Replacing only the source would
        # split them: the decoder would keep reading the old table, and the
        # checkpoint would carry it.
        shared = self.tgt_tok_emb is self.src_tok_emb
        super()._install_input_embeddings(table)
        if shared:
            self.tgt_tok_emb = table

    @override
    def _input_vocab_fields(self, num_tokens: int) -> dict[str, int]:
        fields = super()._input_vocab_fields(num_tokens)
        if self.tgt_tok_emb is self.src_tok_emb:
            # A shared table is the target vocabulary too, and the config insists the two agree.
            if self.config.decoder_vocab_size is not None:
                fields["decoder_vocab_size"] = num_tokens
        else:
            # ``None`` means "the source's size", which the source is about to stop being.
            fields["decoder_vocab_size"] = self.config.effective_decoder_vocab_size
        return fields

    def _scaled(self, ids: Tensor, table: nn.Embedding) -> Tensor:
        """Token rows times √d, which a stack then numbers (:meth:`_positioned`)."""
        return table(ids) * math.sqrt(self._d_model)

    def _positioned(
        self, embeddings: Tensor, past: int, cache_position: Tensor | None = None
    ) -> Tensor:
        """``embeddings`` with sin/cos positions and dropout.

        The rows are numbered from ``past``, so cached decode steps sit at their true
        absolute positions; with ``cache_position`` (under a :class:`StaticCache`)
        the positions are gathered dynamically via ``index_select``.
        """
        T = int(embeddings.shape[1])
        full_pe = self.positional_encoding()
        if cache_position is not None:
            pe = full_pe.index_select(0, cache_position.reshape(-1)).reshape(1, T, -1)
        else:
            _check_length(past + T, self._max_pos)
            pe = full_pe[past : past + T].unsqueeze(0)
        return self.dropout(embeddings + pe)  # broadcast over batch

    def get_encoder(self) -> nn.Module:
        """The encoder stack, as ``nn.TransformerEncoder``; see :class:`_Encoder` for the trunk's call."""
        return self.transformer.encoder

    def get_decoder(self) -> nn.Module:
        """The decoder stack, which reads the encoder output as ``memory``.

        Raises
        ------
        NotImplementedError
            The model was built with ``encoder_only=True``.
        """
        if not isinstance(self.transformer, nn.Transformer):
            raise NotImplementedError(
                "this TransformerModel was built encoder-only; it has no decoder stack"
            )
        return self.transformer.decoder

    def encode(self, src_ids: Tensor, src_attention_mask: Tensor | None = None) -> Tensor:
        """Run only the encoder; returns memory ``(B, S, d_model)``."""
        encoder: nn.Module = self.transformer.encoder
        memory: Tensor = encoder(
            embeddings=self._scaled(src_ids, self.src_tok_emb),
            attention_mask=src_attention_mask,
            position=self._positioned,
        )
        return memory

    def _decoder(self) -> nn.Module:
        if isinstance(self.transformer, nn.Transformer):
            return self.transformer.decoder
        raise RuntimeError(
            "This TransformerModel was built encoder-only; it has no decoder "
            "stack to run.  Build it from a config with "
            "encoder_only=False for seq2seq use."
        )

    def decode(
        self,
        tgt_ids: Tensor,
        memory: Tensor,
        tgt_attention_mask: Tensor | None = None,
        memory_attention_mask: Tensor | None = None,
        *,
        past_key_value: EncoderDecoderCache | None = None,
        use_cache: bool = False,
        cache_position: Tensor | None = None,
    ) -> Tensor:
        """Run only the decoder against precomputed encoder memory.

        When ``use_cache`` is set, ``past_key_value`` accumulates the decoder
        self-attention keys/values (and caches the cross-attention projection
        of ``memory`` once), so each step only needs the freshly appended
        ``tgt_ids`` token(s).

        Args:
            tgt_ids:        ``(B, T)`` target token ids to decode this step.
            memory:         ``(B, S, d_model)`` encoder output to cross-attend.
            tgt_attention_mask:    Optional ``(B, T)`` target padding mask.
            memory_attention_mask: Optional ``(B, S)`` source padding mask.
            past_key_value: Optional :class:`EncoderDecoderCache` accumulating
                            decoder self-attention and the once-computed
                            cross-attention key/value.
            use_cache:      Read/write ``past_key_value`` so each step only
                            decodes the freshly appended token(s).
            cache_position: Optional ``(T,)`` int64 tensor of absolute write
                            positions for a :class:`StaticCache`.

        Returns:
            ``(B, T, d_model)`` decoder hidden states (the ``ForSeq2SeqLM``
            wrapper projects these through the LM head).
        """
        decoder = self._decoder()
        hidden: Tensor = decoder(
            embeddings=self._scaled(tgt_ids, self.tgt_tok_emb),
            memory=memory,
            attention_mask=tgt_attention_mask,
            memory_mask=memory_attention_mask,
            cache=past_key_value if use_cache else None,
            cache_position=cache_position,
            position=self._positioned,
        )
        return hidden

    @override
    def forward(
        self,
        input_ids: Tensor,
        decoder_input_ids: Tensor,
        attention_mask: Tensor | None = None,
        decoder_attention_mask: Tensor | None = None,
    ) -> TransformerModelOutput:
        """Full encode + decode pass.

        Args:
            input_ids:            ``(B, S)`` source token ids.
            decoder_input_ids:    ``(B, T)`` target token ids (right-shifted).
            attention_mask:       Optional ``(B, S)`` HF-style padding mask.
            decoder_attention_mask: Optional ``(B, T)`` HF-style padding mask.

        Returns:
            :class:`TransformerModelOutput` carrying the decoder hidden
            states and the encoder memory.  This trunk has no LM head —
            :class:`TransformerForSeq2SeqLM` projects these into logits.
        """
        memory = self.encode(input_ids, attention_mask)
        decoded = self.decode(
            decoder_input_ids,
            memory,
            tgt_attention_mask=decoder_attention_mask,
            memory_attention_mask=attention_mask,
        )
        return TransformerModelOutput(last_hidden_state=decoded, encoder_last_hidden_state=memory)


# ─────────────────────────────────────────────────────────────────────────────
# Seq2SeqLM head — translation / summarisation
# ─────────────────────────────────────────────────────────────────────────────


class TransformerForSeq2SeqLM(LanguageModelingModel):
    r"""Encoder-decoder Transformer with a tied seq2seq language-modeling head.

    Wraps :class:`TransformerModel` with a linear LM head projecting decoder
    hidden states to the target vocabulary.  The head weight is tied to
    ``tgt_tok_emb.weight`` when ``config.tie_word_embeddings`` is ``True``,
    matching the Vaswani 2017 §3.4 convention that halves the parameter cost
    of the output softmax.  Standard interface for translation and
    summarisation — pass ``input_ids`` (the source) and
    ``decoder_input_ids`` (the right-shifted target); supply ``labels`` to
    also compute the shift-loss for training.  Greedy inference is exposed
    through :meth:`generate`.

    Parameters
    ----------
    config : TransformerConfig
        Hyperparameters.  ``config.tie_word_embeddings`` (default True)
        controls the LM-head weight tying.

    Attributes
    ----------
    transformer : TransformerModel
        Underlying encoder-decoder trunk.
    lm_head : nn.Linear
        Output projection of shape ``(d_model, effective_decoder_vocab_size)``
        mapping decoder hidden states to target-vocabulary logits.

    Notes
    -----
    Reference: Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser,
    and Polosukhin, *"Attention Is All You Need"*, NeurIPS, 2017
    (arXiv:1706.03762).

    Loss when ``labels`` is supplied is the per-token cross-entropy over
    the right-shifted target sequence:

    .. math::

        \mathcal{L}_{\mathrm{S2S}}
            = -\frac{1}{BT} \sum_{b, t}
              \log p_\theta(y_{b, t} \mid x_b, y_{b, < t}),

    with positions labelled ``-100`` excluded.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.text.transformer import TransformerConfig, TransformerForSeq2SeqLM
    >>> cfg = TransformerConfig(num_hidden_layers=2, num_decoder_layers=2,
    ...                         hidden_size=64, num_attention_heads=2,
    ...                         intermediate_size=128, vocab_size=1000)
    >>> model = TransformerForSeq2SeqLM(cfg).eval()
    >>> src = lucid.tensor([[1, 234, 567, 2]])
    >>> tgt = lucid.tensor([[1, 100, 200]])
    >>> out = model(src, decoder_input_ids=tgt)
    >>> out.logits.shape   # (B=1, T_tgt=3, vocab=1000)
    (1, 3, 1000)
    """

    config_class: ClassVar[type[TransformerConfig]] = TransformerConfig
    base_model_prefix: ClassVar[str] = "transformer"
    _output_embeddings: ClassVar[str] = "lm_head"

    config: TransformerConfig

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config)
        self.transformer = TransformerModel(config)
        tgt_vocab = config.effective_decoder_vocab_size
        self.lm_head = nn.Linear(config.hidden_size, tgt_vocab, bias=False)
        if config.tie_word_embeddings:
            self._tie_word_embeddings()

    @override
    def _output_vocab_follows_input(self) -> bool:
        # A head over a vocabulary of its own is not the source table's to resize.
        return self.config.share_embeddings

    @override
    def _tie_word_embeddings(self) -> None:
        # The head decodes into the *target* vocabulary, so it shares the
        # target table -- the source table too only when ``share_embeddings``
        # is set.
        weight = self.transformer.tgt_tok_emb.weight
        head = self._tied_projection()
        head.weight = weight
        head.out_features = int(weight.shape[0])

    def get_encoder(self) -> nn.Module:
        """The trunk's encoder stack."""
        return self.transformer.get_encoder()

    def get_decoder(self) -> nn.Module:
        """The trunk's decoder stack."""
        return self.transformer.get_decoder()

    @override
    def forward(
        self,
        input_ids: Tensor,
        decoder_input_ids: Tensor,
        attention_mask: Tensor | None = None,
        decoder_attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
    ) -> Seq2SeqLMOutput:
        outputs = self.transformer(
            input_ids,
            decoder_input_ids,
            attention_mask=attention_mask,
            decoder_attention_mask=decoder_attention_mask,
        )
        # decoder hidden → vocab
        logits = self.lm_head(outputs.last_hidden_state)

        loss: Tensor | None = None
        if labels is not None:
            assert isinstance(self.config, TransformerConfig)
            B, T, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                labels.reshape(B * T).long(),
                ignore_index=-100,
                # Section 5.4 / Table 3: both the base and big rows train with
                # eps_ls = 0.1.  It "hurts perplexity but improves accuracy and
                # BLEU", so omitting it changes what the model optimises.
                label_smoothing=self.config.label_smoothing,
            )

        return Seq2SeqLMOutput(
            logits=logits, loss=loss, encoder_last_hidden_state=outputs.encoder_last_hidden_state
        )

    @lucid.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        max_length: int = 32,
        max_new_tokens: int | None = None,
        num_beams: int = 1,
        num_return_sequences: int = 1,
        length_penalty: float = 1.0,
        early_stopping: bool | str = False,
        min_length: int = 0,
        min_new_tokens: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | Collection[int] | Tensor | None = None,
        pad_token_id: int | None = None,
        attention_mask: Tensor | None = None,
        use_cache: bool = True,
        cache_implementation: str = "dynamic",
        max_cache_len: int | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
    ) -> Tensor:
        """Seq2seq decoding — greedy (default), sampled or by beam search.

        Parameters
        ----------
        input_ids : Tensor
            ``(B, S)`` source token ids.
        max_length, max_new_tokens, attention_mask : optional, keyword-only
            Cap on the target length (incl. BOS), or on the tokens after it; source mask.
        num_beams, num_return_sequences, length_penalty, early_stopping : optional
            Beam search and the sequences per source, as for
            :meth:`~lucid.models._mixins.CausalLMMixin.generate`.  More sequences than
            candidates exist leave the extra rows filled with the pad id.
        min_length, min_new_tokens : optional, keyword-only
            No target ends while shorter; ``min_length`` counts BOS.
        bos_token_id, eos_token_id, pad_token_id : optional, keyword-only
            Start id (from the config, then 0), end id or ids, and the fill of finished
            rows (``config.pad_token_id``, the first end token, then 0).
        use_cache, cache_implementation, max_cache_len : optional, keyword-only
            Decode only the new token at each step: ``"dynamic"``, ``"static"`` or
            ``"compiled"``; the buffer is as long as the cap by default.
        do_sample, temperature, top_k, top_p, repetition_penalty : optional, keyword-only
            The sampling knobs of that same method.

        Returns
        -------
        Tensor
            ``(B * num_return_sequences, T_out)`` int target tokens.

        Raises
        ------
        ValueError, TypeError
            A bad source, mask, id, length, search or sampling argument, before encoding.
        """
        assert isinstance(self.config, TransformerConfig)
        cfg = self.config
        bos = bos_token_id if bos_token_id is not None else cfg.bos_token_id
        added_rows = _added_cache_rows(self)
        search = _SearchParams(
            do_sample=do_sample, num_beams=num_beams, num_return_sequences=num_return_sequences,
            length_penalty=length_penalty, early_stopping=early_stopping,
            min_length=min_length, min_new_tokens=min_new_tokens,
        )  # fmt: skip
        start, length_cap, sampling = seq2seq_entry(
            cfg, input_ids, attention_mask, max_length=max_length,
            max_new_tokens=max_new_tokens, use_cache=use_cache, max_cache_len=max_cache_len,
            cache_implementation=cache_implementation, fixed_positions=True, added_rows=added_rows,
            eos_token_id=eos_token_id, pad_token_id=pad_token_id, pads_with_start=False,
            start_name="bos_token_id", start_token_id=0 if bos is None else bos,
            search=search, temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty,
        )  # fmt: skip
        memory = self.transformer.encode(input_ids, attention_mask)
        memory, memory_mask = seq2seq_expand(search, memory, attention_mask)

        # Decoder self-attention grows each step; the cross-attention
        # projection of ``memory`` is cached once.  Without a cache the
        # whole prefix is re-decoded every step.
        def next_logits(
            tokens: Tensor, cache: EncoderDecoderCache | None, cache_position: Tensor | None = None
        ) -> Tensor:
            decoded = self.transformer.decode(
                tokens,
                memory,
                memory_attention_mask=memory_mask,
                past_key_value=cache,
                use_cache=cache is not None,
                cache_position=cache_position,
            )
            return self.lm_head(decoded[:, -1, :])  # (B, V)

        return seq2seq_generate(
            next_logits, batch=int(input_ids.shape[0]), device=input_ids.device.type, start_token_id=start,
            max_length=length_cap, use_cache=use_cache, sampling=sampling, search=search,
            added_rows=added_rows, max_cache_len=max_cache_len,
        )  # fmt: skip


# ─────────────────────────────────────────────────────────────────────────────
# Encoder-only downstream task wrappers
# ─────────────────────────────────────────────────────────────────────────────


class TransformerForSequenceClassification(SequenceClassificationModel):
    r"""Encoder-only sentence classifier — pools the first source-side token.

    Wraps :class:`TransformerModel` and runs only the encoder half during
    ``forward``; the first source-side token's hidden state is
    dropout-regularised and projected through a linear of output width
    ``config.num_labels``.  Pattern mirrors
    :class:`BERTForSequenceClassification` — the decoder half of the trunk
    is unused so this head trains the same encoder weights efficiently for
    GLUE-style fine-tunes on the Vaswani backbone.

    Parameters
    ----------
    config : TransformerConfig
        Hyperparameters.  ``config.num_labels`` sets the output dimension;
        ``config.classifier_dropout`` (falling back to ``hidden_dropout``)
        sets the dropout applied before the linear.

    Attributes
    ----------
    transformer : TransformerModel
        Underlying encoder-decoder trunk; only ``encode`` is invoked here.
    dropout : nn.Dropout
        Dropout layer applied to the pooled first-token embedding.
    classifier : nn.Linear
        Final linear of shape ``(d_model, num_labels)`` producing per-class
        logits.

    Notes
    -----
    Reference: Vaswani et al., *"Attention Is All You Need"*, NeurIPS, 2017
    (arXiv:1706.03762).

    When ``labels`` is supplied, the loss is the standard cross-entropy:

    .. math::

        \mathcal{L} = -\frac{1}{B} \sum_{b=1}^{B}
            \log p_\theta(y_b \mid x_b).

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.text.transformer import (
    ...     TransformerConfig, TransformerForSequenceClassification,
    ... )
    >>> cfg = TransformerConfig(num_labels=3, num_hidden_layers=2,
    ...                         hidden_size=64, num_attention_heads=2,
    ...                         intermediate_size=128, vocab_size=1000)
    >>> model = TransformerForSequenceClassification(cfg).eval()
    >>> input_ids = lucid.tensor([[1, 234, 567, 2]])
    >>> out = model(input_ids)
    >>> out.logits.shape   # (B=1, num_labels=3)
    (1, 3)
    """

    config_class: ClassVar[type[TransformerConfig]] = TransformerConfig
    base_model_prefix: ClassVar[str] = "transformer"

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config)
        self.transformer = TransformerModel(replace(config, encoder_only=True))
        drop = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout
        )
        self.dropout = nn.Dropout(p=drop)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

    @override
    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, labels: Tensor | None = None
    ) -> SequenceClassificationOutput:
        memory = self.transformer.encode(input_ids, attention_mask)  # (B, S, d)
        pooled = memory[:, 0]  # (B, d)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss: Tensor | None = None
        if labels is not None:
            loss = classification_loss(logits, labels, cast_indices=True)

        return SequenceClassificationOutput(logits=logits, loss=loss)


class TransformerForTokenClassification(TokenClassificationModel, MaskedLMMixin):
    r"""Encoder-only per-token classifier — NER / POS / chunking heads.

    Wraps :class:`TransformerModel` and runs only the encoder half during
    ``forward``; every source-side token's hidden state is
    dropout-regularised and projected through a linear of output width
    ``config.num_labels``.  Uses :class:`MaskedLMMixin` for the standard
    masked ``(B, T, V) → loss`` reduction shared with BERT and RoFormer.

    Parameters
    ----------
    config : TransformerConfig
        Hyperparameters.  ``config.num_labels`` sets the per-position output
        dimension; ``config.classifier_dropout`` (falling back to
        ``hidden_dropout``) sets the dropout applied before the linear.

    Attributes
    ----------
    transformer : TransformerModel
        Underlying encoder-decoder trunk; only ``encode`` is invoked here.
    dropout : nn.Dropout
        Dropout layer applied to the full sequence hidden states.
    classifier : nn.Linear
        Final linear of shape ``(d_model, num_labels)`` mapping each token's
        hidden state to per-class logits.

    Notes
    -----
    Reference: Vaswani et al., *"Attention Is All You Need"*, NeurIPS, 2017
    (arXiv:1706.03762).

    Loss (when ``labels`` is provided) is the masked cross-entropy over
    positions whose label is not ``-100``:

    .. math::

        \mathcal{L} = -\frac{1}{|V|} \sum_{(b, t) \in V}
            \log p_\theta(y_{b, t} \mid x_b).

    ``num_labels=1`` turns the objective into per-token regression (squared
    error, any numeric label dtype), still skipping ``-100``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.text.transformer import (
    ...     TransformerConfig, TransformerForTokenClassification,
    ... )
    >>> cfg = TransformerConfig(num_labels=9, num_hidden_layers=2,
    ...                         hidden_size=64, num_attention_heads=2,
    ...                         intermediate_size=128, vocab_size=1000)
    >>> model = TransformerForTokenClassification(cfg).eval()
    >>> input_ids = lucid.tensor([[1, 234, 567, 2]])
    >>> out = model(input_ids)
    >>> out.logits.shape   # (B=1, T=4, num_labels=9)
    (1, 4, 9)
    """

    config_class: ClassVar[type[TransformerConfig]] = TransformerConfig
    base_model_prefix: ClassVar[str] = "transformer"

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config)
        self.transformer = TransformerModel(replace(config, encoder_only=True))
        drop = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout
        )
        self.dropout = nn.Dropout(p=drop)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

    @override
    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, labels: Tensor | None = None
    ) -> TokenClassificationOutput:
        memory = self.transformer.encode(input_ids, attention_mask)  # (B, S, d)
        seq = self.dropout(memory)
        logits = self.classifier(seq)

        loss: Tensor | None = None
        if labels is not None:
            loss = self._compute_token_classification_loss(logits, labels)

        return TokenClassificationOutput(logits=logits, loss=loss)
