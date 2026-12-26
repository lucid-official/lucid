"""Text-model helpers shared across text families.

Every transformer-LM family in :mod:`lucid.models.text` (BERT, GPT, GPT-2,
RoFormer, and future T5 / LLaMA / Mistral) needs the same two pieces of
boilerplate:

    * Activation dispatch — map a config-supplied string (one of the
      :data:`lucid.models.text.TextActivation` literals) to the correct
      :mod:`lucid.nn.functional` call.
    * Attention-mask normalisation — turn a ``(B, T)`` 0/1 padding mask
      into the additive ``(B, 1, 1, T)`` form that scaled-dot-product
      attention expects, ``-inf`` at masked positions.

Keeping them here avoids byte-identical duplication across every family
file and gives future text models a single canonical implementation.
"""

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models._utils._attention_mask import attention_bias
from lucid.utils.cache import Cache, DynamicCache, StaticCache

__all__ = [
    "text_activation",
    "extended_attention_mask",
    "token_at",
    "last_kept_token",
    "last_real_token",
    "init_text_module_weights",
    "init_text_weights",
    "update_causal_kv_and_bias",
    "resolve_causal_positions",
    "resolve_generation_length",
    "embed_tokens",
    "kv_prefix",
    "prepend_kv_prefix",
    "flatten_multiple_choice_inputs",
    "score_double_heads",
    "compute_qa_loss",
]


def text_activation(name: str, x: Tensor) -> Tensor:
    """Apply the activation referenced by a :data:`TextActivation` literal.

    Args:
        name: One of ``"gelu"`` / ``"gelu_new"`` / ``"relu"`` / ``"silu"``
            / ``"swish"``.  Comes from a text config's ``hidden_act`` field.
        x:    Input tensor; activation is elementwise.

    Returns:
        Activated tensor of the same shape as ``x``.

    Raises:
        ValueError: If ``name`` is not a supported activation alias.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._text import text_activation
    >>> [round(v, 4) for v in text_activation("gelu", lucid.tensor([-1.0, 1.0])).tolist()]
    [-0.1587, 0.8413]

    Unlike ReLU this leaves a little of the negative side alive, which is
    what transformer stacks were tuned against.
    """
    # Divergence, deliberate: ``"gelu"`` is the exact erf form here, which is
    # what the checkpoint-publishing reference implementation does — but BERT's
    # original release used the tanh approximation under that same name.  The
    # two references disagree, so no single mapping satisfies both; we follow
    # the one the weights were converted from.  The gap is bounded: over
    # x in [-6, 6] the two forms differ by at most 4.7e-4 absolute
    # (1.3e-4 relative to |x| + 1), well inside float32 activation noise.
    # Configs that need the original elementwise curve can ask for it by name
    # with ``hidden_act="gelu_new"``.
    if name == "gelu":
        return F.gelu(x, approximate="none")
    if name == "gelu_new":
        return F.gelu(x, approximate="tanh")
    if name == "relu":
        return F.relu(x)
    if name in ("silu", "swish"):
        return F.silu(x)
    raise ValueError(f"Unsupported activation {name!r}")


def extended_attention_mask(
    attention_mask: Tensor | None, input_shape: tuple[int, ...], key_length: int | None = None
) -> Tensor | None:
    """Normalise a padding mask to the additive ``(B, 1, 1, T)`` form.

    Scaled-dot-product attention adds the resulting mask to the
    ``(B, H, T, T)`` score tensor; masked positions get ``-inf`` added, so
    their probabilities are exactly 0.  A row whose mask keeps nothing
    attends to every position, as if it had no padding.

    Args:
        attention_mask: ``(B, T)`` integer / float mask with 1 for "attend"
            and 0 for "ignore" (a value above 0.5 attends), or already
            pre-broadcast at higher rank.
            ``None`` skips masking entirely.
        input_shape: ``(B, T, …)`` — the leading dims of the model input;
            only ``(B, T)`` are used.
        key_length: Number of *key* positions the scores span.  With a KV
            cache the queries are the ``T`` new tokens but the keys cover
            ``past_len + T`` positions, so the padding mask must be that
            wide.  Defaults to ``T`` (no cache).

    Returns:
        ``(B, 1, 1, key_length)`` additive mask, or ``None`` when no mask
        supplied.

    Raises:
        ValueError: If a rank-2 mask's width does not match ``key_length``.
            A mask covering only the new tokens cannot describe which of the
            *cached* positions were padding, and silently treating the past
            as all-real would attend to padded history.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._text import extended_attention_mask
    >>> extended_attention_mask(lucid.ones(2, 5), (2, 5)).shape
    (2, 1, 1, 5)

    Two axes are inserted so the mask broadcasts across heads and query
    positions. The values become 0 and ``-inf`` rather than 1 and 0,
    because this is added to the scores before the softmax, not multiplied
    after.
    """
    if attention_mask is None:
        return None
    B, T = input_shape[0], input_shape[1]
    key_len = T if key_length is None else key_length
    if attention_mask.ndim == 2:
        given = int(attention_mask.shape[1])
        if given != key_len:
            hint = (
                " With a KV cache the mask must cover the cached history too "
                f"(past + new = {key_len})."
                if key_len != T
                else ""
            )
            raise ValueError(
                f"attention_mask has width {given} but the attention scores "
                f"span {key_len} key positions.{hint}"
            )
        mask = attention_mask.reshape(B, 1, 1, key_len)
    elif attention_mask.ndim == 3:
        # Caller pre-broadcast over heads already.
        mask = attention_mask.unsqueeze(1)
    else:
        mask = attention_mask
    return attention_bias(mask.float() > 0.5)


def token_at(hidden: Tensor, positions: Tensor) -> Tensor:
    """The hidden state at ``positions`` along the sequence axis, per row.

    Args:
        hidden:    ``(*lead, T, H)`` hidden states.
        positions: ``(*lead)`` integer positions into ``T``.

    Returns:
        ``(*lead, H)`` — one hidden state per leading index.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._text import token_at
    >>> hidden = lucid.arange(12).reshape(2, 3, 2).float()
    >>> token_at(hidden, lucid.tensor([2, 0])).tolist()
    [[4.0, 5.0], [6.0, 7.0]]

    A gather rather than an index read on the host: the position stays a
    tensor, so a compiled or exported graph picks it from each call's
    inputs, and the gradient reaches the gathered rows.
    """
    lead = tuple(int(d) for d in positions.shape)
    index = positions.long().reshape(*lead, 1, 1)
    picked = lucid.take_along_dim(hidden, index, dim=-2)
    return picked.reshape(*lead, int(hidden.shape[-1]))


def last_kept_token(hidden: Tensor, attention_mask: Tensor | None) -> Tensor:
    """The hidden state at the last position ``attention_mask`` keeps.

    Args:
        hidden:         ``(B, T, H)`` hidden states.
        attention_mask: ``(B, T)`` padding mask, a value above 0.5 kept;
            ``None`` means every position is real.

    Returns:
        ``(B, H)``.  A row whose mask keeps nothing pools position 0.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._text import last_kept_token
    >>> hidden = lucid.arange(8).reshape(2, 4, 1).float()
    >>> mask = lucid.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    >>> last_kept_token(hidden, mask).tolist()
    [[3.0], [5.0]]

    The last kept position, not ``count - 1``: under left padding
    (``[0, 0, 1, 1]``) the count says index 1, which is a pad slot.
    """
    if attention_mask is None:
        return hidden[:, -1, :]
    T = int(attention_mask.shape[-1])
    kept = (attention_mask.float() > 0.5).long()
    positions = lucid.arange(T, device=attention_mask.device)
    # Unkept slots score 0, so an all-pad row lands on position 0.
    return token_at(hidden, (kept * positions).max(dim=-1).values)


def last_real_token(
    owner: str,
    hidden: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    pad_token_id: int | None,
) -> Tensor:
    """The pooled state of a causal classifier: each row's last real token.

    With ``attention_mask`` the mask decides (:func:`last_kept_token`).
    Without one, the rightmost token that differs from ``pad_token_id``,
    which is right for padding on either side.  The pad tokens still take
    part in attention, so only right padding leaves the result identical to
    the unpadded row; pass ``attention_mask`` for left-padded batches.

    Args:
        owner:          Class name, for the error message.
        hidden:         ``(B, T, H)`` hidden states; extra leading rows are
                        a prompt's virtual positions.
        input_ids:      ``(B, T)`` token ids.
        attention_mask: ``(B, T)`` padding mask or ``None``.
        pad_token_id:   The config's padding id or ``None``.

    Returns:
        ``(B, H)``.  An all-pad row pools position 0.

    Raises:
        ValueError: A batch of more than one row with neither
            ``attention_mask`` nor ``pad_token_id``, where the last real
            token cannot be told from padding.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._text import last_real_token
    >>> hidden = lucid.arange(8).reshape(2, 4, 1).float()
    >>> ids = lucid.tensor([[5, 7, 0, 0], [0, 0, 5, 7]])
    >>> last_real_token("Model", hidden, ids, None, 0).tolist()
    [[1.0], [7.0]]
    """
    if attention_mask is not None:
        return last_kept_token(hidden, attention_mask)
    if pad_token_id is None:
        if int(input_ids.shape[0]) != 1:
            raise ValueError(
                f"{owner}: a batch of {int(input_ids.shape[0])} rows needs "
                "attention_mask or config.pad_token_id to find each row's last token"
            )
        return hidden[:, -1, :]
    # ``hidden`` is longer than ``input_ids`` when a prompt adapter put virtual
    # rows in front of the embeddings; the ids then start that far in.
    T = int(input_ids.shape[-1])
    positions = lucid.arange(T, device=input_ids.device)
    last = ((input_ids != pad_token_id).long() * positions).max(dim=-1).values
    return token_at(hidden, last + (int(hidden.shape[1]) - T))


def init_text_module_weights(
    module: nn.Module, std: float, *, reset_layer_norm: bool = False
) -> None:
    """Initialise a single Linear, Embedding, or LayerNorm module in place.

    Args:
        module: Submodule to initialise (`nn.Linear`, `nn.Embedding`, or
            `nn.LayerNorm`).
        std: Standard deviation for the Gaussian weight initialisation.
        reset_layer_norm: When ``True``, also reset `nn.LayerNorm` scale and
            bias parameters to ones and zeros.
    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.padding_idx is not None:
            with lucid.no_grad():
                module.weight[module.padding_idx] = lucid.zeros(
                    (int(module.weight.shape[1]),), device=module.weight.device.type
                )
    elif reset_layer_norm and isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_text_weights(model: nn.Module, std: float) -> None:
    """Initialise every Linear and Embedding layer in ``model`` from ``N(0, std^2)``.

    Args:
        model: Root transformer module whose submodules are traversed.
        std: Standard deviation for the Gaussian weight initialisation.
    """
    for module in model.modules():
        init_text_module_weights(module, std)


def update_causal_kv_and_bias(
    k: Tensor,
    v: Tensor,
    causal_mask: Tensor,
    attention_mask: Tensor | None,
    cache_ctx: tuple[Cache | None, int, Tensor | None, int],
) -> tuple[Tensor, Tensor, Tensor]:
    """Update ``past_key_value`` (if any) and build the combined causal and padding attention bias.

    Parameters
    ----------
    k, v : Tensor
        This call's keys and values, ``(B, H, T, D)``.
    causal_mask : Tensor
        ``(1, 1, N, N)`` buffer, 1 on and below the diagonal.
    attention_mask : Tensor or None
        The additive padding mask :func:`extended_attention_mask` returns.
        A query whose causal keys are all padding (a left pad slot) attends
        to those.
    cache_ctx : tuple
        ``(past_key_value, layer_idx, cache_position, T)``.

    Returns
    -------
    tuple of (Tensor, Tensor, Tensor)
        Keys and values with the cache's history, and the additive mask.
    """
    past_key_value, layer_idx, cache_position, T = cache_ctx
    past_len = 0
    if past_key_value is not None:
        past_len = past_key_value.get_seq_length(layer_idx)
        cache_kwargs: dict[str, object] = {"cache_position": cache_position}
        if isinstance(past_key_value, StaticCache):
            from lucid.compile._entry.decode_step import is_compiled_decode_tracing

            if not is_compiled_decode_tracing():
                cache_kwargs["read_len"] = past_len + T
        k, v = past_key_value.update(k, v, layer_idx, cache_kwargs=cache_kwargs)
    t_total = int(k.shape[2])
    if isinstance(past_key_value, StaticCache) and cache_position is not None:
        causal = causal_mask.index_select(2, cache_position)[:, :, :, :t_total]
    else:
        causal = causal_mask[:, :, past_len : past_len + T, :t_total]
    visible = causal > 0.5
    if attention_mask is None:
        return k, v, attention_bias(visible)
    mask_len = int(attention_mask.shape[-1])
    if mask_len < t_total:
        attention_mask = F.pad(attention_mask, (0, t_total - mask_len))
    return k, v, attention_bias(attention_mask == 0.0, within=visible)


def embed_tokens(
    table: nn.Module, input_ids: Tensor | None, inputs_embeds: Tensor | None
) -> Tensor:
    """The token embeddings of a call: ``inputs_embeds`` as given, or ``table`` applied to ``input_ids``.

    A model takes its input as ids or as embeddings already looked up (a
    caller that edits them — a learned prompt put in front, say); exactly
    one of the two is given.

    Parameters
    ----------
    table : nn.Module
        The token embedding table.
    input_ids : Tensor or None
        ``(B, T)`` token ids.
    inputs_embeds : Tensor or None
        ``(B, T, H)`` embeddings to use as they are.

    Returns
    -------
    Tensor
        ``(B, T, H)`` token embeddings.

    Raises
    ------
    ValueError
        Both or neither of ``input_ids`` and ``inputs_embeds`` is given.
    """
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("specify exactly one of input_ids and inputs_embeds")
    if inputs_embeds is not None:
        return inputs_embeds
    assert input_ids is not None  # the check above
    embedded: Tensor = table(input_ids)
    return embedded


def kv_prefix(cache: Cache | None, layer: int) -> tuple[Tensor, Tensor] | None:
    """The keys and values ``cache`` holds for ``layer``, read as a prefix and left as they are.

    A bidirectional encoder has no history to extend: a cache handed to one is a
    *prefix* every position attends to (a learned prefix, in prefix tuning).  It is
    read, never written, so the same cache serves any number of calls.

    Parameters
    ----------
    cache : Cache or None
        ``None`` for no prefix.
    layer : int
        The encoder layer asking.

    Returns
    -------
    tuple of (Tensor, Tensor) or None
        ``(key, value)``, each ``(B, heads, prefix, head_dim)``; ``None`` for no cache
        or an empty one.

    Raises
    ------
    TypeError
        ``cache`` is not a :class:`~lucid.utils.cache.DynamicCache`, the one cache
        whose layers can be read back.
    """
    if cache is None or cache.get_seq_length() == 0:
        return None
    if not isinstance(cache, DynamicCache):
        raise TypeError(
            f"an encoder reads its key/value prefix from a DynamicCache, got {type(cache).__name__}"
        )
    return cache[layer]


def prepend_kv_prefix(
    key: Tensor, value: Tensor, prefix: tuple[Tensor, Tensor] | None
) -> tuple[Tensor, Tensor]:
    """``key`` and ``value`` with a prefix's keys and values in front of them.

    The prefix is taken as it is — in particular, no position encoding is applied
    to it — and cast to the dtype of ``key`` so a half-precision model takes a
    full-precision prefix.

    Parameters
    ----------
    key : Tensor
        ``(B, H, T, D)`` keys of the input.
    value : Tensor
        ``(B, H, T, D)`` values of the input.
    prefix : tuple of (Tensor, Tensor) or None
        ``(key, value)``, each ``(B, H, P, D)``; ``None`` leaves both as they are.

    Returns
    -------
    tuple of (Tensor, Tensor)
        ``(B, H, P + T, D)`` keys and values.
    """
    if prefix is None:
        return key, value
    pre_key, pre_value = prefix
    return (
        lucid.cat([pre_key.to(key.dtype), key], dim=2),
        lucid.cat([pre_value.to(value.dtype), value], dim=2),
    )


def resolve_causal_positions(
    input_ids: Tensor,
    position_table: Tensor,
    max_pos: int,
    past_key_values: Cache | None,
    cache_position: Tensor | None,
    position_ids: Tensor | None = None,
) -> tuple[int, Tensor, Tensor]:
    """Validate total sequence length and return ``(past_len, cache_position, pos_ids)`` for decoding.

    ``input_ids`` only lends its length and device, so the call's embeddings serve as well.

    Parameters
    ----------
    input_ids : Tensor
        ``(B, T)`` ids (or ``(B, T, H)`` embeddings) of the new tokens.
    position_table : Tensor
        ``(1, max_pos)`` table of positions to slice.
    max_pos : int
        Longest total sequence the model has positions for.
    past_key_values : Cache or None
        The cache holding earlier tokens.
    cache_position : Tensor or None
        Absolute positions of the new tokens, if the caller knows them.
    position_ids : Tensor or None, optional
        ``(B, T)`` or ``(1, T)`` position of each new token as the caller
        counts it -- a left-padded row starts at 0 on its first real token, not
        on the pad.  Replaces the positions the cache offset would give;
        ``cache_position`` still says which cache slot each token is written to.

    Returns
    -------
    tuple of (int, Tensor, Tensor)
        Cached length, the new tokens' cache positions, and their position ids.

    Raises
    ------
    ValueError
        The total length exceeds ``max_pos``, or ``position_ids`` does not cover
        the ``T`` new tokens.
    """
    T = int(input_ids.shape[1])
    past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
    if past_len + T > max_pos:
        raise ValueError(
            f"Sequence length {past_len + T} exceeds max_position_embeddings {max_pos}"
        )
    if cache_position is None:
        cache_position = lucid.arange(past_len, past_len + T, device=input_ids.device.type).long()
    if position_ids is not None:
        if position_ids.ndim != 2 or int(position_ids.shape[1]) != T:
            raise ValueError(
                f"position_ids must have shape (B, {T}) to match the {T} new tokens, "
                f"got {tuple(position_ids.shape)}"
            )
        return past_len, cache_position, position_ids.long()
    pos_ids = (
        cache_position.reshape(1, T)
        if isinstance(past_key_values, StaticCache)
        else position_table[:, past_len : past_len + T]
    )
    return past_len, cache_position, pos_ids


def resolve_generation_length(
    max_length: int,
    max_new_tokens: int | None,
    prompt_length: int,
    *,
    prompt_name: str = "input_ids",
) -> int:
    """The total length a generation stops at, ``prompt_length`` included.

    ``max_new_tokens`` counts what is generated on top of the prompt, so it
    wins over ``max_length`` (the total) when both are given -- the reference's
    precedence.  An encoder-decoder's "prompt" is its start token.

    Parameters
    ----------
    max_length : int
        Cap on the total length, prompt included.
    max_new_tokens : int or None
        Cap on the new tokens alone; ``None`` leaves ``max_length`` in force.
    prompt_length : int
        Tokens the generation starts from.
    prompt_name : str, optional, keyword-only
        What those tokens are, for the message.

    Returns
    -------
    int
        The total length to stop at.

    Raises
    ------
    ValueError
        ``max_new_tokens`` is negative, or it is ``None`` and the prompt already
        fills ``max_length``, so nothing could be generated.

    Examples
    --------
    >>> from lucid.models._utils._text import resolve_generation_length
    >>> resolve_generation_length(20, None, 4)
    20
    >>> resolve_generation_length(20, 5, 4)
    9
    """
    if max_new_tokens is None:
        if prompt_length >= int(max_length):
            raise ValueError(
                f"generate(): input length of {prompt_name} is {prompt_length}, but "
                f"max_length is set to {max_length}; raise max_length or pass max_new_tokens"
            )
        return int(max_length)
    if int(max_new_tokens) < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    return prompt_length + int(max_new_tokens)


def flatten_multiple_choice_inputs(
    model_name: str,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    token_type_ids: Tensor | None = None,
) -> tuple[int, int, int, Tensor, Tensor | None, Tensor | None]:
    """Validate 3-D ``(N, C, L)`` multiple-choice inputs and flatten to ``(N * C, L)``."""
    if input_ids.ndim != 3:
        raise ValueError(
            f"{model_name} expects input_ids of shape (N, C, L), " f"got {tuple(input_ids.shape)}"
        )
    N = int(input_ids.shape[0])
    C = int(input_ids.shape[1])
    L = int(input_ids.shape[2])
    flat_ids = input_ids.reshape(N * C, L)
    flat_mask = attention_mask.reshape(N * C, L) if attention_mask is not None else None
    flat_tt = token_type_ids.reshape(N * C, L) if token_type_ids is not None else None
    return N, C, L, flat_ids, flat_mask, flat_tt


def score_double_heads(
    transformer: nn.Module,
    lm_head: nn.Module,
    mc_head: nn.Module,
    model_name: str,
    input_ids: Tensor,
    mc_token_ids: Tensor,
    attention_mask: Tensor | None = None,
    labels: Tensor | None = None,
    mc_labels: Tensor | None = None,
    *,
    lm_loss_weight: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    """Run trunk, LM head, and MC head over 3-D ``(N, C, L)`` inputs and compute joint losses."""
    N, C, L, flat_ids, flat_mask, _ = flatten_multiple_choice_inputs(
        model_name, input_ids, attention_mask
    )
    outputs = transformer(flat_ids, attention_mask=flat_mask)
    hidden: Tensor = outputs.last_hidden_state
    H = int(hidden.shape[-1])

    lm_logits_flat: Tensor = lm_head(hidden)
    V = int(lm_logits_flat.shape[-1])
    lm_logits = lm_logits_flat.reshape(N, C, L, V)
    mc_logits: Tensor = mc_head(hidden.reshape(N, C, L, H), mc_token_ids)

    lm_loss: Tensor | None = None
    mc_loss: Tensor | None = None
    if labels is not None:
        shift_logits = lm_logits[:, :, :-1, :].reshape(N * C * (L - 1), V)
        shift_labels = labels[:, :, 1:].reshape(N * C * (L - 1)).long()
        lm_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
    if mc_labels is not None:
        mc_loss = F.cross_entropy(mc_logits, mc_labels.long())

    total_loss: Tensor | None = None
    if lm_loss is not None and mc_loss is not None:
        total_loss = (
            mc_loss + lm_loss_weight * lm_loss if lm_loss_weight != 1.0 else lm_loss + mc_loss
        )
    elif lm_loss is not None:
        total_loss = lm_loss
    elif mc_loss is not None:
        total_loss = mc_loss
    return lm_logits, mc_logits, total_loss, lm_loss, mc_loss


def compute_qa_loss(
    start_logits: Tensor,
    end_logits: Tensor,
    start_positions: Tensor | None,
    end_positions: Tensor | None,
) -> Tensor | None:
    """Compute averaged span-extraction cross-entropy loss with out-of-window index clamping."""
    if start_positions is None or end_positions is None:
        return None
    ignored = int(start_logits.shape[1])
    start_t = start_positions.long().clip(min=0, max=ignored)
    end_t = end_positions.long().clip(min=0, max=ignored)
    if float((start_t != ignored).float().sum().item()) == 0.0:
        return (start_logits.sum() + end_logits.sum()) * 0.0
    return (
        F.cross_entropy(start_logits, start_t, ignore_index=ignored)
        + F.cross_entropy(end_logits, end_t, ignore_index=ignored)
    ) / 2.0
