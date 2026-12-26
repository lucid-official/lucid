"""The additive mask a model hands to attention, built from boolean keep-masks.

One place decides what "hidden" means for the whole zoo: ``-inf``, so a
hidden key has probability exactly 0 however large the scores are.  A finite
stand-in such as ``-1e4`` wins the softmax as soon as every visible score is
below about that, and two of them added overflow float16.

The engine answers zeros for a query with no key left.  A model's padded rows
average their values instead, so such a row is given back the keys it could
have seen without the padding, here, before the mask is built.  Combine the
boolean masks first and convert once: adding two finished masks would leave
rows with no key.
"""

from typing import TYPE_CHECKING

import lucid
from lucid._tensor.tensor import Tensor
from lucid.nn.functional.attention import _keep_mask_to_additive

if TYPE_CHECKING:
    from lucid._types import DTypeLike

__all__ = ["attention_bias", "causal_keep"]


def attention_bias(
    keep: Tensor, *, within: Tensor | None = None, dtype: DTypeLike = lucid.float32
) -> Tensor:
    """``0`` where a query may attend, ``-inf`` where it may not.

    Parameters
    ----------
    keep : Tensor
        Boolean, ``True`` to attend, broadcastable to ``(..., T_q, T_k)`` —
        a padding mask, typically.
    within : Tensor or None, optional, keyword-only
        Boolean mask every row is confined to, a causal triangle typically.
        Every one of its own rows must have a key.
    dtype : DTypeLike, optional, keyword-only
        Dtype of the result.

    Returns
    -------
    Tensor
        The additive mask of ``keep & within``, broadcast.  A query row left
        without a key by that intersection gets ``within`` (every key when
        ``within`` is ``None``), so no row is all ``-inf``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._attention_mask import attention_bias
    >>> keep = lucid.tensor([[True, False], [False, False]])
    >>> attention_bias(keep).tolist()
    [[0.0, -inf], [0.0, 0.0]]

    The second row had nothing left, so it attends to every key.
    """
    allowed = keep if within is None else keep & within
    if int(allowed.shape[-1]) > 0:  # no key at all: nothing to fall back to
        empty = allowed.to(lucid.float32).amax(dim=-1, keepdim=True) == 0.0
        allowed = allowed | (empty if within is None else empty & within)
    return _keep_mask_to_additive(allowed, dtype)


def causal_keep(length: int, device: str) -> Tensor:
    """The boolean keep-mask of causal attention: query ``i`` may see key ``j <= i``.

    Parameters
    ----------
    length : int
        Number of queries, and of keys.
    device : str
        Device of the mask.

    Returns
    -------
    Tensor
        ``(length, length)``, ``True`` on and below the diagonal.

    Notes
    -----
    The triangle is cut from floats and compared, since a boolean ``tril``
    has no Core ML form.
    """
    return lucid.tril(lucid.ones((length, length), device=device)) > 0.5
