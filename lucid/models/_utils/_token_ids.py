"""What may be given as a special-token id: the shared type rules.

Configs (``LanguageModelConfig``) and ``generate`` (``_SamplingParams``) both
read ids from a caller, so both normalise them here.  Whether an id is a row of
the vocabulary is :func:`~lucid.models._utils._common.check_token_ids`'s job.
"""

import numbers

import lucid
from lucid._operands import _promotion

__all__ = ["one_token_id", "token_id_values"]


def one_token_id(owner: str, name: str, value: object) -> int:
    """``value`` as a plain ``int`` token id, or a ``TypeError`` naming ``name``.

    A ``bool``, a ``float`` and a string are refused: none of them is a row of a
    vocabulary.

    Parameters
    ----------
    owner : str
        The caller, named in the message.
    name : str
        The argument or config field.
    value : object
        What was given.

    Returns
    -------
    int
        The id.

    Raises
    ------
    TypeError
        ``value`` is not an integer.

    Examples
    --------
    >>> from lucid.models._utils._token_ids import one_token_id
    >>> one_token_id("Cfg", "pad_token_id", 3)
    3
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{owner}: {name} must be an int token id, got {value!r}")
    return int(value)


def token_id_values(owner: str, name: str, value: object) -> int | tuple[int, ...]:
    """``value`` as one token id, or as the tuple of ids a collection of them names.

    Parameters
    ----------
    owner : str
        The caller, named in the message.
    name : str
        The argument or config field.
    value : object
        An ``int``, a non-empty list, tuple or set of ints, or an integer tensor
        of at most one dimension.

    Returns
    -------
    int or tuple of int
        An ``int`` stays one; a collection becomes a tuple in its order (a set's
        is sorted).

    Raises
    ------
    TypeError
        Any other type, or an element that is not an integer.
    ValueError
        An empty collection, or a tensor of two or more dimensions.

    Examples
    --------
    >>> from lucid.models._utils._token_ids import token_id_values
    >>> token_id_values("Cfg", "eos_token_id", [5, 2])
    (5, 2)
    >>> token_id_values("Cfg", "eos_token_id", {5, 2})
    (2, 5)
    """
    if isinstance(value, lucid.Tensor):
        if value.ndim > 1:
            raise ValueError(
                f"{owner}: {name} must be a 1-D tensor of token ids, got shape "
                f"{tuple(value.shape)}"
            )
        if not _promotion.is_integer(value._impl.dtype):
            raise TypeError(f"{owner}: {name} must be an integer tensor, got {value.dtype}")
        value = value.tolist()
    if not isinstance(value, (list, tuple, set, frozenset)):
        return one_token_id(owner, name, value)
    if not value:
        raise ValueError(f"{owner}: {name} is empty; pass None for no such token")
    ids = tuple(one_token_id(owner, name, v) for v in value)
    return tuple(sorted(ids)) if isinstance(value, (set, frozenset)) else ids
