"""Surgery on a model's vocabulary-sized tables: the pieces ``resize_token_embeddings`` is built from.

A model's vocabulary lives in three places that have to agree after a resize: the
table that looks token ids up, the projection that scores them (tied to the table
or not), and the config's size fields.  :class:`~lucid.models.PretrainedModel`
decides *which* tables a model has; this module only builds the replacements --
each on the device and dtype of what it replaces, keeping every row both have,
and drawing the rest from the old rows' own statistics or the family's own
initialiser -- so the base class owns the rule and no family repeats the arithmetic.
The one thing a replacement does not take from what it replaces is its padding row:
that is the config's to say, and the caller passes it in.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, TypeGuard, runtime_checkable

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.nn.functional._index_checks import _padding_row

__all__ = [
    "OutputHead",
    "VocabLinear",
    "VocabSized",
    "WrappedProjection",
    "fit_vocab_bias",
    "output_head",
    "resized_adapter_update",
    "resized_embedding",
    "resized_projection",
    "resized_vocab_size",
    "resolved_padding",
]

#: How much of the old rows' covariance the new rows are drawn with: they land within a
#: hair of the old rows' mean, the reference's value for ``mean_resizing``.
_COVARIANCE_SCALE: Final = 1e-9

#: What a family hands in to initialise a table it has just allocated, the way it
#: initialises the tables it builds itself.
type InitTable = Callable[[nn.Embedding | nn.Linear], None]


@runtime_checkable
class VocabSized(Protocol):
    """A module that owns a vocabulary-sized parameter beside the projection it holds.

    BERT's prediction head keeps its output bias on itself, not on the ``Linear``
    that decodes, so replacing that ``Linear`` leaves a bias of the old length
    behind.  The holder fits it.
    """

    def fit_vocab(self, vocab: int, *, mean_resizing: bool = False) -> None: ...


#: What a linear of the vocabulary's width is to the head: the ``"base"`` projection (the one a
#: tied table is bound to), a trained ``"copy"`` of it, or an adapter's low-rank ``"update"`` of it.
type VocabRole = Literal["base", "copy", "update"]


@dataclass(frozen=True, slots=True)
class VocabLinear:
    """One linear of the vocabulary's width: the child ``name`` of ``holder``.

    Parameters
    ----------
    holder : nn.Module
        The module (or ``ModuleDict``) that holds it.
    name : str
        Its key there.
    role : {"base", "copy", "update"}
        What it is to the head.
    """

    holder: nn.Module
    name: str
    role: VocabRole

    @property
    def linear(self) -> nn.Linear:
        """The module there now."""
        found = self.holder._modules.get(self.name)
        if not isinstance(found, nn.Linear):
            raise NotImplementedError(
                f"resize_token_embeddings: {type(found).__name__} in the output head is not an "
                f"nn.Linear and cannot be resized"
            )
        return found


@runtime_checkable
class WrappedProjection(Protocol):
    """A module that stands where the output projection was and holds its linears.

    An adapter's layer says here which of its parts have a row per token, so
    they can be resized with the table; ``lucid.peft`` implements it.
    """

    def _lucid_vocab_linears(self) -> list[tuple[nn.Module, str, VocabRole]]:
        """``(holder, name, role)`` of each part; ``NotImplementedError`` if it cannot resize."""
        ...

    def _lucid_fit_vocab(self, num_tokens: int) -> None:
        """Record the width the parts now have."""
        ...


@dataclass(frozen=True, slots=True)
class OutputHead:
    """What has to keep an output head's width: its linears, their wrappers and their owners.

    Parameters
    ----------
    linears : list of VocabLinear
        Every linear with a row per token, in the head or in a wrapper's copy of it.
    wrappers : list of WrappedProjection
        The wrappers met on the way, which record the width themselves.
    owners : list of nn.Module
        The modules that hold the head (one per copy), which may keep a bias beside it.
    """

    linears: list[VocabLinear] = field(default_factory=list)
    wrappers: list[WrappedProjection] = field(default_factory=list)
    owners: list[nn.Module] = field(default_factory=list)


def output_head(root: nn.Module, path: str, vocab: int) -> OutputHead:
    """The parts of the output head at ``path`` in ``root`` that keep the vocabulary's width.

    Wrappers that say what they hold (:class:`WrappedProjection`) are walked through,
    wherever on the path they stand.  A head that is neither a linear nor wrapped,
    and holds no adapter or quantized layer, has no part here.

    Parameters
    ----------
    root : nn.Module
        The model that holds the head.
    path : str
        The head's dotted path under ``root``.
    vocab : int
        The number of tokens the head scores now.

    Returns
    -------
    OutputHead
        The linears, wrappers and owners found.

    Raises
    ------
    NotImplementedError
        An adapter or a quantized layer that does not say which of its parts follow the
        vocabulary holds a row per token.  Nothing is changed.
    """
    names = path.split(".")
    found = OutputHead(owners=[root] if len(names) == 1 else [])
    _collect(found, root, names, "base", vocab)
    return found


def _collect(
    found: OutputHead, holder: nn.Module, names: list[str], role: VocabRole, vocab: int
) -> None:
    """Add to ``found`` what stands at ``names`` under ``holder``, seen as ``role``."""
    name, *rest = names
    module = holder._modules.get(name)
    if module is None:
        return
    if isinstance(module, WrappedProjection):
        found.wrappers.append(module)
        for inner, key, part in module._lucid_vocab_linears():
            _collect(found, inner, [key, *rest], role if part == "base" else part, vocab)
    elif not rest and isinstance(module, nn.Linear):
        found.linears.append(VocabLinear(holder, name, role))
    elif rest and not _is_opaque(module):
        if len(rest) == 1:
            found.owners.append(module)
        _collect(found, module, rest, role, vocab)
    elif _is_opaque(module) or any(
        _is_opaque(inner) and _output_width(inner) == vocab for inner in module.modules()
    ):
        raise NotImplementedError(
            f"resize_token_embeddings: {type(module).__name__} in the output head keeps a row "
            f"per token inside an adapter or a quantized layer and cannot be resized; unload or "
            f"merge the adapter first, or resize before quantizing"
        )


def _is_opaque(module: nn.Module) -> bool:
    """Whether ``module`` is an adapter's layer or a quantized one, by what it is made of."""
    return hasattr(module, "get_base_layer") or any(
        cls.__module__.startswith("lucid.nn.quantized") for cls in type(module).__mro__
    )


def _output_width(module: nn.Module) -> object:
    """The ``out_features`` of ``module``, or of the layer an adapter wraps."""
    base = getattr(module, "get_base_layer", None)
    return getattr(module if base is None else base(), "out_features", None)


def _parameter_pairs(
    new: nn.Embedding | nn.Linear, old: nn.Embedding | nn.Linear
) -> list[tuple[nn.Parameter, nn.Parameter]]:
    """``(new, old)`` for the weight, and for the bias when both have one."""
    pairs = [(new.weight, old.weight)]
    if not (isinstance(new, nn.Linear) and isinstance(old, nn.Linear)):
        return pairs
    if new.bias is not None and old.bias is not None:
        pairs.append((new.bias, old.bias))
    return pairs


def _inherit(new: nn.Embedding | nn.Linear, old: nn.Embedding | nn.Linear) -> None:
    """Write the rows ``new`` and ``old`` share into ``new``, with ``old``'s train mode and freezing."""
    new.train(old.training)
    with lucid.no_grad():
        for fresh, kept in _parameter_pairs(new, old):
            keep = min(int(kept.shape[0]), int(fresh.shape[0]))
            fresh[:keep] = kept[:keep]
    for fresh, kept in _parameter_pairs(new, old):
        fresh.requires_grad = kept.requires_grad


def _mean_rows(weight: Tensor, added: int) -> Tensor:
    """``added`` rows drawn from the statistics of the rows of ``weight``.

    The rows' mean and covariance (in float32) give a normal distribution; its
    covariance is scaled by ``1e-9``, so each new row sits a hair from the mean
    rather than at a random point of the embedding space.  A covariance that is not
    positive definite (fewer rows than dimensions, say) has no such distribution,
    and every new row is the mean.  The draw follows ``lucid.manual_seed``.
    """
    rows = weight.detach().float()
    mean = rows.mean(dim=0)
    centered = rows - mean
    covariance = (centered.mT @ centered) / int(rows.shape[0])
    factor, info = lucid.linalg.cholesky_ex(_COVARIANCE_SCALE * covariance)
    if int(info.item()) != 0:
        return mean.unsqueeze(0).repeat(added, 1).to(weight.dtype)
    noise = lucid.randn(added, int(rows.shape[1]), device=rows.device.type)
    return (mean + noise @ factor.mT).to(weight.dtype)


def _mean_entries(bias: Tensor, added: int) -> Tensor:
    """``added`` entries drawn from a normal with the mean and standard deviation of ``bias``.

    The standard deviation is the sample one, as the reference's; a bias of one entry
    has none, and its entries repeat it.  The draw follows ``lucid.manual_seed``.
    """
    entries = bias.detach().float()
    device = entries.device.type
    spread = entries.std() if int(entries.shape[0]) > 1 else lucid.zeros((), device=device)
    noise = lucid.randn(added, device=device)
    return (entries.mean() + noise * spread).to(bias.dtype)


def _draw_added(new: nn.Embedding | nn.Linear, old: nn.Embedding | nn.Linear) -> None:
    """Give the rows ``new`` has past ``old``'s the mean-resizing draw: weight rows, then bias entries."""
    first = int(old.weight.shape[0])
    added = int(new.weight.shape[0]) - first
    if added <= 0:
        return
    with lucid.no_grad():
        for position, (fresh, kept) in enumerate(_parameter_pairs(new, old)):
            fresh[first:] = _mean_rows(kept, added) if position == 0 else _mean_entries(kept, added)


def _is_int(value: object) -> TypeGuard[int]:
    """An ``int`` that is not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _pad_multiple(value: object) -> int | None:
    """``value`` as a multiple to round up to: ``None`` for none, else a positive ``int`` or ``ValueError``."""
    if value is None:
        return None
    if _is_int(value) and value > 0:
        return value
    raise ValueError(
        f"Asking to pad the embedding matrix to a multiple of `{value}`, "
        f"which is not a positive integer. Please make sure to pass a positive integer"
    )


def resized_vocab_size(current: int, new_num_tokens: object, pad_to_multiple_of: object) -> int:
    """The row count a resize asks for: ``new_num_tokens`` (``current`` if ``None``), rounded up to a multiple.

    Both requests are the caller's, so they are checked here rather than trusted.

    Parameters
    ----------
    current : int
        The table's present row count.
    new_num_tokens : int or None
        The requested size, or ``None`` to keep ``current``.
    pad_to_multiple_of : int or None
        Round the size up to a multiple of this, as the reference does to keep a
        table's shape friendly to the hardware; ``None`` for no rounding.

    Returns
    -------
    int
        The row count to resize to.

    Raises
    ------
    TypeError
        If ``new_num_tokens`` is neither an ``int`` nor ``None``.
    ValueError
        If ``new_num_tokens`` is below 1, or ``pad_to_multiple_of`` is not a
        positive ``int``.
    """
    multiple = _pad_multiple(pad_to_multiple_of)
    if new_num_tokens is None:
        size = current
    elif not _is_int(new_num_tokens):
        raise TypeError(
            f"resize_token_embeddings: new_num_tokens must be an int or None, "
            f"got {type(new_num_tokens).__name__}"
        )
    elif new_num_tokens < 1:
        raise ValueError(
            f"resize_token_embeddings: new_num_tokens must be positive, got {new_num_tokens}"
        )
    else:
        size = new_num_tokens
    return size if multiple is None else -(-size // multiple) * multiple


def resolved_padding(padding_idx: int | None, num_tokens: int) -> int | None:
    """``padding_idx`` as the row it is in a ``num_tokens``-row table, or ``None`` for none.

    ``nn.Embedding``'s own reading, shared rather than copied: a negative index counts from the
    end of *this* table, so the same id is another row in a table of another size.

    Parameters
    ----------
    padding_idx : int or None
        A pad id as a config holds it; ``None`` for no padding row.
    num_tokens : int
        The row count of the table the id indexes.

    Returns
    -------
    int or None
        The row, in ``[0, num_tokens)``; ``None`` if ``padding_idx`` is.

    Raises
    ------
    ValueError
        If ``padding_idx`` is outside ``[-num_tokens, num_tokens)``.
    """
    return _padding_row(padding_idx, num_tokens, "resize_token_embeddings")


def _zero_fresh_padding(new: nn.Embedding, old: nn.Embedding) -> None:
    """Put ``new``'s padding row to zero if it is a row ``old`` did not have.

    A padding row is zero where it is made, as ``Embedding`` makes it.  A resize that grows the
    table past a from-the-end pad id makes the row, so it is zeroed here, after the mean-resizing
    draw that would otherwise fill it.  A row ``old`` had is carried with its values, whether or
    not it was the padding row: the leading rows are the old table's, and a checkpoint's own
    values for a pad row are not this function's to change.
    """
    row = new.padding_idx
    if row is None or row < int(old.weight.shape[0]):
        return
    with lucid.no_grad():
        new.weight[row] = lucid.zeros(
            int(new.weight.shape[1]), dtype=new.weight.dtype, device=new.weight.device.type
        )


def resized_embedding(
    old: nn.Embedding,
    num_tokens: int,
    init: InitTable,
    *,
    padding_idx: int | None,
    mean_resizing: bool = False,
) -> nn.Embedding:
    """A table of ``num_tokens`` rows holding the leading rows of ``old``.

    The new table is initialised by ``init`` first, so that the family's rule (not
    the framework's default) is what draws any row the old table lacks; the kept
    rows are copied over it afterwards.  With ``mean_resizing`` those new rows are
    redrawn from the statistics of the old ones instead (see :func:`_mean_rows`).
    The padding row is ``padding_idx``, not ``old``'s: a table's padding row is the
    config's pad id resolved against the table's own size, so it is the caller's to
    pass.  It is zero when it is a row the table is growing, and the old row's values
    when ``old`` had the row.

    Parameters
    ----------
    old : nn.Embedding
        The table to replace; it is not modified.
    num_tokens : int
        Row count of the new table.
    init : InitTable
        The family's initialiser for a table it has just allocated.
    padding_idx : int or None, keyword-only
        The new table's padding row, as :func:`resolved_padding` gives it for the new
        row count.  ``None`` for a table with none.
    mean_resizing : bool, optional, keyword-only
        Draw the new rows from the old rows' mean and covariance.  Default: ``False``.

    Returns
    -------
    nn.Embedding
        The new table, on ``old``'s device and dtype, in its train mode and with
        its ``requires_grad``.
    """
    new = nn.Embedding(
        num_tokens,
        old.embedding_dim,
        padding_idx=padding_idx,
        max_norm=old.max_norm,
        norm_type=old.norm_type,
        scale_grad_by_freq=old.scale_grad_by_freq,
        sparse=old.sparse,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    init(new)
    _inherit(new, old)
    if mean_resizing:
        _draw_added(new, old)
    _zero_fresh_padding(new, old)
    return new


def resized_projection(
    old: nn.Linear, num_tokens: int, init: InitTable, *, mean_resizing: bool = False
) -> nn.Linear:
    """A ``Linear`` scoring ``num_tokens`` tokens, holding the leading rows of ``old``.

    The counterpart of :func:`resized_embedding` for an output head that is not
    tied to the input table, so it is a table of its own to resize.

    Parameters
    ----------
    old : nn.Linear
        The head to replace; it is not modified.
    num_tokens : int
        Output width of the new head.
    init : InitTable
        The family's initialiser for a table it has just allocated.
    mean_resizing : bool, optional, keyword-only
        Draw the new rows, and the new bias entries, from the old ones' statistics.
        Default: ``False``.

    Returns
    -------
    nn.Linear
        The new head, with the bias ``old`` had, on its device and dtype.
    """
    new = nn.Linear(
        old.in_features,
        num_tokens,
        bias=old.bias is not None,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    init(new)
    _inherit(new, old)
    if mean_resizing:
        _draw_added(new, old)
    return new


def _zero_table(table: nn.Embedding | nn.Linear) -> None:
    """Zero the weight, and the bias if there is one."""
    with lucid.no_grad():
        table.weight.zero_()
        if isinstance(table, nn.Linear) and table.bias is not None:
            table.bias.zero_()


def resized_adapter_update(old: nn.Linear, num_tokens: int) -> nn.Linear:
    """An adapter's output factor at ``num_tokens`` rows: the rows it has, and zero for new ones.

    A zero row adds nothing, so a new token is scored by the base projection alone, as an
    adapter starts out.

    Parameters
    ----------
    old : nn.Linear
        The factor to replace; it is not modified.
    num_tokens : int
        Output width of the new factor.

    Returns
    -------
    nn.Linear
        The new factor, on ``old``'s device and dtype, with its ``requires_grad``.
    """
    return resized_projection(old, num_tokens, _zero_table)


def fit_vocab_bias(bias: Tensor, vocab: int, *, mean_resizing: bool = False) -> Tensor:
    """``bias`` fitted to ``vocab`` entries: the leading ones kept, any new ones zero.

    A bias that follows a tied head gets zeros; one that belongs to a head of its own
    gets, with ``mean_resizing``, draws from the old entries' mean and spread.

    Parameters
    ----------
    bias : Tensor
        A one-dimensional output bias, one entry per token.
    vocab : int
        The number of tokens the head now scores.
    mean_resizing : bool, optional, keyword-only
        Draw the new entries from the old ones' mean and spread instead of zeros.

    Returns
    -------
    Tensor
        ``bias`` itself if it already has ``vocab`` entries, else a new parameter
        of that size on the same device and dtype.
    """
    have = int(bias.shape[0])
    if have == vocab:
        return bias
    kept = bias.detach()[: min(have, vocab)].clone()
    if vocab > have:
        if mean_resizing:
            pad = _mean_entries(bias, vocab - have)
        else:
            pad = lucid.zeros(vocab - have, dtype=kept.dtype, device=kept.device.type)
        kept = lucid.cat([kept, pad])
    return nn.Parameter(kept, requires_grad=bias.requires_grad)
