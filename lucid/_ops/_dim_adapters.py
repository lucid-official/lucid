"""Adapters of the ops that take a ``dim`` (or an ``offset``) and nothing else to normalise.

``cat`` / ``stack`` (a join), ``unsqueeze``, ``expand_dims``, ``unbind`` and ``diagonal`` used to
hand their integer arguments to the engine binding as they came: a bool was read as ``1``, and a
float was refused with the binding's own message.  Each now reads them through
:func:`lucid._operands._scalar_args._as_int` first, so the rule -- an integer, a NumPy integer or a 0-d
integer tensor; nothing else -- has the one owner every other dim has.  The adapters keep their
engine op's signature (``_keep_engine_signature``), so the public signature and stub do not move.
"""

from collections.abc import Callable, Sequence

from lucid._C import engine as _C_engine
from lucid._operands import _promotion
from lucid._dispatch import _promote_impls
from lucid._ops._adapters import _keep_engine_signature
from lucid._operands._scalar_args import _as_int

_Impl = _C_engine.TensorImpl


def _read_dim(
    op: str, args: tuple[object, ...], kwargs: dict[str, object]
) -> tuple[tuple[object, ...], dict[str, object]]:
    """``args`` / ``kwargs`` of a call whose first argument after the operands is ``dim``,
    with that dim read as the plain ``int`` it holds (:func:`_as_int`)."""
    if args:
        return (_as_int(op, "dim", args[0]), *args[1:]), kwargs
    if "dim" in kwargs:
        return args, {**kwargs, "dim": _as_int(op, "dim", kwargs["dim"])}
    return args, kwargs


def _make_join_adapter(engine_fn: Callable[..., _Impl], op: str = "") -> Callable[..., _Impl]:
    """Wrap a joining engine op (cat, stack, ...) so it takes mixed dtypes.

    The engine joins tensors of a single dtype only, so ``cat`` of an
    ``int64`` and a ``float32`` raised ``DtypeMismatch``, where the
    reference joins them at their common dtype.  The inputs are brought
    there first; inputs that already agree pass straight through.

    Every join ranks its inputs as dimensioned: ``hstack`` and ``vstack`` lift a
    0-d input to a row first, so it does not rank below the others as in ``a * b``.

    ``op`` names a join that takes a ``dim`` (``cat``, ``stack``): it is read
    as an ``int`` before the engine sees it, so a bool or a float is refused.
    """

    def _adapter(tensors: Sequence[_Impl], *args: object, **kwargs: object) -> _Impl:
        joined = _promote_impls(tensors, tiers=_promotion.Tiers.DIMENSIONED)
        if op:
            args, kwargs = _read_dim(op, args, kwargs)
        return engine_fn(joined, *args, **kwargs)

    _keep_engine_signature(_adapter, engine_fn)
    return _adapter


def _unsqueeze_adapter(x_impl: _Impl, dim: int) -> _Impl:
    """unsqueeze(x, dim) — ``dim`` read through the owner, not left to the binding."""
    return _C_engine.unsqueeze(x_impl, _as_int("unsqueeze", "dim", dim))


_keep_engine_signature(_unsqueeze_adapter, _C_engine.unsqueeze)


def _expand_dims_adapter(x_impl: _Impl, dim: int) -> _Impl:
    """expand_dims(x, dim) — ``dim`` read through the owner, not left to the binding."""
    return _C_engine.expand_dims(x_impl, _as_int("expand_dims", "dim", dim))


_keep_engine_signature(_expand_dims_adapter, _C_engine.expand_dims)


def _unbind_adapter(x_impl: _Impl, dim: int = 0) -> list[_Impl]:
    """unbind(x, dim=0) — ``dim`` read through the owner, not left to the binding."""
    return _C_engine.unbind(x_impl, _as_int("unbind", "dim", dim))


_keep_engine_signature(_unbind_adapter, _C_engine.unbind)


def _diagonal_adapter(x_impl: _Impl, offset: int = 0, dim1: int = -2, dim2: int = -1) -> _Impl:
    """diagonal(x, offset=0, dim1=-2, dim2=-1) — each read through the owner."""
    return _C_engine.diagonal(
        x_impl,
        _as_int("diagonal", "offset", offset),
        _as_int("diagonal", "dim1", dim1),
        _as_int("diagonal", "dim2", dim2),
    )


_keep_engine_signature(_diagonal_adapter, _C_engine.diagonal)
