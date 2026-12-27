"""A traced call's result as a tree that outlives the trace (``return_spec``).

Every tensor becomes a slot of the executable's outputs, an argument of the
call, or is kept as it is: a constant the trace made, or a tensor from outside
that no traced op read.  :func:`same_result` says whether two traces returned
alike.  The tree is made of tagged nodes:

* ``return out``                     →  ``("tensor", 0)``
* ``return out, labels``             →  ``("tuple", [("tensor", 0), ("argument", 1)])``
* ``return {"loss": l, "aux": x}``   →  ``("dict", [("loss", ("tensor", 0)),
  ("aux", ("tensor", 1))])``
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from lucid._C import engine as _C_engine

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

__all__ = ["extract_return_impls", "repack_outputs", "same_result", "same_value"]


def extract_return_impls(
    value: object, tracer: _C_engine.compile.Tracer, leaves: Sequence[Tensor]
) -> tuple[object, list[int], tuple[_C_engine.TensorImpl, ...]]:
    """Walk ``value`` and replace every Tensor with a slot descriptor.

    The slots' tensors are handed to the tracer (``keep_answer``), so the
    result can stand as the call if the trace is refused for a tensor the
    call made and keeps (:func:`~lucid.compile._core.buffer_writes.held_writes`).

    Parameters
    ----------
    value : object
        What the traced call returned.
    tracer : Tracer
        The finished trace.
    leaves : sequence of Tensor
        The call's tensors (:func:`~lucid.compile._core.signature.leaf_tensors`).

    Returns
    -------
    return_spec : object
        The tree of the result.  A tensor an op read or made is
        ``("tensor", slot)``.  An argument no op read (``return out, labels``)
        is ``("argument", index)`` into ``leaves``, so each call answers with
        the tensor it was given.  A constant the trace made is
        ``("constant", tensor)``, and any other tensor no op read
        ``("passthrough", tensor)``.
    explicit_outputs : list of int
        The trace ids the slots refer to, in slot order.
    unread : tuple of TensorImpl
        The tensors from outside, arguments included, that no op read.  Like
        a tensor the trace was fed, one that a closure, a global or a module
        holds must be watched for replacement.
    """
    from lucid._dispatch import _unwrap
    from lucid._tensor.tensor import Tensor

    flat_ids: list[int] = []
    flat_impls: list[_C_engine.TensorImpl] = []
    unread: list[_C_engine.TensorImpl] = []
    given: dict[int, int] = {}
    for i, leaf in enumerate(leaves):
        given.setdefault(id(_unwrap(leaf)), i)

    def leaf_of(t: Tensor) -> tuple[str, object]:
        """The leaf of one tensor, noting what the lists above collect."""
        impl = _unwrap(t)
        tid = tracer.read_id(impl)
        if tid is not None:
            flat_ids.append(int(tid))
            flat_impls.append(impl)
            return ("tensor", len(flat_ids) - 1)
        if tracer.made_here(impl):
            # A constant the trace made and folded: eager answers a new
            # tensor on every call, and so does the compiled call.
            return ("constant", t)
        unread.append(impl)
        index = given.get(id(impl))
        return ("passthrough", t) if index is None else ("argument", index)

    def visit(v: object) -> object:
        """The node of ``v``, its children visited in order."""
        if isinstance(v, Tensor):
            return leaf_of(v)
        if isinstance(v, (tuple, list)):
            return ("tuple" if isinstance(v, tuple) else "list", [visit(x) for x in v])
        if isinstance(v, Mapping):
            return ("dict", [(k, visit(x)) for k, x in v.items()])
        # Dataclass or BaseModelOutput-style record: walk its
        # __dict__-equivalent in declaration order.  We require
        # ``__dataclass_fields__`` to avoid blindly mutating arbitrary
        # objects.
        fields = getattr(v, "__dataclass_fields__", None)
        if fields is not None:
            kvs = [(fname, visit(getattr(v, fname))) for fname in fields]
            return ("dataclass", type(v), kvs)
        # Anything else (None, scalar, str, …) passes through as-is.
        return ("scalar", v)

    spec = visit(value)
    tracer.keep_answer(flat_impls)
    # ``visit`` refers to itself, so the list outlives this call until a
    # collection: emptied, it holds no tensor anyone could take for a holder.
    flat_impls.clear()
    return spec, flat_ids, tuple(unread)


def repack_outputs(
    spec: object, outs_wrapped: Sequence[object], leaves: Sequence[Tensor]
) -> object:
    """Inverse of :func:`extract_return_impls`.

    Parameters
    ----------
    spec : object
        A ``return_spec`` tree of :func:`extract_return_impls`.
    outs_wrapped : sequence
        The executable's outputs, one per tensor slot.
    leaves : sequence of Tensor
        This call's tensors, in the order the tree was made with.

    Returns
    -------
    object
        The result in its original structure.
    """
    from lucid._tensor.tensor import Tensor

    tag = spec[0]
    out: object
    if tag == "tensor":
        out = outs_wrapped[spec[1]]
    elif tag == "argument":
        out = leaves[spec[1]]
    elif tag in ("passthrough", "scalar"):
        out = spec[1]
    elif tag == "constant":
        out = spec[1].clone() if isinstance(spec[1], Tensor) else spec[1]
    elif tag in ("tuple", "list"):
        items = [repack_outputs(child, outs_wrapped, leaves) for child in spec[1]]
        out = tuple(items) if tag == "tuple" else items
    elif tag in ("dict", "dataclass"):
        named = {k: repack_outputs(child, outs_wrapped, leaves) for (k, child) in spec[-1]}
        out = named if tag == "dict" else spec[1](**named)
    else:
        raise RuntimeError(f"repack_outputs: unknown spec tag {tag!r}")
    return out


def same_value(first: object, second: object) -> bool:
    """Whether a value the call did not take as an argument is the same in both.

    Parameters
    ----------
    first, second : object
        A constant of the trace, a tensor it was fed or a returned value, as each
        of two traces saw it.

    Returns
    -------
    bool
        ``False`` too for objects that cannot be told apart by value.
    """
    from lucid._dispatch import _wrap
    from lucid._tensor.tensor import Tensor

    if first is second:
        return True
    if isinstance(first, _C_engine.TensorImpl) and isinstance(second, _C_engine.TensorImpl):
        first, second = _wrap(first), _wrap(second)
    if isinstance(first, Tensor) and isinstance(second, Tensor):
        return (
            first.shape == second.shape
            and first.dtype == second.dtype
            and first.device == second.device
            and bool((first.detach() == second.detach()).all().item())
        )
    plain = (bool, int, float, str, bytes, type(None))
    return type(first) is type(second) and type(first) in plain and repr(first) == repr(second)


def same_result(first: object, second: object) -> bool:
    """Whether two ``return_spec`` trees (:func:`extract_return_impls`) agree.

    Parameters
    ----------
    first, second : object
        The trees of two traces.

    Returns
    -------
    bool
        The same containers and slots, and the same kept values.
    """
    if not isinstance(first, tuple) or not isinstance(second, tuple) or first[0] != second[0]:
        return False
    tag = first[0]
    if tag in ("tensor", "argument"):
        same = first[1] == second[1]
    elif tag in ("tuple", "list"):
        same = len(first[1]) == len(second[1]) and all(
            map(same_result, first[1], second[1], strict=True)
        )
    elif tag in ("dict", "dataclass"):
        a, b = first[-1], second[-1]
        same = (
            first[1:-1] == second[1:-1]
            and [k for k, _ in a] == [k for k, _ in b]
            and all(same_result(x, y) for (_, x), (_, y) in zip(a, b, strict=True))
        )
    elif tag == "passthrough":
        same = first[1] is second[1]
    else:
        same = same_value(first[1], second[1])
    return bool(same)
