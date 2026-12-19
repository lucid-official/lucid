"""An in-place write into a tensor in the graph keeps it there (LCD-1130).

Overwriting every value of a tensor that requires grad does not take it out of
the graph: the reference keeps it, with the derivative of the write — zero
toward the values it replaced, and the source's gradient to the source when the
source requires one (``CopyBackwards``, ``FillBackward``, ``MaskedFillBackward``
and so on).  Lucid cut it off instead where the write had no graph of its own
(``copy_`` of a constant, a comparison such as ``eq_``), so a loss built from the
tensor could not be differentiated ("does not require grad"), and read a 0-d
tensor value of ``fill_`` as a constant, so the value never saw a gradient.  A
source that did carry a graph replaced the old position outright, leaving
``w.grad`` ``None`` where the reference fills zeros.

The class is one rule — *an in-place write into a tensor in the graph stays in
the graph, with the derivative of the write* — and every in-place writer is
held to it here, against three kinds of source:

* ``constant``: a value with no graph (a plain tensor, or a number);
* ``grad``: a tensor that requires grad, handed over as the source;
* ``scalar``: a 0-d tensor that requires grad, as the value of a fill.

Each case writes over ``buf = w * 1``, backpropagates ``(buf * 2).sum()`` and
compares what the reference shows: whether ``buf`` still requires grad and has a
``grad_fn``, and the gradient of ``w`` and of every operand.  The same cases run
again with a live view of ``buf``, which the write has to re-derive.

``logical_and_`` and its siblings are held to the rule but not to the reference's
gradient: on a float tensor the reference answers them with a ``MulBackward``
node whose gradient is the operand's (an artefact of how it spells the op),
where the derivative of a boolean result is zero.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import pytest

import lucid

CONSTANT = "constant"
GRAD = "grad"
SCALAR = "scalar"


@dataclass
class _Rig:
    """One case's operands: ``buf`` is ``w * 1``, a tensor in the graph."""

    kind: str
    w: lucid.Tensor
    full: lucid.Tensor
    pair: lucid.Tensor
    scalar: lucid.Tensor
    index: lucid.Tensor
    mask: lucid.Tensor
    buf: lucid.Tensor

    @property
    def value(self) -> lucid.Tensor | float:
        """What a fill writes: a 0-d tensor that requires grad, or a plain number."""
        return self.scalar if self.kind == SCALAR else 3.0

    @property
    def source(self) -> lucid.Tensor:
        """The full-size tensor a copy writes."""
        return self.scalar if self.kind == SCALAR else self.full


def _rig(lib: ModuleType, device: str, kind: str) -> _Rig:
    kw = {"device": device} if lib is lucid else {}
    w = lib.tensor([0.5, 1.5, 2.5], requires_grad=True, **kw)
    return _Rig(
        kind=kind,
        w=w,
        full=lib.tensor([4.0, 5.0, 6.0], requires_grad=kind == GRAD, **kw),
        pair=lib.tensor([7.0, 8.0], requires_grad=kind == GRAD, **kw),
        scalar=lib.tensor(3.0, requires_grad=kind == SCALAR, **kw),
        index=lib.tensor([0, 2], **kw),
        mask=lib.tensor([True, False, True], **kw),
        buf=w * 1,
    )


type Write = Callable[[_Rig], object]

_NO_GRAD_SOURCE = (CONSTANT,)
_TENSOR_SOURCE = (CONSTANT, GRAD)
_VALUE_SOURCE = (CONSTANT, SCALAR)

# name -> (the kinds of source it takes, the write).
_WRITERS: dict[str, tuple[tuple[str, ...], Write]] = {
    "copy_": ((CONSTANT, GRAD, SCALAR), lambda r: r.buf.copy_(r.source)),
    "fill_": (_VALUE_SOURCE, lambda r: r.buf.fill_(r.value)),
    "zero_": (_NO_GRAD_SOURCE, lambda r: r.buf.zero_()),
    "masked_fill_": (_VALUE_SOURCE, lambda r: r.buf.masked_fill_(r.mask, r.value)),
    "index_fill_": (_VALUE_SOURCE, lambda r: r.buf.index_fill_(0, r.index, r.value)),
    "index_copy_": (_TENSOR_SOURCE, lambda r: r.buf.index_copy_(0, r.index, r.pair)),
    "scatter_": (_TENSOR_SOURCE, lambda r: r.buf.scatter_(0, r.index, r.pair)),
    "put_": (_TENSOR_SOURCE, lambda r: r.buf.put_(r.index, r.pair)),
    "masked_scatter_": (_TENSOR_SOURCE, lambda r: r.buf.masked_scatter_(r.mask, r.pair)),
    "index_put_": (_TENSOR_SOURCE, lambda r: r.buf.index_put_((r.index,), r.pair)),
    "index_add_": (_TENSOR_SOURCE, lambda r: r.buf.index_add_(0, r.index, r.pair)),
    "scatter_add_": (_TENSOR_SOURCE, lambda r: r.buf.scatter_add_(0, r.index, r.pair)),
    "clamp_": (_VALUE_SOURCE, lambda r: r.buf.clamp_(min=r.value)),
    # A comparison writes its 0/1 result over the tensor: no derivative, and no
    # graph of its own for the engine to adopt.
    "eq_": (_TENSOR_SOURCE, lambda r: r.buf.eq_(r.full)),
    "ne_": (_TENSOR_SOURCE, lambda r: r.buf.ne_(r.full)),
    "ge_": (_TENSOR_SOURCE, lambda r: r.buf.ge_(r.full)),
    "gt_": (_TENSOR_SOURCE, lambda r: r.buf.gt_(r.full)),
    "le_": (_TENSOR_SOURCE, lambda r: r.buf.le_(r.full)),
    "lt_": (_TENSOR_SOURCE, lambda r: r.buf.lt_(r.full)),
}

# Held to the rule, not to the reference's gradient (see the module notes).
_LOGICAL: dict[str, Write] = {
    "logical_and_": lambda r: r.buf.logical_and_(r.full),
    "logical_or_": lambda r: r.buf.logical_or_(r.full),
    "logical_xor_": lambda r: r.buf.logical_xor_(r.full),
    "logical_not_": lambda r: r.buf.logical_not_(),
}

# The operand of a comparison gets a zero gradient from the reference's node and
# none from Lucid's: the result is a constant, so nothing is wired to the operand.
# The two read alike to a sum of gradients and differ only in ``.grad is None``.
_OPERAND_GETS_ZEROS = frozenset({"eq_", "ne_", "ge_", "gt_", "le_", "lt_"})

_CASES = [(name, kind) for name, (kinds, _) in _WRITERS.items() for kind in kinds]
_IDS = [f"{name}-{kind}" for name, kind in _CASES]


def _state(t: lucid.Tensor) -> tuple[bool, bool, bool]:
    """``(requires_grad, has a grad_fn, is_leaf)``."""
    return bool(t.requires_grad), t.grad_fn is not None, bool(t.is_leaf)


def _grad(t: lucid.Tensor) -> list[float] | None:
    return None if t.grad is None else [float(v) for v in t.grad.reshape(-1).tolist()]


def _walk(lib: ModuleType, device: str, name: str, kind: str, aliased: bool) -> dict[str, object]:
    r = _rig(lib, device, kind)
    view = r.buf[:2] if aliased else None
    _WRITERS[name][1](r)
    seen: dict[str, object] = {"buf": _state(r.buf)}
    loss = (r.buf * 2).sum()
    if view is not None:
        seen["view"] = _state(view)
        loss = loss + (view * 3).sum()
    loss.backward()
    grads = {n: _grad(getattr(r, n)) for n in ("w", "full", "pair", "scalar")}
    if name in _OPERAND_GETS_ZEROS and kind == GRAD and grads["full"] is None:
        grads["full"] = [0.0, 0.0, 0.0]
    seen["grads"] = grads
    return seen


@pytest.mark.parity
@pytest.mark.parametrize("aliased", [False, True], ids=["plain", "with-a-view"])
@pytest.mark.parametrize(("name", "kind"), _CASES, ids=_IDS)
def test_a_write_leaves_the_tensor_in_the_graph_as_the_reference_does(
    ref: ModuleType, name: str, kind: str, aliased: bool, device: str
) -> None:
    # The reference runs on its CPU against each Lucid device.
    assert _walk(lucid, device, name, kind, aliased) == _walk(ref, "cpu", name, kind, aliased)


@pytest.mark.parametrize("aliased", [False, True], ids=["plain", "with-a-view"])
@pytest.mark.parametrize(("name", "kind"), _CASES, ids=_IDS)
def test_a_write_keeps_the_tensor_tracked(name: str, kind: str, aliased: bool, device: str) -> None:
    r = _rig(lucid, device, kind)
    view = r.buf[:2] if aliased else None
    _WRITERS[name][1](r)

    assert _state(r.buf) == (True, True, False)
    assert r.buf.grad_fn is not None
    if view is not None:
        assert _state(view) == (True, True, False)
    (r.buf * 2).sum().backward()  # raises "does not require grad" for a tensor cut off the graph
    assert r.w.grad is not None


@pytest.mark.parametrize("name", sorted(_LOGICAL))
def test_a_logical_write_keeps_the_tensor_tracked_with_a_zero_derivative(
    name: str, device: str
) -> None:
    r = _rig(lucid, device, CONSTANT)
    _LOGICAL[name](r)

    assert _state(r.buf) == (True, True, False)
    (r.buf * 2).sum().backward()
    assert _grad(r.w) == [0.0, 0.0, 0.0]


@pytest.mark.parity
@pytest.mark.parametrize("name", sorted(_LOGICAL))
def test_a_logical_write_is_tracked_in_the_reference_too(
    ref: ModuleType, name: str, device: str
) -> None:
    ours = _rig(lucid, device, CONSTANT)
    theirs = _rig(ref, "cpu", CONSTANT)
    _LOGICAL[name](ours)
    _LOGICAL[name](theirs)
    assert _state(ours.buf) == _state(theirs.buf)


# ── what the cases above cannot say in a table ──────────────────────────────


def test_copy_of_a_constant_keeps_a_tracked_tensor_in_the_graph(device: str) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0], requires_grad=True, device=device)
    buf = w * 1
    buf.copy_(lucid.tensor([1.0, 1.0, 1.0], device=device))

    assert buf.requires_grad and buf.grad_fn is not None and not buf.is_leaf
    assert buf.tolist() == [1.0, 1.0, 1.0]
    (buf * 2).sum().backward()
    assert w.grad is not None and w.grad.tolist() == [0.0, 0.0, 0.0]


def test_copy_of_a_tensor_that_requires_grad_routes_its_gradient_to_the_source(device: str) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0], requires_grad=True, device=device)
    src = lucid.tensor([4.0, 5.0, 6.0], requires_grad=True, device=device)
    buf = w * 1
    buf.copy_(src)
    (buf * 2).sum().backward()

    assert src.grad is not None and src.grad.tolist() == [2.0, 2.0, 2.0]
    # The values it held are gone, so what flows back to them is zero, not nothing.
    assert w.grad is not None and w.grad.tolist() == [0.0, 0.0, 0.0]
    assert src.requires_grad and src.is_leaf  # the caller's tensor is left alone


def test_fill_with_a_tensor_that_requires_grad_routes_its_gradient_to_it(device: str) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0], requires_grad=True, device=device)
    b = lucid.zeros(3, device=device)
    b.fill_(w[0])

    assert b.requires_grad and b.grad_fn is not None
    assert b.tolist() == [1.0, 1.0, 1.0]
    (b * 2).sum().backward()
    assert w.grad is not None and w.grad.tolist() == [6.0, 0.0, 0.0]


def test_fill_with_a_tensor_value_casts_it_to_the_tensors_dtype(device: str) -> None:
    b = lucid.zeros(3, dtype=lucid.int32, device=device)
    b.fill_(lucid.tensor(2.5, device=device))
    assert b.tolist() == [2, 2, 2]
    assert b.dtype == lucid.int32


@pytest.mark.parametrize("shape", [(1,), (2,), (2, 2)])
def test_fill_refuses_a_value_tensor_that_is_not_0_d(shape: tuple[int, ...], device: str) -> None:
    b = lucid.zeros(3, device=device)
    with pytest.raises(RuntimeError, match="0-dimensional value tensor"):
        b.fill_(lucid.ones(*shape, device=device))
    assert b.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parity
@pytest.mark.parametrize("shape", [(1,), (2,), (2, 2)])
def test_fill_refuses_a_value_tensor_that_is_not_0_d_in_the_reference_too(
    ref: ModuleType, shape: tuple[int, ...]
) -> None:
    with pytest.raises(RuntimeError, match="0-dimension"):
        ref.zeros(3).fill_(ref.ones(*shape))


def test_a_write_under_no_grad_leaves_the_graph_alone(device: str) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0], requires_grad=True, device=device)
    buf = w * 1
    with lucid.no_grad():
        buf.copy_(lucid.tensor([9.0, 9.0, 9.0], device=device))
        buf.fill_(7.0)
    assert buf.requires_grad and not buf.is_leaf
    assert buf.tolist() == [7.0, 7.0, 7.0]


def test_a_write_into_a_tensor_outside_the_graph_stays_outside(device: str) -> None:
    b = lucid.zeros(3, device=device)
    b.copy_(lucid.ones(3, device=device))
    b.fill_(2.0)
    assert not b.requires_grad and b.grad_fn is None and b.is_leaf


def test_an_untracked_tensor_takes_the_graph_of_a_source_that_has_one(device: str) -> None:
    src = lucid.tensor([1.0, 2.0, 3.0], requires_grad=True, device=device)
    b = lucid.zeros(3, device=device)
    b.copy_(src * 2)
    (b * 3).sum().backward()
    assert src.grad is not None and src.grad.tolist() == [6.0, 6.0, 6.0]


def test_index_fill_with_a_tensor_that_requires_grad_routes_its_gradient_to_it(device: str) -> None:
    value = lucid.tensor(3.0, requires_grad=True, device=device)
    buf = lucid.zeros(3, device=device)
    buf.index_fill_(0, lucid.tensor([0, 2], device=device), value)
    (buf * 2).sum().backward()
    assert value.grad is not None and value.grad.item() == 4.0


def test_index_fill_out_of_place_routes_the_gradient_to_the_value_and_the_rest(device: str) -> None:
    x = lucid.zeros(3, requires_grad=True, device=device)
    value = lucid.tensor(5.0, requires_grad=True, device=device)
    out = x.index_fill(0, lucid.tensor([1], device=device), value)
    assert out.tolist() == [0.0, 5.0, 0.0]
    (out * 3).sum().backward()
    assert x.grad is not None and x.grad.tolist() == [3.0, 0.0, 3.0]
    assert value.grad is not None and value.grad.item() == 3.0


@pytest.mark.parametrize("shape", [(1,), (2,), (2, 2)])
def test_index_fill_refuses_a_value_tensor_that_is_not_0_d(
    shape: tuple[int, ...], device: str
) -> None:
    index = lucid.tensor([0], device=device)
    with pytest.raises(RuntimeError, match="0-dimensional value tensor"):
        lucid.zeros(3, device=device).index_fill(0, index, lucid.ones(*shape, device=device))
    b = lucid.zeros(3, device=device)
    with pytest.raises(RuntimeError, match="0-dimensional value tensor"):
        b.index_fill_(0, index, lucid.ones(*shape, device=device))
    assert b.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parity
def test_index_fill_with_a_tensor_value_matches_the_reference(ref: ModuleType) -> None:
    w = ref.tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = ref.index_fill(ref.zeros(3), 0, ref.tensor([0, 2]), w[0])
    (out * 2).sum().backward()
    assert w.grad.tolist() == [4.0, 0.0, 0.0]
    with pytest.raises(RuntimeError, match="0-dimensional value tensor"):
        ref.index_fill(ref.zeros(3), 0, ref.tensor([0]), ref.ones(1))


# ── the engine's own entry points never cut a tensor that is in the graph ────
#
# These run against the compiled engine (``overwrite_and_bump`` keeps a tracked
# tensor tracked, ``assign_from`` refuses a source with no graph before a value
# changes); Python's writers never reach either without a graph of their own.


def _tracked(
    device: str, with_view: bool
) -> tuple[lucid.Tensor, lucid.Tensor, lucid.Tensor | None]:
    w = lucid.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True, device=device)
    buf = w * 2
    return w, buf, buf[:2] if with_view else None


@pytest.mark.parametrize("with_view", [False, True], ids=["plain", "with-a-view"])
def test_the_engines_in_place_assignment_keeps_a_tracked_tensor_in_the_graph(
    with_view: bool, device: str
) -> None:
    from lucid._C import engine as _C_engine

    w, buf, view = _tracked(device, with_view)
    _C_engine.assign_inplace(buf._impl, lucid.ones(4, device=device)._impl, "test")

    assert buf.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert _state(buf) == (True, True, False)
    loss = (buf * 2).sum()
    if view is not None:
        assert _state(view) == (True, True, False)
        loss = loss + (view * 3).sum()
    loss.backward()
    assert w.grad is not None and w.grad.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_the_engines_assign_from_refuses_a_source_without_a_graph_for_a_tracked_tensor(
    device: str,
) -> None:
    w, buf, _ = _tracked(device, with_view=False)
    before = buf.tolist()
    with pytest.raises(RuntimeError, match="source that carries the derivative"):
        buf._impl.assign_from(lucid.ones(4, device=device)._impl, "test")

    assert buf.tolist() == before  # refused before a value changed
    assert _state(buf) == (True, True, False)
    buf.sum().backward()
    assert w.grad is not None and w.grad.tolist() == [2.0, 2.0, 2.0, 2.0]
