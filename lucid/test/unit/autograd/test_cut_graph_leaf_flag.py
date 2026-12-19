"""A tensor with no ``grad_fn`` is a leaf, and can be armed afresh (LCD-1124).

``is_leaf`` is stored next to ``grad_fn`` and the two drifted: a write that
took a tensor off the graph (``copy_`` of a constant over a tracked tensor,
the family members an in-place write re-derives, ``overwrite_and_bump``)
cleared ``grad_fn`` and ``requires_grad`` and left ``is_leaf`` at ``False``.
The tensor then reported "not a leaf, no grad_fn", and ``requires_grad_(True)``
was ignored for it — a later ``backward`` raised "does not require grad".
Without a ``grad_fn`` a tensor is a leaf, whichever write cut it.

Every case below walks one sequence: a tensor takes a graph from ``w``, a
constant is written over it, ``requires_grad_(True)`` is asked of it and a
backward runs.  The state and the gradient are held after each step.

An overwrite no longer cuts a tensor that is in the graph (LCD-1130): ``copy_``
of a constant, like ``fill_`` and ``zero_``, leaves it tracked with a zero
derivative, as the reference does (``CopyBackwards``), so ``detach_`` is the one
write in the list that takes a tensor off its graph and leaves a leaf.  The
guard over every in-place writer is ``test_inplace_write_stays_in_graph``; this
file holds the leaf flag of what a cut leaves behind, and every write below is
also walked in the reference.
"""

from collections.abc import Callable
from types import ModuleType

import pytest

import lucid

type Write = Callable[[lucid.Tensor, lucid.Tensor], object]

_TRACK: dict[str, Write] = {
    "copy_": lambda buf, w: buf.copy_(w),
    "add_": lambda buf, w: buf.add_(w),
    "mul_": lambda buf, w: buf.mul_(w),
}

# name -> (the write, whether it cuts the tensor off the graph).
_OVERWRITE: dict[str, tuple[Write, bool]] = {
    "copy_": (lambda buf, c: buf.copy_(c), False),
    "detach_": (lambda buf, c: buf.detach_(), True),
    "fill_": (lambda buf, c: buf.fill_(5.0), False),
    "zero_": (lambda buf, c: buf.zero_(), False),
}

_TWO_PER_ELEMENT = [2.0, 2.0, 2.0]
_ZERO = [0.0, 0.0, 0.0]
_FRESH_LEAF = (True, False, False)
_ARMED_LEAF = (True, True, False)
_TRACKED = (False, True, True)


def _state(t: lucid.Tensor) -> tuple[bool, bool, bool]:
    """``(is_leaf, requires_grad, has a grad_fn)``, after the one rule they obey."""
    assert t.is_leaf is (t.grad_fn is None)
    return t.is_leaf, t.requires_grad, t.grad_fn is not None


def _dgrad(lib: ModuleType, buf: lucid.Tensor, w: lucid.Tensor) -> list[float]:
    """d sum(2 * buf) / d w, leaving ``.grad`` and the graph alone."""
    (g,) = lib.autograd.grad((buf * 2).sum(), w, retain_graph=True)
    return list(g.tolist())


def _grads(buf: lucid.Tensor, w: lucid.Tensor) -> tuple[object, object]:
    # A non-leaf's ``.grad`` is never filled; reading it only warns.
    own = buf.grad.tolist() if buf.is_leaf and buf.grad is not None else None
    return own, None if w.grad is None else w.grad.tolist()


def _walk(lib: ModuleType, device: str, track: str, overwrite: str) -> list[object]:
    w = lib.tensor([1.0, 2.0, 3.0], requires_grad=True, device=device)
    c = lib.tensor([5.0, 5.0, 5.0], device=device)
    buf = lib.ones(3, device=device)
    seen: list[object] = [_state(buf)]

    _TRACK[track](buf, w)
    seen += [_state(buf), _dgrad(lib, buf, w)]

    _OVERWRITE[overwrite][0](buf, c)
    seen.append(_state(buf))
    if buf.requires_grad:
        seen.append(_dgrad(lib, buf, w))

    buf.requires_grad_(True)
    seen.append(_state(buf))
    (buf * 2).sum().backward()
    seen.append(_grads(buf, w))
    return seen


def _expected(overwrite: str) -> list[object]:
    start = [_FRESH_LEAF, _TRACKED, _TWO_PER_ELEMENT]
    if _OVERWRITE[overwrite][1]:
        # Cut: a constant, then a fresh leaf that owns the whole gradient.
        return [*start, _FRESH_LEAF, _ARMED_LEAF, (_TWO_PER_ELEMENT, None)]
    # Overwritten but still tracked, with a zero derivative; arming it is moot.
    return [*start, _TRACKED, _ZERO, _TRACKED, (None, _ZERO)]


@pytest.mark.parametrize("overwrite", sorted(_OVERWRITE))
@pytest.mark.parametrize("track", sorted(_TRACK))
def test_overwrite_then_arm_again(track: str, overwrite: str, device: str) -> None:
    assert _walk(lucid, device, track, overwrite) == _expected(overwrite)


@pytest.mark.parity
@pytest.mark.parametrize("overwrite", sorted(_OVERWRITE))
@pytest.mark.parametrize("track", sorted(_TRACK))
def test_the_same_walk_in_the_reference(
    ref: ModuleType, track: str, overwrite: str, device: str
) -> None:
    # The reference runs on its CPU against each Lucid device.
    assert _walk(lucid, device, track, overwrite) == _walk(ref, "cpu", track, overwrite)


# A write over a tensor with live views re-derives every member's graph; a
# member the write covered stays tracked, as the reference keeps it, with a
# zero derivative toward the values the write replaced.
# name -> (the member written, its shape).
_FAMILY_WRITES: dict[str, tuple[str, tuple[int, ...]]] = {
    "the base": ("base", (4,)),
    "a reshape of the base": ("grid", (2, 2)),
    "a slice of the base": ("head", (2,)),
}
_FAMILY_MEMBERS = ("base", "head", "grid")


def _walk_family(lib: ModuleType, device: str, write: str, member: str) -> list[object]:
    w = lib.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True, device=device)
    base = w * 2
    family = {"base": base, "head": base[:2], "grid": base.reshape(2, 2)}
    target, shape = _FAMILY_WRITES[write]
    family[target].copy_(lib.ones(*shape, device=device))

    t = family[member]
    seen: list[object] = [_state(t)]
    t.requires_grad_(True)
    seen.append(_state(t))
    (t * 2).sum().backward()
    seen.append(_grads(t, w))
    return seen


@pytest.mark.parametrize("member", _FAMILY_MEMBERS)
@pytest.mark.parametrize("write", sorted(_FAMILY_WRITES))
def test_a_written_family_member_stays_tracked(write: str, member: str, device: str) -> None:
    seen = _walk_family(lucid, device, write, member)
    assert seen[:2] == [_TRACKED, _TRACKED]
    # The written part sends nothing back; the rest of the base still does.
    through = [0.0, 0.0, 4.0, 4.0]
    expected = {"base": through, "head": [0.0, 0.0, 0.0, 0.0], "grid": through}
    flat = [0.0, 0.0, 0.0, 0.0]
    assert seen[2] == (None, expected[member] if write == "a slice of the base" else flat)


@pytest.mark.parity
@pytest.mark.parametrize("member", _FAMILY_MEMBERS)
@pytest.mark.parametrize("write", sorted(_FAMILY_WRITES))
def test_the_same_family_walk_in_the_reference(
    ref: ModuleType, write: str, member: str, device: str
) -> None:
    assert _walk_family(lucid, device, write, member) == _walk_family(ref, "cpu", write, member)


def test_a_slice_write_leaves_the_base_tracked(device: str) -> None:
    w = lucid.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True, device=device)
    base = w * 2
    base[:2].copy_(lucid.ones(2, device=device))
    assert _state(base) == _TRACKED
    base.sum().backward()
    assert w.grad is not None
    assert w.grad.tolist() == [0.0, 0.0, 2.0, 2.0]
