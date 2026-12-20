"""The complex gradient convention, checked by finite differences for ops the sweep cannot reach (LCD-1138).

``test_complex_gradient_convention.py`` sweeps every op that takes one or two tensors and nothing
else against the reference.  An op with a required ``dim`` or index (``prod(x, dim)``,
``cumprod``, ``scatter_reduce``, ``gather``) is outside it, and so is any op the reference refuses
to differentiate for a complex input.  ``scatter_reduce(prod)`` was both, and returned
``g * others`` where the convention is ``g * conj(others)``, unnoticed.

This is the sweep that needs no reference.  For a real loss ``L`` of a complex leaf
``z = x + iy`` the gradient is ``z.grad = dL/dx + i dL/dy`` (``autograd/ComplexGrad.h``), which a
central difference on the two parts measures directly, in ``complex128`` on the CPU.  Each op is
then run on Metal in ``complex64`` and its gradients compared with the CPU's.  An op is listed
here when its forward takes a complex input on both streams; an op that refuses it (``var``,
``trace``, ``sqrt`` on the CPU stream, the complex ``linalg`` family) is not a gradient defect and
is not listed.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import metal_available

_METAL = pytest.mark.skipif(not metal_available(), reason="needs Metal")

_EPS = 1e-6


def _complex(seed: int, *shape: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _ix(like: lucid.Tensor, values: list[object], dtype: lucid.dtype = lucid.int64) -> lucid.Tensor:
    return lucid.tensor(values, dtype=dtype, device=like.device)


def _mask(like: lucid.Tensor) -> lucid.Tensor:
    return lucid.tensor([[True, False, True], [False, True, True]], device=like.device)


_A = _complex(1, 2, 3)
_B = _complex(2, 2, 3)
_SQUARE = _complex(3, 3, 3)
#: Zero factors at positions the scatter reaches: a zero base under one update, and the only zero
#: among a base and two updates (the product's gradient divides it out of the others).
_WITH_ZERO = np.array([[0j, 1 - 1j, 0.5 - 1j], [2 + 0j, 1j, 1 + 1j]])
_ZERO_SRC = _B.copy()
_ZERO_SRC[1, 2] = 0j


@dataclass(frozen=True)
class _Case:
    fn: Callable[..., lucid.Tensor]
    leaves: tuple[np.ndarray, ...]


def _scatter_reduce(reduce: str, include_self: bool, dim: int = 0) -> Callable[..., lucid.Tensor]:
    def fn(base: lucid.Tensor, src: lucid.Tensor) -> lucid.Tensor:
        index = _ix(base, [[0, 1, 0], [1, 1, 0]] if dim == 0 else [[0, 2, 0], [2, 2, 1]])
        return lucid.scatter_reduce(base, dim, index, src, reduce, include_self=include_self)

    return fn


_CASES: dict[str, _Case] = {
    "prod": _Case(lambda a: lucid.prod(a), (_A,)),
    "prod-dim": _Case(lambda a: lucid.prod(a, dim=1), (_A,)),
    "prod-keepdim": _Case(lambda a: lucid.prod(a, dim=0, keepdim=True), (_A,)),
    "cumprod": _Case(lambda a: lucid.cumprod(a, dim=1), (_A,)),
    "cumprod-dim0": _Case(lambda a: lucid.cumprod(a, dim=0), (_A,)),
    "cumsum": _Case(lambda a: lucid.cumsum(a, dim=1), (_A,)),
    "sum-dim": _Case(lambda a: lucid.sum(a, dim=0), (_A,)),
    "mean-dim": _Case(lambda a: lucid.mean(a, dim=1), (_A,)),
    **{
        f"scatter_reduce-{reduce}-self-{include_self}": _Case(
            _scatter_reduce(reduce, include_self), (_A, _B)
        )
        for reduce in ("prod", "sum", "mean")
        for include_self in (True, False)
    },
    "scatter_reduce-prod-dim1": _Case(_scatter_reduce("prod", True, dim=1), (_A, _B)),
    "scatter_reduce-prod-zero-factor": _Case(
        _scatter_reduce("prod", True), (_WITH_ZERO, _ZERO_SRC)
    ),
    "scatter_reduce-prod-one-d": _Case(
        lambda b, s: lucid.scatter_reduce(b, 0, _ix(b, [0, 0, 1, 0]), s, "prod"),
        (_complex(4, 3), _complex(5, 4)),
    ),
    "scatter_add": _Case(
        lambda b, s: lucid.scatter_add(b, 0, _ix(b, [[0, 1, 0], [1, 1, 0]]), s), (_A, _B)
    ),
    "scatter": _Case(lambda b, s: lucid.scatter(b, 0, _ix(b, [[0, 1, 1], [1, 0, 0]]), s), (_A, _B)),
    "gather": _Case(lambda a: lucid.gather(a, 0, _ix(a, [[0, 1, 0], [1, 1, 0]])), (_A,)),
    "gather-dim1": _Case(lambda a: lucid.gather(a, 1, _ix(a, [[2, 2], [0, 1]])), (_A,)),
    "take_along_dim": _Case(
        lambda a: lucid.take_along_dim(a, _ix(a, [[0, 2], [1, 1]]), dim=1), (_A,)
    ),
    "index_add": _Case(lambda b, s: lucid.index_add(b, 0, _ix(b, [0, 1]), s), (_A, _B)),
    "index_copy": _Case(lambda b, s: lucid.index_copy(b, 0, _ix(b, [1, 0]), s), (_A, _B)),
    "index_select": _Case(lambda a: lucid.index_select(a, 1, _ix(a, [2, 0, 0])), (_A,)),
    "index_put-accumulate": _Case(
        lambda a, v: a.index_put((_ix(a, [0, 1, 0]),), v, accumulate=True), (_A, _complex(6, 3, 3))
    ),
    "masked_scatter": _Case(
        lambda a, s: lucid.masked_scatter(a, _mask(a), s), (_A, _complex(7, 6))
    ),
    "masked_fill": _Case(lambda a: lucid.masked_fill(a, _mask(a), 0.0), (_A,)),
    "where": _Case(lambda a, b: lucid.where(_mask(a), a, b), (_A, _B)),
    "cat": _Case(lambda a, b: lucid.cat([a, b], dim=0), (_A, _B)),
    "stack": _Case(lambda a, b: lucid.stack([a, b], dim=0), (_A, _B)),
    "roll": _Case(lambda a: lucid.roll(a, 1, 1), (_A,)),
    "flip": _Case(lambda a: lucid.flip(a, [1]), (_A,)),
    "diff": _Case(lambda a: lucid.diff(a, dim=1), (_A,)),
    "tril": _Case(lambda a: lucid.tril(a), (_SQUARE,)),
    "diagonal": _Case(lambda a: lucid.diagonal(a), (_SQUARE,)),
    "diag": _Case(lambda a: lucid.diag(a), (_complex(8, 3),)),
    "unfold": _Case(lambda a: a.unfold(1, 2, 1), (_A,)),
    "tensordot": _Case(
        lambda a, b: lucid.tensordot(a, b, dims=1), (_complex(9, 2, 3), _complex(10, 3, 2))
    ),
    "kron": _Case(lambda a, b: lucid.kron(a, b), (_complex(11, 2, 2), _complex(12, 2, 2))),
    "bmm": _Case(lambda a, b: lucid.bmm(a, b), (_complex(13, 2, 2, 3), _complex(14, 2, 3, 2))),
    "mv": _Case(lambda a, v: lucid.mv(a, v), (_A, _complex(15, 3))),
    "addmm": _Case(
        lambda c, a, b: lucid.addmm(c, a, b), (_complex(16, 2, 2), _A, _complex(17, 3, 2))
    ),
    "vdot": _Case(lambda a, b: lucid.vdot(a, b), (_complex(18, 4), _complex(19, 4))),
    "addcmul": _Case(
        lambda a, b, c: lucid.addcmul(a, b, c, value=0.5), (_A, _B, _complex(20, 2, 3))
    ),
    "cross": _Case(lambda a, b: lucid.linalg.cross(a, b), (_complex(21, 3), _complex(22, 3))),
    "pow-int": _Case(lambda a: a**2, (_A,)),
    "pow-complex": _Case(lambda a, b: a**b, (_A, _B)),
    "fft": _Case(lambda a: lucid.fft.fft(a), (_complex(23, 6),)),
    "fft-padded": _Case(lambda a: lucid.fft.fft(a, n=8), (_complex(24, 6),)),
    "ifft": _Case(lambda a: lucid.fft.ifft(a), (_complex(25, 6),)),
    "fft2": _Case(lambda a: lucid.fft.fft2(a), (_complex(26, 3, 4),)),
    "fftn": _Case(lambda a: lucid.fft.fftn(a), (_complex(27, 3, 4),)),
}


def _weights(shape: tuple[int, ...], seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape), rng.standard_normal(shape)


def _loss(out: lucid.Tensor, w: tuple[np.ndarray, np.ndarray]) -> lucid.Tensor:
    """A real loss: the two lanes of ``out``, each weighted differently."""
    re, im = lucid.real(out), lucid.imag(out)
    wr = lucid.tensor(w[0], dtype=re.dtype, device=out.device)
    wi = lucid.tensor(w[1], dtype=im.dtype, device=out.device)
    return (re * wr).sum() + (im * wi).sum()


def _grads(
    case: _Case, device: str, dtype: lucid.dtype, w: tuple[np.ndarray, np.ndarray]
) -> list[np.ndarray]:
    leaves = [lucid.tensor(a, dtype=dtype, device=device).requires_grad_(True) for a in case.leaves]
    loss = _loss(case.fn(*leaves), w)
    got = lucid.autograd.grad(loss, leaves, allow_unused=True)
    return [
        np.zeros(a.shape, np.complex128) if g is None else np.asarray(g.numpy(), np.complex128)
        for a, g in zip(case.leaves, got, strict=True)
    ]


def _finite_difference(case: _Case, w: tuple[np.ndarray, np.ndarray]) -> list[np.ndarray]:
    """``dL/dx + i dL/dy`` for every element of every leaf, by central differences."""

    def loss_at(values: list[np.ndarray]) -> float:
        leaves = [lucid.tensor(v, dtype=lucid.complex128) for v in values]
        return float(_loss(case.fn(*leaves), w).item())

    out = []
    for k, leaf in enumerate(case.leaves):
        grad = np.zeros(leaf.shape, np.complex128)
        for pos in np.ndindex(*leaf.shape):
            for unit in (1.0, 1j):
                plus, minus = [v.copy() for v in case.leaves], [v.copy() for v in case.leaves]
                plus[k][pos] += _EPS * unit
                minus[k][pos] -= _EPS * unit
                grad[pos] += (loss_at(plus) - loss_at(minus)) / (2 * _EPS) * unit
        out.append(grad)
    return out


def _shape_of(case: _Case) -> tuple[int, ...]:
    probe = case.fn(*(lucid.tensor(a, dtype=lucid.complex128) for a in case.leaves))
    return tuple(probe.shape)


@pytest.mark.parametrize("name", list(_CASES))
def test_cpu_gradient_is_dl_dx_plus_i_dl_dy(name: str) -> None:
    case = _CASES[name]
    w = _weights(_shape_of(case), seed=len(name))
    got = _grads(case, "cpu", lucid.complex128, w)
    want = _finite_difference(case, w)
    for g, f in zip(got, want, strict=True):
        np.testing.assert_allclose(g, f, rtol=1e-4, atol=1e-6)


@_METAL
@pytest.mark.parametrize("name", list(_CASES))
def test_metal_gradient_matches_the_cpu_gradient(name: str) -> None:
    case = _CASES[name]
    w = _weights(_shape_of(case), seed=len(name))
    got = _grads(case, "metal", lucid.complex64, w)
    want = _grads(case, "cpu", lucid.complex128, w)
    for g, c in zip(got, want, strict=True):
        np.testing.assert_allclose(g, c, rtol=2e-3, atol=2e-3)
