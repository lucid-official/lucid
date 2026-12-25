"""Complex operands of ops whose kernels are real only, composed (LCD-667).

``conv`` and ``conv_transpose`` (three real convolutions), ``bilinear``, ``fold`` and
``unfold`` (real lanes), ``rms_norm`` and ``logaddexp``.  Each is held to a closed form,
its gradient to a central difference, and both to the reference.
"""

import dataclasses
import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.devices import device_dtype_params

_PLACEMENTS = device_dtype_params((lucid.complex64, lucid.complex128))


def _draw(seed: int, *shape: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.7 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _tensor(a: np.ndarray, dtype: lucid.dtype, device: str) -> lucid.Tensor:
    return lucid.tensor(a.tolist(), dtype=dtype, device=device).reshape(a.shape)


def _array(t: lucid.Tensor) -> np.ndarray:
    return np.asarray(t.detach().to("cpu").numpy())


@dataclasses.dataclass(frozen=True)
class _Case:
    """``fn(lib, functional, *operands)`` over operands of these shapes."""

    name: str
    shapes: tuple[tuple[int, ...], ...]
    fn: Callable[..., Any]

    def operands(self) -> list[np.ndarray]:
        return [_draw(i + 1, *s) for i, s in enumerate(self.shapes)]


def _conv(n: int) -> _Case:
    return _Case(
        f"conv{n}d",
        ((2, 4, *(5,) * n), (6, 2, *(3,) * n), (6,)),
        lambda L, G, x, w, b: getattr(G, f"conv{n}d")(x, w, b, stride=2, padding=1, groups=2),
    )


def _conv_transpose(n: int) -> _Case:
    return _Case(
        f"conv_transpose{n}d",
        ((2, 4, *(4,) * n), (4, 3, *(3,) * n), (6,)),
        lambda L, G, x, w, b: getattr(G, f"conv_transpose{n}d")(
            x, w, b, stride=2, padding=1, output_padding=1, groups=2
        ),
    )


_CASES = [
    *[_conv(n) for n in (1, 2, 3)],
    *[_conv_transpose(n) for n in (1, 2, 3)],
    _Case(
        "conv2d_same",
        ((2, 3, 5, 5), (2, 3, 3, 3)),
        lambda L, G, x, w: G.conv2d(x, w, padding="same", dilation=2),
    ),
    _Case(
        "conv_transpose2d_no_bias",
        ((3, 4, 4), (3, 2, 3, 3)),
        lambda L, G, x, w: G.conv_transpose2d(x, w, stride=2),
    ),
    _Case("fold", ((2, 12, 4),), lambda L, G, x: G.fold(x, (4, 4), 2, stride=2)),
    _Case("unfold", ((2, 3, 4, 4),), lambda L, G, x: G.unfold(x, 2, padding=1)),
    _Case("rms_norm", ((3, 4), (4,)), lambda L, G, x, w: G.rms_norm(x, [4], w)),
    _Case("rms_norm_axes", ((2, 3, 4), (3, 4)), lambda L, G, x, w: G.rms_norm(x, [3, 4], w)),
    _Case("rms_norm_unweighted", ((3, 4),), lambda L, G, x: G.rms_norm(x, [4])),
    _Case("logaddexp", ((3, 1), (1, 4)), lambda L, G, a, b: L.logaddexp(a, b)),
]
# The reference has the value of a complex ``bilinear`` and no gradient, so it is
# not among the cases compared with the reference's gradients.
_BILINEAR = _Case(
    "bilinear", ((4, 3), (4, 2), (5, 3, 2), (5,)), lambda L, G, a, b, w, c: G.bilinear(a, b, w, c)
)


@pytest.mark.parametrize("case", [*_CASES, _BILINEAR], ids=lambda c: c.name)
def test_gradient_is_the_central_difference(case: _Case) -> None:
    """``dL = Re(sum(conj(grad) * dz))`` for ``L = sum(|y|**2)``, every operand."""
    values = case.operands()

    def loss(operands: list[lucid.Tensor]) -> lucid.Tensor:
        y = case.fn(lucid, F, *operands)
        return (y * y.conj()).real.sum()

    leaves = [_tensor(v, lucid.complex128, "cpu").requires_grad_(True) for v in values]
    loss(leaves).backward()
    step = 1e-6
    for i, value in enumerate(values):
        direction = _draw(100 + i, *value.shape)
        sides = []
        for sign in (1.0, -1.0):
            moved = list(values)
            moved[i] = value + sign * step * direction
            sides.append(loss([_tensor(v, lucid.complex128, "cpu") for v in moved]).item())
        grad = leaves[i].grad
        assert grad is not None
        expected = (sides[0] - sides[1]) / (2 * step)
        assert np.real(np.sum(np.conj(_array(grad)) * direction)) == pytest.approx(
            expected, rel=1e-5, abs=1e-6
        )


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_convolution_is_the_four_real_ones(device: str, dtype: lucid.dtype) -> None:
    x, w, b = _draw(1, 2, 3, 5, 5), _draw(2, 4, 3, 3, 3), _draw(3, 4)
    got = F.conv2d(*(_tensor(v, dtype, device) for v in (x, w, b)), padding=1)

    def real(a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return _array(
            F.conv2d(lucid.tensor(a.tolist()), lucid.tensor(k.tolist()), padding=1)
        ).astype(np.float64)

    expected = (
        real(x.real, w.real)
        - real(x.imag, w.imag)
        + 1j * (real(x.real, w.imag) + real(x.imag, w.real))
        + b.reshape(1, 4, 1, 1)
    )
    assert got.dtype == dtype
    np.testing.assert_allclose(_array(got), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_bilinear_conjugates_nothing(device: str, dtype: lucid.dtype) -> None:
    a, b, w, c = _BILINEAR.operands()
    got = F.bilinear(*(_tensor(v, dtype, device) for v in (a, b, w, c)))
    expected = np.einsum("ni,oij,nj->no", a, w, b) + c
    np.testing.assert_allclose(_array(got), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_rms_norm_takes_the_mean_of_the_squares(device: str, dtype: lucid.dtype) -> None:
    """``x * x``, not ``|x| ** 2``, and a real weight beside a complex input."""
    x, w = _draw(1, 3, 4), np.arange(1.0, 5.0)
    part = lucid.float32 if dtype == lucid.complex64 else lucid.float64
    got = F.rms_norm(
        _tensor(x, dtype, device), [4], lucid.tensor(w.tolist(), dtype=part, device=device)
    )
    eps = np.finfo(np.float32 if dtype == lucid.complex64 else np.float64).eps
    expected = w * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    np.testing.assert_allclose(_array(got), expected, rtol=1e-4)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_unfold_reads_the_windows(device: str, dtype: lucid.dtype) -> None:
    x = _draw(1, 1, 2, 3, 3)
    got = F.unfold(_tensor(x, dtype, device), 2)
    windows = [x[0, :, i : i + 2, j : j + 2] for i in range(2) for j in range(2)]
    expected = np.stack([w.reshape(-1) for w in windows], axis=1)[None]
    np.testing.assert_allclose(_array(got), expected, rtol=1e-6)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_logaddexp_orders_by_the_real_part(device: str, dtype: lucid.dtype) -> None:
    """The branch of the imaginary part, and the operands an exponential overflows on."""
    inf = float("inf")
    a = np.array([1 + 5j, 1 + 1j, 1000 + 1j, inf, -inf, -inf])
    b = np.array([1 + 1j, 1 + 5j, 999 + 2j, inf, -inf, 1 + 1j])
    got = _array(lucid.logaddexp(_tensor(a, dtype, device), _tensor(b, dtype, device)))
    tie = np.log(1 + np.exp(4j))
    np.testing.assert_allclose(got[:2], [1 + 5j + np.conj(tie), 1 + 1j + tie], rtol=1e-5)
    assert got[2].real == pytest.approx(1000 + np.log(abs(1 + np.exp(-1 + 1j))), rel=1e-6)
    assert got[3] == inf and got[4] == -inf
    np.testing.assert_allclose(got[5], 1 + 1j, rtol=1e-6)


def test_mixed_operands_stay_refused() -> None:
    """The reference takes one dtype; a real weight or bias beside a complex input is not one."""
    x = _tensor(_draw(1, 1, 2, 4, 4), lucid.complex64, "cpu")
    w = _tensor(_draw(2, 2, 2, 3, 3), lucid.complex64, "cpu")
    with pytest.raises(TypeError):
        F.conv2d(x, w.real)
    with pytest.raises(TypeError):
        F.conv2d(x.real, w)
    with pytest.raises(TypeError):
        F.conv2d(x, w, lucid.zeros(2))
    with pytest.raises(TypeError):
        F.rms_norm(x, [4], lucid.ones(4, dtype=lucid.int64))
    with pytest.raises(ValueError):
        F.rms_norm(x, [4], lucid.ones(3))


def test_a_wrong_bias_is_still_the_engines_to_refuse() -> None:
    x = _tensor(_draw(1, 1, 2, 4, 4), lucid.complex64, "cpu")
    w = _tensor(_draw(2, 3, 2, 3, 3), lucid.complex64, "cpu")
    with pytest.raises((ValueError, RuntimeError)):
        F.conv2d(x, w, _tensor(_draw(3, 1), lucid.complex64, "cpu"))


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_a_compiled_call_answers_as_eager_does(device: str, dtype: lucid.dtype) -> None:
    w = _tensor(_draw(2, 2, 2, 3, 3), dtype, device)

    def run(x: lucid.Tensor) -> lucid.Tensor:
        return lucid.logaddexp(F.conv2d(x, w), F.rms_norm(F.conv2d(x, w), [3]))

    x = _tensor(_draw(1, 1, 2, 5, 5), dtype, device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the fallback to eager says so
        compiled = lucid.compile(run)
        compiled(x)
        got = compiled(x)
    np.testing.assert_allclose(_array(got), _array(run(x)), rtol=1e-5)


def _against_the_reference(
    ref: ModuleType, case: _Case, dtype: lucid.dtype, device: str, grad: bool
) -> None:
    values = case.operands()
    name = str(dtype).split(".")[-1]
    theirs = [ref.tensor(v, dtype=getattr(ref, name), requires_grad=grad) for v in values]
    ours = [_tensor(v, dtype, device).requires_grad_(grad) for v in values]
    expected = case.fn(ref, ref.nn.functional, *theirs)
    got = case.fn(lucid, F, *ours)
    tol = 2e-4 if name == "complex64" else 1e-10
    np.testing.assert_allclose(
        _array(got), expected.detach().resolve_conj().numpy(), rtol=tol, atol=tol
    )
    if not grad:
        return
    (expected * expected.conj()).real.sum().backward()
    (got * got.conj()).real.sum().backward()
    for mine, his in zip(ours, theirs, strict=True):
        assert mine.grad is not None
        np.testing.assert_allclose(
            _array(mine.grad), his.grad.resolve_conj().numpy(), rtol=10 * tol, atol=10 * tol
        )


@pytest.mark.parity
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_matches_the_reference(
    ref: ModuleType, case: _Case, device: str, dtype: lucid.dtype
) -> None:
    _against_the_reference(ref, case, dtype, device, grad=True)


@pytest.mark.parity
@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_bilinear_matches_the_reference_value(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    _against_the_reference(ref, _BILINEAR, dtype, device, grad=False)
