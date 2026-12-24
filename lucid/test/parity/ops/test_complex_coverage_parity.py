"""Parity: which ops answer a complex operand, and how the others refuse it (LCD-1150).

The reference has a complex kernel for ``sigmoid``, ``tanh`` and ``linear`` and none for the
other activations, the step functions or ``sign``.  Lucid agrees on both devices: the answers
match it, and each refusal is its ``NotImplementedError``, raised by the eager call, the
in-place twin and a traced one alike.
"""

from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest

import lucid
from lucid._tensor.tensor import Tensor

pytestmark = pytest.mark.parity

_X = np.array([[1.5 - 2j, -0.5 + 0.25j, 1j], [-3.0 - 0.5j, -20 + 1j, 20 + 1j]])
_W = np.array([[0.5 + 1j, -1j, 0.25], [2.0, 0.25 - 0.5j, -1 + 1j]])

_Call = Callable[[ModuleType, object], object]


def _first_two(fw: ModuleType, x: Tensor) -> Tensor:
    return x[0, :2]


#: name -> the same call in either framework.  Each is one the reference refuses.
_REFUSED: dict[str, _Call] = {
    **{
        name: (lambda name: lambda fw, x: getattr(fw.nn.functional, name)(x))(name)
        for name in (
            "relu",
            "relu6",
            "leaky_relu",
            "elu",
            "celu",
            "selu",
            "mish",
            "hardswish",
            "hardsigmoid",
            "gelu",
            "softplus",
            "rrelu",
        )
    },
    "gelu_tanh": lambda fw, x: fw.nn.functional.gelu(x, approximate="tanh"),
    "softplus_beta": lambda fw, x: fw.nn.functional.softplus(x, 2.0),
    "softmax": lambda fw, x: fw.nn.functional.softmax(x, dim=-1),
    "log_softmax": lambda fw, x: fw.nn.functional.log_softmax(x, dim=-1),
    "softmin": lambda fw, x: fw.nn.functional.softmin(x, dim=-1),
    "prelu": lambda fw, x: fw.nn.functional.prelu(x, x[0, :1]),
    "round": lambda fw, x: fw.round(x),
    "floor": lambda fw, x: fw.floor(x),
    "ceil": lambda fw, x: fw.ceil(x),
    "trunc": lambda fw, x: fw.trunc(x),
    "frac": lambda fw, x: fw.frac(x),
    "sign": lambda fw, x: fw.sign(x),
    "relu_": lambda fw, x: fw.nn.functional.relu_(x),
    "round_": lambda fw, x: x.round_(),
    "floor_": lambda fw, x: x.floor_(),
    "sign_": lambda fw, x: x.sign_(),
}

_COMPLEX = [
    pytest.param("cpu", "complex64", id="cpu-c64"),
    pytest.param("cpu", "complex128", id="cpu-c128"),
    pytest.param("metal", "complex64", id="metal-c64", marks=pytest.mark.gpu),
]


def _lucid(values: np.ndarray, device: str, dtype: str) -> Tensor:
    return lucid.tensor(values, dtype=getattr(lucid, dtype), device=device)


def _ref(ref: ModuleType, values: np.ndarray, dtype: str) -> object:
    return ref.tensor(values, dtype=getattr(ref, dtype))


@pytest.mark.parametrize("name", _REFUSED)
@pytest.mark.parametrize(("device", "dtype"), _COMPLEX)
def test_a_complex_operand_is_refused(ref: ModuleType, name: str, device: str, dtype: str) -> None:
    call = _REFUSED[name]
    with pytest.raises(NotImplementedError):
        call(ref, _ref(ref, _X, dtype))
    x = _lucid(_X, device, dtype)
    with pytest.raises(NotImplementedError, match=f"does not accept {dtype}"):
        call(lucid, x)
    np.testing.assert_array_equal(x.numpy(), _X.astype(dtype))


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["relu", "softmax", "round"])
def test_a_traced_complex_operand_is_refused(name: str) -> None:
    compiled = lucid.compile(lambda x: _REFUSED[name](lucid, x))
    with pytest.raises(NotImplementedError, match="does not accept complex64"):
        compiled(_lucid(_X, "metal", "complex64"))


def _sigmoid(fw: ModuleType, x: object) -> object:
    return fw.sigmoid(x)


def _tanh(fw: ModuleType, x: object) -> object:
    return fw.tanh(x)


def _linear(fw: ModuleType, x: object, w: object, b: object | None) -> object:
    return fw.nn.functional.linear(x, w, b)


def _value_and_grads(
    fw: ModuleType, fn: Callable[..., object], leaves: list[object]
) -> list[np.ndarray]:
    for leaf in leaves:
        leaf.requires_grad_(True)
    y = fn(fw, *leaves)
    fw.real(y * fw.conj(y)).sum().backward()
    return [np.asarray(t.detach().numpy()) for t in (y, *(leaf.grad for leaf in leaves))]


def _assert_matches(
    ref: ModuleType, fn: Callable[..., object], arrays: list[np.ndarray], device: str, dtype: str
) -> None:
    got = _value_and_grads(lucid, fn, [_lucid(a, device, dtype) for a in arrays])
    want = _value_and_grads(ref, fn, [_ref(ref, a, dtype) for a in arrays])
    for g, w in zip(got, want, strict=True):
        assert g.dtype == w.dtype
        np.testing.assert_allclose(g, w, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("fn", [_sigmoid, _tanh], ids=["sigmoid", "tanh"])
@pytest.mark.parametrize(("device", "dtype"), _COMPLEX)
def test_a_complex_activation_matches(
    ref: ModuleType, fn: Callable[..., object], device: str, dtype: str
) -> None:
    _assert_matches(ref, fn, [_X], device, dtype)


@pytest.mark.parametrize(("device", "dtype"), _COMPLEX)
def test_complex_sigmoid_stays_finite_far_from_zero(device: str, dtype: str) -> None:
    """The reference is ``nan`` at a large negative real part, so the float64 formula judges."""
    z = np.array([1000 + 1j, -1000 + 1j, 100 - 2j, -100 - 2j, -90 + 0.3j, 90 + 2j, -800 + 3j])
    left = z.real < 0
    w = np.exp(np.where(left, z, -z))
    want = np.where(left, w, 1) / (1 + w)
    x = _lucid(z, device, dtype).requires_grad_(True)
    y = lucid.sigmoid(x)
    lucid.real(y * lucid.conj(y)).sum().backward()
    np.testing.assert_allclose(y.detach().numpy(), want, rtol=2e-6, atol=1e-7)
    # The true gradient is below 1e-38 at every point; a NaN fails the comparison.
    assert np.abs(x.grad.numpy()).max() < 1e-30


@pytest.mark.parametrize(("device", "dtype"), _COMPLEX)
def test_complex_silu_is_x_times_sigmoid(ref: ModuleType, device: str, dtype: str) -> None:
    """The reference has the value and no complex gradient, so the derivative judges that."""
    x = _lucid(_X, device, dtype).requires_grad_(True)
    y = lucid.nn.functional.silu(x)
    lucid.real(y * lucid.conj(y)).sum().backward()
    want = ref.nn.functional.silu(_ref(ref, _X, dtype)).numpy()
    np.testing.assert_allclose(y.detach().numpy(), want, rtol=2e-5, atol=2e-6)
    s = 1 / (1 + np.exp(-_X))
    slope = s * (1 + _X * (1 - s))
    np.testing.assert_allclose(x.grad.numpy(), 2 * _X * s * np.conj(slope), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize(("device", "dtype"), _COMPLEX)
def test_complex_linear_matches(ref: ModuleType, bias: bool, device: str, dtype: str) -> None:
    def fn(fw: ModuleType, x: object, w: object, *b: object) -> object:
        return _linear(fw, x, w, b[0] if b else None)

    batched = np.stack([_X, 0.5j * _X])
    arrays = [batched, _W] + ([_W[:, 0]] if bias else [])
    _assert_matches(ref, fn, arrays, device, dtype)
    product = batched @ _W.T + (_W[:, 0] if bias else 0)
    got = fn(lucid, *(_lucid(a, device, dtype) for a in arrays))
    np.testing.assert_allclose(got.numpy(), product, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize(("device", "dtype"), _COMPLEX)
def test_complex_linear_of_no_rows(ref: ModuleType, device: str, dtype: str) -> None:
    arrays = [np.zeros((0, 3), complex), _W, _W[:, 0]]
    _assert_matches(ref, _linear, arrays, device, dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["sigmoid", "linear"])
def test_a_traced_complex_answer_equals_the_eager_one(name: str) -> None:
    w = _lucid(_W, "metal", "complex64")

    def fn(x: Tensor) -> Tensor:
        return lucid.sigmoid(x) if name == "sigmoid" else lucid.nn.functional.linear(x, w)

    x = _lucid(_X, "metal", "complex64")
    big = _lucid(np.array([[200 + 1j, -200 - 1j, 1j]] * 2), "metal", "complex64")
    compiled = lucid.compile(fn)
    for operand in (x, big):
        np.testing.assert_allclose(
            compiled(operand).numpy(), fn(operand).numpy(), rtol=2e-5, atol=2e-6
        )
