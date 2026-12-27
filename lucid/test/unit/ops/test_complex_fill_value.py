"""A complex Python scalar handed to an op that stores or compares it (LCD-1080).

The reference has three rules for it, all owned by ``lucid/_operands/_scalar_cast.py``:

* **by value** -- ``0j`` is zero, ``1j`` has no value in a real type
  (``value cannot be converted to type <T> without overflow``);
* **by type** -- ``index_fill`` and the ``pad`` family refuse even ``0j``;
* **by the op** -- ``clamp`` reads a bound on a floating tensor only, and ``clamp_min`` /
  ``clamp_max`` on none.

The first half of this module states the contract; the second compares every cell with the
reference.
"""

from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest

import lucid

_DTYPES = ("float32", "float16", "int32", "bool", "complex64")
_DEVICES = ("cpu", "metal")
_VALUES = {"0j": 0j, "1j": 1j}

#: ``<T>`` in the refusal: the type the reference reads the scalar as.
_STORED = {"float32": "float", "float16": "c10::Half", "int32": "int"}
_FLOAT_HALF = {**_STORED, "float16": "float"}
_ASSIGNED = {**_STORED, "float16": "double"}
_DOUBLE = dict.fromkeys(_STORED, "double")


class Side:
    """One framework, one dtype, one device."""

    def __init__(self, fw: ModuleType, dtype: str, device: str) -> None:
        self.fw = fw
        self.F = fw.nn.functional
        self.dtype = getattr(fw, dtype)
        self.device = device

    def x(self) -> Any:
        return self.fw.tensor([1, 0], dtype=self.dtype).to(self.device)

    def mask(self) -> Any:
        return self.fw.tensor([True, False]).to(self.device)

    def index(self) -> Any:
        return self.fw.tensor([0]).to(self.device)

    def assigned(self, key: object, value: object) -> Any:
        out = self.x()
        out[key] = value
        return out


type Call = Callable[[Side, Any], Any]

_STORE: dict[str, Call] = {
    "full": lambda s, v: s.fw.full((2,), v, dtype=s.dtype, device=s.device),
    "full_like": lambda s, v: s.fw.full_like(s.x(), v),
    "new_full": lambda s, v: s.x().new_full((2,), v),
    "masked_fill": lambda s, v: s.x().masked_fill(s.mask(), v),
    "masked_fill_": lambda s, v: s.x().masked_fill_(s.mask(), v),
    "fill_": lambda s, v: s.x().fill_(v),
    "constant_": lambda s, v: s.fw.nn.init.constant_(s.x(), v),
    "scatter": lambda s, v: s.x().scatter(0, s.index(), v),
    "scatter_": lambda s, v: s.x().scatter_(0, s.index(), v),
    "scatter_add": lambda s, v: s.x().scatter(0, s.index(), v, reduce="add"),
    "pad_packed": lambda s, v: s.fw.nn.utils.rnn.pad_packed_sequence(
        s.fw.nn.utils.rnn.pack_sequence([s.x(), s.x()[:1]]), padding_value=v
    )[0],
}
_ASSIGN: dict[str, Call] = {
    "x[:]": lambda s, v: s.assigned(slice(None), v),
    "x[0]": lambda s, v: s.assigned(0, v),
    "x[mask]": lambda s, v: s.assigned(s.mask(), v),
    "x[list]": lambda s, v: s.assigned([0], v),
    "x[index]": lambda s, v: s.assigned(s.index(), v),
}
_INDEX_FILL: dict[str, Call] = {
    "index_fill": lambda s, v: s.x().index_fill(0, s.index(), v),
    "index_fill_": lambda s, v: s.x().index_fill_(0, s.index(), v),
}
_PAD: dict[str, Call] = {
    "pad": lambda s, v: s.F.pad(s.x(), (1, 1), value=v),
    "pad_sequence": lambda s, v: s.fw.nn.utils.rnn.pad_sequence(
        [s.x(), s.x()[:1]], padding_value=v
    ),
}
#: Ops with a floating-point kernel only, by the type each names.
_KERNEL: dict[str, tuple[Call, dict[str, str]]] = {
    "leaky_relu": (lambda s, v: s.F.leaky_relu(s.x(), v), _FLOAT_HALF),
    "leaky_relu_": (lambda s, v: s.F.leaky_relu_(s.x(), v), _FLOAT_HALF),
    "elu": (lambda s, v: s.F.elu(s.x(), v), _FLOAT_HALF),
    "elu_": (lambda s, v: s.F.elu_(s.x(), v), _FLOAT_HALF),
    "softplus_beta": (lambda s, v: s.F.softplus(s.x(), beta=v), _FLOAT_HALF),
    "softplus_threshold": (lambda s, v: s.F.softplus(s.x(), threshold=v), _FLOAT_HALF),
    "hardshrink": (lambda s, v: s.F.hardshrink(s.x(), v), _STORED),
    "softshrink": (lambda s, v: s.F.softshrink(s.x(), v), _DOUBLE),
}
_THRESHOLD: dict[str, tuple[Call, dict[str, str]]] = {
    "threshold_value": (lambda s, v: s.F.threshold(s.x(), 0, v), _STORED),
    "threshold_value_": (lambda s, v: s.F.threshold_(s.x(), 0, v), _STORED),
    "threshold_threshold": (lambda s, v: s.F.threshold(s.x(), v, 3), _FLOAT_HALF),
}
_CLAMP: dict[str, Call] = {
    "clamp_min_bound": lambda s, v: s.x().clamp(min=v),
    "clamp_max_bound": lambda s, v: s.x().clamp(max=v),
    "clamp_both": lambda s, v: s.x().clamp(v, 1),
    "clamp_": lambda s, v: s.x().clamp_(min=v),
    "clip": lambda s, v: s.fw.clip(s.x(), min=v),
    "clip_": lambda s, v: s.x().clip_(max=v),
}
_CLAMP_ONE_SIDED: dict[str, Call] = {
    "clamp_min": lambda s, v: s.x().clamp_min(v),
    "clamp_max": lambda s, v: s.x().clamp_max(v),
    "clamp_min_": lambda s, v: s.x().clamp_min_(v),
    "clamp_max_": lambda s, v: s.x().clamp_max_(v),
}
_CELU: dict[str, Call] = {"celu": lambda s, v: s.F.celu(s.x(), v)}

_OPS: dict[str, Call] = {
    **_STORE,
    **_ASSIGN,
    **_INDEX_FILL,
    **_PAD,
    **{name: call for name, (call, _) in _KERNEL.items()},
    **{name: call for name, (call, _) in _THRESHOLD.items()},
    **_CLAMP,
    **_CLAMP_ONE_SIDED,
    **_CELU,
}


def _cells() -> list[Any]:
    return [
        pytest.param(name, value, dtype, device, id=f"{name}-{value}-{dtype}-{device}")
        for name in _OPS
        for value in _VALUES
        for dtype in _DTYPES
        for device in _DEVICES
        # ``softplus`` of a bool tensor fails in the engine for a real argument too.
        if not (name.startswith("softplus") and dtype == "bool")
    ]


def _outcome(call: Callable[[], Any]) -> tuple[str, Any]:
    """``("ok", (dtype, values))``, or the builtin class of the refusal and its message."""
    try:
        out = call()
    except (NotImplementedError, TypeError, RuntimeError) as exc:
        for kind in (NotImplementedError, TypeError, RuntimeError):
            if isinstance(exc, kind):
                return kind.__name__, str(exc)
    return "ok", (str(out.dtype).rsplit(".", 1)[-1], out.tolist())


def _refusal(dtype: str, names: dict[str, str]) -> tuple[str, str]:
    return ("RuntimeError", f"value cannot be converted to type {names[dtype]} without overflow")


def _expected(name: str, value: str, dtype: str, side: Side) -> tuple[str, Any] | None:
    """What the contract says ``name`` answers, ``None`` where it only fixes the class."""
    op = _OPS[name]

    def as_real(number: float) -> tuple[str, Any]:
        return _outcome(lambda: op(side, number))

    real = dtype in _STORED
    if name in _PAD:
        return ("TypeError", None)
    if name in _INDEX_FILL:
        if dtype != "complex64":
            return (
                "RuntimeError",
                "index_fill_(): Converting complex Scalar to non-complex type is not supported",
            )
        return None if value == "1j" else as_real(0.0)
    if name in _CLAMP_ONE_SIDED:
        return ("NotImplementedError", None)
    if name in _CLAMP:
        if dtype in ("float32", "float16"):
            return as_real(0.0) if value == "0j" else _refusal(dtype, _DOUBLE)
        if name.endswith("_") and dtype != "complex64":
            return ("RuntimeError", None)
        return ("NotImplementedError", None)
    if name in _CELU:
        if value == "0j":
            return ("RuntimeError", None)
        return ("RuntimeError", "value cannot be converted to type double without overflow")
    if name in _KERNEL:
        names = _KERNEL[name][1]
        if name == "softshrink" and value == "1j":
            return ("RuntimeError", _refusal("float32", names)[1])
        if dtype not in ("float32", "float16"):
            return ("NotImplementedError", None)
        return as_real(0.0) if value == "0j" else _refusal(dtype, names)
    if name in _THRESHOLD:
        if dtype in ("bool", "complex64"):
            return ("NotImplementedError", None)
        return as_real(0.0) if value == "0j" else _refusal(dtype, _THRESHOLD[name][1])
    # A value written into the tensor.
    if value == "0j":
        return as_real(0.0)
    if real:
        return _refusal(dtype, _ASSIGNED if name in _ASSIGN else _STORED)
    return None  # a bool tensor reads it as True, a complex one holds it


@pytest.mark.parametrize(("name", "value", "dtype", "device"), _cells())
def test_complex_scalar_contract(name: str, value: str, dtype: str, device: str) -> None:
    side = Side(lucid, dtype, device)
    got = _outcome(lambda: _OPS[name](side, _VALUES[value]))
    want = _expected(name, value, dtype, side)
    if want is None:
        assert got[0] == "ok", got
    elif want[1] is None:
        assert got[0] == want[0], got
    else:
        assert got == want


@pytest.mark.parity
@pytest.mark.parametrize(("name", "value", "dtype", "device"), _cells())
def test_complex_scalar_matches_the_reference(
    name: str, value: str, dtype: str, device: str, ref: ModuleType
) -> None:
    op = _OPS[name]
    want = _outcome(lambda: op(Side(ref, dtype, "cpu"), _VALUES[value]))
    got = _outcome(lambda: op(Side(lucid, dtype, device), _VALUES[value]))
    assert got[0] == want[0], (got, want)
    if want[0] == "ok" or "value cannot be converted" in str(want[1]):
        assert got[1] == want[1]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["float32", "int32", "complex64"])
def test_a_numpy_complex_scalar_is_read_like_a_python_one(dtype: str, device: str) -> None:
    np = pytest.importorskip("numpy")
    side = Side(lucid, dtype, device)
    for name in ("full", "masked_fill", "fill_", "scatter", "constant_", "x[0]"):
        assert _outcome(lambda: _OPS[name](side, np.complex64(0j))) == _outcome(
            lambda: _OPS[name](side, 0j)
        ), name


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_value_with_an_imaginary_part_fills_a_complex_tensor(device: str) -> None:
    side = Side(lucid, "complex64", device)
    assert _OPS["masked_fill"](side, 2 + 3j).tolist() == [2 + 3j, 0j]
    assert _OPS["scatter"](side, 2 + 3j).tolist() == [2 + 3j, 0j]
    assert _OPS["fill_"](side, 2 + 3j).tolist() == [2 + 3j, 2 + 3j]
    assert _OPS["constant_"](side, 2 + 3j).tolist() == [2 + 3j, 2 + 3j]
    assert _OPS["pad_packed"](side, 2 + 3j).tolist() == [[1, 1], [0, 2 + 3j]]


@pytest.mark.parametrize("device", _DEVICES)
def test_a_complex_0d_value_tensor_of_masked_fill_in_place_is_read_by_value(device: str) -> None:
    side = Side(lucid, "float32", device)
    zero = lucid.tensor(0j).to(device)
    assert side.x().masked_fill_(side.mask(), zero).tolist() == [0.0, 0.0]
    with pytest.raises(RuntimeError, match="type float without overflow"):
        side.x().masked_fill_(side.mask(), lucid.tensor(1j).to(device))
    with pytest.raises(RuntimeError, match="non-complex type"):
        side.x().index_fill_(0, side.index(), zero)
