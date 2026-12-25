"""``F.pad``: every mode on every dtype, the two streams against each other (LCD-1127).

The CPU ``constant`` fill had no complex case, so a nonzero ``value`` was
refused there and answered on Metal.  Each cell compares both streams with
``numpy.pad`` of the same array, which also holds them to each other.
"""

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F

# numpy's name of each mode.
_MODES = {"constant": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}
_DTYPES = [
    "bool_",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
]
_CPU_ONLY = {"float64", "complex128"}

# (shape, the flat pad of ``F.pad``, numpy's per-dim widths)
_SHAPES = {
    "1d": ((2, 3, 4), (1, 2), ((0, 0), (0, 0), (1, 2))),
    "2d": ((1, 2, 3, 4), (1, 2, 2, 1), ((0, 0), (0, 0), (2, 1), (1, 2))),
    "3d": ((1, 1, 3, 3, 4), (1, 2, 2, 1, 1, 1), ((0, 0), (0, 0), (1, 1), (2, 1), (1, 2))),
}


def _data(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    base = np.arange(1, int(np.prod(shape)) + 1).reshape(shape)
    if dtype == "bool_":
        return base % 3 == 0
    if dtype.startswith("complex"):
        return (base * (1 - 2j)).astype(dtype)
    # numpy has no bfloat16; these values are exact in it.
    return base.astype("float32" if dtype == "bfloat16" else dtype)


def _tensor(x: np.ndarray, dtype: str, device: str, requires_grad: bool = False) -> lucid.Tensor:
    out = lucid.tensor(x).to(getattr(lucid, dtype)).to(device)
    return out.requires_grad_(True) if requires_grad else out


def _host(x: lucid.Tensor) -> np.ndarray:
    return np.array(x.tolist())


def _cells():
    for mode in _MODES:
        for dtype in _DTYPES:
            values = (0.0, -0.0, 2.0) if mode == "constant" else (None,)
            for value in values:
                for shape in _SHAPES:
                    yield pytest.param(
                        mode, dtype, value, shape, id=f"{mode}-{dtype}-{value}-{shape}"
                    )


@pytest.mark.parametrize(("mode", "dtype", "value", "case"), list(_cells()))
def test_pad_matches_numpy(
    device: str, mode: str, dtype: str, value: float | None, case: str
) -> None:
    if device == "metal" and dtype in _CPU_ONLY:
        pytest.skip(f"Metal has no {dtype}")
    shape, pad, widths = _SHAPES[case]
    x = _data(shape, dtype)
    kwargs = {} if value is None else {"value": value}
    out = F.pad(_tensor(x, dtype, device), pad, mode=mode, **kwargs)
    extra = {}
    if value is not None:
        extra["constant_values"] = x.dtype.type(value)
    want = np.pad(x, widths, mode=_MODES[mode], **extra)
    assert out.dtype == getattr(lucid, dtype)
    got = _host(out)
    np.testing.assert_array_equal(got, want.astype(got.dtype))
    if value == 0.0 and dtype not in ("bool_", "int8", "int16", "int32", "int64"):
        np.testing.assert_array_equal(np.signbit(got.real), np.signbit(want.real))


@pytest.mark.parametrize("case", list(_SHAPES))
@pytest.mark.parametrize("mode", list(_MODES))
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_pad_gradient_counts_each_copy(device: str, dtype: str, mode: str, case: str) -> None:
    """``d sum(Re y) / dx`` is how many output entries each input entry reaches."""
    # The complex reflect / replicate backward is refused on both streams:
    # ``_keep_in_graph`` has no complex case.
    if dtype == "complex64" and mode in ("reflect", "replicate"):
        pytest.skip("no complex backward for this mode on either stream")
    shape, pad, widths = _SHAPES[case]
    x = _tensor(_data(shape, dtype), dtype, device, requires_grad=True)
    y = F.pad(x, pad, mode=mode)
    y.backward(lucid.ones_like(y))
    index = np.arange(int(np.prod(shape))).reshape(shape)
    # A constant pad's new entries read no input; they are marked -1 and dropped.
    extra = {"constant_values": -1} if mode == "constant" else {}
    sources = np.pad(index, widths, mode=_MODES[mode], **extra).ravel()
    want = np.bincount(sources[sources >= 0], minlength=index.size).reshape(shape)
    np.testing.assert_array_equal(_host(x.grad), want.astype(_host(x.grad).dtype))


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_pad_refuses_a_complex_value(device: str, dtype: str) -> None:
    x = lucid.zeros((1, 2), dtype=getattr(lucid, dtype), device=device)
    with pytest.raises(TypeError, match="must be float, not complex"):
        F.pad(x, (1, 1), value=1 + 2j)
