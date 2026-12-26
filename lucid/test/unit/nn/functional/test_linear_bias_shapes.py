"""Which biases ``F.linear`` and ``F.bilinear`` take beside ``(out_features,)`` (LCD-1242).

A 2-D input, and a bias with exactly one axis whose length is not 1, go into
the product of the flattened input; every other bias is added to the result.
"""

import math

import pytest

import lucid
from lucid.nn.functional import bilinear, linear

_INTS = ("int8", "int16", "int32", "int64")
_DTYPES = ("float32", "float16", "bfloat16", "complex64", *_INTS)

# input shape, bias shape, for a (3, 4) weight
_ACCEPTED = [
    ((4,), ()),
    ((4,), (1,)),
    ((4,), (1, 3)),
    ((2, 4), ()),
    ((2, 4), (1,)),
    ((2, 4), (1, 1)),
    ((2, 4), (2, 1)),
    ((2, 4), (2, 3)),
    ((5, 2, 4), ()),
    ((5, 2, 4), (1,)),
    ((5, 2, 4), (1, 3)),
    ((5, 2, 4), (2, 3)),
    ((5, 2, 4), (10, 1)),
    ((5, 2, 4), (5, 2, 1)),
    ((0, 2, 4), (0, 1)),
]
_REFUSED = [
    ((4,), (1, 1)),
    ((4,), (3, 1)),
    ((2, 4), (2,)),
    ((2, 4), (3, 1)),
    ((2, 4), (1, 1, 1)),
    ((5, 2, 4), (2, 1)),
    ((5, 2, 4), (1, 1, 3)),
    ((5, 2, 4), (5, 1, 1)),
    ((5, 2, 4), (1, 1, 1, 1)),
    ((5, 2, 4), (4,)),
]


def _ramp(shape: tuple[int, ...], dtype: str, device: str) -> lucid.Tensor:
    values = lucid.arange(math.prod(shape)).reshape(shape) % 5
    return values.to(getattr(lucid, dtype)).to(device)


def _expected(x: lucid.Tensor, w: lucid.Tensor, bias: lucid.Tensor) -> lucid.Tensor:
    out = linear(x, w)
    batch = out.shape[:-1]
    if bias.ndim == 2 and bias.shape[0] == math.prod(batch):
        bias = bias.reshape(batch + bias.shape[1:])
    return (out + bias).to(out.dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("shape", "bias_shape"), _ACCEPTED, ids=str)
def test_accepted_bias_is_added(
    shape: tuple[int, ...], bias_shape: tuple[int, ...], dtype: str, device: str
) -> None:
    x = _ramp(shape, dtype, device)
    w = _ramp((3, 4), dtype, device)
    bias = _ramp(bias_shape, dtype, device) if bias_shape else lucid.full((), 2.0).to(x.dtype)
    bias = bias.to(device)
    out = linear(x, w, bias)
    assert (out.shape, out.dtype, out.device) == (shape[:-1] + (3,), x.dtype, x.device)
    assert out.tolist() == _expected(x, w, bias).tolist()


@pytest.mark.parametrize(("shape", "bias_shape"), _REFUSED, ids=str)
def test_refused_bias(shape: tuple[int, ...], bias_shape: tuple[int, ...], device: str) -> None:
    x = lucid.ones(shape, device=device)
    with pytest.raises(RuntimeError, match="does not fit"):
        linear(x, lucid.ones(3, 4, device=device), lucid.ones(bias_shape, device=device))


@pytest.mark.parametrize(("shape", "bias_shape"), [((3, 2, 4), (3, 1)), ((3, 2, 4), (2, 1))])
def test_a_vector_weight_refuses_a_one_axis_bias(
    shape: tuple[int, ...], bias_shape: tuple[int, ...], device: str
) -> None:
    x = lucid.ones(shape, device=device)
    with pytest.raises(RuntimeError, match="1-D weight"):
        linear(x, lucid.ones(4, device=device), lucid.ones(bias_shape, device=device))


@pytest.mark.parametrize(
    ("shape", "bias_shape", "dtype"),
    [((2, 4), (), "float16"), ((5, 2, 4), (1, 3), "float16"), ((5, 2, 4), (), "complex64")],
    ids=str,
)
def test_refused_bias_dtype(
    shape: tuple[int, ...], bias_shape: tuple[int, ...], dtype: str, device: str
) -> None:
    x = lucid.ones(shape, device=device)
    bias = lucid.ones(bias_shape, dtype=getattr(lucid, dtype), device=device)
    with pytest.raises(RuntimeError):
        linear(x, lucid.ones(3, 4, device=device), bias)


@pytest.mark.parametrize("bias_dtype", ("float16", "int32", "int64"))
def test_an_added_bias_takes_the_result_dtype(bias_dtype: str, device: str) -> None:
    x = lucid.ones(5, 2, 4, device=device)
    bias = lucid.ones((), dtype=getattr(lucid, bias_dtype), device=device)
    out = linear(x, lucid.ones(3, 4, device=device), bias)
    assert out.dtype == lucid.float32
    assert out.tolist() == lucid.full((5, 2, 3), 5.0).tolist()


def test_one_output_feature_takes_a_narrower_one_element_bias(device: str) -> None:
    x = lucid.ones(5, 2, 4, device=device)
    bias = lucid.ones(1, dtype=lucid.float16, device=device)
    out = linear(x, lucid.ones(1, 4, device=device), bias)
    assert (out.dtype, out.tolist()) == (lucid.float32, [[[5.0]] * 2] * 5)


@pytest.mark.parametrize(
    ("shape", "bias_shape"), [((2, 4), ()), ((5, 2, 4), (10, 1)), ((5, 2, 4), (1,))], ids=str
)
def test_bias_gradient_has_the_bias_shape(
    shape: tuple[int, ...], bias_shape: tuple[int, ...], device: str
) -> None:
    x = lucid.ones(shape, device=device, requires_grad=True)
    w = lucid.ones(3, 4, device=device, requires_grad=True)
    bias = lucid.zeros(bias_shape, device=device, requires_grad=True)
    linear(x, w, bias).sum().backward()
    assert bias.grad is not None and x.grad is not None
    repeats = 3 * math.prod(shape[:-1]) // math.prod(bias_shape)
    assert bias.grad.shape == bias_shape
    assert bias.grad.tolist() == lucid.full(bias_shape, float(repeats)).tolist()
    assert x.grad.tolist() == lucid.full(shape, 3.0).tolist()


@pytest.mark.filterwarnings("ignore::lucid.compile._core.fallback.CompileFallbackWarning")
@pytest.mark.parametrize("bias_shape", [(), (10, 1), (3,)], ids=str)
def test_compiled(bias_shape: tuple[int, ...], device: str) -> None:
    f = lucid.compile(lambda x, w, b: linear(x, w, b))
    w = lucid.ones(3, 4, device=device)
    for scale in (1.0, 2.0):
        x = lucid.full((5, 2, 4), scale, device=device)
        bias = lucid.full(bias_shape, scale, device=device)
        assert f(x, w, bias).tolist() == lucid.full((5, 2, 3), 5 * scale).tolist()


@pytest.mark.parametrize("bias_shape", [(), (1,), (3,), (1, 3)], ids=str)
def test_autocast(bias_shape: tuple[int, ...], device: str) -> None:
    low = lucid.float16 if device == "metal" else lucid.bfloat16
    x = lucid.ones(5, 2, 4, device=device)
    with lucid.amp.autocast(device_type=device, dtype=low):
        out = linear(x, lucid.ones(3, 4, device=device), lucid.ones(bias_shape, device=device))
    assert (out.dtype, out.tolist()) == (low, lucid.full((5, 2, 3), 5.0).tolist())


@pytest.mark.parametrize("bias_shape", [(), (1,), (2,), (4,), (0,), (2, 3), (1, 3)], ids=str)
def test_bilinear_refuses_a_bias_without_out_features_first(
    bias_shape: tuple[int, ...], device: str
) -> None:
    x1, x2 = lucid.ones(2, 2, device=device), lucid.ones(2, 4, device=device)
    w = lucid.ones(3, 2, 4, device=device)
    with pytest.raises(RuntimeError, match="out_features"):
        bilinear(x1, x2, w, lucid.ones(bias_shape, device=device))


def test_bilinear_broadcasts_a_bias_of_more_dimensions(device: str) -> None:
    x1, x2 = lucid.ones(2, 2, device=device), lucid.ones(2, 4, device=device)
    w = lucid.ones(3, 2, 4, device=device)
    bias = lucid.ones(3, 1, 1, device=device, requires_grad=True)
    out = bilinear(x1, x2, w, bias)
    assert out.tolist() == lucid.full((3, 2, 3), 9.0).tolist()
    out.sum().backward()
    assert bias.grad is not None and bias.grad.tolist() == [[[6.0]]] * 3
    with pytest.raises(RuntimeError):
        bilinear(x1, x2, w, bias.to(lucid.float16))
