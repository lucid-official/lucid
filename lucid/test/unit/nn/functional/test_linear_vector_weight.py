"""``F.linear`` with a 1-D weight is ``input @ weight`` (LCD-1237).

A vector weight takes no 1-D bias and, for 2-D inputs, no bias at all; a bias
it does take is added to the product and must broadcast to its shape.
"""

import pytest

import lucid
from lucid.nn.functional import linear

_DTYPES = ("float32", "float16", "bfloat16", "complex64")


def _operands(shape: tuple[int, ...], dtype: str, device: str) -> tuple[lucid.Tensor, lucid.Tensor]:
    size = 1
    for n in shape:
        size *= n
    x = lucid.arange(size).reshape(shape).to(getattr(lucid, dtype)).to(device)
    return x, lucid.arange(1, shape[-1] + 1).to(x.dtype).to(device)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [(4,), (2, 4), (3, 2, 4), (0, 4), (2, 0, 4)], ids=str)
def test_is_the_matrix_vector_product(shape: tuple[int, ...], dtype: str, device: str) -> None:
    x, w = _operands(shape, dtype, device)
    out = linear(x, w)
    assert out.shape == shape[:-1]
    assert (out.dtype, out.device) == (x.dtype, x.device)
    rows = x.to(lucid.float32 if dtype != "complex64" else x.dtype)
    expected = (rows * w.to(rows.dtype)).sum(dim=-1).to(x.dtype)
    assert out.tolist() == expected.tolist()


def test_no_features_gives_zeros(device: str) -> None:
    empty = lucid.zeros(0, device=device)
    assert linear(lucid.zeros(2, 0, device=device), empty).tolist() == [0.0, 0.0]
    assert linear(empty, empty).shape == ()


@pytest.mark.parametrize("dtype", ("float32", "float16", "bfloat16"))
@pytest.mark.parametrize(
    ("shape", "bias_shape"),
    [((4,), ()), ((3, 2, 4), ()), ((3, 2, 4), (1, 1)), ((3, 2, 4), (3, 2))],
    ids=str,
)
def test_accepted_bias_is_added(
    shape: tuple[int, ...], bias_shape: tuple[int, ...], dtype: str, device: str
) -> None:
    x, w = _operands(shape, dtype, device)
    bias = lucid.full(bias_shape, 2.0, dtype=x.dtype, device=device)
    out = linear(x, w, bias)
    assert (out.shape, out.dtype) == (shape[:-1], x.dtype)
    assert out.tolist() == (linear(x, w) + bias).tolist()


def test_a_wider_bias_keeps_the_product_dtype(device: str) -> None:
    x, w = _operands((4,), "float16", device)
    out = linear(x, w, lucid.tensor(1.0, device=device))
    assert out.dtype == lucid.float16
    assert out.item() == 21.0


@pytest.mark.parametrize(
    ("shape", "bias_shape"),
    [
        ((2, 4), ()),
        ((2, 4), (2,)),
        ((1, 4), (1, 1)),
        ((4,), (1,)),
        ((4,), (1, 1)),
        ((3, 2, 4), (2,)),
        ((3, 2, 4), (2, 3)),
        ((3, 2, 4), (1, 3, 2)),
    ],
    ids=str,
)
def test_refused_bias(shape: tuple[int, ...], bias_shape: tuple[int, ...], device: str) -> None:
    x, w = _operands(shape, "float32", device)
    with pytest.raises(RuntimeError, match="1-D weight"):
        linear(x, w, lucid.zeros(bias_shape, device=device))


def test_a_complex_bias_needs_a_complex_product(device: str) -> None:
    x, w = _operands((4,), "float32", device)
    bias = lucid.tensor(1j, device=device)
    with pytest.raises(RuntimeError, match="cannot be added"):
        linear(x, w, bias)


@pytest.mark.parametrize(
    ("input_shape", "weight_shape"),
    [((2, 3), (4,)), ((1,), (4,)), ((), (4,)), ((2, 4), ()), ((), ())],
    ids=str,
)
def test_refused_operands(
    input_shape: tuple[int, ...], weight_shape: tuple[int, ...], device: str
) -> None:
    with pytest.raises(RuntimeError):
        linear(lucid.zeros(input_shape, device=device), lucid.zeros(weight_shape, device=device))


def test_dtypes_must_agree(device: str) -> None:
    x, w = _operands((2, 4), "float16", device)
    with pytest.raises(RuntimeError):
        linear(x, w.to(lucid.float32))


def test_first_and_second_gradients(device: str) -> None:
    x = lucid.ones(2, 4, device=device, requires_grad=True)
    w = lucid.arange(4).to(lucid.float32).to(device).requires_grad_(True)
    gx, gw = lucid.autograd.grad((linear(x, w) ** 2).sum(), (x, w), create_graph=True)
    assert gx.tolist() == [[0.0, 12.0, 24.0, 36.0]] * 2
    assert gw.tolist() == [24.0] * 4
    hx, hw = lucid.autograd.grad(gw.sum(), (x, w))
    assert hx.tolist() == [[12.0, 20.0, 28.0, 36.0]] * 2
    assert hw.tolist() == [16.0] * 4


def test_bias_gradient(device: str) -> None:
    x, w = _operands((3, 2, 4), "float32", device)
    bias = lucid.zeros((), device=device, requires_grad=True)
    linear(x, w, bias).sum().backward()
    assert bias.grad is not None
    assert bias.grad.item() == 6.0


@pytest.mark.filterwarnings("ignore::lucid.compile._core.fallback.CompileFallbackWarning")
def test_compiled(device: str) -> None:
    w = lucid.arange(4).to(lucid.float32).to(device)
    plain = lucid.compile(lambda x, w: linear(x, w))
    biased = lucid.compile(lambda x, w, b: linear(x, w, b))
    for scale in (1.0, 2.0):
        x = lucid.full((2, 4), scale, device=device)
        assert plain(x, w).tolist() == [6.0 * scale] * 2
        row = lucid.full((4,), scale, device=device)
        assert biased(row, w, lucid.tensor(1.0, device=device)).item() == 6 * scale + 1
