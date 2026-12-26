"""``view(dtype)``: the same bytes read as another type, as a sharing view."""

from types import ModuleType
from typing import Callable

import pytest

import lucid
from lucid._dispatch import _unwrap
from lucid._tensor.tensor import Tensor
from lucid.compile._core.fallback import CompileFallbackWarning

_PAIRS = [
    ("float32", "int32"),
    ("float32", "float32"),
    ("float32", "float16"),
    ("float32", "bfloat16"),
    ("float32", "int8"),
    ("float16", "int16"),
    ("int32", "int16"),
    ("int16", "int32"),
    ("int8", "int64"),
    ("bool", "float32"),
    ("float32", "bool"),
    ("complex64", "float32"),
    ("float32", "complex64"),
    ("complex64", "int64"),
]


def test_bits_of_a_float32(device: str) -> None:
    x = lucid.tensor([1.0, -2.0], device=device)
    v = x.view(lucid.int32)
    assert v.tolist() == [1065353216, -1073741824]
    assert v.device == x.device
    assert lucid.view(x, lucid.int32).tolist() == v.tolist()
    assert x.view(dtype=lucid.int32).tolist() == v.tolist()
    assert lucid.view(x, dtype=lucid.int32).tolist() == v.tolist()


@pytest.mark.parametrize(
    "shape, to, out",
    [
        ((2, 4), lucid.int32, (2, 4)),
        ((2, 4), lucid.int16, (2, 8)),
        ((2, 4), lucid.int8, (2, 16)),
        ((2, 4), lucid.int64, (2, 2)),
        ((2, 4), lucid.complex64, (2, 2)),
        ((0, 4), lucid.int64, (0, 2)),
        ((), lucid.int32, ()),
    ],
)
def test_shape(device: str, shape: tuple[int, ...], to: lucid.dtype, out: tuple[int, ...]) -> None:
    x = lucid.zeros(shape, device=device)
    v = x.view(to)
    assert v.shape == out
    assert v.dtype == to


@pytest.mark.parametrize("to", [lucid.int32, lucid.int16])
def test_a_write_reaches_the_base(device: str, to: lucid.dtype) -> None:
    x = lucid.zeros(2, 4, device=device)
    v = x.view(to)
    before = _unwrap(x).version
    v.fill_(1)
    assert _unwrap(x).version > before
    assert _unwrap(x).version == _unwrap(v).version
    assert x.view(to).tolist() == v.tolist()
    assert any(x.view(lucid.int32).flatten().tolist())


def test_a_write_to_the_base_reaches_the_view(device: str) -> None:
    x = lucid.zeros(3, device=device)
    v = x.view(lucid.int32)
    x.fill_(1.0)
    assert v.tolist() == [1065353216] * 3


def test_a_wider_view_of_a_narrow_base_writes_through(device: str) -> None:
    x = lucid.zeros(6, dtype=lucid.int16, device=device)
    v = x[2:].view(lucid.int32)
    v[1] = 0x00020001
    assert x.tolist() == [0, 0, 0, 0, 1, 2]
    assert v.tolist() == [0, 0x00020001]


def test_an_odd_sized_base_keeps_its_length(device: str) -> None:
    x = lucid.zeros(5, dtype=lucid.float16, device=device)
    v = x[:4].view(lucid.float32)
    v.fill_(1.0)
    assert v.tolist() == [1.0, 1.0]
    assert x[4].item() == 0.0


def test_same_size_view_of_a_strided_tensor(device: str) -> None:
    x = lucid.arange(12, dtype=lucid.float32, device=device).reshape(3, 4)
    v = x.t().view(lucid.int32)
    assert v.shape == (4, 3)
    assert v.view(lucid.float32).tolist() == x.t().tolist()


def test_complex_to_real_and_back(device: str) -> None:
    x = lucid.complex(
        lucid.tensor([1.0, 3.0], device=device), lucid.tensor([2.0, 4.0], device=device)
    )
    v = x.view(lucid.float32)
    assert v.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert v.view(lucid.complex64).tolist() == x.tolist()


@pytest.mark.parametrize("to", [lucid.float32, lucid.int32, lucid.float16])
@pytest.mark.parametrize("leaf", [True, False])
def test_the_view_has_no_gradient(device: str, to: lucid.dtype, leaf: bool) -> None:
    a = lucid.ones(4, device=device, requires_grad=True)
    x = a if leaf else a * 2
    v = x.view(to)
    assert not v.requires_grad
    assert v.grad_fn is None


def test_a_write_through_a_view_of_a_grad_leaf_is_untracked(device: str) -> None:
    a = lucid.ones(2, device=device, requires_grad=True)
    a.view(lucid.int32).zero_()
    assert a.tolist() == [0.0, 0.0]
    assert a.is_leaf and a.requires_grad and a.grad_fn is None


def test_a_saved_tensor_sees_the_write(device: str) -> None:
    a = lucid.ones(2, device=device, requires_grad=True)
    b = lucid.ones(2, device=device)
    out = (a * b).sum()
    # The CPU refuses the write itself, as it does through any view of a saved
    # tensor; Metal refuses the backward.
    with pytest.raises(RuntimeError, match="shares storage|VersionMismatch"):
        b.view(lucid.int32).zero_()
        out.backward()


@pytest.mark.parametrize(
    "make, to, message",
    [
        (lambda: lucid.tensor(1.0), lucid.int16, r"self\.dim\(\) cannot be 0"),
        (lambda: lucid.tensor(1.0), lucid.int64, r"self\.dim\(\) cannot be 0"),
        (
            lambda: lucid.zeros(3, dtype=lucid.float16),
            lucid.float32,
            r"self\.size\(-1\) must be divisible by 2 .* but got 3",
        ),
        (
            lambda: lucid.zeros(4, 4).t(),
            lucid.float16,
            r"self\.stride\(-1\) must be 1 .* but got 4",
        ),
        (lambda: lucid.zeros(4, 4)[:, 1], lucid.int64, r"self\.stride\(-1\) must be 1"),
        (
            lambda: lucid.zeros(3, 1).expand(3, 4),
            lucid.float16,
            r"self\.stride\(-1\) must be 1 .* but got 0",
        ),
        (
            lambda: lucid.zeros(8, dtype=lucid.float16)[1:5],
            lucid.float32,
            r"self\.storage_offset\(\) must be divisible by 2 .* but got 1",
        ),
        (
            lambda: lucid.zeros(4, 3, dtype=lucid.float16)[:, :2],
            lucid.float32,
            r"self\.stride\(0\) must be divisible by 2 .* but got 3",
        ),
    ],
)
def test_refusals(make: Callable[[], Tensor], to: lucid.dtype, message: str) -> None:
    x = make()
    with pytest.raises(RuntimeError, match=message):
        x.view(to)


def test_metal_refuses_float64(device_gpu_only: str) -> None:
    with pytest.raises(NotImplementedError, match="float64"):
        lucid.zeros(4, device=device_gpu_only).view(lucid.float64)


def test_size_and_dtype_together_are_refused() -> None:
    x = lucid.zeros(4)
    with pytest.raises(TypeError):
        lucid.view(x, 4, dtype=lucid.int32)
    with pytest.raises(TypeError):
        x.view(lucid.int32, 2)


def test_a_compiled_call_does_not_drop_the_view(device: str) -> None:
    def bits(x: Tensor) -> Tensor:
        return x.view(lucid.int32) + 1

    x = lucid.tensor([1.0, -2.0], device=device)
    compiled = lucid.compile.compile(bits)
    with pytest.warns(CompileFallbackWarning, match=r"view\(dtype\)"):
        out = compiled(x)
    assert out.tolist() == [1065353217, -1073741823]
    assert compiled(x * 2).tolist() == bits(x * 2).tolist()


@pytest.mark.parity
@pytest.mark.parametrize("src, dst", _PAIRS)
def test_parity(ref: ModuleType, device: str, src: str, dst: str) -> None:
    values = [[1, 0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0, 0, 1]]
    x = lucid.tensor(values, dtype=getattr(lucid, src), device=device)
    r = ref.tensor(values, dtype=getattr(ref, src))
    mine = x.view(getattr(lucid, dst))
    theirs = r.view(getattr(ref, dst))
    assert mine.shape == tuple(theirs.shape)
    if dst == "bfloat16":
        assert mine.float().tolist() == theirs.float().tolist()
    else:
        assert mine.tolist() == theirs.tolist()
