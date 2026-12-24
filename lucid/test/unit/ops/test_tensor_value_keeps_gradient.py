"""A tensor handed to an op where a number is allowed keeps its gradient (LCD-1174).

``masked_fill`` turned a 0-d tensor ``value`` into a Python number, so the value never
entered the graph: ``value.grad`` stayed ``None`` and the transforms of ``lucid.func``
answered zero.  Every public op that takes "a number or a tensor" is listed here; each
either passes the gradient on or refuses the tensor.
"""

from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest

import lucid

_DEVICES = ("cpu", "metal")

type Call = Callable[[Any, Any], Any]


def _mask(fw: ModuleType, x: Any) -> Any:
    return fw.tensor([True, False, True]).to(x.device)


def _value(fw: ModuleType, device: str, data: float = 2.0, **kwargs: Any) -> Any:
    return fw.tensor(data, device=device, **kwargs)


#: ``(name, call(fw, x, v), d sum / dv)``
_FILLS: list[tuple[str, Callable[[Any, Any, Any], Any], float]] = [
    ("masked_fill", lambda fw, x, v: x.masked_fill(_mask(fw, x), v), 2.0),
    ("free_masked_fill", lambda fw, x, v: fw.masked_fill(x, _mask(fw, x), v), 2.0),
    (
        "masked_fill_",
        lambda fw, x, v: (x * 1).masked_fill_(_mask(fw, x), v),
        2.0,
    ),
    (
        "index_fill",
        lambda fw, x, v: x.index_fill(0, fw.tensor([0, 2]).to(x.device), v),
        2.0,
    ),
    (
        "index_fill_",
        lambda fw, x, v: (x * 1).index_fill_(0, fw.tensor([0, 2]).to(x.device), v),
        2.0,
    ),
    ("fill_", lambda fw, x, v: (x * 1).fill_(v), 3.0),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("call,grad", [c[1:] for c in _FILLS], ids=[c[0] for c in _FILLS])
class TestFillValueGradient:
    @pytest.mark.parametrize("x_grad", [False, True])
    def test_value_receives_the_filled_positions(
        self,
        call: Callable[[Any, Any, Any], Any],
        grad: float,
        device: str,
        x_grad: bool,
    ) -> None:
        x = lucid.ones(3, device=device, requires_grad=x_grad)
        v = _value(lucid, device, requires_grad=True)
        call(lucid, x, v).sum().backward()
        assert v.grad is not None and v.grad.item() == grad
        if x_grad:
            assert x.grad is not None and x.grad.sum().item() == 3.0 - grad

    def test_double_backward(
        self, call: Callable[[Any, Any, Any], Any], grad: float, device: str
    ) -> None:
        v = _value(lucid, device, requires_grad=True)
        out = call(lucid, lucid.ones(3, device=device), v)
        (first,) = lucid.autograd.grad((out**3).sum(), v, create_graph=True)
        (second,) = lucid.autograd.grad(first, v)
        assert first.item() == grad * 12.0
        assert second.item() == grad * 12.0

    def test_func_transforms(
        self, call: Callable[[Any, Any, Any], Any], grad: float, device: str
    ) -> None:
        x = lucid.ones(3, device=device)
        v = _value(lucid, device)
        assert lucid.func.grad(lambda u: call(lucid, x, u).sum())(v).item() == grad
        _, tangent = lucid.func.jvp(
            lambda u: call(lucid, x, u), (v,), (_value(lucid, device, 1.0),)
        )
        assert tangent.sum().item() == grad
        batch = lucid.tensor([2.0, 3.0], device=device)
        out = lucid.func.vmap(lambda u: call(lucid, x, u))(batch)
        assert out.sum(dim=1).tolist() == [3.0 - grad + grad * 2, 3.0 - grad + grad * 3]


@pytest.mark.parametrize("device", _DEVICES)
class TestMaskedFillValue:
    def test_value_of_another_dtype(self, device: str) -> None:
        x = lucid.ones(3, device=device, dtype=lucid.float16)
        v = _value(lucid, device, requires_grad=True)
        out = x.masked_fill(_mask(lucid, x), v)
        out.sum().backward()
        assert out.dtype == lucid.float16
        assert v.grad is not None and v.grad.dtype == lucid.float32
        assert v.grad.item() == 2.0

    def test_broadcast_mask_grows_the_result(self, device: str) -> None:
        x = lucid.ones(3, device=device)
        v = _value(lucid, device, requires_grad=True)
        mask = lucid.ones((2, 3), dtype=lucid.bool, device=device)
        out = x.masked_fill(mask, v)
        out.sum().backward()
        assert tuple(out.shape) == (2, 3)
        assert v.grad is not None and v.grad.item() == 6.0

    def test_compiled_call_reads_each_value(self, device: str) -> None:
        x = lucid.ones(3, device=device)
        mask = _mask(lucid, x)
        fn = lucid.compile(lambda a, v: a.masked_fill(mask, v))
        for data in (2.0, 5.0):
            assert fn(x, _value(lucid, device, data)).tolist() == [data, 1.0, data]

    @pytest.mark.parametrize("shape", [(1,), (0,), (1, 1)])
    def test_value_with_dimensions_is_refused(
        self, device: str, shape: tuple[int, ...]
    ) -> None:
        x = lucid.ones(3, device=device)
        with pytest.raises(RuntimeError, match="only supports a 0-dimensional"):
            x.masked_fill(_mask(lucid, x), lucid.zeros(*shape, device=device))

    def test_value_out_of_range_is_refused(self, device: str) -> None:
        x = lucid.ones(3, device=device, dtype=lucid.int8)
        mask = _mask(lucid, x)
        with pytest.raises(RuntimeError, match="int8_t without overflow"):
            x.masked_fill(mask, _value(lucid, device, 300.0))
        with pytest.raises(RuntimeError, match="int8_t without overflow"):
            x.masked_fill(mask, 300)

    def test_complex_value(self, device: str) -> None:
        x = lucid.ones(3, device=device)
        mask = _mask(lucid, x)
        out = x.masked_fill(mask, lucid.tensor(0j, device=device))
        assert out.dtype == lucid.float32 and out.tolist() == [0.0, 1.0, 0.0]
        with pytest.raises(RuntimeError, match="float without overflow"):
            x.masked_fill(mask, lucid.tensor(1j, device=device))


@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
def test_gpu_value_for_a_cpu_tensor_is_refused(method: str) -> None:
    x = lucid.ones(3)
    with pytest.raises(lucid._C.engine.DeviceMismatch):
        getattr(x, method)(_mask(lucid, x), _value(lucid, "metal"))


def test_cpu_value_for_a_gpu_tensor_moves() -> None:
    x = lucid.ones(3, device="metal")
    v = lucid.tensor(2.0, requires_grad=True)
    out = x.masked_fill(_mask(lucid, x), v)
    out.sum().backward()
    assert out.device.type == "metal"
    assert v.grad is not None and v.grad.item() == 2.0


@pytest.mark.parity
@pytest.mark.parametrize("call,grad", [c[1:] for c in _FILLS], ids=[c[0] for c in _FILLS])
@pytest.mark.parametrize("dtype", ["float32", "float16", "complex64"])
def test_fill_gradients_match_the_reference(
    ref: ModuleType,
    call: Callable[[Any, Any, Any], Any],
    grad: float,
    dtype: str,
) -> None:
    del grad  # the reference is the oracle here
    seen: list[tuple[list[Any], complex]] = []
    for fw in (lucid, ref):
        x = fw.ones(3, dtype=getattr(fw, dtype))
        # A real value for a complex tensor is a backward error in the reference.
        v = fw.tensor(2 + 0j if dtype == "complex64" else 2.0, requires_grad=True)
        out = call(fw, x, v)
        (out.real if dtype == "complex64" else out).sum().backward()
        seen.append((out.detach().tolist(), v.grad.item()))
    assert seen[0] == seen[1]
