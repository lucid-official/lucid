"""A tensor handed to an op where a number is allowed keeps its gradient (LCD-1174).

``masked_fill`` turned a 0-d tensor ``value`` into a Python number, so the value never
entered the graph: ``value.grad`` stayed ``None`` and the transforms of ``lucid.func``
answered zero.  Every public op that takes "a number or a tensor" is listed here; each
either passes the gradient on or refuses the tensor.

``TestEveryRealArgument`` holds the whole class: it runs every ``float`` parameter of the public
API (``_scalar_argument_table.REAL_PAIRS``, whose completeness ``_scalar_argument_inventory``
pins) with a tensor that requires grad.
"""

import math
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn.functional as F
from lucid.test.unit.ops._scalar_argument_table import REAL_PAIRS, Pair, Side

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
    def test_value_with_dimensions_is_refused(self, device: str, shape: tuple[int, ...]) -> None:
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


#: Arguments that have no derivative to carry (a bound of an initialiser, a clipping norm, a
#: check's step size), which the reference also takes and reads as numbers.
_READ_AS_THE_REFERENCE_DOES = frozenset(
    {
        "nn.init.constant_:val",
        "nn.init.trunc_normal_:a",
        "nn.init.trunc_normal_:b",
        "nn.init.orthogonal_:gain",
        "nn.utils.clip_grad_value_:clip_value",
        "nn.utils.clip_grad_norm_:max_norm",
        "nn.utils.clip_grad_norm_:norm_type",
        "nn.utils.clip_grads_with_norm_:max_norm",
        "nn.utils.get_total_norm:norm_type",
        "F.gumbel_softmax:eps",  # unused by both
        "nn.utils.fuse_conv_bn_weights:bn_eps",
        "nn.utils.fuse_linear_bn_weights:bn_eps",
        "autograd.gradcheck:eps",
        "autograd.gradgradcheck:eps",
        "lucid.linspace:start",
        "lucid.linspace:end",
        "lucid.logspace:start",
        "lucid.logspace:end",
        "signal.windows.kaiser:beta",
        "signal.windows.gaussian:std",
        "signal.windows.exponential:tau",
        "signal.windows.exponential:center",
    }
)


def _real_cases() -> list[object]:
    return [
        pytest.param(p, id=p.key) for p in REAL_PAIRS if p.key not in _READ_AS_THE_REFERENCE_DOES
    ]


class TestEveryRealArgument:
    @pytest.mark.parametrize("pair", _real_cases())
    def test_tracked_tensor_is_differentiated_or_refused(self, pair: Pair) -> None:
        value = lucid.tensor(float(pair.value), requires_grad=True)
        try:
            out = pair.call(Side(lucid, "cpu"), value)
        except TypeError as error:
            assert "must be" in str(error)
            return
        results = out if isinstance(out, (tuple, list)) else (out,)
        tracked = [t for t in results if t.requires_grad]
        assert tracked, "the value was read out of the graph and nothing said so"
        sum(t.sum() for t in tracked).backward()
        assert value.grad is not None

    @pytest.mark.parametrize("device", _DEVICES)
    def test_refused_without_grad_mode_too(self, device: str) -> None:
        slope = lucid.tensor(0.1, device=device, requires_grad=True)
        with lucid.no_grad(), pytest.raises(TypeError, match="negative_slope"):
            F.leaky_relu(lucid.ones(2, device=device), slope)

    @pytest.mark.parametrize("device", _DEVICES)
    def test_untracked_tensor_is_still_read(self, device: str) -> None:
        x = lucid.tensor([-1.0, 1.0], device=device)
        out = F.leaky_relu(x, lucid.tensor(0.5, device=device))
        assert out.tolist() == [-0.5, 1.0]

    @pytest.mark.parametrize(
        "call",
        [
            lambda x, v: F.pad(x, (1, 1), value=v),
            lambda x, v: lucid.constant_pad_nd(x, (1, 1), v),
            lambda x, v: lucid.linalg.pinv(lucid.eye(2), rtol=v),
            lambda x, v: lucid.gradient(x, spacing=v),
            lambda x, v: x.renorm(v, 0, 1.0),
        ],
        ids=["pad", "constant_pad_nd", "pinv", "gradient", "renorm"],
    )
    def test_arguments_beside_the_table(self, call: Call) -> None:
        with pytest.raises(TypeError, match="must be Number"):
            call(lucid.ones(3), lucid.tensor(0.5, requires_grad=True))

    @pytest.mark.parametrize(
        "call",
        [
            lambda v: lucid.full((2,), v),
            lambda v: lucid.full_like(lucid.ones(2), v),
            lambda v: lucid.ones(2).new_full((2,), v),
            lambda v: lucid.arange(v),
            lambda v: lucid.arange(v, 4.0),
            lambda v: lucid.arange(0, v),
            lambda v: lucid.arange(0, 4, v),
            lambda v: lucid.logspace(0.0, 1.0, 3, v),
            lambda v: lucid.logspace(0.0, 1.0, 3, base=v),
        ],
        ids=[
            "full",
            "full_like",
            "new_full",
            "arange_n",
            "arange_start",
            "arange_end",
            "arange_step",
            "logspace_base",
            "logspace_base_kw",
        ],
    )
    def test_factories(self, call: Callable[[lucid.Tensor], object]) -> None:
        value = lucid.tensor(2.0, requires_grad=True)
        with pytest.raises(TypeError, match="must be Number"):
            call(value)
        with lucid.no_grad(), pytest.raises(TypeError, match="must be Number"):
            call(value)

    def test_factories_read_an_untracked_tensor(self) -> None:
        two = lucid.tensor(2.0)
        assert lucid.full((2,), two).tolist() == [2.0, 2.0]
        assert lucid.arange(lucid.tensor(3)).tolist() == [0, 1, 2]


_FILLS_OF_INTEGERS: list[Call] = [
    lambda x, v: x.masked_fill(x > 0, v),
    lambda x, v: lucid.masked_fill(x, x > 0, v),
    lambda x, v: x.index_fill(0, lucid.tensor([1], device=x.device), v),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", ["int64", "int8", "bool"])
class TestTrackedFillOfIntegers:
    """The result cannot carry the gradient: refused out of place, as in the reference."""

    @pytest.mark.parametrize("fill", _FILLS_OF_INTEGERS, ids=["method", "free", "index"])
    def test_out_of_place_is_refused(self, device: str, dtype: str, fill: Call) -> None:
        x = lucid.tensor([1, 0, 1], dtype=getattr(lucid, dtype), device=device)
        value = lucid.tensor(1.0, device=device, requires_grad=True)
        with pytest.raises(RuntimeError, match="autograd does not support dtype"):
            fill(x, value)
        with lucid.no_grad():
            assert fill(x, value).dtype == x.dtype

    def test_in_place_is_answered(self, device: str, dtype: str) -> None:
        x = lucid.tensor([0, 0, 0], dtype=getattr(lucid, dtype), device=device)
        value = lucid.tensor(1.0, device=device, requires_grad=True)
        x.masked_fill_(lucid.tensor([True, False, False], device=device), value)
        x.index_fill_(0, lucid.tensor([2], device=device), value)
        assert [bool(v) for v in x.tolist()] == [True, False, True]


@pytest.mark.parametrize("device", _DEVICES)
class TestCompositesKeepTheGradient:
    """Arguments the reference differentiates."""

    @pytest.mark.parametrize("name", ["alpha", "beta", "k"])
    def test_local_response_norm(self, device: str, name: str) -> None:
        x = lucid.arange(1.0, 9.0, device=device).reshape(1, 4, 2)
        given = {"alpha": 0.5, "beta": 0.75, "k": 1.0}
        value = lucid.tensor(given[name], device=device, requires_grad=True)
        F.local_response_norm(x, 3, **{**given, name: value}).sum().backward()
        assert value.grad is not None
        step = 1e-3
        high, low = (
            F.local_response_norm(x, 3, **{**given, name: given[name] + d}).sum().item()
            for d in (step, -step)
        )
        assert value.grad.item() == pytest.approx((high - low) / (2 * step), rel=1e-2)

    def test_lp_pool_exponent(self, device: str) -> None:
        # one window of (1, 2): d/dp (1 + 2**p) ** (1/p) at p = 2
        x = lucid.tensor([[[1.0, 2.0]]], device=device)
        p = lucid.tensor(2.0, device=device, requires_grad=True)
        F.lp_pool1d(x, p, 2).sum().backward()
        root = 5.0**0.5
        expected = root * (-math.log(5.0) / 4.0 + 4.0 * math.log(2.0) / 10.0)
        assert p.grad is not None and p.grad.item() == pytest.approx(expected, rel=1e-5)

    def test_normalize_eps(self, device: str) -> None:
        # the norm is below eps, so the result is x / eps
        x = lucid.tensor([[3e-3, 4e-3]], device=device)
        eps = lucid.tensor(1.0, device=device, requires_grad=True)
        F.normalize(x, eps=eps).sum().backward()
        assert eps.grad is not None and eps.grad.item() == pytest.approx(-7e-3)


@pytest.mark.parametrize("device", _DEVICES)
class TestScalarsReadByTheOwner:
    """The other readings of LCD-1174: bounds, an unwritten number, a bool softplus."""

    @pytest.mark.parametrize("dtype", ["float32", "float16"])
    def test_hardtanh_in_place_bounds(self, device: str, dtype: str) -> None:
        def x() -> lucid.Tensor:
            return lucid.tensor([-2.0, 0.5, 2.0], device=device, dtype=getattr(lucid, dtype))

        assert F.hardtanh_(x(), 0j, 1.0).tolist() == [0.0, 0.5, 1.0]
        assert F.hardtanh_(x(), 1.0, -1.0).tolist() == [-1.0, -1.0, -1.0]
        with pytest.raises(RuntimeError, match="type double without overflow"):
            F.hardtanh_(x(), 1j, 1.0)
        with pytest.raises(ValueError, match="min_val"):
            F.hardtanh(x(), 1.0, -1.0, inplace=True)

    @pytest.mark.parametrize("training", [False, True])
    def test_rrelu_bounds(self, device: str, training: bool) -> None:
        x = lucid.tensor([-1.0, 1.0], device=device)
        assert F.rrelu(x, 0j, 0j, training=training).tolist() == [0.0, 1.0]
        with pytest.raises(RuntimeError, match="type double without overflow"):
            F.rrelu(x, 1j, 0.3, training=training)
        with pytest.raises(RuntimeError, match="lower bound"):
            F.rrelu_(x, 0.5, 0.3, training=training)

    @pytest.mark.parametrize("dtype", ["float32", "int8", "bool"])
    @pytest.mark.parametrize("value", [1j, 1e300])
    def test_empty_scatter_reads_nothing(self, device: str, dtype: str, value: complex) -> None:
        x = lucid.ones(3, device=device, dtype=getattr(lucid, dtype))
        empty = lucid.zeros(0, device=device, dtype=lucid.int64)
        assert x.scatter(0, empty, value).tolist() == x.tolist()
        assert x.clone().scatter_(0, empty, value, reduce="add").tolist() == x.tolist()

    def test_bool_softplus_is_refused_as_bool(self, device: str) -> None:
        with pytest.raises(NotImplementedError, match="softplus does not accept bool"):
            F.softplus(lucid.ones(2, device=device, dtype=lucid.bool))


@pytest.mark.parametrize("op", [F.leaky_relu, F.elu])
@pytest.mark.xfail(strict=True, reason="LCD-1174: the Metal kernel accepts complex64")
def test_complex_activation_is_refused_on_metal(op: Callable[..., lucid.Tensor]) -> None:
    with pytest.raises(NotImplementedError):
        op(lucid.ones(2, device="metal", dtype=lucid.complex64), 1.0)


@pytest.mark.parity
@pytest.mark.parametrize(
    "call",
    [
        lambda fw, x: fw.nn.functional.hardtanh_(x, 0j, 1.0),
        lambda fw, x: fw.nn.functional.hardtanh_(x, 1.0, -1.0),
        lambda fw, x: fw.nn.functional.rrelu(x, 0j, 0.3),
        lambda fw, x: x.scatter(0, fw.tensor([], dtype=fw.int64), 1j),
    ],
    ids=["hardtanh_complex", "hardtanh_inverted", "rrelu_complex", "scatter_empty"],
)
def test_scalar_readings_match_the_reference(ref: ModuleType, call: Call) -> None:
    got, expected = (call(fw, fw.tensor([-2.0, 0.5, 2.0])).tolist() for fw in (lucid, ref))
    assert got == pytest.approx(expected)
