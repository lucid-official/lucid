"""A write through an alias, or to a tensor that has one, in a traced forward (LCD-1269).

An alias that leaves its source's graph shares the source's bytes.  Autograd
follows a write in the graph of the tensor written only, and the recording has
one value per tensor: a compiled backward answered through the alias, or
through its source, where eager does not.  Each case compares a compiled
training step with a twin running eagerly.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid._C import engine as _C_engine
from lucid.autograd.function import Function, FunctionCtx
from lucid.test.unit.compile._helpers import COMPILE_DEVICE
from lucid.test.unit.compile.test_write_on_a_tensor_the_call_made import _metal_ok

pytestmark = [
    pytest.mark.skipif(not _metal_ok(), reason="Metal unavailable"),
    pytest.mark.filterwarnings("ignore::lucid.compile._core.fallback.CompileFallbackWarning"),
]

Tensor = lucid.Tensor


class _Same(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, a: Tensor) -> Tensor:
        return a

    @staticmethod
    def backward(ctx: FunctionCtx, g: Tensor) -> Tensor:
        return g


def _data_assigned(y: Tensor) -> Tensor:
    a = lucid.zeros(4, device=y.device)
    a.data = y
    return a


def _unrecorded_function(y: Tensor) -> Tensor:
    with lucid.no_grad():
        return _Same.apply(y)


def _buffer(y: Tensor) -> Tensor:
    # A buffer keeps the flag of what it is made of, and a leaf that asks for
    # a gradient cannot be written.
    return nn.Buffer(y).requires_grad_(False)


ALIASES: dict[str, Callable[[Tensor], Tensor]] = {
    "detach": lambda y: y.detach(),
    "data": lambda y: y.data,
    "view_dtype": lambda y: y.view(lucid.float32),
    "parameter": lambda y: nn.Parameter(y, requires_grad=False),
    "buffer": _buffer,
    "data_assigned": _data_assigned,
    "unrecorded_function": _unrecorded_function,
}

#: What is written, and whether the alias or its source is read afterwards.
WRITES: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
    "alias": lambda y, a: (a.mul_(3.0), y)[1],
    "slice_of_alias": lambda y, a: (a[0:2].zero_(), y)[1],
    "source": lambda y, a: (y.mul_(3.0), a)[1],
    "slice_of_source": lambda y, a: (y[0:2].zero_(), a)[1],
}


class _Model(nn.Module):
    def __init__(self, alias: str, write: str) -> None:
        super().__init__()
        self.alias, self.write = ALIASES[alias], WRITES[write]
        self.w = nn.Parameter(lucid.tensor([1.0, 2.0, 3.0, 4.0]))

    def forward(self, x: Tensor) -> Tensor:
        y = x * self.w
        a = self.alias(y)
        return self.write(y, a) * self.w


def _built(alias: str, write: str) -> _Model:
    return _Model(alias, write).to(COMPILE_DEVICE)


def _answers(model: nn.Module, entry: str, compiled: bool) -> list[list[float]]:
    optimizer = lucid.optim.SGD(model.parameters(), lr=0.01)
    if compiled and entry == "make_step":
        call = lucid.compile.make_step(model, lambda out: out.sum())
    elif compiled and entry == "fused_step":
        call = lucid.compile.fused_step(model, lambda out: out.sum(), optimizer)
    else:
        forward = lucid.compile(model) if compiled else model

        def call(x: Tensor) -> Tensor:
            return forward(x).sum()

    seen: list[list[float]] = []
    for i in range(3):
        x = lucid.full((4,), 2.0 + i, device=COMPILE_DEVICE)
        optimizer.zero_grad()
        loss = call(x)
        if entry != "fused_step":
            loss.backward()
            assert model.w.grad is not None
            seen.append(model.w.grad.tolist())
            optimizer.step()
        elif not compiled:
            loss.backward()
            optimizer.step()
        seen.append([float(loss.item())])
        seen.append(model.w.tolist())
    return seen


@pytest.mark.parametrize("entry", ["make_step", "fused_step", "compile"])
@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize("alias", ALIASES)
def test_a_compiled_step_answers_as_eager_does(alias: str, write: str, entry: str) -> None:
    _C_engine.compile.session_cache_clear()
    want = _answers(_built(alias, write), entry, compiled=False)
    got = _answers(_built(alias, write), entry, compiled=True)
    for have, expected in zip(got, want, strict=True):
        assert have == pytest.approx(expected, rel=1e-5)


def _detached_read(s: nn.Module, x: Tensor) -> Tensor:
    y = x * s.w
    return y * y.detach()


def _parameter_read(s: nn.Module, x: Tensor) -> Tensor:
    y = x * s.w
    return nn.Parameter(y, requires_grad=False) * s.w


def _write_with_no_alias(s: nn.Module, x: Tensor) -> Tensor:
    y = x * s.w
    y.mul_(3.0)
    return y * s.w


@pytest.mark.parametrize("body", [_detached_read, _parameter_read, _write_with_no_alias])
def test_an_alias_or_a_write_alone_stays_compiled(
    body: Callable[[nn.Module, Tensor], Tensor],
) -> None:
    _C_engine.compile.session_cache_clear()

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(lucid.tensor([1.0, 2.0, 3.0, 4.0]))

        def forward(self, x: Tensor) -> Tensor:
            return body(self, x)

    model = Model().to(COMPILE_DEVICE)
    step = lucid.compile.make_step(model, lambda out: out.sum())
    step(lucid.full((4,), 2.0, device=COMPILE_DEVICE)).backward()
    assert not step.eager_only


#: What is written after ``y.detach_()``: ``y`` itself, a view made before it,
#: a second such view, or one made after.
_TARGETS = ("base", "view", "second_view", "view_made_after")


class _DetachedBase(nn.Module):
    def __init__(self, target: str, sliced: bool, grad: bool) -> None:
        super().__init__()
        self.target, self.sliced, self.grad = target, sliced, grad
        self.w = nn.Parameter(lucid.tensor([1.0, 2.0, 3.0, 4.0]))

    def forward(self, x: Tensor) -> Tensor:
        y = x * self.w
        view, second = y.reshape(4), y[0:3]
        y.detach_()
        written = {"base": y, "view": view, "second_view": second, "view_made_after": y.reshape(4)}[
            self.target
        ]
        with lucid.set_grad_enabled(self.grad):
            if self.sliced:
                written[0:2].zero_()
            else:
                written.mul_(3.0)
        return view * self.w + y + (second * self.w[0:3]).sum()


@pytest.mark.parametrize("entry", ["make_step", "fused_step", "compile"])
@pytest.mark.parametrize("grad", [True, False], ids=["recorded", "no_grad"])
@pytest.mark.parametrize("sliced", [False, True], ids=["whole", "sliced"])
@pytest.mark.parametrize("target", _TARGETS)
def test_a_write_after_the_base_is_detached_answers_as_eager_does(
    target: str, sliced: bool, grad: bool, entry: str
) -> None:
    _C_engine.compile.session_cache_clear()

    def built() -> _DetachedBase:
        return _DetachedBase(target, sliced, grad).to(COMPILE_DEVICE)

    want = _answers(built(), entry, compiled=False)
    got = _answers(built(), entry, compiled=True)
    for have, expected in zip(got, want, strict=True):
        assert have == pytest.approx(expected, rel=1e-5)
