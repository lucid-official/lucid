"""What is read from outside is followed wherever the reading code is (LCD-1291).

``test_outer_state`` changes values read by plain functions.  Here they are read
by a base class, an operator method or a lookup made at run time, and by a loss
module, and each is checked through every entry point against eager.  The
wrapper's own records are bounded, and each wrapper says why it went eager.
"""

import array
import collections
import contextvars
import gc
import os
import sys
import threading
import time
import types
import warnings
import weakref
from collections.abc import Callable

import pytest

import lucid
import lucid.compile as lc
import lucid.nn as nn
import lucid.optim as optim
from lucid.compile._core import recorder

from lucid.test.unit.compile.test_outer_state import (
    _ENTRIES,
    _VALUES,
    _Case,
    _close,
    _full,
    _set,
    _total,
    _traces,
    _twin,
    _Weighted,
    _x,
)
from lucid.test.unit.compile._helpers import COMPILE_DEVICE

_BASE = 2.0
_NAMED = 2.0
_APPENDED: list[int] = []


class _Parent:
    def scale(self) -> float:
        return _BASE


class _Child(_Parent):
    def scale(self) -> float:
        return super().scale()


class _Indexed:
    def __init__(self) -> None:
        self.table = {"a": 2.0}

    def __getitem__(self, key: str) -> float:
        return self.table[key]


class _Numeric:
    def __init__(self) -> None:
        self.k = 2.0

    def __float__(self) -> float:
        return float(self.k)


class _Iterated:
    def __init__(self) -> None:
        self.k = 2.0

    def __iter__(self) -> object:
        yield self.k


class _Named:
    def __init__(self) -> None:
        self.k = 2.0
        self.which = "k"


def _base_class() -> _Case:
    _set("_BASE", 2.0)
    child = _Child()

    def change(v: float) -> None:
        globals()["_BASE"] = v

    return (lambda x: x * child.scale()), change


def _getitem_method() -> _Case:
    cfg = _Indexed()
    return (lambda x: x * cfg["a"]), (lambda v: cfg.table.__setitem__("a", v))


def _float_method() -> _Case:
    cfg = _Numeric()
    return (lambda x: x * float(cfg)), (lambda v: setattr(cfg, "k", v))


def _iter_method() -> _Case:
    cfg = _Iterated()

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        for k in cfg:
            x = x * k
        return x

    return fn, (lambda v: setattr(cfg, "k", v))


def _getattr_literal() -> _Case:
    cfg = _Named()
    return (lambda x: x * getattr(cfg, "k")), (lambda v: setattr(cfg, "k", v))  # noqa: B009


def _getattr_computed() -> _Case:
    cfg = _Named()
    return (lambda x: x * getattr(cfg, cfg.which)), (lambda v: setattr(cfg, "k", v))


def _computed_index() -> _Case:
    table = [1.0, 2.0]
    at = [1]
    return (lambda x: x * table[at[0]]), (lambda v: table.__setitem__(1, v))


def _vars_of() -> _Case:
    cfg = _Named()
    return (lambda x: x * vars(cfg)["k"]), (lambda v: setattr(cfg, "k", v))


def _local_import() -> _Case:
    cfg = types.ModuleType("_outer_places_cfg")
    cfg.k = 2.0  # type: ignore[attr-defined]
    sys.modules[cfg.__name__] = cfg

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        from _outer_places_cfg import k  # type: ignore[import-not-found]

        return x * k

    return fn, (lambda v: setattr(cfg, "k", v))


def _deque_item() -> _Case:
    held = collections.deque([2.0])
    return (lambda x: x * held[0]), (lambda v: held.__setitem__(0, v))


def _array_item() -> _Case:
    held = array.array("d", [2.0])
    return (lambda x: x * held[0]), (lambda v: held.__setitem__(0, v))


def _environment() -> _Case:
    os.environ["_LUCID_TEST_SCALE"] = "2.0"

    def change(v: float) -> None:
        os.environ["_LUCID_TEST_SCALE"] = str(v)

    return (lambda x: x * float(os.environ["_LUCID_TEST_SCALE"])), change


def _context_variable() -> _Case:
    held: contextvars.ContextVar[float] = contextvars.ContextVar("held")
    held.set(2.0)

    def change(v: float) -> None:
        held.set(v)

    return (lambda x: x * held.get()), change


def _thread_local() -> _Case:
    held = threading.local()
    held.k = 2.0
    return (lambda x: x * held.k), (lambda v: setattr(held, "k", v))


def _on_a_thread_of_the_call() -> _Case:
    cfg = _Named()

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        found: list[float] = []
        worker = threading.Thread(target=lambda: found.append(cfg.k))
        worker.start()
        worker.join()
        return x * found[0]

    return fn, (lambda v: setattr(cfg, "k", v))


_PLACES = [
    _base_class,
    _getitem_method,
    _float_method,
    _iter_method,
    _getattr_literal,
    _getattr_computed,
    _computed_index,
    _vars_of,
    _local_import,
    _deque_item,
    _array_item,
    _environment,
    _context_variable,
    _thread_local,
]


@pytest.mark.parametrize("entry", _ENTRIES, ids=lambda f: f.__name__.removeprefix("_through_"))
@pytest.mark.parametrize("case", _PLACES, ids=lambda f: f.__name__.removeprefix("_"))
def test_a_value_read_anywhere_is_followed(
    case: Callable[[], _Case], entry: Callable[[_Case], None]
) -> None:
    entry(case())


def test_a_value_read_on_a_thread_the_call_starts_is_followed() -> None:
    fn, change = _on_a_thread_of_the_call()
    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _twin(change, lambda: compiled(_x()), lambda: fn(_x()))


# ── Modules: base classes, children and library children ────────────────────


class _BaseModule(_Weighted):
    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.w * _BASE


class _ChildModule(_BaseModule):
    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return super().forward(x)


class _Replaced(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.value


def _set_base(value: float) -> None:
    globals()["_BASE"] = value


def _super_of_a_module() -> tuple[nn.Module, Callable[[float], None]]:
    _set_base(2.0)
    return _ChildModule(), _set_base


def _child_of_a_sequential() -> tuple[nn.Module, Callable[[float], None]]:
    _set_base(2.0)
    return nn.Sequential(_ChildModule()), _set_base


def _sequential_child_replaced() -> tuple[nn.Module, Callable[[float], None]]:
    model = nn.Sequential(nn.Sequential(_Replaced(2.0)))

    def change(v: float) -> None:
        model[0]._modules["0"] = _Replaced(v)

    return model, change


def _global_dropout() -> tuple[nn.Module, Callable[[float], None]]:
    drop = nn.Dropout(0.0)

    class Reads(nn.Module):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            return drop(x) * drop.p + x

    def change(v: float) -> None:
        drop.p = 0.0 if v < 4 else 1.0

    return Reads(), change


@pytest.mark.parametrize(
    "build",
    [_super_of_a_module, _child_of_a_sequential, _sequential_child_replaced, _global_dropout],
    ids=lambda f: f.__name__.removeprefix("_"),
)
def test_a_module_is_followed(
    build: Callable[[], tuple[nn.Module, Callable[[float], None]]],
) -> None:
    model, change = build()
    model = model.to(COMPILE_DEVICE).eval()
    compiled = lc.compile(model)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _twin(change, lambda: compiled(_x()), lambda: model(_x()))


# ── Loss modules ────────────────────────────────────────────────────────────


class _Criterion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = 1.0
        self.register_buffer("target", _full(0.0))
        self.scale = nn.Parameter(_full(1.0), requires_grad=False)

    def forward(self, out: lucid.Tensor) -> lucid.Tensor:
        return ((out - self.target) * self.scale).sum() * self.weight


def _loss_attribute(m: _Criterion, v: float) -> None:
    m.weight = v


def _loss_buffer(m: _Criterion, v: float) -> None:
    m.target = _full(v)


def _loss_parameter(m: _Criterion, v: float) -> None:
    m.scale = nn.Parameter(_full(v), requires_grad=False)


def _loss_assigned(m: _Criterion, v: float) -> None:
    m.load_state_dict({"target": _full(v), "scale": _full(1.0)}, assign=True)


_LOSS_CHANGES = [_loss_attribute, _loss_buffer, _loss_parameter, _loss_assigned]


@pytest.mark.parametrize("fused", [False, True], ids=["make_step", "fused_step"])
@pytest.mark.parametrize("global_module", [False, True], ids=["loss_fn_is", "loss_fn_calls"])
@pytest.mark.parametrize("change", _LOSS_CHANGES, ids=lambda f: f.__name__.removeprefix("_loss_"))
def test_a_loss_module_is_followed(
    change: Callable[[_Criterion, float], None], global_module: bool, fused: bool
) -> None:
    criterion = _Criterion()

    def calls(out: lucid.Tensor) -> lucid.Tensor:
        return criterion(out)

    loss: Callable[[lucid.Tensor], lucid.Tensor] = calls if global_module else criterion
    model = _Weighted()
    if fused:
        step = lc.fused_step(model, loss, optim.SGD(model.parameters(), lr=0.0))
    else:
        step = lc.make_step(model, loss)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _twin(
            lambda v: change(criterion, v),
            lambda: step(_x()),
            lambda: criterion(model(_x())),
        )


# ── Bounded records, and a warning for each wrapper ─────────────────────────


def _warned(run: Callable[[], object]) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in caught]


def test_each_wrapper_says_why_it_went_eager() -> None:
    long = list(range(200))

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x * sum(long)

    with lucid.no_grad():
        for _ in range(3):
            compiled = lc.compile(fn)
            told = _warned(lambda: [compiled(_x()) for _ in range(5)])
            assert len(told) == 1 and "cannot be keyed" in told[0], told
            assert "closure cell 'long'" in told[0]
            assert _traces(compiled) <= 1


def test_an_eager_wrapper_stores_nothing_more() -> None:
    history = list(range(100))

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x * len(sorted(history))

    compiled = lc.compile(fn)
    state = compiled._param_fp._outer  # type: ignore[attr-defined]
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(2000):
            history.append(i)
            assert float(compiled(_x())[0].item()) == len(history)
    assert not state._chains and not state._seen and len(state._tokens) <= 2


@pytest.mark.parametrize("read", ["len", "last"])
def test_a_growing_list_that_is_read_compiles_a_bounded_number_of_times(read: str) -> None:
    history = [1.0]

    def by_len(x: lucid.Tensor) -> lucid.Tensor:
        return x * len(history)

    def by_last(x: lucid.Tensor) -> lucid.Tensor:
        return x * history[-1]

    fn = by_len if read == "len" else by_last
    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(500):
            history.append(float(i))
            assert compiled(_x()).tolist() == fn(_x()).tolist()
    state = compiled._param_fp._outer  # type: ignore[attr-defined]
    assert _traces(compiled) <= 8 and len(state._seen) <= 8 and len(state._tokens) <= 2


def test_a_list_only_appended_to_outside_costs_nothing() -> None:
    _APPENDED.clear()

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        return x * 2

    compiled = lc.compile(fn)
    with lucid.no_grad():
        for i in range(200):
            _APPENDED.append(i)
            compiled(_x())
    assert _traces(compiled) == 1 and not compiled.cache_info()["eager_only"]


class _Blob:
    def __init__(self) -> None:
        self.weight = [_full(1.0)]
        self.k = 1.0


@pytest.mark.parametrize("compiles", [True, False], ids=["compiled", "eager"])
def test_what_was_replaced_outside_is_freed(compiles: bool) -> None:
    holder = [_Blob()]
    state = list(range(100))

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        kept = x * holder[0].weight[0] * holder[0].k
        return kept if compiles else kept * len(sorted(state))

    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled(_x())
        compiled(_x())
        old, weight = weakref.ref(holder[0]), weakref.ref(holder[0].weight[0])
        holder[0] = _Blob()
        compiled(_x())
        compiled(_x())
    gc.collect()
    assert old() is None and weight() is None


@pytest.mark.parametrize("profiler", [False, True], ids=["setprofile", "no_way"])
def test_with_no_tool_id_free_the_reads_are_still_seen_or_said(
    profiler: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken = recorder._RECORDER._tool
    monkeypatch.setattr(recorder, "_IDS", ())
    monkeypatch.setattr(recorder._RECORDER, "_tool", None)
    previous = sys.getprofile()
    if profiler:
        sys.setprofile(lambda *a: None)
    try:
        cfg = _Named()

        def fn(x: lucid.Tensor) -> lucid.Tensor:
            return x * cfg.k

        compiled = lc.compile(fn)
        with lucid.no_grad():
            told = _warned(
                lambda: _twin(
                    lambda v: setattr(cfg, "k", v), lambda: compiled(_x()), lambda: fn(_x())
                )
            )
    finally:
        sys.setprofile(previous)
        recorder._RECORDER._tool = taken
    if profiler:
        assert len(told) == 1 and "tool ids" in told[0] and not _traces(compiled), told
    else:
        assert not told and _traces(compiled) == len(_VALUES), told


def test_a_module_that_reads_nothing_is_keyed_by_nothing() -> None:
    model = nn.Sequential(nn.Linear(3, 3), nn.ReLU()).to(COMPILE_DEVICE).eval()
    compiled = lc.compile(model)
    with lucid.no_grad():
        for _ in range(3):
            _close(compiled(_x()), model(_x()))
    assert compiled._param_fp._outer._keyed == ()  # type: ignore[attr-defined]
    assert _total(_x()).item() == 3.0


def _scaled_by_a_cell(value: list[float]) -> Callable[[lucid.Tensor], lucid.Tensor]:
    def scaled(x: lucid.Tensor) -> lucid.Tensor:
        return x * value[0]

    return scaled


def test_another_function_of_the_same_factory_is_not_followed() -> None:
    mine, other = [2.0], [3.0]
    fn, twin = _scaled_by_a_cell(mine), _scaled_by_a_cell(other)
    compiled = lc.compile(fn)
    with lucid.no_grad():
        for i in range(4):
            other[0] = float(i)
            _close(twin(_x()), _x() * other[0])
            _close(compiled(_x()), fn(_x()))
    assert _traces(compiled) == 1


def test_a_stash_read_by_a_later_segment_is_refused_a_bounded_number_of_times() -> None:
    box: dict[str, lucid.Tensor] = {}

    class Store(nn.Module):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            box["v"] = x
            return x

    class Read(nn.Module):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            return x + box["v"]

    model = nn.Sequential(nn.Linear(3, 3), Store(), nn.Linear(3, 3), Read())
    model.to(COMPILE_DEVICE)
    step = lc.make_step(model, lambda y: (y * y).mean(), segments=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(12):
            x = _x() * (i + 1)
            want = (model(x) ** 2).mean()
            _close(step(x), want)
    assert len(step.eager_only) <= 2  # type: ignore[attr-defined]


class _Timer:
    def __init__(self) -> None:
        self.ticks = 0.0

    def tick(self) -> None:
        self.ticks = time.monotonic()


def test_a_value_the_code_only_assigns_keeps_it_compiled() -> None:
    timer = _Timer()

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        timer.tick()
        return x * 2.0

    compiled = lc.compile(fn)
    with lucid.no_grad():
        told = _warned(lambda: [_close(compiled(_x()), _x() * 2.0) for _ in range(4)])
    assert not told and _traces(compiled) == 1, told
    assert not compiled.cache_info()["eager_only"]  # type: ignore[attr-defined]
