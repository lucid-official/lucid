"""A compiled call follows the plain values it reads from outside (LCD-1291, LCD-1300).

A compiled call runs no Python, so a number read from a global, a closure, a
container, a class, a default or an object at the trace is baked into the
executable.  Each case here reads one such value a different way, changes it
between calls, and compares with an eager twin.
"""

import dataclasses
import os
import subprocess
import sys
import types
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import pytest

import lucid
import lucid.compile as lc
import lucid.nn as nn
import lucid.optim as optim
from lucid.compile._core import fallback
from lucid.compile._entry.decode_step import compiled_decode_step
from lucid.utils.cache import StaticCache

from lucid.test.unit.compile._helpers import COMPILE_DEVICE
from lucid.test.unit.compile.test_compiled_decode import _MaskedDecoder

_VALUES = (2.0, 3.0, 5.0, 7.0)
_N = 3


def _x() -> lucid.Tensor:
    return lucid.ones(_N, device=COMPILE_DEVICE)


def _full(value: float) -> lucid.Tensor:
    return lucid.full((_N,), value, device=COMPILE_DEVICE)


# ── What is read, and how it is changed ─────────────────────────────────────

_GLOBAL = 2.0
_LIST = [2.0]
_DICT = {"k": 2.0}
_HELPED = 2.0
_TENSORS = [None]
_TENSOR = None


class _Settings:
    k = 2.0


class _Slotted:
    __slots__ = ("k",)

    def __init__(self) -> None:
        self.k = 2.0


class _Pair(NamedTuple):
    k: float


@dataclasses.dataclass(frozen=True)
class _Frozen:
    k: float


class _Scaler:
    def __init__(self) -> None:
        self.k = 2.0

    def apply(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.k

    def __call__(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.k

    @property
    def twice(self) -> float:
        return self.k * 2


def _set(name: str, value: object) -> None:
    globals()[name] = value


def _helper(x: lucid.Tensor) -> lucid.Tensor:
    return x * _HELPED


type _Case = tuple[Callable[[lucid.Tensor], lucid.Tensor], Callable[[float], None]]


def _global_number() -> _Case:
    return (lambda x: x * _GLOBAL), (lambda v: _set("_GLOBAL", v))


def _closure_number() -> _Case:
    k = 2.0

    def change(v: float) -> None:
        nonlocal k
        k = v

    return (lambda x: x * k), change


def _global_list() -> _Case:
    return (lambda x: x * _LIST[0]), (lambda v: _LIST.__setitem__(0, v))


def _global_dict() -> _Case:
    return (lambda x: x * _DICT["k"]), (lambda v: _DICT.__setitem__("k", v))


def _class_attribute() -> _Case:
    return (lambda x: x * _Settings.k), (lambda v: setattr(_Settings, "k", v))


def _helper_global() -> _Case:
    return (lambda x: _helper(x)), (lambda v: _set("_HELPED", v))


def _default() -> _Case:
    box = [2.0]

    def fn(x: lucid.Tensor, scale: list[float] = box) -> lucid.Tensor:
        return x * scale[0]

    return fn, lambda v: box.__setitem__(0, v)


def _keyword_default() -> _Case:
    def fn(x: lucid.Tensor, *, scale: float = 2.0) -> lucid.Tensor:
        return x * scale

    return fn, lambda v: setattr(fn, "__kwdefaults__", {"scale": v})


def _partial_keyword() -> _Case:
    bound = partial(lambda x, k: x * k[0], k=[2.0])
    return bound, lambda v: bound.keywords["k"].__setitem__(0, v)


def _object_attribute() -> _Case:
    cfg = types.SimpleNamespace(k=2.0)
    return (lambda x: x * cfg.k), (lambda v: setattr(cfg, "k", v))


def _nested_object() -> _Case:
    cfg = types.SimpleNamespace(inner=types.SimpleNamespace(k=2.0))
    return (lambda x: x * cfg.inner.k), (lambda v: setattr(cfg.inner, "k", v))


def _slotted_object() -> _Case:
    cfg = _Slotted()
    return (lambda x: x * cfg.k), (lambda v: setattr(cfg, "k", v))


def _named_tuple() -> _Case:
    held = [_Pair(2.0)]
    return (lambda x: x * held[0].k), (lambda v: held.__setitem__(0, _Pair(v)))


def _frozen_dataclass() -> _Case:
    cfg = _Frozen(2.0)

    def change(v: float) -> None:
        nonlocal cfg
        cfg = _Frozen(v)

    return (lambda x: x * cfg.k), change


def _method() -> _Case:
    scaler = _Scaler()
    return (lambda x: scaler.apply(x)), (lambda v: setattr(scaler, "k", v))


def _callable_object() -> _Case:
    scaler = _Scaler()
    return (lambda x: scaler(x)), (lambda v: setattr(scaler, "k", v))


def _property() -> _Case:
    scaler = _Scaler()
    return (lambda x: x * scaler.twice), (lambda v: setattr(scaler, "k", v))


def _user_module() -> _Case:
    cfg = types.ModuleType("_outer_state_cfg")
    cfg.k = 2.0  # type: ignore[attr-defined]
    sys.modules[cfg.__name__] = cfg
    return (lambda x: x * cfg.k), (lambda v: setattr(cfg, "k", v))


def _rebound_function() -> _Case:
    act = [lambda x: x * 2.0]

    def change(v: float) -> None:
        act[0] = lambda x: x * v

    return (lambda x: act[0](x)), change


def _tensor_in_list() -> _Case:
    _TENSORS[0] = _full(2.0)
    return (lambda x: x * _TENSORS[0]), (lambda v: _TENSORS.__setitem__(0, _full(v)))


def _global_tensor() -> _Case:
    _set("_TENSOR", _full(2.0))
    return (lambda x: x * _TENSOR), (lambda v: _set("_TENSOR", _full(v)))


def _tensor_on_object() -> _Case:
    cfg = types.SimpleNamespace(t=_full(2.0))
    return (lambda x: x * cfg.t), (lambda v: setattr(cfg, "t", _full(v)))


_CASES = [
    _global_number,
    _closure_number,
    _global_list,
    _global_dict,
    _class_attribute,
    _helper_global,
    _default,
    _keyword_default,
    _partial_keyword,
    _object_attribute,
    _nested_object,
    _slotted_object,
    _named_tuple,
    _frozen_dataclass,
    _method,
    _callable_object,
    _property,
    _user_module,
    _rebound_function,
    _tensor_in_list,
    _global_tensor,
    _tensor_on_object,
]


# ── How the reading code is compiled ────────────────────────────────────────


class _Reads(nn.Module):
    def __init__(self, fn: Callable[[lucid.Tensor], lucid.Tensor]) -> None:
        super().__init__()
        self.fn = fn
        self.w = nn.Parameter(lucid.ones(_N, device=COMPILE_DEVICE))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.fn(x * self.w)


class _Weighted(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(lucid.ones(_N, device=COMPILE_DEVICE))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.w


def _total(out: lucid.Tensor) -> lucid.Tensor:
    return out.sum()


def _close(got: lucid.Tensor, want: lucid.Tensor) -> None:
    assert float((got - want).abs().max().item()) < 1e-5, (got.tolist(), want.tolist())


def _twin(
    change: Callable[[float], None],
    compiled: Callable[[], lucid.Tensor],
    eager: Callable[[], lucid.Tensor],
) -> None:
    for i, value in enumerate(_VALUES):
        if i:
            change(value)
        got = compiled()
        with lucid.no_grad():
            want = eager()
        _close(got.detach(), want)


def _through_function(case: _Case) -> None:
    fn, change = case
    compiled = lc.compile(fn)
    with lucid.no_grad():
        _twin(change, lambda: compiled(_x()), lambda: fn(_x()))
    _compiled(compiled.cache_info())


def _through_module(case: _Case) -> None:
    fn, change = case
    model = _Reads(fn)
    compiled = lc.compile(model)
    with lucid.no_grad():
        _twin(change, lambda: compiled(_x()), lambda: model(_x()))
    _compiled(compiled.cache_info())


def _compiled(info: dict[str, object]) -> None:
    """The calls ran compiled: a twin that only compared eager runs proves nothing."""
    assert info["entries"] and not info["eager_only"], info


def _through_make_step(case: _Case, **kwargs: int) -> None:
    fn, change = case
    model = nn.Sequential(_Reads(fn), _Reads(fn)) if kwargs else _Reads(fn)
    step = lc.make_step(model, _total, **kwargs)
    _twin(change, lambda: step(_x()), lambda: _total(model(_x())))
    caches = step.cache if kwargs else [step.cache]  # type: ignore[attr-defined]
    assert all(caches) and not list(step.eager_only.snapshot())  # type: ignore[attr-defined]


def _through_segments(case: _Case) -> None:
    _through_make_step(case, segments=2)


def _through_fused_step(case: _Case) -> None:
    fn, change = case
    model = _Reads(fn)
    step = lc.fused_step(model, _total, optim.SGD(model.parameters(), lr=0.0))
    _twin(change, lambda: step(_x()), lambda: _total(model(_x())))
    _compiled(step.cache_info())


def _through_loss_of_make_step(case: _Case) -> None:
    fn, change = case
    model = _Weighted()
    step = lc.make_step(model, lambda out: fn(out).sum())
    _twin(change, lambda: step(_x()), lambda: fn(model(_x())).sum())
    assert step.cache and not list(step.eager_only.snapshot())  # type: ignore[attr-defined]


def _through_loss_of_fused_step(case: _Case) -> None:
    fn, change = case
    model = _Weighted()
    step = lc.fused_step(model, lambda out: fn(out).sum(), optim.SGD(model.parameters(), lr=0.0))
    _twin(change, lambda: step(_x()), lambda: fn(model(_x())).sum())
    _compiled(step.cache_info())


def _through_decode_step(case: _Case) -> None:
    fn, change = case
    lucid.manual_seed(0)
    model = _MaskedDecoder().to(COMPILE_DEVICE).eval()
    caches = [StaticCache(8), StaticCache(8)]
    pos = [0, 0]

    def forward(cache: StaticCache) -> Callable[..., lucid.Tensor]:
        return lambda h, cp: fn(model(h, cache, cp)[..., :_N])

    steps = [compiled_decode_step(forward(caches[0]), caches[0]), forward(caches[1])]

    def run(which: int) -> lucid.Tensor:
        h = lucid.ones(1, 1, 8, device=COMPILE_DEVICE) * (0.1 * (pos[which] + 1))
        cp = lucid.tensor([pos[which]], device=COMPILE_DEVICE).long()
        pos[which] += 1
        return steps[which](h, cp)

    with lucid.no_grad():
        run(0), run(1)  # the prefill, which fills the buffers eagerly
        _twin(change, lambda: run(0), lambda: run(1))
    assert steps[0].cache  # type: ignore[attr-defined]


_ENTRIES = [
    _through_function,
    _through_module,
    _through_make_step,
    _through_segments,
    _through_fused_step,
    _through_loss_of_make_step,
    _through_loss_of_fused_step,
    _through_decode_step,
]


@pytest.mark.parametrize("entry", _ENTRIES, ids=lambda f: f.__name__.removeprefix("_through_"))
@pytest.mark.parametrize("case", _CASES, ids=lambda f: f.__name__.removeprefix("_"))
def test_a_changed_outside_value_is_followed(
    case: Callable[[], _Case], entry: Callable[[_Case], None]
) -> None:
    entry(case())


class _ReadsGlobal(_Weighted):
    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.w * _GLOBAL


class _ReadsClassAttribute(_Weighted):
    scale = 2.0

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.w * self.scale


class _ReadsObject(_Weighted):
    def __init__(self) -> None:
        super().__init__()
        self.cfg = types.SimpleNamespace(k=2.0)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * self.w * self.cfg.k


class _ReadsThroughMethod(_Weighted):
    def scaled(self, x: lucid.Tensor) -> lucid.Tensor:
        return x * _GLOBAL

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.scaled(x) * self.w


class _OverridesALibraryForward(nn.Linear):
    """Only the hook the library forward calls is the user's."""

    def __init__(self) -> None:
        super().__init__(_N, _N, device=COMPILE_DEVICE)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return super().forward(x) * _GLOBAL


@pytest.mark.parametrize(
    ("cls", "change"),
    [
        (_ReadsGlobal, lambda m, v: _set("_GLOBAL", v)),
        (_ReadsClassAttribute, lambda m, v: setattr(type(m), "scale", v)),
        (_ReadsObject, lambda m, v: setattr(m.cfg, "k", v)),
        (_ReadsThroughMethod, lambda m, v: _set("_GLOBAL", v)),
        (_OverridesALibraryForward, lambda m, v: _set("_GLOBAL", v)),
    ],
    ids=["global", "class_attribute", "object", "method", "library_base"],
)
@pytest.mark.parametrize("child", [False, True], ids=["itself", "child"])
def test_a_forward_reading_outside_its_module_is_followed(
    cls: type[nn.Module], change: Callable[[nn.Module, float], None], child: bool
) -> None:
    _set("_GLOBAL", 2.0)
    _ReadsClassAttribute.scale = 2.0
    inner = cls().to(COMPILE_DEVICE)
    model = nn.Sequential(inner) if child else inner
    compiled = lc.compile(model)
    with lucid.no_grad():
        _twin(lambda v: change(inner, v), lambda: compiled(_x()), lambda: model(_x()))


def test_a_loss_tensor_read_from_a_global_is_the_current_one() -> None:
    _set("_TENSOR", _full(1.0))
    model = _Weighted()
    steps = [
        lc.make_step(model, lambda out: (out * _TENSOR).sum()),
        lc.fused_step(
            model, lambda out: (out * _TENSOR).sum(), optim.SGD(model.parameters(), lr=0.0)
        ),
    ]
    for value in _VALUES:
        _set("_TENSOR", _full(value))
        for step in steps:
            assert float(step(_x()).item()) == pytest.approx(_N * value)


def test_a_loss_module_attribute_is_followed() -> None:
    class Loss(nn.Module):
        scale = 1.0

        def __init__(self) -> None:
            super().__init__()
            self.weight = 2.0

        def forward(self, out: lucid.Tensor) -> lucid.Tensor:
            return out.sum() * self.weight * self.scale

    model, loss = _Weighted(), Loss()
    step = lc.make_step(model, loss)
    for value in _VALUES:
        loss.weight = value
        assert float(step(_x()).item()) == pytest.approx(_N * value)
        loss.scale = value
        assert float(step(_x()).item()) == pytest.approx(_N * value * value)
        loss.scale = 1.0


# ── What does not trace again ───────────────────────────────────────────────


def _traces(compiled: object) -> int:
    return int(compiled.cache_info()["entries"])  # type: ignore[attr-defined]


def test_unchanged_values_keep_one_trace() -> None:
    fn, _ = _object_attribute()
    compiled = lc.compile(fn)
    with lucid.no_grad():
        for _i in range(10):
            compiled(_x())
    assert _traces(compiled) == 1


def test_an_outside_counter_the_code_does_not_name_keeps_one_trace() -> None:
    state = types.SimpleNamespace(k=2.0, steps=0)
    compiled = lc.compile(lambda x: x * state.k)
    with lucid.no_grad():
        for _i in range(10):
            _set("_HELPED", state.steps)
            state.steps += 1
            assert compiled(_x()).tolist() == [2.0] * _N
    assert _traces(compiled) == 1


def test_a_module_reading_constant_globals_keeps_one_trace() -> None:
    class Block(_Weighted):
        def forward(self, x: lucid.Tensor) -> lucid.Tensor:
            y = nn.functional.relu(x * self.w + _GLOBAL)
            return y * lucid.ones_like(y) * _Settings.k

    _set("_GLOBAL", 2.0)
    _Settings.k = 2.0
    compiled = lc.compile(nn.Sequential(Block(), Block()))
    with lucid.no_grad():
        for _i in range(5):
            compiled(_x())
    assert _traces(compiled) == 1


def test_an_executable_of_another_constant_is_not_reused() -> None:
    with lucid.no_grad():
        for value in _VALUES:
            _set("_GLOBAL", value)
            assert lc.compile(lambda x: x * _GLOBAL)(_x()).tolist() == [value] * _N


_CACHED_PROCESS = """
import sys, lucid, lucid.compile as lc
K = float(sys.argv[1])
x = lucid.ones(3, device=sys.argv[2])
with lucid.no_grad():
    print(lc.compile(lambda x: x * K)(x).tolist())
"""


def test_the_disk_cache_does_not_hand_another_constant(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "LUCID_COMPILE_DISK_CACHE": "1",
        "LUCID_COMPILE_DISK_CACHE_DIR": str(tmp_path),
    }
    for value in _VALUES[:2]:
        run = subprocess.run(
            [sys.executable, "-c", _CACHED_PROCESS, str(value), COMPILE_DEVICE],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert run.stdout.strip() == str([value] * 3)
    assert list(tmp_path.iterdir()), "nothing was written to the disk cache"


# ── Values the call writes ──────────────────────────────────────────────────

_COUNT = 0
_SEEN: list[int] = []


class _Stats:
    calls = 0


def _count_in_a_global(x: lucid.Tensor) -> lucid.Tensor:
    global _COUNT
    _COUNT += 1
    return x * _COUNT


def _count_in_a_class(x: lucid.Tensor) -> lucid.Tensor:
    _Stats.calls += 1
    return x * _Stats.calls


def _count_in_an_object() -> Callable[[lucid.Tensor], lucid.Tensor]:
    state = types.SimpleNamespace(calls=0)

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        state.calls += 1
        return x * state.calls

    return fn


def _append_to_a_list(x: lucid.Tensor) -> lucid.Tensor:
    _SEEN.append(len(_SEEN))
    return x * len(_SEEN)


def _reset() -> None:
    _set("_COUNT", 0)
    _Stats.calls = 0
    _SEEN.clear()


def _built(
    entry: str, fn: Callable[[lucid.Tensor], lucid.Tensor], compiled: bool
) -> Callable[[], lucid.Tensor]:
    """A call of ``fn`` through ``entry``, or its eager twin."""
    lucid.manual_seed(0)
    if entry == "function":
        run = lc.compile(fn) if compiled else fn
        return lambda: run(_x())
    if entry == "module":
        model = _Reads(fn)
        wrapped = lc.compile(model) if compiled else model
        return lambda: wrapped(_x())
    model = nn.Sequential(_Reads(fn), _Weighted()) if entry == "segments" else _Reads(fn)
    if not compiled:
        return lambda: _total(model(_x()))
    if entry == "make_step":
        step = lc.make_step(model, _total)
    elif entry == "segments":
        step = lc.make_step(model, _total, segments=2)
    else:
        step = lc.fused_step(model, _total, optim.SGD(model.parameters(), lr=0.0))
    return lambda: step(_x())


@pytest.mark.parametrize("entry", ["function", "module", "make_step", "segments", "fused_step"])
@pytest.mark.parametrize(
    "make",
    [
        lambda: _count_in_a_global,
        lambda: _count_in_a_class,
        _count_in_an_object,
        lambda: _append_to_a_list,
    ],
    ids=["global", "class_attribute", "object", "list"],
)
def test_a_value_the_call_writes_is_written_once_per_call(
    entry: str, make: Callable[[], Callable[[lucid.Tensor], lucid.Tensor]]
) -> None:
    results = []
    with lucid.no_grad() if entry in ("function", "module") else lucid.enable_grad():
        for compiled in (True, False):
            _reset()
            call = _built(entry, make(), compiled)
            results.append([call().tolist() for _ in range(4)])
    assert results[0] == results[1]


@pytest.mark.parametrize("compiled_entry", ["function", "make_step", "segments"])
def test_a_counter_ends_at_the_number_of_calls(compiled_entry: str) -> None:
    _reset()
    call = _built(compiled_entry, _count_in_a_global, True)
    with lucid.no_grad() if compiled_entry == "function" else lucid.enable_grad():
        for _i in range(4):
            out = call()
            if compiled_entry != "function":
                out.backward()
    assert _COUNT == 4


def test_a_decode_step_writes_a_counter_once_per_call() -> None:
    _reset()
    model = _MaskedDecoder().to(COMPILE_DEVICE).eval()
    cache = StaticCache(8)
    step = compiled_decode_step(lambda h, cp: _count_in_a_global(model(h, cache, cp)), cache)
    with lucid.no_grad():
        for pos in range(4):
            h = lucid.ones(1, 1, 8, device=COMPILE_DEVICE)
            step(h, lucid.tensor([pos], device=COMPILE_DEVICE).long())
            assert _COUNT == pos + 1


def test_a_value_changed_every_call_stops_compiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fallback, "_NOTICED", set())
    fn, change = _global_number()
    compiled = lc.compile(fn)
    with lucid.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for value in range(20):
            change(float(value))
            assert compiled(_x()).tolist() == [float(value)] * _N
        change(0.0)
        assert compiled(_x()).tolist() == [0.0] * _N
    assert _traces(compiled) == 8
    over = [w for w in caught if "keeps changing" in str(w.message)]
    assert len(over) == 1
    assert "global '_GLOBAL'" in str(over[0].message)


def test_a_memo_written_once_compiles() -> None:
    memo: dict[str, object] = {}

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        if "k" not in memo:
            memo["k"] = 3.0
            memo["t"] = lucid.full((_N,), 2.0, device=COMPILE_DEVICE)
        return x * memo["k"] * memo["t"]  # type: ignore[operator]

    compiled = lc.compile(fn)
    with lucid.no_grad():
        for _i in range(5):
            assert compiled(_x()).tolist() == [6.0] * _N
            if _i == 2:
                assert _traces(compiled) == 1
    assert _traces(compiled) == 1


def test_a_refused_trace_puts_its_writes_back() -> None:
    """A trace refused for another reason runs eagerly, which writes once."""
    _reset()

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        _SEEN.append(len(_SEEN))
        return x * float(x.sum().item())

    compiled = lc.compile(fn)
    with lucid.no_grad():
        for calls in range(1, 4):
            compiled(_x())
            assert len(_SEEN) == calls


def test_a_loss_that_records_its_calls_records_each_once() -> None:
    history: list[int] = []

    def loss(out: lucid.Tensor) -> lucid.Tensor:
        history.append(len(history))
        return out.sum()

    model = _Weighted()
    step = lc.make_step(model, loss)
    for calls in range(1, 5):
        step(_x()).backward()
        assert len(history) == calls


def test_a_function_given_to_a_library_module_is_followed() -> None:
    _set("_GLOBAL", 2.0)
    lucid.manual_seed(0)
    model = nn.TransformerEncoderLayer(
        8, 2, 16, dropout=0.0, activation=lambda x: x * _GLOBAL, batch_first=True
    )
    model = model.to(COMPILE_DEVICE).eval()
    compiled = lc.compile(model)
    x = lucid.ones(1, 3, 8, device=COMPILE_DEVICE)
    with lucid.no_grad():
        _twin(lambda v: _set("_GLOBAL", v), lambda: compiled(x), lambda: model(x))
    _compiled(compiled.cache_info())


def test_a_table_built_in_a_list_inside_a_tuple_stays_compiled() -> None:
    """A tensor a first run builds is no written value, however deep it is put."""
    slots: tuple[list[lucid.Tensor]] = ([],)

    def fn(x: lucid.Tensor) -> lucid.Tensor:
        if not slots[0]:
            slots[0].append(lucid.full((_N,), 2.0, device=COMPILE_DEVICE))
        return x * slots[0][0]

    compiled = lc.compile(fn)
    with lucid.no_grad():
        for _ in range(4):
            assert compiled(_x()).tolist() == [2.0] * _N
    info = compiled.cache_info()
    assert info["entries"] == 1 and not info["eager_only"]
