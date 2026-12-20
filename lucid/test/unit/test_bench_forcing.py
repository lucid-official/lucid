"""A benchmark that times lazy Metal work without forcing it measures nothing (LCD-1148).

Lucid's Metal path is lazy, and ``lucid.metal.synchronize()`` runs only the tensors that are
still alive: a timed call whose result is dropped is never computed.  ``bench_conv_pool_metal``
did that and read 0.05 ms for a ResNet convolution; ``bench_train`` forced only the forward, so
its backward and update never ran inside the clock.  Nothing here is timed.

* a static rule over every benchmark script: a function that starts a clock *and* waits on a
  device queue must also force something -- ``lucid.eval`` through the shared ``force``, a
  materialising read, or a ``sync`` that is handed the output;
* ``force`` itself, against a recorder in place of ``lucid.eval``;
* each training mode of ``bench_train`` forces the loss, then the gradients or the update;
* the step closures of ``bench_models`` and the README figure do the same, and their timers force
  what a step hands back.
"""

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
import lucid.optim as optim
from lucid.benchmarks import _core, bench_models, bench_train
from lucid.test._fixtures.devices import metal_available
from lucid.test.perf import bench_readme_figure

ROOT = Path(__file__).resolve().parents[3]
BENCH_FILES = sorted(
    [
        *(ROOT / "tools").glob("bench_*.py"),
        *(ROOT / "tools").glob("_bench_*.py"),
        *(ROOT / "lucid" / "benchmarks").glob("bench_*.py"),
        *(ROOT / "lucid" / "test" / "perf").glob("bench_*.py"),
    ]
)

TIMERS = {"perf_counter", "perf_counter_ns"}
SYNCS = {"synchronize", "sync", "sync_all"}
FORCING = {"force", "eval", "eval_gpu", "eval_tensors", "materialize", "item"}

#: Runs one ``bench_train`` step of a mode; gives back what ``force`` saw, and the model.
RunStep = Callable[[str], tuple[list[list[object]], nn.Module]]


def same(got: list[object], want: list[object]) -> bool:
    """Element-wise identity: an engine handle is the same object while something holds it."""
    return len(got) == len(want) and all(a is b for a, b in zip(got, want, strict=True))


def recorder(calls: list[list[object]]) -> Callable[..., None]:
    """A stand-in for ``force`` that notes the engine handle of every tensor it is handed."""

    def record(*outputs: object) -> None:
        calls.append([t._impl for o in outputs for t in _core._tensors_in(o)])

    return record


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def unforced_timers(source: str) -> list[str]:
    """Functions that start a clock and wait on a device queue yet force nothing.

    A ``sync`` handed an argument forces it (``side.sync(call())``); a bare ``synchronize()``
    forces nothing, which is the defect.
    """
    found: list[str] = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)]
        names = {_call_name(call) for call in calls}
        if not (names & TIMERS and names & SYNCS):
            continue
        feeds_sync = any(_call_name(c) in SYNCS and (c.args or c.keywords) for c in calls)
        if not (names & FORCING or feeds_sync):
            found.append(fn.name)
    return found


class TestStaticRule:
    def test_the_scan_finds_the_scripts(self) -> None:
        names = {path.name for path in BENCH_FILES}
        assert {
            "bench_conv_pool_metal.py",
            "_bench_timing.py",
            "bench_train.py",
            "bench_models.py",
            "bench_readme_figure.py",
        } <= names

    @pytest.mark.parametrize("path", BENCH_FILES, ids=lambda p: str(p.relative_to(ROOT)))
    def test_every_device_timer_forces_what_it_times(self, path: Path) -> None:
        assert unforced_timers(path.read_text()) == []

    def test_the_rule_catches_a_dropped_result(self) -> None:
        dropped = (
            "def time_ms(side, call):\n"
            "    side.sync()\n"
            "    start = time.perf_counter()\n"
            "    call()\n"
            "    side.sync()\n"
            "    return time.perf_counter() - start\n"
        )
        assert unforced_timers(dropped) == ["time_ms"]
        assert unforced_timers(dropped.replace("    call()\n", "    out = call()\n")) == ["time_ms"]

    @pytest.mark.parametrize(
        "forcing", ["side.sync(call())", "force(call())", "materialize(call())", "call().item()"]
    )
    def test_the_rule_accepts_a_forced_result(self, forcing: str) -> None:
        source = (
            "def time_ms(side, call):\n"
            "    side.sync()\n"
            "    start = time.perf_counter()\n"
            f"    {forcing}\n"
            "    lucid.metal.synchronize()\n"
            "    return time.perf_counter() - start\n"
        )
        assert unforced_timers(source) == []

    def test_a_cpu_timer_needs_nothing(self) -> None:
        cpu = "def run(fn):\n    start = time.perf_counter()\n    fn()\n    return start\n"
        assert unforced_timers(cpu) == []


class TestForce:
    @pytest.fixture
    def evaluated(self, monkeypatch: pytest.MonkeyPatch) -> list[list[object]]:
        """What ``lucid.eval`` was handed, one list of engine handles per call."""
        calls: list[list[object]] = []
        monkeypatch.setattr(lucid, "eval", lambda *ts: calls.append([t._impl for t in ts]))
        return calls

    @pytest.mark.skipif(not metal_available(), reason="metal unavailable")
    def test_every_metal_tensor_is_evaluated_in_one_call(
        self, evaluated: list[list[object]]
    ) -> None:
        a = lucid.ones(2, device="metal")
        b, c = a * 2, a + 1
        _core.force(a, (b, [c]), {"k": a}, 1.5, None)
        assert len(evaluated) == 1
        assert same(evaluated[0], [a._impl, b._impl, c._impl, a._impl])

    def test_values_and_cpu_tensors_cost_nothing(self, evaluated: list[list[object]]) -> None:
        _core.force(lucid.ones(2), [lucid.ones(2)], 0.5, None, ())
        _core.force()
        assert evaluated == []


class TestTrainModes:
    """What ``bench_train`` forces in each mode, recorded in place of ``force``."""

    @pytest.fixture
    def run(self, monkeypatch: pytest.MonkeyPatch) -> RunStep:
        def go(mode: str) -> tuple[list[list[object]], nn.Module]:
            forced: list[list[object]] = []
            monkeypatch.setattr(bench_train, "force", recorder(forced))
            model = bench_train._MLP()
            opt = optim.SGD(model.parameters(), lr=0.01)
            bench_train._run_step(model, opt, lucid.randn(4, 256), lucid.randint(0, 10, (4,)), mode)
            return forced, model

        return go

    def test_forward_forces_the_logits(self, run: RunStep) -> None:
        forced, _ = run("forward")
        assert [len(f) for f in forced] == [1]

    def test_forward_backward_forces_the_loss_then_every_gradient(self, run: RunStep) -> None:
        forced, model = run("forward_backward")
        grads = [p.grad._impl for p in model.parameters()]
        assert len(forced) == 2 and len(forced[0]) == 1
        assert len(grads) == 8 and same(forced[1], grads)

    def test_full_step_forces_the_loss_then_the_updated_parameters(self, run: RunStep) -> None:
        forced, model = run("full_step")
        assert len(forced) == 2 and len(forced[0]) == 1
        assert same(forced[1], [p._impl for p in model.parameters()])


class TestBenchModels:
    """``bench_models`` step closures forced only the loss, so the update never ran in the clock."""

    @pytest.fixture
    def forced(self, monkeypatch: pytest.MonkeyPatch) -> list[list[object]]:
        calls: list[list[object]] = []
        monkeypatch.setattr(bench_models, "force", recorder(calls))
        return calls

    def test_a_train_step_hands_back_the_loss_and_every_parameter(
        self, forced: list[list[object]]
    ) -> None:
        model = nn.Linear(3, 2)
        opt = optim.SGD(model.parameters(), lr=0.1)
        x, t = lucid.randn(4, 3), lucid.randn(4, 2)
        step = bench_models._train_step(model, opt, lambda: F.mse_loss(model(x), t))
        loss, *params = step()
        assert loss.shape == ()
        assert same([p._impl for p in params], [p._impl for p in model.parameters()])
        assert len(forced) == 1 and same(forced[0], [loss._impl])

    def test_the_timer_forces_every_call_it_makes(self, forced: list[list[object]]) -> None:
        out = lucid.ones(2)
        bench_models._time_tensor_fn(lambda: out, warmup=2, iters=3)
        assert len(forced) == 5 and all(same(f, [out._impl]) for f in forced)

    def test_the_decode_loop_forces_the_prompt_and_every_step(
        self, forced: list[list[object]]
    ) -> None:
        bench_models._bench_gpt2_decode("cpu", compiled=False)
        assert len(forced) == 1 + 4 + 20 and all(len(f) == 1 for f in forced)


class TestReadmeFigure:
    """The README figure's training step is one clock over forward, backward and update."""

    def test_the_step_forces_the_loss_then_the_updated_parameters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        forced: list[list[object]] = []
        monkeypatch.setattr(bench_readme_figure, "force", recorder(forced))
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
        opt = optim.Adam(model.parameters(), lr=1e-3)
        step = bench_readme_figure._lucid_step(model, opt, lucid.randn(4, 8), lucid.randn(4, 8))
        step()
        assert len(forced) == 2 and len(forced[0]) == 1
        assert same(forced[1], [p._impl for p in model.parameters()])
