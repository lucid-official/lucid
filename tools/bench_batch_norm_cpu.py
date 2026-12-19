"""Training BatchNorm on the CPU: forward, backward and both, against the reference (LCD-1140).

Each shape is timed in three phases — the forward, the backward alone (one
``autograd.grad`` over a retained graph, so nothing else is in the call), and a whole
step (forward then backward).  Lucid and the reference (when it is installed) take
turns, repeat by repeat, so whatever else the machine is doing lands on both, and the
best repeat of each is the figure to read: on a busy machine the minimum is the closest
thing to the uncontended cost.  The median is printed beside it to show how noisy the
run was; the load average at the start and the end says why.

Run it before and after a change on the same machine, saving the first run and handing
it back as the baseline of the second::

    .venv/bin/python3 tools/bench_batch_norm_cpu.py --json /tmp/bn_before.json
    # ... rebuild the engine ...
    .venv/bin/python3 tools/bench_batch_norm_cpu.py --baseline /tmp/bn_before.json

Usage::

    .venv/bin/python3 tools/bench_batch_norm_cpu.py
    .venv/bin/python3 tools/bench_batch_norm_cpu.py --repeat 50 --warmup 10
    .venv/bin/python3 tools/bench_batch_norm_cpu.py --shapes 32x64x56x56 8x256x14x14 --no-ref
"""

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.ref_framework import REF_DISPLAY_NAME, ref_module

# The shapes the CPU gap was measured at: a ResNet-50 stage at batch 32, the 112x112 stem
# output, and the 7x7 tail where a row is only 49 elements long.
DEFAULT_SHAPES = ("32x64x56x56", "16x64x112x112", "16x512x7x7")
PHASES = ("forward", "backward", "forward+backward")
EPS = 1e-5


def parse_shape(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.lower().split("x"))


class Workload:
    """One shape's operands and the three timed calls, for one framework."""

    def __init__(self, shape: tuple[int, ...], framework: str, lib: Any) -> None:
        rng = np.random.default_rng(sum(shape))
        x, seed = (rng.standard_normal(shape).astype(np.float32) for _ in range(2))
        gamma, beta = (rng.standard_normal(shape[1]).astype(np.float32) for _ in range(2))
        if framework == "lucid":
            self.x, self.gamma, self.beta = (
                lucid.tensor(a, requires_grad=True) for a in (x, gamma, beta)
            )
            self.seed: Any = lucid.tensor(seed)
            self._bn: Callable[[], Any] = lambda: F.batch_norm(
                self.x, None, None, self.gamma, self.beta, training=True, eps=EPS
            )
            self._grad: Callable[..., Any] = lambda y, **kw: lucid.autograd.grad(
                y, [self.x, self.gamma, self.beta], grad_outputs=self.seed, **kw
            )
        else:
            self.x, self.gamma, self.beta = (
                lib.tensor(a.copy(), requires_grad=True) for a in (x, gamma, beta)
            )
            self.seed = lib.tensor(seed.copy())
            self._bn = lambda: lib.nn.functional.batch_norm(
                self.x, None, None, self.gamma, self.beta, True, 0.1, EPS
            )
            self._grad = lambda y, **kw: lib.autograd.grad(
                y, [self.x, self.gamma, self.beta], self.seed, **kw
            )
        self._retained = self._bn()

    def forward(self) -> Any:
        return self._bn()

    def backward(self) -> Any:
        return self._grad(self._retained, retain_graph=True)

    def step(self) -> Any:
        return self._grad(self._bn())

    def phase(self, name: str) -> Callable[[], Any]:
        return {"forward": self.forward, "backward": self.backward, "forward+backward": self.step}[
            name
        ]


def time_ms(call: Callable[[], Any]) -> float:
    start = time.perf_counter()
    call()
    return (time.perf_counter() - start) * 1e3


def measure(
    shape: tuple[int, ...], repeat: int, warmup: int, with_ref: bool
) -> dict[str, dict[str, list[float]]]:
    """``{phase: {framework: [ms per repeat]}}``, the frameworks alternating inside a repeat."""
    lib = ref_module() if with_ref else None
    workloads = {"lucid": Workload(shape, "lucid", lucid)}
    if lib is not None:
        workloads["reference"] = Workload(shape, "reference", lib)
    out: dict[str, dict[str, list[float]]] = {}
    for phase in PHASES:
        calls = {name: w.phase(phase) for name, w in workloads.items()}
        for call in calls.values():
            for _ in range(warmup):
                call()
        samples: dict[str, list[float]] = {name: [] for name in calls}
        for _ in range(repeat):
            for name, call in calls.items():
                samples[name].append(time_ms(call))
        out[phase] = samples
    return out


def summarise(samples: list[float]) -> dict[str, float]:
    return {"best": min(samples), "median": statistics.median(samples)}


def report(
    shape_text: str,
    result: dict[str, dict[str, list[float]]],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    print(f"\n{shape_text}")
    header = f"  {'phase':<18}{'lucid best':>12}{'median':>10}"
    has_ref = any("reference" in samples for samples in result.values())
    if has_ref:
        header += f"{REF_DISPLAY_NAME + ' best':>16}{'median':>10}{'lucid/ref':>11}"
    if baseline:
        header += f"{'before best':>13}{'speedup':>9}"
    print(header)
    for phase, samples in result.items():
        ours = summarise(samples["lucid"])
        row = f"  {phase:<18}{ours['best']:>12.3f}{ours['median']:>10.3f}"
        entry: dict[str, Any] = {"lucid": ours}
        if "reference" in samples:
            theirs = summarise(samples["reference"])
            entry["reference"] = theirs
            row += f"{theirs['best']:>16.3f}{theirs['median']:>10.3f}"
            row += f"{ours['best'] / theirs['best']:>10.2f}x"
        before = baseline.get(shape_text, {}).get(phase, {}).get("lucid")
        if before:
            row += f"{before['best']:>13.3f}{before['best'] / ours['best']:>8.2f}x"
        print(row)
        summary[phase] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--shapes", nargs="+", default=list(DEFAULT_SHAPES), metavar="NxCxHxW")
    parser.add_argument("--repeat", type=int, default=30, help="timed repeats per phase")
    parser.add_argument("--warmup", type=int, default=5, help="untimed calls before them")
    parser.add_argument("--no-ref", action="store_true", help="time Lucid only")
    parser.add_argument("--json", type=Path, help="write this run's best and median here")
    parser.add_argument("--baseline", type=Path, help="a --json file to print speedups against")
    args = parser.parse_args()

    baseline: dict[str, Any] = json.loads(args.baseline.read_text()) if args.baseline else {}
    lib = None if args.no_ref else ref_module()
    print(f"lucid {lucid.__version__}, {os.cpu_count()} cores, load {os.getloadavg()[0]:.2f}")
    if lib is None and not args.no_ref:
        print(f"{REF_DISPLAY_NAME} is not installed: timing Lucid only")

    summary: dict[str, Any] = {}
    for shape_text in args.shapes:
        result = measure(parse_shape(shape_text), args.repeat, args.warmup, lib is not None)
        summary[shape_text] = report(shape_text, result, baseline)
    print(f"\nload {os.getloadavg()[0]:.2f} at the end; ms, best of {args.repeat}")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
