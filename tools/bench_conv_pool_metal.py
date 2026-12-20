"""Metal convolution weight gradient and pooling backward, layer by layer and in a step (LCD-1141).

Three sections, each timed on Metal against the reference framework on its own GPU backend
(on the CPU when that is not available):

``conv``   the ResNet-18 convolutions at ``--batch``: the forward and the weight gradient
           (one ``autograd.grad`` over a retained graph, so nothing else is in the call).
           The weight gradient was an MLX convolution whose "kernel" is the whole output
           map, a few threadgroups each running a very long serial loop; it is now one
           matrix product over an im2col view where that wins.
``pool``   a pooling layer's forward and backward at the stem's size (3x3 window, stride 2,
           padding 1 over 64 channels of 112x112).  The max-pool backward scattered with
           atomics; it now gathers (LCD-1141).  The forward reduced a window tensor it
           had to materialise, and built the index of each maximum from it as a chain of
           selects; it is now one kernel per op (LCD-1161).  The forward is timed with the
           graph's other pending arrays, the saved indices included, as a training step runs it.
``step``   a whole ResNet-18 training step -- forward, cross-entropy, backward, SGD -- at
           224x224, 10 classes.  Both sides run the same architecture.

Every timed call's output is forced (``lucid.eval``) and then the device is synchronised.
Synchronising alone is not enough: it runs only the Lucid tensors still alive, so a call
whose result was dropped timed nothing but graph building and read 0.05 ms (LCD-1148).
The two frameworks take turns repeat by repeat, so whatever else the machine is doing
lands on both.  The best repeat of each is the figure to read:
on a busy machine the minimum is the closest thing to the uncontended cost.  The median is
printed beside it to show how noisy the run was; the load average at the start and the end
says why.

Run it before and after a change on the same machine, saving the first run and handing it
back as the baseline of the second::

    .venv/bin/python3 tools/bench_conv_pool_metal.py --json /tmp/conv_pool_before.json
    # ... rebuild the engine ...
    .venv/bin/python3 tools/bench_conv_pool_metal.py --baseline /tmp/conv_pool_before.json

Usage::

    .venv/bin/python3 tools/bench_conv_pool_metal.py
    .venv/bin/python3 tools/bench_conv_pool_metal.py --sections conv pool --repeat 50
    .venv/bin/python3 tools/bench_conv_pool_metal.py --sections step --step-repeat 20
    .venv/bin/python3 tools/bench_conv_pool_metal.py --layers stem down1x1 --no-ref
"""

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import lucid
import lucid.models as M
import lucid.nn as nn
import lucid.nn.functional as F
import lucid.optim as optim
from lucid.benchmarks._core import force
from lucid.test._fixtures.ref_framework import REF_DISPLAY_NAME, ref_module

SECTIONS = ("conv", "pool", "step")


@dataclass(frozen=True)
class ConvLayer:
    """One ResNet-18 convolution at a 224x224 input."""

    name: str
    cin: int
    cout: int
    kernel: int
    stride: int
    pad: int
    size: int  # input height and width


RESNET18_CONVS = (
    ConvLayer("stem", 3, 64, 7, 2, 3, 224),
    ConvLayer("l1.conv", 64, 64, 3, 1, 1, 56),
    ConvLayer("l2.down3x3", 64, 128, 3, 2, 1, 56),
    ConvLayer("l2.down1x1", 64, 128, 1, 2, 0, 56),
    ConvLayer("l2.conv", 128, 128, 3, 1, 1, 28),
    ConvLayer("l3.down3x3", 128, 256, 3, 2, 1, 28),
    ConvLayer("l3.down1x1", 128, 256, 1, 2, 0, 28),
    ConvLayer("l3.conv", 256, 256, 3, 1, 1, 14),
    ConvLayer("l4.down3x3", 256, 512, 3, 2, 1, 14),
    ConvLayer("l4.down1x1", 256, 512, 1, 2, 0, 14),
    ConvLayer("l4.conv", 512, 512, 3, 1, 1, 7),
)


@dataclass(frozen=True)
class PoolLayer:
    name: str
    kind: str  # "max" or "avg"
    channels: int
    size: int
    kernel: int
    stride: int
    pad: int


POOLS = (
    PoolLayer("stem.maxpool", "max", 64, 112, 3, 2, 1),
    PoolLayer("stem.avgpool", "avg", 64, 112, 3, 2, 1),
    PoolLayer("tiling.maxpool", "max", 64, 112, 2, 2, 0),
)


# ── the two frameworks behind one interface ─────────────────────────────────────────


class Side:
    """What a timed case needs from a framework: tensors, three ops, a gradient, a sync.

    ``sync`` is given what the timed call produced, because that is what must be forced.
    """

    name = ""

    def tensor(self, data: np.ndarray, requires_grad: bool = False) -> Any:
        raise NotImplementedError

    def conv2d(self, x: Any, w: Any, stride: int, pad: int) -> Any:
        raise NotImplementedError

    def pool(self, kind: str, x: Any, kernel: int, stride: int, pad: int) -> Any:
        raise NotImplementedError

    def grad(self, y: Any, inputs: list[Any], seed: Any) -> Any:
        raise NotImplementedError

    def sync(self, *outputs: Any) -> None:
        raise NotImplementedError

    def train_step(self, batch: int) -> Callable[[], Any]:
        raise NotImplementedError


class LucidSide(Side):
    name = "lucid"

    def tensor(self, data: np.ndarray, requires_grad: bool = False) -> Any:
        return lucid.tensor(data, device="metal", requires_grad=requires_grad)

    def conv2d(self, x: Any, w: Any, stride: int, pad: int) -> Any:
        return F.conv2d(x, w, None, stride, pad)

    def pool(self, kind: str, x: Any, kernel: int, stride: int, pad: int) -> Any:
        pool = F.max_pool2d if kind == "max" else F.avg_pool2d
        return pool(x, kernel, stride, pad)

    def grad(self, y: Any, inputs: list[Any], seed: Any) -> Any:
        return lucid.autograd.grad(y, inputs, grad_outputs=seed, retain_graph=True)

    def sync(self, *outputs: Any) -> None:
        force(*outputs)
        lucid.metal.synchronize()

    def train_step(self, batch: int) -> Callable[[], Any]:
        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = M.resnet_18_cls(num_classes=10)

            def forward(self, x: lucid.Tensor) -> lucid.Tensor:
                return self.inner(x).logits

        model = Net().to("metal")
        opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        rng = np.random.default_rng(0)
        x = self.tensor(rng.standard_normal((batch, 3, 224, 224)).astype(np.float32))
        target = lucid.tensor(rng.integers(0, 10, batch), dtype=lucid.int64, device="metal")

        def step() -> Any:
            opt.zero_grad()
            loss = F.cross_entropy(model(x), target)
            loss.backward()
            opt.step()
            return loss.item()

        return step


class RefSide(Side):
    name = "reference"

    def __init__(self, lib: Any) -> None:
        self.lib = lib
        mps = getattr(lib.backends, "mps", None)
        self.device = "mps" if mps is not None and mps.is_available() else "cpu"

    def tensor(self, data: np.ndarray, requires_grad: bool = False) -> Any:
        t = self.lib.tensor(data.copy(), device=self.device)
        return t.requires_grad_(True) if requires_grad else t

    def conv2d(self, x: Any, w: Any, stride: int, pad: int) -> Any:
        return self.lib.nn.functional.conv2d(x, w, None, stride, pad)

    def pool(self, kind: str, x: Any, kernel: int, stride: int, pad: int) -> Any:
        fn = self.lib.nn.functional
        return (fn.max_pool2d if kind == "max" else fn.avg_pool2d)(x, kernel, stride, pad)

    def grad(self, y: Any, inputs: list[Any], seed: Any) -> Any:
        return self.lib.autograd.grad(y, inputs, seed, retain_graph=True)

    def sync(self, *outputs: Any) -> None:
        # The reference queues eagerly: waiting for the queue is waiting for the work.
        if self.device == "mps":
            self.lib.mps.synchronize()

    def _resnet18(self) -> Any:
        lib = self.lib
        tnn = lib.nn

        class Block(tnn.Module):  # type: ignore[name-defined, misc]
            def __init__(self, cin: int, cout: int, stride: int) -> None:
                super().__init__()
                self.conv1 = tnn.Conv2d(cin, cout, 3, stride, 1, bias=False)
                self.bn1 = tnn.BatchNorm2d(cout)
                self.conv2 = tnn.Conv2d(cout, cout, 3, 1, 1, bias=False)
                self.bn2 = tnn.BatchNorm2d(cout)
                self.down = None
                if stride != 1 or cin != cout:
                    self.down = tnn.Sequential(
                        tnn.Conv2d(cin, cout, 1, stride, bias=False), tnn.BatchNorm2d(cout)
                    )

            def forward(self, x: Any) -> Any:
                out = tnn.functional.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                return tnn.functional.relu(out + (x if self.down is None else self.down(x)))

        stages: list[Any] = []
        cin = 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            stages += [Block(cin, cout, stride), Block(cout, cout, 1)]
            cin = cout
        return tnn.Sequential(
            tnn.Conv2d(3, 64, 7, 2, 3, bias=False),
            tnn.BatchNorm2d(64),
            tnn.ReLU(),
            tnn.MaxPool2d(3, 2, 1),
            *stages,
            tnn.AdaptiveAvgPool2d(1),
            tnn.Flatten(),
            tnn.Linear(512, 10),
        )

    def train_step(self, batch: int) -> Callable[[], Any]:
        lib = self.lib
        model = self._resnet18().to(self.device)
        opt = lib.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        rng = np.random.default_rng(0)
        x = self.tensor(rng.standard_normal((batch, 3, 224, 224)).astype(np.float32))
        target = lib.tensor(rng.integers(0, 10, batch), dtype=lib.int64, device=self.device)

        def step() -> Any:
            opt.zero_grad()
            loss = lib.nn.functional.cross_entropy(model(x), target)
            loss.backward()
            opt.step()
            return loss.item()

        return step


# ── the cases ───────────────────────────────────────────────────────────────────────

Calls = dict[str, Callable[[], Any]]


def conv_calls(side: Side, layer: ConvLayer, batch: int) -> Calls:
    rng = np.random.default_rng(layer.cin * 31 + layer.cout)
    x = side.tensor(
        rng.standard_normal((batch, layer.cin, layer.size, layer.size)).astype(np.float32)
    )
    w_data = rng.standard_normal((layer.cout, layer.cin, layer.kernel, layer.kernel))
    w = side.tensor(w_data.astype(np.float32) * 0.05, requires_grad=True)
    y = side.conv2d(x, w, layer.stride, layer.pad)
    seed = side.tensor(rng.standard_normal(tuple(y.shape)).astype(np.float32))
    side.sync(x, w, y, seed)
    return {
        "forward": lambda: side.conv2d(x, w, layer.stride, layer.pad),
        "weight-grad": lambda: side.grad(y, [w], seed),
    }


def pool_calls(side: Side, layer: PoolLayer, batch: int) -> Calls:
    rng = np.random.default_rng(layer.channels + layer.size)
    shape = (batch, layer.channels, layer.size, layer.size)
    x = side.tensor(rng.standard_normal(shape).astype(np.float32), requires_grad=True)
    y = side.pool(layer.kind, x, layer.kernel, layer.stride, layer.pad)
    seed = side.tensor(rng.standard_normal(tuple(y.shape)).astype(np.float32))
    side.sync(x, y, seed)
    return {
        "forward": lambda: side.pool(layer.kind, x, layer.kernel, layer.stride, layer.pad),
        "backward": lambda: side.grad(y, [x], seed),
    }


# ── measuring ───────────────────────────────────────────────────────────────────────


def time_ms(side: Side, call: Callable[[], Any]) -> float:
    side.sync()
    start = time.perf_counter()
    side.sync(call())
    return (time.perf_counter() - start) * 1e3


def measure(
    sides: Sequence[Side], builders: dict[str, Callable[[Side], Calls]], repeat: int, warmup: int
) -> dict[str, dict[str, list[float]]]:
    """``{phase: {framework: [ms per repeat]}}``, the frameworks alternating inside a repeat."""
    calls = {side.name: builders[side.name](side) for side in sides}
    out: dict[str, dict[str, list[float]]] = {}
    for phase in next(iter(calls.values())):
        for side in sides:
            for _ in range(warmup):
                time_ms(side, calls[side.name][phase])
        samples: dict[str, list[float]] = {side.name: [] for side in sides}
        for _ in range(repeat):
            for side in sides:
                samples[side.name].append(time_ms(side, calls[side.name][phase]))
        out[phase] = samples
    return out


def summarise(samples: list[float]) -> dict[str, float]:
    return {"best": min(samples), "median": statistics.median(samples)}


def print_header(has_ref: bool, has_baseline: bool) -> None:
    header = f"  {'case / phase':<30}{'lucid best':>12}{'median':>10}"
    if has_ref:
        header += f"{REF_DISPLAY_NAME + ' best':>16}{'median':>10}{'lucid/ref':>11}"
    if has_baseline:
        header += f"{'before best':>13}{'speedup':>9}"
    print(header)


def report(
    key: str, result: dict[str, dict[str, list[float]]], baseline: dict[str, Any]
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for phase, samples in result.items():
        ours = summarise(samples["lucid"])
        row = f"  {key + ' / ' + phase:<30}{ours['best']:>12.3f}{ours['median']:>10.3f}"
        entry: dict[str, Any] = {"lucid": ours}
        if "reference" in samples:
            theirs = summarise(samples["reference"])
            entry["reference"] = theirs
            row += f"{theirs['best']:>16.3f}{theirs['median']:>10.3f}"
            row += f"{ours['best'] / theirs['best']:>10.2f}x"
        before = baseline.get(key, {}).get(phase, {}).get("lucid")
        if before:
            row += f"{before['best']:>13.3f}{before['best'] / ours['best']:>8.2f}x"
        print(row)
        summary[phase] = entry
    return summary


# ── driver ──────────────────────────────────────────────────────────────────────────


def wanted(name: str, filters: Sequence[str] | None) -> bool:
    return not filters or any(part in name for part in filters)


def run_layers(
    sides: Sequence[Side],
    args: argparse.Namespace,
    baseline: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    if "conv" in args.sections:
        print(f"\nconv (batch {args.batch}, ms)")
        print_header(len(sides) > 1, bool(baseline))
        for layer in filter(lambda c: wanted(c.name, args.layers), RESNET18_CONVS):
            builders = {
                s.name: (lambda side, layer=layer: conv_calls(side, layer, args.batch))
                for s in sides
            }
            result = measure(sides, builders, args.repeat, args.warmup)
            key = f"conv/{layer.name}"
            summary[key] = report(key, result, baseline)
    if "pool" in args.sections:
        print(f"\npool (batch {args.batch}, ms)")
        print_header(len(sides) > 1, bool(baseline))
        for layer in filter(lambda p: wanted(p.name, args.layers), POOLS):
            builders = {
                s.name: (lambda side, layer=layer: pool_calls(side, layer, args.batch))
                for s in sides
            }
            result = measure(sides, builders, args.repeat, args.warmup)
            key = f"pool/{layer.name}"
            summary[key] = report(key, result, baseline)


def run_step(
    sides: Sequence[Side],
    args: argparse.Namespace,
    baseline: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    if "step" not in args.sections:
        return
    print(f"\nResNet-18 training step (batch {args.batch}, 224x224, SGD, ms)")
    print_header(len(sides) > 1, bool(baseline))
    builders = {s.name: (lambda side: {"step": side.train_step(args.batch)}) for s in sides}
    result = measure(sides, builders, args.step_repeat, args.step_warmup)
    summary["step/resnet18"] = report("step/resnet18", result, baseline)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--layers", nargs="+", metavar="NAME", help="only layers whose name has it")
    parser.add_argument("--repeat", type=int, default=30, help="timed repeats per layer phase")
    parser.add_argument("--warmup", type=int, default=5, help="untimed calls before them")
    parser.add_argument("--step-repeat", type=int, default=10, help="timed training steps")
    parser.add_argument("--step-warmup", type=int, default=3, help="untimed training steps")
    parser.add_argument("--no-ref", action="store_true", help="time Lucid only")
    parser.add_argument("--json", type=Path, help="write this run's best and median here")
    parser.add_argument("--baseline", type=Path, help="a --json file to print speedups against")
    args = parser.parse_args()

    if not lucid.metal.is_available():
        raise SystemExit("this benchmark times the Metal backend, and no Metal device is available")
    baseline: dict[str, Any] = json.loads(args.baseline.read_text()) if args.baseline else {}
    lib = None if args.no_ref else ref_module()
    sides: list[Side] = [LucidSide()]
    if lib is not None:
        sides.append(RefSide(lib))
    elif not args.no_ref:
        print(f"{REF_DISPLAY_NAME} is not installed: timing Lucid only")
    ref_where = sides[1].device if len(sides) > 1 and isinstance(sides[1], RefSide) else "-"
    print(
        f"lucid {lucid.__version__} on metal vs {REF_DISPLAY_NAME} on {ref_where}, "
        f"{os.cpu_count()} cores, load {os.getloadavg()[0]:.2f}"
    )

    summary: dict[str, Any] = {}
    run_layers(sides, args, baseline, summary)
    run_step(sides, args, baseline, summary)
    print(f"\nload {os.getloadavg()[0]:.2f} at the end; ms, best of the repeats")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
