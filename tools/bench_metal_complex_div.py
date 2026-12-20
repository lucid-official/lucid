"""Metal complex64 divide, reciprocal, sqrt and rsqrt against ``mul`` as a control (LCD-1137).

The four ops moved from MLX's own complex kernels to one custom kernel each
(``backend/gpu/ComplexDiv.h``), so what a finite operand costs is what has to be
shown not to have changed.  Each op is timed at 1M and 16M elements.  Every timed call
ends with ``lucid.eval(out)`` and then ``lucid.metal.synchronize()``: a
synchronisation alone does not run the lazy graph, so without the ``eval`` the figure
would be the cost of building it.

The machine is shared, so the minimum of many repeats is the figure to read (the
closest thing to the uncontended cost) and the median beside it says how noisy the run
was; the load average at the start and the end says why.  A before and an after run
cannot share a process (they are two engines), so run them in turns and let the JSON
file keep the best figure of every case across runs::

    .venv/bin/python3 tools/bench_metal_complex_div.py --json /tmp/cdiv_before.json   # main's engine
    # ... switch to the engine under test ...
    .venv/bin/python3 tools/bench_metal_complex_div.py --json /tmp/cdiv_after.json
    # ... again, before then after, for as many rounds as the load needs ...
    .venv/bin/python3 tools/bench_metal_complex_div.py --baseline /tmp/cdiv_before.json

Usage::

    .venv/bin/python3 tools/bench_metal_complex_div.py
    .venv/bin/python3 tools/bench_metal_complex_div.py --sizes 1048576 --repeat 100
"""

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

import lucid

OPS: dict[str, Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]] = {
    "div": lambda a, b: a / b,
    "reciprocal": lambda a, b: a.reciprocal(),
    "sqrt": lambda a, b: a.sqrt(),
    "rsqrt": lambda a, b: a.rsqrt(),
    "mul (control)": lambda a, b: a * b,
}


def _operand(rng: np.random.Generator, n: int) -> lucid.Tensor:
    data = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    return lucid.tensor(data, dtype=lucid.complex64, device="metal")


def _time_ms(call: Callable[[], lucid.Tensor], warmup: int, repeat: int) -> list[float]:
    def once() -> float:
        lucid.metal.synchronize()
        start = time.perf_counter()
        out = call()
        lucid.eval(out)
        lucid.metal.synchronize()
        return (time.perf_counter() - start) * 1000

    for _ in range(warmup):
        once()
    return [once() for _ in range(repeat)]


def _key(op: str, n: int) -> str:
    return f"{op}@{n}"


def _load_json(path: Path | None) -> dict[str, float]:
    if path is None or not path.exists():
        return {}
    return {str(k): float(v) for k, v in json.loads(path.read_text()).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1 << 20, 1 << 24])
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--json", type=Path, help="write (and merge by minimum) the best figures")
    parser.add_argument("--baseline", type=Path, help="best figures of an earlier run to compare")
    args = parser.parse_args()

    baseline = _load_json(args.baseline)
    best_of_run: dict[str, float] = {}
    rng = np.random.default_rng(0)
    print(f"load average at start: {os.getloadavg()[0]:.2f}")
    header = f"{'op':<14}{'n':>10}{'best ms':>10}{'median ms':>11}"
    print(header + (f"{'base ms':>10}{'ratio':>8}" if baseline else ""))
    for n in args.sizes:
        a, b = _operand(rng, n), _operand(rng, n)
        lucid.eval(a, b)
        for op, fn in OPS.items():
            samples = _time_ms(lambda: fn(a, b), args.warmup, args.repeat)
            best = min(samples)
            best_of_run[_key(op, n)] = best
            line = f"{op:<14}{n:>10}{best:>10.3f}{statistics.median(samples):>11.3f}"
            base = baseline.get(_key(op, n))
            if base is not None:
                line += f"{base:>10.3f}{best / base:>8.2f}"
            print(line)
    print(f"load average at end:   {os.getloadavg()[0]:.2f}")

    if args.json is not None:
        merged = _load_json(args.json)
        for key, value in best_of_run.items():
            merged[key] = min(value, merged.get(key, value))
        args.json.write_text(json.dumps(merged, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
