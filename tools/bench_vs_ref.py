"""Lucid against the reference framework, on the same machine, workload by workload (LCD-1143).

The measurement behind the maturity scorecard's performance gates (representative workloads at
most 1.5x the reference) and a regression bench for Lucid's own speed.  Workloads
(``--list``) are per device, ``cpu`` and ``metal``:

* models: ResNet-18 train step (B16, 224, SGD), GPT-2-small-shape train step (B4, T256,
  AdamW), ViT-B/16 inference (B16), a small GPT train step.  ResNet and ViT come from the zoo
  (``create_model``) and from the reference's vision package; the GPT is one source built on
  each side, so both run the same graph.
* micro: conv2d, batch_norm, matmul (2048 and an FFN-shaped skinny one), scaled-dot-product
  attention, layer_norm, softmax, max/avg pool2d (the ResNet stem), sum/mean reductions, argmax
  on a strided axis.

Method.  Every (framework, device, workload) of every round is a fresh process, so no run
inherits a warm allocator, a compiled kernel or a hot cache from another, and the reference
process never imports Lucid's engine.  Each process times ``--iters`` calls after ``--warmup``
and reports their median.  A cell runs ``--rounds`` rounds (default 3), alternating which
framework goes first, and its value is the median of the round medians; ``ratio`` is Lucid's
over the reference's.  A Metal call is timed through to a GPU sync (the lazy result is forced
and the queue drained), and a train step through reading the loss.  The machine load is printed
at the start and the end, and the largest seen by any run is recorded: a number taken on a busy
machine says so.  ``noise`` is a cell's round-to-round spread; trust a ratio only when it is
small beside the distance to the limit.

Run it from the repository root, on a quiet machine (the Mac Studio for the real survey)::

    .venv/bin/python3 -m tools.bench_vs_ref --json /tmp/survey.json
    .venv/bin/python3 -m tools.bench_vs_ref --only conv2d,matmul --device metal
    .venv/bin/python3 -m tools.bench_vs_ref --compare /tmp/survey.json --threshold 0.1
    .venv/bin/python3 -m tools.bench_vs_ref --list

The table is sorted by ratio, worst first; a cell over ``--limit`` (1.5) is marked OVER.
``--only`` takes names, comma- or space-separated; a workload's exact name selects just it,
any other name every workload it is part of (``matmul``), and ``micro`` / ``model`` a kind.
``--json`` saves the cells.
``--compare BASELINE`` reads such a file and reports every cell that got more than
``--threshold`` (default 15%) worse, judged by the ratio when both runs have one, since the
reference ran beside Lucid and absorbed the same machine state, otherwise by Lucid's own time.
The exit status is 1 when a cell regressed or no longer runs, and when a workload does not run
at all for Lucid.  A reference that is missing or fails is not an error: without it the tool
prints Lucid's times alone and exits 0.
"""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tools._bench_vs_ref_workloads import (
    DEVICES,
    FRAMEWORKS,
    REPO_ROOT,
    WORKLOADS,
    Adapter,
    Workload,
    load_ref_fixture,
)

RESULT_PREFIX = "BENCH_RESULT "
SCHEMA = 1
DEFAULT_ROUNDS = 3
DEFAULT_LIMIT = 1.5
DEFAULT_THRESHOLD = 0.15
DEFAULT_TIMEOUT = 1800.0
SEED = 0


# ── statistics and flags ──────────────────────────────────────────────────────


def median_of_rounds(values: Sequence[float]) -> float:
    """The value of a cell: the median of its rounds' medians."""
    if not values:
        raise ValueError("no rounds to take the median of")
    return statistics.median(values)


def ratio(lucid_ms: float | None, ref_ms: float | None) -> float | None:
    """Lucid's time over the reference's, or None while either is missing."""
    if lucid_ms is None or ref_ms is None or ref_ms <= 0:
        return None
    return lucid_ms / ref_ms


def is_over(value: float | None, limit: float) -> bool:
    return value is not None and value > limit


def spread(values: Sequence[float]) -> float:
    """How far apart a cell's rounds landed, as a fraction of their median."""
    if len(values) < 2:
        return 0.0
    middle = statistics.median(values)
    return (max(values) - min(values)) / middle if middle > 0 else 0.0


def geomean(values: Iterable[float]) -> float | None:
    logs = [math.log(v) for v in values if v > 0]
    return math.exp(sum(logs) / len(logs)) if logs else None


def round_order(rnd: int) -> tuple[str, str]:
    """Which framework runs first in round ``rnd``: they take turns, so drift lands on both."""
    return FRAMEWORKS if rnd % 2 == 0 else (FRAMEWORKS[1], FRAMEWORKS[0])


def resolve_budget(
    workload: Workload, device: str, warmup: int | None, iters: int | None
) -> tuple[int, int]:
    """``(warmup, iters)``: what the command line asked for, else the workload's own."""
    default_warmup, default_iters = workload.budget(device)
    return (default_warmup if warmup is None else warmup, iters or default_iters)


# ── one process's answer, and a cell's ────────────────────────────────────────


@dataclass(frozen=True)
class Sample:
    """One worker process: a framework's median over its timed iterations."""

    framework: str
    device: str
    workload: str
    round: int
    median_ms: float
    load: float
    params: int | None = None


@dataclass(frozen=True)
class Failure:
    framework: str
    device: str
    workload: str
    round: int
    reason: str


@dataclass(frozen=True)
class Cell:
    """One (device, workload): every round's median for each framework, and what went wrong."""

    workload: str
    device: str
    lucid_rounds: tuple[float, ...] = ()
    ref_rounds: tuple[float, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.device}/{self.workload}"

    @property
    def lucid_ms(self) -> float | None:
        return median_of_rounds(self.lucid_rounds) if self.lucid_rounds else None

    @property
    def ref_ms(self) -> float | None:
        return median_of_rounds(self.ref_rounds) if self.ref_rounds else None

    @property
    def ratio(self) -> float | None:
        return ratio(self.lucid_ms, self.ref_ms)

    @property
    def noise(self) -> float:
        return max(spread(self.lucid_rounds), spread(self.ref_rounds))


def build_cell(
    workload: str,
    device: str,
    samples: Sequence[Sample],
    failures: Sequence[Failure],
    skips: Sequence[str] = (),
) -> Cell:
    """Fold a job's samples and failures into its cell."""
    notes = list(skips)
    for framework in FRAMEWORKS:
        reasons = [f.reason for f in failures if f.framework == framework]
        if reasons:
            notes.append(f"{framework} failed {len(reasons)}x: {reasons[0]}")
    params = {
        fw: next((s.params for s in samples if s.framework == fw and s.params), None)
        for fw in FRAMEWORKS
    }
    if params["lucid"] and params["ref"] and params["lucid"] != params["ref"]:
        notes.append(f"parameter counts differ: lucid {params['lucid']}, ref {params['ref']}")
    return Cell(
        workload,
        device,
        tuple(s.median_ms for s in samples if s.framework == "lucid"),
        tuple(s.median_ms for s in samples if s.framework == "ref"),
        tuple(notes),
    )


def sort_cells(cells: Iterable[Cell]) -> list[Cell]:
    """Worst ratio first; cells with no ratio after them, slowest Lucid time first."""

    def key(cell: Cell) -> tuple[bool, float, float]:
        return (cell.ratio is None, -(cell.ratio or 0.0), -(cell.lucid_ms or 0.0))

    return sorted(cells, key=key)


# ── reading a worker's output and a saved report ──────────────────────────────


def _number(record: Mapping[str, object], key: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key!r} is not a number: {value!r}")
    return float(value)


def _text(record: Mapping[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key!r} is not a string: {value!r}")
    return value


def _list(record: Mapping[str, object], key: str) -> list[object]:
    value = record.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key!r} is not a list: {value!r}")
    return value


def _floats(record: Mapping[str, object], key: str) -> tuple[float, ...]:
    values: list[float] = []
    for value in _list(record, key):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{key!r} holds a non-number: {value!r}")
        values.append(float(value))
    return tuple(values)


def parse_worker_output(stdout: str) -> dict[str, object] | None:
    """The record a worker printed (its last marked line), or None if there is none."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            record = json.loads(line[len(RESULT_PREFIX) :])
            if not isinstance(record, dict):
                raise ValueError(f"worker record is not an object: {record!r}")
            return record
    return None


def sample_from_record(record: Mapping[str, object], rnd: int) -> Sample:
    params = record.get("params")
    return Sample(
        _text(record, "framework"),
        _text(record, "device"),
        _text(record, "workload"),
        rnd,
        _number(record, "median_ms"),
        _number(record, "load"),
        params if isinstance(params, int) else None,
    )


def cell_to_json(cell: Cell) -> dict[str, object]:
    return {
        "workload": cell.workload,
        "device": cell.device,
        "lucid_ms": cell.lucid_ms,
        "ref_ms": cell.ref_ms,
        "ratio": cell.ratio,
        "noise": cell.noise,
        "lucid_rounds": list(cell.lucid_rounds),
        "ref_rounds": list(cell.ref_rounds),
        "notes": list(cell.notes),
    }


def cell_from_json(raw: object) -> Cell:
    """Rebuild a cell from a saved report; the derived fields are recomputed, not trusted."""
    if not isinstance(raw, dict):
        raise ValueError(f"a cell is not an object: {raw!r}")
    return Cell(
        _text(raw, "workload"),
        _text(raw, "device"),
        _floats(raw, "lucid_rounds"),
        _floats(raw, "ref_rounds"),
        tuple(str(v) for v in _list(raw, "notes")),
    )


def load_report(path: Path) -> list[Cell]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a bench_vs_ref report (schema {SCHEMA})")
    return [cell_from_json(c) for c in _list(data, "cells")]


# ── comparing two runs ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Delta:
    key: str
    metric: str
    old: float
    new: float

    @property
    def change(self) -> float:
        return self.new / self.old - 1.0


@dataclass(frozen=True)
class Comparison:
    threshold: float
    regressions: tuple[Delta, ...] = ()
    improvements: tuple[Delta, ...] = ()
    no_longer_runs: tuple[str, ...] = ()
    only_baseline: tuple[str, ...] = ()
    only_current: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        return bool(self.regressions or self.no_longer_runs)


def _delta(old: Cell, new: Cell) -> Delta | None:
    """How a cell moved: by ratio when both runs have one, else by Lucid's own time."""
    if old.ratio is not None and new.ratio is not None:
        before, after, metric = old.ratio, new.ratio, "ratio"
    elif old.lucid_ms is not None and new.lucid_ms is not None:
        before, after, metric = old.lucid_ms, new.lucid_ms, "lucid ms"
    else:
        return None
    return Delta(new.key, metric, before, after) if before > 0 else None


def compare(baseline: Sequence[Cell], current: Sequence[Cell], threshold: float) -> Comparison:
    """Cells that got more than ``threshold`` worse (or better), and those that left or joined."""
    before = {c.key: c for c in baseline}
    after = {c.key: c for c in current}
    regressions: list[Delta] = []
    improvements: list[Delta] = []
    gone: list[str] = []
    for key, new in after.items():
        old = before.get(key)
        if old is None:
            continue
        if old.lucid_ms is not None and new.lucid_ms is None:
            gone.append(key)
            continue
        delta = _delta(old, new)
        if delta is None:
            continue
        if delta.change > threshold:
            regressions.append(delta)
        elif delta.change < -threshold:
            improvements.append(delta)
    return Comparison(
        threshold,
        tuple(sorted(regressions, key=lambda d: -d.change)),
        tuple(sorted(improvements, key=lambda d: d.change)),
        tuple(gone),
        tuple(k for k in before if k not in after),
        tuple(k for k in after if k not in before),
    )


# ── presenting ────────────────────────────────────────────────────────────────


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}" if value >= 100 else f"{value:.2f}" if value >= 1 else f"{value:.3f}"


def format_table(cells: Sequence[Cell], limit: float) -> str:
    """The cells, worst ratio first, each over ``limit`` marked."""
    rows = sort_cells(cells)
    width = max((len(c.workload) for c in rows), default=8)
    lines = [
        f"{'workload':<{width}}  {'device':<6}{'lucid ms':>10}{'ref ms':>10}"
        f"{'ratio':>8}{'noise':>7}  flag"
    ]
    for cell in rows:
        value = cell.ratio
        shown = f"{value:.2f}x" if value is not None else "-"
        flag = f"OVER {limit:g}x" if is_over(value, limit) else ""
        lines.append(
            f"{cell.workload:<{width}}  {cell.device:<6}{_ms(cell.lucid_ms):>10}"
            f"{_ms(cell.ref_ms):>10}{shown:>8}{cell.noise:>6.0%} {flag}".rstrip()
        )
        lines.extend(f"{'':<{width}}    # {note}" for note in cell.notes)
    ratios = [c.ratio for c in rows if c.ratio is not None]
    over = sum(is_over(r, limit) for r in ratios)
    mean = geomean(ratios)
    lines.append("")
    lines.append(
        f"{len(rows)} cells, {len(ratios)} with a ratio, {over} over {limit:g}x"
        + (f", geometric mean ratio {mean:.2f}x" if mean is not None else "")
    )
    return "\n".join(lines)


def format_comparison(result: Comparison, baseline_name: str) -> str:
    pct = f"{result.threshold:.0%}"
    lines = [f"\nversus {baseline_name} (threshold +{pct}):"]
    if result.regressions:
        lines.append(f"  {len(result.regressions)} regression(s), worst first:")
        lines.extend(
            f"    {d.key:<34} {d.metric:<9}{d.old:>9.3f} -> {d.new:<9.3f} ({d.change:+.0%})"
            for d in result.regressions
        )
    lines.extend(f"  no longer runs: {key}" for key in result.no_longer_runs)
    if result.improvements:
        lines.append(f"  {len(result.improvements)} improvement(s) beyond -{pct}:")
        lines.extend(
            f"    {d.key:<34} {d.metric:<9}{d.old:>9.3f} -> {d.new:<9.3f} ({d.change:+.0%})"
            for d in result.improvements
        )
    if result.only_baseline:
        lines.append(f"  only in the baseline: {', '.join(result.only_baseline)}")
    if result.only_current:
        lines.append(f"  only in this run: {', '.join(result.only_current)}")
    if not result.failed:
        lines.append("  no regression")
    return "\n".join(lines)


# ── command line ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Options:
    mode: str  # survey | list | worker | probe
    only: tuple[str, ...]
    devices: tuple[str, ...]
    rounds: int
    warmup: int | None
    iters: int | None
    limit: float
    threshold: float
    timeout: float
    no_ref: bool
    json_path: Path | None
    compare_path: Path | None
    framework: str | None
    workload: str | None


def split_names(raw: Iterable[str]) -> tuple[str, ...]:
    """``["conv2d,matmul", "sdpa"]`` -> ``("conv2d", "matmul", "sdpa")``."""
    return tuple(name for chunk in raw for name in chunk.split(",") if name)


def select_workloads(
    names: Sequence[str], registry: Mapping[str, Workload] = WORKLOADS
) -> list[Workload]:
    """The workloads ``--only`` names, in registry order; none given means all of them.

    A name selects the workload it spells exactly (``conv2d_fwd``, and not ``conv2d_fwdbwd``),
    else every workload it is a part of (``matmul``) or a whole kind (``micro``).
    One that selects nothing is an error — a typo must not silently time less.
    """
    if not names:
        return list(registry.values())
    chosen: dict[str, Workload] = {}
    for name in names:
        exact = [w for w in registry.values() if w.name == name]
        hits = exact or [w for w in registry.values() if name == w.kind or name in w.name]
        if not hits:
            raise ValueError(f"--only {name!r} matches no workload; see --list")
        chosen.update((w.name, w) for w in hits)
    return [w for w in registry.values() if w.name in chosen]


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.bench_vs_ref",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--only", nargs="+", default=[], metavar="NAME", help="see above")
    parser.add_argument("--device", choices=(*DEVICES, "both"), default="both")
    parser.add_argument("--rounds", type=_positive_int, default=DEFAULT_ROUNDS)
    parser.add_argument(
        "--warmup", type=_non_negative_int, help="untimed calls (default: per workload)"
    )
    parser.add_argument("--iters", type=_positive_int, help="timed calls (default: per workload)")
    parser.add_argument(
        "--limit", type=_positive_float, default=DEFAULT_LIMIT, help="OVER above this ratio"
    )
    parser.add_argument(
        "--threshold",
        type=_positive_float,
        default=DEFAULT_THRESHOLD,
        help="--compare: tolerated slowdown, as a fraction",
    )
    parser.add_argument(
        "--timeout", type=_positive_float, default=DEFAULT_TIMEOUT, help="seconds per process"
    )
    parser.add_argument("--no-ref", action="store_true", help="time Lucid alone")
    parser.add_argument("--json", type=Path, dest="json_path", help="save the cells here")
    parser.add_argument("--compare", type=Path, dest="compare_path", help="a saved --json run")
    parser.add_argument("--list", action="store_true", help="print the workloads and exit")
    # The driver's way of running one process; not for people.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe", choices=FRAMEWORKS, help=argparse.SUPPRESS)
    parser.add_argument("--framework", choices=FRAMEWORKS, help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=sorted(WORKLOADS), help=argparse.SUPPRESS)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> Options:
    parser = build_parser()
    ns = parser.parse_args(argv)
    mode = "worker" if ns.worker else "probe" if ns.probe else "list" if ns.list else "survey"
    devices = DEVICES if ns.device == "both" else (ns.device,)
    only = split_names(ns.only)
    try:
        select_workloads(only)
    except ValueError as exc:
        parser.error(str(exc))
    if mode == "worker" and not (ns.framework and ns.workload and len(devices) == 1):
        parser.error("--worker needs --framework, --workload and one --device")
    framework = ns.probe if mode == "probe" else ns.framework
    return Options(
        mode,
        only,
        devices,
        ns.rounds,
        ns.warmup,
        ns.iters,
        ns.limit,
        ns.threshold,
        ns.timeout,
        ns.no_ref,
        ns.json_path,
        ns.compare_path,
        framework,
        ns.workload,
    )


# ── a worker: one framework, one device, one workload ────────────────────────


def time_samples(
    step: Callable[[], object], settle: Callable[[], None], warmup: int, iters: int
) -> list[float]:
    """Milliseconds per call over ``iters`` calls, after ``warmup`` that are not kept."""
    for _ in range(warmup):
        step()
    settle()
    samples: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        step()
        samples.append((time.perf_counter() - start) * 1e3)
    return samples


def run_worker(opts: Options) -> int:
    """Build one workload for one framework and print the median of its timed calls."""
    if opts.framework is None or opts.workload is None:
        raise ValueError("a worker needs a framework and a workload")
    device = opts.devices[0]
    workload = WORKLOADS[opts.workload]
    adapter = Adapter(opts.framework, device)
    adapter.lib.manual_seed(SEED)
    warmup, iters = resolve_budget(workload, device, opts.warmup, opts.iters)
    built = workload.build(adapter)
    samples = time_samples(built.step, adapter.sync_all, warmup, iters)
    record = {
        "framework": opts.framework,
        "device": device,
        "workload": workload.name,
        "median_ms": statistics.median(samples),
        "iters": iters,
        "warmup": warmup,
        "load": os.getloadavg()[0],
        "params": built.params,
    }
    print(RESULT_PREFIX + json.dumps(record), flush=True)
    return 0


def run_probe(framework: str) -> int:
    """Print what this framework is: whether it is installed, its version, what it can reach."""
    if framework == "lucid":
        lib = Adapter("lucid", "cpu").lib
        info: dict[str, object] = {"available": True, "version": lib.__version__}
    else:
        fixture = load_ref_fixture()
        lib = fixture.ref_module()
        if lib is None:
            info = {"available": False}
        else:
            info = {
                "available": True,
                "version": lib.__version__,
                "threads": lib.get_num_threads(),
                "metal": bool(lib.backends.mps.is_available()),
                "vision": fixture.ref_vision_module() is not None,
            }
    print(RESULT_PREFIX + json.dumps(info), flush=True)
    return 0


# ── the driver ────────────────────────────────────────────────────────────────


def _worker_command(
    framework: str, device: str, workload: str, warmup: int, iters: int
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tools.bench_vs_ref",
        "--worker",
        "--framework",
        framework,
        "--device",
        device,
        "--workload",
        workload,
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
    ]


def run_process(command: list[str], timeout: float) -> tuple[dict[str, object] | None, str]:
    """Run a worker; its record, or None and why there is none."""
    try:
        proc = subprocess.run(
            command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout:g}s"
    tail = [line for line in proc.stderr.splitlines() if line.strip()]
    if proc.returncode != 0:
        return None, f"exit {proc.returncode}: {tail[-1] if tail else 'no stderr'}"
    try:
        record = parse_worker_output(proc.stdout)
    except ValueError as exc:  # includes a line that is not JSON
        return None, f"unreadable result: {exc}"
    return (record, "") if record is not None else (None, "printed no result")


def probe(framework: str, timeout: float) -> dict[str, object]:
    """Ask a fresh process about a framework, so the driver imports neither."""
    command = [sys.executable, "-m", "tools.bench_vs_ref", "--probe", framework]
    record, reason = run_process(command, timeout)
    return record if record is not None else {"available": False, "reason": reason}


def reference_skips(info: Mapping[str, object], workload: Workload, device: str) -> list[str]:
    """Why the reference cannot run this job (empty when it can)."""
    if device == "metal" and not info.get("metal"):
        return ["ref skipped: no Metal (mps) backend"]
    if workload.needs_vision and not info.get("vision"):
        return ["ref skipped: its vision package is not installed"]
    return []


def run_job(
    workload: Workload, device: str, opts: Options, ref_info: Mapping[str, object] | None
) -> tuple[Cell, float]:
    """All rounds of one (workload, device), the two frameworks taking turns going first.

    Returns the cell and the highest machine load any of its processes saw.
    """
    warmup, iters = resolve_budget(workload, device, opts.warmup, opts.iters)
    skips = reference_skips(ref_info, workload, device) if ref_info is not None else []
    run_ref = ref_info is not None and not skips
    samples: list[Sample] = []
    failures: list[Failure] = []
    for rnd in range(opts.rounds):
        for framework in round_order(rnd):
            if framework == "ref" and not run_ref:
                continue
            command = _worker_command(framework, device, workload.name, warmup, iters)
            started = time.perf_counter()
            record, reason = run_process(command, opts.timeout)
            took = time.perf_counter() - started
            if record is None:
                failures.append(Failure(framework, device, workload.name, rnd, reason))
                print(f"  round {rnd + 1} {framework:<5} FAILED {reason}", file=sys.stderr)
                continue
            sample = sample_from_record(record, rnd)
            samples.append(sample)
            print(
                f"  round {rnd + 1} {framework:<5} {sample.median_ms:10.3f} ms"
                f"  ({took:5.1f}s, load {sample.load:.1f})",
                file=sys.stderr,
            )
    peak = max((s.load for s in samples), default=0.0)
    return build_cell(workload.name, device, samples, failures, skips), peak


def chip_name() -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or platform.machine()
    return out.stdout.strip() or platform.machine()


def run_survey(opts: Options) -> tuple[list[Cell], dict[str, object]]:
    lucid_info = probe("lucid", opts.timeout)
    ref_info = None if opts.no_ref else probe("ref", opts.timeout)
    if ref_info is not None and not ref_info.get("available"):
        print("the reference framework is not installed: timing Lucid alone", file=sys.stderr)
        ref_info = None
    jobs = [(w, d) for w in select_workloads(opts.only) for d in opts.devices]
    load_start = os.getloadavg()[0]
    print(
        f"load {load_start:.2f} at the start; {len(jobs)} cells x {opts.rounds} rounds",
        file=sys.stderr,
    )
    cells: list[Cell] = []
    load_max = load_start
    for number, (workload, device) in enumerate(jobs, 1):
        print(f"[{number}/{len(jobs)}] {device} {workload.name}", file=sys.stderr)
        cell, peak = run_job(workload, device, opts, ref_info)
        cells.append(cell)
        load_max = max(load_max, peak)
    meta: dict[str, object] = {
        "schema": SCHEMA,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lucid": lucid_info.get("version"),
        "ref": None if ref_info is None else ref_info.get("version"),
        "ref_threads": None if ref_info is None else ref_info.get("threads"),
        "machine": f"{chip_name()}, {platform.platform()}",
        "cores": os.cpu_count(),
        "rounds": opts.rounds,
        "warmup": opts.warmup,
        "iters": opts.iters,
        "load_start": load_start,
        "load_end": os.getloadavg()[0],
        "load_max": load_max,
    }
    return cells, meta


def format_header(meta: Mapping[str, object]) -> str:
    ref = meta.get("ref")
    return (
        f"lucid {meta.get('lucid')} vs ref {ref if ref else '(not run)'}"
        f" on {meta.get('machine')}, {meta.get('cores')} cores\n"
        f"{meta.get('rounds')} rounds, alternating who goes first; each cell is the median of "
        f"its round medians; load {_load(meta.get('load_start'))} at the start, "
        f"{_load(meta.get('load_end'))} at the end, {_load(meta.get('load_max'))} at most in a run"
    )


def _load(value: object) -> str:
    return f"{value:.2f}" if isinstance(value, int | float) else "?"


def list_workloads() -> str:
    width = max(len(name) for name in WORKLOADS)
    lines = []
    for w in WORKLOADS.values():
        cpu, metal = w.cpu_budget, w.metal_budget
        lines.append(
            f"{w.name:<{width}}  {w.kind:<5}  warmup/iters cpu {cpu[0]}/{cpu[1]}, "
            f"metal {metal[0]}/{metal[1]}  {w.summary}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    opts = parse_args(argv)
    if opts.mode == "worker":
        return run_worker(opts)
    if opts.mode == "probe" and opts.framework is not None:
        return run_probe(opts.framework)
    if opts.mode == "list":
        print(list_workloads())
        return 0
    baseline: list[Cell] = []
    if opts.compare_path is not None:
        try:
            baseline = load_report(opts.compare_path)
        except (OSError, ValueError) as exc:  # unreadable, or not JSON, or not a report
            print(f"cannot read the baseline {opts.compare_path}: {exc}", file=sys.stderr)
            return 2
    cells, meta = run_survey(opts)
    print(format_header(meta))
    print()
    print(format_table(cells, opts.limit))
    status = 0
    broken = [c.key for c in cells if c.lucid_ms is None]
    if broken:
        print(f"\nLucid produced no time for: {', '.join(broken)}")
        status = 1
    if opts.json_path is not None:
        report = {**meta, "cells": [cell_to_json(c) for c in sort_cells(cells)]}
        opts.json_path.write_text(json.dumps(report, indent=2) + "\n")
    if opts.compare_path is not None:
        result = compare(baseline, cells, opts.threshold)
        print(format_comparison(result, opts.compare_path.name))
        status = 1 if result.failed else status
    return status


if __name__ == "__main__":
    sys.exit(main())
