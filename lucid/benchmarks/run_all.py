"""
benchmarks/run_all.py — benchmark suite runner and baseline regression checker.

Usage:
    # Run all benchmarks and print summary tables:
    python -m lucid.benchmarks.run_all

    # Run a single benchmark suite (ops, transfer, train, models):
    python -m lucid.benchmarks.run_all --suite models

    # Save current results as the new baseline.  ``--suite all`` (the default) replaces the
    # whole file; a single suite is merged in and the other suites' entries are kept:
    python -m lucid.benchmarks.run_all --save
    python -m lucid.benchmarks.run_all --suite train --save

    # Compare current results against saved baseline (fail if > threshold%):
    python -m lucid.benchmarks.run_all --check [--threshold 15]

    # ...and fail as well when some metric or suite has no baseline entry to be compared with:
    python -m lucid.benchmarks.run_all --check --strict

Baseline file (``baseline/baseline.json``)::

    {
      "commit": "<sha>", "date": "<iso>", "machine": {...},    # the latest save, of any suite
      "suites": {"<suite>": {"commit": ..., "date": ..., "machine": ...}, ...},
      "notes": [...],                                          # optional
      "results": {"<suite>/<case>/<metric>": <number>, ...}
    }

* A result key starts with the name of the suite that produced it (``ops/``, ``transfer/``,
  ``train/``, ``models/``); that prefix is how a partial save knows which entries it owns.
* ``suites`` is the provenance of each suite's entries.  The top-level ``commit`` / ``date`` /
  ``machine`` stay as the stamp of the most recent save so older readers keep working; they
  describe only the suites that save re-recorded, not the whole file.  A file written before
  ``suites`` existed is read as "every suite present was recorded at the top-level stamp".
* ``--suite all --save`` writes a fresh file: every suite re-recorded, ``notes`` dropped.
  ``--suite X --save`` drops the old ``X/*`` entries (a renamed case must not linger), adds the
  new ones, stamps ``suites["X"]`` and leaves every other suite untouched.  It refuses when the
  run produced nothing for ``X`` (for example ``transfer`` without Metal) instead of erasing it.
* ``notes`` explain a baseline that cannot be trusted yet.  Each is a string, which applies to
  the whole file and survives a partial save, or ``{"suites": [...], "text": "..."}``, which
  names the suites it is about: a partial save of ``X`` removes ``X`` from that list and drops
  the note once the list is empty.  ``--check`` prints every note before the comparison.
* ``--check`` compares only the keys both sides have, and reports what is left over after the
  comparison: current metrics the baseline has no entry for (naming the suites with none at all),
  and baseline entries of the selected suites that the run did not produce (a renamed or deleted
  case, or a suite that could not run).  Suites left out by ``--suite`` are not a gap.
  ``--strict`` turns either gap into a failure.  A run that compared nothing never passes.
  Exit codes of ``--check``: 0 clean, 1 regressions, 2 no usable comparison (no baseline, or
  nothing compared), 3 ``--strict`` and something went uncompared, 4 unclassified metrics.
* Every metric name ends in a suffix of ``_METRIC_CLASSES``.  Latency and throughput are gated;
  informational ones (tail latency and overhead ratios, too noisy to gate) are recorded and
  counted by ``--check`` but never judged, and are not a gap.  A name in no class fails
  ``--check`` and is refused by ``--save``.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from lucid.benchmarks import bench_models, bench_ops, bench_train, bench_transfer

_BASELINE_DIR = os.path.join(os.path.dirname(__file__), "baseline")
_BASELINE_PATH = os.path.join(_BASELINE_DIR, "baseline.json")
_DEFAULT_THRESHOLD = 15.0  # percent
_COVERAGE_LIST_LIMIT = 20  # keys named per list in the coverage report; the rest are only counted
_EXIT_NO_COMPARISON = 2  # no baseline, or nothing in the run could be compared with it
_EXIT_UNCOVERED = 3  # --strict, and a current metric or baseline entry had no counterpart
_EXIT_UNCLASSIFIED = 4  # a metric in no class: nobody decided whether to gate it


class MetricClass(Enum):
    """How ``--check`` judges a metric."""

    LATENCY = "latency"  # gated, higher is worse
    THROUGHPUT = "throughput"  # gated, lower is worse
    INFORMATIONAL = "informational"  # recorded, never judged


#: Metric-name suffix -> class.  A suffix is the whole last segment of a key (``.../tok_s``) or
#: follows an underscore in it (``.../step_tok_s``).
_METRIC_CLASSES: dict[str, MetricClass] = {
    "median_us": MetricClass.LATENCY,
    "mean_us": MetricClass.LATENCY,
    "median_ms": MetricClass.LATENCY,
    "mean_ms": MetricClass.LATENCY,
    "gbps": MetricClass.THROUGHPUT,
    "samples_sec": MetricClass.THROUGHPUT,
    "tok_s": MetricClass.THROUGHPUT,
    "p95_us": MetricClass.INFORMATIONAL,
    "p95_ms": MetricClass.INFORMATIONAL,
    "overhead_pct": MetricClass.INFORMATIONAL,
}


class BaselineError(ValueError):
    """The baseline file is unusable, or a run cannot be merged into it; nothing was written."""


class _Suite(Protocol):
    """A benchmark module: ``run`` returns every result key under ``"<suite name>/"``."""

    def run(self, verbose: bool = True) -> dict[str, object]: ...


#: Suite name -> module.  The name is also the key prefix a suite owns in the baseline.
_SUITES: dict[str, _Suite] = {
    "ops": bench_ops,
    "transfer": bench_transfer,
    "train": bench_train,
    "models": bench_models,
}


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def run_all(verbose: bool = True, suite: str = "all") -> dict[str, object]:
    """Run selected benchmark suites and return a flat results dict."""
    results: dict[str, object] = {}
    for name, module in _SUITES.items():
        if suite in ("all", name):
            results.update(module.run(verbose=verbose))
    return results


def _stamp() -> dict[str, object]:
    """Who recorded a run: commit, time and machine."""
    return {
        "commit": _git_sha(),
        "date": _now_iso(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
    }


def _write_json(payload: Mapping[str, object], path: str) -> None:
    """Write ``payload`` so a failed write leaves the file at ``path`` as it was."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_json(results: dict[str, object], path: str) -> None:
    """Write this run on its own — the nightly job keeps one per night."""
    _write_json({**_stamp(), "results": results}, path)
    print(f"\n   Results written → {path}")


# ── baseline file ─────────────────────────────────────────────────────────────


def _suite_of(key: str) -> str | None:
    """The suite that owns a result key (its leading path segment), or None."""
    head, sep, _ = key.partition("/")
    return head if sep and head in _SUITES else None


def _suites_in(results: Mapping[str, object]) -> list[str]:
    present = {_suite_of(key) for key in results}
    return [name for name in _SUITES if name in present]


def _results_of(payload: Mapping[str, object]) -> dict[str, object]:
    results = payload.get("results")
    if not isinstance(results, dict):
        raise BaselineError("not a baseline file (no top-level 'results' object)")
    return results


def _load_baseline(path: str) -> dict[str, object] | None:
    """The parsed baseline file, None if there is none; BaselineError if it is not one."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise BaselineError(f"{path}: not a baseline file (the top level is not an object)")
    _results_of(payload)
    return payload


def _suite_stamps(baseline: Mapping[str, object]) -> dict[str, object]:
    """Each suite's stamp.  A file from before ``suites`` existed was recorded in one go."""
    suites = baseline.get("suites")
    if isinstance(suites, dict):
        return dict(suites)
    stamp = {k: baseline[k] for k in ("commit", "date", "machine") if k in baseline}
    return {name: dict(stamp) for name in _suites_in(_results_of(baseline))}


def _describe_stamps(stamps: Mapping[str, object]) -> list[str]:
    return [
        f"{name}@{stamp.get('commit', 'unknown') if isinstance(stamp, dict) else 'unknown'}"
        for name, stamp in stamps.items()
    ]


def _note_suites(note: object) -> list[str] | None:
    """The suites a note is about; None for a note about the file as a whole."""
    suites = note.get("suites") if isinstance(note, dict) else None
    if isinstance(suites, list) and all(isinstance(s, str) for s in suites):
        return suites
    return None


def _notes_of(baseline: Mapping[str, object]) -> list[object]:
    notes = baseline.get("notes")
    if notes is None:
        return []
    return notes if isinstance(notes, list) else [notes]


def prune_notes(notes: list[object], suite: str) -> list[object]:
    """The notes that still hold once ``suite`` has been re-recorded.

    A note that named only ``suite`` is resolved and goes; one that named more keeps the others;
    a note that names no suite is about the whole file and stays.
    """
    kept: list[object] = []
    for note in notes:
        suites = _note_suites(note)
        if not isinstance(note, dict) or suites is None or suite not in suites:
            kept.append(note)
            continue
        left = [s for s in suites if s != suite]
        if left:
            kept.append({**note, "suites": left})
    return kept


def _format_note(note: object) -> str:
    suites = _note_suites(note)
    if isinstance(note, dict) and suites is not None:
        return f"[{', '.join(suites)}] {note.get('text', '')}"
    return str(note)


def build_baseline(
    results: Mapping[str, object],
    suite: str,
    existing: Mapping[str, object] | None,
    stamp: Mapping[str, object],
) -> dict[str, object]:
    """The baseline file after saving ``results`` of ``suite`` over ``existing``.

    ``suite == "all"`` is a fresh file.  A single suite replaces its own entries and keeps the
    rest of ``existing``; BaselineError (and nothing to write) if the run cannot be merged or
    holds an unclassified metric.
    """
    unclassified = _unclassified(results)
    if unclassified:
        raise BaselineError(
            f"unclassified metric(s), add their suffix to _METRIC_CLASSES: {unclassified[:5]}"
        )
    if suite == "all":
        stamps = {name: dict(stamp) for name in _suites_in(results)}
        return {**stamp, "suites": stamps, "results": dict(results)}
    if suite not in _SUITES:
        raise BaselineError(f"unknown suite {suite!r}; expected one of {sorted(_SUITES)}")
    if not results:
        raise BaselineError(f"suite {suite!r} produced no results; the baseline is left as it was")
    stray = sorted(key for key in results if _suite_of(key) != suite)
    if stray:
        raise BaselineError(f"suite {suite!r} produced keys outside '{suite}/': {stray[:3]}")

    old_results = _results_of(existing) if existing is not None else {}
    old_stamps = _suite_stamps(existing) if existing is not None else {}
    merged: dict[str, object] = {**stamp, "suites": {**old_stamps, suite: dict(stamp)}}
    notes = prune_notes(_notes_of(existing) if existing is not None else [], suite)
    if notes:
        merged["notes"] = notes
    kept = {k: v for k, v in old_results.items() if _suite_of(k) != suite}
    merged["results"] = {**kept, **results}
    return merged


def save_baseline(results: dict[str, object], suite: str = "all") -> None:
    """Record ``results`` (the output of ``run_all(suite=suite)``) as the baseline."""
    existing = _load_baseline(_BASELINE_PATH) if suite != "all" else None
    payload = build_baseline(results, suite, existing, _stamp())
    _write_json(payload, _BASELINE_PATH)
    commit = payload["commit"]
    if suite == "all":
        print(f"\n✅ Baseline saved → {_BASELINE_PATH}  (commit {commit})")
        return
    kept = [name for name in _suites_in(_results_of(payload)) if name != suite]
    print(
        f"\n✅ Baseline updated → {_BASELINE_PATH}  (suite '{suite}' re-recorded at commit "
        f"{commit}; kept: {', '.join(kept) if kept else 'none'})"
    )
    for note in _notes_of(payload):
        print(f"   note still open: {_format_note(note)}")


def _metric_suffix(key: str) -> str | None:
    """The suffix of ``_METRIC_CLASSES`` that the metric name of ``key`` ends in, or None."""
    name = key.rsplit("/", 1)[-1]
    return next((s for s in _METRIC_CLASSES if name == s or name.endswith(f"_{s}")), None)


def _metric_class(key: str) -> MetricClass | None:
    suffix = _metric_suffix(key)
    return None if suffix is None else _METRIC_CLASSES[suffix]


def _unclassified(results: Mapping[str, object]) -> list[str]:
    return [key for key in results if _metric_class(key) is None]


def _regression_pct(
    key: str, cur_val: object, base_val: object
) -> tuple[float, float, float, str] | None:
    """Return ``(base_f, cur_f, regression_pct, raw_pct_str)`` for gated, numeric keys.

    ``regression_pct > 0`` means slower/worse; ``regression_pct < 0`` means faster/better.
    """
    if not isinstance(cur_val, (int, float)) or not isinstance(base_val, (int, float)):
        return None
    base_f, cur_f = float(base_val), float(cur_val)
    if base_f == 0.0:
        return None
    raw_pct = (cur_f - base_f) / base_f * 100.0
    kind = _metric_class(key)
    if kind is MetricClass.LATENCY:
        return base_f, cur_f, raw_pct, f"{raw_pct:+.1f}%"
    if kind is MetricClass.THROUGHPUT:
        return base_f, cur_f, -raw_pct, f"{raw_pct:+.1f}%"
    return None


def _partition(
    current: Mapping[str, object], baseline: Mapping[str, object]
) -> tuple[list[str], list[str]]:
    """Split ``current``'s keys into those ``baseline`` has an entry for and those it has none for.

    The one place that matches keys: the regression check and the comparison table walk the first
    list, the coverage report names the second — with the arguments swapped, for the baseline
    entries a run did not produce.
    """
    covered: list[str] = []
    uncovered: list[str] = []
    for key in current:
        (covered if key in baseline else uncovered).append(key)
    return covered, uncovered


def check_regressions(
    current: dict[str, object], baseline: dict[str, object], threshold_pct: float
) -> list[str]:
    """Return a list of human-readable regression strings (empty = no regressions)."""
    regressions: list[str] = []
    for key in _partition(current, baseline)[0]:
        stat = _regression_pct(key, current[key], baseline[key])
        if stat is not None and stat[2] > threshold_pct:
            base_f, cur_f, _, pct_str = stat
            regressions.append(
                f"  ❌  {key}: {base_f:.2f} → {cur_f:.2f} ({pct_str}  >  {threshold_pct:.0f}% limit)"
            )
    return regressions


@dataclass(frozen=True)
class Coverage:
    """How much of a check was a comparison, and what was left out on either side."""

    compared: int  # metrics a regression verdict could be given for
    metrics: tuple[str, ...]  # current metrics the baseline has no entry for, in run order
    suites: tuple[str, ...]  # suites the run measured and the baseline has no entry of at all
    missing: tuple[str, ...]  # baseline entries of the selected suites the run did not produce
    informational: tuple[str, ...]  # on both sides, never judged by design; not a gap
    unclassified: tuple[str, ...]  # current metrics whose name is in no class

    @property
    def complete(self) -> bool:
        return not self.metrics and not self.missing


def check_coverage(
    current: Mapping[str, object], baseline: Mapping[str, object], suite: str = "all"
) -> Coverage:
    """What ``check_regressions`` could and could not compare in a run of ``suite``."""
    covered, uncovered = _partition(current, baseline)
    compared = sum(_regression_pct(k, current[k], baseline[k]) is not None for k in covered)
    recorded = set(_suites_in(baseline))
    bare = tuple(name for name in _suites_in(current) if name not in recorded)
    selected = {k: v for k, v in baseline.items() if suite in ("all", _suite_of(k))}
    _, missing = _partition(selected, current)
    informational = tuple(k for k in covered if _metric_class(k) is MetricClass.INFORMATIONAL)
    unclassified = tuple(_unclassified(current))
    return Coverage(compared, tuple(uncovered), bare, tuple(missing), informational, unclassified)


def _print_keys(keys: list[str] | tuple[str, ...]) -> None:
    """The first ``_COVERAGE_LIST_LIMIT`` of ``keys``, and how many were left out."""
    for key in keys[:_COVERAGE_LIST_LIMIT]:
        print(f"    - {key}")
    if len(keys) > _COVERAGE_LIST_LIMIT:
        print(f"    ... and {len(keys) - _COVERAGE_LIST_LIMIT} more not listed")


def print_coverage(coverage: Coverage, total: int) -> None:
    """Say which of the ``total`` current metrics and of the baseline entries went uncompared."""
    print("\n── Coverage vs baseline ────────────────────────────")
    if coverage.complete:
        print(f"  All {total} current metric(s) have a baseline entry.")
    if coverage.informational:
        suffixes = sorted({str(_metric_suffix(key)) for key in coverage.informational})
        print(
            f"  {len(coverage.informational)} entry(ies) on both sides are informational only, "
            f"not gated: {', '.join(suffixes)}."
        )
    if coverage.unclassified:
        print(f"  ❌  {len(coverage.unclassified)} unclassified metric(s), in no class:")
        _print_keys(coverage.unclassified)
    if coverage.metrics:
        print(
            f"  ⚠️  {len(coverage.metrics)} current metric(s) have no baseline entry "
            "(not compared)."
        )
    if coverage.suites:
        print("  Suites with no baseline entries at all:")
        for name in coverage.suites:
            count = sum(1 for key in coverage.metrics if _suite_of(key) == name)
            print(f"    - {name} ({count} metric(s))")
    rest = [key for key in coverage.metrics if _suite_of(key) not in coverage.suites]
    if rest:
        print("  Metrics with no baseline entry:")
        _print_keys(rest)
    if coverage.metrics:
        print("  Record them with --save (or --suite <name> --save).")
    if coverage.missing:
        print(f"  ⚠️  {len(coverage.missing)} baseline entry(ies) were not produced by this run.")
        print("  Baseline entries not produced (renamed or deleted case, or it could not run):")
        _print_keys(coverage.missing)


def print_comparison(
    current: dict[str, object], baseline: dict[str, object], threshold_pct: float
) -> list[str]:
    regressions = check_regressions(current, baseline, threshold_pct)
    improvements: list[str] = []
    for key in _partition(current, baseline)[0]:
        stat = _regression_pct(key, current[key], baseline[key])
        if stat is not None and stat[2] < -threshold_pct:
            base_f, cur_f, _, pct_str = stat
            improvements.append(f"  ✅  {key}: {base_f:.2f} → {cur_f:.2f} ({pct_str})")

    print(f"\n── Comparison vs baseline (threshold={threshold_pct:.0f}%) ────────")
    if improvements:
        print("Improvements:")
        for s in improvements:
            print(s)
    if regressions:
        print("Regressions:")
        for s in regressions:
            print(s)
    if not improvements and not regressions:
        print("  No significant changes (all within threshold).")
    return regressions


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lucid performance benchmark suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite",
        choices=("all", *_SUITES),
        default="all",
        help="Benchmark suite to run (default: all)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help=(
            "Save results as the baseline (baseline/baseline.json): --suite all replaces the "
            "file, a single suite is merged into it and keeps the other suites' entries"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare results against the saved baseline and report regressions",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "With --check: also exit non-zero when a current metric or suite has no baseline "
            "entry, or a baseline entry of the selected suites was not produced "
            f"(exit code {_EXIT_UNCOVERED})"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=_DEFAULT_THRESHOLD,
        metavar="PCT",
        help=f"Regression threshold in %% (default: {_DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="Also write this run's results (with commit and machine) to PATH",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-suite tables (only print comparison/summary)",
    )
    return parser


def _run_check(
    results: dict[str, object], threshold: float, strict: bool = False, suite: str = "all"
) -> None:
    payload = _load_baseline(_BASELINE_PATH)
    if payload is None:
        print(f"\n⚠️  Baseline not found: {_BASELINE_PATH}")
        print("   Run with --save first to establish a baseline.")
        sys.exit(_EXIT_NO_COMPARISON)
    print(f"\n   Baseline commit: {payload.get('commit', 'unknown')}")
    if "suites" in payload:
        print("   Recorded per suite: " + ", ".join(_describe_stamps(_suite_stamps(payload))))
    notes = _notes_of(payload)
    if notes:
        print("\n   Baseline notes (read these before trusting a regression):")
        for note in notes:
            print(f"   - {_format_note(note)}")
    baseline = _results_of(payload)
    regressions = print_comparison(results, baseline, threshold)
    coverage = check_coverage(results, baseline, suite)
    print_coverage(coverage, len(results))
    if coverage.unclassified:
        print(f"\n💥 {len(coverage.unclassified)} unclassified metric(s); see _METRIC_CLASSES.")
        sys.exit(_EXIT_UNCLASSIFIED)
    if not coverage.compared:
        print(f"\n💥 Nothing was compared: {len(results)} metric(s) produced, none comparable.")
        sys.exit(_EXIT_NO_COMPARISON)
    if regressions:
        print(f"\n💥 {len(regressions)} regression(s) detected.")
        sys.exit(1)
    if strict and not coverage.complete:
        gap = len(coverage.metrics) + len(coverage.missing)
        print(f"\n💥 --strict: {gap} metric(s) were not compared.")
        sys.exit(_EXIT_UNCOVERED)
    print("\n✅ No regressions detected.")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.strict and not args.check:
        parser.error("--strict only applies to --check")
    verbose = not args.quiet

    print(f"\n{'='*62}")
    print(f"  Lucid benchmark suite  |  commit {_git_sha()}  |  {_now_iso()}")
    print(f"{'='*62}")

    results = run_all(verbose=verbose, suite=args.suite)
    if args.json:
        save_json(results, args.json)
    try:
        if args.save:
            save_baseline(results, args.suite)
            return
        if args.check:
            _run_check(results, args.threshold, strict=args.strict, suite=args.suite)
            return
    except (BaselineError, json.JSONDecodeError) as exc:  # say so; the file is untouched
        print(f"\n⚠️  {exc}")
        sys.exit(2)

    print(f"\n── Summary ({len(results)} metrics) ──────────────────────────────────")
    for key in sorted(results):
        val = results[key]
        print(f"  {key}: {val:.3f}" if isinstance(val, float) else f"  {key}: {val}")
    print("\nRun with --save to store as baseline, --check to compare.\n")


if __name__ == "__main__":
    main()
