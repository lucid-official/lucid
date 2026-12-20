"""Unit tests for ``tools/bench_vs_ref.py``.

The statistics, the flags, the comparison, the table, the command line and the driver's reading
of a worker are all pure and are tested as such.  The workloads are built and stepped twice at
toy shapes, on every device the host has, so a renamed op or a wrong argument fails here and
not an hour into a survey.  Nothing is timed.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tools import bench_vs_ref as bench
from tools._bench_vs_ref_workloads import FULL, REPO_ROOT, WORKLOADS, Adapter, Shapes, gpt_train

TOY = Shapes(
    conv_x=(2, 3, 8, 8),
    conv_w=(4, 3, 3, 3),
    bn_x=(2, 3, 8, 8),
    matmul_n=16,
    skinny=(8, 6, 12),
    sdpa=(2, 2, 8, 4),
    layer_norm=(2, 4, 6),
    scores=(2, 2, 8, 8),
    plane=(16, 16),
    mean_3d=(4, 8, 6),
    argmax_3d=(4, 8, 6),
    pool_x=(2, 3, 9, 9),
)
MICRO = [name for name, w in WORKLOADS.items() if w.kind == "micro"]


def cell(
    workload: str,
    lucid: tuple[float, ...],
    ref: tuple[float, ...] = (),
    device: str = "cpu",
    notes: tuple[str, ...] = (),
) -> bench.Cell:
    return bench.Cell(workload, device, lucid, ref, notes)


# ── statistics and flags ──────────────────────────────────────────────────────


def test_median_of_rounds_is_the_median_not_the_mean() -> None:
    assert bench.median_of_rounds([10.0, 1.0, 2.0]) == 2.0
    assert bench.median_of_rounds([1.0, 3.0]) == 2.0


def test_median_of_no_rounds_is_an_error() -> None:
    with pytest.raises(ValueError, match="no rounds"):
        bench.median_of_rounds([])


def test_ratio_is_lucid_over_reference_and_absent_without_both() -> None:
    assert bench.ratio(3.0, 2.0) == 1.5
    assert bench.ratio(None, 2.0) is None
    assert bench.ratio(3.0, None) is None
    assert bench.ratio(3.0, 0.0) is None


def test_the_limit_is_exclusive() -> None:
    assert not bench.is_over(1.5, 1.5)
    assert bench.is_over(1.5001, 1.5)
    assert not bench.is_over(None, 1.5)


def test_spread_is_zero_for_one_round_and_relative_to_the_median() -> None:
    assert bench.spread([4.0]) == 0.0
    assert bench.spread([9.0, 10.0, 11.0]) == pytest.approx(0.2)


def test_geomean_skips_what_is_not_positive() -> None:
    assert bench.geomean([1.0, 4.0]) == pytest.approx(2.0)
    assert bench.geomean([]) is None


def test_rounds_alternate_who_goes_first() -> None:
    orders = [bench.round_order(r) for r in range(4)]
    assert orders[0] == orders[2] == ("lucid", "ref")
    assert orders[1] == orders[3] == ("ref", "lucid")


def test_budget_defaults_per_device_and_an_explicit_zero_warmup_is_kept() -> None:
    model = WORKLOADS["resnet18_train_b16_224"]
    assert bench.resolve_budget(model, "cpu", None, None) == model.cpu_budget
    assert bench.resolve_budget(model, "metal", None, None) == model.metal_budget
    assert bench.resolve_budget(model, "cpu", 0, 3) == (0, 3)


# ── cells ─────────────────────────────────────────────────────────────────────


def sample(framework: str, ms: float, params: int | None = None) -> bench.Sample:
    return bench.Sample(framework, "cpu", "w", 0, ms, 1.0, params)


def test_a_cell_is_the_median_of_its_round_medians() -> None:
    c = cell("w", (10.0, 30.0, 12.0), (5.0, 6.0, 40.0))
    assert c.lucid_ms == 12.0
    assert c.ref_ms == 6.0
    assert c.ratio == 2.0
    assert c.key == "cpu/w"


def test_a_cell_with_no_rounds_has_no_time_and_no_ratio() -> None:
    c = cell("w", ())
    assert (c.lucid_ms, c.ref_ms, c.ratio) == (None, None, None)


def test_build_cell_splits_samples_by_framework_and_notes_failures() -> None:
    failures = [bench.Failure("ref", "cpu", "w", 1, "exit 1: boom")]
    built = bench.build_cell(
        "w", "cpu", [sample("lucid", 2.0), sample("ref", 1.0), sample("lucid", 3.0)], failures
    )
    assert built.lucid_rounds == (2.0, 3.0)
    assert built.ref_rounds == (1.0,)
    assert built.notes == ("ref failed 1x: exit 1: boom",)


def test_build_cell_flags_models_whose_parameter_counts_differ() -> None:
    built = bench.build_cell(
        "w", "cpu", [sample("lucid", 1.0, 100), sample("ref", 1.0, 101)], [], ["a skip"]
    )
    assert built.notes[0] == "a skip"
    assert "parameter counts differ" in built.notes[1]
    same = bench.build_cell("w", "cpu", [sample("lucid", 1.0, 5), sample("ref", 1.0, 5)], [])
    assert same.notes == ()


def test_sort_puts_the_worst_ratio_first_and_the_ratioless_last() -> None:
    cells = [
        cell("fine", (1.0,), (1.0,)),
        cell("alone", (9.0,)),
        cell("worst", (5.0,), (1.0,)),
        cell("bad", (2.0,), (1.0,)),
    ]
    assert [c.workload for c in bench.sort_cells(cells)] == ["worst", "bad", "fine", "alone"]


# ── saved reports ─────────────────────────────────────────────────────────────


def test_cells_survive_a_json_round_trip_and_derived_fields_are_recomputed() -> None:
    original = cell("w", (1.0, 2.0, 3.0), (1.0, 1.0, 1.0), "metal", ("note",))
    raw = bench.cell_to_json(original)
    raw["ratio"] = 99.0  # a stale derived value must not be believed
    restored = bench.cell_from_json(json.loads(json.dumps(raw)))
    assert restored == original
    assert restored.ratio == 2.0


def test_a_report_must_name_its_schema(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"cells": []}))
    with pytest.raises(ValueError, match="not a bench_vs_ref report"):
        bench.load_report(path)
    path.write_text(json.dumps({"schema": bench.SCHEMA, "cells": [cell_json_with("lucid_rounds")]}))
    with pytest.raises(ValueError, match="non-number"):
        bench.load_report(path)


def cell_json_with(field: str) -> dict[str, object]:
    raw = bench.cell_to_json(cell("w", (1.0,)))
    raw[field] = ["fast"]
    return raw


# ── comparing runs ────────────────────────────────────────────────────────────


def test_a_slowdown_beyond_the_threshold_is_a_regression_judged_by_ratio() -> None:
    base = [cell("a", (10.0,), (10.0,)), cell("b", (10.0,), (10.0,))]
    now = [cell("a", (20.0,), (10.0,)), cell("b", (11.0,), (10.0,))]
    result = bench.compare(base, now, 0.15)
    assert [d.key for d in result.regressions] == ["cpu/a"]
    assert result.regressions[0].metric == "ratio"
    assert result.regressions[0].change == pytest.approx(1.0)
    assert result.failed


def test_a_slow_machine_is_not_a_regression_when_the_reference_slowed_too() -> None:
    base = [cell("a", (10.0,), (10.0,))]
    now = [cell("a", (30.0,), (30.0,))]
    assert not bench.compare(base, now, 0.15).failed


def test_without_a_reference_in_both_runs_lucid_time_is_the_judge() -> None:
    base = [cell("a", (10.0,))]
    now = [cell("a", (13.0,))]
    result = bench.compare(base, now, 0.15)
    assert result.regressions[0].metric == "lucid ms"
    mixed = bench.compare([cell("a", (10.0,), (10.0,))], now, 0.15)
    assert mixed.regressions[0].metric == "lucid ms"


def test_a_change_of_exactly_the_threshold_is_tolerated() -> None:
    result = bench.compare([cell("a", (10.0,))], [cell("a", (12.0,))], 1.0)
    assert not result.regressions
    assert bench.compare([cell("a", (10.0,))], [cell("a", (12.1,))], 0.2).regressions


def test_improvements_are_listed_but_do_not_fail() -> None:
    result = bench.compare([cell("a", (10.0,))], [cell("a", (5.0,))], 0.15)
    assert [d.key for d in result.improvements] == ["cpu/a"]
    assert not result.failed


def test_a_cell_that_stopped_running_fails_and_new_and_gone_cells_do_not() -> None:
    base = [cell("a", (10.0,)), cell("gone", (1.0,))]
    now = [cell("a", ()), cell("new", (1.0,))]
    result = bench.compare(base, now, 0.15)
    assert result.no_longer_runs == ("cpu/a",)
    assert result.only_baseline == ("cpu/gone",)
    assert result.only_current == ("cpu/new",)
    assert result.failed
    assert not bench.compare(base, [cell("a", (10.0,))], 0.15).failed


def test_regressions_are_sorted_worst_first() -> None:
    base = [cell("a", (10.0,)), cell("b", (10.0,))]
    now = [cell("a", (15.0,)), cell("b", (30.0,))]
    assert [d.key for d in bench.compare(base, now, 0.15).regressions] == ["cpu/b", "cpu/a"]


# ── the table ─────────────────────────────────────────────────────────────────


def test_the_table_flags_cells_over_the_limit_worst_first() -> None:
    cells = [
        cell("ok", (1.2,), (1.0,)),
        cell("slow", (3.0,), (1.0,), notes=("a note",)),
        cell("alone", (4.0,)),
    ]
    text = bench.format_table(cells, 1.5)
    rows = text.splitlines()
    data = [r for r in rows[1:] if r and not r.lstrip().startswith("#")][:3]
    assert [r.split()[0] for r in data] == ["slow", "ok", "alone"]
    assert "OVER 1.5x" in data[0] and "OVER" not in data[1] and "OVER" not in data[2]
    assert any(r.lstrip().startswith("# a note") for r in rows)
    assert "3 cells, 2 with a ratio, 1 over 1.5x" in text
    assert all(line == line.rstrip() for line in rows)


def test_the_comparison_names_each_regression() -> None:
    result = bench.compare([cell("a", (10.0,))], [cell("a", (20.0,))], 0.15)
    text = bench.format_comparison(result, "base.json")
    assert "base.json" in text and "cpu/a" in text and "+100%" in text
    clean = bench.format_comparison(bench.compare([], [], 0.15), "base.json")
    assert "no regression" in clean


# ── choosing workloads and reading the command line ───────────────────────────


def test_only_selects_by_name_part_and_by_kind_in_registry_order() -> None:
    assert [w.name for w in bench.select_workloads(["matmul"])] == [
        "matmul2048_fwd",
        "matmul2048_fwdbwd",
        "matmul_skinny_fwd",
    ]
    assert {w.kind for w in bench.select_workloads(["model"])} == {"model"}
    assert len(bench.select_workloads([])) == len(WORKLOADS)
    both = bench.select_workloads(["sdpa_fwdbwd", "conv2d_fwd", "sdpa_fwdbwd"])
    assert [w.name for w in both] == ["conv2d_fwd", "sdpa_fwdbwd"]


def test_only_that_matches_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="matches no workload"):
        bench.select_workloads(["matmull"])


def test_names_may_be_comma_or_space_separated() -> None:
    assert bench.split_names(["conv2d,matmul", "sdpa", ""]) == ("conv2d", "matmul", "sdpa")
    assert bench.parse_args(["--only", "conv2d,matmul", "sdpa"]).only == (
        "conv2d",
        "matmul",
        "sdpa",
    )


def test_the_defaults() -> None:
    opts = bench.parse_args([])
    assert (opts.mode, opts.devices, opts.rounds) == ("survey", ("cpu", "metal"), 3)
    assert (opts.limit, opts.threshold, opts.no_ref) == (1.5, 0.15, False)
    assert (opts.warmup, opts.iters, opts.json_path, opts.compare_path) == (None, None, None, None)


def test_options_are_read() -> None:
    opts = bench.parse_args(
        ["--device", "metal", "--rounds", "5", "--warmup", "0", "--iters", "7", "--no-ref"]
        + ["--limit", "2", "--threshold", "0.3", "--json", "a.json", "--compare", "b.json"]
    )
    assert opts.devices == ("metal",)
    assert (opts.rounds, opts.warmup, opts.iters) == (5, 0, 7)
    assert (opts.limit, opts.threshold, opts.no_ref) == (2.0, 0.3, True)
    assert (opts.json_path, opts.compare_path) == (Path("a.json"), Path("b.json"))
    assert bench.parse_args(["--list"]).mode == "list"


@pytest.mark.parametrize(
    "argv",
    [
        ["--rounds", "0"],
        ["--iters", "0"],
        ["--warmup", "-1"],
        ["--threshold", "0"],
        ["--device", "gpu"],
        ["--only", "nothing_like_this"],
        ["--worker", "--framework", "lucid", "--workload", "sdpa_fwd"],  # two devices
        ["--worker", "--device", "cpu", "--workload", "sdpa_fwd"],  # no framework
    ],
)
def test_bad_arguments_exit_with_a_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        bench.parse_args(argv)
    assert caught.value.code == 2


def test_a_worker_is_told_everything_it_needs() -> None:
    opts = bench.parse_args(
        ["--worker", "--framework", "ref", "--device", "cpu", "--workload", "sdpa_fwd"]
    )
    assert (opts.mode, opts.framework, opts.workload, opts.devices) == (
        "worker",
        "ref",
        "sdpa_fwd",
        ("cpu",),
    )


# ── the registry ──────────────────────────────────────────────────────────────


def test_the_registry_covers_the_scorecard_workloads() -> None:
    names = set(WORKLOADS)
    assert {
        "resnet18_train_b16_224",
        "gpt2s_train_b4_t256",
        "vit_b16_infer_b16",
        "gptsmall_train_b32_t64",
    } <= names
    for family in ("conv2d", "batch_norm", "matmul2048", "matmul_skinny", "sdpa", "layer_norm"):
        assert any(n.startswith(family) for n in names), family
    for backward in ("conv2d", "sdpa", "softmax", "layer_norm", "max_pool2d"):
        assert {f"{backward}_fwd", f"{backward}_fwdbwd"} <= names
    assert {"sum_all", "mean_last_3d", "argmax_strided", "avg_pool2d_fwd"} <= names


def test_every_workload_has_a_kind_a_summary_and_a_positive_budget() -> None:
    for name, w in WORKLOADS.items():
        assert w.name == name
        assert w.kind in {"micro", "model"}
        assert w.summary
        assert all(n >= 1 for n in (w.cpu_budget[1], w.metal_budget[1]))
        assert all(n >= 0 for n in (w.cpu_budget[0], w.metal_budget[0]))


def test_the_default_shapes_are_what_the_summaries_describe() -> None:
    assert FULL.conv_x[1] == FULL.conv_w[1], "the conv weight must take the input's channels"
    assert FULL.skinny[0] != FULL.skinny[2], "skinny means the matrix is not square"
    assert "[2048,2048]" in WORKLOADS["matmul2048_fwd"].summary


# ── building the workloads, at toy shapes ─────────────────────────────────────


@pytest.mark.parametrize("name", MICRO)
def test_every_micro_workload_builds_and_steps_on_lucid(name: str, device: str) -> None:
    built = WORKLOADS[name].build(Adapter("lucid", device, TOY))
    built.step()
    built.step()


@pytest.mark.parametrize("name", MICRO)
def test_every_micro_workload_builds_and_steps_on_the_reference(name: str, ref: ModuleType) -> None:
    built = WORKLOADS[name].build(Adapter("ref", "cpu", TOY))
    built.step()
    built.step()


@pytest.mark.parametrize("framework", ["lucid", "ref"])
def test_the_gpt_trains_at_toy_size_and_counts_the_same_parameters(
    framework: str, device: str, request: pytest.FixtureRequest
) -> None:
    if framework == "ref":
        request.getfixturevalue("ref")
        device = "cpu"
    built = gpt_train(16, 2, 1, 32, 8, 2)(Adapter(framework, device))
    built.step()
    built.step()
    # embedding 32x16, one block (two norms 2x16, qkv 16x48+48, proj 16x16+16, ffn 16x64+64
    # and 64x16+16), a final norm 2x16, a bias-free head 16x32, and the 1x8x16 position table
    expected = 32 * 16 + (2 * 16 * 2 + 16 * 48 + 48 + 16 * 16 + 16 + 16 * 64 + 64 + 64 * 16 + 16)
    expected += 2 * 16 + 16 * 32 + 8 * 16
    assert built.params == expected


def test_a_lucid_adapter_refuses_an_unknown_framework_or_device() -> None:
    with pytest.raises(ValueError, match="framework"):
        Adapter("other", "cpu")
    with pytest.raises(ValueError, match="device"):
        Adapter("lucid", "tpu")


# ── the driver's side of a worker ─────────────────────────────────────────────

RECORD = {"framework": "lucid", "device": "cpu", "workload": "w", "median_ms": 1.5, "load": 2.0}


def test_the_last_marked_line_is_the_workers_answer() -> None:
    out = f"noise\n{bench.RESULT_PREFIX}{json.dumps({'a': 1})}\n{bench.RESULT_PREFIX}{json.dumps(RECORD)}\n"
    assert bench.parse_worker_output(out) == RECORD
    assert bench.parse_worker_output("only noise\n") is None
    with pytest.raises(ValueError):
        bench.parse_worker_output(f"{bench.RESULT_PREFIX}[1]")


def test_a_record_becomes_a_sample() -> None:
    got = bench.sample_from_record({**RECORD, "params": 7}, 2)
    assert got == bench.Sample("lucid", "cpu", "w", 2, 1.5, 2.0, 7)
    assert bench.sample_from_record(RECORD, 0).params is None
    with pytest.raises(ValueError, match="median_ms"):
        bench.sample_from_record({**RECORD, "median_ms": "fast"}, 0)


def child(code: str, timeout: float = 30.0) -> tuple[dict[str, object] | None, str]:
    return bench.run_process([sys.executable, "-c", code], timeout)


def test_run_process_returns_the_record_a_child_prints() -> None:
    record, reason = child(f"print({bench.RESULT_PREFIX + json.dumps(RECORD)!r})")
    assert record == RECORD and reason == ""


def test_run_process_reports_why_a_child_has_no_record() -> None:
    record, reason = child("import sys; sys.stderr.write('Traceback\\nboom\\n'); sys.exit(3)")
    assert record is None and reason == "exit 3: boom"
    assert child("print('hello')") == (None, "printed no result")
    assert "unreadable result" in child(f"print({bench.RESULT_PREFIX + 'not json'!r})")[1]
    assert child("import time; time.sleep(30)", timeout=0.3)[1].startswith("timed out")


def test_the_driver_imports_neither_framework() -> None:
    code = "import sys, tools.bench_vs_ref; sys.exit('lucid' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=False).returncode == 0


# ── main, with the survey stubbed out ─────────────────────────────────────────


def stub_survey(monkeypatch: pytest.MonkeyPatch, cells: list[bench.Cell]) -> None:
    meta: dict[str, object] = {"schema": bench.SCHEMA, "lucid": "1", "ref": None, "rounds": 1}
    monkeypatch.setattr(bench, "run_survey", lambda opts: (cells, meta))


def test_main_lists_the_workloads(capsys: pytest.CaptureFixture[str]) -> None:
    assert bench.main(["--list"]) == 0
    assert "resnet18_train_b16_224" in capsys.readouterr().out


def test_main_without_a_reference_prints_lucid_times_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    stub_survey(monkeypatch, [cell("conv2d_fwd", (4.0,))])
    out = tmp_path / "out.json"
    assert bench.main(["--json", str(out)]) == 0
    assert "conv2d_fwd" in capsys.readouterr().out
    assert bench.load_report(out) == [cell("conv2d_fwd", (4.0,))]


def test_main_exits_one_when_lucid_produced_no_time(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub_survey(monkeypatch, [cell("conv2d_fwd", (), (1.0,), notes=("lucid failed 3x: x",))])
    assert bench.main([]) == 1
    assert "no time for: cpu/conv2d_fwd" in capsys.readouterr().out


def test_main_compare_exits_one_on_a_regression_and_zero_otherwise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    baseline = tmp_path / "base.json"
    stub_survey(monkeypatch, [cell("conv2d_fwd", (10.0,), (10.0,))])
    assert bench.main(["--json", str(baseline)]) == 0
    stub_survey(monkeypatch, [cell("conv2d_fwd", (10.5,), (10.0,))])
    assert bench.main(["--compare", str(baseline)]) == 0
    stub_survey(monkeypatch, [cell("conv2d_fwd", (20.0,), (10.0,))])
    assert bench.main(["--compare", str(baseline)]) == 1
    assert bench.main(["--compare", str(baseline), "--threshold", "2"]) == 0


def test_main_stops_before_the_survey_when_the_baseline_is_unreadable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbidden(opts: bench.Options) -> tuple[list[bench.Cell], dict[str, object]]:
        raise AssertionError("the survey must not start")

    monkeypatch.setattr(bench, "run_survey", forbidden)
    assert bench.main(["--compare", str(tmp_path / "missing.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert bench.main(["--compare", str(bad)]) == 2
