"""``run_all --save`` on one suite must not erase the others, and ``--check`` must show the notes (LCD-1159).

``save_baseline`` used to write a fresh file made only of the suites it had just run, so
``--suite train --save`` deleted every ops / transfer / models entry -- and ``--check`` skips a key
the baseline lacks, so the loss was invisible.  The suites here are stubs and the baseline is a
temporary file: nothing is timed and the committed ``baseline.json`` is never written.

* a partial save replaces its own suite and keeps the rest and their provenance;
* a full save replaces the file; a run that cannot be merged leaves the file as it was;
* notes: a partial save drops what it resolved, ``--check`` prints them before the regressions;
* the round trip through ``main`` shows the kept suites are still guarded;
* ``--check`` counts the current metrics and suites the baseline has no entry for, and ``--strict``
  turns that into a failure (LCD-1160);
* a check that compared nothing never passes, and baseline entries a run did not produce are
  reported too (LCD-1169);
* every metric name is latency, throughput or informational, and nothing else gets recorded or
  passes (LCD-1171).
"""

import json
import re
import sys
from pathlib import Path

import pytest

from lucid.benchmarks import bench_models, bench_ops, bench_train, bench_transfer, run_all

SUITES = ("ops", "transfer", "train", "models")


def results_of_suites() -> dict[str, dict[str, object]]:
    """Per suite, keys that ``--check`` compares (latency and throughput suffixes)."""
    return {
        "ops": {"ops/add/cpu_median_us": 10.0, "ops/add/gpu_median_us": 5.0},
        "transfer": {"transfer/1/h2d_gbps": 2.0},
        "train": {
            "train/bs64/cpu/forward_samples_sec": 100.0,
            "train/bs64/metal/full_step_median_ms": 8.0,
        },
        "models": {
            "models/gpt2/metal/step_median_ms": 20.0,
            "models/gpt2/metal/decode_tok_s": 400.0,
        },
    }


class FakeSuite:
    """Stands in for a benchmark module: ``run`` hands back fixed results and counts calls."""

    def __init__(self, results: dict[str, object]) -> None:
        self.results = results
        self.runs = 0

    def run(self, verbose: bool = True) -> dict[str, object]:
        self.runs += 1
        return dict(self.results)


@pytest.fixture
def suites(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeSuite]:
    fakes = {name: FakeSuite(res) for name, res in results_of_suites().items()}
    monkeypatch.setattr(run_all, "_SUITES", fakes)
    return fakes


@pytest.fixture
def baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "baseline" / "baseline.json"
    monkeypatch.setattr(run_all, "_BASELINE_PATH", str(path))
    return path


@pytest.fixture
def commit(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """``commit[0] = "x"`` sets the commit (and date) the next save is stamped with."""
    current = ["c0"]
    monkeypatch.setattr(run_all, "_git_sha", lambda: current[0])
    monkeypatch.setattr(run_all, "_now_iso", lambda: f"date-{current[0]}")
    return current


def record(suite: str) -> None:
    """What ``--suite <suite> --save`` does after the run."""
    run_all.save_baseline(run_all.run_all(verbose=False, suite=suite), suite)


def load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def entries(payload: dict[str, object]) -> dict[str, object]:
    results = payload["results"]
    assert isinstance(results, dict)
    return results


def stamp_commits(payload: dict[str, object]) -> dict[str, str]:
    """Suite -> the commit the baseline says recorded it."""
    recorded = payload["suites"]
    assert isinstance(recorded, dict)
    return {name: stamp["commit"] for name, stamp in recorded.items()}


def seed(path: Path, payload: dict[str, object]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path.read_bytes()


def main_exit(monkeypatch: pytest.MonkeyPatch, *args: str) -> int | None:
    """The exit code of ``run_all.main()`` for ``args``; None when it returns normally."""
    monkeypatch.setattr(sys, "argv", ["run_all", *args])
    try:
        run_all.main()
    except SystemExit as exit_info:
        code = exit_info.code
        assert code is None or isinstance(code, int)
        return code
    return None


class TestPartialSave:
    @pytest.mark.parametrize("suite", SUITES)
    def test_other_suites_survive(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str], suite: str
    ) -> None:
        record("all")
        before = load(baseline)
        commit[0] = "c1"
        suites[suite].results = {f"{suite}/fresh/case_median_us": 1.0}
        record(suite)
        after = load(baseline)

        old, new = entries(before), entries(after)
        for key, value in old.items():
            if not key.startswith(f"{suite}/"):
                assert new[key] == value
        assert {k: v for k, v in new.items() if k.startswith(f"{suite}/")} == {
            f"{suite}/fresh/case_median_us": 1.0
        }

    def test_only_the_named_suite_runs(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        record("all")
        record("train")
        assert {name: fake.runs for name, fake in suites.items()} == {
            "ops": 1,
            "transfer": 1,
            "train": 2,
            "models": 1,
        }

    def test_provenance_is_per_suite(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        record("all")
        commit[0] = "c1"
        record("train")
        payload = load(baseline)
        assert stamp_commits(payload) == {
            "ops": "c0",
            "transfer": "c0",
            "train": "c1",
            "models": "c0",
        }
        assert (payload["commit"], payload["date"]) == ("c1", "date-c1")

    def test_a_file_from_before_suites_existed_is_read_as_one_recording(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        legacy: dict[str, object] = {
            "commit": "old",
            "date": "date-old",
            "machine": {"platform": "legacy"},
            "results": {k: v for res in results_of_suites().values() for k, v in res.items()},
        }
        seed(baseline, legacy)
        commit[0] = "new"
        record("ops")
        payload = load(baseline)
        assert stamp_commits(payload) == {
            "ops": "new",
            "transfer": "old",
            "train": "old",
            "models": "old",
        }
        recorded = payload["suites"]
        assert isinstance(recorded, dict)
        assert recorded["train"]["machine"] == {"platform": "legacy"}

    def test_replaces_a_suite_instead_of_updating_its_keys(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        record("all")
        suites["ops"].results = {"ops/add/cpu_median_us": 99.0}
        record("ops")
        assert "ops/add/gpu_median_us" not in entries(load(baseline))

    def test_creates_the_file_when_there_is_none(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        record("models")
        payload = load(baseline)
        assert entries(payload) == results_of_suites()["models"]
        assert stamp_commits(payload) == {"models": "c0"}


class TestRefusals:
    """A run that cannot be merged says so and leaves the file byte-for-byte as it was."""

    def seeded(self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]) -> bytes:
        record("all")
        return baseline.read_bytes()

    def test_a_suite_with_no_results(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        before = self.seeded(suites, baseline, commit)
        suites["transfer"].results = {}
        with pytest.raises(ValueError, match="produced no results"):
            record("transfer")
        assert baseline.read_bytes() == before

    def test_keys_outside_the_suites_namespace(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        before = self.seeded(suites, baseline, commit)
        suites["train"].results = {"ops/add/cpu_median_us": 1.0}
        with pytest.raises(ValueError, match="outside 'train/'"):
            record("train")
        assert baseline.read_bytes() == before

    def test_an_existing_file_that_is_not_a_baseline(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        before = seed(baseline, {"commit": "x"})
        with pytest.raises(ValueError, match="not a baseline file"):
            record("ops")
        assert baseline.read_bytes() == before

    def test_a_write_that_fails_keeps_the_old_file(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        before = self.seeded(suites, baseline, commit)

        def fail(*_: object, **__: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(run_all.json, "dump", fail)
        with pytest.raises(OSError, match="disk full"):
            record("ops")
        assert baseline.read_bytes() == before
        assert [p.name for p in baseline.parent.iterdir()] == ["baseline.json"]

    def test_main_reports_it_instead_of_a_traceback(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        suites["transfer"].results = {}
        monkeypatch.setattr(sys, "argv", ["run_all", "--suite", "transfer", "--save", "--quiet"])
        with pytest.raises(SystemExit) as exit_info:
            run_all.main()
        assert exit_info.value.code == 2
        assert "produced no results" in capsys.readouterr().out
        assert not baseline.exists()

    @pytest.mark.parametrize("flag", ("--save", "--check"))
    def test_main_reports_a_corrupt_file_and_leaves_it(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        flag: str,
    ) -> None:
        baseline.parent.mkdir(parents=True)
        baseline.write_text("{ not json", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["run_all", "--suite", "ops", flag, "--quiet"])
        with pytest.raises(SystemExit) as exit_info:
            run_all.main()
        assert exit_info.value.code == 2
        assert baseline.read_text(encoding="utf-8") == "{ not json"
        assert "Expecting property name" in capsys.readouterr().out


class TestFullSave:
    def test_replaces_the_whole_file(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        seed(
            baseline,
            {
                "commit": "old",
                "date": "date-old",
                "machine": {},
                "notes": ["stale"],
                "results": {"ops/gone/cpu_median_us": 1.0, "misc/other_median_us": 2.0},
            },
        )
        commit[0] = "new"
        record("all")
        payload = load(baseline)
        assert entries(payload) == {
            k: v for r in results_of_suites().values() for k, v in r.items()
        }
        assert stamp_commits(payload) == dict.fromkeys(SUITES, "new")
        assert "notes" not in payload

    def test_replaces_a_file_it_could_not_have_merged(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        baseline.parent.mkdir(parents=True)
        baseline.write_text("{ not json", encoding="utf-8")
        record("all")
        assert set(stamp_commits(load(baseline))) == set(SUITES)


class TestNotes:
    def test_a_note_naming_only_the_recorded_suite_is_resolved(self) -> None:
        notes: list[object] = [{"suites": ["train"], "text": "t"}, {"suites": ["ops"], "text": "o"}]
        assert run_all.prune_notes(notes, "train") == [{"suites": ["ops"], "text": "o"}]

    def test_a_note_naming_several_keeps_the_others(self) -> None:
        notes: list[object] = [{"suites": ["train", "models"], "text": "both"}]
        assert run_all.prune_notes(notes, "train") == [{"suites": ["models"], "text": "both"}]
        assert run_all.prune_notes(run_all.prune_notes(notes, "train"), "models") == []

    def test_a_note_about_the_whole_file_stays(self) -> None:
        notes: list[object] = ["measured under load", {"text": "no suites named"}]
        assert run_all.prune_notes(notes, "train") == notes

    def test_partial_save_prunes_the_file(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        record("all")
        payload = load(baseline)
        payload["notes"] = [
            {"suites": ["train"], "text": "train is stale"},
            {"suites": ["train", "models"], "text": "both"},
            "whole file",
        ]
        seed(baseline, payload)
        record("train")
        assert load(baseline)["notes"] == [{"suites": ["models"], "text": "both"}, "whole file"]
        record("models")
        assert load(baseline)["notes"] == ["whole file"]

    def test_no_notes_key_once_every_note_is_resolved(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str]
    ) -> None:
        record("all")
        payload = load(baseline)
        payload["notes"] = [{"suites": ["ops"], "text": "o"}]
        seed(baseline, payload)
        record("ops")
        assert "notes" not in load(baseline)


class TestCheck:
    def seeded_with_notes(self, baseline: Path) -> None:
        seed(
            baseline,
            {
                "commit": "c0",
                "results": {"ops/add/cpu_median_us": 10.0},
                "notes": ["measured under load", {"suites": ["train"], "text": "train is stale"}],
            },
        )

    def test_notes_come_before_the_comparison_and_the_regressions(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self.seeded_with_notes(baseline)
        with pytest.raises(SystemExit) as exit_info:
            run_all._run_check({"ops/add/cpu_median_us": 50.0}, 15.0)
        out = capsys.readouterr().out
        assert exit_info.value.code == 1
        assert "measured under load" in out
        assert "[train] train is stale" in out
        assert out.index("train is stale") < out.index("Comparison vs baseline")
        assert out.index("train is stale") < out.index("Regressions:")

    def test_no_notes_no_notes_section(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        seed(baseline, {"commit": "c0", "results": {"ops/add/cpu_median_us": 10.0}})
        run_all._run_check({"ops/add/cpu_median_us": 10.0}, 15.0)
        assert "Baseline notes" not in capsys.readouterr().out

    def test_missing_baseline_exits_2(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            run_all._run_check({}, 15.0)
        assert exit_info.value.code == 2
        assert "Baseline not found" in capsys.readouterr().out


class TestRoundTrip:
    """``--save`` then ``--check`` through ``main``: a kept suite is still guarded."""

    @staticmethod
    def check(monkeypatch: pytest.MonkeyPatch, suite: str) -> int | None:
        return main_exit(monkeypatch, "--suite", suite, "--check", "--quiet")

    @staticmethod
    def save(monkeypatch: pytest.MonkeyPatch, suite: str) -> None:
        monkeypatch.setattr(sys, "argv", ["run_all", "--suite", suite, "--save", "--quiet"])
        run_all.main()

    @pytest.mark.parametrize("suite", ("all", *SUITES))
    def test_a_fresh_baseline_checks_clean(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
        suite: str,
    ) -> None:
        self.save(monkeypatch, "all")
        assert self.check(monkeypatch, suite) is None

    def test_a_partial_save_leaves_the_other_suites_regression_detectable(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self.save(monkeypatch, "all")
        suites["train"].results = {"train/bs64/cpu/forward_samples_sec": 120.0}
        self.save(monkeypatch, "train")

        assert self.check(monkeypatch, "train") is None
        suites["ops"].results = {"ops/add/cpu_median_us": 40.0}  # 4x slower than the baseline
        assert self.check(monkeypatch, "ops") == 1

        suites["ops"].results = {"ops/add/cpu_median_us": 10.0}
        suites["train"].results = {"train/bs64/cpu/forward_samples_sec": 10.0}
        assert self.check(monkeypatch, "train") == 1

    def test_the_notes_survive_a_partial_save_they_do_not_name(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self.save(monkeypatch, "all")
        payload = load(baseline)
        payload["notes"] = [{"suites": ["models"], "text": "models are stale"}]
        seed(baseline, payload)
        self.save(monkeypatch, "ops")
        capsys.readouterr()
        assert self.check(monkeypatch, "ops") is None
        assert "[models] models are stale" in capsys.readouterr().out


class TestCoverage:
    """``--check`` only compares keys the baseline has; the rest is counted, not skipped silently."""

    BASE: dict[str, object] = {"ops/add/cpu_median_us": 10.0, "ops/mul/cpu_median_us": 20.0}

    def test_an_uncovered_metric_is_counted_and_named(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        seed(baseline, {"commit": "c0", "results": self.BASE})
        current = {**self.BASE, "ops/sub/cpu_median_us": 30.0}
        coverage = run_all.check_coverage(current, self.BASE)
        assert coverage.metrics == ("ops/sub/cpu_median_us",)
        assert coverage.suites == ()
        assert not coverage.complete

        run_all._run_check(current, 15.0)  # no --strict: still returns, exit code unchanged
        out = capsys.readouterr().out
        assert "1 current metric(s) have no baseline entry" in out
        assert "- ops/sub/cpu_median_us" in out
        assert "Suites with no baseline entries" not in out

    def test_a_whole_uncovered_suite_is_named(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        seed(baseline, {"commit": "c0", "results": self.BASE})
        current = {
            **self.BASE,
            "train/bs64/cpu/forward_samples_sec": 100.0,
            "train/bs64/metal/full_step_median_ms": 8.0,
        }
        coverage = run_all.check_coverage(current, self.BASE)
        assert coverage.suites == ("train",)

        run_all._run_check(current, 15.0)
        out = capsys.readouterr().out
        assert "2 current metric(s) have no baseline entry" in out
        assert "Suites with no baseline entries at all" in out
        assert "- train (2 metric(s))" in out
        assert "train/bs64/cpu/forward_samples_sec" not in out  # the suite line covers them

    def test_a_suite_with_some_entries_is_not_a_missing_suite(self) -> None:
        coverage = run_all.check_coverage(
            {**self.BASE, "ops/sub/cpu_median_us": 30.0}, {"ops/add/cpu_median_us": 10.0}
        )
        assert coverage.suites == ()
        assert coverage.metrics == ("ops/mul/cpu_median_us", "ops/sub/cpu_median_us")

    def test_everything_covered(self, baseline: Path, capsys: pytest.CaptureFixture[str]) -> None:
        seed(baseline, {"commit": "c0", "results": self.BASE})
        assert run_all.check_coverage(self.BASE, self.BASE).complete

        run_all._run_check(dict(self.BASE), 15.0, strict=True)  # nothing to refuse
        out = capsys.readouterr().out
        assert "All 2 current metric(s) have a baseline entry." in out
        assert "have no baseline entry" not in out

    def test_the_report_names_what_check_regressions_skips(self) -> None:
        """One key set: a key is compared if and only if the coverage report does not list it."""
        current: dict[str, object] = {
            **self.BASE,
            "ops/sub/cpu_median_us": 1000.0,
            "train/bs64/cpu/forward_samples_sec": 0.001,
        }
        baseline = {key: 1.0 for key in self.BASE}
        coverage = run_all.check_coverage(current, baseline)
        flagged = run_all.check_regressions({key: 1000.0 for key in current}, baseline, 15.0)
        compared = {line.split(":")[0].split()[-1] for line in flagged}
        assert compared == set(current) - set(coverage.metrics) == set(self.BASE)

    def test_a_long_list_is_cut_and_says_how_many_are_left_out(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        extra = {f"ops/extra{i:02d}/cpu_median_us": 1.0 for i in range(25)}
        coverage = run_all.check_coverage({**self.BASE, **extra}, self.BASE)
        run_all.print_coverage(coverage, len(self.BASE) + len(extra))
        out = capsys.readouterr().out
        assert "25 current metric(s) have no baseline entry" in out
        assert out.count("    - ops/extra") == run_all._COVERAGE_LIST_LIMIT
        assert f"... and {25 - run_all._COVERAGE_LIST_LIMIT} more not listed" in out


class TestStrict:
    """``--strict`` fails a check that left something uncompared; without it nothing changes."""

    BASE: dict[str, object] = {"ops/add/cpu_median_us": 10.0}

    def exit_of(self, current: dict[str, object], strict: bool) -> int | None:
        try:
            run_all._run_check(current, 15.0, strict=strict)
        except SystemExit as exit_info:
            code = exit_info.code
            assert code is None or isinstance(code, int)
            return code
        return None

    @pytest.fixture(autouse=True)
    def seeded(self, baseline: Path) -> None:
        seed(baseline, {"commit": "c0", "results": self.BASE})

    def test_strict_fails_on_an_uncovered_metric(self, capsys: pytest.CaptureFixture[str]) -> None:
        current = {**self.BASE, "ops/sub/cpu_median_us": 30.0}
        assert self.exit_of(current, strict=True) == run_all._EXIT_UNCOVERED
        assert "--strict: 1 metric(s) were not compared" in capsys.readouterr().out

    def test_strict_fails_on_an_uncovered_suite(self) -> None:
        current = {**self.BASE, "models/gpt2/metal/decode_tok_s": 400.0}
        assert self.exit_of(current, strict=True) == run_all._EXIT_UNCOVERED

    def test_strict_passes_when_everything_is_covered(self) -> None:
        assert self.exit_of(dict(self.BASE), strict=True) is None

    def test_without_strict_the_exit_code_is_what_it_was(self) -> None:
        uncovered = {**self.BASE, "ops/sub/cpu_median_us": 30.0}
        assert self.exit_of(uncovered, strict=False) is None
        assert self.exit_of({"ops/add/cpu_median_us": 50.0}, strict=False) == 1
        assert self.exit_of({**uncovered, "ops/add/cpu_median_us": 50.0}, strict=False) == 1

    def test_a_regression_outranks_the_coverage_failure(self) -> None:
        current = {"ops/add/cpu_median_us": 50.0, "ops/sub/cpu_median_us": 30.0}
        assert self.exit_of(current, strict=True) == 1

    def test_no_baseline_is_still_exit_2(self, baseline: Path) -> None:
        baseline.unlink()
        assert self.exit_of(dict(self.BASE), strict=True) == 2

    def test_main_passes_the_flag_through(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        main_exit(monkeypatch, "--save", "--quiet")
        check = ("--check", "--quiet")
        suites["ops"].results = {**suites["ops"].results, "ops/new/cpu_median_us": 1.0}
        assert main_exit(monkeypatch, *check) is None
        assert main_exit(monkeypatch, *check, "--strict") == run_all._EXIT_UNCOVERED

    def test_main_catches_a_suite_that_lost_its_baseline(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The LCD-1159 loss: ``--check`` of a suite whose entries are gone used to pass quietly."""
        main_exit(monkeypatch, "--save", "--quiet")
        payload = load(baseline)
        payload["results"] = {
            k: v for k, v in entries(payload).items() if run_all._suite_of(k) != "train"
        }
        seed(baseline, payload)
        capsys.readouterr()

        check = ("--suite", "train", "--check", "--quiet")
        assert main_exit(monkeypatch, *check) == run_all._EXIT_NO_COMPARISON
        out = capsys.readouterr().out
        assert "Suites with no baseline entries at all:\n    - train (2 metric(s))" in out
        assert "No regressions detected" not in out

    def test_strict_without_check_is_refused_before_anything_runs(
        self, suites: dict[str, FakeSuite], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert main_exit(monkeypatch, "--strict", "--quiet") == 2
        assert all(fake.runs == 0 for fake in suites.values())


class TestNothingCompared:
    """A check that compared nothing is not a pass (LCD-1169)."""

    BASE: dict[str, object] = {"ops/add/cpu_median_us": 10.0, "ops/mul/cpu_median_us": 20.0}

    @pytest.mark.parametrize("strict", (False, True))
    @pytest.mark.parametrize(
        "current",
        (
            {},
            {"ops/new/cpu_median_us": 1.0},  # nothing in common with the baseline
            {"ops/add/cpu_median_us": "n/a"},  # in both, but not a number
        ),
        ids=("empty-run", "no-common-key", "not-comparable"),
    )
    def test_it_exits_2_and_does_not_claim_success(
        self,
        baseline: Path,
        capsys: pytest.CaptureFixture[str],
        current: dict[str, object],
        strict: bool,
    ) -> None:
        seed(baseline, {"commit": "c0", "results": self.BASE})
        with pytest.raises(SystemExit) as exit_info:
            run_all._run_check(current, 15.0, strict=strict)
        assert exit_info.value.code == run_all._EXIT_NO_COMPARISON
        out = capsys.readouterr().out
        assert "Nothing was compared" in out
        assert "No regressions detected" not in out


class TestEntriesNotProduced:
    """Baseline entries of the selected suites that a run did not produce (LCD-1169)."""

    BASE: dict[str, object] = {
        "ops/add/cpu_median_us": 10.0,
        "ops/old/cpu_median_us": 20.0,
        "train/bs64/cpu/forward_samples_sec": 100.0,
    }
    RUN: dict[str, object] = {"ops/add/cpu_median_us": 10.0}

    def test_a_renamed_or_deleted_case_is_reported(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        seed(baseline, {"commit": "c0", "results": self.BASE})
        coverage = run_all.check_coverage(self.RUN, self.BASE, "ops")
        assert coverage.missing == ("ops/old/cpu_median_us",)
        assert coverage.metrics == ()
        assert not coverage.complete

        run_all._run_check(self.RUN, 15.0, suite="ops")  # no --strict: still passes
        out = capsys.readouterr().out
        assert "1 baseline entry(ies) were not produced" in out
        assert "- ops/old/cpu_median_us" in out
        assert "train/" not in out.split("Coverage vs baseline")[1]

        with pytest.raises(SystemExit) as exit_info:
            run_all._run_check(self.RUN, 15.0, strict=True, suite="ops")
        assert exit_info.value.code == run_all._EXIT_UNCOVERED
        assert "--strict: 1 metric(s) were not compared" in capsys.readouterr().out

    def test_a_selected_suite_that_produced_nothing_is_a_gap(self) -> None:
        coverage = run_all.check_coverage(self.RUN, self.BASE)  # --suite all, no train results
        assert "train/bs64/cpu/forward_samples_sec" in coverage.missing

    def test_suites_that_were_not_selected_are_not_a_gap(self) -> None:
        coverage = run_all.check_coverage(
            {**self.RUN, "ops/old/cpu_median_us": 20.0}, self.BASE, "ops"
        )
        assert coverage.complete

    def test_main_passes_the_selected_suite_through(
        self,
        suites: dict[str, FakeSuite],
        baseline: Path,
        commit: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        main_exit(monkeypatch, "--save", "--quiet")
        check = ("--suite", "ops", "--check", "--strict", "--quiet")
        assert main_exit(monkeypatch, *check) is None
        suites["ops"].results = {"ops/add/cpu_median_us": 10.0}
        assert main_exit(monkeypatch, *check) == run_all._EXIT_UNCOVERED


class TestMetricClasses:
    """Every metric is gated or informational by decision, never by omission (LCD-1171)."""

    LATENCY = run_all.MetricClass.LATENCY
    THROUGHPUT = run_all.MetricClass.THROUGHPUT
    INFORMATIONAL = run_all.MetricClass.INFORMATIONAL

    @pytest.mark.parametrize(
        ("key", "kind"),
        (
            ("ops/add/cpu_median_us", LATENCY),
            ("models/gpt2_static_decode_eager/cpu/mean_ms", LATENCY),
            ("models/gpt2_static_decode_eager/cpu/tok_s", THROUGHPUT),
            ("models/gpt2/metal/step_tok_s", THROUGHPUT),
            ("models/gpt2_static_decode_eager/cpu/p95_ms", INFORMATIONAL),
            ("ops/add/gpu_p95_us", INFORMATIONAL),
            ("ops/add/layer_overhead_pct", INFORMATIONAL),
            ("ops/add/cpu_p99_us", None),
            ("ops/add/xmean_ms", None),
        ),
    )
    def test_the_class_of_a_key(self, key: str, kind: object) -> None:
        assert run_all._metric_class(key) is kind

    def test_no_name_can_match_two_suffixes(self) -> None:
        for suffix in run_all._METRIC_CLASSES:
            for other in run_all._METRIC_CLASSES:
                assert suffix == other or not suffix.endswith(f"_{other}")

    def test_every_entry_of_the_committed_baseline_is_classified(self) -> None:
        payload = run_all._load_baseline(run_all._BASELINE_PATH)
        assert payload is not None
        assert run_all._unclassified(entries(payload)) == []

    def test_informational_entries_are_counted_and_are_not_a_gap(
        self, baseline: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        results: dict[str, object] = {
            "ops/add/cpu_median_us": 10.0,
            "ops/add/cpu_p95_us": 10.0,
            "ops/add/layer_overhead_pct": 5.0,
        }
        seed(baseline, {"commit": "c0", "results": results})
        run_all._run_check({**results, "ops/add/cpu_p95_us": 1000.0}, 15.0, strict=True)
        out = capsys.readouterr().out
        assert "2 entry(ies) on both sides are informational only" in out
        assert "not gated: overhead_pct, p95_us." in out

    @pytest.mark.parametrize("strict", (False, True))
    def test_check_fails_and_names_an_unclassified_metric(
        self, baseline: Path, capsys: pytest.CaptureFixture[str], strict: bool
    ) -> None:
        results: dict[str, object] = {"ops/add/cpu_median_us": 10.0, "ops/add/peak_mb": 1.0}
        seed(baseline, {"commit": "c0", "results": results})
        with pytest.raises(SystemExit) as exit_info:
            run_all._run_check(results, 15.0, strict=strict)
        assert exit_info.value.code == run_all._EXIT_UNCLASSIFIED
        out = capsys.readouterr().out
        assert "- ops/add/peak_mb" in out
        assert "No regressions detected" not in out

    @pytest.mark.parametrize("suite", ("all", "ops"))
    def test_save_refuses_to_record_an_unclassified_metric(
        self, suites: dict[str, FakeSuite], baseline: Path, commit: list[str], suite: str
    ) -> None:
        before = seed(baseline, {"commit": "c0", "results": {"ops/add/cpu_median_us": 10.0}})
        with pytest.raises(run_all.BaselineError, match="ops/add/peak_mb"):
            run_all.save_baseline({"ops/add/peak_mb": 1.0}, suite)
        assert baseline.read_bytes() == before


class TestSuiteTable:
    def test_run_all_runs_only_the_named_suite(self, suites: dict[str, FakeSuite]) -> None:
        got = run_all.run_all(verbose=False, suite="models")
        assert got == results_of_suites()["models"]
        assert {name: fake.runs for name, fake in suites.items()}["ops"] == 0

    def test_the_cli_offers_every_suite(self) -> None:
        parsed = run_all._build_parser().parse_args(["--suite", "models"])
        assert parsed.suite == "models"
        with pytest.raises(SystemExit):
            run_all._build_parser().parse_args(["--suite", "not_a_suite"])

    def test_every_real_suite_keys_its_results_under_its_own_name(self) -> None:
        """A partial save finds a suite's entries by prefix, so the module has to use it."""
        modules = {
            "ops": bench_ops,
            "transfer": bench_transfer,
            "train": bench_train,
            "models": bench_models,
        }
        assert dict(run_all._SUITES) == modules
        for name, module in modules.items():
            source = Path(str(module.__file__)).read_text(encoding="utf-8")
            assert re.search(
                rf'f?"{name}/', source
            ), f"{module.__name__} never builds a '{name}/' key"

    def test_the_committed_baseline_reads_back(self) -> None:
        payload = run_all._load_baseline(run_all._BASELINE_PATH)
        assert payload is not None
        assert {run_all._suite_of(k) for k in entries(payload)} <= set(SUITES)
        for note in run_all._notes_of(payload):
            named = run_all._note_suites(note)
            assert isinstance(note, str) or (named is not None and set(named) <= set(SUITES))
