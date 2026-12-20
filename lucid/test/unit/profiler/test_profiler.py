"""``lucid.profiler`` — timing / memory hook smoke."""

import pytest

import lucid


class TestProfilerSurface:
    def test_present(self) -> None:
        assert hasattr(lucid, "profiler")


class TestProfilerContext:
    def test_basic(self) -> None:
        if not hasattr(lucid.profiler, "Profiler"):
            pytest.skip("Profiler class not exposed")
        with lucid.profiler.Profiler() as p:
            _ = lucid.zeros(3, 4) + lucid.ones(3, 4)
        # Just check the context manager exits cleanly.
        assert p is not None
        assert p.memory_stats() is not None

    def test_with_memory_false_omits_memory_stats(self) -> None:
        with lucid.profiler.profile(with_memory=False) as p:
            _ = lucid.zeros(2, 2) + lucid.ones(2, 2)
        assert p.memory_stats() is None


class TestOpEventTiming:
    """``OpEvent`` reports one measurement in three units; none may drift from the others."""

    def test_time_ms_matches_the_other_units(self) -> None:
        with lucid.profiler.profile() as p:
            _ = lucid.zeros(3, 4) + lucid.ones(3, 4)
        events = p.events()
        assert events
        assert any(ev.time_ns > 0 for ev in events)  # a real measurement, not all zeros
        for ev in events:
            assert isinstance(ev.time_ms, float)
            assert ev.time_ms >= 0.0
            assert ev.time_ms == ev.time_ns / 1_000_000.0
            # abs=0: a unit conversion is exact up to rounding, so a zero must not pass by default.
            assert ev.time_ms == pytest.approx(ev.time_us / 1_000.0, rel=1e-12, abs=0)
