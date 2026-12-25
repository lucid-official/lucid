"""The times a diffusion sampler visits (LCD-1223)."""

from typing import Any

import pytest

from lucid.models import create_model
from lucid.models.generative.dit._model import _respaced_timesteps

_DIT: dict[str, Any] = {"sample_size": 8, "hidden_size": 32, "depth": 1, "num_heads": 4}
_SDE: dict[str, Any] = {
    "sample_size": 8,
    "base_channels": 8,
    "channel_mult": (1,),
    "num_res_blocks": 1,
    "resnet_groups": 4,
    "attention_resolutions": (),
}


@pytest.mark.parametrize("count", [2, 3, 50, 250, 999, 1000])
def test_the_grid_runs_from_the_noisiest_step_to_zero(count: int) -> None:
    grid = _respaced_timesteps(1000, count)
    assert len(grid) == len(set(grid)) == count
    assert grid[0] == 999 and grid[-1] == 0
    assert grid == sorted(grid, reverse=True)


def test_one_step_is_taken_at_the_noisiest_time() -> None:
    assert _respaced_timesteps(1000, 1) == [999]


def test_five_steps_are_evenly_spaced() -> None:
    assert _respaced_timesteps(1000, 5) == [999, 749, 500, 250, 0]


def test_dit_evaluates_each_time_of_its_grid_once() -> None:
    model: Any = create_model("dit_small_2_gen", **_DIT).eval()
    seen: list[float] = []
    handle = model.dit.register_forward_pre_hook(
        lambda module, args: seen.append(float(args[1][0].item()))
    )
    model.generate(1, steps=5)
    handle.remove()
    assert seen == [999.0, 749.0, 500.0, 250.0, 0.0]


def test_dit_refuses_more_steps_than_it_was_trained_on() -> None:
    model: Any = create_model("dit_small_2_gen", **_DIT).eval()
    with pytest.raises(ValueError, match="at most 1000"):
        model.generate(1, steps=1001)


@pytest.mark.parametrize("method", ["euler", "pc"])
@pytest.mark.parametrize("steps", [1, 2, 5, 40])
def test_the_reverse_sde_integrates_a_time_of_one(
    monkeypatch: pytest.MonkeyPatch, method: str, steps: int
) -> None:
    model: Any = create_model("score_sde_vp_gen", **_SDE).eval()
    taken: list[float] = []
    real = model._predictor

    def spy(x: Any, t: Any, dt: float, guidance: Any = None) -> Any:
        taken.append(dt)
        return real(x, t, dt, guidance)

    monkeypatch.setattr(model, "_predictor", spy)
    model.generate(1, method=method, steps=steps)
    assert len(taken) == steps
    assert sum(taken) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["euler", "pc"])
def test_the_reverse_sde_returns_the_last_mean(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    model: Any = create_model("score_sde_vp_gen", **_SDE).eval()
    steps: list[tuple[Any, Any]] = []
    real = model._predictor

    def spy(x: Any, t: Any, dt: float, guidance: Any = None) -> Any:
        steps.append(real(x, t, dt, guidance))
        return steps[-1]

    monkeypatch.setattr(model, "_predictor", spy)
    out = model.generate(1, method=method, steps=3).samples
    state, mean = steps[-1]
    assert bool((out == mean).all().item())
    assert not bool((mean == state).all().item())
