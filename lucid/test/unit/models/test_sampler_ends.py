"""The first and last value a sampler can reach is one it can use (LCD-1223).

A scheduler hands out only indices its own tables have, and a categorical draw
never lands on a token that carries no probability.
"""

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models._sampling import _multinomial_one
from lucid.models.generative.stable_diffusion import (
    DDIMScheduler,
    PNDMScheduler,
    StableDiffusionConfig,
)

_DEVICES = ["cpu", "metal"]


def _need(device: str) -> None:
    if device == "metal" and not lucid.metal.is_available():
        pytest.skip("Metal is not available")


@pytest.mark.parametrize("scheduler_class", [DDIMScheduler, PNDMScheduler])
@pytest.mark.parametrize("offset", [0, 1, 10, 600])
def test_every_step_count_is_usable_or_refused(
    scheduler_class: type[DDIMScheduler] | type[PNDMScheduler], offset: int
) -> None:
    scheduler = scheduler_class(StableDiffusionConfig(steps_offset=offset))
    total = 1000
    accepted: list[int] = []
    for count in range(1, total + 1):
        try:
            grid = scheduler.timesteps(count)
        except ValueError:
            continue
        accepted.append(count)
        assert 0 <= min(grid) and max(grid) < total, count
    # The largest count the refusal names is the largest one accepted.
    for count in (0, total + 1):
        with pytest.raises(ValueError, match=rf"in \[1, {accepted[-1]}\]"):
            scheduler.timesteps(count)


def test_default_offset_stops_at_999_steps() -> None:
    scheduler = DDIMScheduler(StableDiffusionConfig())
    assert scheduler.timesteps(999)[0] == 999
    with pytest.raises(ValueError, match=r"in \[1, 999\].*got 1000"):
        scheduler.timesteps(1000)


@pytest.mark.parametrize("scheduler_class", [DDIMScheduler, PNDMScheduler])
def test_the_longest_trajectory_can_be_stepped(
    scheduler_class: type[DDIMScheduler] | type[PNDMScheduler],
) -> None:
    scheduler = scheduler_class(StableDiffusionConfig())
    first = scheduler.timesteps(999)[0]
    latent = lucid.ones((1, 4, 2, 2))
    if isinstance(scheduler, PNDMScheduler):
        out = scheduler.step(latent, first, latent)
    else:
        out = scheduler.step(latent, first, first - 1, latent)
    assert bool(out.isfinite().all().item())


def _draw_at(
    monkeypatch: pytest.MonkeyPatch, value: float, probs: list[list[float]], device: str
) -> list[int]:
    """The tokens drawn when every uniform variate equals ``value``."""

    def fixed(shape: tuple[int, ...], device: str) -> Tensor:
        return lucid.full(shape, value, device=device)

    monkeypatch.setattr(lucid, "rand", fixed)
    return _multinomial_one(lucid.tensor(probs, device=device), device=device).tolist()


@pytest.mark.parametrize("device", _DEVICES)
def test_a_draw_of_zero_skips_the_tokens_filtered_out(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    _need(device)
    probs = [[0.0, 0.0, 0.5, 0.5], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    assert _draw_at(monkeypatch, 0.0, probs, device) == [2, 0, 3]


@pytest.mark.parametrize("device", _DEVICES)
def test_a_draw_above_the_rounded_total_takes_the_last_possible_token(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    _need(device)
    # The row sums to 0.9, standing for a total that rounding left short of 1.
    probs = [[0.4, 0.5, 0.0, 0.0], [0.0, 0.9, 0.0, 0.0]]
    assert _draw_at(monkeypatch, 0.95, probs, device) == [1, 1]


@pytest.mark.parametrize("device", _DEVICES)
def test_a_draw_on_a_boundary_takes_the_next_possible_token(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    _need(device)
    probs = [[0.5, 0.0, 0.5]]
    assert _draw_at(monkeypatch, 0.5, probs, device) == [2]
    assert _draw_at(monkeypatch, 0.25, probs, device) == [0]
