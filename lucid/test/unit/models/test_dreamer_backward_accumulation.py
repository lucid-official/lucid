"""Dreamer's ``backward`` adds to existing gradients, and keeps the losses apart (LCD-1226)."""

from typing import Any

import pytest

import lucid
from lucid.models import dreamer_v2_world_model, dreamer_v3_12m_world_model, dreamer_world_model

_SIZES: dict[str, int] = {
    "action_dim": 2,
    "cnn_depth": 2,
    "deter_size": 8,
    "hidden_size": 8,
    "actor_hidden": 8,
    "value_hidden": 8,
    "reward_hidden": 8,
    "horizon": 3,
}
_VERSIONS: dict[str, tuple[Any, dict[str, object]]] = {
    "v1": (dreamer_world_model, {"stoch_size": 4}),
    "v2": (dreamer_v2_world_model, {"stoch_size": 3, "discrete": 4, "pcont": False}),
    "v3": (
        dreamer_v3_12m_world_model,
        {"stoch_size": 3, "discrete": 4, "num_bins": 5, "pcont": False},
    ),
}


def _pair(version: str) -> tuple[Any, Any]:
    factory, extra = _VERSIONS[version]
    lucid.manual_seed(0)
    model = factory(**_SIZES, **extra)
    twin = factory(**_SIZES, **extra)
    twin.load_state_dict(model.state_dict())
    return model, twin


def _forward(model: Any, seed: int) -> Any:
    lucid.manual_seed(seed)
    return model(lucid.randn((1, 3, 3, 64, 64)), lucid.randn((1, 3, 2)), lucid.randn((1, 3)))


def _grads(model: Any) -> list[lucid.Tensor | None]:
    return [None if p.grad is None else p.grad.clone() for p in model.parameters()]


def _assert_equal(got: lucid.Tensor | None, want: lucid.Tensor | None) -> None:
    if want is None:
        assert got is None
        return
    assert got is not None
    scale = max(float(want.abs().max().item()), 1.0)
    assert float((got - want).abs().max().item()) <= 1e-6 * scale


@pytest.mark.parametrize("version", list(_VERSIONS))
def test_two_backwards_sum_the_two_gradients(version: str) -> None:
    model, twin = _pair(version)
    for seed in (1, 2):
        model.backward(_forward(model, seed))

    singles = []
    for seed in (1, 2):
        twin.zero_grad()
        twin.backward(_forward(twin, seed))
        singles.append(_grads(twin))

    assert any(g is not None for g in singles[0])
    for got, first, second in zip(_grads(model), *singles, strict=True):
        want = None if first is None else first + second
        _assert_equal(got, want)


@pytest.mark.parametrize("version", list(_VERSIONS))
def test_backward_adds_to_what_each_parameter_held(version: str) -> None:
    model, twin = _pair(version)
    for param in model.parameters():
        param.grad = lucid.ones_like(param)
    model.backward(_forward(model, 1))
    twin.backward(_forward(twin, 1))

    for got, alone, param in zip(_grads(model), _grads(twin), model.parameters(), strict=True):
        held = lucid.ones_like(param)
        _assert_equal(got, held if alone is None else held + alone)


@pytest.mark.parametrize("version", list(_VERSIONS))
def test_each_group_holds_only_its_own_loss(version: str) -> None:
    model, twin = _pair(version)
    model.backward(_forward(model, 1))

    out = _forward(twin, 1)
    groups = {
        "world": (out.loss, model.world_parameters(), twin.world_parameters()),
        "actor": (out.behavior.actor_loss, model.actor_parameters(), twin.actor_parameters()),
        "value": (out.behavior.value_loss, model.value_parameters(), twin.value_parameters()),
    }
    for name, (loss, got, params) in groups.items():
        twin.zero_grad()
        loss.backward(retain_graph=True)
        assert any(p.grad is not None for p in params), name
        for mine, theirs in zip(got, params, strict=True):
            if theirs.grad is None:
                continue
            scale = float(theirs.grad.abs().max().item())
            if scale < 1e-8:
                continue
            # Retaining the graph across the losses moves float32 noise by under 1%.
            assert float((mine.grad - theirs.grad).abs().max().item()) / scale < 5e-2, name
