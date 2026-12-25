"""A resumed Dreamer keeps its slow critic (LCD-1218).

The number of updates was a Python int, so it restarted at zero after a load
and the first update copied the live head over the restored slow one.  It is
a buffer now; a checkpoint saved without it loads as already updated.
"""

from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model

_TINY: dict[str, object] = dict(
    action_dim=2,
    cnn_depth=2,
    stoch_size=3,
    discrete=4,
    deter_size=8,
    hidden_size=8,
    actor_hidden=8,
    value_hidden=8,
    reward_hidden=8,
    horizon=4,
    pcont=False,
)

# factory, extra overrides, update method, slow head, count buffer
_FAMILIES = {
    "v2": (
        "dreamer_v2_world_model",
        dict(slow_target_update=2, slow_target_fraction=0.5),
        "update_slow_target",
        "target_value_head",
        "slow_target_updates",
    ),
    "v3": (
        "dreamer_v3_12m_world_model",
        dict(num_bins=5),
        "update_slow_critic",
        "slow_value_head",
        "slow_critic_updates",
    ),
}


def _build(family: str) -> nn.Module:
    factory, extra, *_ = _FAMILIES[family]
    lucid.manual_seed(0)
    return create_model(factory, **_TINY, **extra)


def _learn(model: nn.Module, family: str) -> None:
    """Move the live critic, then call the slow update once."""
    core = model.dreamer_v2 if family == "v2" else model.dreamer_v3
    with lucid.no_grad():
        for p in core.value_head.parameters():
            p.add_(1.0)
    getattr(model, _FAMILIES[family][2])()


def _slow(model: nn.Module, family: str) -> list[object]:
    core = model.dreamer_v2 if family == "v2" else model.dreamer_v3
    head = getattr(core, _FAMILIES[family][3])
    return [p.tolist() for p in head.parameters()]


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_saved_and_reloaded_run_follows_the_same_slow_critic(
    family: str, tmp_path: Path
) -> None:
    whole = _build(family)
    for _ in range(3):
        _learn(whole, family)

    first = _build(family)
    _learn(first, family)
    first.save_pretrained(str(tmp_path))
    resumed = type(first).from_pretrained(str(tmp_path))
    assert _slow(resumed, family) == _slow(first, family)
    for _ in range(2):
        _learn(resumed, family)

    assert _slow(resumed, family) == _slow(whole, family)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_checkpoint_without_the_count_keeps_its_slow_critic(family: str, strict: bool) -> None:
    saved = _build(family)
    _learn(saved, family)
    old = dict(saved.state_dict())
    count = _FAMILIES[family][4]
    del old[count]

    restored = _build(family)
    result = restored.load_state_dict(old, strict=strict)
    assert not result.missing_keys
    assert getattr(restored, count).item() == 1
    before = _slow(restored, family)
    getattr(restored, _FAMILIES[family][2])()
    after = _slow(restored, family)
    if family == "v2":
        # One call old on a schedule of two: the target is not due yet.
        assert after == before
    else:
        live = [p.tolist() for p in restored.dreamer_v3.value_head.parameters()]
        assert after != live


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_load_without_the_slow_critic_leaves_the_count(family: str) -> None:
    model = _build(family)
    slow = _FAMILIES[family][3]
    count = _FAMILIES[family][4]
    partial = {k: v for k, v in model.state_dict().items() if slow not in k and k != count}
    model.load_state_dict(partial, strict=False)
    assert getattr(model, count).item() == 0
