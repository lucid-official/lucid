"""Reward alignment across every world-model family trained from rollouts.

A rollout stores each reward with the observation it arrives with.  These
tests pin what each family's imagination then reads, against a recursion
written out by hand, and take one training step per family from a rollout
batch.
"""

import pytest

import lucid
import lucid.models as M
import lucid.optim as optim
from lucid.models.generative._common._returns import lambda_return, shift_to_next_state
from lucid.utils.rollout import RandomPolicy, SequenceReplay, StepResult, rollout

_SMALL = dict(action_dim=2, cnn_depth=2, deter_size=8, hidden_size=8, reward_hidden=8, stoch_size=3)
_ACTING = dict(**_SMALL, actor_hidden=8, value_hidden=8, horizon=3)


class _Indexed:
    """Reward is the step index; the episode terminates after three steps."""

    def reset(self) -> lucid.Tensor:
        self.t = 0
        return lucid.zeros((3, 64, 64))

    def step(self, action: lucid.Tensor) -> StepResult:
        self.t += 1
        return StepResult(
            lucid.ones((3, 64, 64)) * (self.t / 10.0), float(self.t), self.t >= 3, False
        )


def _batch() -> tuple[lucid.Tensor, lucid.Tensor, lucid.Tensor, lucid.Tensor]:
    replay = SequenceReplay()
    for _ in range(2):
        replay.add(rollout(_Indexed(), RandomPolicy(2))[0])
    batch = replay.sample(2, 4)
    return batch.observations, batch.actions, batch.rewards, batch.discounts


def _by_hand(
    reward: list[float], value: list[float], discount: list[float], lam: float
) -> list[float]:
    """``V(t) = r[t] + d[t] ((1 - lam) v[t+1] + lam V(t+1))``, ``V(H) = v[H]``."""
    horizon = len(reward) - 1
    out = [0.0] * horizon
    running = value[horizon]
    for t in range(horizon - 1, -1, -1):
        running = reward[t] + discount[t] * ((1.0 - lam) * value[t + 1] + lam * running)
        out[t] = running
    return out


class TestHandComputedReturns:
    """Rewards indexed by arrival: entry ``t`` is ``r_t``, entry 0 is zero."""

    reward = [0.0, 1.0, 2.0, 3.0]
    value = [10.0, 20.0, 30.0, 40.0]
    discount = [1.0, 0.5, 0.5, 0.0]

    def test_departure_form_reads_the_next_reward_once(self) -> None:
        got = lambda_return(
            shift_to_next_state(lucid.tensor([self.reward])),
            lucid.tensor([self.value]),
            shift_to_next_state(lucid.tensor([self.discount])),
            0.5,
        )
        # V2 = r3 + 0 = 3;  V1 = r2 + .5(.5*30 + .5*3) = 10.25
        # V0 = r1 + .5(.5*20 + .5*10.25) = 8.5625
        assert got[0].tolist() == pytest.approx([8.5625, 10.25, 3.0])

    def test_arrival_form_includes_the_reward_of_arriving(self) -> None:
        got = lambda_return(
            lucid.tensor([self.reward]),
            lucid.tensor([self.value]),
            lucid.tensor([self.discount]),
            0.5,
        )
        # V2 = r2 + .5(.5*40 + .5*40) = 22;  V1 = r1 + .5(.5*30 + .5*22) = 14
        # V0 = r0 + 1(.5*20 + .5*14) = 17
        assert got[0].tolist() == pytest.approx([17.0, 14.0, 22.0])


@pytest.mark.parametrize(
    ("factory", "extra"), [("dreamer_world_model", {}), ("dreamer_v2_world_model", {"discrete": 4})]
)
def test_arrival_inclusive_families(factory: str, extra: dict[str, int]) -> None:
    """Dreamer and DreamerV2 read ``reward[t]`` and ``pcont[t]`` at ``s_t``."""
    lucid.manual_seed(0)
    model = M.create_model(factory, pcont=True, **_ACTING, **extra)
    observations, actions, rewards, discounts = _batch()
    out = model(observations, actions, rewards, discounts)
    behavior = out.behavior
    assert behavior is not None
    imagined = (
        behavior.imagined_pcont if factory == "dreamer_world_model" else behavior.imagined_discount
    )
    assert imagined is not None
    expected = _by_hand(
        behavior.imagined_reward[0].tolist(),
        behavior.imagined_value[0].tolist(),
        imagined[0].tolist(),
        model.config.lambda_,
    )
    assert behavior.lambda_return[0].tolist() == pytest.approx(expected, rel=1e-4)


def test_dreamer_v3_reads_the_next_reward_and_continuation() -> None:
    lucid.manual_seed(0)
    model = M.create_model("dreamer_v3_12m_world_model", discrete=4, num_bins=5, **_ACTING)
    reward_head = model.dreamer_v3.reward_head
    with lucid.no_grad():
        # A zero-initialised reward head reads the same at every state,
        # which would hide an off-by-one.
        weight = reward_head.trunk.out.weight
        weight[:] = lucid.randn(tuple(weight.shape))
    observations, actions, rewards, discounts = _batch()
    out = model(observations, actions, rewards, discounts)
    behavior = out.behavior
    assert behavior is not None and behavior.imagined_discount is not None

    reward = behavior.imagined_reward[0].tolist()
    pcont = behavior.imagined_discount[0].tolist()
    value = behavior.imagined_value[0].tolist()
    expected = _by_hand([*reward[1:], 0.0], value, [*pcont[1:], 0.0], model.config.lambda_)
    assert behavior.lambda_return[0].tolist() == pytest.approx(expected, rel=1e-4)
    assert len(set(round(r, 5) for r in reward)) > 1


def test_dreamer_v3_replay_critic_reads_the_next_reward() -> None:
    lucid.manual_seed(0)
    model = M.create_model("dreamer_v3_12m_world_model", discrete=4, num_bins=5, **_ACTING)
    observations, actions, _, discounts = _batch()
    rewards = lucid.tensor([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])

    from lucid.models.generative._common import _returns

    seen: list[tuple[list[float], list[float]]] = []
    original = _returns.lambda_return

    def spy(
        reward: lucid.Tensor, value: lucid.Tensor, discount: float | lucid.Tensor, lambda_: float
    ) -> lucid.Tensor:
        if isinstance(discount, lucid.Tensor) and int(reward.shape[0]) == 2:
            seen.append((reward[0].tolist(), discount[0].tolist()))
        return original(reward, value, discount, lambda_)

    _returns.lambda_return = spy
    try:
        model(observations, actions, rewards, discounts)
    finally:
        _returns.lambda_return = original

    # The kept steps are 0..T-2; step t reads r_{t+1} and its continuation.
    [(reward, discount)] = seen
    gamma = model.config.discount
    assert reward[:2] == [1.0, 2.0]
    assert discount[:2] == pytest.approx(
        [gamma * float(discounts[0][1].item()), gamma * float(discounts[0][2].item())]
    )


@pytest.mark.parametrize(
    ("factory", "extra"),
    [
        ("planet_world_model", {}),
        ("dreamer_world_model", {"actor_hidden": 8, "value_hidden": 8, "horizon": 3}),
        (
            "dreamer_v2_world_model",
            {"actor_hidden": 8, "value_hidden": 8, "horizon": 3, "discrete": 4},
        ),
        (
            "dreamer_v3_12m_world_model",
            {"actor_hidden": 8, "value_hidden": 8, "horizon": 3, "discrete": 4, "num_bins": 5},
        ),
    ],
)
def test_one_training_step_from_a_rollout(factory: str, extra: dict[str, int]) -> None:
    lucid.manual_seed(0)
    small = dict(_SMALL)
    model = M.create_model(factory, **small, **extra)
    observations, actions, rewards, discounts = _batch()
    takes_discounts = factory != "planet_world_model" and model.config.pcont
    out = model(observations, actions, rewards, *((discounts,) if takes_discounts else ()))
    optimiser = optim.Adam(model.parameters(), lr=1e-3)
    if factory == "planet_world_model":
        out.loss.backward()
    else:
        model.backward(out)
        assert bool(lucid.isfinite(out.behavior.lambda_return).all().item())
    assert bool(lucid.isfinite(out.loss).item())
    optimiser.step()
    assert all(bool(lucid.isfinite(p).all().item()) for p in model.parameters())
