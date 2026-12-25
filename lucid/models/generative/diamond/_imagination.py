"""The two ends of DIAMOND's imagined rollout: the burn-in and the objective."""

from typing import TYPE_CHECKING

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models.generative._common._returns import lambda_return

if TYPE_CHECKING:
    from lucid.models.generative.diamond._config import DIAMONDConfig
    from lucid.models.generative.diamond._model import DIAMONDModel

_State = tuple[Tensor, Tensor]


def _burn_in(
    model: DIAMONDModel, frames: Tensor, actions: Tensor
) -> tuple[_State | None, _State | None]:
    """Warm both LSTMs on all frames but the newest, which the rollout reads first.

    Returns the reward model's state and the actor-critic's, each ``None`` when
    the context is a single frame.
    """
    reward_state: _State | None = None
    actor_state: _State | None = None
    for step in range(int(frames.shape[1]) - 1):
        _r, _d, reward_state = model.step_reward_end(
            frames[:, step], frames[:, step + 1], actions[:, step], reward_state
        )
        _l, _v, actor_state = model.step_actor_critic(frames[:, step], actor_state)
    return reward_state, actor_state


def _behaviour_objective(
    values: list[Tensor],
    rewards: list[Tensor],
    continues: list[Tensor],
    log_probs: list[Tensor],
    entropies: list[Tensor],
    config: DIAMONDConfig,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Equations 14-16: ``(policy_loss, value_loss, entropy, returns)``.

    ``values`` carries the bootstrap, one entry more than the other lists.
    """
    horizon = len(rewards)
    value_seq = lucid.stack(values, dim=1)
    reward_seq = lucid.stack([*rewards, lucid.zeros_like(rewards[0])], dim=1)
    discount = lucid.stack(continues, dim=1) * config.gamma
    discount = lucid.cat([discount, lucid.zeros_like(discount[:, :1])], dim=1)

    returns = lambda_return(reward_seq, value_seq, discount, config.lambda_)
    advantage = (returns - value_seq[:, :horizon]).detach()

    log_prob_seq = lucid.stack(log_probs, dim=1)
    entropy_seq = lucid.stack(entropies, dim=1)
    policy_loss = -(log_prob_seq * advantage + config.entropy_weight * entropy_seq).mean()
    value_loss = ((value_seq[:, :horizon] - returns.detach()) ** 2).mean()
    return policy_loss, value_loss, entropy_seq.mean(), returns
