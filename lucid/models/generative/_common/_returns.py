"""Lambda-returns over an imagined trajectory.

Shared because both Dreamer families compute the same quantity — the
paper's TD(:math:`\\lambda`) target — and the second one arrived wanting a
per-step discount the first did not have.  One implementation, one place
to check the arithmetic against the paper.
"""

from collections.abc import Callable

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models.generative._common._rssm import RSSMState

__all__ = [
    "lambda_return",
    "shift_to_next_state",
    "prepare_imagination_starts",
    "imagination_weights",
    "pcont_bce_loss",
    "world_model_parameters",
    "isolated_world_actor_value_backward",
    "assume_updated_average",
]


def assume_updated_average(count: str, average: str) -> Callable[..., None]:
    r"""Load pre-hook for a checkpoint saved before the update count was kept.

    Parameters
    ----------
    count : str
        Name of the 0-d integer buffer counting the calls that move a slow
        network.  A count of zero makes the next call copy the live network
        over it outright.
    average : str
        Dotted path of that slow network inside the module.

    Returns
    -------
    callable
        A hook for ``register_load_state_dict_pre_hook``.  When the state
        dict carries the slow network and no count, it supplies a count of
        one — "already updated" — so the restored network is followed from
        where it is and never overwritten.  A state dict without the slow
        network is left alone.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative._common._returns import assume_updated_average
    >>> hook = assume_updated_average("updates", "slow")
    >>> state = {"slow.weight": lucid.zeros((2, 2))}
    >>> hook(None, state, "")
    >>> state["updates"].item()
    1
    """

    def hook(
        module: nn.Module, state_dict: dict[str, Tensor], prefix: str, *_hook_args: object
    ) -> None:
        del module
        if f"{prefix}{count}" in state_dict:
            return
        if any(key.startswith(f"{prefix}{average}.") for key in state_dict):
            state_dict[f"{prefix}{count}"] = lucid.ones((), dtype=lucid.int64)

    return hook


def lambda_return(
    reward: Tensor, value: Tensor, discount: float | Tensor, lambda_: float
) -> Tensor:
    r"""TD(:math:`\lambda`) returns over an imagined trajectory.

    Parameters
    ----------
    reward : Tensor
        Predicted reward at each imagined state, ``(N, H + 1)``.
    value : Tensor
        The critic's estimate at the same states, ``(N, H + 1)``.
    discount : float or Tensor
        :math:`\gamma`.  A scalar holds it constant; a ``(N, H + 1)``
        tensor is the *predicted* continuation probability at each state,
        which is how the paper handles episodes that can terminate — a
        state the agent will not survive discounts everything after it to
        nothing.
    lambda_ : float
        :math:`\lambda`; ``0`` gives the one-step TD target, ``1`` the full
        Monte-Carlo return bootstrapped at the horizon.

    Returns
    -------
    Tensor
        Targets ``(N, H)``, one per state except the last, which is only
        ever used as the bootstrap.

    Notes
    -----
    ``reward[:, t]`` and ``discount[:, t]`` enter the target of state ``t``.
    A rollout stores each reward with the observation it arrives with, and
    the families read it in two ways, each as its released code does:

    * Dreamer and DreamerV2 pass the heads' outputs unshifted, so the
      value of a state includes the reward of arriving in it.
    * DreamerV3 passes :func:`shift_to_next_state` of both, so the target
      of ``s_t`` reads ``r_{t+1}`` and the continuation of ``s_{t+1}``.

    Computed by the backward recursion the released implementation uses,

    .. math::

        V_\lambda(s_t) = r_t + \gamma\big[(1 - \lambda)\, v(s_{t+1})
                          + \lambda\, V_\lambda(s_{t+1})\big],

    terminated at :math:`V_\lambda(s_H) = v(s_H)`.  Written this way it
    costs one pass rather than the :math:`O(H^2)` the closed form suggests,
    and each :math:`\lambda` power appears exactly once.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative._common._returns import lambda_return
    >>> rewards = lucid.zeros(2, 5)
    >>> values = lucid.zeros(2, 5)
    >>> lambda_return(rewards, values, 0.99, 0.95).shape
    (2, 4)

    One step shorter than the input: the last value has nothing after it
    to bootstrap from, so it is the bootstrap rather than a return.
    """
    horizon = int(reward.shape[1]) - 1
    if horizon < 1:
        raise ValueError(f"lambda-returns need at least two states, got {int(reward.shape[1])}")

    agg = value[:, horizon]
    out: list[Tensor] = []
    for t in range(horizon - 1, -1, -1):
        gamma = discount if isinstance(discount, float) else discount[:, t]
        inputs = reward[:, t] + gamma * (1.0 - lambda_) * value[:, t + 1]
        agg = inputs + gamma * lambda_ * agg
        out.append(agg)
    out.reverse()
    return lucid.stack(out, dim=1)


def shift_to_next_state(x: Tensor) -> Tensor:
    r"""Move column ``t + 1`` of a ``(N, T)`` tensor to column ``t``.

    Turns a per-state quantity that describes *arriving* in a state (the
    reward, the continuation flag) into the one a step *out of* state
    ``t`` produces.  The last column repeats the last input: it has no
    successor and :func:`lambda_return` never reads it.

    Parameters
    ----------
    x : Tensor
        ``(N, T)``.

    Returns
    -------
    Tensor
        ``(N, T)``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative._common._returns import shift_to_next_state
    >>> shift_to_next_state(lucid.tensor([[0.0, 1.0, 2.0]])).tolist()
    [[1.0, 2.0, 2.0]]
    """
    return lucid.cat([x[:, 1:], x[:, -1:]], dim=1)


def prepare_imagination_starts(
    posteriors: RSSMState, *, has_pcont: bool
) -> tuple[RSSMState, RSSMState]:
    """Drop the final filtered step when ``has_pcont`` is set, then flatten and detach starts."""
    kept = posteriors
    if has_pcont:
        keep = int(posteriors.deter.shape[1]) - 1
        if keep < 1:
            raise ValueError(
                "pcont drops the last filtered step, so it needs a "
                f"sequence of at least 2, got {int(posteriors.deter.shape[1])}"
            )
        kept = posteriors.map(lambda x: x[:, :keep])
    batch = int(kept.deter.shape[0])
    steps = int(kept.deter.shape[1])
    start = kept.map(lambda x: x.reshape(batch * steps, *(int(v) for v in x.shape[2:])).detach())
    return kept, start


def imagination_weights(
    pcont: Tensor | None, discount: float, horizon: int, *, like: Tensor
) -> Tensor:
    """Compute detached cumulative continuation weights of shape ``(1, H)`` or ``(N, H)``."""
    if pcont is None:
        return lucid.tensor(
            [[discount**i for i in range(horizon)]], device=like.device, dtype=like.dtype
        )
    ones = lucid.ones((int(pcont.shape[0]), 1), device=pcont.device, dtype=pcont.dtype)
    running = lucid.cat([ones, pcont[:, : horizon - 1]], dim=1)
    return lucid.cumprod(running, dim=1).detach()


def pcont_bce_loss(
    pcont_head: nn.Module | None,
    predict_pcont: Callable[[RSSMState], Tensor],
    posteriors: RSSMState,
    discounts: Tensor | None,
    *,
    discount: float,
    scale: float,
) -> Tensor | None:
    """Compute the binary cross-entropy continuation loss when ``pcont_head`` is present."""
    if pcont_head is None:
        return None
    if discounts is None:
        raise ValueError(
            "pcont=True needs `discounts` — 1 where the episode "
            "continued past a step and 0 where it ended."
        )
    target = discount * discounts
    return scale * F.binary_cross_entropy_with_logits(predict_pcont(posteriors), target)


def world_model_parameters(
    encoder: nn.Module,
    rssm: nn.Module,
    decoder: nn.Module,
    reward_head: nn.Module,
    pcont_head: nn.Module | None = None,
) -> list[nn.Parameter]:
    """Return all parameters trained by the world-model objective across backbone and heads."""
    modules: list[nn.Module] = [encoder, rssm, decoder, reward_head]
    if pcont_head is not None:
        modules.append(pcont_head)
    return [p for module in modules for p in module.parameters()]


def isolated_world_actor_value_backward(
    module: nn.Module,
    *,
    world_loss: Tensor | None,
    actor_loss: Tensor | None,
    value_loss: Tensor | None,
    actor_params: list[nn.Parameter],
    value_params: list[nn.Parameter],
    model_name: str,
    wrapper_name: str,
) -> None:
    """Backpropagate actor, critic, and world losses in isolation onto their parameter groups.

    Each loss's gradient is added to whatever the group's parameters already
    hold, as ``Tensor.backward`` would, so micro-batches accumulate.

    Parameters
    ----------
    module : nn.Module
        The wrapper whose parameters receive gradients.
    world_loss, actor_loss, value_loss : Tensor or None
        The three losses; ``None`` means the output holds none.
    actor_params, value_params : list[nn.Parameter]
        The groups the actor and critic losses belong to; the world loss
        takes every other parameter.
    model_name, wrapper_name : str
        Class names for the error message.
    """
    if world_loss is None or actor_loss is None or value_loss is None:
        raise ValueError(
            "backward() needs the losses; this output came from "
            f"{model_name} rather than {wrapper_name}."
        )

    params = list(module.parameters())
    held = [p.grad for p in params]
    grouped = {id(p) for p in (*actor_params, *value_params)}
    others = [p for p in params if id(p) not in grouped]
    fresh: dict[int, Tensor] = {}

    def isolate(loss: Tensor, group: list[nn.Parameter], *, retain_graph: bool) -> None:
        for param in params:
            param.grad = None
        loss.backward(retain_graph=retain_graph)
        for param in group:
            if param.grad is not None:
                fresh[id(param)] = param.grad

    try:
        isolate(actor_loss, actor_params, retain_graph=True)
        isolate(value_loss, value_params, retain_graph=True)
        isolate(world_loss, others, retain_graph=False)
    finally:
        for param, grad in zip(params, held, strict=True):
            param.grad = grad

    for param, grad in zip(params, held, strict=True):
        new = fresh.get(id(param))
        if new is not None:
            param.grad = new if grad is None else grad + new
