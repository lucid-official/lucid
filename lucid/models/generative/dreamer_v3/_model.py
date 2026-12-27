r"""DreamerV3 — Hafner et al., Nature 640 (2025).

The same machine as DreamerV2, with every place a domain-specific
constant used to be replaced by something scale-free.  The encoder,
decoder, RSSM, actor and lambda-returns are all the shared ones; what is
written here is how the four changes fit together and what each objective
now looks like.

Sequences are ``(B, T, ...)``, and ``actions[:, t]`` is the action taken
*into* step ``t``, as in the rest of the family.

Three losses, three optimisers — the same contract the earlier families
have, with the same :meth:`DreamerV3ForWorldModeling.backward` to spend
them correctly.

Where this departs from the released implementation, and why
---------------------------------------------------------

The paper's own architecture list — block GRU, RMS normalisation, SiLU —
is implemented: the first two live in :class:`~.RSSM` behind ``blocks``,
the third is the family's default activation.  What is left out is what
the released code has added *since*: extra dynamics layers, an
``absolute`` posterior variant, adaptive gradient clipping and LaProp.
The last two are optimiser behaviour and belong to :mod:`lucid.optim` if
anywhere.

Further departures are deliberate and worth stating because they are not
visible from the configuration:

* **Dense layers start as the release's do; the convolutions do not.**  The
  release draws every dense kernel from a fan-in-scaled truncated normal and
  starts every bias at zero (``winit: trunc_normal_in`` and a zero ``binit``,
  ``embodied/jax/nets.py:168-170, 233-234``).  Every dense layer here does
  (``dense_init``, on by default): the decoder's lift, the RSSM's projections
  and heads, the block-diagonal gates — with the release's own fan for those,
  the whole input width (``nets.py:196-197``) — and the reward, critic,
  continuation and policy heads.  Three outputs then take their own start on
  top: the reward predictor and both critics at zero (paper, Critic learning;
  ``outscale: 0.0``) and the policy at ``outscale: 0.01``, each with a zero
  bias.  The convolutional encoder and decoder are not dense layers, and they
  are not the release's either — the release alternates a 5x5 convolution with
  a max-pool (``rssm.py:230-241``) where these are the 4x4 stride-2 stack the
  earlier families share — so there is no like-for-like rule to match, and
  they keep :class:`~lucid.nn.Conv2d`'s default.

* The **replay critic reads detached features.**  The reference lets that
  loss reach the world model (``repval_grad: True``) because it has a
  single optimiser and a single loss.  This family has three parameter
  groups by construction, and :meth:`~DreamerV3ForWorldModeling.backward`
  gives the world model only its own gradient, so a gradient sent along
  that path would be discarded anyway.  Detaching makes that explicit
  rather than accidental.
* **Value normalisation and advantage normalisation are absent.**  The
  reference carries both, disabled (``impl: none``) in every published
  configuration including the ones for the paper's results.  A knob no
  one has ever turned is not worth a field.
"""

from dataclasses import dataclass
from typing import ClassVar, override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models._base import PretrainedModel
from lucid.models._utils._common import update_averages
from lucid.models._tasks import WorldModelingModel
from lucid.models._output import ModelOutput
from lucid.models.generative._common._actor import Actor
from lucid.models.generative._common._pixel_nets import (
    DenseHead,
    PixelDecoder,
    PixelEncoder,
    check_reconstruction_frames,
)
from lucid.models.generative._common import _returns
from lucid.models.generative._common._rssm import RSSM, RSSMState
from lucid.models.generative.dreamer_v3._config import DreamerV3Config
from lucid.models.generative.dreamer_v3._heads import _TwoHotHead
from lucid.models.generative.dreamer_v3._objectives import _ReturnNormaliser, _free_bits_kl

__all__ = [
    "DreamerV3Model",
    "DreamerV3ForWorldModeling",
    "DreamerV3Output",
    "DreamerV3BehaviorOutput",
]


# ─────────────────────────────────────────────────────────────────────────────
# Output dataclasses
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class DreamerV3BehaviorOutput(ModelOutput):
    r"""What the imagination pass produces.

    Attributes
    ----------
    actor_loss, value_loss : Tensor
        Scalars, each for its own optimiser.  ``value_loss`` already
        carries the replayed-trajectory term when one is configured.
    lambda_return : Tensor
        The targets, ``(N, H)``, bootstrapped from the *live* critic.
    return_scale : Tensor
        What the advantage was divided by — ``max(1, S)``, 0-d.  Exposed
        because it is the number that decides whether the entropy bonus
        is currently doing anything.
    entropy : Tensor
        Mean policy entropy over the scored states.
    imagined_reward, imagined_value : Tensor
        Along the imagined trajectory, ``(N, H + 1)``.
    imagined_action : Tensor
        What the actor proposed, ``(N, H, action_dim)``.
    imagined_discount : Tensor or None
        Predicted continuation probability, ``(N, H + 1)``; ``None`` when
        the discount is held constant.
    replay_value_loss : Tensor or None
        The critic's term over the replayed trajectory, before its scale
        is applied; ``None`` when that term is switched off.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models import dreamer_v3_12m_world_model
    >>> model = dreamer_v3_12m_world_model(action_dim=2, cnn_depth=2, stoch_size=3,
    ...     discrete=4, deter_size=8, hidden_size=8, actor_hidden=8,
    ...     value_hidden=8, reward_hidden=8, num_bins=5, horizon=3, pcont=False)
    >>> out = model(lucid.randn((1, 4, 3, 64, 64)), lucid.randn((1, 4, 2)),
    ...             lucid.randn((1, 4)))
    >>> out.behavior.lambda_return.shape
    (4, 3)
    """

    actor_loss: Tensor
    value_loss: Tensor
    lambda_return: Tensor
    return_scale: Tensor
    entropy: Tensor
    imagined_reward: Tensor
    imagined_value: Tensor
    imagined_action: Tensor
    imagined_discount: Tensor | None = None
    replay_value_loss: Tensor | None = None


@dataclass(slots=True)
class DreamerV3Output(ModelOutput):
    r"""What :class:`DreamerV3Model` returns after filtering a trajectory.

    Attributes
    ----------
    observation : Tensor
        Reconstruction, ``(B, T, C, 64, 64)``.
    reward, value : Tensor
        Predictions at each posterior state, ``(B, T)``, decoded from
        their bin distributions and back in the target's own units.
    posterior_stoch : Tensor
        The filtered latent, flattened, ``(B, T, stoch_size * discrete)``.
    posterior_logits, prior_logits : Tensor
        Class scores before and after seeing the frame,
        ``(B, T, stoch_size, discrete)``.
    deter : Tensor
        The deterministic path, ``(B, T, D)``.
    loss, recon_loss, reward_loss, pcont_loss : Tensor or None
        World-model terms, set only by
        :class:`DreamerV3ForWorldModeling`.
    dynamics_loss, representation_loss : Tensor or None
        The two halves of the divergence, already scaled and floored.
        Kept apart because their ratio is what a reader checks when a
        latent collapses.
    kl_loss : Tensor or None
        Their sum, for symmetry with the earlier families.
    behavior : DreamerV3BehaviorOutput or None
        Actor and critic terms, set only by that wrapper.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models import dreamer_v3_12m
    >>> model = dreamer_v3_12m(action_dim=2, cnn_depth=2, stoch_size=3, discrete=4,
    ...     deter_size=8, hidden_size=8, actor_hidden=8, value_hidden=8,
    ...     reward_hidden=8, num_bins=5)
    >>> out = model(lucid.randn((1, 2, 3, 64, 64)), lucid.randn((1, 2, 2)))
    >>> out.posterior_stoch.shape, out.posterior_logits.shape
    ((1, 2, 12), (1, 2, 3, 4))
    """

    observation: Tensor
    reward: Tensor
    value: Tensor
    posterior_stoch: Tensor
    posterior_logits: Tensor
    prior_logits: Tensor
    deter: Tensor

    loss: Tensor | None = None
    recon_loss: Tensor | None = None
    reward_loss: Tensor | None = None
    dynamics_loss: Tensor | None = None
    representation_loss: Tensor | None = None
    kl_loss: Tensor | None = None
    pcont_loss: Tensor | None = None
    behavior: DreamerV3BehaviorOutput | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Direct model
# ─────────────────────────────────────────────────────────────────────────────


class DreamerV3Model(PretrainedModel):
    r"""DreamerV2's architecture with distributional heads and a slow critic.

    Parameters
    ----------
    config : DreamerV3Config
        Frozen configuration.

    Notes
    -----
    Reference: Hafner, Pasukonis, Ba, and Norouzi, *"Mastering Diverse
    Domains through World Models"*, Nature 640 (2025), 647-653
    (arXiv:2301.04104).

    Two architectural differences from DreamerV2 are visible here.

    The reward and value heads are ``_TwoHotHead``\ s — they predict
    a distribution over exponentially spaced bins and are read back
    through ``symexp``, which is what decouples the gradients from the
    reward's magnitude.

    The critic is duplicated, but the copy plays the opposite role to
    DreamerV2's.  There the frozen copy produced the *targets*; here the
    returns bootstrap from the live critic and the slow copy appears only
    as a regulariser pulling the live one toward its own moving average.
    The copy is therefore updated every step by a small fraction rather
    than replaced wholesale on a schedule.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models import dreamer_v3_12m
    >>> model = dreamer_v3_12m(action_dim=2, cnn_depth=2, stoch_size=3, discrete=4,
    ...     deter_size=8, hidden_size=8, actor_hidden=8, value_hidden=8,
    ...     reward_hidden=8, num_bins=5)
    >>> _, posteriors = model.observe(lucid.randn((1, 3, 3, 64, 64)),
    ...                               lucid.randn((1, 3, 2)))
    >>> posteriors.is_discrete, model.act(posteriors, sample=False).shape
    (True, (1, 3, 2))
    """

    config_class: ClassVar[type[DreamerV3Config]] = DreamerV3Config
    base_model_prefix: ClassVar[str] = "dreamer_v3"

    def __init__(self, config: DreamerV3Config) -> None:
        super().__init__(config)
        self.encoder = PixelEncoder(
            config.in_channels, config.cnn_depth, config.act_fn, owner="DreamerV3"
        )
        self.rssm = RSSM(
            stoch_size=config.stoch_size,
            deter_size=config.deter_size,
            hidden_size=config.hidden_size,
            action_dim=config.action_dim,
            embed_size=config.embed_size,
            act_fn=config.act_fn,
            min_std=config.min_std,
            discrete=config.discrete,
            unimix=config.unimix,
            blocks=config.blocks,
            dense_init=config.dense_init,
        )
        self.decoder = PixelDecoder(
            config.latent_size,
            config.out_channels,
            config.cnn_depth,
            config.act_fn,
            dense_init=config.dense_init,
        )
        # The reward predictor and both critics start predicting exactly
        # zero (paper, Critic learning: "initialize the output weight matrix
        # of the reward predictor and critic to zeros"; released configs.yaml
        # rewhead.outscale and value.outscale 0.0).  A critic that opens by
        # asserting large returns sends the actor chasing them, and the slow
        # copy would then spend its whole warm-up defending that; a reward
        # head that does the same hands the critic those returns to learn.
        self.reward_head = _TwoHotHead(
            config.latent_size,
            config.reward_hidden,
            config.reward_layers,
            num_bins=config.num_bins,
            bin_range=config.bin_range,
            act_fn=config.act_fn,
            zero_init=True,
            dense_init=config.dense_init,
        )
        self.value_head = _TwoHotHead(
            config.latent_size,
            config.value_hidden,
            config.value_layers,
            num_bins=config.num_bins,
            bin_range=config.bin_range,
            act_fn=config.act_fn,
            zero_init=True,
            dense_init=config.dense_init,
        )
        self.slow_value_head = _TwoHotHead(
            config.latent_size,
            config.value_hidden,
            config.value_layers,
            num_bins=config.num_bins,
            bin_range=config.bin_range,
            act_fn=config.act_fn,
            zero_init=True,
            dense_init=config.dense_init,
        )
        self.pcont_head = (
            DenseHead(
                config.latent_size,
                config.value_hidden,
                config.pcont_layers,
                act_fn=config.act_fn,
                squeeze=True,
                dense_init=config.dense_init,
            )
            if config.pcont
            else None
        )
        self.actor = Actor(
            config.latent_size,
            config.actor_hidden,
            config.actor_layers,
            config.action_dim,
            config.act_fn,
            config.actor_min_std,
            discrete=config.action_space == "discrete",
            unimix=config.unimix,
            continuous_dist="bounded_normal",
            max_std=config.actor_max_std,
            outscale=config.actor_outscale,
            dense_init=config.dense_init,
        )
        self._sample = not config.mean_only

    def encode(self, observations: Tensor) -> Tensor:
        """Embed a frame sequence — ``(B, T, C, 64, 64) -> (B, T, embed_size)``."""
        return self.encoder(observations)

    def observe(
        self,
        observations: Tensor,
        actions: Tensor,
        state: RSSMState | None = None,
        *,
        sample: bool | None = None,
    ) -> tuple[RSSMState, RSSMState]:
        """Filter a trajectory into posterior states.

        Parameters
        ----------
        observations : Tensor
            Frames, ``(B, T, C, 64, 64)``.
        actions : Tensor
            Actions taken *into* each step, ``(B, T, action_dim)``.
        state : RSSMState or None, optional
            Starting belief; ``None`` starts from a uniform prior.
        sample : bool or None, optional, keyword-only
            Draw the latent, take its mode, or follow ``mean_only``.

        Returns
        -------
        priors, posteriors : RSSMState
            ``(B, T, ·)`` each, carrying categorical logits already mixed
            with ``unimix``.

        Examples
        --------
        >>> import lucid
        >>> from lucid.models import dreamer_v3_12m
        >>> model = dreamer_v3_12m(action_dim=2, cnn_depth=2, stoch_size=3,
        ...     discrete=4, deter_size=8, hidden_size=8, actor_hidden=8,
        ...     value_hidden=8, reward_hidden=8, num_bins=5)
        >>> obs, act = lucid.randn((1, 3, 3, 64, 64)), lucid.randn((1, 3, 2))
        >>> priors, posteriors = model.observe(obs, act)
        >>> posteriors.stoch.shape, posteriors.logits.shape
        ((1, 3, 12), (1, 3, 3, 4))

        ``unimix`` is already folded in: every class keeps at least
        ``unimix / discrete`` of the mass, so no outcome is ever ruled out:

        >>> floor = model.config.unimix / model.config.discrete
        >>> bool((lucid.softmax(posteriors.logits, dim=-1) >= floor).all())
        True
        """
        draw = self._sample if sample is None else sample
        return self.rssm.observe(self.encode(observations), actions, state, sample=draw)

    def decode(self, state: RSSMState) -> Tensor:
        """Reconstruct frames from a state — ``(B, T, C, 64, 64)``.

        Notes
        -----
        Frames are *not* passed through ``symlog``.  The transform is for
        quantities whose range differs between domains; a pixel is always
        in the same interval, and the reference applies it to vector
        observations and to reward and value only.
        """
        return self.decoder(state.feature)

    def predict_reward(self, state: RSSMState) -> Tensor:
        """Predict reward from a state — ``(B, T)``, in reward units."""
        return self.reward_head.predict(state.feature)

    def predict_value(self, state: RSSMState, *, slow: bool = False) -> Tensor:
        """Estimate a state's value — ``(B, T)``.

        Parameters
        ----------
        state : RSSMState
            The states to score.
        slow : bool, default=False, keyword-only
            Read the slow copy instead of the learning critic.  Note this
            is *not* where the returns come from — they bootstrap from
            the learner; the slow copy only regularises it.

        Returns
        -------
        Tensor
            Value estimates, in return units.

        Examples
        --------
        >>> import lucid
        >>> from lucid.models import dreamer_v3_12m
        >>> model = dreamer_v3_12m(action_dim=2, cnn_depth=2, stoch_size=3,
        ...     discrete=4, deter_size=8, hidden_size=8, actor_hidden=8,
        ...     value_hidden=8, reward_hidden=8, num_bins=5)
        >>> _, posteriors = model.observe(lucid.randn((1, 3, 3, 64, 64)),
        ...                               lucid.randn((1, 3, 2)))
        >>> value = model.predict_value(posteriors)
        >>> value.shape
        (1, 3)

        Both critics are zero-initialised, so an untrained critic asserts no
        return for the actor to chase, and the slow copy agrees with it:

        >>> slow = model.predict_value(posteriors, slow=True)
        >>> float(value.abs().max().item()), float(slow.abs().max().item())
        (0.0, 0.0)
        """
        head = self.slow_value_head if slow else self.value_head
        return head.predict(state.feature)

    def predict_pcont(self, state: RSSMState) -> Tensor:
        """Predict the discount at a state — logits, ``(B, T)``.

        Parameters
        ----------
        state : RSSMState
            The states to score.

        Returns
        -------
        Tensor
            Bernoulli logits; apply ``sigmoid`` for the probability.

        Raises
        ------
        ValueError
            If the model was configured without ``pcont``.

        Examples
        --------
        >>> import lucid
        >>> from lucid.models import dreamer_v3_12m
        >>> model = dreamer_v3_12m(action_dim=2, cnn_depth=2, stoch_size=3,
        ...     discrete=4, deter_size=8, hidden_size=8, actor_hidden=8,
        ...     value_hidden=8, reward_hidden=8, num_bins=5)
        >>> _, posteriors = model.observe(lucid.randn((1, 3, 3, 64, 64)),
        ...                               lucid.randn((1, 3, 2)))
        >>> logits = model.predict_pcont(posteriors)
        >>> logits.shape
        (1, 3)

        The head is on by default in this family; ``sigmoid`` gives the
        probability of continuing that imagination discounts by:

        >>> model.config.pcont
        True
        >>> keep = lucid.sigmoid(logits)
        >>> bool(((keep > 0) & (keep < 1)).all())
        True
        """
        if self.pcont_head is None:
            raise ValueError(
                "this model has no discount head; construct it with " "DreamerV3Config(pcont=True)"
            )
        return self.pcont_head(state.feature)

    def act(self, state: RSSMState, *, sample: bool = True) -> Tensor:
        """Propose actions — ``(B, T, action_dim)`` or ``(B, action_dim)``.

        Parameters
        ----------
        state : RSSMState
            A sequence or a single step; the rank is preserved.
        sample : bool, default=True, keyword-only
            Draw, or take the policy's mode.

        Returns
        -------
        Tensor
            One-hot when discrete.  Otherwise the mode lies inside
            ``(-1, 1)`` and a *draw* is a Gaussian around it that is not
            clipped, as the released policy's is not — the environment
            boundary clips it (:class:`~lucid.utils.rollout.LatentPolicy`
            does).

        Examples
        --------
        >>> import lucid
        >>> from lucid.models import dreamer_v3_12m
        >>> kwargs = dict(action_dim=2, cnn_depth=2, stoch_size=3, discrete=4,
        ...               deter_size=8, hidden_size=8, actor_hidden=8,
        ...               value_hidden=8, reward_hidden=8, num_bins=5)
        >>> model = dreamer_v3_12m(**kwargs)
        >>> obs, act = lucid.randn((1, 3, 3, 64, 64)), lucid.randn((1, 3, 2))
        >>> _, posteriors = model.observe(obs, act)
        >>> last = posteriors.map(lambda t: t[:, -1])
        >>> model.act(posteriors).shape, model.act(last).shape
        ((1, 3, 2), (1, 2))
        >>> bool((model.act(last, sample=False).abs() <= 1).all())  # the mode is squashed
        True

        A discrete action space picks one alternative instead, as a one-hot:

        >>> game = dreamer_v3_12m(action_space="discrete", **kwargs)
        >>> _, beliefs = game.observe(obs, act)
        >>> choice = game.act(beliefs.map(lambda t: t[:, -1]))
        >>> choice.shape, choice.sum(dim=-1).tolist()
        ((1, 2), [1.0])
        """
        return self.actor(state.feature, sample=sample)

    def imagine(
        self, state: RSSMState, horizon: int, *, sample: bool | None = None
    ) -> tuple[RSSMState, Tensor]:
        """Roll the dynamics forward under the actor's own policy.

        Parameters
        ----------
        state : RSSMState
            Flat starting beliefs, ``(N, ·)``.
        horizon : int
            Steps to imagine.
        sample : bool or None, optional, keyword-only
            Draw both latent and action, take their modes, or follow
            ``mean_only``.

        Returns
        -------
        states : RSSMState
            The imagined states including the start, ``(N, horizon + 1, ·)``.
        actions : Tensor
            What the actor proposed, ``(N, horizon, action_dim)``.

        Notes
        -----
        The state the actor reads is detached.  Unlike the earlier
        families this costs nothing: DreamerV3's actor is trained purely
        by the score function, so no gradient was ever going to travel
        back through the dynamics from the return.

        Examples
        --------
        >>> import lucid
        >>> from lucid.models import dreamer_v3_12m
        >>> model = dreamer_v3_12m(action_dim=2, cnn_depth=2, stoch_size=3,
        ...     discrete=4, deter_size=8, hidden_size=8, actor_hidden=8,
        ...     value_hidden=8, reward_hidden=8, num_bins=5)
        >>> _, posteriors = model.observe(lucid.randn((1, 3, 3, 64, 64)),
        ...                               lucid.randn((1, 3, 2)))

        Every filtered step becomes an imagination start:

        >>> start = posteriors.map(lambda t: t.reshape(3, *t.shape[2:]))
        >>> states, actions = model.imagine(start, horizon=5)
        >>> states.stoch.shape, states.logits.shape, actions.shape
        ((3, 6, 12), (3, 6, 3, 4), (3, 5, 2))

        Reward along the trajectory is decoded from its bins in reward
        units — one per state, the start included:

        >>> model.predict_reward(states).shape
        (3, 6)
        """
        draw = self._sample if sample is None else sample
        return self.rssm.imagine_with_actor(state, self.actor, horizon, sample=draw)

    @override
    def forward(self, observations: Tensor, actions: Tensor) -> DreamerV3Output:
        priors, posteriors = self.observe(observations, actions)
        return DreamerV3Output(
            observation=self.decode(posteriors),
            reward=self.predict_reward(posteriors),
            value=self.predict_value(posteriors),
            posterior_stoch=posteriors.stoch,
            posterior_logits=posteriors.categorical_logits(),
            prior_logits=priors.categorical_logits(),
            deter=posteriors.deter,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Task wrapper — the three objectives
# ─────────────────────────────────────────────────────────────────────────────


class DreamerV3ForWorldModeling(WorldModelingModel):
    r"""DreamerV3 with its world-model, actor and critic objectives.

    Parameters
    ----------
    config : DreamerV3Config
        Frozen configuration.

    Notes
    -----
    Reference: Hafner, Pasukonis, Ba, and Norouzi, *"Mastering Diverse
    Domains through World Models"*, Nature 640 (2025), 647-653
    (arXiv:2301.04104).

    Same three-optimiser contract as the earlier families, and the same
    reason for it.  Use :meth:`backward` — spending the losses by hand
    either contaminates the world model or raises, depending on the order.

    :meth:`update_slow_critic` must be called once per gradient step.  It
    is not folded into :meth:`backward` because it counts *optimiser*
    steps, not backward passes, and only the caller knows when one has
    happened.

    The indexing is simpler than DreamerV2's, and the simplification is
    the point.  Imagination produces ``H + 1`` states and ``H`` actions;
    ``action[t]`` is taken from ``state[t]``, the return ``R[t]`` starts
    at ``state[t]`` with the reward of arriving in ``state[t + 1]``
    (``r_{t+1}``), and the critic's estimate ``v[t]`` scores the same
    state.  So the advantage is ``R[t] - v(s_t)`` paired with
    ``log pi(a_t | s_t)`` at every ``t`` in ``0 .. H-1`` — the textbook
    alignment, available here because the actor is score-function only
    and does not need the one-step shift dynamics backpropagation forced
    on DreamerV2.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models import dreamer_v3_12m_world_model
    >>> model = dreamer_v3_12m_world_model(action_dim=2, cnn_depth=2, stoch_size=3,
    ...     discrete=4, deter_size=8, hidden_size=8, actor_hidden=8,
    ...     value_hidden=8, reward_hidden=8, num_bins=5, horizon=4, pcont=False)
    >>> out = model(lucid.randn((1, 3, 3, 64, 64)), lucid.randn((1, 3, 2)),
    ...             lucid.randn((1, 3)))
    >>> bool(out.loss.ndim == 0), bool(out.behavior.actor_loss.ndim == 0)
    (True, True)
    """

    config_class: ClassVar[type[DreamerV3Config]] = DreamerV3Config
    base_model_prefix: ClassVar[str] = "dreamer_v3"

    def __init__(self, config: DreamerV3Config) -> None:
        super().__init__(config)
        self.dreamer_v3 = DreamerV3Model(config)
        self._kl_weight = config.kl_weight
        self._dyn_scale = config.dyn_scale
        self._rep_scale = config.rep_scale
        self._pred_scale = config.pred_scale
        self._free_nats = config.free_nats
        self._horizon = config.horizon
        self._discount = config.discount
        self._lambda = config.lambda_
        self._actor_entropy = config.actor_entropy
        self._critic_ema = config.critic_ema
        self._critic_slowreg = config.critic_slowreg
        self._replay_value_scale = config.replay_value_scale
        self._pcont_scale = config.pcont_scale
        self.slow_critic_updates: Tensor
        self.register_buffer("slow_critic_updates", lucid.zeros((), dtype=lucid.int64))
        self.register_load_state_dict_pre_hook(
            _returns.assume_updated_average("slow_critic_updates", "dreamer_v3.slow_value_head")
        )
        self.returns = _ReturnNormaliser(
            decay=config.return_ema_decay, low=config.return_low, high=config.return_high
        )

    # ── parameter groups ─────────────────────────────────────────────────

    def world_parameters(self) -> list[nn.Parameter]:
        """Everything the world-model loss trains.

        Returns
        -------
        list of Parameter
            Encoder, RSSM, decoder, reward head, and the discount head
            when there is one.
        """
        model = self.dreamer_v3
        return _returns.world_model_parameters(
            model.encoder, model.rssm, model.decoder, model.reward_head, model.pcont_head
        )

    def actor_parameters(self) -> list[nn.Parameter]:
        """The actor's parameters.

        Returns
        -------
        list of Parameter
            Trained by ``actor_loss`` alone.
        """
        return list(self.dreamer_v3.actor.parameters())

    def value_parameters(self) -> list[nn.Parameter]:
        """The learning critic's parameters — *not* the slow copy.

        Returns
        -------
        list of Parameter
            Trained by ``value_loss``.  The slow copy is written by
            :meth:`update_slow_critic` and never by an optimiser, which is
            what makes it a fixed point to regress toward.
        """
        return list(self.dreamer_v3.value_head.parameters())

    def update_slow_critic(self) -> None:
        """Move the slow critic a little toward the live one.

        Notes
        -----
        Every gradient step, by ``critic_ema`` — 2% at the paper's value.
        DreamerV2 copied its target outright every hundred steps; a
        continuous average has no schedule to tune and no discontinuity
        for the critic's loss to step over.  The first call copies
        outright, since a slow critic left at its initialisation is not
        something worth regressing toward.

        The number of calls is the buffer ``slow_critic_updates``, so it is
        saved with the weights and a resumed run keeps its slow critic.  A
        checkpoint saved without it loads as already updated.
        """
        mix = 1.0 if int(self.slow_critic_updates.item()) == 0 else self._critic_ema
        update_averages(self.dreamer_v3.value_head, [(self.dreamer_v3.slow_value_head, 1.0 - mix)])
        self.slow_critic_updates.add_(1)

    # ── objectives ───────────────────────────────────────────────────────

    def _behavior(
        self, posteriors: RSSMState, rewards: Tensor, continues: Tensor | None
    ) -> DreamerV3BehaviorOutput:
        """Imagine under the policy and score it.

        Parameters
        ----------
        posteriors : RSSMState
            Filtered beliefs, flattened and detached into imagination
            starts.
        rewards : Tensor
            Reward that arrived with each replayed observation, ``(B, T)``
            — needed by the critic's replay term.
        continues : Tensor or None
            ``(B, T)``, ``0`` where the episode terminated on arriving.

        Returns
        -------
        DreamerV3BehaviorOutput
            Actor and critic terms.
        """
        model = self.dreamer_v3
        batch = int(posteriors.deter.shape[0])
        kept, start = _returns.prepare_imagination_starts(
            posteriors, has_pcont=model.pcont_head is not None
        )
        steps = int(kept.deter.shape[1])

        states, actions = model.imagine(start, self._horizon)
        reward = model.predict_reward(states)
        value = model.predict_value(states)

        pcont = None if model.pcont_head is None else F.sigmoid(model.predict_pcont(states))
        discount: float | Tensor = self._discount if pcont is None else pcont
        # The released code's indexing: the target of s_t reads r_{t+1} and
        # the continuation of s_{t+1}, and s_t is weighted by the continuations of
        # s_1 .. s_t.  The released weight also holds s_0's, a common factor that
        # is left out so that an untrained head does not scale the whole objective.
        arriving = None if pcont is None else _returns.shift_to_next_state(pcont)
        target = _returns.lambda_return(
            _returns.shift_to_next_state(reward),
            value,
            discount if arriving is None else arriving,
            self._lambda,
        )
        weight = _returns.imagination_weights(arriving, self._discount, self._horizon, like=target)

        scale = self.returns.update(target) if self.training else self.returns.scale
        actor_loss, entropy = self._actor_objective(states, actions, target, weight, scale)
        value_loss = self._critic_objective(states, target, weight)

        replay_loss: Tensor | None = None
        if self._replay_value_scale > 0.0:
            bootstrap = target[:, 0].reshape(batch, steps).detach()
            replay_loss = self._replay_critic_objective(
                kept,
                rewards[:, :steps],
                None if continues is None else continues[:, :steps],
                bootstrap,
            )
            value_loss = value_loss + self._replay_value_scale * replay_loss

        return DreamerV3BehaviorOutput(
            actor_loss=actor_loss,
            value_loss=value_loss,
            lambda_return=target,
            return_scale=scale,
            entropy=entropy,
            imagined_reward=reward,
            imagined_value=value,
            imagined_action=actions,
            imagined_discount=pcont,
            replay_value_loss=replay_loss,
        )

    def _actor_objective(
        self, states: RSSMState, actions: Tensor, target: Tensor, weight: Tensor, scale: Tensor
    ) -> tuple[Tensor, Tensor]:
        r"""The policy's objective — score function, on a scale-free advantage.

        Parameters
        ----------
        states : RSSMState
            Imagined states, ``(N, H + 1, ·)``.
        actions : Tensor
            What the policy proposed, ``(N, H, action_dim)``.
        target : Tensor
            Lambda-returns, ``(N, H)``.
        weight : Tensor
            Cumulative discount, ``(N, H)`` or broadcastable.
        scale : Tensor
            ``max(1, S)``, 0-d — the divisor that makes the advantage
            dimensionless.

        Returns
        -------
        actor_loss, entropy : Tensor
            The loss to minimise, and the mean entropy it was paid on.

        Notes
        -----
        .. math::

            \mathcal{L}(\theta) = -\,\mathbb{E}\Big[
                w_t \big(\mathrm{sg}\big[(R^\lambda_t - v(s_t)) / S\big]
                \log \pi_\theta(a_t \mid s_t)
                + \eta\, \mathrm{H}[\pi_\theta(\cdot \mid s_t)]\big)\Big].

        Only one estimator, for both action spaces.  Dreamer used dynamics
        backpropagation for continuous actions and the score function for
        discrete ones, and DreamerV2 kept the split; the normalisation
        above is what makes the score function's variance tolerable
        everywhere, so the split stops earning its keep.

        The division is by the *scale* alone and not a standardisation:
        subtracting the returns' mean as well would remove the sign of the
        advantage, which is the only thing the score function reads.
        """
        model = self.dreamer_v3
        horizon = self._horizon
        scored = states.map(lambda x: x[:, :horizon])
        feature = scored.feature.detach()

        baseline = model.predict_value(scored)
        advantage = ((target - baseline) / scale).detach()
        chosen = actions.detach()
        log_prob = model.actor.log_prob(feature, chosen)

        entropy = model.actor.entropy(feature)
        objective = log_prob * advantage + self._actor_entropy * entropy
        actor_loss = -(weight * objective).mean()
        return actor_loss, entropy.mean()

    def _critic_objective(self, states: RSSMState, target: Tensor, weight: Tensor) -> Tensor:
        """Two-hot cross-entropy against the returns, plus the slow-copy pull.

        Parameters
        ----------
        states : RSSMState
            Imagined states, ``(N, H + 1, ·)``.
        target : Tensor
            Lambda-returns, ``(N, H)``.
        weight : Tensor
            Cumulative discount.

        Returns
        -------
        Tensor
            A scalar.

        Notes
        -----
        Two terms.  The first fits the returns; the second fits the slow
        copy's own prediction at the same states, weighted by
        ``critic_slowreg``.  The second is what a target critic used to
        do, arranged so that the targets themselves stay fresh: the
        returns bootstrap from the live critic and only the *pull* is
        slow, where DreamerV2 froze the targets and left the critic
        chasing a stale estimate between refreshes.

        Reads detached states, so the critic's gradient reaches nothing
        but the critic.
        """
        model = self.dreamer_v3
        detached = states.map(lambda x: x[:, : self._horizon].detach())
        feature = detached.feature
        fitted = model.value_head.cross_entropy(feature, target.detach())
        toward_slow = model.value_head.cross_entropy(
            feature, model.slow_value_head.predict(feature).detach()
        )
        return (weight * (fitted + self._critic_slowreg * toward_slow)).mean()

    def _replay_critic_objective(
        self, posteriors: RSSMState, rewards: Tensor, continues: Tensor | None, bootstrap: Tensor
    ) -> Tensor:
        """The same critic loss, over what actually happened.

        Parameters
        ----------
        posteriors : RSSMState
            Filtered beliefs, ``(B, T, ·)``.
        rewards : Tensor
            Reward that arrived with each observation, ``(B, T)``.  The
            target of step ``t`` reads ``rewards[:, t + 1]``.
        continues : Tensor or None
            ``(B, T)``, ``0`` where the episode terminated on arriving.
        bootstrap : Tensor
            The imagined return at each posterior state, ``(B, T)``.  Only
            its last column is used — it closes the replayed sequence with
            an estimate that looks past the end of the chunk, which the
            critic's own value at that step cannot do.

        Returns
        -------
        Tensor
            A scalar.

        Raises
        ------
        ValueError
            If the sequence is a single step, which leaves no return to
            compute.

        Notes
        -----
        The critic sees imagined states almost exclusively, and imagined
        states are wherever the world model happens to have wandered.
        Training it on replayed states as well anchors it to the
        distribution the agent is actually in.  This is the term the
        reference weights at ``0.3``.

        Features are detached — see the module docstring for why that
        differs from the reference and why the difference is not
        observable under this family's three-optimiser contract.
        """
        if int(rewards.shape[1]) < 2:
            raise ValueError(
                "the replayed critic term needs at least two steps, got " f"{int(rewards.shape[1])}"
            )
        model = self.dreamer_v3
        feature = posteriors.feature.detach()
        estimate = model.value_head.predict(feature).detach()
        # Everything but the last step is the critic's own estimate; the
        # last is the imagined return, which is the only thing here that
        # knows what comes after the chunk.
        value = lucid.cat([estimate[:, :-1], bootstrap[:, -1:]], dim=1)

        discount: float | Tensor = (
            self._discount
            if continues is None
            else self._discount * _returns.shift_to_next_state(continues)
        )
        target = _returns.lambda_return(
            _returns.shift_to_next_state(rewards), value, discount, self._lambda
        )

        scored = feature[:, : int(target.shape[1])]
        fitted = model.value_head.cross_entropy(scored, target.detach())
        toward_slow = model.value_head.cross_entropy(
            scored, model.slow_value_head.predict(scored).detach()
        )
        return (fitted + self._critic_slowreg * toward_slow).mean()

    def backward(self, output: DreamerV3Output) -> None:
        """Give every parameter group the gradient of its own loss.

        The gradients add to any the parameters already hold, as
        ``Tensor.backward``'s do: call ``zero_grad`` between optimiser steps,
        or leave them to accumulate over micro-batches.

        Parameters
        ----------
        output : DreamerV3Output
            The result of :meth:`forward`, with ``behavior`` populated.

        Raises
        ------
        ValueError
            If ``output`` carries no losses.

        Notes
        -----
        Identical in shape to the earlier families', and identical in
        motivation: the three losses share one graph, so backpropagating
        them by hand either lets the actor's gradient descend the world
        model or raises on a parameter the imagination's graph still
        needed.

        Examples
        --------
        >>> import lucid
        >>> import lucid.optim as optim
        >>> from lucid.models import dreamer_v3_12m_world_model
        >>> model = dreamer_v3_12m_world_model(action_dim=2, cnn_depth=2,
        ...     stoch_size=3, discrete=4, deter_size=8, hidden_size=8,
        ...     actor_hidden=8, value_hidden=8, reward_hidden=8, num_bins=5,
        ...     horizon=3, pcont=False)
        >>> groups = (model.world_parameters(), model.actor_parameters(),
        ...           model.value_parameters())
        >>> opts = [optim.Adam(g, lr=1e-4) for g in groups]
        >>> out = model(lucid.randn((1, 3, 3, 64, 64)),
        ...             lucid.randn((1, 3, 2)), lucid.randn((1, 3)))
        >>> for opt in opts:
        ...     opt.zero_grad()
        >>> model.backward(out)
        >>> [all(p.grad is not None for p in g) for g in groups]
        [True, True, True]

        The slow critic is no optimiser's to move — it holds no gradient,
        and is pulled toward the learner by :meth:`update_slow_critic`,
        called once per step:

        >>> slow = model.dreamer_v3.slow_value_head.parameters()
        >>> any(p.grad is not None for p in slow)
        False
        >>> for opt in opts:
        ...     opt.step()
        >>> model.update_slow_critic()
        """
        behavior = output.behavior
        _returns.isolated_world_actor_value_backward(
            self,
            world_loss=output.loss,
            actor_loss=None if behavior is None else behavior.actor_loss,
            value_loss=None if behavior is None else behavior.value_loss,
            actor_params=self.actor_parameters(),
            value_params=self.value_parameters(),
            model_name="DreamerV3Model",
            wrapper_name="DreamerV3ForWorldModeling",
        )

    @override
    def forward(
        self,
        observations: Tensor,
        actions: Tensor,
        rewards: Tensor,
        discounts: Tensor | None = None,
    ) -> DreamerV3Output:
        """Train the world model and the behaviour on one batch.

        Parameters
        ----------
        observations : Tensor
            Frames, ``(B, T, C, 64, 64)``.
        actions : Tensor
            Actions taken *into* each step, ``(B, T, action_dim)``.
        rewards : Tensor
            ``(B, T)``, the reward that arrived with each observation, ``0``
            at an episode's first step
            (:class:`~lucid.utils.rollout.Episode`).
        discounts : Tensor or None, optional
            ``(B, T)``, ``0`` where the episode terminated on arriving at
            that observation.  Required when the config asks for a discount
            head.

        Returns
        -------
        DreamerV3Output
            ``loss`` is the world-model loss; the behaviour losses are on
            ``.behavior`` and take their own optimisers.

        Raises
        ------
        ValueError
            If ``pcont`` is configured and ``discounts`` is omitted.

        Notes
        -----
        The reward term is a two-hot cross-entropy rather than a squared
        error, so a domain whose rewards are in the thousands produces
        gradients of the same size as one whose rewards are in
        hundredths.  The reconstruction stays a squared error: pixels are
        already in a fixed range and have nothing to normalise away.
        """
        check_reconstruction_frames(self, observations)
        model = self.dreamer_v3
        priors, posteriors = model.observe(observations, actions)
        reconstruction = model.decode(posteriors)

        b = int(observations.shape[0])
        t = int(observations.shape[1])
        diff = (reconstruction - observations) ** 2
        recon_loss = 0.5 * diff.reshape(b, t, -1).sum(dim=-1).mean()
        reward_loss = model.reward_head.loss(posteriors.feature, rewards)
        dynamics_loss, representation_loss = _free_bits_kl(
            posteriors,
            priors,
            dyn_scale=self._dyn_scale,
            rep_scale=self._rep_scale,
            free_nats=self._free_nats,
        )
        kl_loss = dynamics_loss + representation_loss
        loss = self._pred_scale * (recon_loss + reward_loss) + self._kl_weight * kl_loss

        pcont_loss = _returns.pcont_bce_loss(
            model.pcont_head,
            model.predict_pcont,
            posteriors,
            discounts,
            discount=self._discount,
            scale=self._pcont_scale,
        )
        if pcont_loss is not None:
            loss = loss + pcont_loss

        return DreamerV3Output(
            observation=reconstruction,
            reward=model.predict_reward(posteriors),
            value=model.predict_value(posteriors),
            posterior_stoch=posteriors.stoch,
            posterior_logits=posteriors.categorical_logits(),
            prior_logits=priors.categorical_logits(),
            deter=posteriors.deter,
            loss=loss,
            recon_loss=recon_loss,
            reward_loss=reward_loss,
            dynamics_loss=dynamics_loss,
            representation_loss=representation_loss,
            kl_loss=kl_loss,
            pcont_loss=pcont_loss,
            behavior=self._behavior(posteriors, rewards, discounts),
        )
