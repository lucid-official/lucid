"""Shared base configs for ``lucid.models.generative``.

Mirrors the role of :class:`LanguageModelConfig` for text models: the common
fields every generative family needs are captured here once, so family
configs only add their unique knobs.

Two tiers:

    * :class:`GenerativeModelConfig` — every generative family (VAE / DDPM /
      NCSN / future flow models).  Holds the image shape and the trunk
      activation.
    * :class:`DiffusionModelConfig` — adds noise-schedule knobs used by
      every diffusion family.  VAE skips this tier.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol, get_args, override

from lucid.diffeq import canonical_method
from lucid.models._base import ModelConfig
from lucid.models._utils._common import (
    check_choice,
    check_divisible,
    check_dropout,
    check_non_negative,
    check_positive,
    check_probability,
    declared_choices,
)

# Activation alias accepted by every generative family.  Diffusion U-Nets
# typically use SiLU (Swish); VAEs use either SiLU or ReLU; the world
# models split — PlaNet specifies ReLU, Dreamer specifies ELU.
GenerativeActivation = Literal["silu", "swish", "relu", "gelu", "elu"]

# What a family accepts when its architecture fixes the activation to SiLU: the adaLN
# modulation of a DiT-style transformer, the SwiGLU gate, the U-Net of released weights.
# ``swish`` is the same function under its other name, so it names the same network.
SiLUActivation = Literal["silu", "swish"]

# How a world model's dense layers start.  ``"default"`` leaves each layer as
# its constructor drew it; ``"fan_in_trunc_normal"`` is the released
# DreamerV3's ``winit: trunc_normal_in`` with zero biases — see ``_init``.
DenseInit = Literal["default", "fan_in_trunc_normal"]

# Noise schedule shape — see ``make_beta_schedule`` in ``_utils/_generative``.
BetaSchedule = Literal["linear", "cosine", "scaled_linear"]

# What a diffusion network is trained to emit at each step.
PredictionType = Literal["epsilon", "sample", "v_prediction"]

# What a family accepts when its training loss and its sampler both read the network output
# as the noise (DiT, Stable Diffusion): ``"sample"`` and ``"v_prediction"`` would build the
# same network and sample it wrongly.
EpsilonPrediction = Literal["epsilon"]

# The likelihood a reconstructing model scores its output under: squared error on the
# pixels, or Bernoulli cross-entropy on logits.
ReconLoss = Literal["mse", "bce"]

# Whether a world model's actions are a bounded vector or a choice among alternatives.
ActionSpace = Literal["continuous", "discrete"]

# How a continuous flow obtains the divergence of its vector field when it scores
# likelihood.  ``"exact"`` sums the diagonal of the Jacobian, one vector-Jacobian
# product per dimension, which is affordable only at low dimension.  ``"hutchinson"``
# spends one product on an unbiased estimate, which is what lets the same flow reach
# image scale.  Training the regression-style flows needs none of this.
TraceMethod = Literal["exact", "hutchinson"]

# Distribution the Hutchinson probe vector is drawn from.  Both give an unbiased
# estimate; Rademacher has the lower variance of the two and is the usual default.
TraceNoise = Literal["rademacher", "gaussian"]

# Factorised base distribution of a normalizing flow's latent space — see
# ``flow_prior_log_prob`` in ``_utils/_generative``.
FlowPrior = Literal["logistic", "gaussian"]


@dataclass(frozen=True)
class GenerativeModelConfig(ModelConfig):
    """Shared base for image-generative families.

    Args:
        sample_size: Output spatial resolution in pixels.  Square images use
            an int (``32`` → ``32 × 32``); rectangular targets pass a tuple.
        in_channels: Input image channels (3 for RGB, 1 for greyscale, 4
            for VAE latent samples, …).
        out_channels: Output channels — usually equal to ``in_channels``;
            diffusion models that predict variance use ``2 * in_channels``.
        act_fn: Activation used inside the trunk.  Most modern image
            generators default to ``"silu"``.  A family whose architecture fixes
            the activation narrows this to :data:`SiLUActivation`.

    Examples
    --------
    >>> from lucid.models.generative._common._config import GenerativeModelConfig
    >>> cfg = GenerativeModelConfig()
    >>> cfg.model_type
    'generative'
    >>> cfg.in_channels
    3
    """

    model_type: ClassVar[str] = "generative"

    sample_size: int | tuple[int, int] = 32
    in_channels: int = 3
    out_channels: int = 3
    act_fn: GenerativeActivation = "silu"

    def __post_init__(self) -> None:
        # The set is the annotation of the concrete class, so a family that narrows ``act_fn``
        # (SiLUActivation) is held to what it declares without a check of its own.
        check_choice(
            type(self).__name__, "act_fn", self.act_fn, declared_choices(type(self), "act_fn")
        )
        if isinstance(self.sample_size, tuple):
            # Annotated as a pair, but a dataclass does not enforce the arity.
            sides: tuple[int, ...] = self.sample_size
            if len(sides) != 2 or any(s <= 0 for s in sides):
                raise ValueError(
                    f"sample_size tuple must be (H, W) with both positive, got {self.sample_size}"
                )
        check_positive(
            type(self).__name__,
            sample_size=self.sample_size,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
        )

    @property
    def sample_hw(self) -> tuple[int, int]:
        """tuple of int: ``(height, width)``, whichever way ``sample_size`` was written."""
        size = self.sample_size
        return (size, size) if isinstance(size, int) else (size[0], size[1])


@dataclass(frozen=True)
class DiffusionModelConfig(GenerativeModelConfig):
    r"""Shared base for *diffusion*-family generative models.

    Args:
        num_train_timesteps: Number of forward-process steps ``T``.  DDPM
            uses 1000, NCSN traditionally a smaller grid.
        beta_start: First step's noise rate ``β_1``, the low end of the
            linear schedule.  Ignored when ``beta_schedule == "cosine"``.
        beta_end: Last step's noise rate ``β_T``, the high end of the
            same schedule.  Ignored when ``beta_schedule == "cosine"``.
        beta_schedule: ``"linear"`` (Ho et al., 2020), ``"scaled_linear"``
            (Rombach et al., 2022 — linear in ``sqrt(beta)``, then squared;
            *not* the same curve as ``"linear"`` between the same
            endpoints) or ``"cosine"`` (Nichol
            & Dhariwal, 2021 — improves low-resolution sample quality).
        prediction_type: What the network predicts at each step.  ``"epsilon"``
            (the noise, default) is the canonical Ho parameterisation;
            ``"sample"`` predicts ``x_0`` directly; ``"v_prediction"`` is the
            Imagen / Progressive Distillation reparameterisation
            :math:`v = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,x_0`.
            All three are DDPM's; a family whose loss and sampler are written
            for the noise alone (DiT, Stable Diffusion) narrows this to
            :data:`EpsilonPrediction`.

    Examples
    --------
    >>> from lucid.models.generative._common._config import DiffusionModelConfig
    >>> cfg = DiffusionModelConfig()
    >>> cfg.model_type
    'diffusion'
    >>> cfg.in_channels
    3
    """

    model_type: ClassVar[str] = "diffusion"

    num_train_timesteps: int = 1_000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: BetaSchedule = "linear"
    prediction_type: PredictionType = "epsilon"

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        owner = type(self).__name__
        check_choice(owner, "beta_schedule", self.beta_schedule, get_args(BetaSchedule))
        check_choice(
            owner,
            "prediction_type",
            self.prediction_type,
            declared_choices(type(self), "prediction_type"),
        )
        check_positive(owner, num_train_timesteps=self.num_train_timesteps)
        if not 0.0 < self.beta_start < self.beta_end < 1.0:
            raise ValueError(
                f"Require 0 < beta_start < beta_end < 1, got "
                f"start={self.beta_start}, end={self.beta_end}"
            )


@dataclass(frozen=True)
class NormalizingFlowConfig(GenerativeModelConfig):
    """Shared base for *normalizing-flow* families (exact likelihood).

    A flow is a bijection ``f`` between data and a factorised latent space,
    trained by maximising ``log p(x) = log p_H(f(x)) + log|det ∂f/∂x|``.
    Every family therefore needs to declare which base distribution the
    latent is measured against; the bijection's own knobs (coupling depth,
    scale parameterisation, …) stay in the family config.

    Args:
        prior: Factorised base distribution over ``h = f(x)``.
            ``"logistic"`` — heavier-tailed, the default in Dinh et al.,
            2014 for dequantised pixel data; ``"gaussian"`` — standard
            normal.

    Examples
    --------
    >>> from lucid.models.generative._common._config import NormalizingFlowConfig
    >>> cfg = NormalizingFlowConfig()
    >>> cfg.model_type
    'normalizing_flow'
    >>> cfg.in_channels
    3
    """

    model_type: ClassVar[str] = "normalizing_flow"

    prior: FlowPrior = "logistic"

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        check_choice(type(self).__name__, "prior", self.prior, get_args(FlowPrior))


__all__ = [
    "GenerativeModelConfig",
    "DiffusionModelConfig",
    "NormalizingFlowConfig",
    "WorldModelConfig",
    "GenerativeActivation",
    "SiLUActivation",
    "DenseInit",
    "BetaSchedule",
    "PredictionType",
    "EpsilonPrediction",
    "ActionSpace",
    "ReconLoss",
    "FlowPrior",
    "TraceMethod",
    "TraceNoise",
    "check_dense_init",
    "square_side",
    "patch_grid_side",
    "check_patch_grid",
    "check_transformer_backbone",
    "patch_token_count",
    "check_sample_space_channels",
    "check_noise_prediction_channels",
    "check_unet_trunk",
    "check_unet_stages",
    "check_unet_tiles",
    "check_sample_tiles",
    "check_unet_group_widths",
    "check_unet_attention_heads",
    "check_ode_solver",
    "check_imagination_agent",
]


#: The only frame size the shared world-model convolutional schedule produces —
#: see :mod:`lucid.models.generative._common._pixel_nets`.
WORLD_MODEL_IMAGE_SIZE = 64


def check_dense_init(dense_init: str) -> None:
    """Reject a ``dense_init`` that names no initialiser.

    Lives with the configs, which validate their fields without importing
    ``nn``; the blocks that act on the value (``_init``) call it too, so a
    block built by hand is refused the same way a config is.

    Parameters
    ----------
    dense_init : str
        The value to check.

    Raises
    ------
    ValueError
        If ``dense_init`` is not one of :data:`DenseInit`.

    Examples
    --------
    >>> from lucid.models.generative._common._config import check_dense_init
    >>> check_dense_init("fan_in_trunc_normal")
    >>> check_dense_init("glorot")
    Traceback (most recent call last):
        ...
    ValueError: dense_init must be one of ('default', 'fan_in_trunc_normal'), got 'glorot'
    """
    if dense_init not in get_args(DenseInit):
        raise ValueError(f"dense_init must be one of {get_args(DenseInit)}, got {dense_init!r}")


@dataclass(frozen=True)
class WorldModelConfig(GenerativeModelConfig):
    r"""Shared base for *world-model* families (latent dynamics from pixels).

    A world model learns an environment's transition function in a compact
    latent space and generates futures there, never rendering a frame in
    order to decide anything.  Every family in this group carries PlaNet's
    recurrent state-space model — a deterministic path ``h`` beside a
    stochastic latent ``s`` — and reads pixels through the same
    convolutional stack, so the state geometry, the encoder width and the
    variational bound's two knobs are declared once here.

    What each family does *with* the learned dynamics is what separates
    them, and that stays in the family config: PlaNet plans over them,
    Dreamer trains an actor and a critic on them.

    Args:
        sample_size: Frame resolution.  Must be 64 — the shared
            convolutional schedule lands on that and nothing else.
        action_dim: Width of the action vector conditioning the
            transition.  Genuinely task-dependent — the Control Suite
            tasks range from 1 to 12 — so there is no paper value to
            inherit and it must be set per use.
        stoch_size: Width of the stochastic latent :math:`s`.
        deter_size: Width of the deterministic latent :math:`h`.
        hidden_size: Width of the hidden layer inside the RSSM heads.
        cnn_depth: Channel width of the first encoder convolution; the
            stack widens ``depth, 2*depth, 4*depth, 8*depth``.  A scale
            knob, not a shape knob — the spatial schedule is fixed.
        min_std: Floor on the latent standard deviation.
        mean_only: Take the latent's mean instead of sampling it, making
            the whole recurrence deterministic.
        free_nats: The KL is clamped below at this value before it enters
            the loss, so no gradient is spent driving an already-small
            divergence lower.
        kl_weight: Multiplier :math:`\beta` on the clamped KL.

    Notes:
        Every default here is a value **both** PlaNet (Hafner et al., 2019)
        and Dreamer (Hafner et al., 2020) state.  Fields the two papers
        specify differently — ``act_fn``, the reward head's width and depth
        — are deliberately *not* hoisted, because this class would then
        have to pick a number neither paper backs.  Promoting a field here
        means the families were observed to agree, not that they could.

    Examples
    --------
    >>> from lucid.models.generative._common._config import WorldModelConfig
    >>> cfg = WorldModelConfig()
    >>> cfg.model_type
    'world_model'
    >>> cfg.hidden_size, cfg.in_channels
    (200, 3)
    """

    model_type: ClassVar[str] = "world_model"

    sample_size: int | tuple[int, int] = WORLD_MODEL_IMAGE_SIZE

    action_dim: int = 1

    stoch_size: int = 30
    deter_size: int = 200
    hidden_size: int = 200
    cnn_depth: int = 32
    min_std: float = 0.1
    mean_only: bool = False

    free_nats: float = 3.0
    kl_weight: float = 1.0

    @override
    def __post_init__(self) -> None:
        super().__post_init__()

        size = self.sample_size
        square = size if isinstance(size, int) else None
        if isinstance(size, tuple):
            square = size[0] if size[0] == size[1] else None
        if square != WORLD_MODEL_IMAGE_SIZE:
            raise ValueError(
                f"the world models' convolutional schedule only produces "
                f"{WORLD_MODEL_IMAGE_SIZE}x{WORLD_MODEL_IMAGE_SIZE} frames; got "
                f"sample_size={self.sample_size}. Scale the model with "
                f"cnn_depth / deter_size / stoch_size instead."
            )
        # The decoder's frame is scored against the observation the encoder
        # read, in the reconstruction term of every family's bound.
        check_sample_space_channels(self.in_channels, self.out_channels, "the decoded frame")

        owner = type(self).__name__
        check_positive(
            owner,
            action_dim=self.action_dim,
            stoch_size=self.stoch_size,
            deter_size=self.deter_size,
            hidden_size=self.hidden_size,
            cnn_depth=self.cnn_depth,
            min_std=self.min_std,
        )
        check_non_negative(owner, free_nats=self.free_nats, kl_weight=self.kl_weight)

    @property
    def embed_size(self) -> int:
        """Width of the encoder output — ``8 * cnn_depth`` over a 2x2 grid."""
        return 8 * self.cnn_depth * 2 * 2

    @property
    def latent_size(self) -> int:
        """Width of the full latent ``[h; s]`` the decoder and heads read."""
        return self.deter_size + self.stoch_size


# ── the patch grid of the DiT-backbone families ──────────────────────────────


def square_side(sample_size: int | tuple[int, int], reason: str) -> int:
    """The side of a square ``sample_size``, refusing a rectangle.

    The one place a family that is built over a square grid learns its side.
    A rectangle must not reach it as ``sample_size[0]``: that builds the
    square model silently, and the mismatch surfaces — if at all — as a shape
    error far from the config.

    Parameters
    ----------
    sample_size : int or tuple of int
        A config's ``sample_size``.
    reason : str
        Why the family needs a square, worded to follow "must be square —".

    Returns
    -------
    int
        ``sample_size`` itself, or the common side of a ``(side, side)`` pair.

    Raises
    ------
    ValueError
        If ``sample_size`` is a pair with unequal sides.
    """
    if isinstance(sample_size, int):
        return sample_size
    height, width = sample_size
    if height != width:
        raise ValueError(f"sample_size must be square — {reason}, got {sample_size}")
    return height


def patch_grid_side(sample_size: int | tuple[int, int]) -> int:
    """The side of the square latent a DiT backbone cuts into patches.

    Parameters
    ----------
    sample_size : int or tuple of int
        A config's ``sample_size``.

    Returns
    -------
    int
        The side of ``sample_size``.

    Raises
    ------
    ValueError
        If ``sample_size`` is a rectangle: the position table, the
        unpatchify and the latent-size check all assume a ``grid x grid``
        token grid.
    """
    return square_side(
        sample_size, "the patch grid's position table and unpatchify assume a square token grid"
    )


def check_patch_grid(
    owner: str,
    sample_size: int | tuple[int, int],
    patch_size: int,
    hidden_size: int,
    num_heads: int,
) -> None:
    """Refuse a patch grid a DiT backbone cannot be built over.

    DiT, MeanFlow and TVM cut the latent into ``patch_size`` squares, embed
    each with a two-axis sine-cosine table and attend over them with
    ``num_heads`` heads; each of those needs the divisibility checked here.

    Parameters
    ----------
    owner : str
        The config class, named in the messages.
    sample_size : int or tuple of int
        Side of the latent; a pair must have equal sides.
    patch_size : int
        Side of a patch.
    hidden_size : int
        Token width.
    num_heads : int
        Attention heads.

    Raises
    ------
    ValueError
        If ``sample_size`` is a rectangle, ``patch_size`` is not positive or
        does not divide the side, or the width is not divisible by 4 (the
        positional table) or by the heads.
    """
    side = patch_grid_side(sample_size)
    # A partial patch has no token to live in.
    check_divisible(owner, "sample_size", side, "patch_size", patch_size)
    # The positional table splits the width into sine and cosine over each of two axes.
    check_divisible(owner, "hidden_size", hidden_size, "the positional table's four parts", 4)
    check_divisible(owner, "hidden_size", hidden_size, "num_heads", num_heads)


class _TransformerBackboneConfig(Protocol):
    """The fields a patch-token transformer config shares (read-only views)."""

    @property
    def sample_size(self) -> int | tuple[int, int]: ...
    @property
    def patch_size(self) -> int: ...
    @property
    def hidden_size(self) -> int: ...
    @property
    def num_heads(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def frequency_embedding_size(self) -> int: ...
    @property
    def num_classes(self) -> int: ...
    @property
    def mlp_ratio(self) -> float: ...


def patch_token_count(config: _TransformerBackboneConfig) -> int:
    """Tokens a backbone cuts its square latent into — ``(side / patch)^2``.

    Parameters
    ----------
    config : DiTConfig or MeanFlowConfig or TVMConfig
        A config with ``sample_size`` and ``patch_size``.

    Returns
    -------
    int
        The token count.

    Raises
    ------
    ValueError
        If ``sample_size`` is a rectangle.
    """
    return (patch_grid_side(config.sample_size) // config.patch_size) ** 2


def check_transformer_backbone(config: _TransformerBackboneConfig) -> None:
    """Refuse a DiT-style backbone that cannot be built from ``config``.

    The patch grid (:func:`check_patch_grid`), a positive ``depth`` and
    ``num_classes`` (the label table has ``num_classes + 1`` rows, the extra
    one the classifier-free-guidance null), a positive ``mlp_ratio``, and an
    even, positive ``frequency_embedding_size`` (the timestep sinusoid is half
    cosine, half sine) — the checks DiT, MeanFlow and TVM make first, once.

    Parameters
    ----------
    config : DiTConfig or MeanFlowConfig or TVMConfig
        A config with ``sample_size``, ``patch_size``, ``hidden_size``,
        ``num_heads``, ``depth``, ``num_classes``, ``mlp_ratio`` and
        ``frequency_embedding_size``.

    Raises
    ------
    ValueError
        As :func:`check_patch_grid`, or if ``depth``, ``num_classes``,
        ``mlp_ratio`` or ``frequency_embedding_size`` is not positive, or the
        last is odd.
    """
    owner = type(config).__name__
    check_positive(
        owner,
        patch_size=config.patch_size,
        hidden_size=config.hidden_size,
        num_heads=config.num_heads,
        depth=config.depth,
        num_classes=config.num_classes,
        frequency_embedding_size=config.frequency_embedding_size,
        mlp_ratio=config.mlp_ratio,
    )
    check_patch_grid(
        owner, config.sample_size, config.patch_size, config.hidden_size, config.num_heads
    )
    # The sinusoid is half cosine, half sine.
    check_divisible(
        owner,
        "frequency_embedding_size",
        config.frequency_embedding_size,
        "the cosine/sine split",
        2,
    )


# ── fields that live in the sample's own space ───────────────────────────────


def check_sample_space_channels(in_channels: int, out_channels: int, quantity: str) -> None:
    """Refuse an output width other than the input's, for an in-place field.

    A family whose network predicts something the objective or the sampler
    adds to, or compares with, the input — a velocity, a displacement, a
    bijection's image — needs the two widths equal.  A mismatch would
    otherwise pass construction and fail as a broadcast error deep in the
    forward pass or the sampler.

    Parameters
    ----------
    in_channels : int
        The config's ``in_channels``.
    out_channels : int
        The config's ``out_channels``.
    quantity : str
        What the network predicts, for the message — ``"the velocity"``.

    Raises
    ------
    ValueError
        If the widths differ.
    """
    if in_channels != out_channels:
        raise ValueError(
            f"{quantity} lives in the sample's own space, so in_channels must "
            f"equal out_channels; got {in_channels} and {out_channels}"
        )


def check_noise_prediction_channels(in_channels: int, out_channels: int, learn_sigma: bool) -> None:
    r"""Refuse an output width other than the noise prediction's.

    A noise-predicting network emits :math:`\epsilon_\theta` in the sample's
    own space (Ho et al., 2020), and with a learned covariance a variance
    beside it (Nichol & Dhariwal, 2021): ``in_channels``, or twice that.
    Nothing else is a choice, and the objective and the sampler split the
    output at ``in_channels``.

    Parameters
    ----------
    in_channels : int
        The config's ``in_channels``.
    out_channels : int
        The config's ``out_channels``.
    learn_sigma : bool
        Whether the network also predicts the variance.

    Raises
    ------
    ValueError
        If ``out_channels`` is not the width those two fix.
    """
    expected = 2 * in_channels if learn_sigma else in_channels
    if out_channels != expected:
        raise ValueError(
            f"out_channels must be {expected} for learn_sigma={learn_sigma} with "
            f"in_channels={in_channels}, got {out_channels} — the network emits "
            f"a noise and, when the covariance is learned, a variance beside it"
        )


# ── the convolutional U-Net trunk of the diffusion / flow families ────────────


class _UNetTrunkConfig(Protocol):
    """The fields a ``base_channels * channel_mult`` U-Net config shares (read-only views)."""

    @property
    def sample_hw(self) -> tuple[int, int]: ...
    @property
    def base_channels(self) -> int: ...
    @property
    def channel_mult(self) -> Sequence[int]: ...
    @property
    def num_res_blocks(self) -> int: ...
    @property
    def attention_resolutions(self) -> Sequence[int]: ...
    @property
    def resnet_groups(self) -> int: ...
    @property
    def dropout(self) -> float: ...


def check_unet_trunk(config: _UNetTrunkConfig) -> None:
    """Refuse a U-Net trunk whose width, depth or regulariser is no size.

    DDPM, NCSN, ScoreSDE, Flow Matching and Rectified Flow build the same
    ``base_channels * channel_mult`` U-Net, so they refuse the same fields;
    each family's own knobs (head count, noise schedule) stay with it.
    ``attention_resolutions`` may be empty (no attention), but each entry is
    a feature-map side and so positive.

    Parameters
    ----------
    config : DDPMConfig or NCSNConfig or ScoreSDEConfig or FlowMatchingConfig or RectifiedFlowConfig
        A config with ``base_channels``, ``channel_mult``, ``num_res_blocks``,
        ``attention_resolutions``, ``resnet_groups`` and ``dropout``.

    Raises
    ------
    ValueError
        If ``channel_mult`` is empty, a count or width is not positive, or
        ``dropout`` is outside ``[0, 1)``.
    """
    owner = type(config).__name__
    if not config.channel_mult:
        raise ValueError(f"{owner}: channel_mult must have at least one stage")
    check_positive(
        owner,
        base_channels=config.base_channels,
        channel_mult=config.channel_mult,
        num_res_blocks=config.num_res_blocks,
        attention_resolutions=config.attention_resolutions,
        resnet_groups=config.resnet_groups,
    )
    check_dropout(owner, dropout=config.dropout)


class _SampleConfig(Protocol):
    """A config that knows its frame as ``(height, width)`` (read-only view)."""

    @property
    def sample_hw(self) -> tuple[int, int]: ...


def check_sample_tiles(config: _SampleConfig, by_name: str, by: int) -> None:
    """Refuse a sample whose sides a stride stack cannot tile.

    A stack of stride-2 stages shrinks each side by ``by`` (the product of
    its strides), so a side that is not a multiple of it changes the shape
    the decoder hands back, or crops a border.  U-Nets, the VAE and the
    VQ-VAE all read the same rule, so they refuse it here.

    Parameters
    ----------
    config : GenerativeModelConfig
        A config with ``sample_size``.
    by_name : str
        What ``by`` is made of, named in the message.
    by : int
        The total downsampling factor.

    Raises
    ------
    ValueError
        If ``by`` is not positive or a side is not a multiple of it.
    """
    owner = type(config).__name__
    for axis, side in enumerate(config.sample_hw):
        check_divisible(owner, f"sample_size[{axis}]", side, by_name, by)


def _unet_group_widths(config: _UNetTrunkConfig) -> list[tuple[str, int]]:
    """The widths a GroupNorm input of the shared U-Net is built from, named by config field.

    The network normalises the stem width, each stage width, and the sum of two of
    them (a decoder block reads ``ch + skip``), so a group count divides every
    GroupNorm input exactly when it divides these.  The stem is a stage width only
    when ``channel_mult[0] == 1``, but the first block reads it and the last decoder
    block concatenates it either way.
    """
    stages = [
        (f"stage_channels[{i}]", config.base_channels * mult)
        for i, mult in enumerate(config.channel_mult)
    ]
    return [*stages, ("base_channels", config.base_channels)]


def check_unet_group_widths(config: _UNetTrunkConfig) -> None:
    """Refuse a stem or stage width that does not split into ``resnet_groups`` GroupNorm groups.

    The U-Net hands ``resnet_groups`` to every GroupNorm as given, so a count that
    some width does not honour is refused here instead of being bent at build time.

    Parameters
    ----------
    config : DDPMConfig or NCSNConfig or ScoreSDEConfig or FlowMatchingConfig
        A config with ``base_channels``, ``channel_mult`` and ``resnet_groups``.

    Raises
    ------
    ValueError
        If ``base_channels`` or ``base_channels * mult`` is not a multiple of
        ``resnet_groups``.
    """
    owner = type(config).__name__
    for name, width in _unet_group_widths(config):
        check_divisible(owner, name, width, "resnet_groups", config.resnet_groups)


class _AttendingUNetConfig(_UNetTrunkConfig, Protocol):
    """A U-Net trunk config that also names its attention head count (read-only view)."""

    @property
    def num_heads(self) -> int: ...


def _unet_attention_widths(config: _AttendingUNetConfig) -> list[tuple[str, int]]:
    """The widths an attention block of the shared U-Net reads, named by config field.

    Stage ``i`` works at ``sample_hw[0] // 2**i`` pixels and attends there only when
    that side is in ``attention_resolutions``; its encoder and decoder blocks both
    attend at the stage width.  The middle block attends at the deepest stage width
    whatever ``attention_resolutions`` says.  A stage that does not attend adds nothing:
    its widths reach a GroupNorm and a convolution, never a head split.
    """
    height = config.sample_hw[0]
    last = len(config.channel_mult) - 1
    return [
        (f"stage_channels[{i}]", config.base_channels * mult)
        for i, mult in enumerate(config.channel_mult)
        if i == last or height // 2**i in config.attention_resolutions
    ]


def check_unet_attention_heads(config: _AttendingUNetConfig) -> None:
    """Refuse an attended stage width that does not split into ``num_heads`` heads.

    The attention block reshapes its width into ``num_heads`` equal slices, so a count
    some attended width does not honour is refused here instead of at build time.

    Parameters
    ----------
    config : DDPMConfig or NCSNConfig or ScoreSDEConfig
        A config with ``sample_hw``, ``base_channels``, ``channel_mult``,
        ``attention_resolutions`` and ``num_heads``.

    Raises
    ------
    ValueError
        If ``base_channels * mult`` of a stage that attends, or of the deepest stage
        (the middle block), is not a multiple of ``num_heads``.
    """
    owner = type(config).__name__
    for name, width in _unet_attention_widths(config):
        check_divisible(owner, name, width, "num_heads", config.num_heads)


def check_unet_tiles(config: _UNetTrunkConfig) -> None:
    """Refuse a sample the U-Net's down/up path cannot tile.

    The last stage has no downsample, so the sample sides must be multiples
    of ``2 ** (len(channel_mult) - 1)``.

    Parameters
    ----------
    config : DDPMConfig or NCSNConfig or ScoreSDEConfig
        A config with ``sample_hw`` and ``channel_mult``.

    Raises
    ------
    ValueError
        If a side is not a multiple of that stride.
    """
    check_sample_tiles(config, "2 ** (len(channel_mult) - 1)", 2 ** (len(config.channel_mult) - 1))


def check_unet_stages(config: _UNetTrunkConfig) -> None:
    """Refuse a sample or width the DDPM U-Net's down/up path and norms cannot take.

    The sample must tile (:func:`check_unet_tiles`), and the stem and every
    stage width must split into ``resnet_groups`` GroupNorm groups
    (:func:`check_unet_group_widths`).

    Parameters
    ----------
    config : DDPMConfig or NCSNConfig or ScoreSDEConfig
        A config with ``sample_hw``, ``base_channels``, ``channel_mult`` and
        ``resnet_groups``.

    Raises
    ------
    ValueError
        If a side, the stem or a stage width does not divide as above.
    """
    check_unet_tiles(config)
    check_unet_group_widths(config)


# ── the ODE solver of the continuous-flow families ───────────────────────────


class _ODESolverConfig(Protocol):
    """The fields a continuous-flow config hands its ODE solver (read-only views)."""

    @property
    def solver(self) -> str: ...
    @property
    def rtol(self) -> float: ...
    @property
    def atol(self) -> float: ...
    @property
    def exact_trace_max_dim(self) -> int: ...
    @property
    def trace_method(self) -> TraceMethod | None: ...
    @property
    def trace_noise(self) -> TraceNoise: ...


def check_ode_solver(config: _ODESolverConfig) -> None:
    """Refuse a solver, tolerances, a trace cut-off or a trace mode no solve can use.

    Neural ODE, Flow Matching and Rectified Flow integrate a vector field
    with an adaptive solver and pick the exact or the Hutchinson divergence
    by comparing the data dimension to ``exact_trace_max_dim``; they refuse
    the same values for it.  A ``trace_method`` other than ``"exact"`` is
    read as Hutchinson, so a misspelt one would score likelihood with a
    stochastic estimate it never asked for.

    Parameters
    ----------
    config : NeuralODEConfig or FlowMatchingConfig or RectifiedFlowConfig
        A config with ``solver``, ``rtol``, ``atol``, ``exact_trace_max_dim``,
        ``trace_method`` and ``trace_noise``.

    Raises
    ------
    ValueError
        If ``solver`` names no :mod:`lucid.diffeq` method, ``rtol`` or
        ``atol`` is not positive, ``exact_trace_max_dim`` is below 1, or
        ``trace_method`` / ``trace_noise`` names no mode.
    TypeError
        If ``solver`` is not a string.
    """
    owner = type(config).__name__
    try:
        canonical_method(config.solver)
    except ValueError as exc:
        raise ValueError(f"{owner}: solver: {exc}") from exc
    check_positive(
        owner, rtol=config.rtol, atol=config.atol, exact_trace_max_dim=config.exact_trace_max_dim
    )
    if config.trace_method is not None:
        check_choice(owner, "trace_method", config.trace_method, get_args(TraceMethod))
    check_choice(owner, "trace_noise", config.trace_noise, get_args(TraceNoise))


class _ImaginationAgentConfig(Protocol):
    """The actor-critic fields Dreamer, Dreamer-v2 and Dreamer-v3 share (read-only views)."""

    @property
    def horizon(self) -> int: ...
    @property
    def reward_hidden(self) -> int: ...
    @property
    def reward_layers(self) -> int: ...
    @property
    def actor_hidden(self) -> int: ...
    @property
    def actor_layers(self) -> int: ...
    @property
    def value_hidden(self) -> int: ...
    @property
    def value_layers(self) -> int: ...
    @property
    def pcont_layers(self) -> int: ...
    @property
    def discount(self) -> float: ...
    @property
    def lambda_(self) -> float: ...
    @property
    def actor_min_std(self) -> float: ...
    @property
    def pcont_scale(self) -> float: ...
    @property
    def action_space(self) -> ActionSpace: ...


def check_imagination_agent(config: _ImaginationAgentConfig) -> None:
    """Refuse an imagination agent whose heads or return weights cannot be built.

    Dreamer, Dreamer-v2 and Dreamer-v3 learn an actor and a critic on
    latent rollouts and share the sizes of those heads, the discount of the
    return, its :math:`\\lambda`, the policy's std floor, the weight of the
    continuation head and the action space.  Anything but ``"discrete"``
    builds the continuous head, so a misspelt space would train the wrong policy.

    Parameters
    ----------
    config : DreamerConfig or DreamerV2Config or DreamerV3Config
        A config with the actor-critic fields.

    Raises
    ------
    ValueError
        If a rollout length or head size is not positive, ``discount`` is
        outside ``(0, 1]``, ``lambda_`` is outside ``[0, 1]``, ``actor_min_std``
        is not positive, ``pcont_scale`` is negative (``nan`` and ``inf``
        included), or ``action_space`` is neither ``"continuous"`` nor ``"discrete"``.
    """
    owner = type(config).__name__
    check_choice(owner, "action_space", config.action_space, get_args(ActionSpace))
    check_positive(
        owner,
        horizon=config.horizon,
        reward_hidden=config.reward_hidden,
        reward_layers=config.reward_layers,
        actor_hidden=config.actor_hidden,
        actor_layers=config.actor_layers,
        value_hidden=config.value_hidden,
        value_layers=config.value_layers,
        pcont_layers=config.pcont_layers,
        discount=config.discount,
        actor_min_std=config.actor_min_std,
    )
    check_probability(owner, discount=config.discount, lambda_=config.lambda_)
    check_non_negative(owner, pcont_scale=config.pcont_scale)
