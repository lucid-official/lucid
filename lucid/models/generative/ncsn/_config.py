"""NCSN configuration — Song & Ermon, 2019 ("Generative Modeling by
Estimating Gradients of the Data Distribution") + NCSNv2 (Song 2020).

Score-based generative model: learns ``s_θ(x̃, σ) ≈ ∇_x̃ log p_σ(x̃)`` for a
schedule of noise levels ``σ_1 > σ_2 > … > σ_L``, then samples via annealed
Langevin dynamics across that schedule.

Architecture-wise we reuse :class:`_DDPMUNet` (NCSNv2 / NCSN++ converged on
the same modern U-Net as diffusion).  The differences live in:

    * Noise schedule: geometric ``σ`` levels instead of diffusion ``β``.
    * Loss:           denoising score matching (DSM) — see
                      :meth:`NCSNForImageGeneration.forward`.
    * Sampling:       annealed Langevin dynamics — see
                      :meth:`NCSNForImageGeneration.generate`.
"""

from dataclasses import dataclass, field
from typing import ClassVar, Final, Literal, get_args, override

from lucid.models._meta import model_family_meta
from lucid.models._utils._common import check_choice, check_positive, check_stage_lengths
from lucid.models.generative._common._config import (
    GenerativeModelConfig,
    check_sample_space_channels,
    check_unet_attention_heads,
    check_unet_group_widths,
    check_unet_tiles,
    check_unet_trunk,
)

# One dilation per RefineNet cascade: the first two subsample (dilation 1), the last two dilate in
# place of subsampling.  ``_RefineNetScoreNet`` builds exactly one cascade per entry, so this is
# also how many widths ``channel_mult`` must name when ``backbone == "refinenet"``.
_REFINENET_DILATIONS: Final[tuple[int, ...]] = (1, 1, 2, 4)

# RefineNet applies ELU throughout (the backbone v1/v2 specify) and reads no ``act_fn``, so it is
# the only activation a ``backbone="refinenet"`` config can honestly name.
_REFINENET_ACTIVATIONS: Final[tuple[str, ...]] = ("elu",)


# Which network scores a noisy sample.  ``"ddpm_unet"`` reuses the diffusion U-Net
# (GroupNorm / SiLU / attention / sinusoidal t), which is what NCSN++ moved to and what
# every factory here has always built.  ``"refinenet"`` is the backbone v1/v2 actually
# specify — a 4-cascade RefineNet with conditional InstanceNorm++, ELU, and dilation in
# place of subsampling.  The model builds ``"refinenet"`` and falls back to the U-Net for
# anything else, so the config is what refuses a value that is neither.
NCSNBackbone = Literal["ddpm_unet", "refinenet"]


@model_family_meta(
    canonical_name="NCSN",
    citation=(
        'Song, Yang, and Stefano Ermon. "Generative Modeling by '
        'Estimating Gradients of the Data Distribution." NeurIPS, 2019.'
    ),
    theory=r"""
    NCSN — *Noise-Conditional Score Network* — is the score-based
    counterpart of DDPM.  Rather than predicting noise inside a discrete
    Markov chain, it directly learns the **(Stein) score function**
    :math:`s_\theta(x, \sigma) \approx \nabla_x \log p_\sigma(x)`, where
    :math:`p_\sigma` is the data distribution convolved with Gaussian
    noise of standard deviation :math:`\sigma`.

    Training uses **denoising score matching** (Vincent 2011): for a
    noised sample
    :math:`\tilde{x} = x + \sigma \epsilon,\; \epsilon \sim
    \mathcal{N}(0, \mathbf{I})`, the conditional score is available in
    closed form,
    :math:`\nabla_{\tilde{x}} \log p_\sigma(\tilde{x} \mid x) =
    -(\tilde{x} - x)/\sigma^2`, giving the loss

    .. math::

        \mathcal{L}_{\text{DSM}}(\theta)
            = \mathbb{E}_{\sigma, x, \tilde{x}}\!\left[
                \frac{1}{2}\, \lambda(\sigma)
                \left\lVert
                    s_\theta(\tilde{x}, \sigma)
                    + \frac{\tilde{x} - x}{\sigma^2}
                \right\rVert^2
              \right],

    with the standard weighting :math:`\lambda(\sigma) = \sigma^2` so
    every noise level contributes comparable magnitude.  The
    architecture reuses the same U-Net as DDPM but conditions on
    :math:`\sigma` (continuous) rather than a discrete timestep
    :math:`t`.

    The key innovation is **noise annealing**: a geometric schedule
    :math:`\sigma_1 > \sigma_2 > \cdots > \sigma_L` (defaults
    :math:`\sigma_1 = 50`, :math:`\sigma_L = 0.01`, :math:`L = 10`)
    where the largest :math:`\sigma_1` smooths the data distribution
    enough that low-density regions become traversable, then sampling
    refines toward :math:`\sigma_L \approx 0` where the score
    approximates that of clean data.  Sampling uses **annealed Langevin
    dynamics** — for each level :math:`i` in order, run :math:`T_i`
    steps of

    .. math::

        x \leftarrow x + \frac{\alpha_i}{2}\, s_\theta(x, \sigma_i)
            + \sqrt{\alpha_i}\; z,
        \qquad z \sim \mathcal{N}(0, \mathbf{I}),

    with the per-level step size
    :math:`\alpha_i = \epsilon \cdot \sigma_i^2 / \sigma_L^2` (Song
    2019, §4.3) — large early on, decaying as noise shrinks.  The
    score-based view unifies with diffusion through the **continuous
    SDE framework** (Song et al., 2021), where DDPM and NCSN become
    different discretisations of the same reverse-time process.
    """,
)
@dataclass(frozen=True)
class NCSNConfig(GenerativeModelConfig):
    """Configuration for every NCSN variant.

    Args:
        base_channels: First U-Net stage width (paper: 128).
        channel_mult: Per-stage channel multiplier.  Same semantics as
            :class:`DDPMConfig`; ``backbone="refinenet"`` builds four
            cascades, so it must name exactly four.
        num_res_blocks: ResBlocks per stage.
        attention_resolutions: Spatial sizes at which to insert
            self-attention.
        num_heads: Attention head count of the ``"ddpm_unet"`` backbone; as in
            :class:`DDPMConfig` it must divide every width that attends.
            ``"refinenet"`` has no attention and does not read it.
        dropout: Dropout inside ResBlocks.
        act_fn: Activation of the ``"ddpm_unet"`` backbone: its residual blocks, timestep
            MLP and output head (inherited; default ``"silu"``).  ``"refinenet"`` applies
            ELU throughout, so that backbone accepts ``"elu"`` only (the config refuses a
            value the network would silently not use).
        resnet_groups: GroupNorm group count of the U-Net backbone, used as
            given; it must divide ``base_channels`` and every stage width, as
            in :class:`DDPMConfig`.
        num_noise_levels: Number of σ levels ``L`` (paper L=10, NCSNv2 large
            L ≈ 200–500).
        sigma_max: Largest noise σ_1.  50.0 belongs to NCSNv2 (Technique 1)
            and goes with L = 232; NCSN v1 uses σ_1 = 1.0 with L = 10.
            Mixing the two breaks Technique 2's ratio criterion.
        sigma_min: Smallest noise σ_L (paper CIFAR-10: 0.01).
        langevin_steps: Sampler steps per σ level (paper T=100).
        langevin_eps: Sampler step-size base (paper ε=2e-5).  Per-σ step
            size is ``ε · σ_i² / σ_L²`` (Song 2019 §4.3).
        scale_by_sigma: Divide the network output by σ (NCSNv2 Technique 3).
            Default True; set False for the NCSN v1 parameterisation.

    Examples
    --------
    >>> from lucid.models.generative.ncsn._config import NCSNConfig
    >>> cfg = NCSNConfig()
    >>> cfg.model_type
    'ncsn'
    >>> cfg.in_channels
    3
    """

    model_type: ClassVar[str] = "ncsn"

    # U-Net architectural knobs (mirrored from DDPMConfig — same arch).
    base_channels: int = 128
    channel_mult: tuple[int, ...] = field(default_factory=lambda: (1, 2, 2, 2))
    num_res_blocks: int = 2
    attention_resolutions: tuple[int, ...] = field(default_factory=lambda: (16,))
    num_heads: int = 1
    dropout: float = 0.0
    resnet_groups: int = 32
    # Default unchanged so no existing run shifts under a caller.
    backbone: NCSNBackbone = "ddpm_unet"

    # Score-based: sigma schedule + Langevin sampler.
    # v1 defaults: sigma_1 = 1.0 with L = 10.  The registered factories
    # override both together with the v2 pairs (50/232, 90/500) — pairing
    # sigma_max=50 with L=10 is neither paper's setting.
    num_noise_levels: int = 10
    sigma_max: float = 1.0
    sigma_min: float = 0.01
    langevin_steps: int = 100
    langevin_eps: float = 2e-5
    # NCSNv2 Technique 3 — parameterise the network as s_theta(x, sigma) =
    # s_theta(x) / sigma.  On by default because every factory here uses the
    # v2 noise range (50 -> 0.01), where the unscaled parameterisation is the
    # documented failure case.  Set False for the v1 formulation, in which the
    # score magnitude is learned per level via conditional normalisation.
    scale_by_sigma: bool = True
    # NCSNv2 Technique 5: a final noiseless correction after the last Langevin
    # step.  Both released configs set denoise: true.
    denoise: bool = True

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        owner = type(self).__name__
        check_choice(owner, "backbone", self.backbone, get_args(NCSNBackbone))
        check_sample_space_channels(self.in_channels, self.out_channels, "the score")
        check_unet_trunk(self)
        check_positive(
            owner,
            num_heads=self.num_heads,
            num_noise_levels=self.num_noise_levels,
            langevin_steps=self.langevin_steps,
        )
        check_positive(
            owner,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            langevin_eps=self.langevin_eps,
        )
        if not self.sigma_min < self.sigma_max:
            raise ValueError(
                f"require 0 < sigma_min < sigma_max, got min={self.sigma_min}, max={self.sigma_max}"
            )
        check_unet_tiles(self)
        # Only the DDPM U-Net normalises with GroupNorm and attends; the RefineNet cascades use
        # InstanceNorm++, which reads no group count, and have no attention, so ``resnet_groups``
        # and ``num_heads`` are not theirs to divide.  They fix the cascade count instead.
        if self.backbone == "ddpm_unet":
            check_unet_group_widths(self)
            check_unet_attention_heads(self)
        elif self.backbone == "refinenet":
            check_choice(
                f"{owner}(backbone='refinenet')", "act_fn", self.act_fn, _REFINENET_ACTIVATIONS
            )
            check_stage_lengths(
                f"{owner}(backbone='refinenet')",
                count=len(_REFINENET_DILATIONS),
                channel_mult=self.channel_mult,
            )
