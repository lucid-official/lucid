"""JiT configuration — Li & He, 2025."""

from dataclasses import dataclass
from typing import ClassVar, override

from lucid.diffeq import HEUN2, canonical_method
from lucid.models._meta import model_family_meta
from lucid.models._utils._common import (
    check_divisible,
    check_dropout,
    check_finite,
    check_non_negative,
    check_positive,
    check_probability,
)
from lucid.models.generative._common._config import (
    GenerativeModelConfig,
    SiLUActivation,
    check_sample_space_channels,
    check_transformer_backbone,
    patch_token_count,
)

__all__ = ["JiTConfig"]


def _sampling_solver(method: str) -> str:
    """The :mod:`lucid.diffeq` name of a ``sampling_method``; "heun" is the release's name.

    Raises ``ValueError`` for an unknown or an adaptive method: the sampler
    steps on a grid of its own.
    """
    if str(method).lower() == "heun":
        return HEUN2.name
    return canonical_method(method, fixed_step=True)


@model_family_meta(
    canonical_name="JiT",
    citation=(
        'Li, Tianhong, and Kaiming He. "Back to Basics: Let Denoising '
        'Generative Models Denoise." arXiv:2511.13720, 2025.'
    ),
    theory=r"""
    JiT ("Just image Transformers") is a plain vision Transformer on raw
    pixel patches that predicts the **clean image**: no VAE, no tokenizer,
    no convolutional stem beyond a bottleneck patch projection, and no
    pretraining.

    **The manifold argument.**  Natural images lie near a low-dimensional
    manifold of pixel space, while noise and the flow velocity spread over
    all of it.  A network that must output noise or velocity has to carry
    every ambient dimension through its width; one that outputs :math:`x`
    does not.  With patches of 16, 32 or 64 pixels a token is 768 to 12288
    numbers wide, and only :math:`x`-prediction keeps working there.

    **Setup.**  With clean data :math:`x`, noise
    :math:`\epsilon \sim \mathcal{N}(0, \sigma^2 I)` and a time
    :math:`t \in [0, 1]` running from noise to data,

    .. math::

        z_t = t\,x + (1 - t)\,\epsilon, \qquad v = x - \epsilon .

    The network predicts :math:`x_\theta = \mathrm{net}_\theta(z_t, t, y)`,
    while the loss stays in velocity space,

    .. math::

        v_\theta = \frac{x_\theta - z_t}{\max(1 - t, t_\varepsilon)}, \qquad
        \mathcal{L} = \bigl\lVert v_\theta -
        \tfrac{x - z_t}{\max(1 - t, t_\varepsilon)} \bigr\rVert^2 ,

    with :math:`t_\varepsilon = 0.05` and :math:`t = \mathrm{sigmoid}(s)`,
    :math:`s \sim \mathcal{N}(-0.8, 0.8^2)`.

    **Sampling** integrates :math:`dz/dt = v_\theta` from
    :math:`z_0 \sim \mathcal{N}(0, \sigma^2 I)` with Heun's method, the last
    step Euler.  Classifier-free guidance is applied only inside an interval
    of :math:`t`.

    **Network.**  adaLN-Zero blocks with RMSNorm, QK-norm, two-dimensional
    rotary positions and SwiGLU, on a fixed sine-cosine table.  Thirty-two
    in-context class tokens enter part-way through the stack.  Because the
    patch projection goes through a narrow bottleneck (128 or 256), widening
    the patch costs almost no parameters: 131M at 256 pixels and 141M at 1024.
    """,
)
@dataclass(frozen=True)
class JiTConfig(GenerativeModelConfig):
    r"""Configuration for the JiT family.

    Parameters
    ----------
    sample_size : int, default=256
        Side of the square image, in pixels.
    in_channels, out_channels : int, default=3, 3
        Image channels.  The network predicts the clean image in the
        input's own space, so the two must be equal.
    patch_size : int, default=16
        Side of the square patch each token covers.
    hidden_size : int, default=768
        Transformer width.
    depth : int, default=12
        Number of blocks.
    num_heads : int, default=12
        Attention heads; the head width must be divisible by 4, half of it
        for each axis of the rotary positions.
    mlp_ratio : float, default=4.0
        SwiGLU expansion before its two-thirds reduction.
    bottleneck_dim : int, default=128
        Width of the patch projection before it is expanded to
        ``hidden_size``.
    frequency_embedding_size : int, default=256
        Width of the timestep sinusoid.
    num_classes : int, default=1000
        Label vocabulary.  Index ``num_classes`` is the unconditional token.
    in_context_len : int, default=32
        Number of class tokens prepended to the sequence.  ``0`` omits them.
    in_context_start : int, default=4
        Block before which the class tokens are prepended.
    dropout : float, default=0.0
        Dropout on the attention's output projection and inside the SwiGLU,
        in the blocks ``depth // 4 <= i < depth // 4 * 3`` only.
    class_dropout : float, default=0.1
        Probability of replacing a label with the unconditional token in
        training.
    noise_scale : float, default=1.0
        Standard deviation :math:`\sigma` of the noise; ``2`` at 512 pixels
        and ``4`` at 1024.
    lognorm_mean, lognorm_std : float, default=-0.8, 0.8
        Normal the training time is the logistic of.
    time_eps : float, default=0.05
        Floor of :math:`1 - t` in the velocities.
    sampling_method : str, default="heun"
        Stepper of the sampler: ``"heun"`` or ``"euler"``, the paper's two, or
        any other fixed-step :mod:`lucid.diffeq` method.  The last step is
        Euler's whatever it names, since the field has no value at ``t = 1``.
    num_inference_steps : int, default=50
        Sampling steps.
    guidance_scale : float, default=1.0
        Classifier-free guidance scale; ``1`` disables guidance.
    guidance_interval : tuple of float, default=(0.0, 1.0)
        Times ``(low, high)`` with guidance on: ``t < high`` and, unless
        ``low`` is zero, ``t > low``.
    act_fn : {"silu", "swish"}, default="silu"
        Fixed by the architecture.

    Notes
    -----
    Reference: Li and He, *"Back to Basics: Let Denoising Generative Models
    Denoise"*, arXiv:2511.13720, 2025.  Variants are Tables 5, 7, 8 and 9;
    the training and sampling settings are Algorithms 1 and 2.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTConfig
    >>> config = JiTConfig()
    >>> config.hidden_size, config.depth, config.num_patches
    (768, 12, 256)
    """

    model_type: ClassVar[str] = "jit"

    act_fn: SiLUActivation = "silu"

    sample_size: int | tuple[int, int] = 256
    in_channels: int = 3
    out_channels: int = 3

    patch_size: int = 16
    hidden_size: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    bottleneck_dim: int = 128
    frequency_embedding_size: int = 256

    num_classes: int = 1000
    in_context_len: int = 32
    in_context_start: int = 4
    dropout: float = 0.0
    class_dropout: float = 0.1

    noise_scale: float = 1.0
    lognorm_mean: float = -0.8
    lognorm_std: float = 0.8
    time_eps: float = 0.05

    sampling_method: str = "heun"
    num_inference_steps: int = 50
    guidance_scale: float = 1.0
    guidance_interval: tuple[float, float] = (0.0, 1.0)

    @property
    def num_patches(self) -> int:
        """Image tokens — ``(sample_size / patch_size)^2``."""
        return patch_token_count(self)

    @property
    def swiglu_hidden_size(self) -> int:
        """Hidden width of the SwiGLU — two thirds of ``hidden_size * mlp_ratio``."""
        return int(int(self.hidden_size * self.mlp_ratio) * 2 / 3)

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        check_transformer_backbone(self)
        check_sample_space_channels(self.in_channels, self.out_channels, "the clean image")
        owner = type(self).__name__
        check_divisible(
            owner, "head_dim", self.hidden_size // self.num_heads, "the two rotary axes", 4
        )
        check_positive(
            owner,
            bottleneck_dim=self.bottleneck_dim,
            noise_scale=self.noise_scale,
            time_eps=self.time_eps,
            lognorm_std=self.lognorm_std,
            num_inference_steps=self.num_inference_steps,
        )
        check_finite(owner, lognorm_mean=self.lognorm_mean)
        check_non_negative(
            owner,
            guidance_scale=self.guidance_scale,
            in_context_len=self.in_context_len,
            in_context_start=self.in_context_start,
        )
        check_dropout(owner, dropout=self.dropout)
        check_probability(owner, class_dropout=self.class_dropout)
        if self.in_context_len > 0 and self.in_context_start >= self.depth:
            raise ValueError(
                f"in_context_start must be a block index below depth={self.depth}, "
                f"got {self.in_context_start}"
            )
        try:
            _sampling_solver(self.sampling_method)
        except ValueError as exc:
            raise ValueError(f"{owner}: sampling_method: {exc}") from exc
        low, high = self.guidance_interval
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(
                f"guidance_interval must be an ordered sub-range of [0, 1], "
                f"got {self.guidance_interval}"
            )
