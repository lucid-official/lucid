r"""JiT — a plain pixel-space Transformer that predicts the clean image.

A port of the official release (``LTH14/JiT``): :class:`JiTModel` is its
``model_jit.JiT`` and :class:`JiTForImageGeneration` its ``denoiser.Denoiser``
— the velocity-space loss on the clean-image prediction and the Heun sampler
with interval guidance.  The release's exponential moving averages belong to
its training loop and are not part of the model.

Two places differ from the release on purpose.  The sine-cosine table is a
buffer rather than a frozen parameter, and the sampler evaluates the
conditional and unconditional passes as one batch.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Self, override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._dtype import _float32_or_wider
from lucid._tensor.tensor import Tensor
from lucid.models._base import PretrainedModel
from lucid.models._output import DiffusionModelOutput, GenerationOutput, ModelOutput
from lucid.models._tasks import ImageGenerationModel
from lucid.models._utils._common import check_choice, declared_choices, host_floats
from lucid.models._utils._generative import resolve_generation_device, start_noise
from lucid.models._utils._patch_grid import check_patch_grid
from lucid.models.generative._common._config import patch_grid_side
from lucid.models.generative._common._transformers import (
    RotaryAttention,
    adaln_residual,
    drop_class_labels,
    modulate,
    sincos_position_embedding,
    timestep_embedding,
    unpatchify,
)
from lucid.models.generative.jit._config import JiTConfig

__all__ = ["JiTModel", "JiTForImageGeneration", "JiTOutput"]

_NORM_EPS = 1e-6
_ROPE_THETA = 10000.0


def _rotary_tables(side: int, head_dim: int, context: int) -> tuple[Tensor, Tensor]:
    """The release's 2-D rotary ``cos`` / ``sin``, context rows first, float32 on the CPU.

    Each axis takes ``head_dim // 2`` features, each frequency twice (the
    interleaved pairs), the row half before the column half.  The ``context``
    class tokens are not rotated: cosine one, sine zero.
    """
    axis = head_dim // 2
    step = lucid.arange(0, axis, 2, dtype=lucid.float32, device="cpu")
    freqs = 1.0 / (_ROPE_THETA ** (step / float(axis)))
    pos = lucid.arange(side, dtype=lucid.float32, device="cpu")
    angles = pos.reshape(-1, 1) * freqs.reshape(1, -1)
    angles = lucid.stack([angles, angles], dim=-1).reshape(side, axis)
    rows = angles.reshape(side, 1, axis).expand(side, side, axis)
    cols = angles.reshape(1, side, axis).expand(side, side, axis)
    grid = lucid.cat([rows, cols], dim=-1).reshape(side * side, head_dim)
    blank = lucid.zeros((context, head_dim), dtype=lucid.float32, device="cpu")
    cos = lucid.cat([blank + 1.0, lucid.cos(grid)], dim=0)
    sin = lucid.cat([blank, lucid.sin(grid)], dim=0)
    return cos, sin


def _xavier_as_matrix_(weight: Tensor) -> None:
    """Xavier-uniform over ``(out, rest)`` — a convolution kernel flattened."""
    flat = lucid.empty(
        (int(weight.shape[0]), int(weight.numel() // weight.shape[0])),
        device=weight.device.type,
    )
    nn.init.xavier_uniform_(flat)
    weight.copy_(flat.reshape(weight.shape))


def _rms_norm(dim: int) -> nn.RMSNorm:
    """The release's RMSNorm over ``dim`` features."""
    return nn.RMSNorm(dim, eps=_NORM_EPS)


class _BottleneckPatchEmbed(nn.Module):
    """Patches into a narrow space and up to the width: two convolutions."""

    def __init__(self, config: JiTConfig) -> None:
        """Initialise the embedding from the family config."""
        super().__init__()
        p = config.patch_size
        self.proj1 = nn.Conv2d(
            config.in_channels, config.bottleneck_dim, kernel_size=p, stride=p, bias=False
        )
        self.proj2 = nn.Conv2d(config.bottleneck_dim, config.hidden_size, kernel_size=1)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """``(B, C, H, W)`` to ``(B, N, hidden_size)``, row-major tokens."""
        out = self.proj2(self.proj1(x))
        return out.reshape(out.shape[0], out.shape[1], -1).permute(0, 2, 1)


class _SwiGLU(nn.Module):
    """``w3(silu(x1) * x2)``, the halves of one fused projection."""

    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        """Initialise the FFN. See the class docstring."""
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)
        self.dropout = dropout

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Apply the gated FFN, with dropout before the output projection."""
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        if self.dropout > 0.0:
            hidden = F.dropout(hidden, self.dropout, training=self.training)
        return self.w3(hidden)


class _JiTBlock(nn.Module):
    """adaLN-Zero block — RMSNorm, rotary QK-norm attention, SwiGLU."""

    def __init__(self, config: JiTConfig, dropout: float) -> None:
        """Initialise the block from the family config."""
        super().__init__()
        h = config.hidden_size
        self.norm1 = _rms_norm(h)
        self.attn = RotaryAttention(
            h,
            config.num_heads,
            _rms_norm,
            attn_fp32=True,
            interleaved=True,
            proj_dropout=dropout,
        )
        self.norm2 = _rms_norm(h)
        self.mlp = _SwiGLU(h, config.swiglu_hidden_size, dropout)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(h, 6 * h))

    @override
    def forward(self, x: Tensor, cond: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Advance ``(B, N, H)`` tokens under ``(B, H)`` conditioning."""
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada_ln(cond).chunk(6, dim=-1)
        x = adaln_residual(x, self.norm1, self.attn, shift_a, scale_a, gate_a, cos, sin)
        return adaln_residual(x, self.norm2, self.mlp, shift_m, scale_m, gate_m)


class _FinalLayer(nn.Module):
    """Modulated RMSNorm and the projection back to patch space."""

    def __init__(self, config: JiTConfig) -> None:
        """Initialise the head from the family config."""
        super().__init__()
        h = config.hidden_size
        self.norm = _rms_norm(h)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(h, 2 * h))
        self.proj = nn.Linear(h, config.patch_size * config.patch_size * config.out_channels)

    @override
    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Project ``(B, N, H)`` tokens to ``(B, N, p*p*C)``."""
        shift, scale = self.ada_ln(cond).chunk(2, dim=-1)
        return self.proj(modulate(self.norm(x), shift, scale))


class JiTModel(PretrainedModel):
    r"""The network :math:`x_\theta(z_t, t, y)`: a noisy image in, a clean one out.

    Parameters
    ----------
    config : JiTConfig
        The variant to build.

    Attributes
    ----------
    patch_embed : lucid.nn.Module
        Bottleneck patch projection.
    pos_embed : Tensor
        Fixed 2-D sine-cosine table, a buffer.
    time_mlp : lucid.nn.Sequential
        MLP over the timestep sinusoid.
    label_embed : lucid.nn.Embedding
        ``num_classes + 1`` rows, the last the unconditional token.
    in_context_embed : lucid.nn.Parameter
        ``(1, in_context_len, hidden_size)`` positions of the class tokens.
    blocks : lucid.nn.ModuleList
        The transformer blocks.
    final : lucid.nn.Module
        Modulated norm and projection back to patches.

    Notes
    -----
    Reference: Li and He, *"Back to Basics: Let Denoising Generative Models
    Denoise"*, arXiv:2511.13720, 2025, Tables 1 and 9.

    The conditioning :math:`c` is the sum of the time and class embeddings.
    The class tokens copy the *class* embedding, not :math:`c`, are prepended
    before block ``in_context_start``, have no rotary position, and are
    dropped after the last block.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative.jit import JiTConfig, JiTModel
    >>> config = JiTConfig(sample_size=8, patch_size=4, hidden_size=16,
    ...                    depth=2, num_heads=2, bottleneck_dim=4,
    ...                    num_classes=10, in_context_len=2, in_context_start=1)
    >>> model = JiTModel(config).eval()
    >>> model(lucid.randn(2, 3, 8, 8), lucid.tensor([0.1, 0.9])).sample.shape
    (2, 3, 8, 8)
    """

    config_class: ClassVar[type[JiTConfig]] = JiTConfig
    base_model_prefix = "jit"

    pos_embed: Tensor
    rope_cos: Tensor
    rope_sin: Tensor

    def __init__(self, config: JiTConfig) -> None:
        """Initialise the network. See the class docstring for parameters."""
        super().__init__(config)
        self.config: JiTConfig = config
        h = config.hidden_size
        side = patch_grid_side(config.sample_size)
        self.grid = side // config.patch_size

        self.patch_embed = _BottleneckPatchEmbed(config)
        self.register_buffer("pos_embed", sincos_position_embedding(h, self.grid))
        self.time_mlp = nn.Sequential(
            nn.Linear(config.frequency_embedding_size, h), nn.SiLU(), nn.Linear(h, h)
        )
        self.label_embed = nn.Embedding(config.num_classes + 1, h)
        if config.in_context_len > 0:
            self.in_context_embed = nn.Parameter(lucid.zeros(1, config.in_context_len, h))

        cos, sin = _rotary_tables(self.grid, h // config.num_heads, config.in_context_len)
        device = lucid.get_default_device()
        self.register_buffer("rope_cos", cos.to(device), persistent=False)
        self.register_buffer("rope_sin", sin.to(device), persistent=False)

        inner = range(config.depth // 4, config.depth // 4 * 3)
        self.blocks = nn.ModuleList(
            [_JiTBlock(config, config.dropout if i in inner else 0.0) for i in range(config.depth)]
        )
        self.final = _FinalLayer(config)
        self._init_weights()

    @override
    def _apply(self, fn: Callable[[Tensor], Tensor]) -> Self:
        """Move the rotary tables with the module but keep them float32.

        The release holds them as float32 whatever precision the weights
        have; a half-precision copy would move the angles.
        """
        cos, sin = self.rope_cos, self.rope_sin
        super()._apply(fn)
        self.rope_cos = cos.to(self.rope_cos.device.type)
        self.rope_sin = sin.to(self.rope_sin.device.type)
        return self

    def _init_weights(self) -> None:
        """The release's initialisers, so an untrained network returns zero.

        Linear layers are Xavier-uniform with zero bias, and so are the two
        patch convolutions taken as matrices over their flattened kernel; the
        label table, the timestep MLP and the class-token positions are
        normal with deviation 0.02; every adaLN output and the last
        projection are zero.
        """
        with lucid.no_grad():
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    _xavier_as_matrix_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            nn.init.normal_(self.label_embed.weight, std=0.02)
            for layer in (self.time_mlp[0], self.time_mlp[2]):
                assert isinstance(layer, nn.Linear)
                nn.init.normal_(layer.weight, std=0.02)
            if self.config.in_context_len > 0:
                nn.init.normal_(self.in_context_embed, std=0.02)
            zeroed = [block.ada_ln[1] for block in self.blocks]
            zeroed += [self.final.ada_ln[1], self.final.proj]
            for linear in zeroed:
                assert isinstance(linear, nn.Linear) and linear.bias is not None
                nn.init.zeros_(linear.weight)
                nn.init.zeros_(linear.bias)

    def null_labels(self, batch: int, device: str) -> Tensor:
        """The unconditional token for a batch.

        Parameters
        ----------
        batch : int
            Number of labels.
        device : str
            Device the labels are made on.

        Returns
        -------
        Tensor
            ``(batch,)`` ``int64``, every entry ``num_classes``.
        """
        return lucid.full(
            (batch,), float(self.config.num_classes), dtype=lucid.int64, device=device
        )

    @override
    def forward(
        self, sample: Tensor, timestep: Tensor, class_labels: Tensor | None = None
    ) -> DiffusionModelOutput:
        r"""Predict the clean image of a noisy one.

        Parameters
        ----------
        sample : Tensor
            ``(B, in_channels, H, W)`` — :math:`z_t`, with ``H = W = sample_size``.
        timestep : Tensor
            ``(B,)`` times in ``[0, 1]``, ``0`` noise and ``1`` data.
        class_labels : Tensor or None, optional
            ``(B,)`` class indices.  ``None`` uses the unconditional token.

        Returns
        -------
        DiffusionModelOutput
            ``sample`` of shape ``(B, out_channels, H, W)`` — the predicted
            clean image.  ``loss`` stays ``None``.

        Raises
        ------
        ValueError
            If the image size is not the one the model was built for, or a
            time or label does not come one per sample.
        """
        config = self.config
        if sample.ndim != 4 or int(sample.shape[1]) != config.in_channels:
            raise ValueError(
                f"sample must be (B, {config.in_channels}, H, W), got {tuple(sample.shape)}"
            )
        batch = int(sample.shape[0])
        check_patch_grid(
            "JiT",
            int(sample.shape[2]),
            int(sample.shape[3]),
            image_size=self.grid * config.patch_size,
            patch_size=config.patch_size,
            size_field="sample_size",
        )
        device = sample.device.type
        if class_labels is None:
            class_labels = self.null_labels(batch, device)
        for name, value in (("timestep", timestep), ("class_labels", class_labels)):
            if tuple(int(s) for s in value.shape) != (batch,):
                raise ValueError(f"{name} must be ({batch},), got {tuple(value.shape)}")

        weight = self.patch_embed.proj1.weight
        embedding = timestep_embedding(
            timestep, config.frequency_embedding_size, dtype=weight.dtype
        )
        label = self.label_embed(class_labels)
        cond = self.time_mlp(embedding) + label

        tokens = self.patch_embed(sample) + self.pos_embed
        context = config.in_context_len
        rope = (self.rope_cos, self.rope_sin)
        image_rope = (rope[0][context:], rope[1][context:])
        for index, block in enumerate(self.blocks):
            if context > 0 and index == config.in_context_start:
                extra = label.unsqueeze(1) + self.in_context_embed
                tokens = lucid.cat([extra, tokens], dim=1)
            joined = context > 0 and index >= config.in_context_start
            tokens = block(tokens, cond, *(rope if joined else image_rope))
        tokens = tokens[:, context:]

        image = unpatchify(
            self.final(tokens, cond), self.grid, config.patch_size, config.out_channels
        )
        return DiffusionModelOutput(sample=image)


@dataclass(slots=True)
class JiTOutput(ModelOutput):
    r"""What a JiT training step reports.

    Attributes
    ----------
    loss : Tensor
        Mean squared error between the two velocities.
    prediction : Tensor
        ``(B, C, H, W)`` — the velocity implied by the predicted clean image.
    target : Tensor
        ``(B, C, H, W)`` — the velocity of the data and the noise drawn.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative.jit import JiTOutput
    >>> out = JiTOutput(loss=lucid.zeros(()), prediction=lucid.zeros(1, 3, 8, 8),
    ...                 target=lucid.zeros(1, 3, 8, 8))
    >>> out.target.shape
    (1, 3, 8, 8)
    """

    loss: Tensor
    prediction: Tensor
    target: Tensor


class JiTForImageGeneration(ImageGenerationModel):
    r"""JiT's objective and its ODE sampler.

    Parameters
    ----------
    config : JiTConfig
        The variant to build.

    Attributes
    ----------
    jit : JiTModel
        The clean-image predictor.

    Notes
    -----
    Reference: Li and He, *"Back to Basics: Let Denoising Generative Models
    Denoise"*, arXiv:2511.13720, 2025.  Training is Algorithm 1 and Eq. 6,
    sampling Algorithm 2.

    Images are expected in ``[-1, 1]``.  The release samples from an
    exponential moving average of the weights, which a training loop keeps
    (for instance with :class:`lucid.optim.swa_utils.AveragedModel`).

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative.jit import JiTConfig, JiTForImageGeneration
    >>> config = JiTConfig(sample_size=8, patch_size=4, hidden_size=16,
    ...                    depth=2, num_heads=2, bottleneck_dim=4,
    ...                    num_classes=10, in_context_len=2, in_context_start=1)
    >>> model = JiTForImageGeneration(config).eval()
    >>> model.generate(2, steps=2).samples.shape
    (2, 3, 8, 8)
    """

    config_class: ClassVar[type[JiTConfig]] = JiTConfig
    base_model_prefix = "jit"

    def __init__(self, config: JiTConfig) -> None:
        """Initialise the model. See the class docstring for parameters."""
        super().__init__(config)
        self.config: JiTConfig = config
        self.jit = JiTModel(config)

    def _sample_times(self, batch: int, device: str) -> Tensor:
        """``(batch,)`` float32 times, the logistic of a normal."""
        config = self.config
        draw = lucid.randn((batch,), dtype=lucid.float32, device=device)
        return F.sigmoid(draw * config.lognorm_std + config.lognorm_mean)

    def _velocity_loss(
        self, images: Tensor, labels: Tensor, time: Tensor, noise: Tensor
    ) -> JiTOutput:
        """Eq. 6 for given times ``(B,)`` and noise (already scaled)."""
        t = time.to(images.dtype).reshape(-1, 1, 1, 1)
        # Both velocities divide by the same clamped denominator.
        denominator = lucid.clamp(1.0 - t, min=self.config.time_eps)
        z = t * images + (1.0 - t) * noise
        target = (images - z) / denominator
        clean = self.jit(z, time, labels).sample
        prediction = (clean - z) / denominator
        work = _float32_or_wider(prediction.dtype)
        error = target.to(work) - prediction.to(work)
        loss = (error * error).mean().to(images.dtype)
        return JiTOutput(loss=loss, prediction=prediction, target=target)

    @override
    def forward(self, images: Tensor, labels: Tensor | None = None) -> JiTOutput:
        r"""One training step.

        Parameters
        ----------
        images : Tensor
            ``(B, C, H, W)`` clean images in ``[-1, 1]``.
        labels : Tensor or None, optional
            ``(B,)`` class indices.  In training mode each is replaced by the
            unconditional token with probability
            :attr:`JiTConfig.class_dropout`.  ``None`` trains the
            unconditional field.

        Returns
        -------
        JiTOutput
            The loss, the predicted velocity and its target.
        """
        batch = int(images.shape[0])
        device = images.device.type
        if labels is None:
            labels = self.jit.null_labels(batch, device)
        else:
            labels, _ = drop_class_labels(
                labels,
                images,
                probability=self.config.class_dropout,
                null_class=self.config.num_classes,
                training=self.training,
            )
        time = self._sample_times(batch, device)
        noise = lucid.randn(images.shape, dtype=images.dtype, device=device)
        return self._velocity_loss(images, labels, time, noise * self.config.noise_scale)

    def _velocity(self, z: Tensor, time: float, labels: Tensor | None, scale: float) -> Tensor:
        """The velocity at ``time``, guided by ``scale`` against the null class.

        One forward pass when the guided mix is one of its two terms, one of
        twice the batch otherwise.
        """
        batch = int(z.shape[0])
        device = z.device.type
        # ``1 - t`` is the same for the whole batch, so it stays a number.
        denominator = max(1.0 - time, self.config.time_eps)
        guided = labels is not None and scale != 1.0
        rows = 2 * batch if guided else batch
        t = lucid.full((rows,), time, dtype=lucid.float32, device=device)
        if not guided:
            return (self.jit(z, t, labels).sample - z) / denominator
        assert labels is not None
        null = self.jit.null_labels(batch, device)
        both = self.jit(lucid.cat([z, z], dim=0), t, lucid.cat([labels, null], dim=0)).sample
        conditional = (both[:batch] - z) / denominator
        unconditional = (both[batch:] - z) / denominator
        return unconditional + scale * (conditional - unconditional)

    def generate(
        self,
        n_samples: int = 1,
        *,
        labels: Tensor | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        method: str | None = None,
        noise: Tensor | None = None,
        device: str | None = None,
    ) -> GenerationOutput:
        r"""Sample by integrating the velocity field from noise (Algorithm 2).

        Parameters
        ----------
        n_samples : int, default=1
            How many to draw.
        labels : Tensor or None, optional
            ``(n_samples,)`` class indices.  ``None`` samples unconditionally.
        steps : int or None, optional
            Steps on the uniform grid from 0 to 1.  ``None`` takes
            :attr:`JiTConfig.num_inference_steps`.
        guidance_scale : float or None, optional
            Guidance scale inside :attr:`JiTConfig.guidance_interval`; ``None``
            takes the config's, ``1`` is no guidance.  Unused without labels.
        method : {"heun", "euler"} or None, optional
            Stepper; ``None`` takes :attr:`JiTConfig.sampling_method`.  Heun's last
            step is an Euler step.
        noise : Tensor or None, optional
            ``(n_samples, C, H, W)`` starting point :math:`z_0`, used as given.
            Drawn and multiplied by :attr:`JiTConfig.noise_scale` when absent.
        device : str or None, optional
            Where to draw.  Defaults to the model's own device.

        Returns
        -------
        GenerationOutput
            ``samples`` of shape ``(n_samples, C, H, W)``, about ``[-1, 1]``.

        Raises
        ------
        ValueError
            If ``steps`` or ``guidance_scale`` is out of range, ``method`` is
            unknown, or ``labels`` or ``noise`` is of another batch size.

        Examples
        --------
        >>> import lucid
        >>> from lucid.models import create_model
        >>> model = create_model("jit_base_16_gen", sample_size=32, hidden_size=16,
        ...                      depth=2, num_heads=2, in_context_start=1).eval()
        >>> model.generate(labels=lucid.tensor([3]), steps=2).samples.shape
        (1, 3, 32, 32)
        """
        config = self.config
        steps = config.num_inference_steps if steps is None else steps
        if steps < 1:
            raise ValueError(f"steps must be positive, got {steps}")
        scale = config.guidance_scale if guidance_scale is None else guidance_scale
        if not 0.0 <= scale < float("inf"):
            raise ValueError(f"guidance_scale must be finite and non-negative, got {scale}")
        method = config.sampling_method if method is None else method
        check_choice(
            "JiT.generate", "method", method, declared_choices(JiTConfig, "sampling_method")
        )
        side = patch_grid_side(config.sample_size)
        shape = (n_samples, config.in_channels, side, side)
        if labels is not None and tuple(int(s) for s in labels.shape) != (n_samples,):
            raise ValueError(f"labels must be ({n_samples},), got {tuple(labels.shape)}")
        if noise is None:
            device = resolve_generation_device(self, device)
            noise = start_noise(self, shape, device) * config.noise_scale
        elif tuple(int(s) for s in noise.shape) != shape:
            raise ValueError(f"noise must be {shape}, got {tuple(noise.shape)}")

        # The grid and the interval ends are compared in float32, as the
        # release's tensors are; all on the host, so no device is read.
        grid = host_floats(lucid.linspace(0.0, 1.0, steps + 1, dtype=lucid.float32, device="cpu"))
        low, high = host_floats(
            lucid.tensor(list(config.guidance_interval), dtype=lucid.float32, device="cpu")
        )

        def velocity(z_: Tensor, time: float) -> Tensor:
            inside = time < high and (low == 0.0 or time > low)
            return self._velocity(z_, time, labels, scale if inside else 1.0)

        z = noise
        with lucid.no_grad():
            for index in range(steps):
                t, t_next = grid[index], grid[index + 1]
                v = velocity(z, t)
                if method == "heun" and index < steps - 1:
                    v = 0.5 * (v + velocity(z + (t_next - t) * v, t_next))
                z = z + (t_next - t) * v
        return GenerationOutput(samples=z)
