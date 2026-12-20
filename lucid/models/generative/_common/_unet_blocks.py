"""Residual block of the DDPM-style U-Net — shared by DDPM (and its relatives) and Flow Matching.

Ho et al.'s block conditions on a timestep with a per-channel projection of the time embedding
added between its two convolutions.  DDPM, NCSN and Score SDE build their U-Net from it, and
Flow Matching builds the velocity field from the same block with a continuous time in place of
the integer step.  Two families, one block, so it lives here rather than being copied into each
(the placement rule: a second real consumer moves a module up).

The block takes plain integers and an activation name rather than a config, so the families
that share it keep their own config classes.  The activation goes through
:func:`~lucid.models._utils._generative.generative_activation`, the one owner every generative
network reads its ``act_fn`` from.
"""

from typing import final, override

import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.models._utils._generative import generative_activation

__all__ = ["TimestepResBlock"]


@final
class TimestepResBlock(nn.Module):
    r"""Residual block with timestep conditioning.

    Two GroupNorm + activation + Conv 3×3 sub-layers, with a per-channel additive (or FiLM)
    timestep embedding injected between them.  Identity (or 1×1 Conv) skip:

    .. math::

        h = \mathrm{Conv}_2\!\big(\mathrm{act}(\mathrm{Norm}_2(
            \mathrm{act}(t)\,W_t + \mathrm{Conv}_1(\mathrm{act}(\mathrm{Norm}_1(x)))
        ))\big) + \mathrm{Skip}(x).

    Parameters
    ----------
    in_channels, out_channels : int
        Widths of the input and the output feature map.
    time_emb_dim : int
        Width of the time embedding the block is conditioned on.
    act_fn : str
        The activation at every site of the block (``"silu"`` / ``"swish"`` / ``"relu"`` /
        ``"gelu"`` / ``"elu"``; see ``generative_activation``).  Keyword-only and required: a
        block that defaulted would build SiLU whatever the owning config asked for.
    dropout : float, default=0.0
        Dropout probability before the second convolution.
    groups : int, default=32
        GroupNorm group count, which must divide ``in_channels`` and ``out_channels``.  It
        reaches GroupNorm as given: the config refuses a stem or stage width it does not divide,
        and a block built by hand with a width it does not divide fails in GroupNorm itself.
    scale_shift : bool, default=False
        Improved-DDPM's FiLM conditioning, ``norm(h) * (1 + scale) + shift``, in place of the
        additive embedding.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models.generative._common._unet_blocks import TimestepResBlock
    >>> block = TimestepResBlock(8, 16, 32, act_fn="silu", groups=4)
    >>> block(lucid.randn(1, 8, 4, 4), lucid.randn(1, 32)).shape
    (1, 16, 4, 4)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        *,
        act_fn: str,
        dropout: float = 0.0,
        groups: int = 32,
        scale_shift: bool = False,
    ) -> None:
        super().__init__()
        self._act_name = act_fn
        # eps=1e-6 is the canonical DDPM GroupNorm epsilon (Ho 2020 TF code +
        # diffusers ``norm_eps``); required for checkpoint parity.
        self.norm1 = nn.GroupNorm(groups, in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self._scale_shift = scale_shift
        # FiLM needs two vectors per channel; additive needs one.
        self.time_proj = nn.Linear(time_emb_dim, out_channels * 2 if scale_shift else out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=1e-6)
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # The reference zero-initialises this projection so the block is
        # exactly the identity at step 0 — the standard diffusion U-Net
        # recipe, and what keeps a deep stack stable from the first step.
        nn.init.zeros_(self.conv2.weight)
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

        if in_channels != out_channels:
            self.skip: nn.Conv2d | nn.Identity = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()

    @override
    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        act = self._act_name
        h = self.conv1(generative_activation(act, self.norm1(x)))
        # (B, out_ch) → (B, out_ch, 1, 1) so it broadcasts across spatial.
        t = self.time_proj(generative_activation(act, t_emb)).unsqueeze(-1).unsqueeze(-1)
        if self._scale_shift:
            # Improved-DDPM: h = norm(h) * (1 + scale) + shift.
            half = int(t.shape[1]) // 2
            scale, shift = t[:, :half], t[:, half:]
            h = self.norm2(h) * (1.0 + scale) + shift
        else:
            h = h + t
            h = self.norm2(h)
        h = generative_activation(act, h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip(x)
