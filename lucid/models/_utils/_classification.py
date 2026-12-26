"""Classification utilities.

Shared building blocks for classification architectures that do not
belong in any single model family's private namespace, and
:func:`classification_loss`, the one owner of the objective of every image
and text sequence classifier in the zoo.
"""

from typing import override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._dtype import _float32_or_wider
from lucid._tensor.tensor import Tensor


def classification_loss(
    logits: Tensor,
    labels: Tensor,
    *,
    label_smoothing: float = 0.0,
    cast_indices: bool = False,
    ignore_index: int | None = None,
) -> Tensor:
    r"""Loss of a classification head, chosen by its number of output units.

    Parameters
    ----------
    logits : Tensor
        ``(B, num_classes)`` head output.
    labels : Tensor
        With more than one output unit, the targets
        :func:`~lucid.nn.functional.cross_entropy` takes.  With one output
        unit, one value per sample, of any numeric dtype.
    label_smoothing : float, optional, keyword-only, default=0.0
        Passed to cross-entropy.  It has no meaning for one output unit.
    cast_indices : bool, optional, keyword-only, default=False
        Cast ``labels`` to ``int64`` before cross-entropy, for the text
        classifiers, which have always accepted class indices of any dtype.
    ignore_index : int or None, optional, keyword-only, default=None
        Label value left out of the mean, with no gradient.  ``None`` keeps
        every sample of a one-unit head and leaves cross-entropy's own
        default (``-100``) in force otherwise.

    Returns
    -------
    Tensor
        Scalar mean loss; ``nan`` if every label is ignored.

    Raises
    ------
    ValueError
        If there is one output unit and ``labels`` does not hold one value
        per sample.

    Notes
    -----
    A single output unit is a regression head (GLUE's STS-B, say), trained
    with mean squared error: softmax cross-entropy over one class is
    identically zero, so it would give no gradient.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._classification import classification_loss
    >>> classification_loss(lucid.tensor([[1.0]]), lucid.tensor([3.0])).item()
    4.0
    """
    if int(logits.shape[-1]) == 1:
        if labels.numel() != logits.numel():
            raise ValueError(
                f"a head with one output unit takes one label per sample: "
                f"{logits.numel()} samples, {labels.numel()} labels"
            )
        pred = logits.reshape(-1)
        target = labels.to(logits.dtype).reshape(-1)
        if ignore_index is None:
            return F.mse_loss(pred, target)
        keep = target != ignore_index
        # Summed in float32 or wider: a batch of tokens passes float16's 65504.
        work = _float32_or_wider(logits.dtype)
        gap = lucid.where(keep, pred - target, 0.0).to(work)
        return ((gap * gap).sum() / keep.sum().to(work)).to(logits.dtype)
    if cast_indices:
        labels = labels.long()
    skip = -100 if ignore_index is None else ignore_index
    if label_smoothing != 0.0:
        return F.cross_entropy(logits, labels, ignore_index=skip, label_smoothing=label_smoothing)
    return F.cross_entropy(logits, labels, ignore_index=skip)


class LayerScale(nn.Module):
    """Per-channel learnable scaling applied to a residual branch output.

    Introduced in ConvNeXt (Liu et al., 2022) and used by InceptionNeXt
    and other modern classification architectures.  The parameter ``gamma``
    is initialised to a small constant (typically 1e-6) so that at the
    start of training every block behaves approximately as an identity
    mapping.

    For ``(B, C)``-shaped inputs ``gamma`` is broadcast directly.
    For ``(B, C, H, W)``-shaped inputs ``gamma`` is reshaped to
    ``(1, C, 1, 1)`` so it scales each channel independently across the
    spatial dimensions.

    Parameters
    ----------
    dim : int
        Number of channels :math:`C`.
    init_value : float, optional
        Initial value for every entry of ``gamma``.  Default ``1e-6``
        per the ConvNeXt training recipe — small enough that the block
        starts near identity and large enough that gradients flow.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._classification import LayerScale
    >>> ls = LayerScale(dim=96)
    >>> x = lucid.randn(2, 96, 7, 7)
    >>> ls(x).shape
    (2, 96, 7, 7)

    References
    ----------
    .. [1] Liu et al., *A ConvNet for the 2020s*, CVPR 2022.
    """

    def __init__(self, dim: int, init_value: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(lucid.full((dim,), init_value))

    @override
    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 4:
            # (B, C, H, W) — reshape gamma to broadcast over spatial dims
            g: Tensor = self.gamma.reshape(1, -1, 1, 1)
        else:
            g = self.gamma
        return x * g


def drop_path(x: Tensor, drop_prob: float) -> Tensor:
    """Zero whole samples of a residual branch, scaling the rest by ``1 / keep``.

    The one place that draws the mask: it takes ``x``'s dtype, so a half-precision
    branch stays half.

    Parameters
    ----------
    x : Tensor
        Output of the residual branch, batch first.
    drop_prob : float
        Probability of dropping a sample; 0 returns ``x`` and draws nothing.

    Returns
    -------
    Tensor
        The branch, in ``x``'s shape and dtype.
    """
    if drop_prob == 0.0:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (int(x.shape[0]),) + (1,) * (x.ndim - 1)
    kept = lucid.rand(shape, device=x.device.type) < keep_prob
    return x * kept.to(x.dtype) / keep_prob


class DropPath(nn.Module):
    """Stochastic depth per sample (Huang et al., 2016 "Deep Networks with
    Stochastic Depth").

    Drops the entire residual branch of a sample with probability
    ``drop_prob`` during training; surviving samples are scaled by
    ``1 / (1 - drop_prob)`` so the expected output matches identity.  Acts
    as identity at inference and when ``drop_prob == 0``.

    Used by every modern classification architecture trained with the
    "stochastic depth" recipe — ConvNeXt, Swin, EfficientFormer, MaxViT,
    DeiT, and so on.

    Parameters
    ----------
    drop_prob : float, optional
        Probability of dropping the entire residual branch.  In most
        architectures this scales linearly with depth (deeper blocks
        see higher drop rates).  Must satisfy ``0 <= drop_prob < 1``.
        Default ``0.0`` (no dropping).

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._classification import DropPath
    >>> dp = DropPath(drop_prob=0.1).train()
    >>> x = lucid.randn(8, 96, 7, 7)
    >>> y = dp(x)              # ~10 % of samples zeroed; survivors rescaled
    >>> y.shape
    (8, 96, 7, 7)

    References
    ----------
    .. [1] Huang et al., *Deep Networks with Stochastic Depth*, ECCV 2016.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError(f"DropPath drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = drop_prob

    @override
    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.drop_prob) if self.training else x


class BasicConvBnReLU2d(nn.Module):
    """Bias-free ``Conv2d -> BatchNorm2d(eps=1e-3) -> ReLU`` primitive for GoogLeNet / Inception trunks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int | tuple[int, int] = 0,
        *,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=eps)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.bn(self.conv(x)))
