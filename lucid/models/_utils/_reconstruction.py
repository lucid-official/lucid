"""Reconstruction term shared by the image auto-encoder families."""

import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor

__all__ = ["image_reconstruction_loss"]


def image_reconstruction_loss(recon: Tensor, target: Tensor, kind: str) -> Tensor:
    r"""Reconstruction term of an image auto-encoder, summed per sample.

    Args:
        recon:  ``(B, ...)`` raw decoder output.  Under ``"bce"`` these are
                logits, not probabilities.
        target: Images of the same shape.
        kind:   ``"bce"`` for a Bernoulli likelihood, ``"mse"`` for a
                Gaussian one.

    Returns:
        Scalar: the error summed over every non-batch axis, then averaged
        over the batch.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._reconstruction import image_reconstruction_loss
    >>> logits = lucid.tensor([[20.0, -20.0]])
    >>> target = lucid.tensor([[0.0, 1.0]])
    >>> float(image_reconstruction_loss(logits, target, "bce").item())
    40.0
    """
    if kind == "mse":
        per_pixel = (recon - target) ** 2
    else:
        per_pixel = F.binary_cross_entropy_with_logits(recon, target, reduction="none")
    batch = int(per_pixel.shape[0])
    return per_pixel.reshape(batch, -1).sum(dim=-1).mean()
