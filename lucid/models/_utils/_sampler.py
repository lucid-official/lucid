"""Foreground / background minibatch sampling for the two-stage detectors."""

from typing import final

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models._utils._common import host_ints


@final
class BalancedPositiveNegativeSampler:
    r"""Draw a class-balanced subset of labelled predictions to train on.

    A detector proposes far more background than foreground — an RPN sees
    tens of thousands of anchors of which a handful are objects — so
    training on all of them makes the classification loss almost entirely
    background and the model learns to predict nothing.  Both papers fix
    this the same way: sample a fixed-size minibatch per image at a target
    foreground ratio, and take everything else as background.

    When there are fewer positives than the ratio asks for, the shortfall is
    filled with negatives rather than left empty, so the minibatch size is
    held constant (as in Faster R-CNN §3.1.3, "if there are fewer than 128
    positive samples in an image, we pad the mini-batch with negative ones").

    Parameters
    ----------
    batch_size_per_image : int
        Total number of predictions sampled per image.  256 for Faster
        R-CNN's RPN, 64 for Fast R-CNN's box head.
    positive_fraction : float
        Target share of foreground, in ``[0, 1]``.  0.5 for the RPN, 0.25
        for the box head.

    Notes
    -----
    Selection uses :func:`lucid.randperm`, so :func:`lucid.manual_seed`
    makes it reproducible along with everything else in a training run.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._sampler import (
    ...     BalancedPositiveNegativeSampler,
    ... )
    >>> labels = lucid.tensor([1, 1, 0, 0, 0, 0, -1]).long()
    >>> sampler = BalancedPositiveNegativeSampler(4, 0.5)
    >>> pos, neg = sampler(labels)
    >>> len(pos.tolist()), len(neg.tolist())
    (2, 2)
    """

    def __init__(self, batch_size_per_image: int, positive_fraction: float) -> None:
        if batch_size_per_image <= 0:
            raise ValueError(
                "batch_size_per_image is the number of predictions sampled "
                f"per image, so it must be positive; got {batch_size_per_image}."
            )
        if not 0.0 <= positive_fraction <= 1.0:
            raise ValueError(
                "positive_fraction is a share of the minibatch, so it must "
                f"lie in [0, 1]; got {positive_fraction}."
            )
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction

    def __call__(self, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Sample foreground and background indices for one image.

        Args:
            labels: ``(N,)`` per-prediction labels — ``1`` foreground, ``0``
                background, anything negative ignored.

        Returns:
            ``(positive_indices, negative_indices)``, both int tensors
            indexing into ``labels``.  Their combined length is at most
            ``batch_size_per_image`` and is smaller only when the image does
            not contain that many usable predictions.
        """
        flat = host_ints(labels)
        pos = [i for i, v in enumerate(flat) if v >= 1]
        neg = [i for i, v in enumerate(flat) if v == 0]

        num_pos = min(len(pos), int(self.batch_size_per_image * self.positive_fraction))
        # Backfill with negatives so the minibatch keeps its size when the
        # image is object-poor; this is the padding rule from §3.1.3.
        num_neg = min(len(neg), self.batch_size_per_image - num_pos)

        pos_sel = _sample_without_replacement(pos, num_pos)
        neg_sel = _sample_without_replacement(neg, num_neg)
        dev = labels.device.type
        return (lucid.tensor(pos_sel, device=dev).long(), lucid.tensor(neg_sel, device=dev).long())


def _sample_without_replacement(pool: list[int], k: int) -> list[int]:
    """Take ``k`` distinct entries of ``pool`` uniformly at random.

    Args:
        pool: Candidate indices.
        k:    How many to take; ``k >= len(pool)`` returns the whole pool.

    Returns:
        The chosen indices, in ascending order so downstream gathers stay
        deterministic given the same draw.
    """
    if k <= 0:
        return []
    if k >= len(pool):
        return list(pool)
    perm = host_ints(lucid.randperm(len(pool)))
    return sorted(pool[i] for i in perm[:k])
