"""Shared loss primitives for segmentation heads.

:func:`pixel_cross_entropy` is the loss of the per-pixel heads (FCN, U-Net,
Attention U-Net); everything else here serves mask classification.

MaskFormer and Mask2Former both frame segmentation as *mask classification*:
:math:`N` queries each predict a class and a binary mask, and training needs a
bipartite matching between those queries and the ground-truth segments plus a
per-pair mask objective.  The pieces below are the parts both families share.

The two differ in one respect that matters here — MaskFormer's mask cost is a
**focal** term, Mask2Former's is plain **sigmoid cross-entropy** — so the
pairwise helpers come in both flavours rather than one being made to stand in
for the other.
"""

import lucid
import lucid.nn.functional as F
from lucid._dtype import _float32_or_wider
from lucid._tensor.tensor import Tensor

__all__ = [
    "pixel_cross_entropy",
    "pairwise_sigmoid_ce",
    "pairwise_dice",
    "sigmoid_ce_loss",
    "dice_loss",
    "num_target_masks",
    "query_class_loss",
    "sample_point_coords",
    "point_sample",
    "uncertain_point_coords",
]


def pixel_cross_entropy(logits: Tensor, targets: Tensor, ignore_index: int = -100) -> Tensor:
    """Mean per-pixel loss of a semantic-segmentation head.

    With two or more channels this is cross-entropy over the channels.  With
    one channel there is one unit per pixel, and the loss is the binary
    cross-entropy of that logit against a 0 / 1 target.

    Args:
        logits:       ``(B, K, *spatial)`` raw scores.
        targets:      ``(B, *spatial)`` integer class ids in ``[0, K)``, or
            in ``{0, 1}`` when ``K`` is 1.
        ignore_index: Target value whose pixels are left out of the mean.

    Returns:
        Scalar loss in the dtype of ``logits``.

    Raises:
        IndexError: On CPU, a target that is neither a class id nor
            ``ignore_index``.  On Metal it is not raised: the loss is NaN.
        ValueError: ``targets`` is not shaped ``(B, *spatial)``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import pixel_cross_entropy
    >>> mask = lucid.ones(1, 4, 4).long()
    >>> round(float(pixel_cross_entropy(lucid.zeros(1, 1, 4, 4), mask).item()), 6)
    0.693147
    """
    if int(logits.shape[1]) != 1:
        return F.cross_entropy(logits, targets, ignore_index=ignore_index)
    expected = (int(logits.shape[0]), *(int(n) for n in logits.shape[2:]))
    if tuple(int(n) for n in targets.shape) != expected:
        raise ValueError(
            f"pixel_cross_entropy: expected a target of shape {expected} for logits of "
            f"shape {tuple(logits.shape)}, got {tuple(targets.shape)}"
        )
    # A softmax over the pair (0, z) is sigmoid(z), so the two-class path gives
    # the binary loss with its own target checks and ignore rule.
    z = logits.to(_float32_or_wider(logits.dtype))
    pair = lucid.cat([lucid.zeros_like(z), z], dim=1)
    return F.cross_entropy(pair, targets, ignore_index=ignore_index).to(logits.dtype)


def pairwise_sigmoid_ce(mask_logits: Tensor, gt_masks: Tensor) -> Tensor:
    r"""Sigmoid cross-entropy between every query mask and every GT mask.

    Computed in closed matrix form.  Binary cross-entropy splits into a
    positive-class part weighted by the target and a negative-class part
    weighted by its complement, so contracting each against the target
    matrix yields all :math:`N \times M` pairings from two matmuls instead
    of a Python loop over pairs.

    Args:
        mask_logits: ``(N, P)`` raw (pre-sigmoid) query mask logits.
        gt_masks:    ``(M, P)`` binary ground-truth masks.

    Returns:
        ``(N, M)`` mean per-point cross-entropy for each pairing.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import pairwise_sigmoid_ce
    >>> predictions = lucid.zeros(2, 16)
    >>> targets = lucid.zeros(3, 16)
    >>> pairwise_sigmoid_ce(predictions, targets).shape
    (2, 3)

    Every prediction against every target, which is the cost matrix a
    Hungarian matcher needs — not a loss between aligned pairs.
    """
    p = int(mask_logits.shape[1])
    out = mask_logits.dtype
    # Summed over every point, past float16's 65504; autocast would put the
    # matmuls back into half.
    with lucid.amp.autocast(mask_logits.device.type, enabled=False):
        wide = mask_logits.to(_float32_or_wider(out))
        # Through logsigmoid so saturated logits stay finite.
        neg_log_p = -F.logsigmoid(wide)
        neg_log_1mp = -F.logsigmoid(-wide)

        gt_t = gt_masks.to(wide.dtype).permute(1, 0)  # (P, M)
        cost = (neg_log_p @ gt_t + neg_log_1mp @ (1.0 - gt_t)) / float(p)
    return cost.to(out)


def pairwise_dice(mask_logits: Tensor, gt_masks: Tensor) -> Tensor:
    """Dice cost between every query mask and every GT mask.

    Args:
        mask_logits: ``(N, P)`` raw query mask logits.
        gt_masks:    ``(M, P)`` binary ground-truth masks.

    Returns:
        ``(N, M)`` dice cost, ``1 - 2|A∩B| / (|A| + |B|)`` smoothed by 1 on
        both numerator and denominator — the reference's smoothing, which
        scores an empty prediction against an empty target as 0 rather than
        the 1.0 a bare epsilon guard would give.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import pairwise_dice
    >>> pairwise_dice(lucid.zeros(2, 16), lucid.zeros(3, 16)).shape
    (2, 3)

    The overlap half of the same matching cost. Cross-entropy alone
    prefers predicting nothing when masks are small; dice does not,
    which is why matchers use both.
    """
    out = mask_logits.dtype
    with lucid.amp.autocast(mask_logits.device.type, enabled=False):
        prob = F.sigmoid(mask_logits.to(_float32_or_wider(out)))
        gt = gt_masks.to(prob.dtype)
        inter = prob @ gt.permute(1, 0)
        denom = prob.sum(dim=-1).reshape(-1, 1) + gt.sum(dim=-1).reshape(1, -1)
        cost = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return cost.to(out)


def num_target_masks(targets: list[dict[str, Tensor]]) -> float:
    """Normaliser of the mask terms: the segments of the whole batch.

    Dividing by this, rather than averaging each image and then averaging
    the images, gives a segment the same weight however crowded its image
    is — the normalisation of the released criteria.

    Args:
        targets: Per-image mappings holding ``"labels"`` of shape ``(M,)``.

    Returns:
        The total segment count, at least 1 so an empty batch divides.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import num_target_masks
    >>> num_target_masks([{"labels": lucid.tensor([0, 1])}, {"labels": lucid.tensor([2])}])
    3.0
    """
    return float(max(sum(int(t["labels"].shape[0]) for t in targets), 1))


def query_class_loss(
    class_logits: Tensor, target_classes: list[list[int]], no_object_weight: float
) -> Tensor:
    """One weighted cross-entropy over every query of the batch.

    Args:
        class_logits:     ``(B, N, K + 1)``; the last column is "no object".
        target_classes:   ``B`` lists of ``N`` class ids, ``K`` for a query
            matched to nothing.  An image without segments is all ``K``.
        no_object_weight: Weight of the "no object" class.

    Returns:
        Scalar, ``sum(w_i * ce_i) / sum(w_i)`` over all ``B * N`` queries.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import query_class_loss
    >>> logits = lucid.zeros(2, 3, 4)
    >>> round(float(query_class_loss(logits, [[0, 3, 3], [3, 3, 3]], 0.1).item()), 6)
    1.386294
    """
    b, n, c = (int(d) for d in class_logits.shape)
    weight = lucid.tensor(
        [1.0] * (c - 1) + [no_object_weight], dtype=class_logits.dtype, device=class_logits.device
    )
    target = lucid.tensor(target_classes, device=class_logits.device.type).long()
    return F.cross_entropy(class_logits.reshape(b * n, c), target.reshape(b * n), weight=weight)


def sigmoid_ce_loss(
    mask_logits: Tensor, gt_masks: Tensor, num_masks: float | None = None
) -> Tensor:
    """Point-averaged sigmoid cross-entropy for already-matched pairs.

    Args:
        mask_logits: ``(M, P)`` logits of the matched queries.
        gt_masks:    ``(M, P)`` their targets.
        num_masks:   Divisor of the sum over pairs.  ``None`` is ``M``; a
            criterion passes the segment count of the whole batch.

    Returns:
        Scalar — the mean over points, summed over pairs and divided by
        ``num_masks``, as the reference normalises it.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import sigmoid_ce_loss
    >>> round(float(sigmoid_ce_loss(lucid.zeros(2, 16), lucid.zeros(2, 16)).item()), 6)
    0.693147

    log 2, which is what a logit of zero costs: the prediction is exactly
    undecided.
    """
    m = int(mask_logits.shape[0])
    if m == 0:
        return mask_logits.new_zeros()
    per_point = F.binary_cross_entropy_with_logits(mask_logits, gt_masks, reduction="none")
    return per_point.mean(dim=-1).sum() / (float(m) if num_masks is None else num_masks)


def dice_loss(mask_logits: Tensor, gt_masks: Tensor, num_masks: float | None = None) -> Tensor:
    """Dice loss for already-matched pairs.

    Args:
        mask_logits: ``(M, P)`` logits of the matched queries.
        gt_masks:    ``(M, P)`` their targets.
        num_masks:   Divisor of the sum over pairs.  ``None`` is ``M``; a
            criterion passes the segment count of the whole batch.

    Returns:
        Scalar, the per-pair dice losses summed and divided by ``num_masks``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import dice_loss
    >>> round(float(dice_loss(lucid.zeros(2, 16), lucid.zeros(2, 16)).item()), 6)
    0.888889

    Not zero against an empty target: a logit of zero is a probability of
    a half, so the prediction claims half of every pixel while the target
    claims none.
    """
    m = int(mask_logits.shape[0])
    if m == 0:
        return mask_logits.new_zeros()
    prob = F.sigmoid(mask_logits)
    inter = (prob * gt_masks).sum(dim=-1)
    denom = prob.sum(dim=-1) + gt_masks.sum(dim=-1)
    per_pair = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return per_pair.sum() / (float(m) if num_masks is None else num_masks)


def sample_point_coords(num_points: int, *, device: str | None = None) -> Tensor:
    """Draw uniformly random point coordinates in the unit square.

    Mask2Former 3.2.2 evaluates its mask terms on ``K`` sampled points
    rather than densely, which is what makes training at high resolution
    affordable — the paper reports roughly a 3x memory saving.

    Args:
        num_points: ``K``.
        device:     Where to place the result; ``None`` is the default device.

    Returns:
        ``(K, 2)`` coordinates in ``[0, 1]``, ordered ``(x, y)``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import sample_point_coords
    >>> _ = lucid.manual_seed(0)
    >>> sample_point_coords(5).shape
    (5, 2)

    Normalised (x, y) in [0, 1]. Mask heads score a scattering of points
    rather than a full grid, which is what makes a high-resolution mask
    affordable.
    """
    return lucid.rand(num_points, 2, device=device)


def point_sample(masks: Tensor, coords: Tensor) -> Tensor:
    """Bilinearly sample masks at arbitrary continuous coordinates.

    Args:
        masks:  ``(N, H, W)`` mask logits.
        coords: ``(K, 2)`` points shared by every mask, or ``(N, K, 2)``
            giving each mask its own — the importance sampler produces the
            latter, since which points are informative depends on the mask.
            Ordered ``(x, y)`` in ``[0, 1]``.

    Returns:
        ``(N, K)`` sampled values.

    Notes:
        ``grid_sample`` takes coordinates in ``[-1, 1]``, so the unit-square
        points are rescaled here rather than at every call site.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import (
    ...     point_sample,
    ...     sample_point_coords,
    ... )
    >>> _ = lucid.manual_seed(0)
    >>> masks = lucid.zeros(1, 8, 8)
    >>> coords = sample_point_coords(5).reshape(1, 5, 2)
    >>> point_sample(masks, coords).shape
    (1, 5)

    One value per point, read off the mask by bilinear interpolation, so
    the coordinates need not land on pixel centres.
    """
    n = int(masks.shape[0])
    k = int(coords.shape[-2])
    if n == 0 or k == 0:
        return masks.new_zeros(n, k)

    # Points in the masks' dtype: a float32 grid widened a half mask's samples.
    scaled = coords.to(masks.dtype) * 2.0 - 1.0
    grid = (
        scaled.reshape(1, 1, k, 2).expand(n, 1, k, 2)
        if scaled.ndim == 2
        else scaled.reshape(n, 1, k, 2)
    )
    sampled = F.grid_sample(masks.unsqueeze(1), grid, mode="bilinear", align_corners=False)
    return sampled.reshape(n, k)


def uncertain_point_coords(
    mask_logits: Tensor,
    num_points: int,
    oversample_ratio: float = 3.0,
    importance_ratio: float = 0.75,
) -> Tensor:
    """Draw points biased towards the mask's own decision boundary.

    Mask2Former 3.2.2 samples ``K`` points per mask rather than evaluating
    densely, and biases most of them towards where the prediction is
    *uncertain* — a logit near zero.  Points deep inside or far outside a
    predicted mask carry almost no gradient, so spending the budget on the
    boundary is what lets ``K`` be small enough to matter.

    Args:
        mask_logits:      ``(N, H, W)`` predicted mask logits.
        num_points:       ``K``, the per-mask budget.
        oversample_ratio: How many candidates to draw before selecting.
        importance_ratio: Share of ``K`` taken from the most uncertain
            candidates; the remainder is drawn uniformly so the sampler
            never collapses onto the boundary alone.

    Returns:
        ``(N, K, 2)`` coordinates in ``[0, 1]``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._segmentation import uncertain_point_coords
    >>> uncertain_point_coords(lucid.zeros(1, 8, 8), 4).shape
    (1, 4, 2)

    Points chosen where the logit sits closest to zero — the boundary,
    where refinement is worth spending on. An all-zero mask is uncertain
    everywhere, which is why this one returns whatever it likes.
    """
    n = int(mask_logits.shape[0])
    dev = mask_logits.device.type
    if n == 0 or num_points == 0:
        return lucid.zeros((n, num_points, 2), device=dev)

    n_sampled = max(1, int(num_points * oversample_ratio))
    cand = lucid.rand(n, n_sampled, 2, device=dev)
    # Uncertainty is distance from the 0.5 probability contour, i.e. from a
    # logit of zero; negating makes "most uncertain" the largest value.
    uncertainty = -point_sample(mask_logits, cand).abs()  # (N, n_sampled)

    n_uncertain = min(int(importance_ratio * num_points), n_sampled)
    n_random = num_points - n_uncertain

    order = lucid.argsort(-uncertainty, dim=-1)[:, :n_uncertain]  # (N, n_unc)
    picked_parts: list[Tensor] = []
    for i in range(n):
        picked_parts.append(cand[i][order[i]].reshape(1, n_uncertain, 2))
    picked = lucid.cat(picked_parts, dim=0) if picked_parts else cand[:, :0]

    if n_random > 0:
        extra = lucid.rand(n, n_random, 2, device=dev)
        picked = lucid.cat([picked, extra], dim=1)
    return picked
