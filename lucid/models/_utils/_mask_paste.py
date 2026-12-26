r"""Putting a mask head's RoI grids back onto the image."""

import lucid
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.models._utils._box_dtype import _box_coords
from lucid.models._utils._common import host_rows


def paste_masks_in_image(
    masks: Tensor, boxes: Tensor, image_size: tuple[int, int], threshold: float = 0.5
) -> Tensor:
    """Resize each RoI mask onto its box and paste it into a full-image canvas.

    A mask head predicts on a fixed ``m x m`` grid in *RoI* coordinates.  That
    grid means nothing to a consumer until it is stretched back onto the box
    it came from and placed in the image, and doing so is what makes the
    configured binarisation threshold meaningful.

    The placement is the reference's: the mask gets a border of one zero cell
    and the box grows about its centre by the same share, ``(m + 2) / m``, so
    bilinear sampling has something to blend with at the edge.  The grown box
    is truncated to integers, covers its last pixel as well, and may reach
    past the image, where it is cropped.

    Args:
        masks:      ``(D, 1, m, m)`` sigmoid probabilities in RoI space.
        boxes:      ``(D, 4)`` xyxy boxes in image coordinates.
        image_size: ``(H, W)`` of the image to paste into.
        threshold:  Probabilities strictly above this become 1.

    Returns:
        ``(D, 1, H, W)`` binary masks.  A box without area yields an all-zero
        plane rather than an error.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._mask_paste import paste_masks_in_image
    >>> masks = lucid.ones(1, 1, 28, 28)
    >>> boxes = lucid.tensor([[0.0, 0.0, 10.0, 10.0]])
    >>> paste_masks_in_image(masks, boxes, (32, 32)).shape
    (1, 1, 32, 32)

    A box without area gets nothing, wherever it sits.

    >>> flat = lucid.tensor([[5.0, 5.0, 5.0, 5.0]])
    >>> paste_masks_in_image(masks, flat, (32, 32)).sum().item()
    0.0
    """
    H, W = image_size
    D = int(masks.shape[0])
    dev = masks.device.type
    if D == 0:
        return lucid.zeros((0, 1, H, W), device=dev)

    side = int(masks.shape[-1])
    scale = float(side + 2) / side
    padded = F.pad(masks, (1, 1, 1, 1))
    # Grown wide: half would move the truncated edge by whole pixels on a
    # large image.
    xyxy = _box_coords(boxes[:, :4])
    centre = (xyxy[:, 2:4] + xyxy[:, 0:2]) * 0.5
    half = (xyxy[:, 2:4] - xyxy[:, 0:2]) * 0.5 * scale
    grown = lucid.cat([centre - half, centre + half], dim=1)

    planes: list[Tensor] = []
    for i, ((bx1, by1, bx2, by2), corners) in enumerate(
        zip(host_rows(xyxy), host_rows(grown), strict=True)
    ):
        x1, y1, x2, y2 = (int(v) for v in corners)
        left, right = max(x1, 0), min(x2 + 1, W)
        top, bottom = max(y1, 0), min(y2 + 1, H)
        if bx2 <= bx1 or by2 <= by1 or right <= left or bottom <= top:
            planes.append(lucid.zeros((1, 1, H, W), device=dev))
            continue
        resized: Tensor = F.interpolate(
            padded[i : i + 1],
            size=(max(y2 - y1 + 1, 1), max(x2 - x1 + 1, 1)),
            mode="bilinear",
            align_corners=False,
        )
        inside = resized[:, :, top - y1 : bottom - y1, left - x1 : right - x1]
        binary: Tensor = (inside > threshold).float()
        planes.append(F.pad(binary, (left, W - right, top, H - bottom)))

    return lucid.cat(planes, dim=0)
