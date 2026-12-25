"""RoI Align: bilinear sub-pixel sampling of boxes into fixed-size crops."""

import math

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models._utils._common import host_rows


def roi_align(
    input: Tensor,
    boxes: list[Tensor],
    output_size: int | tuple[int, int],
    spatial_scale: float = 1.0,
    sampling_ratio: int = -1,
    aligned: bool = True,
) -> Tensor:
    """RoI Align — bilinear sub-pixel sampling into fixed-size crops.

    Reproduces the reference RoIAlign exactly, including its
    ``bilinear_interpolate`` boundary rule: a sample whose coordinate falls
    in ``[-1, 0]`` or ``[side-1, side]`` interpolates against an implicit
    zero outside the map (rather than snapping to the edge pixel), and a
    sample outside ``[-1, side]`` contributes zero.  When ``aligned`` is
    False the per-RoI side is additionally floored at 1 pixel — the
    reference legacy behaviour used by ``MultiScaleRoIAlign``.

    Sampling uses a vectorised gather of the four bilinear corners per
    sample point (no :func:`grid_sample`, whose ``align_corners`` /
    normalised mapping does not match the reference high-boundary rule).

    Args:
        input:        (B, C, H, W) feature map.
        boxes:        List of B tensors, each (N_i, 4) xyxy in *image*
                      pixel coordinates.
        output_size:  Height and width of each RoI crop.
        spatial_scale: Ratio of feature-map size to input image size
                       (e.g. 1/32 for a stride-32 backbone level).
        sampling_ratio: Sub-bin samples per side (fixed when > 0, else
                       ``ceil(roi_side / out_side)`` per box).
        aligned:      When True, apply the 0.5-pixel alignment offset.

    Returns:
        (sum(N_i), C, out_h, out_w) stacked crops.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._detection import roi_align
    >>> features = lucid.randn(1, 4, 16, 16)
    >>> boxes = [lucid.tensor([[0.0, 0.0, 8.0, 8.0]])]
    >>> roi_align(features, boxes, output_size=(2, 2), spatial_scale=1.0).shape
    (1, 4, 2, 2)

    One row per box across the whole list, not per image, so a batch with
    differing box counts still comes back as a single tensor.
    """
    if isinstance(output_size, int):
        out_h = out_w = output_size
    else:
        out_h, out_w = output_size

    C, feat_H, feat_W = (int(d) for d in input.shape[1:4])

    offset = 0.5 if aligned else 0.0
    results: list[Tensor] = []

    for b_idx, roi_boxes in enumerate(boxes):
        N = int(roi_boxes.shape[0])
        if N == 0:
            continue

        feat_flat: Tensor = input[b_idx].reshape(C, feat_H * feat_W)  # (C, H*W)

        # Sample positions are host data: every box's corners in one read.
        corners = host_rows(roi_boxes[:, :4] * spatial_scale - offset)

        size, out = (feat_H, feat_W), (out_h, out_w)
        results.extend(
            _sample_box(feat_flat, box, size, out, sampling_ratio, aligned) for box in corners
        )

    if not results:
        return input.new_zeros(0, C, out_h, out_w)
    return lucid.cat(results, dim=0)


def _sample_box(
    feat_flat: Tensor,
    box: list[float],
    feat_size: tuple[int, int],
    out_size: tuple[int, int],
    sampling_ratio: int,
    aligned: bool,
) -> Tensor:
    """One ``(1, C, out_h, out_w)`` crop of a ``(C, H*W)`` feature map."""
    C = int(feat_flat.shape[0])
    dev, dt = feat_flat.device.type, feat_flat.dtype
    feat_H, feat_W = feat_size
    out_h, out_w = out_size
    rx1, ry1, rx2, ry2 = box
    roi_w = rx2 - rx1
    roi_h = ry2 - ry1
    if not aligned:
        roi_w = max(roi_w, 1.0)
        roi_h = max(roi_h, 1.0)
    bw = roi_w / out_w
    bh = roi_h / out_h

    if sampling_ratio > 0:
        ry = rx = sampling_ratio
    else:
        ry = max(1, math.ceil(roi_h / out_h))
        rx = max(1, math.ceil(roi_w / out_w))

    # Sub-bin sample centres (out_h*ry rows, out_w*rx cols).
    xs = [rx1 + j * bw + (ix + 0.5) * bw / rx for j in range(out_w) for ix in range(rx)]
    ys = [ry1 + i * bh + (iy + 0.5) * bh / ry for i in range(out_h) for iy in range(ry)]
    yl, yh, fy, zy = _bilinear_prep(ys, feat_H)
    xl, xh, fx, zx = _bilinear_prep(xs, feat_W)
    ny = len(ys)
    nx = len(xs)

    # Gather the four bilinear corners (broadcast row/col indices).
    zeros_ny_nx: Tensor = lucid.zeros((ny, nx), device=dev).long()
    yl_b = lucid.tensor([[v] for v in yl], device=dev).long() + zeros_ny_nx
    yh_b = lucid.tensor([[v] for v in yh], device=dev).long() + zeros_ny_nx
    xl_b = lucid.tensor([xl], device=dev).long() + zeros_ny_nx
    xh_b = lucid.tensor([xh], device=dev).long() + zeros_ny_nx

    v1 = _gather_corner(feat_flat, yl_b, xl_b, C, ny, nx, feat_W)
    v2 = _gather_corner(feat_flat, yl_b, xh_b, C, ny, nx, feat_W)
    v3 = _gather_corner(feat_flat, yh_b, xl_b, C, ny, nx, feat_W)
    v4 = _gather_corner(feat_flat, yh_b, xh_b, C, ny, nx, feat_W)

    fy_t = lucid.tensor([[v] for v in fy], dtype=dt, device=dev)  # (ny, 1)
    fx_t = lucid.tensor([fx], dtype=dt, device=dev)  # (1, nx)
    hy = 1.0 - fy_t
    hx = 1.0 - fx_t
    w1 = hy * hx
    w2 = hy * fx_t
    w3 = fy_t * hx
    w4 = fy_t * fx_t
    zy_t = lucid.tensor([[v] for v in zy], dtype=dt, device=dev)
    zmask = zy_t * lucid.tensor([zx], dtype=dt, device=dev)  # 0 off [-1, side]

    samp = (v1 * w1 + v2 * w2 + v3 * w3 + v4 * w4) * zmask  # (C, ny, nx)
    pooled = samp.reshape(C, out_h, ry, out_w, rx).mean(dim=(2, 4))
    return pooled.unsqueeze(0)


def _bilinear_prep(
    coords: list[float], size: int
) -> tuple[list[int], list[int], list[float], list[float]]:
    """Reference ``bilinear_interpolate`` index / weight prep for one axis.

    For each continuous coordinate returns ``(low_idx, high_idx, frac,
    zero)`` where ``frac`` is the fractional weight toward the high
    neighbour and ``zero`` is 0 when the sample lies outside ``[-1, size]``
    (the reference zeroes those) else 1.  Coordinates in ``[-1, 0]`` clamp
    to 0; coordinates in ``[size-1, size]`` snap the neighbour pair to the
    last pixel so they interpolate toward the implicit zero via ``zero``.
    """
    low: list[int] = []
    high: list[int] = []
    frac: list[float] = []
    zero: list[float] = []
    for c in coords:
        if c < -1.0 or c > float(size):
            low.append(0)
            high.append(0)
            frac.append(0.0)
            zero.append(0.0)
            continue
        cc = 0.0 if c <= 0.0 else c
        lo = int(cc)
        if lo >= size - 1:
            lo = size - 1
            hi = size - 1
            cc = float(lo)
        else:
            hi = lo + 1
        low.append(lo)
        high.append(hi)
        frac.append(cc - lo)
        zero.append(1.0)
    return low, high, frac, zero


def _gather_corner(
    feat_flat: Tensor, yi: Tensor, xi: Tensor, C: int, ny: int, nx: int, fw: int
) -> Tensor:
    """Gather feature values at integer ``(yi, xi)`` → ``(C, ny, nx)``."""
    flat = (yi * fw + xi).reshape(-1)  # (ny*nx,)
    return feat_flat[:, flat].reshape(C, ny, nx)
