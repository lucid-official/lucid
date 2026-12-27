"""RoI Align: bilinear sub-pixel sampling of boxes into fixed-size crops."""

import math
from dataclasses import dataclass
from typing import override

import lucid
from lucid._tensor.tensor import Tensor
from lucid.autograd import Function, FunctionCtx
from lucid.models._utils._box_dtype import _box_coords
from lucid.models._utils._common import host_rows


def _empty_crops(features: list[Tensor], out_h: int, out_w: int) -> Tensor:
    """No crops, ``(0, C, out_h, out_w)``, computed from ``features``.

    A loss over an empty set of boxes then has a gradient path to every feature map, with a
    zero gradient, as in the reference; a tensor made of nothing would have none.
    """
    rows = features[0][:0].sum(dim=(2, 3), keepdim=True)
    for feature in features[1:]:
        rows = rows + feature[:0].sum(dim=(2, 3), keepdim=True)
    return rows.expand(0, int(rows.shape[1]), out_h, out_w)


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

    Sampling gathers the four bilinear corners of every sample point of many
    boxes at once (no :func:`grid_sample`, whose ``align_corners`` /
    normalised mapping does not match the reference high-boundary rule).
    The whole call is one autograd node: it keeps the sample positions and
    no crop, so memory does not grow with a graph per box.  Only ``input``
    receives a gradient, as in the reference.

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

    plan = _plan_roi_align(input, boxes, out_h, out_w, spatial_scale, sampling_ratio, aligned)
    if not plan.batches:
        return _empty_crops([input], out_h, out_w)
    if input.requires_grad and lucid.is_grad_enabled():
        out = _RoIAlignFunction.apply(input, plan)
        assert isinstance(out, Tensor)
        return out
    return _roi_align_forward(input, plan)


# Values (channels x sample points) one gather may hold.  It bounds the
# transient memory of a call; a single box is never split.
_ROI_GATHER_SIZE = 1 << 21


@dataclass(frozen=True)
class _RoIBatch:
    """Boxes of one image that share a sub-sample grid, sampled together.

    ``y`` and ``x`` hold, per box, the :func:`_bilinear_prep` result of the
    row and column sample coordinates.
    """

    image: int
    ry: int
    rx: int
    y: list[tuple[list[int], list[int], list[float], list[float]]]
    x: list[tuple[list[int], list[int], list[float], list[float]]]


@dataclass(frozen=True)
class _RoIPlan:
    """Where every sample of a :func:`roi_align` call reads, as host data.

    ``order[k]`` is the output row of the ``k``-th box in batch order.
    """

    batches: list[_RoIBatch]
    order: list[int]
    out_h: int
    out_w: int
    input_shape: tuple[int, int, int, int]


def _plan_roi_align(
    input: Tensor,
    boxes: list[Tensor],
    out_h: int,
    out_w: int,
    spatial_scale: float,
    sampling_ratio: int,
    aligned: bool,
) -> _RoIPlan:
    """Lay out the sample positions of every box and group them into gathers."""
    B, C, feat_H, feat_W = (int(d) for d in input.shape)
    offset = 0.5 if aligned else 0.0
    batches: list[_RoIBatch] = []
    order: list[int] = []
    row = 0

    for b_idx, roi_boxes in enumerate(boxes):
        if int(roi_boxes.shape[0]) == 0:
            continue
        # Sample positions are host data: every box's corners in one read.
        # Scaled wide: half holds a 1000 px coordinate to half a pixel.
        corners = host_rows(_box_coords(roi_boxes[:, :4]) * spatial_scale - offset)

        # Boxes with the same (ry, rx) have equally shaped grids.
        grids: dict[tuple[int, int], list[tuple[int, list[float], list[float]]]] = {}
        for box in corners:
            grid, ys, xs = _sample_positions(box, (out_h, out_w), sampling_ratio, aligned)
            grids.setdefault(grid, []).append((row, ys, xs))
            row += 1

        for (ry, rx), members in grids.items():
            step = max(1, _ROI_GATHER_SIZE // max(1, C * out_h * ry * out_w * rx))
            for start in range(0, len(members), step):
                chunk = members[start : start + step]
                batches.append(
                    _RoIBatch(
                        image=b_idx,
                        ry=ry,
                        rx=rx,
                        y=[_bilinear_prep(ys, feat_H) for _, ys, _ in chunk],
                        x=[_bilinear_prep(xs, feat_W) for _, _, xs in chunk],
                    )
                )
                order.extend(k for k, _, _ in chunk)

    return _RoIPlan(batches, order, out_h, out_w, (B, C, feat_H, feat_W))


def _sample_positions(
    box: list[float], out_size: tuple[int, int], sampling_ratio: int, aligned: bool
) -> tuple[tuple[int, int], list[float], list[float]]:
    """The ``(ry, rx)`` sub-bin grid of one box and its row / column positions."""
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
    return (ry, rx), ys, xs


def _roi_corners(
    batch: _RoIBatch, width: int, dtype: lucid.dtype, device: str
) -> tuple[list[tuple[Tensor, Tensor]], Tensor]:
    """Flat indices and weights of the four corners, and the inside mask.

    Returns the ``(flat_index, weight)`` pairs — ``flat_index`` over
    ``(N * ny * nx,)`` into the ``H * W`` plane, ``weight`` ``(N, ny, nx)`` —
    and the ``(N, ny, nx)`` mask that is 0 off ``[-1, side]``.
    """
    yl, yh, fy, zy = (list(v) for v in zip(*batch.y, strict=True))
    xl, xh, fx, zx = (list(v) for v in zip(*batch.x, strict=True))

    def index(ys: list[list[int]], xs: list[list[int]]) -> Tensor:
        rows = lucid.tensor(ys, device=device).long()[:, :, None] * width
        return (rows + lucid.tensor(xs, device=device).long()[:, None, :]).reshape(-1)

    def column(values: list[list[float]]) -> Tensor:
        return lucid.tensor(values, dtype=dtype, device=device)[:, :, None]

    def line(values: list[list[float]]) -> Tensor:
        return lucid.tensor(values, dtype=dtype, device=device)[:, None, :]

    fy_t = column(fy)
    fx_t = line(fx)
    hy = 1.0 - fy_t
    hx = 1.0 - fx_t
    corners = [
        (index(yl, xl), hy * hx),
        (index(yl, xh), hy * fx_t),
        (index(yh, xl), fy_t * hx),
        (index(yh, xh), fy_t * fx_t),
    ]
    return corners, column(zy) * line(zx)


def _roi_align_forward(input: Tensor, plan: _RoIPlan) -> Tensor:
    """Sample and average every box of ``plan``; rows come back in box order."""
    C, width = int(input.shape[1]), int(input.shape[3])
    out_h, out_w = plan.out_h, plan.out_w
    crops: list[Tensor] = []

    for batch in plan.batches:
        feat_flat = input[batch.image].reshape(C, -1)  # (C, H*W)
        corners, mask = _roi_corners(batch, width, input.dtype, input.device.type)
        n, ny, nx = (int(d) for d in mask.shape)
        samp: Tensor | None = None
        for flat, weight in corners:
            part = feat_flat[:, flat].reshape(C, n, ny, nx) * weight
            samp = part if samp is None else samp + part
        assert samp is not None
        cells = (samp * mask).reshape(C, n, out_h, batch.ry, out_w, batch.rx)
        crops.append(cells.mean(dim=(3, 5)).permute(1, 0, 2, 3))
        # A lazy device would otherwise hold every gather's operands at once.
        lucid.eval(crops[-1])

    out = lucid.cat(crops, dim=0)
    if plan.order == sorted(plan.order):
        return out
    return out[_inverse(plan.order, input.device.type)]


def _inverse(order: list[int], device: str) -> Tensor:
    """The index that puts rows stored in ``order`` back into ascending order."""
    inverse = sorted(range(len(order)), key=order.__getitem__)
    return lucid.tensor(inverse, device=device).long()


class _RoIAlignFunction(Function):
    """:func:`roi_align` as one node: the adjoint scatters the crop gradient."""

    @staticmethod
    @override
    def forward(ctx: FunctionCtx, input: Tensor, plan: _RoIPlan) -> Tensor:
        ctx.plan = plan
        return _roi_align_forward(input, plan)

    @staticmethod
    @override
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor, None]:
        plan = ctx.plan
        assert isinstance(plan, _RoIPlan)
        B, C, H, W = plan.input_shape
        dtype, device = grad_out.dtype, grad_out.device.type
        if plan.order != sorted(plan.order):
            grad_out = grad_out[lucid.tensor(plan.order, device=device).long()]

        planes: list[Tensor | None] = [None] * B
        start = 0
        for batch in plan.batches:
            corners, mask = _roi_corners(batch, W, dtype, device)
            n, ny, nx = (int(d) for d in mask.shape)
            # Adjoint of the sub-bin mean: each sample takes its cell's share.
            share = grad_out[start : start + n].permute(1, 0, 2, 3) / float(batch.ry * batch.rx)
            spread = share[:, :, :, None, :, None] * lucid.ones(
                (1, batch.ry, 1, batch.rx), dtype=dtype, device=device
            )
            samples = spread.reshape(C, n, ny, nx) * mask
            start += n

            plane = planes[batch.image]
            if plane is None:
                plane = lucid.zeros((C, H * W), dtype=dtype, device=device)
            for flat, weight in corners:
                plane = plane.index_add_(1, flat, (samples * weight).reshape(C, -1))
            lucid.eval(plane)
            planes[batch.image] = plane

        empty = lucid.zeros((C, H * W), dtype=dtype, device=device)
        grad = lucid.stack([empty if p is None else p for p in planes], dim=0)
        return grad.reshape(B, C, H, W), None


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
