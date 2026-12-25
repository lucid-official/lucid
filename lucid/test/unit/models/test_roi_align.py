"""``roi_align``: values and gradients against a scalar oracle, and graph size.

``roi_align`` used to build a few dozen autograd nodes per box, each keeping
a ``(C, ny, nx)`` array, so a detector with a few hundred proposals held
gigabytes of graph (LCD-1203).  The call is now one node; these tests hold
that, and hold the values it samples to the reference's boundary rule.
"""

import math
from collections.abc import Sequence

import pytest

import lucid
import lucid.models._utils._roi_align as roi_module
from lucid._tensor.tensor import Tensor
from lucid.models._utils._detection import multiscale_roi_align, roi_align

_C, _H, _W = 2, 6, 7

# Inside, partly outside, wholly outside, empty, inverted and map-sized boxes.
_BOXES: list[list[list[float]]] = [
    [
        [0.5, 1.0, 4.0, 5.5],
        [-3.0, -2.0, 3.0, 4.0],
        [2.0, 2.0, 2.0, 2.0],
        [-1.0, -1.0, 7.0, 6.0],
    ],
    [],
    [[9.0, 8.0, 12.0, 11.0], [4.0, 3.0, 1.0, 1.0], [0.0, 0.0, 30.0, 25.0]],
]


def _taps(coord: float, size: int) -> list[tuple[int, float]]:
    """``(pixel, weight)`` pairs of one sample along one axis."""
    if coord < -1.0 or coord > size:
        return []
    c = max(coord, 0.0)
    low = int(c)
    if low >= size - 1:
        return [(size - 1, 1.0)]
    frac = c - low
    return [(low, 1.0 - frac), (low + 1, frac)]


def _oracle(
    boxes: Sequence[Sequence[float]],
    out: tuple[int, int],
    sampling_ratio: int,
    aligned: bool,
) -> list[list[list[dict[tuple[int, int], float]]]]:
    """For every box and output cell, the weight of each feature pixel."""
    out_h, out_w = out
    offset = 0.5 if aligned else 0.0
    weights = []
    for box in boxes:
        x1, y1, x2, y2 = (v - offset for v in box)
        w, h = x2 - x1, y2 - y1
        if not aligned:
            w, h = max(w, 1.0), max(h, 1.0)
        bw, bh = w / out_w, h / out_h
        ry = rx = sampling_ratio
        if sampling_ratio <= 0:
            ry, rx = max(1, math.ceil(bh)), max(1, math.ceil(bw))
        cells = []
        for i in range(out_h):
            row = []
            for j in range(out_w):
                cell: dict[tuple[int, int], float] = {}
                for iy in range(ry):
                    for ix in range(rx):
                        for y, wy in _taps(y1 + i * bh + (iy + 0.5) * bh / ry, _H):
                            for x, wx in _taps(x1 + j * bw + (ix + 0.5) * bw / rx, _W):
                                cell[y, x] = cell.get((y, x), 0.0) + wy * wx / (ry * rx)
                row.append(cell)
            cells.append(row)
        weights.append(cells)
    return weights


def _boxes(rows: list[list[float]], device: str) -> Tensor:
    if not rows:
        return lucid.zeros((0, 4), device=device)
    return lucid.tensor(rows, device=device)


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("sampling_ratio", [2, -1])
@pytest.mark.parametrize("gather_size", [None, 1], ids=["one_gather", "per_box"])
def test_values_and_gradient_match_a_scalar_oracle(
    device: str,
    aligned: bool,
    sampling_ratio: int,
    gather_size: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if gather_size is not None:
        monkeypatch.setattr(roi_module, "_ROI_GATHER_SIZE", gather_size)
    out = (3, 2)
    feat = lucid.randn(len(_BOXES), _C, _H, _W, device=device).requires_grad_(True)
    crops = roi_align(
        feat,
        [_boxes(rows, device) for rows in _BOXES],
        out,
        sampling_ratio=sampling_ratio,
        aligned=aligned,
    )
    n = sum(len(rows) for rows in _BOXES)
    assert tuple(crops.shape) == (n, _C, *out)
    upstream = lucid.randn(*crops.shape, device=device)
    (crops * upstream).sum().backward()
    assert feat.grad is not None

    values = feat.detach().to("cpu").tolist()
    up = upstream.to("cpu").tolist()
    got = crops.detach().to("cpu").tolist()
    grad = feat.grad.to("cpu").tolist()
    want_grad = [[[[0.0] * _W for _ in range(_H)] for _ in range(_C)] for _ in _BOXES]
    k = 0
    for b, rows in enumerate(_BOXES):
        for cells in _oracle(rows, out, sampling_ratio, aligned):
            for c in range(_C):
                for i, row in enumerate(cells):
                    for j, cell in enumerate(row):
                        want = sum(w * values[b][c][y][x] for (y, x), w in cell.items())
                        assert got[k][c][i][j] == pytest.approx(want, abs=2e-5)
                        for (y, x), w in cell.items():
                            want_grad[b][c][y][x] += w * up[k][c][i][j]
            k += 1
    flat_want = lucid.tensor(want_grad).reshape(-1).tolist()
    flat_got = lucid.tensor(grad).reshape(-1).tolist()
    assert flat_got == pytest.approx(flat_want, abs=2e-5)


def _graph_size(out: Tensor) -> int:
    seen: set[int] = set()
    todo = [out.grad_fn]
    while todo:
        node = todo.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        todo.extend(fn for fn, _ in node.next_functions)
    return len(seen)


@pytest.mark.parametrize("sampling_ratio", [2, -1])
@pytest.mark.parametrize("levels", [1, 2])
def test_graph_does_not_grow_with_the_number_of_boxes(
    device: str, sampling_ratio: int, levels: int
) -> None:
    feats = [
        lucid.randn(2, _C, 16 >> i, 16 >> i, device=device).requires_grad_(True)
        for i in range(levels)
    ]
    scales = [0.25 / 2**i for i in range(levels)]

    def size(count: int) -> int:
        # Alternately small and large, so both levels are used.
        rows = [[0.0, 0.0, 8.0 + 200.0 * (i % 2), 8.0 + 3.0 * i] for i in range(count)]
        boxes = [_boxes(rows, device)] * 2
        return _graph_size(
            multiscale_roi_align(feats, boxes, 2, scales, sampling_ratio)
        )

    assert size(2) == size(40)


def test_multiscale_keeps_proposal_order(device: str) -> None:
    """Rows come back image by image, whatever level each box was sent to."""
    feats = [
        lucid.randn(2, _C, 64, 64, device=device),
        lucid.randn(2, _C, 32, 32, device=device),
    ]
    scales = [0.25, 0.125]
    small, large = [0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 250.0, 250.0]
    per_image = [[large, small, large], [small, large]]
    crops = multiscale_roi_align(
        feats, [_boxes(r, device) for r in per_image], 2, scales, 2, canonical_level=3
    )
    alone = []
    for b, rows in enumerate(per_image):
        for row in rows:
            level = 1 if row == large else 0
            alone.append(
                roi_align(
                    feats[level][b : b + 1],
                    [_boxes([row], device)],
                    2,
                    scales[level],
                    2,
                    aligned=False,
                )
            )
    assert lucid.allclose(crops, lucid.cat(alone, dim=0))
