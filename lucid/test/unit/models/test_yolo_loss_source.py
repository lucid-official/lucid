"""The YOLOv3 / v4 losses weigh and assign boxes as their source does.

LCD-1235.  The v4 box term averaged CIoU over an image's positives (and v3
divided box and class terms by the batch's positives), so an object's
gradient shrank with every object added; v4 also picked a best prior per
scale and had no ``iou_normalizer``.  ``_darknet_deltas`` below is a scalar
transcription of ``yolo_layer.c`` under ``yolov4.cfg``: the gradient of the
loss must be minus its deltas over the batch size.
"""

import math
import warnings

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models.vision.yolo._v2 import YOLOV2Config
from lucid.models.vision.yolo._v3 import YOLOV3Config, _centre_term, _yolov3_loss
from lucid.models.vision.yolo._v4 import YOLOV4Config, _ciou_delta, _ciou_loss, _yolov4_loss

_C = 3
_SIZE = 64
_STRIDES = (32, 16, 8)  # head order: P5, P4, P3
_MASKS = ((6, 7, 8), (3, 4, 5), (0, 1, 2))
_SCALE = {8: 1.2, 16: 1.1, 32: 1.05}
_CFG = YOLOV4Config(num_classes=_C)
_PRIORS = _CFG.anchors

Box = tuple[float, float, float, float]


def _sig(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v))


def _iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _corners(b: Box) -> Box:
    return (b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2)


def _dx_box_iou(pred: Box, truth: Box) -> list[float]:
    """``box.c`` ``dx_box_iou`` for CIoU; boxes are ``(cx, cy, w, h)``."""
    x, y, w, h = pred
    l, t, r, b = _corners(pred)
    tl, tt, tr, tb = _corners(truth)
    iw = min(r, tr) - max(l, tl)
    ih = min(b, tb) - max(t, tt)
    # Not ``box.c`` here: it feeds the unclipped ``iw * ih`` of disjoint boxes to
    # ``alpha``; the implementation departs from that, and so does this oracle.
    empty = iw <= 0 or ih <= 0
    inter = 0.0 if empty else iw * ih
    union = w * h + truth[2] * truth[3] - inter
    d_i = (-iw if t > tt else 0, iw if b < tb else 0, -ih if l > tl else 0, ih if r < tr else 0)
    d_x = (-w, w, -h, h)
    pt, pb, pl, pr = (
        (union * di - inter * (dx - di)) / union**2 for dx, di in zip(d_x, d_i, strict=True)
    )
    p = [0.0] * 4 if empty else [pl + pr, pt + pb, pr - pl, pb - pt]

    cw = max(r, tr) - min(l, tl)
    ch = max(b, tb) - min(t, tt)
    c = cw**2 + ch**2
    s = (x - truth[0]) ** 2 + (y - truth[1]) ** 2
    dct_dy, dct_dh = (1, -0.5) if t < tt else (0, 0)
    dcb_dy, dcb_dh = (1, 0.5) if b > tb else (0, 0)
    dcl_dx, dcl_dw = (1, -0.5) if l < tl else (0, 0)
    dcr_dx, dcr_dw = (1, 0.5) if r > tr else (0, 0)
    angle = math.atan(truth[2] / truth[3]) - math.atan(w / h)
    v = 4 / math.pi**2 * angle**2
    alpha = v / (1 - inter / union + v + 0.000001)
    p[0] += (2 * (truth[0] - x) * c - 2 * cw * (dcr_dx - dcl_dx) * s) / c**2
    p[1] += (2 * (truth[1] - y) * c - 2 * ch * (dcb_dy - dct_dy) * s) / c**2
    p[2] += 2 * cw * (dcr_dw - dcl_dw) * s / c**2 + alpha * 8 / math.pi**2 * angle * h
    p[3] += 2 * ch * (dcb_dh - dct_dh) * s / c**2 - alpha * 8 / math.pi**2 * angle * w
    return p


def _darknet_deltas(
    head: int, raw: list, gts: list[tuple[Box, int]]
) -> dict[tuple[int, int, int, int], float]:
    """One image's deltas for one head, keyed ``(anchor, channel, row, col)``."""
    stride, mask = _STRIDES[head], _MASKS[head]
    grid = _SIZE // stride
    scale = _SCALE[stride]
    delta: dict[tuple[int, int, int, int], float] = {}

    def at(a: int, k: int, j: int, i: int) -> float:
        return raw[a * (5 + _C) + k][j][i]

    def box(a: int, j: int, i: int) -> Box:
        """Predicted ``(cx, cy, w, h)`` in image-size units."""
        aw, ah = _PRIORS[mask[a]]
        return (
            (i + scale * _sig(at(a, 0, j, i)) - (scale - 1) / 2) / grid,
            (j + scale * _sig(at(a, 1, j, i)) - (scale - 1) / 2) / grid,
            math.exp(at(a, 2, j, i)) * aw / _SIZE,
            math.exp(at(a, 3, j, i)) * ah / _SIZE,
        )

    truths = [
        (((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), cls)
        for (x1, y1, x2, y2), cls in (([v / _SIZE for v in g], c) for g, c in gts)
    ]
    for j in range(grid):
        for i in range(grid):
            for a in range(3):
                best = max(
                    (_iou(_corners(box(a, j, i)), _corners(t)) for t, _ in truths), default=0
                )
                named = any(_sig(at(a, 5 + k, j, i)) > 0.25 for k in range(_C))
                ignored = best > 0.7 and named
                delta[a, 4, j, i] = 0.0 if ignored else -_sig(at(a, 4, j, i))

    for truth, cls in truths:
        shape = [
            _iou(_corners((0, 0, truth[2], truth[3])), _corners((0, 0, pw / _SIZE, ph / _SIZE)))
            for pw, ph in _PRIORS
        ]
        best_n = shape.index(max(shape))
        i, j = int(truth[0] * grid), int(truth[1] * grid)
        for n in [best_n] + [m for m in range(9) if m != best_n and shape[m] > 0.213]:
            if n not in mask:
                continue
            a = mask.index(n)
            d = _dx_box_iou(box(a, j, i), truth)
            d[2] *= math.exp(at(a, 2, j, i))
            d[3] *= math.exp(at(a, 3, j, i))
            for k in range(4):
                clipped = max(-5.0, min(5.0, d[k] * 0.07))
                delta[a, k, j, i] = delta.get((a, k, j, i), 0.0) + clipped
            delta[a, 4, j, i] = 1 - _sig(at(a, 4, j, i))
            if delta.get((a, 5 + cls, j, i)):
                delta[a, 5 + cls, j, i] = 1 - _sig(at(a, 5 + cls, j, i))
            else:
                for k in range(_C):
                    delta[a, 5 + k, j, i] = (k == cls) - _sig(at(a, 5 + k, j, i))

    # averages_yolo_deltas
    for j in range(grid):
        for i in range(grid):
            for a in range(3):
                named = sum(delta.get((a, 5 + k, j, i), 0.0) > 0 for k in range(_C))
                if delta[a, 4, j, i] != 0 and named:
                    for k in range(4):
                        delta[a, k, j, i] /= named
    return delta


def _raws(batch: int, seed: int) -> list[Tensor]:
    lucid.manual_seed(seed)
    return [lucid.randn(batch, 3 * (5 + _C), _SIZE // s, _SIZE // s) * 0.4 for s in _STRIDES]


def _targets(*images: list[tuple[Box, int]]) -> list[dict[str, Tensor]]:
    return [
        {
            "boxes": lucid.tensor([list(b) for b, _ in gts]).reshape(len(gts), 4),
            "labels": lucid.tensor([c for _, c in gts], dtype=lucid.int64),
        }
        for gts in images
    ]


def _grads(raws: list[Tensor], targets: list[dict], cfg: object = _CFG) -> list[Tensor]:
    leaves = [r.detach().requires_grad_(True) for r in raws]
    loss = _yolov3_loss if isinstance(cfg, YOLOV3Config) else _yolov4_loss
    loss(leaves, targets, cfg).backward()
    return [leaf.grad for leaf in leaves]


# A 40x28 object is prior 2 exactly (shape IoU 1); priors 1, 3 and 4 are above
# 0.213 and prior 0 (0.171) below it.
_OBJECT: Box = (6.0, 20.0, 46.0, 48.0)
_OTHER: Box = (40.0, 2.0, 62.0, 40.0)


def test_v4_gradient_is_minus_the_darknet_delta() -> None:
    raws = _raws(2, 0)
    # Plant the GT itself on two anchors that are not its positives: prior 0
    # names a class (ignored), prior 5 names none (stays background).
    p3, p4 = raws[2], raws[1]
    for head, anchor, row, col, prior, logit in ((p3, 0, 4, 3, 0, 3.0), (p4, 2, 2, 1, 5, -9.0)):
        stride = _SIZE // int(head.shape[2])
        scale = _SCALE[stride]
        base = anchor * (5 + _C)
        for k, centre, cell in ((0, 26.0, col), (1, 34.0, row)):
            s = (centre / stride - cell + (scale - 1) / 2) / scale
            head[0, base + k, row, col] = math.log(s / (1 - s))
        head[0, base + 2, row, col] = math.log(40.0 / _PRIORS[prior][0])
        head[0, base + 3, row, col] = math.log(28.0 / _PRIORS[prior][1])
        head[0, base + 5 : base + 5 + _C, row, col] = logit

    images = [
        # One object twice under two classes (shares divide by 2), once more
        # under the first class (adds), and a second object elsewhere.
        [(_OBJECT, 0), (_OBJECT, 1), (_OBJECT, 0), (_OTHER, 2)],
        [(_OTHER, 1)],
    ]
    grads = _grads(raws, _targets(*images))
    for head, (raw, grad) in enumerate(zip(raws, grads, strict=True)):
        for b, gts in enumerate(images):
            want = _darknet_deltas(head, raw[b].tolist(), gts)
            got = grad[b].tolist()
            for a in range(3):
                for k in range(5 + _C):
                    plane = got[a * (5 + _C) + k]
                    for j, row in enumerate(plane):
                        for i, value in enumerate(row):
                            expect = -want.get((a, k, j, i), 0.0) / len(images)
                            assert value == pytest.approx(expect, abs=2e-5), (head, b, a, k, j, i)


def test_v4_assigns_from_all_nine_priors_above_the_threshold() -> None:
    raws = [lucid.zeros_like(r) for r in _raws(1, 0)]
    grads = _grads(raws, _targets([(_OBJECT, 0)]))
    positives = set()
    for head, grad in enumerate(grads):
        for a in range(3):
            # Objectness gradient is sigmoid - target: negative on a positive.
            if float(grad[0, a * (5 + _C) + 4].min().item()) < 0:
                positives.add(_MASKS[head][a])
    assert positives == {1, 2, 3, 4}


@pytest.mark.parametrize("cfg", [_CFG, YOLOV3Config(num_classes=_C)], ids=["v4", "v3"])
def test_box_gradient_of_an_object_ignores_the_other_objects(cfg: object) -> None:
    raws = _raws(1, 3)
    alone = _grads(raws, _targets([(_OBJECT, 0)]), cfg)
    joined = _grads(raws, _targets([(_OBJECT, 0), (_OTHER, 2)]), cfg)
    seen = 0
    for one, two in zip(alone, joined, strict=True):
        for a in range(3):
            base = a * (5 + _C)
            box = one[0, base : base + 4]
            owned = (box != 0).to(box.dtype)
            seen += int(owned.sum().item())
            assert lucid.allclose(two[0, base : base + 4] * owned, box, atol=1e-6)
    assert seen >= 4


def test_v4_box_gradient_carries_iou_normalizer_and_max_delta() -> None:
    raws = [lucid.zeros_like(r) for r in _raws(1, 0)]
    # A sub-pixel object next to a sub-pixel prediction: the centre deltas go
    # as 1 / size, far past max_delta.
    tiny: Box = (28.3, 28.3, 28.5, 28.5)
    raws[2][0, 2] = math.log(0.4 / _PRIORS[0][0])
    raws[2][0, 3] = math.log(0.4 / _PRIORS[0][1])
    grads = _grads(raws, _targets([(tiny, 0)]))
    want = _darknet_deltas(2, raws[2][0].tolist(), [(tiny, 0)])
    col = row = 3
    for k in range(4):
        assert float(grads[2][0, k, row, col].item()) == pytest.approx(
            -want[0, k, row, col], rel=1e-5
        )
    assert max(abs(want[0, k, row, col]) for k in range(4)) == 5.0

    pred = lucid.tensor([[0.5, 0.5, 0.4, 0.3]])
    truth = lucid.tensor([[0.53, 0.48, 0.2, 0.15]])
    leaf = pred.detach().requires_grad_(True)

    def corners(b: Tensor) -> Tensor:
        return lucid.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], dim=1)

    _ciou_loss(corners(leaf), corners(truth)).backward()
    # With the object inside the prediction the enclosing box does not move
    # with the centre, and darknet's centre rows are the exact descent of CIoU.
    assert lucid.allclose(_ciou_delta(pred, truth)[:, :2], -leaf.grad[:, :2], atol=1e-5)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.float32])
def test_v4_box_gradient_stays_finite_on_extreme_logits(dtype: lucid.dtype) -> None:
    raws = [(r * 40.0).to(dtype) for r in _raws(1, 5)]
    for grad in _grads(raws, _targets([(_OBJECT, 0)])):
        assert grad.dtype is dtype
        assert bool(grad.isfinite().all().item())


@pytest.mark.parametrize("cfg", [_CFG, YOLOV3Config(num_classes=_C)], ids=["v4", "v3"])
def test_half_heads_sum_a_large_batch_without_overflow(cfg: object) -> None:
    # 252 anchors of background loss 8 are about 2000 an image: the batch sum
    # passes float16's 65504 although the loss itself is far below it.
    batch = 40
    raws = [lucid.full_like(r, 8.0) for r in _raws(batch, 0)]
    targets = _targets(*[[(_OBJECT, 0)]] * batch)
    loss = _yolov4_loss if isinstance(cfg, YOLOV4Config) else _yolov3_loss
    exact = loss(raws, targets, cfg)
    half = loss([r.to(lucid.float16) for r in raws], targets, cfg)
    assert half.dtype is lucid.float16
    assert float(exact.item()) * batch > 65504.0
    assert float(half.item()) == pytest.approx(float(exact.item()), rel=5e-3)


_PRIORS_V3 = YOLOV3Config().anchors


def _darknet_v3_deltas(
    head: int, raw: list, gts: list[tuple[Box, int]]
) -> dict[tuple[int, int, int, int], float]:
    """``yolo_layer.c`` of pjreddie/darknet (777b098232) under ``yolov3.cfg``.

    Deltas are assigned, so the last GT of a prior and cell owns the box;
    ``delta_yolo_class`` only raises a class on a cell already claimed.  The
    ignore threshold is the paper's 0.5.
    """
    stride, mask = _STRIDES[head], _MASKS[head]
    grid = _SIZE // stride
    delta: dict[tuple[int, int, int, int], float] = {}

    def at(a: int, k: int, j: int, i: int) -> float:
        return raw[a * (5 + _C) + k][j][i]

    truths = [
        (((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), cls)
        for (x1, y1, x2, y2), cls in (([v / _SIZE for v in g], c) for g, c in gts)
    ]
    for j in range(grid):
        for i in range(grid):
            for a in range(3):
                aw, ah = _PRIORS_V3[mask[a]]
                box = (
                    (i + _sig(at(a, 0, j, i))) / grid,
                    (j + _sig(at(a, 1, j, i))) / grid,
                    math.exp(at(a, 2, j, i)) * aw / _SIZE,
                    math.exp(at(a, 3, j, i)) * ah / _SIZE,
                )
                best = max(_iou(_corners(box), _corners(t)) for t, _ in truths)
                delta[a, 4, j, i] = 0.0 if best > 0.5 else -_sig(at(a, 4, j, i))

    for truth, cls in truths:
        shape = [
            _iou(_corners((0, 0, truth[2], truth[3])), _corners((0, 0, pw / _SIZE, ph / _SIZE)))
            for pw, ph in _PRIORS_V3
        ]
        best_n = shape.index(max(shape))
        if best_n not in mask:
            continue
        a = mask.index(best_n)
        i, j = int(truth[0] * grid), int(truth[1] * grid)
        pw, ph = _PRIORS_V3[best_n]
        size = 2 - truth[2] * truth[3]
        target = (
            truth[0] * grid - i,
            truth[1] * grid - j,
            math.log(truth[2] * _SIZE / pw),
            math.log(truth[3] * _SIZE / ph),
        )
        for k in range(4):
            now = at(a, k, j, i)
            delta[a, k, j, i] = size * (target[k] - (_sig(now) if k < 2 else now))
        delta[a, 4, j, i] = 1 - _sig(at(a, 4, j, i))
        if delta.get((a, 5, j, i)):
            delta[a, 5 + cls, j, i] = 1 - _sig(at(a, 5 + cls, j, i))
        else:
            for k in range(_C):
                delta[a, 5 + k, j, i] = (k == cls) - _sig(at(a, 5 + k, j, i))
    return delta


def test_v3_gradient_is_minus_the_darknet_delta() -> None:
    cfg = YOLOV3Config(num_classes=_C)
    raws = _raws(2, 7)
    images = [
        # Two objects of different sizes on one prior and cell, under two
        # classes, and a second object elsewhere.
        [(_OBJECT, 0), ((7.0, 21.0, 45.0, 47.0), 1), (_OTHER, 2)],
        [(_OTHER, 1)],
    ]
    grads = _grads(raws, _targets(*images), cfg)
    for head, (raw, grad) in enumerate(zip(raws, grads, strict=True)):
        for b, gts in enumerate(images):
            want = _darknet_v3_deltas(head, raw[b].tolist(), gts)
            got = grad[b].tolist()
            for a in range(3):
                for k in range(5 + _C):
                    for j, row in enumerate(got[a * (5 + _C) + k]):
                        for i, value in enumerate(row):
                            expect = -want.get((a, k, j, i), 0.0) / len(images)
                            assert value == pytest.approx(expect, abs=2e-5), (head, b, a, k, j, i)


def test_v3_lambdas_weigh_the_box_and_background_terms() -> None:
    raws = _raws(1, 11)
    targets = _targets([(_OBJECT, 0)])
    plain = _grads(raws, targets, YOLOV3Config(num_classes=_C))
    weighted = _grads(raws, targets, YOLOV3Config(num_classes=_C, lambda_coord=3, lambda_noobj=2))
    for one, two in zip(plain, weighted, strict=True):
        for a in range(3):
            base = a * (5 + _C)
            box = one[0, base : base + 4]
            assert lucid.allclose(two[0, base : base + 4], box * 3.0, atol=1e-6)
            # A positive's objectness gradient is negative and keeps weight 1.
            obj = one[0, base + 4]
            want = lucid.where(obj > 0, obj * 2.0, obj)
            assert lucid.allclose(two[0, base + 4], want, atol=1e-6)
            assert lucid.allclose(two[0, base + 5 :][:_C], one[0, base + 5 :][:_C])


@pytest.mark.parametrize("config", [YOLOV2Config, YOLOV3Config])
def test_a_saved_config_with_the_old_loss_weights_warns_and_keeps_them(config: type) -> None:
    saved = config(num_classes=_C, lambda_coord=5.0, lambda_noobj=0.5).to_dict()
    with pytest.warns(UserWarning, match=r"lambda_coord=1\.0, lambda_noobj=1\.0"):
        loaded = config.from_dict(saved)
    assert (loaded.lambda_coord, loaded.lambda_noobj) == (5.0, 0.5)


@pytest.mark.parametrize("config", [YOLOV2Config, YOLOV3Config])
@pytest.mark.parametrize("weights", [(1.0, 1.0), (5.0, 1.0), (1.0, 0.5), None])
def test_other_saved_loss_weights_load_silently(
    config: type, weights: tuple[float, float] | None
) -> None:
    saved = config(num_classes=_C).to_dict()
    if weights is None:
        del saved["lambda_coord"], saved["lambda_noobj"]
    else:
        saved["lambda_coord"], saved["lambda_noobj"] = weights
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config.from_dict(saved)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.float32])
def test_centre_term_is_exact_in_half_and_zero_off_the_positives(dtype: lucid.dtype) -> None:
    inf = float("inf")
    logit = lucid.tensor([0.4, inf, -inf, inf], dtype=dtype).requires_grad_(True)
    target = lucid.tensor([0.25, 0.0, 0.0, 0.25], dtype=dtype)
    weight = lucid.tensor([2.0, 0.0, 0.0, 1.0], dtype=dtype)
    value = _centre_term(logit, target, weight)
    assert value.dtype is lucid.float32
    assert value.tolist()[1:3] == [0.0, 0.0]
    stored = float(lucid.tensor([0.4], dtype=dtype).item())
    assert float(value[0].item()) == pytest.approx((_sig(stored) - 0.25) ** 2, rel=1e-6)
    assert value[3].item() == pytest.approx(0.5 * 0.75**2)
    value.sum().backward()
    assert bool(logit.grad.isfinite().all().item())
    assert logit.grad.tolist()[1:3] == [0.0, 0.0]
    assert float(logit.grad[0].item()) == pytest.approx(2.0 * (_sig(stored) - 0.25), rel=1e-3)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.float32])
def test_v3_loss_ignores_infinite_box_logits_off_the_positives(dtype: lucid.dtype) -> None:
    cfg = YOLOV3Config(num_classes=_C)
    raws = [r.to(dtype) for r in _raws(1, 13)]
    targets = _targets([(_OBJECT, 0)])
    want = float(_yolov3_loss(raws, targets, cfg).item())
    for channel in (0, 1, 2, 3):
        # No positive lives in the last cell of the coarsest head.
        raws[0][0, channel, 1, 1] = float("inf") if channel < 2 else float("-inf")
    assert float(_yolov3_loss(raws, targets, cfg).item()) == pytest.approx(want, rel=2e-2)
