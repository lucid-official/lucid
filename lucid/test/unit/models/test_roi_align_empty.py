"""RoI pooling of no boxes keeps a gradient path to the features (LCD-1337).

As the reference's: ``(0, C, out, out)`` crops computed from every level, whose backward gives
each a zero gradient.  A loss on a proposal-less image then still reaches the backbone.
"""

import pytest

import lucid
from lucid.models._utils._detection import multiscale_roi_align, roi_align


@pytest.mark.parametrize("levels", [1, 3])
def test_no_boxes_give_a_zero_gradient_to_every_level(levels: int) -> None:
    features = [lucid.randn(2, 4, 16 >> i, 16 >> i, requires_grad=True) for i in range(levels)]
    boxes = [lucid.zeros((0, 4)), lucid.zeros((0, 4))]
    scales = [0.25 / 2**i for i in range(levels)]
    crops = multiscale_roi_align(features, boxes, 7, scales, 2)
    assert crops.shape == (0, 4, 7, 7) and crops.requires_grad
    crops.sum().backward()
    for feature in features:
        assert feature.grad is not None
        assert lucid.equal(feature.grad, lucid.zeros_like(feature))


def test_roi_align_of_no_boxes_has_the_path_too() -> None:
    feature = lucid.randn(1, 3, 8, 8, requires_grad=True)
    crops = roi_align(feature, [lucid.zeros((0, 4))], (2, 5))
    assert crops.shape == (0, 3, 2, 5)
    crops.sum().backward()
    assert feature.grad is not None and lucid.equal(feature.grad, lucid.zeros_like(feature))
