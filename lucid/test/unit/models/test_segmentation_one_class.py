"""A per-pixel head with one channel is a binary mask head (LCD-1241).

Cross-entropy over one class is always zero, so ``num_classes=1`` gave a
constant loss for all-zero targets and ``IndexError`` for ones.
"""

import math

import pytest

import lucid
from lucid.models import create_model
from lucid.models._utils._segmentation import pixel_cross_entropy

_TINY = {
    "fcn_resnet50": {"classifier_hidden_channels": 8, "aux_hidden_channels": 4},
    "unet": {"base_channels": 4, "depth": 2, "in_channels": 3},
    "attention_unet": {"base_channels": 4, "depth": 2, "in_channels": 3},
}


def _build(factory: str, **overrides: object) -> lucid.nn.Module:
    lucid.manual_seed(0)
    return create_model(factory, num_classes=1, **_TINY[factory], **overrides).train()


@pytest.mark.parametrize("factory", _TINY)
@pytest.mark.parametrize("value", [0, 1])
def test_one_channel_model_trains(factory: str, value: int) -> None:
    model = _build(factory)
    x = lucid.randn(2, 3, 32, 32)
    out = model(x, targets=lucid.full((2, 32, 32), value).long())
    assert out.logits.shape == (2, 1, 32, 32)
    assert out.loss is not None
    assert out.loss.item() > 0.0
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert sum(float(g.abs().sum().item()) for g in grads) > 0.0


@pytest.mark.parametrize("factory", _TINY)
def test_a_target_outside_the_mask_values_is_refused(factory: str) -> None:
    model = _build(factory)
    targets = lucid.full((1, 32, 32), 2).long()
    with pytest.raises(IndexError):
        model(lucid.randn(1, 3, 32, 32), targets=targets)


def _bce(z: float, y: int) -> float:
    return math.log1p(math.exp(-z)) if y else math.log1p(math.exp(z))


def test_one_channel_loss_is_the_mean_binary_cross_entropy_of_kept_pixels() -> None:
    logits = lucid.tensor([[[[0.3, -1.2], [2.0, 0.7]]]])
    targets = lucid.tensor([[[1, 0], [255, 1]]]).long()
    want = (_bce(0.3, 1) + _bce(-1.2, 0) + _bce(0.7, 1)) / 3
    assert pixel_cross_entropy(logits, targets, 255).item() == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.float32])
def test_one_channel_mean_does_not_overflow_in_half(dtype: lucid.dtype) -> None:
    # 20000 pixels of loss 8 sum to 160000, past float16's 65504.
    logits = lucid.full((2, 1, 100, 100), 8.0, dtype=dtype)
    loss = pixel_cross_entropy(logits, lucid.zeros((2, 100, 100), dtype=lucid.int64))
    assert loss.dtype is dtype
    assert loss.item() == pytest.approx(_bce(8.0, 0), rel=1e-3)


def test_more_channels_is_cross_entropy_bit_for_bit() -> None:
    lucid.manual_seed(0)
    logits = lucid.randn(2, 3, 4, 4)
    targets = lucid.randint(0, 3, (2, 4, 4))
    want = lucid.nn.functional.cross_entropy(logits, targets, ignore_index=255)
    assert pixel_cross_entropy(logits, targets, 255).item() == want.item()


def test_volumetric_one_channel_model_trains() -> None:
    lucid.manual_seed(0)
    model = create_model("unet", num_classes=1, dim=3, in_channels=1, base_channels=4, depth=1)
    out = model(lucid.randn(1, 1, 8, 8, 8), targets=lucid.ones((1, 8, 8, 8)).long())
    assert out.loss is not None
    assert out.loss.item() > 0.0


@pytest.mark.parametrize("shape", [(1, 1, 4, 4), (1, 3, 3), (4, 4), (2, 4, 4)])
def test_a_wrong_target_shape_is_reported_for_the_one_channel_logits(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"\(1, 4, 4\) for logits of shape \(1, 1, 4, 4\)"):
        pixel_cross_entropy(lucid.zeros(1, 1, 4, 4), lucid.zeros(shape, dtype=lucid.int64))
