"""An epsilon float16 rounds to zero must not turn a finite answer into nan (LCD-1205)."""

import math

import pytest

import lucid
import lucid.amp
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.models import create_model
from lucid.models._utils._generative import discretized_gaussian_log_likelihood
from lucid.models.generative.flow_matching._model import _path_coefficients
from lucid.models.vision.yolo._v4 import _ciou_loss
from lucid.test._fixtures.devices import metal_available

DEVICES = ["cpu", "metal"] if metal_available() else ["cpu"]
HALF = lucid.float16


def _half(data: object, device: str, *, grad: bool = False) -> lucid.Tensor:
    out = lucid.tensor(data, dtype=HALF, device=device)
    out.requires_grad = grad
    return out


def _finite(x: lucid.Tensor) -> bool:
    return bool(lucid.isfinite(x).all().item())


@pytest.mark.parametrize("device", DEVICES)
class TestVectorQuantizer:
    def test_perplexity_with_unused_codes(self, device: str) -> None:
        lucid.manual_seed(0)
        layer = nn.VectorQuantizer(16, 4).to(device).half()
        out = layer(lucid.randn(8, 4, device=device).half())
        assert out.perplexity.dtype is HALF
        used = len(set(out.indices.tolist()))
        assert used < 16
        assert _finite(out.perplexity)
        assert 1.0 <= out.perplexity.item() <= used + 1e-2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [1, None])
def test_a_zero_vector_normalises_to_zero(device: str, dim: int | None) -> None:
    # 1e-12 and 1e-8 are zero in float16; ``max(norm, eps)`` is still positive.
    zero = _half([[0.0, 0.0, 0.0]], device)
    assert F.normalize(zero, dim=dim).tolist() == [[0.0, 0.0, 0.0]]
    assert F.cosine_similarity(zero, zero).tolist() == [0.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [1, None])
def test_the_smallest_vector_still_normalises_to_one(device: str, dim: int | None) -> None:
    tiny = _half([[2.0**-24, 0.0, 0.0]], device)
    assert F.normalize(tiny, p=1.0, dim=dim).tolist() == [[1.0, 0.0, 0.0]]


@pytest.mark.parametrize("device", DEVICES)
def test_an_epsilon_float16_holds_still_floors(device: str) -> None:
    zero = _half([[0.0, 0.0, 0.0]], device)
    assert F.normalize(zero, dim=1, eps=1e-4).tolist() == [[0.0, 0.0, 0.0]]


@pytest.mark.parametrize("device", DEVICES)
def test_discretized_likelihood_is_finite(device: str) -> None:
    x = _half([0.0, 1.0, -1.0], device)
    got = discretized_gaussian_log_likelihood(
        x, means=_half([5.0, -5.0, 5.0], device), log_scales=_half([-7.0] * 3, device)
    )
    assert got.dtype is HALF
    assert _finite(got)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("pred", "target"),
    [
        ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
        ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]),
        ([2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]),
    ],
    ids=["identical", "empty-prediction", "both-empty"],
)
def test_ciou_of_degenerate_boxes(device: str, pred: list[float], target: list[float]) -> None:
    boxes = _half([pred], device, grad=True)
    loss = _ciou_loss(boxes, _half([target], device))
    loss.backward()
    assert _finite(loss)
    assert boxes.grad is not None
    # An empty box's arctan(w / (h + 1e-9)) has a slope near 1e9, past float16's range.
    if pred[2] > pred[0] or pred == target:
        assert _finite(boxes.grad)


@pytest.mark.parametrize("device", DEVICES)
def test_diffusion_path_at_the_data_end(device: str) -> None:
    t = _half([1.0, 0.5], device)
    out = _path_coefficients("diffusion", t, sigma_min=1e-5, beta_min=0.1, beta_max=20.0)
    for part in out:
        assert part.dtype is HALF
        assert _finite(part)


def test_vqvae_under_metal_autocast_reports_a_finite_perplexity() -> None:
    if "metal" not in DEVICES:
        pytest.skip("metal unavailable")
    lucid.manual_seed(0)
    model = create_model(
        "vqvae_gen",
        hidden_channels=16,
        residual_hidden_channels=8,
        num_embeddings=64,
        embedding_dim=8,
    ).to("metal")
    with lucid.amp.autocast("metal"):
        out = model(lucid.randn(1, 3, 32, 32, device="metal"))
    assert math.isfinite(out.perplexity.item())
