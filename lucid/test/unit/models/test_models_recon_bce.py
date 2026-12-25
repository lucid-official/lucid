"""The BCE reconstruction term of VAE and VQ-VAE at confident logits (LCD-1225)."""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.models import VAEConfig, VAEForImageGeneration, VQVAEConfig, VQVAEForImageGeneration


def _vae() -> nn.Module:
    return VAEForImageGeneration(
        VAEConfig(
            sample_size=8,
            in_channels=1,
            out_channels=1,
            latent_dim=4,
            down_block_channels=(4,),
            recon_loss="bce",
        )
    )


def _vqvae() -> nn.Module:
    return VQVAEForImageGeneration(
        VQVAEConfig(
            sample_size=8,
            in_channels=1,
            out_channels=1,
            hidden_channels=4,
            num_residual_layers=1,
            num_downsample_layers=1,
            num_embeddings=4,
            embedding_dim=4,
            recon_loss="bce",
        )
    )


def _inner(model: nn.Module) -> nn.Module:
    return getattr(model, "vae" if hasattr(model, "vae") else "vqvae")


@pytest.mark.parametrize("build", [_vae, _vqvae], ids=["vae", "vqvae"])
@pytest.mark.parametrize(
    ("dtype", "device"), [("float16", "metal"), ("float32", "cpu"), ("float64", "cpu")]
)
@pytest.mark.parametrize("confident", ["wrong", "right"])
def test_bce_recon_loss_and_gradient_at_confident_logits(
    build: Callable[[], nn.Module], dtype: str, device: str, confident: str
) -> None:
    lucid_dtype = getattr(lucid, dtype)
    model = build().to(device=device, dtype=lucid_dtype)
    x = lucid.zeros((1, 1, 8, 8), device=device, dtype=lucid_dtype)
    x[:, :, ::2] = 1.0
    sign = x * 2.0 - 1.0
    if confident == "wrong":
        sign = -sign
    logits = (sign * 30.0).detach()
    logits.requires_grad_(True)

    def decode(_: Tensor) -> Tensor:
        return logits

    setattr(_inner(model), "decode", decode)
    out = model(x)
    out.recon_loss.backward()

    pixels = 64.0
    expected = 30.0 * pixels if confident == "wrong" else 0.0
    assert out.recon_loss.item() == pytest.approx(expected, abs=1e-3)
    grad = logits.grad
    assert grad is not None
    exact = (1.0 - 2.0 * x) if confident == "wrong" else x * 0.0
    assert float((grad - exact).abs().max().item()) < 1e-6
