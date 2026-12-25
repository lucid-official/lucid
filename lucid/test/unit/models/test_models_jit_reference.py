"""JiT — fixed-input reference values for the network, the loss and the sampler.

The expected values below come from running the official release (``LTH14/JiT``:
``model_jit.py`` and ``denoiser.py``) outside this repository over the same
parameters and inputs these tests build, with its device and compile calls
removed.  The float64 network values are of the release with its float32 casts
removed; the loss and sampler values are of the release as it is.

Parameters and inputs come from Python's ``math``, not the RNG, so the CPU,
Metal and the release all start from the same float32 bits (see
``test_models_drifting_reference``).
"""

import pytest

import lucid
from lucid.models.generative.jit import JiTConfig, JiTForImageGeneration
from lucid.test.unit.models.test_models_drifting_reference import (
    digest,
    fill_parameters,
    fixed_tensor,
)

_CONFIG: dict[str, object] = dict(
    sample_size=8,
    patch_size=4,
    hidden_size=32,
    depth=4,
    num_heads=4,
    bottleneck_dim=8,
    num_classes=5,
    class_dropout=0.0,
)
# name -> (in_context_len, in_context_start)
_CASES = {"no_context": (0, 0), "context_first": (3, 0), "context_mid": (3, 2)}

# name -> digests of the output, the input gradient and every parameter gradient.
_NETWORK = {
    "no_context": (
        [2.52530743929, 2.66140768457],
        [0.037914744686, -0.032067332861],
        [1.10944603759, 13.7593023313],
    ),
    "context_first": (
        [-0.916980487344, -0.708720197585],
        [-0.317670798996, 0.0715872256603],
        [-13.146388506, 8.16643503376],
    ),
    "context_mid": (
        [-0.9223933075, -0.708362458805],
        [-0.319828243085, 0.0716766935598],
        [-13.1224349404, 8.09152884432],
    ),
}
_LOSS = 426.5081482
_LOSS_GRADIENT = [-184.901221, 367.6543026]
# name -> (method, steps, guidance scale, interval, digest of the two samples).
_SAMPLER = {
    "heun_guided": ("heun", 5, 3.0, (0.1, 1.0), [-0.971595096, -1.01714896]),
    "heun_unguided": ("heun", 5, 1.0, (0.0, 1.0), [-0.914057335, -0.868828905]),
    "heun_one_step": ("heun", 1, 3.0, (0.0, 1.0), [-1.84433538, -1.22272862]),
    "heun_two_steps": ("heun", 2, 3.0, (0.0, 1.0), [-1.28334469, -1.24738198]),
    "heun_edges": ("heun", 5, 2.5, (0.2, 0.8), [-0.90860506, -0.867297874]),
    "euler_guided": ("euler", 5, 3.0, (0.2, 0.8), [-0.86821095, -0.85810567]),
}


def _model(context: int, start: int, **kwargs: object) -> JiTForImageGeneration:
    config = JiTConfig(
        **_CONFIG,  # type: ignore[arg-type]
        in_context_len=context,
        in_context_start=start,
        **kwargs,  # type: ignore[arg-type]
    )
    model = JiTForImageGeneration(config).eval()
    fill_parameters(model.jit)
    return model


def _values(tensor: lucid.Tensor) -> list[float]:
    values: list[float] = tensor.detach().to("cpu").reshape(-1).tolist()
    return values


def _two_digests(values: list[float]) -> list[float]:
    return digest(values[: len(values) // 2 * 2], 2)


def _network(case: str, device: str, dtype: lucid.dtype) -> list[list[float]]:
    model = _model(*_CASES[case]).jit.to(dtype).to(device)
    x = fixed_tensor((2, 3, 8, 8), 0.17, 0.2).to(dtype).to(device)
    x.requires_grad_(True)
    time = lucid.tensor([0.13, 0.81], device=device).to(dtype)
    labels = lucid.tensor([1, 5], device=device).long()
    out = model(x, time, labels).sample
    weight = fixed_tensor((2, 3, 8, 8), 0.29, 1.0).to(dtype).to(device)
    (out * weight).sum().backward()
    assert x.grad is not None
    gradients: list[float] = []
    for _, parameter in model.named_parameters():
        assert parameter.grad is not None
        gradients += _values(parameter.grad)
    return [_two_digests(_values(out)), _two_digests(_values(x.grad)), _two_digests(gradients)]


@pytest.mark.parametrize("case", list(_CASES))
def test_the_network_matches_the_release(case: str, device: str) -> None:
    got = _network(case, device, lucid.float32)
    for part, expected in zip(got, _NETWORK[case], strict=True):
        assert part == pytest.approx(expected, rel=2e-5, abs=2e-5)


@pytest.mark.parametrize("case", list(_CASES))
def test_the_network_matches_the_release_in_float64(case: str) -> None:
    got = _network(case, "cpu", lucid.float64)
    for part, expected in zip(got, _NETWORK[case], strict=True):
        assert part == pytest.approx(expected, rel=2e-7, abs=2e-7)


def test_the_loss_and_its_gradient_match_the_release(device: str) -> None:
    model = _model(3, 2, noise_scale=2.0).to(device)
    x = fixed_tensor((2, 3, 8, 8), 0.17, 0.2).to(device)
    noise = fixed_tensor((2, 3, 8, 8), 0.41, 0.7).to(device)
    time = lucid.tensor([0.3, 0.98], device=device)
    labels = lucid.tensor([1, 5], device=device).long()
    out = model._velocity_loss(x, labels, time, noise * 2.0)
    out.loss.backward()
    assert float(out.loss.item()) == pytest.approx(_LOSS, rel=2e-5)
    gradients: list[float] = []
    for _, parameter in model.jit.named_parameters():
        assert parameter.grad is not None
        gradients += _values(parameter.grad)
    assert _two_digests(gradients) == pytest.approx(_LOSS_GRADIENT, rel=2e-5)


@pytest.mark.parametrize("case", list(_SAMPLER))
def test_the_sampler_matches_the_release(case: str, device: str) -> None:
    method, steps, scale, interval, expected = _SAMPLER[case]
    model = _model(3, 2, noise_scale=2.0, guidance_interval=interval).to(device)
    # The release multiplies its own draw by the noise scale; ours is handed z_0.
    start = fixed_tensor((2, 3, 8, 8), 0.41, 0.7).to(device) * 2.0
    out = model.generate(
        2,
        labels=lucid.tensor([1, 3], device=device).long(),
        steps=steps,
        guidance_scale=scale,
        method=method,
        noise=start,
    )
    assert _two_digests(_values(out.samples)) == pytest.approx(expected, rel=2e-5)
