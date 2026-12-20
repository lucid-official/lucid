"""``prediction_type="v_prediction"`` is a real parameterisation, end to end (LCD-1166).

``DiffusionModelConfig.prediction_type`` listed ``"v_prediction"`` and ``DDPMModel`` already
inverted it, but ``DDPMScheduler`` refused it, so a config the model accepted could not be
sampled and the training target had no owner.  The scheduler now takes it and owns the target
(:meth:`DDPMScheduler.get_velocity`).

The checks are identities, not recorded numbers: the velocity against its closed form written
from the schedule independently of the scheduler's tables, the rotation the velocity makes with
the noisy sample, and the three parameterisations (ε, x_0, v) giving the same reverse step and
the same sampled chain when the network is an oracle for its own variable.
"""

import math

import pytest

import lucid
from lucid.models.generative import DDPMScheduler
from lucid.models.generative.ddpm import DDPMConfig, DDPMForImageGeneration

_T = 40
_BETA_START, _BETA_END = 1e-4, 0.02
_TYPES = ("epsilon", "sample", "v_prediction")


def _alpha_bar(t: int) -> float:
    """ᾱ_t of the linear schedule, from the definition, not from the scheduler."""
    prod = 1.0
    for i in range(t + 1):
        beta = _BETA_START + (_BETA_END - _BETA_START) * i / (_T - 1)
        prod *= 1.0 - beta
    return prod


def _scheduler(prediction_type: str, **kwargs: object) -> DDPMScheduler:
    return DDPMScheduler(
        _T,
        beta_start=_BETA_START,
        beta_end=_BETA_END,
        prediction_type=prediction_type,
        **kwargs,  # type: ignore[arg-type]
    )


def _flat(tensor: lucid.Tensor) -> list[float]:
    return [float(v) for v in tensor.reshape(-1).tolist()]


def _worst(a: lucid.Tensor, b: lucid.Tensor) -> float:
    return max(abs(x - y) for x, y in zip(_flat(a), _flat(b), strict=True))


def _pair(batch: int = 3) -> tuple[lucid.Tensor, lucid.Tensor]:
    lucid.manual_seed(5)
    return lucid.rand(batch, 2, 3, 3) * 2.0 - 1.0, lucid.randn(batch, 2, 3, 3)


# ---------------------------------------------------------------------------
# The scheduler's vocabulary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prediction_type", _TYPES)
def test_every_prediction_type_the_config_lists_builds_a_scheduler(prediction_type: str) -> None:
    assert _scheduler(prediction_type).prediction_type == prediction_type


def test_an_unknown_prediction_type_is_refused_and_the_message_lists_the_three() -> None:
    with pytest.raises(ValueError, match="prediction_type") as excinfo:
        DDPMScheduler(prediction_type="velocity")
    for name in _TYPES:
        assert name in str(excinfo.value)


# ---------------------------------------------------------------------------
# get_velocity: v = sqrt(ᾱ_t)·ε - sqrt(1 - ᾱ_t)·x_0
# ---------------------------------------------------------------------------


def test_the_velocity_is_the_closed_form_of_the_schedule() -> None:
    x0, eps = _pair()
    steps = [0, 17, _T - 1]
    v = _scheduler("v_prediction").get_velocity(x0, eps, lucid.tensor(steps))
    for row, t in enumerate(steps):
        ab = _alpha_bar(t)
        expected = math.sqrt(ab) * eps[row] - math.sqrt(1.0 - ab) * x0[row]
        assert _worst(v[row], expected) < 1e-5, t


def test_the_velocity_and_the_noisy_sample_rotate_the_clean_pair() -> None:
    """(x_t, v) = R(θ_t)(x_0, ε) with cos θ = sqrt(ᾱ), so both inverses are one rotation."""
    x0, eps = _pair()
    scheduler = _scheduler("v_prediction")
    steps = lucid.tensor([0, 17, _T - 1])
    x_t = scheduler.add_noise(x0, eps, steps)
    v = scheduler.get_velocity(x0, eps, steps)
    for row, t in enumerate([0, 17, _T - 1]):
        a, s = math.sqrt(_alpha_bar(t)), math.sqrt(1.0 - _alpha_bar(t))
        assert _worst(a * x_t[row] - s * v[row], x0[row]) < 1e-5, t
        assert _worst(s * x_t[row] + a * v[row], eps[row]) < 1e-5, t
        # A rotation preserves the squared norm of the pair, element by element.
        assert _worst(x_t[row] ** 2 + v[row] ** 2, x0[row] ** 2 + eps[row] ** 2) < 1e-5, t


def test_the_velocity_keeps_the_dtype_and_shape_of_the_clean_batch() -> None:
    x0, eps = _pair(batch=2)
    v = _scheduler("v_prediction").get_velocity(x0, eps, lucid.tensor([3, 30]))
    assert v.shape == x0.shape and v.dtype == x0.dtype


# ---------------------------------------------------------------------------
# step: the same reverse step whichever variable the network emits
# ---------------------------------------------------------------------------


def _oracle(prediction_type: str, x0: lucid.Tensor, eps: lucid.Tensor, t: int) -> lucid.Tensor:
    ab = _alpha_bar(t)
    if prediction_type == "epsilon":
        return eps
    if prediction_type == "sample":
        return x0
    return math.sqrt(ab) * eps - math.sqrt(1.0 - ab) * x0


@pytest.mark.parametrize("t", [_T - 1, 25, 10, 0])
def test_the_three_parameterisations_take_the_same_reverse_step(t: int) -> None:
    x0, eps = _pair(batch=2)
    x_t = _scheduler("epsilon").add_noise(x0, eps, lucid.tensor([t, t]))
    out = {}
    for name in _TYPES:
        scheduler = _scheduler(name, clip_denoised=False)
        lucid.manual_seed(11)  # the ancestral noise z is drawn inside step
        out[name] = scheduler.step(_oracle(name, x0, eps, t), t, x_t)
    assert _worst(out["epsilon"], out["v_prediction"]) < 2e-4
    assert _worst(out["epsilon"], out["sample"]) < 2e-4


def test_the_last_step_of_a_velocity_chain_returns_the_clean_sample() -> None:
    """At t = 0 the posterior mean is exactly x_0 and no noise is added."""
    x0, eps = _pair(batch=2)
    scheduler = _scheduler("v_prediction", clip_denoised=False)
    x_t = scheduler.add_noise(x0, eps, lucid.tensor([0, 0]))
    out = scheduler.step(_oracle("v_prediction", x0, eps, 0), 0, x_t)
    assert _worst(out, x0) < 1e-4


@pytest.mark.parametrize("prediction_type", _TYPES)
@pytest.mark.parametrize("inference_steps", [_T, 8])
def test_an_oracle_chain_lands_on_the_clean_sample(
    prediction_type: str, inference_steps: int
) -> None:
    """Walk the whole reverse chain (full and sub-sampled) with a network that knows x_0.

    The oracle emits, at each step, the variable the type names, recomputed from the current x_t
    and the true x_0; every type must then reproduce x_0 at the end.
    """
    x0, eps = _pair(batch=2)
    scheduler = _scheduler(prediction_type, clip_denoised=False)
    scheduler.set_timesteps(inference_steps)
    lucid.manual_seed(3)
    x = scheduler.add_noise(x0, eps, lucid.tensor([_T - 1, _T - 1]))
    for t in [int(v) for v in scheduler.timesteps.tolist()]:
        ab = _alpha_bar(t)
        current_eps = (x - math.sqrt(ab) * x0) / math.sqrt(1.0 - ab)
        x = scheduler.step(_oracle(prediction_type, x0, current_eps, t), t, x)
    assert _worst(x, x0) < 2e-3


def test_clipping_applies_to_the_converted_sample_for_every_type() -> None:
    """The clip is on x_0, so an overshoot is clipped the same whichever variable carries it."""
    x0, eps = _pair(batch=2)
    t = 20
    ab = _alpha_bar(t)
    x_t = _scheduler("epsilon").add_noise(x0, eps, lucid.tensor([t, t]))
    overshoot = x0 * 50.0  # the x_0 the network "means", far outside [-1, 1]
    implied_eps = (x_t - math.sqrt(ab) * overshoot) / math.sqrt(1.0 - ab)
    emitted = {
        "epsilon": implied_eps,
        "sample": overshoot,
        "v_prediction": math.sqrt(ab) * implied_eps - math.sqrt(1.0 - ab) * overshoot,
    }
    out = {}
    for name in _TYPES:
        lucid.manual_seed(2)
        out[name] = _scheduler(name, clip_denoised=True).step(emitted[name], t, x_t)
    assert _worst(out["sample"], out["v_prediction"]) < 2e-3
    assert _worst(out["sample"], out["epsilon"]) < 2e-3


# ---------------------------------------------------------------------------
# The model: its inversion and the scheduler it builds agree, and it trains and samples
# ---------------------------------------------------------------------------


def _tiny_ddpm(prediction_type: str, *, learn_sigma: bool = False) -> DDPMForImageGeneration:
    return DDPMForImageGeneration(
        DDPMConfig(
            sample_size=8,
            out_channels=6 if learn_sigma else 3,
            base_channels=16,
            channel_mult=(1, 2),
            num_res_blocks=1,
            attention_resolutions=(),
            resnet_groups=8,
            learn_sigma=learn_sigma,
            num_train_timesteps=20,
            prediction_type=prediction_type,  # type: ignore[arg-type]
        )
    )


def test_the_model_inverts_the_velocity_the_scheduler_builds() -> None:
    """``get_velocity`` (training target) and ``_to_x_start`` (the bound) are one rotation."""
    model = _tiny_ddpm("v_prediction", learn_sigma=True)  # the inversion needs the bound's tables
    scheduler = model.make_scheduler()
    assert scheduler.prediction_type == "v_prediction"
    x0, eps = _pair(batch=2)
    t = lucid.tensor([3, 15])
    x_t = scheduler.add_noise(x0, eps, t)
    v = scheduler.get_velocity(x0, eps, t)
    assert _worst(model._to_x_start(v, x_t, t), x0) < 1e-4


@pytest.mark.parametrize("learn_sigma", [False, True])
def test_a_velocity_model_trains_and_samples(learn_sigma: bool) -> None:
    import lucid.optim as optim

    lucid.manual_seed(0)
    model = _tiny_ddpm("v_prediction", learn_sigma=learn_sigma)
    scheduler = model.make_scheduler()
    x0 = lucid.rand(2, 3, 8, 8) * 2.0 - 1.0
    eps = lucid.randn(2, 3, 8, 8)
    t = lucid.randint(0, 20, (2,))
    out = model(
        scheduler.add_noise(x0, eps, t), t, target=scheduler.get_velocity(x0, eps, t), x_start=x0
    )
    assert out.loss is not None and bool(out.loss.isfinite().item())
    optimizer = optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    optimizer.zero_grad()
    out.loss.backward()
    optimizer.step()

    model.eval()
    sampled = model.generate(scheduler, n_samples=2, num_inference_steps=4)
    assert tuple(sampled.samples.shape) == (2, 3, 8, 8)
    assert bool(sampled.samples.isfinite().all().item())
