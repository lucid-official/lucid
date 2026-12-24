"""The continuous-flow families run the ODE solver their config names (LCD-1168, LCD-1173).

A misspelt or adaptive ``solver`` used to sample with Euler under ``steps=``, and Rectified Flow
read no ``solver`` there at all.  A fixed-step one without ``steps=`` crossed the whole flow in
one step.  The invariant: a solve runs the method asked for, over a step count it was given, or
raises.  ``dopri5``, the configs' default, stands for Euler under a step budget.
"""

import math
from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid import diffeq
from lucid.models import (
    FlowMatchingConfig,
    FlowMatchingModel,
    NeuralODEConfig,
    NeuralODEForImageGeneration,
    NeuralODEModel,
    RectifiedFlowConfig,
    RectifiedFlowModel,
)
from lucid.models._utils._generative import solver_grid

_FIXED = (
    "euler",
    "midpoint",
    "heun2",
    "heun3",
    "rk4",
    "rk4_classic",
    "implicit_euler",
    "implicit_midpoint",
    "trapezoid",
    "radauIIA3",
    "radauIIA5",
    "gl4",
    "gl6",
    "sdirk2",
    "trbdf2",
    "explicit_adams",
    "implicit_adams",
    "fixed_adams",
)
_ADAPTIVE = ("dopri8", "tsit5", "bosh3", "fehlberg2", "adaptive_heun")
_STEPS = 6

_Flow = FlowMatchingModel | RectifiedFlowModel
_FAMILIES: dict[str, tuple[type, type]] = {
    "flow_matching": (FlowMatchingConfig, FlowMatchingModel),
    "rectified_flow": (RectifiedFlowConfig, RectifiedFlowModel),
}


def _build(family: str, **overrides: object) -> _Flow:
    """A tiny model with a field that is visibly non-zero, the same for every solver."""
    config_class, model_class = _FAMILIES[family]
    lucid.manual_seed(0)
    model = model_class(
        config_class(
            sample_size=4,
            base_channels=8,
            channel_mult=(1,),
            num_res_blocks=1,
            attention_resolutions=(),
            resnet_groups=2,
            **overrides,
        )
    ).eval()
    nn.init.normal_(model.field.conv_out.weight, std=0.3)
    return model


def _noise() -> lucid.Tensor:
    lucid.manual_seed(1)
    return lucid.randn((1, 3, 4, 4))


def _reference(model: _Flow, method: str) -> lucid.Tensor:
    """The fixed-step solve written directly against ``lucid.diffeq.odeint``."""
    grid = [i / _STEPS for i in range(_STEPS + 1)]
    flat = _noise().reshape(1, -1)
    velocity: Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor] = model.dynamics.velocity
    if isinstance(model, RectifiedFlowModel):
        # The paper's clock: steps of 1/N, the field read on [time_eps, 1].
        eps = model.config.time_eps

        def velocity(s: lucid.Tensor, x: lucid.Tensor) -> lucid.Tensor:
            return model.dynamics.velocity(s * (1.0 - eps) + eps, x)

    with lucid.no_grad():
        path = diffeq.odeint(velocity, flat, grid, method=method)
    return path[-1].reshape(1, 3, 4, 4)


def _close(a: lucid.Tensor, b: lucid.Tensor) -> bool:
    return bool(lucid.allclose(a, b, rtol=0.0, atol=2e-6))


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("solver", _FIXED)
def test_a_fixed_step_solver_is_the_one_that_runs(family: str, solver: str) -> None:
    model = _build(family, solver=solver)
    sample = model.sample(noise=_noise(), steps=_STEPS)
    assert _close(sample, _reference(model, solver))


@pytest.mark.parametrize("family", _FAMILIES)
def test_the_solvers_can_be_told_apart(family: str) -> None:
    """The guard on the guard: these samples differ by more than the tolerance above."""
    model = _build(family)
    euler, rk4 = _reference(model, "euler"), _reference(model, "rk4")
    assert float((euler - rk4).abs().max().item()) > 1e-4


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("spelling", ["RK4", "rk-4", "Rk_4"])
def test_a_spelling_of_a_name_is_the_same_solver(family: str, spelling: str) -> None:
    ours = _build(family, solver=spelling).sample(noise=_noise(), steps=_STEPS)
    named = _build(family, solver="rk4").sample(noise=_noise(), steps=_STEPS)
    assert _close(ours, named)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("solver", _ADAPTIVE)
def test_an_adaptive_solver_is_refused_under_a_step_budget(family: str, solver: str) -> None:
    model = _build(family, solver=solver)
    with pytest.raises(ValueError, match="fixed-step methods are: .*euler.*rk4"):
        model.sample(noise=_noise(), steps=_STEPS)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("default", [{}, {"solver": "dopri5"}, {"solver": "DOPRI5"}], ids=str)
def test_the_default_solver_is_euler_under_a_step_budget(
    family: str, default: dict[str, object]
) -> None:
    model = _build(family, **default)
    sample = model.sample(noise=_noise(), steps=_STEPS)
    assert model.nfe == _STEPS
    assert _close(sample, _reference(model, "euler"))


def test_the_default_rectified_samples_are_the_hand_written_euler_loop() -> None:
    """Bit for bit what ``steps=`` gave before the config's solver was read."""
    model = _build("rectified_flow")
    eps = model.config.time_eps
    x = _noise().reshape(1, -1)
    with lucid.no_grad():
        for i in range(_STEPS):
            t = lucid.tensor(i / _STEPS * (1.0 - eps) + eps, dtype=x.dtype, device=x.device)
            x = x + model.dynamics.velocity(t, x) * (1.0 / _STEPS)
    sample = model.sample(noise=_noise(), steps=_STEPS)
    assert sample.reshape(1, -1).tolist() == x.tolist()


@pytest.mark.parametrize("config_class", [FlowMatchingConfig, NeuralODEConfig, RectifiedFlowConfig])
@pytest.mark.parametrize("solver", ["rk44", "", "scipy_solver"])
def test_a_config_refuses_a_name_no_solver_has(config_class: type, solver: str) -> None:
    with pytest.raises(ValueError, match=f"{config_class.__name__}: solver: unknown method"):
        config_class(solver=solver)


@pytest.mark.parametrize("config_class", [FlowMatchingConfig, NeuralODEConfig, RectifiedFlowConfig])
def test_a_config_refuses_a_solver_that_is_not_a_name(config_class: type) -> None:
    with pytest.raises(TypeError, match="method must be a str"):
        config_class(solver=4)


# ── a fixed-step solver needs a step count (LCD-1173) ────────────────────────

_STAGES = {"euler": 1, "midpoint": 2, "heun3": 3, "rk4": 4}


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("solver", _FIXED)
def test_a_fixed_step_solver_without_steps_is_refused(family: str, solver: str) -> None:
    model = _build(family, solver=solver)
    with pytest.raises(ValueError, match="pass steps="):
        model.sample(noise=_noise())
    with pytest.raises(ValueError, match="pass steps="):
        model.log_prob(_noise())
    assert model.nfe == 0


@pytest.mark.parametrize("family", _FAMILIES)
def test_one_step_is_still_there_to_ask_for(family: str) -> None:
    model = _build(family, solver="euler")
    model.sample(noise=_noise(), steps=1)
    assert model.nfe == 1


@pytest.mark.parametrize("family", _FAMILIES)
def test_the_adaptive_default_needs_no_steps(family: str) -> None:
    model = _build(family)
    with lucid.no_grad():
        path = diffeq.odeint(
            model.dynamics.velocity,
            _noise().reshape(1, -1),
            [getattr(model.config, "time_eps", 0.0) if family == "rectified_flow" else 0.0, 1.0],
            rtol=model.config.rtol,
            atol=model.config.atol,
        )
    assert model.sample(noise=_noise()).reshape(1, -1).tolist() == path[-1].tolist()


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("solver", _STAGES)
def test_likelihood_spends_steps_times_stages(family: str, solver: str) -> None:
    model = _build(family, solver=solver)
    lucid.manual_seed(2)
    log_p = model.log_prob(_noise(), steps=_STEPS)
    assert model.nfe == _STEPS * _STAGES[solver]
    lucid.manual_seed(2)
    bits = model.bits_per_dim(_noise(), steps=_STEPS)
    assert _close(bits, -log_p / (model.input_dim * math.log(2.0)))


@pytest.mark.parametrize("family", _FAMILIES)
def test_likelihood_under_the_default_and_a_budget_is_euler(family: str) -> None:
    model = _build(family)
    model.log_prob(_noise(), steps=_STEPS)
    assert model.nfe == _STEPS


@pytest.mark.parametrize("steps", [1, 3, 6, 7, 10, 49])
@pytest.mark.parametrize(("t0", "t1"), [(0.1, 0.7), (0.7, 0.1)])
def test_a_grid_ends_exactly_where_it_is_told(t0: float, t1: float, steps: int) -> None:
    _, grid = solver_grid("euler", t0, t1, steps)
    assert len(grid) == steps + 1
    assert grid[0] == t0 and grid[-1] == t1
    assert grid[:-1] == [t0 + i * (t1 - t0) / steps for i in range(steps)]


def _neural_ode(**overrides: object) -> NeuralODEConfig:
    return NeuralODEConfig(
        sample_size=2, in_channels=1, out_channels=1, hidden_dim=8, num_blocks=1, **overrides
    )


@pytest.mark.parametrize("solver", _FIXED)
def test_neural_ode_refuses_a_fixed_step_solver_with_no_step_count(solver: str) -> None:
    with pytest.raises(ValueError, match="NeuralODEConfig: solver_steps: .*takes a fixed step"):
        _neural_ode(solver=solver)


@pytest.mark.parametrize("overrides", [{"solver": "tsit5", "solver_steps": 4}, {"solver_steps": 0}])
def test_neural_ode_refuses_a_step_count_no_solve_can_use(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="NeuralODEConfig: solver_steps"):
        _neural_ode(**overrides)


@pytest.mark.parametrize("use_adjoint", [True, False])
@pytest.mark.parametrize("solver", _STAGES)
def test_neural_ode_solves_take_the_configured_steps(solver: str, use_adjoint: bool) -> None:
    lucid.manual_seed(0)
    model = NeuralODEForImageGeneration(
        _neural_ode(solver=solver, solver_steps=_STEPS, use_adjoint=use_adjoint)
    )
    x = lucid.rand((3, 1, 2, 2))
    loss = model(x).loss
    assert loss is not None
    assert model.nfe == _STEPS * _STAGES[solver]
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    model.generate(n_samples=2)


def test_neural_ode_encode_is_the_fixed_step_solve() -> None:
    lucid.manual_seed(0)
    model = NeuralODEModel(_neural_ode(solver="rk4", solver_steps=_STEPS)).eval()
    x = lucid.rand((3, 1, 2, 2))
    with lucid.no_grad():
        z, log_det = model.encode(x)
        path = diffeq.odeint(
            model.dynamics,
            (x.reshape(3, -1), lucid.zeros((3,))),
            [i / _STEPS for i in range(_STEPS + 1)],
            method="rk4",
        )
    assert _close(z, path[0][-1]) and _close(log_det, path[1][-1])


def test_neural_ode_default_needs_no_steps() -> None:
    lucid.manual_seed(0)
    model = NeuralODEModel(_neural_ode()).eval()
    x = lucid.rand((3, 1, 2, 2))
    with lucid.no_grad():
        z, _ = model.encode(x)
        path = diffeq.odeint(
            model.dynamics.velocity, x.reshape(3, -1), [0.0, 1.0], rtol=1e-5, atol=1e-5
        )
    assert _close(z, path[-1])
