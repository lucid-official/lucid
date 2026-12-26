"""The generative families solve their ODEs with ``lucid.diffeq``.

``odeint_grid`` is the one route from a sampler to a fixed-step solve.  Its own
rules come first; then every family that integrates an ODE is run with the
solver counted, so a sampler that goes back to stepping by hand fails here.
"""

import math
from collections.abc import Callable

import pytest

import lucid
import lucid.diffeq
from lucid.diffeq import RightHandSide
from lucid.models import (
    FlowMatchingConfig,
    JiTConfig,
    JiTForImageGeneration,
    NeuralODEConfig,
    NeuralODEModel,
    RectifiedFlowConfig,
    ScoreSDEConfig,
    ScoreSDEForImageGeneration,
)
from lucid.models._utils._generative import trace_probe
from lucid.models._utils._ode import budget_endpoint, odeint_endpoint, odeint_grid
from lucid.models.generative.diamond import DIAMONDConfig, DIAMONDModel
from lucid.models.generative.flow_matching import FlowMatchingModel
from lucid.models.generative.rectified_flow import RectifiedFlowModel

_HALF = [lucid.float16, lucid.bfloat16]


def _decay(t: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
    return -y


@pytest.mark.parametrize(("method", "order"), [("euler", 1), ("heun2", 2), ("rk4", 4)])
def test_a_solve_converges_at_the_order_of_its_method(method: str, order: int) -> None:
    def error(steps: int) -> float:
        grid = [index / steps for index in range(steps + 1)]
        start = lucid.ones(1, dtype=lucid.float64)
        return abs(float(odeint_grid(_decay, start, grid, method=method).item()) - math.exp(-1))

    assert math.log2(error(8) / error(16)) == pytest.approx(order, abs=0.2)


def test_the_last_method_never_reads_the_end_of_the_grid() -> None:
    seen: list[float] = []

    def singular(t: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
        seen.append(float(t.item()))
        return y / t

    grid = [1.0, 0.5, 0.25, 0.0]
    out = odeint_grid(singular, lucid.ones(1), grid, method="rk4", last_method="euler")
    assert min(seen) == 0.25 and len(seen) == 4 + 4 + 1
    assert float(out.item()) == pytest.approx(0.0, abs=1e-6)  # y = t solves it exactly
    seen.clear()
    odeint_grid(singular, lucid.ones(1), [1.0, 0.0], method="rk4", last_method="euler")
    assert seen == [1.0]


def _by_grid(field: RightHandSide, start: lucid.Tensor) -> lucid.Tensor:
    return odeint_grid(field, start, [index / 512 for index in range(513)], method="euler")


def _by_span(field: RightHandSide, start: lucid.Tensor) -> lucid.Tensor:
    return odeint_endpoint(field, start, (0.0, 1.0), solver="euler", steps=512)


def _by_adjoint(field: RightHandSide, start: lucid.Tensor) -> lucid.Tensor:
    unused = lucid.zeros(1, requires_grad=True)
    return odeint_endpoint(
        field, start, (0.0, 1.0), solver="euler", steps=512, adjoint_params=[unused]
    )


def _by_budget(field: RightHandSide, start: lucid.Tensor) -> lucid.Tensor:
    return budget_endpoint(field, start, steps=512, solver="euler")


@pytest.mark.parametrize("solve", [_by_grid, _by_span, _by_adjoint, _by_budget])
@pytest.mark.parametrize("dtype", _HALF, ids=str)
def test_half_precision_keeps_every_time_and_small_step(
    solve: Callable[[RightHandSide, lucid.Tensor], lucid.Tensor], dtype: lucid.dtype
) -> None:
    """In the state's own bfloat16 a step of 1/512 is lost and the times repeat."""
    times: set[float] = set()

    def field(t: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
        assert t.dtype is lucid.float32 and y.dtype is dtype
        times.add(float(t.item()))
        return -y

    out = solve(field, lucid.ones(4, dtype=dtype))
    assert out.dtype is dtype and len(times) == 512
    assert float(out[0].item()) == pytest.approx(math.exp(-1), rel=6e-3)


def test_a_pair_keeps_the_dtype_of_each_part() -> None:
    def field(
        t: lucid.Tensor, state: tuple[lucid.Tensor, lucid.Tensor]
    ) -> tuple[lucid.Tensor, lucid.Tensor]:
        x, total = state
        assert (x.dtype, total.dtype) == (lucid.bfloat16, lucid.float32)
        return -x, lucid.ones_like(total)

    start = (lucid.ones(3, 2, dtype=lucid.bfloat16), lucid.zeros(3))
    x, total = odeint_grid(field, start, [0.0, 0.5, 1.0], method="rk4")
    assert (x.dtype, x.shape, total.dtype) == (lucid.bfloat16, (3, 2), lucid.float32)
    assert total.tolist() == pytest.approx([1.0] * 3)


@pytest.mark.parametrize("dtype", _HALF, ids=str)
def test_a_rademacher_probe_is_never_zero(dtype: lucid.dtype) -> None:
    lucid.manual_seed(0)
    probe = trace_probe(lucid.zeros(200_000, dtype=dtype), "rademacher")
    assert probe.dtype is dtype and bool((probe.abs() == 1.0).all())


_UNET: dict[str, object] = {
    "sample_size": 8,
    "base_channels": 8,
    "channel_mult": (1,),
    "num_res_blocks": 1,
    "attention_resolutions": (),
}


def _jit() -> Callable[[], object]:
    model = JiTForImageGeneration(
        JiTConfig(sample_size=32, hidden_size=16, depth=2, num_heads=2, in_context_start=1)
    ).eval()
    return lambda: model.generate(1, steps=2)


def _diamond() -> Callable[[], object]:
    model = DIAMONDModel(
        DIAMONDConfig(
            sample_size=16,
            unet_channels=(8, 8),
            unet_layers=(1, 1),
            reward_channels=(8, 8),
            reward_layers=(1, 1),
            actor_channels=(8, 8),
            actor_layers=(1, 1),
            cond_dim=16,
            reward_cond_dim=8,
            reward_lstm_dim=16,
            actor_lstm_dim=16,
            num_actions=4,
        )
    ).eval()
    frames, actions = lucid.randn(1, 4, 3, 16, 16), lucid.tensor([[0, 1, 2, 3]]).long()
    return lambda: model.imagine_frame(frames, actions, steps=2)


def _score_sde() -> ScoreSDEForImageGeneration:
    return ScoreSDEForImageGeneration(
        ScoreSDEConfig(**_UNET, resnet_groups=4)  # type: ignore[arg-type]
    ).eval()


def _rectified() -> RectifiedFlowModel:
    return RectifiedFlowModel(RectifiedFlowConfig(**_UNET)).eval()  # type: ignore[arg-type]


def _flow() -> FlowMatchingModel:
    return FlowMatchingModel(FlowMatchingConfig(**_UNET, resnet_groups=4)).eval()  # type: ignore[arg-type]


_X = (1, 3, 8, 8)
_ROUTES: dict[str, Callable[[], Callable[[], object]]] = {
    "jit": _jit,
    "diamond": _diamond,
    "score-sde-sample": lambda: lambda: _score_sde().generate(1, method="ode", steps=2),
    "score-sde-likelihood": lambda: lambda: _score_sde().log_likelihood(lucid.randn(_X), steps=2),
    "rectified-flow-steps": lambda: lambda: _rectified().sample(steps=2),
    "rectified-flow-adaptive": lambda: lambda: _rectified().sample(),
    "rectified-flow-one-step": lambda: lambda: _rectified().one_step(lucid.randn(_X)),
    "rectified-flow-straightness": lambda: lambda: _rectified().straightness(steps=2),
    "flow-matching-steps": lambda: lambda: _flow().sample(steps=2),
    "flow-matching-likelihood": lambda: lambda: _flow().log_prob(lucid.randn(_X), steps=2),
    "neural-ode": lambda: lambda: NeuralODEModel(
        NeuralODEConfig(sample_size=1, in_channels=2, out_channels=2)
    ).encode(lucid.randn(4, 2, 1, 1)),
}


@pytest.mark.parametrize("route", _ROUTES)
def test_a_family_that_integrates_an_ode_calls_the_solver(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _ROUTES[route]()
    calls: list[str] = []
    for name in ("odeint", "odeint_adjoint"):
        solver = getattr(lucid.diffeq, name)

        def counted(*args: object, _solver=solver, _name=name, **kwargs: object) -> object:  # type: ignore[no-untyped-def]
            calls.append(_name)
            return _solver(*args, **kwargs)

        monkeypatch.setattr(lucid.diffeq, name, counted)
    run()
    assert calls
