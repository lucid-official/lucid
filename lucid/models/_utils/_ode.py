"""The one route from a model to a :mod:`lucid.diffeq` solve.

A family writes its field and says how to step it; the method names, the time
grid, the dtype the state is carried in and the endpoint are decided here.
"""

from collections.abc import Callable, Sequence

import lucid
import lucid.diffeq
from lucid._dtype import _float32_or_wider
from lucid._tensor.tensor import Tensor
from lucid.diffeq import DOPRI5, EULER, RightHandSide, State, canonical_method

__all__ = ["solver_grid", "odeint_endpoint", "odeint_grid", "budget_endpoint", "FlowSolveMixin"]


def solver_grid(
    solver: str, t0: float, t1: float, steps: int | None = None
) -> tuple[str, list[float]]:
    """The method and time grid of one solve of a continuous flow.

    :func:`lucid.diffeq.odeint` takes its grid from the caller, so a fixed-step
    method handed only the two end points crosses the whole flow in one step.
    Such a method therefore needs a step count here.

    Parameters
    ----------
    solver : str
        The config's ``solver``.
    t0, t1 : float
        The end points.
    steps : int, optional
        Number of uniform steps from ``t0`` to ``t1``.  ``None`` leaves the
        step sizes to an adaptive method.

    Returns
    -------
    tuple[str, list[float]]
        The method and the times to hand :func:`lucid.diffeq.odeint`.  With
        ``steps``, the default ``dopri5``, which takes no fixed grid, stands
        for the paper's sampler, Euler.

    Raises
    ------
    ValueError
        For an unknown ``solver``, a ``steps`` it cannot take or lacks, or
        ``steps`` below 1.
    """
    name = canonical_method(solver)
    if steps is None:
        try:
            canonical_method(name, fixed_step=True)
        except ValueError:  # adaptive: it chooses its own steps
            return name, [t0, t1]
        raise ValueError(
            f"solver {solver!r} takes a fixed step and this solve has no step count, so it "
            f"would cross the flow in one; pass steps= (solver_steps= in NeuralODEConfig), "
            f"or name an adaptive solver"
        )
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if name == DOPRI5.name:
        name = EULER.name
    name = canonical_method(name, fixed_step=True)
    interior = [t0 + index * (t1 - t0) / steps for index in range(steps)]
    return name, [*interior, t1]  # t1 itself: the sum above can round off it


def odeint_endpoint[S: (Tensor, tuple[Tensor, Tensor])](
    func: RightHandSide[S],
    state: S,
    span: tuple[float, float],
    *,
    solver: str,
    steps: int | None = None,
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> S:
    """Integrate ``func`` across ``span`` as :func:`solver_grid` lays it out, endpoint only."""
    method, grid = solver_grid(solver, span[0], span[1], steps)
    res = lucid.diffeq.odeint(
        func, state, grid, rtol=rtol, atol=atol, method=method, return_trajectory=False
    )
    if isinstance(state, Tensor):
        assert isinstance(res, Tensor)
        return res
    assert isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], Tensor)
    return res[0], res[1]


def odeint_grid[S: (Tensor, tuple[Tensor, Tensor])](
    func: RightHandSide[S],
    state: S,
    grid: Sequence[float],
    *,
    method: str,
    last_method: str | None = None,
) -> S:
    """Step ``func`` once per interval of ``grid``, endpoint only.

    The state and the time are carried in float32 or wider: a bfloat16 time has
    eight bits, so a grid of a few hundred steps would repeat its values.
    ``func`` still receives each part of the state in the dtype it came in, and
    the endpoint is returned in it.

    Parameters
    ----------
    func : callable
        The field ``f(t, state)``; ``t`` is a 0-D float32 or wider tensor.
    state : Tensor or tuple[Tensor, Tensor]
        The state at ``grid[0]``.
    grid : sequence of float
        The step boundaries, strictly monotonic in either direction.
    method : str
        A fixed-step :mod:`lucid.diffeq` method.
    last_method : str, optional
        Method of the last interval alone, for a field that has no value at
        ``grid[-1]``: Euler evaluates it at the start of the step only.

    Returns
    -------
    Tensor or tuple[Tensor, Tensor]
        The state at ``grid[-1]``.
    """
    if isinstance(state, Tensor):
        dtype = state.dtype
        work = _float32_or_wider(dtype)

        def field(t: Tensor, y: Tensor) -> Tensor:
            return func(t, y.to(dtype)).to(work)

        out = _fixed_steps(field, state.to(work), grid, method, last_method)
        assert isinstance(out, Tensor)
        return out.to(dtype)
    first, second = state[0].dtype, state[1].dtype
    work = _float32_or_wider(lucid.promote_types(first, second))

    def pair_field(t: Tensor, y: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        a, b = func(t, (y[0].to(first), y[1].to(second)))
        return a.to(work), b.to(work)

    pair = (state[0].to(work), state[1].to(work))
    out = _fixed_steps(pair_field, pair, grid, method, last_method)
    assert isinstance(out, tuple) and len(out) == 2
    return out[0].to(first), out[1].to(second)


def _fixed_steps(
    field: Callable[..., object],
    state: State,
    grid: Sequence[float],
    method: str,
    last_method: str | None,
) -> State:
    """:func:`odeint_grid` without its dtype handling."""
    legs = [(canonical_method(method, fixed_step=True), list(grid))]
    if last_method is not None:
        last = canonical_method(last_method, fixed_step=True)
        legs = [(legs[0][0], list(grid[:-1])), (last, list(grid[-2:]))]
    for name, times in legs:
        if len(times) < 2:  # the last interval is the only one
            continue
        out = lucid.diffeq.odeint(field, state, times, method=name, return_trajectory=False)
        if isinstance(out, tuple):
            state = tuple(part for part in out if isinstance(part, Tensor))
        else:
            state = out
    return state


def budget_endpoint(
    velocity: RightHandSide, x: Tensor, *, steps: int, solver: str, clock_start: float = 0.0
) -> Tensor:
    """Sample a continuous flow with ``steps`` uniform steps of a config's ``solver``.

    Parameters
    ----------
    velocity : callable
        The field ``v(t, x)``, given ``t`` in ``x``'s dtype.
    x : Tensor
        The state at the start of the flow.
    steps : int
        Number of steps, each of size ``1 / steps``.
    solver : str
        The config's ``solver``, read by :func:`solver_grid`.
    clock_start : float, default=0.0
        Read the field on ``[clock_start, 1]`` while the step size stays
        ``1 / steps``, which is Rectified Flow's clock.

    Returns
    -------
    Tensor
        The state after the last step.

    Raises
    ------
    ValueError
        As :func:`solver_grid` raises for a step count.
    """
    method, grid = solver_grid(solver, 0.0, 1.0, steps)
    span = 1.0 - clock_start

    def on_the_clock(s: Tensor, y: Tensor) -> Tensor:
        return velocity((s * span + clock_start).to(x.dtype), y)

    return odeint_grid(on_the_clock, x, grid, method=method)


class FlowSolveMixin:
    """The single solve of a flow whose config names a ``solver``, ``rtol`` and ``atol``."""

    _solver: str
    _rtol: float
    _atol: float

    def _integrate[S: (Tensor, tuple[Tensor, Tensor])](
        self, func: RightHandSide[S], state: S, t0: float, t1: float, steps: int | None = None
    ) -> S:
        """One solve, endpoint only."""
        return odeint_endpoint(
            func,
            state,
            (t0, t1),
            solver=self._solver,
            steps=steps,
            rtol=self._rtol,
            atol=self._atol,
        )
