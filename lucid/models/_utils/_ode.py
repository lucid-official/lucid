"""The one route from a model to a :mod:`lucid.diffeq` solve.

A family writes its field and says how to step it; the method names, the time
grid, the dtype the state is carried in and the endpoint are decided here.
"""

from collections.abc import Callable, Sequence
from functools import reduce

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


def _carry(func: Callable[..., State], state: State) -> tuple[Callable[..., State], State]:
    """``func`` and ``state`` with the state in float32 or wider.

    A half-precision state is not integrated in its own dtype: bfloat16 has
    eight bits, so near 1 a step of 1/512 is lost whole and the times of the
    grid repeat.  ``func`` still receives each part in the dtype it came in.
    """
    parts = (state,) if isinstance(state, Tensor) else state
    dtypes = [part.dtype for part in parts]
    work = _float32_or_wider(reduce(lucid.promote_types, dtypes))

    def field(t: object, y: State) -> State:
        if isinstance(y, Tensor):
            out = func(t, y.to(dtypes[0]))
        else:
            out = func(t, tuple(part.to(dtype) for part, dtype in zip(y, dtypes, strict=True)))
        return out.to(work) if isinstance(out, Tensor) else tuple(part.to(work) for part in out)

    if isinstance(state, Tensor):
        return field, state.to(work)
    return field, tuple(part.to(work) for part in state)


def _restore[S: (Tensor, tuple[Tensor, Tensor])](end: object, like: S) -> S:
    """The endpoint of a carried solve in the dtypes of the state it began with."""
    if isinstance(like, Tensor):
        assert isinstance(end, Tensor)
        return end.to(like.dtype)
    assert isinstance(end, tuple) and len(end) == 2
    return end[0].to(like[0].dtype), end[1].to(like[1].dtype)


def odeint_endpoint[S: (Tensor, tuple[Tensor, Tensor])](
    func: RightHandSide[S],
    state: S,
    span: tuple[float, float],
    *,
    solver: str,
    steps: int | None = None,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    adjoint_params: Sequence[Tensor] | None = None,
) -> S:
    """Integrate ``func`` across ``span`` as :func:`solver_grid` lays it out, endpoint only.

    Parameters
    ----------
    func : callable
        The field ``f(t, state)``; ``t`` is a 0-D float32 or wider tensor.
    state : Tensor or tuple[Tensor, Tensor]
        The state at ``span[0]``.
    span : tuple[float, float]
        The end points of the solve, in either order.
    solver, steps : str, int or None
        Read by :func:`solver_grid`.
    rtol, atol : float
        Tolerances of an adaptive method.
    adjoint_params : sequence of Tensor, optional
        Run the backward pass as the adjoint solve of
        :func:`lucid.diffeq.odeint_adjoint` over these.

    Returns
    -------
    Tensor or tuple[Tensor, Tensor]
        The state at ``span[1]``.
    """
    method, grid = solver_grid(solver, span[0], span[1], steps)
    field, start = _carry(func, state)
    if adjoint_params is None:
        end: object = lucid.diffeq.odeint(
            field, start, grid, rtol=rtol, atol=atol, method=method, return_trajectory=False
        )
        return _restore(end, state)
    path = lucid.diffeq.odeint_adjoint(
        field, start, grid, rtol=rtol, atol=atol, method=method, adjoint_params=list(adjoint_params)
    )
    return _restore(
        path[-1] if isinstance(path, Tensor) else tuple(part[-1] for part in path), state
    )


def odeint_grid[S: (Tensor, tuple[Tensor, Tensor])](
    func: RightHandSide[S] | RightHandSide[S, float],
    state: S,
    grid: Sequence[float],
    *,
    method: str,
    last_method: str | None = None,
    host_time: bool = False,
) -> S:
    """Step ``func`` once per interval of ``grid``, endpoint only.

    Parameters
    ----------
    func : callable
        The field ``f(t, state)``; ``t`` is a 0-D float32 or wider tensor, or
        a ``float`` with ``host_time``.
    state : Tensor or tuple[Tensor, Tensor]
        The state at ``grid[0]``.
    grid : sequence of float
        The step boundaries, strictly monotonic in either direction.
    method : str
        A fixed-step :mod:`lucid.diffeq` method.
    last_method : str, optional
        Method of the last interval alone, for a field that has no value at
        ``grid[-1]``: Euler evaluates it at the start of the step only.
    host_time : bool, default=False
        Hand ``func`` the time as a ``float``, for a field that branches on
        it: reading it off a Metal tensor would sync once per evaluation.

    Returns
    -------
    Tensor or tuple[Tensor, Tensor]
        The state at ``grid[-1]``.
    """
    legs = [(canonical_method(method, fixed_step=True), list(grid))]
    if last_method is not None:
        last = canonical_method(last_method, fixed_step=True)
        legs = [(legs[0][0], list(grid[:-1])), (last, list(grid[-2:]))]
    field, carried = _carry(func, state)
    options: dict[str, object] | None = {"host_time": True} if host_time else None
    for name, times in legs:
        if len(times) < 2:  # the last interval is the only one
            continue
        out = lucid.diffeq.odeint(
            field, carried, times, method=name, options=options, return_trajectory=False
        )
        if isinstance(out, tuple):
            carried = tuple(part for part in out if isinstance(part, Tensor))
        else:
            carried = out
    return _restore(carried, state)


def budget_endpoint(
    velocity: RightHandSide, x: Tensor, *, steps: int, solver: str, clock_start: float = 0.0
) -> Tensor:
    """Sample a continuous flow with ``steps`` uniform steps of a config's ``solver``.

    Parameters
    ----------
    velocity : callable
        The field ``v(t, x)``, given ``t`` in float32 or wider.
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
        return velocity(s * span + clock_start, y)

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
