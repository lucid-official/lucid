"""What the compiled optimizers share: hyper-parameters, precision, conversion.

The compiled optimizers read every hyper-parameter from the live
``param_groups`` on each step (see :mod:`lucid.compile._optim.compiler`),
compute a half parameter's update in float32, and compile again when a
parameter changes shape, dtype or device.
"""

from typing import Callable, Mapping

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _wrap
from lucid._tensor.tensor import Tensor
from lucid.optim._state_load import _follow


def _hp(g: Mapping[str, object], key: str, default: float) -> float:
    """Extract a float hyperparameter with the named default."""
    v = g.get(key, default)
    if v is None:
        return default
    if not isinstance(v, (int, float, bool)):
        raise TypeError(f"hyperparameter {key!r} must be numeric, got {type(v).__name__}")
    return float(v)


def _work_dtype(dt: _C_engine.Dtype) -> _C_engine.Dtype:
    """The dtype a ``dt`` parameter's update is computed in: float32 for a half one.

    In float16 itself ``eps=1e-8`` and the square of a small gradient are
    zero.  The eager kernels widen the same way, so the two paths agree.
    """
    if dt in (_C_engine.Dtype.F16, _C_engine.Dtype.BF16):
        return _C_engine.Dtype.F32
    return dt


def _run_update[Flags, Scalars](
    update: Callable[
        [Tensor, Tensor, dict[str, Tensor], Flags, Scalars, Scalars],
        tuple[Tensor, dict[str, Tensor]],
    ],
    p: Tensor,
    g: Tensor,
    state: dict[str, Tensor],
    flags: Flags,
    group_scalars: Scalars,
    param_scalars: Scalars,
) -> tuple[Tensor, dict[str, Tensor]]:
    """``update`` of one parameter in its work dtype, rounded back once.

    A half parameter, its gradient and its state are float32 inside
    ``update``; the new parameter and state are rounded to their own dtypes.
    """
    if _work_dtype(p._impl.dtype) == p._impl.dtype:
        return update(p, g, state, flags, group_scalars, param_scalars)
    wide = lucid.float32
    new_p, new_state = update(
        p.to(wide),
        g.to(wide),
        {n: t.to(wide) for n, t in state.items()},
        flags,
        group_scalars,
        param_scalars,
    )
    return new_p.to(p.dtype), {n: t.to(state[n].dtype) for n, t in new_state.items()}


def _signature(p: Tensor) -> tuple[object, ...]:
    """What a compiled update is built for: ``p`` itself, its shape, dtype and device."""
    impl = p._impl
    return (id(p), tuple(impl.shape), impl.dtype, impl.device)


def _follow_states(
    states: list[dict[str, Tensor]], params: list[Tensor]
) -> list[dict[str, Tensor]]:
    """``states`` after their parameters changed, by the eager optimizers' rules.

    A buffer follows its parameter's dtype and device; one of another shape is
    dropped, and made afresh at the parameter's next step.
    """
    return [
        {
            name: _wrap(_follow(buf._impl, p._impl))
            for name, buf in state.items()
            if buf._impl.shape == p._impl.shape
        }
        for state, p in zip(states, params, strict=True)
    ]
