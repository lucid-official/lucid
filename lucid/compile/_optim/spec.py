"""What the compiled optimizers share: hyper-parameter reading and precision.

The compiled optimizers read every hyper-parameter from the live
``param_groups`` on each step (see :mod:`lucid.compile._optim.compiler`),
and compute a half parameter's update in float32.
"""

from typing import Callable, Mapping

import lucid
from lucid._C import engine as _C_engine
from lucid._tensor.tensor import Tensor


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
    if p.dtype not in (lucid.float16, lucid.bfloat16):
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
