"""Which side of a kink takes the gradient, for the composites that choose it by a select.

The sides are the reference's: ``nan`` compares false, so it goes with the side
that is not above 0 (LCD-1213).
"""

from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._tensor.tensor import Tensor


def _prelu_select(x: _C_engine.TensorImpl, weight: _C_engine.TensorImpl) -> _C_engine.TensorImpl:
    """``x`` above 0, else ``weight * x``, each element's slope from one side alone.

    The first select keeps an element above 0 out of the product, where
    ``0 * inf`` would reach the weight.  Where a graph is recorded the kept side
    is read through ``relu``, whose backward holds ``x`` in a ``create_graph``
    graph; ``relu`` also refuses a complex ``x``.
    """
    records = x.requires_grad and _C_engine.grad_enabled()
    refused = x.dtype == _C_engine.C64 or x.dtype == _C_engine.C128
    kept = _C_engine.relu(x) if records or refused else x
    zero = _C_engine.zeros(x.shape, x.dtype, x.device)
    above = _C_engine.greater(x, zero)
    rest = _C_engine.where(above, zero, x)
    return _C_engine.where(above, kept, _C_engine.mul(weight, rest))


def _positive_part(z: Tensor, counted: Tensor | None = None) -> Tensor:
    """``z`` where it is above 0 (and ``counted``), else 0 with no gradient.

    The multiclass hinges count a term only if it compares above 0, so a ``nan``
    score adds nothing, where a relu would carry it into the loss.  A term that
    is not ``counted`` is dropped even when infinite, not multiplied by a 0.
    """
    xi = _unwrap(z)
    zero = _C_engine.zeros(xi.shape, xi.dtype, xi.device)
    keep = _C_engine.greater(xi, zero)
    if counted is not None:
        keep = _C_engine.logical_and(keep, _unwrap(counted))
    # Through relu, whose backward holds ``z`` in a ``create_graph`` graph.
    return _wrap(_C_engine.where(keep, _C_engine.relu(xi), zero))
