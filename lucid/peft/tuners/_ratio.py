"""The one place an adapter divides by a norm (DoRA's row gain, the OFT and CPT ball projections)."""

import lucid
from lucid._tensor.tensor import Tensor


def _over_norm(numerator: Tensor | float, norm: Tensor) -> Tensor:
    """``numerator / norm``, and ``numerator`` itself wherever ``norm`` is zero.

    A vector of norm zero has no direction to rescale, so there is nothing to divide: the quotient
    stays finite, forward and backward, instead of ``0 / 0``.  Where the norm is not zero the
    result is the plain division, bit for bit.
    """
    return numerator / lucid.where(norm == 0, lucid.ones_like(norm), norm)


__all__ = ["_over_norm"]
