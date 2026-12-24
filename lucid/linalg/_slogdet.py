"""``slogdet``: the sign and ``log|det A|`` of a matrix, from its LU diagonal.

The determinant is never formed, so it cannot overflow or underflow on the way
to its logarithm, and the gradient is ``A⁻ᵀ`` rather than ``cof(A) / det(A)``.
Re-exported by :mod:`lucid.linalg`, which owns the factorisation it reads.
"""

from typing import NamedTuple, final, override

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx
from lucid.linalg import _la, det, diagonal, inv
from lucid.linalg._lu import _lu_factor_packed, _lu_solve_packed
from lucid.linalg._operand_guard import _require_square


class _SlogdetResult(NamedTuple):
    sign: Tensor
    logabsdet: Tensor


def slogdet(A: Tensor) -> tuple[Tensor, Tensor]:
    r"""Sign and natural log of the absolute determinant.

    Returns the pair :math:`(\mathrm{sign},\, \log|\det A|)` such that

    .. math::

        \det(A) \,=\, \mathrm{sign} \cdot \exp(\log|\det A|).

    Stays correct where :math:`\det A` itself leaves the floating-point
    range — large or small covariance matrices in log-likelihood
    calculations, or any matrix whose determinant would overflow to
    :math:`\infty` or underflow to :math:`0`.

    Parameters
    ----------
    A : Tensor
        Square matrix of shape ``(*, n, n)``.

    Returns
    -------
    sign : Tensor
        :math:`\pm 1` (or :math:`0` for singular matrices), shape
        ``(*,)``.
    logabsdet : Tensor
        :math:`\log|\det A|`, shape ``(*,)``.  Returns :math:`-\infty`
        for singular inputs.

    Notes
    -----
    Computed from the LU factorisation :math:`PA = LU` as
    :math:`\log|\det A| = \sum_i \log|U_{ii}|`, with the sign the product
    of the signs of :math:`U_{ii}` and of the permutation :math:`P` — the
    determinant itself is never formed, so nothing here can overflow.  Cost
    is :math:`O(n^3)`.  A zero pivot makes the matrix singular: the sign is
    the signed zero :math:`\det A` would be, and ``logabsdet`` is
    :math:`-\infty`.

    The gradient of ``logabsdet`` is :math:`A^{-\top}`, solved from the LU
    factors of :math:`A^\top` the value was read from rather than formed as
    :math:`\mathrm{cof}(A)/\det(A)`, so it stays finite wherever the matrix is
    invertible — and a matrix the factorisation found a nonzero last pivot
    for, however small, has a (large) gradient instead of an error.  At a
    singular matrix it is :math:`\mathrm{cof}(A)/\det(A)` —
    :math:`\pm\infty` along the adjugate of a matrix of rank :math:`n-1`.

    Examples
    --------
    >>> import lucid
    >>> from lucid.linalg import slogdet
    >>> sign, logabs = slogdet(lucid.tensor([[1.0, 2.0], [3.0, 4.0]]))
    >>> sign, logabs
    (tensor(-1.), tensor(0.6931))
    """
    _require_square("linalg.slogdet", A)
    n = int(A.shape[-1])
    if A.dtype not in (lucid.float32, lucid.float64):
        # Not a real float matrix: ``det`` owns the refusal and its type.
        _la.det(_unwrap(A))
    if A.numel() == 0:
        # The empty product: det = 1, so (sign, logabsdet) = (1, 0).
        batch = tuple(int(s) for s in A.shape[:-2])
        return _SlogdetResult(
            lucid.ones(batch, dtype=A.dtype, device=A.device),
            lucid.zeros(batch, dtype=A.dtype, device=A.device),
        )
    # det(A) = det(Aᵀ); the reference factors the transpose, and which zero a
    # singular matrix ends on — ``+0`` or ``-0`` — depends on that choice.
    LU, pivots, info = _lu_factor_packed(A.detach().mT)
    pivot = diagonal(LU)
    swaps = (pivots != lucid.arange(1, n + 1, dtype=pivots.dtype, device=A.device)).sum(dim=-1)
    parity = (1 - 2 * (swaps % 2)).to(A.dtype)
    # A zero pivot signs as a literal ``+0``, so a singular matrix's sign is
    # the permutation's sign on a zero — the signed zero the reference gives.
    sign = parity * pivot.sign().prod(dim=-1)
    logabs = lucid.log(pivot.abs()).sum(dim=-1)
    singular = info != 0
    d: Tensor | None = None
    if _C_engine.compile.current_tracer() is not None or bool(singular.any()):
        # A zero pivot has no inverse for the gradient to use; ``det`` is where
        # its cofactor form lives.  Every other matrix of the batch enters it
        # as the identity, so it adds nothing there.
        d = det(lucid.where(_matrix_mask(singular), A, _batched_eye(A)))
    out = _SlogdetFromLU.apply(A, d, sign, logabs, singular, LU, pivots)
    assert isinstance(out, tuple)  # two outputs, so ``apply`` returns the tuple
    sign, logabs = out
    return _SlogdetResult(sign, logabs)


def _batched_eye(A: Tensor) -> Tensor:
    """The identity of ``A``'s matrix size, broadcast over its batch."""
    n = int(A.shape[-1])
    return lucid.eye(n, dtype=A.dtype, device=A.device).expand(*A.shape[:-2], n, n)


def _matrix_mask(per_matrix: Tensor) -> Tensor:
    """A ``(*,)`` mask spread over the trailing matrix axes."""
    return per_matrix.unsqueeze(-1).unsqueeze(-1)


@final
class _InverseTransposeFromLU(Function):
    """``A⁻ᵀ`` of each matrix, solved from the LU factors of ``Aᵀ`` that ``slogdet`` read.

    ``Aᵀ = P L U`` makes ``A⁻ᵀ = (P L U)⁻¹``, a solve against the identity with
    the factors in hand.  They are the ones the value and the ``singular`` flag
    came from, so a matrix counted regular has a nonzero last pivot here and this
    never meets the zero that a fresh inverse of ``A`` would: a factorisation of
    ``A`` is a different one, and rounding can leave it an exact zero where ``Aᵀ``'s
    has noise (a duplicated row).  A flagged matrix gets the identity.

    The derivative is the inverse's own, ``dA = -A⁻ᵀ (dY)ᵀ A⁻ᵀ``, read off the
    saved output, so a gradient built from this differentiates again without a
    second factorisation.
    """

    @override
    @staticmethod
    def forward(
        ctx: FunctionCtx, A: Tensor, LU: Tensor, pivots: Tensor, singular: Tensor
    ) -> Tensor:
        eye = _batched_eye(A)
        out = lucid.where(_matrix_mask(singular), eye, _lu_solve_packed(LU, pivots, eye))
        ctx.save_for_backward(out, singular)
        return out

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad_out: Tensor) -> tuple[Tensor, None, None, None]:
        inverse_t, singular = ctx.saved_tensors
        grad_A = -lucid.matmul(inverse_t, lucid.matmul(grad_out.mT, inverse_t))
        return lucid.where(_matrix_mask(singular), 0.0, grad_A), None, None, None


@final
class _SlogdetFromLU(Function):
    """``(sign, log|det A|)`` read off an LU factorisation, differentiable in ``A``.

    ``log|det A|`` is the sum of ``log|U_ii|`` — finite whenever the
    determinant is not, which ``log(abs(det(A)))`` is not.  Its gradient is
    ``A⁻ᵀ``, an inverse, where ``cof(A) / det(A)``'s cofactor overflows exactly
    where this exists.  The sign has no derivative but rides on the same node,
    so both outputs are tracked as the reference's are.

    One factorisation decides both the answer and the gradient: the inverse is
    solved from the factors the forward holds (:class:`_InverseTransposeFromLU`),
    not from a second, independent one that could meet a zero pivot the first did
    not — which raised from ``backward`` for an input ``forward`` had answered.

    A matrix with a zero pivot has no inverse.  It is flagged ``singular``,
    handed the identity in the inverse's place, and its gradient comes through
    ``d = det(A)`` instead: ``g / sign`` into ``det``'s own backward, which is
    ``g · cof(A) / det(A)`` — ``±inf`` along the adjugate of a matrix of rank
    ``n - 1``, the sign of the infinity that of the signed zero ``det`` is.  That
    zero is read from ``sign``, which the factorisation fixes the same way on every
    path, and not from ``d``: a compiled ``det``'s zero can be the other one.
    """

    # A compiled step runs this ``backward``, not the derivative of ``forward``'s
    # (which only returns what was computed outside it).
    _traced_backward = True

    @override
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        A: Tensor,
        d: Tensor | None,
        sign: Tensor,
        logabs: Tensor,
        singular: Tensor,
        LU: Tensor,
        pivots: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if d is None:
            ctx.save_for_backward(A, singular, LU, pivots)
            return sign, logabs
        ctx.save_for_backward(A, singular, LU, pivots, sign)
        return sign, lucid.where(singular, lucid.log(d.abs()), logabs)

    @override
    @staticmethod
    def backward(
        ctx: FunctionCtx, grad_sign: Tensor, grad_logabs: Tensor
    ) -> tuple[Tensor, Tensor | None, None, None, None, None, None]:
        del grad_sign  # the sign is piecewise constant
        A, singular, LU, pivots, *rest = ctx.saved_tensors
        if _C_engine.compile.current_tracer() is not None:
            # ``lu_solve`` has no compile emitter, so a recording cannot reuse the
            # factors.  Its ``inv`` and ``lu_factor`` run one elimination in the
            # graph, though: ``inv`` of ``Aᵀ`` (not of ``A``, which that elimination
            # would meet at a different matrix) sees the pivots the flag came from.
            inverse_t = inv(lucid.where(_matrix_mask(singular), _batched_eye(A), A.mT))
        else:
            solved = _InverseTransposeFromLU.apply(A, LU, pivots, singular)
            assert isinstance(solved, Tensor)  # one output, so ``apply`` returns it
            inverse_t = solved
        grad_A = _matrix_mask(grad_logabs) * inverse_t
        grad_d = lucid.where(singular, grad_logabs / rest[0], 0.0) if rest else None
        return grad_A, grad_d, None, None, None, None, None
