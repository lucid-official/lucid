"""BLAS-level composites (``addmm``, ``addbmm``, ``mv``, ``ger``, ...)."""

from functools import partial
from typing import TYPE_CHECKING

import lucid
from lucid._operands import _contraction, _promotion
from lucid._C import engine as _C_engine
from lucid._dispatch import _promote_impls, _unwrap, _wrap
from lucid._dtype import _ENGINE_TO_DTYPE
from lucid._ops._adapters import _scale_by_alpha
from lucid._ops._autocast import _amp_op, _autocast_entry, _autocast_suspended
from lucid._ops._products import _require_vector
from lucid._ops.composite._lerp import _apply_lerp
from lucid._ops.composite._opmath import _in_float32_as
from lucid._operands._scalar_cast import ScalarRead, cast_scalar, scale_factor, scale_factors
import lucid.linalg as _la

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

_COMPLEX = (_C_engine.C64, _C_engine.C128)


def _scaled(tensor: Tensor, factor: float | complex, name: str, read: ScalarRead) -> Tensor:
    """``tensor * factor`` under the reference's rule for ``tensor``'s dtype.

    An integral tensor takes an integral factor and keeps its dtype, so the
    default ``beta=1`` / ``alpha=1`` of an integer ``addmm`` is the identity
    instead of promoting the result to float.
    """
    impl = _unwrap(tensor)
    return _wrap(_scale_by_alpha(impl, impl, factor, name, read))


def _scaled_add(
    input: Tensor,
    beta: float | complex,
    prod: Tensor,
    alpha: float | complex,
    *,
    op: str | None = None,
    read: ScalarRead = ScalarRead.STORAGE,
    by_type: bool = False,
) -> Tensor:
    """``beta * input + alpha * prod``, skipping ``input``'s values when ``beta == 0``.

    ``read`` is the type a half tensor's scalars are read as and ``by_type`` marks an op
    (``addr``) that judges a bool or an integral tensor's scalar by its type instead of
    casting it (:func:`~lucid._operands._scalar_cast.cast_scalar`).
    """
    if op is not None and input.dtype != prod.dtype:
        raise _C_engine.DtypeMismatch(
            f"DtypeMismatch ({op}): expected {input.dtype._name}, got {prod.dtype._name}"
        )
    beta = cast_scalar(_unwrap(input).dtype, beta, read=read, by_type=by_type)
    alpha = cast_scalar(_unwrap(prod).dtype, alpha, read=read, by_type=by_type)
    scaled_input = _scaled(input, beta, "beta", read)
    scaled_prod = _scaled(prod, alpha, "alpha", read)
    if beta == 0:
        acc = (
            lucid.where(lucid.zeros_like(input, dtype=lucid.bool_), input, 0)
            if input.requires_grad
            else lucid.zeros_like(input)
        )
        return acc + scaled_prod
    return scaled_input + scaled_prod


def _shared_half(*operands: Tensor) -> _C_engine.Dtype | None:
    """The float16 / bfloat16 dtype every operand has, else ``None``.

    The operand sets a half tensor's op takes: a mixed set (float32 beside half) is
    refused by the op's own dtype check, so it is not the half path's to widen.  A
    float32 / float64 / integer first operand costs one dtype read.
    """
    dtype = _unwrap(operands[0]).dtype
    if _promotion.is_half(dtype) and all(_unwrap(t).dtype == dtype for t in operands[1:]):
        return dtype
    return None


def _contract(op: str, operand: Tensor) -> None:
    """Refuse an operand a contraction cannot take (bool)."""
    _contraction.require_summable(_unwrap(operand).dtype, op)


@scale_factors("beta", "alpha")
@_amp_op("addmm")
def addmm(
    input: Tensor,
    mat1: Tensor,
    mat2: Tensor,
    *,
    beta: float | complex = 1,
    alpha: float | complex = 1,
) -> Tensor:
    r"""General matrix multiply with a scaled accumulator (GEMM).

    Computes :math:`\beta \cdot \text{input} + \alpha \cdot (\text{mat1} \times \text{mat2})`,
    the canonical BLAS-3 ``gemm`` operation. Useful for fused linear
    layers: an output bias plus a weight multiplication in one call.

    Parameters
    ----------
    input : Tensor
        Accumulator of shape ``(M, N)`` (or broadcastable to it).
    mat1 : Tensor
        Left matrix of shape ``(M, K)``.
    mat2 : Tensor
        Right matrix of shape ``(K, N)``.
    beta : int or float, optional
        Scalar multiplier on ``input``. Defaults to ``1``.
    alpha : int or float, optional
        Scalar multiplier on ``mat1 @ mat2``. Defaults to ``1``.

    Returns
    -------
    Tensor
        Tensor of shape ``(M, N)``.

    Notes
    -----
    Mathematical definition:

    .. math::

        \text{out} = \beta \cdot \text{input}
        + \alpha \cdot (\text{mat1} \cdot \text{mat2}).

    The inner dimension ``K`` must match between ``mat1`` and ``mat2``.
    Standard dtype promotion applies; the matmul itself uses Accelerate
    (CPU stream) or MLX (GPU stream).  An integer ``input`` keeps its dtype,
    ``beta`` and ``alpha`` being cast to it; bool operands are refused, as
    for every product summed over an axis (``addmv``, ``baddbmm``,
    ``addbmm``, ``mv``, ``vdot``).  A complex ``beta`` or ``alpha`` is for a
    complex tensor: a real one reads it as its real part when the imaginary part
    is zero and raises ``RuntimeError`` otherwise, so an imaginary part is never
    dropped silently (the same holds for ``addmv``, ``addbmm``, ``baddbmm``,
    ``addcmul`` and ``addcdiv``).  A bool is 0 or 1.  A scalar the element type
    cannot hold -- NaN, infinity or a value past the width of an integer, a
    finite value past the range of a floating type -- raises ``RuntimeError``
    (``value cannot be converted to type int8_t without overflow``) instead of
    wrapping.  A float16 or bfloat16 call computes in float32 and rounds once, when
    the answer is stored, as the reference does: ``alpha`` and ``beta`` are read as
    ``float`` and the product, the two scales and the sum are never rounded to the
    half type between one another.  A 0-d tensor given for ``beta`` or ``alpha`` is the
    number it holds (``alpha=lucid.tensor(2.5)`` is refused for an integer result as
    ``alpha=2.5`` is, and a float64 one does not promote the result); a tensor with a
    dimension, or one that requires grad, is a ``TypeError``.

    Examples
    --------
    >>> import lucid
    >>> M = lucid.zeros((2, 2))
    >>> a = lucid.tensor([[1., 2.], [3., 4.]])
    >>> b = lucid.tensor([[5., 6.], [7., 8.]])
    >>> lucid.addmm(M, a, b, beta=0.0, alpha=1.0)
    tensor([[19., 22.], [43., 50.]])
    """
    _contract("addmm", mat1)
    if (half := _shared_half(input, mat1, mat2)) is not None:
        return _in_float32_as(half, partial(addmm, beta=beta, alpha=alpha), input, mat1, mat2)
    return _scaled_add(
        input, beta, lucid.matmul(mat1, mat2), alpha, op="addmm", read=ScalarRead.OP_MATH
    )


@scale_factors("beta", "alpha")
@_amp_op("addbmm")
def addbmm(
    input: Tensor,
    batch1: Tensor,
    batch2: Tensor,
    *,
    beta: float | complex = 1,
    alpha: float | complex = 1,
) -> Tensor:
    r"""Batched matmul with reduction over the batch axis.

    Computes
    :math:`\beta \cdot \text{input} + \alpha \cdot \sum_{k} (\text{batch1}[k] \cdot \text{batch2}[k])`.
    Useful for accumulating multiple parallel matrix products into a
    single output matrix (e.g. summing per-head attention contributions).

    Parameters
    ----------
    input : Tensor
        Accumulator of shape ``(M, N)``.
    batch1 : Tensor
        Batched left matrices of shape ``(B, M, K)``.
    batch2 : Tensor
        Batched right matrices of shape ``(B, K, N)``.
    beta : int or float, optional
        Scalar multiplier on ``input``. Defaults to ``1``.
    alpha : int or float, optional
        Scalar multiplier on the batched matmul sum. Defaults to ``1``.

    Returns
    -------
    Tensor
        Tensor of shape ``(M, N)``.

    Notes
    -----
    Mathematical definition:

    .. math::

        \text{out} = \beta \cdot \text{input}
        + \alpha \sum_{k = 0}^{B - 1}
        (\text{batch1}[k] \cdot \text{batch2}[k]).

    Differs from :func:`baddbmm` in that the batch dimension is reduced
    away; :func:`baddbmm` keeps the per-batch results.  A float16 or bfloat16
    call computes in float32 and rounds once, as :func:`addmm` does; the
    reference adds the batches one :func:`addmm` at a time and rounds after
    each, so it may differ by a rounding or two.

    Examples
    --------
    >>> import lucid
    >>> b1 = lucid.ones((3, 2, 4))
    >>> b2 = lucid.ones((3, 4, 2))
    >>> M = lucid.zeros((2, 2))
    >>> lucid.addbmm(M, b1, b2)
    tensor([[12., 12.], [12., 12.]])
    """
    _contract("addbmm", batch1)
    if (half := _shared_half(input, batch1, batch2)) is not None:
        return _in_float32_as(half, partial(addbmm, beta=beta, alpha=alpha), input, batch1, batch2)
    product = lucid.bmm(batch1, batch2)
    summed = _wrap(_contraction.settle(_unwrap(lucid.sum(product, 0)), _unwrap(product).dtype))
    return _scaled_add(input, beta, summed, alpha, op="addbmm", read=ScalarRead.OP_MATH)


@scale_factors("beta", "alpha")
@_amp_op("baddbmm")
def baddbmm(
    input: Tensor,
    batch1: Tensor,
    batch2: Tensor,
    *,
    beta: float | complex = 1,
    alpha: float | complex = 1,
) -> Tensor:
    r"""Batched GEMM with a batched accumulator.

    Computes
    :math:`\beta \cdot \text{input} + \alpha \cdot \operatorname{bmm}(\text{batch1}, \text{batch2})`
    where the batch axis is preserved (unlike :func:`addbmm` which reduces
    it).

    Parameters
    ----------
    input : Tensor
        Accumulator of shape ``(B, M, N)``.
    batch1 : Tensor
        Batched left matrices of shape ``(B, M, K)``.
    batch2 : Tensor
        Batched right matrices of shape ``(B, K, N)``.
    beta : int or float, optional
        Scalar multiplier on ``input``. Defaults to ``1``.
    alpha : int or float, optional
        Scalar multiplier on ``bmm(batch1, batch2)``. Defaults to ``1``.

    Returns
    -------
    Tensor
        Tensor of shape ``(B, M, N)``.

    Notes
    -----
    Per-batch definition:

    .. math::

        \text{out}[k] = \beta \cdot \text{input}[k]
        + \alpha \cdot (\text{batch1}[k] \cdot \text{batch2}[k]).

    The implementation defers to :func:`lucid.bmm`, which dispatches to
    Accelerate-batched GEMM on CPU and MLX on GPU.  A float16 or bfloat16
    call computes in float32 and rounds once, as :func:`addmm` does.

    Examples
    --------
    >>> import lucid
    >>> b1 = lucid.ones((3, 2, 4))
    >>> b2 = lucid.ones((3, 4, 2))
    >>> M = lucid.zeros((3, 2, 2))
    >>> lucid.baddbmm(M, b1, b2).shape
    (3, 2, 2)
    """
    _contract("baddbmm", batch1)
    if (half := _shared_half(input, batch1, batch2)) is not None:
        return _in_float32_as(half, partial(baddbmm, beta=beta, alpha=alpha), input, batch1, batch2)
    return _scaled_add(
        input, beta, lucid.bmm(batch1, batch2), alpha, op="baddbmm", read=ScalarRead.OP_MATH
    )


@scale_factors("beta", "alpha")
@_amp_op("addmv")
def addmv(
    input: Tensor,
    mat: Tensor,
    vec: Tensor,
    *,
    beta: float | complex = 1,
    alpha: float | complex = 1,
) -> Tensor:
    r"""Matrix-vector multiply with a scaled accumulator (BLAS-2 gemv).

    Computes
    :math:`\beta \cdot \text{input} + \alpha \cdot (\text{mat} \cdot \text{vec})`,
    the canonical BLAS-2 ``gemv`` operation.

    Parameters
    ----------
    input : Tensor
        Accumulator vector of shape ``(M,)``.
    mat : Tensor
        Matrix of shape ``(M, N)``.
    vec : Tensor
        Vector of shape ``(N,)``.
    beta : int or float, optional
        Scalar multiplier on ``input``. Defaults to ``1``.
    alpha : int or float, optional
        Scalar multiplier on ``mat @ vec``. Defaults to ``1``.

    Returns
    -------
    Tensor
        Vector of shape ``(M,)``.

    Notes
    -----
    Mathematical definition:

    .. math::

        \text{out}_i = \beta \cdot \text{input}_i
        + \alpha \cdot \sum_{j = 0}^{N - 1} \text{mat}_{ij} \cdot \text{vec}_j.

    Implemented by promoting ``vec`` to a column ``(N, 1)``, calling
    :func:`lucid.matmul`, and squeezing the trailing axis.

    Examples
    --------
    >>> import lucid
    >>> M = lucid.zeros(2)
    >>> A = lucid.tensor([[1., 2.], [3., 4.]])
    >>> v = lucid.tensor([5., 6.])
    >>> lucid.addmv(M, A, v)
    tensor([17., 39.])
    """
    _contract("addmv", mat)
    mv_out = lucid.matmul(mat, vec.unsqueeze(-1)).squeeze(-1)
    return _scaled_add(input, beta, mv_out, alpha, op="addmv")


@scale_factors("beta", "alpha")
@_amp_op("addr")
def addr(
    input: Tensor,
    vec1: Tensor,
    vec2: Tensor,
    *,
    beta: float | complex = 1,
    alpha: float | complex = 1,
) -> Tensor:
    r"""Rank-1 update of a matrix by an outer product (BLAS-2 ger).

    Computes
    :math:`\beta \cdot \text{input} + \alpha \cdot (\text{vec1} \otimes \text{vec2})`,
    i.e. updates the matrix ``input`` by adding the (scaled) outer product
    of two vectors. The classical BLAS ``ger`` routine.

    Parameters
    ----------
    input : Tensor
        Accumulator matrix of shape ``(M, N)``.
    vec1 : Tensor
        First vector of length ``M``.
    vec2 : Tensor
        Second vector of length ``N``.
    beta : int or float, optional
        Scalar multiplier on ``input``. Defaults to ``1``.
    alpha : int or float, optional
        Scalar multiplier on the outer product. Defaults to ``1``.

    Returns
    -------
    Tensor
        Updated matrix of shape ``(M, N)``.

    Notes
    -----
    Element-wise:

    .. math::

        \text{out}_{ij} = \beta \cdot \text{input}_{ij}
        + \alpha \cdot \text{vec1}_i \cdot \text{vec2}_j.

    The outer product is a rank-1 matrix, so this update can be used to
    build rank-1 corrections in optimisation algorithms (Broyden / BFGS).
    An integer or bool ``input`` keeps its dtype; unlike ``addmm``, a float
    or complex ``beta`` or ``alpha`` for it is refused rather than cast.

    Examples
    --------
    >>> import lucid
    >>> M = lucid.zeros((2, 3))
    >>> u = lucid.tensor([1., 2.])
    >>> v = lucid.tensor([3., 4., 5.])
    >>> lucid.addr(M, u, v)
    tensor([[3., 4., 5.], [6., 8., 10.]])
    """
    _require_vector("addr", "vec1", _unwrap(vec1))
    _require_vector("addr", "vec2", _unwrap(vec2))
    if input.ndim > 2:
        raise _C_engine.ShapeMismatch(
            f"addr: input of shape {list(input.shape)} cannot be expanded to the "
            f"({vec1.shape[0]}, {vec2.shape[0]}) outer product"
        )
    # The reference expands ``input`` to the product's shape and computes in the
    # dtype all three promote to, so ``input`` never ranks below the vectors
    # (``Tiers.DIMENSIONED``) and the product is formed at that dtype: an ``int16``
    # ``input`` with ``int8`` vectors multiplies in ``int16`` instead of wrapping.
    impls = [_unwrap(input), _unwrap(vec1), _unwrap(vec2)]
    real_vectors = impls[1].dtype not in _COMPLEX and impls[2].dtype not in _COMPLEX
    input_impl, vec1_impl, vec2_impl = _promote_impls(impls, tiers=_promotion.Tiers.DIMENSIONED)
    if not (real_vectors and input_impl.dtype in _COMPLEX):
        left = _wrap(vec1_impl)
        if not _promotion.is_integral(vec1_impl.dtype):
            # ``(alpha * vec1) * vec2``: the order decides what overflows.
            alpha = cast_scalar(vec1_impl.dtype, alpha, by_type=True)
            left, alpha = _scaled(left, alpha, "alpha", ScalarRead.STORAGE), 1
        prod = lucid.linalg.outer(left, _wrap(vec2_impl))
        return _scaled_add(_wrap(input_impl), beta, prod, alpha, by_type=True)
    # Real vectors beside a complex accumulator: their product is real, and the engine's
    # ``outer`` has no complex kernel.  Form it at the real dtype of the accumulator's
    # parts, then lift it to the accumulator's dtype before ``alpha`` scales it, so a
    # complex ``alpha`` keeps its imaginary part.
    part = _C_engine.F64 if input_impl.dtype == _C_engine.C128 else _C_engine.F32
    real_prod = lucid.linalg.outer(
        _wrap(_C_engine.astype(vec1_impl, part)), _wrap(_C_engine.astype(vec2_impl, part))
    )
    prod = _wrap(_C_engine.astype(_unwrap(real_prod), input_impl.dtype))
    return _scaled_add(_wrap(input_impl), beta, prod, alpha, by_type=True)


def _can_mix_devices(a: Tensor, b: Tensor) -> bool:
    return a.device == b.device or (
        (a.ndim == 0 and a.device.type == "cpu") or (b.ndim == 0 and b.device.type == "cpu")
    )


def _check_ternary_devices(op: str, input: Tensor, tensor1: Tensor, tensor2: Tensor) -> None:
    for name, peer in (("tensor1", tensor1), ("tensor2", tensor2)):
        if not _can_mix_devices(input, peer):
            raise _C_engine.DeviceMismatch(
                f"DeviceMismatch ({op}: input/{name}): "
                f"expected {input.device.type}, got {peer.device.type}"
            )
    if not _can_mix_devices(tensor1, tensor2):
        raise _C_engine.DeviceMismatch(
            f"DeviceMismatch ({op}: tensor1/tensor2): "
            f"expected {tensor1.device.type}, got {tensor2.device.type}"
        )


def _kept(tensor: Tensor, impl: _C_engine.TensorImpl) -> Tensor:
    """``tensor``, or a wrapper of ``impl`` when a promotion replaced its storage."""
    return tensor if _unwrap(tensor) is impl else _wrap(impl)


def _check_lerp_ends(input: Tensor, end: Tensor) -> _C_engine.Dtype:
    """The dtype ``input`` and ``end`` share, or the refusal of what ``lerp`` takes.

    The checks read the engine's dtype and device: a call is a handful of ops on a small
    tensor, and the ``Tensor`` properties cost as much as those ops do.
    """
    input_impl, end_impl = _unwrap(input), _unwrap(end)
    dtype = input_impl.dtype
    if end_impl.dtype != dtype:
        raise _C_engine.DtypeMismatch(
            f"DtypeMismatch (lerp: input/end): expected {input.dtype._name}, got {end.dtype._name}"
        )
    if _promotion.is_integral(dtype):
        raise _C_engine.NotImplementedError(
            f"lerp expects floating-point or complex tensors, got {input.dtype} — cast it first"
        )
    if input_impl.device != end_impl.device and not _can_mix_devices(input, end):
        raise _C_engine.DeviceMismatch(
            f"DeviceMismatch (lerp: input/end): expected {input.device.type}, got {end.device.type}"
        )
    return dtype


def _lerp_by_tensor(input: Tensor, end: Tensor, weight: Tensor) -> Tensor:
    """``_lerp`` of a tensor ``weight``: an operand, promoted with the others."""
    input_impl, end_impl, weight_impl = _unwrap(input), _unwrap(end), _unwrap(weight)
    if weight_impl.shape and weight_impl.dtype != input_impl.dtype:
        raise _C_engine.DtypeMismatch(
            f"DtypeMismatch (lerp: input/weight): "
            f"expected {input.dtype._name}, got {weight.dtype._name}"
        )
    input_impl, end_impl, weight_impl = _promote_impls([input_impl, end_impl, weight_impl])
    if _promotion.is_half(input_impl.dtype):
        return _in_float32_as(
            input_impl.dtype, _lerp, _wrap(input_impl), _wrap(end_impl), _wrap(weight_impl)
        )
    if not (input_impl.device == end_impl.device == weight_impl.device):
        # The device the difference lands on: ``input``'s, unless it is a 0-d CPU tensor.
        lead = end if input.ndim == 0 and input.device.type == "cpu" else input
        if not _can_mix_devices(lead, weight):
            raise _C_engine.DeviceMismatch(
                f"DeviceMismatch (lerp: input/weight): "
                f"expected {lead.device.type}, got {weight.device.type}"
            )
    return _apply_lerp(_kept(input, input_impl), _kept(end, end_impl), _kept(weight, weight_impl))


def _lerp(input: Tensor, end: Tensor, weight: float | complex | Tensor) -> Tensor:
    """Linearly interpolate ``input`` and ``end`` by ``weight``.

    ``input`` and ``end`` are floating or complex, share a dtype, and so does a ``weight``
    tensor with a dimension.  A 0-d ``weight`` ranks below them as in
    ``input * weight``: it may differ, and the three compute at the dtype they
    promote to (``lerp(f16[2], f16[2], f32_0d)`` is float16).  A weight that is not a
    tensor is a number (:func:`~lucid._operands._scalar_cast.scale_factor`), and the tensor weight
    is an operand, not a scale factor: it is never read as a number.

    The value takes one of two forms by ``|weight| < 0.5`` and the gradient is the one
    the reference gives, whichever it took (:mod:`lucid._ops.composite._lerp`).  Metal
    follows the reference's CPU kernel, not its ``mps`` one.
    """
    if not isinstance(weight, lucid.Tensor):
        weight = scale_factor(weight, "lerp", "weight")
    dtype = _check_lerp_ends(input, end)
    if isinstance(weight, lucid.Tensor):
        return _lerp_by_tensor(input, end, weight)
    if _promotion.is_half(dtype):
        return _in_float32_as(dtype, partial(_lerp, weight=weight), input, end)
    return _apply_lerp(input, end, weight)


def _at_common_dtype(common: _C_engine.Dtype, *operands: Tensor) -> list[Tensor]:
    """``operands`` cast to the dtype the three of them rank to.

    Ranked once, before any pairwise step: an int32 ``input`` beside two bools is int32,
    where the product of the bools and a number is int64 on its own.
    """
    dtype = _ENGINE_TO_DTYPE[common]
    return [t if _unwrap(t).dtype == common else t.to(dtype) for t in operands]


@scale_factors("value")
def addcmul(
    input: Tensor, tensor1: Tensor, tensor2: Tensor, *, value: float | complex = 1
) -> Tensor:
    r"""Element-wise fused multiply-add with a scalar weight.

    Computes :math:`\text{input} + \text{value} \cdot (t_1 \odot t_2)`
    element-wise, where :math:`\odot` denotes the Hadamard (element-wise)
    product.  Provided as a single named op for readability and to give
    the dispatcher the chance to fuse the three steps into one kernel on
    backends that support it.

    Parameters
    ----------
    input : Tensor
        Tensor that is added to the scaled element-wise product.
    tensor1 : Tensor
        Left operand of the element-wise product.  Must broadcast with
        ``input`` and ``tensor2``.
    tensor2 : Tensor
        Right operand of the element-wise product.  Must broadcast with
        ``input`` and ``tensor1``.
    value : float or complex, optional
        Scalar multiplier applied to the product ``t1 * t2`` before
        addition.  Defaults to ``1`` (plain multiply-and-add).

    Returns
    -------
    Tensor
        Element-wise result with the broadcast shape of the three input
        tensors.

    Notes
    -----
    Mathematical definition:

    .. math::

        \text{out}_i =
        \text{input}_i + (\text{value} \cdot t_{1,i}) \cdot t_{2,i}.

    Sister op of :func:`addcdiv` (``input + value * t1 / t2``).  Common
    in optimisers (e.g. running-mean / running-variance updates) where a
    bias-correction term is added to an existing accumulator.  A float16 or
    bfloat16 call computes in float32 and rounds once, as :func:`addmm` does:
    ``value`` is read as ``float``, not rounded to the half type first.  A 0-d
    tensor given for ``value`` is the number it holds, as for :func:`addmm`.

    Examples
    --------
    >>> import lucid
    >>> a = lucid.tensor([1.0, 2.0, 3.0])
    >>> b = lucid.tensor([4.0, 5.0, 6.0])
    >>> c = lucid.tensor([0.5, 0.5, 0.5])
    >>> lucid.addcmul(a, b, c, value=2.0)
    tensor([5., 7., 9.])
    """
    _check_ternary_devices("addcmul", input, tensor1, tensor2)
    common = _promotion.result_type(*(_unwrap(t) for t in (input, tensor1, tensor2)))
    if common == _C_engine.Bool:
        raise _C_engine.NotImplementedError(
            'addcmul: "addcmul" is not implemented for the Bool dtype'
        )
    if _promotion.is_half(common):
        return _in_float32_as(common, partial(addcmul, value=value), input, tensor1, tensor2)
    input, tensor1, tensor2 = _at_common_dtype(common, input, tensor1, tensor2)
    with _autocast_entry("addcmul", _unwrap(input), _unwrap(tensor1), _unwrap(tensor2)) as (
        inp,
        t1,
        t2,
    ):
        input, tensor1, tensor2 = _wrap(inp), _wrap(t1), _wrap(t2)
        # The scalar meets ``tensor1`` first, which decides what overflows.
        return input + cast_scalar(common, value, read=ScalarRead.OP_MATH) * tensor1 * tensor2


@scale_factors("value")
def addcdiv(
    input: Tensor, tensor1: Tensor, tensor2: Tensor, *, value: float | complex = 1
) -> Tensor:
    r"""Element-wise fused divide-add.

    Computes :math:`\text{input} + \text{value} \cdot (t_1 / t_2)` in
    one expression. Common in optimiser updates (e.g. Adam's
    parameter step uses the form ``param -= lr * m / sqrt(v)``).

    Parameters
    ----------
    input : Tensor
        Accumulator tensor.
    tensor1 : Tensor
        Numerator. Must broadcast with ``input`` and ``tensor2``.
    tensor2 : Tensor
        Denominator. Must broadcast with ``input`` and ``tensor1``.
    value : float or complex, optional
        Scalar multiplier on the quotient. Defaults to ``1``.

    Returns
    -------
    Tensor
        Tensor with the broadcast shape of the inputs.

    Notes
    -----
    Element-wise definition:

    .. math::

        \text{out}_i = \text{input}_i
        + \frac{\text{value} \cdot (t_1)_i}{(t_2)_i}.

    Division by zero follows standard IEEE 754 rules — no clamping is
    applied. Gradients flow through all three tensor operands.  A float16 or
    bfloat16 call computes in float32 and rounds once, as :func:`addmm` does.

    Examples
    --------
    >>> import lucid
    >>> a = lucid.tensor([1.0, 2.0])
    >>> t1 = lucid.tensor([4.0, 9.0])
    >>> t2 = lucid.tensor([2.0, 3.0])
    >>> lucid.addcdiv(a, t1, t2, value=0.5)
    tensor([2., 3.5])
    """
    _check_ternary_devices("addcdiv", input, tensor1, tensor2)
    if _promotion.is_integral(_unwrap(tensor1).dtype) and _promotion.is_integral(
        _unwrap(tensor2).dtype
    ):
        raise RuntimeError(
            "Integer division with addcdiv is no longer supported; use floor_divide instead."
        )
    common = _promotion.result_type(*(_unwrap(t) for t in (input, tensor1, tensor2)))
    if _promotion.is_half(common):
        return _in_float32_as(common, partial(addcdiv, value=value), input, tensor1, tensor2)
    input, tensor1, tensor2 = _at_common_dtype(common, input, tensor1, tensor2)
    with _autocast_entry("addcdiv", _unwrap(input), _unwrap(tensor1), _unwrap(tensor2)) as (
        inp,
        t1,
        t2,
    ):
        input, tensor1, tensor2 = _wrap(inp), _wrap(t1), _wrap(t2)
        return input + cast_scalar(common, value, read=ScalarRead.OP_MATH) * tensor1 / tensor2


@_amp_op("mv")
def mv(input: Tensor, vec: Tensor) -> Tensor:
    r"""Matrix-vector product.

    Computes the standard matrix-vector product
    :math:`y = M v`. Equivalent to ``M @ v`` for 2-D / 1-D inputs.

    Parameters
    ----------
    input : Tensor
        2-D matrix of shape ``(M, N)``.
    vec : Tensor
        1-D vector of shape ``(N,)``.

    Returns
    -------
    Tensor
        1-D tensor of shape ``(M,)``.

    Notes
    -----
    Element-wise definition:

    .. math::

        y_i = \sum_{j = 0}^{N - 1} \text{mat}_{ij} \cdot \text{vec}_j.

    Implemented by promoting ``vec`` to a column vector, calling
    :func:`lucid.matmul`, and then squeezing the trailing axis. Dispatches
    to BLAS-2 ``gemv`` on the CPU stream and the matmul kernel on the
    GPU stream.

    Examples
    --------
    >>> import lucid
    >>> M = lucid.tensor([[1., 2.], [3., 4.]])
    >>> v = lucid.tensor([5., 6.])
    >>> lucid.mv(M, v)
    tensor([17., 39.])
    """
    _contract("mv", input)
    return lucid.matmul(input, vec.unsqueeze(-1)).squeeze(-1)


def ger(input: Tensor, vec2: Tensor) -> Tensor:
    r"""Outer product of two 1-D tensors.

    Forwards to :func:`lucid.linalg.outer`. Provided under the legacy BLAS
    name (``ger`` = "general rank-one update") for API parity.

    Parameters
    ----------
    input : Tensor
        1-D tensor of length ``M``.
    vec2 : Tensor
        1-D tensor of length ``N``.

    Returns
    -------
    Tensor
        2-D tensor of shape ``(M, N)`` holding the outer product.

    Notes
    -----
    Mathematical definition:

    .. math::

        \text{out}_{ij} = \text{vec1}_i \cdot \text{vec2}_j.

    The result is always rank-1 (in the linear-algebra sense). Use
    :func:`addr` to perform a rank-1 update in place of an accumulator.

    Examples
    --------
    >>> import lucid
    >>> u = lucid.tensor([1., 2., 3.])
    >>> v = lucid.tensor([4., 5.])
    >>> lucid.ger(u, v)
    tensor([[4., 5.], [8., 10.], [12., 15.]])
    """
    return lucid.linalg.outer(input, vec2)


def vdot(input: Tensor, other: Tensor) -> Tensor:
    r"""Vector dot product (complex-conjugating on the first argument).

    Forwards to :func:`lucid.linalg.dot`. For real tensors this is the
    usual inner product; for complex tensors (when supported) the first
    argument is conjugated, matching NumPy's ``vdot`` convention.

    Parameters
    ----------
    input : Tensor
        1-D tensor.
    other : Tensor
        1-D tensor of the same length as ``input``.

    Returns
    -------
    Tensor
        0-D scalar tensor holding the dot product.

    Notes
    -----
    Mathematical definition (general case):

    .. math::

        \text{out} = \sum_{i = 0}^{N - 1} \overline{a_i} \cdot b_i.

    For real ``input`` this reduces to the standard inner product
    :math:`\sum_i a_i b_i`. Tensors must be 1-D and of equal length.

    Examples
    --------
    >>> import lucid
    >>> a = lucid.tensor([1., 2., 3.])
    >>> b = lucid.tensor([4., 5., 6.])
    >>> lucid.vdot(a, b)
    tensor(32.)
    """
    # ``vdot`` has no row, so under autocast a mixed pair is refused as it is
    # outside, rather than taking ``dot``'s WIDEST Metal row inside.
    _contract("vdot", input)
    with _autocast_suspended(_unwrap(input).device):
        if (
            input.is_complex()
            and input.ndim == 1
            and other.ndim == 1
            and input.shape == other.shape
            and input.dtype == other.dtype
            and input.device == other.device
        ):
            return _la.vecdot(input, other)
        return _la.dot(input, other)


def block_diag(*tensors: Tensor) -> Tensor:
    r"""Construct a block-diagonal matrix from a sequence of blocks.

    Each input is placed on the diagonal of a larger matrix, with zeros
    everywhere off-block. Scalars (0-D) become :math:`1 \times 1` blocks
    and 1-D inputs become :math:`1 \times n` blocks before stacking.

    Parameters
    ----------
    *tensors : Tensor
        One or more 0-, 1-, or 2-D tensors to place on the diagonal,
        in order from top-left to bottom-right.

    Returns
    -------
    Tensor
        2-D block-diagonal matrix of shape
        ``(sum(h_i), sum(w_i))`` where ``h_i, w_i`` are the (promoted)
        block heights and widths.

    Raises
    ------
    ValueError
        If an input has more than two dimensions.

    Notes
    -----
    For blocks :math:`A_1, A_2, \dots, A_k`, the result is

    .. math::

        \operatorname{blockdiag}(A_1, A_2, \dots, A_k) =
        \begin{pmatrix}
            A_1 & 0 & \cdots & 0 \\
            0 & A_2 & \cdots & 0 \\
            \vdots & & \ddots & \vdots \\
            0 & 0 & \cdots & A_k
        \end{pmatrix}.

    Called with zero arguments, returns an empty ``(0, 0)`` matrix.

    The result's dtype is the promotion of the inputs' dtypes as they are
    given, as in ``a * b``: a 0-d tensor ranks below the ones with a
    dimension, so a 0-d ``int16`` beside an ``int8`` vector answers ``int8``.

    Examples
    --------
    >>> import lucid
    >>> A = lucid.tensor([[1., 2.], [3., 4.]])
    >>> B = lucid.tensor([[5.]])
    >>> lucid.block_diag(A, B)
    tensor([[1., 2., 0.], [3., 4., 0.], [0., 0., 5.]])
    """
    if not tensors:
        return lucid.zeros(0, 0)

    common = _promotion.result_type(*(_unwrap(t_i) for t_i in tensors))
    parts: list[Tensor] = []
    for index, t_i in enumerate(tensors):
        if t_i.ndim > 2:
            raise ValueError(
                f"block_diag(): inputs must have 2 or fewer dimensions, but input {index} "
                f"has {t_i.ndim} dimensions"
            )
        if _unwrap(t_i).dtype != common:
            t_i = _wrap(_C_engine.astype(_unwrap(t_i), common))
        if t_i.ndim == 0:
            t_i = t_i.reshape(1, 1)
        elif t_i.ndim == 1:
            t_i = t_i.unsqueeze(0)
        parts.append(t_i)

    total_cols = sum(t_i.shape[1] for t_i in parts)
    rows: list[Tensor] = []
    cum = 0
    for blk in parts:
        h, w = blk.shape
        pieces: list[Tensor] = []
        if cum:
            pieces.append(lucid.zeros(h, cum, dtype=blk.dtype, device=blk.device))
        pieces.append(blk)
        right = total_cols - cum - w
        if right:
            pieces.append(lucid.zeros(h, right, dtype=blk.dtype, device=blk.device))
        rows.append(lucid.cat(pieces, 1))
        cum += w
    return lucid.cat(rows, 0)


def logdet(input: Tensor) -> Tensor:
    """Log-determinant of a square matrix (or batch).

    Returns ``log(det(A))``: NaN where the determinant is negative,
    ``-inf`` where it is zero.  Computed from ``linalg.slogdet``, so it
    stays finite where ``det`` itself would overflow or underflow.
    """
    sign, logabsdet = _la.slogdet(input)
    nan = lucid.full_like(logabsdet, float("nan"))
    return lucid.where(sign < lucid.zeros_like(sign), nan, logabsdet)


__all__ = [
    "addmm",
    "addbmm",
    "baddbmm",
    "addmv",
    "addr",
    "addcmul",
    "addcdiv",
    "mv",
    "ger",
    "vdot",
    "block_diag",
    "logdet",
]

# Bound at runtime, not only for type checking: PEP 649 evaluates a
# function's annotations in its own module globals when something asks
# for them, so a name that exists under ``TYPE_CHECKING`` alone makes
# ``inspect.signature`` raise NameError — which is what help(), an IDE
# and the docs build all call. Imported at the bottom because this
# module is inside the cycle ``Tensor`` closes.
from lucid._tensor.tensor import Tensor
