"""The numerics the norm and variance reductions share.

``var`` / ``std`` (registry adapters), ``var_mean`` / ``std_mean``,
``linalg.vector_norm`` / ``linalg.norm``, ``cdist`` and
``nn.functional.pairwise_distance`` all end in the same three places, and
each used to get one of them wrong on its own:

* **the root of a sum** — ``sqrt(sum)`` and ``sum ** (1/p)`` have an
  infinite slope at zero, so a zero norm or a constant slice's ``std``
  sent ``inf * 0 = nan`` back through autograd.  :func:`_zero_safe_root`
  gives zero there, the subgradient the reference picks;
* **the divisor of a variance** — ``max(N - correction, 0)``, so too few
  elements answer ``nan`` (no spread to divide) or ``inf``, never a
  variance that silently skipped its correction (:func:`_bessel_correct`);
* **the axes** — a dim named twice, or one that is not an integer, is
  refused in the called op's name, rather than counted twice in ``N``
  (:func:`_reduction_axes`; every reduction adapter takes its axes here).

The four variance functions also read their arguments in one place,
:func:`_variance_operands`.
"""

import math
import warnings
from collections.abc import Callable, Sequence

from lucid._operands import _promotion
from lucid._C import engine as _C_engine
from lucid._surface._deprecation import _PACKAGE_DIR
from lucid._dtype import _ENGINE_TO_DTYPE, to_engine_dtype
from lucid._ops._autocast import _autocast_suspended
from lucid._ops._complex_reductions import _complex_logsumexp, _complex_variance
from lucid._ops._dims import _to_axes, _wrap_dims
from lucid._ops._real_lanes import _COMPLEX
from lucid._operands._scalar_args import _as_int
from lucid._operands._tensor_args import require_tensor
from lucid._types import DTypeLike, Scalar

_Impl = _C_engine.TensorImpl


class _ValuesIndices[T](tuple[T, T]):
    """``(values, indices)`` pair returned by order-statistics reductions."""

    @property
    def values(self) -> T:
        return self[0]

    @property
    def indices(self) -> T:
        return self[1]


class _MinMax[T](tuple[T, T]):
    """``(min, max)`` pair returned by :func:`lucid.aminmax`."""

    @property
    def min(self) -> T:
        return self[0]

    @property
    def max(self) -> T:
        return self[1]


# ── Axes ─────────────────────────────────────────────────────────────────────


def _reduction_axes(x_impl: _Impl, dim: object, name: str) -> list[int]:
    """``dim`` as engine axes, refusing a non-integer one or an axis named twice.

    The engine reduces a repeated axis once, so ``sum`` gave the right
    number and ``var`` the wrong one — its element count multiplied the
    axis in twice.  The reference refuses the call; so does this, in the
    name of the public op that was called, by the engine's own dim rule
    (:func:`lucid._ops._dims._wrap_dims` — a 0-d tensor's 0 and -1 are one
    axis).  A float used to truncate (``int(1.5)``) or fail as "not
    iterable".  A 0-d tensor's notional axis is every axis it has (``[]``):
    ``var`` read ``shape[0]`` of it for its divisor and raised
    ``IndexError``.
    """
    axes = _to_axes(dim, name)
    ndim = len(x_impl.shape)
    if len(axes) > 1 or ndim == 0:
        axes = _wrap_dims(axes, ndim, name)
    # That one axis is the whole tensor: the engine's empty list, whose
    # element count the variance divisor reads as 1, not as shape[0].
    return [] if ndim == 0 else axes


# ── Roots and divisors ───────────────────────────────────────────────────────


def _zero_safe_root(s: _Impl, p: float) -> _Impl:
    """``s ** (1/p)`` for ``s >= 0``, with a zero gradient where ``s`` is 0.

    The root's slope is infinite at zero and the sum's gradient there is
    zero, so autograd multiplied them into ``nan``.  Both branches here are
    finite: the root is taken of 1 where ``s`` is 0, and that branch's
    result is then dropped for 0.  A ``nan`` or ``inf`` sum is not 0 and
    passes through as itself.  The values are the plain root's, so a sum
    no gradient will reach takes the plain root.
    """
    if not s.requires_grad:
        return _C_engine.sqrt(s) if p == 2 else _C_engine.pow_scalar(s, 1.0 / p)
    at_zero = _C_engine.equal(s, _C_engine.zeros_like(s))
    safe = _C_engine.where(at_zero, _C_engine.ones_like(s), s)
    # The root of an integer sum is floating, so its zero is taken from it.
    root = _C_engine.sqrt(safe) if p == 2 else _C_engine.pow_scalar(safe, 1.0 / p)
    return _C_engine.where(at_zero, _C_engine.zeros_like(root), root)


#: A set rather than a tuple: the membership test is on every norm's path.
_HALF = frozenset({_C_engine.F16, _C_engine.BF16})

#: The dtypes a real-valued distance or similarity is defined on.
_FLOATING = frozenset({_C_engine.F16, _C_engine.BF16, _C_engine.F32, _C_engine.F64})

#: The dtypes a norm is defined on.
_NORMABLE = _FLOATING | frozenset({_C_engine.C64, _C_engine.C128})


def _require_floating(impl: _Impl, op: str) -> _Impl:
    """``impl``, or a refusal if it is not a real floating-point input to ``op``.

    ``cdist``, ``pdist`` and ``cosine_similarity`` are defined on real
    vectors only; the reference refuses both integer/bool and complex
    inputs.  On Metal ``cdist`` and ``cosine_similarity`` used to run
    their real formulas on complex entries and return complex numbers,
    while the CPU failed later inside ``matmul`` or ``lp_normalize``.
    """
    if impl.dtype not in _FLOATING:
        raise _C_engine.DtypeMismatch(
            f"{op}: expected a floating point tensor as input, "
            f"got {_ENGINE_TO_DTYPE[impl.dtype]}"
        )
    return impl


def _require_normable(impl: _Impl, op: str) -> _Impl:
    """``impl``, or a refusal if it is an integer or bool input to the norm ``op``.

    The integer path answered by accident, differently per order: ``ord``
    2 and 0 came back float32, 1 and ``inf`` in the input's own dtype, and
    every other order raised from deep inside ``pow_scalar``.  A
    ``DtypeMismatch`` is a ``TypeError`` and a ``RuntimeError``, the class
    the reference raises.  ``dtype=`` does not lift the refusal: the
    reference checks the input before any cast.
    """
    if impl.dtype not in _NORMABLE:
        raise _C_engine.DtypeMismatch(
            f"{op}: expected a floating point or complex tensor as input, "
            f"got {_ENGINE_TO_DTYPE[impl.dtype]}"
        )
    return impl


#: The orders that pick an extremum of the magnitudes, with no power or root.  A NaN
#: slice's gradient is zero there (the reference's ``vector_norm(inf)``), not the NaN
#: ``amax`` gives.
_ABS_EXTREMA = {math.inf: _C_engine.max, -math.inf: _C_engine.min}


#: The kernel views the input as a matrix of 32-bit dimensions, so a larger
#: tensor takes the plain graph.
_MAX_KERNEL_NUMEL = 2**31

#: The float dtypes the CPU stream's kernel computes (Metal's is float32 only: it has no float64).
_CPU_KERNEL_DTYPES = frozenset({_C_engine.F32, _C_engine.F64})


def _takes_scaled_kernel(r: _Impl, p: float) -> bool:
    """Whether the range-safe p-norm kernel computes this reduction.

    It serves a finite ``p > 0`` other than 1 — the orders that power the
    entries — of a float32 reduction on either stream and of a float64 one on
    the CPU.  ``sum(r * r)`` flushes a float32 slice below ~1e-19 to zero on
    Metal and overflows one above ~1.8e19, though the norm is an ordinary
    number; the kernel keeps each slice's largest magnitude and divides it out
    in the same pass that reads the data (``backend/gpu/PNorm.h``,
    ``cpu::PNorm``).

    On the CPU the plain graph kept the forward in range but not its
    derivatives: the second derivative of ``(sum |x|^p)^(1/p)`` forms
    ``s^(1/p - 2)`` for ``s = sum |x|^p``, which leaves float32 for a slice
    near 1e-9 or 1e8 at ``p = 3`` (the window narrows as ``p`` grows).  Below
    ``p = 1`` the window is the forward's whole ``2^±100`` and the same second
    derivative is still lost: for a slice near 1e-28 or 1e27 at ``p = 0.5``
    (``inf`` on the CPU, NaN on Metal), over most of 1e-30 .. 1e30 at
    ``p = 0.25``.  The kernel's backward (``PNormBackward``) only forms ratios
    ``|x| / N`` in [0, 1], on both streams and at every derivative order.
    ``p = 2`` stays on the plain graph on the CPU: its root's derivatives are
    in ``N``, not in ``s``, so they keep their range wherever the forward does,
    and ``mul`` + ``sum`` are vDSP passes the kernel's scalar loop does not
    beat on a large slice.

    The reduction's axes take no part: an empty list reduces every axis, as it
    does for the plain graph, and a 0-d input is its own magnitude, so the
    ``dim=()`` and ``dim=[]`` spellings and a scalar keep the kernel's
    derivatives too.
    ``p = 1`` is a sum of magnitudes that powers nothing, ``p <= 0`` counts
    entries or divides by them, and the extrema of ``p = ±inf`` power nothing at
    all.  A compile trace on the GPU records the kernel as the ``p_norm`` node,
    which the compiled graph lowers to the same scaled form
    (``compile/OpEmitters/reduce/Reduction.mm``, a quasi-norm's with its own
    terms, root and slope: ``_ScaledPNorm.h``); a
    trace of a CPU tensor takes the plain graph, as Core ML has no emitter for
    the node.  A phantom tensor has no kernel to run and takes the plain graph
    too, and so does a 0-d tensor in a trace: the node's emitter has no scalar
    variant.
    """
    if not p > 0.0 or p == 1.0 or math.isinf(p):
        return False
    if r.device == _C_engine.Device.GPU:
        return (
            r.dtype == _C_engine.F32
            and not r.is_phantom
            and 0 < r.numel() < _MAX_KERNEL_NUMEL
            # The compiled graph's ``p_norm`` emitter has no 0-d variant.
            and (_C_engine.compile.current_tracer() is None or len(r.shape) > 0)
        )
    return (
        p != 2.0
        and r.dtype in _CPU_KERNEL_DTYPES
        and not r.is_phantom
        and 0 < r.numel() < _MAX_KERNEL_NUMEL
        and _C_engine.compile.current_tracer() is None
    )


def _p_norm(r: _Impl, p: float, axes: list[int], keepdim: bool) -> _Impl:
    """``(sum |r|^p)^(1/p)`` over ``axes`` for a real ``r`` and ``p != 0``.

    Its gradient is zero wherever the norm is — the subgradient the
    reference picks — and nowhere ``nan``.  The root's slope is infinite at
    a zero sum (:func:`_zero_safe_root`), and for ``p < 1`` so is
    ``|r|^p``'s at a zero entry; both used to meet a zero factor in
    autograd and leave ``nan`` behind.

    A half input reduces in float32 and answers in its own dtype, as the
    reference's op-math does: the sum of squares of 65 536 ones is already
    past float16's largest finite value, so the norm 256 came back ``inf``.
    """
    if r.dtype in _HALF:
        out = _p_norm(_C_engine.astype(r, _C_engine.F32), p, axes, keepdim)
        return _C_engine.astype(out, r.dtype)
    if p in _ABS_EXTREMA:
        return _ABS_EXTREMA[p](_C_engine.abs(r), axes, keepdim, _C_engine.ExtremumNanGrad.ZERO)
    if p == 1:
        return _C_engine.sum(_C_engine.abs(r), axes, keepdim)
    if _takes_scaled_kernel(r, p):
        return _C_engine.linalg.p_norm(r, p, axes, keepdim)
    if p == 2:
        # r² = |x|² for a real r, one product cheaper than ``abs`` first.
        return _zero_safe_root(_C_engine.sum(_C_engine.mul(r, r), axes, keepdim), 2)
    return _general_p_norm(r, p, axes, keepdim)


def _general_p_norm(r: _Impl, p: float, axes: list[int], keepdim: bool) -> _Impl:
    """:func:`_p_norm` for an order that is none of ``±inf``, 1 or 2: powers, a sum, a root."""
    magnitude = _C_engine.abs(r)
    if p > 1 or not magnitude.requires_grad:
        powered = _C_engine.pow_scalar(magnitude, p)
    else:
        # A zero entry contributes 0 to the sum (``inf`` for p < 0, which
        # makes the norm 0) and nothing to the gradient.
        nonzero = _truth_mask(magnitude)
        safe = _C_engine.where(nonzero, magnitude, _C_engine.ones_like(magnitude))
        raised = _C_engine.pow_scalar(safe, p)
        fill = _C_engine.full_like(raised, 0.0 if p > 0 else math.inf)
        powered = _C_engine.where(nonzero, raised, fill)
    s = _C_engine.sum(powered, axes, keepdim)
    if p > 0:
        return _zero_safe_root(s, p)
    return _C_engine.pow_scalar(s, 1.0 / p)


def _bessel_correct(
    result_impl: _Impl, x_impl: _Impl, axes_list: Sequence[int], correction: float, name: str
) -> _Impl:
    """Turn the engine's ``sum / N`` variance into ``sum / max(N - correction, 0)``.

    With ``N <= correction`` the divisor is 0, as the reference has it: a
    slice with no spread answers ``0 / 0 = nan`` and one with spread
    ``inf``.  The correction used to be skipped there instead, so
    ``var([5.])`` answered 0.  An empty reduction is ``nan`` for any
    correction — the engine's CPU kernel answers 0 for it, Metal ``nan``,
    and scaling by ``inf`` sends both to ``nan``.

    With ``N < correction`` the reference's gradient still divides by the
    negative ``N - correction``, so it is finite under a ``nan`` / ``inf``
    value.  The value here is the forward's and the slope is that one, so
    a loss summed over many slices is not poisoned by a ``nan`` gradient
    the reference does not give.  A divisor of 0 or less warns, as the
    reference's does, in the name of the op ``name`` that was called.
    """
    shape = x_impl.shape
    n = math.prod([shape[a] for a in axes_list] if axes_list else shape)
    if correction == 0 and n > 0:
        return result_impl
    dof = n - correction
    if dof > 0:
        return _scale(result_impl, n / dof)
    warnings.warn(
        f"{name}(): degrees of freedom is <= 0. Correction should be strictly "
        "less than the reduction factor (input numel divided by output numel).",
        UserWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    undivided = _scale(result_impl, math.inf)
    if dof == 0 or not result_impl.requires_grad:
        return undivided
    slope = _scale(result_impl, n / dof)
    detached = _C_engine.sub(undivided.data_alias(), slope.data_alias())
    return _C_engine.add(slope, detached)


def _scale(impl: _Impl, factor: float) -> _Impl:
    """``impl * factor``, the factor a 0-d constant of ``impl``'s dtype and device.

    0-d rather than ``impl``'s shape: it broadcasts, and a full-size
    constant cost an allocation and a fill the size of the result.
    """
    factor_t = _C_engine.full([], factor, impl.dtype, impl.device)
    return _C_engine.mul(impl, factor_t)


# ── var / std arguments ──────────────────────────────────────────────────────

_VAR_KEYWORDS = frozenset({"dim", "unbiased", "keepdim", "correction"})


def _as_correction(name: str, value: object) -> float:
    """``value`` as a ``correction``: a real number, a bool as 1 or 0."""
    num = _promotion.as_number(value)
    if isinstance(num, (int, float)):
        return float(num)
    raise TypeError(f"{name}(): correction must be a number, got {type(value).__name__}")


def _variance_operands(
    name: str, args: tuple[object, ...], kwargs: dict[str, object]
) -> tuple[object, float, bool]:
    """``(dim, correction, keepdim)`` from any spelling of a variance call.

    The one reading of ``var`` / ``std`` / ``var_mean`` / ``std_mean``'s
    arguments.  The reference spellings are ``f(input, dim, unbiased,
    keepdim)``, ``f(input, unbiased)`` and keywords for the rest, so a bool
    where the ``dim`` goes is ``unbiased`` — it used to reduce axis 0 or 1 —
    and a third positional argument is ``unbiased``, never ``keepdim``.
    A number rather than a bool after ``dim`` is a ``correction``, as
    ``var_mean(x, dim, correction)`` has always been spelled.
    """
    unknown = sorted(set(kwargs) - _VAR_KEYWORDS)
    if unknown:
        raise TypeError(f"{name}() got an unexpected keyword argument {unknown[0]!r}")
    if len(args) > 3:
        raise TypeError(
            f"{name}() takes at most 4 positional arguments but " f"{len(args) + 1} were given"
        )
    names: tuple[str, ...]
    if args and isinstance(_promotion.as_builtin(args[0]), bool):
        if len(args) > 1:
            raise TypeError(
                f"{name}(input, unbiased) takes no further positional arguments; "
                f"pass dim and keepdim by keyword"
            )
        names = ("unbiased",)
    else:
        bias = (
            "unbiased"
            if len(args) < 2 or isinstance(_promotion.as_builtin(args[1]), bool)
            else "correction"
        )
        names = ("dim", bias, "keepdim")[: len(args)]
    bound = dict(kwargs)
    for key, value in zip(names, args, strict=True):
        if key in bound:
            raise TypeError(f"{name}() got multiple values for argument {key!r}")
        bound[key] = value
    unbiased = bound.get("unbiased")
    given = bound.get("correction")
    if unbiased is not None:
        correction = 1.0 if unbiased else 0.0
    else:
        correction = 1.0 if given is None else _as_correction(name, given)
    return bound.get("dim"), correction, bool(bound.get("keepdim", False))


def _corrected_variance(
    x_impl: _Impl, axes: list[int], correction: float, keepdim: bool, name: str
) -> _Impl:
    """The variance over ``axes`` divided by ``max(N - correction, 0)``.

    ``_C_engine.var`` returns ``F32`` for half inputs while reading ``x_impl``
    at its native half width, so ``var``, ``std``, ``var_mean`` and ``std_mean``
    evaluate in float32 opmath without a float32 widening copy of ``x_impl``
    and round back to the half dtype once at the caller's boundary.
    """
    if x_impl.dtype in _COMPLEX:
        biased = _complex_variance(x_impl, axes, keepdim)  # a real tensor
    else:
        biased = _C_engine.var(x_impl, axes, keepdim)
    return _bessel_correct(biased, x_impl, axes, correction, name)


def _variance(
    name: str, x_impl: _Impl, args: tuple[object, ...], kwargs: dict[str, object]
) -> _Impl:
    """The corrected variance a ``var`` / ``std`` call asks for."""
    if (
        not kwargs
        and len(args) < 2
        and not (args and isinstance(_promotion.as_builtin(args[0]), bool))
    ):
        # ``x.var()`` / ``x.var(dim)``: nothing to parse.
        dim: object = args[0] if args else None
        correction, keepdim = 1.0, False
    else:
        dim, correction, keepdim = _variance_operands(name, args, kwargs)
    axes = _reduction_axes(x_impl, dim, name)
    return _corrected_variance(x_impl, axes, correction, keepdim, name)


def _var_adapter(input: _Impl, *args: object, **kwargs: object) -> _Impl:
    """var(input, dim=None, unbiased=None, keepdim=False, *, correction=1).

    The parameters after ``input`` stay open because the reference's
    overloads bind the second one by type — a bool there is ``unbiased``,
    anything else ``dim`` — see :func:`_variance_operands`.
    """
    out = _variance("var", input, args, kwargs)
    return _C_engine.astype(out, input.dtype) if input.dtype in _HALF else out


def _std_adapter(input: _Impl, *args: object, **kwargs: object) -> _Impl:
    """std(input, dim=None, unbiased=None, keepdim=False, *, correction=1).

    The square root of :func:`_var_adapter`'s variance, with a zero
    gradient where that variance is 0 (a constant slice).
    """
    out = _zero_safe_root(_variance("std", input, args, kwargs), 2)
    return _C_engine.astype(out, input.dtype) if input.dtype in _HALF else out


def _run_with_dtype(
    x_impl: _Impl,
    dtype: DTypeLike | None,
    call: Callable[[_Impl], _Impl],
    *,
    op: str,
    inexact_only: bool = False,
    floating_only: bool = False,
) -> _Impl:
    """Cast ``x_impl`` to ``dtype`` before ``call`` when ``dtype`` is given.

    Suspends autocast while evaluating ``call`` so an explicit ``dtype=``
    overrides the active autocast policy, and narrows the output back to
    ``target`` when an integer reduction kernel widens narrow ints to int64.
    """
    if dtype is None:
        return call(x_impl)
    target = to_engine_dtype(dtype)
    if floating_only and target not in _FLOATING:
        raise _C_engine.NotImplementedError(f"{op}: not implemented for {_ENGINE_TO_DTYPE[target]}")
    if inexact_only and _promotion.is_integral(target):
        raise _C_engine.DtypeMismatch(
            f"{op}(): could not infer output dtype. Optional dtype must be "
            f"either a floating point or complex dtype. Got: {_ENGINE_TO_DTYPE[target]}"
        )
    cast_impl = _C_engine.astype(x_impl, target) if x_impl.dtype != target else x_impl
    with _autocast_suspended(cast_impl.device):
        out = call(cast_impl)
    return _C_engine.astype(out, target) if out.dtype != target else out


def _sum_adapter(
    x_impl: _Impl,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: DTypeLike | None = None,
) -> _Impl:
    """sum(x, dim=None, keepdim=False, *, dtype=None)."""
    axes = _reduction_axes(x_impl, dim, "sum")
    return _run_with_dtype(
        x_impl, dtype, lambda xi: _C_engine.sum(xi, axes, bool(keepdim)), op="sum"
    )


def _mean_adapter(
    x_impl: _Impl,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: DTypeLike | None = None,
) -> _Impl:
    """mean(x, dim=None, keepdim=False, *, dtype=None)."""
    axes = _reduction_axes(x_impl, dim, "mean")
    return _run_with_dtype(
        x_impl,
        dtype,
        lambda xi: _C_engine.mean(xi, axes, bool(keepdim)),
        op="mean",
        inexact_only=True,
    )


def _prod_adapter(
    x_impl: _Impl,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: DTypeLike | None = None,
) -> _Impl:
    """prod(x, dim=None, keepdim=False, *, dtype=None)."""
    axes = _reduction_axes(x_impl, dim, "prod")
    return _run_with_dtype(
        x_impl, dtype, lambda xi: _C_engine.prod(xi, axes, bool(keepdim)), op="prod"
    )


def _cumsum_adapter(x_impl: _Impl, dim: int, *, dtype: DTypeLike | None = None) -> _Impl:
    """cumsum(x, dim, *, dtype=None)."""
    axis = _as_int("cumsum", "dim", dim)
    return _run_with_dtype(x_impl, dtype, lambda xi: _C_engine.cumsum(xi, axis), op="cumsum")


def _cumprod_adapter(x_impl: _Impl, dim: int, *, dtype: DTypeLike | None = None) -> _Impl:
    """cumprod(x, dim, *, dtype=None)."""
    axis = _as_int("cumprod", "dim", dim)
    return _run_with_dtype(x_impl, dtype, lambda xi: _C_engine.cumprod(xi, axis), op="cumprod")


def _cumext_adapter(
    op: str, engine_fn: Callable[[_Impl, int], _Impl], x_impl: _Impl, dim: int = -1
) -> _ValuesIndices[_Impl]:
    """Shared body of ``cummax`` and ``cummin``: ``(values, indices)`` along ``dim``.

    A float output is gathered at its own index, so the values-gradient
    reaches the element the index names (the later of a tie) -- the engine
    scan alone credits the earlier one, which disagrees with the indices.
    """
    axis = _as_int(op, "dim", dim)
    values = engine_fn(x_impl, axis)
    shape = list(x_impl.shape)
    ndim = len(shape)
    if ndim == 0 or math.prod(shape) == 0 or x_impl.is_phantom:
        return _ValuesIndices((values, _C_engine.zeros(shape, _C_engine.I64, x_impl.device)))
    d = axis + ndim if axis < 0 else axis
    hit = _C_engine.equal(x_impl, values)
    if not _promotion.is_integral(x_impl.dtype):
        hit = _C_engine.logical_or(hit, _C_engine.isnan(x_impl))
    if _C_engine.compile.current_tracer() is not None:
        ones = _C_engine.ones_like(_C_engine.astype(hit, _C_engine.I64))
        pos = _C_engine.sub(_C_engine.cumsum(ones, d), ones)
        zero = _C_engine.zeros_like(ones)
    else:
        n = shape[d]
        pos_shape = [n if i == d else 1 for i in range(ndim)]
        pos = _C_engine.reshape(
            _C_engine.arange(0.0, float(n), 1.0, _C_engine.I64, x_impl.device), pos_shape
        )
        zero = _C_engine.zeros([], _C_engine.I64, x_impl.device)
    indices = _C_engine.cummax(_C_engine.where(hit, pos, zero), d)
    if not _promotion.is_integral(x_impl.dtype):
        values = _C_engine.gather(x_impl, indices, d)
    return _ValuesIndices((values, indices))


def _cummax_adapter(x_impl: _Impl, dim: int) -> _ValuesIndices[_Impl]:
    """cummax(x, dim) — ``(values, indices)`` along ``dim``."""
    return _cumext_adapter("cummax", _C_engine.cummax, x_impl, dim)


def _cummin_adapter(x_impl: _Impl, dim: int) -> _ValuesIndices[_Impl]:
    """cummin(x, dim) — ``(values, indices)`` along ``dim``."""
    return _cumext_adapter("cummin", _C_engine.cummin, x_impl, dim)


def _softmax_adapter(x_impl: _Impl, dim: int, dtype: DTypeLike | None = None) -> _Impl:
    """softmax(x, dim, dtype=None)."""
    axis = _as_int("softmax", "dim", dim)
    return _run_with_dtype(
        x_impl, dtype, lambda xi: _C_engine.softmax(xi, axis), op="softmax", floating_only=True
    )


def _softmin_adapter(x_impl: _Impl, dim: int = -1, dtype: DTypeLike | None = None) -> _Impl:
    """softmin(x, dim=-1, dtype=None)."""
    axis = _as_int("softmin", "dim", dim)
    return _run_with_dtype(
        _C_engine.neg(x_impl),
        dtype,
        lambda xi: _C_engine.softmax(xi, axis),
        op="softmin",
        floating_only=True,
    )


def _log_softmax_adapter(x_impl: _Impl, dim: int, dtype: DTypeLike | None = None) -> _Impl:
    """log_softmax(x, dim, dtype=None)."""
    axis = _as_int("log_softmax", "dim", dim)
    return _run_with_dtype(
        x_impl,
        dtype,
        lambda xi: _C_engine.log_softmax(xi, axis),
        op="log_softmax",
        floating_only=True,
    )


def _extreme_adapter(
    name: str,
    val_fn: Callable[[_Impl, list[int], bool, _C_engine.ExtremumNanGrad], _Impl],
    idx_fn: Callable[[_Impl, int, bool], _Impl],
    x_impl: _Impl,
    dim: object,
    keepdim: object,
) -> _Impl | _ValuesIndices[_Impl]:
    """Shared body of ``max`` and ``min``'s reductions.

    With an int ``dim`` a float result is gathered at the returned index, so
    a tie sends its whole gradient to that index (the first extremum), as the
    reference does.  The tuple/``None`` reductions keep the engine's even
    split across every extremum.  A slice holding a NaN gives the gradient to
    its NaN elements when ``dim`` is ``None`` (the reference's ``max()``) and
    NaN to the whole slice for a tuple, the ``amax`` rule.
    """
    axes = _reduction_axes(x_impl, dim, name)
    if dim is None:
        return val_fn(x_impl, axes, bool(keepdim), _C_engine.ExtremumNanGrad.ELEMENT)
    if isinstance(dim, Sequence):
        return val_fn(x_impl, axes, bool(keepdim), _C_engine.ExtremumNanGrad.SLICE)
    axis = axes[0] if axes else 0
    idx_in = _C_engine.astype(x_impl, _C_engine.I8) if x_impl.dtype == _C_engine.Bool else x_impl
    if not axes or _promotion.is_integral(x_impl.dtype):
        values = val_fn(x_impl, axes, bool(keepdim), _C_engine.ExtremumNanGrad.ELEMENT)
        return _ValuesIndices((values, idx_fn(idx_in, axis, bool(keepdim))))
    kept = idx_fn(idx_in, axis, True)
    picked = _C_engine.gather(x_impl, kept, axis)
    if keepdim:
        return _ValuesIndices((picked, kept))
    return _ValuesIndices((_C_engine.squeeze(picked, axis), _C_engine.squeeze(kept, axis)))


# ── max / min overloads ──────────────────────────────────────────────────────

_EXTREMUM_KEYWORDS = frozenset({"dim", "keepdim", "other"})


def _axis_of(value: object) -> object:
    """``value``, a 0-d integer tensor read as the ``int`` it holds, as ``__index__`` reads it.

    The reference takes such a tensor for ``dim`` (never a float, a bool or a tensor with a
    dimension); any other tensor comes back unchanged, for the caller to refuse.
    """
    impl = _promotion.try_unwrap(value)
    if impl is not None and not impl.shape and _promotion.is_integer(impl.dtype):
        return int(impl.item())
    return value


def _extremum_reduction(
    name: str, args: tuple[object, ...], kwargs: dict[str, object]
) -> tuple[object, object]:
    """``(dim, keepdim)`` of a ``max`` / ``min`` reduction, whichever way it was spelled."""
    count = len(args)
    if kwargs:
        if count and "dim" in kwargs:
            raise TypeError(f"{name}() got multiple values for argument 'dim'")
        if count > 1 and "keepdim" in kwargs:
            raise TypeError(f"{name}() got multiple values for argument 'keepdim'")
    dim = _axis_of(args[0] if count else kwargs.get("dim"))
    keepdim = args[1] if count > 1 else kwargs.get("keepdim", False)
    if _promotion.try_unwrap(dim) is not None:
        raise TypeError(f"{name}(): argument 'dim' must be int, not Tensor")
    if _promotion.try_unwrap(keepdim) is not None:
        raise TypeError(f"{name}(): argument 'keepdim' must be bool, not Tensor")
    return dim, keepdim


def _extremum_operands(
    name: str, args: tuple[object, ...], kwargs: dict[str, object]
) -> tuple[_Impl | None, object, object]:
    """``(other, dim, keepdim)`` from any spelling of a ``max`` / ``min`` call.

    The one reading of the arguments after ``input``.  The reference's
    overloads are ``f(input)``, ``f(input, dim, keepdim=False)`` and
    ``f(input, other)``, told apart by what the second argument is: a tensor,
    alone in its place or as ``other=``, is the other operand of the
    elementwise form, which takes nothing more; anything else is ``dim``.
    A 0-d integer tensor is also a ``dim`` — as ``dim=`` or, with ``keepdim``
    after it, in the second place — as ``__index__`` reads it; any other
    tensor as ``dim`` is refused, as is a tensor ``keepdim``, and ``other=``
    takes a tensor only.  ``other`` is ``None`` for a reduction.
    """
    count = len(args)
    if count > 2:
        raise TypeError(
            f"{name}() takes from 1 to 3 positional arguments but {count + 1} were given"
        )
    if kwargs and not kwargs.keys() <= _EXTREMUM_KEYWORDS:
        unknown = sorted(kwargs.keys() - _EXTREMUM_KEYWORDS)
        raise TypeError(f"{name}() got an unexpected keyword argument {unknown[0]!r}")
    other = _promotion.try_unwrap(args[0]) if count else None
    if other is None and kwargs and "other" in kwargs:
        require_tensor(name, "other", kwargs["other"])
        other = _promotion.try_unwrap(kwargs["other"])
    if other is None:
        return (None, *_extremum_reduction(name, args, kwargs))
    if count + len(kwargs) > 1:
        if "other" not in kwargs and isinstance(_axis_of(args[0]), int):
            # ``max(x, tensor(1), True)``: with a second argument the reference reads the
            # 0-d integer tensor as the ``dim`` it can only be.
            return (None, *_extremum_reduction(name, args, kwargs))
        raise TypeError(
            f"{name}(input, other) is the elementwise {name} and takes no dim, "
            f"keepdim or further argument"
        )
    return other, None, False


def _make_extremum_adapter(
    name: str,
    val_fn: Callable[[_Impl, list[int], bool, _C_engine.ExtremumNanGrad], _Impl],
    idx_fn: Callable[[_Impl, int, bool], _Impl],
    elementwise: Callable[[_Impl, _Impl], _Impl],
) -> Callable[..., _Impl | _ValuesIndices[_Impl]]:
    """The adapter of ``max`` / ``min``: a reduction, or ``elementwise`` of two tensors.

    ``max(input, other)`` is ``maximum(input, other)`` and ``min(input, other)``
    is ``minimum(input, other)``: ``elementwise`` is that op's own adapter, which
    the registry hands over because this module sits below it, so the
    promotion, broadcasting, NaN rule and gradient are that function's.  The
    parameters after ``input`` stay open because the overloads bind the
    second one by type — see :func:`_extremum_operands`.
    """

    def _adapter(input: _Impl, *args: object, **kwargs: object) -> _Impl | _ValuesIndices[_Impl]:
        plain = not kwargs and len(args) < 2 and isinstance(input, _Impl)
        if plain and (not args or _promotion.try_unwrap(args[0]) is None):
            # ``max(x)`` / ``max(x, dim)``: the reductions nothing needs parsed for.
            return _extreme_adapter(name, val_fn, idx_fn, input, args[0] if args else None, False)
        if not isinstance(input, _Impl):  # a free function admits a number in slot 0
            require_tensor(name, "input", input, 0)
        other, dim, keepdim = _extremum_operands(name, args, kwargs)
        if other is not None:
            return elementwise(input, other)
        return _extreme_adapter(name, val_fn, idx_fn, input, dim, keepdim)

    _adapter.__name__ = name
    _adapter.__doc__ = f"{name}(input), {name}(input, dim, keepdim=False) or {name}(input, other)."
    return _adapter


def _flat_arg_reduce(
    engine_fn: Callable[[_Impl, int, bool], _Impl], name: str, x_impl: _Impl, keepdim: bool
) -> _Impl:
    """``dim=None``: the index into the flattened tensor, as documented."""
    shape = list(x_impl.shape)
    if math.prod(shape) == 0:
        raise IndexError(
            f"{name}(): Expected reduction dim to be specified for input.numel() == 0."
        )
    out = engine_fn(_C_engine.reshape(x_impl, [-1]), 0, False)
    return _C_engine.reshape(out, [1] * len(shape)) if keepdim else out


def _argmax_adapter(x_impl: _Impl, dim: int | None = None, keepdim: bool = False) -> _Impl:
    """argmax(x, dim=None, keepdim=False)."""
    if dim is None:
        return _flat_arg_reduce(_C_engine.argmax, "argmax", x_impl, bool(keepdim))
    return _C_engine.argmax(x_impl, _as_int("argmax", "dim", dim), bool(keepdim))


def _argmin_adapter(x_impl: _Impl, dim: int | None = None, keepdim: bool = False) -> _Impl:
    """argmin(x, dim=None, keepdim=False)."""
    if dim is None:
        return _flat_arg_reduce(_C_engine.argmin, "argmin", x_impl, bool(keepdim))
    return _C_engine.argmin(x_impl, _as_int("argmin", "dim", dim), bool(keepdim))


def _truth_mask(a_impl: _Impl) -> _Impl:
    """Element-wise boolean truth mask (subnormal-preserving on Metal)."""
    if a_impl.dtype == _C_engine.Bool:
        return a_impl
    if a_impl.dtype in (_C_engine.C64, _C_engine.C128):
        return _C_engine.logical_or(
            _C_engine.astype(_C_engine.real(a_impl), _C_engine.Bool),
            _C_engine.astype(_C_engine.imag(a_impl), _C_engine.Bool),
        )
    return _C_engine.astype(a_impl, _C_engine.Bool)


def _truth_count(a_impl: _Impl, axes: list[int], keepdim: bool, falsy: bool) -> _Impl:
    """How many entries along ``axes`` are non-zero (``falsy``: are zero)."""
    truth = _truth_mask(a_impl)
    if falsy:
        truth = _C_engine.logical_not(truth)
    return _C_engine.sum(truth, axes, keepdim)


def _logical_reduce(
    name: str, a_impl: _Impl, dim: int | Sequence[int] | None, keepdim: bool
) -> _Impl:
    """``any`` / ``all`` over ``dim`` — ``all`` is "no entry is zero"."""
    if dim is None and not keepdim:
        return _C_engine.any(a_impl) if name == "any" else _C_engine.all(a_impl)
    axes = _reduction_axes(a_impl, dim, name)
    counted = _truth_count(a_impl, axes, bool(keepdim), falsy=name == "all")
    none = _C_engine.equal(counted, _C_engine.zeros_like(counted))
    return none if name == "all" else _C_engine.logical_not(none)


def _any_adapter(
    a_impl: _Impl, dim: int | Sequence[int] | None = None, keepdim: bool = False
) -> _Impl:
    """any(input, dim=None, keepdim=False) — whether some entry is non-zero."""
    return _logical_reduce("any", a_impl, dim, keepdim)


def _all_adapter(
    a_impl: _Impl, dim: int | Sequence[int] | None = None, keepdim: bool = False
) -> _Impl:
    """all(input, dim=None, keepdim=False) — whether every entry is non-zero."""
    return _logical_reduce("all", a_impl, dim, keepdim)


def _logsumexp_adapter(a_impl: _Impl, dim: int | Sequence[int], keepdim: bool = False) -> _Impl:
    """logsumexp(a, dim, keepdim=False) — ``dim`` is one axis or a sequence of axes."""
    if dim is None:
        raise TypeError("logsumexp(): argument 'dim' must be int or tuple of ints, not NoneType")
    axes = _reduction_axes(a_impl, dim, "logsumexp")
    if _promotion.is_integral(a_impl.dtype):
        a_impl = _C_engine.astype(a_impl, to_engine_dtype(None))
    elif a_impl.dtype in _COMPLEX:
        return _complex_logsumexp(a_impl, axes, bool(keepdim))
    return _C_engine.logsumexp(a_impl, axes, bool(keepdim))


def _to_truth_operand(x: _Impl | Scalar) -> _Impl | bool:
    if isinstance(x, _C_engine.TensorImpl):
        return _truth_mask(x)
    return bool(_promotion.as_number(x))


def _make_logical_adapter(engine_fn: Callable[[_Impl, _Impl], _Impl]) -> Callable[..., _Impl]:
    """Wrap a binary logical engine op with subnormal-preserving truth masks."""
    from lucid._dispatch import _binary_operands
    from lucid._ops._adapters import _BINARY_SIGNATURE

    name = getattr(engine_fn, "__name__", "_logical_adapter")

    def _adapter(input: _Impl, other: _Impl, /) -> _Impl:
        a, b = _binary_operands(_to_truth_operand(input), _to_truth_operand(other))
        return engine_fn(a, b)

    _adapter.__doc__ = getattr(engine_fn, "__doc__", None)
    _adapter.__name__ = name
    _adapter.__dict__["__signature__"] = _BINARY_SIGNATURE
    return _adapter


def _logical_not_adapter(input: _Impl) -> _Impl:
    """logical_not(input) — subnormal-preserving boolean negation."""
    return _C_engine.logical_not(_truth_mask(input))
