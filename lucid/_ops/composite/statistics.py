"""Statistical composite ops: quantile, cov, corrcoef, cdist, bincount,
multinomial, poisson and the histogram family."""

import math
import struct
from typing import Sequence, TYPE_CHECKING

import lucid
from lucid._operands import _promotion
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._operands._scalar_args import _as_float, _as_int
from lucid._ops._autocast import _autocast_entry
from lucid._ops._bool_refusal import refuse, refuse_bool, refuse_complex, refuse_half, refuse_unlike
from lucid._types import DeviceLike, DTypeLike
from lucid._ops.composite._binning import (
    _axis_ranges,
    _density,
    _outer_range,
    _uniform_bucket,
    _uniform_edges,
    _weighted_counts,
)
from lucid._ops.composite._euclidean import _euclidean_cdist
from lucid._ops.composite.indexing import _scatter_add
from lucid._ops._dims import _wrap_dim
from lucid._ops._reduce import (
    _HALF,
    _corrected_variance,
    _p_norm,
    _reduction_axes,
    _require_floating,
    _truth_mask,
    _variance_operands,
    _zero_safe_root,
)
from lucid._operands._scalar_cast import number_arguments

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

# ── quantile helpers ──────────────────────────────────────────────────────────


def _to_float32(value: float) -> float:
    """``value`` rounded to the nearest float32."""
    return float(struct.unpack("f", struct.pack("f", value))[0])


def _position(q: float, n: int, single: bool) -> float:
    """Where quantile ``q`` falls among ``n`` sorted samples, in the input's precision.

    The reference computes it in the input's dtype, so a ``q`` that lands on a sample in
    float32 (``single``) is not a hair past it in a double.
    """
    return _to_float32(_to_float32(q) * (n - 1)) if single else q * (n - 1)


def _tracked_weights(held: Sequence[_C_engine.TensorImpl]) -> list[Tensor] | None:
    """``q``'s elements as tensors when it requires grad, else ``None``.

    ``held`` is the operands past the input: ``q`` when it is a tensor, after the cast.
    """
    if not held or not held[0].requires_grad:
        return None
    q = _wrap(held[0])
    return [q] if q.ndim == 0 else [q[i] for i in range(q.shape[0])]


def _mix(low: Tensor, high: Tensor, frac: Tensor | float) -> Tensor:
    """``low`` and ``high`` mixed linearly by ``frac``, as :func:`lucid.lerp` mixes them.

    The reference mixes with its own ``lerp``, so an infinite sample answers what that does:
    ``inf - inf``, a NaN, from ``frac = 0.5`` up.  A ``frac`` that tracks gradients (``q``
    requires grad) takes none from a NaN sample: the lane is masked by the caller, and
    ``0 * nan`` would still reach ``q.grad``.
    """
    if isinstance(frac, lucid.Tensor) and frac.requires_grad:
        frac = lucid.where(lucid.isnan(low) | lucid.isnan(high), frac.detach(), frac)
    return low.lerp(high, frac)


def _quantile_sorted(
    sorted_x: Tensor,
    q_list: Sequence[float],
    dim: int | None,
    keepdim: bool,
    interpolation: str,
    n: int,
    weights: Sequence[Tensor] | None = None,
) -> list[Tensor]:
    """Core quantile computation on an already-sorted tensor.

    ``weights`` is ``q_list`` as tensors that require grad, when ``q`` does: the linear
    rule's mixing fraction is then differentiated with respect to them.
    """
    results = []
    for k, qi in enumerate(q_list):
        idx_f = _position(qi, n, sorted_x.dtype == lucid.float32)
        lo = int(math.floor(idx_f))
        hi = int(math.ceil(idx_f))
        frac: Tensor | float = idx_f - lo
        if weights is not None:
            # The same value, with the slope ``n - 1`` of the position in ``q``.
            frac = (weights[k] - weights[k].detach()) * (n - 1) + frac

        if dim is None:
            val_lo = sorted_x[lo]
            val_hi = sorted_x[hi]
        else:
            lo_t = lucid.tensor([lo], dtype=lucid.int64, device=sorted_x.device)
            hi_t = lucid.tensor([hi], dtype=lucid.int64, device=sorted_x.device)
            val_lo = sorted_x.index_select(dim, lo_t).squeeze(dim)
            val_hi = sorted_x.index_select(dim, hi_t).squeeze(dim)

        if interpolation == "linear":
            val = _mix(val_lo, val_hi, frac)
        elif interpolation == "lower":
            val = val_lo
        elif interpolation == "higher":
            val = val_hi
        elif interpolation == "midpoint":
            val = _mix(val_lo, val_hi, 0.5)
        elif interpolation == "nearest":
            val = (
                sorted_x[round(idx_f)]
                if dim is None
                else sorted_x.index_select(
                    dim, lucid.tensor([round(idx_f)], dtype=lucid.int64, device=sorted_x.device)
                ).squeeze(dim)
            )
        else:
            raise ValueError(f"Unknown interpolation method: {interpolation!r}")

        if keepdim and dim is not None:
            val = val.unsqueeze(dim)
        results.append(val)
    return results


def _nanquantile_along(
    sorted_x: Tensor,
    counts: Tensor,
    q_list: Sequence[float | Tensor],
    dim: int,
    keepdim: bool,
    interpolation: str,
) -> list[Tensor]:
    """Quantile along ``dim`` where each slice has its own valid count.

    ``_quantile_sorted`` takes a single integer ``n``, which is all a
    NaN-free quantile needs.  A NaN-aware one does not have that: slice
    ``i`` may have five valid entries where slice ``j`` has six, and the
    position ``q * (n - 1)`` differs per slice.  Collapsing the counts to
    one number — the mean, rounded down — is what this replaces, and it
    was wrong for *every* slice rather than only the ones holding a NaN,
    since the mean is nobody's count.

    ``counts`` is the per-slice valid count with ``dim`` kept at size 1.
    The sort put every NaN after the numbers, so index ``n - 1`` is the
    largest real value — and a slice with no number reads its first NaN
    at index 0, which is its answer and where its gradient goes.
    """
    zero = lucid.zeros_like(counts)
    last = lucid.maximum(counts - 1.0, zero)

    def _gather(pos: Tensor) -> Tensor:
        return lucid.take_along_dim(sorted_x, pos.to(lucid.int64), dim=dim)

    results = []
    for qi in q_list:
        pos = last * qi
        lo = lucid.floor(pos)
        hi = lucid.ceil(pos)

        if interpolation == "linear":
            val = _mix(_gather(lo), _gather(hi), pos - lo)
        elif interpolation == "lower":
            val = _gather(lo)
        elif interpolation == "higher":
            val = _gather(hi)
        elif interpolation == "midpoint":
            val = _mix(_gather(lo), _gather(hi), 0.5)
        elif interpolation == "nearest":
            val = _gather(lucid.round(pos))
        else:
            raise ValueError(f"Unknown interpolation method: {interpolation!r}")
        results.append(val if keepdim else val.squeeze(dim))
    return results


def _read_q(op: str, q: float | Tensor) -> tuple[list[float], bool, bool]:
    """``q`` as floats, whether it names one quantile, and whether it is a plain number.

    ``q`` is a number or a tensor — a sequence is not a quantile, as in the reference, whose
    argument parser answers a ``TypeError`` before any check of the input.  A tensor is a scalar
    or a vector; the rank is refused here, the dtype and device where the input's are known
    (:func:`_require_q_matches`).
    """
    if isinstance(q, lucid.Tensor):
        if q.ndim > 1:
            raise _C_engine.InvalidArgument("quantile() q must be a scalar or 1D tensor")
        if q.ndim == 0:
            return [float(q.item())], True, False
        return [float(q[i].item()) for i in range(q.shape[0])], False, False
    return [_as_float(op, "q", q)], True, True


def _parse_q(op: str, q: float | Tensor) -> tuple[list[float], bool]:
    """Return (q_list of floats, scalar_flag); a ``q`` outside ``[0, 1]`` is refused.

    The reference reads ``q`` before it looks at the input, so the entries call this first.  A
    NaN is outside the range.  A plain number is named in the message; a tensor is not, as in
    the reference.  A ``q`` that is neither a number nor a tensor (a list, a tuple), or a tensor
    of more than one dimension, is refused too.
    """
    values, scalar, number = _read_q(op, q)
    bad = [v for v in values if not 0.0 <= v <= 1.0]
    if bad and number:
        raise _C_engine.InvalidArgument(
            f"quantile() q must be in the range [0, 1] but got {bad[0]:g}"
        )
    if bad:
        raise _C_engine.InvalidArgument("quantile() q values must be in the range [0, 1]")
    return values, scalar


def _quantile_operands(input: Tensor, q: float | Tensor) -> tuple[_C_engine.TensorImpl, ...]:
    """The operands autocast casts at the entry: ``input``, and ``q`` when it is a tensor.

    The reference's autocast casts every floating tensor an op is handed, so a half ``q`` beside
    a half input reaches the check below as float32 and float32, and is answered.
    """
    if isinstance(q, lucid.Tensor):
        return (_unwrap(input), _unwrap(q))
    return (_unwrap(input),)


def _require_q_matches(x: _C_engine.TensorImpl, held: Sequence[_C_engine.TensorImpl]) -> None:
    """Refuse a ``q`` tensor whose dtype or device is not the input's, as the reference does.

    Run after the cast and after the input's own dtype refusal, in the reference's order: a
    float64 ``q`` beside a float32 input is the same refusal as an integer one, and the dtype is
    asked before the device.  ``held`` is the operands past ``x``: empty for a number, which
    takes the input's dtype and device.
    """
    if not held:
        return
    if held[0].dtype != x.dtype:
        raise _C_engine.InvalidArgument(
            "quantile() q tensor must be same dtype as the input tensor"
        )
    if held[0].device != x.device:
        raise _C_engine.InvalidArgument(
            "quantile() q tensor must be on the same device as the input tensor"
        )


# ── public API ────────────────────────────────────────────────────────────────


def quantile(
    input: Tensor,
    q: float | Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    interpolation: str = "linear",
) -> Tensor:
    """Compute the *q*-th quantile of ``input``.

    Parameters
    ----------
    input : Tensor
        Real-valued input.
    q : float or Tensor
        Quantile(s) in :math:`[0, 1]`.  A number or a 0-d tensor returns a
        tensor without the leading quantile axis; a 1-D tensor adds a
        leading axis of length ``len(q)``.  A tensor ``q`` has the dtype and
        device of ``input`` and at most one dimension; a list or tuple is
        not accepted — pass ``lucid.tensor(q, dtype=input.dtype)``.  A ``q``
        that requires grad is differentiated under ``'linear'``; the other
        rules are piecewise constant in it and leave ``q.grad`` ``None``.
    dim : int, optional
        Axis along which to reduce.  ``None`` (default) reduces over
        the flattened input.
    keepdim : bool, optional
        Retain the reduced axis as a size-1 dimension.  Default
        ``False``.
    interpolation : str, optional
        Rule for interpolating between the two samples bracketing the
        quantile.  One of ``'linear'`` (default), ``'lower'``,
        ``'higher'``, ``'midpoint'``, ``'nearest'``.

    Returns
    -------
    Tensor
        Same dtype as ``input``.  Shape depends on ``q`` / ``dim`` /
        ``keepdim``.

    Raises
    ------
    RuntimeError
        ``q`` is outside :math:`[0, 1]` (any element of a tensor, NaN included), a tensor of more
        than one dimension, or a tensor whose dtype or device is not ``input``'s; or ``input`` is
        a bool, integer, complex, float16 or bfloat16 tensor, as in the reference framework (a
        half input is answered under autocast, which widens it, and a tensor ``q``, to float32
        first).
    TypeError
        ``q`` is neither a number nor a tensor (a list or a tuple, for one).

    See Also
    --------
    nanquantile : NaN-aware sibling.
    """
    q_list, scalar_q = _parse_q("quantile", q)
    refuse("quantile", input)
    refuse_complex("quantile", input)
    if dim is not None:
        dim = _wrap_dim(dim, input.ndim, "quantile")
    if input.numel() == 0:
        raise _C_engine.InvalidArgument("quantile() input tensor must be non-empty")
    with _autocast_entry("quantile", *_quantile_operands(input, q)) as (xi, *held):
        input = _wrap(xi)
        # After the cast: the reference widens a half under autocast, and refuses it otherwise.
        refuse_half("quantile", input)
        _require_q_matches(xi, held)
        weights = _tracked_weights(held)

        # A NaN anywhere in the slice poisons its quantile — that is the whole
        # difference from :func:`nanquantile`, and it has to be stated rather
        # than left to fall out of the arithmetic.  Sorting puts NaN at the end,
        # so it only reached the answer when the interpolation position happened
        # to land beside one (``nan * 0.0`` is still ``NaN``).  Anywhere else it
        # dropped out silently: 50 samples with three NaNs returned a perfectly
        # ordinary median where the reference and NumPy both return NaN.
        if dim is None:
            flat = input.reshape(-1)
            sorted_x = lucid.sort(flat).values
            n = flat.shape[0]
            results = _quantile_sorted(sorted_x, q_list, None, keepdim, interpolation, n, weights)
            nans = lucid.isnan(flat).sum()
        else:
            if input.ndim == 0:
                # A 0-d tensor's notional axis is the whole of it, with or
                # without ``keepdim``: the quantile of its one-element view.
                input, dim, keepdim = input.reshape(1), 0, False
            sorted_x = lucid.sort(input, dim).values
            n = input.shape[dim]
            results = _quantile_sorted(sorted_x, q_list, dim, keepdim, interpolation, n, weights)
            nans = lucid.isnan(input).sum(dim=dim, keepdim=keepdim)
        results = [lucid.where(nans == 0, r, lucid.full_like(r, math.nan)) for r in results]

        return _pack_quantile_results(results, scalar_q, input.ndim, dim, keepdim)


def _pack_quantile_results(
    results: list[Tensor], scalar_q: bool, ndim: int, dim: int | None, keepdim: bool
) -> Tensor:
    """Stack quantile slices and restore ``(1,) * ndim`` when ``dim=None, keepdim=True``."""
    if dim is None and keepdim and ndim > 0:
        ones = (1,) * ndim
        results = [r.reshape(ones) for r in results]
    return results[0] if scalar_q else lucid.stack(results)


def nanquantile(
    input: Tensor,
    q: float | Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    interpolation: str = "linear",
) -> Tensor:
    """NaN-aware quantile — same interface as :func:`quantile`, but
    every ``NaN`` is excluded from the sort and the per-axis quantile
    is computed over the remaining values.

    Parameters
    ----------
    input : Tensor
        Real-valued input.  ``NaN`` entries are masked out before
        sorting.
    q : float or Tensor
        Quantile(s) in :math:`[0, 1]`.  A number or a 0-d tensor returns a
        tensor without the leading quantile axis; a 1-D tensor adds a
        leading axis of length ``len(q)``.  A tensor ``q`` has the dtype and
        device of ``input`` and at most one dimension; a list or tuple is
        not accepted — pass ``lucid.tensor(q, dtype=input.dtype)``.
    dim : int, optional
        Axis along which to reduce.  ``None`` (default) reduces over
        the flattened input.
    keepdim : bool, optional
        Retain the reduced axis as a size-1 dimension.  Default
        ``False``.
    interpolation : str, optional
        Interpolation rule between two surrounding samples.  Currently
        ``"linear"`` is supported (default).

    Returns
    -------
    Tensor
        Same dtype as ``input``; shape depends on ``q`` / ``dim`` /
        ``keepdim``.  Returns ``NaN`` for slices that contain only
        ``NaN`` values.

    Raises
    ------
    RuntimeError
        As :func:`quantile`: ``q`` outside :math:`[0, 1]`, a tensor ``q`` of more than one
        dimension or of another dtype or device than ``input``, or an ``input`` that is not a
        float32 or float64 tensor.
    TypeError
        As :func:`quantile`: ``q`` is neither a number nor a tensor.

    See Also
    --------
    quantile : NaN-unaware version (a single ``NaN`` poisons the slice).
    """
    q_list, scalar_q = _parse_q("nanquantile", q)
    refuse("nanquantile", input)
    refuse_complex("nanquantile", input)
    if dim is not None:
        dim = _wrap_dim(dim, input.ndim, "nanquantile")
    if input.numel() == 0:
        raise _C_engine.InvalidArgument("quantile() input tensor must be non-empty")
    with _autocast_entry("nanquantile", *_quantile_operands(input, q)) as (xi, *held):
        input = _wrap(xi)
        refuse_half("nanquantile", input)
        _require_q_matches(xi, held)
        # The whole tensor is the one slice of its flattening, so it takes the
        # per-slice path: the count stays a tensor on the device, and an all-NaN
        # input reads its first NaN with the gradient attached.
        x, along = (input.reshape(-1), 0) if dim is None or input.ndim == 0 else (input, dim)
        # The engine's sort already puts every NaN after the numbers.
        sorted_x = lucid.sort(x, along).values
        non_nan_count = (~lucid.isnan(x)).sum(dim=along, keepdim=True).to(x.dtype)
        results = _nanquantile_along(
            sorted_x,
            non_nan_count,
            _tracked_weights(held) or q_list,
            along,
            keepdim and dim is not None and input.ndim > 0,
            interpolation,
        )

        return _pack_quantile_results(results, scalar_q, input.ndim, dim, keepdim)


# ── covariance & correlation ──────────────────────────────────────────────────


def _cov_weights(
    n_obs: int,
    dtype: DTypeLike,
    device: DeviceLike,
    fweights: Tensor | None,
    aweights: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    """Validate ``fweights`` and ``aweights`` for :func:`cov`."""
    w = lucid.ones((1, n_obs), dtype=dtype, device=device)
    if fweights is not None:
        if fweights.is_floating_point() or fweights.is_complex() or fweights.dtype == lucid.bool_:
            raise _C_engine.InvalidArgument(
                f"cov(): expected fweights to have integral dtype but got {fweights.dtype}"
            )
        if fweights.ndim > 1 or int(fweights.numel()) != n_obs:
            raise _C_engine.InvalidArgument(
                "cov(): fweights must be 1-D with length matching observation count"
            )
        if bool((fweights < 0).any().item()):
            raise _C_engine.InvalidArgument("cov(): fweights cannot be negative")
        w = w * fweights.to(dtype=dtype, device=device).reshape(1, n_obs)
    aw: Tensor | None = None
    if aweights is not None:
        if aweights.is_complex() or aweights.dtype == lucid.bool_:
            raise _C_engine.InvalidArgument(
                f"cov(): expected aweights to be real numeric but got {aweights.dtype}"
            )
        if aweights.ndim > 1 or int(aweights.numel()) != n_obs:
            raise _C_engine.InvalidArgument(
                "cov(): aweights must be 1-D with length matching observation count"
            )
        if bool((aweights < 0).any().item()):
            raise _C_engine.InvalidArgument("cov(): aweights cannot be negative")
        aw = aweights.to(dtype=dtype, device=device).reshape(1, n_obs)
        w = w * aw
    return w, aw


def cov(
    input: Tensor,
    *,
    correction: int = 1,
    fweights: Tensor | None = None,
    aweights: Tensor | None = None,
) -> Tensor:
    r"""Covariance matrix of ``input``.

    Parameters
    ----------
    input : Tensor
        Shape ``(N,)`` (single-variable degenerate case) or ``(N, M)``
        — *N* variables observed at *M* time points.
    correction : int, optional
        Bessel correction; the divisor is ``max(1, M - correction)``.
        Default ``1`` (unbiased sample covariance); pass ``0`` for the
        biased population covariance.
    fweights : Tensor, optional
        1-D integer tensor of observation repeat counts (length ``M``).
    aweights : Tensor, optional
        1-D numeric tensor of relative observation weights (length ``M``).

    Returns
    -------
    Tensor
        Shape ``(N, N)``.  Entry :math:`(i, j)` =
        :math:`\frac{1}{M - \text{correction}}\sum_k (x_{i,k} - \bar x_i)\,\overline{(x_{j,k} - \bar x_j)}`,
        so a complex ``input`` gives a Hermitian matrix with a real diagonal.

    See Also
    --------
    corrcoef : normalised counterpart (Pearson correlation).

    Notes
    -----
    A complex ``input`` is centred and multiplied by its conjugate transpose,
    so the result is Hermitian, on either device.
    """
    correction = _as_int("cov", "correction", correction)
    refuse_bool("cov", input)
    if input.ndim > 2:
        raise _C_engine.InvalidArgument(
            f"cov(): expected input to have two or fewer dimensions "
            f"but got an input with {input.ndim} dimensions"
        )
    if input.ndim == 0:
        x = input.reshape(1, 1)
    elif input.ndim == 1:
        x = input.unsqueeze(0)  # (1, M)
    else:
        x = input  # (N, M)
    if not lucid.is_floating_point(x) and not lucid.is_complex(x):
        x = x.to(lucid.get_default_dtype())

    n_obs = int(x.shape[1])
    if fweights is None and aweights is None:
        mean = x.sum(dim=1, keepdim=True) * (1.0 / n_obs)  # (N, 1)
        xc = x - mean  # (N, M)
        denom = float(max(1, n_obs - correction))
        return lucid.matmul(xc, xc.adjoint()) * (1.0 / denom)  # (N, N)

    w, aw = _cov_weights(n_obs, x.dtype, x.device, fweights, aweights)
    w_sum = w.sum()
    mean = (x * w).sum(dim=1, keepdim=True) / w_sum
    xc = x - mean
    if aw is None:
        denom_t = w_sum - float(correction)
    elif correction == 0:
        denom_t = w_sum
    else:
        denom_t = w_sum - float(correction) * (w * aw).sum() / w_sum
    return lucid.matmul(xc * w, xc.adjoint()) / denom_t


def corrcoef(input: Tensor) -> Tensor:
    r"""Pearson correlation-coefficient matrix.

    Composite of :func:`cov` divided by the outer product of the
    per-variable standard deviations:

    .. math::

        R_{ij} = \frac{C_{ij}}{\sqrt{C_{ii}} \sqrt{C_{jj}}}.

    Diagonal entries are ``1.0`` (up to floating-point); off-diagonal
    entries fall in :math:`[-1, 1]`, or inside the unit disc for a complex
    ``input`` (whose covariance is Hermitian, see :func:`cov`).

    Parameters
    ----------
    input : Tensor
        Shape ``(N,)`` for a single-variable degenerate case, or
        ``(N, M)`` for ``N`` variables observed at ``M`` time points.

    Returns
    -------
    Tensor
        Shape ``(N, N)`` Pearson correlation matrix.

    See Also
    --------
    cov : raw covariance matrix without the std-normalisation.
    """
    refuse_bool("corrcoef", input)
    c = cov(input, correction=1)  # (N, N)
    var = lucid.diagonal(c)  # (N,)
    # A Hermitian matrix's diagonal is real; its imaginary part is rounding.
    d = lucid.sqrt(lucid.real(var) if var.is_complex() else var)  # (N,) — std deviations
    # Outer product: d_col * d_row gives the normalisation matrix
    d_col = d.reshape(-1, 1)  # (N, 1)
    d_row = d.reshape(1, -1)  # (1, N)
    return c / (d_col * d_row)


# ── pairwise distances ────────────────────────────────────────────────────────

_CDIST_MODES: frozenset[str] = frozenset(
    {
        "use_mm_for_euclid_dist_if_necessary",
        "use_mm_for_euclid_dist",
        "donot_use_mm_for_euclid_dist",
    }
)


@number_arguments("p")
def cdist(
    x1: Tensor,
    x2: Tensor,
    p: float = 2.0,
    compute_mode: str = "use_mm_for_euclid_dist_if_necessary",
) -> Tensor:
    r"""Pairwise :math:`L_p` distance matrix between rows of ``x1`` and ``x2``.

    Specialised paths exist for ``p`` in :math:`\{1, 2, \infty, 0\}`;
    other ``p`` values fall back to the general
    :math:`(\sum_k |a_k - b_k|^p)^{1/p}` formula.  For ``p=2`` there are two
    evaluations, picked by ``compute_mode`` as the reference picks them: the
    difference :math:`a_i - b_j` taken pair by pair, which cancels nothing but
    holds a ``(..., P, R, M)`` tensor, and the expansion
    :math:`\|a-b\|^2 = \|a\|^2 + \|b\|^2 - 2 a \cdot b^\top`, one matrix
    product that holds only the ``(..., P, R)`` result but cancels when two
    points are close.

    Parameters
    ----------
    x1 : Tensor
        Shape ``(..., P, M)``.
    x2 : Tensor
        Shape ``(..., R, M)``.  Leading batch dimensions are
        broadcast-compatible with ``x1``.
    p : float, optional
        :math:`L_p` exponent.  Default ``2.0`` (Euclidean).  Use
        ``float("inf")`` for Chebyshev, ``0.0`` for the Hamming-style
        non-zero count.
    compute_mode : str, optional
        Which evaluation ``p == 2.0`` takes.
        ``'use_mm_for_euclid_dist_if_necessary'`` (default) takes the
        expansion when either operand has more than 25 rows and the
        difference form otherwise; ``'use_mm_for_euclid_dist'`` always takes
        the expansion; ``'donot_use_mm_for_euclid_dist'`` never does.

    Returns
    -------
    Tensor
        Shape ``(..., P, R)``.  Entry :math:`(\ldots, i, j)` =
        :math:`\|x_1[\ldots, i, :] - x_2[\ldots, j, :]\|_p`.

    Raises
    ------
    DtypeMismatch
        If ``x1`` or ``x2`` is not a real floating-point tensor, or they differ
        in dtype, as the reference refuses integer, bool, complex and mixed
        inputs — a ``TypeError`` and a ``RuntimeError``.

    Notes
    -----
    At ``p=0`` the result is a count, which has no slope: it is still on the
    graph, and ``backward`` leaves zero gradients, as in the reference.

    A float32 square leaves the range at about ``1e19`` and ``1e-19``, long
    before a distance does, so for ``p=2`` both evaluations divide their
    operands by a largest magnitude first and multiply the root back, when that
    magnitude is outside :math:`2^{\pm 30}` (:math:`2^{\pm 300}` in float64).
    Rows near ``1e-20`` and near ``1e25`` keep their distances; the reference
    answers ``0`` or ``inf`` there.  The expansion has one divisor per batch
    entry, so a pair far below the largest magnitude of its batch entry loses
    digits, as the expansion's cancellation already costs it; the difference
    form has one per pair.  Inside the window the evaluation is unchanged, bit
    for bit, and half precision is not rescaled.

    Examples
    --------
    >>> import lucid
    >>> a = lucid.tensor([[0.0, 0.0], [1.0, 0.0]])
    >>> b = lucid.tensor([[0.0, 3.0]])
    >>> lucid.cdist(a, b)
    tensor([[3.], [3.162]])
    >>> tiny = lucid.tensor([[1e-20] * 4, [3e-20] * 4])
    >>> lucid.cdist(tiny[:1], tiny[1:])
    tensor([[4e-20]])
    """
    if compute_mode not in _CDIST_MODES:
        raise _C_engine.InvalidArgument(
            f"possiblemodes: 'use_mm_for_euclid_dist_if_necessary', "
            f"'use_mm_for_euclid_dist', 'donot_use_mm_for_euclid_dist', "
            f"was given: {compute_mode}"
        )
    for operand in (x1, x2):
        _require_floating(_unwrap(operand), "cdist")
    with _autocast_entry("cdist", _unwrap(x1), _unwrap(x2)) as (x1i, x2i):
        x1, x2 = _wrap(x1i), _wrap(x2i)
        # The difference form promotes and the matmul form refuses, so without
        # this the form a mode picks decided what was accepted.
        refuse_unlike("cdist", x1, x2)
        if p == 2.0:
            return _euclidean_cdist(x1, x2, compute_mode)
        return _minkowski_cdist(x1, x2, p)


def _minkowski_cdist(x1: Tensor, x2: Tensor, p: float) -> Tensor:
    """``cdist`` for every order but 2: the vector ``p``-norm of each pair's difference."""
    diff = _unwrap(x1.unsqueeze(-2) - x2.unsqueeze(-3))  # (..., P, R, M)
    last = [len(diff.shape) - 1]
    if p == 0.0:
        # Count the non-zero differences; NaN is not one.
        counted = _C_engine.logical_and(
            _truth_mask(diff), _C_engine.logical_not(_C_engine.isnan(diff))
        )
        count = _C_engine.astype(_C_engine.sum(counted, last, False), diff.dtype)
        if diff.requires_grad and _C_engine.grad_enabled():
            # A count has no slope, but the reference tapes it here and answers
            # zero gradients: the sum of an empty slice of ``diff`` is that graph.
            none_of_it = _C_engine.narrow(diff, last[0], 0, 0)
            count = _C_engine.add(count, _C_engine.sum(none_of_it, last, False))
        return _wrap(count)
    # Every other order — 1, inf, and the general p whose root used to give
    # coincident points a nan gradient — is the shared vector p-norm.
    return _wrap(_p_norm(diff, float(p), last, False))


# ── bincount ──────────────────────────────────────────────────────────────────


def bincount(input: Tensor, weights: Tensor | None = None, minlength: int = 0) -> Tensor:
    """Count occurrences of each integer value in ``input``.

    One ``scatter_add`` into a zero tensor of the output's length.  That
    length depends on the largest value, so it costs one read of the
    input's minimum and maximum back to the host — the device round trip
    every data-dependent output size takes on Metal.

    Parameters
    ----------
    input : Tensor
        1-D tensor of non-negative integers.
    weights : Tensor, optional
        1-D, as long as ``input``.  When supplied, ``output[i]`` is the
        *sum of weights* for entries with value ``i`` (rather than the
        plain count).  Default ``None``.
    minlength : int, optional
        Floor for the output length.  The output has length
        ``max(input.max() + 1, minlength)``.  Default ``0``.

    Returns
    -------
    Tensor
        1-D tensor on ``input``'s device: ``int64`` counts without
        ``weights``; with them, the weights' dtype for ``float32`` /
        ``float64`` weights and ``float64`` for any other (``float32`` on
        Metal, which holds no ``float64``).

    Raises
    ------
    NotImplementedError
        ``input`` is not an integer tensor.
    ValueError
        ``input`` is not 1-D or holds a negative value, ``minlength`` is
        negative, or ``weights`` is not 1-D and as long as ``input``.

    Examples
    --------
    >>> import lucid
    >>> lucid.bincount(lucid.tensor([0, 1, 1, 3]))
    tensor([1, 2, 0, 1], dtype=lucid.int64)
    >>> lucid.bincount(lucid.tensor([0, 1, 1]), weights=lucid.tensor([1.0, 2.0, 3.0]))
    tensor([1., 5.])
    """
    minlength = _as_int("bincount", "minlength", minlength, sized=True)
    if input.is_floating_point() or input.is_complex() or input.dtype == lucid.bool_:
        raise _C_engine.NotImplementedError(
            f"bincount: input must be an integer tensor, got {input.dtype}"
        )
    if input.ndim != 1:
        raise ValueError(f"bincount: input must be 1-D, got shape {tuple(input.shape)}")
    if minlength < 0:
        raise ValueError(f"bincount: minlength must be non-negative, got {minlength}")
    n = int(input.shape[0])
    if weights is not None and tuple(weights.shape) != (n,):
        raise ValueError(
            f"bincount: weights must be 1-D and as long as input ({n}), got "
            f"shape {tuple(weights.shape)}"
        )
    length = minlength
    if n:
        lowest, highest = _extremes(input)
        if lowest < 0:
            raise ValueError(f"bincount: input must hold non-negative integers, got {lowest}")
        length = max(int(highest) + 1, minlength)
    device = input.device
    idx = input if input.dtype in (lucid.int32, lucid.int64) else input.to(lucid.int64)
    if weights is None:
        counts = lucid.zeros(length, dtype=lucid.int64, device=device)
        ones = lucid.ones(n, dtype=lucid.int64, device=device)
        return _scatter_add(counts, 0, idx, ones)
    dtype = _bincount_dtype(weights)
    totals = lucid.zeros(length, dtype=dtype, device=device)
    return _scatter_add(totals, 0, idx, weights.to(dtype))


def _extremes(values: Tensor) -> tuple[float, float]:
    """``values``' minimum and maximum, in one read back to the host."""
    pair = lucid.stack([values.min(), values.max()]).tolist()
    assert isinstance(pair, list)
    lowest, highest = pair
    assert isinstance(lowest, (int, float)) and isinstance(highest, (int, float))
    return float(lowest), float(highest)


def _bincount_dtype(weights: Tensor) -> DTypeLike:
    """The dtype weighted bin totals are summed in, as the reference sums them."""
    if weights.dtype in (lucid.float32, lucid.float64):
        return weights.dtype
    return lucid.float64 if weights.device.type == "cpu" else lucid.float32


# Elements of the (batch, samples, categories) comparison multinomial makes
# at once when drawing with replacement.
_MULTINOMIAL_CHUNK = 1 << 24


def _validate_multinomial_weights(rows: Tensor, num_samples: int, replacement: bool) -> None:
    """Validate that ``rows`` contains finite, non-negative weights with sufficient support."""
    if rows._impl.is_phantom:
        return
    # The checks only decide whether to raise; nothing read here reaches
    # the draws, so a trace does not count them as data dependencies.
    # Imported here: ``lucid.compile`` imports the tensor this module builds on.
    from lucid.compile import _host_check

    with _host_check():
        lowest = float(rows.min().item())
        total = float(rows.sum().item())
        positive = int((rows > 0).sum(dim=-1).min().item())
    if lowest < 0 or not math.isfinite(total):
        raise ValueError("multinomial: weights must be finite and non-negative")
    if positive == 0:
        raise ValueError("multinomial: every distribution needs a positive weight")
    if not replacement and positive < num_samples:
        raise ValueError(
            f"multinomial: cannot draw {num_samples} samples without replacement "
            f"from a distribution with {positive} positive weights"
        )


def _check_sample_count(num_samples: int, k: int, replacement: bool) -> None:
    """Refuse a draw count the distribution cannot give (``InvalidArgument``, a ``RuntimeError``).

    The count must be at least 1, and without replacement at most the ``k`` categories.
    """
    if num_samples < 1:
        raise _C_engine.InvalidArgument(
            f"multinomial: num_samples must be positive, got {num_samples}"
        )
    if not replacement and num_samples > k:
        raise _C_engine.InvalidArgument(
            f"multinomial: cannot draw {num_samples} samples without replacement "
            f"from {k} categories"
        )


def multinomial(
    input: Tensor,
    num_samples: int,
    replacement: bool = False,
    *,
    generator: _C_engine.Generator | None = None,
) -> Tensor:
    """Draw ``num_samples`` indices from the categorical distribution defined by ``input``.

    Non-differentiable — gradients of ``input`` are not propagated
    through the sampling step.  Pass an explicit ``generator`` for an
    isolated PRNG stream; without one, draws come from Lucid's
    :func:`manual_seed`-controlled default Philox generator.  The draws
    are made on ``input``'s device.

    With replacement, each draw inverts the cumulative weights at a
    uniform sample.  Without replacement, the categories are ranked by
    log-weight plus Gumbel noise and the first ``num_samples`` are kept,
    which has the same law as drawing one at a time and removing each
    pick.

    Parameters
    ----------
    input : Tensor
        Probability weights.  1-D ``(K,)`` for a single categorical
        distribution, or 2-D ``(B, K)`` for a batch of ``B``
        distributions.  Weights are renormalised internally; they need
        not sum to 1.
    num_samples : int
        Number of draws per distribution.
    replacement : bool, optional
        When ``True`` each draw is independent.  When ``False``
        (default) each chosen index is removed before the next draw
        within the same row.
    generator : engine.Generator, optional
        Override Lucid's default Philox generator with an isolated
        stream.

    Returns
    -------
    Tensor
        Integer tensor.  Shape ``(num_samples,)`` for 1-D input,
        ``(B, num_samples)`` for 2-D input.

    Raises
    ------
    lucid._C.engine.InvalidArgument
        ``num_samples`` is below 1, or past the category count without replacement.
    TypeError
        ``num_samples`` is not an integer.
    """

    num_samples = _as_int("multinomial", "num_samples", num_samples, sized=True)
    refuse("multinomial", input)
    if input.ndim not in (1, 2):
        raise ValueError(f"multinomial: input must be 1-D or 2-D, got {input.ndim}-D")
    k = int(input.shape[-1])
    _check_sample_count(num_samples, k, replacement)
    rows = input.detach().reshape(-1, k)
    if rows.dtype not in (lucid.float32, lucid.float64):
        rows = rows.float()
    _validate_multinomial_weights(rows, num_samples, replacement)
    batch = int(rows.shape[0])

    if replacement:
        # Inverse CDF: a uniform draw belongs to the category whose interval
        # of the cumulative weights holds it, which is the count of cumulative
        # weights at or below it.  Dividing by the last one makes that exactly
        # 1.0, so a draw in [0, 1) never counts past the last category, and a
        # zero weight's empty interval is never hit.
        cdf = rows.cumsum(dim=-1)
        cdf = cdf / cdf[:, -1:]
        u = lucid.rand(
            batch, num_samples, dtype=rows.dtype, device=rows.device, generator=generator
        )
        # The comparison is (batch, samples, k); chunking the samples keeps it
        # bounded however many draws are asked for.
        step = max(1, _MULTINOMIAL_CHUNK // (batch * k))
        parts = [
            (cdf.unsqueeze(1) <= u[:, s : s + step].unsqueeze(-1)).sum(dim=-1)
            for s in range(0, num_samples, step)
        ]
        idx = parts[0] if len(parts) == 1 else lucid.cat(parts, dim=1)
    else:
        # Gumbel-top-k: ranking the categories by log-weight plus independent
        # Gumbel noise and keeping the first num_samples draws them without
        # replacement, in the order one-at-a-time draws would pick them.  A
        # zero weight's key is -inf, so it is never kept.
        u = lucid.rand(batch, k, dtype=rows.dtype, device=rows.device, generator=generator)
        gumbel = -(-u.clamp(min=1e-30).log()).log()
        _, idx = lucid.topk(rows.log() + gumbel, num_samples, dim=-1)

    idx = idx.long()
    return idx.reshape(num_samples) if input.ndim == 1 else idx


def poisson(input: Tensor, generator: _C_engine.Generator | None = None) -> Tensor:
    r"""Sample element-wise from :math:`\mathrm{Poisson}(\text{rate} = \text{input}[i])`.

    Parameters
    ----------
    input : Tensor
        Non-negative, finite rates :math:`\lambda_i` per output position.
        Any shape.
    generator : engine.Generator, optional
        Override Lucid's default Philox generator with an isolated
        stream.  When ``None`` (default), draws are controlled by
        :func:`manual_seed`.

    Returns
    -------
    Tensor
        Integral counts with the shape, device and floating dtype of
        ``input``.  Zero rates always return zero.

    Raises
    ------
    ValueError
        If any element of ``input`` is negative or not finite.
    NotImplementedError
        If ``input`` is a bool or an integer tensor, as in the reference
        framework: cast the rates (``rates.float()``).

    Notes
    -----
    Exact for every rate, and the algorithm is chosen per element:

    * **Inversion** for :math:`\lambda < 10`: the pmf table is accumulated
      and a uniform draw is placed in it.
    * **Transformed rejection with squeeze (PTRS**, Hoermann 1993) for
      :math:`\lambda \ge 10`: elements whose proposal is rejected are
      redrawn, as whole-tensor rounds, until every element has one.

    Arithmetic is float64 on the CPU and float32 on Metal, where rates beyond
    about :math:`1.6 \times 10^7` are no longer representable.

    Examples
    --------
    >>> _ = lucid.manual_seed(0)
    >>> draws = lucid.poisson(lucid.full((20000,), 5.0))
    >>> bool((draws.float().mean() - 5.0).abs() < 0.1)
    True
    """
    from lucid._ops.composite._count_samplers import poisson_counts

    refuse("poisson", input)
    if not input._impl.is_phantom:
        # Only decides whether to raise; nothing read here reaches the draws.
        from lucid.compile import _host_check

        with _host_check():
            lowest = float(input.min().item()) if input.numel() else 0.0
            highest = float(input.max().item()) if input.numel() else 0.0
        if lowest < 0.0 or not math.isfinite(highest) or not math.isfinite(lowest):
            raise ValueError(
                f"poisson: rate must be finite and non-negative, got values in "
                f"[{lowest}, {highest}]"
            )
    return poisson_counts(input, generator)


def _bins_per_axis(op: str, bins: int | Sequence[int], axes: int) -> list[int]:
    """The bin count of each of ``axes`` axes.

    A single integer serves every axis; a list or tuple sets each one, and each
    element is an integer argument like any other (:func:`_as_int`): a 0-d
    integer tensor counts, a bool or a float does not.

    Raises
    ------
    ValueError
        ``bins`` is a sequence whose length is not ``axes``.
    """
    if isinstance(bins, Sequence):
        counts = [_as_int(op, "bins", b) for b in bins]
        if len(counts) != axes:
            raise ValueError(
                f"{op}: bins must be an int or a length-{axes} sequence, got length {len(counts)}"
            )
        return counts
    return [_as_int(op, "bins", bins)] * axes


def histogram2d(
    x: Tensor,
    y: Tensor,
    bins: int | tuple[int, int] = 10,
    range: tuple[tuple[float, float], tuple[float, float]] | None = None,
    density: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Joint 2-D histogram of paired observations ``(x[i], y[i])``.

    Parameters
    ----------
    x : Tensor
        1-D x-coordinates.
    y : Tensor
        1-D y-coordinates; must have the same length as ``x``.
    bins : int or tuple[int, int], optional
        Bin count.  A single int applies to both axes; a 2-tuple sets
        each axis independently.  Default ``10`` (i.e. 10×10).
    range : tuple of (float, float), optional
        ``((x_lo, x_hi), (y_lo, y_hi))``.  When ``None`` (default)
        each axis uses its own ``(min, max)``.  A range of zero width is
        widened to ``(lo - 0.5, hi + 0.5)``.
    density : bool, optional
        When ``True`` divide by the number of counted samples × bin area to
        yield a probability density (sums × bin-area = 1).  Default ``False``.

    Returns
    -------
    tuple of Tensor
        ``(counts, x_edges, y_edges)``, all float64 and on the CPU, which is
        where float64 lives.  ``counts`` shape ``(bins_x, bins_y)``,
        ``x_edges`` length ``bins_x + 1``, ``y_edges`` length ``bins_y + 1``.
        A sample on an edge belongs to the bin that edge opens; the last bin
        holds its right edge too.

    Raises
    ------
    ValueError
        ``bins`` is not positive, or a range is not finite or has ``lo``
        above ``hi``.
    NotImplementedError
        ``x`` or ``y`` is a bool or complex tensor.

    Examples
    --------
    >>> import lucid
    >>> x, y = lucid.tensor([0.0, 1.0, 2.0]), lucid.tensor([0.0, 2.0, 1.0])
    >>> counts, _, _ = lucid.histogram2d(x, y, bins=2)
    >>> counts.tolist()
    [[1.0, 0.0], [0.0, 2.0]]
    """
    bins_seq = _bins_per_axis("histogram2d", bins, 2)
    if x.shape != y.shape:
        raise _C_engine.ShapeMismatch(
            f"histogram2d: x and y differ in shape, {tuple(x.shape)} and {tuple(y.shape)}"
        )
    for t in (x, y):
        if t.dtype == lucid.bool or t.is_complex():
            raise NotImplementedError(f"histogram2d does not accept {t.dtype} input")
    columns = [x.reshape(-1), y.reshape(-1)]
    (lo_a, hi_a), (lo_b, hi_b) = _axis_ranges("histogram2d", columns, bins_seq, range)
    counts_impl, edges_impl = _C_engine.histogram2d(
        _unwrap(x), _unwrap(y), bins_seq[0], bins_seq[1], lo_a, hi_a, lo_b, hi_b, False
    )
    # The engine packs both edge arrays into one tensor.
    edges = _wrap(edges_impl)
    x_edges, y_edges = edges[: bins_seq[0] + 1], edges[bins_seq[0] + 1 :]
    counts = _wrap(counts_impl)
    if density:
        counts = _density(counts, [x_edges, y_edges])
    return counts, x_edges, y_edges


def histogramdd(
    input: Tensor,
    bins: int | Sequence[int],
    range: Sequence[tuple[float, float]] | None = None,
    weight: Tensor | None = None,
    density: bool = False,
) -> tuple[Tensor, list[Tensor]]:
    """N-dimensional histogram for arbitrary sample dimension.

    Parameters
    ----------
    input : Tensor
        Shape ``(N, D)`` — :math:`N` samples in :math:`D`
        dimensions.  Other ranks raise.
    bins : int or sequence of int
        Bin count per axis.  A single int applies to every axis; a
        sequence of length :math:`D` sets each axis independently.
    range : sequence of (float, float), optional
        Per-axis ``(lo, hi)`` ranges.  When ``None`` (default) each
        axis uses its own ``(min, max)`` of the samples.  A range of zero
        width is widened to ``(lo - 0.5, hi + 0.5)``.
    weight : Tensor, optional
        1-D tensor of shape ``(N,)`` holding per-sample weights.
    density : bool, optional
        When ``True`` divide by the counted total × bin volume to yield a
        density that integrates to 1.  Default ``False``.

    Returns
    -------
    tuple
        ``(counts, edges)``.  ``counts`` shape
        ``(bins_0, …, bins_{D-1})``; ``edges`` is a length-:math:`D`
        list of 1-D tensors of size ``bins_i + 1``.  Both are in ``input``'s
        dtype and on its device.

    Raises
    ------
    ValueError
        ``input`` is not 2-D, ``bins`` is not positive, ``range`` or
        ``weight`` has the wrong size, or a range (given, or read from the
        samples) is not finite or has ``lo`` above ``hi``.
    NotImplementedError
        ``input`` is a bool, integer, complex, float16 or bfloat16 tensor, as in the reference
        framework (``input.float()`` is the spelling).

    Examples
    --------
    >>> import lucid
    >>> samples = lucid.tensor([[0.1, 0.2], [0.4, 0.8], [0.9, 0.5]])
    >>> counts, edges = lucid.histogramdd(samples, bins=[2, 2])
    >>> counts.tolist()
    [[1.0, 1.0], [0.0, 1.0]]
    """
    refuse("histogramdd", input)
    refuse_complex("histogramdd", input)
    refuse_half("histogramdd", input)
    if input.ndim != 2:
        raise ValueError(f"histogramdd: expected (N, D) input, got shape {tuple(input.shape)}")
    axes = int(input.shape[1])
    bins_seq = _bins_per_axis("histogramdd", bins, axes)
    columns = list(input.unbind(1))
    ranges = _axis_ranges("histogramdd", columns, bins_seq, range)
    if weight is not None:
        n_samples = int(input.shape[0])
        if tuple(weight.shape) != (n_samples,):
            raise ValueError(
                f"histogramdd: weight shape {tuple(weight.shape)} must match "
                f"sample count ({n_samples},)"
            )
        counts, edges = _weighted_counts(columns, bins_seq, ranges, weight.to(input.dtype))
    else:
        counts_impl, edges_impl = _C_engine.histogramdd(_unwrap(input), bins_seq, ranges, False)
        # The engine counts in float64, and on the host for an input of any device.
        counts = _wrap(counts_impl).to(dtype=input.dtype, device=input.device)
        flat = _wrap(edges_impl).to(dtype=input.dtype, device=input.device)
        edges = list(flat.split([n + 1 for n in bins_seq]))
    return (_density(counts, edges) if density else counts), edges


def histogram(
    input: Tensor,
    bins: int | Sequence[float] | Tensor = 100,
    *,
    range: tuple[float, float] | None = None,
    weight: Tensor | None = None,
    density: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute a 1-D histogram of ``input`` values.

    Everything happens on ``input``'s device, without reading a value back
    to the host: the range, when not given, is the input's extremes as
    tensors; each value's bin is its position on the uniform grid,
    corrected against the edges themselves, or a ``searchsorted`` over
    explicit edges; and the bins fill with one ``scatter_add``.

    Parameters
    ----------
    input : Tensor
        Values to bin.  Flattened internally — shape doesn't matter.
    bins : int, sequence of float or Tensor, optional
        When an int, the number of equal-width bins (default ``100``).
        Otherwise the increasing bin edges (length ``bins_n + 1``).
    range : tuple[float, float], optional
        ``(lo, hi)``.  Values outside the range are dropped.  Ignored
        when ``bins`` gives the edges.  ``None`` (default) →
        ``(input.min(), input.max())``.  A range of zero width is widened
        to ``(lo - 0.5, hi + 0.5)``.
    density : bool, optional
        When ``True`` divide by total count × bin width to yield a
        probability density that integrates to 1.  Default ``False``.
    weight : Tensor, optional
        As many elements as ``input``.  When supplied, sums weights per
        bin rather than counting.  Default ``None``.

    Returns
    -------
    tuple of Tensor
        ``(hist, bin_edges)``, both in ``input``'s floating dtype and on its device.
        ``hist`` holds counts, weight sums or densities; ``bin_edges`` has
        length ``bins + 1``.  Every bin is half-open but the last, which
        holds its right edge.  When the range comes from an ``input``
        holding a NaN or an infinity, ``hist`` is all NaN — the reference
        refuses there, which would take a read back to the host.

    Raises
    ------
    ValueError
        ``bins`` is not positive or its edges are fewer than two, the
        given ``range`` is not finite or its ``lo`` exceeds its ``hi``, or
        ``weight`` has another number of elements than ``input``.
    NotImplementedError
        ``input`` is a bool, integer, complex, float16 or bfloat16 tensor, as in the
        reference framework (``input.float()`` is the spelling).  A bool or integer
        ``bins`` or ``weight`` is a dtype ``RuntimeError``.

    Examples
    --------
    >>> import lucid
    >>> hist, edges = lucid.histogram(lucid.tensor([1.0, 2.0, 1.0, 4.0]), bins=4)
    >>> hist
    tensor([2., 1., 0., 1.])
    >>> edges
    tensor([1., 1.75, 2.5, 3.25, 4.])
    """
    refuse("histogram", input)
    refuse_complex("histogram", input)
    refuse_half("histogram", input)
    refuse("histogram", bins, "bins")
    refuse("histogram", weight, "weight")
    dtype = input.dtype
    values = input.reshape(-1)
    device = input.device
    edges, bucket, finite = _histogram_bins(values, bins, range)
    n_bins = int(edges.numel()) - 1
    inside = (values >= edges[0]) & (values <= edges[-1])
    if weight is None:
        # Counted in integers, as adding 1.0 in float32 stops at 2**24; int64
        # scatters at half the speed on Metal, so only where a bin could need it.
        count_dtype = lucid.int32 if values.numel() < 2**31 else lucid.int64
        mass = lucid.ones(values.shape, dtype=count_dtype, device=device)
    elif weight.numel() != values.numel():
        raise ValueError(
            f"histogram: weight must have as many elements as input "
            f"({values.numel()}), got {weight.numel()}"
        )
    else:
        mass = weight.reshape(-1).to(dtype)
    mass = lucid.where(inside, mass, lucid.zeros_like(mass))
    bucket = bucket.clamp(0, n_bins - 1)
    hist = _scatter_add(lucid.zeros(n_bins, dtype=mass.dtype, device=device), 0, bucket, mass)
    hist = hist.to(dtype)
    if density:
        hist = hist / (hist.sum() * (edges[1:] - edges[:-1]))
    if finite is not None:
        hist = lucid.where(finite, hist, lucid.full_like(hist, math.nan))
    return hist, edges


def _histogram_bins(
    values: Tensor, bins: int | Sequence[float] | Tensor, range: tuple[float, float] | None
) -> tuple[Tensor, Tensor, Tensor | None]:
    """The edges, each value's bin, and — when the range was read from the
    values — whether that range is finite."""
    if not isinstance(bins := _promotion.as_builtin(bins), int):
        if isinstance(bins, lucid.Tensor):
            edges = bins.reshape(-1).to(dtype=values.dtype, device=values.device)
        else:
            edges = lucid.tensor(list(bins), dtype=values.dtype, device=values.device)
        if edges.numel() < 2:
            raise ValueError("histogram: bin edges must hold at least two values")
        return edges, lucid.searchsorted(edges, values, right=True) - 1, None
    if bins <= 0:
        raise ValueError(f"histogram: bins must be positive, got {bins}")
    lo, hi = _histogram_range(values, range)
    finite = None
    if isinstance(lo, lucid.Tensor) and isinstance(hi, lucid.Tensor):
        finite = lucid.isfinite(lo) & lucid.isfinite(hi)
    edges = _uniform_edges(lo, hi, bins, values)
    return edges, _uniform_bucket(values, edges, bins), finite


def _histogram_range(
    values: Tensor, range: tuple[float, float] | None
) -> tuple[float, float] | tuple[Tensor, Tensor]:
    """The ``(lo, hi)`` a uniform histogram spans.

    A given ``range`` is checked here, on the host, where it already is.
    Read from ``values`` it stays two 0-d tensors on their device, a range
    of zero width widened by 0.5 either side by ``where``.
    """
    if range is not None:
        return _outer_range("histogram", float(range[0]), float(range[1]))
    if not values.numel():
        return 0.0, 1.0
    low, high = values.min(), values.max()
    flat = low == high
    return (lucid.where(flat, low - 0.5, low), lucid.where(flat, high + 0.5, high))


def std_mean(input: Tensor, *args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
    """Return ``(std, mean)`` along ``dim`` in a single call.

    Fused convenience over :func:`lucid.std` + :func:`lucid.mean` — the
    engine reduction still scans ``input`` twice, but the call site is
    shorter and the two outputs share an explicit ``correction`` /
    ``keepdim`` contract.

    Parameters
    ----------
    input : Tensor
        Input.
    dim : int, sequence of int, or None, optional
        Axis or axes to reduce.  ``None`` (default) reduces over every
        axis to a scalar pair.  A bool here is ``unbiased``:
        ``std_mean(x, False)``.
    unbiased : bool, optional
        ``True`` is ``correction=1``, ``False`` ``correction=0``.  A
        number in this place is the ``correction`` itself, as
        ``std_mean(x, dim, 0)`` has always been read.
    keepdim : bool, optional
        Retain the reduced axes as size-1 dimensions.  Default
        ``False``.
    correction : int or float, optional
        Bessel correction, as :func:`lucid.std` takes it.  ``1`` is the
        unbiased sample std (default); ``0`` the population std.

    Returns
    -------
    tuple of Tensor
        ``(std, mean)`` — same shape relationship as
        :func:`lucid.std` / :func:`lucid.mean` would produce
        individually.

    Notes
    -----
    ``correction`` and ``keepdim`` apply with ``dim=None`` too; they used
    to be dropped there.  Too few elements — no more than ``correction``
    — give ``nan`` or ``inf``, as :func:`lucid.var` explains.

    See Also
    --------
    var_mean : variance + mean variant.

    Examples
    --------
    >>> import lucid
    >>> lucid.std_mean(lucid.tensor([1.0, 2.0, 3.0, 4.0]), correction=0)
    (tensor(1.118), tensor(2.5))
    """
    return _moments("std_mean", input, args, kwargs)


def var_mean(input: Tensor, *args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
    """Return ``(var, mean)`` along ``dim`` in a single call.

    Variance counterpart to :func:`std_mean`.  Useful inside
    normalisation layers where the squared deviation is the quantity
    actually wanted (e.g. BatchNorm / LayerNorm forward computes
    ``(x - mean) / sqrt(var + eps)``).

    Parameters
    ----------
    input : Tensor
        Input.
    dim : int, sequence of int, or None, optional
        Axis or axes to reduce.  ``None`` (default) → full-tensor
        reduction.  A bool here is ``unbiased``: ``var_mean(x, False)``.
    unbiased : bool, optional
        ``True`` is ``correction=1``, ``False`` ``correction=0``.  A
        number in this place is the ``correction`` itself, as
        ``var_mean(x, dim, 0)`` has always been read.
    keepdim : bool, optional
        Retain the reduced axes as size-1 dimensions.  Default
        ``False``.
    correction : int or float, optional
        Bessel correction, as :func:`lucid.var` takes it.  Default ``1``
        (unbiased sample variance).

    Returns
    -------
    tuple of Tensor
        ``(var, mean)``.

    Notes
    -----
    ``correction`` and ``keepdim`` apply with ``dim=None`` too; they used
    to be dropped there.  A single element has no spread to divide by
    :math:`n - 1`, so ``var_mean(tensor([5.0]))`` is ``(nan, 5)``.

    See Also
    --------
    std_mean : standard-deviation + mean variant.

    Of a complex ``input`` the variance is that of :math:`|x_i - \bar{x}|`,
    a real tensor beside a complex mean.

    Examples
    --------
    >>> import lucid
    >>> lucid.var_mean(lucid.tensor([[1.0, 3.0], [2.0, 6.0]]), 1)
    (tensor([2., 8.]), tensor([2., 4.]))
    """
    return _moments("var_mean", input, args, kwargs)


def _moments(
    name: str, x: Tensor, args: tuple[object, ...], kwargs: dict[str, object]
) -> tuple[Tensor, Tensor]:
    """``(var or std, mean)``, the arguments read as ``var`` reads them.

    The positional contract has one owner, ``_variance_operands``; these
    two used to keep their own copies of it, which drifted — one refused a
    ``correction=True`` the released code accepted.  The third positional
    argument is ``unbiased`` or a ``correction``, never ``keepdim``.
    """
    from lucid._dispatch import _unwrap, _wrap

    refuse(name, x)
    dim, correction, keepdim = _variance_operands(name, args, kwargs)
    xi = _unwrap(x)
    axes = _reduction_axes(xi, dim, name)
    spread = _corrected_variance(xi, axes, correction, keepdim, name)
    if name == "std_mean":
        spread = _zero_safe_root(spread, 2)
    if xi.dtype in _HALF:  # computed in float32; a complex one's spread stays real
        spread = _C_engine.astype(spread, xi.dtype)
    return _wrap(spread), _wrap(_C_engine.mean(xi, axes, keepdim))


__all__ = [
    "quantile",
    "nanquantile",
    "cov",
    "corrcoef",
    "cdist",
    "bincount",
    "histogram",
    "histogram2d",
    "histogramdd",
    "multinomial",
    "poisson",
    "std_mean",
    "var_mean",
]
