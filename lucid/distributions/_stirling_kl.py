"""The divergences of the Gamma / Beta / Dirichlet family, without the cancellation of the closed forms.

The pieces are those of :mod:`lucid.distributions._stirling_math` (the Stirling remainders ``S``
and ``D`` and the deviance kernel ``bd0``); this module owns :func:`_gamma_kl`, :func:`_beta_kl`
and :func:`_dirichlet_kl`.

The plain-op forms here (:func:`_dirichlet_kl_plain`, :func:`_gamma_kl_plain`) are the definition:
``lucid.compile`` and a ``create_graph`` backward run them.  An eager call runs the engine's kernels
of the same forms instead (:class:`_DirichletKl`, :class:`_GammaKl`), which take only each element's
own branch: on the CPU for parameters within the ranges below, on Metal in float32 for every
parameter (the Dirichlet one up to :data:`_METAL_MAX_COMPONENTS` components).
"""

import math
from collections.abc import Callable
from typing import final, override

import lucid
from lucid._C import engine as _C_engine
from lucid._dispatch import _wrap
from lucid._ops.composite._gamma import _digamma_positive, _horner_float, _lgamma_positive
from lucid._ops.composite._opmath import _in_float32
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx
from lucid.distributions._stirling_math import (
    _BD0_COEFFS,
    _BD0_TERMS_32,
    _BD0_TERMS_64,
    _BD0_V,
    _LOG_2PI,
    _NEAR_V,
    _RECUR_TO_32,
    _RECUR_TO_64,
    _SERIES_FROM,
    _S_COEFFS,
    _Stirling,
    _bd0_gap,
    _bd0_impl,
    _common,
    _components,
    _digamma_remainder_impl,
    _digamma_series,
    _dominant,
    _is_double,
    _overflowing_reciprocal,
    _pair,
    _stirling_remainder_impl,
    _stirling_series,
)

# The share form of the Gamma KL is read where a shape reaches 1.
_KL_FROM = 1.0
# The window of a pair whose ``E`` climbs: ``|b - a| < 0.2 (a + b)``, ``b / a`` within 1.5.
_NEAR_V_CLIMB = 0.2
# The Beta / Dirichlet one, ``b / a`` within 1.85: a small divergence just past 1.5 at a total
# below 10 is a few thousandths of the closed form's terms (``Beta(2, 3) || Beta(3.01, 4.51)``
# lost 720 eps).  Farther out the climb costs more digits than the closed form does.
_SHARE_V_CLIMB = 0.3
# Terms of ``B_S``'s series at the start of the climb (6 / 10): it is a ``1/(3 x)`` part of ``E``.
_BREGMAN_TERMS_32, _BREGMAN_TERMS_64 = 4, 9


def _bregman_series(x: Tensor, y: Tensor, d: Tensor) -> Tensor:
    """``S(y) - S(x) - S'(x) d`` for ``x, y`` at the series start, with no cancellation."""
    r, q = 1.0 / x, 1.0 / y
    coeffs = _S_COEFFS[: _BREGMAN_TERMS_64 if _is_double(x) else _BREGMAN_TERMS_32]
    r2, q2, both = r * r, q * q, r + q
    # ``g`` is the complete homogeneous sum ``sum_{i<n} q^i r^(n-1-i)`` and ``h`` its weighted
    # form ``H_n``; over the odd ``n`` they climb as ``g' = r^2 g + q^n (r + q)`` and
    # ``h' = r^2 (h + g) + r q^n + g'``.
    g = h = lucid.ones_like(x)
    qn = q
    total = coeffs[0] * h
    for c in coeffs[1:]:
        up = r2 * g + qn * both
        h = r2 * (h + g) + r * qn + up
        g = up
        qn = qn * q2
        total = total + c * h
    # ``d^2 q r^2``, as ``(d r)(d q) r``: ``(d r)^2`` alone overflows for ``y >> x``.  There ``d q`` is
    # also read as ``1 - x q``, whose slope in ``q`` is ``x`` and not ``d``: with ``d`` the cotangent
    # ``(d r) d`` overflows before ``dq/dy = -q^2`` brings it back.
    xq = x * q
    v = lucid.where(xq < 0.5, 1.0 - xq, d * q)
    return (d * r) * v * (r * total)


def _deviance_pair(x: Tensor, y: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """``(h(t), H(t))`` for ``t = d / x > -1``: ``h = t - log(1 + t)``, ``H = (1 + t) log(1 + t) - t``.

    ``d = y - x``, ``x h = bd0(x, y)`` and ``x H = bd0(y, x)``.  With ``w = d / (2 x + d)``, ``log(1 + t)
    = 2 w + 2 w^3 P(w^2)`` gives ``h = t w - 2 w^3 P`` and ``H = t w + 2 (1 + t) w^3 P``: one
    series serves both.
    """
    terms = _BD0_TERMS_64 if _is_double(x) else _BD0_TERMS_32
    t = d / x
    w = d / (2.0 * x + d)
    w2 = w * w
    odd = 2.0 * w * w2 * _horner_float(_BD0_COEFFS[:terms], w2)
    lead = t * w
    near = w.abs() < _BD0_V
    log = lucid.log(y / x)  # not ``(x + d) / x``: ``d`` is rounded when ``y << x``
    h = lucid.where(near, lead - odd, t - log)
    big_h = lucid.where(near, lead + (1.0 + t) * odd, (1.0 + t) * log - t)
    return h, big_h


def _excess(x: Tensor, y: Tensor, d: Tensor) -> Tensor:
    r"""``E(y, x) = lgamma(y) - lgamma(x) - digamma(x) d - bd0(y, x)`` for positive finite ``x, y``.

    ``d = y - x``.  ``E`` is what is left of the Bregman divergence ``B(y, x)`` of ``lgamma`` once
    its ``y log y``-sized part ``bd0(y, x)`` is taken out; it is ``O(d^2 / x^2)`` next to ``y =
    x``.  For ``x, y`` at the series start (6 in float32, 10 in float64), with ``t = d / x``, ``r
    = 1/x``, ``q = 1/y`` and ``S = lgamma - Stirling's closed part``::

        E(y, x) = h(t) / 2 + B_S(y, x),      h(t) = t - log(1 + t) = bd0(x, y) / x
        B_S     = sum_k c_k (y^-n - x^-n + n x^-(n+1) d),   n = 2k - 1
                = sum_k c_k d^2 q r^2 H_n(q, r),   H_n = sum_{i<n} (n - i) q^i r^(n-1-i)

    with every term of one sign (``c_1`` leads), so nothing cancels.  Below the start,
    ``lgamma(z) = lgamma(z + 1) - log z`` gives ``B(y, x) = B(y + 1, x + 1) + h(d / x)``, a sum of
    positive terms again, and ``E`` is that minus ``bd0(y, x)``, which loses at most about ``2 x``
    of the value for ``x`` below 6 or 10.  The slopes are those of these ops (autograd): each
    piece is a function of ``x``, ``y`` and the exact ``d`` whose derivatives vanish at ``d = 0``.
    """
    start = _RECUR_TO_64 if _is_double(x) else _RECUR_TO_32
    steps = int(start)
    low = lucid.where(x < y, x, y)
    k = lucid.clamp(lucid.ceil(start - low), min=0.0, max=float(steps)).detach()
    xk, yk = x + k, y + k
    h_far, big_far = _deviance_pair(xk, yk, d)
    far = 0.5 * h_far + _bregman_series(xk, yk, d)
    # ``sum_{j<k} h(t_j)``, ``t_j = d / (x + j)``, folded into one ``h``: with ``p = prod (1 + t_j) - 1``
    # and ``excess = p - sum t_j`` (products of the ``t_j``, all of one sign) it is ``h(p) - excess``.
    # A dead step has ``t_j = 0`` and adds nothing.
    p = excess = lucid.zeros_like(x)
    xj = x
    for j in range(steps):
        t = lucid.where(k > float(j), d / xj, 0.0)
        cross = t * p
        excess = excess + cross
        p = p + t + cross
        xj = xj + 1.0
    one = lucid.ones_like(x)
    gaps = _bd0_gap(one, 1.0 + p, -p) - excess
    near = xk * big_far + far + gaps - x * _deviance_pair(x, y, d)[1]
    return lucid.where(k > 0.0, near, far)


def _share_gaps(a: Tensor, s: Tensor, d: Tensor) -> Tensor:
    """``b_i - s_b a_i / s_a`` for components ``(K, *batch)``, from ``d = b - a`` and ``s = sum a``.

    ``d_i - a_i (sum d) / s``.  The gaps sum to 0, so the largest component's is minus the sum of
    the others: formed directly it is the difference of two numbers of the size of ``d``.
    """
    dom = _dominant(a)
    gaps = d - a * (d.sum(dim=0) / s)
    return lucid.where(dom, -lucid.where(dom, 0.0, gaps).sum(dim=0), gaps)


def _at_series_start(a: Tensor, b: Tensor) -> Tensor:
    """Per element: both parameters are where ``E`` needs no climb (see :func:`_excess`)."""
    start = _RECUR_TO_64 if _is_double(a) else _RECUR_TO_32
    return (a >= start) & (b >= start)


def _close(a: Tensor, b: Tensor, near_v: float | Tensor) -> Tensor:
    """``|b - a| < near_v (a + b)``."""
    return (b - a).abs() < near_v * (a + b)


def _dirichlet_kl_shares(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    r"""``(value, lanes)``: the share form of ``KL(Dir(a) || Dir(b))``, components ``(K, *batch)``.

    Derivation, with ``B(y, x) = lgamma(y) - lgamma(x) - digamma(x) (y - x) >= 0``, ``s`` the sum of
    a vector and ``E = B - bd0`` (:func:`_excess`)::

        KL(Dir(a) || Dir(b)) = sum_i B(b_i, a_i) - B(s_b, s_a)
        sum_i bd0(b_i, a_i) - bd0(s_b, s_a) = sum_i bd0(b_i, s_b a_i / s_a)        (exact)
        KL(Dir(a) || Dir(b)) = sum_i bd0(b_i, s_b a_i / s_a) + sum_i E(b_i, a_i) - E(s_b, s_a)
        KL(Gamma(a, b) || Gamma(c, d)) = bd0(c, a d / b) + E(c, a)

    Every ``bd0`` and ``E`` is non-negative and vanishes quadratically with the difference of the
    laws, so the answer is not the remainder of terms of size ``s`` that the closed form is.  The
    gaps of the deviances come from the differences of the parameters (exact between neighbours),
    never from a rounded mean or a rounded sum.

    The form covers valid lanes whose two laws are close in every component (``b_i / a_i`` within
    3, or 1.85 where one of the two is below the series start), whatever their totals; elsewhere the mask is false and the value is not meaningful.  A distant
    pair keeps the closed form: with ``b_i << a_i`` each ``B`` is of size ``a_i`` and ``B(s_b,
    s_a)`` takes that away again.
    """
    valid = (
        (a.amin(dim=0) > 0.0)
        & (b.amin(dim=0) > 0.0)
        & lucid.isfinite(a.sum(dim=0))
        & lucid.isfinite(b.sum(dim=0))
    )
    lanes = (
        valid
        # A factor of 3 where both are at the series start, else 1.85 (see ``_SHARE_V_CLIMB``).
        & _close(a, b, lucid.where(_at_series_start(a, b), _NEAR_V, _SHARE_V_CLIMB))
        .to(a.dtype)
        .amin(dim=0)
        .to(lucid.bool_)
    )
    ac = lucid.where(lanes, a, 1.0)
    bc = lucid.where(lanes, b, 1.0)
    d = bc - ac
    sa, sb = ac.sum(dim=0), bc.sum(dim=0)
    gaps = _share_gaps(ac, sa, d)
    deviance = _bd0_gap(bc, sb * (ac / sa), gaps).sum(dim=0)
    # The components and the totals share one pass.
    excess = _excess(
        lucid.cat([ac, sa.unsqueeze(0)], dim=0),
        lucid.cat([bc, sb.unsqueeze(0)], dim=0),
        lucid.cat([d, d.sum(dim=0).unsqueeze(0)], dim=0),
    )
    k = a.shape[0]
    return deviance + excess[:k].sum(dim=0) - excess[k], lanes


def _dirichlet_kl_distant(a: Tensor, b: Tensor) -> Tensor:
    r"""``KL(Dir(a) || Dir(b))`` of laws that are not close, components ``(K, *batch)``.

    The closed form is :math:`\ln B(b) - \ln B(a) + \sum_i (a_i - b_i)(\psi(a_i) - \psi(s_a))`.
    Below ``s_a = sum a = 10`` it is read as it stands: ``ln B(a)`` and the digammas are small, and
    a large ``ln B(b)`` only meets terms of its own sign.  From there on ``ln B(a)`` and
    ``sum a_i psi(a_i)`` are both of size ``s_a`` and cancel, and with :math:`R(z) = \ln B(z) -
    \sum_i z_i \ln(z_i / s_z)` (:attr:`_Stirling.tail`), :math:`\rho = a / s_a` and ``D`` of
    :func:`_digamma_remainder` the same quantity is, exactly::

        sum_i bd0(b_i, s_b rho_i)                                   the deviance of the shares
          + sum_i [ b_i (1 - rho_i) / (2 a_i) + (b_i - a_i) (D(a_i) - D(s_a)) ]
          + R(b) - R(a) - (K - 1) / 2

    No term is larger than the answer by more than a logarithm.  Both forms read one ``lgamma``
    pass per law and one ``digamma`` pass.  The deviance's gap ``b_i - s_b rho_i`` is taken from
    the ratios ``b_i / a_i`` against the dominant component's: it is exactly 0 for proportional
    parameters, where the difference of the rounded numbers leaves ``eps s_b``.
    """
    fa, fb = _Stirling(a, wide=True), _Stirling(b, wide=True)
    ratio = b.detach() / a.detach()
    lanes = (
        fa.large
        & (b.amin(dim=0) > 0.0)
        & lucid.isfinite(fb.total)
        # ``b_i / a_i`` has to be in the dtype's range.
        & (lucid.where(lucid.isfinite(ratio), 1.0, 0.0).amin(dim=0) > 0.0)
    )
    k = a.shape[0]
    # One ``digamma`` pass over the components and the total: the closed form reads it, and so does
    # ``D`` below the series' start.  A lane that reads the series alone holds 1 here.
    rows = lucid.cat([a, fa.total.unsqueeze(0)], dim=0)
    series_lane = lanes & (rows >= _SERIES_FROM)
    z = lucid.where(lanes & ~series_lane, rows, 1.0)
    # Below 1 ``psi(z) = psi(1 + z) - 1/z``, so ``D``'s slope is not ``inf - inf`` for a tiny ``z``.
    low = z < 1.0
    # A row read through ``D`` alone holds 1: the zero cotangent of ``psi_1(z) = inf`` is NaN.
    psi = _digamma_positive(lucid.where(series_lane | (lanes & low), 1.0, rows))
    shifted = _digamma_positive(lucid.where(low, z + 1.0, 2.0))
    d_rows = lucid.where(
        series_lane,
        _digamma_series(lucid.where(series_lane, rows, _SERIES_FROM)),
        lucid.where(low, lucid.log(z) + 0.5 / z - shifted, lucid.log(z) - 0.5 / z - psi),
    )
    log_b = fb.log_beta()
    closed = log_b - fa.log_beta() + ((a - b) * (psi[:k] - psi[k])).sum(dim=0)

    ac, bc = lucid.where(lanes, a, 1.0), lucid.where(lanes, b, 1.0)
    sa, sb = ac.sum(dim=0), bc.sum(dim=0)
    rho = ac / sa
    dom = fa.dom  # the components' own on every lane that reads it (``lanes`` implies ``fa.large``)
    r = bc / ac
    e = r - lucid.where(dom, r, 0.0).sum(dim=0)
    exact = ac * (e - (rho * e).sum(dim=0))
    mean = sb * rho
    # A ratio near the bottom of the dtype's range has lost its digits (a GPU flushes it to 0).
    floor = 1e-290 if _is_double(a) else 1e-30
    gap = lucid.where(lucid.isfinite(exact) & (r.amin(dim=0) > floor), exact, bc - mean)
    # ``1 - rho_i``, the dominant component's from the others' shares.
    rest = lucid.where(dom, lucid.where(dom, 0.0, rho).sum(dim=0), 1.0 - rho)
    # ``R(b)``: the frame's tail where it is centred, ``ln B`` less its main part where small.
    small = lucid.where(fb.large, 1.0, bc)
    tail_b = lucid.where(
        fb.large, fb.tail, log_b - (small * lucid.log(small / small.sum(dim=0))).sum(dim=0)
    )
    # A mean below the dtype's range (``a_i / s_a`` of ``1e-38 / 1e38``): ``bd0`` from the logs.
    under = mean < lucid.finfo(mean.dtype).tiny
    deviance = lucid.where(
        under,
        bc * (lucid.log(bc) - lucid.log(sb) - fa.shares) - gap,
        _bd0_gap(bc, lucid.where(under, 1.0, mean), gap),
    )
    # ``D(a_i) - D(s_a)`` under one product per component: summed apart, the dominant one's and the
    # total's (equal to the last bit beside a tiny partner) swallow the deviance before they cancel.
    regrouped = (
        (deviance + 0.5 * r * rest + (bc - ac) * (d_rows[:k] - d_rows[k])).sum(dim=0)
        + tail_b
        - fa.tail
        - 0.5 * (k - 1)
    )
    return lucid.where(lanes, regrouped, closed)


def _dirichlet_kl_plain(a: Tensor, b: Tensor) -> Tensor:
    r"""The share form on the lanes of close laws, :func:`_dirichlet_kl_distant` on the others.

    A parameter of 0 (or a subnormal one, which a GPU reads as 0) is its limit from above.
    :math:`KL \to +\infty` when a component is 0 in one law only, or ``a_i`` is that small and
    ``b_i / a_i`` leaves the dtype's range (the divergence grows as that ratio); the slopes are then the signed infinities
    of the ratio and 0 for the parameters that have no part in it.  A component that is 0 in both
    laws drops out, read as one tiny number in both.
    """
    finite = (a >= 0.0) & (b >= 0.0) & lucid.isfinite(a) & lucid.isfinite(b)
    paired = (a == 0.0) & (b == 0.0)
    # Not the smallest normal: ``1 / z^2`` must stay finite in the slopes of the other components.
    stand_in = math.sqrt(lucid.finfo(a.dtype).tiny)
    a, b = lucid.where(paired, stand_in, a), lucid.where(paired, stand_in, b)
    up = finite & _overflowing_reciprocal(a) & lucid.isinf(b.detach() / a.detach())
    down = finite & (b == 0.0) & (a > 0.0)
    blown = (up | down).to(a.dtype).amax(dim=0).to(lucid.bool_)
    blown = blown & finite.to(a.dtype).amin(dim=0).to(lucid.bool_)
    ac, bc = lucid.where(blown, 1.0, a), lucid.where(blown, 1.0, b)
    value, lanes = _dirichlet_kl_shares(ac, bc)
    value = lucid.where(lanes, value, _dirichlet_kl_distant(ac, bc))
    grows = lucid.where(up, b, 0.0) / lucid.where(up, a, 1.0)
    falls = lucid.where(down, a, 0.0) / lucid.where(down, b, 1.0)
    return lucid.where(blown, (grows + falls).sum(dim=0), value)


# The parameters the CPU kernels are proven on, ``lo <= x <= hi``; anything else takes the plain form.
# ``test_gamma_kl_kernels.py`` (``..._matches_over_its_whole_range``) fuzzes these ranges.  Past
# them lopsided Dirichlet rows are ill-conditioned in either form, the float32 Gamma kernel loses
# slopes (seen at 1e35), and a float32 sum can overflow.
_DIRICHLET_KERNEL_RANGE = (1e-12, 1e12)
_GAMMA_KERNEL_RANGE = (1e-18, 1e18)


# The most components one Metal thread holds; more take the plain form.
_METAL_MAX_COMPONENTS = 64


def _runs_metal(x: Tensor) -> bool:
    """Whether the Metal kernels answer: an eager float32 call.

    They take every parameter, the limits included, so nothing is read back to the host.
    """
    return (
        x.device.type == "metal"
        and x.dtype == lucid.float32
        and _C_engine.compile.current_tracer() is None
    )


def _runs_kernel(bounds: tuple[float, float], *xs: Tensor) -> bool:
    """Whether the engine's kernels answer: an eager CPU call on operands within ``bounds``.

    float32 or float64.  Zero, infinite, NaN and negative parameters are outside every range, so
    their answers (and NaN positions) are those of the plain form's own graph.
    """
    head = xs[0]
    low, high = bounds
    return (
        head.device.type == "cpu"
        and head.dtype in (lucid.float32, lucid.float64)
        and _C_engine.compile.current_tracer() is None
        and all(bool(((x >= low) & (x <= high)).all()) for x in xs)
    )


def _plain_backward(
    plain: Callable[..., Tensor], xs: tuple[Tensor, ...], grad: Tensor
) -> tuple[Tensor, ...]:
    """The cotangents of ``xs`` through ``plain``, differentiable again under ``create_graph``."""
    create_graph = _C_engine.grad_enabled()
    with lucid.enable_grad():
        leaves = [x if x.requires_grad else x.detach().requires_grad_() for x in xs]
        grads = lucid.autograd.grad(plain(*leaves), leaves, grad, create_graph=create_graph)
    out: list[Tensor] = []
    for g in grads:
        assert g is not None  # every leaf is an operand of the plain form
        out.append(g)
    return tuple(out)


def _takes_plain_backward() -> bool:
    return _C_engine.grad_enabled() or _C_engine.compile.current_tracer() is not None


@final
class _DirichletKl(Function):
    """:func:`_dirichlet_kl_plain` as the engine's kernels, components ``(K, *batch)``."""

    _traced_backward = True

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a, b)
        return _wrap(_C_engine.dirichlet_kl_value(a._impl, b._impl))

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, ...]:
        a, b = ctx.saved_tensors
        if _takes_plain_backward():
            return _plain_backward(_dirichlet_kl_plain, (a, b), grad)
        out = _C_engine.dirichlet_kl_backward(a._impl, b._impl, grad.to(a.dtype)._impl)
        return tuple(_wrap(g) for g in out)


@final
class _GammaKl(Function):
    """:func:`_gamma_kl_plain` as the engine's kernels."""

    _traced_backward = True

    @override
    @staticmethod
    def forward(ctx: FunctionCtx, a_p: Tensor, b_p: Tensor, a_q: Tensor, b_q: Tensor) -> Tensor:
        ctx.save_for_backward(a_p, b_p, a_q, b_q)
        return _wrap(_C_engine.gamma_kl_value(a_p._impl, b_p._impl, a_q._impl, b_q._impl))

    @override
    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, ...]:
        a_p, b_p, a_q, b_q = ctx.saved_tensors
        if _takes_plain_backward():
            return _plain_backward(_gamma_kl_plain, (a_p, b_p, a_q, b_q), grad)
        out = _C_engine.gamma_kl_backward(
            a_p._impl, b_p._impl, a_q._impl, b_q._impl, grad.to(a_p.dtype)._impl
        )
        return tuple(_wrap(g) for g in out)


def _dirichlet_kl_components(a: Tensor, b: Tensor) -> Tensor:
    """``KL(Dir(a) || Dir(b))`` of components ``(K, *batch)``."""
    # An event size of 0 has nothing for a kernel to loop over.
    k = a.shape[0]
    metal = _runs_metal(a) and k <= _METAL_MAX_COMPONENTS
    if not (k > 0 and (metal or _runs_kernel(_DIRICHLET_KERNEL_RANGE, a, b))):
        return _dirichlet_kl_plain(a, b)
    out = _DirichletKl.apply(a, b)
    assert isinstance(out, Tensor)
    return out


def _dirichlet_kl_impl(alpha: Tensor, beta: Tensor) -> Tensor:
    return _dirichlet_kl_components(_components(alpha), _components(beta))


def _dirichlet_kl(alpha: Tensor, beta: Tensor) -> Tensor:
    r"""``KL(Dirichlet(alpha) || Dirichlet(beta))`` along the last axis, without the cancellation.

    The closed form :math:`\ln B(\beta) - \ln B(\alpha) + \sum_i (\alpha_i - \beta_i)
    (\psi(\alpha_i) - \psi(s_\alpha))` subtracts terms of size :math:`s` for an answer of size
    :math:`|\alpha - \beta|^2 / s`.  With :math:`B_\Gamma(y, x) = \ln\Gamma(y) - \ln\Gamma(x) -
    \psi(x)(y - x)` it is :math:`\sum_i B_\Gamma(\beta_i, \alpha_i) - B_\Gamma(s_\beta,
    s_\alpha)`, and with :math:`E = B_\Gamma - \mathrm{bd0}` it is
    :math:`\sum_i \mathrm{bd0}(\beta_i, s_\beta \alpha_i / s_\alpha) + \sum_i E(\beta_i,
    \alpha_i) - E(s_\beta, s_\alpha)`: each term is non-negative and vanishes with
    :math:`\beta - \alpha` (derivation above).  That form is read where every
    :math:`\beta_i / \alpha_i` is within a factor of 3 (1.5 with a parameter below the series
    start) and a total reaches 0.9.  Elsewhere the closed form is read while
    :math:`s_\alpha < 10`, and from there a regrouping of it whose terms stay of the answer's
    size (:func:`_dirichlet_kl_distant`).
    """
    alpha, beta = _common(alpha, beta)
    return _in_float32(_dirichlet_kl_impl, alpha, beta)


def _beta_kl_impl(a1: Tensor, a0: Tensor, b1: Tensor, b0: Tensor) -> Tensor:
    return _dirichlet_kl_components(_pair(a1, a0), _pair(b1, b0))


def _beta_kl(a1: Tensor, a0: Tensor, b1: Tensor, b0: Tensor) -> Tensor:
    """``KL(Beta(a1, a0) || Beta(b1, b0))``: :func:`_dirichlet_kl` of the pairs."""
    a1, a0, b1, b0 = _common(a1, a0, b1, b0)
    return _in_float32(_beta_kl_impl, a1, a0, b1, b0)


def _gamma_kl_limits(
    a_p: Tensor, b_p: Tensor, a_q: Tensor, b_q: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(a_p, b_p, a_q, b_q, blown, grows)``: the operands, 1 on the lanes of an infinite limit.

    ``blown`` marks those lanes and ``grows`` is their value, the sum of the diverging ratios.
    """
    # Zeros (a GPU's subnormals) are limits from above; a shape that is 0 in both laws, or a rate
    # that is 0 in both, is read as one shared value: the term drops out.
    finite = (
        (a_p >= 0.0)
        & (a_q >= 0.0)
        & (b_p >= 0.0)
        & (b_q >= 0.0)
        & lucid.isfinite(a_p)
        & lucid.isfinite(a_q)
        & lucid.isfinite(b_p)
        & lucid.isfinite(b_q)
    )
    shapes, rates = (a_p == 0.0) & (a_q == 0.0), (b_p == 0.0) & (b_q == 0.0)
    stand_in = math.sqrt(lucid.finfo(a_p.dtype).tiny)
    a_p, a_q = lucid.where(shapes, stand_in, a_p), lucid.where(shapes, stand_in, a_q)
    b_p, b_q = lucid.where(rates, 1.0, b_p), lucid.where(rates, 1.0, b_q)
    # ``KL -> +inf``: a zero shape or rate in one law only, ``a_q / a_p`` beyond the dtype, or
    # ``a_p >= 1`` with a rate of ``p`` so small that ``b_q / b_p`` is (the divergence grows as
    # ``a_p b_q / b_p``).
    up = finite & lucid.isinf(a_q.detach() / a_p.detach())
    wide = finite & (
        ((b_p == 0.0) & (b_q > 0.0))
        | ((a_p >= 1.0) & _overflowing_reciprocal(b_p) & lucid.isinf(b_q.detach() / b_p.detach()))
    )
    no_q = finite & (a_q == 0.0) & (a_p > 0.0)
    no_rate_q = finite & (b_q == 0.0) & (b_p > 0.0)
    blown = up | wide | no_q | no_rate_q
    grows = lucid.where(up, a_q, 0.0) / lucid.where(up, a_p, 1.0)
    grows = grows + lucid.where(wide, b_q, 0.0) / lucid.where(wide, b_p, 1.0)
    grows = grows + lucid.where(no_q, a_p, 0.0) / lucid.where(no_q, a_q, 1.0)
    grows = grows + lucid.where(no_rate_q, b_p, 0.0) / lucid.where(no_rate_q, b_q, 1.0)
    a_p, a_q = lucid.where(blown, 1.0, a_p), lucid.where(blown, 1.0, a_q)
    b_p, b_q = lucid.where(blown, 1.0, b_p), lucid.where(blown, 1.0, b_q)
    return a_p, b_p, a_q, b_q, blown, grows


def _gamma_kl_plain(a_p: Tensor, b_p: Tensor, a_q: Tensor, b_q: Tensor) -> Tensor:
    a_p, b_p, a_q, b_q, blown, grows = _gamma_kl_limits(a_p, b_p, a_q, b_q)
    valid = (
        (a_p > 0.0)
        & (a_q > 0.0)
        & (b_p > 0.0)
        & (b_q > 0.0)
        & lucid.isfinite(a_p)
        & lucid.isfinite(a_q)
        & lucid.isfinite(b_p)
        & lucid.isfinite(b_q)
    )
    # The share form adds two non-negative terms.  Only a shape below the series start makes ``E``
    # a difference, which for distant shapes is one of large numbers.  ``a_q / m``, with ``m =
    # a_p b_q / b_p``, has to be in the dtype's range.
    ratio = a_q / (a_p * (b_q / b_p))
    share = (
        valid
        & lucid.isfinite(ratio)
        & (ratio > 0.0)
        & ((a_p >= _KL_FROM) | (a_q >= _KL_FROM))
        & (_at_series_start(a_p, a_q) | _close(a_p, a_q, _NEAR_V_CLIMB))
    )
    one = lucid.ones_like(a_p)
    ap, aq = lucid.where(share, a_p, one), lucid.where(share, a_q, one)
    bp, bq = lucid.where(share, b_p, one), lucid.where(share, b_q, one)
    da, db = aq - ap, bq - bp
    # ``a_q - m`` with ``m = a_p b_q / b_p``, from whichever pair of numbers is smaller: the
    # differences (0 for equal means between neighbours) or ``a_q`` and ``m`` themselves.
    mean = ap * (bq / bp)
    shifted = ap * (db / bp)
    gap = lucid.where(da.abs() + shifted.abs() < aq + mean, (da * bp - ap * db) / bp, aq - mean)
    value = _bd0_gap(aq, mean, gap) + _excess(ap, aq, da)
    # Elsewhere the Stirling regrouping; outside ``(0, inf)``, and where ``a_p < 10`` with ``a_p /
    # a_q`` beyond the dtype (the regrouping's ``bd0(a_p, a_q)`` needs it, and ``lgamma(a_q)`` is
    # large and alone there), the closed form.
    closed_lane = ~valid | ((a_p < _SERIES_FROM) & lucid.isinf(a_p.detach() / a_q.detach()))
    rest = ~share & ~closed_lane
    # A large first shape against a small second one reads its own form (``far``, below): there
    # the regrouping is held, or its overflowing rate terms meet a zero cotangent.
    big = rest & (a_p >= _SERIES_FROM) & (a_q < _SERIES_FROM)
    reg = rest & ~big
    sp, sq = lucid.where(reg, a_p, one), lucid.where(reg, a_q, one)
    rp, rq = lucid.where(reg, b_p, one), lucid.where(reg, b_q, one)
    rate_ratio = rq / rp
    # ``sq bd0(1, r) + (sp - sq)(r - 1)`` with ``r`` near 1; farther out it is ``sp (r - 1) - sq log r``,
    # whose slopes stay in the dtype's range where those of ``bd0`` in ``r`` are ``sq / r``.
    near_rate = (rate_ratio - 1.0).abs() < 0.5
    held = lucid.where(near_rate, rate_ratio, 1.0)
    rates = lucid.where(
        near_rate,
        sq * _bd0_impl(one, held) + (sp - sq) * (held - 1.0),
        sp * (rate_ratio - 1.0) - sq * (lucid.log(rq) - lucid.log(rp)),
    )
    regrouped = (
        rates
        + _bd0_impl(sq, sp)
        + _bd0_impl(sp, sq) / (2.0 * sp)
        + _stirling_remainder_impl(sq)
        - _stirling_remainder_impl(sp)
        - (sp - sq) * _digamma_remainder_impl(sp)
    )
    # The closed form is held on the other lanes, where its zero cotangent would meet an
    # overflowing term as ``0 * inf``.
    o_ap, o_bp = lucid.where(closed_lane, a_p, one), lucid.where(closed_lane, b_p, one)
    o_aq, o_bq = lucid.where(closed_lane, a_q, one), lucid.where(closed_lane, b_q, one)
    lg_q = _lgamma_positive(lucid.where(big, a_q, one))
    # A large first shape against a small second one: ``bd0(a_q, a_p)`` and the rate terms above
    # are of size ``a_p`` and cancel.  There ``lgamma(a_p)`` and ``a_p psi(a_p)`` are read through
    # ``S`` and ``D``, and what is left is ``E_p[-log q]`` less ``p``'s entropy, term by term.
    lp = lucid.where(big, a_p, _SERIES_FROM)
    lq = lucid.where(big, a_q, 1.0)
    lrp, lrq = lucid.where(big, b_p, one), lucid.where(big, b_q, one)
    log_mean_rate = lucid.log(lp) + lucid.log(lrq) - lucid.log(lrp)
    far = (
        lp * (lrq / lrp)
        + lucid.where(big, lg_q, 0.0)
        - lq * log_mean_rate
        + 0.5 * (lucid.log(lp) - _LOG_2PI - 1.0)
        + lq / (2.0 * lp)
        - (lp - lq) * _digamma_series(lp)
        - _stirling_series(lp)
    )
    regrouped = lucid.where(big, far, regrouped)
    plain = (
        o_aq * (lucid.log(o_bp) - lucid.log(o_bq))
        + _lgamma_positive(o_aq)
        - _lgamma_positive(o_ap)
        + (o_ap - o_aq) * _digamma_positive(o_ap)
        + o_ap * ((o_bq - o_bp) / o_bp)
    )
    out = lucid.where(share, value, lucid.where(closed_lane, plain, regrouped))
    return lucid.where(blown, grows, out)


def _gamma_kl_impl(a_p: Tensor, b_p: Tensor, a_q: Tensor, b_q: Tensor) -> Tensor:
    if not (_runs_metal(a_p) or _runs_kernel(_GAMMA_KERNEL_RANGE, a_p, b_p, a_q, b_q)):
        return _gamma_kl_plain(a_p, b_p, a_q, b_q)
    out = _GammaKl.apply(a_p, b_p, a_q, b_q)
    assert isinstance(out, Tensor)
    return out


def _gamma_kl(a_p: Tensor, b_p: Tensor, a_q: Tensor, b_q: Tensor) -> Tensor:
    r"""``KL(Gamma(a_p, b_p) || Gamma(a_q, b_q))`` without the cancellation of the closed form.

    The closed form ``a_q log(b_p/b_q) + lgamma(a_q) - lgamma(a_p) + (a_p - a_q) psi(a_p) + (b_q -
    b_p) a_p / b_p`` is a sum of terms of size ``a log a`` for an answer that is small between close
    laws.  It equals :math:`\mathrm{bd0}(a_q, a_p b_q / b_p) + E(a_q, a_p)` with :math:`E` as in
    :func:`_dirichlet_kl`: two non-negative terms, the first 0 for equal means.  It is read where a
    shape reaches 1 and either both are at the series start or their ratio is within 1.5.  A
    first shape ``>= 10`` against a second one below it reads :math:`a_p r + \ln\Gamma(a_q) -
    a_q \ln(a_p r) + \tfrac12\ln(a_p / 2\pi) - \tfrac12 + a_q / 2 a_p - (a_p - a_q) D(a_p) -
    S(a_p)`, ``r = b_q / b_p``, where no term is of size ``a_p``.  Other valid parameters keep the
    Stirling regrouping, and parameters outside ``(0, inf)`` the closed form (and its NaN / inf).
    """
    a_p, b_p, a_q, b_q = _common(a_p, b_p, a_q, b_q)
    return _in_float32(_gamma_kl_impl, a_p, b_p, a_q, b_q)
