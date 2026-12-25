// lucid/_C/backend/cpu/GammaScalar.h
//
// Scalar pieces of the gamma family for CPU kernels that loop over elements:
// lgamma, digamma and trigamma of a positive argument, the Stirling remainders
// S = lgamma - (Stirling's closed part) and D = -S', Loader's deviance bd0, and
// E, the Bregman divergence of lgamma less its bd0 (LCD-1050).
//
// Everything is computed in double.  The template argument T of a piece is the
// dtype of the operands: it picks the series lengths and switch points of that
// dtype, the same as the plain-op forms in lucid/distributions/_stirling_math.py
// and _stirling_kl.py, which state the identities.  A value argument V is
// ``double`` or ``Dual<N>``, so one body gives the value and its slopes.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>

// <cmath> declares it only outside strict mode.  std::lgamma writes the global
// ``signgam``, which worker threads must not share.
extern "C" double lgamma_r(double, int*);

namespace lucid::backend::cpu::gamma {

// No fused multiply-add: the plain form rounds every op on its own, and laws whose parameters
// are exactly proportional give slopes of exactly the plain form only if this does too.
#pragma clang fp contract(off)

// Every scalar log of these kernels: each element takes its own branch, which a vForce array
// call cannot serve.
inline double ln(double x) noexcept {
    return std::log(x);
}

// ── Forward-mode duals ─────────────────────────────────────────────────

// A value and its slopes in N directions.  A direction a quantity does not
// depend on has slope 0 and stays 0 through an infinite local derivative, as a
// reverse pass that never takes that path does.
template <int N>
struct Dual {
    double v = 0.0;
    std::array<double, N> d{};
    Dual() = default;
    Dual(double value) : v(value) {}  // NOLINT(google-explicit-constructor)
};

inline double times_slope(double slope, double local) noexcept {
    return slope == 0.0 ? 0.0 : slope * local;
}

// ``f(x)`` with derivative ``df``.
template <int N>
Dual<N> chain(const Dual<N>& x, double f, double df) noexcept {
    Dual<N> out(f);
    for (int i = 0; i < N; ++i)
        out.d[i] = times_slope(x.d[i], df);
    return out;
}

inline double chain(double, double f, double) noexcept {
    return f;
}

template <int N>
Dual<N> operator+(const Dual<N>& a, const Dual<N>& b) noexcept {
    Dual<N> out(a.v + b.v);
    for (int i = 0; i < N; ++i)
        out.d[i] = a.d[i] + b.d[i];
    return out;
}

template <int N>
Dual<N> operator-(const Dual<N>& a, const Dual<N>& b) noexcept {
    Dual<N> out(a.v - b.v);
    for (int i = 0; i < N; ++i)
        out.d[i] = a.d[i] - b.d[i];
    return out;
}

template <int N>
Dual<N> operator*(const Dual<N>& a, const Dual<N>& b) noexcept {
    Dual<N> out(a.v * b.v);
    for (int i = 0; i < N; ++i)
        out.d[i] = times_slope(a.d[i], b.v) + times_slope(b.d[i], a.v);
    return out;
}

// The slopes divide last, as a reverse pass does: ``q / b`` alone overflows where
// ``slope q / b`` does not.
template <int N>
Dual<N> operator/(const Dual<N>& a, const Dual<N>& b) noexcept {
    const double q = a.v / b.v;
    Dual<N> out(q);
    for (int i = 0; i < N; ++i)
        out.d[i] = a.d[i] / b.v - times_slope(b.d[i], q) / b.v;
    return out;
}

template <int N>
Dual<N> operator-(const Dual<N>& a) noexcept {
    return chain(a, -a.v, -1.0);
}

template <int N>
Dual<N> operator+(const Dual<N>& a, double b) noexcept {
    Dual<N> out = a;
    out.v += b;
    return out;
}
template <int N>
Dual<N> operator+(double a, const Dual<N>& b) noexcept {
    return b + a;
}
template <int N>
Dual<N> operator-(const Dual<N>& a, double b) noexcept {
    return a + (-b);
}
template <int N>
Dual<N> operator-(double a, const Dual<N>& b) noexcept {
    return -b + a;
}
template <int N>
Dual<N> operator*(const Dual<N>& a, double b) noexcept {
    return chain(a, a.v * b, b);
}
template <int N>
Dual<N> operator*(double a, const Dual<N>& b) noexcept {
    return b * a;
}
template <int N>
Dual<N> operator/(const Dual<N>& a, double b) noexcept {
    return chain(a, a.v / b, 1.0 / b);
}
template <int N>
Dual<N> operator/(double a, const Dual<N>& b) noexcept {
    const double q = a / b.v;
    Dual<N> out(q);
    for (int i = 0; i < N; ++i)
        out.d[i] = -times_slope(b.d[i], q) / b.v;
    return out;
}

inline double val(double x) noexcept {
    return x;
}
template <int N>
double val(const Dual<N>& x) noexcept {
    return x.v;
}

// ``x`` as the ``i``-th independent variable; a plain double carries nothing.
template <class V>
V variable(double x, int i) noexcept {
    V out(x);
    if constexpr (!std::is_same_v<V, double>)
        out.d[i] = 1.0;
    return out;
}

template <class V>
V log_(const V& x) noexcept {
    const double v = val(x);
    return chain(x, ln(v), 1.0 / v);
}

template <class V>
V log1p_(const V& x) noexcept {
    const double v = val(x);
    return chain(x, std::log1p(v), 1.0 / (1.0 + v));
}

// ── The windows of a dtype ─────────────────────────────────────────────

template <class T>
struct Window;

template <>
struct Window<float> {
    static constexpr int series_terms = 4;
    static constexpr int climb_to = 6;
    static constexpr int bd0_terms = 7;
    static constexpr int bregman_terms = 4;
    static constexpr double ratio_floor = 1e-30;
};

template <>
struct Window<double> {
    static constexpr int series_terms = 10;
    static constexpr int climb_to = 10;
    static constexpr int bd0_terms = 18;
    static constexpr int bregman_terms = 9;
    static constexpr double ratio_floor = 1e-290;
};

inline constexpr double kSeriesFrom = 10.0;
inline constexpr double kShiftFrom = 1.0;
inline constexpr double kBd0V = 0.3;
inline const double kLog2Pi = ln(2.0 * std::numbers::pi);
inline const double kHalfLog2Pi = 0.5 * kLog2Pi;

template <class T>
bool is_finite_as(double x) noexcept {
    return std::isfinite(static_cast<T>(x));
}

// ``1 / z`` is beyond T (a subnormal, or 0).
template <class T>
bool overflowing_reciprocal(double z) noexcept {
    return std::isinf(T(1) / static_cast<T>(z));
}

template <class T>
double tiny() noexcept {
    return static_cast<double>(std::numeric_limits<T>::min());
}

// ── lgamma, digamma, trigamma ──────────────────────────────────────────

// lgamma for a positive argument: +inf at 0, NaN below 0 and at +inf.
inline double lgamma_positive(double z) noexcept {
    if (z < 0.0 || std::isinf(z))
        return std::numeric_limits<double>::quiet_NaN();
    int sign = 0;
    return ::lgamma_r(z, &sign);
}

// psi(z) = log z - 1/(2z) - u P(u), u = 1/z^2: a fit on u in [0, 1/64].
inline constexpr double kPsiFit[] = {0.08333333333333287,  -0.008333333331168558,
                                     0.003968252342841619, -0.004166217650696842,
                                     0.007519088230747095, -0.017711160415846534};
// psi'(z) = 1/z + u/2 + (u/z) Q(u).
inline constexpr double kTrigammaFit[] = {0.1666666666666603,  -0.03333333330396469,
                                          0.02380950174113664, -0.033327227198005537,
                                          0.07498454186764437, -0.20667659543769643};
inline constexpr double kPsiFrom = 8.0;

template <std::size_t M>
double horner(const double (&c)[M], double u) noexcept {
    double acc = c[M - 1];
    for (std::size_t k = M - 1; k-- > 0;)
        acc = acc * u + c[k];
    return acc;
}

inline double digamma_positive(double z) noexcept {
    if (z >= kPsiFrom) {
        const double r = 1.0 / z, u = r * r;
        return ln(z) - 0.5 * r - u * horner(kPsiFit, u);
    }
    // psi(z) = log1p(z/8) - [1/(2b) + u P(u) - log 8 + sum_{0<k<8} 1/(z+k)] - 1/z, b = z + 8.
    constexpr double kShift = 8.0;
    const double r = 1.0 / (z + kShift), u = r * r;
    double total = (0.5 * r + u * horner(kPsiFit, u)) - 3.0 * std::numbers::ln2;
    for (int k = 7; k > 0; --k)
        total += 1.0 / (z + k);
    return (std::log1p(z * (1.0 / kShift)) - total) - 1.0 / z;
}

inline double trigamma_positive(double z) noexcept {
    double acc = 0.0;
    for (int k = 0; k < 8 && z < kPsiFrom; ++k, z += 1.0) {
        const double r = 1.0 / z;
        acc += r * r;
    }
    const double r = 1.0 / z, u = r * r;
    return acc + r * (1.0 + 0.5 * r + u * horner(kTrigammaFit, u));
}

// ``g psi'(x)``, as ``g / x / x`` where psi' overflows and the product does not.
inline double digamma_cotangent(double g, double x) noexcept {
    const double slope = trigamma_positive(x);
    if (std::isinf(slope) && x != 0.0 && std::fabs(x) < 0.5)
        return g / x / x;
    return g * slope;
}

template <class V>
V lgamma_v(const V& x) noexcept {
    const double v = val(x);
    if constexpr (std::is_same_v<V, double>)
        return lgamma_positive(v);
    else
        return chain(x, lgamma_positive(v), digamma_positive(v));
}

template <class V>
V digamma_v(const V& x) noexcept {
    const double v = val(x);
    if constexpr (std::is_same_v<V, double>)
        return digamma_positive(v);
    else
        return chain(x, digamma_positive(v), trigamma_positive(v));
}

// ── Stirling's remainders ──────────────────────────────────────────────

// B_2k / (2k (2k - 1)) and B_2k / (2k): S(z) = sum s_k / z^(2k-1), D = -S'.
inline constexpr double kBernoulli[] = {1.0 / 6,       -1.0 / 30,      1.0 / 42, -1.0 / 30,
                                        5.0 / 66,      -691.0 / 2730,  7.0 / 6,  -3617.0 / 510,
                                        43867.0 / 798, -174611.0 / 330};

inline constexpr auto kSCoeffs = [] {
    std::array<double, 10> c{};
    for (int k = 1; k <= 10; ++k)
        c[k - 1] = kBernoulli[k - 1] / (2 * k * (2 * k - 1));
    return c;
}();

inline constexpr auto kDCoeffs = [] {
    std::array<double, 10> c{};
    for (int k = 1; k <= 10; ++k)
        c[k - 1] = kBernoulli[k - 1] / (2 * k);
    return c;
}();

// D(z) from its series, z at or above the dtype's series start.
template <class T, class V>
V d_series(const V& z) noexcept {
    const V r = 1.0 / z;
    const V r2 = r * r;
    V acc(kDCoeffs[Window<T>::series_terms - 1]);
    for (int k = Window<T>::series_terms - 2; k >= 0; --k)
        acc = acc * r2 + kDCoeffs[k];
    return r2 * acc;
}

template <class T>
double s_series_value(double z) noexcept {
    const double r = 1.0 / z, r2 = r * r;
    double acc = kSCoeffs[Window<T>::series_terms - 1];
    for (int k = Window<T>::series_terms - 2; k >= 0; --k)
        acc = acc * r2 + kSCoeffs[k];
    return r * acc;
}

// S(z) from its series, with the slope -D of the same truncation.
template <class T, class V>
V s_series(const V& z) noexcept {
    const double v = val(z);
    if constexpr (std::is_same_v<V, double>)
        return s_series_value<T>(v);
    else
        return chain(z, s_series_value<T>(v), -d_series<T>(v));
}

// The slope of S for z >= 1 as a polynomial in u = 1/z (D = u^2 Q(u)): the two
// of lucid/distributions/_stirling_math.py.
inline constexpr double kDPoly32[] = {0.0833305418,  5.6098881e-05, -0.00869632978, 0.000953908602,
                                      0.00342521444, -0.002399422,  0.000545652583};
inline constexpr double kDPoly64[] = {  // in v = u - 0.5
    0.08145138184591268,     -0.006860457812027747,   -0.004612033064751356,
    0.003184196322187191,    -0.0006132965317880228,  -0.0007404818153163743,
    0.0009497415957355592,   -0.0005576502053442126,  2.9512974198917894e-05,
    0.00035890012626159406,  -0.000501119676617282,   0.00040845339397965524,
    -0.00015938341851092736, -0.00014217568655209932, 0.0003956720079417596,
    -0.0005122320293648941,  0.0004390446681597572,   -0.0002578261749651537,
    9.394713556621444e-05,   0.00037904737065558227,  -0.0014829361800630344,
    0.001829504253933831,    1.9359126832121823e-05,  -0.0017442302311068939,
    0.0010260832929082856};

template <class T>
double d_from_one(double z) noexcept {
    const double u = 1.0 / z;
    if constexpr (std::is_same_v<T, float>)
        return u * u * horner(kDPoly32, u);
    else
        return z < kSeriesFrom ? u * u * horner(kDPoly64, u - 0.5) : d_series<double>(z);
}

template <class T, class V>
V digamma_remainder(const V& z) noexcept;

// S(z) for any positive z.
template <class T, class V>
V stirling_remainder(const V& z) noexcept {
    if (val(z) >= kSeriesFrom)
        return s_series<T>(z);
    const double v = val(z);
    const double value = lgamma_positive(v) - ((v - 0.5) * ln(v) - v + kHalfLog2Pi);
    if constexpr (std::is_same_v<V, double>)
        return value;
    else
        // The same D a caller subtracts, so the two slopes cancel exactly.
        return chain(z, value, -digamma_remainder<T>(v));
}

// D(z) = log z - 1/(2z) - psi(z) for any positive z.
template <class T, class V>
V digamma_remainder(const V& z) noexcept {
    const double v = val(z);
    if (!(v >= kShiftFrom))
        return log_(z) - 0.5 / z - digamma_v(z);
    constexpr int kSteps = Window<T>::climb_to - 1;
    const double up = std::ceil(Window<T>::climb_to - v);
    const int k = up > 0.0 ? (up < kSteps ? static_cast<int>(up) : kSteps) : 0;
    const V b = z + static_cast<double>(k);
    V gap(0.0);
    for (int j = 0; j < k; ++j) {
        const V u = 1.0 / (z + static_cast<double>(j));
        gap = gap + (u - log1p_(u));
    }
    return d_series<T>(b) - static_cast<double>(0.5 * k) / (b * z) + gap;
}

// ``c n / d``, with c inside every quotient by d: ``n / d^2`` alone overflows
// for a tiny d where the slope of the product does not.
template <class V>
V times_ratio(const V& c, const V& n, const V& d) noexcept {
    const double q = val(n) / val(d);
    if constexpr (std::is_same_v<V, double>) {
        return c * q;
    } else {
        const double by_n = c.v / d.v;
        V out(c.v * q);
        for (std::size_t i = 0; i < out.d.size(); ++i)
            out.d[i] =
                times_slope(c.d[i], q) + times_slope(n.d[i], by_n) - times_slope(d.d[i], by_n * q);
        return out;
    }
}

// ``c D(z)`` and ``c psi(z)``.  The slope in z is formed with c inside, as
// ``c / z / z``: psi'(z) and 1/z^2 overflow for a tiny z where the product,
// with c of the size of z, does not.
template <class T, class V>
V times_digamma(const V& c, const V& z) noexcept {
    const double cv = val(c), zv = val(z);
    const double psi = digamma_positive(zv);
    if constexpr (std::is_same_v<V, double>) {
        return cv * psi;
    } else {
        const double by_z = digamma_cotangent(cv, zv);
        V out(cv * psi);
        for (std::size_t i = 0; i < out.d.size(); ++i)
            out.d[i] = times_slope(c.d[i], psi) + times_slope(z.d[i], by_z);
        return out;
    }
}

template <class T, class V>
V times_digamma_remainder(const V& c, const V& z) noexcept {
    const double cv = val(c), zv = val(z);
    if constexpr (std::is_same_v<V, double>) {
        return cv * digamma_remainder<T>(zv);
    } else {
        if (zv >= kShiftFrom)
            return c * digamma_remainder<T>(z);
        const double d = digamma_remainder<T>(zv);
        const double by_z = cv / zv + 0.5 * cv / zv / zv - digamma_cotangent(cv, zv);
        V out(cv * d);
        for (std::size_t i = 0; i < out.d.size(); ++i)
            out.d[i] = times_slope(c.d[i], d) + times_slope(z.d[i], by_z);
        return out;
    }
}

// ── bd0 ────────────────────────────────────────────────────────────────

// v^2 -> sum_j v^(2j) / (2j + 3), the terms of the dtype.
template <class T, class V>
V bd0_poly(const V& v2) noexcept {
    constexpr int kTerms = Window<T>::bd0_terms;
    V acc(1.0 / (2 * kTerms + 1));
    for (int j = kTerms - 2; j >= 0; --j)
        acc = acc * v2 + 1.0 / (2 * j + 3);
    return acc;
}

// bd0(x, m) = x log(x/m) + m - x, for a caller that holds gap = x - m.
template <class T, class V>
V bd0_gap(const V& x, const V& m, const V& gap) noexcept {
    const V v = gap / (x + m);
    if (std::fabs(val(v)) < kBd0V) {
        const V v2 = v * v;
        return gap * v + 2.0 * x * v * v2 * bd0_poly<T>(v2);
    }
    // The exact slopes log(x/m) + 1, -x/m and -1: through the quotient's own
    // slope ``x / m / m`` overflows.
    const double xv = val(x), mv = val(m);
    const double log = ln(xv / mv);
    if constexpr (std::is_same_v<V, double>) {
        return xv * log - val(gap);
    } else {
        V out(xv * log - val(gap));
        for (std::size_t i = 0; i < out.d.size(); ++i)
            out.d[i] = times_slope(x.d[i], log + 1.0) - times_slope(m.d[i], xv / mv) - gap.d[i];
        return out;
    }
}

// log(a / s), 0 < a <= s, also where the quotient underflows T.
template <class T, class V>
V log_quotient(const V& a, const V& s) noexcept {
    const V q = a / s;
    if (val(q) < tiny<T>())
        return log_(a) - log_(s);
    return log_(q);
}

// bd0 with its exact slopes log(x/m) and 1 - x/m, read from t = (x - m)/m.
template <class T, class V>
V bd0(const V& x, const V& m) noexcept {
    const double xv = val(x), mv = val(m), gap = xv - mv;
    const bool near = std::fabs(gap / (xv + mv)) < kBd0V;
    const double value = near ? bd0_gap<T>(xv, mv, gap) : xv * ln(xv / mv) + mv - xv;
    if constexpr (std::is_same_v<V, double>) {
        return value;
    } else {
        const double t = gap / mv;
        const double dx = near ? std::log1p(t) : log_quotient<T>(xv, mv);
        V out(value);
        for (std::size_t i = 0; i < out.d.size(); ++i)
            out.d[i] = times_slope(x.d[i], dx) + times_slope(m.d[i], -t);
        return out;
    }
}

// ── E(y, x) = lgamma(y) - lgamma(x) - psi(x) d - bd0(y, x), d = y - x ──

// x h = bd0(x, y) and x big = bd0(y, x) for t = d / x, from one series.
template <class T, class V>
void deviance_pair(const V& x, const V& y, const V& d, V& h, V& big) noexcept {
    const V t = d / x;
    const V w = d / (2.0 * x + d);
    const V lead = t * w;
    if (std::fabs(val(w)) < kBd0V) {
        const V w2 = w * w;
        const V odd = 2.0 * w * w2 * bd0_poly<T>(w2);
        h = lead - odd;
        big = lead + (1.0 + t) * odd;
        return;
    }
    const V log = log_(y / x);
    h = t - log;
    big = (1.0 + t) * log - t;
}

// S(y) - S(x) - S'(x) d for x, y at the series start.
template <class T, class V>
V bregman_series(const V& x, const V& y, const V& d) noexcept {
    const V r = 1.0 / x, q = 1.0 / y;
    const V r2 = r * r, q2 = q * q, both = r + q;
    V g(1.0), h(1.0), qn = q;
    V total = V(kSCoeffs[0]) * h;
    for (int k = 1; k < Window<T>::bregman_terms; ++k) {
        const V up = r2 * g + qn * both;
        h = r2 * (h + g) + r * qn + up;
        g = up;
        qn = qn * q2;
        total = total + kSCoeffs[k] * h;
    }
    const V xq = x * q;
    const V v = val(xq) < 0.5 ? 1.0 - xq : d * q;
    return (d * r) * v * (r * total);
}

template <class T, class V>
V excess(const V& x, const V& y, const V& d) noexcept {
    constexpr int kStart = Window<T>::climb_to;
    const double low = val(x) < val(y) ? val(x) : val(y);
    const double up = std::ceil(kStart - low);
    const int k = up > 0.0 ? (up < kStart ? static_cast<int>(up) : kStart) : 0;
    const V xk = x + static_cast<double>(k), yk = y + static_cast<double>(k);
    V h_far, big_far;
    deviance_pair<T>(xk, yk, d, h_far, big_far);
    const V far = 0.5 * h_far + bregman_series<T>(xk, yk, d);
    if (k == 0)
        return far;
    // sum_{j<k} h(t_j) = h(prod (1 + t_j) - 1) - (prod - 1 - sum t_j).
    V p(0.0), rest(0.0), xj = x;
    for (int j = 0; j < k; ++j) {
        const V t = d / xj;
        const V cross = t * p;
        rest = rest + cross;
        p = p + t + cross;
        xj = xj + 1.0;
    }
    const V gaps = bd0_gap<T>(V(1.0), 1.0 + p, -p) - rest;
    V h0, big0;
    deviance_pair<T>(x, y, d, h0, big0);
    return xk * big_far + far + gaps - x * big0;
}

#pragma clang fp contract(on)

}  // namespace lucid::backend::cpu::gamma
