// lucid/_C/backend/gpu/GammaKl.h
//
// KL(Dirichlet(a) || Dirichlet(b)) and KL(Gamma(ap, bp) || Gamma(aq, bq)) with
// their backwards on the GPU stream, one thread per batch element (LCD-1050).
//
// The statement of both is lucid/distributions/_stirling_kl.py, which carries
// the derivations; it evaluates every form on every element.  Here each element
// takes its own form, in float32, with that module's float32 windows and the
// float32 lgamma / digamma of lucid/_ops/composite/_gamma.py.  Slopes are
// forward-mode duals.  Sources are built with MathMode::Safe and unfused:
// equal products and proportional laws must cancel exactly.

#pragma once

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "BinaryKernelLoad.h"

namespace lucid {
namespace gpu {

// The most components one thread's work arrays hold; more take the plain form.
inline constexpr int kDirichletKlMaxComponents = 64;

namespace gamma_kl_detail {

namespace mx = ::mlx::core;

// A float32 literal that reads back as ``v``.
inline std::string literal(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.8ef", static_cast<double>(static_cast<float>(v)));
    return buf;
}

// The Lanczos g = 5 set of _gamma.py in its difference form: c1, 1/t0 and the
// (slope, intercept) of the three paired partial fractions.
inline std::string lanczos_src() {
    constexpr double p[7] = {1.000000000190015,  76.18009172947146,  -86.50532032941677,
                             24.01409824083091,  -1.231739572450155, 0.1208650973866179e-2,
                             -0.5395239384953e-5};
    const double t0 = 5.5;
    double s0 = p[0];
    for (int k = 1; k <= 6; ++k)
        s0 += p[k] / k;
    double diff[6];
    for (int k = 1; k <= 6; ++k)
        diff[k - 1] = -p[k] / (k * s0);
    std::string out = "constant float kLgC1 = " + literal(__builtin_log(t0) - 1.0) +
                      ";\nconstant float kLgInvT0 = " + literal(1.0 / t0) + ";\n";
    std::string slopes, intercepts;
    for (int i = 0; i < 6; i += 2) {
        slopes += literal(diff[i] + diff[i + 1]) + ",";
        intercepts += literal(diff[i] * (i + 2) + diff[i + 1] * (i + 1)) + ",";
    }
    out += "constant float kLgSlope[3] = {" + slopes + "};\n";
    out += "constant float kLgInter[3] = {" + intercepts + "};\n";
    return out;
}

// Special functions, duals and the pieces both laws read.
inline constexpr const char* kCommonSrc = R"MSL(
#pragma clang fp contract(off)

constant float kLog2Pi = 1.8378770664093453f;
constant float kHalfLog2Pi = 0.9189385332046727f;
constant float kSeriesFrom = 10.0f;
constant float kRatioFloor = 1e-30f;
constant float kTiny = 1.1754944e-38f;
constant float kStandIn = 1.0842022e-19f;  // sqrt(kTiny)

constant float kSC[4] = {0.083333333333333333f, -0.0027777777777777778f,
                         0.00079365079365079365f, -0.00059523809523809524f};
constant float kDC[4] = {0.083333333333333333f, -0.0083333333333333333f,
                         0.003968253968253968f, -0.0041666666666666667f};
constant float kDPoly[7] = {0.0833305418f, 5.6098881e-05f, -0.00869632978f, 0.000953908602f,
                            0.00342521444f, -0.002399422f, 0.000545652583f};

inline float ln_(float x) { return metal::precise::log(x); }

inline float log1p_f(float x) {
    float u = 1.0f + x;
    if (u == 1.0f)
        return x;
    if (metal::isinf(u))
        return ln_(u);
    return ln_(u) * (x / (u - 1.0f));
}

// 1 / z is beyond float32 (a subnormal, which a GPU reads as 0, or 0).
inline bool over_reciprocal(float z) { return metal::isinf(1.0f / z); }

inline float lg_core(float a) {
    float am1 = a - 1.0f;
    bool hi = am1 >= 0.5f;
    float z = hi ? am1 - 1.0f : am1;
    float shifted = z, total = 0.0f;
    for (int i = 0; i < 3; ++i) {
        shifted = shifted + 1.0f;
        float upper = shifted + 1.0f;
        float frac = (z * kLgSlope[i] + kLgInter[i]) / (shifted * upper);
        total = i == 0 ? frac : total + frac;
        shifted = upper;
    }
    float diff = z * kLgC1 + (z + 0.5f) * log1p_f(z * kLgInvT0) + log1p_f(z * total);
    return diff + ln_(hi ? am1 : 1.0f);
}

inline float lgamma_f(float x) {
    if (x < 0.0f || metal::isinf(x))
        return NAN;
    bool low = x < 0.5f;
    return lg_core(low ? x + 1.0f : x) - ln_(low ? x : 1.0f);
}

// For x >= 0; a negative one runs the same series, as the plain form does.
inline float digamma_f(float x) {
    float xk = x;
    float rec[3];
    for (int k = 0; k < 3; ++k) {
        xk = xk + 1.0f;
        rec[k] = 1.0f / xk;
    }
    float r = 1.0f / (xk + 1.0f);
    float r2 = r * r;
    // B_2k / (2k), k = 1..4.
    float poly = r2 * -0.0041666666666666667f + 0.003968253968253968f;
    poly = poly * r2 + -0.0083333333333333333f;
    poly = poly * r2 + 0.083333333333333333f;
    float total = (0.5f * r + r2 * poly) - 1.3862943611198906f;
    for (int k = 2; k >= 0; --k)
        total = total + rec[k];
    return (log1p_f(x * 0.25f) - total) - 1.0f / x;
}

inline float trigamma_f(float z) {
    float acc = 0.0f;
    for (int k = 0; k < 8 && z < 8.0f; ++k, z += 1.0f) {
        float r = 1.0f / z;
        acc += r * r;
    }
    float r = 1.0f / z, u = r * r;
    float q = u * -0.033327227198005537f + 0.02380950174113664f;
    q = q * u + -0.03333333330396469f;
    q = q * u + 0.1666666666666603f;
    return acc + r * (1.0f + 0.5f * r + u * q);
}

// g psi'(x), as g / x / x where psi' overflows and the product does not.
inline float digamma_cot(float g, float x) {
    float slope = trigamma_f(x);
    if (metal::isinf(slope) && x != 0.0f && metal::fabs(x) < 0.5f)
        return g / x / x;
    return g * slope;
}

// A value and its slopes in N directions; a slope of 0 stays 0 through an
// infinite local derivative, as a reverse pass that never takes that path.
inline float times_slope(float slope, float local) { return slope == 0.0f ? 0.0f : slope * local; }

template <int N>
struct Du {
    float v;
    float d[N];
};
typedef Du<3> D3;
typedef Du<4> D4;

template <int N>
inline Du<N> cst(float v) {
    Du<N> o;
    o.v = v;
    for (int i = 0; i < N; ++i)
        o.d[i] = 0.0f;
    return o;
}
template <int N>
inline Du<N> var(float v, int at) {
    Du<N> o = cst<N>(v);
    o.d[at] = 1.0f;
    return o;
}
template <int N>
inline Du<N> chain(Du<N> x, float f, float df) {
    Du<N> o;
    o.v = f;
    for (int i = 0; i < N; ++i)
        o.d[i] = times_slope(x.d[i], df);
    return o;
}
template <int N>
inline Du<N> operator+(Du<N> a, Du<N> b) {
    a.v = a.v + b.v;
    for (int i = 0; i < N; ++i)
        a.d[i] = a.d[i] + b.d[i];
    return a;
}
template <int N>
inline Du<N> operator-(Du<N> a, Du<N> b) {
    a.v = a.v - b.v;
    for (int i = 0; i < N; ++i)
        a.d[i] = a.d[i] - b.d[i];
    return a;
}
template <int N>
inline Du<N> operator*(Du<N> a, Du<N> b) {
    Du<N> o;
    o.v = a.v * b.v;
    for (int i = 0; i < N; ++i)
        o.d[i] = times_slope(a.d[i], b.v) + times_slope(b.d[i], a.v);
    return o;
}
template <int N>
inline Du<N> operator/(Du<N> a, Du<N> b) {
    float q = a.v / b.v;
    Du<N> o;
    o.v = q;
    for (int i = 0; i < N; ++i)
        o.d[i] = a.d[i] / b.v - times_slope(b.d[i], q) / b.v;
    return o;
}
template <int N>
inline Du<N> operator+(Du<N> a, float b) {
    a.v = a.v + b;
    return a;
}
template <int N>
inline Du<N> operator+(float a, Du<N> b) {
    return b + a;
}
template <int N>
inline Du<N> operator-(Du<N> a, float b) {
    return a + (-b);
}
template <int N>
inline Du<N> operator-(float a, Du<N> b) {
    return chain(b, -b.v, -1.0f) + a;
}
template <int N>
inline Du<N> operator*(Du<N> a, float b) {
    return chain(a, a.v * b, b);
}
template <int N>
inline Du<N> operator*(float a, Du<N> b) {
    return b * a;
}
template <int N>
inline Du<N> operator/(Du<N> a, float b) {
    return chain(a, a.v / b, 1.0f / b);
}
template <int N>
inline Du<N> operator/(float a, Du<N> b) {
    float q = a / b.v;
    Du<N> o;
    o.v = q;
    for (int i = 0; i < N; ++i)
        o.d[i] = -times_slope(b.d[i], q) / b.v;
    return o;
}
template <int N>
inline Du<N> log_(Du<N> x) {
    return chain(x, ln_(x.v), 1.0f / x.v);
}
template <int N>
inline Du<N> log1p_(Du<N> x) {
    return chain(x, log1p_f(x.v), 1.0f / (1.0f + x.v));
}
template <int N>
inline Du<N> lgamma_v(Du<N> x) {
    return chain(x, lgamma_f(x.v), digamma_f(x.v));
}

// D(z) and S(z) from their series.
inline float d_series_f(float z) {
    float r = 1.0f / z, r2 = r * r;
    float acc = kDC[3];
    for (int k = 2; k >= 0; --k)
        acc = acc * r2 + kDC[k];
    return r2 * acc;
}
inline float s_series_f(float z) {
    float r = 1.0f / z, r2 = r * r;
    float acc = kSC[3];
    for (int k = 2; k >= 0; --k)
        acc = acc * r2 + kSC[k];
    return r * acc;
}
template <int N>
inline Du<N> d_series(Du<N> z) {
    Du<N> r = 1.0f / z;
    Du<N> r2 = r * r;
    Du<N> acc = cst<N>(kDC[3]);
    for (int k = 2; k >= 0; --k)
        acc = acc * r2 + kDC[k];
    return r2 * acc;
}
template <int N>
inline Du<N> s_series(Du<N> z) {
    return chain(z, s_series_f(z.v), -d_series_f(z.v));
}
inline float d_from_one(float z) {
    float u = 1.0f / z;
    float acc = kDPoly[6];
    for (int k = 5; k >= 0; --k)
        acc = acc * u + kDPoly[k];
    return u * u * acc;
}

template <int N>
inline Du<N> bd0_poly(Du<N> v2) {
    Du<N> acc = cst<N>(1.0f / 15.0f);
    for (int j = 5; j >= 0; --j)
        acc = acc * v2 + 1.0f / float(2 * j + 3);
    return acc;
}

// bd0(x, m) = x log(x/m) + m - x, for a caller that holds gap = x - m.  The
// partials are those of a reverse pass, each cotangent divided last: 1 / (x + m)
// alone is a subnormal (flushed) for huge operands.
template <int N>
inline Du<N> bd0_gap(Du<N> x, Du<N> m, Du<N> gap) {
    float sum = x.v + m.v;
    float v = gap.v / sum;
    float value, by_x, by_m, by_gap;
    if (metal::fabs(v) < 0.3f) {
        float v2 = v * v;
        float poly = 1.0f / 15.0f, dpoly = 0.0f;
        for (int j = 5; j >= 0; --j) {
            dpoly = dpoly * v2 + poly;
            poly = poly * v2 + 1.0f / float(2 * j + 3);
        }
        float odd = v * v2 * poly;
        value = gap.v * v + 2.0f * x.v * odd;
        float by_v = gap.v + 2.0f * x.v * (3.0f * v2 * poly + 2.0f * v2 * v2 * dpoly);
        float c = by_v / sum;
        by_x = 2.0f * odd - c * v;
        by_m = -(c * v);
        by_gap = v + c;
    } else {
        float log = ln_(x.v / m.v);
        value = x.v * log - gap.v;
        by_x = log + 1.0f;
        by_m = -(x.v / m.v);
        by_gap = -1.0f;
    }
    Du<N> o;
    o.v = value;
    for (int i = 0; i < N; ++i)
        o.d[i] = times_slope(x.d[i], by_x) + times_slope(m.d[i], by_m) +
                 times_slope(gap.d[i], by_gap);
    return o;
}

// x h = bd0(x, y) and x big = bd0(y, x) for t = d / x, from one series.
template <int N>
inline void deviance_pair(Du<N> x, Du<N> y, Du<N> d, thread Du<N>& h, thread Du<N>& big) {
    Du<N> t = d / x;
    Du<N> w = d / (2.0f * x + d);
    Du<N> lead = t * w;
    if (metal::fabs(w.v) < 0.3f) {
        Du<N> w2 = w * w;
        Du<N> odd = 2.0f * w * w2 * bd0_poly(w2);
        h = lead - odd;
        big = lead + (1.0f + t) * odd;
        return;
    }
    Du<N> log = log_(y / x);
    h = t - log;
    big = (1.0f + t) * log - t;
}

// S(y) - S(x) - S'(x) d for x, y at the series start.
template <int N>
inline Du<N> bregman_series(Du<N> x, Du<N> y, Du<N> d) {
    Du<N> r = 1.0f / x, q = 1.0f / y;
    Du<N> r2 = r * r, q2 = q * q, both = r + q;
    Du<N> g = cst<N>(1.0f), h = cst<N>(1.0f), qn = q;
    Du<N> total = cst<N>(kSC[0]) * h;
    for (int k = 1; k < 4; ++k) {
        Du<N> up = r2 * g + qn * both;
        h = r2 * (h + g) + r * qn + up;
        g = up;
        qn = qn * q2;
        total = total + kSC[k] * h;
    }
    Du<N> xq = x * q;
    Du<N> v = xq.v < 0.5f ? 1.0f - xq : d * q;
    return (d * r) * v * (r * total);
}

// E(y, x) = lgamma(y) - lgamma(x) - psi(x) d - bd0(y, x), d = y - x.
template <int N>
inline Du<N> excess(Du<N> x, Du<N> y, Du<N> d) {
    float low = x.v < y.v ? x.v : y.v;
    float up = metal::ceil(6.0f - low);
    int k = up > 0.0f ? (up < 6.0f ? int(up) : 6) : 0;
    Du<N> xk = x + float(k), yk = y + float(k);
    Du<N> h_far, big_far;
    deviance_pair(xk, yk, d, h_far, big_far);
    Du<N> far = 0.5f * h_far + bregman_series(xk, yk, d);
    if (k == 0)
        return far;
    // sum_{j<k} h(t_j) = h(prod (1 + t_j) - 1) - (prod - 1 - sum t_j).
    Du<N> p = cst<N>(0.0f), rest = cst<N>(0.0f), xj = x;
    for (int j = 0; j < k; ++j) {
        Du<N> t = d / xj;
        Du<N> cross = t * p;
        rest = rest + cross;
        p = p + t + cross;
        xj = xj + 1.0f;
    }
    Du<N> gaps = bd0_gap(cst<N>(1.0f), 1.0f + p, chain(p, -p.v, -1.0f)) - rest;
    Du<N> h0, big0;
    deviance_pair(x, y, d, h0, big0);
    return xk * big_far + far + gaps - x * big0;
}

// log(a / s), also where the quotient underflows.
inline float log_quotient(float a, float s) {
    float q = a / s;
    return q < kTiny ? ln_(a) - ln_(s) : ln_(q);
}
)MSL";

// The Dirichlet element: _dirichlet_kl_plain, one form.
// Its statements are those of ../cpu/GammaKl.h in MSL, which cannot include that
// header (no double, address spaces); the clone detector is told so.
inline constexpr const char* kDirichletSrc = R"MSL(
#pragma clang fp contract(off)

constant float kCentredFrom = 10.0f;
constant float kShiftFrom = 1.0f;
constant float kNearV = 0.5f;
constant float kShareVClimb = 0.3f;
constant float kRescale = 0.25f;  // small enough for the sum, too large to flush a term

// The work arrays of one column of K components.
template <int KN>
struct Column {
    int k;
    float a[KN], b[KN];    // the operands
    float ga[KN], gb[KN];  // their cotangents
    float share_a[KN], drem_a[KN], share_b[KN], drem_b[KN];
    float w0[KN], w1[KN], w2[KN], w3[KN], w4[KN], w5[KN], w6[KN], w7[KN];
    float kept_a[KN], kept_b[KN];  // the slopes while dirichlet_rescaled runs again
};

// The index of the largest of x, the first of equals.
inline int dominant(const thread float* x, int k) {
    int at = 0;
    for (int i = 1; i < k; ++i)
        if (x[i] > x[at])
            at = i;
    return at;
}

// The Stirling frame of one concentration vector: its totals, and on a centred
// vector (positive, a finite total from 10) the log shares and R = log B - sum
// x log(x/s) with the slopes a backward needs.
struct Frame {
    float total = 0.0f;
    bool big = false;
    int dom = 0;
    float rest = 0.0f;  // the sum of all but the largest
    float tail = 0.0f;
    float tail_ds = 0.0f;
};

Frame frame(const thread float* x, int k, thread float* share, thread float* drem) {
    Frame f;
    for (int i = 0; i < k; ++i)
        f.total += x[i];
    float low = x[0];
    for (int i = 1; i < k; ++i)
        low = metal::min(low, x[i]);
    f.big = low > 0.0f && metal::isfinite(f.total) && f.total >= kCentredFrom;
    if (!f.big)
        return f;

    const float s = f.total;
    f.dom = dominant(x, k);
    for (int i = 0; i < k; ++i)
        if (i != f.dom)
            f.rest += x[i];
    float shares = 0.0f, remainders = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float z = x[i];
        share[i] = i == f.dom ? log1p_f(-f.rest / s) : log_quotient(z, s);
        shares += share[i];
        const bool sub = z < kSeriesFrom && over_reciprocal(z);
        float rem;
        if (z >= kSeriesFrom)
            rem = s_series_f(z);
        else if (sub)
            rem = -0.5f * ln_(z) - kHalfLog2Pi;
        else
            rem = lgamma_f(z) - ((z - 0.5f) * ln_(z) - z + kHalfLog2Pi);
        remainders += rem;
        if (z >= kShiftFrom)
            drem[i] = -d_from_one(z);
        else if (sub)
            drem[i] = -0.5f / z;
        else
            drem[i] = digamma_f(z) - ln_(z) + 0.5f / z;
    }
    const float half_km = 0.5f * float(k - 1);
    f.tail = -0.5f * shares + half_km * (kLog2Pi - ln_(s)) + remainders - s_series_f(s);
    f.tail_ds = -half_km / s + d_from_one(s);
    return f;
}

// Send the cotangent ``w`` of a centred frame's tail, and ``extra`` of its
// shares (nullptr for none), to the components ``gx``.
void frame_backward(const thread Frame& f,
                    const thread float* x,
                    int k,
                    const thread float* drem,
                    float w,
                    const thread float* extra,
                    thread float* gx) {
    const float s = f.total;
    const float u = -f.rest / s;
    float to_s = w * f.tail_ds, to_rest = 0.0f;
    for (int i = 0; i < k; ++i) {
        gx[i] += w * drem[i];
        const float c = (extra ? extra[i] : 0.0f) - 0.5f * w;
        if (i == f.dom) {
            const float through = c / (1.0f + u);
            to_rest += -through / s;
            to_s += through / s * (f.rest / s);
        } else {
            gx[i] += c / x[i];
            to_s -= c / s;
        }
    }
    for (int i = 0; i < k; ++i)
        gx[i] += i == f.dom ? to_s : to_s + to_rest;
}

// ``g`` times the slopes of log B(x), centred or plain, added to ``gx``.
// ``share`` and ``drem`` are the frame's; ``work`` is k floats.
void log_beta_backward(const thread Frame& f,
                       const thread float* x,
                       int k,
                       const thread float* share,
                       const thread float* drem,
                       float g,
                       thread float* work,
                       thread float* gx) {
    if (f.big) {
        for (int i = 0; i < k; ++i) {
            gx[i] += g * share[i];
            work[i] = g * x[i];
        }
        frame_backward(f, x, k, drem, g, work, gx);
        return;
    }
    const float total = g * digamma_f(f.total);
    for (int i = 0; i < k; ++i)
        gx[i] += g * digamma_f(x[i]) - total;
}

float
log_beta_value(const thread Frame& f, const thread float* x, int k, const thread float* share) {
    float out = 0.0f;
    if (f.big) {
        for (int i = 0; i < k; ++i)
            out += x[i] * share[i];
        return out + f.tail;
    }
    for (int i = 0; i < k; ++i)
        out += lgamma_f(x[i]);
    return out - lgamma_f(f.total);
}

// The share form: sum bd0(b_i, s_b a_i / s_a) + sum E(b_i, a_i) - E(s_b, s_a).
template <int KN>
float dirichlet_shares(thread Column<KN>& c, float g) {
    const int k = c.k;
    const thread float* a = c.a;
    const thread float* b = c.b;
    float sa = 0.0f, sb = 0.0f, sd = 0.0f;
    for (int i = 0; i < k; ++i) {
        sa += a[i];
        sb += b[i];
        sd += b[i] - a[i];
    }
    const int dom = dominant(a, k);
    const float q = sd / sa;
    float others = 0.0f;
    for (int i = 0; i < k; ++i)
        if (i != dom)
            others += (b[i] - a[i]) - a[i] * q;

    float value = 0.0f, excesses = 0.0f;
    thread float* px = c.w0;
    thread float* pm = c.w1;
    thread float* pg = c.w2;
    thread float* ex = c.w3;
    thread float* ey = c.w4;
    thread float* ed = c.w5;
    for (int i = 0; i < k; ++i) {
        const float d = b[i] - a[i];
        const float gap = i == dom ? -others : d - a[i] * q;
        const D3 dev = bd0_gap(var<3>(b[i], 0), var<3>(sb * (a[i] / sa), 1), var<3>(gap, 2));
        const D3 e = excess(var<3>(a[i], 0), var<3>(b[i], 1), var<3>(d, 2));
        value += dev.v;
        excesses += e.v;
        {
            // jscpd:ignore-start
            px[i] = g * dev.d[0];
            pm[i] = g * dev.d[1];
            pg[i] = g * dev.d[2];
            ex[i] = g * e.d[0];
            ey[i] = g * e.d[1];
            ed[i] = g * e.d[2];
        }
    }
    const D3 total = excess(var<3>(sa, 0), var<3>(sb, 1), var<3>(sd, 2));
    // The plain form's order: the total's excess comes out last.
    value = value + excesses - total.v;
            // jscpd:ignore-end
    {
        const float at_dom = pg[dom];
        // The means' cotangents against the share each component has in s_a: the
        // dominant one's own is read as the share the others have.
        // jscpd:ignore-start
        float to_q = 0.0f, shared = 0.0f, others_share = 0.0f, to_sb = 0.0f, rest = 0.0f;
        for (int i = 0; i < k; ++i) {
            pg[i] = i == dom ? 0.0f : pg[i] - at_dom;
            to_q -= pg[i] * a[i];
            const float share = a[i] / sa;
            shared += pm[i] * (sb / sa) * share;
            to_sb += pm[i] * share;
            if (i != dom) {
                others_share += pm[i] * (sb / sa) * share;
                rest += share;
            }
        // jscpd:ignore-end
        }
        const float t0 = g * total.d[0], t1 = g * total.d[1], t2 = g * total.d[2];
        const float through_q = to_q / sa;
        // jscpd:ignore-start
        for (int i = 0; i < k; ++i) {
            const float means =
                i == dom ? pm[i] * (sb / sa) * rest - others_share : pm[i] * (sb / sa) - shared;
            const float difference = pg[i] + (ed[i] - t2) + through_q;
            c.ga[i] = -pg[i] * q - through_q * q + means + (ex[i] - t0) - difference;
            c.gb[i] = px[i] + (ey[i] - t1) + to_sb + difference;
        }
        // jscpd:ignore-end
    }
    return value;
}

// D(z), for a row of the distant form.
float distant_d(float z) {
    if (z >= kSeriesFrom)
        return d_series_f(z);
    // Below 1, psi(z) = psi(1 + z) - 1/z keeps the slope finite.
    if (z < 1.0f)
        return ln_(z) + 0.5f / z - digamma_f(z + 1.0f);
    return ln_(z) - 0.5f / z - digamma_f(z);
}

// ``c D'(z)`` of the same row, with c inside the divisions by z.
float distant_d_cotangent(float c, float z) {
    if (z >= kSeriesFrom)
        return c * d_series(var<1>(z, 0)).d[0];
    if (z < 1.0f)
        return c / z - c / z * 0.5f / z - c * trigamma_f(z + 1.0f);
    return c / z + c / z * 0.5f / z - digamma_cot(c, z);
}

// out[i] += times(cot_i, x_i) - times(sum cot, total) with cot = g (p - q): the dominant
// component's own part of the sum is paired with its own term, so the two cancel.
inline float cot_times(float cot, float z, bool closed) {
    return closed ? digamma_cot(cot, z) : distant_d_cotangent(cot, z);
}
inline void add_against_total(thread float* out,
                              const thread float* x,
                              const thread float* p,
                              const thread float* q,
                              float g,
                              int k,
                              int dom,
                              float total,
                              bool closed) {
    float others = 0.0f;
    for (int i = 0; i < k; ++i)
        if (i != dom)
            others += g * (p[i] - q[i]);
    float at_dom = g * (p[dom] - q[dom]);
    float all = others + at_dom;
    for (int i = 0; i < k; ++i)
        if (i != dom)
            out[i] += cot_times(g * (p[i] - q[i]), x[i], closed) - cot_times(all, total, closed);
    out[dom] += (cot_times(at_dom, x[dom], closed) - cot_times(at_dom, total, closed)) -
                cot_times(others, total, closed);
}

// The closed form ln B(b) - ln B(a) + sum (a_i - b_i)(psi(a_i) - psi(s_a)).
template <int KN>
float dirichlet_closed(thread Column<KN>& c, const thread Frame& fa, const thread Frame& fb, float g) {
    const int k = c.k;
    const thread float* a = c.a;
    const thread float* b = c.b;
    const float psi_a = digamma_f(fa.total);
    float value = 0.0f;
    for (int i = 0; i < k; ++i) {
        value += (a[i] - b[i]) * (digamma_f(a[i]) - psi_a);
    }
    // Two plain log-betas are paired term by term: equal components cancel exactly.
    if (!fa.big && !fb.big) {
        for (int i = 0; i < k; ++i)
            value += lgamma_f(b[i]) - lgamma_f(a[i]);
        value -= lgamma_f(fb.total) - lgamma_f(fa.total);
    } else {
        value += log_beta_value(fb, b, k, c.share_b) - log_beta_value(fa, a, k, c.share_a);
    }
    {
        // d/da_i = (a_i - b_i) psi'(a_i) - psi'(s_a) sum (a - b): the psi of ln B(a)
        // and of the sum cancel.
        for (int i = 0; i < k; ++i)
            c.ga[i] = 0.0f;
        add_against_total(c.ga, a, a, b, g, k, dominant(a, k), fa.total, true);
        // d/db_i = psi(b_i) - psi(s_b) - (psi(a_i) - psi(s_a)).
        if (fb.big) {
            for (int i = 0; i < k; ++i)
                c.gb[i] = -g * (digamma_f(a[i]) - psi_a);
            log_beta_backward(fb, b, k, c.share_b, c.drem_b, g, c.w0, c.gb);
        } else {
            const float psi_b = digamma_f(fb.total);
            for (int i = 0; i < k; ++i)
                c.gb[i] = g * ((digamma_f(b[i]) - psi_b) - (digamma_f(a[i]) - psi_a));
        }
    }
    return value;
}

// What the rows of the regrouped distant form share, and what they accumulate
// for the reverse pass.
struct Distant {
    Frame fa, fb;
    float sa = 0.0f, sb = 0.0f, rest_dom = 0.0f, mean_e = 0.0f, d_total = 0.0f;
    float lowest = INFINITY;
    float to_ebar = 0.0f, to_sb = 0.0f;
};

// The shares and the ratios against the dominant component's, into c.w0..w2.
template <int KN>
void distant_ratios(thread Column<KN>& c, thread Distant& s) {
    const int k = c.k;
    const int dom = s.fa.dom;
    const thread float* a = c.a;
    const thread float* b = c.b;
    thread float* rho = c.w0;
    thread float* r = c.w1;
    thread float* e = c.w2;
    for (int i = 0; i < k; ++i) {
        rho[i] = a[i] / s.sa;
        r[i] = b[i] / a[i];
        s.lowest = metal::min(s.lowest, float(r[i]));
        if (i != dom)
            s.rest_dom += rho[i];
    }
    for (int i = 0; i < k; ++i) {
        e[i] = r[i] - r[dom];
        s.mean_e += rho[i] * e[i];
    }
}

// bd0(b_i, mean) of one row and, with kGrad, its slopes.
struct Deviance {
    float value = 0.0f, by_b = 0.0f, by_mean = 0.0f, by_gap = 0.0f, by_share = 0.0f, by_sb = 0.0f;
};

Deviance distant_deviance(float b, float mean, float gap, float sb, float share) {
    Deviance out;
    if (mean < kTiny) {
        const float logs = ln_(b) - ln_(sb) - share;
        out.value = b * logs - gap;
        out.by_b = logs + 1.0f;
        out.by_sb = -b / sb;
        out.by_share = -b;
        out.by_gap = -1.0f;
    } else {
        const D3 dev = bd0_gap(var<3>(b, 0), var<3>(mean, 1), var<3>(gap, 2));
        out.value = dev.v;
        out.by_b = dev.d[0];
        out.by_mean = dev.d[1];
        out.by_gap = dev.d[2];
    }
    return out;
}

// The term of component i; with kGrad its slopes go to c.ga, c.gb and c.w3..w7.
template <int KN>
float distant_row(thread Column<KN>& c, thread Distant& s, int i, float g) {
    const thread float* a = c.a;
    const thread float* b = c.b;
    const thread float* rho = c.w0;
    const thread float* r = c.w1, *e = c.w2;
    const float exact = a[i] * (e[i] - s.mean_e);
    const float mean = s.sb * rho[i];
    const bool is_exact = metal::isfinite(exact) && s.lowest > kRatioFloor;
    const float gap = is_exact ? exact : b[i] - mean;
    const float rest = i == s.fa.dom ? s.rest_dom : 1.0f - rho[i];
    const float d_row = distant_d(a[i]);
    const Deviance dev = distant_deviance(b[i], mean, gap, s.sb, c.share_a[i]);
    {
        thread float* to_e = c.w3;
        thread float* to_rho = c.w4;
        thread float* to_r = c.w5;
        thread float* to_share = c.w6;
        thread float* to_rest = c.w7;
        const float slope = g * (d_row - s.d_total);
        c.gb[i] += slope + g * dev.by_b;
        c.ga[i] -= slope;
        to_rest[i] = g * 0.5f * r[i];
        to_r[i] = g * 0.5f * rest;
        to_share[i] = g * dev.by_share;
        s.to_sb += g * dev.by_sb;
        const float to_gap = g * dev.by_gap;
        const float q = s.sb / s.sa;
        float to_mean = g * dev.by_mean;
        if (is_exact) {
            c.ga[i] += to_gap * (e[i] - s.mean_e);
            to_e[i] = to_gap * a[i];
            s.to_ebar -= to_gap * rho[i];
        } else {
            c.gb[i] += to_gap;
            to_mean -= to_gap;
            to_e[i] = 0.0f;
        }
        s.to_sb += to_mean * rho[i];
        // to_mean sb / sa: to_mean sb alone leaves float32 where b_i s_a / a_i does.
        to_rho[i] = q < kTiny ? to_mean * s.sb / s.sa : to_mean * q;
    }
    return dev.value + 0.5f * r[i] * rest + (b[i] - a[i]) * (d_row - s.d_total);
}

// From the cotangents of the gaps, rests and means to those of r and rho.  Those of rho,
// and s.to_ebar, are held over s_a: whole they leave float32 where the slope does not.
template <int KN>
void distant_back_to_ratios(thread Column<KN>& c, const thread Distant& s) {
    const int k = c.k;
    const int dom = s.fa.dom;
    const thread float* rho = c.w0;
    const thread float* e = c.w2, *to_e = c.w3, *to_rest = c.w7;
    thread float* to_rho = c.w4;
    thread float* to_r = c.w5;
    float to_r_dom = 0.0f;
    // jscpd:ignore-start
    // The dominant component's ratio is the one the others are read against.
    for (int i = 0; i < k; ++i) {
        const float whole = to_e[i] + s.to_ebar * c.a[i];
        to_rho[i] += s.to_ebar * e[i];
        if (i != dom) {
            to_r[i] += whole;
            to_r_dom -= whole;
        }
    }
    to_r[dom] += to_r_dom;
    // jscpd:ignore-end
    for (int i = 0; i < k; ++i) {
        if (i != dom) {
            to_rho[i] -= to_rest[i] / s.sa;
            continue;
        }
        for (int j = 0; j < k; ++j)
            if (j != dom)
                to_rho[j] += to_rest[dom] / s.sa;
    }
}

// The reverse pass past the rows: ratios, shares, D(s_a) and the two tails.
template <int KN>
void distant_backward(thread Column<KN>& c, const thread Distant& s, float g) {
    const int k = c.k;
    const thread float* a = c.a;
    const thread float* b = c.b;
    const thread float* rho = c.w0;
    const thread float* r = c.w1, *to_rho = c.w4, *to_r = c.w5;
    distant_back_to_ratios(c, s);
    const int dom = s.fa.dom;
    float shared = 0.0f, others_share = 0.0f;
    for (int i = 0; i < k; ++i) {
        shared += to_rho[i] * rho[i];
        if (i != dom)
            others_share += to_rho[i] * rho[i];
    }
    for (int i = 0; i < k; ++i) {
        c.gb[i] += to_r[i] / a[i] + s.to_sb;
        c.ga[i] -= a[i] > 1.0f ? to_r[i] / a[i] * r[i] : to_r[i] * r[i] / a[i];
        const float through_s =
            i == dom ? to_rho[i] * s.rest_dom - others_share : to_rho[i] - shared;
        c.ga[i] += through_s;
    }
    add_against_total(c.ga, a, b, a, g, k, dom, s.sa, false);
    frame_backward(s.fa, a, k, c.drem_a, -g, c.w6, c.ga);
    if (s.fb.big) {
        frame_backward(s.fb, b, k, c.drem_b, g, nullptr, c.gb);
        return;
    }
    log_beta_backward(s.fb, b, k, c.share_b, c.drem_b, g, c.w0, c.gb);
    for (int i = 0; i < k; ++i)
        c.gb[i] -= g * ln_(b[i] / s.sb);
}

// Laws that are not close: the closed form, or from s_a = 10 its regrouping.
template <int KN>
float dirichlet_distant(thread Column<KN>& c, float g) {
    const int k = c.k;
    const thread float* a = c.a;
    const thread float* b = c.b;
    Distant s;
    s.fa = frame(a, k, c.share_a, c.drem_a);
    s.fb = frame(b, k, c.share_b, c.drem_b);
    bool lanes = s.fa.big && metal::isfinite(s.fb.total);
    for (int i = 0; lanes && i < k; ++i)
        lanes = metal::isfinite(float(b[i]) / float(a[i]));
    {
        for (int i = 0; i < k; ++i)
            c.ga[i] = 0.0f;
        for (int i = 0; i < k; ++i)
            c.gb[i] = 0.0f;
    }

    if (!lanes)
        return dirichlet_closed(c, s.fa, s.fb, g);

    s.sa = s.fa.total;
    s.sb = s.fb.total;
    distant_ratios(c, s);
    s.d_total = distant_d(s.sa);
    float value = 0.0f;
    for (int i = 0; i < k; ++i)
        value += distant_row(c, s, i, g);

    const float half_km = 0.5f * float(k - 1);
    float tail_b = s.fb.tail;
    if (!s.fb.big) {
        tail_b = log_beta_value(s.fb, b, k, c.share_b);
        for (int i = 0; i < k; ++i)
            tail_b -= b[i] * ln_(b[i] / s.sb);
    }
    value = value + tail_b - s.fa.tail - half_km;
    distant_backward(c, s, g);
    return value;
}

// The share form covers laws that are close in every component.
template <int KN>
bool share_lanes(const thread Column<KN>& c) {
    float sa = 0.0f, sb = 0.0f;
    bool lanes = true;
    for (int i = 0; i < c.k; ++i) {
        sa += c.a[i];
        sb += c.b[i];
        const float x = c.a[i], y = c.b[i];
        const float window = x >= 6.0f && y >= 6.0f ? kNearV : kShareVClimb;
        lanes = lanes && x > 0.0f && y > 0.0f && metal::fabs(y - x) < window * (x + y);
    }
    return lanes && metal::isfinite(sa) && metal::isfinite(sb);
}


template <int KN>
float dirichlet_form(thread Column<KN>& c, float g) {
    return share_lanes(c) ? dirichlet_shares(c, g) : dirichlet_distant(c, g);
}

// A slope is a sum of terms of either sign, so a partial sum can leave float32 where the slope
// does not.  The reverse pass is linear in g: the slopes that came out non-finite are read
// again from a smaller g and scaled back.
template <int KN>
void dirichlet_rescaled(thread Column<KN>& c, float g) {
    bool left = false;
    for (int i = 0; i < c.k; ++i)
        left = left || !metal::isfinite(c.ga[i]) || !metal::isfinite(c.gb[i]);
    if (!left)
        return;
    for (int i = 0; i < c.k; ++i) {
        c.kept_a[i] = c.ga[i];
        c.kept_b[i] = c.gb[i];
    }
    dirichlet_form(c, g * kRescale);
    for (int i = 0; i < c.k; ++i) {
        c.ga[i] = metal::isfinite(c.kept_a[i]) ? c.kept_a[i] : c.ga[i] / kRescale;
        c.gb[i] = metal::isfinite(c.kept_b[i]) ? c.kept_b[i] : c.gb[i] / kRescale;
    }
}

// One batch element of _dirichlet_kl_plain: c.a and c.b hold the operands; c.ga
// and c.gb receive g times the slopes.
template <int KN>
float dirichlet_element(thread Column<KN>& c, float g) {
    const int k = c.k;
    bool finite = true;
    for (int i = 0; i < k; ++i)
        finite = finite && c.a[i] >= 0.0f && c.b[i] >= 0.0f && metal::isfinite(c.a[i]) &&
                 metal::isfinite(c.b[i]);
    bool blown = false, paired = false;
    float grows = 0.0f;
    for (int i = 0; i < k; ++i) {
        float a = c.a[i], b = c.b[i];
        c.ga[i] = 0.0f;
        c.gb[i] = 0.0f;
        if (a == 0.0f && b == 0.0f) {
            // One tiny number in both laws: the component drops out, no slope.
            paired = true;
            c.a[i] = c.b[i] = kStandIn;
            continue;
        }
        if (!finite)
            continue;
        if (over_reciprocal(a) && metal::isinf(b / a)) {
            blown = true;
            grows += b / a;
            c.gb[i] = g / a;
            c.ga[i] = -g * (b / a) / a;
        } else if (b == 0.0f && a > 0.0f) {
            blown = true;
            grows += a / b;
            c.ga[i] = g / b;
            c.gb[i] = -g * (a / b) / b;
        }
    }
    if (blown)
        return grows;
    float value = dirichlet_form(c, g);
    if (finite)
        dirichlet_rescaled(c, g);
    // The NaN positions of the reverse pass for parameters outside [0, inf).
    if (!finite) {
        bool infinite = false, zero = false;
        for (int i = 0; i < k; ++i) {
            infinite = infinite || metal::isinf(c.a[i]);
            zero = zero || c.a[i] == 0.0f;
        }
        for (int i = 0; i < k; ++i) {
            if ((infinite && zero) || c.a[i] < 0.0f)
                c.ga[i] = NAN;
            if (infinite && zero)
                c.gb[i] = NAN;
        }
    }
    if (paired)
        for (int i = 0; i < k; ++i)
            if (c.a[i] == kStandIn && c.b[i] == kStandIn)
                c.ga[i] = c.gb[i] = 0.0f;
    return value;
}
)MSL";

// The Gamma element: _gamma_kl_limits and _gamma_kl_plain, one branch.
inline constexpr const char* kGammaSrc = R"MSL(
#pragma clang fp contract(off)

// c n / d with c inside every quotient by d.
inline D4 times_ratio(D4 c, D4 n, D4 d) {
    float q = n.v / d.v;
    float by_n = c.v / d.v;
    D4 o;
    o.v = c.v * q;
    // c n / d^2 as (c n / d) / d where c / d leaves float32 and the product does not.
    float by_d = metal::isinf(by_n) || metal::fabs(by_n) < kTiny ? o.v / d.v : by_n * q;
    for (int i = 0; i < 4; ++i)
        o.d[i] = times_slope(c.d[i], q) + times_slope(n.d[i], by_n) - times_slope(d.d[i], by_d);
    return o;
}

// c psi(z) with c inside the slope in z.
inline D4 times_digamma(D4 c, D4 z) {
    float psi = digamma_f(z.v);
    float by_z = digamma_cot(c.v, z.v);
    D4 o;
    o.v = c.v * psi;
    for (int i = 0; i < 4; ++i)
        o.d[i] = times_slope(c.d[i], psi) + times_slope(z.d[i], by_z);
    return o;
}

inline D4 digamma_remainder(D4 z) {
    if (!(z.v >= 1.0f)) {
        D4 psi = chain(z, digamma_f(z.v), trigamma_f(z.v));
        return log_(z) - 0.5f / z - psi;
    }
    float up = metal::ceil(6.0f - z.v);
    int k = up > 0.0f ? (up < 5.0f ? int(up) : 5) : 0;
    D4 b = z + float(k);
    D4 gap = cst<4>(0.0f);
    for (int j = 0; j < k; ++j) {
        D4 u = 1.0f / (z + float(j));
        gap = gap + (u - log1p_(u));
    }
    return d_series(b) - cst<4>(0.5f * float(k)) / (b * z) + gap;
}

inline D4 stirling_remainder(D4 z) {
    if (z.v >= kSeriesFrom)
        return s_series(z);
    float value = lgamma_f(z.v) - ((z.v - 0.5f) * ln_(z.v) - z.v + kHalfLog2Pi);
    // The same D a caller subtracts, so the two slopes cancel exactly.
    return chain(z, value, -digamma_remainder(z).v);
}

inline D4 times_digamma_remainder(D4 c, D4 z) {
    if (z.v >= 1.0f)
        return c * digamma_remainder(z);
    float d = digamma_remainder(z).v;
    // Quotient first: half of a tiny c is a subnormal.
    float by_z = c.v / z.v + c.v / z.v * 0.5f / z.v - digamma_cot(c.v, z.v);
    D4 o;
    o.v = c.v * d;
    for (int i = 0; i < 4; ++i)
        o.d[i] = times_slope(c.d[i], d) + times_slope(z.d[i], by_z);
    return o;
}

// bd0 with its exact slopes log(x/m) and 1 - x/m, read from t = (x - m)/m.
inline D4 bd0(D4 x, D4 m) {
    float gap = x.v - m.v;
    bool near = metal::fabs(gap / (x.v + m.v)) < 0.3f;
    float value = near ? bd0_gap(cst<3>(x.v), cst<3>(m.v), cst<3>(gap)).v
                       : x.v * ln_(x.v / m.v) + m.v - x.v;
    float t = gap / m.v;
    float dx = near ? log1p_f(t) : log_quotient(x.v, m.v);
    D4 o;
    o.v = value;
    for (int i = 0; i < 4; ++i)
        o.d[i] = times_slope(x.d[i], dx) + times_slope(m.d[i], -t);
    return o;
}

inline D4 gamma_share(D4 ap, D4 bp, D4 aq, D4 bq) {
    D4 da = aq - ap;
    D4 mean = times_ratio(ap, bq, bp);
    float m = mean.v, shifted = ap.v * ((bq.v - bp.v) / bp.v);
    float gap = aq.v - m;
    if (metal::fabs(aq.v - ap.v) + metal::fabs(shifted) < aq.v + m)
        gap = ((aq.v - ap.v) * bp.v - ap.v * (bq.v - bp.v)) / bp.v;
    D3 dev = bd0_gap(var<3>(aq.v, 0), var<3>(m, 1), var<3>(gap, 2));
    // gap = aq - mean in every slope.
    float dx = dev.d[0] + dev.d[2], dm = dev.d[1] - dev.d[2];
    D4 o = cst<4>(dev.v);
    // The mean's cotangent goes into its quotient before the division: the slope of ap bq / bp
    // in bp is a subnormal (flushed) where its product with dm is not.
    o.d[0] = times_slope(dm, bq.v / bp.v);
    o.d[1] = -times_slope(dm, m) / bp.v;
    o.d[2] = dx;
    o.d[3] = times_slope(dm, ap.v) / bp.v;
    return o + excess(ap, aq, da);
}

// o += n / d, the slopes in the variables ``at_n`` and ``at_d`` alone.
inline void add_ratio(thread D4& o, float n, float d, int at_n, int at_d) {
    float q = n / d;
    o.v += q;
    o.d[at_n] += 1.0f / d;
    o.d[at_d] += -q / d;
}

inline D4 gamma_lane(float a1, float b1, float a2, float b2) {
    D4 ap = var<4>(a1, 0), bp = var<4>(b1, 1), aq = var<4>(a2, 2), bq = var<4>(b2, 3);
    bool finite = a1 >= 0.0f && a2 >= 0.0f && b1 >= 0.0f && b2 >= 0.0f && metal::isfinite(a1) &&
                  metal::isfinite(a2) && metal::isfinite(b1) && metal::isfinite(b2);
    if (finite) {
        bool up = metal::isinf(a2 / a1);
        bool wide = (b1 == 0.0f && b2 > 0.0f) ||
                    (a1 >= 1.0f && over_reciprocal(b1) && metal::isinf(b2 / b1));
        bool no_q = a2 == 0.0f && a1 > 0.0f;
        bool no_rate_q = b2 == 0.0f && b1 > 0.0f;
        if (up || wide || no_q || no_rate_q) {
            D4 grows = cst<4>(0.0f);
            if (up)
                add_ratio(grows, a2, a1, 2, 0);
            if (wide)
                add_ratio(grows, b2, b1, 3, 1);
            if (no_q)
                add_ratio(grows, a1, a2, 0, 2);
            if (no_rate_q)
                add_ratio(grows, b1, b2, 1, 3);
            return grows;
        }
    }
    bool valid = finite && a1 > 0.0f && a2 > 0.0f && b1 > 0.0f && b2 > 0.0f;
    float ratio = a2 / (a1 * (b2 / b1));
    bool close = (a1 >= 6.0f && a2 >= 6.0f) || metal::fabs(a2 - a1) < 0.2f * (a1 + a2);
    if (valid && metal::isfinite(ratio) && ratio > 0.0f && (a1 >= 1.0f || a2 >= 1.0f) && close)
        return gamma_share(ap, bp, aq, bq);
    if (!valid || (a1 < kSeriesFrom && metal::isinf(a1 / a2))) {
        // The rate slopes are those of the reverse pass, NaN positions included.
        D4 o = aq * cst<4>(ln_(b1) - ln_(b2)) + lgamma_v(aq) - lgamma_v(ap) +
               times_digamma(ap - aq, ap) + cst<4>(a1 * ((b2 - b1) / b1));
        o.d[0] += (b2 - b1) / b1;
        o.d[1] = a2 / b1 + (-(a1 * (b2 - b1)) / b1 / b1 - a1 / b1);
        o.d[2] += ln_(b1) - ln_(b2);
        o.d[3] = -a2 / b2 + a1 / b1;
        return o;
    }
    if (a1 >= kSeriesFrom && a2 < kSeriesFrom) {
        D4 log_mean_rate = log_(ap) + log_(bq) - log_(bp);
        return times_ratio(ap, bq, bp) + lgamma_v(aq) - aq * log_mean_rate +
               0.5f * (log_(ap) - (kLog2Pi + 1.0f)) + aq / (2.0f * ap) - (ap - aq) * d_series(ap) -
               s_series(ap);
    }
    // The rate terms with their slopes in the rates divided last: 1 / bp alone is
    // flushed for a huge rate where its product with the cotangent is not.
    float rr = b2 / b1;
    D4 rates;
    if (metal::fabs(rr - 1.0f) < 0.5f) {
        D4 near = bd0(cst<4>(1.0f), var<4>(rr, 1));
        float by_rr = a2 * near.d[1] + (a1 - a2);
        rates = cst<4>(a2 * near.v + (a1 - a2) * (rr - 1.0f));
        rates.d[0] = rr - 1.0f;
        rates.d[2] = near.v - (rr - 1.0f);
        rates.d[1] = -(by_rr * rr) / b1;
        rates.d[3] = by_rr / b1;
    } else {
        float log = ln_(b2) - ln_(b1);
        rates = cst<4>(a1 * (rr - 1.0f) - a2 * log);
        rates.d[0] = rr - 1.0f;
        rates.d[2] = -log;
        rates.d[1] = -(a1 * rr) / b1 + a2 / b1;
        rates.d[3] = a1 / b1 - a2 / b2;
    }
    // One group, in this order: the two D cancel before the rate terms.
    D4 remainders = stirling_remainder(aq) - times_digamma_remainder(ap - aq, ap) -
                    stirling_remainder(ap);
    return rates + bd0(aq, ap) + bd0(ap, aq) / (2.0f * ap) + remainders;
}

inline D4 gamma_element(float a1, float b1, float a2, float b2) {
    // A shape, or a rate, that is 0 in both laws drops out: one shared value, no slope.
    bool shapes = a1 == 0.0f && a2 == 0.0f, rate_pair = b1 == 0.0f && b2 == 0.0f;
    D4 o = gamma_lane(shapes ? kStandIn : a1, rate_pair ? 1.0f : b1, shapes ? kStandIn : a2,
                      rate_pair ? 1.0f : b2);
    if (shapes)
        o.d[0] = o.d[2] = 0.0f;
    if (rate_pair)
        o.d[1] = o.d[3] = 0.0f;
    return o;
}
)MSL";

inline const std::string& gamma_header() {
    static const std::string src = lanczos_src() + kCommonSrc + kGammaSrc;
    return src;
}

inline const std::string& dirichlet_header() {
    static const std::string src = lanczos_src() + kCommonSrc + kDirichletSrc;
    return src;
}

inline mx::fast::CustomKernelFunction make(const char* name,
                                           const std::vector<std::string>& inputs,
                                           const std::vector<std::string>& outputs,
                                           const std::string& body,
                                           const std::string& header) {
    return mx::fast::metal_kernel(
        name, inputs, outputs, std::string(backend::unary_elem_index_src()) + body, header,
        /*ensure_row_contiguous=*/true, /*atomic_outputs=*/false, mx::CompileOptions{});
}

}  // namespace gamma_kl_detail

namespace gamma_kl_detail {

// ``a_`` / ``b_`` are (K, n); the column of element ``elem`` in thread memory.
inline constexpr const char* kColumnSrc = R"MSL(
    uint n = a_shape[1];
    Column<KN> c;
    c.k = KN;
    for (int i = 0; i < KN; ++i) {
        c.a[i] = a[i * n + elem];
        c.b[i] = b[i * n + elem];
    }
)MSL";

// The element index over the batch (the second axis of ``a``).
inline constexpr const char* kBatchElemSrc = R"MSL(
    uint elem = thread_position_in_grid.x + thread_position_in_grid.y * threads_per_grid.x;
    if (elem >= uint(a_shape[1]))
        return;
)MSL";

}  // namespace gamma_kl_detail

// ``KL(Dir(a) || Dir(b))`` of float32 (K, n) arrays, and with ``grad`` (n) the cotangents.
inline std::vector<::mlx::core::array> dirichlet_kl_kernel_call(const ::mlx::core::array& a,
                                                                const ::mlx::core::array& b,
                                                                const ::mlx::core::array* grad) {
    namespace mx = ::mlx::core;
    const int components = a.shape(0);
    const std::size_t n = a.size() / static_cast<std::size_t>(components);
    static const auto value = mx::fast::metal_kernel(
        "lucid_dirichlet_kl", {"a", "b"}, {"out"},
        std::string(gamma_kl_detail::kBatchElemSrc) + gamma_kl_detail::kColumnSrc +
            "    out[elem] = dirichlet_element(c, 0.0f);\n",
        gamma_kl_detail::dirichlet_header(), true, false, mx::CompileOptions{});
    static const auto slopes = mx::fast::metal_kernel(
        "lucid_dirichlet_kl_grad", {"a", "b", "g"}, {"ga", "gb"},
        std::string(gamma_kl_detail::kBatchElemSrc) + gamma_kl_detail::kColumnSrc + R"(
    dirichlet_element(c, g[elem]);
    for (int i = 0; i < KN; ++i) {
        ga[i * n + elem] = c.ga[i];
        gb[i * n + elem] = c.gb[i];
    }
)",
        gamma_kl_detail::dirichlet_header(), true, false, mx::CompileOptions{});
    const mx::Shape two{components, static_cast<mx::ShapeElem>(n)};
    const auto launch = backend::metal_launch_1d(n);
    std::vector<mx::array> ins{mx::reshape(a, two), mx::reshape(b, two)};
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> args{{"KN", components}};
    if (grad == nullptr)
        return value(ins, {mx::Shape{static_cast<mx::ShapeElem>(n)}}, {mx::float32}, launch.grid,
                     launch.threadgroup, args, std::nullopt, false, {});
    ins.push_back(mx::flatten(*grad));
    return slopes(ins, {two, two}, {mx::float32, mx::float32}, launch.grid, launch.threadgroup,
                  args, std::nullopt, false, {});
}

// ``KL(Gamma || Gamma)`` of float32 arrays of one shape; {ap, bp, aq, bq}.
inline ::mlx::core::array gamma_kl_kernel(const std::vector<::mlx::core::array>& params) {
    namespace mx = ::mlx::core;
    const mx::Shape shape = params[0].shape();
    const std::size_t n = params[0].size();
    if (n == 0)
        return mx::zeros(shape, mx::float32);
    static const auto k =
        gamma_kl_detail::make("lucid_gamma_kl", {"a", "bp", "aq", "bq"}, {"out"}, R"(
        out[elem] = gamma_element(a[elem], bp[elem], aq[elem], bq[elem]).v;
    )",
                              gamma_kl_detail::gamma_header());
    std::vector<mx::array> ins;
    for (const auto& p : params)
        ins.push_back(mx::flatten(p));
    const auto launch = backend::metal_launch_1d(n);
    mx::array out = k(ins, {ins[0].shape()}, {mx::float32}, launch.grid, launch.threadgroup, {},
                      std::nullopt, false, {})[0];
    return mx::reshape(out, shape);
}

// The cotangents of {ap, bp, aq, bq}.
inline std::vector<::mlx::core::array>
gamma_kl_grad_kernel(const std::vector<::mlx::core::array>& params,
                     const ::mlx::core::array& grad) {
    namespace mx = ::mlx::core;
    const mx::Shape shape = params[0].shape();
    const std::size_t n = params[0].size();
    if (n == 0)
        return std::vector<mx::array>(4, mx::zeros(shape, mx::float32));
    static const auto k = gamma_kl_detail::make("lucid_gamma_kl_grad", {"a", "bp", "aq", "bq", "g"},
                                                {"d0", "d1", "d2", "d3"}, R"(
        D4 v = gamma_element(a[elem], bp[elem], aq[elem], bq[elem]);
        float cot = g[elem];
        d0[elem] = cot * v.d[0];
        d1[elem] = cot * v.d[1];
        d2[elem] = cot * v.d[2];
        d3[elem] = cot * v.d[3];
    )",
                                                gamma_kl_detail::gamma_header());
    const mx::Shape flat = mx::flatten(params[0]).shape();
    std::vector<mx::array> ins;
    for (const auto& p : params)
        ins.push_back(mx::reshape(p, flat));
    ins.push_back(mx::reshape(grad, flat));
    const auto launch = backend::metal_launch_1d(n);
    auto outs = k(ins, std::vector<mx::Shape>(4, flat), std::vector<mx::Dtype>(4, mx::float32),
                  launch.grid, launch.threadgroup, {}, std::nullopt, false, {});
    for (auto& o : outs)
        o = mx::reshape(o, shape);
    return outs;
}

}  // namespace gpu
}  // namespace lucid
