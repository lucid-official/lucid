// lucid/_C/backend/cpu/GammaKl.h
//
// KL(Dirichlet(a) || Dirichlet(b)) and KL(Gamma(ap, bp) || Gamma(aq, bq)) with
// their backwards, one batch element at a time (LCD-1050).
//
// The parameters are positive and finite: the caller keeps zero, infinite, NaN
// and negative ones on the plain-op form, whose NaN positions are those of its
// graph.  (Here they give unspecified numbers, never a fault.)
//
// The plain-op statement of both is lucid/distributions/_stirling_kl.py, which
// carries the derivations.  It evaluates every form on every element; here each
// element takes the one form that is its own.  The branch conditions are read in
// the operands' dtype T and the numbers are formed in double.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <variant>
#include <vector>

#include "../../core/Allocator.h"
#include "../../core/Dtype.h"
#include "../../core/ErrorBuilder.h"
#include "../../core/Storage.h"
#include "GammaScalar.h"
#include "Parallel.h"

namespace lucid::backend::cpu::gamma {

// No fused multiply-add: the plain form rounds every op on its own, and laws whose parameters
// are exactly proportional give slopes of exactly the plain form only if this does too.
#pragma clang fp contract(off)

inline constexpr double kCentredFrom = 10.0;
inline constexpr double kNearV = 0.5;
inline constexpr double kShareVClimb = 0.3;
inline constexpr double kGammaNearVClimb = 0.2;
inline constexpr double kGammaFrom = 1.0;

// ── Dirichlet ──────────────────────────────────────────────────────────

// The work arrays of one column of K components; one per thread chunk.
class Column {
public:
    explicit Column(std::size_t k) : k(k), store_(16 * k) {
        double* p = store_.data();
        for (double** slot : {&a, &b, &ga, &gb, &share_a, &drem_a, &share_b, &drem_b, &w0, &w1, &w2,
                              &w3, &w4, &w5, &w6, &w7}) {
            *slot = p;
            p += k;
        }
    }

    std::size_t k;
    double *a, *b;    // the operands
    double *ga, *gb;  // their cotangents
    double *share_a, *drem_a, *share_b, *drem_b;
    double *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7;

private:
    std::vector<double> store_;
};

// The index of the largest of x, the first of equals.
inline std::size_t dominant(const double* x, std::size_t k) noexcept {
    std::size_t at = 0;
    for (std::size_t i = 1; i < k; ++i)
        if (x[i] > x[at])
            at = i;
    return at;
}

// The Stirling frame of one concentration vector: its totals, and on a centred
// vector (positive, a finite total from 10) the log shares and R = log B - sum
// x log(x/s) with the slopes a backward needs.
template <class T>
struct Frame {
    double total = 0.0;
    bool big = false;
    std::size_t dom = 0;
    double rest = 0.0;  // the sum of all but the largest
    double tail = 0.0;
    double tail_ds = 0.0;
};

template <class T>
Frame<T> frame(const double* x, std::size_t k, double* share, double* drem) noexcept {
    Frame<T> f;
    for (std::size_t i = 0; i < k; ++i)
        f.total += x[i];
    f.big = is_finite_as<T>(f.total) && static_cast<T>(f.total) >= static_cast<T>(kCentredFrom);
    if (!f.big)
        return f;

    const double s = f.total;
    f.dom = dominant(x, k);
    for (std::size_t i = 0; i < k; ++i)
        if (i != f.dom)
            f.rest += x[i];
    double shares = 0.0, remainders = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const double z = x[i];
        share[i] = i == f.dom ? std::log1p(-f.rest / s) : log_quotient<T>(z, s);
        shares += share[i];
        const bool sub = z < kSeriesFrom && overflowing_reciprocal<T>(z);
        double rem;
        if (z >= kSeriesFrom)
            rem = s_series_value<T>(z);
        else if (sub)
            rem = -0.5 * ln(z) - kHalfLog2Pi;
        else
            rem = lgamma_positive(z) - ((z - 0.5) * ln(z) - z + kHalfLog2Pi);
        remainders += rem;
        if (z >= kShiftFrom)
            drem[i] = -d_from_one<T>(z);
        else if (sub)
            drem[i] = -0.5 / z;
        else
            drem[i] = digamma_positive(z) - ln(z) + 0.5 / z;
    }
    const double half_k = 0.5 * static_cast<double>(k - 1);
    f.tail = -0.5 * shares + half_k * (kLog2Pi - ln(s)) + remainders - s_series_value<T>(s);
    f.tail_ds = -half_k / s + d_from_one<T>(s);
    return f;
}

// Send the cotangent ``w`` of a centred frame's tail, and ``extra`` of its
// shares (nullptr for none), to the components ``gx``.
template <class T>
void frame_backward(const Frame<T>& f,
                    const double* x,
                    std::size_t k,
                    const double* drem,
                    double w,
                    const double* extra,
                    double* gx) noexcept {
    const double s = f.total;
    const double u = -f.rest / s;
    double to_s = w * f.tail_ds, to_rest = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        gx[i] += w * drem[i];
        const double c = (extra ? extra[i] : 0.0) - 0.5 * w;
        if (i == f.dom) {
            const double through = c / (1.0 + u);
            to_rest += through * (-1.0 / s);
            to_s += through * (f.rest / (s * s));
        } else {
            gx[i] += c / x[i];
            to_s -= c / s;
        }
    }
    for (std::size_t i = 0; i < k; ++i)
        gx[i] += i == f.dom ? to_s : to_s + to_rest;
}

// ``g`` times the slopes of log B(x), centred or plain, added to ``gx``.
// ``share`` and ``drem`` are the frame's; ``work`` is k doubles.
template <class T>
void log_beta_backward(const Frame<T>& f,
                       const double* x,
                       std::size_t k,
                       const double* share,
                       const double* drem,
                       double g,
                       double* work,
                       double* gx) noexcept {
    if (f.big) {
        for (std::size_t i = 0; i < k; ++i) {
            gx[i] += g * share[i];
            work[i] = g * x[i];
        }
        frame_backward<T>(f, x, k, drem, g, work, gx);
        return;
    }
    const double total = g * digamma_positive(f.total);
    for (std::size_t i = 0; i < k; ++i)
        gx[i] += g * digamma_positive(x[i]) - total;
}

template <class T>
double
log_beta_value(const Frame<T>& f, const double* x, std::size_t k, const double* share) noexcept {
    double out = 0.0;
    if (f.big) {
        for (std::size_t i = 0; i < k; ++i)
            out += x[i] * share[i];
        return out + f.tail;
    }
    for (std::size_t i = 0; i < k; ++i)
        out += lgamma_positive(x[i]);
    return out - lgamma_positive(f.total);
}

// The share form: sum bd0(b_i, s_b a_i / s_a) + sum E(b_i, a_i) - E(s_b, s_a).
template <class T, bool kGrad>
double dirichlet_shares(Column& c, double g) noexcept {
    using V = std::conditional_t<kGrad, Dual<3>, double>;
    const std::size_t k = c.k;
    const double *a = c.a, *b = c.b;
    double sa = 0.0, sb = 0.0, sd = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        sa += a[i];
        sb += b[i];
        sd += b[i] - a[i];
    }
    const std::size_t dom = dominant(a, k);
    const double q = sd / sa;
    double others = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        if (i != dom)
            others += (b[i] - a[i]) - a[i] * q;

    double value = 0.0, excesses = 0.0;
    double *px = c.w0, *pm = c.w1, *pg = c.w2, *ex = c.w3, *ey = c.w4, *ed = c.w5;
    for (std::size_t i = 0; i < k; ++i) {
        const double d = b[i] - a[i];
        const double gap = i == dom ? -others : d - a[i] * q;
        const V dev =
            bd0_gap<T>(variable<V>(b[i], 0), variable<V>(sb * (a[i] / sa), 1), variable<V>(gap, 2));
        const V e = excess<T>(variable<V>(a[i], 0), variable<V>(b[i], 1), variable<V>(d, 2));
        value += val(dev);
        excesses += val(e);
        if constexpr (kGrad) {
            px[i] = g * dev.d[0];
            pm[i] = g * dev.d[1];
            pg[i] = g * dev.d[2];
            ex[i] = g * e.d[0];
            ey[i] = g * e.d[1];
            ed[i] = g * e.d[2];
        }
    }
    const V total = excess<T>(variable<V>(sa, 0), variable<V>(sb, 1), variable<V>(sd, 2));
    // The plain form's order: the total's excess comes out last.
    value = value + excesses - val(total);
    if constexpr (kGrad) {
        const double at_dom = pg[dom];
        // The means' cotangents against the share each component has in s_a: the
        // dominant one's own is read as the share the others have.
        double to_q = 0.0, shared = 0.0, others_share = 0.0, to_sb = 0.0, rest = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            pg[i] = i == dom ? 0.0 : pg[i] - at_dom;
            to_q -= pg[i] * a[i];
            const double share = a[i] / sa;
            shared += pm[i] * (sb / sa) * share;
            to_sb += pm[i] * share;
            if (i != dom) {
                others_share += pm[i] * (sb / sa) * share;
                rest += share;
            }
        }
        const double t0 = g * total.d[0], t1 = g * total.d[1], t2 = g * total.d[2];
        const double through_q = to_q / sa;
        for (std::size_t i = 0; i < k; ++i) {
            const double means =
                i == dom ? pm[i] * (sb / sa) * rest - others_share : pm[i] * (sb / sa) - shared;
            const double difference = pg[i] + (ed[i] - t2) + through_q;
            c.ga[i] = -pg[i] * q - through_q * q + means + (ex[i] - t0) - difference;
            c.gb[i] = px[i] + (ey[i] - t1) + to_sb + difference;
        }
    }
    return value;
}

// ``out[i] += cot(i) f(x_i) - (sum cot) f(s)``, where ``times(c, z)`` is ``c f(z)``.
// The dominant component's own part of the sum is paired with its own term, so
// the two cancel where ``x`` is all of ``s``.
template <class Cot, class Times>
void add_against_total(double* out,
                       const double* x,
                       std::size_t k,
                       std::size_t dom,
                       double total,
                       Cot cot,
                       Times times) noexcept {
    double others = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        if (i != dom)
            others += cot(i);
    const double all = others + cot(dom);
    for (std::size_t i = 0; i < k; ++i) {
        if (i != dom)
            out[i] += times(cot(i), x[i]) - times(all, total);
    }
    out[dom] += (times(cot(dom), x[dom]) - times(cot(dom), total)) - times(others, total);
}

// D(z), for a row of the distant form.
template <class T>
double distant_d(double z) noexcept {
    if (z >= kSeriesFrom)
        return d_series<T>(z);
    // Below 1, psi(z) = psi(1 + z) - 1/z keeps the slope finite.
    if (z < 1.0)
        return ln(z) + 0.5 / z - digamma_positive(z + 1.0);
    return ln(z) - 0.5 / z - digamma_positive(z);
}

// ``c D'(z)`` of the same row, with c inside the divisions by z.
template <class T>
double distant_d_cotangent(double c, double z) noexcept {
    if (z >= kSeriesFrom)
        return c * d_series<T>(variable<Dual<1>>(z, 0)).d[0];
    if (z < 1.0)
        return c / z - 0.5 * c / z / z - c * trigamma_positive(z + 1.0);
    return c / z + 0.5 * c / z / z - digamma_cotangent(c, z);
}

// The closed form ln B(b) - ln B(a) + sum (a_i - b_i)(psi(a_i) - psi(s_a)).
template <class T, bool kGrad>
double dirichlet_closed(Column& c, const Frame<T>& fa, const Frame<T>& fb, double g) noexcept {
    const std::size_t k = c.k;
    const double *a = c.a, *b = c.b;
    const double psi_a = digamma_positive(fa.total);
    double value = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        value += (a[i] - b[i]) * (digamma_positive(a[i]) - psi_a);
    }
    // Two plain log-betas are paired term by term: equal components cancel exactly.
    if (!fa.big && !fb.big) {
        for (std::size_t i = 0; i < k; ++i)
            value += lgamma_positive(b[i]) - lgamma_positive(a[i]);
        value -= lgamma_positive(fb.total) - lgamma_positive(fa.total);
    } else {
        value += log_beta_value<T>(fb, b, k, c.share_b) - log_beta_value<T>(fa, a, k, c.share_a);
    }
    if constexpr (kGrad) {
        // d/da_i = (a_i - b_i) psi'(a_i) - psi'(s_a) sum (a - b): the psi of ln B(a)
        // and of the sum cancel.
        std::fill_n(c.ga, k, 0.0);
        add_against_total(
            c.ga, a, k, dominant(a, k), fa.total, [&](std::size_t i) { return g * (a[i] - b[i]); },
            [](double cot, double z) { return digamma_cotangent(cot, z); });
        // d/db_i = psi(b_i) - psi(s_b) - (psi(a_i) - psi(s_a)).
        if (fb.big) {
            for (std::size_t i = 0; i < k; ++i)
                c.gb[i] = -g * (digamma_positive(a[i]) - psi_a);
            log_beta_backward<T>(fb, b, k, c.share_b, c.drem_b, g, c.w0, c.gb);
        } else {
            const double psi_b = digamma_positive(fb.total);
            for (std::size_t i = 0; i < k; ++i)
                c.gb[i] = g * ((digamma_positive(b[i]) - psi_b) - (digamma_positive(a[i]) - psi_a));
        }
    }
    return value;
}

// What the rows of the regrouped distant form share, and what they accumulate
// for the reverse pass.
template <class T>
struct Distant {
    Frame<T> fa, fb;
    double sa = 0.0, sb = 0.0, rest_dom = 0.0, mean_e = 0.0, d_total = 0.0;
    double lowest = std::numeric_limits<double>::infinity();
    double to_ebar = 0.0, to_sb = 0.0;
};

// The shares and the ratios against the dominant component's, into c.w0..w2.
template <class T>
void distant_ratios(Column& c, Distant<T>& s) noexcept {
    const std::size_t k = c.k;
    const std::size_t dom = s.fa.dom;
    const double *a = c.a, *b = c.b;
    double *rho = c.w0, *r = c.w1, *e = c.w2;
    for (std::size_t i = 0; i < k; ++i) {
        rho[i] = a[i] / s.sa;
        r[i] = b[i] / a[i];
        s.lowest = std::min(s.lowest, static_cast<double>(static_cast<T>(r[i])));
        if (i != dom)
            s.rest_dom += rho[i];
    }
    for (std::size_t i = 0; i < k; ++i) {
        e[i] = r[i] - r[dom];
        s.mean_e += rho[i] * e[i];
    }
}

// bd0(b_i, mean) of one row and, with kGrad, its slopes.
struct Deviance {
    double value = 0.0, by_b = 0.0, by_mean = 0.0, by_gap = 0.0, by_share = 0.0, by_sb = 0.0;
};

template <class T, bool kGrad>
Deviance distant_deviance(double b, double mean, double gap, double sb, double share) noexcept {
    Deviance out;
    if (mean < tiny<T>()) {
        const double logs = ln(b) - ln(sb) - share;
        out.value = b * logs - gap;
        out.by_b = logs + 1.0;
        out.by_sb = -b / sb;
        out.by_share = -b;
        out.by_gap = -1.0;
    } else if constexpr (kGrad) {
        const Dual<3> dev = bd0_gap<T>(variable<Dual<3>>(b, 0), variable<Dual<3>>(mean, 1),
                                       variable<Dual<3>>(gap, 2));
        out.value = dev.v;
        out.by_b = dev.d[0];
        out.by_mean = dev.d[1];
        out.by_gap = dev.d[2];
    } else {
        out.value = bd0_gap<T>(b, mean, gap);
    }
    return out;
}

// The term of component i; with kGrad its slopes go to c.ga, c.gb and c.w3..w7.
template <class T, bool kGrad>
double distant_row(Column& c, Distant<T>& s, std::size_t i, double g) noexcept {
    const double *a = c.a, *b = c.b;
    const double *rho = c.w0, *r = c.w1, *e = c.w2;
    const double exact = a[i] * (e[i] - s.mean_e);
    const double mean = s.sb * rho[i];
    const bool is_exact = is_finite_as<T>(exact) && s.lowest > Window<T>::ratio_floor;
    const double gap = is_exact ? exact : b[i] - mean;
    const double rest = i == s.fa.dom ? s.rest_dom : 1.0 - rho[i];
    const double d_row = distant_d<T>(a[i]);
    const Deviance dev = distant_deviance<T, kGrad>(b[i], mean, gap, s.sb, c.share_a[i]);
    if constexpr (kGrad) {
        double *to_e = c.w3, *to_rho = c.w4, *to_r = c.w5, *to_share = c.w6, *to_rest = c.w7;
        const double slope = g * (d_row - s.d_total);
        c.gb[i] += slope + g * dev.by_b;
        c.ga[i] -= slope;
        to_rest[i] = g * 0.5 * r[i];
        to_r[i] = g * 0.5 * rest;
        to_share[i] = g * dev.by_share;
        s.to_sb += g * dev.by_sb;
        const double to_gap = g * dev.by_gap;
        double to_mean = g * dev.by_mean;
        if (is_exact) {
            c.ga[i] += to_gap * (e[i] - s.mean_e);
            to_e[i] = to_gap * a[i];
            s.to_ebar -= to_gap * a[i];
        } else {
            c.gb[i] += to_gap;
            to_mean -= to_gap;
            to_e[i] = 0.0;
        }
        s.to_sb += to_mean * rho[i];
        to_rho[i] = to_mean * s.sb;
    }
    return dev.value + 0.5 * r[i] * rest + (b[i] - a[i]) * (d_row - s.d_total);
}

// From the cotangents of the gaps, rests and means to those of r and rho.
template <class T>
void distant_back_to_ratios(Column& c, const Distant<T>& s) noexcept {
    const std::size_t k = c.k;
    const std::size_t dom = s.fa.dom;
    const double *rho = c.w0, *e = c.w2, *to_e = c.w3, *to_rest = c.w7;
    double *to_rho = c.w4, *to_r = c.w5;
    double to_r_dom = 0.0;
    // The dominant component's ratio is the one the others are read against.
    for (std::size_t i = 0; i < k; ++i) {
        const double whole = to_e[i] + s.to_ebar * rho[i];
        to_rho[i] += s.to_ebar * e[i];
        if (i != dom) {
            to_r[i] += whole;
            to_r_dom -= whole;
        }
    }
    to_r[dom] += to_r_dom;
    for (std::size_t i = 0; i < k; ++i) {
        if (i != dom) {
            to_rho[i] -= to_rest[i];
            continue;
        }
        for (std::size_t j = 0; j < k; ++j)
            if (j != dom)
                to_rho[j] += to_rest[dom];
    }
}

// The reverse pass past the rows: ratios, shares, D(s_a) and the two tails.
template <class T>
void distant_backward(Column& c, const Distant<T>& s, double g) noexcept {
    const std::size_t k = c.k;
    const double *a = c.a, *b = c.b;
    const double *rho = c.w0, *r = c.w1, *to_rho = c.w4, *to_r = c.w5;
    distant_back_to_ratios(c, s);
    const std::size_t dom = s.fa.dom;
    double shared = 0.0, others_share = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        shared += to_rho[i] * rho[i];
        if (i != dom)
            others_share += to_rho[i] * rho[i];
    }
    for (std::size_t i = 0; i < k; ++i) {
        c.gb[i] += to_r[i] / a[i] + s.to_sb;
        c.ga[i] -= to_r[i] * r[i] / a[i];
        const double through_s =
            i == dom ? to_rho[i] * s.rest_dom - others_share : to_rho[i] - shared;
        c.ga[i] += through_s / s.sa;
    }
    add_against_total(
        c.ga, a, k, dom, s.sa, [&](std::size_t i) { return g * (b[i] - a[i]); },
        [](double cot, double z) { return distant_d_cotangent<T>(cot, z); });
    frame_backward<T>(s.fa, a, k, c.drem_a, -g, c.w6, c.ga);
    if (s.fb.big) {
        frame_backward<T>(s.fb, b, k, c.drem_b, g, nullptr, c.gb);
        return;
    }
    log_beta_backward<T>(s.fb, b, k, c.share_b, c.drem_b, g, c.w0, c.gb);
    for (std::size_t i = 0; i < k; ++i)
        c.gb[i] -= g * ln(b[i] / s.sb);
}

// Laws that are not close: the closed form, or from s_a = 10 its regrouping.
template <class T, bool kGrad>
double dirichlet_distant(Column& c, double g) noexcept {
    const std::size_t k = c.k;
    const double *a = c.a, *b = c.b;
    Distant<T> s;
    s.fa = frame<T>(a, k, c.share_a, c.drem_a);
    s.fb = frame<T>(b, k, c.share_b, c.drem_b);
    bool lanes = s.fa.big && is_finite_as<T>(s.fb.total);
    for (std::size_t i = 0; lanes && i < k; ++i)
        lanes = std::isfinite(static_cast<T>(b[i]) / static_cast<T>(a[i]));
    if constexpr (kGrad) {
        std::fill_n(c.ga, k, 0.0);
        std::fill_n(c.gb, k, 0.0);
    }

    if (!lanes)
        return dirichlet_closed<T, kGrad>(c, s.fa, s.fb, g);

    s.sa = s.fa.total;
    s.sb = s.fb.total;
    distant_ratios(c, s);
    s.d_total = distant_d<T>(s.sa);
    double value = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        value += distant_row<T, kGrad>(c, s, i, g);

    const double half_k = 0.5 * static_cast<double>(k - 1);
    double tail_b = s.fb.tail;
    if (!s.fb.big) {
        tail_b = log_beta_value<T>(s.fb, b, k, c.share_b);
        for (std::size_t i = 0; i < k; ++i)
            tail_b -= b[i] * ln(b[i] / s.sb);
    }
    value = value + tail_b - s.fa.tail - half_k;
    if constexpr (kGrad)
        distant_backward(c, s, g);
    return value;
}

// The limit: +inf, with the signed-inf slopes, where ``b_i / a_i`` leaves the
// range of T.  False, and nothing written, for a row without it.
template <class T, bool kGrad>
bool dirichlet_limit(Column& c, double g, double& grows) noexcept {
    const std::size_t k = c.k;
    const double *a = c.a, *b = c.b;
    auto diverges = [&](std::size_t i) {
        return overflowing_reciprocal<T>(a[i]) &&
               std::isinf(static_cast<T>(b[i]) / static_cast<T>(a[i]));
    };
    bool blown = false;
    grows = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        if (diverges(i)) {
            blown = true;
            grows += b[i] / a[i];
        }
    if constexpr (kGrad) {
        for (std::size_t i = 0; blown && i < k; ++i) {
            c.gb[i] = diverges(i) ? g / a[i] : 0.0;
            c.ga[i] = diverges(i) ? -g * (b[i] / a[i]) / a[i] : 0.0;
        }
    }
    return blown;
}

// The share form covers laws that are close in every component.
template <class T>
bool share_lanes(const Column& c) noexcept {
    double sa = 0.0, sb = 0.0;
    bool lanes = true;
    for (std::size_t i = 0; i < c.k; ++i) {
        sa += c.a[i];
        sb += c.b[i];
        const T x = static_cast<T>(c.a[i]), y = static_cast<T>(c.b[i]);
        const T from = static_cast<T>(Window<T>::climb_to);
        const T window = static_cast<T>(x >= from && y >= from ? kNearV : kShareVClimb);
        lanes = lanes && std::fabs(y - x) < window * (x + y);
    }
    return lanes && is_finite_as<T>(sa) && is_finite_as<T>(sb);
}

// One batch element.  c.a and c.b hold the operands; with kGrad, c.ga and c.gb
// receive g times the slopes.
template <class T, bool kGrad>
double dirichlet_element(Column& c, double g) noexcept {
    double grows = 0.0;
    if (dirichlet_limit<T, kGrad>(c, g, grows))
        return grows;
    return share_lanes<T>(c) ? dirichlet_shares<T, kGrad>(c, g) : dirichlet_distant<T, kGrad>(c, g);
}

// ── Gamma ──────────────────────────────────────────────────────────────

// ``value`` with the slopes ``dx`` in x and ``dm`` in m.
template <class V>
V chain_two(const V& x, double dx, const V& m, double dm, double value) noexcept {
    if constexpr (std::is_same_v<V, double>) {
        return value;
    } else {
        V out(value);
        for (std::size_t i = 0; i < out.d.size(); ++i)
            out.d[i] = times_slope(x.d[i], dx) + times_slope(m.d[i], dm);
        return out;
    }
}

// The share form: two non-negative terms.
template <class T, class V>
V gamma_share(const V& ap, const V& bp, const V& aq, const V& bq) noexcept {
    const double a1 = val(ap), b1 = val(bp), a2 = val(aq), b2 = val(bq);
    const V da = aq - ap;
    const V mean = times_ratio(ap, bq, bp);
    const double m = val(mean), shifted = a1 * ((b2 - b1) / b1);
    double gap = a2 - m;
    if (std::fabs(a2 - a1) + std::fabs(shifted) < a2 + m) {
        // Equal products cancel exactly (the file is unfused).
        gap = ((a2 - a1) * b1 - a1 * (b2 - b1)) / b1;
    }
    // gap = aq - mean in every slope: its cotangent is joined to theirs
    // before the mean's, which overflow where the sum does not.
    using D3 = Dual<3>;
    const D3 dev = bd0_gap<T>(variable<D3>(a2, 0), variable<D3>(m, 1), variable<D3>(gap, 2));
    const V deviance = chain_two(aq, dev.d[0] + dev.d[2], mean, dev.d[1] - dev.d[2], dev.v);
    return deviance + excess<T>(ap, aq, da);
}

// Whether the share form is the one of these parameters.
template <class T>
bool gamma_close(double a1, double b1, double a2, double b2) noexcept {
    const T tap = static_cast<T>(a1), taq = static_cast<T>(a2);
    const T ratio = taq / (tap * (static_cast<T>(b2) / static_cast<T>(b1)));
    const T from = static_cast<T>(Window<T>::climb_to);
    const bool close = (tap >= from && taq >= from) ||
                       std::fabs(taq - tap) < static_cast<T>(kGammaNearVClimb) * (tap + taq);
    return std::isfinite(ratio) && ratio > T(0) && (a1 >= kGammaFrom || a2 >= kGammaFrom) && close;
}

// KL(Gamma(ap, bp) || Gamma(aq, bq)); V carries the slopes in that order.
template <class T, class V>
V gamma_element(double ap0, double bp0, double aq0, double bq0) noexcept {
    const V ap = variable<V>(ap0, 0), bp = variable<V>(bp0, 1);
    const V aq = variable<V>(aq0, 2), bq = variable<V>(bq0, 3);
    const double a1 = ap0, b1 = bp0, a2 = aq0, b2 = bq0;
    const T tap = static_cast<T>(a1), tbp = static_cast<T>(b1);
    const T taq = static_cast<T>(a2), tbq = static_cast<T>(b2);

    // KL -> +inf: the value is the sum of the diverging ratios.
    const bool up = std::isinf(taq / tap);
    const bool wide = a1 >= 1.0 && overflowing_reciprocal<T>(b1) && std::isinf(tbq / tbp);
    if (up || wide) {
        V grows(0.0);
        if (up)
            grows = grows + aq / ap;
        if (wide)
            grows = grows + bq / bp;
        return grows;
    }

    if (gamma_close<T>(a1, b1, a2, b2))
        return gamma_share<T>(ap, bp, aq, bq);

    // ``lgamma(aq)`` is large and alone where ``ap / aq`` leaves T's range.
    if (a1 < kSeriesFrom && std::isinf(tap / taq)) {
        return aq * (log_(bp) - log_(bq)) + lgamma_v(aq) - lgamma_v(ap) +
               times_digamma<T>(ap - aq, ap) + times_ratio(ap, bq - bp, bp);
    }

    if (a1 >= kSeriesFrom && a2 < kSeriesFrom) {
        // A large first shape against a small second one: no term of size ap.
        const V log_mean_rate = log_(ap) + log_(bq) - log_(bp);
        return times_ratio(ap, bq, bp) + lgamma_v(aq) - aq * log_mean_rate +
               0.5 * (log_(ap) - (kLog2Pi + 1.0)) + aq / (2.0 * ap) - (ap - aq) * d_series<T>(ap) -
               s_series<T>(ap);
    }

    // The Stirling regrouping.
    const V rate_ratio = bq / bp;
    const V rates = std::fabs(val(rate_ratio) - 1.0) < 0.5
                        ? aq * bd0<T>(V(1.0), rate_ratio) + (ap - aq) * (rate_ratio - 1.0)
                        : times_ratio(ap, bq, bp) - ap - aq * (log_(bq) - log_(bp));
    // The remainders are one group, in this order: in the slope in either shape
    // the two D cancel exactly before the rate terms, which they would otherwise
    // swallow for a tiny shape.
    const V remainders = stirling_remainder<T>(aq) - times_digamma_remainder<T>(ap - aq, ap) -
                         stirling_remainder<T>(ap);
    return rates + bd0<T>(aq, ap) + bd0<T>(ap, aq) / (2.0 * ap) + remainders;
}

// ── The loops ──────────────────────────────────────────────────────────

inline constexpr std::size_t kKlGrain = 256;

// ``fn(chunk, begin, end)`` over [0, n) in parallel.
template <class F>
void for_chunks(std::size_t n, std::size_t grain, F&& fn) {
    const std::size_t chunks = parallel_chunk_count(n, grain);
    parallel_for(chunks, 1, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t c = lo; c < hi; ++c)
            fn(c, n * c / chunks, n * (c + 1) / chunks);
    });
}

// a, b: (k, n) row-major; out: n.  With kGrad, ``out`` is unused and grad (n)
// goes to ga, gb (k, n).
template <class T, bool kGrad>
void dirichlet_kl_loop(
    const T* a, const T* b, const T* grad, T* out, T* ga, T* gb, std::size_t k, std::size_t n) {
    const std::size_t grain = std::max<std::size_t>(1, kKlGrain / std::max<std::size_t>(k, 1));
    // The work arrays are built here: a worker must not allocate.
    std::vector<Column> columns;
    const std::size_t chunks = parallel_chunk_count(n, grain);
    columns.reserve(chunks);
    for (std::size_t i = 0; i < chunks; ++i)
        columns.emplace_back(k);
    for_chunks(n, grain, [&](std::size_t chunk, std::size_t lo, std::size_t hi) {
        Column& c = columns[chunk];
        for (std::size_t e = lo; e < hi; ++e) {
            for (std::size_t i = 0; i < k; ++i) {
                c.a[i] = static_cast<double>(a[i * n + e]);
                c.b[i] = static_cast<double>(b[i * n + e]);
            }
            const double g = kGrad ? static_cast<double>(grad[e]) : 0.0;
            const double value = dirichlet_element<T, kGrad>(c, g);
            if constexpr (kGrad) {
                for (std::size_t i = 0; i < k; ++i) {
                    ga[i * n + e] = static_cast<T>(c.ga[i]);
                    gb[i * n + e] = static_cast<T>(c.gb[i]);
                }
            } else {
                out[e] = static_cast<T>(value);
            }
        }
    });
}

template <class T>
void gamma_kl_loop(const T* ap, const T* bp, const T* aq, const T* bq, T* out, std::size_t n) {
    for_chunks(n, kKlGrain, [&](std::size_t, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            out[i] = static_cast<T>(gamma_element<T, double>(ap[i], bp[i], aq[i], bq[i]));
    });
}

template <class T>
void gamma_kl_backward_loop(const T* ap,
                            const T* bp,
                            const T* aq,
                            const T* bq,
                            const T* grad,
                            std::array<T*, 4> out,
                            std::size_t n) {
    for_chunks(n, kKlGrain, [&](std::size_t, std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            const auto v = gamma_element<T, Dual<4>>(ap[i], bp[i], aq[i], bq[i]);
            for (int j = 0; j < 4; ++j)
                out[j][i] = static_cast<T>(static_cast<double>(grad[i]) * v.d[j]);
        }
    });
}

// ── Storage plumbing of the four backend methods ───────────────────────

// A fresh CPU storage of n elements and its data pointer.
template <class T>
inline std::pair<Storage, T*> kl_out(std::size_t n, Dtype dt) {
    const std::size_t nb = n * sizeof(T);
    auto ptr = allocate_aligned_bytes(nb, Device::CPU);
    T* data = reinterpret_cast<T*>(ptr.get());
    return {Storage{CpuStorage{ptr, nb, dt}}, data};
}

template <class T>
const T* kl_in(const Storage& s) {
    return reinterpret_cast<const T*>(std::get<CpuStorage>(s).ptr.get());
}

// ``fn`` with a float or a double according to dt.
template <class F>
auto kl_dispatch(Dtype dt, const char* name, F&& fn) {
    if (dt == Dtype::F32)
        return fn(float{});
    if (dt != Dtype::F64)
        ErrorBuilder(name).not_implemented("dtype not supported");
    return fn(double{});
}

#pragma clang fp contract(on)

}  // namespace lucid::backend::cpu::gamma
