// lucid/_C/backend/gpu/ComplexLibm.h
//
// The complex libm of the Metal kernels that answer the special values MLX's complex64
// kernels get wrong (LCD-1152).  It is libc++'s, formula for formula, since that is what
// the CPU stream and the reference call: ``std::log``, ``std::exp`` with its branches for
// an infinite real part, and ``operator*`` with its C99 Annex G recovery of an infinity
// from a NaN pair, so ``std::pow(x, y) = exp(y * log(x))``.  NaN and infinity are read
// from the float bits, which do not depend on how the library was compiled.
#pragma once

#include <string>

#include "ComplexDiv.h"

namespace lucid::backend {

namespace gpu_complex_libm_detail {

inline constexpr const char* kHeaderSrc = R"(
inline bool lucid_is_nan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}

inline bool lucid_is_inf(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) == 0x7f800000u;
}

inline bool lucid_cfinite(complex64_t z) {
    return (as_type<uint>(z.real) & 0x7fffffffu) < 0x7f800000u &&
           (as_type<uint>(z.imag) & 0x7fffffffu) < 0x7f800000u;
}

// ``1`` or ``0`` with the sign of ``x``, by whether it is infinite.
inline float lucid_cbox(float x) {
    return metal::copysign(lucid_is_inf(x) ? 1.0f : 0.0f, x);
}

inline float lucid_cnan_to_zero(float x) {
    return lucid_is_nan(x) ? metal::copysign(0.0f, x) : x;
}

// ``std::complex``'s ``operator*`` (libc++, C99 Annex G).
inline complex64_t lucid_cmul_annex_g(complex64_t z, complex64_t w) {
    float a = z.real, b = z.imag, c = w.real, d = w.imag;
    const float ac = a * c, bd = b * d, ad = a * d, bc = b * c;
    const float x = ac - bd;
    const float y = ad + bc;
    if (!(lucid_is_nan(x) && lucid_is_nan(y)))
        return complex64_t(x, y);
    bool recalc = false;
    if (lucid_is_inf(a) || lucid_is_inf(b)) {
        a = lucid_cbox(a);
        b = lucid_cbox(b);
        c = lucid_cnan_to_zero(c);
        d = lucid_cnan_to_zero(d);
        recalc = true;
    }
    if (lucid_is_inf(c) || lucid_is_inf(d)) {
        c = lucid_cbox(c);
        d = lucid_cbox(d);
        a = lucid_cnan_to_zero(a);
        b = lucid_cnan_to_zero(b);
        recalc = true;
    }
    if (!recalc && (lucid_is_inf(ac) || lucid_is_inf(bd) || lucid_is_inf(ad) || lucid_is_inf(bc))) {
        a = lucid_cnan_to_zero(a);
        b = lucid_cnan_to_zero(b);
        c = lucid_cnan_to_zero(c);
        d = lucid_cnan_to_zero(d);
        recalc = true;
    }
    if (!recalc)
        return complex64_t(x, y);
    const float inf = as_type<float>(0x7f800000u);
    return complex64_t(inf * (a * c - b * d), inf * (a * d + b * c));
}

// ``atan2`` with the infinite and zero cases written out.
inline float lucid_catan2(float y, float x) {
    const float pi = 3.14159274f;
    if (lucid_is_nan(y) || lucid_is_nan(x))
        return as_type<float>(0x7fc00000u);
    const bool x_neg = (as_type<uint>(x) >> 31) != 0u;
    if (lucid_is_inf(y)) {
        const float angle = lucid_is_inf(x) ? (x_neg ? 0.75f * pi : 0.25f * pi) : 0.5f * pi;
        return metal::copysign(angle, y);
    }
    if (lucid_is_inf(x) || y == 0.0f)
        return metal::copysign(x_neg ? pi : 0.0f, y);
    if (x == 0.0f)
        return metal::copysign(0.5f * pi, y);
    return metal::precise::atan2(y, x);
}

// ``std::log``.
inline complex64_t lucid_clog(complex64_t z) {
    return complex64_t(metal::precise::log(lucid_cdiv_hypot(z.real, z.imag)),
                       lucid_catan2(z.imag, z.real));
}

// ``std::exp``.
inline complex64_t lucid_cexp(complex64_t z) {
    const float re = z.real;
    float im = z.imag;
    if (im == 0.0f)
        return complex64_t(metal::precise::exp(re), metal::copysign(0.0f, im));
    const bool im_finite = !lucid_is_nan(im) && !lucid_is_inf(im);
    if (lucid_is_inf(re)) {
        if (re < 0.0f) {
            if (!im_finite)
                im = 1.0f;
        } else if (!im_finite) {
            return complex64_t(re, lucid_is_inf(im) ? as_type<float>(0x7fc00000u) : im);
        }
    }
    const float e = metal::precise::exp(re);
    return complex64_t(e * metal::precise::cos(im), e * metal::precise::sin(im));
}

// ``std::pow``.
inline complex64_t lucid_cpow(complex64_t x, complex64_t y) {
    return lucid_cexp(lucid_cmul_annex_g(y, lucid_clog(x)));
}
)";

// Everything a special-lane kernel needs: the quotient and magnitude of ComplexDiv.h
// and the libm above.
inline const std::string& special_header() {
    static const std::string header =
        std::string(gpu_complex_div_detail::header_src()) + kHeaderSrc;
    return header;
}

}  // namespace gpu_complex_libm_detail

}  // namespace lucid::backend
