// lucid/_C/backend/gpu/ComplexLibm.h
//
// The complex libm of the Metal kernels that answer the special values MLX's complex64
// kernels get wrong (LCD-1152).  It is libc++'s, formula for formula, since that is what
// the CPU stream and the reference call: ``std::log``, ``std::exp`` with its branches for
// an infinite real part, and ``operator*`` with its C99 Annex G recovery of an infinity
// from a NaN pair, so ``std::pow(x, y) = exp(y * log(x))``.  NaN and infinity are read
// from the float bits, which do not depend on how the library was compiled.
//
// Metal flushes subnormal operands, so these formulas scale them first (``ComplexDiv.h``,
// LCD-1287).  A subnormal result is still written as zero.
//
// ``gpu_libm`` is ``log``, ``log2`` and the trigonometric, hyperbolic and arc functions: for
// complex64 one kernel over the operand in place of MLX's, as a second pass over MLX's
// result would double their cost.
#pragma once

#include <optional>
#include <string>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

#include "BinaryKernelLoad.h"
#include "ComplexDiv.h"

namespace lucid::backend {

namespace gpu_complex_libm_detail {

namespace mx = ::mlx::core;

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

// The plain product.
inline complex64_t lucid_cmul(complex64_t z, complex64_t w) {
    return complex64_t(z.real * w.real - z.imag * w.imag, z.real * w.imag + z.imag * w.real);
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
    // The angle has the sign of ``y``, also where it is too small to be written.
    return metal::copysign(metal::precise::atan2(y, x), y);
}

// ``std::log``.  The angle of a pair that needs it is read off the scaled pair.  So is the
// logarithm when both parts are tiny; with one part of ordinary size the unscaled magnitude
// is exact, and subtracting ``64 ln 2`` from the scaled one would cost its digits.
inline complex64_t lucid_clog(complex64_t z) {
    const bool up = lucid_needs_up(z.real, z.imag);
    const float x = up ? lucid_up(z.real) : z.real;
    const float y = up ? lucid_up(z.imag) : z.imag;
    const bool tiny = up && metal::max(metal::fabs(z.real), metal::fabs(z.imag)) < 0x1p-100f;
    const float log_abs =
        tiny ? metal::precise::log(lucid_cdiv_hypot(x, y)) - 44.3614196f
             : metal::precise::log(lucid_cdiv_hypot(z.real, z.imag));
    return complex64_t(log_abs, lucid_catan2(y, x));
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

// The trigonometric, hyperbolic and arc functions.  ``sin(z)`` is ``-i sinh(iz)``, ``tan``
// and ``atan`` likewise from ``tanh`` and ``atanh``.  Special values are libc++'s.
inline constexpr const char* kFunctionSrc = R"(
// Zero in the bits: Metal's ``x == 0`` also holds for a subnormal, which it flushes.
inline bool lucid_is_zero(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) == 0u;
}

// ``h * sin(y)``, given ``t = sin(y)``, for a hyperbolic ``h``.  ``sin`` of a subnormal ``y``
// flushes to zero, while ``h y`` is normal for a large ``h`` and infinite for an overflowed one.
inline float lucid_csin_scaled(float h, float y, float t) {
    if (lucid_is_sub(y))
        return h * lucid_up(y) * 0x1p-64f;
    return h * t;
}

inline complex64_t lucid_csinh(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    const bool im_finite = !lucid_is_nan(im) && !lucid_is_inf(im);
    if ((lucid_is_inf(re) || lucid_is_zero(re)) && !im_finite)
        return complex64_t(re, as_type<float>(0x7fc00000u));
    if (lucid_is_zero(im) && (lucid_is_nan(re) || lucid_is_inf(re)))
        return z;
    return complex64_t(
        metal::precise::sinh(re) * metal::precise::cos(im),
        lucid_csin_scaled(metal::precise::cosh(re), im, metal::precise::sin(im)));
}

inline complex64_t lucid_ccosh(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    const float quiet_nan = as_type<float>(0x7fc00000u);
    const bool im_finite = !lucid_is_nan(im) && !lucid_is_inf(im);
    if (lucid_is_inf(re) && !im_finite)
        return complex64_t(metal::fabs(re), quiet_nan);
    if (lucid_is_zero(re) && !im_finite)
        return complex64_t(quiet_nan, re);
    if (lucid_is_zero(re) && lucid_is_zero(im))
        return complex64_t(1.0f, im);
    if (lucid_is_zero(im) && (lucid_is_nan(re) || lucid_is_inf(re)))
        return complex64_t(metal::fabs(re), im);
    return complex64_t(
        metal::precise::cosh(re) * metal::precise::cos(im),
        lucid_csin_scaled(metal::precise::sinh(re), im, metal::precise::sin(im)));
}

inline complex64_t lucid_ctanh(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    if (lucid_is_inf(re)) {
        const float one = metal::copysign(1.0f, re);
        if (lucid_is_nan(im) || lucid_is_inf(im))
            return complex64_t(one, 0.0f);
        return complex64_t(one, metal::copysign(0.0f, metal::precise::sin(2.0f * im)));
    }
    if (lucid_is_nan(re) && im == 0.0f)
        return z;
    // cosh(2 re) + cos(2 im) = 2 (sinh^2 re + cos^2 im), which does not cancel near a pole.
    const float sine = metal::precise::sin(im);
    const float cosine = metal::precise::cos(im);
    const float ar = metal::fabs(re);
    if (ar > 20.0f && !lucid_is_nan(im) && !lucid_is_inf(im)) {
        // Past log(FLT_MAX) / 2 cosh(2 re) is infinite, and libc++ signs the zero by im
        const float lane = ar > 44.36142f
                               ? (im > 0.0f ? 0.0f : -0.0f)
                               : 4.0f * sine * cosine * metal::precise::exp(-2.0f * ar);
        return complex64_t(metal::copysign(1.0f, re), lane);
    }
    const float sh = metal::precise::sinh(re);
    const float d = sh * sh + cosine * cosine;
    return complex64_t(sh * metal::precise::cosh(re) / d, sine * cosine / d);
}

// ``asinh``, ``atanh`` and ``acos`` at an operand with a NaN or infinite part.
inline complex64_t lucid_casinh_special(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    const float pi = 3.14159274f;
    const float quiet_nan = as_type<float>(0x7fc00000u);
    if (lucid_is_inf(re)) {
        if (lucid_is_nan(im))
            return z;
        return complex64_t(re, metal::copysign(lucid_is_inf(im) ? 0.25f * pi : 0.0f, im));
    }
    if (lucid_is_nan(re)) {
        if (lucid_is_inf(im))
            return complex64_t(im, re);
        return im == 0.0f ? z : complex64_t(re, re);
    }
    if (lucid_is_inf(im))
        return complex64_t(metal::copysign(im, re), metal::copysign(0.5f * pi, im));
    return complex64_t(quiet_nan, quiet_nan);
}

inline complex64_t lucid_catanh_special(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    const float half_pi = 1.57079637f;
    if (lucid_is_inf(im))
        return complex64_t(metal::copysign(0.0f, re), metal::copysign(half_pi, im));
    if (lucid_is_nan(im)) {
        if (lucid_is_inf(re) || re == 0.0f)
            return complex64_t(metal::copysign(0.0f, re), im);
        return complex64_t(im, im);
    }
    if (lucid_is_nan(re))
        return complex64_t(re, re);
    return complex64_t(metal::copysign(0.0f, re), metal::copysign(half_pi, im));
}

inline complex64_t lucid_cacos_special(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    const float pi = 3.14159274f;
    const float quiet_nan = as_type<float>(0x7fc00000u);
    const bool im_neg = (as_type<uint>(im) >> 31) != 0u;
    if (lucid_is_inf(re)) {
        if (lucid_is_nan(im))
            return complex64_t(im, re);
        if (lucid_is_inf(im))
            return complex64_t(re < 0.0f ? 0.75f * pi : 0.25f * pi, -im);
        if (re < 0.0f)
            return complex64_t(pi, im_neg ? -re : re);
        return complex64_t(0.0f, im_neg ? re : -re);
    }
    if (lucid_is_nan(re))
        return lucid_is_inf(im) ? complex64_t(re, -im) : complex64_t(re, re);
    if (lucid_is_inf(im) || re == 0.0f)
        return complex64_t(0.5f * pi, -im);
    return complex64_t(quiet_nan, quiet_nan);
}

// ``asin``, ``acos`` and ``atanh`` at a finite operand, in Kahan's forms: libc++'s
// ``log(z + sqrt(z^2 +- 1))`` cancels to zero over much of the plane.  The CPU stream has the
// same three (``backend/cpu/ComplexMath.h``); past ``1 / eps`` the leading term is exact.
constant float kArcLarge = 8388608.0f;

inline float lucid_clog_twice(float x, float y) {
    return metal::precise::log(lucid_cdiv_hypot(0.5f * x, 0.5f * y)) + 1.38629436f;
}

inline complex64_t lucid_casin_finite(complex64_t z) {
    const float x = z.real;
    const float y = z.imag;
    if (metal::max(metal::fabs(x), metal::fabs(y)) > kArcLarge)
        return complex64_t(lucid_catan2(x, metal::fabs(y)),
                           metal::copysign(lucid_clog_twice(x, y), y));
    const complex64_t a = lucid_complex_sqrt(complex64_t(1.0f - x, -y));
    const complex64_t b = lucid_complex_sqrt(complex64_t(1.0f + x, y));
    return complex64_t(lucid_catan2(x, a.real * b.real - a.imag * b.imag),
                       metal::precise::asinh(a.real * b.imag - a.imag * b.real));
}

inline complex64_t lucid_cacos_finite(complex64_t z) {
    const float x = z.real;
    const float y = z.imag;
    if (metal::max(metal::fabs(x), metal::fabs(y)) > kArcLarge)
        return complex64_t(lucid_catan2(metal::fabs(y), x),
                           metal::copysign(lucid_clog_twice(x, y), -y));
    const complex64_t a = lucid_complex_sqrt(complex64_t(1.0f - x, -y));
    const complex64_t b = lucid_complex_sqrt(complex64_t(1.0f + x, y));
    return complex64_t(2.0f * lucid_catan2(a.real, b.real),
                       metal::precise::asinh(b.real * a.imag - b.imag * a.real));
}

inline float lucid_log1p(float x) {
    const float u = 1.0f + x;
    if (u == 1.0f)
        return x;
    if (lucid_is_inf(u))
        return u;
    return metal::precise::log(u) * (x / (u - 1.0f));
}

inline complex64_t lucid_catanh_finite(complex64_t z) {
    const float x = z.real;
    const float y = z.imag;
    const float ax = metal::fabs(x);
    const float big = metal::max(ax, metal::fabs(y));
    if (big > kArcLarge) {
        const float rx = x / big;
        const float ry = y / big;
        return complex64_t(rx / (rx * rx + ry * ry) / big, metal::copysign(1.57079637f, y));
    }
    const float gap = 1.0f - ax;
    // At a pole a subnormal y is the whole distance from it, and the angle of 2 y - y^2 j is
    // a right one.
    if (gap == 0.0f && lucid_is_sub(y)) {
        const float log_y = metal::precise::log(2.0f / metal::fabs(lucid_up(y))) + 44.3614196f;
        return complex64_t(metal::copysign(0.5f * log_y, x), metal::copysign(0.785398185f, y));
    }
    // At the poles y^2 underflows
    const float re = gap == 0.0f && metal::fabs(y) < 1e-18f
                         ? 0.5f * metal::precise::log(2.0f / metal::fabs(y))
                         : 0.25f * lucid_log1p(4.0f * ax / (gap * gap + y * y));
    const float im = 0.5f * lucid_catan2(2.0f * y, gap * (1.0f + ax) - y * y);
    return complex64_t(metal::copysign(re, x), im);
}

// ``log z``, the real part by ``log1p(|z|^2 - 1) / 2`` near the unit circle, where the
// logarithm of the rounded magnitude keeps few digits.
inline complex64_t lucid_clog_near_one(complex64_t z) {
    const float m = metal::max(metal::fabs(z.real), metal::fabs(z.imag));
    const float n = metal::min(metal::fabs(z.real), metal::fabs(z.imag));
    const float s = (m - 1.0f) * (m + 1.0f) + n * n;
    // ``max`` and ``min`` drop a NaN part, so both parts are asked for one.
    const bool near_one =
        metal::fabs(s) < 0.5f && !lucid_is_nan(z.real) && !lucid_is_nan(z.imag);
    const complex64_t w = lucid_clog(z);
    return complex64_t(near_one ? 0.5f * lucid_log1p(s) : w.real, w.imag);
}

// ``op`` (ComplexLibmOp) of ``z``.
inline complex64_t lucid_complex_libm(complex64_t z, int op) {
    if (op == 10)
        return lucid_clog_near_one(z);
    if (op == 0) {
        const complex64_t q =
            lucid_complex_div(lucid_clog_near_one(z), complex64_t(0.693147182f, 0.0f));
        // Off the real axis the angle has the sign of ``z.imag``; the quotient's terms
        // lose it once a small angle has been written as zero.
        if (lucid_is_zero(z.imag))
            return q;
        return complex64_t(q.real, metal::copysign(q.imag, z.imag));
    }
    if (op == 4)
        return lucid_csinh(z);
    if (op == 5)
        return lucid_ccosh(z);
    if (op == 6)
        return lucid_ctanh(z);
    if (op == 8)
        return lucid_cfinite(z) ? lucid_cacos_finite(z) : lucid_cacos_special(z);
    if (op == 7 && lucid_cfinite(z))
        return lucid_casin_finite(z);
    // sin, cos, tan, asin and atan are their hyperbolic partners at ``i z``.
    const complex64_t iz = complex64_t(-z.imag, z.real);
    if (op == 2)
        return lucid_ccosh(iz);
    complex64_t w;
    if (op == 1)
        w = lucid_csinh(iz);
    else if (op == 3)
        w = lucid_ctanh(iz);
    else if (op == 7)
        w = lucid_casinh_special(iz);
    else
        w = lucid_cfinite(z) ? lucid_catanh_finite(iz) : lucid_catanh_special(iz);
    return complex64_t(w.imag, -w.real);
}
)";

// Everything a special-lane kernel needs: the quotient and magnitude of ComplexDiv.h
// and the libm above.
inline const std::string& special_header() {
    static const std::string header =
        std::string(gpu_complex_div_detail::header_src()) + kHeaderSrc + kFunctionSrc;
    return header;
}

}  // namespace gpu_complex_libm_detail

// The functions ``gpu_libm`` answers.  The values are the kernel's ``Op``.
enum class ComplexLibmOp : int {
    Log2 = 0,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Asin,
    Acos,
    Atan,
    Log,
};

namespace gpu_complex_libm_detail {

inline mx::array mlx_value(ComplexLibmOp op, const mx::array& x) {
    switch (op) {
    case ComplexLibmOp::Log2:
        return mx::log2(x);
    case ComplexLibmOp::Sin:
        return mx::sin(x);
    case ComplexLibmOp::Cos:
        return mx::cos(x);
    case ComplexLibmOp::Tan:
        return mx::tan(x);
    case ComplexLibmOp::Sinh:
        return mx::sinh(x);
    case ComplexLibmOp::Cosh:
        return mx::cosh(x);
    case ComplexLibmOp::Tanh:
        return mx::tanh(x);
    case ComplexLibmOp::Asin:
        return mx::arcsin(x);
    case ComplexLibmOp::Acos:
        return mx::arccos(x);
    case ComplexLibmOp::Atan:
        return mx::arctan(x);
    case ComplexLibmOp::Log:
        return mx::log(x);
    }
    return x;
}

}  // namespace gpu_complex_libm_detail

// ``op`` of ``x``: MLX's function, and for complex64 the reference's formulas, which
// answer the special lanes MLX's own kernels do not.
inline ::mlx::core::array gpu_libm(ComplexLibmOp op, const ::mlx::core::array& x) {
    namespace mx = ::mlx::core;
    if (x.dtype() != mx::complex64 || x.size() == 0)
        return gpu_complex_libm_detail::mlx_value(op, x);
    static const std::string source =
        std::string(unary_elem_index_src()) + "out[elem] = lucid_complex_libm(a[elem], Op);";
    static const auto kernel = mx::fast::metal_kernel(
        "lucid_clibm", {"a"}, {"out"}, source, gpu_complex_libm_detail::special_header(),
        /*ensure_row_contiguous=*/true, /*atomic_outputs=*/false, mx::CompileOptions{});
    // A 0-d operand runs as one element.
    const mx::Shape shape = x.ndim() == 0 ? mx::Shape{1} : x.shape();
    const auto launch = metal_launch_1d(x.size());
    auto out =
        kernel({mx::reshape(mx::contiguous(x), shape)}, {shape}, {mx::complex64}, launch.grid,
               launch.threadgroup, {{"Op", static_cast<int>(op)}}, std::nullopt, false, {})[0];
    return x.ndim() == 0 ? mx::reshape(out, x.shape()) : out;
}

// ``cumprod``.  The reference's running product is ``(1 + 0j) * x0 * x1 ...``, so
// ``[inf + 0j, 1, 2]`` gives ``inf + nan j, nan + nan j, nan + nan j``; MLX's scan gives NaN in
// both lanes from the first element (LCD-1281).  A non-finite product never turns finite again
// (``(inf + b j) * w`` has a non-finite lane for every ``w``), so a line has a non-finite value
// exactly when its last one is non-finite.  That is all a finite operand pays for: one slice of
// the result and a wait for the scan.  A wait costs about 0.3 ms, more than a small scan, so
// below ``kCumprodCheckSize`` elements the rewrite pass runs without asking and the graph stays
// lazy.  Above it, only when the check fails does one kernel pass rewrite the
// non-finite lanes; the finite ones keep MLX's bits.  The first non-finite index ``k`` of a line
// is where the sequential textbook product takes over, and it reaches ``nan + nan j`` within
// three steps: once a lane is NaN every later one is, and two infinite lanes times anything
// leave a NaN.  The pass therefore needs only the elements next to ``k``.
//
// Elements at which checking the last values (a wait) is cheaper than always rewriting.
inline constexpr std::size_t kCumprodCheckSize = std::size_t{1} << 20;

// ``scanned`` (``mx::cumprod(x, axis)`` of complex64 ``x``) with the reference's non-finite
// lanes.  Evaluates ``scanned`` from ``kCumprodCheckSize`` elements.
inline ::mlx::core::array gpu_complex_cumprod_lanes(const ::mlx::core::array& x,
                                                    const ::mlx::core::array& scanned,
                                                    int axis) {
    namespace mx = ::mlx::core;
    if (x.size() == 0 || x.ndim() == 0)
        return scanned;
    const int ax = axis < 0 ? axis + static_cast<int>(x.ndim()) : axis;
    if (x.size() >= kCumprodCheckSize) {
        const auto last = mx::take(scanned, mx::array(x.shape(ax) - 1), ax);
        const auto finite =
            mx::all(mx::logical_and(mx::isfinite(mx::real(last)), mx::isfinite(mx::imag(last))));
        mx::eval({scanned, finite});
        if (finite.item<bool>())
            return scanned;
    }
    // ``a`` is the operand, ``s`` MLX's scan of it, both row contiguous.
    static const std::string source = std::string(unary_elem_index_src()) + R"(
        const uint64_t step = uint64_t(a_strides[Axis]);
        const uint64_t pos = (elem / step) % uint64_t(a_shape[Axis]);
        const complex64_t v = s[elem];
        if (pos == 0) {
            out[elem] = lucid_cmul(complex64_t(1.0f, 0.0f), a[elem]);
            return;
        }
        if (lucid_cfinite(v)) {
            out[elem] = v;
            return;
        }
        uint64_t back = 0;
        while (back < 3 && back < pos && !lucid_cfinite(s[elem - (back + 1) * step]))
            ++back;
        if (back == 3) {
            out[elem] = complex64_t(NAN, NAN);
            return;
        }
        complex64_t acc = back == pos ? complex64_t(1.0f, 0.0f) : s[elem - (back + 1) * step];
        for (uint64_t i = back + 1; i > 0; --i)
            acc = lucid_cmul(acc, a[elem - (i - 1) * step]);
        out[elem] = acc;
    )";
    static const auto kernel = mx::fast::metal_kernel(
        "lucid_ccumprod_special", {"a", "s"}, {"out"}, source,
        gpu_complex_libm_detail::special_header(), /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false, mx::CompileOptions{});
    const auto launch = metal_launch_1d(x.size());
    return kernel({mx::contiguous(x), mx::contiguous(scanned)}, {x.shape()}, {mx::complex64},
                  launch.grid, launch.threadgroup, {{"Axis", ax}}, std::nullopt, false, {})[0];
}

}  // namespace lucid::backend
