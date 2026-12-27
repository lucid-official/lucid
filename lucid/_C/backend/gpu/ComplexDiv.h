// lucid/_C/backend/gpu/ComplexDiv.h
//
// Complex64 quotient, reciprocal, square root and reciprocal square root on
// Metal, with the answers of the reference at infinite, NaN and zero operands
// (LCD-1137).
//
// ``mx::divide`` and ``mx::reciprocal`` evaluate the textbook quotient
// ``((a c + b d) + (b c - a d) j) / (c^2 + d^2)``.  At a divisor that is zero in
// both lanes that is ``0 / 0`` in both lanes, so ``(1 + 0j) / (0 + 0j)`` is
// ``nan + nan j`` where the reference and the CPU stream (``ComplexArith.h``)
// answer ``inf + nan j``; an infinite lane in the divisor makes ``c^2 + d^2`` an
// infinity and the quotient ``inf / inf``, where the reference scales the
// divisor first and gets a finite or zero lane.  The same quotient is how
// ``mx::rsqrt`` of a complex value ends up NaN, and ``mx::sqrt`` forms
// ``(|z| + Re z) / 2`` and so is NaN for ``-inf + y j``.
//
// What is written here, one owner for all four:
//
//   * ``lucid_complex_div(z, w)``: the reference's quotient (the algorithm numpy
//     uses), operation for operation as ``ComplexArith.h``'s ``complex_div``:
//     scale by the larger of ``|c|`` and ``|d|``, and for a divisor that is zero
//     in both lanes divide each lane of the dividend by it (the sign of a zero
//     divisor lane is kept, so ``1 / -0`` is ``-inf``).  It also avoids the
//     overflow of ``c^2 + d^2`` for a large finite divisor.  The error against a
//     float64 quotient is that of the reference's own float32 quotient (max
//     1.78e-7, median 4.0e-8 on 1M normal pairs; ``mx::divide``: 2.30e-7).
//   * ``reciprocal`` is ``lucid_complex_div(1 + 0j, z)`` and ``rsqrt`` is
//     ``lucid_complex_div(1 + 0j, sqrt(z))``, as on the CPU stream.
//   * ``sqrt`` decides the lanes with an infinity or a zero by the rules of
//     ``std::sqrt``: an infinite imaginary part gives ``inf + y j``, an infinite
//     real part gives ``+inf + (+-0) j`` or ``(0 | NaN) + (+-inf) j``, and a zero
//     keeps the sign of its imaginary part.  A finite lane takes
//     ``t = sqrt((|z| + |Re z|) / 2)`` and ``y / (2 t)`` for the other part, which
//     never subtracts nearly equal numbers; MLX's ``sqrt((|z| - Re z) / 2)`` loses
//     the small part of ``sqrt(x + y j)`` at ``|y| << x`` (a relative error of
//     1.4e-4 on 64K normal samples, against 1.2e-7 for this formula and the
//     reference's).
//
// Each is one custom ``mx::fast::metal_kernel`` pass over the operands, like
// ``mx::divide`` itself, not a patch of ``mx::divide``'s output, so a finite
// operand costs no extra pass: on an M1 Pro the quotient, reciprocal, sqrt and
// rsqrt of 16M complex64 elements run within 2% of the MLX primitive (the
// quotient 2.48 and 2.48 ms).  Around 0.5-1M elements the quotient and
// reciprocal trail it by up to ~20% (0.06 ms): MLX reads several elements per
// thread where this reads one.  A kernel rather than MLX ops because the answers
// are a function of the NaN / infinity / sign class of each part, and an
// ``mx::compile``-fused expression of those tests is not reliable on them (see
// DivMod.h, ComplexPow.h).  The operands are read as DivMod.h reads them:
// contiguous, a size-1 operand as element 0, and broadcast or permuted operands
// through their strides with no copy.
//
// The other special-value lanes of MLX's complex kernels are ComplexPow.h's (``pow``) and
// ComplexLibm.h's (``log2``, the trigonometric, hyperbolic and arc functions, and
// ``cumprod``).
#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

#include "BinaryKernelLoad.h"

namespace lucid::backend {

namespace gpu_complex_div_detail {

namespace mx = ::mlx::core;

// The operation a unary kernel runs (its ``Op`` template argument).
enum class UnaryOp : int { Reciprocal = 0, Sqrt = 1, Rsqrt = 2 };

inline constexpr const char* kQuotientSrc = R"(
// Metal flushes a subnormal operand of float arithmetic to zero (``x == 0.0f`` holds for one),
// while ``as_type`` still reads its bits.  A value whose subnormal part matters is therefore
// scaled by 2^64 from those bits before any arithmetic, and the result scaled back.
inline bool lucid_is_sub(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) - 1u < 0x007fffffu;
}

// ``x * 2^64``, exact for a subnormal ``x``.
inline float lucid_up(float x) {
    if (lucid_is_sub(x))
        return metal::copysign(float(as_type<uint>(x) & 0x007fffffu) * 0x1p-85f, x);
    return x * 0x1p64f;
}

// A subnormal part with both parts below 2^60, so that ``lucid_up`` of either stays finite.
inline bool lucid_has_sub(float x, float y) {
    const uint ux = as_type<uint>(x) & 0x7fffffffu;
    const uint uy = as_type<uint>(y) & 0x7fffffffu;
    return metal::min(ux - 1u, uy - 1u) < 0x007fffffu && metal::max(ux, uy) < 0x5d800000u;
}

// Whether the operand of a quotient, root or logarithm is to be scaled: as ``lucid_has_sub``,
// or both parts below 2^-100, where halves, squares and quotients of the parts are subnormal
// though the parts are not.
inline bool lucid_needs_up(float x, float y) {
    const uint ux = as_type<uint>(x) & 0x7fffffffu;
    const uint uy = as_type<uint>(y) & 0x7fffffffu;
    // The bits of 2^-100; a zero pair wraps around and is not asked for.
    return lucid_has_sub(x, y) || metal::max(ux, uy) - 1u < 0x0d800000u - 1u;
}

// ``lucid_complex_div`` when an operand is to be scaled: the same steps on the scaled operands.
inline complex64_t lucid_complex_div_scaled(float a, float b, float c, float d, bool z_up,
                                            bool w_up) {
    if (z_up) {
        a = lucid_up(a);
        b = lucid_up(b);
    }
    if (w_up) {
        c = lucid_up(c);
        d = lucid_up(d);
    }
    const float abs_c = c < 0.0f ? -c : c;
    const float abs_d = d < 0.0f ? -d : d;
    float re, im, den;
    if (abs_c >= abs_d) {
        if (abs_c == 0.0f && abs_d == 0.0f) {
            const float unit = z_up ? 0x1p-64f : 1.0f;
            return complex64_t(a / abs_c * unit, b / abs_d * unit);
        }
        const float rat = d / c;
        den = c + d * rat;
        re = a + b * rat;
        im = b - a * rat;
    } else {
        const float rat = c / d;
        den = d + c * rat;
        re = a * rat + b;
        im = b * rat - a;
    }
    // Infinite exactly when the reciprocal of the unscaled denominator overflows.
    float scl = (w_up ? 0x1p64f : 1.0f) / den;
    if (z_up && !isinf(scl)) {
        // Whichever order neither overflows nor leaves the factor subnormal.
        if (metal::fabs(scl) >= 0x1p-62f)
            scl *= 0x1p-64f;
        else
            return complex64_t(re * scl * 0x1p-64f, im * scl * 0x1p-64f);
    }
    return complex64_t(re * scl, im * scl);
}

inline complex64_t lucid_complex_div(complex64_t z, complex64_t w) {
    const float a = z.real;
    const float b = z.imag;
    const float c = w.real;
    const float d = w.imag;
    const bool z_up = lucid_needs_up(a, b);
    const bool w_up = lucid_needs_up(c, d);
    if (z_up || w_up)
        return lucid_complex_div_scaled(a, b, c, d, z_up, w_up);
    const float abs_c = c < 0.0f ? -c : c;
    const float abs_d = d < 0.0f ? -d : d;
    if (abs_c >= abs_d) {
        if (abs_c == 0.0f && abs_d == 0.0f)
            return complex64_t(a / abs_c, b / abs_d);
        const float rat = d / c;
        const float scl = 1.0f / (c + d * rat);
        return complex64_t((a + b * rat) * scl, (b - a * rat) * scl);
    }
    const float rat = c / d;
    const float scl = 1.0f / (d + c * rat);
    return complex64_t((a * rat + b) * scl, (b * rat - a) * scl);
}

// Finite parts, not both zero, with ``x^2 + y^2`` neither overflowing nor
// underflowing (a NaN fails the comparisons).
inline bool lucid_cdiv_in_range(float ax, float ay) {
    return ax < 1.0e15f && ay < 1.0e15f && (ax > 1.0e-15f || ay > 1.0e-15f);
}

// ``|x + y j|``: the square root of the sum in that range, the larger part times
// ``sqrt(1 + (smaller / larger)^2)`` elsewhere.
inline float lucid_cdiv_hypot(float x, float y) {
    const float ax = metal::fabs(x);
    const float ay = metal::fabs(y);
    if (lucid_cdiv_in_range(ax, ay))
        return metal::precise::sqrt(ax * ax + ay * ay);
    if (isinf(ax) || isinf(ay))
        return as_type<float>(0x7f800000u);
    if (isnan(ax) || isnan(ay))
        return as_type<float>(0x7fc00000u);
    const float hi = metal::fmax(ax, ay);
    if (hi == 0.0f)
        return 0.0f;
    const float q = metal::fmin(ax, ay) / hi;
    return hi * metal::precise::sqrt(1.0f + q * q);
}

// ``sqrt(re + im j)`` for finite ``re`` and ``im`` that are not both zero, given
// ``r = |z|``.
inline complex64_t lucid_csqrt_finite(float re, float im, float r) {
    if (re >= 0.0f) {
        const float t = metal::precise::sqrt(0.5f * r + 0.5f * re);
        return complex64_t(t, im / (2.0f * t));
    }
    const float t = metal::precise::sqrt(0.5f * r - 0.5f * re);
    return complex64_t(metal::fabs(im) / (2.0f * t), metal::copysign(t, im));
}

inline complex64_t lucid_complex_sqrt(complex64_t z) {
    const float re = z.real;
    const float im = z.imag;
    if (lucid_needs_up(re, im)) {
        // sqrt(z 2^64) = sqrt(z) 2^32.
        const float x = lucid_up(re);
        const float y = lucid_up(im);
        const complex64_t s = lucid_csqrt_finite(x, y, lucid_cdiv_hypot(x, y));
        return complex64_t(s.real * 0x1p-32f, s.imag * 0x1p-32f);
    }
    if (lucid_cdiv_in_range(metal::fabs(re), metal::fabs(im)))
        return lucid_csqrt_finite(re, im, lucid_cdiv_hypot(re, im));
    if (isinf(im))
        return complex64_t(as_type<float>(0x7f800000u), im);
    if (isinf(re)) {
        if (re > 0.0f)
            return complex64_t(re, isnan(im) ? im : metal::copysign(0.0f, im));
        return complex64_t(isnan(im) ? im : 0.0f, metal::copysign(re, im));
    }
    if (re == 0.0f && im == 0.0f)
        return complex64_t(0.0f, im);
    return lucid_csqrt_finite(re, im, lucid_cdiv_hypot(re, im));
}

inline complex64_t lucid_complex_rsqrt(complex64_t z) {
    // For a finite operand with a non-zero imaginary part and |z|^2 in range,
    // 1 / sqrt(z) = conj(sqrt(z)) / |z| (|sqrt(z)|^2 = |z|): one division where the
    // quotient below takes three.  A zero imaginary part is left to the quotient,
    // which signs the zero of a real part that is 0.  Every other operand takes the
    // quotient too.
    if (z.imag != 0.0f && lucid_cdiv_in_range(metal::fabs(z.real), metal::fabs(z.imag))) {
        const float r = lucid_cdiv_hypot(z.real, z.imag);
        const complex64_t s = lucid_csqrt_finite(z.real, z.imag, r);
        const float inv = 1.0f / r;
        return complex64_t(s.real * inv, -s.imag * inv);
    }
    return lucid_complex_div(complex64_t(1.0f, 0.0f), lucid_complex_sqrt(z));
}

inline complex64_t lucid_complex_unary(complex64_t z, int op) {
    if (op == 0)
        return lucid_complex_div(complex64_t(1.0f, 0.0f), z);
    if (op == 1)
        return lucid_complex_sqrt(z);
    return lucid_complex_rsqrt(z);
}
)";

inline const char* header_src() {
    return kQuotientSrc;
}

inline mx::fast::CustomKernelFunction make_divide_kernel(const char* name, bool strided) {
    const std::string body = "out[elem] = lucid_complex_div(av, bv);";
    return mx::fast::metal_kernel(name, {"a", "b"}, {"out"}, binary_kernel_load_src(strided) + body,
                                  header_src(),
                                  /*ensure_row_contiguous=*/!strided,
                                  /*atomic_outputs=*/false, mx::CompileOptions{});
}

inline const mx::fast::CustomKernelFunction& divide_kernel(bool strided) {
    static const auto k_contig = make_divide_kernel("lucid_cdiv_c", false);
    static const auto k_strided = make_divide_kernel("lucid_cdiv_s", true);
    return strided ? k_strided : k_contig;
}

inline mx::fast::CustomKernelFunction make_unary_kernel() {
    const std::string body = R"(
        out[elem] = lucid_complex_unary(a[elem], Op);
    )";
    return mx::fast::metal_kernel("lucid_cunary", {"a"}, {"out"},
                                  std::string(unary_elem_index_src()) + body, header_src(),
                                  /*ensure_row_contiguous=*/true,
                                  /*atomic_outputs=*/false, mx::CompileOptions{});
}

inline const mx::fast::CustomKernelFunction& unary_kernel() {
    static const auto k = make_unary_kernel();
    return k;
}

inline mx::array as_complex64(const mx::array& x) {
    return x.dtype() == mx::complex64 ? x : mx::astype(x, mx::complex64);
}

// A 0-d operand reads as one element; the kernel's index guard needs a shape.
inline mx::array as_1d_if_scalar(const mx::array& x) {
    return x.ndim() == 0 ? mx::reshape(x, {1}) : x;
}

inline mx::array divide(const mx::array& a_in, const mx::array& b_in) {
    const mx::array a0 = as_complex64(a_in);
    const mx::array b0 = as_complex64(b_in);
    const mx::Shape out_shape =
        (a0.shape() == b0.shape()) ? a0.shape() : mx::broadcast_shapes(a0.shape(), b0.shape());
    std::size_t n = 1;
    for (const auto extent : out_shape)
        n *= static_cast<std::size_t>(extent);
    if (n == 0)
        return mx::zeros(out_shape, mx::complex64);
    const mx::Shape k_shape = out_shape.empty() ? mx::Shape{1} : out_shape;
    const auto launch = metal_launch_1d(n);
    const bool a_flat = a0.shape() == out_shape || a0.size() == 1;
    const bool b_flat = b0.shape() == out_shape || b0.size() == 1;
    if (a_flat && b_flat) {
        auto outs = divide_kernel(false)(
            {as_1d_if_scalar(a0), as_1d_if_scalar(b0)}, {k_shape}, {mx::complex64}, launch.grid,
            launch.threadgroup,
            {{"T", mx::complex64}, {"AScalar", a0.size() == 1}, {"BScalar", b0.size() == 1}},
            std::nullopt, false, {});
        return out_shape.empty() ? mx::reshape(outs[0], out_shape) : outs[0];
    }
    auto outs =
        divide_kernel(true)({mx::broadcast_to(a0, out_shape), mx::broadcast_to(b0, out_shape)},
                            {out_shape}, {mx::complex64}, launch.grid, launch.threadgroup,
                            {{"T", mx::complex64}}, std::nullopt, false, {});
    return outs[0];
}

inline mx::array unary(UnaryOp op, const mx::array& x_in) {
    const mx::array x = as_complex64(x_in);
    if (x.size() == 0)
        return mx::zeros(x.shape(), mx::complex64);
    const auto launch = metal_launch_1d(x.size());
    auto outs = unary_kernel()({as_1d_if_scalar(x)}, {x.ndim() == 0 ? mx::Shape{1} : x.shape()},
                               {mx::complex64}, launch.grid, launch.threadgroup,
                               {{"Op", static_cast<int>(op)}}, std::nullopt, false, {});
    return x.ndim() == 0 ? mx::reshape(outs[0], x.shape()) : outs[0];
}

}  // namespace gpu_complex_div_detail

// ``a / b``: ``mx::divide`` for every dtype but complex64, whose quotient is the
// reference's (broadcast, any strides).
inline ::mlx::core::array gpu_divide(const ::mlx::core::array& a, const ::mlx::core::array& b) {
    if (a.dtype() == ::mlx::core::complex64 || b.dtype() == ::mlx::core::complex64)
        return gpu_complex_div_detail::divide(a, b);
    return ::mlx::core::divide(a, b);
}

// ``1 / x``.
inline ::mlx::core::array gpu_reciprocal(const ::mlx::core::array& x) {
    if (x.dtype() == ::mlx::core::complex64)
        return gpu_complex_div_detail::unary(gpu_complex_div_detail::UnaryOp::Reciprocal, x);
    return ::mlx::core::reciprocal(x);
}

// ``sqrt(x)``.
inline ::mlx::core::array gpu_sqrt(const ::mlx::core::array& x) {
    if (x.dtype() == ::mlx::core::complex64)
        return gpu_complex_div_detail::unary(gpu_complex_div_detail::UnaryOp::Sqrt, x);
    return ::mlx::core::sqrt(x);
}

// ``1 / sqrt(x)``.
inline ::mlx::core::array gpu_rsqrt(const ::mlx::core::array& x) {
    if (x.dtype() == ::mlx::core::complex64)
        return gpu_complex_div_detail::unary(gpu_complex_div_detail::UnaryOp::Rsqrt, x);
    return ::mlx::core::rsqrt(x);
}

}  // namespace lucid::backend
