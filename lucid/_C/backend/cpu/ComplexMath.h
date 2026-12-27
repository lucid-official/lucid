// lucid/_C/backend/cpu/ComplexMath.h
//
// Elementwise complex math that Accelerate has no vector entry for: vForce
// is real-only, and vDSP's complex routines are split-complex (separate real
// and imaginary arrays) while Lucid stores ``[re, im, re, im, ...]``.  Each
// function reads and writes the interleaved buffer as ``std::complex``, which
// the standard allows for an array of ``Scalar``, and has the signature
// ``CpuBackend::complex_binary`` takes, so a binary one plugs in beside
// ``vzmul_c64``.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>

#include "ComplexArith.h"
#include "Parallel.h"
#include "Vforce.h"

namespace lucid::backend::cpu {

// A 16-byte element — a complex128 — read as its bytes.  ``where`` and its
// gradient only copy elements, so they dispatch on element width, and no
// scalar type is 16 bytes wide.
struct Word128 {
    std::uint64_t lo;
    std::uint64_t hi;
};

// Elements of a complex log or power worth a core of their own.  They cost
// tens of nanoseconds an element (a real ``exp`` is ~5), so a quarter of the
// real transcendental grain is already past the cost of a dispatch.
inline constexpr std::size_t kComplexMathGrain = 4096;

// Elements per vForce call inside a parallel chunk of ``vzlog`` and ``vzsigmoid``: their tiles
// live on the stack (8 KiB of double each).
inline constexpr std::size_t kComplexLogTile = 1024;

// The principal logarithm over interleaved complex values:
// $\ln z = \ln |z| + i \arg z$.  The magnitude is ``std::abs`` (a hypot, so
// no intermediate $x^2 + y^2$ overflows or underflows; a magnitude past the
// type's maximum is still inf, as in ``std::log``) and the argument is
// ``std::arg``; the logarithm of the magnitudes, the transcendental part, is
// one vForce call per tile.  Near the unit circle, where the logarithm of the rounded
// magnitude keeps few digits, the real part is ``log1p(|z|^2 - 1) / 2`` (the Metal
// stream does the same, ``backend/gpu/ComplexLibm.h``).
template <typename Scalar>
void vzlog(const Scalar* in, Scalar* out, std::size_t n) {
    const auto* src = reinterpret_cast<const std::complex<Scalar>*>(in);
    auto* dst = reinterpret_cast<std::complex<Scalar>*>(out);
    parallel_for(n, kComplexMathGrain, [&](std::size_t lo, std::size_t hi) {
        Scalar magnitude[kComplexLogTile];
        for (std::size_t start = lo; start < hi; start += kComplexLogTile) {
            const std::size_t count = std::min(kComplexLogTile, hi - start);
            for (std::size_t i = 0; i < count; ++i)
                magnitude[i] = std::abs(src[start + i]);
            vlog(magnitude, magnitude, count);
            Scalar s[kComplexLogTile], near_one[kComplexLogTile];
            for (std::size_t i = 0; i < count; ++i) {
                const Scalar ax = std::abs(src[start + i].real());
                const Scalar ay = std::abs(src[start + i].imag());
                const Scalar m = std::max(ax, ay);
                const Scalar small = std::min(ax, ay);
                s[i] = (m - Scalar(1)) * (m + Scalar(1)) + small * small;
            }
            if constexpr (std::is_same_v<Scalar, float>)
                vlog1p_f32(s, near_one, count);
            else
                vlog1p_f64(s, near_one, count);
            // ``max`` and ``min`` drop a NaN part; the hypot's logarithm keeps it.
            for (std::size_t i = 0; i < count; ++i)
                if (std::abs(s[i]) < Scalar(0.5) && !std::isnan(magnitude[i]))
                    magnitude[i] = Scalar(0.5) * near_one[i];
            for (std::size_t i = 0; i < count; ++i)
                dst[start + i] = std::complex<Scalar>(magnitude[i], std::arg(src[start + i]));
        }
    });
}

// The principal square root, the reference's algorithm operation for operation (LCD-1163).
//
// ``std::sqrt`` of a ``std::complex`` is libc++'s ``polar(sqrt(|z|), arg(z) / 2)``: the half
// angle of ``-2 + 0j`` is the rounded ``pi / 2``, whose cosine is not zero, so the root of a
// negative real is ``1.07e-07 + 1.414j`` where the reference's is ``0 + 1.414j``, and every
// quotient by it (the gradient of ``sqrt``, ``rsqrt``) is off at an infinite upstream gradient.
// The reference's is the ``hypot`` form: with $h = |z|$, $t = \sqrt{(h \mp x) / 2}$ and the other
// lane $|y| / 2t$, the sign of the imaginary lane taken from $y$ (a negative real part), and the
// axes and the non-finite lanes (an infinite part wins over a NaN one; a NaN with no infinity is
// NaN in both lanes) answered before any arithmetic.  ``|y| * 0.5`` and ``y / t * 0.5`` are exact
// scalings, so the result is the reference's bit for bit (the grid of special values and 10^6
// random operands, both widths, ``test_complex_sqrt.cpp``).
template <typename T>
[[nodiscard]] inline std::complex<T> complex_sqrt(const std::complex<T>& z) noexcept {
    const T x = z.real();
    const T y = z.imag();
    constexpr T kInf = std::numeric_limits<T>::infinity();
    constexpr T kNan = std::numeric_limits<T>::quiet_NaN();
    if (std::isinf(x)) {
        if (std::isinf(y))
            return std::complex<T>(kInf, y);
        if (x > T(0))
            return std::complex<T>(x, std::isnan(y) ? y : std::copysign(T(0), y));
        return std::complex<T>(std::isnan(y) ? y : T(0), std::copysign(kInf, y));
    }
    if (std::isinf(y))
        return std::complex<T>(kInf, y);
    if (std::isnan(x) || std::isnan(y))
        return std::complex<T>(kNan, kNan);
    if (x == T(0)) {
        if (y == T(0))
            return std::complex<T>(T(0), y);
        const T root = std::sqrt(std::abs(y) * T(0.5));
        return std::complex<T>(root, std::copysign(root, y));
    }
    const T magnitude = std::hypot(x, y);
    if (x < T(0)) {
        const T t = std::sqrt((magnitude - x) * T(0.5));
        return std::complex<T>(std::abs(y / t) * T(0.5), std::copysign(t, y));
    }
    const T t = std::sqrt((x + magnitude) * T(0.5));
    return std::complex<T>(t, y / t * T(0.5));
}

// ``asin``, ``acos`` and ``atan`` at a finite operand (a NaN or infinite part is ``std::``'s,
// and the caller's), in Kahan's forms, because libc++'s ``log(z + sqrt(z^2 +- 1))`` cancels to zero over much of
// the plane (``acos(-1e4)`` in complex64 is ``-inf j``).  The Metal stream has the same three
// (``backend/gpu/ComplexLibm.h``).  Past ``1 / eps`` the leading term of the series is exact.
template <typename T>
inline constexpr T kArcLarge = T(1) / std::numeric_limits<T>::epsilon();

template <typename T>
[[nodiscard]] inline bool is_finite(const std::complex<T>& z) noexcept {
    return std::isfinite(z.real()) && std::isfinite(z.imag());
}

template <typename T>
[[nodiscard]] inline bool arc_is_large(T x, T y) noexcept {
    return std::max(std::abs(x), std::abs(y)) > kArcLarge<T>;
}

// ``log |2 z|`` without overflow.
template <typename T>
[[nodiscard]] inline T log_twice_abs(T x, T y) noexcept {
    // asinh(h) is log(2 h) to working precision at the sizes this is called for
    return std::asinh(std::hypot(x * T(0.5), y * T(0.5))) + std::numbers::ln2_v<T>;
}

template <typename T>
[[nodiscard]] inline std::complex<T> complex_asin(const std::complex<T>& z) noexcept {
    const T x = z.real();
    const T y = z.imag();
    if (arc_is_large(x, y))
        return {std::atan2(x, std::abs(y)), std::copysign(log_twice_abs(x, y), y)};
    const std::complex<T> a = complex_sqrt(std::complex<T>(T(1) - x, -y));
    const std::complex<T> b = complex_sqrt(std::complex<T>(T(1) + x, y));
    return {std::atan2(x, a.real() * b.real() - a.imag() * b.imag()),
            std::asinh(a.real() * b.imag() - a.imag() * b.real())};
}

template <typename T>
[[nodiscard]] inline std::complex<T> complex_acos(const std::complex<T>& z) noexcept {
    const T x = z.real();
    const T y = z.imag();
    if (arc_is_large(x, y))
        return {std::atan2(std::abs(y), x), std::copysign(log_twice_abs(x, y), -y)};
    const std::complex<T> a = complex_sqrt(std::complex<T>(T(1) - x, -y));
    const std::complex<T> b = complex_sqrt(std::complex<T>(T(1) + x, y));
    return {T(2) * std::atan2(a.real(), b.real()),
            std::asinh(b.real() * a.imag() - b.imag() * a.real())};
}

template <typename T>
[[nodiscard]] inline std::complex<T> complex_atanh(const std::complex<T>& z) noexcept {
    const T x = z.real();
    const T y = z.imag();
    const T ax = std::abs(x);
    const T half_pi = std::numbers::pi_v<T> / T(2);
    if (arc_is_large(x, y)) {
        const T big = std::max(ax, std::abs(y));
        const T rx = x / big;
        const T ry = y / big;
        return {rx / (rx * rx + ry * ry) / big, std::copysign(half_pi, y)};
    }
    const T gap = T(1) - ax;
    // At the poles 4 / y^2 overflows from |y| = sqrt(min) down, and 2 / |y| for
    // a subnormal y, so log(2 / |y|) is taken of y scaled by 1 / eps
    constexpr T kShift = T(std::numeric_limits<T>::digits - 1) * std::numbers::ln2_v<T>;
    const T re = gap == T(0) && std::abs(y) <= std::sqrt(std::numeric_limits<T>::min())
                     ? T(0.5) * (std::asinh(T(1) / (std::abs(y) * kArcLarge<T>)) + kShift)
                     : T(0.25) * std::log1p(T(4) * ax / (gap * gap + y * y));
    const T im = T(0.5) * std::atan2(T(2) * y, gap * (T(1) + ax) - y * y);
    return {std::copysign(re, x), im};
}

// ``atan(z) = -i atanh(i z)``.
template <typename T>
[[nodiscard]] inline std::complex<T> complex_atan(const std::complex<T>& z) noexcept {
    const std::complex<T> w = complex_atanh(std::complex<T>(-z.imag(), z.real()));
    return {w.imag(), -w.real()};
}

// ``tanh``, by the denominator ``sinh^2 x + cos^2 y`` at a finite operand: libc++'s
// ``cosh 2x + cos 2y`` cancels near a pole (complex64 ``tan(pi / 2)`` was ``-inf``).  The Metal
// stream has the same form (``backend/gpu/ComplexLibm.h``).  A NaN or infinite part, and the
// large ``|x|`` whose squares overflow and where nothing cancels, are ``std::``'s.
template <typename T>
[[nodiscard]] inline std::complex<T> complex_tanh(const std::complex<T>& z) noexcept {
    const T x = z.real();
    if (!is_finite(z) || std::abs(x) > T(20))
        return std::tanh(z);
    const T sine = std::sin(z.imag());
    const T cosine = std::cos(z.imag());
    const T sh = std::sinh(x);
    const T d = sh * sh + cosine * cosine;
    return {sh * std::cosh(x) / d, sine * cosine / d};
}

// ``tan(z) = -i tanh(i z)``.
template <typename T>
[[nodiscard]] inline std::complex<T> complex_tan(const std::complex<T>& z) noexcept {
    const std::complex<T> w = complex_tanh(std::complex<T>(-z.imag(), z.real()));
    return {w.imag(), -w.real()};
}

// ``out[i] = fn(in[i])`` over interleaved complex values, ``fn`` taking and returning a
// ``std::complex<Scalar>``.  This is the loop of every complex function that is a libm call on
// the element (``exp``, the trigonometric and hyperbolic families): vForce has no complex entry,
// and the reference's CPU kernels call the same ``std::`` functions, so the special-value answers
// agree (``sqrt`` is the exception, ``complex_sqrt`` above).  A function built on a product or a
// quotient must take ``complex_mul`` / ``complex_div`` (ComplexArith.h), not the operators.  Each
// element costs tens of nanoseconds, so a large run is split across cores like ``vzlog``.
template <typename Scalar, typename Fn>
void vz_apply(const Scalar* in, Scalar* out, std::size_t n, Fn fn) {
    const auto* src = reinterpret_cast<const std::complex<Scalar>*>(in);
    auto* dst = reinterpret_cast<std::complex<Scalar>*>(out);
    parallel_for(n, kComplexMathGrain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            dst[i] = fn(src[i]);
    });
}

// The logistic function $\sigma(z) = 1 / (1 + e^{-z})$ over interleaved complex values, written so
// the exponential it takes never exceeds 1 in modulus: $1 / (1 + w)$ with $w = e^{-z}$ for
// $\Re z \ge 0$, $w / (1 + w)$ with $w = e^{z}$ otherwise.  The first form alone is ``inf / inf``
// at a large negative real part.  $w$ is $e^{-|\Re z|} (\cos t + i \sin t)$, three vForce calls
// per tile.
template <typename Scalar>
void vzsigmoid(const Scalar* in, Scalar* out, std::size_t n) {
    const auto* src = reinterpret_cast<const std::complex<Scalar>*>(in);
    auto* dst = reinterpret_cast<std::complex<Scalar>*>(out);
    parallel_for(n, kComplexMathGrain, [&](std::size_t lo, std::size_t hi) {
        Scalar modulus[kComplexLogTile], angle[kComplexLogTile];
        Scalar cosine[kComplexLogTile], sine[kComplexLogTile];
        for (std::size_t start = lo; start < hi; start += kComplexLogTile) {
            const std::size_t count = std::min(kComplexLogTile, hi - start);
            for (std::size_t i = 0; i < count; ++i) {
                const bool left = src[start + i].real() < Scalar(0);
                modulus[i] = left ? src[start + i].real() : -src[start + i].real();
                angle[i] = left ? src[start + i].imag() : -src[start + i].imag();
            }
            vexp(modulus, modulus, count);
            vcos(angle, cosine, count);
            vsin(angle, sine, count);
            for (std::size_t i = 0; i < count; ++i) {
                const std::complex<Scalar> w(modulus[i] * cosine[i], modulus[i] * sine[i]);
                const bool left = src[start + i].real() < Scalar(0);
                dst[start + i] = complex_div(left ? w : std::complex<Scalar>(Scalar(1), Scalar(0)),
                                             std::complex<Scalar>(Scalar(1) + w.real(), w.imag()));
            }
        }
    });
}

// ``out[i] = std::pow(base[i], expo[i])`` over interleaved complex values.
// There is no vForce power for a complex base, and ``std::pow`` is the
// function the reference's CPU kernel calls, so the special cases agree with
// it: ``pow(0, 0)`` is NaN and ``pow(0, 1)`` is 0 in both.
template <typename Scalar>
void vzpow(const Scalar* base, const Scalar* expo, Scalar* out, std::size_t n) {
    const auto* bp = reinterpret_cast<const std::complex<Scalar>*>(base);
    const auto* ep = reinterpret_cast<const std::complex<Scalar>*>(expo);
    auto* dst = reinterpret_cast<std::complex<Scalar>*>(out);
    parallel_for(n, kComplexMathGrain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
            dst[i] = std::pow(bp[i], ep[i]);
    });
}

// ``out[i] = in[i] + scalar`` — a real scalar adds to the real part only, the
// imaginary part passes through.
template <typename Scalar>
void vzsadd(const Scalar* in, Scalar scalar, Scalar* out, std::size_t n) {
    const auto* src = reinterpret_cast<const std::complex<Scalar>*>(in);
    auto* dst = reinterpret_cast<std::complex<Scalar>*>(out);
    for (std::size_t i = 0; i < n; ++i)
        dst[i] = std::complex<Scalar>(src[i].real() + scalar, src[i].imag());
}

// ``out[i] = in[i] * (scalar + 0i)``: a real scalar times a complex element is a complex
// product, as ``tensor * 2.5`` is (so a lane that is infinite beside a NaN one gives NaN in both,
// where scaling each lane would keep it).  The backward formulas of ``sqrt``, ``rsqrt``,
// ``square`` and the trigonometric family reach it with a chain-rule constant.
template <typename Scalar>
void vzsmul(const Scalar* in, Scalar scalar, Scalar* out, std::size_t n) {
    const auto* src = reinterpret_cast<const std::complex<Scalar>*>(in);
    auto* dst = reinterpret_cast<std::complex<Scalar>*>(out);
    const std::complex<Scalar> factor(scalar, Scalar(0));
    for (std::size_t i = 0; i < n; ++i)
        dst[i] = complex_mul(src[i], factor);
}

}  // namespace lucid::backend::cpu
