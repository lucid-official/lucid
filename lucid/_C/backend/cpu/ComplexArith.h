// lucid/_C/backend/cpu/ComplexArith.h
//
// The CPU stream's complex product and quotient, spelled once (LCD-1091).
//
// ``std::complex``'s ``operator*`` and ``operator/`` follow C99 Annex G: when the plain
// formula yields NaN in both lanes, they try to recover an infinity from the operands.  So
// ``(inf + inf j) * (inf + nan j)`` is ``inf + inf j``, and ``(-1) * (inf + nan j)`` is
// ``-inf + nan j``.  The reference framework and Metal evaluate the textbook formulas with no
// recovery and answer NaN in both lanes, which is where an infinity multiplied by a zero or a
// NaN ends up in every gradient that passes through such a product (the complex ``pow``
// gradient at a zero base was one).  One CPU, one Metal and one reference answer are better
// than three, so every CPU kernel that multiplies or divides complex values calls these two
// functions instead of the operators:
//
//   * ``complex_mul``: ``(a c - b d) + (a d + b c) j``, no recovery.
//   * ``complex_div``: the reference's quotient (the algorithm numpy uses): scale by the
//     larger of ``|c|`` and ``|d|``, with the divisor's own sign kept when it is a signed zero.
//
// Both are branch-free apart from ``complex_div``'s two-way scaling, so the element loops that
// call ``complex_mul`` vectorise (the libc++ operator had a NaN test and a recovery branch).
//
// Not covered, deliberately: ``cblas_cgemm`` / ``cblas_zgemm``.  Accelerate's GEMM is not the
// plain formula at operands that hold an infinity or a NaN (a lane the textbook formula leaves
// infinite can come back NaN), and rewriting a BLAS is not a cost worth paying for operands that
// are already non-finite.  The finite results agree; ``test_complex_special_values.py`` records
// the non-finite difference as a strict expected failure.

#pragma once

#include <complex>
#include <type_traits>

#include "../../core/WrappingArith.h"

namespace lucid::backend::cpu {

template <typename T>
inline constexpr bool is_std_complex_v = false;
template <typename T>
inline constexpr bool is_std_complex_v<std::complex<T>> = true;

// $z w$ by the plain formulas.
template <typename T>
[[nodiscard]] constexpr std::complex<T> complex_mul(const std::complex<T>& z,
                                                    const std::complex<T>& w) noexcept {
    const T a = z.real();
    const T b = z.imag();
    const T c = w.real();
    const T d = w.imag();
    return std::complex<T>(a * c - b * d, a * d + b * c);
}

// $z / w$, the reference's algorithm operation for operation.  ``|c|`` and ``|d|`` are taken
// with a comparison rather than ``std::abs`` so a ``-0`` divisor keeps its sign: ``1 / -0``
// is ``-inf``, and the reference's quotient by a zero is a pair of such divisions.
template <typename T>
[[nodiscard]] inline std::complex<T> complex_div(const std::complex<T>& z,
                                                 const std::complex<T>& w) noexcept {
    const T a = z.real();
    const T b = z.imag();
    const T c = w.real();
    const T d = w.imag();
    const T abs_c = c < T(0) ? -c : c;
    const T abs_d = d < T(0) ? -d : d;
    if (abs_c >= abs_d) {
        if (abs_c == T(0) && abs_d == T(0))
            return std::complex<T>(a / abs_c, b / abs_d);
        const T rat = d / c;
        const T scl = T(1) / (c + d * rat);
        return std::complex<T>((a + b * rat) * scl, (b - a * rat) * scl);
    }
    const T rat = c / d;
    const T scl = T(1) / (d + c * rat);
    return std::complex<T>((a * rat + b) * scl, (b * rat - a) * scl);
}

// ``a * b`` for a kernel that is generic over the element type (a scan, a scatter, a dot
// product): a signed integer wraps, a complex value takes ``complex_mul``, anything else the
// plain operator.
struct ElementMultiplies {
    template <typename T>
    [[nodiscard]] constexpr T operator()(const T& a, const T& b) const {
        if constexpr (is_std_complex_v<T>)
            return complex_mul(a, b);
        else
            return WrappingMultiplies{}(a, b);
    }

    // The first element of a running product, ``1 * x``: the reference starts every running
    // product from the identity, and for a complex ``x`` that differs from ``x`` where one lane
    // is infinite and the other is zero.  A real or integer ``1 * x`` is ``x``.
    template <typename T>
    [[nodiscard]] constexpr T first(const T& x) const {
        if constexpr (is_std_complex_v<T>)
            return complex_mul(T(1, 0), x);
        else
            return x;
    }
};

}  // namespace lucid::backend::cpu
