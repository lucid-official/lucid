// lucid/_C/core/WrappingArith.h
//
// Two's-complement arithmetic on the signed integer dtypes, defined at every operand.
//
// An integer tensor wraps modulo 2^N at its width: ``int32`` ``INT_MAX + 1`` is ``INT_MIN``,
// as the reference framework answers and as Metal does.  In C++ only the *unsigned* types do
// that.  A signed ``+``, ``-``, ``*`` or unary ``-`` whose result leaves the range is
// undefined behaviour, and so are ``INT_MIN / -1`` and ``std::abs(INT_MIN)``.  The value a
// kernel returned for them was right only by the accident of the instruction the compiler
// chose, and UBSan, which the nightly native job runs, stops the process at the first one:
// ``vadd_i32`` on an integer ``addmm`` (LCD-1123).
//
// One rule, kept here once.  The operation runs in the unsigned type of the operand's width
// and the result is converted back, which is the modular conversion since C++20
// ([conv.integral]).  Every integer kernel that can leave the range of its dtype calls these
// instead of the operator.  Float and complex kernels keep theirs: a float overflow is an
// infinity, not undefined behaviour.
//
// The unsigned word is never narrower than ``unsigned int``.  ``uint8_t`` and ``uint16_t``
// promote to *signed* ``int`` in an expression, and ``65535 * 65535`` overflows that, so the
// word of an ``int8`` or ``int16`` operand is a 32-bit one and the result is cut to the
// operand's width at the end.  The low N bits of a sum, difference or product depend only on
// the low N bits of its terms, so the cut is exact.
//
// The ``Wrapping*`` function objects are for kernels that are generic over the element type
// (a scan, a scatter): they wrap a signed integer and apply the plain operator to anything
// else, as ``std::plus`` would.
#pragma once

#include <concepts>
#include <type_traits>

namespace lucid {

// The unsigned type the arithmetic of a ``T`` runs in: ``T``'s own width, and at least
// ``unsigned int`` so that no operand promotes to a signed type.  Kernels that keep their own
// loop because the compiler vectorises it as a plain unsigned reduction (the integer GEMM dot
// product) take their accumulator type from here rather than spelling the rule a second time.
template <std::signed_integral T>
using UnsignedWord = std::common_type_t<std::make_unsigned_t<T>, unsigned int>;

// ``a + b`` modulo 2^N.
template <std::signed_integral T>
[[nodiscard]] constexpr T wrapping_add(T a, T b) noexcept {
    using W = UnsignedWord<T>;
    return static_cast<T>(static_cast<W>(a) + static_cast<W>(b));
}

// ``a - b`` modulo 2^N.
template <std::signed_integral T>
[[nodiscard]] constexpr T wrapping_sub(T a, T b) noexcept {
    using W = UnsignedWord<T>;
    return static_cast<T>(static_cast<W>(a) - static_cast<W>(b));
}

// ``a * b`` modulo 2^N.
template <std::signed_integral T>
[[nodiscard]] constexpr T wrapping_mul(T a, T b) noexcept {
    using W = UnsignedWord<T>;
    return static_cast<T>(static_cast<W>(a) * static_cast<W>(b));
}

// ``-a`` modulo 2^N: ``-INT_MIN`` is ``INT_MIN``.
template <std::signed_integral T>
[[nodiscard]] constexpr T wrapping_neg(T a) noexcept {
    using W = UnsignedWord<T>;
    return static_cast<T>(W{0} - static_cast<W>(a));
}

// ``|a|`` modulo 2^N: ``abs(INT_MIN)`` is ``INT_MIN``, as in the reference framework.
template <std::signed_integral T>
[[nodiscard]] constexpr T wrapping_abs(T a) noexcept {
    return a < 0 ? wrapping_neg(a) : a;
}

// ``a / b`` truncated toward zero, ``INT_MIN / -1`` wrapping to ``INT_MIN``.
//
// A zero divisor answers 0, which is what Apple Silicon's ``SDIV`` gives and what the kernels
// returned before this helper; the op layer refuses a zero divisor before any kernel runs
// where the reference does (``ops/bfunc/Floordiv.cpp``).
template <std::signed_integral T>
[[nodiscard]] constexpr T wrapping_div(T a, T b) noexcept {
    if (b == 0)
        return T{0};
    if (b == T{-1})
        return wrapping_neg(a);
    return static_cast<T>(a / b);
}

// ``a + b`` for a signed integer wrapped, for any other arithmetic type the plain ``+``.
struct WrappingPlus {
    template <typename T>
    [[nodiscard]] constexpr T operator()(const T& a, const T& b) const {
        if constexpr (std::signed_integral<T>)
            return wrapping_add(a, b);
        else
            return a + b;
    }
};

// ``a * b``, as ``WrappingPlus``.
struct WrappingMultiplies {
    template <typename T>
    [[nodiscard]] constexpr T operator()(const T& a, const T& b) const {
        if constexpr (std::signed_integral<T>)
            return wrapping_mul(a, b);
        else
            return a * b;
    }
};

}  // namespace lucid
