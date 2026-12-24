// lucid/_C/core/Arange.h
//
// The elements of ``arange``, rounded as the reference's single-threaded loop
// rounds them.  The one owner of that rule: the ``arange`` op and the compiled
// constant both read it from here.
//
// The reference writes blocks of two SIMD vectors and the rest one at a time.
// In a block the first element of each vector is computed as ``start + i *
// step`` and the others step on from it, in the vector's own precision, so an
// element can differ in its last bit from ``start + i * step``:
//
//   dtype      block  start and step read in  vector lane ``k`` from ``base``
//   float32       8   double                  fused, step in float32
//   float64       4   double                  fused
//   float16      16   float32                 one rounding, step in float16
//   bfloat16     16   float32                 product and sum each rounded
//   integers      -   int64 (truncated)       exact, wrapped to the dtype
//
// An element past the last whole block is one fused ``start + i * step``.
// (With several threads the reference cuts a long sequence elsewhere and so
// gives other last bits; this is the single-threaded answer.)

#pragma once

#include <cmath>
#include <cstdint>

#include "Dtype.h"
#include "Half.h"
#include "Linspace.h"

namespace lucid {
namespace arange_rule {

// The number of elements of an int64 sequence, which the reference counts in
// integers from the truncated arguments.  0 when ``step`` points away from
// ``stop``; ``step`` is not 0.
inline std::uint64_t integer_count(std::int64_t start, std::int64_t stop, std::int64_t step) {
    const bool up = step > 0;
    if (up ? stop <= start : stop >= start)
        return 0;
    const auto u = [](std::int64_t v) { return static_cast<std::uint64_t>(v); };
    const std::uint64_t span = up ? u(stop) - u(start) : u(start) - u(stop);
    const std::uint64_t stride = up ? u(step) : 0 - u(step);
    return (span - 1) / stride + 1;
}

// Calls ``lane(base_index, k)`` for the elements of the whole blocks and
// ``tail(i)`` for the rest, writing either into ``out``.
template <typename Out, typename Lane, typename Tail>
void blocks(std::int64_t block, std::int64_t n, Out* out, Lane lane, Tail tail) {
    const std::int64_t width = block / 2;
    const std::int64_t whole = n - n % block;
    for (std::int64_t i = 0; i < whole; ++i)
        out[i] = static_cast<Out>(lane(i - i % width, i % width));
    for (std::int64_t i = whole; i < n; ++i)
        out[i] = static_cast<Out>(tail(i));
}

// The two half dtypes, which read ``start`` and ``step`` as float32.  ``round``
// takes a float32 to the nearest value of the half dtype.
template <typename Out, typename Round, typename Lane>
void fill_half(float start, float step, std::int64_t n, Out* out, Round round, Lane lane) {
    const auto whole_point = [&](std::int64_t i) {
        return round(std::fma(static_cast<float>(i), step, start));
    };
    const float lane_step = round(step);
    blocks(
        16, n, out,
        [&](std::int64_t b, std::int64_t k) {
            return lane(whole_point(b), static_cast<float>(k), lane_step);
        },
        whole_point);
}

// Writes the ``n`` elements of a ``dt`` sequence from ``start`` by ``step``
// into ``out``.  ``Out`` must hold every value of ``dt`` (an integer wraps
// into a narrower one, as the reference's does).
template <typename Out>
void fill(Dtype dt, double start, double step, std::int64_t n, Out* out) {
    const auto f16 = [](float v) {
        return backend::detail::half_bits_to_float(backend::detail::float_to_half_bits(v));
    };
    const auto bf16 = [](float v) {
        return backend::detail::bfloat16_bits_to_float(backend::detail::float_to_bfloat16_bits(v));
    };
    switch (dt) {
    case Dtype::F32: {
        const auto whole_point = [&](std::int64_t i) {
            return static_cast<float>(std::fma(static_cast<double>(i), step, start));
        };
        const float lane_step = static_cast<float>(step);
        blocks(
            8, n, out,
            [&](std::int64_t b, std::int64_t k) {
                return std::fma(static_cast<float>(k), lane_step, whole_point(b));
            },
            whole_point);
        break;
    }
    case Dtype::F64: {
        const auto whole_point = [&](std::int64_t i) {
            return std::fma(static_cast<double>(i), step, start);
        };
        blocks(
            4, n, out,
            [&](std::int64_t b, std::int64_t k) {
                return std::fma(static_cast<double>(k), step, whole_point(b));
            },
            whole_point);
        break;
    }
    case Dtype::F16:
        fill_half(static_cast<float>(start), static_cast<float>(step), n, out, f16,
                  [&](float base, float k, float s) { return f16(std::fma(k, s, base)); });
        break;
    case Dtype::BF16:
        fill_half(static_cast<float>(start), static_cast<float>(step), n, out, bf16,
                  [&](float base, float k, float s) {
// The compiler would otherwise fuse the multiply into the add.
#pragma clang fp contract(off)
                      return bf16(base + bf16(k * s));
                  });
        break;
    default: {
        // An element is the int64 value wrapped to ``dt``, also when ``Out``
        // is wider than ``dt``.
        const auto wrap = [dt](std::int64_t v) -> std::int64_t {
            if (dt == Dtype::I8)
                return static_cast<std::int8_t>(v);
            if (dt == Dtype::I16)
                return static_cast<std::int16_t>(v);
            if (dt == Dtype::I32)
                return static_cast<std::int32_t>(v);
            return v;
        };
        const auto first = static_cast<std::uint64_t>(linear_space::saturating_int64(start));
        const auto stride = static_cast<std::uint64_t>(linear_space::saturating_int64(step));
        for (std::int64_t i = 0; i < n; ++i)
            out[i] = static_cast<Out>(
                wrap(static_cast<std::int64_t>(first + static_cast<std::uint64_t>(i) * stride)));
        break;
    }
    }
}

}  // namespace arange_rule
}  // namespace lucid
