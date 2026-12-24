// lucid/_C/core/Arange.h
//
// The elements of ``arange``.  The one owner of that rule: the ``arange`` op
// and the compiled constant both read it from here.
//
// A float element is ``start + i * step`` rounded once in double (a fused
// multiply-add) and then once to the dtype.  The reference's vector loop steps
// on from the first element of each SIMD vector in the vector's precision, so
// its last bits can differ; they depend on the vector width and, above 32768
// elements, on the thread count, and are further from the exact value, so
// they are not followed.
//
// An integer element is ``start + i * step`` of the int64-truncated arguments,
// wrapped to the dtype, as the reference computes it.

#pragma once

#include <cmath>
#include <cstdint>

#include <arm_neon.h>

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

// Writes the ``n`` elements of a ``dt`` sequence from ``start`` by ``step``
// into ``out``.  ``Out`` must hold every value of ``dt`` (an integer wraps
// into a narrower one, as the reference's does).
template <typename Out>
void fill(Dtype dt, double start, double step, std::int64_t n, Out* out) {
    // ``round`` takes the double element to the dtype.
    const auto floating = [&](auto round) {
        for (std::int64_t i = 0; i < n; ++i)
            out[i] = static_cast<Out>(round(std::fma(static_cast<double>(i), step, start)));
    };
    switch (dt) {
    case Dtype::F32:
        floating([](double v) { return static_cast<float>(v); });
        break;
    case Dtype::F64:
        floating([](double v) { return v; });
        break;
    case Dtype::F16:
        // One instruction from double, so one rounding.
        floating([](double v) { return static_cast<float>(static_cast<__fp16>(v)); });
        break;
    case Dtype::BF16:
        // Through float32 rounded to odd (``vcvtx``), which leaves the second
        // rounding giving what a single one would.
        floating([](double v) {
            return backend::detail::bfloat16_bits_to_float(
                backend::detail::float_to_bfloat16_bits(vcvtxd_f32_f64(v)));
        });
        break;
    default: {
        const auto first = static_cast<std::uint64_t>(linear_space::saturating_int64(start));
        const auto stride = static_cast<std::uint64_t>(linear_space::saturating_int64(step));
        // An element is the int64 value wrapped to ``dt``, also when ``Out``
        // is wider than ``dt``.  The width is chosen here, outside the loop,
        // so that the loop vectorises.
        const auto wrapped = [&]<typename Narrow>() {
            for (std::int64_t i = 0; i < n; ++i)
                out[i] = static_cast<Out>(static_cast<Narrow>(
                    static_cast<std::int64_t>(first + static_cast<std::uint64_t>(i) * stride)));
        };
        if (dt == Dtype::I8)
            wrapped.template operator()<std::int8_t>();
        else if (dt == Dtype::I16)
            wrapped.template operator()<std::int16_t>();
        else if (dt == Dtype::I32)
            wrapped.template operator()<std::int32_t>();
        else
            wrapped.template operator()<std::int64_t>();
        break;
    }
    }
}

}  // namespace arange_rule
}  // namespace lucid
