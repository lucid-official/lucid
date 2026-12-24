// lucid/_C/core/Linspace.h
//
// The points of a linear sequence, rounded as the reference's ``linspace``
// rounds them.  The one owner of that rule: the ``linspace`` and ``logspace``
// ops, the compiled ``linspace`` constant and the histogram bin edges
// (``UniformBins.h``) all read it from here.
//
// A sequence of ``num`` points has ``num - 1`` intervals.  The step is taken
// in the dtype of the result, the lower half counts up from ``lo`` and the
// upper half down from ``hi`` (the middle point of an odd length counts from
// ``hi``), so both ends come out as given without being pinned.  How often a
// point is rounded depends on the dtype:
//
//   float32, float64     once (fused multiply-add)
//   float16, bfloat16    after every operation, the index included
//   complex64, complex128  after every operation, in the component's width
//   integers             ends truncated, a fused point in double, truncated

#pragma once

#include <cmath>
#include <cstdint>

#include "Dtype.h"
#include "Half.h"

namespace lucid {
namespace linear_space {

// Point ``i`` of ``intervals + 1`` from ``lo`` to ``hi``, rounded once.
// ``lo + i * step`` in two roundings put 0.5000000000000001 between 0.2 and
// 0.8.
template <typename T>
T point(T lo, T hi, std::int64_t intervals, std::int64_t i) {
    const T step = (hi - lo) / static_cast<T>(intervals);
    if (i < (intervals + 1) / 2)
        return std::fma(step, static_cast<T>(i), lo);
    return std::fma(-step, static_cast<T>(intervals - i), hi);
}

// The same point for a dtype that rounds after every operation.  ``round``
// takes a ``T`` to the nearest value of that dtype.
template <typename T, typename Round>
T rounded_point(T lo, T hi, std::int64_t intervals, std::int64_t i, Round round) {
// The compiler would otherwise fuse the multiply into the add.
#pragma clang fp contract(off)
    const T step = round(round(hi - lo) / round(static_cast<T>(intervals)));
    const bool lower = i < (intervals + 1) / 2;
    const T offset = round(step * round(static_cast<T>(lower ? i : intervals - i)));
    return round(lower ? lo + offset : hi - offset);
}

// Writes the ``num`` points of a ``dt`` sequence from ``start`` to ``stop``
// into ``out``.  ``Out`` must hold every value of ``dt``.  A single point is
// ``start``.  For an integer ``dt`` the caller refuses ends that ``dt``
// cannot hold, which have no conversion.
template <typename Out>
void fill(Dtype dt, double start, double stop, std::int64_t num, Out* out) {
    // ``value(lo, hi, i)`` is point ``i`` between the ends as ``dt`` holds them.
    const auto run = [&](auto convert, auto value) {
        const auto lo = convert(start);
        if (num == 1) {
            out[0] = static_cast<Out>(lo);
            return;
        }
        const auto hi = convert(stop);
        for (std::int64_t i = 0; i < num; ++i)
            out[i] = static_cast<Out>(value(lo, hi, i));
    };
    const std::int64_t intervals = num - 1;
    const auto fused = [&](auto lo, auto hi, std::int64_t i) {
        return point(lo, hi, intervals, i);
    };
    const auto each_rounded = [&](auto round) {
        return [&, round](auto lo, auto hi, std::int64_t i) {
            return rounded_point(lo, hi, intervals, i, round);
        };
    };
    const auto to_f32 = [](double v) { return static_cast<float>(v); };
    const auto to_f64 = [](double v) { return v; };
    const auto same = [](auto v) { return v; };
    const auto f16 = [](float v) {
        return backend::detail::half_bits_to_float(backend::detail::float_to_half_bits(v));
    };
    const auto bf16 = [](float v) {
        return backend::detail::bfloat16_bits_to_float(backend::detail::float_to_bfloat16_bits(v));
    };
    switch (dt) {
    case Dtype::F32:
        run(to_f32, fused);
        break;
    case Dtype::F64:
        run(to_f64, fused);
        break;
    case Dtype::F16:
        // Rounded from double in one step: through float32 first, an end just
        // past a half-way point rounds to the wrong neighbour.
        run([](double v) { return static_cast<float>(static_cast<__fp16>(v)); }, each_rounded(f16));
        break;
    case Dtype::BF16:
        run([&](double v) { return bf16(static_cast<float>(v)); }, each_rounded(bf16));
        break;
    case Dtype::C64:
        run(to_f32, each_rounded(same));
        break;
    case Dtype::C128:
        run(to_f64, each_rounded(same));
        break;
    default:
        run([](double v) { return std::trunc(v); },
            [&](double lo, double hi, std::int64_t i) {
                return static_cast<std::int64_t>(point(lo, hi, intervals, i));
            });
        break;
    }
}

}  // namespace linear_space
}  // namespace lucid
