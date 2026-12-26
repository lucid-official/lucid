// lucid/_C/backend/SamplePositions.h
//
// Where each output sample of ``interpolate`` reads the input, for both
// streams.
//
// The CPU kernel divided exactly (``d * in / out``) and the Metal kernel
// multiplied by ``in / out`` in float32; on a long axis the two picked
// different samples (1137 axis pairs between 1000 and 9000 long, LCD-403).
// The Metal linear kernels also built their coordinates in the input's
// dtype, so a bfloat16 resize read neighbours a whole sample away.  Now one
// header decides every position, and both backends ask it.
//
// Nearest follows the reference: it computes a position in its accumulation
// type ``R`` (``double`` for a float64 tensor, ``float`` for float32,
// float16 and bfloat16) and floors it in ``float`` whatever ``R`` is.  Which
// sample is copied is a discrete choice, so it is matched.
//
// A linear tap does not follow it.  The reference rounds the step
// ``in / out``, rounds again placing the centre, and subtracts the sample
// index from that rounded position, so on a long axis its weight carries the
// error of the whole position.  Here the position is a ratio of integers,
// the sample index is its exact floor, and each of the two weights is rounded
// once (LCD-1177).  Against exact arithmetic, float32, mean / max ulp of a
// resized value: 7 -> 13 half-pixel 7x7 2.3 / 481 before, 0.49 / 2.7 now;
// 9000 -> 9001 about 1270 / 3e5 before, 0.35 / 1.5 now.
//
// Only sizes reach the resize positions: a scale factor that maps
// differently from ``in / out`` never reaches the engine kernels
// (``lucid/nn/functional/_interpolate.py``).  ``index_of`` turns any float
// position into an index, for ``grid_sample`` too.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace lucid::backend::resample {

// A whole-numbered sample position ``v`` (already floored or rounded) as an
// index, whatever ``v`` is.  NaN reads as 0 and a position past the int64
// range saturates at its end — the reference reads its float positions
// this way, and so lands a NaN coordinate on sample 0.  Casting an infinite
// or out-of-range float is undefined behaviour, and the CPU grid_sample
// went on to add 1 to the saturated int: ``grid_sample`` at x = inf or
// 1e10 died with SIGBUS (LCD-420).  Callers compare the index with the
// extent before it addresses anything, and step to a neighbour with
// ``next_index``.
template <class T>
std::int64_t index_of(T v) {
    constexpr T limit = static_cast<T>(9.223372036854775808e18);  // 2^63
    if (std::isnan(v))
        return 0;
    if (v >= limit)
        return std::numeric_limits<std::int64_t>::max();
    if (v < -limit)
        return std::numeric_limits<std::int64_t>::min();
    return static_cast<std::int64_t>(v);
}

// The index after ``i``, or ``i`` itself at the top of the range: a
// saturated position stays out of range instead of wrapping back into it.
inline std::int64_t next_index(std::int64_t i) {
    return i < std::numeric_limits<std::int64_t>::max() ? i + 1 : i;
}

// d(position) / d(grid coordinate): ``(size - 1) / 2`` with aligned corners,
// ``size / 2`` without.  Halving the extent before multiplying by ``g + 1``
// matches the 4-D reference kernel and avoids overflowing ``(g + 1) * size``
// when ``|g| * size`` exceeds ``float_max``.
template <class T>
T unnormalize_slope(std::int64_t size, bool align_corners) {
    return static_cast<T>(align_corners ? size - 1 : size) * static_cast<T>(0.5);
}

// A normalised grid coordinate as a position in an axis of ``size`` samples.
template <class T>
T unnormalize(T g, std::int64_t size, bool align_corners) {
    const T scaled = (g + T{1}) * unnormalize_slope<T>(size, align_corners);
    return align_corners ? scaled : scaled - static_cast<T>(0.5);
}

// The input sample output ``dst`` copies under nearest.
template <class R>
std::int64_t nearest_source(std::int64_t dst, std::int64_t in, std::int64_t out) {
    const R scale = static_cast<R>(in) / static_cast<R>(out);
    const R position = scale * static_cast<R>(dst);
    return std::min(index_of(std::floor(static_cast<float>(position))), in - 1);
}

// Output sample ``d`` blends ``lo`` and ``hi`` as ``keep * x[lo] + frac *
// x[hi]``, with ``keep = 1 - frac`` taken before rounding.  ``hi`` is ``lo``
// on the last sample.
template <class R>
struct LinearTap {
    std::int64_t lo;
    std::int64_t hi;
    R keep;
    R frac;
};

// The tap of output ``dst``.  Half-pixel centres unless the corners are
// aligned, and a centre left of the first sample is clamped onto it.  An
// axis that keeps its length copies.
//
// The position is ``num / den`` in integers: ``dst * (in - 1) / (out - 1)``
// with aligned corners, ``((2 * dst + 1) * in - out) / (2 * out)`` without.
// A weight is divided in double and then cast, which for a quotient equals
// one rounding to ``R``.
template <class R>
LinearTap<R> linear_tap(std::int64_t dst, std::int64_t in, std::int64_t out, bool align_corners) {
    if (in == out)
        return {dst, dst, R{1}, R{0}};
    std::int64_t num = 0;
    std::int64_t den = 1;
    if (!align_corners) {
        num = std::max<std::int64_t>((2 * dst + 1) * in - out, 0);
        den = 2 * out;
    } else if (out > 1) {
        num = dst * (in - 1);
        den = out - 1;
    }
    const std::int64_t lo = std::min(num / den, in - 1);
    const std::int64_t rest = std::min(num - lo * den, den);
    const auto part = [den](std::int64_t n) {
        return static_cast<R>(static_cast<double>(n) / static_cast<double>(den));
    };
    return {lo, lo < in - 1 ? lo + 1 : lo, part(den - rest), part(rest)};
}

// Every nearest source along an axis of ``in`` resampled to ``out``.
template <class R>
std::vector<std::int64_t> nearest_axis(std::int64_t in, std::int64_t out) {
    std::vector<std::int64_t> sources(static_cast<std::size_t>(out));
    for (std::int64_t d = 0; d < out; ++d)
        sources[static_cast<std::size_t>(d)] = nearest_source<R>(d, in, out);
    return sources;
}

// Every linear tap along an axis of ``in`` resampled to ``out``.
template <class R>
std::vector<LinearTap<R>> linear_axis(std::int64_t in, std::int64_t out, bool align_corners) {
    std::vector<LinearTap<R>> taps(static_cast<std::size_t>(out));
    for (std::int64_t d = 0; d < out; ++d)
        taps[static_cast<std::size_t>(d)] = linear_tap<R>(d, in, out, align_corners);
    return taps;
}

}  // namespace lucid::backend::resample
