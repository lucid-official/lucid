// lucid/_C/core/UniformBins.h
//
// Uniform histogram bins: where each edge lies and which bin holds a value.
// Header-only and free of engine types, so the histogram kernels of both the
// CPU backend and the histogram ops share one rule.  ``T`` is the dtype the
// edges are returned in: every operation below is done in it.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lucid {
namespace uniform_bins {

// Edge ``i`` of ``bins + 1``, rounded as the reference's ``linspace`` rounds
// it: the lower half counts up from ``lo`` and the upper half down from
// ``hi``, each edge with one rounding.  ``lo + i * step`` in two roundings put
// 0.5000000000000001 between 0.2 and 0.8.
template <typename T>
T edge(T lo, T hi, std::int64_t bins, std::int64_t i) {
    const T step = (hi - lo) / static_cast<T>(bins);
    if (i < (bins + 1) / 2)
        return std::fma(step, static_cast<T>(i), lo);
    return std::fma(-step, static_cast<T>(bins - i), hi);
}

// The bin ``(v - lo) * bins / (hi - lo)`` names, held inside ``[0, bins)``,
// for a ``v`` in ``[lo, hi]``.  This alone is ``histc``'s rule: it has no
// edges.  ``round`` is applied after every operation, for a dtype narrower
// than ``T`` that the reference computes in.  A position that is not a number
// (a span that overflows or rounds to nothing) falls in the first bin.
template <typename T, typename Round>
std::int64_t position(T v, T lo, T hi, std::int64_t bins, Round round) {
    const T scaled = round(round(v - lo) * round(static_cast<T>(bins)));
    const T pos = round(scaled / round(hi - lo));
    if (!(pos >= T(0)))
        return 0;
    if (pos >= static_cast<T>(bins))
        return bins - 1;
    const auto bin = static_cast<std::int64_t>(pos);
    return bin < bins ? bin : bins - 1;
}

// ``lo <= v <= hi``; false for a NaN.
template <typename T>
bool holds(T v, T lo, T hi) {
    return v >= lo && v <= hi;
}

// One axis' edges, made once, and the bin of each value among them: the
// position rounds, so a value on an edge can land one bin off, and the edges
// either side decide.  The last bin holds its right edge.
template <typename T>
class Axis {
public:
    Axis(T lo, T hi, std::int64_t bins)
        : scale_{static_cast<T>(bins) / (hi - lo)}, edges_(static_cast<std::size_t>(bins) + 1) {
        for (std::int64_t i = 0; i <= bins; ++i)
            edges_[static_cast<std::size_t>(i)] = edge(lo, hi, bins, i);
    }

    const std::vector<T>& edges() const { return edges_; }

    bool holds(T v) const { return uniform_bins::holds(v, edges_.front(), edges_.back()); }

    // For a ``v`` the axis holds.  Written without branches: which side of an
    // edge a sample falls is unpredictable.
    std::int64_t place(T v) const {
        const T* e = edges_.data();
        const auto last = static_cast<std::int64_t>(edges_.size()) - 2;
        const T pos = (v - e[0]) * scale_;
        // Clamped as a number: a NaN position takes the first bin.
        const auto bin =
            static_cast<std::int64_t>(std::fmin(std::fmax(pos, T(0)), static_cast<T>(last)));
        const std::int64_t down = static_cast<std::int64_t>(v < e[bin]) & (bin > 0);
        const std::int64_t up = static_cast<std::int64_t>(v >= e[bin + 1]) & (bin < last);
        return bin - down + up;
    }

private:
    T scale_;
    std::vector<T> edges_;
};

}  // namespace uniform_bins
}  // namespace lucid
