// lucid/_C/core/PixelCentres.h
//
// The normalised coordinates of the pixels along one axis of a 2-D
// ``affine_grid``: the one owner of that rule, read by both backends (forward
// and backward) and by the compiled constant.  The volumetric grid is a
// Python composite and states the same quotient on the host
// (``nn/functional/_grid_sampling.py``, ``_base_axis``).
//
// Pixel ``i`` of ``n`` sits at ``(2i + 1 - n) / d``, with ``d = n - 1`` when the
// corner pixels are at -1 and +1 (``align_corners``) and ``d = n`` otherwise.
// Numerator and denominator are exact, so each coordinate is the exact one
// rounded once (also after a second rounding to a half dtype).  A single pixel
// sits at 0.
//
// The reference scales a ``linspace`` instead, which is never closer and often
// one ulp or more away, so it is not followed.

#pragma once

#include <cstdint>

namespace lucid {
namespace pixel_centres {

template <typename T>
T coordinate(std::int64_t i, std::int64_t n, bool align_corners) {
    if (n <= 1)
        return T{0};
    return static_cast<T>(2 * i + 1 - n) / static_cast<T>(align_corners ? n - 1 : n);
}

}  // namespace pixel_centres
}  // namespace lucid
