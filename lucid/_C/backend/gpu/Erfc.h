// lucid/_C/backend/gpu/Erfc.h
//
// erfc and its backward on the GPU stream (LCD-1209): the fit of
// ../ErfcFit.h times exp(-z^2), the exponent split into hi^2, exact because
// hi keeps 12 bits of z, and the rest.  ``metal_kernel`` sources are built
// with fast-math, so the exponential and the quotient are spelled
// ``metal::precise``, hi is cut with a bit mask the compiler cannot fold, and
// NaN is tested on the bits.

#pragma once

#include <cstdio>
#include <iterator>
#include <string>

#include "../ErfcFit.h"
#include "Erf.h"

namespace lucid {
namespace gpu {

namespace erfc_detail {

namespace mx = ::mlx::core;

// A float32 literal that reads back as ``v``.
inline std::string literal(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.8ef", static_cast<double>(v));
    return buf;
}

inline const std::string& header_src() {
    static const std::string src = [] {
        std::string fit = literal(backend::kErfcFit[0]);
        for (std::size_t k = 1; k < std::size(backend::kErfcFit); ++k)
            fit = "metal::fma(" + fit + ", u, " + literal(backend::kErfcFit[k]) + ")";
        return std::string(R"(
inline bool lucid_is_nan(float a) {
    return (as_type<uint>(a) & 0x7fffffffu) > 0x7f800000u;
}
// |a| cut at the bound past which erfc and its slope are 0.
inline float lucid_erfc_z(float a) {
    float t = metal::fabs(a);
    return t >= )") +
               literal(backend::kErfcBound) + " ? " + literal(backend::kErfcBound) + R"( : t;
}
// exp(-z^2) as two factors, so a small third one is multiplied in before the
// first underflows.
inline float2 lucid_exp_neg_square(float z) {
    float hi = as_type<float>(as_type<uint>(z) & 0xfffff000u);
    return float2(metal::precise::exp(-(hi * hi)), metal::precise::exp((hi - z) * (hi + z)));
}
inline float lucid_erfc(float a) {
    if (lucid_is_nan(a))
        return a;
    float z = lucid_erfc_z(a);
    float den = z + )" +
               literal(backend::kErfcShift) + R"(;
    float u = metal::precise::divide(z, den);
    float q = )" +
               fit + R"(;
    float2 e = lucid_exp_neg_square(z);
    float tail = e.x * (e.y * metal::precise::divide(q, den));
    return a >= 0.0f ? tail : 2.0f - tail;
}
inline float lucid_erfc_slope(float a) {
    if (lucid_is_nan(a))
        return a;
    float2 e = lucid_exp_neg_square(lucid_erfc_z(a));
    return e.x * (e.y * )" +
               literal(static_cast<float>(backend::kErfcSlopeAtZero)) + R"();
}
)";
    }();
    return src;
}

}  // namespace erfc_detail

// ``erfc(x)`` of a float32 array.
inline ::mlx::core::array erfc_kernel(const ::mlx::core::array& x) {
    if (x.size() == 0)
        return x;
    static const auto k = erf_detail::make("lucid_erfc", {"a"}, R"(
        out[elem] = lucid_erfc(static_cast<float>(a[elem]));
    )",
                                           erfc_detail::header_src());
    return erf_detail::run(k, x);
}

// ``g * d erfc(x) / dx`` of float32 arrays.
inline ::mlx::core::array erfc_grad_kernel(const ::mlx::core::array& x,
                                           const ::mlx::core::array& g) {
    if (x.size() == 0)
        return x;
    static const auto k = erf_detail::make("lucid_erfc_grad", {"a", "g"}, R"(
        float slope = lucid_erfc_slope(static_cast<float>(a[elem]));
        out[elem] = static_cast<float>(g[elem]) * slope;
    )",
                                           erfc_detail::header_src());
    return erf_detail::run(k, x, g);
}

}  // namespace gpu
}  // namespace lucid
