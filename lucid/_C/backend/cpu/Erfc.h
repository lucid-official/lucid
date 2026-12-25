// lucid/_C/backend/cpu/Erfc.h
//
// erfc and its slope, -2/sqrt(pi) exp(-x^2), on the CPU (LCD-1209).
//
// float32 is a branch-free loop body: erfc(z) = exp(-z^2) q(z) / (z + 2) for
// z = |x| (the fit in ../ErfcFit.h), 2 - that below zero, the exponential
// taken from the square carried as two floats (ExpNeg.h).
//
// float64 is scalar and lives beside the loops that run it (Vforce.cpp).

#pragma once

#include <cmath>

#include "../ErfcFit.h"
#include "ExpNeg.h"

namespace lucid::backend::cpu {

inline float erfc_f32(float x) noexcept {
    const float t = std::fabs(x);
    const float z = t > kErfcBound ? kErfcBound : t;  // NaN stays
    const float den = z + kErfcShift;
    const float u = z / den;
    float q = kErfcFit[0];
    for (int k = 1; k < static_cast<int>(sizeof(kErfcFit) / sizeof(float)); ++k)
        q = std::fma(q, u, kErfcFit[k]);
    const float s = z * z;
    const float tail = exp_neg_scaled64_f32(s, std::fma(-z, z, s)) * (q / den * 0x1p-64f);
    return x >= 0.0f ? tail : 2.0f - tail;
}

inline float erfc_slope_f32(float x) noexcept {
    constexpr float kScaled = static_cast<float>(kErfcSlopeAtZero) * 0x1p-64f;
    const float t = std::fabs(x);
    const float z = t > kErfcBound ? kErfcBound : t;
    const float s = z * z;
    const float slope = exp_neg_scaled64_f32(s, std::fma(-z, z, s)) * kScaled;
    return x != x ? x : slope;
}

}  // namespace lucid::backend::cpu
