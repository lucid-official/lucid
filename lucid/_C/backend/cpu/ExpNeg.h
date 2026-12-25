// lucid/_C/backend/cpu/ExpNeg.h
//
// exp(-(s + lo)) of an argument carried as two floats, in float32 arithmetic,
// branch-free so the loop around it vectorises four lanes wide.  Gaussian
// kernels need it: the square they exponentiate, rounded once, costs s / 2
// units in the last place, and fma recovers what that rounding dropped.

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace lucid::backend::cpu {

// ``2^64 * exp(-s + s_lo_neg)`` for ``0 <= s <= 110``, ``|s_lo_neg|`` at most
// half an ulp of ``s``:
//
//   exp(-s) = 2^n * e^r,   n = -round(s / ln 2),   |r| <= ln2 / 2
//
// The low part joins the reduced argument together with the low half of
// n * ln 2 (Cody-Waite: n * ln2_hi is exact and s + n * ln2_hi cancels
// exactly), so r is rounded once, at its own size.  e^r is 1 + r * P(r), P of
// degree 5 fitted to 3e-9.
//
// 2^n is added straight into the exponent field of e^r.  Adding 1.5 * 2^23
// + 64 rounds -s / ln 2 to an integer and leaves n + 64 in the low bits, so
// the scale is a shift and an integer add, and e^r * 2^(n + 64) is a normal
// float for every n the range allows.  The caller folds the 2^-64 into its
// last multiply, so an answer that underflows is rounded once, into the
// subnormals.  A NaN argument gives an unspecified value: the caller answers
// for it.
inline float exp_neg_scaled64_f32(float s, float s_lo_neg) noexcept {
    // (e^r - 1) / r, degree 5.
    constexpr float kP[] = {1.0f, 0.5f, 0.1666652f, 0.041666403f, 0.008368823f, 0.0013940529f};
    constexpr float kLog2e = 1.44269504f;
    constexpr float kShift = 12582976.0f;  // 1.5 * 2^23 + 64
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.42860677e-06f;

    const float sh = std::fma(-s, kLog2e, kShift);  // 1.5 * 2^23 + 64 + n
    const float n = sh - kShift;
    const float r_hi_neg = std::fma(n, kLn2Hi, s);  // exact
    const float r = std::fma(n, -kLn2Lo, s_lo_neg) - r_hi_neg;
    float p = kP[5];
    for (int k = 4; k >= 0; --k)
        p = std::fma(p, r, kP[k]);
    const float e = std::fma(r, p, 1.0f);
    const std::uint32_t bits =
        std::bit_cast<std::uint32_t>(e) + (std::bit_cast<std::uint32_t>(sh) << 23);
    return std::bit_cast<float>(bits);
}

}  // namespace lucid::backend::cpu
