// lucid/_C/backend/cpu/GeluGrad.h
//
// The exact GELU's derivative, Phi(x) + x * phi(x), for float32 on the CPU:
// Phi the Gaussian CDF (through erf_f32, ErfPoly.h) and phi its density.
//
// The density used to come from vForce's expf, called on an L1 tile between
// two passes over it -- one writing -x^2/2, one doing the erf and the sum.
// The call in the middle of the tile loop cost more than the exp itself:
// vector registers do not survive a call, so the compiler kept the erf's
// constants in integer registers and rebuilt each one with a dup on every
// iteration of the second pass -- ~0.7 ns an element, where the expf is
// 0.44.  The loop ran 2.4x the forward's per element (Linear CHA-25).
// normal_pdf_f32 below is an inline float exp, branch-free like erf_f32, so
// neither pass makes a call.  The two passes stay separate functions that
// are never inlined: the erf's constants and the exp's together outnumber
// the 32 vector registers, and one fused loop spilled them.  Per element on
// one core: 1.33 ns for the two passes, 1.50 fused, 1.99 for the expf
// route; the forward is 0.81.
//
// The new density is also more accurate than the expf route.  That route
// rounded x^2 before the exp, an error the exp multiplies by x^2/2 -- up to
// 65 ulp of the density for |x| in [8, 13).  Here the rounding of x^2 is
// recovered exactly with an fma and folded into the reduced argument, and
// the density is within 2 ulp of the correctly rounded value for every
// float (60-66% exact, band by band).  The derivative's own error -- what
// the kernel adds to the float CDF both routes share -- is no larger than
// before in any band of x, and 3 ulp where it was 66 for x in [-13, -6),
// where the CDF has rounded to zero.  Measured over every float with
// |x| in [2^-12, 32); vault ``perf-cpu-gelu-backward-fused`` has the table.

#pragma once

#include <cmath>
#include <cstddef>

#include "ErfPoly.h"
#include "ExpNeg.h"

namespace lucid::backend::cpu {

// The standard normal density exp(-x^2 / 2) / sqrt(2 pi), in float32
// arithmetic.  s = x^2 / 2 goes to exp_neg_scaled64_f32 (ExpNeg.h) as two
// floats: h * a rounded (h = a / 2) and, negated, what that rounding dropped,
// fma(-h, a, s), exact.
//
// |x| is clamped to 14.5, past the point where the density rounds to zero
// (14.36), which keeps x^2 and n in range for any input: +-inf and NaN give
// 0, as huge finite inputs do.
inline float normal_pdf_f32(float x) noexcept {
    constexpr float kScaledInvSqrt2Pi = 0.3989422804014327f * 0x1p-64f;
    constexpr float kClamp = 14.5f;

    const float a = std::fmin(std::fabs(x), kClamp);
    const float h = 0.5f * a;
    const float s = h * a;
    return exp_neg_scaled64_f32(s, std::fma(-h, a, s)) * kScaledInvSqrt2Pi;
}

// First pass over a tile: cdf[i] = Phi(x[i]) = (1 + erf(x[i] / sqrt 2)) / 2.
//
// Never inlined, so its loop holds the erf's constants in registers and
// nothing else (see the header note).
[[gnu::noinline]] inline void
gelu_exact_cdf_f32(const float* __restrict x, float* __restrict cdf, std::size_t n) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865476f;
    for (std::size_t i = 0; i < n; ++i)
        cdf[i] = 0.5f * (1.f + erf_f32(x[i] * kInvSqrt2));
}

// Second pass: out[i] = (cdf[i] + x[i] * phi(x[i])) * g[i].
//
// Every operation is a single explicit IEEE one, so the vectorised body and
// the scalar tail give an element the same bits.
[[gnu::noinline]] inline void gelu_exact_grad_f32(const float* __restrict x,
                                                  const float* __restrict cdf,
                                                  const float* __restrict g,
                                                  float* __restrict out,
                                                  std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const float xi = x[i];
        out[i] = std::fma(xi, normal_pdf_f32(xi), cdf[i]) * g[i];
    }
}

}  // namespace lucid::backend::cpu
