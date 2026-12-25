// lucid/_C/backend/ErfcFit.h
//
// The float32 erfc fit, shared by the CPU loop (cpu/Erfc.h) and the Metal
// kernel (gpu/Erfc.h): ``exp(z^2) erfc(z) (z + 2)`` as a polynomial in
// ``u = z / (z + 2)``, highest power first.  A Chebyshev fit at 40 digits on
// 0 <= z <= 10.1, 0.4 ulp; the constant term is the 2 it must be, so the
// quotient is exactly 1 at ``z = 0``.  ``lucid/_ops/composite/_erfc.py`` holds
// the same fit for the graph form (compiled and ``create_graph``).

#pragma once

namespace lucid::backend {

inline constexpr float kErfcShift = 2.0f;

inline constexpr float kErfcFit[] = {
    0.038900154662856054f, -0.1993509746653866f, 0.3102300536986975f,
    -0.12933505054814068f, 0.06032217303311199f, -0.20344130804455243f,
    -0.19588276354621778f, 0.4232481070401055f,  0.9729706913587156f,
    -2.5135166852314224f,  kErfcShift,
};

// erfc(10.1) is below the smallest float32 subnormal: |x| past this answers as it does.
inline constexpr float kErfcBound = 10.5f;

// -2 / sqrt(pi), erfc's slope at zero.
inline constexpr double kErfcSlopeAtZero = -1.1283791670955126;

// The float64 slope is 0 from here on.
inline constexpr double kErfcBoundF64 = 30.0;

}  // namespace lucid::backend
