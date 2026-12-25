// lucid/_C/backend/cpu/GeluTanh.h
//
// The tanh-approximation GELU on the CPU stream (LCD-1196).
//
//   y = 0.5 x (1 + tanh u) = x / (1 + e^{-2u}),   u = sqrt(2/pi) (x + 0.044715 x^3)
//
// The first spelling cancels: at x = -5, tanh(u) rounds to within one ulp of -1
// and the sum keeps no correct digit.  The second has no subtraction.

#pragma once

#include <cstddef>

#include "Vforce.h"

namespace lucid::backend::cpu {

// ``q[i] = GELU_tanh(x[i])`` for ``i < n``.  ``scratch`` holds ``n`` elements;
// ``q`` may be ``x``.
template <class T>
inline void gelu_tanh(const T* x, T* q, T* scratch, std::size_t n) {
    constexpr T kC1 = static_cast<T>(0.7978845608028654);  // sqrt(2 / pi)
    constexpr T kC2 = static_cast<T>(0.044715);
    for (std::size_t i = 0; i < n; ++i)
        scratch[i] = T(-2) * (kC1 * (x[i] + kC2 * x[i] * x[i] * x[i]));
    vexp(scratch, scratch, n);
    for (std::size_t i = 0; i < n; ++i)
        q[i] = x[i] / (T(1) + scratch[i]);
}

}  // namespace lucid::backend::cpu
