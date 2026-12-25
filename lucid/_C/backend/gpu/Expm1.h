// lucid/_C/backend/gpu/Expm1.h
//
// ``e^x - 1`` for the negative side of the ELU family (LCD-1031).
//
// MLX's Metal ``expm1`` is within 1 ulp down to x = -0.3 and up to 35 ulp off
// below it (worst near -0.4), where the plain difference no longer cancels and
// is within about 2 ulp.  Each form is taken where it is right.

#pragma once

#include <mlx/array.h>
#include <mlx/ops.h>

namespace lucid {
namespace backend {

// ``e^x - 1`` for x <= 0; a larger x is the caller's to select away.
inline ::mlx::core::array expm1_nonpositive(const ::mlx::core::array& x) {
    namespace mx = ::mlx::core;
    const mx::array one(1.0, x.dtype());
    return mx::where(mx::greater(x, mx::array(-0.3, x.dtype())), mx::expm1(x),
                     mx::subtract(mx::exp(x), one));
}

}  // namespace backend
}  // namespace lucid
