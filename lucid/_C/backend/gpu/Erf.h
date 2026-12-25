// lucid/_C/backend/gpu/Erf.h
//
// ``erf`` and the exact GELU on the GPU stream (LCD-1198).
//
// MLX's Metal ``erf`` ends in ``-expm1f(r)`` for |x| > 0.93, and that
// ``expm1f`` reduces by ``ln 2`` in one float32 word: 13 ulp at x = -0.956.
// ``r`` is below -1.6 there, so ``1 - exp(r)`` does not cancel and is used
// instead.  The polynomials are MLX's (N. Juffa's, under 1 ulp each).
//
// These are ``metal_kernel`` sources, which are built with fast-math: the
// exponential is spelled ``metal::precise``.

#pragma once

#include <optional>
#include <string>
#include <vector>

#include <mlx/array.h>
#include <mlx/fast.h>
#include <mlx/ops.h>

namespace lucid {
namespace gpu {

namespace erf_detail {

namespace mx = ::mlx::core;

inline const char* erf_src() {
    return R"(
inline float lucid_erf(float a) {
    float t = metal::fabs(a);
    float s = a * a;
    float r, u;
    if (t > 0.927734375f) {
        r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
        u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = metal::fma(r, s, u);
        r = metal::fma(r, t, -1.06777877e-1f);
        r = metal::fma(r, t, -6.34846687e-1f);
        r = metal::fma(r, t, -1.28717512e-1f);
        r = metal::fma(r, t, -t);
        return metal::copysign(1.0f - metal::precise::exp(r), a);
    }
    r = -5.96761703e-4f;
    r = metal::fma(r, s, 4.99119423e-3f);
    r = metal::fma(r, s, -2.67681349e-2f);
    r = metal::fma(r, s, 1.12819925e-1f);
    r = metal::fma(r, s, -3.76125336e-1f);
    r = metal::fma(r, s, 1.28379166e-1f);
    return metal::fma(r, a, a);
}
)";
}

inline bool is_kernel_dtype(mx::Dtype dt) {
    return dt == mx::float32 || dt == mx::float16 || dt == mx::bfloat16;
}

// One thread per element of ``x`` (and of ``g``, broadcast to it).  The
// operands are flattened because a 0-d one is bound as a value, not a pointer.
// The kernel writes float32 (MSL will not assign one to a ``bfloat16_t``) and a
// half result is rounded once after it.
inline mx::array run(const mx::fast::CustomKernelFunction& kernel,
                     const mx::array& x,
                     const std::optional<mx::array>& g = std::nullopt) {
    const int n = static_cast<int>(x.size());
    std::vector<mx::array> ins{mx::flatten(x)};
    if (g)
        ins.push_back(mx::flatten(mx::astype(mx::broadcast_to(*g, x.shape()), x.dtype())));
    mx::array out =
        kernel(ins, {{n}}, {mx::float32}, {n, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
    out = mx::reshape(out, x.shape());
    return x.dtype() == mx::float32 ? out : mx::astype(out, x.dtype());
}

inline mx::fast::CustomKernelFunction
make(const char* name, const std::vector<std::string>& inputs, const std::string& body) {
    return mx::fast::metal_kernel(name, inputs, {"out"}, body, erf_src(), true, false,
                                  mx::CompileOptions{});
}

}  // namespace erf_detail

// ``erf(x)`` of a real floating array.
inline ::mlx::core::array erf_kernel(const ::mlx::core::array& x) {
    namespace mx = ::mlx::core;
    if (!erf_detail::is_kernel_dtype(x.dtype()) || x.size() == 0)
        return mx::erf(x);
    static const auto k = erf_detail::make("lucid_erf", {"x"}, R"(
        uint i = thread_position_in_grid.x;
        out[i] = lucid_erf(static_cast<float>(x[i]));
    )");
    return erf_detail::run(k, x);
}

// ``0.5 x (1 + erf(x / sqrt 2))`` of a real floating array, in float32.
inline ::mlx::core::array gelu_exact_kernel(const ::mlx::core::array& x) {
    if (x.size() == 0)
        return x;
    static const auto k = erf_detail::make("lucid_gelu_exact", {"x"}, R"(
        uint i = thread_position_in_grid.x;
        float v = static_cast<float>(x[i]);
        out[i] = v * (0.5f * (1.0f + lucid_erf(v * 0.7071067811865476f)));
    )");
    return erf_detail::run(k, x);
}

// ``g (Phi(x) + x phi(x))``, the exact GELU's backward, in float32.
inline ::mlx::core::array gelu_exact_grad_kernel(const ::mlx::core::array& x,
                                                 const ::mlx::core::array& g) {
    namespace mx = ::mlx::core;
    if (x.size() == 0)
        return x;
    static const auto k = erf_detail::make("lucid_gelu_exact_grad", {"x", "g"}, R"(
        uint i = thread_position_in_grid.x;
        float v = static_cast<float>(x[i]);
        float cdf = 0.5f * (1.0f + lucid_erf(v * 0.7071067811865476f));
        float pdf = 0.3989422804014327f * metal::precise::exp(-0.5f * (v * v));
        out[i] = (cdf + v * pdf) * static_cast<float>(g[i]);
    )");
    return erf_detail::run(k, x, g);
}

}  // namespace gpu
}  // namespace lucid
