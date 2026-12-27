// lucid/_C/backend/gpu/methods/Matmul.cpp
// Out-of-line GpuBackend method definitions for the Matmul family.
#include "../GpuBackend.h"

namespace lucid {
namespace backend {

Storage GpuBackend::matmul(const Storage& a, const Storage& b, const MatmulOpts& opts, Dtype dt) {
    const auto& ga = std::get<GpuStorage>(a);
    const auto& gb = std::get<GpuStorage>(b);
    ::mlx::core::array a_arr = *ga.arr;
    ::mlx::core::array b_arr = *gb.arr;
    if (opts.transA)
        a_arr = ::mlx::core::swapaxes(a_arr, -2, -1);
    if (opts.transB)
        b_arr = ::mlx::core::swapaxes(b_arr, -2, -1);
    // MLX refuses integer operands outright — "[matmul] Only inexact
    // types are supported" — while the product of two integer matrices
    // is an integer matrix, wrapped at the operand width as the CPU and
    // the reference framework have it.  A float32 round trip lost the low
    // bits past 2^24 and saturated an overflow, so the integer dtypes take
    // the exact product of gpu/IntGemm.h.  Bool has no matrix product.
    if (is_integral(dt))
        return Storage{gpu::wrap_mlx_array(gpu::int_matmul(a_arr, b_arr), dt)};
    if (dt == Dtype::Bool)
        ErrorBuilder("gpu_backend::matmul").not_implemented("dtype not supported");
    auto result = gpu_matmul(a_arr, b_arr);
    // PERF: matmul produces a fresh contiguous buffer; the defensive
    // wrap-in-contiguous was forcing a redundant memcpy and breaking
    // MLX's fusion chain.  Same anti-pattern that 3.0.3 fixed for
    // Conv2d output (cf perf-conv2d-deferred-contig).
    return Storage{gpu::wrap_mlx_array(std::move(result), dt)};
}

Storage GpuBackend::linear(const Storage& x,
                           const Storage& weight,
                           const Storage& bias,
                           const Shape& x_shape,
                           const Shape&,
                           const Shape& out_shape,
                           Dtype dt) {
    const auto& gx = std::get<GpuStorage>(x);
    const auto& gw = std::get<GpuStorage>(weight);
    const auto& gb = std::get<GpuStorage>(bias);
    if (shape_numel(out_shape) == 0) {
        auto out = ::mlx::core::zeros(gpu::to_mlx_shape(out_shape), gpu::to_mlx_dtype(dt));
        return Storage{gpu::wrap_mlx_array(std::move(out), dt)};
    }
    const auto w_t = ::mlx::core::transpose(*gw.arr);
    if (is_integral(dt)) {
        // MLX refuses an integer matmul (gpu/IntGemm.h), and the exact product
        // wants matrices: x may be 1-D or carry several batch dimensions.
        const ::mlx::core::Shape flat{static_cast<::mlx::core::ShapeElem>(linear_batch(x_shape)),
                                      static_cast<::mlx::core::ShapeElem>(x_shape.back())};
        auto sum =
            ::mlx::core::add(gpu::int_matmul(::mlx::core::reshape(*gx.arr, flat), w_t), *gb.arr);
        return Storage{
            gpu::wrap_mlx_array(::mlx::core::reshape(sum, gpu::to_mlx_shape(out_shape)), dt)};
    }
    auto out = ::mlx::core::add(gpu_matmul(*gx.arr, w_t), *gb.arr);
    // PERF: add(matmul(...), bias) produces a fresh contiguous buffer.
    // Dropping the defensive contiguous() unlocks fusion with downstream
    // relu / next linear / etc.  Same fix as 3.0.3 Conv2d.
    return Storage{gpu::wrap_mlx_array(std::move(out), dt)};
}

std::vector<Storage> GpuBackend::linear_backward(const Storage& grad,
                                                 const Storage& x,
                                                 const Storage& weight,
                                                 const Shape& x_shape,
                                                 const Shape& weight_shape,
                                                 const Shape& bias_shape,
                                                 Dtype dt,
                                                 GradMask3 grad_mask) {
    if (!grad_mask.any())
        return GradMask3::none();
    const auto& gg = std::get<GpuStorage>(grad);
    const std::size_t M = linear_batch(x_shape);
    const std::size_t K = static_cast<std::size_t>(x_shape.back());
    const std::size_t N = static_cast<std::size_t>(weight_shape[0]);
    if (M == 0 || N == 0 || K == 0)
        return {grad_mask.make(0, [&] { return zero_grad(gpu::to_mlx_shape(x_shape), dt); }),
                grad_mask.make(1, [&] { return zero_grad(gpu::to_mlx_shape(weight_shape), dt); }),
                grad_mask.make(2, [&] { return zero_grad(gpu::to_mlx_shape(bias_shape), dt); })};
    ::mlx::core::Shape flat_g{static_cast<int>(M), static_cast<int>(N)};
    auto g_2d = ::mlx::core::reshape(*gg.arr, flat_g);
    return {grad_mask.make(0,
                           [&] {
                               const auto& gw = std::get<GpuStorage>(weight);
                               auto dx_flat = gpu_matmul(g_2d, *gw.arr);
                               return grad_storage(
                                   ::mlx::core::reshape(dx_flat, gpu::to_mlx_shape(x_shape)), dt);
                           }),
            grad_mask.make(1,
                           [&] {
                               const auto& gx = std::get<GpuStorage>(x);
                               ::mlx::core::Shape flat_x{static_cast<int>(M), static_cast<int>(K)};
                               auto x_2d = ::mlx::core::reshape(*gx.arr, flat_x);
                               return grad_storage(gpu_matmul(::mlx::core::transpose(g_2d), x_2d),
                                                   dt);
                           }),
            grad_mask.make(2, [&] {
                return grad_storage(sum_widened(g_2d, std::vector<int>{0}, false), dt);
            })};
}

std::size_t GpuBackend::linear_batch(const Shape& x_shape) {
    std::size_t M = 1;
    for (std::size_t d = 0; d + 1 < x_shape.size(); ++d)
        M *= static_cast<std::size_t>(x_shape[d]);
    return M;
}

Storage GpuBackend::bilinear_layer_forward(const Storage& x1,
                                           const Storage& x2,
                                           const Storage& weight,
                                           const Storage& bias,
                                           bool has_bias,
                                           const Shape& x1_shape,
                                           const Shape& x2_shape,
                                           const Shape& w_shape,
                                           Dtype dt) {
    std::size_t B = 1;
    for (std::size_t i = 0; i + 1 < x1_shape.size(); ++i)
        B *= static_cast<std::size_t>(x1_shape[i]);
    const int iB = static_cast<int>(B);
    const int iD1 = static_cast<int>(x1_shape.back());
    const int iD2 = static_cast<int>(x2_shape.back());
    const int iDout = static_cast<int>(w_shape[0]);

    const auto& gx1 = std::get<GpuStorage>(x1);
    const auto& gx2 = std::get<GpuStorage>(x2);
    const auto& gw = std::get<GpuStorage>(weight);

    auto x1_b = ::mlx::core::reshape(*gx1.arr, {iB, iD1});
    auto x2_b = ::mlx::core::reshape(*gx2.arr, {iB, iD2});

    auto W_rs = ::mlx::core::transpose(*gw.arr, {1, 0, 2});
    auto W_rs2 = ::mlx::core::reshape(W_rs, {iD1, iDout * iD2});
    // An integer product is MLX's exact wrapping one; MLX's matmul refuses it.
    auto product = [dt](const ::mlx::core::array& a, const ::mlx::core::array& b) {
        return is_integral(dt) ? gpu::int_matmul(a, b) : ::mlx::core::matmul(a, b);
    };
    auto tmp = product(x1_b, W_rs2);
    auto tmp3d = ::mlx::core::reshape(tmp, {iB, iDout, iD2});
    auto x2_e = ::mlx::core::reshape(x2_b, {iB, iD2, 1});
    auto y_e = product(tmp3d, x2_e);
    auto y_2d = ::mlx::core::reshape(y_e, {iB, iDout});
    if (has_bias) {
        const auto& gb = std::get<GpuStorage>(bias);
        y_2d = ::mlx::core::add(y_2d, *gb.arr);
    }

    ::mlx::core::Shape out_mlx_shape = gpu::to_mlx_shape(x1_shape);
    out_mlx_shape.back() = iDout;
    auto y_out = ::mlx::core::reshape(y_2d, out_mlx_shape);
    return Storage{gpu::wrap_mlx_array(std::move(y_out), dt)};
}

std::vector<Storage> GpuBackend::bilinear_layer_backward(const Storage& grad_out,
                                                         const Storage& x1,
                                                         const Storage& x2,
                                                         const Storage& weight,
                                                         const Shape& x1_shape,
                                                         const Shape& x2_shape,
                                                         const Shape& w_shape,
                                                         bool has_bias,
                                                         Dtype dt,
                                                         GradMask4 grad_mask) {
    std::size_t b = 1;
    for (std::size_t i = 0; i + 1 < x1_shape.size(); ++i)
        b *= static_cast<std::size_t>(x1_shape[i]);
    const std::size_t D1 = static_cast<std::size_t>(x1_shape.back());
    const std::size_t D2 = static_cast<std::size_t>(x2_shape.back());
    const std::size_t Dout = static_cast<std::size_t>(w_shape[0]);
    const int iB = static_cast<int>(b);
    const int iD1 = static_cast<int>(D1), iD2 = static_cast<int>(D2),
              iDout = static_cast<int>(Dout);
    const auto& gg = std::get<GpuStorage>(grad_out);
    auto G = ::mlx::core::reshape(*gg.arr, {iB, iDout});
    // A layer without a bias has no bias gradient to compute.
    const GradMask4 wanted{grad_mask.want(0), grad_mask.want(1), grad_mask.want(2),
                           has_bias && grad_mask.want(3)};
    std::optional<::mlx::core::array> x1_f, x2_f, W;
    if (wanted.want_any(1, 2))
        x1_f = ::mlx::core::reshape(*std::get<GpuStorage>(x1).arr, {iB, iD1});
    if (wanted.want_any(0, 2))
        x2_f = ::mlx::core::reshape(*std::get<GpuStorage>(x2).arr, {iB, iD2});
    if (wanted.want_any(0, 1))
        W = ::mlx::core::reshape(*std::get<GpuStorage>(weight).arr, {iDout, iD1, iD2});

    auto G_b1 = ::mlx::core::reshape(G, {iB, 1, iDout});
    return {wanted.make(0,
                        [&] {
                            auto W_ki = ::mlx::core::reshape(*W, {iDout * iD1, iD2});
                            auto x2_t = ::mlx::core::transpose(*x2_f, {1, 0});
                            auto P_pre = ::mlx::core::matmul(W_ki, x2_t);
                            auto P_3 = ::mlx::core::reshape(P_pre, {iDout, iD1, iB});
                            auto P = ::mlx::core::transpose(P_3, {2, 0, 1});
                            auto dx1_3 = ::mlx::core::matmul(G_b1, P);
                            return grad_storage(
                                ::mlx::core::reshape(dx1_3, gpu::to_mlx_shape(x1_shape)), dt);
                        }),
            wanted.make(1,
                        [&] {
                            auto W_perm = ::mlx::core::transpose(*W, {1, 0, 2});
                            auto W_flat = ::mlx::core::reshape(W_perm, {iD1, iDout * iD2});
                            auto Q_flat = ::mlx::core::matmul(*x1_f, W_flat);
                            auto Q = ::mlx::core::reshape(Q_flat, {iB, iDout, iD2});
                            auto dx2_3 = ::mlx::core::matmul(G_b1, Q);
                            return grad_storage(
                                ::mlx::core::reshape(dx2_3, gpu::to_mlx_shape(x2_shape)), dt);
                        }),
            wanted.make(2,
                        [&] {
                            auto x1_b = ::mlx::core::reshape(*x1_f, {iB, iD1, 1});
                            auto x2_b = ::mlx::core::reshape(*x2_f, {iB, 1, iD2});
                            auto outer = ::mlx::core::multiply(
                                ::mlx::core::broadcast_to(x1_b, {iB, iD1, iD2}),
                                ::mlx::core::broadcast_to(x2_b, {iB, iD1, iD2}));
                            auto outer_flat = ::mlx::core::reshape(outer, {iB, iD1 * iD2});
                            auto G_t = ::mlx::core::transpose(G, {1, 0});
                            auto dW_flat = ::mlx::core::matmul(G_t, outer_flat);
                            return grad_storage(
                                ::mlx::core::reshape(dW_flat, gpu::to_mlx_shape(w_shape)), dt);
                        }),
            wanted.make(
                3, [&] { return grad_storage(sum_widened(G, std::vector<int>{0}, false), dt); })};
}

Storage GpuBackend::inner(
    const Storage& a, const Storage& b, const Shape&, const Shape&, const Shape&, Dtype dt) {
    const auto& ga = std::get<GpuStorage>(a);
    const auto& gb = std::get<GpuStorage>(b);
    auto large = gpu_complex_contraction(*ga.arr, *gb.arr, {-1}, {-1});
    auto out = large ? *large : ::mlx::core::inner(*ga.arr, *gb.arr);
    return Storage{gpu::wrap_mlx_array(std::move(out), dt)};
}

Storage GpuBackend::tensordot(const Storage& a,
                              const Storage& b,
                              const Shape&,
                              const Shape&,
                              const Shape&,
                              const std::vector<int>& axes_a,
                              const std::vector<int>& axes_b,
                              Dtype dt) {
    const auto& ga = std::get<GpuStorage>(a);
    const auto& gb = std::get<GpuStorage>(b);
    // The integer dtypes take the exact product of gpu/IntGemm.h, as ``matmul`` does.
    if (is_integral(dt))
        return Storage{
            gpu::wrap_mlx_array(gpu::int_tensordot(*ga.arr, *gb.arr, axes_a, axes_b), dt)};
    if (dt == Dtype::Bool)
        ErrorBuilder("gpu_backend::tensordot").not_implemented("dtype not supported");
    auto large = gpu_complex_contraction(*ga.arr, *gb.arr, axes_a, axes_b);
    auto out = large ? *large : ::mlx::core::tensordot(*ga.arr, *gb.arr, axes_a, axes_b);
    return Storage{gpu::wrap_mlx_array(std::move(out), dt)};
}

}  // namespace backend
}  // namespace lucid
