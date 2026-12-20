// lucid/_C/backend/cpu/BatchNormEval.h
//
// Inference-mode BatchNorm kernels for the CPU backend: the per-channel
// running statistics are given, so the forward is one affine pass and the
// backward two per-channel sums.  Written once over the scalar type for
// float32 and float64.  The 16-bit floats have no Accelerate kernels and
// reach these through float32 — :class:`CpuBackend` widens them at the door
// as it does for the training kernel (LCD-487).
//
// Layout: x, y, grad and dx are (batch, channels, spatial) row-major; every
// per-channel buffer is (channels,).
//
// The kernels are defined in Norm.cpp, next to the training BatchNorm and
// GroupNorm, because they run on the same plane and cell helpers: the sums are
// vDSP blocks added in double (a float running sum over a million elements has
// lost ~2e-4 of its answer), channels run in parallel, and few channels or
// ``spatial == 1`` (a ``[N, C]`` BatchNorm1d) are split or swept as the training
// kernels do.

#pragma once

#include "Norm.h"

namespace lucid::backend::cpu {

// The operands of the inference forward.  ``rstd`` is written because the backward
// has no ``var`` to rebuild it from.
//
// Fields
// ------
// x : const T*
//     Input.
// mean, var, gamma, beta : const T*
//     Running mean and variance, and the affine parameters; all ``(channels,)``.
// y : T*
//     Output, shaped like ``x``.
// rstd : T*
//     ``1 / sqrt(var + eps)``, ``(channels,)``.
template <typename T>
struct BatchNormEvalForwardOperands {
    const T* x;
    const T* mean;
    const T* var;
    const T* gamma;
    const T* beta;
    T* y;
    T* rstd;
};

// ``rstd = 1 / sqrt(var + eps)`` and ``y = gamma * (x - mean) * rstd + beta``.
template <typename T>
LUCID_INTERNAL void batch_norm_eval_forward(const BatchNormEvalForwardOperands<T>& op,
                                            const NormExtent& shape,
                                            double eps);

// The operands of the inference backward.  Every gradient is optional (null when not
// wanted) and a wanted one is overwritten.  ``x`` and ``mean`` are read only by
// ``dgamma`` and ``dvar``, ``gamma`` only by ``dx``, ``dmean`` and ``dvar``.
template <typename T>
struct BatchNormEvalBackwardOperands {
    const T* x;
    const T* mean;
    const T* gamma;
    const T* rstd;
    const T* grad;
    T* dx;
    T* dmean;
    T* dvar;
    T* dgamma;
    T* dbeta;
};

// The gradients of the forward above with rstd held fixed:
//   dx = gamma * rstd * g,  dgamma = rstd * sum((x - mean) * g),
//   dbeta = sum(g),  dmean = -gamma * rstd * sum(g),
//   dvar = -gamma * rstd^3 * sum((x - mean) * g) / 2.
// ``dx`` alone (a frozen layer between two that train) reads ``grad`` once and
// skips both sums.
template <typename T>
LUCID_INTERNAL void batch_norm_eval_backward(const BatchNormEvalBackwardOperands<T>& op,
                                             const NormExtent& shape);

}  // namespace lucid::backend::cpu
