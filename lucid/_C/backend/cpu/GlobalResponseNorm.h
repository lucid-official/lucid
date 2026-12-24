// lucid/_C/backend/cpu/GlobalResponseNorm.h
//
// Global Response Normalization kernels for the CPU backend,
// ``y = gamma * (x * Nx) + beta * x`` with ``Nx = G / (mean_c(G) + eps)``
// and ``G`` the spatial 2-norm of each (batch, channel) plane.  Written once
// over the scalar type for float32 and float64; the 16-bit floats reach
// these through float32 — :class:`CpuBackend` widens them at the door, so a
// half ``x^2`` never overflows (LCD-487).
//
// Layout: x, y, grad and dx are (batch, channels, spatial) row-major, Nx is
// (batch, channels), and gamma, beta and their gradients are (channels,).
//
// The kernels are defined in Norm.cpp, next to the other normalisations,
// because they run on the same plane helpers: a plane's sums are vDSP blocks
// added in double, planes run in parallel and the elementwise passes split
// anywhere, so the result does not depend on the core count.

#pragma once

#include "Norm.h"

namespace lucid::backend::cpu {

// The operands of the forward.  ``nx`` is written: the backward reads it.
template <typename T>
struct GrnForwardOperands {
    const T* x;
    const T* gamma;
    const T* beta;
    T* y;
    T* nx;
};

// ``y = gamma * (x * Nx) + beta * x``; ``shape`` is (batch, channels, spatial).
template <typename T>
LUCID_INTERNAL void global_response_norm_forward_typed(const GrnForwardOperands<T>& op,
                                                       const NormExtent& shape,
                                                       double eps);

// The operands of the backward.  Every gradient is optional (null when not wanted)
// and a wanted one is overwritten.  ``x`` and ``grad`` are read by all of them,
// ``nx`` by ``dx`` and ``dgamma``, ``gamma`` and ``beta`` by ``dx`` alone.
template <typename T>
struct GrnBackwardOperands {
    const T* x;
    const T* gamma;
    const T* beta;
    const T* nx;
    const T* grad;
    T* dx;
    T* dgamma;
    T* dbeta;
};

// With ``s = sum(grad * x)`` per plane: ``dgamma = sum_b s * Nx``,
// ``dbeta = sum_b s``, and ``dx = gamma * Nx * grad + beta * grad + dG * x / G``,
// ``dG`` carrying the gradient of each plane's norm through both ``Nx = G / d``
// and the channel mean inside ``d``.
template <typename T>
LUCID_INTERNAL void global_response_norm_backward_typed(const GrnBackwardOperands<T>& op,
                                                        const NormExtent& shape,
                                                        double eps);

}  // namespace lucid::backend::cpu
