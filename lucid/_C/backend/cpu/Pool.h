// lucid/_C/backend/cpu/Pool.h
//
// CPU pooling kernels for 1-D, 2-D, and 3-D spatial inputs.  Each kernel
// operates on a batch of NCHW/NCD HW/NCDHW tensors and uses a fixed-size
// sliding window with stride and symmetric padding.
//
// MaxPool forward stores the flat per-channel spatial index of the maximum
// element in the argmax buffer; this is required by the backward pass to
// route gradients to the correct position.  The argmax dtype is always I32.
//
// AvgPool uses count-include-pad semantics: the divisor is always KH*KW
// (or KL, KD*KH*KW for 1-D and 3-D), regardless of how many pad positions
// fall inside the window.
//
// The forwards are templates over ``float`` / ``double``; the backwards are f32/f64 wrappers
// over typed templates.  All are defined in Pool.cpp.

#pragma once

#include <cstddef>
#include <cstdint>

#include "../../api.h"

namespace lucid::backend::cpu {

// A pooling window over up to three spatial axes.  A 1-D or 2-D pool is run as a 3-D one with
// the missing leading axes of extent 1 (window 1, stride 1, no padding).
struct PoolExtents {
    int in[3]{1, 1, 1};
    int out[3]{1, 1, 1};
    int kernel[3]{1, 1, 1};
    int stride[3]{1, 1, 1};
    int pad[3]{0, 0, 0};
    int dilation[3]{1, 1, 1};  // Max pooling only; the averages read plain windows.
};

// The extents of an ``n``-D pool (``n`` <= 3) from its per-axis arrays.
PoolExtents pool_extents(int n,
                         const int* in,
                         const int* out,
                         const int* kernel,
                         const int* stride,
                         const int* pad,
                         const int* dilation = nullptr);

// Max pooling of ``planes`` contiguous input planes.  ``y`` takes each window's value and
// ``argmax`` the flat position of its winner within the plane (-1 for a window of padding
// only): the first maximum in row-major order, a NaN beating every number and the first NaN
// staying.  The planes' rows run in parallel, each writing only its own.  ``T`` is
// ``float``, ``double`` or ``std::int64_t``.
template <class T>
void max_pool_forward(
    const T* x, T* y, std::int32_t* argmax, std::size_t planes, const PoolExtents& e);

// Average pooling of ``planes`` contiguous input planes, divided by each window's own
// divisor (``count_include_pad`` as in the reference).  ``T`` is ``float`` or ``double``.
template <class T>
void avg_pool_forward(
    const T* x, T* y, std::size_t planes, const PoolExtents& e, bool count_include_pad);

// Single-precision 1-D max-pool backward — scatters each upstream gradient
// onto the input slot that won its pool window.
//
// The caller must zero ``dx`` first because windows may overlap (when
// ``stride_l < KL``) and the kernel uses ``+=`` to accumulate contributions.
//
// Parameters
// ----------
// g : const float*
//     Upstream gradient of shape ``(B, C, OL)``.
// argmax : const int32_t*
//     Argmax indices from the matching forward call; shape ``(B, C, OL)``.
// dx : float*
//     Output gradient w.r.t. the original input; shape ``(B, C, L)``;
//     *accumulated* — caller must zero before invocation.
// B, C, L, OL : int
//     Layout extents.
LUCID_INTERNAL void max_pool1d_backward_f32(
    const float* g, const std::int32_t* argmax, float* dx, int B, int C, int L, int OL);

// Double-precision counterpart to :cpp:func:`max_pool1d_backward_f32`.
//
// Parameters
// ----------
// g : const double*
//     Upstream gradient of shape ``(B, C, OL)``.
// argmax : const int32_t*
//     Argmax indices from the matching forward call.
// dx : double*
//     Output gradient of shape ``(B, C, L)``; *accumulated*.
// B, C, L, OL : int
//     Layout extents.
LUCID_INTERNAL void max_pool1d_backward_f64(
    const double* g, const std::int32_t* argmax, double* dx, int B, int C, int L, int OL);

// Single-precision 1-D average-pool backward — broadcasts each upstream
// gradient uniformly back into its source window with the fixed ``1/KL``
// weight.
//
// The caller must zero ``dx`` because overlapping windows accumulate into the
// same input slots.
//
// Parameters
// ----------
// g : const float*
//     Upstream gradient of shape ``(B, C, OL)``.
// dx : float*
//     Output gradient of shape ``(B, C, L)``; *accumulated*.
// B, C, L, KL, OL, stride_l, pad_l : int
//     Layout and window parameters matching the forward call.
LUCID_INTERNAL void avg_pool1d_backward_f32(const float* g,
                                            float* dx,
                                            int B,
                                            int C,
                                            int L,
                                            int KL,
                                            int OL,
                                            int stride_l,
                                            int pad_l,
                                            bool count_include_pad);

// Double-precision counterpart to :cpp:func:`avg_pool1d_backward_f32`.
//
// Parameters
// ----------
// g : const double*
//     Upstream gradient of shape ``(B, C, OL)``.
// dx : double*
//     Output gradient of shape ``(B, C, L)``; *accumulated*.
// B, C, L, KL, OL, stride_l, pad_l : int
//     Layout and window parameters matching the forward call.
LUCID_INTERNAL void avg_pool1d_backward_f64(const double* g,
                                            double* dx,
                                            int B,
                                            int C,
                                            int L,
                                            int KL,
                                            int OL,
                                            int stride_l,
                                            int pad_l,
                                            bool count_include_pad);

// Single-precision 2-D max-pool backward — scatters each upstream gradient
// onto the input slot that won its pool window (per the forward ``argmax``).
//
// ``dx`` is *accumulated* and must be zeroed by the caller; this allows
// overlapping windows (``stride < kernel``) to sum contributions correctly.
//
// Parameters
// ----------
// g : const float*
//     Upstream gradient of shape ``(B, C, OH, OW)``.
// argmax : const int32_t*
//     Per-output winning ``h*W + w`` indices from the matching forward call.
// dx : float*
//     Output gradient of shape ``(B, C, H, W)``; *accumulated*.
// B, C, H, W, OH, OW : int
//     Layout extents.
LUCID_INTERNAL void max_pool2d_backward_f32(const float* g,
                                            const std::int32_t* argmax,
                                            float* dx,
                                            int B,
                                            int C,
                                            int H,
                                            int W,
                                            int OH,
                                            int OW);

// Double-precision counterpart to :cpp:func:`max_pool2d_backward_f32`.
//
// Parameters
// ----------
// g : const double*
//     Upstream gradient of shape ``(B, C, OH, OW)``.
// argmax : const int32_t*
//     Per-output winning ``h*W + w`` indices.
// dx : double*
//     Output gradient of shape ``(B, C, H, W)``; *accumulated*.
// B, C, H, W, OH, OW : int
//     Layout extents.
LUCID_INTERNAL void max_pool2d_backward_f64(const double* g,
                                            const std::int32_t* argmax,
                                            double* dx,
                                            int B,
                                            int C,
                                            int H,
                                            int W,
                                            int OH,
                                            int OW);

// Single-precision 2-D average-pool backward — broadcasts each upstream
// gradient back over its source window with the fixed ``1/(KH*KW)`` weight.
//
// ``dx`` is *accumulated* and must be zeroed by the caller because
// overlapping windows write to overlapping input slots.
//
// Parameters
// ----------
// g : const float*
//     Upstream gradient of shape ``(B, C, OH, OW)``.
// dx : float*
//     Output gradient of shape ``(B, C, H, W)``; *accumulated*.
// B, C, H, W, KH, KW, OH, OW, stride_h, stride_w, pad_h, pad_w : int
//     Layout and window parameters matching the forward call.
LUCID_INTERNAL void avg_pool2d_backward_f32(const float* g,
                                            float* dx,
                                            int B,
                                            int C,
                                            int H,
                                            int W,
                                            int KH,
                                            int KW,
                                            int OH,
                                            int OW,
                                            int stride_h,
                                            int stride_w,
                                            int pad_h,
                                            int pad_w,
                                            bool count_include_pad);

// Double-precision counterpart to :cpp:func:`avg_pool2d_backward_f32`.
//
// Parameters
// ----------
// g : const double*
//     Upstream gradient of shape ``(B, C, OH, OW)``.
// dx : double*
//     Output gradient of shape ``(B, C, H, W)``; *accumulated*.
// B, C, H, W, KH, KW, OH, OW, stride_h, stride_w, pad_h, pad_w : int
//     Layout and window parameters matching the forward call.
LUCID_INTERNAL void avg_pool2d_backward_f64(const double* g,
                                            double* dx,
                                            int B,
                                            int C,
                                            int H,
                                            int W,
                                            int KH,
                                            int KW,
                                            int OH,
                                            int OW,
                                            int stride_h,
                                            int stride_w,
                                            int pad_h,
                                            int pad_w,
                                            bool count_include_pad);

// Single-precision 3-D max-pool backward — scatters each upstream gradient
// onto the input voxel that won its pool window (per the forward ``argmax``).
//
// ``dx`` is *accumulated* and must be zeroed by the caller.
//
// Parameters
// ----------
// g : const float*
//     Upstream gradient of shape ``(B, C, OD, OH, OW)``.
// argmax : const int32_t*
//     Per-output winning flat 3-D index from the matching forward call.
// dx : float*
//     Output gradient of shape ``(B, C, D, H, W)``; *accumulated*.
// B, C, D, H, W, OD, OH, OW : int
//     Layout extents.
LUCID_INTERNAL void max_pool3d_backward_f32(const float* g,
                                            const std::int32_t* argmax,
                                            float* dx,
                                            int B,
                                            int C,
                                            int D,
                                            int H,
                                            int W,
                                            int OD,
                                            int OH,
                                            int OW);

// Double-precision counterpart to :cpp:func:`max_pool3d_backward_f32`.
//
// Parameters
// ----------
// g : const double*
//     Upstream gradient of shape ``(B, C, OD, OH, OW)``.
// argmax : const int32_t*
//     Per-output winning flat 3-D index.
// dx : double*
//     Output gradient of shape ``(B, C, D, H, W)``; *accumulated*.
// B, C, D, H, W, OD, OH, OW : int
//     Layout extents.
LUCID_INTERNAL void max_pool3d_backward_f64(const double* g,
                                            const std::int32_t* argmax,
                                            double* dx,
                                            int B,
                                            int C,
                                            int D,
                                            int H,
                                            int W,
                                            int OD,
                                            int OH,
                                            int OW);

// Single-precision 3-D average-pool backward — broadcasts each upstream
// gradient back over its source window with the fixed ``1/(KD*KH*KW)`` weight.
//
// ``dx`` is *accumulated* and must be zeroed by the caller.
//
// Parameters
// ----------
// g : const float*
//     Upstream gradient of shape ``(B, C, OD, OH, OW)``.
// dx : float*
//     Output gradient of shape ``(B, C, D, H, W)``; *accumulated*.
// B, C, D, H, W, KD, KH, KW, OD, OH, OW, sd, sh, sw, pd, ph, pw : int
//     Layout and window parameters matching the forward call.
LUCID_INTERNAL void avg_pool3d_backward_f32(const float* g,
                                            float* dx,
                                            int B,
                                            int C,
                                            int D,
                                            int H,
                                            int W,
                                            int KD,
                                            int KH,
                                            int KW,
                                            int OD,
                                            int OH,
                                            int OW,
                                            int sd,
                                            int sh,
                                            int sw,
                                            int pd,
                                            int ph,
                                            int pw,
                                            bool count_include_pad);

// Double-precision counterpart to :cpp:func:`avg_pool3d_backward_f32`.
//
// Parameters
// ----------
// g : const double*
//     Upstream gradient of shape ``(B, C, OD, OH, OW)``.
// dx : double*
//     Output gradient of shape ``(B, C, D, H, W)``; *accumulated*.
// B, C, D, H, W, KD, KH, KW, OD, OH, OW, sd, sh, sw, pd, ph, pw : int
//     Layout and window parameters matching the forward call.
LUCID_INTERNAL void avg_pool3d_backward_f64(const double* g,
                                            double* dx,
                                            int B,
                                            int C,
                                            int D,
                                            int H,
                                            int W,
                                            int KD,
                                            int KH,
                                            int KW,
                                            int OD,
                                            int OH,
                                            int OW,
                                            int sd,
                                            int sh,
                                            int sw,
                                            int pd,
                                            int ph,
                                            int pw,
                                            bool count_include_pad);

// ``planes`` planes of ``h x w``: the maximum of each ``k x k`` window around every element,
// everything outside the plane read as 0.  DropBlock spreads its seed with it.  ``T`` is
// ``float`` or ``double``.
template <class T>
void square_window_max(
    const T* src, T* dst, std::size_t planes, std::size_t h, std::size_t w, std::size_t k);

}  // namespace lucid::backend::cpu
