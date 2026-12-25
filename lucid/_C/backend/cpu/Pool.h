// lucid/_C/backend/cpu/Pool.h
//
// CPU pooling kernels for 1-D, 2-D, and 3-D spatial inputs.  Each kernel
// operates on a batch of NCHW/NCD HW/NCDHW tensors and uses a fixed-size
// sliding window with stride and symmetric padding.
//
// MaxPool forward stores the flat per-channel spatial index of the maximum
// element in the argmax buffer; the backward routes each gradient to it.  The
// argmax dtype is always I32.
//
// AvgPool divides by the window's extent clamped to the padded input, counting
// the padding or not as ``count_include_pad`` says.
//
// All kernels are templates, defined in Pool.cpp.

#pragma once

#include <cstddef>
#include <cstdint>

#include "../../api.h"
#include "../../core/Dtype.h"
#include "../../core/ErrorBuilder.h"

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

// Max-pool backward: ``dx`` (contiguous input planes) is overwritten with each upstream
// gradient added at its window's ``argmax``; a negative index adds nowhere.  Outputs add in
// row-major order and planes run in parallel.  ``T`` is ``float`` or ``double``.
template <class T>
void max_pool_backward(
    const T* g, const std::int32_t* argmax, T* dx, std::size_t planes, const PoolExtents& e);

// Average-pool backward: ``dx`` is overwritten with, per element, the sum of ``g / divisor``
// over the windows that cover it, added in row-major output order.  Input lines run in
// parallel.  ``T`` is ``float`` or ``double``.
template <class T>
void avg_pool_backward(
    const T* g, T* dx, std::size_t planes, const PoolExtents& e, bool count_include_pad);

// Calls ``fn(float{})`` or ``fn(double{})`` for the dtype the pool kernels are built for.
template <class F>
void with_pool_float(Dtype dt, const char* op, F&& fn) {
    if (dt == Dtype::F32)
        fn(float{});
    else if (dt == Dtype::F64)
        fn(double{});
    else
        ErrorBuilder(op).not_implemented("dtype");
}

// ``planes`` planes of ``h x w``: the maximum of each ``k x k`` window around every element,
// everything outside the plane read as 0.  DropBlock spreads its seed with it.  ``T`` is
// ``float`` or ``double``.
template <class T>
void square_window_max(
    const T* src, T* dst, std::size_t planes, std::size_t h, std::size_t w, std::size_t k);

}  // namespace lucid::backend::cpu
