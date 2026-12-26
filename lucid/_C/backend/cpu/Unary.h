// lucid/_C/backend/cpu/Unary.h
//
// Shared shape of the CPU unaries that are one vector kernel over a float32 or
// float64 buffer (log1p and the inverse hyperbolics).

#pragma once

#include <cstddef>
#include <utility>

#include "../../core/Allocator.h"
#include "../../core/Dtype.h"
#include "../../core/ErrorBuilder.h"
#include "../../core/Shape.h"
#include "../../core/Storage.h"

namespace lucid::backend::cpu {

// A vForce wrapper applied to every element of a float32 / float64 tensor;
// any other dtype is refused under ``op``.
inline Storage vforce_real(const Storage& a,
                           const Shape& shape,
                           Dtype dt,
                           const char* op,
                           void (*f32)(const float*, float*, std::size_t),
                           void (*f64)(const double*, double*, std::size_t)) {
    const auto n = shape_numel(shape);
    const auto bytes = n * dtype_size(dt);
    auto data = allocate_aligned_bytes(bytes, Device::CPU);
    const auto& src = std::get<CpuStorage>(a).ptr;
    if (dt == Dtype::F32)
        f32(reinterpret_cast<const float*>(src.get()), reinterpret_cast<float*>(data.get()), n);
    else if (dt == Dtype::F64)
        f64(reinterpret_cast<const double*>(src.get()), reinterpret_cast<double*>(data.get()), n);
    else
        ErrorBuilder(op).not_implemented("requires float32 or float64");
    return Storage{CpuStorage{std::move(data), bytes, dt}};
}

}  // namespace lucid::backend::cpu
