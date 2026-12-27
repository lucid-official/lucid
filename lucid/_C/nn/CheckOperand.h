// lucid/_C/nn/CheckOperand.h
//
// The refusal the recurrent ops give an operand before a backend reads it as a
// raw buffer.

#pragma once

#include <string>

#include "../core/ErrorBuilder.h"
#include "../core/TensorImpl.h"

namespace lucid::detail {

inline void check_operand(const ErrorBuilder& err,
                          const TensorImplPtr& t,
                          const std::string& what,
                          const Shape& want,
                          Dtype dt,
                          Device dev) {
    if (!t)
        err.invalid_argument(what + " is null");
    if (t->device() != dev)
        err.device_mismatch(dev, t->device(), what + " must be on the input's device");
    if (t->dtype() != dt)
        err.dtype_mismatch(dt, t->dtype(), what + " must have the input's dtype");
    if (t->shape() != want)
        err.shape_mismatch(want, t->shape(), what);
}

}  // namespace lucid::detail
