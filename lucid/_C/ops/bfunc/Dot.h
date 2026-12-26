// lucid/_C/ops/bfunc/Dot.h
//
// Declares dot_op, the entry point for the 1-D dot product.  A matrix product
// is matmul_op's; inputs of any other rank are refused here.

#pragma once

#include "../../api.h"
#include "../../core/Storage.h"
#include "../../core/fwd.h"

namespace lucid {

// The inner product $c = \sum_i a_i b_i$ of two vectors, a scalar (shape
// ``{}``), with autograd (``Dot1DBackward`` saves both operands):
//
// $$
//   \frac{\partial L}{\partial a_i} = \frac{\partial L}{\partial c}\, b_i,
//   \qquad
//   \frac{\partial L}{\partial b_i} = \frac{\partial L}{\partial c}\, a_i
// $$
//
// ``AmpPolicy::KeepInput``: integer dot products are valid and are not
// promoted.
//
// Raises
// ------
// NotImplementedError
//     An operand is not 1-D, or the operands are bool.
// ShapeMismatch
//     The two lengths differ.
LUCID_API TensorImplPtr dot_op(const TensorImplPtr& a, const TensorImplPtr& b);

}  // namespace lucid
