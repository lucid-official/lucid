// lucid/_C/compile/OpEmitters/_ComplexProduct.h
//
// The complex matrix product and mean, formed as eager Metal forms them, so that a
// compiled program answers the same at infinite, NaN and signed-zero parts (LCD-1281).
// ``matrixMultiplicationWithPrimaryTensor:`` and ``meanOfTensor:`` on complex tensors do
// not.
//
// MLX's complex matmul on Metal is three real products, ``p1 = ar br``, ``p2 = ai bi`` and
// ``p3 = (ar + ai)(br + bi)``, with the value ``(p1 - p2) + ((p3 - p1) - p2) j``.  It holds
// for an output of at least two rows and two columns; a vector-shaped product takes another
// kernel, so the emitters decline it.  A mean is the sum over ``n + 0j`` by MLX's quotient,
// ``((a n + b 0) / n^2) + ((b n - a 0) / n^2) j``.
//
// Limit: where finite parts overflow inside a sum, the order of the sum decides between
// infinity and NaN, and eager and compiled may answer differently, as they do for reals.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>

#include "_SignedZero.h"

namespace lucid::compile {

// Whether a ``rows`` x ``cols`` product is one the three-product form answers.  A symbolic
// extent reads as -1 and may be 1 at run time.
inline bool complex_product_is_proven(std::int64_t rows, std::int64_t cols) {
    return rows > 1 && cols > 1;
}

inline MPSGraphTensor* complex_matrix_product(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b) {
    MPSGraphTensor* ar = [g realPartOfTensor:a name:nil];
    MPSGraphTensor* ai = [g imaginaryPartOfTensor:a name:nil];
    MPSGraphTensor* br = [g realPartOfTensor:b name:nil];
    MPSGraphTensor* bi = [g imaginaryPartOfTensor:b name:nil];
    const auto product = [&](MPSGraphTensor* x, MPSGraphTensor* y) {
        return [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:y name:nil];
    };
    MPSGraphTensor* p1 = product(ar, br);
    MPSGraphTensor* p2 = product(ai, bi);
    MPSGraphTensor* p3 = product([g additionWithPrimaryTensor:ar secondaryTensor:ai name:nil],
                                 [g additionWithPrimaryTensor:br secondaryTensor:bi name:nil]);
    MPSGraphTensor* re = [g subtractionWithPrimaryTensor:p1 secondaryTensor:p2 name:nil];
    MPSGraphTensor* im = [g subtractionWithPrimaryTensor:p3 secondaryTensor:p1 name:nil];
    im = [g subtractionWithPrimaryTensor:im secondaryTensor:p2 name:nil];
    return [g complexTensorWithRealTensor:re imaginaryTensor:im name:@"complex_matmul"];
}

// Whether either operand of a product is complex.
inline bool either_complex(MPSGraphTensor* a, MPSGraphTensor* b) {
    return a.dataType == MPSDataTypeComplexFloat32 || b.dataType == MPSDataTypeComplexFloat32;
}

// ``a @ b`` for operands of at least two axes, or nil when the three-product form is not
// eager's for them (a mixed dtype, a vector-shaped or symbolic extent).
inline MPSGraphTensor* complex_matmul_or_nil(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b) {
    const NSUInteger nda = a.shape.count;
    const NSUInteger ndb = b.shape.count;
    if (a.dataType != b.dataType || nda < 2 || ndb < 2 ||
        !complex_product_is_proven(a.shape[nda - 2].longLongValue, b.shape[ndb - 1].longLongValue))
        return nil;
    return complex_matrix_product(g, a, b);
}

// MPSGraph's matmul for real operands, ``complex_matmul_or_nil`` for complex ones.
inline MPSGraphTensor* matmul_of(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b) {
    if (either_complex(a, b))
        return complex_matmul_or_nil(g, a, b);
    return [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:@"matmul"];
}

// The matrix product under ``inner``, ``a @ bT`` with the leading axes flattened: ``matmul_of``,
// except that a complex vector-shaped product (one row or one column) stays MPSGraph's own,
// which eager ``inner`` equals there (measured on complex64, LCD-1295).
inline MPSGraphTensor* inner_matmul_of(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b) {
    const bool vector_shaped = a.shape[0].longLongValue == 1 || b.shape[1].longLongValue == 1;
    if (vector_shaped && either_complex(a, b) && a.dataType == b.dataType)
        return [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    return matmul_of(g, a, b);
}

// ``total / (count + 0j)``.
inline MPSGraphTensor* complex_sum_over_count(MPSGraph* g, MPSGraphTensor* total, double count) {
    MPSGraphTensor* a = [g realPartOfTensor:total name:nil];
    MPSGraphTensor* b = [g imaginaryPartOfTensor:total name:nil];
    MPSGraphTensor* n = [g constantWithScalar:count dataType:a.dataType];
    MPSGraphTensor* zero = zero_splat_like(g, a);
    MPSGraphTensor* den =
        [g constantWithScalar:static_cast<float>(count) * static_cast<float>(count)
                     dataType:a.dataType];
    const auto times = [&](MPSGraphTensor* x, MPSGraphTensor* y) {
        return [g multiplicationWithPrimaryTensor:x secondaryTensor:y name:nil];
    };
    MPSGraphTensor* re = [g additionWithPrimaryTensor:times(a, n)
                                      secondaryTensor:times(b, zero)
                                                 name:nil];
    MPSGraphTensor* im = [g subtractionWithPrimaryTensor:times(b, n)
                                         secondaryTensor:times(a, zero)
                                                    name:nil];
    re = [g divisionWithPrimaryTensor:re secondaryTensor:den name:nil];
    im = [g divisionWithPrimaryTensor:im secondaryTensor:den name:nil];
    return [g complexTensorWithRealTensor:re imaginaryTensor:im name:@"complex_mean"];
}

}  // namespace lucid::compile
