// lucid/_C/compile/OpEmitters/_Product.h
//
// The one place the compiled graph forms a matrix product (LCD-1319).  MPSGraph fails an
// assertion in ``MPSRuntimeCanonicalization``, ending the process, on a float32 product of
// two matrices where the left one was reshaped from a leading unit dimension and the result
// is transposed and reshaped, forward or in a gradient graph (macOS 27.3).  An identity
// node on the operands keeps the canonicalization from moving the transpose across the
// reshapes; a multiplication by one does not, MPSGraph folds it away first.  Only products
// of rank 2 met it, so products of higher rank are left as they were.
//
// Every emitter and VJP calls ``matrix_product`` in place of MPSGraph's method.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

namespace lucid::compile {

// ``a @ b``, as ``matrixMultiplicationWithPrimaryTensor:secondaryTensor:name:``.
inline MPSGraphTensor*
matrix_product(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b, NSString* name) {
    if (a.shape.count == 2 && b.shape.count == 2) {
        a = [g identityWithTensor:a name:nil];
        b = [g identityWithTensor:b name:nil];
    }
    return [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:name];
}

}  // namespace lucid::compile
