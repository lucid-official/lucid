// lucid/_C/compile/OpEmitters/_AttentionProduct.h
//
// The matrix product that reads attention weights.  On an affected GPU MPSGraph matches
// ``softmax(...) @ V`` onto a fused-attention kernel that gives wrong values, so every
// emitter of a product the builder found reading weights asks here and emits the transposed
// form (LCD-1295).  ``BuilderContext::reads_attention_weights`` holds those products' outputs.
//
// Fused, and guarded: ``matmul`` (which ``bmm``, ``mv``, ``einsum``, the ``addmm`` family
// and ``multi_dot`` record), ``linear``, and ``inner`` / ``tensordot`` where flattening
// leaves the weights' own rows.  SDPA guards its own product.  Not fused, so left plain
// (timed on an M1 Pro, macOS 27.3): a contraction flattening two or more batch axes,
// weights as the second operand, ``matrix_power``, ``bilinear`` and ``affine_grid``.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <vector>

#include "../TraceIR.h"
#include "OpEmitter.h"

namespace lucid::compile {

// Whether the product ``node`` has to keep MPSGraph from fusing it.
inline bool guards_product(const BuilderContext& ctx, const OpNode& node) {
    return apply_attention_workaround() && ctx.reads_attention_weights(node.outputs[0].id);
}

// The same for a contraction over ``axes`` of its first operand, of ``shape``.  It is the
// weights' own product only over the last axis alone, with at most one leading extent above
// one: flattening two batch axes into the rows kept MPSGraph from fusing.
inline bool guards_contraction(const BuilderContext& ctx,
                               const OpNode& node,
                               NSArray<NSNumber*>* shape,
                               const std::vector<std::int64_t>& axes) {
    const auto rank = static_cast<std::int64_t>(shape.count);
    if (!guards_product(ctx, node) || axes.size() != 1 || (axes[0] + rank) % rank != rank - 1)
        return false;
    int rows = 0;
    for (std::int64_t d = 0; d + 1 < rank; ++d)
        rows += shape[static_cast<NSUInteger>(d)].longLongValue != 1;
    return rows <= 1;
}

// ``a @ b`` for operands of at least two axes, written ``(bᵀ @ aᵀ)ᵀ``: the product's direct
// operands are then transposes, which MPSGraph does not match.  The same values, at the
// cost of the transposes.
//
// Each operand passes through an identity node.  Without it MPSGraph's canonicalization
// failed an assertion and ended the process where one operand had been reshaped from a
// leading unit dimension and the result was reshaped back to one (macOS 27.3).
inline MPSGraphTensor*
transposed_product(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b, NSString* name) {
    const auto swapped = [&](MPSGraphTensor* t, NSString* label) {
        const auto rank = static_cast<NSInteger>(t.shape.count);
        return [g transposeTensor:t dimension:rank - 1 withDimension:rank - 2 name:label];
    };
    const auto operand = [&](MPSGraphTensor* t) {
        return [g identityWithTensor:swapped(t, nil) name:nil];
    };
    MPSGraphTensor* product = [g matrixMultiplicationWithPrimaryTensor:operand(b)
                                                       secondaryTensor:operand(a)
                                                                  name:@"matmul_attn"];
    return swapped(product, name);
}

// The product of a contraction flattened to ``a @ b``: transposed where
// ``guards_contraction`` holds, ``plain``'s otherwise (which may be nil).
inline MPSGraphTensor*
contraction_product(const BuilderContext& ctx,
                    const OpNode& node,
                    NSArray<NSNumber*>* shape,
                    const std::vector<std::int64_t>& axes,
                    MPSGraph* g,
                    MPSGraphTensor* a,
                    MPSGraphTensor* b,
                    MPSGraphTensor* (*plain)(MPSGraph*, MPSGraphTensor*, MPSGraphTensor*)) {
    if (guards_contraction(ctx, node, shape, axes))
        return transposed_product(g, a, b, nil);
    return plain(g, a, b);
}

}  // namespace lucid::compile
