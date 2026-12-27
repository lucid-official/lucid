// lucid/_C/compile/OpEmitters/linalg/Matmul.mm
//
// Two-input matrix-multiplication emitter.  Pulled out of the
// elementwise/Arith.mm bucket so it lives next to the rest of the
// linear-algebra primitives (Linear / Inner / Outer / Tensordot /
// MatrixOps).
//
// Engine schema: ``matmul`` (lucid/_C/ops/bfunc/Matmul.cpp).

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <memory>
#include <string_view>

#include "../OpEmitter.h"
#include "../_AttentionProduct.h"
#include "../_ComplexProduct.h"
#include "../_SignedZero.h"

namespace lucid::compile {

namespace {

// Whether both operands are of a floating (or complex) dtype.
bool both_floating(MPSGraphTensor* a, MPSGraphTensor* b) {
    return (a.dataType & MPSDataTypeFloatBit) && (b.dataType & MPSDataTypeFloatBit);
}

class MatmulEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "matmul"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() != 2 || node.outputs.empty())
            return false;
        TensorId a_id = node.inputs[0];
        TensorId b_id = node.inputs[1];
        if (a_id < 0 || b_id < 0)
            return false;
        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* a_t = (__bridge MPSGraphTensor*)ctx.resolve(a_id);
        MPSGraphTensor* b_t = (__bridge MPSGraphTensor*)ctx.resolve(b_id);
        if (graph == nil || a_t == nil || b_t == nil)
            return false;
        // Eager multiplies integer matrices; MPSGraph's matmul does not decline
        // them, it aborts the process ("'mps.matmul' op operand #0 must be
        // tensor of floating point values").  ``matrix_power`` on an integer
        // matrix traces as exactly this.
        if (!both_floating(a_t, b_t))
            return false;

        // Attention value-projection workaround (_AttentionProduct.h).
        if ((guards_weights(ctx, a_id) || guards_weights(ctx, b_id)) && a_t.shape.count >= 2 &&
            b_t.shape.count >= 2) {
            ctx.bind(node.outputs[0].id,
                     (__bridge void*)transposed_product(graph, a_t, b_t, @"matmul"));
            return true;
        }

        a_t = materialize_matmul_splat(graph, a_t, is_const_splat(ctx, a_id));
        b_t = materialize_matmul_splat(graph, b_t, is_const_splat(ctx, b_id));

        MPSGraphTensor* y = matmul_of(graph, a_t, b_t);
        if (y == nil)
            return false;
        ctx.bind(node.outputs[0].id, (__bridge void*)y);
        return true;
    }
};

struct MatmulEmitterRegistrar {
    MatmulEmitterRegistrar() { register_emitter(std::make_unique<MatmulEmitter>()); }
};

[[maybe_unused]] static const MatmulEmitterRegistrar g_matmul_registrar;

}  // namespace

}  // namespace lucid::compile
