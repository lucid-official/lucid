// lucid/_C/compile/ComplexOperands.h
//
// Which lowerings take a complex operand (LCD-1181).
//
// MPSGraph's verifier does not decline a complex tensor an op has no kernel
// for — it aborts the process (``mps.cumulative_sum``, ``mps_sort``,
// ``tile``, every pooling and normalisation op), which no caller
// can catch — and several kernels it does run answer with other values than
// eager (``clamp``, ``tanh``, a division by a tiny denominator).  So an op is
// lowered with a complex operand or result only when it is declared here, and
// an emitter nobody declared is refused: the trace then runs eagerly, like any
// other the builder cannot lower.
//
// A name is declared after its compiled result was measured equal to eager on
// complex64 — for an elementwise op including zeros, parts near the float32
// limits, tiny parts and non-finite ones.
// ``lucid/test/unit/compile/test_complex_operands_compiled.py`` holds every
// name here to a case that proves it.
//
// No backward is declared: no manual VJP was measured right for a complex
// operand, and MPSGraph's autodiff is not either, so a gradient that has to
// cross a complex value runs eagerly.
//
// Objective-C++ only.

#pragma once

#include <string>
#include <string_view>
#include <unordered_set>

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "../core/Dtype.h"
#include "OpEmitters/OpEmitter.h"
#include "TraceIR.h"

namespace lucid::compile {

// Whether a value ``node`` reads or produces is complex.  Inputs are read from
// what the builder has bound, so a parameter or a feed counts like any other.
inline bool touches_complex(const BuilderContext& ctx, const OpNode& node) {
    for (const auto& meta : node.outputs)
        if (is_complex(meta.dtype))
            return true;
    for (const TensorId id : node.inputs) {
        auto* t = (__bridge MPSGraphTensor*)ctx.resolve(id);
        if (t != nil && t.dataType == MPSDataTypeComplexFloat32)
            return true;
    }
    return false;
}

// Why the forward lowering of ``node`` must not be emitted, or empty when it may.
inline std::string complex_refusal(const BuilderContext& ctx, const OpNode& node) {
    static const std::unordered_set<std::string_view> kForward{
        // elementwise arithmetic and math
        "add",
        "sub",
        "mul",
        "neg",
        "square",
        "exp",
        "isnan",
        "isinf",
        "isfinite",
        "equal",
        "not_equal",
        "where",
        "masked_fill",
        "astype",
        // the lanes
        "complex",
        "real",
        "imag",
        "conj",
        "view_as_real",
        "view_as_complex",
        // reductions and products
        "sum",
        // ``mean``, ``matmul``, ``inner`` and ``outer`` form eager's values
        // (_ComplexProduct.h); shapes it does not answer are declined.
        "mean",
        "prod",
        "matmul",
        "dot",
        "inner",
        "outer",
        "trace",
        // fills and data movement
        "zeros",
        "ones",
        "full",
        "reshape",
        "squeeze",
        "unsqueeze",
        "permute",
        "contiguous",
        "broadcast_to",
        "flip",
        "roll",
        "tril",
        "triu",
        "diagonal",
        "pad",
        "repeat",
        "split",
        "split_at",
        "unbind",
        "concatenate",
        "stack",
        "unfold_dim",
        "meshgrid",
    };
    if (!touches_complex(ctx, node))
        return {};
    bool proven = kForward.count(node.name) != 0;
    // A cast to bool loses a tiny lane, which eager keeps as true.
    if (proven && node.name == "astype")
        for (const auto& meta : node.outputs)
            proven = proven && meta.dtype != Dtype::Bool;
    if (proven)
        return {};
    return "op '" + node.name + "' has a complex operand, which its lowering is not proven for";
}

}  // namespace lucid::compile
