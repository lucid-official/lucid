// lucid/_C/compile/OpEmitters/_OperandChecks.h
//
// What an emitter may ask of its operands before it builds a graph.
#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

namespace lucid::compile {

// True when every operand is a floating graph tensor; false for a nil one.  A
// matrix product or convolution of anything else must be declined: eager
// answers integer operands, and MPSGraph does not decline them, it aborts the
// process.
template <typename... Tensors>
[[maybe_unused]] inline bool all_float_operands(Tensors*... t) {
    return ((t != nil && (t.dataType & MPSDataTypeFloatBit) != 0) && ...);
}

}  // namespace lucid::compile
