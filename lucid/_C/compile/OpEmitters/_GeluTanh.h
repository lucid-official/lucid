// lucid/_C/compile/OpEmitters/_GeluTanh.h
//
// The tanh-approximate GELU as an MPSGraph subgraph, shared by the ``gelu``
// emitter, its VJP and the ``_fused_linear_gelu`` one so all spell the
// backends' formula the same way:
//
//     y = x * s,   s = sigmoid(2u),   u = sqrt(2/pi) * (x + 0.044715 * x^3)
//
// which is ``0.5 x (1 + tanh u)`` without the sum that cancels: at x = -3 that
// sum keeps four digits.  A half ``x`` is run in float32.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

namespace lucid::compile {

// ``x`` in float32 and ``2u`` of it, the pieces the forward and the VJP share.
struct GeluTanhTerms {
    MPSGraphTensor* x;
    MPSGraphTensor* two_u;
};

inline GeluTanhTerms gelu_tanh_terms(MPSGraph* g, MPSGraphTensor* in) {
    const MPSDataType dt = MPSDataTypeFloat32;
    MPSGraphTensor* x = in.dataType == dt ? in : [g castTensor:in toType:dt name:nil];
    MPSGraphTensor* a044 = [g constantWithScalar:0.044715 dataType:dt];
    MPSGraphTensor* k2 = [g constantWithScalar:1.5957691216057308 dataType:dt];  // 2 sqrt(2/pi)
    MPSGraphTensor* x2 = [g multiplicationWithPrimaryTensor:x secondaryTensor:x name:nil];
    MPSGraphTensor* x3 = [g multiplicationWithPrimaryTensor:x2 secondaryTensor:x name:nil];
    MPSGraphTensor* ax3 = [g multiplicationWithPrimaryTensor:a044 secondaryTensor:x3 name:nil];
    MPSGraphTensor* inner = [g additionWithPrimaryTensor:x secondaryTensor:ax3 name:nil];
    return {x, [g multiplicationWithPrimaryTensor:k2 secondaryTensor:inner name:nil]};
}

// ``dy/dx = s + 2 x u' s (1 - s)`` with ``1 - s = sigmoid(-2u)``, in float32.
inline MPSGraphTensor* gelu_tanh_slope(MPSGraph* g, const GeluTanhTerms& t) {
    const auto num = [g](double c) { return [g constantWithScalar:c dataType:MPSDataTypeFloat32]; };
    MPSGraphTensor* x2 = [g multiplicationWithPrimaryTensor:t.x secondaryTensor:t.x name:nil];
    // 2 u' = 2 sqrt(2/pi) (1 + 3 * 0.044715 x^2)
    MPSGraphTensor* du =
        [g multiplicationWithPrimaryTensor:num(1.5957691216057308)
                           secondaryTensor:
                               [g additionWithPrimaryTensor:num(1.0)
                                            secondaryTensor:
                                                [g multiplicationWithPrimaryTensor:num(0.134145)
                                                                   secondaryTensor:x2
                                                                              name:nil]
                                                       name:nil]
                                      name:nil];
    MPSGraphTensor* s = [g sigmoidWithTensor:t.two_u name:nil];
    MPSGraphTensor* rest = [g sigmoidWithTensor:[g negativeWithTensor:t.two_u name:nil] name:nil];
    MPSGraphTensor* tail =
        [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t.x
                                                              secondaryTensor:du
                                                                         name:nil]
                           secondaryTensor:[g multiplicationWithPrimaryTensor:s
                                                              secondaryTensor:rest
                                                                         name:nil]
                                      name:nil];
    return [g additionWithPrimaryTensor:s secondaryTensor:tail name:nil];
}

inline MPSGraphTensor* gelu_tanh_graph(MPSGraph* g, MPSGraphTensor* in, NSString* name) {
    const GeluTanhTerms t = gelu_tanh_terms(g, in);
    // A NaN ``x`` stays one through the product.
    MPSGraphTensor* y = [g multiplicationWithPrimaryTensor:t.x
                                           secondaryTensor:[g sigmoidWithTensor:t.two_u name:nil]
                                                      name:name];
    return in.dataType == t.x.dataType ? y : [g castTensor:y toType:in.dataType name:nil];
}

}  // namespace lucid::compile
