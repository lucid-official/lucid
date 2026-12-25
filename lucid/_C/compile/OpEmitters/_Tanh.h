// lucid/_C/compile/OpEmitters/_Tanh.h
//
// ``tanh`` for a compiled graph (LCD-1191).  MPSGraph's own ``tanh`` answers 0
// for 1e-9, is 40% off at 1e-7 and drops the sign of -0.  On a positive
// argument past 9 it answers 1 - 2^-24 or 1 + 2^-23 instead of 1, so that
// ``1 - y^2`` is not 0.  On a negative argument past 0.5 it is as good as
// eager's.  So, with s = x held to [-1/2, 1/2] and u = s^2:
//
//     |x| <  0.5:  s (945 + 105u + u^2) / (945 + 420u + 15u^2)
//     |x| >= 0.5:  -sign(x) tanh(-|x|)
//
// (the first is the [5/4] Pade approximant, within 1e-9 of ``tanh`` there).
//
// The two are blended by a 0 / 1 weight, not picked by a ``select``: ``tanh``
// and ``gelu`` are on ``kAutodiffSafeOps`` (MpsBuilder.mm), and MPSGraph's
// autodiff aborts the process on a select over a comparison.  ``floor``'s
// gradient is zeros, so the weight is a constant to it.  Every factor is
// finite for an infinite ``x``, so the unused term is a signed 0, never NaN,
// and a -0 stays one.
//
// A half ``x`` is run in float32: the quotient rule autodiff applies to the
// ratio cancels, which in half precision is noise larger than the slope.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "_NanPropagation.h"

namespace lucid::compile {

// ``tanh(x)`` for a caller whose own arithmetic keeps a NaN ``x`` (``gelu``
// multiplies by it); a NaN here gives a finite answer.
inline MPSGraphTensor* tanh_of_non_nan(MPSGraph* g, MPSGraphTensor* x) {
    const MPSDataType out = x.dataType;
    const MPSDataType dt = MPSDataTypeFloat32;
    MPSGraphTensor* v = out == dt ? x : [g castTensor:x toType:dt name:nil];
    const auto num = [g](double c) { return [g constantWithScalar:c dataType:MPSDataTypeFloat32]; };
    const auto mul = [g](MPSGraphTensor* a, MPSGraphTensor* b) {
        return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    };
    const auto add = [g](MPSGraphTensor* a, MPSGraphTensor* b) {
        return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
    };
    const auto sub = [g](MPSGraphTensor* a, MPSGraphTensor* b) {
        return [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil];
    };
    const auto at_least = [g, num](MPSGraphTensor* a, double c) {
        return [g maximumWithPrimaryTensor:a secondaryTensor:num(c) name:nil];
    };
    const auto at_most = [g, num](MPSGraphTensor* a, double c) {
        return [g minimumWithPrimaryTensor:a secondaryTensor:num(c) name:nil];
    };
    MPSGraphTensor* mag = [g absoluteWithTensor:v name:nil];

    // 1 from |x| = 0.5 on, 0 below.
    MPSGraphTensor* large = [g floorWithTensor:at_most(mul(mag, num(2.0)), 1.0) name:nil];

    MPSGraphTensor* s = at_most(at_least(v, -0.5), 0.5);
    MPSGraphTensor* u = mul(s, s);
    MPSGraphTensor* p = add(num(945.0), mul(u, add(num(105.0), u)));
    MPSGraphTensor* q = add(num(945.0), mul(u, add(num(420.0), mul(u, num(15.0)))));
    MPSGraphTensor* small = mul(mul(s, [g divisionWithPrimaryTensor:p secondaryTensor:q name:nil]),
                                sub(num(1.0), large));

    // ``sign`` and the floor under ``|x|`` are flat from 0.25 on, so neither
    // puts a tie, and half a gradient, at the switch.
    MPSGraphTensor* sign = mul(at_most(at_least(v, -0.25), 0.25), num(4.0));
    MPSGraphTensor* negative = [g tanhWithTensor:[g negativeWithTensor:at_least(mag, 0.25) name:nil]
                                            name:nil];
    MPSGraphTensor* y = sub(small, mul(mul(sign, negative), large));
    return out == dt ? y : [g castTensor:y toType:out name:nil];
}

// ``tanh(x)``, NaN where ``x`` is.
inline MPSGraphTensor* tanh_graph(MPSGraph* g, MPSGraphTensor* x) {
    return keep_nan_of(g, tanh_of_non_nan(g, x), x);
}

}  // namespace lucid::compile
