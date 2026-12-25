// lucid/_C/compile/OpEmitters/_Tanh.h
//
// ``tanh`` for a compiled graph (LCD-1191).  MPSGraph's own ``tanh`` answers 0
// for 1e-9, is 40% off at 1e-7, drops the sign of -0, and past 9 answers
// 1 - 2^-24 or 1 + 2^-23 instead of 1, so that ``1 - y^2`` is not 0.  Its
// ``sinh`` and ``cosh`` have none of that, so with c = x held to [-20, 20]:
//
//     tanh(x) = sinh(c) / cosh(c)
//
// within 2.3e-7 relative in float32, exactly +-1 from 8.4 on, and -0 at -0.  The bound
// keeps ``cosh(c)^2``, which autodiff divides by, finite.
//
// The graph is short on purpose.  A blend of two accurate branches (24 nodes)
// overflows the kernel MPSGraph fuses a recurrent step into: a compiled GRU
// then ran 2-3.5x slower, behind eager.  This one adds about a quarter to it.
// There is no ``select`` either: ``tanh`` and ``gelu`` are on
// ``kAutodiffSafeOps`` (MpsBuilder.mm), and MPSGraph's autodiff aborts the
// process on a select over a comparison.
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
    MPSGraphTensor* c = [g minimumWithPrimaryTensor:[g maximumWithPrimaryTensor:v
                                                                secondaryTensor:num(-20.0)
                                                                           name:nil]
                                    secondaryTensor:num(20.0)
                                               name:nil];
    MPSGraphTensor* y = [g divisionWithPrimaryTensor:[g sinhWithTensor:c name:nil]
                                     secondaryTensor:[g coshWithTensor:c name:nil]
                                                name:nil];
    return out == dt ? y : [g castTensor:y toType:out name:nil];
}

// ``tanh(x)``, NaN where ``x`` is.
inline MPSGraphTensor* tanh_graph(MPSGraph* g, MPSGraphTensor* x) {
    return keep_nan_of(g, tanh_of_non_nan(g, x), x);
}

}  // namespace lucid::compile
