// lucid/_C/compile/OpEmitters/_Softplus.h
//
// ``softplus`` as an MPSGraph subgraph, shared by the forward emitter and the
// ``mish`` VJP so both read the same small values.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "_CancellingSums.h"

namespace lucid::compile {

// ``log(1 + e^x)`` as the eager kernels write it, ``max(x, 0) +
// log1p(e^-|x|)``: nothing overflows.  MPSGraph has no log1p, so it is
// Kahan's ratio again, with the sum committed (_CancellingSums.h).
inline MPSGraphTensor* softplus_graph(MPSGraph* g, MPSGraphTensor* x) {
    MPSDataType dt = x.dataType;
    MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
    MPSGraphTensor* neg_abs = [g negativeWithTensor:[g absoluteWithTensor:x name:nil] name:nil];
    MPSGraphTensor* m = [g exponentWithTensor:neg_abs name:nil];
    MPSGraphTensor* u = commit_rounding(g, [g additionWithPrimaryTensor:one
                                                        secondaryTensor:m
                                                                   name:nil]);
    MPSGraphTensor* d = [g subtractionWithPrimaryTensor:u secondaryTensor:one name:nil];
    MPSGraphTensor* kahan = [g multiplicationWithPrimaryTensor:[g logarithmWithTensor:u name:nil]
                                               secondaryTensor:[g divisionWithPrimaryTensor:m
                                                                            secondaryTensor:d
                                                                                       name:nil]
                                                          name:nil];
    MPSGraphTensor* log1p = [g selectWithPredicateTensor:[g equalWithPrimaryTensor:d
                                                                   secondaryTensor:zero
                                                                              name:nil]
                                     truePredicateTensor:m
                                    falsePredicateTensor:kahan
                                                    name:nil];
    return [g additionWithPrimaryTensor:[g maximumWithPrimaryTensor:x secondaryTensor:zero name:nil]
                        secondaryTensor:log1p
                                   name:nil];
}

}  // namespace lucid::compile
