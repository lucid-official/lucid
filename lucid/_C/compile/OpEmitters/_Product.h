// lucid/_C/compile/OpEmitters/_Product.h
//
// The one place the compiled graph forms a matrix product (LCD-1319).  MPSGraph fails an
// assertion in ``MPSRuntimeCanonicalization``, ending the process, on a float32 product of
// two matrices whose LEFT operand comes from a reshape or squeeze that took an axis away from
// a tensor with a unit axis somewhere (a symbolic one counts), where the result is then
// transposed and reshaped (macOS 27.3).  The right operand does not matter; gradient graphs
// meet it too.  An identity node on the left operand avoids it; a multiplication by one does
// not, MPSGraph folds it away first.
//
// Measured on an M1 Pro: ``(1, 6, 6) -> (6, 6)``, ``(1, 1, 6, 6) -> (6, 6)``, a squeeze of
// an axis, a symbolic dimension, a detour through ``(36,)``, and a unit axis first moved back
// (``(6, 1, 6) -> (6, 6)`` or ``(6, 6, 1) -> (6, 6)`` behind ``(1, 6, 6)``) all abort, with
// transposes or ``* 1`` in between or without.  ``(36,) -> (6, 6)``, ``(1, 36) -> (6, 6)``
// and ``(2, 3, 6) -> (6, 6)`` do not.  Which axis was the unit one is not followed, and some
// ops in between protect where others do not, so the test below looks through every op.
//
// The node costs about 30 us per product per call and keeps MPSGraph from fusing, so it is
// emitted only where the left operand can have lost a unit axis.
//
// Every emitter and VJP calls ``matrix_product`` in place of MPSGraph's method.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <objc/runtime.h>

#include <vector>

namespace lucid::compile {

// Associated-object key under which a tensor keeps the answer below.
inline char kDroppedUnitKey = 0;

// Whether ``in`` to ``out`` takes a rank away from a tensor with a unit (or symbolic) axis.
inline bool drops_unit_axis(MPSGraphTensor* in, MPSGraphTensor* out) {
    NSArray<NSNumber*>* shape = in.shape;
    if (shape == nil || out.shape == nil)
        return true;
    if (shape.count <= out.shape.count)
        return false;
    for (NSNumber* extent in shape)
        if (extent.longValue == 1 || extent.longValue < 0)
            return true;
    return false;
}

// Whether any op that leads to ``tensor`` did that.  The answer is kept on each tensor, so
// the whole build visits an edge a bounded number of times.
inline bool follows_a_dropped_unit(MPSGraphTensor* tensor) {
    std::vector<MPSGraphTensor*> pending{tensor};
    while (!pending.empty()) {
        MPSGraphTensor* t = pending.back();
        if (objc_getAssociatedObject(t, &kDroppedUnitKey) != nil) {
            pending.pop_back();
            continue;
        }
        bool dropped = false;
        bool waiting = false;
        for (MPSGraphTensor* in in t.operation.inputTensors) {
            NSNumber* known = objc_getAssociatedObject(in, &kDroppedUnitKey);
            if (drops_unit_axis(in, t) || known.boolValue) {
                dropped = true;
                break;
            }
            if (known == nil) {
                pending.push_back(in);
                waiting = true;
            }
        }
        if (waiting && !dropped)
            continue;
        objc_setAssociatedObject(t, &kDroppedUnitKey, @(dropped),
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        if (!waiting)
            pending.pop_back();
    }
    return [objc_getAssociatedObject(tensor, &kDroppedUnitKey) boolValue];
}

// ``a @ b``, as ``matrixMultiplicationWithPrimaryTensor:secondaryTensor:name:``.
inline MPSGraphTensor*
matrix_product(MPSGraph* g, MPSGraphTensor* a, MPSGraphTensor* b, NSString* name) {
    if (a.shape.count == 2 && b.shape.count == 2 && follows_a_dropped_unit(a))
        a = [g identityWithTensor:a name:nil];
    return [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:name];
}

}  // namespace lucid::compile
