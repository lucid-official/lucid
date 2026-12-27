// lucid/_C/compile/OpEmitters/_Product.h
//
// The one place the compiled graph forms a matrix product (LCD-1319).  MPSGraph fails an
// assertion in ``MPSRuntimeCanonicalization``, ending the process, on a float32 product of
// two matrices whose LEFT operand comes from a reshape that removed a leading unit dimension,
// where the result is then transposed and reshaped (macOS 27.3).  The right operand does not
// matter; gradient graphs meet it too.  An identity node on the left operand avoids it; a
// multiplication by one does not, MPSGraph folds it away first.
//
// Measured on an M1 Pro: ``(1, 6, 6) -> (6, 6)``, ``(1, 1, 6, 6) -> (6, 6)``, a squeeze of
// the leading axis, a symbolic leading dimension and a detour through ``(36,)`` all abort,
// with transposes or ``* 1`` in between or without.  ``(36,) -> (6, 6)``, ``(1, 36) ->
// (6, 6)`` and ``(2, 3, 6) -> (6, 6)`` do not.  Some ops in between protect and some do not,
// so the test below looks through every op.
//
// The node costs about 30 us per product per call and keeps MPSGraph from fusing, so it is
// emitted only where the left operand can have lost a leading unit dimension.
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

// Whether ``in`` to ``out`` takes a leading unit (or symbolic) dimension away with a rank.
inline bool drops_leading_unit(MPSGraphTensor* in, MPSGraphTensor* out) {
    NSArray<NSNumber*>* shape = in.shape;
    if (shape == nil || out.shape == nil)
        return true;
    if (shape.count <= out.shape.count)
        return false;
    const long lead = shape[0].longValue;
    return lead == 1 || lead < 0;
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
            if (drops_leading_unit(in, t) || known.boolValue) {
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
        objc_setAssociatedObject(
            t, &kDroppedUnitKey, @(dropped), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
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
