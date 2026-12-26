// lucid/_C/compile/OpEmitters/Reduction.mm
//
// Reduction emitters — sum / mean / max / min / prod / var / p_norm.
//
// All require the ``dims`` (vector<int64>) + ``keepdim`` (bool)
// attributes that :file:`kernel/ReduceKernel.h`'s forward path
// reports via :func:`OpScopeFull::set_attr`.  Op names match the
// engine schemas in :file:`ops/ufunc/Reductions.cpp` ("sum", "mean",
// "max", "min").
//
// MPSGraph builders used:
//   - reductionSumWithTensor:axes:name:
//   - reductionMeanWithTensor:axes:name:
//
// ``keepdim=false`` collapses the reduced axes; MPSGraph's builders
// always keep size-1 axes, so a trailing reshape to the trace's
// recorded output shape handles the squeeze.

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <memory>
#include <string_view>
#include <variant>
#include <vector>

#include "../OpEmitter.h"
#include "../_AttrHelpers.h"
#include "../_ComplexProduct.h"
#include "../_ReduceCanon.h"
#include "../_ScaledPNorm.h"
#include "../_SignedZero.h"

namespace lucid::compile {

namespace {

// ``result`` (a reduction at a fused rank, reduced axes kept at 1) bound to the
// node's output on the trace's shape.  The leading dim stays symbolic when the
// batch survives the reduction.
inline bool bind_reduced_to_output(BuilderContext& ctx,
                                   MPSGraph* graph,
                                   MPSGraphTensor* result,
                                   const OpNode& node,
                                   const ReduceLayout& layout) {
    if (result == nil)
        return false;
    NSMutableArray<NSNumber*>* target =
        [NSMutableArray arrayWithArray:shape_to_ns(node.outputs[0].shape)];
    if (layout.symbolic_lead_kept && target.count > 0)
        target[0] = @(-1);
    result = [graph reshapeTensor:result withShape:target name:@"reduce_fused_out"];
    ctx.bind(node.outputs[0].id, (__bridge void*)(result));
    return true;
}

// A rank-5+ input is reduced at its canonical lower rank (LCD-918): the
// reduction runs over fused blocks and one reshape lands the result on the
// trace's output shape, so no rank-5+ tensor is left for MPSGraph to run.
template <class BuilderBlock>
inline bool emit_canonical_reduce(BuilderContext& ctx,
                                  MPSGraph* graph,
                                  MPSGraphTensor* x_t,
                                  const OpNode& node,
                                  const ReduceLayout& layout,
                                  BuilderBlock builder) {
    MPSGraphTensor* fused = [graph reshapeTensor:x_t
                                       withShape:shape_to_ns(layout.merged_in)
                                            name:@"reduce_canon_in"];
    return bind_reduced_to_output(
        ctx, graph, builder(graph, fused, shape_to_ns(layout.merged_axes)), node, layout);
}

// A reduction whose fused layout is still rank >= 5 runs one reduced block at a
// time, each at rank 3 (LCD-921; ``reduce_block_steps`` in ``_ReduceCanon.h``).
// ``builder`` must compose over equal-sized groups (sum, mean, max, min).
template <class BuilderBlock>
inline bool emit_blockwise_reduce(BuilderContext& ctx,
                                  MPSGraph* graph,
                                  MPSGraphTensor* x_t,
                                  const OpNode& node,
                                  const ReduceLayout& layout,
                                  BuilderBlock builder) {
    MPSGraphTensor* cur = x_t;
    for (const ReduceStep& step : reduce_block_steps(layout)) {
        cur = [graph reshapeTensor:cur
                         withShape:shape_to_ns({step.pre, step.size, step.post})
                              name:@"reduce_block_in"];
        cur = builder(graph, cur, @[ @1 ]);
        if (cur == nil)
            return false;
    }
    return bind_reduced_to_output(ctx, graph, cur, node, layout);
}

// Whether a reduction may be applied one reduced block at a time.
enum class Composes : bool { No = false, Yes = true };

// The reduction as the trace recorded it, at the input's own rank.
//
// MPSGraph's reductions keep the reduced axes at size 1, so with
// ``keepdim=false`` the result is reshaped to the trace's output shape:
// a tensor bound to a trace id must have exactly that shape, or the first
// op that broadcasts it against a lower-rank operand promotes its result
// (``(4,) + (1,1)`` is ``(1,4)``) and everything downstream is built from
// the wrong rank.
//
// A full reduction (empty trace shape) used to stay ``(1,..,1)`` so that
// ``gradientForPrimaryTensor:`` could chain through a loss; that
// differentiation now goes through a rank-1 alias made where the loss is
// handed to it (``autodiff_primary`` in ``MpsBuilder.mm``).
template <class BuilderBlock>
inline bool emit_plain_reduce(BuilderContext& ctx,
                              MPSGraph* graph,
                              MPSGraphTensor* x_t,
                              const OpNode& node,
                              const std::vector<std::int64_t>& dims,
                              bool keepdim,
                              BuilderBlock builder) {
    MPSGraphTensor* reduced = builder(graph, x_t, shape_to_ns(dims));
    const auto& out_shape = node.outputs[0].shape;
    if (!keepdim) {
        if (out_shape.empty()) {
            reduced = [graph reshapeTensor:reduced withShape:@[] name:@"reduce_scalar"];
        } else {
            // Dynamic-batch-aware squeeze: a reduction over non-batch axes keeps the
            // symbolic (-1) batch, so pin it -1 in the target instead of the
            // trace-time concrete value (which would abort the MLIR pass).  nil =
            // symbolic batch not provably at dim 0 → bail (compile falls back).
            reduced = reshape_dynamic_aware(graph, reduced, out_shape, @"reduce_squeeze");
        }
    }
    if (reduced == nil)
        return false;
    ctx.bind(node.outputs[0].id, (__bridge void*)(reduced));
    return true;
}

template <class BuilderBlock>
inline bool emit_reduce(BuilderContext& ctx,
                        const OpNode& node,
                        BuilderBlock builder,
                        Composes composes = Composes::No) {
    if (node.inputs.size() != 1 || node.outputs.empty() || node.inputs[0] < 0)
        return false;

    // Required attrs.
    auto dims_it = node.attrs.find("dims");
    auto kd_it = node.attrs.find("keepdim");
    if (dims_it == node.attrs.end() || kd_it == node.attrs.end())
        return false;
    const auto* dims = std::get_if<std::vector<std::int64_t>>(&dims_it->second);
    const auto* keepdim = std::get_if<bool>(&kd_it->second);
    if (dims == nullptr || keepdim == nullptr)
        return false;

    MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
    MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[0]);
    if (x_t == nil || graph == nil)
        return false;

    x_t = promote_to_float_output(graph, x_t, node);

    if (auto layout = fused_reduce_layout(shape_of_mps(x_t), *dims)) {
        if (composes == Composes::Yes && layout->merged_in.size() >= kReduceCanonMinRank)
            return emit_blockwise_reduce(ctx, graph, x_t, node, *layout, builder);
        if (layout->merged_in.size() < shape_of_mps(x_t).size())
            return emit_canonical_reduce(ctx, graph, x_t, node, *layout, builder);
    }
    return emit_plain_reduce(ctx, graph, x_t, node, *dims, *keepdim, builder);
}

class SumEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "sum"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_reduce(ctx, node, [](MPSGraph* g, MPSGraphTensor* x,
                                          NSArray<NSNumber*>* axes) {
            return [g reductionSumWithTensor:x axes:axes name:@"sum"];
        }, Composes::Yes);
    }
};

class MeanEmitter final : public OpEmitter {
    // The sum's lowering, then eager's quotient by the number of elements summed.
    bool emit_complex_mean(BuilderContext& ctx, const OpNode& node, MPSGraphTensor* x) {
        const auto dims_it = node.attrs.find("dims");
        if (dims_it == node.attrs.end() || node.outputs.empty())
            return false;
        const auto* dims = std::get_if<std::vector<std::int64_t>>(&dims_it->second);
        if (dims == nullptr)
            return false;
        const std::int64_t rank = static_cast<std::int64_t>(x.shape.count);
        std::vector<bool> reduced(static_cast<std::size_t>(rank), dims->empty());
        for (const std::int64_t d : *dims) {
            const std::int64_t axis = d < 0 ? d + rank : d;
            if (axis < 0 || axis >= rank)
                return false;
            reduced[static_cast<std::size_t>(axis)] = true;
        }
        double count = 1.0;
        for (std::int64_t i = 0; i < rank; ++i) {
            if (!reduced[static_cast<std::size_t>(i)])
                continue;
            const std::int64_t extent = x.shape[static_cast<NSUInteger>(i)].longLongValue;
            if (extent < 0)  // a symbolic batch: the count is not known here
                return false;
            count *= static_cast<double>(extent);
        }
        const bool summed = emit_reduce(
            ctx, node,
            [](MPSGraph* g, MPSGraphTensor* v, NSArray<NSNumber*>* axes) {
                return [g reductionSumWithTensor:v axes:axes name:@"complex_mean_sum"];
            },
            Composes::Yes);
        if (!summed)
            return false;
        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        auto* total = (__bridge MPSGraphTensor*)ctx.resolve(node.outputs[0].id);
        if (graph == nil || total == nil)
            return false;
        ctx.bind(node.outputs[0].id, (__bridge void*)complex_sum_over_count(graph, total, count));
        return true;
    }

public:
    std::string_view op_name() const override { return "mean"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (!node.inputs.empty()) {
            auto* x = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[0]);
            if (x != nil && x.dataType == MPSDataTypeComplexFloat32)
                return emit_complex_mean(ctx, node, x);
        }
        return emit_reduce(ctx, node, [](MPSGraph* g, MPSGraphTensor* x,
                                          NSArray<NSNumber*>* axes) {
            MPSGraphTensor* m = [g meanOfTensor:x axes:axes name:@"mean"];
            if (m != nil && (m.dataType & MPSDataTypeFloatBit) != 0) {
                m = sub_pos_zero(g, m, [g constantWithScalar:0.0 dataType:m.dataType]);
            }
            return m;
        }, Composes::Yes);
    }
};

// max / min: a slice holding a NaN reduces to NaN, as eager's does.  The
// plain ``reductionMaximum`` skips NaN — ``[1, nan, 1]`` gave 1 and an
// all-NaN slice -inf — so a compiled loss was finite where eager's is NaN,
// and the max VJP's tie mask picked elements eager's does not (LCD-865).
// An integer or bool input holds no NaN and keeps the plain reduction.
template <bool IS_MAX>
class ExtremumReduceEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return IS_MAX ? "max" : "min"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_reduce(ctx, node, [](MPSGraph* g, MPSGraphTensor* x, NSArray<NSNumber*>* axes) {
            NSString* name = IS_MAX ? @"max" : @"min";
            if ((x.dataType & MPSDataTypeFloatBit) == 0)
                return IS_MAX ? [g reductionMaximumWithTensor:x axes:axes name:name]
                              : [g reductionMinimumWithTensor:x axes:axes name:name];
            return IS_MAX ? [g reductionMaximumPropagateNaNWithTensor:x axes:axes name:name]
                          : [g reductionMinimumPropagateNaNWithTensor:x axes:axes name:name];
        }, Composes::Yes);
    }
};

class ProdEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "prod"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_reduce(ctx, node, [](MPSGraph* g, MPSGraphTensor* x,
                                          NSArray<NSNumber*>* axes) {
            return [g reductionProductWithTensor:x axes:axes name:@"prod"];
        });
    }
};

// var — biased variance (matches ``var_op`` semantics; the ``unbiased``
// branch is composed on top in eager Python via ``var · n/(n-1)`` and
// shows up as a separate ``mul`` node in the trace).
class VarEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "var"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_reduce(ctx, node, [](MPSGraph* g, MPSGraphTensor* x,
                                          NSArray<NSNumber*>* axes) {
            return [g varianceOfTensor:x axes:axes name:@"var"];
        });
    }
};

// ``r`` (a ``p_norm`` at ``work``'s rank, the reduced axes at size 1) on the shape the
// trace recorded for the node; nil when a symbolic batch is not provably at dim 0
// (the compile falls back).
MPSGraphTensor* land_p_norm_result(MPSGraph* g,
                                   MPSGraphTensor* r,
                                   const ReduceWork& work,
                                   const OpNode& node) {
    const Shape& out_shape = node.outputs[0].shape;
    if (work.canonical())
        return [g reshapeTensor:r withShape:shape_to_ns(out_shape) name:@"p_norm_out"];
    if (flag_attr(node, "keepdims", false))
        return r;
    return reshape_dynamic_aware(g, r, out_shape, @"p_norm_out");
}

// p_norm — the entrywise p-norm of a finite ``p > 0`` other than 1 that eager Metal
// answers with the scaled kernel (``backend/gpu/PNorm.h``), spelled out as the same
// largest-magnitude rescale in MPSGraph ops (``_ScaledPNorm.h``).  The plain
// ``sqrt(sum(x * x))`` flushed a float32 slice near 1e-25 to zero and
// overflowed one near 1e25 (LCD-955); an order below 1 has its own form there (LCD-1015).
// Attrs: ``p``, ``axis_list`` (none = every axis), ``keepdims``.
//
// A rank-5+ input is worked at its canonical lower rank like the other
// reductions (LCD-918): every pass here is over the whole input, so a rank-5+
// tensor would put each of them on MPSGraph's slice-loop kernel.
class PNormEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "p_norm"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() != 1 || node.outputs.empty() || node.inputs[0] < 0)
            return false;
        MPSGraph* g = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[0]);
        // The kernel is float32; a half input reaches the op already widened.
        if (g == nil || x == nil || x.dataType != MPSDataTypeFloat32)
            return false;
        const auto x_shape = shape_of_mps(x);
        const auto spec = p_norm_spec(node, x_shape);
        if (!spec)
            return false;
        const ReduceWork work(x_shape, spec->reduced);
        MPSGraphTensor* x_work = work.enter(g, x);
        MPSGraphTensor* keep = nil;
        if (spec->p < 1.0) {
            // The divisor and the sum ride to the VJP, which does not reduce ``x`` again.
            const QuasiNormParts q = quasi_p_norm_keepdim(g, x_work, work.axes_ns(), spec->p);
            ctx.stash_saved(node.outputs[0].id, kQuasiNormDivisorSlot, (__bridge void*)q.divisor);
            ctx.stash_saved(node.outputs[0].id, kQuasiNormSumSlot, (__bridge void*)q.sum);
            keep = q.norm;
        } else {
            keep = scaled_p_norm_keepdim(g, x_work, work.axes_ns(), spec->p);
        }
        MPSGraphTensor* r = land_p_norm_result(g, keep, work, node);
        if (r == nil)
            return false;
        ctx.bind(node.outputs[0].id, (__bridge void*)(r));
        return true;
    }
};

struct ReductionEmitterRegistrar {
    ReductionEmitterRegistrar() {
        register_emitter(std::make_unique<SumEmitter>());
        register_emitter(std::make_unique<MeanEmitter>());
        register_emitter(std::make_unique<ExtremumReduceEmitter<true>>());
        register_emitter(std::make_unique<ExtremumReduceEmitter<false>>());
        register_emitter(std::make_unique<ProdEmitter>());
        register_emitter(std::make_unique<VarEmitter>());
        register_emitter(std::make_unique<PNormEmitter>());
    }
};

[[maybe_unused]] static const ReductionEmitterRegistrar g_reduction_registrar;

}  // namespace

}  // namespace lucid::compile
