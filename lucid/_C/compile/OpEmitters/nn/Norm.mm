// lucid/_C/compile/OpEmitters/Norm.mm
//
// LayerNorm + RMSNorm emitters.  BatchNorm / GroupNorm carry running
// stats / channel splits that need a longer composition; deferred to
// the next chunk.
//
// LayerNorm:
//     y = ((x - mean) / sqrt(var + eps)) * gamma + beta
//   reduction axes = trailing K dims (K = gamma.rank())
//
// RMSNorm:
//     y = x / sqrt(mean(x²) + eps) * gamma
//   reduction axes = trailing K dims (K = gamma.rank())
//
// Each op reports a single double "eps" attribute via OpScopeFull::set_attr.
// The reduction axes are inferred from the trailing dim count of
// the gamma input tensor's MPSGraph shape.

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <memory>
#include <string_view>
#include <variant>

#include "../_AttrHelpers.h"
#include "../_GroupNormLayout.h"
#include "../_NanPropagation.h"
#include "../_NormLayout.h"
#include "../_ScaledPNorm.h"

namespace lucid::compile {

namespace {

inline double eps_attr(const OpNode& node) {
    auto it = node.attrs.find("eps");
    if (it == node.attrs.end())
        return -1.0;
    const auto* p = std::get_if<double>(&it->second);
    return p ? *p : -1.0;
}

// Momentum for the BN-train running-stats EMA.  Returns -1.0 when the attr is
// absent so the 5-input emit path bails to eager rather than silently freezing
// the buffers (a 5-input node always carries it — see BatchNorm.cpp set_attr).
inline double momentum_attr(const OpNode& node) {
    auto it = node.attrs.find("momentum");
    if (it == node.attrs.end())
        return -1.0;
    const auto* p = std::get_if<double>(&it->second);
    return p ? *p : -1.0;
}

// Build [rank-K, rank-K+1, …, rank-1] as the trailing-K axes list.
inline NSArray<NSNumber*>* trailing_axes(NSUInteger rank, NSUInteger K) {
    NSMutableArray<NSNumber*>* axes = [NSMutableArray arrayWithCapacity:K];
    for (NSUInteger i = rank - K; i < rank; ++i)
        [axes addObject:[NSNumber numberWithUnsignedInteger:i]];
    return axes;
}

// The input of a layer_norm / rms_norm over the trailing axes ``gamma`` spans: ``x`` as it
// is, or its rank-2 canonical view (_NormLayout.h) with gamma / beta reshaped to broadcast on
// it.  ``beta`` is nil for an op without one.
struct TrailingNormInput {
    MPSGraphTensor* src;
    MPSGraphTensor* gamma;
    MPSGraphTensor* beta;
    NSArray<NSNumber*>* axes;
    bool canonical;
};

inline TrailingNormInput trailing_norm_input(MPSGraph* graph,
                                             MPSGraphTensor* x_t,
                                             MPSGraphTensor* g_t,
                                             MPSGraphTensor* b_t) {
    const NSUInteger x_rank = x_t.shape.count;
    const NSUInteger g_rank = g_t.shape.count;
    const auto layout = trailing_norm_layout(shape_of_mps(x_t), g_rank);
    if (!layout)
        return {x_t, g_t, b_t, trailing_axes(x_rank, g_rank), false};
    NSArray<NSNumber*>* affine = shape_to_ns(layout->affine);
    return {[graph reshapeTensor:x_t withShape:shape_to_ns(layout->work) name:nil],
            [graph reshapeTensor:g_t withShape:affine name:nil],
            b_t == nil ? nil : [graph reshapeTensor:b_t withShape:affine name:nil],
            @[ @1 ],
            true};
}

// ``y`` back at ``x_t``'s shape when the norm ran on the canonical view.
inline MPSGraphTensor*
trailing_norm_output(MPSGraph* graph, MPSGraphTensor* y, MPSGraphTensor* x_t, bool canonical) {
    return canonical ? [graph reshapeTensor:y withShape:x_t.shape name:nil] : y;
}

class LayerNormEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "layer_norm"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() != 3)
            return false;
        TensorId x_id = node.inputs[0];
        TensorId g_id = node.inputs[1];
        TensorId b_id = node.inputs[2];
        if (x_id < 0 || g_id < 0 || b_id < 0)
            return false;
        const double eps = eps_attr(node);
        if (eps < 0)
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        MPSGraphTensor* g_t = (__bridge MPSGraphTensor*)ctx.resolve(g_id);
        MPSGraphTensor* b_t = (__bridge MPSGraphTensor*)ctx.resolve(b_id);
        if (x_t == nil || g_t == nil || b_t == nil || graph == nil)
            return false;

        NSUInteger x_rank = x_t.shape.count;
        NSUInteger g_rank = g_t.shape.count;
        if (g_rank == 0 || g_rank > x_rank)
            return false;
        const TrailingNormInput in = trailing_norm_input(graph, x_t, g_t, b_t);

        MPSGraphTensor* mean = [graph meanOfTensor:in.src axes:in.axes name:nil];
        MPSGraphTensor* var = [graph varianceOfTensor:in.src axes:in.axes name:nil];
        MPSGraphTensor* y =
            [graph normalizationWithTensor:in.src
                                meanTensor:mean
                            varianceTensor:var
                               gammaTensor:in.gamma
                                betaTensor:in.beta
                                   epsilon:static_cast<float>(eps)
                                      name:@"layer_norm"];
        y = trailing_norm_output(graph, y, x_t, in.canonical);
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        return true;
    }
};

class RMSNormEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "rms_norm"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() != 2)
            return false;
        TensorId x_id = node.inputs[0];
        TensorId g_id = node.inputs[1];
        if (x_id < 0 || g_id < 0)
            return false;
        const double eps = eps_attr(node);
        if (eps < 0)
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        MPSGraphTensor* g_t = (__bridge MPSGraphTensor*)ctx.resolve(g_id);
        if (x_t == nil || g_t == nil || graph == nil)
            return false;

        NSUInteger x_rank = x_t.shape.count;
        NSUInteger g_rank = g_t.shape.count;
        if (g_rank == 0 || g_rank > x_rank)
            return false;
        const TrailingNormInput in = trailing_norm_input(graph, x_t, g_t, nil);
        NSArray<NSNumber*>* axes = in.axes;
        MPSGraphTensor* src = in.src;

        MPSDataType dt = x_t.dataType;
        MPSGraphTensor* eps_t =
            [graph constantWithScalar:eps dataType:dt];

        // RMS: rstd = 1 / sqrt(mean(x²) + eps)
        MPSGraphTensor* x_sq =
            [graph multiplicationWithPrimaryTensor:src secondaryTensor:src name:nil];
        MPSGraphTensor* mean_sq = [graph meanOfTensor:x_sq axes:axes name:nil];
        MPSGraphTensor* var_plus_eps =
            [graph additionWithPrimaryTensor:mean_sq secondaryTensor:eps_t name:nil];
        MPSGraphTensor* rstd =
            [graph reciprocalSquareRootWithTensor:var_plus_eps name:nil];
        MPSGraphTensor* x_scaled =
            [graph multiplicationWithPrimaryTensor:src secondaryTensor:rstd name:nil];
        MPSGraphTensor* y =
            [graph multiplicationWithPrimaryTensor:x_scaled
                                   secondaryTensor:in.gamma
                                              name:@"rms_norm"];
        y = trailing_norm_output(graph, y, x_t, in.canonical);
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        return true;
    }
};

// ``gamma * (x - mean) / sqrt(var + eps) + beta`` op by op, in float32.  For a symbolic
// batch: MPSGraph's normalization does not carry one through (every batch size came back
// the traced one, (4, 3, 5) for a batch of 6).
MPSGraphTensor* normalize_by_arithmetic(MPSGraph* g,
                                        MPSGraphTensor* x,
                                        MPSGraphTensor* mean,
                                        MPSGraphTensor* var,
                                        MPSGraphTensor* gamma,
                                        MPSGraphTensor* beta,
                                        double eps) {
    const MPSDataType f32 = MPSDataTypeFloat32;
    const auto wide = [&](MPSGraphTensor* t) {
        return t.dataType == f32 ? t : [g castTensor:t toType:f32 name:nil];
    };
    MPSGraphTensor* shifted = [g subtractionWithPrimaryTensor:wide(x)
                                              secondaryTensor:wide(mean)
                                                         name:nil];
    MPSGraphTensor* floor = [g constantWithScalar:eps dataType:f32];
    MPSGraphTensor* inv_std = [g
        reverseSquareRootWithTensor:[g additionWithPrimaryTensor:wide(var)
                                                 secondaryTensor:floor
                                                            name:nil]
                               name:nil];
    // The per-channel factors first: constant over the call, folded by MPSGraph.
    MPSGraphTensor* scale = [g multiplicationWithPrimaryTensor:wide(gamma)
                                               secondaryTensor:inv_std
                                                          name:nil];
    MPSGraphTensor* y = [g multiplicationWithPrimaryTensor:shifted secondaryTensor:scale name:nil];
    y = [g additionWithPrimaryTensor:y secondaryTensor:wide(beta) name:nil];
    return x.dataType == f32 ? y : [g castTensor:y toType:x.dataType name:@"batch_norm_eval"];
}

// BatchNormEval — inference-mode BN (no running-stats update).
// Inputs: x (N, C, H, W), running_mean (C,), running_var (C,), gamma (C,), beta (C,).
// Reduction axes: implicit on the channel dim.
// y_nchw = ((x - mean[None,:,None,None]) / sqrt(var[None,:,None,None] + eps)) *
//          gamma[None,:,None,None] + beta[None,:,None,None]
class BatchNormEvalEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "batch_norm_eval"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() != 5)
            return false;
        for (TensorId id : node.inputs)
            if (id < 0)
                return false;
        const double eps = eps_attr(node);
        if (eps < 0)
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[0]);
        MPSGraphTensor* m_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[1]);
        MPSGraphTensor* v_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[2]);
        MPSGraphTensor* g_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[3]);
        MPSGraphTensor* b_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[4]);
        if (x_t == nil || m_t == nil || v_t == nil || g_t == nil || b_t == nil || graph == nil)
            return false;

        // Reshape (C,) → (1, C, 1, …, 1) so the affine + normalisation
        // broadcast cleanly against an N-D NCHW input.  Channel-dim size
        // is read from the input ``x_t`` (NCHW) so we don't depend on
        // the running-stats placeholder rank — a placeholder might
        // arrive as (1, C) instead of (C,) after a cast or reshape op.
        NSUInteger rank = x_t.shape.count;
        if (rank < 2)
            return false;
        NSMutableArray<NSNumber*>* affine_shape = [NSMutableArray arrayWithCapacity:rank];
        for (NSUInteger i = 0; i < rank; ++i)
            [affine_shape addObject:[NSNumber numberWithLongLong:1]];
        affine_shape[1] = x_t.shape[1];  // channel dim from NCHW input

        MPSGraphTensor* mean = [graph reshapeTensor:m_t withShape:affine_shape name:nil];
        MPSGraphTensor* var = [graph reshapeTensor:v_t withShape:affine_shape name:nil];
        MPSGraphTensor* gamma = [graph reshapeTensor:g_t withShape:affine_shape name:nil];
        MPSGraphTensor* beta = [graph reshapeTensor:b_t withShape:affine_shape name:nil];

        MPSGraphTensor* y =
            symbolic_batch_at_dim0(x_t)
                ? normalize_by_arithmetic(graph, x_t, mean, var, gamma, beta, eps)
                : [graph normalizationWithTensor:x_t
                                      meanTensor:mean
                                  varianceTensor:var
                                     gammaTensor:gamma
                                      betaTensor:beta
                                         epsilon:static_cast<float>(eps)
                                            name:@"batch_norm_eval"];
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        return true;
    }
};

// ``momentum * n / (n - 1)``, ``n`` the values each channel is reduced over: every axis
// of ``x`` but the channel's.  A symbolic batch has no ``n`` until it runs, so there the
// graph counts it: the traced one is the trace's batch, not the call's.
MPSGraphTensor* scaled_bessel(MPSGraph* graph,
                              MPSGraphTensor* x,
                              const Shape& traced,
                              double momentum,
                              MPSDataType type) {
    bool sized = x.shape.count == traced.size();
    for (NSNumber* d in x.shape)
        sized = sized && d.longLongValue >= 0;
    if (sized) {
        double n = 1.0;
        for (std::size_t i = 0; i < traced.size(); ++i)
            if (i != 1)
                n *= static_cast<double>(traced[i]);
        const double bessel = n > 1.0 ? n / (n - 1.0) : 1.0;
        return [graph constantWithScalar:(momentum * bessel) dataType:type];
    }
    const MPSDataType f32 = MPSDataTypeFloat32;
    MPSGraphTensor* extents = [graph castTensor:[graph shapeOfTensor:x name:nil]
                                         toType:f32
                                           name:nil];
    MPSGraphTensor* all = [graph reductionProductWithTensor:extents axis:0 name:nil];
    MPSGraphTensor* channels =
        [graph constantWithScalar:static_cast<double>(traced[1]) dataType:f32];
    MPSGraphTensor* one = [graph constantWithScalar:1.0 dataType:f32];
    MPSGraphTensor* n = [graph divisionWithPrimaryTensor:all secondaryTensor:channels name:nil];
    MPSGraphTensor* below = [graph subtractionWithPrimaryTensor:n secondaryTensor:one name:nil];
    MPSGraphTensor* at_least_one = [graph maximumWithPrimaryTensor:below
                                                   secondaryTensor:one
                                                              name:nil];
    MPSGraphTensor* bessel = [graph divisionWithPrimaryTensor:n
                                              secondaryTensor:at_least_one
                                                         name:nil];
    MPSGraphTensor* scaled = [graph
        multiplicationWithPrimaryTensor:bessel
                        secondaryTensor:[graph constantWithScalar:momentum dataType:f32]
                                   name:nil];
    return [graph castTensor:scaled toType:type name:@"bn_bessel"];
}

// BatchNorm train mode — inputs (x, gamma, beta), reduce axes = all
// except channel dim 1.  Engine schema "batch_norm" (BatchNorm2dBackward).
class BatchNormTrainEmitter final : public OpEmitter {
public:
    explicit BatchNormTrainEmitter(std::string_view n) : name_(n) {}
    std::string_view op_name() const override { return name_; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        // 3.5 compile: 3-input = batch-stats only; 5-input = training BN that
        // also carries running_mean/running_var (inputs[3]/[4]) and emits the
        // running-stats EMA as 2 extra outputs (new_rm/new_rv).
        const std::size_t nin = node.inputs.size();
        if (nin != 3 && nin != 5)
            return false;
        for (TensorId id : node.inputs)
            if (id < 0)
                return false;
        const double eps = eps_attr(node);
        if (eps < 0)
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[0]);
        MPSGraphTensor* g_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[1]);
        MPSGraphTensor* b_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[2]);
        if (x_t == nil || g_t == nil || b_t == nil || graph == nil)
            return false;

        // Source of truth for rank/shape: the trace IR's recorded
        // output meta.  ``x_t.shape`` from MPSGraph is unreliable —
        // ops like ``convolution2DWithSourceTensor:`` produce
        // tensors whose ``shape`` property may be empty (MPSGraph
        // populates shape lazily based on input shapes at
        // compile-time, not at op-construction-time).  When such an
        // unsized tensor flows into ``astype`` → BN, the BN emit
        // previously gave up at the rank check.  The trace's
        // ``node.outputs[0].shape`` always reflects the real shape
        // since it's recorded at op-dispatch time in Lucid eager.
        const auto& out_shape = node.outputs.empty()
                                    ? std::vector<std::int64_t>{}
                                    : node.outputs[0].shape;
        const NSUInteger rank = static_cast<NSUInteger>(out_shape.size());
        if (rank < 2)
            return false;

        // Reduction over all axes except channel dim 1.
        NSMutableArray<NSNumber*>* reduce_axes = [NSMutableArray array];
        for (NSUInteger i = 0; i < rank; ++i)
            if (i != 1)
                [reduce_axes addObject:[NSNumber numberWithUnsignedInteger:i]];

        MPSGraphTensor* mean = [graph meanOfTensor:x_t axes:reduce_axes name:nil];
        MPSGraphTensor* var = [graph varianceOfTensor:x_t axes:reduce_axes name:nil];

        // Reshape gamma / beta (C,) → (1, C, 1, ...) — use the
        // trace's recorded channel count, not ``x_t.shape[1]``
        // which may be unavailable (see comment above).
        NSMutableArray<NSNumber*>* affine_shape = [NSMutableArray arrayWithCapacity:rank];
        for (NSUInteger i = 0; i < rank; ++i)
            [affine_shape addObject:[NSNumber numberWithLongLong:1]];
        affine_shape[1] = [NSNumber numberWithLongLong:out_shape[1]];
        MPSGraphTensor* gamma = [graph reshapeTensor:g_t withShape:affine_shape name:nil];
        MPSGraphTensor* beta = [graph reshapeTensor:b_t withShape:affine_shape name:nil];

        // **AMP/mixed-dtype reconciliation** (mirror of the Arith
        // emitters' fix).  Under autocast, ``x_t`` may be F16 (cast
        // by the autocast SchemaGuard) while gamma/beta stay F32 as
        // master weights.  MPSGraph's ``normalizationWithTensor:``
        // internally multiplies these and requires matching dtypes
        // — cast gamma/beta to match x BEFORE the normalization call.
        if (gamma.dataType != x_t.dataType) {
            gamma = [graph castTensor:gamma toType:x_t.dataType name:@"bn_gamma_cast"];
        }
        if (beta.dataType != x_t.dataType) {
            beta = [graph castTensor:beta toType:x_t.dataType name:@"bn_beta_cast"];
        }

        MPSGraphTensor* y =
            [graph normalizationWithTensor:x_t
                                meanTensor:mean
                            varianceTensor:var
                               gammaTensor:gamma
                                betaTensor:beta
                                   epsilon:static_cast<float>(eps)
                                      name:@"batch_norm"];
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));

        // 3.5 compile: a 5-input training BN node carries running_mean
        // (inputs[3]) + running_var (inputs[4]) and declares 2 extra outputs.
        // Emit the EMA in-graph so the executable write-back advances the
        // buffers EVERY compiled run — otherwise the running stats freeze at
        // their trace-time value and eval() reads stale stats.  Matches the
        // eager formula (BatchNorm.cpp): the y-normalization keeps the biased
        // population variance, while the running-var blend applies the Bessel
        // n/(n-1) correction.  ``var`` here is varianceOfTensor = biased var.
        if (nin == 5 && node.outputs.size() >= 3) {
            MPSGraphTensor* rm_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[3]);
            MPSGraphTensor* rv_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[4]);
            if (rm_t == nil || rv_t == nil)
                return false;
            const double m = momentum_attr(node);
            if (m < 0.0)
                return false;


            // mean/var are keepdim (1,C,1,...); reshape to (C,) to match buffers.
            NSArray<NSNumber*>* c_shape =
                @[ [NSNumber numberWithLongLong:static_cast<long long>(out_shape[1])] ];
            MPSGraphTensor* mean_C = [graph reshapeTensor:mean withShape:c_shape name:nil];
            MPSGraphTensor* var_C = [graph reshapeTensor:var withShape:c_shape name:nil];
            // Defensive dtype reconcile — a no-op today (x is F32 under AMP via
            // the BN ForceFP32 cast, so mean/var already match the buffer dtype).
            if (mean_C.dataType != rm_t.dataType)
                mean_C = [graph castTensor:mean_C toType:rm_t.dataType name:@"bn_meanC_cast"];
            if (var_C.dataType != rv_t.dataType)
                var_C = [graph castTensor:var_C toType:rv_t.dataType name:@"bn_varC_cast"];

            MPSGraphTensor* one_m_rm = [graph constantWithScalar:(1.0 - m) dataType:rm_t.dataType];
            MPSGraphTensor* m_rm = [graph constantWithScalar:m dataType:rm_t.dataType];
            MPSGraphTensor* one_m_rv = [graph constantWithScalar:(1.0 - m) dataType:rv_t.dataType];
            MPSGraphTensor* m_bessel = scaled_bessel(graph, x_t, out_shape, m, rv_t.dataType);

            // new_rm = (1-m)*running_mean + m*batch_mean
            MPSGraphTensor* new_rm = [graph
                additionWithPrimaryTensor:[graph multiplicationWithPrimaryTensor:rm_t
                                                                 secondaryTensor:one_m_rm
                                                                            name:nil]
                          secondaryTensor:[graph multiplicationWithPrimaryTensor:mean_C
                                                                 secondaryTensor:m_rm
                                                                            name:nil]
                                     name:@"bn_new_rm"];
            // new_rv = (1-m)*running_var + (m*n/(n-1))*batch_var
            MPSGraphTensor* new_rv = [graph
                additionWithPrimaryTensor:[graph multiplicationWithPrimaryTensor:rv_t
                                                                 secondaryTensor:one_m_rv
                                                                            name:nil]
                          secondaryTensor:[graph multiplicationWithPrimaryTensor:var_C
                                                                 secondaryTensor:m_bessel
                                                                            name:nil]
                                     name:@"bn_new_rv"];
            if (ctx.is_consumed(node.outputs[1].id))
                ctx.bind(node.outputs[1].id, (__bridge void*)new_rm);
            if (ctx.is_consumed(node.outputs[2].id))
                ctx.bind(node.outputs[2].id, (__bridge void*)new_rv);
        }
        return true;
    }

private:
    std::string name_;
};

// GroupNorm — inputs (x, gamma, beta), splits channels into G groups,
// reduces over (per-sample, per-group, all spatial).
// Implementation: reshape x to groups (see _GroupNormLayout.h), reduce over
// each group, normalize, reshape back, then apply per-channel gamma/beta
// broadcast.
class GroupNormEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "group_norm"; }

    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() != 3)
            return false;
        for (TensorId id : node.inputs)
            if (id < 0)
                return false;
        const double eps = eps_attr(node);
        if (eps < 0)
            return false;
        auto it = node.attrs.find("num_groups");
        if (it == node.attrs.end())
            return false;
        const auto* G_p = std::get_if<std::int64_t>(&it->second);
        if (G_p == nullptr || *G_p <= 0)
            return false;
        const NSInteger G = static_cast<NSInteger>(*G_p);

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[0]);
        MPSGraphTensor* g_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[1]);
        MPSGraphTensor* b_t = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[2]);
        if (x_t == nil || g_t == nil || b_t == nil || graph == nil)
            return false;

        NSArray<NSNumber*>* x_shape = x_t.shape;
        std::vector<std::int64_t> x_dims;
        x_dims.reserve(x_shape.count);
        for (NSNumber* d in x_shape)
            x_dims.push_back([d longLongValue]);
        const auto layout = group_norm_layout(x_dims, static_cast<std::int64_t>(G));
        if (!layout)
            return false;

        // Reshape x to the layout's work shape — (N, G, C/G, *spatial), or the
        // rank-2 (N*G, C/G*spatial) when the shape is concrete (_GroupNormLayout.h).
        MPSGraphTensor* x_grouped =
            [graph reshapeTensor:x_t withShape:shape_to_ns(layout->work) name:nil];
        NSArray<NSNumber*>* reduce_axes = shape_to_ns(layout->work_axes);
        MPSGraphTensor* mean =
            [graph meanOfTensor:x_grouped axes:reduce_axes name:nil];
        MPSGraphTensor* var =
            [graph varianceOfTensor:x_grouped axes:reduce_axes name:nil];

        // Per-group normalisation (no affine yet).  Pass identity gamma=1, beta=0
        // (we'll multiply per-channel gamma/beta after the reshape back).
        MPSDataType dt = x_t.dataType;
        MPSGraphTensor* one_t = [graph constantWithScalar:1.0 dataType:dt];
        MPSGraphTensor* zero_t = [graph constantWithScalar:0.0 dataType:dt];
        MPSGraphTensor* normed_grouped =
            [graph normalizationWithTensor:x_grouped
                                meanTensor:mean
                            varianceTensor:var
                               gammaTensor:one_t
                                betaTensor:zero_t
                                   epsilon:static_cast<float>(eps)
                                      name:nil];

        // Back to the channel layout, where gamma/beta broadcast per channel.
        MPSGraphTensor* normed =
            [graph reshapeTensor:normed_grouped withShape:shape_to_ns(layout->chan) name:nil];
        NSArray<NSNumber*>* affine_shape = shape_to_ns(layout->affine);
        MPSGraphTensor* gamma_r =
            [graph reshapeTensor:g_t withShape:affine_shape name:nil];
        MPSGraphTensor* beta_r =
            [graph reshapeTensor:b_t withShape:affine_shape name:nil];
        MPSGraphTensor* scaled =
            [graph multiplicationWithPrimaryTensor:normed
                                   secondaryTensor:gamma_r
                                              name:nil];
        MPSGraphTensor* y =
            [graph additionWithPrimaryTensor:scaled
                              secondaryTensor:beta_r
                                         name:@"group_norm"];
        if (layout->canonical)
            y = [graph reshapeTensor:y withShape:x_shape name:nil];
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        return true;
    }
};

// ── lp_normalize (ord=2 only) — x / max(‖x‖_2, eps) along ``axis``.
// Other orders (1, inf, generic p) defer to eager fallback.
class LpNormalizeEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "lp_normalize"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.empty() || node.outputs.empty()) return false;
        TensorId x_id = node.inputs[0];
        if (x_id < 0) return false;
        double ord = double_attr(node, "ord", 2.0);
        if (ord != 2.0) return false;
        std::int64_t axis = int_attr(node, "axis", -1);
        double eps = double_attr(node, "eps", 1e-12);
        MPSGraph* g = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        if (g == nil || x == nil) return false;
        NSInteger nd = (NSInteger)x.shape.count;
        if (axis < 0) axis += nd;
        if (axis < 0 || axis >= nd) return false;
        // The norm as eager Metal's scaled kernel computes it: a float32 slice
        // near 1e-25 flushed to 0 and one near 1e25 overflowed in the plain
        // ``sqrt(sum(x * x))`` (LCD-955).  The forward's norm rides to the VJP
        // through the saved slot so the backward does not recompute it.
        MPSGraphTensor* norm = euclidean_norm_keepdim(g, x, @[ @(axis) ]);
        ctx.stash_saved(node.outputs[0].id, kLpNormSavedSlot, (__bridge void*)norm);
        MPSGraphTensor* eps_c = [g constantWithScalar:eps dataType:norm.dataType];
        MPSGraphTensor* denom =
            keep_nan_of(g, [g maximumWithPrimaryTensor:norm secondaryTensor:eps_c name:nil], norm);
        ctx.bind(node.outputs[0].id, (__bridge void*)([g divisionWithPrimaryTensor:x
                                             secondaryTensor:denom
                                                        name:@"lp_normalize"]));
        return true;
    }
};

// ── global_response_norm — ConvNeXt-V2 GRN.
// Inputs: {x: (N, C, H, W), gamma: (C,), beta: (C,)}.  Formula
// matching :file:`CpuBackend.h::grn_forward`::
//
//     Gx[b, c]   = sqrt(Σ_s x[b, c, s]^2)            # L2 over (H, W)
//     mean[b]    = Σ_c Gx[b, c] / C
//     Nx[b, c]   = Gx[b, c] / (mean[b] + eps)
//     y[b, c, s] = x[b, c, s] * (gamma[c] * Nx[b, c] + beta[c])
class GlobalResponseNormEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "global_response_norm"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.size() < 3 || node.outputs.empty()) return false;
        TensorId x_id = node.inputs[0];
        TensorId g_id = node.inputs[1];
        TensorId b_id = node.inputs[2];
        if (x_id < 0 || g_id < 0 || b_id < 0) return false;
        double eps = double_attr(node, "eps", 1e-6);
        MPSGraph* g = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        MPSGraphTensor* gamma = (__bridge MPSGraphTensor*)ctx.resolve(g_id);
        MPSGraphTensor* beta = (__bridge MPSGraphTensor*)ctx.resolve(b_id);
        if (g == nil || x == nil || gamma == nil || beta == nil) return false;
        NSArray<NSNumber*>* x_sh = x.shape;
        if (x_sh.count != 4) return false;
        NSNumber* C = x_sh[1];
        // Range-safe at the small end where eager Metal is.
        MPSGraphTensor* Gx = l2_norm_beside_keepdim(g, x, @[@2, @3], eps);
        MPSGraphTensor* mean = [g meanOfTensor:Gx axes:@[@1] name:nil];
        mean = [g reshapeTensor:mean
                      withShape:@[x_sh[0], @1, @1, @1]
                           name:nil];
        MPSGraphTensor* eps_c = [g constantWithScalar:eps dataType:mean.dataType];
        MPSGraphTensor* denom =
            [g additionWithPrimaryTensor:mean secondaryTensor:eps_c name:nil];
        MPSGraphTensor* Nx =
            [g divisionWithPrimaryTensor:Gx secondaryTensor:denom name:nil];
        NSArray<NSNumber*>* g_sh = @[@1, C, @1, @1];
        MPSGraphTensor* gamma_r = [g reshapeTensor:gamma withShape:g_sh name:nil];
        MPSGraphTensor* beta_r = [g reshapeTensor:beta withShape:g_sh name:nil];
        MPSGraphTensor* term1 =
            [g multiplicationWithPrimaryTensor:gamma_r secondaryTensor:Nx name:nil];
        MPSGraphTensor* scale =
            [g additionWithPrimaryTensor:term1 secondaryTensor:beta_r name:nil];
        ctx.bind(node.outputs[0].id, (__bridge void*)([g multiplicationWithPrimaryTensor:x
                                                   secondaryTensor:scale
                                                              name:@"grn"]));
        return true;
    }
};

struct NormEmitterRegistrar {
    NormEmitterRegistrar() {
        register_emitter(std::make_unique<LayerNormEmitter>());
        register_emitter(std::make_unique<RMSNormEmitter>());
        register_emitter(std::make_unique<BatchNormEvalEmitter>());
        // BN train: register all three N-dim names since they share the
        // same forward path (Lucid uses N=1/2/3 explicit schemas).
        register_emitter(std::make_unique<BatchNormTrainEmitter>("batch_norm"));
        register_emitter(std::make_unique<BatchNormTrainEmitter>("batch_norm1d"));
        register_emitter(std::make_unique<BatchNormTrainEmitter>("batch_norm3d"));
        register_emitter(std::make_unique<GroupNormEmitter>());
        register_emitter(std::make_unique<LpNormalizeEmitter>());
        register_emitter(std::make_unique<GlobalResponseNormEmitter>());
    }
};

[[maybe_unused]] static const NormEmitterRegistrar g_norm_registrar;

}  // namespace

}  // namespace lucid::compile
