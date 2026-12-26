// lucid/_C/compile/OpEmitters/shape/Layout.mm
//
// Non-view layout rearrangement emitters:
//
//   - ``flip``     — reverse along listed axes
//   - ``roll``     — wrap-around shift via slice + concat
//   - ``tril`` / ``triu`` — lower / upper triangular mask (bandPart at k=0)
//   - ``diagonal`` — main diagonal extraction (offset=0, 2-D only)
//
// These all produce a same-shape (or strictly smaller-rank for
// ``diagonal``) output by rearranging or masking the input — no
// data-dependent reads, no extra inputs.  They sit in ``shape/``
// rather than ``index/`` because they don't take an index tensor.

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "../_AttrHelpers.h"
#include "../_DataMovement.h"

namespace lucid::compile {

namespace {

class FlipEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "flip"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.empty() || node.outputs.empty())
            return false;
        TensorId x_id = node.inputs[0];
        if (x_id < 0)
            return false;
        auto it = node.attrs.find("dims");
        if (it == node.attrs.end())
            return false;
        const auto* dims = std::get_if<std::vector<std::int64_t>>(&it->second);
        if (dims == nullptr)
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        if (graph == nil || x_t == nil)
            return false;

        NSMutableArray<NSNumber*>* axes =
            [NSMutableArray arrayWithCapacity:dims->size()];
        for (std::int64_t d : *dims)
            [axes addObject:[NSNumber numberWithLongLong:d]];
        ctx.bind(node.outputs[0].id, (__bridge void*)([graph reverseTensor:x_t axes:axes name:@"flip"]));
        return true;
    }
};

// ``roll`` — MPSGraph's stable ``rollWithTensor:...`` selector differs
// across SDK levels.  Implement via per-axis slice + concatenate
// (wraparound), which works on every MPSGraph version Lucid targets.
class RollEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "roll"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.empty() || node.outputs.empty())
            return false;
        TensorId x_id = node.inputs[0];
        if (x_id < 0)
            return false;
        auto sh_it = node.attrs.find("shifts");
        auto ax_it = node.attrs.find("axes");
        if (sh_it == node.attrs.end() || ax_it == node.attrs.end())
            return false;
        const auto* shifts =
            std::get_if<std::vector<std::int64_t>>(&sh_it->second);
        const auto* axes =
            std::get_if<std::vector<std::int64_t>>(&ax_it->second);
        if (shifts == nullptr || axes == nullptr || shifts->size() != axes->size())
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        if (graph == nil || x_t == nil)
            return false;

        MPSGraphTensor* cur = x_t;
        NSUInteger ndim = cur.shape.count;
        for (std::size_t i = 0; i < shifts->size(); ++i) {
            std::int64_t ax = (*axes)[i];
            if (ax < 0) ax += (std::int64_t)ndim;
            if (ax < 0 || ax >= (std::int64_t)ndim)
                return false;
            std::int64_t dim = cur.shape[(NSUInteger)ax].longLongValue;
            if (dim <= 0) continue;
            std::int64_t s = (*shifts)[i] % dim;
            if (s < 0) s += dim;
            if (s == 0) continue;

            NSMutableArray<NSNumber*>* starts_tail =
                [NSMutableArray arrayWithCapacity:ndim];
            NSMutableArray<NSNumber*>* ends_tail =
                [NSMutableArray arrayWithCapacity:ndim];
            NSMutableArray<NSNumber*>* strides =
                [NSMutableArray arrayWithCapacity:ndim];
            NSMutableArray<NSNumber*>* starts_head =
                [NSMutableArray arrayWithCapacity:ndim];
            NSMutableArray<NSNumber*>* ends_head =
                [NSMutableArray arrayWithCapacity:ndim];
            for (NSUInteger d = 0; d < ndim; ++d) {
                std::int64_t dim_d = cur.shape[d].longLongValue;
                [strides addObject:[NSNumber numberWithLongLong:1]];
                if ((std::int64_t)d == ax) {
                    [starts_tail addObject:[NSNumber numberWithLongLong:dim - s]];
                    [ends_tail addObject:[NSNumber numberWithLongLong:dim]];
                    [starts_head addObject:[NSNumber numberWithLongLong:0]];
                    [ends_head addObject:[NSNumber numberWithLongLong:dim - s]];
                } else {
                    [starts_tail addObject:[NSNumber numberWithLongLong:0]];
                    [ends_tail addObject:[NSNumber numberWithLongLong:dim_d]];
                    [starts_head addObject:[NSNumber numberWithLongLong:0]];
                    [ends_head addObject:[NSNumber numberWithLongLong:dim_d]];
                }
            }
            MPSGraphTensor* tail = [graph sliceTensor:cur
                                              starts:starts_tail
                                                ends:ends_tail
                                             strides:strides
                                                name:nil];
            MPSGraphTensor* head = [graph sliceTensor:cur
                                              starts:starts_head
                                                ends:ends_head
                                             strides:strides
                                                name:nil];
            cur = [graph concatTensors:@[tail, head]
                            dimension:(NSInteger)ax
                                 name:nil];
        }
        ctx.bind(node.outputs[0].id, (__bridge void*)(cur));
        return true;
    }
};

// ── tril / triu — k=0 via bandPart(numLower, numUpper); any other k via
// an index mask.  MPSGraph's ``bandPart`` semantics differ subtly across
// SDKs for non-zero ``k`` offsets, so those never go through it.
class TriEmitter final : public OpEmitter {
public:
    explicit TriEmitter(std::string name) : name_(std::move(name)) {}
    std::string_view op_name() const override { return name_; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.empty() || node.outputs.empty()) return false;
        TensorId x_id = node.inputs[0];
        if (x_id < 0) return false;
        MPSGraph* g = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        if (g == nil || x == nil) return false;
        std::int64_t k = int_attr(node, "k", 0);
        bool upper = bool_attr(node, "upper", name_ == "triu");
        if (k != 0) {
            // Off-diagonal split without ``bandPart``: keep x[..., i, j]
            // where j - i >= k (triu) or <= k (tril), zero elsewhere.
            // ``triu(ones, 1)`` is the usual way to spell a causal mask, and
            // declining it sent the whole graph to eager.
            NSArray<NSNumber*>* sh = x.shape;
            if (sh.count < 2) return false;
            NSNumber* rows = sh[sh.count - 2];
            NSNumber* cols = sh[sh.count - 1];
            if (rows.longLongValue < 0 || cols.longLongValue < 0) return false;  // symbolic
            MPSShape* plane = @[rows, cols];
            MPSGraphTensor* i = [g coordinateAlongAxis:0 withShape:plane name:nil];
            MPSGraphTensor* j = [g coordinateAlongAxis:1 withShape:plane name:nil];
            MPSGraphTensor* offset = [g subtractionWithPrimaryTensor:j secondaryTensor:i name:nil];
            MPSGraphTensor* kk = [g constantWithScalar:(double)k dataType:offset.dataType];
            MPSGraphTensor* keep =
                upper ? [g greaterThanOrEqualToWithPrimaryTensor:offset secondaryTensor:kk name:nil]
                      : [g lessThanOrEqualToWithPrimaryTensor:offset secondaryTensor:kk name:nil];
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:x.dataType];
            ctx.bind(node.outputs[0].id, (__bridge void*)([g selectWithPredicateTensor:keep
                                                                  truePredicateTensor:x
                                                                 falsePredicateTensor:zero
                                                                                 name:@"tri"]));
            return true;
        }
        NSInteger nl = upper ? 0 : -1;
        NSInteger nu = upper ? -1 : 0;
        ctx.bind(node.outputs[0].id, (__bridge void*)([g bandPartWithTensor:x
                                            numLower:nl
                                            numUpper:nu
                                                name:@"tri"]));
        return true;
    }

private:
    std::string name_;
};

// Entry ``i * M + i`` of the last two axes (``N`` x ``M``) of ``x`` read as one: every value
// arrives as it is, where summing a ``bandPart`` turned a -0.0 on the diagonal into +0.0.  nil
// for an empty diagonal and for positions past int32.
MPSGraphTensor*
gather_main_diagonal(MPSGraph* g, MPSGraphTensor* x, std::int64_t N, std::int64_t M) {
    const std::int64_t K = N < M ? N : M;
    if (K <= 0 || N * M > 0x7fffffff)
        return nil;
    NSArray<NSNumber*>* sh = x.shape;
    const NSUInteger rank = sh.count;
    NSMutableArray<NSNumber*>* flat_shape = [NSMutableArray arrayWithCapacity:rank - 1];
    for (NSUInteger i = 0; i + 2 < rank; ++i)
        [flat_shape addObject:sh[i]];
    [flat_shape addObject:[NSNumber numberWithLongLong:N * M]];
    std::vector<std::int32_t> picks(static_cast<std::size_t>(K));
    for (std::int64_t i = 0; i < K; ++i)
        picks[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i * M + i);
    NSData* bytes = [NSData dataWithBytes:picks.data()
                                   length:picks.size() * sizeof(std::int32_t)];
    MPSGraphTensor* index = [g constantWithData:bytes
                                          shape:@[ [NSNumber numberWithLongLong:K] ]
                                       dataType:MPSDataTypeInt32];
    MPSGraphTensor* flat = [g reshapeTensor:x withShape:flat_shape name:nil];
    return graph_gather(g, flat, index, rank - 2, @"diagonal");
}

// ── diagonal — main diagonal of the trailing two axes, at any rank.
//
// Only the trailing pair, and only ``offset == 0``.
class DiagonalEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "diagonal"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (node.inputs.empty() || node.outputs.empty()) return false;
        if (int_attr(node, "offset", 0) != 0) return false;  // only the main diagonal
        TensorId x_id = node.inputs[0];
        if (x_id < 0) return false;
        MPSGraph* g = (__bridge MPSGraph*)ctx.graph();
        MPSGraphTensor* x = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
        if (g == nil || x == nil) return false;
        NSArray<NSNumber*>* sh = x.shape;
        const std::int64_t rank = static_cast<std::int64_t>(sh.count);
        if (rank < 2) return false;

        // Lucid names the pair it spans; anything but the trailing two
        // would need a transpose this does not do.
        const std::int64_t axis1 = int_attr(node, "axis1", rank - 2);
        const std::int64_t axis2 = int_attr(node, "axis2", rank - 1);
        const auto normalise = [rank](std::int64_t a) { return a < 0 ? a + rank : a; };
        if (normalise(axis1) != rank - 2 || normalise(axis2) != rank - 1) return false;

        const std::int64_t N = sh[rank - 2].longLongValue;
        const std::int64_t M = sh[rank - 1].longLongValue;
        MPSGraphTensor* out = gather_main_diagonal(g, x, N, M);
        if (out == nil)
            return false;
        ctx.bind(node.outputs[0].id, (__bridge void*)out);
        return true;
    }
};

struct LayoutEmitterRegistrar {
    LayoutEmitterRegistrar() {
        register_emitter(std::make_unique<FlipEmitter>());
        register_emitter(std::make_unique<RollEmitter>());
        register_emitter(std::make_unique<TriEmitter>("tril"));
        register_emitter(std::make_unique<TriEmitter>("triu"));
        register_emitter(std::make_unique<DiagonalEmitter>());
    }
};

[[maybe_unused]] static const LayoutEmitterRegistrar g_layout_registrar;

}  // namespace

}  // namespace lucid::compile
