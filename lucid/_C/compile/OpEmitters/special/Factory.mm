// lucid/_C/compile/OpEmitters/Factory.mm
//
// Zero-input factory emitters that produce constant tensors directly
// inside the graph.  Currently:
//   - "full"  : MPSGraph constantWithScalar:shape:dataType: using the
//               ``fill_value`` (double) attribute reported by
//               ``ops/gfunc/Gfunc.cpp::full_op``.
//
// These emit at compile time, not at run time — the constant is baked
// into the executable rather than fed in.

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <memory>
#include <string_view>
#include <variant>
#include <vector>

#include "../../../core/Linspace.h"
#include "../../MpsDtype.h"
#include "../OpEmitter.h"
#include "../_AttrHelpers.h"
#include "../_SignedZero.h"

namespace lucid::compile {

namespace {

inline NSArray<NSNumber*>* shape_to_nsarray(const Shape& shape) {
    NSMutableArray<NSNumber*>* out = [NSMutableArray arrayWithCapacity:shape.size()];
    for (std::int64_t d : shape)
        [out addObject:[NSNumber numberWithLongLong:d]];
    return out;
}

class FullEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "full"; }

    bool emit(BuilderContext& ctx, const OpNode& node) override {
        // full takes no traced inputs — the trace records 0 input ids.
        if (!node.inputs.empty())
            return false;
        if (node.outputs.empty())
            return false;

        auto it = node.attrs.find("fill_value");
        if (it == node.attrs.end())
            return false;
        const auto* v = std::get_if<double>(&it->second);
        if (v == nullptr)
            return false;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        if (graph == nil)
            return false;

        const TensorMeta& meta = node.outputs[0];
        NSArray<NSNumber*>* ns_shape = shape_to_nsarray(meta.shape);
        const auto ns_dt = mps_dtype_of(meta.dtype);
        if (!ns_dt)
            return false;
        MPSGraphTensor* y = [graph constantWithScalar:*v shape:ns_shape dataType:*ns_dt];
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        mark_zero_splat(ctx, node.outputs[0].id, meta.dtype, *v, y);
        return true;
    }
};

// ── zeros / ones — same constantWithScalar treatment as full but with
// a fixed scalar.  Previously these were stubbed (Stubs.mm) because the
// builder factory-skip pathway handled them when their output became an
// external feed — but when a `zeros()` output is consumed by another op
// within the same trace (e.g. RNN's default `hx = zeros(...)` then used
// as the recurrent state), the factory-skip never fires and we'd hit a
// nullptr emit fallback.  Real-emit covers both cases.
template <int FILL_VALUE>
class FixedFillEmitterT final : public OpEmitter {
public:
    explicit FixedFillEmitterT(std::string name) : name_(std::move(name)) {}
    std::string_view op_name() const override { return name_; }

    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (!node.inputs.empty())
            return false;
        if (node.outputs.empty())
            return false;
        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        if (graph == nil)
            return false;
        const TensorMeta& meta = node.outputs[0];
        NSArray<NSNumber*>* ns_shape = shape_to_nsarray(meta.shape);
        const auto ns_dt = mps_dtype_of(meta.dtype);
        if (!ns_dt)
            return false;
        MPSGraphTensor* y = [graph constantWithScalar:(double)FILL_VALUE
                                                shape:ns_shape
                                             dataType:*ns_dt];
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        mark_zero_splat(ctx, node.outputs[0].id, meta.dtype, static_cast<double>(FILL_VALUE), y);
        return true;
    }

private:
    std::string name_;
};

// ── arange — bake the sequence ``start + i*step`` as a constant.  The
// generator parameters are static (recorded as ``start`` / ``step`` attrs by
// ``ops/gfunc/Gfunc.cpp::arange_op``; the length is the output dim), so the
// whole 1-D tensor is known at compile time.  This is what unblocks strided
// slicing (``x[..., ::2]`` lowers to ``gather`` over an ``arange`` index), so
// e.g. RoFormer's interleaved RoPE compiles instead of falling back to eager.
class ArangeEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "arange"; }

    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (!node.inputs.empty())
            return false;
        if (node.outputs.empty())
            return false;
        const TensorMeta& meta = node.outputs[0];
        if (meta.shape.size() != 1)
            return false;
        const std::int64_t n = meta.shape[0];
        if (n <= 0)
            return false;  // empty arange — let the rare case fall back

        auto its = node.attrs.find("start");
        auto itp = node.attrs.find("step");
        if (its == node.attrs.end() || itp == node.attrs.end())
            return false;
        const double* startp = std::get_if<double>(&its->second);
        const double* stepp = std::get_if<double>(&itp->second);
        if (startp == nullptr || stepp == nullptr)
            return false;
        const double start = *startp;
        const double step = *stepp;

        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        if (graph == nil)
            return false;
        NSArray<NSNumber*>* ns_shape = shape_to_nsarray(meta.shape);

        MPSGraphTensor* y = nil;
        switch (meta.dtype) {
        case Dtype::I32: {
            std::vector<std::int32_t> buf(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i)
                buf[static_cast<std::size_t>(i)] =
                    static_cast<std::int32_t>(start + static_cast<double>(i) * step);
            NSData* d = [NSData dataWithBytes:buf.data() length:buf.size() * sizeof(std::int32_t)];
            y = [graph constantWithData:d shape:ns_shape dataType:MPSDataTypeInt32];
            break;
        }
        case Dtype::I64: {
            std::vector<std::int64_t> buf(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i)
                buf[static_cast<std::size_t>(i)] =
                    static_cast<std::int64_t>(start + static_cast<double>(i) * step);
            NSData* d = [NSData dataWithBytes:buf.data() length:buf.size() * sizeof(std::int64_t)];
            y = [graph constantWithData:d shape:ns_shape dataType:MPSDataTypeInt64];
            break;
        }
        default: {
            // F16 / F32 / F64 — bake float32 and cast to the target type
            // (Metal has no f64; F32 is the highest-precision graph type).
            std::vector<float> buf(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i)
                buf[static_cast<std::size_t>(i)] =
                    static_cast<float>(start + static_cast<double>(i) * step);
            NSData* d = [NSData dataWithBytes:buf.data() length:buf.size() * sizeof(float)];
            y = [graph constantWithData:d shape:ns_shape dataType:MPSDataTypeFloat32];
            const auto mdt = mps_dtype_of(meta.dtype);
            if (!mdt)
                return false;
            if (*mdt != MPSDataTypeFloat32)
                y = [graph castTensor:y toType:*mdt name:nil];
            break;
        }
        }
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        return true;
    }
};

// ── linspace — bake the sequence ``ops/gfunc/Gfunc.cpp::linspace_op`` fills,
// from the same rule (``core/Linspace.h``).  It was a stub, so a model that
// builds a grid in its forward — Mask2Former's point sampling — could not
// compile at all.
class LinspaceEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "linspace"; }

    bool emit(BuilderContext& ctx, const OpNode& node) override {
        if (!node.inputs.empty() || node.outputs.empty())
            return false;
        const TensorMeta& meta = node.outputs[0];
        if (meta.shape.size() != 1 || meta.shape[0] <= 0)
            return false;
        auto its = node.attrs.find("start");
        auto itp = node.attrs.find("stop");
        if (its == node.attrs.end() || itp == node.attrs.end())
            return false;
        const double* startp = std::get_if<double>(&its->second);
        const double* stopp = std::get_if<double>(&itp->second);
        if (startp == nullptr || stopp == nullptr)
            return false;
        const std::int64_t n = meta.shape[0];
        const double start = *startp, stop = *stopp;
        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        if (graph == nil)
            return false;
        NSArray<NSNumber*>* ns_shape = shape_to_nsarray(meta.shape);
        MPSGraphTensor* y = nil;
        switch (meta.dtype) {
        case Dtype::I32: {
            std::vector<std::int32_t> buf(static_cast<std::size_t>(n));
            linear_space::fill(meta.dtype, start, stop, n, buf.data());
            NSData* d = [NSData dataWithBytes:buf.data() length:buf.size() * sizeof(std::int32_t)];
            y = [graph constantWithData:d shape:ns_shape dataType:MPSDataTypeInt32];
            break;
        }
        case Dtype::I64: {
            std::vector<std::int64_t> buf(static_cast<std::size_t>(n));
            linear_space::fill(meta.dtype, start, stop, n, buf.data());
            NSData* d = [NSData dataWithBytes:buf.data() length:buf.size() * sizeof(std::int64_t)];
            y = [graph constantWithData:d shape:ns_shape dataType:MPSDataTypeInt64];
            break;
        }
        default: {
            std::vector<float> buf(static_cast<std::size_t>(n));
            linear_space::fill(meta.dtype, start, stop, n, buf.data());
            NSData* d = [NSData dataWithBytes:buf.data() length:buf.size() * sizeof(float)];
            y = [graph constantWithData:d shape:ns_shape dataType:MPSDataTypeFloat32];
            const auto mdt = mps_dtype_of(meta.dtype);
            if (!mdt)
                return false;
            if (*mdt != MPSDataTypeFloat32)
                y = [graph castTensor:y toType:*mdt name:nil];
            break;
        }
        }
        ctx.bind(node.outputs[0].id, (__bridge void*)(y));
        return true;
    }
};

// ── meshgrid — output k is input k laid along its own axis and broadcast.
// ``indexing_xy`` swaps the axes of the first two inputs.  Outputs are
// recorded in input order.  It was a stub, so Mask2Former's point grids
// kept its whole step eager.
class MeshgridEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "meshgrid"; }

    bool emit(BuilderContext& ctx, const OpNode& node) override {
        const std::size_t n = node.inputs.size();
        if (n == 0 || node.outputs.size() != n)
            return false;
        const bool xy = int_attr(node, "indexing_xy", 0) != 0;
        const auto& out_shape = node.outputs[0].shape;
        if (out_shape.size() != n)
            return false;
        MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
        if (graph == nil)
            return false;
        NSArray<NSNumber*>* full = shape_to_nsarray(out_shape);
        for (std::size_t k = 0; k < n; ++k) {
            if (node.inputs[k] < 0)
                return false;
            MPSGraphTensor* x = (__bridge MPSGraphTensor*)ctx.resolve(node.inputs[k]);
            if (x == nil || x.shape.count != 1)
                return false;
            const std::size_t axis = (xy && n >= 2 && k < 2) ? 1 - k : k;
            NSMutableArray<NSNumber*>* lined = [NSMutableArray arrayWithCapacity:n];
            for (std::size_t d = 0; d < n; ++d)
                [lined addObject:(d == axis ? x.shape[0] : @1)];
            MPSGraphTensor* y = [graph broadcastTensor:[graph reshapeTensor:x
                                                                  withShape:lined
                                                                       name:nil]
                                               toShape:full
                                                  name:nil];
            ctx.bind(node.outputs[k].id, (__bridge void*)y);
        }
        return true;
    }
};

struct FactoryEmitterRegistrar {
    FactoryEmitterRegistrar() {
        register_emitter(std::make_unique<FullEmitter>());
        register_emitter(std::make_unique<FixedFillEmitterT<0>>("zeros"));
        register_emitter(std::make_unique<FixedFillEmitterT<1>>("ones"));
        register_emitter(std::make_unique<ArangeEmitter>());
        register_emitter(std::make_unique<LinspaceEmitter>());
        register_emitter(std::make_unique<MeshgridEmitter>());
    }
};

[[maybe_unused]] static const FactoryEmitterRegistrar g_factory_registrar;

}  // namespace

}  // namespace lucid::compile
