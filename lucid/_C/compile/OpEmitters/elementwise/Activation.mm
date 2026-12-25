// lucid/_C/compile/OpEmitters/Activation.mm
//
// Single-tensor activation emitters: ReLU / Sigmoid / Tanh.
//
// Op names match the engine schemas defined in:
//   - lucid/_C/ops/ufunc/Activation.cpp ("relu", "sigmoid")
//   - lucid/_C/ops/ufunc/Hyperbolic.cpp ("tanh")
//
// All three are 1-input → 1-output ops; MPSGraph exposes them
// directly as single-call builders.

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <memory>
#include <string_view>
#include <variant>

#include "../OpEmitter.h"
#include "../_AttrHelpers.h"
#include "../_CancellingSums.h"
#include "../_GeluTanh.h"
#include "../_NanPropagation.h"

namespace lucid::compile {

namespace {

// Helper: shared "resolve single input + dispatch one-call MPSGraph
// builder" boilerplate.  Each concrete emitter just supplies the
// builder block; the helper handles input lookup, output binding,
// and returns the new `bool` emit-contract value.
template <class BuilderBlock>
inline bool emit_unary(BuilderContext& ctx, const OpNode& node, BuilderBlock builder) {
    if (node.inputs.size() != 1 || node.outputs.empty())
        return false;
    TensorId x_id = node.inputs[0];
    if (x_id < 0)
        return false;
    MPSGraph* graph = (__bridge MPSGraph*)ctx.graph();
    MPSGraphTensor* x_t = (__bridge MPSGraphTensor*)ctx.resolve(x_id);
    if (x_t == nil || graph == nil)
        return false;
    x_t = promote_to_float_output(graph, x_t, node);
    MPSGraphTensor* y = builder(graph, x_t);
    if (y == nil) return false;
    ctx.bind(node.outputs[0].id, (__bridge void*)y);
    return true;
}

class ReluEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "relu"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            return relu_keeping_nan(g, x, @"relu");
        });
    }
};

class SigmoidEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "sigmoid"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            return [g sigmoidWithTensor:x name:@"sigmoid"];
        });
    }
};

class TanhEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "tanh"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            return [g tanhWithTensor:x name:@"tanh"];
        });
    }
};

// SiLU: y = x * sigmoid(x).  MPSGraph composes from primitives.
class SiluEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "silu"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            MPSGraphTensor* s = [g sigmoidWithTensor:x name:nil];
            return [g multiplicationWithPrimaryTensor:x secondaryTensor:s name:@"silu"];
        });
    }
};

// GELU tanh-approximation:
//   y = 0.5 * x * (1 + tanh( sqrt(2/π) * (x + 0.044715 * x^3) ))
// Matches the engine's "gelu" schema (tanh approx).
class GeluEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "gelu"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            return gelu_tanh_graph(g, x, @"gelu");
        });
    }
};

// GELU exact: y = 0.5 * x * (1 + erf(x / sqrt(2))).  Engine schema name "gelu_exact".
class GeluExactEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "gelu_exact"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            MPSDataType dt = x.dataType;
            MPSGraphTensor* half = [g constantWithScalar:0.5 dataType:dt];
            MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
            MPSGraphTensor* inv_sqrt2 =
                [g constantWithScalar:0.7071067811865475 dataType:dt];  // 1/sqrt(2)
            MPSGraphTensor* x_scaled =
                [g multiplicationWithPrimaryTensor:x secondaryTensor:inv_sqrt2 name:nil];
            MPSGraphTensor* erf_t = [g erfWithTensor:x_scaled name:nil];
            MPSGraphTensor* one_plus =
                [g additionWithPrimaryTensor:one secondaryTensor:erf_t name:nil];
            MPSGraphTensor* half_x =
                [g multiplicationWithPrimaryTensor:half secondaryTensor:x name:nil];
            return [g multiplicationWithPrimaryTensor:half_x secondaryTensor:one_plus
                                                  name:@"gelu_exact"];
        });
    }
};

// R1 — additional activations: ELU / LeakyReLU / SELU / Mish /
// Softplus / HardSigmoid / HardSwish / ReLU6.
// ``alpha`` (elu) and ``slope`` (leaky_relu) come from the forward's
// ``set_attr`` payload; defaults match the Lucid scalar defaults.

// ``e^x - 1`` for x <= 0 (a larger x is the caller's to select away).
// MPSGraph has no expm1, so this is Kahan's ratio, as the compiled ``expm1``
// runs it: with u = e^x, ``(u - 1) (x / log u)`` cancels the rounding of u.
// u = 1 gives x, and u - 1 = -1 is the answer itself.
MPSGraphTensor* expm1_nonpositive(MPSGraph* g, MPSGraphTensor* x) {
    MPSDataType dt = x.dataType;
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
    MPSGraphTensor* minus_one = [g constantWithScalar:-1.0 dataType:dt];
    MPSGraphTensor* u = commit_rounding(g, [g exponentWithTensor:x name:nil]);
    MPSGraphTensor* um1 = [g subtractionWithPrimaryTensor:u secondaryTensor:one name:nil];
    MPSGraphTensor* ratio =
        [g divisionWithPrimaryTensor:x
                     secondaryTensor:[g logarithmWithTensor:u name:nil]
                                name:nil];
    MPSGraphTensor* kahan =
        [g multiplicationWithPrimaryTensor:um1 secondaryTensor:ratio name:nil];
    MPSGraphTensor* at_floor =
        [g selectWithPredicateTensor:[g equalWithPrimaryTensor:um1
                                               secondaryTensor:minus_one
                                                          name:nil]
                 truePredicateTensor:um1
                falsePredicateTensor:kahan
                                name:nil];
    return [g selectWithPredicateTensor:[g equalWithPrimaryTensor:u secondaryTensor:one name:nil]
                    truePredicateTensor:x
                   falsePredicateTensor:at_floor
                                   name:nil];
}

// ``log(1 + e^x)`` as the eager kernels write it, ``max(x, 0) +
// log1p(e^-|x|)``: nothing overflows.  MPSGraph has no log1p, so it is
// Kahan's ratio again, with the sum committed (_CancellingSums.h).
MPSGraphTensor* softplus_graph(MPSGraph* g, MPSGraphTensor* x) {
    MPSDataType dt = x.dataType;
    MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
    MPSGraphTensor* neg_abs =
        [g negativeWithTensor:[g absoluteWithTensor:x name:nil] name:nil];
    MPSGraphTensor* m = [g exponentWithTensor:neg_abs name:nil];
    MPSGraphTensor* u =
        commit_rounding(g, [g additionWithPrimaryTensor:one secondaryTensor:m name:nil]);
    MPSGraphTensor* d = [g subtractionWithPrimaryTensor:u secondaryTensor:one name:nil];
    MPSGraphTensor* kahan =
        [g multiplicationWithPrimaryTensor:[g logarithmWithTensor:u name:nil]
                           secondaryTensor:[g divisionWithPrimaryTensor:m
                                                        secondaryTensor:d
                                                                   name:nil]
                                      name:nil];
    MPSGraphTensor* log1p =
        [g selectWithPredicateTensor:[g equalWithPrimaryTensor:d secondaryTensor:zero name:nil]
                 truePredicateTensor:m
                falsePredicateTensor:kahan
                                name:nil];
    return [g additionWithPrimaryTensor:[g maximumWithPrimaryTensor:x
                                                    secondaryTensor:zero
                                                               name:nil]
                        secondaryTensor:log1p
                                   name:nil];
}

class EluEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "elu"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [&](MPSGraph* g, MPSGraphTensor* x) {
            MPSDataType dt = x.dataType;
            double alpha = 1.0;
            auto it = node.attrs.find("alpha");
            if (it != node.attrs.end()) {
                if (const auto* p = std::get_if<double>(&it->second)) alpha = *p;
            }
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
            MPSGraphTensor* a_const = [g constantWithScalar:alpha dataType:dt];
            MPSGraphTensor* neg_branch =
                [g multiplicationWithPrimaryTensor:a_const
                                   secondaryTensor:expm1_nonpositive(g, x)
                                              name:nil];
            MPSGraphTensor* mask =
                [g greaterThanOrEqualToWithPrimaryTensor:x secondaryTensor:zero name:nil];
            return [g selectWithPredicateTensor:mask
                            truePredicateTensor:x
                           falsePredicateTensor:neg_branch
                                           name:@"elu"];
        });
    }
};

class LeakyReluEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "leaky_relu"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [&](MPSGraph* g, MPSGraphTensor* x) {
            MPSDataType dt = x.dataType;
            double slope = 0.01;
            auto it = node.attrs.find("slope");
            if (it != node.attrs.end()) {
                if (const auto* p = std::get_if<double>(&it->second)) slope = *p;
            }
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
            MPSGraphTensor* s = [g constantWithScalar:slope dataType:dt];
            MPSGraphTensor* sx =
                [g multiplicationWithPrimaryTensor:s secondaryTensor:x name:nil];
            MPSGraphTensor* mask =
                [g greaterThanOrEqualToWithPrimaryTensor:x secondaryTensor:zero name:nil];
            return [g selectWithPredicateTensor:mask
                            truePredicateTensor:x
                           falsePredicateTensor:sx
                                           name:@"leaky_relu"];
        });
    }
};

class SeluEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "selu"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            // SELU: λ · (x > 0 ? x : α(exp(x) - 1))   with α≈1.6733, λ≈1.0507.
            MPSDataType dt = x.dataType;
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
            MPSGraphTensor* alpha =
                [g constantWithScalar:1.6732632423543772 dataType:dt];
            MPSGraphTensor* lambda =
                [g constantWithScalar:1.0507009873554805 dataType:dt];
            MPSGraphTensor* neg_branch =
                [g multiplicationWithPrimaryTensor:alpha
                                   secondaryTensor:expm1_nonpositive(g, x)
                                              name:nil];
            MPSGraphTensor* mask =
                [g greaterThanOrEqualToWithPrimaryTensor:x secondaryTensor:zero name:nil];
            MPSGraphTensor* sel =
                [g selectWithPredicateTensor:mask
                         truePredicateTensor:x
                        falsePredicateTensor:neg_branch
                                        name:nil];
            return [g multiplicationWithPrimaryTensor:lambda
                                       secondaryTensor:sel
                                                  name:@"selu"];
        });
    }
};

class MishEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "mish"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            // mish(x) = x · tanh(log(1 + e^x)), and that tanh is a ratio of
            // exponentials, n / (n + m) with e = e^-|x|:
            //   x > 0:  n = 1 + 2e,     m = 2e²
            //   x <= 0: n = e (2 + e),  m = 2
            // Every term is positive.  MPSGraph's own tanh answers 0 for 1e-9.
            MPSDataType dt = x.dataType;
            MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
            MPSGraphTensor* two = [g constantWithScalar:2.0 dataType:dt];
            MPSGraphTensor* right =
                [g greaterThanWithPrimaryTensor:x
                                secondaryTensor:[g constantWithScalar:0.0 dataType:dt]
                                           name:nil];
            const auto mul = [g](MPSGraphTensor* a, MPSGraphTensor* b) {
                return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
            };
            const auto add = [g](MPSGraphTensor* a, MPSGraphTensor* b) {
                return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
            };
            const auto pick = [g, right](MPSGraphTensor* a, MPSGraphTensor* b) {
                return [g selectWithPredicateTensor:right
                                truePredicateTensor:a
                               falsePredicateTensor:b
                                               name:nil];
            };
            MPSGraphTensor* neg_abs =
                [g negativeWithTensor:[g absoluteWithTensor:x name:nil] name:nil];
            MPSGraphTensor* e = [g exponentWithTensor:neg_abs name:nil];
            MPSGraphTensor* n = pick(add(one, mul(two, e)), mul(e, add(two, e)));
            MPSGraphTensor* m = pick(mul(two, mul(e, e)), two);
            return [g multiplicationWithPrimaryTensor:x
                                       secondaryTensor:[g divisionWithPrimaryTensor:n
                                                                    secondaryTensor:add(n, m)
                                                                               name:nil]
                                                  name:@"mish"];
        });
    }
};

class SoftplusEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "softplus"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            // softplus(x) = log(1 + e^x) — beta=1 (Lucid only ships
            // the single-parameter form so no attr lookup needed).
            return softplus_graph(g, x);
        });
    }
};

class HardSigmoidEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "hard_sigmoid"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            // hard_sigmoid(x) = clip((x + 3) / 6, 0, 1).
            MPSDataType dt = x.dataType;
            MPSGraphTensor* three = [g constantWithScalar:3.0 dataType:dt];
            MPSGraphTensor* six = [g constantWithScalar:6.0 dataType:dt];
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
            MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
            MPSGraphTensor* shifted =
                [g additionWithPrimaryTensor:x secondaryTensor:three name:nil];
            MPSGraphTensor* scaled =
                [g divisionWithPrimaryTensor:shifted secondaryTensor:six name:nil];
            MPSGraphTensor* clipped_lo =
                [g maximumWithPrimaryTensor:scaled secondaryTensor:zero name:nil];
            return keep_nan_of(g,
                               [g minimumWithPrimaryTensor:clipped_lo
                                           secondaryTensor:one
                                                      name:@"hard_sigmoid"],
                               x);
        });
    }
};

class HardSwishEmitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "hard_swish"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            // hard_swish(x) = x · clip((x + 3) / 6, 0, 1).
            MPSDataType dt = x.dataType;
            MPSGraphTensor* three = [g constantWithScalar:3.0 dataType:dt];
            MPSGraphTensor* six = [g constantWithScalar:6.0 dataType:dt];
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
            MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:dt];
            MPSGraphTensor* shifted =
                [g additionWithPrimaryTensor:x secondaryTensor:three name:nil];
            MPSGraphTensor* scaled =
                [g divisionWithPrimaryTensor:shifted secondaryTensor:six name:nil];
            MPSGraphTensor* clipped_lo =
                [g maximumWithPrimaryTensor:scaled secondaryTensor:zero name:nil];
            MPSGraphTensor* hs =
                [g minimumWithPrimaryTensor:clipped_lo secondaryTensor:one name:nil];
            return [g multiplicationWithPrimaryTensor:x
                                       secondaryTensor:hs
                                                  name:@"hard_swish"];
        });
    }
};

class Relu6Emitter final : public OpEmitter {
public:
    std::string_view op_name() const override { return "relu6"; }
    bool emit(BuilderContext& ctx, const OpNode& node) override {
        return emit_unary(ctx, node, [](MPSGraph* g, MPSGraphTensor* x) {
            MPSDataType dt = x.dataType;
            MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:dt];
            MPSGraphTensor* six = [g constantWithScalar:6.0 dataType:dt];
            MPSGraphTensor* lo = [g maximumWithPrimaryTensor:x secondaryTensor:zero name:nil];
            return keep_nan_of(
                g, [g minimumWithPrimaryTensor:lo secondaryTensor:six name:@"relu6"], x);
        });
    }
};

// One file-scope registrar for the whole family — keeps the .o
// reachable from `--gc-sections` via a single anchor (the binding
// layer touches it under that name).
struct ActivationEmitterRegistrar {
    ActivationEmitterRegistrar() {
        register_emitter(std::make_unique<ReluEmitter>());
        register_emitter(std::make_unique<SigmoidEmitter>());
        register_emitter(std::make_unique<TanhEmitter>());
        register_emitter(std::make_unique<SiluEmitter>());
        register_emitter(std::make_unique<GeluEmitter>());
        register_emitter(std::make_unique<GeluExactEmitter>());
        // R1 additions.
        register_emitter(std::make_unique<EluEmitter>());
        register_emitter(std::make_unique<LeakyReluEmitter>());
        register_emitter(std::make_unique<SeluEmitter>());
        register_emitter(std::make_unique<MishEmitter>());
        register_emitter(std::make_unique<SoftplusEmitter>());
        register_emitter(std::make_unique<HardSigmoidEmitter>());
        register_emitter(std::make_unique<HardSwishEmitter>());
        register_emitter(std::make_unique<Relu6Emitter>());
    }
};

[[maybe_unused]] static const ActivationEmitterRegistrar g_activation_registrar;

}  // namespace

}  // namespace lucid::compile
