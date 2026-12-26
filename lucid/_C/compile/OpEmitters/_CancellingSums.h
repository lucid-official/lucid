// lucid/_C/compile/OpEmitters/_CancellingSums.h
//
// Where an addition and a subtraction cancel inside a compiled graph (LCD-1033).
//
// MPSGraph's algebraic simplifier cancels a sum against one of its own terms:
//
//     (a + b) - a  ->  b          a - (a - b)  ->  b
//     (a + b) - b  ->  a          (a - b) + b  ->  a        b + (a - b)  ->  a
//
// and, with constants, ``(x + C) - C`` and ``(x + C) + (-C)`` go to ``x``.  In
// real arithmetic that is the same value.  In float32 the sum rounds before the
// subtraction reads it, so the left side is the *rounding error* of the sum,
// and the right side is not: ``(1e-8 + 1) - 1`` is ``0`` where the rewrite
// hands back ``1e-8``.  Anything that recovers that error is cancelled with it
// — ``log1p`` (``u = 1 + x``, then ``u - 1``), the Kahan / Fast2Sum
// compensation ``(t - s) - y``, the ``(x + 2^k) - 2^k`` round-to-integer trick.
// Measured on 4096 random float32 pairs, 1900 of them differ from eager by
// the whole error term, and ``(x + 1e6) - 1e6`` differs in all of them.
//
// The simplifier matches the operands by identity, so it needs the sum itself
// to be what the subtraction reads.  ``commit_rounding`` puts one value-neutral
// op between the two (the launder ``sub_pos_zero`` already uses against the
// zero fold, _SignedZero.h), and the pattern no longer matches.  The pass is
// local: each add / sub emitter records its operands under slot names no VJP
// uses, keyed by its output id, and the add / sub that reads that output asks
// ``commit_before`` whether its own operands close a cancelling pair.  Only
// those pairs pay for the extra ops.
//
// Operands are matched by value, not by tensor, because MPSGraph sees through an
// op that only moves values and merges two nodes that compute the same thing
// before it simplifies (LCD-1038).  ``note_value``, called by ``emit_node`` after
// every node, numbers each result: a moves-only op's output has the value of its
// input (and carries its records), and a pure op's output has the value of the
// first node with the same name, attributes, input values, dtype and shape.
// That is one hash lookup a node, with no walk over the graph.  An op that is
// not listed as pure (random draws, dropout, anything with state) is never
// merged.  Two values taken for equal that are not (a permutation and its
// operand) cost one value-neutral commit, never a wrong answer.
//
// A constant is told from another constant by kind, not by value: any ``full``
// splat marked in _SignedZero.h counts.  ``(x + C1) - C2`` with C1 != C2 is not
// cancelled by the simplifier, but folding it to ``x + (C1 - C2)`` rounds once
// where eager rounds twice, so committing it too is the faithful answer, and the
// pair is rare enough that the three extra ops are not a cost anyone sees.
//
// Only a cancelling pair is rounded early.  A fused half chain with nothing to
// cancel (``(a + b) + c``) still rounds once at its end, unlike eager.
//
// Objective-C++ only.

#pragma once

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <unordered_set>
#include <variant>
#include <vector>

#include "../../core/Dtype.h"
#include "../MpsDtype.h"
#include "../TraceIR.h"
#include "OpEmitter.h"
#include "_SignedZero.h"

namespace lucid::compile {

inline constexpr const char* kSumLhsSlot = "cancel:sum_lhs";
inline constexpr const char* kSumRhsSlot = "cancel:sum_rhs";
inline constexpr const char* kDiffLhsSlot = "cancel:diff_lhs";
inline constexpr const char* kDiffRhsSlot = "cancel:diff_rhs";
inline constexpr const char* kConstTermSlot = "cancel:const_term";
inline constexpr const char* kValueSlot = "cancel:value";
// A complex constant: _SignedZero.h marks only real fills.
inline constexpr const char* kComplexConstSlot = "cancel:complex_const";

enum class Additive { Add, Sub };

// Which operands of the add / sub about to be emitted must be committed.
struct RoundingCommit {
    bool lhs = false;
    bool rhs = false;
};

// ``x`` itself, as a value no later rewrite can see through.  A complex value
// is committed lane by lane: the simplifier cancels complex pairs too, and the
// launder's ``abs`` / ``min`` are real ops.  A half value is also rounded here:
// a fused half chain keeps its intermediates in float32 and rounds once, where
// eager rounded the sum before the subtraction read it (the int16 round trip of
// ``commit_half_before_widen``, MpsDtype.h).
inline MPSGraphTensor* commit_rounding(MPSGraph* g, MPSGraphTensor* x) {
    if (x.dataType == MPSDataTypeComplexFloat32) {
        MPSGraphTensor* re = [g realPartOfTensor:x name:nil];
        MPSGraphTensor* im = [g imaginaryPartOfTensor:x name:nil];
        return [g complexTensorWithRealTensor:sub_pos_zero(g, re, zero_splat_like(g, re))
                              imaginaryTensor:sub_pos_zero(g, im, zero_splat_like(g, im))
                                         name:nil];
    }
    MPSGraphTensor* laundered = sub_pos_zero(g, x, zero_splat_like(g, x));
    return commit_half_before_widen(g, laundered, MPSDataTypeFloat32);
}

namespace cancelling_sums_detail {

// What ``id`` holds: the tensor it was first computed as.
inline void* value_of(const BuilderContext& ctx, TensorId id) {
    void* value = ctx.resolve_saved(id, kValueSlot);
    return value != nullptr ? value : ctx.resolve(id);
}

inline bool is_traced_value(const BuilderContext& ctx, TensorId id, void* value) {
    return value != nullptr && value_of(ctx, id) == value;
}

inline bool is_constant(const BuilderContext& ctx, TensorId id) {
    return is_const_splat(ctx, id) || ctx.resolve_saved(id, kComplexConstSlot) != nullptr;
}

// ``node`` builds a complex constant: a complex fill, or ``complex`` of two.
inline bool is_complex_const(const BuilderContext& ctx, const OpNode& node) {
    if (node.outputs.size() != 1 || !is_complex(node.outputs[0].dtype))
        return false;
    if (node.name == "complex")
        return node.inputs.size() == 2 && is_const_splat(ctx, node.inputs[0]) &&
               is_const_splat(ctx, node.inputs[1]);
    return node.inputs.empty() &&
           (node.name == "full" || node.name == "ones" || node.name == "zeros");
}

// ``id`` is a sum / difference with a constant term (a bias, an offset).
inline bool has_const_term(const BuilderContext& ctx, TensorId id) {
    return ctx.resolve_saved(id, kConstTermSlot) != nullptr;
}

// ``id`` is a difference ``x - y`` and ``other`` is ``y``: adding ``other`` back
// returns ``x``.
inline bool difference_returns_with(const BuilderContext& ctx, TensorId diff, TensorId other) {
    return is_traced_value(ctx, other, ctx.resolve_saved(diff, kDiffRhsSlot));
}

// ``id`` is a sum ``x + y`` and ``other`` is ``x`` or ``y``: taking ``other`` off
// returns the rest.
inline bool sum_cancels_with(const BuilderContext& ctx, TensorId sum, TensorId other) {
    return is_traced_value(ctx, other, ctx.resolve_saved(sum, kSumLhsSlot)) ||
           is_traced_value(ctx, other, ctx.resolve_saved(sum, kSumRhsSlot));
}

// Whether ``node`` produces a value that rounds, real or complex.
inline bool rounds(const OpNode& node) {
    if (node.outputs.empty())
        return false;
    const Dtype dt = node.outputs[0].dtype;
    return is_floating_point(dt) || is_complex(dt);
}

// The table of first nodes, kept in the saved-state side table under an id no
// trace value has.
inline constexpr std::int64_t kValueTableId = -2;

// Ops whose result is fixed by their inputs and attributes.  An allowlist: an op
// that draws, keeps state or is unknown here is never taken for equal to another.
inline bool is_pure(const std::string& name) {
    static const std::unordered_set<std::string_view> kPure{
        // fills
        "arange", "full", "linspace", "ones", "zeros",
        // elementwise
        "abs", "add", "arccos", "arcsin", "arctan", "ceil", "clip", "cos", "cosh", "cube",
        "cube_root", "div", "elu", "erf", "erfinv", "exp", "floor", "floordiv", "fmod", "gelu",
        "gelu_exact", "hard_sigmoid", "hard_swish", "leaky_relu", "log", "log2", "log_softmax",
        "maximum", "minimum", "mish", "mul", "neg", "nextafter", "pow", "pow_scalar", "reciprocal",
        "relu", "relu6", "remainder", "round", "rpow_scalar", "rsqrt", "selu", "sigmoid", "sign",
        "silu", "sin", "sinh", "softmax", "softplus", "sqrt", "square", "sub", "tan", "tanh",
        "trunc",
        // products, reductions, layers without state
        "conv1d", "conv2d", "conv3d", "dot", "inner", "layer_norm", "linear", "matmul", "mean",
        "outer", "prod", "rms_norm", "sum", "var",
        // lanes and data movement that is not a plain move
        "bitcast", "complex", "concatenate", "conj", "embedding", "gather", "imag", "masked_fill",
        "real", "split", "split_at", "stack", "unbind", "view_as_complex", "view_as_real", "where"};
    return kPure.count(name) != 0;
}

inline void append_raw(std::string& key, const void* data, std::size_t size) {
    key.append(static_cast<const char*>(data), size);
}

// ``value`` by content, so that two constants are equal only bit for bit.
inline void append_attribute(std::string& key, const AttributeValue& value) {
    const std::size_t kind = value.index();
    append_raw(key, &kind, sizeof kind);
    std::visit(
        [&key](const auto& held) {
            using Held = std::decay_t<decltype(held)>;
            if constexpr (std::is_same_v<Held, std::string> ||
                          std::is_same_v<Held, std::vector<std::int64_t>>) {
                const std::size_t count = held.size();
                append_raw(key, &count, sizeof count);
                append_raw(key, held.data(), count * sizeof(typename Held::value_type));
            } else {
                append_raw(key, &held, sizeof held);
            }
        },
        value);
}

// What output ``index`` of ``node`` computes, as a string two equal nodes share.
inline std::string value_key(const BuilderContext& ctx, const OpNode& node, std::size_t index) {
    std::vector<const void*> operands;
    operands.reserve(node.inputs.size());
    for (const TensorId id : node.inputs)
        operands.push_back(value_of(ctx, id));
    if (node.name == "add" || node.name == "mul" || node.name == "maximum" ||
        node.name == "minimum")
        std::sort(operands.begin(), operands.end());
    std::vector<const std::pair<const std::string, AttributeValue>*> attrs;
    attrs.reserve(node.attrs.size());
    for (const auto& attr : node.attrs)
        attrs.push_back(&attr);
    std::sort(attrs.begin(), attrs.end(),
              [](const auto* a, const auto* b) { return a->first < b->first; });

    std::string key = node.name;
    key.push_back('\0');
    const std::size_t arity = operands.size();
    append_raw(key, &arity, sizeof arity);
    append_raw(key, operands.data(), arity * sizeof(const void*));
    for (const auto* attr : attrs) {
        key += attr->first;
        key.push_back('\0');
        append_attribute(key, attr->second);
    }
    const TensorMeta& out = node.outputs[index];
    append_raw(key, &index, sizeof index);
    append_raw(key, &out.dtype, sizeof out.dtype);
    append_raw(key, out.shape.data(), out.shape.size() * sizeof(out.shape[0]));
    return key;
}

}  // namespace cancelling_sums_detail

// The commits the add / sub about to be emitted owes its operands ``P`` and ``Q``.
// ``add``: a difference read together with the term it removed (``(x - y) + y``),
// or a constant offset read together with a constant.  ``sub``: a sum read
// together with one of its terms (``(x + y) - y``), a constant offset read
// together with a constant, ``x - (x - y)``, or a constant minus a constant
// offset (``C - (C - x)``).
inline RoundingCommit commit_before(const BuilderContext& ctx, const OpNode& node, Additive kind) {
    using namespace cancelling_sums_detail;
    RoundingCommit out;
    if (node.inputs.size() != 2 || !rounds(node))
        return out;
    const TensorId p = node.inputs[0];
    const TensorId q = node.inputs[1];
    const bool const_offset_meets_const_lhs = has_const_term(ctx, p) && is_constant(ctx, q);
    if (kind == Additive::Sub) {
        out.lhs = sum_cancels_with(ctx, p, q) || const_offset_meets_const_lhs;
        out.rhs = is_traced_value(ctx, p, ctx.resolve_saved(q, kDiffLhsSlot)) ||
                  (is_constant(ctx, p) && has_const_term(ctx, q));
        return out;
    }
    out.lhs = difference_returns_with(ctx, p, q) || const_offset_meets_const_lhs;
    out.rhs = difference_returns_with(ctx, q, p) || (has_const_term(ctx, q) && is_constant(ctx, p));
    return out;
}

// Note the operands of a floating add / sub under its output id, for the next
// add / sub that reads it.
inline void record_additive(BuilderContext& ctx, const OpNode& node, Additive kind) {
    if (node.inputs.size() != 2 || !cancelling_sums_detail::rounds(node))
        return;
    void* lhs = cancelling_sums_detail::value_of(ctx, node.inputs[0]);
    void* rhs = cancelling_sums_detail::value_of(ctx, node.inputs[1]);
    const TensorId out = node.outputs[0].id;
    ctx.stash_saved(out, kind == Additive::Add ? kSumLhsSlot : kDiffLhsSlot, lhs);
    ctx.stash_saved(out, kind == Additive::Add ? kSumRhsSlot : kDiffRhsSlot, rhs);
    const bool lhs_const = cancelling_sums_detail::is_constant(ctx, node.inputs[0]);
    const bool rhs_const = cancelling_sums_detail::is_constant(ctx, node.inputs[1]);
    if (lhs_const != rhs_const)
        ctx.stash_saved(out, kConstTermSlot, lhs_const ? lhs : rhs);
}

// Number the results of ``node``; ``emit_node`` calls it after every op.  The
// output of a moves-only op takes the value of its input and the sum /
// difference records with it, and the output of a pure op takes the value of the
// first node that computed the same thing.
inline void note_value(BuilderContext& ctx, const OpNode& node) {
    using namespace cancelling_sums_detail;
    if (is_complex_const(ctx, node)) {
        const TensorId made = node.outputs[0].id;
        ctx.stash_saved(made, kComplexConstSlot, ctx.resolve(made));
    }
    // ``moves_values_only`` answers for a zero splat, so it leaves out a cast
    // to complex, which moves a value all the same.
    const bool widens_to_complex =
        node.name == "astype" && !node.outputs.empty() && is_complex(node.outputs[0].dtype);
    if (!node.inputs.empty() && node.outputs.size() == 1 &&
        (moves_values_only(node) || widens_to_complex)) {
        const TensorId in = node.inputs[0];
        const TensorId out = node.outputs[0].id;
        ctx.stash_saved(out, kValueSlot, value_of(ctx, in));
        for (const char* slot : {kSumLhsSlot, kSumRhsSlot, kDiffLhsSlot, kDiffRhsSlot,
                                 kConstTermSlot, kComplexConstSlot})
            if (void* record = ctx.resolve_saved(in, slot))
                ctx.stash_saved(out, slot, record);
        return;
    }
    if (!is_pure(node.name))
        return;
    const TensorId table{kValueTableId};
    for (std::size_t i = 0; i < node.outputs.size(); ++i) {
        const TensorId out = node.outputs[i].id;
        void* tensor = ctx.resolve(out);
        if (tensor == nullptr)
            continue;  // a dead piece of a multi-output op
        const std::string key = value_key(ctx, node, i);
        if (void* first = ctx.resolve_saved(table, key))
            ctx.stash_saved(out, kValueSlot, first);
        else
            ctx.stash_saved(table, key, tensor);
    }
}

}  // namespace lucid::compile
