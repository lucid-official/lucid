// lucid/_C/test/compile/test_pending_node.cpp
//
// The unwind rule for a trace node (LCD-1045, LCD-1125, LCD-1134): an exception
// unwinding past it means its op was refused, and the trace keeps no node for
// it, wired or not.  Two things mint — an ``OpScopeFull`` frame and a
// ``PendingNode`` — and both settle through one rule, so each is held to the
// same cases: a refusal, a refusal under another frame, and a refused frame
// that is not the last node in the graph (an erase from the middle of the
// vector).  The Python-side counterpart is
// ``lucid/test/unit/compile/test_pending_node_unwind.py``.

#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "../../compile/Tracer.h"
#include "../../core/Scope.h"
#include "tensor_factory.h"

using namespace lucid;
using namespace lucid::test;

namespace {

struct Refused : std::runtime_error {
    Refused() : std::runtime_error("refused") {}
};

// The two minting frames, each on the same 2-element F32 CPU output so a test
// reads as the order of its frames and nothing else.
struct PendingFrame : compile::PendingNode {
    PendingFrame(compile::Tracer& tracer, const char* name)
        : compile::PendingNode(tracer, name, Device::CPU, Dtype::F32, Shape{2}) {}
};

struct ScopeFrame : OpScopeFull {
    explicit ScopeFrame(const char* name) : OpScopeFull{name, Device::CPU, Dtype::F32, Shape{2}} {}
};

// Runs ``body``, which must throw ``Refused``: the refusal the frames in it unwind through.
template <class Body>
void refused(Body&& body) {
    try {
        body();
    } catch (const Refused&) {
        return;
    }
    FAIL() << "the body did not throw";
}

using Names = std::vector<std::string>;

// One test's trace: a tracer, the id it starts at, and the two tensors a node is wired with
// (made here, before a test installs the tracer, so making them records nothing).
struct TestTrace {
    compile::Tracer tracer;
    std::int64_t first = tracer.graph().next_id;
    TensorImplPtr in = cpu_zeros({2});
    TensorImplPtr out = cpu_zeros({2});

    Names names() const {
        Names found;
        for (const auto& node : tracer.graph().ops)
            found.push_back(node.name);
        return found;
    }
    // Wires the node an op minted last, the way the op wires its result.
    void wire() { tracer.on_op_io({in}, out); }
    // Every frame popped and every id given back.
    void expect_untouched() const {
        EXPECT_TRUE(tracer.graph().ops.empty());
        EXPECT_EQ(tracer.graph().next_id, first);
    }
    // After a refused frame that was not the last to draw an id: the unwind left ``next_id`` where
    // the throw found it (``spent``; wiring draws feed ids too, so it is not a count of nodes), and
    // a node minted next takes exactly that id, above every id a live node holds.
    void expect_spent_ids_stay_spent(std::int64_t spent) {
        EXPECT_EQ(tracer.graph().next_id, spent);
        { PendingFrame again(tracer, "again"); }
        const auto& ops = tracer.graph().ops;
        EXPECT_EQ(ops.back().outputs[0].id, spent);
        for (std::size_t i = 0; i + 1 < ops.size(); ++i) {
            for (const auto& held : ops[i].inputs)
                EXPECT_LT(held, spent);
            for (const auto& held : ops[i].outputs)
                EXPECT_LT(held.id, spent);
        }
    }
};

// A destructor that runs while an exception unwinds is not the refused op: what
// it mints is judged by the exceptions in flight at its own mint.
struct MintsWhileUnwinding {
    compile::Tracer& tracer;
    ~MintsWhileUnwinding() { PendingFrame node(tracer, "from-destructor"); }
};

}  // namespace

// ── PendingNode ──────────────────────────────────────────────────────────────

TEST(PendingNode, ARefusalBeforeWiringPopsTheNodeAndGivesBackItsId) {
    TestTrace t;
    refused([&] {
        PendingFrame node(t.tracer, "refused");
        EXPECT_EQ(t.tracer.graph().ops.size(), 1u);
        throw Refused();
    });
    t.expect_untouched();
}

TEST(PendingNode, ANormalExitKeepsTheNode) {
    TestTrace t;
    {
        PendingFrame node(t.tracer, "kept");
    }
    EXPECT_EQ(t.names(), (Names{"kept"}));
}

TEST(PendingNode, ARefusalAfterWiringPopsTheNodeAndWhatItClaimed) {
    TestTrace t;
    refused([&] {
        PendingFrame node(t.tracer, "wired");
        t.wire();
        throw Refused();
    });
    t.expect_untouched();
    EXPECT_TRUE(t.tracer.external_feeds().empty());
    EXPECT_EQ(t.tracer.lookup_id(t.in.get()), -1);
    EXPECT_EQ(t.tracer.lookup_id(t.out.get()), -1);
}

TEST(PendingNode, ARefusalKeepsAFeedAnEarlierNodeReads) {
    TestTrace t;
    {
        PendingFrame first(t.tracer, "first");
        t.wire();
    }
    const auto feeds = t.tracer.external_feeds().size();
    const auto next = t.tracer.graph().next_id;
    TensorImplPtr other = cpu_zeros({2});
    refused([&] {
        PendingFrame node(t.tracer, "refused");
        t.tracer.on_op_io({t.in}, other);
        throw Refused();
    });
    EXPECT_EQ(t.names(), (Names{"first"}));
    EXPECT_EQ(t.tracer.external_feeds().size(), feeds);
    EXPECT_EQ(t.tracer.graph().next_id, next);
}

TEST(PendingNode, ANodeALaterOneReadsSurvivesTheUnwind) {
    TestTrace t;
    TensorImplPtr last = cpu_zeros({2});
    refused([&] {
        PendingFrame outer(t.tracer, "outer");
        t.wire();
        {
            PendingFrame inner(t.tracer, "inner");
            t.tracer.on_op_io({t.out}, last);
        }
        throw Refused();
    });
    EXPECT_EQ(t.names(), (Names{"outer", "inner"}));
}

TEST(PendingNode, NestedFramesAllPopAndGiveBackEveryId) {
    TestTrace t;
    refused([&] {
        PendingFrame outer(t.tracer, "outer");
        PendingFrame inner(t.tracer, "inner");
        throw Refused();
    });
    t.expect_untouched();
}

TEST(PendingNode, ARefusedFrameBelowAFinishedOneIsErasedFromTheMiddle) {
    TestTrace t;
    std::int64_t spent = 0;
    refused([&] {
        PendingFrame outer(t.tracer, "outer");
        {
            PendingFrame inner(t.tracer, "inner");
            t.wire();
        }
        spent = t.tracer.graph().next_id;
        throw Refused();
    });
    EXPECT_EQ(t.names(), (Names{"inner"}));
    // ``outer`` is not the last node to have drawn an id (``inner`` and its feed came after), so
    // erasing it gives nothing back: reusing its id could collide with a live node's.
    t.expect_spent_ids_stay_spent(spent);
}

TEST(PendingNode, ANodeMintedWhileAnotherExceptionUnwindsIsKeptOnANormalExit) {
    TestTrace t;
    refused([&] {
        PendingFrame outer(t.tracer, "outer");
        MintsWhileUnwinding guard{t.tracer};
        throw Refused();
    });
    EXPECT_EQ(t.names(), (Names{"from-destructor"}));
}

// ── OpScopeFull (the exit hook in Profiler.cpp) ──────────────────────────────

TEST(OpScopeFullUnwind, ARefusalPopsTheNode) {
    TestTrace t;
    compile::TracerInstall install(t.tracer);
    refused([&] {
        ScopeFrame scope("refused");
        throw Refused();
    });
    t.expect_untouched();
}

TEST(OpScopeFullUnwind, NestedScopesAllPop) {
    TestTrace t;
    compile::TracerInstall install(t.tracer);
    refused([&] {
        ScopeFrame outer("outer");
        ScopeFrame inner("inner");
        throw Refused();
    });
    t.expect_untouched();
}

TEST(OpScopeFullUnwind, ARefusedScopeBelowAFinishedOneIsErasedFromTheMiddle) {
    TestTrace t;
    compile::TracerInstall install(t.tracer);
    std::int64_t spent = 0;
    refused([&] {
        ScopeFrame outer("outer");
        {
            ScopeFrame inner("inner");
            t.wire();
        }
        spent = t.tracer.graph().next_id;
        throw Refused();
    });
    EXPECT_EQ(t.names(), (Names{"inner"}));
    t.expect_spent_ids_stay_spent(spent);
}

TEST(OpScopeFullUnwind, AScopeAndAPendingNodeSettleTogetherInEitherOrder) {
    TestTrace t;
    compile::TracerInstall install(t.tracer);
    refused([&] {
        ScopeFrame scope("scope");
        PendingFrame node(t.tracer, "node");
        throw Refused();
    });
    t.expect_untouched();
    refused([&] {
        PendingFrame node(t.tracer, "node");
        ScopeFrame scope("scope");
        throw Refused();
    });
    t.expect_untouched();
}

TEST(OpScopeFullUnwind, TheHookStillKnowsAScopeAfterAnInnerOneCloses) {
    TestTrace t;
    compile::TracerInstall install(t.tracer);
    refused([&] {
        ScopeFrame outer("outer");
        {
            ScopeFrame inner("inner");
        }
        // ``inner`` left its node (a normal exit); ``outer`` must still be settled.
        throw Refused();
    });
    EXPECT_EQ(t.names(), (Names{"inner"}));
}
