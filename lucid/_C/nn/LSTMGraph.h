// lucid/_C/nn/LSTMGraph.h
//
// The ``create_graph`` backward of one LSTM layer.  The eager BPTT runs on
// storages, so its result is not a function of anything autograd can follow.
// This runs the recurrence again as recorded ops and differentiates that: the
// gradients come with a graph, and only a backward that asks for one pays.

#pragma once

#include <array>
#include <vector>

#include "../api.h"
#include "../backend/IBackend.h"
#include "../core/fwd.h"

namespace lucid {

// ``args`` are the forward's operands after any autocast casts,
// ``{input, h0, c0, wih, whh, bih, bhh[, whr]}``; ``seeds`` the gradients of
// ``{output, hn, cn}``, null for an output no gradient reached.  Returns one
// gradient per argument, null for one that does not require it.  Grad mode
// must be on.
LUCID_API std::vector<TensorImplPtr> lstm_graph_grads(const std::vector<TensorImplPtr>& args,
                                                      const std::array<TensorImplPtr, 3>& seeds,
                                                      const backend::IBackend::LstmOpts& opts);

}  // namespace lucid
