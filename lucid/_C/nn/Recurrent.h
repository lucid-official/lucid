// lucid/_C/nn/Recurrent.h
//
// One GRU or Elman RNN layer in one direction, as the two halves of an op that
// records nothing in autograd: ``lucid.nn`` wraps each pair in a
// ``lucid.autograd.Function``, whose ``create_graph`` path is the per-step loop.
// Operands are (T, B, I) input, (1, B, H) h0 and the weights
// ``[W_ih, W_hh, b_ih, b_hh]``, all of one floating dtype and device.  Only the
// Metal backend implements the kernels.

#pragma once

#include <vector>

#include "../api.h"
#include "../core/fwd.h"

namespace lucid {

// {output (T, B, H)}; with ``keep`` also the float32 tensors ``gru_backward_op``
// takes: a second handle on the output and the gates (T, B, 4H).
LUCID_API std::vector<TensorImplPtr> gru_forward_op(const TensorImplPtr& input,
                                                    const TensorImplPtr& h0,
                                                    const std::vector<TensorImplPtr>& weights,
                                                    bool keep);

// {dX, dh0, dW_ih, dW_hh, db_ih, db_hh}.
LUCID_API std::vector<TensorImplPtr> gru_backward_op(const TensorImplPtr& grad_output,
                                                     const TensorImplPtr& input,
                                                     const TensorImplPtr& h0,
                                                     const std::vector<TensorImplPtr>& weights,
                                                     const TensorImplPtr& output,
                                                     const TensorImplPtr& gates);

// The Elman pair, tanh or ``relu``; the forward keeps only the second handle.
LUCID_API std::vector<TensorImplPtr> rnn_forward_op(const TensorImplPtr& input,
                                                    const TensorImplPtr& h0,
                                                    const std::vector<TensorImplPtr>& weights,
                                                    bool relu,
                                                    bool keep);

LUCID_API std::vector<TensorImplPtr> rnn_backward_op(const TensorImplPtr& grad_output,
                                                     const TensorImplPtr& input,
                                                     const TensorImplPtr& h0,
                                                     const std::vector<TensorImplPtr>& weights,
                                                     const TensorImplPtr& output,
                                                     bool relu);

}  // namespace lucid
