// lucid/_C/nn/PoolNd.h
//
// Autograd-aware N-dimensional MaxPool and AvgPool for $N \in \{1, 2, 3\}$.
//
// MaxPool slides a window over each spatial axis and emits the maximum
// element; AvgPool emits the arithmetic mean.  The output extent on
// each axis follows
//
// $$
// O_i = \left\lfloor
//   \frac{S_i + 2 p_i - K_i}{s_i} + 1
// \right\rfloor.
// $$
//
// A max pool may spread the taps of its window by a dilation $d_i$, and then
// $O_i = \lfloor (S_i + 2 p_i - d_i (K_i - 1) - 1) / s_i \rfloor + 1$.
//
// ``MaxPoolNdBackward`` saves the argmax indices produced by the forward
// pass so that the backward pass can scatter ``grad_out`` only to the
// winning element of each window (a sparse routing).  ``AvgPoolNdBackward``
// stores no activations — the gradient is distributed uniformly across all
// elements of the window.
//
// When ``stride[i] == 0`` is passed to the public entry-point functions
// the forward pass treats it as a sentinel meaning "use ``K[i]``" — i.e.
// non-overlapping windows, the default for classic pooling layers.

#pragma once

#include <vector>

#include "../api.h"
#include "../autograd/FuncOp.h"
#include "../core/AmpPolicy.h"
#include "../core/OpSchema.h"
#include "../core/Storage.h"
#include "../core/fwd.h"

namespace lucid {

// Autograd node for N-dimensional max pooling.
//
// Each output element is the maximum of a $K_0 \times \cdots \times
// K_{N-1}$ window of the (optionally zero-padded) input:
// $y[b, c, o] = \max_{0 \le k < K} x[b, c, s\,o + k]$ (extended to
// $N$ axes).  The forward pass also produces a tensor of *argmax*
// plane-local indices into the *unpadded* input (size prod(S)), with a
// negative entry marking a window that saw only padding; these are saved as
// ``saved_argmax_`` and consumed by the backward pass to route each
// gradient back to exactly one input element.
//
// Attributes
// ----------
// schema_v1 : OpSchema
//     Registered op (``"max_pool1d"`` / ``"max_pool2d"`` /
//     ``"max_pool3d"``, ``AmpPolicy::KeepInput``).
// K_ : int[N]
//     Pooling window size per spatial axis.
// stride_ : int[N]
//     Per-axis stride (already resolved from the ``0`` sentinel during
//     the forward pass).
// pad_ : int[N]
//     Per-axis zero-padding.
// saved_argmax_ : Storage
//     Flat indices of the per-window winners; same logical shape as
//     the output.
template <int N>

class LUCID_API MaxPoolNdBackward : public FuncOp<MaxPoolNdBackward<N>, 1> {
public:
    static constexpr bool kKeepsOwnValues = true;
    static const OpSchema schema_v1;
    int K_[N];                // Pooling window size per axis.
    int stride_[N];           // Stride per axis (already resolved from 0 in forward).
    int pad_[N];              // Zero-padding per axis.
    bool ceil_mode_ = false;  // Ceiling output sizing.
    int dilation_[N];         // Spacing between window taps (1 for a plain window).
    // Winner index per output element, plane-local into the unpadded
    // input; -1 where the window covered only padding.  Verified against
    // cpu::max_pool2d_backward_typed, which writes dxb[idx] += gb[o] with
    // dxb offset by (b*C + c) * H * W and no crop.
    Storage saved_argmax_;

    void release_own_saved() { clear_saved(saved_argmax_); }

    // Graph-mode backward — the same scatter, written in ops.
    std::vector<TensorImplPtr> apply_for_graph(const TensorImplPtr& grad_out) override;

    // Forward — pool each window down to its maximum element.
    //
    // Parameters
    // ----------
    // x : TensorImplPtr
    //     Input of shape ``(B, C, S_0, ..., S_{N-1})``.
    // K : array<int, N>
    //     Per-axis window size.
    // stride : array<int, N>
    //     Per-axis stride.  ``stride[i] == 0`` defaults to ``K[i]``
    //     (non-overlapping windows).
    // pad : array<int, N>
    //     Per-axis zero-padding amount.
    // ceil_mode : bool
    //     Ceiling output sizing.
    // dilation : const int*
    //     ``N`` per-axis tap spacings, or ``nullptr`` for 1.
    // winners : Storage*
    //     When not ``nullptr``, receives the saved winner indices.
    //
    // Returns
    // -------
    // TensorImplPtr
    //     Output of shape ``(B, C, O_0, ..., O_{N-1})`` with each
    //     $O_i = \lfloor (S_i + 2 p_i - K_i)/s_i + 1 \rfloor$.
    //
    // Raises
    // ------
    // ShapeMismatch
    //     If the input rank disagrees with ``N + 2`` or any computed
    //     output extent is non-positive.
    static TensorImplPtr forward(const TensorImplPtr& x,
                                 const int (&K)[N],
                                 const int (&stride)[N],
                                 const int (&pad)[N],
                                 bool ceil_mode = false,
                                 const int* dilation = nullptr,
                                 Storage* winners = nullptr);

    // Backward — scatter ``grad_out`` into the input positions recorded
    // in ``saved_argmax_``.  Elements that did not win any window
    // receive zero gradient.
    //
    // Parameters
    // ----------
    // grad_out : Storage
    //     Upstream gradient shaped like the forward output.
    //
    // Returns
    // -------
    // vector<Storage>
    //     Single-element vector containing ``dx`` with the original
    //     input shape.
    std::vector<Storage> apply(Storage grad_out) override;
};

// Autograd node for N-dimensional average pooling.
//
// Each output element is the arithmetic mean of a $K_0 \times \cdots
// \times K_{N-1}$ window of the (optionally zero-padded) input.  No
// activations need to be saved — the backward pass is a uniform scatter
// that distributes each output gradient over the $\prod_i K_i$ input
// elements of its window.
//
// Attributes
// ----------
// schema_v1 : OpSchema
//     Registered op (``"avg_pool1d"`` / ``"avg_pool2d"`` /
//     ``"avg_pool3d"``, ``AmpPolicy::KeepInput``).
// K_ : int[N]
//     Pooling window size per axis.
// stride_ : int[N]
//     Per-axis stride (already resolved from the ``0`` sentinel).
// pad_ : int[N]
//     Per-axis zero-padding.
template <int N>

class LUCID_API AvgPoolNdBackward : public FuncOp<AvgPoolNdBackward<N>, 1> {
public:
    static const OpSchema schema_v1;
    int K_[N];
    int stride_[N];
    int pad_[N];
    bool ceil_mode_ = false;         // Ceiling output sizing.
    bool count_include_pad_ = true;  // Whether padding counts in the divisor.

    // Graph-mode backward.  Covers the non-overlapping, unpadded window —
    // which is what ``avg_pool2d(x, k)`` means — and refuses the rest
    // rather than answering it wrongly; see the definition.
    std::vector<TensorImplPtr> apply_for_graph(const TensorImplPtr& grad_out) override;

    // Forward — emit the mean of each window.
    //
    // Parameters
    // ----------
    // x : TensorImplPtr
    //     Input of shape ``(B, C, S_0, ..., S_{N-1})``.
    // K : array<int, N>
    //     Per-axis window size.
    // stride : array<int, N>
    //     Per-axis stride.  ``stride[i] == 0`` defaults to ``K[i]``.
    // pad : array<int, N>
    //     Per-axis zero-padding amount.
    //
    // Returns
    // -------
    // TensorImplPtr
    //     Output of shape ``(B, C, O_0, ..., O_{N-1})`` with each
    //     $O_i = \lfloor (S_i + 2 p_i - K_i)/s_i + 1 \rfloor$.
    //
    // Raises
    // ------
    // ShapeMismatch
    //     If the input rank disagrees with ``N + 2`` or any computed
    //     output extent is non-positive.
    static TensorImplPtr forward(const TensorImplPtr& x,
                                 const int (&K)[N],
                                 const int (&stride)[N],
                                 const int (&pad)[N],
                                 bool ceil_mode = false,
                                 bool count_include_pad = true);

    // Backward — distribute ``grad_out`` evenly over each pooling
    // window (each contributing element receives ``1 / prod(K)`` of the
    // upstream gradient).
    //
    // Parameters
    // ----------
    // grad_out : Storage
    //     Upstream gradient shaped like the forward output.
    //
    // Returns
    // -------
    // vector<Storage>
    //     Single-element vector containing ``dx``.
    std::vector<Storage> apply(Storage grad_out) override;
};

using MaxPool1dBackward = MaxPoolNdBackward<1>;
using MaxPool2dBackward = MaxPoolNdBackward<2>;
using MaxPool3dBackward = MaxPoolNdBackward<3>;
using AvgPool1dBackward = AvgPoolNdBackward<1>;
using AvgPool2dBackward = AvgPoolNdBackward<2>;
using AvgPool3dBackward = AvgPoolNdBackward<3>;

// One-dimensional max pooling over a batch of sequences.
//
// Emits the maximum of each sliding window of length ``KL`` along the
// last axis of the input.
//
// Parameters
// ----------
// x : TensorImplPtr
//     Input of shape ``(B, C, L)``.
// KL : int
//     Window length.
// stride_l : int, optional
//     Stride.  ``0`` is a sentinel meaning "use ``KL``" (non-overlapping
//     windows).  Default: ``0``.
// pad_l : int, optional
//     Zero-padding added to both ends.  Default: ``0``.
//
// Returns
// -------
// TensorImplPtr
//     Output of shape ``(B, C, L_out)`` where
//     $L_\text{out} = \lfloor (L + 2 p - KL)/s + 1 \rfloor$.
LUCID_API TensorImplPtr max_pool1d_op(
    const TensorImplPtr& x, int KL, int stride_l = 0, int pad_l = 0, bool ceil_mode = false);

// Two-dimensional max pooling over a batch of feature maps.
//
// Emits the maximum of each $KH \times KW$ sliding window.  Provides
// local translation invariance and is the canonical downsampling
// primitive in convolutional classification networks.
//
// Parameters
// ----------
// x : TensorImplPtr
//     Input of shape ``(B, C, H, W)``.
// KH, KW : int
//     Per-axis window size.
// stride_h, stride_w : int, optional
//     Per-axis stride.  ``0`` is a sentinel meaning "use ``K``".
//     Default: ``0``.
// pad_h, pad_w : int, optional
//     Per-axis zero-padding.  Default: ``0``.
//
// Returns
// -------
// TensorImplPtr
//     Output of shape ``(B, C, H_out, W_out)`` with
//     $H_\text{out} = \lfloor (H + 2 p_h - KH)/s_h + 1 \rfloor$
//     and analogously for $W_\text{out}$.
LUCID_API TensorImplPtr max_pool2d_op(const TensorImplPtr& x,
                                      int KH,
                                      int KW,
                                      int stride_h = 0,
                                      int stride_w = 0,
                                      int pad_h = 0,
                                      int pad_w = 0,
                                      bool ceil_mode = false);

// Three-dimensional max pooling over a batch of volumes.
//
// Emits the maximum of each $KD \times KH \times KW$ window.  Used in
// video classification and volumetric (CT / MRI) models.
//
// Parameters
// ----------
// x : TensorImplPtr
//     Input of shape ``(B, C, D, H, W)``.
// KD, KH, KW : int
//     Per-axis window size.
// stride_d, stride_h, stride_w : int, optional
//     Per-axis stride.  ``0`` is a sentinel for non-overlapping
//     windows.  Default: ``0``.
// pad_d, pad_h, pad_w : int, optional
//     Per-axis zero-padding.  Default: ``0``.
//
// Returns
// -------
// TensorImplPtr
//     Output of shape ``(B, C, D_out, H_out, W_out)``.
LUCID_API TensorImplPtr max_pool3d_op(const TensorImplPtr& x,
                                      int KD,
                                      int KH,
                                      int KW,
                                      int stride_d = 0,
                                      int stride_h = 0,
                                      int stride_w = 0,
                                      int pad_d = 0,
                                      int pad_h = 0,
                                      int pad_w = 0,
                                      bool ceil_mode = false);

// Max pooling that also reports where each maximum sat.
//
// ``N`` is the length of ``kernel``: 1, 2 or 3 spatial dimensions.  The indices are int64,
// flat into the input's unpadded spatial extent (per ``(B, C)`` plane), the first maximum in
// row-major window order winning a tie and a NaN beating every number; a window that holds
// no input element reports -1.  A program being traced cannot take this call (the trace has
// no op for the indices or the dilation), so it is refused there.
//
// Returns
// -------
// vector<TensorImplPtr>
//     ``{values, indices}``, both ``(B, C, O_0, ..., O_{N-1})``.
LUCID_API std::vector<TensorImplPtr> max_pool_with_indices_op(const TensorImplPtr& x,
                                                              const std::vector<int>& kernel,
                                                              const std::vector<int>& stride,
                                                              const std::vector<int>& padding,
                                                              const std::vector<int>& dilation,
                                                              bool ceil_mode = false);

// One-dimensional average pooling over a batch of sequences.
//
// Emits the arithmetic mean of each sliding window of length ``KL``.
//
// Parameters
// ----------
// x : TensorImplPtr
//     Input of shape ``(B, C, L)``.
// KL : int
//     Window length.
// stride_l : int, optional
//     Stride.  ``0`` is a sentinel meaning "use ``KL``".  Default: ``0``.
// pad_l : int, optional
//     Zero-padding added to both ends.  Default: ``0``.
//
// Returns
// -------
// TensorImplPtr
//     Output of shape ``(B, C, L_out)`` where
//     $L_\text{out} = \lfloor (L + 2 p - KL)/s + 1 \rfloor$.
LUCID_API TensorImplPtr avg_pool1d_op(const TensorImplPtr& x,
                                      int KL,
                                      int stride_l = 0,
                                      int pad_l = 0,
                                      bool ceil_mode = false,
                                      bool count_include_pad = true);

// Two-dimensional average pooling over a batch of feature maps.
//
// Smooth, differentiable counterpart to ``max_pool2d_op``.  A common
// choice for *global average pooling* heads (use a kernel equal to the
// full spatial extent).
//
// Parameters
// ----------
// x : TensorImplPtr
//     Input of shape ``(B, C, H, W)``.
// KH, KW : int
//     Per-axis window size.
// stride_h, stride_w : int, optional
//     Per-axis stride.  ``0`` is a sentinel for non-overlapping windows.
//     Default: ``0``.
// pad_h, pad_w : int, optional
//     Per-axis zero-padding.  Default: ``0``.
//
// Returns
// -------
// TensorImplPtr
//     Output of shape ``(B, C, H_out, W_out)``.
LUCID_API TensorImplPtr avg_pool2d_op(const TensorImplPtr& x,
                                      int KH,
                                      int KW,
                                      int stride_h = 0,
                                      int stride_w = 0,
                                      int pad_h = 0,
                                      int pad_w = 0,
                                      bool ceil_mode = false,
                                      bool count_include_pad = true);

// Three-dimensional average pooling over a batch of volumes.
//
// The natural extension of 2-D average pooling for video and
// volumetric data.
//
// Parameters
// ----------
// x : TensorImplPtr
//     Input of shape ``(B, C, D, H, W)``.
// KD, KH, KW : int
//     Per-axis window size.
// stride_d, stride_h, stride_w : int, optional
//     Per-axis stride; ``0`` ⇒ ``K``.  Default: ``0``.
// pad_d, pad_h, pad_w : int, optional
//     Per-axis zero-padding.  Default: ``0``.
//
// Returns
// -------
// TensorImplPtr
//     Output of shape ``(B, C, D_out, H_out, W_out)``.
LUCID_API TensorImplPtr avg_pool3d_op(const TensorImplPtr& x,
                                      int KD,
                                      int KH,
                                      int KW,
                                      int stride_d = 0,
                                      int stride_h = 0,
                                      int stride_w = 0,
                                      int pad_d = 0,
                                      int pad_h = 0,
                                      int pad_w = 0,
                                      bool ceil_mode = false,
                                      bool count_include_pad = true);

}  // namespace lucid
