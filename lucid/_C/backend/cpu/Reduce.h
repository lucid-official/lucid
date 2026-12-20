// lucid/_C/backend/cpu/Reduce.h
//
// Single-axis reduction primitives used by the CPU backend.  Each function
// reduces one axis of a tensor described by three extent values:
//   outer       — product of all dimensions before the reduce axis
//   reduce_dim  — size of the dimension being reduced
//   inner       — product of all dimensions after the reduce axis
//
// The input layout follows row-major order: element [o, r, i] lives at
// in[o * reduce_dim * inner + r * inner + i].  The output has shape
// [outer, inner] and is written row-major.
//
// sum_axis_f32 uses vDSP_sve for the inner == 1 (contiguous) case because
// vDSP provides a numerically stable single-pass summation that is faster
// than the scalar loop.  The extremes use NEON FMAX / FMIN on a contiguous row,
// and every strided reduction folds a tile of contiguous output columns one row
// at a time (the generic axis_reduce template in Reduce.cpp).
//
// Every function here splits its work over the cores with cpu::parallel_for
// once there is enough of it (about half a million elements), and the answer
// never depends on the core count: a strided column is folded in row order
// whatever the tile, and a contiguous row longer than 2^18 elements is cut into
// fixed blocks whose results are joined in block order.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../api.h"

namespace lucid::backend::cpu {

// Reduces a single axis by summation into a packed ``(outer, inner)`` output.
//
// For each ``(o, i)`` pair the kernel walks the reduce dimension contiguously
// when ``inner == 1`` and dispatches to Accelerate's ``vDSP_sve`` for a
// vectorised compensated-sum implementation; in the strided case it falls
// back to the scalar ``axis_reduce`` template with identity ``0``.
//
// Parameters
// ----------
// in : const float*
//     Source buffer laid out as ``(outer, reduce_dim, inner)`` in row-major
//     order.
// out : float*
//     Destination buffer of shape ``(outer, inner)``; written densely.
// outer : std::size_t
//     Product of all dimensions strictly before the reduce axis.  May be ``0``.
// reduce_dim : std::size_t
//     Size of the axis being summed.  A value of ``0`` yields ``0`` per cell
//     (the additive identity).
// inner : std::size_t
//     Product of all dimensions strictly after the reduce axis.
//
// Math
// ----
// $$\text{out}[o, i] = \sum_{r=0}^{\text{reduce\_dim}-1} \text{in}[o, r, i].$$
//
// Notes
// -----
// The contiguous fast path uses ``vDSP_sve`` which performs a vectorised
// single-pass summation on Apple Silicon NEON.  Numerical results may differ
// from the scalar loop by a few ULP for very long reductions but are typically
// stabler.  A row longer than 2^18 elements is summed in blocks of that length
// and the block sums are added in a double, first block to last.
//
// See Also
// --------
// max_axis_f32, min_axis_f32, prod_axis_f32 : Companion reductions sharing the
//     same ``(outer, reduce_dim, inner)`` layout convention.
LUCID_INTERNAL void sum_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Double-precision counterpart to :cpp:func:`sum_axis_f32`.
//
// Uses ``vDSP_sveD`` on the contiguous (``inner == 1``) path and the generic
// ``axis_reduce`` template otherwise.
//
// Parameters
// ----------
// in : const double*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : double*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \sum_{r=0}^{\text{reduce\_dim}-1} \text{in}[o, r, i].$$
LUCID_INTERNAL void sum_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Reduces a single axis by elementwise maximum into a packed ``(outer, inner)``
// output.
//
// Accelerate does not expose a stride-aware vDSP equivalent for ``max``, so the
// kernel is NEON: FMAX across a contiguous row, and FMAX of whole rows of
// accumulators for a strided axis.  Initial accumulator is ``-inf`` which
// means an empty reduce dimension yields ``-inf`` per cell.
//
// Parameters
// ----------
// in : const float*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : float*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \max_{r} \text{in}[o, r, i].$$
//
// Notes
// -----
// NaN propagates: a slice holding one reduces to NaN, as the reference does.
// A signed-zero tie reduces to ``+0`` for ``max`` and ``-0`` for ``min``.
LUCID_INTERNAL void max_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Double-precision counterpart to :cpp:func:`max_axis_f32`.
//
// Parameters
// ----------
// in : const double*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : double*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \max_{r} \text{in}[o, r, i].$$
LUCID_INTERNAL void max_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Reduces a single axis by elementwise minimum into a packed ``(outer, inner)``
// output.
//
// Identity element is ``+inf``; an empty reduce dimension yields ``+inf`` per
// output cell.  NaN propagates, as for :cpp:func:`max_axis_f32`.
//
// Parameters
// ----------
// in : const float*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : float*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \min_{r} \text{in}[o, r, i].$$
LUCID_INTERNAL void min_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Double-precision counterpart to :cpp:func:`min_axis_f32`.
//
// Parameters
// ----------
// in : const double*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : double*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \min_{r} \text{in}[o, r, i].$$
LUCID_INTERNAL void min_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Reduces a single axis by multiplicative product into a packed
// ``(outer, inner)`` output.
//
// Identity element is ``1``; an empty reduce dimension yields ``1`` per cell.
// Uses the generic ``axis_reduce`` template — there is no vDSP equivalent.
// Note that floating-point products are not associative, so the result is
// deterministic only for a fixed loop order (the kernel iterates ``r`` from
// ``0`` to ``reduce_dim - 1``); the work is split across output cells only,
// never along ``reduce_dim``.
//
// Parameters
// ----------
// in : const float*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : float*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \prod_{r=0}^{\text{reduce\_dim}-1} \text{in}[o, r, i].$$
//
// Notes
// -----
// Overflow and underflow are unchecked.  Callers that require ``log-sum-exp``
// style stability must compute the product in log space themselves.
LUCID_INTERNAL void prod_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Double-precision counterpart to :cpp:func:`prod_axis_f32`.
//
// Parameters
// ----------
// in : const double*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : double*
//     Destination buffer of shape ``(outer, inner)``.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \prod_{r=0}^{\text{reduce\_dim}-1} \text{in}[o, r, i].$$
LUCID_INTERNAL void prod_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Int64 reductions over the same ``(outer, reduce_dim, inner)`` layout.
//
// ``sum_axis_i64`` wraps modulo 2^64 on overflow (the integer dtypes' rule; see
// ``core/WrappingArith.h``), so splitting a row into blocks joins exactly.
// ``max_axis_i64`` / ``min_axis_i64`` start from the dtype's lowest / highest
// value, which an empty reduce dimension therefore yields per cell.
LUCID_INTERNAL void sum_axis_i64(const std::int64_t* in,
                                 std::int64_t* out,
                                 std::size_t outer,
                                 std::size_t reduce_dim,
                                 std::size_t inner);
LUCID_INTERNAL void max_axis_i64(const std::int64_t* in,
                                 std::int64_t* out,
                                 std::size_t outer,
                                 std::size_t reduce_dim,
                                 std::size_t inner);
LUCID_INTERNAL void min_axis_i64(const std::int64_t* in,
                                 std::int64_t* out,
                                 std::size_t outer,
                                 std::size_t reduce_dim,
                                 std::size_t inner);

// The reduced ``axes`` of ``shape`` as one ``(outer, run, inner)`` triple: the
// number of elements in the dimensions before them, spanned by them, and after
// them.  Returns ``false`` — leaving the three untouched — when the axes are not
// all side by side, when there are none, or when one is out of range.
LUCID_INTERNAL bool reduced_run(const std::vector<std::int64_t>& shape,
                                const std::vector<int>& axes,
                                std::size_t& outer,
                                std::size_t& run,
                                std::size_t& inner);

// Population variance along one axis into a packed ``(outer, inner)`` output.
//
// Parameters
// ----------
// in : const float*
//     Source buffer of shape ``(outer, reduce_dim, inner)``.
// out : float*
//     Destination buffer of shape ``(outer, inner)``.  Written with 0 when
//     ``reduce_dim`` is 0.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
//
// Math
// ----
// $$\text{out}[o, i] = \frac{1}{R}\sum_{r}\bigl(x_{o,r,i} - \bar{x}_{o,i}\bigr)^2,
// \qquad R = \text{reduce\_dim}.$$
//
// Notes
// -----
// Two passes, every accumulator a double whatever the element type: the mean,
// then the squared deviations about it, so a float32 input loses nothing to a
// long sum.  The result is rounded to the element type once.
LUCID_INTERNAL void variance_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Double-precision counterpart to :cpp:func:`variance_axis_f32`.
LUCID_INTERNAL void variance_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner);

// Index of the extreme along one axis, into a packed ``(outer, inner)`` int64
// output.
//
// For each ``(o, i)`` the first index ``r`` of the maximum (``is_min == false``)
// or minimum of ``in[o, :, i]``, scanned in row order: of equal values the
// earliest wins.  For a floating dtype a NaN beats every number and the first
// NaN stays — ``max`` of that slice is NaN, and its index must name the NaN.
//
// Parameters
// ----------
// in : const T*
//     Source buffer of shape ``(outer, reduce_dim, inner)``; T is ``float``,
//     ``double`` or ``std::int64_t`` for the three entry points.
// out : std::int64_t*
//     Destination buffer of shape ``(outer, inner)``.  Written with 0 when
//     ``reduce_dim`` is 0.
// outer, reduce_dim, inner : std::size_t
//     Layout extents; see :cpp:func:`sum_axis_f32`.
// is_min : bool
//     ``true`` for argmin, ``false`` for argmax.
//
// Notes
// -----
// A contiguous axis (``inner == 1``) takes the vector extreme first and then
// the first index holding it.  A strided axis sweeps whole rows in order,
// holding each output column's running extreme and index in a tile, rather than
// walking one column at a time.  Signed zeros compare equal, so the earlier of
// ``-0`` and ``+0`` is the extreme.
LUCID_INTERNAL void arg_extreme_f32(const float* in,
                                    std::int64_t* out,
                                    std::size_t outer,
                                    std::size_t reduce_dim,
                                    std::size_t inner,
                                    bool is_min);

// Double-precision counterpart to :cpp:func:`arg_extreme_f32`.
LUCID_INTERNAL void arg_extreme_f64(const double* in,
                                    std::int64_t* out,
                                    std::size_t outer,
                                    std::size_t reduce_dim,
                                    std::size_t inner,
                                    bool is_min);

// Int64 counterpart to :cpp:func:`arg_extreme_f32` (no NaN rule applies).
LUCID_INTERNAL void arg_extreme_i64(const std::int64_t* in,
                                    std::int64_t* out,
                                    std::size_t outer,
                                    std::size_t reduce_dim,
                                    std::size_t inner,
                                    bool is_min);

}  // namespace lucid::backend::cpu
