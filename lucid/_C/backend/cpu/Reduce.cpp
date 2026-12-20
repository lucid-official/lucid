// lucid/_C/backend/cpu/Reduce.cpp
//
// Implements the single-axis reduction primitives declared in Reduce.h.
//
// Every reduction is a ``(outer, reduce_dim, inner)`` problem, and all of them
// are split over the cores with cpu::parallel_for in one of two shapes:
//
//   * ``inner == 1`` — the reduced axis is contiguous.  A row is one call to a
//     vector kernel (vDSP_sve for a sum, NEON FMAX / FMIN for an extreme), and
//     the rows are spread over the cores.  A row longer than ``kRowBlock`` is
//     itself cut into blocks of that many elements and the block results are
//     joined in block order, so a row's value depends on its length and never
//     on how many cores ran it.
//   * ``inner > 1`` — the reduced axis is strided.  Each task owns a *tile* of
//     the ``inner`` output columns of one outer slab and sweeps ``reduce_dim``
//     rows over it, so every load is contiguous.  A column is still folded in
//     row order, one value whatever the tile, so these are bit-for-bit the same
//     as the serial loop at any core count.
//
// A sum over a row longer than ``kRowBlock`` adds the block sums in a double,
// which is no less accurate than the single vDSP_sve pass it replaces.  The
// int64 sums and the variance take the same two shapes; an integer sum wraps, so
// its blocks join exactly, and the variance is two parallel passes (the mean,
// then the squared deviations about it) accumulated in a double.

#include "Reduce.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include "../../core/WrappingArith.h"
#include "Parallel.h"

namespace lucid::backend::cpu {

namespace {

// Elements of a reduction worth a core of its own.  A reduction is memory-bound
// — one core streams ~100 GB/s — so 2^18 floats (1 MiB) are ~10 us of work,
// past the few microseconds a dispatch costs.  parallel_for runs a loop of fewer
// than two of these on the caller.
constexpr std::size_t kReduceGrain = std::size_t{1} << 18;

// A contiguous row longer than this is reduced in blocks of this many elements.
// The block is a function of the row length alone, so the partition and the
// order the blocks are joined in never depend on the core count.
constexpr std::size_t kRowBlock = std::size_t{1} << 18;

// Output columns of a strided reduction's tile: a multiple of ``kTileAlign``
// (so a tile starts on a whole vector block), wide enough to stream
// (``kMinTile``) and narrow enough that its accumulators stay in L1
// (``kMaxTile``).
constexpr std::size_t kTileAlign = 16;
constexpr std::size_t kMinTile = 64;
constexpr std::size_t kMaxTile = 512;

constexpr std::size_t kNoIndex = ~std::size_t{0};

// The NEON register a lane type reduces in.  The primary template is the lane
// types with no register (the integers), which take the scalar paths.
template <typename T>
struct Simd {
    static constexpr bool kVector = false;
    using Index = void;
};

template <>
struct Simd<float> {
    static constexpr bool kVector = true;
    static constexpr std::size_t kLanes = 4;
    using V = float32x4_t;
    using M = uint32x4_t;
    using Index = std::uint32_t;
    using IndexV = uint32x4_t;

    static V load(const float* p) noexcept { return vld1q_f32(p); }
    static void store(float* p, V v) noexcept { vst1q_f32(p, v); }
    static V splat(float x) noexcept { return vdupq_n_f32(x); }
    // NEON's FMAX / FMIN propagate NaN and rank -0 below +0.
    template <bool kMax>
    static V pick(V a, V b) noexcept {
        if constexpr (kMax)
            return vmaxq_f32(a, b);
        else
            return vminq_f32(a, b);
    }
    template <bool kMax>
    static float across(V v) noexcept {
        if constexpr (kMax)
            return vmaxvq_f32(v);
        else
            return vminvq_f32(v);
    }
    static M eq(V a, V b) noexcept { return vceqq_f32(a, b); }
    static M both(M a, M b) noexcept { return vandq_u32(a, b); }
    static M either(M a, M b) noexcept { return vorrq_u32(a, b); }
    static bool any(M m) noexcept { return vmaxvq_u32(m) != 0; }
    static bool all(M m) noexcept { return vminvq_u32(m) != 0; }
    // The lanes where ``v`` takes over from ``best`` in an arg-extreme: not
    // while ``best`` is a NaN, always for a NaN ``v``, else when strictly better.
    template <bool kMin>
    static M displaces(V v, V best) noexcept {
        const M best_ok = vceqq_f32(best, best);
        const M v_nan = vmvnq_u32(vceqq_f32(v, v));
        const M better = kMin ? vcltq_f32(v, best) : vcgtq_f32(v, best);
        return vandq_u32(best_ok, vorrq_u32(v_nan, better));
    }
    static V select(M m, V a, V b) noexcept { return vbslq_f32(m, a, b); }
    static IndexV load_index(const Index* p) noexcept { return vld1q_u32(p); }
    static void store_index(Index* p, IndexV v) noexcept { vst1q_u32(p, v); }
    static IndexV splat_index(Index k) noexcept { return vdupq_n_u32(k); }
    static IndexV select_index(M m, IndexV a, IndexV b) noexcept { return vbslq_u32(m, a, b); }
};

template <>
struct Simd<double> {
    static constexpr bool kVector = true;
    static constexpr std::size_t kLanes = 2;
    using V = float64x2_t;
    using M = uint64x2_t;
    using Index = std::uint64_t;
    using IndexV = uint64x2_t;

    static V load(const double* p) noexcept { return vld1q_f64(p); }
    static void store(double* p, V v) noexcept { vst1q_f64(p, v); }
    static V splat(double x) noexcept { return vdupq_n_f64(x); }
    template <bool kMax>
    static V pick(V a, V b) noexcept {
        if constexpr (kMax)
            return vmaxq_f64(a, b);
        else
            return vminq_f64(a, b);
    }
    template <bool kMax>
    static double across(V v) noexcept {
        if constexpr (kMax)
            return vmaxvq_f64(v);
        else
            return vminvq_f64(v);
    }
    static M eq(V a, V b) noexcept { return vceqq_f64(a, b); }
    static M both(M a, M b) noexcept { return vandq_u64(a, b); }
    static M either(M a, M b) noexcept { return vorrq_u64(a, b); }
    static bool any(M m) noexcept { return (vgetq_lane_u64(m, 0) | vgetq_lane_u64(m, 1)) != 0; }
    static bool all(M m) noexcept { return (vgetq_lane_u64(m, 0) & vgetq_lane_u64(m, 1)) != 0; }
    template <bool kMin>
    static M displaces(V v, V best) noexcept {
        const M best_ok = vceqq_f64(best, best);
        const M v_nan = veorq_u64(vceqq_f64(v, v), vdupq_n_u64(~std::uint64_t{0}));
        const M better = kMin ? vcltq_f64(v, best) : vcgtq_f64(v, best);
        return vandq_u64(best_ok, vorrq_u64(v_nan, better));
    }
    static V select(M m, V a, V b) noexcept { return vbslq_f64(m, a, b); }
    static IndexV load_index(const Index* p) noexcept { return vld1q_u64(p); }
    static void store_index(Index* p, IndexV v) noexcept { vst1q_u64(p, v); }
    static IndexV splat_index(Index k) noexcept { return vdupq_n_u64(k); }
    static IndexV select_index(M m, IndexV a, IndexV b) noexcept { return vbslq_u64(m, a, b); }
};

// Rows of ``rd`` elements that make one parallel task.
inline std::size_t row_grain(std::size_t rd) noexcept {
    return std::max<std::size_t>(1, kReduceGrain / std::max<std::size_t>(rd, 1));
}

// Reduces each of ``outer`` contiguous rows of ``rd`` elements into ``out``.
//
// ``row(p, n)`` folds ``n`` elements at ``p`` to one value and ``join(a, b)``
// combines the folds of two consecutive stretches of a row (``P`` is the type
// the folds are held and joined in).  A row of at most ``kRowBlock`` elements is
// one ``row`` call; a longer one is cut into blocks of ``kRowBlock``, folded in
// parallel, and joined first block to last.
template <typename T, typename P, typename Row, typename Join>
void reduce_rows(const T* in, T* out, std::size_t outer, std::size_t rd, Row row, Join join) {
    if (outer == 0)
        return;
    if (rd <= kRowBlock) {
        parallel_for(outer, row_grain(rd), [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o)
                out[o] = row(in + o * rd, rd);
        });
        return;
    }
    const std::size_t blocks = (rd + kRowBlock - 1) / kRowBlock;
    std::vector<P> part(outer * blocks);
    parallel_for(outer * blocks, 1, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t t = lo; t < hi; ++t) {
            const std::size_t o = t / blocks;
            const std::size_t at = (t - o * blocks) * kRowBlock;
            part[t] = static_cast<P>(row(in + o * rd + at, std::min(kRowBlock, rd - at)));
        }
    });
    for (std::size_t o = 0; o < outer; ++o) {
        P total = part[o * blocks];
        for (std::size_t b = 1; b < blocks; ++b)
            total = join(total, part[o * blocks + b]);
        out[o] = static_cast<T>(total);
    }
}

// Output columns one task of a strided reduction owns.
//
// A reduction too small to split gets every column in one tile.  Otherwise the
// tile is as narrow as it takes to give each core a few tasks (at least
// ``kMinTile`` columns, so each row's segment still streams), and never wider
// than ``kMaxTile``.  The tile changes which core computes a column, not the
// column's value.
inline std::size_t column_tile(std::size_t outer, std::size_t rd, std::size_t inner) noexcept {
    std::size_t tile = inner;
    if (outer * rd * inner >= 2 * kReduceGrain) {
        const std::size_t want = 4 * parallel_workers();
        const std::size_t per_outer = std::max<std::size_t>(1, (want + outer - 1) / outer);
        tile = (inner + per_outer - 1) / per_outer;
        tile = (tile + kTileAlign - 1) / kTileAlign * kTileAlign;
        tile = std::max(tile, kMinTile);
    }
    return std::min({tile, inner, kMaxTile});
}

// Calls ``body(o, c0, c1)`` for every tile of columns ``[c0, c1)`` of every
// outer slab ``o``, in parallel.  ``body`` writes only that tile's outputs.
template <typename Body>
void for_column_tiles(std::size_t outer, std::size_t rd, std::size_t inner, Body&& body) {
    if (outer == 0 || inner == 0)
        return;
    const std::size_t tile = column_tile(outer, rd, inner);
    const std::size_t tiles = (inner + tile - 1) / tile;
    const std::size_t grain =
        std::max<std::size_t>(1, kReduceGrain / (std::max<std::size_t>(rd, 1) * tile));
    parallel_for(outer * tiles, grain, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t t = lo; t < hi; ++t) {
            const std::size_t o = t / tiles;
            const std::size_t c0 = (t - o * tiles) * tile;
            body(o, c0, std::min(inner, c0 + tile));
        }
    });
}

// Generic single-axis reduction over the [outer, reduce_dim, inner] layout.
// identity is the neutral element of op (0 for sum, 1 for prod).
//
// The reduced axis is walked outermost and the tile's columns innermost, so each
// step folds one contiguous run of a row into a run of accumulators — a vector
// loop — rather than chasing one strided element at a time.  Every output folds
// its inputs in the same order (r = 0, 1, ...), so the result is the same bits.
template <typename T, typename Op>
void axis_reduce(const T* in,
                 T* out,
                 std::size_t outer,
                 std::size_t reduce_dim,
                 std::size_t inner,
                 T identity,
                 Op op) {
    for_column_tiles(outer, reduce_dim, inner, [&](std::size_t o, std::size_t c0, std::size_t c1) {
        const std::size_t width = c1 - c0;
        T* __restrict acc = out + o * inner + c0;
        std::fill_n(acc, width, identity);
        for (std::size_t r = 0; r < reduce_dim; ++r) {
            const T* __restrict row = in + (o * reduce_dim + r) * inner + c0;
            for (std::size_t i = 0; i < width; ++i)
                acc[i] = op(acc[i], row[i]);
        }
    });
}

// The extreme of two non-NaN values, with -0 below +0: ``max`` of a signed-zero
// tie is +0 and ``min`` is -0, whichever came first.  ``a > b ? a : b`` keeps
// the first of a tie, so the sign of a zero result followed the element order;
// NEON's FMAX / FMIN (the vector body of ``extreme_row`` below) already rank the
// zeros, and this is the scalar form of the same rule.
template <bool kMax, typename T>
inline T extreme_of(T a, T b) {
    if constexpr (kMax)
        return a > b ? a : (b > a ? b : (std::signbit(a) ? b : a));
    else
        return a < b ? a : (b < a ? b : (std::signbit(a) ? a : b));
}

// ``extreme_of`` that propagates NaN: the combine step of the strided reductions.
template <bool kMax, typename T>
inline T extreme_nan(T a, T b) {
    if (std::isnan(a) || std::isnan(b))
        return std::numeric_limits<T>::quiet_NaN();
    return extreme_of<kMax>(a, b);
}

template <bool kMax, typename T>
constexpr T extreme_start() {
    return kMax ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity();
}

template <bool kMax>
constexpr std::int64_t extreme_start_i64() {
    return kMax ? std::numeric_limits<std::int64_t>::min()
                : std::numeric_limits<std::int64_t>::max();
}

// The max or min of ``n`` contiguous values, NaN if any is NaN.
//
// NEON's FMAX / FMIN (and the across-lane FMAXV / FMINV) propagate NaN —
// the contract below — so four independent accumulators run the row at full
// width.  The scalar ``a > b ? a : b`` chain, with its NaN tests, was one
// serial dependency: ``x.max()`` took 25 times ``x.sum()``.
template <bool kMax, typename T>
T extreme_row(const T* p, std::size_t n) {
    using S = Simd<T>;
    constexpr std::size_t kStep = 4 * S::kLanes;
    typename S::V a0 = S::splat(extreme_start<kMax, T>()), a1 = a0, a2 = a0, a3 = a0;
    std::size_t i = 0;
    for (; i + kStep <= n; i += kStep) {
        a0 = S::template pick<kMax>(a0, S::load(p + i));
        a1 = S::template pick<kMax>(a1, S::load(p + i + S::kLanes));
        a2 = S::template pick<kMax>(a2, S::load(p + i + 2 * S::kLanes));
        a3 = S::template pick<kMax>(a3, S::load(p + i + 3 * S::kLanes));
    }
    for (; i + S::kLanes <= n; i += S::kLanes)
        a0 = S::template pick<kMax>(a0, S::load(p + i));
    const typename S::V all =
        S::template pick<kMax>(S::template pick<kMax>(a0, a1), S::template pick<kMax>(a2, a3));
    T acc = S::template across<kMax>(all);
    for (; i < n; ++i) {
        if (std::isnan(p[i]) || std::isnan(acc))
            return std::numeric_limits<T>::quiet_NaN();
        acc = extreme_of<kMax>(acc, p[i]);
    }
    return acc;
}

// The max or min of each of ``outer`` contiguous rows.  The block results of a
// long row join exactly: an extreme does not depend on the order it is found in.
template <bool kMax, typename T>
void extreme_rows(const T* in, T* out, std::size_t outer, std::size_t rd) {
    reduce_rows<T, T>(
        in, out, outer, rd, [](const T* p, std::size_t n) { return extreme_row<kMax>(p, n); },
        [](T a, T b) { return extreme_nan<kMax>(a, b); });
}

// The strided reductions, a tile of ``inner`` contiguous lanes folded one row at
// a time.  NEON's FMAX / FMIN are NaN-propagating and rank the zeros, so a full
// register of lanes is one instruction; the scalar ``extreme_nan`` only
// finishes the lanes that do not fill one.
template <bool kMax, typename T>
void extreme_axis(
    const T* in, T* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    using S = Simd<T>;
    constexpr std::size_t kStep = 4 * S::kLanes;
    for_column_tiles(outer, reduce_dim, inner, [&](std::size_t o, std::size_t c0, std::size_t c1) {
        const std::size_t width = c1 - c0;
        T* __restrict acc = out + o * inner + c0;
        std::fill_n(acc, width, extreme_start<kMax, T>());
        for (std::size_t r = 0; r < reduce_dim; ++r) {
            const T* __restrict row = in + (o * reduce_dim + r) * inner + c0;
            std::size_t i = 0;
            for (; i + kStep <= width; i += kStep) {
                for (std::size_t k = 0; k < kStep; k += S::kLanes)
                    S::store(acc + i + k,
                             S::template pick<kMax>(S::load(acc + i + k), S::load(row + i + k)));
            }
            for (; i + S::kLanes <= width; i += S::kLanes)
                S::store(acc + i, S::template pick<kMax>(S::load(acc + i), S::load(row + i)));
            for (; i < width; ++i)
                acc[i] = extreme_nan<kMax>(acc[i], row[i]);
        }
    });
}

// The first index of ``target`` in ``p[0, n)`` — of the first NaN when
// ``target`` is one — or ``n`` if there is none.  Four registers are compared
// per step: the scan was a one-element-a-cycle ``while``, which cost more than
// the reduction that found the extreme.
template <typename T>
std::size_t first_index_of(const T* p, std::size_t n, T target) noexcept {
    using S = Simd<T>;
    constexpr std::size_t kStep = 4 * S::kLanes;
    std::size_t i = 0;
    if (std::isnan(target)) {
        for (; i + kStep <= n; i += kStep) {
            const auto ok = [&](std::size_t k) {
                const typename S::V v = S::load(p + i + k * S::kLanes);
                return S::eq(v, v);
            };
            if (!S::all(S::both(S::both(ok(0), ok(1)), S::both(ok(2), ok(3)))))
                break;
        }
        while (i < n && !std::isnan(p[i]))
            ++i;
        return i;
    }
    const typename S::V t = S::splat(target);
    for (; i + kStep <= n; i += kStep) {
        const auto is = [&](std::size_t k) { return S::eq(S::load(p + i + k * S::kLanes), t); };
        if (S::any(S::either(S::either(is(0), is(1)), S::either(is(2), is(3)))))
            break;
    }
    while (i < n && p[i] != target)
        ++i;
    return i;
}

// argmax / argmin over contiguous rows: the extreme first, by the vector
// reduction (NaN if any), then the first index holding it.  The same answer as
// a compare-and-branch scan — the first of equal values, the first NaN — without
// a dependency chained through every element.
template <bool kMin, typename T>
void arg_rows(const T* in, std::int64_t* out, std::size_t outer, std::size_t len) {
    std::vector<T> top(outer);
    extreme_rows<!kMin>(in, top.data(), outer, len);
    if (len <= kRowBlock) {
        parallel_for(outer, row_grain(len), [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o) {
                const std::size_t at = first_index_of(in + o * len, len, top[o]);
                out[o] = at < len ? static_cast<std::int64_t>(at) : 0;
            }
        });
        return;
    }
    const std::size_t blocks = (len + kRowBlock - 1) / kRowBlock;
    std::vector<std::size_t> hit(outer * blocks, kNoIndex);
    parallel_for(outer * blocks, 1, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t t = lo; t < hi; ++t) {
            const std::size_t o = t / blocks;
            const std::size_t at = (t - o * blocks) * kRowBlock;
            const std::size_t n = std::min(kRowBlock, len - at);
            const std::size_t j = first_index_of(in + o * len + at, n, top[o]);
            if (j < n)
                hit[t] = at + j;
        }
    });
    for (std::size_t o = 0; o < outer; ++o) {
        std::size_t found = 0;
        for (std::size_t b = 0; b < blocks; ++b) {
            if (hit[o * blocks + b] != kNoIndex) {
                found = hit[o * blocks + b];
                break;
            }
        }
        out[o] = static_cast<std::int64_t>(found);
    }
}

// One lane of an arg-extreme: ``v`` is row ``k``.  A NaN, once seen, cannot be
// displaced — ``max`` reports NaN, so ``argmax`` must name where it is, not an
// ordinary element — and an equal value keeps the earlier index.
template <bool kMin, typename T, typename I>
inline void arg_lane(T v, T& best, I& at, I k) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(best))
            return;
        if (std::isnan(v)) {
            best = v;
            at = k;
            return;
        }
    }
    if (kMin ? (v < best) : (v > best)) {
        best = v;
        at = k;
    }
}

// ``arg_lane`` over as many leading lanes of a row as fill a register; returns
// how many it did (0 for a lane type with no register).  Compare and select, no
// branch, so the strided sweep below is a vector loop.
template <bool kMin, typename T, typename I>
inline std::size_t arg_sweep(const T* row, T* best, I* at, std::size_t width, I k) noexcept {
    if constexpr (Simd<T>::kVector && std::is_same_v<I, typename Simd<T>::Index>) {
        using S = Simd<T>;
        const typename S::IndexV kv = S::splat_index(k);
        std::size_t i = 0;
        for (; i + S::kLanes <= width; i += S::kLanes) {
            const typename S::V v = S::load(row + i);
            const typename S::V b = S::load(best + i);
            const typename S::M take = S::template displaces<kMin>(v, b);
            S::store(best + i, S::select(take, v, b));
            S::store_index(at + i, S::select_index(take, kv, S::load_index(at + i)));
        }
        return i;
    } else {
        return 0;
    }
}

// argmax / argmin of columns ``[c0, c1)`` of one slab (``len`` rows of ``inner``
// lanes) into ``out``.  The rows are swept in order with the running extreme and
// its row index held for the whole tile — the walk down one column at a time it
// replaces read a cache line per element.
template <bool kMin, typename T, typename I>
void arg_tile(const T* slab,
              std::int64_t* out,
              std::size_t len,
              std::size_t inner,
              std::size_t c0,
              std::size_t c1) {
    const std::size_t width = c1 - c0;
    alignas(16) T best[kMaxTile];
    alignas(16) I at[kMaxTile];
    std::copy_n(slab + c0, width, best);
    std::fill_n(at, width, I{0});
    for (std::size_t k = 1; k < len; ++k) {
        const T* row = slab + k * inner + c0;
        const I row_index = static_cast<I>(k);
        std::size_t i = arg_sweep<kMin>(row, best, at, width, row_index);
        for (; i < width; ++i)
            arg_lane<kMin>(row[i], best[i], at[i], row_index);
    }
    for (std::size_t i = 0; i < width; ++i)
        out[c0 + i] = static_cast<std::int64_t>(at[i]);
}

template <bool kMin, typename T>
void arg_extreme(
    const T* in, std::int64_t* out, std::size_t outer, std::size_t len, std::size_t inner) {
    if (outer == 0 || inner == 0)
        return;
    if (len == 0) {
        std::fill_n(out, outer * inner, std::int64_t{0});
        return;
    }
    if constexpr (std::is_floating_point_v<T>) {
        if (inner == 1) {
            arg_rows<kMin>(in, out, outer, len);
            return;
        }
    }
    for_column_tiles(outer, len, inner, [&](std::size_t o, std::size_t c0, std::size_t c1) {
        const T* slab = in + o * len * inner;
        std::int64_t* dst = out + o * inner;
        // A row index of a float32 tensor fits 32 bits in every practical case,
        // which halves the index traffic and lets one register hold four.
        if constexpr (std::is_same_v<T, float>) {
            if (len <= std::numeric_limits<std::uint32_t>::max()) {
                arg_tile<kMin, T, std::uint32_t>(slab, dst, len, inner, c0, c1);
                return;
            }
        }
        arg_tile<kMin, T, std::uint64_t>(slab, dst, len, inner, c0, c1);
    });
}

template <typename T>
void arg_extreme_dispatch(const T* in,
                          std::int64_t* out,
                          std::size_t outer,
                          std::size_t len,
                          std::size_t inner,
                          bool is_min) {
    if (is_min)
        arg_extreme<true>(in, out, outer, len, inner);
    else
        arg_extreme<false>(in, out, outer, len, inner);
}

// Sum of ``n`` contiguous values by vDSP, and the double the block sums of a
// long row are joined in.
float sve_f32(const float* p, std::size_t n) {
    float acc = 0.f;
    vDSP_sve(p, 1, &acc, static_cast<vDSP_Length>(n));
    return acc;
}

double sve_f64(const double* p, std::size_t n) {
    double acc = 0.0;
    vDSP_sveD(p, 1, &acc, static_cast<vDSP_Length>(n));
    return acc;
}

double add_f64(double a, double b) {
    return a + b;
}

// ---- int64 ----

std::int64_t sum_i64(const std::int64_t* p, std::size_t n) {
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i)
        acc = wrapping_add(acc, p[i]);
    return acc;
}

template <bool kMax>
std::int64_t extreme_i64(const std::int64_t* p, std::size_t n) {
    std::int64_t acc = extreme_start_i64<kMax>();
    for (std::size_t i = 0; i < n; ++i)
        acc = kMax ? (p[i] > acc ? p[i] : acc) : (p[i] < acc ? p[i] : acc);
    return acc;
}

template <bool kMax>
void extreme_axis_i64(const std::int64_t* in,
                      std::int64_t* out,
                      std::size_t outer,
                      std::size_t reduce_dim,
                      std::size_t inner) {
    if (inner == 1) {
        reduce_rows<std::int64_t, std::int64_t>(
            in, out, outer, reduce_dim, extreme_i64<kMax>,
            [](std::int64_t a, std::int64_t b) { return kMax ? std::max(a, b) : std::min(a, b); });
        return;
    }
    axis_reduce<std::int64_t>(
        in, out, outer, reduce_dim, inner, extreme_start_i64<kMax>(),
        [](std::int64_t a, std::int64_t b) { return kMax ? std::max(a, b) : std::min(a, b); });
}

// ---- variance ----
//
// Population variance with every accumulator a double — the mean first, then the
// squared deviations about it — whatever the element type, so a float32 input
// loses nothing to a long sum.  The caller divides by nothing further.

// Four consecutive elements widened to double and added to two accumulators.
inline void widen_add(float64x2_t& a, float64x2_t& b, const float* p) noexcept {
    const float32x4_t v = vld1q_f32(p);
    a = vaddq_f64(a, vcvt_f64_f32(vget_low_f32(v)));
    b = vaddq_f64(b, vcvt_high_f64_f32(v));
}

inline void widen_add(float64x2_t& a, float64x2_t& b, const double* p) noexcept {
    a = vaddq_f64(a, vld1q_f64(p));
    b = vaddq_f64(b, vld1q_f64(p + 2));
}

// The same four elements' squared deviation from ``mean``.
inline void
widen_add_sq(float64x2_t& a, float64x2_t& b, const float* p, float64x2_t mean) noexcept {
    const float32x4_t v = vld1q_f32(p);
    const float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), mean);
    const float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(v), mean);
    a = vfmaq_f64(a, d0, d0);
    b = vfmaq_f64(b, d1, d1);
}

inline void
widen_add_sq(float64x2_t& a, float64x2_t& b, const double* p, float64x2_t mean) noexcept {
    const float64x2_t d0 = vsubq_f64(vld1q_f64(p), mean);
    const float64x2_t d1 = vsubq_f64(vld1q_f64(p + 2), mean);
    a = vfmaq_f64(a, d0, d0);
    b = vfmaq_f64(b, d1, d1);
}

template <typename T>
double sum_wide(const T* p, std::size_t n) noexcept {
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        widen_add(a0, a1, p + i);
        widen_add(a2, a3, p + i + 4);
    }
    for (; i + 4 <= n; i += 4)
        widen_add(a0, a1, p + i);
    double total = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; i < n; ++i)
        total += static_cast<double>(p[i]);
    return total;
}

template <typename T>
double sq_dev_wide(const T* p, std::size_t n, double mean) noexcept {
    const float64x2_t m = vdupq_n_f64(mean);
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        widen_add_sq(a0, a1, p + i, m);
        widen_add_sq(a2, a3, p + i + 4, m);
    }
    for (; i + 4 <= n; i += 4)
        widen_add_sq(a0, a1, p + i, m);
    double total = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; i < n; ++i) {
        const double d = static_cast<double>(p[i]) - mean;
        total += d * d;
    }
    return total;
}

// ``fold(p, n)`` over the blocks of the ``rd`` values at ``p``, in parallel,
// added first block to last — the blocks of a long row, as in ``reduce_rows``.
template <typename T, typename Fold>
double blocked_total(const T* p, std::size_t rd, Fold fold) {
    const std::size_t blocks = (rd + kRowBlock - 1) / kRowBlock;
    std::vector<double> part(blocks);
    parallel_for(blocks, 1, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t b = lo; b < hi; ++b)
            part[b] = fold(p + b * kRowBlock, std::min(kRowBlock, rd - b * kRowBlock));
    });
    double total = 0.0;
    for (const double v : part)
        total += v;
    return total;
}

template <typename T>
void variance_rows(const T* in, T* out, std::size_t outer, std::size_t rd) {
    const double count = static_cast<double>(rd);
    if (rd <= kRowBlock) {
        parallel_for(outer, row_grain(rd), [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o) {
                const T* p = in + o * rd;
                const double mean = sum_wide(p, rd) / count;
                out[o] = static_cast<T>(sq_dev_wide(p, rd, mean) / count);
            }
        });
        return;
    }
    for (std::size_t o = 0; o < outer; ++o) {
        const T* p = in + o * rd;
        const double mean =
            blocked_total(p, rd, [](const T* q, std::size_t n) { return sum_wide(q, n); }) / count;
        const double m2 = blocked_total(
            p, rd, [mean](const T* q, std::size_t n) { return sq_dev_wide(q, n, mean); });
        out[o] = static_cast<T>(m2 / count);
    }
}

template <typename T>
void variance_axis(
    const T* in, T* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (outer == 0 || inner == 0)
        return;
    if (reduce_dim == 0) {
        std::fill_n(out, outer * inner, T{0});
        return;
    }
    if (inner == 1) {
        variance_rows(in, out, outer, reduce_dim);
        return;
    }
    const double count = static_cast<double>(reduce_dim);
    for_column_tiles(outer, reduce_dim, inner, [&](std::size_t o, std::size_t c0, std::size_t c1) {
        const std::size_t width = c1 - c0;
        double mean[kMaxTile], m2[kMaxTile];
        std::fill_n(mean, width, 0.0);
        std::fill_n(m2, width, 0.0);
        const T* base = in + o * reduce_dim * inner + c0;
        for (std::size_t r = 0; r < reduce_dim; ++r)
            for (std::size_t i = 0; i < width; ++i)
                mean[i] += static_cast<double>(base[r * inner + i]);
        for (std::size_t i = 0; i < width; ++i)
            mean[i] /= count;
        for (std::size_t r = 0; r < reduce_dim; ++r) {
            for (std::size_t i = 0; i < width; ++i) {
                const double d = static_cast<double>(base[r * inner + i]) - mean[i];
                m2[i] += d * d;
            }
        }
        for (std::size_t i = 0; i < width; ++i)
            out[o * inner + c0 + i] = static_cast<T>(m2[i] / count);
    });
}

}  // namespace

void sum_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (inner == 1) {
        reduce_rows<float, double>(in, out, outer, reduce_dim, sve_f32, add_f64);
        return;
    }
    axis_reduce<float>(in, out, outer, reduce_dim, inner, 0.f,
                       [](float a, float b) { return a + b; });
}

void sum_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (inner == 1) {
        reduce_rows<double, double>(in, out, outer, reduce_dim, sve_f64, add_f64);
        return;
    }
    axis_reduce<double>(in, out, outer, reduce_dim, inner, 0.0,
                        [](double a, double b) { return a + b; });
}

// NaN propagates through max and min, as IEEE-754's maximum/minimum
// operations and the reference framework both do.
//
// ``a > b ? a : b`` does not: every comparison against a NaN is false, so
// the NaN loses and vanishes.  ``lucid.max`` on a tensor containing one
// answered 3.0 while Metal — and everyone else — answered nan, which is
// the worst kind of disagreement: a plausible number in place of the
// signal that the data was bad.  A poisoned batch reduced to a healthy
// looking maximum and training carried on.
void max_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (inner == 1)
        extreme_rows<true>(in, out, outer, reduce_dim);
    else
        extreme_axis<true>(in, out, outer, reduce_dim, inner);
}

void max_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (inner == 1)
        extreme_rows<true>(in, out, outer, reduce_dim);
    else
        extreme_axis<true>(in, out, outer, reduce_dim, inner);
}

void min_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (inner == 1)
        extreme_rows<false>(in, out, outer, reduce_dim);
    else
        extreme_axis<false>(in, out, outer, reduce_dim, inner);
}

void min_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    if (inner == 1)
        extreme_rows<false>(in, out, outer, reduce_dim);
    else
        extreme_axis<false>(in, out, outer, reduce_dim, inner);
}

void prod_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    axis_reduce<float>(in, out, outer, reduce_dim, inner, 1.f,
                       [](float a, float b) { return a * b; });
}

void prod_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    axis_reduce<double>(in, out, outer, reduce_dim, inner, 1.0,
                        [](double a, double b) { return a * b; });
}

void sum_axis_i64(const std::int64_t* in,
                  std::int64_t* out,
                  std::size_t outer,
                  std::size_t reduce_dim,
                  std::size_t inner) {
    if (inner == 1) {
        reduce_rows<std::int64_t, std::int64_t>(
            in, out, outer, reduce_dim, sum_i64,
            [](std::int64_t a, std::int64_t b) { return wrapping_add(a, b); });
        return;
    }
    axis_reduce<std::int64_t>(in, out, outer, reduce_dim, inner, std::int64_t{0}, WrappingPlus{});
}

void max_axis_i64(const std::int64_t* in,
                  std::int64_t* out,
                  std::size_t outer,
                  std::size_t reduce_dim,
                  std::size_t inner) {
    extreme_axis_i64<true>(in, out, outer, reduce_dim, inner);
}

void min_axis_i64(const std::int64_t* in,
                  std::int64_t* out,
                  std::size_t outer,
                  std::size_t reduce_dim,
                  std::size_t inner) {
    extreme_axis_i64<false>(in, out, outer, reduce_dim, inner);
}

void variance_axis_f32(
    const float* in, float* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    variance_axis(in, out, outer, reduce_dim, inner);
}

void variance_axis_f64(
    const double* in, double* out, std::size_t outer, std::size_t reduce_dim, std::size_t inner) {
    variance_axis(in, out, outer, reduce_dim, inner);
}

bool reduced_run(const std::vector<std::int64_t>& shape,
                 const std::vector<int>& axes,
                 std::size_t& outer,
                 std::size_t& run,
                 std::size_t& inner) {
    const std::size_t ndim = shape.size();
    std::vector<bool> reduced(ndim, false);
    for (const int ax : axes) {
        if (ax < 0 || static_cast<std::size_t>(ax) >= ndim)
            return false;
        reduced[static_cast<std::size_t>(ax)] = true;
    }
    std::size_t first = ndim, last = 0, count = 0;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (!reduced[d])
            continue;
        first = std::min(first, d);
        last = d;
        ++count;
    }
    if (count == 0 || last - first + 1 != count)
        return false;
    const auto span = [&](std::size_t lo, std::size_t hi) {
        std::size_t n = 1;
        for (std::size_t d = lo; d < hi; ++d)
            n *= static_cast<std::size_t>(shape[d]);
        return n;
    };
    outer = span(0, first);
    run = span(first, last + 1);
    inner = span(last + 1, ndim);
    return true;
}

void arg_extreme_f32(const float* in,
                     std::int64_t* out,
                     std::size_t outer,
                     std::size_t reduce_dim,
                     std::size_t inner,
                     bool is_min) {
    arg_extreme_dispatch(in, out, outer, reduce_dim, inner, is_min);
}

void arg_extreme_f64(const double* in,
                     std::int64_t* out,
                     std::size_t outer,
                     std::size_t reduce_dim,
                     std::size_t inner,
                     bool is_min) {
    arg_extreme_dispatch(in, out, outer, reduce_dim, inner, is_min);
}

void arg_extreme_i64(const std::int64_t* in,
                     std::int64_t* out,
                     std::size_t outer,
                     std::size_t reduce_dim,
                     std::size_t inner,
                     bool is_min) {
    arg_extreme_dispatch(in, out, outer, reduce_dim, inner, is_min);
}

}  // namespace lucid::backend::cpu
