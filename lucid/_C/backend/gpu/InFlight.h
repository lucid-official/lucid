// lucid/_C/backend/gpu/InFlight.h
//
// Scheduling without a wait, with a bound on what is in flight.
//
// ``async_eval`` returns at once, so a loop that reads nothing (batch-norm
// statistics recalibrated under ``no_grad``, backward passes that accumulate)
// queues work until MLX holds the caller back, which can be gigabytes later.
// Here a key may have ``kMaxInFlight`` submissions queued; the next one waits
// for the oldest.  A key per buffer bounds the forwards in flight whatever
// the number of layers.  The rest stay queued, so the GPU does not run dry,
// and a loop that reads each step never waits.
//
// Header-only: the inline functions' statics are one object across the program.

#pragma once

#include <algorithm>
#include <cstddef>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

namespace lucid::gpu {

inline constexpr std::size_t kMaxInFlight = 4;

// The key of backward passes: they are bounded together, whatever their leaves.
inline constexpr char kPassKey = 0;

// Keys held before the first search for finished ones.
inline constexpr std::size_t kFirstSweep = 64;

// ``async_eval`` of ``arrays``, a submission under ``key``, waiting if that key
// then has too many queued.  What is kept to wait on is a scalar of its own
// that depends on the arrays, so none of them is held.  The caller holds the
// GIL, which serialises the queues as it does the streams (SharedStreams.h).
inline void schedule_in_flight(const void* key, std::vector<::mlx::core::array> arrays) {
    if (arrays.empty())
        return;
    // Never destroyed: an array released at process exit can outlive Metal.
    static auto* const queues =
        new std::unordered_map<const void*, std::deque<::mlx::core::array>>();
    static std::size_t sweep_at = kFirstSweep;

    ::mlx::core::array token = ::mlx::core::depends({::mlx::core::array(0.0f)}, arrays).front();
    arrays.push_back(token);
    ::mlx::core::async_eval(arrays);

    auto& queue = (*queues)[key];
    while (!queue.empty() && queue.front().is_available())
        queue.pop_front();
    queue.push_back(std::move(token));
    if (queue.size() > kMaxInFlight) {
        queue.front().wait();
        queue.pop_front();
    }

    // A key never used again keeps its entries until the keys have doubled.
    if (queues->size() < sweep_at)
        return;
    std::erase_if(*queues, [](auto& entry) { return entry.second.back().is_available(); });
    sweep_at = std::max(kFirstSweep, 2 * queues->size());
}

}  // namespace lucid::gpu
