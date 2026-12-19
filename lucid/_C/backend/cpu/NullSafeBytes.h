// lucid/_C/backend/cpu/NullSafeBytes.h
//
// ``memset`` / ``memcpy`` that a CPU buffer may hand a null pointer to.
//
// ``allocate_aligned_bytes(0)`` answers a null pointer, so every CPU tensor with no
// elements has a null buffer (see ``core/PointerOffset.h``).  The C library declares both
// ``std::memset`` and ``std::memcpy`` arguments non-null whatever the count, so a call on
// such a buffer is undefined behaviour even with ``nb == 0`` — a zero-extent ``eye``, a
// ``clone`` of an empty tensor, a zero-row embedding gradient.
//
// These are the only place in ``backend/cpu`` and ``kernel`` that touches the raw
// byte routines; ``unit/test_engine_pointer_offsets.py`` fails on any other call.  A copy
// into a stack scalar goes through :func:`copy_bytes_if_nonempty` as well: its count is a
// constant, so the guard folds away and the call stays a single load and store.

#pragma once

#include <cstddef>
#include <cstring>

#include "../../core/PointerOffset.h"

namespace lucid {
namespace backend {
namespace detail {

// Zero ``nb`` bytes at ``dst``; a no-op when ``nb == 0`` (``dst`` may then be null).
inline void zero_bytes(void* dst, std::size_t nb) noexcept {
    if (nb > 0)
        std::memset(dst, 0, nb);
}

// Copy ``nb`` bytes from ``src`` to ``dst``; a no-op when ``nb == 0`` (either may then be
// null).  The ranges must not overlap.
inline void copy_bytes_if_nonempty(void* dst, const void* src, std::size_t nb) noexcept {
    if (nb > 0)
        std::memcpy(dst, src, nb);
}

// Copy element ``si`` of ``src`` to element ``di`` of ``dst``, two arrays of ``elem``-byte items
// (the element-at-a-time copies of ``gather``, ``flip``, ``tile``, ``meshgrid`` and friends).
// Either base may be null for an empty tensor: :func:`offset_or_null` keeps it null, and
// :func:`copy_bytes_if_nonempty` skips a zero ``elem``.
template <typename D, typename S>
inline void
copy_element(D* dst, std::size_t di, const S* src, std::size_t si, std::size_t elem) noexcept {
    static_assert(sizeof(D) == 1 && sizeof(S) == 1, "copy_element indexes byte buffers");
    copy_bytes_if_nonempty(offset_or_null(dst, di * elem), offset_or_null(src, si * elem), elem);
}

}  // namespace detail
}  // namespace backend
}  // namespace lucid
