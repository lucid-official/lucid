"""A buffer's pointer is offset through ``offset_or_null`` or the site has been reviewed (LCD-1047).
The raw byte routines go through the null-safe owners (LCD-1126).

An empty CPU tensor's buffer is null.  ``<buffer>.ptr.get() + offset`` with a non-zero offset on it
is undefined behaviour even when nothing is read through the result; the nightly UBSan job found
that in ``make_numpy_view`` and the p-norm kernel.  ``core/PointerOffset.h`` is the one owner of
the rule ("a null base stays null"), which the optional gradient pointers of a fused backward
already followed.

This scans ``lucid/_C`` for the expression that rule is about, a byte buffer's ``.get()`` followed
by ``+`` or ``-``, and holds its count per file to what has been reviewed.  Every site below is
either integer arithmetic on an address, behind an emptiness test on the same path, or an offset
that is a product with the tensor's own extents (an empty tensor's is 0).  A new one fails here:
use ``offset_or_null(base, offset)``, or review it and say why it is safe in ``REVIEWED``.

What this cannot see is a *typed* kernel pointer (``x + base`` in a loop nest): telling it from
integer arithmetic needs types, and a pattern broad enough to find those is mostly false positives.
They are covered by behaviour instead, under UBSan: ``ops/test_zero_extent_cpu_kernels.py`` puts a
zero-length axis in every position of every reduction, normalisation, scan and sort the CPU has,
``tensor/test_empty_view_buffers.py`` does the same for views at an offset, and
``linalg/test_p_norm_cpu_kernel.py`` for the kernel where this was found.

The other half of the rule is the byte routines.  ``std::memset`` / ``std::memcpy`` declare their
pointer arguments non-null whatever the count, so ``memcpy(dst, nullptr, 0)`` on an empty tensor's
buffer is undefined behaviour too.  LCD-1119 routed the layout kernels through
``detail::zero_bytes`` / ``detail::copy_bytes_if_nonempty`` and left the other families; LCD-1126
finished it, and ``backend/cpu`` and ``kernel`` now hold *no* raw call outside
``backend/cpu/NullSafeBytes.h`` and no reviewed raw offset.  A copy into a stack scalar goes through
the owner as well: its count is a constant, so the guard folds away.
"""

import re
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "_C"

#: ``x.ptr.get() + n``, ``ptr.get() - n`` and ``reinterpret_cast<T*>(p.get()) + n``.
RAW_OFFSET = re.compile(r"\.get\(\)\)?\s*[-+]\s*[^=\s]")

#: file (relative to ``lucid/_C``) -> (reviewed count, why those are safe)
REVIEWED: dict[str, tuple[int, str]] = {
    "bindings/bind_tensor.cpp": (1, "an address (``uintptr_t``) plus an integer, not a pointer"),
    "core/TensorImpl.cpp": (
        13,
        "addresses as integers (2), ``item()`` of exactly one element (2), and packs and copies "
        "behind ``numel > 0`` / ``nbytes > 0`` or an early return (9); the offsets an empty view "
        "reaches (``make_numpy_view``, ``to_string``, the block and allocation views) use "
        "``offset_or_null``",
    ),
    "ops/utils/InplaceGraph.cpp": (2, "loops over index lists that are empty for an empty tensor"),
}


#: ``memset`` / ``memcpy`` / ``memmove`` (and the other ``mem*`` readers and writers) called, bare,
#: through ``std::`` or as a compiler builtin.
RAW_BYTE_ROUTINE = re.compile(
    r"(?<![\w.>])(?:__builtin_)?(?:std::)?(?:memset|memcpy|memmove|memcmp|memchr|memccpy)\s*\("
)

#: The layers whose buffers are CPU tensors' and so may be null.
COMPUTE_LAYERS = ("backend/cpu/", "kernel/")

#: The only file allowed to call the raw routines there.
BYTE_ROUTINE_OWNER = "backend/cpu/NullSafeBytes.h"

#: The owner functions, each of which must be defined exactly once.  The first two are the guards
#: (they skip a zero count); ``copy_element`` is the element-indexed copy built on them.
GUARDING_OWNERS = ("zero_bytes", "copy_bytes_if_nonempty")
BYTE_OWNERS = (*GUARDING_OWNERS, "copy_element")


def _code(path: Path) -> list[str]:
    """``path``'s lines with ``/* */`` and ``//`` comments removed."""
    text = re.sub(
        r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), path.read_text("utf-8"), flags=re.S
    )
    return [line.split("//")[0] for line in text.splitlines()]


def _sources(*prefixes: str) -> list[Path]:
    return [
        path
        for path in sorted(ENGINE.rglob("*"))
        if path.suffix in {".h", ".cpp", ".mm"}
        and path.relative_to(ENGINE).as_posix().startswith(prefixes)
    ]


def _raw_offsets() -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted(ENGINE.rglob("*")):
        relative = path.relative_to(ENGINE)
        if path.suffix not in {".h", ".cpp", ".mm"} or relative.parts[0] == "test":
            continue
        found = sum(
            1
            for line in path.read_text(encoding="utf-8").splitlines()
            if RAW_OFFSET.search(line.split("//")[0])
        )
        if found:
            counts[relative.as_posix()] = found
    return counts


def test_every_raw_buffer_offset_has_been_reviewed() -> None:
    reviewed = {name: count for name, (count, _) in REVIEWED.items()}
    assert _raw_offsets() == reviewed, (
        "a ``<buffer>.get() + offset`` was added or removed.  On an empty tensor the buffer is null "
        "and any non-zero offset is undefined behaviour: use ``offset_or_null(base, offset)`` "
        "(core/PointerOffset.h), or review the site and update REVIEWED with why it is safe"
    )


def test_the_helper_is_the_only_definition_of_the_rule() -> None:
    # a second spelling of the same rule elsewhere would be a second place to get it wrong
    definitions = [
        path.relative_to(ENGINE).as_posix()
        for path in ENGINE.rglob("*.h")
        if re.search(r"\bT\*\s+offset_or_null\s*\(", path.read_text(encoding="utf-8"))
    ]
    assert definitions == ["core/PointerOffset.h"]


def test_no_raw_byte_routine_outside_the_null_safe_owners() -> None:
    """``backend/cpu`` and ``kernel`` never call ``memset`` / ``memcpy`` themselves.

    The owners skip a zero count, so an empty tensor's null buffer never reaches the C routine
    (``nonnull`` argument, undefined behaviour even for 0 bytes).  A site that "cannot be empty"
    is the one this guard exists for: ``eye(0)``, ``clone`` of an empty tensor, a zero-row
    embedding gradient and a zero-batch ``affine_grid`` backward all were.
    """
    found = {
        f"{path.relative_to(ENGINE).as_posix()}:{number}": line.strip()
        for path in _sources(*COMPUTE_LAYERS)
        if path.relative_to(ENGINE).as_posix() != BYTE_ROUTINE_OWNER
        for number, line in enumerate(_code(path), start=1)
        if RAW_BYTE_ROUTINE.search(line)
    }
    assert not found, (
        "a raw byte routine was called on a buffer that may be null; use "
        "``detail::zero_bytes`` / ``detail::copy_bytes_if_nonempty`` "
        "(backend/cpu/NullSafeBytes.h; ``backend::detail::`` from ``kernel``):\n"
        + "\n".join(f"  {where}: {line}" for where, line in found.items())
    )


def test_the_byte_routine_owner_is_the_only_definition_and_still_guards() -> None:
    owner = (ENGINE / BYTE_ROUTINE_OWNER).read_text(encoding="utf-8")
    for name in BYTE_OWNERS:
        definitions = [
            path.relative_to(ENGINE).as_posix()
            for path in _sources("")
            if re.search(rf"\bvoid\s+{name}\s*\(", "\n".join(_code(path)))
        ]
        assert definitions == [BYTE_ROUTINE_OWNER], f"{name} is defined in {definitions}"
    # the guard itself: dropping the ``nb > 0`` test turns the owners back into raw calls
    assert len(re.findall(r"if\s*\(\s*nb\s*>\s*0\s*\)", owner)) == len(GUARDING_OWNERS)


def test_the_compute_layers_carry_no_reviewed_raw_offset() -> None:
    """Reviewed raw offsets are for the core and the bindings; a kernel uses ``offset_or_null``."""
    under_review = [name for name in REVIEWED if name.startswith(COMPUTE_LAYERS)]
    assert not under_review, f"route these through offset_or_null instead: {under_review}"
