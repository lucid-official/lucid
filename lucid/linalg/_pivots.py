"""What the ``linalg`` solvers accept as a pivot vector, and the swaps it stands for.

Unlike the checks in ``_operand_guard``, these read the values of the pivots.
"""

import lucid
from lucid._C import engine as _C_engine
from lucid._tensor.tensor import Tensor


def _check_pivots(pivots: Tensor, factor: Tensor, op: str) -> Tensor:
    """Validate a LAPACK pivot vector and return it at the width LAPACK reads.

    LAPACK's ``ipiv`` argument is ``const int*``, so the engine reads the
    pivot buffer 32 bits at a time no matter what dtype it arrived as.
    Nothing checked that, and all three ways of getting it wrong were
    silent or fatal rather than an error:

    * **int8 / bool** — the buffer is shorter than the read, so the last
      entries come from past its own allocation.  ``lu_solve`` took the
      process down with SIGBUS, which is how the audit's own sweep died.
    * **float32 / float64** — the mantissa bits are read as indices,
      landing far outside the matrix.  Also SIGBUS.
    * **int16 / int64** — the buffer is long enough to survive the
      over-read, so this one *returns*.  On a matrix that genuinely
      pivots, int16 answered ``5.9e+133`` and int64 answered a plausible
      vector that was simply not the solution.  A wrong number that looks
      like a right one is the worst of the three.

    Integer pivots are converted rather than rejected — ``lu_factor``
    hands back int32, but an int64 pivot vector is a reasonable thing for
    a caller to have built, and converting it is what makes it correct.

    Parameters
    ----------
    pivots : Tensor
        1-based pivot indices, as returned by :func:`lu_factor`.
    factor : Tensor
        The factorization the pivots belong to; supplies ``n`` for the
        range check.
    op : str
        Calling op name, used as the prefix of the raised message.

    Returns
    -------
    Tensor
        ``pivots`` as int32.

    Raises
    ------
    TypeError
        If ``pivots`` is not an integer tensor.
    IndexError
        If any pivot falls outside ``[1, n]`` (the engine's class, also a ``RuntimeError``,
        which is what the reference raises).
    """
    if pivots.dtype not in (lucid.int8, lucid.int16, lucid.int32, lucid.int64):
        raise TypeError(
            f"{op}: pivots must be an integer tensor, got {pivots.dtype}; "
            f"pass the vector returned by lu_factor, or cast with "
            f".to(lucid.int32)"
        )
    normalised = pivots if pivots.dtype == lucid.int32 else pivots.to(lucid.int32)
    if normalised.numel() == 0:
        return normalised

    # LAPACK pivots are 1-based: entry i names the row swapped with row i.
    # An out-of-range entry indexes outside the matrix, and the engine did
    # not notice — a pivot of 99 on a 4x4 was accepted and answered.
    n = int(factor.shape[-2]) if len(factor.shape) >= 2 else int(factor.shape[0])
    # Reduced in int64, not int32.  The CPU reduce kernels do not cover
    # every integer width and int32 min/max raises — the same detour
    # ``check_embedding_indices`` takes for the same reason.
    wide = normalised.to(lucid.int64)
    lo = int(wide.min().item())
    hi = int(wide.max().item())
    if lo < 1 or hi > n:
        bad = lo if lo < 1 else hi
        raise _C_engine.IndexError(
            f"{op}: pivot {bad} is out of range for an order-{n} "
            f"factorization (LAPACK pivots are 1-based, valid range [1, {n}])"
        )
    return normalised


def _bunch_kaufman_steps(piv: list[int], n: int) -> list[tuple[int, int, int]]:
    """Read one ``sytrf`` pivot vector as its sequence of elimination steps.

    Each step is ``(k, size, partner)``: a diagonal block of ``size`` 1 or 2
    starting at row ``k`` (0-based), and the row its interchange swapped
    with row ``k`` (a 1×1 block) or row ``k + 1`` (a 2×2 block).

    Raises
    ------
    InvalidArgument
        (A ``ValueError`` and a ``RuntimeError``.)  If the vector is not one ``sytrf``
        could have written: a zero, an index outside ``[1, n]``, or a negative entry not
        paired with an equal one in the next position.
    """
    steps: list[tuple[int, int, int]] = []
    k = 0
    while k < n:
        p = int(piv[k])
        if p == 0 or abs(p) > n:
            raise _C_engine.InvalidArgument(
                f"ldl_solve: pivot {p} at position {k} is out of range for an "
                f"order-{n} factorization (valid: ±1 … ±{n}, LAPACK is 1-based)"
            )
        if p > 0:
            steps.append((k, 1, p - 1))
            k += 1
            continue
        if k + 1 >= n or int(piv[k + 1]) != p:
            raise _C_engine.InvalidArgument(
                f"ldl_solve: pivot {p} at position {k} opens a 2x2 block, so "
                f"position {k + 1} must hold the same value"
            )
        steps.append((k, 2, -p - 1))
        k += 2
    return steps
