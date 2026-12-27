r"""
Tensor creation functions: zeros, ones, empty, full, eye, arange, linspace, *_like.
"""

import math
import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING, SupportsFloat
from lucid._operands import _promotion
from lucid._C import engine as _C_engine
from lucid._dispatch import normalize_factory_kwargs, _unwrap, _wrap
from lucid._runtime._defaults import DEFAULTS
from lucid._factories._build import _fill, _leaf, _python_scalar, _scalar_dtype
from lucid._operands._scalar_args import _as_int
from lucid._operands._scalar_cast import (
    ScalarRead,
    cast_scalar,
    refuse_conversion,
    number_arguments,
    refuse_tracked_number,
)
from lucid._types import DeviceLike, DTypeLike

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor


def _int_sequence(op: str, name: str, value: object) -> tuple[int, ...]:
    """Coerce a sequence of integer arguments for ``op`` through :func:`_as_int`."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(
            f"{op}(): argument '{name}' must be a sequence of ints, not {type(value).__name__}"
        )
    return tuple(_as_int(op, name, item, sized=True, in_list=True) for item in value)


def _size_to_list(op: str, *size: int | Sequence[int]) -> list[int]:
    r"""Normalize size args: zeros(2,3) or zeros((2,3)) → [2, 3]."""
    dims: Sequence[object] = (
        size[0] if len(size) == 1 and isinstance(size[0], (list, tuple)) else size
    )
    return [_as_int(op, "size", d, sized=True, in_list=True) for d in dims]


def zeros(
    *size: int | tuple[int, ...],
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a tensor filled with the additive identity element, zero.

    Allocates a new tensor of the requested shape and fills every element
    with the scalar value $0$.  The result is the unique tensor satisfying

    .. math::

        Z_{i_1, i_2, \ldots, i_n} = 0
        \quad \forall\; (i_1, \ldots, i_n) \in \prod_k [0, s_k)

    where $(s_1, \ldots, s_n)$ is the requested shape.

    Zero-initialisation is the standard starting point for accumulation
    buffers (gradient accumulators, running statistics in batch norm,
    confusion matrices) and for masking computations where a neutral
    additive element is required.

    Parameters
    ----------
    *size : int or tuple[int, ...]
        Shape of the output tensor.  Can be passed as separate positional
        integers ``zeros(2, 3)`` or as a single tuple ``zeros((2, 3))``.
    dtype : lucid.dtype, optional
        Scalar data type of the output.  Defaults to the global default
        dtype (``lucid.float32`` unless changed with
        ``lucid.set_default_dtype``).
    device : str or lucid.device, optional
        Target device — ``"cpu"`` (Apple Accelerate) or ``"metal"``
        (Apple Metal GPU).  Defaults to the global default device.
    requires_grad : bool, optional
        If ``True``, operations on the returned tensor are recorded by the
        autograd engine.  Default: ``False``.

    Returns
    -------
    Tensor
        Tensor of shape ``size`` filled with zeros.

    Notes
    -----
    On Metal, the allocation and fill are performed on-device without a
    host round-trip.  Gradient of ``zeros`` with respect to any upstream
    variable is always zero by linearity, so it is never placed on the
    computation graph as a leaf that affects gradients — but downstream
    operations on it *are* tracked when ``requires_grad=True``.

    Examples
    --------
    >>> import lucid
    >>> lucid.zeros(3).tolist()
    [0.0, 0.0, 0.0]

    >>> lucid.zeros(2, 3).shape
    (2, 3)

    >>> lucid.zeros((4,), dtype=lucid.int32).dtype
    lucid.int32

    Accumulate squared errors manually:

    >>> acc = lucid.zeros(1)
    >>> for x in [1.0, -2.0, 3.0]:
    ...     acc = acc + lucid.tensor(x) ** 2
    """
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    shape = _size_to_list("zeros", *size)
    impl = _C_engine.zeros(shape, _dt, _dev)
    return _wrap(_leaf(impl, _rg))


def ones(
    *size: int | tuple[int, ...],
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a tensor filled with the multiplicative identity element, one.

    Allocates a new tensor of the requested shape and fills every element
    with the scalar value $1$.  Every entry satisfies

    .. math::

        O_{i_1, \ldots, i_n} = 1
        \quad \forall\; (i_1, \ldots, i_n) \in \prod_k [0, s_k)

    One-initialisation is the canonical starting point for multiplicative
    accumulators, scale parameters in normalisation layers (before any
    training), and homogeneous coordinate vectors in projective geometry.

    Parameters
    ----------
    *size : int or tuple[int, ...]
        Shape of the output tensor.  Accepts separate ints
        ``ones(2, 3)`` or a single tuple ``ones((2, 3))``.
    dtype : lucid.dtype, optional
        Scalar data type.  Defaults to the global default dtype
        (``lucid.float32`` unless overridden).
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, downstream operations are tracked by autograd.
        Default: ``False``.

    Returns
    -------
    Tensor
        Tensor of shape ``size`` filled with ones.

    Notes
    -----
    The all-ones vector $\mathbf{1} \in \mathbb{R}^n$ plays an important
    role in matrix algebra: multiplying a matrix $A$ on the right by
    $\mathbf{1}$ computes its row sums, $A\mathbf{1} = \text{rowsum}(A)$.
    This is useful when implementing attention masks, normalisation
    denominators, and indicator functions.

    Examples
    --------
    >>> import lucid
    >>> lucid.ones(4).tolist()
    [1.0, 1.0, 1.0, 1.0]

    >>> lucid.ones(2, 2, dtype=lucid.int8)
    tensor([[1, 1],
            [1, 1]], dtype=lucid.int8)

    Row-sum via matrix-vector product:

    >>> A = lucid.tensor([[1.0, 2.0], [3.0, 4.0]])
    >>> row_sums = A @ lucid.ones(2)
    >>> row_sums.tolist()
    [3.0, 7.0]
    """
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    shape = _size_to_list("ones", *size)
    impl = _C_engine.ones(shape, _dt, _dev)
    return _wrap(_leaf(impl, _rg))


def empty(
    *size: int | tuple[int, ...],
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a tensor whose elements are uninitialised (undefined memory).

    Allocates the backing memory for the requested shape but performs **no
    initialisation write**.  Reading any element before overwriting it is
    undefined behaviour — values may be zero, garbage, or a previous
    tensor's data depending on the allocator's state.

    The key advantage over `zeros` or `ones` is that the initialisation
    kernel is skipped entirely, which is measurable when allocating large
    temporary buffers inside hot loops.  The typical pattern is:

    .. math::

        \text{allocate} \to \text{fill via in-place op} \to \text{read}

    Parameters
    ----------
    *size : int or tuple[int, ...]
        Shape of the output tensor.  Accepts separate ints
        ``empty(2, 3)`` or a single tuple ``empty((2, 3))``.
    dtype : lucid.dtype, optional
        Scalar data type.  Defaults to the global default dtype.
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, downstream operations are tracked by autograd.
        Default: ``False``.

    Returns
    -------
    Tensor
        Uninitialised tensor of shape ``size``.

    Notes
    -----
    Never use ``empty`` as input to a computation that reads its values
    without first writing them.  Common safe patterns:

    - ``out = lucid.empty(n); lucid.matmul(a, b, out=out)``
    - Passing as a pre-allocated output buffer to in-place operations

    On Metal the memory is allocated in the device heap; the allocator
    may reuse pages from recently freed tensors, so values are truly
    unpredictable.

    Examples
    --------
    >>> import lucid
    >>> t = lucid.empty(3, 4)
    >>> t.shape
    (3, 4)

    Safe usage — always overwrite before reading:

    >>> buf = lucid.empty(5)
    >>> buf[:] = lucid.arange(5.0)
    >>> buf.tolist()
    [0.0, 1.0, 2.0, 3.0, 4.0]
    """
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    shape = _size_to_list("empty", *size)
    impl = _C_engine.empty(shape, _dt, _dev)
    return _wrap(_leaf(impl, _rg))


def empty_strided(
    size: Sequence[int],
    stride: Sequence[int],
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Create an uninitialised tensor with the specified ``size`` and ``stride``.

    Parameters
    ----------
    size : Sequence[int]
        Shape of the output tensor.
    stride : Sequence[int]
        Stride of the output tensor (in elements).
    dtype : lucid.dtype, optional
        Scalar data type. Defaults to the global default dtype.
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, downstream operations are tracked by autograd.

    Returns
    -------
    Tensor
        Uninitialised tensor with shape ``size`` and stride ``stride``.

    Examples
    --------
    >>> import lucid
    >>> t = lucid.empty_strided((2, 3), (3, 1))
    >>> (t.shape, t.stride())
    ((2, 3), (3, 1))
    """
    sz = _int_sequence("empty_strided", "size", size)
    st = _int_sequence("empty_strided", "stride", stride)
    if len(sz) != len(st):
        raise RuntimeError(
            f"dimensionality of sizes ({len(sz)}) must match dimensionality of strides ({len(st)})"
        )
    for n in sz:
        if n < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {n}: {list(sz)}")
    for s in st:
        if s < 0:
            raise RuntimeError(
                f"Storage size calculation overflowed with sizes={list(sz)} and strides={list(st)}"
            )
    needed = 0 if 0 in sz else 1 + sum((n - 1) * s for n, s in zip(sz, st, strict=True))
    base = empty((needed,), dtype=dtype, device=device, requires_grad=False)
    out = base.as_strided(sz, st, 0)
    if requires_grad:
        out.requires_grad_(True)
    return out


@number_arguments("fill_value")
def full(
    size: int | list[int] | tuple[int, ...],
    fill_value: complex,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a tensor filled with a constant scalar value.

    Every element of the output equals ``fill_value``:

    .. math::

        F_{i_1, \ldots, i_n} = c
        \quad \forall\; (i_1, \ldots, i_n) \in \prod_k [0, s_k)

    where $c$ is ``fill_value``.  This is a generalisation of `zeros`
    ($c = 0$) and `ones` ($c = 1$) to an arbitrary constant.

    Parameters
    ----------
    size : int or list[int] or tuple[int, ...]
        Shape of the output tensor.  Unlike the ``*size`` varargs of
        `zeros` / `ones`, this is a single positional argument, so
        multi-dimensional shapes must be passed as a list or tuple:
        ``full((2, 3), 7.0)``.
    fill_value : bool, int, float or complex
        The scalar constant to broadcast across all elements.  It is
        stored exactly in ``dtype``: an integer keeps every digit (the
        fill does not pass through a double) and a complex keeps its
        imaginary part.  A complex value into a real ``dtype`` raises
        ``TypeError``, a non-finite float into an integer ``dtype``
        ``ValueError``, and an integer outside ``dtype``'s range
        ``OverflowError``.
    dtype : lucid.dtype, optional
        Scalar data type.  If ``None``, inferred from ``fill_value``
        (integers → ``int64``, floats → the global default float dtype).
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, downstream operations are tracked by autograd.
        Default: ``False``.

    Returns
    -------
    Tensor
        Constant tensor of shape ``size`` filled with ``fill_value``.

    Raises
    ------
    TypeError
        ``fill_value`` is a tensor that requires grad (it would be read as a
        number and its gradient lost).

    Examples
    --------
    >>> import lucid
    >>> lucid.full((2, 3), 3.14).shape
    (2, 3)

    >>> lucid.full(4, -1.0).tolist()
    [-1.0, -1.0, -1.0, -1.0]

    Mask of a fixed value (e.g. $-\infty$ for attention masking):

    >>> mask = lucid.full((4, 4), float("-inf"))

    Integers past $2^{53}$ and complex values are stored exactly:

    >>> lucid.full((1,), 2**60 + 1, dtype=lucid.int64).item()
    1152921504606846977
    >>> lucid.full((2,), 2 + 3j, dtype=lucid.complex64).tolist()
    [(2+3j), (2+3j)]

    Notes
    -----
    Every output element is assigned ``fill_value`` exactly — there is no
    broadcasting needed once the scalar reaches the engine.  When
    ``dtype`` is omitted, the type is inferred from the Python type of
    ``fill_value``: ``int`` literals promote to ``int64`` and ``float``
    literals to the global default floating dtype (``lucid.float32`` by
    default).  If ``fill_value`` is a 0-d tensor (``Tensor`` of shape
    ``()``), its scalar value is extracted via :meth:`Tensor.item` and
    broadcast across the full tensor; element-wise broadcasting from a
    larger tensor is not supported here (use :func:`lucid.broadcast_to`
    instead).
    """
    val = _python_scalar(fill_value)
    _dt_arg = _scalar_dtype(val, DEFAULTS.dtype_enum) if dtype is None else dtype
    _dt, _dev, _rg = normalize_factory_kwargs(_dt_arg, device, requires_grad)
    shape = _size_to_list("full", size)
    return _wrap(_leaf(_fill(shape, val, _dt, _dev), _rg))


def eye(
    n: int,
    m: int | None = None,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a 2-D matrix with ones on the main diagonal and zeros elsewhere.

    The returned matrix $E \in \mathbb{R}^{n \times m}$ is defined by the
    Kronecker delta:

    .. math::

        E_{ij} = \delta_{ij} =
        \begin{cases}
            1 & \text{if } i = j \\
            0 & \text{if } i \neq j
        \end{cases}

    When $n = m$ this is the identity matrix $I_n$, which satisfies
    $I_n A = A I_n = A$ for any $n \times n$ matrix $A$.  Rectangular
    variants ($n \neq m$) arise naturally as the pseudo-identity in
    least-squares problems and in constructing projection matrices.

    Parameters
    ----------
    n : int
        Number of rows.
    m : int, optional
        Number of columns.  Defaults to ``n``, yielding a square identity.
    dtype : lucid.dtype, optional
        Scalar data type.  Defaults to the global default dtype
        (``lucid.float32`` unless overridden).
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, downstream operations are tracked by autograd.
        Default: ``False``.

    Returns
    -------
    Tensor
        2-D tensor of shape ``(n, m)`` with $E_{ij} = \delta_{ij}$.

    Notes
    -----
    The identity matrix is its own inverse and its own transpose:
    $I_n^{-1} = I_n^\top = I_n$.  Its eigenvalues are all $1$, and it
    is simultaneously orthogonal, symmetric, idempotent ($I^2 = I$),
    and unitary.

    In deep learning, identity initialisations are used in recurrent
    networks (e.g. the IRNN, Le et al. 2015) to preserve gradient norms
    across time steps, exploiting the fact that the spectral radius of
    $I$ is exactly $1$.

    Examples
    --------
    >>> import lucid
    >>> lucid.eye(3)
    tensor([[1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.]])

    Rectangular variant:

    >>> lucid.eye(2, 4)
    tensor([[1., 0., 0., 0.],
            [0., 1., 0., 0.]])

    Verify $I A = A$:

    >>> A = lucid.tensor([[1., 2.], [3., 4.]])
    >>> (lucid.eye(2) @ A - A).abs().max()
    tensor(0.)
    """
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    rows = _as_int("eye", "n", n, sized=True)
    cols = _as_int("eye", "m", m, sized=True) if m is not None else rows
    impl = _C_engine.eye(rows, cols, 0, _dt, _dev)
    return _wrap(_leaf(impl, _rg))


#: Every integer of smaller magnitude is exactly a double.  The engine
#: fills ``arange`` in double precision, so an int64 sequence is exact
#: through it only inside this bound.
_EXACT_IN_DOUBLE = 2**53
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_MAX_HOST_ARANGE = 1 << 27


def _arange_number(name: str, value: SupportsFloat) -> int | float:
    r"""One ``arange`` argument as a Python number, keeping its integer-ness.

    ``arange`` picks its dtype by whether its arguments are integers, and
    the engine takes only doubles, so the question is answered here.
    ``bool`` and other libraries' integer scalars count as integers; a
    single-element tensor counts as whatever its element is, unless it
    requires grad.
    """
    if type(value) is not int:
        refuse_tracked_number(value, "arange", name)
    v = _python_scalar(value)
    if isinstance(v, complex):
        # The reference reads it as a double, which takes a zero imaginary part only.
        if v.imag != 0:
            raise _C_engine.InvalidArgument(
                f"arange: value cannot be converted to type double without overflow: {v!r}"
            )
        return v.real
    return int(v) if isinstance(v, int) else v


def _refuse_arange_range(start: float, end: float, step: float) -> None:
    r"""Refuse an ``arange`` no dtype can make, with the reference's messages.

    ``InvalidArgument`` is the reference's ``RuntimeError`` and also a
    ``ValueError``, which callers already catch here.

    A step that is zero or NaN, an end that is not finite, and a step that
    points away from ``end``.
    """
    if not (step > 0 or step < 0):
        raise _C_engine.InvalidArgument("step must be nonzero")
    for value in (start, end):
        if not math.isfinite(value):
            raise _C_engine.InvalidArgument(f"unsupported range: {start:g} -> {end:g}")
    if (step > 0 and end < start) or (step < 0 and end > start):
        raise _C_engine.InvalidArgument("upper bound and lower bound inconsistent with step sign")


def _refuse_arange_values(dtype: _C_engine.Dtype, start: float, end: float, step: float) -> None:
    r"""Refuse the arguments ``arange`` cannot read in the type it computes in.

    An integer sequence reads ``start`` and ``step`` as int64 (an int64 one
    ``end`` too, and its truncated ``step`` must not be 0), a half one reads
    them as float32.  The engine converts them itself.
    """
    if _promotion.is_integral(dtype) and dtype != _C_engine.Bool:
        wide = (start, end, step) if dtype == _C_engine.I64 else (start, step)
        for value in wide:
            cast_scalar(_C_engine.I64, value)
        if dtype == _C_engine.I64 and int(step) == 0:
            raise ValueError("step must be nonzero")
    elif dtype in (_C_engine.F16, _C_engine.BF16):
        for value in (start, step):
            cast_scalar(dtype, value, read=ScalarRead.OP_MATH)


def _exact_int64_arange(
    start: int, end: int, step: int, device: _C_engine.Device
) -> _C_engine.TensorImpl:
    r"""An int64 ``arange`` reaching past what a double holds exactly.

    Through the engine's double-precision fill, ``arange(2**53 + 1,
    2**53 + 5)`` comes back as ``[2**53, 2**53, 2**53 + 2, 2**53 + 4]``.
    Python's ``range`` is exact at any size, so the sequence is built
    from it and handed over as int64 bytes.
    """
    count = 0 if (end - start) * step <= 0 else (abs(end - start) - 1) // abs(step) + 1
    if count > 0:
        low, high = sorted((start, start + (count - 1) * step))
        if low < _INT64_MIN or high > _INT64_MAX:
            refuse_conversion("int64_t")
    if _C_engine.phantom_mode() or count > _MAX_HOST_ARANGE:
        return _C_engine.arange(0.0, float(count), 1.0, _C_engine.I64, device)
    values = range(start, end, step)
    packed = struct.pack(f"={count}q", *values)
    return _C_engine.TensorImpl.from_bytes(packed, [count], _C_engine.I64, device, False)


def arange(
    start: float,
    end: float | None = None,
    step: float = 1,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a 1-D tensor of evenly spaced values over a half-open interval.

    Generates the arithmetic sequence

    .. math::

        x_k = \texttt{start} + k \cdot \texttt{step},
        \quad k = 0, 1, \ldots, N-1

    where $N = \left\lceil \dfrac{\texttt{end} - \texttt{start}}{\texttt{step}} \right\rceil$
    is the number of elements.  The interval is **half-open**: ``start``
    is included, ``end`` is excluded, mirroring Python's built-in
    ``range``.

    When called with a single positional argument ``arange(n)``, the call
    is reinterpreted as ``arange(0, n, 1)``, yielding
    $[0, 1, \ldots, n-1]$.

    Parameters
    ----------
    start : int or float
        Starting value of the sequence (inclusive).  When ``end`` is
        ``None``, this argument is treated as ``end`` and ``start`` is
        set to ``0``.
    end : int or float, optional
        End of the interval (exclusive).  Required unless using the
        single-argument form.
    step : int or float, optional
        Spacing between consecutive values.  May be negative (producing
        a decreasing sequence) provided ``start > end``.  Default: ``1``.
    dtype : lucid.dtype, optional
        Output dtype.  If ``None``, ``int64`` when ``start``, ``end`` and
        ``step`` are all integers (a ``bool``, another library's integer
        scalar and a one-element integer tensor count), else the global
        default float dtype (`get_default_dtype`).
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, the sequence comes back as a leaf whose operations
        autograd records.  Default: ``False``.

    Returns
    -------
    Tensor
        1-D tensor containing the arithmetic sequence.

    Raises
    ------
    TypeError
        ``start``, ``end`` or ``step`` is a tensor that requires grad.
    RuntimeError
        ``step`` is 0 or NaN or points away from ``end``, an end is not finite, or an
        argument is not real or has no value in the type the sequence is computed in.
    ValueError
        An int64 sequence's ``step`` truncates to 0.

    Notes
    -----
    A float element is ``start + i * step`` rounded once; the reference's
    vector loop can differ in the last bit.  Float rounding can move the count
    by $\pm 1$ (`linspace` has an exact one).  An integer dtype truncates the
    arguments first; ``int64`` is exact at any magnitude.

    Examples
    --------
    >>> import lucid
    >>> x = lucid.arange(5)
    >>> x.tolist(), x.dtype
    ([0, 1, 2, 3, 4], lucid.int64)

    >>> y = lucid.arange(1.0, 2.0, 0.25)
    >>> y.tolist(), y.dtype
    ([1.0, 1.25, 1.5, 1.75], lucid.float32)

    >>> lucid.arange(5, 0, -1).tolist()
    [5, 4, 3, 2, 1]

    >>> lucid.arange(2**53 + 1, 2**53 + 3).tolist()
    [9007199254740993, 9007199254740994]
    """
    if end is None:
        start, end = 0, start
    first = _arange_number("start", start)
    stop = _arange_number("end", end)
    stride = _arange_number("step", step)
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    # Nothing refuses int64 integers that count up to ``end``.
    plain = type(first) is type(stop) is type(stride) is int and (
        0 < stride <= _INT64_MAX and _INT64_MIN <= first <= stop <= _INT64_MAX
    )
    if not plain:
        _refuse_arange_range(first, stop, stride)
    impl: _C_engine.TensorImpl | None = None
    if isinstance(first, int) and isinstance(stop, int) and isinstance(stride, int):
        if dtype is None:
            _dt = _C_engine.I64
        widest = max(abs(first), abs(stop), abs(stride), abs(stop - first))
        if _dt == _C_engine.I64 and stride != 0 and widest > _EXACT_IN_DOUBLE:
            impl = _exact_int64_arange(first, stop, stride, _dev)
    if impl is None:
        if not plain:
            _refuse_arange_values(_dt, first, stop, stride)
        impl = _C_engine.arange(first, stop, stride, _dt, _dev)
    return _wrap(_leaf(impl, _rg))


def _refuse_sequence_ends(
    dtype: _C_engine.Dtype, start: complex, end: complex, count: int, base: float | None = None
) -> None:
    r"""Refuse the ends of a ``count``-point sequence that ``dtype`` cannot hold.

    Only a check: the engine takes the ends as given and converts them itself
    (a ``float16`` end is rounded from double in one step).  A single point is
    assigned, which a half tensor takes past its range; with a ``base``
    (``logspace``) it is the power, not the exponent, that must fit.
    """
    if count >= 2:
        for value in (start, end):
            cast_scalar(dtype, _python_scalar(value))
    elif count == 1:
        point = _python_scalar(start)
        if base is not None:
            try:
                point = math.pow(base, start.real)
            except (OverflowError, ValueError):
                point = math.inf  # no finite value: only an integer dtype refuses it
        cast_scalar(dtype, point, read=ScalarRead.ASSIGN)


def _complex_linspace(
    start: complex,
    end: complex,
    count: int,
    requested: DTypeLike,
    dtype: _C_engine.Dtype,
    device: _C_engine.Device,
) -> _C_engine.TensorImpl:
    """``linspace`` between complex ends, one real sequence for each lane.

    The engine takes real ends.  Its complex sequence of them rounds after
    every operation in the component's width, which is what the reference
    does to each lane of a complex one.  With no ``requested`` dtype the
    result takes the complex width of the default ``dtype``.
    """
    if requested is None:
        dtype = _C_engine.C128 if dtype == _C_engine.F64 else _C_engine.C64
    elif dtype not in (_C_engine.C64, _C_engine.C128):
        raise _C_engine.DtypeMismatch(
            f"linspace: complex ends need a complex dtype, got {requested}"
        )
    _refuse_sequence_ends(dtype, start, end, count)
    re, im = (
        _C_engine.real(_C_engine.linspace(lo, hi, count, dtype, device))
        for lo, hi in ((start.real, end.real), (start.imag, end.imag))
    )
    return _C_engine.complex(re, im)


def linspace(
    start: complex,
    end: complex,
    steps: int,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a 1-D tensor of ``steps`` equally spaced values over a closed interval.

    Generates the arithmetic sequence

    .. math::

        x_k = \texttt{start} + k \cdot \frac{\texttt{end} - \texttt{start}}{\texttt{steps} - 1},
        \quad k = 0, 1, \ldots, \texttt{steps} - 1

    The lower half counts up from ``start`` and the upper half down from ``end``,
    the step taken in ``dtype`` and each point rounded as its arithmetic rounds.
    An integer dtype truncates both ends first and then each point.

    Unlike `arange`, the interval is **closed** on both ends: ``start``
    and ``end`` are both included in the output, and the number of
    elements is always exactly ``steps``.

    Parameters
    ----------
    start : float or complex
        Starting value of the sequence (inclusive).
    end : float or complex
        Ending value of the sequence (inclusive).  If either end is complex
        the result is, and each of its parts is a sequence of its own.
    steps : int
        Number of evenly spaced samples.  Must be $\geq 1$.
        When ``steps = 1`` the output contains only ``start``.
    dtype : lucid.dtype, optional
        Scalar data type.  Defaults to the global default float dtype, and for
        complex ends to the complex dtype of its width (``complex64``, or
        ``complex128`` under a ``float64`` default).
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``; the latter has ``complex64``
        only.
    requires_grad : bool, optional
        If ``True``, the samples form a leaf tensor that autograd tracks.
        Default: ``False``.

    Returns
    -------
    Tensor
        1-D tensor of shape ``(steps,)`` with evenly spaced values.

    Raises
    ------
    RuntimeError
        An end has no value in ``dtype`` (past its range, or inf / NaN for an
        integer).  A single point reads only ``start``; a half takes any.
        Or an end is complex and ``dtype`` is not.

    Notes
    -----
    ``linspace`` is preferable to ``arange`` whenever:

    * The exact number of points is prescribed (e.g. FFT grid,
      sinusoidal position encodings, Gaussian quadrature nodes).
    * Floating-point rounding in the step size would cause off-by-one
      element counts.

    The spacing between consecutive elements is exactly
    $\Delta = (\texttt{end} - \texttt{start}) / (\texttt{steps} - 1)$,
    so the output satisfies $x_{\texttt{steps}-1} = \texttt{end}$ to
    within floating-point precision.

    For a half-open frequency grid use ``arange(N) / N * fs``.

    Examples
    --------
    >>> import lucid
    >>> lucid.linspace(0.0, 1.0, 5).tolist()
    [0.0, 0.25, 0.5, 0.75, 1.0]

    Sinusoidal position encoding grid:

    >>> t = lucid.linspace(0.0, 2 * 3.14159, 64)
    >>> t.shape
    (64,)

    Single-element edge case:

    >>> lucid.linspace(3.0, 7.0, 1).tolist()
    [3.0]
    """
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    count = _as_int("linspace", "steps", steps)
    lo, hi = _python_scalar(start), _python_scalar(end)
    if isinstance(lo, complex) or isinstance(hi, complex):
        impl = _complex_linspace(lo, hi, count, dtype, _dt, _dev)
        return _wrap(_leaf(impl, _rg))
    _refuse_sequence_ends(_dt, lo, hi, count)
    return _wrap(_leaf(_C_engine.linspace(lo, hi, count, _dt, _dev), _rg))


def zeros_like(
    input: Tensor,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a zero-filled tensor with the same shape, dtype, and device as ``input``.

    Equivalent to ``lucid.zeros(t.shape, dtype=t.dtype, device=t.device)``,
    but infers the metadata from an existing tensor so the caller need not
    repeat it.  Every element satisfies

    .. math::

        Z_{i_1, \ldots, i_n} = 0
        \quad \forall\; (i_1, \ldots, i_n) \in \prod_k [0, s_k)

    where $(s_1, \ldots, s_n) = \texttt{t.shape}$.

    Parameters
    ----------
    input : Tensor
        Reference tensor.  Its ``shape``, ``dtype``, and ``device`` are
        used as defaults for the output.
    dtype : lucid.dtype, optional
        Override the data type.  When ``None`` (default), inherits
        ``t.dtype``.
    device : str or lucid.device, optional
        Override the device.  When ``None`` (default), inherits
        ``t.device``.
    requires_grad : bool, optional
        If ``True``, downstream operations are tracked by autograd.
        Default: ``False``.

    Returns
    -------
    Tensor
        Zero tensor with the same shape (and optionally dtype/device) as ``input``.

    Notes
    -----
    A common use case is zeroing out a gradient accumulator that has the
    same shape as a parameter tensor:

    .. math::

        g \leftarrow \mathbf{0}_{\text{like}(\theta)}

    This avoids hard-coding shape constants and ensures dtype consistency
    (e.g. ``float16`` parameters get ``float16`` zero gradients).

    Examples
    --------
    >>> import lucid
    >>> w = lucid.randn(3, 4, dtype=lucid.float16, device="metal")
    >>> g = lucid.zeros_like(w)
    >>> g.shape, g.dtype, g.device
    ((3, 4), lucid.float16, device('metal'))

    Override dtype on-the-fly:

    >>> mask = lucid.zeros_like(w, dtype=lucid.bool_)
    """
    _dt, _dev, _rg = normalize_factory_kwargs(
        dtype if dtype is not None else input.dtype,
        device if device is not None else input.device,
        requires_grad,
    )
    impl = _unwrap(input)
    out = _C_engine.zeros(list(impl.shape), _dt, _dev)
    return _wrap(_leaf(out, _rg))


def ones_like(
    input: Tensor,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return an all-ones tensor with the same shape, dtype, and device as ``input``.

    Equivalent to ``lucid.ones(t.shape, dtype=t.dtype, device=t.device)``,
    but infers metadata from an existing tensor.  Every element satisfies

    .. math::

        O_{i_1, \ldots, i_n} = 1
        \quad \forall\; (i_1, \ldots, i_n) \in \prod_k [0, s_k)

    Parameters
    ----------
    input : Tensor
        Reference tensor whose ``shape``, ``dtype``, and ``device`` are
        used as defaults.
    dtype : lucid.dtype, optional
        Override the data type.  Defaults to ``t.dtype``.
    device : str or lucid.device, optional
        Override the device.  Defaults to ``t.device``.
    requires_grad : bool, optional
        Enable autograd tracking on the output.  Default: ``False``.

    Returns
    -------
    Tensor
        All-ones tensor shaped like ``input``.

    Notes
    -----
    Multiplicative identity initialisation is used in layer-normalisation
    and group-normalisation to set the learnable scale parameter $\gamma$
    to $1$ at the start of training, so the network begins as a pure
    normalisation with no learned rescaling:

    .. math::

        \hat{x} = \gamma \cdot \frac{x - \mu}{\sigma} + \beta,
        \quad \gamma_0 = \mathbf{1},\; \beta_0 = \mathbf{0}

    Examples
    --------
    >>> import lucid
    >>> x = lucid.randn(2, 8)
    >>> gamma = lucid.ones_like(x)
    >>> gamma.shape
    (2, 8)

    Initialise scale parameters of a normalisation layer:

    >>> weight = lucid.ones_like(x, requires_grad=True)
    """
    _dt, _dev, _rg = normalize_factory_kwargs(
        dtype if dtype is not None else input.dtype,
        device if device is not None else input.device,
        requires_grad,
    )
    impl = _unwrap(input)
    out = _C_engine.ones(list(impl.shape), _dt, _dev)
    return _wrap(_leaf(out, _rg))


def empty_like(
    input: Tensor,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return an uninitialised tensor with the same shape, dtype, and device as ``input``.

    Allocates backing memory matching ``input``'s metadata but performs no
    initialisation write.  Reading elements before overwriting them is
    undefined behaviour.  The typical use is to pre-allocate an output
    buffer for an in-place kernel call:

    .. math::

        \text{allocate}(|\texttt{t}|) \;\to\; \text{kernel\_write}(\text{buf})
        \;\to\; \text{read}(\text{buf})

    Parameters
    ----------
    input : Tensor
        Reference tensor whose ``shape``, ``dtype``, and ``device`` are
        inherited by the output.
    dtype : lucid.dtype, optional
        Override the data type.  Defaults to ``t.dtype``.
    device : str or lucid.device, optional
        Override the device.  Defaults to ``t.device``.
    requires_grad : bool, optional
        Enable autograd tracking.  Default: ``False``.

    Returns
    -------
    Tensor
        Uninitialised tensor shaped like ``input``.

    Notes
    -----
    Skipping the zero-fill write is only a win when the allocation is
    large and will be fully overwritten before any read.  For small
    tensors the branch-prediction and cache effects of the explicit
    initialisation kernel are negligible; prefer `zeros_like` in those
    cases for safety.

    Examples
    --------
    >>> import lucid
    >>> x = lucid.randn(1024, 1024)
    >>> buf = lucid.empty_like(x)     # fast scratch space
    >>> buf.shape
    (1024, 1024)
    """
    _dt, _dev, _rg = normalize_factory_kwargs(
        dtype if dtype is not None else input.dtype,
        device if device is not None else input.device,
        requires_grad,
    )
    impl = _unwrap(input)
    out = (
        _C_engine.empty_like(impl)
        if _dt == impl.dtype and _dev == impl.device
        else _C_engine.empty(list(impl.shape), _dt, _dev)
    )
    return _wrap(_leaf(out, _rg))


@number_arguments("fill_value")
def full_like(
    input: Tensor,
    fill_value: complex,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a constant-filled tensor with the same shape, dtype, and device as ``input``.

    Every element of the output equals ``fill_value``:

    .. math::

        F_{i_1, \ldots, i_n} = c
        \quad \forall\; (i_1, \ldots, i_n) \in \prod_k [0, s_k)

    where $c = \texttt{fill\_value}$ and $(s_1, \ldots, s_n) = \texttt{t.shape}$.
    This is the shape-aware generalisation of `full`.

    Parameters
    ----------
    input : Tensor
        Reference tensor.  Shape, dtype, and device are inherited unless
        overridden by the keyword arguments.
    fill_value : bool, int, float or complex
        Scalar constant to broadcast across all elements, stored exactly
        in the result's dtype as :func:`full` stores it.
    dtype : lucid.dtype, optional
        Override the data type.  The value is filled in this dtype
        directly, not filled in ``t.dtype`` and cast — so
        ``full_like(int_tensor, 2.5, dtype=lucid.float32)`` holds ``2.5``.
    device : str or lucid.device, optional
        Override the device.
    requires_grad : bool, optional
        If ``True``, the constant tensor is a leaf recorded by autograd.
        Default: ``False``.

    Returns
    -------
    Tensor
        Constant tensor shaped like ``input``.

    Raises
    ------
    TypeError
        ``fill_value`` is a tensor that requires grad.

    Notes
    -----
    A canonical application is initialising the **attention bias mask**
    before selectively unmasking positions.  Starting from
    $-\infty$ on a tensor shaped like the attention weight matrix ensures
    that masked positions become zero after softmax:

    .. math::

        \text{logit}_{ij} \leftarrow
        \begin{cases}
          \text{logit}_{ij} & \text{unmasked} \\
          -\infty           & \text{masked}
        \end{cases}
        \implies
        \text{softmax}(\text{logit})_i \;=\; 0 \text{ for masked } j

    Examples
    --------
    >>> import lucid
    >>> scores = lucid.randn(4, 8)
    >>> mask = lucid.full_like(scores, float("-inf"))
    >>> mask.shape
    (4, 8)

    Constant padding value:

    >>> x = lucid.randn(2, 3)
    >>> padded = lucid.full_like(x, -1.0)
    """
    _dt, _dev, _rg = normalize_factory_kwargs(
        dtype if dtype is not None else input.dtype,
        device if device is not None else input.device,
        requires_grad,
    )
    return _wrap(_leaf(_fill(list(input.shape), fill_value, _dt, _dev), _rg))


@number_arguments("base")
def logspace(
    start: float,
    end: float,
    steps: int,
    base: float = 10.0,
    *,
    dtype: DTypeLike = None,
    device: DeviceLike = None,
    requires_grad: bool = False,
) -> Tensor:
    r"""Return a 1-D tensor of ``steps`` values evenly spaced on a logarithmic scale.

    Generates the geometric sequence

    .. math::

        x_k = \texttt{base}^{y_k},
        \quad y_k = \texttt{start} + k \cdot \frac{\texttt{end} - \texttt{start}}{\texttt{steps} - 1},
        \quad k = 0, 1, \ldots, \texttt{steps} - 1

    The exponents $y_k$ are those of `linspace`.  The result spans
    $[\texttt{base}^\texttt{start},\, \texttt{base}^\texttt{end}]$ multiplicatively:
    consecutive elements satisfy $x_{k+1} / x_k = \text{const}$.

    Parameters
    ----------
    start : float
        Exponent of the first value.  The first element equals
        $\texttt{base}^\texttt{start}$.
    end : float
        Exponent of the last value.  The last element equals
        $\texttt{base}^\texttt{end}$.
    steps : int
        Number of samples.  Must be $\geq 1$.
    base : float, optional
        Logarithm base.  Common choices:

        * ``10.0`` (default) — decades, used in frequency / magnitude plots
        * ``2.0`` — octaves, used in learning-rate schedules and wavelets
        * ``math.e`` ($\approx 2.718$) — natural exponential spacing
    dtype : lucid.dtype, optional
        Scalar data type.  Defaults to the global default float dtype.
    device : str or lucid.device, optional
        Target device — ``"cpu"`` or ``"metal"``.
    requires_grad : bool, optional
        If ``True``, the result is a leaf autograd records.  Default: ``False``.

    Returns
    -------
    Tensor
        1-D tensor of shape ``(steps,)`` with geometrically spaced values.

    Raises
    ------
    RuntimeError
        An end, or a single point's ``base ** start``, has no value in ``dtype``.
    TypeError
        ``start``, ``end`` or ``base`` is a tensor that requires grad.

    Notes
    -----
    Logarithmic spacing appears in:

    * **Learning-rate grid search** — scanning
      $[10^{-5}, 10^{-1}]$ with ``logspace(-5, -1, 9)`` covers five
      decades uniformly in log-space rather than concentrating samples
      near the upper bound as linear spacing would.
    * **Frequency analysis** — the mel and bark scales approximate
      human auditory perception and are nearly logarithmic in Hz.
    * **Sinusoidal position encodings** use $\omega_k = 10000^{-2k/d}$.

    The ratio between adjacent elements is constant:

    .. math::

        \frac{x_{k+1}}{x_k}
        = \texttt{base}^{\,(\texttt{end}-\texttt{start})\,/\,(\texttt{steps}-1)}

    Examples
    --------
    >>> import lucid
    >>> lucid.logspace(0, 3, 4).tolist()
    [1.0, 10.0, 100.0, 1000.0]

    Two-octave learning-rate sweep (base 2):

    >>> lrs = lucid.logspace(-8, -1, 8, base=2.0)
    >>> lrs.tolist()        # doctest: +SKIP
    [0.00390625, 0.0078125, ..., 0.5]

    Sinusoidal position encoding frequencies (Transformer convention):

    >>> d_model = 512
    >>> inv_freq = lucid.logspace(0, -1, d_model // 2, base=10000.0)
    """
    _dt, _dev, _rg = normalize_factory_kwargs(dtype, device, requires_grad)
    count = _as_int("logspace", "steps", steps)
    _refuse_sequence_ends(_dt, start, end, count, base)
    impl = _C_engine.logspace(start, end, count, base, _dt, _dev)
    return _wrap(_leaf(impl, _rg))
