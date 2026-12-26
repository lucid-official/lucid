"""Documentation text of the shape, joining and view ops."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "contiguous": r"""Return a tensor with C-contiguous (row-major) memory layout.

If ``input`` is already contiguous this is a no-op and returns the
same tensor; otherwise a fresh buffer is allocated and the data is
copied into row-major order.

Parameters
----------
input : Tensor
    Possibly non-contiguous source.

Returns
-------
Tensor
    Contiguous tensor with identical shape, dtype, device and values.

Notes
-----
Operations that rely on stride assumptions (e.g. :func:`view`,
certain BLAS kernels) require contiguous input.  Calling
:func:`contiguous` after a sequence of stride-changing ops
(:func:`transpose`, :func:`permute`, :func:`expand`) is the canonical
fix when downstream ops complain.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(3, 4).transpose(0, 1)
>>> x.is_contiguous()
False
>>> lucid.contiguous(x).is_contiguous()
True""",
    "reshape": r"""Reshape a tensor to ``shape``.

The total number of elements must match
(:math:`\prod \text{shape} = \text{numel}`).  Exactly one entry may
be ``-1``, inferred from the remaining sizes.

On the CPU a dense ``input`` is viewed, not copied: the result reads
the same buffer, so an in-place write to either reaches the other.
On metal the result is a copy.

Parameters
----------
input : Tensor
    Source tensor.
shape : int or sequence of int
    Target shape.  Exactly one entry may be ``-1`` (auto-inferred).

Returns
-------
Tensor
    Tensor of the requested shape — a view of ``input`` on the CPU,
    a copy on metal.

Notes
-----
:func:`view` behaves the same way, and neither ever refuses a layout:
a CPU input that is not contiguous — a transpose, a column slice — is
copied, unless the new shape only adds or drops size-1 axes.

Examples
--------
>>> import lucid
>>> x = lucid.arange(12)
>>> lucid.reshape(x, (3, 4)).shape
(3, 4)""",
    "unsqueeze": r"""Insert a new size-1 dimension at position ``dim``.

The output has rank ``input.ndim + 1``.  Negative ``dim`` indexes from
the right (after the new axis is added), so ``unsqueeze(x, -1)``
appends a trailing axis.

Parameters
----------
input : Tensor
    Source tensor.
dim : DimLike
    Position of the inserted axis.

Returns
-------
Tensor
    ``input`` with an extra size-1 axis — a view of it on the CPU, a
    copy on metal.

Notes
-----
Inverse of :func:`squeeze` (when ``squeeze`` is called with the same
``dim``).  Pair with :func:`expand` to broadcast scalars or vectors
into higher-rank shapes.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3])
>>> lucid.unsqueeze(x, 0).shape
(1, 3)""",
    "flatten": r"""Collapse a contiguous range of dimensions into a single dim.

All dimensions from ``start_dim`` to ``end_dim`` (inclusive) are
merged into one, preserving row-major order of the original elements.
Often used to feed a feature map into a fully-connected head.

Parameters
----------
input : Tensor
    Source tensor.
start_dim : int, default 0
    First dimension to flatten.
end_dim : int, default -1
    Last dimension to flatten (inclusive).

Returns
-------
Tensor
    Tensor whose rank is reduced by ``end_dim - start_dim``.

Notes
-----
The merged dim has size
:math:`\prod_{k=\text{start}}^{\text{end}} \text{shape}[k]`.  The
result is a view of ``input`` on the CPU — an in-place write to
either reaches the other — and a copy on metal.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(2, 3, 4)
>>> lucid.flatten(x).shape
(24,)
>>> lucid.flatten(x, 1, 2).shape
(2, 12)""",
    "permute": r"""Return ``input`` with its dimensions rearranged.

The argument ``dims`` is a permutation of ``range(input.ndim)`` — the
returned tensor's axis ``i`` corresponds to ``input``'s axis
``dims[i]``.  On the CPU the result is a view of ``input``'s buffer
with its strides permuted — no data moves, and a write through it
reaches ``input``; on metal the data is copied into the new order.

Parameters
----------
input : Tensor
    Source tensor.
dims : int or sequence of int
    Permutation of the input axes.

Returns
-------
Tensor
    ``input`` with its axes in the new order — a view on the CPU, a
    contiguous copy on metal.

Notes
-----
:func:`transpose` is the rank-2 special case.  :func:`movedim`
expresses the same operation when only a few axes move.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(2, 3, 4)
>>> lucid.permute(x, [2, 0, 1]).shape
(4, 2, 3)""",
    "transpose": r"""Swap two axes of ``input``.

Both axes are required, as in the reference framework.  ``x.T`` reverses
the order of every axis, ``x.mT`` swaps the last two.  On the CPU the
result is a view with the strides permuted; on metal the data is copied.

Parameters
----------
input : Tensor
    Source tensor.
dim0, dim1 : int
    The two axes to swap.

Returns
-------
Tensor
    ``input`` with the two axes swapped — a non-contiguous view on the
    CPU, a copy on metal.

Raises
------
IndexError
    If ``dim0`` or ``dim1`` is out of range.

Notes
-----
To reorder more than two axes use :func:`permute` or :func:`movedim`.
Because the output is non-contiguous, downstream ops requiring a flat
layout should follow with :func:`contiguous`.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(2, 3, 4)
>>> lucid.transpose(x, 0, 1).shape
(3, 2, 4)""",
    "broadcast_to": r"""Broadcast a tensor to a target shape.

Performs the standard right-aligned broadcasting rules: dimensions of
size 1 in the input may be expanded to any size in ``size``; new
leading dimensions may be prepended.  On the CPU the result is a view of
``input``'s buffer, as :func:`expand`'s is; on metal it is a copy.

Parameters
----------
input : Tensor
    Source tensor.
size : ShapeLike
    Target shape.  Must be broadcast-compatible with ``input.shape``.

Returns
-------
Tensor
    ``input`` under the requested shape — a read-only view on the CPU,
    a copy on metal.

Notes
-----
On the CPU the broadcast axes have stride 0, so every repeated element is
one of ``input``'s and a write through the result is refused; call
``contiguous()`` on it first for a writable copy.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.broadcast_to(x, (2, 3))
tensor([[1., 2., 3.], [1., 2., 3.]])""",
    "expand": r"""Broadcast the singleton dimensions of ``input`` to new sizes.

For each axis whose current size is 1, ``expand`` repeats it to the
requested size.  Axes that already have non-1 sizes must be passed
as ``-1`` (or the same size).  On the CPU the result is a view: each
expanded axis has stride 0, so every repeated element is the same
memory as ``input``'s, and a write through the view is refused.  On
metal the result is a copy.

Parameters
----------
input : Tensor
    Source tensor.
size : int or sequence of int
    Target sizes.  ``-1`` means "keep current size".

Returns
-------
Tensor
    ``input`` under the requested shape — a read-only view on the CPU,
    a copy on metal.

Notes
-----
:func:`expand` is the cousin of :func:`broadcast_to`; they produce
equal results, but ``expand`` requires the input to already have a
1-sized dim where the expansion happens.  On the CPU both are views.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0], [2.0], [3.0]])  # shape (3, 1)
>>> lucid.expand(x, (3, 4)).shape
(3, 4)""",
    "as_strided": r"""View a tensor's storage through chosen sizes and strides.

Element ``i`` of the result reads storage element
``storage_offset + sum(i[k] * stride[k])``.  Everything counts in
elements, and ``storage_offset`` counts from the start of the storage
rather than from ``input``; it defaults to ``input``'s own offset.  On
the CPU the result is a view of that buffer; on metal it is a copy of
the elements it names.

Parameters
----------
input : Tensor
    The tensor whose storage is read.
size : sequence of int
    Shape of the result.
stride : sequence of int
    Storage elements to step per unit along each axis of the result —
    one per entry of ``size``, none negative.
storage_offset : int, optional
    Storage element the result starts at.  Defaults to ``input``'s own
    offset.

Returns
-------
Tensor
    A tensor of shape ``size`` — a view on the CPU, a copy on metal.

Notes
-----
A view reaching past the end of the storage is refused.  Strides that
name one element twice give a view that reads correctly but refuses a
write.  The gradient adds each output element's gradient at the
element it read, and needs a contiguous ``input``.

Examples
--------
>>> import lucid
>>> x = lucid.arange(6).float()
>>> lucid.as_strided(x, (2, 2), (3, 1))
tensor([[0., 1.], [3., 4.]])""",
    "tile": r"""Construct a tensor by repeating ``input`` ``dims`` times per axis.

Unlike :func:`repeat` (single axis), :func:`tile` accepts a per-axis
repetition vector.  If ``len(dims) < input.ndim`` it is padded on the
left with 1's; if greater, ``input`` is treated as having leading
size-1 dims.

Parameters
----------
input : Tensor
    Source tensor.
dims : int or sequence of int
    Repetition counts per axis (right-aligned with input shape).

Returns
-------
Tensor
    Tiled tensor.

Notes
-----
Equivalent to repeated :func:`cat` calls along each axis; useful for
building blocky patterns or batch broadcasts that need a real copy
rather than a stride-0 view.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3])
>>> lucid.tile(x, (2,))
tensor([1, 2, 3, 1, 2, 3], dtype=lucid.int64)""",
    "flip": r"""Reverse the order of elements along the specified ``dims``.

Each listed dimension is reversed independently.  Equivalent to
indexing with ``[::-1]`` along those axes but expressed as a single
op that returns a contiguous result.

Parameters
----------
input : Tensor
    Source tensor.
dims : int or sequence of int
    Dimension(s) to reverse.

Returns
-------
Tensor
    Tensor of the same shape as ``input`` with the listed dims
    reversed.

Notes
-----
Flipping is involutive: ``flip(flip(x, d), d) == x``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 2], [3, 4]])
>>> lucid.flip(x, dims=[0])
tensor([[3, 4], [1, 2]], dtype=lucid.int64)""",
    "fliplr": r"""Flip a 2-D-or-higher tensor left-to-right (along axis 1).

Shortcut for :func:`flip` with ``dims=[1]``.  Requires ``input.ndim
>= 2``.

Parameters
----------
input : Tensor
    Source tensor with at least 2 dimensions.

Returns
-------
Tensor
    Tensor with axis 1 reversed.

Notes
-----
For a matrix :math:`A`, this returns :math:`A J` where :math:`J` is
the anti-diagonal exchange matrix.

Examples
--------
>>> import lucid
>>> A = lucid.tensor([[1, 2, 3], [4, 5, 6]])
>>> lucid.fliplr(A)
tensor([[3, 2, 1], [6, 5, 4]], dtype=lucid.int64)""",
    "flipud": r"""Flip a 1-D-or-higher tensor upside-down (along axis 0).

Shortcut for :func:`flip` with ``dims=[0]``.  Requires
``input.ndim >= 1``.

Parameters
----------
input : Tensor
    Source tensor.

Returns
-------
Tensor
    Tensor with axis 0 reversed.

Notes
-----
Useful for converting between image conventions that disagree on the
sign of the row axis.

Examples
--------
>>> import lucid
>>> A = lucid.tensor([[1, 2], [3, 4], [5, 6]])
>>> lucid.flipud(A)
tensor([[5, 6], [3, 4], [1, 2]], dtype=lucid.int64)""",
    "roll": r"""Cyclically shift the elements of ``input`` along ``dims``.

Elements that would shift past the boundary wrap around to the other
side.  Multiple axes may be rolled simultaneously by passing a list
of shifts and a matching list of dims.  Without ``dims`` the elements
roll in their flattened order and the shape is put back.

Parameters
----------
input : Tensor
    Source tensor.
shifts : int or sequence of int
    Number of positions to shift (positive = forward).  A single int
    when ``dims`` is ``None``; otherwise one per entry of ``dims``.
dims : int, sequence of int, or None, optional
    Axes along which to roll.  ``None`` (default) rolls the flattened
    tensor.

Returns
-------
Tensor
    Tensor of the same shape with elements cyclically shifted.

Notes
-----
Roll is its own inverse with the opposite sign of ``shifts``.  Used
extensively in FFT-based convolution to align spectra.

Examples
--------
>>> import lucid
>>> x = lucid.arange(5)
>>> lucid.roll(x, shifts=2, dims=0)
tensor([3, 4, 0, 1, 2], dtype=lucid.int64)
>>> lucid.roll(lucid.arange(6).reshape(2, 3), 1)
tensor([[5, 0, 1], [2, 3, 4]], dtype=lucid.int64)""",
    "tril": r"""Return the lower-triangular part of a 2-D-or-higher tensor.

Elements above the ``diagonal``-th diagonal (where ``j > i + diagonal``) are
zeroed out.  Batched matrices are supported — the operation is
applied independently to each trailing 2-D slice.

Parameters
----------
input : Tensor
    Source tensor with ``ndim >= 2``.
diagonal : int, default 0
    Diagonal offset.  ``0`` keeps the main diagonal; positive values
    keep additional super-diagonals; negative values exclude
    sub-diagonals.

Returns
-------
Tensor
    Tensor of the same shape as ``input``.

Notes
-----
The complementary upper-triangular extraction is :func:`triu`.  Note
that ``input`` need not be square.

Examples
--------
>>> import lucid
>>> A = lucid.ones(3, 3)
>>> lucid.tril(A)
tensor([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.]])""",
    "triu": r"""Return the upper-triangular part of a 2-D-or-higher tensor.

Elements below the ``diagonal``-th diagonal (where ``j < i + diagonal``) are
zeroed.  Batched matrices are supported.

Parameters
----------
input : Tensor
    Source tensor with ``ndim >= 2``.
diagonal : int, default 0
    Diagonal offset.  Positive values exclude super-diagonals,
    negative values include sub-diagonals.

Returns
-------
Tensor
    Tensor of the same shape as ``input``.

Notes
-----
Together :func:`tril` and :func:`triu` decompose any matrix into its
strict triangles plus the chosen diagonal.

Examples
--------
>>> import lucid
>>> A = lucid.ones(3, 3)
>>> lucid.triu(A, diagonal=1)
tensor([[0., 1., 1.], [0., 0., 1.], [0., 0., 0.]])""",
    "cat": r"""Concatenate tensors along an existing dimension.

All tensors must share the same shape *except* along ``dim``.  The
output dimensionality is unchanged; only the size of ``dim`` grows.
Contrast with :func:`stack`, which inserts a *new* leading dim.

Parameters
----------
tensors : list of Tensor
    Tensors to concatenate.  Must be non-empty.
dim : DimLike
    The dimension along which to concatenate.

Returns
-------
Tensor
    A newly-allocated tensor — concatenation always copies.

Notes
-----
Mathematically, if :math:`x^{(k)}` are the inputs, the result is

.. math::

    y_{\dots, i, \dots} \;=\;
        x^{(k)}_{\dots, i - o_k, \dots},
        \quad o_k = \sum_{j<k} x^{(j)}.\text{size}[\dim] .

Examples
--------
>>> import lucid
>>> a = lucid.tensor([[1, 2]])
>>> b = lucid.tensor([[3, 4]])
>>> lucid.cat([a, b], dim=0)
tensor([[1, 2], [3, 4]], dtype=lucid.int64)""",
    "stack": r"""Stack tensors along a new dimension.

All inputs must share the same shape.  The output has rank
``input.ndim + 1`` — ``dim`` controls where the new axis is inserted.
Contrast with :func:`cat`, which concatenates along an *existing* dim.

Parameters
----------
tensors : list of Tensor
    Equal-shaped tensors to stack.
dim : DimLike
    Index at which to insert the new dim.

Returns
-------
Tensor
    Tensor of shape ``input.shape`` with size ``len(tensors)`` inserted
    at position ``dim``.

Notes
-----
Equivalent to ``cat([t.unsqueeze(dim) for t in tensors], dim=dim)``
but implemented as a single fused copy.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1, 2])
>>> b = lucid.tensor([3, 4])
>>> lucid.stack([a, b], dim=0).shape
(2, 2)""",
    "hstack": r"""Stack tensors horizontally (column-wise).

For 1-D inputs this concatenates along axis 0; for higher rank inputs
it concatenates along axis 1.  Convenience wrapper around
:func:`cat`/:func:`concat`.

Parameters
----------
tensors : list of Tensor
    Tensors to stack.  Shapes must agree on all axes except the one
    being concatenated.

Returns
-------
Tensor
    Concatenated tensor.

Notes
-----
Mirrors NumPy's ``hstack`` behaviour: the *axis selection* depends on
input rank, which can surprise users — prefer :func:`cat` with an
explicit ``dim`` when clarity matters.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([[1, 2], [3, 4]])
>>> b = lucid.tensor([[5], [6]])
>>> lucid.hstack([a, b])
tensor([[1, 2, 5], [3, 4, 6]], dtype=lucid.int64)""",
    "vstack": r"""Stack tensors vertically (row-wise).

1-D inputs are treated as rows of length ``size``; higher-rank
inputs are concatenated along axis 0.  Convenience wrapper around
:func:`cat`.

Parameters
----------
tensors : list of Tensor
    Tensors with compatible shapes.

Returns
-------
Tensor
    Concatenated tensor.

Notes
-----
Counterpart to :func:`hstack` (axis 1) and ``dstack`` (axis 2).  As
with :func:`hstack`, prefer :func:`cat` with an explicit ``dim`` for
clarity in generic-rank code.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1, 2, 3])
>>> b = lucid.tensor([4, 5, 6])
>>> lucid.vstack([a, b])
tensor([[1, 2, 3], [4, 5, 6]], dtype=lucid.int64)""",
    "chunk": r"""Split a tensor into at most ``chunks`` pieces along ``dim``.

Each piece has size :math:`\lceil n / c \rceil` along ``dim`` except the
last, which holds what remains — so fewer than ``chunks`` pieces come
back when that size exhausts the dimension early (``n=6, c=4`` gives
``[2, 2, 2]``).  :func:`split` takes the piece size instead.

Parameters
----------
input : Tensor
    Source tensor.
chunks : int
    Desired number of pieces.  Must be positive.
dim : int, default 0
    Dimension along which to split.

Returns
-------
list of Tensor
    The pieces of ``input`` in order — views of its buffer on the CPU,
    copies on metal.

Raises
------
lucid._C.engine.InvalidArgument
    ``chunks`` is not positive.

Examples
--------
>>> import lucid
>>> x = lucid.arange(7)
>>> [t.shape for t in lucid.chunk(x, 3, dim=0)]
[(3,), (3,), (1,)]
>>> [t.shape for t in lucid.chunk(x, 4, dim=0)]
[(2,), (2,), (2,), (1,)]""",
    "unbind": r"""Remove ``dim`` and return the slices along it.

Equivalent to ``[x.select(dim, i) for i in range(x.size(dim))]`` but
implemented as a single op.  On the CPU each slice is a view of
``x``'s buffer, so writing to one changes ``x``; on metal each slice
is a copy.

Parameters
----------
input : Tensor
    Source tensor.
dim : int, default 0
    Dimension to unbind.

Returns
-------
list of Tensor
    ``input.size(dim)`` tensors, each of rank ``input.ndim - 1``.

Notes
-----
The inverse operation is :func:`stack` along the same dim.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 2], [3, 4]])
>>> a, b = lucid.unbind(x, dim=0)
>>> b
tensor([3, 4], dtype=lucid.int64)""",
    "detach": r"""Return a tensor that shares data but is detached from the autograd graph.

The returned tensor has ``requires_grad=False`` and is no longer a leaf
of any computation; gradients flowing into it during backward will be
silently dropped.  Storage is shared, so mutating the detached view
*will* affect the original (and may invalidate saved tensors).

Parameters
----------
input : Tensor
    Source tensor.

Returns
-------
Tensor
    Detached view sharing storage with ``input``.

Notes
-----
Common idiom for capturing intermediate values for logging without
holding graph references that would inhibit memory reclamation.  Pair
with :func:`clone` (i.e. ``x.detach().clone()``) when you also need an
independent buffer.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0], requires_grad=True)
>>> y = lucid.detach(x)
>>> y.requires_grad
False""",
    "clone": r"""Return a deep copy of ``input`` with its own storage.

The clone shares no memory with the source.  Autograd state is
preserved: gradients flow back through ``clone`` as the identity.  To
detach from the graph as well, compose with :func:`detach`.

Parameters
----------
input : Tensor
    Source tensor.

Returns
-------
Tensor
    Newly-allocated tensor with the same shape, dtype, device and
    contents as ``input``.

Notes
-----
Use :func:`clone` (not :func:`contiguous`) when you specifically need
a fresh buffer regardless of the input's current layout — for example
before in-place mutation that must not alias the source.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> y = lucid.clone(x)
>>> y.data_ptr() == x.data_ptr()
False""",
    "narrow": r"""Return a slice of ``input`` along ``dim``.

Equivalent to ``input[..., start:start+length, ...]`` with the slice
applied at position ``dim``.  On the CPU the slice is a view of
``input``'s buffer — along a later axis a non-contiguous one; on metal
it is a copy.

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Dimension to slice.
start : int
    First index (inclusive).
length : int
    Number of elements to take.  Must satisfy
    ``start + length <= input.size(dim)``.

Returns
-------
Tensor
    The slice, of size ``length`` along ``dim``.

Notes
-----
Unlike NumPy slicing, ``narrow`` accepts only step 1; for general
strided slicing use indexing syntax.

Examples
--------
>>> import lucid
>>> x = lucid.arange(10)
>>> lucid.narrow(x, dim=0, start=3, length=4)
tensor([3, 4, 5, 6], dtype=lucid.int64)""",
    "movedim": r"""Move one or more dimensions to new positions.

The remaining dims keep their relative order.  Equivalent to
:func:`permute` with an automatically computed permutation but easier
to read when only a few axes change.

Parameters
----------
input : Tensor
    Source tensor.
source : int or sequence of int
    Original dimension positions.
destination : int or sequence of int
    Target dimension positions (must have the same length as
    ``source``).

Returns
-------
Tensor
    ``input`` with the axes moved — a view on the CPU, a copy on metal.

Notes
-----
Common use: convert between channel-first ``(N, C, H, W)`` and
channel-last ``(N, H, W, C)`` by ``movedim(x, 1, -1)``.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(2, 3, 4, 5)
>>> lucid.movedim(x, 1, -1).shape
(2, 4, 5, 3)""",
    "unflatten": r"""Inverse of :func:`flatten` — split a single dim into a tuple of dims.

Replaces ``input``'s ``dim``-th axis with the sequence ``sizes``,
whose product must equal ``input.size(dim)``.  At most one entry of
``sizes`` may be ``-1`` (inferred).

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Dimension to unflatten.
sizes : sequence of int
    Target sizes for the new dims.

Returns
-------
Tensor
    Tensor with one extra dimension (or more) where ``dim`` used to
    be.

Notes
-----
Built on :func:`reshape`, so the result is a view of ``input`` on
the CPU and a copy on metal.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(2, 12)
>>> lucid.unflatten(x, dim=1, sizes=(3, 4)).shape
(2, 3, 4)""",
    "cartesian_prod": r"""Return the Cartesian product of the given 1-D tensors.

Generalisation of nested ``itertools.product`` to tensor inputs.
Given ``k`` tensors of sizes ``n_1, ..., n_k`` the output has shape
``(prod(n_i), k)``.

Parameters
----------
*tensors : Tensor
    Any number of 1-D tensors.

Returns
-------
Tensor
    2-D tensor whose rows are all combinations of input elements,
    in lexicographic order.

Notes
-----
For 2-D-style grid coordinates (separate per-axis outputs) use
:func:`meshgrid` with ``indexing='ij'``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1, 2])
>>> b = lucid.tensor([3, 4])
>>> lucid.cartesian_prod(a, b)
tensor([[1, 3], [1, 4], [2, 3], [2, 4]], dtype=lucid.int64)""",
    "view": r"""Return ``input``'s storage under a new shape or element type.

Never copies: the result reads the same buffer as ``input``, on either
device, so an in-place write to one reaches the other.

With ``size`` the total number of elements must be preserved.  With
``dtype`` the same bytes are read as that type.  Elements of the same
size keep the shape; otherwise the last dimension is scaled by the
ratio of the element sizes.

Parameters
----------
input : Tensor
    Source tensor.
size : int or sequence of int, optional
    Target shape.  Exactly one entry may be ``-1`` (auto-inferred).
dtype : lucid.dtype, optional
    Element type to read the storage as; may also be passed in place of
    ``size``.

Returns
-------
Tensor
    A view of ``input``.  A ``dtype`` view carries no gradient.

Raises
------
ValueError
    The shape cannot be viewed without a copy.  For a ``dtype`` of
    another element size: ``input`` is 0-d, its last dimension is not
    contiguous, or, for a wider type, the last size, the storage offset
    or another stride is not divisible by the ratio.

Notes
-----
A ``dtype`` view has no traced form: a compiled function that takes one
runs eagerly, with a ``CompileFallbackWarning``.

Examples
--------
>>> import lucid
>>> x = lucid.arange(12)
>>> lucid.view(x, (3, 4)).shape
(3, 4)
>>> lucid.view(lucid.tensor([1.0, -2.0]), lucid.int32)
tensor([1065353216, -1073741824], dtype=lucid.int32)""",
    "squeeze": r"""Remove dimensions of size 1.

When ``dim`` is ``None`` *every* size-1 axis is removed.  When ``dim``
is given, only that axis is removed and only if its size is 1
(otherwise the input is returned unchanged).

Parameters
----------
input : Tensor
    Source tensor.
dim : int or list of int, optional
    Specific axis (or axes) to squeeze.

Returns
-------
Tensor
    ``input`` without the chosen size-1 axes — a view of it on the CPU, a
    copy on metal.

Notes
-----
Squeeze is the inverse of :func:`unsqueeze`.  Be cautious in generic
code: a "safe" :func:`squeeze` for the last axis is
``x.squeeze(-1) if x.size(-1) == 1 else x``.

Examples
--------
>>> import lucid
>>> x = lucid.zeros(1, 3, 1, 4)
>>> lucid.squeeze(x).shape
(3, 4)""",
    "repeat": r"""Repeat each element of a tensor along a dimension.

Every slice along ``dim`` appears ``repeats`` times in a row, giving
``[1, 1, 2, 2]`` from ``[1, 2]``; :func:`tile` repeats the whole block,
``[1, 2, 1, 2]``.  This is what :func:`repeat_interleave` does for one
count.

Parameters
----------
input : Tensor
    Source tensor.
repeats : int
    Number of copies of each element.
dim : int, optional
    Dimension along which to repeat.  ``None`` flattens first.

Returns
-------
Tensor
    Newly-allocated tensor — repeating always copies.

Notes
-----
For multi-dim tiling patterns use :func:`tile`, which accepts a
per-axis repetition vector.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3])
>>> lucid.repeat(x, 2, dim=0)
tensor([1, 1, 2, 2, 3, 3], dtype=lucid.int64)""",
    "repeat_interleave": r"""Repeat each element of ``input`` ``repeats`` times along ``dim``.

The opposite ordering of :func:`repeat`: instead of replicating the
whole block, each individual element (or sub-slice) is replicated
contiguously before moving on.

The counts may also be given alone:
``lucid.repeat_interleave(repeats)`` repeats each index ``i``
``repeats[i]`` times, so ``[1, 2, 3]`` gives ``[0, 1, 1, 2, 2, 2]``.

Parameters
----------
input : Tensor
    Source tensor.  In the counts-only form, the counts: 1-D, ``int32`` or
    ``int64``, none negative.
repeats : int or Tensor, optional
    Number of repeats per element: one for all, or one per element along
    ``dim``.  Left out, ``input`` is the counts.
dim : int, optional
    Axis along which to interleave.  ``None`` flattens first.
output_size : int, keyword-only, optional
    The size the result must have along ``dim``; another is refused.

Returns
-------
Tensor
    Newly-allocated tensor with size ``repeats * x.size(dim)`` along
    ``dim``.  The counts-only form returns the indices in the dtype of the counts.

Raises
------
RuntimeError
    Negative counts, counts that are not 1-D (the counts-only form), a size
    that does not match ``dim`` or ``output_size``.
NotImplementedError
    The counts-only form of a tensor that is not ``int32`` or ``int64``.

Notes
-----
Useful for upsampling tensors by integer factors without
interpolation (nearest-neighbour upsample = interleave + reshape).

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3])
>>> lucid.repeat_interleave(x, 2, dim=0)
tensor([1, 1, 2, 2, 3, 3], dtype=lucid.int64)
>>> lucid.repeat_interleave(x)
tensor([0, 1, 1, 2, 2, 2], dtype=lucid.int64)""",
    "split": r"""Split a tensor into pieces of explicit sizes along ``dim``.

If ``split_size_or_sections`` is an integer, the tensor is split into
equal pieces of that size (except possibly the last, which may be
smaller).  If it is a list, each entry specifies the size of one
output piece and the list must sum to ``input.size(dim)``.

Parameters
----------
tensor : Tensor
    Source tensor.
split_size_or_sections : int or list of int
    Per-piece size, or a list of sizes.
dim : int, default 0
    Dimension to split along.

Returns
-------
list of Tensor
    The pieces of ``tensor`` — views of its buffer on the CPU, copies on
    metal.

Raises
------
lucid._C.engine.InvalidArgument
    A negative size, a zero integer size on a non-empty axis, or a size
    list that does not sum to ``input.size(dim)`` — the last piece never
    takes up a remainder or runs short.  It is both a ``ValueError`` and
    a ``RuntimeError``.
TypeError
    A size that is not an integer.

Notes
-----
For "as many pieces as fit" semantics with no remainder constraint,
prefer :func:`chunk`.

Examples
--------
>>> import lucid
>>> x = lucid.arange(7)
>>> [t.shape for t in lucid.split(x, [2, 3, 2])]
[(2,), (3,), (2,)]""",
    "meshgrid": r"""Construct coordinate grids from 1-D coordinate vectors.

Given ``k`` 1-D inputs of sizes ``n_1, ..., n_k``, returns ``k``
tensors of shape ``(n_1, ..., n_k)`` (``'ij'`` indexing) or
``(n_2, n_1, n_3, ..., n_k)`` (``'xy'`` indexing) such that
``out[i][...]`` enumerates the ``i``-th coordinate.

Parameters
----------
*tensors : Tensor
    1-D coordinate tensors.
indexing : str, default ``'ij'``
    ``'ij'`` for matrix-style indexing, ``'xy'`` for Cartesian
    indexing (swaps the first two output axes).

Returns
-------
list of Tensor
    ``len(tensors)`` coordinate grids.

Notes
-----
The ``'xy'`` convention matches NumPy's default and is convenient
for plotting; ``'ij'`` matches the broadcasting/reduction
conventions used elsewhere in tensor libraries.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3])
>>> y = lucid.tensor([4, 5])
>>> gx, gy = lucid.meshgrid(x, y, indexing='ij')
>>> gx.shape, gy.shape
((3, 2), (3, 2))""",
    "diagonal": r"""Return a diagonal of ``input`` as its last dimension.

The dimensions ``dim1`` and ``dim2`` are removed and the chosen diagonal of
the matrices they span is appended.  On either device the result shares
storage with ``input``, so a write through it reaches ``input``.

Parameters
----------
input : Tensor
    Tensor with at least two dimensions.
offset : int, optional
    Which diagonal: ``0`` is the main one, positive above it, negative
    below.  Default ``0``.
dim1, dim2 : int, optional
    The two dimensions spanning the matrices.  Default ``-2`` and ``-1``.

Returns
-------
Tensor
    View of the diagonal.

Raises
------
lucid._C.engine.InvalidArgument
    If ``input`` has fewer than two dimensions.

Examples
--------
>>> import lucid
>>> x = lucid.arange(9).reshape(3, 3)
>>> lucid.diagonal(x)
tensor([0, 4, 8], dtype=lucid.int64)
>>> lucid.diagonal(x, offset=1)
tensor([1, 5], dtype=lucid.int64)""",
    "ravel": r"""Flatten ``input`` to one dimension.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    One-dimensional tensor of the elements in row-major order.  A contiguous
    ``input`` gives a view that shares its storage, on either device.

Examples
--------
>>> import lucid
>>> lucid.ravel(lucid.tensor([[1, 2], [3, 4]]))
tensor([1, 2, 3, 4], dtype=lucid.int64)""",
}
# End of the text table, jscpd:ignore-end
