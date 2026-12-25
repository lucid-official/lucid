"""Documentation text of the gather, scatter and masked ops."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "where": r"""Elementwise selection between ``input`` and ``other`` based on ``condition``.

For each element position the result is ``input`` where ``condition`` is
True and ``other`` otherwise.  All three inputs broadcast against each
other.  ``where(cond)`` alone is ``nonzero(cond, as_tuple=True)``.

Parameters
----------
condition : Tensor
    Boolean tensor.
input : Tensor, optional
    Values used where ``condition`` is True.
other : Tensor, optional
    Values used where ``condition`` is False.

Returns
-------
Tensor or tuple of Tensor
    Tensor of the broadcast shape, or with ``condition`` alone one
    ``int64`` index tensor per dim.

Notes
-----
Mathematically,

.. math::

    \text{out}_i \;=\; \begin{cases}
        x_i & \text{if } \text{cond}_i \\
        y_i & \text{otherwise} .
    \end{cases}

Differentiable through both ``input`` and ``other`` — the gradient is gated
by ``condition``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([-1.0, -2.0, -3.0])
>>> lucid.where(a > 1.5, a, b)
tensor([-1., 2., 3.])""",
    "masked_fill": r"""Return ``input`` with positions where ``mask`` is True set to ``value``.

The mask must be broadcast-compatible with ``input``.  Out-of-place:
a fresh tensor is returned; ``input`` is not modified.

Parameters
----------
input : Tensor
    Source tensor.
mask : Tensor
    Boolean tensor broadcastable to ``input``.
value : float or Tensor
    The fill value, read as ``input``'s element type.  A tensor must be
    0-d; it receives the gradient of the filled positions, summed.

Returns
-------
Tensor
    Tensor of ``input``'s dtype, shaped as ``input`` and ``mask`` broadcast.

Raises
------
RuntimeError
    ``value`` is a tensor that is not 0-d, or has no value in ``input``'s
    dtype.

Notes
-----
Often used to apply attention masks:

.. math::

    \text{out}_i \;=\; \begin{cases}
        \text{value} & \text{if } \text{mask}_i \\
        \text{input}_i & \text{otherwise} .
    \end{cases}

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> m = lucid.tensor([True, False, True])
>>> lucid.masked_fill(x, m, 0.0)
tensor([0., 2., 0.])""",
    "scatter_add": r"""Accumulate ``src`` into ``input`` along ``dim`` at positions ``index``.

Differs from :func:`scatter` in that collisions are *summed* rather
than overwritten — useful for histogramming and sparse gradient
accumulation.

Parameters
----------
input : Tensor
    Destination tensor.
dim : int
    Scatter axis.
index : Tensor
    Integer index tensor; same shape as ``src``.
src : Tensor
    Values to accumulate.

Returns
-------
Tensor
    ``input + scatter(src)`` along the indexed dim.

Notes
-----
The accumulation is non-deterministic in floating point when several
threads target the same destination on accelerators; sum the same
input twice and you may get bitwise-different results.

Examples
--------
>>> import lucid
>>> base = lucid.zeros(5)
>>> idx = lucid.tensor([0, 1, 1, 2, 2])
>>> src = lucid.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
>>> lucid.scatter_add(base, dim=0, index=idx, src=src)
tensor([1., 5., 9., 0., 0.])""",
    "take": r"""Return elements of ``input`` at the given flat ``index``.

The input is treated as if it were flattened in row-major order; the
output has the same shape as ``index``.  Unlike :func:`gather`
there is no per-axis selection — indices address the entire tensor
as a 1-D array.

Parameters
----------
input : Tensor
    Source tensor.
index : Tensor
    Integer indices into the flattened input.

Returns
-------
Tensor
    Tensor of the same shape as ``index``.

Notes
-----
Useful for sparse lookups when the index pattern does not align with
a single axis.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 2], [3, 4]])
>>> lucid.take(x, lucid.tensor([0, 3]))
tensor([1, 4], dtype=lucid.int64)""",
    "index_select": r"""Select slices of ``input`` along ``dim`` given ``index``.

Unlike :func:`gather`, the index is a *1-D* tensor and the output
preserves all axes of ``input`` — only ``dim`` changes size to
``len(index)``.

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Axis along which to select.
index : Tensor
    1-D ``int64`` tensor whose entries lie in
    ``[0, input.size(dim))``.

Returns
-------
Tensor
    Tensor with the same shape as ``input`` except size
    ``len(index)`` along ``dim``.

Notes
-----
Equivalent to ``input[..., index, ...]`` with the slice placed at
position ``dim``.  Reordering, duplication and subsetting are all
supported in one call.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 2], [3, 4], [5, 6]])
>>> lucid.index_select(x, dim=0, index=lucid.tensor([0, 2]))
tensor([[1, 2], [5, 6]], dtype=lucid.int64)""",
    "scatter": r"""Write ``src`` into ``input`` along ``dim`` at positions ``index``.

Inverse of :func:`gather`.  For each entry of ``src`` the destination
is determined by substituting ``index`` into the ``dim`` coordinate;
all other coords are inherited from the source position.  If
multiple sources target the same destination the result is
implementation-defined unless ``reduce`` is given.

Parameters
----------
input : Tensor
    Destination tensor (will be copied — out-of-place).
dim : int
    Axis along which to scatter.
index : Tensor
    Integer index tensor; same shape as ``src``.
src : Tensor or scalar
    Values to write, of ``input``'s dtype — another dtype is
    refused rather than cast — or one number written everywhere
    ``index`` points.
reduce : str, optional
    ``'add'`` or ``'multiply'`` to disambiguate collisions
    deterministically.

Returns
-------
Tensor
    Updated tensor of the same shape as ``input``.

Notes
-----
For deterministic accumulation prefer :func:`scatter_add`.

Examples
--------
>>> import lucid
>>> base = lucid.zeros(3, 4)
>>> idx = lucid.tensor([[0, 1, 2, 0]])
>>> src = lucid.tensor([[1.0, 2.0, 3.0, 4.0]])
>>> lucid.scatter(base, dim=0, index=idx, src=src)
tensor([[1., 0., 0., 4.], [0., 2., 0., 0.], [0., 0., 3., 0.]])""",
    "masked_select": r"""Return a 1-D tensor of elements where ``mask`` is True.

The mask must be broadcast-compatible with ``input``.  The output is
always rank 1 regardless of input rank — ordering follows row-major
traversal.

Parameters
----------
input : Tensor
    Source tensor.
mask : Tensor
    Boolean tensor broadcastable to ``input``.

Returns
-------
Tensor
    1-D tensor of length ``mask.sum().item()``.

Notes
-----
Because the output size is data-dependent this operation may force
a host round-trip on accelerator backends; prefer :func:`where` when
a fixed-shape result is acceptable.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 2], [3, 4]])
>>> m = x > 2
>>> lucid.masked_select(x, m)
tensor([3, 4], dtype=lucid.int64)""",
    "gather": r"""Gather values along ``dim`` according to ``index``.

For each output position the value is read from ``input`` with
``index`` substituted for the ``dim``-th coordinate.  All other
coordinates are inherited from the output position itself — a
"row-wise" lookup.  ``Tensor.gather(dim, index)`` is the same op.

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Axis along which to gather.  Negative values count from the end.
index : Tensor
    Integer tensor with as many dimensions as ``input``, no larger
    than it along any axis but ``dim``.  Values must be in
    ``[0, input.size(dim))``.

Returns
-------
Tensor
    Tensor with the same shape as ``index``.

Notes
-----
Mathematically,

.. math::

    \text{out}[i_0, \dots, i_d, \dots]
    \;=\;
    \text{input}[i_0, \dots, \text{index}[i_0, \dots, i_d, \dots],
                 \dots] .

Inverse op is :func:`scatter`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 2, 3], [4, 5, 6]])
>>> idx = lucid.tensor([[0, 2], [1, 1]])
>>> lucid.gather(x, 1, idx)
tensor([[1, 3], [5, 5]], dtype=lucid.int64)""",
}
# End of the text table, jscpd:ignore-end
