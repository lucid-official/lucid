"""Documentation text of the Tensor methods that no ``lucid.<name>`` describes."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "Tensor.expand_dims": r"""Insert a dimension of size 1 at ``dim``.

Parameters
----------
dim : int
    Position of the new dimension in the result.

Returns
-------
Tensor
    ``self`` with one more dimension.

Examples
--------
>>> import lucid
>>> lucid.zeros(2, 3).expand_dims(0).shape
(1, 2, 3)""",
    "Tensor.squeeze_all": r"""Remove every dimension of size 1.

Returns
-------
Tensor
    ``self`` without its size-1 dimensions.

Examples
--------
>>> import lucid
>>> lucid.zeros(1, 3, 1).squeeze_all().shape
(3,)""",
    "Tensor.repeat": r"""Repeat the whole tensor along each dimension.

The counts are given as separate integers or as one sequence.  This is not
``lucid.repeat``, which repeats along a single dimension.

Parameters
----------
*repeats : int
    Number of copies along each dimension.  More counts than ``self.ndim``
    add leading dimensions.

Returns
-------
Tensor
    Tensor of the tiled copies.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2])
>>> x.repeat(2, 2)
tensor([[1, 2, 1, 2],
        [1, 2, 1, 2]], dtype=lucid.int64)""",
    "Tensor.repeat_interleave": r"""Repeat each element ``repeats`` times along ``dim``.

Where :meth:`repeat` copies the whole block, this copies each element (or
sub-slice) in place before moving on.

Parameters
----------
repeats : int or Tensor
    One count for all elements, or one per element along ``dim``.
dim : int, optional
    Axis along which to interleave.  ``None`` flattens first.
output_size : int, keyword-only, optional
    The size the result must have along ``dim``; another is refused.

Returns
-------
Tensor
    A new tensor.  With an int ``repeats`` its size along ``dim`` is
    ``repeats * self.size(dim)``, else the sum of the counts.

Raises
------
RuntimeError
    Negative counts, or a size that does not match ``dim`` or ``output_size``.

See Also
--------
lucid.repeat_interleave : also takes the counts alone.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3])
>>> x.repeat_interleave(2)
tensor([1, 1, 2, 2, 3, 3], dtype=lucid.int64)
>>> x.repeat_interleave(lucid.tensor([0, 1, 2]))
tensor([2, 3, 3], dtype=lucid.int64)""",
    "Tensor.view": r"""Return ``self``'s storage under a new shape or element type.

Called as ``x.view(*size)`` or ``x.view(dtype)``.  Never copies: the
result reads the same buffer as ``self``, so an in-place write to one
reaches the other.  See :func:`lucid.view` for the rules and refusals.

Parameters
----------
size : int or sequence of int, optional
    Target shape, also as separate integers.  Exactly one entry may be
    ``-1`` (auto-inferred).
dtype : lucid.dtype, optional
    Element type to read the storage as.

Returns
-------
Tensor
    A view of ``self``.  A ``dtype`` view carries no gradient.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, -2.0])
>>> x.view(2, 1).shape
(2, 1)
>>> x.view(lucid.int32)
tensor([1065353216, -1073741824], dtype=lucid.int32)""",
    "Tensor.split": r"""Cut ``self`` into pieces along one dimension.

Parameters
----------
split_size : int or list of int
    Length of every piece (the last may be shorter), or the length of each
    piece, summing to the size of ``dim``.
dim : int, optional
    Dimension to cut.  Default ``0``.

Returns
-------
list of Tensor
    The pieces in order.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 2, 3, 4, 5])
>>> [p.tolist() for p in x.split(2)]
[[1, 2], [3, 4], [5]]
>>> [p.tolist() for p in x.split([1, 4])]
[[1], [2, 3, 4, 5]]""",
    "Tensor.gelu": r"""Gaussian error linear unit, element-wise.

The exact form, :math:`x \Phi(x)` with :math:`\Phi` the standard normal
distribution function.  :func:`lucid.nn.functional.gelu` also offers the
``tanh`` approximation.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([-1.0, 0.0, 1.0]).gelu()
tensor([-0.1587, 0., 0.8413])""",
    "Tensor.hard_sigmoid": r"""Piecewise-linear sigmoid, element-wise.

:math:`\min(\max(x / 6 + 1 / 2, 0), 1)`.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([-4.0, 0.0, 4.0]).hard_sigmoid()
tensor([0., 0.5, 1.])""",
    "Tensor.hard_swish": r"""Piecewise-linear swish, element-wise.

:math:`x \cdot \text{hard\_sigmoid}(x)`.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([-4.0, 0.0, 6.0]).hard_swish()
tensor([-0., 0., 6.])""",
    "Tensor.mish": r"""Mish activation, element-wise.

:math:`x \tanh(\ln(1 + e^x))`.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([0.0, 1.0]).mish()
tensor([0., 0.8651])""",
    "Tensor.relu6": r"""Rectified linear unit capped at 6, element-wise.

:math:`\min(\max(x, 0), 6)`.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([-1.0, 3.0, 8.0]).relu6()
tensor([0., 3., 6.])""",
    "Tensor.silu": r"""Sigmoid linear unit (swish), element-wise.

:math:`x \cdot \sigma(x)`.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([0.0, 1.0]).silu()
tensor([0., 0.7311])""",
    "Tensor.softplus": r"""Smooth approximation of ReLU, element-wise.

:math:`\ln(1 + e^x)`.  :func:`lucid.nn.functional.softplus` also takes
``beta`` and ``threshold``.

Returns
-------
Tensor
    Tensor of the shape and dtype of ``self``.

Examples
--------
>>> import lucid
>>> lucid.tensor([0.0]).softplus()
tensor([0.6931])""",
    "Tensor.cube_": r"""Raise every element of ``self`` to the third power, in place.

Returns
-------
Tensor
    ``self``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, -2.0])
>>> x.cube_()
tensor([1., -8.])""",
    "Tensor.dot": r"""Inner product of two one-dimensional tensors.

Method form of :func:`lucid.linalg.dot`.

Parameters
----------
tensor : Tensor
    One-dimensional tensor of the length of ``self``.

Returns
-------
Tensor
    Zero-dimensional tensor.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0])
>>> x.dot(lucid.tensor([3.0, 4.0]))
tensor(11.)""",
    "Tensor.inner": r"""Inner product over the last dimension of each operand.

Method form of :func:`lucid.linalg.inner`.

Parameters
----------
other : Tensor
    Tensor whose last dimension has the size of that of ``self``.

Returns
-------
Tensor
    Tensor of shape ``self.shape[:-1] + other.shape[:-1]``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0])
>>> x.inner(lucid.tensor([3.0, 4.0]))
tensor(11.)""",
    "Tensor.outer": r"""Outer product of two one-dimensional tensors.

Method form of :func:`lucid.linalg.outer`.

Parameters
----------
vec2 : Tensor
    One-dimensional tensor.

Returns
-------
Tensor
    Matrix of shape ``(len(self), len(vec2))``.

Examples
--------
>>> import lucid
>>> lucid.tensor([1.0, 2.0]).outer(lucid.tensor([3.0, 4.0]))
tensor([[3., 4.],
        [6., 8.]])""",
}
# End of the text table, jscpd:ignore-end
