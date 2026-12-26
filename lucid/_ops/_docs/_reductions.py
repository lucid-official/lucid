"""Documentation text of the reductions, scans, sorting and search."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "cumsum": r"""Return the cumulative sum of elements along ``dim``.

The ``i``-th output along ``dim`` is the sum of all input values at
positions ``0..i`` inclusive.  Useful for computing running totals,
integration on discrete grids, and constructing offset/index buffers.

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Dimension along which to accumulate.

Returns
-------
Tensor
    Same shape and dtype as ``input``.

Notes
-----
.. math::

    y_i \;=\; \sum_{k=0}^{i} x_k .

Floating-point accumulation is performed left-to-right with naive
summation — for very long inputs a Kahan-compensated reduction may
yield smaller error but is not used here for performance reasons.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0, 4.0])
>>> lucid.cumsum(x, dim=0)
tensor([1., 3., 6., 10.])""",
    "cumprod": r"""Return the cumulative product of elements along ``dim``.

Produces a tensor of the same shape as the input whose ``i``-th element
along ``dim`` is the product of all input elements up to and including
position ``i``.  This is the *prefix product* and is the multiplicative
analogue of :func:`cumsum`.

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Dimension along which to accumulate.

Returns
-------
Tensor
    Same shape as ``input``.

Notes
-----
.. math::

    y_i \;=\; \prod_{k=0}^{i} x_k .

The reduction is *not* numerically stable for long sequences of values
much greater than 1 (overflow) or much less than 1 (underflow); consider
accumulating in log-space when range is large.

The product starts from 1, so a complex infinity in the first position
becomes ``1 * x``, which is ``inf+nanj``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0, 4.0])
>>> lucid.cumprod(x, dim=0)
tensor([1., 2., 6., 24.])""",
    "cummin": r"""Return the running minimum and indices of ``input`` along ``dim``.

Output ``i`` along ``dim`` is the minimum of elements ``0..i`` and the
index along ``dim`` where that running minimum was reached (on ties, the
latest index).

Parameters
----------
input : Tensor
    Source tensor.
dim : int
    Dimension to scan along.

Returns
-------
_ValuesIndices[Tensor]
    A ``(values, indices)`` pair with ``.values`` and ``.indices``
    attributes.

Notes
-----
The gradient of output ``i`` flows to the element that set the running
minimum at step ``i``; differentiable twice.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 3.0, 2.0, 4.0])
>>> lucid.cummin(x, dim=0).values
tensor([1., 1., 1., 1.])""",
    "trace": r"""Sum of the main diagonal of a 2-D tensor.

Parameters
----------
input : Tensor
    A 2-D tensor; it need not be square.

Returns
-------
Tensor
    0-d tensor holding :math:`\sum_i \text{input}[i, i]`.

Examples
--------
>>> import lucid
>>> lucid.trace(lucid.tensor([[1.0, 2.0], [3.0, 4.0]]))
tensor(5.)""",
    "sort": r"""Sort ``input`` along ``dim`` and return ``(values, indices)``.

The sort is stable: equal keys keep their input order.

Parameters
----------
input : Tensor
    Source tensor.
dim : int, default -1
    Axis to sort along.
descending : bool, default False
    Largest first.

Returns
-------
_ValuesIndices[Tensor]
    Named-tuple-like ``(values, indices)`` pair along ``dim``.

Notes
-----
NaN sorts as the largest value: last ascending, first descending.
``lucid.gather(input, dim, lucid.argsort(input, dim))`` equals
``lucid.sort(input, dim).values``.  Gradients flow back to the positions
the values came from.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([3, 1, 2])
>>> lucid.sort(x, dim=0).values
tensor([1, 2, 3], dtype=lucid.int64)
>>> lucid.sort(x, dim=0, descending=True).values
tensor([3, 2, 1], dtype=lucid.int64)""",
    "argsort": r"""Return the indices that would sort ``input`` along ``dim``.

Gathering ``input`` with the returned tensor along ``dim`` gives
:func:`sort`'s result.

Parameters
----------
input : Tensor
    Source tensor.
dim : int, default -1
    Axis along which to sort.
descending : bool, default False
    Order largest first.

Returns
-------
Tensor
    Integer index tensor of the same shape as ``input``.

Notes
-----
The sort is stable in both directions: equal keys keep their input
order, descending included.  NaN sorts as the largest value.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([3, 1, 4, 1, 5])
>>> lucid.argsort(x, dim=0)
tensor([1, 3, 0, 2, 4], dtype=lucid.int64)
>>> lucid.argsort(x, dim=0, descending=True)
tensor([4, 2, 0, 1, 3], dtype=lucid.int64)""",
    "nonzero": r"""Return the indices of all non-zero (or True) elements.

The output is a 2-D ``int64`` tensor of shape ``(N, input.ndim)``
where ``N`` is the number of non-zero entries — each row is one
multi-index.  With ``as_tuple=True`` it is one 1-D ``int64`` tensor
per dim instead (a 0-d input counts as 1-D).

Parameters
----------
input : Tensor
    Source tensor.
as_tuple : bool, default False
    Return the columns of the index matrix as a tuple.

Returns
-------
Tensor or tuple of Tensor
    2-D ``int64`` tensor of multi-indices, or its columns.

Notes
-----
Because the output size is data-dependent this op forces a CPU
round-trip on accelerator backends.  For mask-style use cases
prefer :func:`where` or :func:`masked_select`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[0, 1], [2, 0]])
>>> lucid.nonzero(x)
tensor([[0, 1], [1, 0]], dtype=lucid.int64)""",
    "unique": r"""Return the sorted unique elements of ``input``.

Duplicate values are removed and the output is sorted in ascending
order.  By default the input is flattened; with ``dim`` the unique
values are whole slices along that dim.

Parameters
----------
input : Tensor
    Source tensor.
sorted : bool, default True
    Accepted for compatibility; the values always come back sorted.
return_inverse : bool, default False
    Also return, for every element (or slice along ``dim``), the
    position of its value in the output — in ``input``'s shape, or
    one entry per slice.
return_counts : bool, default False
    Also return how many times each unique value occurs.
dim : int, optional
    Dim whose slices are compared; ``None`` flattens ``input``.

Returns
-------
Tensor or tuple of Tensor
    The unique values, followed by the ``int64`` inverse and counts
    when asked for.

Notes
-----
Because the output size is data-dependent this op forces a host
round-trip on accelerator backends.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([3, 1, 2, 3, 1, 4])
>>> lucid.unique(x)
tensor([1, 2, 3, 4], dtype=lucid.int64)""",
    "topk": r"""Return the ``k`` largest (or smallest) values along ``dim`` and their indices.

Both outputs have size ``k`` along ``dim``; all other dims match
``input``.  Values come best first: descending for ``largest=True``,
ascending otherwise.

Parameters
----------
input : Tensor
    Source tensor.
k : int
    Number of elements to return.  Must satisfy
    ``0 < k <= input.size(dim)``.
dim : int, default -1
    Reduction axis.
largest : bool, default True
    ``False`` returns the ``k`` smallest instead.

Returns
-------
tuple of (Tensor, Tensor)
    ``(values, indices)``.

Raises
------
NotImplementedError
    For a ``bool`` input, at either end and on every device: which
    booleans are the largest is not a question :func:`topk` answers,
    so cast to an integer dtype first.  :func:`sort` and
    :func:`argsort` do take ``bool``.

Notes
-----
``largest=False`` takes the head of the stable ascending order, so equal
values keep their input order and NaN is taken only when fewer than
``k`` numbers remain.  For the ``k``-th order statistic alone, prefer
:func:`kthvalue`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
>>> v, i = lucid.topk(x, k=3, dim=0)
>>> v
tensor([5., 4., 3.])
>>> lucid.topk(x, k=2, dim=0, largest=False)[1]
tensor([0, 4], dtype=lucid.int64)""",
    "logsumexp": r"""Compute the numerically stable log-sum-exp along ``dim``.

Combines :func:`exp`, :func:`sum` and :func:`log` in a single fused
operation, subtracting the per-slice maximum before exponentiation to
avoid overflow.  This is the canonical normaliser of categorical
log-probabilities and the smooth approximation of :func:`max`.

Parameters
----------
input : Tensor
    Input tensor (real-valued).
dim : int or sequence of int
    Dimension(s) over which to reduce.
keepdim : bool, default False
    Keep reduced dims with size 1 if ``True``.

Returns
-------
Tensor
    Reduced tensor.

Notes
-----
The stable formulation is

.. math::

    \mathrm{LSE}(x) \;=\; m + \log\!\sum_i e^{x_i - m},
    \qquad m = \max_i x_i ,

which avoids ``inf`` even when ``x`` has large positive components.
LSE is convex, satisfies :math:`\max(x) \le \mathrm{LSE}(x) \le
\max(x) + \log n`, and its gradient is the softmax.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1000.0, 1000.0, 1000.0])
>>> lucid.logsumexp(x, dim=0)
tensor(1001.)""",
    "kthvalue": r"""Return the ``k``-th smallest value along ``dim`` and its position.

``k`` is 1-based: ``k=1`` is the minimum, ``k=size(dim)`` the maximum.

Parameters
----------
input : Tensor
    Source tensor.
k : int
    Rank of the desired order statistic (1-based).
dim : int, default -1
    Reduction axis.
keepdim : bool, default False
    Retain the reduced dim with size 1.

Returns
-------
values : Tensor
    The ``k``-th smallest values; ``input.shape`` with ``dim`` removed
    (or kept as 1).
indices : Tensor
    ``int64`` position of each along ``dim``, of the same shape.

Raises
------
LucidError
    If ``k`` is outside ``[1, size(dim)]``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([5.0, 1.0, 4.0, 2.0, 3.0])
>>> values, indices = lucid.kthvalue(x, k=2, dim=0)
>>> values
tensor(2.)
>>> indices
tensor(3, dtype=lucid.int64)""",
    "histc": r"""Compute a histogram of ``input`` with ``bins`` equally-spaced bins.

Bins span ``[min, max]`` inclusive of the upper edge; values outside
the range, and NaN, are discarded.  If ``min == max`` (both 0 by
default), the range is the data's; a range that is still one point
``v`` widens to ``[v - 1, v + 1]``.

Parameters
----------
input : Tensor
    Source tensor (floating-point).
bins : int, default 100
    Number of bins.
min : float, default 0
    Lower edge.
max : float, default 0
    Upper edge.  ``min == max == 0`` means "use data range".

Returns
-------
Tensor
    1-D tensor of length ``bins`` containing counts, in ``input``'s
    dtype.

Raises
------
ValueError
    ``min > max``, or the range is not finite.

Notes
-----
Bin width is :math:`(max - min) / \text{bins}`.  Right edge is
inclusive of the final bin only.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([0.1, 0.5, 0.9, 1.1])
>>> lucid.histc(x, bins=4, min=0, max=1)
tensor([1., 0., 1., 1.])""",
    "searchsorted": r"""Find insertion points to maintain order in a sorted sequence.

For each ``v = input[i]`` returns the smallest ``j`` such that
``v < sorted_sequence[j]`` (or ``<=`` when ``right=True``).  Equivalent
to per-element binary search.

Parameters
----------
sorted_sequence : Tensor
    1-D sorted sequence of boundaries.
input : Tensor | Scalar
    Query values (arbitrary shape).  A Python number is searched as a
    0-d value on the sequence's device.  The two operands are promoted
    to their common dtype, as the reference does: a bool beside an
    integer, or an integer beside a float, is searched at the wider
    dtype.
right : bool, default False
    Use ``<=`` rather than ``<`` for the comparison.

Returns
-------
Tensor
    ``int64`` tensor of insertion indices with the same shape as
    ``input``.

Notes
-----
Sister function :func:`bucketize` reverses the argument order
(values first).

Examples
--------
>>> import lucid
>>> seq = lucid.tensor([1.0, 3.0, 5.0])
>>> lucid.searchsorted(seq, lucid.tensor([0.5, 2.0, 4.0, 6.0]))
tensor([0, 1, 2, 3], dtype=lucid.int64)""",
    "bucketize": r"""Return the bucket index of each element of ``input`` in ``boundaries``.

For each ``v = values[i]`` returns the smallest ``j`` such that
``v < boundaries[j]`` (or ``v <= boundaries[j]`` when
``right=True``).  Equivalent to a per-element binary search.

Parameters
----------
input : Tensor | Scalar
    Query values (arbitrary shape).  A Python number is bucketed as a
    0-d value on the boundaries' device.  ``input`` and ``boundaries``
    are promoted to their common dtype, as the reference does.
boundaries : Tensor
    1-D, sorted, monotonically non-decreasing bucket edges.
right : bool, default False
    Use ``<=`` rather than ``<`` for the comparison.

Returns
-------
Tensor
    ``int64`` tensor of bucket indices with the same shape as
    ``input``.

Notes
-----
Indices are in ``[0, len(boundaries)]`` — out-of-range queries map to
the boundary slots.  Sister function :func:`searchsorted` has the
same semantics but takes the sorted sequence as the first argument.

Examples
--------
>>> import lucid
>>> bounds = lucid.tensor([1.0, 3.0, 5.0])
>>> lucid.bucketize(lucid.tensor([0.5, 2.0, 4.0, 6.0]), bounds)
tensor([0, 1, 2, 3], dtype=lucid.int64)""",
    "mean": r"""Compute the arithmetic mean along ``dim``.

The sample mean of ``n`` values is

.. math::

    \bar{x} \;=\; \frac{1}{n} \sum_{i=1}^{n} x_i .

Floating-point results are accumulated in the same dtype as the input;
integer inputs are promoted to the default floating dtype before the
reduction is performed.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or list of int, optional
    Dimension(s) to reduce.  ``None`` reduces over all elements.
keepdim : bool, default False
    Whether to retain the reduced dim(s) with size 1.

Returns
-------
Tensor
    Reduced tensor of floating dtype.

Notes
-----
Mean is an unbiased estimator of the population mean.  For empty
reductions (size-0 ``dim``) the result is ``nan``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 2.0], [3.0, 4.0]])
>>> lucid.mean(x)
tensor(2.5)
>>> lucid.mean(x, dim=0)
tensor([2., 3.])""",
    "prod": r"""Compute the product of elements along ``dim``.

The multiplicative analogue of :func:`sum`.  Reducing along ``dim``
produces a tensor whose entries equal the product of all values that
were collapsed.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or list of int, optional
    Dimension(s) to reduce.  ``None`` reduces over the whole tensor.
keepdim : bool, default False
    Keep reduced dims with size 1.

Returns
-------
Tensor
    Reduced tensor.

Notes
-----
.. math::

    y \;=\; \prod_{i} x_i .

For numerical reasons, products of many small values are better
computed via ``exp(sum(log(x)))``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0, 4.0])
>>> lucid.prod(x)
tensor(24.)""",
    "max": r"""Return the largest element of ``input``, along ``dim``, or the larger of two tensors.

``max`` is three functions under one name, told apart by the second
argument.  ``max(input)`` and ``max(input, dim, keepdim=False)`` reduce:
with an ``int`` ``dim`` the result is a ``(values, indices)`` pair with
``.values`` and ``.indices`` attributes; with ``dim`` ``None`` or a
sequence of axes it is the reduced ``Tensor`` of values.
``max(input, other)``, with a *tensor* second argument, is
:func:`lucid.maximum` of the two: the larger element of each pair,
broadcast and promoted to a common dtype.  A lone tensor second argument
is always ``other``; ``dim`` takes a 0-d integer tensor as the index it
holds (as ``dim=``, or in the second place with ``keepdim`` after it),
and any other tensor as ``dim`` is refused.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or list of int, optional
    Axis or axes to reduce.  ``None`` reduces every element.  Not
    combined with ``other``.
keepdim : bool, default False
    Keep each reduced axis with size 1.  Not combined with ``other``.
other : Tensor
    The tensor to compare with, element by element.  Given in the place
    of ``dim`` or as ``other=``; with it the call takes neither ``dim``
    nor ``keepdim``.

Returns
-------
Tensor or _ValuesIndices[Tensor]
    The largest values (and first-occurrence ``int64`` indices when ``dim``
    is a single integer axis), or, with ``other``, the elementwise
    maximum.

Raises
------
TypeError
    If ``other`` is combined with ``dim`` or ``keepdim``, or a tensor
    other than a 0-d integer one is given as ``dim``, or any tensor as
    ``keepdim``.

Notes
-----
NaN propagates: a slice holding NaN reduces to NaN, and the larger of
NaN and a number is NaN.  With an ``int`` ``dim`` a tie sends the whole
gradient to the returned index (the first extremum); with ``dim`` ``None``
or a sequence of axes it is shared equally among the tied positions, the
subgradient the reference framework's ``amax`` gives.  For two tensors a
tie gives each operand half.

When the largest value is zero and a slice holds both ``0.0`` and ``-0.0``,
the CPU returns ``0.0`` from a reduction without an index.  On Metal, and with
an ``int`` ``dim``, the sign of that zero is the one the backend met first.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 4.0], [3.0, 2.0]])
>>> lucid.max(x)
tensor(4.)
>>> lucid.max(x, dim=1).values
tensor([4., 3.])
>>> lucid.max(x, dim=lucid.tensor(1)).values
tensor([4., 3.])
>>> lucid.max(x, lucid.tensor([2.0, 3.0]))
tensor([[2., 4.], [3., 3.]])""",
    "min": r"""Return the smallest element of ``input``, along ``dim``, or the smaller of two tensors.

``min`` is three functions under one name, told apart by the second
argument.  ``min(input)`` and ``min(input, dim, keepdim=False)`` reduce:
with an ``int`` ``dim`` the result is a ``(values, indices)`` pair with
``.values`` and ``.indices`` attributes; with ``dim`` ``None`` or a
sequence of axes it is the reduced ``Tensor`` of values.
``min(input, other)``, with a *tensor* second argument, is
:func:`lucid.minimum` of the two: the smaller element of each pair,
broadcast and promoted to a common dtype.  A lone tensor second argument
is always ``other``; ``dim`` takes a 0-d integer tensor as the index it
holds (as ``dim=``, or in the second place with ``keepdim`` after it),
and any other tensor as ``dim`` is refused.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or list of int, optional
    Axis or axes to reduce.  ``None`` reduces every element.  Not
    combined with ``other``.
keepdim : bool, default False
    Keep each reduced axis with size 1.  Not combined with ``other``.
other : Tensor
    The tensor to compare with, element by element.  Given in the place
    of ``dim`` or as ``other=``; with it the call takes neither ``dim``
    nor ``keepdim``.

Returns
-------
Tensor or _ValuesIndices[Tensor]
    The smallest values (and first-occurrence ``int64`` indices when ``dim``
    is a single integer axis), or, with ``other``, the elementwise
    minimum.

Raises
------
TypeError
    If ``other`` is combined with ``dim`` or ``keepdim``, or a tensor
    other than a 0-d integer one is given as ``dim``, or any tensor as
    ``keepdim``.

Notes
-----
NaN propagates: a slice holding NaN reduces to NaN, and the smaller of
NaN and a number is NaN.  With an ``int`` ``dim`` a tie sends the whole
gradient to the returned index (the first extremum); with ``dim`` ``None``
or a sequence of axes it is shared equally among the tied positions, the
subgradient the reference framework's ``amin`` gives.  For two tensors a
tie gives each operand half.

When the smallest value is zero and a slice holds both ``0.0`` and ``-0.0``,
the CPU returns ``-0.0`` from a reduction without an index.  On Metal, and with
an ``int`` ``dim``, the sign of that zero is the one the backend met first.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 4.0], [3.0, 2.0]])
>>> lucid.min(x)
tensor(1.)
>>> lucid.min(x, dim=1).values
tensor([1., 2.])
>>> lucid.min(x, dim=lucid.tensor(1)).values
tensor([1., 2.])
>>> lucid.min(x, lucid.tensor([2.0, 3.0]))
tensor([[1., 3.], [2., 2.]])""",
    "var": r"""Compute the variance along ``dim``.

The sum of squared deviations from the mean, divided by
:math:`\max(n - c, 0)` for ``n`` reduced elements and correction
:math:`c`.  ``correction=1`` (the default) is Bessel's unbiased sample
variance; ``correction=0`` the population variance.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or sequence of int, optional
    Dimension(s) to reduce.  ``None`` reduces every element.  A
    dimension named twice is refused.
unbiased : bool, optional
    ``True`` is ``correction=1``, ``False`` ``correction=0``; it
    overrides ``correction`` when given.  A bool in the place of
    ``dim`` — ``var(x, False)`` — is read as this.
keepdim : bool, default False
    Whether to retain reduced dims with size 1.
correction : int or float, optional
    Degrees-of-freedom correction :math:`c`.  Default ``1``.

Returns
-------
Tensor
    Reduced floating-point tensor.

Raises
------
ValueError
    If ``dim`` names one dimension twice.

Warns
-----
LucidDeprecationWarning
    For a third positional argument, ``var(x, dim, keepdim)``.  It is
    still read as ``keepdim`` and becomes ``unbiased`` in 3.18.0, the
    reference's ``var(x, dim, unbiased, keepdim)``; pass
    ``keepdim=`` by keyword.

Notes
-----
.. math::

    \sigma^2 \;=\; \frac{1}{\max(n - c, 0)}
        \sum_{i=1}^{n} (x_i - \bar{x})^2 .

With :math:`n \le c` the divisor is 0: a slice with no spread gives
``nan`` and one with spread ``inf`` — so ``var`` of a single element is
``nan`` under the default correction, as is any empty reduction.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]])
>>> lucid.var(x, 1)
tensor([1.667, 6.667])
>>> lucid.var(x, 1, False, True)
tensor([[1.25], [5.]])""",
    "std": r"""Compute the standard deviation along ``dim``.

The square root of :func:`var` with the same arguments: ``correction=1``
(the default) divides by :math:`n-1`, ``correction=0`` by :math:`n`.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or sequence of int, optional
    Dimension(s) to reduce.  ``None`` reduces every element.  A
    dimension named twice is refused.
unbiased : bool, optional
    ``True`` is ``correction=1``, ``False`` ``correction=0``; it
    overrides ``correction`` when given.  A bool in the place of
    ``dim`` — ``std(x, False)`` — is read as this.
keepdim : bool, default False
    Whether to retain reduced dims with size 1.
correction : int or float, optional
    Degrees-of-freedom correction.  Default ``1``.

Returns
-------
Tensor
    Reduced floating-point tensor.

Raises
------
ValueError
    If ``dim`` names one dimension twice.

Warns
-----
LucidDeprecationWarning
    For a third positional argument, as :func:`var` does.

Notes
-----
.. math::

    \sigma \;=\; \sqrt{ \frac{1}{\max(n - c, 0)}
        \sum_{i=1}^{n} (x_i - \bar{x})^2 } .

The gradient of a slice with no spread (``std`` 0) is 0, the
subgradient the reference picks, rather than ``nan``.  Too few elements
(:math:`n \le c`) give ``nan`` or ``inf``, as :func:`var` explains.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0, 4.0])
>>> lucid.std(x)
tensor(1.291)
>>> lucid.std(x, correction=0)
tensor(1.118)""",
    "argmax": r"""Return the indices of the maximum values along ``dim``.

For each slice along ``dim`` the index of the largest element is returned.
When ``dim`` is ``None`` the tensor is treated as flattened and a single
scalar index into the flattened layout is produced.  Ties are broken by
returning the *first* occurrence in row-major order.

Parameters
----------
input : Tensor
    Input tensor.
dim : int, optional
    Dimension along which to reduce.  ``None`` means reduce over the
    whole tensor.
keepdim : bool, default False
    Retain the reduced dimension with size 1 when ``True``.

Returns
-------
Tensor
    ``int64`` tensor of indices.  Shape matches ``x.shape`` with ``dim``
    removed (or set to 1 when ``keepdim=True``).

Notes
-----
Mathematically, for a 1-D input :math:`x`,

.. math::

    \mathrm{argmax}(x) = \underset{i}{\arg\max}\; x_i.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 5.0, 2.0], [4.0, 0.0, 3.0]])
>>> lucid.argmax(x, dim=1)
tensor([1, 0], dtype=lucid.int64)""",
    "argmin": r"""Return the indices of the minimum values along ``dim``.

Symmetric to :func:`argmax` — for each slice along ``dim`` the index of
the smallest element is produced, with ties broken by returning the first
occurrence in row-major order.  ``dim=None`` reduces over the flattened
tensor.

Parameters
----------
input : Tensor
    Input tensor.
dim : int, optional
    Reduction dimension.  ``None`` reduces over all elements.
keepdim : bool, default False
    Whether to keep the reduced dim with size 1.

Returns
-------
Tensor
    ``int64`` index tensor.

Notes
-----
.. math::

    \mathrm{argmin}(x) = \underset{i}{\arg\min}\; x_i.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([3.0, 1.0, 4.0, 1.0])
>>> lucid.argmin(x)
tensor(1, dtype=lucid.int64)""",
    "lerp": r"""Linearly interpolate between ``input`` and an endpoint with a weight.

Computes the affine combination

.. math::

    \text{out} \;=\; x + w \cdot (\text{end} - x)
    \;=\; (1 - w) \cdot x + w \cdot \text{end} ,

where :math:`w` is the interpolation weight.  ``weight`` may be a
scalar or a tensor broadcastable to ``input``.  The operands are floating
or complex; an imaginary part of ``weight`` needs complex ones or a complex
tensor weight.

Parameters
----------
input : Tensor
    Start point.

Returns
-------
Tensor
    Interpolated tensor of the broadcast shape.

Notes
-----
With ``w = 0`` the result equals ``input``; with ``w = 1`` it equals
``end``; out-of-range weights extrapolate beyond the endpoints.

The value takes one of two forms by the weight, as the reference does:
``input + w * (end - input)`` for ``|w| < 0.5`` and
``end - (end - input) * (1 - w)`` otherwise, so ``w = 1`` gives ``end``
exactly and an infinite operand gives what its form gives
(``lerp(0, inf, 0.5)`` is ``NaN``).  The gradient ignores the form:
``grad * (1 - w)`` for ``input``, ``grad * w`` for ``end`` and
``grad * (end - input)`` for ``w``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([0.0, 0.0, 0.0])
>>> b = lucid.tensor([1.0, 2.0, 4.0])
>>> lucid.lerp(a, b, 0.5)
tensor([0.5, 1., 2.])""",
    "diff": r"""Compute the ``n``-th order finite difference along an axis.

The first-order difference is :math:`y_i = x_{i+1} - x_i`; higher
orders apply the operation recursively.  Each application reduces
the size of the chosen axis by one.

Parameters
----------
input : Tensor
    Source tensor.

Returns
-------
Tensor
    Tensor with the differenced axis shorter by ``n`` elements.

Notes
-----
.. math::

    \Delta^n x[i] \;=\; \Delta^{n-1} x[i+1] \;-\; \Delta^{n-1} x[i] ,
    \qquad \Delta^0 x = x .

First-order differences are widely used as a discrete approximation
to the derivative on a unit-spaced grid.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 3.0, 6.0, 10.0])
>>> lucid.diff(x)
tensor([2., 3., 4.])""",
    "sum": r"""Sum of the elements, over the whole tensor or along given dimensions.

Parameters
----------
input : Tensor
    Input tensor.
dim : int or list of int, optional
    Dimension or dimensions to sum over.  ``None`` or an empty list sums
    every element.
keepdim : bool, optional
    Keep the summed dimensions with size 1.  Default ``False``.
dtype : lucid.dtype, optional
    Cast ``input`` to this dtype before summing; the result has it.  Without
    it a bool or integer tensor sums to ``int64``.

Returns
-------
Tensor
    The sum, on the device of ``input``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 2.0], [3.0, 4.0]])
>>> lucid.sum(x)
tensor(10.)
>>> lucid.sum(x, dim=0)
tensor([4., 6.])
>>> lucid.sum(x, dim=1, keepdim=True)
tensor([[3.],
        [7.]])""",
    "all": r"""Whether every element is true (non-zero).

Parameters
----------
input : Tensor
    Input tensor of any dtype.
dim : int or sequence of int, optional
    Dimension or dimensions to reduce.  ``None`` reduces every element.
keepdim : bool, optional
    Keep the reduced dimensions with size 1.  Default ``False``.

Returns
-------
Tensor
    Bool tensor; ``True`` over an empty set.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1, 1], [0, 1]])
>>> lucid.all(x)
tensor(False, dtype=lucid.bool)
>>> lucid.all(x, dim=1)
tensor([True, False], dtype=lucid.bool)""",
    "any": r"""Whether at least one element is true (non-zero).

Parameters
----------
input : Tensor
    Input tensor of any dtype.
dim : int or sequence of int, optional
    Dimension or dimensions to reduce.  ``None`` reduces every element.
keepdim : bool, optional
    Keep the reduced dimensions with size 1.  Default ``False``.

Returns
-------
Tensor
    Bool tensor; ``False`` over an empty set.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[0, 0], [0, 1]])
>>> lucid.any(x)
tensor(True, dtype=lucid.bool)
>>> lucid.any(x, dim=1)
tensor([False, True], dtype=lucid.bool)""",
    "cummax": r"""Running maximum along one dimension, with the positions.

Parameters
----------
input : Tensor
    Input tensor.
dim : int
    Dimension to scan.

Returns
-------
values : Tensor
    Maximum of the elements up to and including each position, of the shape
    of ``input``.
indices : Tensor
    ``int64`` position along ``dim`` where that maximum was found.

Examples
--------
>>> import lucid
>>> values, indices = lucid.cummax(lucid.tensor([1, 3, 2, 4]), dim=0)
>>> values
tensor([1, 3, 3, 4], dtype=lucid.int64)
>>> indices
tensor([0, 1, 1, 3], dtype=lucid.int64)""",
    "unique_consecutive": r"""Drop elements equal to the one before them.

Unlike :func:`lucid.unique`, the input is not sorted: a value that returns
after a different one is kept again.

Parameters
----------
input : Tensor
    Input tensor.
return_inverse : bool, optional
    Also return, for every input element, the index of its run in the
    output.  Default ``False``.
return_counts : bool, optional
    Also return the length of each run.  Default ``False``.
dim : int, optional
    Compare whole slices along this dimension.  ``None`` flattens ``input``
    first.

Returns
-------
Tensor or tuple of Tensor
    The first element of each run, followed by the inverse indices and the
    run lengths when asked for, both ``int64``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1, 1, 2, 2, 1])
>>> lucid.unique_consecutive(x)
tensor([1, 2, 1], dtype=lucid.int64)
>>> lucid.unique_consecutive(x, return_counts=True)[1]
tensor([2, 2, 1], dtype=lucid.int64)""",
}
# End of the text table, jscpd:ignore-end
