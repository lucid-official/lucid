"""Documentation text of the element-wise arithmetic and matrix products."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "add": r"""Element-wise addition with broadcasting and dtype promotion.

Computes ``input + other`` element-wise. Scalars are promoted to a tensor of matching dtype; tensors with different shapes are broadcast following the standard rules. Mixed-dtype operands are promoted to their common type prior to the operation.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i + \text{other}_i

Autograd: gradient flows back to both operands as the identity (:math:`\partial \text{out}/\partial \text{input} = 1`, :math:`\partial \text{out}/\partial \text{other} = 1`), with broadcasted dimensions summed.

Complex operands are added one component at a time, so an infinite component leaves the
other one as it is: ``(inf+0j) + (1+0j)`` is ``inf+0j``.  The reference framework multiplies
``other`` by ``alpha`` as a complex number first, which gives NaN in the other component
when ``other`` is infinite.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.add(a, b)
tensor([5., 7., 9.])""",
    "sub": r"""Element-wise subtraction with broadcasting and dtype promotion.

Computes ``input - other`` element-wise. Broadcasting and dtype promotion follow the standard rules.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i - \text{other}_i

Autograd: :math:`\partial \text{out}/\partial \text{input} = 1`, :math:`\partial \text{out}/\partial \text{other} = -1`.

Complex operands are subtracted one component at a time; at an infinite ``other`` the
reference framework gives NaN in the other component, as for :func:`lucid.add`.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.sub(a, b)
tensor([-3., -3., -3.])""",
    "mul": r"""Element-wise multiplication (Hadamard product) with broadcasting.

Computes ``input * other`` element-wise. For matrix multiplication see :func:`matmul` / :func:`mm`.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i \cdot \text{other}_i

Autograd: :math:`\partial \text{out}/\partial \text{input} = \text{other}`, :math:`\partial \text{out}/\partial \text{other} = \text{input}`.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.mul(a, b)
tensor([4., 10., 18.])""",
    "div": r"""Element-wise division with broadcasting and dtype promotion, rounded as asked.

Computes ``input / other`` element-wise.  With ``rounding_mode=None`` (true division) integer operands are promoted to a floating-point dtype, and division by zero produces ``+/-inf`` or ``NaN`` according to IEEE 754.  ``rounding_mode="trunc"`` rounds the quotient toward zero and ``"floor"`` toward negative infinity (:func:`lucid.floor_divide`); both keep an integer dtype for integer operands.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.
rounding_mode : {None, "trunc", "floor"}, optional
    How the quotient is rounded.  Default ``None``: not at all.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Raises
------
RuntimeError
    An integer zero divisor with a ``rounding_mode``, on the CPU.  Metal
    gives -1 there without a device sync.
NotImplementedError
    A bool or complex operand with a ``rounding_mode``.
lucid._C.engine.InvalidArgument
    Any other ``rounding_mode``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \frac{\text{input}_i}{\text{other}_i}, \quad
    \operatorname{trunc}\left(\frac{\text{input}_i}{\text{other}_i}\right), \quad
    \left\lfloor \frac{\text{input}_i}{\text{other}_i} \right\rfloor

for ``None``, ``"trunc"`` and ``"floor"``.  ``"floor"`` is the exact floor of the real quotient; ``"trunc"`` truncates the rounded float quotient, so ``1.0 / 0.1`` truncates to ``10`` while it floors to ``9``, as in the reference.  An integer quotient is exact in both modes.

Autograd: :math:`\partial \text{out}/\partial \text{input} = 1/\text{other}`, :math:`\partial \text{out}/\partial \text{other} = -\text{input}/\text{other}^{2}`; a rounded quotient has a zero gradient.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.div(a, b)
tensor([0.25, 0.4, 0.5])
>>> lucid.div(lucid.tensor([7, -7]), 2, rounding_mode="trunc")
tensor([3, -3], dtype=lucid.int64)
>>> lucid.div(lucid.tensor([7, -7]), 2, rounding_mode="floor")
tensor([3, -4], dtype=lucid.int64)""",
    "maximum": r"""Element-wise maximum with broadcasting.

Returns the larger of the two operands at each position. NaN propagates: if either entry is NaN the result is NaN.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \max(\text{input}_i, \text{other}_i)

Gradient flows to whichever operand achieves the maximum; ties are split arbitrarily.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.maximum(a, b)
tensor([4., 5., 6.])""",
    "minimum": r"""Element-wise minimum with broadcasting.

Returns the smaller of the two operands at each position. NaN propagates: if either entry is NaN the result is NaN.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \min(\text{input}_i, \text{other}_i)

Gradient flows to whichever operand achieves the minimum; ties are split arbitrarily.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.minimum(a, b)
tensor([1., 2., 3.])""",
    "matmul": r"""Matrix product with full broadcasting semantics.

Implements general matrix multiplication following the standard broadcasting
rules:

* If both inputs are 1-D, the result is the scalar dot product.
* If both inputs are 2-D, the result is the standard matrix product.
* If either input is 1-D it is temporarily promoted to 2-D by prepending /
  appending a length-1 axis; the inserted axis is removed from the output.
* If either input has more than two dimensions, the leading batch dimensions
  are broadcast against each other and matmul is performed on the trailing
  two axes.

Parameters
----------
input : Tensor
    Left operand. Shape ``(..., n, k)`` or ``(k,)``.
other : Tensor or scalar
    Right operand. Shape ``(..., k, m)`` or ``(k,)``. Must be contraction-compatible
    with ``input``.

Returns
-------
Tensor
    Matrix product with shape ``broadcast(batch_input, batch_other) + (n, m)``
    after removing any axes inserted during 1-D promotion.

Notes
-----
Mathematical definition for 2-D operands of shapes ``(n, k)`` and ``(k, m)``:

.. math::

    \mathbf{C}_{ij} = \sum_{r=1}^{k} \mathbf{A}_{ir}\,\mathbf{B}_{rj}

Autograd: :math:`\partial L / \partial A = (\partial L / \partial C) B^{\top}`,
:math:`\partial L / \partial B = A^{\top} (\partial L / \partial C)`, with batch
dimensions handled via broadcasting and reduction.

Complex operands that meet an infinity or a NaN have no single value across the
two devices: the CPU's BLAS takes kernels that depend on the shape, and Metal
takes the form that is fastest for the shape.  Metal's is three real products
(another formula when the result is a vector), except for a batch of at least 32
products of matrices with no side above 32 (and no side of the result 1), and
for matrices whose sides are all 768 or more; those two are the textbook sum
of four products, which is what the CPU gives for most matrix shapes.
``[[1, inf]] @ [[1], [2]]`` is ``inf+nanj`` on Metal; on the CPU its real part is
``inf`` or ``nan``, depending on the version of macOS.  A program compiled for Metal
takes the form that eager takes.

On Metal, sides of 768 or more take about 2.5 times less time than three
products and about twice the working memory.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([[1.0, 2.0], [3.0, 4.0]])
>>> b = lucid.tensor([[5.0, 6.0], [7.0, 8.0]])
>>> lucid.matmul(a, b)
tensor([[19., 22.], [43., 50.]])""",
    "atan2": r"""Element-wise quadrant-aware inverse tangent.

Computes :math:`\arctan(y / x)` while using the signs of ``y`` and ``x`` to
pick the correct quadrant, returning a result in :math:`(-\pi, \pi]`. Unlike
:func:`arctan`, this handles all four quadrants of the plane and the special
cases at the axes.

Parameters
----------
other : Tensor or scalar
    The ``x`` (denominator) coordinate.
input : Tensor
    The ``y`` (numerator) coordinate. Broadcasts against ``other``.

Returns
-------
Tensor
    Angles in radians in the range :math:`(-\pi, \pi]`, with shape
    ``broadcast(input.shape, other.shape)``.

Notes
-----
Definition by cases:

.. math::

    \mathrm{atan2}(y, x) = \begin{cases}
        \arctan(y/x) & x > 0 \\
        \arctan(y/x) + \pi & x < 0,\, y \ge 0 \\
        \arctan(y/x) - \pi & x < 0,\, y < 0 \\
        +\pi/2 & x = 0,\, y > 0 \\
        -\pi/2 & x = 0,\, y < 0
    \end{cases}

Useful for polar / spherical coordinate conversions. The argument order is the
mathematical convention ``atan2(y, x)``.

Examples
--------
>>> import lucid
>>> y = lucid.tensor([1.0, -1.0])
>>> x = lucid.tensor([1.0, -1.0])
>>> lucid.atan2(y, x)
tensor([0.7854, -2.356])""",
    "fmod": r"""Element-wise C-style floating-point remainder.

Returns ``input - n * other`` where ``n`` is the result of truncating ``input / other`` toward zero. The sign of the result matches the sign of ``input`` (C / FORTRAN convention), in contrast to :func:`remainder` which follows Python semantics.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i - \text{other}_i \cdot \mathrm{trunc}(\text{input}_i / \text{other}_i)

Useful for matching the behaviour of ``fmod`` from ``<math.h>``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.fmod(a, b)
tensor([1., 2., 3.])""",
    "remainder": r"""Element-wise Python-style modulo.

Returns ``input - n * other`` where ``n`` is the result of flooring ``input / other``. The sign of the result matches the sign of ``other`` (Python convention), in contrast to :func:`fmod`.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i - \text{other}_i \cdot \lfloor \text{input}_i / \text{other}_i \rfloor

Equivalent to the Python ``%`` operator on floats.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.remainder(a, b)
tensor([1., 2., 3.])""",
    "hypot": r"""Element-wise Euclidean norm of two operands, computed in a numerically stable way.

Returns :math:`\sqrt{x^2 + y^2}` while avoiding intermediate overflow / underflow when one operand is much larger than the other.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \sqrt{\text{input}_i^{2} + \text{other}_i^{2}}

Equivalent to ``sqrt(input**2 + other**2)`` but with better numerical properties at the dtype extremes.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.hypot(a, b)
tensor([4.123, 5.385, 6.708])""",
    "logaddexp": r"""Element-wise log-sum-exp of two operands.

Computes :math:`\log(e^{x} + e^{y})` using the log-sum-exp trick to avoid overflow when ``x`` or ``y`` is large.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \log(e^{\text{input}_i} + e^{\text{other}_i}) = \max(x, y) + \log(1 + e^{-|x - y|})

Widely used in probabilistic models for marginalizing in log-space.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.logaddexp(a, b)
tensor([4.049, 5.049, 6.049])""",
    "nextafter": r"""Element-wise IEEE 754 next representable floating-point value.

Returns the next floating-point value after ``input`` in the direction of ``other``. When ``input == other`` the result is exactly ``other``.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \mathrm{nextafter}(\text{input}_i, \text{other}_i)

Useful for tight numerical tolerances and stepping along the float lattice.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.nextafter(a, b)
tensor([1., 2., 3.])""",
    "mm": r"""Strict 2-D matrix multiplication.

Computes the product of two 2-D tensors of shapes ``(n, k)`` and ``(k, m)``. No
broadcasting is performed; both operands must be exactly 2-D. For broadcasting
or batched semantics use :func:`matmul` / :func:`bmm`.

Parameters
----------
input : Tensor
    Left matrix of shape ``(n, k)``.
mat2 : Tensor or scalar
    Right matrix of shape ``(k, m)``. The inner dimension must match
    ``input``.

Returns
-------
Tensor
    Matrix product of shape ``(n, m)``.

Notes
-----
Mathematical definition:

.. math::

    \mathbf{C}_{ij} = \sum_{r=1}^{k} \mathbf{A}_{ir}\,\mathbf{B}_{rj}

Autograd mirrors :func:`matmul` but without any batch handling. Use this
function when the rank assumption can be guaranteed for clearer error messages
and slightly leaner dispatch.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([[1.0, 2.0]])
>>> b = lucid.tensor([[3.0], [4.0]])
>>> lucid.mm(a, b)
tensor([[11.]])""",
    "bmm": r"""Batched matrix multiplication.

Computes a matmul over a single explicit batch dimension. Both inputs must be
3-D with matching leading batch size: shapes ``(B, n, k)`` and ``(B, k, m)``.
No broadcasting is performed on the batch axis; use :func:`matmul` for full
broadcasting semantics.

Parameters
----------
input : Tensor
    Left operand of shape ``(B, n, k)``.
mat2 : Tensor or scalar
    Right operand of shape ``(B, k, m)``.

Returns
-------
Tensor
    Stack of ``B`` matrix products with shape ``(B, n, m)``.

Notes
-----
Mathematical definition for each batch index ``b``:

.. math::

    \mathbf{C}_{b,ij} = \sum_{r=1}^{k} \mathbf{A}_{b,ir}\,\mathbf{B}_{b,rj}

Autograd handles each batch independently. Common in attention layers where
the batch axis carries heads / sequences.

Examples
--------
>>> import lucid
>>> a = lucid.zeros((4, 3, 5))
>>> b = lucid.zeros((4, 5, 2))
>>> lucid.bmm(a, b).shape
(4, 3, 2)""",
    "kron": r"""Kronecker product of two tensors.

Computes the Kronecker (tensor) product :math:`A \otimes B`. For 2-D inputs of shapes ``(m, n)`` and ``(p, q)`` the result has shape ``(m * p, n * q)``; for higher-rank inputs each pair of axes is multiplied in turn.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input`` following the standard
    broadcasting rules; Python scalars are promoted to a tensor of matching
    dtype.

Returns
-------
Tensor
    Element-wise result with shape ``broadcast(input.shape, other.shape)`` and
    dtype determined by the usual type-promotion rules.

Notes
-----
Mathematical definition:

.. math::

    (\mathbf{A} \otimes \mathbf{B})_{ip + r,\,jq + s} = \mathbf{A}_{ij}\,\mathbf{B}_{rs}

The Kronecker product is bilinear and associative but not commutative.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([4.0, 5.0, 6.0])
>>> lucid.kron(a, b)
tensor([4., 5., 6., 8., 10., 12., 12., 15., 18.])""",
    "true_divide": r"""Element-wise true (floating-point) division.

Equivalent to :func:`divide`; named ``true_divide`` for parity with
NumPy / reference-framework spellings that distinguish it from
integer-flavored ``floor_divide``.

Parameters
----------
input : Tensor
    Numerator.
other : Tensor | Scalar
    Denominator.

Returns
-------
Tensor
    Element-wise quotient in a floating-point dtype.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \frac{a_i}{b_i}

Even for integer inputs, the output dtype is a floating type — this is
the defining property that separates ``true_divide`` from
``floor_divide``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([7, 8], dtype=lucid.int32)
>>> lucid.true_divide(a, 2)
tensor([3.5, 4.])""",
    "tensordot": r"""Generalized tensor contraction over arbitrary axes.

Contracts ``a`` and ``b`` along the axes specified by ``dims``, generalizing
matrix multiplication to higher-rank tensors. ``dims`` may be:

* an ``int`` ``N`` — contract the last ``N`` axes of ``a`` with the first
  ``N`` axes of ``b``;
* a pair of axis lists ``[[a_axes], [b_axes]]`` — contract the listed axes of
  ``a`` against the listed axes of ``b`` pairwise.

Parameters
----------
a : Tensor
    First operand.
b : Tensor
    Second operand.
dims : int or list of list of int, optional
    Specification of which axes to contract. Default is ``2``.

Returns
-------
Tensor
    Contracted result whose remaining axes are the un-contracted axes of ``a``
    followed by those of ``b``.

Raises
------
lucid._C.engine.InvalidArgument
    If an integer ``dims`` lies outside ``[0, min(a.ndim, b.ndim)]``, checked
    before any axis list is built.
lucid._C.engine.IndexError
    If an axis in a list is outside its operand's rank.

Notes
-----
Mathematical definition for axis lists :math:`I_a, I_b`:

.. math::

    \text{out}_{\bar I_a,\, \bar I_b} = \sum_{I_a = I_b} a_{\dots}\, b_{\dots}

where :math:`\bar I` denotes the axes not contracted. Equivalent to a suitable
permutation followed by :func:`matmul` and a reshape.

Examples
--------
>>> import lucid
>>> a = lucid.zeros((3, 4, 5))
>>> b = lucid.zeros((4, 5, 2))
>>> lucid.tensordot(a, b, dims=2).shape
(3, 2)""",
    "pow": r"""Raise ``input`` to the power ``exponent``, element-wise.

Parameters
----------
input : Tensor or number
    Base.
exponent : Tensor or number
    Exponent.  The two broadcast together.

Returns
-------
Tensor
    Element-wise power.  Two integer operands give an integer result.

Raises
------
RuntimeError
    If an integer is raised to a negative integer power.

Examples
--------
>>> import lucid
>>> lucid.pow(lucid.tensor([1.0, 2.0, 3.0]), 2)
tensor([1., 4., 9.])
>>> lucid.pow(2.0, lucid.tensor([1.0, 3.0]))
tensor([2., 8.])""",
    "floor_divide": r"""Divide and round the quotient toward negative infinity.

Equal to ``lucid.div(input, other, rounding_mode="floor")``.

Parameters
----------
input : Tensor or number
    Numerator.
other : Tensor or number
    Denominator.  The two broadcast together.

Returns
-------
Tensor
    Floored quotient; two integer operands give an integer result.

Raises
------
RuntimeError
    On the CPU, if an integer is divided by zero.

Examples
--------
>>> import lucid
>>> lucid.floor_divide(lucid.tensor([7, -7]), 2)
tensor([3, -4], dtype=lucid.int64)""",
}
# End of the text table, jscpd:ignore-end
