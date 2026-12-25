"""Documentation text of the comparisons, logical and bitwise ops."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "logical_and": r"""Element-wise logical AND.

Element-wise boolean operation. Non-boolean inputs are first reduced to their
truthiness (``False`` iff the value is exactly zero) before the operation is
applied. The output dtype is ``bool``.

Parameters
----------
input : Tensor
    Left operand (treated as boolean).
other : Tensor or scalar
    Right operand (treated as boolean). Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition (with :math:`\bar x` denoting boolean coercion):

.. math::

    \text{out}_i = \bar{x}_i \land \bar{y}_i

Logical operations are not differentiable; gradients are dropped. Equivalent to ``input.bool() & other.bool()``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([True, False, True])
>>> b = lucid.tensor([True, True, False])
>>> lucid.logical_and(a, b)
tensor([True, False, False], dtype=lucid.bool)""",
    "logical_or": r"""Element-wise logical OR.

Element-wise boolean operation. Non-boolean inputs are first reduced to their
truthiness (``False`` iff the value is exactly zero) before the operation is
applied. The output dtype is ``bool``.

Parameters
----------
input : Tensor
    Left operand (treated as boolean).
other : Tensor or scalar
    Right operand (treated as boolean). Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition (with :math:`\bar x` denoting boolean coercion):

.. math::

    \text{out}_i = \bar{x}_i \lor \bar{y}_i

Logical operations are not differentiable; gradients are dropped. Equivalent to ``input.bool() | other.bool()``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([True, False, True])
>>> b = lucid.tensor([True, True, False])
>>> lucid.logical_or(a, b)
tensor([True, True, True], dtype=lucid.bool)""",
    "logical_xor": r"""Element-wise logical exclusive-OR.

Element-wise boolean operation. Non-boolean inputs are first reduced to their
truthiness (``False`` iff the value is exactly zero) before the operation is
applied. The output dtype is ``bool``.

Parameters
----------
input : Tensor
    Left operand (treated as boolean).
other : Tensor or scalar
    Right operand (treated as boolean). Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition (with :math:`\bar x` denoting boolean coercion):

.. math::

    \text{out}_i = \bar{x}_i \oplus \bar{y}_i

Logical operations are not differentiable; gradients are dropped. Equivalent to ``input.bool() ^ other.bool()``.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([True, False, True])
>>> b = lucid.tensor([True, True, False])
>>> lucid.logical_xor(a, b)
tensor([False, True, True], dtype=lucid.bool)""",
    "logical_not": r"""Element-wise logical NOT.

Returns a boolean tensor that is ``True`` where ``input`` is falsy (numerically
zero or boolean ``False``) and ``False`` otherwise.

Parameters
----------
input : Tensor
    Input tensor; values are interpreted as booleans (zero → ``False``,
    non-zero → ``True``).

Returns
-------
Tensor
    Boolean tensor with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \neg \bar{x}_i

Not differentiable; gradients are dropped.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([True, False, True])
>>> lucid.logical_not(x)
tensor([False, True, False], dtype=lucid.bool)""",
    "eq": r"""Element-wise equality predicate.

Element-wise comparison with broadcasting; the result is a boolean tensor that
is ``True`` where ``input`` equals ``other`` and ``False`` elsewhere. Python
scalars on either side are promoted to a matching tensor before the comparison.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (\text{input}_i = \text{other}_i)

Floating-point comparison is exact bit-pattern equality / strict ordering;
NaN entries are never equal to anything and produce ``False`` for ordering
predicates. For tolerance-based comparison use :func:`isclose`. Comparison
operations are not differentiable; gradients passed to them are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([1.0, 5.0, 2.0])
>>> lucid.eq(a, b)
tensor([True, False, False], dtype=lucid.bool)""",
    "ne": r"""Element-wise inequality predicate.

Element-wise comparison with broadcasting; the result is a boolean tensor that
is ``True`` where ``input`` does not equal ``other`` and ``False`` elsewhere. Python
scalars on either side are promoted to a matching tensor before the comparison.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (\text{input}_i \ne \text{other}_i)

Floating-point comparison is exact bit-pattern equality / strict ordering;
NaN entries are never equal to anything and produce ``False`` for ordering
predicates. For tolerance-based comparison use :func:`isclose`. Comparison
operations are not differentiable; gradients passed to them are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([1.0, 5.0, 2.0])
>>> lucid.ne(a, b)
tensor([False, True, True], dtype=lucid.bool)""",
    "lt": r"""Element-wise strict less-than predicate.

Element-wise comparison with broadcasting; the result is a boolean tensor that
is ``True`` where ``input`` is less than ``other`` and ``False`` elsewhere. Python
scalars on either side are promoted to a matching tensor before the comparison.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (\text{input}_i < \text{other}_i)

Floating-point comparison is exact bit-pattern equality / strict ordering;
NaN entries are never equal to anything and produce ``False`` for ordering
predicates. For tolerance-based comparison use :func:`isclose`. Comparison
operations are not differentiable; gradients passed to them are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([1.0, 5.0, 2.0])
>>> lucid.lt(a, b)
tensor([False, True, False], dtype=lucid.bool)""",
    "le": r"""Element-wise less-than-or-equal predicate.

Element-wise comparison with broadcasting; the result is a boolean tensor that
is ``True`` where ``input`` is less than or equal to ``other`` and ``False`` elsewhere. Python
scalars on either side are promoted to a matching tensor before the comparison.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (\text{input}_i \le \text{other}_i)

Floating-point comparison is exact bit-pattern equality / strict ordering;
NaN entries are never equal to anything and produce ``False`` for ordering
predicates. For tolerance-based comparison use :func:`isclose`. Comparison
operations are not differentiable; gradients passed to them are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([1.0, 5.0, 2.0])
>>> lucid.le(a, b)
tensor([True, True, False], dtype=lucid.bool)""",
    "gt": r"""Element-wise strict greater-than predicate.

Element-wise comparison with broadcasting; the result is a boolean tensor that
is ``True`` where ``input`` is greater than ``other`` and ``False`` elsewhere. Python
scalars on either side are promoted to a matching tensor before the comparison.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (\text{input}_i > \text{other}_i)

Floating-point comparison is exact bit-pattern equality / strict ordering;
NaN entries are never equal to anything and produce ``False`` for ordering
predicates. For tolerance-based comparison use :func:`isclose`. Comparison
operations are not differentiable; gradients passed to them are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([1.0, 5.0, 2.0])
>>> lucid.gt(a, b)
tensor([False, False, True], dtype=lucid.bool)""",
    "ge": r"""Element-wise greater-than-or-equal predicate.

Element-wise comparison with broadcasting; the result is a boolean tensor that
is ``True`` where ``input`` is greater than or equal to ``other`` and ``False`` elsewhere. Python
scalars on either side are promoted to a matching tensor before the comparison.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor or scalar
    Right operand. Broadcasts against ``input``.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (\text{input}_i \ge \text{other}_i)

Floating-point comparison is exact bit-pattern equality / strict ordering;
NaN entries are never equal to anything and produce ``False`` for ordering
predicates. For tolerance-based comparison use :func:`isclose`. Comparison
operations are not differentiable; gradients passed to them are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0, 3.0])
>>> b = lucid.tensor([1.0, 5.0, 2.0])
>>> lucid.ge(a, b)
tensor([True, False, True], dtype=lucid.bool)""",
    "bitwise_not": r"""Element-wise bitwise NOT.

Inverts every bit of each integer entry. For boolean tensors this reduces to
logical negation (:func:`logical_not`).

Parameters
----------
input : Tensor
    Input tensor. Must have integer or boolean dtype.

Returns
-------
Tensor
    Tensor with the same shape and dtype as ``input``, with every bit flipped.

Notes
-----
For a signed two's-complement integer ``x`` of width :math:`W` bits:

.. math::

    \text{out}_i = \,\sim x_i = -x_i - 1 \pmod{2^{W}}

Not differentiable; gradients are dropped.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([0, 1, -1], dtype=lucid.int32)
>>> lucid.bitwise_not(x)
tensor([-1, -2, 0], dtype=lucid.int32)""",
    "bitwise_and": r"""Element-wise bitwise AND.

Element-wise bitwise operation on integer (or boolean) operands. For boolean
inputs this reduces to the corresponding logical operation. Floating-point
inputs are not supported and will raise.

Parameters
----------
input : Tensor
    Left operand. Must have integer or boolean dtype.
other : Tensor or scalar
    Right operand. Must have integer or boolean dtype. Broadcasts against ``input``.

Returns
-------
Tensor
    Tensor with shape ``broadcast(input.shape, other.shape)`` and dtype given
    by the usual integer type-promotion rules.

Notes
-----
Bit-level definition (for each bit position ``k`` of every element):

.. math::

    \text{out}_i[k] = \text{input}_i[k] \land \text{other}_i[k]

For boolean tensors this is the same as :func:`logical_and`. Bitwise operations are not differentiable; gradients are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([0b1100, 0b1010], dtype=lucid.int32)
>>> b = lucid.tensor([0b1010, 0b0110], dtype=lucid.int32)
>>> lucid.bitwise_and(a, b)
tensor([8, 2], dtype=lucid.int32)""",
    "bitwise_or": r"""Element-wise bitwise OR.

Element-wise bitwise operation on integer (or boolean) operands. For boolean
inputs this reduces to the corresponding logical operation. Floating-point
inputs are not supported and will raise.

Parameters
----------
input : Tensor
    Left operand. Must have integer or boolean dtype.
other : Tensor or scalar
    Right operand. Must have integer or boolean dtype. Broadcasts against ``input``.

Returns
-------
Tensor
    Tensor with shape ``broadcast(input.shape, other.shape)`` and dtype given
    by the usual integer type-promotion rules.

Notes
-----
Bit-level definition (for each bit position ``k`` of every element):

.. math::

    \text{out}_i[k] = \text{input}_i[k] \lor \text{other}_i[k]

For boolean tensors this is the same as :func:`logical_or`. Bitwise operations are not differentiable; gradients are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([0b1100, 0b1010], dtype=lucid.int32)
>>> b = lucid.tensor([0b1010, 0b0110], dtype=lucid.int32)
>>> lucid.bitwise_or(a, b)
tensor([14, 14], dtype=lucid.int32)""",
    "bitwise_xor": r"""Element-wise bitwise XOR.

Element-wise bitwise operation on integer (or boolean) operands. For boolean
inputs this reduces to the corresponding logical operation. Floating-point
inputs are not supported and will raise.

Parameters
----------
input : Tensor
    Left operand. Must have integer or boolean dtype.
other : Tensor or scalar
    Right operand. Must have integer or boolean dtype. Broadcasts against ``input``.

Returns
-------
Tensor
    Tensor with shape ``broadcast(input.shape, other.shape)`` and dtype given
    by the usual integer type-promotion rules.

Notes
-----
Bit-level definition (for each bit position ``k`` of every element):

.. math::

    \text{out}_i[k] = \text{input}_i[k] \oplus \text{other}_i[k]

For boolean tensors this is the same as :func:`logical_xor`. Bitwise operations are not differentiable; gradients are dropped.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([0b1100, 0b1010], dtype=lucid.int32)
>>> b = lucid.tensor([0b1010, 0b0110], dtype=lucid.int32)
>>> lucid.bitwise_xor(a, b)
tensor([6, 12], dtype=lucid.int32)""",
    "bitwise_left_shift": r"""Element-wise bitwise left shift.

Shifts the bits of ``input`` to the left by ``other`` positions, filling
vacated low-order bits with zero. Equivalent to integer multiplication by
:math:`2^{\text{other}}` modulo the dtype width.

Parameters
----------
input : Tensor
    Left operand. Must have integer dtype.
other : Tensor or scalar
    Number of positions to shift. Must be a non-negative integer; shifting by
    more than the bit-width of ``input`` is undefined and clamped or wrapped
    depending on the underlying integer dtype.

Returns
-------
Tensor
    Shifted tensor with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition (modulo the dtype's bit width :math:`W`):

.. math::

    \text{out}_i = (\text{input}_i \cdot 2^{\text{other}_i}) \bmod 2^{W}

High-order bits are lost on overflow.  Not differentiable.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1, 2, 4], dtype=lucid.int32)
>>> lucid.bitwise_left_shift(a, 2)
tensor([4, 8, 16], dtype=lucid.int32)""",
    "bitwise_right_shift": r"""Element-wise bitwise right shift.

Shifts the bits of ``input`` to the right by ``other`` positions. For signed
integer dtypes the shift is arithmetic (sign-extending); for unsigned dtypes
it is logical (zero-filling).

Parameters
----------
input : Tensor
    Left operand. Must have integer dtype.
other : Tensor or scalar
    Number of positions to shift. Must be a non-negative integer.

Returns
-------
Tensor
    Shifted tensor with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition (signed, with floor division):

.. math::

    \text{out}_i = \lfloor \text{input}_i / 2^{\text{other}_i} \rfloor

Shifting by an amount greater than or equal to the dtype's bit width is
undefined behaviour and should be avoided.  Not differentiable.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([8, 16, 32], dtype=lucid.int32)
>>> lucid.bitwise_right_shift(a, 2)
tensor([2, 4, 8], dtype=lucid.int32)""",
    "isclose": r"""Element-wise approximate equality with absolute and relative tolerance.

Returns a boolean tensor that is ``True`` where the two operands are equal up
to a combined absolute / relative tolerance. Useful for comparing
floating-point results where bit-exact equality is too strict.

Parameters
----------
input : Tensor
    Left operand.
other : Tensor
    Right operand. Broadcasts against ``input``.
rtol : float, optional
    Relative tolerance.
atol : float, optional
    Absolute tolerance.
equal_nan : bool, optional
    If ``True``, two NaN entries compare equal.

Returns
-------
Tensor
    Boolean tensor (dtype ``bool``) with shape ``broadcast(input.shape, other.shape)``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \bigl( |x_i - y_i| \le \text{atol} + \text{rtol} \cdot |y_i| \bigr)

When ``equal_nan`` is ``True`` positions where both operands are NaN are
additionally marked ``True``. Not differentiable.

Examples
--------
>>> import lucid
>>> a = lucid.tensor([1.0, 2.0])
>>> b = lucid.tensor([1.0 + 1e-9, 2.5])
>>> lucid.isclose(a, b, rtol=1e-5, atol=1e-8)
tensor([True, False], dtype=lucid.bool)""",
}
# End of the text table, jscpd:ignore-end
