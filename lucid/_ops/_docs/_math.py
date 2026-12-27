"""Documentation text of the element-wise unary ops."""

# Prose, exempt from clone detection (see the package), jscpd:ignore-start
TEXTS: dict[str, str] = {
    "neg": r"""Element-wise negation.

Returns the additive inverse of ``input``. Equivalent to ``-input``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = -\text{input}_i

Gradient: :math:`\partial \text{out}/\partial \text{input} = -1`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.neg(x)
tensor([-1., -2., -3.])""",
    "sign": r"""Element-wise sign function.

Returns ``-1`` for negative entries, ``0`` for zero, and ``+1`` for positive entries.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \mathrm{sgn}(\text{input}_i) = \begin{cases} -1 & x_i < 0 \\ 0 & x_i = 0 \\ +1 & x_i > 0 \end{cases}

Gradient is zero almost everywhere (treated as zero in autograd).

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.sign(x)
tensor([1., 1., 1.])""",
    "exp": r"""Element-wise natural exponential.

Computes the natural exponential function for each entry of ``input``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = e^{\text{input}_i}

Gradient: :math:`\partial \text{out}/\partial \text{input} = e^{x}`. May overflow to ``+inf`` for large inputs.

On Metal, a subnormal imaginary part of a ``complex64`` input (below about
``1.2e-38``) is read as zero, which shows where the exponential is large:
``exp(100 + 1e-40j)`` is ``inf + 0j``, where the CPU gives ``inf + inf j``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.exp(x)
tensor([2.718, 7.389, 20.09])""",
    "log": r"""Element-wise natural logarithm.

Computes :math:`\ln(x)` for each entry. The input must be strictly positive; non-positive entries yield ``-inf`` or ``NaN``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \ln(\text{input}_i), \quad \text{input}_i > 0

Gradient: :math:`\partial \text{out}/\partial \text{input} = 1/x`.

Metal reads a subnormal float32 (a magnitude below about ``1.2e-38``) as zero,
so the real logarithm of one is ``-inf`` there.  ``log``, ``log2`` and ``log10``
of a ``complex64`` input read subnormal parts as the CPU does: ``log(1e-45 + 0j)``
is ``-103.28 + 0j`` on both devices, though ``log(1e-45)`` is ``-inf`` on Metal.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.log(x)
tensor([0., 0.6931, 1.099])""",
    "log2": r"""Element-wise base-2 logarithm.

Computes :math:`\log_2(x)` for each entry. The input must be strictly positive.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \log_2(\text{input}_i)

Gradient: :math:`1 / (x \ln 2)`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.log2(x)
tensor([0., 1., 1.585])""",
    "sqrt": r"""Element-wise square root.

Computes the non-negative square root of each entry. Negative inputs produce ``NaN``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \sqrt{\text{input}_i}, \quad \text{input}_i \ge 0

Gradient: :math:`1 / (2 \sqrt{x})`. Diverges at ``x = 0``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.sqrt(x)
tensor([1., 1.414, 1.732])""",
    "square": r"""Element-wise square.

Computes :math:`x^2` for each entry. Equivalent to ``input * input`` but typically evaluated in a single kernel.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i^{\,2}

Gradient: :math:`2x`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.square(x)
tensor([1., 4., 9.])""",
    "reciprocal": r"""Element-wise multiplicative inverse.

Computes :math:`1/x` for each entry. Division by zero produces ``+/-inf``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \frac{1}{\text{input}_i}

Gradient: :math:`-1 / x^{2}`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.reciprocal(x)
tensor([1., 0.5, 0.3333])""",
    "floor": r"""Element-wise floor (round toward :math:`-\infty`).

Returns the greatest integer-valued float less than or equal to each entry.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \lfloor \text{input}_i \rfloor

Gradient is zero almost everywhere and treated as zero in autograd.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.floor(x)
tensor([1., 2., 3.])""",
    "ceil": r"""Element-wise ceiling (round toward :math:`+\infty`).

Returns the least integer-valued float greater than or equal to each entry.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \lceil \text{input}_i \rceil

Gradient is zero almost everywhere and treated as zero in autograd.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.ceil(x)
tensor([1., 2., 3.])""",
    "sin": r"""Element-wise sine (input in radians).

Computes the sine of each entry treating the input as an angle in radians.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \sin(\text{input}_i)

Gradient: :math:`\cos(x)`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.sin(x)
tensor([0.8415, 0.9093, 0.1411])""",
    "cos": r"""Element-wise cosine (input in radians).

Computes the cosine of each entry treating the input as an angle in radians.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \cos(\text{input}_i)

Gradient: :math:`-\sin(x)`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.cos(x)
tensor([0.5403, -0.4161, -0.99])""",
    "tan": r"""Element-wise tangent (input in radians).

Computes :math:`\tan(x)`. Diverges at odd multiples of :math:`\pi/2`.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \tan(\text{input}_i)

Gradient: :math:`1 / \cos^{2}(x) = 1 + \tan^{2}(x)`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.tan(x)
tensor([1.557, -2.185, -0.1425])""",
    "arcsin": r"""Element-wise inverse sine in radians.

Computes :math:`\arcsin(x)` for entries in :math:`[-1, 1]`; out-of-domain values yield ``NaN``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \arcsin(\text{input}_i), \quad \text{input}_i \in [-1, 1]

Result lies in :math:`[-\pi/2, \pi/2]`. Gradient: :math:`1 / \sqrt{1 - x^{2}}`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-1.0, 0.0, 0.5])
>>> lucid.arcsin(x)
tensor([-1.571, 0., 0.5236])""",
    "arccos": r"""Element-wise inverse cosine in radians.

Computes :math:`\arccos(x)` for entries in :math:`[-1, 1]`; out-of-domain values yield ``NaN``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \arccos(\text{input}_i), \quad \text{input}_i \in [-1, 1]

Result lies in :math:`[0, \pi]`. Gradient: :math:`-1 / \sqrt{1 - x^{2}}`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-1.0, 0.0, 0.5])
>>> lucid.arccos(x)
tensor([3.142, 1.571, 1.047])""",
    "arctan": r"""Element-wise inverse tangent in radians.

Computes :math:`\arctan(x)`. Always returns a value in :math:`(-\pi/2, \pi/2)`.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \arctan(\text{input}_i)

Gradient: :math:`1 / (1 + x^{2})`. For two-argument quadrant-aware arctan, use :func:`atan2`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.arctan(x)
tensor([0.7854, 1.107, 1.249])""",
    "sinh": r"""Element-wise hyperbolic sine.

Computes :math:`\sinh(x) = (e^{x} - e^{-x}) / 2` for each entry.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \sinh(x_i) = \frac{e^{x_i} - e^{-x_i}}{2}

Gradient: :math:`\cosh(x)`. May overflow for large ``|x|``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.sinh(x)
tensor([1.175, 3.627, 10.02])""",
    "cosh": r"""Element-wise hyperbolic cosine.

Computes :math:`\cosh(x) = (e^{x} + e^{-x}) / 2` for each entry. Always :math:`\ge 1`.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \cosh(x_i) = \frac{e^{x_i} + e^{-x_i}}{2}

Gradient: :math:`\sinh(x)`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.cosh(x)
tensor([1.543, 3.762, 10.07])""",
    "tanh": r"""Element-wise hyperbolic tangent.

Saturating activation mapping the real line into :math:`(-1, 1)`.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \tanh(x_i) = \frac{e^{x_i} - e^{-x_i}}{e^{x_i} + e^{-x_i}}

Gradient: :math:`1 - \tanh^{2}(x)`. Common activation in RNNs.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.tanh(x)
tensor([0.7616, 0.964, 0.9951])""",
    "relu": r"""Element-wise rectified linear unit.

Returns the positive part of each entry, zeroing out negatives.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \max(0, \text{input}_i)

Sub-gradient at :math:`x = 0` is conventionally taken as zero. Standard activation in CNNs / MLPs.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.relu(x)
tensor([1., 2., 3.])""",
    "sigmoid": r"""Element-wise logistic sigmoid.

Squashes the real line into :math:`(0, 1)`. Often used for binary classification heads.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \sigma(x_i) = \frac{1}{1 + e^{-x_i}}

Gradient: :math:`\sigma(x)(1 - \sigma(x))`. Numerically stable for large negative ``x`` via the engine implementation.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.sigmoid(x)
tensor([0.7311, 0.8808, 0.9526])""",
    "rsqrt": r"""Element-wise reciprocal square root.

Computes :math:`1/\sqrt{x}` for each entry. ``x`` must be strictly positive.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \frac{1}{\sqrt{\text{input}_i}}, \quad \text{input}_i > 0

Gradient: :math:`-1 / (2 x^{3/2})`. Heavily used inside layer / RMS normalization.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.rsqrt(x)
tensor([1., 0.7071, 0.5774])""",
    "clip": r"""Element-wise clamping to a closed interval.

Clips each entry of ``input`` so that it lies within ``[min, max]``. Either bound
may be ``None`` to leave that side unbounded.

Parameters
----------
input : Tensor
    Input tensor.
min : scalar or None
    Lower bound. ``None`` disables the lower clip.
max : scalar or None
    Upper bound. ``None`` disables the upper clip.

Returns
-------
Tensor
    Tensor with the same shape and dtype as ``input``, with values constrained
    to ``[min, max]``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \min(\max(\text{input}_i, \text{min}), \text{max})

Gradient flows through where ``min < x < max``; at the clipped boundaries it is
treated as zero. If ``min > max`` every element is set to ``max``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-2.0, -0.5, 0.5, 2.0])
>>> lucid.clip(x, -1.0, 1.0)
tensor([-1., -0.5, 0.5, 1.])""",
    "isinf": r"""Element-wise IEEE 754 infinity check.

Returns a boolean tensor that is ``True`` where the entry equals :math:`+\infty` or :math:`-\infty`.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \begin{cases} \text{True} & x_i \in \{+\infty, -\infty\} \\ \text{False} & \text{otherwise} \end{cases}

Output dtype is ``bool``. Not differentiable.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.isinf(x)
tensor([False, False, False], dtype=lucid.bool)""",
    "isnan": r"""Element-wise NaN check.

Returns a boolean tensor that is ``True`` where the entry is NaN. The only IEEE 754 value that is not equal to itself.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = (x_i \ne x_i)

Output dtype is ``bool``. Not differentiable.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.isnan(x)
tensor([False, False, False], dtype=lucid.bool)""",
    "isfinite": r"""Element-wise IEEE 754 finiteness check.

Returns a boolean tensor that is ``True`` where the entry is neither infinite nor NaN.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \neg(\mathrm{isinf}(x_i) \lor \mathrm{isnan}(x_i))

Output dtype is ``bool``. Not differentiable.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.isfinite(x)
tensor([True, True, True], dtype=lucid.bool)""",
    "nan_to_num": r"""Replace NaN, positive and negative infinity entries with finite values.

Returns a tensor identical to ``input`` except that ``NaN``, ``+inf`` and ``-inf``
entries are substituted by ``nan``, ``posinf`` and ``neginf`` respectively. When
a replacement argument is ``None`` the engine picks a sensible default
(typically zero for ``NaN`` and the dtype-specific finite extrema for the
infinities).

Parameters
----------
input : Tensor
    Input tensor.
nan : float or None, optional
    Value used to replace ``NaN`` entries.
posinf : float or None, optional
    Value used to replace ``+inf`` entries.
neginf : float or None, optional
    Value used to replace ``-inf`` entries.

Returns
-------
Tensor
    Sanitized tensor with the same shape and dtype as ``input``.

Notes
-----
Useful as a numerical safety net after operations that can produce non-finite
intermediate values (logs, divisions, large exponentials).  Gradient flows
through the substitution unchanged.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, float('nan'), float('inf'), float('-inf')])
>>> lucid.nan_to_num(x, nan=0.0, posinf=1e10, neginf=-1e10)
tensor([1., 0., 1e+10, -1e+10])""",
    "log10": r"""Element-wise base-10 logarithm.

Computes :math:`\log_{10}(x)` for each entry. The input must be strictly positive.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \log_{10}(\text{input}_i)

Gradient: :math:`1 / (x \ln 10)`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.log10(x)
tensor([0., 0.301, 0.4771])""",
    "log1p": r"""Element-wise natural logarithm of ``1 + x``.

Numerically accurate for small ``x`` where ``log(1 + x)`` loses precision.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \ln(1 + \text{input}_i), \quad \text{input}_i > -1

Gradient: :math:`1 / (1 + x)`. Preferred over ``log(1 + x)`` near zero.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.log1p(x)
tensor([0.6931, 1.099, 1.386])""",
    "exp2": r"""Element-wise base-2 exponential.

Computes :math:`2^{x}` for each entry of ``input``.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = 2^{\text{input}_i}

Gradient: :math:`2^{x} \ln 2`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.exp2(x)
tensor([2., 4., 8.])""",
    "trunc": r"""Element-wise truncation toward zero.

Removes the fractional part, returning the integer-valued float nearest to zero.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \mathrm{sgn}(x_i)\,\lfloor |x_i| \rfloor

Equivalent to ``floor`` for positive inputs and ``ceil`` for negative inputs.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.trunc(x)
tensor([1., 2., 3.])""",
    "frac": r"""Element-wise fractional part.

Returns ``x - trunc(x)`` for each entry, preserving the sign of the input.

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \text{input}_i - \mathrm{trunc}(\text{input}_i)

Output lies in :math:`(-1, 1)`. Gradient is one almost everywhere.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.frac(x)
tensor([0., 0., 0.])""",
    "real": r"""Real part of a complex tensor.

For a complex input, returns its real component as a real tensor of
the matching precision that is a view of the input's storage — writing
into it changes the input, on Metal as on the CPU.  A real input is its
own real part and is returned itself: ``lucid.real(x) is x``.

Parameters
----------
input : Tensor
    Input tensor, complex or real.

Returns
-------
Tensor
    A view with the same shape as ``input``, or ``input`` itself.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \mathrm{Re}(\text{input}_i)

Gradient flows back as the real part of the upstream cotangent.

Examples
--------
>>> import lucid
>>> z = lucid.tensor([1 + 2j, 3 - 1j])
>>> lucid.real(z)
tensor([1., 3.])
>>> x = lucid.tensor([1.0, 2.0])
>>> lucid.real(x) is x
True""",
    "imag": r"""Imaginary part of a complex tensor.

Returns the imaginary component of a complex input as a real tensor of
the matching precision that is a view of the input's storage — writing
into it changes the input, on Metal as on the CPU.

Parameters
----------
input : Tensor
    Complex input tensor.

Returns
-------
Tensor
    A view with the same shape as ``input``.

Raises
------
NotImplementedError
    ``input`` is not complex: a real tensor has no imaginary part to
    view (a ``RuntimeError`` too, as the reference raises).

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \mathrm{Im}(\text{input}_i)

Gradient flows back as the imaginary part of the upstream cotangent.

Examples
--------
>>> import lucid
>>> z = lucid.tensor([1 + 2j, 3 - 1j])
>>> lucid.imag(z)
tensor([2., -1.])""",
    "conj": r"""Element-wise complex conjugate.

Negates the imaginary part of each entry. For real inputs it is a no-op (returns the input).

Parameters
----------
input : Tensor
    Input tensor.

Returns
-------
Tensor
    Element-wise result with the same shape as ``input``.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = \overline{\text{input}_i} = \mathrm{Re}(x_i) - i\,\mathrm{Im}(x_i)

Involution: ``conj(conj(x)) == x``. Used in inner products on complex vector spaces.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([1.0, 2.0, 3.0])
>>> lucid.conj(x)
tensor([1., 2., 3.])""",
    "abs": r"""Element-wise absolute value.

Verbose alias of :func:`lucid.abs`, exposed for parity with reference
frameworks that publish both ``abs`` and ``absolute`` spellings of the
same operation.

Parameters
----------
input : Tensor
    Input tensor. Any numeric dtype.

Returns
-------
Tensor
    Tensor of the same shape and dtype as ``input`` containing
    :math:`|x_i|` element-wise.

Notes
-----
Mathematical definition:

.. math::

    \text{out}_i = |x_i|

The gradient is :math:`\operatorname{sign}(x_i)`; the sub-gradient at
:math:`x_i = 0` is conventionally taken to be ``0``.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-1.5, 0.0, 2.0])
>>> lucid.abs(x)
tensor([1.5, 0., 2.])""",
    "selu": r"""Scaled exponential linear unit, element-wise.

Parameters
----------
input : Tensor
    Floating-point tensor.

Returns
-------
Tensor
    Tensor of the shape, dtype and device of ``input``.

Raises
------
NotImplementedError
    If ``input`` has an integer or bool dtype.

Notes
-----
.. math::

    \text{selu}(x) = \lambda
    \begin{cases}
        x, & x > 0, \\
        \alpha (e^x - 1), & x \le 0,
    \end{cases}

with :math:`\lambda \approx 1.0507` and :math:`\alpha \approx 1.6733`.
The module form is :class:`lucid.nn.SELU`.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-1.0, 0.0, 1.0])
>>> lucid.selu(x)
tensor([-1.111, 0., 1.051])""",
    "softmax": r"""Softmax along one dimension.

Rescales the entries along ``dim`` to lie in :math:`(0, 1)` and sum to 1.

Parameters
----------
input : Tensor
    Floating-point tensor, or any dtype that ``dtype`` casts from.
dim : int
    Dimension to normalise over.
dtype : lucid.dtype, optional
    Cast ``input`` to this dtype before the softmax; the result has it.

Returns
-------
Tensor
    Tensor of the shape and device of ``input``.

Raises
------
NotImplementedError
    If ``input`` has an integer or bool dtype and ``dtype`` is not given.

Notes
-----
.. math::

    \text{out}_i = \frac{e^{x_i}}{\sum_j e^{x_j}}

Examples
--------
>>> import lucid
>>> x = lucid.tensor([[1.0, 1.0], [2.0, 2.0]])
>>> lucid.softmax(x, dim=-1)
tensor([[0.5, 0.5],
        [0.5, 0.5]])
>>> lucid.softmax(lucid.tensor([1, 1]), dim=0, dtype=lucid.float32)
tensor([0.5, 0.5])""",
    "log_softmax": r"""Logarithm of the softmax along one dimension.

Equal to ``lucid.log(lucid.softmax(input, dim))`` in value, computed in one
step so that a small probability does not underflow to :math:`-\infty`.

Parameters
----------
input : Tensor
    Floating-point tensor, or any dtype that ``dtype`` casts from.
dim : int
    Dimension to normalise over.
dtype : lucid.dtype, optional
    Cast ``input`` to this dtype first; the result has it.

Returns
-------
Tensor
    Tensor of the shape and device of ``input``.

Raises
------
NotImplementedError
    If ``input`` has an integer or bool dtype and ``dtype`` is not given.

Examples
--------
>>> import lucid
>>> lucid.log_softmax(lucid.tensor([1.0, 1.0]), dim=0)
tensor([-0.6931, -0.6931])""",
    "clamp_min": r"""Raise every element below ``min`` to ``min``.

Parameters
----------
input : Tensor
    Input tensor.
min : Tensor or number
    Lower bound.  A tensor broadcasts against ``input``.

Returns
-------
Tensor
    Element-wise maximum of ``input`` and ``min``, on the device of
    ``input``.  A fractional bound on an integer tensor gives a floating
    result.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-2.0, 0.5, 3.0])
>>> lucid.clamp_min(x, 0.0)
tensor([0., 0.5, 3.])""",
    "clamp_max": r"""Lower every element above ``max`` to ``max``.

Parameters
----------
input : Tensor
    Input tensor.
max : Tensor or number
    Upper bound.  A tensor broadcasts against ``input``.

Returns
-------
Tensor
    Element-wise minimum of ``input`` and ``max``, on the device of
    ``input``.  A fractional bound on an integer tensor gives a floating
    result.

Examples
--------
>>> import lucid
>>> x = lucid.tensor([-2.0, 0.5, 3.0])
>>> lucid.clamp_max(x, 1.0)
tensor([-2., 0.5, 1.])""",
    "erf": r"""Gauss error function, element-wise.

Parameters
----------
input : Tensor
    Input tensor.  An integer tensor gives a floating result.

Returns
-------
Tensor
    Values in :math:`[-1, 1]`, of the shape and device of ``input``.

Notes
-----
.. math::

    \operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2} \, dt

Examples
--------
>>> import lucid
>>> lucid.erf(lucid.tensor([-1.0, 0.0, 1.0]))
tensor([-0.8427, 0., 0.8427])""",
    "erfinv": r"""Inverse error function, element-wise.

Parameters
----------
input : Tensor
    Values in :math:`[-1, 1]`.

Returns
-------
Tensor
    ``y`` with :math:`\operatorname{erf}(y) = x`, of the shape and device of
    ``input``.  The ends ``1`` and ``-1`` give ``inf`` and ``-inf``; a value
    outside the interval gives ``nan``.

Examples
--------
>>> import lucid
>>> lucid.erfinv(lucid.tensor([0.0, 0.5, 1.0]))
tensor([0., 0.4769, inf])""",
    "round": r"""Round to the nearest value, ties to even.

Parameters
----------
input : Tensor
    Input tensor.  An integer tensor is returned unchanged in value.
decimals : int, optional
    Number of decimal places to keep; a negative value rounds to tens,
    hundreds and so on.  Default ``0``.

Returns
-------
Tensor
    Tensor of the shape, dtype and device of ``input``.

Examples
--------
>>> import lucid
>>> lucid.round(lucid.tensor([0.5, 1.5, 2.5, -1.5]))
tensor([0., 2., 2., -2.])
>>> lucid.round(lucid.tensor([1.256]), decimals=2)
tensor([1.26])""",
    "complex": r"""Build a complex tensor from real and imaginary parts.

Parameters
----------
real : Tensor
    Real parts, floating-point.
imag : Tensor
    Imaginary parts, floating-point.  The two broadcast together.

Returns
-------
Tensor
    ``complex64`` from ``float32`` parts, ``complex128`` from ``float64``
    parts.

Raises
------
lucid._C.engine.DtypeMismatch
    If a part is an integer or bool tensor.

Examples
--------
>>> import lucid
>>> re = lucid.tensor([1.0, 2.0])
>>> im = lucid.tensor([3.0, 4.0])
>>> lucid.complex(re, im)
tensor([(1.+3.j), (2.+4.j)], dtype=lucid.complex64)""",
}
# End of the text table, jscpd:ignore-end
