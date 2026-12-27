"""What the arguments of an operation mean, decided before the engine sees them.

``_promotion`` ranks dtypes and is the only place that does; ``_contraction``
builds the result dtype of a product-and-sum on it.  ``_scalar_args`` and
``_scalar_cast`` read a Python number as an argument and as an element of a
tensor.  ``_tensor_args`` refuses a value where a tensor is declared, and
``_unsupported`` refuses an argument value that is not implemented.
"""
