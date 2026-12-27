"""Who answers for each live ``int`` / ``float`` parameter of the public API (LCD-1122, LCD-1128).

``live_scalar_parameters()`` walks the public callables of ``lucid``, ``lucid.Tensor`` (its
methods), ``lucid.nn.functional``, ``lucid.linalg``, ``lucid.special``, ``lucid.signal.windows``,
``lucid.fft``, ``lucid.nn.init``, ``lucid.nn.utils``, ``lucid.func``, ``lucid.einops`` and
``lucid.autograd`` and keeps every parameter annotated as an integer (``int``, ``int | None``), a
real (``float``, ``float | None``, ``int | float`` and the like), or an integer-or-sequence
(``int | tuple[int, ...]``, ``int | Sequence[int]``).  Each is answered for in one of three ways:

* it is a pair of ``_scalar_argument_table.py`` (``PAIRS`` / ``REAL_PAIRS``), run with every integer
  width, NumPy scalars and the reference by ``test_scalar_argument_coercion.py``; or
* it is a Tensor method (or its in-place twin) whose free function has such a pair: the test file
  runs the table again with the op spelled as the method (``TestTensorMethodsAreTheSameEntryPoint``);
  or
* it is listed in :data:`OTHER_ANSWERS` under the reason the table need not hold it.

``test_scalar_argument_coercion.py`` requires the union to equal the live set exactly and pins its
size, so a new integer or real parameter fails there until it is added to the table (preferred) or
given a reason here.
"""

import annotationlib
import collections.abc
import inspect
import types
import typing

import lucid
import lucid.autograd
import lucid.einops
import lucid.fft
import lucid.func
import lucid.linalg
import lucid.nn.functional
import lucid.nn.init
import lucid.nn.utils
import lucid.signal.windows
import lucid.special

_MODULES: tuple[tuple[str, types.ModuleType | type], ...] = (
    ("lucid", lucid),
    ("Tensor", lucid.Tensor),
    ("F", lucid.nn.functional),
    ("linalg", lucid.linalg),
    ("special", lucid.special),
    ("signal.windows", lucid.signal.windows),
    ("fft", lucid.fft),
    ("nn.init", lucid.nn.init),
    ("nn.utils", lucid.nn.utils),
    ("func", lucid.func),
    ("einops", lucid.einops),
    ("autograd", lucid.autograd),
)
_SEQUENCES = (tuple, list, collections.abc.Sequence)
_UNIONS = (typing.Union, types.UnionType)

#: How many live parameters the enumeration finds.  A new public op with an integer or real
#: parameter raises it; update it together with the table or ``OTHER_ANSWERS``.
LIVE_COUNT = 697


def _is_int_sequence(annotation: object) -> bool:
    """``tuple[int, ...]``, ``Sequence[int]``, ``Sequence[Sequence[int]]``, ``list[int | None]``..."""
    if typing.get_origin(annotation) not in _SEQUENCES:
        return False
    for arg in typing.get_args(annotation):
        if arg is int or _is_int_sequence(arg):
            return True
        if typing.get_origin(arg) in _UNIONS and int in typing.get_args(arg):
            return True
    return False


def classify(annotation: object) -> str | None:
    """``"int"``, ``"float"``, ``"int|seq"`` for a scalar-bearing annotation, else ``None``.

    A parameter that also takes a complex number is ``"float"``: widening an
    annotation must not drop it from the enumeration.
    """
    if annotation is int:
        return "int"
    if annotation is float or annotation is complex:
        return "float"
    if typing.get_origin(annotation) not in _UNIONS:
        return None
    args = {a for a in typing.get_args(annotation) if a is not type(None)}
    if args == {int}:
        return "int"
    if args & {float, complex} and args <= {int, float, complex}:
        return "float"
    if int in args and any(_is_int_sequence(a) for a in args):
        return "int|seq"
    return None


def live_scalar_parameters() -> dict[str, str]:
    """``module.op:param`` -> kind, for every integer, real or integer-or-sequence parameter."""
    found: dict[str, str] = {}
    for module_name, module in _MODULES:
        names = getattr(module, "__all__", None) or [
            n for n in dir(module) if not n.startswith("_")
        ]
        for name in names:
            fn = getattr(module, name, None)
            if not callable(fn) or isinstance(fn, (type, types.ModuleType)):
                continue
            try:
                signature = inspect.signature(fn, annotation_format=annotationlib.Format.FORWARDREF)
            except (ValueError, TypeError):
                continue
            for param in signature.parameters.values():
                kind = classify(param.annotation)
                if kind is not None:
                    found[f"{module_name}.{name}:{param.name}"] = kind
    return found


#: Table keys the enumeration cannot see, though the parameter is live: the annotation is a wider
#: union than :func:`classify` reads (``int | float | str | None`` for an order, ``Tensor | float``
#: for the value of a fill), or the op is made by the registry and has no annotation at all
#: (``unsqueeze``, ``cat``, ``stack``, ``unbind``, ``diagonal``).  The guard checks they exist, not
#: that the enumeration found them.
OUT_OF_ENUMERATION: tuple[str, ...] = (
    "Tensor.fill_:value",
    "linalg.cond:p",
    "linalg.matrix_norm:ord",
    "linalg.norm:ord",
    "lucid.cat:dim",
    "lucid.concat:dim",
    "lucid.diagonal:dim1",
    "lucid.diagonal:dim2",
    "lucid.diagonal:offset",
    "lucid.gradient:spacing",
    "lucid.index_fill:value",
    "lucid.masked_fill:value",
    "lucid.stack:dim",
    "lucid.unbind:dim",
    "lucid.unsqueeze:dim",
)

#: The tensor-method twins of the keys above that the enumeration cannot see either (``value`` of
#: ``index_fill`` is ``Tensor | float``: a 0-d tensor is read as a value, not as a constant).  The
#: method is the op's other entry point, so it is held to the free function's pair like a live one;
#: the guard checks they are not enumerated and have a pair to run.
OUT_OF_ENUMERATION_METHODS: tuple[str, ...] = (
    "Tensor.index_fill:value",
    "Tensor.index_fill_:value",
)

#: reason -> (why the table need not hold them, the live parameters it covers)
OTHER_ANSWERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "stacklevel": (
        ("the depth a deprecation warning points at; never a size, index or bound."),
        ("F.log_softmax:_stacklevel", "F.softmax:_stacklevel", "F.softmin:_stacklevel"),
    ),
    "process_state": (
        (
            "a seed or a thread count stored and handed to the engine, which validates it; no "
            "arithmetic runs on it here."
        ),
        ("lucid.manual_seed:seed", "lucid.set_num_interop_threads:n", "lucid.set_num_threads:n"),
    ),
    "serialization": (
        (
            "a pickle protocol or a shard size handed to the standard library / the writer; not an "
            "operand of any tensor arithmetic."
        ),
        (
            "lucid.save:pickle_protocol",
            "lucid.save_sharded:pickle_protocol",
            "lucid.save_sharded:shard_size_mb",
        ),
    ),
    "factory": (
        (
            "factory counts, extents and bounds: one owner, `_scalar_args._as_int`, held by "
            "`lucid/test/unit/factories/test_factory_int_args.py` (every width, every factory) and "
            "`TestMultinomial` in `lucid/test/unit/ops/stats/test_statistical_ops.py`."
        ),
        (
            "lucid.empty:size",
            "lucid.eye:m",
            "lucid.eye:n",
            "lucid.full:size",
            "lucid.linspace:steps",
            "lucid.logspace:steps",
            "lucid.multinomial:num_samples",
            "lucid.ones:size",
            "lucid.rand:size",
            "lucid.randint:high",
            "lucid.randint:low",
            "lucid.randint_like:high",
            "lucid.randint_like:low",
            "lucid.randn:size",
            "lucid.randperm:n",
            "lucid.zeros:size",
        ),
    ),
    "normal": (
        (
            "`normal(mean, std, size)`: a 0-d tensor there selects the Tensor overload (a tensor- "
            "valued mean / std, shape from broadcasting), which the reference reads the same way; "
            "it is not a scalar argument."
        ),
        ("lucid.normal:mean", "lucid.normal:std"),
    ),
    "scale_factor": (
        (
            "`alpha` / `beta` / `value` scale factors: one owner, "
            "`lucid._operands._scalar_cast.scale_factor`, held op by op by `test_scale_factor_tensor.py` and "
            "`test_scale_factor_reading.py` (every dtype, every spelling)."
        ),
        (
            "lucid.addbmm:alpha",
            "lucid.addbmm:beta",
            "lucid.addcdiv:value",
            "lucid.addcmul:value",
            "lucid.addmm:alpha",
            "lucid.addmm:beta",
            "lucid.addmv:alpha",
            "lucid.addmv:beta",
            "lucid.addr:alpha",
            "lucid.addr:beta",
            "lucid.baddbmm:alpha",
            "lucid.baddbmm:beta",
            "lucid.index_add:alpha",
            "lucid.rsub:alpha",
        ),
    ),
    "scale_factor_methods": (
        (
            "the tensor-method and in-place spellings of the scale-factor ops: `x.addmm(...)`, "
            "`x.addr_(...)` read `alpha` / `beta` / `value` through the same "
            "`lucid._operands._scalar_cast.scale_factors` as the free function, and the sweep above runs "
            "the method and in-place rows (`addmm-method`, `addr_`, `addmv_`, `addbmm_`, "
            "`baddbmm_`, `addcmul-method`, `addcdiv-method`, `index_add_`)."
        ),
        (
            "Tensor.addbmm:alpha",
            "Tensor.addbmm:beta",
            "Tensor.addbmm_:alpha",
            "Tensor.addbmm_:beta",
            "Tensor.addcdiv:value",
            "Tensor.addcdiv_:value",
            "Tensor.addcmul:value",
            "Tensor.addcmul_:value",
            "Tensor.addmm:alpha",
            "Tensor.addmm:beta",
            "Tensor.addmm_:alpha",
            "Tensor.addmm_:beta",
            "Tensor.addmv:alpha",
            "Tensor.addmv:beta",
            "Tensor.addmv_:alpha",
            "Tensor.addmv_:beta",
            "Tensor.addr:alpha",
            "Tensor.addr:beta",
            "Tensor.addr_:alpha",
            "Tensor.addr_:beta",
            "Tensor.baddbmm:alpha",
            "Tensor.baddbmm:beta",
            "Tensor.baddbmm_:alpha",
            "Tensor.baddbmm_:beta",
            "Tensor.index_add:alpha",
            "Tensor.index_add_:alpha",
        ),
    ),
    "alias": (
        (
            "a name without the trailing underscore bound to the very same function object "
            "(`constant = constant_`): the underscore function's pair answers for it, and "
            "`test_aliases_are_the_function_they_name` checks the identity."
        ),
        (
            "nn.init.constant:val",
            "nn.init.dirac:groups",
            "nn.init.kaiming_normal:a",
            "nn.init.kaiming_uniform:a",
            "nn.init.normal:mean",
            "nn.init.normal:std",
            "nn.init.orthogonal:gain",
            "nn.init.sparse:sparsity",
            "nn.init.sparse:std",
            "nn.init.uniform:a",
            "nn.init.uniform:b",
            "nn.init.xavier_normal:gain",
            "nn.init.xavier_uniform:gain",
            "nn.utils.clip_grad_norm:max_norm",
            "nn.utils.clip_grad_norm:norm_type",
        ),
    ),
    "negative_slope": (
        (
            "`a` of the Kaiming initialisers and `param` of `calculate_gain` are the negative slope "
            "of a named nonlinearity, checked against the activation's name; both libraries refuse "
            "a 0-d tensor there (`ValueError`), so there is no tensor reading to hold."
        ),
        ("nn.init.calculate_gain:param", "nn.init.kaiming_normal_:a", "nn.init.kaiming_uniform_:a"),
    ),
    "unrouted": (
        (
            "read by the module's own Python code, not through `_scalar_args`; the answers were "
            "probed against the reference when this inventory was extended (LCD-1128) and differ "
            "per op (a bool or a float is taken here where the reference refuses it, a NumPy or "
            "0-d integer is taken by both, `func`'s `argnums` refuses both with another class), "
            "so no single rule is pinned: each is a candidate for the next sweep."
        ),
        (
            "Tensor.random_:from_",
            "Tensor.random_:to",
            "einops.rearrange:axes_lengths",
            "einops.reduce:axes_lengths",
            "einops.repeat:axes_lengths",
            "func.grad:argnums",
            "func.grad_and_value:argnums",
            "func.hessian:argnums",
            "func.jacfwd:argnums",
            "func.jacrev:argnums",
            "nn.utils.pad_packed_sequence:total_length",
            "nn.utils.spectral_norm:dim",
            "nn.utils.spectral_norm:eps",
            "nn.utils.spectral_norm:n_power_iterations",
            "nn.utils.weight_norm:dim",
        ),
    ),
    "inplace_twin": (
        (
            "the in-place twin of an out-of-place function in the table (`F.elu_` / `F.elu`): the "
            "same check and engine call, the real read once."
        ),
        (
            "F.celu_:alpha",
            "F.elu_:alpha",
            "F.elu_:input_scale",
            "F.elu_:scale",
            "F.hardtanh_:max_val",
            "F.hardtanh_:min_val",
            "F.leaky_relu_:negative_slope",
            "F.rrelu_:lower",
            "F.rrelu_:upper",
            "F.threshold_:threshold",
            "F.threshold_:value",
        ),
    ),
    "spatial": (
        (
            "an `int | tuple` of the pooling / convolution / fold family: one owner, "
            "`_spatial_args._ntuple` (adaptive and fractional sizes through "
            "`_pool_core._adaptive_size`), sampled by the `F.conv*`, `F.*_pool*`, `F.unfold` and "
            "`F.fold` pairs of the table; every op of the family was run with a NumPy integer and "
            "an `int8` / `int64` 0-d tensor when the table was written."
        ),
        (
            "F.adaptive_max_pool1d_with_indices:output_size",
            "F.adaptive_max_pool2d_with_indices:output_size",
            "F.adaptive_max_pool3d:output_size",
            "F.adaptive_max_pool3d_with_indices:output_size",
            "F.avg_pool1d:padding",
            "F.avg_pool1d:stride",
            "F.avg_pool2d:padding",
            "F.avg_pool2d:stride",
            "F.avg_pool3d:padding",
            "F.avg_pool3d:stride",
            "F.conv2d:dilation",
            "F.conv2d:padding",
            "F.conv3d:dilation",
            "F.conv3d:padding",
            "F.conv_transpose1d:dilation",
            "F.conv_transpose1d:padding",
            "F.conv_transpose1d:stride",
            "F.conv_transpose2d:dilation",
            "F.conv_transpose2d:output_padding",
            "F.conv_transpose2d:padding",
            "F.conv_transpose3d:dilation",
            "F.conv_transpose3d:output_padding",
            "F.conv_transpose3d:padding",
            "F.conv_transpose3d:stride",
            "F.fold:dilation",
            "F.fold:padding",
            "F.fold:stride",
            "F.fractional_max_pool2d:kernel_size",
            "F.fractional_max_pool2d:output_size",
            "F.fractional_max_pool2d_with_indices:kernel_size",
            "F.fractional_max_pool2d_with_indices:output_size",
            "F.fractional_max_pool3d:kernel_size",
            "F.fractional_max_pool3d:output_size",
            "F.fractional_max_pool3d_with_indices:kernel_size",
            "F.fractional_max_pool3d_with_indices:output_size",
            "F.lp_pool1d:stride",
            "F.lp_pool2d:stride",
            "F.lp_pool3d:kernel_size",
            "F.lp_pool3d:stride",
            "F.max_pool1d_with_indices:dilation",
            "F.max_pool1d_with_indices:padding",
            "F.max_pool1d_with_indices:stride",
            "F.max_pool2d:dilation",
            "F.max_pool2d:padding",
            "F.max_pool2d:stride",
            "F.max_pool2d_with_indices:dilation",
            "F.max_pool2d_with_indices:kernel_size",
            "F.max_pool2d_with_indices:padding",
            "F.max_pool2d_with_indices:stride",
            "F.max_pool3d:dilation",
            "F.max_pool3d:kernel_size",
            "F.max_pool3d:padding",
            "F.max_pool3d_with_indices:dilation",
            "F.max_pool3d_with_indices:kernel_size",
            "F.max_pool3d_with_indices:padding",
            "F.max_pool3d_with_indices:stride",
            "F.max_unpool1d:padding",
            "F.max_unpool1d:stride",
            "F.max_unpool2d:kernel_size",
            "F.max_unpool2d:padding",
            "F.max_unpool2d:stride",
            "F.max_unpool3d:kernel_size",
            "F.max_unpool3d:padding",
            "F.max_unpool3d:stride",
            "F.unfold:dilation",
            "F.unfold:padding",
        ),
    ),
    "engine": (
        (
            "a real handed to the C++ binding, which reads a 0-d tensor or NumPy scalar through "
            "`__float__`: sampled by the table pairs of the same kind (`F.dropout:p`, "
            "`F.lp_pool1d:norm_type`, `F.embedding:max_norm`, `F.triplet_margin_loss:margin`)."
        ),
        (
            "F.dropout1d:p",
            "F.dropout3d:p",
            "F.embedding_bag:max_norm",
            "F.embedding_bag:norm_type",
            "F.feature_alpha_dropout:p",
            "F.lp_pool2d:norm_type",
            "F.lp_pool3d:norm_type",
            "F.multi_head_attention_forward:dropout_p",
            "F.pad:value",
            "F.sinusoidal_embedding:base",
            "F.sinusoidal_embedding_2d:base",
            "F.triplet_margin_with_distance_loss:margin",
        ),
    ),
}
