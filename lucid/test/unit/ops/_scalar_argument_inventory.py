"""Who answers for each live ``int`` / ``float`` parameter of the public API (LCD-1122).

``live_scalar_parameters()`` walks the public callables of ``lucid``, ``lucid.nn.functional``,
``lucid.linalg``, ``lucid.special`` and ``lucid.signal.windows`` and keeps every parameter annotated
as an integer (``int``, ``int | None``), a real (``float``, ``float | None``, ``int | float``
and the like), or an integer-or-sequence (``int | tuple[int, ...]``, ``int | Sequence[int]``).
Each is answered for in one of two ways:

* it is a pair of ``_scalar_argument_table.py`` (``PAIRS`` / ``REAL_PAIRS``), run with every integer
  width, NumPy scalars and the reference by ``test_scalar_argument_coercion.py``; or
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
import lucid.linalg
import lucid.nn.functional
import lucid.signal.windows
import lucid.special

_MODULES: tuple[tuple[str, types.ModuleType], ...] = (
    ("lucid", lucid),
    ("F", lucid.nn.functional),
    ("linalg", lucid.linalg),
    ("special", lucid.special),
    ("signal.windows", lucid.signal.windows),
)
_SEQUENCES = (tuple, list, collections.abc.Sequence)
_UNIONS = (typing.Union, types.UnionType)

#: How many live parameters the enumeration finds.  A new public op with an integer or real
#: parameter raises it; update it together with the table or ``OTHER_ANSWERS``.
LIVE_COUNT = 447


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
    """``"int"``, ``"float"``, ``"int|seq"`` for a scalar-bearing annotation, else ``None``."""
    if annotation is int:
        return "int"
    if annotation is float:
        return "float"
    if typing.get_origin(annotation) not in _UNIONS:
        return None
    args = {a for a in typing.get_args(annotation) if a is not type(None)}
    if args == {int}:
        return "int"
    if float in args and args <= {int, float}:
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


#: Table keys whose annotation is a wider union than :func:`classify` reads (``int | float | str |
#: None`` for an order, a nested sequence for ``tensordot``'s ``dims``): real parameters all the
#: same, so the guard checks they exist, not that the enumeration found them.
OUT_OF_ENUMERATION: tuple[str, ...] = (
    "linalg.cond:p",
    "linalg.matrix_norm:ord",
    "linalg.norm:ord",
    "lucid.gradient:spacing",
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
            "`lucid._scalar_cast.scale_factor`, held op by op by `test_scale_factor_tensor.py` and "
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
            "lucid.index_fill:value",
            "lucid.masked_fill:value",
            "lucid.rsub:alpha",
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
