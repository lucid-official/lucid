"""The op table behind the scalar-argument sweeps (LCD-1122).

An integer argument (a dim, a count, a length, a bin or window size, an offset) may arrive as a
Python ``int``, a NumPy integer, or a 0-d integer tensor of any width -- ``int8`` included.  An op
that does Python arithmetic or a bounds check on the raw value runs it in the tensor's own width
(``200 - int8(1)`` wraps) or fails to iterate it (``len()`` of a 0-d tensor); an op that reads the
number out first (``lucid._scalar_args._as_int``) cannot.  Every public op that takes such an
argument is one :class:`Pair`: ``call(side, value)`` builds operands on one side (Lucid or the
reference, one device) and applies the op with ``value`` in the argument's place.  The operands are
sized so that a wrapped or misread value changes the answer -- a 200-element operand beside an
``int8`` count, a 127-sample window whose period ``M + 1`` leaves ``int8``.

``test_scalar_argument_coercion.py`` runs the table; ``_scalar_argument_inventory.py`` pins which
live ``int`` / ``float`` parameters the table (or a named other test) answers for.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

import lucid

INT_WIDTHS = ("int8", "int16", "int32", "int64")
#: The largest value an ``int8`` holds: a Pair's ``value`` may not exceed it, so one case set (every
#: width, NumPy integers) serves every pair.
INT8_MAX = 127

#: Read through ``int()`` until the LCD-1128 patch for ``_pool_core.py`` and ``sampling.py`` lands
#: (LCD-1066 holds both files).  Drop the set, and its two uses, with the patch.
PENDING_PATCH: frozenset[str] = frozenset(
    {
        "F.avg_pool2d:divisor_override",
        "F.avg_pool3d:divisor_override",
        "F.channel_shuffle:groups",
        "F.multi_head_attention_forward:embed_dim_to_check",
        "F.multi_head_attention_forward:num_heads",
        "F.pixel_shuffle:upscale_factor",
        "F.pixel_unshuffle:downscale_factor",
    }
)

#: Integer pairs read through ``_as_int`` that still take more than an integer, and why.  Every
#: other integer pair is ``strict``: a bool, a float, a float tensor, a many-element tensor and a
#: bool tensor are refused with ``TypeError``, as the reference refuses them.
LENIENT: dict[str, str] = {
    "lucid.tensordot:dims": "a bool is 0 / 1, as the reference reads it; it also reads a float",
    "lucid.tensor_split:indices_or_sections": "a tensor with dimensions is a list of split points",
    "lucid.vsplit:indices_or_sections": "a tensor with dimensions is a list of split points",
    "lucid.hsplit:indices_or_sections": "a tensor with dimensions is a list of split points",
    "lucid.dsplit:indices_or_sections": "a tensor with dimensions is a list of split points",
    "F.multi_margin_loss:p": "a Scalar for the reference (1 or 2): a real is read, not refused",
    "linalg.tensorinv:ind": "read in lucid/linalg/_ex.py, held by LCD-1098's branch until it lands",
    **dict.fromkeys(
        PENDING_PATCH,
        "still read through int(): the file is held by LCD-1066's branch until it lands",
    ),
}

#: Integer pairs read as the reference's size / index / list parser reads them (``_as_int(...,
#: sized=True)``): a one-element integer tensor of any shape, a NumPy integer array and an object
#: with ``__index__`` are an integer there.  Every other pair is read by its plain integer parser
#: -- a Python ``int``, a NumPy integer scalar or a 0-d integer tensor, nothing else (the ``dim``
#: of a softmax or a sort, the ``steps`` of ``linspace``, a window length, an offset).
_FFT_1D = ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft")
_FFT_ND = tuple(f"{base}{rank}" for rank in ("2", "n") for base in _FFT_1D)
#: Pairs whose call puts the integer inside a list (``s=(v, v)``, ``dim=(v, 0)``).
IN_LIST: frozenset[str] = frozenset(
    {
        *(f"fft.{op}:{param}" for op in _FFT_ND for param in ("s", "dim")),
        "Tensor.new_empty:size",
        "Tensor.new_ones:size",
        "Tensor.new_zeros:size",
        "Tensor.sum_to_size:size",
    }
)
SIZED: frozenset[str] = frozenset(
    {
        # the sizes and axes of the fft family: ``n`` of a 1-D transform, ``s`` and ``dim`` of an
        # n-D one, the ``dim`` of a shift (the ``dim`` of a 1-D transform is read plainly)
        *(f"fft.{op}:n" for op in _FFT_1D),
        *(f"fft.{op}:{param}" for op in _FFT_ND for param in ("s", "dim")),
        "fft.fftshift:dim",
        "fft.ifftshift:dim",
        "func.jacrev:chunk_size",
        "func.vmap:chunk_size",
        "nn.init.dirac_:groups",
        "Tensor.multinomial:num_samples",
        "Tensor.new_empty:size",
        "Tensor.new_ones:size",
        "Tensor.new_zeros:size",
        "Tensor.sum_to_size:size",
        # the dims of a reduction, a mover or a similarity (``int | Sequence[int]``)
        "F.cosine_similarity:dim",
        "linalg.norm:dim",
        "linalg.vector_norm:dim",
        "lucid.all:dim",
        "lucid.amax:dim",
        "lucid.amin:dim",
        "lucid.any:dim",
        "lucid.count_nonzero:dim",
        "lucid.flip:dims",
        "lucid.gradient:dim",
        "lucid.logsumexp:dim",
        "lucid.mean:dim",
        "lucid.moveaxis:destination",
        "lucid.moveaxis:source",
        "lucid.movedim:destination",
        "lucid.movedim:source",
        "lucid.nanmean:dim",
        "lucid.nansum:dim",
        "lucid.permute:dims",
        "lucid.prod:dim",
        "lucid.roll:dims",
        "lucid.roll:shifts",
        "lucid.squeeze:dim",
        "lucid.sum:dim",
        "lucid.tensordot:dims",
        "lucid.tile:dims",
        # spatial sizes and ``groups`` (``_spatial_args._ntuple``, the conv-groups reader)
        "F.avg_pool1d:kernel_size",
        "F.avg_pool2d:kernel_size",
        "F.avg_pool3d:kernel_size",
        "F.channel_shuffle:groups",
        "F.conv1d:dilation",
        "F.conv1d:groups",
        "F.conv1d:padding",
        "F.conv1d:stride",
        "F.conv2d:groups",
        "F.conv2d:stride",
        "F.conv3d:groups",
        "F.conv3d:stride",
        "F.conv_transpose1d:groups",
        "F.conv_transpose1d:output_padding",
        "F.conv_transpose2d:groups",
        "F.conv_transpose2d:stride",
        "F.conv_transpose3d:groups",
        "F.fold:kernel_size",
        "F.interpolate:size",
        "F.local_response_norm:size",
        "F.lp_pool1d:kernel_size",
        "F.lp_pool2d:kernel_size",
        "F.max_pool1d:dilation",
        "F.max_pool1d:kernel_size",
        "F.max_pool1d:padding",
        "F.max_pool1d:stride",
        "F.max_pool1d_with_indices:kernel_size",
        "F.max_pool2d:kernel_size",
        "F.max_pool3d:stride",
        "F.max_unpool1d:kernel_size",
        "F.unfold:kernel_size",
        "F.unfold:stride",
        # a size, index, count, split or other int list
        "F.cross_entropy:ignore_index",
        "F.embedding:padding_idx",
        "F.embedding_bag:padding_idx",
        "F.multi_head_attention_forward:embed_dim_to_check",
        "F.multi_head_attention_forward:num_heads",
        "F.nll_loss:ignore_index",
        "linalg.vander:N",
        "lucid.as_strided:storage_offset",
        "lucid.bincount:minlength",
        "lucid.broadcast_to:size",
        "lucid.expand:size",
        "lucid.kthvalue:k",
        "lucid.narrow:length",
        "lucid.narrow:start",
        "lucid.repeat_interleave:output_size",
        "lucid.reshape:shape",
        "lucid.select:index",
        "lucid.select_scatter:index",
        "lucid.slice_scatter:end",
        "lucid.slice_scatter:start",
        "lucid.slice_scatter:step",
        "lucid.split:split_size_or_sections",
        "lucid.topk:k",
        "lucid.tril:diagonal",
        "lucid.triu:diagonal",
        "lucid.unsafe_split:split_size",
        "lucid.view:size",
    }
)


class _MethodLib:
    """``lib`` with every call on a tensor spelled as that tensor's method: ``lib.sum(x, dim=1)``
    runs ``x.sum(dim=1)``.

    ``suffix="_"`` spells the in-place twin instead (``x.clone().cumsum_(dim=1)``).  Calls that do
    not start with a tensor, and names the tensor has no method for, are the library's own;
    :attr:`used` records the names that were spelled as a method, so a test can tell the
    method run really happened.
    """

    def __init__(self, lib: Any, suffix: str) -> None:
        self._lib = lib
        self._suffix = suffix
        self.used: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        fn = getattr(self._lib, name)
        if not callable(fn) or not hasattr(self._lib.Tensor, name + self._suffix):
            return fn

        def call(*args: Any, **kwargs: Any) -> Any:
            if not (args and isinstance(args[0], self._lib.Tensor)):
                return fn(*args, **kwargs)
            self.used.add(name)
            x = args[0].clone() if self._suffix else args[0]
            return getattr(x, name + self._suffix)(*args[1:], **kwargs)

        return call


class Side:
    """One library on one device: builds the operands of a cell and the scalars passed in.

    ``method=""`` or ``"_"`` runs the cell with each op spelled as the tensor's method (or its
    in-place twin) instead of the free function: the same operands, the same arguments, the other
    entry point of the op.
    """

    def __init__(self, lib: Any, device: str, method: str | None = None) -> None:
        self.lib = lib if method is None else _MethodLib(lib, method)
        self.F = lib.nn.functional
        self.LA = lib.linalg
        self.SP = lib.special
        self.windows = lib.signal.windows
        self.is_lucid = lib is lucid
        self.kw: dict[str, Any] = {"device": device} if self.is_lucid else {}

    def grid(self, *shape: int) -> Any:
        """Deterministic, non-degenerate float32 values of ``shape``."""
        n = int(np.prod(shape))
        base = self.lib.arange(n, dtype=self.lib.float32, **self.kw)
        return (self.lib.sin(base * 0.7) + 2.0).reshape(*shape)

    def ints(self, *values: int, dtype: str = "int64") -> Any:
        return self.lib.tensor(list(values), dtype=getattr(self.lib, dtype), **self.kw)

    def zeros_int(self, *shape: int) -> Any:
        return self.lib.zeros(shape, dtype=self.lib.int64, **self.kw)

    def ones(self, *shape: int) -> Any:
        return self.lib.ones(shape, dtype=self.lib.float32, **self.kw)

    def scalar(self, value: Any, dtype: str) -> Any:
        """A 0-d tensor of ``dtype`` holding ``value``, on this side's device."""
        return self.lib.tensor(value, dtype=getattr(self.lib, dtype), **self.kw)

    def vector(self, values: Any) -> Any:
        """A float32 vector holding ``values`` (a list or an array)."""
        return self.lib.tensor(list(np.asarray(values).tolist()), dtype=self.lib.float32, **self.kw)


class Pair(NamedTuple):
    """One (op, parameter): the call, and the integer that exercises it."""

    #: ``module.op:param`` -- the key the inventory lists the live parameter under.
    key: str
    call: Callable[[Side, Any], Any]
    #: The value passed: an integer of at most :data:`INT8_MAX`, or a real that every float width
    #: (half included) holds exactly.
    value: float
    #: The argument is read through ``_as_int``: a bool, a float, a float tensor and a
    #: multi-element tensor are refused (``TypeError``), as the reference refuses them.  Every
    #: integer pair is ``strict`` but those in :data:`LENIENT`; a real pair says so itself.
    strict: bool = False
    #: The argument is read by the size / index / list parser (:data:`SIZED`): a one-element tensor
    #: of any shape, a NumPy array and an ``__index__`` object are an integer there.
    sized: bool = False
    #: The call passes the value as an element of an integer list, so beyond 64 bits it is a
    #: ``TypeError`` ("failed to unpack an element of the list") where a lone integer is a
    #: ``ValueError``.
    in_list: bool = False
    #: The call is also valid on the reference (same name, same keywords), so it can be held to it.
    ref: bool = True
    #: The answer is random (the shape and dtype are held, the values are not).
    random: bool = False
    #: The op has no Metal kernel (or the answer differs in a way not under test): CPU only.
    cpu_only: bool = False


def _dim(op: str, *shape: int, **extra: Any) -> Callable[[Side, Any], Any]:
    """``op(grid(shape), dim=v, **extra)``; the shape defaults to ``(3, 4, 5)``."""

    def call(s: Side, v: Any) -> Any:
        return getattr(s.lib, op)(s.grid(*(shape or (3, 4, 5))), dim=v, **extra)

    return call


def _indexed(op: str, with_src: bool = False, **extra: Any) -> Callable[[Side, Any], Any]:
    """``op(x, dim=v, index=zeros_like(x)[...]...)``: the gather/scatter family over a ``(3, 4, 5)``."""

    def call(s: Side, v: Any) -> Any:
        x = s.grid(3, 4, 5)
        index = s.zeros_int(3, 4, 5)
        if with_src:
            return getattr(s.lib, op)(x, dim=v, index=index, src=s.grid(3, 4, 5), **extra)
        return getattr(s.lib, op)(x, dim=v, index=index, **extra)

    return call


def _glu(s: Side, v: Any) -> Any:
    return s.F.glu(s.grid(3, 4, 5), dim=v)


def _windowed(name: str, **kw: Any) -> Callable[[Side, Any], Any]:
    def call(s: Side, v: Any) -> Any:
        return getattr(s.windows, name)(v, **kw, **s.kw)

    return call


def _window_fn(name: str, **kw: Any) -> Callable[[Side, Any], Any]:
    def call(s: Side, v: Any) -> Any:
        return getattr(s.lib, name)(v, **kw, **s.kw)

    return call


def _stft_call(param: str) -> Callable[[Side, Any], Any]:
    """``stft`` of a 1000-sample signal with ``param`` set to the value under test."""

    def call(s: Side, v: Any) -> Any:
        kwargs: dict[str, Any] = {"n_fft": 100, "hop_length": 25, "return_complex": True}
        kwargs[param] = v
        return s.lib.stft(s.grid(1000), **kwargs)

    return call


def _istft_call(param: str) -> Callable[[Side, Any], Any]:
    """``istft`` of that signal's spectrum with ``param`` set to the value under test."""

    def call(s: Side, v: Any) -> Any:
        spec = s.lib.stft(s.grid(1000), n_fft=100, hop_length=25, return_complex=True)
        kwargs: dict[str, Any] = {
            "n_fft": 100,
            "hop_length": 25,
            "win_length": 100,
            "window": s.ones(100),
        }
        kwargs[param] = v
        return s.lib.istft(spec, **kwargs)

    return call


def _build() -> tuple[Pair, ...]:
    pairs: list[Pair] = []

    def add(key: str, call: Callable[[Side, Any], Any], value: int, **flags: bool) -> None:
        kinds = {"strict": key not in LENIENT, "sized": key in SIZED, "in_list": key in IN_LIST}
        pairs.append(Pair(key, call, value, **{**kinds, **flags}))

    # --- the dim family: ``op(x, ..., dim=v)`` over a (3, 4, 5) float32 -------------------------
    for op, extra in (
        ("softmax", {}),
        ("log_softmax", {}),
        ("argmax", {}),
        ("argmin", {}),
        ("cumsum", {}),
        ("cumprod", {}),
        ("logcumsumexp", {}),
        ("sort", {}),
        ("argsort", {}),
        ("cummax", {}),
        ("cummin", {}),
        ("median", {}),
        ("nanmedian", {}),
        ("mode", {}),
        ("diff", {}),
        ("unique_consecutive", {}),
        ("kthvalue", {"k": 2}),
        ("topk", {"k": 2}),
        ("aminmax", {}),
        ("renorm", {"p": 2, "maxnorm": 1.0}),
        ("quantile", {"q": 0.5}),
        ("nanquantile", {"q": 0.5}),
    ):
        add(f"lucid.{op}:dim", _dim(op, **extra), 1)

    add("lucid.narrow:dim", lambda s, v: s.lib.narrow(s.grid(3, 4, 5), v, 0, 2), 1)
    add("lucid.select:dim", lambda s, v: s.lib.select(s.grid(3, 4, 5), v, 0), 1)
    add("lucid.unflatten:dim", lambda s, v: s.lib.unflatten(s.grid(3, 4, 5), v, (2, 2)), 1)
    add(
        "lucid.repeat_interleave:dim",
        lambda s, v: s.lib.repeat_interleave(s.grid(3, 4, 5), 2, dim=v),
        1,
    )
    add("lucid.split:dim", lambda s, v: s.lib.split(s.grid(3, 4, 5), 2, dim=v), 1)
    add("lucid.chunk:dim", lambda s, v: s.lib.chunk(s.grid(3, 4, 5), 2, dim=v), 1)
    add("lucid.unsafe_chunk:dim", lambda s, v: s.lib.unsafe_chunk(s.grid(3, 4, 5), 2, dim=v), 1)
    add("lucid.unsafe_split:dim", lambda s, v: s.lib.unsafe_split(s.grid(3, 4, 5), 2, dim=v), 1)
    add(
        "lucid.split_with_sizes:dim",
        lambda s, v: s.lib.split_with_sizes(s.grid(3, 4, 5), [2, 2], dim=v),
        1,
    )
    add("lucid.tensor_split:dim", lambda s, v: s.lib.tensor_split(s.grid(3, 4, 5), 2, dim=v), 1)
    add("lucid.gather:dim", _indexed("gather"), 1)
    add("lucid.scatter:dim", _indexed("scatter", with_src=True), 1)
    add("lucid.scatter_add:dim", _indexed("scatter_add", with_src=True), 1)
    add("lucid.scatter_reduce:dim", _indexed("scatter_reduce", with_src=True, reduce="sum"), 1)
    add(
        "lucid.take_along_dim:dim",
        lambda s, v: s.lib.take_along_dim(s.grid(3, 4, 5), s.zeros_int(3, 4, 5), dim=v),
        1,
    )
    add(
        "lucid.index_select:dim",
        lambda s, v: s.lib.index_select(s.grid(3, 4, 5), v, s.ints(0, 1)),
        1,
    )
    add(
        "lucid.index_add:dim",
        lambda s, v: s.lib.index_add(s.grid(3, 4, 5), v, s.ints(0, 1), s.grid(3, 2, 5)),
        1,
    )
    add(
        "lucid.index_copy:dim",
        lambda s, v: s.lib.index_copy(s.grid(3, 4, 5), v, s.ints(0, 1), s.grid(3, 2, 5)),
        1,
    )
    add(
        "lucid.index_fill:dim",
        lambda s, v: s.lib.index_fill(s.grid(3, 4, 5), v, s.ints(0, 1), 0.5),
        1,
    )
    add("lucid.unique:dim", lambda s, v: s.lib.unique(s.grid(3, 4, 5), dim=v), 1)
    add(
        "lucid.concatenate:dim",
        lambda s, v: s.lib.concatenate((s.grid(3, 4, 5), s.grid(3, 4, 5)), dim=v),
        1,
    )
    add(
        "lucid.concatenate:axis",
        lambda s, v: s.lib.concatenate((s.grid(3, 4, 5), s.grid(3, 4, 5)), axis=v),
        1,
    )
    add(
        "lucid.select_scatter:dim",
        lambda s, v: s.lib.select_scatter(s.grid(3, 4, 5), s.grid(3, 5), dim=v, index=0),
        1,
    )
    add(
        "lucid.slice_scatter:dim",
        lambda s, v: s.lib.slice_scatter(s.grid(3, 4, 5), s.grid(3, 2, 5), dim=v, start=0, end=2),
        1,
    )
    add("lucid.trapezoid:dim", lambda s, v: s.lib.trapezoid(s.grid(3, 4, 5), dim=v), 1)
    add(
        "lucid.cumulative_trapezoid:dim",
        lambda s, v: s.lib.cumulative_trapezoid(s.grid(3, 4, 5), dim=v),
        1,
    )
    add("lucid.repeat:dim", lambda s, v: s.lib.repeat(s.grid(3, 4, 5), 2, dim=v), 1, ref=False)

    add("F.softmax:dim", lambda s, v: s.F.softmax(s.grid(3, 4, 5), dim=v), 1)
    add("F.log_softmax:dim", lambda s, v: s.F.log_softmax(s.grid(3, 4, 5), dim=v), 1)
    add("F.softmin:dim", lambda s, v: s.F.softmin(s.grid(3, 4, 5), dim=v), 1)
    add("F.glu:dim", _glu, 1)
    add(
        "F.cosine_similarity:dim",
        lambda s, v: s.F.cosine_similarity(s.grid(3, 4, 5), s.grid(3, 4, 5), dim=v),
        1,
    )
    add(
        "F.gumbel_softmax:dim",
        lambda s, v: s.F.gumbel_softmax(s.grid(3, 4, 5), dim=v),
        1,
        random=True,
    )
    add(
        "F.accuracy:dim",
        lambda s, v: s.F.accuracy(s.grid(4, 3), s.ints(0, 1, 2, 1), dim=v),
        1,
        ref=False,
    )
    add(
        "F.correct_count:dim",
        lambda s, v: s.F.correct_count(s.grid(4, 3), s.ints(0, 1, 2, 1), dim=v),
        1,
        ref=False,
    )
    add(
        "linalg.cross:dim",
        lambda s, v: s.LA.cross(s.grid(3, 3), s.lib.flip(s.grid(3, 3), (1,)), dim=v),
        1,
    )
    add("linalg.vecdot:dim", lambda s, v: s.LA.vecdot(s.grid(3, 4), s.grid(3, 4), dim=v), 1)

    # --- registry-made ops: no annotations, so the inventory cannot enumerate them -------------
    add("lucid.unsqueeze:dim", lambda s, v: s.lib.unsqueeze(s.grid(3, 4, 5), v), 1)
    add("lucid.unbind:dim", lambda s, v: s.lib.unbind(s.grid(3, 4, 5), dim=v), 1)
    for op in ("cat", "concat", "stack"):
        add(
            f"lucid.{op}:dim",
            lambda s, v, op=op: getattr(s.lib, op)([s.grid(3, 4, 5), s.grid(3, 4, 5)], dim=v),
            1,
        )
    add("lucid.diagonal:offset", lambda s, v: s.lib.diagonal(s.grid(150, 150), offset=v), 100)
    add("lucid.diagonal:dim1", lambda s, v: s.lib.diagonal(s.grid(3, 4, 5), dim1=v, dim2=0), 2)
    add("lucid.diagonal:dim2", lambda s, v: s.lib.diagonal(s.grid(3, 4, 5), dim1=0, dim2=v), 2)

    # --- two-dim ops ----------------------------------------------------------------------------
    add("lucid.transpose:dim0", lambda s, v: s.lib.transpose(s.grid(2, 3, 4, 5), v, 0), 2)
    add("lucid.transpose:dim1", lambda s, v: s.lib.transpose(s.grid(2, 3, 4, 5), 0, v), 2)
    add("lucid.swapdims:dim0", lambda s, v: s.lib.swapdims(s.grid(2, 3, 4, 5), v, 0), 2)
    add("lucid.swapdims:dim1", lambda s, v: s.lib.swapdims(s.grid(2, 3, 4, 5), 0, v), 2)
    add("lucid.swapaxes:axis0", lambda s, v: s.lib.swapaxes(s.grid(2, 3, 4, 5), v, 0), 2)
    add("lucid.swapaxes:axis1", lambda s, v: s.lib.swapaxes(s.grid(2, 3, 4, 5), 0, v), 2)
    add("lucid.flatten:start_dim", lambda s, v: s.lib.flatten(s.grid(2, 3, 4, 5), start_dim=v), 1)
    add("lucid.flatten:end_dim", lambda s, v: s.lib.flatten(s.grid(2, 3, 4, 5), end_dim=v), 2)
    add("lucid.diag_embed:dim1", lambda s, v: s.lib.diag_embed(s.grid(2, 3), dim1=v, dim2=0), 2)
    add("lucid.diag_embed:dim2", lambda s, v: s.lib.diag_embed(s.grid(2, 3), dim1=0, dim2=v), 2)
    add(
        "lucid.diagonal_scatter:dim1",
        lambda s, v: s.lib.diagonal_scatter(s.grid(3, 4, 5), s.grid(4, 3), dim1=v, dim2=0),
        2,
    )
    add(
        "lucid.diagonal_scatter:dim2",
        lambda s, v: s.lib.diagonal_scatter(s.grid(3, 4, 5), s.grid(4, 3), dim1=0, dim2=v),
        2,
    )
    add("linalg.diagonal:dim1", lambda s, v: s.LA.diagonal(s.grid(3, 4, 5), dim1=v, dim2=0), 2)
    add("linalg.diagonal:dim2", lambda s, v: s.LA.diagonal(s.grid(3, 4, 5), dim1=0, dim2=v), 2)

    # --- offsets, diagonals: the size of the matrix beside the offset ---------------------------
    add("lucid.diag_embed:offset", lambda s, v: s.lib.diag_embed(s.grid(2, 100), offset=v), 100)
    add("lucid.diagflat:offset", lambda s, v: s.lib.diagflat(s.grid(100), offset=v), 100)
    add(
        "lucid.diagonal_scatter:offset",
        lambda s, v: s.lib.diagonal_scatter(s.grid(150, 150), s.grid(50), offset=v),
        100,
    )
    add("linalg.diagonal:offset", lambda s, v: s.LA.diagonal(s.grid(150, 150), offset=v), 100)
    add(
        "lucid.diag:diagonal",
        lambda s, v: (
            s.lib.diag(s.grid(100), diagonal=v),  # builds a matrix: its side is 100 + |v|
            s.lib.diag(s.grid(150, 150), diagonal=v),  # reads a diagonal
        ),
        100,
    )
    add("lucid.tril:diagonal", lambda s, v: s.lib.tril(s.grid(200, 200), diagonal=v), 100)
    add("lucid.triu:diagonal", lambda s, v: s.lib.triu(s.grid(200, 200), diagonal=v), 100)
    add("lucid.tril_indices:row", lambda s, v: s.lib.tril_indices(v, 3, **s.kw), 127)
    add("lucid.tril_indices:col", lambda s, v: s.lib.tril_indices(3, v, **s.kw), 127)
    add("lucid.tril_indices:offset", lambda s, v: s.lib.tril_indices(150, 150, v, **s.kw), 100)
    add("lucid.triu_indices:row", lambda s, v: s.lib.triu_indices(v, 3, **s.kw), 127)
    add("lucid.triu_indices:col", lambda s, v: s.lib.triu_indices(3, v, **s.kw), 127)
    add("lucid.triu_indices:offset", lambda s, v: s.lib.triu_indices(150, 150, v, **s.kw), 100)

    # --- positions, lengths, sizes against a 200-element operand --------------------------------
    add("lucid.narrow:start", lambda s, v: s.lib.narrow(s.grid(200), 0, v, 70), 127)
    add("lucid.narrow:length", lambda s, v: s.lib.narrow(s.grid(200), 0, 100, v), 100)
    add("lucid.select:index", lambda s, v: s.lib.select(s.grid(200), 0, v), 127)
    add(
        "lucid.select_scatter:index",
        lambda s, v: s.lib.select_scatter(s.grid(200), s.grid(1)[0], 0, v),
        127,
    )
    add(
        "lucid.slice_scatter:start",
        lambda s, v: s.lib.slice_scatter(s.grid(200), s.grid(73), 0, v, 200),
        127,
    )
    add(
        "lucid.slice_scatter:end",
        lambda s, v: s.lib.slice_scatter(s.grid(200), s.grid(100), 0, 0, v),
        100,
    )
    add(
        "lucid.slice_scatter:step",
        lambda s, v: s.lib.slice_scatter(s.grid(200), s.grid(2), 0, 0, 200, v),
        100,
    )
    add("lucid.chunk:chunks", lambda s, v: s.lib.chunk(s.grid(200), v), 100)
    add("lucid.unsafe_chunk:chunks", lambda s, v: s.lib.unsafe_chunk(s.grid(200), v), 100)
    add("lucid.topk:k", lambda s, v: s.lib.topk(s.grid(200), k=v), 127)
    add("lucid.kthvalue:k", lambda s, v: s.lib.kthvalue(s.grid(200), k=v), 127)
    add("lucid.diff:n", lambda s, v: s.lib.diff(s.grid(130), n=v), 3)
    add("lucid.rot90:k", lambda s, v: s.lib.rot90(s.grid(3, 4), k=v), 101)
    add("lucid.combinations:r", lambda s, v: s.lib.combinations(s.grid(6), r=v), 2)
    add("lucid.histc:bins", lambda s, v: s.lib.histc(s.grid(500), bins=v, min=0.0, max=4.0), 100)
    add(
        "lucid.bincount:minlength",
        lambda s, v: s.lib.bincount(s.ints(0, 1, 2, 2), minlength=v),
        100,
    )
    add("lucid.round:decimals", lambda s, v: s.lib.round(s.grid(5), decimals=v), 2)
    add(
        "lucid.as_strided:storage_offset",
        lambda s, v: s.lib.as_strided(s.grid(200), (3,), (1,), storage_offset=v),
        127,
    )
    add(
        "lucid.repeat_interleave:output_size",
        lambda s, v: s.lib.repeat_interleave(s.grid(50), 2, dim=0, output_size=v),
        100,
    )
    add("lucid.repeat:repeats", lambda s, v: s.lib.repeat(s.grid(2, 3), v, dim=0), 100, ref=False)
    add("lucid.cov:correction", lambda s, v: s.lib.cov(s.grid(2, 200), correction=v), 1)
    add("lucid.gradient:edge_order", lambda s, v: s.lib.gradient(s.grid(200), edge_order=v)[0], 2)
    add("linalg.matrix_power:n", lambda s, v: s.LA.matrix_power(s.grid(3, 3) * 0.3, v), 100)
    add("special.polygamma:n", lambda s, v: s.SP.polygamma(v, s.grid(5)), 2)
    add("special.multigammaln:p", lambda s, v: s.SP.multigammaln(s.grid(5) + 3.0, v), 2)
    add("linalg.vander:N", lambda s, v: s.LA.vander(s.grid(5) - 2.0, N=v), 100)
    add("linalg.tensorinv:ind", lambda s, v: s.LA.tensorinv(_tensorinv_operand(s), ind=v), 2)

    # --- ``int | Sequence[int]`` dims: the reductions and the movers ----------------------------
    for op in (
        "sum",
        "mean",
        "prod",
        "logsumexp",
        "amax",
        "amin",
        "all",
        "any",
        "nansum",
        "nanmean",
        "count_nonzero",
    ):
        add(f"lucid.{op}:dim", _dim(op), 1)
    add("lucid.squeeze:dim", _dim("squeeze", 3, 1, 5), 1)
    add("linalg.vector_norm:dim", lambda s, v: s.LA.vector_norm(s.grid(3, 4, 5), dim=v), 1)
    add("linalg.norm:dim", lambda s, v: s.LA.norm(s.grid(3, 4, 5), dim=v), 1)
    add("lucid.gradient:dim", lambda s, v: s.lib.gradient(s.grid(3, 4, 5), dim=v)[0], 1)
    add("lucid.roll:shifts", lambda s, v: s.lib.roll(s.grid(3, 4, 5), v, 0), 1)
    add("lucid.roll:dims", lambda s, v: s.lib.roll(s.grid(3, 4, 5), 1, v), 1)
    add("lucid.flip:dims", lambda s, v: s.lib.flip(s.grid(3, 4, 5), v), 1, ref=False)
    add("lucid.moveaxis:source", lambda s, v: s.lib.moveaxis(s.grid(3, 4, 5), v, 0), 1)
    add("lucid.moveaxis:destination", lambda s, v: s.lib.moveaxis(s.grid(3, 4, 5), 0, v), 1)
    add("lucid.movedim:source", lambda s, v: s.lib.movedim(s.grid(3, 4, 5), v, 0), 1)
    add("lucid.movedim:destination", lambda s, v: s.lib.movedim(s.grid(3, 4, 5), 0, v), 1)
    add("lucid.tile:dims", lambda s, v: s.lib.tile(s.grid(3, 4), v), 2, ref=False)
    add("lucid.tensordot:dims", lambda s, v: s.lib.tensordot(s.grid(3, 4), s.grid(4, 3), dims=v), 1)
    add("lucid.reshape:shape", lambda s, v: s.lib.reshape(s.grid(127), v), 127, ref=False)
    add("lucid.view:size", lambda s, v: s.grid(127).view(v), 127, ref=False)
    add("lucid.expand:size", lambda s, v: s.grid(1).expand(v), 127, ref=False)
    add("lucid.broadcast_to:size", lambda s, v: s.lib.broadcast_to(s.grid(1), v), 127, ref=False)
    add("lucid.split:split_size_or_sections", lambda s, v: s.lib.split(s.grid(200), v), 100)
    add("lucid.unsafe_split:split_size", lambda s, v: s.lib.unsafe_split(s.grid(200), v), 100)
    add(
        "lucid.tensor_split:indices_or_sections",
        lambda s, v: s.lib.tensor_split(s.grid(200), v),
        100,
    )
    add("lucid.vsplit:indices_or_sections", lambda s, v: s.lib.vsplit(s.grid(100, 2), v), 100)
    add("lucid.hsplit:indices_or_sections", lambda s, v: s.lib.hsplit(s.grid(2, 100), v), 100)
    add("lucid.dsplit:indices_or_sections", lambda s, v: s.lib.dsplit(s.grid(2, 2, 100), v), 100)
    add("lucid.unravel_index:shape", lambda s, v: s.lib.unravel_index(s.ints(5, 126), v), 127)
    add(
        "lucid.histogramdd:bins",
        lambda s, v: s.lib.histogramdd(s.grid(200, 2), bins=v)[0],
        100,
        ref=False,
    )
    add(
        "lucid.histogram2d:bins",
        lambda s, v: s.lib.histogram2d(s.grid(200), s.grid(200) * 0.5, bins=v)[0],
        100,
        ref=False,
    )

    add("lucid.permute:dims", lambda s, v: s.lib.permute(s.grid(5), v), 0, ref=False)
    add("F.multi_head_attention_forward:num_heads", lambda s, v: _mha(s, num_heads=v)[0], 2)
    add(
        "F.multi_head_attention_forward:embed_dim_to_check", lambda s, v: _mha(s, embed_dim=v)[0], 8
    )
    add("F.max_pool2d:kernel_size", lambda s, v: s.F.max_pool2d(s.grid(1, 1, 8, 8), v), 2)
    add("F.max_pool3d:stride", lambda s, v: s.F.max_pool3d(s.grid(1, 1, 4, 4, 4), 2, stride=v), 2)
    add("F.avg_pool3d:kernel_size", lambda s, v: s.F.avg_pool3d(s.grid(1, 1, 4, 4, 4), v), 2)
    add(
        "F.conv3d:stride",
        lambda s, v: s.F.conv3d(s.grid(1, 2, 4, 4, 4), s.grid(2, 2, 2, 2, 2), stride=v),
        2,
    )
    add(
        "F.conv_transpose2d:stride",
        lambda s, v: s.F.conv_transpose2d(s.grid(1, 2, 4, 4), s.grid(2, 2, 3, 3), stride=v),
        2,
    )
    add(
        "F.max_pool1d_with_indices:kernel_size",
        lambda s, v: s.F.max_pool1d_with_indices(s.grid(1, 1, 8), v)[0],
        2,
    )
    add("F.fold:kernel_size", lambda s, v: s.F.fold(s.grid(1, 4, 9), (4, 4), v), 2)
    add("F.unfold:stride", lambda s, v: s.F.unfold(s.grid(1, 1, 8, 8), 2, stride=v), 2)
    add("F.lp_pool2d:kernel_size", lambda s, v: s.F.lp_pool2d(s.grid(1, 1, 8, 8), 2.0, v), 2)
    add("F.max_unpool1d:kernel_size", lambda s, v: _unpool(s, kernel_size=v), 2)
    add(
        "F.adaptive_max_pool2d:output_size",
        lambda s, v: s.F.adaptive_max_pool2d(s.grid(1, 1, 8, 8), v),
        2,
        ref=False,
    )

    # --- the stft family and the window functions -----------------------------------------------
    add("lucid.stft:n_fft", _stft_call("n_fft"), 100)
    add("lucid.stft:hop_length", _stft_call("hop_length"), 25)
    add("lucid.stft:win_length", _stft_call("win_length"), 100)
    add("lucid.istft:n_fft", _istft_call("n_fft"), 100)
    add("lucid.istft:hop_length", _istft_call("hop_length"), 25)
    add("lucid.istft:win_length", _istft_call("win_length"), 100)
    add("lucid.istft:length", _istft_call("length"), 100)
    for name in ("hann", "hamming", "blackman", "bartlett"):
        add(f"lucid.{name}_window:window_length", _window_fn(f"{name}_window"), 127)
    add("lucid.kaiser_window:window_length", _window_fn("kaiser_window"), 127)
    for name in ("hann", "hamming", "blackman", "bartlett", "cosine", "exponential", "nuttall"):
        add(f"signal.windows.{name}:M", _windowed(name, sym=False), 127)
    add("signal.windows.kaiser:M", _windowed("kaiser", sym=False), 127)
    add("signal.windows.gaussian:M", _windowed("gaussian", sym=False), 127)
    add(
        "signal.windows.general_hamming:M",
        lambda s, v: s.windows.general_hamming(v, alpha=0.5, sym=False, **s.kw),
        127,
    )
    add(
        "signal.windows.general_cosine:M",
        lambda s, v: s.windows.general_cosine(v, a=[0.5, 0.5], sym=False, **s.kw),
        127,
    )
    add(
        "signal.windows.general_gaussian:M",
        lambda s, v: s.windows.general_gaussian(v, 1.5, 7.0, sym=False, **s.kw),
        127,
        ref=False,
    )

    # --- fft: ``n`` / ``s`` / ``dim`` through ``fft/_spec.py`` -----------------------------------
    for op in _FFT_1D:
        add(f"fft.{op}:n", lambda s, v, op=op: getattr(s.lib.fft, op)(s.grid(3, 20), n=v), 20)
        add(f"fft.{op}:dim", lambda s, v, op=op: getattr(s.lib.fft, op)(s.grid(3, 20), dim=v), 1)
    for op in _FFT_ND:
        add(f"fft.{op}:s", lambda s, v, op=op: getattr(s.lib.fft, op)(s.grid(3, 20), s=(v, v)), 8)
        add(
            f"fft.{op}:dim",
            lambda s, v, op=op: getattr(s.lib.fft, op)(s.grid(3, 20), dim=(v, 0)),
            1,
        )
    add("fft.fftfreq:n", lambda s, v: s.lib.fft.fftfreq(v, **s.kw), 100)
    add("fft.rfftfreq:n", lambda s, v: s.lib.fft.rfftfreq(v, **s.kw), 100)
    add("fft.fftshift:dim", lambda s, v: s.lib.fft.fftshift(s.grid(3, 20), dim=v), 1)
    add("fft.ifftshift:dim", lambda s, v: s.lib.fft.ifftshift(s.grid(3, 20), dim=v), 1)

    # --- Tensor methods that have no free function to share a pair with -------------------------
    add("Tensor.size:dim", lambda s, v: s.lib.tensor([s.grid(4, 6).size(v)]), 1)
    add("Tensor.stride:dim", lambda s, v: s.lib.tensor([s.grid(4, 6).stride(v)]), 1)
    add("Tensor.unfold:dimension", lambda s, v: s.grid(4, 6).unfold(v, 2, 1), 1)
    add("Tensor.unfold:size", lambda s, v: s.grid(4, 6).unfold(1, v, 1), 2)
    add("Tensor.unfold:step", lambda s, v: s.grid(4, 6).unfold(1, 2, v), 2)
    add("Tensor.sum_to_size:size", lambda s, v: s.grid(4, 6).sum_to_size(v, 6), 4)
    add("Tensor.new_zeros:size", lambda s, v: s.grid(2).new_zeros((v,)), 100)
    add("Tensor.new_ones:size", lambda s, v: s.grid(2).new_ones((v,)), 100)
    add("Tensor.new_empty:size", lambda s, v: s.grid(2).new_empty((v,)), 100, random=True)
    add("Tensor.polygamma:n", lambda s, v: s.grid(5).polygamma(v), 2)
    add("Tensor.multinomial:num_samples", lambda s, v: s.grid(6).multinomial(v), 3, random=True)

    # --- func and nn.init: integers read in Python code -----------------------------------------
    add(
        "func.vmap:chunk_size",
        lambda s, v: s.lib.func.vmap(lambda a: a * 2, chunk_size=v)(s.grid(5, 2)),
        3,
        ref=False,
    )
    add(
        "func.jacrev:chunk_size",
        lambda s, v: s.lib.func.jacrev(lambda a: a * 2, chunk_size=v)(s.grid(3)),
        2,
        ref=False,
    )
    add(
        "nn.init.dirac_:groups",
        lambda s, v: s.lib.nn.init.dirac_(s.lib.zeros(4, 4, 3, **s.kw), groups=v),
        2,
    )

    # --- spatial ``int | tuple`` arguments: one owner (``_spatial_args._ntuple``) -----------------
    add(
        "F.conv1d:stride",
        lambda s, v: s.F.conv1d(s.grid(1, 2, 200), s.grid(2, 2, 3), stride=v),
        100,
    )
    add(
        "F.conv1d:padding",
        lambda s, v: s.F.conv1d(s.grid(1, 2, 20), s.grid(2, 2, 3), padding=v),
        100,
    )
    add(
        "F.conv1d:dilation",
        lambda s, v: s.F.conv1d(s.grid(1, 2, 300), s.grid(2, 2, 3), dilation=v),
        100,
    )
    add(
        "F.conv2d:stride",
        lambda s, v: s.F.conv2d(s.grid(1, 2, 8, 8), s.grid(2, 2, 3, 3), stride=v),
        2,
    )
    add(
        "F.conv_transpose1d:output_padding",
        lambda s, v: s.F.conv_transpose1d(
            s.grid(1, 2, 8), s.grid(2, 2, 3), stride=100, output_padding=v
        ),
        99,
    )
    add("F.max_pool1d:kernel_size", lambda s, v: s.F.max_pool1d(s.grid(1, 1, 200), v), 100)
    add("F.max_pool1d:stride", lambda s, v: s.F.max_pool1d(s.grid(1, 1, 200), 2, stride=v), 100)
    add(
        "F.max_pool1d:padding",
        lambda s, v: s.F.max_pool1d(s.grid(1, 1, 200), 100, stride=100, padding=v),
        50,
    )
    add("F.max_pool1d:dilation", lambda s, v: s.F.max_pool1d(s.grid(1, 1, 200), 2, dilation=v), 100)
    add("F.avg_pool1d:kernel_size", lambda s, v: s.F.avg_pool1d(s.grid(1, 1, 200), v), 100)
    add("F.avg_pool2d:kernel_size", lambda s, v: s.F.avg_pool2d(s.grid(1, 1, 8, 8), v), 2)
    add(
        "F.adaptive_max_pool1d:output_size",
        lambda s, v: s.F.adaptive_max_pool1d(s.grid(1, 1, 200), v),
        100,
        ref=False,
    )
    add(
        "F.adaptive_avg_pool3d:output_size",
        lambda s, v: s.F.adaptive_avg_pool3d(s.grid(1, 1, 4, 4, 4), v),
        2,
        ref=False,
    )
    add("F.lp_pool1d:kernel_size", lambda s, v: s.F.lp_pool1d(s.grid(1, 1, 200), 2.0, v), 100)
    add("F.unfold:kernel_size", lambda s, v: s.F.unfold(s.grid(1, 1, 8, 8), v), 2)
    add("F.interpolate:size", lambda s, v: s.F.interpolate(s.grid(1, 1, 4), size=v), 100)

    # --- nn.functional ---------------------------------------------------------------------------
    add(
        "F.local_response_norm:size",
        lambda s, v: s.F.local_response_norm(s.grid(1, 200, 3), v),
        127,
    )
    add("F.pixel_shuffle:upscale_factor", lambda s, v: s.F.pixel_shuffle(s.grid(1, 8, 3, 3), v), 2)
    add(
        "F.pixel_unshuffle:downscale_factor",
        lambda s, v: s.F.pixel_unshuffle(s.grid(1, 2, 6, 6), v),
        2,
    )
    add("F.channel_shuffle:groups", lambda s, v: s.F.channel_shuffle(s.grid(1, 8, 3, 3), v), 2)
    add("F.group_norm:num_groups", lambda s, v: s.F.group_norm(s.grid(2, 4, 3), v), 2)
    add("F.one_hot:num_classes", lambda s, v: s.F.one_hot(s.ints(0, 5, 100), num_classes=v), 127)
    add("F.repeat_kv:n_rep", lambda s, v: s.F.repeat_kv(s.grid(1, 2, 3, 4), v), 100, ref=False)
    add(
        "F.sinusoidal_embedding:num_positions",
        lambda s, v: s.F.sinusoidal_embedding(v, 8, **s.kw),
        100,
        ref=False,
    )
    add(
        "F.sinusoidal_embedding:embedding_dim",
        lambda s, v: s.F.sinusoidal_embedding(10, v, **s.kw),
        100,
        ref=False,
    )
    add(
        "F.sinusoidal_embedding_2d:height",
        lambda s, v: s.F.sinusoidal_embedding_2d(v, 3, 8, **s.kw),
        100,
        ref=False,
    )
    add(
        "F.sinusoidal_embedding_2d:width",
        lambda s, v: s.F.sinusoidal_embedding_2d(3, v, 8, **s.kw),
        100,
        ref=False,
    )
    add(
        "F.sinusoidal_embedding_2d:embedding_dim",
        lambda s, v: s.F.sinusoidal_embedding_2d(3, 3, v, **s.kw),
        100,
        ref=False,
    )
    add(
        "F.embedding:padding_idx",
        lambda s, v: s.F.embedding(s.ints(0, 127, 3), s.grid(200, 4), padding_idx=v),
        127,
    )
    add(
        "F.embedding_bag:padding_idx",
        lambda s, v: s.F.embedding_bag(
            s.lib.tensor([[0, 127, 3]], **s.kw), s.grid(200, 4), padding_idx=v
        ),
        127,
    )
    add(
        "F.cross_entropy:ignore_index",
        lambda s, v: s.F.cross_entropy(s.grid(4, 3), s.ints(0, 1, 2, 1), ignore_index=v),
        1,
    )
    add(
        "F.nll_loss:ignore_index",
        lambda s, v: s.F.nll_loss(s.grid(4, 3), s.ints(0, 1, 2, 1), ignore_index=v),
        1,
    )
    add("F.ctc_loss:blank", _ctc_blank, 127)
    add(
        "F.multi_margin_loss:p",
        lambda s, v: s.F.multi_margin_loss(s.grid(4, 3), s.ints(0, 1, 2, 1), p=v),
        2,
    )
    add(
        "F.avg_pool2d:divisor_override",
        lambda s, v: s.F.avg_pool2d(s.grid(1, 1, 4, 4), 2, divisor_override=v),
        3,
    )
    add(
        "F.avg_pool3d:divisor_override",
        lambda s, v: s.F.avg_pool3d(s.grid(1, 1, 4, 4, 4), 2, divisor_override=v),
        3,
    )
    add("F.conv1d:groups", lambda s, v: s.F.conv1d(s.grid(1, 4, 8), s.grid(4, 2, 3), groups=v), 2)
    add(
        "F.conv2d:groups",
        lambda s, v: s.F.conv2d(s.grid(1, 4, 6, 6), s.grid(4, 2, 3, 3), groups=v),
        2,
    )
    add(
        "F.conv3d:groups",
        lambda s, v: s.F.conv3d(s.grid(1, 4, 4, 4, 4), s.grid(4, 2, 2, 2, 2), groups=v),
        2,
    )
    add(
        "F.conv_transpose1d:groups",
        lambda s, v: s.F.conv_transpose1d(s.grid(1, 4, 8), s.grid(4, 2, 3), groups=v),
        2,
    )
    add(
        "F.conv_transpose2d:groups",
        lambda s, v: s.F.conv_transpose2d(s.grid(1, 4, 6, 6), s.grid(4, 2, 3, 3), groups=v),
        2,
    )
    add(
        "F.conv_transpose3d:groups",
        lambda s, v: s.F.conv_transpose3d(s.grid(1, 4, 4, 4, 4), s.grid(4, 2, 2, 2, 2), groups=v),
        2,
    )

    return tuple(pairs)


def _mha(s: Side, *, num_heads: Any = 2, embed_dim: Any = 8) -> Any:
    """``multi_head_attention_forward`` over an ``(L=5, N=2, E=8)`` query, self-attention."""
    q = s.grid(5, 2, 8)
    return s.F.multi_head_attention_forward(
        q,
        q,
        q,
        embed_dim,
        num_heads,
        s.grid(24, 8),
        s.lib.zeros(24, **s.kw),
        None,
        None,
        False,
        0.0,
        s.grid(8, 8),
        s.lib.zeros(8, **s.kw),
        training=False,
        need_weights=False,
    )


def _unpool(s: Side, **kw: Any) -> Any:
    """``max_unpool1d`` of the pooled values and indices of an 8-sample signal."""
    pooled, indices = s.F.max_pool1d(s.grid(1, 1, 8), 2, return_indices=True)
    return s.F.max_unpool1d(pooled, indices, **{"kernel_size": 2, **kw})


def _grad_check(s: Side, check: str, tolerance: str, value: Any) -> Any:
    """``gradcheck`` / ``gradgradcheck`` of a quadratic (central differences are exact on it) with
    ``tolerance`` set to ``value``; the answer, as a 0-d tensor."""
    # on the CPU whatever the cell's device: the check runs in float64, which Metal does not hold
    x = s.lib.tensor([1.0, 2.0, 3.0], dtype=s.lib.float64, requires_grad=True)
    ok = getattr(s.lib.autograd, check)(lambda a: (a * a).sum(), (x,), **{tolerance: value})
    return s.lib.tensor(float(ok))


def _clip_with_norm(s: Side, max_norm: Any) -> Any:
    """``clip_grads_with_norm_`` of one parameter whose gradient is three times its value."""
    p = s.lib.nn.Parameter(s.grid(3, 4))
    p.grad = s.grid(3, 4) * 3.0
    s.lib.nn.utils.clip_grads_with_norm_([p], max_norm, s.lib.tensor(3.0, **s.kw))
    return p.grad


def _pad_packed(s: Side, **kw: Any) -> Any:
    """``pad_packed_sequence`` of two packed sequences (lengths 3 and 2)."""
    rnn = s.lib.nn.utils.rnn
    padded = rnn.pad_sequence([s.grid(3, 2), s.grid(2, 2)], batch_first=True)
    packed = rnn.pack_padded_sequence(padded, [3, 2], batch_first=True)
    return rnn.pad_packed_sequence(packed, batch_first=True, **kw)


def _tensorinv_operand(s: Side) -> Any:
    """A ``(4, 6, 8, 3)`` tensor that ``tensorinv(ind=2)`` can invert: ``4 * 6 == 8 * 3``."""
    n = 24
    eye = s.lib.eye(n, dtype=s.lib.float32, **s.kw)
    return (eye + 0.1 * s.grid(n, n)).reshape(4, 6, 8, 3)


def _ctc_blank(s: Side, v: Any) -> Any:
    log_probs = s.lib.log_softmax(s.grid(6, 1, 130), dim=-1)
    targets = s.lib.tensor([[1, 2, 3]], dtype=s.lib.int64, **s.kw)
    input_lengths = s.lib.tensor([6], dtype=s.lib.int64, **s.kw)
    target_lengths = s.lib.tensor([3], dtype=s.lib.int64, **s.kw)
    return s.F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=v)


def _build_real() -> tuple[Pair, ...]:
    """The real-valued arguments: a threshold, a margin, an exponent, an order, a spacing.

    A real may arrive as a 0-d tensor of any dtype (a half one rounds, an integer one wraps in
    ``x - delta``) or a NumPy scalar; the checks and the arithmetic run on the number it holds.
    ``strict`` marks those read through ``_as_float`` / ``_read_tensor_scalar``, which refuse a
    many-element tensor with ``TypeError``.
    """
    pairs: list[Pair] = []

    def add(key: str, call: Callable[[Side, Any], Any], value: float, **flags: bool) -> None:
        pairs.append(Pair(key, call, value, **flags))

    def losses(s: Side) -> tuple[Any, Any]:
        return s.grid(4, 3), s.grid(4, 3) * 0.5

    add("F.huber_loss:delta", lambda s, v: s.F.huber_loss(*losses(s), delta=v), 0.5, strict=True)
    add(
        "F.smooth_l1_loss:beta",
        lambda s, v: s.F.smooth_l1_loss(*losses(s), beta=v),
        0.5,
        strict=True,
    )
    add(
        "lucid.bernoulli:p",
        lambda s, v: s.lib.bernoulli(s.grid(50), p=v),
        0.5,
        strict=True,
        random=True,
    )
    add("lucid.gradient:spacing", lambda s, v: s.lib.gradient(s.grid(200), spacing=v)[0], 0.5)
    add("linalg.norm:ord", lambda s, v: s.LA.norm(s.grid(3, 4), ord=v), 2.0, ref=False)
    add(
        "linalg.matrix_norm:ord", lambda s, v: s.LA.matrix_norm(s.grid(3, 4), ord=v), 2.0, ref=False
    )
    add(
        "linalg.cond:p",
        lambda s, v: s.LA.cond(s.grid(3, 3) + s.lib.eye(3, **s.kw), p=v),
        2.0,
        ref=False,
    )
    add("linalg.vector_norm:ord", lambda s, v: s.LA.vector_norm(s.grid(3, 4), ord=v), 3.0)
    add("F.leaky_relu:negative_slope", lambda s, v: s.F.leaky_relu(s.grid(5) - 2.0, v), 0.5)
    add("F.elu:alpha", lambda s, v: s.F.elu(s.grid(5) - 2.0, alpha=v), 0.5)
    add("F.celu:alpha", lambda s, v: s.F.celu(s.grid(5) - 2.0, alpha=v), 0.5)
    add("F.softplus:beta", lambda s, v: s.F.softplus(s.grid(5), beta=v), 0.5)
    add("F.softplus:threshold", lambda s, v: s.F.softplus(s.grid(5), threshold=v), 2.0)
    add("F.hardtanh:min_val", lambda s, v: s.F.hardtanh(s.grid(5) - 2.0, min_val=v), 0.5)
    add("F.hardtanh:max_val", lambda s, v: s.F.hardtanh(s.grid(5) - 2.0, max_val=v), 0.5)
    add("F.softshrink:lambd", lambda s, v: s.F.softshrink(s.grid(5) - 2.0, lambd=v), 0.5)
    add("F.hardshrink:lambd", lambda s, v: s.F.hardshrink(s.grid(5) - 2.0, lambd=v), 0.5)
    add("F.threshold:threshold", lambda s, v: s.F.threshold(s.grid(5), v, 0.0), 2.0)
    add("F.threshold:value", lambda s, v: s.F.threshold(s.grid(5), 2.0, v), 0.5, ref=False)
    add("F.rrelu:lower", lambda s, v: s.F.rrelu(s.grid(5) - 2.0, lower=v, upper=0.75), 0.25)
    add("F.rrelu:upper", lambda s, v: s.F.rrelu(s.grid(5) - 2.0, lower=0.125, upper=v), 0.25)
    add("F.dropout:p", lambda s, v: s.F.dropout(s.grid(50), p=v, training=True), 0.5, random=True)
    add("F.layer_norm:eps", lambda s, v: s.F.layer_norm(s.grid(2, 5), (5,), eps=v), 0.5)
    add("F.group_norm:eps", lambda s, v: s.F.group_norm(s.grid(2, 4, 3), 2, eps=v), 0.5)
    add("F.rms_norm:eps", lambda s, v: s.F.rms_norm(s.grid(2, 5), (5,), eps=v), 0.5)
    add("F.normalize:p", lambda s, v: s.F.normalize(s.grid(2, 5), p=v), 2.0)
    add("F.normalize:eps", lambda s, v: s.F.normalize(s.grid(2, 5), eps=v), 0.5)
    add(
        "F.pairwise_distance:p",
        lambda s, v: s.F.pairwise_distance(s.grid(2, 5), s.grid(2, 5) * 0.5, p=v),
        2.0,
    )
    add(
        "F.pairwise_distance:eps",
        lambda s, v: s.F.pairwise_distance(s.grid(2, 5), s.grid(2, 5) * 0.5, eps=v),
        0.5,
    )
    add(
        "F.cosine_similarity:eps",
        lambda s, v: s.F.cosine_similarity(s.grid(2, 5), s.grid(2, 5) * 0.5, eps=v),
        0.5,
    )
    add("F.pdist:p", lambda s, v: s.F.pdist(s.grid(4, 3), p=v), 2.0)
    add("lucid.cdist:p", lambda s, v: s.lib.cdist(s.grid(4, 3), s.grid(5, 3) * 0.5, p=v), 2.0)
    add("lucid.dist:p", lambda s, v: s.lib.dist(s.grid(4, 3), s.grid(4, 3) * 0.5, p=v), 2.0)
    add("lucid.renorm:p", lambda s, v: s.lib.renorm(s.grid(3, 4), p=v, dim=0, maxnorm=1.0), 2.0)
    add("lucid.renorm:maxnorm", lambda s, v: s.lib.renorm(s.grid(3, 4), p=2, dim=0, maxnorm=v), 2.0)
    add(
        "F.triplet_margin_loss:margin",
        lambda s, v: s.F.triplet_margin_loss(
            s.grid(2, 5), s.grid(2, 5) * 0.5, s.grid(2, 5) * 0.25, margin=v
        ),
        0.5,
    )
    add(
        "F.margin_ranking_loss:margin",
        lambda s, v: s.F.margin_ranking_loss(
            s.grid(4), s.grid(4) * 0.5, s.lib.ones(4, **s.kw), margin=v
        ),
        0.5,
    )
    add(
        "F.hinge_embedding_loss:margin",
        lambda s, v: s.F.hinge_embedding_loss(s.grid(4), s.lib.ones(4, **s.kw), margin=v),
        0.5,
    )
    add(
        "F.multi_margin_loss:margin",
        lambda s, v: s.F.multi_margin_loss(s.grid(4, 3), s.ints(0, 1, 2, 1), margin=v),
        0.5,
    )
    add(
        "F.cross_entropy:label_smoothing",
        lambda s, v: s.F.cross_entropy(s.grid(4, 3), s.ints(0, 1, 2, 1), label_smoothing=v),
        0.5,
    )
    add(
        "F.poisson_nll_loss:eps",
        lambda s, v: s.F.poisson_nll_loss(s.grid(4), s.grid(4) * 0.5, eps=v),
        0.5,
    )
    add(
        "F.gaussian_nll_loss:eps",
        lambda s, v: s.F.gaussian_nll_loss(s.grid(4), s.grid(4) * 0.5, s.grid(4), eps=v),
        0.5,
    )
    add(
        "F.local_response_norm:alpha",
        lambda s, v: s.F.local_response_norm(s.grid(1, 4, 3), 2, alpha=v),
        0.5,
    )
    add(
        "F.local_response_norm:beta",
        lambda s, v: s.F.local_response_norm(s.grid(1, 4, 3), 2, beta=v),
        0.5,
    )
    add(
        "F.local_response_norm:k",
        lambda s, v: s.F.local_response_norm(s.grid(1, 4, 3), 2, k=v),
        2.0,
    )
    add(
        "F.gumbel_softmax:tau",
        lambda s, v: s.F.gumbel_softmax(s.grid(2, 4), tau=v),
        0.5,
        random=True,
    )
    add("lucid.isclose:rtol", lambda s, v: s.lib.isclose(s.grid(5), s.grid(5) * 1.01, rtol=v), 0.5)
    add("lucid.isclose:atol", lambda s, v: s.lib.isclose(s.grid(5), s.grid(5) * 1.01, atol=v), 0.5)
    add("lucid.logit:eps", lambda s, v: s.lib.logit(s.grid(5) * 0.25, eps=v), 0.25)
    add("lucid.trapezoid:dx", lambda s, v: s.lib.trapezoid(s.grid(50), dx=v), 0.5)
    add(
        "lucid.cumulative_trapezoid:dx",
        lambda s, v: s.lib.cumulative_trapezoid(s.grid(50), dx=v),
        0.5,
    )
    add(
        "lucid.index_fill:value",
        lambda s, v: s.lib.index_fill(s.grid(3, 4), 1, s.ints(0, 2), v),
        0.5,
    )
    add(
        "lucid.masked_fill:value",
        lambda s, v: s.lib.masked_fill(s.grid(3, 4), s.grid(3, 4) > 2.0, v),
        0.5,
    )
    add("lucid.histc:min", lambda s, v: s.lib.histc(s.grid(50), bins=10, min=v, max=4.0), 0.5)
    add("lucid.histc:max", lambda s, v: s.lib.histc(s.grid(50), bins=10, min=0.0, max=v), 4.0)
    add("lucid.kaiser_window:beta", lambda s, v: s.lib.kaiser_window(16, True, beta=v, **s.kw), 2.0)
    add(
        "lucid.hamming_window:alpha",
        lambda s, v: s.lib.hamming_window(16, True, alpha=v, **s.kw),
        0.5,
    )
    add(
        "lucid.hamming_window:beta",
        lambda s, v: s.lib.hamming_window(16, True, 0.54, v, **s.kw),
        0.5,
    )
    add(
        "F.scaled_dot_product_attention:scale",
        lambda s, v: s.F.scaled_dot_product_attention(
            s.grid(1, 2, 3), s.grid(1, 2, 3), s.grid(1, 2, 3), scale=v
        ),
        0.5,
    )
    add(
        "F.scaled_dot_product_attention:dropout_p",
        lambda s, v: s.F.scaled_dot_product_attention(
            s.grid(1, 2, 3), s.grid(1, 2, 3), s.grid(1, 2, 3), dropout_p=v
        ),
        0.0,
        random=True,
    )

    def fill(s: Side, init: str, *args: Any, **kwargs: Any) -> Any:
        """``nn.init.<init>`` of a fresh ``(8, 6)`` weight."""
        return getattr(s.lib.nn.init, init)(s.lib.zeros(8, 6, **s.kw), *args, **kwargs)

    add("nn.init.constant_:val", lambda s, v: fill(s, "constant_", v), 0.5)
    add("nn.init.normal_:mean", lambda s, v: fill(s, "normal_", mean=v), 0.5, random=True)
    add("nn.init.normal_:std", lambda s, v: fill(s, "normal_", std=v), 0.5, random=True)
    add("nn.init.uniform_:a", lambda s, v: fill(s, "uniform_", a=v, b=2.0), 0.5, random=True)
    add("nn.init.uniform_:b", lambda s, v: fill(s, "uniform_", a=-1.0, b=v), 0.5, random=True)
    add(
        "nn.init.trunc_normal_:mean",
        lambda s, v: fill(s, "trunc_normal_", mean=v),
        0.5,
        random=True,
    )
    add("nn.init.trunc_normal_:std", lambda s, v: fill(s, "trunc_normal_", std=v), 0.5, random=True)
    add(
        "nn.init.trunc_normal_:a",
        lambda s, v: fill(s, "trunc_normal_", a=v, b=2.0),
        -1.0,
        random=True,
    )
    add(
        "nn.init.trunc_normal_:b",
        lambda s, v: fill(s, "trunc_normal_", a=-2.0, b=v),
        1.0,
        random=True,
    )
    add(
        "nn.init.xavier_uniform_:gain",
        lambda s, v: fill(s, "xavier_uniform_", gain=v),
        0.5,
        random=True,
    )
    add(
        "nn.init.xavier_normal_:gain",
        lambda s, v: fill(s, "xavier_normal_", gain=v),
        0.5,
        random=True,
    )
    add("nn.init.orthogonal_:gain", lambda s, v: fill(s, "orthogonal_", gain=v), 0.5, random=True)
    add("nn.init.sparse_:sparsity", lambda s, v: fill(s, "sparse_", v), 0.5, random=True)
    add("nn.init.sparse_:std", lambda s, v: fill(s, "sparse_", 0.5, std=v), 0.5, random=True)

    def grad_of(s: Side) -> Any:
        """A parameter with a gradient three times its value, for the clipping pairs."""
        p = s.lib.nn.Parameter(s.grid(3, 4))
        p.grad = s.grid(3, 4) * 3.0
        return p

    def clipped(s: Side, clip: str, *args: Any) -> Any:
        p = grad_of(s)
        getattr(s.lib.nn.utils, clip)([p], *args)
        return p.grad

    add("nn.utils.clip_grad_value_:clip_value", lambda s, v: clipped(s, "clip_grad_value_", v), 0.5)
    add("nn.utils.clip_grad_norm_:max_norm", lambda s, v: clipped(s, "clip_grad_norm_", v), 0.5)
    add(
        "nn.utils.clip_grad_norm_:norm_type",
        lambda s, v: clipped(s, "clip_grad_norm_", 0.5, v),
        2.0,
    )
    add("fft.fftfreq:d", lambda s, v: s.lib.fft.fftfreq(8, d=v, **s.kw), 0.5, strict=True)
    add("fft.rfftfreq:d", lambda s, v: s.lib.fft.rfftfreq(8, d=v, **s.kw), 0.5, strict=True)
    add("Tensor.fill_:value", lambda s, v: s.grid(4, 6).clone().fill_(v), 0.5)
    add("Tensor.new_full:fill_value", lambda s, v: s.grid(2).new_full((3,), v), 0.5)
    for param in ("nan", "posinf", "neginf"):
        add(
            f"Tensor.nan_to_num_:{param}",
            lambda s, v, param=param: s.grid(4, 6).clone().nan_to_num_(**{param: v}),
            0.5,
        )
    for name, args in (
        ("normal_", ("mean", "std")),
        ("log_normal_", ("mean", "std")),
        ("cauchy_", ("median", "sigma")),
        ("exponential_", ("lambd",)),
        ("geometric_", ("p",)),
    ):
        for arg in args:
            add(
                f"Tensor.{name}:{arg}",
                lambda s, v, name=name, arg=arg: getattr(s.grid(4, 6).clone(), name)(**{arg: v}),
                0.5,
                random=True,
            )
    # ``from_`` is positional-only (the reference spells it ``from``, a keyword)
    add(
        "Tensor.uniform_:from_",
        lambda s, v: s.grid(4, 6).clone().uniform_(v, 3.0),
        0.5,
        random=True,
    )
    add("Tensor.uniform_:to", lambda s, v: s.grid(4, 6).clone().uniform_(0.0, v), 0.5, random=True)
    add(
        "nn.utils.get_total_norm:norm_type",
        lambda s, v: s.lib.nn.utils.get_total_norm([s.grid(3, 4)], norm_type=v),
        2.0,
    )
    add("nn.utils.clip_grads_with_norm_:max_norm", lambda s, v: _clip_with_norm(s, v), 0.5)
    add(
        "nn.utils.pad_sequence:padding_value",
        lambda s, v: s.lib.nn.utils.rnn.pad_sequence([s.grid(3), s.grid(2)], padding_value=v),
        0.5,
    )
    add(
        "nn.utils.pad_packed_sequence:padding_value",
        lambda s, v: _pad_packed(s, padding_value=v)[0],
        0.5,
    )
    add(
        "nn.utils.fuse_conv_bn_weights:bn_eps",
        lambda s, v: s.lib.nn.utils.fuse_conv_bn_weights(
            s.grid(4, 3, 2, 2), s.grid(4), s.grid(4), s.grid(4) + 1.0, v, s.grid(4), s.grid(4)
        )[0],
        0.5,
    )
    add(
        "nn.utils.fuse_linear_bn_weights:bn_eps",
        lambda s, v: s.lib.nn.utils.fuse_linear_bn_weights(
            s.grid(4, 3), s.grid(4), s.grid(4), s.grid(4) + 1.0, v, s.grid(4), s.grid(4)
        )[0],
        0.5,
    )
    for check in ("gradcheck", "gradgradcheck"):
        for tolerance in ("eps", "atol", "rtol"):
            add(
                f"autograd.{check}:{tolerance}",
                lambda s, v, check=check, tolerance=tolerance: _grad_check(s, check, tolerance, v),
                0.5,
            )
    add("lucid.arange:start", lambda s, v: s.lib.arange(v, 4.0, 0.5, **s.kw), 0.5)
    add("lucid.arange:end", lambda s, v: s.lib.arange(0.5, v, 0.5, **s.kw), 4.0)
    add("lucid.arange:step", lambda s, v: s.lib.arange(0.0, 4.0, v, **s.kw), 0.5)
    add("lucid.linspace:start", lambda s, v: s.lib.linspace(v, 4.0, 5, **s.kw), 0.5)
    add("lucid.linspace:end", lambda s, v: s.lib.linspace(0.5, v, 5, **s.kw), 4.0)
    add("lucid.logspace:start", lambda s, v: s.lib.logspace(v, 2.0, 5, **s.kw), 0.5)
    add("lucid.logspace:end", lambda s, v: s.lib.logspace(0.5, v, 5, **s.kw), 2.0)
    add("lucid.logspace:base", lambda s, v: s.lib.logspace(0.0, 2.0, 5, base=v, **s.kw), 2.0)
    add("signal.windows.kaiser:beta", lambda s, v: s.windows.kaiser(16, beta=v, **s.kw), 2.0)
    add("signal.windows.gaussian:std", lambda s, v: s.windows.gaussian(16, std=v, **s.kw), 2.0)
    add(
        "signal.windows.exponential:tau", lambda s, v: s.windows.exponential(16, tau=v, **s.kw), 2.0
    )
    add(
        "signal.windows.exponential:center",
        lambda s, v: s.windows.exponential(16, center=v, tau=2.0, sym=False, **s.kw),
        2.0,
    )
    add(
        "signal.windows.general_hamming:alpha",
        lambda s, v: s.windows.general_hamming(16, alpha=v, **s.kw),
        0.5,
    )
    add(
        "signal.windows.general_gaussian:p",
        lambda s, v: s.windows.general_gaussian(16, v, 7.0, **s.kw),
        1.5,
        ref=False,
    )
    add(
        "signal.windows.general_gaussian:sig",
        lambda s, v: s.windows.general_gaussian(16, 1.5, v, **s.kw),
        4.0,
        ref=False,
    )
    add(
        "F.embedding:max_norm",
        lambda s, v: s.F.embedding(s.ints(0, 1), s.grid(4, 3), max_norm=v),
        2.0,
    )
    add(
        "F.embedding:norm_type",
        lambda s, v: s.F.embedding(s.ints(0, 1), s.grid(4, 3), max_norm=1.0, norm_type=v),
        2.0,
    )
    add(
        "F.batch_norm:eps",
        lambda s, v: s.F.batch_norm(s.grid(4, 3), None, None, eps=v, training=True),
        0.5,
    )
    add(
        "F.batch_norm:momentum",
        lambda s, v: s.F.batch_norm(
            s.grid(4, 3), s.lib.zeros(3, **s.kw), s.lib.ones(3, **s.kw), momentum=v, training=True
        ),
        0.5,
    )
    add("F.instance_norm:eps", lambda s, v: s.F.instance_norm(s.grid(2, 3, 4), eps=v), 0.5)
    add("F.lp_pool1d:norm_type", lambda s, v: s.F.lp_pool1d(s.grid(1, 1, 8), v, 2), 2.0)
    add(
        "F.alpha_dropout:p",
        lambda s, v: s.F.alpha_dropout(s.grid(50), p=v, training=True),
        0.5,
        random=True,
    )
    add(
        "F.dropout2d:p",
        lambda s, v: s.F.dropout2d(s.grid(1, 4, 3, 3), p=v, training=True),
        0.5,
        random=True,
    )
    add(
        "F.cosine_embedding_loss:margin",
        lambda s, v: s.F.cosine_embedding_loss(
            s.grid(2, 5), s.grid(2, 5) * 0.5, s.lib.ones(2, **s.kw) * -1.0, margin=v
        ),
        0.5,
    )
    add(
        "F.triplet_margin_loss:p",
        lambda s, v: s.F.triplet_margin_loss(
            s.grid(2, 5), s.grid(2, 5) * 0.5, s.grid(2, 5) * 0.25, p=v
        ),
        2.0,
    )
    add(
        "F.triplet_margin_loss:eps",
        lambda s, v: s.F.triplet_margin_loss(
            s.grid(2, 5), s.grid(2, 5) * 0.5, s.grid(2, 5) * 0.25, eps=v
        ),
        0.5,
    )
    add(
        "F.gumbel_softmax:eps",
        lambda s, v: s.F.gumbel_softmax(s.grid(2, 4), eps=v),
        0.5,
        random=True,
    )
    add(
        "F.instance_norm:momentum",
        lambda s, v: s.F.instance_norm(
            s.grid(2, 3, 4),
            s.lib.zeros(3, **s.kw),
            s.lib.ones(3, **s.kw),
            use_input_stats=True,
            momentum=v,
        ),
        0.5,
    )
    add(
        "linalg.lstsq:rcond",
        lambda s, v: s.LA.lstsq(s.grid(4, 3), s.grid(4, 2), rcond=v).solution,
        2.0**-10,
    )
    add(
        "lucid.allclose:rtol",
        lambda s, v: s.lib.tensor(s.lib.allclose(s.grid(5), s.grid(5) * 1.01, rtol=v)),
        0.5,
    )
    add(
        "lucid.allclose:atol",
        lambda s, v: s.lib.tensor(s.lib.allclose(s.grid(5), s.grid(5) * 1.01, atol=v)),
        0.5,
    )
    return tuple(pairs)


PAIRS: tuple[Pair, ...] = _build()
REAL_PAIRS: tuple[Pair, ...] = _build_real()
