"""Which side of a kink takes the gradient, for every piecewise function (LCD-1213).

One table: each public piecewise function of ``nn.functional`` and the elementwise
ops, probed at its kinks, at ``nan`` and at ``±inf``, against the reference, eager
and ``create_graph``.  :func:`test_every_public_op_is_classified` takes its names
from ``F.__all__``, the op registry and the elementwise composites, so a new one
needs a row here or an entry, with the reason, in :data:`_NOT_PROBED`.

Every tensor holds 64 elements on purpose.  The reference has a vectorised kernel
and a scalar one for the tail, and at a ``nan`` input they disagree.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import pytest

import lucid
import lucid.nn.functional as F
from lucid._ops._registry import _REGISTRY
from lucid._ops.composite import elementwise

_NAN = float("nan")
_INF = float("inf")


def _full(*values: float) -> list[float]:
    return (list(values) * 64)[:64]


# Every kink of the table: 0 of either sign, ±0.5, ±1, ±3, 6, and 20 (softplus).
_POINTS = _full(
    0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.0, -3.0, 6.0, 20.0, 2.0, -2.0, 0.25, _NAN, _INF, -_INF
)
_FINITE = _full(0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.0, -3.0, 6.0, 20.0, 2.0, -2.0, 0.25, 7.0)
_ZEROS = _full(0.0)
_UNIT = _full(0.0, 1.0, 0.5, 0.25, _NAN)
_SIGNS = _full(1.0, 1.0, -1.0, -1.0, 1.0)
_LABELS = [[0, 3, -1, 0, 0, 0, 0, 0]] * 8

# ``call(fw, x, *others)`` gets the framework's top-level module; ``x`` and the
# others are leaves, and the gradient of each is compared.
_Call = Callable[..., object]


@dataclass(frozen=True)
class _Row:
    call: _Call
    inputs: tuple[list[float], ...]
    names: tuple[str, ...]


def _row(call: _Call, *inputs: list[float], names: str) -> _Row:
    return _Row(call, inputs or (_POINTS,), tuple(names.split()))


def _f(fw: ModuleType, name: str) -> Callable[..., object]:
    return getattr(fw.nn.functional, name)


def _unary(name: str, *args: object) -> _Row:
    return _row(lambda fw, x: _f(fw, name)(x, *args), names=name)


def _in_place(name: str, *args: object) -> _Row:
    return _row(lambda fw, x: _f(fw, name)(x.clone(), *args), names=name)


def _top(name: str, *args: object) -> _Row:
    return _row(lambda fw, x: getattr(fw, name)(x, *args), names=name)


def _like(fw: ModuleType, x: object, values: object, dtype: str | None = None) -> object:
    kind = x.dtype if dtype is None else getattr(fw, dtype)
    return fw.tensor(values, dtype=kind, device=x.device)


_TABLE: dict[str, _Row] = {
    # ── activations ──────────────────────────────────────────────────────────
    **{
        name: _unary(name)
        for name in (
            "relu leaky_relu elu celu selu relu6 hardswish hardsigmoid hardtanh "
            "hardshrink softshrink softplus softsign rrelu"
        ).split()
    },
    **{
        name: _in_place(name)
        for name in "relu_ elu_ celu_ selu_ leaky_relu_ hardtanh_ rrelu_".split()
    },
    "threshold": _unary("threshold", 0.5, 0.0),
    "threshold_": _in_place("threshold_", 0.5, 0.0),
    "prelu": _row(lambda fw, x, w: _f(fw, "prelu")(x, w), _POINTS, [0.25], names="prelu"),
    "prelu-channels": _row(
        lambda fw, x, w: _f(fw, "prelu")(x.reshape(8, 8), w),
        _POINTS,
        [0.25, -0.5, 0.0, 1.0] * 2,
        names="prelu",
    ),
    # ── distances and norms ──────────────────────────────────────────────────
    "normalize": _row(
        lambda fw, x: _f(fw, "normalize")(x.reshape(8, 8)), _ZEROS, names="normalize"
    ),
    "cosine_similarity": _row(
        lambda fw, x, y: _f(fw, "cosine_similarity")(x.reshape(8, 8), y.reshape(8, 8)),
        _ZEROS,
        _full(1.0),
        names="cosine_similarity",
    ),
    "pairwise_distance": _row(
        lambda fw, x, y: _f(fw, "pairwise_distance")(
            x.reshape(8, 8), y.reshape(8, 8), p=1.0, eps=0.0
        ),
        _FINITE,
        _ZEROS,
        names="pairwise_distance",
    ),
    "pdist": _row(
        lambda fw, x: _f(fw, "pdist")(x.reshape(8, 8), p=1.0),
        _full(1.0, 1.0, 0.0, -0.0, 2.0, -2.0, 2.0, 2.0, 0.5),
        names="pdist",
    ),
    # ── pooling: which of two tied elements is the maximum ────────────────────
    **{
        name: _row(
            lambda fw, x, name=name, shape=shape, args=args: _f(fw, name)(x.reshape(*shape), *args),
            _full(1.0, 1.0, 0.0, -0.0, 2.0, -2.0, 2.0, 2.0),
            names=name,
        )
        for name, shape, args in (
            ("max_pool1d", (1, 1, 64), (2,)),
            ("max_pool2d", (1, 1, 8, 8), (2,)),
            ("max_pool3d", (1, 1, 4, 4, 4), (2,)),
            ("adaptive_max_pool1d", (1, 1, 64), (16,)),
            ("adaptive_max_pool2d", (1, 1, 8, 8), (2,)),
            ("adaptive_max_pool3d", (1, 1, 4, 4, 4), (2,)),
        )
    },
    # ── losses ───────────────────────────────────────────────────────────────
    "l1_loss": _row(
        lambda fw, x, t: _f(fw, "l1_loss")(x, t, reduction="sum"), _POINTS, _ZEROS, names="l1_loss"
    ),
    "smooth_l1_loss": _row(
        lambda fw, x, t: _f(fw, "smooth_l1_loss")(x, t, reduction="sum"),
        _POINTS,
        _ZEROS,
        names="smooth_l1_loss",
    ),
    "huber_loss": _row(
        lambda fw, x, t: _f(fw, "huber_loss")(x, t, reduction="sum"),
        _POINTS,
        _ZEROS,
        names="huber_loss",
    ),
    # Finite points: at ``±inf`` the reference's slope is ``inf / inf``.
    "soft_margin_loss": _row(
        lambda fw, x: _f(fw, "soft_margin_loss")(x, _like(fw, x, _SIGNS), reduction="sum"),
        _FINITE,
        names="soft_margin_loss",
    ),
    "binary_cross_entropy": _row(
        lambda fw, x: _f(fw, "binary_cross_entropy")(
            x, _like(fw, x, _full(0.0, 1.0, 1.0)), reduction="sum"
        ),
        _full(0.0, 1.0, 0.5, 0.25),
        names="binary_cross_entropy",
    ),
    "binary_cross_entropy_with_logits": _row(
        lambda fw, x: _f(fw, "binary_cross_entropy_with_logits")(
            x, _like(fw, x, _UNIT), reduction="sum"
        ),
        _FINITE,
        names="binary_cross_entropy_with_logits",
    ),
    # The input's slope only: at a target of 0 the reference's slope in the target
    # is nan and Lucid's is finite.
    "kl_div": _row(
        lambda fw, x: _f(fw, "kl_div")(x, _like(fw, x, _full(0.0, 1.0)), reduction="sum"),
        _FINITE,
        names="kl_div",
    ),
    "gaussian_nll_loss": _row(
        lambda fw, x, v: _f(fw, "gaussian_nll_loss")(x, _like(fw, x, _ZEROS), v),
        _FINITE,
        _full(0.0, 1e-6, 1.0, 2.0),
        names="gaussian_nll_loss",
    ),
    "margin_ranking_loss": _row(
        lambda fw, x, y: _f(fw, "margin_ranking_loss")(
            x, y, _like(fw, x, _SIGNS), margin=0.5, reduction="sum"
        ),
        _POINTS,
        _ZEROS,
        names="margin_ranking_loss",
    ),
    "hinge_embedding_loss": _row(
        lambda fw, x: _f(fw, "hinge_embedding_loss")(x, _like(fw, x, _SIGNS), reduction="sum"),
        names="hinge_embedding_loss",
    ),
    "cosine_embedding_loss": _row(
        lambda fw, a, b: _f(fw, "cosine_embedding_loss")(
            a.reshape(32, 2), b.reshape(32, 2), _like(fw, a, [-1.0] * 32), reduction="sum"
        ),
        _full(1.0, 0.0, _NAN, 0.0),
        _full(0.0, 1.0),
        names="cosine_embedding_loss",
    ),
    **{
        name: _row(
            lambda fw, a, p, n, name=name: _f(fw, name)(
                a.reshape(64, 1), p.reshape(64, 1), n.reshape(64, 1), reduction="sum"
            ),
            _full(0.0, _NAN),
            _full(1.0, 2.0, 0.5),
            _full(2.0, 1.0, 1.5),
            names=name,
        )
        for name in ("triplet_margin_loss", "triplet_margin_with_distance_loss")
    },
    **{
        f"multi_margin_loss-p{p}": _row(
            lambda fw, x, p=p: _f(fw, "multi_margin_loss")(
                x.reshape(8, 8),
                _like(fw, x, [0, 1, 0, 0, 0, 1, 3, 7], "int64"),
                p=p,
                reduction="sum",
            ),
            names="multi_margin_loss",
        )
        for p in (1, 2)
    },
    "multilabel_margin_loss": _row(
        lambda fw, x: _f(fw, "multilabel_margin_loss")(
            x.reshape(8, 8), _like(fw, x, _LABELS, "int64"), reduction="sum"
        ),
        names="multilabel_margin_loss",
    ),
    # ── elementwise ──────────────────────────────────────────────────────────
    **{
        name: _top(name)
        for name in (
            "abs absolute sign floor ceil round trunc fix frac nan_to_num sgn sinc"
        ).split()
    },
    "clip": _top("clip", -1.0, 1.0),
    "clamp": _top("clamp", -1.0, 1.0),
    "clamp_min": _top("clamp_min", 0.5),
    "clamp_max": _top("clamp_max", 0.5),
    **{
        name: _row(
            lambda fw, x, y, name=name: getattr(fw, name)(x, y),
            _POINTS,
            _full(0.0, 0.0, 1.0, 1.0, -1.0, 0.5, _NAN),
            names=name,
        )
        for name in "maximum minimum fmax fmin".split()
    },
    **{
        name: _row(lambda fw, x, name=name: getattr(fw, name)(x, _like(fw, x, 1.0)), names=name)
        for name in "fmod remainder".split()
    },
    "heaviside": _row(
        lambda fw, x: x * fw.heaviside(x.detach(), _like(fw, x, 0.5)), names="heaviside"
    ),
    # Finite points: at ``nan`` and ``±inf`` the reference's slope is nan.
    "copysign": _row(lambda fw, x: fw.copysign(x, _like(fw, x, -1.0)), _FINITE, names="copysign"),
    # Without ``(0, 0)``, where the reference's slope in ``y`` is ``0 / 0``.
    "xlogy": _row(
        lambda fw, x, y: fw.xlogy(x, y),
        _full(0.0, 1.0, 1.0, 0.0),
        _full(2.0, 0.0, 0.5, 3.0),
        names="xlogy",
    ),
    "hypot": _row(lambda fw, x, y: fw.hypot(x, y), _full(1.0, -1.0, 3.0), _ZEROS, names="hypot"),
    **{
        name: _row(
            lambda fw, x, name=name: getattr(fw, name)(x),
            _full(1.0, -0.0, 0.0, 2.0, 2.0),
            names=name,
        )
        for name in "max min amax amin".split()
    },
    **{
        name: _row(
            lambda fw, x, name=name: getattr(fw, name)(x.reshape(8, 8), 1)[0],
            _full(1.0, 2.0, 2.0, -0.0, 0.0),
            names=name,
        )
        for name in "cummax cummin".split()
    },
}

# Public names with no row, grouped by the reason.
_NOT_PROBED: dict[str, str] = {
    "the registry's spelling of F.hardsigmoid and F.hardswish, probed there": (
        "hard_sigmoid hard_swish"
    ),
    "smooth on its domain": (
        "add sub mul div pow multiply subtract divide true_divide neg negative rsub exp exp2 "
        "expm1 log log2 log10 log1p sqrt rsqrt square reciprocal sin cos tan arcsin arccos "
        "arctan asin acos atan arctan2 atan2 sinh cosh tanh arccosh acosh arcsinh asinh arctanh "
        "atanh erf erfc erfinv sigmoid silu gelu mish logit lgamma digamma i0 deg2rad rad2deg "
        "ldexp frexp float_power logaddexp logaddexp2 nextafter logsumexp softmax log_softmax "
        "softmin logsigmoid tanhshrink glu gumbel_softmax sum mean prod var std cumsum cumprod "
        "trace matmul mm bmm dot inner outer kron tensordot linear bilinear fused_linear_gelu "
        "conv1d conv2d conv3d conv_transpose1d conv_transpose2d conv_transpose3d batch_norm "
        "layer_norm group_norm rms_norm instance_norm local_response_norm avg_pool1d avg_pool2d "
        "avg_pool3d adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d cross_entropy "
        "nll_loss mse_loss poisson_nll_loss ctc_loss multilabel_soft_margin_loss "
        "scaled_dot_product_attention multi_head_attention_forward apply_rotary_emb affine_grid"
    ),
    "moves, selects or repeats elements; the slope is 1 where an element lands": (
        "ravel contiguous reshape view t squeeze squeeze_all unsqueeze flatten unflatten permute "
        "transpose swapaxes movedim broadcast_to expand expand_dims as_strided repeat "
        "repeat_method repeat_interleave repeat_interleave_method tile flip fliplr flipud roll tril triu gather scatter "
        "scatter_add take index_select narrow masked_fill masked_select where diagonal "
        "concatenate concat stack hstack vstack row_stack split split_method chunk unbind "
        "meshgrid cartesian_prod nonzero unique unique_consecutive sort argsort topk kthvalue "
        "detach clone pad unfold fold pixel_shuffle pixel_unshuffle channel_shuffle repeat_kv "
        "max_unpool1d max_unpool2d max_unpool3d real imag complex conj embedding embedding_bag "
        "positive"
    ),
    "no gradient": (
        "argmax argmin not_equal greater greater_equal less less_equal eq ne lt le gt ge isinf "
        "isnan isfinite isclose signbit any all logical_and logical_or logical_xor logical_not "
        "bitwise_not bitwise_and bitwise_or bitwise_xor bitwise_left_shift bitwise_right_shift "
        "searchsorted bucketize histc one_hot accuracy correct_count"
    ),
    "the reference refuses the derivative": "floor_divide",
    "random: there is no value to compare": (
        "noisy_linear dropout dropout1d dropout2d dropout3d alpha_dropout "
        "feature_alpha_dropout fractional_max_pool2d fractional_max_pool3d "
        "fractional_max_pool2d_with_indices fractional_max_pool3d_with_indices"
    ),
    "no counterpart in the reference": (
        "symexp symlog straight_through two_hot nearest_codebook vector_quantize fused_linear_relu "
        "sinusoidal_embedding sinusoidal_embedding_2d max_pool1d_with_indices "
        "max_pool2d_with_indices max_pool3d_with_indices adaptive_max_pool1d_with_indices "
        "adaptive_max_pool2d_with_indices adaptive_max_pool3d_with_indices scaled_noise"
    ),
    "a resampling over grid coordinates, held by its own tests": (
        "interpolate upsample upsample_nearest upsample_bilinear grid_sample "
        "lp_pool1d lp_pool2d lp_pool3d"
    ),
}

_IN_PLACE_METHODS = frozenset(e.name for e in _REGISTRY if e.name.endswith("_"))


def test_every_public_op_is_classified() -> None:
    public = set(F.__all__) | set(elementwise.__all__)
    public |= {e.name for e in _REGISTRY} - _IN_PLACE_METHODS
    probed = {name for row in _TABLE.values() for name in row.names}
    exempt = [name for names in _NOT_PROBED.values() for name in names.split()]
    assert len(exempt) == len(set(exempt)), "a name is exempt twice"
    assert not probed & set(exempt), "a name has a row and an exemption"
    assert not set(exempt) - public, "an exemption names nothing public"
    assert not public - probed - set(exempt), (
        "give each new public op a row in _TABLE if it has a kink, " "else an entry in _NOT_PROBED"
    )


def _run(
    fw: ModuleType, row: _Row, device: str, create_graph: bool
) -> tuple[list[float], list[list[float]]]:
    leaves = [fw.tensor(v, device=device, requires_grad=True) for v in row.inputs]
    out = row.call(fw, *leaves)
    grads = fw.autograd.grad(out.sum(), leaves, create_graph=create_graph)
    # The reference may answer an all-zero gradient without storage; adding gives it one.
    return out.reshape(-1).tolist(), [(g + fw.zeros_like(g)).reshape(-1).tolist() for g in grads]


def _assert_close(got: list[float], want: list[float], what: str) -> None:
    assert len(got) == len(want), what
    wrong = [
        (i, g, w)
        for i, (g, w) in enumerate(zip(got, want, strict=True))
        if not (math.isnan(g) and math.isnan(w))
        and not math.isclose(g, w, rel_tol=1e-5, abs_tol=1e-6)
    ]
    assert not wrong, f"{what}: (index, got, reference) {wrong[:8]}"


@pytest.mark.parity
@pytest.mark.parametrize("create_graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("name", list(_TABLE))
def test_kinks_match_reference(ref: ModuleType, name: str, create_graph: bool, device: str) -> None:
    value, grads = _run(lucid, _TABLE[name], device, create_graph)
    want_value, want_grads = _run(ref, _TABLE[name], "cpu", create_graph)
    _assert_close(value, want_value, "value")
    for i, (got, want) in enumerate(zip(grads, want_grads, strict=True)):
        _assert_close(got, want, f"gradient of argument {i}")


@pytest.mark.parity
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("name", ["prelu", "margin_ranking_loss"])
def test_kinks_match_reference_per_dtype(
    ref: ModuleType, name: str, dtype: str, device: str
) -> None:
    if dtype == "float64" and device != "cpu":
        pytest.skip("Metal has no float64")
    row = _TABLE[name]

    def run(fw: ModuleType, where: str) -> list[list[float]]:
        kind = getattr(fw, dtype)
        leaves = [fw.tensor(v, dtype=kind, device=where, requires_grad=True) for v in row.inputs]
        grads = fw.autograd.grad(row.call(fw, *leaves).sum(), leaves)
        return [g.reshape(-1).tolist() for g in grads]

    for i, (got, want) in enumerate(zip(run(lucid, device), run(ref, "cpu"), strict=True)):
        _assert_close(got, want, f"gradient of argument {i}")


@pytest.mark.parity
def test_prelu_value_without_a_recorded_graph(ref: ModuleType, device: str) -> None:
    """With nothing to record, prelu reads the input directly; the value is the same."""
    x = lucid.tensor(_POINTS, device=device)
    for w in (0.25, _INF):
        got = F.prelu(x, lucid.tensor([w], device=device)).tolist()
        want = ref.nn.functional.prelu(ref.tensor(_POINTS), ref.tensor([w])).tolist()
        _assert_close(got, want, f"value at weight {w}")
