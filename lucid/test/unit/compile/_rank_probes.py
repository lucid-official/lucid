"""One rank-5 call per emitter ``RankCanon`` knows, for the sweep over the rank rules.

Each entry makes the graph record the named op on a rank-5 operand.  An emitter the pass
names but that is not probed has to be listed in :data:`NOT_PROBED` with its reason, and
one the pass does not name in the sweep's left-out list: a new op joins none of them by
itself.
"""

from collections.abc import Callable

import lucid
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap

Op = Callable[[lucid.Tensor], lucid.Tensor]


def _int(t: lucid.Tensor) -> lucid.Tensor:
    return (t * 4.0).to(lucid.int32)


def _other(t: lucid.Tensor) -> lucid.Tensor:
    return t * 0.5 + 0.25


def _index(t: lucid.Tensor, size: int) -> lucid.Tensor:
    return _int(t) % size


def _unary(module: object, name: str) -> Op:
    return lambda t: getattr(module, name)(t)


def _binary(name: str) -> Op:
    return lambda t: getattr(lucid, name)(t, _other(t))


def _bits(name: str) -> Op:
    return lambda t: getattr(lucid, name)(_int(t), _int(_other(t))).to(t.dtype)


def _scatter(name: str) -> Op:
    return lambda t: getattr(lucid, name)(t, 1, _index(t, t.shape[1]).to(lucid.int64), t)


def _engine(op: Callable[..., object]) -> Op:
    """An engine op with no public name of its own."""
    return lambda t: _wrap(op(_unwrap(t)))


def _weights(t: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
    w = lucid.ones((5, t.shape[-1]), dtype=t.dtype, device=t.device) * 0.1
    return w, lucid.ones(5, dtype=t.dtype, device=t.device)


_FUNCTIONAL = {
    "relu": "relu",
    "sigmoid": "sigmoid",
    "tanh": "tanh",
    "silu": "silu",
    "elu": "elu",
    "leaky_relu": "leaky_relu",
    "selu": "selu",
    "mish": "mish",
    "softplus": "softplus",
    "hard_sigmoid": "hardsigmoid",
    "hard_swish": "hardswish",
    "relu6": "relu6",
}
_MATH = (
    "abs neg exp log sqrt square reciprocal arccos arcsin arctan ceil floor trunc round "
    "log2 sign erf erfinv sin cos tan sinh cosh isfinite isnan isinf detach nan_to_num"
)
_BINARY = "add sub mul div pow maximum minimum remainder fmod nextafter"
_COMPARE = "equal not_equal greater greater_equal less less_equal"

PROBES: dict[str, Op] = {
    **{name: _unary(F, fn) for name, fn in _FUNCTIONAL.items()},
    **{name: _unary(lucid, name) for name in _MATH.split()},
    **{name: _binary(name) for name in _BINARY.split()},
    **{name: lambda t, n=name: getattr(lucid, n)(t, _other(t)) for name in _COMPARE.split()},
    **{name: _bits(name) for name in ("bitwise_and", "bitwise_or", "bitwise_xor")},
    "bitwise_left_shift": _bits("bitwise_left_shift"),
    "bitwise_right_shift": _bits("bitwise_right_shift"),
    "gelu": lambda t: F.gelu(t, approximate="tanh"),
    "gelu_exact": F.gelu,
    "rsqrt": lambda t: lucid.rsqrt(t),
    "cube": _engine(_C_engine.cube),
    "cube_root": _engine(_C_engine.cube_root),
    "clip": lambda t: lucid.clip(t, 0.5, 1.5),
    "astype": lambda t: t.to(lucid.int32).to(t.dtype),
    "invert": lambda t: (~_int(t)).to(t.dtype),
    "floordiv": lambda t: t // _other(t),
    "pow_scalar": lambda t: t**2.5,
    "rpow_scalar": _engine(lambda a: _C_engine.rpow_scalar(2.5, a)),
    "contiguous": lambda t: t.transpose(1, 2).contiguous(),
    "where": lambda t: lucid.where(t > 1.0, t, _other(t)),
    "masked_fill": lambda t: t.masked_fill(t > 1.0, 0.5),
    "broadcast_to": lambda t: t[:, :1].expand(*t.shape),
    "concatenate": lambda t: lucid.cat([t, t], dim=2),
    "split": lambda t: lucid.split(t, 2, dim=-1)[0],
    "split_at": lambda t: t[:, :, 1:],
    "stack": lambda t: lucid.stack([t, t], dim=2),
    "pad": lambda t: F.pad(t, (1, 1)),
    "tile": lambda t: lucid.tile(t, (1, 1, 2, 1, 1)),
    "repeat": lambda t: lucid.repeat(t, 2, dim=2),
    "tril": lucid.tril,
    "triu": lucid.triu,
    "flip": lambda t: lucid.flip(t, [1, 3]),
    "roll": lambda t: lucid.roll(t, [1, 1], [1, 3]),
    "cumsum": lambda t: lucid.cumsum(t, dim=2),
    "cumprod": lambda t: lucid.cumprod(t, dim=2),
    "cummax": lambda t: lucid.cummax(t, dim=2)[0],
    "cummin": lambda t: lucid.cummin(t, dim=2)[0],
    "sort": lambda t: lucid.sort(t, -1)[0],
    "argsort": lambda t: lucid.argsort(t, -1).to(t.dtype),
    "topk": lambda t: lucid.topk(t, 2, -1)[0],
    "unbind": lambda t: lucid.unbind(t, -1)[0],
    "unfold_dim": lambda t: t.unfold(-1, 2, 1),
    "lp_normalize": lambda t: F.normalize(t, dim=-1),
    "permute": lambda t: (t * 1.0).transpose(1, 3),
    "softmax": lambda t: F.softmax(t, dim=-1),
    "log_softmax": lambda t: F.log_softmax(t, dim=-1),
    "matmul": lambda t: t @ t.mT,
    "linear": lambda t: F.linear(t, *_weights(t)),
    "mse_loss": lambda t: F.mse_loss(t, _other(t), reduction="none"),
    "huber_loss": lambda t: F.huber_loss(t, _other(t), reduction="none"),
    "argmax": lambda t: lucid.argmax(t, -1).to(t.dtype),
    "argmin": lambda t: lucid.argmin(t, -1).to(t.dtype),
    "all": lambda t: lucid.all(t > 0.0).to(t.dtype),
    "any": lambda t: lucid.any(t > 0.0).to(t.dtype),
    "gather": lambda t: lucid.gather(t, 1, _index(t, t.shape[1]).to(lucid.int64)),
    "scatter_add": _scatter("scatter_add"),
    "scatter_set": lambda t: lucid.scatter(t, 1, _index(t, t.shape[1]).to(lucid.int64), t),
    **{
        f"scatter_{how}": lambda t, how=how: lucid.scatter_reduce(
            t, 1, _index(t, t.shape[1]).to(lucid.int64), t, how
        )
        for how in ("prod", "amax", "amin")
    },
    "one_hot": lambda t: F.one_hot(_index(t, 3).to(lucid.int64), 3).to(t.dtype),
    "embedding": lambda t: F.embedding(
        _index(t, 4).to(lucid.int64), lucid.ones((4, 3), dtype=t.dtype)
    ),
    "searchsorted": lambda t: lucid.searchsorted(
        lucid.arange(5, dtype=t.dtype), t
    ).to(t.dtype),
}

_REDUCE = "a reduction reads the view of a rewritten result for free"
_NATIVE = "the emitter runs a rank-5 operand through a layout or a kernel of its own"
_VIEW = "a view: nothing is computed"
_FUSED = "no Python call records it from a module in eval (see the fused-linear test)"

NOT_PROBED: dict[str, str] = {
    **dict.fromkeys("sum mean max min prod var p_norm".split(), _REDUCE),
    **dict.fromkeys(
        "layer_norm rms_norm group_norm conv3d conv_transpose3d max_pool3d avg_pool3d".split(),
        _NATIVE,
    ),
    **dict.fromkeys("reshape view flatten squeeze unsqueeze".split(), _VIEW),
    **dict.fromkeys("_fused_linear_relu _fused_linear_gelu".split(), _FUSED),
    "dropout": "handed on as its input in eval, and a mask multiply in training",
}
