"""The engine kernels of the GRU and Elman recurrences.

One call runs a whole layer in one direction.  The engine's ``gru_`` /
``rnn_forward`` and ``_backward`` record nothing in autograd;
:class:`_KernelLayer` makes each pair one node.  Under ``create_graph`` its
backward runs the per-step recurrence again and differentiates that, so
higher derivatives are those of the loop.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import override

import lucid as _lucid
from lucid import stack
from lucid._operands import _promotion
from lucid._C import engine as _C_engine
from lucid._dispatch import _unwrap, _wrap
from lucid._dtype import _ENGINE_TO_DTYPE, to_engine_dtype
from lucid._factories.creation import zeros
from lucid._tensor.tensor import Tensor
from lucid.autograd.function import Function, FunctionCtx

type _Weights = tuple[Tensor, Tensor, Tensor | None, Tensor | None]

# One timestep of a cell: ``(x_t, h_{t-1}, weights) -> h_t``, all ``(B, *)``.
type _Step = Callable[[Tensor, Tensor, _Weights], Tensor]

_Impls = list[_C_engine.TensorImpl]

_METAL_DTYPES = (_lucid.float32, _lucid.float16, _lucid.bfloat16)
_CPU_DTYPES = (_lucid.float32, _lucid.float64)


class _Kernel(ABC):
    """One cell's engine entry points, with the per-step form of the same cell.

    Args:
        step: The cell the loop runs — what the kernel computes.
    """

    def __init__(self, step: _Step) -> None:
        """Keep the per-step form for the ``create_graph`` path."""
        self.step = step

    @abstractmethod
    def forward(self, x: Tensor, h0: Tensor, weights: list[Tensor], keep: bool) -> _Impls:
        """``[output]``, and with ``keep`` what :meth:`backward` also reads."""

    @abstractmethod
    def backward(
        self, grad: Tensor, x: Tensor, h0: Tensor, weights: list[Tensor], kept: list[Tensor]
    ) -> _Impls:
        """``[dx, dh0, dw_ih, dw_hh, db_ih, db_hh]``."""

    @abstractmethod
    def autocast_output(self, autocast: _lucid.dtype, h0: _lucid.dtype) -> _lucid.dtype:
        """The dtype the loop's output has under autocast."""

    def loop(self, x: Tensor, h0: Tensor, weights: list[Tensor]) -> Tensor:
        """The recurrence step by step, ``(T, B, H)``."""
        w: _Weights = (weights[0], weights[1], weights[2], weights[3])
        h = h0[0]
        outputs: list[Tensor] = []
        for t in range(int(x.shape[0])):
            h = self.step(x[t], h, w)
            outputs.append(h)
        return stack(outputs, 0)


class _GRUKernel(_Kernel):
    """The gated recurrent unit."""

    @override
    def forward(self, x: Tensor, h0: Tensor, weights: list[Tensor], keep: bool) -> _Impls:
        return _C_engine.nn.gru_forward(
            _unwrap(x), _unwrap(h0), [_unwrap(w) for w in weights], keep
        )

    @override
    def backward(
        self, grad: Tensor, x: Tensor, h0: Tensor, weights: list[Tensor], kept: list[Tensor]
    ) -> _Impls:
        output, gates = kept
        return _C_engine.nn.gru_backward(
            _unwrap(grad),
            _unwrap(x),
            _unwrap(h0),
            [_unwrap(w) for w in weights],
            _unwrap(output),
            _unwrap(gates),
        )

    @override
    def autocast_output(self, autocast: _lucid.dtype, h0: _lucid.dtype) -> _lucid.dtype:
        # ``(1 - z) * n + z * h``: the carried state takes part.
        joined = _promotion.promote_types(to_engine_dtype(autocast), to_engine_dtype(h0))
        return _ENGINE_TO_DTYPE[joined]


class _ElmanKernel(_Kernel):
    """The Elman recurrence with ``tanh`` or ``relu``."""

    def __init__(self, step: _Step, relu: bool) -> None:
        """As :class:`_Kernel`, with the activation named for the engine."""
        super().__init__(step)
        self.relu = relu

    @override
    def forward(self, x: Tensor, h0: Tensor, weights: list[Tensor], keep: bool) -> _Impls:
        return _C_engine.nn.rnn_forward(
            _unwrap(x), _unwrap(h0), [_unwrap(w) for w in weights], self.relu, keep
        )

    @override
    def backward(
        self, grad: Tensor, x: Tensor, h0: Tensor, weights: list[Tensor], kept: list[Tensor]
    ) -> _Impls:
        (output,) = kept
        return _C_engine.nn.rnn_backward(
            _unwrap(grad),
            _unwrap(x),
            _unwrap(h0),
            [_unwrap(w) for w in weights],
            _unwrap(output),
            self.relu,
        )

    @override
    def autocast_output(self, autocast: _lucid.dtype, h0: _lucid.dtype) -> _lucid.dtype:
        return autocast


class _KernelLayer(Function):
    """One layer and direction of a :class:`_Kernel` as one autograd node."""

    @staticmethod
    @override
    def forward(ctx: FunctionCtx, kernel: _Kernel, *operands: Tensor) -> Tensor:
        x, h0, *weights = operands
        output, *kept = kernel.forward(x, h0, weights, True)
        ctx.kernel = kernel
        # The biases are not read by the eager backward, so a write into one
        # is refused only by ``create_graph``, which runs the cell again.
        ctx.biases = tuple(weights[2:])
        ctx.bias_versions = tuple(b._impl.version for b in weights[2:])
        ctx.save_for_backward(x, h0, *weights[:2], *(_wrap(t) for t in kept))
        return _wrap(output)

    @staticmethod
    @override
    def backward(ctx: FunctionCtx, *grads: Tensor) -> tuple[Tensor | None, ...]:
        kernel = ctx.kernel
        assert isinstance(kernel, _Kernel)
        saved = ctx.saved_tensors
        biases = ctx.biases
        assert isinstance(biases, tuple)
        operands, kept = [*saved[:4], *biases], list(saved[4:])
        needed = ctx.needs_input_grad[1:]  # without ``kernel``
        (grad,) = grads
        if not _C_engine.grad_enabled():
            x, h0, *weights = operands
            out = kernel.backward(grad, x, h0, weights, kept)
            return tuple(_wrap(g) if need else None for g, need in zip(out, needed, strict=True))

        # ``create_graph``: the gradient has to be a function of the operands.
        if ctx.bias_versions != tuple(b._impl.version for b in biases):
            raise _C_engine.VersionMismatch(
                "a bias was written in place between forward and backward"
            )
        device = operands[0].device.type
        with _lucid.enable_grad(), _lucid.amp.autocast(device, enabled=False):
            # A clone per operand: two that are one tensor (tied weights) each
            # get their own share, not the sum of both.
            args = [
                t.clone() if need else t.detach() for t, need in zip(operands, needed, strict=True)
            ]
            x, h0, *weights = args
            output = kernel.loop(x, h0, weights)
            found = iter(
                _lucid.autograd.grad(
                    output,
                    [a for a, need in zip(args, needed, strict=True) if need],
                    grad,
                    create_graph=True,
                )
            )
        return tuple(next(found) if need else None for need in needed)


def _kernel_runs(x: Tensor, h0: Tensor, weights: _Weights) -> bool:
    """Whether an engine kernel serves these operands; the loop takes the rest.

    Complex and integer operands, a trace (so that the compile records the
    steps) and an empty batch stay with the loop, as do operands of differing
    dtypes outside autocast, which its first step refuses.  On the CPU so do
    the 16-bit formats, which the loop rounds at every step, and autocast.
    """
    if x.ndim != 3 or int(x.shape[1]) == 0:
        return False
    if _C_engine.compile.current_tracer() is not None:
        return False
    metal = x.device.type == "metal"
    served = _METAL_DTYPES if metal else _CPU_DTYPES
    operands = [x, h0, *(w for w in weights if w is not None)]
    if any(t.dtype not in served or t.device != x.device for t in operands):
        return False
    if _lucid.amp.autocast.is_autocast_enabled(x.device.type):
        return metal
    return all(t.dtype == x.dtype for t in operands)


def _kernel_layer(kernel: _Kernel, x: Tensor, h0: Tensor, weights: _Weights) -> Tensor:
    """``(T, B, I)`` and ``(1, B, H)`` to ``(T, B, H)``, by the engine kernel."""
    out_dtype = x.dtype
    autocast = _lucid.amp.autocast.get_autocast_dtype(x.device.type)
    if autocast is not None:
        # The kernel computes in float32 whatever it is given.
        out_dtype = kernel.autocast_output(autocast, h0.dtype)
        x, h0 = x.to(_lucid.float32), h0.to(_lucid.float32)
    size = int(weights[1].shape[0])
    given = [zeros(size, device=x.device, dtype=x.dtype) if w is None else w for w in weights]
    if autocast is not None:
        given = [w.to(_lucid.float32) for w in given]

    operands = (x, h0, *given)
    if _C_engine.grad_enabled() and any(t.requires_grad for t in operands):
        out = _KernelLayer.apply(kernel, *operands)
        assert isinstance(out, Tensor)
    else:
        out = _wrap(kernel.forward(x, h0, given, False)[0])
    return out if out.dtype == out_dtype else out.to(out_dtype)
