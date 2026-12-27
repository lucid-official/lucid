"""The GRU and RNN kernels against the per-step loop (LCD-1305, LCD-1308).

``nn.GRU`` and ``nn.RNN`` run a layer in one direction as one engine op with
its own backward, rather than a Python loop per step: on Metal, and on the CPU
in float32 and float64.  The reference for every value and gradient is the
loop, reached by turning the kernel off, in float64 on the CPU.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pytest

import lucid
import lucid.nn as nn
from lucid.nn.modules import rnn as rnn_module
from lucid.nn.utils.rnn import PackedSequence, pack_padded_sequence

# In float32 epsilons of the largest element of the tensor compared.
_TOLERANCE = 512 * 2.0**-23

_KINDS = ("gru", "tanh", "relu")


@dataclass(frozen=True)
class _Case:
    steps: int
    batch: int
    inputs: int
    hidden: int
    layers: int = 1
    bidirectional: bool = False
    bias: bool = True

    @property
    def id(self) -> str:
        return (
            f"T{self.steps}-B{self.batch}-I{self.inputs}-H{self.hidden}"
            f"-L{self.layers}-D{2 if self.bidirectional else 1}"
            f"{'' if self.bias else '-nobias'}"
        )


_CASES = (
    _Case(1, 1, 1, 1),
    _Case(1, 3, 4, 7),
    _Case(2, 1, 3, 8),
    _Case(9, 4, 3, 33),
    _Case(12, 5, 6, 16),
    _Case(3, 2, 70, 300),
    _Case(5, 3, 4, 6, layers=2, bidirectional=True),
    _Case(4, 2, 3, 5, bias=False),
)

_Grads = dict[str, lucid.Tensor]


def _layer(kind: str, case: _Case, device: str, dtype: lucid.dtype) -> nn.Module:
    lucid.manual_seed(0)
    make: Callable[..., nn.Module] = nn.GRU if kind == "gru" else nn.RNN
    extra = {} if kind == "gru" else {"nonlinearity": kind}
    layer = make(
        case.inputs,
        case.hidden,
        num_layers=case.layers,
        bidirectional=case.bidirectional,
        bias=case.bias,
        **extra,
    )
    return layer.to(device=device, dtype=dtype)


@pytest.mark.parametrize("kind", _KINDS)
def test_the_layer_is_one_node(kind: str, device: str) -> None:
    # Every comparison with the loop below would pass if the kernel never ran.
    layer = _layer(kind, _Case(4, 2, 3, 5), device, lucid.float32)
    out, _ = layer(lucid.randn(4, 2, 3, device=device))
    node = out.grad_fn
    assert node is not None
    # The view the output is handed out as, over the kernel's node.
    ((inner, _),) = node.next_functions
    assert inner.name() == "PythonBackwardNode"


def _on_cpu(found: _Grads) -> _Grads:
    return {k: v.detach().to(device="cpu").to(lucid.float64) for k, v in found.items()}


def _run(kind: str, case: _Case, device: str, dtype: lucid.dtype, scale: float = 1.0) -> _Grads:
    """Output, final state and every gradient, none evaluated before ``backward``."""
    layer = _layer(kind, case, device, dtype)
    directions = case.layers * (2 if case.bidirectional else 1)

    def leaf(*shape: int) -> lucid.Tensor:
        t = (lucid.randn(*shape) * scale).to(device=device, dtype=dtype).detach()
        t.requires_grad = True
        return t

    lucid.manual_seed(1)
    x = leaf(case.steps, case.batch, case.inputs)
    h0 = leaf(directions, case.batch, case.hidden)
    wide = case.hidden * (2 if case.bidirectional else 1)
    w_out = lucid.randn(case.steps, case.batch, wide).to(device=device, dtype=dtype)
    w_h = lucid.randn(directions, case.batch, case.hidden).to(device=device, dtype=dtype)

    out, h_n = layer(x, h0)
    ((out * w_out).sum() + (h_n * w_h).sum()).backward()

    found = {"output": out, "h_n": h_n, "x": x.grad, "h0": h0.grad}
    found.update({name: p.grad for name, p in layer.named_parameters()})
    return _on_cpu(found)


def _assert_close(got: _Grads, want: _Grads, tolerance: float) -> None:
    for name, ref in want.items():
        assert got[name].shape == ref.shape, name
        size = float(ref.abs().max().item())
        gap = float((got[name] - ref).abs().max().item())
        assert gap <= tolerance * size, f"{name}: {gap} against {size}"


def _loop_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rnn_module, "_kernel_runs", lambda x, h0, w: False)


def _reference[T](run: Callable[[], T]) -> T:
    """What ``run`` gives with the kernel off."""
    with pytest.MonkeyPatch.context() as patch:
        _loop_only(patch)
        return run()


@pytest.mark.parametrize("scale", [1e-9, 1e-2, 1.0])
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.id)
@pytest.mark.parametrize("kind", _KINDS)
def test_metal_matches_cpu_float64(
    kind: str, case: _Case, scale: float, device_gpu_only: str
) -> None:
    got = _run(kind, case, device_gpu_only, lucid.float32, scale)
    want = _reference(lambda: _run(kind, case, "cpu", lucid.float64, scale))
    _assert_close(got, want, _TOLERANCE)


@pytest.mark.parametrize("scale", [1e-9, 1e-2, 1.0])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.id)
@pytest.mark.parametrize("kind", _KINDS)
def test_cpu_kernel_matches_the_loop(kind: str, case: _Case, dtype: str, scale: float) -> None:
    got = _run(kind, case, "cpu", getattr(lucid, dtype), scale)
    want = _reference(lambda: _run(kind, case, "cpu", lucid.float64, scale))
    # Against float64 rounded to the run's own epsilon.
    epsilon = 2.0**-23 if dtype == "float32" else 2.0**-52
    _assert_close(got, want, 512 * epsilon)


# The forward takes the input product 4 MiB at a time: at B = 64, H = 64 that
# is 85 steps of the GRU's 3H and 256 of the RNN's H.
@pytest.mark.parametrize(
    "kind, steps", [("gru", 84), ("gru", 85), ("gru", 86), ("gru", 171), ("tanh", 257)]
)
def test_chunked_input_product(kind: str, steps: int, device: str) -> None:
    case = _Case(steps, 64, 3, 64)
    got = _run(kind, case, device, lucid.float32)
    want = _reference(lambda: _run(kind, case, "cpu", lucid.float64))
    _assert_close(got, want, _TOLERANCE)


@pytest.mark.parametrize("kind", _KINDS)
def test_lazy_backward_repeats(kind: str, device: str) -> None:
    # A kernel writing past its output corrupts whatever the allocator put
    # next, which differs from run to run.
    case = _Case(5, 3, 3, 4)
    first = _run(kind, case, device, lucid.float32)
    for _ in range(20):
        again = _run(kind, case, device, lucid.float32)
        for name, value in first.items():
            assert again[name].tolist() == value.tolist(), name


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", _KINDS)
def test_half_formats_round_the_float32_result(kind: str, dtype: str, device_gpu_only: str) -> None:
    case = _Case(6, 3, 4, 9, bidirectional=True)
    got = _run(kind, case, device_gpu_only, getattr(lucid, dtype))
    epsilon = 2.0**-10 if dtype == "float16" else 2.0**-7
    want = _reference(lambda: _run(kind, case, "cpu", lucid.float64))
    _assert_close(got, want, 64 * epsilon)


def _packed_run(kind: str, device: str, batch_first: bool, dropout: float) -> _Grads:
    lucid.manual_seed(0)
    make: Callable[..., nn.Module] = nn.GRU if kind == "gru" else nn.RNN
    extra = {} if kind == "gru" else {"nonlinearity": kind}
    layer = make(
        3, 5, num_layers=2, bidirectional=True, batch_first=batch_first, dropout=dropout, **extra
    ).to(device)
    lucid.manual_seed(1)
    x = lucid.randn(4, 7, 3) if batch_first else lucid.randn(7, 4, 3)
    x = x.to(device)
    x.requires_grad = True
    h0 = lucid.randn(4, 4, 5).to(device)
    h0.requires_grad = True
    lengths = lucid.tensor([3, 7, 1, 5], dtype=lucid.int64)
    packed = pack_padded_sequence(x, lengths, batch_first=batch_first, enforce_sorted=False)
    lucid.manual_seed(2)
    out, h_n = layer(packed, h0)
    assert isinstance(out, PackedSequence)
    (out.data.square().sum() + h_n.square().sum()).backward()
    found = {"output": out.data, "h_n": h_n, "x": x.grad, "h0": h0.grad}
    found.update({name: p.grad for name, p in layer.named_parameters()})
    return _on_cpu(found)


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("dropout", [0.0, 0.5])
@pytest.mark.parametrize("kind", _KINDS)
def test_packed_matches_the_loop(
    kind: str, dropout: float, batch_first: bool, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = _packed_run(kind, device, batch_first, dropout)
    _loop_only(monkeypatch)
    want = _packed_run(kind, device, batch_first, dropout)
    _assert_close(got, want, _TOLERANCE)


@pytest.mark.parametrize("kind", _KINDS)
def test_strided_and_unbatched_operands(kind: str, device: str) -> None:
    layer = _layer(kind, _Case(6, 3, 4, 5), device, lucid.float32)
    lucid.manual_seed(1)
    wide = lucid.randn(6, 3, 8, device=device)
    state = lucid.randn(1, 5, 3, device=device)
    x, h0 = wide[:, :, ::2], state.permute(0, 2, 1)
    got = layer(x, h0)
    want = layer(x.contiguous(), h0.contiguous())
    for g, w in zip(got, want, strict=True):
        assert g.tolist() == w.tolist()

    one, h_one = layer(x[:, 0])
    batched, h_b = layer(x[:, :1])
    assert one.tolist() == batched.squeeze(1).tolist()
    assert h_one.tolist() == h_b.squeeze(1).tolist()


@pytest.mark.parametrize("kind", _KINDS)
def test_inference_matches_and_keeps_nothing(kind: str, device_gpu_only: str) -> None:
    steps, batch, hidden = 64, 4, 32
    layer = _layer(kind, _Case(steps, batch, 8, hidden), device_gpu_only, lucid.float32)
    x = lucid.randn(steps, batch, 8, device=device_gpu_only)
    x.sum().item()
    block = steps * batch * hidden * 4

    before = lucid.metal.memory_allocated()
    with lucid.no_grad():
        plain = layer(x)
    plain[0].sum().item()
    # The output, and nothing the backward would read.
    assert lucid.metal.memory_allocated() - before < 2 * block

    before = lucid.metal.memory_allocated()
    tracked = layer(x)
    tracked[0].sum().item()
    assert lucid.metal.memory_allocated() - before >= 2 * block
    assert tracked[0].tolist() == plain[0].tolist()


@pytest.mark.parametrize("kind", _KINDS)
def test_writes_between_forward_and_backward(kind: str, device: str) -> None:
    case = _Case(4, 2, 3, 5)
    layer = _layer(kind, case, device, lucid.float32)
    lucid.manual_seed(1)
    x = lucid.randn(4, 2, 3, device=device)

    def grad_of(write_output: bool) -> list[object]:
        layer.zero_grad()
        out, _ = layer(x)
        loss = out.sum()
        if write_output:
            out.mul_(0.0)
        loss.backward()
        return [p.grad.tolist() for p in layer.parameters()]

    # The backward holds its own handle on the output.
    assert grad_of(write_output=True) == grad_of(write_output=False)

    leaf = x.clone()
    out, _ = layer(leaf)
    leaf.mul_(2.0)
    with pytest.raises(RuntimeError):
        out.sum().backward()


@pytest.mark.parametrize("autocast", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", _KINDS)
def test_autocast_keeps_the_loop_dtype(
    kind: str, autocast: str, device_gpu_only: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = _layer(kind, _Case(5, 3, 4, 6), device_gpu_only, lucid.float32)
    lucid.manual_seed(1)
    x = lucid.randn(5, 3, 4, device=device_gpu_only)

    def run() -> tuple[lucid.dtype, lucid.dtype, lucid.Tensor]:
        layer.zero_grad()
        with lucid.amp.autocast("metal", dtype=getattr(lucid, autocast)):
            out, h_n = layer(x)
        out.float().sum().backward()
        return out.dtype, h_n.dtype, out.detach().float()

    got = run()
    _loop_only(monkeypatch)
    want = run()
    assert got[:2] == want[:2]
    epsilon = 2.0**-10 if autocast == "float16" else 2.0**-7
    _assert_close({"output": got[2]}, {"output": want[2]}, 64 * epsilon)


def _second(kind: str, device: str, dtype: lucid.dtype, tied: bool) -> dict[str, lucid.Tensor]:
    """Gradients of the squared norm of a first gradient."""
    case = _Case(4, 2, 5, 5)
    layer = _layer(kind, case, device, dtype)
    if tied and kind != "gru":
        layer.weight_ih_l0 = layer.weight_hh_l0
    lucid.manual_seed(1)
    x = lucid.randn(4, 2, 5).to(device=device, dtype=dtype)
    x.requires_grad = True
    out, _ = layer(x)
    (first,) = lucid.autograd.grad(out.square().sum(), [x], create_graph=True)
    first.square().sum().backward()
    found = {"first": first, "x": x.grad}
    found.update({name: p.grad for name, p in layer.named_parameters()})
    return _on_cpu(found)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("kind", _KINDS)
def test_create_graph_matches_cpu_float64(kind: str, tied: bool, device: str) -> None:
    got = _second(kind, device, lucid.float32, tied)
    want = _reference(lambda: _second(kind, "cpu", lucid.float64, tied))
    _assert_close(got, want, 4 * _TOLERANCE)


@pytest.mark.parametrize("kind", _KINDS)
def test_function_transforms(kind: str, device: str) -> None:
    layer = _layer(kind, _Case(4, 2, 3, 5), device, lucid.float32)
    lucid.manual_seed(1)
    x = lucid.randn(4, 2, 3, device=device)
    batch = lucid.randn(3, 4, 2, 3, device=device)

    def total(t: lucid.Tensor) -> lucid.Tensor:
        return layer(t)[0].square().sum()

    leaf = x.clone()
    leaf.requires_grad = True
    total(leaf).backward()
    found = lucid.func.grad(total)(x)
    assert found.tolist() == leaf.grad.tolist()

    mapped = lucid.func.vmap(lambda t: layer(t)[0])(batch)
    each = lucid.stack([layer(batch[i])[0] for i in range(3)], 0)
    _assert_close(_on_cpu({"v": mapped}), _on_cpu({"v": each}), _TOLERANCE)


def test_engine_op_refuses_operands_it_cannot_read(device: str) -> None:
    def zeros(*shape: int) -> object:
        return lucid.zeros(*shape, device=device)._impl

    weights = [zeros(15, 3), zeros(15, 5), zeros(15), zeros(15)]
    with pytest.raises((RuntimeError, ValueError)):
        rnn_module._C_engine.nn.gru_forward(zeros(4, 2, 4), zeros(1, 2, 5), weights, False)
    with pytest.raises((RuntimeError, ValueError)):
        rnn_module._C_engine.nn.gru_forward(zeros(4, 2, 3), zeros(1, 3, 5), weights, False)
    with pytest.raises((RuntimeError, ValueError)):
        rnn_module._C_engine.nn.gru_forward(zeros(0, 2, 3), zeros(1, 2, 5), weights, False)


@pytest.mark.parametrize("kind", _KINDS)
def test_wrong_input_size_names_the_input(kind: str, device: str) -> None:
    layer = _layer(kind, _Case(4, 2, 3, 5), device, lucid.float32)
    with pytest.raises(RuntimeError, match="must be equal to input_size"):
        layer(lucid.randn(4, 2, 7, device=device))


def _output_grads(
    kind: str, device: str, layers: int, bidirectional: bool, layout: str, given_h0: bool
) -> _Grads:
    """What a caller sees of the returned ``output``'s own gradient."""
    lucid.manual_seed(0)
    make: Callable[..., nn.Module] = {"gru": nn.GRU, "lstm": nn.LSTM}.get(kind, nn.RNN)
    extra = {"nonlinearity": kind} if make is nn.RNN else {}
    layer = make(
        3,
        5,
        num_layers=layers,
        bidirectional=bidirectional,
        batch_first=layout == "batch_first",
        **extra,
    ).to(device)
    rows = layers * (2 if bidirectional else 1)
    shape = {"batch_first": (3, 4, 3), "unbatched": (4, 3)}.get(layout, (4, 3, 3))
    lucid.manual_seed(1)
    x = lucid.randn(*shape).to(device)
    x.requires_grad = True
    hx: object = None
    if given_h0:
        state = (rows, 5) if layout == "unbatched" else (rows, 3, 5)
        h0 = lucid.randn(*state).to(device)
        hx = (h0, h0 * 0.5) if kind == "lstm" else h0

    def run() -> tuple[lucid.Tensor, lucid.Tensor]:
        source = x
        if layout == "packed":
            lengths = lucid.tensor([4, 2, 1], dtype=lucid.int64)
            source = pack_padded_sequence(x, lengths)
        out, state = layer(source, hx)
        if isinstance(out, PackedSequence):
            out = out.data
        return out, state[0] if kind == "lstm" else state

    out, h_n = run()
    (of_loss,) = lucid.autograd.grad(out.square().sum() + h_n.sum(), [out])
    out, h_n = run()
    (of_state,) = lucid.autograd.grad(h_n.sum(), [out], allow_unused=True)

    out, h_n = run()
    out.register_hook(lambda g: g * 3.0)
    (out.square().sum() + h_n.sum()).backward()
    assert of_state is None
    return _on_cpu({"of_loss": of_loss, "hooked": x.grad})


@pytest.mark.parametrize("given_h0", [False, True])
@pytest.mark.parametrize("layout", ["steps", "batch_first", "unbatched", "packed"])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("kind", [*_KINDS, "lstm"])
def test_output_and_final_state_are_separate(
    kind: str, layers: int, bidirectional: bool, layout: str, given_h0: bool, device: str
) -> None:
    # A final state sliced from the tensor returned as ``output`` puts its
    # gradient into the output's: in ``output.grad``, ``autograd.grad`` and
    # every hook on it.
    case = (layers, bidirectional, layout, given_h0)
    got = _output_grads(kind, device, *case)
    _assert_close(got, _reference(lambda: _output_grads(kind, "cpu", *case)), _TOLERANCE)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", _KINDS)
def test_cpu_half_formats_stay_with_the_loop(kind: str, dtype: str) -> None:
    layer = _layer(kind, _Case(4, 2, 3, 5), "cpu", getattr(lucid, dtype))
    out, _ = layer(lucid.randn(4, 2, 3).to(getattr(lucid, dtype)))
    assert out.grad_fn is not None and out.grad_fn.name() == "StackBackward"


@pytest.mark.parametrize("special", [float("nan"), float("inf"), float("-inf")])
def test_relu_gradient_at_a_non_finite_input_is_the_loops(special: float, device: str) -> None:
    def run() -> _Grads:
        layer = _layer("relu", _Case(4, 2, 3, 5), device, lucid.float32)
        lucid.manual_seed(1)
        x = lucid.randn(4, 2, 3)
        x[1, 0, 2] = special
        x = x.to(device=device)
        x.requires_grad = True
        out, h_n = layer(x)
        (out.sum() + h_n.sum()).backward()
        found = {"output": out, "h_n": h_n, "x": x.grad}
        found.update({name: p.grad for name, p in layer.named_parameters()})
        return _on_cpu(found)

    got, want = run(), _reference(run)
    for name, ref in want.items():
        # A NaN equals nothing, so the lanes are compared by class and then by value.
        assert lucid.isnan(got[name]).tolist() == lucid.isnan(ref).tolist(), name
        finite = lucid.isfinite(ref)
        assert lucid.isfinite(got[name]).tolist() == finite.tolist(), name
        zero = lucid.zeros_like(ref)
        clean = lucid.where(finite, got[name], zero)
        _assert_close({name: clean}, {name: lucid.where(finite, ref, zero)}, _TOLERANCE)
