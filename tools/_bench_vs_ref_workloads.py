"""What ``tools/bench_vs_ref.py`` times: one adapter over both frameworks, and the workloads.

Lucid mirrors the reference framework's API, so a workload is written once, against an
:class:`Adapter`, and runs unchanged on either side.  Only five things differ and the adapter
owns all of them: how the module is imported, what the Metal device is called, how a lazy
result is forced, where the model comes from, and what a model's output looks like.

Nothing here imports a framework at module level.  The driver (and the unit test) read the
registry without paying for either import, and a worker imports exactly one framework, so the
reference process never holds Lucid's engine and Lucid's never holds the reference.
"""

import importlib
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

# Both frameworks are driven through the same duck-typed calls; there is no common static
# type to give their tensors, optimizers or parameter lists.
Dynamic = Any
Tensor = Dynamic
Step = Callable[[], object]

DEVICES = ("cpu", "metal")
FRAMEWORKS = ("lucid", "ref")

REPO_ROOT = Path(__file__).resolve().parent.parent
_FIXTURE_PATH = REPO_ROOT / "lucid" / "test" / "_fixtures" / "ref_framework.py"
# What the reference framework calls the Apple GPU.
_REF_DEVICE = {"cpu": "cpu", "metal": "mps"}


class RefUnavailable(RuntimeError):
    """The reference framework (or its vision package) is not installed."""


def load_ref_fixture() -> ModuleType:
    """The test fixture that owns the reference's name, loaded without importing ``lucid``.

    Imported by path: ``import lucid.test._fixtures...`` would run ``lucid/__init__`` first
    and put Lucid's engine into the reference process.  The fixture needs only the standard
    library and pytest, so reading the file is enough.
    """
    spec = importlib.util.spec_from_file_location("_bench_vs_ref_fixture", _FIXTURE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the reference fixture at {_FIXTURE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Adapter:
    """One framework on one device, with the few operations that are not spelled alike."""

    def __init__(self, framework: str, device: str) -> None:
        if framework not in FRAMEWORKS:
            raise ValueError(f"framework must be one of {FRAMEWORKS}, got {framework!r}")
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        self.framework = framework
        self.on_metal = device == "metal"
        self.vision: ModuleType | None = None
        if framework == "lucid":
            self.lib = importlib.import_module("lucid")
            self.device = device
        else:
            fixture = load_ref_fixture()
            lib = fixture.ref_module()
            if lib is None:
                raise RefUnavailable("the reference framework is not installed")
            self.lib = lib
            self.vision = fixture.ref_vision_module()
            self.device = _REF_DEVICE[device]
        self.nn = self.lib.nn
        self.F = self.lib.nn.functional
        self.optim = self.lib.optim

    def randn(self, *shape: int, requires_grad: bool = False) -> Tensor:
        return self.lib.randn(*shape, device=self.device, requires_grad=requires_grad)

    def randint(self, high: int, shape: tuple[int, ...]) -> Tensor:
        return self.lib.randint(0, high, shape, device=self.device)

    def sync_all(self) -> None:
        """Wait for every queued GPU operation; the CPU path is eager and needs nothing."""
        if not self.on_metal:
            return
        queue = self.lib.metal if self.framework == "lucid" else self.lib.mps
        queue.synchronize()

    def sync(self, *tensors: Tensor) -> None:
        """Force ``tensors`` (Lucid's Metal path is lazy) and then drain the GPU queue."""
        if not self.on_metal:
            return
        if self.framework == "lucid":
            live = [t for t in tensors if t is not None]
            if live:
                self.lib.eval(*live)
        self.sync_all()

    def vision_models(self) -> ModuleType:
        if self.vision is None:
            raise RefUnavailable("the reference vision package is not installed")
        return importlib.import_module(f"{self.vision.__name__}.models")

    def zoo_model(self, lucid_name: str, ref_factory: str) -> Tensor:
        """The same architecture from each side: the Lucid zoo factory or the vision one."""
        if self.framework == "lucid":
            return importlib.import_module("lucid.models").create_model(lucid_name)
        return getattr(self.vision_models(), ref_factory)()


def logits(output: Tensor) -> Tensor:
    """A zoo model returns an output dataclass; the reference's returns the tensor itself."""
    return getattr(output, "logits", output)


@dataclass(frozen=True)
class Built:
    """A workload ready to time: one call, and the parameter count where there is a model."""

    step: Step
    params: int | None = None


@dataclass(frozen=True)
class Workload:
    """A named thing to time, and how long to time it for (``warmup``/``iters`` per device)."""

    name: str
    kind: str
    summary: str
    build: Callable[[Adapter], Built]
    cpu_budget: tuple[int, int] = (5, 20)
    metal_budget: tuple[int, int] = (5, 20)
    needs_vision: bool = False

    def budget(self, device: str) -> tuple[int, int]:
        return self.cpu_budget if device == "cpu" else self.metal_budget


# ── building blocks ───────────────────────────────────────────────────────────


def forward_step(a: Adapter, op: Callable[..., Tensor], *inputs: Tensor) -> Built:
    def run() -> None:
        with a.lib.no_grad():
            out = op(*inputs)
        a.sync(out)

    return Built(run)


def backward_step(a: Adapter, op: Callable[..., Tensor], *shapes: tuple[int, ...]) -> Built:
    """Forward and backward of ``op`` over fresh operands of ``shapes``, grads forced."""
    operands = [a.randn(*shape, requires_grad=True) for shape in shapes]
    with a.lib.no_grad():
        seed = a.randn(*op(*operands).shape)

    def run() -> None:
        op(*operands).backward(seed)
        grads = [x.grad for x in operands]
        a.sync(*grads)
        for x in operands:
            x.grad = None

    return Built(run)


def train_step(
    a: Adapter, optimizer: Dynamic, loss_fn: Callable[[], Tensor], clip: list[Tensor] | None = None
) -> Step:
    """Zero, forward to a loss, backward, (clip), update, then wait for the GPU and read it."""

    def run() -> None:
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        if clip is not None:
            a.nn.utils.clip_grad_norm_(clip, 1.0)
        optimizer.step()
        a.sync_all()
        loss.item()

    return run


def count_params(parameters: Dynamic) -> int:
    return sum(int(p.numel()) for p in parameters)


# ── micro workloads ───────────────────────────────────────────────────────────

_CONV_SHAPES = ((32, 64, 56, 56), (64, 64, 3, 3))  # ResNet stage 1, batch 32
_BN_SHAPES = ((32, 64, 56, 56), (64,), (64,))
_SDPA_SHAPES = ((8, 12, 512, 64),) * 3  # GPT-2 heads, causal
_LN_SHAPES = ((32, 512, 768), (768,), (768,))
_SOFTMAX_SHAPE = (8, 12, 512, 512)  # attention scores


def _conv_workloads() -> list[Workload]:
    def op(a: Adapter) -> Callable[..., Tensor]:
        return lambda x, w: a.F.conv2d(x, w, padding=1)

    return [
        Workload(
            "conv2d_fwd",
            "micro",
            "conv2d 3x3 [32,64,56,56] * [64,64,3,3]",
            lambda a: forward_step(a, op(a), *(a.randn(*s) for s in _CONV_SHAPES)),
        ),
        Workload(
            "conv2d_fwdbwd",
            "micro",
            "conv2d 3x3 fwd+bwd, same shapes",
            lambda a: backward_step(a, op(a), *_CONV_SHAPES),
        ),
        Workload(
            "batch_norm_fwdbwd",
            "micro",
            "batch_norm train fwd+bwd [32,64,56,56]",
            lambda a: backward_step(
                a, lambda x, w, b: a.F.batch_norm(x, None, None, w, b, training=True), *_BN_SHAPES
            ),
        ),
    ]


def _matmul_workloads() -> list[Workload]:
    def mm(x: Tensor, y: Tensor) -> Tensor:
        return x @ y

    return [
        Workload(
            "matmul2048_fwd",
            "micro",
            "matmul [2048,2048] @ [2048,2048]",
            lambda a: forward_step(a, mm, a.randn(2048, 2048), a.randn(2048, 2048)),
        ),
        Workload(
            "matmul2048_fwdbwd",
            "micro",
            "matmul 2048 fwd+bwd",
            lambda a: backward_step(a, mm, (2048, 2048), (2048, 2048)),
        ),
        Workload(
            "matmul_skinny_fwd",
            "micro",
            "matmul [1024,768] @ [768,3072] (an FFN up-projection)",
            lambda a: forward_step(a, mm, a.randn(1024, 768), a.randn(768, 3072)),
        ),
    ]


def _attention_workloads() -> list[Workload]:
    def sdpa(a: Adapter) -> Callable[..., Tensor]:
        return lambda q, k, v: a.F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def layer_norm(a: Adapter) -> Callable[..., Tensor]:
        return lambda x, w, b: a.F.layer_norm(x, (768,), w, b)

    def softmax(a: Adapter) -> Callable[..., Tensor]:
        return lambda x: a.F.softmax(x, dim=-1)

    return [
        Workload(
            "sdpa_fwd",
            "micro",
            "causal sdpa [8,12,512,64]",
            lambda a: forward_step(a, sdpa(a), *(a.randn(*s) for s in _SDPA_SHAPES)),
        ),
        Workload(
            "sdpa_fwdbwd",
            "micro",
            "causal sdpa fwd+bwd",
            lambda a: backward_step(a, sdpa(a), *_SDPA_SHAPES),
        ),
        Workload(
            "layer_norm_fwd",
            "micro",
            "layer_norm [32,512,768]",
            lambda a: forward_step(a, layer_norm(a), *(a.randn(*s) for s in _LN_SHAPES)),
        ),
        Workload(
            "layer_norm_fwdbwd",
            "micro",
            "layer_norm fwd+bwd",
            lambda a: backward_step(a, layer_norm(a), *_LN_SHAPES),
        ),
        Workload(
            "softmax_fwd",
            "micro",
            "softmax(-1) over attention scores [8,12,512,512]",
            lambda a: forward_step(a, softmax(a), a.randn(*_SOFTMAX_SHAPE)),
        ),
        Workload(
            "softmax_fwdbwd",
            "micro",
            "softmax(-1) fwd+bwd",
            lambda a: backward_step(a, softmax(a), _SOFTMAX_SHAPE),
        ),
    ]


def _reduction_workloads() -> list[Workload]:
    return [
        Workload(
            "sum_all",
            "micro",
            "sum over every element of [4096,4096]",
            lambda a: forward_step(a, lambda x: x.sum(), a.randn(4096, 4096)),
        ),
        Workload(
            "sum_dim0",
            "micro",
            "sum(dim=0) of [4096,4096] (the strided axis)",
            lambda a: forward_step(a, lambda x: x.sum(dim=0), a.randn(4096, 4096)),
        ),
        Workload(
            "sum_dim1",
            "micro",
            "sum(dim=1) of [4096,4096] (the contiguous axis)",
            lambda a: forward_step(a, lambda x: x.sum(dim=1), a.randn(4096, 4096)),
        ),
        Workload(
            "mean_last_3d",
            "micro",
            "mean(dim=-1) of [64,512,768]",
            lambda a: forward_step(a, lambda x: x.mean(dim=-1), a.randn(64, 512, 768)),
        ),
        Workload(
            "argmax_strided",
            "micro",
            "argmax(dim=1) of [64,1024,512] (a strided axis)",
            lambda a: forward_step(a, lambda x: x.argmax(dim=1), a.randn(64, 1024, 512)),
        ),
    ]


# ── model workloads ───────────────────────────────────────────────────────────


class _Block:
    """One pre-norm transformer block.

    Plain classes rather than ``nn.Module`` subclasses: the base class belongs to whichever
    framework this run imported, so there is no static type to inherit from.
    """

    def __init__(self, nn: ModuleType, width: int, heads: int) -> None:
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def layers(self) -> list[Tensor]:
        return [self.ln1, self.qkv, self.proj, self.ln2, self.fc1, self.fc2]

    def __call__(self, F: ModuleType, x: Tensor) -> Tensor:
        b, t, c = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(b, t, 3, self.heads, c // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
        x = x + self.proj(att.permute(0, 2, 1, 3).reshape(b, t, c))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _GPT:
    """A causal language model written once for both frameworks, with identical graphs.

    The reference's core package ships no GPT, and the zoo's GPT is not the same graph as
    anything the reference has, so a comparison built from two different architectures would
    measure the architectures.  This one is the same source on both sides.
    """

    def __init__(
        self, a: Adapter, width: int, heads: int, depth: int, vocab: int, ctx: int
    ) -> None:
        nn = a.nn
        self.F = a.F
        self.tok = nn.Embedding(vocab, width)
        self.blocks = [_Block(nn, width, heads) for _ in range(depth)]
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        layers = [self.tok, *(m for blk in self.blocks for m in blk.layers()), self.ln_f]
        self.container = nn.ModuleList([*layers, self.head]).to(a.device)
        self.container.train()
        self.pos = nn.Parameter(a.randn(1, ctx, width) * 0.02)

    def parameters(self) -> list[Tensor]:
        return [*self.container.parameters(), self.pos]

    def __call__(self, idx: Tensor) -> Tensor:
        h = self.tok(idx) + self.pos[:, : idx.shape[1]]
        for block in self.blocks:
            h = block(self.F, h)
        return self.head(self.ln_f(h))


def _gpt_train(
    width: int, heads: int, depth: int, vocab: int, ctx: int, batch: int
) -> Callable[[Adapter], Built]:
    def build(a: Adapter) -> Built:
        model = _GPT(a, width, heads, depth, vocab, ctx)
        params = model.parameters()
        idx = a.randint(vocab, (batch, ctx))
        targets = a.randint(vocab, (batch * ctx,))
        optimizer = a.optim.AdamW(params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

        def loss() -> Tensor:
            return a.F.cross_entropy(model(idx).reshape(-1, vocab), targets)

        return Built(train_step(a, optimizer, loss, clip=params), count_params(params))

    return build


def _resnet18_train(a: Adapter) -> Built:
    model = a.zoo_model("resnet_18_cls", "resnet18").to(a.device)
    model.train()
    x, y = a.randn(16, 3, 224, 224), a.randint(1000, (16,))
    params = list(model.parameters())
    optimizer = a.optim.SGD(params, lr=0.01, momentum=0.9)

    def loss() -> Tensor:
        return a.F.cross_entropy(logits(model(x)), y)

    return Built(train_step(a, optimizer, loss), count_params(params))


def _vit_infer(a: Adapter) -> Built:
    model = a.zoo_model("vit_base_16_cls", "vit_b_16").to(a.device)
    model.eval()
    x = a.randn(16, 3, 224, 224)

    def run() -> None:
        with a.lib.no_grad():
            out = logits(model(x))
        a.sync(out)
        out.sum().item()

    return Built(run, count_params(model.parameters()))


# (warmup, iters) for a step that takes seconds on the CPU.
_SLOW_CPU = (2, 5)
_SLOW_METAL = (3, 15)


def _model_workloads() -> list[Workload]:
    return [
        Workload(
            "resnet18_train_b16_224",
            "model",
            "ResNet-18 train step, batch 16 at 224, SGD+momentum, zoo factory",
            _resnet18_train,
            needs_vision=True,
            cpu_budget=_SLOW_CPU,
            metal_budget=_SLOW_METAL,
        ),
        Workload(
            "gpt2s_train_b4_t256",
            "model",
            "GPT-2-small shape (768x12, 12 layers, vocab 50257) train step, B4 T256, AdamW+clip",
            _gpt_train(768, 12, 12, 50257, 256, 4),
            cpu_budget=_SLOW_CPU,
            metal_budget=_SLOW_METAL,
        ),
        Workload(
            "vit_b16_infer_b16",
            "model",
            "ViT-B/16 inference, batch 16 at 224, zoo factory",
            _vit_infer,
            needs_vision=True,
            cpu_budget=_SLOW_CPU,
            metal_budget=_SLOW_METAL,
        ),
        Workload(
            "gptsmall_train_b32_t64",
            "model",
            "small GPT (64x4, 2 layers, vocab 32) train step, B32 T64, AdamW+clip",
            _gpt_train(64, 4, 2, 32, 64, 32),
        ),
    ]


def _registry() -> dict[str, Workload]:
    found = [
        *_conv_workloads(),
        *_matmul_workloads(),
        *_attention_workloads(),
        *_reduction_workloads(),
        *_model_workloads(),
    ]
    registry = {w.name: w for w in found}
    if len(registry) != len(found):
        raise RuntimeError("two workloads share a name")
    return registry


WORKLOADS: dict[str, Workload] = _registry()
