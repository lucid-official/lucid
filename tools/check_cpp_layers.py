#!/usr/bin/env python3
"""tools/check_cpp_layers.py — Enforce the C++ engine layer DAG and boundary rules.

Enforces the C++ architecture invariants documented in ``obsidian/DEVELOPMENT.md``
§2.2 and §6.1 (AE-8 / GitHub #314):

1. ``upward-include``:
   The C++ layer DAG is::

       bindings -> nn -> {ops, random, optim, interop, coreml, utils}
                -> kernel -> compile -> autograd -> backend -> tensor -> core

   A file in a lower layer must not ``#include`` a header from a higher layer
   or an unrelated peer domain layer, and ``backend/cpu`` and ``backend/gpu``
   must not ``#include`` each other.

2. ``extern-op``:
   Forward declarations of ``*_op(...)`` functions (``extern ... _op(`` anywhere,
   or ``TensorImplPtr *_op(`` prototypes in layers below ``ops``) hide upward
   calls across the DAG. They are only permitted in ``autograd/GraphOps.h``
   (or on the dated ``_ALLOWLIST`` while AE-7 lands).

3. ``cblas-outside-blas``:
   Direct ``cblas_*`` calls are only permitted in ``backend/cpu/Blas.cpp``.

4. ``lapack-outside-lapack``:
   Direct Accelerate / Fortran LAPACK symbols (``sgetrf_``, ``dgesdd_``,
   ``__LAPACK_int``, ``__CLPK_integer``, etc.) are only permitted in
   ``backend/cpu/Lapack.cpp``.

5. ``gpu-cpu-lapack``:
   ``backend/gpu/`` must not call ``cpu::lapack_*`` directly (AE-3 / #301);
   GPU linear algebra delegates through ``Dispatcher::for_device(Device::CPU)``.

6. ``goto``:
   Hard Rule H13 — ``goto`` statements are forbidden across ``lucid/_C/``.

7. ``hand-grad-mask``:
   Which gradients a backward wants is :class:`backend::GradMask`'s to say
   (LCD-834, LCD-839).  A hand-written ``std::array<bool, N> grad_mask`` (any
   mask-named flag array), or a brace list of two ``needs_input_grad(i)`` calls
   built to be passed as one, is the second spelling of that decision; a node
   asks ``wanted_grads()`` instead.

8. ``mlx-compile``:
   MLX's shapeless ``compile`` gives an empty broadcast one element, so every
   fused composite is compiled through ``gpu::ShapelessFused``, which runs its
   steps eagerly when an operand is empty (LCD-1062).  A call to MLX's
   ``compile`` — qualified (``mlx::core::compile``, ``mx::compile``), reached
   through an alias or an unqualified name after a ``using``, with
   ``shapeless=`` spelled out or passed as a bare ``true`` — is only permitted
   in ``backend/gpu/ShapelessFused.h`` (LCD-1072).  Lucid's own ``compile``
   subsystem has no function of that name, so any call is MLX's; a Lucid
   function that is given the name (a declaration reads as a call too) goes on
   ``_ALLOWLIST`` or takes another.

9. ``tls-setter``:
   Bare thread-local state setters (``GradMode::set_enabled(``,
   ``set_inference_enabled(``, ``set_current_tracer(``,
   ``PhantomMode::set_enabled(``) are only permitted in their guard/state
   owners (``core/GradMode.*``, ``compile/Tracer.*``, ``core/PhantomMode.h``)
   and Python bindings (``bindings/``).  Manual save/restore pairs around a
   call that can throw leave thread-local state corrupted on unwind (LCD-1042,
   LCD-1045, LCD-1126); use ``NoGradGuard``, ``GradModeGuard``,
   ``compile::TracerDetach`` or ``PhantomModeGuard`` instead.

10. ``backend-framework``:
    Hard Rule H3 read from the other side: each backend speaks one framework.
    ``backend/cpu/`` names nothing of MLX (``mlx::``, ``mx::``, ``<mlx/...>``)
    and ``backend/gpu/`` nothing of Accelerate (``vDSP``, ``vForce``, ``vv*``,
    ``BNNS``, ``vImage``, the Accelerate and vecLib headers); ``cblas_`` and
    LAPACK there are invariants 3 and 4.  H3's two exceptions (linalg on MLX's
    CPU stream, data-dependent output through the host) need no entry here:
    both are reached through MLX or the dispatcher, from neither's sources.

11. ``hand-built-result``:
    :func:`helpers::fresh` (``core/Helpers.h``) is where a result's storage is
    held to its shape (LCD-1072), so a ``TensorImpl`` is built by hand
    (``make_shared<TensorImpl>``, ``new TensorImpl``) only where the storage is
    not a forward's result.  Every such file is in ``_HAND_BUILT`` with its
    number of sites and the reason; one more site, or one fewer, fails
    (LCD-1077).  ``test/`` is not read.

12. ``host-buffer``:
    Hard Rule H3 read forwards: CPU work runs in ``backend/cpu`` on Accelerate.
    A layer above it (``ops``, ``kernel``, ``autograd``, ``nn``, ``optim``,
    ``random``) that casts raw bytes to an element type (``reinterpret_cast<const
    T*>``) is about to compute on the host itself, so each such file is on
    ``_HOST_BUFFER_OWNERS`` with what it reads or computes there.  A new file is a
    violation: put the kernel in ``backend/cpu``, or give the reason.

Existing legacy violations are recorded in ``_ALLOWLIST`` with a date and issue
citation. The allow-list is a strict ratchet: any new violation OR any stale
allow-list entry whose violation has been resolved causes the check to fail.

13. ``mps-product``:
    MPSGraph aborts on some float32 matrix products (LCD-1319), so every product of the
    compiled graph is formed by ``lucid::compile::matrix_product``.  A call to
    ``matrixMultiplicationWithPrimaryTensor`` is only permitted in
    ``compile/OpEmitters/_Product.h``.
"""

import argparse
import posixpath
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "lucid" / "_C"
SUFFIXES = (".h", ".hpp", ".cpp", ".mm")

# Layer rank in the C++ DAG (lower number = lower layer in the dependency graph).
# A layer may only #include headers from its own layer or strictly lower layers.
LAYER_RANK: dict[str, int] = {
    "<root>": -1,
    "core": 0,
    "tensor": 1,
    "backend": 2,
    "autograd": 3,
    "compile": 4,
    "kernel": 5,
    "ops": 6,
    "random": 6,
    "optim": 6,
    "interop": 6,
    "coreml": 6,
    "utils": 6,
    "nn": 7,
    "bindings": 8,
    "test": 9,
}

GRAPH_OPS_HEADER = "autograd/GraphOps.h"
BLAS_IMPL = "backend/cpu/Blas.cpp"
LAPACK_IMPL = "backend/cpu/Lapack.cpp"
SHAPELESS_OWNER = "backend/gpu/ShapelessFused.h"
GRAD_MODE_OWNERS = frozenset({"core/GradMode.h", "core/GradMode.cpp"})
TRACER_OWNERS = frozenset({"compile/Tracer.h", "compile/Tracer.cpp"})
PHANTOM_MODE_OWNERS = frozenset({"core/PhantomMode.h"})
RESULT_OWNER = "core/Helpers.h"

# Dated allow-list of legacy violations:
#   (rel_path, rule, target) -> (date_added, issue_and_reason)
# Note: backend/gpu/GpuBackend.h cpu::lapack_* calls were retired by AE-3 (#301).
_ALLOWLIST: dict[tuple[str, str, str], tuple[str, str]] = {
    # Upward #includes (to be retired by AE-7 / #314):
    ("autograd/Engine.cpp", "upward-include", "../ops/gfunc/Gfunc.h"): (
        "2026-10-14",
        "AE-7 (#314): Engine::grad includes Gfunc.h for zeros_like_op; move to autograd/GraphOps.h",
    ),
    ("compile/RngFeeds.cpp", "upward-include", "../random/Random.h"): (
        "2026-10-14",
        "AE-8 (#314): RngFeeds replays random factory ops; move hook/declaration to lower layer",
    ),
    ("core/Scope.h", "upward-include", "../compile/Tracer.h"): (
        "2026-10-14",
        "AE-7 (#314): OpScope queries compile::current_tracer directly from core/Scope.h",
    ),
    ("core/TensorImpl.cpp", "upward-include", "../backend/gpu/MlxBridge.h"): (
        "2026-10-14",
        "AE-7 (#314): TensorImpl reaches into backend/gpu/MlxBridge.h for storage materialization",
    ),
    ("core/TensorImpl.cpp", "upward-include", "../backend/gpu/SharedBufferWrites.h"): (
        "2026-10-14",
        "AE-7 (#314): TensorImpl reaches into backend/gpu/SharedBufferWrites.h for shared-buffer sync",
    ),
    ("core/TensorImpl.cpp", "upward-include", "../compile/Tracer.h"): (
        "2026-10-14",
        "AE-7 (#314): TensorImpl queries compile::current_tracer directly from core/",
    ),
    # Upward extern *_op( forward declarations (to be consolidated into autograd/GraphOps.h by AE-7 / #314):
    ("autograd/AccumulateGrad.cpp", "extern-op", "real_op"): (
        "2026-10-14",
        "AE-7 (#314): complex-to-real gradient projection in AccumulateGrad; move to autograd/GraphOps.h",
    ),
    ("autograd/AccumulateGrad.cpp", "extern-op", "astype_op"): (
        "2026-10-14",
        "AE-7 (#314): dtype cast in AccumulateGrad; move to autograd/GraphOps.h",
    ),
    ("core/TensorImpl.cpp", "extern-op", "add_op"): (
        "2026-10-14",
        "AE-7 (#314): leaf grad accumulation in TensorImpl::set_grad; move out of core/",
    ),
    ("kernel/BinaryKernel.h", "extern-op", "astype_op"): (
        "2026-10-14",
        "AE-7 (#314): AMP cast forward declaration in BinaryKernel.h; move to autograd/GraphOps.h",
    ),
    ("kernel/BinaryKernel.h", "extern-op", "to_device_op"): (
        "2026-10-14",
        "AE-7 (#314): 0-d CPU scalar promotion in BinaryKernel.h; move to autograd/GraphOps.h",
    ),
    ("kernel/BinaryKernel.h", "extern-op", "sum_op"): (
        "2026-10-14",
        "AE-7 (#314): broadcast reduction in BinaryKernel::reduce_impl_to_shape; move to autograd/GraphOps.h",
    ),
    ("kernel/BinaryKernel.h", "extern-op", "reshape_op"): (
        "2026-10-14",
        "AE-7 (#314): broadcast reshape in BinaryKernel::reduce_impl_to_shape; move to autograd/GraphOps.h",
    ),
    ("kernel/BinaryKernel.h", "extern-op", "broadcast_to_op"): (
        "2026-10-14",
        "AE-7 (#314): input broadcast in BinaryKernel::apply_for_graph; move to autograd/GraphOps.h",
    ),
    ("kernel/Contig.h", "extern-op", "contiguous_op"): (
        "2026-10-14",
        "AE-7 (#314): contiguous_op forward declaration in kernel/Contig.h; move to autograd/GraphOps.h",
    ),
    ("kernel/ReduceKernel.h", "extern-op", "broadcast_to_op"): (
        "2026-10-14",
        "AE-7 (#314): broadcast_to_op in ReduceKernel.h; move to autograd/GraphOps.h",
    ),
    ("kernel/ReduceKernel.h", "extern-op", "unsqueeze_op"): (
        "2026-10-14",
        "AE-7 (#314): unsqueeze_op in ReduceKernel.h; move to autograd/GraphOps.h",
    ),
    ("kernel/ReduceKernel.h", "extern-op", "reshape_op"): (
        "2026-10-14",
        "AE-7 (#314): reshape_op in ReduceKernel.h; move to autograd/GraphOps.h",
    ),
    ("kernel/UnaryKernel.h", "extern-op", "sum_op"): (
        "2026-10-14",
        "AE-7 (#314): sum_op in UnaryKernel.h; move to autograd/GraphOps.h",
    ),
    ("kernel/UnaryKernel.h", "extern-op", "reshape_op"): (
        "2026-10-14",
        "AE-7 (#314): reshape_op in UnaryKernel.h; move to autograd/GraphOps.h",
    ),
    ("ops/bfunc/Matmul.cpp", "extern-op", "mT_op"): (
        "2026-10-14",
        "AE-7 (#314): local extern mT_op in Matmul.cpp; include header instead",
    ),
    ("ops/bfunc/Matmul.cpp", "extern-op", "sum_op"): (
        "2026-10-14",
        "AE-7 (#314): local extern sum_op in Matmul.cpp; include Reductions.h instead",
    ),
    ("ops/bfunc/Matmul.cpp", "extern-op", "reshape_op"): (
        "2026-10-14",
        "AE-7 (#314): local extern reshape_op in Matmul.cpp; include View.h instead",
    ),
}
# The entries of the layer rule, whose ceiling the registry holds; other rules share the table.
_LAYER_ALLOWLIST = tuple(k for k in _ALLOWLIST if k[1] in ("upward-include", "extern-op"))


# Why a file may build a TensorImpl without ``helpers::fresh``.
_BACKWARD = "a backward wraps a saved value or a gradient buffer as an operand of its own ops"
_ENGINE_GRADS = "the autograd engine wraps a seed, a hook's or a leaf's gradient buffer"
_STORAGE = "tensor storage's own code: ingest, device transfer, views, gradient slots, dense copies"
_INGEST = "a factory or an import adopts a buffer that came from outside the engine"
_RELABEL = "the storage of an existing tensor, or a copy of it, under a new tensor"
_TENSOR_BINDING = (
    "a new tensor over a buffer the engine just made (zeros, phantom, shared), or an existing "
    "tensor's storage moved to another kind or device"
)
_OPERAND = "a constant operand the op builds for its next op call, not its result"
_REPLAY = "compile feed replay of a random draw; the result goes back into the program"

# rel_path -> (sites, reason).  A ratchet: fewer sites than listed is as stale as a file gone.
_HAND_BUILT: dict[str, tuple[int, str]] = {
    "autograd/AutogradNode.h": (3, _BACKWARD),
    "kernel/UnaryKernel.h": (1, _BACKWARD),
    "kernel/VariadicKernel.h": (1, _BACKWARD),
    "nn/Attention.cpp": (1, _BACKWARD),
    "nn/Dropout.cpp": (1, _BACKWARD),
    "nn/Embedding.cpp": (6, _BACKWARD),
    "nn/NormExt.cpp": (2, _BACKWARD),
    "nn/PoolNd.cpp": (1, _BACKWARD),
    "ops/complex/Complex.cpp": (1, _BACKWARD),
    "ops/complex/Real.cpp": (1, _BACKWARD),
    "ops/composite/Indexing.cpp": (1, _BACKWARD),
    "ops/gfunc/Gfunc.cpp": (6, _BACKWARD),
    "ops/quantized/QuantizedMatmul.cpp": (3, _BACKWARD),
    "ops/ufunc/Arith.cpp": (2, _BACKWARD),
    "ops/ufunc/Reductions.cpp": (2, _BACKWARD),
    "ops/ufunc/Scan.cpp": (2, _BACKWARD),
    "ops/ufunc/Softmax.cpp": (2, _BACKWARD),
    "ops/utils/InplaceGraph.cpp": (4, _BACKWARD),
    "ops/utils/Nextafter.cpp": (2, _BACKWARD),
    "ops/utils/Select.cpp": (3, _BACKWARD),
    "ops/utils/Sort.cpp": (1, _BACKWARD),
    "ops/utils/View.cpp": (1, _BACKWARD),
    "autograd/AccumulateGrad.cpp": (1, _ENGINE_GRADS),
    "autograd/CustomFunction.cpp": (3, _ENGINE_GRADS),
    "autograd/Engine.cpp": (4, _ENGINE_GRADS),
    "autograd/Helpers.cpp": (2, _ENGINE_GRADS),
    "autograd/ModuleHookNode.cpp": (2, _ENGINE_GRADS),
    "autograd/TensorHooks.cpp": (5, _ENGINE_GRADS),
    "core/ElementWrite.h": (2, _STORAGE),
    "core/TensorImpl.cpp": (26, _STORAGE),
    "bindings/bind_tensor.cpp": (5, _TENSOR_BINDING),
    "coreml/CoreMLRuntime.mm": (1, _INGEST),
    "interop/Dlpack.cpp": (1, _INGEST),
    "bindings/bind_compile.cpp": (1, _RELABEL),
    "compile/Tracer.cpp": (1, _RELABEL),
    "ops/ufunc/ToDevice.cpp": (1, _RELABEL),
    "ops/utils/InplaceGraph.h": (1, _RELABEL),
    "optim/Optimizer.cpp": (2, _RELABEL),
    "nn/Interpolate.cpp": (1, _OPERAND),
    "compile/RngFeeds.cpp": (1, _REPLAY),
}
# One entry per site, the size the rule registry holds to its ceiling.
_HAND_BUILT_SITES = tuple(path for path, (sites, _) in _HAND_BUILT.items() for _ in range(sites))

_HOST_BUFFER_DATE = "2026-12-27"
_HOST_BUFFER_CAST = "reinterpret_cast"
# Files above the backends that read a host buffer as elements (invariant 12, LCD-1271).
_HOST_BUFFER_OWNERS: dict[str, str] = {
    "autograd/Helpers.cpp": "sums gradients in place for types vDSP has no add for",
    "kernel/BinaryKernel.h": "reads a 0-d operand's value; copies runs of a broadcast",
    "kernel/primitives/BatchedMatmul.h": "hands typed pointers to the BLAS wrappers",
    "nn/Embedding.cpp": "reads bag indices and offsets, whose values shape the result",
    "nn/Interpolate.cpp": "builds the resampling matrix from the two sizes",
    "ops/bfunc/Tensordot.cpp": "hands typed pointers to the BLAS wrappers",
    "ops/bfunc/_Opmath.h": "reads a 0-d operand's value",
    "ops/composite/Search.cpp": "binary search, which Accelerate does not have",
    "ops/diffeq/BroydenProbe.cpp": "reads 0-d solver results to choose the next step",
    "ops/diffeq/RkCombine.cpp": "hands typed pointers to the backend's vector kernels",
    "ops/diffeq/RkErrorNorm.cpp": "error norm in double through the backend's vector kernels",
    "ops/fft/_Detail.h": "hands typed pointers to the vDSP plans; widens float16 input",
    "ops/gfunc/Gfunc.cpp": "writes arange / linspace / logspace values from their formula",
    "ops/linalg/Det.cpp": "reads one flag to choose a formula",
    "ops/ufunc/Reductions.cpp": "integer and bool products, which vDSP does not have",
    "ops/ufunc/Scan.cpp": "gradient of a running extremum, a scan with a carried index",
    "ops/utils/Histogram.cpp": "counts into bins, a data-dependent scatter",
    "ops/utils/InplaceGraph.cpp": "scatter-add of a view's gradient along two index lists",
    "ops/utils/Nextafter.cpp": "steps the bits of a float, which Accelerate does not have",
    "ops/utils/Sort.cpp": "unique: the output's length depends on the data",
    "optim/_OptimDetail.h": "hands typed pointers to the backend's vector kernels",
    "random/Random.cpp": "scales the two parts of a complex128 normal draw",
}
_ALLOWLIST |= {
    (path, "host-buffer", _HOST_BUFFER_CAST): (_HOST_BUFFER_DATE, reason)
    for path, reason in _HOST_BUFFER_OWNERS.items()
}


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    rule: str
    target: str
    detail: str


_COMMENTS_AND_STRINGS = re.compile(
    r"//[^\n]*"
    r"|/\*.*?\*/"
    r'|(?<!\w)R"(?P<delim>[^(\s"]{0,16})\(.*?\)(?P=delim)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?<!\w)'(?:\\.|[^'\\\n])+'",
    re.DOTALL,
)
_PREPROCESSOR = re.compile(r"^[ \t]*#(?:\\\n|[^\n])*", re.MULTILINE)
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*["<]([^">]+)[">]', re.MULTILINE)

# Matches explicit `extern ... <name>_op(...)` anywhere, or implicit-extern
# `TensorImplPtr <name>_op(...);` forward declarations in lower layers.
_EXTERN_OP = re.compile(
    r"\b(?P<kw>extern\s+)?(?:LUCID_API\s+)?"
    r"(?:TensorImplPtr|std::shared_ptr<\s*TensorImpl\s*>|"
    r"std::vector<\s*TensorImplPtr\s*>|std::pair<[^;{}]+>|std::tuple<[^;{}]+>)\s+"
    r"(?P<name>[A-Za-z_]\w*_op)\s*\([^;{}]*\)\s*;"
)
_CBLAS = re.compile(r"\bcblas_[A-Za-z0-9_]+\b")
_LAPACK = re.compile(
    r"\b(?:"
    r"__LAPACK_[A-Za-z0-9_]+"
    r"|__CLPK_[A-Za-z0-9_]+"
    r"|[sdcz](?:ge(?:trf|tri|trs|sdd|svd|qrf|qlf|rqf|lqf|ls|lsd|lss|lsy|ev|evd|evr|evx|es|esx|qp3|con|equ|rfs|sv|svx|hrd|bal|bak)"
    r"|po(?:trf|tri|trs|sv|svx|con|equ|rfs)"
    r"|sy(?:trf|tri|trs|ev|evd|evr|evx|sv|svx|con|rfs|td2|trd|gst)"
    r"|he(?:trf|tri|trs|ev|evd|evr|evx|sv|svx|con|rfs|td2|trd|gst)"
    r"|tr(?:trs|tri|sm|sv|con|rfs|sen|syl)"
    r"|org(?:qr|lq|ql|rq|br|hr|tr)"
    r"|ung(?:qr|lq|ql|rq|br|hr|tr)"
    r"|orm(?:qr|lq|ql|rq|br|hr|tr)"
    r"|unm(?:qr|lq|ql|rq|br|hr|tr)"
    r"|gb(?:trf|trs|sv|svx|con|equ|rfs)"
    r"|pt(?:trf|trs|sv|svx|con|rfs)"
    r"|sp(?:trf|tri|trs|sv|svx|ev|evd|evr|evx|con|rfs)"
    r"|ste(?:qr|vd|vr|vx|rf)"
    r"|bds(?:qr|dc)"
    r"|la(?:arn|cm|cpy|ebz|ed0|ed1|ev2|exc|f2|g2|ge|gs2|g2s|lag|lamch|lange|lanhe|lansy|lantr|larf|larfb|larfg|larft|lartg|lascl|laset|lasr|lassq|laswp|latrd|lauum))_"
    r")\b"
)
_GPU_CPU_LAPACK = re.compile(r"\b(?:cpu::\s*)?lapack_[A-Za-z0-9_]+\b")
_GOTO = re.compile(r"\bgoto\b")
# ``std::array<bool, N> <name containing mask>`` as a variable, member or parameter.
_MASK_ARRAY = re.compile(r"\bstd::array\s*<\s*bool\s*,[^;{}()]*>\s*&?\s*(?P<name>\w*[mM]ask\w*)\b")
# ``{needs_input_grad(0), needs_input_grad(1), ...}`` written out for one call.
_NEEDS_GRAD_LIST = re.compile(
    r"\{[^{};]*\bneeds_input_grad\(\s*\d+\s*\)\s*,[^{};]*\bneeds_input_grad\(\s*\d+\s*\)"
)
# MLX's ``compile``: named through its namespace (``mlx::core::compile``, ``mx::compile``, a call
# or a reference), or any other call of a function called ``compile`` that no object owns — an
# alias (``m::compile(``) or a bare name after ``using namespace mlx::core``.  A member call
# (``x.compile(``, ``p->compile(``) and ``lucid::compile::`` (a namespace, followed by ``::``) are
# not matched.
_MLX_COMPILE = re.compile(r"\b(?:mlx(?:::core)?|mx)::compile\b|(?<![\w.>])compile(?=\s*\()")
# MPSGraph's matrix product, and the one file that may name it (LCD-1319).
_MPS_PRODUCT = re.compile(r"\bmatrixMultiplicationWithPrimaryTensor\b")
PRODUCT_OWNER = "compile/OpEmitters/_Product.h"
# Bare thread-local state setters (LCD-1042, LCD-1045): forbidden outside their
# guard/state owner files and Python bindings so throwing paths cannot skip a
# manual restore.
_TLS_SETTER = re.compile(
    r"\b(?P<sym>(?:GradMode::\s*)?set_inference_enabled|GradMode::\s*set_enabled"
    r"|PhantomMode::\s*set_enabled|set_current_tracer)\s*\("
)
_MLX_NAME = re.compile(r"\b(?:mlx|mx)\s*::")
_MLX_HEADERS = ("mlx/",)
# ``cblas_`` and the LAPACK symbols are left to invariants 3 and 4, which already
# confine them to one file under ``backend/cpu``.
_ACCELERATE_NAME = re.compile(
    r"\b(?:vDSP_\w+|vDSP(?=\s*::)|vForce(?=\s*::)|vv[a-z][a-z0-9]*(?=\s*\()"
    r"|BNNS\w+|bnns_\w+|vImage\w+|catlas_\w+)"
)
# Layers above the backends, and a cast of raw bytes to elements (not to bytes or to an object).
_ABOVE_BACKENDS = ("ops/", "kernel/", "autograd/", "nn/", "optim/", "random/")
_ELEMENT_CAST = re.compile(
    r"\breinterpret_cast\s*<\s*(?:const\s+)?"
    r"(?:T|float|double|bool|(?:std::)?u?int\d+_t|std::complex\s*<\s*\w+\s*>)"
    r"\s*(?:const\s*)?\*\s*>"
)
_ACCELERATE_HEADERS = ("Accelerate/", "vecLib/", "vDSP", "vForce", "BNNS")
_HAND_BUILT_RESULT = re.compile(
    r"\b(?:make_shared|allocate_shared|make_unique)\s*<\s*(?:const\s+)?"
    r"(?:(?:::)?lucid::)?TensorImpl\s*>"
    r"|\bnew\b\s*(?:\([^()]*\)\s*)?(?:(?:::)?lucid::)?TensorImpl\b"
)


def _blank_match(m: re.Match[str]) -> str:
    text = m.group(0)
    return "".join("\n" if c == "\n" else " " for c in text)


def _strip_comments(text: str) -> str:
    """Blank out comments while keeping `#include` lines intact."""
    return re.sub(r"//[^\n]*|/\*.*?\*/", _blank_match, text, flags=re.DOTALL)


def strip_code(text: str) -> str:
    """``text`` with comments, literals and preprocessor lines blanked, offsets and lines kept.

    What every invariant scans, so a test of one reads the source the same way.
    """
    no_cs = _COMMENTS_AND_STRINGS.sub(_blank_match, text)
    return _PREPROCESSOR.sub(_blank_match, no_cs)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _layer_of(rel_posix: str) -> str:
    parts = rel_posix.split("/")
    return parts[0] if len(parts) >= 2 else "<root>"


def _resolve_include(rel_posix: str, inc: str, engine: Path) -> str | None:
    """Resolve an ``#include`` path to its target path relative to ``engine``."""
    parent = posixpath.dirname(rel_posix)
    if inc.startswith("."):
        norm = posixpath.normpath(posixpath.join(parent, inc))
        if norm.startswith(".."):
            return None
        return norm
    # Relative to the including file's directory if it exists on disk.
    local_norm = posixpath.normpath(posixpath.join(parent, inc)) if parent else inc
    if (engine / local_norm).exists():
        return local_norm
    # Otherwise relative to engine root if the first segment is a known layer
    # or the file exists at engine root.
    first = inc.split("/")[0]
    if ("/" in inc and first in LAYER_RANK) or (engine / inc).exists():
        return posixpath.normpath(inc)
    return None


def _check_includes(rel_posix: str, text: str, engine: Path) -> list[Violation]:
    src_layer = _layer_of(rel_posix)
    if src_layer not in LAYER_RANK:
        return []
    src_rank = LAYER_RANK[src_layer]
    stripped = _strip_comments(text)
    out: list[Violation] = []

    for m in _INCLUDE.finditer(stripped):
        inc = m.group(1).strip()
        target_rel = _resolve_include(rel_posix, inc, engine)
        if target_rel is None:
            continue
        dst_layer = _layer_of(target_rel)
        if dst_layer not in LAYER_RANK or dst_layer == "<root>":
            continue
        dst_rank = LAYER_RANK[dst_layer]
        line = _line_of(stripped, m.start())

        if dst_layer == src_layer:
            # Intra-backend rule: backend/cpu and backend/gpu must not include each other.
            if src_layer == "backend":
                src_parts = rel_posix.split("/")
                dst_parts = target_rel.split("/")
                if (
                    len(src_parts) >= 3
                    and len(dst_parts) >= 3
                    and src_parts[1] in ("cpu", "gpu")
                    and dst_parts[1] in ("cpu", "gpu")
                    and src_parts[1] != dst_parts[1]
                ):
                    out.append(
                        Violation(
                            rel_posix,
                            line,
                            "upward-include",
                            inc,
                            f"backend/{src_parts[1]} must not #include backend/{dst_parts[1]} ({inc})",
                        )
                    )
            continue

        if dst_rank > src_rank:
            out.append(
                Violation(
                    rel_posix,
                    line,
                    "upward-include",
                    inc,
                    f"upward #include from '{src_layer}' (rank {src_rank}) to '{dst_layer}' (rank {dst_rank}): {inc}",
                )
            )
        elif dst_rank == src_rank:
            out.append(
                Violation(
                    rel_posix,
                    line,
                    "upward-include",
                    inc,
                    f"cross-domain #include between peer layers '{src_layer}' and '{dst_layer}' (rank {src_rank}): {inc}",
                )
            )
    return out


def _check_extern_ops(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix == GRAPH_OPS_HEADER:
        return []
    src_layer = _layer_of(rel_posix)
    src_rank = LAYER_RANK.get(src_layer, -1)
    out: list[Violation] = []
    for m in _EXTERN_OP.finditer(code):
        has_extern = bool(m.group("kw"))
        name = m.group("name")
        # Flag any explicit `extern ... *_op(...)` anywhere (except GraphOps.h),
        # or any implicit-extern `TensorImplPtr *_op(...);` forward declaration
        # in layers below `ops` (rank < 6).
        if has_extern or (0 <= src_rank < LAYER_RANK["ops"]):
            line = _line_of(code, m.start())
            out.append(
                Violation(
                    rel_posix,
                    line,
                    "extern-op",
                    name,
                    f"forward declaration of '{name}' outside {GRAPH_OPS_HEADER} hides an upward op call",
                )
            )
    return out


def _check_cblas(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix == BLAS_IMPL:
        return []
    out: list[Violation] = []
    for m in _CBLAS.finditer(code):
        sym = m.group(0)
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "cblas-outside-blas",
                sym,
                f"'{sym}' called outside {BLAS_IMPL}",
            )
        )
    return out


def _check_lapack(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix == LAPACK_IMPL:
        return []
    out: list[Violation] = []
    for m in _LAPACK.finditer(code):
        sym = m.group(0)
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "lapack-outside-lapack",
                sym,
                f"LAPACK symbol '{sym}' used outside {LAPACK_IMPL}",
            )
        )
    return out


def _check_gpu_lapack(rel_posix: str, code: str) -> list[Violation]:
    if not rel_posix.startswith("backend/gpu/"):
        return []
    out: list[Violation] = []
    for m in _GPU_CPU_LAPACK.finditer(code):
        sym = m.group(0)
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "gpu-cpu-lapack",
                sym,
                f"'{sym}' called in backend/gpu/ (delegate via Dispatcher::for_device(Device::CPU) instead)",
            )
        )
    return out


def _check_goto(rel_posix: str, code: str) -> list[Violation]:
    out: list[Violation] = []
    for m in _GOTO.finditer(code):
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "goto",
                "goto",
                "goto statement violates Hard Rule H13",
            )
        )
    return out


def _check_hand_grad_mask(rel_posix: str, code: str) -> list[Violation]:
    out: list[Violation] = []
    for m in _MASK_ARRAY.finditer(code):
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "hand-grad-mask",
                m.group("name"),
                f"'std::array<bool, N> {m.group('name')}' spells the wanted-gradient mask by hand; "
                "use backend::GradMask (a node's wanted_grads())",
            )
        )
    for m in _NEEDS_GRAD_LIST.finditer(code):
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "hand-grad-mask",
                "needs_input_grad{...}",
                "a brace list of needs_input_grad(i) calls builds the wanted-gradient mask by hand; "
                "use the node's wanted_grads()",
            )
        )
    return out


def mlx_compile_calls(code: str) -> list[re.Match[str]]:
    """Every use of MLX's ``compile`` in ``code``, which has had comments and strings blanked."""
    return list(_MLX_COMPILE.finditer(code))


def _check_mlx_compile(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix == SHAPELESS_OWNER:
        return []
    return [
        Violation(
            rel_posix,
            _line_of(code, m.start()),
            "mlx-compile",
            m.group(0),
            f"'{m.group(0)}' is MLX's compile, called outside {SHAPELESS_OWNER}: its shapeless "
            "trace gives an empty broadcast one element (LCD-1062); build the fused steps "
            "through gpu::ShapelessFused",
        )
        for m in mlx_compile_calls(code)
    ]


def _check_mps_product(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix == PRODUCT_OWNER:
        return []
    return [
        Violation(
            rel_posix,
            _line_of(code, m.start()),
            "mps-product",
            m.group(0),
            f"MPSGraph's matrix product is formed outside {PRODUCT_OWNER}, which keeps it "
            "from aborting (LCD-1319); call lucid::compile::matrix_product",
        )
        for m in _MPS_PRODUCT.finditer(code)
    ]


def _check_tls_setters(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix.startswith("bindings/"):
        return []
    out: list[Violation] = []
    for m in _TLS_SETTER.finditer(code):
        raw = re.sub(r"\s+", "", m.group("sym"))
        if raw.endswith("set_inference_enabled"):
            target, owners = "set_inference_enabled", GRAD_MODE_OWNERS
            guard = "core/GradMode.* or bindings/"
        elif raw == "GradMode::set_enabled":
            target, owners = "GradMode::set_enabled", GRAD_MODE_OWNERS
            guard = "NoGradGuard / GradModeGuard"
        elif raw == "PhantomMode::set_enabled":
            target, owners = "PhantomMode::set_enabled", PHANTOM_MODE_OWNERS
            guard = "PhantomModeGuard"
        else:
            target, owners = "set_current_tracer", TRACER_OWNERS
            guard = "compile::TracerDetach"
        if rel_posix in owners:
            continue
        out.append(
            Violation(
                rel_posix,
                _line_of(code, m.start()),
                "tls-setter",
                target,
                f"bare '{target}(' outside its owner / bindings/ risks skipping restore on throw "
                f"(LCD-1042, LCD-1045, LCD-1126); use {guard}",
            )
        )
    return out


def _check_backend_framework(rel_posix: str, raw: str, code: str) -> list[Violation]:
    headers: tuple[str, ...]
    if rel_posix.startswith("backend/cpu/"):
        side, other, name, headers = "cpu", "MLX", _MLX_NAME, _MLX_HEADERS
    elif rel_posix.startswith("backend/gpu/"):
        side, other, name, headers = "gpu", "Accelerate", _ACCELERATE_NAME, _ACCELERATE_HEADERS
    else:
        return []
    stripped = _strip_comments(raw)
    found = [(_line_of(code, m.start()), m.group(0)) for m in name.finditer(code)]
    found += [
        (_line_of(stripped, m.start()), m.group(1))
        for m in _INCLUDE.finditer(stripped)
        if m.group(1).startswith(headers)
    ]
    return [
        Violation(
            rel_posix,
            line,
            "backend-framework",
            re.sub(r"\s+", "", symbol),
            f"'{symbol}' is {other}, named in backend/{side}/ (Hard Rule H3): the CPU stream is "
            "Accelerate only and the GPU stream MLX only; cross over through "
            "Dispatcher::for_device",
        )
        for line, symbol in found
    ]


def _check_hand_built_result(rel_posix: str, code: str) -> list[Violation]:
    if rel_posix == RESULT_OWNER or _layer_of(rel_posix) == "test":
        return []
    return [
        Violation(
            rel_posix,
            _line_of(code, m.start()),
            "hand-built-result",
            "TensorImpl",
            "a TensorImpl built by hand skips the extent check: build a result with "
            "helpers::fresh (core/Helpers.h), or list the file's sites and reason in _HAND_BUILT",
        )
        for m in _HAND_BUILT_RESULT.finditer(code)
    ]


def _check_host_buffer(rel_posix: str, code: str) -> list[Violation]:
    """One violation per file: what is listed is that the file computes on the host at all."""
    cast = _ELEMENT_CAST.search(code) if rel_posix.startswith(_ABOVE_BACKENDS) else None
    if cast is None:
        return []
    return [
        Violation(
            rel_posix,
            _line_of(code, cast.start()),
            "host-buffer",
            _HOST_BUFFER_CAST,
            f"'{cast.group(0)}' reads a host buffer as elements above the backends (Hard Rule "
            "H3): put the CPU kernel in backend/cpu on Accelerate, or list the file in "
            "_HOST_BUFFER_OWNERS with the reason",
        )
    ]


def scan_file(path: Path, engine: Path = ENGINE) -> list[Violation]:
    """Scan a single C++/ObjC++ file under ``engine`` for all 13 invariants."""
    rel_posix = path.resolve().relative_to(engine.resolve()).as_posix()
    raw = path.read_text(encoding="utf-8", errors="replace")
    code = strip_code(raw)
    violations: list[Violation] = []
    violations.extend(_check_includes(rel_posix, raw, engine))
    violations.extend(_check_extern_ops(rel_posix, code))
    violations.extend(_check_cblas(rel_posix, code))
    violations.extend(_check_lapack(rel_posix, code))
    violations.extend(_check_gpu_lapack(rel_posix, code))
    violations.extend(_check_goto(rel_posix, code))
    violations.extend(_check_hand_grad_mask(rel_posix, code))
    violations.extend(_check_mlx_compile(rel_posix, code))
    violations.extend(_check_mps_product(rel_posix, code))
    violations.extend(_check_tls_setters(rel_posix, code))
    violations.extend(_check_backend_framework(rel_posix, raw, code))
    violations.extend(_check_hand_built_result(rel_posix, code))
    violations.extend(_check_host_buffer(rel_posix, code))
    return violations


def scan_engine(
    engine: Path = ENGINE,
    allowlist: dict[tuple[str, str, str], tuple[str, str]] | None = None,
    hand_built: Mapping[str, tuple[int, str]] | None = None,
) -> tuple[list[Violation], list[tuple[str, str, str]], list[Violation]]:
    """Scan ``engine`` and partition findings into ``(new_violations, stale_allowlist, allowed_hits)``.

    ``hand_built`` left ``None`` is ``_HAND_BUILT`` with the default ``allowlist`` and empty with
    a given one: both describe the real tree.
    """
    table = _ALLOWLIST if allowlist is None else allowlist
    if hand_built is None:
        hand_built = _HAND_BUILT if allowlist is None else {}
    expected = {key: 1 for key in table}
    expected |= {
        (path, "hand-built-result", "TensorImpl"): sites for path, (sites, _) in hand_built.items()
    }
    files = sorted(p for p in engine.rglob("*") if p.is_file() and p.suffix in SUFFIXES)

    by_key: dict[tuple[str, str, str], list[Violation]] = {}
    for f in files:
        for v in scan_file(f, engine):
            by_key.setdefault((v.path, v.rule, v.target), []).append(v)

    new_violations: list[Violation] = []
    allowed_hits: list[Violation] = []
    for key, hits in sorted(by_key.items(), key=lambda kv: (kv[0][0], kv[1][0].line)):
        if len(hits) == expected.get(key):
            allowed_hits.extend(hits)
        else:
            new_violations.extend(hits)

    checked_files = {f.resolve().relative_to(engine.resolve()).as_posix() for f in files}
    stale: list[tuple[str, str, str]] = [
        key
        for key, sites in sorted(expected.items())
        if key[0] not in checked_files or len(by_key.get(key, ())) < sites
    ]
    return new_violations, stale, allowed_hits


def check(
    engine: Path = ENGINE,
    allowlist: dict[tuple[str, str, str], tuple[str, str]] | None = None,
    hand_built: Mapping[str, tuple[int, str]] | None = None,
    *,
    list_allowed: bool = False,
) -> int:
    """Run all C++ layer checks on ``engine``. Returns 0 if clean, 1 on violation."""
    table = _ALLOWLIST if allowlist is None else allowlist
    if hand_built is None:
        hand_built = _HAND_BUILT if allowlist is None else {}
    new_violations, stale, allowed_hits = scan_engine(engine, table, hand_built)

    if list_allowed:
        for v in allowed_hits:
            if v.rule == "hand-built-result":
                label, reason = "hand", hand_built[v.path][1]
            else:
                label, reason = table[(v.path, v.rule, v.target)]
            print(f"  allowed [{label}] {v.path}:{v.line} [{v.rule}] {v.target} — {reason}")

    if new_violations:
        print("[check_cpp_layers] C++ layer / boundary violations found:")
        for v in new_violations:
            print(f"  {v.path}:{v.line}: [{v.rule}] {v.detail}")

    if stale:
        print("[check_cpp_layers] Stale allow-list entries (resolved: remove, or lower the count):")
        for path, rule, target in stale:
            print(f"  {path} [{rule}] {target}")

    if new_violations or stale:
        total = len(new_violations) + len(stale)
        print(
            f"\n[check_cpp_layers] {total} problem(s) ({len(new_violations)} new, {len(stale)} stale)."
        )
        return 1

    print(
        f"[check_cpp_layers] all C++ layer rules OK "
        f"(13 invariants checked, {len(allowed_hits)} listed site(s) on _ALLOWLIST)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate C++ engine layer DAG and boundary invariants."
    )
    parser.add_argument(
        "--engine",
        type=Path,
        default=ENGINE,
        help="Path to lucid/_C directory (default: %(default)s)",
    )
    parser.add_argument("--list", action="store_true", help="List existing allow-listed violations")
    args = parser.parse_args(argv)
    return check(args.engine.resolve(), list_allowed=args.list)


if __name__ == "__main__":
    sys.exit(main())
