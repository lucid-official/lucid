"""Unit tests for ``tools/check_cpp_layers.py`` (AE-8 / GitHub #314).

Verifies that:
1. The current ``lucid/_C/`` tree passes with 0 new violations and 0 stale
   ``_ALLOWLIST`` entries.
2. Injecting each of the 12 violation classes (upward ``#include``, unauthorized
   ``extern ... _op(``, ``cblas_`` outside ``Blas.cpp``, LAPACK symbol outside
   ``Lapack.cpp``, ``cpu::lapack_`` in ``backend/gpu``, ``goto``, a hand-built
   wanted-gradient mask, an MLX ``compile`` outside ``ShapelessFused.h``, and
   a bare TLS setter outside its owner / ``bindings/``) into a tree causes
   ``check_cpp_layers`` to report the violation and return 1; the tenth is a
   backend naming the other backend's framework (H3), the eleventh a
   ``TensorImpl`` built by hand outside ``helpers::fresh``.
3. Canonical owner files (``autograd/GraphOps.h``, ``backend/cpu/Blas.cpp``,
   ``backend/cpu/Lapack.cpp``) and downward ``#include``s are permitted.
4. Resolving a listed violation triggers the stale ``_ALLOWLIST`` ratchet.
"""

import sys
from pathlib import Path

import pytest

_TOOLS_DIR = str(Path(__file__).resolve().parents[3] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import check_cpp_layers
import check_layers


def _write(engine: Path, rel_path: str, content: str) -> Path:
    target = engine / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def test_real_engine_tree_passes() -> None:
    new_violations, stale, allowed_hits = check_cpp_layers.scan_engine()
    assert new_violations == []
    assert stale == []
    listed = len(check_cpp_layers._ALLOWLIST) + len(check_cpp_layers._HAND_BUILT_SITES)
    assert len(allowed_hits) == listed
    assert check_cpp_layers.check() == 0
    assert check_layers.check() == 0


@pytest.mark.parametrize(
    ("rel_path", "snippet", "expected_rule", "expected_target"),
    [
        # 1. Upward #include against the C++ layer DAG
        (
            "core/BadInclude.cpp",
            '#include "../ops/bfunc/Add.h"\n',
            "upward-include",
            "../ops/bfunc/Add.h",
        ),
        (
            "backend/cpu/BadInclude.cpp",
            '#include "../../autograd/Engine.h"\n',
            "upward-include",
            "../../autograd/Engine.h",
        ),
        (
            "backend/gpu/CrossBackend.h",
            '#include "../cpu/Lapack.h"\n',
            "upward-include",
            "../cpu/Lapack.h",
        ),
        (
            "optim/CrossPeer.cpp",
            '#include "../ops/bfunc/Add.h"\n',
            "upward-include",
            "../ops/bfunc/Add.h",
        ),
        # 2. Unauthorized extern ... _op( forward declarations
        (
            "autograd/SomeNode.cpp",
            "extern TensorImplPtr mul_op(const TensorImplPtr&, const TensorImplPtr&);\n",
            "extern-op",
            "mul_op",
        ),
        (
            "core/BadForwardDecl.cpp",
            "TensorImplPtr sub_op(const TensorImplPtr& a, const TensorImplPtr& b);\n",
            "extern-op",
            "sub_op",
        ),
        # 3. cblas_ outside backend/cpu/Blas.cpp
        (
            "backend/cpu/CpuBackend.h",
            "void f() { cblas_sgemm(0, 0, 0, 1, 1, 1, 1.0f, nullptr, 1, nullptr, 1, 0.0f, nullptr, 1); }\n",
            "cblas-outside-blas",
            "cblas_sgemm",
        ),
        # 4. LAPACK symbols outside backend/cpu/Lapack.cpp
        (
            "ops/linalg/BadLapack.cpp",
            "void f() { int info = 0; sgetrf_(nullptr, nullptr, nullptr, nullptr, nullptr, &info); }\n",
            "lapack-outside-lapack",
            "sgetrf_",
        ),
        (
            "backend/cpu/CpuBackend.h",
            "using lapack_int = __LAPACK_int;\n",
            "lapack-outside-lapack",
            "__LAPACK_int",
        ),
        # 5. cpu::lapack_ inside backend/gpu/
        (
            "backend/gpu/GpuBackend.h",
            "void f(float* a, int n, int* info) { cpu::lapack_inv_f32(a, n, info); }\n",
            "gpu-cpu-lapack",
            "cpu::lapack_inv_f32",
        ),
        # 6. Rule H13: goto statements
        ("ops/ufunc/BadGoto.cpp", "void f() { goto cleanup; cleanup: return; }\n", "goto", "goto"),
        # 7. LCD-839: the wanted-gradient mask spelled by hand
        (
            "nn/BadMask.cpp",
            "void f() { const std::array<bool, 3> grad_mask{true, false, true}; }\n",
            "hand-grad-mask",
            "grad_mask",
        ),
        (
            "backend/BadMaskParam.h",
            "void g(const std::array<bool, 2>& dx_mask = {true, true});\n",
            "hand-grad-mask",
            "dx_mask",
        ),
        (
            "nn/BadBraceList.cpp",
            "void f() { g({this->needs_input_grad(0), this->needs_input_grad(1)}); }\n",
            "hand-grad-mask",
            "needs_input_grad{...}",
        ),
        # 8. LCD-1072: MLX's compile outside gpu::ShapelessFused (every spelling is held in
        # test_shapeless_compile_routing.py; these are the two LCD-1062's scan missed)
        (
            "backend/gpu/BadCompile.h",
            "auto f = ::mlx::core::compile(g, true);\n",
            "mlx-compile",
            "mlx::core::compile",
        ),
        (
            "ops/bfunc/BadCompile.cpp",
            "using namespace mlx::core;\nauto f = compile(g, true);\n",
            "mlx-compile",
            "compile",
        ),
        # 9. LCD-1045 / LCD-1126: bare TLS setters outside GradMode.*, Tracer.*, PhantomMode.h
        #    and bindings/
        (
            "core/BadGrad.cpp",
            "void f() { GradMode::set_enabled(false); }\n",
            "tls-setter",
            "GradMode::set_enabled",
        ),
        (
            "nn/BadInference.cpp",
            "void f() { GradMode::set_inference_enabled(true); }\n",
            "tls-setter",
            "set_inference_enabled",
        ),
        (
            "ops/utils/BadInferenceBare.cpp",
            "void f() { set_inference_enabled(false); }\n",
            "tls-setter",
            "set_inference_enabled",
        ),
        (
            "nn/BadTracer.cpp",
            "void f() { lucid::compile::set_current_tracer(nullptr); }\n",
            "tls-setter",
            "set_current_tracer",
        ),
        (
            "core/GradMode.cpp",
            "void f() { set_current_tracer(nullptr); }\n",
            "tls-setter",
            "set_current_tracer",
        ),
        (
            "compile/Tracer.cpp",
            "void f() { GradMode::set_enabled(true); }\n",
            "tls-setter",
            "GradMode::set_enabled",
        ),
        (
            "nn/BadPhantom.cpp",
            "void f() { PhantomMode::set_enabled(true); }\n",
            "tls-setter",
            "PhantomMode::set_enabled",
        ),
        (
            "ops/utils/BadPhantomQualified.cpp",
            "void f() { lucid::PhantomMode::set_enabled(false); }\n",
            "tls-setter",
            "PhantomMode::set_enabled",
        ),
        (
            "core/GradMode.cpp",
            "void f() { PhantomMode::set_enabled(true); }\n",
            "tls-setter",
            "PhantomMode::set_enabled",
        ),
        # 10. Rule H3, read from the other side
        (
            "backend/cpu/BadMlx.h",
            "auto f(const ::mlx::core::array& a);\n",
            "backend-framework",
            "mlx::",
        ),
        ("backend/cpu/BadMlxAlias.cpp", "namespace m = mx :: core;\n", "backend-framework", "mx::"),
        (
            "backend/cpu/BadMlxInclude.cpp",
            "#include <mlx/ops.h>\n",
            "backend-framework",
            "mlx/ops.h",
        ),
        (
            "backend/gpu/BadVdsp.cpp",
            "void f(float* a) { vDSP_vclr(a, 1, 4); }\n",
            "backend-framework",
            "vDSP_vclr",
        ),
        (
            "backend/gpu/BadVforce.h",
            "void f(float* a, const int* n) { vvexpf(a, a, n); }\n",
            "backend-framework",
            "vvexpf",
        ),
        ("backend/gpu/BadBnns.mm", "BNNSFilter f;\n", "backend-framework", "BNNSFilter"),
        (
            "backend/gpu/BadAccelerate.h",
            "#include <Accelerate/Accelerate.h>\n",
            "backend-framework",
            "Accelerate/Accelerate.h",
        ),
        # 11. LCD-1077: a TensorImpl built past the extent check
        (
            "nn/BadForward.cpp",
            "auto out = std::make_shared<TensorImpl>(std::move(s), shape, dt, device, false);\n",
            "hand-built-result",
            "TensorImpl",
        ),
        (
            "compile/BadOutput.mm",
            "outputs.push_back(std::make_shared<\n    lucid::TensorImpl>(s, shape, dt, dev));\n",
            "hand-built-result",
            "TensorImpl",
        ),
        (
            "nn/BadConst.cpp",
            "auto out = std::make_shared<const TensorImpl>(s, shape, dt, device, false);\n",
            "hand-built-result",
            "TensorImpl",
        ),
        (
            "nn/BadNothrow.cpp",
            "auto* t = new (std::nothrow) TensorImpl(s, shape, dt, device, false);\n",
            "hand-built-result",
            "TensorImpl",
        ),
        (
            "bindings/bad_bind.cpp",
            "auto* t = new ::lucid::TensorImpl(s, shape, dt, dev, false);\n",
            "hand-built-result",
            "TensorImpl",
        ),
        # 12. Rule H3 read forwards: host compute above the backends
        (
            "ops/ufunc/BadLoop.cpp",
            "void f(std::byte* p) { reinterpret_cast<float*>(p)[0] = 0; }\n",
            "host-buffer",
            "reinterpret_cast",
        ),
        (
            "kernel/BadTemplate.h",
            "template <typename T> T g(const void* p) { return *reinterpret_cast<const T*>(p); }\n",
            "host-buffer",
            "reinterpret_cast",
        ),
        (
            "nn/BadComplex.cpp",
            "auto* z(void* p) { return reinterpret_cast<std::complex<double>*>(p); }\n",
            "host-buffer",
            "reinterpret_cast",
        ),
        # 13. MPSGraph's matrix product outside its owner (LCD-1319)
        (
            "compile/OpEmitters/BadEmitter.mm",
            "void f() { [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; }\n",
            "mps-product",
            "matrixMultiplicationWithPrimaryTensor",
        ),
    ],
)
def test_injected_violation_is_reported(
    tmp_path: Path, rel_path: str, snippet: str, expected_rule: str, expected_target: str
) -> None:
    engine = tmp_path / "lucid" / "_C"
    _write(engine, rel_path, snippet)

    new_violations, stale, _ = check_cpp_layers.scan_engine(engine, allowlist={})
    assert stale == []
    assert len(new_violations) == 1
    v = new_violations[0]
    assert v.path == rel_path
    assert v.rule == expected_rule
    assert v.target == expected_target
    assert check_cpp_layers.check(engine, allowlist={}) == 1


def test_canonical_owner_files_and_downward_includes_are_allowed(tmp_path: Path) -> None:
    engine = tmp_path / "lucid" / "_C"
    _write(engine, "api.h", "#pragma once\n")
    _write(engine, "core/TensorImpl.h", '#include "../api.h"\n')
    _write(engine, "tensor/TensorMeta.h", '#include "../core/TensorImpl.h"\n')
    _write(
        engine,
        "backend/cpu/Blas.cpp",
        '#include "../../core/TensorImpl.h"\n'
        "void gemm() { cblas_sgemm(0, 0, 0, 1, 1, 1, 1.0f, nullptr, 1, nullptr, 1, 0.0f, nullptr, 1); }\n",
    )
    _write(
        engine,
        "backend/cpu/Lapack.cpp",
        "using i32 = __LAPACK_int;\n"
        "void lu() { sgetrf_(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); }\n",
    )
    _write(
        engine,
        "autograd/GraphOps.h",
        '#include "../core/TensorImpl.h"\n'
        "extern TensorImplPtr add_op(const TensorImplPtr& a, const TensorImplPtr& b);\n",
    )
    _write(
        engine,
        "ops/bfunc/Add.h",
        '#include "../../autograd/GraphOps.h"\n'
        "// cblas_sgemm sgetrf_ goto cpu::lapack_inv_f32 in a comment are ignored\n"
        'const char* doc = "cblas_sgemm sgetrf_ goto cpu::lapack_inv_f32";\n'
        "TensorImplPtr add_op(const TensorImplPtr& a, const TensorImplPtr& b);\n",
    )
    _write(
        engine,
        "ops/bfunc/Saves.cpp",
        "// std::array<bool, 3> grad_mask in a comment is ignored\n"
        "void f() { const std::array<bool, 2> saves{true, false}; }\n"
        "bool g(const Node& n) { return n.needs_input_grad(0) || n.needs_input_grad(1); }\n",
    )
    _write(
        engine,
        "backend/gpu/ShapelessFused.h",
        "auto fused = ::mlx::core::compile(steps, /*shapeless=*/true);\n",
    )
    _write(
        engine,
        "compile/OpEmitters/_Product.h",
        "void f() { [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; }\n",
    )
    _write(
        engine,
        "core/GradMode.cpp",
        "void f() { GradMode::set_enabled(false); set_inference_enabled(true); }\n",
    )
    _write(
        engine,
        "core/OtherMode.cpp",
        "// GradMode::set_enabled(false) PhantomMode::set_enabled(true) in a comment are ignored\n"
        'const char* doc = "GradMode::set_enabled(false) set_inference_enabled(true)";\n'
        "void f() { Determinism::set_enabled(true); PhantomModeGuard guard(true); }\n",
    )
    _write(
        engine,
        "core/PhantomMode.h",
        "struct PhantomModeGuard { explicit PhantomModeGuard(bool on) { "
        "PhantomMode::set_enabled(on); } };\n",
    )
    _write(
        engine,
        "compile/Tracer.cpp",
        "namespace lucid::compile { struct Tracer; }\n"
        "// mx::compile(f, true) in a comment is ignored\n"
        'const char* doc = "mlx::core::compile(f, true)";\n'
        "void f(lucid::compile::Tracer& t) { t.compile(1); set_current_tracer(&t); }\n",
    )
    _write(
        engine,
        "backend/cpu/Own.cpp",
        "// mlx::core::add in a comment is ignored\n" "void f(float* a) { vDSP_vclr(a, 1, 4); }\n",
    )
    _write(
        engine,
        "backend/gpu/Own.h",
        "#include <mlx/ops.h>\n"
        "// vDSP_vclr and Accelerate in a comment are ignored\n"
        'const char* kernel = "vvexpf(x) simd_sum(x)";\n'
        "auto f(const ::mlx::core::array& a);\n",
    )
    _write(engine, "nn/Linear.cpp", '#include "../ops/bfunc/Add.h"\n')
    _write(
        engine,
        "core/Helpers.h",
        "auto f() { return std::make_shared<TensorImpl>(s, shape, dt, device, false); }\n",
    )
    _write(engine, "test/core/test_x.cpp", "auto t = std::make_shared<TensorImpl>(s, shape);\n")
    _write(
        engine,
        "nn/Fresh.cpp",
        "// make_shared<TensorImpl> in a comment is ignored\n"
        "auto out = helpers::fresh(std::move(s), shape, dt, device);\n"
        "auto n = std::make_shared<TensorImplNode>(); std::weak_ptr<TensorImpl> w;\n",
    )
    _write(
        engine,
        "bindings/bind_ops.cpp",
        '#include "../nn/Linear.cpp"\n'
        "void bind() { GradMode::set_enabled(true); set_inference_enabled(false); "
        "set_current_tracer(nullptr); PhantomMode::set_enabled(true); }\n",
    )

    new_violations, stale, _ = check_cpp_layers.scan_engine(engine, allowlist={})
    assert new_violations == []
    assert stale == []
    assert check_cpp_layers.check(engine, allowlist={}) == 0


def test_allowlist_ratchet_detects_stale_and_duplicate_entries(tmp_path: Path) -> None:
    engine = tmp_path / "lucid" / "_C"
    _write(
        engine,
        "autograd/Engine.cpp",
        "extern TensorImplPtr add_op(const TensorImplPtr&, const TensorImplPtr&);\n",
    )
    allowlist = {
        ("autograd/Engine.cpp", "extern-op", "add_op"): ("2026-10-14", "AE-7"),
        ("autograd/Engine.cpp", "upward-include", "../ops/gfunc/Gfunc.h"): ("2026-10-14", "AE-7"),
    }

    # The upward-include entry is no longer present -> stale allow-list failure.
    new_violations, stale, allowed_hits = check_cpp_layers.scan_engine(engine, allowlist=allowlist)
    assert new_violations == []
    assert len(allowed_hits) == 1
    assert stale == [("autograd/Engine.cpp", "upward-include", "../ops/gfunc/Gfunc.h")]
    assert check_cpp_layers.check(engine, allowlist=allowlist) == 1


def test_the_listing_names_both_kinds_of_allowed_site(capsys: pytest.CaptureFixture[str]) -> None:
    assert check_cpp_layers.check(list_allowed=True) == 0
    out = capsys.readouterr().out
    assert "allowed [hand] " in out and "allowed [2026-10-14] " in out


def test_hand_built_allow_list_counts_sites(tmp_path: Path) -> None:
    engine = tmp_path / "lucid" / "_C"
    site = "auto t = std::make_shared<TensorImpl>(s, shape, dt, device, false);\n"
    _write(engine, "autograd/Node.cpp", site * 2)
    key = ("autograd/Node.cpp", "hand-built-result", "TensorImpl")

    def scan(sites: int) -> tuple[int, list[tuple[str, str, str]], int]:
        new, stale, allowed = check_cpp_layers.scan_engine(
            engine, allowlist={}, hand_built={"autograd/Node.cpp": (sites, "why")}
        )
        return len(new), stale, len(allowed)

    assert scan(2) == (0, [], 2)
    assert scan(1) == (2, [], 0)  # one more site than listed fails
    assert scan(3) == (2, [key], 0)  # one fewer is stale: lower the count
