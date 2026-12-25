"""What may stand in a Metal kernel that is built with fast-math (LCD-1198).

``mx::compile`` and ``mx::fast::metal_kernel`` build their kernels at run time
with fast-math on, where a bare ``metal::log`` is ``metal::fast::log`` and an MLX
helper that calls one loses its relative accuracy (``log1p`` came back 40% off).
These scans hold the two ways in: the math spelled in our kernel sources, and the
MLX functions a fused graph reaches, through our own helpers too.

A new MLX function in a fused graph fails until it is listed with what was
checked; a fused graph that computes a transcendental also needs a case in
``test_activation_ulp.py``.
"""

import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest

import lucid
from lucid.test.unit.ops.test_activation_ulp import _CASES

_ENGINE = Path(lucid.__file__).parent / "_C"
# The MPSGraph and Core ML emitters build no MSL and fuse no MLX graph.
_NOT_SCANNED = {"compile", "coreml", "test", "build"}

_LOG_EXP = r"(?:log1p|log10|log2|log|expm1|exp10|exp2|exp)"
_BARE_METAL = re.compile(rf"\bmetal::(?:fast::)?{_LOG_EXP}\s*\(")
_UNQUALIFIED = re.compile(rf"(?<![\w:.])(?:fast::)?{_LOG_EXP}\s*\(")

# (file, call) -> why fast-math is harmless there.
_BARE_ALLOWED = {
    ("backend/gpu/PNorm.h", "metal::log("): (
        "log(s) of a sum in [1, n] scales e_lo <= 4e-6, the rounding of 1/p: its "
        "error reaches the norm below 1e-10 relative, and metal::precise::log "
        "leaves every measured norm unchanged"
    ),
}

# MLX function -> why a fused (fast-math) graph may call it.
_FUSED_ALLOWED = {
    "abs": "exact",
    "add": "IEEE arithmetic",
    "array": "a constant",
    "astype": "a conversion",
    "bitwise_and": "integers",
    "broadcast_to": "a view",
    "divide": "within 2.5 ulp in MSL's fast mode",
    "equal": "a comparison",
    "exp": "MLX calls metal::precise::exp",
    "expm1": "taken above -0.3 only, within 1 ulp there (gpu/Expm1.h)",
    "greater": "a comparison",
    "greater_equal": "a comparison",
    "issubdtype": "a dtype query",
    "less": "a comparison",
    "log": "MLX calls metal::precise::log",
    "logical_and": "bool",
    "maximum": "a selection",
    "minimum": "a selection",
    "multiply": "IEEE arithmetic",
    "negative": "exact",
    "not_equal": "a comparison",
    "power": "integer operands only (gpu/Pow.h, int_pow_steps)",
    "remainder": "integers",
    "reciprocal": "within 2.5 ulp in MSL's fast mode",
    "right_shift": "integers",
    "left_shift": "integers",
    "sigmoid": "bit-equal to the eager kernel in the pinned MLX; test_activation_ulp",
    "sqrt": "MLX calls metal::precise::sqrt",
    "square": "IEEE arithmetic",
    "subtract": "IEEE arithmetic",
    "sum": "IEEE arithmetic",
    "tanh": "MLX calls metal::precise::tanh",
    "where": "a selection",
    "zeros_like": "a constant",
}

# Helpers of ours a graph names but does not compile.
_NOT_FOLLOWED = {
    # ``Forward<FloorDiv>`` is called eagerly (``gpu_fn::fused``), never traced.
    "gpu_floor_divide_float32",
}

# GpuBackend method with a transcendental in a fused graph -> its ulp cases.
_TRANSCENDENTAL = {"exp", "expm1", "log", "power", "sigmoid", "sqrt", "tanh"}
_ULP_CASES = {
    "rsqrt": ("rsqrt",),
    "silu": ("silu",),
    "silu_backward": ("silu",),
    "gelu": ("gelu_tanh",),
    "gelu_backward": ("gelu_tanh",),
    "softplus": ("softplus",),
    "selu": ("selu",),
    "selu_backward": ("selu",),
    "mish": ("mish",),
    "mish_backward": ("mish",),
    # ``int_pow_steps``: ``power`` of integers, no rounding to lose.
    "backend/gpu/Pow.h": (),
}

_COMMENT_OR_STRING = re.compile(
    r'R"\((?P<raw>.*?)\)"|"(?P<str>(?:\\.|[^"\\\n])*)"|//[^\n]*|/\*.*?\*/', re.S
)
_FUSE = re.compile(
    r"\b(?:mlx_unary_fused|mlx_binary_fused|mlx_fused|shapeless_fused|fused_unary"
    r"|fused_binary|ShapelessFused\s+\w+|core::compile|mx::compile)\s*\("
)
_STRUCT = re.compile(r"\bstruct\s+(\w+)\b[^;{()\n]*\{")
_FUNCTION = re.compile(
    r"^[ \t]*(?:(?:inline|static|constexpr)[ \t]+)*(?!return\b|else\b)[\w:]+"
    r"(?:<[^;{}()\n]*>)?[\s&*]+(\w+)\s*\(",
    re.M,
)
# ``else if constexpr (...) {`` has the shape of a definition.
_KEYWORDS = {"constexpr", "for", "if", "switch", "while"}
_BODY = re.compile(r"\s*(?:const\s*)?\{")
_MLX_CALL = re.compile(r"(?:\bmx|\bmlx::core)::(\w+)\s*\(")
# A helper of ours a graph calls or is handed: ``name(``, ``name<``, ``name{``,
# ``&name`` or ``gpu::name``.  Members and MLX's own names are not followed.
_NAME = re.compile(
    r"(?<![\w.>])(?<!mx::)(?<!core::)(?<!std::)"
    r"(?:(?<=&)|(?<=gpu::)|(?<=gpu_fn::)|(?<=backend::))([A-Za-z_]\w*)"
    r"|(?<![\w.>:])([A-Za-z_]\w*)(?=\s*[({<])"
)
# Where the helpers a fused graph may call live.
_HELPERS = ("backend/gpu/", "ops/")


@cache
def _sources() -> dict[str, str]:
    """Every scanned source, by its path under ``_C``."""
    found = {}
    for path in sorted(_ENGINE.rglob("*")):
        name = path.relative_to(_ENGINE).as_posix()
        if path.suffix in {".h", ".cpp", ".mm"} and name.split("/")[0] not in _NOT_SCANNED:
            found[name] = path.read_text()
    return found


@cache
def _code(text: str) -> str:
    """``text`` with comments and string literals blanked, offsets kept."""
    return _COMMENT_OR_STRING.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def _closing(code: str, opening: int) -> int:
    """The offset after the bracket that closes ``code[opening]``."""
    pair = {"(": ")", "{": "}"}[code[opening]]
    depth = 0
    for at in range(opening, len(code)):
        depth += (code[at] == code[opening]) - (code[at] == pair)
        if not depth:
            return at + 1
    raise AssertionError(f"unbalanced {code[opening]!r}")


@cache
def _definitions() -> dict[str, list[str]]:
    """The bodies of our functions and structs, by name."""
    bodies: dict[str, list[str]] = {}
    for name, text in _sources().items():
        if not name.startswith(_HELPERS):
            continue
        code = _code(text)
        for match in _STRUCT.finditer(code):
            opening = match.end() - 1
            bodies.setdefault(match[1], []).append(code[opening : _closing(code, opening)])
        for match in _FUNCTION.finditer(code):
            after = _closing(code, match.end() - 1)
            brace = _BODY.match(code, after)
            if brace and match[1] not in _KEYWORDS:
                opening = brace.end() - 1
                bodies.setdefault(match[1], []).append(code[opening : _closing(code, opening)])
    return bodies


def _reached(span: str) -> set[str]:
    """The MLX functions ``span`` calls, itself or through our helpers."""
    calls: set[str] = set()
    seen: set[str] = set()
    pending = [span]
    while pending:
        body = pending.pop()
        calls.update(_MLX_CALL.findall(body))
        for name in {a or b for a, b in _NAME.findall(body)} - seen - _NOT_FOLLOWED:
            seen.add(name)
            pending.extend(_definitions().get(name, []))
    return calls


def _fused_graphs() -> Iterator[tuple[str, str, set[str]]]:
    """(file, enclosing GpuBackend method or "", MLX calls) of each fused graph."""
    for name, text in _sources().items():
        code = _code(text)
        for match in _FUSE.finditer(code):
            span = code[match.end() - 1 : _closing(code, match.end() - 1)]
            methods = re.findall(r"\bGpuBackend::(\w+)\s*\(", code[: match.start()])
            yield name, methods[-1] if methods else "", _reached(span)


def _bare_math(text: str) -> list[str]:
    """The log / exp calls of a source that fast-math would loosen."""
    found = [m[0] for m in _BARE_METAL.finditer(_code(text))]
    for match in _COMMENT_OR_STRING.finditer(text):
        msl = match["raw"] or match["str"]
        if msl and (match["raw"] or "metal::" in msl):
            msl = re.sub(r"//[^\n]*", "", msl)
            found += [m[0] for m in _BARE_METAL.finditer(msl)]
            found += [m[0] for m in _UNQUALIFIED.finditer(msl)]
    return found


def test_the_scan_sees_the_fused_graphs() -> None:
    graphs = list(_fused_graphs())
    methods = {method for _, method, _ in graphs}
    assert {key for key in _ULP_CASES if "/" not in key} <= methods
    # Through a helper (gpu/Log1p.h) and through a named functor.
    assert any(m == "softplus" and "log" in calls for _, m, calls in graphs)
    assert any(f.endswith("_Opmath.h") and "divide" in calls for f, _, calls in graphs)


def test_no_kernel_source_spells_a_bare_log_or_exp() -> None:
    found = {(name, call) for name, text in _sources().items() for call in _bare_math(text)}
    assert not found - set(_BARE_ALLOWED), "spell it metal::precise, or give a reason"
    assert not set(_BARE_ALLOWED) - found, "a listed call is gone: drop its entry"


@pytest.mark.parametrize(
    "source",
    [
        "float y = metal::log(x);",
        'auto k = make(R"( out[i] = exp(x[i]); )");',
        'body += "y = metal::fast::exp(x);";',
    ],
)
def test_a_bare_call_is_seen(source: str) -> None:
    assert _bare_math(source)


def test_every_mlx_function_of_a_fused_graph_is_listed() -> None:
    used = set().union(*(calls for _, _, calls in _fused_graphs()))
    assert not used - set(_FUSED_ALLOWED), "check it under fast-math, then list it"


def test_every_transcendental_fused_graph_has_an_ulp_case() -> None:
    owed = {method or name for name, method, calls in _fused_graphs() if calls & _TRANSCENDENTAL}
    assert owed <= set(_ULP_CASES)
    assert {case for cases in _ULP_CASES.values() for case in cases} <= set(_CASES)
