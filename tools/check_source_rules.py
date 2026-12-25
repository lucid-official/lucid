#!/usr/bin/env python3
"""tools/check_source_rules.py — Hard Rules that are properties of one file.

Each rule is a property of one source file, so each is checked per file
(rules that compare one file's names with another's are
``tools/check_api_surface.py``):

* **H1** (``future-annotations``) — no ``from __future__ import
  annotations``, in ``lucid/`` and ``tools/``.  Python 3.14 evaluates
  annotations lazily (PEP 649); the import turns every annotation back
  into a string.
* ``except-parens`` — multiple exception types in an ``except`` clause are
  parenthesized (``except (A, B):``), in ``lucid/`` and ``tools/``, so tools
  and environments whose Python parser predates PEP 758 can still parse the
  source (LCD-648).  Except for H2, the rules below do not read ``tools/``,
  which converts the reference framework's checkpoints and names it.
* **H2** (``engine-alias``) — whatever is imported from ``lucid._C``, in
  ``lucid/`` and ``tools/``, is bound with an explicit ``_C_{name}`` alias,
  so a reader can tell a foreign symbol.  ``importlib`` calls are not read.
* **H5** (``ref-import``, ``ref-name``) — the reference framework is
  imported, and named, only in ``lucid/test/_fixtures/ref_framework.py``.
  Every other test takes the ``ref`` fixture.  The name is read from that
  file's ``_REF_NAME``, so it is written down once.
* **H6** (``gpu-name``) — the other vendor's GPU API is not named, inside an
  identifier either; Lucid's GPU is ``metal``.
* **D-WEB-WORDS** — ``web/src`` and ``web/content``, the docs site's copy,
  obey H5 (``ref-name``) and H6.
* **H9** (``variadic-stub``) — a stub declares no ``**`` parameter and no
  untyped ``*`` parameter (``*args``, or annotated ``object`` or ``Any``).  A
  typed, named variadic such as ``*tensors: Tensor`` is a true variadic.
* **S8** (``private-example``) — no docstring example imports a private
  ``lucid._`` name.
* **T-XFAIL** (``xfail-pin``) — a test under ``lucid/test/`` pins a deferred
  defect with ``xfail(strict=True, reason="LCD-...")`` and never calls
  ``pytest.xfail()`` while it runs.  A reason computed at run time is not read.
* **P-OUT-OF-SCOPE** (``out-of-scope``) — ``lucid/`` names no exchange format,
  other vendor's compute stack or ``__*_function__`` protocol that Lucid does
  not support.
* **H7** (``string-annotation``) — no annotation is a string.  A name used
  only for typing is imported under ``TYPE_CHECKING``.  ``Literal[...]``
  arguments and ``Annotated`` metadata are values, not types.
* ``dead-path`` — prose does not name a ``lucid.`` path that is gone.  Prose
  is a comment or a bare string (a docstring) in Python, and any line of
  C++ or Markdown.  Nothing is imported to check a path.  Its longest
  prefix that is a module (a ``.py`` or ``.pyi`` file, or a directory) must
  be followed by a name that module binds at its top level: a def, a class,
  an assignment, an import, ``__all__`` or a star import.  Only that first
  name is checked, not the attributes after it.  A module with
  ``__getattr__`` or a ``globals()`` write binds every name.  After
  ``lucid._tensor._metal_views`` was deleted, nine places still named it as
  the live owner of Metal views (LCD-587).  Two kinds of prose are let
  through.  A sentence that says the path was deleted, removed or renamed,
  or that there is no such path, is history or a contract (``_GONE``).  A
  name in ``EXCUSES`` is not a path at all, and each entry gives the reason.
  Where a module has a stub, the stub and the ``.py``'s own bindings are
  its names: ``lucid`` serves its API lazily, so its ``__getattr__`` says
  nothing about which names exist.

A site that already broke a rule when its check arrived is in
``EXEMPTIONS``, dated and tied to an issue.  An exemption covers one symbol
in one file, and one that no longer matches anything is itself a violation.

Usage::

    python3 tools/check_source_rules.py            # the whole tree the rules read
    python3 tools/check_source_rules.py --staged   # the staged blobs (pre-commit)
    python3 tools/check_source_rules.py PATH ...   # these files

Exit 1 on any violation.  ``lucid/test/unit/test_source_rules.py`` runs the
whole tree; ``.githooks/pre-commit`` runs ``--staged``, so a commit can
neither add a violation nor carry one along in a file it touches.  The
script uses the standard library only.
"""

import argparse
import ast
import functools
import io
import os
import re
import subprocess
import sys
import tokenize
from collections.abc import Callable, Collection, Iterable, Iterator
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Self, override

REPO_ROOT = Path(__file__).resolve().parent.parent
LUCID = "lucid"
TOOLS = "tools"
WEB = "web"
REF_FILE = "lucid/test/_fixtures/ref_framework.py"
TEXT_SUFFIXES = frozenset({".py", ".pyi", ".h", ".hpp", ".cpp", ".mm", ".md"})
PYTHON_SUFFIXES = frozenset({".py", ".pyi"})
# The docs site's hand-written copy: what D-WEB-WORDS reads.
WEB_ROOTS = ("web/src", "web/content")
WEB_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".mjs", ".css", ".json", ".md", ".mdx", ".html"})
TEST_PREFIX = "lucid/test/"
# Assembled so that this file passes its own H6 check.
# No word boundaries: ``_`` is a word character, so ``get_x_<name>`` and
# ``_X_<NAME>`` would pass a ``\b`` pattern.
_GPU_WORD = re.compile("cu" + "da", re.IGNORECASE)
# Assembled for the same reason as above: tests of this rule live in ``lucid/``.
_OUT_OF_SCOPE = re.compile(
    "|".join(
        (
            "on" + "nx",
            "direct" + "ml",
            "tensor" + "rt",
            # Short enough to sit inside a word (``TrainingLoop``): no letter may touch.
            "(?<![a-z])(?:nc" + "cl|gl" + "oo|ro" + "cm)(?![a-z])",
            "__[a-z]+_function__",
        )
    ),
    re.IGNORECASE,
)
# A docstring line that imports from Tier 3, ``lucid._*``.
_PRIVATE_IMPORT = re.compile(
    r"^\s*(?:(?:>>>|\.\.\.)\s+)?"
    r"(?:from\s+lucid\._"
    r"|import\s+(?:[\w.]+\s*,\s*)*lucid\._"
    r"|from\s+lucid\s+import\s+\(?[^#\n]*(?<![\w.])_(?!_))"
)
_ISSUE_ID = re.compile(r"LCD-\d+")
# Calls whose first argument names a module to import.
_IMPORTERS = frozenset({"import_module", "importorskip", "__import__"})
# A ``lucid.`` path in prose.  Not part of a URL, a file name, a longer path,
# a ``<lucid.Node ...>`` repr or a ``lucid.compile.trace/v1`` format tag.
_DOTTED = re.compile(r"(?<![\w./<-])lucid(?:\.[A-Za-z_]\w*)+(?![\w/])")
_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n\s*\n")
# Words by which a sentence says a path is gone, or was never there.
_GONE = re.compile(
    r"\b(?:deleted|removed|retired|renamed|superseded|formerly|took out"
    r"|there is no|there are no|neither|does not exist|do not exist)\b",
    re.IGNORECASE,
)
_CPP_COMMENT = re.compile(r"\s*(?://+|/\*+|\*+/?)")


class Violation(NamedTuple):
    path: str
    line: int
    rule: str
    text: str
    symbol: str = ""  # what an ``Exemption`` names

    @override
    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.text}"


class Exemption(NamedTuple):
    """A site that broke a rule before its check did, and why it still stands."""

    rule: str  # the violation's tag, such as ``engine-alias``
    path: str
    symbol: str  # ``Violation.symbol``
    since: str
    reason: str
    issue: str

    @override
    def __str__(self) -> str:
        return f"{self.rule} {self.symbol} ({self.issue}, since {self.since})"


def reconcile(
    found: Iterable[Violation], exemptions: Iterable[Exemption], judged: Collection[str]
) -> list[Violation]:
    """``found`` less what is exempt, plus each exemption nothing needs any more.

    Only an exemption whose file is in ``judged`` was looked at, so only those
    can be stale.
    """
    exemptions = tuple(exemptions)
    by_site = {(e.rule, e.path, e.symbol): e for e in exemptions}
    used: set[Exemption] = set()
    left: list[Violation] = []
    for violation in found:
        exemption = by_site.get((violation.rule, violation.path, violation.symbol))
        if exemption is None:
            left.append(violation)
        else:
            used.add(exemption)
    left.extend(
        Violation(e.path, 0, "stale-exemption", f"{e} matches nothing: delete it")
        for e in exemptions
        if e.path in judged and e not in used
    )
    return left


# H2: names the check found bound bare when it arrived (LCD-841 B1F renames them).
_BARE_ENGINE_NAMES: dict[str, tuple[str, ...]] = {
    "lucid/_ops/composite/_pow2.py": ("_C_engine",),
    "lucid/compile/__init__.py": ("Tracer",),
    "lucid/compile/_core/attention_probe.py": ("TraceGraph",),
    "lucid/compile/_core/bn_runstats.py": ("TensorImpl", "TraceGraph", "Tracer"),
    "lucid/compile/_core/buffer_writes.py": ("Tracer",),
    "lucid/compile/_core/call_values.py": ("Tracer",),
    "lucid/compile/_core/custom_backward.py": ("TraceGraph", "Tracer", "VjpRegion"),
    "lucid/compile/_core/index_strict.py": ("TraceGraph",),
    "lucid/compile/_core/signature.py": ("Tracer",),
    "lucid/compile/_core/trace_context.py": ("Tracer",),
    "lucid/compile/_debug/trace_dump.py": ("OpNode", "TensorMeta", "TraceGraph"),
    "lucid/compile/_entry/decode_step.py": ("Tracer",),
    "lucid/compile/_entry/function.py": ("Tracer",),
    "lucid/compile/_entry/fused_step.py": ("CompiledExecutable", "TraceGraph", "Tracer"),
    "lucid/compile/_entry/module.py": ("TraceGraph", "Tracer"),
    "lucid/compile/_entry/segmented_step.py": ("CompiledExecutable", "Tracer"),
    "lucid/compile/_entry/step.py": ("Tracer",),
    "lucid/coreml/_build.py": (
        "BlobWriter",
        "MilProgram",
        "PackagePaths",
        "TraceGraph",
        "TraceNode",
        "Tracer",
    ),
    "lucid/coreml/_model.py": ("TensorImpl",),
    "lucid/coreml/_shared.py": ("BlobWriter", "PackagePaths", "TensorImpl"),
    "lucid/test/unit/device/test_zero_dim_cpu_device_mixing.py": ("DeviceMismatch",),
    "lucid/test/unit/ops/test_ldexp_frexp_exact.py": ("_C_engine",),
    "lucid/test/unit/tensor/test_free_fn_methods.py": ("_C_engine",),
    "lucid/test/unit/test_engine_load_hint.py": (
        "_MACOS_FLOOR",
        "_engine_load_hint",
        "_macos_floor_error",
    ),
    "tools/gen_pyi.py": ("engine",),
}

_DATED = "2026-12-25"


def _exempt(rule: str, path: str, reason: str, *symbols: str) -> Iterator[Exemption]:
    for symbol in symbols:
        yield Exemption(rule, path, symbol, _DATED, reason, "LCD-841")


_SIMPLIFIER = "lucid/test/unit/compile/test_cancelling_sums_compiled.py"
_WALK_BUDGET = "lucid/test/unit/compile/test_compile_walk_budget.py"

EXEMPTIONS: tuple[Exemption, ...] = (
    *(
        exemption
        for path, names in _BARE_ENGINE_NAMES.items()
        for exemption in _exempt("engine-alias", path, "B1F renames the import", *names)
    ),
    *_exempt(
        "variadic-stub",
        "lucid/__init__.pyi",
        "the context manager protocol passes the exception triple, which is not read",
        "_GradScope.__exit__(*args)",
        "inference_mode.__exit__(*args)",
    ),
    *_exempt(
        "variadic-stub",
        "lucid/__init__.pyi",
        "load() forwards them to its unpickler, whose keywords are pickle.Unpickler's",
        "load(**pickle_load_args)",
    ),
    *_exempt(
        "out-of-scope",
        "lucid/nn/utils/fusion.py",
        "names the serialised-graph consumers a fused model helps, not a feature of Lucid",
        "on" + "nx",
    ),
    *_exempt(
        "out-of-scope",
        "lucid/_tensor/tensor.py",
        "declared None so that a foreign override protocol is refused, not supported",
        "__lucid_function__",
    ),
    *_exempt(
        "xfail-pin",
        _SIMPLIFIER,
        "strict only where MPSGraph's simplifier folds the graph (macOS 27 on)",
        "test_a_term_recomputed_rather_than_reused_is_not_yet_seen:not-strict",
        "test_a_sum_recomputed_rather_than_reused_is_not_yet_seen:not-strict",
        "test_a_sum_seen_through_a_view_is_not_yet_guarded:not-strict",
        "test_a_half_precision_sum_is_not_yet_rounded_before_the_subtraction:not-strict",
        "test_a_complex_sum_is_not_yet_guarded:not-strict",
    ),
    *_exempt(
        "xfail-pin",
        _WALK_BUDGET,
        "a hang that depends on the machine's MPSGraph: CI's runner returns, an M4 Max does not",
        "test_long_rotation_chain_returns:not-strict",
        "test_passthrough_chain_returns:not-strict",
    ),
    *_exempt(
        "xfail-pin",
        "lucid/test/unit/compile/test_optimizer.py",
        "a design difference of the compiled LBFGS, stated in place; no defect is deferred",
        "<module>:no-issue",
    ),
    *_exempt(
        "xfail-pin",
        "lucid/test/unit/factories/test_factory_contract.py",
        "engine gaps listed in _ENGINE_GAPS, pinned before the rule had a check",
        "_cases:no-issue",
    ),
    *_exempt(
        "xfail-pin",
        "lucid/test/unit/ops/test_scatter_reduce_untouched.py",
        "no int64 scatter_amax/amin kernel on Metal, pinned before the rule had a check",
        "_integer_cases:no-issue",
    ),
)


def ref_name(root: Path = REPO_ROOT) -> str:
    """The reference framework's package name, from ``_REF_NAME`` in its file."""
    tree = ast.parse((root / REF_FILE).read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_REF_NAME" for t in node.targets)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    raise LookupError(f"{REF_FILE} assigns no _REF_NAME string")


class _Rules:
    """The checks, bound to the reference framework's name."""

    def __init__(self, ref: str) -> None:
        self.ref_word = re.compile(re.escape(ref), re.IGNORECASE)
        self.ref_module = re.compile(re.escape(ref) + r"\w*", re.IGNORECASE)

    def _is_ref_module(self, name: str) -> bool:
        return self.ref_module.fullmatch(name.split(".")[0]) is not None

    def text(self, path: str, source: str) -> Iterator[Violation]:
        """H5 ``ref-name`` and H6, line by line."""
        for number, line in enumerate(source.splitlines(), 1):
            if path != REF_FILE and self.ref_word.search(line):
                yield Violation(path, number, "ref-name", line.strip()[:100])
            if match := _GPU_WORD.search(line):
                yield Violation(path, number, "gpu-name", line.strip()[:100], match[0].lower())

    def python(self, path: str, source: str, full: bool) -> Iterator[Violation]:
        """H1 and H2, and with ``full`` the ``lucid/`` rules, from the syntax tree."""
        try:
            tree = ast.parse(source, filename=path)
        except SyntaxError as e:
            yield Violation(path, e.lineno or 0, "syntax", e.msg)
            return
        package = ".".join(PurePosixPath(path).parts[:-1])
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield from _engine_aliases(path, package, node)
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                if any(alias.name == "annotations" for alias in node.names):
                    yield Violation(path, node.lineno, "future-annotations", ast.unparse(node))
            if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Tuple):
                segment = ast.get_source_segment(source, node.type) or ""
                if not (segment.startswith("(") and segment.endswith(")")):
                    yield Violation(path, node.lineno, "except-parens", f"except ({segment}):")
            if (
                full
                and path != REF_FILE
                and isinstance(node, (ast.Import, ast.ImportFrom, ast.Call))
                and self._imports_ref(node)
            ):
                yield Violation(path, node.lineno, "ref-import", ast.unparse(node))
        if not full:
            return
        if path.endswith(".pyi"):
            yield from _stub_variadics(path, tree)
        if path.startswith(TEST_PREFIX) and "xfail" in source:
            yield from _xfail_pins(path, tree)
        for annotation in _annotations(tree):
            for found in _string_types(annotation):
                yield Violation(path, found.lineno, "string-annotation", repr(found.value))

    def _imports_ref(self, node: ast.Import | ast.ImportFrom | ast.Call) -> bool:
        if isinstance(node, ast.Import):
            return any(self._is_ref_module(alias.name) for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            return node.level == 0 and self._is_ref_module(node.module or "")
        if not node.args:
            return False
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        first = node.args[0]
        return (
            name in _IMPORTERS
            and isinstance(first, ast.Constant)
            and isinstance(first.value, str)
            and self._is_ref_module(first.value)
        )


def _string_types(annotation: ast.expr) -> Iterator[ast.Constant]:
    """String constants used as types, skipping ``Literal`` and ``Annotated`` metadata."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        yield annotation
        return
    if isinstance(annotation, ast.Subscript):
        base = annotation.value
        name = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
        if name == "Literal":
            return
        yield from _string_types(base)
        if name == "Annotated" and isinstance(annotation.slice, ast.Tuple):
            yield from _string_types(annotation.slice.elts[0])
            return
        yield from _string_types(annotation.slice)
        return
    for child in ast.iter_child_nodes(annotation):
        if isinstance(child, ast.expr):
            yield from _string_types(child)


def _engine_aliases(
    path: str, package: str, node: ast.Import | ast.ImportFrom
) -> Iterator[Violation]:
    """H2: each name ``node`` takes from ``lucid._C`` and binds without a ``_C_`` alias."""
    module = f"{_absolute(node, package)}." if isinstance(node, ast.ImportFrom) else ""
    for alias in node.names:
        if _in_engine(module + alias.name) and not (alias.asname or "").startswith("_C_"):
            short = alias.name.rpartition(".")[2].removeprefix("_C_").lstrip("_")
            text = f"{alias.name}: bind it as _C_{short}"
            yield Violation(path, node.lineno, "engine-alias", text, alias.name)


def _in_engine(dotted: str) -> bool:
    return dotted == "lucid._C" or dotted.startswith("lucid._C.")


def _scoped(node: ast.AST, scope: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Every node with the dotted names of the classes and functions holding it."""
    for child in ast.iter_child_nodes(node):
        inner = scope
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = f"{scope}.{child.name}" if scope else child.name
        yield inner, child
        yield from _scoped(child, inner)


def _stub_variadics(path: str, tree: ast.Module) -> Iterator[Violation]:
    """H9: the ``*`` and ``**`` parameters of a stub that hide its signature."""
    for scope, node in _scoped(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        star, double = node.args.vararg, node.args.kwarg
        hidden = [f"**{double.arg}"] if double is not None else []
        if star is not None and (
            star.arg in ("args", "kwargs")
            or star.annotation is None
            or ast.unparse(star.annotation) in ("object", "Any")
        ):
            hidden.append(f"*{star.arg}")
        for parameter in hidden:
            symbol = f"{scope}({parameter})"
            yield Violation(path, node.lineno, "variadic-stub", symbol, symbol)


def _xfail_pins(path: str, tree: ast.Module) -> Iterator[Violation]:
    """T-XFAIL: an xfail mark that would not report its fix, and a run-time xfail."""
    constants = {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name) and isinstance(node.value.value, str)
    }
    imported = {
        a.asname or a.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "pytest"
        for a in node.names
        if a.name == "xfail"
    }
    called: set[ast.expr] = set()
    # ``_scoped`` yields a call before the attribute it calls.
    for scope, node in _scoped(tree):
        problems: list[str] = []
        if isinstance(node, ast.Call) and _is_name_chain(node.func):
            name = ast.unparse(node.func)
            if name == "pytest.xfail" or name in imported:
                problems.append("run-time")
            elif _is_xfail_mark(name):
                called.add(node.func)
                problems.extend(_mark_problems(node, constants))
        elif isinstance(node, ast.Attribute) and node.attr == "xfail" and node not in called:
            if _is_xfail_mark(ast.unparse(node)):
                problems.extend(("not-strict", "no-issue"))
        for problem in problems:
            symbol = f"{scope or '<module>'}:{problem}"
            yield Violation(path, getattr(node, "lineno", 0), "xfail-pin", symbol, symbol)


def _is_name_chain(node: ast.expr) -> bool:
    """Whether ``node`` is ``xfail`` or a dotted name ending in it."""
    if isinstance(node, ast.Attribute):
        return node.attr == "xfail"
    return isinstance(node, ast.Name)


def _is_xfail_mark(name: str) -> bool:
    return name == "mark.xfail" or name.endswith(".mark.xfail")


def _mark_problems(mark: ast.Call, constants: dict[str, str]) -> Iterator[str]:
    given = {k.arg: k.value for k in mark.keywords}
    strict = given.get("strict")
    if not (isinstance(strict, ast.Constant) and strict.value is True):
        yield "not-strict"
    reason = given.get("reason")
    if reason is None:
        yield "no-issue"
        return
    if isinstance(reason, ast.Name):
        text = constants.get(reason.id)
    elif isinstance(reason, ast.Constant) or isinstance(reason, ast.JoinedStr):
        parts = (n.value for n in ast.walk(reason) if isinstance(n, ast.Constant))
        text = "".join(str(p) for p in parts)
    else:
        text = None  # looked up at run time
    if text is not None and _ISSUE_ID.search(text) is None:
        yield "no-issue"


def _private_examples(path: str, source: str) -> Iterator[Violation]:
    """S8: a docstring line that imports from ``lucid._*``."""
    # Most files have no such line, and parsing them again would cost seconds.
    if not any(map(_PRIVATE_IMPORT.match, source.splitlines())):
        return
    for prose in _strings(ast.parse(source)):
        for offset, line in enumerate(prose.text.splitlines()):
            if _PRIVATE_IMPORT.match(line):
                text = line.strip()
                yield Violation(path, prose.line + offset, "private-example", text, text)


def _out_of_scope(path: str, source: str) -> Iterator[Violation]:
    """P-OUT-OF-SCOPE: a word for something Lucid does not support."""
    if _OUT_OF_SCOPE.search(source) is None:
        return
    for number, line in enumerate(source.splitlines(), 1):
        if match := _OUT_OF_SCOPE.search(line):
            word = match[0].lower()
            yield Violation(path, number, "out-of-scope", line.strip()[:100], word)


def _annotations(tree: ast.AST) -> Iterator[ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                if arg is not None and arg.annotation is not None:
                    yield arg.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


# ── dead-path ────────────────────────────────────────────────────────────────


class Excuse(NamedTuple):
    """A ``lucid.`` name in prose that is not a path to check, and why."""

    pattern: str  # matched against the whole dotted name
    reason: str
    path: str = ""  # only in this file; "" is every file


EXCUSES: tuple[Excuse, ...] = (
    Excuse(
        r"lucid\.(?:metal\.)?[A-Z]\w*Tensor",
        "a legacy type name: a string Tensor.type() returns and takes back "
        "(lucid/_tensor/_to.py), never an attribute",
    ),
    Excuse(
        r"lucid\.lucid\.bfloat16",
        "the wrong legacy name a bfloat16 tensor used to report, quoted",
        "lucid/test/unit/tensor/test_tensor_type_takes_dtypes_and_legacy_names.py",
    ),
    Excuse(r"lucid\.(?:xxx|foo|X)", "a placeholder for any top-level name"),
)


class _Binds(NamedTuple):
    """What a module's top level binds: names, star-import sources, or anything."""

    names: frozenset[str]
    stars: tuple[str, ...]
    any_name: bool


class ModuleIndex:
    """The ``lucid`` modules and the names each binds, read without importing.

    A module is a ``.py`` or ``.pyi`` file, or a directory — Python imports a
    directory without ``__init__.py`` as a namespace package.  The engine's
    names are its stub's, ``lucid/_C/engine.pyi``.
    """

    def __init__(self, paths: Iterable[str], read: Callable[[str], str]) -> None:
        self._read = read
        self._files: dict[str, list[str]] = {}
        self._binds: dict[str, _Binds] = {}
        self._resolved: dict[str, bool] = {}
        for path in paths:
            parts = PurePosixPath(path).parts
            if parts[0] != LUCID:
                continue
            for depth in range(1, len(parts)):
                self._files.setdefault(".".join(parts[:depth]), [])
            stem = PurePosixPath(path).stem
            if PurePosixPath(path).suffix in PYTHON_SUFFIXES:
                module = parts[:-1] if stem == "__init__" else (*parts[:-1], stem)
                self._files.setdefault(".".join(module), []).append(path)

    @classmethod
    def of_tree(cls, root: Path) -> Self:
        """Every module under ``root/lucid`` as it is on disk."""
        paths: list[str] = []
        for directory, subdirs, files in os.walk(root / LUCID):
            subdirs[:] = [d for d in subdirs if d != "__pycache__"]
            relative = Path(directory).relative_to(root).as_posix()
            paths.extend(f"{relative}/{name}" for name in files)
        return cls(paths, lambda path: (root / path).read_text(errors="ignore"))

    def resolves(self, dotted: str) -> bool:
        """Whether ``dotted``'s modules exist and the first name after them is bound."""
        if dotted not in self._resolved:
            self._resolved[dotted] = self._resolve(dotted)
        return self._resolved[dotted]

    def _resolve(self, dotted: str) -> bool:
        module, *rest = dotted.split(".")
        while rest and f"{module}.{rest[0]}" in self._files:
            module = f"{module}.{rest.pop(0)}"
        if not rest or (rest[0].startswith("__") and rest[0].endswith("__")):
            return True
        return self._defines(module, rest[0], set())

    def _defines(self, module: str, name: str, seen: set[str]) -> bool:
        if module in seen:
            return False
        seen.add(module)
        binds = self._binds_of(module)
        if binds.any_name or name in binds.names:
            return True
        for star in binds.stars:
            if star.partition(".")[0] != LUCID:
                return True  # another package's names are not indexed
            if star in self._files and self._defines(star, name, seen):
                return True
        return False

    def _binds_of(self, module: str) -> _Binds:
        if module not in self._binds:
            files = [(p, self._read(p)) for p in self._files.get(module, [])]
            self._binds[module] = _module_binds(module, files)
        return self._binds[module]


@functools.cache
def tree_index(root: Path = REPO_ROOT) -> ModuleIndex:
    """The index of ``root``'s tree, built once per process."""
    return ModuleIndex.of_tree(root)


def _module_binds(module: str, files: list[tuple[str, str]]) -> _Binds:
    # Where a stub lists the names a lazy module serves, the ``.py``'s
    # ``__getattr__`` or ``globals()`` write says nothing more.
    has_stub = any(PurePosixPath(path).suffix == ".pyi" for path, _ in files)
    names: set[str] = set()
    stars: list[str] = []
    any_name = False
    for path, source in files:
        try:
            tree = ast.parse(source, filename=path)
        except SyntaxError:
            return _Binds(frozenset(), (), True)  # ``syntax`` reports it
        package = module if PurePosixPath(path).stem == "__init__" else module.rpartition(".")[0]
        bound: set[str] = set()
        for node in _module_level(tree.body):
            bound.update(_bound_by(node))
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                stars.append(_absolute(node, package))
        # A lazy ``__getattr__`` serves the names ``__all__`` lists (PEP 562);
        # without ``__all__`` nothing says which, nor after a ``globals()`` write.
        lazy = "__getattr__" in bound and "__all__" not in bound
        any_name = any_name or (not has_stub and (lazy or _writes_globals(tree)))
        names |= bound
    return _Binds(frozenset(names), tuple(stars), any_name)


def _module_level(statements: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Every statement that runs in the module's namespace, nested blocks included."""
    for node in statements:
        yield node
        for block in _blocks(node):
            yield from _module_level(block)


def _blocks(node: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        return [node.body, node.orelse]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [node.body]
    if isinstance(node, (ast.Try, ast.TryStar)):
        return [node.body, node.orelse, node.finalbody, *(h.body for h in node.handlers)]
    if isinstance(node, ast.Match):
        return [case.body for case in node.cases]
    return []


def _bound_by(node: ast.stmt) -> Iterator[str]:
    """The names ``node`` binds where it runs, and the names ``__all__`` lists."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            if alias.name != "*":
                yield alias.asname or alias.name.partition(".")[0]
    targets = _targets(node)
    for target in targets:
        yield from (n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    if (
        isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        and node.value is not None
        and any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets)
    ):
        for constant in ast.walk(node.value):
            if isinstance(constant, ast.Constant) and isinstance(constant.value, str):
                yield constant.value


def _targets(node: ast.stmt) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
        return [node.target]
    if isinstance(node, ast.TypeAlias):
        return [node.name]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [i.optional_vars for i in node.items if i.optional_vars is not None]
    return []


def _absolute(node: ast.ImportFrom, package: str) -> str:
    """The module ``from ... import *`` reads, made absolute."""
    if node.level == 0:
        return node.module or ""
    parts = package.split(".")
    base = parts[: len(parts) - node.level + 1]
    return ".".join([*base, node.module] if node.module else base)


def _writes_globals(tree: ast.Module) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "globals"
        for n in ast.walk(tree)
    )


class _Prose(NamedTuple):
    """A block of prose and the source line it starts on."""

    line: int
    text: str


def _prose(path: str, source: str) -> list[_Prose]:
    suffix = PurePosixPath(path).suffix
    if suffix in PYTHON_SUFFIXES:
        return _python_prose(source)
    if suffix == ".md":
        return [_Prose(1, source)]
    comments: list[tuple[int, str]] = []
    blocks: list[_Prose] = []
    for number, line in enumerate(source.splitlines(), 1):
        if marker := _CPP_COMMENT.match(line):
            comments.append((number, line[marker.end() :]))
        else:
            blocks.append(_Prose(number, line))  # string literals: messages
    return blocks + _runs(comments)


def _python_prose(source: str) -> list[_Prose]:
    """Each run of comment lines, and each bare string — a docstring."""
    comments: list[tuple[int, str]] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                comments.append((token.start[0], token.string.lstrip("#")))
        tree = ast.parse(source)
    except (tokenize.TokenError, SyntaxError):
        return []  # ``syntax`` reports it
    return _runs(comments) + _strings(tree)


def _strings(tree: ast.AST) -> list[_Prose]:
    """Each bare string: a docstring."""
    return [
        _Prose(node.value.lineno, node.value.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]


def _runs(lines: list[tuple[int, str]]) -> list[_Prose]:
    """``(line number, text)`` pairs joined into blocks of consecutive lines."""
    blocks: list[_Prose] = []
    texts: list[str] = []
    start = 0
    for number, text in lines:
        if texts and number != start + len(texts):
            blocks.append(_Prose(start, "\n".join(texts)))
            texts = []
        if not texts:
            start = number
        texts.append(text)
    if texts:
        blocks.append(_Prose(start, "\n".join(texts)))
    return blocks


def _told_as_history(text: str, match: re.Match[str]) -> bool:
    """Whether the sentence around ``match`` says the path was deleted or renamed."""
    ends = [end.end() for end in _SENTENCE_END.finditer(text, 0, match.start())]
    after = _SENTENCE_END.search(text, match.end())
    sentence = text[ends[-1] if ends else 0 : after.start() if after else len(text)]
    # The words count, not the paths: ``lucid.x.gone`` says nothing.
    return _GONE.search(_DOTTED.sub(" ", sentence)) is not None


def excuse_for(path: str, name: str, excuses: Iterable[Excuse] = EXCUSES) -> Excuse | None:
    """The excuse that lets ``name`` stand in ``path``'s prose, if any."""
    for excuse in excuses:
        if excuse.path in ("", path) and re.fullmatch(excuse.pattern, name):
            return excuse
    return None


def dead_paths(
    path: str, source: str, index: ModuleIndex, excuses: Iterable[Excuse] = EXCUSES
) -> Iterator[Violation]:
    """Each ``lucid.`` path ``path``'s prose names that does not resolve."""
    excuses = tuple(excuses)
    # Resolve every mention first; only a file with a dead one is worth
    # tokenizing to find which mentions are prose.
    dead = {
        name
        for name in {m.group() for m in _DOTTED.finditer(source)}
        if not index.resolves(name) and excuse_for(path, name, excuses) is None
    }
    if not dead:
        return
    for prose in _prose(path, source):
        for match in _DOTTED.finditer(prose.text):
            name = match.group()
            if name in dead and not _told_as_history(prose.text, match):
                line = prose.line + prose.text.count("\n", 0, match.start())
                yield Violation(path, line, "dead-path", f"{name} does not resolve")


def _scope(path: str) -> str | None:
    """``lucid``, ``tools`` or ``web`` for a repo-relative path the rules read."""
    top, _, _ = path.partition("/")
    suffix = Path(path).suffix
    if top == LUCID and suffix in TEXT_SUFFIXES:
        return LUCID
    if top == TOOLS and suffix in PYTHON_SUFFIXES:
        return TOOLS
    if suffix in WEB_SUFFIXES and any(path.startswith(f"{root}/") for root in WEB_ROOTS):
        return WEB
    return None


def check(
    sources: Iterable[tuple[str, str]],
    ref: str,
    index: ModuleIndex | None = None,
    excuses: Iterable[Excuse] = EXCUSES,
    exemptions: Iterable[Exemption] = (),
) -> list[Violation]:
    """Every violation in ``(repo-relative path, source text)`` pairs.

    ``index`` resolves the ``lucid.`` paths prose names; by default it is
    this checkout's tree.  ``exemptions`` are taken out, and one that names a
    checked file and matches nothing in it is reported.
    """
    rules = _Rules(ref)
    modules = index or tree_index()
    excuses = tuple(excuses)
    found: list[Violation] = []
    judged: set[str] = set()
    for path, source in sources:
        scope = _scope(path)
        if scope is None:
            continue
        judged.add(path)
        if scope == WEB:
            found.extend(rules.text(path, source))
            continue
        if scope == LUCID:
            found.extend(rules.text(path, source))
            found.extend(_out_of_scope(path, source))
            found.extend(dead_paths(path, source, modules, excuses))
        if Path(path).suffix in PYTHON_SUFFIXES:
            python = list(rules.python(path, source, full=scope == LUCID))
            found.extend(python)
            if scope == LUCID and not any(v.rule == "syntax" for v in python):
                found.extend(_private_examples(path, source))
    return reconcile(found, exemptions, judged)


def tree_sources(root: Path = REPO_ROOT) -> Iterator[tuple[str, str]]:
    """Every checked file of the tree under ``root``, as on disk."""
    for top in (LUCID, TOOLS, *WEB_ROOTS):
        for file in sorted((root / top).rglob("*")):
            path = file.relative_to(root).as_posix()
            if _scope(path) is not None and "__pycache__" not in file.parts and file.is_file():
                yield path, file.read_text(errors="ignore")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def staged_sources(root: Path) -> Iterator[tuple[str, str]]:
    """The staged blob of every added, copied, modified or renamed file.

    ``root`` is any directory of the repository whose index is read — the
    hook's checkout, which is not this script's when a worktree that
    predates the script borrows the main checkout's copy.
    """
    names = _git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    for path in filter(None, names.split("\0")):
        if _scope(path) is not None:
            yield path, _git(root, "show", f":{path}")


def path_sources(paths: Iterable[str], root: Path = REPO_ROOT) -> Iterator[tuple[str, str]]:
    """The given files, as they are on disk; a file outside ``root`` is skipped."""
    for given in paths:
        file = Path(given).resolve()
        if file.is_relative_to(root):
            yield file.relative_to(root).as_posix(), file.read_text(errors="ignore")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check the per-file source rules (see the module docstring)."
    )
    parser.add_argument("paths", nargs="*", help="files (default: lucid/, tools/)")
    parser.add_argument("--staged", action="store_true", help="check the staged blobs")
    args = parser.parse_args(argv)
    root = REPO_ROOT
    sources: Iterable[tuple[str, str]]
    if args.staged:
        # The hook's checkout, which is not this script's when a worktree
        # borrows the main checkout's copy: its modules are the ones to find.
        root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
        sources = staged_sources(Path.cwd())
    elif args.paths:
        sources = path_sources(args.paths)
    else:
        sources = tree_sources()
    exemptions = EXEMPTIONS
    if not args.staged and not args.paths:
        # The whole tree was read, so an exemption whose file is gone is stale too.
        sources = [*sources, *((e.path, "") for e in exemptions if not (root / e.path).exists())]
    found = check(sources, ref_name(), tree_index(root), exemptions=exemptions)
    for violation in found:
        print(violation, file=sys.stderr)
    if found:
        print(
            f"\n{len(found)} source-rule violation(s) — ``python -m tools.rules show"
            " <ID>`` says why each rule holds.\n"
            "  H5: take the ``ref`` fixture and say 'reference framework'.\n"
            "  dead-path: name what owns it now, or say the path was deleted"
            " (tools/check_source_rules.py EXCUSES for a name that is no path).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
