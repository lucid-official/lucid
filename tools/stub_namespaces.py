"""Hand-written stub classes vs the runtime objects they describe.

gen_pyi types ``tensor.pyi``'s ``Tensor`` header by hand, so regenerating
cannot correct it and the freshness diff cannot see it drift: gen_pyi skipped
thirteen registry methods as "already in the header" when nothing there
defined them, and the header omitted another thirteen methods (LCD-357,
:func:`class_drift`).  ``tools/check_stubs.py`` runs it on every generated
stub, with :func:`module_all_drift` for ``lucid/__init__.pyi``.  Stdlib only,
so the check type-checks on its own.
"""

import annotationlib
import ast
import inspect
from collections.abc import Callable, Sequence


def _split_top(params: str) -> list[str]:
    out: list[str] = []
    depth, cur = 0, ""
    for ch in params + ",":
        if ch == "," and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
            continue
        depth += ch in "[("
        depth -= ch in "])"
        cur += ch
    return out


def _stub_params(fn: ast.FunctionDef) -> list[str]:
    a = fn.args
    names = [p.arg for p in (*a.posonlyargs, *a.args)]
    if a.vararg is not None:
        names.append("*" + a.vararg.arg)
    names += [p.arg for p in a.kwonlyargs]
    if a.kwarg is not None:
        names.append("**" + a.kwarg.arg)
    return names


def _stub_members(cls: ast.ClassDef) -> dict[str, ast.FunctionDef | None]:
    members: dict[str, ast.FunctionDef | None] = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef):
            members[node.name] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            members[node.target.id] = None
        elif isinstance(node, ast.Assign):
            members.update({t.id: None for t in node.targets if isinstance(t, ast.Name)})
    return members


def _signature_params(fn: object) -> list[str] | None:
    """``fn``'s parameters after ``self``, spelled as :func:`_stub_params` spells them.

    ``Format.STRING`` leaves annotations unevaluated: inside ``Tensor`` an
    annotation's ``int`` resolves to the ``Tensor.int`` method, so
    evaluating ``stride``'s ``int | None`` raises.
    """
    if not callable(fn):
        return None
    try:
        signature = inspect.signature(fn, annotation_format=annotationlib.Format.STRING)
    except (TypeError, ValueError):
        return None
    names = []
    for p in signature.parameters.values():
        prefix = "*" if p.kind is p.VAR_POSITIONAL else "**" if p.kind is p.VAR_KEYWORD else ""
        names.append(prefix + p.name)
    return names[1:]


def _stub_methods(cls: ast.ClassDef) -> dict[str, list[ast.FunctionDef]]:
    """Each method's definitions, several for an overload; properties left out."""
    methods: dict[str, list[ast.FunctionDef]] = {}
    for node in cls.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        decorators = [ast.unparse(d) for d in node.decorator_list]
        if any(d == "property" or d.endswith((".setter", ".deleter")) for d in decorators):
            continue
        methods.setdefault(node.name, []).append(node)
    return methods


def _method_drift(qualname: str, defs: list[ast.FunctionDef], want: list[str]) -> list[str]:
    """A lone definition names exactly ``want``; each overload, a subset of it."""
    if len(defs) == 1:
        got = _stub_params(defs[0])[1:]
        if got == want:
            return []
        return [f"{qualname}: stub ({', '.join(got)}), runtime ({', '.join(want)})"]
    bare = {p.lstrip("*") for p in want}
    problems = []
    for overload in defs:
        unknown = [p for p in _stub_params(overload)[1:] if p.lstrip("*") not in bare]
        if unknown:
            problems.append(
                f"{qualname}: overload names ({', '.join(unknown)}), "
                f"runtime ({', '.join(want)})"
            )
    return problems


def class_drift(
    stub: str, runtime: type, forwarded: Callable[[str], list[str] | None]
) -> list[str]:
    """Every disagreement between the stub's class ``runtime.__name__`` and *runtime*.

    Each public name on the class needs a stub, and each stubbed method
    names the parameters it takes.  A method that takes ``*args, **kwargs``
    and passes them on is held to what ``forwarded(name)`` says it binds;
    ``None`` from either skips the comparison, not the name.
    """
    name = runtime.__name__
    cls = next(n for n in ast.parse(stub).body if isinstance(n, ast.ClassDef) and n.name == name)
    have = {n for n in dir(runtime) if not n.startswith("_")}
    stubbed = {n for n in _stub_members(cls) if not n.startswith("_")}
    problems = [f"{name}.{n}: in the stub, not at runtime" for n in sorted(stubbed - have)]
    problems += [f"{name}.{n}: at runtime, not in the stub" for n in sorted(have - stubbed)]
    for method, defs in sorted(_stub_methods(cls).items()):
        if method.startswith("_") or method not in have:
            continue
        want = _signature_params(getattr(runtime, method))
        if want is not None and any(p.startswith("**") for p in want):
            want = forwarded(method)
        if want is not None:
            problems += _method_drift(f"{name}.{method}", defs, want)
    return problems


def module_all_drift(stub: str, all_names: Sequence[str], *, module: str = "lucid") -> list[str]:
    """Every name in *all_names* not explicitly exported by the module *stub*.

    Under PEP 484 (``mypy --strict`` / ``--no-implicit-reexport``, pyright),
    an import in a ``.pyi`` stub only re-exports a symbol when written in the
    redundant ``X as X`` alias form.
    """
    exported: set[str] = set()
    for node in ast.parse(stub).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exported.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            exported.add(node.target.id)
        elif isinstance(node, ast.Assign):
            exported.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            exported.update(alias.asname for alias in node.names if alias.asname is not None)
    return [
        f"{module}.{n}: in {module}.__all__, not exported in {module}/__init__.pyi"
        for n in all_names
        if n not in exported
    ]
