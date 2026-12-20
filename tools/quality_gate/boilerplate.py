"""Which lines of a source file are scaffolding, and how many of a span carry logic.

jscpd reports a clone pair from 8 lines / 50 tokens.  An import header crosses
that window with no logic in it, and adopting a shared helper (the change the
gate should welcome) hands the same header to several files — that is not a
copied rule.  ``Boilerplate`` reads one file and answers, for a clone's line
span, how many lines hold logic and how many are import statements; the
duplication collector ignores a pair that is mostly import header
(``collectors/duplication.py``, LCD-1144).

Scaffolding is an import statement (Python ``import`` / ``from … import``,
parenthesised continuations included; C++ ``#include`` / ``#import``), a blank
line, a comment, or C++ ``#pragma once``.  A docstring is prose and counts as
logic — except at the edge of a span next to the import header, where jscpd's
window starts inside it (it splits a string per line): the cut part is not a
copied docstring.
"""

import ast
import io
import re
import tokenize
from dataclasses import dataclass

# Tokens that carry no code: layout and comments.
_LAYOUT = frozenset(
    {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
)

# C++: what to blank before reading a line.  Strings come first so a ``//``
# or ``/*`` inside one is not a comment; a raw string may span lines.
_CPP_LEXEME = re.compile(
    r"""
      //[^\n]*                                # line comment
    | /\*.*?\*/                               # block comment
    | R"(?P<tag>[^()\\\s]{0,16})\(.*?\)(?P=tag)"  # raw string literal
    | "(?:\\.|[^"\\\n])*"                     # string literal
    | '(?:\\.|[^'\\\n])*'                     # character literal
    """,
    re.DOTALL | re.VERBOSE,
)
_CPP_IMPORT = re.compile(r"#\s*(?:include|import)\b")
_CPP_PRAGMA_ONCE = re.compile(r"#\s*pragma\s+once\s*$")


@dataclass(frozen=True)
class SpanReading:
    """What a clone's line span holds: lines of logic, lines of import statements."""

    logic: int
    imports: int


@dataclass(frozen=True)
class Boilerplate:
    """One file's scaffolding lines, by 1-based line number."""

    imports: frozenset[int]  # lines of an import statement
    scaffold: frozenset[int]  # imports, blank lines, comments
    docstrings: tuple[tuple[int, int], ...] = ()  # (first, last) line of a multi-line docstring

    def read(self, first: int, last: int) -> SpanReading:
        """Count the logic and import lines of ``first..last`` (inclusive)."""
        span = range(first, last + 1)
        imports = [n for n in span if n in self.imports]
        cut = self._cut_docstring(first, last, imports)
        logic = sum(1 for n in span if n not in self.scaffold and n not in cut)
        return SpanReading(logic, len(imports))

    def _cut_docstring(self, first: int, last: int, imports: list[int]) -> set[int]:
        """Lines of a docstring that the span starts or ends inside, beside the import header.

        The tail of a docstring that began before the span (jscpd's window opens
        on its closing quotes) or the opening of one that ends after it, with
        only blank lines or comments between it and the first/last import.  A
        docstring the span holds whole stays logic.
        """
        cut: set[int] = set()
        if not imports:
            return cut
        for lo, hi in self.docstrings:
            if lo < first <= hi <= last and hi < imports[0] and self._bare(hi + 1, imports[0]):
                cut.update(range(first, hi + 1))
            elif first <= lo <= last < hi and lo > imports[-1] and self._bare(imports[-1] + 1, lo):
                cut.update(range(lo, last + 1))
        return cut

    def _bare(self, first: int, stop: int) -> bool:
        """Whether lines ``first..stop-1`` are all scaffolding."""
        return all(n in self.scaffold for n in range(first, stop))


def classify(path: str, source: str) -> Boilerplate | None:
    """Read *source*; ``None`` when it cannot be read (the caller then keeps the clone)."""
    if path.endswith(".py"):
        return _python(source)
    return _cpp(source)


def _python(source: str) -> Boilerplate | None:
    try:
        tree = ast.parse(source)
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (SyntaxError, tokenize.TokenError, ValueError):
        return None
    code: set[int] = set()  # lines holding a token (a multi-line string covers all its lines)
    for tok in tokens:
        if tok.type not in _LAYOUT:
            code.update(range(tok.start[0], tok.end[0] + 1))
    imports: set[int] = set()
    elsewhere: set[int] = set()  # lines where another statement starts (``import x; y = 1``)
    docstrings: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            imports.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        elif isinstance(node, ast.stmt):
            elsewhere.add(node.lineno)
            if _is_docstring(node) and node.end_lineno and node.end_lineno > node.lineno:
                docstrings.append((node.lineno, node.end_lineno))
    imports -= elsewhere
    last = len(source.splitlines()) + 1
    scaffold = {n for n in range(1, last + 1) if n not in code} | imports
    return Boilerplate(frozenset(imports), frozenset(scaffold), tuple(sorted(docstrings)))


def _is_docstring(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _cpp(source: str) -> Boilerplate:
    masked = _CPP_LEXEME.sub(_mask, source)
    imports: set[int] = set()
    scaffold: set[int] = set()
    for number, line in enumerate(masked.splitlines(), start=1):
        text = line.strip()
        if _CPP_IMPORT.match(text):
            imports.add(number)
            scaffold.add(number)
        elif not text or _CPP_PRAGMA_ONCE.match(text):
            scaffold.add(number)
    return Boilerplate(frozenset(imports), frozenset(scaffold))


def _mask(match: re.Match[str]) -> str:
    """A comment becomes blanks; a literal becomes ``x`` (it is code), keeping the line breaks."""
    blank = " " if match.group().startswith(("//", "/*")) else "x"
    return re.sub(r"[^\n]", blank, match.group())
