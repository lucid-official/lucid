"""jscpd: copy-pasted blocks across Python and C++.

A file's count is the number of clone pairs it takes part in (a pair inside
one file counts once).  A pair that is mostly import header is not counted
(``boilerplate.py``).  jscpd runs from npx at a pinned version; without Node
the collector fails rather than reporting no duplication.
"""

import json
import os
import shutil
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict, override

from tools.quality_gate import config
from tools.quality_gate.boilerplate import Boilerplate, classify
from tools.quality_gate.collectors import Collector, run_tool
from tools.quality_gate.core import Counts, GateError, Scope, is_cpp_target, is_py_target


def _npx() -> str:
    found = shutil.which("npx") or (
        "/opt/homebrew/bin/npx" if os.path.exists("/opt/homebrew/bin/npx") else None
    )
    if found is None:
        raise GateError("jscpd needs Node's npx on PATH (brew install node)")
    return found


class _Span(TypedDict):
    """The keys of a jscpd report's ``firstFile`` / ``secondFile`` that are read here."""

    name: str
    start: int
    end: int


def _repo_path(name: str) -> str:
    """A jscpd file name (relative to the scanned directory) as a repository path."""
    return name if name.startswith(config.PY_ROOT) else config.PY_ROOT + name


class _Header:
    """Tells a clone that is mostly import header from one that copies logic.

    A span is header when it holds an import statement and at most
    ``JSCPD_BOILERPLATE_MAX_LOGIC_LINES`` lines of logic; a pair is when both
    sides are.  A file that cannot be read keeps its pair counted.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._files: dict[str, Boilerplate | None] = {}

    def _file(self, path: str) -> Boilerplate | None:
        if path not in self._files:
            try:
                source = (self._root / path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):  # unreadable: count the pair, never hide it
                self._files[path] = None
            else:
                self._files[path] = classify(path, source)
        return self._files[path]

    def _side(self, span: _Span) -> bool:
        file = self._file(_repo_path(span["name"]))
        if file is None:
            return False
        reading = file.read(span["start"], span["end"])
        return reading.imports > 0 and reading.logic <= config.JSCPD_BOILERPLATE_MAX_LOGIC_LINES

    def covers(self, dup: Mapping[str, _Span]) -> bool:
        return self._side(dup["firstFile"]) and self._side(dup["secondFile"])


class JscpdCollector(Collector):
    name = "jscpd"
    # Cross-file, but the whole tree takes ~1 s: a pasted block is the slop
    # most worth stopping before it is committed, so it runs in --fast too.
    fast = True

    @override
    def version(self) -> str:
        return config.JSCPD_VERSION

    @override
    def collect(self, scope: Scope) -> Counts:
        out_dir = scope.workdir / "jscpd"
        out_dir.mkdir(parents=True, exist_ok=True)
        npx = _npx()
        # npx's shebang finds `node` through PATH: put npx's own directory first.
        path = f"{Path(npx).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        env = {**os.environ, "PATH": path}
        run_tool(
            [
                npx,
                "-y",
                f"jscpd@{config.JSCPD_VERSION}",
                config.PY_ROOT.rstrip("/"),
                f"--format={config.JSCPD_FORMATS}",
                f"--cross-formats={config.JSCPD_CROSS_FORMATS}",
                "--ignore=lucid/test/**,**/*.pyi",
                f"--min-lines={config.JSCPD_MIN_LINES}",
                f"--min-tokens={config.JSCPD_MIN_TOKENS}",
                "--max-size=5mb",
                "--reporters=json",
                f"--output={out_dir}",
            ],
            scope.root,
            env=env,
        )
        report = out_dir / "jscpd-report.json"
        try:
            duplicates = json.loads(report.read_text())["duplicates"]
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise GateError(f"jscpd: no readable report ({exc})") from exc
        counts: Counts = defaultdict(int)
        header = _Header(scope.root)
        ignored = 0
        for dup in duplicates:
            if header.covers(dup):
                ignored += 1
                continue
            files = set()
            for side in ("firstFile", "secondFile"):
                path = _repo_path(dup[side]["name"])
                if is_py_target(path) or is_cpp_target(path):
                    files.add(path)
            for path in files:
                counts[("jscpd", "clone-pair", path)] += 1
        print(f"  [jscpd] {ignored} import-header clone pair(s) ignored", file=sys.stderr)
        return dict(counts)
