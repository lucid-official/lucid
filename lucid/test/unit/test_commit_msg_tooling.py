"""tools/check_commit_msg.py: an ``ABI:`` line must be a trailer git can read."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[3] / "tools" / "check_commit_msg.py"
if not _PATH.exists():
    pytest.skip("tools/ is not part of an installed package", allow_module_level=True)
_SPEC = importlib.util.spec_from_file_location("check_commit_msg", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

_HEAD = "fix(nn): round weights once\n\nBody text.\n\n"
_ABI = "ABI: none (only a comment in Node.h moved)\n"
_BY = "Co-Authored-By: Someone <someone@example.com>\n"


@pytest.mark.parametrize(
    ("message", "accepted"),
    [
        (_HEAD + _ABI + _BY, True),
        (_HEAD + _ABI, True),
        (_HEAD + _BY, True),
        (_HEAD + "The ABI: line is not at the start here.\n\n" + _BY, True),
        (_HEAD + _ABI + "\n" + _BY, False),
        (_HEAD + _ABI + "\nMore body.\n", False),
    ],
)
def test_abi_line_must_be_a_trailer(tmp_path: Path, message: str, accepted: bool) -> None:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(message, encoding="utf-8")
    assert _MODULE.main(["--file", str(path)]) == (0 if accepted else 1)
