"""``LOGGING.md`` and the code name the same events, each at the level it is written with."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import cogno_synapse

PKG = Path(cogno_synapse.__file__).parent
DOC = Path(__file__).resolve().parents[2] / "LOGGING.md"
_EVENT = re.compile(r"\bevent=([a-z_]+)")
_ROW = re.compile(r"^\| (DEBUG|INFO|WARNING) \| `([a-z_]+)` \|", re.MULTILINE)


def _written() -> "set[tuple[str, str]]":
    """``(level, event)`` of every call in the package whose text starts a line with an event."""
    found = set()
    for path in sorted(PKG.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args):
                continue
            level = node.func.attr.upper()
            text = node.args[0]
            if level in ("DEBUG", "INFO", "WARNING") and isinstance(text, ast.Constant) \
                    and isinstance(text.value, str):
                found |= {(level, event) for event in _EVENT.findall(text.value)}
    return found


def test_every_event_is_in_the_catalogue_and_the_catalogue_has_no_other():
    written = _written()
    assert len(written) >= 10, "the reader found the log calls"
    assert written == set(_ROW.findall(DOC.read_text(encoding="utf-8")))


def test_every_logger_is_in_the_catalogue():
    named = {name for path in PKG.rglob("*.py")
             for name in re.findall(r'getLogger\("([a-z_.]+)"\)', path.read_text(encoding="utf-8"))}
    assert "cogno_synapse.selection" in named
    assert {name for name in named if f"`{name}`" not in DOC.read_text(encoding="utf-8")} == set()
