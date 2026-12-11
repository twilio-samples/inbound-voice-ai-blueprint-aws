"""The front door decides slot answers only through the collector.

``slotflow.py`` and ``app.py`` import nothing from ``owlbank.slots`` other than
:mod:`owlbank.slots.collector`: the answer path (:func:`~owlbank.slots.collector.collect`), the
partial path (:func:`~owlbank.slots.collector.collect_partial`), the Gather settings and the data
types all come from there. Of the collector itself they never call the parts it decides with, for
every flow (the confirm flow and the card question included).
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONT_DOOR = ROOT / "src" / "lambdas" / "frontdoor"

#: (file, module, name) -> why the front door may import it. Empty: everything comes through the
#: collector, data types and speaking helpers included, so a new import from elsewhere in
#: ``owlbank.slots`` fails here and has to be argued for.
ALLOWED: dict[tuple[str, str, str], str] = {}

#: The collector's own names the front door may import freely.
COLLECTOR = "owlbank.slots.collector"

#: The collector's deciding parts: only :func:`collect` runs them.
DECIDING = frozenset({"resolve_answer", "decide_turn", "turn_of", "card_named", "hide_interrupted",
                      "named_options", "correctable", "log_fields", "decide"})


def _imports(path: Path) -> set[tuple[str, str, str]]:
    out: set[tuple[str, str, str]] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "owlbank.slots" or node.module.startswith("owlbank.slots.")):
            out |= {(path.name, node.module, a.name) for a in node.names}
        elif isinstance(node, ast.Import):
            out |= {(path.name, a.name, "*") for a in node.names
                    if a.name == "owlbank.slots" or a.name.startswith("owlbank.slots.")}
    return out


def _front_door_imports() -> set[tuple[str, str, str]]:
    found = _imports(FRONT_DOOR / "slotflow.py") | _imports(FRONT_DOOR / "app.py")
    return {i for i in found if i[1] != COLLECTOR and i[1:] != ("owlbank.slots", "collector")}


def test_the_front_door_imports_slot_logic_only_through_the_collector():
    extra = _front_door_imports() - set(ALLOWED)
    assert not extra, f"slot logic imported outside the collector: {sorted(extra)}"


def test_every_allowed_import_is_still_used():
    stale = set(ALLOWED) - _front_door_imports()
    assert not stale, f"allowed imports no longer used; drop them from ALLOWED: {sorted(stale)}"


def test_slotflow_imports_the_collector():
    found = _imports(FRONT_DOOR / "slotflow.py")
    assert ("slotflow.py", "owlbank.slots", "collector") in found
    assert any(m == COLLECTOR for _, m, _ in found)


def _collector_uses(path: Path) -> set[str]:
    """Names of the collector the file reads: ``collector.<name>`` and imports from it."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id == "collector":
            out.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module == COLLECTOR:
            out |= {a.name for a in node.names}
    return out


def test_the_front_door_decides_no_answer_outside_collect():
    for name in ("slotflow.py", "app.py"):
        used = _collector_uses(FRONT_DOOR / name) & DECIDING
        assert not used, f"{name} runs the collector's deciding parts itself: {sorted(used)}"


def test_the_deciding_check_sees_a_helper_call(tmp_path):
    bad = tmp_path / "slotflow.py"
    bad.write_text("from owlbank.slots import collector\nx = collector.decide_turn(1, 2, 3)\n")
    assert _collector_uses(bad) & DECIDING == {"decide_turn"}


def test_the_check_sees_a_decide_import(tmp_path):
    bad = tmp_path / "slotflow.py"
    bad.write_text("from owlbank.slots.dialog import decide\nimport owlbank.slots.engine\n")
    assert _imports(bad) == {("slotflow.py", "owlbank.slots.dialog", "decide"),
                             ("slotflow.py", "owlbank.slots.engine", "*")}
