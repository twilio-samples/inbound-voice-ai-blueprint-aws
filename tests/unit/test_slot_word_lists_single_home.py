"""The word lists and number-run helpers every slot parse shares have one home, ``normalize``.

* None of the shared tables (carrier words, yes/no phrases, ordinals) is assigned anywhere else in
  ``owlbank/slots``, and none of the shared helpers (label guard, number runs, North American
  reading, the yes/no phrase reading) is defined anywhere else.
* The slot types and the engine read the very same objects.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from owlbank.slots import engine
from owlbank.slots.types import choice, digits, yes_no

# ``owlbank.slots`` re-exports the function ``normalize``, which hides the module of that name.
normalize = importlib.import_module("owlbank.slots.normalize")

SLOTS = Path(__file__).resolve().parents[2] / "src" / "owlbank" / "slots"

SHARED_TABLES = frozenset({"CARRIERS", "YES_WORDS", "NO_WORDS", "YES_NO_NEUTRAL", "ORDINAL_WORDS",
                           "NANP_FIRST", "_NANP_FIRST", "INTERJECTION_NUMBER_WORDS",
                           "_INTERJECTION_NUMBER_WORDS", "_PHRASES", "_MAX_PHRASE"})
SHARED_HELPERS = frozenset({"names_label", "_names_label", "label_words", "_label_words",
                            "is_number_token", "_is_number_token", "token_number_runs", "_number_runs",
                            "leading_count", "_leading_count", "run_candidates", "_run_candidates_where",
                            "as_phone", "_as_phone", "says_yes_no", "_says_yes_no", "yes_no_speech",
                            "yes_no_where", "_yes_no_where", "_phrase_table"})


def _definitions(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
    return out


def test_shared_tables_and_helpers_are_defined_only_in_normalize() -> None:
    home = SLOTS / "normalize.py"
    for path in sorted(SLOTS.rglob("*.py")):
        if path == home:
            continue
        clash = _definitions(path) & (SHARED_TABLES | SHARED_HELPERS)
        assert not clash, f"{path.relative_to(SLOTS)} defines its own copy of {sorted(clash)}"


def test_the_engine_and_types_read_the_same_tables() -> None:
    assert digits.CARRIERS is normalize.CARRIERS
    assert choice.CARRIERS is normalize.CARRIERS
    assert choice.ORDINAL_WORDS is normalize.ORDINAL_WORDS
    for name in ("YES_WORDS", "NO_WORDS", "YES_NO_NEUTRAL"):
        assert getattr(yes_no, name) is getattr(normalize, name)
    assert yes_no.yes_no_speech is normalize.yes_no_speech is engine.yes_no_speech
    assert choice.names_label is normalize.names_label
