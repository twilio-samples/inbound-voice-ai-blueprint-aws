"""Structural check that each slot rule has one home and that no code outside the type modules
branches on a slot type's name.

Two things must hold over ``src/``:

* a function of the rule table (``spoken``, ``canon``, ``ground``, ``interpret``, ``number_runs``,
  ``digits_words``) is defined only in its home module, so a second copy of a rule cannot appear;
* ``slot_type`` is never compared with a type-name literal (``==``, ``!=``, ``in``, ``not in``,
  ``is``, or a ``match`` case) outside the type modules, so behavior that depends on the type is a
  member of the type, not a branch elsewhere.

``types/__init__.py`` is not a type module for the second check. Other literals that happen to be
"digits" or "phone" (scrub pattern names) are not comparisons of a slot type and are not flagged.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

from owlbank.slots.types.registry import REGISTRY

SRC = Path(__file__).resolve().parents[2] / "src"
TYPES_DIR = "owlbank/slots/types/"

#: The module files that may compare a slot type with a type name: the type modules, ``base`` and
#: the registry. ``__init__`` is deliberately absent.
TYPE_MODULES = frozenset(
    f"{TYPES_DIR}{name}.py"
    for name in ("digits", "phone", "yes_no", "choice", "currency", "number", "date", "base", "registry")
)


def _in_types(rel: str) -> bool:
    return rel.startswith(TYPES_DIR) and rel != f"{TYPES_DIR}__init__.py"


#: Rule-table function name -> whether a module (path relative to ``src/``) is its home.
RULE_HOMES: dict[str, Callable[[str], bool]] = {
    "spoken": _in_types,
    "canon": _in_types,
    "ground": _in_types,
    "interpret": lambda rel: rel == f"{TYPES_DIR}yes_no.py",
    "digits_words": lambda rel: rel == f"{TYPES_DIR}digits.py",
    "number_runs": lambda rel: rel == "owlbank/slots/normalize.py",
}

TYPE_NAMES = frozenset(REGISTRY)
_SLOT_TYPE_KEYS = frozenset({"slot_type", "slotType"})


def _is_slot_type(node: ast.AST) -> bool:
    """``slot_type``, ``x.slot_type``, ``x.some_slot_type``, ``d["slotType"]`` or ``d.get("slotType")``."""
    if isinstance(node, ast.Name):
        return node.id.endswith("slot_type")
    if isinstance(node, ast.Attribute):
        return node.attr.endswith("slot_type")
    if isinstance(node, ast.Subscript):
        key = node.slice
        return isinstance(key, ast.Constant) and key.value in _SLOT_TYPE_KEYS
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        return bool(node.args) and isinstance(node.args[0], ast.Constant) and node.args[0].value in _SLOT_TYPE_KEYS
    return False


def _has_type_name(node: ast.AST) -> bool:
    """A type-name string literal, alone or inside a tuple, list or set literal."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value in TYPE_NAMES
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return any(_has_type_name(e) for e in node.elts)
    return False


def _pattern_has_type_name(pattern: ast.pattern) -> bool:
    if isinstance(pattern, ast.MatchValue):
        return _has_type_name(pattern.value)
    if isinstance(pattern, ast.MatchOr):
        return any(_pattern_has_type_name(p) for p in pattern.patterns)
    return False


def check_source(source: str, rel: str) -> list[str]:
    """Problems in one module, given its path relative to ``src/``."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            home = RULE_HOMES.get(node.name)
            if home is not None and not home(rel):
                problems.append(f"{rel}:{node.lineno}: rule function {node.name!r} defined outside its home")
        if _in_types(rel) and rel in TYPE_MODULES:
            continue
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_is_slot_type(o) for o in operands) and any(_has_type_name(o) for o in operands):
                problems.append(f"{rel}:{node.lineno}: slot_type compared with a type-name literal")
        elif isinstance(node, ast.Match) and _is_slot_type(node.subject):
            if any(_pattern_has_type_name(c.pattern) for c in node.cases):
                problems.append(f"{rel}:{node.lineno}: slot_type matched against a type-name literal")
    return problems


def check_tree(root: Path) -> list[str]:
    problems: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        problems.extend(check_source(path.read_text(encoding="utf-8"), rel))
    return problems


def test_tree_has_one_home_per_rule_and_no_type_name_branches() -> None:
    assert check_tree(SRC) == []


def test_type_names_cover_the_registered_types() -> None:
    assert {"digits", "phone", "yes_no", "choice", "currency", "number", "date"} <= TYPE_NAMES


def test_planted_comparison_in_an_app_module_is_found() -> None:
    planted = 'def f(decl):\n    return decl.slot_type == "digits"\n'
    assert check_source(planted, "lambdas/frontdoor/app.py")


def test_planted_variants_are_found() -> None:
    for src in (
        'x = slot_type != "phone"\n',
        'x = slot_type in ("digits", "phone")\n',
        'x = s.decl.slot_type not in {"choice"}\n',
        'x = "choice" == self.slot_type\n',
        'x = d["slotType"] == "date"\n',
        'match slot_type:\n    case "digits" | "phone":\n        pass\n',
    ):
        assert check_source(src, "owlbank/slot_policy.py"), src


def test_planted_comparison_in_the_type_package_init_is_found() -> None:
    assert check_source('x = slot_type == "yes_no"\n', f"{TYPES_DIR}__init__.py")


def test_comparison_inside_a_type_module_is_allowed() -> None:
    assert check_source('x = slot_type == "digits"\n', f"{TYPES_DIR}digits.py") == []
    assert check_source('x = slot_type == "digits"\n', f"{TYPES_DIR}registry.py") == []


def test_unrelated_literals_are_not_flagged() -> None:
    assert check_source('kind = "phone"\nif kind == "phone":\n    pass\nslot_type = "digits"\n', "owlbank/obs.py") == []


def test_planted_rule_function_outside_its_home_is_found() -> None:
    for name, rel in (
        ("spoken", "lambdas/frontdoor/slotflow.py"),
        ("canon", "owlbank/slots/dialog.py"),
        ("interpret", "owlbank/slots/engine.py"),
        ("digits_words", "lambdas/frontdoor/speech.py"),
        ("number_runs", "owlbank/slots/validators.py"),
    ):
        assert check_source(f"def {name}(x):\n    return x\n", rel), name


def test_rule_function_in_its_home_is_allowed() -> None:
    assert check_source("class C:\n    def spoken(self):\n        pass\n", f"{TYPES_DIR}date.py") == []
    assert check_source("def interpret(r):\n    pass\n", f"{TYPES_DIR}yes_no.py") == []
    assert check_source("def number_runs(t):\n    pass\n", "owlbank/slots/normalize.py") == []
