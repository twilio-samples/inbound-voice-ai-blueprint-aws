"""Import boundaries between packages.

The slot type modules under ``owlbank/slots/types/`` are pure rules: they import nothing from the
Lambdas, the bridge, the admin API or ``owlbank.policy``, so a type can be tested and reused without
the call machinery and policy loading can depend on the types, not the other way round. The check
reads each module's source (absolute and relative imports, and ``import_module``/``__import__``
with a literal name), so it needs no import side effects.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
TYPES_DIR = SRC / "owlbank" / "slots" / "types"

#: Module prefixes a type module must not import.
TYPES_FORBIDDEN: tuple[str, ...] = ("lambdas", "tac_bridge", "admin_api", "owlbank.policy")


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _is_package(path: Path) -> bool:
    return path.name == "__init__.py"


def imported_modules(source: str, module: str, *, is_package: bool = False) -> set[str]:
    """Every module ``source`` (the text of ``module``) imports, as absolute dotted names. A
    ``from x import y`` yields both ``x`` and ``x.y``, since ``y`` may be a submodule."""
    package = module if is_package else module.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base_parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join(p for p in base_parts if p)
                target = f"{base}.{node.module}" if node.module else base
            else:
                target = node.module or ""
            out.add(target)
            out.update(f"{target}.{alias.name}" for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            first = node.args[0]
            if name in ("import_module", "__import__") and isinstance(first, ast.Constant) \
                    and isinstance(first.value, str):
                out.add(first.value)
    return out


def forbidden_imports(source: str, module: str, forbidden: tuple[str, ...], *,
                      is_package: bool = False) -> list[str]:
    """The imports of ``source`` that are, or sit under, one of ``forbidden`` (sorted)."""
    hits = {m for m in imported_modules(source, module, is_package=is_package)
            if any(m == f or m.startswith(f + ".") for f in forbidden)}
    return sorted(hits)


def _type_modules() -> list[Path]:
    return sorted(TYPES_DIR.rglob("*.py"))


def test_type_modules_exist() -> None:
    names = {p.name for p in _type_modules()}
    assert {"__init__.py", "base.py", "registry.py"} <= names


@pytest.mark.parametrize("path", _type_modules(), ids=lambda p: p.name)
def test_type_module_imports_stay_inside_the_boundary(path: Path) -> None:
    hits = forbidden_imports(path.read_text(encoding="utf-8"), _module_name(path), TYPES_FORBIDDEN,
                             is_package=_is_package(path))
    assert hits == [], f"{path.relative_to(SRC)} imports {hits}"


@pytest.mark.parametrize("source", [
    "from lambdas.frontdoor import app\n",
    "import lambdas.frontdoor.app as fd\n",
    "import tac_bridge\n",
    "from lambdas.admin_api.slot_routes import put_slot\n",
    "from admin_api import x\n",
    "from owlbank.policy import Policy\n",
    "from owlbank import policy\n",
    "from ...policy import Policy\n",
    "from ... import policy\n",
    "import importlib\nimportlib.import_module('lambdas.frontdoor.app')\n",
    "def f():\n    from tac_bridge.bridge import Bridge\n",
])
def test_checker_catches_a_planted_import(source: str) -> None:
    assert forbidden_imports(source, "owlbank.slots.types.planted", TYPES_FORBIDDEN)


@pytest.mark.parametrize("source", [
    "from owlbank.slots.normalize import number_runs\n",
    "from owlbank import slot_policy\n",
    "from owlbank.policyish import x\n",
    "from ..normalize import number_runs\n",
    "from . import base\n",
    "import types\n",
])
def test_checker_allows_imports_inside_the_boundary(source: str) -> None:
    assert forbidden_imports(source, "owlbank.slots.types.planted", TYPES_FORBIDDEN) == []


def test_relative_imports_resolve_from_a_package_init() -> None:
    assert "owlbank.slots.normalize" in imported_modules(
        "from ..normalize import number_runs\n", "owlbank.slots.types", is_package=True)


def test_planted_module_on_disk_fails_the_check(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text('"""Planted."""\nfrom lambdas.frontdoor.app import FrontDoor\n', encoding="utf-8")
    assert forbidden_imports(planted.read_text(encoding="utf-8"), "owlbank.slots.types.planted",
                             TYPES_FORBIDDEN) == ["lambdas.frontdoor.app", "lambdas.frontdoor.app.FrontDoor"]
