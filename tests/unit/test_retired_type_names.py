"""No slot type is named ``amount``: money is the ``currency`` type and a count the ``number`` type.

A grep over code, data, tests and docs for every way a slot type's name is written (a declaration,
a policy or cases ``slotType``, a registry lookup, the type's module or class). The word "amount"
itself stays fine as a slot name, a tool argument or plain English. Recorded measurements
(``data/resolver_baseline.json``, the bench results) keep the name they were taken under.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from owlbank.slots.types.registry import REGISTRY

ROOT = Path(__file__).resolve().parents[2]
_DIRS = ("src", "tests", "data", "scripts", "infra", "docs", "bench", "flex-plugin/src")
_SUFFIXES = {".py", ".json", ".js", ".ts", ".tsx", ".md", ".html"}
_SKIP_PARTS = {"__pycache__", "node_modules", "cdk.out", ".venv", "results", "build", "dist"}
_RECORDS = {ROOT / "data" / "resolver_baseline.json", Path(__file__).resolve()}

_TYPE_NAME = re.compile(
    r"""Decl\(\s*["']amount["']"""
    r"""|["']?slot_?[tT]ype["']?\s*[:=]\s*["']amount["']"""
    r"""|REGISTRY\[\s*["']amount["']\s*\]"""
    r"""|slots[./]types[./]amount\b|types\s+import\s+[^\n]*\bamount\b"""
    r"""|\bAmountType\b|test_type_amount"""
)


def _files() -> list[Path]:
    out = []
    for d in _DIRS:
        for p in (ROOT / d).rglob("*"):
            if (p.is_file() and p.suffix in _SUFFIXES and not _SKIP_PARTS & set(p.parts)
                    and p.resolve() not in _RECORDS):
                out.append(p)
    return out


def test_no_code_data_or_doc_names_an_amount_slot_type() -> None:
    hits = [f"{p.relative_to(ROOT)}:{n}" for p in _files()
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1)
            if _TYPE_NAME.search(line)]
    assert hits == []


def test_the_registry_and_the_cases_file_know_currency_and_number_not_amount() -> None:
    assert "amount" not in REGISTRY and {"currency", "number"} <= set(REGISTRY)
    cases = json.loads((ROOT / "data" / "resolver_cases.json").read_text(encoding="utf-8"))
    assert all(s["slotType"] != "amount" for s in cases["test_slots"].values())


def test_the_pattern_catches_each_way_a_type_name_is_written() -> None:
    for line in ('Decl("amount", {})', '"slotType": "amount"', 'slot_type="amount"', "REGISTRY['amount']",
                 "from owlbank.slots.types.amount import X", "from owlbank.slots.types import amount, date",
                 "AmountType()"):
        assert _TYPE_NAME.search(line), line
    for line in ('{"amount": "250.00"}', 'name="amount"', "parse_amount(text)", "the amount should be"):
        assert not _TYPE_NAME.search(line), line
