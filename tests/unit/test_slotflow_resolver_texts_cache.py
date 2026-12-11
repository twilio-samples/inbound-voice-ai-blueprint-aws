"""The front door reads the resolver's catalog text once per catalog generation, day, language and
set of choice options, not on every turn, and never serves text from a catalog it has replaced.
"""

from __future__ import annotations

import json
import logging
from datetime import date

import pytest

from owlbank.catalog import PromptCatalog
from owlbank.slots import resolver_texts
from tests.component.test_frontdoor_support import DATA, build

TODAY = date(2026, 12, 9)
CATALOG_DOC = json.loads((DATA / "prompt_catalog.json").read_text(encoding="utf-8"))


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import lambdas.frontdoor.slotflow as slotflow

    seen: list[str] = []
    real = resolver_texts.catalog_texts

    def spy(catalog, lang, **kw):
        seen.append(lang)
        return real(catalog, lang, **kw)

    monkeypatch.setattr(slotflow, "catalog_texts", spy)
    return seen


def _settings(h):
    policy = h.app.d.policy
    return tuple(policy.slot(n) for n in policy.slots())


def test_the_same_inputs_read_the_catalog_once(counted: list[str]) -> None:
    h = build()
    first = h.app.slots.resolver_texts("en-US", TODAY, _settings(h))
    assert h.app.slots.resolver_texts("en-US", TODAY, _settings(h)) is first
    assert counted == ["en-US"]
    h.app.slots.resolver_texts("es-US", TODAY, _settings(h))
    h.app.slots.resolver_texts("en-US", date(2026, 12, 10), _settings(h))
    assert counted == ["en-US", "es-US", "en-US"]


def test_a_catalog_refresh_or_a_new_catalog_reads_again(counted: list[str]) -> None:
    h = build()
    h.app.slots.resolver_texts("en-US", TODAY, _settings(h))
    h.app.d.catalog.refresh()
    h.app.slots.resolver_texts("en-US", TODAY, _settings(h))
    h.app.d.catalog = PromptCatalog.from_dict(CATALOG_DOC)
    h.app.slots.resolver_texts("en-US", TODAY, _settings(h))
    assert counted == ["en-US"] * 3


def test_a_problem_is_logged_once_per_read(caplog: pytest.LogCaptureFixture) -> None:
    def bad_digits(doc):
        for e in doc["entries"]:
            if e["key"] == "resolver.examples.digits":
                e["text"] = "not json"

    h = build(catalog_edit=bad_digits)
    caplog.set_level(logging.ERROR)
    for _ in range(3):
        h.app.slots.resolver_texts("en-US", TODAY, _settings(h))
    assert sum("resolver_text_invalid" in r.getMessage() for r in caplog.records) == 1


def test_the_catalog_generation_changes_on_every_reload() -> None:
    now = [0.0]
    cat = PromptCatalog(lambda: CATALOG_DOC, ttl_s=10, clock=lambda: now[0])
    g0 = cat.generation
    assert cat.generation == g0
    now[0] = 11
    g1 = cat.generation
    cat.refresh()
    assert g0 < g1 < cat.generation
