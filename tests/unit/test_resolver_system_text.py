"""The resolver's system text: assembled from fixed parts, the kind list and the registered types.

Checks that the text is the assembly of the registry in order, that the kinds it describes are
exactly the kinds the tool may return and the dialog handles, that it holds no rule or example of
one language and no bank-authored text (those travel in the request), and that a type clause for an
unknown kind fails. No Bedrock.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

from owlbank.catalog import PromptCatalog
from owlbank.slot_policy import SlotSettings
from owlbank.slots.dialog import KIND_HANDLERS
from owlbank.slots.resolver import (
    KINDS,
    RESOLVER_KINDS,
    SYSTEM_PROMPT,
    assemble,
    build_request,
    build_user_text,
    request_payload,
    system_text,
    tool_spec,
)
from owlbank.slots.resolver_texts import catalog_texts
from owlbank.slots.types import MATCHES, Decl, ResolveContext, ResolverExample, ResolverTexts
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.digits import Digits
from owlbank.slots.types.registry import REGISTRY
EN, ES = "en-US", "es-US"
TODAY = date(2026, 12, 9)
CATALOG = Path(__file__).resolve().parents[2] / "data" / "prompt_catalog.json"


def _ctx(texts: ResolverTexts) -> ResolveContext:
    return ResolveContext(question_text="What is your ZIP code?", labels={"zip": "ZIP code"},
                          commands={}, known_options=(), caller_options=(), collected=(),
                          pending=None, budget_ms=1500, resolver_texts=texts)


# --------------------------------------------------------------------------- assembly


@pytest.mark.parametrize("generative", [False, True])
def test_system_text_is_the_registry_assembled_in_order(generative: bool) -> None:
    assert system_text(generative) == assemble(generative, REGISTRY.values())
    assert system_text(False) == SYSTEM_PROMPT


def test_every_type_text_member_appears_in_the_text() -> None:
    for t in REGISTRY.values():
        if t.guidance():
            assert t.guidance() in SYSTEM_PROMPT, t.name
        if t.canonical_clause():
            assert t.canonical_clause() in SYSTEM_PROMPT, t.name
        for kind, clause in t.kind_clauses().items():
            line = next(ln for ln in SYSTEM_PROMPT.splitlines() if ln.startswith(f"- {kind}:"))
            assert clause in line, (t.name, kind)


def test_the_kind_list_names_every_resolver_kind_once_in_order() -> None:
    listed = re.findall(r"^- (\w+):", SYSTEM_PROMPT, flags=re.MULTILINE)
    assert tuple(listed) == RESOLVER_KINDS
    assert tuple(k.name for k in KINDS) == RESOLVER_KINDS


def test_every_kind_the_tool_may_return_is_described_and_handled() -> None:
    for generative in (False, True):
        enum = tool_spec(generative)["toolSpec"]["inputSchema"]["json"]["properties"]["kind"]["enum"]
        assert tuple(enum) == RESOLVER_KINDS
    # The dialog handles every model kind and cancel, which only the command words produce.
    assert set(KIND_HANDLERS) == set(MATCHES) == {*RESOLVER_KINDS, "cancel"}
    assert "cancel" not in RESOLVER_KINDS


def test_a_type_with_no_text_adds_nothing() -> None:
    @dataclass(frozen=True)
    class Silent(Digits):
        def guidance(self) -> str:
            return ""

        def canonical_clause(self) -> str:
            return ""

    text = assemble(False, [Silent()])
    assert "Digits and phone numbers" not in text and "value:" not in text
    assert "kind:\n- exact:" in text


def test_a_kind_clause_for_an_unknown_kind_fails() -> None:
    @dataclass(frozen=True)
    class Stray(Digits):
        def kind_clauses(self) -> dict[str, str]:
            return {"guess": "(for digits, a guess)"}

    with pytest.raises(ValueError, match="unknown kind 'guess'"):
        assemble(False, [Stray()])


def test_one_changed_character_of_a_type_guidance_changes_the_text() -> None:
    digits = REGISTRY["digits"]

    @dataclass(frozen=True)
    class Edited(Digits):
        def guidance(self) -> str:
            return digits.guidance().replace("groups", "group", 1)

    types = [Edited() if t.name == "digits" else t for t in REGISTRY.values()]
    assert assemble(False, types) != SYSTEM_PROMPT


# ------------------------------------------------------- no language rule, no bank text


def test_the_text_holds_no_language_name_and_no_quoted_phrase() -> None:
    for generative in (False, True):
        text = system_text(generative)
        for word in ("English", "Spanish", "español", "inglés", '"oh"', '"o"', "what was it"):
            assert word not in text
        # Only tags and JSON field names may be quoted; caller phrases are examples, in the request.
        assert '"' not in text


def test_no_catalog_resolver_text_reaches_the_system_text() -> None:
    cat = PromptCatalog.from_dict(json.loads(CATALOG.read_text(encoding="utf-8")))
    for lang in cat.languages:
        texts, problems = catalog_texts(cat, lang, today=TODAY, choice_options=("purple", "red", "rewards"))
        assert not problems
        assert texts.language_notes and texts.language_notes not in SYSTEM_PROMPT
        for examples in texts.type_examples.values():
            for ex in examples:
                assert ex.said not in SYSTEM_PROMPT


# --------------------------------------------------------- the request carries the rest


def test_notes_hint_payload_and_examples_go_in_the_request_in_order() -> None:
    own = ResolverExample(said="nine four one oh five", answer="94105")
    default = ResolverExample(said="three seven one nine", answer="3719")
    slot = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True, sensitive=False,
                        resolver_hint={EN: "a US postal code"}, resolver_examples={EN: (own,)})
    texts = ResolverTexts(language_notes="read oh as zero", type_examples={"digits": (default,)})
    tctx = TypeCtx(lang=EN, today=TODAY)
    req = build_request(slot, _ctx(texts), lang=EN, utterance="nine four one", tctx=tctx)
    payload = request_payload(req)
    assert list(payload) == ["language", "language_notes", "question", "slot", "known_options",
                             "caller_options", "collected", "pending", "examples"]
    assert payload["language_notes"] == "read oh as zero"
    assert payload["slot"]["hint"] == "a US postal code"
    assert payload["examples"] == [default.to_doc(), own.to_doc()]
    head = build_user_text(req).split("\n\nCaller reply:\n")[0]
    assert json.loads(head.removeprefix("Request:\n")) == payload


def test_type_examples_off_leaves_only_the_slot_examples() -> None:
    own = ResolverExample(said="nine four one oh five", answer="94105")
    slot = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True, sensitive=False,
                        resolver_examples={EN: (own,)}, resolver_type_examples=False)
    texts = ResolverTexts(type_examples={"digits": (ResolverExample("four eight", "48"),)})
    req = build_request(slot, _ctx(texts), lang=EN, utterance="u")
    assert req.examples == (own,)


def test_a_slot_without_hint_or_examples_sends_no_such_field() -> None:
    slot = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True, sensitive=False)
    payload = request_payload(build_request(slot, _ctx(ResolverTexts()), lang=EN, utterance="u"))
    assert "language_notes" not in payload and "examples" not in payload
    assert "hint" not in payload["slot"]


def test_a_hint_for_another_language_is_not_sent() -> None:
    slot = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True, sensitive=False,
                        resolver_hint={ES: "un código postal"})
    req = build_request(slot, _ctx(ResolverTexts()), lang=EN, utterance="u")
    assert req.hint is None



# ------------------------------------------------------- the choice type's default examples


def _choice_defaults(answer: str) -> PromptCatalog:
    doc = json.loads(CATALOG.read_text(encoding="utf-8"))
    for e in doc["entries"]:
        if e["key"] == "resolver.examples.choice" and e["lang"] == EN:
            e["text"] = json.dumps([{"said": "the blue one", "answer": answer}])
    return PromptCatalog.from_dict(doc)


def test_a_choice_default_must_name_a_real_option() -> None:
    _, problems = catalog_texts(_choice_defaults("blue"), EN, today=TODAY, choice_options=("red", "purple"))
    assert problems == ["resolver.examples.choice[0] (en-US): answer is not a valid value for the slot"]
    texts, problems = catalog_texts(_choice_defaults("red"), EN, today=TODAY, choice_options=("red", "purple"))
    assert not problems and texts.type_examples["choice"][0].answer == "red"


def test_with_no_policy_choice_option_every_choice_default_is_refused() -> None:
    _, problems = catalog_texts(_choice_defaults("red"), EN, today=TODAY, choice_options=())
    assert problems and all(p.startswith("resolver.examples.choice") for p in problems)
