"""The front door asks every slot through its use, and fails closed without one.

A table with no ``slotUses`` row for a use can't ask that slot: the call ends as an unknown slot
does (the apology and a human), and an ERROR names the use. A prompt key the catalog lacks falls
back along the use's chain with an ERROR naming the use and key. The re-ask after silence and after
an unclear answer come from the use's ``noInput`` and ``noMatch`` prompts, and the use's resolver
hint and examples reach the resolver's request.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from owlbank.slot_policy import PromptSet, SlotSettings, SlotUse
from owlbank.slots import collector
from owlbank.slots.resolver import build_request, request_payload
from owlbank.slots.types import Decl, ResolveContext, ResolverExample
from tests.component.test_frontdoor_support import OTP, TEST_FACTORS, THOMAS, build, says, sid

ZIP_Q = "Please say or enter your five-digit ZIP code. If you can't, press pound."
ZIP_RETRY = "Please enter the 5 digits of your ZIP code on your keypad."
SILENT = "Nothing heard, please try again."
YES = "Please say yes or no."
EN = "en-US"


def _errors(records: list[logging.LogRecord], event: str) -> list[logging.LogRecord]:
    return [r for r in records if r.levelno == logging.ERROR and r.getMessage() == event]


def _drop_use(use_id: str) -> Any:
    def edit(doc: dict[str, Any]) -> None:
        del doc["slotUses"][use_id]
    return edit


def _no_uses(doc: dict[str, Any]) -> None:
    doc.pop("slotUses")


@pytest.mark.parametrize("edit", [_drop_use("login.zip"), _no_uses], ids=["one_use_missing", "no_uses"])
def test_a_missing_login_use_fails_closed_naming_the_use(caplog, edit) -> None:
    caplog.set_level(logging.DEBUG)
    h = build(policy_edit=edit)
    root = h.start(sid(1), THOMAS)
    assert ZIP_Q not in says(root)
    named = _errors(caplog.records, "slot_use_missing")
    assert named and "login.zip" in str(named[0].use)
    assert named[0].slot == "zip"
    assert h.state(sid(1)).level == 0


def test_a_missing_confirm_use_fails_closed_naming_the_tool(caplog, fd_with_payment) -> None:
    h, call = fd_with_payment
    root = h.handoff(call, {"reason": "confirm", "tool": "make_payment", "journal": "jr-2"})
    assert YES not in says(root)
    named = _errors(caplog.records, "slot_use_missing")
    assert named and "confirm.make_payment" in str(named[0].use)


@pytest.fixture
def fd_with_payment(caplog):
    caplog.set_level(logging.DEBUG)
    h = build(policy_edit=_drop_use("confirm.make_payment"))
    call = sid(2)
    h.login_thomas(call)
    h.set_pending_tool(call, "authenticate", {"tool": "make_payment"})
    h.handoff(call, {"reason": "step-up", "tool": "make_payment", "journal": "jr-1"})
    h.factor(call, TEST_FACTORS["C-1001"]["ssn4"])
    h.factor(call, OTP)
    h.set_pending_tool(call, "make_payment", {"from_account": "checking", "amount": "10.00", "to": "red"})
    return h, call


def _silent_catalog(doc: dict[str, Any]) -> None:
    """A ``login.zip.no_input`` prompt, in each language, beside the use's ``no_match``."""
    base = [e for e in doc["entries"] if e["key"] == "login.zip.no_match"]
    doc["entries"].extend({**e, "key": "login.zip.no_input", "text": SILENT} for e in base)


def _own_silence(doc: dict[str, Any]) -> None:
    doc["slotUses"]["login.zip"]["prompts"]["noInput1"] = "login.zip.no_input"


def test_silence_and_an_unclear_answer_hear_their_own_prompts(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    h = build(policy_edit=_own_silence, catalog_edit=_silent_catalog)
    h.start(sid(3), THOMAS)
    assert says(h.factor(sid(3), "")) == [SILENT]
    assert says(h.factor(sid(3), "12")) == [ZIP_RETRY]


def test_a_missing_retry_key_falls_back_to_the_initial_prompt_with_an_error(caplog) -> None:
    caplog.set_level(logging.DEBUG)

    def catalog(doc: dict[str, Any]) -> None:
        doc["entries"] = [e for e in doc["entries"] if e["key"] != "login.zip.no_match"]

    h = build(catalog_edit=catalog)
    h.start(sid(4), THOMAS)
    assert says(h.factor(sid(4), "12")) == [ZIP_Q]
    named = _errors(caplog.records, "slot_prompt_missing")
    assert named and named[0].use == "login.zip" and named[0].key == "login.zip.no_match"


def test_a_use_is_read_from_the_policy_not_built_from_the_slot_name(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    uses = build().app.d.policy.uses()
    assert collector.resolve_use(uses, "stepup", "zip") == "stepup.zip"
    assert collector.resolve_use(uses, "login", "phone") == "keyed_login.phone"
    assert collector.resolve_use(uses, "confirm", "yes_no", "make_payment") == "confirm.make_payment"
    assert collector.resolve_use(uses, "confirm", "yes_no") is None
    assert collector.resolve_use(uses, "login", "ssn4", "make_payment") == "login.ssn4"


def test_a_use_naming_another_slot_is_not_taken_for_this_one() -> None:
    use = SlotUse(id="login.zip", slot="ssn4", prompts=PromptSet(initial="login.zip"))
    assert collector.resolve_use({"login.zip": use}, "login", "zip") is None


def _ctx(use: SlotUse | None) -> ResolveContext:
    return ResolveContext(question_text="What is your ZIP code?", labels={"zip": "ZIP code"},
                          commands={}, known_options=(), caller_options=(), collected=(),
                          pending=None, budget_ms=1500, use=use)


def _zip(hint: str | None, examples: tuple[ResolverExample, ...] = ()) -> SlotSettings:
    return SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True, sensitive=False,
                        resolver_hint={EN: hint} if hint else {},
                        resolver_examples={EN: examples} if examples else {},
                        resolver_type_examples=False)


def _use(hint: str | None, examples: tuple[ResolverExample, ...] = ()) -> SlotUse:
    return SlotUse(id="stepup.zip", slot="zip", prompts=PromptSet(initial="stepup.zip"),
                   resolver_hint={EN: hint} if hint else {},
                   resolver_examples={EN: examples} if examples else {})


def _payload(slot: SlotSettings, use: SlotUse | None) -> dict[str, Any]:
    return request_payload(build_request(slot, _ctx(use), lang=EN, utterance="nine four one"))


SLOT_EX = (ResolverExample("my zip is nine four one", "94100"),)
USE_EX = (ResolverExample("zip please nine four two", "94200"),)


def test_a_use_hint_and_examples_replace_the_slots_in_the_request() -> None:
    payload = _payload(_zip("slot hint", SLOT_EX), _use("use hint", USE_EX))
    assert payload["slot"]["hint"] == "use hint"
    assert payload["examples"] == [e.to_doc() for e in USE_EX]


def test_a_slot_hint_and_examples_stand_when_the_use_sets_none() -> None:
    for use in (None, _use(None)):
        payload = _payload(_zip("slot hint", SLOT_EX), use)
        assert payload["slot"]["hint"] == "slot hint"
        assert payload["examples"] == [e.to_doc() for e in SLOT_EX]


def test_a_use_override_is_for_its_language_only() -> None:
    req = build_request(_zip("slot hint"), _ctx(_use("use hint")), lang="es-US", utterance="nueve")
    assert req.hint is None
