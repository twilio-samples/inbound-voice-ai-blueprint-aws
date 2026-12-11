"""The collector: one answer of a factor flow, decided from a snapshot and a view, with no store,
KMS or front door."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import Mode
from owlbank.slots import FakeResolver, ResolverOutput
from owlbank.slots.collector import (
    Accept,
    Answer,
    ApplyCorrection,
    CollectedRef,
    CollectView,
    FlowSnapshot,
    GiveUp,
    IntentSwitch,
    KeypadReminder,
    ReadBack,
    Reask,
    Repeat,
    SlotPolicyView,
    collect,
    effective_pending,
    mode_of,
    use_id,
)
from owlbank.slots.dialog import KIND_HANDLERS
from owlbank.slots.resolver import RESOLVER_KINDS
from owlbank.slots.types import MATCHES, Pending

DATA = Path(__file__).resolve().parents[2] / "data"
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG = PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text()))
SETTINGS = {n: POLICY.slot(n) for n in POLICY.slots()}
FACTORS = frozenset(n for n, s in SETTINGS.items() if s.is_factor)
TODAY = date(2026, 12, 8)


class FailingResolver:
    """A resolver that fails the test if it is ever called."""

    def resolve(self, req: Any, *, budget_ms: int, generative: bool, flow: str | None = None,
                debug: bool = False) -> Any:
        raise AssertionError("the resolver was called")


def view(question: str = "Please enter your code.", *, accept_spoken: bool = True,
         max_repeats: int = 2, ceiling: Mode = "assisted") -> CollectView:
    keys = {s.decl.label_key for s in SETTINGS.values() if s.decl.label_key}
    return CollectView(question_text=question,
                       labels={k: CATALOG.text(k, "en-US") for k in keys if k in CATALOG.keys},
                       option_views={}, command_words=CATALOG.commands("en-US"), today=TODAY,
                       budget_ms=900,
                       policy=SlotPolicyView(settings=SETTINGS, ceiling=ceiling,
                                             accept_spoken_factors=accept_spoken,
                                             max_repeats=max_repeats))


def modes(mode: Mode) -> dict[str, Mapping[str, Any]]:
    return {n: {"configured": mode, "source": "test", "ceiling": mode, "effective": mode,
                "capped": None} for n in SETTINGS}


def snap(slot: str = "ssn4", *, flow: str = "login", collected: tuple[CollectedRef, ...] = (),
         pending: Pending | None = None, tries: Mapping[str, int] | None = None,
         mode: Mode = "assisted", api_calls: int = 0, repeats: int = 0) -> FlowSnapshot:
    return FlowSnapshot(flow=flow, slot=slot, use=use_id(flow, slot), collected=collected,
                        api_calls=api_calls, tries=dict(tries or {}), pending=pending,
                        owned=FACTORS, repeats=repeats, modes=modes(mode))


def ref(name: str, *, scope: str = "current", at: int = 0, verified: bool = False,
        held: bool = True) -> CollectedRef:
    return CollectedRef(name=name, slot_type=SETTINGS[name].decl.slot_type, scope=scope,  # type: ignore[arg-type]
                        at_api_call=at, verified=verified, held=held)


def keys(digits: str) -> Answer:
    return Answer(digits=digits, speech=None)


def said(text: str) -> Answer:
    return Answer(digits=None, speech=text, confidence=0.9)


def correction(slot: str, value: str) -> FakeResolver:
    return FakeResolver([ResolverOutput(kind="correction", slot=slot, value=value)])


# ------------------------------------------------------------------------------- the dialog


def test_every_match_kind_has_a_handler_and_the_resolver_kinds_are_among_them():
    assert set(KIND_HANDLERS) == set(MATCHES)
    assert set(RESOLVER_KINDS) <= set(KIND_HANDLERS)


# ------------------------------------------------------------------------------- answers


def test_a_keyed_answer_is_accepted_without_the_resolver_and_logs_no_value():
    step = collect(keys("94105"), snap("zip", mode="deterministic"), view(), resolver=FailingResolver())
    assert step.action == Accept("zip", "94105")
    assert step.delta.dialog is not None and step.delta.dialog.pending is None
    assert "94105" not in json.dumps({**step.log.answer_fields(), **step.log.event_fields()})
    assert (step.log.use, step.log.input_source, step.log.digit_count) == ("login.zip", "dtmf", 5)


def test_a_sensitive_answer_is_returned_to_remember_first():
    step = collect(keys("1234"), snap("ssn4"), view(), resolver=FailingResolver())
    assert step.action == Accept("ssn4", "1234")
    assert step.delta.remember == (("ssn4", "1234"),)


def test_a_model_value_for_digits_is_read_back_in_the_types_spoken_form():
    fake = FakeResolver([ResolverOutput(kind="inferred", value="94105")])
    step = collect(said("it's 94105 or maybe 94107, the first one"), snap("zip"), view(), resolver=fake)
    assert len(fake.calls) == 1
    assert step.action == ReadBack("zip", "94105", "nine, four, one, zero, five")
    assert step.delta.dialog is not None
    assert step.delta.dialog.pending == Pending("confirm_digits", "zip", sealed_value="94105")


def test_a_deterministic_slot_never_calls_the_resolver_even_for_speech():
    step = collect(said("ninety four one oh five"), snap("zip", mode="deterministic"), view(),
                   resolver=FailingResolver())
    assert step.log.model == "not_called"


def test_a_spoken_answer_to_a_keypad_only_slot_is_reminded_and_changes_no_dialog_state():
    step = collect(said("9 4 1 0 5"), snap("zip"), view(accept_spoken=False), resolver=FailingResolver())
    assert step.action == KeypadReminder("zip")
    assert step.delta.dialog is None


# ------------------------------------------------------------------------------- corrections


def test_a_correction_of_a_held_zip_at_the_ssn_prompt_is_applied_with_its_spoken_value():
    step = collect(said("actually my zip is 94107"), snap("ssn4", collected=(ref("zip"),)), view(),
                   resolver=correction("zip", "94107"))
    assert isinstance(step.action, ApplyCorrection)
    assert (step.action.target, step.action.value) == ("zip", "94107")
    assert step.action.spoken == "nine, four, one, zero, seven"
    assert step.action.key == "slot.corrected" and step.action.then == Reask("prompt", "ssn4")
    assert step.delta.dialog is not None and step.delta.dialog.pending is None


def test_a_sensitive_correction_names_no_value_and_is_remembered():
    step = collect(said("my last four are 4321"), snap("zip", collected=(ref("ssn4"),)), view(),
                   resolver=correction("ssn4", "4321"))
    assert isinstance(step.action, ApplyCorrection) and step.action.sensitive
    assert step.action.spoken == "" and step.action.key == "slot.corrected_sensitive"
    assert ("ssn4", "4321") in step.delta.remember


@pytest.mark.parametrize("zip_ref", [
    ref("zip", held=False),                    # not held by the front door
    ref("zip", at=0),                          # an API call since (api_calls=1 below)
    ref("zip", verified=True),                 # sent to the auth service
])
def test_a_correction_of_a_slot_no_longer_correctable_stores_nothing(zip_ref: CollectedRef):
    step = collect(said("actually my zip is 94107"),
                   snap("ssn4", collected=(zip_ref,), api_calls=1 if zip_ref.held else 0), view(),
                   resolver=correction("zip", "94107"))
    assert not isinstance(step.action, (Accept, ApplyCorrection))
    assert isinstance(step.action, Reask) and step.action.slot == "ssn4"
    assert step.delta.dialog is not None and step.delta.dialog.pending is None


def test_two_corrections_of_an_earlier_flow_slot_switch_to_the_ai():
    earlier = snap("ssn4", flow="stepup", collected=(ref("zip", scope="earlier"),))
    first = collect(said("my zip is 94107"), earlier, view(), resolver=correction("zip", "94107"))
    assert isinstance(first.action, Reask) and first.delta.dialog is not None
    again = FlowSnapshot(**{**{f: getattr(earlier, f) for f in earlier.__slots__},
                            "earlier_strikes": first.delta.dialog.earlier_strikes,
                            "tries": first.delta.dialog.tries})
    second = collect(said("I said my zip is 94107"), again, view(), resolver=correction("zip", "94107"))
    assert isinstance(second.action, IntentSwitch)
    assert second.action.collected == ("zip",)


def test_an_intent_switch_carries_the_masked_utterance_and_no_target():
    fake = FakeResolver([ResolverOutput(kind="intent_switch")])
    step = collect(said("my last four are 1234 but I want my balance"), snap("ssn4"), view(),
                   resolver=fake)
    assert isinstance(step.action, IntentSwitch)
    assert not hasattr(step.action, "target")
    assert step.action.utterance and "1234" not in step.action.utterance


# ------------------------------------------------------------------------------- repeats


def test_repeat_asks_again_without_a_try_then_counts_as_unclear_then_gives_up():
    step = collect(said("repeat"), snap("zip", mode="deterministic"), view(max_repeats=1),
                   resolver=None)
    assert step.action == Repeat("zip")
    assert step.delta.dialog is not None and step.delta.dialog.repeats == 1
    assert step.delta.dialog.tries.get("zip", 0) == 0
    over = collect(said("repeat"), snap("zip", mode="deterministic", repeats=1), view(max_repeats=1),
                   resolver=None)
    assert over.action == Reask("digits", "zip")
    assert over.delta.dialog is not None and over.delta.dialog.tries["zip"] == 1
    out = collect(said("repeat"), snap("zip", mode="deterministic", repeats=1,
                                       tries={"zip": SETTINGS["zip"].decl.max_retries}),
                  view(max_repeats=1), resolver=None)
    assert out.action == GiveUp("zip")


# ------------------------------------------------------------------------------- flow helpers


def test_the_use_is_flow_and_slot_and_the_keyed_phone_is_its_own_use():
    assert use_id("login", "zip") == "login.zip"
    assert use_id("stepup", "ssn4") == "stepup.ssn4"
    assert use_id("login", "phone", keyed=True) == "keyed_login.phone"


def test_a_slot_the_flow_did_not_freeze_runs_deterministic():
    assert mode_of({}, "zip", "generative")[0] == "deterministic"


def test_a_pending_follow_up_about_a_slot_no_longer_correctable_is_dropped():
    p = Pending("confirm_digits", "zip", sealed_value="94105")
    assert effective_pending(snap("ssn4", collected=(ref("zip"),), pending=p), SETTINGS) == p
    assert effective_pending(snap("ssn4", collected=(ref("zip"),), pending=p, api_calls=1),
                             SETTINGS) is None
    assert effective_pending(snap("ssn4", pending=Pending("correction_reask", "ssn4")), SETTINGS) is None
