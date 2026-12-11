"""Properties of the collector over generated snapshots.

* Corrections: applied only to an eligible slot (collected in this flow, held, no API call since,
  owned, not verified) with a value valid for its type; the acknowledgement of a sensitive slot
  carries no value; two corrections of an earlier flow's slot switch to the AI.
* Intent switches: no target; the utterance is the masked one, with the collected slots' names; a
  value the caller gave for the slot asked wins over a switch.
* Values: a deterministic or keypad-only slot never reaches the resolver; no log field holds the
  caller's words or a value; no resolver request holds a value the caller didn't say in this turn;
  a value the step asks the front door to remember was said in this turn; the snapshot has no
  field for a collected value.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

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
    IntentSwitch,
    SlotPolicyView,
    Step,
    collect,
    use_id,
)
from owlbank.slots.types import Pending

DATA = Path(__file__).resolve().parents[2] / "data"
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG = PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text()))
SETTINGS = {n: POLICY.slot(n) for n in POLICY.slots()}
FACTORS = ("zip", "ssn4", "otp")
LENGTH = {n: int(SETTINGS[n].decl.constraints["length"]) for n in FACTORS}
TODAY = date(2026, 12, 8)
MODES: tuple[Mode, ...] = ("deterministic", "assisted")


class FailingResolver:
    """Fails the test if it is called."""

    def resolve(self, req: Any, *, budget_ms: int, generative: bool, flow: str | None = None,
                debug: bool = False) -> Any:
        raise AssertionError("the resolver was called")


def view(*, accept_spoken: bool = True) -> CollectView:
    keys = {s.decl.label_key for s in SETTINGS.values() if s.decl.label_key}
    return CollectView(question_text="Please enter your code.",
                       labels={k: CATALOG.text(k, "en-US") for k in keys if k in CATALOG.keys},
                       option_views={}, command_words=CATALOG.commands("en-US"), today=TODAY,
                       budget_ms=900,
                       policy=SlotPolicyView(settings=SETTINGS, ceiling="assisted",
                                             accept_spoken_factors=accept_spoken, max_repeats=2))


def frozen(mode: Mode) -> dict[str, Mapping[str, Any]]:
    return {n: {"configured": mode, "source": "test", "ceiling": mode, "effective": mode,
                "capped": None} for n in SETTINGS}


def digits(n: int) -> st.SearchStrategy[str]:
    return st.text(alphabet="0123456789", min_size=n, max_size=n)


@st.composite
def refs(draw: st.DrawFn, asked: str) -> tuple[CollectedRef, ...]:
    out = []
    for name in FACTORS:
        if name == asked or not draw(st.booleans()):
            continue
        # Weighted towards an eligible slot, so applied corrections are well covered.
        out.append(CollectedRef(name=name, slot_type="digits",
                                scope=draw(st.sampled_from(["current", "current", "earlier"])),
                                at_api_call=draw(st.sampled_from([0, 0, 1, None])),
                                verified=draw(st.sampled_from([False, False, True])),
                                held=draw(st.sampled_from([True, True, False]))))
    return tuple(out)


@st.composite
def snapshots(draw: st.DrawFn, mode: Mode | None = None) -> FlowSnapshot:
    asked = draw(st.sampled_from(FACTORS))
    return FlowSnapshot(flow=draw(st.sampled_from(["login", "stepup"])), slot=asked,
                        use=use_id("login", asked), collected=draw(refs(asked)),
                        api_calls=draw(st.sampled_from([0, 1])),
                        tries={asked: draw(st.integers(0, 1))},
                        earlier_strikes=0, owned=frozenset(FACTORS),
                        modes=frozen(mode or draw(st.sampled_from(MODES))))


def eligible(snap: FlowSnapshot, name: str) -> bool:
    ref = next((r for r in snap.collected if r.name == name), None)
    return (ref is not None and ref.scope == "current" and not ref.verified and ref.held
            and ref.at_api_call == snap.api_calls and name in snap.owned)


def fields_text(step: Step) -> str:
    return json.dumps({**step.log.answer_fields(), **step.log.event_fields()}, default=str)


# ------------------------------------------------------------------------------- corrections


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_a_correction_is_applied_only_to_an_eligible_slot_with_a_valid_value(data: st.DataObject):
    snap = data.draw(snapshots(mode="assisted"))
    target = data.draw(st.sampled_from([n for n in FACTORS if n != snap.slot]))
    n = LENGTH[target] + data.draw(st.sampled_from([0, 0, 0, -1, 1]))
    value = data.draw(digits(n))
    fake = FakeResolver([ResolverOutput(kind="correction", slot=target, value=value)])
    step = collect(Answer(digits=None, speech=f"sorry, that should be {value}", confidence=0.9),
                   snap, view(), resolver=fake)
    if isinstance(step.action, ApplyCorrection):
        assert step.action.target == target and eligible(snap, target)
        assert len(step.action.value) == LENGTH[target] and step.action.value.isdigit()
        if SETTINGS[target].sensitive:
            assert step.action.spoken == "" and step.action.key == "slot.corrected_sensitive"
        assert step.delta.dialog is not None and step.delta.dialog.pending is None
    else:
        assert not (eligible(snap, target) and n == LENGTH[target]), step.action
        assert not isinstance(step.action, Accept) or step.action.slot == snap.slot


@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_no_acknowledgement_or_log_field_carries_a_sensitive_value(data: st.DataObject):
    snap = data.draw(snapshots(mode="assisted"))
    target = data.draw(st.sampled_from([n for n in FACTORS if n != snap.slot]))
    value = data.draw(digits(LENGTH[target]))
    fake = FakeResolver([ResolverOutput(kind="correction", slot=target, value=value)])
    step = collect(Answer(digits=None, speech=f"my {target} is {value}", confidence=0.9),
                   snap, view(), resolver=fake)
    if isinstance(step.action, ApplyCorrection) and step.action.sensitive:
        assert value not in step.action.spoken
    assert value not in fields_text(step)


@settings(max_examples=100, deadline=None)
@given(data=st.data())
def test_two_corrections_of_an_earlier_flow_slot_are_an_intent_switch(data: st.DataObject):
    asked = data.draw(st.sampled_from(FACTORS))
    target = data.draw(st.sampled_from([n for n in FACTORS if n != asked]))
    value = data.draw(digits(LENGTH[target]))
    earlier = CollectedRef(name=target, slot_type="digits", scope="earlier", at_api_call=0,
                           verified=data.draw(st.booleans()), held=data.draw(st.booleans()))
    snap = FlowSnapshot(flow="stepup", slot=asked, use=use_id("stepup", asked), collected=(earlier,),
                        owned=frozenset(FACTORS), modes=frozen("assisted"))
    answer = Answer(digits=None, speech=f"my {target} is {value}", confidence=0.9)
    out = ResolverOutput(kind="correction", slot=target, value=value)
    first = collect(answer, snap, view(), resolver=FakeResolver([out]))
    assert not isinstance(first.action, (Accept, ApplyCorrection, IntentSwitch))
    assert first.delta.dialog is not None
    again = dataclasses.replace(snap, earlier_strikes=first.delta.dialog.earlier_strikes,
                                tries=first.delta.dialog.tries)
    second = collect(answer, again, view(), resolver=FakeResolver([out]))
    assert isinstance(second.action, IntentSwitch)


# ------------------------------------------------------------------------------- intent switches


def test_an_intent_switch_has_no_target_field():
    assert {f.name for f in dataclasses.fields(IntentSwitch)} == {"reason", "utterance", "collected"}


@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_an_intent_switch_carries_the_masked_utterance_and_the_collected_names(data: st.DataObject):
    snap = data.draw(snapshots(mode="assisted"))
    secret = data.draw(digits(LENGTH[snap.slot]))
    fake = FakeResolver([ResolverOutput(kind="intent_switch")])
    step = collect(Answer(digits=None, speech=f"it is {secret} or so, but I want my balance",
                          confidence=0.9), snap, view(), resolver=fake)
    if isinstance(step.action, IntentSwitch):
        assert step.action.collected == tuple(r.name for r in snap.collected)
        if SETTINGS[snap.slot].sensitive:
            assert step.action.utterance is not None and secret not in step.action.utterance


@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_a_keyed_value_for_the_slot_asked_wins_over_a_switch(data: st.DataObject):
    snap = data.draw(snapshots())
    value = data.draw(digits(LENGTH[snap.slot]))
    fake = FakeResolver([ResolverOutput(kind="intent_switch")])
    step = collect(Answer(digits=value, speech=None), snap, view(), resolver=fake)
    assert step.action == Accept(snap.slot, value)


# ------------------------------------------------------------------------------- values


@settings(max_examples=300, deadline=None)
@given(data=st.data(), speech=st.text(max_size=60), keyed=st.one_of(st.none(), digits(4)))
def test_a_deterministic_slot_never_reaches_the_resolver(data: st.DataObject, speech: str,
                                                         keyed: str | None):
    snap = data.draw(snapshots(mode="deterministic"))
    collect(Answer(digits=keyed, speech=speech or None), snap, view(), resolver=FailingResolver())


@settings(max_examples=200, deadline=None)
@given(data=st.data(), speech=st.text(max_size=60))
def test_a_keypad_only_slot_never_reaches_the_resolver(data: st.DataObject, speech: str):
    snap = data.draw(snapshots(mode="assisted"))
    collect(Answer(digits=None, speech=speech or None), snap, view(accept_spoken=False),
            resolver=FailingResolver())


@settings(max_examples=300, deadline=None)
@given(data=st.data(), marker=st.text(alphabet="qxzjkv", min_size=10, max_size=12))
def test_no_log_field_holds_the_callers_words_or_a_value(data: st.DataObject, marker: str):
    snap = data.draw(snapshots())
    value = data.draw(digits(LENGTH[snap.slot]))
    kind = data.draw(st.sampled_from(["inferred", "intent_switch", "none", "correction"]))
    fake = FakeResolver([ResolverOutput(kind=kind, value=value if kind != "intent_switch" else None,
                                        slot=snap.slot if kind == "correction" else None)])
    keyed = data.draw(st.booleans())
    step = collect(Answer(digits=value if keyed else None, speech=f"{marker} {value}",
                          confidence=0.9), snap, view(), resolver=fake)
    text = fields_text(step)
    assert marker not in text and value not in text


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_no_resolver_request_holds_a_value_the_caller_did_not_say(data: st.DataObject):
    snap = data.draw(snapshots(mode="assisted"))
    unsaid = data.draw(digits(LENGTH[snap.slot]))
    pending = data.draw(st.sampled_from([None, Pending("confirm_digits", snap.slot,
                                                       sealed_value=unsaid)]))
    snap = dataclasses.replace(snap, pending=pending)
    fake = FakeResolver([ResolverOutput(kind="none")])
    collect(Answer(digits=None, speech="hmm, I am not sure", confidence=0.9), snap, view(),
            resolver=fake)
    for req in fake.requests:
        assert unsaid not in repr(req)


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_a_value_to_remember_was_said_in_this_turn(data: st.DataObject):
    snap = data.draw(snapshots())
    said = data.draw(digits(data.draw(st.sampled_from([4, 5, 6]))))
    target = data.draw(st.sampled_from(FACTORS))
    fake = FakeResolver([ResolverOutput(kind=data.draw(st.sampled_from(["correction", "inferred"])),
                                        slot=target, value=said)])
    keyed = data.draw(st.booleans())
    answer = Answer(digits=said if keyed else None, speech=None if keyed else f"it's {said}",
                    confidence=0.9)
    step = collect(answer, snap, view(), resolver=fake)
    for _, value in step.delta.remember:
        assert value in (answer.digits or "") + (answer.speech or "")


def test_the_snapshot_has_no_field_for_a_collected_value():
    assert {f.name for f in dataclasses.fields(CollectedRef)} == {
        "name", "slot_type", "scope", "at_api_call", "verified", "held"}
    # The pending follow-up is the one value the front door unseals: the caller is answering it.
    assert not any("value" in f.name or "held" in f.name for f in dataclasses.fields(FlowSnapshot))
