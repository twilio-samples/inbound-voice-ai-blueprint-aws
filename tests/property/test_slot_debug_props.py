"""Debug content reaches only ``slot_trace``, and only with ``slot_debug`` on.

Whole calls run through the front door and the bridge as two processes
(:class:`~tests.component.slot_world.SplitWorld`), with generated answers at every slot the
policy asks: the keyed-in phone (``phone``), the ZIP, the SSN last four and the code (``digits``),
the card (``choice``) and the read-back (``yes_no``), by keypad and in words, with corrections,
intent switches and off-script replies. The resolver is a scripted one whose output always carries
debug content built by the real :func:`~owlbank.slots.resolver.debug_fields`: the request payload,
the caller's words, and a raw reply holding a marker no caller, prompt or model output ever says.

With debug on:

* each resolver call gives exactly one ``slot_trace`` line marked ``debug: true``, and that line
  holds the marker;
* no other log line carries a debug field, and the marker is on no other surface: no other log
  line, the journal and the Context API timeline over it, the envelopes the front door hands the
  agent, call state, TwiML, relay frames, Flex task attributes, the agent's input, or anything sent
  to Memory.

With debug off, even though the resolver offers debug content on every call, the marker is
nowhere at all and no line carries a debug field.

At the collector, for a slot of every registered type (the trace property's generated turns over
the real resolver): debug content stays on the resolution and the resolver's output, never in the
log or journal fields, the action, the state change or the AI-bound text.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any
from unittest import mock

import pytest
from hypothesis import HealthCheck, event, example, given, settings
from hypothesis import strategies as st

from lambdas.context_api.handler import build_timeline
from lambdas.frontdoor.app import FrontDoor
from owlbank.envelope import ResultEnvelope
from owlbank.slots import FakeResolver, ResolverOutput
from owlbank.slots.collector import Answer, FlowSnapshot, collect, use_id
from owlbank.slots.resolver import TOOL_NAME, BedrockResolver, debug_fields
from tests.property import test_slot_trace_props as trace_props
from tests.component.slot_world import SplitWorld, capture_logs, policy_doc, surfaces, words_for
from tests.component.test_frontdoor_support import NOBODY, OTP, THOMAS
from tests.e2e.harness import Call, call_sid, run
from tests.property.test_sensitive_surfaces_props import (
    _TOURS,
    WordsResolver,
    _pay_agent,
    _plain_agent,
    _scripted,
    phase2_plans,
)

DEBUG_FIELDS = frozenset({"debug", "debug_request", "debug_utterance", "debug_reply"})
#: Letters only and under 20 of them, so the log handler's scrubs leave it as it is.
MARK_PREFIX = "zqxdbgmark"
#: THOMAS's number as a caller keys it in at the phone prompt.
THOMAS_KEYED = THOMAS.removeprefix("+1")


class MarkedResolver:
    """``inner``'s outputs, each carrying debug content (asked for or not) whose raw reply holds
    ``mark`` in a text block the parser ignores, so the mark can only travel as debug content."""

    def __init__(self, inner: FakeResolver, mark: str) -> None:
        self.inner, self.mark = inner, mark
        self.debug_asked: list[bool] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.inner.calls

    def resolve(self, req: Any, *, budget_ms: int, generative: bool, flow: str | None = None,
                debug: bool = False) -> ResolverOutput:
        self.debug_asked.append(debug)
        out = self.inner.resolve(req, budget_ms=budget_ms, generative=generative, flow=flow)
        reply = {"output": {"message": {"role": "assistant", "content": [
            {"text": f"thinking {self.mark}"},
            {"toolUse": {"toolUseId": "t0", "name": TOOL_NAME,
                         "input": {"kind": out.kind, "value": out.value,
                                   "candidates": list(out.candidates), "slot": out.slot}}}]}},
                 "stopReason": "tool_use"}
        return replace(out, debug=debug_fields(req, reply))


@contextmanager
def _spies() -> Iterator[dict[str, list[str]]]:
    """Every journal event the front door appends and every envelope it hands the agent, as written."""
    seen: dict[str, list[str]] = {"journal (as appended)": [], "envelopes": []}
    real_to_dict = ResultEnvelope.to_dict

    def to_dict(self: ResultEnvelope) -> dict[str, Any]:
        out = real_to_dict(self)
        seen["envelopes"].append(json.dumps(out, ensure_ascii=False, default=str))
        return out

    real_log_event = FrontDoor._log_event

    def log_event(self: FrontDoor, sid_: str, ev: dict[str, Any]) -> None:
        seen["journal (as appended)"].append(json.dumps(ev, ensure_ascii=False, default=str))
        real_log_event(self, sid_, ev)

    with mock.patch.object(ResultEnvelope, "to_dict", to_dict), \
            mock.patch.object(FrontDoor, "_log_event", log_event):
        yield seen


def _answers(plan: dict[str, Any], factor: str | None) -> list[tuple[str, str]]:
    ssn, z = plan["ssn4"], plan["zip"]
    common = [("speak", "what's my balance?"), ("speak", "hmm"), ("speak", "say that again"),
              ("press", "1"), ("press", "2"), ("speak", "yes"), ("speak", "no")]
    if factor == "phone":
        return [("press", THOMAS_KEYED), ("speak", words_for(THOMAS_KEYED)),
                ("speak", f"it's {THOMAS_KEYED[:3]}, um, {THOMAS_KEYED[3:]}"), ("press", "#"), *common]
    if factor == "zip":
        return [("press", z), ("speak", words_for(z)), ("speak", f"um, {z}, I think"), *common]
    if factor == "ssn4":
        return [("press", ssn), ("speak", words_for(ssn)), ("speak", f"actually the ZIP should be {z}"),
                ("speak", f"yes my last four are {ssn}, and what's my balance?"), *common]
    if factor == "otp":
        return [("press", OTP), ("speak", " ".join(OTP)), *common]
    return [("speak", "the purple card"), ("speak", "the OwlBank card"), ("speak", "no, the red one"),
            ("press", "1"), ("press", "2"), *common]


async def _call(sw: SplitWorld, sid_: str, plan: dict[str, Any]) -> None:
    call: Call = sw.world.dial(NOBODY if plan.get("keyed") else THOMAS, sid_)
    await call.start() if plan["trusted"] else await call.start(stir_verstat=None)
    await call.press("")
    if plan.get("script"):
        await _scripted(sw, call, sid_, plan)
        await call.hangup()
        return
    for move in plan["moves"]:
        if call.state == "relay":
            if move % 4 == 0 and call.relay_opens > 1:
                await call.say("a person please")
            else:
                await call.say(plan["trigger"] if move % 2 else "hello there")
            continue
        if call.state != "gather" or call.gather is None:
            break
        sess = sw.world.session(sid_)
        factor = (sess.flow or {}).get("factor") if sess is not None else None
        how, what = _pick(plan, factor, move)
        if how == "speak" and "speech" not in (call.gather.get("input") or ""):
            how, what = "press", "1"
        if how == "press":
            await call.press(what)
        else:
            await call.speak_to_gather(what)
    await call.hangup()


def _pick(plan: dict[str, Any], factor: object, move: int) -> tuple[str, str]:
    options = _answers(plan, factor if isinstance(factor, str) else None)
    return options[move % len(options)]


def _memory_writes(sw: SplitWorld) -> list[str]:
    mem = sw.world.tac.conversation_memory_client
    return [json.dumps(x, ensure_ascii=False, default=str)
            for x in (mem.creates, mem.trait_groups, mem.lookups)]


def _run(plan: dict[str, Any], *, debug: bool) -> dict[str, Any]:
    changes: dict[str, Any] = {"slots__zip__sensitive": plan["zip_sensitive"],
                               "redaction__enabled": plan["enabled"]}
    config: dict[str, Any] = {"accept_spoken_factors": True, "slot_debug": debug}
    if plan["mode"] == "deterministic":
        config["slot_mode_ceiling"] = "deterministic"
    elif plan["mode"] == "generative":
        config["slot_mode_ceiling"] = "generative"
        changes.update(slot_resolution__generative_enabled=True,
                       slot_resolution__default_mode="generative")
    inner = (WordsResolver(plan["by_words"], plan["default"]) if plan.get("by_words")
             else FakeResolver(list(plan["outs"]), default=plan["default"]))
    mark = MARK_PREFIX + plan["mark"]
    resolver = MarkedResolver(inner, mark)
    with _plain_agent():
        sw = SplitWorld(resolver=resolver, config=config, policy_doc=policy_doc(**changes))
        try:
            sw.world.pii.fail = plan["pii_fail"]
            plan["_given"] = {"said": False}
            sw.respond(_pay_agent({**plan, "blurt": False}, plan["_given"]))
            sw.set_factor("C-1001", "ssn4", plan["ssn4"])
            sw.set_factor("C-1001", "zip", plan["zip"])
            sid_ = call_sid(7)
            with capture_logs() as logs, _spies() as spied:
                run(_call(sw, sid_, plan))
            _check(sw, logs, spied, sid_, resolver, mark, debug=debug)
            return {"resolver_calls": len(resolver.calls),
                    "debug_slots": {r.get("slot") for r in logs.events("slot_trace")
                                    if r.get("debug") is True},
                    "slots": {r.get("slot") for r in logs.events("slot_trace")}}
        finally:
            sw.close()


def _check(sw: SplitWorld, logs: Any, spied: dict[str, list[str]], sid_: str,
           resolver: MarkedResolver, mark: str, *, debug: bool) -> None:
    traces = logs.events("slot_trace")
    debug_lines = [r for r in traces if r.get("debug") is True]
    # Debug content is asked for exactly when the setting is on.
    assert set(resolver.debug_asked) <= {debug}
    if debug:
        assert len(debug_lines) == len(resolver.calls), (len(debug_lines), len(resolver.calls))
        for r in debug_lines:
            assert mark in json.dumps(r.get("debug_reply"), ensure_ascii=False)
            assert isinstance(r.get("debug_request"), dict) and isinstance(r.get("debug_utterance"), str)
    else:
        assert debug_lines == []
    # No other line has a debug field; the debug lines are slot_trace lines only.
    for r in logs.records:
        if r.get("event") == "slot_trace" and r.get("debug") is True:
            continue
        assert not DEBUG_FIELDS & set(r), (r.get("event"), sorted(DEBUG_FIELDS & set(r)))
    # The mark on no surface but the debug lines.
    other_lines = [line for line, r in zip(logs.lines, logs.records, strict=True)
                   if not (r.get("event") == "slot_trace" and r.get("debug") is True)]
    found = surfaces(sw, logs, [sid_])
    found["log"] = other_lines
    found["timeline (redacted)"] = [json.dumps(e, ensure_ascii=False)
                                    for e in build_timeline(sw.world.journal(sid_))]
    found["memory"] = _memory_writes(sw)
    found.update(spied)
    hits = [where for where, texts in found.items() if any(mark in t.lower() for t in texts)]
    assert hits == [], hits


@st.composite
def plans(draw: st.DrawFn) -> dict[str, Any]:
    plan = draw(phase2_plans())
    plan["keyed"] = draw(st.booleans())
    # Mostly modes that call the resolver, and longer calls, so most runs write debug lines.
    plan["mode"] = draw(st.sampled_from(["assisted", "assisted", "generative", "deterministic"]))
    plan["moves"] = draw(st.lists(st.one_of(st.just(0), st.integers(1, 40)), min_size=8, max_size=20))
    plan["mark"] = draw(st.text("abcdefghijklmnopqrstuvwxyz", min_size=4, max_size=6))
    return plan


def _tour(i: int) -> dict[str, Any]:
    return {**_TOURS[i], "keyed": False, "mark": "tour"}


def _events(plan: dict[str, Any], seen: dict[str, Any]) -> None:
    """What a run reached (``--hypothesis-show-statistics``)."""
    event(f"mode {plan['mode']}")
    for slot in sorted(seen["debug_slots"]):
        event(f"debug line for {slot}")
    if seen["resolver_calls"]:
        event("resolver called")


_WHOLE_CALLS = settings(max_examples=60, deadline=None,
                        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


@_WHOLE_CALLS
@given(plan=plans())
@example(plan=_tour(0)).via("a tour: corrections, the card question, the read-back")
@example(plan=_tour(4)).via("the same tour, assisted")
@example(plan=_tour(8)).via("the same tour, generative")
def test_debug_on_reaches_only_slot_trace(plan: dict[str, Any]) -> None:
    _events(plan, _run(plan, debug=True))


@_WHOLE_CALLS
@given(plan=plans())
@example(plan=_tour(4)).via("a tour, assisted")
def test_debug_off_reaches_nothing(plan: dict[str, Any]) -> None:
    _events(plan, _run(plan, debug=False))


class _MarkedBedrock(trace_props.StubBedrock):
    """The trace property's stub Bedrock, its reply also holding a text block with a mark."""

    def __init__(self, *a: Any, mark: str) -> None:
        super().__init__(*a)
        self.mark = mark

    def converse(self, **kwargs: Any) -> Any:
        out = super().converse(**kwargs)
        out["output"]["message"]["content"].insert(0, {"text": self.mark})
        return out


@pytest.mark.parametrize("t", sorted(trace_props.DECLS))
@settings(max_examples=80, deadline=None)
@given(data=st.data())
def test_debug_content_stays_on_the_resolution_for_every_type(t: str, data: st.DataObject) -> None:
    """At the collector, for a slot of every registered type: with debug asked for, the real
    resolver's debug content is on the resolution (and its output) only, never in the log fields,
    the journal event's fields, the action, the state change or the AI-bound text."""
    c = data.draw(trace_props.turn(t))
    mark = MARK_PREFIX + data.draw(st.text("abcdefghijklmnopqrstuvwxyz", min_size=4, max_size=6))
    settings_ = trace_props._settings(t, c["sensitive"])
    asked = trace_props.SLOT_NAME[t]
    snap = FlowSnapshot(flow=c["flow"], slot=asked, use=use_id(c["flow"], asked),
                        collected=c["refs"], owned=frozenset({*trace_props.FACTORS, asked}),
                        modes={n: {"configured": c["mode"], "source": "test", "ceiling": c["mode"],
                                   "effective": c["mode"], "capped": None} for n in settings_})
    client = _MarkedBedrock(c["inp"], c["usage"], c["fail"], mark=mark)
    step = collect(Answer(digits=c["digits"], speech=c["speech"], confidence=0.9), snap,
                   trace_props._view(settings_, "generative", True),
                   resolver=BedrockResolver(lambda _b: client))
    if step.resolution.model == "ok":
        assert step.resolution.debug is not None
        assert mark in json.dumps(step.resolution.debug, default=str)
    elsewhere = [json.dumps(step.log.answer_fields(), default=str),
                 json.dumps(step.log.event_fields(), default=str),
                 json.dumps(step.log.trace_fields(), default=str),
                 repr(step.action), repr(step.delta), step.resolution.utterance_for_ai or "",
                 step.resolution.say or ""]
    assert not any(mark in text for text in elsewhere)
    assert "debug" not in step.log.trace_fields()


def test_tours_reach_the_resolver_with_debug_lines() -> None:
    """The fixed tours reach the resolver at several slots, so the property is not vacuous."""
    for i in (4, 8):
        seen = _run(_tour(i), debug=True)
        assert seen["resolver_calls"] >= 3, seen
        assert {"ssn4", "card"} <= seen["debug_slots"], seen


def test_a_keyed_in_phone_call_reaches_the_phone_slot_with_a_debug_line() -> None:
    plan = {**_tour(4), "keyed": True, "script": None,
            "moves": [5, 0, 0, 0], "outs": [], "by_words": None}
    seen = _run(plan, debug=True)
    assert "phone" in seen["debug_slots"], seen
