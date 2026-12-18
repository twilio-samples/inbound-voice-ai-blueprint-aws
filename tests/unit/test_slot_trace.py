"""The structural ``slot_trace`` line: one per answered turn, written right after its
``factor_answer``, with the deciding stage, the model's kind and candidate count, the value's shape,
the correction target, the grounding reason, the final action and the resolver's latency, tokens and
system-text hash. Names, codes, counts, durations and hashes only; the resolution's debug content is
never written.

No AWS calls: a stub Bedrock client returns scripted Converse responses.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from typing import Any

import pytest

from lambdas.frontdoor import slotflow
from owlbank import segments
from owlbank.slot_policy import SlotSettings
from owlbank.slots import BedrockResolver, FakeResolver, ResolverOutput, collector
from owlbank.slots.engine import make_context, resolve
from owlbank.slots.resolver import system_text, text_hash
from owlbank.slots.types import CollectedSlot, Decl, OptionView, Pending
from tests.component.golden.corpus import SEQUENCES
from tests.component.golden.harness import run_sequence, sensitive_values, spoken_value_patterns
from tests.component.slot_world import capture_logs
from tests.component.test_frontdoor_support import THOMAS, TEST_FACTORS, build, sid
from tests.leakscan import compile_values, explain, leaks
from tests.logutil import fields
from tests.unit.test_resolver import StubClient, response, tool_input

ZIP = TEST_FACTORS["C-1001"]["zip"]
USAGE = {"inputTokens": 41, "outputTokens": 7, "cacheReadInputTokens": 1500,
         "cacheWriteInputTokens": 0}

#: Every field the line must carry (the hint fields come with the slot hint).
R14_FIELDS = frozenset({
    "call_sid", "flow", "use", "slot", "effective_mode", "stage", "match", "model", "model_kind",
    "candidate_count", "value_chars", "value_valid", "correction_target", "grounding", "action",
    "latency_ms", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "system_text_hash", "hint_set", "hint_sha256"})


def _with_usage(inp: dict[str, Any]) -> dict[str, Any]:
    return {**response(inp), "usage": dict(USAGE)}


def _bedrock(inp: dict[str, Any]) -> tuple[BedrockResolver, StubClient]:
    client = StubClient(_with_usage(inp))
    return BedrockResolver(lambda _budget: client), client


def _events(records: list[logging.LogRecord], *names: str) -> list[tuple[str, dict[str, Any]]]:
    return [(r.event, fields(r)) for r in records  # type: ignore[attr-defined]
            if getattr(r, "event", None) in names]


# ------------------------------------------------------------------------- front door


def test_a_resolver_turn_writes_its_trace_right_after_factor_answer(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    resolver, client = _bedrock(tool_input(kind="inferred", value=ZIP))
    h = build(resolver=resolver)  # type: ignore[arg-type]
    call = sid(41)
    h.start(call, THOMAS)
    caplog.clear()
    h.xml("factor", call, SpeechResult="nine four, uh, one, hold on, zero five", Confidence="0.9")
    assert client.calls, "the resolver ran on this turn"
    seen = _events(caplog.records, "factor_answer", "slot_trace")
    assert [e for e, _ in seen] == ["factor_answer", "slot_trace"]
    answer, trace = seen[0][1], seen[1][1]
    assert set(trace) - {"event"} == R14_FIELDS
    assert trace["call_sid"] == call and trace["slot"] == answer["factor"] == "zip"
    assert trace["flow"] == answer["flow"] == "login" and trace["use"] == "login.zip"
    assert trace["stage"] == "resolver" and trace["model_kind"] == "inferred"
    assert trace["match"] == "inferred" and trace["model"] == "ok"
    assert trace["grounding"] == "ok" and trace["value_chars"] == 5 and trace["value_valid"] is True
    assert trace["candidate_count"] == 0 and trace["correction_target"] is None
    assert trace["action"] == "read_back"          # an inferred value is read back
    assert isinstance(trace["latency_ms"], int)
    assert (trace["input_tokens"], trace["output_tokens"], trace["cache_read_tokens"],
            trace["cache_write_tokens"]) == (41, 7, 1500, 0)
    assert trace["system_text_hash"] == text_hash(client.calls[0]["system"][0]["text"])
    assert trace["system_text_hash"] == text_hash(system_text(False))
    assert ZIP not in str(trace) and "nine" not in str(trace)


def test_a_keypad_turn_has_a_trace_with_no_resolver_fields(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    h = build(resolver=FakeResolver())
    call = sid(42)
    h.start(call, THOMAS)
    caplog.clear()
    h.factor(call, ZIP)
    seen = _events(caplog.records, "factor_answer", "slot_trace")
    assert [e for e, _ in seen] == ["factor_answer", "slot_trace"]
    trace = seen[1][1]
    assert set(trace) - {"event"} == R14_FIELDS
    assert trace["stage"] == "keypad" and trace["model"] == "not_called"
    assert trace["value_chars"] == 5 and trace["value_valid"] is True
    assert trace["action"] == "accept" and trace["grounding"] is None
    assert all(trace[k] is None for k in ("model_kind", "candidate_count", "latency_ms",
                                          "input_tokens", "system_text_hash"))
    assert h.resolver.calls == []


def test_the_writer_writes_every_trace_field_as_it_comes(caplog, monkeypatch) -> None:
    caplog.set_level(logging.DEBUG)
    real = collector.trace_of

    def with_extra(*a: Any, **k: Any) -> dict[str, Any]:
        return {**real(*a, **k), "future_field": "code"}

    monkeypatch.setattr(collector, "trace_of", with_extra)
    h = build(resolver=FakeResolver())
    call = sid(43)
    h.start(call, THOMAS)
    caplog.clear()
    h.factor(call, ZIP)
    ((_, trace),) = _events(caplog.records, "slot_trace")
    assert trace["future_field"] == "code"


def test_debug_content_never_reaches_the_trace_line(caplog, monkeypatch) -> None:
    """Even with debug asked of the resolver, the line carries only the structural fields: the
    resolution's debug content (the caller's words, the request, the reply) isn't written."""
    caplog.set_level(logging.DEBUG)
    resolver, client = _bedrock(tool_input(kind="inferred", value=ZIP))
    real_view = slotflow.SlotFlow.view
    monkeypatch.setattr(slotflow.SlotFlow, "view",
                        lambda self, *a, **k: replace(real_view(self, *a, **k), debug=True))
    h = build(resolver=resolver)  # type: ignore[arg-type]
    call = sid(44)
    said = "nine four, uh, one, hold on, zero five"
    h.start(call, THOMAS)
    caplog.clear()
    try:
        h.xml("factor", call, SpeechResult=said, Confidence="0.9")
    finally:
        segments.clear_sensitive(call)
    ((_, trace),) = _events(caplog.records, "slot_trace")
    assert set(trace) - {"event"} == R14_FIELDS
    assert said not in str(trace) and ZIP not in str(trace) and "debug" not in trace


# -------------------------------------------------------------------------- the engine


def _engine(slot: SlotSettings, out: ResolverOutput, said: str, *,
            collected: tuple[CollectedSlot, ...] = (), slots: dict[str, SlotSettings] | None = None,
            options: tuple[OptionView, ...] = (), debug: bool = False,
            pending: Pending | None = None) -> Any:
    ctx = make_context(question_text="?", labels={}, commands={}, known_options=options,
                       collected=collected, pending=pending)
    return resolve(slot, digits=None, speech=said, confidence=0.9, lang="en-US", mode="assisted",
                   ctx=ctx, resolver=FakeResolver([out]), today=date(2026, 12, 9), slots=slots,
                   debug=debug)


SSN = SlotSettings(name="ssn4", decl=Decl("digits", {"length": 4}), is_factor=True, sensitive=True)
ZIPS = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True, sensitive=False)
CARD = SlotSettings(name="card", decl=Decl("choice"), is_factor=False, sensitive=False)
CARDS = (OptionView("red", "OwlBank Red Card"), OptionView("purple", "OwlBank Purple Card"))


@pytest.mark.parametrize(("slot", "out", "said", "reason", "valid", "chars"), [
    (SSN, ResolverOutput(kind="inferred", value="4821"), "four eight, uh, hold on, two one", "ok",
     True, 4),
    (SSN, ResolverOutput(kind="inferred", value="4821"), "the usual code I think",
     "digit_not_said", True, 4),
    (SSN, ResolverOutput(kind="inferred", value="48a"), "the usual code I think",
     "type_invalid", False, 3),
    (CARD, ResolverOutput(kind="inferred", value="green"), "the green one", "option_unknown",
     False, 5),
    (SSN, ResolverOutput(kind="intent_switch"), "what's my balance", None, None, None),
])
def test_grounding_reasons_and_the_value_shape_reach_the_trace(
        slot: SlotSettings, out: ResolverOutput, said: str, reason: str | None,
        valid: bool | None, chars: int | None) -> None:
    res = _engine(slot, out, said, options=CARDS if slot is CARD else ())
    assert res.trace["grounding"] == reason
    assert res.trace["value_valid"] is valid and res.trace["value_chars"] == chars
    assert res.trace["model_kind"] == out.kind
    assert "value" not in res.trace and res.debug is None


def test_a_correction_of_no_collectable_slot_is_target_ineligible() -> None:
    res = _engine(ZIPS, ResolverOutput(kind="correction", slot="pin", value="4821"),
                  "no, my pin is four eight two one")
    assert res.match == "correction" and res.target is None and res.value is None
    assert res.trace["grounding"] == "target_ineligible" and res.trace["value_valid"] is None


def test_a_correction_naming_the_slot_asked_keeps_its_own_grounding_reason() -> None:
    res = _engine(ZIPS, ResolverOutput(kind="correction", slot="zip", value="94105"),
                  "no wait, I mean the other one")
    assert res.value is None
    assert res.trace["grounding"] == "digit_not_said" and res.trace["value_valid"] is True


def test_a_yes_given_as_the_value_to_a_follow_up_has_no_grounding_reason() -> None:
    res = _engine(ZIPS, ResolverOutput(kind="exact", value="yes"), "yeah that's it",
                  pending=Pending(kind="confirm_digits", slot="zip"))
    assert res.reply == "yes"
    assert res.trace["grounding"] is None and res.trace["value_valid"] is None


def test_a_correction_is_grounded_with_its_target() -> None:
    coll = (CollectedSlot("ssn4", "digits", "last four", "current", False),)
    res = _engine(ZIPS, ResolverOutput(kind="correction", slot="ssn4", value="4821"),
                  "sorry the last four are four eight two one", collected=coll,
                  slots={"ssn4": SSN})
    assert res.target == "ssn4" and res.value == "4821"
    assert res.trace["grounding"] == "ok"


def test_resolver_telemetry_and_debug_are_threaded_into_the_resolution() -> None:
    out = replace(ResolverOutput(kind="inferred", value="4821"),
                  trace={"latency_ms": 12, "input_tokens": 3, "system_text_hash": "ab" * 32},
                  debug={"utterance": "four eight two one"})
    said = "four eight, uh, hold on, two one"
    assert _engine(SSN, out, said).debug is None
    res = _engine(SSN, out, said, debug=True)
    assert res.trace["latency_ms"] == 12 and res.trace["input_tokens"] == 3
    assert res.debug == {"utterance": "four eight two one"}


def test_the_resolver_is_asked_for_debug_only_when_debug_is_on() -> None:
    seen: list[bool] = []

    class Spy(FakeResolver):
        def resolve(self, req: Any, *, budget_ms: int, generative: bool,
                    flow: str | None = None, debug: bool = False) -> ResolverOutput:
            seen.append(debug)
            return ResolverOutput(kind="none")

    ctx = make_context(question_text="?", labels={}, commands={})
    for flag in (False, True):
        resolve(SSN, digits=None, speech="hmm", confidence=0.9, lang="en-US", mode="assisted",
                ctx=ctx, resolver=Spy(), debug=flag)
    assert seen == [False, True]


def test_action_names_are_snake_case_codes() -> None:
    reask = collector.Reask("digits", "zip")
    assert collector.action_name(collector.ApplyCorrection("zip", "1", False, reask)) == "apply_correction"
    assert collector.action_name(collector.KeypadReminder("zip")) == "keypad_reminder"
    assert collector.action_name(None) is None


# --------------------------------------------------------------------- golden corpus


def _corpus_lines() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    for seq in SEQUENCES:
        with capture_logs() as cap:
            run_sequence(seq)
        yield seq.id, [r for r in cap.records if r.get("event") in ("factor_answer", "slot_trace")]


@pytest.fixture(scope="module")
def corpus() -> dict[str, list[dict[str, Any]]]:
    return dict(_corpus_lines())


def test_every_answered_turn_of_the_golden_corpus_has_one_trace_right_after_it(
        corpus: dict[str, list[dict[str, Any]]]) -> None:
    answered = 0
    for seq_id, lines in corpus.items():
        events = [r["event"] for r in lines]
        assert events == ["factor_answer", "slot_trace"] * (len(events) // 2), seq_id
        for answer, trace in zip(lines[::2], lines[1::2], strict=True):
            assert set(trace) >= R14_FIELDS, (seq_id, R14_FIELDS - set(trace))
            assert trace["call_sid"] == answer["call_sid"], seq_id
            assert trace["flow"] == answer["flow"] and trace["slot"] == answer["factor"], seq_id
            assert trace["match"] == answer["match"] and trace["model"] == answer["model"], seq_id
            answered += 1
    assert answered > 100, "the corpus has answered turns"


def test_no_golden_trace_holds_a_sensitive_value(corpus: dict[str, list[dict[str, Any]]]) -> None:
    by_id = {s.id: s for s in SEQUENCES}
    for seq_id, lines in corpus.items():
        values = sensitive_values(by_id[seq_id])
        patterns = compile_values(values)
        spoken = spoken_value_patterns(values)
        for trace in (r for r in lines if r["event"] == "slot_trace"):
            text = repr({k: v for k, v in trace.items() if k != "message"})
            assert not leaks(patterns, text), (seq_id, explain(patterns, text))
            assert not any(p.search(text.casefold()) for p in spoken), seq_id
