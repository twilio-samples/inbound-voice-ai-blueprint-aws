"""Resolver telemetry: the structural trace every resolver output carries, the debug content only
asked for, and the stability of everything the resolver validation record hashes.

No AWS calls: a hand-written Bedrock client returns scripted Converse responses.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest

from owlbank.slot_policy import SlotSettings
from owlbank.slots.grounding import Grounded, ground_with_reason
from owlbank.slots.resolver import (
    DEFAULT_MODEL_ID,
    TOOL_NAME,
    BedrockResolver,
    FakeResolver,
    ResolverOutput,
    build_request,
    request_payload,
    system_text,
    text_hash,
    tool_spec,
)
from owlbank.slots.types import CollectedSlot, Decl, OptionView, ResolveContext, Resolution
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.registry import REGISTRY

EN = "en-US"
WORDS = "my zip is nine four one zero five, thanks Marmalade"

ZIP = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}, label_key="factor.zip.label"),
                   is_factor=True, sensitive=False)

#: SHA-256 of the system text and tool spec as committed. A change here means the resolver prompt
#: or contract changed: data/resolver_validation.json goes stale with it and needs a paid
#: validation run (tests/unit/test_resolver_validation.py).
SYSTEM_TEXT_SHA256 = {
    False: "ed899b7d58ebdc8341bca9fbe816be80435bf4e196c3dab03cd31732a6a93890",
    True: "6ed9f6360624413490061d08e26b4f4216cfcf65dee76b684fdb137dfcfb0414",
}
TOOL_SPEC_SHA256 = {
    False: "ef2fceaf00c59c3e6ee9901ae0c4f74887f1c77c6da33e96e8eb4009a958e773",
    True: "dac5913a533e27b51cd7c1b90e77e781086833e2013065f69777acde1c4877e2",
}

_HEX64 = re.compile(r"[0-9a-f]{64}")


def _ctx() -> ResolveContext:
    return ResolveContext(question_text="What is your ZIP code?", labels={"zip": "ZIP code"},
                          commands={}, known_options=(), caller_options=(),
                          collected=(CollectedSlot("dob", "date", "date of birth", "earlier", False),),
                          pending=None, budget_ms=1500)


def _req(utterance: str = WORDS) -> Any:
    return build_request(ZIP, _ctx(), lang=EN, utterance=utterance)


def _response(usage: dict[str, Any] | None = None) -> dict[str, Any]:
    inp = {"kind": "exact", "value": "94105", "candidates": [], "slot": None, "reply": None}
    resp: dict[str, Any] = {
        "output": {"message": {"role": "assistant",
                               "content": [{"toolUse": {"toolUseId": "t0", "name": TOOL_NAME,
                                                        "input": inp}}]}},
        "stopReason": "tool_use"}
    if usage is not None:
        resp["usage"] = usage
    return resp


class FakeBedrock:
    """A ``bedrock-runtime`` stand-in: returns ``resp`` or raises ``exc``, recording kwargs."""

    def __init__(self, resp: Any = None, exc: BaseException | None = None) -> None:
        self.resp, self.exc, self.calls = resp, exc, []

    def converse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.resp


def _clock(*ticks: float) -> Any:
    """A monotonic clock giving ``ticks`` in turn, then the last one forever."""
    it: Iterator[float] = iter(ticks)
    last = [ticks[-1]]

    def now() -> float:
        last[0] = next(it, last[0])
        return last[0]

    return now


USAGE = {"inputTokens": 41, "outputTokens": 37, "totalTokens": 1578,
         "cacheReadInputTokens": 1500, "cacheWriteInputTokens": 0}


# ---------------------------------------------------------------------------- the trace


@pytest.mark.parametrize("generative", [False, True])
def test_usage_fields_and_system_hash_reach_the_trace(generative: bool) -> None:
    resp = _response(USAGE)
    if generative:
        block = resp["output"]["message"]["content"][0]["toolUse"]
        block["name"] = "resolve_answer_generative"
        block["input"] = {**block["input"], "say": None, "say_lang": None}
    client = FakeBedrock(resp)
    out = BedrockResolver(lambda _b: client, clock=_clock(10.0, 10.0, 10.0, 10.25)).resolve(
        _req(), budget_ms=1500, generative=generative)
    assert out.outcome == "ok" and out.value == "94105"
    assert out.trace == {"latency_ms": 250, "input_tokens": 41, "output_tokens": 37,
                         "cache_read_tokens": 1500, "cache_write_tokens": 0,
                         "system_text_hash": SYSTEM_TEXT_SHA256[generative],
                         "hint_set": False, "hint_sha256": None}
    assert out.trace["system_text_hash"] == text_hash(client.calls[0]["system"][0]["text"])
    assert out.debug is None


def test_trace_carries_into_a_resolution_without_changing_its_outcome() -> None:
    out = BedrockResolver(lambda _b: FakeBedrock(_response(USAGE))).resolve(
        _req(), budget_ms=1500, generative=False)
    res = Resolution(match="exact", source="model", value=out.value, model="ok", trace=out.trace,
                     debug=out.debug)
    assert res.trace["input_tokens"] == 41 and res.trace["cache_read_tokens"] == 1500
    assert res == Resolution(match="exact", source="model", value="94105", model="ok")
    assert out == ResolverOutput(kind="exact", value="94105")      # telemetry is not outcome
    assert Resolution(match="none", source="none").trace == {}
    assert Resolution(match="none", source="none").debug is None


def test_missing_usage_gives_none_counts() -> None:
    out = BedrockResolver(lambda _b: FakeBedrock(_response())).resolve(
        _req(), budget_ms=1500, generative=False)
    assert out.trace["input_tokens"] is None and out.trace["cache_read_tokens"] is None
    assert out.trace["system_text_hash"] == SYSTEM_TEXT_SHA256[False]


def test_failures_carry_the_trace_too() -> None:
    err = BedrockResolver(lambda _b: FakeBedrock(exc=RuntimeError("boom"))).resolve(
        _req(), budget_ms=1500, generative=False)
    assert err.outcome == "error"
    assert err.trace["system_text_hash"] == SYSTEM_TEXT_SHA256[False]
    assert err.trace["input_tokens"] is None and isinstance(err.trace["latency_ms"], int)

    refused = BedrockResolver(lambda _b: FakeBedrock({**_response(USAGE), "stopReason": "end_turn"}))
    out = refused.resolve(_req(), budget_ms=1500, generative=False)
    assert out.outcome == "refusal" and out.trace["output_tokens"] == 37

    late = BedrockResolver(lambda _b: FakeBedrock(_response(USAGE)), clock=_clock(0.0, 5.0))
    out = late.resolve(_req(), budget_ms=1500, generative=False)
    assert out.outcome == "timeout" and out.trace["latency_ms"] == 5000


def test_trace_holds_no_words_or_values() -> None:
    resolver = BedrockResolver(lambda _b: FakeBedrock(_response(USAGE)))
    out = resolver.resolve(_req(), budget_ms=1500, generative=False, debug=True)
    dumped = json.dumps(out.trace)
    for word in ("Marmalade", "94105", "zip", "ZIP", "nine"):
        assert word not in dumped
    for key, value in out.trace.items():
        if key == "hint_set":
            assert isinstance(value, bool)
            continue
        assert value is None or (isinstance(value, int) and not isinstance(value, bool)) \
            or (isinstance(value, str) and _HEX64.fullmatch(value)), key


# ---------------------------------------------------------------------------- debug


def test_debug_only_when_asked() -> None:
    resp = _response(USAGE)
    resolver = BedrockResolver(lambda _b: FakeBedrock(resp))
    assert resolver.resolve(_req(), budget_ms=1500, generative=False).debug is None
    out = resolver.resolve(_req(), budget_ms=1500, generative=False, debug=True)
    assert out.debug == {"request": request_payload(_req()), "utterance": WORDS,
                         "reply": resp["output"]["message"]}


def test_debug_without_a_reply() -> None:
    out = BedrockResolver(lambda _b: FakeBedrock(exc=RuntimeError("boom"))).resolve(
        _req(), budget_ms=1500, generative=False, debug=True)
    assert out.debug is not None and out.debug["reply"] is None
    assert out.debug["utterance"] == WORDS


def test_fake_resolver_accepts_debug() -> None:
    fake = FakeResolver([ResolverOutput(kind="none")])
    assert fake.resolve(_req(), budget_ms=1, generative=False, debug=True) == ResolverOutput(kind="none")


# ------------------------------------------------------------- what the record hashes


@pytest.mark.parametrize("generative", [False, True])
def test_hashed_resolver_contract_is_unchanged(generative: bool) -> None:
    assert hashlib.sha256(system_text(generative).encode()).hexdigest() == SYSTEM_TEXT_SHA256[generative]
    spec = json.dumps(tool_spec(generative), sort_keys=True).encode()
    assert hashlib.sha256(spec).hexdigest() == TOOL_SPEC_SHA256[generative]
    assert DEFAULT_MODEL_ID == "us.anthropic.claude-haiku-5-5"


def test_text_hash_is_sha256_of_utf8() -> None:
    assert text_hash("año") == hashlib.sha256("año".encode()).hexdigest()


# ----------------------------------------------------------------- grounding reasons


TCTX = TypeCtx(lang=EN, today=date(2026, 12, 8))
CHOICE = Decl("choice", {"options": [{"value": "red", "labelKey": "option.card.red"},
                                     {"value": "purple", "labelKey": "option.card.purple"}]})


@pytest.mark.parametrize(("slot_type", "decl", "value", "said", "want"), [
    ("digits", Decl("digits", {"length": 5}), "94105", "nine four one zero five", Grounded("94105", "ok")),
    ("digits", Decl("digits", {"length": 5}), "94106", "nine four one zero five",
     Grounded(None, "digit_not_said")),
    ("digits", Decl("digits", {"length": 5}), "9410", "nine four one zero", Grounded(None, "type_invalid")),
    ("digits", Decl("digits", {"length": 5}), 94105, "nine four one zero five",
     Grounded(None, "type_invalid")),
    ("phone", Decl("phone"), "2025550142", "one 202 555 0142", Grounded("2025550142", "ok")),
    ("phone", Decl("phone"), "2025550143", "202 555 0142", Grounded(None, "digit_not_said")),
    ("choice", CHOICE, "red", "the red one", Grounded("red", "ok")),
    ("choice", CHOICE, "green", "the green one", Grounded(None, "option_unknown")),
    ("yes_no", Decl("yes_no"), "yes", "sure", Grounded("yes", "ok")),
    ("yes_no", Decl("yes_no"), "maybe", "maybe", Grounded(None, "option_unknown")),
    ("currency", Decl("currency"), "250.00", "two hundred fifty dollars", Grounded("250.00", "ok")),
    ("currency", Decl("currency"), "230.00", "two hundred twenty, no, thirty",
     Grounded(None, "not_in_utterance")),
    ("currency", Decl("currency"), "lots", "lots", Grounded(None, "type_invalid")),
    ("number", Decl("number"), "220", "two hundred twenty", Grounded("220", "ok")),
    ("number", Decl("number"), "200", "two hundred twenty", Grounded(None, "not_in_utterance")),
    ("date", Decl("date"), "1985-03-05", "March 5 1985", Grounded("1985-03-05", "ok")),
    ("date", Decl("date"), "1985-03-06", "March 5 1985", Grounded(None, "not_in_utterance")),
    ("date", Decl("date"), "1985-13-40", "whenever", Grounded(None, "type_invalid")),
])
def test_ground_with_reason_examples(slot_type: str, decl: Decl, value: object, said: str,
                                     want: Grounded) -> None:
    t = REGISTRY[slot_type]
    got = ground_with_reason(t, value, said, decl, TCTX)
    assert got == want
    today = t.ground(value, said, decl, TCTX) if isinstance(value, str) else None
    assert got.value == today


def test_a_correction_with_no_eligible_target() -> None:
    assert ground_with_reason(None, "94105", "nine four one zero five", None, TCTX) == \
        Grounded(None, "target_ineligible")


def test_grounded_pairs_a_value_with_ok_only() -> None:
    with pytest.raises(ValueError):
        Grounded("94105", "digit_not_said")
    with pytest.raises(ValueError):
        Grounded(None, "ok")


def test_choice_reason_uses_the_option_views() -> None:
    known = (OptionView("red", "OwlBank Red Card", ("red card",)),)
    tctx = TypeCtx(lang=EN, today=TCTX.today, options=known, known_options=known)
    t = REGISTRY["choice"]
    assert ground_with_reason(t, "red", "red card", Decl("choice"), tctx).reason == "ok"
    assert ground_with_reason(t, "purple", "purple", Decl("choice"), tctx).reason == "option_unknown"
