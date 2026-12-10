"""The ``slot_trace`` fields hold no words and no values, for generated answers to a slot of every
registered type.

Each answer runs through :func:`~owlbank.slots.collector.collect` with the real
:class:`~owlbank.slots.resolver.BedrockResolver` over a stub Bedrock client whose replies carry the
caller's value, near misses, the caller's own words and arbitrary text in every field the model
fills, with generated token counts and, at times, a failure. Whatever is asked, the trace is:

* the same field set every time;
* every string drawn from a closed set (stages, matches, outcomes, kinds, reasons, actions, slot
  names, modes) or the hash of a shipped system text; every other field a count, a flag or
  ``None``;
* free of the caller's value and of anything the model proposed (leak scan, as for the other log
  surfaces, with the measured counts and the hash left out after checking their form).

Debug content is asked for on some answers: it reaches the resolution, never the trace.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.speech import en_number, money_words
from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import SlotSettings
from owlbank.slots.collector import (
    Answer,
    CollectedRef,
    CollectView,
    FlowSnapshot,
    SlotPolicyView,
    Step,
    collect,
    use_id,
)
from owlbank.slots.resolver import (
    GENERATIVE_TOOL_NAME,
    RESOLVER_KINDS,
    TOOL_NAME,
    BedrockResolver,
    system_text,
    text_hash,
)
from owlbank.slots.types import GROUND_REASONS, MATCHES, MODEL_OUTCOMES, Decl
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.digits import digits_words
from owlbank.slots.types.registry import REGISTRY
from tests.leakscan import compile_values, explain, leaks
from tests.unit.test_slot_trace import R14_FIELDS

DATA = Path(__file__).resolve().parents[2] / "data"
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG = PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text()))
TODAY = date(2026, 12, 9)

#: One test slot per registered type; letters only in the names, so no name holds a value.
DECLS: dict[str, Decl] = {
    "digits": Decl("digits", {"length": 4}),
    "phone": Decl("phone"),
    "yes_no": Decl("yes_no"),
    "choice": Decl("choice", {"options": [{"value": "red", "labelKey": "option.card.red"},
                                          {"value": "purple", "labelKey": "option.card.purple"}]}),
    "currency": Decl("currency", {"min": "1", "max": "5000"}),
    "number": Decl("number"),
    "date": Decl("date"),
}
SLOT_NAME = {t: "asked" + re.sub(r"[^a-z]", "", t) for t in DECLS}
FACTORS = ("zip", "ssn4")

#: The trace fields that are counts or durations, and the one hash.
COUNTS = ("candidate_count", "value_chars", "latency_ms", "input_tokens", "output_tokens",
          "cache_read_tokens", "cache_write_tokens")
HASHES = frozenset({text_hash(system_text(False)), text_hash(system_text(True))})
STAGES = frozenset({"keypad", "parse", "command", "resolver", "none", "early"})
ACTIONS = frozenset({"accept", "read_back", "confirm_option", "disambiguate", "not_available",
                     "reask", "apply_correction", "intent_switch", "command", "give_up",
                     "keypad_reminder", "repeat"})


def test_every_registered_type_is_generated() -> None:
    assert set(DECLS) == set(REGISTRY)


def _settings(t: str, sensitive: bool) -> dict[str, SlotSettings]:
    out = {n: POLICY.slot(n) for n in POLICY.slots()}
    out[SLOT_NAME[t]] = SlotSettings(name=SLOT_NAME[t], decl=DECLS[t], is_factor=False,
                                     sensitive=sensitive)
    return out


def _view(settings_: dict[str, SlotSettings], ceiling: Any, debug: bool) -> CollectView:
    keys = {k for s in settings_.values()
            for k in [s.decl.label_key, *(o["label_key"] for o in s.decl.options())] if k}
    return CollectView(question_text="What would you like?",
                       labels={k: CATALOG.text(k, "en-US") for k in keys if k in CATALOG.keys},
                       option_views={}, command_words=CATALOG.commands("en-US"), today=TODAY,
                       budget_ms=900,
                       policy=SlotPolicyView(settings=settings_, ceiling=ceiling,
                                             accept_spoken_factors=True, max_repeats=2),
                       debug=debug)


@st.composite
def said_value(draw: st.DrawFn, t: str) -> tuple[str, str]:
    """``(value, how the caller says it)`` for type ``t``."""
    if t in ("digits", "phone"):
        n = 4 if t == "digits" else 10
        value = ("2" if t == "phone" else "") + draw(st.text("0123456789", min_size=n - (t == "phone"),
                                                              max_size=n - (t == "phone")))
        return value, draw(st.sampled_from([value, digits_words(value, "en-US").replace(",", ""),
                                            f"{value[:2]}, uh, {value[2:]}"]))
    if t == "yes_no":
        v = draw(st.sampled_from(["yes", "no"]))
        return v, draw(st.sampled_from([v, "sure thing", "nope", "maybe"]))
    if t == "choice":
        v = draw(st.sampled_from(["red", "purple"]))
        return v, draw(st.sampled_from([f"the {v} card", "the other one", "whatever"]))
    if t == "currency":
        value = f"{Decimal(draw(st.integers(100, 499999))) / 100:.2f}"
        return value, draw(st.sampled_from([money_words(value, "en-US"), f"${value}"]))
    if t == "number":
        n = draw(st.integers(10, 9999))
        return str(n), draw(st.sampled_from([en_number(n), str(n)]))
    day = date(1940, 1, 1) + timedelta(days=draw(st.integers(0, 30000)))
    return day.isoformat(), REGISTRY["date"].spoken(day.isoformat(), "en-US",
                                                    TypeCtx(lang="en-US", today=TODAY))


class StubBedrock:
    """Answers each Converse call with the next scripted tool input (named for the tool the request
    offers), or raises, or stops without a tool call."""

    def __init__(self, inp: dict[str, Any], usage: dict[str, int], fail: str | None) -> None:
        self.inp, self.usage, self.fail = inp, usage, fail

    def converse(self, **kwargs: Any) -> Any:
        if self.fail == "raise":
            raise RuntimeError("throttled")
        name = kwargs["toolConfig"]["tools"][0]["toolSpec"]["name"]
        inp = dict(self.inp)
        if name == GENERATIVE_TOOL_NAME:
            inp.update(say=inp.get("value"), say_lang="en-US")
        stop = "end_turn" if self.fail == "refusal" else "tool_use"
        assert name in (TOOL_NAME, GENERATIVE_TOOL_NAME)
        return {"output": {"message": {"role": "assistant", "content": [
                    {"toolUse": {"toolUseId": "t0", "name": name, "input": inp}}]}},
                "stopReason": stop, "usage": self.usage}


@st.composite
def turn(draw: st.DrawFn, t: str) -> dict[str, Any]:
    value, said = draw(said_value(t))
    filler = draw(st.sampled_from(["", "um", "hold on", "it's", "sorry"]))
    words = draw(st.lists(st.text("abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=8), max_size=3))
    speech = " ".join(w for w in [filler, said, *words] if w)
    # Another value of the type's form, mostly not said: a near miss.
    other = draw(said_value(t))[0]
    proposed = draw(st.one_of(st.none(), st.just(value), st.just(other),
                              st.sampled_from(words or ["thing"]), st.text(max_size=8),
                              st.just(said[:12])))
    inp = {"kind": draw(st.sampled_from(RESOLVER_KINDS)), "value": proposed,
           "candidates": draw(st.lists(st.sampled_from([value, "red", "purple", *words]), max_size=3)),
           "slot": draw(st.sampled_from([None, "zip", "ssn4", SLOT_NAME[t], *(words or ["pin"])])),
           "reply": draw(st.sampled_from([None, "yes", "no"]))}
    usage = {k: draw(st.integers(0, 20000)) for k in
             ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")}
    keyed = value if t in ("digits", "phone") and draw(st.integers(0, 4)) == 0 else None
    refs = tuple(CollectedRef(name=n, slot_type="digits", scope="current", at_api_call=0,
                              verified=False, held=True) for n in FACTORS if draw(st.booleans()))
    return {"value": value, "speech": None if keyed else speech, "digits": keyed, "inp": inp,
            "usage": usage, "fail": draw(st.sampled_from([None] * 6 + ["raise", "refusal"])),
            "mode": draw(st.sampled_from(["deterministic", "assisted", "assisted", "generative"])),
            "sensitive": draw(st.booleans()), "debug": draw(st.booleans()), "refs": refs,
            "flow": draw(st.sampled_from(["login", "stepup"])), "words": words}


def _vocabulary(names: set[str]) -> set[str]:
    """Every word a closed-set field may hold, split at underscores (a secret equal to one of them
    can't be told from the code itself)."""
    out: set[str] = set()
    for s in (*STAGES, *ACTIONS, *MATCHES, *MODEL_OUTCOMES, *RESOLVER_KINDS, *GROUND_REASONS,
              *names, "deterministic", "assisted", "generative", "login", "stepup"):
        out.add(s)
        out.update(s.split("_"))
    return out


def _collect(t: str, c: dict[str, Any], settings_: dict[str, SlotSettings]) -> Step:
    asked = SLOT_NAME[t]
    snap = FlowSnapshot(flow=c["flow"], slot=asked, use=use_id(c["flow"], asked),
                        collected=c["refs"], owned=frozenset({*FACTORS, asked}),
                        modes={n: {"configured": c["mode"], "source": "test", "ceiling": c["mode"],
                                   "effective": c["mode"], "capped": None} for n in settings_})
    client = StubBedrock(c["inp"], c["usage"], c["fail"])
    return collect(Answer(digits=c["digits"], speech=c["speech"], confidence=0.9), snap,
                   _view(settings_, "generative", c["debug"]),
                   resolver=BedrockResolver(lambda _b: client))


def test_generator_reaches_the_resolver_and_every_grounding_reason() -> None:
    """The generated turns reach the resolver (with its telemetry) and the deterministic stages,
    and give every grounding reason, so the property isn't vacuous for any of them."""
    stages: set[str] = set()
    reasons: set[str] = set()
    hashed: list[bool] = []

    # Fixed draws: the check is about the generator's reach, so it must not depend on the luck of a run.
    @settings(max_examples=1200, deadline=None, database=None, derandomize=True)
    @given(t=st.sampled_from(sorted(DECLS)), data=st.data())
    def run(t: str, data: st.DataObject) -> None:
        c = data.draw(turn(t))
        tf = _collect(t, c, _settings(t, c["sensitive"])).log.trace_fields()
        stages.add(tf["stage"])
        if tf["grounding"] is not None:
            reasons.add(tf["grounding"])
        hashed.append(tf["system_text_hash"] is not None)

    run()
    assert {"keypad", "parse", "resolver", "none"} <= stages, stages
    assert reasons == set(GROUND_REASONS), set(GROUND_REASONS) - reasons
    assert any(hashed)


@pytest.mark.parametrize("t", sorted(DECLS))
@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_no_trace_holds_words_or_values(t: str, data: st.DataObject) -> None:
    c = data.draw(turn(t))
    settings_ = _settings(t, c["sensitive"])
    asked = SLOT_NAME[t]
    step = _collect(t, c, settings_)
    tf = step.log.trace_fields()

    # The same fields every time (the writer adds the call).
    assert set(tf) == R14_FIELDS - {"call_sid"}
    # Every string from a closed set; everything else a count, a flag or None.
    names = set(settings_)
    assert tf["flow"] == c["flow"] and tf["slot"] == asked and tf["use"] == use_id(c["flow"], asked)
    assert tf["effective_mode"] in ("deterministic", "assisted", "generative")
    assert tf["stage"] in STAGES and tf["match"] in MATCHES and tf["model"] in MODEL_OUTCOMES
    assert tf["model_kind"] in (None, *RESOLVER_KINDS)
    assert tf["grounding"] in (None, *GROUND_REASONS)
    assert tf["action"] in ACTIONS
    assert tf["correction_target"] is None or tf["correction_target"] in names
    assert tf["system_text_hash"] is None or tf["system_text_hash"] in HASHES
    assert tf["value_valid"] in (None, True, False)
    for k in COUNTS:
        assert tf[k] is None or (isinstance(tf[k], int) and not isinstance(tf[k], bool)), k
    # Debug content reaches the resolution only when asked for, and the trace never.
    if not c["debug"]:
        assert step.resolution.debug is None
    # No value and nothing the model proposed, by leak scan over what's left.
    vocab = _vocabulary(names)
    secrets = {c["value"], *c["words"], *(v for v in c["inp"]["candidates"]),
               *(v for v in (c["inp"]["value"], c["inp"]["slot"]) if isinstance(v, str))}
    secrets = {s for s in secrets if len(s.strip()) >= 2 and s.casefold() not in vocab}
    if not secrets:
        return
    # The string values (not the field names; counts and flags are checked above), the checked
    # hash left out.
    text = " | ".join(v for k, v in tf.items() if isinstance(v, str) and k != "system_text_hash")
    patterns = compile_values(secrets)
    assert not leaks(patterns, text), explain(patterns, text)
