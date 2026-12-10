"""Debug content in ``slot_trace``: the front door's side of ``slotDebug``.

* ``OWLBANK_SLOT_DEBUG=1`` is acted on only with ``OWLBANK_STAGE=dev``, with a WARN at INIT. Set at
  any other stage, with no stage, or to another value, it is ignored with an ERROR. Unset, nothing
  is logged. Neither value is echoed.
* With debug on, the collector is asked for debug content, and the ``slot_trace`` line of a
  resolver call carries ``debug: true`` with the request, the caller's words and the model's reply.
  With it off, the line holds none of them even if the resolution carries debug content.

No AWS calls: a stub Bedrock client returns scripted Converse responses.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import pytest

from lambdas.frontdoor import slotflow
from lambdas.frontdoor.app import SLOT_DEBUG_ENV, STAGE_ENV, FrontDoorConfig, slot_debug_from_env
from owlbank import segments
from owlbank.slots import BedrockResolver
from tests.component.test_frontdoor_support import TEST_FACTORS, THOMAS, build, sid
from tests.logutil import fields
from tests.unit.test_resolver import StubClient, response, tool_input
from tests.unit.test_slot_trace import R14_FIELDS

ZIP = TEST_FACTORS["C-1001"]["zip"]
RELAY = {"OWLBANK_RELAY_WS_URL": "wss://bridge.example.com/ws"}
SAID = "nine four, uh, one, hold on, zero five"
DEBUG_FIELDS = frozenset({"debug", "debug_request", "debug_utterance", "debug_reply"})


def _events(records: list[logging.LogRecord], name: str) -> list[logging.LogRecord]:
    return [r for r in records if getattr(r, "event", None) == name]


# ------------------------------------------------------------------------- reading the setting


def test_on_at_dev_with_a_warn(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    cfg = FrontDoorConfig.from_env({**RELAY, SLOT_DEBUG_ENV: "1", STAGE_ENV: "dev"})
    assert cfg.slot_debug is True
    (rec,) = _events(caplog.records, "slot_debug_on")
    assert rec.levelno == logging.WARNING
    assert not _events(caplog.records, "slot_debug_refused")


@pytest.mark.parametrize("stage", ["prod", "test", "", "staging", "DEV"])
def test_ignored_at_any_other_stage_with_an_error(caplog, stage: str) -> None:
    caplog.set_level(logging.DEBUG)
    env = {**RELAY, SLOT_DEBUG_ENV: "1"}
    if stage:
        env[STAGE_ENV] = stage
    assert FrontDoorConfig.from_env(env).slot_debug is False
    (rec,) = _events(caplog.records, "slot_debug_refused")
    assert rec.levelno == logging.ERROR
    assert fields(rec)["reason"] == "stage" and fields(rec)["decision"] == "ignored"
    assert fields(rec)["stage"] in ("prod", "test", "other")
    assert not _events(caplog.records, "slot_debug_on")


@pytest.mark.parametrize("raw", ["true", "yes", "on", "2"])
def test_another_value_is_ignored_with_an_error(caplog, raw: str) -> None:
    caplog.set_level(logging.DEBUG)
    assert slot_debug_from_env({SLOT_DEBUG_ENV: raw, STAGE_ENV: "dev"}) is False
    (rec,) = _events(caplog.records, "slot_debug_refused")
    assert rec.levelno == logging.ERROR and fields(rec)["reason"] == "value"
    assert raw not in rec.getMessage() and raw not in str(fields(rec).values())


@pytest.mark.parametrize("env", [{}, {SLOT_DEBUG_ENV: ""}, {SLOT_DEBUG_ENV: " ", STAGE_ENV: "dev"},
                                 {STAGE_ENV: "dev"}])
def test_unset_is_off_and_silent(caplog, env: dict[str, str]) -> None:
    caplog.set_level(logging.DEBUG)
    assert FrontDoorConfig.from_env({**RELAY, **env}).slot_debug is False
    assert not _events(caplog.records, "slot_debug_on")
    assert not _events(caplog.records, "slot_debug_refused")


def test_the_code_default_is_off() -> None:
    assert FrontDoorConfig(relay_ws_url="wss://bridge.example.com/ws").slot_debug is False


# ------------------------------------------------------------------------- the trace line


def _resolver_turn(caplog, *, debug: bool, monkeypatch: Any = None, force_view: bool = False
                   ) -> tuple[dict[str, Any], list[logging.LogRecord], StubClient]:
    caplog.set_level(logging.DEBUG)
    client = StubClient({**response(tool_input(kind="inferred", value=ZIP)),
                         "usage": {"inputTokens": 41, "outputTokens": 7}})
    resolver = BedrockResolver(lambda _budget: client)
    if force_view:  # the collector asked for debug content whatever the setting
        real = slotflow.SlotFlow.view
        monkeypatch.setattr(slotflow.SlotFlow, "view",
                            lambda self, *a, **k: replace(real(self, *a, **k), debug=True))
    h = build(resolver=resolver, config_kw={"slot_debug": debug})  # type: ignore[arg-type]
    call = sid(61)
    h.start(call, THOMAS)
    caplog.clear()
    try:
        h.xml("factor", call, SpeechResult=SAID, Confidence="0.9")
    finally:
        segments.clear_sensitive(call)
    (rec,) = _events(caplog.records, "slot_trace")
    return fields(rec), list(caplog.records), client


def test_debug_on_adds_the_request_words_and_reply_to_slot_trace_only(caplog) -> None:
    trace, records, client = _resolver_turn(caplog, debug=True)
    assert client.calls, "the resolver ran on this turn"
    assert set(trace) - {"event"} == R14_FIELDS | DEBUG_FIELDS
    assert trace["debug"] is True
    assert trace["debug_utterance"] == SAID
    assert trace["debug_request"]["slot"]["name"] == "zip"
    assert trace["debug_request"]["language"] == "en-US"
    (use,) = [b["toolUse"] for b in trace["debug_reply"]["content"] if "toolUse" in b]
    assert use["input"]["kind"] == "inferred"
    # No other line carries a debug field or the caller's words as sent to the resolver.
    for r in records:
        if getattr(r, "event", None) == "slot_trace":
            continue
        assert not DEBUG_FIELDS & set(fields(r)), r.getMessage()


def test_debug_on_asks_the_collector_for_it(caplog, monkeypatch) -> None:
    seen: list[bool] = []
    real = slotflow.collector.collect

    def spy(answer: Any, snap: Any, view: Any, **k: Any) -> Any:
        seen.append(view.debug)
        return real(answer, snap, view, **k)

    monkeypatch.setattr(slotflow.collector, "collect", spy)
    _resolver_turn(caplog, debug=True)
    assert seen == [True]


def test_debug_off_writes_no_debug_field_even_when_the_resolution_has_it(caplog, monkeypatch) -> None:
    trace, _records, client = _resolver_turn(caplog, debug=False, monkeypatch=monkeypatch,
                                             force_view=True)
    assert client.calls
    assert set(trace) - {"event"} == R14_FIELDS
    assert SAID not in str(trace)


def test_a_turn_without_a_resolver_call_has_no_debug_field(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    client = StubClient(response(tool_input(kind="inferred", value=ZIP)))
    h = build(resolver=BedrockResolver(lambda _b: client),  # type: ignore[arg-type]
              config_kw={"slot_debug": True})
    call = sid(62)
    h.start(call, THOMAS)
    caplog.clear()
    try:
        h.factor(call, ZIP)  # keypad: decided before the resolver
    finally:
        segments.clear_sensitive(call)
    (rec,) = _events(caplog.records, "slot_trace")
    assert client.calls == []
    assert set(fields(rec)) - {"event"} == R14_FIELDS
