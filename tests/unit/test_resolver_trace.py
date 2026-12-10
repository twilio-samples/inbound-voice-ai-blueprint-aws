"""``scripts/resolver_trace.py``: one call's ``slot_trace`` lines, and resolver cases drafted from
the debug ones.

Offline: the log lines are recorded from the real front door (debug content on, a stub Bedrock
client) through the production JSON formatter and its scrubs, then served by a fake CloudWatch Logs
client that pages them as ``FilterLogEvents`` does. Every number is in a fictional range.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from owlbank import obs, segments
from owlbank.slots import BedrockResolver, cases
from scripts import resolver_trace as rt
from scripts._common import ScriptError
from tests.component.test_frontdoor_support import NOBODY, TEST_FACTORS, THOMAS, build, sid
from tests.unit.test_resolver import StubClient, response, tool_input

ZIP = TEST_FACTORS["C-1001"]["zip"]
NOW = 1_765_270_000  # the fake client ignores the window; the script's "now" is fixed from it


class _Formatted(logging.Handler):
    """Every record as the production handler writes it: context, scrubs, then the JSON line."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.addFilter(obs.ContextFilter())
        self.addFilter(obs.ScrubFilter())
        self.setFormatter(obs.JsonFormatter())
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def _record(call: str, ani: str, answers: list[dict[str, str]], *, debug: bool = True) -> list[str]:
    """The front door's log lines for one call answering ``answers`` (webhook params)."""
    client = StubClient({**response(tool_input(kind="inferred", value=ZIP)),
                         "usage": {"inputTokens": 41, "outputTokens": 7}})
    h = build(resolver=BedrockResolver(lambda _b: client),  # type: ignore[arg-type]
              config_kw={"slot_debug": debug})
    handler = _Formatted()
    root = logging.getLogger()
    old = root.level
    root.setLevel(logging.DEBUG)
    root.addHandler(handler)
    try:
        h.start(call, ani)
        for params in answers:
            h.xml("factor", call, **params)
    finally:
        root.removeHandler(handler)
        root.setLevel(old)
        segments.clear_sensitive(call)
    return handler.lines


class FakeLogs:
    """``filter_log_events`` over recorded lines, ``page`` events per page, recording each call."""

    def __init__(self, lines: list[str], page: int = 2) -> None:
        self.events = [{"timestamp": NOW * 1000 + i, "message": m} for i, m in enumerate(lines)]
        self.page = page
        self.calls: list[dict[str, Any]] = []

    def filter_log_events(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(kw)
        start = int(kw.get("nextToken") or 0)
        chunk = self.events[start:start + self.page]
        out: dict[str, Any] = {"events": chunk}
        if start + self.page < len(self.events):
            out["nextToken"] = str(start + self.page)
        return out


@pytest.fixture(scope="module")
def recorded() -> tuple[str, list[str]]:
    call = sid(71)
    other = sid(72)
    lines = _record(call, THOMAS, [{"SpeechResult": "nine four, uh, one, hold on, zero five",
                                    "Confidence": "0.9"}])
    lines += _record(other, THOMAS, [{"Digits": ZIP}])  # another call: never read
    lines.append("START RequestId: 11111111-2222-3333-4444-555555555555 Version: 3")  # not JSON
    return call, lines


def _run(argv: list[str], logs: FakeLogs, capsys: Any) -> tuple[int, str, str]:
    from datetime import UTC, datetime
    code = rt.main(argv, logs=logs, now=datetime.fromtimestamp(NOW + 60, UTC))
    out = capsys.readouterr()
    return code, out.out, out.err


# ------------------------------------------------------------------------- reading


def test_the_filter_names_the_event_and_the_call() -> None:
    call = sid(1)
    assert rt.filter_pattern(call) == f'{{ ($.event = "slot_trace") && ($.call_sid = "{call}") }}'


@pytest.mark.parametrize("bad", ["", "CA123", 'CA" || $.x = "', "CA" + "-" * 32, sid(1) + "0"])
def test_a_malformed_call_sid_is_refused_before_any_call(bad: str, capsys: Any) -> None:
    logs = FakeLogs([])
    code, _out, err = _run([bad], logs, capsys)
    assert code == 2 and "CallSid" in err
    assert logs.calls == []
    with pytest.raises(ScriptError):
        rt.filter_pattern(bad)


def test_every_page_is_read_from_the_front_doors_log_group(recorded: tuple[str, list[str]],
                                                            capsys: Any) -> None:
    call, lines = recorded
    logs = FakeLogs(lines, page=3)
    code, _out, _err = _run([call, "--hours", "2"], logs, capsys)
    assert code == 0
    assert len(logs.calls) == -(-len(lines) // 3)
    first = logs.calls[0]
    assert first["logGroupName"] == "/owlbank/lambda/frontdoor"
    assert first["filterPattern"] == rt.filter_pattern(call)
    assert first["endTime"] - first["startTime"] == 2 * 3600 * 1000


def test_only_the_calls_trace_lines_are_printed_in_order(recorded: tuple[str, list[str]],
                                                         capsys: Any) -> None:
    call, lines = recorded
    code, out, err = _run([call], FakeLogs(lines), capsys)
    assert code == 0
    printed = [json.loads(line) for line in out.splitlines()]
    assert printed and all(p["event"] == "slot_trace" and p["call_sid"] == call for p in printed)
    assert [p["slot"] for p in printed] == ["zip"]
    assert printed[0]["debug"] is True
    assert "1 slot_trace lines, 1 with debug content" in err


# ------------------------------------------------------------------------- drafting


def test_drafts_from_debug_lines_validate_against_the_cases_schema(
        recorded: tuple[str, list[str]]) -> None:
    call, lines = recorded
    parsed = rt.parse_lines(FakeLogs(lines).events, call)
    doc = rt.draft_file(parsed, call, template=cases.load())
    assert doc is not None
    cf = cases.parse(doc)
    (case,) = cf.cases
    assert case.slot == "zip" and case.lang == "en-US"
    assert case.utterance == "nine four, uh, one, hold on, zero five"
    assert case.question.strip() and case.question != "(not logged)"
    # Every expectation is left for the owner: a placeholder kind, nothing expected, tagged draft.
    assert (case.expect_kind, case.expect_value, case.expect_target) == ("none", None, None)
    assert case.should_not_accept is False and case.tags == ("draft",)
    assert cf.thresholds == cases.load().thresholds
    assert case.id.startswith("trace-")
    cases.check_fictional(cf)


def test_nothing_is_written_without_out(recorded: tuple[str, list[str]], capsys: Any,
                                        tmp_path: Path, monkeypatch: Any) -> None:
    call, lines = recorded
    monkeypatch.chdir(tmp_path)
    code, _out, err = _run([call], FakeLogs(lines), capsys)
    assert code == 0 and "pass --out" in err
    assert list(tmp_path.iterdir()) == []


def test_out_writes_the_drafts(recorded: tuple[str, list[str]], capsys: Any, tmp_path: Path) -> None:
    call, lines = recorded
    target = tmp_path / "drafts.json"
    code, _out, err = _run([call, "--out", str(target)], FakeLogs(lines), capsys)
    assert code == 0 and str(target) in err
    cf = cases.parse(json.loads(target.read_text()))
    assert [c.slot for c in cf.cases] == ["zip"]


def test_out_never_writes_into_the_committed_data_folder(recorded: tuple[str, list[str]],
                                                        capsys: Any, monkeypatch: Any,
                                                        tmp_path: Path) -> None:
    call, lines = recorded
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(rt, "_SHIPPED_DATA", data.resolve())
    target = data / "resolver_cases.json"
    code, _out, err = _run([call, "--out", str(target)], FakeLogs(lines), capsys)
    assert code == 2 and "can't be inside" in err
    assert not target.exists()


def test_a_debug_line_the_schema_refuses_ends_with_an_error_not_a_traceback(capsys: Any,
                                                                            tmp_path: Path) -> None:
    call = sid(76)
    line = {"event": "slot_trace", "call_sid": call, "slot": "zip", "debug": True,
            "ts": "2026-12-09T10:00:00.000Z",
            "debug_request": {"language": "not a tag", "question": "What is your ZIP code?",
                              "collected": []},
            "debug_utterance": "nine four one oh five",
            "debug_reply": {"role": "assistant", "content": []}}
    target = tmp_path / "drafts.json"
    code, _out, err = _run([call, "--out", str(target)], FakeLogs([json.dumps(line)]), capsys)
    assert code == 2 and err.startswith("error: ")
    assert not target.exists()


def test_lines_without_debug_content_draft_nothing(capsys: Any, tmp_path: Path) -> None:
    call = sid(73)
    lines = _record(call, THOMAS, [{"SpeechResult": "nine four one oh five", "Confidence": "0.9"}],
                    debug=False)
    target = tmp_path / "drafts.json"
    code, out, err = _run([call, "--out", str(target)], FakeLogs(lines), capsys)
    assert code == 0 and out.strip()
    assert all("debug" not in json.loads(line) for line in out.splitlines())
    assert "no cases to draft" in err
    assert not target.exists()


def test_a_keyed_phone_draft_keeps_the_collected_slots_unverified(capsys: Any) -> None:
    call = sid(74)
    lines = _record(call, NOBODY, [{"Digits": "2025550101"},
                                   {"SpeechResult": "nine four one, hold on, oh five", "Confidence": "0.9"}])
    parsed = rt.parse_lines(FakeLogs(lines).events, call)
    doc = rt.draft_file(parsed, call, template=cases.load())
    if doc is None:
        pytest.skip("this flow decided every answer before the resolver")
    for case in cases.parse(doc).cases:
        assert all(r.verified is False for r in case.collected)


def test_a_long_number_outside_the_fictional_ranges_is_reported(capsys: Any) -> None:
    line = {"event": "slot_trace", "call_sid": sid(75), "slot": "zip", "debug": True,
            "ts": "2026-12-09T10:00:00.000Z",
            "debug_request": {"language": "en-US", "question": "What is your ZIP code?",
                              "collected": [{"name": "phone", "scope": "current"}]},
            "debug_utterance": "my reference is one two three four five six seven",
            "debug_reply": {"role": "assistant", "content": []}}
    doc = rt.draft_file([line], sid(75), template=cases.load())
    assert doc is not None
    assert rt.non_fictional(doc) == [doc["cases"][0]["id"]]
    fictional = {**line, "debug_utterance": "my number is two oh two five five five oh one oh one"}
    doc2 = rt.draft_file([fictional], sid(75), template=cases.load())
    assert doc2 is not None and rt.non_fictional(doc2) == []
    assert doc["today"] == "2026-12-09"
    assert doc["cases"][0]["collected"] == [{"slot": "phone", "scope": "current", "verified": False}]
