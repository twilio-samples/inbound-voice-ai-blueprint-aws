"""Properties of the slot hint: the one check, where a hint may go, and what the trace keeps of it.

* The check accepts exactly a non-blank text of at most 300 characters with no run of four or
  more digits, so no real value (a card's last four, a ZIP, a phone number) can sit in a hint.
* The slot policy loads a hint only when the check accepts it, and never echoes a refused one.
* An accepted hint goes only in the request's ``slot.hint`` for its own language: the system text
  is the same with or without it, and another language's call never sees it.
* The trace keeps whether a hint was sent and its SHA-256, never its text.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from owlbank.slot_policy import SlotSettings, load_slot
from owlbank.slots.resolver import (
    SYSTEM_PROMPT,
    build_request,
    build_user_text,
    request_payload,
    system_text,
    trace_fields,
)
from owlbank.slots.resolver_texts import MAX_HINT_CHARS, hint_problem
from owlbank.slots.types import Decl, ResolveContext

EN, ES = "en-US", "es-US"
ZIP_DEF: dict[str, Any] = {"slotType": "digits", "constraints": {"length": 5},
                           "labelKey": "factor.zip.label", "sensitive": False}
_RUN = re.compile(r"\d{4,}")

#: Words, spaces, punctuation and ASCII or other Unicode digits, so digit runs come up often.
_TEXT = st.text(alphabet=st.sampled_from(list("abc xyz,.-") + list("0123456789") + ["٣", "é", "\n"]),
                max_size=MAX_HINT_CHARS + 40)


def _ok(hint: str) -> bool:
    return bool(hint.strip()) and len(hint) <= MAX_HINT_CHARS and not _RUN.search(hint)


def _ctx() -> ResolveContext:
    return ResolveContext(question_text="What is your ZIP code?", labels={"zip": "ZIP code"},
                          commands={}, known_options=(), caller_options=(), collected=(),
                          pending=None, budget_ms=1500)


def _slot(hints: dict[str, str]) -> SlotSettings:
    return SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True,
                        sensitive=False, resolver_hint=hints)


@given(_TEXT)
def test_the_check_accepts_exactly_short_non_blank_text_without_four_digits(hint: str) -> None:
    assert (hint_problem(hint) is None) == _ok(hint)


@given(st.one_of(st.none(), st.integers(), st.lists(st.text(max_size=3), max_size=2)))
def test_the_check_refuses_anything_but_a_string(value: object) -> None:
    assert hint_problem(value) is not None


@given(_TEXT)
def test_the_policy_loads_a_hint_only_when_the_check_accepts_it(hint: str) -> None:
    settings, errors = load_slot("zip", {"resolverHint": {EN: hint}}, factor_def=ZIP_DEF, langs=(EN, ES))
    assert settings is not None
    if _ok(hint):
        assert settings.resolver_hint == {EN: hint} and not errors
    else:
        assert settings.resolver_hint == {} and errors
        if len(hint.strip()) >= 4:
            assert all(hint not in str(e) for e in errors)


@given(_TEXT.filter(_ok))
def test_a_hint_goes_only_in_slot_hint_for_its_language(hint: str) -> None:
    req = build_request(_slot({EN: hint}), _ctx(), lang=EN, utterance="nine four one")
    payload = request_payload(req)
    assert payload["slot"]["hint"] == hint
    bare = request_payload(build_request(_slot({}), _ctx(), lang=EN, utterance="nine four one"))
    del payload["slot"]["hint"]
    assert payload == bare
    payload = request_payload(req)
    assert json.loads(build_user_text(req).split("\n\nCaller reply:\n")[0].removeprefix("Request:\n")) \
        == payload
    other = build_request(_slot({EN: hint}), _ctx(), lang=ES, utterance="nueve cuatro uno")
    assert other.hint is None and "hint" not in request_payload(other)["slot"]
    # The system text takes no request: the same for every hint.
    assert system_text(False) == SYSTEM_PROMPT


@given(st.one_of(st.none(), _TEXT.filter(_ok)))
def test_the_trace_keeps_whether_a_hint_was_sent_and_its_hash_only(hint: str | None) -> None:
    trace = trace_fields(latency_ms=12, system_hash="0" * 64, hint=hint)
    assert trace["hint_set"] is bool(hint)
    if hint:
        assert trace["hint_sha256"] == hashlib.sha256(hint.encode("utf-8")).hexdigest()
    else:
        assert trace["hint_sha256"] is None
    words = [w for w in re.split(r"[\s,.\-]+", hint or "") if len(w) >= 3 and re.search(r"[^0-9a-f]", w)]
    dumped = json.dumps(trace, ensure_ascii=False)
    assert not any(w in dumped for w in words)
