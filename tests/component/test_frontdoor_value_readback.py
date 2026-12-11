"""Value read-back in the front door.

A factor declared as an amount or a date, not sensitive and ``confirm: when_inferred``: a value
the resolver inferred is read back with ``slot.readback_value`` in the caller's language and its
type's spoken form, sealed while pending. A deterministic yes then submits it for verification.
"""

from __future__ import annotations

import json

import pytest

from owlbank.policy import Policy
from owlbank.slots import FakeResolver, ResolverOutput
from owlbank.slots.types.currency import CurrencyType
from tests.component.test_frontdoor_support import DATA, THOMAS, Harness, build, says, sid


def _h(out: ResolverOutput, slot_type: str, constraints: dict[str, object]) -> Harness:
    h = build(resolver=FakeResolver([out]))
    raw = json.loads((DATA / "policy.json").read_text())
    raw["factors"]["zip"].update(slotType=slot_type, constraints=constraints)
    h.app.d.policy = Policy.from_dict(raw)
    return h


def _speak(h: Harness, call: str, text: str):
    return h.xml("factor", call, SpeechResult=text, Confidence="0.9")


def verifies(h: Harness) -> int:
    return h.lam.ops().count("verify")


def test_an_inferred_amount_is_read_back_in_english_then_yes_submits_it() -> None:
    h = _h(ResolverOutput(kind="inferred", value="120"), "currency",
           {"min": "1", "max": "5000", "currency": "USD"})
    call = sid(1)
    h.start(call, THOMAS)
    root = _speak(h, call, "let's do like a hundred and twenty bucks")
    (text,) = says(root)
    assert text == "Did you mean 120 dollars?"
    assert verifies(h) == 0
    flow = h.session(call).flow
    assert flow["pending"]["kind"] == "confirm_value"
    assert "120.00" not in json.dumps(flow)                    # sealed
    _speak(h, call, "yes please go ahead")
    assert verifies(h) == 1


def test_an_inferred_date_is_read_back_in_spanish_then_keypad_one_submits_it() -> None:
    h = _h(ResolverOutput(kind="inferred", value="2026-11-15"), "date",
           {"min": "2026-01-01", "max": "2027-12-31"})
    call = sid(2)
    h.start(call, THOMAS, lang_digit="2")
    root = _speak(h, call, "pues el quince de noviembre creo")
    (text,) = says(root)
    assert text.startswith("¿Quiso decir ") and "noviembre" in text
    flow = h.session(call).flow
    assert flow["pending"]["kind"] == "confirm_value"
    assert "2026-11-15" not in json.dumps(flow)
    h.xml("factor", call, Digits="1")
    assert verifies(h) == 1


def test_a_value_its_type_does_not_read_back_is_asked_again_and_a_one_never_confirms_it(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed: when the type gives no read-back (a sensitive value arriving anyway), the
    slot's prompt is asked again as a plain question, nothing is left pending, and a keypad 1
    is an answer to that question (here below the minimum), never a yes to the unspoken value."""
    monkeypatch.setattr(CurrencyType, "readback", lambda *_a, **_k: None)
    h = _h(ResolverOutput(kind="inferred", value="120"), "currency",
           {"min": "5", "max": "5000", "currency": "USD"})
    call = sid(3)
    prompt = says(h.start(call, THOMAS))[-1]
    root = _speak(h, call, "let's do like a hundred and twenty bucks")
    assert says(root) == [prompt]
    assert h.session(call).flow["pending"] is None
    h.xml("factor", call, Digits="1")
    assert verifies(h) == 0
