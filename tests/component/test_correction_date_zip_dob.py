"""A correction of a date factor while another date factor is asked.

A test policy needs a date, the ZIP and a date of birth for level 1. The date and the ZIP are held,
sealed, while the date of birth is asked; correcting the date at the date-of-birth prompt replaces
the held date and gives the acknowledgement (the new date in its spoken form) and the date-of-birth
question in one response. The auth service is a fake: no ``verify`` happens before the last factor,
and the correction never causes one.
"""

from __future__ import annotations

from typing import Any

from owlbank import segments
from owlbank.slots import FakeResolver, ResolverOutput
from tests.component.test_frontdoor_support import THOMAS, Harness, build, says, sid

DATE_PROMPT = "Please enter the date on your last statement."
DOB_PROMPT = "Please enter your date of birth."
DATE_FIRST = "03042026"     # keypad MMDDYYYY: March 4, 2026
DATE_FIXED = "2026-03-05"


def _policy(doc: dict[str, Any]) -> None:
    for name in ("date", "dob"):
        doc["factors"][name] = {"slotType": "date", "labelKey": f"label.{name}", "maxRetries": 2,
                                "channel": "dtmf"}
        doc["slotUses"][f"login.{name}"] = {"slot": name, "prompts": {"initial": f"factor.{name}"}}
        doc["slots"][name] = {"sensitive": False, "keypad_only": False, "barge_in": True,
                              "confirm": "when_inferred", "declinable": False}
    order = ["ani_match", "date", "zip", "dob"]
    doc["levels"] = {"1": order, "2": [*order, "ssn4"], "3": [*order, "ssn4", "otp"]}


def _catalog(doc: dict[str, Any]) -> None:
    texts = {"factor.date": (DATE_PROMPT, "Ingrese la fecha de su último estado de cuenta."),
             "factor.dob": (DOB_PROMPT, "Ingrese su fecha de nacimiento."),
             "label.date": ("statement date", "fecha del estado de cuenta"),
             "label.dob": ("date of birth", "fecha de nacimiento")}
    for key, (en, es) in texts.items():
        doc["entries"].append({"key": key, "lang": "en-US", "text": en})
        doc["entries"].append({"key": key, "lang": "es-US", "text": es})


def _fake_auth(h: Harness) -> list[str]:
    """The auth service as a fake: ``precheck`` from the real one, everything else refused. Returns
    the ops it was asked for."""
    real = h.lam.functions["owlbank-auth"]
    ops: list[str] = []

    def auth(event: dict[str, Any]) -> dict[str, Any]:
        ops.append(str(event.get("op", "verify")))
        if event.get("op") == "precheck":
            return real(event)
        return {"ok": False, "error": "not_in_this_test"}

    h.lam.functions["owlbank-auth"] = auth  # type: ignore[index]
    return ops


def held(h: Harness, call: str) -> dict[str, str]:
    raw = (h.session(call).flow or {}).get("held") or {}
    return {k: h.sealer.unseal(v, call_sid=call) for k, v in raw.items()}


def test_correcting_the_date_at_the_dob_prompt_acknowledges_it_and_asks_the_dob_in_one_response():
    h = build(resolver=FakeResolver([ResolverOutput(kind="correction", slot="date", value=DATE_FIXED)]),
              policy_edit=_policy, catalog_edit=_catalog)
    ops = _fake_auth(h)
    call = sid(31)
    try:
        h.xml("incoming", call, From=THOMAS, To="+12025550100", CallStatus="ringing")
        assert says(h.xml("language", call, Digits=""))[-1] == DATE_PROMPT
        assert says(h.factor(call, DATE_FIRST))[-1].startswith("Please say or enter your five-digit ZIP")
        assert says(h.factor(call, "94105")) == ["Got it.", DOB_PROMPT]
        assert held(h, call) == {"date": "2026-03-04", "zip": "94105"}

        r = h.xml("factor", call, SpeechResult="sorry, the statement date was March 5th",
                  Confidence="0.9")

        assert says(r) == ["Okay, I've changed that to March 5, 2026.", DOB_PROMPT]
        assert held(h, call) == {"date": DATE_FIXED, "zip": "94105"}
        assert "verify" not in ops
        events = [e for e in h.journal(call) if e["type"] == "slot_resolution"]
        assert events[-1]["correction"] is True and events[-1]["slot"] == "date"
        assert events[-1]["correction_of"] == "dob"
    finally:
        segments.clear_sensitive(call)
