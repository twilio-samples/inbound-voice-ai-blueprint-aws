"""Read-back of amounts, counts and dates the resolver found, over generated turns and settings.

- A resolver value that needs confirming (inferred, unless ``confirm: never``; a model exact
  value with ``confirm: always``) is never accepted on that turn: it is read back, or, for a
  sensitive slot, the slot is asked again.
- A sensitive value is never read back.
- The value read back is the grounded value, and the pending read-back seals exactly it.
- Only a deterministic yes (keypad or listed words) confirms a pending value read-back; a model
  yes never does.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.slot_policy import SlotSettings
from owlbank.slots.dialog import Accept, ReadBack, Reask, Turn, decide
from owlbank.slots.types import Decl, Pending, Resolution

TYPES: dict[str, tuple[dict[str, Any], st.SearchStrategy[str]]] = {
    "currency": ({"min": "1", "max": "5000", "currency": "USD"},
                 st.integers(100, 500000).map(lambda c: f"{Decimal(c) / 100:.2f}")),
    "number": ({"min": 1, "max": 500}, st.integers(1, 500).map(str)),
    "date": ({"min": "2026-10-12", "max": "2027-01-31"},
             st.integers(0, 111).map(lambda d: (date(2026, 10, 12) + timedelta(days=d)).isoformat())),
}
SOURCES = st.sampled_from(["dtmf", "speech", "model"])


@st.composite
def slots(draw: st.DrawFn) -> tuple[SlotSettings, str]:
    t = draw(st.sampled_from(sorted(TYPES)))
    constraints, values = TYPES[t]
    s = SlotSettings(name="slot", decl=Decl(t, constraints, max_retries=2), is_factor=False,
                     sensitive=draw(st.booleans()),
                     confirm=draw(st.sampled_from(["never", "when_inferred", "always"])))
    return s, draw(values)


def turn(s: SlotSettings, pending: Pending | None = None) -> Turn:
    return Turn(slot=s, mode="assisted", tries={s.name: 1 if pending else 0}, pending=pending,
                collected=(), earlier_strikes=0, owned=frozenset({s.name}), settings={},
                caller_options={})


def answer(match: str, source: str, value: str) -> Resolution:
    if source == "model":
        return Resolution(match=match, source="model", value=value, model="ok")  # type: ignore[arg-type]
    return Resolution(match="exact", source=source, value=value)  # type: ignore[arg-type]


@settings(max_examples=400, deadline=None)
@given(slot=slots(), match=st.sampled_from(["exact", "inferred"]), source=SOURCES)
def test_a_resolver_value_needing_confirmation_is_read_back_or_asked_again(
        slot: tuple[SlotSettings, str], match: str, source: str) -> None:
    s, value = slot
    res = answer(match, source, value)
    action, nxt = decide(turn(s), res, known=(), caller=())
    needs = res.source == "model" and (
        (res.match == "inferred" and s.confirm != "never") or (res.match == "exact" and s.confirm == "always"))
    if not needs:
        assert action == Accept("slot", value)
    elif s.sensitive:
        assert action == Reask("prompt", "slot") and nxt.pending is None
    else:
        assert isinstance(action, ReadBack) and action.kind == "confirm_value"
        assert (action.slot, action.value) == ("slot", value)
        assert nxt.pending == Pending("confirm_value", "slot", sealed_value=value)
    if s.sensitive:
        assert not isinstance(action, ReadBack)


@settings(max_examples=400, deadline=None)
@given(slot=slots(), reply_source=st.sampled_from(["dtmf", "speech", "model"]))
def test_only_a_deterministic_yes_confirms_a_value_read_back(slot: tuple[SlotSettings, str],
                                                             reply_source: str) -> None:
    s, value = slot
    p = Pending("confirm_value", "slot", sealed_value=value)
    action, nxt = decide(turn(s, p), answer("exact", reply_source, "yes"), known=(), caller=())
    if reply_source == "model":
        assert action == Reask("slot.followup.no_match", "slot") and nxt.pending == p
    else:
        assert action == Accept("slot", value)
