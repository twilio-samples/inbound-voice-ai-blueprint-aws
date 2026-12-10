"""``notFuture`` holds on every path that canonicalizes a date: the dialog's acceptance of a
resolution, a correction of another slot, and the date type itself. The call's date comes from the
caller of ``decide``; no date means every date is in the future (fail closed)."""

from __future__ import annotations

from datetime import date

from owlbank.slot_policy import SlotSettings
from owlbank.slots.dialog import Accept, ApplyCorrection, Turn, decide
from owlbank.slots.types import CollectedSlot, Decl, Resolution
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.registry import REGISTRY

TODAY = date(2026, 12, 9)
DOB = SlotSettings(name="dob", decl=Decl("date", {"notFuture": True, "requireYear": True}),
                   is_factor=True, sensitive=False, confirm="never")


def _turn(*, today: date = TODAY, current: SlotSettings = DOB, target: SlotSettings | None = None) -> Turn:
    coll = () if target is None else (CollectedSlot(
        name=target.name, slot_type="date", label="d", scope="current", verified=False),)
    return Turn(slot=current, mode="assisted", tries={}, pending=None, collected=coll,
                earlier_strikes=0, owned=frozenset({current.name, *(c.name for c in coll)}),
                settings={} if target is None else {target.name: target}, today=today)


def _exact(value: str) -> Resolution:
    return Resolution(match="exact", source="model", value=value, model="ok")


def test_a_future_date_is_refused_when_the_dialog_accepts_an_answer() -> None:
    action, _ = decide(_turn(), _exact("2027-01-01"), known=(), caller=())
    assert not isinstance(action, Accept)


def test_a_past_date_is_accepted_when_the_dialog_accepts_an_answer() -> None:
    action, _ = decide(_turn(), _exact("1985-03-05"), known=(), caller=())
    assert action == Accept("dob", "1985-03-05")


def test_the_call_date_decides_whether_a_date_is_future() -> None:
    day = _exact("2026-12-09")
    assert isinstance(decide(_turn(today=TODAY), day, known=(), caller=())[0], Accept)
    assert not isinstance(decide(_turn(today=date(2026, 12, 8)), day, known=(), caller=())[0], Accept)


def test_a_future_date_is_refused_as_the_correction_of_another_slot() -> None:
    other = SlotSettings(name="zip", decl=Decl("digits", {"length": 5}), is_factor=True,
                         sensitive=False)
    corr = Resolution(match="correction", source="model", value="2027-01-01", target="dob", model="ok")
    t = _turn(current=other, target=DOB)
    action, _ = decide(t, corr, known=(), caller=())
    assert not isinstance(action, ApplyCorrection)
    ok = Resolution(match="correction", source="model", value="1985-03-05", target="dob", model="ok")
    assert isinstance(decide(t, ok, known=(), caller=())[0], ApplyCorrection)


def test_the_date_type_enforces_not_future_for_any_call_date() -> None:
    t = REGISTRY["date"]
    for today in (date.min, TODAY):
        ctx = TypeCtx(lang="en-US", today=today)
        assert t.canon("2027-01-01", "model", DOB.decl, ctx) is None
    assert t.canon("1985-03-05", "model", DOB.decl, TypeCtx(lang="en-US", today=TODAY)) == "1985-03-05"
