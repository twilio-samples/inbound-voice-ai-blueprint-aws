"""Offline end to end: a date of birth said in words leaves no form of it in any output.

A level-1 date-of-birth factor (a sensitive ``date`` slot with ``requireYear``, ``notFuture`` and
``earliestYear``) is answered by speech. The seeded customer holds no date of birth, so the auth
service refuses the factor and no token is issued: this scenario is about what the answer leaves
behind, and about an inferred date of birth being asked again instead of read back. After the run
the date's every rendering (ISO, spoken, numeric in both orders) is looked for in the TwiML, the log
records, the stored items, the journal and the model input; the standard factor scan runs at
teardown (``tests/e2e/conftest.py``).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from datetime import date
import logging
import re
from typing import Any

from owlbank.slots import FakeResolver, ResolverOutput
from owlbank.slots.types.date import DateType
from scripts import seed

from tests.e2e.harness import DATA, THOMAS, World, call_sid, run

BORN = date(1985, 3, 5)
ISO = BORN.isoformat()
#: The ZIP question's text stands in for the date-of-birth question: the scenario is about the answer.
PROMPT = "Please say or enter your five-digit ZIP code. If you can't, press pound."
SPOKEN = "yes my birthday is March fifth nineteen eighty five"


def _dob_policy() -> dict[str, Any]:
    """The seed policy with the ZIP factor replaced by a sensitive date-of-birth factor."""
    doc = copy.deepcopy(seed.load_json(DATA / "policy.json"))
    doc["factors"]["zip"].update(slotType="date", channel="dtmf",
                                 constraints={"notFuture": True, "earliestYear": 1900, "requireYear": True})
    doc["slots"]["zip"].update(sensitive=True, confirm="when_inferred", declinable=False)
    for use in doc["slotUses"].values():
        if use["slot"] == "zip":    # the ZIP no-match text names a length a date slot doesn't provide
            use["prompts"] = {"initial": use["prompts"]["initial"]}
    return doc


def renderings() -> set[str]:
    """Every way the date of birth can appear: ISO, spoken in each language, numeric in both orders,
    and the words a caller used."""
    forms = set(DateType().scrub_forms(ISO, "es-US"))
    return forms | {f"{BORN.month}/{BORN.day}/{BORN.year}", f"{BORN.day}/{BORN.month}/{BORN.year}",
                    "March fifth nineteen eighty five", "nineteen eighty five"}


#: The caller's own words. The catalog's resolver examples ("march fifth, twenty twenty seven") are
#: stored text and fine; the words must not appear anywhere the caller's answer can travel.
WORDS = ("march", "fifth", "birthday", "eighty five")


def assert_no_form_anywhere(world: World, records: Sequence[logging.LogRecord]) -> None:
    for where, texts in world.surfaces(records).items():
        for text in texts:
            folded = text.casefold()
            for form in renderings() | (set() if where == "store" else set(WORDS)):
                assert form.casefold() not in folded, f"the date of birth ({form!r}) leaked into {where}"
            assert not re.search(r"\b0?3\W{0,3}0?5\W{0,3}1985\b|\b0?5\W{0,3}0?3\W{0,3}1985\b", text), where


def test_a_spoken_date_of_birth_leaves_no_form_of_it_in_any_output(make_world, log_capture) -> None:
    world: World = make_world(
        resolver=FakeResolver([ResolverOutput(kind="exact", value=ISO)]),
        policy_doc=_dob_policy(), config={"accept_spoken_factors": True})

    async def go() -> None:
        call = world.dial(THOMAS, call_sid(41))
        await call.start()
        await call.press("")
        assert call.texts("say")[-1] == PROMPT
        await call.speak_to_gather(SPOKEN)
        assert "verify" in world.lam.ops()   # the date was accepted and submitted
        await call.hangup()

    run(go())
    assert_no_form_anywhere(world, log_capture.records)


def test_an_inferred_date_of_birth_is_asked_again_never_read_back(make_world, log_capture) -> None:
    world: World = make_world(
        resolver=FakeResolver([ResolverOutput(kind="inferred", value=ISO)]),
        policy_doc=_dob_policy(), config={"accept_spoken_factors": True})

    async def go() -> None:
        call = world.dial(THOMAS, call_sid(42))
        await call.start()
        await call.press("")
        mark = call.mark()
        await call.speak_to_gather("um I think it was March the fifth nineteen eighty five or so")
        said = call.since(mark, "say")
        assert said and said[-1] == PROMPT      # asked again as a plain question
        assert not any("March" in t or "1985" in t or "Did you mean" in t for t in said)
        assert "verify" not in world.lam.ops()   # nothing was submitted
        assert call.state == "gather"
        assert (world.session(call_sid(42)).flow or {}).get("pending") is None  # type: ignore[union-attr]
        await call.hangup()

    run(go())
    assert_no_form_anywhere(world, log_capture.records)


def test_a_date_of_birth_the_resolver_cannot_ground_leaves_no_word_of_it_in_any_output(
        make_world, log_capture) -> None:
    """The parse and the resolver read nothing, so no value is known: the whole answer is masked,
    not only its number runs (the month and the day words of the date must not survive)."""
    world: World = make_world(
        resolver=FakeResolver([ResolverOutput(kind="none")]),
        policy_doc=_dob_policy(), config={"accept_spoken_factors": True})

    async def go() -> None:
        call = world.dial(THOMAS, call_sid(43))
        await call.start()
        await call.press("")
        mark = call.mark()
        await call.speak_to_gather("um I think it was March the fifth, eighty five or so")
        assert "verify" not in world.lam.ops()   # nothing was submitted
        assert not any("March" in t for t in call.since(mark, "say"))
        await call.hangup()

    run(go())
    assert_no_form_anywhere(world, log_capture.records)
