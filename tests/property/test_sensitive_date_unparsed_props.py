"""A sensitive date the parse could not read leaves none of its words in any text.

``placeholder_text`` masks a sensitive span-masked slot's answering turn as a whole when no value
is known: the month, the day and the year words of a date that no parse located are not number runs
alone, so a run mask would leave them behind. Digits slots keep their run mask."""

from __future__ import annotations

import re

from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.sensitive import placeholder_text
from owlbank.slot_policy import SlotSettings
from owlbank.slots.normalize import MONTHS
from owlbank.slots.types import Decl

DOB = SlotSettings(name="dob", decl=Decl("date", {"notFuture": True, "requireYear": True}),
                   is_factor=True, sensitive=True)
SSN4 = SlotSettings(name="ssn4", decl=Decl("digits", {"length": 4}), is_factor=True, sensitive=True)

FILLER = ("um", "I", "think", "it", "was", "or", "so", "the", "of", "pues", "creo", "que", "fue", "el", "de")
DAYS = ("first", "fifth", "twelfth", "twenty second", "thirty first", "5", "12", "cinco", "primero", "veinte")
YEARS = ("eighty five", "nineteen ninety", "two thousand", "1985", "ochenta y cinco", "nineteen oh five")
MONTH_WORDS = tuple(sorted({m for fam in MONTHS.values() for m in fam}))


@st.composite
def date_utterances(draw) -> tuple[str, str, str]:
    month = draw(st.sampled_from(MONTH_WORDS))
    day = draw(st.sampled_from(DAYS))
    year = draw(st.one_of(st.none(), st.sampled_from(YEARS)))
    pieces = [draw(st.sampled_from(FILLER)), month, day] + ([year] if year else [])
    pieces += [draw(st.sampled_from(FILLER))]
    if draw(st.booleans()):
        pieces.reverse()
    return " ".join(pieces), month, day


@settings(max_examples=300, deadline=None)
@given(case=date_utterances(), every_run=st.booleans())
def test_an_unparsed_sensitive_date_leaks_no_month_or_day_word(case, every_run) -> None:
    speech, month, day = case
    out = placeholder_text(speech, DOB, None, every_run=every_run)
    rest = out.replace("[dob]", " ")
    words = set(re.findall(r"\w+", rest.casefold()))
    assert month not in words, (speech, out)
    assert not words & set(day.casefold().split()) - set(FILLER), (speech, out)


def test_the_reported_utterance_is_masked_whole() -> None:
    out = placeholder_text("um I think it was March the fifth, eighty five or so", DOB, None,
                           every_run=True)
    assert out == "[dob]"


def test_a_digits_slot_keeps_its_run_mask_when_no_value_is_known() -> None:
    out = placeholder_text("it is one two three four okay", SSN4, None, every_run=True)
    assert out == "it is [ssn4] okay"
