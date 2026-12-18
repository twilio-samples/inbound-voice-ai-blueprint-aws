"""The ``phone`` slot type and its properties.

* Consistency on every digit example and on generated phone utterances (a parsed value is valid
  and hidden by its runs, an early finish gives the final parse's value); phone readings, keypad
  and grounding examples.
* Conformance: the shared slot-type checks.
* A leading one is dropped only before ten digits starting 2-9; ten digits starting 0 or 1 are
  never a value; a number after the value leaves it to the resolver.
* The settle wait reaches the early finish, and its setting reads as the front door reads it.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.slots.grounding import digit_stream, is_ordered_subsequence
from owlbank.slots.normalize import normalize
from owlbank.slots.resolver import SYSTEM_PROMPT
from owlbank.slots.types import Decl
from owlbank.slots.types.phone import MAX_SETTLE_MS, Phone, settle_ms_from
from tests.property import slot_type_conformance as conf
from tests.property.test_type_digits_props import (
    EXAMPLES,
    EXAMPLES_ES,
    LANGS,
    OTHERS,
    assert_consistent,
    ctx_for,
    reference_keypad,
    rendering,
    utterances,
)

#: The policy's phone slot.
PHONE_DECL = Decl("phone", {"length": 10}, "label.phone", 2)
PHONE = Phone()
BEFORE = ["yeah", "the", "number", "is", "my", "it's", "um", "so", "okay", "phone"]
AFTER = ["thanks", "I", "think", "that's", "right"]


def _ctx(lang: str = "en-US", others: tuple[str, ...] = ()) -> Any:
    return ctx_for(lang, PHONE_DECL, others)


# --------------------------------------------------------------------------- examples


@pytest.mark.parametrize("lang", LANGS)
def test_examples_read_consistently(lang: str) -> None:
    for text in (*EXAMPLES, *EXAMPLES_ES, "my number is one four zero seven five four four five five five five",
                 "212 555 1234 sorry 1235", "one 212 555 1234 no 1235",
                 "oh four oh seven five four four five five five",
                 "one four oh seven five four four five five five"):
        for others in ((), OTHERS[lang]):
            assert_consistent(PHONE, PHONE_DECL, text, lang, others)


@pytest.mark.parametrize(("text", "want"), [
    ("one four oh seven five four four five five five five", "4075445555"),
    ("one 407 544 5555", "4075445555"),
    ("1 407 544 5555", "4075445555"),
    ("one 4075445555", "4075445555"),
    ("oh 407 544 5555", "4075445555"),
    ("407 no 212 555 1234", "2125551234"),
    ("12025550101", "2025550101"),
    ("407 544 5555 5", None),
    ("2 407 544 5555", None),
    ("0407544555", None),
    ("1407544555", None),
    ("212 555 1234 no 1235", None),
])
def test_phone_readings(text: str, want: str | None) -> None:
    got = PHONE.parse_speech(text, PHONE_DECL, _ctx())
    assert (got.value if got else None) == want


@pytest.mark.parametrize("keys", ["2025550101", "2025550101#", "12025550101", "0123456789", "202555010",
                                  "", "#"])
def test_keypad_examples(keys: str) -> None:
    got = PHONE.parse_keypad(keys, PHONE_DECL, _ctx())
    assert (got.value if got else None) == reference_keypad(PHONE_DECL, keys)


@pytest.mark.parametrize(("value", "speech", "want"), [
    ("4075445555", "one 407 544 5555", "4075445555"), ("4075445555", "407 544 5555", "4075445555"),
    ("1407544555", "1407544555", "1407544555"), ("14075445555", "one 407 544 5555", None),
    # A correction inside a group: a piece of the abandoned run is never joined to the correction.
    ("2125551235", "212 555 1234 no 1235", None), ("2125551235", "212 555 1235", "2125551235"),
])
def test_grounding_examples(value: str, speech: str, want: str | None) -> None:
    assert PHONE.ground(value, speech, PHONE_DECL, _ctx()) == want


def test_the_length_is_ten_whatever_the_declaration_says() -> None:
    bare = Decl("digits")
    got = PHONE.parse_speech("202 555 0101", bare, ctx_for("en-US", bare))
    assert got is not None and got.value == "2025550101"
    assert PHONE.gather(bare).num_digits == 10
    assert PHONE.template_values(bare, ctx_for("en-US", bare)) == {"length": "10"}


@pytest.mark.parametrize(("constraints", "ok"), [
    ({}, True), ({"length": 10}, True), ({"length": 11}, False), ({"length": "10"}, False),
    ({"length": True}, False), ({"minLength": 10}, False), ({"length": 10, "maxLength": 10}, False),
])
def test_check_constraints(constraints: dict[str, Any], ok: bool) -> None:
    assert (PHONE.check_constraints(constraints) == []) is ok


def test_flags_and_text_members() -> None:
    assert (PHONE.name, PHONE.has_options, PHONE.registers_exact_value, PHONE.span_masked) == \
        ("phone", False, True, False)
    assert PHONE.guidance() in SYSTEM_PROMPT
    assert PHONE.guidance().startswith("A phone number's leading country code one")
    assert PHONE.canonical_clause() == ""
    assert PHONE.kind_clauses() == {}


# --------------------------------------------------------------------------- settle


@pytest.mark.parametrize(("settle_ms", "want"), [(0, 0), (1500, 1500), (MAX_SETTLE_MS, MAX_SETTLE_MS)])
def test_early_carries_the_settle_wait(settle_ms: int, want: int) -> None:
    early = Phone(settle_ms).early("two oh two five five five oh one oh one", PHONE_DECL, _ctx())
    assert early is not None and (early.value, early.settle_ms) == ("2025550101", want)


@pytest.mark.parametrize("bad", [-1, MAX_SETTLE_MS + 1, True, 1.5])
def test_settle_out_of_range_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError):
        Phone(bad)


@pytest.mark.parametrize("raw", [None, "", "  ", "0", "1500", "3000", " 250 "])
def test_settle_setting_reads_as_the_front_door_reads_it(raw: str | None) -> None:
    from lambdas.frontdoor import app
    assert settle_ms_from(raw) == app._settle_ms(raw)
    assert app.MAX_PHONE_SETTLE_MS == MAX_SETTLE_MS and app.PHONE_SETTLE_ENV == "OWLBANK_PHONE_SETTLE_MS"


@pytest.mark.parametrize("raw", ["x", "1.5", "-1", "3001"])
def test_bad_settle_setting_is_refused_without_echo(raw: str) -> None:
    with pytest.raises(ValueError) as err:
        settle_ms_from(raw)
    assert raw not in str(err.value).replace("3000", "")


# --------------------------------------------------------------------------- properties

NANP = st.tuples(st.sampled_from("23456789"), st.text("0123456789", min_size=9, max_size=9)).map("".join)
TEN = st.text("0123456789", min_size=10, max_size=10)


@settings(max_examples=400, deadline=None)
@given(data=st.data(), number=TEN, lead=st.sampled_from([None, "one", "1"]))
def test_property_leading_one_dropped_only_before_ten_digits_starting_2_to_9(
        data: st.DataObject, number: str, lead: str | None) -> None:
    before = data.draw(st.lists(st.sampled_from(BEFORE), max_size=3))
    after = data.draw(st.lists(st.sampled_from(AFTER), max_size=2))
    text = " ".join([*before, *([lead] if lead else []), data.draw(rendering(number)), *after])
    got = PHONE.parse_speech(text, PHONE_DECL, _ctx())
    if number[0] in "23456789":
        assert got is not None and got.value == number, text
    else:
        # Ten digits starting 0 or 1 are never a value, with or without a one in front (eleven
        # digits starting 10 or 11 are not a country code and a number).
        assert got is None, text


@settings(max_examples=300, deadline=None)
@given(number=NANP, extra=NANP, sep=st.sampled_from(["no", "sorry", "I mean"]))
def test_property_a_number_after_the_value_defers_to_the_resolver(number: str, extra: str, sep: str) -> None:
    text = f"{' '.join(number)} {sep} {extra[-4:]}"
    assert PHONE.parse_speech(text, PHONE_DECL, _ctx()) is None


@settings(max_examples=500, deadline=None)
@given(lang=st.sampled_from(LANGS), data=st.data(), guarded=st.booleans())
def test_property_generated_utterances_read_consistently(lang: str, data: st.DataObject,
                                                         guarded: bool) -> None:
    text = data.draw(st.one_of(utterances(lang), _phone_utterances()))
    assert_consistent(PHONE, PHONE_DECL, text, lang, OTHERS[lang] if guarded else ())


@st.composite
def _phone_utterances(draw: st.DrawFn) -> str:
    """A number of ten or eleven digits in groups, maybe with a leading one, fillers and a
    following number."""
    digits = draw(st.text("0123456789", min_size=9, max_size=11))
    parts = [*draw(st.lists(st.sampled_from(BEFORE), max_size=3)),
             *draw(st.sampled_from([[], ["one"], ["1"], ["oh"]])), draw(rendering(digits))]
    if draw(st.booleans()):
        parts += [draw(st.sampled_from(["no", "sorry"])), draw(rendering(draw(st.text("0123456789", min_size=1,
                                                                                         max_size=4))))]
    parts += draw(st.lists(st.sampled_from(AFTER), max_size=2))
    return " ".join(parts)


@settings(max_examples=300, deadline=None)
@given(keys=st.text("0123456789#* ", max_size=13))
def test_property_keypad_reads_ten_keys_as_typed(keys: str) -> None:
    got = PHONE.parse_keypad(keys, PHONE_DECL, _ctx())
    assert (got.value if got else None) == reference_keypad(PHONE_DECL, keys)


@settings(max_examples=300, deadline=None)
@given(text=_phone_utterances(), value=st.text("0123456789", min_size=9, max_size=11))
def test_property_a_grounded_value_has_ten_digits_and_was_said(text: str, value: str) -> None:
    got = PHONE.ground(value, text, PHONE_DECL, _ctx())
    stream = digit_stream(normalize(text, "en-US"), "en-US")
    assert got == (value if len(value) == 10 and is_ordered_subsequence(value, stream) else None)


def test_digits_and_phone_differ_only_by_the_phone_reading() -> None:
    from owlbank.slots.types.digits import Digits
    ten = Decl("digits", {"length": 10})
    ctx = ctx_for("en-US", ten)
    assert Digits().parse_speech("one 407 544 5555", ten, ctx) is None
    assert PHONE.parse_speech("one 407 544 5555", ten, ctx) is not None


@pytest.mark.parametrize("lang", LANGS)
def test_conformance(lang: str) -> None:
    conf.check_all(PHONE, PHONE_DECL, _ctx(lang), speech=st.one_of(utterances(lang), _phone_utterances()),
                   values=st.text("0123456789", min_size=1, max_size=12),
                   keypad=st.text("0123456789#", max_size=12))


def test_conformance_on_numbers_said_in_full() -> None:
    @st.composite
    def answers(draw: st.DrawFn) -> str:
        number = draw(NANP)
        lead = draw(st.sampled_from([[], ["one"], ["1"]]))
        words = [*draw(st.lists(st.sampled_from(BEFORE), max_size=3)), *lead, draw(rendering(number)),
                 *draw(st.lists(st.sampled_from(AFTER), max_size=2))]
        return " ".join(words)

    conf.check_sensitive_hidden(PHONE, PHONE_DECL, _ctx(), answers())
    conf.check_early_matches_parse(PHONE, PHONE_DECL, _ctx(), answers())
