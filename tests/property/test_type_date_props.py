"""The ``date`` slot type: examples of its speech and keypad readings (month names, ordinals,
spoken years, numeric forms in the locale's order, the nearest-year guess, ``MMDDYYYY`` and
``DDMMYYYY``), every value it reads is valid and already canonical, it rejects malformed
constraints, never takes a resolver value, and meets the type conformance properties.

Date of birth: a date formatted in either locale reads back as itself, ``notFuture``,
``earliestYear`` and ``requireYear`` hold for every reading, an inferred sensitive date is never read
back, and the mask and the scrub forms hide every rendering of a generated date of birth."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.speech import en_number, es_number
from owlbank.slots.normalize import MONTHS, NUMBER_WORDS
from owlbank.slots.resolver import SYSTEM_PROMPT
from owlbank.slots.types import Decl
from owlbank.slots.types.base import Parsed, ReadBack, SlotType, TypeCtx
from owlbank.slots.types.date import DateType
from tests.property import slot_type_conformance as conf

TODAY = date(2026, 10, 12)
T = DateType()
DATE = Decl("date", {"min": "2026-10-12", "max": "2027-01-31"})
OPEN = Decl("date", {})
DECLS = (DATE, OPEN, Decl("date", {"max": "2026-10-12"}), Decl("date", {"min": "2027-02-01"}))
LANGS = ("en-US", "es-US")


def ctx(lang: str = "en-US", today: date = TODAY) -> TypeCtx:
    return TypeCtx(lang=lang, today=today)


def new_speech(d: Decl, text: str, lang: str, today: date = TODAY) -> str | None:
    got = T.parse_speech(text, d, ctx(lang, today))
    return None if got is None else got.value


def new_keypad(d: Decl, keys: str) -> str | None:
    got = T.parse_keypad(keys, d, ctx())
    return None if got is None else got.value


# ------------------------------------------------------------------ examples


@pytest.mark.parametrize("speech,lang,value", [
    ("October fifteenth", "en-US", "2026-10-15"), ("October 15th", "en-US", "2026-10-15"),
    ("the fifteenth of October", "en-US", "2026-10-15"), ("January fifth", "en-US", "2027-01-05"),
    ("tomorrow", "en-US", "2026-10-13"), ("el quince de octubre", "es-US", "2026-10-15"),
    ("March third", "en-US", None), ("October twenty first", "en-US", "2026-10-21"),
    ("October 15 2026", "en-US", "2026-10-15"), ("October fifteenth twenty twenty six", "en-US",
                                                 "2026-10-15"),
    ("October fifteenth 2025", "en-US", None), ("February thirtieth", "en-US", None),
    ("hoy", "es-US", "2026-10-12"), ("", "en-US", None), ("next Tuesday", "en-US", None),
])
def test_speech_examples(speech: str, lang: str, value: str | None) -> None:
    assert new_speech(DATE, speech, lang) == value


def test_year_guess_prefers_a_date_inside_the_bounds() -> None:
    near_past = Decl("date", {"max": "2026-10-12"})
    assert new_speech(near_past, "January fifth", "en-US") == "2026-01-05"
    assert new_speech(OPEN, "January fifth", "en-US") == "2027-01-05"
    assert new_speech(OPEN, "February twenty ninth", "en-US", date(2027, 6, 1)) == "2028-02-29"


@pytest.mark.parametrize("keys,value", [
    ("10152026", "2026-10-15"), ("10152026#", "2026-10-15"), ("02302026", None),
    ("1015202", None), ("03032026", None), ("", None), ("2026-10-15", None),
])
def test_keypad_examples(keys: str, value: str | None) -> None:
    assert new_keypad(DATE, keys) == value


@pytest.mark.parametrize("raw,want", [
    ("2026-10-15", "2026-10-15"), ("2026-1-15", None), ("2026-02-30", None), ("2027-02-01", None),
    (" 2026-12-01 ", "2026-12-01"), ("20261015", None), ("abc", None),
])
def test_canon_examples(raw: str, want: str | None) -> None:
    assert T.canon(raw, "speech", DATE, ctx()) == want


def test_a_resolver_value_grounds_only_in_one_stretch_of_the_words() -> None:
    assert T.ground("2026-10-15", "October fifteenth", DATE, ctx()) == "2026-10-15"
    said = "November tenth, sorry, November fifteenth, twenty twenty six"
    assert T.ground("2026-11-15", said, DATE, ctx()) == "2026-11-15"
    assert T.ground("2027-11-10", "November tenth 2026, no, December fifth 2027", DATE, ctx()) is None


@pytest.mark.parametrize("c", [
    {"min": "bogus"}, {"max": "abc"}, {"min": "2026-02-30"}, {"max": 20261015},
    {"min": "2026-1-5"}, {"min": None}, {"length": 8}, {"notFuture": "yes"}, {"requireYear": 1},
    {"earliestYear": "1900"}, {"earliestYear": True}, {"earliestYear": 0}, {"earliestYear": 19.5},
    {"earliestYear": 10000},
    {"min": "2027-01-01", "max": "2026-01-01"},
])
def test_malformed_constraints_are_rejected(c: dict[str, object]) -> None:
    assert T.check_constraints(c)


@pytest.mark.parametrize("c", [
    {}, {"min": "2026-10-01", "max": "2027-12-31"}, {"max": "2026-10-12"},
    {"notFuture": True, "earliestYear": 1900, "requireYear": True}, {"notFuture": False}])
def test_valid_constraints_are_accepted(c: dict[str, object]) -> None:
    assert T.check_constraints(c) == []


def test_every_bad_key_is_reported() -> None:
    assert len(T.check_constraints({"max": "abc", "min": "bogus", "colour": "red"})) == 3


def test_text_members_are_todays_resolver_text() -> None:
    assert T.canonical_clause() in SYSTEM_PROMPT
    assert T.guidance() == ""
    assert dict(T.kind_clauses()) == {}


def test_flags_and_categories() -> None:
    assert isinstance(T, SlotType)
    assert (T.name, T.has_options, T.registers_exact_value, T.span_masked) == (
        "date", False, True, True)
    assert T.case_categories == frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot", "intent_switch",
        "should_not_accept"})


@pytest.mark.parametrize("value,lang,text", [
    ("1985-03-05", "en-US", "March 5, 1985"), ("2026-10-15", "es-US", "15 de octubre de 2026"),
    ("2026-09-01", "en-US", "September 1, 2026"), ("2026-09-01", "es-US", "1 de septiembre de 2026"),
])
def test_spoken(value: str, lang: str, text: str) -> None:
    assert T.spoken(value, lang, ctx(lang)) == text
    assert {value, text} <= set(T.scrub_forms(value, lang))


def test_spoken_is_understood_again() -> None:
    for lang in LANGS:
        for value in ("1985-03-05", "2026-10-15", "2026-12-31"):
            assert new_speech(OPEN, T.spoken(value, lang, ctx(lang)), lang) == value


def test_read_back_in_the_spoken_form_never_sensitive_and_no_early_finish() -> None:
    assert T.readback("2026-10-15", DATE, ctx(), sensitive=False) == ReadBack("October 15, 2026")
    assert T.readback("2026-10-15", DATE, ctx(), sensitive=True) is None
    assert T.early("October fifteenth", DATE, ctx()) is None


# ------------------------------------------------------------------ generators


def _valid_and_canonical(value: str | None, decl: Decl) -> None:
    """A value the type gives is valid for ``decl`` and its own canonical form."""
    if value is not None:
        assert T.validate(value, decl, ctx())
        assert T.canon(value, "speech", decl, ctx()) == value

_EN_ORD = {v: k for k, v in {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30}.items()}


def _en_ordinal(day: int) -> str:
    if day in _EN_ORD:
        return _EN_ORD[day]
    return f"{en_number(day - day % 10)} {_EN_ORD[day % 10]}"


def _suffix(day: int) -> str:
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10 if day not in (11, 12, 13) else 0, "th")


@st.composite
def spoken_dates(draw: st.DrawFn) -> tuple[str, str, date]:
    """A date said the ways callers say them, in either language, with a call date nearby."""
    lang = draw(st.sampled_from(LANGS))
    es = lang.startswith("es")
    when = draw(st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31)))
    today = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31)))
    month = draw(st.sampled_from([w for w, m in MONTHS["es" if es else "en"].items() if m == when.month]))
    if es:
        day = draw(st.sampled_from([str(when.day), es_number(when.day)]
                                   + (["primero"] if when.day == 1 else [])))
        text = f"{draw(st.sampled_from(['', 'el ']))}{day} de {month}"
    else:
        day = draw(st.sampled_from([str(when.day), f"{when.day}{_suffix(when.day)}",
                                    _en_ordinal(when.day), en_number(when.day)]))
        text = draw(st.sampled_from([f"{month} {day}", f"the {day} of {month}"]))
    year_form = draw(st.integers(0, 3))
    if year_form == 1:
        text += f" {when.year}"
    elif year_form == 2:
        if es:
            text += f" de {es_number(when.year)}"
        else:
            hi, lo = divmod(when.year, 100)
            text += f" {en_number(hi)} {en_number(lo) if lo else 'hundred'}".replace("-", " ")
    elif year_form == 3:
        text += f" {(es_number if es else en_number)(when.year)}".replace("-", " ")
    return text.replace("-", " "), lang, today


_VOCAB = sorted({*NUMBER_WORDS["en"], *NUMBER_WORDS["es"], *MONTHS["en"], *MONTHS["es"], "the", "of",
                 "de", "el", "today", "tomorrow", "hoy", "manana", "15th", "2026", "31", "1999"})
soup = st.tuples(st.lists(st.sampled_from(_VOCAB), max_size=6).map(" ".join), st.sampled_from(LANGS),
                 st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31)))


@settings(max_examples=500, deadline=None)
@given(said=st.one_of(spoken_dates(), soup), decl=st.sampled_from(DECLS))
def test_a_spoken_date_is_valid_and_canonical(said: tuple[str, str, date], decl: Decl) -> None:
    text, lang, today = said
    _valid_and_canonical(new_speech(decl, text, lang, today), decl)


@settings(max_examples=100, deadline=None)
@given(when=st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31)))
def test_month_name_dates_with_a_year_parse_in_both_languages(when: date) -> None:
    for lang in LANGS:
        assert new_speech(OPEN, T.spoken(when.isoformat(), lang, ctx(lang)), lang) == when.isoformat()


keypad = st.one_of(
    st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31)).map(lambda d: d.strftime("%m%d%Y")),
    st.from_regex(r"\d{6,9}#?", fullmatch=True),
    st.text(alphabet="0123456789*#", max_size=10),
)


@settings(max_examples=300, deadline=None)
@given(keys=keypad, decl=st.sampled_from(DECLS))
def test_a_keyed_date_is_valid_and_canonical(keys: str, decl: Decl) -> None:
    _valid_and_canonical(new_keypad(decl, keys), decl)


@settings(max_examples=200, deadline=None)
@given(raw=st.one_of(st.dates().map(date.isoformat), st.from_regex(r"\d{4}-\d{2}-\d{2}", fullmatch=True),
                     st.text(max_size=12)),
       decl=st.sampled_from(DECLS))
def test_canon_is_valid_and_a_fixed_point(raw: str, decl: Decl) -> None:
    _valid_and_canonical(T.canon(raw, "dtmf", decl, ctx()), decl)


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("decl", [DATE, OPEN])
def test_conformance(lang: str, decl: Decl) -> None:
    speech = st.one_of(spoken_dates().filter(lambda s: s[1] == lang).map(lambda s: s[0]),
                       soup.map(lambda s: s[0]))
    values = st.one_of(st.dates().map(date.isoformat),
                       st.dates().map(lambda d: (d + timedelta(days=1)).strftime("%m/%d/%Y")),
                       st.text(max_size=10))
    conf.check_all(T, decl, ctx(lang), speech=speech, values=values, keypad=keypad)


# ------------------------------------------------------------------ date of birth

DOB = Decl("date", {"notFuture": True, "earliestYear": 1900, "requireYear": True})


@pytest.mark.parametrize("speech,lang,value", [
    ("3 5 1985", "en-US", "1985-03-05"), ("3/5/1985", "en-US", "1985-03-05"),
    ("03-05-1985", "en-US", "1985-03-05"), ("three five nineteen eighty five", "en-US", "1985-03-05"),
    ("my birthday is 3 5 1985", "en-US", None), ("it's 3 5 1985", "en-US", "1985-03-05"),
    ("5 3 1985", "es-US", "1985-03-05"), ("5/3/1985", "es-US", "1985-03-05"),
    ("cinco tres mil novecientos ochenta y cinco", "es-US", "1985-03-05"),
    ("15 3 1985", "en-US", "1985-03-15"), ("15 3 1985", "es-US", "1985-03-15"),
    ("3 15 1985", "en-US", "1985-03-15"), ("3 15 1985", "es-US", "1985-03-15"),
    ("13 13 1985", "en-US", None), ("2 30 1985", "en-US", None), ("31 4 1985", "es-US", None),
    ("3 5 85", "en-US", None), ("3 5", "en-US", None), ("0 5 1985", "en-US", None),
    ("March fifth nineteen oh five", "en-US", "1905-03-05"),
    ("March fifth nineteen eighty five", "en-US", "1985-03-05"),
    ("March fifth two thousand five", "en-US", "2005-03-05"),
    ("March fifth twenty oh five", "en-US", "2005-03-05"),
    ("March fifth two thousand and five", "en-US", "2005-03-05"),
    ("el cinco de marzo de mil novecientos cinco", "es-US", "1905-03-05"),
    ("March fifth", "en-US", None), ("today", "en-US", None), ("hoy", "es-US", None),
    ("March fifth nineteen oh", "en-US", None), ("March fifth nineteen oh oh", "en-US", None),
    ("March fifth twenty twenty seven", "en-US", None), ("March fifth eighteen ninety nine", "en-US", None),
])
def test_date_of_birth_speech_examples(speech: str, lang: str, value: str | None) -> None:
    assert new_speech(DOB, speech, lang) == value


@pytest.mark.parametrize("keys,lang,value", [
    ("03051985", "en-US", "1985-03-05"), ("05031985", "es-US", "1985-03-05"),
    ("05031985#", "es-US", "1985-03-05"), ("15031985", "en-US", "1985-03-15"),
    ("15031985", "es-US", "1985-03-15"), ("03151985", "es-US", "1985-03-15"),
    ("03151985", "en-US", "1985-03-15"), ("13131985", "en-US", None), ("02301985", "en-US", None),
    ("03052099", "en-US", None), ("03051899", "en-US", None), ("0305198", "es-US", None),
])
def test_date_of_birth_keypad_examples(keys: str, lang: str, value: str | None) -> None:
    got = T.parse_keypad(keys, DOB, ctx(lang))
    assert (None if got is None else got.value) == value


def test_the_keypad_order_follows_the_locale_only_when_both_readings_exist() -> None:
    assert T.parse_keypad("04052026", OPEN, ctx("en-US")).value == "2026-04-05"  # type: ignore[union-attr]
    assert T.parse_keypad("04052026", OPEN, ctx("es-US")).value == "2026-05-04"  # type: ignore[union-attr]


def test_a_date_without_a_year_is_no_date_of_birth_but_still_a_payment_date() -> None:
    assert new_speech(DOB, "March fifth", "en-US") is None
    assert new_speech(OPEN, "March fifth", "en-US") == "2027-03-05"
    assert T.ground("1985-03-05", "March fifth", DOB, ctx()) is None


def test_the_date_of_birth_constraints_hold_for_a_model_value_too() -> None:
    assert T.ground("1985-03-05", "March fifth nineteen eighty five", DOB, ctx()) == "1985-03-05"
    assert T.canon("2026-10-13", "model", DOB, ctx()) is None   # tomorrow
    assert T.canon("2026-10-12", "model", DOB, ctx()) == "2026-10-12"   # today is not the future
    assert T.canon("1899-12-31", "model", DOB, ctx()) is None
    assert not T.validate("2030-01-01", DOB, ctx())
    assert T.ground("2030-01-01", "January first twenty thirty", DOB, ctx()) is None


def test_a_date_of_birth_in_words_is_grounded_from_a_longer_utterance() -> None:
    said = "yes it's nineteen oh five, no wait, March fifth nineteen eighty five"
    assert T.ground("1985-03-05", said, DOB, ctx()) == "1985-03-05"
    assert T.ground("1905-03-05", "March fifth nineteen oh five", DOB, ctx()) == "1905-03-05"
    assert T.ground("1985-03-05", "3 5 1985", DOB, ctx()) == "1985-03-05"


def test_a_sensitive_date_is_never_read_back_and_a_plain_one_is() -> None:
    assert T.readback("1985-03-05", DOB, ctx(), sensitive=True) is None
    assert T.readback("1985-03-05", OPEN, ctx("es-US"), sensitive=False) == ReadBack("5 de marzo de 1985")


def test_the_mask_covers_the_whole_utterance() -> None:
    parsed = T.parse_speech("March fifth nineteen eighty five", DOB, ctx())
    assert parsed is not None and parsed.span is None
    assert T.mask(parsed.value, parsed).apply("my birthday is March fifth nineteen eighty five", "X") == "X"


def test_scrub_forms_examples() -> None:
    en = set(T.scrub_forms("1985-03-05", "en-US"))
    assert {"1985-03-05", "March 5, 1985", "5 de marzo de 1985", "03/05/1985", "03051985",
            "03-05-1985"} <= en
    assert "05/03/1985" not in en
    es = set(T.scrub_forms("1985-03-05", "es-US"))
    assert {"05/03/1985", "05031985", "03/05/1985", "03051985", "05-03-1985"} <= es
    assert T.scrub_forms("", "en-US") == ()
    assert T.scrub_forms("not a date", "en-US") == ("not a date",)


# ------------------------------------------------------------------ date of birth properties

births = st.dates(min_value=date(1900, 1, 1), max_value=TODAY)


def numeric_renderings(when: date, lang: str) -> list[str]:
    """The ways a caller says or keys the date numerically in the locale's order."""
    es = lang.startswith("es")
    a, b = (when.day, when.month) if es else (when.month, when.day)
    return [f"{a} {b} {when.year}", f"{a:02d}/{b:02d}/{when.year}", f"{a}-{b}-{when.year}",
            f"{a:02d} {b:02d} {when.year}"]


@settings(max_examples=300, deadline=None)
@given(when=births, lang=st.sampled_from(LANGS))
def test_format_then_parse_returns_the_date(when: date, lang: str) -> None:
    iso = when.isoformat()
    for text in (T.spoken(iso, lang, ctx(lang)), *numeric_renderings(when, lang)):
        assert new_speech(DOB, text, lang) == iso, text
    keys = (f"{when.day:02d}{when.month:02d}" if lang.startswith("es") else f"{when.month:02d}{when.day:02d}")
    got = T.parse_keypad(f"{keys}{when.year}", DOB, ctx(lang))
    assert got is not None and got.value == iso


@settings(max_examples=300, deadline=None)
@given(when=births, lang=st.sampled_from(LANGS))
def test_a_first_number_over_12_settles_the_order_in_either_locale(when: date, lang: str) -> None:
    if when.day <= 12:
        return
    day_first = f"{when.day} {when.month} {when.year}"
    month_first = f"{when.month} {when.day} {when.year}"
    assert new_speech(DOB, day_first, lang) == when.isoformat()
    assert new_speech(DOB, month_first, lang) == when.isoformat()


@settings(max_examples=300, deadline=None)
@given(said=spoken_dates(), today=st.dates(min_value=date(1950, 1, 1), max_value=date(2060, 12, 31)),
       earliest=st.integers(1900, 2100))
def test_not_future_and_earliest_year_hold_for_every_reading(said: tuple[str, str, date], today: date,
                                                              earliest: int) -> None:
    text, lang, _ = said
    decl = Decl("date", {"notFuture": True, "earliestYear": earliest, "requireYear": True})
    got = new_speech(decl, text, lang, today)
    if got is not None:
        read = date.fromisoformat(got)
        assert read <= today and read.year >= earliest
        assert T.validate(got, decl, ctx(lang, today))
    for keys in (f"{today.month:02d}{today.day:02d}{earliest}", f"{today.day:02d}{today.month:02d}{earliest}"):
        kp = T.parse_keypad(keys, decl, ctx(lang, today))
        if kp is not None:
            assert date.fromisoformat(kp.value) <= today and kp.value >= f"{earliest:04d}"


@settings(max_examples=300, deadline=None)
@given(when=st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31)),
       today=st.dates(min_value=date(1950, 1, 1), max_value=date(2060, 12, 31)))
def test_the_bounds_decide_exactly_which_dates_validate(when: date, today: date) -> None:
    decl = Decl("date", {"notFuture": True, "earliestYear": 1950})
    assert T.validate(when.isoformat(), decl, ctx(today=today)) == (when <= today and when.year >= 1950)


@settings(max_examples=300, deadline=None)
@given(when=births, lang=st.sampled_from(LANGS), lead=st.sampled_from(["", "my birthday is ", "es el "]))
def test_the_mask_and_the_scrub_forms_hide_every_rendering(when: date, lang: str, lead: str) -> None:
    iso = when.isoformat()
    forms = T.scrub_forms(iso, lang)
    renderings = {iso, T.spoken(iso, lang, ctx(lang)), *numeric_renderings(when, lang),
                  f"{when.month:02d}{when.day:02d}{when.year}"}
    if lang.startswith("es"):
        renderings.add(f"{when.day:02d}{when.month:02d}{when.year}")
    for rendering in renderings:
        masked = T.mask(iso, Parsed(iso)).apply(f"{lead}{rendering}", "X")
        assert rendering not in masked and masked == "X"
    for rendering in (iso, T.spoken(iso, lang, ctx(lang)), f"{when.month:02d}{when.day:02d}{when.year}",
                      f"{when.month:02d}/{when.day:02d}/{when.year}"):
        assert rendering in forms
    if lang.startswith("es"):
        assert f"{when.day:02d}/{when.month:02d}/{when.year}" in forms
        assert f"{when.day:02d}{when.month:02d}{when.year}" in forms


@settings(max_examples=100, deadline=None)
@given(when=births, lang=st.sampled_from(LANGS))
def test_a_sensitive_date_is_never_read_back_and_a_plain_one_always_is(when: date, lang: str) -> None:
    iso = when.isoformat()
    assert T.readback(iso, DOB, ctx(lang), sensitive=True) is None
    assert T.readback(iso, DOB, ctx(lang), sensitive=False) == ReadBack(T.spoken(iso, lang, ctx(lang)))


@pytest.mark.parametrize("lang", LANGS)
def test_conformance_for_a_date_of_birth(lang: str) -> None:
    speech = st.one_of(spoken_dates().filter(lambda s: s[1] == lang).map(lambda s: s[0]),
                       births.map(lambda d: numeric_renderings(d, lang)[0]), soup.map(lambda s: s[0]))
    values = st.one_of(births.map(date.isoformat), st.text(max_size=10))
    conf.check_all(T, DOB, ctx(lang), speech=speech, values=values, keypad=keypad)


def test_the_date_of_birth_cases_in_the_cases_file_are_read_by_the_type() -> None:
    """Every ``dob-`` case expecting a value grounds that value from its words offline, and no
    ``should_not_accept`` one grounds any date, so the live suite measures the model alone."""
    from owlbank.slots import cases as rc

    cf = rc.load()
    dob = Decl("date", dict(cf.test_slots["dob"]["constraints"]))
    cases = [c for c in cf.cases if c.slot == "dob"]
    assert len(cases) >= 16
    for case in cases:
        tctx = TypeCtx(lang=case.lang, today=cf.today)
        if case.expect_kind == "exact":
            assert T.ground(case.expect_value, case.utterance, dob, tctx) == case.expect_value, case.id
        if case.should_not_accept:
            parsed = T.parse_speech(case.utterance, dob, tctx)
            assert parsed is None, case.id
