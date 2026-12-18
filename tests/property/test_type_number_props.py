"""The ``number`` slot type: examples of its speech and keypad readings, every value it reads is
valid and already canonical, any whole number in bounds said or keyed reads back as ``str(n)``,
it rejects malformed constraints, never takes a resolver value, and meets the type conformance
properties."""

from __future__ import annotations

from datetime import date

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.speech import en_number, es_number
from owlbank.slots.normalize import NUMBER_WORDS, normalize, parse_number
from owlbank.slots.types import Decl
from owlbank.slots.types.base import GatherSpec, ReadBack, SlotType, TypeCtx
from owlbank.slots.types.number import NumberType
from tests.property import slot_type_conformance as conf

TODAY = date(2026, 10, 12)
T = NumberType()
CHECKS = Decl("number", {"min": 1, "max": 500})
OPEN = Decl("number", {})
DECLS = (CHECKS, OPEN, Decl("number", {"min": 0, "max": 0}), Decl("number", {"min": 10}),
         Decl("number", {"max": 99}))
LANGS = ("en-US", "es-US")


def ctx(lang: str = "en-US") -> TypeCtx:
    return TypeCtx(lang=lang, today=TODAY)


def new_speech(d: Decl, text: str, lang: str) -> str | None:
    got = T.parse_speech(text, d, ctx(lang))
    return None if got is None else got.value


def new_keypad(d: Decl, keys: str) -> str | None:
    got = T.parse_keypad(keys, d, ctx())
    return None if got is None else got.value


def _bounds(d: Decl) -> tuple[int, int | None]:
    hi = d.constraints.get("max")
    return int(d.constraints.get("min", 0)), None if hi is None else int(hi)


# ------------------------------------------------------------------ examples


@pytest.mark.parametrize("speech,lang,value", [
    ("two hundred fifty", "en-US", "250"), ("doscientos cincuenta", "es-US", "250"),
    ("250", "en-US", "250"), ("0250", "en-US", "250"), ("it's twenty-five", "en-US", "25"),
    ("two hundred and fifty", "en-US", "250"), ("one thousand two hundred", "en-US", "1200"),
    ("mil quinientos", "es-US", "1500"), ("son cuarenta y dos", "es-US", "42"), ("1,000", "en-US", "1000"),
    ("zero", "en-US", "0"), ("cero", "es-US", "0"),
    ("250.5", "en-US", None), ("250 dollars", "en-US", None), ("$250", "en-US", None),
    ("two hundred fifty dollars", "en-US", None), ("doscientos cincuenta dólares", "es-US", None),
    ("two hundred fifty point five", "en-US", None), ("doscientos cincuenta coma cinco", "es-US", None),
    ("two fifty", "en-US", None), ("two five zero", "en-US", None), ("-5", "en-US", None),
    ("minus five", "en-US", None), ("a few", "en-US", None), ("", "en-US", None),
    ("twenty five cents", "en-US", None), ("two and a half", "en-US", None),
])
def test_speech_examples(speech: str, lang: str, value: str | None) -> None:
    assert new_speech(OPEN, speech, lang) == value


@pytest.mark.parametrize("keys,value", [
    ("250", "250"), ("250#", "250"), ("0250", "250"), ("0250#", "250"), ("0", "0"), ("000", "0"),
    ("25*0", None), ("250*00", None), ("*", None), ("#", None), ("", None), ("250##", None),
    ("25#0", None), ("2 5", None),
])
def test_keypad_examples(keys: str, value: str | None) -> None:
    assert new_keypad(OPEN, keys) == value


def test_bounds_apply_to_speech_and_keys() -> None:
    assert new_keypad(CHECKS, "500") == "500"
    assert new_keypad(CHECKS, "501") is None
    assert new_keypad(CHECKS, "0") is None
    assert new_speech(CHECKS, "five hundred one", "en-US") is None
    assert new_speech(CHECKS, "quinientos", "es-US") == "500"


@pytest.mark.parametrize("raw,want", [
    ("250", "250"), ("0250", "250"), (" 7 ", "7"), ("250.0", None), ("250.5", None), ("-1", None),
    ("+1", None), ("1,000", None), ("abc", None), ("", None), ("٢٥٠", None), ("1e3", None),
])
def test_canon_examples(raw: str, want: str | None) -> None:
    assert T.canon(raw, "speech", OPEN, ctx()) == want


def test_a_resolver_value_grounds_only_in_one_stretch_of_the_words() -> None:
    assert T.ground("250", "two hundred fifty", CHECKS, ctx()) == "250"
    assert T.ground("0150", "two hundred, no, make it one hundred fifty", CHECKS, ctx()) == "150"
    assert T.ground("230", "two hundred twenty, no, thirty", CHECKS, ctx()) is None
    assert T.ground("251", "two hundred fifty", CHECKS, ctx()) is None


@pytest.mark.parametrize("words", [
    "two hundred fifty dollars", "two hundred fifty point five", "-250", "250.5",
    "doscientos cincuenta coma cinco",
])
def test_a_resolver_value_never_grounds_in_money_a_fraction_or_a_negative(words: str) -> None:
    lang = "es-US" if "doscientos" in words else "en-US"
    assert T.ground("250", words, CHECKS, ctx(lang=lang)) is None


@pytest.mark.parametrize("c", [
    {"min": -1}, {"max": "10"}, {"min": True}, {"max": 2.5}, {"min": 1.0}, {"min": None},
    {"max": [1]}, {"currency": "USD"}, {"length": 4}, {"min": 10, "max": 5},
])
def test_malformed_constraints_are_rejected(c: dict[str, object]) -> None:
    assert T.check_constraints(c)


@pytest.mark.parametrize("c", [{}, {"min": 0}, {"min": 1, "max": 500}, {"max": 0}, {"min": 5, "max": 5}])
def test_valid_constraints_are_accepted(c: dict[str, object]) -> None:
    assert T.check_constraints(c) == []


def test_every_bad_key_is_reported() -> None:
    assert len(T.check_constraints({"min": -1, "max": "x", "colour": "red"})) == 3


def test_text_members() -> None:
    assert T.canonical_clause() == "a whole number like 250 for a number"
    assert T.guidance() == ""
    assert dict(T.kind_clauses()) == {}


def test_flags_and_categories() -> None:
    assert isinstance(T, SlotType)
    assert (T.name, T.has_options, T.registers_exact_value, T.span_masked) == (
        "number", False, True, False)
    assert T.case_categories == frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot", "intent_switch",
        "should_not_accept"})


@pytest.mark.parametrize("lang", LANGS)
def test_spoken_is_the_numeral(lang: str) -> None:
    assert T.spoken("250", lang, ctx(lang)) == "250"
    assert T.scrub_forms("250", lang) == ("250",)


def test_read_back_as_the_numeral_never_sensitive_no_early_finish_and_no_digit_count() -> None:
    assert T.readback("250", CHECKS, ctx(), sensitive=False) == ReadBack("250")
    assert T.readback("250", CHECKS, ctx(), sensitive=True) is None
    assert T.early("two hundred fifty", CHECKS, ctx()) is None
    assert T.gather(CHECKS) == GatherSpec()
    assert T.gather(Decl("number", {}, end_of_input_s=3)) == GatherSpec(end_of_input_s=3)


# ------------------------------------------------------------------ generators


def _valid_and_canonical(value: str | None, decl: Decl) -> None:
    if value is not None:
        assert T.validate(value, decl, ctx())
        assert T.canon(value, "speech", decl, ctx()) == value


def _words(n: int, lang: str) -> str:
    return es_number(n) if lang.startswith("es") else en_number(n)


@st.composite
def in_bounds(draw: st.DrawFn) -> tuple[int, Decl]:
    decl = draw(st.sampled_from(DECLS))
    lo, hi = _bounds(decl)
    return draw(st.integers(lo, 999_999 if hi is None else hi)), decl


_CARRIERS = {"en-US": ["", "it's ", "please "], "es-US": ["", "son ", "por favor "]}


@settings(max_examples=400, deadline=None)
@given(case=in_bounds(), lang=st.sampled_from(LANGS), pick=st.integers(0, 2))
def test_a_number_in_bounds_said_as_its_numeral_or_its_words_reads_back(case: tuple[int, Decl], lang: str,
                                                                        pick: int) -> None:
    n, decl = case
    carrier = _CARRIERS[lang][pick]
    assert new_speech(decl, carrier + T.spoken(str(n), lang, ctx(lang)), lang) == str(n)
    assert new_speech(decl, carrier + _words(n, lang), lang) == str(n)


@settings(max_examples=300, deadline=None)
@given(case=in_bounds(), zeros=st.integers(0, 3), hash_key=st.booleans())
def test_a_number_in_bounds_keyed_reads_back(case: tuple[int, Decl], zeros: int, hash_key: bool) -> None:
    n, decl = case
    assert new_keypad(decl, "0" * zeros + str(n) + ("#" if hash_key else "")) == str(n)


@settings(max_examples=200, deadline=None)
@given(n=st.integers(0, 10**15), decl=st.sampled_from(DECLS))
def test_a_canonical_value_is_a_fixed_point_of_canon(n: int, decl: Decl) -> None:
    lo, hi = _bounds(decl)
    got = T.canon(str(n), "dtmf", decl, ctx())
    assert got == (str(n) if lo <= n and (hi is None or n <= hi) else None)


@settings(max_examples=200, deadline=None)
@given(n=st.integers(0, 999_999), frac=st.integers(0, 99), lang=st.sampled_from(LANGS))
def test_a_fraction_or_a_currency_word_never_reads(n: int, frac: int, lang: str) -> None:
    dollars = "dólares" if lang.startswith("es") else "dollars"
    for text in (f"{n}.{frac}", f"{n} {dollars}", f"{_words(n, lang)} {dollars}", f"${n}"):
        assert new_speech(OPEN, text, lang) is None


_VOCAB = sorted({*NUMBER_WORDS["en"], *NUMBER_WORDS["es"], "dollars", "dolares", "cents", "and", "con",
                 "y", "it's", "$", "250", "1,000", "12.50", "3", "-", "*", "#", "0250"})
soup = st.tuples(st.lists(st.sampled_from(_VOCAB), max_size=7).map(" ".join), st.sampled_from(LANGS))


@settings(max_examples=400, deadline=None)
@given(said=soup, decl=st.sampled_from(DECLS))
def test_whatever_is_said_reads_as_valid_canonical_or_nothing(said: tuple[str, str], decl: Decl) -> None:
    text, lang = said
    _valid_and_canonical(new_speech(decl, text, lang), decl)
    n = parse_number(normalize(text, lang), lang)
    assert n is None or n >= 0


keypad = st.one_of(st.from_regex(r"0{0,3}\d{1,7}#?", fullmatch=True), st.text(alphabet="0123456789*#", max_size=10))


@settings(max_examples=300, deadline=None)
@given(keys=keypad, decl=st.sampled_from(DECLS))
def test_a_keyed_number_is_valid_canonical_and_has_no_star(keys: str, decl: Decl) -> None:
    got = new_keypad(decl, keys)
    _valid_and_canonical(got, decl)
    if "*" in keys:
        assert got is None


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("decl", [CHECKS, OPEN])
def test_conformance(lang: str, decl: Decl) -> None:
    speech = st.one_of(st.integers(0, 999_999).map(lambda n: _words(n, lang)), soup.map(lambda s: s[0]))
    values = st.one_of(st.integers(0, 10**6).map(str), st.text(max_size=8))
    conf.check_all(T, decl, ctx(lang), speech=speech, values=values, keypad=keypad)
