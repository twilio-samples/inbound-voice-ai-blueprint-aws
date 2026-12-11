"""The ``currency`` slot type: examples of its speech and keypad readings, every value it reads is
valid and already canonical, a canonical value keyed as dollars ``*`` cents reads back as itself,
it rejects malformed constraints, never takes a resolver value, and meets the type conformance
properties."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.speech import en_number, es_number, money_words
from owlbank.slots.normalize import NUMBER_WORDS
from owlbank.slots.resolver import SYSTEM_PROMPT
from owlbank.slots.types import Decl
from owlbank.slots.types.currency import CurrencyType
from owlbank.slots.types.base import ReadBack, SlotType, TypeCtx
from tests.property import slot_type_conformance as conf

TODAY = date(2026, 10, 12)
T = CurrencyType()
AMOUNT = Decl("currency", {"min": "1", "max": "5000", "currency": "USD"})
OPEN = Decl("currency", {})
DECLS = (AMOUNT, OPEN, Decl("currency", {"min": 10.5, "max": 99}),
         Decl("currency", {"currency": "EUR"}))
LANGS = ("en-US", "es-US")


def ctx(lang: str = "en-US") -> TypeCtx:
    return TypeCtx(lang=lang, today=TODAY)


def new_speech(d: Decl, text: str, lang: str) -> str | None:
    got = T.parse_speech(text, d, ctx(lang))
    return None if got is None else got.value


def new_keypad(d: Decl, keys: str) -> str | None:
    got = T.parse_keypad(keys, d, ctx())
    return None if got is None else got.value


# ------------------------------------------------------------------ examples


@pytest.mark.parametrize("speech,lang,value", [
    ("two hundred fifty dollars", "en-US", "250.00"), ("$250", "en-US", "250.00"),
    ("250", "en-US", "250.00"), ("two hundred and fifty", "en-US", "250.00"),
    ("$1,234.56", "en-US", "1234.56"), ("fifty dollars and twenty five cents", "en-US", "50.25"),
    ("one thousand two hundred thirty four dollars and fifty six cents", "en-US", "1234.56"),
    ("doscientos cincuenta", "es-US", "250.00"),
    ("cien dólares con cincuenta centavos", "es-US", "100.50"),
    ("nine thousand nine hundred ninety nine dollars", "en-US", None),
    ("two five", "en-US", None), ("two fifty", "en-US", None), ("", "en-US", None),
    ("fifty cents", "en-US", None), ("it's about 1,000 bucks", "en-US", "1000.00"),
])
def test_speech_examples(speech: str, lang: str, value: str | None) -> None:
    assert new_speech(AMOUNT, speech, lang) == value


@pytest.mark.parametrize("keys,value", [
    ("25*50", "25.50"), ("250", "250.00"), ("250#", "250.00"), ("250*00", "250.00"),
    ("250*00#", "250.00"), ("250*5", None), ("250*005", None), ("25*5", None), ("250*", None),
    ("250##", None), ("250#*00", None), ("9999", None), ("25*505", None), ("*50", None), ("", None),
    ("0", None),
])
def test_keypad_examples(keys: str, value: str | None) -> None:
    assert new_keypad(AMOUNT, keys) == value


@pytest.mark.parametrize("raw,want", [
    ("250", "250.00"), ("250.5", "250.50"), ("250.00", "250.00"), ("12.345", None), ("-1", None),
    ("abc", None), ("5000.01", None), ("1", "1.00"), (" 42.1 ", "42.10"), ("0.99", None),
])
def test_canon_examples(raw: str, want: str | None) -> None:
    assert T.canon(raw, "speech", AMOUNT, ctx()) == want


def test_only_usd_slots_parse_speech() -> None:
    eur = Decl("currency", {"currency": "EUR"})
    assert new_speech(eur, "two hundred fifty dollars", "en-US") is None
    assert new_speech(Decl("currency", {"currency": "usd"}), "250", "en-US") == "250.00"


def test_a_resolver_value_grounds_only_in_one_stretch_of_the_words() -> None:
    assert T.ground("250", "two hundred fifty dollars", AMOUNT, ctx()) == "250.00"
    assert T.ground("120.00", "uh let's do like a hundred and twenty bucks", AMOUNT, ctx()) == "120.00"
    said = "three hundred, no, make it two hundred"
    assert T.ground("200.00", said, AMOUNT, ctx()) == "200.00"
    assert T.ground("300.00", said, AMOUNT, ctx()) == "300.00"
    assert T.ground("500.00", said, AMOUNT, ctx()) is None
    assert T.ground("230.00", "two hundred twenty, no, thirty", AMOUNT, ctx()) is None


@pytest.mark.parametrize("c", [
    {"max": "abc"}, {"min": "bogus"}, {"min": True}, {"max": [1]}, {"min": None},
    {"min": "NaN"}, {"max": "Infinity"}, {"currency": "EUR"}, {"currency": 1},
    {"length": 4}, {"min": "10", "max": "5"},
])
def test_malformed_constraints_are_rejected(c: dict[str, object]) -> None:
    assert T.check_constraints(c)


@pytest.mark.parametrize("c", [
    {}, {"min": "1.00", "max": "5000.00", "currency": "USD"}, {"min": 1, "max": 5000.5},
    {"currency": "usd"}, {"min": "5", "max": "5"},
])
def test_valid_constraints_are_accepted(c: dict[str, object]) -> None:
    assert T.check_constraints(c) == []


def test_every_bad_key_is_reported() -> None:
    problems = T.check_constraints({"max": "abc", "min": "bogus", "colour": "red"})
    assert len(problems) == 3


def test_text_members_are_todays_resolver_text() -> None:
    assert T.canonical_clause() in SYSTEM_PROMPT
    assert T.guidance() == ""
    assert dict(T.kind_clauses()) == {}


def test_flags_and_categories() -> None:
    assert isinstance(T, SlotType)
    assert (T.name, T.has_options, T.registers_exact_value, T.span_masked) == (
        "currency", False, True, False)
    assert T.case_categories == frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot", "intent_switch",
        "should_not_accept"})


@pytest.mark.parametrize("value,lang,text", [
    ("250.00", "en-US", "250 dollars"), ("1.00", "en-US", "1 dollar"),
    ("250.50", "en-US", "250 dollars and 50 cents"), ("0.01", "en-US", "1 cent"),
    ("250.00", "es-US", "250 dólares"), ("1.01", "es-US", "1 dólar con 1 centavo"),
])
def test_spoken(value: str, lang: str, text: str) -> None:
    assert T.spoken(value, lang, ctx(lang)) == text
    assert text in T.scrub_forms(value, lang)
    assert value in T.scrub_forms(value, lang)


def test_read_back_in_the_spoken_form_never_sensitive_and_no_early_finish() -> None:
    assert T.readback("250.00", AMOUNT, ctx(), sensitive=False) == ReadBack("250 dollars")
    assert T.readback("250.00", AMOUNT, ctx(), sensitive=True) is None
    assert T.early("two hundred fifty dollars", AMOUNT, ctx()) is None


# ------------------------------------------------------------------ generators


def _valid_and_canonical(value: str | None, decl: Decl) -> None:
    """A value the type gives is valid for ``decl`` and its own canonical form."""
    if value is not None:
        assert T.validate(value, decl, ctx())
        assert T.canon(value, "speech", decl, ctx()) == value

_cents = st.integers(min_value=0, max_value=999_999_99)


def _words(n: int, lang: str) -> str:
    return es_number(n) if lang.startswith("es") else en_number(n)


@st.composite
def spoken_amounts(draw: st.DrawFn) -> tuple[str, str]:
    """An amount said the ways callers say them, in either language."""
    lang = draw(st.sampled_from(LANGS))
    cents = draw(_cents)
    amount = Decimal(cents) / 100
    dollars, rest = divmod(cents, 100)
    es = lang.startswith("es")
    major = "dolares" if es else draw(st.sampled_from(["dollars", "bucks", "dollar"]))
    form = draw(st.integers(0, 6))
    if form == 0:
        text = money_words(amount, lang)
    elif form == 1:
        text = f"${dollars:,}.{rest:02d}" if rest else f"${dollars:,}"
    elif form == 2:
        text = f"{dollars}.{rest:02d}" if rest else str(dollars)
    elif form == 3:
        text = f"{_words(dollars, lang)} {major}"
    elif form == 4:
        joiner = draw(st.sampled_from(["con", "y"] if es else ["and", ""]))
        text = f"{_words(dollars, lang)} {major} {joiner} {_words(rest, lang)}"
    elif form == 5:
        text = _words(dollars, lang).replace("-", " ")
    else:
        text = f"{rest} {'centavos' if es else 'cents'}"
    carrier = draw(st.sampled_from(["", "it's ", "son ", "about ", "please "]))
    return carrier + text, lang


_VOCAB = sorted({*NUMBER_WORDS["en"], *NUMBER_WORDS["es"], "dollars", "dolares", "cents",
                 "centavos", "and", "con", "y", "it's", "$", "250", "1,000", "12.50", "3", "bucks"})
soup = st.tuples(st.lists(st.sampled_from(_VOCAB), max_size=7).map(" ".join), st.sampled_from(LANGS))


@settings(max_examples=400, deadline=None)
@given(said=st.one_of(spoken_amounts(), soup), decl=st.sampled_from(DECLS))
def test_a_spoken_amount_is_valid_and_canonical(said: tuple[str, str], decl: Decl) -> None:
    text, lang = said
    _valid_and_canonical(new_speech(decl, text, lang), decl)


keypad = st.one_of(
    st.from_regex(r"\d{1,7}(\*\d{1,3})?#?", fullmatch=True),
    st.text(alphabet="0123456789*#", max_size=10),
)


@settings(max_examples=300, deadline=None)
@given(keys=keypad, decl=st.sampled_from(DECLS))
def test_a_keyed_amount_is_valid_and_canonical(keys: str, decl: Decl) -> None:
    _valid_and_canonical(new_keypad(decl, keys), decl)


@settings(max_examples=200, deadline=None)
@given(raw=st.one_of(st.from_regex(r"-?\d{1,6}(\.\d{0,3})?", fullmatch=True), st.text(max_size=8)),
       decl=st.sampled_from(DECLS))
def test_canon_is_valid_and_a_fixed_point(raw: str, decl: Decl) -> None:
    _valid_and_canonical(T.canon(raw, "dtmf", decl, ctx()), decl)


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("decl", [AMOUNT, OPEN])
def test_conformance(lang: str, decl: Decl) -> None:
    speech = st.one_of(spoken_amounts().filter(lambda s: s[1] == lang).map(lambda s: s[0]),
                       soup.map(lambda s: s[0]))
    values = st.one_of(_cents.map(lambda c: f"{Decimal(c) / 100:.2f}"), st.text(max_size=8))
    conf.check_all(T, decl, ctx(lang), speech=speech, values=values, keypad=keypad)


_canonical = _cents.map(lambda c: f"{Decimal(c) / 100:.2f}")


@settings(max_examples=300, deadline=None)
@given(value=_canonical, hash_key=st.booleans())
def test_a_canonical_value_keyed_as_dollars_star_cents_reads_back_as_itself(value: str, hash_key: bool) -> None:
    dollars, cents = value.split(".")
    keys = f"{dollars}*{cents}" + ("#" if hash_key else "")
    assert new_keypad(OPEN, keys) == value
    if cents == "00":
        assert new_keypad(OPEN, dollars + ("#" if hash_key else "")) == value


@settings(max_examples=200, deadline=None)
@given(value=_canonical, decl=st.sampled_from(DECLS))
def test_a_canonical_value_is_a_fixed_point_of_canon(value: str, decl: Decl) -> None:
    got = T.canon(value, "dtmf", decl, ctx())
    assert got in (None, value)
    if got is not None:
        assert T.canon(got, "speech", decl, ctx()) == got


@settings(max_examples=200, deadline=None)
@given(dollars=st.integers(0, 99_999), cents=st.one_of(st.from_regex(r"[0-9]", fullmatch=True),
                                                       st.from_regex(r"[0-9]{3,5}", fullmatch=True)))
def test_star_with_other_than_two_cent_digits_never_matches(dollars: int, cents: str) -> None:
    assert new_keypad(OPEN, f"{dollars}*{cents}") is None
    assert new_keypad(OPEN, f"{dollars}*{cents}#") is None
