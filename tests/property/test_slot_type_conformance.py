"""The slot-type conformance checks catch what they claim to catch.

A small three-digit toy type passes every check. Each broken variant breaks exactly one property,
and the matching check must fail on it, so a check that silently stops checking is caught here.
Every registered type then runs the whole suite in both languages, as the registry holds it, on
replies drawn from a vocabulary that mixes every type's words.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import pytest
from hypothesis import strategies as st

from owlbank.slots.types import Decl
from owlbank.slots.types.base import Early, Mask, Parsed, ReadBack, SlotType, TypeCtx, TypeDefaults
from owlbank.slots.types.registry import REGISTRY, build
from tests.property import slot_type_conformance as conf

_WORDS = {"en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
          "es": ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]}
_THREE = re.compile(r"(?<!\d)\d{3}(?!\d)")

DECL = Decl("digits", {"length": 3})
CTX = TypeCtx(lang="en-US", today=date(2026, 1, 5))

_filler = st.lists(st.sampled_from(["my", "pin", "is", "uh", "the", "number", "okay"]), max_size=3)
_three = st.text(alphabet="0123456789", min_size=3, max_size=3)
SPEECH = st.one_of(
    st.tuples(_filler, _three, _filler).map(lambda p: " ".join([*p[0], p[1], *p[2]])),
    _filler.map(" ".join),
)
VALUES = st.text(alphabet="0123456789a", max_size=5)
KEYPAD = st.text(alphabet="0123456789", min_size=1, max_size=5)


class Pin3(TypeDefaults):
    """A toy type: exactly three digits, said as numerals, read in digit words."""

    name: ClassVar[str] = "pin3"
    case_categories: ClassVar[frozenset[str]] = frozenset({"exact"})

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        return [f"unknown constraint {k!r}" for k in sorted(c) if k != "length"]

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        m = _THREE.search(text)
        return Parsed(m.group(), span=m.span()) if m else None

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        return Parsed(digits) if self.validate(digits, d, ctx) else None

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        return len(value) == 3 and value.isascii() and value.isdigit()

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        parsed = self.parse_speech(partial, d, ctx)
        return Early(parsed.value) if parsed else None

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        words = _WORDS[lang[:2]]
        return " ".join(words[int(c)] for c in value)

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        return (value, self.spoken(value, lang, CTX))

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        return None if sensitive else ReadBack(self.spoken(value, ctx.lang, ctx))


class ParsesInvalid(Pin3):
    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        parsed = super().parse_speech(text, d, ctx)
        return Parsed(parsed.value + "0", span=parsed.span) if parsed else None

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        return None


class KeypadInvalid(Pin3):
    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        return Parsed(digits)


class Fickle(Pin3):
    """Validation that alternates between calls."""

    def __init__(self) -> None:
        self.calls = 0

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        self.calls += 1
        return self.calls % 2 == 0


class EarlyGuesses(Pin3):
    """Claims a value the final parse doesn't give."""

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        parsed = self.parse_speech(partial, d, ctx)
        if parsed is None or parsed.value == parsed.value[::-1]:
            return None
        return Early(parsed.value[::-1])


class MasksNothing(Pin3):
    def mask(self, value: str, parsed: Parsed) -> Mask:
        return Mask()


class ScrubsValueOnly(Pin3):
    """Forgets to register the spoken form."""

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        return (value,)


class ReadsBackSensitive(Pin3):
    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        return ReadBack(self.spoken(value, ctx.lang, ctx))


def test_conforming_toy_passes_every_check() -> None:
    conf.check_all(Pin3(), DECL, CTX, speech=SPEECH, values=VALUES, keypad=KEYPAD)


def test_conforming_toy_satisfies_the_protocol() -> None:
    t: SlotType = Pin3()
    assert isinstance(t, SlotType)


def test_object_missing_members_is_not_a_slot_type() -> None:
    class Partial:
        name = "partial"

    with pytest.raises(AssertionError, match="does not implement SlotType"):
        conf.check_all(Partial(), DECL, CTX, speech=SPEECH, values=VALUES)


@pytest.mark.parametrize(("broken", "check", "message"), [
    (ParsesInvalid(), lambda t: conf.check_parsed_validates(t, DECL, CTX, SPEECH), "speech parse"),
    (KeypadInvalid(), lambda t: conf.check_parsed_validates(t, DECL, CTX, SPEECH, KEYPAD), "keypad parse"),
    (Fickle(), lambda t: conf.check_deterministic(t, DECL, CTX, VALUES, SPEECH), "validate varies"),
    (EarlyGuesses(), lambda t: conf.check_early_matches_parse(t, DECL, CTX, SPEECH), "early claimed"),
    (MasksNothing(), lambda t: conf.check_sensitive_hidden(t, DECL, CTX, SPEECH), "survives the mask"),
    (ScrubsValueOnly(), lambda t: conf.check_sensitive_hidden(t, DECL, CTX, SPEECH), "survives the en-US scrub"),
    (ReadsBackSensitive(), lambda t: conf.check_sensitive_hidden(t, DECL, CTX, SPEECH), "reads back"),
], ids=lambda v: type(v).__name__ if isinstance(v, TypeDefaults) else "")
def test_broken_toy_fails_its_check(broken: SlotType, check: Any, message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        check(broken)


def test_defaults_fail_closed() -> None:
    class Bare(TypeDefaults):
        name: ClassVar[str] = "bare"

    t = Bare()
    assert isinstance(t, SlotType)
    assert not t.declares_options and t.constraint_keys == ()
    assert t.check_constraints({"length": 3}) == ["unknown constraint 'length'"]
    assert t.parse_speech("one two three", DECL, CTX) is None
    assert t.parse_keypad("123", DECL, CTX) is None
    assert not t.validate("123", DECL, CTX)
    assert t.canon("123", "model", DECL, CTX) is None
    assert t.early("123", DECL, CTX) is None
    assert t.ground("123", "123", DECL, CTX) is None
    assert t.readback("123", DECL, CTX, sensitive=False) is None
    assert t.mask("123", Parsed("123")) == Mask(whole=True)
    assert Mask(whole=True).apply("my pin is 123", "[x]") == "[x]"


def test_default_ground_needs_the_utterance_to_carry_the_value() -> None:
    t = Pin3()
    assert t.ground("123", "it is 123", DECL, CTX) == "123"
    assert t.ground("123", "it is 124", DECL, CTX) is None


def test_mask_apply_merges_spans_and_reads_number_runs() -> None:
    assert Mask(spans=((3, 6), (5, 9))).apply("my pin is", "[x]") == "my [x]"
    assert Mask(value_runs=(0,)).apply("it is one two three ok", "[x]") == "it is [x] ok"
    assert Mask(value_runs=(7,)).apply("it is one two", "[x]") == "it is one two"


def test_registry_rejects_repeated_names() -> None:
    with pytest.raises(ValueError, match="registered twice"):
        build(Pin3(), Pin3())
    assert list(build(Pin3())) == ["pin3"]


@pytest.mark.parametrize("t", list(REGISTRY.values()), ids=list(REGISTRY))
def test_registered_types_implement_the_protocol(t: SlotType) -> None:
    assert isinstance(t, SlotType)
    assert REGISTRY[t.name] is t


@pytest.mark.parametrize("t", list(REGISTRY.values()), ids=list(REGISTRY))
def test_registered_flags_agree_with_the_types_rules(t: SlotType) -> None:
    """``declares_options`` implies an option list, and ``constraint_keys`` (the admin API's hint)
    names exactly the keys :meth:`check_constraints` doesn't call unknown."""
    assert t.has_options or not t.declares_options
    unknown = {k for k in (*t.constraint_keys, "not_a_constraint")
               if f"unknown constraint {k!r}" in t.check_constraints({k: None})}
    assert unknown == {"not_a_constraint"}


# ------------------------------------------------------------------- every registered type

_CATALOG = json.loads((Path(__file__).resolve().parents[2] / "data" / "prompt_catalog.json").read_text())
_TODAY = date(2026, 10, 20)

#: Words of every type in each language, so each type also meets the others' replies.
_VOCAB = {
    "en": [*_WORDS["en"], "oh", "double", "twenty", "fifty", "hundred", "thousand", "dollars", "cents",
           "and", "point", "yes", "no", "yeah", "nope", "checking", "savings", "credit card", "the",
           "second", "last", "one", "January", "March", "December", "tomorrow", "the 5th", "2026", "my",
           "um", "sorry", "I", "mean", "it's", "please", "1", "202", "555", "0101", "250.75", "$40"],
    "es": [*_WORDS["es"], "doble", "veinte", "cincuenta", "cien", "mil", "dólares", "centavos", "y",
           "punto", "sí", "no", "claro", "cheques", "ahorros", "tarjeta de crédito", "la", "segunda",
           "última", "enero", "marzo", "diciembre", "mañana", "el 5", "de", "2026", "mi", "eh", "perdón",
           "digo", "es", "por favor", "1", "202", "555", "0101", "250.75"],
}


def _replies(lang: str) -> st.SearchStrategy[str]:
    words = st.sampled_from(_VOCAB[lang[:2]])
    return st.lists(words, min_size=1, max_size=8).map(" ".join)


def _labels(lang: str) -> dict[str, str]:
    return {e["key"]: e["text"] for e in _CATALOG["entries"] if e["lang"] == lang}


@dataclass(frozen=True)
class _Case:
    """How the suite drives one registered type: its declaration, the values to validate, the
    keys to press and whether its values can be sensitive."""

    decl: Decl
    values: st.SearchStrategy[str]
    keypad: st.SearchStrategy[str]
    sensitive: bool = True
    ctx: Callable[[str], TypeCtx] = lambda lang: TypeCtx(lang=lang, today=_TODAY)


_DIGITS = st.text("0123456789", max_size=12)
_CASES: dict[str, _Case] = {
    "digits": _Case(Decl("digits", {"length": 4}), _DIGITS, st.text("0123456789#*", max_size=6)),
    "phone": _Case(Decl("phone", {"length": 10}), _DIGITS, st.text("0123456789#", max_size=12)),
    "yes_no": _Case(Decl("yes_no"), st.sampled_from(["yes", "no", "Yes", "maybe", ""]),
                    st.text("0123456789#*", max_size=3), sensitive=False),
    "choice": _Case(
        Decl("choice", {"options": [{"value": "checking", "labelKey": "account.checking"},
                                    {"value": "savings", "labelKey": "account.savings"},
                                    {"value": "credit_card", "labelKey": "account.credit_card"}]}),
        st.sampled_from(["checking", "savings", "credit_card", "red", ""]), st.text("0123456789#*", max_size=2),
        # A choice is masked by span, never by exact value (its own test checks the span mask), so
        # the exact-value scrub check does not apply.
        sensitive=False,
        ctx=lambda lang: TypeCtx(lang=lang, today=_TODAY, labels=_labels(lang), listed=("savings", "checking"))),
    "currency": _Case(Decl("currency", {"min": "1", "max": "5000", "currency": "USD"}),
                      st.from_regex(r"\d{1,5}\.\d{2}", fullmatch=True) | st.text(max_size=8),
                      st.from_regex(r"\d{1,6}(\*\d{1,3})?#?", fullmatch=True)),
    "number": _Case(Decl("number", {"min": 1, "max": 5000}),
                    st.integers(0, 99_999).map(str) | st.from_regex(r"0\d{1,4}", fullmatch=True)
                    | st.text(max_size=8),
                    st.from_regex(r"\d{1,6}#?", fullmatch=True) | st.text("0123456789#*", max_size=6)),
    "date": _Case(Decl("date", {"min": "2026-10-12", "max": "2027-01-31"}),
                  st.dates().map(date.isoformat) | st.text(max_size=10),
                  st.from_regex(r"\d{6,8}#?", fullmatch=True)),
}


def test_every_registered_type_has_a_conformance_case() -> None:
    assert set(_CASES) == set(REGISTRY)


@pytest.mark.parametrize("lang", conf.LANGS)
@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_registered_type_passes_the_suite(name: str, lang: str) -> None:
    case = _CASES[name]
    conf.check_all(REGISTRY[name], case.decl, case.ctx(lang), speech=_replies(lang), values=case.values,
                   keypad=case.keypad, sensitive=case.sensitive)
