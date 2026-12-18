"""The ``choice`` slot type and its properties.

* Examples: spoken names and aliases of policy options, declared options' labels, ordinals, early
  finish, keypad, hints and the spoken option name, each with its pinned result.
* Generated replies in both languages (names, aliases, ordinals, carrier words, fillers) give only
  a known option, with a span inside the reply; an early finish agrees with the full parse.
* The resolver's option is accepted only as a known option value.
* Conformance.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank import slot_policy
from owlbank.policy import Policy
from owlbank.slots import engine
from owlbank.slots.resolver import SYSTEM_PROMPT
from owlbank.slots.types import Decl, OptionView
from owlbank.slots.types.base import Early, GatherSpec, ReadBack, TypeCtx
from owlbank.slots.types.choice import (
    ORDINAL_WORDS,
    TYPE,
    ground_candidates,
    ground_choice,
    keypad_value,
    option_where,
    ordinal_where,
)
from owlbank.slots.types.registry import REGISTRY
from tests.property import slot_type_conformance as conf

DATA = Path(__file__).resolve().parents[2] / "data"
CATALOG = json.loads((DATA / "prompt_catalog.json").read_text())
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CARD = POLICY.slot("card")
TODAY = date(2026, 10, 20)

ACCOUNT = Decl("choice", {"options": [
    {"value": "checking", "labelKey": "account.checking"},
    {"value": "savings", "labelKey": "account.savings"},
]})
ACCOUNT3 = Decl("choice", {"options": [
    {"value": "checking", "labelKey": "account.checking"},
    {"value": "savings", "labelKey": "account.savings"},
    {"value": "credit_card", "labelKey": "account.credit_card"},
]})
ACCOUNT3_VALUES = ("checking", "savings", "credit_card")
CARD_VALUES = tuple(o.value for o in CARD.options)

Hit = tuple[str, str, tuple[int, int] | None]


def texts(lang: str) -> dict[str, str]:
    return {e["key"]: e["text"] for e in CATALOG["entries"] if e["lang"] == lang}


def cards(lang: str = "en-US", only: tuple[str, ...] | None = None) -> tuple[OptionView, ...]:
    t = texts(lang)
    return tuple(OptionView(value=o.value, name=t[f"option.card.{o.value}"],
                            aliases=tuple(o.aliases.get(lang, ())))
                 for o in CARD.options if only is None or o.value in only)


def card_ctx(lang: str = "en-US", *, held: tuple[str, ...] | None = None, listed: tuple[str, ...] = (),
             other_labels: tuple[str, ...] = (), known: tuple[OptionView, ...] | None = None) -> TypeCtx:
    return TypeCtx(lang=lang, today=TODAY, label=texts(lang)["label.card"], other_labels=other_labels,
                   labels=texts(lang), options=cards(lang, held),
                   known_options=cards(lang) if known is None else known, listed=listed)


def decl_ctx(lang: str = "en-US", listed: tuple[str, ...] = ()) -> TypeCtx:
    return TypeCtx(lang=lang, today=TODAY, labels=texts(lang), listed=listed)


def card_hit(text: str, lang: str, listed: tuple[str, ...] = ()) -> Hit | None:
    hit = TYPE.match_speech(text, CARD.decl, card_ctx(lang, listed=listed))
    return (hit[0].value, hit[1], hit[0].span) if hit is not None else None


def decl_parse(decl: Decl, text: str, lang: str) -> tuple[str | None, tuple[int, int] | None]:
    got = TYPE.parse_speech(text, decl, decl_ctx(lang))
    return (got.value, got.span) if got is not None else (None, None)


def _within(span: tuple[int, int] | None, text: str) -> bool:
    return span is not None and 0 <= span[0] < span[1] <= len(text)


# ------------------------------------------------------------------------------ examples


@pytest.mark.parametrize(("speech", "lang", "value", "span"), [
    ("Checking", "en-US", "checking", (0, 8)), ("my savings account", "en-US", "savings", (3, 10)),
    ("Savings, please.", "en-US", "savings", (0, 7)), ("the savings one", "en-US", "savings", (4, 11)),
    ("Yeah, I want the one for my savings", "en-US", None, None), ("Um, the other one", "en-US", None, None),
    ("Agent", "en-US", None, None),
])
def test_declared_options(speech: str, lang: str, value: str | None, span: tuple[int, int] | None) -> None:
    assert decl_parse(ACCOUNT, speech, lang) == (value, span)


@pytest.mark.parametrize(("speech", "value"), [
    ("Ahorros", "savings"), ("cheques", "checking"), ("La cuenta de ahorros", "savings"),
    ("Mi tarjeta de crédito", "credit_card"), ("tarjeta de credito", "credit_card"),
])
def test_spanish_declared_options(speech: str, value: str) -> None:
    got, span = decl_parse(ACCOUNT3, speech, "es-US")
    assert got == value and _within(span, speech)


def test_declared_span() -> None:
    text = "the savings one"
    value, span = decl_parse(ACCOUNT, text, "en-US")
    assert value == "savings" and span is not None and text[slice(*span)] == "savings"
    got = TYPE.parse_speech("my savings account", ACCOUNT, decl_ctx())
    assert got is not None
    assert TYPE.mask(got.value, got).apply("my savings account", "[account]") == "my [account] account"


@pytest.mark.parametrize(("speech", "lang", "listed", "want"), [
    ("red", "en-US", (), ("red", "alias", (0, 3))),
    ("purple", "en-US", ("red", "purple"), ("purple", "alias", (0, 6))),
    ("the red one", "en-US", (), ("red", "alias", (4, 7))),
    ("OwlBank Purple Card", "en-US", (), ("purple", "speech", (0, 14))),
    ("my purple card", "en-US", (), ("purple", "alias", (3, 9))),
    ("la roja", "es-US", (), ("red", "alias", (3, 7))),
    ("the OwlBank card", "en-US", (), None),
    ("red or purple", "en-US", (), None),
    ("yes red", "en-US", (), None),
    ("the second one", "en-US", ("red", "purple"), ("purple", "ordinal", (4, 10))),
    ("the second one", "en-US", ("purple", "red", "rewards"), ("red", "ordinal", (4, 10))),
    ("the last one", "en-US", ("red", "purple"), ("purple", "ordinal", (4, 8))),
    ("the last one", "en-US", ("red", "purple", "rewards"), ("rewards", "ordinal", (4, 8))),
    ("la segunda", "es-US", ("red", "purple"), ("purple", "ordinal", (3, 10))),
    ("la última", "es-US", ("rewards", "purple", "red"), ("red", "ordinal", (3, 9))),
    ("the third one", "en-US", ("red", "purple"), None),
    ("the first or the second", "en-US", ("red", "purple"), None),
    ("the second one", "en-US", (), None),
    ("Tarjeta OwlBank de Recompensas", "es-US", (), ("rewards", "speech", (8, 30))),
])
def test_policy_options(speech: str, lang: str, listed: tuple[str, ...], want: Hit | None) -> None:
    assert card_hit(speech, lang, listed) == want


def test_names_win_over_ordinals() -> None:
    assert card_hit("purple", "en-US", ("red", "purple")) == ("purple", "alias", (0, 6))


ORDINAL_CASES: list[tuple[str, str, int, tuple[int, tuple[int, int]] | None,
                          tuple[int, tuple[int, int]] | None]] = [
    ("the second one", "en-US", 2, (1, (4, 10)), (1, (4, 10))),
    ("the second one", "en-US", 3, (1, (4, 10)), (1, (4, 10))),
    ("second", "en-US", 2, (1, (0, 6)), (1, (0, 6))),
    ("The first one, please.", "en-US", 3, (0, (4, 9)), (0, (4, 9))),
    ("the third card", "en-US", 3, (2, (4, 9)), None),
    ("the last one", "en-US", 2, (1, (4, 8)), (1, (4, 8))),
    ("the last one", "en-US", 3, (2, (4, 8)), (2, (4, 8))),
    ("la segunda", "es-US", 2, (1, (3, 10)), (1, (3, 10))),
    ("el primero", "es-US", 3, (0, (3, 10)), (0, (3, 10))),
    ("la tercera tarjeta", "es-US", 3, (2, (3, 10)), None),
    ("la última", "es-US", 3, (2, (3, 9)), (2, (3, 9))),
    ("el último", "es-US", 2, (1, (3, 9)), (1, (3, 9))),
    ("the third one", "en-US", 2, None, None),
    ("la tercera", "es-US", 2, None, None),
    ("the first one", "en-US", 0, None, None),
    ("the first or the second", "en-US", 3, None, None),
    ("first second", "en-US", 3, None, None),
    ("la primera o la segunda", "es-US", 3, None, None),
    ("yes the second one", "en-US", 3, None, None),
    ("the second to last", "en-US", 3, None, None),
    ("I'll take the second one", "en-US", 3, None, None),
    ("the one", "en-US", 3, None, None),
    ("", "en-US", 3, None, None),
    ("segunda", "en-US", 3, None, None),
    ("The second one", "en-US", 3, (1, (4, 10)), (1, (4, 10))),
    ("la Última", "es-US", 3, (2, (3, 9)), (2, (3, 9))),
]


@pytest.mark.parametrize(("text", "lang", "n", "labelled", "bare"), ORDINAL_CASES)
def test_ordinal_where(text: str, lang: str, n: int, labelled: tuple[int, tuple[int, int]] | None,
                       bare: tuple[int, tuple[int, int]] | None) -> None:
    """With the slot's label, a trailing label word ("card", "tarjeta") is allowed after the
    ordinal; without it, only the ordinal and its carrier words."""
    assert ordinal_where(text, lang, n, label=texts(lang)["label.card"]) == labelled
    assert ordinal_where(text, lang, n) == bare


EARLY_CASES: list[tuple[str, tuple[str, ...], tuple[str, ...], str | None]] = [
    ("red", (), (), "red"), ("the red one", (), (), "red"), ("OwlBank Purple Card", (), (), "purple"),
    ("my purple card", (), (), "purple"), ("red no", (), (), None), ("yes red", (), (), None),
    ("the OwlBank card", (), (), None), ("red or purple", (), (), None), ("yes", (), (), None),
    ("no", (), (), None), ("", (), (), None), ("the", (), (), None), ("uh", (), (), None),
    ("the rewards card", (), (), None), ("red please, that's right", (), (), None),
    ("the second one", ("red", "purple"), (), "purple"), ("the last one", ("purple", "red"), (), "red"),
    ("the second one", (), (), None), ("the third one", ("red", "purple"), (), None),
    ("red zip code", (), ("zip code",), None), ("red", (), ("zip code",), "red"),
]


@pytest.mark.parametrize(("text", "listed", "others", "want"), EARLY_CASES)
def test_early(text: str, listed: tuple[str, ...], others: tuple[str, ...], want: str | None) -> None:
    got = TYPE.early(text, CARD.decl, card_ctx(held=("red", "purple"), listed=listed, other_labels=others))
    assert got == (Early(want) if want is not None else None)


@pytest.mark.parametrize(("text", "want"), [("la roja", "red"), ("roja no", None), ("sí, la morada", None),
                                            ("la segunda", "purple")])
def test_early_spanish(text: str, want: str | None) -> None:
    held, listed = ("red", "purple"), ("red", "purple")
    got = TYPE.early(text, CARD.decl, card_ctx("es-US", held=held, listed=listed))
    assert got == (Early(want) if want is not None else None)


def test_early_name_shared_with_an_option_not_held() -> None:
    shared = (OptionView("red", "OwlBank Red Card", ("owlbank card",)),
              OptionView("purple", "OwlBank Purple Card", ("owlbank card",)))
    ctx = replace(card_ctx(), options=shared[:1], known_options=shared)
    assert TYPE.early("the owlbank card", CARD.decl, ctx) is None
    ctx = replace(card_ctx(), options=shared[:1], known_options=())
    assert TYPE.early("the owlbank card", CARD.decl, ctx) == Early("red")


@pytest.mark.parametrize(("digits", "want"), [
    ("1", "checking"), ("2", "savings"), ("3", "credit_card"), ("2#", "savings"), ("0", None), ("", None),
    ("12", None), ("*", None),
])
def test_declared_keypad(digits: str, want: str | None) -> None:
    got = TYPE.parse_keypad(digits, ACCOUNT3, decl_ctx())
    assert (got.value if got is not None else None) == want


def _settings_with_keys(keys: dict[str, str]) -> slot_policy.SlotSettings:
    opts = tuple(slot_policy.OptionDef(o.value, o.aliases, keys.get(o.value)) for o in CARD.options)
    return replace(CARD, options=opts)


def _reference_key(digits: str, explicit: Mapping[str, str], caller: Sequence[str]) -> str | None:
    """The rule written out: an option's own key picks it (nothing when it isn't the caller's);
    any other key is a 1-based position among the caller's options without a key of their own."""
    key = digits.rstrip("#")
    owner = [v for v, k in explicit.items() if k == key]
    if owner:
        return owner[0] if owner[0] in caller else None
    free = [v for v in caller if v not in explicit]
    return free[int(key) - 1] if key.isdigit() and 1 <= int(key) <= len(free) else None


@pytest.mark.parametrize("keys", [{}, {"rewards": "9"}, {"red": "3"}, {"purple": "1", "red": "2"}])
@pytest.mark.parametrize("caller", [("red", "purple", "rewards"), ("purple",), ("rewards", "red")])
@pytest.mark.parametrize("digits", ["1", "2", "3", "9", "1#", "0", ""])
def test_policy_keypad(keys: dict[str, str], caller: tuple[str, ...], digits: str) -> None:
    want = _reference_key(digits, keys, caller) if digits else None
    assert keypad_value(digits, explicit=keys, caller=caller) == want
    s = _settings_with_keys(keys)
    keyed = tuple(replace(v, dtmf=next((o.dtmf for o in s.options if o.value == v.value), None))
                  for v in cards())
    by_value = {v.value: v for v in keyed}
    ctx = replace(card_ctx(), options=tuple(by_value[v] for v in caller),   # in the caller's order
                  known_options=keyed)
    got = TYPE.parse_keypad(digits, CARD.decl, ctx)
    assert (got.value if got is not None else None) == want


@pytest.mark.parametrize("lang", ["en-US", "es-US"])
def test_hints(lang: str) -> None:
    t = texts(lang)
    want = [t["account.checking"], t["account.savings"], t["account.credit_card"]]
    assert list(TYPE.hints(ACCOUNT3, decl_ctx(lang))) == want == engine.hints(ACCOUNT3, t, date(2026, 12, 9))
    assert TYPE.hints(ACCOUNT3, decl_ctx("es-US")) == ("cheques", "ahorros", "tarjeta de crédito")
    # A policy slot: its spoken names and aliases, each once, in policy order.
    names = [h for v in cards(lang) for h in (v.name, *v.aliases)]
    assert list(TYPE.hints(CARD.decl, card_ctx(lang))) == list(dict.fromkeys(h for h in names if h))


@pytest.mark.parametrize("lang", ["en-US", "es-US"])
def test_spoken_is_the_option_name(lang: str) -> None:
    t = texts(lang)
    for o in CARD.options:
        assert TYPE.spoken(o.value, lang, card_ctx(lang)) == t[f"option.card.{o.value}"]
        assert TYPE.readback(o.value, CARD.decl, card_ctx(lang), sensitive=False) == ReadBack(
            t[f"option.card.{o.value}"])
        assert TYPE.readback(o.value, CARD.decl, card_ctx(lang), sensitive=True) is None
    assert TYPE.spoken("unknown", lang, card_ctx(lang)) == "unknown"


@pytest.mark.parametrize(("value", "want"), [
    ("checking", "checking"), (" savings ", "savings"), ("Savings", None), ("credit_card", "credit_card"),
    ("", None), ("red", None),
])
def test_canon(value: str, want: str | None) -> None:
    assert TYPE.canon(value, "speech", ACCOUNT3, decl_ctx()) == want


@pytest.mark.parametrize("value", ["checking", "red", "purple", "rewards"])
def test_declared_options_alone_decide_validity_even_with_views_in_ctx(value: str) -> None:
    ctx = replace(decl_ctx(listed=("red", "checking")), options=cards(), known_options=cards())
    want = value if value in ACCOUNT3_VALUES else None
    assert TYPE.validate(value, ACCOUNT3, ctx) == (want is not None)
    assert TYPE.canon(value, "speech", ACCOUNT3, ctx) == want
    # An ordinal picks a listed value only when it is one of the declared options.
    hit = TYPE.match_speech("the first one", ACCOUNT3, ctx)
    assert hit is None
    hit = TYPE.match_speech("the last one", ACCOUNT3, ctx)
    assert hit is not None and hit[0].value == "checking"


def test_flags_text_and_settings() -> None:
    assert (TYPE.name, TYPE.has_options, TYPE.registers_exact_value, TYPE.span_masked) == (
        "choice", True, False, True)
    assert TYPE.case_categories == frozenset({
        "choice", "off_script", "correction_of_earlier_slot", "intent_switch", "should_not_accept"})
    assert TYPE.canonical_clause() in SYSTEM_PROMPT
    assert set(TYPE.kind_clauses()) == {"exact", "inferred", "correction"}
    for clause in TYPE.kind_clauses().values():
        assert clause in SYSTEM_PROMPT
    assert TYPE.guidance() == ""
    assert TYPE.gather(CARD.decl) == GatherSpec()
    assert TYPE.scrub_forms("red", "en-US") == ()
    assert REGISTRY["choice"] is TYPE


@pytest.mark.parametrize(("constraints", "ok"), [
    ({}, True), (ACCOUNT3.constraints, True),
    ({"options": [{"value": "a", "label_key": "k", "dtmf": "5"}]}, True),
    ({"options": []}, False), ({"options": "a"}, False), ({"options": [{"value": ""}]}, False),
    ({"options": [{"value": "a"}, {"value": "a"}]}, False), ({"options": [{"value": "a", "dtmf": "12"}]}, False),
    ({"options": [{"value": "a", "colour": "red"}]}, False), ({"length": 4}, False), ({"options": ["a"]}, False),
])
def test_check_constraints(constraints: dict[str, object], ok: bool) -> None:
    assert (TYPE.check_constraints(constraints) == []) is ok


# ------------------------------------------------------------------------------ grounding

_OPTION_VALUES = st.sampled_from(["red", "purple", "rewards", "gold", "Red", " red", ""])
_JSON = st.none() | st.integers() | st.booleans() | st.lists(st.text(max_size=3), max_size=2)


@pytest.mark.parametrize(("value", "known", "caller", "want"), [
    ("red", ["red", "purple"], ["red"], "caller"), ("purple", ["red", "purple"], ["red"], "known_other"),
    ("gold", ["red", "purple"], ["red", "gold"], "none"), ("Red", ["red"], ["red"], "none"),
    (None, ["red"], ["red"], "none"), (["red"], ["red"], ["red"], "none"),
])
def test_ground_choice_examples(value: object, known: list[str], caller: list[str], want: str) -> None:
    assert ground_choice(value, known=known, caller=caller) == want


@settings(max_examples=300, deadline=None)
@given(known=st.lists(_OPTION_VALUES, max_size=4, unique=True), caller=st.lists(_OPTION_VALUES, max_size=4),
       value=_OPTION_VALUES | _JSON)
def test_ground_choice_passes_only_known_values(known: list[str], caller: list[str], value: object) -> None:
    got = ground_choice(value, known=known, caller=caller)
    if not (isinstance(value, str) and value in known):
        assert got == "none"
    else:
        assert got == ("caller" if value in caller else "known_other")


@pytest.mark.parametrize(("values", "want"), [
    (["red", "purple"], ("red", "purple")), (("purple", "red", "purple"), ("purple", "red")),
    (["red"], None), (["red", "red"], None), (["red", "gold"], None), ("red", None), (None, None), ([], None),
])
def test_ground_candidates_examples(values: object, want: tuple[str, ...] | None) -> None:
    assert ground_candidates(values, caller=["red", "purple", "rewards"]) == want


@settings(max_examples=300, deadline=None)
@given(caller=st.lists(_OPTION_VALUES, max_size=4),
       values=st.lists(_OPTION_VALUES, max_size=5) | st.lists(_OPTION_VALUES, max_size=5).map(tuple) | _JSON)
def test_ground_candidates_are_distinct_caller_options_or_refused(caller: list[str], values: object) -> None:
    got = ground_candidates(values, caller=caller)
    if got is None:
        return
    assert isinstance(values, (list, tuple))
    assert all(v in caller for v in values)
    assert got == tuple(dict.fromkeys(values)) and len(got) >= 2


@settings(max_examples=300, deadline=None)
@given(value=_OPTION_VALUES | st.text(max_size=8), held=st.lists(st.sampled_from(["red", "purple", "rewards"]),
                                                                  max_size=3, unique=True))
def test_ground_returns_only_a_known_option_value(value: str, held: list[str]) -> None:
    """The resolver's option for a policy slot is accepted exactly when it is a known option; for a
    declared slot, exactly when it is a declared option."""
    ctx = card_ctx(held=tuple(held))
    known = {o.value for o in ctx.known_options}
    got = TYPE.ground(value, "whatever was said", CARD.decl, ctx)
    assert got is None or got in known
    assert (got is not None) == (value in known)
    declared = TYPE.ground(value, "", ACCOUNT3, decl_ctx())
    assert declared == (value if value in ACCOUNT3_VALUES else None)


# ------------------------------------------------------------------------------ properties

_CARRIER = {"en": ["my", "the", "one", "card", "please", "its", "account"],
            "es": ["mi", "la", "el", "tarjeta", "por", "favor", "cuenta", "de"]}
_FILLER = {"en": ["um", "uh", "yes", "no", "or", "and", "zip", "code", "I", "think"],
           "es": ["eh", "este", "sí", "no", "o", "y", "código", "postal"]}
_LANG = {"en": "en-US", "es": "es-US"}


@st.composite
def card_replies(draw: st.DrawFn, fam: str | None = None) -> tuple[str, str, tuple[str, ...]]:
    """A reply to the card question: option names, aliases, ordinals, carrier and filler words, as
    a recognizer writes them, plus the options the question just listed."""
    fam = fam or draw(st.sampled_from(["en", "es"]))
    lang = _LANG[fam]
    words = [p for v in cards(lang) for p in (v.name, *v.aliases)]
    words += sorted(ORDINAL_WORDS[fam]) + ["última", "Último", "segunda"]
    pool = st.sampled_from(words) | st.sampled_from(_CARRIER[fam]) | st.sampled_from(_FILLER[fam])
    parts = draw(st.lists(pool, min_size=1, max_size=4))
    text = " ".join(p + draw(st.sampled_from(["", ",", "."])) for p in parts)
    if draw(st.booleans()):
        text = text.capitalize()
    listed = tuple(draw(st.permutations(["red", "purple", "rewards"]))[:draw(st.integers(0, 3))])
    return text, lang, listed


@settings(max_examples=500, deadline=None)
@given(reply=card_replies())
def test_a_card_reply_gives_only_a_known_option_with_its_span(reply: tuple[str, str, tuple[str, ...]]) -> None:
    """A name or alias gives a known option; an ordinal gives a listed one; the span lies inside
    the reply; and a single option word said alone is always read."""
    text, lang, listed = reply
    hit = card_hit(text, lang, listed)
    if hit is None:
        return
    value, source, span = hit
    assert source in {"speech", "alias", "ordinal"}
    assert value in (listed if source == "ordinal" else CARD_VALUES)
    assert _within(span, text)


@pytest.mark.parametrize("lang", ["en-US", "es-US"])
def test_each_option_name_and_alias_said_alone_is_read(lang: str) -> None:
    for v in cards(lang):
        for said in (v.name, *v.aliases):
            hit = card_hit(said, lang)
            assert hit is not None and hit[0] == v.value, said


@settings(max_examples=300, deadline=None)
@given(reply=card_replies(), held=st.lists(st.sampled_from(["red", "purple", "rewards"]), min_size=1,
                                           max_size=3, unique=True),
       others=st.sampled_from([(), ("zip code",), ("código postal",)]))
def test_an_early_finish_is_a_held_option_the_full_parse_agrees_with(
        reply: tuple[str, str, tuple[str, ...]], held: list[str], others: tuple[str, ...]) -> None:
    text, lang, listed = reply
    ctx = card_ctx(lang, held=tuple(held), listed=listed, other_labels=others)
    got = TYPE.early(text, CARD.decl, ctx)
    if got is None:
        return
    assert got.value in held
    parsed = TYPE.parse_speech(text, CARD.decl, ctx)
    assert parsed is not None and parsed.value == got.value


@st.composite
def account_replies(draw: st.DrawFn) -> tuple[str, str]:
    fam = draw(st.sampled_from(["en", "es"]))
    lang = _LANG[fam]
    t = texts(lang)
    words = [t["account.checking"], t["account.savings"], t["account.credit_card"]]
    pool = st.sampled_from(words) | st.sampled_from(_CARRIER[fam]) | st.sampled_from(_FILLER[fam])
    parts = draw(st.lists(pool, min_size=1, max_size=4))
    return " ".join(p + draw(st.sampled_from(["", ",", "."])) for p in parts), lang


@settings(max_examples=300, deadline=None)
@given(reply=account_replies())
def test_a_declared_reply_gives_only_a_declared_option_with_its_span(reply: tuple[str, str]) -> None:
    text, lang = reply
    value, span = decl_parse(ACCOUNT3, text, lang)
    if value is not None:
        assert value in ACCOUNT3_VALUES and _within(span, text)
    else:
        assert span is None


@pytest.mark.parametrize(("text", "lang", "want"), [
    ("red", "en-US", ("red", "alias", (0, 3))), ("Purple", "en-US", ("purple", "alias", (0, 6))),
    ("OwlBank Red Card", "en-US", ("red", "speech", (0, 11))), ("roja", "es-US", ("red", "alias", (0, 4))),
    ("my card", "en-US", None), ("my card", "es-US", None),
])
def test_option_where_on_names_and_aliases(text: str, lang: str, want: Hit | None) -> None:
    opt, source, where = option_where(cards(lang), text, lang, label=texts(lang)["label.card"])
    got = (opt.value, source, where.span) if opt is not None and source is not None and where else None
    assert got == want


@pytest.mark.parametrize("lang", conf.LANGS)
def test_conformance_policy_options(lang: str) -> None:
    fam = lang[:2]
    speech = card_replies(fam).map(lambda r: r[0])
    conf.check_all(TYPE, CARD.decl, card_ctx(lang, held=("red", "purple"), listed=("purple", "red")),
                   speech=speech, values=st.sampled_from(["red", "purple", "rewards", "gold", ""]),
                   keypad=st.text("0123456789#*", max_size=2), sensitive=False)


@pytest.mark.parametrize("lang", conf.LANGS)
def test_conformance_declared_options(lang: str) -> None:
    conf.check_all(TYPE, ACCOUNT3, decl_ctx(lang, listed=("savings", "checking")),
                   speech=account_replies().map(lambda r: r[0]),
                   values=st.sampled_from(["checking", "savings", "credit_card", "red", ""]),
                   keypad=st.text("0123456789#*", max_size=2), sensitive=False)


def test_sensitive_answer_is_masked_by_span() -> None:
    for text, lang in [("my purple card", "en-US"), ("la roja", "es-US"), ("the second one", "en-US")]:
        ctx = card_ctx(lang, listed=("red", "purple"))
        parsed = TYPE.parse_speech(text, CARD.decl, ctx)
        assert parsed is not None and parsed.span is not None
        masked = TYPE.mask(parsed.value, parsed).apply(text, conf.TOKEN)
        assert TYPE.parse_speech(masked, CARD.decl, ctx) is None
