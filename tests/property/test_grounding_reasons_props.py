"""Grounding with a reason code, for every slot type that grounds a resolver value.

For generated utterances and proposed values (a value the caller said, a near miss, a value of the
wrong form, or not a string at all):

- the reason is ``ok`` exactly when a value is returned, and the value equals what the type's own
  ``ground`` returns for the same arguments (``None`` for a value that isn't a string);
- a refusal names the check that refused it, as the type itself answers it: ``type_invalid`` only
  for a value that isn't a string or, for a type without an option list, that the type's ``canon``
  refuses; ``option_unknown`` only for a string value at a type whose values are an option list; ``digit_not_said`` only for a digit value of the right form,
  ``not_in_utterance`` only for any other value of the right form;
- ``target_ineligible`` only when there is no target type.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.speech import en_number, es_number, money_words
from owlbank.slots.grounding import ground_with_reason
from owlbank.slots.normalize import FILLERS
from owlbank.slots.types import GROUND_REASONS, Decl, OptionView
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.digits import Digits, digits_words
from owlbank.slots.types.registry import REGISTRY

TODAY = date(2026, 12, 8)
LANGS = ("en-US", "es-US")
OPTIONS = (OptionView("red", "OwlBank Red Card", ("red card",)),
           OptionView("purple", "OwlBank Purple Card", ("purple",)))
CHOICE_DECL = Decl("choice", {"options": [{"value": "red", "labelKey": "option.card.red"},
                                          {"value": "purple", "labelKey": "option.card.purple"}]})

DECLS: dict[str, tuple[Decl, ...]] = {
    "digits": (Decl("digits", {"length": 4}), Decl("digits", {"length": 5}),
               Decl("digits", {"minLength": 4, "maxLength": 6})),
    "phone": (Decl("phone"),),
    "yes_no": (Decl("yes_no"),),
    "choice": (CHOICE_DECL, Decl("choice")),
    "currency": (Decl("currency"), Decl("currency", {"min": "1", "max": "500", "currency": "USD"})),
    "number": (Decl("number"), Decl("number", {"min": 0, "max": 100})),
    "date": (Decl("date"), Decl("date", {"min": "1900-01-01", "max": "2026-12-08"})),
}

NON_STRINGS = st.one_of(st.none(), st.integers(), st.floats(allow_nan=False), st.booleans(),
                        st.lists(st.text(max_size=3), max_size=2))


def _filler(lang: str) -> st.SearchStrategy[str]:
    return st.sampled_from(sorted(FILLERS[lang[:2]]) + ["no", "wait", "it's", "sorry", ""])


def _number_words(n: int, lang: str) -> str:
    return es_number(n) if lang.startswith("es") else en_number(n)


def _mutate(value: str) -> st.SearchStrategy[str]:
    """A near miss of ``value``: one character changed, dropped or added."""
    if not value:
        return st.just("1")
    return st.integers(0, len(value) - 1).flatmap(lambda i: st.sampled_from([
        value[:i] + ("1" if value[i] != "1" else "2") + value[i + 1:],
        value[:i] + value[i + 1:],
        value[:i] + "7" + value[i:],
    ]))


@st.composite
def case(draw: st.DrawFn) -> tuple[str, Decl, object, str, TypeCtx]:
    """``(type name, decl, proposed value, utterance, ctx)``."""
    lang = draw(st.sampled_from(LANGS))
    name = draw(st.sampled_from(sorted(DECLS)))
    decl = draw(st.sampled_from(DECLS[name]))
    ctx = TypeCtx(lang=lang, today=TODAY, options=OPTIONS, known_options=OPTIONS)
    said: str
    if name in ("digits", "phone"):
        length = decl.constraints.get("length")
        n = 10 if name == "phone" else draw(st.sampled_from([length or 5, length or 5, 3, 7]))
        first = "2" if name == "phone" else ""
        value = first + draw(st.text("0123456789", min_size=n - len(first), max_size=n - len(first)))
        spoken = draw(st.sampled_from([value, digits_words(value, lang).replace(",", ""),
                                       f"{value[:3]} {value[3:]}"]))
        said = spoken if name == "digits" or draw(st.booleans()) else f"1 {spoken}"
    elif name == "yes_no":
        value = draw(st.sampled_from(["yes", "no"]))
        said = draw(st.sampled_from(["yes", "no", "sí", "sure", "nope", "maybe"]))
    elif name == "choice":
        opt = draw(st.sampled_from(OPTIONS))
        value = opt.value
        said = draw(st.sampled_from([opt.name, *opt.aliases, "the other one"]))
    elif name == "currency":
        cents = draw(st.integers(0, 99999))
        value = f"{Decimal(cents) / 100:.2f}"
        said = draw(st.sampled_from([money_words(value, lang), f"${value}", value]))
    elif name == "number":
        n = draw(st.integers(0, 2000))
        value = str(n)
        said = draw(st.sampled_from([_number_words(n, lang), value]))
    else:
        day = date(1940, 1, 1) + timedelta(days=draw(st.integers(0, 30000)))
        value = day.isoformat()
        said = REGISTRY["date"].spoken(value, lang, ctx)
    # Mostly the value said or a near miss, so both sides of the property are well exercised.
    pick = draw(st.sampled_from(["said"] * 4 + ["near"] * 3 + ["text", "fixed", "other"]))
    proposed: object = draw({
        "said": st.just(value), "near": _mutate(value), "text": st.text(max_size=8),
        "fixed": st.sampled_from(["yes", "no", "red", "green", "12.50", "2001-02-03", "1234"]),
        "other": NON_STRINGS}[pick])
    words = [draw(_filler(lang)), said, draw(_filler(lang))]
    if draw(st.booleans()):
        words.append(draw(st.sampled_from([_number_words(draw(st.integers(0, 99)), lang), "42"])))
    return name, decl, proposed, " ".join(w for w in words if w), ctx


@settings(max_examples=600, deadline=None)
@given(case())
def test_reason_is_ok_exactly_when_today_grounds(c: tuple[str, Decl, object, str, TypeCtx]) -> None:
    name, decl, proposed, said, ctx = c
    t = REGISTRY[name]
    got = ground_with_reason(t, proposed, said, decl, ctx)
    today = t.ground(proposed, said, decl, ctx) if isinstance(proposed, str) else None
    assert got.reason in GROUND_REASONS
    assert (got.reason == "ok") == (got.value is not None)
    assert got.value == today
    if got.reason == "ok":
        return
    canon = t.canon(proposed, "model", decl, ctx) if isinstance(proposed, str) else None
    if got.reason == "type_invalid":
        assert not isinstance(proposed, str) or (not t.has_options and canon is None)
    elif got.reason == "option_unknown":
        assert t.has_options and isinstance(proposed, str)
    elif got.reason == "digit_not_said":
        assert isinstance(t, Digits) and canon is not None
    elif got.reason == "not_in_utterance":
        assert not isinstance(t, Digits) and not t.has_options and canon is not None
    else:
        raise AssertionError(f"unexpected reason {got.reason!r} with a target type")


@settings(max_examples=100, deadline=None)
@given(st.one_of(st.text(max_size=10), NON_STRINGS), st.text(max_size=20), st.sampled_from(LANGS))
def test_no_target_is_target_ineligible(proposed: object, said: str, lang: str) -> None:
    got = ground_with_reason(None, proposed, said, None, TypeCtx(lang=lang, today=TODAY))
    assert got.value is None and got.reason == "target_ineligible"


def test_generator_reaches_every_reason() -> None:
    """Every reason a type can give is produced by the generator's kind of input, so the main
    property isn't vacuous for any of them."""
    seen: set[str] = set()

    @settings(max_examples=1500, deadline=None, database=None)
    @given(case())
    def collect(c: tuple[str, Decl, object, str, TypeCtx]) -> None:
        name, decl, proposed, said, ctx = c
        seen.add(ground_with_reason(REGISTRY[name], proposed, said, decl, ctx).reason)

    collect()
    assert seen >= {"ok", "digit_not_said", "option_unknown", "not_in_utterance", "type_invalid"}
