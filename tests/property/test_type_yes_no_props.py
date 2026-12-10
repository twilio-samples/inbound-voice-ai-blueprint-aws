"""The ``yes_no`` slot type and the single yes/no reading.

* Examples of the type's members: word lists, keypad, canonical form, the span of the phrase.
* :func:`interpret` on the golden corpus's inputs and on examples; on any resolution it answers
  only from a reply or an exact ``yes``/``no`` value that isn't an option, and on the inputs the
  engine reads (a keypad key or a word-list answer) it gives that yes or no, deterministically.
* Conformance, and a parsed reply is the word-list reading of the same words, in both languages.
"""

from __future__ import annotations

from datetime import date

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.slots import types as slot_types
from owlbank.slots.normalize import FILLERS, normalize
from owlbank.slots.resolver import SYSTEM_PROMPT
from owlbank.slots.types import MATCHES, SOURCES, Decl, Resolution
from owlbank.slots.types.base import GatherSpec, Parsed, TypeCtx
from owlbank.slots.types.registry import REGISTRY
from owlbank.slots.types.yes_no import (
    DETERMINISTIC_SOURCES,
    NO_WORDS,
    TYPE,
    YES_NO_DTMF,
    YES_NO_NEUTRAL,
    YES_WORDS,
    YesNo,
    interpret,
    says_yes_no,
    yes_no_speech,
)
from tests.property import slot_type_conformance as conf

DECL = Decl("yes_no")
TODAY = date(2026, 10, 12)
LANG_OF = {"en": "en-US", "es": "es-US"}


def ctx(lang: str = "en-US") -> TypeCtx:
    return TypeCtx(lang=lang, today=TODAY)


def new_located(text: str, lang: str) -> tuple[str | None, tuple[int, int] | None]:
    got = TYPE.parse_speech(text, DECL, ctx(lang))
    return (got.value, got.span) if got is not None else (None, None)


# ------------------------------------------------------------------------------ examples

SPOKEN = [
    ("Yeah, that's correct.", "en-US", "yes"), ("Yes, that's right.", "en-US", "yes"),
    ("Yes correct", "en-US", "yes"), ("Sure, that's fine.", "en-US", "yes"),
    ("Um, yes.", "en-US", "yes"), ("Oh yes, absolutely", "en-US", "yes"), ("Mhm.", "en-US", "yes"),
    ("No, that's wrong.", "en-US", "no"), ("Nope, not right.", "en-US", "no"),
    ("No, that's not correct.", "en-US", "no"), ("Of course not.", "en-US", "no"),
    ("Sí, claro.", "es-US", "yes"), ("Sí, es correcto.", "es-US", "yes"), ("Eso es.", "es-US", "yes"),
    ("¡Exacto!", "es-US", "yes"), ("Bueno, sí.", "es-US", "yes"),
    ("No, no es correcto.", "es-US", "no"), ("Para nada.", "es-US", "no"),
    ("No está bien.", "es-US", "no"), ("Yeah.", "en-US", "yes"), ("nope", "en-US", "no"),
    ("Sí", "es-US", "yes"), ("no", "es-US", "no"), ("Well, yeah.", "en-US", "yes"),
    ("Oh yes please", "en-US", "yes"),
    ("yes no", "en-US", None), ("yeah, not right", "en-US", None), ("no problem", "en-US", None),
    ("yes I think so", "en-US", None), ("uh huh", "en-US", None), ("oh well", "en-US", None),
    ("sí, no es correcto", "es-US", None), ("claro, para nada", "es-US", None),
    ("sí señor mío", "es-US", None), ("no, I want my balance", "en-US", None), ("", "en-US", None),
]


@pytest.mark.parametrize(("speech", "lang", "value"), SPOKEN)
def test_spoken_examples(speech: str, lang: str, value: str | None) -> None:
    got, span = new_located(speech, lang)
    assert got == value
    assert (span is not None) == (value is not None)
    assert yes_no_speech(normalize(speech, lang), lang) == value


def test_span_is_the_phrase_without_neutral_words() -> None:
    text = "Well, yeah."
    got = TYPE.parse_speech(text, DECL, ctx())
    assert got is not None and got.span is not None and text[slice(*got.span)] == "yeah"
    masked = TYPE.mask("yes", TYPE.parse_speech("Oh yes please", DECL, ctx()) or Parsed("yes"))
    assert masked.apply("Oh yes please", "[yes_no]") == "Oh [yes_no]"


@pytest.mark.parametrize(("digits", "want"), [
    ("1", "yes"), ("2", "no"), ("1#", "yes"), (" 2 ", "no"), ("3", None), ("", None), ("#", None),
    ("12", None), ("*", None),
])
def test_keypad(digits: str, want: str | None) -> None:
    got = TYPE.parse_keypad(digits, DECL, ctx())
    assert (got.value if got is not None else None) == want
    assert YES_NO_DTMF == {"1": "yes", "2": "no"}


@pytest.mark.parametrize(("value", "want"), [
    ("yes", "yes"), ("no", "no"), ("Yes", "yes"), (" NO ", "no"), ("y", None), ("true", None),
    ("", None), ("si", None), ("yes please", None),
])
def test_canon_and_ground(value: str, want: str | None) -> None:
    assert TYPE.canon(value, "model", DECL, ctx()) == want
    assert TYPE.ground(value, "anything", DECL, ctx()) == want
    assert TYPE.validate(value, DECL, ctx()) == (value in ("yes", "no"))


def test_says_yes_no_examples() -> None:
    assert says_yes_no(["red", "please", "thats", "right"], "en-US")
    assert not says_yes_no(["red"], "en-US") and not says_yes_no(["red"], "es-US")
    assert says_yes_no(["si", "la", "morada"], "es-US")


def test_flags_text_and_settings() -> None:
    assert (TYPE.name, TYPE.has_options, TYPE.registers_exact_value, TYPE.span_masked) == (
        "yes_no", True, False, True)
    assert TYPE.case_categories == frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot", "intent_switch",
        "should_not_accept"})
    assert TYPE.canonical_clause() in SYSTEM_PROMPT
    assert TYPE.guidance() == "" and dict(TYPE.kind_clauses()) == {}
    assert TYPE.gather(DECL) == GatherSpec(timeout_class="confirm")
    assert TYPE.scrub_forms("yes", "en-US") == () and TYPE.check_constraints({}) == []
    assert TYPE.readback("yes", DECL, ctx(), sensitive=False) is None
    assert TYPE.spoken("no", "es-US", ctx("es-US")) == "no"
    assert REGISTRY["yes_no"] is TYPE


def test_deterministic_sources_have_one_home() -> None:
    assert DETERMINISTIC_SOURCES is slot_types.DETERMINISTIC_SOURCES


# ------------------------------------------------------------------------------ interpret

OPTIONS = ("red", "purple", "rewards")

#: Every input the dialog's reading received over the golden corpus, with its result.
GOLDEN_DIALOG_INPUTS = [
    (Resolution("exact", "dtmf", reply="yes", reply_deterministic=True), (), YesNo("yes", True)),
    (Resolution("exact", "dtmf", reply="no", reply_deterministic=True), (), YesNo("no", True)),
    (Resolution("exact", "speech", reply="no", reply_deterministic=True), (), YesNo("no", True)),
    (Resolution("exact", "dtmf", reply="yes", reply_deterministic=True), OPTIONS, YesNo("yes", True)),
    (Resolution("exact", "dtmf", reply="no", reply_deterministic=True), OPTIONS, YesNo("no", True)),
    (Resolution("exact", "speech", reply="yes", reply_deterministic=True), OPTIONS, YesNo("yes", True)),
    # A model yes to "Did you mean ...?": never deterministic, so the dialog treats it as unclear.
    (Resolution("inferred", "model", reply="yes", model="ok"), OPTIONS, YesNo("yes", False)),
    (Resolution("exact", "model", "red", model="ok"), OPTIONS, YesNo(None, False)),
]


@pytest.mark.parametrize(("res", "known", "want"), GOLDEN_DIALOG_INPUTS)
def test_interpret_on_the_golden_inputs(res: Resolution, known: tuple[str, ...], want: YesNo) -> None:
    assert interpret(res, known) == want


@pytest.mark.parametrize(("res", "known", "want"), [
    (Resolution("none", "model", reply="yes"), (), YesNo(None)),            # a none never selects
    (Resolution("exact", "speech", "yes"), (), YesNo("yes", True)),
    (Resolution("exact", "model", "yes"), (), YesNo("yes", False)),
    (Resolution("inferred", "model", "no"), (), YesNo("no", False)),
    (Resolution("exact", "speech", "yes"), ("yes", "no"), YesNo(None)),     # an option named "yes"
    (Resolution("exact", "speech", "Yes"), (), YesNo(None)),
    (Resolution("ambiguous", "model", "yes"), (), YesNo(None)),
])
def test_interpret_examples(res: Resolution, known: tuple[str, ...], want: YesNo) -> None:
    assert interpret(res, known) == want


_VALUES = st.sampled_from([None, "yes", "no", "Yes", "NO", " yes", "", "red", "si", "4321"]) | st.text(max_size=6)
_KNOWN = st.lists(st.sampled_from(["yes", "no", "red", "purple", "Yes"]), max_size=3, unique=True).map(tuple)


@st.composite
def resolutions(draw: st.DrawFn) -> Resolution:
    return Resolution(match=draw(st.sampled_from(MATCHES)), source=draw(st.sampled_from(SOURCES)),
                      value=draw(_VALUES), reply=draw(st.sampled_from([None, "yes", "no"])),
                      reply_deterministic=draw(st.booleans()))


@settings(max_examples=500, deadline=None)
@given(res=resolutions(), known=_KNOWN)
def test_interpret_answers_only_from_a_reply_or_an_exact_yes_no_value(
        res: Resolution, known: tuple[str, ...]) -> None:
    """A ``none`` gives nothing; a reply is the answer, deterministic as marked; otherwise only an
    exact or inferred value of exactly ``yes``/``no`` that isn't an option answers, deterministic
    only from the caller's own keys or words."""
    got = interpret(res, known)
    if res.match == "none":
        assert got == YesNo(None)
    elif res.reply is not None:
        assert got == YesNo(res.reply, res.reply_deterministic)
    elif res.match in ("exact", "inferred") and res.value in ("yes", "no") and res.value not in known:
        assert got == YesNo(res.value, res.match == "exact" and res.source in DETERMINISTIC_SOURCES)
    else:
        assert got == YesNo(None)


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_interpret_gives_the_engine_answer_on_its_inputs(data: st.DataObject) -> None:
    """The engine reads a yes or no from a keypad key (1/2) or a word-list answer and stores it as
    a deterministic reply. On those inputs :func:`interpret` gives that answer, deterministically,
    whether the reading travels as the reply or as the value."""
    fam = data.draw(st.sampled_from(["en", "es"]))
    if data.draw(st.booleans()):
        word = YES_NO_DTMF[data.draw(st.sampled_from(sorted(YES_NO_DTMF)))]
        source = "dtmf"
    else:
        words = YES_WORDS if data.draw(st.booleans()) else NO_WORDS
        text = data.draw(st.sampled_from(sorted(words[fam])))
        parsed = yes_no_speech(text, LANG_OF[fam])
        assert parsed is not None
        word, source = parsed, "speech"
    as_reply = Resolution("exact", source, reply=word, reply_deterministic=True)
    as_value = Resolution("exact", source, word)
    assert interpret(as_reply, ()) == YesNo(word, True)
    assert interpret(as_value, ()) == YesNo(word, True)


# ------------------------------------------------------------------------------ properties

_FILLERS = {"en": sorted(f for f in FILLERS if f.isalpha())[:6] or ["um"], "es": ["eh", "este"]}
_PUNCT = st.sampled_from(["", ".", ",", "!", "?"])


@st.composite
def replies(draw: st.DrawFn, fam: str | None = None) -> tuple[str, str]:
    """A reply in one language: affirmation or denial phrases, neutral words, fillers, a stray
    word now and then, with punctuation and capitals as a recognizer writes them."""
    fam = fam or draw(st.sampled_from(["en", "es"]))
    pool = sorted(YES_WORDS[fam]) + sorted(NO_WORDS[fam]) + sorted(YES_NO_NEUTRAL[fam])
    stray = ["please", "balance", "the", "card", "I", "think", "um", "uh", "señor", "mío"]
    parts = draw(st.lists(st.sampled_from(pool + _FILLERS.get(fam, []) + stray), min_size=1, max_size=4))
    text = " ".join(p + draw(_PUNCT) for p in parts)
    if draw(st.booleans()):
        text = text.capitalize()
    if fam == "es" and draw(st.booleans()):
        text = text.replace("si", "sí").replace("esta", "está")
    return text, LANG_OF[fam]


@settings(max_examples=400, deadline=None)
@given(reply=replies())
def test_a_parsed_reply_is_the_word_list_reading_with_a_real_span(reply: tuple[str, str]) -> None:
    text, lang = reply
    value, span = new_located(text, lang)
    assert value == yes_no_speech(normalize(text, lang), lang)
    if value is not None:
        assert span is not None and 0 <= span[0] < span[1] <= len(text)
        assert yes_no_speech(normalize(text[slice(*span)], lang), lang) == value


def _speech(lang: str) -> st.SearchStrategy[str]:
    return replies(lang[:2]).map(lambda r: r[0])


@pytest.mark.parametrize("lang", conf.LANGS)
def test_conformance(lang: str) -> None:
    conf.check_all(TYPE, DECL, ctx(lang), speech=_speech(lang) | st.text(max_size=12),
                   values=st.sampled_from(["yes", "no", "Yes", "maybe", ""]),
                   keypad=st.text("0123456789#*", max_size=3), sensitive=False)


def test_sensitive_answer_is_masked_by_span() -> None:
    """Not run through the scrub check (the value is never registered), but the mask still hides
    the phrase that carries a sensitive yes or no."""
    for text, lang in [("Oh yes please", "en-US"), ("Bueno, sí.", "es-US"), ("Nope.", "en-US")]:
        parsed = TYPE.parse_speech(text, DECL, ctx(lang))
        assert parsed is not None
        masked = TYPE.mask(parsed.value, parsed).apply(text, conf.TOKEN)
        assert yes_no_speech(normalize(masked, lang), lang) is None
