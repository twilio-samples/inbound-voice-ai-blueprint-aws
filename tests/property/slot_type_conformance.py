"""Reusable conformance checks for one slot type.

Each check takes one type instance, a declaration, a call context and Hypothesis strategies, and
runs a property over them. A per-type test calls every check with strategies suited to that type;
a parametrised test runs them over the registry. A failed property raises ``AssertionError`` with
Hypothesis's falsifying example.

Properties:

* a value the speech or keypad parse returns validates;
* validation and parsing are deterministic;
* ``early`` claims only a value the final parse of the same text returns, and a valid one;
* for a sensitive value, the mask plus ``scrub_forms`` leave no form of the value in any surface
  string: the masked utterance, a log line carrying the value or its spoken forms, and no
  read-back at all.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from owlbank.slots.types import Decl
from owlbank.slots.types.base import SlotType, TypeCtx

__all__ = ["LANGS", "TOKEN", "check_all", "check_deterministic", "check_early_matches_parse",
           "check_parsed_validates", "check_sensitive_hidden", "scrub", "word_prefixes"]

#: The languages every surface check covers.
LANGS: tuple[str, ...] = ("en-US", "es-US")

#: The placeholder the checks mask with; chosen so no type's value can contain it.
TOKEN = "[slot]"

_SETTINGS = settings(max_examples=100, deadline=None, database=None,
                     suppress_health_check=[HealthCheck.too_slow])


def scrub(text: str, forms: Sequence[str], placeholder: str = "[redacted]") -> str:
    """``text`` with every form replaced, case ignored, longest first so a form inside a longer one
    can't leave the rest behind. A stand-in for the exact-value log scrubber."""
    out = text
    for form in sorted({f for f in forms if f}, key=len, reverse=True):
        lowered, needle = out.lower(), form.lower()
        pieces, pos = [], 0
        while (hit := lowered.find(needle, pos)) >= 0:
            pieces.append(out[pos:hit])
            pieces.append(placeholder)
            pos = hit + len(needle)
        pieces.append(out[pos:])
        out = "".join(pieces)
    return out


def word_prefixes(text: str) -> list[str]:
    """Each prefix of ``text`` ending after a whole word, as a recognizer's partial results grow."""
    words = text.split()
    return [" ".join(words[:i]) for i in range(1, len(words) + 1)]


def _contains(text: str, form: str) -> bool:
    return bool(form) and form.lower() in text.lower()


def check_parsed_validates(t: SlotType, d: Decl, ctx: TypeCtx, speech: st.SearchStrategy[str],
                           keypad: st.SearchStrategy[str] | None = None) -> None:
    """Every value ``parse_speech`` (and ``parse_keypad``, when ``keypad`` is given) returns
    validates."""

    @_SETTINGS
    @given(text=speech)
    def spoken(text: str) -> None:
        parsed = t.parse_speech(text, d, ctx)
        if parsed is not None:
            assert t.validate(parsed.value, d, ctx), f"{t.name}: speech parse {parsed.value!r} invalid"

    spoken()
    if keypad is None:
        return

    @_SETTINGS
    @given(digits=keypad)
    def keyed(digits: str) -> None:
        parsed = t.parse_keypad(digits, d, ctx)
        if parsed is not None:
            assert t.validate(parsed.value, d, ctx), f"{t.name}: keypad parse {parsed.value!r} invalid"

    keyed()


def check_deterministic(t: SlotType, d: Decl, ctx: TypeCtx, values: st.SearchStrategy[str],
                        speech: st.SearchStrategy[str]) -> None:
    """``validate`` and ``parse_speech`` give the same answer for the same input, every time."""

    @_SETTINGS
    @given(value=values, text=speech)
    def run(value: str, text: str) -> None:
        assert t.validate(value, d, ctx) == t.validate(value, d, ctx), f"{t.name}: validate varies"
        assert t.parse_speech(text, d, ctx) == t.parse_speech(text, d, ctx), f"{t.name}: parse varies"

    run()


def check_early_matches_parse(t: SlotType, d: Decl, ctx: TypeCtx,
                              speech: st.SearchStrategy[str]) -> None:
    """For every word prefix of a generated utterance, a value ``early`` claims is the value
    ``parse_speech`` returns for that text, and it validates."""

    @_SETTINGS
    @given(text=speech)
    def run(text: str) -> None:
        for partial in word_prefixes(text):
            claim = t.early(partial, d, ctx)
            if claim is None:
                continue
            parsed = t.parse_speech(partial, d, ctx)
            assert parsed is not None and parsed.value == claim.value, (
                f"{t.name}: early claimed {claim.value!r}, parse gave {parsed}")
            assert t.validate(claim.value, d, ctx), f"{t.name}: early claimed invalid {claim.value!r}"

    run()


def check_sensitive_hidden(t: SlotType, d: Decl, ctx: TypeCtx,
                           speech: st.SearchStrategy[str],
                           ctx_for: Callable[[str], TypeCtx] | None = None) -> None:
    """For each utterance that parses, treating the value as sensitive:

    * the masked utterance contains neither the value nor any of its scrub forms or spoken forms;
    * a log line holding the value and its spoken form in every language, scrubbed by the forms
      the type registers for that language, holds none of them;
    * there is no read-back.

    ``ctx_for`` gives the context for a language (default: ``ctx`` with that ``lang``)."""

    def lang_ctx(lang: str) -> TypeCtx:
        if ctx_for is not None:
            return ctx_for(lang)
        return TypeCtx(lang=lang, today=ctx.today, label=ctx.label, other_labels=ctx.other_labels,
                       labels=ctx.labels, options=ctx.options, known_options=ctx.known_options,
                       listed=ctx.listed)

    @_SETTINGS
    @given(text=speech)
    def run(text: str) -> None:
        parsed = t.parse_speech(text, d, ctx)
        if parsed is None:
            return
        value = parsed.value
        spoken = {lang: t.spoken(value, lang, lang_ctx(lang)) for lang in LANGS}
        forms = {lang: t.scrub_forms(value, lang) for lang in LANGS}
        every_form = {value, *spoken.values(), *(f for fs in forms.values() for f in fs)}

        masked = t.mask(value, parsed).apply(text, TOKEN)
        for form in every_form:
            assert not _contains(masked, form), f"{t.name}: {form!r} survives the mask in {masked!r}"

        for lang in LANGS:
            line = f"call value={value} said={spoken[lang]} end"
            clean = scrub(line, forms[lang])
            for form in (value, spoken[lang]):
                assert not _contains(clean, form), f"{t.name}: {form!r} survives the {lang} scrub"

        assert t.readback(value, d, ctx, sensitive=True) is None, f"{t.name}: reads back a sensitive value"

    run()


def check_all(t: SlotType, d: Decl, ctx: TypeCtx, *, speech: st.SearchStrategy[str],
              values: st.SearchStrategy[str], keypad: st.SearchStrategy[str] | None = None,
              sensitive: bool = True) -> None:
    """Every check for one type. ``sensitive``: run the masking check too (types whose values are
    never sensitive, such as yes/no, may skip it)."""
    assert isinstance(t, SlotType), f"{type(t).__name__} does not implement SlotType"
    check_parsed_validates(t, d, ctx, speech, keypad)
    check_deterministic(t, d, ctx, values, speech)
    check_early_matches_parse(t, d, ctx, speech)
    if sensitive:
        check_sensitive_hidden(t, d, ctx, speech)
