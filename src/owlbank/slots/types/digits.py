"""The ``digits`` slot type: a string of keypad digits of an exact length or within bounds.

Covers ZIP, SSN-4, one-time codes and any other number read digit by digit. The speech parse
reads the caller's words in stages: the whole utterance with carrier words ("my", "it's", the
slot's own label) trimmed from its edges; failing that, a single run of number words inside a
longer sentence when exactly one distinct value of the slot's length occurs there and the caller
stopped after it. A sentence naming another collected slot's label is left to the resolver, as
it may be a correction of that slot. A reading is never the caller's digits with some cut off.

Contract:

* Constraints are ``length``, or ``minLength``/``maxLength``, or neither (bounds 1..64). Each is a
  positive integer; ``length`` excludes a range, and ``minLength`` may not exceed ``maxLength``.
* Only an exact ``length`` finishes early on a partial result, sets the Gather's digit count, and
  lets a resolver value be grounded (held by the number runs the caller said,
  :func:`owlbank.slots.grounding.digits_held`).
* A digit value is never a common word, so it is registered with the exact-value scrubber, in
  digits and in its spoken forms; a sensitive answer is masked by the number runs it was read from.
* The :mod:`owlbank.slots.types.phone` type reuses this reading with ``phone`` set; a plain
  ``digits`` slot never drops a leading one.

Pure: no I/O, no clock, no logging.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from owlbank.slots.grounding import digits_held, grounded_runs
from owlbank.slots.normalize import (
    CARRIERS,
    NANP_FIRST,
    REPEATERS,
    TENS,
    TENS_JOINER,
    _is_digit_token,
    as_phone,
    is_number_token,
    label_words,
    lang_family,
    names_label,
    normalize,
    normalize_located,
    number_runs,
    run_candidates,
    spoken_digits,
    token_number_runs,
)
from owlbank.slots.types import DETERMINISTIC_SOURCES, Decl, Source
from owlbank.slots.types.base import Early, GatherSpec, Mask, Parsed, ReadBack, TypeCtx, TypeDefaults

__all__ = ["CARRIERS", "DEFAULT_MAX_LENGTH", "DEFAULT_MIN_LENGTH", "Digits", "EarlyOutcome",
           "MAX_WORDS_AFTER", "digits_words"]

#: The bounds of a digits slot that declares no length.
DEFAULT_MIN_LENGTH = 1
DEFAULT_MAX_LENGTH = 64

#: The constraint keys a digits slot may declare.
_CONSTRAINT_KEYS = ("length", "minLength", "maxLength")

#: Words allowed after a number found inside a sentence ("um 1111 I think"). Someone who keeps
#: talking may be changing the subject, which the resolver decides. A count, not phrase matching.
MAX_WORDS_AFTER = 2

#: Number words that a later word can still extend ("twenty" -> "twenty five"), so a partial
#: result ending in one is never complete. Tens, repeaters and joiners are added per language.
_EXTENDABLE_WORDS = frozenset({"hundred", "thousand", "million", "point", "cien", "ciento", "mil",
                               "millon", "millones", "punto"})

#: The languages number runs are indexed in, matching :class:`~owlbank.slots.types.base.Parsed`.
_RUN_LANGS: tuple[str, ...] = ("en", "es")

#: Digit names for read-backs, one word per digit.
_ONES: dict[str, tuple[str, ...]] = {
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "es": ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"),
}

#: Outcomes of :meth:`Digits.early_outcome`: the partial can still grow, it holds two values of
#: the slot's length, or it is the complete answer.
EarlyOutcome = Literal["incomplete", "ambiguous", "complete"]

#: The resolver's paragraph on digits and phone numbers. It names no word of any language: how a
#: language says its digits is in that language's notes and examples, which travel in the request.
_DIGITS_GUIDANCE = (
    "Digits and phone numbers: callers often say a number in groups, with fillers, joining words or "
    "thinking aloud between them; join the groups in the order said (202, then a filler, then 555, "
    "then 0142 is 2025550142), and a group said as one number (48 said as a two-digit number) gives "
    "its digits (4 and 8). Words that count digits or name their positions are not digits. Put the "
    "parts together in the order the caller gives them. Code checks the length and that every digit "
    "was said, so return the digits you heard."
)
_CANONICAL_CLAUSE = "digits only for a digits or phone slot"


def digits_words(digits: str, lang: str) -> str:
    """Digits read one at a time in ``lang``: ``"4821"`` -> "four, eight, two, one". Raises
    ``ValueError`` for anything but ASCII digits."""
    if not digits.isascii() or not digits.isdigit():
        raise ValueError("digits only")
    ones = _ONES[lang_family(lang)]
    return ", ".join(ones[int(d)] for d in digits)


# --------------------------------------------------------------------------- constraints


def _digits_ok(c: Mapping[str, Any], value: str) -> bool:
    """``value`` is ASCII digits of the declared length, or within the bounds (default 1..64)."""
    if not (value.isascii() and value.isdigit()):
        return False
    if "length" in c:
        return len(value) == int(c["length"])
    lo = int(c.get("minLength", DEFAULT_MIN_LENGTH))
    hi = int(c.get("maxLength", DEFAULT_MAX_LENGTH))
    return lo <= len(value) <= hi


def _length_ok(c: Mapping[str, Any], digits: str) -> bool:
    """The length test the parse stages apply to a candidate. Unlike :func:`_digits_ok` it has no
    default bounds, so an over-long run still counts as a distinct candidate in a sentence (and
    then fails validation) rather than vanishing and letting a shorter run through."""
    length = c.get("length")
    if isinstance(length, int):
        return len(digits) == length
    lo, hi = c.get("minLength"), c.get("maxLength")
    return (not isinstance(lo, int) or len(digits) >= lo) and (not isinstance(hi, int) or len(digits) <= hi)


def _exact_length(c: Mapping[str, Any]) -> int | None:
    length = c.get("length")
    return length if isinstance(length, int) and not isinstance(length, bool) else None


def _model_length(c: Mapping[str, Any]) -> int | None:
    """The exact length a resolver value must have: ``length`` as an integer or a numeric string
    (as validation reads it), else ``None``, and then no resolver value is accepted."""
    length = c.get("length")
    if isinstance(length, bool) or not isinstance(length, (int, str)):
        return None
    try:
        return int(length)
    except ValueError:
        return None


def _fits(c: Mapping[str, Any], digits: str, *, phone: bool) -> bool:
    """The slot's length, and for a phone number a first digit of 2-9."""
    return _length_ok(c, digits) and (not phone or digits[:1] in NANP_FIRST)


# --------------------------------------------------------------------------- speech parse


def _where_raw(c: Mapping[str, Any], norm: str, lang: str, label: str | None,
               other_labels: Sequence[str], *, phone: bool
               ) -> tuple[str | None, tuple[tuple[int, int], ...]]:
    fam = lang_family(lang)
    allowed = CARRIERS[fam] | label_words(label, lang)
    toks = norm.split()
    lo, hi = 0, len(toks)
    # Carrier words come off the edges only, so "one" inside a number still counts.
    while lo < hi and toks[lo] in allowed and spoken_digits(" ".join(toks[lo:hi]), lang) is None:
        lo += 1
    while lo < hi and toks[hi - 1] in allowed and spoken_digits(" ".join(toks[lo:hi]), lang) is None:
        hi -= 1
    whole = spoken_digits(" ".join(toks[lo:hi]), lang)
    if whole is not None and _fits(c, as_phone(whole) if phone else whole, phone=phone):
        return whole, ((lo, hi),)
    # A value inside a longer sentence: refused when the sentence names another collected slot
    # (it may correct that slot), and accepted only as the one distinct value of the slot's
    # length, followed by at most MAX_WORDS_AFTER words.
    if other_labels and names_label(toks, other_labels, lang):
        return whole, ((lo, hi),) if whole is not None else ()
    sized = [x for x in run_candidates(toks, lang, phone=phone) if _fits(c, x[0], phone=phone)]
    if len({x[0] for x in sized}) == 1 and min(x[1] for x in sized) <= MAX_WORDS_AFTER:
        end = max(x[3] for x in sized)
        if phone and any(a >= end for a, _ in token_number_runs(toks, lang)):
            # Another number follows the value ("212 555 1234 no 1235"): the resolver decides.
            return None, ()
        return sized[0][0], tuple(dict.fromkeys((x[2], x[3]) for x in sized))
    return whole, ((lo, hi),) if whole is not None else ()


def _where(c: Mapping[str, Any], norm: str, lang: str, label: str | None,
           other_labels: Sequence[str], *, phone: bool
           ) -> tuple[str | None, tuple[tuple[int, int], ...]]:
    """The candidate digits (unvalidated) and the ``[lo, hi)`` token ranges they were read from.
    With ``phone``, a ten-digit reading starting with 0 or 1 is no value."""
    value, ranges = _where_raw(c, norm, lang, label, other_labels, phone=phone)
    if phone and value is not None:
        value = as_phone(value)
        if _length_ok(c, value) and not _fits(c, value, phone=True):
            return None, ()
    return value, ranges


def _extendable(tok: str, lang: str) -> bool:
    fam = lang_family(lang)
    if tok in TENS[fam] or tok in REPEATERS[fam] or tok in _EXTENDABLE_WORDS:
        return True
    if TENS_JOINER[fam] is not None and tok == TENS_JOINER[fam]:
        return True
    # A recognizer that writes numerals may show "20" before it hears "twenty five" ("25").
    return _is_digit_token(tok) and len(tok) == 2 and tok[1] == "0" and tok[0] != "0"


# --------------------------------------------------------------------------- the type


class Digits(TypeDefaults):
    """A digit string: exact length, a range, or the default bounds."""

    name: ClassVar[str] = "digits"
    has_options: ClassVar[bool] = False
    registers_exact_value: ClassVar[bool] = True
    span_masked: ClassVar[bool] = False
    prompt_value_names: ClassVar[frozenset[str]] = frozenset({"length"})
    constraint_keys: ClassVar[tuple[str, ...]] = _CONSTRAINT_KEYS
    case_categories: ClassVar[frozenset[str]] = frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot",
        "intent_switch", "should_not_accept"})

    #: Read a North American number (the phone type sets it).
    _phone: ClassVar[bool] = False

    def _constraints(self, d: Decl) -> Mapping[str, Any]:
        """The constraints the rules read; the phone type fixes its own."""
        return d.constraints

    # ------------------------------------------------------------------ constraints

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """Problems with ``length``/``minLength``/``maxLength``: unknown keys, values that are not
        positive integers (a bool or a numeric string is not), a length combined with a range, or
        a minimum above the maximum."""
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k not in _CONSTRAINT_KEYS]
        good: dict[str, int] = {}
        for key in ("length", "minLength", "maxLength"):
            if key not in c:
                continue
            v = c[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                problems.append(f"{key} must be a positive integer")
            else:
                good[key] = v
        if "length" in c and ("minLength" in c or "maxLength" in c):
            problems.append("length can't be combined with minLength or maxLength")
        if "minLength" in good and "maxLength" in good and good["minLength"] > good["maxLength"]:
            problems.append("minLength is greater than maxLength")
        return problems

    # ------------------------------------------------------------------ parsing

    def _candidate(self, norm: str, d: Decl, ctx: TypeCtx
                   ) -> tuple[str | None, tuple[tuple[int, int], ...]]:
        return _where(self._constraints(d), norm, ctx.lang, ctx.label, ctx.other_labels,
                      phone=self._phone)

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The staged digit reading, validated, with the number runs that carry it.

        ``value_runs`` are the runs the value was read from, plus every other run whose digits
        hold the value (the caller said it twice, "0000 ... no, 0000") or that can't be read, so a
        mask by runs leaves no copy of a sensitive value behind. ``None`` when the words can't be
        located."""
        norm = normalize(text, ctx.lang)
        if not norm:
            return None
        raw, ranges = self._candidate(norm, d, ctx)
        value = self.canon(raw, "speech", d, ctx) if raw is not None else None
        if value is None:
            return None
        nfc = unicodedata.normalize("NFC", text)
        located = normalize_located(nfc, ctx.lang)
        if not ranges or located is None:
            return Parsed(value)
        spans = [(located[lo].start, located[hi - 1].end) for lo, hi in ranges if hi > lo]
        if not spans:
            return Parsed(value)
        runs = number_runs(nfc, _RUN_LANGS)
        picked = tuple(i for i, r in enumerate(runs)
                       if any(r.start < end and start < r.end for start, end in spans)
                       or r.digits is None or value in r.digits)
        return Parsed(value, value_runs=picked)

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The keys as typed (a trailing ``#`` dropped), when they validate."""
        keys = (digits or "").strip().rstrip("#")
        if not keys:
            return None
        value = self.canon(keys, "dtmf", d, ctx)
        return Parsed(value) if value is not None else None

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        """ASCII digits of the slot's length or bounds."""
        return _digits_ok(self._constraints(d), value)

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """``value`` with surrounding spaces removed, when it validates. A value from any source
        but the caller's own words or keys (the resolver) also needs the slot's exact length, so a
        slot declared without one takes no resolver value (fail closed)."""
        s = str(value).strip()
        if not self.validate(s, d, ctx):
            return None
        if source not in DETERMINISTIC_SOURCES and len(s) != _model_length(self._constraints(d)):
            return None
        return s

    def short_answer(self, text: str, d: Decl, ctx: TypeCtx) -> bool:
        """A fixed-length answer cut short: every word is a number word or a carrier (the slot's
        label too), and they spell fewer digits than the slot needs ("nine four one"). The caller
        is asked again at once; the resolver can't recover digits it never heard."""
        length = _exact_length(self._constraints(d))
        norm = normalize(text, ctx.lang)
        if length is None or not norm.strip():
            return False
        allowed = CARRIERS[lang_family(ctx.lang)] | label_words(ctx.label, ctx.lang)
        toks = norm.split()
        numbers = [t for t in toks if is_number_token(t, ctx.lang)]
        if not numbers or any(t not in allowed and not is_number_token(t, ctx.lang) for t in toks):
            return False
        digits = spoken_digits(" ".join(numbers), ctx.lang)
        return digits is not None and 0 < len(digits) < length

    # ------------------------------------------------------------------ early finish

    def early_outcome(self, partial: str, d: Decl, ctx: TypeCtx) -> tuple[EarlyOutcome, str | None]:
        """Whether a partial result is already the complete answer of an exact-length slot:
        ``("complete", value)`` only when the speech parse gives a valid value of that length, no
        other distinct value of the length occurs, and the last word can't still grow ("twenty"
        may become "twenty five"); ``("ambiguous", None)`` for two or more such values; otherwise
        ``("incomplete", None)``."""
        c = self._constraints(d)
        length = _exact_length(c)
        if length is None:
            return "incomplete", None
        norm = normalize(partial, ctx.lang)
        toks = norm.split()
        if not toks or _extendable(toks[-1], ctx.lang):
            return "incomplete", None
        sized = {x[0] for x in run_candidates(toks, ctx.lang, phone=self._phone)
                 if _fits(c, x[0], phone=self._phone)}
        if len(sized) > 1:
            return "ambiguous", None
        raw, _ = self._candidate(norm, d, ctx)
        value = self.canon(raw, "speech", d, ctx) if raw is not None else None
        if value is None or len(value) != length or (sized and value not in sized):
            return "incomplete", None
        return "complete", value

    def _settle_ms(self) -> int:
        return 0

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        """The complete answer of :meth:`early_outcome`, finished at once."""
        outcome, value = self.early_outcome(partial, d, ctx)
        if outcome != "complete" or value is None:
            return None
        return Early(value, settle_ms=self._settle_ms())

    # ------------------------------------------------------------------ Gather

    def gather(self, d: Decl) -> GatherSpec:
        """A digit count only for an exact length; ``end_of_input_s`` from the declaration when it
        sets one."""
        return GatherSpec(num_digits=_exact_length(self._constraints(d)), end_of_input_s=d.end_of_input_s)

    # ------------------------------------------------------------------ resolver

    def guidance(self) -> str:
        """The resolver's paragraph on digits given in parts and the slot's length."""
        return _DIGITS_GUIDANCE

    def canonical_clause(self) -> str:
        """The digits part of the resolver's canonical-form sentence."""
        return _CANONICAL_CLAUSE

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """The resolver's value, accepted only for an exact length, with exactly that many digits,
        when the caller's words hold it (:func:`owlbank.slots.grounding.digits_held`: one stretch
        inside one number run, or whole runs in spoken order; the phone type may leave off a
        leading country-code one). A slot without an exact length can't be grounded (fail
        closed)."""
        if not isinstance(model_value, str) or not utterance:
            return None
        value = self.canon(model_value, "model", d, ctx)
        if value is None:
            return None
        return value if digits_held(value, utterance, ctx.lang, phone=self._phone) else None

    def value_runs(self, value: str, utterance: str, lang: str) -> tuple[int, ...] | None:
        """The number runs that hold a grounded value, for masking
        (:func:`owlbank.slots.grounding.grounded_runs`, located as :meth:`ground` holds it)."""
        return grounded_runs(value, utterance, lang=lang, phone=self._phone)

    # ------------------------------------------------------------------ surfaces

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """The digits one word each, comma separated."""
        return digits_words(value, lang)

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """An inferred value read back digit by digit; never a sensitive one."""
        if sensitive or not (value.isascii() and value.isdigit()):
            return None
        return ReadBack(digits_words(value, ctx.lang))

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """The digits, and their spoken form with and without the commas."""
        if not value:
            return ()
        if not (value.isascii() and value.isdigit()):
            return (value,)
        spoken = digits_words(value, lang)
        return value, spoken, spoken.replace(",", "")

    def mask(self, value: str, parsed: Parsed) -> Mask:
        """The number runs the value was read from; the whole utterance when they are unknown."""
        if not parsed.value_runs:
            return Mask(whole=True)
        return Mask(value_runs=parsed.value_runs)

    def template_values(self, d: Decl, ctx: TypeCtx) -> Mapping[str, str]:
        """``length`` for an exact-length slot."""
        length = _exact_length(self._constraints(d))
        return {"length": str(length)} if length is not None else {}
