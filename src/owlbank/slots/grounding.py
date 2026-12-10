"""Grounding helpers: what the caller's words hold, so a model-proposed value counts only if the
caller actually said it.

Pure functions, no I/O. Each slot type grounds a resolver value with its own rules
(:meth:`owlbank.slots.types.base.SlotType.ground`); this module holds the word-level helpers they
and the engine share:

* digits (:func:`digits_held`, called by :meth:`owlbank.slots.types.digits.Digits.ground` once the
  type has checked the value's form and exact length): the value is held by the utterance's
  number runs read in the call language (:func:`call_runs`, :func:`runs_holding`). A run is what
  the caller said in one go. The value is either one unbroken stretch of digits inside a single
  run, or two or more whole runs in spoken order; between two used runs only single-digit runs
  may be skipped, and only when both used runs beside them give 2 or more digits (the "two" of
  "48, and the last two are 21"). This refuses a piece of a run joined to another run: "1234 no
  wait 5678" grounds 1234 or 5678, not 3456 or 1256, and in "dos cero dos, cinco cinco seis...
  no, cinco cinco cinco, cero uno cuatro dos" (a correction inside a group) no ten-digit value
  grounds, so the caller is asked again. "One, one two three four" grounds 1234 (inside the
  second run), "area code 202, then 555, then 0142" grounds 2025550142 (whole runs), and "23456,
  oh, no actually it is 12345" grounds both 12345 and 23456. Grounding sees digit groups, not
  correction words, so a splice that looks like ordinary speech still grounds ("12 then 34. no
  wait. 56 then 78" grounds 3456); the resolver is told to return the last complete value, the
  auth service checks every factor, and a read-back is the slot's ``confirm`` setting. For the
  phone type the first of several whole runs may also drop a leading ``1`` (the country code),
  when the value is a ten-digit number whose first digit is 2-9. The value's digits must also
  occur in order in the call language's digit stream (:func:`digit_stream`), a second reading of
  the same words;
* currency, number and date (:func:`span_held`): the value is what the type's own speech parse
  reads from one contiguous span of the caller's words in the call language, a whole phrase (no
  adjacent word changes its reading) with only the type's own words inside it;
* :func:`named_in` says whether an option's spoken name or an alias was said, so a model ``exact``
  can be demoted to ``inferred``;
* :func:`grounded_runs` reports, for :func:`owlbank.sensitive.placeholder_text`, the runs that
  hold the value (the latest way, the caller's last attempt);
* :func:`ground_with_reason` grounds a resolver value with the slot type's own rules and says,
  as a code for the troubleshooting trace, which check refused it.

Runs are read in the call language only (:func:`number_runs` over the NFC text with the call
language's word list and joiners, each run read by :func:`run_digits`), so a number word of the
other language never adds digits, and Spanish "o" ("or") ends a run. The placeholder reads runs of
both languages (:data:`RUN_LANGS`); every call-language run lies inside one of those, so
:func:`grounded_runs` reports the both-language runs that contain the holding runs, and
masking them hides every digit of the value.

A run of number tokens that doesn't read as a whole is split at the language's joiners ("y",
"and"; :func:`read_at_joiners`) and each piece is read, so Spanish "uno, dos, tres y cuatro"
grounds 1234. A run that reads as a whole ("treinta y uno", 31) is never split.
The split only adds digits the caller said: every digit comes from reading the caller's own words.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .normalize import (
    _JOINERS,
    _TOKEN_RE,
    CURRENCY_WORDS,
    MONTHS,
    NANP_FIRST,
    NUMBER_WORDS,
    NumberRun,
    _read_digits,
    _token_key,
    is_number_token,
    lang_family,
    normalize,
    number_runs,
    spoken_digits,
)
from .types import Decl, GroundReason, OptionView

if TYPE_CHECKING:  # the type modules import this module; the protocol is needed for hints only
    from .types.base import SlotType, TypeCtx

#: The languages of :func:`owlbank.slots.normalize.number_runs` for located runs (as in
#: :func:`owlbank.sensitive.placeholder_text`).
RUN_LANGS: tuple[str, str] = ("en", "es")


# ---------------------------------------------------------------------------- digits


def read_at_joiners(n: int, is_joiner: Callable[[int], bool],
                    read: Callable[[int, int], str | None]) -> str | None:
    """Read a run of ``n`` tokens: ``read(0, n)`` if it reads as a whole; else the run is split at
    its joiner tokens and read piece by piece, left to right.

    From each start, the longest piece that ends before a joiner (or at the run's end) and reads
    is taken, so "treinta y uno y dos" is 31 then 2, not 30, 1, 2. A piece that doesn't read is
    skipped up to the next joiner (it adds no digits); joiners themselves add none. ``read(lo,
    hi)`` reads tokens ``[lo, hi)``. ``None`` if nothing reads."""
    whole = read(0, n) if n else None
    if whole:
        return whole
    joiners = [k for k in range(n) if is_joiner(k)]
    if not joiners:
        return None
    out: list[str] = []
    lo = 0
    while lo < n:
        if is_joiner(lo):
            lo += 1
            continue
        ends = [k for k in joiners if k > lo] + [n]
        for hi in reversed(ends):
            got = read(lo, hi)
            if got:
                out.append(got)
                lo = hi + 1
                break
        else:
            lo = ends[0] + 1
    return "".join(out) or None


def digit_stream(normalized: str, lang: str) -> str:
    """The concatenated digits of every maximal run of number tokens in ``normalized``
    (:func:`normalize.is_number_token`), each run read with :func:`normalize.spoken_digits`.
    A run that doesn't read is split at the language's joiners and each piece read
    (:func:`read_at_joiners`); what still doesn't read is skipped (it adds no digits)."""
    out: list[str] = []
    run: list[str] = []
    for tok in [*normalized.split(), ""]:   # "" ends the last run
        if tok and is_number_token(tok, lang):
            run.append(tok)
            continue
        if run:
            digits = _read_token_run(run, lang)
            if digits:
                out.append(digits)
            run = []
    return "".join(out)


def _read_token_run(toks: list[str], lang: str) -> str | None:
    """One run of :func:`digit_stream`, split at ``lang``'s joiners if it doesn't read whole."""
    joiners = _JOINERS[lang_family(lang)]
    return read_at_joiners(len(toks), lambda k: toks[k] in joiners,
                           lambda lo, hi: spoken_digits(" ".join(toks[lo:hi]), lang))


def run_digits(text: str, run: NumberRun, langs: Sequence[str] = RUN_LANGS) -> str | None:
    """A :func:`number_runs` run's digits (``text`` is the text the runs were found in, ``langs``
    the languages they were found with): ``run.digits`` if it reads as a whole, else the run split
    at the joiners of ``langs`` ("and", "y", "con") with each piece read in the first of ``langs``
    that reads it (:func:`read_at_joiners`). ``None`` if nothing reads."""
    if run.digits is not None:
        return run.digits
    seg = text[run.start:run.end]
    toks = list(_TOKEN_RE.finditer(seg))
    joiners = frozenset().union(*(_JOINERS[lang_family(lang)] for lang in langs))
    return read_at_joiners(
        len(toks), lambda k: _token_key(toks[k].group()) in joiners,
        lambda lo, hi: _read_digits(seg[toks[lo].start():toks[hi - 1].end()], langs))


def is_ordered_subsequence(value: str, stream: str) -> bool:
    """``value``'s characters occur in ``stream`` in order (not necessarily adjacent)."""
    it = iter(stream)
    return all(c in it for c in value)


def runs_holding(value: str, runs: Sequence[str | None], *,
                 country_one: bool = False) -> tuple[int, ...] | None:
    """Indices (ascending) of the runs that hold ``value``, or ``None`` if none do.

    ``runs`` are the digit strings of the utterance's number runs in order (``None`` for a run
    that doesn't read; it is never used). ``value`` is held either

    * inside one run: an unbroken stretch of that run's digits (``(i,)``); or
    * by whole runs ``i1 < ... < ik`` (k >= 2) whose digits concatenate to ``value``, in spoken
      order. Runs before ``i1`` and after ``ik`` are ignored. Between two used runs, runs may be
      skipped only if each is a single digit and both used runs beside the gap have 2 or more
      digits (a counting word between groups: "the first two are four eight and the last two are
      two one" holds 4821 in runs 2, 48, 2, 21; the first 2 is ignored, the second skipped). A
      caller saying one digit at a time makes every digit its own run, so between such runs
      nothing is skipped. With ``country_one`` the first of them may drop a leading ``1`` (the
      country code before a group said on its own); it then gives one digit fewer beside a gap.

    This refuses a part of a run joined to another run (a correction inside a group: "five five
    six... no, five five five"), a group of 2 or more digits skipped between two used runs
    ("407 then 555, no, 544, then 5555"), and a digit skipped next to a single-digit run ("one
    then two then three then four. no wait. one then two then three then five" refuses 1245).
    It sees digit groups, not correction words: a splice that looks like ordinary speech ("12
    then 34. no wait. 56 then 78" holds 3456 in two adjacent runs) is held. Refusing a value the caller did say costs a
    re-ask; accepting one they didn't is the failure grounding exists to prevent.

    Of several ways to hold the value the latest is returned: the one whose last run is latest,
    then whose run before it is latest, and so on. The caller's last attempt is the one the value
    came from.
    """
    if not value:
        return None

    def latest(cands: list[tuple[int, ...]]) -> tuple[int, ...] | None:
        return max(cands, key=lambda t: t[::-1]) if cands else None

    @functools.cache
    def whole(end: int, before: int, last: bool) -> tuple[int, ...] | None:
        """The latest way to make ``value[:end]`` (``end`` > 0) of whole runs before ``before``.
        ``last``: the runs made are the value's last, so any run after them is ignored; otherwise
        run ``before`` is used, and single-digit runs may lie between it and the next used run
        only if both of those give 2 or more digits."""
        nxt = runs[before] if not last else None
        for i in range(before - 1, -1, -1):
            d = runs[i]
            gap = not last and i < before - 1
            if d and (not gap or len(nxt or "") >= 2):
                cands: list[tuple[int, ...]] = []
                head = value[:end]
                # Beside a gap a run must give 2 or more digits; a dropped 1 doesn't count.
                least = 2 if gap else 1
                first = d if d == head else (
                    d[1:] if country_one and d[:1] == "1" and d[1:] == head else None)
                if first is not None:
                    if len(first) >= least:
                        cands.append((i,))
                elif len(d) < end and head.endswith(d) and len(d) >= least:
                    got = whole(end - len(d), i, False)
                    if got is not None:
                        cands.append((*got, i))
                if cands:
                    return latest(cands)    # a later ``i`` wins over every earlier one
            if not last and not (d and len(d) == 1 and len(nxt or "") >= 2):
                return None                 # only a single digit between two groups is skipped
        return None

    inside = [(i,) for i, d in enumerate(runs) if d and value in d]
    built = whole(len(value), len(runs), True)
    return latest(inside + ([built] if built is not None else []))


def call_runs(speech: str, lang: str) -> tuple[str, list[NumberRun], list[str | None]]:
    """``(text, runs, digits)``: ``text`` is ``speech`` in NFC, ``runs`` its :func:`number_runs`
    in the call language (``lang``'s family only), and ``digits`` each run read by
    :func:`run_digits` in that language (``None`` for a run that doesn't read)."""
    text = unicodedata.normalize("NFC", speech)
    langs = (lang_family(lang),)
    runs = number_runs(text, langs)
    return text, runs, [run_digits(text, r, langs) for r in runs]


def _country_one(value: str, phone: bool) -> bool:
    """A leading ``1`` may be left off: the phone type, and ``value`` is a ten-digit North
    American number (first digit 2-9), as :func:`owlbank.slots.normalize.as_phone` reads one."""
    return phone and len(value) == 10 and value[:1] in NANP_FIRST


def digits_held(value: str, speech: str | None, lang: str, *, phone: bool = False) -> bool:
    """Whether the caller's words hold the digit string ``value`` (already in canonical form and of
    the slot's exact length; the type checks that). Both:

    * it is held by the number runs of ``speech`` read in the call language (:func:`call_runs`,
      :func:`runs_holding`; with ``phone`` a leading country-code ``1`` may be left off), exactly
      as :func:`grounded_runs` locates it for masking;
    * it is an ordered subsequence of ``digit_stream(normalize(speech, lang), lang)``. This second
      reader of the same words agrees with the runs on ordinary speech, but not on every input
      (a numeral glued to a word by a hyphen, a repeater cut off by a semicolon), so a value is
      accepted only where both readings hold it."""
    if not value or not (value.isascii() and value.isdigit()) or not speech:
        return False
    if not is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang)):
        return False
    return runs_holding(value, call_runs(speech, lang)[2],
                        country_one=_country_one(value, phone)) is not None


def grounded_runs(value: str, speech: str | None, *, lang: str,
                  phone: bool = False) -> tuple[int, ...] | None:
    """Indices into ``number_runs(NFC(speech), RUN_LANGS)`` of the runs that hold the value, as
    :func:`digits_held` locates it for the call language ``lang`` (the latest way of
    :func:`runs_holding`); ``phone`` as for the phone type there. Every call-language run lies
    inside one run of both languages, and the indices are of those runs, ascending; masking them
    hides every digit of the value. ``None`` if ``value`` isn't a digit string or no runs hold it
    (``placeholder_text`` then falls back)."""
    if not value or not (value.isascii() and value.isdigit()) or not speech:
        return None
    text, runs, digits = call_runs(speech, lang)
    held = runs_holding(value, digits, country_one=_country_one(value, phone))
    if held is None:
        return None
    both = number_runs(text, RUN_LANGS)
    out: set[int] = set()
    for i in held:
        r = runs[i]
        holder = next((j for j, b in enumerate(both) if b.start <= r.start and r.end <= b.end), None)
        if holder is None:
            return None             # every call-language run lies inside one; fail closed if not
        out.add(holder)
    return tuple(sorted(out))


# ------------------------------------------------------------------------------ spans


#: Words that may sit inside a grounding span, per slot type and language family: the words the
#: type's grammar consumes. A carrier or filler word the parser drops ("its", "like") may only
#: stand outside a span. Numerals are always allowed.
SPAN_WORDS: dict[str, dict[str, frozenset[str]]] = {
    "number": {f: NUMBER_WORDS[f] | {"a", "and", "y"} for f in RUN_LANGS},
    "currency": {f: NUMBER_WORDS[f] | {"a", "and", "y", "con"} | CURRENCY_WORDS[f]["major"]
                 | CURRENCY_WORDS[f]["minor"] for f in RUN_LANGS},
    "date": {f: NUMBER_WORDS[f] | set(MONTHS[f]) | {"a", "and", "y", "the", "of", "de", "del", "el"}
             for f in RUN_LANGS},
}
_NUMERAL_RE = re.compile(r"\d[\d.,]*")


def span_held(value: str, speech: str | None, lang: str, parse: Callable[[str], str | None],
              kind: str) -> str | None:
    """``value`` if some contiguous span of whole words of ``speech``, normalized in the call
    language (:func:`normalize.normalize` with ``lang``), is a whole phrase of the slot type
    ``kind`` that reads exactly ``value``; else ``None``.

    ``parse`` is the slot type's own speech reading of a span (canonical value or ``None``), with
    the slot's bounds ignored: a longer reading outside the bounds ("one hundred twenty" at a
    maximum of 100) is still a different value, so the sub-phrase inside it never grounds. The
    caller checks ``value`` against the bounds itself. A span holds the value only if all of
    these hold:

    * it parses to ``value``;
    * every word inside it, not at its edges, is one the type's grammar consumes
      (:data:`SPAN_WORDS`, or a numeral), so "twenty, it's five" never reads 25;
    * it is a whole phrase: extending it on either side or both, through any number of the
      adjacent grammar words (:data:`SPAN_WORDS` or numerals), never parses to a different value.
      "Two hundred" inside "two hundred twenty" reads 220 when extended, so only 220 grounds;
      "1 de enero" inside "1 de enero de mil novecientos noventa" reads 1990, so it never grounds
      a year of its own. A word the grammar doesn't consume ("make", "it", "no", "sorry") stops
      the extension, so "make it two hundred" still reads 200.

    A value built from parts of different stretches never grounds: "two hundred twenty, no,
    thirty" holds 220 and 30, never 230. Like the digit rule, it sees values, not correction
    words: any whole value the caller stated grounds, and the resolver picks which."""
    if not value or not speech:
        return None
    toks = normalize(speech, lang).split()
    n = len(toks)
    allowed = SPAN_WORDS[kind][lang_family(lang)]

    grammar = [t in allowed or _NUMERAL_RE.fullmatch(t) is not None for t in toks]

    def inside_ok(lo: int, hi: int) -> bool:
        return all(grammar[lo + 1:hi - 1])

    def whole(lo: int, hi: int) -> bool:
        first, last = lo, hi
        while first > 0 and grammar[first - 1]:
            first -= 1
        while last < n and grammar[last]:
            last += 1
        for a in range(first, lo + 1):
            for b in range(hi, last + 1):
                if (a, b) != (lo, hi):
                    got = parse(" ".join(toks[a:b]))
                    if got is not None and got != value:
                        return False
        return True

    for width in range(1, n + 1):
        for lo in range(n - width + 1):
            hi = lo + width
            if parse(" ".join(toks[lo:hi])) == value and inside_ok(lo, hi) and whole(lo, hi):
                return value
    return None


# --------------------------------------------------------------------------- options


def named_in(normalized: str, option: OptionView, lang: str) -> bool:
    """The option's spoken name or one of its aliases occurs in ``normalized`` (output of
    :func:`normalize.normalize`) as a contiguous run of whole tokens. A word that merely
    contains an alias ("reddish" for "red") is no match."""
    toks = normalized.split()
    for phrase in (option.name, *option.aliases):
        want = normalize(phrase, lang).split()
        n = len(want)
        if n and any(toks[i:i + n] == want for i in range(len(toks) - n + 1)):
            return True
    return False


# --------------------------------------------------------------------------- reasons


@dataclass(frozen=True, slots=True)
class Grounded:
    """A resolver value after grounding, with why: ``value`` is the canonical value when
    ``reason`` is ``ok`` and ``None`` otherwise."""

    value: str | None
    reason: GroundReason

    def __post_init__(self) -> None:
        if (self.reason == "ok") != (self.value is not None):
            raise ValueError("a value comes with reason 'ok', and only then")


def ground_with_reason(t: SlotType | None, model_value: object, utterance: str, d: Decl | None,
                       ctx: TypeCtx) -> Grounded:
    """The resolver's ``model_value`` grounded by the slot type ``t``
    (:meth:`~owlbank.slots.types.base.SlotType.ground`, the only judge of the value), with a reason
    code for the trace. ``t`` and ``d`` are ``None`` for a correction that names no slot that can be
    corrected (``target_ineligible``).

    When the type refuses the value, the reason says at which check, asked of the type itself: a
    value that isn't a string is ``type_invalid``; at a type whose values are an option list, any
    other refused value is ``option_unknown``; else a value the type's :meth:`canon` refuses is
    ``type_invalid``, a digit value of the right form ``digit_not_said`` and any other value of the
    right form ``not_in_utterance``."""
    if t is None or d is None:
        return Grounded(None, "target_ineligible")
    if not isinstance(model_value, str):
        return Grounded(None, "type_invalid")       # the resolver's schema sends a string
    value = t.ground(model_value, utterance, d, ctx)
    if value is not None:
        return Grounded(value, "ok")
    if t.has_options:
        return Grounded(None, "option_unknown")
    if t.canon(model_value, "model", d, ctx) is None:
        return Grounded(None, "type_invalid")
    from .types.digits import Digits  # imported here: the digits module imports this one

    return Grounded(None, "digit_not_said" if isinstance(t, Digits) else "not_in_utterance")
