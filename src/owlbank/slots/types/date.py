"""The ``date`` slot type: a calendar date.

Contract:

* The canonical value is an ISO date (``"2026-10-15"``); :meth:`DateType.validate` applies the
  ``min`` and ``max`` ISO date bounds.
* Speech is read by :func:`owlbank.slots.normalize.parse_date_parts`: a month name with a day
  ("October fifteenth", "the fifteenth of October", "quince de octubre"), an optional year, or
  "today"/"tomorrow". A date said without a year takes the year (last, this or next) that puts it
  nearest the call's date, preferring one inside the bounds.
* A numeric date is read in the locale's order, month first in en-US and day first in es-US
  ("3 5 1985", "three five nineteen eighty five"), and a first number over 12 settles the order
  the other way ("15 3 1985" is March 15 in either language, and "3 15 1985" too). It needs a
  four-digit or spoken year; a two-digit year is never guessed. Years are read as "1985",
  "nineteen eighty five", "nineteen oh five" and "two thousand five".
* The keypad gives ``MMDDYYYY`` in en-US and ``DDMMYYYY`` in es-US, with the same rule for a first
  pair over 12.
* Constraints: ``min`` and ``max`` ISO dates, ``notFuture`` (not after the call's date),
  ``earliestYear`` (an integer year) and ``requireYear`` (a date said without its year, or by
  "today" or "tomorrow", is no date, so the nearest-year guess never runs: a date of birth).
* A resolver value, for an answer or a correction, counts only if the speech parse (with the same
  year rule) reads exactly that date from one contiguous span of the caller's words, a whole phrase
  (:func:`~owlbank.slots.grounding.span_held`): a date mixing two stated dates (the day of one, the
  year of another) never grounds.
* An inferred date is read back in its spoken form (:meth:`DateType.readback`), never a sensitive
  one (a date of birth is asked again). No early finish. A sensitive date is masked as the whole
  utterance, because the parse doesn't locate the words it read, so every word of the date phrase
  goes with it. :meth:`DateType.scrub_forms` lists every rendering a log line could carry.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import Any, ClassVar

from owlbank.slots.grounding import span_held
from owlbank.slots.normalize import (
    DATE_STOP,
    MONTHS,
    lang_family,
    normalize,
    parse_cardinal,
    parse_date_parts,
    parse_year,
)
from owlbank.slots.types import Decl, Source
from owlbank.slots.types.base import Mask, Parsed, ReadBack, TypeCtx, TypeDefaults

__all__ = ["DateType"]

_CONSTRAINT_KEYS = ("min", "max", "notFuture", "earliestYear", "requireYear")
_RELATIVE_WORDS = frozenset({"today", "tomorrow", "hoy", "manana"})
_LANG_FAMILIES = ("en", "es")
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KEYPAD_RE = re.compile(r"\d{8}")


def _month_names(fam: str) -> dict[int, str]:
    """Month number to its full name. The first name listed for a month in
    :data:`~owlbank.slots.normalize.MONTHS` is the full one; abbreviations follow it."""
    out: dict[int, str] = {}
    for word, month in MONTHS[fam].items():
        out.setdefault(month, word)
    return out


_MONTH_NAMES: dict[str, dict[int, str]] = {fam: _month_names(fam) for fam in MONTHS}


def _to_date(value: object) -> date | None:
    """``value`` as a date, or ``None``. A malformed bound reads as no bound, as the run-time
    validator always has; :meth:`DateType.check_constraints` is what rejects it."""
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        return None


def _month_day(first: int, second: int, fam: str) -> tuple[int, int] | None:
    """``(month, day)`` for two numbers said or keyed in a row. The locale's order decides
    (month first in en, day first in es), unless the number it would make the month is over 12:
    then the other order is the only reading left."""
    month, day = (second, first) if fam == "es" else (first, second)
    if month > 12:
        month, day = day, month
    return (month, day) if 1 <= month <= 12 and 1 <= day <= 31 else None


def _ymd(month_day: tuple[int, int] | None, year: int) -> str | None:
    if month_day is None:
        return None
    try:
        return date(year, *month_day).isoformat()
    except ValueError:
        return None


def _numeric_speech(normalized: str, lang: str) -> str | None:
    """A date said as three numbers: two small ones and a year ("3 5 1985", "three five nineteen
    eighty five", "15 3 1985"), the day and month in the locale's order. No year, or a year of
    two digits, gives ``None``."""
    fam = lang_family(lang)
    toks = [t for t in normalized.split() if t not in DATE_STOP[fam]]
    for first, i in _small_numbers(toks, 0, lang):
        for second, j in _small_numbers(toks, i, lang):
            year = parse_year(toks, j, lang)
            if year is not None and year[1] == len(toks):
                got = _ymd(_month_day(first, second, fam), year[0])
                if got is not None:
                    return got
    return None


def _small_numbers(toks: list[str], i: int, lang: str) -> list[tuple[int, int]]:
    """Every way the words from ``i`` start with a number from 1 to 31, longest first: the longest
    reading alone would take "tres mil novecientos ochenta y cinco" for a day."""
    out = []
    for end in range(len(toks), i, -1):
        got = parse_cardinal(toks[:end], i, lang)
        if got is not None and got[1] == end and 1 <= got[0] <= 31:
            out.append(got)
    return out


class DateType(TypeDefaults):
    """A calendar date, canonical as ``YYYY-MM-DD``."""

    name: ClassVar[str] = "date"
    registers_exact_value: ClassVar[bool] = True
    span_masked: ClassVar[bool] = True
    masks_unparsed_whole: ClassVar[bool] = True
    has_options: ClassVar[bool] = False
    constraint_keys: ClassVar[tuple[str, ...]] = _CONSTRAINT_KEYS
    case_categories: ClassVar[frozenset[str]] = frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot",
        "intent_switch", "should_not_accept",
    })

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """``min`` and ``max`` are ISO dates (``YYYY-MM-DD``) with ``min <= max``; ``notFuture`` and
        ``requireYear`` are booleans; ``earliestYear`` is a whole year from 1 to 9999. Any other
        key is an error."""
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k not in _CONSTRAINT_KEYS]
        bounds: dict[str, date] = {}
        for key in ("min", "max"):
            if key not in c:
                continue
            raw = c[key]
            got = _to_date(raw) if isinstance(raw, str) and _ISO_RE.fullmatch(raw) else None
            if got is None:
                problems.append(f"{key} must be an ISO date (YYYY-MM-DD), got {raw!r}")
            else:
                bounds[key] = got
        if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]:
            problems.append("min must not be after max")
        for key in ("notFuture", "requireYear"):
            if key in c and not isinstance(c[key], bool):
                problems.append(f"{key} must be true or false, got {c[key]!r}")
        if "earliestYear" in c:
            raw = c["earliestYear"]
            if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= 9999:
                problems.append(f"earliestYear must be a whole year from 1 to 9999, got {raw!r}")
        return problems

    def _canonical(self, value: object, d: Decl, today: date, *, bounded: bool = True) -> str | None:
        s = str(value).strip()
        if not _ISO_RE.fullmatch(s):
            return None
        day = _to_date(s)
        if day is None:
            return None
        if not bounded:
            return day.isoformat()
        c = d.constraints
        first = _to_date(c["min"]) if "min" in c else None
        last = _to_date(c["max"]) if "max" in c else None
        if (first and day < first) or (last and day > last):
            return None
        if c.get("notFuture") is True and day > today:
            return None
        earliest = c.get("earliestYear")
        if isinstance(earliest, int) and not isinstance(earliest, bool) and day.year < earliest:
            return None
        return day.isoformat()

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        """An ISO date within the slot's bounds."""
        return self._canonical(value, d, ctx.today) == value

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """``value`` as an ISO date within the bounds, or ``None``."""
        return self._canonical(value, d, ctx.today)

    def _resolve_year(self, month: int, day: int, year: int | None, d: Decl,
                      today: date) -> str | None:
        """The ISO date for the parts. Without a year, the candidate in last, this or next year
        nearest ``today``, among those inside the bounds when any is (a caller naming a payment
        date in October means the coming one, not last year's); none at all when the slot
        requires the year."""
        if year is not None:
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                return None
        if d.constraints.get("requireYear") is True:
            return None
        candidates = []
        for y in (today.year - 1, today.year, today.year + 1):
            try:
                candidates.append(date(y, month, day))
            except ValueError:
                continue
        valid = [c for c in candidates if self._canonical(c.isoformat(), d, today) is not None]
        pool = valid or candidates
        if not pool:
            return None
        return min(pool, key=lambda c: abs(c.toordinal() - today.toordinal())).isoformat()

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The whole utterance read as a date, its year resolved against ``ctx.today``."""
        value = self._read(text, d, ctx, bounded=True)
        return None if value is None else Parsed(value)

    def _read(self, text: str, d: Decl, ctx: TypeCtx, *, bounded: bool) -> str | None:
        """The date the words say: a month name with a day, or three numbers. A missing year is
        resolved as for an answer (preferring one inside the bounds) either way, unless the slot
        requires it; ``bounded`` only decides whether a date outside the bounds reads ``None``."""
        normalized = normalize(text, ctx.lang)
        if not normalized:
            return None
        if d.constraints.get("requireYear") is True and not _RELATIVE_WORDS.isdisjoint(normalized.split()):
            return None
        parts = parse_date_parts(normalized, ctx.lang, ctx.today)
        if parts is None:
            resolved = _numeric_speech(normalized, ctx.lang)
        else:
            resolved = self._resolve_year(*parts, d=d, today=ctx.today)
        return None if resolved is None else self._canonical(resolved, d, ctx.today, bounded=bounded)

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """``MMDDYYYY`` in en-US, ``DDMMYYYY`` in es-US; a first pair over 12 settles the order the
        other way. A trailing ``#`` is tolerated."""
        keys = (digits or "").strip().rstrip("#")
        if not _KEYPAD_RE.fullmatch(keys):
            return None
        iso = _ymd(_month_day(int(keys[:2]), int(keys[2:4]), lang_family(ctx.lang)), int(keys[4:]))
        value = None if iso is None else self._canonical(iso, d, ctx.today)
        return None if value is None else Parsed(value)

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """The model's date, canonical, if one contiguous span of the caller's words, a whole
        phrase, parses to exactly it, its year resolved against ``ctx.today`` as for an answer
        (:func:`~owlbank.slots.grounding.span_held`); else ``None``."""
        value = self._canonical(model_value, d, ctx.today)
        if value is None:
            return None
        return span_held(value, utterance, ctx.lang,
                         lambda span: self._read(span, d, ctx, bounded=False), "date")

    def canonical_clause(self) -> str:
        return "YYYY-MM-DD for a date"

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """Month name, day and year in the call's language ("March 5, 1985", "5 de marzo de
        1985"). A value that isn't an ISO date is returned as written."""
        return _spoken(value, lang)

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """An inferred date read back in its spoken form; never a sensitive one, which the caller
        is asked for again."""
        return None if sensitive else ReadBack(_spoken(value, ctx.lang))

    def mask(self, value: str, parsed: Parsed) -> Mask:
        """The whole utterance: the parse doesn't locate the date phrase, and a date said in words
        or keyed runs through month, day, ordinal and year words that no number-run mask covers."""
        return Mask(whole=True)

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """Every exact string a log line could carry for ``value``: the ISO date, its spoken form in
        each language, ``MM/DD/YYYY``, ``MM-DD-YYYY`` and ``MMDDYYYY``, and for es-US the day-first
        ``DD/MM/YYYY``, ``DD-MM-YYYY`` and ``DDMMYYYY``."""
        if not value:
            return ()
        day = _to_date(value) if _ISO_RE.fullmatch(value.strip()) else None
        if day is None:
            return (value,)
        forms = [value, *(_spoken(value, fam) for fam in _LANG_FAMILIES)]
        orders = ("%m%d%Y", "%d%m%Y") if lang_family(lang) == "es" else ("%m%d%Y",)
        for order in orders:
            digits = day.strftime(order)
            forms += [digits, f"{digits[:2]}/{digits[2:4]}/{digits[4:]}",
                      f"{digits[:2]}-{digits[2:4]}-{digits[4:]}"]
        return tuple(dict.fromkeys(forms))


def _spoken(value: str, lang: str) -> str:
    day = _to_date(value) if _ISO_RE.fullmatch(value.strip()) else None
    if day is None:
        return value
    fam = lang_family(lang)
    month = _MONTH_NAMES[fam][day.month]
    if fam == "es":
        return f"{day.day} de {month} de {day.year}"
    return f"{month.capitalize()} {day.day}, {day.year}"
