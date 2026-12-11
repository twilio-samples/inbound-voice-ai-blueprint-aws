"""The ``number`` slot type: a non-negative whole number, such as a count.

Contract:

* The canonical value is a base-10 integer string with no sign, leading zeros, separators or
  decimal point (``"250"``); :meth:`NumberType.validate` applies the ``min`` and ``max`` bounds.
* Speech is read by :func:`owlbank.slots.normalize.parse_number` ("two hundred fifty",
  "doscientos cincuenta", "250"). A fractional part ("250.5"), a currency word ("250 dollars") or
  a minus sign doesn't match: money is the ``currency`` type, and a count is never negative.
* The keypad gives digits with one optional trailing ``#``; leading zeros are dropped (``0250`` is
  ``"250"``). ``*`` never matches, since a whole number has no decimal point.
* A resolver value, for an answer or a correction, counts only if the speech parse reads exactly
  that number from one contiguous span of the caller's words, a whole phrase
  (:func:`~owlbank.slots.grounding.span_held`), and never when the words hold a minus sign, a
  currency word or a decimal: those make the deterministic parse refuse the answer, and a span
  inside them ("two hundred fifty" of "two hundred fifty dollars") is not a count the caller gave.
* An inferred number is read back as its numeral (:meth:`NumberType.readback`), never a sensitive
  one. No fixed length, so no early finish: the answer ends on silence or ``#``. A sensitive number
  is masked as the whole utterance, because the parse doesn't locate the words it read.

``digits`` stays the type for codes and identifiers, whose leading zeros matter.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar

from owlbank.slots.grounding import span_held
from owlbank.slots.normalize import CURRENCY_WORDS, lang_family, normalize, parse_number
from owlbank.slots.types import Decl, Source
from owlbank.slots.types.base import GatherSpec, Parsed, ReadBack, TypeCtx, TypeDefaults

__all__ = ["NumberType"]

_CONSTRAINT_KEYS = ("min", "max")
_VALUE_RE = re.compile(r"[0-9]+")
_KEYPAD_RE = re.compile(r"([0-9]+)#?")
#: A minus sign before a number, which normalization would otherwise drop with the punctuation.
_NEGATIVE_RE = re.compile(r"(?<!\w)[-−]\s*[0-9]")
#: Spoken decimal points, per language family: a number said with one is not a whole number.
_DECIMAL_WORDS = {"en": frozenset({"point"}), "es": frozenset({"punto", "coma"})}
_DECIMAL_RE = re.compile(r"\d\.\d")


def _bound(value: object) -> int | None:
    """A constraint bound: a non-negative integer, never a bool. A malformed bound reads as no
    bound at run time, as for the other types; :meth:`NumberType.check_constraints` rejects it."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _to_int(s: str) -> int | None:
    """``s`` (ASCII digits) as an integer, or ``None`` when it is too long to convert."""
    try:
        return int(s)
    except ValueError:
        return None


class NumberType(TypeDefaults):
    """A non-negative whole number, canonical as its plain decimal digits."""

    name: ClassVar[str] = "number"
    registers_exact_value: ClassVar[bool] = True
    span_masked: ClassVar[bool] = False
    has_options: ClassVar[bool] = False
    constraint_keys: ClassVar[tuple[str, ...]] = _CONSTRAINT_KEYS
    case_categories: ClassVar[frozenset[str]] = frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot",
        "intent_switch", "should_not_accept",
    })

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """``min`` and ``max`` are non-negative integers (a bool, a float or a numeric string is
        not) with ``min <= max``. Any other key is an error."""
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k not in _CONSTRAINT_KEYS]
        bounds: dict[str, int] = {}
        for key in ("min", "max"):
            if key not in c:
                continue
            got = _bound(c[key])
            if got is None:
                problems.append(f"{key} must be a non-negative integer, got {c[key]!r}")
            else:
                bounds[key] = got
        if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]:
            problems.append("min must not be greater than max")
        return problems

    def _canonical(self, value: object, d: Decl, *, bounded: bool = True) -> str | None:
        s = str(value).strip()
        if not _VALUE_RE.fullmatch(s):
            return None
        n = _to_int(s)
        if n is None:
            return None
        if not bounded:
            return str(n)
        c = d.constraints
        lo = _bound(c.get("min"))
        hi = _bound(c.get("max"))
        if (lo is not None and n < lo) or (hi is not None and n > hi):
            return None
        return str(n)

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        """A canonical whole number within the slot's bounds."""
        return self._canonical(value, d) == value

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """``value`` as plain digits without leading zeros, within the bounds, or ``None``."""
        return self._canonical(value, d)

    def _read(self, text: str, d: Decl, ctx: TypeCtx, *, bounded: bool) -> str | None:
        if not text or _NEGATIVE_RE.search(text):
            return None
        normalized = normalize(text, ctx.lang)
        if not normalized:
            return None
        n = parse_number(normalized, ctx.lang)
        return None if n is None else self._canonical(str(n), d, bounded=bounded)

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The whole utterance read as a whole number (a few carrier words allowed)."""
        value = self._read(text, d, ctx, bounded=True)
        return None if value is None else Parsed(value)

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """Digits with one optional trailing ``#``; leading zeros dropped; ``*`` never matches."""
        m = _KEYPAD_RE.fullmatch((digits or "").strip())
        if m is None:
            return None
        value = self._canonical(m.group(1), d)
        return None if value is None else Parsed(value)

    def gather(self, d: Decl) -> GatherSpec:
        """No digit count (no fixed length); ``end_of_input_s`` from the declaration when set."""
        return GatherSpec(end_of_input_s=d.end_of_input_s)

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """The model's number, canonical, if one contiguous span of the caller's words, a whole
        phrase, parses to exactly it (:func:`~owlbank.slots.grounding.span_held`); ``None`` when the words hold a
        minus sign, a currency word or a decimal (money and fractions are not counts)."""
        value = self._canonical(model_value, d)
        if value is None or not utterance or _NEGATIVE_RE.search(utterance):
            return None
        fam = lang_family(ctx.lang)
        normalized = normalize(utterance, ctx.lang)
        money = CURRENCY_WORDS[fam]["major"] | CURRENCY_WORDS[fam]["minor"] | _DECIMAL_WORDS[fam]
        if _DECIMAL_RE.search(normalized) or any(t in money for t in normalized.split()):
            return None
        return span_held(value, utterance, ctx.lang,
                         lambda span: self._read(span, d, ctx, bounded=False), "number")

    def canonical_clause(self) -> str:
        return "a whole number like 250 for a number"

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """The numeral as written; TTS reads it in the call's language."""
        return value

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """An inferred number read back as its numeral; never a sensitive one."""
        return None if sensitive else ReadBack(value)
