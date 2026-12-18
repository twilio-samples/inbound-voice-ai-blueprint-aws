"""The ``currency`` slot type: a non-negative US dollar amount.

Contract:

* The canonical value is a decimal string with two places (``"250.00"``);
  :meth:`CurrencyType.validate` accepts at most two decimal places, never a negative amount, and
  applies ``min`` and ``max``.
* Speech is read by :func:`owlbank.slots.normalize.parse_amount` ("two hundred fifty dollars",
  "$250", "cien dólares con cincuenta centavos"); only ``USD`` slots parse speech.
* The keypad gives whole dollars, optionally ``*`` and exactly two cent digits, and an optional
  trailing ``#`` (``250`` and ``250*00#`` are 250.00, ``25*50`` is 25.50). One cent digit or three
  don't match: ``250*5`` could mean 50 cents or 5, so the caller is asked again.
* A resolver value, for an answer or a correction, counts only if the speech parse reads exactly
  that amount from one contiguous span of the caller's words, a whole phrase (:func:`~owlbank.slots.grounding.span_held`):
  the model picks among amounts the caller said and never builds one from two stretches.
* An inferred amount is read back in its spoken form (:meth:`CurrencyType.readback`), never a
  sensitive one. No early finish. A sensitive amount is masked as the whole utterance, because the
  parse doesn't locate the words it read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any, ClassVar

from owlbank.slots.grounding import span_held
from owlbank.slots.normalize import lang_family, normalize, parse_amount
from owlbank.slots.types import Decl, Source
from owlbank.slots.types.base import Parsed, ReadBack, TypeCtx, TypeDefaults

__all__ = ["CurrencyType"]

_CONSTRAINT_KEYS = ("min", "max", "currency")
_CURRENCIES = frozenset({"USD"})
_VALUE_RE = re.compile(r"-?\d+(\.\d{1,2})?")
_KEYPAD_RE = re.compile(r"(\d+(?:\*\d{2})?)#?")
_CENT = Decimal("0.01")

#: Unit words for :meth:`CurrencyType.spoken`, singular and plural, per language family.
_UNITS: dict[str, tuple[tuple[str, str], tuple[str, str], str]] = {
    "en": (("dollar", "dollars"), ("cent", "cents"), "and"),
    "es": (("dólar", "dólares"), ("centavo", "centavos"), "con"),
}


def _to_decimal(value: object) -> Decimal | None:
    """``value`` as a finite decimal, or ``None``. A malformed bound reads as no bound, as the
    run-time validator always has; :meth:`CurrencyType.check_constraints` is what rejects it."""
    try:
        d = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


def _bound(value: object) -> Decimal | None:
    """A constraint bound: a number or a decimal string, never a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    return _to_decimal(value)


class CurrencyType(TypeDefaults):
    """A US dollar amount, canonical as a two-place decimal string."""

    name: ClassVar[str] = "currency"
    registers_exact_value: ClassVar[bool] = True
    span_masked: ClassVar[bool] = False
    has_options: ClassVar[bool] = False
    constraint_keys: ClassVar[tuple[str, ...]] = _CONSTRAINT_KEYS
    case_categories: ClassVar[frozenset[str]] = frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot",
        "intent_switch", "should_not_accept",
    })

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """``min`` and ``max`` are numbers or decimal strings with ``min <= max``; ``currency`` is
        ``USD``. Any other key is an error."""
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k not in _CONSTRAINT_KEYS]
        bounds: dict[str, Decimal] = {}
        for key in ("min", "max"):
            if key not in c:
                continue
            got = _bound(c[key])
            if got is None:
                problems.append(f"{key} must be a number or a decimal string, got {c[key]!r}")
            else:
                bounds[key] = got
        if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]:
            problems.append("min must not be greater than max")
        if "currency" in c:
            cur = c["currency"]
            if not isinstance(cur, str) or cur.strip().upper() not in _CURRENCIES:
                problems.append(f"currency must be one of {sorted(_CURRENCIES)}, got {cur!r}")
        return problems

    def _canonical(self, value: object, d: Decl, *, bounded: bool = True) -> str | None:
        s = str(value).strip()
        if not _VALUE_RE.fullmatch(s):
            return None
        amount = _to_decimal(s)
        if amount is None or amount < 0:
            return None
        if not bounded:
            return f"{amount.quantize(_CENT)}"
        c = d.constraints
        lo = _to_decimal(c["min"]) if "min" in c else None
        hi = _to_decimal(c["max"]) if "max" in c else None
        if (lo is not None and amount < lo) or (hi is not None and amount > hi):
            return None
        return f"{amount.quantize(_CENT)}"

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        """A canonical amount within the slot's bounds."""
        return self._canonical(value, d) == value

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """``value`` as a two-place decimal string within the bounds, or ``None``."""
        return self._canonical(value, d)

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The whole utterance read as an amount (a few carrier words allowed). Only a ``USD``
        slot parses speech, since the currency words are dollars and cents."""
        value = self._read(text, d, ctx, bounded=True)
        return None if value is None else Parsed(value)

    def _read(self, text: str, d: Decl, ctx: TypeCtx, *, bounded: bool) -> str | None:
        if str(d.constraints.get("currency", "USD")).upper() not in _CURRENCIES:
            return None
        normalized = normalize(text, ctx.lang)
        if not normalized:
            return None
        amount = parse_amount(normalized, ctx.lang)
        return None if amount is None else self._canonical(f"{amount}", d, bounded=bounded)

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """Whole dollars, then optionally ``*`` and exactly two cent digits; one trailing ``#``."""
        m = _KEYPAD_RE.fullmatch((digits or "").strip())
        if m is None:
            return None
        value = self._canonical(m.group(1).replace("*", "."), d)
        return None if value is None else Parsed(value)

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """The model's amount, canonical, if one contiguous span of the caller's words, a whole
        phrase, parses to exactly it (:func:`~owlbank.slots.grounding.span_held`); else ``None``."""
        value = self._canonical(model_value, d)
        if value is None:
            return None
        return span_held(value, utterance, ctx.lang,
                         lambda span: self._read(span, d, ctx, bounded=False), "currency")

    def canonical_clause(self) -> str:
        return "a decimal like 250.00 for a currency amount"

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """Dollars and cents with numerals ("250 dollars and 50 cents", "250 dólares con 50
        centavos"); TTS reads the numerals in the call's language. A value that isn't a decimal
        is returned as written."""
        return _spoken(value, lang)

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """An inferred amount read back in its spoken form; never a sensitive one."""
        return None if sensitive else ReadBack(_spoken(value, ctx.lang))

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """The canonical value and its spoken form, which needs no call context."""
        if not value:
            return ()
        return tuple(dict.fromkeys((value, _spoken(value, lang))))


def _spoken(value: str, lang: str) -> str:
    amount = _to_decimal(value)
    if amount is None or amount < 0:
        return value
    cents_total = int(amount.quantize(_CENT) * 100)
    dollars, cents = divmod(cents_total, 100)
    (major_one, major_many), (minor_one, minor_many), joiner = _UNITS[lang_family(lang)]
    major = f"{dollars} {major_one if dollars == 1 else major_many}"
    minor = f"{cents} {minor_one if cents == 1 else minor_many}"
    if dollars and cents:
        return f"{major} {joiner} {minor}"
    return minor if cents else major
