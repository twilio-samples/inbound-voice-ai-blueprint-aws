"""The worked example of the solution guide's "Adding a slot type": an ``alphanumeric`` slot type.

It reads a code of letters and digits, such as a booking reference: letters are said with a
spelling word ("A as in apple"), digits as numerals or digit words. Canonical values are upper-case
ASCII letters and digits of the declared exact ``length``.

This is a test fixture. It is not in :data:`owlbank.slots.types.registry.REGISTRY` and no shipped
slot uses it; ``tests/unit/test_alphanumeric_example.py`` runs the conformance suite against it
and checks both facts. Adding it for real is the two steps the guide lists: this module under
``src/owlbank/slots/types/`` and one line in the registry.

Contract (the type interface's): pure, no I/O, no clock, no logging; no prompt text or keys.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from datetime import date
from typing import Any, ClassVar

from owlbank.slots.types import Decl, Source
from owlbank.slots.types.base import Early, GatherSpec, Parsed, ReadBack, TypeCtx, TypeDefaults

__all__ = ["AlphanumericType"]

_DIGIT_WORDS: dict[str, tuple[str, ...]] = {
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "es": ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"),
}
_SPELLING_WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
                   "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
                   "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu")
_WORD_TO_DIGIT = {w: str(i) for words in _DIGIT_WORDS.values() for i, w in enumerate(words)}

#: One element of a code: a letter with its spelling word ("a as in apple", "a como en avion"), a
#: single digit, or a digit word. The spelling word must start with the letter, so "b as in apple"
#: is no element and a misheard spelling is never guessed at.
_ELEMENT = re.compile(
    r"\b(?:(?P<letter>[a-z])\s+(?:as\s+in|como\s+en)\s+(?P<word>[a-z]\w*)|(?P<digit>\d)"
    r"|(?P<dword>" + "|".join(sorted(_WORD_TO_DIGIT, key=len, reverse=True)) + r"))\b",
    re.IGNORECASE,
)
_VALUE = re.compile(r"[A-Z0-9]+")


class AlphanumericType(TypeDefaults):
    """A code of ``length`` upper-case letters and digits (declaration constraint ``length``)."""

    name: ClassVar[str] = "alphanumeric"
    span_masked: ClassVar[bool] = True
    case_categories: ClassVar[frozenset[str]] = frozenset({"exact"})
    constraint_keys: ClassVar[tuple[str, ...]] = ("length",)
    prompt_value_names: ClassVar[frozenset[str]] = frozenset({"length"})

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k != "length"]
        if "length" in c:
            n = c["length"]
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                problems.append("length must be a positive whole number")
        elif not problems:
            problems.append("length is required")
        return problems

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        length = d.constraints.get("length")
        return (isinstance(length, int) and len(value) == length and value.isascii()
                and _VALUE.fullmatch(value) is not None)

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        cleaned = re.sub(r"[\s-]", "", value).upper()
        return cleaned if self.validate(cleaned, d, ctx) else None

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        nfc = unicodedata.normalize("NFC", text)
        chars: list[str] = []
        first = last = -1
        for m in _ELEMENT.finditer(nfc):
            if m["letter"] is not None:
                if m["word"][0].lower() != m["letter"].lower():
                    continue
                chars.append(m["letter"].upper())
            elif m["digit"] is not None:
                chars.append(m["digit"])
            else:
                chars.append(_WORD_TO_DIGIT[m["dword"].lower()])
            first = m.start() if first < 0 else first
            last = m.end()
        value = "".join(chars)
        if not self.validate(value, d, ctx):
            return None
        return Parsed(value, span=(first, last))

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        return Parsed(digits) if self.validate(digits, d, ctx) else None

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        parsed = self.parse_speech(partial, d, ctx)
        return Early(parsed.value) if parsed else None

    def gather(self, d: Decl) -> GatherSpec:
        return GatherSpec(end_of_input_s=d.end_of_input_s)

    def guidance(self) -> str:
        return ("Codes of letters and digits: a letter is said with a spelling word (A as in apple); "
                "return the code as upper-case letters and digits in the order said. Code checks "
                "the length and that every character was said.")

    def canonical_clause(self) -> str:
        return "upper-case letters and digits only for an alphanumeric slot"

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        words = _DIGIT_WORDS["es" if lang.lower().startswith("es") else "en"]
        joiner = "como en" if lang.lower().startswith("es") else "as in"
        return ", ".join(f"{c} {joiner} {_SPELLING_WORDS[ord(c) - 65]}" if c.isalpha() else words[int(c)]
                         for c in value)

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        return None if sensitive else ReadBack(self.spoken(value, ctx.lang, ctx))

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        ctx = TypeCtx(lang=lang, today=date.min)
        return (value, self.spoken(value, lang, ctx))

    def template_values(self, d: Decl, ctx: TypeCtx) -> Mapping[str, str]:
        return {"length": str(d.constraints.get("length", ""))}
