"""The ``phone`` slot type: a ten-digit North American phone number.

It reads digits as :mod:`owlbank.slots.types.digits` does, with the North American rules on top:

* a leading 1 is a country code, dropped only before ten digits whose first is 2-9;
* ten digits starting with 0 or 1 are never a value (no area code starts with either);
* a number run after the one that gives the value ("212 555 1234 no 1235") may be a correction,
  so there is no value and the resolver decides;
* a leading or trailing interjection "oh" falls off a run, as for every digit slot;
* a resolver value is grounded as for digits, and the first of several whole runs may also leave
  off a leading country-code 1 (``phone`` of :func:`owlbank.slots.grounding.digits_held`).

An early finish on a partial result waits ``settle_ms`` before claiming, so a caller correcting
themselves after a pause is caught; 0 claims at once. The wait is the deployment's
``OWLBANK_PHONE_SETTLE_MS``, read by whoever builds the type (:func:`settle_ms_from`), since a type
does no I/O.

Contract: the length is always ten, whatever the declaration says; the declaration may repeat it
as ``length: 10`` and declares nothing else. Pure: no I/O, no clock, no logging.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from owlbank.slots.types import Decl
from owlbank.slots.types.digits import Digits

__all__ = ["DEFAULT_SETTLE_MS", "MAX_SETTLE_MS", "PHONE_LENGTH", "SETTLE_ENV", "Phone", "settle_ms_from"]

#: Digits in a North American number without its country code.
PHONE_LENGTH = 10

#: The deployment setting for the settle wait, its default and its ceiling (the wait, the claim and
#: its call update stay well inside the front door's 10 s timeout).
SETTLE_ENV = "OWLBANK_PHONE_SETTLE_MS"
DEFAULT_SETTLE_MS = 0
MAX_SETTLE_MS = 3000

_CONSTRAINTS: Mapping[str, Any] = MappingProxyType({"length": PHONE_LENGTH})

#: The resolver's sentence on the country code, the middle of the digits paragraph.
_PHONE_SENTENCE = "A phone number's leading country code one is not one of its ten digits."


def settle_ms_from(raw: str | None) -> int:
    """The settle wait from the raw ``OWLBANK_PHONE_SETTLE_MS`` value: absent or empty is the
    default. Anything but an integer from 0 to :data:`MAX_SETTLE_MS` raises ``ValueError`` naming
    the setting and never echoing the value."""
    text = (raw or "").strip()
    if not text:
        return DEFAULT_SETTLE_MS
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{SETTLE_ENV} must be an integer from 0 to {MAX_SETTLE_MS}") from None
    if not 0 <= value <= MAX_SETTLE_MS:
        raise ValueError(f"{SETTLE_ENV} must be an integer from 0 to {MAX_SETTLE_MS}")
    return value


class Phone(Digits):
    """A ten-digit North American number, read with the country-code and area-code rules."""

    name: ClassVar[str] = "phone"
    constraint_keys: ClassVar[tuple[str, ...]] = ("length",)
    _phone: ClassVar[bool] = True

    def __init__(self, settle_ms: int = DEFAULT_SETTLE_MS) -> None:
        if isinstance(settle_ms, bool) or not isinstance(settle_ms, int) \
                or not 0 <= settle_ms <= MAX_SETTLE_MS:
            raise ValueError(f"settle_ms must be an integer from 0 to {MAX_SETTLE_MS}")
        self.settle_ms = settle_ms

    def _constraints(self, d: Decl) -> Mapping[str, Any]:
        return _CONSTRAINTS

    def _settle_ms(self) -> int:
        return self.settle_ms

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """Only ``length: 10`` may be declared; the length is fixed."""
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k not in self.constraint_keys]
        if "length" in c:
            v = c["length"]
            if isinstance(v, bool) or not isinstance(v, int) or v != PHONE_LENGTH:
                problems.append(f"length of a phone number is {PHONE_LENGTH}")
        return problems

    def guidance(self) -> str:
        """The resolver's sentence on a leading country code."""
        return _PHONE_SENTENCE

    def canonical_clause(self) -> str:
        """Nothing beyond the digits clause, which already covers a phone value's form."""
        return ""
