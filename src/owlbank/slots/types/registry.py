"""The registry of slot types, keyed by type name.

Contract: every slot type a policy may name is one entry here, written out explicitly so the set
of types is visible in one place and adding a type is one module plus one line. Lookups by name go
through :data:`REGISTRY`; nothing else keeps its own list of type names. The mapping is read-only.

The phone type's settle wait is a deployment setting (``OWLBANK_PHONE_SETTLE_MS``), read once here
when the registry is built, since a type does no I/O. A malformed value raises at import, so a
misconfigured deployment fails at cold start rather than on a call.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType

from owlbank.slots.types import choice, yes_no
from owlbank.slots.types.base import SlotType
from owlbank.slots.types.currency import CurrencyType
from owlbank.slots.types.date import DateType
from owlbank.slots.types.digits import Digits
from owlbank.slots.types.number import NumberType
from owlbank.slots.types.phone import SETTLE_ENV, Phone, settle_ms_from

__all__ = ["REGISTRY", "SLOT_TYPES", "build"]


def build(*types: SlotType) -> Mapping[str, SlotType]:
    """A read-only registry of ``types`` keyed by each type's ``name``, in the order given (the
    resolver's guidance follows it). Rejects an empty or repeated name."""
    out: dict[str, SlotType] = {}
    for t in types:
        if not t.name:
            raise ValueError(f"{type(t).__name__} has no name")
        if t.name in out:
            raise ValueError(f"slot type {t.name!r} registered twice")
        out[t.name] = t
    return MappingProxyType(out)


REGISTRY: Mapping[str, SlotType] = build(
    Digits(),
    Phone(settle_ms_from(os.environ.get(SETTLE_ENV))),
    yes_no.TYPE,
    choice.TYPE,
    CurrencyType(),
    NumberType(),
    DateType(),
)

#: Every registered type name, in registry order.
SLOT_TYPES: tuple[str, ...] = tuple(REGISTRY)
