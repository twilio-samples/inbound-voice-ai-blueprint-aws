"""Early finish on a partial speech result, for the front door's partial-result handler.

Each function looks the declaration's slot type up in :data:`~owlbank.slots.types.registry.REGISTRY`
and asks that type; no parsing rule lives here. The answer is ``(outcome, value)``: ``("complete",
value)`` when the partial is already the whole answer, ``("ambiguous", None)`` when it holds two
digit values of the slot's length, otherwise ``("incomplete", None)``. A complete value is always
the one the final deterministic parse of the same words gives. Pure; callers never log the value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from .types import Decl, OptionView
from .types.base import TypeCtx
from .types.choice import ChoiceType
from .types.digits import Digits, EarlyOutcome
from .types.registry import REGISTRY

__all__ = ["early_choice", "early_digits", "early_phone"]

_INCOMPLETE: tuple[EarlyOutcome, str | None] = ("incomplete", None)


def _early_digits(t: object, slot: Decl, speech: str | None, lang: str, label: str | None,
                  other_labels: Sequence[str], today: date | None) -> tuple[str, str | None]:
    if not isinstance(t, Digits) or not speech:
        return _INCOMPLETE
    ctx = TypeCtx(lang=lang, today=today or date.today(), label=label, other_labels=tuple(other_labels))
    return t.early_outcome(speech, slot, ctx)


def early_digits(slot: Decl, speech: str | None, lang: str, *, label: str | None = None,
                 other_labels: Sequence[str] = (), today: date | None = None
                 ) -> tuple[str, str | None]:
    """Whether a partial result is already the complete answer of a digit slot of one exact length,
    read by the slot's registered type. ``other_labels``: the labels of the other collected slots;
    a partial naming one never finishes early. Any other slot type is ``incomplete``."""
    return _early_digits(REGISTRY.get(slot.slot_type), slot, speech, lang, label, other_labels, today)


def early_phone(slot: Decl, speech: str | None, lang: str, *, label: str | None = None,
                other_labels: Sequence[str] = (), today: date | None = None
                ) -> tuple[str, str | None]:
    """:func:`early_digits` with the phone type's reading: complete only as ten digits whose first
    is 2-9, or eleven with a leading 1 read as the ten after it, and never with another number
    after the value ("212 555 1234 no 1235")."""
    return _early_digits(REGISTRY["phone"], slot, speech, lang, label, other_labels, today)


def early_choice(decl: Decl, text: str | None, lang: str, *, options: Sequence[OptionView],
                 listed: Sequence[str], labels: Mapping[str, str], other_labels: Sequence[str] = (),
                 known: Sequence[OptionView] | None = None, today: date | None = None
                 ) -> tuple[str, str | None]:
    """Whether a partial result already names exactly one of the caller's ``options`` of a choice
    slot, by spoken name, alias or (when ``listed``, the order the question read them in, is
    non-empty) ordinal. ``known`` are the options the final parse matches names against (default
    ``options``): a name shared with an option the caller doesn't hold never finishes early.
    ``labels`` maps catalog keys to text; the slot's own label words are trimmed like carriers."""
    t = REGISTRY.get(decl.slot_type)
    if not isinstance(t, ChoiceType) or not text:
        return _INCOMPLETE
    ctx = TypeCtx(lang=lang, today=today or date.today(), label=labels.get(decl.label_key or ""),
                  other_labels=tuple(other_labels), labels=dict(labels), options=tuple(options),
                  known_options=tuple(options if known is None else known), listed=tuple(listed))
    claim = t.early(text, decl, ctx)
    return ("complete", claim.value) if claim is not None else _INCOMPLETE
