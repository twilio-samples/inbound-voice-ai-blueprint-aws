"""The ``yes_no`` slot type, and the one rule that reads a yes or no out of a resolution.

The type answers a yes/no question (a tool confirmation) from the keypad (1 yes, 2 no) or from
words: an utterance made only of affirmation phrases (or only of denial phrases) and neutral words
resolves without the resolver; anything else is the resolver's to read. Canonical values are
``"yes"`` and ``"no"``.

:func:`interpret` is the single reading of a yes or no from a :class:`Resolution`, for a yes/no
slot's follow-up questions and for questions that name an option: a ``none`` never selects, a
``reply`` wins, else a bare ``yes``/``no`` value that isn't one of the slot's own option values.
Only keypad and word-list answers are deterministic; a model's yes is never treated as one.

Contract: pure, no I/O; imports nothing from the Lambdas, the bridge, the admin API or
``owlbank.policy``. A yes or no is a common word, so the value is never registered with the
exact-value scrubber; a sensitive answer is masked by the matched phrase's span.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

# The word lists and their reading are shared with the other parses; they live in ``normalize``.
from owlbank.slots.normalize import (
    NO_WORDS,
    YES_NO_NEUTRAL,
    YES_WORDS,
    YesNoValue,
    normalize,
    normalize_located,
    says_yes_no,
    yes_no_speech,
    yes_no_where,
)
from owlbank.slots.types import DETERMINISTIC_SOURCES, Decl, Resolution, Source
from owlbank.slots.types.base import GatherSpec, Parsed, TypeCtx, TypeDefaults

__all__ = ["DETERMINISTIC_SOURCES", "NO_WORDS", "TYPE", "YES_NO_DTMF", "YES_NO_NEUTRAL", "YES_WORDS",
           "YesNo", "YesNoType", "YesNoValue", "interpret", "says_yes_no", "yes_no_speech",
           "yes_no_where"]

#: The keypad menu of every yes/no question.
YES_NO_DTMF: Mapping[str, YesNoValue] = {"1": "yes", "2": "no"}


@dataclass(frozen=True, slots=True)
class YesNo:
    """A yes/no reading of one answer: ``value`` (``None`` when the answer gives none) and whether
    deterministic code read it from the caller's keys or words."""

    value: YesNoValue | None
    deterministic: bool = False


def interpret(res: Resolution, known_options: Sequence[str]) -> YesNo:
    """The yes or no ``res`` gives to a yes/no question.

    * A ``none`` never selects, whatever its reply (fail closed).
    * A ``reply`` is the answer, deterministic as the engine marked it (keypad 1/2 or the word
      lists).
    * Otherwise an ``exact`` or ``inferred`` value of exactly ``"yes"`` or ``"no"`` that isn't one
      of ``known_options`` (an option may be named "yes") is the answer, deterministic only for an
      ``exact`` from a deterministic source.
    * Anything else gives no answer."""
    if res.match == "none":
        return YesNo(None)
    if res.reply is not None:
        return YesNo(res.reply, res.reply_deterministic)
    if res.match in ("exact", "inferred") and res.value in ("yes", "no") and res.value not in known_options:
        det = res.match == "exact" and res.source in DETERMINISTIC_SOURCES
        return YesNo("yes" if res.value == "yes" else "no", det)
    return YesNo(None)


class YesNoType(TypeDefaults):
    """A yes or no. No constraints; never registered with the exact-value scrubber; masked by
    span."""

    name: ClassVar[str] = "yes_no"
    has_options: ClassVar[bool] = True
    registers_exact_value: ClassVar[bool] = False
    span_masked: ClassVar[bool] = True
    case_categories: ClassVar[frozenset[str]] = frozenset({
        "clean", "messy", "self_corrected", "off_script", "correction_of_earlier_slot",
        "intent_switch", "should_not_accept"})

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The word-list reading, located: ``span`` covers the phrase in the NFC speech, neutral
        words at its edges left out. ``span`` is ``None`` when the words can't be located."""
        if not text:
            return None
        norm = normalize(text, ctx.lang)
        value, rng = yes_no_where(norm, ctx.lang)
        if value is None or rng is None:
            return None
        located = normalize_located(unicodedata.normalize("NFC", text), ctx.lang)
        lo, hi = rng
        if located is None or hi <= lo:
            return Parsed(value)
        return Parsed(value, span=(located[lo].start, located[hi - 1].end), value_runs=())

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """1 is yes and 2 is no; a trailing ``#`` is ignored."""
        value = YES_NO_DTMF.get((digits or "").strip().rstrip("#"))
        return Parsed(value) if value is not None else None

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        return value in ("yes", "no")

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """Case and surrounding space are ignored ("Yes " is ``"yes"``), from any source."""
        if not isinstance(value, str):
            return None
        low = value.strip().lower()
        return low if low in ("yes", "no") else None

    def gather(self, d: Decl) -> GatherSpec:
        """Yes/no answers are short phrases ("Yeah, that's correct"), so they use the confirmation
        speech timeout, which is shorter than the one for other spoken answers (2 s against 3 s by
        default). ``end_of_input_s`` from the declaration overrides it when set."""
        return GatherSpec(timeout_class="confirm", end_of_input_s=d.end_of_input_s)

    def canonical_clause(self) -> str:
        return "yes or no for a yes_no slot"

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """A model's yes or no needs only the canonical form: it can't be checked against the
        words without the word lists the resolver exists to go beyond. Whether a model yes may
        select is :func:`interpret`'s and the dialog's decision."""
        return self.canon(model_value, "model", d, ctx)

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """Nothing: "yes" and "no" would scrub ordinary text, so the value is never registered."""
        return ()


TYPE = YesNoType()
