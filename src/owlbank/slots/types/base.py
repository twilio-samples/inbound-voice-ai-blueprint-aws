"""The interface every slot type implements, and the small values it exchanges.

A slot type (digits, phone, yes/no, choice, currency, number, date) owns every rule that differs
by type: speech and keypad parsing, validation, its constraints, early finish on a partial result,
Gather settings, its part of the resolver's guidance and payload, grounding of a model value,
read-back, masking of a sensitive value and the template values a prompt may use. Code outside the type
modules asks the registered type (:mod:`owlbank.slots.types.registry`) instead of branching on a
type name.

Contract:

* A type owns no prompt text and no prompt keys; prompts belong to slot uses in the catalog.
* Every member is pure: no I/O, no clock (``TypeCtx.today`` carries the date), no logging. The
  same arguments always give the same answer, so a type is testable on its own and safe on the
  partial-result path.
* A type module imports nothing from ``lambdas``, ``tac_bridge``, ``admin_api`` or
  ``owlbank.policy`` (``tests/unit/test_import_boundaries.py``).
* Every optional behaviour has a documented default in :class:`TypeDefaults`; a type overrides
  only what it supports. The defaults fail closed: no deterministic parse, no early finish, no
  read-back, and a mask that hides the whole utterance when it can't locate the value.

The reusable conformance checks for one type are in ``tests/property/slot_type_conformance.py``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

from owlbank.slots.normalize import number_runs
from owlbank.slots.types import Decl, OptionView, Source

__all__ = ["Early", "GatherSpec", "Mask", "Parsed", "ReadBack", "SlotType", "Source", "TimeoutClass",
           "TypeCtx", "TypeDefaults"]

#: Which deployment timeout a Gather uses when the slot sets no ``endOfInputS``: the keypad factor
#: timeout, the ordinary speech timeout, or the shorter one for yes/no confirmations.
TimeoutClass = Literal["factor", "speech", "confirm"]

#: The languages number runs are read in, the same pair the sensitive-text placeholder uses, so a
#: run index means the same thing in a parse and in its mask.
_RUN_LANGS: tuple[str, ...] = ("en", "es")


@dataclass(frozen=True, slots=True)
class GatherSpec:
    """The Gather settings a type asks for. ``hints`` become the speech hints; ``num_digits`` ends
    keypad input after that many keys (only for an exact length); ``end_of_input_s``, when set,
    gives both ``speechTimeout`` and ``timeout`` in whole seconds and overrides ``timeout_class``."""

    hints: tuple[str, ...] = ()
    num_digits: int | None = None
    timeout_class: TimeoutClass = "speech"
    end_of_input_s: int | None = None

    def __post_init__(self) -> None:
        if self.num_digits is not None and (isinstance(self.num_digits, bool) or self.num_digits < 1):
            raise ValueError("num_digits must be a positive integer")
        if self.end_of_input_s is not None and (isinstance(self.end_of_input_s, bool)
                                                or self.end_of_input_s < 1):
            raise ValueError("end_of_input_s must be a positive whole number of seconds")
        if self.timeout_class not in ("factor", "speech", "confirm"):
            raise ValueError(f"unknown timeout class {self.timeout_class!r}")


@dataclass(frozen=True, slots=True)
class Parsed:
    """A deterministic parse: the canonical ``value`` and where the caller said it.

    ``span`` is ``(start, end)`` of the matched phrase in the NFC speech. ``value_runs`` are indices
    into ``number_runs(NFC(speech), ("en", "es"))`` of the number runs that supplied the value,
    which is how a digit answer is located. Either is ``None`` when the parse can't say, or for a
    keypad parse; the mask then fails closed."""

    value: str
    span: tuple[int, int] | None = None
    value_runs: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class Early:
    """A partial speech result that is already a complete answer. ``settle_ms`` is how long to wait
    for the recognizer before finishing (0: finish now), as the phone type waits for a number that
    may still grow."""

    value: str
    settle_ms: int = 0

    def __post_init__(self) -> None:
        if self.settle_ms < 0:
            raise ValueError("settle_ms must be >= 0")


@dataclass(frozen=True, slots=True)
class ReadBack:
    """How to read an inferred value back for confirmation: ``spoken`` is the value in words for the
    use's confirmation prompt. A type returns no read-back for a sensitive value."""

    spoken: str


@dataclass(frozen=True, slots=True)
class Mask:
    """Which part of an utterance carries a sensitive answer.

    ``spans`` are ``(start, end)`` intervals in the NFC speech; ``value_runs`` are number-run indices
    as in :class:`Parsed`; ``whole`` replaces the entire utterance, the fail-closed choice when the
    value can't be located."""

    spans: tuple[tuple[int, int], ...] = ()
    value_runs: tuple[int, ...] | None = None
    whole: bool = False

    def apply(self, text: str, token: str) -> str:
        """The NFC ``text`` with every span and every listed number run replaced by ``token``
        (overlapping or touching intervals merged), or ``token`` alone when ``whole``. Runs out of
        range are ignored and spans are clamped to the text."""
        if self.whole:
            return token
        nfc = unicodedata.normalize("NFC", text)
        cut = [(max(0, s), min(len(nfc), e)) for s, e in self.spans]
        if self.value_runs:
            runs = number_runs(nfc, _RUN_LANGS)
            cut.extend((runs[i].start, runs[i].end) for i in self.value_runs if 0 <= i < len(runs))
        merged: list[list[int]] = []
        for start, end in sorted(cut):
            if start >= end:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        out, pos = [], 0
        for start, end in merged:
            out.append(nfc[pos:start])
            out.append(token)
            pos = end
        out.append(nfc[pos:])
        return "".join(out)


@dataclass(frozen=True, slots=True)
class TypeCtx:
    """What a type may know about the call beyond the declaration.

    ``lang`` is the call's language (``en-US``, ``es-US``); ``today`` the call's date, so date
    rules need no clock. ``label`` is the slot's spoken label and ``other_labels`` those of the
    other collected slots (a phrase naming another slot is not this slot's answer). ``labels`` maps
    catalog keys to text in ``lang``. ``options`` are the caller's choice options, ``known_options``
    every known option, and ``listed`` the option values in the order the question just read them
    (for ordinals)."""

    lang: str
    today: date
    label: str | None = None
    other_labels: tuple[str, ...] = ()
    labels: Mapping[str, str] = field(default_factory=dict)
    options: tuple[OptionView, ...] = ()
    known_options: tuple[OptionView, ...] = ()
    listed: tuple[str, ...] = ()


@runtime_checkable
class SlotType(Protocol):
    """One slot type. Registered once in :data:`owlbank.slots.types.registry.REGISTRY`.

    Capability flags:

    * ``has_options``: the slot's values are a declared option list (choice, yes/no).
    * ``declares_options``: a slot of this type lists its own options in its declaration (choice;
      yes/no's two options are fixed), so it carries spoken names and aliases per option, may be
      given ``generative`` mode, and its option texts are catalog prompts. Implies ``has_options``.
    * ``registers_exact_value``: a collected value is registered with the exact-value log
      scrubber. False where the value is a common word ("yes", an option name) that would scrub
      ordinary text.
    * ``span_masked``: a sensitive answer is masked by the matched phrase's span rather than by
      number runs.
    * ``masks_unparsed_whole``: a sensitive answer no parse read (no value, no span) is masked as
      the whole utterance, because the words that carry it aren't number runs alone.
    * ``case_categories``: the resolver-suite case categories that apply to this type; the suite
      requires cases in each configured language for every one.
    * ``prompt_value_names``: the ``{values}`` a re-ask prompt for a slot of this type may use
      besides ``label`` (digits: ``length``; choice: ``options``), as :meth:`template_values`
      fills them in.
    * ``constraint_keys``: the constraint names a declaration of this type may use, in display
      order, for the admin API's type list; :meth:`check_constraints` rejects any other key.
    """

    name: ClassVar[str]
    has_options: ClassVar[bool]
    declares_options: ClassVar[bool]
    registers_exact_value: ClassVar[bool]
    span_masked: ClassVar[bool]
    masks_unparsed_whole: ClassVar[bool]
    case_categories: ClassVar[frozenset[str]]
    prompt_value_names: ClassVar[frozenset[str]]
    constraint_keys: ClassVar[tuple[str, ...]]

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """Problems with a declaration's constraints, one readable message each; empty when valid."""
        ...

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The deterministic speech parse, or ``None`` when the words give no value of this type."""
        ...

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """The keypad parse of ``digits`` (without the ``#``), or ``None``."""
        ...

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        """Whether a canonical ``value`` satisfies the type and the declaration's constraints."""
        ...

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """``value`` from ``source`` in canonical form, or ``None`` when it isn't valid."""
        ...

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        """A partial result that is already the complete answer, or ``None``. A claimed value must
        equal what :meth:`parse_speech` returns for the same text."""
        ...

    def gather(self, d: Decl) -> GatherSpec:
        """The Gather settings for asking this slot."""
        ...

    def guidance(self) -> str:
        """The type's paragraph in the resolver's system text. Static: no caller value."""
        ...

    def canonical_clause(self) -> str:
        """The type's part of the resolver's canonical-form sentence. Static."""
        ...

    def kind_clauses(self) -> Mapping[str, str]:
        """Extra text for resolver kind entries, keyed by kind. Static."""
        ...

    def payload(self, d: Decl, ctx: TypeCtx) -> Mapping[str, Any]:
        """Type-specific fields of the per-call resolver request (no collected value)."""
        ...

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """The resolver's value accepted in canonical form only if the utterance supports it."""
        ...

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """``value`` as words in ``lang``, for read-backs and acknowledgements."""
        ...

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """How to read an inferred value back, or ``None`` when it isn't read back. Always ``None``
        when ``sensitive``."""
        ...

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """Every exact string the log scrubber must hide for ``value`` in ``lang``, its spoken form
        included."""
        ...

    def mask(self, value: str, parsed: Parsed) -> Mask:
        """Which part of the answering utterance carries ``value``."""
        ...

    def template_values(self, d: Decl, ctx: TypeCtx) -> Mapping[str, str]:
        """Values a prompt for this slot may fill in (for example the expected length)."""
        ...


class TypeDefaults:
    """Defaults for the optional members of :class:`SlotType`. A type module subclasses this and
    sets ``name`` and ``validate``; everything else is optional.

    Each default fails closed: unknown constraints are rejected, there is no deterministic parse
    (the resolver alone answers), no early finish, no read-back, and a value is masked by its
    located span or runs, or else by the whole utterance."""

    name: ClassVar[str]
    has_options: ClassVar[bool] = False
    declares_options: ClassVar[bool] = False
    registers_exact_value: ClassVar[bool] = True
    span_masked: ClassVar[bool] = False
    masks_unparsed_whole: ClassVar[bool] = False
    case_categories: ClassVar[frozenset[str]] = frozenset()
    prompt_value_names: ClassVar[frozenset[str]] = frozenset()
    constraint_keys: ClassVar[tuple[str, ...]] = ()

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """Default: the type takes no constraints, so every key is an error."""
        return [f"unknown constraint {k!r}" for k in sorted(c)]

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """Default: no deterministic speech parse."""
        return None

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """Default: the keypad gives no value."""
        return None

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        """Required: a type that doesn't override this accepts nothing."""
        return False

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """Default: the value is already canonical; accepted when it validates."""
        return value if self.validate(value, d, ctx) else None

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        """Default: never finish early."""
        return None

    def gather(self, d: Decl) -> GatherSpec:
        """Default: no hints, no digit count, the speech timeout; ``end_of_input_s`` from the
        declaration when it sets one."""
        return GatherSpec(end_of_input_s=d.end_of_input_s)

    def guidance(self) -> str:
        """Default: no paragraph."""
        return ""

    def canonical_clause(self) -> str:
        """Default: nothing added to the canonical-form sentence."""
        return ""

    def kind_clauses(self) -> Mapping[str, str]:
        """Default: no extra kind text."""
        return {}

    def payload(self, d: Decl, ctx: TypeCtx) -> Mapping[str, Any]:
        """Default: no type-specific request fields."""
        return {}

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """Default: the model's value is accepted only when the deterministic parse of the
        utterance gives the same canonical value."""
        value = self.canon(model_value, "model", d, ctx)
        parsed = self.parse_speech(utterance, d, ctx)
        return value if value is not None and parsed is not None and parsed.value == value else None

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """Default: the value as written."""
        return value

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """Default: never read back."""
        return None

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """Default: the value itself. A type whose spoken form differs from the value overrides this
        to add it, since :meth:`spoken` may need a call context the scrubber doesn't have."""
        return (value,) if value else ()

    def mask(self, value: str, parsed: Parsed) -> Mask:
        """Default: the parse's span and runs; the whole utterance when it located neither."""
        if parsed.span is None and parsed.value_runs is None:
            return Mask(whole=True)
        return Mask(spans=(parsed.span,) if parsed.span is not None else (), value_runs=parsed.value_runs)

    def template_values(self, d: Decl, ctx: TypeCtx) -> Mapping[str, str]:
        """Default: no template values."""
        return {}
