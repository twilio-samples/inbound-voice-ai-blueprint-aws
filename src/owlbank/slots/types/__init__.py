"""Slot declarations and resolution results.

A deterministic flow step only *declares* a slot; :func:`owlbank.slots.engine.resolve`
does all recognition. These types are plain frozen dataclasses so they can be
logged, compared and built from JSON flow definitions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from owlbank.slot_policy import SlotUse

#: Where a resolution came from: the keypad, the deterministic speech
#: parse (a spoken option name is ``speech``, an alias ``alias``, an ordinal reference to the
#: options just listed ``ordinal``), a universal command, the resolver, a digit answer cut
#: short, or nothing.
Source = Literal["dtmf", "speech", "alias", "ordinal", "command", "model", "short_digits", "none"]
SOURCES: tuple[str, ...] = ("dtmf", "speech", "alias", "ordinal", "command", "model",
                            "short_digits", "none")

#: Sources whose answer is the caller's own words or keys, read by deterministic code. Only an
#: answer from one of these may count as a deterministic yes, and a value from any other source
#: (the resolver) gets the stricter checks of :meth:`~owlbank.slots.types.base.SlotType.canon`.
DETERMINISTIC_SOURCES: frozenset[str] = frozenset({"dtmf", "speech", "alias", "ordinal", "command"})


def _registered(slot_type: object) -> bool:
    """Whether ``slot_type`` names a registered slot type. The registry is imported on use, since
    its type modules import this module."""
    from owlbank.slots.types.registry import REGISTRY

    return isinstance(slot_type, str) and slot_type in REGISTRY


def declares_options(slot_type: str) -> bool:
    """Whether a slot of the registered ``slot_type`` lists its own options (a choice), so a
    collected one carries them. Imported on use, as for :func:`_registered`."""
    from owlbank.slots.types.registry import REGISTRY

    return REGISTRY[slot_type].declares_options

# ------------------------------------------------------------- slot modes

Match = Literal["exact", "inferred", "ambiguous", "none", "correction", "intent_switch",
                "repeat", "escalate", "cancel", "decline"]
MATCHES: tuple[str, ...] = ("exact", "inferred", "ambiguous", "none", "correction",
                            "intent_switch", "repeat", "escalate", "cancel", "decline")

ModelOutcome = Literal["not_called", "ok", "timeout", "error", "refusal", "malformed", "ungrounded"]
MODEL_OUTCOMES: tuple[str, ...] = ("not_called", "ok", "timeout", "error", "refusal", "malformed",
                                   "ungrounded")

PendingKind = Literal["confirm_digits", "confirm_value", "confirm_option", "disambiguate",
                      "not_available_one", "not_available_many", "correction_reask"]
PENDING_KINDS: tuple[str, ...] = ("confirm_digits", "confirm_value", "confirm_option", "disambiguate",
                                  "not_available_one", "not_available_many", "correction_reask")

Scope = Literal["current", "earlier"]
SCOPES: tuple[str, ...] = ("current", "earlier")

#: Why a resolver value did or didn't ground (:func:`owlbank.slots.grounding.ground_with_reason`):
#: it grounded; a digit answer's digits weren't held by the caller's number runs; the value isn't
#: one of the slot's options; a currency, number or date value isn't a whole phrase of the caller's
#: words; the value isn't of the slot's type or is outside its constraints; or a correction names no
#: slot that can be corrected. A code, never a value, so it may go in a structural trace.
GroundReason = Literal["ok", "digit_not_said", "option_unknown", "not_in_utterance", "type_invalid",
                       "target_ineligible"]
GROUND_REASONS: tuple[str, ...] = ("ok", "digit_not_said", "option_unknown", "not_in_utterance",
                                   "type_invalid", "target_ineligible")


@dataclass(frozen=True, slots=True)
class Decl:
    """What a prompt step asks for.

    ``slot_type`` is a key of :data:`owlbank.slots.types.registry.REGISTRY`, and the registered
    type reads ``constraints``:

    * ``digits``: ``length`` or ``minLength``/``maxLength``.
    * ``phone``: none; the length is always ten, and ``length: 10`` may repeat it.
    * ``yes_no``: none.
    * ``choice``: ``options``: list of ``{"value", "labelKey"}`` (``label_key`` also
      accepted), optional ``"dtmf"`` key per option (default: 1-based position).
    * ``currency``: ``min``, ``max`` (numbers or decimal strings), ``currency`` (``USD``).
    * ``number``: ``min``, ``max`` (non-negative integers).
    * ``date``: ``min``, ``max`` (ISO dates).

    ``end_of_input_s``, when set, is how many whole seconds of silence end the caller's answer,
    spoken or keyed; unset, the deployment's timeouts apply.
    """

    slot_type: str
    constraints: Mapping[str, Any] = field(default_factory=dict)
    label_key: str | None = None
    max_retries: int = 1
    end_of_input_s: int | None = None

    def __post_init__(self) -> None:
        if not _registered(self.slot_type):
            raise ValueError(f"unknown slot type {self.slot_type!r}")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        eoi = self.end_of_input_s
        if eoi is not None and (isinstance(eoi, bool) or not isinstance(eoi, int) or eoi < 1):
            raise ValueError("end_of_input_s must be a positive whole number of seconds")

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Decl:
        """Build from the handover's camelCase declaration. A ``sensitive`` key is not read:
        whether a slot is sensitive is a slot setting (:class:`owlbank.slot_policy.SlotSettings`,
        model-assisted slots)."""
        return cls(
            slot_type=data["slotType"],
            constraints=dict(data.get("constraints") or {}),
            label_key=data.get("labelKey"),
            max_retries=int(data.get("maxRetries", 1)),
        )

    def options(self) -> list[dict[str, str]]:
        """``choice`` options normalized to ``{"value", "label_key", "dtmf"}``."""
        out: list[dict[str, str]] = []
        for i, opt in enumerate(self.constraints.get("options") or [], start=1):
            out.append(
                {
                    "value": str(opt["value"]),
                    "label_key": str(opt.get("label_key") or opt.get("labelKey") or ""),
                    "dtmf": str(opt.get("dtmf") or i),
                }
            )
        return out


# --------------------------------------------------------------------------- resolution


@dataclass(frozen=True, slots=True)
class OptionView:
    """One known choice option as the call sees it: its value, its spoken name and its aliases,
    all in the call's language, and its own keypad key (``None`` when it is picked by position)."""

    value: str
    name: str
    aliases: tuple[str, ...] = ()
    dtmf: str | None = None


@dataclass(frozen=True, slots=True)
class CollectedSlot:
    """A slot already collected in this flow (``current``) or an earlier one (``earlier``).
    Never its value.

    A choice slot also carries its options (value, spoken name, aliases in the call's language)
    and the caller's options among them (the card in the confirm flow: the cards on file), so
    a correction of it can name a valid option. Which option was chosen is never here."""

    name: str
    slot_type: str
    label: str                       # catalog text in the call's language
    scope: Scope
    verified: bool                   # sent to the auth service
    options: tuple[OptionView, ...] = ()     # choice only: every known option
    caller_options: tuple[str, ...] = ()     # choice only: the caller's, a subset of options

    def __post_init__(self) -> None:
        if not _registered(self.slot_type):
            raise ValueError(f"unknown slot type {self.slot_type!r}")
        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}")
        if not isinstance(self.options, tuple) or not isinstance(self.caller_options, tuple):
            raise ValueError("options and caller_options must be tuples")
        if not declares_options(self.slot_type) and (self.options or self.caller_options):
            raise ValueError("only a slot whose type declares options carries them")
        if any(not isinstance(o, OptionView) for o in self.options):
            raise ValueError("options must be OptionView")
        values = {o.value for o in self.options}
        if len(values) != len(self.options):
            raise ValueError("option values must be distinct")
        if any(v not in values for v in self.caller_options):
            raise ValueError("caller_options must be option values")
        if len(set(self.caller_options)) != len(self.caller_options):
            raise ValueError("caller_options must be distinct")


@dataclass(frozen=True, slots=True)
class Pending:
    """A follow-up question the caller is answering."""

    kind: PendingKind
    slot: str
    option: str | None = None                 # the option the question names
    candidates: tuple[str, ...] = ()
    sealed_value: str | None = None           # confirm_digits, confirm_value: the value, sealed
    #: The option values in the order the question just read them (for ordinals); empty
    #: when the question listed nothing.
    listed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in PENDING_KINDS:
            raise ValueError(f"unknown pending kind {self.kind!r}")
        if not isinstance(self.listed, tuple):
            raise ValueError("listed must be a tuple")
        if any(not isinstance(v, str) or not v for v in self.listed):
            raise ValueError("listed values must be non-empty strings")
        if len(set(self.listed)) != len(self.listed):
            raise ValueError("listed values must be distinct")


#: The example answer that means the reply gives no value for the slot.
NO_ANSWER = "none"


@dataclass(frozen=True, slots=True)
class ResolverExample:
    """One worked example for the resolver: a reply and the value it gives (canonical), or
    :data:`NO_ANSWER`; ``kind`` names the reading when it is not a value (one of
    ``resolver_texts.EXAMPLE_KINDS``), and then the answer is :data:`NO_ANSWER`. Examples show how to read a reply; they are never the caller's words."""

    said: str
    answer: str
    kind: str | None = None

    def to_doc(self) -> dict[str, str]:
        doc = {"said": self.said, "answer": self.answer}
        if self.kind is not None:
            doc["kind"] = self.kind
        return doc


@dataclass(frozen=True, slots=True)
class ResolverTexts:
    """The resolver's catalog text for one call's language: the language notes
    (``resolver.language_notes``) and the default examples per slot type
    (``resolver.examples.<type>``). Both reach the model in the request, never in the system
    text, so the system text is the same in every language."""

    language_notes: str = ""
    type_examples: Mapping[str, tuple[ResolverExample, ...]] = field(default_factory=dict)


NO_RESOLVER_TEXTS = ResolverTexts()


@dataclass(frozen=True, slots=True)
class ResolveContext:
    """What :func:`resolve` knows beyond the slot and the input."""

    question_text: str                        # as the caller heard it
    labels: Mapping[str, str]
    commands: Mapping[str, Sequence[str]]
    known_options: tuple[OptionView, ...]     # value, spoken name, aliases in lang
    caller_options: tuple[str, ...]           # subset (cards on file); = known when no subset
    collected: tuple[CollectedSlot, ...]
    pending: Pending | None
    budget_ms: int
    resolver_texts: ResolverTexts = NO_RESOLVER_TEXTS
    #: The slot use being asked: its hint and examples, when set, replace the slot's.
    use: SlotUse | None = None


@dataclass(frozen=True, slots=True)
class Resolution:
    """The outcome of resolving one answer. Grounding and validation have already run:
    ``value`` is canonical, and ``candidates`` are caller options."""

    match: Match
    source: Source
    value: str | None = None                  # exact / inferred / correction (canonical, validated)
    candidates: tuple[str, ...] = ()          # ambiguous: >= 2 caller options
    target: str | None = None                 # correction: collected slot name
    reply: Literal["yes", "no"] | None = None # answer to a yes/no question that names an option
    reply_deterministic: bool = False         # keypad or lists
    model: ModelOutcome = "not_called"
    say: str | None = None                    # generative only, unchecked here
    utterance_for_ai: str | None = None       # sensitive slot: [<slot name>] placeholder
    redacted_spans: tuple[tuple[int, int], ...] = ()   # character spans of the speech replaced
    # Telemetry, not outcome: two resolutions of the same answer are equal whatever their timings,
    # so neither field takes part in comparison or hashing.
    #: Structural troubleshooting fields only (numbers, hashes, codes), never words or values.
    trace: Mapping[str, Any] = field(default_factory=dict, compare=False)
    #: Unredacted request and reply, present only when debug content was asked for. Only the
    #: troubleshooting trace writer may read it.
    debug: Mapping[str, Any] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.match not in MATCHES:
            raise ValueError(f"unknown match {self.match!r}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")
        if self.model not in MODEL_OUTCOMES:
            raise ValueError(f"unknown model outcome {self.model!r}")
        if self.reply is not None and self.reply not in ("yes", "no"):
            raise ValueError(f"unknown reply {self.reply!r}")
