"""One slot answer, decided: resolve, ground, decide, in one pure call.

:func:`collect` takes the caller's answer (:class:`Answer`), what the front door holds about the
flow (:class:`FlowSnapshot`: names, flags and counts, never a collected value) and what it renders or
reads (:class:`CollectView`: the question as the caller heard it, labels, option names, the policy),
and returns a :class:`Step`: the action, the state change (:class:`StateDelta`) and the log fields
(:class:`SlotLogFields`). The front door seals, stores, logs and speaks; nothing here touches KMS,
the store or the clock.

The contract it keeps:

- **Sensitive resolution first.** A sensitive value the caller said in this turn (the answered slot's,
  or a correction target's) is returned in :attr:`StateDelta.remember`, so the front door registers it
  for the exact-value scrub before it writes any log line.
- **No collected value in, none out.** The snapshot holds names and flags only; the one value it may
  carry is a pending follow-up's (a read-back), which the front door unseals because the caller is
  answering it. The log fields hold identifiers, kinds and counts, never the caller's words, the
  model's text or a value. Their ``trace`` part (the ``slot_trace`` line) is structural too: names,
  codes, counts, durations and hashes.
- **The resolver only where the mode allows.** A ``deterministic`` slot, or a keypad-only one, is
  resolved with no resolver, so no model is called.
- **A tool runs only on a deterministic yes.** In the confirm flow :class:`Execute` comes only from
  the dialog's yes to the read-back that the single yes/no rule
  (:func:`~owlbank.slots.types.yes_no.interpret`) also reads as deterministic (the keypad or the
  word lists); a model's yes never runs the tool.
- **Corrections only for eligible slots.** A correction is applied only to a slot collected in this
  flow, held by the front door, owned by the flow and with no API call since it was collected
  (:func:`correctable`); anything else asks the slot being answered again and stores nothing.
- **An early finish only with the final answer's value.** :func:`collect_partial` claims a partial
  result only when it is already the whole answer, and only with the value the final deterministic
  parse of the same words gives; the front door marks, waits and claims.
- **The Gather from the type.** :func:`gather_spec` gives the type's Gather settings (digit count,
  timeout class, ``endOfInputS``) with the speech hints filled in; the front door maps the timeout
  class to its deployment timeouts.

The front door imports slot code only from here: the data types it stores and renders, the
generated-wording check it speaks through and the flow-start helpers are re-exported (``__all__``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Literal

from owlbank import obs
from owlbank.sensitive import placeholder_text
from owlbank.slot_policy import Mode, SlotSettings, SlotUse, gather_input, is_mode

from . import generative, grounding
from .dialog import (
    FOLLOW_UP_NO_MATCH,
    Accept,
    Action,
    ApplyCorrection,
    Command,
    ConfirmOption,
    Disambiguate,
    GiveUp,
    IntentSwitch,
    NotAvailable,
    ReadBack,
    Reask,
    Turn,
    decide,
    reask_kind,
)
from .engine import make_context, resolve, slot_options
from .modes import freeze, restrict, slot_flows
from .normalize import lang_family, normalize
from .resolver import Resolver, ResolverOutput, ResolverRequest
from .resolver_texts import catalog_texts, choice_option_values
from .types import (
    NO_RESOLVER_TEXTS,
    CollectedSlot,
    OptionView,
    Pending,
    Resolution,
    ResolveContext,
    ResolverTexts,
)
from .types.base import Early, GatherSpec, TypeCtx
from .types.choice import ChoiceType
from .types.digits import Digits
from .types.phone import Phone
from .types.registry import REGISTRY
from .types.yes_no import interpret

log = logging.getLogger(__name__)

#: ``slot_resolution.asked`` per pending kind.
_ASKED = {"confirm_digits": "confirm_digits", "confirm_value": "confirm_value",
          "confirm_option": "confirm_option",
          "disambiguate": "disambiguate", "not_available_one": "not_available",
          "not_available_many": "not_available"}

#: A mode decision for a slot the flow didn't freeze: it runs ``deterministic`` (fail closed).
_UNFROZEN: Mapping[str, Any] = {"configured": "deterministic", "source": "invalid",
                                "ceiling": "deterministic", "effective": "deterministic",
                                "capped": None}


# ------------------------------------------------------------------------------ inputs


@dataclass(frozen=True, slots=True)
class Answer:
    """The caller's answer as the Gather returned it. ``finished_on_key``: ``#`` ended the keypad
    input. ``early_value``: an option value the front door claimed on a partial result (the early
    finish), already checked against the claim it sealed."""

    digits: str | None
    speech: str | None
    partial: bool = False
    confidence: float | None = None
    lang: str = "en-US"
    finished_on_key: bool = False
    early_value: str | None = None


@dataclass(frozen=True, slots=True)
class CollectedRef:
    """A slot collected on the call, without its value: decisions never read one. ``scope`` is
    ``current`` for this flow, else ``earlier``; ``at_api_call`` the flow's API-call count when it was
    first collected in it (``None``: unknown, never fresh); ``verified`` that it was sent to the auth
    service; ``held`` that its value waits, sealed, in the flow."""

    name: str
    slot_type: str
    scope: Literal["current", "earlier"]
    at_api_call: int | None
    verified: bool
    held: bool

    def fresh(self, api_calls: int) -> bool:
        """Collected in this flow with no API call in it since."""
        return self.scope == "current" and self.at_api_call == api_calls


@dataclass(frozen=True, slots=True)
class FlowSnapshot:
    """What the front door holds about the flow, for one answer. ``flow`` is the session's flow kind
    (``login``, ``stepup``, ``confirm``), ``slot`` the slot asked and ``use`` its use ID
    (:func:`use_id`). ``pending`` is the stored follow-up question with its value unsealed, as stored:
    whether it still applies is decided here (:func:`effective_pending`). ``modes`` are the decisions
    frozen at flow start. ``listed`` is the order the last question with nothing pending read a slot's
    options in, per slot (read once). ``caller_options`` are the caller's own options of a choice slot
    (the card in the confirm flow); a slot missing from it offers every option."""

    flow: str
    slot: str
    use: str
    collected: tuple[CollectedRef, ...] = ()
    api_calls: int = 0
    tries: Mapping[str, int] = field(default_factory=dict)
    earlier_strikes: int = 0
    pending: Pending | None = None
    owned: frozenset[str] = frozenset()
    caller_options: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    repeats: int = 0
    modes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    listed: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    tool: str | None = None


@dataclass(frozen=True, slots=True)
class SlotPolicyView:
    """The policy as one answer needs it: every slot's settings, the running mode ceiling, whether
    spoken factors are accepted, the repeats allowed before a repeat counts as unclear, and the
    resolver's budget. ``uses`` holds the slot uses by id (``<flow>.<slot>``, ``confirm.<tool>``)."""

    settings: Mapping[str, SlotSettings]
    ceiling: Mode
    accept_spoken_factors: bool
    max_repeats: int
    uses: Mapping[str, SlotUse] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CollectView:
    """Read-only inputs the front door renders: the question as the caller heard it, catalog texts by
    key (labels and option labels), each choice slot's options in the call's language, the command
    words, the call's date, the resolver budget and the resolver's catalog text in the call's
    language (its language notes and each type's examples). ``debug`` asks for the resolver's
    request and reply in the trace."""

    question_text: str
    labels: Mapping[str, str]
    option_views: Mapping[str, tuple[OptionView, ...]]
    command_words: Mapping[str, Sequence[str]]
    today: date
    budget_ms: int
    policy: SlotPolicyView
    debug: bool = False
    resolver_texts: ResolverTexts = NO_RESOLVER_TEXTS


# ----------------------------------------------------------------------------- outputs


@dataclass(frozen=True, slots=True)
class KeypadReminder:
    """A spoken answer to a keypad-only slot: the caller is reminded to use the keypad. Nothing of
    the dialog changes."""

    slot: str


@dataclass(frozen=True, slots=True)
class Repeat:
    """The caller asked to hear the question again (no try used): the pending follow-up about
    ``slot`` again, or, when there is none or it can't be said again, ``slot``'s own question."""

    slot: str


#: Why a confirmed tool doesn't run: the caller said no, cancelled (or went off script with no
#: words to hand over), or ran out of tries or repeats.
CancelReason = Literal["no", "cancel", "no_answer"]


@dataclass(frozen=True, slots=True)
class Execute:
    """A yes to the read-back that the single yes/no rule (:func:`~owlbank.slots.types.yes_no.interpret`)
    reads as deterministic: the confirmed tool runs once."""


@dataclass(frozen=True, slots=True)
class Cancel:
    """The confirm flow ends and the tool doesn't run, for ``reason``."""

    reason: CancelReason


@dataclass(frozen=True, slots=True)
class ConfirmInterrupted:
    """The caller went off script during the confirm flow: the AI gets ``utterance`` (masked) and
    the tool doesn't run."""

    utterance: str


@dataclass(frozen=True, slots=True)
class Resume:
    """The read-back again, with no re-ask before it: the interrupted confirmation resuming, or a
    repeat of it."""


StepAction = (Action | KeypadReminder | Repeat | Execute | Cancel | ConfirmInterrupted | Resume)


@dataclass(frozen=True, slots=True)
class DialogDelta:
    """The next dialog state: tries per slot (never below the stored ones), the pending follow-up
    (its value for the front door to seal), the earlier-flow strikes, and the repeat count
    (``None``: unchanged)."""

    tries: Mapping[str, int]
    pending: Pending | None
    earlier_strikes: int
    repeats: int | None = None


@dataclass(frozen=True, slots=True)
class StateDelta:
    """What the front door changes. ``remember``: sensitive values said in this turn, by slot name,
    to register for the exact-value scrub before any log line. ``dialog``: the next dialog state, or
    ``None`` when it stays as it is."""

    remember: tuple[tuple[str, str], ...] = ()
    dialog: DialogDelta | None = None


@dataclass(frozen=True, slots=True)
class SlotLogFields:
    """The ``factor_answer`` and ``slot_resolution`` fields of one answer: names, modes, the match,
    the source and the model's outcome, the input's shape and the try count. Never the caller's words,
    the model's text or a value."""

    flow: str | None
    use: str
    slot: str
    configured_mode: Any
    effective_mode: Mode
    mode_source: Any
    ceiling: Mode
    capped: Any
    match: str
    source: str
    model: str | None
    input_source: str
    digit_count: int
    speech_present: bool
    result_kind: str
    tries: int
    asked: str
    answer: str
    short_digits: bool = False
    generative_budget: bool = False
    #: The troubleshooting trace (:func:`trace_of`): every field is written to the ``slot_trace`` line.
    trace: Mapping[str, Any] = field(default_factory=dict)

    def modes(self) -> dict[str, Any]:
        return {"configured_mode": self.configured_mode, "effective_mode": self.effective_mode,
                "mode_source": self.mode_source, "ceiling": self.ceiling, "capped": self.capped}

    def answer_fields(self) -> dict[str, Any]:
        """The ``factor_answer`` line's fields (the front door adds the call, timings and, where
        allowed, the value and the redacted speech)."""
        out: dict[str, Any] = {"flow": self.flow, "match": self.match, "source": self.source,
                               "model": self.model, **self.modes(), "factor": self.slot,
                               "input_source": self.input_source, "digit_count": self.digit_count,
                               "speech_present": self.speech_present,
                               "result_kind": self.result_kind, "tries": self.tries}
        if self.short_digits:
            out["short_digits"] = True   # cut short; asked again without the resolver
        return out

    def event_fields(self) -> dict[str, Any]:
        """The ``slot_resolution`` journal event's fields (the front door adds the value of a
        non-sensitive slot)."""
        return {"type": "slot_resolution", "flow": self.flow, "slot": self.slot, **self.modes(),
                "match": self.match, "source": self.source, "model": self.model,
                "asked": self.asked, "answer": self.answer, "correction": False,
                "correction_of": None, "tries": self.tries}

    def trace_fields(self) -> dict[str, Any]:
        """The ``slot_trace`` line's fields: the answer's names and every :attr:`trace` field (the
        front door adds the call)."""
        return {"flow": self.flow, "use": self.use, "slot": self.slot,
                "effective_mode": self.effective_mode, **self.trace}


@dataclass(frozen=True, slots=True)
class Step:
    """One answer decided. ``resolution`` is the grounded answer (its ``utterance_for_ai`` already
    masked for the agent and the speech log) and ``output`` the resolver's reply when it was called,
    for the generative wording of an option question; ``mode`` is the answered slot's mode for this
    answer (a slot that may not be generative was resolved as ``assisted`` all the same)."""

    action: StepAction
    delta: StateDelta
    log: SlotLogFields
    resolution: Resolution
    mode: Mode
    output: ResolverOutput | None = None


@dataclass(frozen=True, slots=True)
class Resolved:
    """An answer resolved for one slot (:func:`resolve_answer`)."""

    resolution: Resolution
    context: ResolveContext
    collected: tuple[CollectedSlot, ...]
    output: ResolverOutput | None
    remember: tuple[tuple[str, str], ...]
    budget_fallback: bool


# ---------------------------------------------------------------------- flow helpers


def use_id(flow: str, slot: str, *, keyed: bool = False) -> str:
    """The name of the slot use being asked: ``<flow>.<slot>``; the keyed-in phone of a login is
    ``keyed_login.<slot>``. What the policy holds is found by :func:`resolve_use`."""
    return f"keyed_login.{slot}" if keyed and flow == "login" else f"{flow}.{slot}"


def use_candidates(flow: str, slot: str, tool: str | None = None) -> tuple[str, ...]:
    """The use ids ``slot`` may be asked through in ``flow``, in the order they are tried:
    ``<flow>.<slot>``, for a login also ``keyed_login.<slot>`` (the keyed-in number), and for a
    confirmation ``confirm.<tool>`` (the tool's yes/no)."""
    ids = [f"{flow}.{slot}"]
    if flow == "login":
        ids.append(f"keyed_login.{slot}")
    if tool:
        ids.append(f"{flow}.{tool}")
    return tuple(ids)


def resolve_use(uses: Mapping[str, SlotUse], flow: str, slot: str, tool: str | None = None) -> str | None:
    """The id of the use the policy holds for ``slot`` in ``flow`` (``tool``: the confirmed tool), or
    ``None`` when it holds none: the use is read from the policy, never built from a type or a
    slot name alone."""
    for cand in use_candidates(flow, slot, tool):
        use = uses.get(cand)
        if use is not None and use.slot == slot:
            return cand
    return None


def mode_of(modes: Mapping[str, Any], name: str, ceiling: Mode) -> tuple[Mode, Mapping[str, Any]]:
    """The mode for this answer: the decision frozen at flow start (``modes``) restricted by the
    running ceiling. A slot the flow didn't freeze (it can't be asked in this flow) runs
    ``deterministic`` (fail closed)."""
    doc = modes.get(name)
    if not (isinstance(doc, Mapping) and is_mode(doc.get("effective"))):
        obs.emit(log, logging.WARNING, "slot_mode_not_frozen", slot=name, decision="deterministic")
        doc = _UNFROZEN
    return restrict(doc["effective"], ceiling), doc


def no_decrease(old: Mapping[str, int], new: Mapping[str, int]) -> dict[str, int]:
    """The next tries: ``new``'s counts, never below ``old``'s (no try is ever given back)."""
    out = {k: int(v) for k, v in old.items()}
    for k, v in new.items():
        out[k] = max(out.get(k, 0), int(v))
    return out


def lists_options(slot: SlotSettings) -> bool:
    """A choice slot with policy options: its questions name them and its answers may be ordinals."""
    return isinstance(REGISTRY[slot.decl.slot_type], ChoiceType) and bool(slot.options)


def may_generate(slot: SlotSettings) -> bool:
    """Generative wording only on a non-sensitive choice slot (the frozen mode already says so;
    checked again with the running policy, fail closed)."""
    return isinstance(REGISTRY[slot.decl.slot_type], ChoiceType) and not slot.sensitive


def asked_by(action: object) -> str:
    """``slot_resolution.asked`` for the question an action asks next."""
    if isinstance(action, ReadBack):
        return action.kind
    if isinstance(action, ConfirmOption):
        return "confirm_option"
    if isinstance(action, Disambiguate):
        return "disambiguate"
    if isinstance(action, NotAvailable):
        return "not_available"
    return "none"


def collected_slots(refs: Sequence[CollectedRef], api_calls: int, view: CollectView,
                    caller_options: Mapping[str, tuple[str, ...]]) -> tuple[CollectedSlot, ...]:
    """The collected slots as the resolver and the dialog see them: names, types, labels, scope and
    options, never a value. A current slot with an API call since it was collected is given as
    ``verified``, so a correction of it is handled as for a finished flow's slot. A choice slot
    carries its options and the caller's among them, never the option chosen."""
    settings = view.policy.settings
    out: list[CollectedSlot] = []
    for ref in refs:
        s = settings.get(ref.name)
        if s is None:
            continue
        key = s.decl.label_key
        label = view.labels.get(key, ref.name) if key else ref.name
        locked = ref.scope == "current" and not ref.fresh(api_calls)
        options: tuple[OptionView, ...] = ()
        caller: tuple[str, ...] = ()
        if lists_options(s):
            options = view.option_views.get(s.name, ())
            mine = caller_options.get(s.name)
            caller = tuple(v.value for v in options if mine is None or v.value in mine)
        out.append(CollectedSlot(name=ref.name, slot_type=s.decl.slot_type, label=label,
                                 scope=ref.scope, verified=ref.verified or locked,
                                 options=options, caller_options=caller))
    return tuple(out)


def effective_pending(snap: FlowSnapshot, settings: Mapping[str, SlotSettings]) -> Pending | None:
    """The stored follow-up question if it still applies to this answer. One about another slot (a
    correction's re-ask or follow-up) applies only while that slot is still correctable in this flow
    (collected now, not verified, no API call since); anything else is dropped and the slot asked is
    answered (fail safe). A ``correction_reask`` names another slot by construction."""
    p = snap.pending
    if p is None:
        return None
    if p.slot != snap.slot:
        ref = next((c for c in snap.collected if c.name == p.slot), None)
        ok = (ref is not None and ref.scope == "current" and not ref.verified
              and ref.fresh(snap.api_calls) and p.slot in settings)
        return p if ok else None
    if p.kind == "correction_reask":
        return None
    return p


def confirm_pending(snap: FlowSnapshot, settings: Mapping[str, SlotSettings]) -> Pending | None:
    """The follow-up an answer of the confirm flow replies to: :func:`effective_pending`, and only
    one about a slot the flow may change (the card); any other is dropped (fail safe)."""
    p = effective_pending(snap, settings)
    return p if p is not None and p.slot in snap.owned else None


def correctable(snap: FlowSnapshot, settings: Mapping[str, SlotSettings], name: str
                ) -> SlotSettings | None:
    """``name``'s settings if a correction may still change it: collected in this flow, not sent to
    the auth service, no API call in the flow since, owned by the flow and held by the front door
    (the one place its value waits, sealed). ``None`` otherwise (fail safe: nothing is stored)."""
    ref = next((c for c in snap.collected if c.name == name), None)
    if (ref is None or ref.scope != "current" or ref.verified or not ref.fresh(snap.api_calls)
            or name not in snap.owned or not ref.held):
        return None
    return settings.get(name)


def hide_interrupted(res: Resolution, *, asked: SlotSettings, answered: SlotSettings) -> Resolution:
    """``res`` with its ``utterance_for_ai`` also placeholdered for ``asked`` when the caller is
    answering another slot (a correction's re-ask or follow-up) while a sensitive slot is asked. The
    engine builds the text for the slot it resolves, so a non-sensitive re-ask keeps the caller's words
    as transcribed; but the interrupted sensitive slot is still being asked, its value isn't known yet
    (no exact-value scrub), and the caller may well say it ("yes my last four are 1234"). Every number
    run that could hold it is replaced, single digits too, whatever the resolver labelled the turn
    (fail closed): this text is what the speech log, the agent and its call log get. A turn that
    answers ``asked`` itself is unchanged."""
    if not asked.sensitive or answered.name == asked.name or res.utterance_for_ai is None:
        return res
    return replace(res, utterance_for_ai=placeholder_text(res.utterance_for_ai, asked, None,
                                                          every_run=True))


def named_options(res: Resolution, coll: Sequence[CollectedSlot], answer: Answer) -> frozenset[str]:
    """The collected choice slots whose option ``res.value`` the caller named in this answer (its
    spoken name or an alias in the words): a choice correction of any other slot is confirmed
    before it is applied."""
    if res.value is None or not answer.speech:
        return frozenset()
    norm = normalize(answer.speech, answer.lang)
    return frozenset(c.name for c in coll if any(
        o.value == res.value and grounding.named_in(norm, o, answer.lang) for o in c.options))


def card_named(card: SlotSettings, res: Resolution, speech: str | None, lang: str,
               coll: Sequence[CollectedSlot], views: tuple[OptionView, ...]) -> Resolution:
    """A choice value the model proposes as a correction: kept only if the caller named it (its
    spoken name or an alias in the words), checked against the target's options as the resolver saw
    them (the collected slot's ``options``, else ``views``); otherwise its value is dropped, so the
    dialog re-asks and nothing is selected."""
    if res.value is None or res.source != "model":
        return res
    row = next((c for c in coll if c.name == card.name and c.options), None)
    known = row.options if row is not None else views
    view = next((v for v in known if v.value == res.value), None)
    if view is not None and speech and grounding.named_in(normalize(speech, lang), view, lang):
        return res
    return replace(res, value=None)


def spoken_value(slot: SlotSettings, value: str, lang: str, today: date,
                 options: tuple[OptionView, ...] = ()) -> str:
    """``value`` in the spoken form of ``slot``'s type: digits one by one, an amount or a date in
    words, an option's name (from ``options``)."""
    ctx = TypeCtx(lang=lang, today=today, known_options=options)
    return REGISTRY[slot.decl.slot_type].spoken(value, lang, ctx)


def read_back(slot: SlotSettings, value: str, lang: str, today: date) -> str | None:
    """The type's read-back of an inferred ``value``, or ``None`` when it isn't read back (always for
    a sensitive slot)."""
    ctx = TypeCtx(lang=lang, today=today)
    rb = REGISTRY[slot.decl.slot_type].readback(value, slot.decl, ctx, sensitive=slot.sensitive)
    return rb.spoken if rb is not None else None


# --------------------------------------------------------------------------- resolve


class _Tap:
    """The resolver for one answer: keeps its output, so the generative wording (``say``,
    ``say_lang``) reaches the front door (the engine's resolution doesn't carry it). Exactly one call
    per answer; nothing is called again on a fallback."""

    def __init__(self, inner: Resolver) -> None:
        self._inner = inner
        self.output: ResolverOutput | None = None

    def resolve(self, req: ResolverRequest, *, budget_ms: int, generative: bool,
                flow: str | None = None, debug: bool = False) -> ResolverOutput:
        out = self._inner.resolve(req, budget_ms=budget_ms, generative=generative, flow=flow,
                                  debug=debug)
        self.output = out
        return out


def use_of(snap: FlowSnapshot, view: CollectView, slot: SlotSettings) -> SlotUse | None:
    """The slot use ``slot`` is asked through in this flow, from the policy (``None``: it holds
    none)."""
    uses = view.policy.uses
    key = snap.use if slot.name == snap.slot else resolve_use(uses, snap.flow, slot.name, snap.tool)
    return uses.get(key) if key is not None else None


def _context(slot: SlotSettings, view: CollectView, *, pending: Pending | None,
             collected: tuple[CollectedSlot, ...], caller: Sequence[str] | None,
             use: SlotUse | None = None) -> ResolveContext:
    decl = slot.decl
    keys = [k for k in [decl.label_key, *(o["label_key"] for o in decl.options())] if k]
    labels = {k: view.labels[k] for k in keys if k in view.labels}
    return make_context(question_text=view.question_text, labels=labels,
                        commands=view.command_words,
                        known_options=view.option_views.get(slot.name, ()),
                        caller_options=caller, collected=collected, pending=pending,
                        budget_ms=view.budget_ms, resolver_texts=view.resolver_texts, use=use)


def resolve_answer(answer: Answer, snap: FlowSnapshot, view: CollectView, slot: SlotSettings, *,
                   pending: Pending | None, mode: Mode, keypad_only: bool,
                   resolver: Resolver | None, caller: Sequence[str] | None = None) -> Resolved:
    """``answer`` resolved for ``slot``. A slot that may not be generative now is resolved as
    ``assisted`` (fail closed), so the resolver never gets ``generative=True`` for it; a
    ``deterministic`` or keypad-only slot gets no resolver at all. An early finish is the claimed
    option, exact, with no parse or model call. ``caller``: the slot's caller's options (``None``:
    every known option)."""
    settings = view.policy.settings
    coll = collected_slots(snap.collected, snap.api_calls, view, snap.caller_options)
    # The order a question with nothing pending listed the options in.
    listed = (snap.listed.get(slot.name, ())
              if pending is None or pending.kind == "correction_reask" else ())
    if mode == "generative" and not may_generate(slot):
        mode = "assisted"
    ctx = _context(slot, view, pending=pending, collected=coll, caller=caller,
                   use=use_of(snap, view, slot))
    known_settings = {c.name: settings[c.name] for c in coll if c.name in settings}

    def run(c: ResolveContext, m: Mode, r: Resolver | None) -> Resolution:
        return resolve(slot, digits=answer.digits or None, speech=answer.speech or None,
                       confidence=answer.confidence, lang=answer.lang, mode=m, ctx=c, resolver=r,
                       today=view.today, flow=snap.flow or None, slots=known_settings,
                       finished_on_key="#" if answer.finished_on_key else None, debug=view.debug)

    res: Resolution | None = None
    is_choice = isinstance(REGISTRY[slot.decl.slot_type], ChoiceType)
    if answer.early_value is not None:
        # The early redirect: the partial was an exact deterministic match of this option.
        known = {o.value for o in slot.options}
        res = (Resolution(match="exact", source="speech", value=answer.early_value)
               if is_choice and answer.early_value in known
               else Resolution(match="none", source="none"))
    elif listed and is_choice:
        # The ordinal stage needs the listed order; a question with nothing pending has no
        # follow-up to carry it, so the deterministic parse runs once with it (no model). Only an
        # ordinal is taken from it: names, keys and the rest are the normal parse's.
        probe_pending = Pending("not_available_many", slot.name, candidates=listed, listed=listed)
        probe_ctx = _context(slot, view, pending=probe_pending, collected=coll, caller=caller,
                             use=use_of(snap, view, slot))
        probe = run(probe_ctx, "deterministic", None)
        if probe.source == "ordinal" and probe.value is not None:
            res = probe
    out: ResolverOutput | None = None
    if res is None:
        no_model = mode == "deterministic" or keypad_only
        tap = None if no_model or resolver is None else _Tap(resolver)
        res = run(ctx, mode, tap)
        out = tap.output if tap is not None else None
    remember: list[tuple[str, str]] = []
    if res.value is not None and res.match != "correction" and slot.sensitive:
        remember.append((slot.name, res.value))
    if res.match == "correction" and res.value is not None and res.target:
        target = known_settings.get(res.target)
        if target is not None and target.sensitive:
            remember.append((target.name, res.value))
    budget = mode == "generative" and out is not None and out.outcome == "timeout"
    return Resolved(resolution=res, context=ctx, collected=coll, output=out,
                    remember=tuple(remember), budget_fallback=budget)


def turn_of(snap: FlowSnapshot, view: CollectView, slot: SlotSettings, mode: Mode,
            pending: Pending | None, coll: tuple[CollectedSlot, ...], *,
            owned: frozenset[str] | None = None,
            caller_options: Mapping[str, tuple[str, ...]] | None = None,
            named: frozenset[str] = frozenset(), lang: str = "en-US") -> Turn:
    """The dialog state of ``slot`` for :func:`decide`."""
    settings = {c.name: view.policy.settings[c.name] for c in coll
                if c.name in view.policy.settings and c.name != slot.name}
    return Turn(slot=slot, mode=mode, tries=dict(snap.tries), pending=pending, collected=coll,
                earlier_strikes=snap.earlier_strikes,
                owned=snap.owned if owned is None else owned, settings=settings,
                caller_options=dict(caller_options or {}), named=named, lang=lang,
                today=view.today)


def decide_turn(turn: Turn, res: Resolution, ctx: ResolveContext) -> tuple[Action, Turn]:
    """:func:`decide` with the answered slot's known and caller's options from the context."""
    known, caller = slot_options(turn.answered(), ctx, turn.today)
    return decide(turn, res, known=known, caller=caller)


def log_fields(answer: Answer, snap: FlowSnapshot, view: CollectView, slot: SlotSettings,
               res: Resolution, doc: Mapping[str, Any], mode: Mode, *, tries: int,
               pending: Pending | None, action: object, budget: bool = False,
               final: object = None) -> SlotLogFields:
    """The log fields of one answer to ``slot``: shape, names and modes. An early finish is
    ``source: early``. ``final`` is the action the front door runs (default ``action``), for the
    trace."""
    if res.value is not None or res.reply is not None:
        kind = "value"
    elif res.match in ("none", "ambiguous", "inferred", "exact", "correction"):
        kind = "unclear"
    else:
        kind = res.match
    if pending is not None:
        asked, said = _ASKED.get(pending.kind, "none"), res.reply or "none"
    else:
        asked, said = asked_by(action), "none"
    return SlotLogFields(
        flow=snap.flow or None,
        use=snap.use if slot.name == snap.slot else (
            resolve_use(view.policy.uses, snap.flow, slot.name, snap.tool) or use_id(snap.flow, slot.name)),
        slot=slot.name,
        configured_mode=doc.get("configured"), effective_mode=mode,
        mode_source=doc.get("source"), ceiling=view.policy.ceiling, capped=doc.get("capped"),
        match=res.match, source="early" if answer.early_value is not None else res.source,
        model=res.model,
        input_source="dtmf" if res.source == "dtmf" else (
            "speech" if res.source in ("speech", "alias") else "none"),
        digit_count=len((answer.digits or "").strip()),
        speech_present=bool((answer.speech or "").strip()), result_kind=kind, tries=tries,
        asked=asked, answer=said, short_digits=res.source == "short_digits",
        generative_budget=budget,
        trace=trace_of(res, early=answer.early_value is not None,
                       final=action if final is None else final))


#: The deciding stage of an answer, by its source.
_STAGES: Mapping[str, str] = {
    "dtmf": "keypad", "speech": "parse", "alias": "parse", "ordinal": "parse",
    "short_digits": "parse", "command": "command", "model": "resolver", "none": "none"}

#: Every trace field, present on each line (``None`` where it doesn't apply), so a line's shape
#: never depends on the stage; the resolver's telemetry and the engine's grounding fill them.
_TRACE_DEFAULTS: Mapping[str, Any] = {
    "model_kind": None, "candidate_count": None, "value_chars": None, "value_valid": None,
    "grounding": None, "latency_ms": None, "input_tokens": None, "output_tokens": None,
    "cache_read_tokens": None, "cache_write_tokens": None, "system_text_hash": None,
    "hint_set": None, "hint_sha256": None}


def action_name(action: object) -> str | None:
    """An action's class name in snake case (``ApplyCorrection`` is ``apply_correction``), or
    ``None`` without one: a code, never the action's content."""
    if action is None:
        return None
    name = type(action).__name__
    return "".join(f"_{c.lower()}" if c.isupper() and i else c.lower() for i, c in enumerate(name))


def trace_of(res: Resolution, *, early: bool, final: object) -> dict[str, Any]:
    """The troubleshooting trace of one answer: the deciding stage, the match and the model's
    outcome, the correction target's name, the final action, then the engine's
    :attr:`Resolution.trace` (the resolver's telemetry and grounding). A value found before the
    resolver gives its shape here (its length; a parsed value is of the type's form by
    construction). Never a value or the caller's words: only names, codes, counts, durations and
    hashes."""
    out: dict[str, Any] = {
        "stage": "early" if early else _STAGES.get(res.source, "none"),
        "match": res.match, "model": res.model, "correction_target": res.target,
        "action": action_name(final), **_TRACE_DEFAULTS}
    if res.value is not None and res.source != "model":
        out["value_chars"], out["value_valid"] = len(res.value), True
    out.update(res.trace)
    return out


# --------------------------------------------------------------------------- collect


def collect(answer: Answer, snap: FlowSnapshot, view: CollectView, *,
            resolver: Resolver | None) -> Step:
    """One answer, decided: of a factor flow (``login``, ``stepup``, the keyed-in phone), or of the
    confirm flow (the read-back, ``snap.slot`` the confirmation's yes/no slot, or the card question,
    ``snap.slot`` the card the flow owns)."""
    if snap.flow == "confirm":
        if snap.slot in snap.owned:
            return _collect_card(answer, snap, view, resolver=resolver)
        return _collect_confirm(answer, snap, view, resolver=resolver)
    settings = view.policy.settings
    slot = settings[snap.slot]
    pending = effective_pending(snap, settings)
    # The slot the caller is answering: the one asked, or the corrected slot while its re-ask or a
    # follow-up of it is pending. Its mode, input settings and rules apply.
    answered = settings[pending.slot] if pending is not None and pending.slot != slot.name else slot
    mode, doc = mode_of(snap.modes, answered.name, view.policy.ceiling)
    keypad_only = gather_input(answered, view.policy.accept_spoken_factors).keypad_only
    r = resolve_answer(answer, snap, view, answered, pending=pending, mode=mode,
                       keypad_only=keypad_only, resolver=resolver)
    res = hide_interrupted(r.resolution, asked=slot, answered=answered)
    tries = int(snap.tries.get(answered.name, 0))
    if res.value is not None and res.source != "dtmf" and keypad_only and pending is None:
        # A spoken answer to a keypad-only slot is reminded, before the dialog.
        reminder = KeypadReminder(slot.name)
        fields = log_fields(answer, snap, view, slot, res, doc, mode, tries=tries, pending=None,
                            action=None, budget=r.budget_fallback, final=reminder)
        return Step(reminder, StateDelta(remember=r.remember), fields, res, mode, r.output)
    turn = turn_of(snap, view, slot, mode, pending, r.collected, caller_options=snap.caller_options,
                   named=named_options(res, r.collected, answer), lang=answer.lang)
    action, nxt = decide_turn(turn, res, r.context)
    step_action, delta = _follow_through(snap, settings, slot, action, nxt, view.policy.max_repeats)
    fields = log_fields(answer, snap, view, answered, res, doc, mode, tries=tries,
                        pending=pending, action=action, budget=r.budget_fallback, final=step_action)
    return Step(step_action, replace(delta, remember=r.remember), fields, res, mode, r.output)


def _follow_through(snap: FlowSnapshot, settings: Mapping[str, SlotSettings], slot: SlotSettings,
                    action: Action, nxt: Turn, max_repeats: int) -> tuple[StepAction, StateDelta]:
    """The action the front door runs and the next dialog state. Fails safe where ``decide``'s
    action would touch something the flow can't change any more: a value for another slot, a
    question or a correction about a slot no longer correctable, all ask the slot being answered
    again with nothing stored."""
    tries = no_decrease(snap.tries, nxt.tries)
    strikes = nxt.earlier_strikes

    def state(pending: Pending | None, repeats: int | None = None,
              t: Mapping[str, int] | None = None) -> StateDelta:
        return StateDelta(dialog=DialogDelta(tries=tries if t is None else t, pending=pending,
                                             earlier_strikes=strikes, repeats=repeats))

    def resume() -> tuple[StepAction, StateDelta]:
        return Reask(reask_kind(slot.decl.slot_type), slot.name), state(None)

    if isinstance(action, Accept):
        if action.slot != slot.name:   # never a value for another slot
            return Reask(reask_kind(slot.decl.slot_type), slot.name), state(nxt.pending)
        return action, state(None)
    if isinstance(action, (ReadBack, ConfirmOption, Disambiguate, NotAvailable, Reask)) \
            and action.slot != slot.name and correctable(snap, settings, action.slot) is None:
        return resume()
    if isinstance(action, ApplyCorrection):
        if correctable(snap, settings, action.target) is None:
            return resume()
        return action, state(None)
    if isinstance(action, Command) and action.kind == "repeat":
        return _repeat(snap, settings, slot, nxt, tries, strikes, max_repeats)
    return action, state(nxt.pending)


def _repeat(snap: FlowSnapshot, settings: Mapping[str, SlotSettings], slot: SlotSettings,
            nxt: Turn, tries: dict[str, int], strikes: int,
            max_repeats: int) -> tuple[StepAction, StateDelta]:
    """``repeat``: the question again without a try, up to ``max_repeats``; then each one is an
    unclear answer."""
    repeats = snap.repeats + 1
    p = nxt.pending

    def state(pending: Pending | None, t: Mapping[str, int] = tries) -> StateDelta:
        return StateDelta(dialog=DialogDelta(tries=t, pending=pending, earlier_strikes=strikes,
                                             repeats=repeats))

    if repeats > max_repeats:
        n = tries.get(slot.name, 0) + 1
        counted = {**tries, slot.name: n}
        if n > slot.decl.max_retries:
            return GiveUp(slot.name), state(p, counted)
        if p is not None and p.slot != slot.name:
            p = None   # the correction is dropped; the slot asked resumes
        return Reask(reask_kind(slot.decl.slot_type), slot.name), state(p, counted)
    if p is not None and p.slot != slot.name:
        asked = correctable(snap, settings, p.slot)
        if asked is None:
            return Repeat(slot.name), state(None)
        if p.kind == "correction_reask":
            # The corrected slot's re-ask again, no try.
            return Reask(reask_kind(asked.decl.slot_type), asked.name), state(p)
        return Repeat(asked.name), state(p)
    return Repeat(slot.name), state(p)


# ------------------------------------------------------------------- the confirm flow


def _card_of(snap: FlowSnapshot, settings: Mapping[str, SlotSettings]) -> SlotSettings | None:
    """The slot the confirm flow may change (the card), or ``None`` when the policy has none."""
    return next((settings[n] for n in sorted(snap.owned) if n in settings), None)


def _confirms_yes(res: Resolution) -> bool:
    """A yes that may run the tool: read by the single yes/no rule, and deterministic (the keypad
    or the word lists). A model's yes never is."""
    reading = interpret(res, ())
    return reading.value == "yes" and reading.deterministic


def _off_script(action: Action, res: Resolution) -> StepAction | None:
    """Out of tries, cancel, escalate, decline or an intent switch in the confirm flow: the flow
    ends and the tool doesn't run. With the caller's words, an off-script turn goes to the AI; with
    none, it cancels. ``None`` for any other action."""
    if isinstance(action, GiveUp):
        return Cancel("no_answer")
    if isinstance(action, Command) and action.kind == "cancel":
        return Cancel("cancel")
    if isinstance(action, IntentSwitch) or (isinstance(action, Command) and action.kind != "repeat"):
        utterance = res.utterance_for_ai
        return ConfirmInterrupted(utterance) if utterance else Cancel("cancel")
    return None


def _collect_confirm(answer: Answer, snap: FlowSnapshot, view: CollectView, *,
                     resolver: Resolver | None) -> Step:
    """An answer to the read-back, or to a follow-up about the card corrected during it (the card's
    mode, rules and Gather). Only a deterministic yes runs the tool; a no cancels it. A card
    correction the caller named replaces the card and the payment is read back again; a correction
    of anything else the AI proposed (the amount, the from-account) goes back to the AI."""
    settings = view.policy.settings
    slot = settings[snap.slot]          # the confirmation's settings
    card = _card_of(snap, settings)
    cards = snap.caller_options.get(card.name, ()) if card is not None else ()
    pending = confirm_pending(snap, settings)
    answered = settings[pending.slot] if pending is not None else slot
    mode, doc = mode_of(snap.modes, answered.name, view.policy.ceiling)
    keypad_only = gather_input(answered, view.policy.accept_spoken_factors).keypad_only
    r = resolve_answer(answer, snap, view, answered, pending=pending, mode=mode,
                       keypad_only=keypad_only, resolver=resolver,
                       caller=cards if pending is not None else None)
    res = hide_interrupted(r.resolution, asked=slot, answered=answered)
    named: frozenset[str] = frozenset()
    if card is not None and res.match == "correction" and res.target == card.name:
        res = card_named(card, res, answer.speech, answer.lang, r.collected,
                         view.option_views.get(card.name, ()))
        if res.value is not None:
            named = frozenset({card.name})    # the caller named it
    elif card is not None and pending is not None and res.match == "inferred":
        res = replace(res, value=None)        # the card's re-ask: named or keyed only
    tries = int(snap.tries.get(answered.name, 0))

    def step(action: StepAction, dialog: DialogDelta, fields: SlotLogFields) -> Step:
        return Step(action, StateDelta(remember=r.remember, dialog=dialog), fields, res, mode,
                    r.output)

    if pending is None and res.match == "correction" and res.target is None \
            and mode != "deterministic":
        # A change to an argument the AI proposed (no slot this call collected): back to the AI,
        # which proposes again; a new read-back confirms it.
        switch = IntentSwitch("not_owned", utterance=res.utterance_for_ai)
        out: StepAction = (ConfirmInterrupted(res.utterance_for_ai) if res.utterance_for_ai
                           else Cancel("cancel"))
        fields = log_fields(answer, snap, view, slot, res, doc, mode, tries=tries, pending=None,
                            action=switch, budget=r.budget_fallback, final=out)
        return step(out, DialogDelta(tries=dict(snap.tries), pending=None,
                                     earlier_strikes=snap.earlier_strikes), fields)
    turn = turn_of(snap, view, slot, mode, pending, r.collected, owned=snap.owned,
                   caller_options=snap.caller_options, named=named, lang=answer.lang)
    action, nxt = decide_turn(turn, res, r.context)
    out, p, repeats, next_tries = _route_confirm(snap, slot, card, cards, action, nxt, res,
                                                 no_decrease(snap.tries, nxt.tries),
                                                 view.policy.max_repeats)
    fields = log_fields(answer, snap, view, answered, res, doc, mode, tries=tries, pending=pending,
                        action=action, budget=r.budget_fallback, final=out)
    return step(out, DialogDelta(tries=next_tries, pending=p, earlier_strikes=nxt.earlier_strikes,
                                 repeats=repeats), fields)


def _route_confirm(snap: FlowSnapshot, slot: SlotSettings, card: SlotSettings | None,
                   cards: tuple[str, ...], action: Action, nxt: Turn, res: Resolution,
                   tries: dict[str, int], max_repeats: int
                   ) -> tuple[StepAction, Pending | None, int | None, dict[str, int]]:
    """The read-back's next step, its pending follow-up, the repeat count (``None``: unchanged) and
    the tries."""
    about_card = card is not None and getattr(action, "slot", None) == card.name
    if isinstance(action, (ConfirmOption, Disambiguate, NotAvailable)) and about_card \
            and nxt.pending is not None:
        return action, nxt.pending, None, tries    # a follow-up about the corrected card
    if isinstance(action, Accept) and action.slot == slot.name:
        if action.value != "yes":
            return Cancel("no"), None, None, tries
        if _confirms_yes(res):
            return Execute(), None, None, tries
        # A yes the rule doesn't read as deterministic never runs the tool (fail closed): it is
        # an unclear answer, with its try.
        counted = {**tries, slot.name: tries.get(slot.name, 0) + 1}
        if counted[slot.name] > slot.decl.max_retries:
            return Cancel("no_answer"), None, None, counted
        return Reask("yes_no", slot.name), None, None, counted
    if isinstance(action, ApplyCorrection):
        ref = next((c for c in snap.collected if c.name == action.target), None)
        if (card is None or action.target != card.name or action.value not in cards
                or ref is None or not ref.fresh(snap.api_calls)):
            # Nothing the flow can change: the read-back again, nothing stored (fail safe).
            return Reask(FOLLOW_UP_NO_MATCH, slot.name), None, None, tries
        return action, None, None, tries
    if isinstance(action, Command) and action.kind == "repeat":
        repeats = snap.repeats + 1
        if repeats > max_repeats:
            return Cancel("no_answer"), nxt.pending, repeats, tries
        if nxt.pending is not None and card is not None:
            return Repeat(card.name), nxt.pending, repeats, tries   # the card's question, again
        return Resume(), nxt.pending, repeats, tries
    off = _off_script(action, res)
    if off is not None:
        return off, nxt.pending, None, tries
    if isinstance(action, Reask) and about_card and nxt.pending is not None:
        return action, nxt.pending, None, tries    # the corrected card's re-ask
    if isinstance(action, Reask) and not action.consume:
        return Resume(), None, None, tries
    # An unclear answer, an earlier-flow correction or anything else: asked again.
    return Reask("yes_no", slot.name), None, None, tries


def _collect_card(answer: Answer, snap: FlowSnapshot, view: CollectView, *,
                  resolver: Resolver | None) -> Step:
    """An answer to the card question or one of its follow-ups, with the caller's cards as the
    card's caller's options. A card is selected only when the caller named it, pressed its key, or
    said a deterministic yes to a question naming it; anything else is asked again or ends the
    flow, and nothing is selected."""
    settings = view.policy.settings
    slot = settings[snap.slot]
    cards = snap.caller_options.get(slot.name, ())
    pending = confirm_pending(snap, settings)
    mode, doc = mode_of(snap.modes, slot.name, view.policy.ceiling)
    keypad_only = gather_input(slot, view.policy.accept_spoken_factors).keypad_only
    r = resolve_answer(answer, snap, view, slot, pending=pending, mode=mode,
                       keypad_only=keypad_only, resolver=resolver, caller=cards)
    res = r.resolution
    if keypad_only and res.source != "dtmf" and res.match != "none":
        res = Resolution(match="none", source="none")   # keys only (fail safe)
    tries = int(snap.tries.get(slot.name, 0))
    turn = turn_of(snap, view, slot, mode, pending, r.collected, owned=snap.owned,
                   caller_options={slot.name: cards}, lang=answer.lang)
    action, nxt = decide_turn(turn, res, r.context)
    out: StepAction
    p: Pending | None = nxt.pending
    repeats: int | None = None
    off = _off_script(action, res)
    if isinstance(action, Accept) and action.slot == slot.name and action.value in cards:
        out, p = action, None
    elif isinstance(action, (ConfirmOption, Disambiguate, NotAvailable, Reask)) \
            and action.slot == slot.name:
        out = action
    elif isinstance(action, Command) and action.kind == "repeat":
        repeats = snap.repeats + 1
        out = Cancel("no_answer") if repeats > view.policy.max_repeats else Repeat(slot.name)
    elif off is not None:
        out = off
    else:
        # An option not on file, a correction, a read-back: asked again, nothing stored (fail safe).
        out, p = Reask("choice", slot.name), None
    fields = log_fields(answer, snap, view, slot, res, doc, mode, tries=tries, pending=pending,
                        action=action, budget=r.budget_fallback, final=out)
    return Step(out, StateDelta(remember=r.remember,
                                dialog=DialogDelta(tries=no_decrease(snap.tries, nxt.tries),
                                                   pending=p, earlier_strikes=nxt.earlier_strikes,
                                                   repeats=repeats)),
                fields, res, mode, r.output)



# ------------------------------------------------------------- partial results, the Gather


#: A partial result holding two or more values of the slot's length: the final result decides.
Ambiguous = Literal["ambiguous"]


def finishes_early(slot: SlotSettings, *, keypad_only: bool) -> bool:
    """Whether a partial result may already be ``slot``'s whole answer: a digit answer of one exact
    length (its type asks the Gather for that many digits, which only an exact length does) or a
    choice with policy options. A keypad-only slot never: its Gather hears no speech."""
    if keypad_only:
        return False
    return lists_options(slot) or REGISTRY[slot.decl.slot_type].gather(slot.decl).num_digits is not None


def settles(slot: SlotSettings) -> bool:
    """Whether a complete partial for ``slot`` waits for a newer one before it is claimed: a phone
    number, which a caller may still extend or correct after a pause. How long is the
    deployment's setting."""
    return isinstance(REGISTRY[slot.decl.slot_type], Phone)


def collect_partial(partial: str, snap: FlowSnapshot, view: CollectView, *,
                    lang: str) -> Early | Ambiguous | None:
    """Whether the partial result ``partial`` for ``snap.slot`` is already its whole answer, read
    by the slot's type in the call's ``lang``: the :class:`Early` claim, ``"ambiguous"`` when it
    holds two digit values of the slot's length, else ``None``. A claimed value is the one the
    final deterministic parse of the same words gives. The other collected slots' labels guard it
    (a partial naming one may be a correction); a choice reads the caller's options, every known
    option for names shared with ones the caller doesn't hold, and the order the question being
    answered listed them in (a pending follow-up's, else the one recorded with nothing pending).
    Whether the flow's state lets a partial be taken at all is the front door's."""
    slot = view.policy.settings.get(snap.slot)
    if slot is None or not partial:
        return None
    keypad_only = gather_input(slot, view.policy.accept_spoken_factors).keypad_only
    if not finishes_early(slot, keypad_only=keypad_only):
        return None
    decl = slot.decl
    t = REGISTRY[decl.slot_type]
    label = view.labels.get(decl.label_key) if decl.label_key else None
    others = tuple(c.label for c in collected_slots(snap.collected, snap.api_calls, view,
                                                    snap.caller_options) if c.name != slot.name)
    if lists_options(slot):
        known = view.option_views.get(slot.name, ())
        mine = snap.caller_options.get(slot.name)
        p = snap.pending
        listed = snap.listed.get(slot.name, ()) if p is None else (p.listed if p.slot == slot.name else ())
        ctx = TypeCtx(lang=lang, today=view.today, label=label, other_labels=others,
                      labels={decl.label_key: label} if decl.label_key and label is not None else {},
                      options=tuple(v for v in known if mine is None or v.value in mine),
                      known_options=known, listed=listed)
    else:
        ctx = TypeCtx(lang=lang, today=view.today, label=label, other_labels=others)
    if isinstance(t, Digits):
        # Read once for the outcome; the claim itself is the type's (with its settle wait).
        outcome, _ = t.early_outcome(partial, decl, ctx)
        if outcome != "complete":
            return "ambiguous" if outcome == "ambiguous" else None
    return t.early(partial, decl, ctx)


def gather_spec(slot: SlotSettings, *, labels: Mapping[str, str] | None = None,
                today: date, options: Sequence[OptionView] = (), follow_up: bool = False) -> GatherSpec:
    """The Gather settings for asking ``slot``: its type's digit count, timeout class and
    ``endOfInputS``, with the speech hints (``today`` is the call's date; a declaration's option labels from ``labels``, catalog
    key to text in the call's language, then each of ``options``' spoken names and aliases). A yes/no
    ``follow_up`` about the slot (a read-back) answers another question: no digit count, no hints,
    the confirmation timeout class."""
    if follow_up:
        return GatherSpec(timeout_class="confirm")
    t = REGISTRY[slot.decl.slot_type]
    spec = t.gather(slot.decl)
    if isinstance(t, ChoiceType):
        # Hints read no language or date: the labels and options are already the call's language.
        ctx = TypeCtx(lang="", today=today, labels=dict(labels or {}), known_options=tuple(options))
        spec = replace(spec, hints=t.hints(slot.decl, ctx))
    return spec


__all__ = [
    "Answer", "Cancel", "CancelReason", "CollectView", "CollectedRef", "ConfirmInterrupted",
    "DialogDelta", "Execute", "FlowSnapshot", "KeypadReminder", "Repeat", "Resolved", "Resume",
    "SlotLogFields", "SlotPolicyView", "StateDelta", "Step", "StepAction",
    "action_name", "asked_by", "card_named", "collect", "collected_slots", "confirm_pending",
    "correctable", "decide_turn", "effective_pending", "hide_interrupted", "lists_options", "log_fields", "may_generate",
    "mode_of", "named_options", "no_decrease", "read_back", "resolve_answer", "spoken_value",
    "trace_of", "turn_of", "use_id",
    # The dialog's actions, so the front door executes a step with one import.
    "Accept", "Action", "ApplyCorrection", "Command", "ConfirmOption", "Disambiguate", "GiveUp",
    "IntentSwitch", "NotAvailable", "ReadBack", "Reask", "Turn", "reask_kind",
    # The partial path and the Gather.
    "Ambiguous", "Early", "GatherSpec", "collect_partial", "finishes_early", "gather_spec", "settles",
    # What the front door stores, renders and speaks, so it imports slot code from here alone: the
    # data types, the resolver dependency's type, the generated wording's check and rendering, the
    # language family for spoken possessives, and the modes frozen into a flow at its start.
    "CollectedSlot", "OptionView", "Pending", "Resolution", "Resolver", "ResolverOutput",
    "freeze", "generative", "lang_family", "slot_flows",
    # The resolver's catalog text for the call's language.
    "ResolverTexts", "catalog_texts", "choice_option_values",
]
