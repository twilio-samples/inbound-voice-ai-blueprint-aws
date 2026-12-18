"""The slot resolution engine.

Order for every ``<Gather input="dtmf speech">`` result:

Every type-specific rule (keypad and speech parsing, validation, grounding) is the slot's registered
type's (:data:`~owlbank.slots.types.registry.REGISTRY`); the engine only orders the stages.

1. **DTMF:** the type's keypad parse of ``Digits``. Done if valid; never reaches the resolver. For a
   follow-up question answered yes or no (a read-back, an option confirmation, a
   not-available question with one option on file) keys 1 and 2 are yes and no. Before it,
   on a ``declinable`` slot, ``#`` alone (``FinishedOnKey`` ``#``, no other key, no speech) is
   ``decline`` in every mode. ``*`` is no decline: alone it is an
   invalid entry, and it keeps its meaning elsewhere (the cents mark of a currency answer).
2. **Speech, deterministic** (unchanged stages): the slot type's parser over the normalized
   words. Stage 2b (a value inside a longer sentence) refuses a sentence that names another
   collected slot's label. A choice slot with policy options also matches their spoken
   names and aliases as ``exact``, then, when the question just listed options
   (``pending.listed``), an ordinal reference to them as ``exact``, source ``ordinal``.
   A follow-up question's yes or no comes from the word lists (``reply_deterministic``).
3. **2c:** a digit answer cut short is re-asked at once, with no model call.
4. **Universal commands:** whole-utterance match of ``command.*`` phrases.
5. **Resolver** (``assisted`` and ``generative`` only; never touched in ``deterministic``): one strict
   tool call on the caller's words, unredacted. Its output is never trusted: a value counts only
   as the type grounds it (:meth:`~owlbank.slots.types.base.SlotType.ground`: a digit value has the
   exact length and is held by the words' number runs in the call language, a choice is a known
   option, a currency, number or date value is never taken), a model ``exact`` choice is demoted to
   ``inferred`` unless the option was named, and candidates must be caller options. Anything else is ``none`` with
   ``model="ungrounded"``. **Answer first:** a value that grounds for the slot being answered is
   that answer, whatever ``kind`` the resolver gave it. A correction's value is grounded the same
   way, with its target's type.

**Trace.** A resolver turn's :attr:`Resolution.trace` holds the resolver's own telemetry (latency,
token counts, the system-text hash) and what the engine made of its output: the model's kind, the
number of candidates, the proposed value's length and whether it is of the type's form, and the
grounding reason code. Names, codes, counts and hashes only, never words or values, so it may be
logged at every stage. With ``debug``, :attr:`Resolution.debug` carries the resolver's request and
raw reply; only the troubleshooting trace writer may read it.

The engine never decides the next question: :func:`owlbank.slots.dialog.decide` does, from the
:class:`Resolution`. It never interprets which new intent the caller wants either; that is the
agent's job, from ``utterance_for_ai``: the caller's words unchanged for a non-sensitive slot, the
``[<slot name>]`` placeholder text for a sensitive one. With an answer that has a
value, that text is the placeholder text for the value.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal

# Modules, not names: ``owlbank.sensitive`` and ``owlbank.slot_policy`` import from this package.
from owlbank import sensitive as _sensitive
from owlbank import slot_policy as _slot_policy
from owlbank.obs import log_caught

from . import grounding
from .commands import match_command
from .normalize import normalize, yes_no_speech
from .resolver import Resolver, ResolverOutput, build_request
from .types import (
    NO_RESOLVER_TEXTS,
    CollectedSlot,
    Decl,
    GroundReason,
    Match,
    ModelOutcome,
    OptionView,
    Pending,
    Resolution,
    ResolveContext,
    ResolverTexts,
    Source,
)
from .types.base import Parsed, SlotType, TypeCtx
from .types.choice import ChoiceType, ground_candidates, option_where
from .types.digits import Digits
from .types.registry import REGISTRY
from .types.yes_no import YES_NO_DTMF, YesNoType

log = logging.getLogger(__name__)

#: Follow-up questions answered with yes or no: their keypad menu is 1 = yes, 2 = no.
YES_NO_PENDING: frozenset[str] = frozenset({"confirm_digits", "confirm_value", "confirm_option",
                                            "not_available_one"})
#: The finish key that, pressed alone, declines a ``declinable`` slot:
#: Twilio's ``FinishedOnKey`` with empty ``Digits``.
DECLINE_FINISH_KEY = "#"


def utterance_for_ai(slot: _slot_policy.SlotSettings, speech: str | None, value: str | None, *,
                     value_runs: Sequence[int] | None = None,
                     span: tuple[int, int] | None = None) -> str | None:
    """The caller's words as they may reach the agent and the journal: unchanged
    for a non-sensitive slot, :func:`owlbank.sensitive.placeholder_text` for a sensitive one.
    ``value_runs`` and ``span`` locate the value in the words (the deterministic parse, or
    grounding for a resolver value); ``None`` when there was no speech."""
    if speech is None or not speech.strip():
        return None
    if not slot.sensitive:
        return speech
    return _sensitive.placeholder_text(speech, slot, value, value_runs=value_runs, span=span)


def _declared_views(decl: Decl, labels: Mapping[str, str], today: date) -> tuple[OptionView, ...]:
    """The options a declaration lists in ``constraints.options``, with their catalog labels as
    spoken names, when its type has such options; empty otherwise."""
    t = REGISTRY[decl.slot_type]
    if not isinstance(t, ChoiceType):
        return ()
    return t.declared_views(decl, TypeCtx(lang="", today=today, labels=labels))


def hints(slot: Decl, labels: Mapping[str, str], today: date) -> list[str]:
    """Speech-recognition hints derived from the slot (choice option labels)."""
    return [v.name for v in _declared_views(slot, labels, today)]


def make_context(*, question_text: str, labels: Mapping[str, str],
                 commands: Mapping[str, Sequence[str]],
                 known_options: Sequence[OptionView] = (),
                 caller_options: Sequence[str] | None = None,
                 collected: Sequence[CollectedSlot] = (), pending: Pending | None = None,
                 budget_ms: int | None = None,
                 resolver_texts: ResolverTexts = NO_RESOLVER_TEXTS,
                 use: _slot_policy.SlotUse | None = None) -> ResolveContext:
    """A :class:`ResolveContext`. ``caller_options`` defaults to every known option (no subset,
    5.1); ``budget_ms`` to ``slot_resolution``'s default; ``resolver_texts`` (the call language's
    notes and type examples for the resolver) to none; ``use`` (the slot use being asked, whose hint and
    examples replace the slot's) to none."""
    if budget_ms is None:
        budget_ms = _slot_policy.DEFAULT_RESOLVER_BUDGET_MS
    caller = tuple(o.value for o in known_options) if caller_options is None else tuple(caller_options)
    return ResolveContext(question_text=question_text, labels=dict(labels), commands=dict(commands),
                          known_options=tuple(known_options), caller_options=caller,
                          collected=tuple(collected), pending=pending, budget_ms=budget_ms,
                          resolver_texts=resolver_texts, use=use)


def slot_options(slot: _slot_policy.SlotSettings, ctx: ResolveContext, today: date
                 ) -> tuple[tuple[OptionView, ...], tuple[str, ...]]:
    """The known options and the caller's options of a choice slot: the policy's options as the
    context carries them (spoken names and aliases in the call's language), or, for a slot
    declared with ``constraints.options``, those with their catalog labels as spoken names (every
    option is the caller's). Empty for any other slot."""
    if not isinstance(REGISTRY[slot.decl.slot_type], ChoiceType):
        return (), ()
    if slot.options:
        return tuple(ctx.known_options), tuple(ctx.caller_options)
    views = _declared_views(slot.decl, ctx.labels, today)
    return views, tuple(v.value for v in views)


def _other_labels(slot: _slot_policy.SlotSettings, ctx: ResolveContext) -> tuple[str, ...]:
    return tuple(c.label for c in ctx.collected if c.name != slot.name and c.label)


def _option_ctx(known: Sequence[OptionView], caller: Sequence[str],
                keys: Mapping[str, str | None]) -> tuple[tuple[OptionView, ...], tuple[OptionView, ...]]:
    """The known options and the caller's, as views in the caller's order, each carrying the keypad
    key ``keys`` gives it (the policy's, where it has one). A caller value with no known view gets
    a nameless one, which keys can pick but no spoken name matches."""
    if keys:
        known = tuple(replace(v, dtmf=keys.get(v.value, v.dtmf)) for v in known)
    by_value = {v.value: v for v in known}
    mine = tuple(by_value.get(v) or OptionView(value=v, name="", dtmf=keys.get(v)) for v in caller)
    return tuple(known), mine


def _type_ctx(slot: _slot_policy.SlotSettings, ctx: ResolveContext, *, lang: str, today: date,
              label: str | None, known: tuple[OptionView, ...], caller: tuple[str, ...]) -> TypeCtx:
    """What the slot's type may know about this turn."""
    keys = {o.value: o.dtmf for o in slot.options}
    known_views, mine = _option_ctx(known, caller, keys)
    return TypeCtx(lang=lang, today=today, label=label, other_labels=_other_labels(slot, ctx),
                   labels=ctx.labels, options=mine, known_options=known_views,
                   listed=ctx.pending.listed if ctx.pending is not None else ())


def _speech_match(t: SlotType, said: str, decl: Decl, tctx: TypeCtx) -> tuple[Parsed, Source] | None:
    """The type's deterministic reading of the words and where it came from: a choice reports a
    spoken name, an alias or an ordinal; every other type reads its value from the words."""
    if isinstance(t, ChoiceType):
        return t.match_speech(said, decl, tctx)
    parsed = t.parse_speech(said, decl, tctx)
    return (parsed, "speech") if parsed is not None else None


def resolve(
    slot: _slot_policy.SlotSettings,
    *,
    digits: str | None,
    speech: str | None,
    confidence: float | None,
    lang: str,
    mode: _slot_policy.Mode,
    ctx: ResolveContext,
    resolver: Resolver | None,
    today: date | None = None,
    min_speech_confidence: float = 0.0,
    flow: str | None = None,
    slots: Mapping[str, _slot_policy.SlotSettings] | None = None,
    finished_on_key: str | None = None,
    debug: bool = False,
) -> Resolution:
    """Resolve one Gather result against ``slot``.

    ``ctx.labels`` maps catalog keys (option ``label_key``s and the slot's ``label_key``) to their
    text in ``lang``; ``ctx.commands`` the ``command.*`` keys to their phrases. ``mode`` is the
    effective mode now (frozen at flow start and restricted by the running ceiling); in
    ``deterministic`` mode, or with ``resolver=None``, the resolver is never touched. ``slots``
    gives the settings of the collected slots, for grounding a correction with its target's rules. ``flow`` is
    for the resolver's logs only. A deterministic speech parse is accepted only
    when ``confidence`` is unknown or at least ``min_speech_confidence``. ``finished_on_key`` is
    Twilio's ``FinishedOnKey``: ``#`` with no other key and no speech declines a ``declinable``
    slot in every mode; an empty or absent one (a timeout) never does. ``debug`` asks the resolver
    for its request and raw reply (:attr:`Resolution.debug`).
    Never raises for a resolver failure."""
    today = today or date.today()
    decl = slot.decl
    t = REGISTRY[decl.slot_type]
    said = speech if speech is not None and speech.strip() else None
    pending = ctx.pending
    yes_no_pending = pending is not None and pending.kind in YES_NO_PENDING
    known, caller = slot_options(slot, ctx, today)
    label = ctx.labels.get(decl.label_key or "")
    tctx = _type_ctx(slot, ctx, lang=lang, today=today, label=label, known=known, caller=caller)

    out = _Out(slot, said)

    # 0. ``#`` alone declines, but not at a yes/no follow-up such as a read-back, where
    # callers press ``#`` out of habit (asked again). A lone ``*`` is no decline.
    if (slot.declinable and not yes_no_pending and finished_on_key == DECLINE_FINISH_KEY
            and said is None and not (digits or "").strip().rstrip("#").strip()):
        return out("decline", "dtmf")

    # 1. DTMF
    if digits:
        key = digits.strip().rstrip("#")
        if yes_no_pending and key in YES_NO_DTMF:
            return out("exact", "dtmf", reply=YES_NO_DTMF[key], reply_deterministic=True)
        keyed = t.parse_keypad(digits, decl, tctx)
        if keyed is not None:
            return out("exact", "dtmf", keyed.value)
        if said is None:
            return Resolution(match="none", source="dtmf")
    if said is None:
        return Resolution(match="none", source="none")

    # 2. Speech, deterministic
    norm = normalize(said, lang)
    if confidence is None or confidence >= min_speech_confidence:
        if yes_no_pending:
            said_yes_no = yes_no_speech(norm, lang)
            if said_yes_no is not None:
                return out("exact", "speech", reply=said_yes_no, reply_deterministic=True)
        hit = _speech_match(t, said, decl, tctx)
        if hit is not None:
            parsed, src = hit
            return out("exact", src, parsed.value, runs=parsed.value_runs, span=parsed.span)

    # 2c. A digit answer cut short ("one" when four are needed): asked again at once, no model.
    if isinstance(t, Digits) and t.short_answer(said, decl, tctx):
        return out("none", "short_digits")

    # 3. Universal commands (whole utterance only)
    command = match_command(said, lang, ctx.commands)
    if command is not None:
        return out(command, "command")

    # 4. The resolver: never in deterministic mode
    if mode == "deterministic" or resolver is None:
        return out("none", "none")
    try:
        seen = replace(ctx, known_options=known, caller_options=caller)  # The slot's options
        req = build_request(slot, seen, lang=lang, utterance=said, label=label, tctx=tctx)
        o = resolver.resolve(req, budget_ms=ctx.budget_ms, generative=mode == "generative",
                             flow=flow, debug=debug)
    except Exception as exc:  # a resolver failure is never a call failure
        log_caught(log, "resolver raised", exc, operation="resolve", decision="fallback_none")
        return out("none", "model", model="error")
    res, grounded = _from_model(slot, o, said=said, norm=norm, lang=lang, ctx=ctx, tctx=tctx,
                                known=known, caller=caller, yes_no_pending=yes_no_pending,
                                slots=slots or {}, out=out)
    return replace(res, trace=model_trace(o, grounded),
                   debug=o.debug if debug and isinstance(o, ResolverOutput) else None)


#: Whether a proposed value is of the type's form, by the reason grounding gave: a value the type
#: grounds, or of the right form but not said, is; an unknown option or a value the type refuses
#: isn't; a correction with no target has no type to ask.
_FORM_VALID: Mapping[GroundReason, bool | None] = {
    "ok": True, "digit_not_said": True, "not_in_utterance": True, "option_unknown": False,
    "type_invalid": False, "target_ineligible": None}


def model_trace(o: object, grounded: grounding.Grounded | None) -> dict[str, Any]:
    """The structural trace of a resolver turn: the resolver's telemetry and, for an output it
    returned, its kind, the number of candidates, the proposed value's length and form, and the
    grounding reason (``None`` when no value was grounded). The value's length is of the model's
    string, whatever grounding made of it; nothing here carries the value itself."""
    if not isinstance(o, ResolverOutput):
        return {}
    value = o.value if isinstance(o.value, str) else None
    reason = grounded.reason if grounded is not None else None
    return {**(o.trace or {}),
            "model_kind": o.kind if o.outcome == "ok" else None,
            "candidate_count": len(o.candidates) if isinstance(o.candidates, tuple) else 0,
            "value_chars": len(value) if value is not None else None,
            "value_valid": _FORM_VALID.get(reason) if reason is not None else None,
            "grounding": reason}


@dataclass(frozen=True, slots=True)
class _Out:
    """Builds a :class:`Resolution` with this turn's ``utterance_for_ai``."""

    slot: _slot_policy.SlotSettings
    said: str | None

    def __call__(self, match: Match, source: Source, value: str | None = None, *,
                 runs: Sequence[int] | None = None, span: tuple[int, int] | None = None,
                 model: ModelOutcome = "not_called", reply: Literal["yes", "no"] | None = None,
                 reply_deterministic: bool = False, candidates: tuple[str, ...] = (),
                 target: str | None = None) -> Resolution:
        return Resolution(match=match, source=source, value=value, model=model, reply=reply,
                          reply_deterministic=reply_deterministic, candidates=candidates,
                          target=target,
                          utterance_for_ai=utterance_for_ai(self.slot, self.said, value,
                                                            value_runs=runs, span=span))


def _from_model(slot: _slot_policy.SlotSettings, o: ResolverOutput, *, said: str, norm: str,
                lang: str, ctx: ResolveContext, tctx: TypeCtx, known: tuple[OptionView, ...],
                caller: tuple[str, ...], yes_no_pending: bool,
                slots: Mapping[str, _slot_policy.SlotSettings], out: _Out
                ) -> tuple[Resolution, grounding.Grounded | None]:
    """The resolver's output, grounded and with answer first, and the grounding that decided it
    (``None`` when the model proposed no value)."""
    if not isinstance(o, ResolverOutput):
        return out("none", "model", model="malformed"), None
    if o.outcome != "ok":
        return out("none", "model", model=o.outcome), None
    kind = o.kind
    t = REGISTRY[slot.decl.slot_type]
    collected = {c.name for c in ctx.collected}
    reply: Literal["yes", "no"] | None = o.reply if yes_no_pending else None
    if yes_no_pending and reply is None and not isinstance(t, YesNoType) and o.value in ("yes", "no"):
        reply = "yes" if o.value == "yes" else "no"   # a follow-up's yes/no given as the value
    names_collected = kind == "correction" and o.slot in collected and o.slot != slot.name

    # Answer first: a value that grounds for this slot is the answer, whatever the kind.
    g = None if names_collected or o.value is None else grounding.ground_with_reason(
        t, o.value, said, slot.decl, tctx)
    value = g.value if g is not None else None
    if value is not None:
        match: Match = "exact" if kind == "exact" else "inferred"
        span = None
        if isinstance(t, ChoiceType):
            view = next(v for v in known if v.value == value)
            if match == "exact" and not grounding.named_in(norm, view, lang):
                match = "inferred"                       # The option wasn't named
            where = option_where((view,), said, lang)[2]
            span = where.span if where is not None else None
        runs = t.value_runs(value, said, lang) if isinstance(t, Digits) else None
        return out(match, "model", value, runs=runs, span=span, model="ok", reply=reply), g
    if reply is not None:
        # A model's yes or no to a follow-up: never deterministic. A yes or no given as the value
        # was a reply, not a value of the slot, so its failed grounding isn't the turn's reason.
        return out("inferred", "model", model="ok", reply=reply), (
            None if o.value in ("yes", "no") else g)
    if kind == "correction":
        return _correction(o, said=said, lang=lang, today=tctx.today, ctx=ctx, slots=slots, out=out,
                           target=o.slot if names_collected else None, answer=g)
    if kind in ("exact", "inferred"):
        return out("none", "model", model="ungrounded" if o.value is not None else "ok"), g
    if kind == "ambiguous":
        if isinstance(t, ChoiceType):
            cands = ground_candidates(list(o.candidates), caller=caller)
            if cands is None:
                return out("none", "model", model="ungrounded"), g
            return out("ambiguous", "model", model="ok", candidates=cands), g
        if isinstance(t, Digits):
            return out("ambiguous", "model", model="ok"), g      # never listed
        return out("none", "model", model="ungrounded"), g
    if kind in ("intent_switch", "repeat", "escalate", "decline"):
        return out(kind, "model", model="ok"), g     # decline on a non-declinable slot: dialog
    return out("none", "model", model="ok"), g


def _target_ctx(target: CollectedSlot | None, *, lang: str, today: date) -> TypeCtx:
    """What a correction's target type may know: the target's options and the caller's among
    them, as the collected slot carries them."""
    if target is None:
        return TypeCtx(lang=lang, today=today)
    known, mine = _option_ctx(target.options, target.caller_options, {})
    return TypeCtx(lang=lang, today=today, label=target.label, options=mine, known_options=known)


def _correction(o: ResolverOutput, *, said: str, lang: str, today: date, ctx: ResolveContext,
                slots: Mapping[str, _slot_policy.SlotSettings], out: _Out,
                target: str | None, answer: grounding.Grounded | None
                ) -> tuple[Resolution, grounding.Grounded | None]:
    """A correction (6.1-6.4). Of a collected slot: its value grounded by the target's type
    (``None`` when it fails, so the target is re-asked). Of an unasked or unknown slot: no
    target, which the dialog treats as ``none``. When the target is sensitive, the AI text
    gets its placeholder too: the words hold its value. The grounding returned is the target's,
    else ``answer`` (the value grounded for the slot asked) when no target can be corrected."""
    ts = slots.get(target) if target is not None else None
    tt = REGISTRY[ts.decl.slot_type] if ts is not None else None
    g = answer
    # A correction naming the slot being asked keeps that slot's own grounding as its reason;
    # only a correction of another, uncollected slot has no target to ground against.
    if o.value is not None and not (ts is None and o.slot == out.slot.name):
        collected = next((c for c in ctx.collected if ts is not None and c.name == ts.name), None)
        g = grounding.ground_with_reason(tt, o.value, said, ts.decl if ts is not None else None,
                                         _target_ctx(collected, lang=lang, today=today))
    value = g.value if g is not None and ts is not None else None
    res = out("correction", "model", model="ok", target=target)
    res = replace(res, value=value)
    if ts is not None and ts.sensitive and res.utterance_for_ai is not None:
        unchanged = res.utterance_for_ai == said
        runs = (tt.value_runs(value, said, lang)
                if value and unchanged and isinstance(tt, Digits) else None)
        res = replace(res, utterance_for_ai=_sensitive.placeholder_text(
            res.utterance_for_ai, ts, value, value_runs=runs))
    return res, g
