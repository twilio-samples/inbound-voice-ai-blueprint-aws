"""Slot answers in the front door: snapshot, collect, execute.

For every answer of ``login``, ``stepup`` (and the keyed-in phone of a login):

1. **The snapshot** (:class:`~owlbank.slots.collector.FlowSnapshot`) is built from the session:
   names, flags and counts of the slots collected on the call, never a held value; only the
   pending follow-up's value is unsealed, because the caller is answering it. **The view**
   (:class:`~owlbank.slots.collector.CollectView`) carries what the front door renders: the question
   as the caller heard it, labels, option names, the policy.
2. :func:`~owlbank.slots.collector.collect` resolves, grounds and decides the answer in the mode
   frozen at flow start (``flow["modes"]``) restricted by the running ceiling
   (``FrontDoorConfig.slot_mode_ceiling``): ``deterministic``, or a keypad-only slot, gets no
   resolver, so Bedrock is never touched. It returns the action, the state change and the log
   fields.
3. :meth:`SlotFlow._take` registers the sensitive values said in this turn first, then saves the
   dialog state (tries, the pending question with its value sealed, the earlier-flow strikes,
   the repeats) in the session; the log line and journal event follow.
4. :meth:`SlotFlow.execute` runs the action over the front door's ``_verify``, ``_reprompt``,
   ``_retry``, ``_off_script`` and ``_give_up``. Every follow-up Gather uses the asked slot's
   settings (``keypad_only``, ``barge_in`` with Path B).

The confirm flow's answers (the read-back's ``yes_no`` and the card) go through the same
:func:`~owlbank.slots.collector.collect` and :meth:`SlotFlow.execute`, with the confirm flow's own
actions: :class:`Execute` (a deterministic yes, the tool runs), :class:`Cancel`,
:class:`ConfirmInterrupted` (back to the AI with the caller's words) and :class:`Resume` (the
read-back again). Every action type has a handler in each flow's table (:data:`FACTOR_HANDLERS`,
:data:`CONFIRM_HANDLERS`); one the collector never gives a flow is an error there, never a tool run.

**Corrections.** ``decide`` gives
:class:`ApplyCorrection` only for a slot collected in this flow, not yet sent to the auth service,
and with no API call in the flow since it was collected: every API call the front door makes
in a flow (``precheck``, ``verify``, ``send_otp``, ``make_payment`` and the others) goes through
:meth:`SlotFlow.api_call`, which counts it in ``flow["api_calls"]``; each collected slot records the
count at its first collection in the flow (``at_api_call``), and a slot whose count is behind is
handed to ``decide`` as ``verified``, so it is handled as a finished flow's slot. The front
door never re-runs an API call because an earlier value changed. In ``login`` and ``stepup``
such a value lives in one place, ``flow["held"]`` (``_verify`` holds it, sealed), and the
correction replaces it there, sealed again. A sensitive value goes through
``sensitive.remember``; the old one stays registered. The caller then hears ``slot.corrected``
(the digits, an option's name), ``slot.corrected_value`` (a currency, number or date value in its
type's spoken form) or ``slot.corrected_sensitive`` (the label, never a value) and the interrupted
slot's question. A correction whose value fails is re-asked once for the corrected slot
(``correction_reask``: the corrected slot's no-match prompt and Gather), and then the
interrupted slot resumes. A correction of a slot already sent to the auth service, or of an
earlier flow's slot, is re-asked and twice is an intent switch: it never calls
``verify`` and changes no level, attempt, step-up or risk counter. No value is ever stored
for a slot that wasn't asked, and no try is ever given back. Anything the design
doesn't cover fails safe: the interrupted slot is asked again and nothing is stored.

**The card in the confirm flow.** The caller's cards
come from the verified customer's record and are frozen in ``flow["cards"]``; they are the card
slot's caller's options. A ``to`` the AI proposed that isn't one of them is never mapped to
another card: :meth:`SlotFlow.ask_card` asks ``prompt.card`` first, and its answer goes
through ``decide`` (confirm, disambiguate, not available, "no, I meant Y"). A card is selected only
when the caller named it, pressed its key, or said a deterministic yes to a question naming it;
it then replaces ``pending_tool.args.to`` and the payment is read back. During the
read-back a card correction replaces it again, says ``slot.corrected`` and reads back again; a
model's card the caller didn't name is not applied (the card is re-asked once), and a change
to anything else the AI proposed is an intent switch. Follow-up Gathers use ``card``'s
settings: a keypad-only card hears its keypad menu (``slot.keypad_choice``).

**Generative wording.** Only on a slot whose mode for this answer is
``generative`` (a non-sensitive choice slot with the ceiling and ``generative_enabled`` allowing it;
checked again here, fail closed) the resolver is called with ``generative=True``, and only
for :class:`ConfirmOption`, :class:`Disambiguate` and :class:`NotAvailable` is its ``say`` spoken:
rendered (:func:`~owlbank.slots.generative.render`) when
:func:`~owlbank.slots.generative.check` accepts it with ``allowed`` = the confirmed option, the
candidates, or the named option and the caller's options. Otherwise the catalog template is
spoken, with no second model call, and ``generative_fallback`` is logged with the ``reason`` (one of
the check's, which judges the healed text, 18.5; ``budget`` when the resolver ran out of time),
never the text. The response holding an accepted text is parsed as XML once before it is
returned (:meth:`FrontDoor._reprompt`); if it doesn't parse, the template is spoken instead, with
``generative_fallback`` ``reason: twiml_invalid`` at ERROR. The ``prompt``
journal event of a generated text has ``generated: true``. Repeats of a pending question,
digit and value read-backs, re-asks and every other sentence are catalog templates.

**Read-back.** :class:`ReadBack` carries the value in its type's spoken form
(:meth:`~owlbank.slots.types.base.SlotType.spoken`): digits one by one (``slot.confirm_digits``),
an inferred currency, number or date value in words (``slot.readback_value``). Both are answered
as yes/no (``confirm_digits``, ``confirm_value``, the value sealed in the pending question). A
sensitive value is never read back (the dialog re-asks it).

**The card question**. ``prompt.card`` names the caller's cards (``{options}``: each
spoken name with "your", joined like ``slot.disambiguate``), in policy order. Every question that
lists options records the order it read them, for ordinals ("the second one"): a pending
follow-up in ``Pending.listed`` (a disambiguation's candidates, not available with several cards),
and a question with no follow-up pending (``prompt.card``, the re-ask that lists the cards) in
``flow["listed"]``, which the next answer reads once. A generated question's order isn't known, so
it lists nothing (no ordinal; fail safe).

**Early finish**. A choice question's partial result that
:func:`~owlbank.slots.collector.collect_partial` finds complete is claimed by the front door (with a
read-only snapshot, :meth:`SlotFlow.partial_snapshot`); the redirect carries the option value as
:data:`EARLY_VALUE`, and the answer is ``match: exact, source: early`` with no parse or model call.

Logs and journal: one ``factor_answer`` log line and one ``slot_resolution`` journal event per
answer: names, modes, match, source, the model outcome, the try count and, for a
non-sensitive slot only, the value (in the log line, only for a slot that isn't a login factor
either). Never the caller's words or the resolver's text. The
``factor_answer`` line is written when the request ends, with its ``timings_ms``, and right after it
the answer's ``slot_trace`` line: the structural troubleshooting trace (the deciding stage, the
model's kind, the value's shape, the grounding reason, the final action, the resolver's latency,
tokens and system-text hash), every field of the collector's trace part as it comes, so a field
added there needs no change here. Names, codes, counts, durations and hashes only. The one
exception is debug content (``FrontDoorConfig.slot_debug``, stage ``dev`` only): then a resolver
call's ``slot_trace`` line also carries the resolution's request, the caller's words and the model's
reply, unredacted except for the log handler's scrubs, marked ``debug: true``. That writer is the only
reader of :attr:`Resolution.debug`; the journal, envelope, task attributes and agent never get it,
and the collector is asked for it only when the setting is on. An applied
correction writes its own ``slot_resolution`` for the slot it changed (``correction: true``,
``correction_of`` = the slot being asked), so the original answer's event and the correction's are
both in the journal.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from owlbank import obs
from owlbank.pii import ON_FAILURE_WITHHOLD, SURFACE_SPEECH_LOG
from owlbank.sensitive import placeholder_text
from owlbank.slot_policy import AskKind, Mode, SlotSettings, gather_input, prompt_for
from owlbank.slots import collector
from owlbank.slots.collector import (
    Accept,
    Action,
    Answer,
    ApplyCorrection,
    Cancel,
    CollectedRef,
    CollectedSlot,
    CollectView,
    Command,
    ConfirmInterrupted,
    ConfirmOption,
    Disambiguate,
    Execute,
    FlowSnapshot,
    GiveUp,
    IntentSwitch,
    KeypadReminder,
    NotAvailable,
    OptionView,
    Pending,
    ReadBack,
    Reask,
    Repeat,
    Resolution,
    ResolverOutput,
    ResolverTexts,
    Resume,
    SlotLogFields,
    SlotPolicyView,
    Step,
    catalog_texts,
    choice_option_values,
    freeze,
    generative,
    lang_family,
    slot_flows,
)
from owlbank.telemetry import frontdoor as telemetry
from owlbank.token_seal import UnsealError
from owlbank.tools_contract import CARD_SLOT, PHONE_SLOT

if TYPE_CHECKING:
    from owlbank.callstate import CallState
    from owlbank.envelope import Spoken

    from . import http
    from .app import FrontDoor
    from .state import Session

log = logging.getLogger(__name__)

_T = TypeVar("_T")

#: Follow-up questions answered with yes or no; their Gather is a yes/no Gather of the asked slot.
_YES_NO_FOLLOW_UPS = frozenset({"confirm_digits", "confirm_value", "confirm_option",
                                "not_available_one"})
#: Follow-up questions that read a value back: the resolver gets the slot's prompt instead, so the
#: value isn't sent to the model again.
_READ_BACKS = frozenset({"confirm_digits", "confirm_value"})
#: Follow-up questions that list options: their order is ``Pending.listed``, and their
#: Gather may finish early.
LISTING_KINDS = frozenset({"disambiguate", "not_available_many"})
#: The early redirect's option value: set only by the front door from the sealed claim;
#: a webhook parameter of this name is dropped before any handler sees it.
EARLY_VALUE = "OwlBankEarlyValue"
#: The possessive before each of the caller's cards in ``prompt.card``, per language family;
#: another language reads the names alone.
_YOUR = {"en": "your", "es": "su"}


# ------------------------------------------------------------------------- flow state


def start_flow(fd: FrontDoor, sess: Session, kind: str, **fields: Any) -> dict[str, Any]:
    """A new flow of ``kind`` (``login``, ``stepup``, ``confirm``) in ``sess.flow``, with its slots'
    modes frozen now: every slot that can be asked in the flow. The caller saves."""
    sess.flow_seq = int(sess.flow_seq) + 1
    policy = fd.d.policy
    names = [n for n in policy.slots() if kind in slot_flows(policy.slot(n))]
    frozen = freeze(policy, kind, names, fd.cfg.slot_mode_ceiling)
    flow: dict[str, Any] = {"kind": kind, "factor": None, "tries": {}, "repeats": 0, "spoken": [],
                            "modes": {n: d.to_doc() for n, d in frozen.items()},
                            "pending": None, "earlier_strikes": 0, "seq": sess.flow_seq,
                            "api_calls": 0}
    flow.update(fields)
    sess.flow = flow
    return flow


#: Stands in for a placeholder already in a login factor's text while its number runs are replaced.
_KEPT = "\ue000"



def tries_of(flow: Mapping[str, Any], name: str) -> int:
    raw = flow.get("tries")
    n = raw.get(name, 0) if isinstance(raw, Mapping) else 0
    return int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else 0


def set_tries(flow: dict[str, Any], name: str, n: int) -> None:
    raw = flow.get("tries")
    tries = {k: int(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}
    tries[name] = n
    flow["tries"] = tries



def api_calls(flow: Mapping[str, Any] | None) -> int:
    """``flow["api_calls"]``: the API calls the front door has made in the flow."""
    n = (flow or {}).get("api_calls", 0)
    return int(n) if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else 0


def _at_api_call(row: Mapping[str, Any]) -> int | None:
    n = row.get("at_api_call")
    return int(n) if isinstance(n, int) and not isinstance(n, bool) else None


def record_collected(sess: Session, name: str, slot_type: str, *, verified: bool) -> None:
    """Record that ``name`` was collected in the current flow (``verified``: sent to the auth
    service), with the flow's API-call count (``at_api_call``). A slot collected
    again in the same flow keeps its first count and its ``verified`` (fail safe: collecting it
    again never makes it correctable again). Names only."""
    seq = int((sess.flow or {}).get("seq", sess.flow_seq))
    rows = [r for r in sess.collected if r.get("name") != name]
    old = next((r for r in sess.collected if r.get("name") == name), None)
    same = old is not None and int(old.get("flow_seq", -1)) == seq
    was = bool(old.get("verified")) if old is not None and same else False
    at = _at_api_call(old) if old is not None and same else None
    rows.append({"name": name, "slot_type": slot_type, "flow_seq": seq, "verified": verified or was,
                 "at_api_call": api_calls(sess.flow) if at is None else min(at, api_calls(sess.flow))})
    sess.collected = rows


def _prompt_key(keypad_only: bool, catalog: Any, lang: str, key: str) -> str:
    """``key`` as asked: its ``.keypad`` twin when the slot is effectively keypad-only
    (``gather_input``) and the twin exists in ``lang``, else ``key``."""
    twin = f"{key}.keypad"
    return twin if keypad_only and catalog.has(twin, lang) else key



def _confidence(params: Mapping[str, str]) -> float | None:
    try:
        return float(params["Confidence"]) if params.get("Confidence") else None
    except ValueError:
        log.debug("speech confidence is not a number", extra={
            "decision": "ignored_because_unparseable_confidence"})
        return None


# ------------------------------------------------------------------------------ SlotFlow


#: The ``speech`` of a turn whose redaction failed (never the unredacted text).
SPEECH_WITHHELD = "[withheld]"


class SlotFlow:
    """Resolves, decides and executes slot answers for :class:`~lambdas.frontdoor.app.FrontDoor`."""

    def __init__(self, fd: FrontDoor) -> None:
        self.fd = fd
        #: ``factor_answer`` lines of the request in progress, each with its ``slot_trace`` line,
        #: written by :meth:`flush_answers`.
        self._answers: list[tuple[dict[str, Any], dict[str, Any]]] = []
        #: The resolver's catalog text per language, with the key it was read for (see
        #: :meth:`resolver_texts`).
        self._texts: dict[str, tuple[tuple[object, ...], ResolverTexts]] = {}

    def api_call(self, sess: Session, op: Callable[[], _T]) -> _T:
        """Run ``op``, an API call the front door makes (auth, bank tools or any other), counting it
        in the current flow's ``flow["api_calls"]`` first: from then on no slot collected
        before it is correctable. Counted before the call, so a call that fails or raises still
        counts (fail safe). Outside a flow nothing is counted. The caller saves the session."""
        if sess.flow is not None:
            sess.flow["api_calls"] = api_calls(sess.flow) + 1
        return op()

    def flush_answers(self, timings_ms: Mapping[str, int]) -> None:
        """Write the request's ``factor_answer`` lines with its ``timings_ms`` (18.12; names and
        whole milliseconds only), each followed by its ``slot_trace`` line."""
        lines, self._answers = self._answers, []
        for fields, trace in lines:
            obs.emit(log, logging.INFO, "factor_answer", **fields, timings_ms=dict(timings_ms))
            obs.emit(log, logging.INFO, "slot_trace", **trace)
            if telemetry.installed():  # the same fields on the webhook span
                span_fields = {k: v for k, v in fields.items() if k not in ("value", "speech", "call_sid")}
                span_fields.update({f"timing.{name}_ms": ms for name, ms in timings_ms.items()})
                telemetry.add_fields(**span_fields)   # never the value or speech


    # -- what the collector sees

    def refs(self, sess: Session) -> tuple[CollectedRef, ...]:
        """The collected slots as names and flags (no values): ``current`` in this flow, else
        ``earlier``; ``held`` when ``_verify`` holds the value, sealed, in the flow."""
        seq = int((sess.flow or {}).get("seq", sess.flow_seq))
        held = (sess.flow or {}).get("held")
        out: list[CollectedRef] = []
        for row in sess.collected:
            name = row.get("name")
            if not isinstance(name, str):
                continue
            scope: Literal["current", "earlier"] = (
                "current" if int(row.get("flow_seq", -1)) == seq else "earlier")
            out.append(CollectedRef(name=name, slot_type=str(row.get("slot_type") or ""),
                                    scope=scope, at_api_call=_at_api_call(row),
                                    verified=bool(row.get("verified")),
                                    held=isinstance(held, Mapping) and name in held))
        return tuple(out)

    def collected(self, sess: Session, lang: str) -> tuple[CollectedSlot, ...]:
        """The collected slots as the resolver sees them: names, labels and options in ``lang``,
        never a value (:func:`~owlbank.slots.collector.collected_slots`)."""
        return collector.collected_slots(self.refs(sess), api_calls(sess.flow),
                                         self.view(sess, lang, question=""),
                                         self._caller_options(sess))

    def _caller_options(self, sess: Session) -> dict[str, tuple[str, ...]]:
        """The caller's own options per choice slot: the card's in the confirm flow."""
        if (sess.flow or {}).get("kind") == "confirm":
            return {CARD_SLOT: self.caller_cards(sess)}
        return {}

    def snapshot(self, st: CallState, sess: Session, slot: str, *,
                 owned: frozenset[str] = frozenset()) -> FlowSnapshot:
        """The flow as the collector sees it for an answer to ``slot``: names, flags and counts, and
        the pending follow-up with its value unsealed (the caller is answering it). The order a
        question with nothing pending listed options in is read once, here."""
        flow = sess.flow if sess.flow is not None else {}
        return self._snapshot(sess, slot, owned=owned, listed=flow.pop("listed", None),
                              pending=self.pending(st, flow))

    def partial_snapshot(self, sess: Session, slot: str) -> FlowSnapshot:
        """The flow as a partial result for ``slot`` sees it: as :meth:`snapshot`, but read-only, so
        the order a question listed options in stays for the final answer, and with the pending
        follow-up's value left sealed, since a partial is never answered with it."""
        flow = sess.flow if sess.flow is not None else {}
        raw = flow.get("pending")
        # With a follow-up pending only its own order counts; an unreadable one lists nothing.
        return self._snapshot(sess, slot, listed=None if isinstance(raw, Mapping) else flow.get("listed"),
                              pending=_pending_of(raw, None))

    def _snapshot(self, sess: Session, slot: str, *, listed: object, pending: Pending | None,
                  owned: frozenset[str] = frozenset()) -> FlowSnapshot:
        flow = sess.flow if sess.flow is not None else {}
        kind = flow.get("kind")
        kind = kind if isinstance(kind, str) else ""
        rec = listed
        listed_by: dict[str, tuple[str, ...]] = {}
        if isinstance(rec, Mapping) and isinstance(rec.get("slot"), str):
            values = _valid_listed(rec.get("values"))
            if values:
                listed_by[rec["slot"]] = values
        raw_tries = flow.get("tries")
        tries = ({k: int(v) for k, v in raw_tries.items() if isinstance(k, str)}
                 if isinstance(raw_tries, Mapping) else {})
        strikes = flow.get("earlier_strikes", 0)
        modes = flow.get("modes")
        raw_tool = flow.get("tool")
        tool = raw_tool if isinstance(raw_tool, str) else None
        return FlowSnapshot(
            flow=kind, slot=slot,
            use=(collector.resolve_use(self.fd.d.policy.uses(), kind, slot, tool)
                 or collector.use_id(kind, slot)),
            collected=self.refs(sess), api_calls=api_calls(flow), tries=tries,
            earlier_strikes=int(strikes) if isinstance(strikes, (int, float)) else 0,
            pending=pending, owned=owned,
            caller_options=self._caller_options(sess),
            repeats=int(flow.get("repeats", 0) or 0),
            modes=dict(modes) if isinstance(modes, Mapping) else {}, listed=listed_by, tool=tool)

    def resolver_texts(self, lang: str, today: date, settings: tuple[SlotSettings, ...]) -> ResolverTexts:
        """The resolver's catalog text for ``lang``, read again only when what it depends on changes:
        the catalog instance or its :attr:`~owlbank.catalog.PromptCatalog.generation`, the day (date
        examples are checked against it) and the policy's choice options. A problem is logged once
        per read, by catalog key and index, never with the text."""
        cat = self.fd.d.catalog
        options = choice_option_values(settings)
        key: tuple[object, ...] = (cat, cat.generation, today, options)
        hit = self._texts.get(lang)
        if hit is not None and hit[0] == key:
            return hit[1]
        texts, problems = catalog_texts(cat, lang, today=today, choice_options=options)
        for problem in problems:   # catalog keys and indexes only, never the text
            obs.emit(log, logging.ERROR, "resolver_text_invalid", problem=problem)
        self._texts[lang] = (key, texts)
        return texts

    def view(self, sess: Session, lang: str, *, question: str) -> CollectView:
        """What the collector reads that the front door renders: the question as the caller heard
        it, catalog texts by key, each choice slot's options in ``lang``, the policy."""
        from .app import MAX_REPEATS

        fd = self.fd
        cat = fd.d.catalog
        policy = fd.d.policy
        settings = {n: policy.slot(n) for n in policy.slots()}
        keys = {k for s in settings.values()
                for k in [s.decl.label_key, *(o["label_key"] for o in s.decl.options())] if k}
        today = date.fromtimestamp(fd._now())
        texts = self.resolver_texts(lang, today, tuple(settings.values()))
        return CollectView(
            question_text=question,
            labels={k: cat.text(k, lang) for k in keys if k in cat.keys},
            option_views={n: self.option_views(s, lang) for n, s in settings.items()
                          if collector.lists_options(s)},
            command_words=cat.commands(lang), today=today, resolver_texts=texts,
            budget_ms=policy.slot_resolution.resolver_budget_ms,
            policy=SlotPolicyView(settings=settings, ceiling=fd.cfg.slot_mode_ceiling,
                                  accept_spoken_factors=fd.cfg.accept_spoken_factors,
                                  max_repeats=MAX_REPEATS, uses=policy.uses()),
            debug=fd.cfg.slot_debug)

    @staticmethod
    def answer(req: http.TwilioRequest, lang: str) -> Answer:
        p = req.params
        return Answer(digits=p.get("Digits") or None, speech=p.get("SpeechResult") or None,
                      confidence=_confidence(p), lang=lang,
                      finished_on_key=p.get("FinishedOnKey") == "#",
                      early_value=p.get(EARLY_VALUE) if EARLY_VALUE in p else None)

    def option_views(self, slot: SlotSettings, lang: str) -> tuple[OptionView, ...]:
        """A choice slot's policy options in ``lang``: catalog spoken name, aliases."""
        cat = self.fd.d.catalog
        out = []
        for o in slot.options:
            key = f"option.{slot.name}.{o.value}"
            name = cat.text(key, lang) if key in cat.keys else o.value
            aliases = o.aliases.get(lang) or o.aliases.get(lang.split("-")[0]) or ()
            out.append(OptionView(value=o.value, name=name, aliases=tuple(aliases), dtmf=o.dtmf))
        return tuple(out)

    # -- pending (sealed value)

    def pending(self, st: CallState, flow: Mapping[str, Any]) -> Pending | None:
        """The stored follow-up question with its value unsealed, as stored; whether it still
        applies is the collector's decision (:func:`~owlbank.slots.collector.effective_pending`).
        An unreadable one is dropped (fail safe)."""
        raw = flow.get("pending")
        if not isinstance(raw, Mapping):
            return None
        try:
            sealed = raw.get("sealed_value")
            value = (self.fd.d.sealer.unseal(sealed, call_sid=st.call_sid)
                     if isinstance(sealed, str) else None)
            return _pending_of(raw, value, strict=True)
        except (KeyError, TypeError, ValueError, UnsealError) as exc:
            obs.log_caught(log, "pending question unreadable", exc, operation="load_pending",
                           decision="asked_again")
            return None

    def store_pending(self, st: CallState, p: Pending | None) -> dict[str, Any] | None:
        if p is None:
            return None
        sealed = (self.fd.d.sealer.seal(p.sealed_value, call_sid=st.call_sid)
                  if p.sealed_value is not None else None)
        # A question listing options reads them in its candidates' order (the dialog builds
        # its follow-ups without the order; it is copied here).
        listed = p.listed or (p.candidates if p.kind in LISTING_KINDS else ())
        return {"kind": p.kind, "slot": p.slot, "option": p.option,
                "candidates": list(p.candidates), "sealed_value": sealed, "listed": list(listed)}

    # -- one answer

    def _log(self, req: http.TwilioRequest, st: CallState, fields: SlotLogFields,
             res: Resolution, *, gather_ms: int | None = None) -> None:
        """``factor_answer`` and ``slot_trace`` (log; written together, with the request's
        ``timings_ms`` on the first, when it ends) and ``slot_resolution`` (journal), from the
        collector's fields. The value only for a non-sensitive slot, and in the log line only when
        the slot isn't a login factor either; the redacted speech only in the log line. The trace
        line is every field of ``fields.trace_fields()``, plus, with debug content on, the
        resolution's :meth:`_debug_fields`; nothing else here reads it."""
        slot = self.fd._slot(fields.slot)
        value = {"value": res.value} if res.value is not None and not slot.sensitive \
            and res.match != "correction" else {}
        logged_value = {} if slot.is_factor else value  # a login factor's never reaches the log
        line: dict[str, Any] = {"call_sid": st.call_sid, **fields.answer_fields(), **logged_value}
        if gather_ms is not None:
            line["gather_ms"] = gather_ms
        speech = self._speech(st, slot, res, req.params)
        if speech is not None:
            line["speech"] = speech      # This line only, never the journal event below
        trace = {"call_sid": st.call_sid, **fields.trace_fields(), **self._debug_fields(res)}
        if self.fd._timings is not None:
            self._answers.append((line, trace))   # written when the request ends (flush_answers)
        else:
            obs.emit(log, logging.INFO, "factor_answer", **line)
            obs.emit(log, logging.INFO, "slot_trace", **trace)
        # This answer's event; an applied correction writes its own as well (_log_correction).
        self.fd._log_event(st.call_sid, {**fields.event_fields(), **value})

    def _debug_fields(self, res: Resolution) -> dict[str, Any]:
        """The ``slot_trace`` debug fields of one answer: ``debug: true`` with the resolver's request
        payload, the caller's words and the model's raw reply, when debug content is on and the
        resolver was called for it; otherwise none. Checked against the setting here as well as by
        the collector, so a resolver that returns debug content unasked never gets it logged."""
        dbg = res.debug
        if not self.fd.cfg.slot_debug or not isinstance(dbg, Mapping):
            return {}
        # Three top-level fields, not one object: the log handler truncates containers nested six
        # deep, which the reply's tool input would reach one level further down.
        return {"debug": True, "debug_request": dbg.get("request"),
                "debug_utterance": dbg.get("utterance"), "debug_reply": dbg.get("reply")}

    def _speech(self, st: CallState, slot: SlotSettings, res: Resolution,
                p: Mapping[str, str]) -> str | None:
        """``factor_answer.speech``: ``None`` with ``speechLog`` off or no ``SpeechResult``
        (keypad input is not speech). Otherwise the text the agent would get (9.2(a)): the
        turn's ``utterance_for_ai``, built by the engine from the same resolution, so a value found
        by the model is a placeholder too, and so is a sensitive correction target's and, in
        another slot's re-ask, the interrupted sensitive slot's (:func:`hide_interrupted`). Without
        one, a sensitive slot's words go through :func:`placeholder_text` with no value, which
        replaces every number run that could hold it (fail closed). A login factor that isn't
        marked sensitive (the seed's ZIP) is never logged as said either, whatever the settings:
        its text goes through :func:`placeholder_text` with the value and every number run
        replaced, since the engine leaves its words unchanged. With ``speechLogRedaction`` on,
        the text then passes the transcript redaction for the call's language; any failure gives
        :data:`SPEECH_WITHHELD`, whatever ``on_failure`` says. The exact-value scrub of the log
        handler still applies to the line."""
        cfg = self.fd.cfg
        said = p.get("SpeechResult") or ""
        if not cfg.speech_log or not said.strip():
            return None
        text = res.utterance_for_ai
        if text is None:
            text = placeholder_text(said, slot, None, every_run=True) if slot.sensitive else said
        if slot.is_factor and not slot.sensitive:
            text = self._factor_text(text, slot, res.value)
        if not cfg.speech_log_redaction:
            return text
        with self.fd._span("speech_redact"):
            try:
                return self.fd.d.pii.text(SURFACE_SPEECH_LOG, text, language=st.language,
                                          withheld=SPEECH_WITHHELD, on_failure=ON_FAILURE_WITHHOLD)
            except Exception as exc:  # a guard bug is a failure too: never the unredacted text
                obs.log_caught(log, "speech log redaction failed", exc, operation="speech_redact",
                               decision="withhold")
                return SPEECH_WITHHELD

    def _factor_text(self, text: str, slot: SlotSettings, value: str | None) -> str:
        """``text`` with every number run and ``value`` replaced by ``slot``'s placeholder, for a
        login factor whose words the engine leaves unchanged. Placeholders already in the text
        (another slot's, :func:`hide_interrupted`) are kept as they are; if one goes missing, the
        whole text is the placeholder (fail closed)."""
        names = "|".join(re.escape(n) for n in {*self.fd.d.policy.slots(), slot.name})
        token_re = re.compile(rf"\[(?:{names})\]")
        kept = token_re.findall(text)
        out = placeholder_text(token_re.sub(_KEPT, text), slot, value, every_run=True)
        if out.count(_KEPT) != len(kept):
            return f"[{slot.name}]"
        restored = iter(kept)
        return re.sub(_KEPT, lambda _m: next(restored), out)

    # -- the factor flows (login, stepup)

    def factor(self, req: http.TwilioRequest, st: CallState, sess: Session, name: str) -> str:
        fd = self.fd
        flow = sess.flow or {}
        slot = fd._slot(name)
        lang = st.language
        owned = frozenset(n for n in fd.d.policy.slots() if fd.d.policy.slot(n).is_factor)
        snap = self.snapshot(st, sess, slot.name, owned=owned)
        bare = self.view(sess, lang, question="")
        pending = collector.effective_pending(snap, bare.policy.settings)
        answered = fd._slot(pending.slot) if pending is not None and pending.slot != slot.name else slot
        question = self.question_text(answered, pending, lang, named=_named_of(sess), sess=sess)
        gather_ms = fd._gather_ms(flow)
        with fd._span("resolve"):
            step = collector.collect(self.answer(req, lang), snap, replace(bare, question_text=question),
                                     resolver=fd.d.resolver)
        self._take(st, sess, step)
        self._log(req, st, step.log, step.resolution, gather_ms=gather_ms)
        # Generated wording only for the slot asked and answered, in its own mode.
        said = Said(step.mode, step.output, flow.get("kind")) if answered.name == slot.name else None
        return self.execute(req, st, sess, slot, step, said=said)

    def _take(self, st: CallState, sess: Session, step: Step) -> None:
        """Apply a step's state change: the sensitive values said in this turn are registered first,
        then the dialog state is saved in the flow (the pending value sealed)."""
        fd = self.fd
        for name, value in step.delta.remember:
            fd._remember(st.call_sid, fd._slot(name), value)
        if step.log.generative_budget:
            # Out of time; whatever is asked next is the catalog's (no second call).
            self._fallback(st, step.log.flow, fd._slot(step.log.slot), "budget")
        d = step.delta.dialog
        if d is None or sess.flow is None:
            return
        sess.flow["tries"] = dict(d.tries)
        sess.flow["pending"] = self.store_pending(st, d.pending)
        sess.flow["earlier_strikes"] = d.earlier_strikes
        if d.repeats is not None:
            sess.flow["repeats"] = d.repeats

    def execute(self, req: http.TwilioRequest, st: CallState, sess: Session, slot: SlotSettings,
                step: Step, *, said: Said | None = None, tool: str | None = None) -> str:
        """Run a step's action through its flow's handler: :data:`FACTOR_HANDLERS` for ``login`` and
        ``stepup``, :data:`CONFIRM_HANDLERS` for the confirm flow of ``tool``. ``slot`` is the slot
        asked; ``said``: this answer's mode and resolver output, for the generative wording of an
        option question. The collector has already turned anything the flow can't change any more
        into a re-ask."""
        run = _Run(req, st, sess, slot, step, said, tool)
        table = FACTOR_HANDLERS if tool is None else CONFIRM_HANDLERS
        return table[type(step.action)](self, run, step.action)

    # -- the factor flows' handlers

    def _f_keypad_reminder(self, run: _Run, action: KeypadReminder) -> str:
        return self.fd._keypad_reminder(run.req, run.st, run.sess, run.slot)

    def _f_accept(self, run: _Run, action: Accept) -> str:
        if run.slot.name == PHONE_SLOT:   # keyed-in phone login: a claim, looked up
            return self.fd._claim_phone(run.req, run.st, run.sess, action.value)
        return self.fd._verify(run.req, run.st, run.sess, run.slot.name, action.value)

    def _f_question(self, run: _Run,
                    action: ReadBack | ConfirmOption | Disambiguate | NotAvailable) -> str:
        slot = run.slot
        lang = run.st.language
        flow = run.sess.flow or {}
        asked = slot if action.slot == slot.name else self.fd._slot(action.slot)
        if isinstance(action, ReadBack):
            item = self._read_back(action, lang)
        elif asked is slot:
            item = self.wording(run.st, slot, action, lang, run.said)
            _unlist_if_generated(flow, item)
        else:
            # A follow-up about the corrected slot: its own Gather, catalog wording only
            # (generated text is for the slot asked).
            if isinstance(action, NotAvailable):
                flow["named"] = action.named
            item = self._option_question(asked, action, lang)
        return self._follow_up(run.req, run.st, run.sess, asked, [item], run.pending)

    def _f_correction(self, run: _Run, action: ApplyCorrection) -> str:
        return self._apply_correction(run.req, run.st, run.sess, run.slot, action, run.step)

    def _f_reask(self, run: _Run, action: Reask) -> str:
        asked = run.slot if action.slot == run.slot.name else self.fd._slot(action.slot)
        return self._reask(run.req, run.st, run.sess, asked, action, run.pending, kind=_ask_kind(run.step))

    def _f_repeat(self, run: _Run, action: Repeat) -> str:
        return self._repeat(run.req, run.st, run.sess, run.slot, action, run.pending)

    def _f_command(self, run: _Run, action: Command) -> str:
        return self.fd._off_script(run.req, run.st, run.sess, action.kind,
                                   run.step.resolution.utterance_for_ai)

    def _f_intent_switch(self, run: _Run, action: IntentSwitch) -> str:
        return self.fd._off_script(run.req, run.st, run.sess, "intent_switch", action.utterance)

    def _f_give_up(self, run: _Run, action: GiveUp) -> str:
        return self.fd._give_up(run.req, run.st, run.sess, "unclear")

    def _not_in_flow(self, run: _Run, action: object) -> str:
        """An action the collector never gives this flow: an error, never a tool run or a stored
        value (fail closed)."""
        raise RuntimeError(f"slot action {type(action).__name__} outside its flow")

    def _read_back(self, action: ReadBack, lang: str) -> tuple[Any, Spoken]:
        """A read-back: the value in its type's spoken form, from the action."""
        if action.kind == "confirm_digits":
            return self.fd._say(action.key, lang, digits=action.spoken)
        return self.fd._say(action.key, lang, value=action.spoken)

    # -- corrections

    def _apply_correction(self, req: http.TwilioRequest, st: CallState, sess: Session,
                          slot: SlotSettings, action: ApplyCorrection, step: Step) -> str:
        """Replace the held value of ``action.target`` (sealed), remember it if sensitive
        (the old value stays registered), journal the correction, say the action's acknowledgement
        (``slot.corrected_sensitive`` names the label, never a value) and ask ``slot`` again
        (``action.then``; its try was counted by the dialog). Never a ``verify`` call."""
        fd = self.fd
        flow = sess.flow or {}
        lang = st.language
        sid = st.call_sid
        ts = fd._slot(action.target)
        if ts.sensitive:
            fd._remember(sid, ts, action.value)
        held = dict(flow.get("held") or {})
        held[ts.name] = fd.d.sealer.seal(action.value, call_sid=sid)
        flow["held"] = held
        flow["pending"] = None
        tries = step.delta.dialog.tries if step.delta.dialog is not None else {}
        self._log_correction(st, sess, ts, of=slot.name, value=action.value,
                             tries=int(tries.get(ts.name, 0)))
        if action.sensitive:
            label = fd.d.catalog.text(ts.decl.label_key, lang) if ts.decl.label_key else ""
            ack = fd._say(action.key, lang, label=label)
        else:
            ack = fd._say(action.key, lang, value=action.spoken)
        return self._reask(req, st, sess, slot, action.then, None, pre=[ack])

    def _log_correction(self, st: CallState, sess: Session, ts: SlotSettings, *,
                        of: str, value: str, tries: int) -> None:
        """The correction's own ``slot_resolution``: ``slot`` is the slot it
        changed, ``correction_of`` the slot being asked; the value only for a non-sensitive slot."""
        flow = sess.flow or {}
        modes = flow.get("modes")
        mode, doc = collector.mode_of(modes if isinstance(modes, Mapping) else {}, ts.name,
                                      self.fd.cfg.slot_mode_ceiling)
        extra = {} if ts.sensitive else {"value": value}
        self.fd._log_event(st.call_sid, {
            "type": "slot_resolution", "flow": flow.get("kind"), "slot": ts.name,
            "configured_mode": doc.get("configured"), "effective_mode": mode,
            "mode_source": doc.get("source"), "ceiling": self.fd.cfg.slot_mode_ceiling,
            "capped": doc.get("capped"), "match": "correction", "source": "model",
            "model": "ok", "asked": "none", "answer": "none", "correction": True,
            "correction_of": of, "tries": tries, **extra})

    # -- questions again

    def _no_answer(self, sess: Session, slot: SlotSettings, lang: str, kind: AskKind, **values: Any
                   ) -> tuple[Any, Spoken]:
        """What the use says after a silent or unclear answer (its ``noInput`` or ``noMatch`` prompt
        for the tries used so far; an unset one falls back to the next in
        :func:`~owlbank.slot_policy.prompt_for`'s chain)."""
        retry = tries_of(sess.flow or {}, slot.name)
        return self.fd._say(self._prompt_key_for(sess, slot, lang, kind=kind, retry=retry), lang, **values)

    def _reask(self, req: http.TwilioRequest, st: CallState, sess: Session, slot: SlotSettings,
               action: Reask, pending: Pending | None, *,
               pre: list[tuple[Any, Spoken]] | None = None, kind: AskKind = "noMatch") -> str:
        """The question again (the try was counted by the dialog): the slot's prompt, the use's
        ``noInput``/``noMatch`` prompt (for a choice slot, then the question unless it names the
        options itself), or for a yes/no follow-up ``slot.followup.no_match`` and the question.
        ``pending`` is the follow-up still open, if any; ``pre`` is spoken first (a correction's
        acknowledgement)."""
        fd = self.fd
        lang = st.language
        decl = slot.decl
        if action.key == "digits":
            c = decl.constraints
            length = c.get("length") or c.get("maxLength") or ""
            label = fd.d.catalog.text(decl.label_key, lang) if decl.label_key else ""
            items = [self._no_answer(sess, slot, lang, kind, length=length, label=label)]
        elif action.key == "prompt":
            items = [self.prompt(sess, slot, lang)]
        elif action.key == "choice":
            # The caller's options (the card: the cards on file), as today; the prompt that
            # follows lists them in the same order.
            if self._prompt_lists(sess, slot, lang):
                # The question names the options itself: ask it again, without a
                # "Please say …" that would list them twice in a row.
                items = [self.prompt(sess, slot, lang)]
            else:
                listed = self._names(slot, self.listed(sess, slot), lang)
                items = [self._no_answer(sess, slot, lang, kind, options=listed),
                         self.prompt(sess, slot, lang)]
        elif action.key == "yes_no":
            items = [self._no_answer(sess, slot, lang, kind)]
            if pending is not None:
                again = self._pending_question(slot, pending, lang, named=_named_of(sess))
                if again is not None:
                    items.append(again)
        else:
            # A yes/no follow-up's re-ask (``slot.followup.no_match``), then the follow-up again.
            items = [fd._say(action.key, lang)]
            if pending is not None:
                again = self._pending_question(slot, pending, lang, named=_named_of(sess))
                if again is not None:
                    items.append(again)
        items = [*(pre or []), *items]
        if pending is not None:
            return self._follow_up(req, st, sess, slot, items, pending)
        return fd._reprompt(req, st, sess, slot, self._keypad_menu(sess, slot, items, None, lang))

    def _repeat(self, req: http.TwilioRequest, st: CallState, sess: Session, slot: SlotSettings,
                action: Repeat, pending: Pending | None) -> str:
        """``repeat`` with no try used: the pending follow-up about ``action.slot`` again; when it
        can't be said again, a follow-up about another slot is dropped and the slot asked hears its
        own question."""
        fd = self.fd
        lang = st.language
        asked = slot if action.slot == slot.name else fd._slot(action.slot)
        if pending is not None:
            again = self._pending_question(asked, pending, lang, named=_named_of(sess))
            if again is not None:
                return self._follow_up(req, st, sess, asked, [again], pending)
            if asked is not slot and sess.flow is not None:
                sess.flow["pending"] = None   # the correction is dropped; the slot asked resumes
        return fd._reprompt(req, st, sess, slot, [self.prompt(sess, slot, lang)])

    def _follow_up(self, req: http.TwilioRequest, st: CallState, sess: Session, slot: SlotSettings,
                   items: list[tuple[Any, Spoken]], p: Pending | None) -> str:
        """A follow-up question ``p`` about ``slot``: its Gather follows the slot's settings
        (``keypad_only``, ``barge_in``, Path B); a yes/no follow-up listens for a yes or no (no
        digit count, the confirmation's speech timeout), and a keypad-only slot hears its keypad
        menu (a choice question: the options with their keys)."""
        fd = self.fd
        lang = st.language
        yes_no = p is not None and p.kind in _YES_NO_FOLLOW_UPS
        if gather_input(slot, fd.cfg.accept_spoken_factors).keypad_only and yes_no:
            items = [*items, fd._say("slot.keypad_yes_no", lang)]
        elif not yes_no:
            items = self._keypad_menu(sess, slot, items,
                                      p.candidates if p is not None and p.candidates else None, lang)
        return fd._reprompt(req, st, sess, slot, items, follow_up=yes_no)

    def _keypad_menu(self, sess: Session, slot: SlotSettings, items: list[tuple[Any, Spoken]],
                     values: Sequence[str] | None, lang: str) -> list[tuple[Any, Spoken]]:
        """``items`` and, for a keypad-only choice slot, its keypad menu: ``slot.keypad_choice``
        over ``slot.keypad_option`` per option (``values``, else the caller's options), each with
        the key the keypad parse gives it (an explicit ``dtmf``, else its position among the
        caller's options). Any other slot: ``items`` unchanged."""
        fd = self.fd
        if (not collector.lists_options(slot)
                or not gather_input(slot, fd.cfg.accept_spoken_factors).keypad_only):
            return items
        caller = self.listed(sess, slot) or tuple(o.value for o in slot.options)
        keys = _keypad_keys(slot, caller)
        shown = [v for v in (values or caller) if v in keys]
        if not shown:
            return items
        cat = fd.d.catalog
        menu = ", ".join(cat.text("slot.keypad_option", lang, digit=keys[v],
                                  option=self._name(slot, v, lang)) for v in shown)
        return [*items, fd._say("slot.keypad_choice", lang, menu=menu)]

    # -- question texts (catalog only)

    def question_text(self, slot: SlotSettings, pending: Pending | None, lang: str, *,
                      sess: Session, named: str | None = None) -> str:
        """The question for the resolver. A read-back (digits or a value) holds the value it reads
        back, so the resolver gets the slot's prompt with the pending kind instead. A choice slot's
        prompt names its options as the caller heard them."""
        fd = self.fd
        if pending is not None and pending.kind not in _READ_BACKS:
            again = self._pending_question(slot, pending, lang, named=named)
            if again is not None:
                return again[1].text
        key = self._prompt_key_for(sess, slot, lang)
        if collector.lists_options(slot):
            values = self._prompt_values(sess, slot)
            return fd.d.catalog.text(key, lang,
                                     options=self._prompt_options(sess, slot, values, lang))
        return fd.d.catalog.text(key, lang)

    def _prompt_key_for(self, sess: Session, slot: SlotSettings, lang: str, *,
                        kind: AskKind = "initial", retry: int = 0) -> str:
        """The catalog key to ask ``slot`` with in the flow in progress: the prompt its use gives
        for ``kind`` and ``retry`` (:func:`~owlbank.slot_policy.prompt_for`), as the ``.keypad``
        twin when the slot is keypad-only. A key the catalog lacks in ``lang`` is skipped with an
        ERROR naming the use and key: the same kind's earlier retry, then ``initial``."""
        fd = self.fd
        use = fd._use(sess, slot)
        want = prompt_for(use, kind, retry)
        chain = [want, *(prompt_for(use, kind, r) for r in range(retry - 1, 0, -1)), use.prompts.initial]
        cat = fd.d.catalog
        key = next((k for k in chain if cat.has(k, lang)), want)
        for skipped in chain[:chain.index(key) if key in chain else 0]:
            obs.emit(log, logging.ERROR, "slot_prompt_missing", use=use.id, key=skipped, lang=lang,
                     decision="fall_back")
        keypad_only = gather_input(slot, fd.cfg.accept_spoken_factors).keypad_only
        return _prompt_key(keypad_only, cat, lang, key)

    def prompt(self, sess: Session, slot: SlotSettings, lang: str) -> tuple[Any, Spoken]:
        """The slot's own question (its use's ``initial`` prompt). A choice slot's names its options
        (``{options}``): in the confirm flow the card's are the caller's cards, each with "your",
        in policy order; that order is recorded for ordinals."""
        fd = self.fd
        key = self._prompt_key_for(sess, slot, lang)
        if not collector.lists_options(slot):
            return fd._say(key, lang)
        values = self._prompt_values(sess, slot)
        _set_listed(sess, slot, values)
        return fd._say(key, lang, options=self._prompt_options(sess, slot, values, lang))

    def _prompt_lists(self, sess: Session, slot: SlotSettings, lang: str) -> bool:
        """Whether the slot's own question names its options (``{options}`` in its template)."""
        if not collector.lists_options(slot):
            return False
        key = self._prompt_key_for(sess, slot, lang)
        try:
            return "{options}" in self.fd.d.catalog.template(key, lang)
        except Exception:  # noqa: BLE001 - a missing template: keep the no-match re-ask (fail safe)
            return False

    def _prompt_values(self, sess: Session, slot: SlotSettings) -> tuple[str, ...]:
        listed = self.listed(sess, slot)
        return listed if listed is not None else tuple(o.value for o in slot.options)

    def _prompt_options(self, sess: Session, slot: SlotSettings, values: tuple[str, ...],
                        lang: str) -> str:
        yours = self.listed(sess, slot) is not None      # the caller's own (the cards on file)
        return self._names(slot, values, lang,
                           possessive=_YOUR.get(lang_family(lang)) if yours else None)


    def _pending_question(self, slot: SlotSettings, p: Pending, lang: str, *,
                          named: str | None = None) -> tuple[Any, Spoken] | None:
        """The pending question again. ``named``: the option a not-available question named (the
        flow's ``named``); without it that question isn't repeated (its re-ask alone)."""
        fd = self.fd
        if p.kind == "confirm_digits":
            if p.sealed_value is None:
                return None
            return fd._say("slot.confirm_digits", lang,
                           digits=collector.spoken_value(slot, p.sealed_value, lang, self._today()))
        if p.kind == "confirm_value":
            if p.sealed_value is None:
                return None
            # A sensitive value is never read back: the follow-up is dropped and the slot asked
            # again, so no yes can confirm a value that was never spoken (fail closed).
            read = collector.read_back(slot, p.sealed_value, lang, self._today())
            return fd._say("slot.readback_value", lang, value=read) if read is not None else None
        if p.kind == "confirm_option" and p.option:
            return self._option_question(slot, ConfirmOption(slot.name, p.option), lang)
        if p.kind == "disambiguate":
            return self._option_question(slot, Disambiguate(slot.name, p.candidates), lang)
        if p.kind == "not_available_one" and p.option and named:
            return self._option_question(slot, NotAvailable(slot.name, named, (p.option,)), lang)
        return None

    def _today(self) -> date:
        return date.fromtimestamp(self.fd._now())

    def _name(self, slot: SlotSettings, value: str, lang: str) -> str:
        cat = self.fd.d.catalog
        key = f"option.{slot.name}.{value}"
        return cat.text(key, lang) if key in cat.keys else value

    def _names(self, slot: SlotSettings, values: tuple[str, ...] | None, lang: str, *,
               possessive: str | None = None) -> str:
        """The options' spoken names joined with ``label.or`` (``slot.disambiguate``'s list);
        ``possessive`` ("your") before each one."""
        vals = values if values is not None else tuple(o.value for o in slot.options)
        names = [self._name(slot, v, lang) for v in vals]
        if possessive:
            names = [f"{possessive} {n}" for n in names]
        if len(names) <= 1:
            return "".join(names)
        word = self.fd.d.catalog.text("label.or", lang) if "label.or" in self.fd.d.catalog.keys else "or"
        return f"{', '.join(names[:-1])} {word} {names[-1]}"

    def _option_question(self, slot: SlotSettings, action: Action, lang: str) -> tuple[Any, Spoken]:
        fd = self.fd
        if isinstance(action, ConfirmOption):
            return fd._say(action.key, lang, option=self._name(slot, action.option, lang))
        if isinstance(action, Disambiguate):
            return fd._say(action.key, lang, options=self._names(slot, action.candidates, lang))
        if isinstance(action, NotAvailable):
            return fd._say(action.key, lang, named=self._name(slot, action.named, lang),
                           option=self._name(slot, action.on_file[0], lang) if action.on_file else "",
                           options=self._names(slot, action.on_file, lang))
        raise TypeError(type(action).__name__)

    # -- generative wording

    def wording(self, st: CallState, slot: SlotSettings,
                action: ConfirmOption | Disambiguate | NotAvailable, lang: str,
                said: Said | None) -> tuple[Any, Spoken]:
        """The option question for ``action``: the model's ``say``, rendered, when this answer ran
        in ``generative`` on a slot that may be generative and the check accepts it;
        else the catalog template. A fallback logs ``generative_fallback`` once, with the reason
        and never the text; a timeout was logged as ``budget`` already. No second call."""
        fd = self.fd
        template = self._option_question(slot, action, lang)
        if (said is None or said.mode != "generative" or said.output is None
                or action.slot != slot.name or not collector.may_generate(slot)):
            return template      # not generative, or no resolver call on this answer
        out = said.output
        if out.outcome == "timeout":
            return template      # logged as ``budget`` when it happened
        allowed = _allowed(action)
        reason: str | None = generative.fallback_reason(
            out.say, lang, out.say_lang, slot=slot.name, allowed=allowed,
            catalog_has=fd.d.catalog.has)
        if reason is not None or out.say is None:   # an accepted text is present (``missing``)
            self._fallback(st, said.flow, slot, reason or "missing", asked=collector.asked_by(action))
            return template
        text = generative.render(out.say, slot.name, lang, fd.d.catalog)
        # The template stays with it, spoken instead if the response doesn't parse.
        return fd._say_generated(action.key, lang, text, template=template)

    def _fallback(self, st: CallState, flow: object, slot: SlotSettings, reason: str, *,
                  asked: str | None = None) -> None:
        """``generative_fallback``: names and the reason only, never the text."""
        extra = {"asked": asked} if asked is not None else {}
        obs.emit(log, logging.INFO, "generative_fallback", call_sid=st.call_sid,
                 flow=flow if isinstance(flow, str) else None, slot=slot.name, reason=reason,
                 decision="template", **extra)

    # -- the confirm flow: the card and the read-back

    def caller_cards(self, sess: Session) -> tuple[str, ...]:
        """The caller's cards, as the confirm flow froze them at its start (``flow["cards"]``, from
        the verified customer's record), restricted to the ``card`` slot's known options."""
        raw = (sess.flow or {}).get("cards")
        try:
            known = {o.value for o in self.fd.d.policy.slot(CARD_SLOT).options}
        except KeyError:
            return ()
        return tuple(v for v in raw if isinstance(v, str) and v in known) \
            if isinstance(raw, list) else ()

    def listed(self, sess: Session, slot: SlotSettings) -> tuple[str, ...] | None:
        """The options a choice question lists and keys: the caller's cards in the confirm flow;
        ``None`` (every option) otherwise."""
        if slot.name == CARD_SLOT and (sess.flow or {}).get("kind") == "confirm":
            return self.caller_cards(sess)
        return None

    def ask_card(self, req: http.TwilioRequest, st: CallState, sess: Session, *,
                 pre: list[tuple[Any, Spoken]]) -> str:
        """``prompt.card`` before the read-back: the AI gave no card, or a value that
        isn't a known card, and the caller holds two or more (never mapped to another). The
        question names the caller's cards in policy order (that order is the ordinals'). A
        choice Gather with the cards' spoken names and aliases as hints, in ``card``'s input
        settings, which may finish early."""
        fd = self.fd
        flow = sess.flow or {}
        lang = st.language
        slot = fd._slot(CARD_SLOT)
        flow.update(factor=CARD_SLOT, pending=None, repeats=0)
        sess.flow = flow
        fd._log_event(st.call_sid, {"type": "factor_asked", "factor": CARD_SLOT})
        items = [*pre, self.prompt(sess, slot, lang)]
        return fd._reprompt(req, st, sess, slot, self._keypad_menu(sess, slot, items, None, lang))

    def ask_not_available(self, req: http.TwilioRequest, st: CallState, sess: Session,
                          named: str, *, pre: list[tuple[Any, Spoken]]) -> str:
        """The AI named a known card the caller doesn't hold. The not-available
        question about it (``slot.not_available_one`` with one card on file, a yes/no follow-up;
        ``slot.not_available_many`` with several, listing them), never another card in its
        place. The AI's naming uses no try of the caller's."""
        fd = self.fd
        flow = sess.flow or {}
        lang = st.language
        slot = fd._slot(CARD_SLOT)
        cards = self.caller_cards(sess)
        if len(cards) == 1:
            p = Pending("not_available_one", slot.name, option=cards[0])
        else:
            p = Pending("not_available_many", slot.name, candidates=cards, listed=cards)
        flow.update(factor=CARD_SLOT, repeats=0, named=named, pending=self.store_pending(st, p))
        sess.flow = flow
        fd._log_event(st.call_sid, {"type": "factor_asked", "factor": CARD_SLOT})
        item = self._option_question(slot, NotAvailable(slot.name, named, cards), lang)
        return self._follow_up(req, st, sess, slot, [*pre, item], p)


    def confirm(self, req: http.TwilioRequest, st: CallState, sess: Session, tool: str) -> str:
        """An answer of the confirm flow of ``tool``: to the read-back (``slot#yes_no``) or a
        follow-up about the card corrected during it, or to the card question
        (``flow["factor"]`` is the card). The collector decides; this renders the question it is
        given, applies the step and runs its action (:data:`CONFIRM_HANDLERS`)."""
        fd = self.fd
        flow = sess.flow or {}
        lang = st.language
        on_card = flow.get("factor") == CARD_SLOT
        asked = fd._slot(CARD_SLOT if on_card else "yes_no")   # the read-back's settings: slot#yes_no
        snap = self.snapshot(st, sess, asked.name, owned=frozenset({CARD_SLOT}))
        bare = self.view(sess, lang, question="")
        pending = collector.confirm_pending(snap, bare.policy.settings)
        if pending is None and not on_card:
            question = fd._readback(st, tool)[1].text
        else:
            answered = fd._slot(pending.slot) if pending is not None else asked
            question = self.question_text(answered, pending, lang, named=_named_of(sess), sess=sess)
        with fd._span("resolve"):
            step = collector.collect(self.answer(req, lang), snap,
                                     replace(bare, question_text=question), resolver=fd.d.resolver)
        self._take(st, sess, step)
        self._log(req, st, step.log, step.resolution)
        # Generated wording only for the card question itself, not a follow-up during the read-back.
        said = Said(step.mode, step.output, flow.get("kind")) if on_card else None
        return self.execute(req, st, sess, asked, step, said=said, tool=tool)

    # -- the confirm flow's handlers

    def _c_execute(self, run: _Run, action: Execute) -> str:
        return self.fd._confirm_execute(run.req, run.st, run.sess, run.confirmed)

    def _c_cancel(self, run: _Run, action: Cancel) -> str:
        return self.fd._confirm_cancel(run.req, run.st, run.sess, run.confirmed, action.reason)

    def _c_interrupted(self, run: _Run, action: ConfirmInterrupted) -> str:
        return self.fd._confirm_interrupted(run.req, run.st, run.sess, run.confirmed,
                                            action.utterance)

    def _c_resume(self, run: _Run, action: Resume) -> str:
        return self.fd._confirm_ask(run.req, run.st, run.sess, [self.fd._readback(run.st, run.confirmed)])

    def _c_card_selected(self, run: _Run, action: Accept) -> str:
        """The caller's card: it replaces ``pending_tool.args.to`` and the payment is read back."""
        fd = self.fd
        if action.slot != CARD_SLOT:
            raise RuntimeError("a value accepted in the confirm flow is the card's only")
        st = fd._set_card(run.st, run.confirmed, action.value)
        record_collected(run.sess, CARD_SLOT, fd._slot(CARD_SLOT).decl.slot_type,
                         verified=False)   # correctable in the read-back
        return fd._confirm_readback(run.req, st, run.sess, run.confirmed)

    def _c_card_corrected(self, run: _Run, action: ApplyCorrection) -> str:
        """The card correction during the read-back: ``pending_tool.args.to`` is replaced
        (``callstate.mutate``), the correction journaled, ``slot.corrected`` said with the card's
        spoken name and the payment read back again."""
        fd = self.fd
        lang = run.st.language
        card = fd._slot(action.target)
        st = fd._set_card(run.st, run.confirmed, action.value)
        record_collected(run.sess, card.name, card.decl.slot_type, verified=False)
        tries = run.step.delta.dialog.tries if run.step.delta.dialog is not None else {}
        self._log_correction(st, run.sess, card, of=run.slot.name, value=action.value,
                             tries=int(tries.get(card.name, 0)))
        said = fd._say("slot.corrected", lang, value=self._name(card, action.value, lang))
        return fd._confirm_readback(run.req, st, run.sess, run.confirmed, pre=[said])

    def _c_card_question(self, run: _Run, action: ConfirmOption | Disambiguate | NotAvailable) -> str:
        """A question about the card, in the card's Gather. Only on the card question itself may
        its wording be generated."""
        flow = run.sess.flow or {}
        card = self.fd._slot(action.slot)
        if isinstance(action, NotAvailable):
            flow["named"] = action.named
        item = self.wording(run.st, card, action, run.st.language, run.said)
        _unlist_if_generated(flow, item)
        return self._follow_up(run.req, run.st, run.sess, card, [item], run.pending)

    def _c_reask(self, run: _Run, action: Reask) -> str:
        """The card asked again in its Gather, or the read-back after the re-ask's text."""
        fd = self.fd
        if action.slot == CARD_SLOT:
            return self._reask(run.req, run.st, run.sess, fd._slot(CARD_SLOT), action, run.pending,
                               kind=_ask_kind(run.step))
        return fd._confirm_ask(run.req, run.st, run.sess,
                               [self._no_answer(run.sess, fd._slot(action.slot), run.st.language, _ask_kind(run.step)),
                                fd._readback(run.st, run.confirmed)])

    def _c_repeat(self, run: _Run, action: Repeat) -> str:
        """The card's question again, with no try: on the card question its pending follow-up, else
        the question with its keypad menu; during the read-back the corrected card's follow-up, or
        its question, in the card's Gather."""
        fd = self.fd
        lang = run.st.language
        card = fd._slot(action.slot)
        p = run.pending
        if run.slot.name == card.name:
            again = self._pending_question(card, p, lang, named=_named_of(run.sess)) if p else None
            if p is not None and again is not None:
                return self._follow_up(run.req, run.st, run.sess, card, [again], p)
            items = [self.prompt(run.sess, card, lang)]
            return fd._reprompt(run.req, run.st, run.sess, card,
                                self._keypad_menu(run.sess, card, items, None, lang))
        again = (self._pending_question(card, p, lang, named=_named_of(run.sess))
                 if p is not None and p.kind != "correction_reask" else None)
        return self._follow_up(run.req, run.st, run.sess, card,
                               [again or self.prompt(run.sess, card, lang)], p)

    def save(self, sess: Session) -> None:
        self.fd._save(sess)


@dataclass(frozen=True, slots=True)
class Said:
    """One answer's mode and resolver output (``None``: not called), and the flow it was in: what
    :meth:`SlotFlow.wording` needs for an option question's generative wording."""

    mode: Mode
    output: ResolverOutput | None
    flow: object = None


@dataclass(frozen=True, slots=True)
class _Run:
    """One step being executed: the request, the call and session, the slot asked, the step, this
    answer's wording input and, in the confirm flow, the tool being confirmed."""

    req: http.TwilioRequest
    st: CallState
    sess: Session
    slot: SlotSettings
    step: Step
    said: Said | None
    tool: str | None

    @property
    def pending(self) -> Pending | None:
        """The follow-up the step leaves open."""
        d = self.step.delta.dialog
        return d.pending if d is not None else None

    @property
    def confirmed(self) -> str:
        """The tool the confirm flow confirms."""
        if self.tool is None:
            raise RuntimeError("a confirm action outside the confirm flow")
        return self.tool


_Handler = Callable[[SlotFlow, _Run, Any], str]

#: The factor flows' handler of every step action. The confirm flow's own actions never arrive
#: here; their handler is an error (fail closed: no tool runs from a factor flow).
FACTOR_HANDLERS: Mapping[type, _Handler] = {
    KeypadReminder: SlotFlow._f_keypad_reminder,
    Accept: SlotFlow._f_accept,
    ReadBack: SlotFlow._f_question,
    ConfirmOption: SlotFlow._f_question,
    Disambiguate: SlotFlow._f_question,
    NotAvailable: SlotFlow._f_question,
    ApplyCorrection: SlotFlow._f_correction,
    Reask: SlotFlow._f_reask,
    Repeat: SlotFlow._f_repeat,
    Command: SlotFlow._f_command,
    IntentSwitch: SlotFlow._f_intent_switch,
    GiveUp: SlotFlow._f_give_up,
    Execute: SlotFlow._not_in_flow,
    Cancel: SlotFlow._not_in_flow,
    ConfirmInterrupted: SlotFlow._not_in_flow,
    Resume: SlotFlow._not_in_flow,
}

#: The confirm flow's handler of every step action. The collector ends the flow itself on an
#: off-script turn (:class:`Cancel`, :class:`ConfirmInterrupted`), so the factor flows' command,
#: switch and give-up actions never arrive here; nor a read-back or a keypad reminder.
CONFIRM_HANDLERS: Mapping[type, _Handler] = {
    Execute: SlotFlow._c_execute,
    Cancel: SlotFlow._c_cancel,
    ConfirmInterrupted: SlotFlow._c_interrupted,
    Resume: SlotFlow._c_resume,
    Accept: SlotFlow._c_card_selected,
    ApplyCorrection: SlotFlow._c_card_corrected,
    ConfirmOption: SlotFlow._c_card_question,
    Disambiguate: SlotFlow._c_card_question,
    NotAvailable: SlotFlow._c_card_question,
    Reask: SlotFlow._c_reask,
    Repeat: SlotFlow._c_repeat,
    ReadBack: SlotFlow._not_in_flow,
    Command: SlotFlow._not_in_flow,
    IntentSwitch: SlotFlow._not_in_flow,
    GiveUp: SlotFlow._not_in_flow,
    KeypadReminder: SlotFlow._not_in_flow,
}


def _ask_kind(step: Step) -> AskKind:
    """``noInput`` for an answer with no keys and no words, else ``noMatch``."""
    log = step.log
    return "noInput" if log.digit_count == 0 and not log.speech_present else "noMatch"


def _pending_of(raw: object, value: str | None, *, strict: bool = False) -> Pending | None:
    """The stored follow-up question ``raw`` with ``value`` as its value. Unreadable: ``None``, or
    with ``strict`` the error, for the caller to log."""
    if not isinstance(raw, Mapping):
        return None
    try:
        return Pending(kind=raw["kind"], slot=str(raw["slot"]), option=raw.get("option"),
                       candidates=tuple(raw.get("candidates") or ()), sealed_value=value,
                       listed=tuple(raw.get("listed") or ()))
    except (KeyError, TypeError, ValueError):
        if strict:
            raise
        return None


def _valid_listed(vals: Any) -> tuple[str, ...]:
    """A stored listed order, or ``()`` when it isn't distinct non-empty strings (fail safe)."""
    if not isinstance(vals, list) or not all(isinstance(v, str) and v for v in vals) \
            or len(set(vals)) != len(vals):
        return ()
    return tuple(vals)


def _set_listed(sess: Session, slot: SlotSettings, values: Sequence[str]) -> None:
    """Record the order a question with nothing pending read ``slot``'s options in."""
    if sess.flow is not None:
        sess.flow["listed"] = {"slot": slot.name, "values": list(dict.fromkeys(values))}


def _unlist_if_generated(flow: Mapping[str, Any], item: tuple[Any, Spoken]) -> None:
    """A generated question's order isn't the candidates' (the model words it): nothing is listed,
    so no ordinal answers it (fail safe)."""
    from .app import GeneratedSpoken

    pending = flow.get("pending")
    if isinstance(item[1], GeneratedSpoken) and isinstance(pending, dict):
        pending["listed"] = []




def _allowed(action: ConfirmOption | Disambiguate | NotAvailable) -> tuple[str, ...]:
    """The options a generated question may name: a confirmation's option, a
    disambiguation's candidates, a not-available question's named option and the caller's
    options."""
    if isinstance(action, ConfirmOption):
        return (action.option,)
    if isinstance(action, Disambiguate):
        return tuple(action.candidates)
    return (action.named, *action.on_file)



def _named_of(sess: Session) -> str | None:
    """The option the last not-available question named (``flow["named"]``), if any."""
    named = (sess.flow or {}).get("named")
    return named if isinstance(named, str) else None


def _keypad_keys(slot: SlotSettings, caller: Sequence[str]) -> dict[str, str]:
    """Each caller option's keypad key, as the engine's keypad parse reads it: an explicit
    ``dtmf``, else its position among the caller's options without one."""
    explicit = {o.value: o.dtmf for o in slot.options if o.dtmf is not None}
    free = [v for v in caller if v not in explicit]
    return {v: explicit[v] if v in explicit else str(free.index(v) + 1) for v in caller}
