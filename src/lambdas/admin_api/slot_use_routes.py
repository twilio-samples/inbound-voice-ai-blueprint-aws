"""Slot-use routes: ``GET /slot-uses/{id}``, ``PUT /slot-uses/{id}`` and
``GET /slot-uses/{id}/resolver-prompt?lang=``.

A slot use (``login.zip``, ``confirm.make_payment``) is one place a slot is asked: its prompt set
(the catalog keys it asks with) and, optionally, its own resolver hint and worked examples, which
replace the slot's for this use. It is a separate resource from ``PUT /slots/{name}`` so the two
can't clash: each has its own item (``use#<id>``) and its own ``rev``.

**Same rules as seeding.** A ``PUT`` builds the ``slotUses`` section as it would be with the change
(every stored use, the changed one last) and runs :func:`owlbank.slot_policy.check_uses` over it
with the policy's slots and tools and the catalog's languages and texts, the check seeding runs;
every issue about the changed use is a 400 naming the first (``field``, ``message``) and listing
all (``issues``). So a hint over 300 characters or with four digits in a row, an example whose
answer the slot's type refuses, a key missing in a language or already used by another use, are
refused here exactly as the seed file's would be. The section-wide checks about other uses are not
this write's business. Uses are never created or removed here: only a use ``meta.uses`` lists and
that has an item can be edited, and its ``slot`` can't change.

**Writes** are one transaction of the item (``rev + 1``, conditional on the ``rev`` read) and its
audit entry (``policy#use#<id>``). ``PUT`` accepts ``prompts`` (the whole prompt set),
``resolverHint`` and ``resolverExamples`` (each ``null`` = remove the override); a field not sent
is left as it is. None of these fields is in :data:`.audit.SECURITY_FIELDS`: they change wording
and reading hints, never what a caller may do, and the code re-checks every resolved value against
the slot's rules and the caller's words. A hint or example edit does change the text the resolver
validation record hashes, so the response says ``needs_revalidation`` (the offline test then fails
until ``scripts/resolver_suite.py`` rewrites the record).

**Reseeding replaces run-time edits.** ``scripts/seed.py`` writes every ``use#<id>`` item whole
from ``data/policy.json`` (and a slot's resolver texts likewise, because the validation record
hashes them from the file), so an edit made through this route is overwritten by the next seed
run. Copy an edit that should last into the seed file. (Slot behaviour settings keep their
live values on a reseed; slot uses don't.)

``GET .../resolver-prompt`` returns the whole prompt the resolver gets for one use and language,
assembled by the resolver's own builders (:func:`owlbank.slots.resolver.system_text`,
:func:`~owlbank.slots.resolver.build_request`, :func:`~owlbank.slots.resolver.request_payload`)
so it can't drift from the live request: the fixed system text, the type's guidance, the language
notes, the hint, the type's default examples, the slot's or use's examples and a sample payload.
It holds only configured text and settings: no caller data, no token and no secret. The sample
payload has no collected slot, no pending question and no caller reply.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING, Any

from owlbank import catalog as catalog_mod
from owlbank import obs
from owlbank import policy as policy_mod
from owlbank.slot_policy import (
    USE_PREFIX,
    SlotSettings,
    UseCatalog,
    check_uses,
    effective_hint,
    load_use,
    parse_use,
)
from owlbank.slots import resolver as resolver_mod
from owlbank.slots.resolver_texts import (
    EXAMPLES_KEY_PREFIX,
    LANGUAGE_NOTES_KEY,
    catalog_texts,
    choice_option_values,
)
from owlbank.slots.types import OptionView, ResolveContext
from owlbank.slots.types.registry import REGISTRY
from owlbank.store import Expect, Store, TransactionCancelled, TxPut

from . import audit
from .audit import AuditClock
from .config import TAKES_EFFECT_S
from .config_routes import (
    AGENT_PREFIX,
    NEW_KEY_PREFIXES,
    RESOLVER_PREFIX,
    _only_keys,
    _rev,
    _rev_of_body,
    protected_reason,
)
from .http import ApiError, Caller

if TYPE_CHECKING:
    from .slot_routes import SlotRoutes

log = logging.getLogger(__name__)

REV = policy_mod.REV_ATTR
_USE_ID = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*")
_LANG = re.compile(r"[a-z]{2,3}(?:-[A-Z]{2})?")
#: The fields ``PUT /slot-uses/{id}`` may change (``slot`` may be sent only if unchanged).
USE_EDIT_FIELDS: tuple[str, ...] = ("prompts", "resolverHint", "resolverExamples")
#: ``null`` removes the override.
_NULLABLE: tuple[str, ...] = ("resolverHint", "resolverExamples")
#: What the console says about an edit of resolver text.
REVALIDATION: Mapping[str, str] = {
    "record": "data/resolver_validation.json",
    "command": "scripts/resolver_suite.py",
    "message": ("Hints and examples are prompt text the resolver validation record hashes: after an "
                "edit the offline test fails, and seeding refuses it, until a passing "
                "scripts/resolver_suite.py run rewrites the record."),
}
#: The text that stands in for the caller's reply in the sample payload.
SAMPLE_REPLY = "<the caller's reply>"


def use_pk(use_id: str) -> str:
    return audit.use_pk(use_id)


def _prompts_of(raw: object) -> dict[str, str]:
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)} \
        if isinstance(raw, Mapping) else {}


def summary(use_id: str, item: Mapping[str, Any] | None) -> dict[str, Any]:
    """One use as the console shows it, from its stored item: the prompt set and the overrides
    (configured text only). ``rev`` is the item's."""
    raw = item or {}
    hint = raw.get("resolverHint")
    examples = raw.get("resolverExamples")
    hint_doc = {k: v for k, v in hint.items() if isinstance(k, str) and isinstance(v, str)} \
        if isinstance(hint, Mapping) else {}
    example_doc = {k: v for k, v in examples.items() if isinstance(k, str) and isinstance(v, list)} \
        if isinstance(examples, Mapping) else {}
    return {"id": use_id, "rev": _rev(item), "slot": raw.get("slot") if isinstance(raw.get("slot"), str) else None,
            "prompts": _prompts_of(raw.get("prompts")),
            "resolverHint": hint_doc, "resolverExamples": example_doc,
            "hint_override": sorted(hint_doc), "examples_override": sorted(example_doc)}


def listed_uses(meta: Mapping[str, Any]) -> list[str]:
    """``meta.uses`` as the policy loader reads it (a malformed list counts as empty)."""
    listed = meta.get("uses")
    if not isinstance(listed, list) or not all(isinstance(n, str) and n for n in listed):
        return []
    return list(dict.fromkeys(listed))


def read_summaries(store: Store, meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every listed use that has an item, in ``meta.uses`` order."""
    out = []
    for use_id in listed_uses(meta):
        item = store.get("policy", {"pk": f"{USE_PREFIX}{use_id}"})
        if item is not None:
            out.append(summary(use_id, item))
    return out


def _raw(item: Mapping[str, Any] | None) -> dict[str, Any]:
    return {} if item is None else {k: v for k, v in item.items() if k not in ("pk", REV)}


class SlotUseRoutes:
    def __init__(self, store: Store, slots: SlotRoutes, *, clock: AuditClock, retention_days: int) -> None:
        self.store, self.slots, self.clock, self.retention_days = store, slots, clock, retention_days

    # ------------------------------------------------------------------ loading

    def _known(self, meta: Mapping[str, Any]) -> dict[str, SlotSettings]:
        """Every slot the front door can load, as it loads it."""
        out: dict[str, SlotSettings] = {}
        for name in self.slots._names(meta):
            settings, _ = self.slots._load(name, self.slots._item(name, meta), meta)
            if settings is not None:
                out[name] = settings
        return out

    def _target(self, use_id: str, meta: Mapping[str, Any]) -> dict[str, Any]:
        if not _USE_ID.fullmatch(use_id) or use_id not in listed_uses(meta):
            raise ApiError(404, "not_found", "no such slot use")
        item = self.store.get("policy", {"pk": f"{USE_PREFIX}{use_id}"})
        if item is None:
            raise ApiError(404, "not_found", "no such slot use")
        return item

    def _view(self, use_id: str, item: Mapping[str, Any], known: Mapping[str, SlotSettings]) -> dict[str, Any]:
        use, problems = load_use(use_id, _raw(item), slots=known)
        view = summary(use_id, item)
        slot = known.get(view["slot"] or "")
        view.update(loaded=use is not None, problems=[str(p) for p in problems],
                    slot_type=slot.decl.slot_type if slot else None,
                    slot_hint=dict(slot.resolver_hint) if slot else {})
        return view

    def get_use(self, use_id: str) -> dict[str, Any]:
        meta = self.slots._meta()
        item = self._target(use_id, meta)
        return {"use": self._view(use_id, item, self._known(meta)), "revalidation": dict(REVALIDATION),
                "takes_effect_s": TAKES_EFFECT_S}

    # ------------------------------------------------------------------ PUT

    def _catalog(self, cmeta: Mapping[str, Any]) -> UseCatalog:
        doc = self._catalog_doc()
        templates = {(e["key"], e["lang"]): e["text"] for e in doc.get("entries", [])
                     if isinstance(e.get("text"), str)}
        return UseCatalog(langs=self.slots._langs(cmeta), templates=templates)

    def _catalog_doc(self) -> dict[str, Any]:
        try:
            return catalog_mod._doc_from_store(self.store)
        except catalog_mod.CatalogError:
            raise ApiError(503, "not_seeded", "the catalog table has no meta item") from None

    def _issues(self, use_id: str, new_raw: Mapping[str, Any], meta: Mapping[str, Any],
                known: Mapping[str, SlotSettings], cmeta: Mapping[str, Any]) -> list[Any]:
        """Every :func:`check_uses` issue about this use, over the section with the change; the
        changed use goes last so a key it shares with another use is reported on it."""
        section: dict[str, Any] = {}
        for other in listed_uses(meta):
            if other != use_id:
                section[other] = _raw(self.store.get("policy", {"pk": f"{USE_PREFIX}{other}"})) or None
        section[use_id] = dict(new_raw)
        tools = [t for t in meta.get("tools") or [] if isinstance(t, str)]
        issues = check_uses(section, slots=known, tools=tools, factors=(), levels={},
                            catalog=self._catalog(cmeta))
        item = f"{USE_PREFIX}{use_id}"
        return [i for i in issues if i.field == item or i.field.startswith(f"{item}.")]

    @staticmethod
    def _guard_prompt_keys(use_id: str, old_raw: Mapping[str, Any], new_raw: Mapping[str, Any],
                           meta: Mapping[str, Any]) -> None:
        """A prompt-set edit can't reach text the console protects. A confirm use's prompts stay
        as seeded (its ``initial`` is the spoken read-back of a payment or transfer, exempt from
        the placeholder check); any other use can't point at a protected read-back, a model
        instruction, resolver text or a mask phrase, none of which are written to be asked."""
        if old_raw.get("prompts") == new_raw.get("prompts"):
            return
        if use_id.startswith("confirm."):
            raise ApiError(400, "invalid", "a confirm use's prompts are changed only by a seed",
                           field=f"{USE_PREFIX}{use_id}.prompts")
        tools = [t for t in meta.get("tools") or [] if isinstance(t, str)]
        prompts = new_raw.get("prompts")
        before = old_raw.get("prompts")
        was = set(before.values()) if isinstance(before, Mapping) else set()
        keys = ([v for v in prompts.values() if isinstance(v, str) and v not in was]
                if isinstance(prompts, Mapping) else [])
        for key in keys:
            if (protected_reason(key, tools) is not None
                    or key.startswith((AGENT_PREFIX, RESOLVER_PREFIX, *NEW_KEY_PREFIXES))):
                raise ApiError(400, "invalid", f"the key {key} can't be used as a prompt of a use",
                               field=f"{USE_PREFIX}{use_id}.prompts")

    def put_use(self, caller: Caller, use_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        _only_keys(body, {"rev", "slot", *USE_EDIT_FIELDS})
        rev = _rev_of_body(body)
        updates = {f: body[f] for f in USE_EDIT_FIELDS if f in body}
        if not updates:
            raise ApiError(400, "invalid", f"nothing to update: send any of {list(USE_EDIT_FIELDS)}")
        meta = self.slots._meta()
        item = self._target(use_id, meta)
        if "slot" in body and body["slot"] != item.get("slot"):
            raise ApiError(400, "invalid", "a use's slot can't be changed", field="slot")
        if _rev(item) != rev:
            raise self._conflict(use_id, meta)
        cmeta = self.slots._catalog_meta()
        if cmeta is None:
            raise ApiError(503, "not_seeded", "the catalog table has no meta item")
        known = self._known(meta)
        old_raw = _raw(item)
        new_raw = {**old_raw, **updates}
        for f in _NULLABLE:
            if f in new_raw and new_raw[f] is None:
                del new_raw[f]
        self._guard_prompt_keys(use_id, old_raw, new_raw, meta)
        issues = self._issues(use_id, new_raw, meta, known, cmeta)
        if issues:
            raise ApiError(400, "invalid", issues[0].message, field=issues[0].field,
                           extra={"issues": [i.to_doc() for i in issues]})
        new = parse_use(use_id, new_raw, slots=known, langs=self.slots._langs(cmeta) or None,
                        tools=[t for t in meta.get("tools") or [] if isinstance(t, str)])
        new_doc = new.to_doc()
        changes = audit.diff(old_raw, new_doc, USE_EDIT_FIELDS)
        if not changes:
            return {"changed": False, "use": self._view(use_id, item, known),
                    "needs_revalidation": False, "revalidation": dict(REVALIDATION)}
        new_rev = rev + 1
        new_item = {"pk": f"{USE_PREFIX}{use_id}", **new_doc, REV: new_rev}
        entry = audit.entry(pk=use_pk(use_id), action="update", kind="slot_use", target_id=use_id,
                            actor=caller, changes=changes, security_change=False,
                            now=self.clock.now(), suffix=self.clock.suffix(),
                            retention_days=self.retention_days, rev=new_rev)
        try:
            self.store.transact_write([TxPut("policy", new_item, Expect(REV, rev, absent_as=0)),
                                       TxPut(audit.AUDIT_TABLE, entry, "not_exists")])
        except TransactionCancelled:
            raise self._conflict(use_id, meta) from None
        fields = [c["field"] for c in changes]
        obs.emit(log, logging.INFO, "admin_config_write", action="update", target_kind="slot_use",
                 target_id=use_id, actor_sub=caller.sub, rev=new_rev, security_change=False, fields=fields)
        stale = any(f in ("resolverHint", "resolverExamples") for f in fields)
        return {"changed": True, "audit": {"pk": entry["pk"], "sk": entry["sk"]},
                "takes_effect_s": TAKES_EFFECT_S, "security_change": False,
                "use": self._view(use_id, new_item, known),
                "needs_revalidation": stale, "revalidation": dict(REVALIDATION)}

    def _conflict(self, use_id: str, meta: Mapping[str, Any]) -> ApiError:
        item = self.store.get("policy", {"pk": f"{USE_PREFIX}{use_id}"}) or {}
        return ApiError(409, "conflict", "the slot use changed since it was read",
                        extra={"current": self._view(use_id, item, self._known(meta))})

    # ------------------------------------------------------------------ resolver prompt

    def resolver_prompt(self, use_id: str, lang: str | None) -> dict[str, Any]:
        """The whole resolver prompt for one use and language. Settings and configured text only."""
        meta = self.slots._meta()
        item = self._target(use_id, meta)
        cmeta = self.slots._catalog_meta()
        if cmeta is None:
            raise ApiError(503, "not_seeded", "the catalog table has no meta item")
        langs = self.slots._langs(cmeta)
        default = cmeta.get("defaultLanguage")
        if lang is None:
            lang = default if isinstance(default, str) and default in langs else (langs[0] if langs else "")
        if not isinstance(lang, str) or not _LANG.fullmatch(lang) or lang not in langs:
            raise ApiError(400, "invalid", f"lang must be one of {list(langs)}", field="lang")
        known = self._known(meta)
        use, _ = load_use(use_id, _raw(item), slots=known)
        if use is None:
            raise ApiError(409, "use_not_loaded", "the slot use can't be loaded; see its problems",
                           field=f"{USE_PREFIX}{use_id}")
        slot = known[use.slot]
        catalog = catalog_mod.PromptCatalog.from_dict(self._catalog_doc())
        texts, text_problems = catalog_texts(catalog, lang, today=date.today(),
                                             choice_options=choice_option_values(known.values()))
        question = catalog.template(use.prompts.initial, lang) if catalog.has(use.prompts.initial, lang) else ""
        names = self.slots.spoken_names(slot.name, [o.value for o in slot.options], cmeta)
        options = tuple(OptionView(value=o.value, name=names.get(o.value, {}).get(lang) or o.value,
                                   aliases=tuple(o.aliases.get(lang) or ()), dtmf=o.dtmf)
                        for o in slot.options)
        label = slot.decl.label_key
        labels = {label: catalog.template(label, lang)} if label and catalog.has(label, lang) else {}
        ctx = ResolveContext(question_text=question, labels=labels, commands={}, known_options=options,
                             caller_options=tuple(o.value for o in options), collected=(), pending=None,
                             budget_ms=0, resolver_texts=texts, use=use)
        req = resolver_mod.build_request(slot, ctx, lang=lang, utterance=SAMPLE_REPLY)
        t = REGISTRY[slot.decl.slot_type]
        hint_from = ("use" if lang in use.resolver_hint else "slot" if lang in slot.resolver_hint else None)
        examples_from = "use" if lang in use.resolver_examples else "slot" if lang in slot.resolver_examples else None
        type_key = f"{EXAMPLES_KEY_PREFIX}{slot.decl.slot_type}"
        meta_tools = [t_ for t_ in meta.get("tools") or [] if isinstance(t_, str)]

        def catalog_source(key: str) -> dict[str, Any]:
            return {"kind": "catalog", "key": key, "editable": protected_reason(key, meta_tools) is None,
                    "reason": protected_reason(key, meta_tools)}

        system = resolver_mod.system_text(False)
        guidance = t.guidance()
        parts = [
            {"name": "system_text", "text": system, "editable": False,
             "source": {"kind": "code"}},
            {"name": "type_guidance", "text": guidance, "editable": False, "source": {"kind": "code"}},
            {"name": "language_notes", "text": texts.language_notes, "editable": False,
             "source": catalog_source(LANGUAGE_NOTES_KEY)},
            {"name": "hint", "text": effective_hint(use, slot, lang) or "", "from": hint_from, "editable": True,
             "source": {"kind": "use" if hint_from == "use" else "slot",
                        "item": f"{USE_PREFIX}{use.id}" if hint_from == "use" else f"slot#{slot.name}",
                        "field": "resolverHint"}},
            {"name": "type_examples", "examples": [e.to_doc() for e in texts.type_examples.get(slot.decl.slot_type, ())],
             "included": slot.resolver_type_examples, "editable": False, "source": catalog_source(type_key)},
            {"name": "examples", "examples": [e.to_doc() for e in (use.resolver_examples.get(lang)
                                                                    or slot.resolver_examples.get(lang) or ())],
             "from": examples_from, "editable": True,
             "source": {"kind": "use" if examples_from == "use" else "slot",
                        "item": f"{USE_PREFIX}{use.id}" if examples_from == "use" else f"slot#{slot.name}",
                        "field": "resolverExamples"}},
        ]
        return {"id": use_id, "lang": lang, "slot": slot.name, "slot_type": slot.decl.slot_type,
                "system_text": system, "type_guidance": guidance, "parts": parts,
                "payload": resolver_mod.request_payload(req), "reply_placeholder": SAMPLE_REPLY,
                "text_problems": text_problems,
                "revalidation": dict(REVALIDATION)}
