"""Per-slot settings from the policy table, and the one validator for them.

Every slot the front door asks for has settings. A ``factors`` entry (``zip``, ``ssn4``, ``otp``)
takes its shape (slot type, constraints, keys, retries, ``endOfInputS``) from its factor
definition; any other slot (``yes_no``) carries its shape in its own item. Fields:

* ``sensitive`` (default ``false``): what the AI, the journal and the logs see.
  Allowed on every slot type.
* ``keypad_only`` (default ``false``) and ``barge_in`` (default ``true``): the
  Gather's shape.
* ``flow``: the owning flow of a non-factor slot (one of :data:`FLOWS`).
* ``declinable`` (default ``false``): the caller may decline the slot
  (a resolver ``decline`` or ``#`` alone on the keypad). Allowed on every slot. A
  non-boolean one loads as ``false`` (the slot keeps its behaviour).
* ``constraints``: checked by the registered type's ``check_constraints``.
* ``endOfInputS`` (shape): whole seconds of silence that end the answer, spoken or keyed. Twilio's
  ``<Gather>`` takes a positive integer number of seconds for both ``speechTimeout`` and
  ``timeout``, so nothing else is accepted. Absent, the deployment's timeouts apply.
* ``mode`` (absent = inherit from the flow, then ``slot_resolution.default_mode``): one of
  :data:`MODES`. ``generative`` only on a non-sensitive slot whose type declares its options.
* ``confirm`` (default ``when_inferred``): ``when_inferred`` | ``always`` | ``never``.
* ``options`` (only where the type declares options): the known options, each a ``value``
  (``[a-z][a-z0-9_]{0,31}``, unique), ``aliases`` per language and an optional keypad ``dtmf``.
  No normalized alias may belong to two options in one language; given the catalog's spoken
  names, no spoken name may either, and every option needs one in every catalog language.
* ``resolverHint`` (every slot): language -> a short note for the resolver on this slot, checked
  by :func:`owlbank.slots.resolver_texts.hint_problem`. A bad one is dropped.
* ``resolverExamples`` (every slot): language -> worked examples, sent after the type's defaults
  and checked against the slot's type and shape (:mod:`owlbank.slots.resolver_texts`). A bad
  example is dropped.
* ``resolverTypeExamples`` (default ``true``): ``false`` leaves the type's default examples out of
  this slot's requests. A non-boolean one loads as ``true``.

The ``slot_resolution`` item (:class:`ResolutionSettings`) holds ``default_mode``, the per-flow
overrides, ``generative_enabled`` and ``resolver_budget_ms``.

**One validator.** :func:`check` returns every :class:`Issue` with a slot item or the
``slot_resolution`` item. The three ways of reading configuration share it and differ only in how
they report:

* strict (seed file, cases file): :func:`parse_slot` and :func:`parse_slot_resolution` raise
  :class:`SlotPolicyError` for the first issue;
* lenient (the policy table at run time): :func:`load_slot` and :func:`load_slot_resolution` never
  raise. They return what the item loads as and every issue as a :class:`SlotPolicyError` whose
  message says what the field loaded as; the caller logs each at ERROR. Loading fails closed: a
  non-boolean ``sensitive``, ``keypad_only`` or ``barge_in`` loads as ``true``; a ``factors``
  entry with no item loads ``sensitive: true``; a bad shape (type, constraints, keys, retries)
  means the slot can't be loaded, so a flow that needs it ends as for an unknown slot; a bad
  ``mode`` loads ``deterministic`` (the error has ``mode_invalid`` set, so
  :mod:`owlbank.slots.modes` reports ``slot_mode_invalid``); a refused ``generative`` loads
  ``assisted``; a bad ``confirm`` loads ``always``; a bad option or conflicting alias is dropped;
  a bad ``endOfInputS`` is ignored (the deployment's timeouts apply);
* admin (``PUT /slots/{name}``): the API answers 400 listing every issue.

So the three agree on whether an item is valid. No message carries a setting's value, except that
a type's constraint message may quote the bad constraint (configuration, never caller data).

:func:`gather_input` decides the Gather's input for the front door and the admin API
alike.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, TypeGuard

from owlbank.catalog import PLACEHOLDER
from owlbank.slots import resolver_texts as _rtexts
from owlbank.slots.normalize import normalize
from owlbank.slots.types import Decl, ResolverExample
from owlbank.slots.types.base import SlotType
from owlbank.slots.types.registry import REGISTRY

#: The flows a non-factor slot may belong to (and the keys of ``slot_resolution.flows``).
FLOWS: tuple[str, ...] = ("login", "stepup", "confirm")

Mode = Literal["deterministic", "assisted", "generative"]
#: The modes, which is also their order: ``deterministic < assisted < generative``.
MODES: tuple[Mode, ...] = ("deterministic", "assisted", "generative")
ConfirmPolicy = Literal["when_inferred", "always", "never"]
CONFIRM_POLICIES: tuple[ConfirmPolicy, ...] = ("when_inferred", "always", "never")
ModeSource = Literal["slot", "flow", "default", "invalid"]
CapReason = Literal["ceiling", "generative_disabled", "type", "sensitive"]

#: ``slot_resolution`` defaults and the budget's range.
DEFAULT_MODE: Mode = "assisted"
DEFAULT_RESOLVER_BUDGET_MS = 2500
RESOLVER_BUDGET_MS_RANGE = (500, 4000)
RESOLUTION_FIELDS: tuple[str, ...] = ("default_mode", "flows", "generative_enabled", "resolver_budget_ms")

#: Option limits (validation).
OPTION_VALUE_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
OPTION_FIELDS: tuple[str, ...] = ("value", "aliases", "dtmf")
DTMF_KEYS: frozenset[str] = frozenset("0123456789")
MAX_OPTIONS = 20
MAX_ALIASES = 20
MAX_ALIAS_LEN = 64
MAX_LANG_LEN = 16

#: The three boolean settings, their defaults when absent, and the value an invalid one loads as.
SETTING_FIELDS: tuple[str, ...] = ("sensitive", "keypad_only", "barge_in")
SETTING_DEFAULTS: Mapping[str, bool] = {"sensitive": False, "keypad_only": False, "barge_in": True}
FAIL_CLOSED: Mapping[str, bool] = {"sensitive": True, "keypad_only": True, "barge_in": True}
#: May the caller decline the slot. Absent or invalid = ``false`` (unchanged behaviour).
DECLINABLE_FIELD = "declinable"

#: A non-factor slot's shape fields (a factor's live in its ``factors`` entry).
SHAPE_FIELDS: tuple[str, ...] = ("slotType", "constraints", "labelKey", "maxRetries", "endOfInputS")

#: ``mode`` and ``confirm`` on every slot item, ``options`` where the type declares its options.
PHASE2_FIELDS: tuple[str, ...] = ("mode", "confirm", "options")
#: The resolver's per-slot text and its switch, on every slot item.
RESOLVER_FIELDS: tuple[str, ...] = ("resolverHint", "resolverExamples", "resolverTypeExamples")
#: What a ``confirm`` that isn't valid loads as at run time: the strictest (every value read back).
CONFIRM_FAIL_CLOSED: ConfirmPolicy = "always"

_MSG_BOOL = "must be a boolean"


class SlotPolicyError(ValueError):
    """A slot item or field is invalid. ``field`` names the item and field (``slot#zip.sensitive``),
    never a value."""

    def __init__(self, field_name: str, message: str, *, mode_invalid: bool = False) -> None:
        super().__init__(f"{field_name}: {message}")
        self.field = field_name
        self.message = message
        #: A mode value that is missing where required, unknown or of the wrong type, loaded as
        #: ``deterministic``: :mod:`owlbank.slots.modes` reports ``slot_mode_invalid``.
        self.mode_invalid = mode_invalid


def is_mode(v: object) -> TypeGuard[Mode]:
    """``v`` is one of :data:`MODES` (a string; never a bool or a list that compares equal)."""
    return isinstance(v, str) and v in MODES


def mode_rank(m: Mode) -> int:
    """The position of ``m`` in :data:`MODES` (``deterministic`` = 0)."""
    return MODES.index(m)


@dataclass(frozen=True, slots=True)
class OptionDef:
    """One known option of a choice slot. The spoken name is catalog
    ``option.<slot>.<value>``; ``aliases`` maps a language to extra phrases; ``dtmf`` is the keypad
    key (default: the option's position among the caller's options)."""

    value: str
    aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    dtmf: str | None = None

    def to_doc(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"value": self.value}
        if self.aliases:
            doc["aliases"] = {lang: list(a) for lang, a in self.aliases.items()}
        if self.dtmf is not None:
            doc["dtmf"] = self.dtmf
        return doc


@dataclass(frozen=True, slots=True)
class ResolutionSettings:
    """The ``slot_resolution`` item."""

    default_mode: Mode = DEFAULT_MODE
    flows: Mapping[str, Mode] = field(default_factory=dict)
    generative_enabled: bool = False
    resolver_budget_ms: int = DEFAULT_RESOLVER_BUDGET_MS

    def to_doc(self) -> dict[str, Any]:
        """The item body (without ``pk``); :func:`parse_slot_resolution` reads it back."""
        return {"default_mode": self.default_mode,
                "flows": {f: {"mode": m} for f, m in self.flows.items()},
                "generative_enabled": self.generative_enabled,
                "resolver_budget_ms": self.resolver_budget_ms}


@dataclass(frozen=True, slots=True)
class SlotSettings:
    """One slot's settings."""

    name: str
    decl: Decl                 # shape: type, constraints, keys, max_retries
    is_factor: bool                # a ``factors`` entry (acceptSpokenFactors ceiling)
    sensitive: bool                # Absent = False; any slot type
    keypad_only: bool = False
    barge_in: bool = True
    flow: str | None = None        # owning flow of a non-factor slot
    # Slot modes
    mode: Mode | None = None       # None = inherit (flow, then default_mode)
    confirm: ConfirmPolicy = "when_inferred"
    options: tuple[OptionDef, ...] = ()  # choice only
    declinable: bool = False       # A resolver ``decline`` or ``*`` ends the flow
    # The resolver's per-slot text, by language (request payload only)
    resolver_hint: Mapping[str, str] = field(default_factory=dict)
    resolver_examples: Mapping[str, tuple[ResolverExample, ...]] = field(default_factory=dict)
    resolver_type_examples: bool = True

    def to_doc(self) -> dict[str, Any]:
        """The ``slot#<name>`` item body (without ``pk``); :func:`parse_slot` reads it back."""
        doc: dict[str, Any] = {}
        if not self.is_factor:
            d = self.decl
            doc["slotType"] = d.slot_type
            if d.constraints:
                doc["constraints"] = copy.deepcopy(dict(d.constraints))
            if d.label_key is not None:
                doc["labelKey"] = d.label_key
            doc["maxRetries"] = d.max_retries
            if d.end_of_input_s is not None:
                doc["endOfInputS"] = d.end_of_input_s
        doc.update(sensitive=self.sensitive, keypad_only=self.keypad_only, barge_in=self.barge_in)
        if self.flow is not None:
            doc["flow"] = self.flow
        if self.mode is not None:
            doc["mode"] = self.mode
        doc["confirm"] = self.confirm
        if self.options:
            doc["options"] = [o.to_doc() for o in self.options]
        if self.declinable:
            doc[DECLINABLE_FIELD] = True
        if self.resolver_hint:
            doc["resolverHint"] = dict(self.resolver_hint)
        if self.resolver_examples:
            doc["resolverExamples"] = {lang: _rtexts.example_docs(exs)
                                       for lang, exs in self.resolver_examples.items()}
        if not self.resolver_type_examples:
            doc["resolverTypeExamples"] = False
        return doc


@dataclass(frozen=True, slots=True)
class GatherInput:
    """What the slot's Gather accepts."""

    keypad_only: bool
    barge_in: bool


def gather_input(slot: SlotSettings, accept_spoken_factors: bool) -> GatherInput:
    """Effective keypad-only = ``keypad_only or (is_factor and not accept_spoken_factors)``. Shared by the
    front door and the admin API."""
    return GatherInput(keypad_only=slot.keypad_only or (slot.is_factor and not accept_spoken_factors),
                       barge_in=slot.barge_in)


# --------------------------------------------------------------------------- validation

#: What lenient loading does with a slot whose shape is invalid.
_CANT_LOAD = "the slot can't be loaded"
_IGNORED = "ignored"


@dataclass(frozen=True, slots=True)
class Issue:
    """One problem with a configuration item. ``field`` names the item and field
    (``slot#zip.sensitive``, ``factors.zip.constraints``), never a value; ``message`` says what is
    wrong; ``loaded_as`` says what lenient loading does instead (``ignored``, ``loaded as true
    (fail closed)``, ``the slot can't be loaded``). ``mode_invalid``: a mode value loaded as
    ``deterministic``, which :mod:`owlbank.slots.modes` reports as ``slot_mode_invalid``."""

    field: str
    message: str
    loaded_as: str = _IGNORED
    mode_invalid: bool = False

    def error(self, *, lenient: bool) -> SlotPolicyError:
        """The issue as strict mode raises it, or as lenient mode reports it (with what the field
        loaded as)."""
        msg = f"{self.message}; {self.loaded_as}" if lenient else self.message
        return SlotPolicyError(self.field, msg, mode_invalid=self.mode_invalid)

    def to_doc(self) -> dict[str, str]:
        """The admin API's form: field and message."""
        return {"field": self.field, "message": self.message}


@dataclass(frozen=True, slots=True)
class CatalogView:
    """What :func:`check` reads from the prompt catalog. ``langs``: the configured languages,
    which an alias must be in (``None``: any language, and aliases are checked for conflicts in
    every language they use). ``spoken_names``: for the slot checked, each option value's catalog
    ``option.<slot>.<value>`` text per language; when given, every option needs a text in every
    language of ``langs`` and no spoken name may equal another option's alias (``None``: not
    checked, as at run time)."""

    langs: tuple[str, ...] | None = None
    spoken_names: Mapping[str, Mapping[str, str]] | None = None


def _item(name: str) -> str:
    return f"slot#{name}"


def declares_options(t: SlotType) -> bool:
    """The type's slots list their own options, so a slot item may carry ``options`` and the model
    may word its follow-ups."""
    return t.declares_options


def _end_of_input(where: str, shape: Mapping[str, Any]) -> tuple[int | None, list[Issue]]:
    """``endOfInputS``: absent, or a positive whole number of seconds (Twilio's ``speechTimeout``
    and ``timeout`` take nothing else)."""
    v = shape.get("endOfInputS")
    if v is None:
        return None, []
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        return None, [Issue(f"{where}.endOfInputS", "must be a positive whole number of seconds",
                            "ignored; the deployment's timeouts apply")]
    return v, []


def _decl(shape: Mapping[str, Any], *, where: str, registry: Mapping[str, SlotType]
          ) -> tuple[Decl | None, SlotType | None, list[Issue]]:
    """The declaration from a shape (a factor definition or a non-factor item), its registered
    type and every issue. The declaration is ``None`` when the shape is invalid; the type is
    known whenever ``slotType`` names a registered type. ``where`` prefixes the field names."""
    slot_type = shape.get("slotType")
    if not isinstance(slot_type, str) or slot_type not in registry:
        return None, None, [Issue(f"{where}.slotType", f"must be one of {list(registry)}", _CANT_LOAD)]
    t = registry[slot_type]
    issues: list[Issue] = []
    constraints = shape.get("constraints", {})
    if constraints is None:
        constraints = {}
    if not isinstance(constraints, Mapping):
        issues.append(Issue(f"{where}.constraints", "must be an object", _CANT_LOAD))
        constraints = {}
    else:
        issues.extend(Issue(f"{where}.constraints", p, _CANT_LOAD) for p in t.check_constraints(constraints))
    label_key = shape.get("labelKey")
    if label_key is not None and (not isinstance(label_key, str) or not label_key):
        issues.append(Issue(f"{where}.labelKey", "must be a non-empty string", _CANT_LOAD))
        label_key = None
    retries = shape.get("maxRetries", 1)
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        issues.append(Issue(f"{where}.maxRetries", "must be an integer >= 0", _CANT_LOAD))
        retries = 1
    end_of_input, eoi_issues = _end_of_input(where, shape)
    issues.extend(eoi_issues)
    if any(i.loaded_as == _CANT_LOAD for i in issues):
        return None, t, issues
    decl = Decl(slot_type=slot_type, constraints=copy.deepcopy(dict(constraints)),
                label_key=label_key,
                max_retries=retries, end_of_input_s=end_of_input)
    return decl, t, issues


def _allowed(is_factor: bool) -> frozenset[str]:
    if is_factor:
        return frozenset((*SETTING_FIELDS, DECLINABLE_FIELD, "mode", "confirm", *RESOLVER_FIELDS))
    return frozenset((*SETTING_FIELDS, DECLINABLE_FIELD, *SHAPE_FIELDS, "flow", *PHASE2_FIELDS,
                      *RESOLVER_FIELDS))


_LANG_RE = re.compile(r"[a-z]{2,3}(?:-[A-Z]{2})?")
_MSG_MODE = f"must be one of {list(MODES)}"
_MSG_GENERATIVE = "generative needs a non-sensitive slot whose type declares its options"
_MSG_CONFIRM = f"must be one of {list(CONFIRM_POLICIES)}"
_MSG_OPTIONS_TYPE = "only on a slot whose type declares its options"


@dataclass(frozen=True, slots=True)
class AliasConflict:
    """A normalized phrase (a spoken name or an alias) that belongs to two or more options in one
    language. ``options`` is sorted."""

    lang: str
    phrase: str
    options: tuple[str, ...]


def _phrases(o: OptionDef, lang: str, spoken_names: Mapping[str, Mapping[str, str]]) -> Iterable[str]:
    names = spoken_names.get(o.value)
    if isinstance(names, Mapping):
        name = names.get(lang)
        if isinstance(name, str):
            yield name
    yield from o.aliases.get(lang, ())


def alias_conflicts(options: Sequence[OptionDef], spoken_names: Mapping[str, Mapping[str, str]],
                    langs: Sequence[str]) -> list[AliasConflict]:
    """Every normalized spoken name or alias that maps to two options in one of ``langs``. Pure.
    ``spoken_names`` maps an option value to its catalog ``option.<slot>.<value>``
    text per language. A phrase that normalizes to nothing is not a conflict (validation refuses
    such an alias on its own)."""
    out: list[AliasConflict] = []
    for lang in dict.fromkeys(langs):
        owners: dict[str, set[str]] = {}
        for o in options:
            for text in _phrases(o, lang, spoken_names):
                key = normalize(text, lang)
                if key:
                    owners.setdefault(key, set()).add(o.value)
        out.extend(AliasConflict(lang, k, tuple(sorted(v))) for k, v in sorted(owners.items()) if len(v) > 1)
    return out


def _mode_field(item: str, raw: Mapping[str, Any], *, declared: bool, sensitive: bool
                ) -> tuple[Mode | None, list[Issue]]:
    """``mode``: absent (or null) = inherit."""
    v = raw.get("mode")
    if v is None:
        return None, []
    if not is_mode(v):
        return "deterministic", [Issue(f"{item}.mode", _MSG_MODE, "loaded as deterministic", mode_invalid=True)]
    if v == "generative" and (sensitive or not declared):
        return "assisted", [Issue(f"{item}.mode", _MSG_GENERATIVE, "loaded as assisted")]
    return v, []


def _confirm_field(item: str, raw: Mapping[str, Any]) -> tuple[ConfirmPolicy, list[Issue]]:
    v = raw.get("confirm", "when_inferred")
    if isinstance(v, str) and v in CONFIRM_POLICIES:
        return v, []
    return CONFIRM_FAIL_CLOSED, [Issue(f"{item}.confirm", _MSG_CONFIRM, f"loaded as {CONFIRM_FAIL_CLOSED}")]


def _aliases(where: str, raw: Any, langs: Sequence[str] | None) -> tuple[dict[str, tuple[str, ...]], list[Issue]]:
    if raw is None:
        return {}, []
    if not isinstance(raw, Mapping):
        return {}, [Issue(where, "must be an object of language -> list of aliases")]
    out: dict[str, tuple[str, ...]] = {}
    issues: list[Issue] = []
    for lang, phrases in raw.items():
        if not isinstance(lang, str) or not _LANG_RE.fullmatch(lang) or (langs is not None and lang not in langs):
            issues.append(Issue(where, "has a key that isn't a supported language"))
            continue
        here = f"{where}.{lang}"
        if not isinstance(phrases, list):
            issues.append(Issue(here, "must be a list of strings"))
            continue
        if len(phrases) > MAX_ALIASES:
            issues.append(Issue(here, f"at most {MAX_ALIASES} aliases"))
            phrases = phrases[:MAX_ALIASES]
        kept: list[str] = []
        for j, a in enumerate(phrases):
            if not isinstance(a, str) or not 0 < len(a) <= MAX_ALIAS_LEN or not normalize(a, lang):
                issues.append(Issue(f"{here}[{j}]", f"must be a phrase of 1..{MAX_ALIAS_LEN} "
                                    "characters with at least one word"))
                continue
            kept.append(a)
        out[lang] = tuple(kept)
    return out, issues


def _options_field(item: str, raw: Any, *, catalog: CatalogView) -> tuple[tuple[OptionDef, ...], list[Issue]]:
    """``options``: the lenient result (bad entries and conflicting aliases dropped) and every
    issue in field order."""
    if raw is None:
        return (), []
    langs = catalog.langs
    where = f"{item}.options"
    if not isinstance(raw, list):
        return (), [Issue(where, "must be a list of options")]
    issues: list[Issue] = []
    if len(raw) > MAX_OPTIONS:
        issues.append(Issue(where, f"at most {MAX_OPTIONS} options"))
        raw = raw[:MAX_OPTIONS]
    out: list[OptionDef] = []
    seen_values: set[str] = set()
    seen_dtmf: set[str] = set()
    for i, entry in enumerate(raw):
        here = f"{where}[{i}]"
        if not isinstance(entry, Mapping):
            issues.append(Issue(here, "must be an object"))
            continue
        issues.extend(Issue(f"{here}.{k}" if isinstance(k, str) and k.isidentifier() else here, "unknown field")
                      for k in entry if k not in OPTION_FIELDS)
        value = entry.get("value")
        if not isinstance(value, str) or not OPTION_VALUE_RE.fullmatch(value):
            issues.append(Issue(f"{here}.value", "must match [a-z][a-z0-9_]{0,31}"))
            continue
        if value in seen_values:
            issues.append(Issue(f"{here}.value", "is the value of an earlier option"))
            continue
        seen_values.add(value)
        aliases, alias_issues = _aliases(f"{here}.aliases", entry.get("aliases"), langs)
        issues.extend(alias_issues)
        dtmf = entry.get("dtmf")
        if dtmf is not None and (not isinstance(dtmf, str) or dtmf not in DTMF_KEYS):
            issues.append(Issue(f"{here}.dtmf", "must be one keypad digit"))
            dtmf = None
        elif dtmf is not None and dtmf in seen_dtmf:
            issues.append(Issue(f"{here}.dtmf", "is the key of an earlier option"))
            dtmf = None
        if dtmf is not None:
            seen_dtmf.add(dtmf)
        out.append(OptionDef(value=value, aliases=aliases, dtmf=dtmf))
    names = catalog.spoken_names
    if names is not None and langs is not None:
        slot = item.removeprefix("slot#")
        for i, o in enumerate(out):
            for lang in langs:
                text = (names.get(o.value) or {}).get(lang)
                if not isinstance(text, str) or not text.strip():
                    issues.append(Issue(f"{where}[{i}].value", f"the catalog has no option.{slot}.{o.value} "
                                        f"text in {lang}; add it first"))
    check = list(langs) if langs is not None else sorted({lang for o in out for lang in o.aliases})
    conflicts = alias_conflicts(out, names or {}, check)
    for c in conflicts:
        issues.append(Issue(f"{where}.aliases.{c.lang}",
                            f"a spoken name or alias belongs to more than one option ({', '.join(c.options)})"))
    if conflicts:  # lenient: a conflicting alias matches no option (it can't select a wrong one)
        drop = {(c.lang, c.phrase) for c in conflicts}
        out = [OptionDef(value=o.value, dtmf=o.dtmf,
                         aliases={lang: tuple(a for a in phrases if (lang, normalize(a, lang)) not in drop)
                                  for lang, phrases in o.aliases.items()})
               for o in out]
    return tuple(out), issues


def _lang_key(lang: object, langs: Sequence[str] | None) -> bool:
    return isinstance(lang, str) and bool(_LANG_RE.fullmatch(lang)) and (langs is None or lang in langs)


_MSG_LANG_OBJECT = "must be an object of language -> {}"
_MSG_LANG_KEY = "has a key that isn't a supported language"


def _hint_field(item: str, raw: Any, langs: Sequence[str] | None) -> tuple[dict[str, str], list[Issue]]:
    """``resolverHint``: the valid hints by language; a bad one is dropped."""
    where = f"{item}.resolverHint"
    if raw is None:
        return {}, []
    if not isinstance(raw, Mapping):
        return {}, [Issue(where, _MSG_LANG_OBJECT.format("hint"))]
    out: dict[str, str] = {}
    issues: list[Issue] = []
    for lang, hint in raw.items():
        if not _lang_key(lang, langs):
            issues.append(Issue(where, _MSG_LANG_KEY))
            continue
        why = _rtexts.hint_problem(hint)
        if why is not None:
            issues.append(Issue(f"{where}.{lang}", why))
            continue
        out[lang] = hint
    return out, issues


def _examples_field(item: str, raw: Any, t: SlotType, decl: Decl, options: Sequence[OptionDef],
                    langs: Sequence[str] | None
                    ) -> tuple[dict[str, tuple[ResolverExample, ...]], list[Issue]]:
    """``resolverExamples``: the valid examples by language, each checked against the slot's type
    and declaration; a bad one is dropped."""
    where = f"{item}.resolverExamples"
    if raw is None:
        return {}, []
    if not isinstance(raw, Mapping):
        return {}, [Issue(where, _MSG_LANG_OBJECT.format("list of examples"))]
    out: dict[str, tuple[ResolverExample, ...]] = {}
    issues: list[Issue] = []
    values = [o.value for o in options]
    for lang, entries in raw.items():
        if not _lang_key(lang, langs):
            issues.append(Issue(where, _MSG_LANG_KEY))
            continue
        exs, problems = _rtexts.parse_examples(entries, t, decl, lang=lang, today=date.today(),
                                               options=values)
        issues.extend(Issue(f"{where}.{lang}{at}", msg) for at, msg in problems)
        if exs:
            out[lang] = exs
    return out, issues


@dataclass(frozen=True, slots=True)
class _Phase2:
    mode: Mode | None
    confirm: ConfirmPolicy
    options: tuple[OptionDef, ...]


def _phase2(item: str, raw: Mapping[str, Any], t: SlotType, *, sensitive: bool, catalog: CatalogView
            ) -> tuple[_Phase2, list[Issue]]:
    """``mode``, ``confirm`` and ``options``: the lenient values and the issues, in field order."""
    declared = declares_options(t)
    mode, issues = _mode_field(item, raw, declared=declared, sensitive=sensitive)
    confirm, confirm_issues = _confirm_field(item, raw)
    issues.extend(confirm_issues)
    options: tuple[OptionDef, ...] = ()
    if "options" in raw:
        if declared:
            options, option_issues = _options_field(item, raw["options"], catalog=catalog)
            issues.extend(option_issues)
        else:
            issues.append(Issue(f"{item}.options", _MSG_OPTIONS_TYPE))
    return _Phase2(mode, confirm, options), issues


def _slot(name: Any, raw: Any, *, factor_def: Any, registry: Mapping[str, SlotType], catalog: CatalogView
          ) -> tuple[SlotSettings | None, list[Issue]]:
    """The one rule set for a slot item: what it loads as (``None`` when it can't be loaded) and
    every issue, in field order. ``factor_def`` is the slot's ``factors`` entry, or ``None`` for a
    non-factor slot."""
    if not isinstance(name, str) or not name:
        return None, [Issue("slots", "slot names must be non-empty strings", _CANT_LOAD)]
    item = _item(name)
    is_factor = factor_def is not None
    issues: list[Issue] = []
    if not isinstance(raw, Mapping):
        if not is_factor:
            return None, [Issue(item, "no item" if raw is None else "must be an object", _CANT_LOAD)]
        if raw is None:
            issues.append(Issue(item, "no item", "loaded fail closed (sensitive)"))
            values = {**SETTING_DEFAULTS, "sensitive": True}
        else:
            issues.append(Issue(item, "must be an object", "loaded fail closed"))
            values = dict(FAIL_CLOSED)
        raw = {}
    else:
        values = {}
    allowed = _allowed(is_factor)
    for k in raw:
        if k in allowed:
            continue
        if is_factor and k in (*SHAPE_FIELDS, "flow"):
            why = "set in the factor's entry, not the slot item"
        elif k == "options":
            why = _MSG_OPTIONS_TYPE
        else:
            why = "unknown field"
        issues.append(Issue(f"{item}.{k}", why))
    if not values:
        for f in SETTING_FIELDS:
            v = raw.get(f, SETTING_DEFAULTS[f])
            if isinstance(v, bool):
                values[f] = v
            else:
                values[f] = FAIL_CLOSED[f]
                issues.append(Issue(f"{item}.{f}", _MSG_BOOL, "loaded as true (fail closed)"))
    declinable = raw.get(DECLINABLE_FIELD, False)
    if not isinstance(declinable, bool):
        issues.append(Issue(f"{item}.{DECLINABLE_FIELD}", _MSG_BOOL, "loaded as false"))
        declinable = False
    flow = None if is_factor else raw.get("flow")
    if flow is not None and flow not in FLOWS:
        issues.append(Issue(f"{item}.flow", f"must be one of {list(FLOWS)}", "loaded as none"))
        flow = None
    if is_factor and not isinstance(factor_def, Mapping):
        return None, [*issues, Issue(f"factors.{name}", "must be an object", _CANT_LOAD)]
    shape = factor_def if is_factor else raw
    decl, t, decl_issues = _decl(shape, where=f"factors.{name}" if is_factor else item, registry=registry)
    issues.extend(decl_issues)
    if t is None:
        return None, issues
    extra, phase2_issues = _phase2(item, {k: v for k, v in raw.items() if k in allowed}, t,
                                   sensitive=values["sensitive"], catalog=catalog)
    issues.extend(phase2_issues)
    hint, hint_issues = _hint_field(item, raw.get("resolverHint"), catalog.langs)
    issues.extend(hint_issues)
    type_examples = raw.get("resolverTypeExamples", True)
    if not isinstance(type_examples, bool):
        issues.append(Issue(f"{item}.resolverTypeExamples", _MSG_BOOL, "loaded as true"))
        type_examples = True
    if decl is None:
        return None, issues
    examples, example_issues = _examples_field(item, raw.get("resolverExamples"), t, decl,
                                               extra.options, catalog.langs)
    issues.extend(example_issues)
    return SlotSettings(name=name, decl=decl, is_factor=is_factor, flow=flow, sensitive=values["sensitive"],
                        keypad_only=values["keypad_only"], barge_in=values["barge_in"], mode=extra.mode,
                        confirm=extra.confirm, options=extra.options, declinable=declinable,
                        resolver_hint=hint, resolver_examples=examples,
                        resolver_type_examples=type_examples), issues


def check(raw: Any, *, item: str, registry: Mapping[str, SlotType], catalog: CatalogView | None,
          factor_def: Mapping[str, Any] | None = None) -> list[Issue]:
    """Every issue with one policy item, in field order; empty when it is valid.

    ``item`` is the item's key: :data:`RESOLUTION_ITEM`, or ``slot#<name>`` with ``factor_def``
    the slot's ``factors`` entry (``None`` for a non-factor slot). ``raw`` is the item's body
    (``None`` when there is none). ``registry`` holds the slot types a policy may name and their
    constraint checks; ``catalog`` what is checked against the prompt catalog (``None``: nothing).
    :func:`parse_slot`, :func:`load_slot`, :func:`parse_slot_resolution`,
    :func:`load_slot_resolution` and the admin API all report these issues."""
    if item == RESOLUTION_ITEM:
        return _resolution(raw)[1]
    if not item.startswith("slot#"):
        raise ValueError(f"not a slot or slot_resolution item: {item!r}")
    return _slot(item.removeprefix("slot#"), raw, factor_def=factor_def, registry=registry,
                 catalog=catalog or CatalogView())[1]


def parse_slot(name: str, raw: Mapping[str, Any], *,
               factor_def: Mapping[str, Any] | None,
               langs: Sequence[str] | None = None,
               registry: Mapping[str, SlotType] = REGISTRY) -> SlotSettings:
    """Strict (seed file, cases file): :class:`SlotPolicyError` for the first :func:`check` issue.

    ``factor_def`` is the slot's ``factors`` entry, or ``None`` for a non-factor slot. A factor's
    item carries only the settings, ``mode`` and ``confirm``; shape fields, ``flow`` and
    ``options`` are refused on it. Unknown fields are refused. ``langs``, when given, are the
    languages an alias may be in (the catalog's); aliases are checked for conflicts in each of
    them (else in every language they use). Spoken names are checked by the caller with
    :func:`alias_conflicts`, or through :func:`check` with a :class:`CatalogView`."""
    catalog = CatalogView(langs=tuple(langs) if langs else None)
    settings, issues = _slot(name, raw, factor_def=factor_def, registry=registry, catalog=catalog)
    if issues or settings is None:  # no issue means the shape was built
        raise (issues[0] if issues else Issue(_item(name), _CANT_LOAD)).error(lenient=False)
    return settings


def load_slot(name: str, raw: Mapping[str, Any] | None, *,
              factor_def: Mapping[str, Any] | None,
              langs: Sequence[str] | None = None,
              registry: Mapping[str, SlotType] = REGISTRY,
              ) -> tuple[SlotSettings | None, list[SlotPolicyError]]:
    """Lenient (the policy table at run time): never raises. What the item loads as (fail closed,
    see the module docstring) and one :class:`SlotPolicyError` per :func:`check` issue, each
    saying what the field loaded as. The settings are ``None`` when no shape can be built: a
    non-factor slot with no item or an invalid shape, or an invalid factor definition (including
    a constraint its type refuses). The caller leaves that slot out."""
    catalog = CatalogView(langs=tuple(langs) if langs else None)
    settings, issues = _slot(name, raw, factor_def=factor_def, registry=registry, catalog=catalog)
    return settings, [i.error(lenient=True) for i in issues]


# --------------------------------------------------------------------------- slot_resolution

RESOLUTION_ITEM = "slot_resolution"
_DETERMINISTIC = "loaded as deterministic"


def _resolution(raw: Any) -> tuple[ResolutionSettings, list[Issue]]:
    """The one rule set for ``slot_resolution``: what it loads as and every issue in field order.
    A missing item or ``default_mode`` loads ``deterministic`` (fail closed)."""
    item = RESOLUTION_ITEM
    if raw is None:
        return (ResolutionSettings(default_mode="deterministic"),
                [Issue(f"{item}.default_mode", "no item", _DETERMINISTIC, mode_invalid=True)])
    if not isinstance(raw, Mapping):
        return (ResolutionSettings(default_mode="deterministic"),
                [Issue(f"{item}.default_mode", "the item must be an object", _DETERMINISTIC, mode_invalid=True)])
    issues = [Issue(f"{item}.{k}" if isinstance(k, str) and k.isidentifier() else item, "unknown field")
              for k in raw if k not in RESOLUTION_FIELDS]
    raw_default = raw.get("default_mode")
    default: Mode = "deterministic"
    if is_mode(raw_default):
        default = raw_default
    else:
        issues.append(Issue(f"{item}.default_mode", _MSG_MODE, _DETERMINISTIC, mode_invalid=True))
    flows: dict[str, Mode] = {}
    raw_flows = raw.get("flows", {})
    if raw_flows is None:
        raw_flows = {}
    if not isinstance(raw_flows, Mapping):
        issues.append(Issue(f"{item}.flows", "must be an object of flow -> {mode}"))
        raw_flows = {}
    for f, entry in raw_flows.items():
        if f not in FLOWS:
            issues.append(Issue(f"{item}.flows", f"keys must be among {list(FLOWS)}"))
            continue
        here = f"{item}.flows.{f}"
        if not isinstance(entry, Mapping) or set(entry) != {"mode"}:
            issues.append(Issue(f"{here}.mode", 'must be {"mode": <mode>}', _DETERMINISTIC, mode_invalid=True))
            flows[f] = "deterministic"
            continue
        m = entry["mode"]
        if is_mode(m):
            flows[f] = m
        else:
            issues.append(Issue(f"{here}.mode", _MSG_MODE, _DETERMINISTIC, mode_invalid=True))
            flows[f] = "deterministic"
    gen = raw.get("generative_enabled", False)
    if not isinstance(gen, bool):
        issues.append(Issue(f"{item}.generative_enabled", "must be a boolean", "loaded as false"))
        gen = False
    budget = raw.get("resolver_budget_ms", DEFAULT_RESOLVER_BUDGET_MS)
    lo, hi = RESOLVER_BUDGET_MS_RANGE
    if not isinstance(budget, int) or isinstance(budget, bool) or not lo <= budget <= hi:
        issues.append(Issue(f"{item}.resolver_budget_ms", f"must be an integer in {lo}..{hi}",
                            f"loaded as {DEFAULT_RESOLVER_BUDGET_MS}"))
        budget = DEFAULT_RESOLVER_BUDGET_MS
    return ResolutionSettings(default_mode=default, flows={f: flows[f] for f in FLOWS if f in flows},
                              generative_enabled=gen, resolver_budget_ms=budget), issues


def parse_slot_resolution(raw: Any) -> ResolutionSettings:
    """Strict (seed file, console): :class:`SlotPolicyError` for the first :func:`check` issue.
    ``default_mode`` is required, since lenient loading reads a missing one as ``deterministic``;
    any other absent field takes its default (no flow overrides, ``generative_enabled`` false,
    ``resolver_budget_ms`` 2500). ``flows`` keys must be known flows, each ``{"mode": <mode>}``."""
    settings, issues = _resolution(raw)
    if issues:
        raise issues[0].error(lenient=False)
    return settings


def load_slot_resolution(raw: Any) -> tuple[ResolutionSettings, list[SlotPolicyError]]:
    """Lenient (the policy table at run time): never raises. A missing item, or a missing or
    invalid ``default_mode`` or flow mode, loads ``deterministic`` with an error whose
    ``mode_invalid`` is set; an unknown flow key is dropped; a bad ``generative_enabled`` loads
    ``false``; a bad budget loads 2500. Each problem is one error naming the field, never a value."""
    settings, issues = _resolution(raw)
    return settings, [i.error(lenient=True) for i in issues]


# --------------------------------------------------------------------------- slot uses

#: The ``use#<id>`` item key prefix, and the policy section that holds the uses.
USE_PREFIX = "use#"
USES_SECTION = "slotUses"
#: The flows a use id may start with: the :data:`FLOWS`, and the keyed-in phone of a login.
USE_FLOWS: tuple[str, ...] = (*FLOWS, "keyed_login")
#: The prompts of a use, in the order the caller hears them.
PROMPT_KINDS: tuple[str, ...] = ("initial", "noInput1", "noInput2", "noMatch1", "noMatch2")
USE_FIELDS: tuple[str, ...] = ("slot", "prompts", "resolverHint", "resolverExamples")
#: The fields of a use the resolver validation record hashes (the slot's own, minus its switch).
USE_RESOLVER_FIELDS: tuple[str, ...] = ("resolverHint", "resolverExamples")
_USE_ID_RE = re.compile(r"([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)")
_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}")
#: What an unset prompt does at run time: the use can't be asked (the front door fails closed).
_USE_CANT_LOAD = "the use can't be loaded"

AskKind = Literal["initial", "noInput", "noMatch"]


@dataclass(frozen=True, slots=True)
class PromptSet:
    """The catalog keys a use asks with. ``initial`` is required. Each of the others may be unset;
    :func:`prompt_for` falls back from ``noX2`` to ``noX1`` to ``initial``."""

    initial: str
    no_input_1: str | None = None
    no_input_2: str | None = None
    no_match_1: str | None = None
    no_match_2: str | None = None

    def all_keys(self) -> tuple[str, ...]:
        """Every key set, in :data:`PROMPT_KINDS` order."""
        return tuple(k for k in (self.initial, self.no_input_1, self.no_input_2,
                                 self.no_match_1, self.no_match_2) if k is not None)

    def to_doc(self) -> dict[str, str]:
        doc = {"initial": self.initial}
        for name, key in zip(PROMPT_KINDS[1:], (self.no_input_1, self.no_input_2,
                                                self.no_match_1, self.no_match_2), strict=True):
            if key is not None:
                doc[name] = key
        return doc


@dataclass(frozen=True, slots=True)
class SlotUse:
    """One place a slot is asked: ``<flow>.<slot>``, or ``confirm.<tool>`` for a tool's yes/no
    confirmation. It names the slot, the prompts and, optionally, its own resolver hint and
    examples (by language), which replace the slot's for this use."""

    id: str
    slot: str
    prompts: PromptSet
    resolver_hint: Mapping[str, str] = field(default_factory=dict)
    resolver_examples: Mapping[str, tuple[ResolverExample, ...]] = field(default_factory=dict)

    def to_doc(self) -> dict[str, Any]:
        """The ``use#<id>`` item body (without ``pk``); :func:`parse_use` reads it back."""
        doc: dict[str, Any] = {"slot": self.slot, "prompts": self.prompts.to_doc()}
        if self.resolver_hint:
            doc["resolverHint"] = dict(self.resolver_hint)
        if self.resolver_examples:
            doc["resolverExamples"] = {lang: _rtexts.example_docs(exs)
                                       for lang, exs in self.resolver_examples.items()}
        return doc


def prompt_for(use: SlotUse, kind: AskKind, retry: int = 0) -> str:
    """The catalog key to ask ``use`` with. ``initial`` (or ``retry`` 0) gives ``initial``;
    ``noInput`` or ``noMatch`` with ``retry`` 1 gives the ``1`` key and with 2 or more the ``2``
    key. An unset prompt falls back from ``noX2`` to ``noX1`` to ``initial``."""
    p = use.prompts
    if kind == "initial" or retry <= 0:
        return p.initial
    chain = ((p.no_input_2, p.no_input_1) if kind == "noInput"
             else (p.no_match_2, p.no_match_1))
    for key in chain[(2 - min(retry, 2)):]:
        if key is not None:
            return key
    return p.initial


def effective_hint(use: SlotUse | None, slot: SlotSettings, lang: str) -> str | None:
    """The resolver hint for ``lang``: the use's, else the slot's, else none."""
    if use is not None and lang in use.resolver_hint:
        return use.resolver_hint[lang]
    return slot.resolver_hint.get(lang)


def effective_examples(use: SlotUse | None, slot: SlotSettings, lang: str) -> tuple[ResolverExample, ...]:
    """The slot-level worked examples for ``lang``: the use's, else the slot's (the type's defaults
    are added by the resolver)."""
    if use is not None and lang in use.resolver_examples:
        return tuple(use.resolver_examples[lang])
    return tuple(slot.resolver_examples.get(lang, ()))


def prompt_values(slot_type: str, registry: Mapping[str, SlotType] = REGISTRY) -> frozenset[str]:
    """The ``{values}`` a use's re-ask prompt may use for a slot of ``slot_type``: the slot's
    ``label`` for every type, ``length`` for an exact-length digit slot, ``options`` for a choice
    slot (the front door fills these in; a name outside the set would be dropped from the text)."""
    registered = registry.get(slot_type)
    return frozenset({"label"} | (registered.prompt_value_names if registered else frozenset()))


def _use_item(use_id: str) -> str:
    return f"{USE_PREFIX}{use_id}"


def _prompts_field(item: str, raw: Any) -> tuple[PromptSet | None, list[Issue]]:
    where = f"{item}.prompts"
    if not isinstance(raw, Mapping):
        return None, [Issue(where, "must be an object of prompt kind -> catalog key", _USE_CANT_LOAD)]
    issues: list[Issue] = []
    keys: dict[str, str] = {}
    for kind, key in raw.items():
        if kind not in PROMPT_KINDS:
            issues.append(Issue(f"{where}.{kind}", f"unknown prompt kind (one of {list(PROMPT_KINDS)})"))
        elif not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            issues.append(Issue(f"{where}.{kind}", "must be a catalog key", _USE_CANT_LOAD if kind == "initial"
                                else _IGNORED))
        else:
            keys[kind] = key
    if "initial" not in keys:
        issues.append(Issue(f"{where}.initial", "is required", _USE_CANT_LOAD))
        return None, issues
    return PromptSet(initial=keys["initial"], no_input_1=keys.get("noInput1"), no_input_2=keys.get("noInput2"),
                     no_match_1=keys.get("noMatch1"), no_match_2=keys.get("noMatch2")), issues


def _use(use_id: Any, raw: Any, *, slots: Mapping[str, SlotSettings], tools: Collection[str] | None,
         langs: Sequence[str] | None, registry: Mapping[str, SlotType]) -> tuple[SlotUse | None, list[Issue]]:
    """The one rule set for a use item: what it loads as (``None`` when it can't be asked) and
    every issue, in field order. ``tools``: the tool names a ``confirm.<tool>`` id may end in
    (``None``: not checked)."""
    if not isinstance(use_id, str):
        return None, [Issue(USES_SECTION, "use ids must be strings", _USE_CANT_LOAD)]
    item = _use_item(use_id)
    m = _USE_ID_RE.fullmatch(use_id)
    if m is None or m.group(1) not in USE_FLOWS:
        return None, [Issue(item, f"the id must be <flow>.<name> with a flow in {list(USE_FLOWS)}", _USE_CANT_LOAD)]
    if not isinstance(raw, Mapping):
        return None, [Issue(item, "no item" if raw is None else "must be an object", _USE_CANT_LOAD)]
    issues = [Issue(f"{item}.{k}", "unknown field") for k in raw if k not in USE_FIELDS]
    slot_name = raw.get("slot")
    slot = slots.get(slot_name) if isinstance(slot_name, str) else None
    if slot is None:
        issues.append(Issue(f"{item}.slot", "must name a slot", _USE_CANT_LOAD))
    else:
        flow, name = m.groups()
        is_tool = flow == "confirm" and tools is not None and name in tools
        if name != slot.name and not (flow == "confirm" and (tools is None or is_tool)):
            issues.append(Issue(item, f"the id must end in the slot's name ({slot.name})", _USE_CANT_LOAD))
    prompts, prompt_issues = _prompts_field(item, raw.get("prompts"))
    issues.extend(prompt_issues)
    hint, hint_issues = _hint_field(item, raw.get("resolverHint"), langs)
    issues.extend(hint_issues)
    examples: dict[str, tuple[ResolverExample, ...]] = {}
    if slot is not None:
        examples, example_issues = _examples_field(item, raw.get("resolverExamples"), registry[slot.decl.slot_type],
                                                   slot.decl, slot.options, langs)
        issues.extend(example_issues)
    if slot is None or prompts is None:
        return None, issues
    return SlotUse(id=use_id, slot=slot.name, prompts=prompts, resolver_hint=hint,
                   resolver_examples=examples), issues


def parse_use(use_id: str, raw: Any, *, slots: Mapping[str, SlotSettings],
              tools: Collection[str] | None = None, langs: Sequence[str] | None = None,
              registry: Mapping[str, SlotType] = REGISTRY) -> SlotUse:
    """Strict (seed file, console): :class:`SlotPolicyError` for the first issue."""
    use, issues = _use(use_id, raw, slots=slots, tools=tools, langs=langs, registry=registry)
    if issues or use is None:
        raise (issues[0] if issues else Issue(_use_item(use_id), _USE_CANT_LOAD)).error(lenient=False)
    return use


def load_use(use_id: str, raw: Any, *, slots: Mapping[str, SlotSettings],
             registry: Mapping[str, SlotType] = REGISTRY) -> tuple[SlotUse | None, list[SlotPolicyError]]:
    """Lenient (the policy table at run time): never raises. A use that can't be asked is ``None``
    (the front door fails closed on it); a bad hint, example or extra prompt is dropped."""
    use, issues = _use(use_id, raw, slots=slots, tools=None, langs=None, registry=registry)
    return use, [i.error(lenient=True) for i in issues]


@dataclass(frozen=True, slots=True)
class UseCatalog:
    """What :func:`check_uses` reads from the prompt catalog: the configured languages and the
    template text of every ``(key, language)`` entry."""

    langs: tuple[str, ...]
    templates: Mapping[tuple[str, str], str]


def check_uses(raw: Any, *, slots: Mapping[str, SlotSettings], tools: Collection[str],
               factors: Collection[str], levels: Mapping[Any, Sequence[str]], catalog: UseCatalog,
               registry: Mapping[str, SlotType] = REGISTRY) -> list[Issue]:
    """Every issue with the ``slotUses`` section, for seeding and the admin API: each use's own
    issues, then across the section:

    * a catalog key used by two uses (one key per use, so editing one use's wording can't change
      another's);
    * a key with no entry in a configured language;
    * a template value the use's slot type doesn't provide (:func:`prompt_values`; the
      ``initial`` prompt of a ``confirm.<tool>`` use is exempt, since the tool's arguments fill it);
    * a factor named in ``levels`` (and defined in ``factors``) that no use asks."""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        return [Issue(USES_SECTION, "must be an object of use id -> use")]
    issues: list[Issue] = []
    loaded: dict[str, SlotUse] = {}
    for use_id, body in raw.items():
        use, own = _use(use_id, body, slots=slots, tools=tools, langs=catalog.langs, registry=registry)
        issues.extend(own)
        if use is not None:
            loaded[use_id] = use
    owner: dict[str, str] = {}
    for use_id, use in loaded.items():
        item = _use_item(use_id)
        slot_type = slots[use.slot].decl.slot_type
        allowed = prompt_values(slot_type)
        tool_confirm = use_id.startswith("confirm.") and use_id.split(".", 1)[1] in tools
        for kind, key in zip(PROMPT_KINDS, (use.prompts.initial, use.prompts.no_input_1, use.prompts.no_input_2,
                                            use.prompts.no_match_1, use.prompts.no_match_2), strict=True):
            if key is None:
                continue
            where = f"{item}.prompts.{kind}"
            other = owner.setdefault(key, use_id)
            if other != use_id:
                issues.append(Issue(where, f"the key {key} is also used by {_use_item(other)}"))
            for lang in catalog.langs:
                text = catalog.templates.get((key, lang))
                if text is None:
                    issues.append(Issue(where, f"the key {key} has no entry in {lang}"))
                    continue
                if kind == "initial" and tool_confirm:
                    continue
                bad = sorted({n for n in PLACEHOLDER.findall(text) if n not in allowed})
                if bad:
                    issues.append(Issue(where, f"the {lang} text of {key} uses {bad}, which a {slot_type} "
                                               f"slot doesn't provide (it provides {sorted(allowed)})"))
    asked = {u.slot for u in loaded.values()}
    reported: set[str] = set()
    for level, names in levels.items():
        for name in names:
            if name in factors and name not in asked and name not in reported:
                reported.add(name)
                issues.append(Issue(f"levels.{level}", f"the factor {name} has no use in {USES_SECTION}"))
    return issues
