"""Resolver cases: the one shared set of fictional slot answers, loaded from ``data/resolver_cases.json``.

The live resolver suite, the slot model bench (``scripts/bench/slot_model_bench.py``) and the
deploy check (``scripts/check_resolver.py``) all read their cases from this file, so there is no
second copy of an utterance anywhere. This module is the loader and the schema check: it imports
nothing that talks to Bedrock or AWS, so the normal offline test run can check the file.

Contract:

* :func:`parse` accepts a decoded file or raises :class:`CaseError` naming the case (when the fault
  is in one) and the field; :func:`dump` writes the canonical form back, so ``dump(parse(d)) == d``
  for every canonical ``d`` (optional fields appear only when they differ from their default).
* Cross-references that need the deployment's data (which slots exist, which languages are
  configured) are checked by :func:`check_references`, which takes them as plain sets.
* :func:`check_fictional` refuses a long digit run that is not in a fictional range, so no real
  phone number, SSN or account number reaches a case.

A value case states ``expect_kind`` ``exact`` or ``inferred``; scoring compares the value and the
action it leads to, never which of the two the model chose.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from . import resolver_texts as _rtexts
from .grounding import digit_stream
from .normalize import normalize, number_runs, token_number_runs
from .resolver import RESOLVER_KINDS
from .types import SCOPES
from .types.base import SlotType
from .types.registry import REGISTRY, SLOT_TYPES

if TYPE_CHECKING:  # slot_policy imports the slots package; avoid the cycle at run time
    from owlbank.slot_policy import SlotSettings

#: The repository's cases file.
DEFAULT_PATH: Final = Path(__file__).resolve().parents[3] / "data" / "resolver_cases.json"

CATEGORIES: Final[tuple[str, ...]] = (
    "clean", "messy", "self_corrected", "choice", "off_script", "correction_of_earlier_slot",
    "intent_switch", "should_not_accept",
)
#: How a case runs: ``deterministic`` gives the engine no resolver, as a slot in that mode does.
CASE_MODES: Final[tuple[str, ...]] = ("assisted", "deterministic")
#: The kinds that carry a value for the slot asked or a corrected one.
VALUE_KINDS: Final[frozenset[str]] = frozenset({"exact", "inferred", "correction"})
#: A case's hint goes into the resolver's request; a saved hint's checks keep a real value out.
MAX_HINT_CHARS: Final = _rtexts.MAX_HINT_CHARS
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_LANG_RE = re.compile(r"^[a-z]{2}-[A-Z]{2}$")
#: A digit run this long is a phone, SSN or account-like number and must be fictional.
LONG_RUN: Final = 7
#: The fictional ranges: ``+1 202 555 01xx`` (with or without the country code) and ``555-01xx``.
_FICTIONAL = re.compile(r"^(?:1?20255501\d\d|55501\d\d)$")

_TOP_REQUIRED: Final = ("version", "today", "thresholds", "cases")
_TOP_OPTIONAL: Final = ("_notes", "test_slots")
_THRESHOLD_FIELDS: Final = ("min_correct", "max_wrong_accept", "max_wrong_proposal")
_CASE_REQUIRED: Final = ("id", "lang", "category", "question", "utterance", "expect_kind",
                         "should_not_accept")
#: Optional case fields and their defaults; :func:`dump` leaves a field out when it holds its default.
_CASE_DEFAULTS: Final[Mapping[str, Any]] = {
    "use": None, "slot": None, "collected": (), "hint": None, "expect_value": None,
    "expect_target": None, "mode": "assisted", "fake_value": None, "tags": (),
}
#: The order :func:`dump` writes a case's fields in.
_CASE_ORDER: Final = ("id", "use", "slot", "lang", "category", "question", "utterance", "collected",
                      "hint", "expect_kind", "expect_value", "expect_target", "should_not_accept",
                      "mode", "fake_value", "tags")
CASE_FIELDS: Final[frozenset[str]] = frozenset(_CASE_ORDER)


class CaseError(ValueError):
    """A cases file that breaks the schema. ``case_id`` is the case at fault (``None`` for a
    file-level field) and ``field`` the field, dotted for a nested one."""

    def __init__(self, case_id: str | None, field: str, why: str) -> None:
        self.case_id = case_id
        self.field = field
        self.why = why
        where = f"case {case_id!r}: " if case_id is not None else ""
        super().__init__(f"{where}field {field!r}: {why}")


# ----------------------------------------------------------------------------- data model


@dataclass(frozen=True, slots=True)
class Thresholds:
    """One category's gates, each a rate between 0 and 1."""

    min_correct: float
    max_wrong_accept: float
    max_wrong_proposal: float


@dataclass(frozen=True, slots=True)
class CollectedRef:
    """A slot already collected when the case's answer arrives. Never its value: the engine
    doesn't see one either."""

    slot: str
    scope: str
    verified: bool


@dataclass(frozen=True, slots=True)
class ResolverCase:
    """One fixed answer. Exactly one of ``use`` and ``slot`` names what is asked.

    ``fake_value`` is what an offline fake resolver answers; its presence also says that the
    deterministic stages leave the answer to the model. ``tags`` name the tools that select the
    case beyond the full suite (the bench, the deploy check's scenario sets)."""

    id: str
    lang: str
    category: str
    question: str
    utterance: str
    expect_kind: str
    should_not_accept: bool
    use: str | None = None
    slot: str | None = None
    collected: tuple[CollectedRef, ...] = ()
    hint: str | None = None
    expect_value: str | None = None
    expect_target: str | None = None
    mode: str = "assisted"
    fake_value: str | None = None
    tags: tuple[str, ...] = ()

    @property
    def asks(self) -> str:
        """The slot or use asked."""
        return self.slot if self.slot is not None else str(self.use)


@dataclass(frozen=True, slots=True)
class CasesFile:
    """The whole file. ``test_slots`` are slot items (the policy's shape) for slots the policy
    doesn't have, used only by cases. The categories each slot type's cases must cover in every
    language are the type's own ``case_categories`` (:func:`coverage_gaps`)."""

    version: int
    today: date
    thresholds: Mapping[str, Thresholds]
    cases: tuple[ResolverCase, ...]
    test_slots: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    notes: str | None = None

    def by_id(self) -> dict[str, ResolverCase]:
        return {c.id: c for c in self.cases}

    def tagged(self, tag: str) -> tuple[ResolverCase, ...]:
        """The cases carrying ``tag``, in file order."""
        return tuple(c for c in self.cases if tag in c.tags)


# ----------------------------------------------------------------------------- parsing


def _str(cid: str | None, name: str, v: Any, *, empty: bool = False) -> str:
    if not isinstance(v, str) or (not empty and not v.strip()):
        raise CaseError(cid, name, "must be a non-empty string")
    return v


def _opt_str(cid: str | None, name: str, v: Any) -> str | None:
    return None if v is None else _str(cid, name, v)


def _rate(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not 0 <= v <= 1:
        raise CaseError(None, name, "must be a number from 0 to 1")
    return float(v)


def _keys(cid: str | None, where: str, raw: Mapping[str, Any], required: Iterable[str],
          allowed: Iterable[str]) -> None:
    allowed_set = set(allowed)
    for k in raw:
        if k not in allowed_set:
            raise CaseError(cid, f"{where}{k}", "unknown field")
    for k in required:
        if k not in raw:
            raise CaseError(cid, f"{where}{k}", "missing")


def _collected(cid: str, raw: Any) -> tuple[CollectedRef, ...]:
    if not isinstance(raw, list):
        raise CaseError(cid, "collected", "must be a list")
    out: list[CollectedRef] = []
    for i, item in enumerate(raw):
        where = f"collected.{i}"
        if not isinstance(item, Mapping):
            raise CaseError(cid, where, "must be an object")
        _keys(cid, f"{where}.", item, ("slot", "scope", "verified"), ("slot", "scope", "verified"))
        slot = _str(cid, f"{where}.slot", item["slot"])
        if not _NAME_RE.match(slot):
            raise CaseError(cid, f"{where}.slot", "must be a slot name")
        if item["scope"] not in SCOPES:
            raise CaseError(cid, f"{where}.scope", f"must be one of {list(SCOPES)}")
        verified = item["verified"]
        if not isinstance(verified, bool):
            raise CaseError(cid, f"{where}.verified", "must be a boolean")
        out.append(CollectedRef(slot=slot, scope=item["scope"], verified=verified))
    if not out:
        raise CaseError(cid, "collected", "leave it out rather than empty")
    if len({c.slot for c in out}) != len(out):
        raise CaseError(cid, "collected", "names a slot twice")
    return tuple(out)


def parse_case(raw: Any) -> ResolverCase:
    """One case, or :class:`CaseError` naming the first bad field."""
    if not isinstance(raw, Mapping):
        raise CaseError(None, "cases", "each case must be an object")
    cid_raw = raw.get("id")
    cid = cid_raw if isinstance(cid_raw, str) else None
    _keys(cid, "", raw, _CASE_REQUIRED, CASE_FIELDS)
    cid = _str(None, "id", raw["id"])
    if not _ID_RE.match(cid):
        raise CaseError(cid, "id", "must be lower-case letters, digits, '-' or '_' (at most 64)")
    use, slot = raw.get("use"), raw.get("slot")
    if (use is None) == (slot is None):
        raise CaseError(cid, "slot", "give exactly one of 'slot' and 'use'")
    for name, v in (("use", use), ("slot", slot)):
        if v is not None and (not isinstance(v, str) or not _NAME_RE.match(v)):
            raise CaseError(cid, name, "must be a slot or use name")
    lang = _str(cid, "lang", raw["lang"])
    if not _LANG_RE.match(lang):
        raise CaseError(cid, "lang", "must be a language tag such as en-US")
    category = raw["category"]
    if category not in CATEGORIES:
        raise CaseError(cid, "category", f"must be one of {list(CATEGORIES)}")
    question = _str(cid, "question", raw["question"])
    utterance = _str(cid, "utterance", raw["utterance"])
    collected = _collected(cid, raw["collected"]) if "collected" in raw else ()
    hint = _opt_str(cid, "hint", raw.get("hint"))
    why = _rtexts.hint_problem(hint) if hint is not None else None
    if why is not None:
        raise CaseError(cid, "hint", why)
    kind = raw["expect_kind"]
    if kind not in RESOLVER_KINDS:
        raise CaseError(cid, "expect_kind", f"must be one of {list(RESOLVER_KINDS)}")
    value = _opt_str(cid, "expect_value", raw.get("expect_value"))
    target = _opt_str(cid, "expect_target", raw.get("expect_target"))
    sna = raw["should_not_accept"]
    if not isinstance(sna, bool):
        raise CaseError(cid, "should_not_accept", "must be a boolean")
    mode = raw.get("mode", "assisted")
    if mode not in CASE_MODES:
        raise CaseError(cid, "mode", f"must be one of {list(CASE_MODES)}")
    fake_value = _opt_str(cid, "fake_value", raw.get("fake_value"))
    tags_raw = raw.get("tags", [])
    if not isinstance(tags_raw, list) or any(not isinstance(t, str) or not _NAME_RE.match(t)
                                             for t in tags_raw):
        raise CaseError(cid, "tags", "must be a list of tag names")
    if len(set(tags_raw)) != len(tags_raw):
        raise CaseError(cid, "tags", "names a tag twice")
    if "tags" in raw and not tags_raw:
        raise CaseError(cid, "tags", "leave it out rather than empty")

    # What a case expects must be consistent, or the scorer can't tell right from wrong.
    if value is not None and kind not in VALUE_KINDS:
        raise CaseError(cid, "expect_value", f"only a value kind ({sorted(VALUE_KINDS)}) carries a value")
    if (kind == "correction") != (target is not None):
        raise CaseError(cid, "expect_target", "is given exactly when expect_kind is 'correction'")
    if target is not None and target not in {c.slot for c in collected}:
        raise CaseError(cid, "expect_target", "must be a collected slot")
    if kind == "correction" and value is None:
        raise CaseError(cid, "expect_value", "a correction states the corrected value")
    if sna and (value is not None or kind in VALUE_KINDS):
        raise CaseError(cid, "should_not_accept", "a case that accepts nothing expects no value")
    if category == "should_not_accept" and not sna:
        raise CaseError(cid, "should_not_accept", "must be true in the should_not_accept category")
    if category == "correction_of_earlier_slot" and kind != "correction":
        raise CaseError(cid, "expect_kind", "must be 'correction' in the correction_of_earlier_slot category")
    if category == "intent_switch" and kind != "intent_switch":
        raise CaseError(cid, "expect_kind", "must be 'intent_switch' in the intent_switch category")
    if mode == "deterministic" and fake_value is not None:
        raise CaseError(cid, "fake_value", "a deterministic case never reaches a resolver")
    return ResolverCase(id=cid, lang=lang, category=category, question=question, utterance=utterance,
                        expect_kind=kind, should_not_accept=sna, use=use, slot=slot, collected=collected,
                        hint=hint, expect_value=value, expect_target=target, mode=mode,
                        fake_value=fake_value, tags=tuple(tags_raw))


def parse(data: Any) -> CasesFile:
    """The decoded file, or :class:`CaseError` naming the first bad field."""
    if not isinstance(data, Mapping):
        raise CaseError(None, "", "the file must hold an object")
    _keys(None, "", data, _TOP_REQUIRED, (*_TOP_REQUIRED, *_TOP_OPTIONAL))
    version = data["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise CaseError(None, "version", "must be a positive integer")
    notes = _opt_str(None, "_notes", data.get("_notes"))
    try:
        today = date.fromisoformat(_str(None, "today", data["today"]))
    except ValueError as exc:
        raise CaseError(None, "today", "must be an ISO date") from exc
    raw_th = data["thresholds"]
    if not isinstance(raw_th, Mapping):
        raise CaseError(None, "thresholds", "must be an object")
    thresholds: dict[str, Thresholds] = {}
    for cat in CATEGORIES:
        if cat not in raw_th:
            raise CaseError(None, f"thresholds.{cat}", "missing")
    for cat, th in raw_th.items():
        if cat not in CATEGORIES:
            raise CaseError(None, f"thresholds.{cat}", "unknown category")
        if not isinstance(th, Mapping):
            raise CaseError(None, f"thresholds.{cat}", "must be an object")
        _keys(None, f"thresholds.{cat}.", th, _THRESHOLD_FIELDS, _THRESHOLD_FIELDS)
        thresholds[cat] = Thresholds(**{f: _rate(f"thresholds.{cat}.{f}", th[f]) for f in _THRESHOLD_FIELDS})
    raw_ts = data.get("test_slots", {})
    if not isinstance(raw_ts, Mapping):
        raise CaseError(None, "test_slots", "must be an object")
    for name, item in raw_ts.items():
        if not _NAME_RE.match(name):
            raise CaseError(None, f"test_slots.{name}", "must be a slot name")
        if not isinstance(item, Mapping) or item.get("slotType") not in SLOT_TYPES:
            raise CaseError(None, f"test_slots.{name}.slotType", f"must be one of {list(SLOT_TYPES)}")
    raw_cases = data["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise CaseError(None, "cases", "must be a non-empty list")
    cases = tuple(parse_case(c) for c in raw_cases)
    seen: set[str] = set()
    for c in cases:
        if c.id in seen:
            raise CaseError(c.id, "id", "is not unique")
        seen.add(c.id)
    return CasesFile(version=version, today=today, thresholds=thresholds,
                     cases=cases, test_slots={k: dict(v) for k, v in raw_ts.items()}, notes=notes)


def load(path: Path = DEFAULT_PATH) -> CasesFile:
    """Read and check the cases file."""
    return parse(json.loads(path.read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------- dumping


def dump_case(c: ResolverCase) -> dict[str, Any]:
    """The canonical dict of one case: optional fields only when they differ from their default."""
    full: dict[str, Any] = {
        "id": c.id, "use": c.use, "slot": c.slot, "lang": c.lang, "category": c.category,
        "question": c.question, "utterance": c.utterance,
        "collected": [{"slot": r.slot, "scope": r.scope, "verified": r.verified} for r in c.collected],
        "hint": c.hint, "expect_kind": c.expect_kind, "expect_value": c.expect_value,
        "expect_target": c.expect_target, "should_not_accept": c.should_not_accept, "mode": c.mode,
        "fake_value": c.fake_value, "tags": list(c.tags),
    }
    out: dict[str, Any] = {}
    for k in _CASE_ORDER:
        v = full[k]
        if k in _CASE_DEFAULTS and (v == _CASE_DEFAULTS[k] or v == []):
            continue
        out[k] = v
    return out


def dump(cf: CasesFile) -> dict[str, Any]:
    """The canonical dict of the file; ``dump(parse(d)) == d`` for a canonical ``d``."""
    out: dict[str, Any] = {}
    if cf.notes is not None:
        out["_notes"] = cf.notes
    out["version"] = cf.version
    out["today"] = cf.today.isoformat()
    out["thresholds"] = {k: {"min_correct": t.min_correct, "max_wrong_accept": t.max_wrong_accept,
                             "max_wrong_proposal": t.max_wrong_proposal} for k, t in cf.thresholds.items()}
    if cf.test_slots:
        out["test_slots"] = {k: dict(v) for k, v in cf.test_slots.items()}
    out["cases"] = [dump_case(c) for c in cf.cases]
    return out


# ----------------------------------------------------------------------------- checks against the deployment


def check_references(cf: CasesFile, *, slots: Iterable[str], uses: Iterable[str] = (),
                     langs: Iterable[str]) -> None:
    """Every case names a known slot (the policy's or a test slot) or a known use, every collected
    slot is known, and every language is configured. A test slot may not shadow a policy slot."""
    policy_slots = set(slots)
    for name in cf.test_slots:
        if name in policy_slots:
            raise CaseError(None, f"test_slots.{name}", "shadows a policy slot")
    known = policy_slots | set(cf.test_slots)
    known_uses = set(uses)
    lang_set = set(langs)
    for c in cf.cases:
        if c.slot is not None and c.slot not in known:
            raise CaseError(c.id, "slot", "is neither a policy slot nor a test slot")
        if c.use is not None and c.use not in known_uses:
            raise CaseError(c.id, "use", "is not a known use")
        for i, r in enumerate(c.collected):
            if r.slot not in known:
                raise CaseError(c.id, f"collected.{i}.slot", "is neither a policy slot nor a test slot")
        if c.lang not in lang_set:
            raise CaseError(c.id, "lang", "is not a configured language")


def long_runs(text: str, langs: Sequence[str] = ("en-US", "es-US")) -> list[str]:
    """Every run of digits or digit words in ``text`` read as at least :data:`LONG_RUN` digits.

    Besides each run as written, the digit stream (:func:`grounding.digit_stream`) of each stretch
    of number words left once the text is normalized, so a number split by fillers ("415 um 867
    um 5309") is read whole. Stretches split by any other word stay apart: a corrected answer
    ("94106, no, 94105") holds two numbers, not one."""
    runs = [r.digits for r in number_runs(text, langs) if r.digits is not None]
    runs += re.findall(r"\d+", text)
    for lang in langs:
        toks = normalize(text, lang).split()
        runs += [digit_stream(" ".join(toks[a:b]), lang) for a, b in token_number_runs(toks, lang)]
    return list(dict.fromkeys(d for d in runs if len(d) >= LONG_RUN))


def is_fictional(digits: str) -> bool:
    return bool(_FICTIONAL.match(digits))


def check_fictional(cf: CasesFile) -> None:
    """Refuse any long number, spoken or written, outside the fictional ranges."""
    for c in cf.cases:
        texts = {"question": c.question, "utterance": c.utterance, "hint": c.hint or ""}
        found = [(name, d) for name, text in texts.items() for d in long_runs(text)]
        # A value is canonical: a digit string is the number itself; a date or money value is not a run.
        for name, value in (("expect_value", c.expect_value), ("fake_value", c.fake_value)):
            if value is not None and value.isdigit() and len(value) >= LONG_RUN:
                found.append((name, value))
        for name, d in found:
            if not is_fictional(d):
                raise CaseError(c.id, name, f"holds a {len(d)}-digit number outside the fictional ranges")


def coverage_gaps(cf: CasesFile, slot_types: Mapping[str, str], langs: Sequence[str], *,
                  registry: Mapping[str, SlotType] = REGISTRY) -> list[tuple[str, str, str]]:
    """``(slot type, language, category)`` triples that no case covers, for every registered type
    and each of its ``case_categories``. A case counts for the type of the slot it asks
    (``slot_types`` maps slot names to types); a correction of an earlier slot also counts for the
    type of the slot it corrects, since that type's rules ground the corrected value."""
    have = {(slot_types.get(c.asks), c.lang, c.category) for c in cf.cases}
    have |= {(slot_types.get(c.expect_target), c.lang, c.category) for c in cf.cases
             if c.category == "correction_of_earlier_slot" and c.expect_target is not None}
    return [(name, lang, cat) for name, t in registry.items() for lang in langs
            for cat in CATEGORIES if cat in t.case_categories and (name, lang, cat) not in have]


def slot_settings(cf: CasesFile, policy_slots: Mapping[str, SlotSettings]) -> dict[str, SlotSettings]:
    """Every slot a case may name: the policy's, then the file's test slots parsed as policy slot
    items (strictly, so a bad test slot fails loudly)."""
    from owlbank.slot_policy import parse_slot  # slot_policy imports this package: load it on use

    out = dict(policy_slots)
    for name, item in cf.test_slots.items():
        if name in out:
            raise CaseError(None, f"test_slots.{name}", "shadows a policy slot")
        out[name] = parse_slot(name, item, factor_def=None)
    return out
