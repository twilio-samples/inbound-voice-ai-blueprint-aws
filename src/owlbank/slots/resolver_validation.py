"""The resolver validation record: ``data/resolver_validation.json``.

Contract: the record names, by hash, everything the resolver's answers depend on besides the
caller's words and the code that grounds them. :func:`contract_parts` computes those parts from the
code and the seed data:

* ``system_text`` and ``tool_spec``: the assembled system text and the tool spec of each mode;
* ``default_model_id``: the resolver's default model (the infra default must equal it);
* ``language_notes``: every language's ``resolver.language_notes``;
* ``type_examples``: every type's ``resolver.examples.<type>``, per language;

both as :class:`~owlbank.catalog.PromptCatalog` serves them (the published entry of the highest
version), so a draft or an older version changes nothing and the served text is what is hashed;
* ``slots``: every slot's ``resolverHint``, ``resolverExamples`` and ``resolverTypeExamples``,
  for the slots that set any of them, and (under the use's id) every slot use's ``resolverHint``
  and ``resolverExamples`` overrides, for the uses that set any.

Seeding writes these fields from ``data/policy.json`` over any live value (``scripts/seed.py``), so
what is hashed here is what a seeded table serves.

A text is hashed exactly as written, so one changed character changes its hash.

The record holds ``parts`` (what it was written for), their combined ``contract_sha256``,
``cases_sha256`` (for information only: a case edit needs no paid run) and ``validated``: ``null``
until a passing full ``scripts/resolver_suite.py`` run confirms the contract, then one entry per
mode a passing run sent to the model: the run's summary with the ``contract_sha256`` of that mode's
parts (:func:`mode_parts`: the shared parts with only that mode's system text and tool spec). A run
confirms only the modes it sent, so a mode no run sent is never confirmed by another's run.
:func:`status` compares a record with the current parts. The offline tests fail on a stale part,
and on a confirmation for another contract; seed refuses stale notes, examples and hints, and a
record that doesn't confirm every mode the seeded policy can use (:func:`required_modes`).

The file is committed and reviewed, so :func:`dumps` is deterministic: keys sorted, two-space
indent, one trailing newline. No I/O beyond :func:`load` and :func:`save`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from owlbank.catalog import PromptCatalog
from owlbank.slot_policy import USE_RESOLVER_FIELDS, USES_SECTION

from .resolver import DEFAULT_MODEL_ID, system_text, tool_spec
from .resolver_texts import EXAMPLES_KEY_PREFIX, LANGUAGE_NOTES_KEY

RECORD_VERSION: Final = 1
MODES: Final = ("assisted", "generative")
SLOT_FIELDS: Final = ("resolverHint", "resolverExamples", "resolverTypeExamples")
#: The part groups seed writes to the tables (the rest is code).
SEEDED_GROUPS: Final = ("language_notes", "type_examples", "slots")

_NOTES: Final = (
    "Written by scripts/resolver_suite.py after a passing full run (no filters, the default cases "
    "file and model, at least 3 repeats); never by hand. parts are the hashes the run was made on; "
    "validated is null until such a run confirms them, then holds one entry per mode a run sent.",
    "tests/unit/test_resolver_validation.py fails when a part no longer matches the code or the "
    "seed data, and scripts/seed.py refuses stale language notes, examples and hints, and a record "
    "no passing run has confirmed (except --allow-unvalidated-prompt at stage dev).",
)


class RecordError(ValueError):
    """A record file that doesn't match its schema."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(doc: Any) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def contract_parts(catalog: Mapping[str, Any], policy: Mapping[str, Any]) -> dict[str, Any]:
    """The current parts from the catalog and policy seed documents (``data/prompt_catalog.json``
    and ``data/policy.json`` as parsed JSON). Catalog texts are read through
    :class:`~owlbank.catalog.PromptCatalog`, exactly per language with no fallback, as the resolver
    reads them (:func:`~owlbank.slots.resolver_texts.catalog_texts`)."""
    served = PromptCatalog.from_dict(catalog)
    notes: dict[str, str] = {}
    examples: dict[str, dict[str, str]] = {}
    example_keys = sorted(k for k in served.keys if k.startswith(EXAMPLES_KEY_PREFIX))
    for lang in served.languages:
        if served.has(LANGUAGE_NOTES_KEY, lang):
            notes[lang] = sha256(served.template(LANGUAGE_NOTES_KEY, lang))
        for key in example_keys:
            if served.has(key, lang):
                examples.setdefault(key.removeprefix(EXAMPLES_KEY_PREFIX), {})[lang] = sha256(
                    served.template(key, lang))
    slots: dict[str, str] = {}
    raw_slots = policy.get("slots")
    for name, item in (raw_slots.items() if isinstance(raw_slots, Mapping) else ()):
        if isinstance(item, Mapping):
            own = {f: item[f] for f in SLOT_FIELDS if f in item}
            if own:
                slots[name] = sha256(_canonical(own))
    raw_uses = policy.get(USES_SECTION)
    for use_id, item in (raw_uses.items() if isinstance(raw_uses, Mapping) else ()):
        if isinstance(item, Mapping):
            own = {f: item[f] for f in USE_RESOLVER_FIELDS if f in item}
            if own:
                slots[use_id] = sha256(_canonical(own))
    return {
        "system_text": {m: sha256(system_text(m == "generative")) for m in MODES},
        "tool_spec": {m: sha256(_canonical(tool_spec(m == "generative"))) for m in MODES},
        "default_model_id": DEFAULT_MODEL_ID,
        "language_notes": notes,
        "type_examples": examples,
        "slots": slots,
    }


def contract_hash(parts: Mapping[str, Any]) -> str:
    """One hash over every part."""
    return sha256(_canonical(parts))


def mode_parts(parts: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """The parts a run in ``mode`` depends on: every shared part, and only ``mode``'s system text
    and tool spec."""
    out = dict(parts)
    for group in ("system_text", "tool_spec"):
        by_mode = parts.get(group)
        out[group] = {mode: by_mode.get(mode) if isinstance(by_mode, Mapping) else None}
    return out


def mode_hash(parts: Mapping[str, Any], mode: str) -> str:
    return contract_hash(mode_parts(parts, mode))


def required_modes(policy: Mapping[str, Any]) -> tuple[str, ...]:
    """The modes the policy seed document can send to the model: ``assisted`` always, and
    ``generative`` when ``slot_resolution.generative_enabled`` is true."""
    r = policy.get("slot_resolution")
    generative = isinstance(r, Mapping) and r.get("generative_enabled") is True
    return MODES if generative else ("assisted",)


def cases_hash(cases_doc: Mapping[str, Any]) -> str:
    return sha256(_canonical(cases_doc))


def _flatten(parts: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in parts.items():
        name = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, f"{name}."))
        else:
            out[name] = v
    return out


def differing(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """The dotted names of every part that is added, removed or changed, sorted."""
    a, b = _flatten(recorded), _flatten(current)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


@dataclass(frozen=True, slots=True)
class Status:
    """How a record stands against the current parts. ``stale``: parts that differ from the
    record's. ``pending``: no run has confirmed the record yet. ``confirmed_modes``: the modes a
    passing run confirmed exactly the current parts of (:func:`mode_parts`)."""

    stale: tuple[str, ...]
    pending: bool
    confirmed_modes: tuple[str, ...]

    def stale_in(self, groups: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(s for s in self.stale if s.split(".", 1)[0] in groups)

    def confirmed_for(self, modes: tuple[str, ...]) -> bool:
        """Whether every mode in ``modes`` is confirmed (never for no mode)."""
        return bool(modes) and all(m in self.confirmed_modes for m in modes)


def _confirmed_modes(validated: object, parts: Mapping[str, Any]) -> tuple[str, ...]:
    if not isinstance(validated, Mapping):
        return ()
    return tuple(m for m in MODES if isinstance(validated.get(m), Mapping)
                 and validated[m].get("contract_sha256") == mode_hash(parts, m))


def status(record: Mapping[str, Any], parts: Mapping[str, Any]) -> Status:
    validated = record.get("validated")
    return Status(stale=tuple(differing(record.get("parts") or {}, parts)),
                  pending=validated is None, confirmed_modes=_confirmed_modes(validated, parts))


def build(parts: Mapping[str, Any], *, cases_sha256: str,
          validated: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
    """A record for ``parts``. ``validated`` is ``None`` (or empty) for a record no run has
    confirmed, else a run summary per confirmed mode; each one's ``contract_sha256`` is set here to
    that mode's hash of these parts, so it always names them."""
    unknown = set(validated or ()) - set(MODES)
    if unknown:
        raise RecordError(f"validated names an unknown mode: {sorted(unknown)}")
    record: dict[str, Any] = {"_notes": list(_NOTES), "version": RECORD_VERSION,
                              "parts": dict(parts), "contract_sha256": contract_hash(parts),
                              "cases_sha256": cases_sha256, "validated": None}
    if validated:
        record["validated"] = {m: {**summary, "contract_sha256": mode_hash(parts, m)}
                               for m, summary in validated.items()}
    return record


def confirm(previous: Mapping[str, Any] | None, parts: Mapping[str, Any], *, cases_sha256: str,
            modes: tuple[str, ...], summary: Mapping[str, Any]) -> dict[str, Any]:
    """The record after a passing full run that sent ``modes``: ``summary`` confirms each of them;
    a mode the run didn't send keeps ``previous``'s confirmation only while it still names that
    mode's current parts."""
    if not modes:
        raise RecordError("a run that sent no mode confirms nothing")
    earlier = previous.get("validated") if previous is not None else None
    kept: dict[str, dict[str, Any]] = {}
    if isinstance(earlier, Mapping):
        kept = {m: {k: v for k, v in earlier[m].items() if k != "contract_sha256"}
                for m in _confirmed_modes(earlier, parts) if m not in modes}
    return build(parts, cases_sha256=cases_sha256,
                 validated={**kept, **{m: dict(summary) for m in modes}})


def dumps(record: Mapping[str, Any]) -> str:
    return json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def parse(doc: Any) -> dict[str, Any]:
    """``doc`` checked against the record's schema."""
    if not isinstance(doc, Mapping):
        raise RecordError("the record must be an object")
    want = {"_notes", "version", "parts", "contract_sha256", "cases_sha256", "validated"}
    if set(doc) != want:
        raise RecordError(f"the record's keys must be {sorted(want)}")
    if doc["version"] != RECORD_VERSION:
        raise RecordError(f"version must be {RECORD_VERSION}")
    if not isinstance(doc["parts"], Mapping):
        raise RecordError("parts must be an object")
    if doc["contract_sha256"] != contract_hash(doc["parts"]):
        raise RecordError("contract_sha256 doesn't match parts")
    v = doc["validated"]
    if v is not None and not (
            isinstance(v, Mapping) and v and set(v) <= set(MODES)
            and all(isinstance(e, Mapping) and isinstance(e.get("contract_sha256"), str) for e in v.values())):
        raise RecordError("validated must be null or an object of modes, each with contract_sha256")
    return dict(doc)


def load(path: Path) -> dict[str, Any]:
    return parse(json.loads(path.read_text(encoding="utf-8")))


def save(path: Path, record: Mapping[str, Any]) -> None:
    path.write_text(dumps(record), encoding="utf-8")


def load_data(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The parsed catalog, policy and cases seed documents in ``data_dir``."""
    def read(name: str) -> dict[str, Any]:
        doc = json.loads((data_dir / name).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise RecordError(f"{name} must be an object")
        return doc

    return read("prompt_catalog.json"), read("policy.json"), read("resolver_cases.json")
