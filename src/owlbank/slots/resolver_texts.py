"""The resolver's bank-authored text: slot hints, worked examples and per-language notes.

Contract: all of it reaches the model only in the per-call request (``slot.hint``, ``examples``,
``language_notes``), never in the system text, so the system text stays the same for every caller
and cached. None of it can change what the resolver may return: the code grounds every value.

The checks here are the one rule set for this text, shared by seed, the slot policy validator and
run-time loading:

* a hint is a non-empty text of at most :data:`MAX_HINT_CHARS` characters with no run of four or
  more digits (so a real value can't sit in it);
* an example is a reply (``said``, 1 to :data:`MAX_SAID_CHARS` characters) and the answer to record
  for it: :data:`~owlbank.slots.types.NO_ANSWER`, or a value the slot's type accepts and grounds
  against that very reply, so no example teaches a value the code refuses. A choice answer must be
  one of the real options: the slot's own, or for a type default an option of a policy choice slot
  (:func:`choice_option_values`). Every long digit run in an example is in the repository's
  fictional ranges. At most :data:`MAX_EXAMPLES` per language.

Catalog entries: ``resolver.language_notes`` (plain text) and ``resolver.examples.<type>`` (a JSON
list of ``{"said", "answer"}``), one per language. :func:`catalog_texts` reads them for one
language, leaving out what doesn't pass the checks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any, Final, Protocol

from .types import NO_ANSWER, Decl, OptionView, ResolverExample, ResolverTexts
from .types.base import SlotType, TypeCtx
from .types.registry import REGISTRY

LANGUAGE_NOTES_KEY: Final = "resolver.language_notes"
EXAMPLES_KEY_PREFIX: Final = "resolver.examples."

MAX_HINT_CHARS: Final = 300
MAX_EXAMPLES: Final = 8
MAX_SAID_CHARS: Final = 200
EXAMPLE_FIELDS: Final = ("said", "answer")
EXAMPLE_KINDS: Final = ("intent_switch", "decline", "escalate", "repeat")
_HINT_DIGITS = re.compile(r"\d{4,}")


def examples_key(slot_type: str) -> str:
    """The catalog key of a slot type's default examples."""
    return f"{EXAMPLES_KEY_PREFIX}{slot_type}"


def hint_problem(hint: object) -> str | None:
    """Why ``hint`` can't be a slot hint, or ``None`` when it can."""
    if not isinstance(hint, str) or not hint.strip():
        return "must be a non-empty string"
    if len(hint) > MAX_HINT_CHARS:
        return f"must be at most {MAX_HINT_CHARS} characters"
    if _HINT_DIGITS.search(hint):
        return "must not hold 4 or more digits in a row"
    return None


def _unfictional(said: str, answer: str, lang: str) -> bool:
    """Whether the reply holds a long digit run, spoken or written, outside the fictional ranges,
    or the answer is such a run (a date or an amount is not a run). Imported on use: the cases
    module imports the resolver."""
    from .cases import LONG_RUN, is_fictional, long_runs

    runs = long_runs(said, (lang,))
    if answer.isdigit() and len(answer) >= LONG_RUN:
        runs.append(answer)
    return any(not is_fictional(d) for d in runs)


def default_decl(t: SlotType, answer: str) -> Decl:
    """The declaration a type's default example is checked against: the answer's length as an
    exact ``length`` where the type takes one (digits grounding needs it), else no constraints."""
    c = {"length": len(answer)}
    return Decl(slot_type=t.name, constraints=c if not t.check_constraints(c) else {})


def example_problem(ex: ResolverExample, t: SlotType, decl: Decl | None, *, lang: str, today: date,
                    options: Sequence[str] = ()) -> str | None:
    """Why ``ex`` can't be an example for a slot of type ``t`` (``decl``; ``None``: a type default,
    checked against :func:`default_decl`), or ``None`` when it can. ``options`` are the option
    values a choice answer must be one of: the slot's policy options, or for a type default every
    policy choice slot's (:func:`choice_option_values`)."""
    if not ex.said.strip() or len(ex.said) > MAX_SAID_CHARS:
        return f"said must be 1..{MAX_SAID_CHARS} characters"
    if ex.kind is not None and (ex.kind not in EXAMPLE_KINDS or ex.answer != NO_ANSWER):
        return f"kind must be one of {', '.join(EXAMPLE_KINDS)}, with answer {NO_ANSWER}"
    if _unfictional(ex.said, ex.answer, lang):
        return "holds a long number outside the fictional ranges"
    if ex.answer == NO_ANSWER:
        return None
    d = decl if decl is not None else default_decl(t, ex.answer)
    views = tuple(OptionView(value=v, name=v) for v in options)
    ctx = TypeCtx(lang=lang, today=today, options=views, known_options=views)
    if not t.validate(ex.answer, d, ctx):
        return "answer is not a valid value for the slot"
    if t.ground(ex.answer, ex.said, d, ctx) != ex.answer:
        return "answer is not grounded by its own reply"
    return None


def parse_examples(raw: object, t: SlotType, decl: Decl | None, *, lang: str, today: date,
                   options: Sequence[str] = ()) -> tuple[tuple[ResolverExample, ...], list[tuple[str, str]]]:
    """The valid examples in ``raw`` (a list of ``{"said", "answer"}``) and every problem as
    ``(where, message)``, ``where`` an index suffix such as ``[2]`` (empty for the list itself).
    Entries past :data:`MAX_EXAMPLES` are dropped."""
    if not isinstance(raw, list):
        return (), [("", "must be a list of {said, answer} objects")]
    problems: list[tuple[str, str]] = []
    if len(raw) > MAX_EXAMPLES:
        problems.append(("", f"at most {MAX_EXAMPLES} examples"))
        raw = raw[:MAX_EXAMPLES]
    out: list[ResolverExample] = []
    for i, entry in enumerate(raw):
        where = f"[{i}]"
        if (not isinstance(entry, Mapping) or not set(EXAMPLE_FIELDS) <= set(entry) <= {*EXAMPLE_FIELDS, "kind"}
                or not all(isinstance(v, str) for v in entry.values())):
            problems.append((where, "must be an object with string said and answer, and optionally kind"))
            continue
        ex = ResolverExample(said=entry["said"], answer=entry["answer"], kind=entry.get("kind"))
        why = example_problem(ex, t, decl, lang=lang, today=today, options=options)
        if why is not None:
            problems.append((where, why))
            continue
        out.append(ex)
    return tuple(out), problems


class CatalogReader(Protocol):
    """What :func:`catalog_texts` reads from a prompt catalog (:class:`owlbank.catalog.PromptCatalog`)."""

    def has(self, key: str, lang: str) -> bool: ...

    def template(self, key: str, lang: str) -> str: ...


class _OptionValue(Protocol):
    @property
    def value(self) -> str: ...


class _DeclType(Protocol):
    @property
    def slot_type(self) -> str: ...


class SlotOptions(Protocol):
    """What :func:`choice_option_values` reads from a slot's settings
    (:class:`owlbank.slot_policy.SlotSettings`)."""

    @property
    def decl(self) -> _DeclType: ...

    @property
    def options(self) -> Sequence[_OptionValue]: ...


def choice_option_values(settings: Iterable[SlotOptions]) -> tuple[str, ...]:
    """Every option value of the policy's choice slots, sorted: what a choice type default's answer
    must be one of."""
    return tuple(sorted({o.value for s in settings if REGISTRY[s.decl.slot_type].declares_options for o in s.options}))


def examples_from_text(text: str, t: SlotType, *, lang: str, today: date, options: Sequence[str] = ()
                       ) -> tuple[tuple[ResolverExample, ...], list[tuple[str, str]]]:
    """A catalog ``resolver.examples.<type>`` text as checked type defaults, and its problems.
    ``options``: as :func:`example_problem`'s, for the choice type."""
    try:
        raw: Any = json.loads(text)
    except ValueError:
        return (), [("", "must be a JSON list of {said, answer} objects")]
    return parse_examples(raw, t, None, lang=lang, today=today, options=options)


def catalog_texts(catalog: CatalogReader, lang: str, *, today: date, choice_options: Sequence[str],
                  registry: Mapping[str, SlotType] = REGISTRY) -> tuple[ResolverTexts, list[str]]:
    """The resolver's text for ``lang`` from ``catalog``: the language notes and each registered
    type's default examples. ``choice_options`` are the values a choice default's answer must be
    one of (:func:`choice_option_values` of the policy's slots). A default that fails its checks is
    left out; each problem is named by catalog key and index, never with the text."""
    problems: list[str] = []
    notes = catalog.template(LANGUAGE_NOTES_KEY, lang) if catalog.has(LANGUAGE_NOTES_KEY, lang) else ""
    by_type: dict[str, tuple[ResolverExample, ...]] = {}
    for name, t in registry.items():
        key = examples_key(name)
        if not catalog.has(key, lang):
            continue
        exs, issues = examples_from_text(catalog.template(key, lang), t, lang=lang, today=today,
                                         options=choice_options)
        problems.extend(f"{key}{where} ({lang}): {msg}" for where, msg in issues)
        if exs:
            by_type[name] = exs
    return ResolverTexts(language_notes=notes.strip(), type_examples=by_type), problems


def example_docs(examples: Iterable[ResolverExample]) -> list[dict[str, str]]:
    """Examples as JSON objects, in order."""
    return [e.to_doc() for e in examples]
