"""The ``choice`` slot type: one of a list of options.

Options come from one of two places. A policy choice slot (the card) has options with a spoken name
and aliases per language, which reach the type as :attr:`TypeCtx.known_options` (every option the
bank knows) and :attr:`TypeCtx.options` (the caller's, such as the cards on file). A slot declared
with ``constraints.options`` names each option's label by catalog key, read from
:attr:`TypeCtx.labels`. Canonical values are the option values.

An answer is matched deterministically when the words, with carrier words left out ("my", "the",
"one", the slot's own label), equal exactly one option's spoken name or alias; then, when the
question just read options out (:attr:`TypeCtx.listed`), an ordinal ("the second one"). The
resolver's option must be a known one (:meth:`ChoiceType.ground`); whether it is the caller's is
:func:`ground_choice`'s verdict, and a list of candidates passes only as :func:`ground_candidates`
allows. No phrase list beyond the options' own names and aliases and the ordinal words.

Contract: pure, no I/O; imports nothing from the Lambdas, the bridge, the admin API or
``owlbank.policy``. An option name is a common word, so the value is never registered with the
exact-value scrubber; a sensitive answer is masked by the matched phrase's span.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

# The carrier words, the label guard, the ordinals and the yes/no phrases are shared with the other
# parses; they live in ``normalize``.
from owlbank.slots.normalize import (
    CARRIERS,
    ORDINAL_WORDS,
    lang_family,
    names_label,
    normalize,
    normalize_located,
    says_yes_no,
)
from owlbank.slots.normalize import label_words as _label_words
from owlbank.slots.types import Decl, OptionView, Source
from owlbank.slots.types.base import Early, Parsed, ReadBack, TypeCtx, TypeDefaults

__all__ = ["ORDINAL_WORDS", "TYPE", "ChoiceGround", "ChoiceType", "choice_where", "ground_candidates",
           "ground_choice", "keypad_value", "option_where", "ordinal_where"]

ChoiceGround = Literal["caller", "known_other", "none"]

#: The speech sources of a deterministic choice match: the option's spoken name, one of its
#: aliases, or an ordinal reference to the options just listed.
SpeechSource = Literal["speech", "alias", "ordinal"]

#: Keys of ``constraints`` a choice declaration may carry, and of each declared option.
_CONSTRAINT_KEYS = ("options",)
_OPTION_KEYS = frozenset({"value", "labelKey", "label_key", "dtmf"})


# --------------------------------------------------------------------------- deterministic match


def option_where(options: Sequence[OptionView], speech: str | None, lang: str, *,
                 label: str | None = None) -> tuple[OptionView | None, SpeechSource | None, Parsed | None]:
    """The option whose spoken name or alias the caller said.

    Matches when the normalized utterance, with the carrier words (:data:`CARRIERS`, "one" and the
    slot's own ``label`` words) left out, equals one option's spoken name or alias trimmed the same
    way. Exactly one option must match; its spoken name wins over an alias of the same option.
    Returns the option, ``"speech"`` or ``"alias"``, and a :class:`Parsed` whose ``span`` covers
    the kept words in the NFC speech (``None`` when they can't be located); ``(None, None, None)``
    otherwise."""
    if not speech or not options:
        return None, None, None
    norm = normalize(speech, lang)
    if not norm:
        return None, None, None
    drop = CARRIERS[lang_family(lang)] | _label_words(label, lang) | {"one"}

    def strip(text: str) -> str:
        return " ".join(t for t in text.split() if t not in drop)

    stripped = strip(norm)
    found: dict[str, tuple[OptionView, SpeechSource]] = {}
    for opt in options:
        phrases: list[tuple[SpeechSource, str]] = [("speech", opt.name), *(("alias", a) for a in opt.aliases)]
        for source, phrase in phrases:
            phrase_n = normalize(phrase, lang)
            if not phrase_n:
                continue
            if norm == phrase_n or (stripped and stripped == (strip(phrase_n) or phrase_n)):
                prev = found.get(opt.value)
                if prev is None or (prev[1] == "alias" and source == "speech"):
                    found[opt.value] = (opt, source)
    if len(found) != 1:
        return None, None, None
    ((opt, source),) = found.values()
    located = normalize_located(unicodedata.normalize("NFC", speech), lang)
    toks = norm.split()
    at = [i for i, t in enumerate(toks) if t not in drop] or list(range(len(toks)))
    if located is None or len(located) != len(toks):
        return opt, source, Parsed(opt.value)
    return opt, source, Parsed(opt.value, span=(located[at[0]].start, located[at[-1]].end), value_runs=())


def choice_where(d: Decl, speech: str | None, lang: str, labels: Mapping[str, str]) -> Parsed | None:
    """The match against a declaration's ``constraints.options``, their labels read from
    ``labels`` by catalog key. The words, with :data:`CARRIERS` and "one" left out, must equal
    exactly one label trimmed the same way (or the whole utterance must equal it). ``span`` covers
    the kept words in the NFC speech, or the whole utterance on a whole match; ``None`` when the
    words can't be located."""
    if not speech:
        return None
    norm = normalize(speech, lang)
    if not norm:
        return None
    fam = lang_family(lang)

    def kept(t: str) -> bool:
        return t not in CARRIERS[fam] and t != "one"

    def strip(text: str) -> str:
        return " ".join(t for t in text.split() if kept(t))

    stripped = strip(norm)
    matches: list[str] = []
    whole = False
    for opt in d.options():
        label = labels.get(opt["label_key"])
        if not label:
            continue
        label_n = normalize(label, lang)
        if norm == label_n or (stripped and stripped == (strip(label_n) or label_n)):
            matches.append(opt["value"])
            whole = whole or norm == label_n
    if len(matches) != 1:
        return None
    toks = norm.split()
    lo, hi = (0, len(toks)) if whole else _edges([i for i, t in enumerate(toks) if kept(t)])
    located = normalize_located(unicodedata.normalize("NFC", speech), lang)
    if located is None or hi <= lo:
        return Parsed(matches[0])
    return Parsed(matches[0], span=(located[lo].start, located[hi - 1].end), value_runs=())


def _edges(at: list[int]) -> tuple[int, int]:
    return (at[0], at[-1] + 1) if at else (0, 0)


def ordinal_where(text: str | None, lang: str, n: int, *, label: str | None = None
                  ) -> tuple[int, tuple[int, int] | None] | None:
    """The position an ordinal answer picks from a list of ``n`` options just read out.

    ``(index, span)`` when the normalized utterance, with the carrier words left out
    (:data:`CARRIERS`, "one" and the slot's own ``label`` words, as :func:`option_where` trims
    them), is exactly one word of :data:`ORDINAL_WORDS`; "last" is ``n - 1``. ``span`` is the
    ordinal word in the NFC text (``None`` when it can't be located). ``None`` for no ordinal, more
    than one, any other word, an ordinal beyond ``n``, or ``n < 1``."""
    if not text or n < 1:
        return None
    fam = lang_family(lang)
    toks = normalize(text, lang).split()
    drop = CARRIERS[fam] | _label_words(label, lang) | {"one"}
    kept = [i for i, t in enumerate(toks) if t not in drop]
    if len(kept) != 1 or toks[kept[0]] not in ORDINAL_WORDS[fam]:
        return None
    pos = ORDINAL_WORDS[fam][toks[kept[0]]]
    index = n - 1 if pos < 0 else pos
    if index >= n:
        return None
    located = normalize_located(unicodedata.normalize("NFC", text), lang)
    if located is None or len(located) != len(toks):
        return index, None
    tok = located[kept[0]]
    return index, (tok.start, tok.end)


def keypad_value(digits: str, *, explicit: Mapping[str, str], caller: Sequence[str]) -> str | None:
    """The caller's option a key picks for a policy choice slot. An option's own key
    (``explicit``: value -> key) wins, and picks nothing when that option isn't the caller's;
    otherwise a key is a 1-based position among the caller's options that have no key of their
    own."""
    key = (digits or "").strip().rstrip("#")
    for value, k in explicit.items():
        if k == key:
            return value if value in caller else None
    free = [v for v in caller if v not in explicit]
    if key.isdigit() and 1 <= int(key) <= len(free):
        return free[int(key) - 1]
    return None


# --------------------------------------------------------------------------- grounding


def ground_choice(value: object, *, known: Sequence[str], caller: Sequence[str]) -> ChoiceGround:
    """``caller`` for one of the caller's options (that is also a known option), ``known_other``
    for a known option that isn't the caller's, else ``none``. Exact values only."""
    if not isinstance(value, str) or value not in known:
        return "none"
    return "caller" if value in caller else "known_other"


def ground_candidates(values: object, *, caller: Sequence[str]) -> tuple[str, ...] | None:
    """The distinct candidates in order, if ``values`` is a list of the caller's options with at
    least 2 distinct ones; else ``None``. One entry that isn't a caller option refuses the whole
    list: candidates are never filtered into shape."""
    if not isinstance(values, (list, tuple)):
        return None
    out: list[str] = []
    for v in values:
        if not isinstance(v, str) or v not in caller:
            return None
        if v not in out:
            out.append(v)
    return tuple(out) if len(out) >= 2 else None


# --------------------------------------------------------------------------- the type


class ChoiceType(TypeDefaults):
    """One option of a list. Never registered with the exact-value scrubber; masked by span."""

    name: ClassVar[str] = "choice"
    has_options: ClassVar[bool] = True
    declares_options: ClassVar[bool] = True
    registers_exact_value: ClassVar[bool] = False
    span_masked: ClassVar[bool] = True
    prompt_value_names: ClassVar[frozenset[str]] = frozenset({"options"})
    constraint_keys: ClassVar[tuple[str, ...]] = _CONSTRAINT_KEYS
    case_categories: ClassVar[frozenset[str]] = frozenset({
        "choice", "off_script", "correction_of_earlier_slot", "intent_switch", "should_not_accept"})

    # -- options

    @staticmethod
    def views(ctx: TypeCtx) -> tuple[OptionView, ...]:
        """The options a spoken name is matched against: the known options, else the caller's."""
        return ctx.known_options or ctx.options

    @staticmethod
    def declared_views(d: Decl, ctx: TypeCtx) -> tuple[OptionView, ...]:
        """A ``constraints.options`` declaration's options with their catalog labels as spoken
        names (the value when the label is missing)."""
        return tuple(OptionView(value=o["value"], name=ctx.labels.get(o["label_key"], o["value"]))
                     for o in d.options())

    def _values(self, d: Decl, ctx: TypeCtx) -> set[str]:
        """The slot's option values: a declaration's ``constraints.options`` alone when it has
        them (as :func:`owlbank.slots.validators.validate` reads them), else the policy options in
        ``ctx``."""
        if d.options():
            return {o["value"] for o in d.options()}
        return {o.value for o in ctx.known_options} | {o.value for o in ctx.options}

    def hints(self, d: Decl, ctx: TypeCtx) -> tuple[str, ...]:
        """Speech hints: a declaration's option labels, then each known option's spoken name and
        aliases, each once, in order, empty ones left out."""
        out = [v.name for v in self.declared_views(d, ctx)]
        for view in ctx.known_options:
            out.extend([view.name, *view.aliases])
        return tuple(dict.fromkeys(h for h in out if h))

    # -- parsing

    def match_speech(self, text: str, d: Decl, ctx: TypeCtx) -> tuple[Parsed, Source] | None:
        """The deterministic match and its source: a spoken name (``speech``) or alias
        (``alias``) of a known option, or a declared option's label (``speech``); then an ordinal
        over :attr:`TypeCtx.listed` (``ordinal``). An ordinal picks a listed value only when it is
        one of the slot's options. A declaration's own options take precedence over any views in
        ``ctx``, so its labels are matched as declared (the slot's label words are not trimmed)."""
        if d.options():
            parsed = choice_where(d, text, ctx.lang, ctx.labels)
            if parsed is not None:
                return parsed, "speech"
        elif self.views(ctx):
            opt, source, where = option_where(self.views(ctx), text, ctx.lang, label=ctx.label)
            if opt is not None and source is not None and where is not None:
                return where, source
        if ctx.listed:
            hit = ordinal_where(text, ctx.lang, len(ctx.listed), label=ctx.label)
            if hit is not None and self.validate(ctx.listed[hit[0]], d, ctx):
                value = ctx.listed[hit[0]]
                return (Parsed(value, span=hit[1], value_runs=()) if hit[1] is not None
                        else Parsed(value)), "ordinal"
        return None

    def parse_speech(self, text: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        hit = self.match_speech(text, d, ctx)
        return hit[0] if hit is not None else None

    def parse_keypad(self, digits: str, d: Decl, ctx: TypeCtx) -> Parsed | None:
        """A declared option's ``dtmf`` key (default its 1-based position). For policy options, an
        option's own key (:attr:`OptionView.dtmf`, from the known options and the caller's) wins and
        picks nothing when that option isn't the caller's; otherwise a 1-based position among the
        caller's options that have no key of their own (:func:`keypad_value`)."""
        key = (digits or "").strip().rstrip("#")
        if not key:
            return None
        if d.options():
            for opt in d.options():
                if opt["dtmf"] == key:
                    return Parsed(opt["value"])
            return None
        explicit: dict[str, str] = {}
        for view in (*ctx.known_options, *ctx.options):
            if view.dtmf is not None:
                explicit.setdefault(view.value, view.dtmf)
        value = keypad_value(key, explicit=explicit, caller=tuple(o.value for o in ctx.options))
        return Parsed(value) if value is not None else None

    def validate(self, value: str, d: Decl, ctx: TypeCtx) -> bool:
        return isinstance(value, str) and value in self._values(d, ctx)

    def canon(self, value: str, source: Source, d: Decl, ctx: TypeCtx) -> str | None:
        """The option value, surrounding space ignored."""
        if not isinstance(value, str):
            return None
        s = value.strip()
        return s if self.validate(s, d, ctx) else None

    def early(self, partial: str, d: Decl, ctx: TypeCtx) -> Early | None:
        """A partial result that already names exactly one of the caller's options, by name, alias
        or ordinal, and nothing the dialog might read otherwise: no yes/no word (it may be a reply)
        and no other collected slot's label (it may be a correction). A name shared with an option
        the caller doesn't hold is ambiguous in the final parse, so it never finishes early. Only
        policy options (views) finish early; a declaration's labels are matched on the final
        answer alone."""
        if not partial or not ctx.options or d.options():
            return None
        toks = normalize(partial, ctx.lang).split()
        if not toks or says_yes_no(toks, ctx.lang):
            return None
        if ctx.other_labels and names_label(toks, ctx.other_labels, ctx.lang):
            return None
        held = {o.value for o in ctx.options}
        opt, _, _ = option_where(self.views(ctx), partial, ctx.lang, label=ctx.label)
        if opt is not None:
            return Early(opt.value) if opt.value in held else None
        if ctx.listed:
            hit = ordinal_where(partial, ctx.lang, len(ctx.listed), label=ctx.label)
            if hit is not None and ctx.listed[hit[0]] in held and self.validate(ctx.listed[hit[0]], d, ctx):
                return Early(ctx.listed[hit[0]])
        return None

    # -- the constraints

    def check_constraints(self, c: Mapping[str, Any]) -> list[str]:
        """``options``: a list of ``{"value", "labelKey"}`` (``label_key`` too), each with an
        optional one-key ``dtmf``; values distinct and non-empty."""
        problems = [f"unknown constraint {k!r}" for k in sorted(c) if k not in _CONSTRAINT_KEYS]
        if "options" not in c:
            return problems
        opts = c["options"]
        if not isinstance(opts, list) or not opts:
            return [*problems, "options must be a non-empty list"]
        seen: set[str] = set()
        for i, opt in enumerate(opts):
            if not isinstance(opt, Mapping):
                problems.append(f"options[{i}] must be an object")
                continue
            problems.extend(f"options[{i}]: unknown key {k!r}" for k in sorted(opt) if k not in _OPTION_KEYS)
            value = opt.get("value")
            if not isinstance(value, str) or not value:
                problems.append(f"options[{i}].value must be a non-empty string")
            elif value in seen:
                problems.append(f"options[{i}].value {value!r} repeats")
            else:
                seen.add(value)
            dtmf = opt.get("dtmf")
            if dtmf is not None and not (isinstance(dtmf, str) and len(dtmf) == 1 and dtmf.isdigit()):
                problems.append(f"options[{i}].dtmf must be one keypad digit")
        return problems

    # -- resolver

    def canonical_clause(self) -> str:
        return "the option's value exactly (from known_options) for a choice slot"

    def kind_clauses(self) -> Mapping[str, str]:
        return {
            "exact": "(for a choice, the option's spoken name or an alias)",
            "inferred": "(for a choice, an option described rather than named)",
            "correction": "(for a choice slot, one of its option values)",
        }

    def ground(self, model_value: str, utterance: str, d: Decl, ctx: TypeCtx) -> str | None:
        """The resolver's option, exactly as one of the slot's option values. Whether the caller
        holds it is :func:`ground_choice`'s verdict, in the dialog."""
        known = ({o["value"] for o in d.options()} if d.options()
                 else {o.value for o in self.views(ctx)})
        return model_value if isinstance(model_value, str) and model_value in known else None

    # -- presentation

    def spoken(self, value: str, lang: str, ctx: TypeCtx) -> str:
        """The option's spoken name in the call's language, else the value as written."""
        for view in (*ctx.known_options, *ctx.options):
            if view.value == value and view.name:
                return view.name
        return value

    def readback(self, value: str, d: Decl, ctx: TypeCtx, *, sensitive: bool) -> ReadBack | None:
        """An inferred option is confirmed by name; never a sensitive one."""
        if sensitive or not self.validate(value, d, ctx):
            return None
        return ReadBack(self.spoken(value, ctx.lang, ctx))

    def scrub_forms(self, value: str, lang: str) -> tuple[str, ...]:
        """Nothing: an option name would scrub ordinary text, so the value is never registered."""
        return ()


TYPE = ChoiceType()
