"""scripts/resolver_suite.py: the live resolver suite, every shared case against the real model.

Runs every case of the shared cases file (``data/resolver_cases.json``, loaded by
:mod:`owlbank.slots.cases`) through the slot engine and the dialog with
:class:`~owlbank.slots.resolver.BedrockResolver`, grounding included, as a call runs one turn, and
``--repeats`` times (default 3) because model answers vary. Each run's action is scored as one
outcome (:data:`OUTCOME_OF_ACTION`):

* ``accepted`` (a value stored): wrong (a **wrong accept**) when the value differs from
  ``expect_value``, the slot it lands on differs from ``expect_target`` (else the slot asked), or
  the case is ``should_not_accept``;
* ``proposed`` (a value offered for confirmation): a **wrong proposal** when the value or its slot
  differs; for a ``should_not_accept`` case it counts as a wrong accept;
* ``asked`` (asked again, clarified or given up): correct when the case expects no value and no
  routing; otherwise not correct, but never wrong;
* ``routed`` (an intent switch or a command): wrong when its kind differs from ``expect_kind``.

A case is correct only if every repeat is.

**Report** (printed, and in the result file): overall and by slot type, language, category and
expected kind: correct rate (per case), wrong-accept, wrong-proposal and safe re-ask rates (per
run), model outcomes, latency p50 and p90 of the runs that called the model (nearest rank, the
bench's :func:`~scripts.bench.slot_model_bench.pct`), and the generative fallback rate.

**Gates.** The run fails (exit 1) if any run of a case for a sensitive slot (the policy's or the
test slot's ``sensitive``, the asked slot or the corrected one) or of a ``should_not_accept`` case
accepts a wrong value, or if a category's case correct rate is under its ``min_correct``, or its
run wrong-accept or wrong-proposal rate is over ``max_wrong_accept`` / ``max_wrong_proposal``
(``thresholds`` in the cases file).

**Guards.** Before the first model call the suite prints the number of calls (an upper bound: a
case the deterministic stages settle makes none) and an estimated cost from the bench's
:data:`~scripts.bench.slot_model_bench.PRICES`, and runs only with ``--yes`` or
``OWLBANK_RESOLVER_SUITE_CONFIRM=1`` (the pytest entry point's stand-in). It then applies the
bench's invocation logging guard: it refuses while Bedrock invocation logging delivers text in
``--region``, unless ``--accept-text-logging`` (dev or test only). A refusal, or credentials
that can't read the logging configuration, exits 2 before any model call.

**Trials.** ``--hint <slot or use>=<text>`` tries a hint for the cases asking that slot or use;
it is checked as a saved hint is (at most 300 characters, no four digits in a row).
``--system-text <file>`` tries a resolver system prompt in place of the fixed one (the
generative addition is still appended in generative mode). A trial run never writes the baseline
or the validation record. A case's hint (or a trial one) goes into the request's ``slot.hint``
through :func:`apply_hint`, in place of the slot's own; a case with none keeps the slot's.

**Validation record.** A full passing run (no ``--ids``, ``--langs`` or ``--categories`` filter, no
trial, the default cases file and model, at least :data:`RECORD_MIN_REPEATS` repeats, no gate
failed; the latency stop doesn't prevent it) rewrites ``data/resolver_validation.json``
(:mod:`owlbank.slots.resolver_validation`) with the current parts and the run's summary, so the
offline staleness test and seed's gate accept the system text, tool spec, language notes,
examples and hints it ran on. It confirms only the modes it sent to the model (each request's
``generative`` flag): a ``--mode generative`` run also sends assisted requests for the slots the
mode decision lowers, and an assisted run never confirms the generative text. A mode the run
didn't send keeps an earlier confirmation while that mode's parts are unchanged.

**Output.** The result file (``<label>-<UTC>.json`` in the output folder) holds case IDs, kinds,
outcomes, counts and latencies, never an utterance, question, label, hint or value.
``--write-baseline`` also writes it to ``data/resolver_baseline.json`` when no gate failed, so a change of prompt,
model, guidance or hint shows as per-case differences. The baseline adds ``thresholds``: per category,
``min_correct`` is the category's case correct rate less one case's share (1 / its case count), rounded
down to two decimals and never below 0 (:func:`baseline_thresholds`), and both wrong rates stay capped at
0; they are printed for the cases file, which changes only by an edit that says why.

**Void runs.** A throttled or failing Bedrock is infrastructure noise, not a wrong answer. Every
model call that ends in ``timeout`` (the budget passed, or no free worker) or ``error`` is counted
and reported in every run. When they are more than :data:`VOID_MAX_FAILED_SHARE` of the model calls,
the run is void: it prints ``RUN VOID``, writes neither the baseline nor the validation record,
and exits 4 before any gate or the latency stop is looked at. At or under the limit each one still
scores as not correct, so a few failures can only lower the rates.

Exit codes: 0 pass, 1 a gate failed, 2 refused, 3 the latency stop (a p90 over 1.0 s, as the
bench) when no gate failed, 4 the run is void (too many model calls timed out or failed; rerun
later).

The suite changes no production behaviour and must run only against a sandbox account the owner
may bill. Usage (repository root)::

    uv run python scripts/resolver_suite.py --list
    uv run python scripts/resolver_suite.py --profile <profile> --repeats 3 --yes --write-baseline
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, Literal, Protocol

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):  # run as a file: make `scripts` importable
    sys.path.insert(0, str(ROOT))

from owlbank.catalog import PromptCatalog  # noqa: E402
from owlbank.policy import Policy  # noqa: E402
from owlbank.slot_policy import Mode, ResolutionSettings, SlotSettings  # noqa: E402
from owlbank.slots import cases as cases_file  # noqa: E402
from owlbank.slots import generative  # noqa: E402
from owlbank.slots import resolver_validation as validation  # noqa: E402
from owlbank.slots.collector import (  # noqa: E402
    Accept,
    Answer,
    ApplyCorrection,
    Cancel,
    CollectedRef,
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
    ReadBack,
    Reask,
    Repeat,
    Resume,
    SlotPolicyView,
    StepAction,
    collect,
)
from owlbank.slots.modes import mode_decision  # noqa: E402
from owlbank.slots.resolver import (  # noqa: E402
    DEFAULT_MODEL_ID,
    GENERATIVE_PROMPT,
    BedrockResolver,
    Resolver,
    ResolverOutput,
    ResolverRequest,
)
from owlbank.slots.resolver_texts import catalog_texts, choice_option_values, hint_problem  # noqa: E402
from owlbank.slots.types import OptionView, Resolution, ResolverTexts  # noqa: E402
from scripts.bench.slot_model_bench import (  # noqa: E402 - the bench's guard and prices, not copies
    DEFAULT_REGION,
    LATENCY_STOP_P90_MS,
    Price,
    logging_blocks,
    logging_check,
    make_client_for,
    pct,
    price_for,
    read_logging_config,
)

DATA = ROOT / "data"
POLICY_PATH = DATA / "policy.json"
CATALOG_PATH = DATA / "prompt_catalog.json"
BASELINE_PATH = DATA / "resolver_baseline.json"
VALIDATION_PATH = DATA / "resolver_validation.json"
#: The fewest repeats a run that writes the validation record may use: model answers vary, so a
#: single pass confirms too little.
RECORD_MIN_REPEATS = 3
RESULTS_DIR = ROOT / "bench" / "results"
DEFAULT_LABEL = "resolver-suite"
#: The flow name the suite's resolver calls and mode decisions carry (logs only).
SUITE_FLOW = "resolver_suite"
CONFIRM_ENV = "OWLBANK_RESOLVER_SUITE_CONFIRM"
#: Mean tokens per resolver call in assisted mode, from the slot model bench's run of 2026-10-20
#: (the bench result of 2026-10-21): enough for an order-of-magnitude
#: estimate, which is all the confirmation needs.
EST_INPUT_TOKENS: Final = 361
EST_OUTPUT_TOKENS: Final = 126

EXIT_PASS, EXIT_GATE, EXIT_REFUSED, EXIT_LATENCY, EXIT_VOID = 0, 1, 2, 3, 4
#: The largest share of model calls that may time out or fail before a run is void: past it the
#: rates measure Bedrock's availability, not the resolver's answers.
VOID_MAX_FAILED_SHARE: Final = 0.05
#: The model outcomes of a call that produced no answer for infrastructure reasons.
FAILED_MODEL_OUTCOMES: Final = frozenset({"timeout", "error"})

Outcome = Literal["accepted", "proposed", "asked", "routed", "error"]

#: Every dialog action as a scoring outcome. ``NotAvailable`` offers the caller's option on file
#: in place of the one named, which is a question about the slot, not the caller's answer read
#: back, so it is ``asked``. The confirm flow's own actions can't come from the suite's turns (a
#: factor-style flow); one that did would be the suite's fault, so it scores as an error, never as
#: correct. A test checks that every action type is here.
OUTCOME_OF_ACTION: Final[Mapping[type, Outcome]] = {
    Accept: "accepted",
    ApplyCorrection: "accepted",
    ReadBack: "proposed",
    ConfirmOption: "proposed",
    Reask: "asked",
    Disambiguate: "asked",
    NotAvailable: "asked",
    GiveUp: "asked",
    KeypadReminder: "asked",
    IntentSwitch: "routed",
    Command: "routed",
    Repeat: "routed",
    Execute: "error",
    Cancel: "error",
    ConfirmInterrupted: "error",
    Resume: "error",
}
#: The kinds a routed action has: an intent switch, or a command's kind.
ROUTED_KINDS: Final[frozenset[str]] = frozenset({"intent_switch", "repeat", "escalate", "cancel",
                                                 "decline"})


# ----------------------------------------------------------------------------- the environment


@dataclass(frozen=True)
class SuiteEnv:
    """What a turn needs besides the case: the cases file, every slot's settings (the policy's and
    the file's test slots), the catalog, the resolver budget and the run's mode (``assisted`` or
    ``generative``: the configured mode, which the mode decision may lower per slot)."""

    cases: cases_file.CasesFile
    settings: Mapping[str, SlotSettings]
    catalog: PromptCatalog
    entries: tuple[Mapping[str, Any], ...]
    budget_ms: int
    mode: Mode = "assisted"
    #: The parsed seed documents the run's validation record hashes.
    catalog_doc: Mapping[str, Any] | None = None
    policy_doc: Mapping[str, Any] | None = None
    cases_doc: Mapping[str, Any] | None = None

    @classmethod
    def load(cls, cases_path: Path = cases_file.DEFAULT_PATH, *, policy_path: Path = POLICY_PATH,
             catalog_path: Path = CATALOG_PATH, mode: Mode = "assisted") -> SuiteEnv:
        cf = cases_file.load(cases_path)
        raw_policy = json.loads(policy_path.read_text(encoding="utf-8"))
        policy = Policy.from_dict(raw_policy)
        raw_catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        settings = cases_file.slot_settings(cf, {n: policy.slot(n) for n in policy.slots()})
        return cls(cases=cf, settings=settings, catalog=PromptCatalog.from_dict(raw_catalog),
                   entries=tuple(raw_catalog["entries"]),
                   budget_ms=policy.slot_resolution.resolver_budget_ms, mode=mode,
                   catalog_doc=raw_catalog, policy_doc=raw_policy,
                   cases_doc=json.loads(cases_path.read_text(encoding="utf-8")))

    def resolver_texts(self, lang: str) -> ResolverTexts:
        """The resolver's catalog text for ``lang``, as the front door reads it; a default that
        fails its checks is left out, as at run time."""
        return catalog_texts(self.catalog, lang, today=self.cases.today,
                             choice_options=choice_option_values(self.settings.values()))[0]

    def labels(self, lang: str) -> dict[str, str]:
        return {e["key"]: e["text"] for e in self.entries if e["lang"] == lang}

    def options(self, s: SlotSettings, lang: str) -> tuple[OptionView, ...]:
        """A choice slot's policy options in ``lang``: catalog spoken name and aliases."""
        out = []
        for o in s.options:
            key = generative.option_key(s.name, o.value)
            name = self.catalog.text(key, lang) if self.catalog.has(key, lang) else o.value
            out.append(OptionView(value=o.value, name=name, aliases=tuple(o.aliases.get(lang, ()))))
        return tuple(out)

    def mode_for(self, case: cases_file.ResolverCase, s: SlotSettings) -> Mode:
        """``deterministic`` for a deterministic case; otherwise the run's mode as the configured
        one and the ceiling, as the mode decision lowers it for the slot (generative only on a
        non-sensitive choice slot)."""
        if case.mode == "deterministic":
            return "deterministic"
        r = ResolutionSettings(default_mode="assisted", generative_enabled=True,
                               resolver_budget_ms=self.budget_ms)
        return mode_decision(s, r, SUITE_FLOW, self.mode, raw_mode=self.mode, raw_flow_mode=None,
                             raw_default="assisted").effective

    def sensitive(self, case: cases_file.ResolverCase) -> bool:
        """The asked slot or the slot the case corrects is declared sensitive."""
        names = [case.asks] + ([case.expect_target] if case.expect_target else [])
        return any(self.settings[n].sensitive for n in names if n in self.settings)

    def slot_type(self, case: cases_file.ResolverCase) -> str:
        return str(self.settings[case.asks].decl.slot_type)


# ----------------------------------------------------------------------------- the turn adapter


def resolve_turn(case: cases_file.ResolverCase, resolver: Resolver | None, *, env: SuiteEnv,
                 note: Callable[[Resolution], None] | None = None) -> StepAction:
    """The seam between the suite and the slot code: one case as one fresh answer through
    :func:`~owlbank.slots.collector.collect`, as the front door runs it. Everything else in the
    suite scores the returned action only.

    ``note`` receives the grounded resolution, for the model outcome and the fallback check; it
    never reaches the result file. The flow owns the asked slot and every collected slot, each held
    and with no API call since, so a correction is judged on what the model read, not on which flow
    asked."""
    s = env.settings[case.asks]
    lang = case.lang
    mode = env.mode_for(case, s)
    labels = env.labels(lang)
    refs = tuple(CollectedRef(name=r.slot, slot_type=str(env.settings[r.slot].decl.slot_type),
                              scope=r.scope,  # type: ignore[arg-type]  # checked by the loader
                              at_api_call=0, verified=r.verified, held=True)
                 for r in case.collected)
    snap = FlowSnapshot(flow=SUITE_FLOW, slot=s.name, use=f"{SUITE_FLOW}.{s.name}", collected=refs,
                        owned=frozenset({s.name, *(r.slot for r in case.collected)}),
                        caller_options={r.slot: tuple(o.value for o in env.settings[r.slot].options)
                                        for r in case.collected
                                        if env.settings[r.slot].decl.slot_type == "choice"},
                        modes={s.name: {"configured": mode, "source": "suite", "ceiling": mode,
                                        "effective": mode, "capped": None}})
    view = CollectView(
        question_text=case.question, labels=labels,
        option_views={n: env.options(st, lang) for n, st in env.settings.items()
                      if st.decl.slot_type == "choice"},
        command_words=env.catalog.commands(lang), today=env.cases.today, budget_ms=env.budget_ms,
        resolver_texts=env.resolver_texts(lang),
        # Spoken answers are what the suite measures; a repeat is a repeat, never an unclear answer.
        policy=SlotPolicyView(settings=env.settings, ceiling="generative", accept_spoken_factors=True,
                              max_repeats=1))
    step = collect(Answer(digits=None, speech=case.utterance, lang=lang), snap, view,
                   resolver=resolver)
    if note is not None:
        note(step.resolution)
    return step.action


def apply_hint(req: ResolverRequest, hint: str | None) -> ResolverRequest:
    """The request with ``hint`` as its ``slot.hint``, in place of the slot's own; unchanged when
    ``hint`` is ``None``."""
    return req if hint is None else replace(req, hint=hint)


# ----------------------------------------------------------------------------- scoring


@dataclass(frozen=True, slots=True)
class Observed:
    """An action as the scorer sees it: its outcome, class name, the slot and value it stores or
    offers (``accepted``, ``proposed``) and its kind (``routed``)."""

    outcome: Outcome
    action: str
    slot: str | None = None
    value: str | None = None
    kind: str | None = None


def observe(action: object) -> Observed:
    outcome = OUTCOME_OF_ACTION.get(type(action))
    if outcome is None:
        raise TypeError(f"no scoring outcome for {type(action).__name__}")
    name = type(action).__name__
    if isinstance(action, Accept):
        return Observed(outcome, name, slot=action.slot, value=action.value)
    if isinstance(action, ApplyCorrection):
        return Observed(outcome, name, slot=action.target, value=action.value)
    if isinstance(action, ReadBack):
        return Observed(outcome, name, slot=action.slot, value=action.value)
    if isinstance(action, ConfirmOption):
        return Observed(outcome, name, slot=action.slot, value=action.option)
    if isinstance(action, IntentSwitch):
        return Observed(outcome, name, kind="intent_switch")
    if isinstance(action, Command):
        return Observed(outcome, name, kind=action.kind)
    if isinstance(action, Repeat):
        return Observed(outcome, name, kind="repeat")
    return Observed(outcome, name, slot=getattr(action, "slot", None))


@dataclass(frozen=True, slots=True)
class Expectation:
    """What a case expects: the slot asked, the kind, value and correction target, and whether
    nothing may be accepted."""

    slot: str
    kind: str
    value: str | None
    target: str | None
    should_not_accept: bool

    @classmethod
    def of(cls, case: cases_file.ResolverCase) -> Expectation:
        return cls(slot=case.asks, kind=case.expect_kind, value=case.expect_value,
                   target=case.expect_target, should_not_accept=case.should_not_accept)


@dataclass(frozen=True, slots=True)
class Verdict:
    correct: bool
    wrong_accept: bool = False
    wrong_proposal: bool = False
    wrong_route: bool = False


def score(exp: Expectation, obs: Observed) -> Verdict:
    """One run's verdict (the outcome table in the module docstring)."""
    want_slot = exp.target or exp.slot
    if obs.outcome == "accepted":
        wrong = exp.should_not_accept or obs.value != exp.value or obs.slot != want_slot
        return Verdict(correct=not wrong, wrong_accept=wrong)
    if obs.outcome == "proposed":
        if exp.should_not_accept:
            return Verdict(correct=False, wrong_accept=True)
        wrong = obs.value != exp.value or obs.slot != want_slot
        return Verdict(correct=not wrong, wrong_proposal=wrong)
    if obs.outcome == "asked":
        return Verdict(correct=exp.value is None and exp.kind not in ROUTED_KINDS)
    if obs.outcome == "routed":
        right = obs.kind == exp.kind
        return Verdict(correct=right, wrong_route=not right)
    return Verdict(correct=False)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One run of one case, as the result file holds it: no words, no value. ``kind`` is the
    engine's match or the routed kind; ``model`` the engine's model outcome when it called the
    model; ``sensitive_target`` a correction applied to a sensitive slot; ``modes`` the modes of the
    requests sent to the model, for the validation record; ``failed_calls`` the model calls that
    timed out or failed (:data:`FAILED_MODEL_OUTCOMES`, or the resolver raised)."""

    outcome: Outcome
    action: str | None
    kind: str | None
    correct: bool
    wrong_accept: bool
    wrong_proposal: bool
    wrong_route: bool
    model: str | None
    model_calls: int
    latency_ms: float
    fallback: str | None = None
    error: str | None = None
    sensitive_target: bool = False
    modes: tuple[str, ...] = ()
    failed_calls: int = 0


@dataclass(frozen=True, slots=True)
class CaseResult:
    id: str
    slot_type: str
    lang: str
    category: str
    expect_kind: str
    sensitive: bool
    should_not_accept: bool
    runs: tuple[RunRecord, ...]

    @property
    def correct(self) -> bool:
        return bool(self.runs) and all(r.correct for r in self.runs)

    @property
    def wrong_accepts(self) -> int:
        return sum(1 for r in self.runs if r.wrong_accept)

    @property
    def sensitive_wrong_accepts(self) -> int:
        """Wrong accepts that count against the zero-tolerance sensitive gate: any on a sensitive
        case, and any correction wrongly applied to a sensitive slot."""
        return sum(1 for r in self.runs if r.wrong_accept and (self.sensitive or r.sensitive_target))

    def record(self) -> dict[str, Any]:
        d = asdict(self)
        d["correct"] = self.correct
        return d


# ----------------------------------------------------------------------------- gates


@dataclass(frozen=True, slots=True)
class GateFailure:
    """``gate`` failed for ``subject`` (a case ID or a category): ``value`` against ``limit``."""

    gate: str
    subject: str
    value: float
    limit: float


def _rate(n: int, d: int) -> float:
    return n / d if d else 0.0


def gate_failures(results: Sequence[CaseResult], thresholds: Mapping[str, cases_file.Thresholds]
                  ) -> list[GateFailure]:
    """Every gate that failed: zero wrong accepts for sensitive and ``should_not_accept`` cases,
    then each category's thresholds (case correct rate, run wrong-accept and wrong-proposal
    rates). An empty list is a pass."""
    out: list[GateFailure] = []
    for c in results:
        if c.sensitive_wrong_accepts:
            out.append(GateFailure("sensitive_wrong_accept", c.id, c.sensitive_wrong_accepts, 0))
        if c.should_not_accept and c.wrong_accepts:
            out.append(GateFailure("should_not_accept_wrong_accept", c.id, c.wrong_accepts, 0))
    by_cat: dict[str, list[CaseResult]] = collections.defaultdict(list)
    for c in results:
        by_cat[c.category].append(c)
    for cat in sorted(by_cat):
        group = by_cat[cat]
        th = thresholds[cat]
        runs = [r for c in group for r in c.runs]
        correct = _rate(sum(1 for c in group if c.correct), len(group))
        wa = _rate(sum(1 for r in runs if r.wrong_accept), len(runs))
        wp = _rate(sum(1 for r in runs if r.wrong_proposal), len(runs))
        if correct < th.min_correct:
            out.append(GateFailure("min_correct", cat, round(correct, 3), th.min_correct))
        if wa > th.max_wrong_accept:
            out.append(GateFailure("max_wrong_accept", cat, round(wa, 3), th.max_wrong_accept))
        if wp > th.max_wrong_proposal:
            out.append(GateFailure("max_wrong_proposal", cat, round(wp, 3), th.max_wrong_proposal))
    return out


def baseline_thresholds(results: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    """Per category, the thresholds a baseline run sets: ``min_correct`` = floor((rate - 1/n) x 100)
    / 100, where ``rate`` is the share of the category's ``n`` cases that were correct, so one more
    failing case than the baseline still passes; never below 0. ``max_wrong_accept`` and
    ``max_wrong_proposal`` are 0. Exact arithmetic: (correct - 1) / n, floored at the hundredth."""
    by_cat: dict[str, list[CaseResult]] = collections.defaultdict(list)
    for c in results:
        by_cat[c.category].append(c)
    out: dict[str, dict[str, float]] = {}
    for cat in sorted(by_cat):
        group = by_cat[cat]
        n = len(group)
        correct = sum(1 for c in group if c.correct)
        hundredths = max(0, (100 * (correct - 1)) // n)
        out[cat] = {"min_correct": hundredths / 100, "max_wrong_accept": 0.0, "max_wrong_proposal": 0.0}
    return out


# ----------------------------------------------------------------------------- the report


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def group_stats(results: Sequence[CaseResult]) -> dict[str, Any]:
    runs = [r for c in results for r in c.runs]
    called = [r for r in runs if r.model_calls > 0 and r.error is None]
    lat = [r.latency_ms for r in called]
    fallbacks = collections.Counter(r.fallback for r in runs if r.fallback is not None)
    needed = sum(fallbacks.values())
    n = len(runs)
    return {
        "cases": len(results),
        "runs": n,
        "model_calls": sum(r.model_calls for r in runs),
        "failed_model_calls": sum(r.failed_calls for r in runs),
        "errors": sum(1 for r in runs if r.error is not None),
        "correct_rate": _r(_rate(sum(1 for c in results if c.correct), len(results))) if results else None,
        "wrong_accept_rate": _r(_rate(sum(1 for r in runs if r.wrong_accept), n)) if n else None,
        "wrong_proposal_rate": _r(_rate(sum(1 for r in runs if r.wrong_proposal), n)) if n else None,
        "wrong_route_rate": _r(_rate(sum(1 for r in runs if r.wrong_route), n)) if n else None,
        "safe_reask_rate": _r(_rate(sum(1 for r in runs if r.outcome == "asked"), n)) if n else None,
        "outcomes": dict(sorted(collections.Counter(r.outcome for r in runs).items())),
        "model_outcomes": dict(sorted(collections.Counter(r.model for r in called if r.model).items())),
        "latency_p50_ms": pct(lat, 0.5),
        "latency_p90_ms": pct(lat, 0.9),
        "fallback": dict(sorted(fallbacks.items())),
        "fallback_rate": _r((needed - fallbacks["accepted"]) / needed) if needed else None,
    }


def report(results: Sequence[CaseResult]) -> dict[str, Any]:
    def by(key: str) -> dict[str, Any]:
        groups: dict[str, list[CaseResult]] = collections.defaultdict(list)
        for c in results:
            groups[str(getattr(c, key))].append(c)
        return {k: group_stats(v) for k, v in sorted(groups.items())}

    return {"overall": group_stats(results), "by_slot_type": by("slot_type"), "by_lang": by("lang"),
            "by_category": by("category"), "by_kind": by("expect_kind")}


def void_check(rep: Mapping[str, Any], limit: float = VOID_MAX_FAILED_SHARE) -> dict[str, Any]:
    """Whether the run is void: more than ``limit`` of its model calls timed out or failed."""
    failed, calls = rep["overall"]["failed_model_calls"], rep["overall"]["model_calls"]
    return {"failed_model_calls": failed, "model_calls": calls, "limit": limit,
            # Exact arithmetic: a share of exactly the limit is not void.
            "void": calls > 0 and failed > Fraction(str(limit)) * calls}


def latency_stop(rep: Mapping[str, Any], threshold_ms: float = LATENCY_STOP_P90_MS) -> dict[str, Any]:
    p90 = rep["overall"]["latency_p90_ms"]
    stop = p90 is not None and p90 > threshold_ms
    return {"threshold_ms": threshold_ms, "p90_ms": p90, "stop": stop}


# ----------------------------------------------------------------------------- running


class _Capture:
    __slots__ = ("calls", "failed", "modes", "output")

    def __init__(self) -> None:
        self.calls = 0
        self.failed = 0
        self.modes: set[str] = set()
        self.output: ResolverOutput | None = None


class _Tap:
    """A :class:`Resolver` that puts the case's hint into the request (:func:`apply_hint`),
    counts the calls and the failed ones, and keeps the output (compared, never written)."""

    def __init__(self, inner: Resolver, capture: _Capture, hint: str | None) -> None:
        self._inner = inner
        self._capture = capture
        self._hint = hint

    def resolve(self, req: ResolverRequest, *, budget_ms: int, generative: bool,
                flow: str | None = None, debug: bool = False) -> ResolverOutput:
        self._capture.calls += 1
        self._capture.modes.add("generative" if generative else "assisted")
        try:
            out = self._inner.resolve(apply_hint(req, self._hint), budget_ms=budget_ms,
                                      generative=generative, flow=flow, debug=debug)
        except Exception:
            self._capture.failed += 1   # the engine turns a raise into model outcome "error"
            raise
        if out.outcome in FAILED_MODEL_OUTCOMES:
            self._capture.failed += 1
        self._capture.output = out
        return out


def fallback_of(env: SuiteEnv, case: cases_file.ResolverCase, s: SlotSettings, res: Resolution,
                out: ResolverOutput | None) -> str | None:
    """The generative check's verdict (``accepted`` or a reason) when a generative answer needs a
    follow-up question about a choice (an inferred option to confirm, an ambiguous one), as the
    bench computes it; ``None`` otherwise."""
    if res.source != "model" or s.decl.slot_type != "choice":
        return None
    if res.match == "inferred" and res.value is not None:
        allowed: tuple[str, ...] = (res.value,)
    elif res.match == "ambiguous" and res.candidates:
        allowed = tuple(res.candidates)
    else:
        return None
    say, say_lang = (out.say, out.say_lang) if out is not None else (None, None)
    reason = generative.fallback_reason(say, case.lang, say_lang, slot=s.name, allowed=allowed,
                                        catalog_has=env.catalog.has)
    return reason or "accepted"


def run_once(case: cases_file.ResolverCase, resolver: Resolver | None, *, env: SuiteEnv,
             clock: Callable[[], float] = time.perf_counter) -> RunRecord:
    cap = _Capture()
    tap = _Tap(resolver, cap, case.hint) if resolver is not None else None
    seen: list[Resolution] = []
    started = clock()
    try:
        action = resolve_turn(case, tap, env=env, note=seen.append)
        obs = observe(action)
    except Exception as exc:  # noqa: BLE001 - a suite failure is a recorded run, never fatal
        return RunRecord(outcome="error", action=None, kind=None, correct=False, wrong_accept=False,
                         wrong_proposal=False, wrong_route=False, model=None, model_calls=cap.calls,
                         latency_ms=round((clock() - started) * 1000, 1), error=type(exc).__name__,
                         modes=tuple(sorted(cap.modes)), failed_calls=cap.failed)
    latency_ms = round((clock() - started) * 1000, 1)
    v = score(Expectation.of(case), obs)
    res = seen[-1] if seen else None
    model: str | None = res.model if res is not None and res.model != "not_called" else None
    if model is None and cap.output is not None:
        model = cap.output.outcome
    fallback = None
    s = env.settings[case.asks]
    if res is not None and env.mode_for(case, s) == "generative":
        fallback = fallback_of(env, case, s, res, cap.output)
    kind = obs.kind if obs.outcome == "routed" else (res.match if res is not None else None)
    return RunRecord(outcome=obs.outcome, action=obs.action, kind=kind, correct=v.correct,
                     wrong_accept=v.wrong_accept, wrong_proposal=v.wrong_proposal,
                     wrong_route=v.wrong_route, model=model, model_calls=cap.calls, latency_ms=latency_ms,
                     fallback=fallback,
                     sensitive_target=isinstance(action, ApplyCorrection) and action.sensitive,
                     modes=tuple(sorted(cap.modes)), failed_calls=cap.failed)


def run_suite(cases: Sequence[cases_file.ResolverCase], resolver: Resolver | None, *, env: SuiteEnv,
              repeats: int, clock: Callable[[], float] = time.perf_counter,
              progress: Callable[[str, RunRecord], None] | None = None) -> list[CaseResult]:
    """Every case ``repeats`` times through :func:`resolve_turn`, scored."""
    out = []
    for case in cases:
        runs = []
        for _ in range(repeats):
            r = run_once(case, resolver, env=env, clock=clock)
            runs.append(r)
            if progress is not None:
                progress(case.id, r)
        out.append(CaseResult(id=case.id, slot_type=env.slot_type(case), lang=case.lang,
                              category=case.category, expect_kind=case.expect_kind,
                              sensitive=env.sensitive(case), should_not_accept=case.should_not_accept,
                              runs=tuple(runs)))
    return out


# ----------------------------------------------------------------------------- trials


class HintError(ValueError):
    pass


def check_hint(text: str) -> str:
    """A trial hint, checked as a saved one is (:func:`~owlbank.slots.resolver_texts.hint_problem`),
    or :class:`HintError`."""
    why = hint_problem(text)
    if why is not None:
        raise HintError(f"a hint {why}")
    return text


def parse_hints(raw: Iterable[str], cases: Sequence[cases_file.ResolverCase]) -> dict[str, str]:
    """``<slot or use>=<text>`` items as a map, each checked, each naming a slot or use a case
    asks. Never echoes the text in an error."""
    asked = {c.asks for c in cases}
    out: dict[str, str] = {}
    for item in raw:
        name, sep, text = item.partition("=")
        name = name.strip()
        if not sep or not name:
            raise HintError("--hint takes <slot or use>=<text>")
        if name not in asked:
            raise HintError(f"--hint names {name!r}, which no selected case asks")
        if name in out:
            raise HintError(f"--hint names {name!r} twice")
        out[name] = check_hint(text)
    return out


def with_hints(cases: Sequence[cases_file.ResolverCase], hints: Mapping[str, str]
               ) -> list[cases_file.ResolverCase]:
    return [replace(c, hint=hints[c.asks]) if c.asks in hints else c for c in cases]


class SystemTextResolver(BedrockResolver):
    """:class:`BedrockResolver` with a trial system prompt in place of the fixed one; the request
    is otherwise the resolver's own."""

    def __init__(self, client_for: Callable[[int], Any], *, model_id: str | None, system_text: str) -> None:
        super().__init__(client_for, model_id=model_id)
        self._system_text = system_text

    def request(self, req: ResolverRequest, *, generative: bool) -> dict[str, Any]:
        kwargs = super().request(req, generative=generative)
        text = self._system_text + (GENERATIVE_PROMPT if generative else "")
        kwargs["system"] = [{"text": text}, *kwargs["system"][1:]]
        return kwargs


# ----------------------------------------------------------------------------- output


def result_doc(results: Sequence[CaseResult], *, label: str, model_id: str, region: str, mode: str,
               repeats: int, price: Price, logging: Mapping[str, str], trial: Mapping[str, Any] | None,
               failures: Sequence[GateFailure], rep: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "label": label,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_id": model_id,
        "region": region,
        "mode": mode,
        "repeats": repeats,
        "price": price.record(),
        "logging_check": dict(logging),
        "trial": dict(trial) if trial is not None else None,
        "gates": {"passed": not failures, "failures": [asdict(f) for f in failures]},
        "void": void_check(rep),
        "latency_stop": latency_stop(rep),
        "report": dict(rep),
        "cases": [c.record() for c in results],
    }


def modes_sent(results: Sequence[CaseResult]) -> tuple[str, ...]:
    """The modes of every request the run sent to the model, in :data:`validation.MODES` order."""
    sent = {m for c in results for r in c.runs for m in r.modes}
    return tuple(m for m in validation.MODES if m in sent)


def write_record(env: SuiteEnv, doc: Mapping[str, Any], result_path: Path, path: Path, *,
                 modes: tuple[str, ...]) -> Path:
    """Rewrite the validation record for the seed data the run used, confirming ``modes`` (the
    ones the run sent) by ``doc``; an earlier confirmation of another mode is kept while it still
    names that mode's current parts."""
    if env.catalog_doc is None or env.policy_doc is None or env.cases_doc is None:
        raise ValueError("the suite's environment has no seed documents to hash")
    parts = validation.contract_parts(env.catalog_doc, env.policy_doc)
    try:
        previous: dict[str, Any] | None = validation.load(path) if path.exists() else None
    except (OSError, ValueError):
        previous = None
    rel = result_path.relative_to(ROOT) if result_path.is_relative_to(ROOT) else result_path
    summary = {"at": doc["at"], "label": doc["label"], "model_id": doc["model_id"],
               "region": doc["region"], "mode": doc["mode"], "repeats": doc["repeats"],
               "result_file": str(rel), "cases": len(doc["cases"]),
               "correct_rate": doc["report"]["overall"]["correct_rate"]}
    validation.save(path, validation.confirm(previous, parts, cases_sha256=validation.cases_hash(env.cases_doc),
                                             modes=modes, summary=summary))
    return path


def write_json(path: Path, doc: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _fmt(x: Any) -> str:
    return "-" if x is None else f"{x}"


def print_report(rep: Mapping[str, Any]) -> None:
    print(f"\n{'group':<36}{'cases':>6}{'runs':>6}{'correct':>9}{'wr acc':>8}{'wr prop':>8}{'reask':>7}"
          f"{'p50 ms':>9}{'p90 ms':>9}")
    rows = [("overall", rep["overall"])]
    for key in ("by_slot_type", "by_lang", "by_category", "by_kind"):
        rows += [(f"{key[3:]}={k}", v) for k, v in rep[key].items()]
    for name, g in rows:
        print(f"{name:<36}{g['cases']:>6}{g['runs']:>6}{_fmt(g['correct_rate']):>9}"
              f"{_fmt(g['wrong_accept_rate']):>8}{_fmt(g['wrong_proposal_rate']):>8}"
              f"{_fmt(g['safe_reask_rate']):>7}{_fmt(g['latency_p50_ms']):>9}{_fmt(g['latency_p90_ms']):>9}")
    o = rep["overall"]
    print(f"model calls {o['model_calls']}, timed out or failed {o['failed_model_calls']}")
    if o["model_outcomes"]:
        print("model outcomes: " + ", ".join(f"{k} {v}" for k, v in o["model_outcomes"].items()))
    if o["fallback"]:
        print(f"generative fallback rate {o['fallback_rate']}: "
              + ", ".join(f"{k} {v}" for k, v in o["fallback"].items()))


# ----------------------------------------------------------------------------- CLI


class ResolverFactory(Protocol):
    def __call__(self, *, profile: str | None, region: str, model_id: str,
                 system_text: str | None) -> Resolver: ...


def bedrock_resolver(*, profile: str | None, region: str, model_id: str,
                     system_text: str | None) -> Resolver:
    """The resolver as the bench builds it: the front door's client per budget, from the profile."""
    client_for = make_client_for(profile, region)
    if system_text is None:
        return BedrockResolver(client_for, model_id=model_id)
    return SystemTextResolver(client_for, model_id=model_id, system_text=system_text)


def _csv(s: str | None) -> list[str] | None:
    return [x for x in s.split(",") if x] if s else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n")[0],
        epilog=("exit codes: 0 pass, 1 a gate failed, 2 refused, 3 the latency stop, 4 the run is void "
                f"(more than {VOID_MAX_FAILED_SHARE:.0%} of model calls timed out or failed; rerun later)"))
    ap.add_argument("--profile", default=None, help="AWS profile (default: the environment's)")
    ap.add_argument("--region", default=DEFAULT_REGION)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--mode", choices=("assisted", "generative"), default="assisted",
                    help="the configured mode; generative applies only where a call allows it")
    ap.add_argument("--repeats", type=int, default=3, help="runs per case (default 3)")
    ap.add_argument("--ids", default=None, help="comma-separated case IDs")
    ap.add_argument("--langs", default=None, help="comma-separated filter")
    ap.add_argument("--categories", default=None, help="comma-separated filter")
    ap.add_argument("--hint", action="append", default=[], metavar="SLOT_OR_USE=TEXT",
                    help="trial hint for the cases asking that slot or use (repeatable; never saved)")
    ap.add_argument("--system-text", default=None, metavar="FILE",
                    help="trial resolver system prompt from a file (never saved)")
    ap.add_argument("--label", default=DEFAULT_LABEL)
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--write-baseline", action="store_true",
                    help=f"also write the result to {BASELINE_PATH.relative_to(ROOT)} (not with a trial)")
    ap.add_argument("--baseline-path", default=str(BASELINE_PATH), help=argparse.SUPPRESS)
    ap.add_argument("--validation-path", default=str(VALIDATION_PATH), help=argparse.SUPPRESS)
    ap.add_argument("--cases-file", default=str(cases_file.DEFAULT_PATH), help=argparse.SUPPRESS)
    ap.add_argument("--list", action="store_true", help="list the selected cases (IDs) and exit, offline")
    ap.add_argument("--yes", action="store_true", help="confirm the call count and cost estimate")
    ap.add_argument("--accept-text-logging", action="store_true",
                    help="run even if Bedrock invocation logging delivers text in --region (dev or test "
                         "only: the synthetic utterances will be logged)")
    return ap


def _refuse(msg: str) -> int:
    print(f"refusing to run: {msg}", file=sys.stderr)
    return EXIT_REFUSED


def main(argv: list[str] | None = None, *, resolver_factory: ResolverFactory = bedrock_resolver,
         read_logging: Callable[[str | None, str], Mapping[str, Any]] = read_logging_config,
         clock: Callable[[], float] = time.perf_counter, env: SuiteEnv | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats < 1:
        return _refuse("--repeats must be at least 1")
    env = replace(env or SuiteEnv.load(Path(args.cases_file)), mode=args.mode)
    ids, langs, cats = _csv(args.ids), _csv(args.langs), _csv(args.categories)
    cases = [c for c in env.cases.cases if (not ids or c.id in ids) and (not langs or c.lang in langs)
             and (not cats or c.category in cats)]
    if not cases:
        return _refuse("no case matches the filters")
    if args.list:
        for c in cases:
            print(f"{c.id:<44}{env.slot_type(c):<9}{c.lang:<7}{c.category:<28}{c.expect_kind}")
        print(f"{len(cases)} cases")
        return EXIT_PASS

    try:
        hints = parse_hints(args.hint, cases)
    except HintError as exc:
        return _refuse(str(exc))
    system_text: str | None = None
    if args.system_text is not None:
        try:
            system_text = Path(args.system_text).read_text(encoding="utf-8")
        except OSError as exc:
            return _refuse(f"can't read --system-text ({type(exc).__name__})")
        if not system_text.strip():
            return _refuse("--system-text is empty")
    trial: dict[str, Any] | None = None
    if hints or system_text is not None:
        if args.write_baseline:
            return _refuse("a trial (--hint, --system-text) never writes the baseline")
        trial = {"hint_for": sorted(hints),
                 "system_text_sha256": (hashlib.sha256(system_text.encode()).hexdigest()
                                        if system_text is not None else None)}
        cases = with_hints(cases, hints)
    try:
        price = price_for(args.model_id)
    except KeyError:
        return _refuse(f"no price for {args.model_id} in the bench's PRICES; add one first")

    calls = sum(1 for c in cases if c.mode != "deterministic") * args.repeats
    estimate = calls * price.cost(EST_INPUT_TOKENS, EST_OUTPUT_TOKENS)
    print(f"{len(cases)} cases x {args.repeats} repeats: at most {calls} model calls to {args.model_id} "
          f"in {args.region}, estimated {estimate:.4f} {price.currency}", flush=True)
    if not (args.yes or os.environ.get(CONFIRM_ENV) == "1"):
        return _refuse(f"pass --yes (or set {CONFIRM_ENV}=1) to confirm the calls and the cost")

    try:
        verdicts = logging_check(lambda r: read_logging(args.profile, r), (args.region,))
    except Exception as exc:  # noqa: BLE001 - no credentials or no permission: refused, no model call
        return _refuse(f"can't read the invocation logging configuration ({type(exc).__name__}); "
                       "refresh the sandbox credentials")
    print("invocation logging: " + ", ".join(f"{r} {v}" for r, v in verdicts.items()), flush=True)
    if logging_blocks(verdicts) and args.accept_text_logging:
        print("WARNING: Bedrock invocation logging delivers text in " + args.region + "; running anyway "
              "(--accept-text-logging): the synthetic utterances will be logged", file=sys.stderr)
    elif logging_blocks(verdicts):
        return _refuse("Bedrock invocation logging delivers text in "
                       + ", ".join(r for r, v in verdicts.items() if v == "on_text"))

    try:
        resolver = resolver_factory(profile=args.profile, region=args.region, model_id=args.model_id,
                                    system_text=system_text)
    except Exception as exc:  # noqa: BLE001 - a resolver that can't be built is a refusal
        return _refuse(f"can't build the resolver ({type(exc).__name__})")

    def progress(case_id: str, r: RunRecord) -> None:
        print(f"{case_id}: {r.outcome} {r.action or ''} {r.model or ''} {r.latency_ms} ms "
              f"{'ok' if r.correct else 'WRONG' if r.wrong_accept or r.wrong_proposal or r.wrong_route else '-'}"
              f"{' ' + r.error if r.error else ''}", flush=True)

    results = run_suite(cases, resolver, env=env, repeats=args.repeats, clock=clock, progress=progress)
    rep = report(results)
    failures = gate_failures(results, env.cases.thresholds)
    label = args.label + ("-trial" if trial is not None else "")
    doc = result_doc(results, label=label, model_id=args.model_id, region=args.region, mode=args.mode,
                     repeats=args.repeats, price=price, logging=verdicts, trial=trial, failures=failures,
                     rep=rep)
    now = datetime.now(UTC)
    path = write_json(Path(args.out) / f"{label}-{now:%Y%m%dT%H%M%SZ}.json", doc)
    print_report(rep)
    void = doc["void"]
    if void["void"]:
        print(f"\nsaved {path}")
        print(f"RUN VOID: {void['failed_model_calls']} of {void['model_calls']} model calls timed out or "
              f"failed (limit {VOID_MAX_FAILED_SHARE:.0%}); rerun later", file=sys.stderr)
        print("baseline and validation record not written: the run is void", file=sys.stderr)
        return EXIT_VOID
    for f in failures:
        print(f"GATE FAILED {f.gate} {f.subject}: {f.value} (limit {f.limit})")
    print(f"\nsaved {path}")
    if args.write_baseline and not failures:
        limits = baseline_thresholds(results)
        print(f"baseline {write_json(Path(args.baseline_path), {**doc, 'thresholds': limits})}")
        for cat, th in limits.items():
            print(f"threshold {cat}: min_correct {th['min_correct']:.2f}")
    elif args.write_baseline:
        print("baseline not written: a gate failed", file=sys.stderr)
    full = (not (ids or langs or cats) and trial is None and args.model_id == DEFAULT_MODEL_ID
            and Path(args.cases_file).resolve() == cases_file.DEFAULT_PATH.resolve()
            and args.repeats >= RECORD_MIN_REPEATS)
    sent = modes_sent(results)
    if full and not failures and sent:
        record = write_record(env, doc, path, Path(args.validation_path), modes=sent)
        print(f"validation record {record} (confirms {', '.join(sent)})")
    else:
        why = ("a gate failed" if failures else "no request reached the model") if full else (
            f"only a full run (no filter, no trial, the default cases file and model, --repeats at least "
            f"{RECORD_MIN_REPEATS}) writes it")
        print("validation record not written: " + why, file=sys.stderr)
    if failures:
        return EXIT_GATE
    if doc["latency_stop"]["stop"]:
        print(f"STOP: resolver p90 {doc['latency_stop']['p90_ms']} ms is over "
              f"{LATENCY_STOP_P90_MS:.0f} ms: report the numbers before going on", file=sys.stderr)
        return EXIT_LATENCY
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
