"""Slot path micro-benchmark: how long the front door's slot code takes to decide one answer.

Two paths are timed, both pure and offline (no resolver, no store, no AWS):

* ``partial``: :func:`owlbank.slots.collector.collect_partial`, run for every partial result Twilio
  sends while the caller speaks, so it must stay well inside the time between two partials;
* ``parse``: :func:`owlbank.slots.collector.collect` in ``deterministic`` mode, the final answer's
  parse and decision without a model call.

The inputs are the golden corpus's answers (``tests/component/golden/corpus.py``): every spoken
answer, partial result and keypad entry, in the language its call chose. Each is run against every
slot the corpus asks (ZIP and SSN-4 in a login, the keyed-in phone, the card question of the
confirm flow), so one input is timed once per slot and path. The budget is 1 ms per call; the
result says whether the mean and the 99th percentile are within it.

Usage (repository root; offline, nothing billed)::

    uv run python scripts/bench/slot_path_bench.py
    uv run python scripts/bench/slot_path_bench.py --repeat 20 --label after-change
    uv run python scripts/bench/slot_path_bench.py --limit 10 --no-write

The result file (``slot_path-<label>-<UTC>.json`` in the bench output folder) holds the input count and,
per path, the call count and the per-call mean, median, 95th and 99th percentile and maximum in
microseconds. It holds no input text.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import partial as partial_fn
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from owlbank.catalog import PromptCatalog  # noqa: E402
from owlbank.policy import Policy  # noqa: E402
from owlbank.slots import collector  # noqa: E402
from owlbank.slots.collector import (  # noqa: E402
    Answer,
    CollectView,
    FlowSnapshot,
    OptionView,
    SlotPolicyView,
)

#: The per-call budget of both paths, in microseconds.
BUDGET_US = 1000
#: The language the corpus's language step picks: the second menu entry is Spanish.
LANG_BY_DIGIT = {"2": "es-US"}
TODAY = date(2026, 10, 20)
#: Modes as a flow freezes them: every slot deterministic, so no model is ever reached.
_DETERMINISTIC = {"configured": "deterministic", "source": "policy", "ceiling": "deterministic",
                  "effective": "deterministic", "capped": None}


@dataclass(frozen=True, slots=True)
class Input:
    """One answer of the corpus: ``speech`` words or keypad ``digits``, in ``lang``."""

    lang: str
    speech: str | None = None
    digits: str | None = None


def corpus_inputs() -> list[Input]:
    """Every distinct answer the golden corpus gives, in corpus order."""
    from tests.component.golden.corpus import SEQUENCES

    out: dict[Input, None] = {}
    for seq in SEQUENCES:
        lang = "en-US"
        for step in seq.steps:
            a = step.args
            if step.op == "language":
                lang = LANG_BY_DIGIT.get(str(a.get("digit", "")), "en-US")
            elif step.op in ("say", "partial", "final") and a.get("text"):
                out.setdefault(Input(lang, speech=str(a["text"])))
            elif step.op == "keys" and a.get("digits"):
                out.setdefault(Input(lang, digits=str(a["digits"])))
    return list(out)


def _load() -> tuple[Policy, PromptCatalog]:
    data = ROOT / "data"
    policy = Policy.from_dict(json.loads((data / "policy.json").read_text(encoding="utf-8")))
    catalog = PromptCatalog.from_dict(json.loads((data / "prompt_catalog.json").read_text(encoding="utf-8")))
    return policy, catalog


def _views(policy: Policy, catalog: PromptCatalog, lang: str) -> CollectView:
    """The view the front door builds for an answer (``SlotFlow.view``), with a fixed date."""
    settings = {n: policy.slot(n) for n in policy.slots()}
    keys = {k for s in settings.values()
            for k in [s.decl.label_key, *(o["label_key"] for o in s.decl.options())] if k}

    def options(name: str) -> tuple[OptionView, ...]:
        out = []
        for o in settings[name].options:
            key = f"option.{name}.{o.value}"
            spoken = catalog.text(key, lang) if key in catalog.keys else o.value
            out.append(OptionView(o.value, spoken, tuple(o.aliases.get(lang, ())), o.dtmf))
        return tuple(out)

    return CollectView(
        question_text="", labels={k: catalog.text(k, lang) for k in keys if k in catalog.keys},
        option_views={n: options(n) for n, s in settings.items() if collector.lists_options(s)},
        command_words=catalog.commands(lang), today=TODAY, budget_ms=0,
        policy=SlotPolicyView(settings=settings, ceiling="deterministic", accept_spoken_factors=True,
                              max_repeats=3))


def _snapshots(policy: Policy) -> list[FlowSnapshot]:
    """One snapshot per slot the corpus asks, as its flow holds it with nothing collected yet."""
    modes = dict.fromkeys(policy.slots(), _DETERMINISTIC)
    cards = tuple(o.value for o in policy.slot("card").options)
    return [
        FlowSnapshot(flow="login", slot="zip", use=collector.use_id("login", "zip"), modes=modes),
        FlowSnapshot(flow="stepup", slot="ssn4", use=collector.use_id("stepup", "ssn4"), modes=modes),
        FlowSnapshot(flow="login", slot="phone", use=collector.use_id("login", "phone", keyed=True),
                     modes=modes),
        FlowSnapshot(flow="confirm", slot="card", use=collector.use_id("confirm", "card"), modes=modes,
                     owned=frozenset({"card"}), caller_options={"card": cards}),
    ]


def _summary(samples_ns: Sequence[int]) -> dict[str, Any]:
    us = sorted(s / 1000 for s in samples_ns)

    def pct(p: float) -> float:
        return us[min(len(us) - 1, round(p * (len(us) - 1)))]

    mean = statistics.fmean(us)
    return {"calls": len(us), "mean_us": round(mean, 2), "p50_us": round(pct(0.50), 2),
            "p95_us": round(pct(0.95), 2), "p99_us": round(pct(0.99), 2), "max_us": round(us[-1], 2),
            "within_budget": mean <= BUDGET_US and pct(0.99) <= BUDGET_US}


def _time(fn: Callable[[], object]) -> int:
    start = time.perf_counter_ns()
    fn()
    return time.perf_counter_ns() - start


def run(inputs: Sequence[Input], *, repeat: int = 5) -> dict[str, Any]:
    """Time both paths over ``inputs``, ``repeat`` times each (after one untimed warm-up pass)."""
    policy, catalog = _load()
    views = {lang: _views(policy, catalog, lang) for lang in {i.lang for i in inputs}}
    snaps = _snapshots(policy)
    partial: list[int] = []
    parse: list[int] = []
    for rnd in range(repeat + 1):
        for item in inputs:
            view = views[item.lang]
            answer = Answer(digits=item.digits, speech=item.speech, lang=item.lang,
                            finished_on_key=False)
            for snap in snaps:
                p = _time(partial_fn(collector.collect, answer, snap, view, resolver=None))
                t = (_time(partial_fn(collector.collect_partial, item.speech, snap, view, lang=item.lang))
                     if item.speech else None)
                if rnd:
                    parse.append(p)
                    if t is not None:
                        partial.append(t)
    return {"inputs": len(inputs), "repeat": repeat, "budget_us": BUDGET_US,
            "slots": [s.slot for s in snaps], "partial": _summary(partial), "parse": _summary(parse)}


def _args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--repeat", type=int, default=5, help="timed passes over the inputs (default 5)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N corpus inputs")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results"), help="results directory")
    ap.add_argument("--no-write", action="store_true", help="print the summary only")
    args = ap.parse_args(argv)
    if args.repeat < 1 or (args.limit is not None and args.limit < 1):
        ap.error("--repeat and --limit must be positive")
    return args


def main(argv: list[str] | None = None) -> Mapping[str, Any]:
    args = _args(argv)
    # The collector logs mode and resolver decisions; the timing is of the decision, not the log.
    logging.disable(logging.CRITICAL)
    try:
        inputs = corpus_inputs()
        result = run(inputs[:args.limit] if args.limit else inputs, repeat=args.repeat)
    finally:
        logging.disable(logging.NOTSET)
    result = {"label": args.label, "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), **result}
    if not args.no_write:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"slot_path-{args.label}-{result['at'].replace(':', '')}.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        result = {**result, "file": str(path)}
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
