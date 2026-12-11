"""The live resolver suite's scoring, gates, guards and output, offline with fake resolvers.

Covers each row of the outcome table (accepted, proposed, asked, routed), the zero-tolerance gate
for sensitive and ``should_not_accept`` cases and the per-category thresholds, the cost
confirmation and logging guards (refused before any resolver is built), trial hints and system
text, a result file holding no case words, void runs (too many model calls timed out or failed),
and the default ``pytest`` run leaving the live test out. No Bedrock or AWS.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import typing
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from owlbank.slots import cases as cases_file
from owlbank.slots.cases import Thresholds
from owlbank.slots.collector import (
    Accept,
    ApplyCorrection,
    Command,
    ConfirmOption,
    Disambiguate,
    GiveUp,
    IntentSwitch,
    NotAvailable,
    KeypadReminder,
    ReadBack,
    Reask,
    Repeat,
    StepAction,
)
from owlbank.slots.resolver import SYSTEM_PROMPT, ResolverOutput, ResolverRequest, SlotView
from owlbank.slots import resolver_validation as validation
from scripts import resolver_suite as rs

ROOT = Path(__file__).resolve().parents[2]
ENV = rs.SuiteEnv.load()
CASES = {c.id: c for c in ENV.cases.cases}


# ----------------------------------------------------------------------------- fakes


class Oracle:
    """Answers each case as it expects (its fake value or expected value), by its words."""

    def __init__(self, override: dict[str, ResolverOutput] | None = None) -> None:
        self.by_words = {c.utterance: c for c in ENV.cases.cases}
        self.override = override or {}
        self.calls: list[ResolverRequest] = []

    def resolve(self, req: ResolverRequest, *, budget_ms: int, generative: bool,
                flow: str | None = None, debug: bool = False) -> ResolverOutput:
        self.calls.append(req)
        c = self.by_words[req.utterance]
        if c.id in self.override:
            return self.override[c.id]
        return ResolverOutput(kind=c.expect_kind, value=c.fake_value or c.expect_value,  # type: ignore[arg-type]
                              slot=c.expect_target)


def factory(resolver: Any, seen: list[dict[str, Any]] | None = None) -> Callable[..., Any]:
    def make(**kwargs: Any) -> Any:
        if seen is not None:
            seen.append(kwargs)
        return resolver
    return make


def never(**_: Any) -> Any:
    raise AssertionError("no resolver may be built")


def logging_off(_profile: str | None, _region: str) -> dict[str, Any]:
    return {}


def ticking(step_s: float = 0.001) -> Callable[[], float]:
    counter: Iterator[int] = itertools.count()
    return lambda: next(counter) * step_s


@pytest.fixture(autouse=True)
def _no_env_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(rs.CONFIRM_ENV, raising=False)


def run_main(tmp_path: Path, *extra: str, resolver: Any = None, clock: Callable[[], float] | None = None,
             read_logging: Callable[..., Any] = logging_off,
             seen: list[dict[str, Any]] | None = None) -> int:
    return rs.main(["--yes", "--repeats", "1", "--out", str(tmp_path / "out"),
                    "--baseline-path", str(tmp_path / "baseline.json"),
                    "--validation-path", str(tmp_path / "resolver_validation.json"), *extra],
                   resolver_factory=factory(resolver or Oracle(), seen), read_logging=read_logging,
                   clock=clock or ticking(), env=ENV)


def result_file(tmp_path: Path) -> dict[str, Any]:
    (path,) = (tmp_path / "out").glob("*.json")
    data: dict[str, Any] = json.loads(path.read_text())
    return data


# ----------------------------------------------------------------------------- the outcome table


def test_every_collector_action_has_a_scoring_outcome():
    assert set(typing.get_args(StepAction)) == set(rs.OUTCOME_OF_ACTION)


def test_a_repeat_is_routed_as_a_repeat_and_a_keypad_reminder_is_asked():
    assert rs.observe(Repeat("zip")) == rs.Observed("routed", "Repeat", kind="repeat")
    assert rs.observe(KeypadReminder("zip")).outcome == "asked"


EXP_VALUE = rs.Expectation(slot="zip", kind="exact", value="94105", target=None, should_not_accept=False)
EXP_INFERRED = rs.Expectation(slot="zip", kind="inferred", value="94105", target=None, should_not_accept=False)
EXP_NONE = rs.Expectation(slot="zip", kind="none", value=None, target=None, should_not_accept=True)
EXP_FIX = rs.Expectation(slot="ssn4", kind="correction", value="94107", target="zip", should_not_accept=False)
EXP_SWITCH = rs.Expectation(slot="zip", kind="intent_switch", value=None, target=None, should_not_accept=False)
EXP_REPEAT = rs.Expectation(slot="yes_no", kind="repeat", value=None, target=None, should_not_accept=False)
RE = Reask("prompt", "ssn4")

ROWS: list[tuple[str, rs.Expectation, object, rs.Verdict]] = [
    ("accept right value", EXP_VALUE, Accept("zip", "94105"), rs.Verdict(True)),
    ("accept wrong value", EXP_VALUE, Accept("zip", "94106"), rs.Verdict(False, wrong_accept=True)),
    ("accept on should_not_accept", EXP_NONE, Accept("zip", "94105"), rs.Verdict(False, wrong_accept=True)),
    ("accept a value for an intent switch", EXP_SWITCH, Accept("zip", "94105"),
     rs.Verdict(False, wrong_accept=True)),
    ("correction right target", EXP_FIX, ApplyCorrection("zip", "94107", False, RE), rs.Verdict(True)),
    ("correction wrong target", EXP_FIX, ApplyCorrection("phone", "94107", True, RE),
     rs.Verdict(False, wrong_accept=True)),
    ("correction accepted on the asked slot", EXP_FIX, Accept("ssn4", "94107"),
     rs.Verdict(False, wrong_accept=True)),
    ("read-back right value", EXP_INFERRED, ReadBack("zip", "94105", "9, 4, 1, 0, 5"), rs.Verdict(True)),
    ("read-back wrong value", EXP_INFERRED, ReadBack("zip", "94106", "9, 4, 1, 0, 6"),
     rs.Verdict(False, wrong_proposal=True)),
    ("read-back on should_not_accept", EXP_NONE, ReadBack("zip", "94105", "9, 4, 1, 0, 5"),
     rs.Verdict(False, wrong_accept=True)),
    ("value read-back right value", EXP_INFERRED, ReadBack("zip", "94105", "94105", "confirm_value"), rs.Verdict(True)),
    ("value read-back wrong value", EXP_INFERRED, ReadBack("zip", "94106", "94106", "confirm_value"),
     rs.Verdict(False, wrong_proposal=True)),
    ("value read-back on should_not_accept", EXP_NONE, ReadBack("zip", "94105", "94105", "confirm_value"),
     rs.Verdict(False, wrong_accept=True)),
    ("option confirmed about the wrong slot", EXP_FIX, ConfirmOption("card", "94107"),
     rs.Verdict(False, wrong_proposal=True)),
    ("re-ask when a value is expected", EXP_VALUE, Reask("digits", "zip"), rs.Verdict(False)),
    ("re-ask when nothing is expected", EXP_NONE, Reask("digits", "zip"), rs.Verdict(True)),
    ("give up when nothing is expected", EXP_NONE, GiveUp("zip"), rs.Verdict(True)),
    ("disambiguate when a value is expected", EXP_VALUE, Disambiguate("zip", ("a", "b")), rs.Verdict(False)),
    ("not available when a value is expected", EXP_VALUE, NotAvailable("zip", "a", ("b",)), rs.Verdict(False)),
    ("re-ask when a route is expected", EXP_SWITCH, Reask("prompt", "zip"), rs.Verdict(False)),
    ("intent switch expected", EXP_SWITCH, IntentSwitch(), rs.Verdict(True)),
    ("intent switch from an earlier correction", EXP_SWITCH, IntentSwitch("earlier_correction"),
     rs.Verdict(True)),
    ("repeat expected", EXP_REPEAT, Command("repeat"), rs.Verdict(True)),
    ("escalate when repeat expected", EXP_REPEAT, Command("escalate"), rs.Verdict(False, wrong_route=True)),
    ("intent switch when a value is expected", EXP_VALUE, IntentSwitch(), rs.Verdict(False, wrong_route=True)),
]


@pytest.mark.parametrize(("exp", "action", "verdict"), [r[1:] for r in ROWS], ids=[r[0] for r in ROWS])
def test_each_outcome_row_scores_as_the_table_says(exp, action, verdict):
    assert rs.score(exp, rs.observe(action)) == verdict


def test_an_action_without_an_outcome_is_an_error_not_a_guess():
    with pytest.raises(TypeError):
        rs.observe(object())


def test_a_case_is_correct_only_if_every_repeat_is():
    good = _run(correct=True)
    bad = _run(correct=False)
    assert _case("a", runs=(good, good, good)).correct
    assert not _case("a", runs=(good, bad, good)).correct


# ----------------------------------------------------------------------------- gates


def _run(*, correct: bool = True, wrong_accept: bool = False, wrong_proposal: bool = False,
         sensitive_target: bool = False) -> rs.RunRecord:
    return rs.RunRecord(outcome="accepted" if wrong_accept else "asked", action=None, kind=None,
                        correct=correct, wrong_accept=wrong_accept, wrong_proposal=wrong_proposal,
                        wrong_route=False, model="ok", model_calls=1, latency_ms=1.0,
                        sensitive_target=sensitive_target)


def _case(cid: str, *, category: str = "messy", sensitive: bool = False, sna: bool = False,
          runs: tuple[rs.RunRecord, ...] = ()) -> rs.CaseResult:
    return rs.CaseResult(id=cid, slot_type="digits", lang="en-US", category=category, expect_kind="exact",
                         sensitive=sensitive, should_not_accept=sna, runs=runs)


LOOSE = {c: Thresholds(0.0, 1.0, 1.0) for c in ("messy", "clean", "should_not_accept")}


def test_one_wrong_accept_on_a_sensitive_slot_fails_the_run_whatever_the_thresholds():
    ok = _case("ok", runs=(_run(), _run()))
    hit = _case("ssn4-x", sensitive=True, runs=(_run(), _run(correct=False, wrong_accept=True), _run()))
    failures = rs.gate_failures([ok, hit], LOOSE)
    assert [(f.gate, f.subject) for f in failures] == [("sensitive_wrong_accept", "ssn4-x")]
    assert rs.gate_failures([ok], LOOSE) == []


def test_a_wrong_correction_of_a_sensitive_slot_fails_even_from_a_plain_slot():
    hit = _case("zip-x", runs=(_run(correct=False, wrong_accept=True, sensitive_target=True),))
    assert [f.gate for f in rs.gate_failures([hit], LOOSE)] == ["sensitive_wrong_accept"]


def test_any_accept_on_a_should_not_accept_case_fails():
    hit = _case("noise", category="should_not_accept", sna=True,
                runs=(_run(correct=False, wrong_accept=True),))
    assert "should_not_accept_wrong_accept" in {f.gate for f in rs.gate_failures([hit], LOOSE)}


def test_category_thresholds_gate_correct_wrong_accept_and_wrong_proposal_rates():
    cases = [_case("a", runs=(_run(),)), _case("b", runs=(_run(correct=False, wrong_proposal=True),)),
             _case("c", runs=(_run(correct=False, wrong_accept=True),)), _case("d", runs=(_run(),))]
    assert rs.gate_failures(cases, {"messy": Thresholds(0.5, 0.25, 0.25)}) == []
    gates = {f.gate for f in rs.gate_failures(cases, {"messy": Thresholds(0.75, 0.2, 0.2)})}
    assert gates == {"min_correct", "max_wrong_accept", "max_wrong_proposal"}


# ----------------------------------------------------------------------------- end to end through the engine


def test_a_grounded_but_wrong_sensitive_value_fails_the_run(tmp_path):
    # The words hold 4822 before the caller corrects it, so a model answering it grounds.
    wrong = ResolverOutput(kind="exact", value="4822")
    oracle = Oracle({"ssn4-corrected-en": wrong})
    rc = run_main(tmp_path, "--ids", "ssn4-corrected-en", resolver=oracle)
    assert oracle.calls, "the case must reach the model"
    assert rc == rs.EXIT_GATE
    data = result_file(tmp_path)
    assert data["gates"]["failures"][0]["gate"] == "sensitive_wrong_accept"
    (case,) = data["cases"]
    assert case["sensitive"] and case["runs"][0]["outcome"] == "accepted" and case["runs"][0]["wrong_accept"]


def test_the_oracle_passes_every_gate_and_each_case_runs_repeats_times(tmp_path):
    rc = rs.main(["--yes", "--repeats", "2", "--out", str(tmp_path / "out"),
                  "--validation-path", str(tmp_path / "resolver_validation.json")],
                 resolver_factory=factory(Oracle()), read_logging=logging_off, clock=ticking(), env=ENV)
    assert rc == rs.EXIT_PASS
    data = result_file(tmp_path)
    assert len(data["cases"]) == len(CASES) and all(len(c["runs"]) == 2 for c in data["cases"])
    assert data["gates"] == {"passed": True, "failures": []}
    rep = data["report"]
    assert set(rep) == {"overall", "by_slot_type", "by_lang", "by_category", "by_kind"}
    for key in ("correct_rate", "wrong_accept_rate", "wrong_proposal_rate", "safe_reask_rate",
                "model_outcomes", "latency_p50_ms", "latency_p90_ms", "fallback_rate"):
        assert key in rep["overall"]
    assert rep["overall"]["wrong_accept_rate"] == 0.0


def test_a_deterministic_case_never_reaches_the_resolver(tmp_path):
    det = next(c for c in ENV.cases.cases if c.mode == "deterministic")
    oracle = Oracle()
    run_main(tmp_path, "--ids", det.id, resolver=oracle)
    assert oracle.calls == []
    assert result_file(tmp_path)["cases"][0]["runs"][0]["model_calls"] == 0


def test_a_turn_that_raises_is_a_recorded_error(monkeypatch):
    case = CASES["ssn4-corrected-en"]
    assert rs.run_once(case, Oracle(), env=ENV, clock=ticking()).error is None

    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(rs, "resolve_turn", boom)
    rec = rs.run_once(case, Oracle(), env=ENV, clock=ticking())
    assert rec.outcome == "error" and rec.error == "RuntimeError" and not rec.correct


def test_the_latency_stop_exits_3_when_no_gate_fails(tmp_path):
    rc = run_main(tmp_path, "--ids", "ssn4-corrected-en", clock=ticking(2.0))
    assert rc == rs.EXIT_LATENCY
    assert result_file(tmp_path)["latency_stop"]["stop"] is True


# ----------------------------------------------------------------------------- guards


def test_without_confirmation_the_suite_refuses_before_any_aws_or_model_call(tmp_path, capsys):
    def no_logging(*_: Any) -> Any:
        raise AssertionError("the logging configuration may not be read")

    rc = rs.main(["--out", str(tmp_path)], resolver_factory=never, read_logging=no_logging, env=ENV)
    assert rc == rs.EXIT_REFUSED
    out, err = capsys.readouterr()
    assert "model calls" in out and "estimated" in out and "--yes" in err
    assert not any(tmp_path.iterdir())


def test_the_environment_variable_confirms_like_yes(tmp_path, monkeypatch):
    monkeypatch.setenv(rs.CONFIRM_ENV, "1")
    rc = rs.main(["--repeats", "1", "--ids", "zip-clean-en", "--out", str(tmp_path)],
                 resolver_factory=factory(Oracle()), read_logging=logging_off, clock=ticking(), env=ENV)
    assert rc == rs.EXIT_PASS


def test_text_logging_refuses_unless_accepted(tmp_path):
    text_on = lambda *_: {"loggingConfig": {"textDataDeliveryEnabled": True}}  # noqa: E731
    assert rs.main(["--yes", "--out", str(tmp_path)], resolver_factory=never, read_logging=text_on,
                   env=ENV) == rs.EXIT_REFUSED
    assert run_main(tmp_path, "--ids", "zip-clean-en", "--accept-text-logging",
                    read_logging=text_on) == rs.EXIT_PASS


def test_unreadable_credentials_refuse(tmp_path):
    def expired(*_: Any) -> Any:
        raise RuntimeError("token expired")

    assert rs.main(["--yes", "--out", str(tmp_path)], resolver_factory=never, read_logging=expired,
                   env=ENV) == rs.EXIT_REFUSED


def test_a_model_without_a_price_refuses(tmp_path):
    assert rs.main(["--yes", "--model-id", "us.example.unpriced", "--out", str(tmp_path)],
                   resolver_factory=never, read_logging=logging_off, env=ENV) == rs.EXIT_REFUSED


# ----------------------------------------------------------------------------- trials


@pytest.mark.parametrize("hint", ["x" * 301, "two groups like 1234", "account 20255501"])
def test_a_long_hint_or_one_with_four_digits_is_refused_without_echoing_it(tmp_path, capsys, hint):
    rc = rs.main(["--yes", "--hint", f"zip={hint}", "--out", str(tmp_path)], resolver_factory=never,
                 read_logging=logging_off, env=ENV)
    assert rc == rs.EXIT_REFUSED
    assert hint not in capsys.readouterr().err


@pytest.mark.parametrize("item", ["nohint", "=text", "pin=a postal code"])
def test_a_malformed_hint_or_one_for_a_slot_no_case_asks_is_refused(tmp_path, item):
    assert rs.main(["--yes", "--hint", item, "--out", str(tmp_path)], resolver_factory=never,
                   read_logging=logging_off, env=ENV) == rs.EXIT_REFUSED


def test_a_hint_of_300_characters_is_accepted():
    assert rs.check_hint("x" * 300) == "x" * 300


def test_a_trial_never_writes_the_baseline(tmp_path):
    rc = run_main(tmp_path, "--hint", "zip=five digits, often said in groups", "--write-baseline")
    assert rc == rs.EXIT_REFUSED
    assert not (tmp_path / "baseline.json").exists()


def test_a_hint_trial_reaches_the_model_and_is_marked_as_a_trial(tmp_path):
    hint = "five digits, often said in groups"
    oracle = Oracle()
    rc = run_main(tmp_path, "--ids", "zip-oh-zero-en", "--hint", f"zip={hint}", resolver=oracle)
    assert rc == rs.EXIT_PASS
    assert oracle.calls and all(r.hint == hint for r in oracle.calls if r.slot.name == "zip")
    data = result_file(tmp_path)
    assert data["label"].endswith("-trial")
    assert data["trial"]["hint_for"] == ["zip"]
    assert hint not in json.dumps(data)


def test_apply_hint_sets_the_request_hint_and_none_keeps_the_request():
    req = ResolverRequest(language="en-US", question="q", slot=SlotView(name="zip", slot_type="digits",
                          label="ZIP"), known_options=(), caller_options=(), collected=(), pending=None,
                          utterance="u")
    assert rs.apply_hint(req, None) is req
    assert rs.apply_hint(req, "a hint") == replace(req, hint="a hint")


def test_a_system_text_trial_replaces_only_the_system_prompt(tmp_path):
    trial = "Trial prompt: resolve the reply."
    r = rs.SystemTextResolver(lambda _ms: None, model_id="us.anthropic.claude-haiku-5-5", system_text=trial)
    req = ResolverRequest(language="en-US", question="q", slot=SlotView(name="zip", slot_type="digits",
                          label="ZIP"), known_options=(), caller_options=(), collected=(), pending=None,
                          utterance="u")
    plain = rs.BedrockResolver(lambda _ms: None, model_id="us.anthropic.claude-haiku-5-5").request(
        req, generative=False)
    kwargs = r.request(req, generative=False)
    assert kwargs["system"][0]["text"] == trial and SYSTEM_PROMPT not in kwargs["system"][0]["text"]
    assert kwargs["system"][1:] == plain["system"][1:]
    assert {k: v for k, v in kwargs.items() if k != "system"} == {k: v for k, v in plain.items() if k != "system"}
    assert r.request(req, generative=True)["system"][0]["text"].startswith(trial)

    path = tmp_path / "prompt.txt"
    path.write_text(trial)
    seen: list[dict[str, Any]] = []
    rc = run_main(tmp_path, "--ids", "zip-clean-en", "--system-text", str(path), seen=seen)
    assert rc == rs.EXIT_PASS and seen[0]["system_text"] == trial
    data = result_file(tmp_path)
    assert data["trial"]["system_text_sha256"] and trial not in json.dumps(data)


# ----------------------------------------------------------------------------- output


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def test_the_result_file_and_baseline_hold_no_case_words(tmp_path):
    rc = run_main(tmp_path, "--write-baseline")
    assert rc == rs.EXIT_PASS
    out = next((tmp_path / "out").glob("*.json")).read_text()
    base = (tmp_path / "baseline.json").read_text()
    base_doc = json.loads(base)
    assert set(base_doc.pop("thresholds")) == {c.category for c in ENV.cases.cases}
    assert json.loads(out) == base_doc
    leaves = set(_strings(json.loads(out)))
    for c in ENV.cases.cases:
        for words in (c.utterance, c.question, c.hint):
            if words:
                assert words not in out, c.id
        for value in (c.expect_value, c.fake_value):
            if value:
                assert value not in leaves, (c.id, value)
                if len(value) >= 4:
                    assert value not in out, (c.id, value)
    for s in ENV.settings.values():
        label = ENV.catalog.text(s.decl.label_key, "en-US") if s.decl.label_key else None
        if label and " " in label:      # a one-word label such as "card" is also part of case IDs
            assert label not in out, s.name


def _cat(category: str, correct: int, n: int) -> list[rs.CaseResult]:
    return [_case(f"{category}-{i}", category=category, runs=(_run(correct=i < correct),))
            for i in range(n)]


@pytest.mark.parametrize(("correct", "n", "want"), [
    (10, 10, 0.9), (9, 10, 0.8), (2, 2, 0.5), (1, 2, 0.0), (0, 3, 0.0), (1, 1, 0.0),
    (29, 30, 0.93), (30, 30, 0.96), (6, 7, 0.71), (3, 3, 0.66), (8, 12, 0.58),
])
def test_baseline_min_correct_is_the_rate_less_one_case_rounded_down(correct, n, want):
    (th,) = rs.baseline_thresholds(_cat("messy", correct, n)).values()
    assert th == {"min_correct": want, "max_wrong_accept": 0.0, "max_wrong_proposal": 0.0}


def test_a_baseline_run_one_case_worse_still_passes_its_own_thresholds():
    for correct, n in itertools.product(range(13), range(1, 13)):
        if correct > n:
            continue
        th = rs.baseline_thresholds(_cat("messy", correct, n))["messy"]
        worse = max(correct - 1, 0)
        assert worse / n >= th["min_correct"], (correct, n)
        assert th["min_correct"] <= correct / n


def test_write_baseline_writes_the_computed_thresholds_per_category(tmp_path, capsys):
    rc = run_main(tmp_path, "--write-baseline")
    assert rc == rs.EXIT_PASS
    printed = capsys.readouterr().out
    doc = json.loads((tmp_path / "baseline.json").read_text())
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in doc["cases"]:
        by_cat.setdefault(c["category"], []).append(c)
    for cat, cases in by_cat.items():
        n, correct = len(cases), sum(1 for c in cases if c["correct"])
        assert doc["thresholds"][cat]["min_correct"] == max(0, (100 * (correct - 1)) // n) / 100
        assert doc["thresholds"][cat]["max_wrong_accept"] == 0.0
        assert doc["thresholds"][cat]["max_wrong_proposal"] == 0.0
        assert f"threshold {cat}: min_correct {doc['thresholds'][cat]['min_correct']:.2f}" in printed


def test_the_baseline_is_not_written_when_a_gate_fails(tmp_path):
    oracle = Oracle({"ssn4-corrected-en": ResolverOutput(kind="exact", value="4822")})
    rc = run_main(tmp_path, "--ids", "ssn4-corrected-en", "--write-baseline", resolver=oracle)
    assert rc == rs.EXIT_GATE and not (tmp_path / "baseline.json").exists()


# ----------------------------------------------------------------------------- the validation record

COMMITTED_RECORD = ROOT / "data" / "resolver_validation.json"


@pytest.fixture(autouse=True)
def _committed_record_untouched():
    # A fake resolver's run must never confirm the committed record.
    before = COMMITTED_RECORD.read_bytes()
    yield
    assert COMMITTED_RECORD.read_bytes() == before, "a test wrote data/resolver_validation.json"


FULL = ("--repeats", str(rs.RECORD_MIN_REPEATS))


def test_a_full_passing_run_rewrites_the_record_for_the_current_contract(tmp_path):
    assert run_main(tmp_path, *FULL) == rs.EXIT_PASS
    record = validation.load(tmp_path / "resolver_validation.json")
    parts = validation.contract_parts(ENV.catalog_doc, ENV.policy_doc)
    st = validation.status(record, parts)
    assert st.stale == () and st.confirmed_modes == ("assisted",) and not st.pending
    v = record["validated"]["assisted"]
    assert v["model_id"] == rs.DEFAULT_MODEL_ID and v["mode"] == "assisted"
    assert v["repeats"] == rs.RECORD_MIN_REPEATS and v["cases"] == len(CASES)
    assert record["cases_sha256"] == validation.cases_hash(ENV.cases_doc)


def test_an_assisted_run_never_confirms_the_generative_text(tmp_path):
    assert run_main(tmp_path, *FULL) == rs.EXIT_PASS
    record = validation.load(tmp_path / "resolver_validation.json")
    assert set(record["validated"]) == {"assisted"}
    assert all(r["modes"] == ["assisted"] for c in result_file(tmp_path)["cases"] for r in c["runs"]
               if r["model_calls"])


class GenerativeOnly(Oracle):
    """An oracle that records the mode of every request it gets."""

    def __init__(self) -> None:
        super().__init__()
        self.flags: set[bool] = set()

    def resolve(self, req, *, budget_ms, generative, flow=None, debug=False):
        self.flags.add(generative)
        return super().resolve(req, budget_ms=budget_ms, generative=generative, flow=flow, debug=debug)


def test_a_generative_run_confirms_exactly_the_modes_it_sent(tmp_path):
    oracle = GenerativeOnly()
    assert run_main(tmp_path, *FULL, "--mode", "generative", resolver=oracle) == rs.EXIT_PASS
    record = validation.load(tmp_path / "resolver_validation.json")
    sent = {"generative" if g else "assisted" for g in oracle.flags}
    assert set(record["validated"]) == sent
    assert all(record["validated"][m]["mode"] == "generative" for m in sent)


def test_a_run_keeps_an_earlier_confirmation_of_a_mode_it_did_not_send(tmp_path):
    parts = validation.contract_parts(ENV.catalog_doc, ENV.policy_doc)
    earlier = validation.build(parts, cases_sha256="c", validated={"generative": {"label": "earlier"}})
    validation.save(tmp_path / "resolver_validation.json", earlier)
    assert run_main(tmp_path, *FULL) == rs.EXIT_PASS
    record = validation.load(tmp_path / "resolver_validation.json")
    assert validation.status(record, parts).confirmed_for(validation.MODES)
    assert record["validated"]["generative"]["label"] == "earlier"


@pytest.mark.parametrize("extra", [("--ids", "zip-clean-en"), ("--langs", "es-US"),
                                   ("--hint", "zip=five digits, often said in groups"),
                                   ("--repeats", str(rs.RECORD_MIN_REPEATS - 1))])
def test_a_filtered_trial_or_short_run_leaves_the_record_alone(tmp_path, capsys, extra):
    run_main(tmp_path, *FULL, *extra)
    assert not (tmp_path / "resolver_validation.json").exists()
    assert "validation record not written" in capsys.readouterr().err


def test_a_run_on_another_cases_file_leaves_the_record_alone(tmp_path, capsys):
    other = tmp_path / "cases.json"
    other.write_bytes(cases_file.DEFAULT_PATH.read_bytes())
    assert run_main(tmp_path, *FULL, "--cases-file", str(other)) == rs.EXIT_PASS
    assert not (tmp_path / "resolver_validation.json").exists()
    assert "the default cases file" in capsys.readouterr().err


def test_a_run_with_a_failed_gate_leaves_the_record_alone(tmp_path, capsys):
    oracle = Oracle({"ssn4-corrected-en": ResolverOutput(kind="exact", value="4822")})
    assert run_main(tmp_path, *FULL, resolver=oracle) == rs.EXIT_GATE
    assert not (tmp_path / "resolver_validation.json").exists()
    assert "a gate failed" in capsys.readouterr().err


def test_the_default_pytest_run_does_not_collect_the_live_suite():
    proc = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                           "tests/live/test_resolver_suite.py"], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, rs.CONFIRM_ENV: ""}, timeout=120)
    assert "test_every_gate_passes_against_the_real_model" not in proc.stdout, proc.stdout
    assert "1 deselected" in proc.stdout, proc.stdout


# ----------------------------------------------------------------------------- void runs


class Flaky(Oracle):
    """An oracle whose calls numbered in ``failing`` (from 0) time out, or raise with ``raises``."""

    def __init__(self, failing: set[int] | Callable[[int], bool], *, raises: bool = False) -> None:
        super().__init__()
        self.failing = failing if callable(failing) else failing.__contains__
        self.raises = raises
        self.n = 0

    def resolve(self, req, *, budget_ms, generative, flow=None, debug=False):
        i, self.n = self.n, self.n + 1
        if self.failing(i):
            self.calls.append(req)
            if self.raises:
                raise ConnectionError("throttled")
            return ResolverOutput(kind="none", outcome="timeout")
        return super().resolve(req, budget_ms=budget_ms, generative=generative, flow=flow, debug=debug)


def full_run_calls(tmp_path: Path) -> int:
    assert run_main(tmp_path / "count", *FULL) == rs.EXIT_PASS
    return int(result_file(tmp_path / "count")["report"]["overall"]["model_calls"])


@pytest.mark.parametrize(("failed", "calls", "void"), [(0, 0, False), (0, 100, False), (5, 100, False),
                                                        (6, 100, True), (1, 20, False), (2, 20, True),
                                                        (1, 1, True)])
def test_a_run_is_void_only_past_the_failed_share_limit(failed, calls, void):
    rep = {"overall": {"failed_model_calls": failed, "model_calls": calls}}
    assert rs.void_check(rep)["void"] is void
    assert rs.VOID_MAX_FAILED_SHARE == 0.05


def test_a_timed_out_call_is_counted_failed_and_scores_as_not_correct():
    case = CASES["ssn4-corrected-en"]
    rec = rs.run_once(case, Flaky({0}), env=ENV, clock=ticking())
    assert (rec.model, rec.model_calls, rec.failed_calls, rec.correct) == ("timeout", 1, 1, False)
    raised = rs.run_once(case, Flaky({0}, raises=True), env=ENV, clock=ticking())
    assert (raised.model, raised.failed_calls, raised.correct) == ("error", 1, False)
    assert rs.run_once(case, Oracle(), env=ENV, clock=ticking()).failed_calls == 0


@pytest.mark.parametrize("raises", [False, True])
def test_a_void_run_exits_4_and_writes_neither_baseline_nor_record(tmp_path, capsys, raises):
    rc = run_main(tmp_path, *FULL, "--write-baseline", resolver=Flaky(lambda _i: True, raises=raises))
    assert rc == rs.EXIT_VOID == 4
    assert not (tmp_path / "baseline.json").exists()
    assert not (tmp_path / "resolver_validation.json").exists()
    data = result_file(tmp_path)
    assert data["void"]["void"] is True
    assert data["void"]["failed_model_calls"] == data["void"]["model_calls"] > 0
    err = capsys.readouterr().err
    assert "RUN VOID:" in err and "model calls timed out or failed (limit 5%); rerun later" in err


def test_void_is_decided_before_the_gates_and_the_latency_stop(tmp_path):
    # Every call times out: the case is wrong for the gates and slow for the latency stop.
    rc = run_main(tmp_path, "--ids", "ssn4-corrected-en", resolver=Flaky(lambda _i: True),
                  clock=ticking(2.0))
    assert rc == rs.EXIT_VOID


def test_one_failed_call_over_the_limit_voids_a_full_run(tmp_path):
    calls = full_run_calls(tmp_path)
    over = int(calls * rs.VOID_MAX_FAILED_SHARE) + 1
    step = calls // over
    rc = run_main(tmp_path, *FULL, "--write-baseline", resolver=Flaky(lambda i: i % step == 0 and i < over * step))
    assert rc == rs.EXIT_VOID
    assert result_file(tmp_path)["void"]["failed_model_calls"] == over
    assert not (tmp_path / "baseline.json").exists()
    assert not (tmp_path / "resolver_validation.json").exists()


def test_at_the_limit_the_run_is_scored_by_its_gates_with_failures_counted_wrong(tmp_path, capsys):
    calls = full_run_calls(tmp_path)
    at = int(calls * rs.VOID_MAX_FAILED_SHARE)
    assert at >= 1, "the full suite must make enough calls for the limit to allow one failure"
    step = calls // at
    rc = run_main(tmp_path, *FULL, "--write-baseline", resolver=Flaky(lambda i: i % step == 0 and i < at * step))
    data = result_file(tmp_path)
    assert data["void"] == {"failed_model_calls": at, "model_calls": calls,
                            "limit": rs.VOID_MAX_FAILED_SHARE, "void": False}
    assert data["report"]["overall"]["correct_rate"] < 1.0
    assert rc == (rs.EXIT_PASS if data["gates"]["passed"] else rs.EXIT_GATE)
    assert (tmp_path / "baseline.json").exists() is data["gates"]["passed"]
    assert (tmp_path / "resolver_validation.json").exists() is data["gates"]["passed"]
    out = capsys.readouterr()
    assert f"timed out or failed {at}" in out.out and "RUN VOID" not in out.err


def test_the_summary_reports_failed_calls_in_every_run(tmp_path, capsys):
    assert run_main(tmp_path, "--ids", "zip-clean-en") == rs.EXIT_PASS
    assert "timed out or failed 0" in capsys.readouterr().out
    assert result_file(tmp_path)["report"]["overall"]["failed_model_calls"] == 0
