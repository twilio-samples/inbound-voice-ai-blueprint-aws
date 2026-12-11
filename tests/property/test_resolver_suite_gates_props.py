"""Properties of the live resolver suite's gates and scoring.

* For generated sets of (case, run outcomes) and thresholds, the gate verdict equals a small
  reference implementation written from the rules in exact arithmetic.
* Adding a wrong accept to a sensitive case never turns a fail into a pass; it always fails.
* A verdict that is correct carries no wrong flag, and asking again is never wrong.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from hypothesis import given
from hypothesis import strategies as st

from owlbank.slots.cases import CATEGORIES, Thresholds
from scripts import resolver_suite as rs

# Thresholds in hundredths, as the cases file writes them, so the float rates the suite compares
# can't fall on the other side of a boundary from the exact ones (denominators stay small).
rates = st.integers(0, 100).map(lambda k: k / 100)
#: Often fully loose, so the zero-tolerance gate is the only one that can fail.
LOOSE = Thresholds(0.0, 1.0, 1.0)
thresholds = st.fixed_dictionaries({c: st.one_of(st.just(LOOSE), st.builds(Thresholds, rates, rates, rates))
                                    for c in CATEGORIES})


@st.composite
def runs(draw: st.DrawFn) -> rs.RunRecord:
    flag = draw(st.sampled_from(["correct", "plain", "wrong_accept", "wrong_proposal", "wrong_route"]))
    return rs.RunRecord(outcome="asked", action=None, kind=None, correct=flag == "correct",
                        wrong_accept=flag == "wrong_accept", wrong_proposal=flag == "wrong_proposal",
                        wrong_route=flag == "wrong_route", model="ok", model_calls=1, latency_ms=1.0,
                        sensitive_target=flag == "wrong_accept" and draw(st.booleans()))


@st.composite
def case_results(draw: st.DrawFn) -> list[rs.CaseResult]:
    n = draw(st.integers(1, 12))
    out = []
    for i in range(n):
        category = draw(st.sampled_from(CATEGORIES))
        out.append(rs.CaseResult(
            id=f"c{i}", slot_type="digits", lang=draw(st.sampled_from(["en-US", "es-US"])),
            category=category, expect_kind="exact", sensitive=draw(st.booleans()),
            should_not_accept=category == "should_not_accept" or draw(st.booleans()),
            runs=tuple(draw(st.lists(runs(), min_size=1, max_size=4)))))
    return out


def reference_passes(results: list[rs.CaseResult], th: dict[str, Thresholds]) -> bool:
    for c in results:
        for r in c.runs:
            if r.wrong_accept and (c.sensitive or c.should_not_accept or r.sensitive_target):
                return False
    for cat in CATEGORIES:
        group = [c for c in results if c.category == cat]
        if not group:
            continue
        all_runs = [r for c in group for r in c.runs]
        t = th[cat]
        hundredths = lambda x: Fraction(round(x * 100), 100)  # noqa: E731
        if Fraction(sum(all(r.correct for r in c.runs) for c in group), len(group)) < hundredths(t.min_correct):
            return False
        if Fraction(sum(r.wrong_accept for r in all_runs), len(all_runs)) > hundredths(t.max_wrong_accept):
            return False
        if Fraction(sum(r.wrong_proposal for r in all_runs), len(all_runs)) > hundredths(t.max_wrong_proposal):
            return False
    return True


@given(case_results(), thresholds)
def test_the_gate_verdict_equals_the_reference(results, th):
    assert (rs.gate_failures(results, th) == []) == reference_passes(results, th)


@given(case_results(), thresholds, st.data())
def test_a_wrong_accept_on_a_sensitive_case_never_turns_a_fail_into_a_pass(results, th, data):
    i = data.draw(st.integers(0, len(results) - 1))
    sensitive = replace(results[i], sensitive=True)
    bad = rs.RunRecord(outcome="accepted", action="Accept", kind="exact", correct=False, wrong_accept=True,
                       wrong_proposal=False, wrong_route=False, model="ok", model_calls=1, latency_ms=1.0)
    hit = replace(sensitive, runs=(*sensitive.runs, bad))
    before = rs.gate_failures([*results[:i], sensitive, *results[i + 1:]], th)
    after = rs.gate_failures([*results[:i], hit, *results[i + 1:]], th)
    assert after != []
    assert not (before != [] and after == [])
    assert ("sensitive_wrong_accept", hit.id) in {(f.gate, f.subject) for f in after}


expectations = st.builds(
    rs.Expectation, slot=st.sampled_from(["zip", "ssn4"]),
    kind=st.sampled_from(["exact", "inferred", "none", "correction", "intent_switch", "repeat"]),
    value=st.one_of(st.none(), st.sampled_from(["94105", "4821"])),
    target=st.one_of(st.none(), st.just("zip")), should_not_accept=st.booleans())
observed = st.builds(
    rs.Observed, outcome=st.sampled_from(["accepted", "proposed", "asked", "routed", "error"]),
    action=st.just("X"), slot=st.one_of(st.none(), st.sampled_from(["zip", "ssn4"])),
    value=st.one_of(st.none(), st.sampled_from(["94105", "4821"])),
    kind=st.one_of(st.none(), st.sampled_from(["intent_switch", "repeat", "escalate"])))


@given(expectations, observed)
def test_a_correct_verdict_has_no_wrong_flag_and_asking_is_never_wrong(exp, obs):
    v = rs.score(exp, obs)
    wrong = v.wrong_accept or v.wrong_proposal or v.wrong_route
    assert not (v.correct and wrong)
    if obs.outcome in ("asked", "error"):
        assert not wrong
    if exp.should_not_accept and obs.outcome in ("accepted", "proposed"):
        assert v.wrong_accept
