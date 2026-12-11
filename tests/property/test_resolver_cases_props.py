"""Properties of the resolver cases schema (:mod:`owlbank.slots.cases`).

* Any dict either parses as a case or is refused with a :class:`CaseError` that names a field of
  the dict (or a required one it lacks), never another exception.
* A canonical case (optional fields only when they differ from their default) parses and dumps
  back to the same dict, and a whole file does too.
* Whatever parses, dumps to a canonical dict that parses to the same case.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.slots import cases as rc
from owlbank.slots.resolver import RESOLVER_KINDS
from owlbank.slots.types import SCOPES

RAW = json.loads((Path(__file__).resolve().parents[2] / "data" / "resolver_cases.json").read_text())

names = st.from_regex(r"[a-z][a-z0-9_]{0,10}", fullmatch=True)
ids = st.from_regex(r"[a-z0-9][a-z0-9_-]{0,20}", fullmatch=True)
texts = st.text(min_size=1, max_size=40).filter(lambda s: s.strip() != "")
langs = st.sampled_from(["en-US", "es-US"])
value_kinds = st.sampled_from(["exact", "inferred"])
other_kinds = st.sampled_from([k for k in RESOLVER_KINDS if k not in rc.VALUE_KINDS])


@st.composite
def canonical_cases(draw: st.DrawFn) -> dict[str, Any]:
    """A valid case in canonical form: the fields in dump order, optional ones only when set."""
    shape = draw(st.sampled_from(["value", "correction", "other", "refuse"]))
    collected: list[dict[str, Any]] = []
    target = None
    value = None
    sna = False
    if shape == "value":
        kind = draw(value_kinds)
        value = draw(st.none() | texts)
        category = draw(st.sampled_from(["clean", "messy", "self_corrected", "choice", "off_script"]))
    elif shape == "correction":
        kind = "correction"
        target = draw(names)
        collected = [{"slot": target, "scope": draw(st.sampled_from(SCOPES)), "verified": draw(st.booleans())}]
        value = draw(texts)
        category = draw(st.sampled_from(["correction_of_earlier_slot", "messy", "clean"]))
    elif shape == "other":
        kind = draw(other_kinds)
        category = "intent_switch" if kind == "intent_switch" else draw(st.sampled_from(["off_script", "choice"]))
    else:
        kind = draw(other_kinds)
        sna = True
        category = "should_not_accept" if kind != "intent_switch" else "intent_switch"
    deterministic = draw(st.booleans())
    hint = draw(st.none() | st.from_regex(r"[a-z ]{1,40}", fullmatch=True).filter(lambda s: s.strip() != ""))
    full: dict[str, Any] = {
        "id": draw(ids),
        "use": None, "slot": None,
        "lang": draw(langs), "category": category, "question": draw(texts), "utterance": draw(texts),
        "collected": collected, "hint": hint, "expect_kind": kind, "expect_value": value,
        "expect_target": target, "should_not_accept": sna,
        "mode": "deterministic" if deterministic else "assisted",
        "fake_value": None if deterministic else draw(st.none() | texts),
        "tags": draw(st.lists(names, unique=True, max_size=3)),
    }
    full[draw(st.sampled_from(["use", "slot"]))] = draw(names)
    defaults = {"use": None, "slot": None, "collected": [], "hint": None, "expect_value": None,
                "expect_target": None, "mode": "assisted", "fake_value": None, "tags": []}
    return {k: v for k, v in full.items() if not (k in defaults and v == defaults[k])}


field_values = st.one_of(st.none(), st.booleans(), st.integers(-2, 2), texts, langs, names,
                         st.sampled_from(rc.CATEGORIES), st.sampled_from(RESOLVER_KINDS),
                         st.lists(names, max_size=2),
                         st.lists(st.fixed_dictionaries({"slot": names, "scope": st.sampled_from(SCOPES),
                                                         "verified": st.booleans()}), max_size=2))


@st.composite
def mutated_cases(draw: st.DrawFn) -> dict[str, Any]:
    """A canonical case with fields dropped, replaced or added at random."""
    case = draw(canonical_cases())
    for k in draw(st.lists(st.sampled_from(sorted(case)), max_size=3)):
        case.pop(k, None)
    for k in draw(st.lists(st.sampled_from(sorted(rc.CASE_FIELDS) + ["extra", "Value"]), max_size=3)):
        case[k] = draw(field_values)
    return case


@settings(max_examples=500)
@given(mutated_cases())
def test_a_case_dict_parses_or_is_refused_naming_a_field(raw):
    try:
        case = rc.parse_case(raw)
    except rc.CaseError as exc:
        root = exc.field.split(".")[0]
        assert root in raw or root in rc.CASE_FIELDS, exc
        assert exc.field in str(exc)
        return
    again = rc.dump_case(case)
    assert rc.parse_case(again) == case and rc.dump_case(rc.parse_case(again)) == again


@settings(max_examples=300)
@given(canonical_cases())
def test_load_then_dump_is_the_identity_for_a_canonical_case(raw):
    assert rc.dump_case(rc.parse_case(raw)) == raw


@settings(max_examples=50)
@given(st.lists(canonical_cases(), min_size=1, max_size=5, unique_by=lambda c: c["id"]))
def test_load_then_dump_is_the_identity_for_a_file(cases):
    data = {**RAW, "cases": cases}
    assert rc.dump(rc.parse(data)) == data
