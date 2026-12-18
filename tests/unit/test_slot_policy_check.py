"""The one slot config validator, :func:`owlbank.slot_policy.check`, and its three reporters.

Strict parsing raises the first issue, lenient loading fails closed with one ERROR per issue, and
the admin write answers 400 listing every issue. Constraint checks come from the registered type;
``endOfInputS`` is a positive whole number of seconds.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import (
    RESOLUTION_ITEM,
    CatalogView,
    SlotPolicyError,
    check,
    declares_options,
    load_slot,
    load_slot_resolution,
    parse_slot,
    parse_slot_resolution,
)
from owlbank.slots.types.registry import REGISTRY, build
from owlbank.store import MemoryStore
from tests.admin_api_fakes import POOL_ID, Clock, FakeCognito, call, claims, seeded_store

DATA = Path(__file__).resolve().parents[2] / "data"
SEED: dict[str, Any] = json.loads((DATA / "policy.json").read_text(encoding="utf-8"))
EDITOR = claims(["admin-editor"])
ZIP_DEF: dict[str, Any] = {"slotType": "digits", "constraints": {"length": 5},
                           "labelKey": "label.zip", "maxRetries": 2, "channel": "dtmf"}


def _issues(raw: Any, name: str = "x", factor_def: dict[str, Any] | None = None) -> list[Any]:
    return check(raw, item=f"slot#{name}", factor_def=factor_def, registry=REGISTRY, catalog=None)


# --------------------------------------------------------------------------- constraint values

BAD_CONSTRAINTS = [
    ("digits", {"length": "abc"}, "length"),
    ("digits", {"length": 0}, "length"),
    ("digits", {"length": True}, "length"),
    ("digits", {"length": 4.0}, "length"),
    ("digits", {"minLength": "1"}, "minLength"),
    ("digits", {"maxLength": -2}, "maxLength"),
    ("digits", {"minLength": 6, "maxLength": 4}, "minLength"),
    ("digits", {"length": 5, "maxLength": 6}, "length"),
    ("digits", {"size": 5}, "size"),
    ("phone", {"length": 9}, "length"),
    ("phone", {"region": "US"}, "region"),
    ("currency", {"max": "abc"}, "max"),
    ("currency", {"min": "10", "max": "5"}, "min"),
    ("currency", {"currency": "EUR"}, "currency"),
    ("number", {"min": -1}, "min"),
    ("number", {"max": 2.5}, "max"),
    ("number", {"min": "3"}, "min"),
    ("date", {"min": "bogus"}, "min"),
    ("date", {"min": "2027-01-01", "max": "2026-01-01"}, "min"),
    ("yes_no", {"length": 1}, "length"),
    ("choice", {"options": "red"}, "options"),
]


@pytest.mark.parametrize(("slot_type", "constraints", "key"), BAD_CONSTRAINTS)
def test_a_bad_constraint_is_refused_naming_the_slot_and_the_key(slot_type: str, constraints: dict[str, Any],
                                                                  key: str) -> None:
    raw = {"slotType": slot_type, "constraints": constraints, "flow": "confirm"}
    with pytest.raises(SlotPolicyError) as exc:
        parse_slot("pin", raw, factor_def=None)
    assert exc.value.field == "slot#pin.constraints" and key in exc.value.message


@pytest.mark.parametrize(("slot_type", "constraints", "key"), BAD_CONSTRAINTS)
def test_a_bad_constraint_loads_fail_closed_with_one_error_per_issue(slot_type: str, constraints: dict[str, Any],
                                                                     key: str) -> None:
    raw = {"slotType": slot_type, "constraints": constraints, "flow": "confirm"}
    settings, errors = load_slot("pin", raw, factor_def=None)
    issues = _issues(raw, "pin")
    assert settings is None and issues
    assert [(e.field, e.message) for e in errors] == [(i.field, f"{i.message}; {i.loaded_as}") for i in issues]
    assert all(e.message.endswith("the slot can't be loaded") for e in errors)


def test_a_bad_factor_constraint_names_the_factor_entry() -> None:
    fd = {**ZIP_DEF, "constraints": {"length": "five"}}
    with pytest.raises(SlotPolicyError) as exc:
        parse_slot("zip", {}, factor_def=fd)
    assert exc.value.field == "factors.zip.constraints" and "length" in exc.value.message
    assert load_slot("zip", {}, factor_def=fd)[0] is None


def test_good_constraints_of_every_shipped_slot_pass() -> None:
    factors = SEED["factors"]
    for name, raw in SEED["slots"].items():
        assert _issues(raw, name, factors.get(name)) == [], name


def test_check_lists_every_issue_in_field_order() -> None:
    raw = {"slotType": "digits", "constraints": {"length": "x", "minLength": 3}, "flow": "lunch",
           "barge_in": "yes", "confirm": "maybe", "endOfInputS": 0, "colour": 1}
    fields = [i.field for i in _issues(raw, "pin")]
    assert fields == ["slot#pin.colour", "slot#pin.barge_in", "slot#pin.flow", "slot#pin.constraints",
                      "slot#pin.constraints", "slot#pin.endOfInputS", "slot#pin.confirm"]


def test_an_unregistered_type_is_refused_by_the_registry_given() -> None:
    small = build(REGISTRY["digits"])
    raw = {"slotType": "yes_no", "flow": "confirm"}
    assert [i.field for i in check(raw, item="slot#ok", registry=small, catalog=None)] == ["slot#ok.slotType"]
    assert check(raw, item="slot#ok", registry=REGISTRY, catalog=None) == []


def test_check_refuses_an_item_key_it_does_not_know() -> None:
    with pytest.raises(ValueError):
        check({}, item="tool#x", registry=REGISTRY, catalog=None)


# --------------------------------------------------------------------------- endOfInputS


def test_end_of_input_reaches_the_declaration_and_the_gather_and_round_trips() -> None:
    raw = {"slotType": "digits", "constraints": {"minLength": 4, "maxLength": 8}, "flow": "confirm",
           "endOfInputS": 3}
    s = parse_slot("acct", raw, factor_def=None)
    assert s.decl.end_of_input_s == 3 and s.to_doc()["endOfInputS"] == 3
    assert parse_slot("acct", s.to_doc(), factor_def=None) == s
    spec = REGISTRY["digits"].gather(s.decl)
    assert spec.end_of_input_s == 3 and spec.num_digits is None


def test_end_of_input_on_a_factor_lives_in_its_entry() -> None:
    s = parse_slot("zip", {}, factor_def={**ZIP_DEF, "endOfInputS": 2})
    assert s.decl.end_of_input_s == 2
    with pytest.raises(SlotPolicyError) as exc:
        parse_slot("zip", {"endOfInputS": 2}, factor_def=ZIP_DEF)
    assert exc.value.field == "slot#zip.endOfInputS"


@pytest.mark.parametrize("value", [0, -1, 1.5, 2.0, "3", True, [], {}, "auto"])
def test_end_of_input_takes_only_a_positive_whole_number_of_seconds(value: Any) -> None:
    raw = {"slotType": "yes_no", "flow": "confirm", "endOfInputS": value}
    with pytest.raises(SlotPolicyError) as exc:
        parse_slot("yes_no", raw, factor_def=None)
    assert exc.value.field == "slot#yes_no.endOfInputS" and repr(value) not in exc.value.message
    settings, errors = load_slot("yes_no", raw, factor_def=None)
    assert settings is not None and settings.decl.end_of_input_s is None
    assert [e.field for e in errors] == ["slot#yes_no.endOfInputS"]
    assert "deployment's timeouts" in errors[0].message


# --------------------------------------------------------------------------- options by type, not by name


def test_only_a_type_that_declares_its_options_takes_options_or_generative() -> None:
    assert {n for n, t in REGISTRY.items() if declares_options(t)} == {"choice"}
    yes_no = {"slotType": "yes_no", "flow": "confirm"}
    assert [i.field for i in _issues({**yes_no, "options": [{"value": "red"}]}, "yes_no")] == ["slot#yes_no.options"]
    assert [i.loaded_as for i in _issues({**yes_no, "mode": "generative"}, "yes_no")] == ["loaded as assisted"]
    card = {"slotType": "choice", "flow": "confirm", "options": [{"value": "red"}], "mode": "generative"}
    assert _issues(card, "card") == []


# --------------------------------------------------------------------------- catalog


def test_with_spoken_names_a_missing_text_and_a_shared_name_are_issues() -> None:
    card = {"slotType": "choice", "flow": "confirm",
            "options": [{"value": "red", "aliases": {"en-US": ["crimson"]}}, {"value": "gold"}]}
    names = {"red": {"en-US": "Red card", "es-US": "Roja"}, "gold": {"en-US": "Crimson"}}
    cat = CatalogView(langs=("en-US", "es-US"), spoken_names=names)
    issues = check(card, item="slot#card", registry=REGISTRY, catalog=cat)
    assert [i.field for i in issues] == ["slot#card.options[1].value", "slot#card.options.aliases.en-US"]
    assert "option.card.gold" in issues[0].message and "es-US" in issues[0].message
    assert check(card, item="slot#card", registry=REGISTRY, catalog=None) == []


# --------------------------------------------------------------------------- slot_resolution


def test_check_covers_slot_resolution_as_parse_and_load_do() -> None:
    raw = {"default_mode": "fast", "resolver_budget_ms": 1}
    issues = check(raw, item=RESOLUTION_ITEM, registry=REGISTRY, catalog=None)
    assert [i.field for i in issues] == ["slot_resolution.default_mode", "slot_resolution.resolver_budget_ms"]
    with pytest.raises(SlotPolicyError) as exc:
        parse_slot_resolution(raw)
    assert exc.value.field == issues[0].field
    assert [e.field for e in load_slot_resolution(raw)[1]] == [i.field for i in issues]
    assert check(SEED["slot_resolution"], item=RESOLUTION_ITEM, registry=REGISTRY, catalog=None) == []


# --------------------------------------------------------------------------- run time: the policy table


def _store(doc: dict[str, Any]) -> MemoryStore:
    store = MemoryStore()
    for item in Policy.to_items(doc):
        store.put("policy", item)
    return store


def test_a_bad_constraint_in_the_table_loads_fail_closed_with_one_error_per_issue(
        caplog: pytest.LogCaptureFixture) -> None:
    store = _store(SEED)
    item = store.get("policy", {"pk": "slot#phone"})
    assert item is not None
    item["constraints"] = {"length": "ten", "region": "US"}
    item["endOfInputS"] = "soon"
    store.put("policy", item)
    with caplog.at_level(logging.ERROR, logger="owlbank.policy"):
        p = Policy.from_store(store)
    assert "phone" not in p.slots()
    want = ["slot#phone.constraints", "slot#phone.constraints", "slot#phone.endOfInputS"]
    assert [e.field for e in p.slot_problems] == want
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and r.name == "owlbank.policy"]
    assert len(errors) == len(want) and all(f in r.getMessage() for f, r in zip(want, errors, strict=True))
    assert "ten" not in " ".join(r.getMessage() for r in errors if "endOfInputS" in r.getMessage())


# --------------------------------------------------------------------------- admin: PUT /slots/{name}


def _admin(store: MemoryStore) -> Any:
    from lambdas.admin_api.app import AdminApi, Deps

    clock = Clock()
    return AdminApi(Deps(store=store, cognito=FakeCognito(), user_pool_id=POOL_ID, retention_days=90,
                         clock=clock, suffix=clock.suffix, accept_spoken_factors=True,
                         slot_mode_ceiling="assisted"))  # type: ignore[arg-type]


def test_admin_put_answers_400_listing_every_issue() -> None:
    store = seeded_store()
    item = store.get("policy", {"pk": "slot#phone"})
    assert item is not None
    store.put("policy", {**item, "constraints": {"length": 9}})
    before = copy.deepcopy(store.get("policy", {"pk": "slot#phone"}))
    status, body = call(_admin(store), "PUT", "/slots/phone",
                        {"rev": item.get("rev", 0), "barge_in": "no", "confirm": "maybe"}, who=EDITOR)
    assert status == 400, body
    fields = [i["field"] for i in body["issues"]]
    assert fields == ["slot#phone.barge_in", "slot#phone.constraints", "slot#phone.confirm"]
    assert body["field"] == fields[0] and body["message"] == body["issues"][0]["message"]
    assert store.get("policy", {"pk": "slot#phone"}) == before


def test_admin_put_lists_every_option_issue_including_the_catalog() -> None:
    store = seeded_store()
    options = [{"value": "red", "dtmf": "12"}, {"value": "gold"}, {"value": "Bad"}]
    status, body = call(_admin(store), "PUT", "/slots/card", {"rev": 0, "options": options}, who=EDITOR)
    assert status == 400, body
    fields = [i["field"] for i in body["issues"]]
    assert "slot#card.options[0].dtmf" in fields and "slot#card.options[2].value" in fields
    assert "slot#card.options[1].value" in fields  # no catalog text for option.card.gold


# --------------------------------------------------------------------------- seed


def test_the_shipped_policy_and_cases_test_slots_pass_strict_parsing() -> None:
    Policy.from_dict(copy.deepcopy(SEED))
    PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text(encoding="utf-8")))
    cases = json.loads((DATA / "resolver_cases.json").read_text(encoding="utf-8"))
    for name, raw in cases["test_slots"].items():
        assert _issues(raw, name) == [], name
