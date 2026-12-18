"""Slot uses (``slotUses``): the shipped data, the seed checks, ``prompt_for``, the table round
trip, and the seed writing the resolver texts the validation record hashes."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from typing import Any

import pytest

from owlbank.policy import Policy, PolicyError
from owlbank.slot_policy import (
    SlotPolicyError,
    SlotUse,
    effective_examples,
    effective_hint,
    load_use,
    parse_use,
    prompt_for,
)
from owlbank.slots import resolver_validation
from owlbank.slots.resolver_texts import MAX_HINT_CHARS
from owlbank.store import MemoryStore
from scripts import seed
from scripts._common import DATA_DIR, ScriptError


def load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


POLICY = load("policy.json")
CATALOG = load("prompt_catalog.json")
LANGS = list(CATALOG["languages"])
USES = POLICY["slotUses"]
TEXTS = {(e["key"], e["lang"]): e["text"] for e in CATALOG["entries"]}

#: Each new key and the old key whose text it carries (both are kept). The no-match texts have no
#: old key: each use holds its own.
OLD_KEY_OF: dict[str, str] = {}
for _flow in ("login", "stepup"):
    for _f in ("zip", "ssn4", "otp"):
        OLD_KEY_OF[f"{_flow}.{_f}"] = f"factor.{_f}"
        OLD_KEY_OF[f"{_flow}.{_f}.keypad"] = f"factor.{_f}.keypad"
OLD_KEY_OF |= {
    "keyed_login.phone": "login.phone_number", "keyed_login.phone.keypad": "login.phone_number.keypad",
    "keyed_login.phone.no_match2": "login.phone_number_retry",
    "keyed_login.phone.no_match2.keypad": "login.phone_number_retry.keypad",
    "confirm.card": "prompt.card",
}


def mutated(fn: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    policy, catalog = copy.deepcopy(POLICY), copy.deepcopy(CATALOG)
    fn(policy, catalog)
    return policy, catalog


def drop_entry(catalog: dict[str, Any], key: str, lang: str) -> None:
    catalog["entries"] = [e for e in catalog["entries"] if (e["key"], e["lang"]) != (key, lang)]


def set_text(catalog: dict[str, Any], key: str, lang: str, text: str) -> None:
    for e in catalog["entries"]:
        if (e["key"], e["lang"]) == (key, lang):
            e["text"] = text


# --------------------------------------------------------------------------- shipped data


def test_shipped_uses_pass_the_seed_checks() -> None:
    seed.check_slot_uses(POLICY, CATALOG)


def test_shipped_uses_cover_each_flow_slot_and_tool_confirmation() -> None:
    assert set(USES) == {*(f"{f}.{s}" for f in ("login", "stepup") for s in ("zip", "ssn4", "otp")),
                         "keyed_login.phone", "confirm.make_payment", "confirm.transfer_funds",
                         "confirm.card"}
    assert USES["confirm.make_payment"]["slot"] == "yes_no"


@pytest.mark.parametrize("new,old", sorted(OLD_KEY_OF.items()))
@pytest.mark.parametrize("lang", LANGS)
def test_new_catalog_key_carries_the_exact_old_text_and_the_old_key_stays(new: str, old: str, lang: str) -> None:
    assert TEXTS[(new, lang)] == TEXTS[(old, lang)]


def test_every_key_a_use_names_exists_in_every_language() -> None:
    for use in USES.values():
        for key in use["prompts"].values():
            assert all((key, lang) in TEXTS for lang in LANGS), key


def test_no_use_shares_a_key_with_another() -> None:
    seen: dict[str, str] = {}
    for use_id, use in USES.items():
        for key in use["prompts"].values():
            assert seen.setdefault(key, use_id) == use_id, key


def test_policy_loads_the_uses_and_round_trips_through_the_table() -> None:
    policy = Policy.from_dict(POLICY)
    assert set(policy.uses()) == set(USES)
    store = MemoryStore()
    for item in Policy.to_items(POLICY):
        store.put("policy", item)
    meta = store.get("policy", {"pk": "meta"})
    assert meta is not None and set(meta["uses"]) == set(USES)
    from_table = Policy.from_store(store)
    assert from_table.uses() == policy.uses() and from_table.use_problems == ()
    assert from_table.use("login.zip").prompts.initial == "login.zip"


def test_policy_without_uses_loads_none_and_does_not_fail() -> None:
    doc = {k: v for k, v in POLICY.items() if k != "slotUses"}
    assert Policy.from_dict(doc).uses() == {}


def test_prompt_keys_a_use_names_count_as_referenced() -> None:
    assert {"login.zip.no_match", "confirm.card"} <= Policy.from_dict(POLICY).referenced_prompt_keys()


def test_a_use_in_the_table_that_cannot_be_asked_is_left_out_with_an_error() -> None:
    store = MemoryStore()
    for item in Policy.to_items(POLICY):
        store.put("policy", item)
    store.put("policy", {"pk": "use#login.zip", "slot": "zip", "prompts": {"noMatch1": "login.zip.no_match"}})
    policy = Policy.from_store(store)
    assert "login.zip" not in policy.uses() and "login.ssn4" in policy.uses()
    assert any(p.field == "use#login.zip.prompts.initial" for p in policy.use_problems)


# --------------------------------------------------------------------------- seeding rejects


def _share_key(policy: dict[str, Any], _catalog: dict[str, Any]) -> None:
    policy["slotUses"]["stepup.zip"]["prompts"]["initial"] = "login.zip"


def _missing_language(_policy: dict[str, Any], catalog: dict[str, Any]) -> None:
    drop_entry(catalog, "login.zip.no_match", "es-US")


def _unavailable_value(_policy: dict[str, Any], catalog: dict[str, Any]) -> None:
    set_text(catalog, "confirm.make_payment.no_match", "en-US", "Please say yes or no, {options}.")


def _level_factor_without_use(policy: dict[str, Any], _catalog: dict[str, Any]) -> None:
    del policy["slotUses"]["login.otp"], policy["slotUses"]["stepup.otp"]


def _unknown_slot(policy: dict[str, Any], _catalog: dict[str, Any]) -> None:
    policy["slotUses"]["login.zip"]["slot"] = "nope"


def _no_initial(policy: dict[str, Any], _catalog: dict[str, Any]) -> None:
    del policy["slotUses"]["login.zip"]["prompts"]["initial"]


@pytest.mark.parametrize("fn,expected", [
    (_share_key, "is also used by use#login.zip"),
    (_missing_language, "has no entry in es-US"),
    (_unavailable_value, "doesn't provide"),
    (_level_factor_without_use, "the factor otp has no use"),
    (_unknown_slot, "must name a slot"),
    (_no_initial, "initial: is required"),
])
def test_seeding_rejects_each_bad_case(fn: Any, expected: str) -> None:
    policy, catalog = mutated(fn)
    with pytest.raises((ScriptError, PolicyError), match=expected):  # the policy parser may refuse first
        seed.check_slot_uses(policy, catalog)


def test_build_plan_rejects_a_shared_key() -> None:
    policy, catalog = mutated(_share_key)
    with pytest.raises(ScriptError, match="also used by"):
        seed.build_plan(load("fixtures.json"), policy, catalog, stage="prod")


def test_the_confirmation_initial_may_use_the_tools_arguments() -> None:
    assert "{amount}" in TEXTS[("confirm.make_payment", "en-US")]
    seed.check_slot_uses(POLICY, CATALOG)


def test_policy_refuses_a_bad_use_when_seeded() -> None:
    policy = copy.deepcopy(POLICY)
    policy["slotUses"]["login.zip"]["prompts"]["noMatch9"] = "x"
    with pytest.raises(PolicyError, match="unknown prompt kind"):
        Policy.to_items(policy)


# --------------------------------------------------------------------------- prompt_for and the hint


def a_use(**prompts: str | None) -> SlotUse:
    return parse_use("login.zip", {"slot": "zip", "prompts": {"initial": "i", **{
        k: v for k, v in prompts.items() if v is not None}}}, slots=Policy.from_dict(POLICY)._current().slots)


def test_prompt_for_walks_initial_then_the_numbered_keys() -> None:
    use = a_use(noMatch1="m1", noMatch2="m2", noInput1="n1")
    assert [prompt_for(use, "initial"), prompt_for(use, "noMatch", 1), prompt_for(use, "noMatch", 2),
            prompt_for(use, "noInput", 1)] == ["i", "m1", "m2", "n1"]


def test_prompt_for_falls_back_when_a_key_is_unset() -> None:
    use = a_use(noMatch1="m1", noInput1=None)
    assert prompt_for(use, "noMatch", 2) == "m1"
    assert prompt_for(use, "noInput", 2) == "i"
    assert prompt_for(use, "noMatch", 5) == "m1"


def test_the_use_hint_replaces_the_slots_for_its_language_only() -> None:
    slots = Policy.from_dict(POLICY)._current().slots
    slot = slots["zip"]
    doc = {"slot": "zip", "prompts": {"initial": "login.zip"}, "resolverHint": {"en-US": "a ZIP, said slowly"}}
    use = parse_use("login.zip", doc, slots=slots)
    with_hint = replace(slot, resolver_hint={"en-US": "slot hint", "es-US": "pista"})
    assert effective_hint(use, with_hint, "en-US") == "a ZIP, said slowly"
    assert effective_hint(use, with_hint, "es-US") == "pista"
    assert effective_hint(None, with_hint, "en-US") == "slot hint"
    assert effective_hint(None, slot, "en-US") is None
    assert effective_examples(use, slot, "en-US") == ()


@pytest.mark.parametrize("bad,msg", [
    ({"slot": "zip", "prompts": {"initial": "k"}, "resolverHint": {"en-US": "x" * (MAX_HINT_CHARS + 1)}},
     "at most"),
    ({"slot": "zip", "prompts": {"initial": "k"}, "resolverHint": {"en-US": "code 1234 5"}}, "4 or more digits"),
    ({"slot": "zip", "prompts": {"initial": "k"}, "extra": 1}, "unknown field"),
    ({"slot": "zip", "prompts": {"initial": "k"},
      "resolverExamples": {"en-US": [{"said": "x", "answer": "abc"}]}}, "resolverExamples"),
])
def test_a_use_override_gets_the_slot_checks(bad: dict[str, Any], msg: str) -> None:
    slots = Policy.from_dict(POLICY)._current().slots
    with pytest.raises(SlotPolicyError, match=msg):
        parse_use("login.zip", bad, slots=slots)
    use, problems = load_use("login.zip", bad, slots=slots)
    assert use is not None and problems  # lenient: the override is dropped, the use stays askable


# --------------------------------------------------------------------------- the seed writes the hashed texts


def test_hashed_fields_include_the_use_overrides() -> None:
    policy = copy.deepcopy(POLICY)
    before = resolver_validation.contract_parts(CATALOG, policy)["slots"]
    policy["slotUses"]["login.zip"]["resolverHint"] = {"en-US": "a ZIP code"}
    after = resolver_validation.contract_parts(CATALOG, policy)["slots"]
    assert before == {} and set(after) == {"login.zip"}


def test_seed_replaces_a_live_resolver_text_with_policy_json_s() -> None:
    policy = copy.deepcopy(POLICY)
    policy["slots"]["zip"]["resolverHint"] = {"en-US": "a US ZIP code"}
    items = Policy.to_items(policy)
    live = {"slot#zip": {"pk": "slot#zip", "keypad_only": True, "rev": 3,
                         "resolverHint": {"en-US": "edited in the console"},
                         "resolverExamples": {"en-US": []}, "resolverTypeExamples": False}}
    merge = seed.merge_slots(items, live, overwrite=False)
    merged = next(i for i in merge.items if i["pk"] == "slot#zip")
    assert merged["resolverHint"] == {"en-US": "a US ZIP code"}
    assert "resolverExamples" not in merged and "resolverTypeExamples" not in merged
    assert merged["keypad_only"] is True  # other tuned fields still survive
    assert {f for f, _, _ in merge.replaced} == {"slots.zip.resolverHint", "slots.zip.resolverExamples",
                                                 "slots.zip.resolverTypeExamples"}
    assert not any(f.startswith("slots.zip.resolver") for f, _, _ in merge.differences)
    assert "resolver texts replaced" in seed.render_slots_report(merge)


def test_what_a_seeded_table_serves_is_what_the_gate_hashes() -> None:
    policy = copy.deepcopy(POLICY)
    policy["slots"]["zip"]["resolverHint"] = {"en-US": "a US ZIP code"}
    policy["slotUses"]["login.zip"]["resolverHint"] = {"en-US": "a ZIP code, usually said in one go"}
    store = MemoryStore()
    store.put("policy", {"pk": "slot#zip", "resolverHint": {"en-US": "stale"}, "rev": 1})
    items = seed.merge_slots(Policy.to_items(policy), seed.read_live_slots(store, Policy.to_items(policy)),
                             overwrite=False).items
    for item in items:
        store.put("policy", item)
    served = Policy.from_store(store)
    hashed = resolver_validation.contract_parts(CATALOG, policy)["slots"]
    assert served.slot("zip").resolver_hint == policy["slots"]["zip"]["resolverHint"]
    assert served.use("login.zip").resolver_hint == policy["slotUses"]["login.zip"]["resolverHint"]
    assert set(hashed) == {"zip", "login.zip"}


def test_a_use_whose_slot_is_not_a_string_is_skipped_not_a_crash() -> None:
    import json
    from pathlib import Path

    from owlbank.policy import Policy

    doc = json.loads((Path(__file__).parents[2] / "data" / "policy.json").read_text())
    doc["slotUses"]["login.zip"]["slot"] = ["zip"]
    Policy.from_dict(doc)
