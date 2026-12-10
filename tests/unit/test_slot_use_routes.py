"""Admin API slot-use routes: ``GET`` and ``PUT /slot-uses/{id}`` and
``GET /slot-uses/{id}/resolver-prompt``, over an in-memory store. No network."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from lambdas.admin_api.app import ROUTES, AdminApi, Deps
from owlbank.slots import resolver
from owlbank.slots.types.registry import REGISTRY
from owlbank.store import MemoryStore, TransactionCancelled
from tests.admin_api_fakes import POOL_ID, Clock, FakeCognito, call, claims, seeded_store

VIEWER = claims(["admin-viewer"])
EDITOR = claims(["admin-editor"])


def make() -> tuple[AdminApi, MemoryStore]:
    store = seeded_store()
    clock = Clock()
    api = AdminApi(Deps(store=store, cognito=FakeCognito(), user_pool_id=POOL_ID, retention_days=90,
                        clock=clock, suffix=clock.suffix))
    return api, store


def put(api: AdminApi, use_id: str, body: dict[str, Any], who: dict[str, Any] = EDITOR) -> tuple[int, Any]:
    return call(api, "PUT", f"/slot-uses/{use_id}", body, who=who)


def stored(store: MemoryStore, use_id: str) -> dict[str, Any]:
    item = store.get("policy", {"pk": f"use#{use_id}"})
    assert item is not None
    return item


def audits(store: MemoryStore, use_id: str) -> list[dict[str, Any]]:
    return store.query("admin_audit", {"pk": f"policy#use#{use_id}"})


# --------------------------------------------------------------------------- routes and access


def test_routes_are_registered_with_read_and_write_access() -> None:
    by_name = {r.name: r for r in ROUTES}
    assert (by_name["get_slot_use"].method, by_name["get_slot_use"].access) == ("GET", "read")
    assert (by_name["put_slot_use"].method, by_name["put_slot_use"].access) == ("PUT", "write")
    assert by_name["get_resolver_prompt"].template == "/slot-uses/{id}/resolver-prompt"
    assert by_name["get_resolver_prompt"].access == "read"


def test_a_viewer_reads_but_cannot_write() -> None:
    api, store = make()
    assert call(api, "GET", "/slot-uses/login.zip", who=VIEWER)[0] == 200
    assert call(api, "GET", "/slot-uses/login.zip/resolver-prompt", who=VIEWER)[0] == 200
    status, _ = put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "a ZIP code"}}, VIEWER)
    assert status == 403
    assert stored(store, "login.zip").get("resolverHint") is None and audits(store, "login.zip") == []


def test_no_token_is_401() -> None:
    api, _ = make()
    assert call(api, "GET", "/slot-uses/login.zip", no_claims=True)[0] == 401


# --------------------------------------------------------------------------- GET


def test_get_shows_the_prompt_set_and_no_override() -> None:
    api, _ = make()
    status, body = call(api, "GET", "/slot-uses/login.zip", who=VIEWER)
    assert status == 200, body
    use = body["use"]
    assert use["id"] == "login.zip" and use["slot"] == "zip" and use["slot_type"] == "digits"
    assert use["prompts"]["initial"] == "login.zip" and use["loaded"] is True and use["problems"] == []
    assert use["hint_override"] == [] and use["examples_override"] == [] and use["rev"] == 0
    assert body["revalidation"]["command"] == "scripts/resolver_suite.py"


@pytest.mark.parametrize("use_id", ["nope.zip", "login", "Login.zip", "login.zip.x", "login.zip%00"])
def test_get_unknown_use_is_404(use_id: str) -> None:
    api, _ = make()
    assert call(api, "GET", f"/slot-uses/{use_id}", who=VIEWER)[0] == 404


def test_an_item_meta_does_not_list_is_not_reachable() -> None:
    api, store = make()
    store.put("policy", {"pk": "use#login.extra", "slot": "zip", "prompts": {"initial": "login.zip"}})
    assert call(api, "GET", "/slot-uses/login.extra", who=VIEWER)[0] == 404
    assert put(api, "login.extra", {"rev": 0, "resolverHint": {"en-US": "x"}})[0] == 404


# --------------------------------------------------------------------------- PUT


def test_put_hint_writes_item_and_audit_in_one_step() -> None:
    api, store = make()
    status, body = put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "the ZIP of the account"}})
    assert status == 200, body
    assert body["changed"] is True and body["needs_revalidation"] is True and body["security_change"] is False
    assert body["use"]["rev"] == 1 and body["use"]["hint_override"] == ["en-US"]
    item = stored(store, "login.zip")
    assert item["resolverHint"] == {"en-US": "the ZIP of the account"} and item["slot"] == "zip"
    assert item["rev"] == 1
    (entry,) = audits(store, "login.zip")
    assert entry["target"] == {"kind": "slot_use", "id": "login.zip"} and entry["security_change"] is False
    assert entry["changes"] == [{"field": "resolverHint", "old": None,
                                 "new": {"en-US": "the ZIP of the account"}}]
    assert entry["rev"] == 1 and entry["actor"]["sub"] == "sub-actor"
    # It reaches the front door's own loader.
    from owlbank.policy import Policy
    policy = Policy.from_store(store)
    assert dict(policy.use("login.zip").resolver_hint) == {"en-US": "the ZIP of the account"}


def test_put_examples_and_prompts_are_accepted_when_valid() -> None:
    api, store = make()
    ex = [{"said": "the first three are nine four one and the last two are zero two", "answer": "94102"}]
    assert put(api, "login.zip", {"rev": 0, "resolverExamples": {"en-US": ex}})[0] == 200
    body = put(api, "login.zip", {"rev": 1, "prompts": {"initial": "login.zip",
                                                         "noMatch1": "login.zip.no_match"}})[1]
    assert body["changed"] is True and body["needs_revalidation"] is False
    assert stored(store, "login.zip")["resolverExamples"]["en-US"] == ex
    assert stored(store, "login.zip")["prompts"] == {"initial": "login.zip", "noMatch1": "login.zip.no_match"}


@pytest.mark.parametrize(("body", "field"), [
    ({"resolverHint": {"en-US": "x" * 301}}, "use#login.zip.resolverHint.en-US"),
    ({"resolverHint": {"en-US": "account 1234 5678"}}, "use#login.zip.resolverHint.en-US"),
    ({"resolverHint": {"en-US": "   "}}, "use#login.zip.resolverHint.en-US"),
    ({"resolverHint": {"fr-FR": "un code"}}, "use#login.zip.resolverHint"),
    ({"resolverHint": ["a"]}, "use#login.zip.resolverHint"),
    ({"resolverExamples": {"en-US": [{"said": "one two", "answer": "12"}]}},
     "use#login.zip.resolverExamples.en-US[0]"),
    ({"resolverExamples": {"en-US": [{"said": "x", "answer": "none", "kind": "bogus"}]}},
     "use#login.zip.resolverExamples.en-US[0]"),
    ({"resolverExamples": {"en-US": "nope"}}, "use#login.zip.resolverExamples.en-US"),
    ({"prompts": {"initial": "no.such.key"}}, "use#login.zip.prompts.initial"),
    ({"prompts": {"noMatch1": "login.zip.no_match"}}, "use#login.zip.prompts.initial"),
    ({"prompts": {"initial": "login.ssn4"}}, "use#login.zip.prompts.initial"),
    ({"prompts": {"initial": "login.zip", "bogus": "login.zip.no_match"}}, "use#login.zip.prompts.bogus"),
    ({"prompts": None}, "use#login.zip.prompts"),
])
def test_put_bad_input_is_400_naming_the_field_and_changes_nothing(body: dict[str, Any], field: str) -> None:
    api, store = make()
    before = stored(store, "login.zip")
    status, out = put(api, "login.zip", {"rev": 0, **body})
    assert status == 400, out
    assert out["field"].startswith(field), out
    assert out["issues"] and out["issues"][0]["field"] == out["field"]
    assert stored(store, "login.zip") == before and audits(store, "login.zip") == []


def test_a_bad_hint_names_the_use_not_the_slot() -> None:
    api, _ = make()
    status, out = put(api, "stepup.zip", {"rev": 0, "resolverHint": {"en-US": "a" * 400}})
    assert status == 400 and out["field"] == "use#stepup.zip.resolverHint.en-US"


def test_put_refuses_a_bad_request_shape() -> None:
    api, _ = make()
    assert put(api, "login.zip", {"rev": 0})[0] == 400
    assert put(api, "login.zip", {"resolverHint": {"en-US": "a"}})[0] == 400  # no rev
    status, out = put(api, "login.zip", {"rev": 0, "mode": "assisted"})
    assert status == 400 and out["field"] == "mode"
    status, out = put(api, "login.zip", {"rev": 0, "slot": "ssn4", "resolverHint": {"en-US": "a"}})
    assert status == 400 and out["field"] == "slot"
    assert put(api, "login.zip", {"rev": 0, "slot": "zip", "resolverHint": {"en-US": "a"}})[0] == 200


def test_put_with_a_stale_rev_is_409_with_the_current_use() -> None:
    api, store = make()
    assert put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "one"}})[0] == 200
    status, out = put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "two"}})
    assert status == 409
    assert out["current"]["rev"] == 1 and out["current"]["resolverHint"] == {"en-US": "one"}
    assert len(audits(store, "login.zip")) == 1


def test_a_cancelled_transaction_is_409_and_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    api, store = make()

    def cancel(*_a: Any, **_k: Any) -> None:
        raise TransactionCancelled("cancelled")

    monkeypatch.setattr(store, "transact_write", cancel)
    assert put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "one"}})[0] == 409
    assert stored(store, "login.zip").get("resolverHint") is None and audits(store, "login.zip") == []


def test_null_removes_an_override_and_no_change_writes_nothing() -> None:
    api, store = make()
    put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "one"}})
    status, out = put(api, "login.zip", {"rev": 1, "resolverHint": {"en-US": "one"}})
    assert status == 200 and out["changed"] is False and out["needs_revalidation"] is False
    assert len(audits(store, "login.zip")) == 1 and stored(store, "login.zip")["rev"] == 1
    status, out = put(api, "login.zip", {"rev": 1, "resolverHint": None})
    assert status == 200 and out["changed"] is True and out["use"]["hint_override"] == []
    assert "resolverHint" not in stored(store, "login.zip")


def test_a_write_to_one_use_leaves_the_slot_and_other_uses_alone() -> None:
    api, store = make()
    slot_before, other_before = store.get("policy", {"pk": "slot#zip"}), stored(store, "stepup.zip")
    put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "one"}})
    assert store.get("policy", {"pk": "slot#zip"}) == slot_before and stored(store, "stepup.zip") == other_before


def test_the_log_line_carries_field_names_not_text(caplog: pytest.LogCaptureFixture) -> None:
    api, _ = make()
    with caplog.at_level(logging.INFO):
        put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "a distinctive hint wording"}})
        put(api, "login.zip", {"rev": 1, "resolverHint": {"en-US": "a distinctive hint wording 12345"}})
    text = "\n".join(r.getMessage() + json.dumps(getattr(r, "__dict__", {}), default=str) for r in caplog.records)
    assert "distinctive" not in text
    assert "admin_config_write" in text


def test_a_confirm_use_for_a_tool_can_be_edited() -> None:
    api, _ = make()
    status, out = put(api, "confirm.make_payment", {"rev": 0, "resolverHint": {"en-US": "agree to the payment"}})
    assert status == 200, out
    assert out["use"]["slot"] == "yes_no"


# --------------------------------------------------------------------------- GET /slots


def test_get_slots_lists_each_slots_uses_with_the_override_marker() -> None:
    api, _ = make()
    put(api, "stepup.zip", {"rev": 0, "resolverHint": {"en-US": "the ZIP on file"}})
    status, body = call(api, "GET", "/slots", who=VIEWER)
    assert status == 200
    zip_slot = next(s for s in body["slots"] if s["name"] == "zip")
    uses = {u["id"]: u for u in zip_slot["uses"]}
    assert set(uses) == {"login.zip", "stepup.zip"}
    assert uses["stepup.zip"]["hint_override"] == ["en-US"] and uses["login.zip"]["hint_override"] == []
    assert uses["login.zip"]["prompts"]["initial"] == "login.zip"
    assert next(s for s in body["slots"] if s["name"] == "yes_no")["uses"]


# --------------------------------------------------------------------------- resolver prompt


def prompt(api: AdminApi, use_id: str, lang: str | None = "en-US") -> tuple[int, Any]:
    return call(api, "GET", f"/slot-uses/{use_id}/resolver-prompt", query={"lang": lang} if lang else None,
                who=VIEWER)


def part(body: dict[str, Any], name: str) -> dict[str, Any]:
    return next(p for p in body["parts"] if p["name"] == name)


def test_resolver_prompt_is_assembled_by_the_resolvers_own_builders() -> None:
    api, _ = make()
    status, body = prompt(api, "login.zip")
    assert status == 200, body
    assert body["system_text"] == resolver.system_text(False) and part(body, "system_text")["editable"] is False
    assert body["type_guidance"] == REGISTRY["digits"].guidance() and part(body, "type_guidance")["editable"] is False
    assert body["type_guidance"] in body["system_text"]
    assert body["payload"]["slot"]["name"] == "zip" and body["payload"]["language"] == "en-US"
    assert part(body, "language_notes")["text"] == body["payload"]["language_notes"]
    assert part(body, "type_examples")["examples"] == body["payload"]["examples"]
    assert part(body, "type_examples")["source"]["key"] == "resolver.examples.digits"
    assert part(body, "hint")["editable"] is True and part(body, "hint")["from"] is None
    assert body["text_problems"] == []


def test_resolver_prompt_holds_no_caller_data_and_no_reply() -> None:
    api, _ = make()
    body = prompt(api, "login.zip")[1]
    text = json.dumps(body)
    assert "utterance" not in body["payload"] and body["payload"]["collected"] == []
    assert body["payload"]["pending"] is None and body["reply_placeholder"] in ("<the caller's reply>",)
    for secret in ("token", "password", "secret"):
        assert secret not in json.dumps(body["payload"]).lower()
    assert "sub-actor" not in text and "actor@example.com" not in text


def test_the_use_hint_replaces_the_slots_and_shows_where_it_came_from() -> None:
    api, store = make()
    slot = store.get("policy", {"pk": "slot#zip"})
    assert slot is not None
    store.put("policy", {**slot, "resolverHint": {"en-US": "the slot hint"}})
    body = prompt(api, "login.zip")[1]
    assert part(body, "hint")["text"] == "the slot hint" and part(body, "hint")["from"] == "slot"
    assert body["payload"]["slot"]["hint"] == "the slot hint"
    put(api, "login.zip", {"rev": 0, "resolverHint": {"en-US": "the use hint"}})
    body = prompt(api, "login.zip")[1]
    assert part(body, "hint")["from"] == "use" and part(body, "hint")["source"]["item"] == "use#login.zip"
    assert body["payload"]["slot"]["hint"] == "the use hint"
    assert prompt(api, "stepup.zip")[1]["payload"]["slot"]["hint"] == "the slot hint"  # another use: the slot's


def test_examples_come_after_the_types_defaults_and_a_use_replaces_the_slots() -> None:
    api, _ = make()
    defaults = prompt(api, "login.zip")[1]["payload"]["examples"]
    ex = {"said": "the first three are nine four one and the last two are zero two", "answer": "94102"}
    put(api, "login.zip", {"rev": 0, "resolverExamples": {"en-US": [ex]}})
    body = prompt(api, "login.zip")[1]
    assert body["payload"]["examples"] == [*defaults, ex]
    assert part(body, "examples")["from"] == "use"


def test_the_language_follows_the_query_and_a_bad_one_is_400() -> None:
    api, _ = make()
    body = prompt(api, "login.zip", "es-US")[1]
    assert body["lang"] == "es-US" and body["payload"]["language"] == "es-US"
    assert prompt(api, "login.zip", None)[1]["lang"] == "en-US"
    status, out = prompt(api, "login.zip", "fr-FR")
    assert status == 400 and out["field"] == "lang"
    assert prompt(api, "login.zip", "../x")[0] == 400
    assert prompt(api, "no.such")[0] == 404


def test_a_choice_use_lists_its_options_in_the_payload() -> None:
    api, _ = make()
    body = prompt(api, "confirm.card")[1]
    assert [o["value"] for o in body["payload"]["known_options"]] == ["red", "purple", "rewards"]
    assert body["payload"]["caller_options"] == ["red", "purple", "rewards"]


def test_the_catalog_parts_are_marked_read_only_where_the_prompts_route_protects_them() -> None:
    api, _ = make()
    body = prompt(api, "login.zip")[1]
    for name in ("language_notes", "type_examples"):
        src = part(body, name)["source"]
        assert src["kind"] == "catalog" and src["editable"] is False and src["reason"]


def test_a_confirm_use_prompts_cannot_be_repointed_to_another_key() -> None:
    api, store = make()
    before = stored(store, "confirm.make_payment")
    status, out = put(api, "confirm.make_payment", {"rev": 0, "prompts": {"initial": "common.goodbye"}})
    assert status == 400 and out["field"] == "use#confirm.make_payment.prompts"
    assert stored(store, "confirm.make_payment") == before
    assert audits(store, "confirm.make_payment") == []


@pytest.mark.parametrize("key", ["agent.system", "resolver.system", "mask.account", "confirm.make_payment"])
def test_a_use_cannot_point_at_protected_or_unspoken_keys(key: str) -> None:
    api, store = make()
    before = stored(store, "login.zip")
    status, out = put(api, "login.zip", {"rev": 0, "prompts": {"initial": key}})
    assert status == 400 and out["field"].startswith("use#login.zip.prompts")
    assert stored(store, "login.zip") == before
