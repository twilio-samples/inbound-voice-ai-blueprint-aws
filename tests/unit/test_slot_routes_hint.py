"""Admin API: a slot's resolver texts (``resolverHint``, ``resolverExamples``,
``resolverTypeExamples``) through ``GET /slots`` and ``PUT /slots/{name}``. In-memory store."""

from __future__ import annotations

from typing import Any

import pytest

from lambdas.admin_api import audit
from lambdas.admin_api.app import AdminApi, Deps
from lambdas.admin_api.slot_routes import SLOT_FIELDS
from owlbank.policy import Policy
from owlbank.store import MemoryStore
from tests.admin_api_fakes import POOL_ID, Clock, FakeCognito, call, claims, seeded_store

VIEWER = claims(["admin-viewer"])
EDITOR = claims(["admin-editor"])
GOOD = [{"said": "the first three are nine four one and the last two are zero two", "answer": "94102"}]


def make() -> tuple[AdminApi, MemoryStore]:
    store = seeded_store()
    clock = Clock()
    return AdminApi(Deps(store=store, cognito=FakeCognito(), user_pool_id=POOL_ID, retention_days=90,
                         clock=clock, suffix=clock.suffix)), store


def put(api: AdminApi, name: str, body: dict[str, Any], who: dict[str, Any] = EDITOR) -> tuple[int, Any]:
    return call(api, "PUT", f"/slots/{name}", body, who=who)


def zip_view(api: AdminApi) -> dict[str, Any]:
    body = call(api, "GET", "/slots", who=VIEWER)[1]
    return next(s for s in body["slots"] if s["name"] == "zip")


def test_the_resolver_fields_are_slot_fields() -> None:
    assert {"resolverHint", "resolverExamples", "resolverTypeExamples"} <= set(SLOT_FIELDS)
    assert not {"resolverHint", "resolverExamples", "resolverTypeExamples"} & audit.SECURITY_FIELDS


def test_get_slots_shows_the_hint_examples_and_switch_with_defaults() -> None:
    api, _ = make()
    view = zip_view(api)
    assert view["resolverHint"] == {} and view["resolverExamples"] == {}
    assert view["resolverTypeExamples"] is True


def test_put_a_hint_is_audited_as_a_non_security_change_and_needs_revalidation() -> None:
    api, store = make()
    status, body = put(api, "zip", {"rev": 0, "resolverHint": {"en-US": "a five digit ZIP code"}})
    assert status == 200, body
    assert body["changed"] is True and body["security_change"] is False and body["needs_revalidation"] is True
    assert body["slot"]["resolverHint"] == {"en-US": "a five digit ZIP code"} and body["slot"]["rev"] == 1
    (entry,) = store.query("admin_audit", {"pk": "policy#slot#zip"})
    assert [c["field"] for c in entry["changes"]] == ["resolverHint"] and entry["security_change"] is False
    assert zip_view(api)["resolverHint"] == {"en-US": "a five digit ZIP code"}
    assert Policy.from_store(store).slot("zip").resolver_hint["en-US"] == "a five digit ZIP code"


def test_put_examples_and_the_type_examples_switch() -> None:
    api, _ = make()
    status, body = put(api, "zip", {"rev": 0, "resolverExamples": {"en-US": GOOD}, "resolverTypeExamples": False})
    assert status == 200, body
    assert body["slot"]["resolverExamples"] == {"en-US": GOOD} and body["slot"]["resolverTypeExamples"] is False
    status, body = put(api, "zip", {"rev": 1, "resolverTypeExamples": None, "resolverExamples": None})
    assert status == 200 and body["slot"]["resolverTypeExamples"] is True and body["slot"]["resolverExamples"] == {}


@pytest.mark.parametrize(("body", "field"), [
    ({"resolverHint": {"en-US": "y" * 301}}, "slot#zip.resolverHint.en-US"),
    ({"resolverHint": {"en-US": "code 12345 here"}}, "slot#zip.resolverHint.en-US"),
    ({"resolverHint": {"en-US": ""}}, "slot#zip.resolverHint.en-US"),
    ({"resolverHint": {"xx-YY": "a note"}}, "slot#zip.resolverHint"),
    ({"resolverHint": "a note"}, "slot#zip.resolverHint"),
    ({"resolverExamples": {"en-US": [{"said": "one two", "answer": "12"}]}}, "slot#zip.resolverExamples.en-US[0]"),
    ({"resolverExamples": {"en-US": [{"said": "x", "answer": "94102", "kind": "decline"}]}},
     "slot#zip.resolverExamples.en-US[0]"),
    ({"resolverExamples": {"en-US": GOOD * 9}}, "slot#zip.resolverExamples.en-US"),
    ({"resolverTypeExamples": "no"}, "slot#zip.resolverTypeExamples"),
])
def test_a_bad_hint_or_example_is_400_naming_the_slot_field(body: dict[str, Any], field: str) -> None:
    api, store = make()
    status, out = put(api, "zip", {"rev": 0, **body})
    assert status == 400, out
    assert out["field"].startswith(field) and out["issues"][0]["field"] == out["field"]
    assert store.query("admin_audit", {"pk": "policy#slot#zip"}) == []
    assert zip_view(api)["rev"] == 0


def test_get_slots_lists_the_uses_of_each_slot_and_a_slot_write_keeps_them() -> None:
    api, _ = make()
    assert {u["id"] for u in zip_view(api)["uses"]} == {"login.zip", "stepup.zip"}
    body = put(api, "zip", {"rev": 0, "resolverHint": {"en-US": "a ZIP code"}})[1]
    assert {u["id"] for u in body["slot"]["uses"]} == {"login.zip", "stepup.zip"}


def test_a_slot_hint_edit_by_a_viewer_is_refused() -> None:
    api, _ = make()
    assert put(api, "zip", {"rev": 0, "resolverHint": {"en-US": "a ZIP"}}, VIEWER)[0] == 403
