"""Property tests: preflight's API Gateway logging role cache keeps every other key of the CDK
context file, and the decision read back from the file is the one the check printed. Fake clients
only; no AWS call."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preflight.py"
spec = importlib.util.spec_from_file_location("preflight_apigw_role_props", SCRIPT)
preflight = importlib.util.module_from_spec(spec)
sys.modules["preflight_apigw_role_props"] = preflight
spec.loader.exec_module(preflight)

ACCOUNT = "111111111111"
REGIONS = ("us-east-1", "us-west-2", "eu-west-1")

json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-10**6, 10**6) | st.text(max_size=12),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3),
    max_leaves=8)
context_docs = st.dictionaries(st.text(max_size=40), json_values, max_size=8)
role_names = st.one_of(
    st.from_regex(r"[A-Za-z0-9+=,.@_-]{1,30}", fullmatch=True),
    st.from_regex(r"[A-Za-z0-9-]{1,20}", fullmatch=True).map(lambda s: preflight.OWLBANK_ROLE_PREFIX + s))
paths = st.sampled_from(["/", "/service-role/", "/a/b/"])


class _Paginator:
    def __init__(self, pages: list[dict[str, Any]] | Exception):
        self.pages = pages

    def paginate(self, **_: Any) -> list[dict[str, Any]]:
        if isinstance(self.pages, Exception):
            raise self.pages
        return self.pages


class _Iam:
    """``ListRoles`` lists ``listed`` (``None``: denied); the reused role has no policies."""

    def __init__(self, listed: list[str] | None):
        self.listed = listed

    def get_paginator(self, op: str) -> _Paginator:
        if op == "list_roles":
            return _Paginator(PermissionError("denied") if self.listed is None
                              else [{"Roles": [{"RoleName": n} for n in self.listed]}])
        return _Paginator([{"AttachedPolicies": [], "PolicyNames": []}])


class _Apigw:
    def __init__(self, arn: str | None):
        self.arn = arn

    def get_account(self) -> dict[str, Any]:
        return {"cloudwatchRoleArn": self.arn} if self.arn else {}


@settings(max_examples=150, deadline=None)
@given(doc=context_docs, region=st.sampled_from(REGIONS), name=st.none() | role_names, path=paths,
       listing=st.sampled_from(["listed", "absent", "denied"]), runs=st.integers(1, 2))
def test_cache_keeps_other_keys_and_round_trips_the_decision(doc, region, name, path, listing, runs):
    arn = None if name is None else f"arn:aws:iam::{ACCOUNT}:role{path}{name}"
    listed = None if listing == "denied" else ([name] if listing == "listed" and name else ["Not A Role Name"])
    exists = None if listing == "denied" else listing == "listed" and name is not None
    key = preflight.apigw_role_context_key(ACCOUNT, region)
    with tempfile.TemporaryDirectory() as d:
        ctx = Path(d) / "cdk.context.json"
        ctx.write_text(json.dumps(doc), encoding="utf-8")
        for _ in range(runs):
            results = preflight.check_apigw_logging_role(_Apigw(arn), _Iam(listed), ACCOUNT, region, ctx)
        after = json.loads(ctx.read_text(encoding="utf-8"))
    others = {k: v for k, v in doc.items() if k != key}
    assert {k: v for k, v in after.items() if k != key} == others
    entry = after[key]
    # The oracle is the classification table, not the script's own classify.
    if name is None or exists is False:
        expected = "none"
    else:
        expected = "owlbank" if name.startswith("OwlBankApi-ApiCloudWatchRole") else "other"
    assert entry == {"existing": expected, "manage": expected in ("none", "owlbank")}
    printed = results[0].detail
    assert f"({entry['existing']})" in printed
    assert f"manageApiGatewayAccountRole={str(entry['manage']).lower()}" in printed


@settings(max_examples=100, deadline=None)
@given(doc=context_docs, key=st.text(min_size=1, max_size=40), value=json_values)
def test_cache_context_entry_sets_one_key_and_keeps_the_rest(doc, key, value):
    with tempfile.TemporaryDirectory() as d:
        ctx = Path(d) / "cdk.context.json"
        ctx.write_text(json.dumps(doc), encoding="utf-8")
        assert preflight.cache_context_entry(ctx, key, value) == key
        after = json.loads(ctx.read_text(encoding="utf-8"))
        assert sorted(p.name for p in Path(d).iterdir()) == ["cdk.context.json"]
    assert after == {**doc, key: value}
