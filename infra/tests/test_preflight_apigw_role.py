"""Preflight's API Gateway logging role check and its cache, with stubbed API Gateway and IAM clients
(botocore Stubber, no AWS call)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import boto3
import pytest
import test_preflight as tp
from botocore.stub import Stubber

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preflight.py"
spec = importlib.util.spec_from_file_location("preflight_apigw_role", SCRIPT)
preflight = importlib.util.module_from_spec(spec)
sys.modules["preflight_apigw_role"] = preflight
spec.loader.exec_module(preflight)

ACCOUNT = "111111111111"
REGION = "us-east-1"
KEY = f"owlbank:apigw-account-role:{ACCOUNT}:{REGION}"
OWL_NAME = "OwlBankApi-ApiCloudWatchRole73EC6FC4-AbCdEf123456"
OTHER_NAME = "TeamApiGatewayLogs"
MANAGED_ARN = "arn:aws:iam::aws:policy/service-role/AmazonAPIGatewayPushToCloudWatchLogs"
NAME = f"API Gateway logging role ({REGION})"
CACHED = "API Gateway logging role decision cached in"
PERMS = "Reused logging role permissions"


def _arn(name, path="/"):
    return f"arn:aws:iam::{ACCOUNT}:role{path}{name}"


def _client(service):
    return boto3.client(service, region_name=REGION, aws_access_key_id="testing",
                        aws_secret_access_key="testing")


def _role(name, path="/"):
    return {"Path": path, "RoleName": name, "RoleId": "AROAEXAMPLEROLEID01", "Arn": _arn(name, path),
            "CreateDate": datetime(2026, 1, 1, tzinfo=UTC)}


def _status(r):
    return "FAIL" if not r.ok else "WARN" if r.warn else "PASS"


def _by_name(results):
    return {r.name.split(" cached in ")[0] + (" cached in" if " cached in " in r.name else ""): r
            for r in results}


def _inline(*actions, effect="Allow"):
    return json.dumps({"Version": "2012-10-17",
                       "Statement": [{"Effect": effect, "Action": list(actions), "Resource": "*"}]})


def _check(tmp_path, *, role_arn=None, account_error=None, roles=None, roles_error=None,
           attached=None, attached_error=None, inline=None, inline_error=None, ctx=None, iam=True):
    """Run the check against stubs, in call order. ``roles``: the ListRoles page (``None``: not called
    unless ``roles_error``); ``attached``/``inline``: the reused role's policies (``inline`` maps a
    policy name to its document)."""
    apigw, iam_client = _client("apigateway"), _client("iam")
    ctx = tmp_path / "cdk.context.json" if ctx is None else ctx
    with Stubber(apigw) as ast, Stubber(iam_client) as ist:
        if account_error:
            ast.add_client_error("get_account", service_error_code=account_error, http_status_code=403)
        else:
            ast.add_response("get_account", {"cloudwatchRoleArn": role_arn} if role_arn else {}, {})
        if roles_error:
            ist.add_client_error("list_roles", service_error_code=roles_error, http_status_code=403)
        elif roles is not None:
            ist.add_response("list_roles", {"Roles": roles}, {})
        role_name = (role_arn or "").rsplit("/", 1)[-1]
        if attached_error:
            ist.add_client_error("list_attached_role_policies", service_error_code=attached_error,
                                 http_status_code=403, expected_params={"RoleName": role_name})
        elif attached is not None:
            ist.add_response("list_attached_role_policies", {"AttachedPolicies": [
                {"PolicyName": a.rsplit("/", 1)[-1], "PolicyArn": a} for a in attached]},
                {"RoleName": role_name})
        if inline_error:
            ist.add_client_error("list_role_policies", service_error_code=inline_error,
                                 http_status_code=403, expected_params={"RoleName": role_name})
        elif inline is not None:
            ist.add_response("list_role_policies", {"PolicyNames": list(inline)}, {"RoleName": role_name})
            for pname, doc in inline.items():
                ist.add_response("get_role_policy", {"RoleName": role_name, "PolicyName": pname,
                                                     "PolicyDocument": quote(doc)},
                                 {"RoleName": role_name, "PolicyName": pname})
        results = preflight.check_apigw_logging_role(apigw, iam_client if iam else None, ACCOUNT, REGION, ctx)
        ast.assert_no_pending_responses()
        ist.assert_no_pending_responses()
    return results, ctx


def _cached(ctx):
    return json.loads(ctx.read_text(encoding="utf-8"))[KEY]


# ---------------------------------------------------------------- classification table

@pytest.mark.parametrize("kw, existing, manage", [
    ({}, "none", True),
    ({"role_arn": _arn(OWL_NAME), "roles": [_role("SomethingElse")]}, "none", True),
    ({"role_arn": _arn(OTHER_NAME), "roles": []}, "none", True),
    ({"role_arn": _arn(OWL_NAME), "roles": [_role(OWL_NAME)]}, "owlbank", True),
    ({"role_arn": _arn(OWL_NAME), "roles_error": "AccessDenied"}, "owlbank", True),
    ({"role_arn": _arn(OWL_NAME, "/service-role/"), "roles": [_role(OWL_NAME, "/service-role/")]},
     "owlbank", True),
], ids=["empty", "deleted-owlbank", "deleted-other", "owlbank", "owlbank-listroles-denied",
        "owlbank-with-path"])
def test_classification_rows_that_manage(kw, existing, manage, tmp_path):
    results, ctx = _check(tmp_path, **kw)
    assert [r.name for r in results] == [NAME, f"{CACHED} {ctx}"]
    assert all(_status(r) == "PASS" for r in results)
    assert f"({existing})" in results[0].detail and "manageApiGatewayAccountRole=true" in results[0].detail
    assert _cached(ctx) == {"existing": existing, "manage": manage}
    assert KEY in results[1].detail


def test_listroles_denied_says_existence_is_unknown(tmp_path):
    results, _ = _check(tmp_path, role_arn=_arn(OWL_NAME), roles_error="AccessDenied")
    assert "existence is unknown" in results[0].detail and "AccessDenied" in results[0].detail


@pytest.mark.parametrize("path", ["/", "/team/logs/"])
def test_foreign_role_is_other_and_not_managed(path, tmp_path):
    results, ctx = _check(tmp_path, role_arn=_arn(OTHER_NAME, path), roles=[_role(OTHER_NAME, path)],
                          attached=[MANAGED_ARN])
    by = _by_name(results)
    assert "(other)" in by[NAME].detail and "manageApiGatewayAccountRole=false" in by[NAME].detail
    assert _status(by[NAME]) == "PASS"
    assert _cached(ctx) == {"existing": "other", "manage": False}
    assert _status(by[PERMS]) == "PASS"


def test_foreign_role_with_listroles_denied_is_other(tmp_path):
    results, ctx = _check(tmp_path, role_arn=_arn(OTHER_NAME), roles_error="AccessDenied",
                          attached_error="AccessDenied")
    by = _by_name(results)
    assert "(other)" in by[NAME].detail and "existence is unknown" in by[NAME].detail
    assert _cached(ctx) == {"existing": "other", "manage": False}
    assert _status(by[PERMS]) == "WARN"


def test_owlbank_prefix_inside_a_path_segment_is_not_owlbank(tmp_path):
    arn = _arn("Team", "/OwlBankApi-ApiCloudWatchRole/")
    results, ctx = _check(tmp_path, role_arn=arn, roles=[_role("Team", "/OwlBankApi-ApiCloudWatchRole/")],
                          attached=[], inline={})
    assert _cached(ctx)["existing"] == "other"


# ---------------------------------------------------------------- reused role permissions

def _perms(tmp_path, **kw):
    results, _ = _check(tmp_path, role_arn=_arn(OTHER_NAME), roles=[_role(OTHER_NAME)], **kw)
    return _by_name(results)[PERMS]


def test_reused_role_with_the_managed_policy_passes(tmp_path):
    r = _perms(tmp_path, attached=[MANAGED_ARN])
    assert _status(r) == "PASS" and "AmazonAPIGatewayPushToCloudWatchLogs" in r.detail


def test_a_customer_policy_with_the_managed_name_does_not_count(tmp_path):
    fake = f"arn:aws:iam::{ACCOUNT}:policy/service-role/AmazonAPIGatewayPushToCloudWatchLogs"
    assert _status(_perms(tmp_path, attached=[fake], inline={})) == "WARN"


@pytest.mark.parametrize("docs", [
    {"logs": _inline("logs:CreateLogStream", "logs:PutLogEvents")},
    {"logs": _inline("logs:*")},
    {"a": _inline("logs:createlogstream"), "b": _inline("logs:Put*")},
])
def test_reused_role_with_inline_permissions_passes(docs, tmp_path):
    r = _perms(tmp_path, attached=[], inline=docs)
    assert _status(r) == "PASS" and "inline policy" in r.detail


@pytest.mark.parametrize("docs", [
    {},
    {"half": _inline("logs:PutLogEvents")},
    {"deny": _inline("logs:CreateLogStream", "logs:PutLogEvents", effect="Deny")},
    {"other": _inline("s3:GetObject")},
])
def test_reused_role_without_the_permissions_warns(docs, tmp_path):
    r = _perms(tmp_path, attached=["arn:aws:iam::aws:policy/ReadOnlyAccess"], inline=docs)
    assert _status(r) == "WARN" and "AmazonAPIGatewayPushToCloudWatchLogs" in r.fix


@pytest.mark.parametrize("kw", [{"attached_error": "AccessDenied"},
                                {"attached": [], "inline_error": "AccessDenied"}])
def test_policy_reads_denied_warn(kw, tmp_path):
    r = _perms(tmp_path, **kw)
    assert _status(r) == "WARN" and "AccessDenied" in r.detail


def test_without_an_iam_client_existence_is_unknown_and_permissions_warn(tmp_path):
    results, ctx = _check(tmp_path, role_arn=_arn(OTHER_NAME), iam=False)
    by = _by_name(results)
    assert "existence is unknown" in by[NAME].detail and _status(by[PERMS]) == "WARN"
    assert _cached(ctx) == {"existing": "other", "manage": False}


def test_no_permission_check_unless_the_role_is_reused(tmp_path):
    results, _ = _check(tmp_path, role_arn=_arn(OWL_NAME), roles=[_role(OWL_NAME)])
    assert PERMS not in _by_name(results)


# ---------------------------------------------------------------- errors and the cache

def test_getaccount_denied_warns_and_caches_nothing(tmp_path):
    ctx = tmp_path / "cdk.context.json"
    ctx.write_text(json.dumps({"other": 1}), encoding="utf-8")
    results, _ = _check(tmp_path, account_error="AccessDeniedException", ctx=ctx)
    (r,) = results
    assert _status(r) == "WARN" and "AccessDeniedException" in r.detail
    assert "-c manageApiGatewayAccountRole=true|false" in r.fix
    assert json.loads(ctx.read_text(encoding="utf-8")) == {"other": 1}


@pytest.mark.parametrize("stale", [{"existing": "none", "manage": True},
                                   {"existing": "owlbank", "manage": True},
                                   {"existing": "other", "manage": False}])
def test_getaccount_denied_removes_an_earlier_decision_and_keeps_other_keys(tmp_path, stale):
    ctx = tmp_path / "cdk.context.json"
    others = {"owlbank:az-ids:111111111111:us-east-1": {"us-east-1a": "use1-az1"}, "x": [1, 2]}
    ctx.write_text(json.dumps({**others, KEY: stale}), encoding="utf-8")
    results, _ = _check(tmp_path, account_error="AccessDeniedException", ctx=ctx)
    assert [_status(r) for r in results] == ["WARN", "PASS"]
    assert "removed" in results[1].name
    assert json.loads(ctx.read_text(encoding="utf-8")) == others


def test_getaccount_denied_with_an_unreadable_cache_fails(tmp_path):
    ctx = tmp_path / "cdk.context.json"
    ctx.write_text("[1, 2]", encoding="utf-8")
    results, _ = _check(tmp_path, account_error="AccessDeniedException", ctx=ctx)
    assert [_status(r) for r in results] == ["WARN", "FAIL"]
    assert ctx.read_text(encoding="utf-8") == "[1, 2]"


def test_getaccount_denied_creates_no_file(tmp_path):
    _, ctx = _check(tmp_path, account_error="AccessDeniedException")
    assert not ctx.exists()


def test_cache_write_keeps_other_keys_and_rewrites_the_entry(tmp_path):
    ctx = tmp_path / "cdk.context.json"
    before = {"owlbank:az-ids:111111111111:us-east-1": {"us-east-1a": "use1-az1"}, "x": [1, 2],
              KEY: {"existing": "other", "manage": False}}
    ctx.write_text(json.dumps(before), encoding="utf-8")
    _check(tmp_path, ctx=ctx)
    after = json.loads(ctx.read_text(encoding="utf-8"))
    assert after == {**before, KEY: {"existing": "none", "manage": True}}


@pytest.mark.parametrize("make", [
    lambda p: (p / "cdk.context.json", "[1, 2]"),
    lambda p: (p / "missing-dir" / "cdk.context.json", None),
], ids=["not-an-object", "unwritable"])
def test_a_context_file_that_cannot_be_written_fails(make, tmp_path):
    ctx, content = make(tmp_path)
    if content is not None:
        ctx.write_text(content, encoding="utf-8")
    results, _ = _check(tmp_path, ctx=ctx)
    by = _by_name(results)
    assert _status(by[CACHED]) == "FAIL" and "rerun preflight" in by[CACHED].fix
    assert preflight.report(results) == 1
    if content is not None:
        assert ctx.read_text(encoding="utf-8") == content


def test_read_only_directory_fails(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        results, _ = _check(tmp_path, ctx=ro / "cdk.context.json")
    finally:
        ro.chmod(0o700)
    assert _status(_by_name(results)[CACHED]) == "FAIL"


@pytest.mark.parametrize("kw", [
    {"role_arn": _arn(OWL_NAME), "roles": [_role(OWL_NAME)]},
    {"role_arn": _arn(OWL_NAME), "roles": []},
    {"role_arn": _arn(OTHER_NAME, "/svc/"), "roles": [_role(OTHER_NAME, "/svc/")], "attached": [],
     "inline": {}},
    {"role_arn": _arn(OTHER_NAME), "roles_error": "AccessDenied", "attached_error": "AccessDenied"},
])
def test_no_role_arn_or_name_is_printed_or_cached(kw, tmp_path, capsys):
    results, ctx = _check(tmp_path, **kw)
    preflight.report(results)
    printed = capsys.readouterr().out + ctx.read_text(encoding="utf-8")
    name = kw["role_arn"].rsplit("/", 1)[-1]
    assert kw["role_arn"] not in printed and name not in printed and ":role/" not in printed


# ---------------------------------------------------------------- run() and main()

def test_run_adds_the_check_when_given_the_api_gateway_client(tmp_path):
    c = tp.Clients()
    tp._pre(c)
    apigw = _client("apigateway")
    c.s["apigateway"] = Stubber(apigw)
    c.s["apigateway"].add_response("get_account", {}, {})
    ctx = tmp_path / "cdk.context.json"
    results = c.run(apigw=apigw, context_file=ctx)
    assert [_status(r) for r in results if r.name == NAME] == ["PASS"]
    assert json.loads(ctx.read_text(encoding="utf-8"))[KEY] == {"existing": "none", "manage": True}


def test_main_passes_the_api_gateway_and_iam_clients_and_context_file(monkeypatch, tmp_path):
    seen = {}
    tp._Session.calls = []
    monkeypatch.setitem(sys.modules, "boto3", type(sys)("boto3"))
    sys.modules["boto3"].Session = tp._Session
    monkeypatch.setattr(preflight, "run", lambda **kw: seen.update(kw) or [])
    ctx = tmp_path / "ctx.json"
    for argv in ([], ["--post-deploy"]):
        seen.clear()
        assert preflight.main(["--no-prefix-list", "--context-file", str(ctx), *argv]) == 0
        assert seen["apigw"] == "apigateway@default" and seen["iam"] == "iam@default"
        assert seen["context_file"] == ctx
