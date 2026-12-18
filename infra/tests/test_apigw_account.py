"""OwlBankApi manages the account's API Gateway logging role only on a decision, and never deletes it.

* ``AWS::ApiGateway::Account`` and the CDK logging role are in ``OwlBankApi`` exactly when the
  decision is ``true``, and in no other stack (``OwlBankAdmin`` included).
* Neither ever carries a ``Delete`` deletion or update-replace policy.

Checked over four fixed context sets rather than Hypothesis, since each synth takes seconds: the flag
``true`` (the shared ``synth_default``), the flag ``false``, a cached ``owlbank`` decision with no
flag, and the placeholder account with no decision (``build_app`` with no context, as ``app.py``
runs it). The last two synthesize, which also guards aws-cdk-lib's refusal of a removal policy
without the role. A real account with no decision and a cached ``other`` with the flag ``true`` fail
synth. The pure decision inputs are covered in ``test_apigw_account_unit.py`` and
``test_apigw_account_props.py``.

The parity tests keep ``scripts/preflight.py``'s local copies (it can't import ``owlbank_infra``)
equal to ``owlbank_infra.apigw_account``: the context key, the name prefix and the classification
rule, and the entry preflight writes passes synth's validation.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import pytest
from conftest import INFRA, Synth

from owlbank_infra import apigw_account as acct
from owlbank_infra.app_builder import build_app
from owlbank_infra.config import FAKE_ACCOUNT
from owlbank_infra.nag import ACKS

SCRIPT = INFRA / "scripts" / "preflight.py"
_spec = importlib.util.spec_from_file_location("preflight_apigw_parity", SCRIPT)
preflight = importlib.util.module_from_spec(_spec)
sys.modules["preflight_apigw_parity"] = preflight
_spec.loader.exec_module(preflight)

API = "OwlBankApi"
ADMIN = "OwlBankAdmin"
ACCOUNT_TYPE = "AWS::ApiGateway::Account"
PUSH_POLICY = "AmazonAPIGatewayPushToCloudWatchLogs"
#: A fictional real-looking account, not the placeholder: synth must not default it.
REAL = "222222222222"


def _synth_app(tmp_path: Path, context: dict | None) -> Synth:
    first_ack = len(ACKS)
    app, stacks = build_app(context, outdir=str(tmp_path))
    templates = {s.stack_name: s.template for s in app.synth().stacks}
    return Synth(templates=templates, stacks=stacks, outdir=tmp_path, acks=ACKS[first_ack:])


def _is_logging_role(res: dict) -> bool:
    if res["Type"] != "AWS::IAM::Role":
        return False
    arns = res.get("Properties", {}).get("ManagedPolicyArns", [])
    return any(PUSH_POLICY in str(arn) for arn in arns)


def _managed(synth: Synth) -> dict[str, list[tuple[str, dict]]]:
    """Per stack, the Account resources and CDK logging roles in it."""
    found: dict[str, list[tuple[str, dict]]] = {}
    for stack, lid, res in synth.resources():
        if res["Type"] == ACCOUNT_TYPE or _is_logging_role(res):
            found.setdefault(stack, []).append((lid, res))
    return found


def _assert_p1_p2(synth: Synth, *, manage: bool) -> None:
    found = _managed(synth)
    assert set(found) <= {API}, f"the logging role or Account resource outside {API}: {sorted(found)}"
    types = sorted(res["Type"] for _, res in found.get(API, []))
    expected = sorted([ACCOUNT_TYPE, "AWS::IAM::Role"]) if manage else []
    assert types == expected, (manage, types)
    for lid, res in found.get(API, []):
        for policy in ("DeletionPolicy", "UpdateReplacePolicy"):
            assert res.get(policy) != "Delete", (lid, policy)
            assert res.get(policy) == "Retain", (lid, policy)


def _region(synth_default: Synth) -> str:
    return synth_default.cfg.region


@pytest.fixture(scope="module")
def synth_flag_false(tmp_path_factory) -> Synth:
    return _synth_app(tmp_path_factory.mktemp("apigw-false"),
                      {"adminConsole": "false", "manageApiGatewayAccountRole": "false"})


@pytest.fixture(scope="module")
def synth_cached_owlbank(tmp_path_factory, synth_default) -> Synth:
    """No flag, the decision preflight caches for OwlBank's own role, and the admin console on."""
    key = acct.apigw_role_context_key(FAKE_ACCOUNT, _region(synth_default))
    return _synth_app(tmp_path_factory.mktemp("apigw-cached"),
                      {"adminConsole": "true", key: {"existing": "owlbank", "manage": True}})


@pytest.fixture(scope="module")
def synth_no_context(tmp_path_factory) -> Synth:
    """``build_app`` with no context at all, as ``app.py`` and ``build_app({})`` run it: the
    placeholder account with no decision, admin console on (its dev default)."""
    return _synth_app(tmp_path_factory.mktemp("apigw-none"), None)


# ---- Both properties over the four context sets ----------------------------------------

def test_flag_true_manages_the_role_and_retains_it(synth_default):
    assert synth_default.cfg.manage_apigw_account_role is True
    _assert_p1_p2(synth_default, manage=True)


def test_flag_false_synthesizes_without_the_role(synth_flag_false):
    _assert_p1_p2(synth_flag_false, manage=False)


def test_cached_owlbank_decision_manages_the_role(synth_cached_owlbank):
    assert synth_cached_owlbank.cfg.manage_apigw_account_role is None
    _assert_p1_p2(synth_cached_owlbank, manage=True)


def test_admin_never_has_the_account_resource(synth_cached_owlbank, synth_no_context):
    for synth in (synth_cached_owlbank, synth_no_context):
        assert ADMIN in synth.templates
        assert not [lid for stack, lid, _ in synth.resources(ACCOUNT_TYPE) if stack == ADMIN]


def test_placeholder_with_no_decision_synthesizes_without_the_role(synth_no_context):
    assert synth_no_context.cfg.account == FAKE_ACCOUNT
    assert synth_no_context.cfg.manage_apigw_account_role is None
    _assert_p1_p2(synth_no_context, manage=False)


def test_logical_ids_are_the_ones_deployed(synth_default):
    lids = sorted(lid for lid, _ in _managed(synth_default)[API])
    assert lids == ["ApiAccountA18C9B29", "ApiCloudWatchRole73EC6FC4"]


def test_acknowledges_the_managed_policy_only_when_managing(synth_default, synth_flag_false):
    def iam4_acks(synth: Synth) -> list[str]:
        return [path for path, rule, _ in synth.acks
                if path.startswith(f"{API}/") and rule.startswith("AwsSolutions-IAM4") and PUSH_POLICY in rule]
    assert iam4_acks(synth_default)
    assert not iam4_acks(synth_flag_false)


# ---- synth refuses -------------------------------------------------------------

def test_real_account_with_no_decision_fails_synth(tmp_path):
    with pytest.raises(acct.ApiRoleDecisionError, match=acct.FLAG_KEY):
        build_app({"accountId": REAL}, outdir=str(tmp_path))


def test_cached_other_with_flag_true_fails_synth(tmp_path, synth_default):
    key = acct.apigw_role_context_key(FAKE_ACCOUNT, _region(synth_default))
    with pytest.raises(acct.ApiRoleDecisionError, match="'other'"):
        build_app({"manageApiGatewayAccountRole": "true", key: {"existing": "other", "manage": False}},
                  outdir=str(tmp_path))


# ---- preflight parity ----------------------------------------------------------

ARNS = (
    None,
    "",
    f"arn:aws:iam::{REAL}:role/OwlBankApi-ApiCloudWatchRole73EC6FC4-AbCdEf123456",
    f"arn:aws:iam::{REAL}:role/service-role/team/OwlBankApi-ApiCloudWatchRole73EC6FC4-AbCdEf",
    f"arn:aws:iam::{REAL}:role/OwlBankApi-ApiCloudWatchRole",
    f"arn:aws:iam::{REAL}:role/TeamApiGatewayLogs",
    f"arn:aws:iam::{REAL}:role/service-role/TeamApiGatewayLogs",
    f"arn:aws:iam::{REAL}:role/OwlBankApi-ApiCloudWatchRole/other-team-role",
    f"arn:aws:iam::{REAL}:role/owlbankapi-apicloudwatchrole73EC6FC4-lower",
    f"arn:aws-us-gov:iam::{REAL}:role/OwlBankApi-ApiCloudWatchRoleXYZ",
)


def test_preflight_constants_equal_synth_constants():
    assert preflight.APIGW_ROLE_CONTEXT_PREFIX == acct.APIGW_ROLE_CONTEXT_PREFIX
    assert preflight.OWLBANK_ROLE_PREFIX == acct.OWLBANK_ROLE_PREFIX
    assert preflight.APIGW_ROLE_FLAG == acct.FLAG_KEY
    for account, region in ((REAL, "us-east-1"), (FAKE_ACCOUNT, "eu-west-1")):
        assert preflight.apigw_role_context_key(account, region) == acct.apigw_role_context_key(account, region)


@pytest.mark.parametrize(("arn", "exists"), list(itertools.product(ARNS, (True, False, None))))
def test_preflight_classifies_and_decides_like_synth(arn, exists):
    existing = preflight.classify_apigw_role(arn, exists)
    assert existing == acct.classify(arn, exists)
    assert preflight.decide_apigw_role(existing) == acct.decide(existing)
    # The entry preflight writes is one synth accepts, and synth decides the same from it.
    entry = {"existing": existing, "manage": preflight.decide_apigw_role(existing)}
    key = acct.apigw_role_context_key(REAL, "us-east-1")
    assert acct.resolve(None, entry, account=REAL, context_key=key) is entry["manage"]
