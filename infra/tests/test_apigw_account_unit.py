"""Examples of the API Gateway logging role decision and its context key.

The resolve order (flag over cache over placeholder), ``classify`` on an ARN with a path, what
the errors say (the exact key, the preflight command with ``--region``, the flag, never an ARN)
and the parsing of ``manageApiGatewayAccountRole``. The properties are in
``test_apigw_account_props.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from aws_cdk import App, Stack

from owlbank_infra.apigw_account import (
    ApiRoleDecisionError,
    apigw_role_context_key,
    classify,
    manage_account_role,
    resolve,
)
from owlbank_infra.app_builder import CONTEXT_KEYS
from owlbank_infra.config import FAKE_ACCOUNT, ConfigError, from_context

BASE = Path(__file__).resolve().parents[1]
REAL = "222222222222"
REGION = "us-west-2"
KEY = apigw_role_context_key(REAL, REGION)
FAKE_KEY = apigw_role_context_key(FAKE_ACCOUNT, REGION)
OWLBANK = {"existing": "owlbank", "manage": True}
NONE = {"existing": "none", "manage": True}
OTHER = {"existing": "other", "manage": False}
PREFLIGHT = f"uv run python scripts/preflight.py --profile <profile> --stage <stage> --region {REGION}"
FLAG = "-c manageApiGatewayAccountRole=true|false"


def test_context_key_names_account_and_region() -> None:
    assert apigw_role_context_key(REAL, REGION) == f"owlbank:apigw-account-role:{REAL}:{REGION}"


# --- resolve order -------------------------------------------------------------------------------

@pytest.mark.parametrize("cached", [None, OWLBANK, OTHER])
def test_flag_false_wins_over_a_cache_that_is_not_none(cached) -> None:
    assert resolve(False, cached, account=REAL, context_key=KEY) is False


def test_flag_false_with_no_account_role_raises_naming_the_way_out() -> None:
    with pytest.raises(ApiRoleDecisionError) as err:
        resolve(False, NONE, account=REAL, context_key=KEY)
    msg = str(err.value)
    assert "'none'" in msg and KEY in msg and "manageApiGatewayAccountRole=true" in msg
    assert PREFLIGHT in msg and "arn:" not in msg


@pytest.mark.parametrize("cached", [None, OWLBANK, NONE])
def test_flag_true_wins_over_a_cache_that_is_not_other(cached) -> None:
    assert resolve(True, cached, account=REAL, context_key=KEY) is True


def test_flag_true_wins_over_the_placeholder_default() -> None:
    assert resolve(True, None, account=FAKE_ACCOUNT, context_key=FAKE_KEY) is True


@pytest.mark.parametrize(("cached", "expected"), [(OWLBANK, True), (NONE, True), (OTHER, False)])
def test_cache_is_used_without_a_flag(cached, expected) -> None:
    assert resolve(None, cached, account=REAL, context_key=KEY) is expected


def test_cache_wins_over_the_placeholder_default() -> None:
    assert resolve(None, OWLBANK, account=FAKE_ACCOUNT, context_key=FAKE_KEY) is True


def test_placeholder_account_without_a_decision_is_false() -> None:
    assert resolve(None, None, account=FAKE_ACCOUNT, context_key=FAKE_KEY) is False


def test_malformed_cache_raises_even_with_a_flag() -> None:
    with pytest.raises(ApiRoleDecisionError):
        resolve(False, {"existing": "owlbank"}, account=REAL, context_key=KEY)


def test_hand_edited_other_with_manage_true_is_malformed() -> None:
    with pytest.raises(ApiRoleDecisionError, match="Delete the entry"):
        resolve(None, {"existing": "other", "manage": True}, account=REAL, context_key=KEY)


# --- classify ------------------------------------------------------------------------------------

def test_classify_takes_the_name_after_the_last_slash_of_a_path() -> None:
    owl = f"arn:aws:iam::{REAL}:role/service-role/team/OwlBankApi-ApiCloudWatchRole73EC6FC4-AbCdEf"
    assert classify(owl, True) == "owlbank"
    assert classify(owl, None) == "owlbank"
    foreign = f"arn:aws:iam::{REAL}:role/OwlBankApi-ApiCloudWatchRole/other-team-role"
    assert classify(foreign, True) == "other"


def test_classify_a_role_that_no_longer_exists_as_none() -> None:
    assert classify(f"arn:aws:iam::{REAL}:role/someone-elses-role", False) == "none"


def test_classify_an_unknown_foreign_role_as_other() -> None:
    assert classify(f"arn:aws:iam::{REAL}:role/someone-elses-role", None) == "other"


# --- error messages ------------------------------------------------------------------------------

def test_missing_decision_error_names_key_preflight_and_flag() -> None:
    with pytest.raises(ApiRoleDecisionError) as err:
        resolve(None, None, account=REAL, context_key=KEY)
    text = str(err.value)
    assert KEY in text and PREFLIGHT in text and FLAG in text and "infra/" in text
    assert "arn:" not in text


def test_other_with_flag_true_error_names_classification_key_and_way_out() -> None:
    with pytest.raises(ApiRoleDecisionError) as err:
        resolve(True, OTHER, account=REAL, context_key=KEY)
    text = str(err.value)
    assert "'other'" in text and KEY in text and PREFLIGHT in text
    assert "manageApiGatewayAccountRole=false" in text and "delete that entry" in text
    assert "arn:" not in text


def test_malformed_entry_error_says_delete_or_rerun_preflight_without_echoing_it() -> None:
    arn = f"arn:aws:iam::{REAL}:role/someone-elses-role"
    with pytest.raises(ApiRoleDecisionError) as err:
        resolve(None, {"existing": arn, "manage": False}, account=REAL, context_key=KEY)
    text = str(err.value)
    assert "Delete the entry" in text and "rerun preflight" in text
    assert KEY in text and PREFLIGHT in text
    assert "arn:" not in text and REAL + ":role" not in text


def test_decision_error_is_a_config_error() -> None:
    assert issubclass(ApiRoleDecisionError, ConfigError)


# --- context key parsing -------------------------------------------------------------------------

def _cfg(**ctx):
    return from_context(ctx, base_dir=BASE)


def test_flag_key_is_a_known_context_key() -> None:
    assert "manageApiGatewayAccountRole" in CONTEXT_KEYS


def test_flag_is_none_when_missing_or_empty() -> None:
    assert _cfg().manage_apigw_account_role is None
    assert _cfg(manageApiGatewayAccountRole="").manage_apigw_account_role is None


@pytest.mark.parametrize(("raw", "expected"), [
    ("true", True), ("false", False), ("TRUE", True), (" False ", False), (True, True), (False, False)])
def test_flag_parses_bools_and_true_false_strings(raw, expected) -> None:
    assert _cfg(manageApiGatewayAccountRole=raw).manage_apigw_account_role is expected


@pytest.mark.parametrize("raw", ["yes", "1", 1, 0, "on", ["true"]])
def test_flag_rejects_anything_else_naming_the_key(raw) -> None:
    with pytest.raises(ConfigError, match="'manageApiGatewayAccountRole'"):
        _cfg(manageApiGatewayAccountRole=raw)


# --- reading the cache from scope context --------------------------------------------------------

#: The default CloudFront mode needs us-east-1.
SCOPE_KEY = apigw_role_context_key(REAL, "us-east-1")

def test_manage_account_role_reads_the_cache_from_scope_context() -> None:
    cfg = _cfg(accountId=REAL, region="us-east-1")
    app = App(context={SCOPE_KEY: OWLBANK})
    assert manage_account_role(Stack(app, "S"), cfg) is True


def test_manage_account_role_flag_overrides_the_scope_cache() -> None:
    cfg = _cfg(accountId=REAL, region="us-east-1", manageApiGatewayAccountRole="false")
    app = App(context={SCOPE_KEY: OWLBANK})
    assert manage_account_role(Stack(app, "S"), cfg) is False


def test_manage_account_role_fails_for_a_real_account_with_no_decision() -> None:
    cfg = _cfg(accountId=REAL, region="us-east-1")
    with pytest.raises(ApiRoleDecisionError, match=SCOPE_KEY):
        manage_account_role(Stack(App(), "S"), cfg)
