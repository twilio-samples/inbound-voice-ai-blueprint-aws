"""Whether ``OwlBankApi`` manages the account's API Gateway CloudWatch logging role.

API Gateway has one CloudWatch role setting per account and Region (``AWS::ApiGateway::Account``).
A stack that creates it and later deletes it leaves every other REST API in the account unable to
write logs, and a stack that takes over a role someone else set up breaks their setup. So the CDK
app manages the role only on a deliberate decision:

* ``-c manageApiGatewayAccountRole=true|false`` wins, except that ``true`` is refused when
  preflight found a role that isn't OwlBank's (``other``), and ``false`` is refused when preflight
  found no working role (``none``), since the stages then can't log;
* otherwise the decision ``scripts/preflight.py`` cached in ``infra/cdk.context.json`` under
  ``owlbank:apigw-account-role:<account>:<region>`` as ``{"existing": ..., "manage": ...}``;
* otherwise, for the placeholder account, ``False`` (it can't be deployed, so offline synth needs
  no cache);
* otherwise synth fails. Defaulting to ``False`` in a real account would drop the resources from
  an existing deployment's template before their ``Retain`` policy is deployed, and CloudFormation
  would then delete the role under its old ``Delete`` policy.

A malformed cache entry fails synth even when the flag is given, so a bad file never goes unseen.
Every error names the context key, the preflight command and the flag, and never a role ARN (it
carries an account ID and adds nothing). Nothing here calls AWS.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast, get_args

from constructs import Construct

from .config import FAKE_ACCOUNT, ConfigError, InfraConfig

#: Context key prefix of the cached decision (one key per account and Region).
APIGW_ROLE_CONTEXT_PREFIX = "owlbank:apigw-account-role"
#: CloudFormation names the role ``<stack>-<logicalId>-<suffix>``; the stack name has no stage in it.
OWLBANK_ROLE_PREFIX = "OwlBankApi-ApiCloudWatchRole"
FLAG_KEY = "manageApiGatewayAccountRole"
FLAG_HINT = f"-c {FLAG_KEY}=true|false"

Existing = Literal["none", "owlbank", "other"]
EXISTING_VALUES: tuple[Existing, ...] = get_args(Existing)
_CACHE_FIELDS = frozenset({"existing", "manage"})


class ApiRoleDecisionError(ConfigError):
    """Synth can't decide whether to manage the logging role; the message says what to run or set."""


def apigw_role_context_key(account: str, region: str) -> str:
    """``owlbank:apigw-account-role:<account>:<region>``."""
    return f"{APIGW_ROLE_CONTEXT_PREFIX}:{account}:{region}"


def preflight_command(region: str) -> str:
    """The preflight command that writes the cache entry for ``region``."""
    return (f"uv run python scripts/preflight.py --profile <profile> --stage <stage> "
            f"--region {region or '<region>'}  (run from infra/; its --region must match cdk.json)")


def classify(role_arn: str | None, role_exists: bool | None) -> Existing:
    """Classify the account's ``cloudwatchRoleArn``. ``role_exists`` is ``None`` when unknown.

    No ARN, or an ARN whose role no longer exists, is ``none``. A role whose name (after the last
    ``/``, so a path doesn't matter) starts with :data:`OWLBANK_ROLE_PREFIX` is ``owlbank``. Any
    other role is ``other``, also when its existence is unknown: synth must not take it over.
    """
    if not role_arn or role_exists is False:
        return "none"
    name = role_arn.rsplit("/", 1)[-1]
    return "owlbank" if name.startswith(OWLBANK_ROLE_PREFIX) else "other"


def decide(existing: Existing) -> bool:
    """Manage the role when there is none or when it is OwlBank's own."""
    return existing in ("none", "owlbank")


def _region_of(context_key: str) -> str:
    return context_key.rsplit(":", 1)[-1] if context_key.count(":") >= 3 else ""


def _parse_cached(cached: Any, *, context_key: str) -> Existing | None:
    """The cached ``existing``, ``None`` for no entry; a malformed entry raises.

    ``manage`` must equal ``decide(existing)``: a hand-edited ``{"existing": "other", "manage":
    true}`` would otherwise take over a foreign role. The value itself is never echoed, since a
    hand-edited entry could hold an ARN.
    """
    if cached is None:
        return None
    existing = cached.get("existing") if isinstance(cached, Mapping) else None
    valid = (isinstance(cached, Mapping) and set(cached) == _CACHE_FIELDS
             and existing in EXISTING_VALUES and isinstance(cached.get("manage"), bool)
             and cached["manage"] == decide(existing))
    if not valid:
        raise ApiRoleDecisionError(
            f"the CDK context value {context_key} is not a valid API Gateway logging role decision "
            f"(expected {{\"existing\": \"none\"|\"owlbank\"|\"other\", \"manage\": true|false}}, with "
            f"manage true exactly for none and owlbank). Delete the entry from infra/cdk.context.json "
            f"or rerun preflight to rewrite it: {preflight_command(_region_of(context_key))}")
    return cast(Existing, existing)


def resolve(flag: bool | None, cached: Mapping[str, Any] | None, *, account: str,
            context_key: str) -> bool:
    """The decision, in order: malformed cache -> error; ``flag=True`` with a cached ``other`` ->
    error; ``flag=False`` with a cached ``none`` -> error; the flag; the cached ``manage``; ``False`` for the placeholder account; else error."""
    existing = _parse_cached(cached, context_key=context_key)
    region = _region_of(context_key)
    if flag is True and existing == "other":
        raise ApiRoleDecisionError(
            f"{FLAG_KEY}=true, but preflight found that the account's API Gateway logging role is "
            f"not OwlBank's (classification 'other' in {context_key}). OwlBankApi won't take over a "
            f"role it didn't create. Leave the role alone with -c {FLAG_KEY}=false, or, to replace "
            f"it on purpose, delete that entry from infra/cdk.context.json (rerunning preflight, "
            f"{preflight_command(region)}, writes it again).")
    if flag is False and existing == "none":
        # Both stages log (access logs and ERROR execution logs), which API Gateway refuses to set
        # up while the account names no working role: the deploy would fail and roll back.
        raise ApiRoleDecisionError(
            f"{FLAG_KEY}=false, but preflight found no working API Gateway logging role in the "
            f"account (classification 'none' in {context_key}). If OwlBankApi has been deployed since "
            f"that preflight run, the entry is stale: rerun preflight, {preflight_command(region)}. "
            f"Otherwise the Api and admin stages log, and API Gateway rejects them until a role is "
            f"set: let OwlBankApi manage it with -c {FLAG_KEY}=true (or leave the flag out), or set "
            f"a role in the account first and rerun preflight.")
    if flag is not None:
        return flag
    if existing is not None:
        return decide(existing)
    if account == FAKE_ACCOUNT:
        return False
    raise ApiRoleDecisionError(
        f"no decision on whether OwlBankApi manages the account's API Gateway logging role: neither "
        f"{FLAG_KEY} nor the cached context value {context_key} is set. Run preflight to cache it: "
        f"{preflight_command(region)}, or pass {FLAG_HINT}.")


def manage_account_role(scope: Construct, cfg: InfraConfig) -> bool:
    """:func:`resolve` with the cached entry read from ``scope``'s context."""
    key = apigw_role_context_key(cfg.account, cfg.region)
    return resolve(cfg.manage_apigw_account_role, scope.node.try_get_context(key),
                   account=cfg.account, context_key=key)
