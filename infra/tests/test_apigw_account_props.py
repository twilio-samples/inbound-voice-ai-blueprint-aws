"""Properties of the API Gateway logging role decision (``owlbank_infra.apigw_account``).

* A cached ``other`` never gives ``true``, whatever the flag.
* A cached ``none`` never gives ``false``, whatever the flag: the stages need a role to log.
* A real account with no flag and no cache always raises: synth never picks a default there.
* ``decide(classify(arn, exists))`` is true exactly for ``none`` and ``owlbank``.
* A malformed cache entry always raises, even with a flag.

Pure inputs only, offline; the synthesized templates are checked elsewhere.
"""

from __future__ import annotations

import string

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank_infra.apigw_account import (
    EXISTING_VALUES,
    OWLBANK_ROLE_PREFIX,
    ApiRoleDecisionError,
    apigw_role_context_key,
    classify,
    decide,
    resolve,
)
from owlbank_infra.config import FAKE_ACCOUNT

FLAG = st.sampled_from([None, True, False])
REAL_ACCOUNT = st.from_regex(r"\A[0-9]{12}\Z").filter(lambda a: a != FAKE_ACCOUNT)
ACCOUNT = st.one_of(st.just(FAKE_ACCOUNT), REAL_ACCOUNT)
REGION = st.sampled_from(["us-east-1", "us-west-2", "eu-west-1", "ap-northeast-1"])
VALID_CACHE = st.sampled_from(EXISTING_VALUES).map(lambda e: {"existing": e, "manage": decide(e)})
_JUNK = st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=8))
MALFORMED_CACHE = st.one_of(
    st.text(max_size=10), st.integers(), st.booleans(), st.lists(st.integers(), max_size=3),
    st.dictionaries(st.text(max_size=8), _JUNK, max_size=4),
    st.builds(lambda e, m: {"existing": e, "manage": m}, _JUNK, _JUNK),
    st.sampled_from(EXISTING_VALUES).map(lambda e: {"existing": e, "manage": not decide(e)}),
    st.tuples(VALID_CACHE, st.text(min_size=1, max_size=8).filter(lambda k: k not in ("existing", "manage")),
              _JUNK).map(lambda t: {**t[0], t[1]: t[2]}),
).filter(lambda c: not (isinstance(c, dict) and set(c) == {"existing", "manage"}
                        and c.get("existing") in EXISTING_VALUES and isinstance(c.get("manage"), bool)
                        and c["manage"] == decide(c["existing"])))
CACHE = st.one_of(st.none(), VALID_CACHE)

_NAME_CHARS = string.ascii_letters + string.digits + "+=,.@_-"
ROLE_NAME = st.text(alphabet=_NAME_CHARS, min_size=1, max_size=40)
PATH = st.lists(st.text(alphabet=_NAME_CHARS, min_size=1, max_size=10), max_size=3).map(
    lambda parts: "/" + "".join(p + "/" for p in parts))


def _arn(account: str, path: str, name: str) -> str:
    return f"arn:aws:iam::{account}:role{path}{name}"


OWLBANK_NAME = ROLE_NAME.map(lambda suffix: OWLBANK_ROLE_PREFIX + suffix)
FOREIGN_NAME = ROLE_NAME.filter(lambda n: not n.startswith(OWLBANK_ROLE_PREFIX))


@settings(max_examples=300)
@given(FLAG, ACCOUNT, REGION)
def test_cached_other_never_resolves_to_true(flag, account, region) -> None:
    key = apigw_role_context_key(account, region)
    cached = {"existing": "other", "manage": False}
    try:
        assert resolve(flag, cached, account=account, context_key=key) is not True
    except ApiRoleDecisionError:
        assert flag is True


@settings(max_examples=300)
@given(FLAG, ACCOUNT, REGION)
def test_cached_none_never_resolves_to_false(flag, account, region) -> None:
    key = apigw_role_context_key(account, region)
    cached = {"existing": "none", "manage": True}
    try:
        assert resolve(flag, cached, account=account, context_key=key) is True
    except ApiRoleDecisionError:
        assert flag is False


@settings(max_examples=300)
@given(REAL_ACCOUNT, REGION)
def test_real_account_with_no_flag_and_no_cache_raises(account, region) -> None:
    key = apigw_role_context_key(account, region)
    with pytest.raises(ApiRoleDecisionError):
        resolve(None, None, account=account, context_key=key)


@settings(max_examples=300)
@given(FLAG, CACHE, ACCOUNT, REGION)
def test_resolve_returns_a_bool_or_raises_only_for_a_missing_or_refused_decision(
        flag, cached, account, region) -> None:
    key = apigw_role_context_key(account, region)
    missing = flag is None and cached is None and account != FAKE_ACCOUNT
    refused = cached is not None and ((flag is True and cached["existing"] == "other")
                                      or (flag is False and cached["existing"] == "none"))
    if missing or refused:
        with pytest.raises(ApiRoleDecisionError):
            resolve(flag, cached, account=account, context_key=key)
    else:
        result = resolve(flag, cached, account=account, context_key=key)
        assert isinstance(result, bool)
        assert result is not True or cached is None or cached["existing"] != "other"


@settings(max_examples=300)
@given(FLAG, MALFORMED_CACHE, ACCOUNT, REGION)
def test_malformed_cache_entry_always_raises(flag, cached, account, region) -> None:
    key = apigw_role_context_key(account, region)
    with pytest.raises(ApiRoleDecisionError, match="Delete the entry"):
        resolve(flag, cached, account=account, context_key=key)


@settings(max_examples=300)
@given(REAL_ACCOUNT, PATH, st.one_of(OWLBANK_NAME, FOREIGN_NAME), st.sampled_from([None, True, False]))
def test_decide_of_classify_is_true_exactly_for_none_and_owlbank(account, path, name, exists) -> None:
    arn = _arn(account, path, name)
    existing = classify(arn, exists)
    assert existing in EXISTING_VALUES
    assert decide(existing) is (existing in ("none", "owlbank"))
    if exists is False:
        assert existing == "none"
    elif name.startswith(OWLBANK_ROLE_PREFIX):
        assert existing == "owlbank"
    else:
        assert existing == "other"
        assert decide(existing) is False


@given(st.sampled_from(["", None]), st.sampled_from([None, True, False]))
def test_no_role_arn_classifies_as_none(arn, exists) -> None:
    assert classify(arn, exists) == "none"
    assert decide(classify(arn, exists)) is True
