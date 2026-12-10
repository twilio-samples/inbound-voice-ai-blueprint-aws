"""``slotDebug``: debug content in the front door's ``slot_trace`` lines, dev only.

``-c slotDebug=true`` sets ``OWLBANK_SLOT_DEBUG=1`` (and ``OWLBANK_STAGE``, which the front door
checks) on the front door and on no other function. At any stage but ``dev`` it fails synth, since the
front door would then log the caller's words unredacted. Absent or ``false``, neither variable is
added and the template is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import FAKE_CERT, _synth
from test_slot_mode_ceiling import _fn_env

from owlbank_infra.app_builder import build_app
from owlbank_infra.config import ConfigError, from_context

BASE = Path(__file__).resolve().parents[1]
PROD = {"stage": "prod", "domainName": "owlbank.example.com", "certificateArn": FAKE_CERT}


def _functions(synth) -> dict[str, dict]:
    """Every Lambda function's environment variables, by logical ID, across all stacks."""
    out: dict[str, dict] = {}
    for stack, tpl in synth.templates.items():
        for lid, r in tpl["Resources"].items():
            if r["Type"] == "AWS::Lambda::Function":
                out[f"{stack}/{lid}"] = r["Properties"].get("Environment", {}).get("Variables", {})
    return out


def test_off_by_default():
    assert from_context({}, base_dir=BASE).slot_debug is False


@pytest.mark.parametrize("raw", [True, "true", "TRUE"])
def test_true_at_dev(raw):
    assert from_context({"stage": "dev", "slotDebug": raw}, base_dir=BASE).slot_debug is True


@pytest.mark.parametrize("raw", [False, "false", ""])
def test_false_or_blank_is_off(raw):
    assert from_context({"slotDebug": raw}, base_dir=BASE).slot_debug is False


@pytest.mark.parametrize("context", [{"stage": "test"}, PROD], ids=["test", "prod"])
def test_refused_outside_dev(context):
    with pytest.raises(ConfigError, match="slotDebug"):
        from_context({**context, "slotDebug": "true"}, base_dir=BASE)


def test_prod_synth_fails_with_it(tmp_path):
    with pytest.raises(ConfigError, match="slotDebug"):
        build_app({**PROD, "slotDebug": "true"}, outdir=str(tmp_path))


def test_false_at_prod_is_accepted():
    assert from_context({**PROD, "slotDebug": "false"}, base_dir=BASE).slot_debug is False


def test_a_bogus_value_is_refused():
    with pytest.raises(ConfigError, match="slotDebug"):
        from_context({"slotDebug": "yes"}, base_dir=BASE)


@pytest.fixture(scope="module")
def debug_synth(tmp_path_factory):
    return _synth(tmp_path_factory, "slot-debug-dev", {"stage": "dev", "slotDebug": "true"})


def test_dev_sets_the_variable_on_the_front_door(debug_synth):
    env = _fn_env(debug_synth, "OwlBankCompute", "FrontdoorFn")
    assert env["OWLBANK_SLOT_DEBUG"] == "1"
    assert env["OWLBANK_STAGE"] == "dev"


def test_dev_sets_it_on_no_other_function(debug_synth):
    holders = [name for name, env in _functions(debug_synth).items() if "OWLBANK_SLOT_DEBUG" in env]
    assert len(holders) == 1 and holders[0].startswith("OwlBankCompute/FrontdoorFn"), holders


def test_absent_sets_neither_variable(synth_default):
    env = _fn_env(synth_default, "OwlBankCompute", "FrontdoorFn")
    assert "OWLBANK_SLOT_DEBUG" not in env
    assert "OWLBANK_STAGE" not in env  # call observability is off by default too
    assert not [n for n, e in _functions(synth_default).items() if "OWLBANK_SLOT_DEBUG" in e]
