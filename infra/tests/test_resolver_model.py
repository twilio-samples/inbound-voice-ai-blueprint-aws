"""The resolver model a deploy uses against the model the resolver validation record covers.

The infra default must be the record's ``default_model_id`` (the model the suite measured), and
preflight warns, never fails, when ``-c resolverModelId`` overrides it or the record can't be read.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from owlbank_infra.config import InfraConfig

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preflight.py"
_spec = importlib.util.spec_from_file_location("preflight_resolver_model", SCRIPT)
assert _spec is not None and _spec.loader is not None
preflight = importlib.util.module_from_spec(_spec)
sys.modules["preflight_resolver_model"] = preflight
_spec.loader.exec_module(preflight)

RECORDED = json.loads((DATA / "resolver_validation.json").read_text(encoding="utf-8"))["parts"]["default_model_id"]


def test_the_infra_default_resolver_model_is_the_one_the_record_covers() -> None:
    assert InfraConfig.resolver_model_id == RECORDED


def test_preflight_keeps_the_infra_default_resolver_model() -> None:
    assert InfraConfig.resolver_model_id == preflight.DEFAULT_RESOLVER_MODEL_ID


def test_preflight_is_ok_for_the_default_or_no_override() -> None:
    for model in (None, RECORDED):
        r = preflight.check_resolver_model(model, DATA)
        assert r.ok and not r.warn, r
        assert RECORDED in r.detail


def test_preflight_names_where_the_checked_model_came_from() -> None:
    assert "infra default" in preflight.check_resolver_model(None, DATA).detail
    assert "--resolver-model-id" in preflight.check_resolver_model(RECORDED, DATA).detail
    assert "infra default" not in preflight.check_resolver_model(RECORDED, DATA).detail


def test_preflight_warns_when_the_model_overrides_the_default() -> None:
    r = preflight.check_resolver_model("us.example.other-model", DATA)
    assert r.ok and r.warn
    assert "us.example.other-model" in r.detail and RECORDED in r.detail
    assert "--resolver-model-id" in r.detail


def test_preflight_checks_the_infra_default_not_the_record_when_no_model_is_given(
        tmp_path: Path) -> None:
    doc = json.loads((DATA / "resolver_validation.json").read_text(encoding="utf-8"))
    doc["parts"]["default_model_id"] = "us.example.recorded-model"
    (tmp_path / "resolver_validation.json").write_text(json.dumps(doc), encoding="utf-8")
    r = preflight.check_resolver_model(None, tmp_path)
    assert r.warn and r.detail.startswith(preflight.DEFAULT_RESOLVER_MODEL_ID)


def test_preflight_warns_when_the_record_cannot_be_read(tmp_path: Path) -> None:
    r = preflight.check_resolver_model(RECORDED, tmp_path)
    assert r.ok and r.warn
    (tmp_path / "resolver_validation.json").write_text("{}", encoding="utf-8")
    r = preflight.check_resolver_model(RECORDED, tmp_path)
    assert r.ok and r.warn and "KeyError" in r.detail

