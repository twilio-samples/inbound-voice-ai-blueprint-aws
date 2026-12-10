"""The resolver validation record (``data/resolver_validation.json``) and the seed gate on it.

The committed record must name exactly the current parts: the system text and tool spec of each
mode, the default model, the language notes, the type examples and the slot hints and examples.
One changed character in any of them makes the record stale here, offline. A record is confirmed
only by a passing full suite run on the same contract, per mode it sent; until that run, the
confirmation test is an expected failure. Catalog texts are hashed as the catalog serves them.
Seed refuses stale notes, examples and hints, and a record that doesn't confirm every mode the
policy can use, except with ``--allow-unvalidated-prompt`` at stage dev. No Bedrock or AWS.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from owlbank.slots import resolver_validation as v
from owlbank.slots.resolver import DEFAULT_MODEL_ID, system_text
from owlbank.slots.types.digits import Digits
from scripts import seed

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CATALOG, POLICY, CASES = v.load_data(DATA)
pytestmark = pytest.mark.resolver_gate

RECORD = v.load(DATA / "resolver_validation.json")
REQUIRED = v.required_modes(POLICY)


def _parts() -> dict[str, Any]:
    return v.contract_parts(CATALOG, POLICY)


@pytest.fixture
def fresh_system_text() -> Iterator[None]:
    system_text.cache_clear()
    yield
    system_text.cache_clear()


def _edit_entry(catalog: dict[str, Any], key: str, lang: str) -> dict[str, Any]:
    out = copy.deepcopy(catalog)
    (entry,) = [e for e in out["entries"] if e["key"] == key and e["lang"] == lang]
    entry["text"] = entry["text"].replace("e", "E", 1)
    return out


# --------------------------------------------------------------------- the committed record


def test_the_committed_record_matches_the_code_and_the_seed_data() -> None:
    st = v.status(RECORD, _parts())
    assert st.stale == (), (
        f"data/resolver_validation.json is stale for {list(st.stale)}: a resolver prompt, example, "
        "note or hint changed. Run scripts/resolver_suite.py (a full passing run rewrites the record) "
        "and commit the record")


def test_the_record_covers_every_language_and_type_example_in_the_catalog() -> None:
    parts = RECORD["parts"]
    langs = {e["lang"] for e in CATALOG["entries"] if e["key"] == "resolver.language_notes"}
    assert set(parts["language_notes"]) == langs == {"en-US", "es-US"}
    from owlbank.slots.types.registry import REGISTRY
    assert set(parts["type_examples"]) == set(REGISTRY)
    assert all(set(by_lang) == langs for by_lang in parts["type_examples"].values())
    assert parts["default_model_id"] == DEFAULT_MODEL_ID


@pytest.mark.xfail(not v.status(RECORD, v.contract_parts(CATALOG, POLICY)).confirmed_for(REQUIRED),
                   strict=True, reason="no passing full resolver_suite.py run has confirmed this contract yet")
def test_a_passing_run_confirmed_exactly_the_current_contract() -> None:
    st = v.status(RECORD, _parts())
    assert st.confirmed_for(REQUIRED) and not st.pending
    assert all(RECORD["validated"][m]["model_id"] == DEFAULT_MODEL_ID for m in REQUIRED)


# ------------------------------------------------------------------- one character is stale


def test_one_changed_character_of_a_type_guidance_makes_the_system_text_stale(
        monkeypatch: pytest.MonkeyPatch, fresh_system_text: None) -> None:
    original = Digits.guidance
    monkeypatch.setattr(Digits, "guidance", lambda self: original(self).replace("groups", "Groups", 1))
    st = v.status(RECORD, _parts())
    assert set(st.stale) == {"system_text.assisted", "system_text.generative"}
    assert st.confirmed_modes == ()


@pytest.mark.parametrize(("key", "lang", "stale"), [
    ("resolver.language_notes", "es-US", "language_notes.es-US"),
    ("resolver.examples.phone", "en-US", "type_examples.phone.en-US"),
    ("resolver.examples.date", "es-US", "type_examples.date.es-US"),
])
def test_one_changed_character_of_a_catalog_text_makes_only_its_part_stale(key, lang, stale) -> None:
    parts = v.contract_parts(_edit_entry(CATALOG, key, lang), POLICY)
    assert v.status(RECORD, parts).stale == (stale,)


def test_a_slot_hint_added_or_changed_makes_that_slot_stale() -> None:
    policy = copy.deepcopy(POLICY)
    policy["slots"]["zip"]["resolverHint"] = {"en-US": "a US postal code"}
    added = v.contract_parts(CATALOG, policy)
    assert v.status(RECORD, added).stale == ("slots.zip",)
    record = v.build(added, cases_sha256="c", validated=None)
    policy["slots"]["zip"]["resolverHint"] = {"en-US": "a US postal codE"}
    assert v.status(record, v.contract_parts(CATALOG, policy)).stale == ("slots.zip",)


def _with_entry(catalog: dict[str, Any], key: str, lang: str, **fields: Any) -> dict[str, Any]:
    out = copy.deepcopy(catalog)
    (entry,) = [e for e in out["entries"] if e["key"] == key and e["lang"] == lang]
    out["entries"].append({**entry, **fields})
    return out


@pytest.mark.parametrize("fields", [{"status": "draft", "version": 99},
                                    {"status": "approved", "version": 99},
                                    {"version": 0}])
def test_an_entry_the_catalog_does_not_serve_leaves_the_hash_alone(fields) -> None:
    # A draft, an approved-but-unpublished or an older published version of the notes or examples
    # isn't what the resolver reads, so it changes no part.
    for key, lang in (("resolver.language_notes", "en-US"), ("resolver.examples.digits", "es-US")):
        catalog = _with_entry(CATALOG, key, lang, text="something else entirely", **fields)
        assert v.contract_parts(catalog, POLICY) == _parts()


@pytest.mark.parametrize(("key", "lang", "part"), [
    ("resolver.language_notes", "en-US", "language_notes.en-US"),
    ("resolver.examples.digits", "es-US", "type_examples.digits.es-US"),
])
def test_a_newer_published_version_changes_the_served_part(key, lang, part) -> None:
    catalog = _with_entry(CATALOG, key, lang, text="[]", status="published", version=2)
    assert v.status(RECORD, v.contract_parts(catalog, POLICY)).stale == (part,)


def test_a_case_edit_does_not_make_the_record_stale() -> None:
    record = v.build(_parts(), cases_sha256="another cases file", validated=None)
    assert v.status(record, _parts()).stale == ()


# ----------------------------------------------------------------------- the record's schema


def _summary() -> dict[str, Any]:
    return {"model_id": DEFAULT_MODEL_ID}


def test_build_and_parse_round_trip_and_the_confirmation_names_the_parts() -> None:
    record = v.build(_parts(), cases_sha256="c", validated={m: _summary() for m in v.MODES})
    assert v.parse(json.loads(v.dumps(record))) == record
    for m in v.MODES:
        assert record["validated"][m]["contract_sha256"] == v.mode_hash(_parts(), m)
    assert v.status(record, _parts()).confirmed_for(v.MODES)


def test_a_mode_confirmation_covers_only_that_modes_texts() -> None:
    record = v.build(_parts(), cases_sha256="c", validated={"assisted": _summary()})
    st = v.status(record, _parts())
    assert st.confirmed_modes == ("assisted",)
    assert st.confirmed_for(("assisted",)) and not st.confirmed_for(v.MODES)
    # Another mode's text changing leaves the assisted confirmation; its own text changing ends it.
    other = {**_parts(), "system_text": {**_parts()["system_text"], "generative": "0" * 64}}
    assert v.status(record, other).confirmed_modes == ("assisted",)
    own = {**_parts(), "system_text": {**_parts()["system_text"], "assisted": "0" * 64}}
    assert v.status(record, own).confirmed_modes == ()
    shared = {**_parts(), "default_model_id": "us.example.other"}
    assert v.status(record, shared).confirmed_modes == ()


def test_confirm_sets_the_sent_modes_and_keeps_only_a_current_earlier_confirmation() -> None:
    first = v.confirm(None, _parts(), cases_sha256="c", modes=("generative",), summary={"run": 1})
    both = v.confirm(first, _parts(), cases_sha256="c", modes=("assisted",), summary={"run": 2})
    assert v.status(both, _parts()).confirmed_for(v.MODES)
    assert both["validated"]["generative"]["run"] == 1 and both["validated"]["assisted"]["run"] == 2
    changed = {**_parts(), "system_text": {**_parts()["system_text"], "generative": "0" * 64}}
    again = v.confirm(both, changed, cases_sha256="c", modes=("assisted",), summary={"run": 3})
    assert set(again["validated"]) == {"assisted"}
    with pytest.raises(v.RecordError):
        v.confirm(None, _parts(), cases_sha256="c", modes=(), summary={})


def test_required_modes_add_generative_only_when_the_policy_enables_it() -> None:
    assert v.required_modes(POLICY) == ("assisted",)
    policy = copy.deepcopy(POLICY)
    policy["slot_resolution"]["generative_enabled"] = True
    assert v.required_modes(policy) == v.MODES


def test_parse_refuses_a_confirmation_of_an_unknown_mode() -> None:
    doc = json.loads(v.dumps(v.build(_parts(), cases_sha256="c", validated={"assisted": _summary()})))
    doc["validated"]["other"] = doc["validated"]["assisted"]
    with pytest.raises(v.RecordError, match="validated"):
        v.parse(doc)
    with pytest.raises(v.RecordError, match="unknown mode"):
        v.build(_parts(), cases_sha256="c", validated={"other": _summary()})


def test_parse_refuses_parts_edited_without_their_hash() -> None:
    doc = json.loads(v.dumps(RECORD))
    doc["parts"]["default_model_id"] = "us.example.other"
    with pytest.raises(v.RecordError, match="contract_sha256"):
        v.parse(doc)


def test_a_confirmation_for_another_contract_is_not_confirmed() -> None:
    record = v.build(_parts(), cases_sha256="c", validated={"assisted": _summary()})
    record["validated"]["assisted"]["contract_sha256"] = "0" * 64
    st = v.status(record, _parts())
    assert st.stale == () and st.confirmed_modes == () and not st.pending


def test_dumps_is_deterministic_and_the_committed_file_is_its_output() -> None:
    assert (DATA / "resolver_validation.json").read_text(encoding="utf-8") == v.dumps(RECORD)


# ----------------------------------------------------------------------------- the seed gate


def _data_dir(tmp_path: Path, record: dict[str, Any] = RECORD) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "resolver_validation.json").write_text(v.dumps(record), encoding="utf-8")
    return d


def _confirmed(modes: tuple[str, ...] = v.MODES, policy: dict[str, Any] = POLICY) -> dict[str, Any]:
    return v.build(v.contract_parts(CATALOG, policy), cases_sha256="c",
                   validated={m: _summary() for m in modes})


def test_seed_refuses_a_stale_example_at_every_stage_but_dev_with_the_flag(tmp_path: Path) -> None:
    catalog = _edit_entry(CATALOG, "resolver.examples.phone", "en-US")
    d = _data_dir(tmp_path, _confirmed())
    for stage, allow in (("prod", False), ("prod", True), ("test", True), ("dev", False)):
        with pytest.raises(seed.ScriptError, match="type_examples.phone.en-US"):
            seed.check_resolver_gate(catalog, POLICY, d, stage=stage, allow_unvalidated=allow)
    gate = seed.check_resolver_gate(catalog, POLICY, d, stage="dev", allow_unvalidated=True)
    assert gate.unvalidated == ["type_examples.phone.en-US"]
    assert "WITHOUT a current validation record" in seed.render_resolver_report(gate)


def test_seed_refuses_a_stale_slot_hint(tmp_path: Path) -> None:
    policy = copy.deepcopy(POLICY)
    policy["slots"]["zip"]["resolverHint"] = {"en-US": "a US postal code"}
    with pytest.raises(seed.ScriptError, match="slots.zip"):
        seed.check_resolver_gate(CATALOG, policy, _data_dir(tmp_path, _confirmed()), stage="prod",
                                 allow_unvalidated=False)


def test_seed_passes_a_record_confirmed_for_the_current_contract(tmp_path: Path) -> None:
    gate = seed.check_resolver_gate(CATALOG, POLICY, _data_dir(tmp_path, _confirmed(("assisted",))),
                                    stage="prod", allow_unvalidated=False)
    assert gate.unvalidated == [] and gate.unconfirmed == []
    assert "WITHOUT" not in seed.render_resolver_report(gate)


def test_seed_refuses_an_unconfirmed_record_at_every_stage_but_dev_with_the_flag(tmp_path: Path) -> None:
    pending = v.build(_parts(), cases_sha256="c", validated=None)
    d = _data_dir(tmp_path, pending)
    for stage, allow in (("prod", False), ("prod", True), ("test", False), ("test", True), ("dev", False)):
        with pytest.raises(seed.ScriptError, match="isn't confirmed .* assisted"):
            seed.check_resolver_gate(CATALOG, POLICY, d, stage=stage, allow_unvalidated=allow)
    gate = seed.check_resolver_gate(CATALOG, POLICY, d, stage="dev", allow_unvalidated=True)
    assert gate.unvalidated == [] and gate.unconfirmed == ["assisted"]
    assert "WITHOUT a passing scripts/resolver_suite.py run" in seed.render_resolver_report(gate)


def test_seed_refuses_a_confirmation_for_another_contract(tmp_path: Path) -> None:
    record = _confirmed()
    for m in v.MODES:
        record["validated"][m]["contract_sha256"] = "0" * 64
    with pytest.raises(seed.ScriptError, match="isn't confirmed"):
        seed.check_resolver_gate(CATALOG, POLICY, _data_dir(tmp_path, record), stage="prod",
                                 allow_unvalidated=False)


def test_seed_with_generative_enabled_needs_the_generative_mode_confirmed(tmp_path: Path) -> None:
    policy = copy.deepcopy(POLICY)
    policy["slot_resolution"]["generative_enabled"] = True
    d = _data_dir(tmp_path, _confirmed(("assisted",), policy))
    with pytest.raises(seed.ScriptError, match="isn't confirmed .* generative"):
        seed.check_resolver_gate(CATALOG, policy, d, stage="prod", allow_unvalidated=False)
    seed.check_resolver_gate(CATALOG, POLICY, d, stage="prod", allow_unvalidated=False)


def test_seed_refuses_a_missing_record_for_seeded_parts(tmp_path: Path) -> None:
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(seed.ScriptError, match="language_notes"):
        seed.check_resolver_gate(CATALOG, POLICY, d, stage="prod", allow_unvalidated=False)


def test_a_stale_system_text_is_refused_as_unconfirmed_not_as_a_stale_seeded_part(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_system_text: None) -> None:
    # Seed writes tables, not code, so a changed system text names no seeded part; it does end the
    # confirmation, since no run has measured the text the resolver would now send.
    d = _data_dir(tmp_path, _confirmed())
    original = Digits.guidance
    monkeypatch.setattr(Digits, "guidance", lambda self: original(self) + " ")
    system_text.cache_clear()
    with pytest.raises(seed.ScriptError, match="isn't confirmed"):
        seed.check_resolver_gate(CATALOG, POLICY, d, stage="prod", allow_unvalidated=False)
    gate = seed.check_resolver_gate(CATALOG, POLICY, d, stage="dev", allow_unvalidated=True)
    assert gate.unvalidated == [] and gate.unconfirmed == ["assisted"]


def test_seed_refuses_a_catalog_example_its_type_refuses() -> None:
    catalog = copy.deepcopy(CATALOG)
    (entry,) = [e for e in catalog["entries"]
                if e["key"] == "resolver.examples.digits" and e["lang"] == "en-US"]
    entry["text"] = json.dumps([{"said": "three seven one nine", "answer": "9999"}])
    with pytest.raises(seed.ScriptError, match=r"resolver.examples.digits\[0\] \(en-US\)"):
        seed.check_resolver_texts(catalog, POLICY)
    seed.check_resolver_texts(CATALOG, POLICY)


def test_seed_refuses_a_choice_example_that_names_no_policy_option() -> None:
    catalog = copy.deepcopy(CATALOG)
    (entry,) = [e for e in catalog["entries"]
                if e["key"] == "resolver.examples.choice" and e["lang"] == "es-US"]
    entry["text"] = json.dumps([{"said": "la azul", "answer": "blue"}])
    with pytest.raises(seed.ScriptError, match=r"resolver.examples.choice\[0\] \(es-US\)"):
        seed.check_resolver_texts(catalog, POLICY)


def test_seed_main_refuses_the_committed_data_at_prod_while_the_record_is_unconfirmed(
        capsys: pytest.CaptureFixture[str]) -> None:
    confirmed = v.status(RECORD, _parts()).confirmed_for(REQUIRED)
    rc = seed.main(["--stage", "prod", "--data-dir", str(DATA)])
    assert rc == (0 if confirmed else 2)
    if not confirmed:
        assert "isn't confirmed" in capsys.readouterr().err
        assert seed.main(["--stage", "dev", "--data-dir", str(DATA), "--allow-unvalidated-prompt"]) == 0
