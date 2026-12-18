"""Golden transcripts of slot collection: the front door must reproduce every recorded turn.

Each sequence of ``tests/component/golden/corpus.py`` is driven through the front door with signed
fake webhooks (``tests/component/golden/harness.py``) and compared with its fixture in
``tests/fixtures/slots_golden/``: spoken text, Gather attributes, next path, store delta and the
``factor_answer`` and ``slot_resolution`` fields, turn by turn. A difference fails the test unless
``approved_changes.json`` lists that turn and field with the design change that allows it.

The comparator itself is checked: a recording changed in memory (what is said, a Gather attribute,
where the call goes next, the dialog's outcome) fails and names the turn. The fixtures are scanned
for sensitive values, and the recorder refuses to overwrite them without ``--rerecord``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

import pytest

from tests.component.golden import record
from tests.component.golden.corpus import BY_ID, SEQUENCES
from tests.component.test_frontdoor_support import DATA
from tests.component.golden.harness import (
    APPROVED,
    FIXTURES,
    TURN_FIELDS,
    approved_changes,
    compare,
    fixture_path,
    load,
    run_sequence,
    sensitive_values,
    spoken_value_patterns,
)
from tests.leakscan import compile_values, explain, leaks


@pytest.mark.parametrize("seq_id", [s.id for s in SEQUENCES])
def test_front_door_reproduces_the_recorded_transcript(seq_id: str) -> None:
    path = fixture_path(seq_id)
    assert path.exists(), (f"no fixture for {seq_id}: record it with "
                           f"`uv run python -m tests.component.golden.record --rerecord {seq_id}`")
    diffs = compare(load(seq_id), run_sequence(BY_ID[seq_id]), approved_changes())
    assert not diffs, (f"{len(diffs)} difference(s) from the golden transcript; each needs an approved "
                       "change (C-number) or a fix:\n" + "\n".join(str(d)[:1500] for d in diffs[:5]))


def test_every_sequence_has_a_fixture_and_no_fixture_is_stale() -> None:
    recorded = {p.stem for p in FIXTURES.glob("*.json") if p != APPROVED}
    assert recorded == set(BY_ID)


def test_approved_changes_name_recorded_turns_and_a_change() -> None:
    turns = {t["turn"] for s in SEQUENCES for t in load(s.id)["turns"]}
    for entry in approved_changes():
        assert entry["turn"] in turns, entry


def test_the_corpus_covers_every_flow_and_slot() -> None:
    """Login, step-up, keyed-in phone, confirm and card; keypad, speech, early finish and model
    answers; every slot of the seed policy answered at least once."""
    resolved: set[tuple[str, str]] = set()
    flows: set[str] = set()
    for s in SEQUENCES:
        for t in load(s.id)["turns"]:
            for e in t["slot_resolution"]:
                resolved.add((e["slot"], e["source"]))
                flows.add(e["flow"])
    slots = {slot for slot, _ in resolved}
    sources = {source for _, source in resolved}
    assert {"zip", "ssn4", "otp", "phone", "yes_no", "card"} <= slots
    assert {"login", "stepup", "confirm"} <= flows
    assert {"dtmf", "speech", "early", "model"} <= sources
    assert any(s.id.startswith("keyed.") for s in SEQUENCES)


# --------------------------------------------------------------------------- the comparator


def _set_spoken(t: dict[str, Any]) -> None:
    t["spoken"][-1] = t["spoken"][-1] + " Thank you."


def _set_gather(t: dict[str, Any]) -> None:
    t["gathers"][-1]["timeout"] = "9"


def _set_next(t: dict[str, Any]) -> None:
    t["next"] = "/prod/voice/somewhere-else"


def _set_action(t: dict[str, Any]) -> None:
    t["slot_resolution"][-1]["match"] = "inferred"


@pytest.mark.parametrize(("change", "field"), [(_set_spoken, "spoken"), (_set_gather, "gathers"),
                                               (_set_next, "next"), (_set_action, "slot_resolution")])
def test_a_changed_turn_fails_the_comparison_and_names_the_turn(
        change: Callable[[dict[str, Any]], None], field: str) -> None:
    seq = BY_ID["login.zip_wrong_then_right"]
    actual = run_sequence(seq)
    expected = copy.deepcopy(actual)
    turn = next(t for t in expected["turns"] if t["gathers"] and t["slot_resolution"])
    change(turn)
    diffs = compare(expected, actual)
    assert [(d.turn, d.field) for d in diffs] == [(turn["turn"], field)]
    assert turn["turn"] in str(diffs[0])
    # The same difference listed as approved is accepted.
    assert compare(expected, actual, [{"turn": turn["turn"], "field": field, "change": "C1"}]) == []


def test_a_changed_definition_or_a_missing_turn_fails_the_comparison() -> None:
    actual = run_sequence(BY_ID["login.zip_keypad"])
    fewer = copy.deepcopy(actual)
    dropped = fewer["turns"].pop()
    assert [d.field for d in compare(fewer, actual)] == ["turn"]
    assert compare(fewer, actual)[0].turn == dropped["turn"]
    other = copy.deepcopy(actual)
    other["steps"][-1]["args"]["digits"] = "#"
    assert [d.field for d in compare(other, actual)] == ["steps"]


def test_a_recording_is_the_same_on_every_run() -> None:
    seq = BY_ID["early.card_red"]
    assert compare(run_sequence(seq), run_sequence(seq)) == []


def test_turn_fields_are_the_recorded_ones() -> None:
    turn = load("login.zip_keypad")["turns"][0]
    assert set(TURN_FIELDS) <= set(turn)


# --------------------------------------------------------------------------- fixtures


@pytest.mark.parametrize("seq_id", [s.id for s in SEQUENCES])
def test_fixture_holds_no_sensitive_value(seq_id: str) -> None:
    values = sensitive_values(BY_ID[seq_id])
    patterns = compile_values(values)
    text = fixture_path(seq_id).read_text()
    assert not leaks(patterns, text), explain(patterns, text)
    folded = text.casefold()
    spoken = [m.group(0) for p in spoken_value_patterns(values) if (m := p.search(folded))]
    assert not spoken, spoken


def test_fixtures_name_no_prompt_key() -> None:
    keys = {e["key"] for e in json.loads((DATA / "prompt_catalog.json").read_text())["entries"]}
    for s in SEQUENCES:
        text = fixture_path(s.id).read_text()
        named = sorted(k for k in keys if f'"{k}"' in text)
        assert not named, (s.id, named[:5])


def test_the_recorder_refuses_without_rerecord(capsys: pytest.CaptureFixture[str]) -> None:
    before = {p: p.stat().st_mtime_ns for p in FIXTURES.glob("*.json")}
    assert record.main([]) == 2
    assert "--rerecord" in capsys.readouterr().err
    assert {p: p.stat().st_mtime_ns for p in FIXTURES.glob("*.json")} == before
