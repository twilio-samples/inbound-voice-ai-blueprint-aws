"""The slot path micro-benchmark runs offline on the golden corpus and writes a summary without text.

The full run is on demand (``scripts/bench/slot_path_bench.py``); this smoke test runs it on ten
corpus inputs so a change that breaks the script, or its view of the corpus, shows up in the
default suite. Its timings are not asserted: a shared test machine says nothing about the budget.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("slot_path_bench", ROOT / "scripts" / "bench" / "slot_path_bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["slot_path_bench"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("slot_path_bench", None)


def test_the_corpus_gives_spoken_and_keyed_answers_in_both_languages(bench):
    inputs = bench.corpus_inputs()
    assert len(inputs) >= 10
    assert any(i.speech for i in inputs) and any(i.digits for i in inputs)
    assert {i.lang for i in inputs} == {"en-US", "es-US"}
    assert len(set(inputs)) == len(inputs)


def test_ten_inputs_are_timed_on_both_paths_and_written_without_text(bench, tmp_path, capsys):
    result = bench.main(["--limit", "10", "--repeat", "1", "--label", "smoke", "--out", str(tmp_path)])
    inputs = bench.corpus_inputs()[:10]
    slots = len(result["slots"])
    assert result["inputs"] == 10 and slots == 4
    assert result["parse"]["calls"] == 10 * slots
    assert result["partial"]["calls"] == sum(1 for i in inputs if i.speech) * slots
    for path in ("partial", "parse"):
        s = result[path]
        assert 0 < s["p50_us"] <= s["p95_us"] <= s["p99_us"] <= s["max_us"]
        assert isinstance(s["within_budget"], bool)
    (written,) = tmp_path.glob("slot_path-smoke-*.json")
    text = written.read_text(encoding="utf-8")
    assert json.loads(text)["parse"] == result["parse"]
    strings = list(_strings(json.loads(text)))
    assert sorted(strings) == sorted(["smoke", result["at"], *result["slots"]])
    assert json.loads(capsys.readouterr().out)["inputs"] == 10


def _strings(doc):
    """Every string value in a JSON document (numbers are timings and counts)."""
    if isinstance(doc, str):
        yield doc
    elif isinstance(doc, dict):
        for v in doc.values():
            yield from _strings(v)
    elif isinstance(doc, list):
        for v in doc:
            yield from _strings(v)


def test_bad_arguments_are_refused(bench):
    with pytest.raises(SystemExit):
        bench.main(["--repeat", "0", "--no-write"])
