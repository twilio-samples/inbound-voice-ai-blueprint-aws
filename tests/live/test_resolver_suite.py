"""The live resolver suite on Bedrock (on demand; ``-m resolver_suite``).

Skipped by the default ``pytest`` run (``addopts`` in ``pyproject.toml``). It runs
``scripts/resolver_suite.py`` over every shared resolver case with the default repeats and fails
unless every gate passes. Results go to ``tmp_path``; writing the baseline is the script's job,
reviewed in a PR. The suite's cost confirmation is the environment variable, so the run is
confirmed by whoever starts it::

    AWS_PROFILE=<sandbox profile> OWLBANK_RESOLVER_SUITE_CONFIRM=1 \\
        uv run pytest -m resolver_suite -rA -s tests/live/test_resolver_suite.py

No property-based test (a live service).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import resolver_suite

pytestmark = pytest.mark.resolver_suite


def test_every_gate_passes_against_the_real_model(tmp_path: Path) -> None:
    rc = resolver_suite.main(["--out", str(tmp_path)])
    assert rc != resolver_suite.EXIT_REFUSED, (
        f"refused (see stderr): set {resolver_suite.CONFIRM_ENV}=1 and sandbox credentials")
    assert rc != resolver_suite.EXIT_LATENCY, "latency stop: resolver p90 over 1.0 s (see the report)"
    assert rc == resolver_suite.EXIT_PASS, "a gate failed (see the GATE FAILED lines)"
