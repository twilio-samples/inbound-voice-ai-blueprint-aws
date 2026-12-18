"""The infra README documents the API Gateway logging role setting (``manageApiGatewayAccountRole``)."""

from __future__ import annotations

from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def _row(key: str) -> list[str]:
    rows = [ln for ln in README.read_text().splitlines() if ln.startswith(f"| `{key}` |")]
    assert len(rows) == 1, (key, rows)
    return [c.strip() for c in rows[0].strip("|").split("|")]


def test_settings_table_documents_the_api_role_flag():
    _, default, meaning = _row("manageApiGatewayAccountRole")
    for needle in ("cached decision", "placeholder account", "synth fails"):
        assert needle in default, needle
    for needle in ("`true` or `false`", "`Retain`", "`false` on an existing deployment",
                   "not OwlBank's", "no working role", "--region"):
        assert needle in meaning, needle
