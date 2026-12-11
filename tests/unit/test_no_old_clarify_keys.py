"""Guard: the shared ``clarify.*`` prompt keys and ``PHONE_RETRY_KEY`` are gone from the code,
the seed data, the infrastructure and the docs. Each slot use holds its own no-match text, so a
reappearing name means a path that reads a catalog text which no longer exists."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD_NAMES = ("clarify.digits", "clarify.choice", "clarify.yes_no", "PHONE_RETRY_KEY")
SCANNED = (
    ("src", {".py", ".js"}),
    ("data", {".json"}),
    ("infra/owlbank_infra", {".py", ".json", ".md"}),
    ("docs", {".md"}),
)


def test_no_source_data_infra_or_doc_file_names_an_old_clarify_key() -> None:
    hits: list[str] = []
    for folder, suffixes in SCANNED:
        for path in sorted((ROOT / folder).rglob("*")):
            if not path.is_file() or path.suffix not in suffixes or path == Path(__file__):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                hits.extend(f"{path.relative_to(ROOT)}:{number}: {name}" for name in OLD_NAMES
                            if name in line)
    assert not hits, "old prompt key names remain:\n" + "\n".join(hits)
