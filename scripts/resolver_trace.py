"""scripts/resolver_trace.py: one call's ``slot_trace`` lines, and resolver cases drafted from them.

Reads the front door's log group (``/owlbank/lambda/frontdoor``) with CloudWatch Logs
``FilterLogEvents`` for the ``slot_trace`` lines of one CallSid, and prints each line as logged, in
time order. Read-only: the only AWS call is ``FilterLogEvents``, so the PowerUser profile is enough.

Lines written with debug content on (``-c slotDebug=true``, stage ``dev`` only; each such line is
marked ``debug: true``) carry the resolver's request, the caller's words and the model's reply. From
each of those the script drafts one resolver case in the cases file format
(``owlbank.slots.cases``): the slot asked, the language, the question and the caller's words from
the line, the collected slots from the request (never whether they were verified, which the request
doesn't say), and placeholders for the owner to replace: ``expect_kind`` ``none`` with no
``expect_value`` or ``expect_target``, ``category`` ``messy``, ``should_not_accept`` false, and the
tag ``draft``. The drafts are checked against the cases schema before anything is written.

Nothing is written without ``--out``. With it, the drafts go to that file as a whole cases file
(the repository file's version and thresholds), ready to copy into ``data/resolver_cases.json``
once completed. A draft whose words hold a long number outside the fictional ranges is reported:
replace the number before committing the case, since a dev call's words may be real.

The printed lines and the drafts hold the caller's words as the debug line logged them (after the
log handler's scrubs). Keep the output out of the repository until it is checked.

Usage (repository root; the deployed stack's SSO profile, PowerUser)::

    uv run python scripts/resolver_trace.py CA0123... --profile <profile>
    uv run python scripts/resolver_trace.py CA0123... --profile <profile> --hours 2 --out /tmp/drafts.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):  # run as a file: make `scripts` importable
    sys.path.insert(0, str(ROOT))

from owlbank.slots import cases  # noqa: E402
from owlbank.slots.types import SCOPES  # noqa: E402
from scripts._common import DEFAULT_REGION, ScriptError  # noqa: E402

LOG_GROUP = "/owlbank/lambda/frontdoor"
EVENT = "slot_trace"
#: A CallSid: ``CA`` and 32 letters or digits (Twilio's are hex), so the value can't break out of the
#: filter pattern's quotes.
CALL_SID_RE = re.compile(r"CA[0-9A-Za-z]{32}")
DEFAULT_HOURS = 24.0
#: The placeholders a draft carries until the owner completes it.
DRAFT_TAG = "draft"
DRAFT_KIND = "none"
DRAFT_CATEGORY = "messy"
NOTES = ("Drafted by scripts/resolver_trace.py from debug slot_trace lines. Placeholders to replace "
         "in every case: expect_kind (and expect_value / expect_target), category, should_not_accept "
         "and the 'draft' tag. Collected slots are listed as unverified. Replace any real number in "
         "the words with a fictional one before copying a case into data/resolver_cases.json.")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


# --------------------------------------------------------------------------- reading


def filter_pattern(call_sid: str) -> str:
    """The ``FilterLogEvents`` pattern for one call's ``slot_trace`` lines (a JSON filter)."""
    if not CALL_SID_RE.fullmatch(call_sid):
        raise ScriptError("the CallSid must be CA followed by 32 letters or digits")
    return f'{{ ($.event = "{EVENT}") && ($.call_sid = "{call_sid}") }}'


def fetch_events(logs: Any, call_sid: str, *, start: datetime, end: datetime,
                 log_group: str = LOG_GROUP) -> list[dict[str, Any]]:
    """Every matching event in ``[start, end]``, following ``nextToken``."""
    kw: dict[str, Any] = {"logGroupName": log_group, "filterPattern": filter_pattern(call_sid),
                          "startTime": int(start.timestamp() * 1000),
                          "endTime": int(end.timestamp() * 1000)}
    out: list[dict[str, Any]] = []
    while True:
        page = logs.filter_log_events(**kw)
        out.extend(page.get("events", []))
        token = page.get("nextToken")
        if not token:
            return out
        kw["nextToken"] = token


def parse_lines(events: Iterable[Mapping[str, Any]], call_sid: str) -> list[dict[str, Any]]:
    """The ``slot_trace`` lines of ``call_sid``, in time order; anything else (not JSON, another
    event or call) is left out."""
    rows: list[tuple[int, dict[str, Any]]] = []
    for e in events:
        try:
            line = json.loads(str(e.get("message", "")))
        except ValueError:
            continue
        if isinstance(line, dict) and line.get("event") == EVENT and line.get("call_sid") == call_sid:
            rows.append((int(e.get("timestamp", 0) or 0), line))
    rows.sort(key=lambda r: r[0])
    return [line for _, line in rows]


def window(hours: float, *, now: datetime | None = None) -> tuple[datetime, datetime]:
    if not 0 < hours <= 24 * 30:
        raise ScriptError("--hours must be above 0 and at most 720")
    end = now or datetime.now(UTC)
    return end - timedelta(hours=hours), end


# --------------------------------------------------------------------------- drafting


def _collected(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in request.get("collected") or []:
        if not isinstance(c, Mapping):
            continue
        name, scope = c.get("name"), c.get("scope")
        if isinstance(name, str) and _NAME_RE.match(name) and scope in SCOPES and name not in seen:
            seen.add(name)
            out.append({"slot": name, "scope": scope, "verified": False})
    return out


def draft_case(line: Mapping[str, Any], case_id: str) -> dict[str, Any] | None:
    """One draft from a debug line, or ``None`` when the line has no debug content to draft from
    (no ``debug: true``, no words, or a slot name a case can't hold)."""
    request = line.get("debug_request")
    words = line.get("debug_utterance")
    slot = line.get("slot")
    if line.get("debug") is not True or not isinstance(request, Mapping):
        return None
    if not isinstance(words, str) or not words.strip() or not isinstance(slot, str) \
            or not _NAME_RE.match(slot):
        return None
    question = request.get("question")
    case: dict[str, Any] = {
        "id": case_id, "slot": slot, "lang": str(request.get("language") or "en-US"),
        "category": DRAFT_CATEGORY,
        "question": question if isinstance(question, str) and question.strip() else "(not logged)",
        "utterance": words, "expect_kind": DRAFT_KIND, "should_not_accept": False,
        "tags": [DRAFT_TAG]}
    collected = _collected(request)
    if collected:
        case["collected"] = collected
    return case


def _today(lines: Sequence[Mapping[str, Any]]) -> date:
    for line in lines:
        ts = line.get("ts")
        if isinstance(ts, str):
            try:
                return datetime.fromisoformat(ts.replace("Z", "+00:00")).date()
            except ValueError:
                continue
    return datetime.now(UTC).date()


def draft_file(lines: Sequence[Mapping[str, Any]], call_sid: str, *,
               template: cases.CasesFile) -> dict[str, Any] | None:
    """The drafts as a whole cases file (``template``'s version and thresholds), checked against
    the schema; ``None`` when no line has debug content."""
    tail = call_sid[-8:].lower()
    drafted = [c for i, line in enumerate(lines)
               if (c := draft_case(line, f"trace-{tail}-{i + 1}")) is not None]
    if not drafted:
        return None
    full = cases.dump(template)
    doc = {"_notes": NOTES, "version": full["version"], "today": _today(lines).isoformat(),
           "thresholds": full["thresholds"], "cases": drafted}
    cases.parse(doc)  # a line the schema refuses (a bad language tag, say) stops before anything is written
    return doc


def non_fictional(doc: Mapping[str, Any]) -> list[str]:
    """IDs of drafts holding a long number outside the fictional ranges."""
    out: list[str] = []
    for case in cases.parse(doc).cases:
        try:
            cases.check_fictional(cases.CasesFile(version=1, today=date.today(), thresholds={},
                                                  cases=(case,)))
        except cases.CaseError:
            out.append(case.id)
    return out


# --------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Print one call's slot_trace lines and draft resolver "
                                             "cases from its debug lines (read-only).")
    ap.add_argument("call_sid", help="the call's CallSid (CA and 32 letters or digits)")
    ap.add_argument("--profile", default=None, help="AWS profile, PowerUser is enough (default: the environment's)")
    ap.add_argument("--region", default=DEFAULT_REGION, help=f"deployment Region (default {DEFAULT_REGION})")
    ap.add_argument("--hours", type=float, default=DEFAULT_HOURS,
                    help=f"how far back to look, in hours (default {DEFAULT_HOURS:g})")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the drafted cases to this file (nothing is written without it)")
    return ap


#: The repository's committed data folder, which holds the shipped cases file.
_SHIPPED_DATA: Path = cases.DEFAULT_PATH.parent.resolve()


def _client(profile: str | None, region: str) -> Any:
    import boto3  # noqa: PLC0415

    return boto3.Session(profile_name=profile, region_name=region).client("logs")


def main(argv: list[str] | None = None, *, logs: Any = None, now: datetime | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        filter_pattern(args.call_sid)
        start, end = window(args.hours, now=now)
        events = fetch_events(logs or _client(args.profile, args.region), args.call_sid,
                              start=start, end=end)
        lines = parse_lines(events, args.call_sid)
        doc = draft_file(lines, args.call_sid, template=cases.load())
    except ScriptError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except cases.CaseError as exc:
        print(f"error: a debug line doesn't make a valid case: {exc}", file=sys.stderr)
        return 2
    for line in lines:
        print(json.dumps(line, ensure_ascii=False, sort_keys=True))
    debug_lines = sum(1 for line in lines if line.get("debug") is True)
    print(f"{len(lines)} slot_trace lines, {debug_lines} with debug content", file=sys.stderr)
    if not lines:
        print("no lines found: check the CallSid, --hours and --region", file=sys.stderr)
    if doc is None:
        if lines:
            print("no debug lines, so no cases to draft (debug content needs -c slotDebug=true at "
                  "stage dev)", file=sys.stderr)
        return 0
    for case_id in non_fictional(doc):
        print(f"warning: {case_id} holds a long number outside the fictional ranges; replace it "
              "before committing the case", file=sys.stderr)
    if args.out is None:
        print(f"{len(doc['cases'])} cases drafted; pass --out <file> to write them", file=sys.stderr)
        return 0
    if args.out.resolve().is_relative_to(_SHIPPED_DATA):
        # Drafts hold the caller's own words (a developer's real ZIP, say), and data/ is committed:
        # they go to a scratch file first and reach the cases file only by hand, once fictional.
        print(f"error: --out can't be inside {_SHIPPED_DATA}; write the drafts to another file, swap "
              "real values for fictional ones, then copy the cases across", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(doc['cases'])} cases drafted to {args.out}; they hold the caller's words: replace "
          "every real value with a fictional one before adding a case to the cases file",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
