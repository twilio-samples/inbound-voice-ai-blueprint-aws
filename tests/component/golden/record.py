"""Rebuild the slot-collection golden fixtures from the current code.

The fixtures are the parity evidence for refactoring slot collection: rebuilding them accepts
whatever the code does now. So this refuses to write anything unless ``--rerecord`` is given,
and should be run only when a difference is a reviewed, approved change (or the corpus grew).

    uv run python -m tests.component.golden.record --rerecord              # every sequence
    uv run python -m tests.component.golden.record --rerecord login.zip_keypad
    uv run python -m tests.component.golden.record --check                 # compare only

``--check`` writes nothing and lists the differences, as the test does. Stale fixtures (no
sequence of that id) are removed on a full rerecord.
"""

from __future__ import annotations

import argparse
import sys

from tests.component.golden.corpus import BY_ID, SEQUENCES
from tests.component.golden.harness import (
    APPROVED,
    FIXTURES,
    approved_changes,
    compare,
    dump,
    fixture_path,
    load,
    run_sequence,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="sequence ids (default: all)")
    ap.add_argument("--rerecord", action="store_true", help="overwrite the fixtures")
    ap.add_argument("--check", action="store_true", help="compare only, write nothing")
    args = ap.parse_args(argv)
    if not args.rerecord and not args.check:
        print("refusing to rebuild the golden fixtures without --rerecord (or use --check)",
              file=sys.stderr)
        return 2
    unknown = [i for i in args.ids if i not in BY_ID]
    if unknown:
        print(f"unknown sequence ids: {', '.join(unknown)}", file=sys.stderr)
        return 2
    chosen = [BY_ID[i] for i in args.ids] if args.ids else list(SEQUENCES)
    approved = approved_changes() if APPROVED.exists() else []
    failures = 0
    for s in chosen:
        rec = run_sequence(s)
        if args.check:
            diffs = compare(load(s.id), rec, approved) if fixture_path(s.id).exists() else ["missing"]
            for d in diffs:
                print(d)
            failures += bool(diffs)
            continue
        FIXTURES.mkdir(parents=True, exist_ok=True)
        fixture_path(s.id).write_text(dump(rec))
    if args.rerecord and not args.ids:
        keep = {fixture_path(s.id) for s in SEQUENCES} | {APPROVED}
        for p in FIXTURES.glob("*.json"):
            if p not in keep:
                p.unlink()
        if not APPROVED.exists():
            APPROVED.write_text("[]\n")
    print(f"{len(chosen)} sequences {'checked' if args.check else 'recorded'}"
          + (f", {failures} differ" if args.check else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
