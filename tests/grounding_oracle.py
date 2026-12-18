"""An independent, brute-force restatement of which number runs hold a digit value.

A value is held by runs (digit strings in spoken order; ``None`` for a run that doesn't read,
never used) either inside one run, as an unbroken stretch of its digits, or as two or more whole
runs concatenated in spoken order. Runs before the first and after the last used run don't
matter. Between two consecutive used runs, runs may be skipped only if every skipped run is a
single digit and both of those used runs give 2 or more digits (a first run that drops its
country-code ``1`` gives one digit fewer). With ``country_one`` (the phone slot) the first of
those whole runs may drop a leading ``1``. Written naively, over every
subset of runs, so the property tests can compare ``owlbank.slots.grounding.runs_holding``
against it.

:func:`held_by_span` restates span grounding for spoken amounts, counts and dates the same way:
a whole phrase, with only the type's own words inside it.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable


def held_by_runs(value: str, runs: list[str | None], *,
                 country_one: bool = False) -> list[tuple[int, ...]]:
    """Every way ``runs`` hold ``value``: the indices of the runs used, ascending."""
    if not value:
        return []
    usable = [i for i, d in enumerate(runs) if d]
    found: list[tuple[int, ...]] = [(i,) for i in usable if value in (runs[i] or "")]
    for k in range(2, len(usable) + 1):
        for idx in itertools.combinations(usable, k):
            parts = [runs[i] or "" for i in idx]
            firsts = [parts[0]]
            if country_one and parts[0].startswith("1") and len(parts[0]) > 1:
                firsts.append(parts[0][1:])
            for first in firsts:
                if first + "".join(parts[1:]) != value:
                    continue
                # What each used run gives: the first gives ``first`` (its 1 dropped or not).
                given = {idx[0]: first, **{i: runs[i] or "" for i in idx[1:]}}
                if any(b > a + 1 and (len(given[a]) < 2 or len(given[b]) < 2
                                      or any(len(runs[m] or "") != 1 for m in range(a + 1, b)))
                       for a, b in itertools.pairwise(idx)):
                    continue
                found.append(idx)
                break
    return found


def latest(found: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    """The latest way: latest last run, then latest run before it, and so on."""
    return max(found, key=lambda t: t[::-1]) if found else None


def held_by_span(value: str, tokens: list[str], parse: Callable[[str], str | None],
                 allowed: frozenset[str]) -> bool:
    """Whether some contiguous stretch of ``tokens`` is a whole phrase reading ``value``.

    A token is a grammar word if it is in ``allowed`` or a numeral. A stretch counts if it parses
    to ``value``, every token strictly inside it is a grammar word, and no stretch that contains
    it and adds only grammar words on either side parses to another value. Every stretch's parse
    is tabulated first, so it shares no search order with ``owlbank.slots.grounding.span_held``.
    """
    if not value:
        return False
    n = len(tokens)
    gram = [t in allowed or re.fullmatch(r"\d[\d.,]*", t) is not None for t in tokens]
    reading = {(i, j): parse(" ".join(tokens[i:j])) for i in range(n) for j in range(i + 1, n + 1)}
    for (i, j), got in reading.items():
        if got != value:
            continue
        if not all(gram[i + 1:j - 1]):
            continue
        around = [reading[(a, b)] for (a, b) in reading
                  if a <= i and b >= j and (a, b) != (i, j) and all(gram[a:i]) and all(gram[j:b])]
        if all(r is None or r == value for r in around):
            return True
    return False
