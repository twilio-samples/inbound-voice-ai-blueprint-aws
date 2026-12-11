"""Property tests for digit grounding held by the call language's number runs.

The rule, restated by an independent brute-force checker (:func:`tests.grounding_oracle.held_by_runs`):
a value is held either inside one run, as an unbroken stretch of its digits, or by two or more
whole runs concatenated in spoken order (between two used runs only single-digit runs may be
skipped, and only when both used runs give 2 or more digits; a run that doesn't read is never
used). For the phone slot the first of those whole runs may drop a leading ``1``.

* **Exactly the rule:** on generated speech (digits, number words, "oh", "double"/"doble",
  joiner-split runs such as "tres y cuatro", Spanish tens such as "treinta y uno", fillers,
  commas, Spanish "o", NFD text, number words of the other language between runs),
  the digits type's ``ground`` (``ground_digits`` here) accepts a value exactly when the checker finds it held by the runs the
  generator said and its digits occur in order in the call language's digit stream.
* **Exactly the rule on any text:** over the call language's runs of arbitrary text, a value is
  grounded exactly when the checker holds it and the digit stream check passes.
* **Language:** a value that needs a run only the other language reads is refused.
* **Refused splices:** a value that joins a part of a run (not the whole run) to another run,
  skips digits inside a run, joins two whole runs across a run of 2 or more digits said between
  them, or skips a digit between digits said one at a time, is refused (distinct digits, so
  nothing else can hold it), although an ordered-subsequence rule would accept it. Adjacent
  whole runs that cross from an attempt into its correction are only compared with the checker:
  grounding sees digit groups, not correction words.
* **Located runs:** when ``ground_digits`` accepts, ``grounded_runs`` reports the runs of both
  languages that contain the latest holding runs (checked against where the generator said
  each run), ``placeholder_text`` cuts all of them, and no run left carries a digit of the value.
* **Phone:** the phone slot may leave a leading country-code 1 off the first of several whole
  runs, and only the phone slot.
"""

from __future__ import annotations

import itertools
import unicodedata
from collections import Counter
from datetime import date

from hypothesis import assume, event, given, settings
from hypothesis import strategies as st

from owlbank.sensitive import placeholder_text
from owlbank.slot_policy import SlotSettings
from owlbank.slots import number_runs
from owlbank.slots.grounding import (
    RUN_LANGS,
    digit_stream,
    grounded_runs,
    is_ordered_subsequence,
    run_digits,
)
from owlbank.slots.normalize import FILLERS, NUMBER_WORDS, normalize, strip_accents
from owlbank.slots.types import Decl
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.registry import REGISTRY
from tests.grounding_oracle import held_by_runs, latest

LANGS = ("en-US", "es-US")

_UNIT_WORDS = {
    "en": {0: ["zero", "oh", "o"], 1: ["one"], 2: ["two"], 3: ["three"], 4: ["four"], 5: ["five"],
           6: ["six"], 7: ["seven"], 8: ["eight"], 9: ["nine"]},
    "es": {0: ["cero"], 1: ["uno"], 2: ["dos"], 3: ["tres"], 4: ["cuatro"], 5: ["cinco"],
           6: ["seis"], 7: ["siete"], 8: ["ocho"], 9: ["nueve"]},
}
_REPEAT = {"en": {"double": 2, "triple": 3}, "es": {"doble": 2, "triple": 3}}
_JOINER = {"en": "and", "es": "y"}
_ES_TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta",
            8: "ochenta", 9: "noventa"}
#: Separators a run continues across.
_IN_RUN = [" ", ", ", "... ", " - "]
#: Words that are number words in neither language: they end a run in both readings.
_NEUTRAL = ["no", "actually", "wait", "sorry", "it is", "my", "the code", "perdón", "es", "mi",
            "número", "quiero decir"]
#: Number words of the other language, which end a run in the call language.
_OTHER = {"en": ["uno", "dos", "tres", "cuatro", "cinco", "cero", "doble", "veinte", "dieciséis"],
          "es": ["one", "two", "three", "four", "five", "zero", "oh", "double", "twelve"]}
#: Words that end a run in the call language only: Spanish "o" is "or".
_CALL_ONLY = {"en": [], "es": ["o"]}


def _slot(length: int, name: str = "f", sensitive: bool = False) -> SlotSettings:
    """A digits slot; the ``phone`` slot has the phone type, which may leave off a leading 1."""
    decl = Decl("phone" if name == "phone" else "digits", {"length": length})
    return SlotSettings(name=name, decl=decl, is_factor=True, sensitive=sensitive)


def ground_digits(slot: SlotSettings, value: str, speech: str, lang: str) -> str | None:
    """A resolver value as the slot's type grounds it in the caller's words."""
    return REGISTRY[slot.decl.slot_type].ground(value, speech, slot.decl,
                                                 TypeCtx(lang=lang, today=date(2026, 10, 12)))


# ------------------------------------------------------------------ readers


def _read_call(speech: str, lang: str) -> list[str | None]:
    """The call language's runs, read: ``number_runs`` with the call language only."""
    text = unicodedata.normalize("NFC", speech)
    fam = (lang[:2],)
    return [run_digits(text, r, fam) for r in number_runs(text, fam)]


def _read_both(speech: str) -> list[str | None]:
    text = unicodedata.normalize("NFC", speech)
    return [run_digits(text, r) for r in number_runs(text, RUN_LANGS)]


def _holders(speech: str, lang: str, idx: tuple[int, ...]) -> tuple[int, ...]:
    """The runs of both languages that hold the call-language runs ``idx``."""
    text = unicodedata.normalize("NFC", speech)
    own = number_runs(text, (lang[:2],))
    both = number_runs(text, RUN_LANGS)
    out = set()
    for i in idx:
        (j,) = [j for j, b in enumerate(both) if b.start <= own[i].start and own[i].end <= b.end]
        out.add(j)
    return tuple(sorted(out))


# ------------------------------------------------------------------ generators


@st.composite
def _atom(draw: st.DrawFn, fam: str) -> tuple[str, str]:
    """``(text, digits)``: one piece of a run, said in ``fam``."""
    kind = draw(st.sampled_from(["word", "digits", "repeat", "joined", "tens"]))
    if kind == "digits":
        s = draw(st.text("0123456789", min_size=1, max_size=3))
        return s, s
    if kind == "repeat":
        rep = draw(st.sampled_from(sorted(_REPEAT[fam])))
        d = draw(st.integers(0, 9))
        return f"{rep} {draw(st.sampled_from(_UNIT_WORDS[fam][d]))}", str(d) * _REPEAT[fam][rep]
    if kind == "joined":
        ds = draw(st.lists(st.integers(0, 9), min_size=2, max_size=3))
        words = [draw(st.sampled_from([*_UNIT_WORDS[fam][d], str(d)])) for d in ds]
        sep = draw(st.sampled_from([f" {_JOINER[fam]} ", f", {_JOINER[fam]} "]))
        return sep.join(words), "".join(map(str, ds))
    if kind == "tens" and fam == "es":
        t = draw(st.sampled_from(sorted(_ES_TENS)))
        u = draw(st.integers(0, 9))
        if u:
            return f"{_ES_TENS[t]} y {draw(st.sampled_from(_UNIT_WORDS['es'][u]))}", str(t * 10 + u)
        return _ES_TENS[t], str(t * 10)
    d = draw(st.integers(0, 9))
    word = draw(st.sampled_from(_UNIT_WORDS[fam][d]))
    return draw(st.sampled_from([word, word.upper(), word.capitalize()])), str(d)


@st.composite
def _run(draw: st.DrawFn, fam: str) -> tuple[str, str]:
    """``(text, digits)``: one run of 1 to 3 atoms."""
    atoms = draw(st.lists(_atom(fam), min_size=1, max_size=3))
    text = atoms[0][0]
    for t, _ in atoms[1:]:
        text += draw(st.sampled_from(_IN_RUN)) + t
    return text, "".join(d for _, d in atoms)


def _break(draw: st.DrawFn, fam: str, *, neutral: bool = False) -> str:
    """Words between two runs that end a run in the call language."""
    words = _NEUTRAL if neutral else [*_NEUTRAL, *sorted(FILLERS[fam]), *_OTHER[fam],
                                      *_CALL_ONLY[fam]]
    word = draw(st.sampled_from(words))
    return f"{draw(st.sampled_from(['', ',', '...']))} {word}, "


def _join_spans(draw: st.DrawFn, texts: list[str], fam: str, *,
                neutral: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """The texts joined by break words, and where each text lies in the NFC speech (the speech
    itself is sometimes NFD)."""
    speech = ""
    spans: list[tuple[int, int]] = []
    for t in texts:
        speech += _break(draw, fam, neutral=neutral) if speech else ""
        spans.append((len(speech), len(speech) + len(t)))
        speech += t
    assert unicodedata.normalize("NFC", speech) == speech
    if draw(st.booleans()):
        speech = unicodedata.normalize("NFD", speech)
    return speech, spans


def _join(draw: st.DrawFn, texts: list[str], fam: str, *, neutral: bool = False) -> str:
    return _join_spans(draw, texts, fam, neutral=neutral)[0]


@st.composite
def spoken_runs(draw: st.DrawFn) -> tuple[str, str, list[str], list[tuple[int, int]]]:
    """``(speech, lang, runs, spans)``: 1 to 4 runs said in ``lang``, split by other words, and
    where each run lies in the NFC speech."""
    lang = draw(st.sampled_from(LANGS))
    fam = lang[:2]
    said = draw(st.lists(_run(fam), min_size=1, max_size=4))
    speech, spans = _join_spans(draw, [t for t, _ in said], fam)
    return speech, lang, [d for _, d in said], spans


def _construct(draw: st.DrawFn, runs: list[str]) -> str:
    """A value the rule holds in ``runs``: a stretch inside one run, or whole runs in order."""
    if len(runs) == 1 or draw(st.booleans()):
        d = runs[draw(st.integers(0, len(runs) - 1))]
        lo = draw(st.integers(0, len(d) - 1))
        return d[lo:draw(st.integers(lo + 1, len(d)))]
    lo = draw(st.integers(0, len(runs) - 2))
    hi = draw(st.integers(lo + 1, len(runs) - 1))
    # Whole runs lo..hi; a single-digit run between them is sometimes left out (held only when
    # the runs beside it are groups, as the checker decides).
    idx = [lo, *(i for i in range(lo + 1, hi) if len(runs[i]) > 1 or draw(st.booleans())), hi]
    return "".join(runs[i] for i in idx)


def _splice(draw: st.DrawFn, runs: list[str]) -> str:
    """A part of one run joined to a piece of a later run: what a spliced correction looks like."""
    i = draw(st.integers(0, len(runs) - 2))
    j = draw(st.integers(i + 1, len(runs) - 1))
    a, b = runs[i], runs[j]
    lo = draw(st.integers(0, len(a) - 1))
    head = a[lo:draw(st.integers(lo + 1, len(a)))]
    return head + b[:draw(st.integers(1, len(b)))]


@st.composite
def values_for(draw: st.DrawFn, runs: list[str]) -> str:
    """A model's value: held by the rule, then maybe mutated; a part of one run spliced to a later
    run; any ordered subsequence of all the digits; or any digit string."""
    stream = "".join(runs)
    kinds = ["built", "mutated", "subsequence", "any"] + (["spliced"] if len(runs) > 1 else [])
    kind = draw(st.sampled_from(kinds))
    if kind == "spliced":
        return _splice(draw, runs)
    if kind in ("built", "mutated"):
        v = _construct(draw, runs)
        if kind == "mutated":
            i = draw(st.integers(0, len(v) - 1))
            op = draw(st.sampled_from(["drop", "change", "insert"]))
            d = draw(st.sampled_from("0123456789"))
            v = {"drop": v[:i] + v[i + 1:], "change": v[:i] + d + v[i + 1:],
                 "insert": v[:i] + d + v[i:]}[op]
        return v
    if kind == "subsequence":
        idx = sorted(draw(st.sets(st.integers(0, len(stream) - 1), min_size=1,
                                  max_size=min(len(stream), 12))))
        return "".join(stream[i] for i in idx)
    return draw(st.text("0123456789", min_size=1, max_size=10))


# ------------------------------------------------------------------ properties


@settings(max_examples=500)
@given(data=st.data(), case=spoken_runs())
def test_accepted_exactly_when_the_runs_hold_it(
        data: st.DataObject, case: tuple[str, str, list[str], list[tuple[int, int]]]) -> None:
    speech, lang, runs, _ = case
    assert _read_call(speech, lang) == runs        # the generator says what it means to say
    value = data.draw(values_for(runs))
    if not value:
        return
    got = ground_digits(_slot(len(value)), value, speech, lang)
    held = bool(held_by_runs(value, list(runs)))
    stream = digit_stream(normalize(speech, lang), lang)
    expected = held and is_ordered_subsequence(value, stream)
    event("accepted" if expected else "refused by the rule" if not held else "refused by stream")
    assert (got is not None) is expected
    if got is not None:
        assert got == value


_SOUP = [*_UNIT_WORDS["en"].values(), *_UNIT_WORDS["es"].values()]
_SOUP_WORDS = sorted({w for ws in _SOUP for w in ws} | {"double", "doble", "triple", "and", "y",
                                                        "con", "treinta", "veintitrés", "twenty",
                                                        "no", "o", "uh", "eh", "12", "7", "305"})


@settings(max_examples=400)
@given(speech=st.text(max_size=30) | st.lists(st.sampled_from(_SOUP_WORDS), max_size=10).map(
           lambda ws: " ".join(ws)),
       lang=st.sampled_from(LANGS), data=st.data())
def test_any_text_grounds_exactly_what_the_runs_hold(speech: str, lang: str,
                                                     data: st.DataObject) -> None:
    runs = _read_call(speech, lang)
    said = [d for d in runs if d]
    digits = "".join(said)
    if digits:
        idx = sorted(data.draw(st.sets(st.integers(0, len(digits) - 1), min_size=1,
                                       max_size=min(len(digits), 8))))
        kind = data.draw(st.sampled_from(["held", "subsequence", "any"]))
        value = (_construct(data.draw, said) if kind == "held"
                 else "".join(digits[i] for i in idx) if kind == "subsequence"
                 else data.draw(st.text("0123456789", min_size=1, max_size=6)))
    else:
        value = data.draw(st.text("0123456789", min_size=1, max_size=6))
    got = ground_digits(_slot(len(value)), value, speech, lang)
    held = bool(held_by_runs(value, runs))
    stream_ok = is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang))
    assert (got is not None) is (held and stream_ok)
    if got is not None:
        assert got == value
    assert (grounded_runs(value, speech, lang=lang) is not None) is held


@st.composite
def other_language_needed(draw: st.DrawFn) -> tuple[str, str, str]:
    """``(speech, lang, value)``: a value whose head is a whole run and whose tail is a run said only
    in the other language's words. The same digits follow later inside a call-language run, after
    another digit, so they are in the call language's words in order, but not as a whole run."""
    lang = draw(st.sampled_from(LANGS))
    fam, other = lang[:2], "es" if lang.startswith("en") else "en"
    head = draw(st.text("0123456789", min_size=1, max_size=3))
    tail = draw(st.text("0123456789", min_size=1, max_size=3))
    x = draw(st.sampled_from([d for d in "0123456789" if d != tail[0]]))
    other_words = " ".join(_UNIT_WORDS[other][int(d)][0] for d in tail)
    texts = [head, other_words, x + tail]
    return _join(draw, texts, fam, neutral=True), lang, head + tail


@settings(max_examples=300)
@given(case=other_language_needed())
def test_a_value_that_needs_the_other_languages_words_is_refused(case: tuple[str, str, str]) -> None:
    speech, lang, value = case
    own = _read_call(speech, lang)
    assume(not held_by_runs(value, own))
    # Read in both languages the runs would hold the value; and its digits are in the call
    # language's words in order. Neither is enough.
    assert held_by_runs(value, _read_both(speech))
    assert is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang))
    assert ground_digits(_slot(len(value)), value, speech, lang) is None
    assert grounded_runs(value, speech, lang=lang) is None


@st.composite
def spliced(draw: st.DrawFn) -> tuple[str, str, str]:
    """``(speech, lang, value)``: runs of distinct digits, and a value that takes a piece of the
    first run and a piece of the second, at least one of them not the whole run; or that skips
    digits inside the first run and then goes on with the second. Sometimes a run is said after."""
    lang = draw(st.sampled_from(LANGS))
    digits = draw(st.permutations("0123456789"))
    n0 = draw(st.integers(1, 5))
    n1 = draw(st.integers(1, 3))
    r0, r1 = "".join(digits[:n0]), "".join(digits[n0:n0 + n1])

    def piece(r: str) -> str:
        lo = draw(st.integers(0, len(r) - 1))
        return r[lo:draw(st.integers(lo + 1, len(r)))]

    if n0 >= 3 and draw(st.booleans()):
        i = draw(st.integers(1, n0 - 2))           # keep r0[:i]
        j = draw(st.integers(i + 1, n0 - 1))       # skip r0[i:j]
        k = draw(st.integers(j + 1, n0))           # then r0[j:k]
        value = r0[:i] + r0[j:k] + piece(r1)
    else:
        head, tail = piece(r0), piece(r1)
        assume(head != r0 or tail != r1)
        value = head + tail
    runs = [r0, r1]
    if draw(st.booleans()):
        runs.append("".join(digits[n0 + n1:n0 + n1 + draw(st.integers(1, 2))]))   # said after
    texts = [" ".join(_UNIT_WORDS[lang[:2]][int(d)][0] if draw(st.booleans()) else d for d in r)
             for r in runs]
    return _join(draw, texts, lang[:2], neutral=True), lang, value


@settings(max_examples=300)
@given(case=spliced())
def test_a_value_spliced_from_part_of_a_run_is_refused(case: tuple[str, str, str]) -> None:
    speech, lang, value = case
    # An ordered-subsequence rule would accept it.
    assert is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang))
    assert ground_digits(_slot(len(value)), value, speech, lang) is None
    assert grounded_runs(value, speech, lang=lang) is None
    if len(value) == 10:
        assert ground_digits(_slot(10, name="phone"), value, speech, lang) is None


@st.composite
def skipped_group(draw: st.DrawFn) -> tuple[str, str, str]:
    """``(speech, lang, value)``: runs of distinct digits, and a value made of two whole runs with
    a run of 2 or more digits said between them (a group taken back); sometimes more runs said
    before or after."""
    lang = draw(st.sampled_from(LANGS))
    digits = "".join(draw(st.permutations("0123456789")))
    sizes = [draw(st.integers(1, 3)), draw(st.integers(2, 3)), draw(st.integers(1, 3))]
    cuts = list(itertools.accumulate(sizes))
    r0, gap, r1 = (digits[a:b] for a, b in zip([0, *cuts[:-1]], cuts, strict=True))
    runs = [r0, gap, r1]
    rest = digits[cuts[-1]:]
    if rest and draw(st.booleans()):
        runs.insert(0, rest[:1])
        rest = rest[1:]
    if rest and draw(st.booleans()):
        runs.append(rest[:draw(st.integers(1, len(rest)))])
    texts = [" ".join(_UNIT_WORDS[lang[:2]][int(d)][0] if draw(st.booleans()) else d for d in r)
             for r in runs]
    return _join(draw, texts, lang[:2], neutral=True), lang, r0 + r1


@settings(max_examples=300)
@given(case=skipped_group())
def test_whole_runs_with_a_group_between_them_are_refused(case: tuple[str, str, str]) -> None:
    speech, lang, value = case
    assert is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang))
    assert ground_digits(_slot(len(value)), value, speech, lang) is None
    assert grounded_runs(value, speech, lang=lang) is None
    assert grounded_runs(value, speech, lang=lang, phone=True) is None


@st.composite
def digit_by_digit(draw: st.DrawFn) -> tuple[str, str, list[str], list[int], int]:
    """``(speech, lang, runs, idx, n)``: an attempt of ``n`` digits and its correction of ``n``
    digits, each said one digit at a time (every digit its own run, all digits distinct), and the
    indices of some of those runs, in order, that make a model's value."""
    lang = draw(st.sampled_from(LANGS))
    digits = "".join(draw(st.permutations("0123456789")))
    n = draw(st.integers(2, 5))
    said = digits[:2 * n]
    idx = sorted(draw(st.sets(st.integers(0, 2 * n - 1), min_size=2, max_size=n)))
    texts = [_UNIT_WORDS[lang[:2]][int(d)][0] if draw(st.booleans()) else d for d in said]
    return _join(draw, texts, lang[:2], neutral=True), lang, list(said), idx, n


@settings(max_examples=300)
@given(case=digit_by_digit())
def test_single_digit_runs_join_only_next_to_each_other(
        case: tuple[str, str, list[str], list[int], int]) -> None:
    """Digits said one at a time: a value grounds exactly when the checker holds it. A value that
    skips a digit between two it uses (a piece of the attempt spliced to the correction) is
    refused; consecutive digits inside one attempt ground. Consecutive digits that cross from the
    attempt into the correction look like ordinary speech to grounding (it sees digit groups,
    not correction words), so for those only the checker comparison is made."""
    speech, lang, runs, idx, n = case
    value = "".join(runs[i] for i in idx)
    assert is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang))
    held = bool(held_by_runs(value, list(runs)))
    assert (ground_digits(_slot(len(value)), value, speech, lang) == value) is held
    assert (grounded_runs(value, speech, lang=lang) is not None) is held
    consecutive = idx == list(range(idx[0], idx[-1] + 1))
    if not consecutive:
        assert not held
    elif idx[-1] < n or idx[0] >= n:
        assert held
    event("skips a digit" if not consecutive else "one attempt" if held else "crosses")


def _check_located(value: str, speech: str, lang: str, got: tuple[int, ...] | None,
                   expected: tuple[int, ...] | None, slot: SlotSettings) -> None:
    """``got`` (from ``grounded_runs``) contains the latest holding runs ``expected`` (call-language
    run indices), and the placeholder cuts every run in it."""
    if expected is None:
        assert got is None
        return
    assert got == _holders(speech, lang, expected)
    _check_masked(value, speech, got, slot)


def _check_masked(value: str, speech: str, got: tuple[int, ...], slot: SlotSettings) -> None:
    """Masking the located runs leaves only runs that weren't located, and none of the runs left
    carries a digit of the value."""
    masked = placeholder_text(speech, slot, value, value_runs=got)
    left = Counter(_read_both(masked))
    others = Counter(d for i, d in enumerate(_read_both(speech)) if i not in got)
    assert not left - others, (speech, masked)
    assert not any(set(d or "") & set(value) for d in left), (speech, masked)


@settings(max_examples=400)
@given(data=st.data(), case=spoken_runs())
def test_located_runs_contain_the_latest_holding_runs(
        data: st.DataObject, case: tuple[str, str, list[str], list[tuple[int, int]]]) -> None:
    """Checked against the generator's own record of where each run was said: the located runs
    are exactly the runs of both languages that contain the latest holding runs' text."""
    speech, lang, runs, spans = case
    value = data.draw(values_for(runs))
    slot = _slot(len(value), sensitive=True)
    got = grounded_runs(value, speech, lang=lang)
    expected = latest(held_by_runs(value, list(runs)))
    if ground_digits(slot, value, speech, lang) is not None:
        assert got is not None
    if expected is None:
        assert got is None
        return
    assert got is not None
    both = number_runs(unicodedata.normalize("NFC", speech), RUN_LANGS)
    want: set[int] = set()
    for i in expected:
        holders = [j for j, b in enumerate(both) if b.start <= spans[i][0] and spans[i][1] <= b.end]
        assert len(holders) == 1, (speech, i)
        want |= set(holders)
    assert got == tuple(sorted(want)), (speech, value, expected)
    _check_masked(value, speech, got, slot)


@st.composite
def phone_speech(draw: st.DrawFn) -> tuple[str, str, str, list[str], bool]:
    """``(speech, lang, value, runs, abandon)``: a ten-digit number said in 1 to 3 runs, the first
    with a leading 1, sometimes each run before the last trailing off with digits the caller abandoned,
    and sometimes a run said before or after."""
    lang = draw(st.sampled_from(LANGS))
    value = draw(st.sampled_from("23456789")) + draw(st.text("0123456789", min_size=9, max_size=9))
    cuts = sorted(draw(st.sets(st.integers(1, 9), max_size=2)))
    parts = [value[a:b] for a, b in zip([0, *cuts], [*cuts, 10], strict=True)]
    abandon = draw(st.booleans())
    runs = [p + (draw(st.text("0123456789", max_size=2)) if abandon else "") for p in parts[:-1]]
    runs.append(parts[-1])
    runs[0] = "1" + runs[0]
    if draw(st.booleans()):
        runs.insert(0, draw(st.text("0123456789", min_size=1, max_size=3)))
    if draw(st.booleans()):
        runs.append(draw(st.text("0123456789", min_size=1, max_size=3)))
    fam = lang[:2]
    texts = [" ".join(d if draw(st.booleans()) else _UNIT_WORDS[fam][int(d)][0] for d in r)
             for r in runs]
    return _join(draw, texts, fam), lang, value, runs, abandon


@settings(max_examples=300)
@given(case=phone_speech())
def test_phone_leaves_off_a_leading_country_code_one(
        case: tuple[str, str, str, list[str], bool]) -> None:
    speech, lang, value, runs, abandon = case
    assert _read_call(speech, lang) == runs
    phone = _slot(10, name="phone", sensitive=True)
    stream_ok = is_ordered_subsequence(value, digit_stream(normalize(speech, lang), lang))
    with_one = held_by_runs(value, list(runs), country_one=True)
    if not abandon:
        assert with_one          # said as whole groups, the number is always held
    assert (ground_digits(phone, value, speech, lang) == value) is (bool(with_one) and stream_ok)
    _check_located(value, speech, lang, grounded_runs(value, speech, lang=lang, phone=True),
                   latest(with_one), phone)
    # Any other slot needs the value without the leading 1.
    without = held_by_runs(value, list(runs))
    other = ground_digits(_slot(10), value, speech, lang)
    assert (other is not None) is (bool(without) and stream_ok)
    _check_located(value, speech, lang, grounded_runs(value, speech, lang=lang), latest(without),
                   _slot(10, sensitive=True))


def test_the_generators_break_words_end_a_run() -> None:
    def key(w: str) -> str:
        return strip_accents(w).lower()

    for fam in ("en", "es"):
        assert not {key(w) for w in _OTHER[fam] + _CALL_ONLY[fam]} & NUMBER_WORDS[fam]
        for w in _NEUTRAL:
            assert not set(key(w).split()) & (NUMBER_WORDS["en"] | NUMBER_WORDS["es"])


def test_the_reference_checker_on_examples() -> None:
    assert held_by_runs("1234", ["11234"]) == [(0,)]                # inside a run
    assert held_by_runs("2345", ["123456"]) == [(0,)]               # from the middle of a run
    assert held_by_runs("4821", ["2", "48", "2", "21"]) == [(1, 3)]  # whole runs, one skipped
    assert held_by_runs("3456", ["1234", "5678"]) == []             # a part of a run, spliced
    assert held_by_runs("2025550142", ["202556", "5550142"]) == []
    assert held_by_runs("2025550142", ["202", "555", "0142"]) == [(0, 1, 2)]
    assert held_by_runs("2025550142", ["1202", "555", "0142"]) == []
    assert held_by_runs("2025550142", ["1202", "555", "0142"], country_one=True) == [(0, 1, 2)]
    assert held_by_runs("2025550142", ["202", "1555", "0142"], country_one=True) == []
    assert held_by_runs("4075555555", ["407", "555", "544", "5555"]) == []
    assert held_by_runs("4075445555", ["407", "555", "544", "5555"]) == []
    assert held_by_runs("123", ["12", "7", "3"]) == []
    assert held_by_runs("1234", ["12", "7", "34"]) == [(0, 2)]
    assert held_by_runs("1245", ["1", "2", "3", "4", "1", "2", "3", "5"]) == []
    assert held_by_runs("2025560142", ["202", "55", "6", "5", "0142"]) == []
    assert held_by_runs("123", ["12", None, "3"]) == []
