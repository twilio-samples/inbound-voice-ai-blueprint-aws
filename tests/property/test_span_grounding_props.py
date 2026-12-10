"""Span grounding of resolver values for amounts, counts and dates.

- A resolver value grounds exactly when one contiguous stretch of the caller's words is a whole
  phrase that parses to it, with only the type's own words inside, as restated by the
  brute-force checker :func:`tests.grounding_oracle.held_by_span`; a grounded value is the value
  itself, canonical.
- When a caller states two values with a correction between them, each stated value grounds,
  and a mix of the two (the hundreds of one with the tens of the other, the day of one with the
  year of the other) never does, nor does a part of one ("two hundred" of "two hundred twenty",
  1940 of "mil novecientos cuarenta y nueve").
- The slot's bounds never let a part of one stated value ground, even when the whole value is
  outside the bounds ("one hundred" of "one hundred twenty" at a maximum of 100): a part that
  doesn't ground without bounds doesn't ground with any.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lambdas.frontdoor.speech import en_number, es_number, money_words
from owlbank.slots.normalize import MONTHS, normalize
from owlbank.slots.types import Decl
from owlbank.slots.types.base import TypeCtx
from owlbank.slots.types.currency import CurrencyType
from owlbank.slots.types.date import DateType
from owlbank.slots.types.number import NumberType
from owlbank.slots.grounding import SPAN_WORDS
from tests.grounding_oracle import held_by_span

TODAY = date(2026, 10, 12)
LANGS = ("en-US", "es-US")
CURRENCY, NUMBER, DATE = CurrencyType(), NumberType(), DateType()
AMOUNT = Decl("currency", {"min": "1", "max": "5000", "currency": "USD"})
#: The oracle reads stretches without the slot's bounds: a longer reading outside them is still a
#: different value.
ANY_AMOUNT = Decl("currency", {"currency": "USD"})
COUNT = Decl("number", {})
WHEN = Decl("date", {})
CORRECTIONS = {"en": ["no", "sorry", "no make it", "actually", "i mean", "wait no"],
               "es": ["no", "perdon", "mejor", "digo", "no espere"]}
FILLER = {"en": ["um", "like", "let's do", "about", "okay", "it's"],
          "es": ["eh", "pues", "como", "unos", "bueno"]}


def ctx(lang: str) -> TypeCtx:
    return TypeCtx(lang=lang, today=TODAY)


def fam(lang: str) -> str:
    return "es" if lang.startswith("es") else "en"


def words(n: int, lang: str) -> str:
    return (es_number(n) if fam(lang) == "es" else en_number(n)).replace("-", " ")


def oracle(value: str | None, utterance: str, lang: str, parse: Callable[[str], str | None],
           kind: str) -> str | None:
    toks = normalize(utterance, lang).split()
    allowed = SPAN_WORDS[kind][fam(lang)]
    return value if value is not None and held_by_span(value, toks, parse, allowed) else None


def _amount_parse(lang: str) -> Callable[[str], str | None]:
    def parse(span: str) -> str | None:
        got = CURRENCY.parse_speech(span, ANY_AMOUNT, ctx(lang))
        return None if got is None else got.value
    return parse


def _count_parse(lang: str) -> Callable[[str], str | None]:
    def parse(span: str) -> str | None:
        got = NUMBER.parse_speech(span, COUNT, ctx(lang))
        return None if got is None else got.value
    return parse


def _date_parse(lang: str) -> Callable[[str], str | None]:
    def parse(span: str) -> str | None:
        got = DATE.parse_speech(span, WHEN, ctx(lang))
        return None if got is None else got.value
    return parse


@st.composite
def two_said(draw: st.DrawFn, piece: st.SearchStrategy[str], lang: str) -> str:
    """Filler, a value, maybe a correction and a second value, in any of the caller's shapes."""
    f = fam(lang)
    parts = [draw(st.sampled_from(["", *FILLER[f]])), draw(piece)]
    if draw(st.booleans()):
        parts += [draw(st.sampled_from(CORRECTIONS[f])), draw(piece)]
    return " ".join(p for p in parts if p)


# ------------------------------------------------------------------ equal to the oracle

_cents = st.integers(100, 500000)


def _amount_piece(lang: str) -> st.SearchStrategy[str]:
    def said(c: int) -> st.SearchStrategy[str]:
        d, r = divmod(c, 100)
        major = "dolares" if fam(lang) == "es" else "dollars"
        return st.sampled_from([money_words(Decimal(c) / 100, lang), f"{words(d, lang)} {major}",
                                words(d, lang), f"${d}" + (f".{r:02d}" if r else "")])
    return _cents.flatmap(said)


@settings(max_examples=300, deadline=None)
@given(data=st.data(), lang=st.sampled_from(LANGS))
def test_an_amount_grounds_exactly_when_one_stretch_of_the_words_says_it(data: st.DataObject,
                                                                         lang: str) -> None:
    utterance = data.draw(two_said(_amount_piece(lang), lang))
    value = data.draw(st.one_of(_cents.map(lambda c: f"{Decimal(c) / 100:.2f}"),
                                st.sampled_from([v for v in {_amount_parse(lang)(utterance)} if v]
                                                or ["1.00"])))
    assert CURRENCY.ground(value, utterance, AMOUNT, ctx(lang)) == \
        oracle(value, utterance, lang, _amount_parse(lang), "currency")


_counts = st.integers(0, 9999)


def _count_piece(lang: str) -> st.SearchStrategy[str]:
    return _counts.flatmap(lambda n: st.sampled_from([words(n, lang), str(n)]))


@settings(max_examples=300, deadline=None)
@given(data=st.data(), lang=st.sampled_from(LANGS))
def test_a_count_grounds_exactly_when_one_stretch_of_the_words_says_it(data: st.DataObject,
                                                                       lang: str) -> None:
    utterance = data.draw(two_said(_count_piece(lang), lang))
    value = str(data.draw(_counts))
    assert NUMBER.ground(value, utterance, COUNT, ctx(lang)) == \
        oracle(value, utterance, lang, _count_parse(lang), "number")


@st.composite
def _date_piece(draw: st.DrawFn, lang: str) -> str:
    when = draw(st.dates(min_value=date(1940, 1, 1), max_value=date(2040, 12, 31)))
    month = draw(st.sampled_from([w for w, m in MONTHS[fam(lang)].items() if m == when.month]))
    if fam(lang) == "es":
        text = f"{draw(st.sampled_from([str(when.day), words(when.day, lang)]))} de {month}"
        year = f" de {words(when.year, lang)}"
    else:
        text = f"{month} {draw(st.sampled_from([str(when.day), words(when.day, lang)]))}"
        year = f" {when.year}"
    return text + (year if draw(st.booleans()) else "")


@settings(max_examples=300, deadline=None)
@given(data=st.data(), lang=st.sampled_from(LANGS))
def test_a_date_grounds_exactly_when_one_stretch_of_the_words_says_it(data: st.DataObject,
                                                                      lang: str) -> None:
    utterance = data.draw(two_said(_date_piece(lang), lang))
    value = data.draw(st.dates(min_value=date(1940, 1, 1), max_value=date(2040, 12, 31))).isoformat()
    assert DATE.ground(value, utterance, WHEN, ctx(lang)) == \
        oracle(value, utterance, lang, _date_parse(lang), "date")


@settings(max_examples=200, deadline=None)
@given(data=st.data(), lang=st.sampled_from(LANGS))
def test_each_stated_count_grounds_and_no_part_of_one_does(data: st.DataObject, lang: str) -> None:
    pieces = data.draw(st.lists(_count_piece(lang), min_size=1, max_size=3))
    fixes = [data.draw(st.sampled_from(CORRECTIONS[fam(lang)])) for _ in pieces[1:]]
    utterance = pieces[0] + "".join(f", {f}, {p}" for f, p in zip(fixes, pieces[1:], strict=True))
    parse = _count_parse(lang)
    stated = {parse(p) for p in pieces}
    for value in stated:
        assert value is not None and NUMBER.ground(value, utterance, COUNT, ctx(lang)) == value
    for p in pieces:
        toks = normalize(p, lang).split()
        parts = {parse(" ".join(toks[i:j])) for i in range(len(toks)) for j in range(i + 1, len(toks) + 1)
                 if (i, j) != (0, len(toks))}
        for part in parts - stated - {None}:
            assert part is not None and NUMBER.ground(part, utterance, COUNT, ctx(lang)) is None, (part, utterance)


# ------------------------------------------------------------------ bounds never let a part ground


def _stretches(said: str, lang: str) -> list[list[str]]:
    """Every proper contiguous stretch of the normalized words of ``said``."""
    toks = normalize(said, lang).split()
    return [toks[i:j] for i in range(len(toks)) for j in range(i + 1, len(toks) + 1) if (i, j) != (0, len(toks))]


def _parts(said: str, lang: str, parse: Callable[[str], str | None]) -> set[str]:
    """Every reading of a proper stretch of ``said``."""
    got = {parse(" ".join(t)) for t in _stretches(said, lang)}
    return {g for g in got if g is not None}


@settings(max_examples=300, deadline=None)
@given(n=_counts, lo=st.integers(0, 9999), span=st.integers(0, 9999), lang=st.sampled_from(LANGS),
       data=st.data())
def test_a_part_of_a_stated_count_never_grounds_whatever_the_bounds(n: int, lo: int, span: int, lang: str,
                                                                    data: st.DataObject) -> None:
    said = data.draw(st.sampled_from([words(n, lang), f"{data.draw(st.sampled_from(FILLER[fam(lang)]))} "
                                                      f"{words(n, lang)}"]))
    bounded = Decl("number", {"min": lo, "max": lo + span})
    for part in _parts(said, lang, _count_parse(lang)) - {str(n)}:
        assert NUMBER.ground(part, said, bounded, ctx(lang)) is None, (part, said, bounded.constraints)
        assert NUMBER.ground(part, said, COUNT, ctx(lang)) is None, (part, said)


@settings(max_examples=300, deadline=None)
@given(c=_cents, lo=st.integers(0, 5000), span=st.integers(0, 5000), lang=st.sampled_from(LANGS),
       data=st.data())
def test_a_part_of_a_stated_amount_never_grounds_whatever_the_bounds(c: int, lo: int, span: int, lang: str,
                                                                     data: st.DataObject) -> None:
    dollars = c // 100
    major = "dolares" if fam(lang) == "es" else "dollars"
    said, stated = data.draw(st.sampled_from([(money_words(Decimal(c) / 100, lang), f"{Decimal(c) / 100:.2f}"),
                                              (f"{words(dollars, lang)} {major}", f"{dollars}.00"),
                                              (words(dollars, lang), f"{dollars}.00")]))
    bounded = Decl("currency", {"min": str(lo), "max": str(lo + span), "currency": "USD"})
    for part in _parts(said, lang, _amount_parse(lang)) - {stated}:
        assert CURRENCY.ground(part, said, bounded, ctx(lang)) is None, (part, said, bounded.constraints)
        assert CURRENCY.ground(part, said, ANY_AMOUNT, ctx(lang)) is None, (part, said)


@settings(max_examples=200, deadline=None)
@given(when=st.dates(min_value=date(1940, 1, 1), max_value=date(2040, 12, 31)), lang=st.sampled_from(LANGS),
       first=st.dates(min_value=date(1940, 1, 1), max_value=date(2040, 12, 31)),
       days=st.integers(0, 40000), data=st.data())
def test_a_part_of_a_stated_date_never_grounds_whatever_the_bounds(when: date, lang: str, first: date,
                                                                   days: int, data: st.DataObject) -> None:
    """The year as a numeral or in words ("mil novecientos noventa", "nineteen ninety"); a part
    without a year resolves it toward the bounds, so every part is read with them (and their check
    dropped) as well as without."""
    month = data.draw(st.sampled_from([w for w, m in MONTHS[fam(lang)].items() if m == when.month]))
    day = data.draw(st.sampled_from([str(when.day), words(when.day, lang)]))
    years = [str(when.year), words(when.year, lang)]
    if fam(lang) == "en" and when.year % 100 >= 10:
        years.append(f"{words(when.year // 100, lang)} {words(when.year % 100, lang)}")
    year = data.draw(st.sampled_from(years))
    said = f"{day} de {month} de {year}" if fam(lang) == "es" else f"{month} {day} {year}"
    last = date.fromordinal(min(first.toordinal() + days, date(2099, 12, 31).toordinal()))
    bounded = Decl("date", {"min": first.isoformat(), "max": last.isoformat()})
    candidates = {p for p in (DATE._read(" ".join(t), d, ctx(lang), bounded=False)
                              for t in _stretches(said, lang) for d in (WHEN, bounded)) if p}
    for part in candidates - {when.isoformat()}:
        assert DATE.ground(part, said, bounded, ctx(lang)) is None, (part, said, bounded.constraints)


@pytest.mark.parametrize("kind,value,said,lang", [
    ("currency", "0.01", "one dollar and one cent", "en-US"),
    ("currency", "1.00", "one dollar and one cent", "en-US"),
    ("date", "2027-01-01", "1 de enero de mil novecientos noventa", "es-US"),
    ("date", "2026-12-15", "december fifteenth nineteen ninety", "en-US"),
    ("date", "2027-01-22", "january twenty two thousand", "en-US"),
])
def test_a_part_never_grounds_however_many_grammar_words_complete_the_whole(
        kind: str, value: str, said: str, lang: str) -> None:
    slot = {"currency": CURRENCY, "date": DATE}[kind]
    decl = ANY_AMOUNT if kind == "currency" else WHEN
    assert slot.ground(value, said, decl, ctx(lang)) is None


def test_the_whole_value_still_grounds_through_its_grammar_words() -> None:
    assert CURRENCY.ground("1.01", "one dollar and one cent", ANY_AMOUNT, ctx("en-US")) == "1.01"
    said = "1 de enero de mil novecientos noventa"
    assert DATE.ground("1990-01-01", said, WHEN, ctx("es-US")) == "1990-01-01"
    assert DATE.ground("2000-01-20", "january twenty two thousand", WHEN, ctx("en-US")) == "2000-01-20"


@pytest.mark.parametrize("kind,value,said,constraints", [
    ("number", "100", "one hundred twenty", {"max": 100}),
    ("currency", "100.00", "one hundred fifty dollars", {"max": "100"}),
    ("date", "2026-12-15", "december 15 2027", {"max": "2026-12-31"}),
])
def test_a_longer_reading_outside_the_bounds_still_stops_its_part_grounding(
        kind: str, value: str, said: str, constraints: dict[str, object]) -> None:
    slot = {"number": NUMBER, "currency": CURRENCY, "date": DATE}[kind]
    assert slot.ground(value, said, Decl(kind, constraints), ctx("en-US")) is None


# ------------------------------------------------------------------ corrections never mix


@settings(max_examples=300, deadline=None)
@given(hundreds=st.integers(1, 9), first_tens=st.integers(2, 9), second_tens=st.integers(2, 9),
       lang=st.sampled_from(LANGS), data=st.data())
def test_a_corrected_amount_never_grounds_a_mix_of_both(hundreds: int, first_tens: int, second_tens: int,
                                                        lang: str, data: st.DataObject) -> None:
    first, second = hundreds * 100 + first_tens * 10, second_tens * 10
    mixed = hundreds * 100 + second_tens * 10
    if mixed == first:
        return
    fix = data.draw(st.sampled_from(CORRECTIONS[fam(lang)]))
    said = f"{words(first, lang)}, {fix}, {words(second, lang)}"
    assert NUMBER.ground(str(mixed), said, COUNT, ctx(lang)) is None
    assert CURRENCY.ground(f"{mixed}.00", said, AMOUNT, ctx(lang)) is None
    assert NUMBER.ground(str(first), said, COUNT, ctx(lang)) == str(first)
    assert NUMBER.ground(str(second), said, COUNT, ctx(lang)) == str(second)


@settings(max_examples=300, deadline=None)
@given(a=st.dates(min_value=date(1940, 1, 1), max_value=date(1990, 12, 28)),
       b=st.dates(min_value=date(1940, 1, 1), max_value=date(1990, 12, 28)),
       lang=st.sampled_from(LANGS), data=st.data())
def test_a_corrected_date_never_grounds_a_mix_of_both(a: date, b: date, lang: str,
                                                      data: st.DataObject) -> None:
    a, b = (d.replace(day=min(d.day, 28)) for d in (a, b))
    def said(d: date) -> str:
        month = next(w for w, m in MONTHS[fam(lang)].items() if m == d.month)
        if fam(lang) == "es":
            return f"{d.day} de {month} de {words(d.year, lang)}"
        return f"{month} {d.day} {d.year}"

    fix = data.draw(st.sampled_from(CORRECTIONS[fam(lang)]))
    utterance = f"{said(a)}, {fix}, {said(b)}"
    stated = {a, b}
    for mixed in {a.replace(year=b.year), b.replace(year=a.year)} - stated:
        assert DATE.ground(mixed.isoformat(), utterance, WHEN, ctx(lang)) is None
    for d in stated:
        assert DATE.ground(d.isoformat(), utterance, WHEN, ctx(lang)) == d.isoformat()
    for d in stated:
        decade = d.replace(year=d.year - d.year % 10)
        if decade not in stated:
            assert DATE.ground(decade.isoformat(), utterance, WHEN, ctx(lang)) is None


# ------------------------------------------------------------------ examples


@pytest.mark.parametrize("value,said,want", [
    ("120.00", "let's do like a hundred and twenty bucks", "120.00"),
    ("200.00", "three hundred, no, make it two hundred", "200.00"),
    ("300.00", "three hundred, no, make it two hundred", "300.00"),
    ("500.00", "three hundred, no, make it two hundred", None),
    ("200.00", "make it two hundred", "200.00"),
    ("200.00", "two hundred twenty dollars", None),
])
def test_amount_examples(value: str, said: str, want: str | None) -> None:
    assert CURRENCY.ground(value, said, AMOUNT, ctx("en-US")) == want


@pytest.mark.parametrize("value,said,lang,want", [
    ("230", "two hundred twenty, no, thirty", "en-US", None),
    ("220", "two hundred twenty, no, thirty", "en-US", "220"),
    ("30", "two hundred twenty, no, thirty", "en-US", "30"),
    ("200", "two hundred twenty", "en-US", None),
    ("20", "two hundred twenty", "en-US", None),
    ("25", "twenty, it's five", "en-US", None),
    ("49", "cuarenta y nueve", "es-US", "49"),
    ("40", "cuarenta y nueve", "es-US", None),
    ("1949", "mil novecientos cuarenta y nueve", "es-US", "1949"),
    ("1940", "mil novecientos cuarenta y nueve", "es-US", None),
])
def test_count_examples(value: str, said: str, lang: str, want: str | None) -> None:
    assert NUMBER.ground(value, said, COUNT, ctx(lang)) == want


@pytest.mark.parametrize("value,want", [
    ("2026-11-15", "2026-11-15"), ("2026-11-10", "2026-11-10"), ("2026-10-15", None),
    ("2027-11-10", None),
])
def test_a_corrected_date_example(value: str, want: str | None) -> None:
    said = "November tenth, sorry, November fifteenth, twenty twenty six"
    assert DATE.ground(value, said, WHEN, ctx("en-US")) == want


def test_a_date_grounds_its_whole_year_never_a_leading_part() -> None:
    said = "1 de enero de mil novecientos cuarenta y nueve"
    assert DATE.ground("1949-01-01", said, WHEN, ctx("es-US")) == "1949-01-01"
    assert DATE.ground("1940-01-01", said, WHEN, ctx("es-US")) is None
