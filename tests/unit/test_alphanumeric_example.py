"""The guide's ``alphanumeric`` worked example passes the slot-type conformance suite, behaves as
the guide says, and is neither registered nor used by a shipped slot."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from hypothesis import strategies as st

from owlbank.slots.types import Decl
from owlbank.slots.types.base import SlotType, TypeCtx
from owlbank.slots.types.registry import REGISTRY, SLOT_TYPES
from tests.fixtures.alphanumeric_type import AlphanumericType
from tests.property import slot_type_conformance as conf

ROOT = Path(__file__).resolve().parents[2]
# A Decl accepts only registered type names, so the example's declaration borrows ``digits``; the
# type reads only the ``length`` constraint.
DECL = Decl("digits", {"length": 4})
CTX = TypeCtx(lang="en-US", today=date(2026, 10, 20))
T = AlphanumericType()

_ELEMENTS = st.one_of(
    st.tuples(st.sampled_from("abcdefgh"), st.sampled_from(["as in", "como en"]))
    .map(lambda p: f"{p[0]} {p[1]} {p[0]}word"),
    st.sampled_from(list("0123456789")),
    st.sampled_from(["one", "two", "seven", "cero", "dos", "nueve"]),
    st.sampled_from(["my", "code", "is", "uh", "the", "okay", "please", "reference"]),
)
SPEECH = st.lists(_ELEMENTS, min_size=1, max_size=8).map(" ".join)
VALUES = st.text(alphabet="ABC0129a-", max_size=6)
KEYPAD = st.text(alphabet="0123456789", min_size=1, max_size=6)


def test_the_example_implements_the_interface() -> None:
    assert isinstance(T, SlotType)


@pytest.mark.parametrize("lang", conf.LANGS)
def test_the_example_passes_the_conformance_suite(lang: str) -> None:
    ctx = TypeCtx(lang=lang, today=CTX.today)
    conf.check_all(T, DECL, ctx, speech=SPEECH, values=VALUES, keypad=KEYPAD)


def test_it_is_not_registered_and_no_shipped_slot_uses_it() -> None:
    assert T.name not in REGISTRY and T.name not in SLOT_TYPES
    policy = json.loads((ROOT / "data" / "policy.json").read_text())
    named = {s.get("slotType") for s in (*policy["slots"].values(), *policy["factors"].values())}
    assert T.name not in named


def test_a_spelled_code_parses_and_its_span_is_masked() -> None:
    said = "my code is a as in apple, 7, b as in boy and nine"
    parsed = T.parse_speech(said, DECL, CTX)
    assert parsed is not None and parsed.value == "A7B9"
    assert T.mask("A7B9", parsed).apply(said, "[x]") == "my code is [x]"


@pytest.mark.parametrize("said", [
    "b as in apple 1 2 3",
    "a as in apple 1 2",
    "a as in apple 1 2 3 4",
    "1 2 3",
])
def test_a_misspelled_or_wrong_length_code_is_not_a_value(said: str) -> None:
    assert T.parse_speech(said, DECL, CTX) is None


def test_constraints_are_checked() -> None:
    assert T.check_constraints({"length": 6}) == []
    assert T.check_constraints({"length": 0})
    assert T.check_constraints({"length": "6"})
    assert T.check_constraints({"length": 6, "max": 3}) == ["unknown constraint 'max'"]
    assert T.check_constraints({})


def test_the_spoken_form_reads_back_a_non_sensitive_value_only() -> None:
    assert T.spoken("A7", "en-US", CTX) == "A as in alpha, seven"
    assert T.spoken("A7", "es-US", CTX) == "A como en alpha, siete"
    assert T.readback("A7B9", DECL, CTX, sensitive=False) is not None
    assert T.readback("A7B9", DECL, CTX, sensitive=True) is None
