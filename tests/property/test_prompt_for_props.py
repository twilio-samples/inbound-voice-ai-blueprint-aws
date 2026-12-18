"""``prompt_for`` follows the fallback chain over any subset of a use's prompt entries, and
the effective resolver hint is the use's, else the slot's, else none."""

from __future__ import annotations

import json
from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from owlbank.policy import Policy
from owlbank.slot_policy import (
    AskKind,
    PromptSet,
    SlotUse,
    effective_hint,
    prompt_for,
)
from scripts._common import DATA_DIR

POLICY = json.loads((DATA_DIR / "policy.json").read_text(encoding="utf-8"))
SLOT = Policy.from_dict(POLICY).slot("zip")

key = st.from_regex(r"[a-z][a-z0-9_.]{0,15}", fullmatch=True)
maybe_key = st.none() | key


@st.composite
def prompt_sets(draw: st.DrawFn) -> PromptSet:
    return PromptSet(initial=draw(key), no_input_1=draw(maybe_key), no_input_2=draw(maybe_key),
                     no_match_1=draw(maybe_key), no_match_2=draw(maybe_key))


def use_of(p: PromptSet, hint: dict[str, str] | None = None) -> SlotUse:
    return SlotUse(id="login.zip", slot="zip", prompts=p, resolver_hint=hint or {})


@given(prompt_sets(), st.sampled_from(["noInput", "noMatch"]), st.integers(1, 6))
def test_retry_keys_follow_the_chain_noX2_noX1_initial(p: PromptSet, kind: AskKind, retry: int) -> None:
    first, second = ((p.no_input_1, p.no_input_2) if kind == "noInput" else (p.no_match_1, p.no_match_2))
    wanted = [second, first] if retry >= 2 else [first]
    expected = next(k for k in [*wanted, p.initial] if k is not None)
    assert prompt_for(use_of(p), kind, retry) == expected


@given(prompt_sets(), st.sampled_from(["initial", "noInput", "noMatch"]))
def test_the_first_ask_and_a_zero_retry_give_initial(p: PromptSet, kind: AskKind) -> None:
    assert prompt_for(use_of(p), "initial", 3) == p.initial
    assert prompt_for(use_of(p), kind, 0) == p.initial


@given(prompt_sets(), st.sampled_from(["initial", "noInput", "noMatch"]), st.integers(0, 6))
def test_the_key_asked_is_always_one_of_the_use_s_own(p: PromptSet, kind: AskKind, retry: int) -> None:
    assert prompt_for(use_of(p), kind, retry) in p.all_keys()


hint_maps = st.dictionaries(st.sampled_from(["en-US", "es-US"]), st.text("abcdef ", min_size=1, max_size=20),
                            max_size=2)


@given(hint_maps, hint_maps, st.sampled_from(["en-US", "es-US"]), st.booleans())
def test_the_effective_hint_is_the_use_s_else_the_slot_s_else_none(
        use_hint: dict[str, str], slot_hint: dict[str, str], lang: str, has_use: bool) -> None:
    slot = replace(SLOT, resolver_hint=slot_hint)
    use = use_of(PromptSet(initial="k"), use_hint) if has_use else None
    expected = (use_hint.get(lang) if has_use else None) or slot_hint.get(lang)
    assert effective_hint(use, slot, lang) == expected
