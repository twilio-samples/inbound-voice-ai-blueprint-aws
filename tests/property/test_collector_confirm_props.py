"""Properties of the confirm flow in the collector, over generated turns.

A payment runs only on :class:`Execute`, and :class:`Execute` comes only from an answer to the
read-back itself (no card follow-up open) that the single yes/no rule reads as a deterministic yes:
the keypad's 1 or speech made only of listed affirmations and neutral words. A model's yes, any
answer to the card question and any answer to a card follow-up never execute, whatever the resolver
says.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import Mode
from owlbank.slots import FakeResolver, OptionView, ResolverOutput
from owlbank.slots.collector import (
    Answer,
    CollectedRef,
    CollectView,
    Execute,
    FlowSnapshot,
    SlotPolicyView,
    collect,
    confirm_pending,
    use_id,
)
from owlbank.slots.normalize import NO_WORDS, YES_WORDS, normalize, yes_no_speech
from owlbank.slots.resolver import RESOLVER_KINDS
from owlbank.slots.types import Pending
from owlbank.slots.types.yes_no import interpret

DATA = Path(__file__).resolve().parents[2] / "data"
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG = PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text()))
SETTINGS = {n: POLICY.slot(n) for n in POLICY.slots()}
TODAY = date(2026, 12, 8)
CARDS = ("red", "purple")
LANGS = ("en-US", "es-US")
MODES: tuple[Mode, ...] = ("deterministic", "assisted", "generative")


def option_views(lang: str) -> tuple[OptionView, ...]:
    out = []
    for o in SETTINGS["card"].options:
        key = f"option.card.{o.value}"
        name = CATALOG.text(key, lang) if key in CATALOG.keys else o.value
        out.append(OptionView(value=o.value, name=name, aliases=tuple(o.aliases.get(lang, ())),
                              dtmf=o.dtmf))
    return tuple(out)


def view(lang: str, max_repeats: int) -> CollectView:
    keys = {k for s in SETTINGS.values()
            for k in [s.decl.label_key, *(o["label_key"] for o in s.decl.options())] if k}
    return CollectView(question_text="Is that right?",
                       labels={k: CATALOG.text(k, lang) for k in keys if k in CATALOG.keys},
                       option_views={"card": option_views(lang)},
                       command_words=CATALOG.commands(lang), today=TODAY, budget_ms=900,
                       policy=SlotPolicyView(settings=SETTINGS, ceiling="generative",
                                             accept_spoken_factors=True, max_repeats=max_repeats))


def modes(mode: Mode) -> dict[str, Mapping[str, Any]]:
    return {n: {"configured": mode, "source": "test", "ceiling": mode, "effective": mode,
                "capped": None} for n in SETTINGS}


def _phrases(lang: str) -> list[str]:
    fam = lang.split("-")[0]
    cmds = [w for ws in CATALOG.commands(lang).values() for w in ws]
    return [*sorted(YES_WORDS[fam]), *sorted(NO_WORDS[fam]), *cmds]


EXTRA = ["", "um", "the purple one", "red card", "make it sixty dollars", "what is my balance",
         "yes no", "no wait yes", "I suppose so", "sure thing maybe", "one", "1", "please",
         "yes and also check my balance"]

pendings = st.sampled_from([
    None,
    Pending("confirm_option", "card", option="purple"),
    Pending("confirm_option", "card", option="red"),
    Pending("disambiguate", "card", candidates=CARDS),
    Pending("not_available_one", "card", option="red"),
    Pending("not_available_many", "card", candidates=CARDS),
    Pending("correction_reask", "card"),
    Pending("confirm_digits", "zip", sealed_value="20500"),
])

outputs = st.builds(
    ResolverOutput,
    kind=st.sampled_from(RESOLVER_KINDS),
    value=st.sampled_from([None, "yes", "no", "red", "purple", "rewards", "60"]),
    slot=st.sampled_from([None, "card", "yes_no", "amount"]),
    reply=st.sampled_from([None, "yes", "no"]),
    candidates=st.sampled_from([(), CARDS]),
)


@st.composite
def turns(draw: st.DrawFn) -> tuple[Answer, FlowSnapshot, CollectView, ResolverOutput]:
    lang = draw(st.sampled_from(LANGS))
    slot = draw(st.sampled_from(["yes_no", "card"]))
    speech = draw(st.one_of(st.none(), st.sampled_from(_phrases(lang) + EXTRA),
                            st.lists(st.sampled_from(_phrases(lang) + EXTRA), min_size=2,
                                     max_size=3).map(" ".join)))
    digits = draw(st.sampled_from([None, "1", "2", "3", "1#", "#", "11", "12"]))
    api_calls = draw(st.integers(0, 2))
    collected = draw(st.sampled_from([
        (), (CollectedRef("card", "choice", "current", 0, False, False),),
        (CollectedRef("card", "choice", "current", api_calls, False, False),),
        (CollectedRef("card", "choice", "earlier", 0, True, False),)]))
    snap = FlowSnapshot(
        flow="confirm", slot=slot, use=use_id("confirm", slot), collected=collected,
        api_calls=api_calls,
        tries={"yes_no": draw(st.integers(0, 3)), "card": draw(st.integers(0, 3))},
        earlier_strikes=draw(st.integers(0, 1)), pending=draw(pendings),
        owned=frozenset({"card"}), caller_options={"card": draw(st.sampled_from([CARDS, ("red",)]))},
        repeats=draw(st.integers(0, 3)), modes=modes(draw(st.sampled_from(MODES))))
    answer = Answer(digits=digits, speech=speech, confidence=0.9, lang=lang)
    return answer, snap, view(lang, draw(st.integers(1, 3))), draw(outputs)


def _rule_yes(answer: Answer) -> bool:
    """The deterministic yes, read independently of the collector: the keypad's 1 (a trailing ``#``
    ignored), or speech made only of listed affirmations and neutral words."""
    if (answer.digits or "").strip().rstrip("#") == "1":
        return True
    return bool(answer.speech) and yes_no_speech(normalize(answer.speech or "", answer.lang),
                                                 answer.lang) == "yes"


@settings(max_examples=1500, deadline=None)
@given(turn=turns())
def test_a_payment_executes_only_after_a_deterministic_yes_to_the_read_back(turn):
    answer, snap, v, out = turn
    step = collect(answer, snap, v, resolver=FakeResolver([out]))
    if not isinstance(step.action, Execute):
        return
    assert snap.slot not in snap.owned                       # the read-back, not the card question
    assert confirm_pending(snap, v.policy.settings) is None  # no card follow-up open
    reading = interpret(step.resolution, ())
    assert reading.value == "yes" and reading.deterministic
    assert step.resolution.source != "model"
    assert _rule_yes(answer), (answer, step.resolution)


@settings(max_examples=500, deadline=None)
@given(turn=turns(), value=st.sampled_from(["yes", "Yes "]))
def test_a_model_yes_alone_never_executes(turn, value):
    answer, snap, v, _ = turn
    answer = Answer(digits=None, speech="that sounds about right I think", confidence=0.4,
                    lang=answer.lang)
    out = ResolverOutput(kind="exact", value=value, reply="yes")
    step = collect(answer, snap, v, resolver=FakeResolver([out]))
    assert not isinstance(step.action, Execute)
