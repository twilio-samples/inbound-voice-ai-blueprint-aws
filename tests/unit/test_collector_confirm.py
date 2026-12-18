"""The confirm flow in the collector: the read-back's answer and the card question, decided from a
snapshot and a view, with no store, KMS or front door; and every step action has a handler in each
flow's table of the front door."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, get_args

import pytest

from lambdas.frontdoor import slotflow
from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import Mode
from owlbank.slots import FakeResolver, OptionView, ResolverOutput
from owlbank.slots.collector import (
    Accept,
    Answer,
    ApplyCorrection,
    Cancel,
    CollectedRef,
    CollectView,
    ConfirmInterrupted,
    ConfirmOption,
    Execute,
    FlowSnapshot,
    Reask,
    Repeat,
    Resume,
    SlotPolicyView,
    StepAction,
    collect,
    confirm_pending,
    use_id,
)
from owlbank.slots.types import Pending

DATA = Path(__file__).resolve().parents[2] / "data"
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG = PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text()))
SETTINGS = {n: POLICY.slot(n) for n in POLICY.slots()}
TODAY = date(2026, 12, 8)
CARDS = ("red", "purple")
READBACK = "You want to pay 50 dollars to your Red card. Is that right?"


class FailingResolver:
    """A resolver that fails the test if it is ever called."""

    def resolve(self, req: Any, *, budget_ms: int, generative: bool, flow: str | None = None,
                debug: bool = False) -> Any:
        raise AssertionError("the resolver was called")


def option_views(lang: str = "en-US") -> tuple[OptionView, ...]:
    out = []
    for o in SETTINGS["card"].options:
        key = f"option.card.{o.value}"
        name = CATALOG.text(key, lang) if key in CATALOG.keys else o.value
        out.append(OptionView(value=o.value, name=name, aliases=tuple(o.aliases.get(lang, ())),
                              dtmf=o.dtmf))
    return tuple(out)


def view(question: str = READBACK, *, max_repeats: int = 2) -> CollectView:
    keys = {k for s in SETTINGS.values()
            for k in [s.decl.label_key, *(o["label_key"] for o in s.decl.options())] if k}
    return CollectView(question_text=question,
                       labels={k: CATALOG.text(k, "en-US") for k in keys if k in CATALOG.keys},
                       option_views={"card": option_views()},
                       command_words=CATALOG.commands("en-US"), today=TODAY, budget_ms=900,
                       policy=SlotPolicyView(settings=SETTINGS, ceiling="generative",
                                             accept_spoken_factors=True, max_repeats=max_repeats))


def modes(mode: Mode) -> dict[str, Mapping[str, Any]]:
    return {n: {"configured": mode, "source": "test", "ceiling": mode, "effective": mode,
                "capped": None} for n in SETTINGS}


def card_ref(*, at: int = 0) -> CollectedRef:
    return CollectedRef(name="card", slot_type="choice", scope="current", at_api_call=at,
                        verified=False, held=False)


def snap(slot: str = "yes_no", *, pending: Pending | None = None, mode: Mode = "assisted",
         collected: tuple[CollectedRef, ...] = (), api_calls: int = 0, repeats: int = 0,
         tries: Mapping[str, int] | None = None) -> FlowSnapshot:
    return FlowSnapshot(flow="confirm", slot=slot, use=use_id("confirm", slot), collected=collected,
                        api_calls=api_calls, tries=dict(tries or {}), pending=pending,
                        owned=frozenset({"card"}), caller_options={"card": CARDS},
                        repeats=repeats, modes=modes(mode))


def keys(digits: str) -> Answer:
    return Answer(digits=digits, speech=None)


def said(text: str) -> Answer:
    return Answer(digits=None, speech=text, confidence=0.9)


def model(kind: str, value: str | None = None, slot: str | None = None) -> FakeResolver:
    return FakeResolver([ResolverOutput(kind=kind, value=value, slot=slot)])  # type: ignore[arg-type]


# ----------------------------------------------------------------------- every action handled


def _action_types() -> set[type]:
    return set(get_args(StepAction))


@pytest.mark.parametrize("table", ["FACTOR_HANDLERS", "CONFIRM_HANDLERS"])
def test_every_step_action_type_has_a_handler_in_each_flow(table: str):
    handlers = getattr(slotflow, table)
    assert set(handlers) == _action_types()


def test_the_confirm_flows_own_actions_never_run_in_a_factor_flow():
    for t in (Execute, Cancel, ConfirmInterrupted, Resume):
        assert slotflow.FACTOR_HANDLERS[t] is slotflow.SlotFlow._not_in_flow
    assert slotflow.CONFIRM_HANDLERS[Execute] is not slotflow.SlotFlow._not_in_flow


# ------------------------------------------------------------------------------ the read-back


@pytest.mark.parametrize("answer", [keys("1"), said("yes"), said("yes please go ahead")])
def test_a_deterministic_yes_executes_without_the_resolver(answer: Answer):
    step = collect(answer, snap(), view(), resolver=FailingResolver())
    assert step.action == Execute()
    assert step.delta.dialog is not None and step.delta.dialog.pending is None


@pytest.mark.parametrize("answer", [keys("2"), said("no")])
def test_a_no_cancels(answer: Answer):
    assert collect(answer, snap(), view(), resolver=FailingResolver()).action == Cancel("no")


def test_a_model_yes_never_executes_and_is_asked_again_with_its_try():
    step = collect(said("I suppose that works"), snap(), view(), resolver=model("exact", "yes"))
    assert step.action == Reask("yes_no", "yes_no")
    assert step.delta.dialog is not None and step.delta.dialog.tries["yes_no"] == 1


def test_unclear_answers_run_out_of_tries_and_cancel():
    max_retries = SETTINGS["yes_no"].decl.max_retries
    step = collect(said("purple monkey"), snap(mode="deterministic",
                                               tries={"yes_no": max_retries}),
                   view(), resolver=None)
    assert step.action == Cancel("no_answer")


def test_cancel_words_cancel():
    word = CATALOG.commands("en-US")["cancel"][0]
    assert collect(said(word), snap(), view(), resolver=FailingResolver()).action == Cancel("cancel")


def test_an_intent_switch_with_words_goes_back_to_the_ai():
    step = collect(said("actually what is my balance"), snap(), view(),
                   resolver=model("intent_switch"))
    assert isinstance(step.action, ConfirmInterrupted)
    assert step.action.utterance == step.resolution.utterance_for_ai


def test_a_change_to_an_argument_the_ai_proposed_goes_back_to_the_ai():
    step = collect(said("make it 60 dollars"), snap(), view(), resolver=model("correction"))
    assert isinstance(step.action, ConfirmInterrupted)
    assert step.log.trace["action"] == "confirm_interrupted"


def test_repeat_reads_back_again_then_cancels_past_the_limit():
    word = CATALOG.commands("en-US")["repeat"][0]
    step = collect(said(word), snap(), view(max_repeats=1), resolver=FailingResolver())
    assert step.action == Resume()
    assert step.delta.dialog is not None and step.delta.dialog.repeats == 1
    step = collect(said(word), snap(repeats=1), view(max_repeats=1), resolver=FailingResolver())
    assert step.action == Cancel("no_answer")


def test_a_named_card_correction_during_the_read_back_is_applied():
    step = collect(said("no, the purple card"), snap(collected=(card_ref(),)), view(),
                   resolver=model("correction", "purple", "card"))
    assert isinstance(step.action, ApplyCorrection)
    assert (step.action.target, step.action.value) == ("card", "purple")


def test_a_card_correction_after_an_api_call_changes_nothing():
    step = collect(said("no, the purple card"), snap(collected=(card_ref(at=0),), api_calls=1),
                   view(), resolver=model("correction", "purple", "card"))
    assert not isinstance(step.action, (ApplyCorrection, Execute))


def test_a_model_yes_to_the_corrected_cards_question_resumes_the_read_back():
    p = Pending("confirm_option", "card", option="purple")
    s = snap(pending=p, collected=(card_ref(),))
    assert confirm_pending(s, SETTINGS) == p
    step = collect(said("I guess so"), s, view("Did you mean your Purple card?"),
                   resolver=model("exact", "yes"))
    assert step.action == Resume()          # the correction is dropped, nothing selected
    assert step.delta.dialog is not None and step.delta.dialog.pending is None


def test_a_model_yes_to_a_card_follow_up_uses_the_shared_follow_up_re_ask():
    p = Pending("confirm_option", "card", option="purple")
    step = collect(said("I guess so"), snap("card", pending=p), view("Did you mean your Purple card?"),
                   resolver=model("exact", "yes"))
    assert step.action == Reask("slot.followup.no_match", "card")
    assert step.delta.dialog is not None and step.delta.dialog.pending == p


def test_a_follow_up_about_a_slot_the_flow_does_not_own_is_dropped():
    s = snap(pending=Pending("confirm_digits", "zip", sealed_value="20500"))
    assert confirm_pending(s, SETTINGS) is None


# ---------------------------------------------------------------------------- the card question


def test_a_card_key_selects_it():
    step = collect(keys("1"), snap("card"), view("Which card?"), resolver=FailingResolver())
    assert step.action == Accept("card", "red")


def test_a_card_the_caller_did_not_name_is_confirmed_first():
    step = collect(said("the colourful one"), snap("card"), view("Which card?"),
                   resolver=model("inferred", "purple"))
    assert step.action == ConfirmOption("card", "purple")


def test_an_unclear_card_answer_is_asked_again():
    step = collect(said("hmm"), snap("card", mode="deterministic"), view("Which card?"),
                   resolver=None)
    assert step.action == Reask("choice", "card")


def test_repeat_on_the_card_question_asks_it_again():
    word = CATALOG.commands("en-US")["repeat"][0]
    step = collect(said(word), snap("card"), view("Which card?"), resolver=FailingResolver())
    assert step.action == Repeat("card")


def test_a_card_answer_never_executes():
    step = collect(keys("1"), snap("card"), view("Which card?"), resolver=FailingResolver())
    assert not isinstance(step.action, Execute)


# --------------------------------------------------------------------------------- the catalog


@pytest.mark.parametrize("lang", ["en-US", "es-US"])
def test_the_shared_follow_up_re_ask_says_what_the_payment_no_match_says(lang: str):
    assert CATALOG.text("slot.followup.no_match", lang) == CATALOG.text("confirm.make_payment.no_match", lang)
