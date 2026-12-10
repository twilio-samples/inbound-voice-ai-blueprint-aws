"""Properties of the partial path: :func:`owlbank.slots.collector.collect_partial`.

* **A claim is the final answer.** For any partial text, slot and flow state (other slots
  collected, a listing follow-up pending, an order listed with nothing pending), a claimed value is
  exactly the value :func:`~owlbank.slots.collector.collect` resolves for the same words in the same
  state, as an exact deterministic match, with no model call in any mode.
* **Only where a partial can be whole.** A slot whose type can't finish early (yes/no) and a slot
  that hears the keypad only never claim, whatever the words.
* **Ambiguity never claims.** ``"ambiguous"`` comes only for a digit slot, when the words hold two
  readings of its length.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import gather_input
from owlbank.slots import collector
from owlbank.slots.collector import (
    Answer,
    CollectedRef,
    CollectView,
    Early,
    FlowSnapshot,
    OptionView,
    Pending,
    SlotPolicyView,
)
from owlbank.slots.normalize import CARRIERS

DATA = Path(__file__).resolve().parents[2] / "data"
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG = PromptCatalog.from_dict(json.loads((DATA / "prompt_catalog.json").read_text()))
LANGS = ("en-US", "es-US")
TODAY = date(2026, 10, 20)
PROPS = settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow])
CARDS = tuple(o.value for o in POLICY.slot("card").options)

WORDS = {"en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "oh",
                "double", "twenty", "ninety", "hundred", "and", "or", "no", "my", "is", "it's", "um",
                "the", "zip code", "Social Security number", "phone number", "card", "yes", "second"],
         "es": ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
                "veinte", "noventa", "cien", "y", "o", "no", "mi", "es", "este", "código postal",
                "número de teléfono", "tarjeta", "sí", "segunda"]}
NUMERALS = ["94105", "1234", "202", "555", "0101", "2025550101", "12025550101", "4075445555", "10"]


def _fam(lang: str) -> str:
    return "es" if lang.startswith("es") else "en"


def _option_views(name: str, lang: str) -> tuple[OptionView, ...]:
    out = []
    for o in POLICY.slot(name).options:
        key = f"option.{name}.{o.value}"
        spoken = CATALOG.text(key, lang) if key in CATALOG.keys else o.value
        out.append(OptionView(o.value, spoken, tuple(o.aliases.get(lang, ())), o.dtmf))
    return tuple(out)


def _view(lang: str, *, spoken: bool = True) -> CollectView:
    """The view the front door builds for an answer (``SlotFlow.view``)."""
    settings_ = {n: POLICY.slot(n) for n in POLICY.slots()}
    keys = {k for s in settings_.values()
            for k in [s.decl.label_key, *(o["label_key"] for o in s.decl.options())] if k}
    return CollectView(
        question_text="", labels={k: CATALOG.text(k, lang) for k in keys if k in CATALOG.keys},
        option_views={n: _option_views(n, lang) for n, s in settings_.items() if collector.lists_options(s)},
        command_words=CATALOG.commands(lang), today=TODAY, budget_ms=2500,
        policy=SlotPolicyView(settings=settings_, ceiling="generative", accept_spoken_factors=spoken,
                              max_repeats=3))


VIEWS = {(lang, spoken): _view(lang, spoken=spoken) for lang in LANGS for spoken in (True, False)}


class Refuses:
    """A resolver that must never be called: a claimed value is the deterministic parse's."""

    def resolve(self, *a: Any, **k: Any) -> Any:  # pragma: no cover - the assertion is that it isn't
        raise AssertionError("the resolver was called")


def _modes(mode: str) -> dict[str, dict[str, Any]]:
    doc = {"configured": mode, "source": "policy", "ceiling": mode, "effective": mode, "capped": None}
    return dict.fromkeys(POLICY.slots(), doc)


@st.composite
def texts(draw: st.DrawFn, lang: str) -> str:
    vocab = WORDS[_fam(lang)] + sorted(CARRIERS[_fam(lang)])
    vocab += [v.name for v in _option_views("card", lang)] + [a for v in _option_views("card", lang)
                                                             for a in v.aliases]
    parts = draw(st.lists(st.one_of(st.sampled_from(vocab), st.sampled_from(NUMERALS), st.text(max_size=4)),
                          max_size=12))
    seps = draw(st.lists(st.sampled_from((" ", ", ", ". ", "-")), min_size=len(parts), max_size=len(parts)))
    text = "".join(p + s for p, s in zip(parts, seps, strict=True)).strip()
    return draw(st.sampled_from((text, text.capitalize())))


DIGIT_WORDS = {"en": WORDS["en"][:10], "es": WORDS["es"][:10]}
LENGTHS = {"zip": 5, "ssn4": 4, "otp": 6, "phone": 10}
ORDINALS = {"en": ["the first one", "the second one", "the last one"],
            "es": ["la primera", "la segunda", "la última"]}


@st.composite
def answers(draw: st.DrawFn, lang: str, slot: str) -> str:
    """Words close to a whole answer of ``slot``: its digits (sometimes one short or one long,
    with a leading one for a phone) or a card's name, alias or ordinal, with carriers around."""
    fam = _fam(lang)
    if slot == "card":
        views = _option_views("card", lang)
        core = draw(st.one_of(st.sampled_from([v.name for v in views]),
                              st.sampled_from([a for v in views for a in v.aliases] or ["card"]),
                              st.sampled_from(ORDINALS[fam])))
    else:
        n = LENGTHS[slot] + draw(st.sampled_from((0, 0, 0, -1, 1)))
        digits = draw(st.lists(st.integers(0, 9), min_size=max(n, 1), max_size=max(n, 1)))
        if slot == "phone":
            digits[0] = draw(st.integers(2, 9))
            if draw(st.booleans()):
                digits = [1, *digits]
        core = (" ".join(DIGIT_WORDS[fam][d] for d in digits) if draw(st.booleans())
                else "".join(map(str, digits)))
    before = draw(st.lists(st.sampled_from(sorted(CARRIERS[fam]) + WORDS[fam][10:]), max_size=2))
    after = draw(st.lists(st.sampled_from(WORDS[fam] + NUMERALS), max_size=2))
    return " ".join([*before, core, *after]) if draw(st.booleans()) else " ".join([*before, core])


@st.composite
def situations(draw: st.DrawFn) -> tuple[str, FlowSnapshot, str]:
    lang = draw(st.sampled_from(LANGS))
    slot = draw(st.sampled_from(("zip", "ssn4", "otp", "phone", "card")))
    mode = draw(st.sampled_from(("deterministic", "assisted", "generative")))
    others = draw(st.lists(st.sampled_from([n for n in ("zip", "ssn4", "phone") if n != slot]),
                           unique=True, max_size=2))
    collected = tuple(CollectedRef(name=n, slot_type=POLICY.slot(n).decl.slot_type, scope="current",
                                   at_api_call=0, verified=False, held=True) for n in others)
    if slot == "card":
        held = tuple(draw(st.lists(st.sampled_from(CARDS), unique=True, min_size=1)))
        listed = tuple(draw(st.lists(st.sampled_from(held), unique=True)))
        pending = draw(st.sampled_from((None, "disambiguate", "not_available_many")))
        p = None if pending is None else Pending(pending, "card", candidates=listed, listed=listed)  # type: ignore[arg-type]
        snap = FlowSnapshot(flow="confirm", slot="card", use=collector.use_id("confirm", "card"),
                            collected=collected, owned=frozenset({"card"}), caller_options={"card": held},
                            pending=p, listed={} if p is not None else {"card": listed},
                            modes=_modes(mode))
    else:
        flow = "stepup" if slot in ("ssn4", "otp") else "login"
        snap = FlowSnapshot(flow=flow, slot=slot, use=collector.use_id(flow, slot, keyed=slot == "phone"),
                            collected=collected, modes=_modes(mode))
    return lang, snap, draw(st.one_of(texts(lang), answers(lang, slot)))


@PROPS
@given(situations())
def test_a_claim_is_the_value_the_final_answer_resolves(s):
    lang, snap, text = s
    view = VIEWS[(lang, True)]
    claim = collector.collect_partial(text, snap, view, lang=lang)
    event(f"{snap.slot}: {type(claim).__name__ if claim is not None else 'none'}")
    if not isinstance(claim, Early):
        return
    step = collector.collect(Answer(digits=None, speech=text, lang=lang), snap, view, resolver=Refuses())
    res = step.resolution
    assert (res.match, res.value, res.model) == ("exact", claim.value, "not_called"), (text, res)
    assert res.source in ("speech", "alias", "ordinal")
    if snap.slot == "card":
        assert claim.value in snap.caller_options["card"]


@PROPS
@given(situations())
def test_ambiguity_is_only_a_digit_slots_and_never_a_claim(s):
    lang, snap, text = s
    claim = collector.collect_partial(text, snap, VIEWS[(lang, True)], lang=lang)
    if claim == "ambiguous":
        assert snap.slot != "card"


@PROPS
@given(st.sampled_from(LANGS), st.sampled_from(("zip", "ssn4", "otp", "phone")), st.booleans(), st.data())
def test_a_keypad_only_slot_never_claims(lang, slot, spoken, data):
    flow = "stepup" if slot in ("ssn4", "otp") else "login"
    snap = FlowSnapshot(flow=flow, slot=slot, use=collector.use_id(flow, slot, keyed=slot == "phone"))
    settings_ = POLICY.slot(slot)
    if not gather_input(settings_, spoken).keypad_only:
        settings_ = replace(settings_, keypad_only=True)
    view = VIEWS[(lang, spoken)]
    view = replace(view, policy=replace(view.policy, settings={**view.policy.settings, slot: settings_}))
    assert gather_input(settings_, spoken).keypad_only
    assert collector.collect_partial(data.draw(texts(lang)), snap, view, lang=lang) is None


@PROPS
@given(st.sampled_from(LANGS), st.data())
def test_a_yes_no_slot_never_claims(lang, data):
    snap = FlowSnapshot(flow="confirm", slot="yes_no", use=collector.use_id("confirm", "yes_no"))
    text = data.draw(st.one_of(texts(lang), st.sampled_from(("yes", "no", "sí", "yes please go ahead"))))
    assert collector.collect_partial(text, snap, VIEWS[(lang, True)], lang=lang) is None
