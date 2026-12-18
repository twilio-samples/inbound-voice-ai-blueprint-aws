"""The golden corpus: every scripted call the slot-collection transcripts are recorded for.

The sequences follow the component scenarios that collect a slot (login, step-up, keyed-in phone
login, the confirm flow's yes/no, the card, corrections, early finish), each in the modes where
its behaviour differs, plus generated inputs per slot type drawn from a fixed seed, so the corpus
is the same on every run. All values are fictional (``data/fixtures.test-factors.json``, the
``+1202555...`` range).

A sequence id names the flow first (``login.``, ``stepup.``, ``keyed.``, ``confirm.``, ``card.``,
``correction.``, ``early.``, ``gen.``) and is the fixture's file name; ids never change once
recorded, so add new sequences rather than renaming.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

from owlbank.slots import ResolverOutput as Out
from tests.component.golden.harness import Sequence, Setup, Step
from tests.component.test_frontdoor_support import LEES, MARIA, NOBODY, OTP, TEST_FACTORS, THOMAS

MODES = ("deterministic", "assisted", "generative")
Z1, S1 = TEST_FACTORS["C-1001"]["zip"], TEST_FACTORS["C-1001"]["ssn4"]
Z2, S2 = TEST_FACTORS["C-1002"]["zip"], TEST_FACTORS["C-1002"]["ssn4"]
Z3, S3 = TEST_FACTORS["C-1003"]["zip"], TEST_FACTORS["C-1003"]["ssn4"]
Z4, S4 = TEST_FACTORS["C-1004"]["zip"], TEST_FACTORS["C-1004"]["ssn4"]
THOMAS_KEYED, LEES_KEYED = THOMAS[2:], LEES[2:]
UNKNOWN_KEYED = ("2025550177", "2025550188")
ANI = {"C-1001": THOMAS, "C-1002": LEES, "C-1003": LEES, "C-1004": MARIA}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
PALABRAS = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
#: Seed of the generated inputs; changing it changes the corpus (rerecord).
SEED = 20261208


# --------------------------------------------------------------------------- step helpers


def incoming(ani: str, trusted: bool = True) -> Step:
    return Step("incoming", {"ani": ani, "trusted": trusted})


def language(digit: str = "") -> Step:
    return Step("language", {"digit": digit})


def keys(digits: str) -> Step:
    return Step("keys", {"digits": digits})


def say(text: str, confidence: str = "0.9") -> Step:
    return Step("say", {"text": text, "confidence": confidence})


def post(route: str, **params: str) -> Step:
    return Step("post", {"route": route, "params": params})


def timeout() -> Step:
    """A Gather that timed out with no input: empty ``Digits`` and ``FinishedOnKey``."""
    return post("@answer", Digits="", FinishedOnKey="")


def pound() -> Step:
    """``#`` alone on the keypad, as Twilio sends it: empty ``Digits``, ``FinishedOnKey=#``."""
    return post("@answer", Digits="", FinishedOnKey="#")


def star() -> Step:
    """A lone ``*``, as Twilio sends it once the Gather times out."""
    return post("@answer", Digits="*", FinishedOnKey="")


def handoff(data: dict[str, Any], tool: str | None = None, args: dict[str, Any] | None = None,
            tool_use_id: str = "tu_1") -> Step:
    return Step("handoff", {"data": data, "tool": tool, "args": args or {}, "tool_use_id": tool_use_id})


def partial(text: str, seq: str = "1") -> Step:
    return Step("partial", {"text": text, "seq": seq})


def final(text: str) -> Step:
    """Twilio's final webhook for the Gather the last partial went to (after an early finish)."""
    return Step("final", {"text": text})


def mutate(**fields: Any) -> Step:
    return Step("mutate", {"fields": fields})


def set_factor(customer: str, name: str, value: str) -> Step:
    return Step("set_factor", {"customer": customer, "name": name, "value": value})


def words(digits: str, lang: str = "en") -> str:
    names = PALABRAS if lang == "es" else WORDS
    return " ".join(names[int(c)] for c in digits)


def start(ani: str = THOMAS, *, trusted: bool = True, lang: str = "") -> list[Step]:
    return [incoming(ani, trusted), language(lang)]


def login(who: str = "C-1001", lang: str = "") -> list[Step]:
    return [*start(ANI[who], lang=lang), keys(TEST_FACTORS[who]["zip"])]


def stepup(tool: str) -> Step:
    return handoff({"reason": "step-up", "tool": tool}, tool="authenticate", args={"tool": tool})


def to_level3(who: str = "C-1001", lang: str = "") -> list[Step]:
    """Verified to level 3 (``make_payment``), nothing pending."""
    return [*login(who, lang), handoff({"reason": "step-up", "tool": "make_payment", "journal": "jr-1"},
                                 tool="authenticate", args={"tool": "make_payment"}),
            keys(TEST_FACTORS[who]["ssn4"]), keys(OTP), mutate(pending_result=None, pending_tool=None)]


def propose(to: str | None = None, amount: str = "25.00", *, absent: bool = False) -> Step:
    args: dict[str, Any] = {"from_account": "checking", "amount": amount}
    if not absent:
        args["to"] = to
    return handoff({"reason": "confirm", "tool": "make_payment", "journal": "jr-2"},
                   tool="make_payment", args=args, tool_use_id="tu_pay")


def seq(id: str, about: str, steps: Iterable[Step], *, secret: Iterable[str] = (), **setup: Any) -> Sequence:
    return Sequence(id=id, about=about, steps=tuple(steps), setup=Setup(**setup), secret=tuple(secret))


# --------------------------------------------------------------------------- login


def _login() -> list[Sequence]:
    out = [
        seq("login.zip_keypad", "Trusted caller ID, ZIP on the keypad, verified.", login()),
        seq("login.zip_spoken_words", "ZIP spoken digit by digit.", [*start(), say(words(Z1))]),
        seq("login.zip_in_sentence", "ZIP digits inside a sentence.", [*start(), say(f"my zip is {Z1}")]),
        seq("login.zip_wrong_then_right", "A wrong ZIP is asked again, then verifies.",
            [*start(), keys("94106"), keys(Z1)]),
        seq("login.zip_wrong_twice", "Two wrong ZIPs: the failed-login welcome.",
            [*start(), keys("94106"), keys("94107")]),
        seq("login.zip_wrong_twice_briefing", "Two wrong ZIPs without Flex.",
            [*start(), keys("94106"), keys("94107")], flex=False),
        seq("login.unclear_then_timeouts", "Too few digits, then silence until the fallback.",
            [*start(), keys("12"), timeout(), timeout()]),
        seq("login.repeat_command", "\"Repeat that\" replays the question.",
            [*start(), say("can you repeat that"), keys(Z1)]),
        seq("login.agent_command", "Asking for an agent at the ZIP prompt escalates.",
            [*start(), say("agent")]),
        seq("login.decline_pound", "Pound declines the ZIP.", [*start(), pound()]),
        seq("login.decline_spoken", "\"Cancel\" declines the ZIP.", [*start(), say("cancel")]),
        seq("login.decline_model", "The model reads a decline.", [*start(), say("I'd rather not say")],
            resolver=(Out(kind="decline"),)),
        seq("login.star_then_pound", "A lone star is asked again; pound then declines.",
            [*start(), star(), pound()]),
        seq("login.spanish_keypad", "Spanish, ZIP on the keypad.", [*start(MARIA, lang="2"), keys(Z4)]),
        seq("login.spanish_spoken", "Spanish, ZIP spoken.", [*start(MARIA, lang="2"), say(words(Z4, "es"))]),
        seq("login.keypad_only_reminder", "Spoken factors off: a spoken ZIP is reminded, keys verify.",
            [*start(), say(words(Z1)), keys(Z1)], config={"accept_spoken_factors": False}),
        seq("login.two_records_distinct_zip", "Two customers on the number; the ZIP picks one.",
            [*start(LEES), keys(Z3)]),
        seq("login.two_records_shared_zip", "Two customers share the ZIP: a disambiguating factor.",
            [set_factor("C-1003", "zip", Z2), *start(LEES), keys(Z2), keys(S2)]),
        seq("login.untrusted_zip_then_ssn", "Untrusted caller ID: ZIP held, then SSN last four.",
            [*start(trusted=False), keys(Z1), keys(S1)]),
        seq("login.untrusted_ssn_spoken", "Untrusted caller ID: SSN last four spoken.",
            [*start(trusted=False), say(words(Z1)), say(words(S1))]),
        seq("login.untrusted_wrong_zip", "Untrusted caller ID with a wrong ZIP: fails after SSN.",
            [*start(trusted=False), keys("98101"), keys(S1)]),
        seq("login.no_match_switch_off", "Unknown caller with the keyed-phone switch off.",
            start(NOBODY), policy={"ani_trust.ask_phone_on_no_match": False}),
        seq("login.lookup_error", "The verify call fails: apology and fallback.",
            [*start(), Step("fail_ops", {"ops": ["verify"]}), keys(Z1)]),
        seq("login.ssn_decline_untrusted", "Untrusted: the SSN declined with pound.",
            [*start(trusted=False), keys(Z1), pound()]),
    ]
    for mode in MODES:
        out += [
            seq(f"login.{mode}.intent_switch", "A question at the ZIP prompt (intent switch).",
                [*start(), say("what are your branch hours on saturday")],
                mode=mode, resolver=(Out(kind="intent_switch"),)),
            seq(f"login.{mode}.zip_inferred_yes", "\"23456, oh, no actually it is 12345\": read back, yes.",
                [set_factor("C-1001", "zip", "12345"), *start(),
                 say("23456, oh, no actually it is 12345"), keys("1")],
                mode=mode, resolver=(Out(kind="inferred", value="12345"),)),
            seq(f"login.{mode}.zip_inferred_no", "An inferred ZIP read back and refused.",
                [set_factor("C-1001", "zip", "12345"), *start(),
                 say("23456, oh, no actually it is 12345"), say("no"), keys(Z1)],
                mode=mode, resolver=(Out(kind="inferred", value="12345"),)),
            seq(f"login.{mode}.model_none", "The model finds nothing: clarify.",
                [*start(), say("hmm let me think about it"), keys(Z1)],
                mode=mode, resolver=(Out(kind="none"),)),
            seq(f"login.{mode}.model_timeout", "The model runs out of time.",
                [*start(), say("it's the one by the bay I think"), keys(Z1)],
                mode=mode, resolver=(Out(kind="none", outcome="timeout"),)),
        ]
    return out


# --------------------------------------------------------------------------- step-up


def _stepup() -> list[Sequence]:
    ssn = [*login(), stepup("change_address")]
    out = [
        seq("stepup.ssn_keypad", "Step-up for a level-2 tool: SSN last four on the keypad.", [*ssn, keys(S1)]),
        seq("stepup.ssn_spoken", "Step-up: SSN last four spoken.", [*ssn, say(words(S1))]),
        seq("stepup.ssn_wrong_then_right", "A wrong SSN last four, then the right one.",
            [*ssn, keys("9999"), keys(S1)]),
        seq("stepup.ssn_decline", "The SSN declined at a step-up.", [*ssn, pound()]),
        seq("stepup.ssn_timeouts", "Silence at the SSN prompt.", [*ssn, timeout(), timeout(), timeout()]),
        seq("stepup.payment_ssn_otp", "Step-up to level 3: SSN, then the texted code.",
            [*login(), stepup("make_payment"), keys(S1), keys(OTP)]),
        seq("stepup.payment_otp_spoken", "The code spoken.",
            [*login(), stepup("make_payment"), keys(S1), say(words(OTP))]),
        seq("stepup.payment_otp_wrong", "A wrong code, then the right one.",
            [*login(), stepup("make_payment"), keys(S1), keys("135792"), keys(OTP)]),
        seq("stepup.payment_otp_decline", "The code declined (\"I didn't get it\").",
            [*login(), stepup("make_payment"), keys(S1), pound()]),
        seq("stepup.spanish_ssn", "Spanish step-up, SSN spoken.",
            [*start(MARIA, lang="2"), keys(Z4), stepup("change_address"), say(words(S4, "es"))]),
        seq("stepup.row1_value_with_request", "\"I want my balance and my last four are 1 1 1 1\".",
            [*ssn, say("I want my balance and my last four are " + " ".join(S1))],
            resolver=(Out(kind="intent_switch"),)),
    ]
    for mode in MODES:
        out += [
            seq(f"stepup.{mode}.ssn_messy", "A messy spoken SSN the model infers (never read back).",
                [*ssn, say("eh, one, hold on... one, one and one")],
                mode=mode, resolver=(Out(kind="inferred", value=S1),)),
            seq(f"stepup.{mode}.ssn_intent_switch", "A value and a question: the placeholder reaches the AI.",
                [*ssn, say(f"yes my last four are {S1}, and what's my balance?")],
                mode=mode, resolver=(Out(kind="intent_switch"),)),
            seq(f"stepup.{mode}.row1_resolver_first", "A value then many words: the model carries it.",
                [*ssn, say(f"my last four are {S1} and I also want my balance please")],
                mode=mode, resolver=(Out(kind="intent_switch", value=S1),)),
            seq(f"stepup.{mode}.row1a_no_value", "No value: an intent switch with the words unchanged.",
                [*ssn, say("actually, can I get my recent transactions")],
                mode=mode, resolver=(Out(kind="intent_switch"),)),
            seq(f"stepup.{mode}.otp_inferred", "The code said messily, inferred by the model.",
                [*login(), stepup("make_payment"), keys(S1), say("it's two four six, uh, eight one three")],
                mode=mode, resolver=(Out(kind="inferred", value=OTP),)),
        ]
    return out


# --------------------------------------------------------------------------- corrections


def _corrections() -> list[Sequence]:
    untrusted = [*start(trusted=False), keys("98101")]
    reask = "nine four one oh five, or so I believe, honestly"
    corr = (Out(kind="correction", slot="zip", value=None), Out(kind="inferred", value=Z1))
    out = []
    for mode in ("assisted", "generative"):
        out.append(seq(f"correction.{mode}.zip_reask_yes", "A ZIP correction at the SSN prompt: re-ask, read back, yes.",
                       [*untrusted, say("wait, my zip code is different"), say(reask), keys("1"), keys(S1)],
                       mode=mode, resolver=corr))
    out += [
        seq("correction.zip_reask_no", "The corrected ZIP read back and refused: the SSN resumes.",
            [*untrusted, say("wait, my zip code is different"), say(reask), keys("2"), keys(S1)], resolver=corr),
        seq("correction.zip_reask_repeat", "A repeat at the corrected ZIP's read-back.",
            [*untrusted, say("wait, my zip code is different"), say(reask), say("sorry, come again"),
             keys("1"), keys(S1)], resolver=(*corr, Out(kind="repeat"))),
        seq("correction.zip_value_direct", "A correction carrying the ZIP: applied, SSN asked again.",
            [*untrusted, say("sorry my zip is actually 94105"), keys(S1)],
            resolver=(Out(kind="correction", slot="zip", value=Z1),)),
        seq("correction.then_otp", "A corrected login, then a step-up through the code.",
            [*untrusted, say("wait, my zip code is different"), say(reask), keys("1"), keys(S1),
             stepup("make_payment"), keys(OTP)], resolver=corr),
        seq("correction.deterministic_unclear", "Deterministic: a correction phrase is only unclear.",
            [*untrusted, say("wait, my zip code is different"), keys(S1)], mode="deterministic"),
    ]
    return out


# --------------------------------------------------------------------------- keyed-in phone login


def _keyed() -> list[Sequence]:
    k = [THOMAS_KEYED, *UNKNOWN_KEYED, LEES_KEYED]
    return [
        seq("keyed.withheld_match", "Withheld caller ID: keyed number, ZIP, SSN last four.",
            [*start("anonymous"), keys(THOMAS_KEYED), keys(Z1), keys(S1)], secret=k),
        seq("keyed.unmatched_ani_match", "Unknown caller ID, then a matching keyed number.",
            [*start(NOBODY), keys(THOMAS_KEYED), keys(Z1), keys(S1)], secret=k),
        seq("keyed.spoken_number", "The number spoken digit by digit.",
            [*start("anonymous"), say(words(THOMAS_KEYED)), keys(Z1), keys(S1)], secret=k),
        seq("keyed.two_misses", "Two unknown numbers: the no-match fallback.",
            [*start(NOBODY), keys(UNKNOWN_KEYED[0]), keys(UNKNOWN_KEYED[1])], secret=k),
        seq("keyed.malformed_then_silence", "Too short, then silence: no-match.",
            [*start("anonymous"), keys("12345"), timeout(), timeout()], secret=k),
        seq("keyed.multiple_match", "A shared number: the untrusted factors pick the customer.",
            [*start("anonymous"), keys(LEES_KEYED), keys(Z3), keys(S3)], secret=k),
        seq("keyed.lookup_error", "The keyed lookup fails.",
            [*start("anonymous"), Step("fail_ops", {"ops": ["ani_lookup"]}), keys(THOMAS_KEYED)], secret=k),
        seq("keyed.decline", "Pound at the number question: no-match at once.",
            [*start("anonymous"), pound()], secret=k),
        seq("keyed.resolver_groups", "\"202, eh 555, what was it 0101\": the model resolves it.",
            [*start("anonymous"), say("Yeah the number is 202, eh 555, what was it 0101")],
            secret=k, resolver=(Out(kind="inferred", value=THOMAS_KEYED),)),
        seq("keyed.then_payment_stepup", "A keyed login, then a level-3 step-up (code to the number on file).",
            [*start("anonymous"), keys(THOMAS_KEYED), keys(Z1), keys(S1), stepup("make_payment"), keys(OTP)],
            secret=k),
        seq("keyed.early_ten_digits", "Ten spoken digits finish the number early.",
            [*start("anonymous"), partial(words(THOMAS_KEYED)), keys(Z1), keys(S1)], secret=k, calls=True),
    ]


# --------------------------------------------------------------------------- confirm (yes/no)


def _confirm() -> list[Sequence]:
    rb = [*to_level3(), propose("purple")]
    out = [
        seq("confirm.yes_keypad", "The payment read back; 1 pays it.", [*rb, keys("1")]),
        seq("confirm.no_keypad", "2 cancels the payment.", [*rb, keys("2")]),
        seq("confirm.yes_spoken", "\"Yes\" pays it.", [*rb, say("yes")]),
        seq("confirm.no_spoken", "\"No thanks\" cancels it.", [*rb, say("no thanks")]),
        seq("confirm.yes_please", "\"Yes please go ahead\".", [*rb, say("yes please go ahead")]),
        seq("confirm.unclear_then_yes", "An unclear answer: \"Please say yes or no\", then yes.",
            [*rb, say("hmm"), keys("1")]),
        seq("confirm.unclear_twice", "Unclear twice: the read-back gives up.", [*rb, say("hmm"), say("well")]),
        seq("confirm.timeout_then_yes", "Silence, then yes.", [*rb, timeout(), keys("1")]),
        seq("confirm.repeat", "\"Say that again\" repeats the read-back.",
            [*rb, say("say that again"), keys("1")], resolver=(Out(kind="repeat"),)),
        seq("confirm.transfer", "A transfer read back and confirmed.",
            [*to_level3(), handoff({"reason": "confirm", "tool": "transfer_funds", "journal": "jr-2"},
                                   tool="transfer_funds", args={"from_account": "checking",
                                                               "to_account": "savings", "amount": "40.00"},
                                   tool_use_id="tu_xfer"), keys("1")]),
        seq("confirm.spanish_yes", "Spanish read-back, \"sí\".",
            [*to_level3(lang="2"), propose("purple"), say("sí")]),
        seq("confirm.spanish_no_keypad", "Spanish read-back, 2.",
            [*to_level3(lang="2"), propose("red"), keys("2")]),
    ]
    for mode in MODES:
        out += [
            seq(f"confirm.{mode}.intent_switch", "\"What's my balance?\" during the read-back.",
                [*rb, say("what's my balance?")], mode=mode, resolver=(Out(kind="intent_switch"),)),
            seq(f"confirm.{mode}.model_yes", "\"Sounds right to me\": a model yes is unclear, asked again.",
                [*rb, say("sounds right to me")], mode=mode, resolver=(Out(kind="none", reply="yes"),)),
            seq(f"confirm.{mode}.card_correction", "\"No, the red one\" during the read-back.",
                [*rb, say("no, the red one"), keys("1")], mode=mode,
                resolver=(Out(kind="correction", slot="card", value="red"),)),
        ]
    return out


# --------------------------------------------------------------------------- the card


def _card() -> list[Sequence]:
    lvl3 = to_level3()
    ask = [*lvl3, propose(absent=True)]
    out = [
        seq("card.named_red", "The card question; \"the red one\"; read back; yes.",
            [*ask, say("the red one"), keys("1")]),
        seq("card.keypad_choice", "The card chosen by key.", [*ask, keys("2"), keys("1")]),
        seq("card.ordinal_second", "\"The second one\".", [*ask, say("the second one"), keys("1")]),
        seq("card.alias_purple", "\"the one that's purple\": exact under the carrier trimming.",
            [*ask, say("the one that's purple"), keys("1")]),
        seq("card.unknown_to_two_cards", "The AI names a card the caller doesn't hold (two cards).",
            [*lvl3, propose("rewards"), say("the purple one"), keys("1")]),
        seq("card.one_card_absent", "One card on file: no question.",
            [*to_level3("C-1002"), propose(absent=True), keys("2")]),
        seq("card.sam_not_available_yes", "Purple for a Rewards-only customer: yes uses Rewards.",
            [*to_level3("C-1002"), propose("purple"), keys("1"), keys("1")]),
        seq("card.sam_not_available_no", "Purple for a Rewards-only customer: no asks the card.",
            [*to_level3("C-1002"), propose("purple"), keys("2"), say("rewards"), keys("2")]),
        seq("card.unclear_twice", "Two unclear card answers.", [*ask, say("umm"), say("the blue one"), say("green")]),
        seq("card.keypad_only", "A keypad-only card: the keypad menu.",
            [*ask, say("the red one"), keys("1"), keys("1")], policy={"slots.card": {"keypad_only": True}}),
        seq("card.correction_not_named", "The model's card correction the caller didn't name: re-asked.",
            [*lvl3, propose("purple"), say("no, the other one"), say("the scarlet one"), keys("1")],
            resolver=(Out(kind="correction", slot="card", value="red"), Out(kind="inferred", value="red"))),
        seq("card.reask_ambiguous_then_name", "At the card re-ask: ambiguous, then a name.",
            [*lvl3, propose("purple"), say("no, the other card"), say("the OwlBank card"), say("the red one"),
             keys("1")],
            resolver=(Out(kind="correction", slot="card", value=None),
                      Out(kind="ambiguous", candidates=("red", "purple")))),
        seq("card.model_yes_to_confirmation", "A model yes to \"Did you mean ...?\" is unclear.",
            [*ask, say("the violet one"), say("go with that"), say("yes"), keys("1")],
            resolver=(Out(kind="inferred", value="purple"), Out(kind="none", reply="yes"))),
        seq("card.spanish_named", "Spanish card question, \"la roja\".",
            [*to_level3(lang="2"), propose(absent=True), say("la roja"), keys("1")]),
    ]
    gen = "You'd like the {option:purple}, right?"
    amb = "Sure, the {option:red} or the {option:purple}?"
    na = "No {option:purple} here; shall I use your {option:rewards}?"
    for mode in MODES:
        out += [
            seq(f"card.{mode}.inferred_confirm_yes", "\"The violet one\": inferred, confirmed, yes.",
                [*ask, say("the violet one"), say("yes"), keys("1")], mode=mode,
                resolver=(Out(kind="inferred", value="purple", say=gen, say_lang="en-US"),)),
            seq(f"card.{mode}.ambiguous", "\"The OwlBank card\": disambiguated over the caller's cards.",
                [*ask, say("the OwlBank card"), say("the red one"), keys("1")], mode=mode,
                resolver=(Out(kind="ambiguous", candidates=("red", "purple"), say=amb, say_lang="en-US"),)),
            seq(f"card.{mode}.no_i_meant_red", "\"No, I meant the red one\" to \"Did you mean purple?\".",
                [*ask, say("the violet one"), say("no, I meant the red one"), keys("1")], mode=mode,
                resolver=(Out(kind="inferred", value="purple"), Out(kind="exact", value="red"))),
            seq(f"card.{mode}.lilac_not_on_file", "\"The lilac card\" from Sam: not available.",
                [*to_level3("C-1002"), propose("purple"), keys("2"), say("the lilac card"), keys("1")],
                mode=mode, resolver=(Out(kind="exact", value="purple", say=na, say_lang="en-US"),)),
            seq(f"card.{mode}.generated_rejected", "A generated question naming a card not allowed: template.",
                [*ask, say("the violet one"), keys("1")], mode=mode,
                resolver=(Out(kind="inferred", value="purple", say="Did you want the {option:rewards}?",
                              say_lang="en-US"),)),
        ]
    return out


# --------------------------------------------------------------------------- early finish


def _early() -> list[Sequence]:
    ask = [*to_level3(), propose(absent=True)]
    return [
        seq("early.zip_words", "Five spoken ZIP digits finish the Gather early.",
            [*start(), partial(words(Z1))], calls=True),
        seq("early.zip_partial_then_final", "An early ZIP, then Twilio's final webhook replays it.",
            [*start(), partial(words(Z1)), final(words(Z1))], calls=True),
        seq("early.zip_incomplete_partial", "An incomplete partial waits for the final result.",
            [*start(), partial("nine four"), say(words(Z1))], calls=True),
        seq("early.ssn_words", "An SSN last four finishes early at the step-up.",
            [*login(), stepup("change_address"), partial(words(S1))], calls=True),
        seq("early.card_red", "\"Red\" finishes the card question early.",
            [*ask, partial("red"), keys("1")], calls=True),
        seq("early.card_ambiguous_waits", "\"The OwlBank card\" waits for the final result.",
            [*ask, partial("the OwlBank card"), say("the purple one"), keys("1")], calls=True),
        seq("early.card_disambiguation_ordinal", "An ordinal finishes the disambiguation early.",
            [*ask, say("the OwlBank card"), partial("the second one"), keys("1")],
            resolver=(Out(kind="ambiguous", candidates=("red", "purple")),), calls=True),
        seq("early.off_without_updater", "No call updater: today's Gather, no partials.",
            [*start(), keys(Z1)]),
    ]


# --------------------------------------------------------------------------- generated, per type


def _generated() -> list[Sequence]:
    """Inputs drawn per slot type from :data:`SEED`: digit strings of the right and wrong length,
    keyed or spoken; yes/no wordings; card wordings."""
    rng = random.Random(SEED)
    out: list[Sequence] = []

    def digits(n: int) -> str:
        return "".join(rng.choice("0123456789") for _ in range(n))

    def form(value: str) -> Step:
        how = rng.choice(("keys", "words", "sentence"))
        if how == "keys":
            return keys(value)
        if how == "words":
            return say(words(value))
        return say(f"sure it's {value}")

    for i in range(6):
        n = rng.choice((5, 5, 4, 6, 3))
        v = digits(n)
        out.append(seq(f"gen.zip.{i}", f"Generated ZIP-like input ({n} digits).",
                       [*start(), form(v), keys(Z1)], mode=rng.choice(MODES)))
    for i in range(4):
        n = rng.choice((4, 4, 3, 5))
        v = digits(n)
        out.append(seq(f"gen.ssn4.{i}", f"Generated SSN-like input ({n} digits) at a step-up.",
                       [*login(), stepup("change_address"), form(v), keys(S1)], secret=[v],
                       mode=rng.choice(MODES)))
    for i in range(3):
        n = rng.choice((6, 6, 5))
        v = digits(n)
        out.append(seq(f"gen.otp.{i}", f"Generated code-like input ({n} digits).",
                       [*login(), stepup("make_payment"), keys(S1), form(v), keys(OTP)], secret=[v],
                       mode=rng.choice(MODES)))
    for i in range(3):
        n = rng.choice((10, 10, 9))
        v = "202555" + digits(n - 6)
        out.append(seq(f"gen.phone.{i}", f"Generated keyed number ({n} digits).",
                       [*start("anonymous"), form(v), timeout()], secret=[v, THOMAS_KEYED],
                       mode=rng.choice(MODES)))
    yes_no = ["yes", "yeah", "yes please", "correct", "no", "nope", "no thanks", "that's wrong",
              "maybe", "1", "2", "9"]
    for i in range(6):
        w = rng.choice(yes_no)
        step = keys(w) if w.isdigit() else say(w)
        out.append(seq(f"gen.yes_no.{i}", f"Generated read-back answer: {w!r}.",
                       [*to_level3(), propose("red"), step], mode=rng.choice(MODES)))
    cards = ["red", "the red one", "purple", "the purple card", "second", "the first one",
             "rewards", "blue", "the red card please", "1", "3"]
    for i in range(6):
        w = rng.choice(cards)
        step = keys(w) if w.isdigit() else say(w)
        out.append(seq(f"gen.choice.{i}", f"Generated card answer: {w!r}.",
                       [*to_level3(), propose(absent=True), step, keys("2")], mode=rng.choice(MODES)))
    return out


SEQUENCES: tuple[Sequence, ...] = (
    *_login(), *_stepup(), *_corrections(), *_keyed(), *_confirm(), *_card(), *_early(), *_generated())

BY_ID = {s.id: s for s in SEQUENCES}
assert len(BY_ID) == len(SEQUENCES), "duplicate sequence id"
