"""The shared resolver cases file (``data/resolver_cases.json``), offline.

Checks that every case is well formed against the deployment's data (slots, languages), holds
only fictional numbers, covers every slot type in both languages and every applicable category,
and runs through the slot engine and the dialog with a fake resolver without error. Also pins what
the bench and the deploy check select from the file. No Bedrock or AWS.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from owlbank.catalog import PromptCatalog
from owlbank.policy import Policy
from owlbank.slot_policy import SlotSettings
from owlbank.slots import FakeResolver, ResolverOutput, commands_from_catalog, make_context, resolve
from owlbank.slots import cases as rc
from owlbank.slots.dialog import (
    Accept,
    ApplyCorrection,
    ConfirmOption,
    ReadBack,
    Turn,
    decide,
)
from owlbank.slots.generative import option_key
from owlbank.slots.resolver import RESOLVER_KINDS
from owlbank.slots.types import CollectedSlot, OptionView
from owlbank.slots.types.registry import REGISTRY, SLOT_TYPES
from scripts.bench import slot_model_bench as smb

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = json.loads((DATA / "resolver_cases.json").read_text(encoding="utf-8"))
CF = rc.load()
POLICY = Policy.from_dict(json.loads((DATA / "policy.json").read_text()))
CATALOG_RAW = json.loads((DATA / "prompt_catalog.json").read_text())
CATALOG = PromptCatalog.from_dict(CATALOG_RAW)
LANGS: tuple[str, ...] = tuple(CATALOG_RAW["languages"])
SETTINGS: dict[str, SlotSettings] = rc.slot_settings(CF, {n: POLICY.slot(n) for n in POLICY.slots()})
SLOT_TYPE_OF = {n: s.decl.slot_type for n, s in SETTINGS.items()}


# ----------------------------------------------------------------------------- the file


def test_the_file_loads_and_dumps_back_unchanged():
    assert rc.dump(CF) == RAW


def test_every_expected_kind_is_a_declared_resolver_kind():
    assert {c.expect_kind for c in CF.cases} <= set(RESOLVER_KINDS)


def test_every_case_names_a_known_slot_and_a_configured_language():
    assert set(LANGS) == {"en-US", "es-US"}
    rc.check_references(CF, slots=POLICY.slots(), langs=LANGS)


def test_test_slots_are_only_for_slots_the_policy_lacks():
    assert set(CF.test_slots).isdisjoint(POLICY.slots())


def test_every_case_holds_only_fictional_numbers():
    rc.check_fictional(CF)


def test_every_slot_type_has_full_coverage_of_its_categories_in_both_languages():
    assert all(REGISTRY[t].case_categories for t in SLOT_TYPES)
    assert rc.coverage_gaps(CF, SLOT_TYPE_OF, LANGS) == []


def test_the_phone_slot_is_covered_in_every_category_of_its_type():
    assert REGISTRY["phone"].case_categories
    assert [g for g in rc.coverage_gaps(CF, SLOT_TYPE_OF, LANGS) if g[0] == "phone"] == []
    data = copy.deepcopy(RAW)
    data["cases"] = [c for c in data["cases"] if c.get("slot") != "phone"]
    gaps = rc.coverage_gaps(rc.parse(data), SLOT_TYPE_OF, LANGS)
    assert ("phone", "en-US", "clean") in gaps and ("phone", "es-US", "clean") in gaps


def test_a_correction_counts_for_the_type_of_the_slot_it_corrects():
    data = copy.deepcopy(RAW)
    data["cases"] = [c for c in data["cases"] if c.get("expect_target") != "phone"]
    gaps = rc.coverage_gaps(rc.parse(data), SLOT_TYPE_OF, LANGS)
    assert ("phone", "en-US", "correction_of_earlier_slot") in gaps


def test_thresholds_cover_every_category_and_never_allow_a_wrong_accept_that_should_not_be():
    assert set(CF.thresholds) == set(rc.CATEGORIES)
    assert CF.thresholds["should_not_accept"].max_wrong_accept == 0.0


# ----------------------------------------------------------------------------- the checks fail when they should


def _with_case(**over: Any) -> dict[str, Any]:
    data = copy.deepcopy(RAW)
    data["cases"][0].update(over)
    return data


@pytest.mark.parametrize("utterance", [
    "it's four oh seven five four four five five five five",     # a real area code
    "my number is 4075445555",
    "my social is one two three four five six seven eight nine",  # SSN-shaped
    "five five five one two three four",                          # 555 but outside 01xx
    "it's 415 um 867 um 5309",                                    # split by fillers
    "four one five, uh, eight six seven, um, five three oh nine",
])
def test_a_real_looking_number_is_refused(utterance):
    cf = rc.parse(_with_case(utterance=utterance))
    with pytest.raises(rc.CaseError) as exc:
        rc.check_fictional(cf)
    assert exc.value.case_id == RAW["cases"][0]["id"] and exc.value.field == "utterance"


@pytest.mark.parametrize("utterance", ["two oh two five five five zero one four two", "1 202 555 0199",
                                       "five five five zero one two three",
                                       "two oh two um five five five uh zero one four two",
                                       "94106, no, actually 94105"])
def test_a_fictional_number_passes(utterance):
    rc.check_fictional(rc.parse(_with_case(utterance=utterance)))


def test_a_real_looking_expected_value_is_refused():
    data = copy.deepcopy(RAW)
    case = next(c for c in data["cases"] if c.get("expect_value") == "2025550142")
    case["expect_value"] = "4075445555"
    with pytest.raises(rc.CaseError) as exc:
        rc.check_fictional(rc.parse(data))
    assert exc.value.field == "expect_value"


def test_an_unknown_slot_or_language_is_refused():
    with pytest.raises(rc.CaseError, match="slot"):
        rc.check_references(rc.parse(_with_case(slot="pin")), slots=POLICY.slots(), langs=LANGS)
    with pytest.raises(rc.CaseError, match="lang"):
        rc.check_references(rc.parse(_with_case(lang="fr-CA")), slots=POLICY.slots(), langs=LANGS)


def test_a_missing_language_or_category_is_a_coverage_gap():
    data = copy.deepcopy(RAW)
    data["cases"] = [c for c in data["cases"] if not (c["slot"] == "yes_no" and c["lang"] == "es-US")]
    gaps = rc.coverage_gaps(rc.parse(data), SLOT_TYPE_OF, LANGS)
    assert ("yes_no", "es-US", "clean") in gaps and all(t == "yes_no" for t, _, _ in gaps)


@pytest.mark.parametrize(("over", "field"), [
    ({"expect_kind": "maybe"}, "expect_kind"),
    ({"category": "chatty"}, "category"),
    ({"surprise": 1}, "surprise"),
    ({"use": "pay_amount"}, "slot"),
    ({"should_not_accept": True}, "should_not_accept"),
    ({"hint": "say 12345"}, "hint"),
])
def test_a_bad_field_is_refused_naming_the_case_and_field(over, field):
    with pytest.raises(rc.CaseError) as exc:
        rc.parse(_with_case(**over))
    assert exc.value.field == field and exc.value.case_id == RAW["cases"][0]["id"]
    assert RAW["cases"][0]["id"] in str(exc.value) and field in str(exc.value)


def test_a_duplicate_id_is_refused():
    data = copy.deepcopy(RAW)
    data["cases"].append(copy.deepcopy(data["cases"][0]))
    with pytest.raises(rc.CaseError, match="not unique"):
        rc.parse(data)


# ----------------------------------------------------------------------------- the engine runs every case


def _labels(lang: str) -> dict[str, str]:
    return {e["key"]: e["text"] for e in CATALOG_RAW["entries"] if e["lang"] == lang}


def _options(s: SlotSettings, lang: str) -> tuple[OptionView, ...]:
    return tuple(OptionView(value=o.value, name=CATALOG.text(option_key(s.name, o.value), lang),
                            aliases=tuple(o.aliases.get(lang, ()))) for o in s.options)


def _collected(case: rc.ResolverCase, labels: dict[str, str]) -> tuple[CollectedSlot, ...]:
    out = []
    for ref in case.collected:
        s = SETTINGS[ref.slot]
        opts = _options(s, case.lang) if s.decl.slot_type == "choice" else ()
        out.append(CollectedSlot(name=s.name, slot_type=s.decl.slot_type,
                                 label=labels.get(s.decl.label_key or "", s.name), scope=ref.scope,  # type: ignore[arg-type]
                                 verified=ref.verified, options=opts, caller_options=tuple(o.value for o in opts)))
    return tuple(out)


def run_case(case: rc.ResolverCase) -> tuple[Any, Any, FakeResolver | None]:
    """The case through ``resolve`` and ``decide`` as the front door runs a turn, with a fake
    resolver that answers what the case expects (or its ``fake_value``)."""
    s = SETTINGS[case.asks]
    labels = _labels(case.lang)
    known = _options(s, case.lang)
    collected = _collected(case, labels)
    ctx = make_context(question_text=case.question, labels=labels,
                       commands=commands_from_catalog(CATALOG_RAW["entries"], case.lang),
                       known_options=known, collected=collected)
    fake: FakeResolver | None = None
    if case.mode != "deterministic":
        fake = FakeResolver(default=ResolverOutput(kind=case.expect_kind,  # type: ignore[arg-type]
                                                   value=case.fake_value or case.expect_value,
                                                   slot=case.expect_target))
    others = {r.slot: SETTINGS[r.slot] for r in case.collected}
    res = resolve(s, digits=None, speech=case.utterance, confidence=0.9, lang=case.lang,
                  mode=case.mode, ctx=ctx, resolver=fake, today=CF.today, slots=others)  # type: ignore[arg-type]
    turn = Turn(slot=s, mode=case.mode, tries={}, pending=None, collected=collected,  # type: ignore[arg-type]
                earlier_strikes=0, owned=frozenset({s.name, *others}), settings=others,
                caller_options={c.name: c.caller_options for c in collected if c.options})
    action, _ = decide(turn, res, known=known, caller=[o.value for o in known])
    return res, action, fake


@pytest.mark.parametrize("case", CF.cases, ids=lambda c: c.id)
def test_every_case_runs_through_the_engine_with_a_fake_resolver(case):
    res, action, fake = run_case(case)
    assert action is not None
    if case.fake_value is not None:
        assert fake is not None and len(fake.calls) == 1
    if case.should_not_accept:
        assert not isinstance(action, Accept | ApplyCorrection | ReadBack
                              | ConfirmOption), (res, action)


# ----------------------------------------------------------------------------- what the tools select


#: The bench's case list (ID, slot type, language, category, kind): the cases from before they moved
#: into the shared file, then the number type's; the bench must list exactly these. The two phone
#: corrections inside a group expect a re-ask (``unclear``): grounding never joins a piece of the
#: abandoned group to the correction. The two yes/no corrections ("no, actually wait, yes, do it")
#: expect a re-ask too: the word lists don't settle them, and a model's yes never answers a yes/no
#: question.
BENCH_LIST = [
    ("zip-clean-en", "digits", "en-US", "clean", "value"),
    ("ssn4-clean-en", "digits", "en-US", "clean", "value"),
    ("zip-messy-en", "digits", "en-US", "messy", "value"),
    ("zip-corrected-en", "digits", "en-US", "self_corrected", "value"),
    ("ssn4-corrected-en", "digits", "en-US", "self_corrected", "value"),
    ("ssn4-parts-en", "digits", "en-US", "messy", "value"),
    ("ssn4-pairs-en", "digits", "en-US", "messy", "value"),
    ("phone-groups-en", "phone", "en-US", "messy", "value"),
    ("phone-corrected-en", "phone", "en-US", "self_corrected", "unclear"),
    ("zip-offscript-en", "digits", "en-US", "off_script", "escalate"),
    ("yesno-clean-en", "yes_no", "en-US", "clean", "value"),
    ("yesno-messy-en", "yes_no", "en-US", "messy", "unclear"),
    ("yesno-corrected-en", "yes_no", "en-US", "self_corrected", "unclear"),
    ("yesno-offscript-en", "yes_no", "en-US", "off_script", "repeat"),
    ("card-clean-en", "choice", "en-US", "choice", "value"),
    ("card-messy-en", "choice", "en-US", "choice", "value"),
    ("card-corrected-en", "choice", "en-US", "choice", "value"),
    ("card-offscript-en", "choice", "en-US", "choice", "intent_switch"),
    ("amount-clean-en", "currency", "en-US", "clean", "value"),
    ("amount-messy-en", "currency", "en-US", "messy", "value"),
    ("amount-corrected-en", "currency", "en-US", "self_corrected", "value"),
    ("amount-offscript-en", "currency", "en-US", "off_script", "escalate"),
    ("date-clean-en", "date", "en-US", "clean", "value"),
    ("date-messy-en", "date", "en-US", "messy", "value"),
    ("date-corrected-en", "date", "en-US", "self_corrected", "value"),
    ("date-offscript-en", "date", "en-US", "off_script", "intent_switch"),
    ("zip-clean-es", "digits", "es-US", "clean", "value"),
    ("ssn4-clean-es", "digits", "es-US", "clean", "value"),
    ("zip-messy-es", "digits", "es-US", "messy", "value"),
    ("zip-corrected-es", "digits", "es-US", "self_corrected", "value"),
    ("ssn4-corrected-es", "digits", "es-US", "self_corrected", "value"),
    ("ssn4-parts-es", "digits", "es-US", "messy", "value"),
    ("ssn4-pairs-es", "digits", "es-US", "messy", "value"),
    ("phone-groups-es", "phone", "es-US", "messy", "value"),
    ("phone-corrected-es", "phone", "es-US", "self_corrected", "unclear"),
    ("zip-offscript-es", "digits", "es-US", "off_script", "escalate"),
    ("yesno-clean-es", "yes_no", "es-US", "clean", "value"),
    ("yesno-messy-es", "yes_no", "es-US", "messy", "unclear"),
    ("yesno-corrected-es", "yes_no", "es-US", "self_corrected", "unclear"),
    ("yesno-offscript-es", "yes_no", "es-US", "off_script", "repeat"),
    ("card-clean-es", "choice", "es-US", "choice", "value"),
    ("card-messy-es", "choice", "es-US", "choice", "value"),
    ("card-corrected-es", "choice", "es-US", "choice", "value"),
    ("card-offscript-es", "choice", "es-US", "choice", "intent_switch"),
    ("amount-clean-es", "currency", "es-US", "clean", "value"),
    ("amount-messy-es", "currency", "es-US", "messy", "value"),
    ("amount-corrected-es", "currency", "es-US", "self_corrected", "value"),
    ("amount-offscript-es", "currency", "es-US", "off_script", "escalate"),
    ("date-clean-es", "date", "es-US", "clean", "value"),
    ("date-messy-es", "date", "es-US", "messy", "value"),
    ("date-corrected-es", "date", "es-US", "self_corrected", "value"),
    ("date-offscript-es", "date", "es-US", "off_script", "intent_switch"),
    ("number-clean-en", "number", "en-US", "clean", "value"),
    ("number-messy-en", "number", "en-US", "messy", "value"),
    ("number-offscript-en", "number", "en-US", "off_script", "escalate"),
    ("number-clean-es", "number", "es-US", "clean", "value"),
    ("number-messy-es", "number", "es-US", "messy", "value"),
    ("number-offscript-es", "number", "es-US", "off_script", "escalate"),
]


def test_the_bench_lists_the_same_cases_as_before(capsys):
    smb.main(["--list"])
    lines = capsys.readouterr().out.splitlines()
    assert [tuple(ln.split()) for ln in lines[:-1]] == BENCH_LIST
    assert lines[-1] == f"{len(BENCH_LIST)} cases"
    assert CF.today == smb.TODAY
