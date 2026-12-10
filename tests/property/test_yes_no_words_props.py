"""The yes/no word lists decide only what they wholly cover.

- An answer made only of listed affirmations and neutral words resolves "yes" from the words,
  with no model call.
- Adding a word no list holds sends the answer on, and adding a denial means the words never give
  "yes". A filler that normalizing drops ("hm") is no word at all.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from owlbank.slots.normalize import NO_WORDS, YES_NO_NEUTRAL, YES_WORDS, normalize, yes_no_speech
from owlbank.slots.resolver import FakeResolver
from tests.unit.test_slots import YES_NO, run

LANGS = {"en": "en-US", "es": "es-US"}
FAMS = st.sampled_from(sorted(LANGS))


@st.composite
def affirming(draw: st.DrawFn, fam: str) -> list[str]:
    """One or more affirmations, with neutral words anywhere among them."""
    yes = draw(st.lists(st.sampled_from(sorted(YES_WORDS[fam])), min_size=1, max_size=3))
    neutral = draw(st.lists(st.sampled_from(sorted(YES_NO_NEUTRAL[fam])), max_size=2))
    order = draw(st.permutations(yes + neutral))
    return list(order)


@settings(max_examples=300, deadline=None)
@given(data=st.data(), fam=FAMS)
def test_listed_affirmations_and_neutral_words_resolve_yes_without_the_model(data: st.DataObject,
                                                                             fam: str) -> None:
    speech = " ".join(data.draw(affirming(fam)))
    fake = FakeResolver()
    r = run(YES_NO, speech=speech, lang=LANGS[fam], resolver=fake)
    assert (r.match, r.value, r.source) == ("exact", "yes", "speech"), speech
    assert fake.calls == []


@settings(max_examples=300, deadline=None)
@given(data=st.data(), fam=FAMS)
def test_a_denial_among_affirmations_is_never_yes_from_the_words(data: st.DataObject, fam: str) -> None:
    seq = data.draw(affirming(fam))
    denial = data.draw(st.sampled_from(sorted(NO_WORDS[fam])))
    at = data.draw(st.integers(0, len(seq)))
    speech = " ".join([*seq[:at], denial, *seq[at:]])
    # A denial can join the words next to it into a longer denial ("no" before "esta bien" is
    # "no esta bien"), which is a plain no; what the words never give is yes.
    assert yes_no_speech(normalize(speech, LANGS[fam]), fam) != "yes", speech


@settings(max_examples=300, deadline=None)
@given(data=st.data(), fam=FAMS)
def test_an_unlisted_word_among_affirmations_sends_the_answer_on(data: st.DataObject, fam: str) -> None:
    vocab = {t for p in YES_WORDS[fam] | NO_WORDS[fam] | YES_NO_NEUTRAL[fam] for t in p.split()}
    seq = data.draw(affirming(fam))
    unknown = data.draw(st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8)
                        .filter(lambda w: w not in vocab and normalize(w, LANGS[fam]) == w))
    at = data.draw(st.integers(0, len(seq)))
    speech = " ".join([*seq[:at], unknown, *seq[at:]])
    fake = FakeResolver()
    r = run(YES_NO, speech=speech, lang=LANGS[fam], resolver=fake)
    assert r.source != "speech", speech
    assert len(fake.calls) == 1
