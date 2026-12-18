"""A slot's ``endOfInputS`` sets both Gather timeouts; without it the timeout class decides.

The type's Gather settings carry a timeout class (``speech`` for a spoken answer, ``confirm`` for a
yes/no) that the front door maps to its deployment timeouts, and a slot's ``endOfInputS`` that
overrides both ``timeout`` and ``speechTimeout`` (keypad input with no digit count ends on
``timeout``). Checked on rendered TwiML (a spoken and a keypad-only ZIP), on the config's mapping,
and on every registered type's Gather settings.
"""

from __future__ import annotations

from typing import Any

import pytest

from lambdas.frontdoor.app import FrontDoorConfig
from owlbank.slots.collector import GatherSpec
from owlbank.slots.types import Decl
from owlbank.slots.types.registry import REGISTRY, SLOT_TYPES
from tests.component.test_frontdoor_early_digits import gather_of
from tests.component.test_frontdoor_support import THOMAS, build, sid


def _zip_waits(seconds: int | None, *, keypad_only: bool = False):
    def edit(doc: dict[str, Any]) -> None:
        if seconds is not None:
            doc["factors"]["zip"]["endOfInputS"] = seconds
        if keypad_only:
            doc["slots"]["zip"]["keypad_only"] = True
    return edit


def test_without_end_of_input_the_speech_class_uses_the_deployment_timeouts():
    h = build(policy_edit=_zip_waits(None), config_kw={"speech_timeout_s": 4, "factor_timeout_s": 6})
    g = gather_of(h.start(sid(1), THOMAS))
    assert (g.get("timeout"), g.get("speechTimeout"), g.get("numDigits")) == ("6", "4", "5")


@pytest.mark.parametrize("seconds", [1, 7, 30])
def test_end_of_input_overrides_both_timeouts_of_a_spoken_gather(seconds):
    h = build(policy_edit=_zip_waits(seconds), config_kw={"speech_timeout_s": "auto", "factor_timeout_s": 6})
    g = gather_of(h.start(sid(2), THOMAS))
    assert (g.get("timeout"), g.get("speechTimeout"), g.get("numDigits")) == (str(seconds), str(seconds), "5")
    # A whole number of seconds keeps the catalog's speech model ("auto" would drop it).
    assert g.get("speechModel")


def test_end_of_input_sets_the_timeout_of_a_keypad_only_gather():
    h = build(policy_edit=_zip_waits(9, keypad_only=True), config_kw={"factor_timeout_s": 3})
    g = gather_of(h.start(sid(3), THOMAS))
    assert (g.get("input"), g.get("timeout"), g.get("speechTimeout")) == ("dtmf", "9", None)


def test_the_timeout_classes_map_to_the_deployment_config():
    cfg = FrontDoorConfig(relay_ws_url="wss://relay.example/ws", factor_timeout_s=5, speech_timeout_s=3,
                          confirm_speech_timeout_s="auto")
    assert cfg.gather_timeouts(GatherSpec()) == (5, 3)
    assert cfg.gather_timeouts(GatherSpec(timeout_class="confirm")) == (5, "auto")
    assert cfg.gather_timeouts(GatherSpec(timeout_class="factor")) == (5, 5)
    for cls in ("factor", "speech", "confirm"):
        assert cfg.gather_timeouts(GatherSpec(timeout_class=cls, end_of_input_s=8)) == (8, 8)


@pytest.mark.parametrize("slot_type", SLOT_TYPES)
def test_every_type_passes_end_of_input_to_its_gather(slot_type):
    for seconds in (None, 4):
        spec = REGISTRY[slot_type].gather(Decl(slot_type, end_of_input_s=seconds))
        assert spec.end_of_input_s == seconds
