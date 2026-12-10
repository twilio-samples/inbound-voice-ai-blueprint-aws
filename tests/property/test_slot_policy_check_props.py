"""Properties of the one slot config validator, :func:`owlbank.slot_policy.check`:

* For generated slot items (factor and non-factor, any field good or bad) and ``slot_resolution``
  items, strict parsing, lenient loading and the admin write agree on validity: strict raises
  exactly when :func:`check` lists an issue, and its first; lenient reports one error per issue,
  in the same order; ``PUT /slots/{name}`` answers 400 exactly when the proposed item has an issue,
  listing every one. A valid item loads leniently as it parses strictly.
* A ``digits`` slot's constraints are refused exactly when contradictory or malformed (a length
  with a range, a non-positive or non-integer value, ``minLength`` above ``maxLength``); only an
  exact length asks the Gather for a digit count; ``endOfInputS`` gives both Gather timeouts.
"""

from __future__ import annotations

import copy
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lambdas.admin_api.app import AdminApi, Deps
from owlbank.slot_policy import (
    CONFIRM_POLICIES,
    FLOWS,
    MODES,
    RESOLUTION_ITEM,
    SETTING_FIELDS,
    SlotPolicyError,
    check,
    load_slot,
    load_slot_resolution,
    parse_slot,
    parse_slot_resolution,
)
from owlbank.slots.types.registry import REGISTRY, SLOT_TYPES
from owlbank.store import MemoryStore
from tests.admin_api_fakes import POOL_ID, Clock, FakeCognito, call, claims, seeded_store

_junk = st.one_of(st.none(), st.booleans(), st.integers(-2, 12), st.floats(-1, 3, allow_nan=False),
                  st.text(max_size=4), st.lists(st.integers(0, 3), max_size=2),
                  st.dictionaries(st.sampled_from(["mode", "x"]), st.sampled_from(["assisted", 1]), max_size=2))


def _maybe(good: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    """Mostly a good value, sometimes anything."""
    return st.one_of(good, good, good, _junk)


_constraint_values = st.one_of(st.integers(-1, 12), st.text(alphabet="0123456789-abUSDE", max_size=10),
                               st.booleans(), st.floats(0, 12, allow_nan=False),
                               st.sampled_from(["2026-01-05", "2027-12-31", "USD", "EUR", "10.50"]))
_constraints = st.dictionaries(
    st.sampled_from(["length", "minLength", "maxLength", "min", "max", "currency", "options", "size"]),
    _constraint_values, max_size=3)
_options = st.lists(st.fixed_dictionaries({"value": _maybe(st.sampled_from(["red", "gold", "teal"]))},
                                          optional={"dtmf": _maybe(st.sampled_from(list("123"))),
                                                    "aliases": _maybe(st.just({"en-US": ["ruby"]}))}),
                    max_size=3)
_settings = {f: _maybe(st.booleans()) for f in SETTING_FIELDS}
_phase2 = {"mode": _maybe(st.sampled_from(MODES)), "confirm": _maybe(st.sampled_from(CONFIRM_POLICIES)),
           "declinable": _maybe(st.booleans())}
_shape = {"constraints": st.one_of(_constraints, _junk), "labelKey": _maybe(st.just("label.x")), "maxRetries": _maybe(st.integers(0, 3)),
          "endOfInputS": _maybe(st.integers(1, 5))}

non_factor_items = st.fixed_dictionaries(
    {"slotType": _maybe(st.sampled_from(SLOT_TYPES))},
    optional={**_settings, **_phase2, **_shape, "flow": _maybe(st.sampled_from(FLOWS)), "options": _options,
              "colour": st.just("x")})
factor_items = st.fixed_dictionaries({}, optional={**_settings, **_phase2, "constraints": st.just({}),
                                                   "options": _options})
factor_defs = st.fixed_dictionaries({"slotType": _maybe(st.sampled_from(SLOT_TYPES))}, optional=_shape)

slot_cases = st.one_of(
    st.tuples(st.just("acct"), st.one_of(non_factor_items, non_factor_items, non_factor_items, _junk),
              st.none()),
    st.tuples(st.just("zip"), st.one_of(factor_items, factor_items, factor_items, _junk), factor_defs),
)


@given(case=slot_cases)
@settings(max_examples=400)
def test_strict_lenient_and_check_agree_on_a_slot_item(case: tuple[str, Any, Any]) -> None:
    name, raw, factor_def = case
    issues = check(raw, item=f"slot#{name}", factor_def=factor_def, registry=REGISTRY, catalog=None)
    loaded, errors = load_slot(name, raw, factor_def=factor_def)
    assert [(e.field, e.mode_invalid) for e in errors] == [(i.field, i.mode_invalid) for i in issues]
    try:
        strict = parse_slot(name, raw, factor_def=factor_def)
    except SlotPolicyError as exc:
        assert issues and (exc.field, exc.message) == (issues[0].field, issues[0].message)
    else:
        assert issues == [] and loaded == strict


resolution_items = st.one_of(
    _junk,
    st.fixed_dictionaries({}, optional={
        "default_mode": _maybe(st.sampled_from(MODES)),
        "flows": _maybe(st.dictionaries(st.one_of(st.sampled_from(FLOWS), st.sampled_from(FLOWS), st.text(max_size=4)),
                                        _maybe(st.builds(lambda m: {"mode": m}, _maybe(st.sampled_from(MODES)))),
                                        max_size=3)),
        "generative_enabled": _maybe(st.booleans()),
        "resolver_budget_ms": _maybe(st.integers(400, 4100)),
        "ceiling": st.just("generative"),
    }),
)


@given(raw=resolution_items)
def test_strict_lenient_and_check_agree_on_slot_resolution(raw: Any) -> None:
    issues = check(raw, item=RESOLUTION_ITEM, registry=REGISTRY, catalog=None)
    loaded, errors = load_slot_resolution(raw)
    assert [(e.field, e.mode_invalid) for e in errors] == [(i.field, i.mode_invalid) for i in issues]
    try:
        strict = parse_slot_resolution(raw)
    except SlotPolicyError as exc:
        assert issues and exc.field == issues[0].field
    else:
        assert issues == [] and loaded == strict


# --------------------------------------------------------------------------- admin mode

_SEED = seeded_store()
EDITOR = claims(["admin-editor"])


def _fresh() -> MemoryStore:
    store = MemoryStore()
    store._tables = copy.deepcopy(_SEED._tables)
    return store


def _api(store: MemoryStore) -> AdminApi:
    clock = Clock()
    return AdminApi(Deps(store=store, cognito=FakeCognito(), user_pool_id=POOL_ID, retention_days=90,
                         clock=clock, suffix=clock.suffix, accept_spoken_factors=True,
                         slot_mode_ceiling="assisted"))  # type: ignore[arg-type]


#: Stored constraints: the store keeps no floats.
_stored_constraints = st.dictionaries(
    st.sampled_from(["length", "minLength", "maxLength", "min", "max", "size"]),
    st.one_of(st.integers(-1, 12), st.text(alphabet="0123456789-ab", max_size=4), st.booleans()), max_size=3)
_put_bodies = st.fixed_dictionaries({}, optional={**_settings, "mode": _maybe(st.sampled_from(MODES)),
                                                  "confirm": _maybe(st.sampled_from(CONFIRM_POLICIES))})


@given(name=st.sampled_from(["yes_no", "phone", "zip"]), body=_put_bodies.filter(bool),
       stored=st.one_of(st.none(), _stored_constraints))
@settings(max_examples=150, suppress_health_check=[HealthCheck.too_slow])
def test_the_admin_write_refuses_exactly_what_strict_parsing_refuses(name: str, body: dict[str, Any],
                                                                      stored: dict[str, Any] | None) -> None:
    store = _fresh()
    meta = store.get("policy", {"pk": "meta"})
    assert meta is not None
    factor_def = (meta.get("factors") or {}).get(name)
    item = store.get("policy", {"pk": f"slot#{name}"})
    assert item is not None
    if stored is not None and factor_def is None:  # a stored constraint, good or bad, on a non-factor
        item = {**item, "constraints": stored}
        store.put("policy", item)
    rev = item.get("rev", 0)
    status, out = call(_api(store), "PUT", f"/slots/{name}", {"rev": rev, **body}, who=EDITOR)
    raw = {k: v for k, v in item.items() if k not in ("pk", "rev")}
    loaded, _ = load_slot(name, raw, factor_def=factor_def)
    filled = {f: getattr(loaded, f) for f in SETTING_FIELDS if f not in raw} if loaded else {}
    proposed = {**filled, **raw, **body}
    if proposed.get("mode", 0) is None:
        del proposed["mode"]
    issues = check(proposed, item=f"slot#{name}", factor_def=factor_def, registry=REGISTRY, catalog=None)
    try:
        parse_slot(name, proposed, factor_def=factor_def)
        strict_ok = True
    except SlotPolicyError:
        strict_ok = False
    assert strict_ok == (issues == [])
    if issues:
        assert status == 400 and [i["field"] for i in out["issues"]] == [i.field for i in issues], out
    else:
        assert status == 200, out


# --------------------------------------------------------------------------- digits constraints

_lengths = st.one_of(st.integers(-2, 70), st.booleans(), st.text(alphabet="0123456789", max_size=2),
                     st.floats(0, 10, allow_nan=False), st.none())
digits_constraints = st.fixed_dictionaries({}, optional={"length": _lengths, "minLength": _lengths,
                                                         "maxLength": _lengths})


def _positive_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


@given(c=digits_constraints, eoi=st.one_of(st.none(), st.integers(1, 10)))
def test_digits_constraints_are_refused_exactly_when_contradictory_or_malformed(c: dict[str, Any],
                                                                                 eoi: int | None) -> None:
    contradictory = "length" in c and ("minLength" in c or "maxLength" in c)
    malformed = any(not _positive_int(v) for v in c.values())
    inverted = (_positive_int(c.get("minLength")) and _positive_int(c.get("maxLength"))
                and c["minLength"] > c["maxLength"])
    raw: dict[str, Any] = {"slotType": "digits", "constraints": c, "flow": "confirm"}
    if eoi is not None:
        raw["endOfInputS"] = eoi
    issues = check(raw, item="slot#acct", registry=REGISTRY, catalog=None)
    assert bool(issues) == (contradictory or malformed or inverted)
    assert all(i.field == "slot#acct.constraints" for i in issues)
    if issues:
        assert load_slot("acct", raw, factor_def=None)[0] is None
        return
    s = parse_slot("acct", raw, factor_def=None)
    spec = REGISTRY["digits"].gather(s.decl)
    assert spec.num_digits == c.get("length")
    assert spec.end_of_input_s == eoi
