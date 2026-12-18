"""Golden transcripts of slot collection, recorded at the signed-webhook level.

A :class:`Sequence` is a scripted call: a :class:`Setup` (resolution mode, front-door settings,
policy changes, the fake resolver's answers) and a list of :class:`Step` s. :func:`run_sequence`
drives it through the real front door with the component harness
(``tests.component.test_frontdoor_support.build``: signed fake webhooks with Basic auth, the
in-memory ``Store``, the fake sealer standing in for KMS, the real auth service and bank tools
behind the fake Lambda client) and returns a recording: for every step that reaches the front
door, one turn with

* ``routes``: the webhook routes posted (a ``<Redirect>`` with nothing to wait for is followed,
  as Twilio does);
* ``spoken``: every ``<Say>`` text and ConversationRelay ``welcomeGreeting``, in order;
* ``verbs``: the TwiML verb structure;
* ``gathers``: each ``<Gather>``'s attributes;
* ``relay``: the ConversationRelay attributes, if the call went to the AI;
* ``next``: where the call goes next (the Gather ``action``, the ``<Redirect>``, the ``<Connect>``
  or ``<Enqueue>`` action);
* ``store``: what the turn changed in every table;
* ``factor_answer`` and ``slot_resolution``: the log lines and journal events of the turn.

The contract the comparison relies on:

* **Nothing random or time-based survives.** Random draws come from seeded streams, one per
  function, so an extra draw in one place doesn't shift the others; Gather ids, minted tokens and
  their hashes, the CallSid, hosts and Basic credentials in URLs are replaced by stable markers.
* **No prompt-key names.** Any string or mapping key that is a catalog key becomes ``<key>``,
  so renaming catalog keys changes no recording; only what callers hear (``spoken``) is compared.
* **No sensitive value.** A sealed value becomes ``<sealed:NAME>``, ``NAME`` being the slot it
  holds where that can be told (else the field it sits in); step inputs keep no digit run.

:func:`compare` lists every difference as a :class:`Difference` naming the turn and field;
differences listed in ``approved_changes.json`` (each with the design change that allows it) are
left out.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import json
import logging
import random
import re
import secrets
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence as Seq
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import parse_qsl, urlsplit

from lambdas.frontdoor.calls import FakeCallUpdater
from owlbank import callstate, sensitive, tokens, ws_nonce
from owlbank.callstate import PendingTool
from owlbank.segments import clear_sensitive
from owlbank.slots import FakeResolver, ResolverOutput
from owlbank.slots.normalize import is_number_token, normalize, number_runs
from owlbank.token_seal import UnsealError
from scripts.hash_tool import hash_factor
from tests import leakscan
from tests.component.test_frontdoor_support import CLOCK, OTP, TEST_FACTORS, Harness, build

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "slots_golden"
APPROVED = FIXTURES / "approved_changes.json"
#: Every sequence runs on this CallSid (no digit run, so no value can hide in it); cleared after.
CALL = "CA" + "g" * 30 + "zz"
#: Bumped only when the recording format itself changes (every fixture is then rerecorded).
FORMAT = 1
#: The fields of a turn, in the order a difference report lists them.
TURN_FIELDS = ("routes", "status", "spoken", "verbs", "gathers", "relay", "next", "store",
               "factor_answer", "slot_resolution")

_STD_LOG_ATTRS = set(vars(logging.LogRecord("x", 0, "x", 0, "x", None, None))) | {"message", "asctime"}
#: Log fields measured with the wall or monotonic clock, not decided by the code under test.
_TIMED_LOG_FIELDS = frozenset({"timings_ms"})
_B64 = re.compile(r"^[A-Za-z0-9_\-]+={0,2}$")
_GATHER_KEY = re.compile(r"#gather#([A-Za-z0-9]+)")
_DIGIT_RUN = re.compile(r"\d+")
#: The languages a step's spoken input is read in for masking.
_RUN_LANGS = ("en", "es")
_URL_ATTRS = frozenset({"action", "partialResultCallback", "url", "statusCallback", "waitUrl",
                        "recordingStatusCallback"})


# --------------------------------------------------------------------------- the corpus model


@dataclass(frozen=True)
class Step:
    """One thing that happens on the call. ``op`` is one of:

    * ``incoming`` (``ani``, ``trusted``), ``language`` (``digit``): the call's first webhooks;
    * ``keys`` (``digits``), ``say`` (``text``, ``confidence``): an answer, posted to the last
      Gather's ``action`` (its Gather id included) or ``factor``;
    * ``post`` (``route``, ``params``): any other webhook;
    * ``handoff`` (``data``, ``tool``, ``args``): the AI hands the call back, with ``tool`` set
      as the pending tool first when given;
    * ``partial`` (``text``, ``seq``): a partial result to the last Gather's callback; an early
      finish's REST redirect is then followed;
    * ``final`` (``text``): Twilio's final webhook for the Gather the last partial went to;
    * ``mutate`` (``fields``): call-state fields set between turns (``pending_result: None``);
    * ``set_factor`` (``customer``, ``name``, ``value``): a customer's factor changed;
    * ``fail_ops`` (``ops``): auth or bank operations that fail from now on.
    """

    op: str
    args: Mapping[str, Any] = field(default_factory=dict)

    def doc(self) -> dict[str, Any]:
        """The step as recorded: every digit run and every run of two or more number words masked,
        so no factor value is written, typed or spoken."""
        return {"op": self.op, "args": _mask(_mask_words(_jsonable(dict(self.args))))}


@dataclass(frozen=True)
class Setup:
    """The world a sequence runs in.

    ``mode``: ``deterministic`` (the running ceiling; the resolver is never called), ``assisted``
    (the seed policy) or ``generative`` (ceiling, ``generative_enabled`` and the default mode).
    ``policy``: seed-policy changes as ``a.b.c`` paths (``None`` deletes). ``resolver``: the fake
    resolver's answers in order, then ``default``. ``calls``: a REST call updater, so early finish
    is on. ``flex``: escalations enqueue (else the briefing is read)."""

    mode: str = "assisted"
    config: Mapping[str, Any] = field(default_factory=dict)
    policy: Mapping[str, Any] = field(default_factory=dict)
    resolver: tuple[ResolverOutput, ...] = ()
    default: ResolverOutput | None = None
    calls: bool = False
    flex: bool = True

    def doc(self) -> dict[str, Any]:
        return _mask(_jsonable({
            "mode": self.mode, "config": dict(self.config), "policy": dict(self.policy),
            "resolver": [_output_doc(o) for o in self.resolver],
            "default": _output_doc(self.default) if self.default else None,
            "calls": self.calls, "flex": self.flex}))


@dataclass(frozen=True)
class Sequence:
    """A scripted call. ``secret``: the values typed into sensitive slots beyond the fixture
    factors (generated ones, keyed-in numbers), which the leak scan looks for too."""

    id: str
    about: str
    steps: tuple[Step, ...]
    setup: Setup = Setup()
    secret: tuple[str, ...] = ()

    def doc(self) -> dict[str, Any]:
        return {"setup": self.setup.doc(), "steps": [s.doc() for s in self.steps]}


def _output_doc(o: ResolverOutput) -> dict[str, Any]:
    """A resolver answer as JSON, its unset fields left out."""
    return {f: getattr(o, f) for f in o.__dataclass_fields__ if getattr(o, f) not in (None, (), "")}


def _jsonable(v: Any) -> Any:
    return json.loads(json.dumps(v, default=lambda x: _output_doc(x) if isinstance(x, ResolverOutput)
                                 else str(x)))


def _mask(v: Any) -> Any:
    """``v`` with every digit run replaced by ``#`` x its length (a step's inputs can hold a value)."""
    if isinstance(v, str):
        return _DIGIT_RUN.sub(lambda m: "#" * len(m.group(0)), v)
    if isinstance(v, list):
        return [_mask(x) for x in v]
    if isinstance(v, dict):
        return {k: _mask(x) for k, x in v.items()}
    return v


def _digit_words(text: str) -> int:
    """How many words (not numerals) of ``text`` can be part of a number read digit by digit, in
    either language."""
    return max(sum(t.isalpha() and is_number_token(t, lang) for t in normalize(text, lang).split())
               for lang in _RUN_LANGS)


def _mask_words(v: Any) -> Any:
    """``v`` with every run of number words (:func:`normalize.number_runs`, both languages) holding
    two or more digit words replaced by ``#`` x its digit count (x its digit words when it doesn't
    read as one number): a spoken value ("one one one one")
    is as much a value as a typed one. A lone digit word ("the red one", "oh yes", "the second
    one") holds no value and stays readable."""
    if isinstance(v, str):
        out, at = [], 0
        for run in number_runs(v, _RUN_LANGS):
            words = v[run.start:run.end]
            count = _digit_words(words)
            if count < 2:
                continue
            out += [v[at:run.start], "#" * (len(run.digits) if run.digits else count)]
            at = run.end
        return "".join([*out, v[at:]])
    if isinstance(v, list):
        return [_mask_words(x) for x in v]
    if isinstance(v, dict):
        return {k: _mask_words(x) for k, x in v.items()}
    return v


def sensitive_values(seq: Sequence) -> set[str]:
    """What must never appear in a recording: every fixture SSN last four, the one-time code, and
    the sequence's own sensitive inputs (with the ``+1`` form of a keyed-in number)."""
    out = {f["ssn4"] for f in TEST_FACTORS.values()} | {OTP}
    for v in seq.secret:
        out.add(v)
        if len(v) == 10 and v.isdigit():
            out.add("+1" + v)
    return out


#: Digit names a caller may say, per language: what a spoken value is made of.
_SPOKEN_DIGITS: dict[str, tuple[str, ...]] = {
    "en": ("(?:zero|oh|o)", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "es": ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"),
}


def spoken_value_patterns(values: set[str]) -> list[re.Pattern[str]]:
    """Patterns for each all-digit value said digit by digit in English or Spanish ("one one one
    one", "uno, uno, uno, uno"), over casefolded text; spaces, commas, dots and hyphens may come
    between the words."""
    out = []
    for v in sorted(values):
        if not (v.isascii() and v.isdigit()):
            continue
        for names in _SPOKEN_DIGITS.values():
            body = r"[\s,.\-]+".join(names[int(d)] for d in v)
            out.append(re.compile(rf"\b{body}\b"))
    return out


# --------------------------------------------------------------------------- determinism


class _Streams:
    """Seeded stand-ins for the ``secrets`` functions the code draws from, one stream each.
    Every minted token is noted, for the leak scan and for normalisation."""

    def __init__(self, seed: str) -> None:
        self._rng = {n: random.Random(f"{seed}:{n}") for n in ("urlsafe", "hex", "choice", "below")}
        self.minted: list[str] = []

    def token_urlsafe(self, nbytes: int | None = None) -> str:
        raw = bytes(self._rng["urlsafe"].getrandbits(8) for _ in range(nbytes or 32))
        tok = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
        self.minted.append(tok)
        leakscan.record_minted(tok)
        return tok

    def token_hex(self, nbytes: int | None = None) -> str:
        tok = bytes(self._rng["hex"].getrandbits(8) for _ in range(nbytes or 32)).hex()
        self.minted.append(tok)
        leakscan.record_minted(tok)
        return tok

    def choice(self, seq: Seq[Any]) -> Any:
        return self._rng["choice"].choice(seq)

    def randbelow(self, n: int) -> int:
        return self._rng["below"].randrange(n)

    @contextlib.contextmanager
    def installed(self) -> Iterator[None]:
        with contextlib.ExitStack() as stack:
            for name in ("token_urlsafe", "token_hex", "choice", "randbelow"):
                stack.enter_context(mock.patch.object(secrets, name, getattr(self, name)))
            yield


class _Logs(logging.Handler):
    """The ``factor_answer`` log lines, as the records carry them."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "event", None) == "factor_answer":
            self.lines.append({k: v for k, v in record.__dict__.items()
                               if k not in _STD_LOG_ATTRS and not k.startswith("_")
                               and k not in _TIMED_LOG_FIELDS})


@contextlib.contextmanager
def _capture() -> Iterator[_Logs]:
    root = logging.getLogger()
    cap = _Logs()
    old = root.level
    root.setLevel(logging.DEBUG)
    root.addHandler(cap)
    try:
        yield cap
    finally:
        root.removeHandler(cap)
        root.setLevel(old)


# --------------------------------------------------------------------------- normalisation


class _Normaliser:
    """Turns raw TwiML, store items and log fields into the recorded, comparable form."""

    def __init__(self, h: Harness, streams: _Streams) -> None:
        self.h = h
        self.streams = streams
        self.slots = frozenset(h.app.d.policy.slots())
        self.keys = frozenset(h.app.d.catalog.keys)
        self.gathers: dict[str, str] = {}
        self._sealed: dict[str, str | None] = {}

    # -- markers

    def gather(self, gid: str) -> str:
        return self.gathers.setdefault(gid, f"<g{len(self.gathers) + 1}>")

    def _minted(self) -> dict[str, str]:
        """Every minted token and the hashes stored for it, to their marker."""
        out: dict[str, str] = {}
        for i, tok in enumerate(self.streams.minted, start=1):
            out[tok] = f"<minted{i}>"
            out[tokens.hash_token(tok)] = f"<minted{i}:hash>"
            out[ws_nonce.nonce_hash(tok)] = f"<minted{i}:hash>"
        return out

    def text(self, s: str) -> str:
        """A string with the CallSid, Gather ids and minted tokens replaced."""
        s = s.replace(CALL, "<call>")
        for m in _GATHER_KEY.finditer(s):
            self.gather(m.group(1))
        for gid, marker in self.gathers.items():
            s = s.replace(gid, marker)
        for tok, marker in self._minted().items():
            if tok in s:
                s = s.replace(tok, marker)
        return s

    def unseal(self, s: str) -> str | None:
        """The plaintext of a value the fake sealer sealed for this call, else ``None``."""
        if s not in self._sealed:
            plain: str | None = None
            if len(s) >= 44 and _B64.match(s):
                try:
                    plain = self.h.sealer.unseal(s, call_sid=CALL)
                except (UnsealError, UnicodeDecodeError, ValueError):
                    plain = None
            self._sealed[s] = plain
        return self._sealed[s]

    def _sealed_name(self, plain: str, key: str | None, sibling: Mapping[str, Any] | None) -> str:
        if key in self.slots:
            return str(key)
        if sibling is not None and sibling.get("slot") in self.slots:
            return str(sibling["slot"])
        try:
            rec = json.loads(plain)
        except ValueError:
            rec = None
        if isinstance(rec, dict) and rec.get("slot") in self.slots:
            return str(rec["slot"])
        return str(key or "value")

    def value(self, v: Any, key: str | None = None, parent: Mapping[str, Any] | None = None) -> Any:
        """Any stored or logged value, recursively (see the module docstring)."""
        if isinstance(v, Mapping):
            out: dict[str, Any] = {}
            for k, x in v.items():
                nk = self.text(str(k))
                if nk in self.keys:
                    nk = "<key>"
                while nk in out:
                    nk += "'"
                out[nk] = self.value(x, str(k), v)
            return out
        if isinstance(v, (list, tuple)):
            return [self.value(x, key, parent) for x in v]
        if isinstance(v, (set, frozenset)):
            return sorted((self.value(x, key, parent) for x in v), key=repr)
        if isinstance(v, str):
            plain = self.unseal(v)
            if plain is not None:
                return f"<sealed:{self._sealed_name(plain, key, parent)}>"
            if v in self.keys:
                return "<key>"
            return self.text(v)
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if hasattr(v, "__dataclass_fields__"):
            return self.value({f: getattr(v, f) for f in v.__dataclass_fields__}, key, parent)
        if v is None or isinstance(v, (bool, int, float)):
            return v
        return self.text(str(v))

    def url(self, u: str) -> str:
        """A URL as path and query only: no scheme, host or credentials; the Gather id and the
        relay nonce replaced."""
        parts = urlsplit(u)
        query = []
        for k, v in parse_qsl(parts.query, keep_blank_values=True):
            if k == "g":
                v = self.gather(v)
            query.append(f"{k}={self.text(v)}")
        path = self.text(parts.path)
        return path + ("?" + "&".join(query) if query else "")

    # -- TwiML

    def twiml(self, root: ET.Element | None) -> dict[str, Any]:
        if root is None:
            return {"spoken": [], "verbs": [], "gathers": [], "relay": None, "next": None}
        spoken: list[str] = []
        gathers: list[dict[str, str]] = []
        relay: dict[str, Any] | None = None
        nxt: str | None = None

        def attrs(el: ET.Element) -> dict[str, str]:
            return {k: (self.url(v) if k in _URL_ATTRS else self.text(v)) for k, v in sorted(el.attrib.items())}

        def walk(el: ET.Element) -> list[Any]:
            out: list[Any] = []
            for c in el:
                kids = walk(c)
                out.append({c.tag: kids} if kids else c.tag)
            return out

        for el in root.iter():
            if el.tag in ("Say", "Play"):
                spoken.append(self.text((el.text or "").strip()) if el.tag == "Say"
                              else f"<play:{self.url((el.text or '').strip())}>")
            elif el.tag == "Gather":
                gathers.append(attrs(el))
            elif el.tag == "ConversationRelay":
                found: dict[str, Any] = dict(attrs(el))
                relay = found
                params = {p.get("name", ""): self.value(p.get("value", ""), p.get("name"))
                          for p in el.iter("Parameter")}
                if params:
                    relay["parameters"] = params
                greeting = el.get("welcomeGreeting")
                if greeting:
                    spoken.append(self.text(greeting))
        top = list(root)
        for c in top:
            if c.tag == "Gather":
                nxt = self.url(c.get("action") or "")
                break
            if c.tag == "Redirect":
                nxt = self.url((c.text or "").strip())
                break
            if c.tag in ("Connect", "Enqueue", "Dial"):
                nxt = self.url(c.get("action") or "") or c.tag
                break
            if c.tag == "Hangup":
                nxt = "Hangup"
                break
        return {"spoken": spoken, "verbs": walk(root), "gathers": gathers, "relay": relay,
                "next": nxt}

    # -- the store

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Every table's items by key. Call-state version claims and the ``version`` counter are
        left out: they count writes (optimistic concurrency), which a refactor may change without
        changing anything a caller hears or the call records."""
        out: dict[str, dict[str, Any]] = {}
        for table, items in self.h.store._tables.items():  # noqa: SLF001 - test introspection
            rows: dict[str, Any] = {}
            for k, item in items.items():
                if item.get("kind") == "version_claim":
                    continue
                key = "|".join(str(p) for p in k) if isinstance(k, tuple) else str(k)
                rows[key] = {f: copy.deepcopy(v) for f, v in item.items()
                             if not (table == "calls" and f == "version")}
            out[table] = rows
        return out

    def delta(self, before: Mapping[str, Mapping[str, Any]],
              after: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """Per table and item: ``added`` (the whole item), ``changed`` (the fields set, and the
        fields ``removed``) or ``deleted``. Item keys normalised; sorted so order is stable."""
        out: dict[str, Any] = {}
        for table in sorted(set(before) | set(after)):
            b, a = before.get(table, {}), after.get(table, {})
            rows: dict[str, Any] = {}
            for k in sorted(set(b) | set(a)):
                nk = self.text(k)
                if k not in b:
                    rows[nk] = {"added": self.value(a[k])}
                elif k not in a:
                    rows[nk] = {"deleted": True}
                elif a[k] != b[k]:
                    rows[nk] = {"changed": self.value(_changes(b[k], a[k]))}
            if rows:
                out[table] = rows
        return out


#: In a nested change, the key listing the fields an item or mapping no longer has.
REMOVED = "<removed>"


def _changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """What changed from ``before`` to ``after``: each new or changed field with its new value,
    mappings on both sides compared field by field (so a session's one changed flow field doesn't
    repeat the whole flow), and the fields gone under :data:`REMOVED`."""
    out: dict[str, Any] = {}
    for f, v in after.items():
        if f not in before:
            out[f] = v
        elif before[f] != v:
            old = before[f]
            out[f] = _changes(old, v) if isinstance(old, Mapping) and isinstance(v, Mapping) else v
    gone = sorted(str(f) for f in before if f not in after)
    if gone:
        out[REMOVED] = gone
    return out


# --------------------------------------------------------------------------- running a sequence


def _policy_edit(setup: Setup) -> Callable[[dict[str, Any]], None]:
    def edit(doc: dict[str, Any]) -> None:
        changes = dict(setup.policy)
        if setup.mode == "generative":
            changes.setdefault("slot_resolution.generative_enabled", True)
            changes.setdefault("slot_resolution.default_mode", "generative")
        for path, value in changes.items():
            *parents, leaf = path.split(".")
            node = doc
            for p in parents:
                node = node[p]
            if value is None:
                node.pop(leaf, None)
            elif isinstance(value, Mapping) and isinstance(node.get(leaf), dict):
                node[leaf] = {**node[leaf], **copy.deepcopy(dict(value))}
            else:
                node[leaf] = copy.deepcopy(value)
    return edit


def _harness(setup: Setup) -> tuple[Harness, FakeCallUpdater | None]:
    config = dict(setup.config)
    if setup.mode in ("deterministic", "generative"):
        config.setdefault("slot_mode_ceiling", setup.mode)
    calls = FakeCallUpdater() if setup.calls else None
    h = build(resolver=FakeResolver(list(setup.resolver), default=setup.default), config_kw=config,
              policy_edit=_policy_edit(setup), flex=setup.flex, calls=calls)
    return h, calls


@dataclass
class _Run:
    h: Harness
    calls: FakeCallUpdater | None
    gather: ET.Element | None = None
    #: The Gather the last partial result went to (Twilio still sends its final webhook).
    partial_gather: ET.Element | None = None
    routes: list[str] = field(default_factory=list)

    def post(self, route: str, **params: str) -> dict[str, Any]:
        self.routes.append(route)
        return self.h.post(route, CALL, **params)

    def xml(self, route: str, **params: str) -> tuple[int, ET.Element | None]:
        """One webhook, following an immediate ``<Redirect>`` as Twilio does (as ``Harness.xml``)."""
        resp = self.post(route, **params)
        if resp["statusCode"] != 200 or not resp["body"]:
            return resp["statusCode"], None
        root = ET.fromstring(resp["body"].encode())
        for _ in range(5):
            target = _redirect_target(root)
            if target is None:
                break
            nxt = self.post(target)
            merged = ET.Element(root.tag, root.attrib)
            merged.extend([c for c in root if c.tag != "Redirect"])
            if nxt["statusCode"] == 200 and nxt["body"]:
                merged.extend(list(ET.fromstring(nxt["body"].encode())))
            root = merged
        return 200, root

    def answer_route(self) -> str:
        action = self.gather.get("action") if self.gather is not None else None
        return action.rsplit("/voice/", 1)[1] if action and "/voice/" in action else "factor"


def _redirect_target(root: ET.Element) -> str | None:
    tags = [c.tag for c in root]
    waiting = {"Gather", "Connect", "Enqueue", "Dial", "Hangup", "Pay", "Record"}
    if "Redirect" not in tags or waiting & set(tags[: tags.index("Redirect")]):
        return None
    url = root[tags.index("Redirect")].text or ""
    return url.rsplit("/voice/", 1)[1] if "/voice/" in url else None


def _do(run: _Run, step: Step) -> tuple[int, ET.Element | None] | None:
    """Run one step; ``None`` for a step that posts nothing."""
    a = step.args
    h = run.h
    if step.op == "incoming":
        params = {"From": a["ani"], "To": "+12025550100", "CallStatus": "ringing"}
        if a.get("trusted", True):
            params["StirVerstat"] = "TN-Validation-Passed-A"
        return run.xml("incoming", **params)
    if step.op == "language":
        return run.xml("language", Digits=a.get("digit", ""))
    if step.op == "keys":
        return run.xml(run.answer_route(), Digits=a["digits"])
    if step.op == "say":
        return run.xml(run.answer_route(), SpeechResult=a["text"],
                       Confidence=a.get("confidence", "0.9"))
    if step.op == "post":
        route = a["route"] if a["route"] != "@answer" else run.answer_route()
        return run.xml(route, **dict(a.get("params", {})))
    if step.op == "handoff":
        if a.get("tool"):
            pt = PendingTool(tool_use_id=a.get("tool_use_id", "tu_1"), name=a["tool"],
                             args=dict(a.get("args", {})))
            callstate.mutate(h.store, CALL, lambda s: {"pending_tool": pt}, now=lambda: CLOCK)
        return run.xml("connect-action", CallStatus="in-progress", SessionStatus="ended",
                       SessionId="VX" + "c" * 32, SessionDuration="12",
                       HandoffData=json.dumps(dict(a["data"])))
    if step.op == "partial":
        cb = run.gather.get("partialResultCallback") if run.gather is not None else None
        assert cb, "partial step with no partial-result Gather"
        run.partial_gather = run.gather
        before = len(run.calls.updates) if run.calls else 0
        resp = run.post(cb.rsplit("/voice/", 1)[1], UnstableSpeechResult=a["text"],
                        SequenceNumber=a.get("seq", "1"))
        if run.calls and len(run.calls.updates) > before:
            url = ET.fromstring(run.calls.updates[-1][1].encode()).find("Redirect")
            assert url is not None and url.text
            return run.xml(url.text.rsplit("/voice/", 1)[1])
        return resp["statusCode"], None
    if step.op == "final":
        g = run.partial_gather
        assert g is not None and g.get("action"), "final step with no partial before it"
        return run.xml(g.get("action", "").rsplit("/voice/", 1)[1], SpeechResult=a["text"],
                       Confidence="0.9")
    if step.op == "mutate":
        fields = dict(a["fields"])
        callstate.mutate(h.store, CALL, lambda s: fields, now=lambda: CLOCK)
        return None
    if step.op == "set_factor":
        item = h.store.get("customers", {"customer_id": a["customer"]})
        assert item is not None
        item["factors"] = {**item.get("factors", {}), a["name"]: hash_factor(a["value"])}
        h.store.put("customers", item)
        return None
    if step.op == "fail_ops":
        h.lam.fail_ops.update(a["ops"])
        return None
    raise ValueError(f"unknown step op {step.op!r}")


def run_sequence(seq: Sequence) -> dict[str, Any]:
    """Drive ``seq`` through the front door and return its recording (module docstring)."""
    saved_state = sensitive._state  # noqa: SLF001 - one fresh process state per sequence
    sensitive._state = sensitive._ProcessState()  # noqa: SLF001
    streams = _Streams(seq.id)
    turns: list[dict[str, Any]] = []
    try:
        with streams.installed(), _capture() as logs:
            h, calls = _harness(seq.setup)
            run = _Run(h, calls)
            norm = _Normaliser(h, streams)
            for i, step in enumerate(seq.steps):
                before = norm.snapshot()
                run.routes = []
                logs.lines.clear()
                result = _do(run, step)
                if result is None:
                    continue
                status, root = result
                if root is not None:
                    found = root.find(".//Gather")
                    run.gather = found
                after = norm.snapshot()
                delta = norm.delta(before, after)
                tw = norm.twiml(root)
                journal = [e for rows in delta.get("segments", {}).values()
                           for e in [rows.get("added")] if isinstance(e, dict)]
                turns.append({
                    "turn": f"{seq.id}#{i:02d}",
                    "step": step.doc(),
                    "routes": [norm.url("/voice/" + r) for r in run.routes],
                    "status": status,
                    **tw,
                    "store": delta,
                    "factor_answer": [norm.value(_strip_prompt_fields(x)) for x in logs.lines],
                    "slot_resolution": [_strip_prompt_fields(e) for e in journal
                                        if e.get("type") == "slot_resolution"],
                })
    finally:
        clear_sensitive(CALL)
        sensitive.forget(CALL)
        sensitive._state = saved_state  # noqa: SLF001
    return {"format": FORMAT, "id": seq.id, "about": _mask(seq.about), **seq.doc(), "turns": turns}


def _strip_prompt_fields(d: Mapping[str, Any]) -> dict[str, Any]:
    """Without any field that names a prompt key (the comparison is by what was spoken)."""
    return {k: v for k, v in d.items() if k not in ("prompt_key", "key", "keys")}


# --------------------------------------------------------------------------- fixtures


def fixture_path(seq_id: str) -> Path:
    return FIXTURES / f"{seq_id}.json"


def dump(recording: Mapping[str, Any]) -> str:
    return json.dumps(recording, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def load(seq_id: str) -> dict[str, Any]:
    return json.loads(fixture_path(seq_id).read_text())


def approved_changes() -> list[dict[str, str]]:
    """The approved differences: ``{"turn", "field", "change"}`` each, ``change`` a C-number."""
    raw = json.loads(APPROVED.read_text())
    if not isinstance(raw, list):
        raise ValueError("approved_changes.json must be a list")
    for e in raw:
        if not (isinstance(e, dict) and set(e) == {"turn", "field", "change"}
                and e["field"] in TURN_FIELDS and re.fullmatch(r"C\d+", str(e["change"]))):
            raise ValueError(f"malformed approved change: {e!r}")
    return raw


# --------------------------------------------------------------------------- comparison


@dataclass(frozen=True)
class Difference:
    turn: str
    field: str
    expected: Any
    actual: Any

    def __str__(self) -> str:
        return (f"{self.turn} [{self.field}]\n  recorded: {json.dumps(self.expected, sort_keys=True)}\n"
                f"  now:      {json.dumps(self.actual, sort_keys=True)}")


def compare(expected: Mapping[str, Any], actual: Mapping[str, Any],
            approved: Seq[Mapping[str, str]] = ()) -> list[Difference]:
    """Every difference between two recordings of one sequence, by turn and field, except the
    approved ones. A changed sequence definition or turn count is a difference of its own."""
    allowed = {(e["turn"], e["field"]) for e in approved}
    sid = str(expected.get("id"))
    out: list[Difference] = []
    for key in ("format", "setup", "steps"):
        if expected.get(key) != actual.get(key):
            out.append(Difference(sid, key, expected.get(key), actual.get(key)))
    exp_turns = {t["turn"]: t for t in expected.get("turns", [])}
    act_turns = {t["turn"]: t for t in actual.get("turns", [])}
    for tid in sorted(set(exp_turns) | set(act_turns)):
        e, a = exp_turns.get(tid), act_turns.get(tid)
        if e is None or a is None:
            out.append(Difference(tid, "turn", e is not None, a is not None))
            continue
        for f in TURN_FIELDS:
            if e.get(f) != a.get(f) and (tid, f) not in allowed:
                out.append(Difference(tid, f, e.get(f), a.get(f)))
    return out


def fixture_texts() -> Iterator[tuple[Path, str]]:
    for p in sorted(FIXTURES.glob("*.json")):
        yield p, p.read_text()
