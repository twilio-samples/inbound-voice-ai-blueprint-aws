// Slots view, resolver text (hints, examples, uses): rendered under fakedom with a recording fake API.
//   each slot shows its hint and a panel per use (prompt set, override marker); a PUT holds only the
//   changed field and rev; a use's hint goes to PUT /slot-uses/<id>; null removes; a bad hint's 400
//   marks the named field; a bad examples text sends nothing; an edit is marked as needing
//   revalidation; the assembled prompt (GET /slot-uses/<id>/resolver-prompt) shows the system text and
//   the type's guidance read-only and says where each editable part lives; a viewer can't edit.
import assert from "node:assert/strict";
import { test } from "node:test";

import { Event } from "./fakedom.js";
import { assertClassesStyled, assertNoInlineStyle, assertViewStructure, renderUnder } from "./viewkit.js";
import { ApiError, mapError } from "../lib/api.js";
import {
  OVERRIDE_BADGE, REVALIDATION_NOTE, overrideText, promptSetLines, promptView, slotsView,
} from "../views/slots.js";

const flush = async (n = 8) => { for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r)); };
const norm = (s) => s.replace(/\s+/g, " ").trim();

function fakeApi(route) {
  const calls = [];
  const verb = (method) => async (segments, arg) => {
    const path = segments.join("/");
    calls.push(arg === undefined ? [method, path] : [method, path, structuredClone(arg)]);
    return route(method, path, arg);
  };
  return { calls, get: verb("get"), put: verb("put"), post: verb("post"), patch: verb("patch"), del: verb("del") };
}
const puts = (api) => api.calls.filter((c) => c[0] === "put");

const EDITOR = { groups: ["admin-editor"], email: "e@example.com", username: "e" };
const VIEWER = { groups: ["admin-viewer"], email: "viewer@example.com", username: "viewer" };

const GOOD = [{ said: "the first three are nine four one and the last two are zero two", answer: "94102" }];
const use = (over) => ({
  id: "login.zip", rev: 0, slot: "zip", prompts: { initial: "login.zip", noMatch1: "login.zip.no_match" },
  resolverHint: {}, resolverExamples: {}, hint_override: [], examples_override: [], ...over,
});
const LOGIN = use({});
const STEPUP = use({ id: "stepup.zip", rev: 2, prompts: { initial: "stepup.zip" }, resolverHint: { "en-US": "the ZIP on file" },
  hint_override: ["en-US"] });

const ZIP = {
  name: "zip", type: "digits", sensitive: false, keypad_only: false, barge_in: true, maxRetries: 2, is_factor: true,
  effective_keypad_only: false, flow: null, rev: 3, loaded: true, problems: [], warnings: [],
  resolverHint: { "en-US": "a five digit ZIP" }, resolverExamples: {}, resolverTypeExamples: true, uses: [LOGIN, STEPUP],
};
const PAYLOAD = { acceptSpokenFactors: true, takes_effect_s: 60, languages: ["en-US", "es-US"],
  types: [{ name: "digits", options: false, constraints: ["length"] }], slots: [ZIP] };

const PROMPT = {
  id: "login.zip", lang: "en-US", slot: "zip", slot_type: "digits", reply_placeholder: "<the caller's reply>",
  system_text: "You read one phone caller's reply.", type_guidance: "Digits guidance.",
  parts: [
    { name: "system_text", text: "You read one phone caller's reply.", editable: false, source: { kind: "code" } },
    { name: "type_guidance", text: "Digits guidance.", editable: false, source: { kind: "code" } },
    { name: "language_notes", text: "Oh is zero.", editable: false,
      source: { kind: "catalog", key: "resolver.language_notes", editable: false, reason: "resolver text" } },
    { name: "hint", text: "a five digit ZIP", from: "slot", editable: true, source: { kind: "slot", item: "slot#zip", field: "resolverHint" } },
    { name: "type_examples", examples: GOOD, included: true, editable: false,
      source: { kind: "catalog", key: "resolver.examples.digits", editable: false, reason: "resolver text" } },
    { name: "examples", examples: [], from: null, editable: true, source: { kind: "slot", item: "slot#zip", field: "resolverExamples" } },
  ],
  payload: { language: "en-US", slot: { name: "zip", hint: "a five digit ZIP" } }, text_problems: [],
};

function routes({ onPut } = {}) {
  return (method, path, arg) => {
    if (method === "get" && path === "slots") return structuredClone(PAYLOAD);
    if (method === "get" && path === "slot-uses/login.zip/resolver-prompt") return structuredClone(PROMPT);
    if (method === "put" && path === "slots/zip") {
      if (onPut) return onPut(path, arg);
      const { rev, ...fields } = arg;
      return { changed: true, takes_effect_s: 60, security_change: false, needs_revalidation: true,
        revalidation: { message: "Run the suite." }, audit: { pk: "policy#slot#zip", sk: "s" },
        slot: { ...ZIP, ...fields, rev: rev + 1,
          resolverHint: Object.hasOwn(fields, "resolverHint") ? fields.resolverHint ?? {} : ZIP.resolverHint,
          resolverExamples: Object.hasOwn(fields, "resolverExamples") ? fields.resolverExamples ?? {} : {} }, warnings: [] };
    }
    if (method === "put" && path.startsWith("slot-uses/")) {
      if (onPut) return onPut(path, arg);
      const id = path.slice(10);
      const { rev, ...fields } = arg;
      const base = [LOGIN, STEPUP].find((u) => u.id === id);
      const next = { ...base, ...fields, rev: rev + 1 };
      next.resolverHint = fields.resolverHint ?? (Object.hasOwn(fields, "resolverHint") ? {} : base.resolverHint);
      next.hint_override = Object.keys(next.resolverHint);
      return { changed: true, takes_effect_s: 60, security_change: false, needs_revalidation: true,
        revalidation: { message: "Run the suite." }, audit: { pk: `policy#use#${id}`, sk: "s" }, use: next };
    }
    throw new Error(`unexpected ${method} ${path}`);
  };
}

const run = (api, user = EDITOR) => (main) => slotsView(main, { api, user });

function type(input, value) {
  input.value = value;
  input.dispatchEvent(new Event("input", { bubbles: true }));
}
function submit(form) {
  const ev = new Event("submit", { bubbles: true, cancelable: true });
  ev.submitter = form.querySelector('button[type="submit"]');
  form.dispatchEvent(ev);
}
const slotForm = (main) => main.querySelector('form[data-resolver-form="slot#zip"]');
const useForm = (main, id) => main.querySelector(`form[data-resolver-form="use#${id}"]`);
const hintInput = (form, item, lang = "en-US") => form.querySelector(`input[data-field="${item}.resolverHint.${lang}"]`);
const examplesArea = (form, item, lang = "en-US") => form.querySelector(`textarea[data-field="${item}.resolverExamples.${lang}"]`);

// ---------------------------------------------------------------- pure helpers

test("overrideText names what a use replaces, and nothing for a use that replaces nothing", () => {
  assert.equal(overrideText(LOGIN), null);
  assert.equal(overrideText(STEPUP), "hint (en-US)");
  assert.equal(overrideText(use({ hint_override: ["en-US"], examples_override: ["es-US"] })), "hint (en-US) and examples (es-US)");
  assert.equal(overrideText(null), null);
});

test("promptSetLines lists the prompts in the order the caller hears them and skips what isn't a key", () => {
  assert.deepEqual(promptSetLines({ noMatch1: "b", initial: "a", noInput2: "c", bogus: "x", noInput1: 3 }),
    ["initial: a", "noInput2: c", "noMatch1: b"]);
  assert.deepEqual(promptSetLines(null), []);
});

// ---------------------------------------------------------------- rendering

test("each slot shows its hint, and each use its prompt set with the override marker only where it overrides", async () => {
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    assert.equal(hintInput(slotForm(main), "slot#zip").value, "a five digit ZIP");
    assert.equal(hintInput(slotForm(main), "slot#zip", "es-US").value, "");
    const login = main.querySelector('section[data-use="login.zip"]');
    const stepup = main.querySelector('section[data-use="stepup.zip"]');
    assert.deepEqual(login.querySelectorAll('ul[data-prompt-set] li').map((li) => norm(li.textContent)),
      ["initial: login.zip", "noMatch1: login.zip.no_match"]);
    assert.equal(norm(login.querySelector('[data-override]').textContent), "");
    assert.equal(norm(stepup.querySelector('[data-override]').textContent), `${OVERRIDE_BADGE}: hint (en-US)`);
    assert.equal(hintInput(useForm(main, "stepup.zip"), "use#stepup.zip").value, "the ZIP on file");
    assert.equal(hintInput(useForm(main, "login.zip"), "use#login.zip").value, "");
    assert.ok(main.querySelectorAll('[data-revalidation]').every((n) => norm(n.textContent) === REVALIDATION_NOTE));
    assert.ok(main.querySelectorAll('[data-revalidation]').length >= 3, "the note is on the slot and each use");
    assertNoInlineStyle(main);
    assertClassesStyled(main);
    assertViewStructure(main);
  });
});

test("a slot no use asks says so", async () => {
  const api = fakeApi((m, p) => ({ ...PAYLOAD, slots: [{ ...ZIP, uses: [] }] }));
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    assert.match(norm(main.querySelector('fieldset[data-slot-texts="zip"]').textContent), /No use asks this slot/);
  });
});

// ---------------------------------------------------------------- editing

test("a slot hint edit sends only the changed field and rev, and is marked as needing revalidation", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    const form = slotForm(main);
    submit(form);
    await flush();
    assert.deepEqual(puts(api), [], "nothing changed: nothing sent");
    assert.match(norm(form.textContent), /Nothing to save/);
    type(hintInput(form, "slot#zip", "es-US"), "  un codigo postal  ");
    submit(form);
    await flush();
    assert.deepEqual(puts(api), [["put", "slots/zip", { rev: 3, resolverHint: { "en-US": "a five digit ZIP", "es-US": "un codigo postal" } }]]);
    const after = slotForm(main);
    assert.match(norm(after.textContent), /Needs revalidation/);
    assert.match(norm(after.textContent), /Run the suite\./);
  });
});

test("clearing the last hint sends null, and an examples edit sends the parsed list", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    type(hintInput(slotForm(main), "slot#zip"), "   ");
    submit(slotForm(main));
    await flush();
    assert.deepEqual(puts(api).at(-1), ["put", "slots/zip", { rev: 3, resolverHint: null }]);
    type(examplesArea(slotForm(main), "slot#zip"), JSON.stringify(GOOD));
    submit(slotForm(main));
    await flush();
    assert.deepEqual(puts(api).at(-1), ["put", "slots/zip", { rev: 4, resolverExamples: { "en-US": GOOD } }]);
  });
});

test("a use's hint goes to PUT /slot-uses/<id> with its own rev, and the marker follows the response", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    type(hintInput(useForm(main, "login.zip"), "use#login.zip"), "the account's ZIP");
    submit(useForm(main, "login.zip"));
    await flush();
    assert.deepEqual(puts(api), [["put", "slot-uses/login.zip", { rev: 0, resolverHint: { "en-US": "the account's ZIP" } }]]);
    const section = main.querySelector('section[data-use="login.zip"]');
    assert.equal(norm(section.querySelector('[data-override]').textContent), `${OVERRIDE_BADGE}: hint (en-US)`);
    assert.match(norm(section.textContent), /Needs revalidation/);
    // The next save carries the new rev.
    type(hintInput(useForm(main, "login.zip"), "use#login.zip"), "the account's ZIP code");
    submit(useForm(main, "login.zip"));
    await flush();
    assert.equal(puts(api).at(-1)[2].rev, 1);
  });
});

test("a bad hint's 400 marks the field the API names and the form stays editable", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  const api = fakeApi(routes({ onPut: () => {
    throw new ApiError(mapError(400, { error: "invalid", message: "must not hold 4 or more digits in a row",
      field: "use#login.zip.resolverHint.en-US" }));
  } }));
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    const input = hintInput(useForm(main, "login.zip"), "use#login.zip");
    type(input, "code 1234 5678");
    submit(useForm(main, "login.zip"));
    await flush();
    assert.equal(input.getAttribute("aria-invalid"), "true");
    assert.match(norm(useForm(main, "login.zip").textContent), /4 or more digits/);
  });
});

test("an examples text that isn't a JSON list sends nothing and marks the text area", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    for (const bad of ["not json", '{"said": "x", "answer": "y"}']) {
      const area = examplesArea(useForm(main, "login.zip"), "use#login.zip");
      type(area, bad);
      submit(useForm(main, "login.zip"));
      await flush();
      assert.equal(area.getAttribute("aria-invalid"), "true");
    }
    assert.deepEqual(puts(api), []);
  });
});

test("a viewer sees the text but can't edit it", async () => {
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api, VIEWER)(main);
    const forms = main.querySelectorAll("form[data-resolver-form]");
    assert.equal(forms.length, 3);
    for (const f of forms) {
      assert.equal(f.querySelectorAll('button[type="submit"]').length, 0);
      assert.ok(f.querySelectorAll("input, textarea").every((c) => c.hasAttribute("disabled")));
    }
    assert.equal(hintInput(slotForm(main), "slot#zip").value, "a five digit ZIP");
  });
});

// ---------------------------------------------------------------- the assembled prompt

test("the assembled prompt shows the system text and guidance read-only and says where editable parts live", async () => {
  const api = fakeApi(routes());
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    const section = main.querySelector('section[data-use="login.zip"]');
    const button = section.querySelectorAll("button").find((b) => norm(b.textContent) === "Show assembled prompt");
    button.dispatchEvent(new Event("click", { bubbles: true }));
    await flush();
    assert.deepEqual(api.calls.filter((c) => c[1].endsWith("resolver-prompt")),
      [["get", "slot-uses/login.zip/resolver-prompt", { lang: "en-US" }]]);
    const view = section.querySelector('[data-prompt="login.zip"]');
    assert.ok(view);
    for (const name of ["system_text", "type_guidance"]) {
      const part = view.querySelector(`[data-part="${name}"]`);
      assert.equal(part.getAttribute("data-editable"), "false");
      assert.equal(part.querySelectorAll("input, textarea, button").length, 0, `${name} has no control`);
    }
    assert.equal(norm(view.querySelector('[data-part="system_text"] pre').textContent), "You read one phone caller's reply.");
    assert.equal(norm(view.querySelector('[data-part="type_guidance"] pre').textContent), "Digits guidance.");
    const hint = view.querySelector('[data-part="hint"]');
    assert.equal(hint.getAttribute("data-editable"), "true");
    assert.match(norm(hint.textContent), /Editable: slot#zip\.resolverHint \(from the slot\)/);
    assert.match(norm(view.querySelector('[data-part="examples"]').textContent), /Editable: slot#zip\.resolverExamples \(not set\)/);
    assert.match(norm(view.querySelector('[data-part="language_notes"]').textContent),
      /Catalog entry resolver\.language_notes \(read-only here: resolver text\)/);
    assert.match(norm(view.querySelector('[data-part="payload"] pre').textContent), /"language": "en-US"/);
  });
});

test("promptView renders what the API sent and nothing of its own", () => {
  return renderUnder(({ main }) => {
    main.append(promptView({ ...PROMPT, parts: [PROMPT.parts[0]], payload: { a: 1 } }));
    assert.equal(main.querySelectorAll("[data-part]").length, 2); // the one part and the payload
    assert.equal(main.querySelectorAll("form, input, textarea").length, 0);
  });
});

test("an error reading the assembled prompt is shown in place", async () => {
  const api = fakeApi((m, p) => {
    if (p.endsWith("resolver-prompt")) throw new ApiError(mapError(404, { error: "not_found", message: "no such slot use" }));
    return routes()(m, p);
  });
  await renderUnder(async ({ main }) => {
    await run(api)(main);
    const section = main.querySelector('section[data-use="login.zip"]');
    section.querySelectorAll("button").find((b) => norm(b.textContent) === "Show assembled prompt")
      .dispatchEvent(new Event("click", { bubbles: true }));
    await flush();
    assert.match(norm(section.querySelector('[data-prompt-holder="login.zip"]').textContent), /no such slot use/);
  });
});
