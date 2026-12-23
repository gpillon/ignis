import { describe, expect, it } from "vitest";
import { jsonString, parseOrdered } from "./json.ts";
import {
  chooseRequest,
  chooseField,
  type Draft,
  EMPTY_DRAFT,
  EMPTY_SPARE,
  effortOf,
  type Evidence,
  evidenceContext,
  freeId,
  keepFile,
  loadEvidence,
  locateTarget,
  questionContext,
  newQuestion,
  type Primitive,
  type Question,
  readRequest,
  reasonsAnywhere,
  requestBody,
  restore,
  setAside,
  validate,
} from "./model.ts";

const image = { name: "a.jpg", url: "data:image/jpeg;base64,AA", width: 40, height: 20 };

function question(id: string, kind: Primitive, instructions = "Decide.", extra: Partial<Question> = {}): Question {
  return { ...newQuestion(kind, id), instructions: jsonString(instructions), ...extra };
}

const draft = (questions: Question[], evidence: Evidence = { mode: "text", text: "Evidence." }): Draft => ({
  evidence,
  questions,
  extras: [],
});

const codes = (d: Draft) => validate(d).map((f) => f.code);

describe("requestBody", () => {
  it("writes a choice's options in the order they were declared, where an object would sort them", () => {
    const body = requestBody(
      draft([
        question("pick", "choice", "Which one?", {
          options: [
            { key: "3", description: "third" },
            { key: "1", description: "first" },
            { key: "2", description: "" },
          ],
        }),
      ]),
    );
    // On the bytes, not on an object: `JSON.stringify` would emit 1, 2, 3.
    expect(body.indexOf('"3"')).toBeLessThan(body.indexOf('"1"'));
    expect(body.indexOf('"1"')).toBeLessThan(body.indexOf('"2"'));
    // A blank description sends null, which the server reads as "the key
    // describes itself".
    expect(body).toContain('"2": null');
  });

  it("writes the questions in the order they were added", () => {
    const body = requestBody(draft([question("b", "noul"), question("a", "noul")]));
    expect(body.indexOf('"b"')).toBeLessThan(body.indexOf('"a"'));
  });

  it("puts the evidence first and sends no model, so the loaded one answers", () => {
    const body = requestBody(draft([question("a", "noul")]));
    expect(body.indexOf('"state"')).toBeLessThan(body.indexOf('"questions"'));
    expect(body).not.toContain('"model"');
  });

  it("omits a noul's criteria when neither description was written, and sends only the one that was", () => {
    expect(requestBody(draft([question("a", "noul")]))).not.toContain("criteria");
    const one = requestBody(draft([question("a", "noul", "Urgent?", { yes: "Time-sensitive" })]));
    expect(one).toContain('"true": "Time-sensitive"');
    expect(one).not.toContain('"false"');
  });

  it("sends a score's levels as an ordered array and no digits", () => {
    const body = requestBody(draft([question("a", "score", "How much?", { levels: ["Low", "High"] })]));
    expect(body).toContain('"criteria": [\n        "Low",\n        "High"\n      ]');
    expect(body).not.toContain("digits");
  });

  it("sends digits for a constrained decode and never criteria, which that primitive refuses", () => {
    const body = requestBody(draft([question("n", "number", "How many?", { digits: 4, options: [{ key: "x", description: "y" }] })]));
    expect(body).toContain('"digits": 4');
    expect(body).not.toContain("criteria");
  });

  it("sends a scalar's ceiling only when one was written, because absent is what asks for the widest run", () => {
    const none = requestBody(draft([question("s", "scalar", "How many hours?")]));
    expect(none).not.toContain("digits");
    expect(none).not.toContain("criteria");
    const capped = requestBody(draft([question("s", "scalar", "How many hours?", { ceiling: 2 })]));
    expect(capped).toContain('"digits": 2');
  });

  it("does not let a scalar borrow the width a number left on the question", () => {
    // The two fields are separate on purpose: switching a question from
    // `number` to `scalar` must not send the field width as a ceiling.
    const body = requestBody(draft([question("s", "scalar", "How many hours?", { digits: 4 })]));
    expect(body).not.toContain("digits");
  });

  it("sends a JSON evidence as itself, not as a string", () => {
    const body = requestBody(draft([question("a", "noul")], { mode: "json", text: '{"order":"A-1"}' }));
    expect(body).toContain('"state": {\n    "order": "A-1"\n  }');
  });

  it("sends an image evidence as content parts, images first and the text behind them", () => {
    const body = requestBody(draft([question("a", "noul")], { mode: "image", images: [image], text: "The mark." }));
    const state = (JSON.parse(body) as { state: { type: string }[] }).state;
    expect(state.map((part) => part.type)).toEqual(["image_url", "text"]);
  });

  it("sends an image evidence with no words as the image alone", () => {
    const body = requestBody(draft([question("a", "noul")], { mode: "image", images: [image], text: "  " }));
    const state = (JSON.parse(body) as { state: { type: string }[] }).state;
    expect(state.map((part) => part.type)).toEqual(["image_url"]);
  });
});

describe("validate", () => {
  it("passes a draft the endpoint would serve", () => {
    expect(
      codes(
        draft([
          question("a", "noul", "Urgent?", { yes: "Yes it is", no: "No" }),
          question("b", "choice", "Which?", { options: [{ key: "x", description: "" }] }),
          question("c", "score", "How much?", { levels: ["Low", "High"] }),
          question("d", "number", "How many?"),
        ]),
      ),
    ).toEqual([]);
  });

  it("refuses a draft with no questions", () => {
    expect(codes(EMPTY_DRAFT)).toEqual(["no_questions"]);
  });

  it("names a blank question id, which the endpoint would accept and nobody could use", () => {
    expect(codes(draft([question("", "noul")]))).toEqual(["blank_question_id"]);
  });

  it("names a duplicate question id", () => {
    expect(codes(draft([question("a", "noul"), question("a", "noul")]))).toEqual(["duplicate_question"]);
  });

  it("names empty instructions, in every shape decide.rs calls empty", () => {
    for (const instructions of ['""', '"   "', "null", "[]", "{}"]) {
      const read = parseOrdered(instructions);
      if (!read.ok) throw new Error(instructions);
      expect(codes(draft([{ ...question("a", "noul"), instructions: read.node }])), instructions).toEqual(["empty_instructions"]);
    }
  });

  it("names a choice with no options, a blank option name and a duplicate one", () => {
    expect(codes(draft([question("a", "choice", "Which?", { options: [] })]))).toEqual(["no_options"]);
    expect(codes(draft([question("a", "choice", "Which?", { options: [{ key: " ", description: "x" }] })]))).toEqual(["unclean_option"]);
    expect(
      codes(
        draft([
          question("a", "choice", "Which?", {
            options: [
              { key: "x", description: "" },
              { key: "x", description: "" },
            ],
          }),
        ]),
      ),
    ).toEqual(["duplicate_option"]);
  });

  it("names a choice past the measured option ceiling", () => {
    const options = Array.from({ length: 257 }, (_, i) => ({ key: `o${i}`, description: "" }));
    expect(codes(draft([question("a", "choice", "Which?", { options })]))).toEqual(["too_many_options"]);
  });

  it("names a score with too few levels and one with a blank level", () => {
    expect(codes(draft([question("a", "score", "How much?", { levels: ["Only"] })]))).toEqual(["too_few_levels"]);
    expect(codes(draft([question("a", "score", "How much?", { levels: ["Low", " "] })]))).toEqual(["malformed_criteria"]);
  });

  it("names digits outside the range the endpoint serves", () => {
    for (const digits of [0, 7, 2.5]) {
      expect(codes(draft([question("a", "number", "How many?", { digits })])), String(digits)).toEqual(["digits_out_of_range"]);
    }
    for (const digits of [1, 3, 6]) {
      expect(codes(draft([question("a", "number", "How many?", { digits })])), String(digits)).toEqual([]);
    }
  });

  it("accepts a scalar with no ceiling, and names one outside the range", () => {
    expect(codes(draft([question("a", "scalar", "How many hours?")]))).toEqual([]);
    for (const ceiling of [0, 16, 2.5]) {
      expect(codes(draft([question("a", "scalar", "How many hours?", { ceiling })])), String(ceiling)).toEqual([
        "digits_out_of_range",
      ]);
    }
    // Widths a `number` refuses are legal ceilings: a field must be filled
    // and a ceiling need not.
    for (const ceiling of [1, 3, 6, 8, 15]) {
      expect(codes(draft([question("a", "scalar", "How many hours?", { ceiling })])), String(ceiling)).toEqual([]);
    }
  });

  it("names a point or a box whose evidence carries no image", () => {
    for (const kind of ["point", "box"] as const) {
      expect(codes(draft([question("a", kind, "Where?")])), kind).toEqual(["state_carries_no_image"]);
      expect(codes(draft([question("a", kind, "Where?")], { mode: "image", images: [image], text: "" })), kind).toEqual([]);
    }
  });

  it("names a JSON evidence that is not JSON, with the place it broke", () => {
    const faults = validate(draft([question("a", "noul")], { mode: "json", text: "{oops}" }));
    expect(faults.map((f) => f.code)).toEqual(["invalid_state_json"]);
    expect(faults[0].message).toContain("line 1");
  });

  it("refuses a pasted thinking control rather than sending one the endpoint answers 422 to", () => {
    const d = { ...draft([question("a", "noul")]), extras: [{ key: "enable_thinking", value: { kind: "boolean" as const, value: true } }] };
    expect(codes(d)).toEqual(["thinking_refused"]);
  });

  it("sends a pasted reasoning_effort, which asks for a reasoned decision the endpoint serves (GitHub #1002)", () => {
    const d = { ...draft([question("a", "noul")]), extras: [{ key: "reasoning_effort", value: { kind: "string" as const, value: "low" } }] };
    expect(codes(d)).toEqual([]);
  });

  it("carries the offending question's handle, so the builder can point at it", () => {
    const bad = question("", "noul");
    expect(validate(draft([bad]))[0].uid).toBe(bad.uid);
  });
});

describe("readRequest", () => {
  it("reads a body back with its option order intact", () => {
    const body = '{"state":"s","questions":{"pick":{"type":"choice","instructions":"Which?","criteria":{"3":"c","1":null,"2":"b"}}}}';
    const read = readRequest(body);
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0].options.map((o) => o.key)).toEqual(["3", "1", "2"]);
    // A null description comes back blank, which is what sends null again.
    expect(read.draft.questions[0].options[1].description).toBe("");
    expect(requestBody(read.draft)).toContain('"3"');
  });

  it("round-trips every primitive", () => {
    const original = draft([
      question("a", "noul", "Urgent?", { yes: "Y", no: "N" }),
      question("b", "choice", "Which?", { options: [{ key: "x", description: "the x" }] }),
      question("c", "score", "How much?", { levels: ["Low", "High"] }),
      question("d", "number", "How many?", { digits: 5 }),
      question("e", "scalar", "How many hours?", { ceiling: 4 }),
      question("f", "point", "Where?"),
      question("g", "box", "Bound it."),
      question("h", "locate", "Which line?"),
      question("i", "locate", "Which line?", { within: "/log", textKind: "log", locateMethod: "vote", compression: "none" }),
    ]);
    const read = readRequest(requestBody(original));
    if (!read.ok) throw new Error(read.message);
    expect(requestBody(read.draft)).toBe(requestBody(original));
  });

  it("reads a scalar's digits back as a ceiling, and keeps the absence of one", () => {
    const capped = readRequest('{"state":"s","questions":{"s":{"type":"scalar","instructions":"How many?","digits":2}}}');
    if (!capped.ok) throw new Error(capped.message);
    expect(capped.draft.questions[0].ceiling).toBe(2);
    // The width a `number` would use is untouched, so switching the type in
    // the builder does not inherit a ceiling as a field.
    expect(capped.draft.questions[0].digits).toBe(3);

    const open = readRequest('{"state":"s","questions":{"s":{"type":"scalar","instructions":"How many?"}}}');
    if (!open.ok) throw new Error(open.message);
    expect(open.draft.questions[0].ceiling).toBeNull();
    expect(requestBody(open.draft)).not.toContain("digits");
  });

  it("reads our own field names as the aliases decide.rs accepts them as", () => {
    const read = readRequest('{"state":"s","questions":{"a":{"type":"boolean","question":"Urgent?","options":{"true":"Y"}}}}');
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0]).toMatchObject({ kind: "noul", yes: "Y" });
  });

  it("reads a string state as text, a content-part list as an image, and anything else as JSON", () => {
    const text = readRequest('{"state":"hello","questions":{"a":{"type":"noul","instructions":"?"}}}');
    expect(text.ok && text.draft.evidence.mode).toBe("text");
    const parts = readRequest(
      '{"state":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA"}},{"type":"text","text":"look"}],"questions":{"a":{"type":"noul","instructions":"?"}}}',
    );
    expect(parts.ok && parts.draft.evidence).toMatchObject({ mode: "image", text: "look" });
    const object = readRequest('{"state":{"order":"A-1"},"questions":{"a":{"type":"noul","instructions":"?"}}}');
    expect(object.ok && object.draft.evidence.mode).toBe("json");
  });

  it("keeps a field it does not edit, on the request and on a question", () => {
    const body = '{"state":"s","note":"mine","questions":{"a":{"type":"noul","instructions":"?","mine":7}}}';
    const read = readRequest(body);
    if (!read.ok) throw new Error(read.message);
    const out = requestBody(read.draft);
    expect(out).toContain('"note": "mine"');
    expect(out).toContain('"mine": 7');
  });

  it("drops a pasted model name, since this tab talks to the loaded model", () => {
    const read = readRequest('{"state":"s","model":"jev-latest","questions":{"a":{"type":"noul","instructions":"?"}}}');
    if (!read.ok) throw new Error(read.message);
    expect(requestBody(read.draft)).not.toContain("jev-latest");
  });

  it("says what is wrong instead of guessing", () => {
    expect(readRequest("{oops}")).toMatchObject({ ok: false });
    expect(readRequest('"a string"').ok).toBe(false);
    expect(readRequest('{"state":"s"}')).toMatchObject({ ok: false, message: expect.stringContaining("`questions`") });
    expect(readRequest('{"questions":[]}')).toMatchObject({ ok: false, message: expect.stringContaining("JSON object") });
    expect(readRequest('{"questions":{"a":{"instructions":"?"}}}')).toMatchObject({ ok: false, message: expect.stringContaining("`type`") });
    expect(readRequest('{"questions":{"a":{"type":"vibe","instructions":"?"}}}')).toMatchObject({
      ok: false,
      message: expect.stringContaining("unknown type"),
    });
  });
});

// GitHub #1013: the undetermined option (#998) and the reasoned decision
// (#1002), on the request and on a question, as the bench writes them and as
// the JSON view reads them back.
describe("the undetermined option and the reasoned decision", () => {
  type Body = { undetermined?: string; reasoning_effort?: string; include_reasoning?: boolean; questions: Record<string, Record<string, unknown>> };
  const sent = (d: Draft) => JSON.parse(requestBody(d)) as Body;

  it("sends neither field while nothing was chosen, so the server's defaults apply", () => {
    const body = requestBody(draft([question("a", "noul"), question("b", "number")]));
    expect(body).not.toContain("undetermined");
    expect(body).not.toContain("reasoning_effort");
    expect(body).not.toContain("include_reasoning");
  });

  it("sends the request's choices between the evidence and the questions, and a question's own on the question", () => {
    const d: Draft = {
      ...draft([question("a", "noul", "Urgent?", { undetermined: "off", reasoningEffort: "none" }), question("b", "noul")]),
      undetermined: "answer",
      reasoningEffort: "low",
      includeReasoning: true,
    };
    const body = sent(d);
    expect(body).toMatchObject({ undetermined: "answer", reasoning_effort: "low", include_reasoning: true });
    expect(body.questions.a).toMatchObject({ undetermined: "off", reasoning_effort: "none" });
    expect(body.questions.b).not.toHaveProperty("undetermined");
    expect(body.questions.b).not.toHaveProperty("reasoning_effort");
    // Where the bench shows them: under the evidence, above the questions.
    const text = requestBody(d);
    expect(text.indexOf('"state"')).toBeLessThan(text.indexOf('"undetermined": "answer"'));
    expect(text.indexOf('"include_reasoning"')).toBeLessThan(text.indexOf('"questions"'));
  });

  it("keeps a locate's undetermined on the question and never sends it, since a locate keeps its own not-found", () => {
    const body = sent(draft([question("l", "locate", "Which line?", { undetermined: "hidden", reasoningEffort: "low" })], { mode: "text", text: "a\nb" }));
    expect(body.questions.l).not.toHaveProperty("undetermined");
    expect(body.questions.l.reasoning_effort).toBe("low");
  });

  it("reads them back from the JSON view, so the controls and the body are one request", () => {
    const d: Draft = {
      ...draft([question("a", "noul", "Urgent?", { undetermined: "hidden", reasoningEffort: "none" })]),
      undetermined: "off",
      reasoningEffort: "medium",
      includeReasoning: true,
    };
    const read = readRequest(requestBody(d));
    if (!read.ok) throw new Error(read.message);
    expect(read.draft).toMatchObject({ undetermined: "off", reasoningEffort: "medium", includeReasoning: true, extras: [] });
    expect(read.draft.questions[0]).toMatchObject({ undetermined: "hidden", reasoningEffort: "none", extras: [] });
    expect(requestBody(read.draft)).toBe(requestBody(d));
    // A request's `none` is its empty choice, as an absent field is; a
    // question's is an answer of its own, winning over the request's effort.
    const none = readRequest('{"state":"s","reasoning_effort":"none","questions":{"a":{"type":"noul","instructions":"?"}}}');
    if (!none.ok) throw new Error(none.message);
    expect(none.draft.reasoningEffort).toBeUndefined();
    expect(requestBody(none.draft)).not.toContain("reasoning_effort");
  });

  it("keeps a value no control names as written, and refuses it in the server's words", () => {
    const read = readRequest(
      '{"state":"s","undetermined":"maybe","questions":{"a":{"type":"noul","instructions":"?","undetermined":"sometimes","reasoning_effort":"lots"}}}',
    );
    if (!read.ok) throw new Error(read.message);
    const body = requestBody(read.draft);
    for (const kept of ['"undetermined": "maybe"', '"undetermined": "sometimes"', '"reasoning_effort": "lots"']) expect(body).toContain(kept);
    expect(codes(read.draft)).toEqual(["undetermined_unknown", "undetermined_unknown", "reasoning_effort_unknown"]);
    // `off` is `none` on the wire (Qwen4-35B-A3B's word): sent as written, and not a fault.
    const off = readRequest('{"state":"s","reasoning_effort":"off","questions":{"a":{"type":"noul","instructions":"?"}}}');
    if (!off.ok) throw new Error(off.message);
    expect(requestBody(off.draft)).toContain('"reasoning_effort": "off"');
    expect(codes(off.draft)).toEqual([]);
  });

  it("reads a question's off as its own none, as the server does, so it does not reason under a request that does", () => {
    const read = readRequest('{"state":"s","reasoning_effort":"low","questions":{"a":{"type":"noul","instructions":"?","reasoning_effort":"off"}}}');
    if (!read.ok) throw new Error(read.message);
    const [asked] = read.draft.questions;
    expect(asked).toMatchObject({ reasoningEffort: "none", extras: [] });
    expect(effortOf(read.draft, asked)).toBeNull();
    expect(reasonsAnywhere(read.draft)).toBe(false);
    expect(codes(read.draft)).toEqual([]);
  });

  it("refuses the field on a locate and hidden or answer on a point the heads answer, as the endpoint does", () => {
    const locate = readRequest('{"state":"a\\nb","questions":{"l":{"type":"locate","instructions":"?","undetermined":"hidden"}}}');
    if (!locate.ok) throw new Error(locate.message);
    expect(requestBody(locate.draft)).toContain('"undetermined": "hidden"');
    expect(codes(locate.draft)).toEqual(["undetermined_unsupported"]);
    const evidence: Evidence = { mode: "image", images: [image], text: "" };
    expect(codes(draft([question("p", "point", "Where?", { method: "head", undetermined: "hidden" })], evidence))).toEqual(["undetermined_unsupported"]);
    expect(codes(draft([question("p", "point", "Where?", { method: "head", undetermined: "off" })], evidence))).toEqual([]);
    expect(codes(draft([question("p", "point", "Where?", { method: "chain", undetermined: "answer" })], evidence))).toEqual([]);
  });

  it("replaces a value kept as written once a control chooses one, rather than sending both", () => {
    const read = readRequest('{"state":"s","undetermined":"maybe","questions":{"a":{"type":"noul","instructions":"?","reasoning_effort":"lots"}}}');
    if (!read.ok) throw new Error(read.message);
    const chosen = chooseRequest(read.draft, "undetermined", "hidden");
    const question = chooseField(chosen.questions[0], "reasoningEffort", "low");
    const body = requestBody({ ...chosen, questions: [question] });
    expect(body.match(/"undetermined"/g)).toHaveLength(1);
    expect(body.match(/"reasoning_effort"/g)).toHaveLength(1);
    expect(sent({ ...chosen, questions: [question] })).toMatchObject({ undetermined: "hidden", questions: { a: { reasoning_effort: "low" } } });
  });
});

describe("setAside and restore", () => {
    it("gives each mode back what it last held, and never what another mode held", () => {
    let spare = setAside(EMPTY_SPARE, { mode: "text", text: "prose" });
    spare = setAside(spare, { mode: "json", text: '{"a":1}' });
    spare = setAside(spare, { mode: "image", images: [image], text: "the words" });
    expect(restore(spare, "text")).toEqual({ mode: "text", text: "prose" });
    expect(restore(spare, "json")).toEqual({ mode: "json", text: '{"a":1}' });
    expect(restore(spare, "image")).toEqual({ mode: "image", images: [image], text: "the words" });
  });

  it("starts each mode empty, so a freshly replaced draft carries no history", () => {
    expect(restore(EMPTY_SPARE, "text")).toEqual({ mode: "text", text: "" });
    expect(restore(EMPTY_SPARE, "image")).toEqual({ mode: "image", images: [], text: "" });
  });

  it("gives a loaded file back as the file, not as its text", () => {
    const log = { mode: "text", text: "a\nb", file: { name: "app.log", size: 3 } } as const;
    const spare = setAside(setAside(EMPTY_SPARE, log), { mode: "json", text: "[]", file: { name: "t.json", size: 2 } });
    expect(restore(spare, "text")).toEqual(log);
    expect(restore(spare, "json")).toEqual({ mode: "json", text: "[]", file: { name: "t.json", size: 2 } });
  });
});

// A file from disk as the evidence (evidenceFile.ts): its name is the bench's
// and never the wire's, a draft that asks nothing is given a locate, and a
// JSON-view edit that leaves the state alone leaves the file a file.
describe("a loaded file", () => {
  const file = { name: "prod-api.log", size: 42 };
  const log: Evidence = { mode: "text", text: "09:14 INFO up\n09:15 ERROR down", file };

  it("is sent as its text and nothing else", () => {
    const body = requestBody(draft([question("where", "locate")], log));
    expect(body).not.toContain("prod-api.log");
    expect(JSON.parse(body).state).toBe("09:14 INFO up\n09:15 ERROR down");
  });

  it("comes with a locate to write when the draft asks nothing yet, and leaves the questions of one that does", () => {
    const empty = loadEvidence(EMPTY_DRAFT, EMPTY_SPARE, log);
    expect(empty.draft.evidence).toBe(log);
    expect(empty.draft.questions.map((q) => [q.kind, q.id])).toEqual([["locate", "locate"]]);
    const asked = draft([question("q", "noul")]);
    expect(loadEvidence(asked, EMPTY_SPARE, log).draft.questions).toBe(asked.questions);
    // A picture is not searched for a line.
    expect(loadEvidence(EMPTY_DRAFT, EMPTY_SPARE, { mode: "image", images: [image], text: "" }).draft.questions).toEqual([]);
  });

  it("sets aside what the draft held when it changes the evidence's shape", () => {
    const typed = draft([], { mode: "text", text: "typed by hand" });
    const loaded = loadEvidence(typed, EMPTY_SPARE, { mode: "json", text: "[1, 2]", file });
    expect(restore(loaded.spare, "text")).toEqual({ mode: "text", text: "typed by hand" });
    // The same shape is replaced, not set aside.
    expect(loadEvidence(typed, EMPTY_SPARE, log).spare.text).toBe("");
  });

  it("stays the same file through a JSON-view edit that leaves the state alone", () => {
    expect(keepFile(log, { mode: "text", text: "09:14 INFO up\n09:15 ERROR down" })).toBe(log);
    expect(keepFile(log, { mode: "text", text: "edited" })).toEqual({ mode: "text", text: "edited" });
    // The view re-indents a JSON file; the state is still the one loaded.
    const records: Evidence = { mode: "json", text: '[{"id":1},{"id":2}]', file };
    const reread = readRequest(requestBody(draft([question("q", "locate")], records)));
    expect(reread.ok && keepFile(records, reread.draft.evidence)).toBe(records);
  });

  it("is cut once per evidence, however many times the questions are edited", () => {
    expect(locateTarget(log, "")).toBe(locateTarget(log, ""));
    expect(locateTarget({ ...log }, "")).not.toBe(locateTarget(log, ""));
  });
});

describe("freeId", () => {
  it("takes the stem when it is free and counts up when it is not", () => {
    expect(freeId([], "answer")).toBe("answer");
    expect(freeId([question("answer", "noul")], "answer")).toBe("answer_2");
    expect(freeId([question("answer", "noul"), question("answer_2", "noul")], "answer")).toBe("answer_3");
  });
});

// How a point or a box is answered (GitHub #260, #263). Absent is not a
// missing choice: it is the default the endpoint would pick, and the two do
// not pick alike — a point follows the load (head where the artifact has a
// calibrated pointing head, chain where it has none) and a box is the chain
// on every load. Neither is resolvable from here, so neither is guessed at.
describe("a spatial question's method", () => {
  const withImage = (questions: Question[]) => draft(questions, { mode: "image", images: [image], text: "" });

  it("sends nothing when none was chosen, and the name when one was", () => {
    expect(requestBody(withImage([question("p", "point", "Where?")]))).not.toContain("method");
    const asked = requestBody(withImage([question("p", "point", "Where?", { method: "chain" })]));
    expect(asked).toContain('"method": "chain"');
  });

  it("is a box's too, and says so on the wire", () => {
    // GitHub #263: a head box is the head set's extent, read in the same one
    // pass, and it is an opt-in — so the field has to leave the tab.
    expect(requestBody(withImage([question("b", "box", "Where?", { method: "head" })]))).toContain('"method": "head"');
    // Absent is still absent: `chain` is what a box gets by default, but
    // writing the name would pin a default the endpoint owns.
    expect(requestBody(withImage([question("b", "box", "Where?")]))).not.toContain("method");
  });

  it("round-trips without doubling the field", () => {
    const body = '{"state":"s","questions":{"p":{"type":"box","instructions":"Where?","digits":3,"method":"head"}}}';
    const read = readRequest(body);
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0].method).toBe("head");
    expect(read.draft.questions[0].extras).toEqual([]);
    expect(requestBody(read.draft).match(/"method"/g)).toHaveLength(1);
  });

  it("ignores a method left over on a primitive that has one way of being answered", () => {
    // Choosing `head` on a point and then switching the type must not block
    // the request: the field is simply not sent from there, where the
    // endpoint would refuse it.
    const scalar = draft([question("s", "scalar", "How hot?", { method: "head" })]);
    expect(validate(scalar).filter((f) => f.code.startsWith("method"))).toEqual([]);
    expect(requestBody(scalar)).not.toContain("method");
    const noul = draft([question("n", "noul", "Well?", { method: "chain" })]);
    expect(validate(noul).filter((f) => f.code.startsWith("method"))).toEqual([]);
    expect(requestBody(noul)).not.toContain("method");
  });

  it("keeps a spelling neither method covers, and refuses it naming both", () => {
    const read = readRequest('{"state":"s","questions":{"p":{"type":"point","instructions":"Where?","method":"attention"}}}');
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0].method).toBeNull();
    // The body still carries what was written, so the server still answers the
    // 422 this fault is the mirror of.
    expect(requestBody(read.draft)).toContain('"method": "attention"');
    const faults = validate(read.draft);
    expect(faults.map((f) => f.code)).toContain("method_unknown");
    expect(faults.find((f) => f.code === "method_unknown")?.message).toContain('"head" and "chain"');
  });
});

// A `locate` (GitHub #277, #275): it declares no options and generates
// nothing, so it sends none of the fields the others carry — `decide.rs`
// refuses `criteria`, `digits` and `method` on one — and it owns `within`,
// which it refuses on everything else.
describe("a locate", () => {
  const log: Evidence = { mode: "text", text: "09:14 INFO up\n09:15 ERROR down\n09:16 INFO up" };
  const state: Evidence = { mode: "json", text: '{"account": "a", "tickets": ["one", "two"], "notes": "x\\ny"}' };

  it("sends its type and instructions and nothing else when it searches the whole evidence", () => {
    const body = requestBody(draft([question("where", "locate", "Which line failed?")], log));
    const sent = JSON.parse(body).questions.where;
    expect(sent).toEqual({ type: "locate", instructions: "Which line failed?" });
  });

  it("sends within when it names a part, and never from another type", () => {
    const pointed = requestBody(draft([question("t", "locate", "Which ticket?", { within: "/tickets" })], state));
    expect(JSON.parse(pointed).questions.t.within).toBe("/tickets");
    // Switching a locate to a noul keeps the pointer on the question, for the
    // switch back, and leaves it off the wire, where it would be refused.
    const switched = requestBody(draft([question("t", "noul", "Any ticket?", { within: "/tickets" })], state));
    expect(switched).not.toContain("within");
  });

  it("round-trips within without doubling it", () => {
    const read = readRequest('{"state":{"log":"a\\nb"},"questions":{"l":{"type":"locate","instructions":"Which?","within":"/log"}}}');
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0].kind).toBe("locate");
    expect(read.draft.questions[0].within).toBe("/log");
    expect(read.draft.questions[0].extras).toEqual([]);
    expect(requestBody(read.draft).match(/"within"/g)).toHaveLength(1);
  });

  it("is sendable over text evidence, whose lines it reads, and over a JSON part it points at", () => {
    expect(codes(draft([question("l", "locate", "Which?")], log))).toEqual([]);
    expect(codes(draft([question("l", "locate", "Which?", { within: "/notes" })], state))).toEqual([]);
  });

  it("reports the refusals the endpoint would answer, on the question", () => {
    const image: Evidence = { mode: "image", images: [{ name: "a.jpg", url: "data:,", width: 1, height: 1 }], text: "" };
    expect(codes(draft([question("l", "locate", "Which?")], image))).toEqual(["locate_needs_json_state"]);
    expect(codes(draft([question("l", "locate", "Which?", { within: "tickets" })], state))).toEqual(["locate_within_malformed"]);
    expect(codes(draft([question("l", "locate", "Which?", { within: "/ticket" })], state))).toEqual(["locate_within_not_found"]);
    expect(codes(draft([question("l", "locate", "Which?", { within: "/account" })], state))).toEqual(["locate_too_few_segments"]);
    expect(codes(draft([question("l", "locate", "Which?")], state))).toEqual(["locate_target_unsegmentable"]);
    const fault = validate(draft([question("l", "locate", "Which?", { within: "/ticket" })], state))[0];
    expect(fault.uid).toBeDefined();
    expect(fault.message).toContain('Question "l"');
  });

  it("says nothing more about JSON evidence that does not parse than that it does not", () => {
    expect(codes(draft([question("l", "locate", "Which?")], { mode: "json", text: "{" }))).toEqual(["invalid_state_json"]);
  });
});

// A locate's route (GitHub #278, spec 22): `kind`, `method` and
// `compression`, three enums each absent by default — absent is `auto`, the
// `shortlist`, and the compression the resolved kind reads best with.
describe("a locate's route", () => {
  const log: Evidence = { mode: "text", text: "09:14 INFO up\n09:15 ERROR down\n09:16 INFO up" };
  const records: Evidence = { mode: "json", text: '{"tickets": [{"id": 1}, {"id": 2}], "notes": "a\\nb"}' };
  const sent = (q: Question, evidence: Evidence = log) => JSON.parse(requestBody(draft([q], evidence))).questions[q.id];

  it("sends no field for a default", () => {
    expect(sent(question("l", "locate", "Which?"))).toEqual({ type: "locate", instructions: "Which?" });
  });

  it("sends each field that was chosen, by its wire name", () => {
    expect(sent(question("l", "locate", "Which?", { textKind: "log" }))).toEqual({ type: "locate", instructions: "Which?", kind: "log" });
    expect(sent(question("l", "locate", "Which?", { locateMethod: "vote" }))).toEqual({ type: "locate", instructions: "Which?", method: "vote" });
    expect(sent(question("l", "locate", "Which?", { compression: "none" }))).toEqual({ type: "locate", instructions: "Which?", compression: "none" });
    expect(sent(question("t", "locate", "Which?", { within: "/tickets", textKind: "records", compression: "template_fold" }), records)).toEqual({
      type: "locate",
      instructions: "Which?",
      within: "/tickets",
      kind: "records",
      compression: "template_fold",
    });
  });

  it("keeps the route on a question switched to another type, and sends none of it from there", () => {
    const route = { textKind: "prose", locateMethod: "vote", compression: "none" } as const;
    expect(sent(question("n", "noul", "Well?", route))).toEqual({ type: "noul", instructions: "Well?" });
    // A point's own method goes out; the locate's does not ride along.
    const image: Evidence = { mode: "image", images: [{ name: "a.jpg", url: "data:,", width: 1, height: 1 }], text: "" };
    const point = sent(question("p", "point", "Where?", { ...route, method: "head" }), image);
    expect(point.method).toBe("head");
    expect(point).not.toHaveProperty("kind");
    expect(point).not.toHaveProperty("compression");
    expect(validate(draft([question("n", "noul", "Well?", route)], log))).toEqual([]);
  });

  it("round-trips the route without doubling a field", () => {
    const body = '{"state":"a\\nb","questions":{"l":{"type":"locate","instructions":"Which?","kind":"prose","method":"vote","compression":"none"}}}';
    const read = readRequest(body);
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0]).toMatchObject({ textKind: "prose", locateMethod: "vote", compression: "none", extras: [] });
    const out = requestBody(read.draft);
    for (const key of ["kind", "method", "compression"]) expect(out.match(new RegExp(`"${key}"`, "g")), key).toHaveLength(1);
  });

  it("reads auto and shortlist as the empty choice, which the endpoint reads as the same request", () => {
    const read = readRequest('{"state":"a\\nb","questions":{"l":{"type":"locate","instructions":"Which?","kind":"auto","method":"shortlist"}}}');
    if (!read.ok) throw new Error(read.message);
    expect(read.draft.questions[0]).toMatchObject({ textKind: null, locateMethod: null, extras: [] });
    expect(JSON.parse(requestBody(read.draft)).questions.l).toEqual({ type: "locate", instructions: "Which?" });
  });

  it("keeps a method the type does not name, and refuses it naming the type's own", () => {
    // A point's `head` on a locate is not read as a point's and left off the
    // wire: the endpoint refuses it naming the shortlist and the vote.
    const head = readRequest('{"state":"a\\nb","questions":{"l":{"type":"locate","instructions":"Which?","method":"head"}}}');
    if (!head.ok) throw new Error(head.message);
    expect(head.draft.questions[0].method).toBeNull();
    expect(requestBody(head.draft)).toContain('"method": "head"');
    expect(validate(head.draft).find((f) => f.code === "method_unknown")?.message).toContain('"shortlist" and "vote"');
    // And a locate's `vote` on a point is the point's to refuse.
    const vote = readRequest('{"state":"s","questions":{"p":{"type":"point","instructions":"Where?","method":"vote"}}}');
    if (!vote.ok) throw new Error(vote.message);
    expect(vote.draft.questions[0].locateMethod).toBeNull();
    expect(requestBody(vote.draft)).toContain('"method": "vote"');
    expect(validate(vote.draft).find((f) => f.code === "method_unknown")?.message).toContain('"head" and "chain"');
  });

  it("replaces a kept spelling with the value chosen for it, rather than sending both", () => {
    const read = readRequest('{"state":"a\\nb","questions":{"l":{"type":"locate","instructions":"Which?","method":"head","kind":"table","mine":1}}}');
    if (!read.ok) throw new Error(read.message);
    let chosen = chooseField(read.draft.questions[0], "locateMethod", "vote");
    chosen = chooseField(chosen, "textKind", null);
    const body = requestBody({ ...read.draft, questions: [chosen] });
    expect(body.match(/"method"/g)).toHaveLength(1);
    expect(body).toContain('"method": "vote"');
    expect(body).not.toContain('"kind"');
    // A field the route does not own stays where it was.
    expect(body).toContain('"mine": 1');
    expect(validate({ ...read.draft, questions: [chosen] })).toEqual([]);
  });

  it("keeps a kind or a compression no value covers, and refuses it — unknown on a locate, unsupported elsewhere", () => {
    const unknown = readRequest('{"state":"a\\nb","questions":{"l":{"type":"locate","instructions":"Which?","kind":"table","compression":"zip"}}}');
    if (!unknown.ok) throw new Error(unknown.message);
    expect(requestBody(unknown.draft)).toContain('"kind": "table"');
    expect(requestBody(unknown.draft)).toContain('"compression": "zip"');
    const faults = validate(unknown.draft);
    expect(faults.map((f) => f.code)).toEqual(["kind_unknown", "compression_unknown"]);
    expect(faults[0].message).toContain('"auto", "log", "prose" and "records"');
    expect(faults[1].message).toContain('"template_fold" and "none"');
    const noul = readRequest('{"state":"s","questions":{"n":{"type":"noul","instructions":"Well?","kind":"table","compression":"zip"}}}');
    if (!noul.ok) throw new Error(noul.message);
    expect(validate(noul.draft).map((f) => f.code)).toEqual(["kind_unsupported", "compression_unsupported"]);
  });

  it("refuses a fold under a vote and a fold of prose, and serves every other combination", () => {
    expect(codes(draft([question("l", "locate", "Which?", { locateMethod: "vote", compression: "template_fold" })], log))).toEqual([
      "compression_unsupported",
    ]);
    expect(codes(draft([question("l", "locate", "Which?", { textKind: "prose", compression: "template_fold" })], log))).toEqual([
      "compression_unsupported",
    ]);
    for (const textKind of [null, "log", "prose"] as const) {
      for (const locateMethod of [null, "vote"] as const) {
        for (const compression of [null, "template_fold", "none"] as const) {
          if (compression === "template_fold" && (locateMethod === "vote" || textKind === "prose")) continue;
          const combination = `${textKind}/${locateMethod}/${compression}`;
          expect(codes(draft([question("l", "locate", "Which?", { textKind, locateMethod, compression })], log)), combination).toEqual([]);
        }
      }
    }
    // A records array folds: that is the log route over its records, opt-in.
    expect(codes(draft([question("t", "locate", "Which?", { within: "/tickets", textKind: "records", compression: "template_fold" })], records))).toEqual([]);
  });

  it("refuses a kind the target contradicts, both ways", () => {
    expect(codes(draft([question("l", "locate", "Which?", { textKind: "records" })], log))).toEqual(["kind_mismatch"]);
    expect(codes(draft([question("l", "locate", "Which?", { within: "/notes", textKind: "records" })], records))).toEqual(["kind_mismatch"]);
    for (const textKind of ["log", "prose"] as const) {
      const faults = validate(draft([question("t", "locate", "Which?", { within: "/tickets", textKind })], records));
      expect(faults.map((f) => f.code), textKind).toEqual(["kind_mismatch"]);
      expect(faults[0].message).toContain('kind "records" with compression "template_fold"');
    }
    expect(codes(draft([question("t", "locate", "Which?", { within: "/tickets", textKind: "records" })], records))).toEqual([]);
  });
});

describe("the dictation context (spec speech/04, AC 7)", () => {
  const asks = (text: string) => ({ ...newQuestion("noul", "q"), instructions: jsonString(text) });
  const json = { ...newQuestion("noul", "j"), instructions: { kind: "object" as const, entries: [{ key: "ask", value: { kind: "string" as const, value: "raw" } }] } };

  it("is the evidence typed here, then the question, for a question", () => {
    expect(questionContext({ mode: "text", text: "Il profilo GPU è verde." }, asks("È pronto?"))).toBe("Il profilo GPU è verde.\n\nÈ pronto?");
  });

  it("is the questions' prose, then the evidence, for the evidence", () => {
    expect(evidenceContext([asks("È pronto?"), json, asks("Chi firma?")], { mode: "text", text: "Il log." })).toBe("È pronto?\n\nChi firma?\n\nIl log.");
  });

  it("never carries JSON, nor an evidence loaded from a file", () => {
    expect(questionContext({ mode: "json", text: '{"order": "A-4471"}' }, asks("È pronto?"))).toBe("È pronto?");
    expect(questionContext({ mode: "text", text: "a huge log", file: { name: "prod.log", size: 6 << 20 } }, asks("Errori?"))).toBe("Errori?");
    expect(evidenceContext([json], { mode: "text", text: "Il log." })).toBe("Il log.");
  });
});
