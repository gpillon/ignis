import { describe, expect, it } from "vitest";
import { mockDecide } from "./mockDecide.ts";

// The dev mock (GitHub #247). What matters here is that it answers in the
// shapes the tab reads, and that it honours the two properties the tab is
// built around: the declared option order, and `output_tokens` staying 0 for a
// readout.

type Body = {
  model: string;
  answers: Record<string, Record<string, unknown>>;
  usage: { input_tokens: number; output_tokens: number };
};

const send = (body: unknown) => {
  const raw = typeof body === "string" ? body : JSON.stringify(body);
  const { status, body: out } = mockDecide(raw);
  return { status, body: out as Body };
};

describe("mockDecide", () => {
  it("answers a noul with a probability and generates nothing", () => {
    const { status, body } = send({ state: "s", questions: { a: { type: "noul", instructions: "Urgent?" } } });
    expect(status).toBe(200);
    expect(body.answers.a.type).toBe("noul");
    expect(body.answers.a.noul).toBeGreaterThan(0);
    expect(body.answers.a.noul).toBeLessThan(1);
    expect(body.usage.output_tokens).toBe(0);
  });

  it("picks a choice from the options the request declared, integer-like keys included", () => {
    // Read through the ordered parser, so the option at position 0 really is
    // the one written first. The response map itself is unordered, exactly as
    // the server's `BTreeMap` is — the tab reads order off the request.
    const raw = '{"state":"s","questions":{"pick":{"type":"choice","instructions":"Which?","criteria":{"3":"c","1":"a","2":"b"}}}}';
    const { body } = send(raw);
    const probabilities = body.answers.pick.probabilities as Record<string, number>;
    expect(Object.keys(probabilities).sort()).toEqual(["1", "2", "3"]);
    // Shares of the whole, the undetermined option's beside them under the server's default (GitHub #998).
    expect(Object.values(probabilities).reduce((a, b) => a + b, 0) + (body.answers.pick.undetermined as number)).toBeCloseTo(1, 2);
    const winner = body.answers.pick.choice as string;
    expect(probabilities[winner]).toBe(Math.max(...Object.values(probabilities)));
  });

  it("answers a score between its levels, with a legend and one probability per level", () => {
    const { body } = send({ state: "s", questions: { s: { type: "score", instructions: "How much?", criteria: ["Low", "Mid", "High"] } } });
    const answer = body.answers.s as { score: number; legend: Record<string, string>; probabilities: Record<string, number> };
    expect(Object.keys(answer.legend)).toEqual(["0", "1", "2"]);
    expect(answer.score).toBeGreaterThanOrEqual(0);
    expect(answer.score).toBeLessThanOrEqual(2);
    expect(Object.keys(answer.probabilities)).toHaveLength(3);
  });

  it("generates a digit per place for a number, and counts them", () => {
    const { body } = send({ state: "s", questions: { n: { type: "number", instructions: "How many?", digits: 4 } } });
    const answer = body.answers.n as { number: number; digits: { digit: number; probability: number }[] };
    expect(answer.digits).toHaveLength(4);
    expect(String(answer.number).length).toBeLessThanOrEqual(4);
    // Confidence falls across the places, the way a measured trace does.
    expect(answer.digits[0].probability).toBeGreaterThan(answer.digits[3].probability);
    expect(body.usage.output_tokens).toBe(4);
  });

  it("lets a scalar choose its own width under the ceiling, and bills the brace that closed it", () => {
    const { body } = send({ state: "s", questions: { s: { type: "scalar", instructions: "How many hours?", digits: 4 } } });
    const answer = body.answers.s as { type: string; value: number; text: string; uncertainty: number; digits: { digit: number }[] };
    expect(answer.type).toBe("scalar");
    expect(answer.value).toBe(Number(answer.text));
    // The trace is the digits alone: the point and the sign were steps of the
    // run and hold no place.
    // The trace and the spelling are the same digits in the same order: a
    // column the text does not carry is the one fault this card exists to
    // show, so the mock must never manufacture one.
    expect(answer.text.replace(/[-.]/g, "")).toBe(answer.digits.map((d) => d.digit).join(""));
    expect(answer.digits.length).toBeLessThanOrEqual(4);
    expect(body.usage.output_tokens).toBe(answer.text.length + 1);
  });

  it("answers a scalar with no ceiling at all, which is the request this primitive exists for", () => {
    const { body } = send({ state: "s", questions: { s: { type: "scalar", instructions: "How much?" } } });
    const answer = body.answers.s as { type: string; digits: unknown[] };
    expect(answer.type).toBe("scalar");
    // Nothing declared asks for the server's default ceiling, which is 8 and
    // not the 15 it would serve on request.
    expect(answer.digits.length).toBeLessThanOrEqual(8);
  });

  it("refuses a point when the state carried no image, on that question alone", () => {
    const { body } = send({
      state: "just words",
      questions: { p: { type: "point", instructions: "Where?" }, a: { type: "noul", instructions: "Urgent?" } },
    });
    expect(body.answers.p).toMatchObject({ type: "error", code: "state_carries_no_image" });
    expect(body.answers.a.type).toBe("noul");
  });

  it("answers a point in the pixels of the JPEG it was handed", () => {
    const state = [{ type: "image_url", image_url: { url: jpeg(64, 32) } }];
    const { body } = send({ state, questions: { p: { type: "point", instructions: "Where?", digits: 3 } } });
    const answer = body.answers.p as { type: string; pixels: Record<string, number> };
    expect(answer.type).toBe("point");
    expect(answer.pixels.x).toBeGreaterThanOrEqual(0);
    expect(answer.pixels.x).toBeLessThanOrEqual(64);
    expect(answer.pixels.y).toBeLessThanOrEqual(32);
  });

  it("draws a box that is not inside out", () => {
    const state = [{ type: "image_url", image_url: { url: jpeg(100, 100) } }];
    const { body } = send({ state, questions: { b: { type: "box", instructions: "Bound it." } } });
    const answer = body.answers.b as { pixels: Record<string, number> };
    expect(answer.pixels.x1).toBeGreaterThan(answer.pixels.x0);
    expect(answer.pixels.y1).toBeGreaterThan(answer.pixels.y0);
  });

  it("fails one question on /error and the whole request on /full", () => {
    const one = send({ state: "s", questions: { a: { type: "noul", instructions: "/error" }, b: { type: "noul", instructions: "ok" } } });
    expect(one.body.answers.a.type).toBe("error");
    expect(one.body.answers.b.type).toBe("noul");
    expect(send({ state: "/full", questions: { a: { type: "noul", instructions: "?" } } }).status).toBe(503);
  });

  it("refuses a body that is not a request", () => {
    expect(send("{oops}").status).toBe(400);
    expect(send({ state: "s", questions: {} }).status).toBe(422);
  });

  it("answers a vote with a segment that owns a key, in whole votes of the heads, and generates nothing", () => {
    // The vote is pinned by name (spec 22): the shortlist is the default now.
    const state = { log: "a start\n\nb middle\nc end", tickets: [{ id: 1 }, { id: 2 }, { id: 3 }] };
    const { status, body } = send({
      state,
      questions: {
        line: { type: "locate", instructions: "Which line?", within: "/log", method: "vote" },
        item: { type: "locate", instructions: "Which ticket?", within: "/tickets", method: "vote" },
      },
    });
    expect(status).toBe(200);
    const line = body.answers.line as unknown as Located;
    // The blank line is segment 1, and a locate never names it.
    expect([0, 2, 3]).toContain(line.segment);
    expect(line.value).toBe(state.log.split("\n")[line.segment!]);
    expect(line.confidence).toBe(line.ranking[0].share);
    expect(line.ranking.length).toBeLessThanOrEqual(5);
    for (const { share } of line.ranking) expect(Number.isInteger(share * 32)).toBe(true);
    const shares = line.ranking.map((r) => r.share);
    expect(shares).toEqual([...shares].sort((a, b) => b - a));
    // GitHub #278: it names what answered it, reads as it is, carries no
    // `found`, and points at its winner alone.
    expect(line).toMatchObject({ method: "vote", compression: "none" });
    expect(line).not.toHaveProperty("found");
    expect(line.pointers).toEqual([{ segment: line.segment, value: line.value, share: line.confidence }]);
    const item = body.answers.item as unknown as Located;
    expect(item.kind).toBe("records");
    expect(item.value).toEqual(state.tickets[item.segment!]);
    expect(body.usage.output_tokens).toBe(0);
  });

  it("refuses a locate over content parts, and a within that names nothing, the whole request", () => {
    const parts = [{ type: "text", text: "a\nb" }];
    expect(send({ state: parts, questions: { l: { type: "locate", instructions: "Which?" } } }).status).toBe(422);
    const missing = send({ state: { log: "a\nb" }, questions: { l: { type: "locate", instructions: "Which?", within: "/logs" } } });
    expect(missing.status).toBe(422);
    expect(JSON.stringify(missing.body)).toContain("locate_within_not_found");
  });

  it("answers the same question the same way twice", () => {
    const request = { state: "s", questions: { a: { type: "noul", instructions: "Urgent?" } } };
    expect(send(request).body.answers).toEqual(send(request).body.answers);
  });
});

/** A `locate` answer as the mock writes it (GitHub #278). */
type Located = {
  type: "locate";
  kind: string;
  method: string;
  compression: string;
  found?: number;
  segment: number | null;
  value: unknown;
  confidence: number | null;
  ranking: { segment: number; share: number }[];
  pointers: { segment: number; value: unknown; share: number }[];
};

// A locate's route (GitHub #278, spec 22): every combination the server
// serves answers with its shape, `found` on the three measured routes alone,
// "not found" among them; every one it refuses is refused.
describe("mockDecide's locate routes", () => {
  const LOG = [
    "09:14:02 INFO  gateway GET /v1/orders 200 41ms",
    "09:14:07 INFO  auth    user 6121 signed in",
    "09:15:40 ERROR orders  pg: FATAL sorry, too many clients already",
    "",
    "09:15:41 ERROR orders  POST /v1/orders 500 12ms",
    "09:16:03 INFO  deploy  replica api-2 healthy",
    "09:17:10 INFO  deploy  rollout of api v2.41.0 complete",
  ].join("\n");
  const PROSE = [
    "# The kiln",
    "A kiln is a thermally insulated chamber used for firing clay.",
    "Its temperature is raised slowly over many hours.",
    "",
    "# The glaze",
    "Glaze is a layer of glass fused to a ceramic body.",
    "It melts only when the kiln is hot enough.",
  ].join("\n");
  const TICKETS = [
    { id: 311, subject: "Export button greyed out" },
    { id: 312, subject: "Billed twice for March" },
    { id: 313, subject: "2FA code never arrives" },
  ];
  const state = { log: LOG, prose: PROSE, tickets: TICKETS, notes: ["first note", "second note", "third note"] };

  const ask = (question: Record<string, unknown>, id = "q") => {
    const { status, body } = send({ state, questions: { [id]: { type: "locate", instructions: "Which one?", ...question } } });
    return { status, answer: body.answers?.[id] as unknown as Located, error: (body as unknown as { error?: { code: string; message: string } }).error };
  };

  /** What every answer holds whatever its route: a ranking best first, and pointers at 0.05 or more with their values. */
  const wellFormed = (answer: Located, values: unknown[]) => {
    expect(answer.type).toBe("locate");
    expect(answer.ranking.length).toBeGreaterThan(0);
    expect(answer.ranking.length).toBeLessThanOrEqual(5);
    const shares = answer.ranking.map((r) => r.share);
    expect(shares).toEqual([...shares].sort((a, b) => b - a));
    if (answer.segment === null) {
      expect(answer.value).toBeNull();
      expect(answer.confidence).toBeNull();
      expect(answer.pointers).toEqual([]);
      return;
    }
    expect(answer.value).toEqual(values[answer.segment]);
    expect(answer.ranking[0]).toEqual({ segment: answer.segment, share: answer.confidence });
    expect(answer.pointers[0]).toEqual({ segment: answer.segment, value: answer.value, share: answer.confidence });
    for (const pointer of answer.pointers.slice(1)) expect(pointer.share).toBeGreaterThanOrEqual(0.05);
    for (const pointer of answer.pointers) expect(pointer.value).toEqual(values[pointer.segment]);
  };

  const logLines = LOG.split("\n");
  const proseLines = PROSE.split("\n");

  it("answers with no fields by the defaults, and names each of them", () => {
    const log = ask({ within: "/log" }).answer;
    expect(log).toMatchObject({ kind: "log", method: "shortlist", compression: "template_fold" });
    wellFormed(log, logLines);
    const prose = ask({ within: "/prose" }).answer;
    expect(prose).toMatchObject({ kind: "prose", method: "shortlist", compression: "none" });
    wellFormed(prose, proseLines);
    const records = ask({ within: "/tickets" }).answer;
    expect(records).toMatchObject({ kind: "records", method: "shortlist", compression: "none" });
    wellFormed(records, TICKETS);
  });

  it("never names a blank line, nor a prose title", () => {
    for (const instructions of ["One?", "Two?", "Three?", "Four?", "Five?"]) {
      const log = ask({ within: "/log", instructions, compression: "none" }).answer;
      expect(log.ranking.map((r) => r.segment), instructions).not.toContain(3);
      const prose = ask({ within: "/prose", instructions }).answer;
      for (const { segment } of prose.ranking) expect(proseLines[segment], instructions).not.toMatch(/^# |^$/);
    }
  });

  it("carries found on the three measured routes and on no other", () => {
    const routes: [Record<string, unknown>, unknown[], boolean][] = [
      [{ within: "/log", kind: "log", compression: "template_fold" }, logLines, true],
      [{ within: "/prose", kind: "prose", compression: "none" }, proseLines, true],
      [{ within: "/tickets", kind: "records", compression: "none" }, TICKETS, true],
      [{ within: "/log", kind: "log", compression: "none" }, logLines, false],
      [{ within: "/tickets", kind: "records", compression: "template_fold" }, TICKETS, false],
      [{ within: "/log", method: "vote" }, logLines, false],
      [{ within: "/prose", method: "vote", compression: "none" }, proseLines, false],
      [{ within: "/tickets", method: "vote" }, TICKETS, false],
    ];
    for (const [question, values, finds] of routes) {
      const { status, answer } = ask(question);
      const route = JSON.stringify(question);
      expect(status, route).toBe(200);
      expect(answer.found !== undefined, route).toBe(finds);
      wellFormed(answer, values);
      // A route without `found` always names a segment.
      if (!finds) expect(answer.segment, route).not.toBeNull();
    }
  });

  it("answers not found under 0.5 on a measured route — no segment, no pointer, the ranking kept", () => {
    for (const within of ["/log", "/prose", "/tickets"]) {
      const { answer } = ask({ within, instructions: "Which one says the moon landed? /absent" });
      expect(answer.found, within).toBeLessThan(0.5);
      expect(answer.segment, within).toBeNull();
      expect(answer.value, within).toBeNull();
      expect(answer.confidence, within).toBeNull();
      expect(answer.pointers, within).toEqual([]);
      expect(answer.ranking.length, within).toBeGreaterThan(0);
    }
    // And names one all the same where the route has no `found` to say so.
    expect(ask({ within: "/log", compression: "none", instructions: "/absent" }).answer.segment).not.toBeNull();
    expect(ask({ within: "/log", method: "vote", instructions: "/absent" }).answer.segment).not.toBeNull();
  });

  it("answers found at 0.5 or more with the pick, and comes back not found for some questions by the seed alone", () => {
    const answers = Array.from({ length: 40 }, (_, i) => ask({ within: "/log", instructions: `Question ${i}?` }).answer);
    const found = answers.filter((a) => (a.found ?? 0) >= 0.5);
    const absent = answers.filter((a) => (a.found ?? 1) < 0.5);
    expect(found.length).toBeGreaterThan(0);
    expect(absent.length).toBeGreaterThan(0);
    for (const answer of found) {
      expect(answer.segment).not.toBeNull();
      wellFormed(answer, logLines);
    }
    for (const answer of absent) expect(answer.segment).toBeNull();
    // Some of them point at more than one segment, and a fold scales every
    // share by its first level's pick, so none reaches 1.
    expect(found.some((a) => a.pointers.length > 1)).toBe(true);
  });

  it("tells auto's kind: records by shape, a log from prose by the lines' shapes — and never answers auto", () => {
    expect(ask({ within: "/tickets" }).answer.kind).toBe("records");
    expect(ask({ within: "/log" }).answer.kind).toBe("log");
    expect(ask({ within: "/prose" }).answer.kind).toBe("prose");
    // An array of strings is not a records array: its elements' text decides.
    const notes = ask({ within: "/notes" }).answer;
    expect(notes.kind).not.toBe("records");
    wellFormed(notes, state.notes);
    expect(ask({ within: "/log", kind: "auto" }).answer.kind).toBe("log");
  });

  it("answers an element of an array of strings as the string itself", () => {
    const answer = ask({ within: "/notes", method: "vote" }).answer;
    expect(state.notes).toContain(answer.value);
    expect(answer.pointers[0].value).toBe(answer.value);
  });

  it("refuses an unknown value naming the accepted ones", () => {
    const method = ask({ within: "/log", method: "head" });
    expect(method.status).toBe(422);
    expect(method.error).toMatchObject({ code: "method_unknown" });
    expect(method.error?.message).toContain('"shortlist" and "vote"');
    const kind = ask({ within: "/log", kind: "table" });
    expect(kind.error).toMatchObject({ code: "kind_unknown" });
    expect(kind.error?.message).toContain('"auto", "log", "prose" and "records"');
    const compression = ask({ within: "/log", compression: "zip" });
    expect(compression.error).toMatchObject({ code: "compression_unknown" });
    expect(compression.error?.message).toContain('"template_fold" and "none"');
  });

  it("refuses a fold under a vote, a fold of prose named or told, and names the question", () => {
    for (const question of [
      { within: "/log", method: "vote", compression: "template_fold" },
      { within: "/log", kind: "prose", compression: "template_fold" },
      { within: "/prose", compression: "template_fold" },
    ]) {
      const { status, error } = ask(question);
      expect(status, JSON.stringify(question)).toBe(422);
      expect(error?.code, JSON.stringify(question)).toBe("compression_unsupported");
      expect(error?.message).toContain('question "q"');
    }
    // A vote left to its kind's compression is served: a vote reads as it is.
    expect(ask({ within: "/log", method: "vote" }).status).toBe(200);
  });

  it("refuses a kind the target contradicts, both ways", () => {
    expect(ask({ within: "/log", kind: "records" }).error).toMatchObject({ code: "kind_mismatch" });
    expect(ask({ within: "/notes", kind: "records" }).error).toMatchObject({ code: "kind_mismatch" });
    for (const kind of ["log", "prose"]) {
      const { error } = ask({ within: "/tickets", kind });
      expect(error, kind).toMatchObject({ code: "kind_mismatch" });
      expect(error?.message).toContain('kind "records" with compression "template_fold"');
    }
  });

  it("refuses kind and compression on every other type", () => {
    const kind = send({ state: "s", questions: { a: { type: "noul", instructions: "Urgent?", kind: "log" } } });
    expect(kind.status).toBe(422);
    expect(JSON.stringify(kind.body)).toContain("kind_unsupported");
    const compression = send({ state: "s", questions: { a: { type: "choice", instructions: "Which?", compression: "none" } } });
    expect(JSON.stringify(compression.body)).toContain("compression_unsupported");
  });

  it("answers every route the same way twice", () => {
    for (const question of [{ within: "/log" }, { within: "/prose" }, { within: "/tickets", method: "vote" }]) {
      expect(ask(question).answer, JSON.stringify(question)).toEqual(ask(question).answer);
    }
  });
});

// GitHub #1013: the mock answers the undetermined option (#998, #1001) and
// the reasoned decision (#1002) the way `decide.rs` does, so the tab is built
// against the shapes the server returns.
describe("mockDecide: the undetermined option", () => {
  const choice = (extra: Record<string, unknown> = {}, request: Record<string, unknown> = {}) =>
    send({
      state: "s",
      ...request,
      questions: { c: { type: "choice", instructions: "Which scarf?", criteria: { red: "The red one", green: "The green one" }, ...extra } },
    });
  const sum = (probabilities: unknown) => Object.values(probabilities as Record<string, number>).reduce((a, b) => a + b, 0);

  it("carries the share under the server's default, hidden: the options are shares of the whole and the winner one of them", () => {
    const { body } = choice();
    const answer = body.answers.c as { choice: string; probabilities: Record<string, number>; confidence: number; undetermined: number };
    expect(answer.undetermined).toBeGreaterThan(0);
    expect(sum(answer.probabilities) + answer.undetermined).toBeCloseTo(1, 3);
    expect(["red", "green"]).toContain(answer.choice);
    expect(answer.confidence).toBe(answer.probabilities[answer.choice]);
    const noul = send({ state: "s", questions: { a: { type: "noul", instructions: "Urgent?" } } }).body.answers.a;
    expect(noul.undetermined).toBeGreaterThan(0);
  });

  it("never lets the option win under hidden, even where it holds most of it", () => {
    const { body } = choice({ instructions: "Which scarf? /unsettled" });
    const answer = body.answers.c as { choice: string | null; undetermined: number };
    expect(answer.undetermined).toBeGreaterThan(0.5);
    expect(answer.choice).not.toBeNull();
  });

  it("chooses no option under answer where the option holds most, with its share as the confidence", () => {
    const { body } = choice({ instructions: "Which scarf? /unsettled" }, { undetermined: "answer" });
    const answer = body.answers.c as { choice: string | null; confidence: number; undetermined: number };
    expect(answer.choice).toBeNull();
    expect(answer.confidence).toBe(answer.undetermined);
  });

  it("serves today's answer under off, the question's own winning over the request's", () => {
    const off = choice({}, { undetermined: "off" }).body.answers.c;
    expect(off).not.toHaveProperty("undetermined");
    expect(sum(off.probabilities)).toBeCloseTo(1, 3);
    expect(choice({ undetermined: "hidden" }, { undetermined: "off" }).body.answers.c).toHaveProperty("undetermined");
    expect(choice({ undetermined: "off" }, { undetermined: "hidden" }).body.answers.c).not.toHaveProperty("undetermined");
  });

  it("computes a score on its levels alone, the share beside it", () => {
    const ask = (undetermined: string) =>
      send({ state: "s", undetermined, questions: { s: { type: "score", instructions: "How much? /unsettled", criteria: ["Low", "Mid", "High"] } } }).body.answers
        .s as { score: number; probabilities: Record<string, number>; undetermined?: number };
    const hidden = ask("hidden");
    const off = ask("off");
    // The same levels, whatever the option took: the score does not drift toward the bottom one.
    expect(hidden.score).toBe(off.score);
    expect(sum(hidden.probabilities) + hidden.undetermined!).toBeCloseTo(1, 3);
  });

  it("draws a number all the same under hidden, and no value under answer where the first step gave it most", () => {
    const number = (undetermined: string) =>
      send({ state: "s", undetermined, questions: { n: { type: "number", instructions: "How many? /unsettled", digits: 3 } } }).body;
    const hidden = number("hidden");
    expect(hidden.answers.n).toMatchObject({ type: "number", undetermined: expect.any(Number) });
    expect(typeof hidden.answers.n.number).toBe("number");
    expect(hidden.usage.output_tokens).toBe(3);
    // "No value" ends the decode at its first step: one token, and none of the reading's other fields.
    const answer = number("answer");
    expect(answer.answers.n).toEqual({ type: "number", number: null, undetermined: hidden.answers.n.undetermined });
    expect(answer.usage.output_tokens).toBe(1);
  });

  it("refuses a value it does not know, and the field on a locate, which the request's passes by", () => {
    const unknown = send({ state: "s", undetermined: "maybe", questions: { a: { type: "noul", instructions: "?" } } });
    expect(unknown.status).toBe(422);
    expect(JSON.stringify(unknown.body)).toContain("undetermined_unknown");
    const locate = { type: "locate", instructions: "Which line?" };
    const own = send({ state: "a one\nb two\nc three", questions: { l: { ...locate, undetermined: "hidden" } } });
    expect(own.status).toBe(422);
    expect(JSON.stringify(own.body)).toContain("undetermined_unsupported");
    const passed = send({ state: "a one\nb two\nc three", undetermined: "answer", questions: { l: locate } });
    expect(passed.status).toBe(200);
    expect(passed.body.answers.l).not.toHaveProperty("undetermined");
  });

  it("refuses a point or a box the heads answer its own hidden or answer, and passes the request's by, as on the 27B", () => {
    const state = [{ type: "image_url", image_url: { url: jpeg(64, 32) } }];
    const ask = (question: Record<string, unknown>, request: Record<string, unknown> = {}) =>
      send({ state, ...request, questions: { p: { instructions: "Where? /unsettled", ...question } } });
    // A point with no method is the heads' on a load with a pointing head; a box asks them by name.
    for (const question of [{ type: "point" }, { type: "point", method: "head" }, { type: "box", method: "head" }]) {
      for (const undetermined of ["hidden", "answer"]) {
        const refused = ask({ ...question, undetermined });
        expect(refused.status, JSON.stringify(question)).toBe(422);
        expect(JSON.stringify(refused.body)).toContain("undetermined_unsupported");
        expect(JSON.stringify(refused.body)).toContain('"method\\": \\"chain\\"');
      }
      expect(ask({ ...question, undetermined: "off" }).status).toBe(200);
      // The request's value does not reach it: a value drawn, and no share.
      const passed = ask(question, { undetermined: "answer" }).body.answers.p;
      expect(passed).not.toHaveProperty("undetermined");
      expect(passed.pixels).not.toBeNull();
    }
    // The chain and a box with no method take the option.
    expect(ask({ type: "point", method: "chain", undetermined: "answer" }).body.answers.p).toMatchObject({ pixels: null, undetermined: expect.any(Number) });
    expect(ask({ type: "box" }).body.answers.p).toHaveProperty("undetermined");
  });

  it("fails a body whose undetermined is not a string the way the server's body parse does, and takes null as no value", () => {
    for (const request of [{ undetermined: 3 }, { undetermined: true }]) {
      const failed = send({ state: "s", ...request, questions: { a: { type: "noul", instructions: "?" } } });
      expect(failed.status).toBe(422);
      expect(JSON.stringify(failed.body)).toContain("malformed_request");
    }
    const own = send({ state: "s", questions: { a: { type: "noul", instructions: "?", undetermined: ["hidden"] } } });
    expect(JSON.stringify(own.body)).toContain("malformed_request");
    expect(send({ state: "s", undetermined: null, questions: { a: { type: "noul", instructions: "?" } } }).body.answers.a).toHaveProperty("undetermined");
  });
});

describe("mockDecide: the reasoned decision", () => {
  type Usage = { input_tokens: number; output_tokens: number; output_tokens_details?: { reasoning_tokens: number } };
  const noul = { type: "noul", instructions: "Urgent?" };

  it("reasons each question that names an effort, counting its tokens in the usage, and generates none without one", () => {
    const plain = send({ state: "s", questions: { a: noul } }).body;
    expect(plain.usage).not.toHaveProperty("output_tokens_details");
    expect(plain.answers.a).not.toHaveProperty("reasoning_content");
    const reasoned = send({ state: "s", reasoning_effort: "low", questions: { a: noul, b: { ...noul, reasoning_effort: "none" } } }).body;
    const usage = reasoned.usage as Usage;
    expect(usage.output_tokens_details?.reasoning_tokens).toBeGreaterThan(0);
    expect(usage.output_tokens).toBe(usage.output_tokens_details?.reasoning_tokens);
    // The answer is read as an unreasoned one is: its shape does not change.
    expect(Object.keys(reasoned.answers.a).sort()).toEqual(Object.keys(plain.answers.a).sort());
    // A question's own `none` wins: the same question `b` reasons beside `a`
    // without it, and with it the request reasons what `a` alone does.
    const tokens = (questions: Record<string, unknown>) =>
      (send({ state: "s", reasoning_effort: "low", questions }).body.usage as Usage).output_tokens_details?.reasoning_tokens ?? 0;
    const alone = tokens({ a: noul });
    expect(usage.output_tokens_details?.reasoning_tokens).toBe(alone);
    expect(tokens({ a: noul, b: noul })).toBeGreaterThan(alone);
  });

  it("returns the reasoning's text only when asked, and only on a question that reasoned", () => {
    const quiet = send({ state: "s", reasoning_effort: "low", questions: { a: noul } }).body;
    expect(quiet.answers.a).not.toHaveProperty("reasoning_content");
    const shown = send({ state: "s", include_reasoning: true, questions: { a: { ...noul, reasoning_effort: "high" }, b: noul } }).body;
    expect(typeof shown.answers.a.reasoning_content).toBe("string");
    expect(shown.answers.b).not.toHaveProperty("reasoning_content");
  });

  it("reads off as none, and refuses an effort it does not know and a vote that would reason", () => {
    expect((send({ state: "s", reasoning_effort: "off", questions: { a: noul } }).body.usage as Usage).output_tokens).toBe(0);
    const unknown = send({ state: "s", questions: { a: { ...noul, reasoning_effort: "lots" } } });
    expect(unknown.status).toBe(422);
    expect(JSON.stringify(unknown.body)).toContain("reasoning_effort_unknown");
    const vote = send({ state: "a one\nb two\nc three", reasoning_effort: "low", questions: { l: { type: "locate", instructions: "Which line?", method: "vote" } } });
    expect(vote.status).toBe(422);
    expect(JSON.stringify(vote.body)).toContain("heads_uncalibrated_after_reasoning");
  });

  it("refuses a head box after a reasoning, as the 27B's calibration does, and keeps a head point and the chain", () => {
    const state = [{ type: "image_url", image_url: { url: jpeg(64, 32) } }];
    const ask = (question: Record<string, unknown>) => send({ state, reasoning_effort: "low", questions: { p: { instructions: "Where?", ...question } } });
    const box = ask({ type: "box", method: "head" });
    expect(box.status).toBe(422);
    expect(JSON.stringify(box.body)).toContain("heads_uncalibrated_after_reasoning");
    expect(JSON.stringify(box.body)).toContain("a box asked of the heads");
    for (const question of [{ type: "point" }, { type: "point", method: "head" }, { type: "box" }, { type: "box", method: "chain" }]) {
      expect(ask(question).status, JSON.stringify(question)).toBe(200);
    }
  });

  it("fails a body whose include_reasoning is not a boolean the way the server's body parse does", () => {
    for (const include of ["yes", 1, null]) {
      const failed = send({ state: "s", reasoning_effort: "low", include_reasoning: include, questions: { a: noul } });
      expect(failed.status, String(include)).toBe(422);
      expect(JSON.stringify(failed.body)).toContain("malformed_request");
    }
  });
});

/** A minimal JPEG carrying nothing but a SOF0 frame header of the given size. */
function jpeg(width: number, height: number): string {
  const sof = Buffer.alloc(19);
  sof.writeUInt16BE(0xffd8, 0); // SOI
  sof.writeUInt16BE(0xffc0, 2); // SOF0
  sof.writeUInt16BE(11, 4); // segment length
  sof.writeUInt8(8, 6); // precision
  sof.writeUInt16BE(height, 7);
  sof.writeUInt16BE(width, 9);
  return `data:image/jpeg;base64,${sof.toString("base64")}`;
}
