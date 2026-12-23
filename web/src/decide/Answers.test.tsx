import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Answers } from "./Answers.tsx";
import { jsonString } from "./json.ts";
import { type Draft, type Evidence, newQuestion, type Primitive, type Question } from "./model.ts";
import type { Answer, DecideResponse, Run } from "./request.ts";

// The answer panels (GitHub #247). What these check is that each primitive is
// read in the order the *request* declared, since the response's own order is
// alphabetical — and that every figure is on the page as text, not only as a
// mark.

const image = { name: "a.jpg", url: "data:image/jpeg;base64,AA", width: 400, height: 200 };

function question(id: string, kind: Primitive, extra: Partial<Question> = {}): Question {
  return { ...newQuestion(kind, id), instructions: jsonString("Decide."), ...extra };
}

function render(questions: Question[], answers: Record<string, Answer>, evidence: Evidence = { mode: "text", text: "e" }, generated = 0) {
  const draft: Draft = { evidence, questions, extras: [] };
  const response: DecideResponse = { model: "m", answers, usage: { input_tokens: 312, output_tokens: generated } };
  const run: Run = { response, elapsedMs: 84.4, raw: JSON.stringify(response) };
  return renderToStaticMarkup(<Answers draft={draft} run={run} />);
}

/** The order the given needles appear in the markup. */
const order = (html: string, needles: string[]) => [...needles].sort((a, b) => html.indexOf(a) - html.indexOf(b));

describe("Answers", () => {
  it("heads a panel with what was asked, and keeps the answer name as a label beside it", () => {
    const asked = "Which team should handle this?";
    const html = render([{ ...question("department", "choice", { options: [{ key: "a", description: "" }] }), instructions: jsonString(asked) }], {
      department: { type: "choice", choice: "a", probabilities: { a: 1 }, confidence: 1 },
    });
    expect(html).toContain(`>${asked}</h3>`);
    expect(html).toContain('title="The key this answer came back under"');
    expect(html).toContain("department");
  });

  it("sets the question in the ink and the headline figure in the ember, and rules one answer off from the next", () => {
    const html = render([question("a", "noul"), question("b", "noul"), question("c", "noul")], {
      a: { type: "noul", noul: 0.1 },
      b: { type: "noul", noul: 0.2 },
      c: { type: "noul", noul: 0.3 },
    });
    // The question is text and wears a text token; the ember is spent on the
    // one figure the panel exists to report.
    expect(html).toMatch(/<h3 class="[^"]*font-bold[^"]*text-ink[^"]*">/);
    expect(html).toMatch(/<p class="[^"]*text-\[28px\][^"]*text-ember[^"]*">No<\/p>/);
    // A rule between panels, and not above the first one.
    const items = html.match(/<li class="[^"]*"><section>/g) ?? [];
    expect(items).toHaveLength(3);
    expect(items[0]).toBe('<li class=""><section>');
    expect(items.slice(1).every((li) => li.includes("border-t"))).toBe(true);
  });

  it("falls back to the answer name when a question asked nothing", () => {
    const html = render([{ ...question("bare", "noul"), instructions: jsonString("") }], { bare: { type: "noul", noul: 0.5 } });
    expect(html).toMatch(/<h3[^>]*>bare<\/h3>/);
  });

  it("shows the image as a preview that opens at full size, not as a column-wide picture", () => {
    const html = render(
      [question("p", "point")],
      { p: { type: "point", pixels: { x: 12, y: 8 }, normalized: { x: 30, y: 40 }, uncertainty: { x: 1, y: 1 }, digits: {} } },
      { mode: "image", images: [image], text: "" },
      6,
    );
    expect(html).toContain("max-h-56");
    expect(html).toContain("Full size");
    expect(html).toContain("cursor-zoom-in");
    // The picture and its figures read side by side, the picture centred in
    // its half while the caption spans it.
    expect(html).toContain("sm:grid-cols-2");
    expect(html).toContain("mx-auto block w-fit");
    // The caveat is about the figures as much as the drawing, so it runs under
    // both columns rather than under the picture.
    expect(html).toMatch(/<p class="[^"]*sm:col-span-2[^"]*">\s*The halo is the model/);
  });

  it("closes with the cost, under the answers it paid for, and says a readout generated nothing", () => {
    const html = render([{ ...question("a", "noul"), instructions: jsonString("Urgent?") }], { a: { type: "noul", noul: 0.86 } });
    expect(html).toContain("312");
    expect(html).toContain("84");
    expect(html).toContain("Nothing was generated");
    // The receipt comes last: after the answer, and above the raw body.
    expect(html.indexOf("Urgent?")).toBeLessThan(html.indexOf("prompt tokens"));
    expect(html.indexOf("prompt tokens")).toBeLessThan(html.indexOf("answer mass"));
    expect(html.indexOf("answer mass")).toBeLessThan(html.indexOf("Response body"));
  });

  it("says the generated tokens are real when a constrained decode was asked", () => {
    const html = render([question("n", "number")], { n: { type: "number", number: 12, uncertainty: 1.4, digits: [] } }, undefined, 3);
    expect(html).toContain("generate a digit per step");
  });

  it("leads a noul with the option that won, in the caller's own words, and reads the confidence under it", () => {
    const yes = render([question("a", "noul", { yes: "Time-sensitive", no: "Not urgent" })], { a: { type: "noul", noul: 0.862 } });
    expect(yes).toContain(">Time-sensitive</p>");
    expect(yes).not.toContain("Not urgent");
    // `noul` carries no confidence of its own: the winner's own probability is
    // it, and the raw p stays on the page beside it.
    expect(yes).toContain("0.862");

    const no = render([question("a", "noul", { yes: "Time-sensitive", no: "Not urgent" })], { a: { type: "noul", noul: 0.138 } });
    expect(no).toContain(">Not urgent</p>");
    // 1 - p for a no, and the raw p still says which way it was read.
    expect(no).toContain("0.862");
    expect(no).toContain("p(yes) = 0.138");
  });

  it("falls back to Yes and No when a noul declared no descriptions", () => {
    const html = render([question("a", "noul")], { a: { type: "noul", noul: 0.2 } });
    expect(html).toContain(">No</p>");
    expect(html).toContain("p(yes) = 0.200");
  });

  it("lists a choice in the order the request declared, not the order it came back", () => {
    const options = [
      { key: "zulu", description: "last alphabetically, first declared" },
      { key: "alpha", description: "first alphabetically, last declared" },
    ];
    const html = render([question("pick", "choice", { options })], {
      pick: { type: "choice", choice: "alpha", probabilities: { alpha: 0.7, zulu: 0.3 }, confidence: 0.7 },
    });
    // Matched on the descriptions: the winner's own name also heads the panel.
    expect(order(html, ["first alphabetically", "last alphabetically"])).toEqual(["last alphabetically", "first alphabetically"]);
    expect(html).toContain("0.700");
    expect(html).toContain("0.300");
  });

  it("still shows an option the response carried that the request did not declare", () => {
    const html = render([question("pick", "choice", { options: [{ key: "a", description: "" }] })], {
      pick: { type: "choice", choice: "surprise", probabilities: { a: 0.4, surprise: 0.6 }, confidence: 0.6 },
    });
    expect(html).toContain("surprise");
  });

  it("orders a score's levels by index, where a string sort would put 10 before 2", () => {
    const levels = Array.from({ length: 12 }, (_, i) => `level ${i}`);
    const probabilities: Record<string, number> = {};
    const legend: Record<string, string> = {};
    levels.forEach((label, i) => {
      probabilities[String(i)] = i === 11 ? 0.5 : 0.5 / 11;
      legend[String(i)] = label;
    });
    const html = render([question("s", "score", { levels })], {
      s: { type: "score", score: 10.4, legend, probabilities, confidence: 0.8 },
    });
    expect(order(html, ["level 2", "level 10", "level 11"])).toEqual(["level 2", "level 10", "level 11"]);
  });

  it("puts a score's pointer between the two levels it falls between", () => {
    const html = render([question("s", "score", { levels: ["Calm", "Frustrated", "Very angry"] })], {
      s: { type: "score", score: 1.6, legend: { "0": "Calm", "1": "Frustrated", "2": "Very angry" }, probabilities: { "0": 0.05, "1": 0.3, "2": 0.65 }, confidence: 0.7 },
    });
    // 1.6 across three levels is 80% of the axis: past Frustrated, short of Very angry.
    expect(html).toContain("left:80%");
    expect(html).toContain("1.60");
    // n + 1 ticks for n levels: a level is the band between two of them.
    // Three levels, four ticks — at 0%, a third, two thirds, and the right
    // edge, which is drawn from the edge because `left: 100%` never shows.
    expect((html.match(/h-1\.5 w-px bg-line/g) ?? [])).toHaveLength(4);
    expect(html).toContain("left:0%");
    expect(html).toContain("left:33.33333333333333%");
    expect(html).toContain("left:66.66666666666666%");
    expect(html).toContain("right-0 h-1.5 w-px bg-line");
  });

  it("draws a score's levels on the probability's own scale, the same as a choice's rows", () => {
    const html = render([question("s", "score", { levels: ["Low", "High"] })], {
      s: { type: "score", score: 0.4, legend: { "0": "Low", "1": "High" }, probabilities: { "0": 0.6, "1": 0.4 }, confidence: 0.6 },
    });
    // Absolute, not normalized to the peak: normalizing would have made the
    // winning level 100% tall and unreadable beside a choice panel. The value a
    // bar grows to is on the element from the first paint.
    expect(html).toContain("--fill:60%");
    expect(html).toContain("--fill:40%");
  });

  it("says what a confidence means, and says a score's differently from a choice's", () => {
    const choice = render([question("c", "choice", { options: [{ key: "a", description: "" }] })], {
      c: { type: "choice", choice: "a", probabilities: { a: 1 }, confidence: 1 },
    });
    expect(choice).toContain("the winner&#x27;s own share");

    const score = render([question("s", "score", { levels: ["Low", "High"] })], {
      s: { type: "score", score: 0.5, legend: { "0": "Low", "1": "High" }, probabilities: { "0": 0.5, "1": 0.5 }, confidence: 0 },
    });
    // A score's is the spread, not the tallest bar — the one thing a
    // winner's-share confidence would hide.
    expect(score).toContain("how tightly the levels cluster");
    expect(score).toContain("Not the tallest bar");
  });

  it("shows a number with its uncertainty and one column per place", () => {
    const digits = [
      { digit: 3, probability: 0.98 },
      { digit: 1, probability: 0.74 },
      { digit: 4, probability: 0.31 },
    ];
    const html = render([question("n", "number")], { n: { type: "number", number: 314, uncertainty: 87.5, digits } }, undefined, 3);
    expect(html).toContain("314");
    expect(html).toContain("87.5");
    for (const p of ["0.98", "0.74", "0.31"]) expect(html).toContain(p);
    expect(html).toContain("not a bound");
  });

  it("shows a scalar's spelling and the number that spelling parsed to, because they are not the same fact", () => {
    const html = render(
      [question("s", "scalar")],
      { s: { type: "scalar", value: 3, text: "3.0", uncertainty: 0.0035, digits: [{ digit: 3, probability: 0.99 }, { digit: 0, probability: 0.9 }] } },
      undefined,
      4,
    );
    // What it wrote heads the panel; what it parses to reads under it.
    expect(html).toContain(">3.0");
    expect(html).toContain(">3</span>");
  });

  it("prints a scalar's uncertainty in the value's own units, where a fixed decimal place would read 0.0", () => {
    const html = render(
      [question("s", "scalar")],
      { s: { type: "scalar", value: 12.4, text: "12.40", uncertainty: 0.0035, digits: [] } },
      undefined,
      6,
    );
    expect(html).toContain("0.0035");
    expect(html).not.toContain("± 0.0<");
    // Units, never a share: no bar and no percentage anywhere on the panel.
    expect(html).not.toContain("confidence");
    expect(html).not.toContain("--fill");
  });

  it("counts a scalar's rounds as what it wrote plus the brace, beside the field a number would have filled", () => {
    const html = render(
      [question("s", "scalar", { ceiling: 6 })],
      { s: { type: "scalar", value: -0.75, text: "-0.75", uncertainty: 0.0423, digits: [{ digit: 0, probability: 0.99 }, { digit: 7, probability: 0.98 }, { digit: 5, probability: 0.97 }], sign: { probability: 0.98 } } },
      undefined,
      6,
    );
    // `-0.75` is six tokens: five characters and the closing brace.
    expect(html).toContain(">6</span> rounds");
    expect(html).toContain("under a ceiling of 6 digits");
    // The sign and the point were steps of the run and hold no place, so the
    // trace is three columns against a five-character spelling — right, not
    // a gap.
    expect((html.match(/digit-land/g) ?? [])).toHaveLength(3);
    expect(html).toContain("a trace shorter than the spelling is right");
  });

  it("shows a negative scalar's sign beside its trace, and no sign on a positive (GitHub #670)", () => {
    const digits = [{ digit: 7, probability: 1 }];
    const negative = render(
      [question("s", "scalar")],
      { s: { type: "scalar", value: -7, text: "-7", uncertainty: 6.67, digits, sign: { probability: 0.52 } } },
      undefined,
      3,
    );
    expect(negative).toContain("sign drawn at");
    expect(negative).toContain(">0.52</span>");
    // A near-coin sign is not a sure answer: the panel prints the spread the
    // server counted it into.
    expect(negative).toContain("± 6.7");
    const positive = render([question("s", "scalar")], { s: { type: "scalar", value: 7, text: "7", uncertainty: 0, digits } }, undefined, 2);
    expect(positive).not.toContain("sign drawn at");
  });

  it("reads a scalar with no ceiling against the widest field the endpoint serves", () => {
    const html = render([question("s", "scalar")], { s: { type: "scalar", value: 3, text: "3", uncertainty: 0, digits: [] } }, undefined, 2);
    expect(html).toContain(">2</span> rounds");
    // Nothing was declared, so the panel reads against the ceiling the server
    // applies when the caller says nothing — which is not its maximum.
    expect(html).toContain("under a ceiling of 8 digits");
  });

  it("renders a scalar's own per-answer errors as errors, not as a blank card", () => {
    for (const code of ["malformed_scalar", "too_many_digits"]) {
      const html = render([question("s", "scalar")], { s: { type: "error", code, message: "the run is not a number" } });
      expect(html, code).toContain(code);
      expect(html, code).toContain("the run is not a number");
    }
  });

  it("draws a point at the answer's pixels, on the image the request submitted", () => {
    const html = render(
      [question("p", "point")],
      { p: { type: "point", pixels: { x: 120, y: 64 }, normalized: { x: 300, y: 320 }, uncertainty: { x: 4.5, y: 6 }, digits: {} } },
      { mode: "image", images: [image], text: "" },
      6,
    );
    expect(html).toContain('viewBox="0 0 400 200"');
    expect(html).toContain('cx="120"');
    expect(html).toContain('cy="64"');
    // White over black and never a hue: the mark lands on a picture nobody
    // chose for it. The strokes are in screen pixels, so the same crosshair is
    // readable in the preview and at full size.
    expect(html).toContain('stroke="#fff"');
    expect(html).toContain('stroke="#000"');
    expect(html).toContain('vector-effect="non-scaling-stroke"');
    // Sized off the image's shorter side (200), with a gap at the answer's own pixel.
    expect(html).toContain("M102,64H116 M124,64H138");
    // The figures are in the table too, so the drawing is never the only copy.
    expect(html).toContain(">120<");
    expect(html).toContain(">300<");
    expect(html).toContain("not a bound");
  });

  /** A head point as `/v1/decide` answers one (GitHub #260): a region, and no digits. */
  const headPoint = (): Answer => ({
    type: "point",
    method: "head",
    pixels: { x: 120, y: 64 },
    normalized: { x: 300, y: 320 },
    uncertainty: { x: 12.5, y: 25 },
    region: { cells: 1, share: 0.29 },
  });

  it("draws a head point, which carries no digit trace, without a trace section", () => {
    // GitHub #260: `/v1/decide` answers a point in one pass off the pointing
    // head by default, and that answer has a region instead of digits.
    const html = render([question("p", "point")], { p: headPoint() }, { mode: "image", images: [image], text: "" });
    expect(html).toContain('cx="120"');
    expect(html).toContain(">120<");
    expect(html).not.toContain("Digit trace");
  });

  it("names the method that answered a point, which the question need not have asked for", () => {
    // The request may carry no `method` at all — the load's default decides —
    // so the chip reads off the answer and not off the draft beside it.
    const sent = question("p", "point");
    expect(sent.method).toBeNull();
    const head = render([sent], { p: headPoint() }, { mode: "image", images: [image], text: "" });
    expect(head).toContain(">head</span>");
    expect(head).toContain("no decode round ran");

    const chain = render(
      [sent],
      {
        p: {
          type: "point",
          method: "chain",
          pixels: { x: 120, y: 64 },
          normalized: { x: 300, y: 320 },
          uncertainty: { x: 12.5, y: 25 },
          digits: { x: [], y: [] },
        },
      },
      { mode: "image", images: [image], text: "" },
    );
    expect(chain).toContain(">chain</span>");
    expect(chain).toContain("one decode round per digit");
  });

  it("draws a head point's extent as the token cell it is, and reports the attention its region held", () => {
    const html = render([question("p", "point")], { p: headPoint() }, { mode: "image", images: [image], text: "" });
    // A rectangle of one cell centred on the point, not an ellipse: the extent
    // is the map's resolution and the same on every answer, so drawing it as a
    // spread that falls off from the centre would be a claim the answer does
    // not make.
    expect(html).not.toContain("<ellipse");
    expect(html).toContain('width="12.5"');
    expect(html).toContain('height="25"');
    expect(html).toContain('x="113.75"');
    expect(html).toContain('y="51.5"');
    // The share is the figure that separates a strong answer from a weak one,
    // and the cells it was taken over are beside it.
    expect(html).toContain("0.290");
    expect(html).toContain("over 1 cell<");
    // The column is named for what it holds, and the note says what the
    // rectangle means — not the chain's self-reported sigma.
    expect(html).toContain(">cell px<");
    expect(html).not.toContain("not a bound");
    expect(html).toContain("where the label begins");
  });

  it("keeps the halo and the self-report for a chain point", () => {
    const html = render(
      [question("p", "point")],
      {
        p: {
          type: "point",
          method: "chain",
          pixels: { x: 120, y: 64 },
          normalized: { x: 300, y: 320 },
          uncertainty: { x: 4.5, y: 6 },
          digits: { x: [{ digit: 3, probability: 0.9 }], y: [{ digit: 3, probability: 0.9 }] },
        },
      },
      { mode: "image", images: [image], text: "" },
      6,
    );
    expect(html).toContain("<ellipse");
    expect(html).toContain(">± px<");
    expect(html).toContain("not a bound");
    expect(html).toContain("Digit trace");
    expect(html).not.toContain("attention");
  });

  it("draws a box and its per-edge uncertainty band", () => {
    const html = render(
      [question("b", "box")],
      {
        b: {
          type: "box",
          pixels: { x0: 10, y0: 20, x1: 110, y1: 120 },
          normalized: { x0: 25, y0: 100, x1: 275, y1: 600 },
          uncertainty: { x0: 2, y0: 3, x1: 4, y1: 5 },
          digits: {},
        },
      },
      { mode: "image", images: [image], text: "" },
      12,
    );
    expect(html).toContain('width="100"');
    expect(html).toContain('height="100"');
    // The band is the nominal rect grown by each edge's own sigma.
    expect(html).toContain('width="106"');
    // Four axes read two to a row, not as a column taller than the picture.
    expect(html).toContain("grid grid-cols-2");
    expect(html).toContain('stroke="#fff"');
    expect(html).toContain('vector-effect="non-scaling-stroke"');
  });

  /** A head box as `/v1/decide` answers one (GitHub #263): the head set's extent. */
  const headBox = (): Answer => ({
    type: "box",
    method: "head",
    pixels: { x0: 10, y0: 20, x1: 110, y1: 120 },
    normalized: { x0: 25, y0: 100, x1: 275, y1: 600 },
    uncertainty: { x0: 6.25, y0: 12.5, x1: 6.25, y1: 12.5 },
    region: { cells: 2, share: 0.41 },
  });

  it("names the method that answered a box, and draws its band as the resolution it is", () => {
    // GitHub #263. A head box carries no digit trace and its per-edge figure
    // is half an image token on every answer — the reading's resolution, not
    // a spread — so the band is outlined rather than faded out, and the note
    // must not call it a self-report.
    const html = render([question("b", "box")], { b: headBox() }, { mode: "image", images: [image], text: "" });
    expect(html).toContain(">head</span>");
    expect(html).not.toContain("Digit trace");
    expect(html).toContain("head set outlines");
    expect(html).not.toContain("not a bound");
    // The band is the nominal rect grown by each edge's own figure, and it is
    // outlined the way a head point's cell is rather than faded out.
    expect(html).toContain('width="112.5"');
    expect(html).toContain('opacity="0.12"');
    expect(html).toContain('stroke="var(--ember)"');
    // The share the region held is the confidence to act on, beside the cells
    // it was taken over.
    expect(html).toContain("0.410");
    expect(html).toContain("over 2 cells<");
  });

  it("keeps the chain's halo and self-report on a chain box", () => {
    const html = render(
      [question("b", "box")],
      {
        b: {
          type: "box",
          method: "chain",
          pixels: { x0: 10, y0: 20, x1: 110, y1: 120 },
          normalized: { x0: 25, y0: 100, x1: 275, y1: 600 },
          uncertainty: { x0: 2, y0: 3, x1: 4, y1: 5 },
          digits: { x0: [{ digit: 0, probability: 0.9 }], y0: [], x1: [], y1: [] },
        },
      },
      { mode: "image", images: [image], text: "" },
      12,
    );
    expect(html).toContain(">chain</span>");
    expect(html).toContain(">± px<");
    expect(html).toContain("not a bound");
    expect(html).toContain("Digit trace");
    // The chain's band is a spread and fades out: no outline on it.
    expect(html).toContain('opacity="0.18"');
    expect(html).not.toContain('stroke="var(--ember)"');
  });

  it("draws the extent a head set read around a point, and says the point is its centre", () => {
    // GitHub #263: where the load has a head set, the point is the centre of
    // the object the set outlined and `extent` is that outline. Dropping it
    // would throw away the answer's own reading of how far the object goes —
    // and the reading is a half token there, not the whole one the pointing
    // head answers to alone.
    const html = render(
      [question("p", "point")],
      {
        p: {
          type: "point",
          method: "head",
          pixels: { x: 120, y: 64 },
          normalized: { x: 300, y: 320 },
          // Half a token per axis: an anchored reading resolves its peak
          // inside the cell, where the pointing head alone answers to one.
          uncertainty: { x: 6.25, y: 12.5 },
          region: { cells: 1, share: 0.29 },
          extent: { x0: 80, y0: 40, x1: 170, y1: 96 },
        },
      },
      { mode: "image", images: [image], text: "" },
    );
    expect(html).toContain('x="80"');
    expect(html).toContain('width="90"');
    expect(html).toContain('height="56"');
    expect(html).toContain("stroke-dasharray");
    expect(html).toContain("crosshair is its centre");
    // And as text beside the table: every figure in a panel is on the page as
    // a number, or the box the point came out of has to be measured off a
    // drawing.
    for (const [corner, value] of [["x0", 80], ["y0", 40], ["x1", 170], ["y1", 96]] as const) {
      expect(html).toContain(`>${corner}</span> ${value}<`);
    }
    // The single head's caveat belongs to the answer that has no set, and
    // this one does not.
    expect(html).not.toContain("where the label begins");
  });

  it("reads a point's and a box's figures to three places, whatever wrote them", () => {
    // The owner's call: a head answer's figure is a fraction of an image
    // token, and at one place two readings a quarter of a cell apart printed
    // as the same number. It is also what every share and confidence on this
    // page already reads to.
    const head = render([question("p", "point")], { p: headPoint() }, { mode: "image", images: [image], text: "" });
    expect(head).toContain(">12.500<");
    expect(head).toContain(">25.000<");
    const box = render([question("b", "box")], { b: headBox() }, { mode: "image", images: [image], text: "" });
    expect(box).toContain(">6.250<");
    const chain = render(
      [question("p", "point")],
      {
        p: {
          type: "point",
          method: "chain",
          pixels: { x: 120, y: 64 },
          normalized: { x: 300, y: 320 },
          uncertainty: { x: 4.5, y: 6 },
          digits: { x: [], y: [] },
        },
      },
      { mode: "image", images: [image], text: "" },
    );
    expect(chain).toContain(">4.500<");
    expect(chain).toContain(">6.000<");
  });

  it("says a point has no image to draw on rather than drawing nowhere", () => {
    const html = render([question("p", "point")], {
      p: { type: "point", pixels: { x: 1, y: 1 }, normalized: { x: 1, y: 1 }, uncertainty: { x: 0, y: 0 }, digits: {} },
    });
    expect(html).toContain("no longer on this page");
  });

  it("renders a failed question beside its siblings' answers rather than in place of them", () => {
    const html = render([question("a", "noul"), question("b", "noul")], {
      a: { type: "noul", noul: 0.5 },
      b: { type: "error", code: "engine_full", message: "the engine refused this question" },
    });
    expect(html).toContain("0.500");
    expect(html).toContain("engine_full");
    expect(html).toContain("the engine refused this question");
  });

  it("says so when an answer is missing altogether", () => {
    const html = render([question("a", "noul")], {});
    expect(html).toContain("The other answers stand");
  });

  describe("a locate", () => {
    const log = ["l0 boot", "l1 ok", "l2 ok", "l3 pg: FATAL too many clients", "l4 ok", "l5 ok", "l6 ok", "l7 done"].join("\n");
    // The vote, as GitHub #278 answers it: the kind the target resolved to,
    // no `found`, and its winner as the one pointer.
    const answer: Answer = {
      type: "locate",
      kind: "log",
      method: "vote",
      compression: "none",
      segment: 3,
      value: "l3 pg: FATAL too many clients",
      confidence: 0.625,
      ranking: [
        { segment: 3, share: 0.625 },
        { segment: 7, share: 0.25 },
        { segment: 0, share: 0.125 },
      ],
      pointers: [{ segment: 3, value: "l3 pg: FATAL too many clients", share: 0.625 }],
    };

    it("names the segment it found, as the caller sent it, and where it sits", () => {
      const html = render([question("where", "locate")], { where: answer }, { mode: "text", text: log });
      expect(html).toContain("l3 pg: FATAL too many clients");
      expect(html).toMatch(/line <span[^>]*>3<\/span><span> of 8<\/span>/);
    });

    it("maps where in a long text it sits, with the rest of what it weighed — and needs no map on a short one", () => {
      const long = Array.from({ length: 400 }, (_, i) => `l${i} ok`).join("\n");
      const far: Answer = { ...answer, segment: 300, value: "l300 ok", ranking: [{ segment: 300, share: 0.6 }, { segment: 20, share: 0.4 }] };
      const html = render([question("where", "locate")], { where: far }, { mode: "text", text: long });
      expect(html).toContain('aria-label="line 300 of 400, and the lines it weighed around it"');
      // The pick at its own middle, the other candidate as a tick.
      expect(html).toContain("left:75.125%");
      expect(html).toContain("left:5.125%");
      expect(render([question("where", "locate")], { where: answer }, { mode: "text", text: log })).not.toContain('role="img"');
    });

    it("shows the lines either side of it, and elides the rest", () => {
      const html = render([question("where", "locate")], { where: answer }, { mode: "text", text: log });
      const context = html.slice(html.indexOf('aria-label="The lines around it"'), html.indexOf("How the heads voted"));
      for (const line of ["l1 ok", "l2 ok", "l4 ok", "l5 ok"]) expect(context, line).toContain(line);
      expect(context).not.toContain("l0 boot");
      expect(context).not.toContain("l7 done");
      expect(context.match(/⋯/g)).toHaveLength(2);
    });

    it("lists the voted segments by share with their text, and reads the confidence as agreement, not probability", () => {
      const html = render([question("where", "locate")], { where: answer }, { mode: "text", text: log });
      const votes = html.slice(html.indexOf("How the heads voted"));
      expect(order(votes, ["l3 pg", "l7 done", "l0 boot"])).toEqual(["l3 pg", "l7 done", "l0 boot"]);
      expect(votes).toContain("0.250");
      expect(html).toContain("the winner&#x27;s share of the heads&#x27; votes");
      expect(html).toContain("not a probability");
    });

    it("reads an element of a list it searched within, and says where it searched", () => {
      const evidence: Evidence = { mode: "json", text: '{"tickets": [{"id": 1}, {"id": 2}, {"id": 3}]}' };
      const html = render(
        [question("t", "locate", { within: "/tickets" })],
        {
          t: {
            type: "locate",
            kind: "records",
            method: "shortlist",
            compression: "none",
            found: 0.9,
            segment: 1,
            value: { id: 2 },
            confidence: 0.5,
            ranking: [{ segment: 1, share: 0.5 }, { segment: 2, share: 0.5 }],
            pointers: [{ segment: 1, value: { id: 2 }, share: 0.5 }, { segment: 2, value: { id: 3 }, share: 0.5 }],
          },
        },
        evidence,
      );
      expect(html).toContain("item <span");
      expect(html).toContain("in /tickets");
      expect(html).toContain("{&quot;id&quot;:2}");
    });

    it("counts the content-free twins and the shortlist's steps among the prompt tokens it paid for", () => {
      const html = render([question("where", "locate")], { where: answer }, { mode: "text", text: log });
      expect(html).toContain("A locate pays for more prefills than its question");
      expect(html).toContain("content-free twin");
      expect(render([question("a", "noul")], { a: { type: "noul", noul: 0.5 } })).not.toContain("more prefills than its question");
    });

    // GitHub #278, spec 22: the shortlist names its route, says whether the
    // text answers at all, and points at every candidate the choice gave
    // 0.05 or more.
    const shortlist: Extract<Answer, { type: "locate" }> = {
      type: "locate",
      kind: "log",
      method: "shortlist",
      compression: "template_fold",
      found: 0.97,
      segment: 3,
      value: "l3 pg: FATAL too many clients",
      confidence: 0.61,
      ranking: [
        { segment: 3, share: 0.61 },
        { segment: 5, share: 0.21 },
        { segment: 4, share: 0.07 },
        { segment: 6, share: 0.06 },
        { segment: 1, share: 0.051 },
      ],
      // Six pointers against a ranking of five: `pointers` is every
      // candidate at 0.05 or more, and the ranking stops at five.
      pointers: [
        { segment: 3, value: "l3 pg: FATAL too many clients", share: 0.61 },
        { segment: 5, value: "l5 ok", share: 0.21 },
        { segment: 4, value: "l4 ok", share: 0.07 },
        { segment: 6, value: "l6 ok", share: 0.06 },
        { segment: 1, value: "l1 ok", share: 0.051 },
        { segment: 7, value: "l7 done", share: 0.05 },
      ],
    };

    it("names the route that answered it, and which parts of it the question left to the endpoint", () => {
      const defaults = render([question("where", "locate")], { where: shortlist }, { mode: "text", text: log });
      const route = defaults.slice(defaults.indexOf('aria-label="What answered it"'), defaults.indexOf("found</span>"));
      for (const value of [">log<", ">shortlist<", ">template_fold<"]) expect(route, value).toContain(value);
      expect(route).toContain("told by auto");
      expect(route.match(/>default</g)).toHaveLength(2);
      // Named on the question, it is the question's and says nothing more.
      const named = render(
        [question("where", "locate", { textKind: "log", locateMethod: null, compression: "template_fold" })],
        { where: shortlist },
        { mode: "text", text: log },
      );
      expect(named).not.toContain("told by auto");
      expect(named.match(/>default</g)).toHaveLength(1);
    });

    it("shows found with its figure, and every pointer with its share — past the five the ranking lists", () => {
      const html = render([question("where", "locate")], { where: shortlist }, { mode: "text", text: log });
      expect(html).toContain("0.970");
      expect(html).toContain("0.5 or more: the text answers");
      const pointers = html.slice(html.indexOf("Pointers"), html.indexOf("How the choice ranked its candidates"));
      expect(order(pointers, ["l3 pg", "l5 ok", "l4 ok", "l6 ok", "l1 ok", "l7 done"])).toEqual(["l3 pg", "l5 ok", "l4 ok", "l6 ok", "l1 ok", "l7 done"]);
      for (const share of ["0.610", "0.210", "0.070", "0.060", "0.051", "0.050"]) expect(pointers, share).toContain(share);
      // The ranking is the choice's, not the heads' votes, and so is the
      // confidence under it.
      expect(html).not.toContain("How the heads voted");
      expect(html).toContain("the pick&#x27;s share of the choice");
      expect(html).not.toContain("the winner&#x27;s share of the heads&#x27; votes");
    });

    it("says not found under 0.5, names and points at nothing, and still lists the ranking", () => {
      const absent: Answer = {
        ...shortlist,
        found: 0.31,
        segment: null,
        value: null,
        confidence: null,
        pointers: [],
      };
      const html = render([question("where", "locate")], { where: absent }, { mode: "text", text: log });
      expect(html).toContain(">Not found</p>");
      expect(html).toContain("0.310");
      expect(html).toContain("under 0.5: nothing in the text answers");
      // Nothing is named: no segment line, no context, no pointers, no confidence.
      expect(html).not.toMatch(/line <span[^>]*>\d+<\/span>/);
      expect(html).not.toContain("The lines around it");
      expect(html).not.toContain("Pointers");
      expect(html).not.toContain(">confidence<");
      // The candidates are still there, as text, for the caller's own threshold.
      const ranking = html.slice(html.indexOf("How the choice ranked its candidates"));
      expect(order(ranking, ["l3 pg", "l5 ok", "l4 ok"])).toEqual(["l3 pg", "l5 ok", "l4 ok"]);
      expect(ranking).toContain("0.610");
    });

    it("says so when its route carries no found, and names a segment all the same", () => {
      const unmeasured: Answer = { ...shortlist, compression: "none", found: undefined };
      const html = render([question("where", "locate", { compression: "none" })], { where: unmeasured }, { mode: "text", text: log });
      expect(html).toContain("This route carries no found");
      expect(html).not.toContain("found</span>");
      expect(html).toMatch(/line <span[^>]*>3<\/span>/);
    });

    it("reads a pointer's text off the answer when the target is no longer on the page", () => {
      // The evidence was edited away from a text: the cut is gone, but the
      // pointers carry their values.
      const html = render([question("where", "locate")], { where: shortlist }, { mode: "image", images: [], text: "" });
      const ranking = html.slice(html.indexOf("How the choice ranked its candidates"));
      expect(ranking).toContain("l5 ok");
    });
  });

  it("says once that the answer mass is not in the body, and points at the Monitor", () => {
    const html = render([question("a", "noul")], { a: { type: "noul", noul: 0.5 } });
    expect(html).toContain("answer mass");
    expect(html).toContain("the Monitor charts it");
  });

  // GitHub #998, #1001: under the server's default, `hidden`, an answer's
  // probabilities are shares of the whole beside the undetermined option's,
  // and under `answer` a constrained decode or a choice may have no value.

  it("reads a noul's no from its own fields beside the undetermined option, and its winner from yes against no", () => {
    // Yes holds 0.10, the option 0.85: no is 0.05, not 0.90.
    const html = render([question("a", "noul")], { a: { type: "noul", noul: 0.1, undetermined: 0.85 } });
    expect(html).toContain(">Yes</p>");
    expect(html).toContain(">0.100</span>");
    expect(html).not.toContain("0.900");
    expect(html).toContain("p(yes) = 0.100");
  });

  it("does not say the probabilities always add to 1", () => {
    const html = render([question("a", "noul")], { a: { type: "noul", noul: 0.5 } });
    expect(html).not.toContain("always add to 1");
    expect(html).toContain("less than 1");
  });

  it("says a choice the undetermined option won chose no option, and marks no row the winner", () => {
    const html = render([question("c", "choice", { options: [{ key: "red", description: "" }, { key: "green", description: "" }] })], {
      c: { type: "choice", choice: null, probabilities: { red: 0.04, green: 0.06 }, confidence: 0.9, undetermined: 0.9 },
    });
    expect(html).toContain("no option chosen");
    expect(html).toContain("0.040");
    expect(html).not.toContain("bg-ember align-middle");
  });

  it("says a number, a scalar, a point and a box with no value have none, rather than failing", () => {
    const html = render(
      [question("n", "number"), question("s", "scalar"), question("p", "point"), question("b", "box")],
      {
        n: { type: "number", number: null, undetermined: 0.93 },
        s: { type: "scalar", value: null, undetermined: 0.8 },
        p: { type: "point", method: "chain", pixels: null, undetermined: 0.7 },
        b: { type: "box", method: "chain", pixels: null, undetermined: 0.6 },
      },
      { mode: "image", images: [image], text: "" },
      4,
    );
    expect(html.match(/no value/g)).toHaveLength(4);
  });

  // GitHub #1013: the share itself, beside the probabilities it is a share
  // of the whole with, and the reasoned decision (#1002).

  /** The panels for a request that asked `extra` of the request, answered with `usage`. */
  function asked(questions: Question[], answers: Record<string, Answer & { reasoning_content?: string }>, extra: Partial<Draft>, usage: DecideResponse["usage"]) {
    const draft: Draft = { evidence: { mode: "text", text: "e" }, questions, extras: [], ...extra };
    const response: DecideResponse = { model: "m", answers, usage };
    return renderToStaticMarkup(<Answers draft={draft} run={{ response, elapsedMs: 50, raw: JSON.stringify(response) }} />);
  }

  const options = [{ key: "red", description: "" }, { key: "green", description: "" }];

  it("shows the undetermined share as a hatched bar under a rule, below the options it is a share of the whole with", () => {
    const html = render([question("c", "choice", { options })], {
      c: { type: "choice", choice: "red", probabilities: { red: 0.21, green: 0.08 }, confidence: 0.21, undetermined: 0.71 },
    });
    expect(html).toContain("bar-hatch");
    expect(html).toContain("--fill:71%");
    expect(html).toContain(">0.710</span>");
    expect(html).toContain("shares of the whole");
    // Below the declared options, on the same 0-1 scale, across a rule.
    expect(html.indexOf(">0.080</span>")).toBeLessThan(html.indexOf("bar-hatch"));
    expect(html.slice(html.indexOf(">0.080</span>"), html.indexOf("bar-hatch"))).toContain("border-t");
    // An answer asked under `off` carries no share, and shows none.
    const off = render([question("c", "choice", { options })], {
      c: { type: "choice", choice: "red", probabilities: { red: 0.7, green: 0.3 }, confidence: 0.7 },
    });
    expect(off).not.toContain("bar-hatch");
    expect(off).not.toContain("shares of the whole");
  });

  it("shows the share beside every answer that carries one: a noul, a score and a number with its value", () => {
    const html = render(
      [question("a", "noul"), question("s", "score", { levels: ["Low", "High"] }), question("n", "number")],
      {
        a: { type: "noul", noul: 0.1, undetermined: 0.85 },
        s: { type: "score", score: 0.4, legend: { "0": "Low", "1": "High" }, probabilities: { "0": 0.33, "1": 0.22 }, confidence: 0.5, undetermined: 0.45 },
        n: { type: "number", number: 12, uncertainty: 1, digits: [], undetermined: 0.04 },
      },
      undefined,
      3,
    );
    expect(html.match(/bar-hatch/g)).toHaveLength(3);
    for (const share of [">0.850</span>", ">0.450</span>", ">0.040</span>"]) expect(html, share).toContain(share);
  });

  it("reads a choice no option won as undetermined, in the ash and not as a fault, with the option's share as its confidence", () => {
    const html = render([question("c", "choice", { options })], {
      c: { type: "choice", choice: null, probabilities: { red: 0.04, green: 0.06 }, confidence: 0.9, undetermined: 0.9 },
    });
    expect(html).toMatch(/<p class="[^"]*text-\[28px\][^"]*text-ash[^"]*">undetermined <span[^>]*>\(no option chosen\)<\/span><\/p>/);
    expect(html).toContain("the undetermined option&#x27;s share");
    expect(html).not.toContain("text-fault");
    expect(html).not.toContain("border-fault");
  });

  it("reads a number with no value as undetermined, in the ash and not as a fault, with its share", () => {
    const html = render([question("n", "number")], { n: { type: "number", number: null, undetermined: 0.93 } }, undefined, 1);
    expect(html).toMatch(/<p class="[^"]*text-\[28px\][^"]*text-ash[^"]*">no value<\/p>/);
    expect(html).toContain(">0.930</span>");
    expect(html).not.toContain("text-fault");
  });

  it("marks a reasoned answer, opens its reasoning on request, and counts the reasoning tokens in the cost", () => {
    const html = asked(
      [question("a", "noul"), question("b", "noul", { reasoningEffort: "none" })],
      {
        a: { type: "noul", noul: 0.9, reasoning_content: "The renewal names the review first." },
        b: { type: "noul", noul: 0.2 },
      },
      { reasoningEffort: "low", includeReasoning: true },
      { input_tokens: 400, output_tokens: 214, output_tokens_details: { reasoning_tokens: 214 } },
    );
    // The question that reasoned says so and at what effort; the one asked
    // with `none` does not.
    expect(html.match(/>reasoned · low</g)).toHaveLength(1);
    expect(html.indexOf(">reasoned · low<")).toBeLessThan(html.indexOf('title="The key this answer came back under">b<'));
    // Its text, closed until opened, the way the chat shows a reasoning.
    expect(html).toMatch(/<details class="reasoning[^"]*"><summary[^>]*>Reasoning<\/summary>/);
    expect(html).toContain("The renewal names the review first.");
    // The tokens, in the receipt: the response counts them for the request, not per question.
    expect(html).toMatch(/>214<\/span> reasoning tokens/);
    expect(html).not.toContain("generate a digit per step");
    expect(html).toContain("wrote a reasoning first");
  });

  it("marks a reasoned answer whose text was not asked for, with no reasoning to open", () => {
    const html = asked([question("a", "noul")], { a: { type: "noul", noul: 0.9 } }, { reasoningEffort: "medium" }, {
      input_tokens: 400,
      output_tokens: 120,
      output_tokens_details: { reasoning_tokens: 120 },
    });
    expect(html).toContain(">reasoned · medium<");
    expect(html).not.toContain(">Reasoning</summary>");
    expect(html).toMatch(/>120<\/span> reasoning tokens/);
    // A request nothing reasoned in says nothing of reasoning tokens.
    expect(render([question("a", "noul")], { a: { type: "noul", noul: 0.9 } })).not.toContain("reasoning tokens");
  });
});
