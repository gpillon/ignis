import { describe, expect, it } from "vitest";
import { type SiteFile, siteMain, withBridge } from "./siteBridge.ts";

// The page's script against a frame's globals reduced to what it uses: there
// is no DOM here.

/** A frame whose Playground holds `files`; `answer` sends what was asked, in the order given. */
function frame(files: Record<string, SiteFile>) {
  const heard: ((event: unknown) => void)[] = [];
  const asked: { id: number; ref: string }[] = [];
  class Element {
    shown = "";
    get src() {
      return this.shown;
    }
    set src(value: string) {
      this.shown = value;
    }
  }
  class Picture extends Element {}
  Object.defineProperty(Picture.prototype, "src", Object.getOwnPropertyDescriptor(Element.prototype, "src")!);
  const parent = { postMessage: (m: { ignisSite: { id: number; ref: string } }) => asked.push(m.ignisSite) };
  const scope = {
    parent,
    addEventListener: (type: string, f: (event: unknown) => void) => type === "message" && heard.push(f),
    HTMLImageElement: Picture,
    HTMLMediaElement: Element,
    Audio: class extends Element {},
    Blob,
    Response,
    URL: { createObjectURL: (b: Blob) => `blob:${b.type}` },
    fetch: async (ref: string) => new Response(`server ${ref}`),
  };
  siteMain(scope as unknown as Window & typeof globalThis);
  const answer = async (...refs: string[]) => {
    for (const ref of refs) {
      const { id } = asked.find((a) => a.ref === ref)!;
      for (const f of heard) f({ source: parent, data: { ignisSite: { id, file: files[ref] ?? null } } });
      await new Promise((r) => setTimeout(r));
    }
  };
  return { scope, asked, answer, picture: () => new Picture() };
}

const file = (type: string, text = ""): SiteFile => ({ type, data: new TextEncoder().encode(text).buffer as ArrayBuffer });

describe("a page's script and the files of its workspace", () => {
  it("shows a picture a script sets, and leaves an address on the web alone", async () => {
    const f = frame({ "made-1.png": file("image/png") });
    const img = f.picture();
    img.src = "made-1.png";
    expect(img.src).toBe("");
    await f.answer("made-1.png");
    expect(img.src).toBe("blob:image/png");
    img.src = "https://x.test/y.png";
    expect(img.src).toBe("https://x.test/y.png");
    expect(f.asked).toHaveLength(1);
  });

  it("keeps the last picture set, whichever is answered first", async () => {
    const f = frame({ "a.png": file("image/a"), "b.png": file("image/b") });
    const img = f.picture();
    img.src = "a.png";
    img.src = "b.png";
    await f.answer("b.png", "a.png");
    expect(img.src).toBe("blob:image/b");
  });

  it("fetches a file of the workspace, and from the server what is not one", async () => {
    const f = frame({ "data.json": file("text/plain", '{"n":1}') });
    const read = f.scope.fetch("data.json");
    await f.answer("data.json");
    expect(await (await read).json()).toEqual({ n: 1 });
    const none = f.scope.fetch("none.json");
    await f.answer("none.json");
    expect(await (await none).text()).toBe("server none.json");
  });
});

describe("where the script goes", () => {
  const before = (html: string) => withBridge(html).split("<script>(")[0];
  it("is first in the head, and never before the doctype", () => {
    expect(before('<!DOCTYPE html><html lang="it"><head><title>x</title></head>')).toBe('<!DOCTYPE html><html lang="it"><head>');
    expect(before("<!doctype html><header>x</header>")).toBe("<!doctype html>");
    expect(before("<p>x</p>")).toBe("");
  });
});
