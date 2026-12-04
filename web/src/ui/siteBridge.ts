// How a page in the sandboxed preview reaches the files of its workspace. The
// frame has no origin to fetch from, so a script put first in the page asks
// the Playground for each file the page names by a relative path, and hands it
// on as a URL of its own. What the page may read is the caller's `SiteAsk`.

/** A file as it travels to the frame. */
export type SiteFile = { type: string; data: ArrayBuffer };

/** The file a page names as `ref`, or null when there is none. */
export type SiteAsk = (ref: string) => Promise<SiteFile | null>;

/**
 * The script in the page. It is turned into source with toString, so it must
 * not use anything from outside itself.
 */
export function siteMain(scope: Window & typeof globalThis) {
  const local = (ref: string) => ref.trim() !== "" && !/^\s*([a-z][a-z0-9+.-]*:|\/\/|#)/i.test(ref);
  const waiting = new Map<number, (file: SiteFile | null) => void>();
  let asked = 0;
  scope.addEventListener("message", (event) => {
    const answer = event.data?.ignisSite;
    if (event.source !== scope.parent || !answer) return;
    waiting.get(answer.id)?.(answer.file);
    waiting.delete(answer.id);
  });
  const ask = (ref: string) =>
    new Promise<SiteFile | null>((resolve) => {
      waiting.set(++asked, resolve);
      scope.parent.postMessage({ ignisSite: { id: asked, ref } }, "*");
    });
  const urls = new Map<string, Promise<string | null>>();
  const urlOf = (ref: string) => {
    const url = urls.get(ref) ?? ask(ref).then((file) => file && scope.URL.createObjectURL(new scope.Blob([file.data], { type: file.type })));
    urls.set(ref, url);
    return url;
  };

  // `src` set by a script, on an element in the page or not.
  const last = new WeakMap<object, string>();
  const natives = new Map<object, (this: unknown, value: string) => void>();
  for (const proto of [scope.HTMLImageElement.prototype, scope.HTMLMediaElement.prototype]) {
    const native = Object.getOwnPropertyDescriptor(proto, "src")!;
    natives.set(proto, native.set!);
    Object.defineProperty(proto, "src", {
      ...native,
      set(value: unknown) {
        const ref = String(value);
        last.set(this, ref);
        if (!local(ref)) return native.set!.call(this, ref);
        void urlOf(ref).then((url) => last.get(this) === ref && native.set!.call(this, url ?? ref));
      },
    });
  }
  const NativeAudio = scope.Audio;
  scope.Audio = function (src?: string) {
    const audio = new NativeAudio();
    if (src !== undefined) audio.src = src;
    return audio;
  } as unknown as typeof Audio;
  scope.Audio.prototype = NativeAudio.prototype;

  // An element written as markup (innerHTML, setAttribute) asked the server first, and failed.
  const tried = new WeakMap<object, string>();
  scope.addEventListener(
    "error",
    (event) => {
      const el = event.target as HTMLElement;
      const ref = /^(IMG|AUDIO|VIDEO|SOURCE)$/.test(el?.tagName ?? "") ? el.getAttribute("src") : null;
      if (!ref || !local(ref) || tried.get(el) === ref) return;
      tried.set(el, ref);
      event.stopImmediatePropagation();
      void urlOf(ref).then((url) => {
        if (el.getAttribute("src") !== ref) return;
        if (!url) return void el.dispatchEvent(new scope.Event("error"));
        el.setAttribute("src", url);
        if (el.tagName === "SOURCE") (el.parentElement as HTMLMediaElement | null)?.load?.();
      });
    },
    true,
  );

  const nativeFetch = scope.fetch.bind(scope);
  scope.fetch = async (input, init) => {
    const file = typeof input === "string" && local(input) && /^get$/i.test(init?.method ?? "get") ? await ask(input) : null;
    return file ? new scope.Response(file.data, { headers: { "Content-Type": file.type } }) : nativeFetch(input, init);
  };
}

/** `html` with the script put before anything of its own that runs. */
export function withBridge(html: string): string {
  const script = `<script>(${siteMain.toString()})(window);</script>`;
  const at = /<head(?:\s[^>]*)?>/i.exec(html) ?? /<html(?:\s[^>]*)?>/i.exec(html) ?? /^\s*<!doctype[^>]*>/i.exec(html);
  const end = at ? at.index + at[0].length : 0;
  return html.slice(0, end) + script + html.slice(end);
}

/** Answers what the page in `frame` asks for, and nothing another window asks; returns what stops it. */
export function serveFrame(frame: HTMLIFrameElement, ask: SiteAsk): () => void {
  const answer = (event: MessageEvent) => {
    const asked = event.data?.ignisSite;
    if (!event.source || event.source !== frame.contentWindow || typeof asked?.ref !== "string") return;
    const page = event.source as Window;
    void ask(asked.ref)
      .catch(() => null)
      .then((file) => page.postMessage({ ignisSite: { id: asked.id, file } }, "*"));
  };
  window.addEventListener("message", answer);
  return () => window.removeEventListener("message", answer);
}
