import { IDBFactory } from "fake-indexeddb";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StoreNotice } from "../app/StoreNotice.tsx";
import { dismissStoreNotice, getStoreNotice, pageStore, setPageStore, withMemoryFallback } from "./index.ts";
import { openIndexedDbStore } from "./indexeddb.ts";

// Where the browser refuses IndexedDB (GitHub #791): the page keeps its work in memory and says so once.

const refusing = () => {
  const factory = new IDBFactory();
  factory.open = () => {
    throw new DOMException("The operation is insecure", "SecurityError");
  };
  return factory;
};

const bytes = async (blob: Blob | null) => [...new Uint8Array(await blob!.arrayBuffer())];

describe("the page's store where the browser refuses IndexedDB", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    setPageStore(null);
    dismissStoreNotice();
  });

  it("stores and reads back a picture, a blob and a document in memory, and says so once", async () => {
    vi.stubGlobal("indexedDB", refusing());
    expect(getStoreNotice().shown).toBe(false);
    const store = pageStore();
    const picture = await store.putImage(new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" }), { width: 1, height: 1 });
    expect(await bytes(await store.getImage(picture.id))).toEqual([1, 2, 3]);
    const { id } = await store.putBlob(new Blob([new Uint8Array([9])], { type: "audio/wav" }));
    expect(await bytes(await store.getBlob(id))).toEqual([9]);
    await store.putDoc("workspaces", "w", { name: "Kept" });
    expect(await store.getDoc("workspaces", "w")).toEqual({ name: "Kept" });
    expect(store.kind).toBe("memory");

    const html = renderToStaticMarkup(<StoreNotice />);
    expect(html).toContain("Nothing is kept after a reload");
    dismissStoreNotice();
    await store.putDoc("workspaces", "x", {});
    expect(renderToStaticMarkup(<StoreNotice />)).toBe("");
  });

  it("keeps the database's own message when another tab holds it, and does not go to memory", async () => {
    const factory = new IDBFactory();
    await new Promise<void>((resolve, reject) => {
      const request = factory.open("held", 1);
      request.onupgradeneeded = () => request.result.createObjectStore("docs", { keyPath: ["collection", "id"] });
      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
    });
    const store = withMemoryFallback(openIndexedDbStore(factory, "held"));
    await expect(store.listDocs("chat-sessions")).rejects.toThrow(
      "another tab of the Playground holds this browser's store at an older version: close it, then reload this page",
    );
    expect(store.kind).toBe("indexeddb");
  });

  it("does not go to memory for a failure that is not a refusal to open", async () => {
    const store = withMemoryFallback(openIndexedDbStore(new IDBFactory(), "ok"));
    await store.putDoc("c", "k", 1);
    expect(store.kind).toBe("indexeddb");
  });
});
