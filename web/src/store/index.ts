import { useSyncExternalStore } from "react";
import type { ImageStore } from "./imageStore.ts";
import { openIndexedDbStore, StoreRefusedError } from "./indexeddb.ts";
import { createMemoryStore } from "./memory.ts";

// The page's one store: IndexedDB where the browser has it and lets the page
// use it, memory otherwise. Chosen at the first call, never at import, so a
// module that imports this one loads where there is no IndexedDB (the tests,
// in Node). Where IndexedDB is there but the browser refuses to open it (site
// data blocked), the first call that finds out moves the page to memory and
// says so once: nothing is kept after a reload. A database held by another tab
// is not a refusal and keeps its own message: the stored sessions are there.

let store: ImageStore | null = null;

type StoreNotice = { shown: boolean; why: string };
let notice: StoreNotice = { shown: false, why: "" };
const listeners = new Set<() => void>();

function setNotice(next: StoreNotice) {
  notice = next;
  for (const listener of listeners) listener();
}

export function getStoreNotice(): StoreNotice {
  return notice;
}

export function subscribeStoreNotice(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useStoreNotice(): StoreNotice {
  return useSyncExternalStore(subscribeStoreNotice, getStoreNotice, getStoreNotice);
}

export function dismissStoreNotice() {
  setNotice({ ...notice, shown: false });
}

const METHODS = [
  "putImage", "getImage", "getThumb", "imageInfo", "listImages", "deleteImage",
  "putBlob", "getBlob", "deleteBlob", "putDoc", "getDoc", "listDocs", "deleteDoc", "usage",
] as const;

/** `primary` until it refuses to open; from then on a memory store, with the notice raised the first time. */
export function withMemoryFallback(primary: ImageStore, onRefused: (err: Error) => void = () => {}): ImageStore {
  let current: ImageStore = primary;
  let memory: ImageStore | null = null;
  const wrapped = {
    get kind() {
      return current.kind;
    },
  } as Record<string, unknown>;
  for (const method of METHODS) {
    wrapped[method] = async (...args: unknown[]) => {
      const call = (s: ImageStore) => (s[method] as (...a: unknown[]) => Promise<unknown>)(...args);
      const target = current;
      try {
        return await call(target);
      } catch (err) {
        if (!(err instanceof StoreRefusedError) || target !== primary) throw err;
        if (current === primary) {
          memory ??= createMemoryStore();
          current = memory;
          onRefused(err);
        }
        return call(current);
      }
    };
  }
  return wrapped as unknown as ImageStore;
}

export function pageStore(): ImageStore {
  store ??=
    typeof indexedDB === "undefined"
      ? createMemoryStore()
      : withMemoryFallback(openIndexedDbStore(indexedDB), (err) => setNotice({ shown: true, why: err.message }));
  return store;
}

/** Puts `replacement` in the page's place: what a test of a hook that reads the store does first. */
export function setPageStore(replacement: ImageStore | null) {
  store = replacement;
}
