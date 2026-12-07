import { useSyncExternalStore } from "react";
import type { ImageStore } from "./imageStore.ts";
import { openIndexedDbStore, StoreRefusedError } from "./indexeddb.ts";
import { createMemoryStore } from "./memory.ts";

// The page's one store: IndexedDB where the browser has it and lets the page
// use it, memory otherwise. Chosen at the first call, never at import, so a
// module that imports this one loads where there is no IndexedDB (the tests,
// in Node). Where IndexedDB is there but the browser refuses to open it (site
// data blocked), the first call that finds out moves the page to memory and
// says so once: nothing is kept after a reload. A database held by another tab,
// or one that fails to open for any other reason (a newer page's version, a
// full disk), is not a refusal and keeps its own error: the stored sessions
// may be there.

let store: ImageStore | null = null;

type StoreNotice = { shown: boolean };
let notice: StoreNotice = { shown: false };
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
  setNotice({ shown: false });
}

/**
 * `primary` until it refuses to open; from then on a memory store, with `onRefused` called the first time. Each of
 * `ImageStore`'s methods is spelled out, so the compiler refuses a wrapper that misses one added to it.
 */
export function withMemoryFallback(primary: ImageStore, onRefused: () => void = () => {}): ImageStore {
  let current: ImageStore = primary;
  async function via<T>(call: (s: ImageStore) => Promise<T>): Promise<T> {
    const target = current;
    try {
      return await call(target);
    } catch (err) {
      if (!(err instanceof StoreRefusedError) || target !== primary) throw err;
      if (current === primary) {
        current = createMemoryStore();
        onRefused();
      }
      return call(current);
    }
  }
  return {
    get kind() {
      return current.kind;
    },
    putImage: (blob, info) => via((s) => s.putImage(blob, info)),
    getImage: (id) => via((s) => s.getImage(id)),
    getThumb: (id) => via((s) => s.getThumb(id)),
    imageInfo: (id) => via((s) => s.imageInfo(id)),
    listImages: () => via((s) => s.listImages()),
    deleteImage: (id) => via((s) => s.deleteImage(id)),
    putBlob: (blob) => via((s) => s.putBlob(blob)),
    getBlob: (id) => via((s) => s.getBlob(id)),
    deleteBlob: (id) => via((s) => s.deleteBlob(id)),
    putDoc: <T,>(collection: string, id: string, value: T) => via((s) => s.putDoc(collection, id, value)),
    getDoc: <T,>(collection: string, id: string) => via((s) => s.getDoc<T>(collection, id)),
    listDocs: <T,>(collection: string) => via((s) => s.listDocs<T>(collection)),
    deleteDoc: (collection, id) => via((s) => s.deleteDoc(collection, id)),
    usage: () => via((s) => s.usage()),
  };
}

export function pageStore(): ImageStore {
  store ??=
    typeof indexedDB === "undefined"
      ? createMemoryStore()
      : withMemoryFallback(openIndexedDbStore(indexedDB), () => setNotice({ shown: true }));
  return store;
}

/** Puts `replacement` in the page's place: what a test of a hook that reads the store does first. */
export function setPageStore(replacement: ImageStore | null) {
  store = replacement;
}
