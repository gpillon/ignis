import { type ImageId, type ImageStore, sha256, type StoredBlob, type StoredImage } from "./imageStore.ts";

// The `ImageStore` on IndexedDB. Five object stores: `images` holds what is
// known of each image (StoredImage) and `bytes` its bytes, so listing the
// images or adding up their size never reads a picture; `thumbs` the small
// copies; `docs` the documents, keyed [collection, id] with an index on the
// collection; `blobs` the bytes that are not a picture, each with what is
// known of it. Bytes are kept as an ArrayBuffer with their type, not as a
// Blob: every structured-clone implementation copies an ArrayBuffer, which is
// not true of a Blob.
//
// Version 2 added `blobs` (the workspaces' files, #170). An upgrade creates
// only the object stores the database does not have, and keeps the rest.

const VERSION = 2;

type Bytes = { id: ImageId; type: string; data: ArrayBuffer };
type BlobEntry = StoredBlob & { data: ArrayBuffer };
type Doc = { collection: string; id: string; value: unknown };

const done = <T,>(request: IDBRequest<T>) =>
  new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });

const finished = (tx: IDBTransaction) =>
  new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error("the transaction was aborted"));
  });

/** The browser refused to open the database (Firefox's `SecurityError` where site data is blocked): nothing can be kept here. */
export class StoreRefusedError extends Error {
  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause), { cause });
    this.name = "StoreRefusedError";
  }
}

/** An open request's error that is the browser denying the page any storage: `SecurityError`, and nothing else. */
const refuses = (err: unknown) => typeof err === "object" && err !== null && (err as { name?: unknown }).name === "SecurityError";

/** A tab at an older version holds the database: the stored sessions are there, so the page does not go to memory. */
export class StoreBlockedError extends Error {
  constructor() {
    super("another tab of the Playground holds this browser's store at an older version: close it, then reload this page");
    this.name = "StoreBlockedError";
  }
}

function open(factory: IDBFactory, name: string): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    let request: IDBOpenDBRequest;
    try {
      request = factory.open(name, VERSION);
    } catch (err) {
      reject(new StoreRefusedError(err));
      return;
    }
    request.onupgradeneeded = () => {
      const db = request.result;
      const has = (store: string) => db.objectStoreNames.contains(store);
      for (const store of ["images", "bytes", "thumbs", "blobs"]) if (!has(store)) db.createObjectStore(store, { keyPath: "id" });
      if (!has("docs")) db.createObjectStore("docs", { keyPath: ["collection", "id"] }).createIndex("collection", "collection");
    };
    // A page of an older version that holds the database open stops the upgrade until it closes, and it never
    // closes by itself: the page says so rather than wait for good. A page of this version steps aside for a newer one.
    request.onblocked = () => reject(new StoreBlockedError());
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    // Only the browser denying the page storage is a refusal. Any other failed open (a newer page's version, a full
    // disk, the browser's own UnknownError) is the store's error: the stored sessions may be there, so the page says
    // so rather than go to memory.
    request.onerror = () => reject(refuses(request.error) ? new StoreRefusedError(request.error) : request.error);
  });
}

const asBlob = (bytes: Bytes | undefined) => (bytes ? new Blob([bytes.data], { type: bytes.type }) : null);

/** The store on `factory` (the browser's `indexedDB`), in the database `name`; opened at the first call, not before. */
export function openIndexedDbStore(factory: IDBFactory, name = "ignis-playground"): ImageStore {
  let db: Promise<IDBDatabase> | null = null;
  // A failed open is not kept: the next call tries again, rather than fail the same way until a reload.
  const connect = () =>
    (db ??= open(factory, name).catch((err) => {
      db = null;
      throw err;
    }));
  async function read<T>(store: string, key: IDBValidKey): Promise<T | undefined> {
    const tx = (await connect()).transaction(store, "readonly");
    return (await done(tx.objectStore(store).get(key))) as T | undefined;
  }
  async function listImages(): Promise<StoredImage[]> {
    const tx = (await connect()).transaction("images", "readonly");
    return (await done(tx.objectStore("images").getAll())) as StoredImage[];
  }
  return {
    kind: "indexeddb",
    async putImage(blob, info) {
      const id = await sha256(blob);
      const data = await blob.arrayBuffer();
      const thumb = info.thumb ? { id, type: info.thumb.type, data: await info.thumb.arrayBuffer() } : null;
      const tx = (await connect()).transaction(["images", "bytes", "thumbs"], "readwrite");
      const had = (await done(tx.objectStore("images").get(id))) as StoredImage | undefined;
      const stored: StoredImage = had ?? { id, type: blob.type || "application/octet-stream", bytes: blob.size, width: info.width, height: info.height, added: Date.now() };
      if (!had) {
        tx.objectStore("images").put(stored);
        tx.objectStore("bytes").put({ id, type: stored.type, data } satisfies Bytes);
      }
      if (thumb && !(await done(tx.objectStore("thumbs").count(id)))) tx.objectStore("thumbs").put(thumb);
      await finished(tx);
      return { ...stored };
    },
    getImage: async (id) => asBlob(await read<Bytes>("bytes", id)),
    getThumb: async (id) => asBlob(await read<Bytes>("thumbs", id)),
    imageInfo: async (id) => (await read<StoredImage>("images", id)) ?? null,
    listImages,
    async deleteImage(id) {
      const tx = (await connect()).transaction(["images", "bytes", "thumbs"], "readwrite");
      for (const store of ["images", "bytes", "thumbs"]) tx.objectStore(store).delete(id);
      await finished(tx);
    },
    async putBlob(blob) {
      const id = await sha256(blob);
      const data = await blob.arrayBuffer();
      const tx = (await connect()).transaction("blobs", "readwrite");
      const had = (await done(tx.objectStore("blobs").get(id))) as BlobEntry | undefined;
      const entry: BlobEntry = had ?? { id, type: blob.type || "application/octet-stream", bytes: blob.size, added: Date.now(), data };
      if (!had) tx.objectStore("blobs").put(entry);
      await finished(tx);
      return { id: entry.id, type: entry.type, bytes: entry.bytes, added: entry.added };
    },
    getBlob: async (id) => asBlob(await read<BlobEntry>("blobs", id)),
    async deleteBlob(id) {
      const tx = (await connect()).transaction("blobs", "readwrite");
      tx.objectStore("blobs").delete(id);
      await finished(tx);
    },
    async putDoc(collection, id, value) {
      const tx = (await connect()).transaction("docs", "readwrite");
      tx.objectStore("docs").put({ collection, id, value } satisfies Doc);
      await finished(tx);
    },
    getDoc: async <T,>(collection: string, id: string) => ((await read<Doc>("docs", [collection, id]))?.value as T | undefined) ?? null,
    async listDocs<T>(collection: string) {
      const tx = (await connect()).transaction("docs", "readonly");
      const docs = (await done(tx.objectStore("docs").index("collection").getAll(collection))) as Doc[];
      return docs.map((d) => d.value as T);
    },
    async deleteDoc(collection, id) {
      const tx = (await connect()).transaction("docs", "readwrite");
      tx.objectStore("docs").delete([collection, id]);
      await finished(tx);
    },
    async usage() {
      const images = await listImages();
      const estimate = await globalThis.navigator?.storage?.estimate?.().catch(() => undefined);
      return {
        bytes: images.reduce((n, i) => n + i.bytes, 0),
        images: images.length,
        ...(estimate?.quota ? { quota: estimate.quota } : {}),
      };
    },
  };
}
