import type { ToolDefinition } from "../api/request.ts";
import { keptMessages, type Message } from "../sessions/sessions.ts";
import type { LocalRun } from "../tools/local/local.ts";
import { authorLabel, cleanName, KIND_LABEL, kindOf, latest, linesOf, present, type StoredBytes, timeLabel, type Version, type WorkspaceFile } from "./files.ts";
import type { ChatBinding, Reader, Seen, Workspaces } from "./workspaces.ts";

// The model's entrance to the workspace module: list_files, read_file,
// write_file, edit_file and delete_file, declared whenever the Workspace
// switch is on, with or without a workspace yet (ADR 0072: the tools block
// never changes with what the chat holds). They run in the browser like the
// other local tools, through the local tools' router; a sub-agent of the chat
// runs them too, as a reader of its own. The module's guard refuses a
// reader's change over a version it has not seen.

export const LIST_FILES = "list_files";
export const READ_FILE = "read_file";
export const WRITE_FILE = "write_file";
export const EDIT_FILE = "edit_file";
export const DELETE_FILE = "delete_file";

export const WORKSPACE_TOOL_NAMES: readonly string[] = [LIST_FILES, READ_FILE, WRITE_FILE, EDIT_FILE, DELETE_FILE];

/** The most read_file returns at once, in characters. */
export const READ_LIMIT = 20_000;

/** A picture redrawn for the model as an attached one is (conversation/images.ts): a `data:` URI and its size. */
export type ScalePicture = (blob: Blob, name: string) => Promise<{ url: string; width: number; height: number }>;

/** Who calls a workspace tool: the chat, and the reader calling, which is the chat's own unless a sub-agent of it calls. */
export type WorkspaceAccess = {
  workspaces: Workspaces;
  chat: ChatBinding;
  /** A sub-agent's reader (ChatBinding.agent), made once for its whole run; the chat's own reader when absent. */
  reader?: Reader;
  /**
   * Whether the loaded model has vision, asked at each call: a picture goes
   * into the tool's output only when it has, since with vision off any
   * picture in the prompt refuses the whole request. Absent, it has none.
   */
  vision?: () => boolean;
  /** How a picture read with vision is redrawn for the model; the browser's canvas in the page. */
  scale?: ScalePicture;
};

const tool = (name: string, description: string, properties: object, required: string[]): ToolDefinition => ({
  type: "function",
  function: { name, description, parameters: { type: "object", properties, required } },
});

export const LIST_FILES_TOOL = tool(LIST_FILES, "List the files of the chat's workspace: each one's name, kind, size, last change and author.", {}, []);

export const READ_FILE_TOOL = tool(
  READ_FILE,
  `Read a file of the workspace as numbered lines: a text file, a PDF's text, or an audio file's transcript (no speakers). Returns up to ${READ_LIMIT.toLocaleString("en-US")} characters at a time, and where to go on. A picture comes back as the picture itself when you can see pictures, else as its size.`,
  {
    name: { type: "string", description: "The file's name, as list_files gives it." },
    offset: { type: "integer", description: "The first line to read, from 1; 1 by default." },
    limit: { type: "integer", description: "How many lines to read at most; as many as fit by default." },
  },
  ["name"],
);

export const WRITE_FILE_TOOL = tool(
  WRITE_FILE,
  "Create a text file in the workspace, or replace one whole. Each write is a new version of the file.",
  {
    name: { type: "string", description: "The file name with its extension; `/` makes folders, like notes.md or site/index.html." },
    content: { type: "string", description: "The whole content of the file." },
  },
  ["name", "content"],
);

export const EDIT_FILE_TOOL = tool(
  EDIT_FILE,
  "Change a text file of the workspace by replacing one passage, which must occur exactly once in the file. Each edit is a new version of the file.",
  {
    name: { type: "string", description: "The file's name, as list_files gives it." },
    old: { type: "string", description: "The passage to replace, exactly as the file holds it, without the line numbers read_file adds: enough of it to occur only once." },
    new: { type: "string", description: "The text that takes its place; empty to remove the passage." },
  },
  ["name", "old", "new"],
);

export const DELETE_FILE_TOOL = tool(
  DELETE_FILE,
  "Delete a file of the workspace. It leaves the workspace, and its history keeps every version.",
  { name: { type: "string", description: "The file's name, as list_files gives it." } },
  ["name"],
);

export const WORKSPACE_PROMPT = `# Workspace
The chat can have a workspace: files you and the user work on together, which stay across turns and chats. It is created with its first file, which you write or the user attaches; a file the user attaches is named in their message. Its files reach you in a notice after the conversation: at a chat's first turn each file's name, kind and size, and later only the files the user or another chat created, changed, renamed or deleted since the last notice.
- See what it holds with \`list_files\`: each file's name, kind, size, last change and author.
- Read a file with \`read_file\` as numbered lines, a range at a time; a PDF reads as its text, an audio file as its transcript, without speakers, and a picture is shown to you when you can see pictures. Read a file before you rely on it or change it.
- Write a text file with \`write_file\`: code, a document, data — anything worth keeping. It creates the file or replaces it whole. Mention the file in your reply instead of repeating its content.
- Change part of a text file with \`edit_file\`: it replaces one passage, which must occur exactly once in the file. Prefer it to rewriting a file whole for a small change.
- Delete a file that is no longer needed with \`delete_file\`; its history keeps it.
- You change a file only as you last read or wrote it: when the user, another chat or an agent has changed it since, your change is refused. Read the file again, then make yours.
- A name may hold \`/\` for folders, like \`site/index.html\`.
- An HTML file can use the workspace's other files by their relative path, pictures you made included: in \`<img>\`, \`<script>\` and stylesheet links, and from its scripts. A CSS \`url()\` does not reach them.`;

/** What a workspace call does: the change to its run, or why it failed, with what the failed run still records. */
export type WorkspaceOutcome = { ok: true; run: Partial<LocalRun> & { result: string } } | { ok: false; error: string; run?: Partial<LocalRun> };

const NO_WORKSPACE = "This chat has no workspace yet: it is created with the first file you write or the user attaches.";

const DELETED = "This chat's workspace was deleted: a new one is created with the next file you write or the user attaches.";

const count = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** The reader calling: the sub-agent's own, or the chat's. */
const readerOf = (access: WorkspaceAccess): Reader => access.reader ?? access.chat.reader;

const textSize = (text: string) => `${count(linesOf(text).length, "line")}, ${count(text.length, "character")}`;

/** The version's size: lines and characters for text, bytes for the rest, and the text derived from them. */
export function sizeOf(version: Version): string {
  if (version.text !== undefined) return textSize(version.text);
  // An older chat's PDF comes with its text alone: that chat never kept the bytes.
  const parts = [...(version.bytes ? [count(version.bytes.size, "byte")] : []), ...(version.derived !== undefined ? [`its text ${count(version.derived.length, "character")}`] : [])];
  return parts.length > 0 ? parts.join(", ") : count(0, "byte");
}

const fileLine = (file: WorkspaceFile, access: WorkspaceAccess) => {
  const v = latest(file);
  return `- ${file.name}: ${KIND_LABEL[file.kind]}, ${sizeOf(v)}; version ${v.n}, changed ${timeLabel(v.at)} by ${authorLabel(v.author, readerOf(access).author)}`;
};

/** The workspace's file named `name`, or a deleted file of that name, or why there is none. */
async function find(access: WorkspaceAccess, raw: string): Promise<{ file: WorkspaceFile } | { error: string }> {
  const id = access.chat.bound();
  if (!id) return { error: NO_WORKSPACE };
  const all = await access.workspaces.files(id);
  if (all.length === 0 && !(await access.workspaces.get(id))) return { error: DELETED };
  const listed = all.filter(present);
  const name = cleanName(raw);
  const file = listed.find((f) => f.name === name) ?? all.find((f) => f.name === name);
  if (file) return { file };
  return {
    error:
      listed.length > 0
        ? `No file is named "${raw}". The files are: ${listed.map((f) => `"${f.name}"`).join(", ")}.`
        : `No file is named "${raw}": the workspace holds no files.`,
  };
}

const integer = (value: unknown): number | undefined => (typeof value === "number" && Number.isFinite(value) ? Math.floor(value) : undefined);

/** Lines `offset` on of `text`, numbered, as many as `limit` asks and READ_LIMIT allows. */
function readLines(name: string, version: Version, text: string, offset?: number, limit?: number): WorkspaceOutcome {
  const lines = linesOf(text);
  const total = lines.length;
  const tag = `${name}, version ${version.n}`;
  if (total === 0) return { ok: true, run: { read: { name, from: 0, to: 0, total: 0, lines: true }, result: `[${tag}: the file is empty.]` } };
  const from = Math.max(1, offset ?? 1);
  if (from > total) return { ok: false, error: `${name} has ${count(total, "line")}: line ${from} is past its end.` };
  const most = Math.max(1, limit ?? total);
  const width = String(Math.min(total, from + most - 1)).length;
  const out: string[] = [];
  let used = 0;
  let cut = "";
  for (let n = from; n <= total && out.length < most; n++) {
    const numbered = `${String(n).padStart(width)}\t${lines[n - 1]}`;
    if (used + numbered.length > READ_LIMIT) {
      if (out.length === 0) {
        out.push(numbered.slice(0, READ_LIMIT));
        cut = ` Line ${n} has ${count(lines[n - 1].length, "character")}: only its start fits.`;
      }
      break;
    }
    out.push(numbered);
    used += numbered.length + 1;
  }
  const to = from + out.length - 1;
  const more = to < total ? ` Call read_file with offset ${to + 1} for the rest.` : "";
  return {
    ok: true,
    run: { read: { name, from, to, total, lines: true }, result: `${out.join("\n")}\n\n[${tag}: lines ${from}–${to} of ${total}.${cut}${more}]` },
  };
}

/**
 * A picture as read_file returns it: with vision, the picture itself redrawn
 * to the long edge an attached one gets, beside a line saying what it is;
 * without, that line alone, with the picture's size in pixels and in bytes.
 */
async function readPicture(access: WorkspaceAccess, name: string, version: Version, bytes: StoredBytes & { store: "image" }): Promise<WorkspaceOutcome> {
  const pixels = bytes.width && bytes.height ? ` of ${bytes.width} × ${bytes.height} pixels` : "";
  const facts = `${name}, version ${version.n}: a picture${pixels}, ${count(bytes.size, "byte")}`;
  if (!access.vision?.() || !access.scale) {
    return { ok: true, run: { picture: { name, seen: false }, result: `[${facts}. The loaded model has no vision, so the picture itself is not shown to you.]` } };
  }
  const blob = await access.workspaces.content(version);
  if (!blob) return { ok: false, error: `The browser no longer holds the bytes of ${name}.` };
  let scaled: Awaited<ReturnType<ScalePicture>>;
  try {
    scaled = await access.scale(blob, name);
  } catch (err) {
    return { ok: false, error: `${name} could not be redrawn for you: ${err instanceof Error ? err.message : String(err)}` };
  }
  return {
    ok: true,
    run: {
      picture: { name, seen: true },
      images: [{ name, url: scaled.url, width: scaled.width, height: scaled.height }],
      result: `[${facts}, shown here at ${scaled.width} × ${scaled.height}.]`,
    },
  };
}

/** Runs one workspace call: `name` is the tool, `args` its parsed arguments. */
export async function runWorkspaceTool(name: string, args: Record<string, unknown>, access: WorkspaceAccess, signal?: AbortSignal): Promise<WorkspaceOutcome> {
  const reader = readerOf(access);
  const named = typeof args.name === "string" ? args.name.trim() : "";
  const needsName = 'The call needs the "name" of a file, as list_files gives it.';
  switch (name) {
    case LIST_FILES: {
      const id = access.chat.bound();
      if (!id) return { ok: true, run: { listed: 0, result: NO_WORKSPACE } };
      const [workspace, all] = await Promise.all([access.workspaces.get(id), access.workspaces.files(id)]);
      if (!workspace) return { ok: true, run: { listed: 0, result: DELETED } };
      const listed = all.filter(present);
      const title = `The workspace "${workspace.name}"`;
      return {
        ok: true,
        run: {
          listed: listed.length,
          result: listed.length > 0 ? `${title} holds ${count(listed.length, "file")}:\n${listed.map((f) => fileLine(f, access)).join("\n")}` : `${title} holds no files.`,
        },
      };
    }
    case READ_FILE: {
      if (!named) return { ok: false, error: needsName };
      const found = await find(access, named);
      if ("error" in found) return { ok: false, error: found.error };
      const { file } = found;
      const version = latest(file);
      const tag = `${file.name}, version ${version.n}`;
      const seen = { workspace: file.workspace, file: file.id, name: file.name, version: version.n };
      // A PDF's text or an audio file's transcript is computed on the version's first read, and kept with it.
      const readable = await access.workspaces.readable(file, version, signal);
      if (!readable.ok) {
        // Shown the version it cannot have the text of now, as with any file it cannot read: the reader may delete it.
        access.workspaces.read(reader, file);
        return { ok: false, error: readable.error, run: { seen } };
      }
      const text = readable.text;
      const outcome: WorkspaceOutcome = version.deleted
        ? {
            ok: true,
            run: { result: `[${tag}: deleted by ${authorLabel(version.author, reader.author)}, ${timeLabel(version.at)}. Its history keeps the versions before it; write_file creates the file again.]` },
          }
        : file.kind === "picture" && version.bytes?.store === "image"
          ? await readPicture(access, file.name, version, version.bytes)
          : (file.kind !== "text" && file.kind !== "pdf" && file.kind !== "audio") || text === undefined
          ? {
              ok: true,
              run: { result: `[${tag}: ${file.kind === "other" ? "a file of a kind" : `a ${KIND_LABEL[file.kind]} file, which`} read_file cannot read; ${sizeOf(version)}.]` },
            }
          : readLines(file.name, version, text, integer(args.offset), integer(args.limit));
      if (!outcome.ok) return outcome;
      // Whatever the call showed of the file, the reader has seen that version, and may change it next.
      access.workspaces.read(reader, file);
      return { ok: true, run: { ...outcome.run, seen } };
    }
    case WRITE_FILE: {
      const raw = typeof args.name === "string" ? args.name : "";
      const clean = cleanName(raw);
      if (!clean) return { ok: false, error: 'The call needs a "name": the file name with its extension, like notes.md or site/index.html.' };
      if (typeof args.content !== "string") return { ok: false, error: 'The call needs "content" as text.' };
      const kind = kindOf(clean);
      if (kind !== "text") return { ok: false, error: `write_file writes text files, and ${clean} names a ${KIND_LABEL[kind]} file.` };
      const content = args.content;
      const outcome = await access.workspaces.writeText(await access.chat.workspace(), clean, content, reader);
      if (!outcome.ok) return { ok: false, error: outcome.error };
      const { written } = outcome;
      return {
        ok: true,
        run: {
          written,
          result: `${outcome.created ? "Created" : "Wrote"} ${written.name}, version ${written.version} (${textSize(content)}), in the workspace "${outcome.workspace.name}". The user sees it in your reply.`,
        },
      };
    }
    case EDIT_FILE: {
      if (!named) return { ok: false, error: needsName };
      if (typeof args.old !== "string" || typeof args.new !== "string") {
        return { ok: false, error: 'The call needs "old", the passage to replace, and "new", the text that takes its place, both as text.' };
      }
      const found = await find(access, named);
      if ("error" in found) return { ok: false, error: found.error };
      const outcome = await access.workspaces.editText(found.file.workspace, found.file.id, args.old, args.new, reader);
      if (!outcome.ok) return { ok: false, error: outcome.error };
      const { written } = outcome;
      return {
        ok: true,
        run: { written, result: `Edited ${written.name}, version ${written.version} (${textSize(outcome.version.text ?? "")}). The user sees it in your reply.` },
      };
    }
    case DELETE_FILE: {
      if (!named) return { ok: false, error: needsName };
      const found = await find(access, named);
      if ("error" in found) return { ok: false, error: found.error };
      const outcome = await access.workspaces.deleteFile(found.file.workspace, found.file.id, reader);
      if (!outcome.ok) return { ok: false, error: outcome.error };
      const { written } = outcome;
      return {
        ok: true,
        run: { written, result: `Deleted ${written.name}: version ${written.version} marks it deleted, and its history keeps the versions before it.` },
      };
    }
    default:
      return { ok: false, error: `"${name}" is not a workspace tool.` };
  }
}

/**
 * What a chat's history has shown its model of the workspace: the version of
 * each file its own calls read or made, the pictures its make_image calls
 * landed among them, oldest first; its sub-agents' calls are theirs. Only the
 * history the model reads counts, as for the turn notice (knownFilesOf): a
 * failed reply a request leaves out read nothing. The chat's reader starts
 * each turn from it (ChatBinding), so a chat resumed after a reload has seen
 * what it read before, and a turn run again without the reply that read a
 * file has not.
 */
export function seenIn(messages: Message[]): Seen[] {
  const versions = keptMessages(messages).flatMap((m) => [
    ...(m.local ?? []).map((run) => run.written ?? run.seen),
    ...(m.imageRuns ?? []).flatMap((r) => r.made ?? []).map((made) => made.file),
  ]);
  return versions.flatMap((v) => (v ? [{ file: v.file, version: v.version }] : []));
}
