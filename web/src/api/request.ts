// The chat request the Playground sends (GitHub #164): ignis's own
// `POST /v1/chat/completions`, streaming with the usage chunk, plus the
// thinking effort and the ignis lane tag extension `class`. With tools on,
// it also declares them, and the system message is the ignis prompt (what
// the tools add, read-only) followed by the owner's own.
//
// The page asks for a reply with a `ConversationRequest` — the settings, the
// turns and the tools — and the transport that carries it writes it on its
// own wire: this chat request over HTTP, a `response.create` on the socket
// (`responses.ts`, GitHub #283).

import type { PromptImage } from "../conversation/images.ts";
import type { ToolCall } from "./sse.ts";

/** Where every chat request goes; the connection budget reads these back off the timeline. */
export const CHAT_PATH = "/v1/chat/completions";

export type LaneTag = "interactive" | "agent";

/**
 * The efforts a request can name, in order; a model has some of them
 * (`efforts` of the model's state). `none` turns thinking off, so the request
 * never also sends `enable_thinking` — ignis rejects the two when they
 * disagree. `max` is ignis's own (spec server/08): the template renders it as
 * `xhigh`, and it thinks with no budget at all, ignoring any
 * `thinking_budget`.
 */
export const REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
export type ReasoningEffort = (typeof REASONING_EFFORTS)[number];

export type Settings = {
  systemPrompt: string;
  temperature: number;
  topP: number;
  /** `null` leaves the cap to the engine. */
  maxTokens: number | null;
  /** `null` sends none, and the server's default or the model's own applies. */
  reasoningEffort: ReasoningEffort | null;
  /**
   * How many tokens a reply may reason before ignis closes its thinking
   * (spec server/08): `null` leaves it to the server's `--model-thinking-budget`,
   * `0` is no budget, a count is that cap. It is kept through an effort that
   * cannot use it (`none`, `max`), and sent again once one can.
   */
  thinkingBudget: number | null;
  laneTag: LaneTag;
};

/** A turn of the conversation: an assistant turn may call tools, a tool turn answers one call. */
export type Turn = {
  role: "user" | "assistant" | "tool";
  content: string;
  /** Images sent with this turn; they make its content a list of parts. */
  images?: PromptImage[];
  toolCalls?: ToolCall[];
  toolCallId?: string;
  /**
   * What an assistant turn reasoned before it answered. The chat request
   * never resends it; the socket does (`responses.ts`), since the continuation
   * ignis keeps for a stream holds it and the full history has to match.
   */
  reasoning?: string;
  /**
   * The turn notice this turn was sent with (ADR 0072): a developer message
   * goes in ahead of the turn, with what the page told the model about it —
   * the memory notes, the moment. Each turn keeps the one it was sent with,
   * so a later request repeats them unchanged and only appends — which is
   * what leaves the engine a prefix to reuse. Rewriting them to the present
   * would cost the whole prefill.
   */
  notice?: string;
};

/** What the page asks a transport for: one reply to `turns`, with these settings and tools. */
export type ConversationRequest = { settings: Settings; turns: Turn[]; extras?: ToolExtras; responseFormat?: ResponseFormat };

/**
 * A reply held to a JSON schema (`response_format`, spec #287): the page's own
 * callers ask for one where they read the reply as data. Over chat completions
 * it is `response_format`; on the socket, `text.format` (#591).
 */
export type ResponseFormat = { name: string; schema: object };

/** An OpenAI function tool, as `tools[]` declares it. */
export type ToolDefinition = {
  type: "function";
  function: { name: string; description: string; parameters: object };
};

/**
 * A message's content when it carries images (GitHub #174): the OpenAI
 * content-part list ignis's vision path reads. The images come first and the
 * text after, the order the reference's own requests use.
 */
export type ContentPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } };

type WireMessage = {
  role: "system" | "developer" | "user" | "assistant" | "tool";
  /** A plain string unless the turn carries images: a turn without them must tokenize exactly as it always did. */
  content: string | ContentPart[];
  tool_calls?: { id: string; type: "function"; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
};

export type ChatRequest = {
  messages: WireMessage[];
  tools?: ToolDefinition[];
  stream: true;
  stream_options: { include_usage: true };
  temperature: number;
  top_p: number;
  max_tokens?: number;
  reasoning_effort?: ReasoningEffort;
  thinking_budget?: number;
  class: LaneTag;
  response_format?: { type: "json_schema"; json_schema: { name: string; schema: object; strict: true } };
};

/** One message already in the Playground's conversation. */
export type Exchange = Turn & { failed: boolean };

/**
 * What of the conversation goes back to the engine: every exchange except
 * the ones that produced nothing — a prompt whose reply failed or came back
 * empty is dropped together with that reply, so the history never holds two
 * user turns in a row. A reply stopped part-way keeps the text it got, and
 * a reply keeps its reasoning for the transports that resend it.
 */
export function conversationTurns(entries: Exchange[]): Turn[] {
  return keptEntries(entries).map((entry) => ({
    role: entry.role,
    content: entry.content,
    ...(entry.images?.length ? { images: entry.images } : {}),
    ...(entry.toolCalls?.length ? { toolCalls: entry.toolCalls } : {}),
    ...(entry.toolCallId ? { toolCallId: entry.toolCallId } : {}),
    ...(entry.reasoning ? { reasoning: entry.reasoning } : {}),
    ...(entry.notice ? { notice: entry.notice } : {}),
  }));
}

/** The entries `conversationTurns` sends back, whole: the part of the conversation the model reads. */
export function keptEntries<T extends Pick<Exchange, "role" | "content" | "toolCalls" | "failed">>(entries: T[]): T[] {
  const kept: T[] = [];
  // A reply that only called tools is not empty: its calls are the turn.
  const empty = (e: T | undefined) =>
    e !== undefined && e.role === "assistant" && (e.failed || (!e.content && !e.toolCalls?.length));
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    if (entry.role === "user" && empty(entries[i + 1])) {
      i++;
      continue;
    }
    if (empty(entry)) continue;
    kept.push(entry);
  }
  return kept;
}

/**
 * A turn's content: its text, or — when it carries images — the part list,
 * images first and the text behind them. A prompt sent with an image and no
 * words of its own contributes no text part at all.
 */
function wireContent(turn: Turn): string | ContentPart[] {
  if (!turn.images?.length) return turn.content;
  const images = turn.images.map((image): ContentPart => ({ type: "image_url", image_url: { url: image.url } }));
  return turn.content === "" ? images : [...images, { type: "text", text: turn.content }];
}

/** A turn on the wire, behind the developer message carrying its notice when it has one. Reasoning is never resent. */
function wireMessages(turn: Turn): WireMessage[] {
  const message: WireMessage = {
    role: turn.role,
    content: wireContent(turn),
    ...(turn.toolCalls?.length
      ? {
          tool_calls: turn.toolCalls.map((c) => ({
            id: c.id,
            type: "function" as const,
            function: { name: c.name, arguments: c.arguments },
          })),
        }
      : {}),
    ...(turn.toolCallId ? { tool_call_id: turn.toolCallId } : {}),
  };
  return turn.notice ? [{ role: "developer", content: turn.notice }, message] : [message];
}

/**
 * The `thinking_budget` a request with these settings sends, or `undefined`
 * for none: thinking off has no reasoning to cap, `max` ignores a budget, and
 * the server default is the field left out.
 */
export function thinkingBudgetOf(settings: Pick<Settings, "reasoningEffort" | "thinkingBudget">): number | undefined {
  if (settings.reasoningEffort === "none" || settings.reasoningEffort === "max") return undefined;
  return settings.thinkingBudget ?? undefined;
}

/** What the enabled tools add to a request: their prompt, ahead of the owner's, and their definitions. */
export type ToolExtras = { ignisPrompt?: string; tools?: ToolDefinition[] };

/** The system prompt a request sends: the ignis prompt, then the owner's; empty when both are blank. */
export function systemPromptOf(settings: Settings, extras: ToolExtras = {}): string {
  return [extras.ignisPrompt ?? "", settings.systemPrompt].filter((part) => part.trim() !== "").join("\n\n");
}

export function buildChatRequest(settings: Settings, turns: Turn[], extras: ToolExtras = {}, responseFormat?: ResponseFormat): ChatRequest {
  const system = systemPromptOf(settings, extras);
  const thinkingBudget = thinkingBudgetOf(settings);
  return {
    messages: [...(system ? [{ role: "system" as const, content: system }] : []), ...turns.flatMap(wireMessages)],
    ...(extras.tools?.length ? { tools: extras.tools } : {}),
    stream: true,
    stream_options: { include_usage: true },
    temperature: settings.temperature,
    top_p: settings.topP,
    ...(settings.maxTokens !== null ? { max_tokens: settings.maxTokens } : {}),
    ...(settings.reasoningEffort !== null ? { reasoning_effort: settings.reasoningEffort } : {}),
    ...(thinkingBudget !== undefined ? { thinking_budget: thinkingBudget } : {}),
    class: settings.laneTag,
    ...(responseFormat ? { response_format: { type: "json_schema" as const, json_schema: { ...responseFormat, strict: true as const } } } : {}),
  };
}
