import type { ReasoningEffort, Settings } from "../api/request.ts";

/** What the Settings panel sets: a request's settings. */
export type PlaygroundSettings = Settings;

export const DEFAULT_SETTINGS: PlaygroundSettings = {
  systemPrompt: "",
  temperature: 1,
  topP: 0.95,
  maxTokens: 16384,
  // Each model has a default effort of its own, which the server can change: none is sent until one is picked.
  reasoningEffort: null,
  // The server's own default: the Playground sends no budget until one is picked.
  thinkingBudget: null,
  laneTag: "interactive",
};

export const EFFORT_LABELS: Record<ReasoningEffort, string> = {
  none: "Off",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Xhigh",
  max: "Max",
};

/** The efforts to offer while no model has named its own (one is loading, or the image model is loaded): Qwen3.8's. */
export const UNNAMED_EFFORTS: ReasoningEffort[] = ["none", "low", "medium", "xhigh", "max"];

/**
 * The effort picked, for the model that has `efforts`: none where that model does not have it. The pick itself is
 * kept, for a switch back to the model it was made on.
 */
export const effortHere = (picked: ReasoningEffort | null, efforts: ReasoningEffort[] | undefined): ReasoningEffort | null =>
  picked !== null && efforts && !efforts.includes(picked) ? null : picked;
