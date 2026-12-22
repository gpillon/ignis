---
title: "Chat completions"
description: "POST /v1/chat/completions: fields, streaming, tools, reasoning and the agent lane."
sidebar:
  order: 2
---

Accepts `messages` (role + content), `model`, `stream`, `max_tokens`,
`temperature` (0..2), `top_p` (0..1), `presence_penalty` and
`frequency_penalty` (-2..2), and a signed 64-bit `seed`.

- `top_k` is an **Ignis extension**, not an OpenAI Chat Completions parameter:
  0..20, where 0 selects the 20-candidate sampler cap during stochastic
  sampling.
- `class` is an **Ignis extension**: the request's lane tag, `interactive`
  (default) or `agent`. The same class can be stated as an `@agent` suffix on
  the model name.
- `reasoning_effort` is `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or
  `max`, and also `off`, which is `none`. A level the model does not
  have is the next one up that it has, else its highest
  ([each model's levels](../concepts/reasoning.md#thinking-and-its-budget)).
- `enable_thinking` and `preserve_thinking` are **Ignis extensions**: whether
  the model thinks, and whether the prompt keeps the reasoning of earlier turns.
  Both are also read from `chat_template_kwargs`, and so is
  `reasoning_effort`. A field sent in both places must have one value.
- `thinking_budget` is an **Ignis extension**: the reasoning tokens this
  request may spend before its close is forced. Absent takes
  `--model-thinking-budget`, `0` means no budget, and `reasoning_effort: "max"`
  ignores it and runs with no budget. The budget always leaves 2,048 tokens of
  `max_tokens` for the answer. A forced close is reported as
  `thinking_budget_forced_at` on the choice (on the finish chunk when
  streaming; top-level on `/v1/responses`): the reasoning tokens emitted when
  it began. The field is absent when the close was not forced, and on a turn
  that a `stop` sequence or `parallel_tool_calls: false` ended before the
  model did.
- **A turn that ends inside its reasoning answers.** With thinking on, an end
  of turn the model draws while its reasoning block is still open becomes the
  block's `</think>`, and the model goes on to answer — usually with the call
  or the text it was writing in its reasoning, now on the content channel.
  Such a turn used to come back as reasoning only, with no content and no
  tool call. The same holds on `/v1/responses`. The request log's
  `ignis.request.done` line marks it with `reasoning_redirected_at`, the
  output index of that `</think>`. With thinking off, or `ignore_eos`, the
  end of turn ends the turn as it always has.
- **A loop in the reasoning is taken back** (`--model-loop-guard`, `rewind`
  by default, in the table above). `usage.completion_tokens_details.rewound_tokens`
  (`usage.output_tokens_details.rewound_tokens` on `/v1/responses`) counts
  the tokens taken back, which `completion_tokens` (`output_tokens`) still
  counts; it is absent when nothing was. On `/v1/responses`,
  `include: ["reasoning.encrypted_content"]` gives each reasoning item an
  `encrypted_content` with the reasoning as the model saw it, and a
  reasoning input item that carries one is rendered from it in place of its
  text.
- Values outside the ranges above are rejected with
  `invalid_sampling_parameter`; they are never silently clamped.
- **Absent sampling fields take the Qwen3.8 model card's values** for the
  request's mode, each field on its own (spec server/12):

  | mode | `temperature` | `top_p` | `top_k` | `presence_penalty` | `frequency_penalty` |
  |---|---:|---:|---:|---:|---:|
  | thinking | 1.0 | 0.95 | 20 | 0 | 0 |
  | `enable_thinking: false` | 0.7 | 0.80 | 20 | 1.5 | 0 |

  An absent `seed` is a fresh one per request, so two identical requests are
  two independent samples; a sent `seed` is kept. Sampling runs on the GPU,
  and its RNG is counter-based, keyed by the seed, the sequence's own position
  and the draw's purpose (prefill or decode): what a request generates depends on its own seed alone, never on
  which requests shared its decode round, and no RNG state travels with a
  sequence that is moved off the device and back. **Greedy is
  `temperature: 0`**: the fields such a request does not send are neutral,
  and because the leaf's greedy branch does not read stochastic filters or
  penalties, a non-neutral `top_p`, `top_k`, `presence_penalty` or
  `frequency_penalty` sent with it is rejected rather than ignored.
- A request that sends no `max_tokens` (nor `max_completion_tokens`, nor
  `max_output_tokens` on `/v1/responses`) generates at most
  `--model-default-max-tokens` tokens, its reasoning included. The flag is 38,912
  unless you set it (`IGNIS_MODEL_DEFAULT_MAX_TOKENS`, make `DEFAULT_MAX_TOKENS`).
  Such a request ends with `finish_reason: "length"` when it gets there
  (`incomplete` with `max_output_tokens` on `/v1/responses`). Before, it could
  generate to the end of the context. Send `max_tokens` for more, or start the
  server with `--model-default-max-tokens 0` for the old behaviour.
- `max_completion_tokens` is `max_tokens` under OpenAI's current name — the
  one the current SDKs send. Both with different values is a 400.
- `stop` (a string, or 1 to 4 non-empty strings) ends the answer before the
  first sequence to appear in its content, with `finish_reason: "stop"`. The
  sequence is never emitted, streaming included; it is never matched in the
  reasoning, nor inside a tool call.
- `tool_choice` takes `"auto"` (the default), `"none"`, `"required"`, and a
  named function (`{"type": "function", "function": {"name": "..."}}`, or
  `{"type": "function", "name": "..."}` on the responses API). The last two
  force the call's opening — `<tool_call>` and the function tag, with the
  name when one is named — and the model writes the arguments. With thinking
  on (the default) the opening is forced right after the reasoning block
  closes, so the model still thinks first; with `enable_thinking: false` it
  is the first thing generated. After a `</think>` the model wrote itself,
  the first forced token is the opening's second, its joiner (the `\n` after
  `<tool_call>`): the token before it was drawn unseen, and may itself have
  opened the call. The call comes back as any other call does,
  with `finish_reason: "tool_calls"`. Naming a function that is not in
  `tools`, `"required"` with no tools, and a `max_tokens` shorter than the
  opening are a 400; so is a tokenizer that cannot force the opening
  (`tool_choice_unsupported` — with thinking on it needs `</think>` and
  `<tool_call>` to be single tokens, and `enable_thinking: false` is the
  way out). With thinking on the reasoning spends the same `max_tokens`: a
  block that never closes ends `length` with no call, which the thinking
  budget's answer reserve prevents.
- `parallel_tool_calls: false` gives at most one tool call per turn.
  The turn ends at the close
  of its first call, with `finish_reason: "tool_calls"`: nothing the model
  generates after that close reaches you or counts in `usage`, streamed or
  not. A call the model writes inside its reasoning is not a call and ends
  nothing, and neither does a call block that does not parse, which never
  reaches you: the model goes on as with `true`, and the turn's call is the
  next one that parses, if it writes one. With `tool_choice: "required"` or
  a named function the turn of a
  [held tool](structured-output.md#held-tools-strict-true) has exactly one
  call; with a tool that is not held, a turn whose only block does not parse
  has none. `true` or absent serves every call the model writes, as before.
  It holds on every model, Flash-Next included.
- **A tool call the cap cuts comes back as the model wrote it**, as OpenAI's
  API returns one: a call `max_tokens`
  stops before it closes is the last entry of `tool_calls`, after the calls
  that closed, with its name and the arguments written so far, and the answer
  ends `finish_reason: "length"`. The arguments are the start of the JSON the
  call would have had, never closed: cut after `printl` in a `write_file`
  call's `content`, they are `{"path":"src/main.rs","content":"fn main()
  {\n    printl`. They do not parse, and `length` says the call is not
  complete: do not run it (OpenAI's SDKs raise on `length`). Streamed, it is
  one whole `tool_calls` delta, the last before the `length` finish chunk. A
  call cut before its function's name closes is not sent, and every other
  end (the model's own, a `stop` sequence, a cancel, an engine error) drops a
  call left open, as before. A cut call sent back in a later turn's history
  is rendered with no parameters (`{}`), with a warning in the server's log.
  A deadline that passes under `timeout_reply: partial` cuts a call the same
  way ([Deadlines](deadlines.md)); a cut call is not counted in
  `ignis_tool_calls_total`.
- `response_format: {"type": "json_object"}` holds the answer to a valid JSON
  object, and `{"type": "json_schema", "json_schema": {...}}` to your schema,
  streamed or not (on the 27B, and from 0.12.2 on Qwen4-35B-A3B and
  Flash-Next): each
  sampled token is checked and a miss repaired. Under `strict: true` OpenAI's
  strict subset is held exactly and a schema outside it is refused by name;
  without it the rest is inert. `{"type": "text"}` is a free answer, and
  0.12.1 refuses structured output on Qwen4-35B-A3B and Flash-Next naming
  the model ([Structured output](structured-output.md)). Beside `tools`, each turn
  either calls a tool or answers under the schema: a turn that opens a call
  before its answer starts is released from the schema, and
  `tool_choice: "required"` or a named function still forces the call
  ([Tools beside structured output](structured-output.md#tools-beside-structured-output)).
- `ignis_describe_schema` is an **Ignis extension**: with
  `json_schema`, the server describes the schema to the model in a block after
  the conversation, where the assistant's turn opens, and `false` leaves the
  prompt as you sent it, for a client whose own prompt already describes the
  schema. Absent or `null` takes `--model-describe-schema` (on by default);
  a value that is not a boolean is a 400 naming it. `json_object` adds
  nothing either way
  ([the schema, described to the model](structured-output.md#the-schema-described-to-the-model)).
- Non-streaming returns `choices[].message.content` plus `usage`, and
  `message.refusal`, always `null`; streaming
  emits `chat.completion.chunk` SSE frames (token deltas, a final
  `finish_reason` chunk, then `[DONE]`). The first token is sent alone as
  soon as the prompt's prefill ends, before any decode round, and each
  round's tokens follow it ([how ignis serves a request](../concepts/how-ignis-serves.md)).
  `usage.prompt_tokens_details.cached_tokens`
  is the prompt the request resumed from retained state instead of
  prefilling (0 when none).
- Every other OpenAI field is accepted as inert when its value asks for what
  the server already does (`n: 1`, `store: false`, `logprobs: false`,
  `metadata`, `user`, ...) and refused
  with a 400 `unsupported_value` naming it in `param` otherwise. The full
  table is in the API reference at `/v1/docs/`; a field outside it is ignored.
- `strict: true` on a function tool (on the 27B) holds its calls
  to the tool's `parameters` as the model writes them: every call to it names
  a declared tool and carries arguments valid under its schema, in the order
  of its `properties`, and a strict schema outside OpenAI's strict subset is
  a 400 naming the tool's `parameters` in `param`
  ([Held tools](structured-output.md#held-tools-strict-true)), on every turn
  that may call it: a call `tool_choice` forces, one beside `response_format`
  and one under `parallel_tool_calls: false`, which ends the turn at the
  call's own close
  ([Beside `tool_choice`, `response_format` and `parallel_tool_calls`](structured-output.md#beside-tool_choice-response_format-and-parallel_tool_calls)).
  `false`, `null` and absent serve the tool as before, OpenAI's default here
  (the Responses API normalizes a tool sent without `strict`:
  [A tool sent without `strict`](structured-output.md#a-tool-sent-without-strict)),
  unless the operator holds every tool, which normalizes them as the
  Responses API does ([Holding every tool](structured-output.md#holding-every-tool));
  on Flash-Next `strict` is accepted and inert (GitHub #581). From 0.12.2
  Qwen4-35B-A3B holds a strict tool's calls too, in its own form, where
  0.12.1 refuses `strict: true`
  ([Held tools](structured-output.md#held-tools-strict-true)).
- Qwen4-35B-A3B takes tools in its own format, on this route and
  on the Responses API:
  - The model reads each tool with its fields in the order you sent them.
  - Results sent together are put in the order of their calls by
    `tool_call_id`. If one of them answers none of those calls, they all stay
    in the order you sent them.
  - Only the model's own tokens open and close a call, so a `<tool_call>` quoted
    in a message, a tool result or an answer is text. Text the model writes
    after its first call is not part of the answer.
  - A call's `arguments` keep the order the model wrote them in, each value of
    the type its schema declares: `75001` is text for a `string`. A value that
    is not of its type stays text, and one with no declared type is read as
    JSON when it is JSON.
