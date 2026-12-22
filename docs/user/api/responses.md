---
title: "The Responses API"
description: "POST /v1/responses and its WebSocket mode."
sidebar:
  order: 3
---

`/v1/responses` is OpenAI's Responses API on the same engine path as chat
completions (GitHub #282): the wire Codex CLI, the OpenAI SDKs'
`responses.create` / `responses.connect` and the Agents SDK speak.

- **Over HTTP**, `POST /v1/responses` answers the response object, or with
  `stream: true` the standard server-sent events (`response.created`,
  `response.output_item.added`, `response.output_text.delta`, ...,
  `response.completed`), each with a `sequence_number`. The thinking comes
  back as a `reasoning` item (`response.reasoning_text.*` when streaming),
  the answer as a `message` item, each tool call as a `function_call` item.
  The first token is sent alone, in the first `response.reasoning_text.delta`
  or `response.output_text.delta`, as soon as the prompt's prefill ends and
  before any decode round, and each round's tokens follow it
  ([how ignis serves a request](../concepts/how-ignis-serves.md)).
- **Requests** carry `input` (a string, or `message`, `function_call`,
  `function_call_output` and `reasoning` items), `instructions`, function
  `tools`, `tool_choice`, `parallel_tool_calls`, `max_output_tokens`,
  `temperature`, `top_p`, `reasoning.effort` and the ignis sampling and
  thinking extensions. A conversation renders the same prompt tokens as the
  same conversation through chat completions, so prompt reuse hits across
  both endpoints.
- **`parallel_tool_calls: false` gives at most one call per response**:
  the response ends
  at the close of its first call and completes with that one
  `function_call` item, over HTTP and over the WebSocket mode, which is what
  an agent CLI that sends `false` on every request asks for. Nothing
  generated after that close is sent or counted in `usage`, a call written
  inside the reasoning ends nothing, nor does a call block that does not
  parse (never sent: the model goes on as with `true`, and the response's
  call is the next one that parses, if it writes one), and such a response
  carries no
  `thinking_budget_forced_at`. `true` or absent serves every
  call the model writes; the response echoes the value
  ([chat completions](chat-completions.md) has the same rule).
- **What it cannot do is refused**, with OpenAI's error and a `param`, never
  ignored where ignoring it would change the answer: tools that are not
  functions, `background: true`, and an input item of another type. `store`,
  `metadata`, `prompt_cache_key`, `service_tier` and
  the like are accepted and change nothing; `include: ["reasoning.encrypted_content"]` adds the
  reasoning as the model saw it ([Chat completions](chat-completions.md)). ignis stores no response, so `previous_response_id` on
  HTTP is a `400 previous_response_not_found`.
- **`text.format` holds the answer**: `json_object` to a valid
  JSON object, `json_schema` (`name`, `schema`, `strict`, `description` flat
  beside the `type`) to your schema, over HTTP and over the WebSocket mode,
  with chat completions' guarantees, refusals (`param: text.format`) and
  limits, and the schema described to the model unless
  `ignis_describe_schema` is `false`
  ([Structured output](structured-output.md)).
- **`strict: true` on a function tool holds its calls**, on the
  27B and from 0.12.2 on Qwen4-35B-A3B: `strict` sits flat
  beside the tool's `name`, and every call to such a strict tool names a
  tool the request declares and carries `arguments` valid under its
  `parameters`, in the order you sent its `properties` in, over HTTP and over
  the WebSocket mode, with chat completions' guarantees, refusals and metrics
  ([Held tools](structured-output.md#held-tools-strict-true)). A streamed
  call arrives once complete, its arguments in one
  `response.function_call_arguments.delta`. A strict schema outside
  OpenAI's strict subset is a `400` before anything is generated, its
  `param` the tool's field where you sent it: `tools[1].parameters`, or
  `tools[1].function.parameters` for a tool in the chat shape; the WebSocket
  mode answers the same refusal as an `error` event. On Flash-Next `strict`
  is accepted and inert (GitHub #581), and echoed `false`; 0.12.1 refuses
  `strict: true` on Qwen4-35B-A3B ([Held tools](structured-output.md#held-tools-strict-true)).
- **A function tool sent without `strict` is normalized and held**,
  on the 27B and from 0.12.2 on Qwen4-35B-A3B, as OpenAI's Responses API
  does by default:
  its `parameters` are put in strict form, every
  object closed, so a call names no parameter they do not declare, and an
  optional parameter, one `required` does not list, may be left out and
  stays out of `arguments`, which are valid under the schema you sent, its
  length bounds aside (a normalized tool leaves `minLength` and `maxLength`
  out). A schema that cannot be normalized leaves the tool free, as before,
  and is never a `400` ([Held tools on the Responses API](structured-output.md#on-the-responses-api)).
  `strict: null` is the same as no `strict`, and `strict: false` serves the
  tool free, as before, so an agent CLI that sends `false` on every tool
  sees no change, unless the operator holds every tool
  ([Holding every tool](structured-output.md#holding-every-tool)). On
  Flash-Next no tool is normalized, nor on Qwen4-35B-A3B in 0.12.1.
- **The response's `tools` echo the `strict` each tool was served with**:
  a tool you sent without one (or with `null`) carries `strict: true` where
  its calls are held and `strict: false` where they are not (a schema that
  cannot be normalized, Flash-Next, `tool_choice: "none"`), beside its
  `name`, or in its `function` for a tool in the chat shape; a `strict` you
  sent is echoed as you sent it (under `--model-tool-arguments held` only
  `strict: true` is, and a tool sent `strict: false` carries the one it was
  served with), but on Flash-Next, which holds no tool's calls, every tool
  echoes `strict: false`, as on Qwen4-35B-A3B in 0.12.1.
- A length stop ends `incomplete` (`max_output_tokens`), an engine error
  `failed`; `usage` carries `input_tokens_details.cached_tokens` and
  `output_tokens_details.reasoning_tokens`. A tool call the cap cuts before it
  closes is the response's last
  `function_call` item, `status: "incomplete"`, with its name and the
  arguments written so far, a JSON prefix that does not parse; every call
  that closed stays `completed`. Streamed, it carries a closed call's four
  events, `response.output_item.added`,
  `response.function_call_arguments.delta` and `.done`, and
  `response.output_item.done`, before `response.incomplete`, and the response
  a `previous_response_id` continues holds it. A cancel or a failure drops a
  call left open ([Chat completions](chat-completions.md) has the rule).

**WebSocket mode.** `GET /v1/responses` upgrades to a WebSocket, keyed like
HTTP: `Authorization: Bearer <key>` on the upgrade, or a
`Sec-WebSocket-Protocol` entry `openai-insecure-api-key.<key>` (never echoed,
never logged). The client sends `response.create` events carrying the HTTP
body's fields; the server answers with the same events as the HTTP stream,
one per text frame. On the socket:

- **`previous_response_id`** continues from the connection's latest response
  on that stream with only the new items, so an agent loop does not re-send
  its whole history on every tool call. An id the connection does not hold is
  `previous_response_not_found`, and the client resends the full input.
- **`generate: false`** is a real prewarm: the prompt is prefilled, nothing
  is generated, and the retained state an ordinary request would publish is
  kept, so the first real turn starts from it.
- **Streams**: a `stream_id` (1–256 characters of `[A-Za-z0-9_.-]`, up to 32
  per connection) runs requests in order within a stream and concurrently
  across streams, up to 16 active per connection; events of a named stream
  carry its `stream_id`. A `previous_response_id` from another stream on a
  new `stream_id` forks a conversation.
- **A full engine queues instead of refusing**: the request gets
  `response.queued` and waits in one server-wide first-in first-out queue
  shared by every connection, where HTTP would answer `503`.
  A queued request's deadline, `--server-stream-timeout`, counts from its
  admission, not from its wait ([deadlines](deadlines.md)).
- `response.cancel` (`{type, response_id?}`, an ignis extension in the shape
  of OpenAI's Realtime API) cancels one running or queued response; closing
  the socket cancels everything it had running or queued. `response.steer` is
  `steering_not_supported`. A bad frame is an `error` event and the socket
  stays open; a connection has no time limit.
- **An idle socket is closed.** A socket with nothing running or queued on it
  and no text or binary frame from its client (a ping does not count) for
  `--server-socket-idle-close` seconds (file key `server.socket_idle_close`,
  default `300`) is closed by the server with a normal close frame (`1000`)
  whose reason says so. The client's next request opens a new socket; a
  `previous_response_id` from the old one is `previous_response_not_found`
  there, so it sends the full input. `0` never closes. The value is patchable
  live and reaches the sockets already open within a second.

The Playground's chat talks to the server over this socket, so its parallel
agents are not held to the browser's six connections per host. It opens the
socket for the turn that needs it and opens another after any close; while
its tab is hidden it closes a socket no turn is using after a minute. The open
sockets and the queued socket requests are gauges on `/metrics`.
