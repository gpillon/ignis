---
title: "Telemetry and metrics"
description: "Logs, OpenTelemetry traces and the Prometheus metrics listener."
sidebar:
  order: 10
---

Everything goes through one structured log on stdout, in the format
`IGNIS_LOG_FORMAT` picks (pretty on a terminal, JSON otherwise);
`IGNIS_LOG_LEVEL` sets the level.

- The request lifecycle is the `ignis.request.*` events (`admitted` / `ttft` /
  `done`), with the request id doubling as the OTel trace id
  ([ADR 0012](../../adr/0012-request-id-as-trace-id.md)). A cancelled request
  ends with `cancelled` instead of `done`: its `cause` is `timeout` (past its
  deadline, `--server-request-timeout` or `--server-stream-timeout`, whatever
  it was answered), `consumer` (its client hung up, its queued
  response was cancelled, or a loop-guard rewind replaced it) or `shutdown`
  (a model switch stopped it), beside how long it ran, whether it had a lane
  and the tokens it generated.
- The `ttft` line's `duration_ms` runs from the submission to the first
  token, and `after_prefill_ms` from the prefill chunk that completed the
  prompt to that token: what the first token waited for once the prompt
  was read. The first token leaves at the end of the prefill, before the
  request is dealt a decode lane, so `ttft` comes before `admitted` and
  names a `lane` only when one was dealt first. A request that ends on its
  first token (`max_tokens: 1`, an end-of-sequence token, a stop sequence
  the token completes) never takes a lane and logs no `admitted` line: its
  `done` line names no `lane` and carries the prefill fields instead, `prompt_tokens`,
  `prefill_chunks_consumed`, `prefill_chunks_solo` and `prefilled_tokens`,
  as does a decision's.
- A request with images says what they cost on the line it ends with,
  `done` or `cancelled`: `media.items`, `media.vision_tokens` (after any
  downscale to `--vision-max-tokens`) and `media.natural_vision_tokens`,
  `media.bytes`, `media.preprocess_seconds`, `media.encode_seconds` (the
  vision tower), `media.cache_hits` and `media.cache_misses`. A question
  past its deadline, or let go when its client left, reports there the
  encode it paid for before the cancel. A request that takes a decode lane
  reports the same numbers on `admitted` too, where they explain a slow
  first token, so a sum over requests reads `done` and `cancelled` only:
  each request's media are on exactly one of them, and the `done` a
  request logs after its `cancelled`, when it finished as the cancel
  landed, carries none. A decision answered by its prefill (`noul`,
  `choice`, `score`, and a `point` or `box` read from the heads) never
  takes a lane, so it has no `admitted` line. A text request carries none
  of them, and neither does a decide question the engine never ran, which
  logs no `ignis.request.*` line at all: one answered `engine_full` when
  its fan-out found no room, or one answered without the model, such as a
  head question whose image is not a grid the heads can read. It never
  reached the vision tower, and what preparing its image cost is on no
  line.
- The scheduler counters are the DEBUG event `ignis.scheduler.interval`, emitted
  whenever `waiting`, `running` or `kv_evictions` change
  ([ADR 0025](../../adr/0025-scheduler-interval-as-a-log-event.md)):

```text
2026-09-13T10:00:00.000Z DEBUG ignis.scheduler.interval - scheduler counters changed {tick=123, waiting=2, running=3, kv_evictions=1}
```

- The VRAM layout decided at load is the `ignis.runtime.vram_plan` event.

A request id names one request for the life of the process: a switch, a reload
and the load after an idle unload go on counting from the same number.

Writing a line never waits on the disk or the pipe behind stdout. A call site
hands its event to a queue, and a background thread is the only thing that ever
performs the real write: INFO, WARN and ERROR go through a bounded priority
channel that blocks briefly rather than drop, so an ERROR never silently
vanishes, while DEBUG and TRACE go through a bounded ring buffer that drops its
oldest entry on overflow rather than ever blocking. At shutdown the flush waits,
up to a fixed budget, only on the priority channel, since a pending DEBUG or
TRACE line is what that channel already permits losing. An attribute whose key
contains a sensitive whole word (`password`, `secret`, `token`,
`authorization`, `bearer`, `cookie`, `credential`) or word pair (`api_key`,
`private_key`) is logged as `[REDACTED]` by construction, not by call-site
discretion; a key that counts tokens, such as `token_capacity`, is not one.

With metrics on (the default; `--server-metrics false` turns them off), the Prometheus exposition covers the request lifecycle and
rejections, KV pool pages and evictions, the KV-RAM arena, retained slots and
what reuse held or gave up, the VRAM plan, decoded tokens, forced thinking
closes, and decision counters with the answer-mass histogram ([ADR 0017](../../adr/0017-prometheus-metrics.md)).

From 0.11.0, a Flash-Next load also times where a decoded token's wall time
goes on the host, around the graphs the card runs. Every decode round that
replays its captured graphs (every round but a constrained one) adds to
`ignis_decode_round_host_seconds{round=...,phase=...}`, one histogram per
kind of round and step of the round. `round="plain"` is a round of one token
a lane (speculation off); `round="verify"` is a speculative round
([the MTP head](../configuration/flash-next-mtp.md)), which runs a pass over the
lane's drafts, cuts the run the card accepted, then commits it. Both have
`prepare`, `staging`, `launch` (a verify round's pass), `wait` (the launch's
return to the drawn token on the host; a verify round's to its pass's
verdict), `commit`, `finish`, and `between`, the time from one round back to
the next (the engine's loop and the streaming), counted only when nothing
else, such as a prefill, ran in between. A verify round adds `cut` (the runs
cut at their stop tokens and the commit's inputs sent), `commit_launch` and
`commit_wait` (to the next round's drafts on the host). The n-gram rows'
reads (`ngram_hash`, `ngram_file_wait` for the reads the RAM cache missed,
`ngram_copy`) run after the launch, while the card runs the round's first
layer ([the rows of a decode round](../configuration/ngram-cache.md#the-rows-of-a-decode-round)),
and `wait` counts only the time the host waits beside them; every phase is a
host time, so they add up to the wall time per token.
`ignis_decode_round_device_seconds{round=...,span=...}` reads the card's side
off timing events: a plain round's `span="graph"` is its graph's own run, so
`wait` plus the n-gram phases less it is the host's and the driver's
latency; a verify round's `pass` and `commit` are its two graphs, and its
`cut` is the card's idle time between them while the host cut the runs.
`span="gap"` is the card's idle time from one round's graphs to the next
one's, timed when `between` is. `ignis_decode_round_tokens_total{round=...}`
counts the tokens the rounds committed (a lane of a verify round commits from
one token to its drafts plus one), and `ignis_decode_round_lanes_total` the lanes they
served: a phase's `_sum` divided by the tokens is that phase's seconds per
token. A constrained round (a permitted set) is not timed. The full list is
in [Metrics](../reference/metrics.md).

The Playground's **Monitor** tab scrapes the same exposition. It scrapes every 2-5 s while the tab is visible and stops while the tab is hidden (so a tab left open does not keep a scale-to-zero deployment awake), scraping again when the tab shows.
