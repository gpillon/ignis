---
title: "Monitor"
description: "The Monitor: the server's own metrics, scraped by the browser and drawn live, from the verdict in words to the VRAM plan."
sidebar:
  order: 9
---

The **Monitor** is a live dashboard over the server's Prometheus metrics. The
browser scrapes `GET /ui/metrics` (the Playground's copy of the exposition,
behind the same API key as `/v1`) every 2, 3 or 5 seconds, keeps up to fifteen
minutes of history in memory, and draws it: no Prometheus or Grafana needed.
Every ratio on it is computed in the browser from two series the page shows.
The tab appears only while the server serves metrics (`server.metrics`, on by
default).

![The Monitor after a minute and a half of agent-like traffic](../images/playground/monitor.png)

<div class="ignis-video ignis-tour not-content">
  <iframe src="https://www.youtube-nocookie.com/embed/p_eNE9uRbyk" title="The ignis Monitor: a verdict in words, the VRAM plan and the work it skipped" loading="lazy" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

Panel tour 4 on YouTube: [The ignis Monitor: a verdict in words, the VRAM plan and the work it skipped](https://www.youtube.com/watch?v=p_eNE9uRbyk).

## The controls

The bar under the header shows whether the board is **Live** (or `Paused`,
`Offline`, `Locked` without the key, `Late` when scrapes stop answering), the
server's version, and how old the last scrape is. **Window** (1, 5 or 15
minutes) sets how much history the charts show and what the "last" figures
sum over; **Every** sets the scrape interval; **Pause** stops scraping. A
hidden browser tab does not scrape, so an idle page sends no traffic to a
server that scales to zero. Charts read back with the pointer, or with the
arrow keys once focused.

## What it shows, top to bottom

| Panel | What it answers | From |
|---|---|---|
| **Server health** | A verdict in words, `Idle`, `Healthy`, `Busy` or `Saturated`, with the reason: requests turned away, waiting for a lane, slow first tokens, evictions | rejections, scheduler state, evictions, TTFT |
| **Generated tokens** | The server's token rate now, over the window, per request and since start | `ignis_decoded_tokens_total` |
| **Right now** | Running and waiting requests, their peaks, TTFT and duration p95, accepted and rejected per minute | `ignis_scheduler_requests` |
| **Accepted, Completed, Cancelled, Rejected** | Counters with their rate; rejections by reason: engine full, unknown model, oversized | `ignis_requests_*_total` |
| **Scheduler load**, **Request flow** | Running and waiting over time; requests per minute in and out, and how many cancels were loop-guard rewinds | |
| **Time to first token**, **Request duration** | p50, p95, p99 and the mean over the window, the histogram and the trend | `ignis_request_ttft_seconds`, `ignis_request_duration_seconds` |
| **VRAM plan** | What the load reserved, line by line, inside its budget, and what was left for the KV pool | `ignis_vram_reserved_bytes`, `ignis_vram_budget_bytes` |
| **In use now** | KV pool pages, the KV-RAM arena, KV-disk and retained slots, each against its bound | pool, arena and slot gauges |
| **Retained state** | Tokens reused, hits, misses, spills, discards and restores, per tier and kind | `ignis_retained_*` |
| **Speculation** | From 0.11.3 the drafter the loaded model runs (DFlash2 or its MTP head), then acceptance, tokens per verify round, the share of verify rounds run at the extended shape and the share run in mixed rounds, each counted on each request's rounds (one mixed round of four requests counts four), when the server prints them, how often each draft position is kept, for as many positions as the load drafts (7, or up to 15 on a DFlash2 load of the 27B) | `ignis_speculative_*` |
| **Speed options** | From 0.11.3, on a text model's load: the speed options' switch, how many of the options the model takes are on, and each by its field, on or off, the value it runs and what set it (the switch, its default, the card, the profile, the config file, an env var, a flag or a live change) ([speed options](../configuration/speed-options.md)) | `ignis_speed_options_switch`, `ignis_speed_option_info` |
| **Reasoning** | Turns the loop guard saw loop, tokens taken back, closes the thinking budget forced | `ignis_loop_guard_*`, `ignis_thinking_forced_closes_total` |
| **Structured output** | Requests held to a grammar (an answer under `response_format`, or a held tool's calls), the sampled tokens it rejected, the repairs, and the median and p95 time of a repair | `ignis_structured_*` |
| **Tool calls** | The tool calls the model wrote, checked against their tools' parameters: valid, invalid, dropped (a block that did not parse), the share that failed, the invalid ones by kind, strict tools outside OpenAI's strict subset, string values the parser split at a tag inside them, dropping text after it, and the calls with a key the switch at `held` would close: a parameter an open object does not declare | `ignis_tool_*` |
| **Image jobs** | Jobs, pictures made, their duration and the time in each phase | `ignis_image_*` |
| **Transcriptions** | Transcriptions that ended and how, the audio they covered, the median wait from commit, sessions open and the queue | `ignis_speech_*` |
| **Expert residency** | Flash-Next's expert cache: hit rates, copies from host RAM, stalls; then, from 0.11.3, the levers: the bytes lent now from the prefill staging ring, the lends and hand-backs and the extents rebalancing moved in the window, and per K class the slots in use against the live capacity, which moves with rebalancing and lending and counts the lent slots; the note under the table gives the bytes the hand-backs copied on the card in the window. A load whose levers move nothing (a cache that holds every expert, or both levers off) shows zeros; a server from before 0.11.3, which exports none of these, shows a dash and the note says nothing of them. From 0.11.3 a cache that holds every expert, Qwen4-35B-A3B's on a 32 GB card among them, looks nothing up while it serves, so it counts no hits and its hit rates show a dash | `ignis_expert_*` |
| **Prefix reuse** | Prompt tokens skipped through a sibling's prefix | `ignis_prefix_reused_tokens_total` |
| **Evictions** | What left each tier, VRAM, RAM and disk, and whether the work survived | eviction and spill counters |
| **Scraper** | This browser's own polling: interval, round trip, history, restarts seen | |
| **All series** | Every sample of the last scrape as a table, and the raw exposition | |

Panels appear when their series do: Speculation after the first verify round, Speed options once a text model has loaded,
Reasoning once the loop guard has watched a request, Structured output once a request held to a grammar ended, Tool calls once the
model wrote a call (or a strict tool came outside the strict subset), Image jobs after the
image model ran one, Transcriptions after the speech model was first asked, Expert residency on a Flash-Next load. Every metric, with
when it appears: [metrics](../reference/metrics.md).

## The VRAM plan

The plan panel is the server's load-time plan drawn as a bar: weights,
workspace, lane state, the verify and drafter rounds, the decode graph, the
CUDA context, and the KV pool that takes the rest, with its pages and tokens.
It is the same plan the `ignis.runtime.vram_plan` log line prints at load,
and why it is decided up front is in
[Every byte planned at load](../why-ignis/every-byte-planned.md).

![The VRAM plan of a 27B load on an RTX 5090](../images/playground/monitor-vram.png)

## In the chat

While the chat is open, a chip in the header shows how many requests are
running and the server's token rate from the same scrape; it opens the
Monitor.

## Read more

- [Telemetry](../guides/telemetry.md): the same metrics in Prometheus, and the logs.
- [Metrics](../reference/metrics.md): every series, generated from the code.
