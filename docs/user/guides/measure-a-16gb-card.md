---
title: "Measure a 16 GB card"
description: "Run `ignis-bench small-card` against your server and post the record on issue #360: the card, the VRAM plan, what the load adapted, decode speed and time to first token. A coding agent can run the whole test for you."
sidebar:
  order: 5
---

The `rtx-16gb` profile is derived, not measured: the project has no 16 GB
card ([the profile](../concepts/profiles.md#rtx-16gb)). If you run the 27B
on an RTX 5060 Ti 16 GB, a 5070 Ti or a 5080, one command against your running
server writes a record of what it does there, and that record, posted on
[issue #360](https://github.com/gpillon/ignis/issues/360) beside the reports
already there, is how the profile gets real numbers.

The same command measures an RTX 30 or RTX 40 card (the RTX 3090, 3090 Ti and
4090 at 24 GB, or a 16 GB RTX 40 card), which the project has none of: its
record goes on [issue #643](https://github.com/gpillon/ignis/issues/643)
instead ([Send it](#send-it)).

A coding agent can run the whole test for you, the install included: it
tries the default, tries a few settings if the default is refused, and writes
the report for you to read before anything is posted
([Install with a coding agent](../start/install-with-an-agent.md#test-a-16-gb-card)).

## Run it

Start the server as you normally do, let it load the model, then:

```bash
ignis-bench small-card --endpoint http://127.0.0.1:8000 --out small-card.json
```

`ignis-bench` ships beside `ignis-server` in the release archives
([Install](../start/install.md#release-archives)) and in the container image.
With the container, run it inside, where both of the server's listeners are
(`<container>` is its name or id, `podman ps`), and keep the record from its
output:

```bash
podman exec <container> ignis-bench small-card --endpoint http://127.0.0.1:8000 > small-card.json
```

A container the runtime gave no `nvidia-smi` records the card as `null`, with
a note; the rest is measured as usual.

The record is printed on stdout and, with `--out`, written to that file too;
the progress goes to stderr. On the project's 5090 inside a 16 GB budget it
took two and a half minutes, most of it the 64K time-to-first-token cell,
which a 16 GB card's slower prefill makes longer; `--cells 8192` leaves that
cell out.

Measure the server with nothing else using it: the decode figures are one
request at a time, and another client's requests would land in them.

## What it records

- **The card**: its name and memory, and the PCIe link it served at beside the
  most the card and the slot allow, from `nvidia-smi` (read right after the
  decode requests, since an idle link slows down).
- **The load**: the server's version, the model and the profile, the VRAM plan
  line by line with its budget and the KV pool's pages (from the metrics
  listener), the configuration values that shape the load and where each came
  from (default, profile, file, env or flag).
- **What the load adapted**: the context and the decode lanes it runs at beside
  the ones configured, and every step it took to fit the card
  (`adaptation.adapted`, empty when it took none) — the 27B under `rtx-16gb`
  in a 13 GiB budget (16 GiB less 3 GiB of desktop, set by hand on an RTX 5090
  to imitate a 16 GB card) took
  `max_context 262144 -> 65536 (adapt_context_step 65536, adapt_spare_tokens
  65536)` ([when a profile does not fit](../concepts/profiles.md#when-a-profile-does-not-fit)).
- **Decode speed**, in three cells of requests sent one at a time. Each cell
  has every request's tokens, time to first token and rate (the tokens after
  the first over the time after the first), the median and pooled rate, and
  how many draft tokens DFlash2 got accepted across it (its `speculative`);
  `decode.speculative` is the three cells' sum (a 0.9 release's `ignis-bench`
  has no `decode.long`).
  - `decode.long`, **long replies**: four coding requests for a complete
    piece of code (a module with its tests, a small program), thinking off,
    each ending on its own after several hundred tokens, with 1,024 as a cap
    against a reply that runs away. **This is the rate to quote**: the speed
    the card holds while it writes an answer. A reply that ends under 256
    tokens stays in the cell and adds a note naming its prompt.
  - `decode.coding`, **short replies**: the four coding prompts of the canary
    suite, thinking off, 256 tokens at most. Most end within a few dozen
    tokens, in a handful of speculative rounds, so their rate is mostly the
    fixed cost of a request: it says how quickly a short answer comes back.
  - `decode.agent`: three synthetic agent turns (a system prompt, tool calls
    and their results, a coding request), 256 tokens at most. They think,
    because a tool call reaches the client whole and only the reasoning
    before it streams token by token. An agent turn that is still reasoning
    at 256 tokens makes the server log `generation produced reasoning but no
    content`, which is expected here.
- **Time to first token** at 8,192 and 65,536 prompt tokens, three cold samples
  each after a warm-up. A cell longer than the context the load runs is not
  measured: the record says so and names the largest cell that fits, which
  `--cells` asks for. A sample that is not provably cold (the server served
  part of it from its cache, counted its prompt differently, or failed it) is
  void: the cell's `void_samples` counts it, `all_cold` is false, and
  `median_ttft_ms` is the median of the cold samples alone.
- **The expert cache** (Flash-Next only): each decode cell and each
  time-to-first-token cell has an `expert` block, the change in
  [Flash-Next's expert cache counters](../reference/metrics.md) across that
  cell: `hits` and `misses` summed over the K classes, `hit_rate` (hits over
  hits and misses, `null` when the cell selected no expert), `bytes_moved`
  from the host and `stall_seconds`, the time the expert kernels waited on
  their misses. A decode cell reads the `decode` phase's counters and a
  time-to-first-token cell the `prefill` phase's, each cell's block naming
  its `phase`; a time-to-first-token cell's block counts its warm-up request
  too. It is `null` on the 27B, which has no expert cache, and when the
  metrics listener could not be read. The block says how much of a Flash-Next
  card's speed went to copying experts in from host memory. Its `levers`
  entry says what the cache's rebalancing and lending did in the cell:
  `transfers` (extents moved between K classes), `lends`, `hand_backs`,
  `hand_back_evictions` and `hand_back_relocated_bytes`, each the change
  across the cell, then `lent_bytes` and `slots_capacity` (the slots per K
  class) as they stood at its end. `levers` is `null` on a server that
  exports none of those series (a build from before the levers). The
  settings that drive them, the `vram.expert_*` fields, are among the
  record's configuration values, each with where it came from.
- **Notes**: every piece it could not read, and why.

`--metrics` points at the metrics listener when it is not where the server's
`server.metrics_bind` says (the endpoint's host on that port); `--metrics off`
skips it, and the plan lines, the `speculative` counters and the `expert`
blocks are then `null`.
`--samples` changes the time-to-first-token cells' sample count, and
`--decode-tokens` the short replies' and agent turns' cap; the long replies
keep theirs. A piece it cannot read is `null`, never a failed run.

## What it never records

No API key, no path, no address but the endpoint's, written without any
`user:password@`. The configuration is a fixed list of fields, never the whole
document. The preset sends no key either: a server started with
`--server-api-key` answers it `401`, and the record then says nothing was
measured. Run it against a server without a key.

## Send it

Comment on [issue #360](https://github.com/gpillon/ignis/issues/360), the one
that collects the 16 GB reports, starting with your card's name, and paste the
whole file in a fenced block. A record of a Flash-Next load goes on
[issue #526](https://github.com/gpillon/ignis/issues/526) instead, which
collects those, with its `expert` blocks. An RTX 30 or RTX 40 card's record goes on
[issue #643](https://github.com/gpillon/ignis/issues/643), with the start's
`prefill routes` line and any `WARN` or `ERROR` line, each path replaced by
`<dir>`:

````markdown
```json
{
  "schema": "ignis-small-card/1",
  ...
}
```
````

Say anything the record cannot know: what else holds the card (a desktop, a
second application), the operating system, and any flag you started the server
with that you would like looked at.
