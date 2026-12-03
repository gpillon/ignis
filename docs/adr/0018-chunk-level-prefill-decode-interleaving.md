---
status: accepted
---

# Prefill and decode interleave at chunk granularity, driven by the Rust scheduler

Prefill and decode take turns on the one model stream at chunk granularity: the Rust scheduler hands the leaf one
chunk-wide span per call, and one `advance()` runs at most one prefill call and one decode round. Nothing runs
concurrently on the GPU. A prefill call over a whole span stopped every decoding lane for its length, about 3.8 s
for a 32K prompt against about 0.1 s for a 1,024-token chunk, and a loop built around "a prefill call runs to
completion" could later be undone only by rewriting the scheduler.

- **No callback from the leaf into Rust**: scheduling stays above the step boundary (ADR 0009).
- **One request at a time holds multi-chunk prefill progress**, and the others queue: a paused prefill holds its
  KV pages, GDN slot and conv taps, and several would multiply that VRAM for fairness, never throughput.
- **The exception: a short prompt may overtake the holder** at its chunk boundary, and the holder resumes at its
  offset. An overtaker holds progress only across its own back-to-back calls and enters only where room is free,
  so the VRAM argument stands; without it a short turn waits a long prompt's whole prefill. `model.overtake_share`
  bounds what overtakes take from the holder; the rules: the configuration guide's
  [overtakes](../user/configuration/context-and-speculation.md#overtakes).
- **`Prefilling` is a durable state carrying prefill progress**; resuming is scheduling the next chunk. **Cancel is
  abort, not suspend.**
- **A completed chunk boundary is a GDN resumable boundary** and a snapshot point for the sequence state. A
  lane-less `Prefilling` request is an eviction candidate there (ADR 0023).
- **A load plans two chunk widths**, the prefill chunk while a lane is decode-ready and the solo width while none
  is. The scratch is reserved once, at load, for the wider: serving narrows, never widens (ADR 0030). The solo
  width's default follows the card class (ADR 0063).
- **The decode share paces a prompt's chunks** (`model.decode_share`), so the lanes keep their part of the time
  while a prompt prefills. A share of 0 is one decode round per chunk, which left Flash-Next's other lanes at about
  1 tok/s, its chunk taking seconds. The default keeps the lanes fluent for a reader while a long prompt's time to
  first token under load grows by about a third instead of doubling.
- **The prefill phase hands its events over mid-tick**, so a prompt's first token waits for the prefill alone.

The scheduler's rules are in the opening comment of `crates/core/src/concrete.rs`, the overtake's in
`crates/core/src/concrete/overtake.rs`.

## Considered Options

- **Serialize prefill and decode**, rejected for the loop shape it freezes.
- **True overlap on separate streams**: the largest win, not built for its risk: SM
  contention has no partitioning story, the workspace arena has one writer, and it conflicts with capturing decode
  CUDA graphs.
- **Decode rounds per chunk as the dial.** The p95 inter-token latency does not move until 20 rounds per chunk, a
  240% inflation of the time to first token.
- **A pass for one workload** (#740), a `read` call's follow-up. The
  overtake reads the cost from the cache, so any short prompt qualifies.
- **A 2,048-token chunk for Flash-Next.** It halves the longest gap but leaves the lanes at about 1 tok/s and costs
  about 28 s of time to first token on a 34K prompt
  ([finding](../findings/2026-10-07-flash-next-prefill-chunk-and-decode-share.md)).

## Consequences

- The longest gap a decoding lane sees under a prefill is one chunk plus a decode round; only the chunk width
  moves it.
- A prompt's logits can differ in the last bits with whether lanes were decoding; the quality gates use KLD.
- Only a prompt's last chunk leaves it a pending token, so nothing decodes mid-prefill.
- The decode CUDA graphs' staging buffers are a reservation apart from the prefill scratch, which a chunk would
  otherwise clobber between two replays.
