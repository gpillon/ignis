# Qwen4-35B-A3B's and Flash-Next's prompt chunk as one captured graph

- Kind: experiment
- Status: corrected
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: the Flash-Next program's prefill (`kernel/src/flash_next/prefill_graph.h`,
  `program.cu`), Qwen4-35B-A3B and Flash-Next, RTX 5090
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/878, https://github.com/gpillon/ignis/issues/866,
  https://github.com/gpillon/ignis/issues/811
- Superseded by: none
- Corrected by: [DFlash2 loads run them too](2026-12-16-qwen4-35b-a3bs-nvfp4-file-drafting-with-dflash2-the-prompt-as-graphs-a-solo-chunk-of-8-192-and-faster-experts.md)
- Summary: On the RTX 5090 a 2,048-token prompt chunk run as one captured graph is the eager chunk bit for bit on Qwen4-35B-A3B and Flash-Next, two execs per load, at most 16 MiB; from #974 a DFlash2 load runs them too, below its drafter's floor

## Question

A prompt chunk of the Flash-Next program launches every layer's kernels from
the host, one at a time. Captured once per chunk into a CUDA graph and
launched as one, does the chunk give the same bits, what does the capture cost
against what it saves, and how much device memory do the graphs' execs take?

## Evidence

`crates/core/tests/flash_next_prefill_graphs_gpu.rs`, run once on the RTX 5090
under the GPU lock (`make gpu-run CMD='bash .scratch/866/gtest.sh
<test exe> a_graphed_chunk_prefills_as_an_eager_one'`): the real artifacts at
the served chunk of 2,048 tokens, two prompts of 3 and 2 full chunks and a
ragged one, eager and graphed, the graphed spans of the two sequences
alternating chunk by chunk, one span of several chunks, and spans after a
restored snapshot. Each leg's printed line:

| Load | Execs instantiated (mean) | Updated (mean) | Capture (mean) | Execs' bytes, peak | Later chunk's span, eager | Graphed |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B, every expert on the card (14 GiB cache) | 2 (10.9 ms) | 8 (1.36 ms) | 4.30 ms | 16 MiB | 468.0 ms | 459.2 ms (-1.9%) |
| Qwen4-35B-A3B, 6 GiB cache (experts staged through the prompt) | 2 (6.8 ms) | 8 (1.08 ms) | 2.97 ms | 0 MiB | 630.1 ms | 595.3 ms (-5.5%) |
| Flash-Next | 2 (7.4 ms) | 8 (2.34 ms) | 4.83 ms | 4 MiB | 1,539.9 ms | 1,422.2 ms (-7.6%) |

Every span's last logits and every sequence's state after its last span were
equal, byte for byte, graphed and eager, on all three loads; ten chunks ran as
graphs on each, every ragged chunk eagerly, and no graph failed. The times are
the median of the three later full chunks' spans (the test process, not the
server's), and the execs' bytes are `cudaMemGetInfo` before and after each
instantiation, in the driver's 2 MiB pages.

## Finding

Observed:

- A graphed chunk is the eager chunk bit for bit: the same kernels on the same
  arguments, the late n-gram rows taken before the capture, the residency's
  steps captured with the rest.
- Two execs serve every chunk: a prompt's first chunk (dense attention) and
  its later ones (sparse) differ in node count, every later chunk of a shape
  updates its exec in place (1.1 to 2.3 ms) rather than instantiating one
  (6.8 to 10.9 ms).
- The capture and the update cost 4 to 7 ms a chunk, and the chunk's span
  read 9, 35 and 118 ms shorter graphed. That is a median of three spans in a
  test process, outside a quiet window, with other builds on the host: it
  does not establish a speed-up, which the served pair measures.
- The execs took at most 16 MiB (8 MiB each); the same graphs read 0 MiB on
  another load, so the reading depends on what the driver already holds.

Inferred, not measured: the saving grows with the host's work per launch,
which is larger where the residency stages experts and on Flash-Next's deeper
stack; a served chunk, whose span also carries the server's own work, saves
the same milliseconds out of a larger whole.

The test's first run failed on one comparison: the state of the prompt whose
eager twin ran on pages another sequence had just released, all its logits
equal. Inferred from that run and from the code, not printed by it: a snapshot
carries its last KV page whole, and the indexer's block keys of a page past
the sequence's frontier are whatever the page's previous occupant wrote there
(`ignis_seq_alloc` zeroes the KV planes and the indexer's per-slot tail, not
the indexer's per-page keys in `indexer_state`), so a twin on other pages
differs there. The prompts are now whole pages long, and with them every
state compared equal.

## Implications

- The plan's `prefill_graphs` line holds 12 MiB an exec, 24 MiB, half again
  the largest reading.
- A chunk with media, a rope delta, or rows a DFlash2 drafter's window keeps
  runs eagerly. The Flash-Next leaf passes no drafter floor, so on a DFlash2
  load every chunk of a prompt sent a chunk at a time is tapped and runs
  eagerly, while its plan still holds the line; the default drafter, the MTP
  head, runs after the forward and leaves every full chunk graphed.
  **Corrected 2026-12-16** by [#974's finding](2026-12-16-qwen4-35b-a3bs-nvfp4-file-drafting-with-dflash2-the-prompt-as-graphs-a-solo-chunk-of-8-192-and-faster-experts.md): the leaf passes the
  drafter floor, and a DFlash2 load runs the full chunks wholly below it as
  graphs, 119 to 123 of a 254,053-token prompt's 126.
- A graph that fails runs its chunk eagerly and turns the load's graphs off
  (`ignis.runtime.prefill_graphs_off`); no test makes one fail, and the
  forward's host side then runs twice for that chunk.

## Limits and unknowns

- Served: measured by the coordinator's pair (#811's `ignis-bench
  qwen4-compare`), not here. The table's times were taken outside a quiet
  window, three spans a median.
- Not run with the MTP head or DFlash2 loaded, nor with images; the code keeps
  those paths' forward unchanged.
- Whether a snapshot's stale indexer keys past the frontier matter beyond
  byte comparisons (they are never read, being past the frontier) was not
  examined.

## Follow-ups

- The stale indexer keys in a snapshot's last page: for the coordinator, outside #878.
