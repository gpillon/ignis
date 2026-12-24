# Qwen4-35B-A3B's prompt graphs chosen by their node count, the same way at every start

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: the budget of the prompt chunk graphs' execs (`kernel/src/flash_next/graph_budget.h`,
  `prefill_graph.cu`), Qwen4-35B-A3B, RTX 5090
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/1024, https://github.com/gpillon/ignis/issues/951,
  https://github.com/gpillon/ignis/issues/979,
  [the chunk as one captured graph](2026-12-07-qwen4-35b-a3bs-prompt-chunk-as-one-captured-graph.md)
- Superseded by: none
- Summary: RTX 5090, 8,192-token prompts: a budget summing the card's free memory, which other programs move, ran one more chunk eagerly on most starts; planned by an exec's node count, 18 of 18 starts (trellis, NVFP4) run the fast pattern.

## Question

An 8,192-token prompt of Qwen4-35B-A3B is read in five chunks, the last one a
single short one that runs eagerly. On about 70% of the server's starts one
more chunk of every prompt after the first ran eagerly too, about 10 ms of
first token, on the same build, file and profile: 32 starts read for GitHub
#1020, first token about 0.363 s on the faster pattern and 0.373 s on the
slower. What decides the pattern, and can the budget decide it the same way
at every start?

## Evidence

The raw logs of every start below are in the build worktree's
`.scratch/1024/` (`diag*/` before the change, on a build that printed each
reading, `judged-trellis/`, `judged-nvfp4/`; `server.err` and `server.log` a
start, `rows.json` a leg). A leg is `leg.py <server> <artifact> <out> <starts>
5`, which starts the server on the `rtx5090` profile (262,144 tokens of
context, `hq-e8-2b`, chunks of 2,048 tokens alone and not, 8 lanes, MTP at 7
drafts), sends the prompts and reads the counters and the process's memory.

### The rule the judged runs are held to, written before them

- The measure is a start's pattern, not a time: over five 8,192-token prompts
  asked one at a time, the chunks run as graphs and the chunks run eagerly, by
  `ignis_prefill_chunks_total` read before and after.
- The bar: the same pattern on 12 of 12 starts on the trellis file, and on 6 of
  6 on the NVFP4 file; and that pattern the faster one, one eager chunk a
  prompt (20 graphed, 5 eager).
- The process's dedicated memory at the end of a start (Windows' own counter)
  is no higher than the most the starts before the change read.
- First-token times are reported beside the two above, and judge nothing: other
  agents' builds ran beside these legs.

### What an instantiation takes

Before the change, five starts on the trellis file and one on the NVFP4 file,
with each instantiation read two ways: the card's free memory around it, which
the budget summed, and the server process's own usage (Windows' video memory
query, `CurrentUsage`), which another process cannot move. Same prompts as the
judged runs.

| Start | Execs of 1,217 and 1,247 nodes: free memory lost | The process's own | Later readings that moved with no byte of the process's | Graphed / eager |
|---|---|---|---|---|
| trellis 1 | 4.0, 6.0 MiB | 4, 6 MiB | -13.6 | 20 / 5 |
| trellis 2 | 4.0, 62.3 | 4, 6 | +13.6 | 16 / 9 |
| trellis 3 | 17.6, 0 | 4, 0 | none | 15 / 10 |
| trellis 4 | 4.0, -50.3 | 4, 6 | +56.3, at the fourth prompt | 19 / 6 |
| trellis 5 | 4.0, 57.3 | 4, 6 | +46.1, +13.6 | 16 / 9 |

What the budget made of them, by the same logs, from the prompt that first
found no room: its sum of the drops, its estimate of the second chunk's exec
and the first chunk's beside it, against the line of 24 MiB:

| Start | Sum | Estimate | Beside |
|---|---|---|---|
| trellis 1 | 10.0 MiB, found room every time | | |
| trellis 2 | 66.3 MiB | 34 MiB | 34 MiB |
| trellis 3 | 17.6 | 20 | 18 |
| trellis 4 | 60.3 | 32 | 30 |
| trellis 5 | 61.2 | 32 | 32 |

The process's own bytes, the first exec's and then the second's beside it, one
start each at the solo widths a wider profile takes; every exec after them
took nothing, the driver's memory holding it:

| File, chunk | Nodes | Took | Planned (below) |
|---|---|---|---|
| trellis, 2,048 tokens | 1,217 + 1,247 | 4 + 6 MiB | 6 + 6 MiB |
| trellis, 4,096 | 1,777 + 1,767 | 4 + 6 | 6 + 6 |
| trellis, 8,192 | 2,847 + 2,897 | 8 + 6 | 8 + 8 |
| trellis, 12,288 | 4,007 + 3,997 | 10 + 10 | 10 + 10 |
| trellis, 16,384 | 5,107 alone | 12 | 12 |
| NVFP4, 2,048 | 1,477 + 1,507 | 4 + 6 | 6 + 6 |
| NVFP4, 16,384 | 5,367 alone | 14 | 14 |

An exec is planned at its nodes times 2,000 bytes
(`vram.prefill_graph_node_bytes`) and a margin of one 2 MiB page
(`vram.prefill_graph_margin_bytes`), in whole pages: no row above is planned at
less than it took, and every pair measured stays within the 24 MiB line. How
much more it is planned at than it took:

- 2 MiB for the pair at 2,048 and 4,096 tokens, on both files, and at 8,192;
- **nothing** for the first exec at 8,192 tokens (8 and 8), for the pair at
  12,288 (20 and 20) and for the one at 16,384 (12 and 12 on the trellis file,
  14 and 14 on the NVFP4 file).

From 1,217 nodes to 5,367 the readings rise by about 2,500 bytes a node, more
than the 2,000 planned, so if they go on so, an exec of more nodes than these
is planned at less than it takes. The pair at 16,384 tokens (5,107 and 5,337 nodes) is planned
at 12 and 14 MiB, past the line: one is kept at a time, as before the change
(six chunks of ten graphed on two 65,536-token prompts, before and after, the
process 12 MiB up over its load both times).

### The judged runs

Each start: two short requests, the five prompts one at a time, then four at
once; the counters over the five.

| File | Starts | Graphed / eager, every start | Execs launched as readied ahead | First token, median of the starts' medians (their range) | Process's memory, end over load |
|---|---|---|---|---|---|
| trellis | 12 | 20 / 5 | 10 | 0.499 s (0.462-0.556) | +10 MiB, every start |
| NVFP4 | 6 | 20 / 5 | 10 | 0.370 s (0.352-0.407) | +10 MiB, every start |

- Pattern: met, 12 of 12 and 6 of 6, the faster one each time.
- Memory, as the bar was written: not met. The trellis starts ended at 28,341
  to 28,445 MiB, the ones before the change at 27,611 to 27,635. The bar left
  out that the plan sizes the KV pool by the memory free at the start. The plan
  logs explain the difference: from the first start before the change to the
  first after it the budget is 827 MiB larger and the KV pool as much, the
  graphs' line 24 MiB in both. The end of a start was not read beside the old
  build's on the same free memory. The graphs' own share did not grow: 10
  MiB over the load at every judged start, and 10 at four of the five starts
  before the change (4 at the one that never held two execs).
- First token: 0.363 s and 0.373 s were read with the whole n-gram table in
  RAM; host RAM was short here, and every start held a tenth of it (1.2 GB) and
  read the rest from disk. The five starts before the change, under the same
  limit and beside heavier builds, read 0.635 to 0.794 s. No time here says
  what the change is worth; the diagnosis's two values do.

The captured chunks' bits against the eager ones
(`flash_next_prefill_graphs_gpu.rs`, both Qwen4-35B-A3B tests) passed on the
changed build, once, and again with the margin a field.

The second run read what the test's process took for its execs, by Windows'
counter, beside their plan. The DFlash2 load, the process's first, took 10 MiB
for execs planned at 12 at most (chunks of 2,048 tokens). The load after it, whose
spans reach 16,384 tokens and whose execs were planned at 24 MiB, the whole
line, grew the process by 0: the driver made them out of what the first load
gave back, so that reading says nothing of their size. The test now makes that
load the process's first and holds the reading to the line; it has not run so.

## Finding

Observed:

- The execs of one build, file and profile take the same memory at every
  start. What moved the budget's sum was the rest of the machine: the card's
  free memory jumped by 13.6 and by about 56 MiB, up and down, while the
  server's process took nothing.
- The sum only grew, so one such jump during an instantiation stayed for the
  rest of the load: on four of the five starts it passed the 24 MiB line or
  raised the estimates until the exec of a prompt's second chunk found no room
  beside the first chunk's, and the chunk ran eagerly.
- Planned by node counts, every judged start made the same choices.

Inferred:

- The rest of the machine was other programs: the readings say the memory was
  not the server's, not whose it was.
- An exec that takes more than it is planned at is no fault. While the card
  has the memory it runs, on memory the plan left free (the headroom, none
  under a budget set by hand). When the card has not, its instantiation fails:
  one readied ahead leaves its chunk to its call (`PrefillGraphs::ready_ahead`,
  `prefill_graph.cu`), and one at the call runs the chunk eagerly
  (`PrefillGraphs::run` returns -1; `program.cu` runs the chunk's eager
  forward, then `PrefillGraphs::fail`), the load's later chunks eagerly too.
  Read in the code; no start here met it.

## Implications

- A quantity a budget is held to must be the process's own, or be derived from
  the work: a difference of the card's free memory is every process's on the
  card, over milliseconds too.
- `ignis_prefill_graph_exec_bytes` reports what the execs are planned to take,
  no longer a device-wide sum: the peaks of 0 to 182 MiB GitHub #1024 reports
  over the 32 starts it was opened on hold what the rest of the machine took.
  A build's figure from before the change compares with none from after.

## Limits and unknowns

- The bytes a node takes were read on the RTX 5090 under one driver, on
  Windows. Another card or driver may take more; the figure is a field.
- The plan has no slack on the widest readings above, and a graph of more
  nodes than 5,367 is unread: its plan may be less than it takes.
- Two execs planned at the whole line, a 12,288-token span's and a 16,384-token
  one's at once, were not read by the process's own memory.
- The same choices at every start hold for the same requests in the same order,
  on a card with room for the second exec: with less free memory than it needs
  (6 MiB at 2,048 tokens), the chunk runs eagerly.
- Flash-Next runs the same program under the same rule, and was not loaded: the
  node counts of its graphs are unrecorded, so whether two of them fit the line
  (two alike do up to 5,242 nodes each) and its speed under the new rule are
  unverified.
- The first token was not read beside the old build's under the same
  conditions, so the 10 ms are the diagnosis's figure, not a gain measured here.
- The process's own usage counts everything the process allocated in the
  interval; no other thread of the server allocated then.

## Follow-ups

none
