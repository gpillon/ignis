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
- Summary: RTX 5090, 8,192-token prompts: a budget summing the card's free memory, which other programs move, ran one more chunk eagerly on most starts; planned by the execs' node counts, all 23 starts run the fast pattern, within the plan.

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
start, `rows.json` a leg; `fix2/` and `fix2-*/`, everything read for the last
rule: steps, copies, tests and starts). A leg is `leg.py <server> <artifact> <out> <starts>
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

### What the execs are planned at, and what they took

All the execs kept at once are planned together, at their nodes times 2,400
bytes (`vram.prefill_graph_node_bytes`) and **one** margin of 9 MiB
(`vram.prefill_graph_margin_bytes`), in whole 2 MiB pages. Below, the most any
start took by the process's own bytes, in MiB: the first exec alone, then the two
together. The rows of one width are the server's, but the trellis pair at 16,384; the others a test's load of the same program, a process
each, some under a wider line so as to read a pair the line does not hold.

| File, chunks | Nodes | Took, one | Took, two | Planned, one | Planned, two | The line holds both |
|---|---|---|---|---|---|---|
| trellis, 2,048 | 1,217 + 1,247 | 10 | 16 | 12 | 16 | yes |
| trellis, 4,096 | 1,777 + 1,767 | 4 | 10 | 14 | 18 | yes |
| trellis, 8,192 | 2,847 + 2,897 | 8 | 20 | 16 | 24 | yes |
| trellis, 12,288 | 4,007 + 3,997 | 10 | 20 | 20 | 28 | no |
| trellis, 16,384 | 5,107 alone | 12 | - | 22 | - | alone |
| trellis, 4,096 then 8,192 | 1,805 + 2,935 | 4 | 12 | 14 | 20 | yes |
| trellis, 4,096 then 12,288 | 1,805 + 4,035 | 4 | 14 | 14 | 24 | yes |
| trellis, 8,192 then 16,384 | 2,875 + 5,135 | 6 | 20 | 16 | 28 | no |
| trellis, 12,288 then 16,384 | 4,035 + 5,135 | 10 | 24 | 20 | 30 | no |
| trellis, 12,288 then 16,384 | 4,035 + 5,375 | 10 | 26 | 20 | 32 | no |
| trellis, 16,384 | 5,145 + 5,375 | 12 | 28 | 22 | 34 | no |
| NVFP4, 2,048 | 1,477 + 1,507 | 8 | 14 | 14 | 16 | yes |
| NVFP4, 8,192 | 3,107 + 3,157 | - | 18 | 18 | 24 | yes |
| NVFP4, 16,384 | 5,367 alone | 14 | - | 22 | - | alone |
| NVFP4, 4,096 then 8,192 | 2,041 + 3,171 | 6 | 14 | 14 | 22 | yes |
| NVFP4, 4,096 then 12,288 | 2,041 + 4,271 | 6 | 18 | 14 | 24 | yes |
| NVFP4, 12,288 then 16,384 | 4,271 + 5,611 | - | 28 | 20 | 32 | no |

No row is planned at less than it took. The margin over the readings: nothing for
the pair at 2,048 tokens on the trellis file (16 and 16), which is 8 MiB inside
the line; 2 MiB for that pair on the NVFP4 file; 4 to 10 for the other pairs
the line holds.

### The first rule planned too little

The rule was 2,000 bytes a node and 2 MiB, for each exec apart, set on the
first starts' readings, where it planned none at less than it took. Two
readings then passed it:

- **The GPU test**, a solo read of 2,048, 4,096, 12,288, 16,384 and 2,048
  tokens: 26 MiB, planned at 24. Read again step by step, all 26 are the execs'.
  Three passes over the prompt with the graphs off grew the process by nothing,
  and so did the captures, the uploads and the launches; it grew inside
  `cudaGraphInstantiate` alone: 4 MiB at 1,805 nodes, 10 at 4,035, and 12 at
  5,375 beside the 4 of the exec destroyed before it, used again. The plan had
  let in the last two together at 10 and 14, and they held 10 and 16.
- **The server**, at 2,048 tokens: 10 + 6 MiB on the trellis file and 8 + 6 on the
  NVFP4 file, planned at 12, at every one of seven starts, where the 24 starts
  before took 4 + 6 (one of them 4 alone). The nodes were the same; the first
  exec took more.

The two kinds of start differ in one thing the logs show: the n-gram table held
in RAM, 1.2 GB of it at the 24 and all 11.5 GB at the seven, by the host memory
free at the start. The five starts of the last rule below fell both ways, and kept to it:
10 MiB with the 1.2 GB, 16 and 14 with the whole table.

What an instantiation takes is what the driver's memory for execs lacks, so it
depends on what that had left. Sixteen more execs instantiated from one capture,
all alive, tell an exec's own size (single steps still differ by up to 6 MiB):

| Nodes | An exec's own size, mean of the steps |
|---|---|
| 1,285 (trellis), 1,521 (NVFP4) | 5.2, 5.5 MiB |
| 2,935, 3,171 | 7.4, 7.3 |
| 4,035, 4,271 | 10.4, 12 |
| 5,375, 5,611 | 14.5, 14.5 |

So two of about 1,230 nodes are some 10.4 MiB, and took 10 at most starts, their
share of the driver's blocks already there, and 16 at others, 5.6 more. That
excess is the first exec's, not each one's, hence one margin for all: a margin an
exec would have to be as large for both and would put the 8,192-token pairs
past the line.

What bounds the two values: the 16 MiB asks for a margin of 8.4 MiB at least at
2,400 bytes a node, and the widest pair at 8,192 tokens (6,434 nodes on the NVFP4
file) fits the line up to 9.2.

What it costs: the line holds two execs of 6,553 nodes in all. Two of 12,288
tokens (8,004 nodes) no longer fit, nor one of 16,384 beside one of 8,192 or
wider, so there a chunk runs eagerly at each change of shape. The eager launches
take the card about 13 ms of a 16,384-token chunk's 800 (GitHub #951's probe, `prefill_graph.cu`).

A prompt of every width (2,048, 4,096, 8,192, three of 12,288, three of 16,384,
2,048 tokens), twice over: the process grew by 20 MiB on the trellis file and 22
on the NVFP4 file, and by nothing the second time, so a destroyed exec's memory is
used again, by wider ones too. (Read at 2,500 bytes a node and 2 MiB an exec,
which let in pairs of up to 24 MiB, as the last rule does.)

### The judged runs, at the first rule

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

### The last rule, run

The choice at 2,048 tokens is the judged runs': by computation, the pair of an
8,192-token prompt fits the line, prompt after prompt, on either file
(`test_flash_next_graph_budget.cpp`), as do the pairs at a solo width of 8,192.
A few starts confirm it, by the same leg, and one a file reads 65,536-token
prompts at that solo width:

| File, solo width | Starts | Graphed / eager | Process's memory, end over load | Planned |
|---|---|---|---|---|
| trellis, 2,048 | 3 | 20 / 5, every start | +10, +16, +16 MiB | 16 |
| NVFP4, 2,048 | 2 | 20 / 5, every start | +14, +10 | 16 |
| trellis, 8,192 (two prompts of 65,536) | 1 | 16 / 2, 14 of them readied ahead | +20 | 24 |
| NVFP4, 8,192 (the same) | 1 | 16 / 2, 14 of them readied ahead | +18 | 24 |

Both Qwen4-35B-A3B tests of `flash_next_prefill_graphs_gpu.rs` passed, once
(`fix2/gputest-final.log`). The solo read above, now the process's first load,
is held to the plan's own figure as well as to the line: 14 MiB,
planned at 24, its 16,384-token span the one that ran eagerly.

## Finding

Observed:

- The execs of one build, file and profile did not take the same memory at every
  start: 10 or 16 MiB for one pair, by what the driver's memory had left.
- What moved the budget's sum was the rest of the machine: the card's free memory jumped by 13.6 and by about 56 MiB, up and down, while the
  server's process took nothing.
- The sum only grew, so one such jump during an instantiation stayed for the
  rest of the load: on four of the five starts it passed the 24 MiB line or
  raised the estimates until the exec of a prompt's second chunk found no room
  beside the first chunk's, and the chunk ran eagerly.
- Planned by node counts, every judged start made the same choices.

Inferred:

- The larger table is page-locked host memory, whose mapping may use up blocks of
  the card's memory that the first exec otherwise finds: it goes with the 16 MiB
  at every start read, and how it does so was not looked into.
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
- The plan has no slack on the trellis file's pair at 2,048 tokens, and how much
  more the first exec may take than was read is unknown: past 8 MiB more, that
  pair would pass the line. A graph of more than 6,091 nodes is unread.
- The NVFP4 file's node counts at 4,096, 8,192 and 12,288 tokens in the server are
  the trellis file's and 260 more, by the 260 read at 2,048 and 16,384.
- The NVFP4 file at a solo width of 8,192 tokens was read with 1.2 GB of the n-gram
  table (18 MiB, planned at 24). With the whole table 4 more, as at 2,048 tokens,
  would make 22.
- The same choices at every start hold for the same requests in the same order,
  on a card with room for the second exec: with less free memory than it needs
  (4 MiB at 2,048 tokens), the chunk runs eagerly.
- Flash-Next runs the same program under the same rule, and was not loaded: the
  node counts of its graphs are unrecorded, so whether two of them fit the line
  (two alike do up to 3,276 nodes each) and its speed under the new rule are
  unverified.
- The first token was not read beside the old build's under the same
  conditions, so the 10 ms are the diagnosis's figure, not a gain measured here.
- The process's own usage counts everything the process allocated in the
  interval; no other thread of the server allocated then.

## Follow-ups

none
