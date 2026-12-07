# A hyper-connection read in one launch over every SM, on the RTX 5090: slower than the two-launch route behind the kernels that come before it

- Kind: experiment
- Status: current
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: kernel / Flash-Next hyper-connections: a mix of 1-8 rows on the overlap route (`hc.cu`), at Qwen4-35B-A3B's
  geometry (4 streams of 2048, rank 256) and Flash-Next's (4 of 2560, rank 320)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/873, https://github.com/gpillon/ignis/issues/866,
  https://github.com/gpillon/ignis/issues/823, https://github.com/gpillon/ignis/issues/819,
  [the 0.11.3 beta by stage](2026-12-07-qwen4-35b-a3bs-written-token-and-prompt-by-stage-on-the-0-11-3-beta.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B and Flash-Next, 1-8 rows, behind a kernel that releases nothing: a read in one launch with a grid barrier (0.8 us alone) is slower than the overlap route in 45 of 48 cells, by up to 2.6 us; dropped

## Question

A decode round reads the hyper-connection streams 81 times a token on Qwen4-35B-A3B. On the overlap route (#819, #823)
a read is two launches: the norm and `mix_down` on 132 CTAs (Qwen4) or 164 (Flash-Next), then `mix_up` and the stream
mean on 128 or 160, a programmatic dependent of the first up to three or two rows. A pending combine past one row, or a
pending inject past four rows on Qwen4 and two on Flash-Next, takes a launch of its own before them. [The 0.11.3 beta by
stage](2026-12-07-qwen4-35b-a3bs-written-token-and-prompt-by-stage-on-the-0-11-3-beta.md) put a read at 6.05 us (one
row, inject and combine pending) against 2.34 us for its 4.2 MB at the card's bandwidth, and estimated 0.13-0.19 ms a
token for one launch a read. Does one launch over every SM, its weights staged before it waits for the kernel before
it and the pending inject and combine inside it, with the same bits, take less time than the overlap route?

## Evidence

- **The kernel tried (not kept).** `hc_read<geometry, rows, kind>`: a quarter of the SMs a stream (168 CTAs on the RTX
  5090), one CTA an SM, launched as a programmatic dependent of the kernel before it. Before its wait each CTA loads its
  share of `mix_down` (rows of its stream), of `mix_up` (pairs of hidden columns, the four streams of each) and of the
  block-inject weights, and the scales. After it: its stream's norm for every row (a pending inject or one row's combine
  folded in), its share of the normed rows, inject partials and `mix_down` partials; a grid barrier (an arrival counter,
  cooperative groups' scheme); then the activation, its `mix_up` rows and the stream mean, and the residual's rebuild.
  Every value is the overlap route's expression in its order: `kernel/tests/test_flash_next_hc.cu`, extended with a
  read against the overlap route against the decode route at 1-8 rows and four pending kinds, three reads in one graph
  with a side branch, and graph replays on new inputs, passed bit for bit at both geometries, twice (one run per build
  below). The patch, its test and its bench options are kept in the main checkout's `.scratch/866/873/read-route.patch`
  (base `f3dd0698`).
- **Builds.** A: the patch's first state, the scales and the block-inject weights by non-coherent loads, which ptxas
  placed after the wait (only the eight 16-byte weight loads above `ACQBULK` in the SASS of this code with build B's
  coherent pending loads), and the pending operands by non-coherent loads. B: every staged load streaming (`__ldcs`),
  all of them above the wait in the SASS of the 1- and 8-row kernels at both geometries, and every operand an earlier
  kernel writes (y, the pending injection weights, the shared expert's output) by coherent loads (`__ldcg`). No spill
  in either build: no local load or store in any instantiation's SASS (140-255 registers).
- **Bench.** `ignis_kernel_flash_next_hc_qwen4_bench` and `ignis_kernel_flash_next_hc_bench`, 48 calls a graph over 24
  weight sets, median of 20 replays, us a call. `--before 4096` puts a 4 MB streaming kernel (two CTAs an SM) before
  each call, as the out projection and the routed experts come before a decode read; `--release 0` it releases
  nothing, as they do (the routed experts' kernel in `moe_decode.cu`, `gdn_decode.cu`'s out projection, launched with
  `release` false, and the attention's FP8 GEMV never call `launch_dependents`; the router, the rotation and the GDN
  chain's earlier kernels do); `--release 1` at its start. Columns: the plain mix, `+inject` (the MoE mix, after the
  attention), `+combine` (the attention mix, after the MoE). The card alone under the GPU lock, its SM clock
  2,887-2,917 MHz read after each run. Logs:
  `.scratch/866/873/leg1/` and `leg2/` of the main checkout.
- **Build A, behind a kernel that releases nothing, two passes' mean, us a call (the kernel before it included),
  the overlap route -> one launch:**

  | rows | Qwen4 mix | Qwen4 +inject | Qwen4 +combine | Flash-Next mix | Flash-Next +inject | Flash-Next +combine |
  |---|--:|--:|--:|--:|--:|--:|
  | 1 | 8.03 -> 9.66 | 8.72 -> 10.14 | 9.61 -> 11.38 | 9.95 -> 11.58 | 10.93 -> 11.86 | 11.73 -> 13.66 |
  | 2 | 9.64 -> 10.74 | 9.66 -> 11.29 | 11.81 -> 12.21 | 11.72 -> 13.20 | 11.84 -> 13.56 | 14.29 -> 15.00 |
  | 3 | 10.82 -> 11.67 | 11.51 -> 12.38 | 13.18 -> 13.38 | 13.46 -> 14.06 | 14.80 -> 15.36 | 16.36 -> 15.96 |
  | 4 | 12.75 -> 12.98 | 13.29 -> 13.94 | 15.12 -> 14.81 | 15.02 -> 15.91 | 16.39 -> 17.33 | 18.20 -> 18.02 |
  | 5 | 13.80 -> 14.29 | 15.09 -> 15.40 | 16.07 -> 16.19 | 16.54 -> 17.34 | 17.61 -> 19.16 | 19.21 -> 19.56 |
  | 6 | 14.55 -> 15.41 | 15.61 -> 16.50 | 16.99 -> 17.29 | 18.45 -> 19.23 | 19.91 -> 20.88 | 21.06 -> 21.30 |
  | 7 | 15.64 -> 16.74 | 17.22 -> 18.32 | 18.13 -> 19.08 | 19.48 -> 20.41 | 20.82 -> 22.76 | 22.30 -> 22.71 |
  | 8 | 16.50 -> 17.58 | 17.73 -> 19.11 | 19.06 -> 19.51 | 20.98 -> 22.27 | 22.16 -> 24.75 | 23.76 -> 24.71 |

  The two passes agree within 0.2 us in 82 of the 96 cells (median 0.08 us) and by up to 1.33 us in the others
  (Flash-Next's overlap route with an inject at six rows); Flash-Next's combine at four rows is a loss in one pass and
  a win in the other. The kernel before it alone read 2.3-3.8 us from one run to the next, so the table compares totals
  of one configuration and never subtracts it.
- **Build A, the other predecessors.** Back to back (no kernel before), Qwen4: mix 4.79 -> 6.31 at one row, 12.95 ->
  13.79 at eight; one row with inject and combine 6.13 -> 7.90. Behind a kernel that releases its dependents at its
  start the one launch wins from four rows on Qwen4 (mix 12.76 -> 12.02 at four, 16.52 -> 16.39 at eight; `+combine`
  15.37 -> 13.30 and 19.02 -> 17.91) and from three on Flash-Next (`+combine` 16.41 -> 14.34), and loses at one and two
  rows (Qwen4 mix 8.03 -> 9.72).
- **Build B, Qwen4, behind a kernel that releases nothing, two passes' mean, mix / +inject / +combine:**

  | rows | overlap route | one launch | one launch, a plain launch |
  |---|--:|--:|--:|
  | 1 | 8.04 / 8.57 / 9.39 | 10.10 / 10.21 / 11.25 | 10.36 / 10.43 / 11.43 |
  | 3 | 10.80 / 11.79 / 13.09 | 11.93 / 14.21 / 13.54 | 12.05 / 14.30 / 13.77 |
  | 8 | 16.35 / 17.61 / 19.41 | 17.45 / 27.45 / 19.54 | 17.77 / 29.81 / 19.76 |

  Flash-Next, one pass: 1 row 10.13 / 11.12 / 11.80 -> 12.03 / 12.10 / 13.41, 8 rows 20.83 / 22.13 / 23.93 -> 22.20 /
  33.28 / 24.57.
- **The barrier alone** (`--barriers K`, in the patch): a kernel of the read's grid, 168 CTAs of 256 threads, that
  crosses 16 barriers takes 13.25 us against 0.72 us for one that crosses none: 0.78 us a barrier (0.91 us crossing
  one). The empty kernel's 0.72-0.79 us is a launch boundary in a graph.

## Finding

- Observed: behind a kernel that releases nothing, the one launch is slower than the overlap route in 45 of the 48
  cells of build A, by 0.1-2.6 us a read; it is faster only for the combine, in both passes at four rows on Qwen4 (0.3
  us) and three on Flash-Next (0.4 us), and by 0.2 us at four on Flash-Next, inside the passes' spread. Build B, its
  every staged load above the wait, is no faster: 10.10 against 9.66 us at one row, and slower with an inject pending
  at three and eight rows (14.21 and 27.45 us). Launched without the programmatic dependency it is 0.1-0.3 us slower
  again (2.4 us with an inject at eight rows).
- Observed: the grid barrier costs 0.78-0.91 us, as much as a launch boundary in a graph (0.72-0.79 us), and more than
  a programmatic dependent's boundary (0.29-0.37 us in #867's launch floor), which is what the overlap route's second
  launch pays at up to three rows on Qwen4 and two on Flash-Next.
- Inferred: what the one launch was to gain, its weights loaded while the kernel before it ends, it cannot have in a
  decode round: the out projections and the routed experts release nothing, so its CTAs start only as they finish,
  and the overlap route already loads `mix_up`'s weights while its first launch runs. The barrier then replaces a
  boundary of about the same cost. The arm whose predecessor releases at its start is the only one where the one
  launch pays, from three or four rows.
- Inferred: build B's inject column (1.8 us slower than build A's at three rows, 8.3 at eight) comes from the pending
  y read by coherent loads, 64 a thread at eight rows, where build A read it by non-coherent ones: the plain and
  combine columns, which share build B's staged loads, did not move. Not measured further.
- Unexplained: at one row back to back the one launch takes 1.5 us more, of which the barrier accounts for about 0.8.

## Implications

- #873 is a drop: one launch a read with a grid barrier makes a decode token slower, by about 0.04-0.13 ms on
  Qwen4-35B-A3B (81 reads, half of them with an inject and half with a combine pending, at 0.5-1.6 us), where #867
  estimated 0.13-0.19 ms less. Nothing of it is in the tree but the bench's `--before KB` and `--release 0|1`, which
  time a read behind a kernel as the round runs it.
- A one-launch read could pay only where its predecessor releases its dependents early (from three or four rows in
  the releasing arm) or with a barrier well under a launch boundary. Either is a new design: the out projection's GEMV
  and the routed experts are other tickets' code (#874, the residency's), and a cheaper barrier (per-CTA flags polled
  in parallel instead of one counter) was not tried.

## Served

None: the kernel lost on its own bench, so no executable went to the coordinator's pair, and nothing was measured
served.

## Limits and unknowns

- One card (RTX 5090, 170 SMs); a card of fewer SMs gives each CTA two or more units, a path the patch's code has but
  its test never ran (168 CTAs take every unit in one pass).
- The bench's kernel before a read is a stand-in: a 4 MB stream of two CTAs an SM, not the GEMV or the routed
  experts, whose CTAs end at other times.
- Flash-Next's build B figures are one pass, and its three-row pass is left out: its overlap route's mix read 16.93
  us, against 13.46 in build A's runs and above its own `+inject` column, a disturbed pass.
- The 0.29-0.37 us boundary of a programmatic dependent is #867's instrument (chains of 800 launches), whose plain
  launch reads 1.25-1.35 us against this bench's 0.72-0.79 us in a graph: the two compare only within each.
- The 0.04-0.13 ms a token is an estimate from the bench's cells at one, three and eight rows, not a served
  measurement.
- Build A's pending operands by non-coherent loads after the wait were not checked in the SASS; its tests passed.

## Follow-ups

- #873 (this experiment), for the owner's decision on the stage it targets.
- A cheaper grid barrier, or the read's predecessors releasing their dependents, before a one-launch read is tried
  again.
