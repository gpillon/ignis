# The 27B's extended verify round in one pass and the leaner row decode, served on the RTX 5090: at 253,440 tokens and 15 drafts one lane decodes 12.3% faster than main and 9.9% faster than the chunk loop, the same text, while short context with drafts reads 0.1 to 0.8% slower

- Kind: experiment
- Status: current
- Observed: 2026-11-30
- Last verified: 2026-11-30
- Scope: decode / the 27B NVFP4 artifact's DFlash2 verify attention over hq-e8-2b on ignis's route on the RTX 5090
  (Windows, PCIe Gen 3): the kernel benches of #779's row decode and #778's one pass, and the served A/B of main at
  0139b0a3 against the branch `27b-onepass-attn` at a5b572fa with the one pass on and off
- Topic: decode-27b
- Related: https://github.com/gpillon/ignis/issues/778,
  https://github.com/gpillon/ignis/issues/779,
  [ADR 0093](../adr/0093-on-blackwell-the-27bs-decode-and-verify-rounds-attend-over-hq-e8-2b-on-ignis-own-route-and-the-vendored-kernel-stays-its-oracle.md),
  [ADR 0104](../adr/0104-the-27bs-dflash2-verify-round-goes-past-8-columns-a-lane-and-is-held-to-its-base-rounds-numerical-class.md),
  [ADR 0106](../adr/0106-the-27bs-dflash2-verify-round-may-carry-lanes-of-both-shapes-and-a-mixed-round-is-held-to-its-base-rounds-numerical-class.md),
  [the 27B's mixed rounds served](2026-11-23-the-27bs-mixed-rounds-served-on-the-rtx-5090.md)
- Superseded by: none
- Summary: RTX 5090, 27B NVFP4, served vs main: one pass + leaner decode take 253K at 15 drafts, one lane, 256.8 to 288.3 tok/s (+12.3%; +9.9% vs the chunk loop), same text; 2/4 lanes +9.2/+8.7%; short drafted cells 0.1-0.8% slower.

## Question

At 9 to 16 columns a lane (DFlash2 past 7 drafts, ADR 0104; the extended group of a mixed round, ADR 0106) the 27B's
hq-e8-2b verify attention on ignis's own route (ADR 0093) ran two launches of `hq_verify_ws_kernel` a layer, one per
8-column chunk, each decoding the whole visible window. #778 runs both chunks in one pass that decodes each K/V tile
once, behind the measurement switch `IGNIS_EXTENDED_ONE_PASS` (`1`, the default; `0`, the chunk loop); #779 makes the
row decode those launches run issue fewer instructions for the same bytes. Both write the bytes of what they replace,
which the kernel gates and the round identity test hold. Asked here:

- what each saves in the kernel, on the benches of record;
- served, against main before both (B) and against the branch with the chunk loop (N0): at 253,440 tokens and 15
  drafts on one lane, where #778 estimated about +11% against B and about +10% against N0; at two and four lanes; at 7
  drafts and with no speculation; at short context on one lane and with 2, 4 and 8 requests in flight;
- whether the one pass writes the chunk loop's text;
- how the estimate compares with the measurement.

## Evidence

### Conditions

RTX 5090 under Windows (WDDM) on a PCIe Gen 3 x16 host, its desktop at 2,583 to 2,586 MiB before every batch. Kernel
benches: the kernel leaf's bench executables, under the repository's GPU lock, each shape run only on a quiet CPU.
Served: `make bench-round-arms` (`ignis-bench round-arms`, the scenario #778 added: `docs/agents/testing/bench.md`),
three batches on 2026-11-30 from 07:27 to 09:03 (local time), each under the GPU lock for its whole length, every leg
checked before its start for a build process, another GPU process, the card under 8 GiB and its ports free, and
sampled every 15 s during it: no build process ran in any leg. A control afterwards held the build guard to what it
claims: an idle `cmake -E sleep` before a batch made its first leg wait ("waiting for a quiet CPU: cmake.exe") until
it ended, and one started during the leg voided the batch.

The executables were copied out of their trees and hashed at every leg:

- **B**: main 0139b0a3's release `ignis-server`, sha256
  `32b3fafd803967300b100fce2c53842622ddd27d848a2e2f8ef146a6568c026f`;
- **N1**: the branch at a5b572fa (main's KLD page, #779 and #778 on top of 0139b0a3), sha256
  `0e225881e72fe171e481989d81447ff01580ab666d3c1fa75c5d3d7efb61ccd6`;
- **N0**: N1's executable under `IGNIS_EXTENDED_ONE_PASS=0`.

Every leg one server start, the 27B NVFP4 artifact, an empty `--config` (so no user config file), the `rtx5090`
profile with `--model-exception-weights fp8 --model-max-context 262144 --model-rope-scaling none --model-kv-format
hq-e8-2b`, the host pool 8 GiB, the Playground, idle unload and the loop guard off, `IGNIS_ROUND_TIMING=1` and no other
`IGNIS_` variable in the server's environment; the profile's shape policy `mixed` and 8 decode lanes. Every load of a
batch held the same KV pages in all three arms: 16,223 (1,038,272 tokens) at 15 drafts, 16,341 at 7, 19,252 with no
speculation. Legs mirrored B N1 N0 N0 N1 B in every batch (N0 is the same as
N1 wherever no extended round runs: there the switch is never read), an untimed warm-up opening each leg, 2 reps a cell
a leg, so 4 an arm.

Every request greedy, thinking off, streamed. The short prompts are ignis's own, the #683 A/B's: a travel conversation
and an 800-word story (up to 1,200 tokens), a JSON array of 40 fictional employees (up to 4,000); in flight, each lane
its own variant of the prompt. The long prompt is #470's gate prompt `253440A`: a system block of word soup and a
coding ask, 253,440 tokens (every request's `prompt_tokens`), up to 8,192 generated; at two lanes beside `253440B`, at
four beside two more soups of its rule (seeds 283,440 and 293,440) and up to 4,096 tokens a lane (a request reserves
its `max_tokens` whole, and four at 8,192 do not fit the pool: in a smoke the fourth waited for the first to finish).
Each long lane of a multi-lane rep was primed alone first and decoded from its retained prompt (253,436 of 253,440
tokens reused, every lane of every rep). A one-lane rate is the tokens after the first over the first chunk to the last;
in flight, all lanes' tokens over the send to the last chunk; a long multi-lane rate, the lanes' tokens inside the
window where every lane decodes, over the window. ms a round is each lane's decode span over its rounds (the server's
`ignis.request.done`), the shares of lane-rounds by shape come from `/metrics`, the GPU periods from the round timing
lines (blocks of 256 rounds of one kind). A cell's spread is the larger of the arms' leg ranges and the change's 95%
confidence interval. The raw legs, server logs and client records are in `.scratch/778/served/`, not in the repository.

### The leaner row decode (#779), in the kernel

`hq_verify_ws_kernel` built twice in one binary, with the row decode before #779 and with #779's, both the production
launch over the same cache, one lane, the residual window on, 20 iterations a shape, L2 flushed, the arms alternated,
every shape run twice (`.scratch/779/bench-4arm-and-identity.log`); before any timing, the old decode's partials
byte-identical to the production launch's at nine shapes (600 to 253,440 keys, 1 to 3 lanes, valid prefixes):

| keys x columns | decode before #779, us a layer | #779's decode | change |
|---|---:|---:|---:|
| 253,440 x 8 | 559.7 / 562.3 | 533.1 / 537.8 | -4.75% / -4.36% |
| 253,440 x 1 | 537.8 / 533.2 | 515.1 / 508.5 | -4.22% / -4.63% |
| 32,768 x 8 | 103.0 / 103.0 | 98.9 / 98.9 | -3.98% / -3.98% |

The issue's prototype had read -2.9%, -3.1% and -2.0%, against a test-only copy of the kernel; against the production
kernel with the old body the change is larger.

### The one pass (#778), the bench of record

`ignis_hq_onepass_bench` (`kernel/tests/bench_hq_verify_onepass.cu`) on the final kernel (b45549e1): the production
one-pass kernel against the chunk loop's two production launches of `hq_verify_ws_kernel`, both on #779's decode, over
a static cache, the residual window on, 20 iterations paired and alternated with L2 flushed, both chunks' partials
byte-identical at every shape before any timing; the two kernels at 96 and 80 registers
(`.scratch/778/bench_final.log`):

| keys | lanes | two launches, us a layer | one pass | change | with the appends |
|---:|---:|---:|---:|---:|---|
| 253,440 | 1 | 1,076.2 | 807.5 | -25.0% | 1,086.5 / 816.2 (-24.9%) |
| 253,440 | 2 | 2,191.1 | 1,639.0 | -25.2% | 2,214.0 / 1,645.6 (-25.7%) |
| 253,440 | 4 | 4,584.6 | 3,369.1 | -26.5% | 4,619.1 / 3,370.8 (-27.0%) |
| 32,768 | 1 | 195.1 | 169.0 | -13.4% | 197.0 / 175.2 (-11.0%) |
| 8,192 | 1 | 80.3 | 78.5 | -2.3% | 88.6 / 86.3 (-2.6%) |

With the appends, at 253,440 keys and one lane, that is 17.38 against 13.06 ms of attention an extended round over its
16 attention layers: 4.32 ms less. (The numbers in 6b3a1590's message are an earlier form of the kernel, before the
register fix of 695ed336.)

### Served: 253,440 tokens, 15 drafts

One lane, `253440A`, 4 reps an arm (the first of each leg cold, the second from the retained prompt):

| arm | tok/s, mean (sd) [legs] | ms a round | extended lane-rounds | GPU period of an extended round |
|---|---|---:|---:|---|
| B | 256.82 (0.10) [256.77 / 256.86] | 30.22 | 56.8% | 34,942 / 34,944 us |
| N0 | 262.28 (0.11) [262.22 / 262.33] | 29.59 | 56.8% | 34,123 / 34,096 us |
| N1 | 288.29 (0.14) [288.23 / 288.36] | 26.92 | 56.8% | 29,467 / 29,476 us |

- N1 against B **+12.26%** (spread 0.06%), N1 against N0 **+9.92%** (spread 0.06%), N0 against B +2.13%; the control,
  B's last leg against its first, +0.04%.
- Every rep of every arm: 2,733 tokens in 352 rounds (200 extended, 152 base), 7.76 tokens a round, 2,382 drafts
  accepted, finish `stop`. The gain is the round alone.
- The GPU periods are the blocks of 256 extended rounds that closed in each leg's second rep, all of them rounds of
  this prompt (the block that closed in the first rep also held the short cells' extended rounds); their spans 34,345 /
  34,350, 33,538 / 33,511 and 28,871 / 28,858 us, their gaps 584-596 us in every arm. No base block of this prompt
  alone closed at 15 drafts; at 7 drafts, whose base round is the same shape (at short context 14,542 against 14,547
  us), the same prompt's base round took 23,635-23,656 us under B and 23,291-23,300 under N0 and N1 (below), over
  another text. Over it the extended round costs 1.48 times a base round under B, 1.46 under N0 and 1.265 under N1;
  read instead from ms a round (the extended share times the extended period plus the rest times the base period),
  1.46, 1.44 and 1.25.

Two and four lanes (the rate over the window in which every lane decodes):

| cell | arm | tok/s, mean (sd) [legs] | ms a round | extended / mixed lane-rounds | N1 against the arm |
|---|---|---|---:|---|---|
| `253440A` + `253440B` | B | 333.71 (2.03) [334.67 / 332.74] | 41.17 | 14.4% / 29.4% | **+9.16%** (spread 0.67%) |
| | N0 | 341.05 (1.81) [340.04 / 342.05] | 40.84 | 18.8% / 30.4% | **+6.81%** (spread 0.60%) |
| | N1 | 364.28 (1.02) [363.58 / 364.98] | 37.88 | 16.5% / 29.9% | |
| four soups, 4,096 tokens a lane | B | 394.65 (5.48) [399.37 / 389.92] | 67.01 | 2.9% / 48.5% | **+8.73%** (spread 2.39%) |
| | N0 | 405.54 (4.92) [403.50 / 407.57] | 66.86 | 2.7% / 47.3% | **+5.81%** (spread 1.42%) |
| | N1 | 429.11 (3.20) [429.02 / 429.19] | 62.54 | 2.7% / 45.6% | |

- Several greedy lanes write a text that depends on the start, as earlier findings saw: the two-lane cell wrote one of
  two sets of texts a rep, the four-lane cell one of four, a set shared between arms only in part. Where a set ran in
  more than one arm the comparison is text for text: two lanes
  of 2,845 and 3,494 tokens, B 334.39 / 334.96 / 334.80, N0 343.72, N1 362.82 / 364.34 (N1 +8.6% on B, +5.8% on N0);
  of 2,156 and 2,977 tokens, B 330.68, N0 339.76 / 340.33 / 340.37, N1 365.12 / 364.83 (+10.4%, +7.3%); four lanes of
  3,279, 3,406, 2,932 and 2,660 tokens, B 389.64 / 390.21, N0 403.71, N1 431.68 / 432.05 (+10.8%, +7.0%).
- Under `mixed` the extended lanes of two and four ride mostly in mixed rounds, whose extended group the one pass
  serves as it serves a uniform extended round.

### Served: short context, 15 drafts

One lane, 4 reps an arm:

| cell | B tok/s (sd) [legs] | N0 | N1 | N1 against B (spread) | N1 against N0 (spread) | ms a round B / N0 / N1 | extended lane-rounds |
|---|---|---|---|---|---|---|---:|
| conv | 194.35 (0.13) [194.44 / 194.26] | 194.12 (0.08) | 193.91 (0.06) | -0.23% (0.09%) | -0.11% (0.05%) | 14.72 / 14.74 / 14.76 | 8.8% |
| JSON | 449.56 (0.16) [449.56 / 449.56] | 448.54 (0.37) | 445.99 (0.23) | **-0.79%** (0.06%) | **-0.57%** (0.12%) | 15.64 / 15.68 / 15.77 | 53.0% |
| prose | 173.73 (0.10) [173.81 / 173.66] | 173.36 (0.08) | 173.35 (0.08) | -0.22% (0.09%) | -0.01% (0.06%) | 14.59 / 14.62 / 14.62 | 0.4% |

- The control (B's last leg against its first) moved -0.09%, -0.00% and -0.09%; every rep of a cell, in every arm,
  wrote the same tokens (1,200, 3,637 and 1,200).
- On the GPU clock the base round at these contexts took 14,540-14,542 us under B and 14,560-14,575 under N0 and N1
  (+18 to +35 us), so the 0.1-0.2% that N0 and N1 lose on the conversation and the prose is the branch's verify round at
  its base shape, whatever the switch says (N1 loses 0.11% more on the conversation, 8.8% of whose rounds are
  extended); the JSON answer's extended round took 16,193-16,336 us under B,
  16,234-16,396 under N0 and 16,401-16,578 under N1 (block medians): at the JSON answer's contexts (62 to about 3,700
  keys) the one pass's extended round takes 170-200 us more than the chunk loop's. Both differences are in the rounds'
  spans, the GPU's work: the gaps between rounds are the same in every arm (442-470 us after a base round, 546-571
  after an extended one).

Requests in flight, every lane's tokens over the time from the send to the last chunk, 4 reps an arm:

| cell | B (sd) | N0 (sd) | N1 (sd) | N1 against B (spread) | N1 against N0 (spread) |
|---|---|---|---|---|---|
| conv x2 | 348.92 (12.64) | 332.85 (4.82) | 346.17 (14.28) | -0.79% (5.36%) | +4.00% (4.44%) |
| JSON x2 | 701.42 (18.32) | 691.73 (1.52) | 689.28 (0.05) | -1.73% (2.65%) | -0.35% (0.22%) |
| prose x2 | 320.47 (1.32) | 318.81 (0.62) | 318.88 (1.11) | -0.50% (0.53%) | +0.02% (0.39%) |
| conv x4 | 539.19 (19.70) | 554.07 (16.25) | 534.50 (15.75) | -0.87% (4.58%) | -3.53% (4.00%) |
| JSON x4 | 1,062.63 (9.73) | 1,062.85 (4.63) | 1,069.36 (8.13) | +0.63% (1.17%) | +0.61% (0.86%) |
| prose x4 | 490.00 (0.13) | 488.34 (1.55) | 488.90 (1.39) | -0.22% (0.30%) | +0.12% (0.42%) |
| conv x8 | 837.29 (10.18) | 832.39 (7.84) | 832.31 (6.60) | -0.60% (1.42%) | -0.01% (1.21%) |
| **JSON x8** | **1,595.41** (8.97) | 1,589.52 (0.71) | **1,596.21** (7.88) | +0.05% (0.73%) | +0.42% (0.49%) |
| prose x8 | 729.11 (3.53) | 730.04 (3.37) | 731.88 (0.16) | +0.38% (0.83%) | +0.25% (0.49%) |

- Every in-flight cell is inside its spread against B. Against N0 one is past it, the JSON answer at two in flight
  (-0.35%, spread 0.22%), whose lanes run 20% of their lane-rounds extended and 39% mixed, so the one pass's
  short-window cost reaches it too. The JSON answer at 8 in flight, rep by rep: B 1,587.63, 1,605.22, 1,587.98,
  1,600.81; N0 1,590.43, 1,589.70, 1,589.19, 1,588.78; N1 1,603.21, 1,588.41, 1,602.79, 1,590.45. Its eight lanes wrote
  one of a few sets of texts by start, the faster set about 1,600-1,605 and the slower about 1,588-1,590 in every arm;
  its rounds took 28.45-28.48 ms in all three, at 5.83 tokens a lane-round, almost all of them base rounds (the cost
  table's rows end at 7 lanes).
- At 2 and 4 in flight a JSON lane runs extended or mixed rounds (20-21% and 39-41% of the lane-rounds at 2, 1-2% and
  46-47% at 4); at 8, under 1%.

### Served: 7 drafts and no speculation

At 7 drafts no round is extended, so N0 and N1 run the same code: the differences are #779's and the branch's.

| cell | B tok/s (sd) [legs] | N0 | N1 | N1 against B (spread) | N1 against N0 (spread) | ms a round B / N0 / N1 | GPU period of a base round |
|---|---|---|---|---|---|---|---|
| conv | 215.79 (0.14) [215.79 / 215.78] | 215.59 (0.08) | 215.56 (0.10) | -0.11% (0.08%) | -0.02% (0.06%) | 14.58 / 14.60 / 14.60 | 14,547 / 14,564 / 14,560 us |
| JSON | 397.45 (0.19) [397.44 / 397.46] | 396.71 (0.65) | 397.14 (0.07) | -0.08% (0.05%) | +0.11% (0.20%) | 14.74 / 14.77 / 14.75 | 14,614 / 14,640 / 14,630 us |
| prose | 185.83 (0.02) [185.84 / 185.83] | 185.61 (0.04) | 185.59 (0.07) | -0.13% (0.04%) | -0.01% (0.04%) | 14.60 / 14.62 / 14.62 | 14,566 / 14,587 / 14,590 us |
| `253440A` | 264.21 (0.12) [264.15 / 264.27] | 268.25 (0.07) | 268.12 (0.10) | **+1.48%** (0.06%) | -0.05% (0.05%) | 23.71 / 23.36 / 23.37 | 23,635-23,656 / 23,295-23,298 / 23,294-23,300 us |

The long prompt wrote 2,269 tokens in 362 rounds in every rep of every arm; its base round 0.35 ms (1.5%) shorter under
the branch. Controls: -0.01%, +0.00%, -0.01%, +0.05%.

With no speculation (`--spec-backend off`), plain rounds of one column:

| cell | B tok/s (sd) [legs] | N0 | N1 | N1 against B (spread) | N1 against N0 (spread) | GPU period of a plain round, B / N0 / N1 |
|---|---|---|---|---|---|---|
| conv | 90.36 (0.13) [90.27 / 90.45] | 90.38 (0.07) | 90.37 (0.12) | +0.00% (0.20%) | -0.02% (0.16%) | 10,999 / 10,989 / 10,990 us |
| JSON | 89.68 (0.05) [89.64 / 89.72] | 89.85 (0.05) | 89.79 (0.05) | +0.12% (0.10%) | -0.07% (0.09%) | 11,051 / 11,029 / 11,034 us |
| prose | 90.31 (0.08) [90.26 / 90.35] | 90.43 (0.09) | 90.44 (0.14) | +0.15% (0.18%) | +0.01% (0.19%) | 11,010 / 10,992 / 10,988 us |
| `253440A` | 49.59 (0.01) [49.59 / 49.59] | 50.56 (0.01) | 50.58 (0.03) | **+1.99%** (0.10%) | +0.02% (0.10%) | 20,083 / 19,691 / 19,688 us |

The long prompt wrote 2,137 tokens in every rep; its plain round 0.39 ms (2.0%) shorter under the branch. Controls:
+0.20%, +0.10%, +0.09%, +0.01%. The short plain cells are within noise of main, so the short-context loss of the verify
rounds above is not in the plain round.

### On the predictable texts

The same B and N1 executables on the fixed conversation, JSON and prose prompts of the 2026-11-20 finding, as those
measurements sent them: one user message, thinking off; the JSON answer greedy, up to 8,192 tokens on one lane (it
writes 7,229 from a 98-token prompt) and 4,096 a lane in flight; the conversation and the prose at temperature 0.6 (top-p
0.8, top-k 20, the server's presence penalty), up to 1,200 tokens; in flight each lane its own variant of the prompt.
Those measurements sent no seed; here `round-arms` takes the texts from its prompts file (7ad07288) and seeds each
sampled lane from its rep and its lane, so a rep is a draw of its own and both arms draw the same ones. Two batches on
2026-11-30, 14:23 to 14:39, legs B N1 N1 B, 2 reps a leg, an untimed warm-up each, the pins above, no build in any leg;
16,115 KV pages in every load at 15 drafts and 16,232 at 7, the desktop at 2,646 MiB. The raw legs are in
`.scratch/778/served-predictable/`. Tokens a round are the tokens after the first over the rounds, a lane-round's in
flight; "best" is the fastest single rep.

| cell | B tok/s, mean (sd) [legs] | N1 | N1 against B (spread) | tokens a round | extended (mixed) lane-rounds | best rep, B / N1 |
|---|---|---|---|---:|---|---|
| conv, 15 drafts | 221.27 (9.75) [219.52 / 223.03] | 222.05 (9.10) [221.80 / 222.30] | +0.35% (5.91%) | 3.30 | 9.3% | 230.95 / 230.24 |
| **JSON, 15 drafts** | 797.45 (8.40) [790.75 / 804.15] | 793.67 (1.87) [792.14 / 795.20] | -0.47% (1.68%) | 13.41 | 98.5% | 804.55 (B's last leg) / 795.76 |
| prose, 15 drafts | 184.04 (4.34) [182.81 / 185.27] | 184.65 (4.38) [184.42 / 184.87] | +0.33% (3.28%) | 2.72 | 2.9% | 188.89 / 188.47 |
| conv, 7 drafts | 226.79 (15.57) [226.54 / 227.03] | 226.96 (15.66) [226.99 / 226.93] | +0.08% (9.54%) | 3.32 | - | 240.53 / 240.53 |
| JSON, 7 drafts | 534.25 (1.37) [533.07 / 535.43] | 533.48 (0.29) [533.52 / 533.45] | -0.14% (0.44%) | 7.93 | - | 535.56 / 533.76 |
| prose, 7 drafts | 179.18 (5.83) [181.97 / 176.40] | 181.88 (1.67) [181.95 / 181.82] | +1.51% (3.31%) | 2.67 | - | 183.36 / 183.36 |
| JSON x2, aggregate | 1,250.52 (16.20) [1,247.46 / 1,253.58] | 1,244.07 (16.52) [1,231.32 / 1,256.82] | -0.52% (2.04%) | 13.18 | 88.9% (5.6%) | 1,266.65 / 1,263.88 |
| JSON x4 | 1,826.87 (16.32) [1,812.88 / 1,840.87] | 1,810.91 (12.39) [1,804.56 / 1,817.27] | -0.87% (1.53%) | 12.98 / 12.90 | 81.4% (10.3%) / 80.2% (10.8%) | 1,842.74 / 1,828.61 |
| **JSON x8** | 2,138.59 (19.32) [2,135.55 / 2,141.63] | 2,144.25 (17.19) [2,144.27 / 2,144.23] | +0.26% (1.18%) | 7.94 | 0.1-0.2% (0.5-0.7%) | 2,156.29 / 2,160.25 |
| conv x8 | 902.62 (11.79) [894.76 / 910.48] | 899.25 (9.68) [903.77 / 894.73] | -0.37% (1.74%) | 3.38 | 0.0-0.1% (3.4-4.3%) | 910.59 / 904.70 |
| prose x8 | 702.95 (17.01) [706.58 / 699.32] | 708.49 (17.33) [709.51 / 707.48] | +0.79% (3.39%) | 2.68 / 2.70 | 0.0% (3.1-3.5%) | 723.81 / 724.96 |

- Every cell is inside its spread against B. The JSON answer commits what the 2026-11-20 finding read, 13.41 tokens a
  round at 15 drafts (539 rounds, 98.5% of them extended) and 7.93 at 7; on one lane it wrote one text, 7,229 tokens,
  in every rep of both arms at each window, and each sampled one-lane draw one text in both arms.
- Where 98.5% of the short rounds are extended, the extended round under N1, the one pass with the rest of the branch,
  takes about 0.11 ms longer on the GPU than under B (the mirrored legs' blocks of the same rounds, -0.04 to +0.24 ms,
  the batch's drift inside that range), against about 0.2 ms on the #683 answer's; 16.90 against 16.82 ms a round. The
  rate, 0.47% below B inside a spread of 1.68%, does not resolve it.
- The controls are wider than the earlier batches': B's last leg against its first +1.60%, +1.69% and +1.34% on the
  one-lane cells at 15 drafts, -1.03% to +1.76% in flight; on the greedy JSON answer the legs read 790.75 (B), 792.14
  and 795.20 (N1), 804.15 (B), a drift over the batch that the mirrored legs put on both arms. Every leg read the same
  SM clock (median 2,760-2,767 MHz), power (574.4-574.7 W, the card's cap) and VRAM before its load; the first started
  at 46 °C against 54-55, as in the batches above. At 7 drafts B's last leg held one slow rep, the prose's first, 170.61
  tok/s at 15.76 ms a round against 14.53-14.68 in the other seven on the same text, nothing in the 1-second GPU
  samples; without it B's prose at 7 drafts reads 182.04.

### The one pass at short windows, the bench

After the served batches, the bench of record at the windows the served JSON answer runs at (one lane, 16 columns, the
residual window on, 20 paired iterations, each shape twice, partials byte-identical first;
`.scratch/778/served/kbench-short.log`), us a layer:

| keys | two launches | one pass | change | two launches with their appends | append and one pass | change |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 35.3 / 35.4 | 39.5 / 39.5 | +11.8% / +11.7% | 41.5 / 41.5 | 47.6 / 47.6 | +14.7% / +14.6% |
| 2,048 | 35.4 / 35.4 | 39.5 / 39.5 | +11.6% / +11.6% | 41.5 / 41.5 | 45.6 / 45.6 | +9.9% / +10.0% |
| 4,096 | 59.9 / 59.9 | 64.1 / 64.6 | +6.9% / +7.9% | 70.1 / 70.6 | 70.2 / 70.8 | +0.2% / +0.2% |
| 8,192 | 80.4 / 80.3 | 79.0 / 78.7 | -1.7% / -2.0% | 88.6 / 88.6 | 86.4 / 86.5 | -2.4% / -2.3% |

Below 4,096 keys the one-pass kernel itself takes 4.2-4.7 us a layer more than the two launches, and its append
kernel 1.9 us more at 1,024 keys than the fused appends: 0.07-0.10 ms an extended round over 16 layers at 1,024-2,048
keys, about nothing at 4,096, a gain from 8,192.

### The text

- **`253440A` at 15 drafts, one lane**: all 12 reps, 4 an arm, wrote one text (sha256 `2585830edf87...`, 2,733
  tokens): N1's is N0's byte for byte, and B's too.
- Every other one-lane cell wrote one text across B, N0 and N1: at 15 drafts the conversation, the JSON answer and the
  prose (`25b5101c5dc4...`, `008ae725963e...`, `5a0f78423b7f...`); at 7 drafts the four cells (`c3b4047b96...`,
  `2ee10fdb9d...`, `d1db7b7e22...`, `8df48cf23e...`); with no speculation the four
  (`7c458fc9f456...`, `36413988ab76...`, `1a1cf79db301...`, `1b8bef76c31f...`).
- Several lanes at once wrote texts that depend on the start in every arm (above), so those cells compare rates, not
  texts. That the one pass writes the chunk loop's tokens at several lanes and in mixed rounds is the round identity
  test's (f45a4e88: its arms under `IGNIS_EXTENDED_ONE_PASS=0`, uniform and mixed, hold the reference's tokens
  exactly).

### The estimate against the measurement

#778 estimated from the served 253K figures of its time (an earlier build: extended round 35.2 ms on the GPU, the
mean 15-draft round 30.8 ms, 57% of the rounds extended); #779 its own share of it:

| at 253,440 tokens, 15 drafts, one lane | estimate | measured |
|---|---|---|
| B's extended round, GPU | 35.2 ms | 34.94 ms |
| the extended round, #779 alone (N0) | 34.2-34.3 ms (the two launches' 1,135 against 1,076 us a layer) | 34.10-34.12 ms |
| the extended round, both (N1) | about 29.9 ms | 29.47 ms |
| the one pass alone, N0 to N1 | -4.3 ms (the bench of record with its appends) | -4.64 ms |
| the mean round, B to N1 | 30.8 to about 27.7 ms (-10.1%) | 30.22 to 26.92 ms (-10.9%) |
| tok/s, N1 against B | about +11% | **+12.26%** |
| tok/s, N1 against N0 | about +10% | **+9.92%** |
| the extended round over the base round | about 1.47, then about 1.27 | 1.48 (B), 1.265 (N1), over the 7-draft load's base round |

The measured gain is a little above the estimate: the one pass saves 0.3 ms more an extended round served than on the
bench, and the base round's #779 share (about 0.4 ms) adds to it. At two and four lanes nothing was estimated served;
the bench's -25.2% and -26.5% a layer show as +9.2% and +8.7% against B (+6.8%, +5.8% against N0), the extended lanes
riding mostly in mixed rounds beside base ones.

## Finding

Observed:

- **At 253,440 tokens and 15 drafts on one lane** the branch decodes `253440A` at 288.29 tok/s against main's 256.82
  (**+12.26%**) and the chunk loop's 262.28 (**+9.92%**), the same 2,733 tokens in the same 352 rounds, byte for byte in
  all three arms: the extended round takes 29.47 ms on the GPU against 34.94 under main and 34.11 under the chunk loop,
  the mean round 26.92 ms against 30.22 and 29.59. #778's estimate was about +11% and +10%.
- At two and four lanes on soups of 253,440 tokens: +9.16% and +8.73% against main, +6.81% and +5.81% against the chunk
  loop (text for text, +8.6% to +10.8% and +5.8% to +7.3%).
- #779 alone (N0 against B) at 253,440 tokens: +2.13% at 15 drafts, +1.48% at 7 drafts (the base round 0.35 ms
  shorter) and +1.99% with no speculation (the plain round 0.39 ms shorter); #779 estimated about +1.1% and +1.4%.
- **At short context on one lane the branch is slower than main beyond the greedy cells' tight spreads**: the JSON
  answer at 15 drafts by 0.79%, of which 0.57% is the one pass (its extended rounds at under about 3,700 keys take
  about 0.2 ms more than the chunk loop's); the conversation and the prose by 0.22-0.23% at 15 drafts and 0.11-0.13%
  at 7, the prose in N0 and N1 alike (the conversation, 8.8% of whose rounds are extended at 15 drafts, 0.11% below
  N0 there), the verify round's base shape 15-35 us longer on the GPU; the JSON answer at 7 by 0.08% (spread 0.05%).
  With no speculation the short cells are within noise of main (+0.00% to +0.15%).
- With 2, 4 and 8 requests in flight at 15 drafts every cell is inside its spread against main; against the chunk
  loop the JSON answer at two in flight reads -0.35% (spread 0.22%). The JSON answer at 8 in flight aggregates
  1,596.21 tok/s against main's 1,595.41 (+0.05%, spread 0.73%).

Inferred:

- At long context the one pass pays what the kernel bench says it would, a little more served than benched (4.64
  against 4.32 ms an extended round), and #779 adds its share to every round; the extended round over the base round
  at 253,440 tokens falls from 1.48 to about 1.26-1.27, as #778 estimated (1.47 and 1.27).
- At short context a second decode of the window costs little, and the one pass loses: on the bench the one-pass
  kernel itself is 7-12% slower than the two launches below 4,096 keys and its append kernel a little slower too; the
  served extended round's 0.2 ms is about twice what the bench reads at 1,024-2,048 keys, the rest not explained.
- The branch's verify round at its base shape at short context, 0.1-0.2% longer in N0 and N1 alike, is neither the
  one pass nor its switch, and not the plain round, which is within noise of main; what in the branch's verify round
  costs it, #779's decode at 8 columns over a short window or another change, these legs do not separate.

## Implications

- By the letter of the acceptance (N1 within noise of B at short context) this is a miss: every one-lane short cell
  reads 0.1-0.8% below main, past its spread. The trade is +9.9% at 253,440 tokens against -0.57% on a short JSON
  answer from the one pass, and 0.1-0.2% on every short base round from the rest of the branch. Which path is the
  default is the owner's call; one captured graph serves every context, so a choice by context would put both paths in
  the graph (#778).
- The cost table (`spec.shape_period_ratios`) leans conservative at long context: the one-lane
  extended round costs about 1.26-1.27 times a base round at 253,440 tokens, below the uniform entries at 2 to 4 lanes
  measured at 3.5-5K tokens (1.29 to 1.363), which agrees with #778's estimate (1.27).
- On this prompt at 253,440 tokens, main decoded slower at 15 drafts than at 7 (256.82 against 264.21 tok/s), the
  branch faster (288.29 against 268.12): over different texts (2,733 and 2,269 tokens), so it is not a verdict on the
  window, but the long-context case for 15 drafts is the one pass's.
- An error detector at short context needs greedy cells: their spreads (0.04-0.12%) resolve a 0.1% change that
  sampled cells, at 20 to 40 requests, cannot.

## Limits and unknowns

- One machine: an RTX 5090 under Windows (WDDM) on a PCIe Gen 3 host; 4 reps an arm a cell in two legs, greedy only
  but for the predictable texts' seeded conversation and prose, two draws a cell (above).
- This JSON answer is less predictable than the 2026-11-20 finding's: 7.0 tokens a round at 15 drafts against 13.4,
  53% of its rounds extended against 98.5%, so the one pass's short-context cost shows here at that share; a more
  predictable answer extends more of its rounds (the predictable texts, above, against B only, with no N0).
- The GPU periods are the round timing's blocks of 256 rounds of a kind, which a cell shares with the cells before it;
  the 253K extended periods are blocks of that prompt's rounds alone, its base period is the 7-draft load's (the same
  shape, another text of the same prompt), and the short-context periods mix the contexts of a cell's text.
- Below 1,024 keys the one pass was read served only: the JSON answer's extended rounds, from 62 to about 3,700 keys,
  cost about 0.2 ms more under it, about twice what the bench reads at 1,024-2,048 keys; the rest is not explained.
- Several greedy lanes write texts that depend on the start, so the multi-lane cells compare different texts between
  reps; the text-matched comparisons rest on 1 to 3 reps a side.
- The four-lane long cell generates at most 4,096 tokens a lane; it ran 47-49% of its lane-rounds mixed and under 3%
  extended.
- Not served: the `rtx5090` profile's own context (the cells pinned 262,144), the trellis bodies, BF16 exception
  weights, sampled requests beyond the predictable texts' seeded ones, vision, and any card off compute capability 12,
  where the extended round attends on the vendored chunks and the one pass does not run.

## Follow-ups

- The one pass's cost at short context: the kernel below 4,096 keys, and the served extended round's 0.2 ms, about
  twice the bench's.
- The branch's verify round at its base shape at short context, 0.1-0.2% longer than main's: #779's decode at 8
  columns over a short window against the rest of the branch.
- The cost table at long context, served at 2 to 4 lanes.
