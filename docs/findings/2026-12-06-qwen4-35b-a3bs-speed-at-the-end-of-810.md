# Qwen4-35B-A3B on the RTX 5090 at the end of #810: how much faster than the alpha's kernels, with the same KLD on the prompt route

- Kind: experiment
- Status: current
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: core / Qwen4-35B-A3B decode, first token and prompt-route quality on the RTX 5090, #810's final build against the
  build v0.11.3-alpha.1's kernels came from
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/826, https://github.com/gpillon/ignis/issues/810,
  https://github.com/gpillon/ignis/issues/811,
  [the baseline of #810](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md)
- Superseded by: none
- Summary: RTX 5090, 3-bit artifact, hq-e8-2b: #810's final build writes 37-52% faster than the alpha's kernels (300 tok/s off, 372-506 MTP alone), DFlash2 8-50% faster, new prompts' first token 30-36% sooner, the same prompt-route KLD

## Question

How much faster does Qwen4-35B-A3B write and read prompts on #810's final build than on the kernels v0.11.3-alpha.1
shipped, with each way of drafting, and does the quality of its output hold, all of #810's kernels together?

## Evidence

**The runs.** `ignis-bench qwen4-compare` (#811), the bench built at `ad4cfde5` (its crate is the final build's), two passes
under the GPU lock on a declared quiet card: no compiler at either pass's start, none between them, and neither pass is
void. Both use the whole card, a 262,144-token context, hq-e8-2b KV, chunks of 2,048, the 3-bit artifact
`qwen4_35b_a3b_trellis_3p0-v2.ninfer` with the whole n-gram table in RAM (11.52 GB) at every start, and
`--starts 2 --samples 2 --at-once 4 --agent-requests 6 --no-kernels` with the recorded agent trace
`bench/traces/reuse-191-trace.jsonl`. Each build was started twice for each way of drafting, in mirrored order. The tables and
records are in `.scratch/810/compare-826a/` and `.scratch/810/compare-826b/` (`tables.md`, `qwen4-compare.json`).

| Pass | Drafting | Baseline | Candidate |
|---|---|---|---|
| `compare-826a`, 11.5 min | off, MTP head (2 drafts) | `aa8fc41a`, sha256 `67b08bd42479` | `14f52eca`, sha256 `61db8e1e9020` |
| `compare-826b`, 5.3 min | DFlash2 (7 drafts) | `af9b7782`, sha256 `c3ae9c96db65` | `14f52eca`, sha256 `61db8e1e9020` |

- `aa8fc41a` has the kernels the alpha ships, plus #811's clock ([the baseline](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md)).
- The alpha's kernels do not draft with DFlash2. `af9b7782` is the first build that does: #815's, which already has #819's round kernels.
- `14f52eca` is #810's final build. Its changes include #819's round kernels, the n-gram rows and launch inputs taken
  off the round's path (#820, #836), the hyper-connections and experts in fewer and faster launches (#823, #824), the dense
  FP8 prompt matrices tiled (#822), the drafters' graphs and adaptive drafts (#829, #833, #834), the one-row attention split
  (#831), verify rows of the off rows' bits (#838), and the prompt's experts, attention and host work (#837).

**Alpha's kernels to the final build** (tok/s, or seconds for a first token; the starts' spread was at most 1.0% on every row
but nine, named below):

| Measure | No drafting | MTP head | DFlash2 (from `af9b7782`) |
|---|--:|--:|--:|
| writing code, alone | 215.1 to 299.9 (+39.4%) | 351.8 to 506.0 (+43.8%) | 634.4 to 772.7 (+21.8%) |
| writing JSON, alone | 217.9 to 303.5 (+39.3%) | 348.5 to 505.6 (+45.0%) | 682.2 to 733.5 (+7.5%) |
| writing conversation, alone | 216.4 to 301.4 (+39.3%) | 279.2 to 413.1 (+48.0%) | 322.2 to 430.4 (+33.6%) |
| writing prose, alone | 216.7 to 301.8 (+39.2%) | 245.4 to 372.3 (+51.7%) | 238.1 to 357.2 (+50.0%) |
| writing, 4 requests at once, temperature 0 | 557.7 to 769.7 (+38.0%) | 596.3 to 863.8 (+44.8%) | 691.3 to 807.3 (+16.8%) |
| writing, 4 requests at once, temperature 1 | 555.6 to 768.0 (+38.2%) | 565.5 to 825.6 (+46.0%) | 656.5 to 766.8 (+16.8%) |
| agent requests, server's clock, temperature 0 | 207.2 to 283.3 (+36.7%) | 307.8 to 443.1 (+43.9%) | 289.9 to 386.6 (+33.4%) |
| agent requests, server's clock, temperature 1 | 207.0 to 282.5 (+36.5%) | 283.1 to 410.4 (+45.0%) | 270.1 to 361.3 (+33.8%) |
| first token, a short prompt | 0.060 to 0.042 (-30.5%) | 0.064 to 0.043 (-32.5%) | 0.064 to 0.042 (-34.8%) |
| first token, 8,192 tokens, one request | 0.969 to 0.656 (-32.3%) | 0.999 to 0.665 (-33.5%) | 0.976 to 0.669 (-31.5%) |
| first token, 8,192 tokens, 4 requests at once | 2.443 to 1.631 (-33.2%) | 2.533 to 1.643 (-35.1%) | 2.452 to 1.648 (-32.8%) |
| first token, 65,536 tokens, one request | 7.830 to 5.181 (-33.8%) | 8.151 to 5.200 (-36.2%) | 7.905 to 5.231 (-33.8%) |
| first token, agent requests | 3.355 to 2.216 (-34.0%) | 3.474 to 2.229 (-35.8%) | 3.372 to 2.240 (-33.6%) |
| first token, agent requests sent again, prompts reused | 0.137 to 0.080 (-42.0%) | 0.102 to 0.079 (-22.5%) | 0.272 to 0.138 (-49.3%) |

The nine rows whose spread passed 1.0% (baseline, final):

- the short prompt's first token: no drafting 0.0% and 5.3%, MTP 1.4% and 1.5%, DFlash2 1.9% and 2.5%;
- the reused prompts' first token: no drafting 0.6% and 2.5%, MTP 1.9% and 0.3%, DFlash2 3.4% and 11.8%;
- DFlash2's code alone (2.2% and 0.0%), its four requests at temperature 1 (2.6% and 0.5%) and its 8,192-token first
  token alone (0.1% and 1.3%).

**Drafts committed.** The MTP head commits about as many tokens a round on both builds: 2.57 against 2.62 on code, 1.78
against 1.80 on prose, 2.40 against 2.42 on the agent requests. DFlash2 commits 5.12 against 5.20 on code and 4.81 against 5.45
on JSON: it verifies fewer drafts a round since #829 and #834, and each further draft it verifies is taken more often (its
seventh 0.61 of the time on code against 0.40).

**Where the first token's time goes.** The bench's budget of the 8,192-token prompt under MTP goes from 999 ms to 665 ms:
958 to 632 ms of GPU work, and the GPU idle 41 to 33 ms of it.

**Quality, all of #810's kernels together.** #821's throwaway runner, `qwen4_821_emulation_gpu`, ran #804's quality set
under hq-e8-2b once, with no weight rewritten, built at `14f52eca`. The set is the 2,048-token windows of 11 domains and
the 8,192-token windows of 2, 197,440 positions, each read against the BF16 reference's top 64 logits. The baseline is
#821's run of the same runner at `a69c7cab`. Both logs are in `.scratch/810/quality-826/` (`cand-hq.log`,
`none-hq.log`). Between `aa8fc41a` and `a69c7cab`
only #819's round kernels changed what a load computes, and they act on rounds of 1 to 8 rows with the same bits. #819's
piece 5 reads the router's logits with coherent loads, and moves no bit either. The runner's prompt route therefore reads
the alpha's.

Every result line of the two logs is the same, to the sixth digit of KLD and the fifth of top-1:

- over all positions, KLD 0.05811 and top-1 91.06% on both;
- each domain's KLD ratio 1.0000;
- the teacher-forced agreement 0.9804 on both.

## Finding

Observed:

- #810's final build writes 36.5-39.4% faster than the alpha's kernels with no drafting, at about 300 tok/s alone and 770 at
  four requests at once.
- With the MTP head it writes 43.8-51.7% faster: 506 tok/s on code, 372 on prose and 443 on the agent requests.
- It reads a new prompt 30-36% sooner at every length measured, from a short one to 65,536 tokens: 8,192 tokens in 0.66 s
  alone, 65,536 tokens in 5.2 s. A prompt sent again, its prefix reused, gets its first token 22-49% sooner.
- DFlash2 writes 7.5-50% faster than on the first build that had it, which already had #819's kernels.
- On the prompt route, the quality rule passes all of #810's kernels together. The output is the same as the alpha's
  to every printed digit, so each domain's ratio is 1.0000.

Observed, the final build alone (its MTP and DFlash2 figures are from two passes started 6 minutes apart):

- On the recorded agent requests, the MTP head is still faster than DFlash2: 443 against 387 tok/s at temperature 0, and
  410 against 361 at 1.
- DFlash2 writes code at 1.53 times the head's rate and JSON at 1.45 times.
- On prose it writes at 357 tok/s, against 302 with no drafting.
- At four requests at once it writes 807 tok/s, between no drafting's 770 and the head's 864.

Inferred:

- The first-token gains are the same with every drafter, so they come from the prompt route (#822, #837), not from
  drafting.
- The writing gains without drafting come from the round's kernels and its launch: the same rows, fewer and faster
  launches.

## Implications

The MTP head stays Qwen4-35B-A3B's default drafter on the RTX 5090: it is still the faster one on agent requests, the
criterion ADR 0110 chose it by. The kernels #810 kept move no bit on the prompt route.

## Limits and unknowns

- **One pass each, two starts a build.** The DFlash2 arm's baseline is not the alpha's kernels, so its gain understates
  the whole one.
- **`aa8fc41a` is the alpha's kernels, not the whole alpha.** It lacks the host-side KV-RAM write ahead (#828) that
  v0.11.3-alpha.1 also ships and the final build has, so the rows of prompts sent again may owe part of their gain to it.
  Between the two, the alpha changed no Qwen4-35B-A3B kernel.
- **Not measured here:** two, three and eight requests at once, a 16 GB budget, BF16 KV, Flash-Next and the 27B.
- **The quality run covers the prompt route only.** Its runner reads each window's logits in chunks of 2,048, so it does
  not cover decode and verify rounds, where several of #810's changes act:
  - #819, #823 and #824 hold the same bits;
  - #831's one-row attention split moves Qwen4-35B-A3B's decode bits on purpose;
  - #838 does the same to hq verify rows.

  These were gated by bit identity against their own reference (ADR 0056) and by the served text, not by KLD. A decode-route
  KLD against the alpha is not measured.
- **The baseline's quality log is #821's** (`a69c7cab`), not a run at `aa8fc41a`. It stands for the alpha's prompt route by
  the reading of the changes between the two builds, above.

## Follow-ups

- #826 stays open for what this run did not do:
  - Flash-Next's quality checks over the kernels that move its numbers;
  - the 27B's checks;
  - the owner's NVFP4 decision in ADR 0108;
  - the decode-route quality above;
  - two, three and eight requests, and a 16 GB budget.
