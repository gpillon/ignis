# Qwen4-35B-A3B's dense FP8 matrices on fewer bits, a screened head and tensor cores at eight rows, each against its gate before any kernel: a 6-bit form made at load keeps the quality rule and a 4-bit one does not, the screened head reaches no reader as it does today, and eight-row tensor cores change DFlash2's text with drafting

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the dense FP8 row-scale matrices of Qwen4-35B-A3B's decode round (the GDN input projections, the
  head, the attention, PLE, GDN output, indexer and shared-expert projections), their formats and routes
- Topic: flash-next
- Related: [GitHub #821](https://github.com/gpillon/ignis/issues/821), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [GitHub #804](https://github.com/gpillon/ignis/issues/804), [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md),
  [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md),
  [phase 1: the same bits cannot go faster](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-in-decode.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B: 6-bit forms of the dense FP8 matrices made at load keep ADR 0082's hq-e8-2b rule (KLD 1.02x, top-1 -0.13 to -0.21 points), 4.5 bits fails it on the head alone; a screened head and 8-row tensor cores fail their gates

## Question

Phase 1 found that no kernel keeps the bits of these 1,953 MB a round and is faster; the floor at the card's
bandwidth is 1,090 us a round. Spec #810 allows what keeps its quality rule: formats derived at load from the
published FP8, other arithmetic. Three candidates, each checked against its own gate before a kernel is written:
(a) fewer bytes, a 4- or 6-bit form per row block made at load; (b) the head as a screen on fewer bits and an exact
pass on its candidates; (c) tensor cores at DFlash2's eight verify rows.

## Evidence

**a. Fewer bytes, made at load.** Three forms of each row block's E4M3 codes, every value of each a value of E4M3 times
the same row scale, so the codes can be requantized at load and written back as E4M3 codes before the upload, and
today's kernels then compute what a kernel of the smaller form would, if it decodes to the same fp32 values and sums
in today's order (the emulation; `[821 emulate]` counts every rewritten code):
- **f6**: E2M3 codes and a power-of-two shift per 32 codes (6.25 bits a weight, 22% fewer bytes): the block's top
  three binades keep their three mantissa bits, the values below them a uniform step of 2^(E-5), E the block's top
  binade. 27.6% of the 1.95 G codes change, none inexact.
- **f6b16**: the same per 16 codes (a 4-bit shift, 6.25 bits): 23.4% change, none inexact.
- **f4**: E2M1 codes and a scale of {1, 1.25, 1.5} x 2^k per 16 codes, the block's least squared error (4.5 bits,
  44% fewer bytes). On the head 75.7% change; 0.07% (346,037 codes of tiny blocks) are not E4M3 values and were
  rounded to E4M3, the emulation's only inexact codes.

#804's quality set (`references/test2048`, 66 windows of 2,048 tokens in 11 domains, and `long8192`, 8 windows in 2),
teacher-forced through the engine's prefill, 8,192-token context, every expert on the card; first on hq-e8-2b KV
against today's run on the same build (ADR 0082's rule for a served route: the top-64 KLD over every position at
most 1.05 times today's, top-1 within 0.5 points), then on BF16 KV what passes (#796's rule). Today's run reproduces #796's
figures (2,048 windows as BF16, long code 0.0403 and prose 0.0526).

| Variant (hq-e8-2b KV) | codes changed | fewer bytes | worst domain KLD ratio | worst domain top-1 | pooled KLD ratio 2,048 / 8,192 | verdict |
|---|--:|--:|---|---|---|---|
| f6, all four families (1,952 MB) | 27.6% | 427 MB (22%) | 1.047 (prose, 2,048) | -0.59 (en) | 1.017 / 1.033 | pooled: KLD 1.021, top-1 -0.21: **pass**; per domain: top-1 of en and zh past 0.5 |
| f6b16, all four families | 23.4% | 427 MB (22%) | 1.049 (prose, 2,048) | -0.71 (en, whose KLD moved 1.0001x) | 1.022 / 1.014 | pooled: KLD 1.020, top-1 -0.13: **pass**; per domain: top-1 of en and zh past 0.5 |
| f4, the head alone (509 MB) | 75.7% | 223 MB (44% of the head) | 1.452 (prose, 2,048) | -4.81 (prose) | 1.202 / 1.281 | pooled: KLD 1.223, top-1 -2.19: **fail** |

On BF16 KV, #796's rule for f6b16 on all four families (each domain's KLD at most the converter's quantized figure
plus the larger of 0.01 nats and 10%, teacher-forced agreement at least 0.95): agreement 0.9804, today's; every
domain under its limit, the closest `it` (0.0698 against 0.0760) and the long code windows (0.0291 against 0.0381,
today's 0.0282). **Pass.**

The 1.05 and the 0.5 points are read on the mean over every position of the set with top-1 beside it, as
`docs/agents/testing/gate.md` runs ADR 0082's KLD leg ("each entry the route serves" is a catalog entry); read per
domain, both 6-bit forms fail on two domains' top-1 while their KLD passes in every domain, and en's top-1 moves 0.71
points under f6b16 at a KLD ratio of 1.0001 while de's rises 0.37 to 0.51: a domain of 8,188 positions moves its top-1
by that much for any change of the weights. f4 was not run on the GDN input projections or the rest: the head, the
smallest family, alone takes the pooled KLD 22% past today's and top-1 2.2 points down, four times the margin on
each. The 6-bit forms were not run family by family: the union of all four passes, and that each family alone passes
is inferred, not run (the singles queued were displaced by the card's other runs and are owed as information).

**The kernel the emulation stands for.** A f6b16 GEMV in #580's decode GEMV candidates bench, set to the GDN layer of
Qwen4-35B-A3B (two output rows a warp, every plane load of the warp's rows before its first multiply-add, lane l's
16-code chunks l, l + 32, ... in order): the planes are 4-bit and 2-bit fields of each 6-bit code and the 4-bit shift
of each chunk, 12.5 bytes a chunk against 16; each code is decoded to fp32 by building the float's bits (the
exponent from the chunk's shift, so a chunk of tiny values needs no other path), then the 16 products in today's
order. On 4 layers of the bench's synthetic weights requantized to f6b16 values (none the form could not hold), its
BF16 and fp32 outputs are today's and the paired form's bit for bit at 1, 3 and 8 rows, both projections (`same`
yes, 0.00% of fp32 outputs apart; the bench writes fp32 and BF16 outputs by turns into the same buffers, so a kernel
that wrote nothing would not read as today's). Numerics only: no time was taken.

**b. The head screened on fewer bits, an exact pass on its candidates.** Read, not run: every reader of lm_head's whole
row on Qwen4-35B-A3B's program, and what a screen gives it.

| Reader | What it reads | With a screen |
|---|---|---|
| greedy draw (decode, prefill's last token, `ninfer::ops::sample` at temperature 0) | the least id of the row's maximum | today's only if the screen's candidates hold the maximum |
| sampled draw | the 20 largest logits after the presence and frequency penalties (top_k clamped to 20; top_p and min_p over those) | today's only if the candidates hold the top 20 of the penalized row; a penalty pulls in tokens further down the raw ranking |
| verify accept (`verify.h`) | the argmax of every verify row, the vendored accept with each lane's sampling | as the draws |
| MTP and DFlash2 drafts | the argmax of the trunk's lm_head on the head's or drafter's state | as the greedy draw |
| permitted-set rounds (eager) | the row under the mask | a permitted token can sit anywhere in the ranking: the whole row |
| `span_logits` (#804's quality test, the KLD gate) and `out_logits` (ADR 0056's drift tests, the near-tie margin) | the whole row | the whole row: the exact head |
| logprobs, top_logprobs | not served (#288) | none |

A screen whose candidates provably hold the maximum (or the top 20) needs a bound on the screen's error per logit; the
only bounds that need no data at run time (the per-row error norm of the 4-bit copy times the activation's norm, or the
sum of its per-weight errors times |x|) are about sqrt(2048) = 45 times the typical error, so they keep most of the
vocabulary; a fixed top-N has no such bound and moves a pick whenever the true maximum falls outside N. And the screen is a second copy: a 4.5-bit copy of the head is 286 MB beside the 509 MB FP8 head the
exact pass reads, so the room for conversations shrinks by it. **Dropped**: no reader of the row is guaranteed today's
result, and it adds VRAM.

**c. Tensor cores at eight rows.** Emulated with the route that exists: a throwaway kernel build in which every
8-row call of the dense FP8 projections (fp8_linear's single and SwiGLU calls, the GDN and attention projections, the
head) takes the BF16 tensor-core kernel that calls past 8 rows take (codes widened exactly, fp32 accumulation), and the
GDN chain and the attention half, whose projections are GEMVs, leave 8-row calls to the general routes; 1 to 7 rows,
the mixes and the MoE unchanged. A control build (c0) moves only the chain and the half, the projections still on the
GEMV. On Qwen4-35B-A3B, ADR 0056's two tests that hold rounds of exactly 8 rows:

| Test | today's routes (control c0) | 8-row projections on tensor cores |
|---|---|---|
| DFlash2's own drafts keep none's text and state (BF16 KV), 1 / 2 / 4 lanes sharing 8 rows | pass | 1 and 2 lanes pass; **4 lanes: the drafts changed the committed text** (lane 0 at token 37) |
| the default budget's 8-row rounds, teacher-forced against spec-off (BF16, 2 lanes x 4 columns) | 44 rows compared, drift max 29.5 ulps, median 7.2 (#806's figures to the digit) | **20 rows compared** (at least 39 required; the test stops there, before it names the lanes that left) |

What it breaks: a route picked by the round's row count makes a lane's arithmetic depend on its neighbours. With
DFlash2 at four lanes the round holds 8 rows while every lane drafts, and 6 once a lane finishes and the rest take
a window of 1 (window(3) = 1); without drafts the same text runs at 8 rows to the end, so the two commit different
text where today's dense projections, the same bits at 1 to 8 rows, keep them equal. By the same mechanism (not run),
a request decoded with drafting off in a round of 8 lanes would part from the same request with fewer. Tensor cores at
every width from 1 to 8 rows would keep the width invariance, but phase 1's bench put them 3.8% slower at one row
(25.01 against 24.09 us a GDN layer) and they move every round's bits (#810's quality rule on both formats).
**Dropped** in the form #821 names (8 rows only).

## Finding

Observed: (a) both 6-bit forms made at load from the FP8 codes, 22% fewer bytes (427 of the 1,953 MB a round, 238 of
the 1,090 us floor), keep ADR 0082's rule for a served route on hq-e8-2b over every position of #804's set (KLD 1.020 to
1.021 times today's, top-1 0.13 to 0.21 points down), and f6b16 keeps #796's rule on BF16 KV in every domain; the
4.5-bit form fails ADR 0082's rule on the head alone (KLD 1.22 times, top-1 2.2 points down). (b) No reader of the head's whole row gets today's result from a screen
and an exact pass without a sound bound on the screen, and the screen's copy adds VRAM. (c) With the dense projections'
8-row calls on tensor cores, DFlash2's own drafts change the text it commits at four lanes (BF16 KV) and ADR 0056's
8-row teacher-forced cell keeps 20 rows of the 39 it needs; today's routes pass both.

Inferred: in (c), a lane whose round is 8 rows at one moment and 6 at another (four DFlash2 lanes, one finishing first,
`window(3) = 1`) computes its projections by two routes, so its text depends on its neighbours' progress; one lane
(always 8 rows) and two lanes (2 x 4, then 1 x 8) never leave the tensor-core route, and they passed.

## Implications

- #821's candidate is a 6-bit form of these matrices, f6b16 the one that fits the GEMV: a lane's 16-code chunk carries
  its own shift. It passed its quality gate, read over every position; a kernel is kept only if it is faster, and no timing may be taken on a
  shared card. The speed gate, written before its run: the f6b16 GEMV goes on only if, in the candidates bench (cold
  weights, interleaved replays, Qwen4-35B-A3B's GDN layer, a quiet card, no compiler running), it computes `paired`'s
  bits on the f6b16-requantized codes (it does: above) and takes the GDN layer's two projections at least 10% less
  time than `paired` at one and three rows, and more at no row count up to 8 (the bytes allow at most 22%). That run
  is owed to a quiet card. Its decode costs about eight instructions a code by its source, where today's converts
  two codes in one; if it loses for that, a decode that builds E4M3 bytes four at a time for the hardware conversion
  is the next form to try.
- The VRAM comes back (427 MB) only when every reader of a matrix reads the 6-bit form: the decode GEMV forms, the
  GDN chain's and the attention half's projections, the head (which the MTP head and the DFlash2 drafter read too),
  the shared expert, and the tensor-core route past 8 rows that prefill takes (#822's kernels). A 6-bit copy kept
  beside the FP8 one would add 1.5 GB and shrink the room for conversations, which #810 forbids.
- The bits move: on Flash-Next such a kernel stays off until #826; the 27B keeps its FP8 exception matrices as they are.
- (b) and (c) are dropped. (c)'s drop covers any route chosen by a round's row count; tensor cores at every width from
  1 to 8 rows keep the width invariance and remain an option for the owner (3.8% slower at one row in phase 1's
  bench, every round's bits moved).
- For the owner: ADR 0082's 1.05 and 0.5 points read per domain fail both 6-bit forms on two domains' top-1.

## The speed gate, run

Run on 2026-12-05 under the GPU lock, the candidates bench as the gate above names it (`--replays 25 --only paired,f6b16`); a compiler may have been
running elsewhere on the host, so the figures are a reading, not a quiet-card measurement. Microseconds a GDN layer for its two projections, cold weights:

| rows | today | paired | f6b16 | f6b16 against paired |
|---:|---:|---:|---:|---:|
| 1 | 32.95 | 24.02 | 23.49 | 2.2% less |
| 3 | 40.05 | 26.15 | 26.67 | 2.0% more |
| 8 | 54.30 | 31.05 | 36.56 | 17.7% more |

f6b16 computes `paired`'s bits on its requantized codes at 1, 3 and 8 rows, and fails the gate: it is not 10% faster at one and three rows, and it is
slower at three and eight. So no 6-bit kernel is built, and #821 changes no product code. The next form named above (E4M3 bytes built four at a time) is
not tried: the bytes allow at most 22% on these projections, about 6% of a written token at best, before the quality cost the per-domain reading leaves open.

## Limits and unknowns

- #804's set is teacher-forced through prefill; the 6-bit values are the same in decode, and every route widens
  the codes exactly, so the decode routes see the same weights. One reference set: 197,440 positions in 13 domains.
- The 6-bit forms were not run family by family and f4 was not run on the GDN input projections or the rest.
- The 6-bit kernel's time is unmeasured, and its numerics were checked on synthetic weights only. A decode that
  builds E4M3 bytes instead of floats would need another path for chunks whose largest code is under 2^-1 (their
  values fall in E4M3's subnormals); how many the artifact holds was not counted.
- (c) ran the existing tensor-core kernel (128-token tiles); a kernel shaped for 8 rows sums in its own order, but the
  mechanism does not depend on the kernel. (b) is a reading; the bound's looseness is an estimate.

## Follow-ups

- Raw logs, the emulation patch (`emu/emulation.patch`), the gate c patch (`gatec/apply.py`), the judge
  (`emu/judge.py`) and the bench with the f6b16 candidate (`f6/bench_f6.cu`, built as `f6/ignis_kernel_fp8_gemv_f6.exe`):
  `.scratch/821/` in the worktree that ran them.
