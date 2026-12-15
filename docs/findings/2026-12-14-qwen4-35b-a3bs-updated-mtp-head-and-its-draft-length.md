# Qwen's updated MTP head of Qwen4-35B-A3B keeps its chance past the first draft, and at a window of 7 under draft costs of 0.2 writes code and JSON about a third faster on the RTX 5090 than the 2-draft default, and a fifth faster on a rented RTX 5070 Ti and RTX 3060 at 8 rows

- Kind: experiment
- Status: current
- Observed: 2026-12-14
- Last verified: 2026-12-14
- Scope: the MTP head of `Qwen/Qwen4-35B-A3B@c93e56b8` against that of `849378c8`, in BF16 and converted (`qwen4_35b_a3b_mtp_3p0-v2.ninfer`); the four catalog files it went into; its draft length on the RTX 5090, whole and held to 16 GB, and on a rented RTX 5070 Ti (16 GB class's plan) and RTX 3060 12 GB (12 GB class's plan) under Linux, ignis `develop` at `837d0ff`
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/972,
  [the abliteration's finding](2026-12-13-huihui-ais-abliteration-of-qwen4-35b-a3b-what-it-changes-and-what-its-conversion-read.md),
  [the speed at the end of #810](2026-12-06-qwen4-35b-a3bs-speed-at-the-end-of-810.md),
  [the format](../formats/flash-next-layout.md)
- Superseded by: none
- Summary: The c93e56b8 head is taken at 0.82 past the first draft against 0.53-0.29. At 7 drafts and costs of 0.2 it writes code and JSON 36-38% faster than 2 drafts on the RTX 5090, and 21-30% on a rented 5070 Ti and 3060.

## Question

Qwen published a new MTP head for Qwen4-35B-A3B ("Update MTP weights", commits `e45bb952` and `c93e56b8` of 2026-12-07
and 2026-12-08). Does it draft better than the head the catalog's files held, does the conversion keep it, and does
it change the draft length the profiles should use?

## Evidence

**What changed upstream.** Between `849378c8` and `c93e56b8` only the README and safetensors files 31 to 33 changed,
with the same headers; the 31 `mtp.*` tensors differ, and the 1,022 other tensors compared are equal (1,012 hashed
whole, 10 sampled; 185 large ones not compared). The DFlash2 drafter's repository is unchanged since `cb9d9b2`, and
the drafter reads only the trunk's embedding, its LM head and its tapped layers, so it needs nothing.

**Acceptance in BF16** (`tools/flash-next-mtp/phase_a.py run`, the chance each draft of a chain is taken, given the
ones before it, on the converter's dense windows):

| head | 1st | 2nd | 3rd | 4th |
|---|--:|--:|--:|--:|
| `849378c8` | 0.869 | 0.533 | 0.342 | 0.288 |
| `c93e56b8` | 0.853 | 0.820 | 0.814 | 0.819 |
| `c93e56b8`, code | 0.896 | 0.870 | 0.862 | 0.865 |
| `c93e56b8`, prose | 0.809 | 0.764 | 0.753 | 0.753 |

**The conversion** (`convert_head.py run --model qwen4-35b-a3b`, 412 s on the RTX 5090; trellis at 3.0 bits, the
MoE at -18.67 dB, `verify` clean): its acceptance after quantization is 0.853, 0.821, 0.812, 0.817, against BF16's
0.853, 0.820, 0.814, 0.819, the first draft's delta -0.0002 ± 0.002.

**The files.** `ignis-artifact-file replace --part mtp=` wrote each of the four catalog files again with the new
head; `compare` against the file it replaced reads the same model hash, the same recorded hash for `text`, `ngram`,
`vision` and `dflash2`, and another for `mtp` and `record` alone, and `check` reads every part intact. The catalog
pins them at their new hub commits.

**Speed, one request** (`flash_next_mtp_bench`, the trellis `.ninfer`, 2 drafts, tok/s): speculation off 275 to 291;
the old head 306 to 343; the new one 331 to 407 (24k-token code 343 to 406, prose 341 to 407).

**The draft length** (`ignis-bench qwen4-compare`, the trellis `.ignis` file on the whole RTX 5090, `--exact-only`,
greedy answers identical to the baseline's in every run; raw tables in `.scratch/972/`). At a window of 7 and the
default costs (column 0.075, step 0.05) the chain drafts deep on prose and conversation where the head's later
drafts are not taken, and prose wrote 346 tok/s against 372 at 2 drafts. Raising both costs together, at 7 drafts:

| costs | code | JSON | conversation | prose | agent, t=0 / t=1 |
|---|--:|--:|--:|--:|--:|
| 0.075 / 0.05 | 722 | 712 | 453 | 346 | 604 / 485 |
| 0.15 | 722 | 725 | 472 | 361 | 598 / 530 |
| 0.2 | 752 | 748 | 487 | 375 | 597 / 527 |
| 0.25 | 733 | 755 | 489 | 379 | 593 / 525 |
| 0.3 | 722 | 742 | 482 | 379 | 579 / 508 |
| 0.4 | 447 | 449 | 409 | 368 | 400 / 377 |

Against the default (2 drafts, default costs) in one run, 7 drafts at 0.25: code 553 to 733, JSON 544 to 755,
conversation 450 to 489, prose 372 to 379, two requests at once 671 to 697, three 741 to 747, four 842 to 856,
recorded agent requests 490 to 593 (t=0) and 450 to 525 (t=1). The NVFP4 file, the same arms: code 574 to 736, JSON
547 to 725, conversation 436 to 454, prose 377 to 383, two to four at once +1% to +3%, agent 494 to 585 and 457 to 540.

**Past 8 rows**, the whole window verified (column cost 0, `--spec-draft-length-rows 32`, `draft_rows` 8 to 32):
two requests at once wrote 651 tok/s within 8 rows and 454 to 459 past them; three 723 against 463 to 545; four 839
against 488 to 632.

**Held to 16 GB** (`--16gb`, the `rtx-16gb` profile, 4 lanes, `draft_rows` 5 but where an arm names 8; the run
flagged VOID because one start measured another CUDA context and the starts held different n-gram rows in RAM, its
starts 0% to 6% apart): at 2 drafts, costs of 0.2 against the default wrote one request 2% to 7% faster and two to
four at once the same; 4 drafts and 7 drafts at 8 rows wrote JSON 483 and 528 tok/s against 439 at 2 but prose 296
and 291 against 315, and two requests at once 313 and 304 against 332.

**On rented cards** (`ignis-bench qwen4-compare --16gb` on an RTX 5070 Ti, `--12gb` on an RTX 3060 12 GB: each
class's profile, budget, 262,144 tokens and 4 lanes; the trellis file; `--exact-only --no-kernels --read-tokens 0
--longest-tokens 0 --long-tokens 2048 --samples 3 --at-once 2,4`; no agent requests, the recorded trace being
private; two starts a build and arm, mirrored; every run valid, its starts within 0% to 3% and nearly all under
0.5%, every answer identical to the baseline's). The 5070 Ti: a Ryzen 5 5600 host, 64 GB of RAM, PCIe 4.0 x16,
driver 595.99.02, Spain. The 3060: a Threadripper PRO 3945WX host, 251 GB of RAM, PCIe 4.0 x16, driver 615.71.09,
Utah. Both held the whole n-gram table in RAM. tok/s, at the profile's costs (0.075 / 0.05) and then at 0.2 / 0.2;
"at once" at temperature 0:

| card, arm | code | JSON | conversation | prose | 2 at once | 4 at once |
|---|--:|--:|--:|--:|--:|--:|
| 5070 Ti, no drafting | 191 | 199 | 198 | 200 | 301 | 366 |
| 5070 Ti, 2 drafts, 5 rows | 322 / 322 | 349 / 349 | 286 / 287 | 240 / 245 | 347 / 348 | 340 / 341 |
| 5070 Ti, 4 drafts, 5 rows | 371 / 374 | 402 / 410 | 290 / 303 | 226 / 243 | 345 / 346 | 340 / 340 |
| 5070 Ti, 7 drafts, 8 rows | 370 / 391 | 428 / 453 | 281 / 305 | 221 / 241 | 348 / 360 | 373 / 374 |
| 3060, no drafting | 42.0 | 43.0 | 42.7 | 43.1 | 69.5 | 91.6 |
| 3060, 2 drafts, 5 rows | 78.7 / 78.4 | 77.3 / 77.7 | 62.0 / 63.9 | 55.0 / 57.5 | 83.8 / 83.9 | 87.0 / 87.0 |
| 3060, 4 drafts, 5 rows | 89.6 / 90.6 | 87.8 / 89.0 | 61.8 / 66.5 | 52.3 / 57.1 | 83.4 / 83.8 | 86.9 / 86.6 |
| 3060, 7 drafts, 8 rows | 93.9 / 96.0 | 94.1 / 97.5 | 59.8 / 67.8 | 51.3 / 56.8 | 82.7 / 86.4 | 98.3 / 98.2 |

Costs of 0.3 against 0.2, in a second run: on the 5070 Ti at 4 drafts, 7 drafts at 5 rows and 7 at 8 rows, code
2.4-2.5% slower, JSON 0.5-0.9% slower, conversation 0.2-0.8% slower, prose 1.3-1.4% faster, at once within 1.5%; on
the 3060 at 7 drafts and 8 rows, -0.8% to +1.9%. 7 drafts at 5 rows wrote what 4 drafts write (5070 Ti, 0.2: 373,
410, 303, 243). The expert cache in VRAM: 8.32 GB with no drafting on the 5070 Ti, 7.77 GB at 2 drafts and 5 rows,
7.72 GB at 7 drafts and 8 rows; on the 3060 5.75, 5.28 and 5.23 GB; the KV pool the same on every arm (524,288 and
262,656 tokens). The 3060 read a cold 2,048-token prompt's first token in 1.20 s.

## Finding

- Observed: the new head is taken about as often at its 4th draft as at its 2nd (0.82), where the old one fell to
  0.29; the conversion keeps that within 0.002.
- Observed: past 8 rows a round costs the RTX 5090 more than its drafts add, so the default 8 rows stand.
- Observed: at the default costs a long window loses on prose and conversation; at costs of 0.2 to 0.25 a window of 7
  wins or ties everywhere measured on the RTX 5090, and from 0.3 to 0.4 it falls to one draft a round on code.
- Inferred: the head states a higher chance for its later drafts than they are taken at on prose, so the stop rule,
  priced at the measured costs, drafts past where it pays; raising the costs makes up for it. The step from 0.3 to 0.4
  is the rule's own: at a stated chance of 0.95 it continues past the first draft only below a cost of about 0.30.
- Observed: on a rented RTX 5070 Ti and RTX 3060 under their classes' plans, 7 drafts at 8 rows and costs of 0.2
  is the fastest arm on every measure of one request and of 2 and 4 at once, and the only drafting arm faster
  than no drafting four at once (+2% and +7%, where 2 drafts are 7% and 5% slower). At the profile's costs the
  wider windows lose prose and conversation against 2 drafts; 0.2 gives that back. 0.3 moves nothing by more
  than 2.5%.
- Observed: the 5090's simulated 16 GB run, where windows of 4 and 7 lost with two requests at once, was not
  borne out by the real 16 GB card: there they do not lose.

## Implications

- Every built-in profile's head drafts up to 7 at costs of 0.2 (`draft_column_cost`, `draft_step_cost`), and the
  16 and 12 GB profiles write their row budget as 8 (the owner's call of 2026-12-14, with `dgx-spark` beside the
  96 GB profile as its drafters were).
- 0.2 rather than 0.25 keeps the rule further from the step at 0.3, for cards whose rounds cost otherwise.

## Limits and unknowns

- Every speed is the RTX 5090's; the 16 GB shape is a VRAM budget on it, with its SMs, its memory's bandwidth and its
  PCIe 5.0 link, where a 5060 Ti or a 5070 Ti has a fraction of each. No SM count was simulated: ignis has no route to
  run on part of the card's SMs.
- The 16 GB run is VOID by the bench's own checks; its direction, not its numbers, is the result.
- Column and step costs were moved together; apart, they were not measured.
- The rented cards ran no agent requests, no prompt past 2,048 tokens and no window between 4 and 7 or past 7.
- The RTX 3090 (`rtx-24gb`), the RTX 5060 Ti, the RTX PRO 6000 and the DGX Spark were not measured at these values;
  neither was a host with a narrow PCIe link or too little RAM for the whole n-gram table.

## Follow-ups

- The values on a DGX Spark and a 24 GB card, with the Spark's other values
  ([GitHub #965](https://github.com/gpillon/ignis/issues/965)).
