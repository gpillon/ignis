# Qwen's updated MTP head of Qwen4-35B-A3B keeps its chance past the first draft, and at a window of 7 under draft costs of 0.2 writes code and JSON about a third faster on the RTX 5090 than the 2-draft default

- Kind: experiment
- Status: current
- Observed: 2026-12-14
- Last verified: 2026-12-14
- Scope: the MTP head of `Qwen/Qwen4-35B-A3B@c93e56b8` against that of `849378c8`, in BF16 and converted (`qwen4_35b_a3b_mtp_3p0-v2.ninfer`); the four catalog files it went into; its draft length on the RTX 5090, whole and held to 16 GB
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/972,
  [the abliteration's finding](2026-12-13-huihui-ais-abliteration-of-qwen4-35b-a3b-what-it-changes-and-what-its-conversion-read.md),
  [the speed at the end of #810](2026-12-06-qwen4-35b-a3bs-speed-at-the-end-of-810.md),
  [the format](../formats/flash-next-layout.md)
- Superseded by: none
- Summary: The c93e56b8 head is taken at 0.82 past the first draft against 0.53-0.29; converted, it loses nothing. At 7 drafts and costs of 0.2 it writes code, JSON and agent requests 18-35% faster on the RTX 5090 than 2 drafts.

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

## Finding

- Observed: the new head is taken about as often at its 4th draft as at its 2nd (0.82), where the old one fell to
  0.29; the conversion keeps that within 0.002.
- Observed: past 8 rows a round costs the RTX 5090 more than its drafts add, so the default 8 rows stand.
- Observed: at the default costs a long window loses on prose and conversation; at costs of 0.2 to 0.25 a window of 7
  wins or ties everywhere measured on the RTX 5090, and from 0.3 to 0.4 it falls to one draft a round on code.
- Inferred: the head states a higher chance for its later drafts than they are taken at on prose, so the stop rule,
  priced at the measured costs, drafts past where it pays; raising the costs makes up for it. The step from 0.3 to 0.4
  is the rule's own: at a stated chance of 0.95 it continues past the first draft only below a cost of about 0.30.
- Inferred: on a 16 GB card a longer window costs expert misses, so it gains less there, and loses on prose.

## Implications

- The `rtx5090`, `rtxpro6000` and `rtx-24gb` profiles' head can draft 7 at costs of 0.2; the 16 and 12 GB profiles
  keep 2 drafts, at costs of 0.2. The choice is the owner's after a run on rented cards, and ships as its own change.
- 0.2 rather than 0.25 keeps the rule further from the step at 0.3, for cards whose rounds cost otherwise.

## Limits and unknowns

- Every speed is the RTX 5090's; the 16 GB shape is a VRAM budget on it, with its SMs, its memory's bandwidth and its
  PCIe 5.0 link, where a 5060 Ti or a 5070 Ti has a fraction of each. No SM count was simulated: ignis has no route to
  run on part of the card's SMs.
- The 16 GB run is VOID by the bench's own checks; its direction, not its numbers, is the result.
- Column and step costs were moved together; apart, they were not measured.
- The 12 GB shape, the RTX 3090 and the DGX Spark were not measured.

## Follow-ups

- A run of the candidate profiles on rented RTX 5070 Ti, 5060 Ti and 3090 cards before the profiles change, tracked on
  [GitHub #972](https://github.com/gpillon/ignis/issues/972) until it has an issue of its own.
