# Qwen4-35B-A3B's trellis and NVFP4 files on an RTX 5070, an RTX 5060 Ti and an RTX 5080 at context priority 0, 50 and 100, beside an RTX 3090 and the RTX 5090's legs: the trellis file stays the default below 32 GB, and the 12 GB class drafts with the MTP head

- Kind: experiment
- Status: current
- Observed: 2026-12-09
- Last verified: 2026-12-09
- Scope: Qwen4-35B-A3B served under `--profile auto` on rented Blackwell cards under Linux, an RTX 5070 (12 GB,
  `rtx-12gb`, the trellis file), an RTX 5060 Ti 16 GB and an RTX 5080 (16 GB, `rtx-16gb`, the trellis file and the
  NVFP4 file by its path), the CI build of 853-integration at `24cb0952`; an RTX 3090 (24 GB, `rtx-24gb`, the trellis file) on the CI build of
  `b5b76425` (2026-12-08); and the RTX 5090 (PCIe Gen 3 host) under `ignis-bench qwen4-compare`, the CI build of
  `24cb0952` (`ignis-server.exe` sha256 `166df79831d9...`); hq-e8-2b
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/863, https://github.com/gpillon/ignis/issues/864,
  https://github.com/gpillon/ignis/issues/865, https://github.com/gpillon/ignis/issues/853,
  [ADR 0108](../adr/0108-qwen4-35b-a3bs-experts-are-trellis-at-3-bits-on-every-card-and-nvfp4-in-a-second-file-on-blackwell-cards-of-32-gb-and-more.md),
  [the classes tuned on the RTX 5090](2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md),
  [the NVFP4 experts offloaded, replayed](2026-12-09-qwen4-35b-a3bs-nvfp4-experts-offloaded-replayed-per-card-class.md),
  [the NVFP4 file served on the RTX 5090](2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)
- Superseded by: none
- Summary: RTX 5060 Ti and 5080, Qwen4 at 524,288 tokens: NVFP4 writes 23-27% slower alone and 31-32% four at once than trellis, first token -9% to +3%; RTX 5070 trellis writes 41% faster alone with MTP; trellis pins 27.0 GB RAM

## Question

#863 and #864 ask what Qwen4-35B-A3B gives on real cards of the 12 and 16 GB classes, where part of its experts
stays in pinned host RAM: the trellis file against the NVFP4 file at `vram.context_priority` 0, 50 and 100, the first
token at 8,192 and 65,536 tokens, writing with one and four requests, and the host RAM pinned, so that each class's
default file is chosen on the data (ADR 0108). The classes' values were tuned on the RTX 5090 held to each class's
memory ([the tuning finding](2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md)), which chose no
drafter for 12 GB on a PCIe Gen 3 host; a real card checks that too. The RTX 5090's own legs (the card shared with a
desktop, the 24 GB class, and the same tokens offloaded as device-only) are a section of their own: another
instrument, never compared across.

## Evidence

**The rented cards' instrument.** Each cell is one load of `ignis-server --profile auto --model-artifact <file>
--vram-context-priority <p>`, an empty config file, the loop guard off and no request or stream timeout, as
`ignis-bench`'s own launcher starts it; a drafter cell adds `--qwen435ba3b-spec-backend mtp
--qwen435ba3b-spec-draft-tokens 2 --qwen435ba3b-spec-draft-rows 5` (12 GB) or `--qwen435ba3b-spec-backend off`
(16 GB). The same build and instrument on each card. Each cell started twice, each start measured:

- **first token** (s): `ignis-bench small-card --cells 8192,65536 --samples 2`, two cold samples after a warm-up;
- **writing alone** (tok/s): `small-card`'s `decode.long`, four code answers up to 1,024 tokens, thinking off;
- **four at once** (tok/s): `ignis-bench replay --conc 4 --as-recorded`, four requests sent together, temperature 0,
  thinking off, up to 512 tokens each; the replies' tokens after the first over the time from the first first token
  to the last reply's end; two rounds a start, a round with a failed or retried request counting nothing;
- **host RAM pinned**: the host plan's `planned_bytes`, with the n-gram table whole in RAM on both boxes.

A cell whose load planned what an earlier cell's planned (context, experts, KV pool, lanes, drafting) was not
measured again. A cell's two starts stayed within 0.5% of each other on every measure where recorded (the RTX 5080's
NVFP4 at 50 and no-drafter cells' spreads were not kept), but four at once on the 16 GB cards: trellis at priority 50 (1.0% and 0.9%), NVFP4 at 100 (3.1% on both) and at 50 (0.7%).

The boxes:

- **RTX 5070**, 12,227 MiB, 48 SMs, 672 GB/s; its PCIe 5.0 link ran at x8 under load; an Intel
  Core Ultra 5 245K, 14 cores; 91 GB of RAM to the box; Ubuntu 24.04. VRAM budget 11.81 GB (the profile's 512 MiB of
  headroom), 4 lanes, a 4,096-token chunk.
- **RTX 5080**, 16,303 MiB, 84 SMs, 960 GB/s; PCIe 5.0 x16 under load; an Intel Core Ultra 5 250KF
  Plus, 18 cores; 64 GB of RAM to the box; Ubuntu 24.04. 4 lanes, a 2,048-token chunk, the profile's MTP head at 2
  drafts and 5 rows, a configured context of 524,288.
- **RTX 5060 Ti 16 GB**, 16,311 MiB, 36 SMs, 448 GB/s; a PCIe 5.0 x8 card on a PCIe 4.0 host, Gen 4 x8 under load; an
  AMD Ryzen 5 3600, 6 cores; 64 GB of RAM to the box; Ubuntu 24.04. The RTX 5080's profile values.

| card, file, priority | drafting | context kept (the profile's) | experts in VRAM, of all, GB | KV pool, tokens | host RAM pinned, GB | first token 8,192 / 65,536, s | writing alone, tok/s | four at once, tok/s |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| RTX 5070, trellis, 100 | none (the profile's before this finding) | 262,144 (262,144) | 5.71 / 12.13 | 262,656 | 26.98 | 1.509 / 12.55 | 145.1 | 262.3 |
| RTX 5070, trellis, 100 | MTP, 2 drafts, 5 rows | 262,144 | 5.24 / 12.13 | 262,656 | 26.98 | 1.522 / 12.61 | 204.7 | 246.1 |
| RTX 5070, trellis, 50 and 0 | | the load of 100, not measured again: the profile sizes the KV pool, so the priority is ignored | | | | | | |
| RTX 5080, trellis, 100 | MTP, the profile's | 524,288 (524,288) | 6.90 / 12.13 | 524,800 | 26.98 | 0.984 / 8.14 | 311.2 | 404.9 |
| RTX 5080, trellis, 100 | none | 524,288 | 7.45 / 12.13 | 524,800 | 26.98 | 0.968 / 8.09 | 203.4 | 439.1 |
| RTX 5080, trellis, 50 | MTP | 131,072 | 7.70 / 12.13 | 524,288 | 26.98 | 0.967 / 8.05 | 325.6 | 435.1 |
| RTX 5080, trellis, 0 | MTP | 65,536 | 8.85 / 12.13 | 262,144 | 26.98 | 0.951 / no room | 342.4 | 477.7 |
| RTX 5080, NVFP4, 100 | MTP | 524,288 | 6.60 / 18.12 | 524,800 | 32.98 | 0.915 / 7.44 | 240.3 | 278.4 |
| RTX 5080, NVFP4, 50 | MTP | 65,536 | 8.55 / 18.12 | 262,144 | 32.98 | 0.876 / no room | 281.3 | 348.0 |
| RTX 5080, NVFP4, 0 | | the load of 50, not measured again | | | | | | |
| RTX 5060 Ti, trellis, 100 | MTP, the profile's | 524,288 (524,288) | 7.29 / 12.13 | 524,800 | 26.98 | 2.212 / 18.14 | 160.9 | 188.4 |
| RTX 5060 Ti, trellis, 100 | none | 524,288 | 7.85 / 12.13 | 524,800 | 26.98 | 2.186 / 18.09 | 111.6 | 208.2 |
| RTX 5060 Ti, trellis, 50 | MTP | 131,072 | 8.10 / 12.13 | 524,288 | 26.98 | 2.159 / 17.84 | 173.7 | 209.6 |
| RTX 5060 Ti, trellis, 0 | MTP | 65,536 | 9.25 / 12.13 | 262,144 | 26.98 | 2.091 / no room | 190.2 | 243.8 |
| RTX 5060 Ti, NVFP4, 100 | MTP | 524,288 | 6.99 / 18.12 | 524,800 | 32.98 | 2.286 / 17.99 | 116.9 | 127.2 |
| RTX 5060 Ti, NVFP4, 50 | MTP | 65,536 | 8.95 / 18.12 | 262,144 | 32.98 | 2.129 / no room | 140.3 | 163.9 |
| RTX 5060 Ti, NVFP4, 0 | | the load of 50, not measured again | | | | | | |

"No room": a 65,536-token prompt does not fit a 65,536-token context. At priority 50 and 0 the 16 GB cards adapted the
context in steps of 65,536 (`model.adapt_context_step`) until the experts it kept fit. The expected hit rate the
load's plan logged: RTX 5070 0.573 (no drafter); RTX 5080 trellis 0.676, 0.741 and 0.828 at 100, 50 and 0, NVFP4
0.505 at 100; RTX 5060 Ti trellis 0.708, 0.772 and 0.856, NVFP4 0.531 and 0.651 at 100 and 50. The expert cache's split was the LRU alone everywhere (`vram.expert_lru_bytes` 12 GiB).

**The RTX 3090** (24 GB, 2026-12-08), another build and box: the CI build of `b5b76425` (Linux tarball, built for
`86;120a` as a release), `--profile auto` starting `rtx-24gb`; an
Intel Core i7-10700K, 80 GB of RAM, PCIe Gen 3 x16. It loaded 1,048,576 tokens with nothing
adapted, 8 lanes, the MTP head at 2 drafts, a KV pool of 1,246,336 tokens, past one sequence, so every expert in
VRAM (inferred: the run kept no expert-cache line). One start of
`ignis-bench small-card`: writing alone (`decode.long`) 158.4 tok/s, the first token of 8,192 tokens 2.336 s and of
65,536 tokens 20.005 s, all samples cold; the head's drafts were taken at 0.80, 1.56 a round. Not measured there:
four at once and the host RAM pinned.

### The RTX 5090's legs

`ignis-bench qwen4-compare --exact-only --no-kernels --starts 2 --at-once 4 --drafting <arm>` (#811's command),
the same `ignis-server.exe` as both builds, its own writing measures (code, JSON, conversation and prose alone, four
at once, recorded agent requests), under the GPU lock. Its figures are not the rented cards' and are compared only
within a leg.

| leg | baseline against candidate | answers, each request alone at temperature 0 | what it shows |
|---|---|---|---|
| 12 GB, trellis, no drafting | the whole card (device-only) against `--vram-budget-bytes 12884901888`, both `rtx-12gb` with 4 lanes, a KV pool of 262,656 tokens, vision on, a 4,096-token chunk | the candidate's 50 of 50 the baseline's | the same tokens offloaded (6.51 of 12.13 GB of experts on the card, 26.98 GB pinned) as device-only; timings VOID, builds ran beside |
| 16 GB, trellis, no drafting | the whole card against `--vram-budget-bytes 17179869184`, both `rtx-16gb` at 524,288 tokens, 4 lanes, vision on | 50 of 50 | the same, offloaded at 9.65 GB of experts, 26.98 GB pinned; timings VOID |
| 16 GB, NVFP4, no drafting | the same words on the NVFP4 file | 50 of 50 | the same, offloaded at 9.35 of 18.12 GB, 22.62 GB pinned with 1.17 GB of the n-gram table (the host had no room for more); timings VOID |
| the RTX 5090 shared with a desktop, NVFP4, MTP | `--model-max-context 983040` on both; the candidate `--vram-headroom-bytes 3584M`, 2 GiB more for a desktop, on a card whose desktop held about 3.3 GB | 50 of 50 | below |
| 24 GB, trellis against NVFP4, MTP | `rtx-24gb`, `--vram-budget-bytes 25769803776`, 1,048,576 tokens: the trellis file device-only against the NVFP4 file offloaded, `--qwen435ba3b-vram-expert-lru-bytes 17G` | 6 of 50, the two files being different weights | below; VOID by its own check |

**The RTX 5090 shared with a desktop.** At 983,040 tokens the NVFP4 file's expert cache held 17.56 of its 18.12 GB
with the default headroom and 15.42 GB with 2 GiB more, the KV pool 983,552 tokens in both, the host RAM pinned 19.22
and 21.35 GB (its expert pool 4.86 and 7.00 GB). With 2 GiB less cache: writing alone 8-23% slower (code 479.0 to
369.0 tok/s, prose 346.7 to 318.3, within that measure's 8.4% spread), four at once 51% slower (801.6 to 394.1), the
first token of 8,192 tokens 14% later (0.537 to 0.610 s), of 65,536 tokens 7% later (4.203 to 4.508 s, within its
7.6% spread), of the recorded agent requests 67% later (1.866 to 3.114 s). A build's two starts stayed within 7.5%
on these measures.

**The 24 GB class**, indicative only: the leg is VOID by its own check, since the NVFP4 starts held 1.17 GB of the
n-gram table and read the rest from disk, where the trellis starts held all 11.52 GB (the RTX 5090's host had no room
for both the NVFP4 expert pool and the table). The NVFP4 file, offloaded at 13.99 of 18.12 GB, against the trellis
file with every expert on the card: writing alone 17-29% slower, four at once 59% slower (789.2 against 320.8 tok/s),
the first token of 8,192 tokens 2.3 times as late (0.678 against 1.575 s, 0.58 s of it n-gram rows read from disk), of
65,536 tokens 2.2 times; a KV pool of 1,049,088 tokens against 1,748,928; host RAM pinned 22.13 against 14.36 GB.

## Finding

**Observed:**

- **The NVFP4 file loses writing at both ends of the 16 GB class.** At priority 100, both at 524,288 tokens, on the
  RTX 5080 it wrote 23% slower alone (240.3 against 311.2 tok/s) and 31% slower four at once (278.4 against 404.9),
  and gave the first token 7% sooner at 8,192 tokens and 9% sooner at 65,536; on the RTX 5060 Ti 27% slower alone
  (116.9 against 160.9) and 32% slower four at once (127.2 against 188.4), the first token 3% later at 8,192 and 1%
  sooner at 65,536. At the 65,536 tokens both keep at priority 0: 18% and 26% slower alone, 27% and 33% four at once.
  It kept 0.30 GB less cache than trellis on each card for 1.5 times the experts, and its plan expected 50.5% and
  53.1% of its reads to hit against 67.6% and 70.8%.
- **What the priority keeps on 16 GB**, on both cards: priority 100 keeps 524,288 tokens on either file; priority 50
  keeps 131,072 on the trellis file and 65,536 on the NVFP4 file; priority 0 keeps 65,536 on either. The trellis file
  wrote alone at 311, 326 and 342 tok/s on the RTX 5080 and 161, 174 and 190 on the RTX 5060 Ti at 100, 50 and 0,
  and four at once 405, 435 and 478, and 188, 210 and 244. On 12 GB every priority keeps 262,144: `rtx-12gb` sizes
  the KV pool, beside which the priority is ignored.
- **The MTP head on real cards.** On the RTX 5070 it wrote 41% faster alone (204.7 against 145.1 tok/s), 6% slower
  four at once (246.1 against 262.3), the first token within 1%, for 0.47 GB of expert cache. On the RTX 5080, against
  no drafting, 53% faster alone (311.2 against 203.4), 8% slower four at once (404.9 against 439.1), the first token
  within 2%, for 0.55 GB; on the RTX 5060 Ti 44% faster alone (160.9 against 111.6), 10% slower four at once (188.4
  against 208.2), the first token within 2%, for 0.56 GB.
- **Host RAM.** The trellis file pinned 26.98 GB on both cards, as the RTX 5090 planned it for both classes: all
  12.13 GB of experts, the n-gram table whole (11.52 GB), the KV-RAM arena, the host slots and the vision tower. The
  NVFP4 file pinned 32.98 GB on both 16 GB cards, its experts 18.12 GB.
- **The RTX 3090** serves the trellis file with every expert in VRAM at 1,048,576 tokens: 158 tok/s writing alone, the
  first token of 65,536 tokens in 20.0 s.
- **The RTX 5090's legs.** An offloaded load gave the device-only load's tokens on both files and both classes'
  budgets (50 of 50 each, no drafting); a desktop's 2 GiB more on the card cost the NVFP4 file at 983,040 tokens
  8-23% of writing alone and half of it four at once.

**Inferred:**

- **The trellis file stays the default below 32 GB** (ADR 0108). The RTX 5080 is the 16 GB class's strong end (the
  most SMs and bandwidth of the class, PCIe 5.0 x16) and the RTX 5060 Ti its weak end (36 SMs, a Gen 4 x8 link
  here); NVFP4 lost writing at both by a quarter to a third, for a first token at most a tenth sooner. Its loss is the
  bytes it streams: #864's replay has the NVFP4 cache missing 8-11 times trellis's bytes at 16 GB and 3 times at
  12 GB, so a 12 GB card has no reason to do better.
- **The 12 GB class drafts with the MTP head**, at 2 drafts and 5 rows as `rtx-16gb` does: alone it is the larger gain
  on all three cards, and from three requests the row budget steps it aside. `rtx-16gb`'s choice holds at both ends
  of its class, so one profile serves it. The RTX 5090 under a 12 GiB budget, on a PCIe
  Gen 3 host at one lane, found it within 3% of no drafting on agent requests; the real card's link, compute and
  instrument differ, and the real card is the class's.

## Implications

- `rtx-12gb` gives Qwen4-35B-A3B the MTP head at 2 drafts and a row budget of 5 (#865);
  `--qwen435ba3b-spec-backend off` turns it off for a load that serves several requests at once most of the time.
- ADR 0108's choice below 32 GB rests on this measurement, not on the RTX 5090 alone.
- A 12 or 16 GB card needs a host with about 27 GB of RAM for the trellis file and 33 GB for the NVFP4 file, beside
  the plan's 4 GiB margin, for the n-gram table to stay whole; with less, the table holds part of itself.
- At priority 0 a 16 GB card keeps 65,536 tokens of context on either file: on the trellis file, 10% and 18% more
  writing alone and 18% and 29% more four at once than at 524,288, on the RTX 5080 and the RTX 5060 Ti.

## Limits and unknowns

- One card of the 12 GB class and two of the 16 GB class, one box each, two starts a cell. No RTX 30 or RTX 40 card of 12 or 16 GB has loaded the model, so the MTP head's gain on an older card and
  an older PCIe host is not measured; the RTX 5090's Gen 3 leg suggests it may be smaller there.
- The NVFP4 file was not measured on a 12 GB card; its id and its download are refused there, and the replay is the
  only evidence.
- Writing alone is code, where drafts are taken most; prose and agent requests were not measured on the rented
  cards. Four at once is four short answers, not agent requests.
- The RTX 3090 ran another build, one start, with no four-at-once measure and no host RAM figure.
- The same tokens offloaded as device-only were checked on the RTX 5090 with no drafting; with the MTP head on the
  12 GB class's budget, not yet. The 24 GB class's comparison is VOID; the 12 and 16 GB legs' timings too.
- The RTX 5070's link ran at x8, the box's slot, not the card's x16.

## Follow-ups

- On the RTX 5090: #811's command with `--drafting mtp:rows=5` on `rtx-12gb`'s words and the candidate at
  `--vram-budget-bytes 12884901888`, for the same tokens offloaded with the head; and a start under `--profile
  rtx-12gb --vram-budget-bytes 12884901888` to record the head's plan lines on the class's budget.
- The 24 GB class's leg again on a host with room for both the NVFP4 expert pool and the n-gram table.
