# Qwen4-35B-A3B tuned on the RTX 5090 held to a 12 and a 16 GB card's memory: each class keeps its context with part of its experts in host RAM, the values of `rtx-12gb` and `rtx-16gb` chosen, and the expert cache's floor measured at 3.5 GiB

- Kind: experiment
- Status: corrected
- Observed: 2026-12-09
- Last verified: 2026-12-09
- Scope: Qwen4-35B-A3B's trellis file served on the RTX 5090 (PCIe Gen 3 host) under explicit VRAM budgets of 12 GiB
  and 16 GiB (`--vram-budget-bytes 12884901888` and `17179869184`), a 12 and a 16 GB card's whole memory, CUDA
  context included; the CI build of 853-integration at `5acd2dd5` (`ignis-server.exe` sha256 `3f94020b6670...`), whose
  `rtx-12gb` and `rtx-16gb` have no Qwen4 section yet, so each run names the class's values as words; hq-e8-2b
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/863, https://github.com/gpillon/ignis/issues/853,
  https://github.com/gpillon/ignis/issues/811, https://github.com/gpillon/ignis/issues/855,
  https://github.com/gpillon/ignis/issues/857, https://github.com/gpillon/ignis/issues/817,
  [the expert cache's split replayed](2026-12-08-qwen4-35b-a3bs-expert-cache-split-replayed-on-its-recorded-routing.md),
  [the NVFP4 file served](2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)
- Superseded by: none
- Corrected by: [the RTX 5070's MTP head](2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md#finding)
- Summary: RTX 5090 at 12/16 GiB, Qwen4 trellis: 262,144/524,288 tokens kept, 6.5/9.1 of 12.1 GB experts in VRAM, 27.0 GB host RAM; MTP on both (12 GB's from an RTX 5070), chunk 4,096/2,048; floor 3.5 GiB, half device-only writing

## Question

#863's: what should `rtx-12gb` and `rtx-16gb` give Qwen4-35B-A3B, whose 12.1 GB of trellis experts a 12 or 16 GB card
cannot hold beside the rest? The spec keeps the context (`context_priority` 100: 262,144 and 524,288 tokens) and asks
for the lanes, the prompt chunk, the drafter, vision and the LRU tuned on simulated budgets on the RTX 5090; the
classes' measurement runs on rented Blackwell cards of 12 and 16 GB (the owner, 2026-12-09), so every figure here is
simulated tuning. A review asked the expert cache's floor, 4 GiB and scaled from Flash-Next's, to be set from a
measurement.

## Evidence

**Budgets.** Each class is its card's whole memory, as `rtx-24gb`'s 24 GiB (#862); a real card's budget is its free
memory at the start less the headroom, and the CUDA context of a real RTX 3060 12 GB under Linux is 114 MB against
the RTX 5090's 452 MB. On this branch the expert cache moves byte for byte with the budget, so the smallest budget that
holds the floor is the class's memory less what its cache has past the floor (`runtime`'s test of both classes).

**Each class's load** at its chosen values (the plan and host plan lines):

| | 12 GB (`rtx-12gb`) | 16 GB (`rtx-16gb`) |
|---|--:|--:|
| context, lanes, drafter, chunk | 262,144, 4, none, 4,096 | 524,288, 4, MTP at 2 drafts and 5 rows, 2,048 |
| KV pool | 262,656 tokens, 0.92 GB (named) | 524,800 tokens, 2.03 GB (the offloaded default) |
| weights / the program's scratch | 2.85 / 1.20 GB | 3.21 (the MTP head's 0.36 among them) / 1.44 GB |
| expert cache, of 12,130,058,240 bytes | 6,510,424,592 (53.7%) | 9,092,060,944 (75.0%) |
| smallest budget that holds the 3.5 GiB floor | 10,132,573,680 (9.44 GiB) | 11,845,904,624 (11.03 GiB) |
| host RAM planned, n-gram table whole | 26,975,311,872 | 26,984,230,912 |

The host plan of each: the expert pool 12,130,058,240 (every expert, pinned: the LRU fixes nothing), the n-gram table
11,520,258,048, the KV-RAM arena 2 GiB, eight host slots 0.61-0.62 GB, the vision tower 0.48 GB and its pool 16.8 MB,
two 64 MiB staging buffers; the margin, 4 GiB, comes on top. A host with 31.3 GB available holds it all; the n-gram
table takes what is left, so below about 19.8 GB the start is refused. A 24 or 32 GB card pins none of the expert pool.

**Tuning legs** (`ignis-bench qwen4-compare --exact-only --no-kernels --starts 2 --at-once 4`, #811's command, under
the GPU lock; legs 2 and 4 run the same server as both builds, mirrored, so their differences are one value's):

| leg | what differs | writing alone: code / JSON / conversation / prose, tok/s | 4 at once, temp. 0 | first token: 8,192 / 65,536 / agent / agent sent again, s | expert cache |
|---|---|--:|--:|--:|--:|
| leg 1, 12 GiB, 1 lane, 2,048 | no drafter | 219.7 / 264.5 / 263.2 / 268.5 | 503 | 0.866 / 6.159 / 5.296 / 0.125 | 7.06 GB |
| | MTP, 2 drafts | 224.6 / 303.5 / 252.0 / 257.2 | 503 | 0.879 / 6.178 / 5.769 / 0.128 | 6.59 GB |
| leg 2, 12 GiB, 4 lanes, pool of one sequence, no drafter | chunk 2,048 | 216.2 / 260.8 / 257.9 / 265.0 | 228.2 | 0.910 / 6.200 / 5.501 / 2.241 | 6.81 GB |
| | chunk 4,096 | 206.5 / 253.4 / 248.9 / 257.6 | 216.9 | 0.719 / 5.302 / 3.394 / 1.417 | 6.51 GB |
| leg 3, 12 GiB, 4 lanes, 4,096, no drafter, one build | the default pool, 524,288 tokens | 174.5 / 224.2 / 212.0 / 231.2 | 175.0 | 0.786 / 5.615 / 3.909 / 1.613 | 5.59 GB |
| leg 4, 16 GiB, 4 lanes, MTP at 5 rows | chunk 2,048 | 376.7 / 432.4 / 367.3 / 335.9 | 366.1 | 0.729 / 5.403 / 3.375 / 0.146 | 9.09 GB |
| | chunk 4,096 | 351.3 / 423.6 / 361.1 / 328.3 | 320.5 | 0.673 / 4.986 / 2.484 / 0.127 | 8.79 GB |

At one lane, every row that sends a second request while one is served got 503, every lane in use. Agent requests
written at the server's clock, temperature 0: leg 1 210.5 (none) and 214.2 (MTP), temperature 1 207.1 and 200.5. A
short request's longest wait between tokens while 65,536 are read: leg 2 0.215 s at 2,048 and 0.357 s at 4,096; leg 4
0.199 and 0.342 s, where its first token went from 0.195 to 0.434 s. A build's two starts stay within 4.4% of each
other on the table's rows but leg 1's agent requests sent again (16%); leg 2's short request while 65,536 are read
spread 25%. Answers, each request alone at temperature 0: every build matched its first start's, the MTP head no
drafting's (50 of 50), the 4,096-token chunk the 2,048-token one's (50 of 50).

**Re-sent agent prompts at 12 GB on 4 lanes** got their first token in 1.4-2.2 s, against 0.13 s at one lane and
0.15 s at 16 GB on 4 lanes, the largest difference in the 12 GB legs: three of the six resumed only a 16,384-19,520-
token prefix on the device, where one lane resumed their checkpoints of 101,238 tokens (from KV-disk), 24,797 and
46,919 (from KV-RAM); at 16 GB on 4 lanes the first of them also fell back to 19,520 and the other two resumed from
KV-disk.

**The floor** (`--vram-allow-expert-cache-below-floor true`, the 12 GB class's shape: 262,144 tokens, 4 lanes, a
4,096-token chunk, no drafter, the offloaded pool's default, vision on in host RAM; the budget set to each cache plus
the 7,274,450,416 bytes of the other lines; three code prompts written alone at temperature 0 to 512 tokens, streamed,
the tokens a second between the first and last token, their mean):

| expert cache | device-only, 12.13 GB | 5.61 GB | 4.97 GB | 3.98 GB | 2.98 GB | 1.98 GB | 0.98 GB |
|---|--:|--:|--:|--:|--:|--:|--:|
| writing alone, tok/s | 304.6 | 192.7 | 183.6 | 159.1 | 132.4 | 104.6 | 75.3 |
| of device-only | 100% | 63% | 60% | 52% | 43% | 34% | 25% |

Below 5 GB the speed falls by about 27 tokens a second a GB of cache, a straight line with no cliff. Half the
device-only speed, where moving experts costs a token as much as the model's own work, falls at about 3.72 GB
(3.47 GiB), rounded up to 3.5 GiB (3,758,096,384 bytes). #855's replay of the recorded routing agrees in shape: 96.4%
of an expert's reads hit at 5.63 GB, 88.4% at 2.89 GB.

## Finding

**Observed**:

- **Both classes load with nothing adapted** at their context, on the RTX 5090 held to their memory, their caches
  2.56 GiB (12 GB) and 4.97 GiB (16 GB) past the floor.
- **12 GB, the drafter.** At one lane the MTP head wrote the agent requests within 3% of none, either way, got their
  first token 9% later and took 0.47 GB of cache, which every lane pays. (2026-12-09, corrected: on a real RTX 5070
  at 4 lanes the head wrote code 41% faster alone and 6% slower four at once, and `rtx-12gb` drafts with it: [the rented cards](2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md#finding).)
- **12 GB, the lanes.** One lane answers a second request at once with 503; three lanes more cost the cache 0.25 GB.
- **12 GB, the KV pool.** The default's second sequence took 0.92 GB of cache: 10-15% slower writing, an agent
  request's first token 15% later, than a pool of one sequence.
- **12 GB, the chunk.** 4,096 tokens gave the first token 21% sooner at 8,192 tokens, 14% at 65,536 and 38% on agent
  requests, for 3-5% of writing and a short request's longest wait between tokens 0.22 to 0.36 s.
- **16 GB, the chunk.** 4,096 tokens gave 7-8% of the first token (26% on agent requests) for 2-7% of writing alone,
  12% four at once, and a short request's wait while 65,536 are read 0.20 to 0.34 s.
- **Vision on** in host RAM takes no VRAM in either plan; the LRU past every expert (#855) fixes nothing, and the
  expert pool holds every expert, pinned.
- **The floor sweep**: below 5 GB of cache the writing speed falls by about 27 tokens a second a GB, a straight line
  with no cliff, and crosses half the device-only speed at about 3.72 GB (3.47 GiB).

**Inferred**:

- **Why the larger chunk gives the first token sooner**: a chunk reads the experts it misses from host RAM once for
  its tokens, so twice the tokens would halve that cost a token. Not measured apart from the chunk's other costs.
- **What the room past the floor holds**: on a real card, its desktop, the headroom and a CUDA context unlike the
  RTX 5090's. No real 12 or 16 GB card was measured.
- **The half-speed rule**: at half the device-only speed, moving experts costs a token about as much as the model's
  own work; the floor is set there, rounded up to half a GiB.
- **#855's 12 GB budget at 1,048,576 tokens** (2.89 GB of cache) would write about 130 tokens a second, read off
  this curve, not served.

## Implications

- **`rtx-12gb`** gives Qwen4-35B-A3B 262,144 tokens at `vram.context_priority` 100, 4 lanes, no drafter (2026-12-09,
  corrected: the MTP head at 2 drafts and 5 rows, [the rented cards](2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md#finding)), a 4,096-token
  chunk with the solo width pinned to it, a KV pool of 262,656 tokens (one sequence and a page a host slot), 512 MiB
  of headroom, vision on in host RAM and `vram.expert_lru_bytes` 12G, past every expert.
- **`rtx-16gb`** gives it 524,288 tokens at priority 100, 4 lanes, the MTP head at 2 drafts and 5 rows (#817's choice
  on the RTX 5090 at a 16 GB budget, not set against no drafting here), a 2,048-token chunk, the offloaded KV pool's
  default, vision on in host RAM and the same 12G LRU.
- **The expert cache's floor** on Qwen4-35B-A3B is 3.5 GiB (3,758,096,384 bytes), by the half-speed rule. It still
  refuses #855's 12 GB budget at 1,048,576 tokens; `--vram-allow-expert-cache-below-floor` starts it.

## Limits and unknowns

- **No real card.** Every figure is the RTX 5090 held to a budget; a real 12 or 16 GB card, and any RTX 30 or RTX 40
  card, has not loaded the model.
- **The same tokens as a device-only load** are not compared: the legs above compare offloaded loads only. Owed:
  #811's command on a build of this branch, each class against the same build device-only, two starts each:
  `ignis-bench qwen4-compare --exact-only --no-kernels --starts 2 --at-once 4 --drafting off` with, on both builds,
  `--profile rtx-12gb --spec-decode-lanes 4 --vram-kv-pool-bytes 262656tok --vision-enabled true
  --model-prefill-chunk 4096 --model-prefill-chunk-solo 4096` and on the candidate `--vram-budget-bytes 12884901888`;
  and `--drafting mtp:rows=5` with `--profile rtx-16gb --spec-decode-lanes 4 --model-max-context 524288
  --vision-enabled true`, the candidate `--vram-budget-bytes 17179869184`. About 10 minutes each.
- **The re-sent prompts' fallback prefix** at 12 GB on 4 lanes (Evidence) is not explained. Four lanes stay the 12 GB
  default, since one lane answers a second request at once with 503. The repro is leg 2's words:
  `--profile rtx-12gb --vram-budget-bytes 12884901888 --spec-decode-lanes 4 --vram-kv-pool-bytes 262656tok
  --vision-enabled true` under #811's command, drafting off.
- **The 16 GB drafter** was not set against no drafting at 4 lanes. (2026-12-09: an RTX 5080 and an RTX 5060 Ti set it
  there, 53% and 44% faster alone, 8% and 10% slower four at once: [the rented cards](2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md#finding).)

## Follow-ups

- **The classes' table** moves to rented Blackwell cards of 12 and 16 GB (the owner, 2026-12-09): trellis and NVFP4
  files at `vram.context_priority` 0, 50 and 100, in one finding shared with #864.
