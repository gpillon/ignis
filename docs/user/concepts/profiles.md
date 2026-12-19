---
title: "Profiles and defaults"
description: "What a hardware profile is, where it sits between the config file and the built-in defaults, what each built-in profile chooses and why, and how to define your own."
sidebar:
  order: 8
---

Most settings have a sensible default that works anywhere. A few do not: the
longest context a card can hold, how many lanes it can feed, whether a draft
head pays for its memory. Those depend on the card. A **profile** is a named
bundle of such defaults for one kind of card. It is a smarter default, never an
override: anything you set yourself wins over it.

## Where a profile sits

Every field is resolved from five places, highest first
([configuration](../configuration/index.md)):

```text
flag  >  environment variable  >  config file  >  profile  >  built-in default
```

So a profile fills in only what you left unsaid. `--model-max-context 131072`
beats the profile's context; a profile's value beats the hardcoded default; and a
field the profile does not mention keeps its hardcoded default. An empty value
counts as unset.

Choose a profile with `--profile <name>`, `IGNIS_PROFILE`, or `profile:` in the
config file. With none of them the profile is `auto`: the start reads the
card's total memory and takes the built-in profile of its class,
`rtx-12gb` under 14 GiB,
`rtx-16gb` from 14 GiB up to 20 GiB, `rtx-24gb` from
20 GiB up to 28 GiB, `rtx5090` from
28 to 40 GiB, `rtxpro6000` from 88 to 104 GiB, and `dgx-spark` from 112 to
144 GiB where the CPU shares the card's memory. The log line
`ignis.config.source` names the profile chosen and
the total it was chosen by. On a card split into MIG instances the
total is the instance's own, the one the server runs on, so an instance takes
the profile of its own class
([ADR 0115](../../adr/0115-a-mig-instance-answers-for-its-own-memory.md)).
To skip the layer entirely and run on the hardcoded
defaults, name `none`. A name that is not defined is refused with the list of
the ones that are.

:::caution
Under `auto`, a card of any other size, or a total that cannot be read, is
refused, naming `--profile`: name the profile that fits the card, or `none`. A
build without CUDA has no card, so `auto` there is `none`.
:::

Profile values can be scoped to a model family in the same shape as the file:
`qwen38` for the 27B, `qwen38flashnext` for Flash-Next, `qwen435ba3b` for Qwen4-35B-A3B. A field only one family
has, such as the number of decode lanes or the pinned expert bytes, is passed over
by the other family, not refused. `GET /v1/config/origins` says where each value
in force came from, `profile` included.

## The built-in profiles

A card's profile follows from its memory, not its generation; what it loads
follows from both. Which cards run ignis, and how far each is verified, is
[What it runs on](../start/index.md#what-it-runs-on); which model each of them
loads is the table of
[Where each model loads](../reference/models.md#where-each-model-loads).
No profile here carries a speed for an RTX 30 or RTX 40 card: those come
from the reports of people who have one, collected on
[issue #643](https://github.com/gpillon/ignis/issues/643).
Every profile drafts 7 tokens a round but `rtx5090`, which
drafts up to 15, measured on that card ([below](#rtx5090)).
A DFlash2 load may name
up to 15 on any card (`--spec-draft-tokens`), at the
VRAM [the configuration reference](../configuration/context-and-speculation.md)
states for the profile's lanes. Its rounds are held correct on the RTX 5090
on the NVFP4 artifact and on the 16 GB trellis artifact, the one the 16 and
24 GB profiles load: to a 7-draft load's tokens at their lanes, and to the
base round's numerical class at its test's configuration (8 lanes, a
262,144-token context), not at each profile's own; its speed is unmeasured
off the RTX 5090, so no other profile's default moves. At 15 drafts a load
of either artifact may also run
[mixed rounds](speculative-decoding.md#past-seven-drafts-two-round-shapes):
`rtx5090` runs them on the NVFP4 artifact, measured on that card
([below](#rtx5090)), and a trellis artifact under it only where `mixed` is
named; every other profile keeps them off and says below how to turn them on and
what their graphs cost at its lanes.

`rtx5090` and `rtxpro6000` carry numbers measured on the card they name,
with the finding for each choice linked below; `rtx-16gb` and `rtx-12gb` are
derived from them, since no 16 or 12 GB card exists in the project, and
their Qwen4-35B-A3B values are tuned on the RTX 5090 held to each
class's memory;
`rtx-24gb` takes the 5090's values for the 27B but its draft window, at a
context measured on the 5090 held to a 24 GiB budget, and the
5090's values for Qwen4-35B-A3B, provisional, from the plan alone.
`dgx-spark`'s memory values follow from the machine, and its speeds' are
starting points: one model has run there.

### `rtx5090`

The default: a 32 GB RTX 5090.

| Field | 27B | Flash-Next |
|---|---|---|
| Context (`model.max_context`) | 1,048,576 | 589,824 |
| Vision | on, tower and pool in host RAM (`vision.residency: host`) | off; with `--vision-enabled` or after a switch from the 27B serving images, tower and pool in host RAM ([Flash-Next](../configuration/vision.md#flash-next)) |
| Speculation | DFlash2, 15 draft tokens, mixed rounds (`spec.shape_policy: mixed`) | off |
| Decode lanes | 8 (the default) | 3 |
| Prefill chunk | 2,048 | 8,192 |
| VRAM headroom | 1,200 MiB | 1,536 MiB (the default) |
| Pinned hot experts | not applicable | 2 GiB |
| Context priority (`vram.context_priority`) | not applicable | 100 |

Qwen4-35B-A3B runs here at a context of 1,048,576 tokens, with 8
lanes, 2,048 tokens a prefill chunk and MTP at up to 7 draft tokens, a
verified column priced at 0.2 of a round, as measured on the
card ([speculative decoding](speculative-decoding.md#mtp-for-qwen4-35b-a3b)), a
step of the head at 0.073 and up to 32 rows a round
([the row budget](speculative-decoding.md#the-row-budget)), its
DFlash2, where you name it, pricing its rounds at the times measured on the card
(`spec.draft_round_costs: rtx5090`,
[it verifies the drafts that pay](speculative-decoding.md#qwen4-35b-a3bs-two-drafters)), and
its vision on, which costs it no VRAM
([Qwen4-35B-A3B's vision](../configuration/vision.md#qwen4-35b-a3b)), and a
context priority of 0: where its experts and that context do not fit
together, the context goes down until they do
([context or experts](vram-plan.md#context-or-experts)). Every
built-in profile keeps its whole n-gram table in RAM when the host has the room
([n-gram cache](../configuration/ngram-cache.md)).

Why each:

- **The 27B's context and headroom.** The profile asks for 1,048,576 tokens,
  the most the 27B's compressed-KV attention serves. Raising `max_context`
  under vision until the plan refused
  it, then trading headroom down from 1,536 to 1,200 MiB, had reached 917,504
  tokens with DFlash2 still on (950,272 refused by 59 MB, on 2026-10-21); the
  alternative trade, turning speculation off, reached about 864K tokens, and the
  profile chose to keep DFlash2. The plan holds 1,048,576 tokens unadapted with
  at least 29,702 MiB free at start, the mixed rounds' graphs below included;
  with less, a start
  [adapts the context](../configuration/index.md) 65,536 tokens at a time,
  keeping the largest whose pool also holds 65,536 tokens more for a second
  request: 917,504 from 29,126 MiB free, 851,968 from 28,550 MiB, so the
  context a start keeps follows what the desktop holds (on 2026-11-30 a start
  on the RTX 5090, beside a desktop nvidia-smi showed holding 2,630 MiB, read
  29,558 MiB free, `free_at_start_bytes`, and kept 917,504). Past the checkpoint's
  trained 262,144 positions the `auto` rope scaling applies YaRN at
  `context / 262,144`: a factor of 4 for the 27B at 1,048,576 (3.5 at 917,504)
  and 2.25 for Flash-Next
  ([ADR 0057](../../adr/0057-rope-scaling-is-auto-by-default.md),
  [ADR 0059](../../adr/0059-flash-next-applies-yarn-on-q-and-k.md)).
  The 27B holds its exception tensors in FP8 here
  ([`model.exception_weights`](../reference/configuration.md#modelexception_weights)),
  which leaves the KV pool 534.3 MB more: with BF16 the 1,048,576 tokens need at
  least 30,211 MiB free at start. On 2026-11-18, at 917,504 tokens and with
  28,549 MiB free, BF16 adapted to 786,432 tokens and yarn:3 while FP8 kept them
  ([the finding](../../findings/2026-11-18-the-27bs-fp8-exception-weights-at-their-served-shape-on-the-rtx-5090.md)).
- **DFlash2 at 15 drafts.** Each verify round
  takes the base shape, or the extended one while a request's text is
  predictable ([past seven drafts](speculative-decoding.md#past-seven-drafts-two-round-shapes)).
  Served on this card against 7 drafts, one request at a time with the
  context pinned at 262,144: a JSON answer decoded 51% faster and a
  `response_format` JSON-schema answer 64% faster, the latter writing the
  same text; at the model card's sampling 54% and 31%; an agent turn with
  strict tools 25%. A
  conversation, prose, code and an agent prompt stayed within 2% of 7 drafts
  or above it, plain decode, the context and the KV pages did not move, and a
  cold 16K prompt's first token came 8 ms (0.7%) later, at the edge of what
  the run resolves. At eight lanes both shapes are 64 columns, so the plan is
  528 bytes over a 7-draft load's, within one KV page
  ([finding](../../findings/2026-11-20-the-27bs-draft-window-of-15-served-on-the-rtx-5090.md)).
  `--spec-draft-tokens 7` runs a 7-draft load's round. The RTX PRO 6000 has yet
  to measure a window past 7, so `rtxpro6000` keeps 7.
- **Mixed rounds** (`spec.shape_policy: mixed`).
  A round's requests take their shapes one by one, so a predictable request
  drafts 15 beside others at 7
  ([past seven drafts](speculative-decoding.md#past-seven-drafts-two-round-shapes)).
  Served on this card against `aggregate`, the same 15 drafts, with the
  context pinned at 262,144: a greedy JSON answer beside three conversations
  at temperature 0.6 committed 14.5% more tokens a second together, the JSON
  answer 35.6% more and the conversations 5.4% fewer (the slowest of the three
  7.9%); beside one conversation 8.2% more, both faster; two JSON answers
  beside two conversations 7.5% more; a `response_format` JSON-schema answer
  beside three conversations 13.3% more, the conversations faster too.
  Alone, a request writes the same text in the same rounds as under
  `aggregate` (a seeded sampled request's too), each round about 0.1% longer;
  plain decode and the context did not move, and a cold 16K prompt's first
  token came 7 ms (0.6%) later. Unseeded, a sampled conversation read 2.05%
  slower over 40 requests and code 2.45% over 20, past the run's 2% line; the
  seeded requests put those readings down to the texts' sampling, not the
  rounds, and the profile takes `mixed` with them.
  The load holds the graphs of all twelve mixes at these eight lanes, with or
  without a device retained slot: 66 MiB, at most 118 KV pages (7,552 tokens)
  of the pool, which is all it gives up of the pool
  ([the VRAM plan](vram-plan.md#what-the-plan-counts)): under `aggregate` the
  1,048,576 tokens hold unadapted with 66 MiB less free at start than the
  29,702 MiB above
  ([finding](../../findings/2026-11-23-the-27bs-mixed-rounds-served-on-the-rtx-5090.md)).
  `--spec-backend dflash2 --spec-draft-tokens 15 --spec-shape-policy aggregate`
  gives the uniform rounds back (`--spec-shape-policy aggregate` alone does
  too, the profile's DFlash2 taking it), and a start that names `--spec-backend
  mtp`, `off` or a window other than 15 runs no mixed round and plans no graph
  for one (a window other than 15 says so in a WARN,
  [troubleshooting](../troubleshooting.md#warn-ignisruntimemixed_rounds_need_15_drafts)).
  The profile's `mixed` is the NVFP4 artifact's, the one served above: a trellis
  artifact loaded under `rtx5090` runs `aggregate` and plans no mixed graph
  (its load log says `shape_policy=aggregate shape_policy_profile=mixed`), and
  `--spec-backend dflash2 --spec-draft-tokens 15 --spec-shape-policy mixed`
  turns them on there. A profile you define under `profiles:` that gives
  `mixed` is a profile too, its `mixed` the NVFP4 artifact's the same way, and
  a file `config generate` writes under either leaves the policy to the
  profile.
- **The vision tower and pool in host RAM.** The 5090 stages the 296 MB tower
  for each image and maps the embedding pool in pinned host RAM, so a vision
  load keeps the KV pool of a text-only one ([Vision](../configuration/vision.md#where-the-vision-tower-and-the-embedding-pool-live)).
  On Windows, Task Manager counts the pinned tower and pool as shared GPU
  memory, as it does the token embedding: that is host RAM, not VRAM
  oversubscription ([the WDDM note](vram-plan.md#windows-and-wddm)).
- **The 27B's prefill chunk.** With vision on, the image encoder sizes the
  workspace, so a 2,048-token chunk costs no VRAM over 1,024. It prefilled
  1.9 and 2.2 percent faster at 46K and 105K, with a lower KLD against BF16 and
  decode unchanged; the cost is that a decoding lane's longest pause while a
  prompt prefills grows by about 65 percent
  ([finding](../../findings/2026-10-21-the-27b-prefill-chunk-at-2048.md)).
  Neither Blackwell profile names a
  [solo width](../configuration/context-and-speculation.md#the-solo-width):
  `auto` is the prefill chunk on these cards.
- **Flash-Next's prefill chunk.** 8,192 under `rtx5090` and `rtxpro6000`, as
  `make` always started it: each chunk streams the experts once, so a narrower
  one costs its TTFT nearly in proportion (2,048 took 1.86 times as long at
  34K) and under load only halves a decoding lane's longest pause, which the
  decode share already paces
  ([finding](../../findings/2026-10-07-flash-next-prefill-chunk-and-decode-share.md)).
  The wider scratch costs the expert cache 1.03 GiB against 1,024: from the
  ~16.6 GiB measured at 1,024 it keeps ~15.6. `rtx-24gb` and `rtx-16gb` give
  it 4,096 and 2,048, placeholders until Flash-Next runs on those cards.
- **Flash-Next's context and lanes.** 589,824 is 512K plus two 32K
  allowances, the floor asked for on both the expert cache (at least 15 GiB; it
  measured about 16.6) and the context. Three lanes is Flash-Next's own default.
- **Speculation off for Flash-Next.** Decode on this card is bound by the experts
  copied over PCIe, which MTP does not reduce
  ([speculative decoding](speculative-decoding.md)).
- **MTP for Qwen4-35B-A3B**. Every expert is on the card, so nothing
  crosses PCIe, and its head gains 22 to 65 percent of decode at one to four lanes
  ([speculative decoding](speculative-decoding.md#mtp-for-qwen4-35b-a3b)). It
  writes recorded agent requests faster than the model's DFlash2 drafter, which
  is the faster one for code and JSON alone
  ([how to choose](speculative-decoding.md#qwen4-35b-a3bs-two-drafters)).
  With the head Qwen published at `c93e56b8`, it drafts up to 7
  tokens at costs of 0.2: code 752 tokens a second against 553 at 2 drafts,
  JSON 748 against 544, prose 375 against 372, recorded agent requests 597
  against 490 ([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
- **Context or experts.** Qwen4-35B-A3B's context gives way to its experts
  (priority 0): with every expert on the card nothing crosses PCIe, and
  1,048,576 tokens is more than most conversations need. Flash-Next's context
  does not (100): 589,824 tokens is the floor asked for, and no context on
  this card holds every one of its experts, so lowering it would buy nothing
  but a shorter context
  ([context or experts](vram-plan.md#context-or-experts)).
- **Pinned hot experts.** Keeping Flash-Next's calibration-hottest 2 GiB of
  experts in the cache, its fixed part, gives back 2.149 GB of host RAM for 0.1
  to 0.2 percent of one-lane and 0.2 to 1.1 percent of three-lane decode, with
  greedy text unchanged. At 4 GiB the cost reached 4.3 and 5.9 percent
  ([finding](../../findings/2026-10-18-pinned-hot-set-measured-on-the-5090.md),
  [ADR 0055](../../adr/0055-an-offloaded-expert-cache-keeps-a-fixed-part-and-an-lru.md)).
  Qwen4-35B-A3B, whose experts all fit this card, splits its cache by the LRU's
  bytes where a smaller budget streams them: 4 GiB (`vram.expert_lru_bytes`,
  the same on `rtx-24gb`; 12 GiB, nothing fixed, on `rtx-16gb` and `rtx-12gb`;
  [host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b)).

### `rtxpro6000`

The RTX PRO 6000 Blackwell series (Workstation, Max-Q and Server Edition, 96 GB
each), the same architecture as the 5090. Measured on a Server Edition under
Linux ([finding](../../findings/2026-10-18-rtxpro6000-profile-measured.md)).

| Field | 27B | Flash-Next | Qwen4-35B-A3B |
|---|---|---|---|
| Context | 1,048,576 | 1,048,576 | 1,048,576 |
| Vision | on, tower and pool in VRAM (`vision.residency: device`) | off; with `--vision-enabled` or after a switch from the 27B serving images, tower and pool in VRAM | on, tower and pool in VRAM |
| Speculation | DFlash2, 7 draft tokens | MTP, 3 draft tokens | MTP, up to 7 draft tokens at a column cost of 0.2, as on `rtx5090` |
| Decode lanes | 8 (the default) | 8 | 8 |
| Prefill chunk | 2,048 | 8,192 | 2,048 |
| VRAM headroom | default | default | default |
| N-gram hot rows | not applicable | `auto` | `auto` |
| Context priority (`vram.context_priority`) | not applicable | 100 | 0 |

Qwen4-35B-A3B's column takes the 5090's values, derived and not
measured on this card.

Why each:

- **A million tokens of context for both.** It is the 27B's whole compressed-KV
  attention envelope, and the plan holds it. `auto` rope scaling makes both
  models YaRN at 4. No request that long was run.
- **Headroom left at the default.** Nothing has to be traded for vision on 96 GB.
- **The vision tower and pool stay in VRAM.** On 96 GB they are about 0.8% of
  the KV pool, and the host may be short of RAM to pin them, so this profile
  takes `device`. `--vision-residency host` overrides it.
- **Eight lanes.** The expert cache holds nearly every expert, so a lane costs
  its state and its share of the KV pool, and the aggregate peaks at eight.
- **MTP for Flash-Next, at the default row budget.** Few experts cross PCIe here,
  so speculation pays at one to four active lanes and with simulated agents. A
  wider row budget lost on this card, so the profile keeps 8 rows
  ([speculative decoding](speculative-decoding.md)).
- **`auto` n-gram hot rows.** The whole n-gram table in RAM keeps the disk out of
  every decode round, and `auto` takes it wherever the host plan leaves room,
  never refusing a start the 1 GiB default would make
  ([n-gram cache](../configuration/ngram-cache.md)).
- **No pinned hot set.** The profile leaves `vram.pinned_expert_bytes` at its
  default, 0.
- **Mixed rounds off**, as on every profile but `rtx5090`.
  `--spec-backend dflash2 --spec-draft-tokens 15 --spec-shape-policy mixed`
  turns them on for the 27B; its eight lanes hold all twelve mixes, the
  plan's line for their graphs 66 MiB, as on `rtx5090`. Neither the window
  past 7 nor the mixed rounds are measured on this card.

### `dgx-spark`

The DGX Spark and the other machines of its chip (GB10: compute capability
12.1, 48 SMs), whose 128 GB of memory the CPU and the GPU share. `auto` picks
it by both, the size and the shared memory, never by the card's name; a card of
that size with a memory of its own is no class. No release runs there yet
([DGX Spark](../guides/dgx-spark.md)).

| Field | 27B | Flash-Next | Qwen4-35B-A3B |
|---|---|---|---|
| Context | 1,048,576 | 1,048,576 | 1,048,576 |
| Vision | on, tower and pool in VRAM (`vision.residency: device`) | off; with `--vision-enabled`, tower and pool in VRAM | on, tower and pool in VRAM |
| Speculation | DFlash2, 7 draft tokens | MTP, 3 draft tokens | MTP, at most 7 draft tokens at a column cost of 0.2, [those that pay](speculative-decoding.md#qwen4-35b-a3bs-two-drafters) |
| Decode lanes | 8 (the default) | 8 | 8 |
| Prefill chunk | 2,048 | 2,048 | 2,048 |
| VRAM headroom | 48 GiB | 48 GiB | 48 GiB |
| N-gram hot rows | not applicable | `auto` | `auto` |
| Context priority (`vram.context_priority`) | not applicable | 0 | 0 |

Why each:

- **48 GiB of headroom.** The VRAM plan and the host plan each count the memory
  free at start as theirs, and here it is the same memory. What the budget
  leaves out is therefore the host's part of the load, the system's and your
  other programs'. Flash-Next sizes it: its n-gram table (28.8 GB), its other
  host lines and the margin take about 36 GB. A `--vram-budget-bytes` you name
  replaces it.
- **The context pays before the experts.** An expert kept in host RAM takes its
  bytes twice in the one memory and frees none, so a Spark short of memory
  shortens the context first, Flash-Next's too.
- **Vision in VRAM.** A host copy of the tower is in the same memory, and is
  copied again for each image.
- **`auto` n-gram hot rows.** The headroom has room for either model's whole
  table. `--qwen38flashnext-ngram-hot-bytes 2G` gives back 27 GB of
  Flash-Next's and reads the other rows from the disk.
- **Chunks, drafters and lanes** are starting points. Qwen4-35B-A3B's trellis
  file has run with these values, the one model that has; a 2,048-token chunk
  is shorter than Flash-Next's on the 5090, so that a lane that writes waits
  less for it on 48 SMs.
- **The trellis file for `qwen4-35b-a3b`.** It reads fewer bytes a token than
  the NVFP4 file, which loads by its id
  ([its two files](models-and-artifacts.md#its-two-files)).

### `rtx-16gb`

The 16 GB class: the RTX 5060 Ti 16 GB, 5070 Ti and 5080, and the RTX 4060 Ti
16 GB and RTX 4080. `rtx50-16gb`, its former name, is accepted as an alias of
`rtx-16gb`. It serves the 27B
from the catalog's 16 GB entry, `qwen3.8-27b-16g`; the profile names no
model, and a start with no artifact resolves the default id `qwen3.8-27b` to
that entry ([Get a model](../guides/models.md)).

| Field | 27B | Qwen4-35B-A3B |
|---|---|---|
| Context | 262,144, the positions it was trained on | 524,288, never lowered for its experts |
| Vision | on, 4,096 tokens an image, tower and pool in host RAM | the same |
| Speculation | DFlash2, 7 draft tokens, the drafter's head `auto` (the full head) | its MTP head, up to 7 draft tokens, a row budget of 8, a column cost of 0.2 |
| Decode lanes | 2 | 4 |
| Prefill chunk | 1,024 (the default), with no lane decoding too ([the solo width](../configuration/context-and-speculation.md#the-solo-width) pinned) | 2,048; up to 16,384 with no lane decoding: the solo width `auto`, each span within a wait of 1 s ([its `auto`](../configuration/context-and-speculation.md#qwen4-35b-a3bs-auto)) |
| VRAM headroom | 1,200 MiB | the default, 1,536 MiB |
| KV pool | the plan's | the plan's: 524,800 tokens, one full sequence and a page a host slot |
| Expert cache | | all of it the LRU, its experts in pinned host RAM |

Why each:

- **Vision on, at 4,096 tokens.** The profile caps an image at 4,096 merged
  tokens, about 2,048 x 2,048 pixels (a larger one is downscaled). The vision
  tower and the embedding pool sit in pinned host RAM (`vision.residency:
  host`), so with no image in flight vision costs no context: a vision load
  keeps the KV pool of a text-only one, measured at 7,956 pages at 1,024 and at
  4,096 tokens on a 16 GB budget. `--vision-enabled false` turns it off and
  `--vision-max-tokens` sets your own envelope. The pinned host RAM it needs is
  [host RAM for the 27B](../configuration/host-ram.md#host-ram-for-the-27b).
- **Two lanes.** Eight would leave no room for the context.
- **Qwen4-35B-A3B's MTP head, up to 7 drafts at a row budget of 8 and costs
  of 0.2**. Measured on a rented RTX 5070 Ti held to this class's
  plan, with the head Qwen published at `c93e56b8`, against the 2 drafts, 5
  rows and default costs (0.075 and 0.05) before: code 391 tokens a second
  against 322, JSON 453 against 349, conversation 305 against 286, prose 241
  against 240, four requests at once 374 against 340, where no drafting writes
  366. At 5 rows, 7 drafts wrote what 4 write; the 8 rows take about 50 MB more
  of the expert cache, the head about 0.6 GB of it in all
  ([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
  `--qwen435ba3b-spec-backend off` turns it off. DFlash2 was the slower
  drafter on this class's budget, alone and at once
  ([finding](../../findings/2026-12-05-qwen4-35b-a3bs-two-drafters-on-the-recorded-agent-requests.md)).
- **Qwen4-35B-A3B at 524,288 tokens on four lanes**
  (`vram.context_priority` 100): the context is never lowered for its experts,
  and the expert cache takes what the plan leaves, 9.1 GB of its 12.1 GB of
  experts on the RTX 5090 held to 16 GiB; below its floor, 3.5 GiB, the start
  warns ([the KV pool](../configuration/vram-and-kv-pool.md#the-kv-pool)). The smallest budget that keeps the floor is 11.0 GiB, about
  5 GiB for a real card's desktop, the headroom and a larger CUDA context.
  Four lanes take four requests at once, at about 0.08 GB of expert cache a
  lane. Against 4,096, the 2,048-token chunk wrote 2-7% faster alone and 12%
  faster four at once, and a short request's longest wait between tokens while
  65,536 were read was 0.20 s against 0.34 s; 4,096 got a long prompt's first
  token 7-8% sooner
  ([finding](../../findings/2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md)).
  A prompt read with no lane decoding takes spans up to 16,384
  tokens: the solo width's `auto`, each span as wide as the spans the load
  has timed allow within the default 2 s wait bound, a load's first read
  starting at the widest;
  a narrower top width where a card leaves the expert cache too small for its loan. Its
  scratch is borrowed from the expert cache for the read alone, so writing
  keeps the 2,048-token chunk's cache
  ([Qwen4-35B-A3B's `auto`](../configuration/context-and-speculation.md#qwen4-35b-a3bs-auto)).
  On the RTX 5090 held to this plan, a cold 65,536-token prompt's first token
  came in 3.86 s against 5.51 s at 4,096 on the trellis file (3.16 s at 16,384 after spec #954's prompt work) and in 5.21 s
  against 12.64 s on the NVFP4 file, for a request that arrives during the
  read waiting about 0.94 s and 1.15 s for the span to end
  ([the measurement](https://github.com/gpillon/ignis/issues/946)).
  At 4,096, a cold 65,536-token prompt's first token
  came in 4.45 s against 5.70 s before 0.12.0's prefill changes, and the
  recorded agent requests' in 2.86 s against 4.58 s
  ([finding](../../findings/2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md));
  0.12.0's 8-bit prompt products on the trellis file
  ([the default set](../configuration/speed-options.md#the-default-set))
  then took that first token from 4.38 s to 3.56 s, measured in a later run
  ([finding](../../findings/2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md)).
- **DFlash2 at 7 drafts.** Up to 15 is yours to name
  (`--spec-draft-tokens`): the load then holds the
  [extended round shape](speculative-decoding.md#past-seven-drafts-two-round-shapes)
  beside the base one, and at these two lanes the extended shape is the
  larger, so it plans 58.5 MB more at 15 drafts, at most 100 KV pages (6,400
  tokens) of the pool, 36.6 MB at 12 and 7.4 MB at 8 (planned on the RTX 5090
  at this profile's shape; the extended round holds both its chunks' attention
  at once on every card).
  Its rounds are held on the RTX 5090 to a 7-draft
  load's tokens at these two lanes, and to the base round's numerical class
  at its test's 8 lanes and 262,144-token context, not at this profile's
  shape; whether it is faster on a 16 GB card is not measured, so the
  default stays 7. Off compute capability 12.0 the extended round attends on
  the vendored chunked route.
- **Mixed rounds off**, as on every profile but `rtx5090` (`aggregate`).
  `--spec-backend dflash2 --spec-draft-tokens 15 --spec-shape-policy mixed`
  turns them on (the profile's DFlash2 takes the window and the policy without
  `--spec-backend`), and the grant reads
  the trellis artifact's own cost
  table, measured on the RTX 5090 and indicative here until a run on one of
  these cards
  ([speculative decoding](speculative-decoding.md#past-seven-drafts-two-round-shapes)).
  Their graphs cost nothing here: a mix of `w` extended lanes beside `n` base
  lanes takes `2w + n` of the pool's slots, so two lanes with no device
  retained slot hold no mix, and the load runs `aggregate`, which its load
  log says (`ignis.runtime.mixed_rounds_hold_no_mix`). One device retained slot
  (`--reuse-retained-device 1`, a lane's state out of the KV pool) holds the
  1+1 mix, its graphs planned at 16 MiB (29 KV pages) more; that shape is
  planned, not yet run on a card.
- **The 1,024-token chunk.** The prefill scratch is sized by the chunk, and
  2,048 would cost about 0.4 GB of KV pool. The solo width is pinned to it for
  the same reason: on an RTX 40 card in a 16 GiB budget less 1 GiB, `auto`
  would take 2,048 and the KV pool from 386,048 tokens to 352,768.
- **The headroom** is the 5090's 27B value until a real card says otherwise
  ([measure yours](../guides/measure-a-16gb-card.md)).
- **On a 16 GB RTX 40 card** the 27B prefills on the routes those cards run
  ([Context and speculation](../configuration/context-and-speculation.md)):
  the dense prefill's 89 MB buffer is a line of the VRAM plan, and the prefill
  scratch it holds is smaller. On the RTX 5090 held to a 16 GB card's budget
  less 1 GiB of desktop, those routes left the KV pool 6,656 tokens smaller
  than an RTX 50 card's (386,048 against 392,704) and the context loaded at
  262,144 with nothing adapted: the buffer costs pool, not context.

### `rtx-12gb`

The 12 GB class: the RTX 5070, the 12 GB RTX 4070 family, the
RTX 3060 12 GB and the RTX 3080 Ti, a total memory below 14 GiB. It is sized
for one person with a desktop on the card, and its context is what the
desktop leaves
([ADR 0098](../../adr/0098-the-12-gb-card-class-serves-the-27b-from-a-recipe-of-our-own-under-a-byte-ceiling-on-one-lane-drafting-with-mtp.md)).
The profile names no model: a start with no artifact takes the catalog's
12 GB entry of the default id, `qwen3.8-27b-12g`, the 27B at about 2.8 bits
per weight under a ceiling of 9.2 GB of weights, which answers to
`qwen3.8-27b` on such a card, and `--model-id qwen3.8-27b-abliterated` takes
its uncensored variant's, `qwen3.8-27b-abliterated-12g`, under the same
profile ([the uncensored variant](../guides/uncensored.md#the-12-gb-artifact));
a 16 GB entry is refused there by its class
([the catalog](../guides/models.md#the-catalog)). The artifact reads 0.0431
in KLD against BF16 on the RTX 5090 (the 16 GB artifact, 0.0418, on the same
set and shape) and decodes 294, 251 and 228 tokens a second at 8,192, 65,536
and 130,560 tokens of context under MTP; no card but the RTX 5090 has
measured it.

| Field | 27B | Qwen4-35B-A3B |
|---|---|---|
| Context | 131,072, adapting 16,384 tokens at a time (`model.adapt_context_step`) | 262,144, never lowered for its experts |
| Vision | on, 4,096 tokens an image, tower and pool in host RAM | the same |
| Speculation | MTP, the 27B's own head, 7 draft tokens | its MTP head, up to 7 draft tokens, a row budget of 8, a column cost of 0.2 |
| Decode lanes | 1 | 4 |
| Prefill chunk | 512, with no lane decoding too ([the solo width](../configuration/context-and-speculation.md#the-solo-width) pinned) | 4,096, with no lane decoding too: the solo width named at it ([its `auto`](../configuration/context-and-speculation.md#qwen4-35b-a3bs-auto)) |
| VRAM headroom | 512 MiB | 512 MiB |
| KV pool | the plan's | 262,656 tokens: one full sequence and a page a host slot; a pool the profile sizes, so `--vram-context-priority` does nothing here |
| Expert cache | | all of it the LRU, its experts in pinned host RAM |

Why each:

- **MTP, not DFlash2.** DFlash2 holds about 0.7 GB more than the 27B's own
  head, and on this card that is the context. Held to 12 GiB on the RTX 5090
  both load 131,072 tokens, the head beside a KV pool of 214,144 tokens and
  DFlash2 beside 150,720; on a real card, whose budget is what the desktop
  leaves, the pool is the context: by the plan's arithmetic DFlash2 keeps
  49,152 tokens on an RTX 50 card with nothing else on it, where the head
  keeps 131,072, and beside a desktop of about 0.75 GB it keeps none. The
  head drafts at the window
  measured for it on the RTX 5090, 7
  ([MTP, for the 27B](speculative-decoding.md#mtp-for-the-27b)). On a card
  with room for it, `--qwen38-spec-backend dflash2` drafts with DFlash2 at the
  profile's 7, and `--spec-backend dflash2 --spec-draft-tokens N` at N.
- **One lane.** A second costs about 0.87 GB, which the context pays: more
  than five of its 16,384-token steps.
  `--spec-decode-lanes 2` asks for two on a card with nothing else on it.
- **No mixed rounds.** One lane holds no mix, and the MTP head ignores
  `--spec-shape-policy`, as it ignores every shape option.
- **131,072 tokens, adapting 16,384 at a time.** Every other profile adapts
  65,536 at a time. A 12 GB card's budget is derived from the memory free at
  the start, which the desktop sets, and the context is the largest of the
  ladder's contexts that memory holds, so what lies short of the next one
  goes unused: at 16,384 tokens a step is about 153 MiB, and the finer step
  costs nothing. What a real card keeps beside each desktop is on
  [the VRAM page](../configuration/vram-and-kv-pool.md#on-a-real-12-gb-card),
  with the free memory each context needs and what you can change.
  On the class's
  artifact, on the RTX 5090 held to an explicit 12 GiB budget
  (`--vram-budget-bytes`), 131,072 tokens load with nothing adapted, beside
  a KV pool of 214,144 tokens; held to 11 GiB, the same plan has room for
  104,512 tokens and the load adapts to 98,304
  ([when a profile does not fit](#when-a-profile-does-not-fit), the plan line
  by line on [the VRAM page](../configuration/vram-and-kv-pool.md#the-12-gb-class)).
- **512 MiB of headroom.** A choice, not a placeholder: at the 1,200 MiB of
  the larger classes no context is left. A derived budget is the memory free
  at the start less 512 MiB ([VRAM budget](../configuration/vram-and-kv-pool.md#the-12-gb-class)).
- **The 512-token chunk.** The prefill scratch is sized by the chunk, and the
  chunk also sets the first token's price. Measured on the RTX 5090 held to
  12 GiB, on the class's artifact, vision on, the median first token
  and the KV pool:

  | Chunk | First token, 8,192-token prompt | First token, 65,536-token prompt | KV pool |
  |---:|---:|---:|---:|
  | 256 | 3.1 s | 26.4 s | 214,144 tokens |
  | 512 | 2.5 s | 21.4 s | 214,144 tokens |
  | 1,024 | 2.3 s | 20.2 s | 209,536 tokens |

  A 1,024 chunk leaves 4,608 tokens less pool than 512 (72 pages), where an
  earlier estimate said about 17,000, and takes 7% less time to the first
  token; the context is 131,072 at all three, and decode (295 to 303 tokens a
  second at 8,192) does not move. A 256 chunk buys no pool at all with vision
  on: below 512 the workspace is set by the vision encoder's share, so the
  pool is the same as at 512, and the first token costs 25% more at 8,192 and
  23% more at 65,536. It stays selectable, by naming both
  `--model-prefill-chunk 256 --model-prefill-chunk-solo 256`, since the solo
  width the profile pins at 512 sizes the scratch otherwise.
- **Vision on**, as on `rtx-16gb`: 4,096 tokens an image, tower and pool in
  host RAM, so with no image in flight vision costs no context.
- **Qwen4-35B-A3B** keeps its context and offloads the experts
  the card cannot hold, each value tuned on the RTX 5090 held to 12 GiB
  ([finding](../../findings/2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md)):
  - **262,144 tokens, kept** (`vram.context_priority` 100): the expert cache
    takes what the plan leaves, 6.5 GB of its 12.1 GB of experts at 12 GiB
    with no drafter (the MTP head takes about 0.47 GB of it; an RTX 5070 kept
    5.2 GB with it), and below its floor, 3.5 GiB, the start warns. The
    smallest budget that keeps the floor with no drafter is 9.4 GiB, which
    leaves about 2.6 GiB, about 2.1 GiB with the head, for a real
    card's desktop, the headroom and a CUDA context larger than the RTX
    5090's. A larger `--model-max-context` needs a `--vram-kv-pool-bytes` that
    holds it.
  - **Its MTP head, up to 7 drafts at a row budget of 8 and costs of 0.2**,
    as on `rtx-16gb`. On a rented RTX 3060 12 GB, with the head
    Qwen published at `c93e56b8`, against the 2 drafts, 5 rows and default
    costs before: code 96 tokens a second against 79, JSON 98 against 77,
    conversation 68 against 62, prose 57 against 55, four requests at once 98
    against 87, where no drafting writes 43 alone and 92 four at once; the head
    takes about 0.5 GB of the expert cache
    ([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
    Before it, on an RTX 5070, 2 drafts had written code 41% faster alone than
    no drafting ([finding](../../findings/2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)).
    `--qwen435ba3b-spec-backend off` turns it off.
  - **Four lanes.** At one, three of four requests sent at once were answered
    that every lane was in use; the three more lanes cost the expert cache
    about 0.25 GB. They cost a recorded agent request sent again more: its
    first token came in 1.4 s against 0.13 s at one lane, half of those
    prompts resuming a shorter prefix than their own. One agent alone, never
    sending two requests at once, gets that back with
    `--qwen435ba3b-spec-decode-lanes 1`.
  - **One sequence of KV pool.** The offloaded default at four lanes is two
    sequences, 0.92 GB more, which the expert cache pays: it wrote code 15%
    slower and got an agent request's first token 15% later. The four lanes
    share the one sequence's pages.
  - **The 4,096-token chunk.** Against 2,048 it got the first token 21% sooner
    at 8,192 tokens, 14% at 65,536 and 38% on agent requests, a chunk reading
    the experts it misses from host RAM once for twice the tokens; it wrote
    3-5% slower, its scratch taking 0.3 GB of the expert cache, and a short
    request's longest wait between tokens while 65,536 were read went from
    0.22 s to 0.36 s. A card that holds every expert keeps 2,048. A prompt read with no lane decoding keeps it too: the class names the
    solo width at its chunk, since a wider one's wait and loan on this class
    are not measured
    ([Qwen4-35B-A3B's `auto`](../configuration/context-and-speculation.md#qwen4-35b-a3bs-auto)).
  - **512 MiB of headroom**, as for the 27B.
- **A card of 10 or 11 GB** is read as the class too: its VRAM plan refuses
  the load at every context of the ladder, naming the bytes it misses.
- **On a 12 GB RTX 30 or 40 card** the 27B prefills on the routes those cards
  run ([Context and speculation](../configuration/context-and-speculation.md)),
  and the dense prefill's 89 MB buffer is a line of the VRAM plan, which
  takes pool and, in some budgets, a step of the context
  ([the 12 GB class's plan](../configuration/vram-and-kv-pool.md#the-12-gb-class)).
- Its numbers are the RTX 5090's, held to a 12 GiB budget. The first real
  12 GB card to load it, an RTX 3060 12 GB under Linux with nothing else on
  it, kept 131,072 tokens with nothing adapted, on the same plan but for its
  CUDA context, a quarter of the RTX 5090's
  ([on a real 12 GB card](../configuration/vram-and-kv-pool.md#on-a-real-12-gb-card)),
  and decoded a long reply at 62.7 tokens a second. A card with a desktop,
  and cards of the other generations, are still to report
  ([issue #639](https://github.com/gpillon/ignis/issues/639)).

### `rtx-24gb`

The 24 GB class: the RTX 3090 and the RTX 4090, from 20 GiB up to 28 GiB of
total memory. No 27B entry states this class: the 32 GB entries stay above
it and the 16 GB entries fit it, so it serves the 27B from `qwen3.8-27b-16g`,
as `rtx-16gb` does. The profile names no model, and a start with no artifact
resolves the default id `qwen3.8-27b` to that entry
([Get a model](../guides/models.md)). Qwen4-35B-A3B's trellis file
loads here, its entry stating the 12 GB class, on a card of every generation,
measured on an RTX 3090
([Qwen4-35B-A3B](models-and-artifacts.md#qwen4-35b-a3b)).

| Field | 27B | Qwen4-35B-A3B (provisional) |
|---|---|---|
| Context | 1,048,576 | 1,048,576 |
| Vision | on, tower and pool in host RAM (`vision.residency: host`) | on, in host RAM |
| Speculation | DFlash2, 7 draft tokens | MTP, up to 7 draft tokens at a column cost of 0.2 |
| Decode lanes | 8 (the default) | 8 |
| Prefill chunk | 2,048, with no lane decoding too ([the solo width](../configuration/context-and-speculation.md#the-solo-width) pinned) | 2,048 |
| VRAM headroom | 1,200 MiB | default |
| Retained slots | 2 on the device, beside the 16 in host RAM | 8 in host RAM, none on the device |

Why each:

- **The 5090's values for the 27B, but its draft window.** The headroom, the
  2,048-token chunk, DFlash2 and vision in host RAM are what `rtx5090` gives
  the 27B; the lanes and the drafter's head stay at their defaults, and the
  window stays 7 where `rtx5090` drafts 15.
- **Past 7 drafts, within one KV page.** At eight lanes both
  [round shapes](speculative-decoding.md#past-seven-drafts-two-round-shapes)
  are 64 columns, so `--spec-draft-tokens 15` plans 528 bytes more than 7,
  within one KV page, and 8 or 12 nothing (planned on the RTX 5090 at
  this profile's shape). Its rounds are held on the RTX 5090 to a 7-draft
  load's tokens at these eight lanes, and to the base round's numerical class
  at its test's 262,144-token context, not this profile's million;
  whether it is faster on a 24 GB card is not measured, so the default stays
  7, and off compute capability 12.0 the extended round attends on the
  vendored chunked route.
- **Mixed rounds off**, as on every profile but `rtx5090` (`aggregate`).
  `--spec-backend dflash2 --spec-draft-tokens 15 --spec-shape-policy mixed`
  turns them on (the profile's DFlash2 takes the window and the policy without
  `--spec-backend`), and the grant reads
  the trellis artifact's own cost
  table, measured on the RTX 5090 and indicative here until a run on one of
  these cards
  ([speculative decoding](speculative-decoding.md#past-seven-drafts-two-round-shapes)).
  These eight lanes hold all twelve mixes, with or without the two device
  retained slots: the plan's line for their graphs is 70 MiB, at most 125 KV
  pages (8,000 tokens) of the pool, the most two captures took on the RTX
  5090. Their rounds are held on the RTX 5090 to the
  reference's tokens at these lanes; whether they are faster on a 24 GB card
  is not measured.
- **A million tokens of context.** Measured as the 16 GB numbers were: the
  16 GB entry on the RTX 5090 held to a 24 GiB budget, on the routes a card
  below compute capability 12.0 runs (the dense prefill with its 89 MB buffer,
  the integer band, ignis's gated delta net prefill). 1,048,576 tokens load
  with nothing adapted, on eight lanes, with a KV pool of 1,139,776 tokens
  beside the two device retained slots (1,148,544 on the fused prefill and the
  FP16 band, 1,199,040 without the slots). The
  cap is the 27B's compressed-KV attention envelope, as on `rtxpro6000`, not
  the memory; `auto` rope scaling makes the 27B YaRN at 4. No request that
  long was run.
- **Two retained slots on the device.** The 27B's prompt checkpoints and
  shared prefixes go to them first, and a capture or a claim is then a copy
  on the card instead of one over PCIe
  ([retained slots](kv-cache-and-prompt-reuse.md#what-is-kept)). Each is about
  232 MB, a lane's state, and comes out of the KV pool, not the context: the
  context is capped by the attention envelope, and the pool had about 1.4 GB
  past it. With `--reuse-prompt off` they are not reserved. The 16 GB
  profiles keep none, since their context is set by memory.
- **The pool past the context**, 91,200 tokens or about 0.84 GB once the
  device slots and the dense buffer have theirs, is room for what a real
  card's desktop holds;
  past that the load adapts
  ([when a profile does not fit](#when-a-profile-does-not-fit)). No real
  24 GB card has loaded this profile yet: a report on
  [issue #643](https://github.com/gpillon/ignis/issues/643) says what one
  does.
- **No wider chunk while no lane decodes.** The
  [solo width](../configuration/context-and-speculation.md#the-solo-width) is
  pinned to the 2,048-token chunk, so those 91,200 tokens stay the desktop's.
  In the same 24 GiB simulation `auto` would have taken 4,096 for 13,312 of
  them (8,192 does not fit); `--model-prefill-chunk-solo auto` asks for it.
- **Qwen4-35B-A3B at the 5090's values, provisional.** Its column is what
  `rtx5090` gives it, but DFlash2's round costs measured on that card: its MTP
  head drafts up to 7 tokens at a column cost of 0.2 measured on the RTX
  5090 and on 16 and 12 GB cards. Its rounds go up to 32 rows,
  and an RTX 30 or RTX 40 card prices those at costs measured on an RTX 3090
  ([the row budget](speculative-decoding.md#the-row-budget)): eight requests
  write code twice as fast there, for 284 MiB more than at 8 rows. The other
  values come from the plan, not from a
  measurement: what a load of these values planned on the RTX 5090 at
  1,048,576 tokens holds every expert and one full sequence from about 23.05
  GB, so a 24 GiB budget leaves a KV pool of about 1,750,000 tokens, some
  702,000 (about 2.7 GB) past the context, for the desktop and the headroom
  of a real card before its experts start streaming from host RAM (priority
  100 keeps the context;
  [when a profile does not fit](#when-a-profile-does-not-fit)). That plan was
  read at 8 rows. An RTX 3090
  loaded them with nothing adapted, a KV pool of 1,246,336 tokens, and on a later build
  wrote code at 167 tokens a second alone
  ([finding](../../findings/2026-12-18-on-an-rtx-3090-a-qwen4-35b-a3b-verify-round-within-8-rows-is-faster-in-one-launch.md)), the first token of a 65,536-token prompt
  in 11.3 s ([finding](../../findings/2026-12-15-qwen4-35b-a3b-on-an-rtx-3090-with-every-int8-prompt-piece-rotated-and-the-dense-copies-made-by-each-call-the-first-token-47-percent-sooner-the-writing-held.md)); the profile itself on an RTX 4090 is
  still to be measured.

## When a profile does not fit

A profile's values, and the built-in defaults, are what the 27B asks for, not
what it insists on. When the VRAM plan cannot hold them in the memory the
start finds free, the load lowers them one at a time and plans again: the
drafter's head first, then the context in steps (65,536 tokens; 16,384 under
`rtx-12gb`), then the lanes. A
[solo width](../configuration/context-and-speculation.md#the-solo-width) is
settled before any of them: `auto` takes a wider one only where nothing else
has to give, and one you named drops to the prefill chunk first. A value you
name yourself never adapts, and the `ignis.runtime.vram_plan` log event lists
every step taken ([Configuration](../configuration/index.md)); so does
`GET /v1/models`, in `adapted`, beside the context and the decode lanes the
load runs ([the API](../api/index.md)). An expert model (Qwen4-35B-A3B,
Flash-Next) lowers a context the profile gave too, by the same steps, as far
as its context priority says, and its `ignis.runtime.flash_next_plan` event
says so in `adapted`
([context or experts](vram-plan.md#context-or-experts)).

## Defining your own

A config file's `profiles:` section holds profiles in the file's own shape, one
per name, and `profile:` selects one:

```yaml
profile: workstation
profiles:
  workstation:
    vram:
      headroom_bytes: 2G
    model:
      qwen38:
        max_context: 262144
    spec:
      qwen38:
        backend: dflash2
        draft_tokens: 7
```

A built-in profile is only the default contents of the same mechanism, so one you
define resolves exactly as they do. A profile in the file with a built-in's name
replaces it for that file. A profile you define that gives the 27B
`shape_policy: mixed` gives it to the NVFP4 artifact, as `rtx5090` does: a
trellis artifact runs `aggregate` under it unless `mixed` is named
([`rtx5090`](#rtx5090)). A good profile is found the way the built-in ones
were: start from a candidate context, raise it until the load is refused, back
off, and write down what you measured
([the VRAM plan](vram-plan.md)).

`ignis-server config print` shows what a start would run, `ignis-server help
--fields` lists every field a profile can set, and the Server view of the
Playground edits the running configuration
([the Playground](../playground/index.md)).
