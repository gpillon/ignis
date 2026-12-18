---
title: "Speculative decoding"
description: "How DFlash2 and the MTP heads draft tokens that the model then verifies, the 27B's and Qwen4-35B-A3B's two drafters and how to choose, what acceptance means, how a draft is accepted under sampling, how the row budget is shared across lanes, and why Flash-Next's MTP is off on the RTX 5090."
sidebar:
  order: 5
---

Generating a token takes one pass through the model, and that pass is mostly
the card streaming the weights from memory. A pass that checks several tokens
at once streams the same weights. **Speculative decoding** uses that: a cheap
*drafter* proposes a few tokens ahead, and the model verifies all of them in
one pass and keeps the ones it agrees with. When the drafts are good, one pass
yields several tokens; when they are not, the pass still yields the one token
it would have yielded anyway.

## One round, step by step

A speculative **verify round** replaces the plain decode round
([how ignis serves a request](how-ignis-serves.md)):

1. Each lane has an *anchor*: the next token it already holds.
2. The drafter proposes up to `k` more tokens after it. `k` is the **draft
   tokens** setting.
3. The model runs all lanes' columns (the anchor plus its drafts, `k + 1` per
   lane) through the model's layers once.
4. For each lane, the longest run of drafts that the model itself would have
   chosen is accepted, plus the model's own token after it. That run is the
   lane's **committed run**, between 1 and `k + 1` tokens. A request that
   samples accepts its drafts by chance instead
   ([acceptance under sampling](#acceptance-under-sampling)).
5. The state moves forward by exactly the committed run. The attention layers
   keep the keys of every column; the recurrent layers record what each column
   would do and replay only the committed prefix, so a rejected draft leaves no
   trace.

**The text does not change.** The model, not the drafter, decides every token.
Greedy output is the same as without speculation, up to near-ties where two
tokens are almost equally likely, and sampling keeps its distribution. The
drafter can only change how many tokens a round yields, called the **acceptance**.

The server streams a committed run one token at a time, so a client sees no
difference in shape. The first round after a prompt has the first token as its
anchor, which the server already sent when the prefill ended, so that round
sends only the drafts it accepted, between 0 and `k` tokens.

## Acceptance under sampling

A greedy request accepts a draft when it is the model's own top token. A
request that samples has no single token the model would have chosen: its
sampler draws from a distribution, the model's probabilities after the
request's temperature, top-k, top-p and penalties. So the round takes a draft
by chance, in a way that leaves every token the lane emits distributed exactly
as the sampler would have drawn it, whatever the drafter proposed.

- **The fixed draft** (`--spec-draft-rule fixed`, the rule of earlier
  releases). The drafter
  proposes its single best token d, and the round takes it with the model's
  probability of it, p(d). When it refuses, the lane's token is drawn from the
  model's distribution without d, and the run ends there. Even a drafter that
  always proposed the model's most likely token would see it refused whenever
  the sampler picks another one: on recorded agent turns at temperature 1, 18
  percent of first drafts.
- **The sampled draft** (`--spec-draft-rule sampled`, the default, the
  27B's DFlash2 and Qwen4-35B-A3B's MTP head on its
  [draft vocabulary](#the-draft-vocabulary)). The drafter draws d from its own distribution q over its 16
  candidates, at 0.9 times the request's temperature and top-p 0.95, and the
  round takes it with probability min(1, p(d)/q(d)). When it refuses, the
  lane's token is drawn from what the model's distribution has left over the
  drafter's, max(p − q, 0). This is the standard rule of speculative sampling:
  whatever q is, the emitted token is distributed as p, so the drafter's two
  settings move only how often a draft is taken. Where the drafter's
  distribution is close to the model's, it takes drafts the fixed draft would
  refuse. The reasons it is ignis's own code and not the vendored accept are
  in [ADR 0090](../../adr/0090-the-27bs-sampled-lanes-draw-their-drafts-and-take-them-by-an-accept-of-ignis-s-own.md).

A greedy request drafts and accepts the same way under both rules, so its text
does not change. A sampled request's text keeps its distribution under both,
but not its draws: a fixed seed reproduces a lane's text on one build, and
under `sampled`, the default, that text is not the one the same seed gives under
`fixed`, or gave in an earlier release: the distribution of the text is the
same, a seed's text is not. Neither rule changes what a stop sequence, the
reasoning budget or a JSON schema does to the run the round commits.

## The 27B's two drafters

The 27B drafts with **DFlash2** or with its own **MTP head**, one
per load, chosen at start with `--spec-backend`.
DFlash2 is the default on every card class
but the 12 GB one: every built-in profile but `rtx-12gb` loads it, at 7 draft
tokens, and `rtx5090` at 15. MTP is the 12 GB class's default,
and opt-in on the
others (`--spec-backend mtp`), for the card where DFlash2's memory is what the
context lacks. Both are verified by the same rounds, so neither changes the
text: greedy output is the spec-off text up to near-ties, and sampling keeps
its distribution.

Which drafter each [card class](profiles.md#the-built-in-profiles) starts
with, under `--profile auto`:

| Card class | Profile | The 27B's drafter |
|---|---|---|
| 12 GB, below 14 GiB | `rtx-12gb` | MTP, 7 draft tokens: DFlash2's 0.7 GB more is the context there ([ADR 0098](../../adr/0098-the-12-gb-card-class-serves-the-27b-from-a-recipe-of-our-own-under-a-byte-ceiling-on-one-lane-drafting-with-mtp.md)) |
| 16 GB | `rtx-16gb` | DFlash2, 7 draft tokens |
| 24 GB | `rtx-24gb` | DFlash2, 7 draft tokens |
| 32 GB | `rtx5090` | DFlash2, 15 draft tokens |
| 96 GB | `rtxpro6000` | DFlash2, 7 draft tokens |
| 128 GB, shared with the CPU | `dgx-spark` | DFlash2, 7 draft tokens |

Either drafter can be named on any class: `--spec-backend mtp` on the larger
ones, and on `rtx-12gb` `--qwen38-spec-backend dflash2` (at the profile's 7)
or `--spec-backend dflash2 --spec-draft-tokens N`, where the card has room for
it.

| | DFlash2 | MTP head |
|---|---|---|
| What it is | a second small model, five layers over a window of the last 2,048 positions | the checkpoint's own draft layer, one attention layer over the whole context |
| Weights | 1.08 GB, its own | 0.45 GB; it reads the target's embedding and output head |
| State per lane and retained slot | a drafter window of 40 MiB | one vector of the model's hidden size, about 10 KB |
| KV pool | unchanged | one more attention layer in every page: 17/16 of the page, so about 6% fewer tokens for the same bytes |
| Prefill | scratch for its taps in every chunk | the head runs over every prompt position, and every column the head reads is normalized |
| A shared prefix | shared as on any load | each holder keeps its own copy of the prefix's last page, which the VRAM plan holds beside the context |
| Draft rule | the sampled draft (default) or the fixed draft | the fixed draft only |
| Draft tokens | 1 to 15, required; past 7, [two round shapes](#past-seven-drafts-two-round-shapes) | 0 to 7, default 7; 0 loads no speculation |
| Tokens a round, recorded agent turns at 7 drafts | 3.83 (sampled draft), 3.45 (fixed) | 3.90 (NVFP4), 3.88 (16 GB) |
| Images | drafts after them | drafts after them |

What the choice moves is how the card's memory splits between the drafter and
the KV pool, how much a prefill and a round cost, and how many tokens a round
yields; a request's text is the model's under either. Changing the drafter is
a reload ([the VRAM plan](vram-plan.md) shows each one's lines).

## DFlash2, for the 27B

DFlash2 is a small drafter grafted into the 27B's artifact: five layers that
read the target's own hidden states over a sliding window of the last 2,048
positions. It is loaded when `--spec-backend dflash2` is set, together with
`--spec-draft-tokens` (1 to 15), and costs no VRAM
when speculation is off. The
reference also keeps a rewrite checkpoint of the drafter's window, restored
when a turn rewrites text past its chat template's rewrite boundary; ignis
never read one and retired it (snapshot format 5), because a prompt checkpoint
taken at the opener already carries the window as it stood there.

- **Acceptance.** On a replay of 200 real agent turns, sampled at temperature
  1, it averaged 3.83 tokens a round under the sampled draft, the default,
  and 3.45 under the fixed draft (one is the anchor), at 7 draft tokens
  ([the sampled draft served](../../findings/2026-11-13-the-sampled-draft-served-on-the-27b.md),
  [DFlash2 sampled acceptance](../../findings/2026-09-24-dflash2-sampled-acceptance.md)).
  Code is more predictable than prose: on one RTX 5090 lane the 27B ran about
  491 tokens per second on predictable code and 167 on free prose, 367 as the
  geometric mean over eight coding prompts, and 1,065 aggregate across eight
  lanes, at 7 draft tokens in September 2026
  ([retained slots on the host](../../findings/2026-09-28-retained-slots-on-the-host.md),
  [upstream quick wins](../../findings/2026-09-24-upstream-quick-wins-ab.md)).
  At the `rtx5090` profile's 15, a greedy JSON answer runs 794 tokens per
  second at one lane and 2,144 aggregate across eight, and free prose sampled
  at 0.6 about 185
  ([the extended round in one pass](../../findings/2026-11-30-the-27bs-extended-round-in-one-pass-served-on-the-rtx-5090.md)).
- **How many drafts.** Seven is what the built-in profiles use but
  `rtx5090`, which drafts up to 15
  ([past seven drafts](#past-seven-drafts-two-round-shapes)): served on the
  RTX 5090 against 7, structured output decoded 25 to 64% faster and no
  free-text cell fell more than 2% below
  ([finding](../../findings/2026-11-20-the-27bs-draft-window-of-15-served-on-the-rtx-5090.md)).
  On the RTX PRO 6000 seven beat four in every cell measured but one, and was
  1.6 to 3.3 times speculation off
  ([finding](../../findings/2026-10-18-rtxpro6000-profile-measured.md)). A
  load can name up to 15 on any card; off the RTX 5090 that is unmeasured for
  speed, so every other profile keeps 7.
- **The proposal head.** The drafter proposes with the target's own output head
  by default (`--spec-draft-head full`). `shortlist` uses a smaller 4-bit head
  over the 131,072 most frequent tokens, at +356 MB of VRAM; it accepted 7
  percent fewer tokens a round and was slower overall, so it is opt-in
  ([upstream quick wins](../../findings/2026-09-24-upstream-quick-wins-ab.md)).
- **Variants.** The abliterated 27B uses the same drafter. It was fitted to the
  default weights, and since the target verifies every draft, a mismatch lowers
  acceptance and nothing else.

### Past seven drafts: two round shapes

`--spec-draft-tokens` takes 8 to 15 with DFlash2.
The number is still the widest window of the load,
and such a load holds two **round shapes**, on one set of buffers:

- the **base shape**, 8 columns a lane (the anchor and 7 drafts) at every
  lane count: the round of a load at 7 drafts, token for token;
- the **extended shape**, the window + 1 columns a lane (16 at 15 drafts), at
  up to 4 lanes, so that a round never carries more than the 64 columns of 8
  lanes of 8.

Before a verify round launches, each lane asks for a shape from what its own
earlier rounds did, the **shape rule**:

- a request starts at the base shape;
- after a base round that drafted all 7 and had all 7 taken
  (`--spec-shape-enter-accepted`, 7), it asks for the extended shape;
- after an extended round, it keeps asking while that round had at least 6
  drafts taken (`--spec-shape-stay-accepted`, 6), and asks for the base shape
  again when it had fewer;
- a base round its token budget cut short changes nothing.

The **shape policy** (`--spec-shape-policy`) then turns the lanes' asks into
each lane's shape. A request alone runs at the shape it asks, and a round of 8
lanes at the base shape, under every policy. `aggregate` and `all` give a
round one shape for all its lanes, at the base shape from 5 lanes on; at 2 to 4
lanes they differ in who pays the wider round:

- `aggregate`, the default on every profile but `rtx5090`, runs the round
  extended when the drafts its asking
  requests are expected to take past position 7 exceed what the wider round
  costs every request in it: the extended round's period over the base
  round's at that lane count (`--spec-shape-period-ratios`, 1.29 at two
  lanes on the NVFP4 artifact), less one, times the tokens every request is
  expected to take a
  round. Each request's expectations come from its own last 16 verify rounds
  (`--spec-shape-estimate-rounds`); a request that asks with no extended round
  among them is granted one, so that its estimate has something to read. A
  request that does not ask then pays for its neighbour when the round as a
  whole gains. Served on the RTX 5090 at two lanes at 15 drafts, a greedy
  JSON answer beside a conversation at temperature 0.6 (FP8 exception
  weights, the context pinned at 262,144) committed 17.8% more tokens a
  second together than under `all`, the JSON answer 29.1% more and the
  conversation 12.3% fewer; a moderately predictable answer (a long JSON
  array) beside the same conversation, 1.2% more, inside the run's spread,
  with 27.6% of its rounds extended
  ([finding](../../findings/2026-11-20-the-27bs-draft-window-of-15-served-on-the-rtx-5090.md)).
- `all` runs it extended only when every lane in it asks, so no request ever
  pays the wider round for another: beside a conversation the JSON answer
  then goes extended only in the rounds where the conversation asks too
  (10.6% of that pair's rounds), and the conversation keeps its speed.
- `mixed` grants the extended shape request by request, so a
  round may carry both shapes, a **mixed round**: at 2 to 7 lanes the asking
  requests are taken one by one, the highest expected extra tokens first (at a
  tie the one refused longest), and each is granted when the drafts it is
  expected to take past position 7 exceed what its 8 more columns cost every
  request in the round: the round's period with it extended over the round's
  without it, less one, times the tokens every request is expected to take. A
  request that asks with no extended round among its last rounds comes after
  the others and is granted whenever the columns allow. A round never passes
  64 columns, so it holds one to three extended requests beside one to six at
  the base shape (or every one extended at 2 to 4 lanes). A JSON answer
  beside three conversations can then draft 15 while they draft 7. Mixed rounds
  run only at 15 drafts, on either artifact (the trellis artifact the 16 GB and
  24 GB profiles load too, [Built-in profiles](profiles.md#rtx-24gb)): any
  other load runs `mixed` as `aggregate`, and a WARN at load says so, naming
  the window and whose `mixed` it was
  (`ignis.runtime.mixed_rounds_need_15_drafts`). A request held to a
  grammar is granted as any other: the grammar's check cuts its run at its
  first miss at the shape it was granted, in a mixed round too.
  The `rtx5090` profile gives `mixed` to the NVFP4 artifact, the one served
  below, and every other profile `aggregate`; a trellis artifact runs
  `aggregate` under `rtx5090` too unless you name `mixed`, and its load log
  says so (`shape_policy=aggregate shape_policy_profile=mixed`).
  Served on the RTX 5090 at 15 drafts against the build before mixed rounds
  under `aggregate` (FP8 exception weights, the context pinned at 262,144), a
  greedy JSON answer beside three conversations at temperature 0.6 committed
  14.5% more tokens a second together, the JSON answer 35.6% more and the
  conversations 5.4% fewer (the slowest 7.9%); beside one conversation 8.2%
  more, both requests faster, since the mixed round (24 columns) is shorter
  than the extended round `aggregate` runs there (32); a moderately
  predictable answer (a long JSON array) beside a conversation 4.6% more; two
  JSON answers beside two conversations 7.5% more; a `response_format`
  JSON-schema answer beside three conversations 13.3% more, its neighbours
  faster too. A request alone, seeded, wrote the same text in the same rounds
  under both builds, each round about 0.1% longer; unseeded, a sampled
  conversation read 2.05% slower over 40 requests and code 2.45% over 20, past
  the run's 2% line, readings the seeded requests put down to the texts'
  sampling, not the rounds
  ([finding](../../findings/2026-11-23-the-27bs-mixed-rounds-served-on-the-rtx-5090.md)).
  The grant stops at the last
  mix whose graphs the load holds, and a round at a lane count where it holds
  none takes the uniform shape `aggregate` gives it; a load whose pool holds
  no mix at all (two lanes without a retained device slot,
  [the configuration reference](../configuration/context-and-speculation.md))
  runs `aggregate`, and its load log says so, and why where you named `mixed`.

The ratios (`--spec-shape-period-ratios`, the **cost table**: at 1 to 7 lanes,
the round's period with 1, 2, ... of them extended over the base round's) are
each artifact's own (`auto`) unless you name a table (four ratios alone take
the artifact's mixed entries beside them). Both artifacts' are the RTX
5090's, every entry measured against base rounds measured beside it, at
about 3.5-5K tokens of context (the ratio grows with context, so a wider
round costs a longer conversation somewhat more than its entry says; it grows
less with the extended round's one pass decoding the window once
for both chunks: at 253,440 tokens on one lane 1.265 times the base round,
measured served, against 1.48 with a decode a chunk
([finding](../../findings/2026-11-30-the-27bs-extended-round-in-one-pass-served-on-the-rtx-5090.md)),
so at long context the table leans conservative at 2 to 4 lanes if they
follow one lane, which is not measured): the
NVFP4 artifact's uniform entries 1.128, 1.29, 1.363 and 1.344 at 1 to 4
lanes (its served timing's, which that measurement read within 0.011), the
trellis artifact's 1.364, 1.407, 1.629 and 1.606. A mixed round costs about
what a base round of its columns costs, and on the NVFP4 artifact the step
from 56 columns to 64 costs nothing or less (its 56-column rounds run at a
lower clock near the card's power limit), so where a mixed entry measured
below the entry before it in its row, above its row's uniform entry or under
1, it is held at that bound
([the configuration reference](../configuration/context-and-speculation.md),
[ADR 0106](../../adr/0106-the-27bs-dflash2-verify-round-may-carry-lanes-of-both-shapes-and-a-mixed-round-is-held-to-its-base-rounds-numerical-class.md)).
On other cards they are unmeasured, and the window is provisional. A request
held to a
grammar (`response_format`, a held tool's
calls) asks as any other does: its rounds take the shape the rule and the
policy give them, the grammar's check cuts each run at its first miss at that
shape, and the rule and the policy count the drafts the model took, not the
ones the check kept. Text the drafter predicts far ahead (a JSON answer, a
long tool call's arguments) goes extended and stays there; free text rarely
takes all 7, so it stays at the base shape and decodes as at 7 drafts (a
greedy answer can differ at a near-tie where the shape changes, below). A
request evicted and restored keeps what it asked; its recent rounds, which
`aggregate` and `mixed` read, start again, and so does the count of rounds it
asked and was refused, which breaks a tie in the grant. `/metrics` counts the
rounds at each shape, each request's rounds counted
(`ignis_speculative_shape_rounds_total`: `base`, `extended`, and `mixed` for
each request of a round that ran at both, counted once, at one of the three),
the rounds of two requests or more some but not all of which asked the
extended shape, at whichever shape they
ran (`ignis_speculative_shape_split_rounds_total`, counted on each request's
rounds as the others are), and, per position up to the window, the drafts
proposed and taken.

A load past 7 drafts costs what [the configuration reference](../configuration/context-and-speculation.md)
states below 8 lanes (at 8 lanes, a few hundred bytes); the VRAM plan holds
both shapes, and the extended shape's captured graphs hold about 20 MiB
outside it. The measurement switch `IGNIS_ROUND_SHAPE=base|extended`
([Testing](../contributing/testing.md)) forces every round to one shape over
the rule and the policy. A load at 7 drafts or fewer has the one shape it had. The MTP head
keeps 0 to 7.

An extended round attends in two chunks of 8 columns (6 over `bf16` KV), the
second chunk's queries seeing what the first one's columns append. On ignis's
own route, where the load's rounds take it (an RTX 50 or RTX PRO card over
`hq-e8-2b`), both chunks run in one pass that decodes each tile of the window
once for both; on the
vendored chunked route elsewhere one chunk follows the other, each reading
the whole window. The bytes are the same on every route
([Testing](../contributing/testing.md) has the switch that gives ignis's
route its two chunks back, `IGNIS_EXTENDED_ONE_PASS=0`).

The two shapes compute a column's logits up to rounding, not bit for bit:
past 8 columns a lane the round takes other routes, and the extended round is
held to the base round's numerical class, not to its bytes
([ADR 0104](../../adr/0104-the-27bs-dflash2-verify-round-goes-past-8-columns-a-lane-and-is-held-to-its-base-rounds-numerical-class.md)),
and so is a mixed round, whose lanes take both shapes
([ADR 0106](../../adr/0106-the-27bs-dflash2-verify-round-may-carry-lanes-of-both-shapes-and-a-mixed-round-is-held-to-its-base-rounds-numerical-class.md)):
on the NVFP4 artifact its rows are held to the base round's, and on the
trellis artifact, whose rows follow a round's columns rather than its
requests, each of its rows is held, on the RTX 5090, bit for bit to the row a
round of one shape gives that request.
So a greedy answer can differ at a near-tie where a round of one shape runs in
place of the other, as it can between speculation on and off.

## MTP, for the 27B

Every 27B artifact carries the checkpoint's own **multi-token-prediction
head**: one gated attention layer and an MLP that take the model's hidden
state at a position and the token after it, and draft the token after that,
scored by the model's own output head. `--spec-backend mtp` loads it as the
27B's drafter, on every 27B artifact (NVFP4, the abliterated one, the 16 GB
one), in place of DFlash2. A round chains the head: each draft feeds the next
one, up to the draft window.

- **The draft window.** `--spec-draft-tokens` 0 to 7, fixed for the life of
  the load; 7 when unnamed, the window that committed the most tokens per
  second on the 16 GB artifact in a 13 GiB budget, over recorded agent turns.
  There windows 5, 6 and 7 came within 0.4% of each other; on the NVFP4
  artifact under `rtx5090` window 5 is estimated, from the measured round
  costs, to commit about 3.5% more than 7, a gap the size of the costs' own
  spread between launches
  ([finding](../../findings/2026-11-15-the-27bs-mtp-head-measured-on-the-rtx-5090.md)).
  A window of 0 loads no speculation: the same load as
  `--spec-backend off`, with nothing of the head bound and the same VRAM plan.
  A window a profile gives beside its own DFlash2 (`rtx5090`'s 15,
  every other built-in profile's 7 but `rtx-12gb`'s, which is the
  head's own) is DFlash2's: `--spec-backend mtp` over it takes the head's own
  default. The shape policy a profile gives beside its own DFlash2
  (`rtx5090`'s `mixed`) the head's load ignores, as it ignores every shape
  option.
- **Acceptance.** On a replay of 200 real agent turns, sampled at temperature
  1, the head committed 3.9 tokens a round at 7 draft tokens on both artifacts
  (one is the anchor): its first draft was taken 74% of the time, its seventh
  20%. DFlash2 commits 3.83 on the same turns under its sampled draft. Its
  acceptance does not fall with the context: 3.6 to 4.3 tokens a round from
  under 16K tokens to past 96K.
- **What it saves.** DFlash2's weights, its 40 MiB window in every lane and
  every retained slot, its round's scratch and the taps in every prefill chunk.
  The head's own weights are about 0.45 GB. Measured on the RTX 5090, the
  plan of an MTP load holds 1.01 GB less than the same DFlash2 load outside
  the KV pool on the NVFP4 artifact under `rtx5090` (8 lanes) and 0.80 GB less
  on the 16 GB artifact under `rtx-16gb` (2 lanes). In a 13 GiB budget, a
  16 GB card less 3 GiB of desktop, the 16 GB artifact loads 131,072 tokens
  of context under MTP where DFlash2 adapts to 65,536
  ([the VRAM plan](vram-plan.md#what-the-27bs-drafter-holds)).
- **What it buys.** Against the same load at window 0, decode ran 1.3 to 2.3
  times as fast on the NVFP4 artifact and 1.3 to 2.9 times on the 16 GB one,
  at one lane and at the load's lanes, on agent requests and on 32K-token
  prompts, greedy and sampled; least where several lanes share long contexts.
- **What it costs.** Its attention state spans the whole context, as the head
  was trained: one more attention layer in every KV page, so the same bytes
  hold about 6% fewer tokens. Each sequence keeps one more vector, the model's
  last hidden state, so that its next step can build the head's row. Under
  `hq-e8-2b` the head's layer takes its share of the residual window. A
  prefill runs the head over every position of the prompt: on the RTX 5090
  the NVFP4 artifact's time to first token at 8K and 32K tokens is 13% longer
  than at window 0, and the 16 GB artifact's prefill takes 6% longer. A round chains the head
  once a draft, each step the head's layer
  and the model's whole output head: 1.2 to 1.4 ms a step on the NVFP4
  artifact at one lane (2.6 ms at eight lanes 64K tokens deep), 0.8 to 1.1 ms
  on the 16 GB one, so at 7 draft tokens the head takes 28 to 40% of a round.
  Each holder of a
  shared prefix (the request that published it and every request that claims
  it) keeps its own copy of the prefix's last page, because the head's row at
  the prefix's last position is built from each holder's own next token; the
  VRAM plan holds a page a lane and a page a retained slot for those copies
  beside one context, and admission never hands them out
  ([the VRAM plan](vram-plan.md)).
- **When to choose it.** When DFlash2's memory is what your context lacks:
  on a 16 GB card, or on any card whose plan adapts the context down under
  DFlash2. On a 12 GB card `rtx-12gb` chooses it for you. The head commits as many tokens a round as DFlash2 on agent
  traffic and far more tokens a second than no speculation, for about 0.8 to
  1 GB less than DFlash2. Where DFlash2 fits at the context you need, it stays
  the default. On the 12 GB class's artifact, `qwen3.8-27b-12g`, held to a 12 GiB
  budget on the RTX 5090, the two were measured side by side: DFlash2 decodes
  409, 348 and 321 tokens a second at 8,192, 65,536 and 130,560 tokens of
  context against the head's 294, 251 and 228, and the context is 131,072 under
  either, with a KV pool of 150,720 tokens against 214,144.
- **One rule.** The head drafts the fixed draft at every temperature: a
  request that samples takes each draft with the model's probability of it.
  DFlash2's own settings are ignored on an MTP load, wherever you name them:
  the shortlist head, the draft rule, the drafter's temperature factor and
  top-p, and the shape options
  ([where a draft setting counts](#where-a-draft-setting-counts)).
- **On an RTX 30 or RTX 40 card.** The head drafts there as on Blackwell, on
  the 16 GB entries those cards load. Its five matrices multiply on ignis's own
  route, in the forms those cards run at full rate: on the CUDA cores for a
  round's few rows, on the integer MMA for a prefill's and a wide commit's,
  each activation carried in 16-bit fixed point, so the head computes what it
  computes on Blackwell within the rounding of its outputs, and the VRAM plan
  is the same. The load's `ignis.runtime.decode_routes` line names the route as
  `mtp_head_linear`: `ours` there, `vendored` on an RTX 50 or RTX PRO card,
  `none` on a load without the head.
- **Images.** The head drafts after an image, with vision on as every
  built-in profile turns it on, under either vision residency. Where the next
  token is an image placeholder, the head takes the image's row the model
  itself took there, and it reads the image's positions as the model does, so
  the text after the image is drafted as text is.
- **Everything else is a DFlash2 load's.** Prompt reuse, retained slots,
  KV-RAM and KV-disk carry the head's state with the sequence, and a blob
  written by one drafter is refused by another, by name, and prefilled again.
  The load's log names the drafter and the window in `ignis.model.loaded`'s
  `speculation` (`mtp draft_tokens=7`, or `off (mtp draft_tokens=0)`); the
  request log's `spec.*` fields and the `ignis_speculative_*` counters mean
  what they mean under DFlash2.

## MTP, for Flash-Next

Flash-Next has its own multi-token-prediction head, a one-layer drafter that
combines the trunk's state with the next token's embedding and drafts the token
after it. It comes in a small companion container beside the artifact, and
`--spec-backend mtp` without it refuses the start
([models and artifacts](models-and-artifacts.md)). The head accepts 80 to 83
percent of the first four drafts on the engine's own states
([MTP phase A](../../findings/2026-10-06-flash-next-mtp-phase-a.md)).

It costs about 1.1 GB of VRAM, taken from the expert cache rather than the
context, whatever the number of drafts.

MTP stays on for prompts with
images, with nothing to set. Where the next token
is an image placeholder, the head takes the image's row that the model itself
took there, and it reads the image's positions as the model does. Greedy output
with MTP on is the same as with it off, up to near-ties, as for text.

## MTP, for Qwen4-35B-A3B

[Qwen4-35B-A3B](models-and-artifacts.md#qwen4-35b-a3b) drafts with
its own MTP head too: one layer, like Flash-Next's, the `mtp` part of the
model's `.ignis` file, so the catalog's download brings it with the model; a
`.ninfer` artifact of the model takes it from a companion container beside it,
`qwen4_35b_a3b_mtp_3p0-v2.ninfer`.

At 2 draft tokens, on the RTX 5090, a request
alone writes 1.23 (prose) to 1.69 (code) times as fast as with speculation off,
about 370 to 505 tokens a second against 300. Recorded agent requests write 1.45
to 1.56 times as fast, and four requests at once 1.08 to 1.12 times
([finding](../../findings/2026-12-06-qwen4-35b-a3bs-speed-at-the-end-of-810.md)).
With all eight lanes busy it drafts nothing.

The catalog's four Qwen4-35B-A3B files hold the head Qwen
published later (its revision `c93e56b8`), the rest of each file as it was
([GitHub #972](https://github.com/gpillon/ignis/issues/972)). It is taken
about as often at its fourth draft as at its second, where the earlier head's
later drafts were seldom taken. At the same 2 drafts on the RTX 5090, a request
alone writes prose at about 372 tokens a second and code at 553, and recorded
agent requests at 450 to 490
([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
A file downloaded before keeps loading, with the earlier head; to get the new
one, download the model again.

Every built-in profile lets the head draft up to 7 tokens a round,
and prices a verified column and a step of its chain at 0.2 of a round each
(`spec.draft_column_cost` and `spec.draft_step_cost`, below): at the measured
0.075 and 0.05 a window of 7 drafted past what is taken on prose and
conversation, and prose wrote slower than at 2 drafts. At 0.2 the RTX 5090
writes code at 752 tokens a second, JSON at 748, conversation at 487, prose at
375 and recorded agent requests at 597, and two and four requests at once as
fast as at 2 drafts or faster. On a rented RTX 5070 Ti held to the 16 GB class's
plan and a rented RTX 3060 12 GB, against the 2 drafts before, code writes 21%
and 22% faster, JSON 30% and 26%, conversation 7% and 9%, prose 0.5% and 3%,
and four requests at once 10% and 13%, where 2 drafts had written them 5 to 7%
slower than no drafting
([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
`rtxpro6000`, `dgx-spark` and `rtx-24gb` turn it on as `rtx5090` does, at 8
lanes, and `rtx-16gb` and `rtx-12gb` at 4 lanes and a row budget of 8 written
out, which a window of 7 needs: at 5 rows it wrote what 4 drafts write
([profiles](profiles.md#rtx-16gb)). From 0.12.1 the profiles price a step of
the chain at 0.073 of a round of one row, its rounds being priced by their rows
([the head drafts as many as pay](#qwen4-35b-a3bs-two-drafters)), and the
head takes up to 32 rows a round
([the row budget](#the-row-budget)). `--qwen435ba3b-spec-draft-tokens 2` with
`--spec-draft-column-cost 0.075` gives back the earlier window and cost of a row. With no profile it is
**off until you turn it on** with `--spec-backend mtp`, and `--spec-backend off`
turns it off. A load without speculation never opens the
companion. A load with it refuses, by name, a companion that is
missing, is another model's, or was made for another copy of the artifact.

It takes the same settings as Flash-Next's: 1 to 7 draft tokens (2 when you name
none) and the row budget below. Greedy output with it on is the same as with it
off, up to near-ties.

## Qwen4-35B-A3B's two drafters

Qwen4-35B-A3B drafts with its MTP head or with **DFlash2**, one per
load, chosen at start with the 27B's settings. The head stays the default,
where a profile turns drafting on; DFlash2 is opt-in:

```sh
ignis-server --qwen435ba3b-spec-backend dflash2 --qwen435ba3b-spec-draft-tokens 7
```

DFlash2 here is the model publisher's drafter, converted to NVFP4 by ignis, in a
file of its own beside the artifact, `qwen4_35b_a3b_dflash2_nvfp4-v2.ninfer`,
the `dflash2` part of a `.ignis` file that holds it, or, beside a `.ignis` file
that does not, `qwen4_35b_a3b.dflash2.ignis`, which adds the part to it
([a part that comes later](models-and-artifacts.md#a-ignis-model)). Both of
the catalog's files, `qwen4-35b-a3b-nvfp4` and
`qwen4-35b-a3b-trellis-3bpw`, hold it as their `dflash2` part, so a download
brings the drafter and DFlash2 drafts with nothing beside it
([its two files](models-and-artifacts.md#its-two-files)). 0.11.3's trellis file
does not hold it: under `--download-path` it is kept and loaded as it is, and
DFlash2 is refused there, naming the drafter. To draft with DFlash2, move that
`qwen4_35b_a3b.ignis` aside and download the file that holds it, about 27.6 GB:
`ignis-server model download qwen4-35b-a3b-trellis-3bpw`. A
load that does not draft with it never opens the file and spends no memory on
it; one that does refuses, by name, a drafter that is missing, incomplete or
another model's, before the model's checksum is read and anything loads
(`ignis.model.dflash2_drafter_refused`), at a start and on a switch alike.

| | MTP head | DFlash2 |
|---|---|---|
| What it is | the checkpoint's own draft layer | a second small model, five layers over a window of the last 2,048 positions |
| Weights | 0.36 GB, in its companion | about 0.22 GB, NVFP4, a part of the model's file |
| State per lane and retained slot | one more attention section in the pool | a drafter window of 10 MiB |
| Draft tokens | 1 to 7, 2 when you name none | 1 to 7, always named for it |
| Draft rule | the sampled draft (default, on its draft vocabulary) or the fixed draft | the fixed draft |
| Drafts a lane at 1, 2, 3, 4 and 5 or more lanes, 8 rows | those of 2 that pay, each round, up to 2, 2, 1, 1; 0 (at 2) | those of 7 that pay, each round, up to 7, 3, 1, 1; 0 (at 7) |

**Name its window.** A window a profile gives the head is the head's: under
every built-in profile, `--qwen435ba3b-spec-backend dflash2` alone refuses the start and asks
for `--qwen435ba3b-spec-draft-tokens N`; `--spec-backend dflash2
--spec-draft-tokens N` for every model works too, N up to 7. A switch to
Qwen4-35B-A3B drops a DFlash2 with no window of its own or with the 27B's past
7, which were named for the 27B (`make start` passes an unscoped
`--spec-backend dflash2` at the profile's window), and names the flag, as it did
before this model had a drafter; a live change that names it so is refused
with the flags it needs.
The 27B's own DFlash2 settings (the sampled draft, the shortlist head, the round
shapes) are ignored here: a request that samples verifies the drafter's fixed
draft.

**A conversation that comes back keeps drafting.** DFlash2's window is part of
a conversation's state, so prompt reuse, KV-RAM, KV-disk and a live move carry
it, with the drafts its next round takes: a conversation brought back from host
RAM or from disk, or claimed from a checkpoint, drafts the tokens it would have
drafted had it never left, and writes the same text. Each of its retained
images is 10 MiB larger for it. State a load with another drafter left, the MTP
head's or none, is never read as DFlash2's, nor the reverse: that conversation
reads its prompt again
([the KV cache and prompt reuse](kv-cache-and-prompt-reuse.md#when-reuse-misses)).
So is state saved with another DFlash2 file: the drafter's identity includes its
file's content hash (the load log's `ignis.runtime.dflash2` line and the `file`
label of `ignis_speculative_drafter_info` show it), so a conversation saved
before the file was rebuilt reads its prompt again, and its text is the text
without drafting.

**Several requests share the rounds.** Lanes share the round's verify rows
([the row budget](#the-row-budget)), so each drafts fewer tokens as requests
join, and from five at once a round is a plain one. That round still feeds
DFlash2's window, so it drafts again as soon as fewer requests are running.

**It verifies the drafts that pay.** DFlash2 proposes its whole
block every round and says how sure it is of each draft: the share its pick
holds of the 16 candidates its selector scored. A request alone then verifies,
each round, the drafts whose chance of being taken pays for the time their
columns add to the round, at least one: most of the block on code and JSON,
one or two on prose. Requests running together share their rounds, and every
column of a round is a row for each of them, so their round
verifies the number of drafts that pays over all their drafts together, within
what the row budget leaves each: two requests writing prose verify one draft
each where the budget would let them verify three, and a request writing code
beside them lends the round its longer drafts. Past 8 rows a round's time
takes a step that the cost of a column does not see: on the RTX 5090, from
0.12.1, two requests at 3 drafts each (8 rows) take 8.5 ms a round and at 4
(10 rows) 9.8, three requests 7.9 ms at 1 draft and 10.3 at 2, and past the
step a row costs less than within 8 (0.12.0 computes a round past 8 rows in
launches of 8 rows, at about 1.6 times a round of 8)
([finding](../../findings/2026-12-18-qwen4-35b-a3bs-dflash2-rounds-on-the-rtx-5090-timed-again-with-a-round-past-8-rows-in-one-launch.md)).
So on the `rtx5090` profile a round of one to four requests is priced at the
time measured on that card for as many requests and drafts
(`--spec-draft-round-costs rtx5090`, the profile's): each round its requests
verify the number of drafts that commits the most tokens for that time, past 8
rows only where the drafts pay for the step. Those times are of rounds that
read their dense matrices once past 8 rows
([the row budget](#the-row-budget)). Past 8 rows needs a row budget
past 8: `--qwen435ba3b-spec-draft-rows 16` lets two requests sure of their
drafts verify up to 7 each, three up to 4 and four up to 3, where 8 rows leave
them 3, 1 and 1. Served on the RTX 5090 at 16 rows from 0.12.1, four requests
writing code wrote 19 to 21% more tokens a second than at 8 rows and two
requests the same to 5% more; on sampled text it wrote between 4.5% fewer (two
requests) and 3% more. On 0.12.0, whose rounds past 8 rows take longer, 16
rows wrote 3 to 12% fewer at two to four requests. The default stays 8 rows: one, three and five to eight requests were
not served at 16. A request
alone is priced so too: its first drafts cost the card a little more than the
cost of a column says and its last ones less, so it may verify a draft fewer or
one more than that cost would give it. Priced at the cost of a column (`--spec-draft-round-costs linear`, every
other profile's), and from five requests on, a round stays within 8 rows,
whatever the budget: those 8 rows are a setting,
`--spec-draft-length-rows` (2 to 32), for a card or a build where a wider round
pays, and a round stays within the row budget too, so a wider value counts
beside a wider budget.
From five requests on, a row budget of twice the requests or more
(`--spec-draft-rows`, 10 at five, 16 at eight) still lets each verify one draft,
10 to 16 rows a round, and `--spec-draft-column-cost 0` verifies every draft the
budget leaves each, whatever the rows. Such a round is computed as
[the row budget](#the-row-budget) says: its dense matrices are read once for
all its rows.
Every draft verified and found wrong was
time spent: on the RTX 5090 a round with one draft takes about 5.4 ms and each
further draft about 0.4 ms more, so verifying all 7 every round wrote prose,
which takes 1.9 tokens a round of them, at 266 tokens a second, against 339 at
2 drafts a round. `--spec-draft-column-cost` is that
cost of a column, as a share of a round that verifies none (`0.075` measured
there, and again on 0.11.3's faster rounds); `0` verifies the whole window
every round, as before. The built-in profiles set `0.2`, the MTP
head's ([above](#mtp-for-qwen4-35b-a3b)), and DFlash2 wrote no slower
at it on the RTX 5090, whole or held to 16 GB, verifying fewer drafts a round
([finding](../../findings/2026-12-15-qwen4-35b-a3bs-dflash2-at-the-mtp-heads-column-cost.md)). The text is the
model's at any length, every token the target's choice: within 8 rows a row's
result has the same bits whatever the width and the rows of its round, so
greedy output is the same as with drafting off, and past 8 rows (on an RTX 30
or RTX 40 card from 2 rows) the same up to
near-ties ([the row budget](#the-row-budget)); it is the same on every run
([ADR 0112](../../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md)).
The length goes with the drafts a conversation carries, so one that comes back
verifies what it would have.

**A request that samples draws the head's drafts.** At a
temperature above 0, each draft is drawn from the head's own distribution over
its best tokens of the draft vocabulary, 16 at most, and taken by the ratio of the
model's probability to the head's
([the sampled draft](#acceptance-under-sampling)), where before the head's best
token was taken with the model's probability of it. On
recorded agent requests at temperature 1, top-p 0.95 and top-k 20 it commits about
16% more tokens a round and writes about 8% faster on the RTX 5090
([finding](../../findings/2026-12-16-qwen4-35b-a3bs-mtp-head-drawing-its-drafts-on-lanes-that-sample.md)).
The text keeps the model's distribution; a seed's text is not the one it gave
before, and a greedy request's is unchanged. `--spec-draft-rule fixed` goes
back to the earlier rule.

**The head drafts as many as pay.** The MTP head, which makes its
drafts one after another, says how sure it is of each too: the share its pick
holds of the draft vocabulary's rows, and on a request that samples its square
root. It states them surer than they turn out, so the chance it hands on is
corrected to the share of such drafts a round takes: one it is 95% sure of,
about 63%. The requests of a round, one alone or several, then draft one more
token together only while a longer window, each request's later drafts taken
as often as its last, would write more tokens for the round's time than the
best window their drafts already make, up to the window, and verify the drafts
that pay over all of theirs. The round's time is priced by its rows, as shares
of a round of one row: up to 8 rows `--spec-draft-column-cost` a row, past
them, on a card where such a round reads its dense matrices once
([the row budget](#the-row-budget)), a base and a smaller cost a row
(`--spec-draft-wide-round-cost`, `--spec-draft-wide-row-cost`), and each step
of the head's chain (`--spec-draft-step-cost`). No clock is read and nothing is
timed at start: the same text gives the same lengths on every run. A
`--spec-draft-column-cost` of `0` drafts and verifies the whole window every
round.

**How to choose.** On the RTX 5090 the head writes recorded agent requests
faster than DFlash2, 585 tokens a second against 396 at the
profiles' costs ([finding](../../findings/2026-12-15-qwen4-35b-a3bs-dflash2-at-the-mtp-heads-column-cost.md)), 443 against 387 with the earlier head
([finding](../../findings/2026-12-06-qwen4-35b-a3bs-speed-at-the-end-of-810.md)),
so it is the default: an agent's answers are mostly tool calls and their
arguments, where DFlash2's long drafts are seldom taken (about 2.5 tokens a
round at 7 drafts, against the head's 3.9 and DFlash2's own 5 to 6 on code)
while each of its rounds costs more than the head's. On code DFlash2 writes 4
to 8% faster than the head at 7 drafts. Verifying only
the drafts that pay, DFlash2 writes conversation, prose and agent requests faster
than no drafting: prose at 357 tokens a second against 302 with none, where
verifying all 7 every round wrote it no faster than none
([finding](../../findings/2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)). DFlash2 is the better choice
for one or two requests at a time on text the model writes predictably, such as
code and JSON, which it writes about one and a half times as fast as the head.
With three or four requests at once, a round within the default 8 rows leaves
DFlash2 one draft a lane, whatever drafts pay, a round a replay of #834's
measured costs priced above the tokens it adds on prose and conversation
([finding](../../findings/2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md));
served four requests at once, it wrote 807 tokens a second against 770 with none
and the head's 864
([finding](../../findings/2026-12-06-qwen4-35b-a3bs-speed-at-the-end-of-810.md)).
A row budget of 16 lets the `rtx5090` profile's measured rounds give three and
four requests up to 4 and 3 drafts each, where those pay; served, from 0.12.1
four requests writing code were about a fifth faster than at the default 8. A row budget of 5 (`--qwen435ba3b-spec-draft-rows 5`) steps
DFlash2 aside from three requests, at the price of at most 4 drafts a round for
one request and 1 each for two, where 8 rows leave one request 7 and two
requests 1 to 3. The earlier head at 2 drafts was faster than no drafting from one to
four, and steps aside from five. On a 16 GB card, where a drafter's memory comes out
of the expert cache, DFlash2 verifying all its drafts was slower than no drafting
on agent requests, and the head, `rtx-16gb`'s, writes them about a fifth faster than none
([finding](../../findings/2026-12-05-qwen4-35b-a3bs-two-drafters-on-the-recorded-agent-requests.md)).
Of the room for conversations DFlash2 takes less:
about 0.45 GB at the `rtx5090` profile's eight lanes (its
weights, a 10 MiB window a lane, its round, its scratch and its narrower
rounds' graphs), 3.8% of the KV
pool's tokens on a 28 GiB budget, where the head costs about 12% of them, its
attention section being in every page. A request that samples verifies DFlash2's
fixed draft, or the head's [sampled draft](#acceptance-under-sampling): DFlash2's
own was priced on this model at under 5% more tokens a round and is not built. Both are verified by the same
rounds, so neither changes the text: greedy output is the spec-off text up to
near-ties, and sampling keeps its distribution. The start's
`ignis.runtime.flash_next_plan` line names the drafter and what it takes, and
the [Monitor](../playground/monitor.md) names it beside its acceptance.

### The draft vocabulary

Both of Qwen4-35B-A3B's drafters score a **draft vocabulary**: a
draft step reads the model's output head only for a list of 81,878 tokens, a
third of its 248,320, where reading the whole head was most of what a draft step
cost. The list is built into ignis for this model, so it needs no download and
no new file. Flash-Next and the 27B draft over the whole head, as before
([ADR 0111](../../adr/0111-qwen4-35b-a3bs-drafting-head-scores-a-draft-vocabulary-built-into-the-program.md)).

The list is every token of the corpus the MTP head was converted on (code and
documentation, chat turns, English, Italian and Chinese text, maths, German and
Japanese test text), the first 65,536 of the tokenizer's tokens (it numbers them
in the order it learned them, the most common first) and every special token of
the model's tokenizer, the tool call's among them. The verify round still reads the whole head, so the list
changes no answer: greedy output is the spec-off text up to near-ties, as before.
A token outside the list is still written; it is only never drafted, so a text
made mostly of such tokens drafts less, as Japanese, whose tokens the list holds
least, can. On the RTX 5090 the
list takes about 0.4 ms off each round of the MTP head and 0.2 ms off each of
DFlash2's, with the drafts within a few percent of the whole head's
([finding](../../findings/2026-12-05-qwen4-35b-a3bs-drafting-head-on-a-draft-vocabulary.md)). The start's
`ignis.runtime.flash_next_plan` line names the list (`draft vocabulary 81878 ids`
in its `speculation` attribute), and its ids, under a megabyte, are part of the
drafter's line of the VRAM plan.

The MTP head reads its list up to seven times a round, so its load also keeps a
**four-bit copy** of the list's rows, made on the card as the model loads: 84 MB,
on the same line of the plan. A draft step ranks the list on the copy, then
scores the best rows, 16 at most, on the model's own 8-bit head: the draft and
how sure the head says it is come from there. On the texts measured the drafts
are those of the 8-bit rows, at about 0.06 ms less a step on the RTX 5090
([finding](../../findings/2026-12-16-qwen4-35b-a3bs-mtp-head-drafts-from-a-four-bit-copy-of-its-draft-vocabulary.md)).
There is nothing to set: the copy comes and goes with the list. DFlash2, which
reads its list once a round, keeps to the 8-bit rows and holds no copy.

It can be turned off, to measure what it costs on text it holds
least: `--qwen435ba3b-spec-draft-vocab false` (or `--spec-draft-vocab false`,
which Flash-Next ignores) makes both drafters score the whole head,
at the price of the time the list saves. The MTP head then no longer
says how sure it is of each draft, so it drafts and verifies its whole window
every round, and the draft length's settings are ignored for it; DFlash2 still
verifies the drafts that pay. Greedy output is the spec-off text up to
near-ties either way, and the start's line names no list. It is fixed for the life of the load: a change reloads the
model.

## The row budget

A verify round carries `lanes x (drafts + 1)` **rows**. More rows cost more per
round, so a drafter on Flash-Next or Qwen4-35B-A3B (either of its two) caps the
rows a round may take across all lanes (`--spec-draft-rows`; `0`, the default,
means 8). Each lane drafts

```text
min(draft tokens, rows / lanes - 1)
```

so a budget of 8 with 3 draft tokens gives 3 drafts at one or two active lanes,
1 at three or four, and none from five lanes on. Drafting is spent on the lanes
that are few enough to afford it, and a busy server falls back to plain rounds.

Eight is the default because up to 8 rows every linear layer takes its
single-token decode route. On Flash-Next, past 8 they switch to tensor-core
routes whose sums run in a different order, so the output is held numerically
equivalent to speculation off rather than token for token: it can differ where
two tokens are nearly tied ([ADR 0056](../../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)).
On Flash-Next it also
costs: on the RTX PRO 6000 a round past 8 rows took 64 to 80 ms against
about 19.5 ms at 8, so every wider budget ran 0.42 to 0.84 times the default
([finding](../../findings/2026-10-18-verify-rows-on-the-rtx-pro-6000.md)).

On Qwen4-35B-A3B a round past 8 rows reads its dense matrices once for all its
rows, on the tensor cores, and its routed experts once too, where a round
computed 8 rows at a time reads them again for every 8: a wide budget's
rounds take less time. The routed experts give the same result either way.
The dense matrices' sums run in another order, so past 8 rows greedy output
may part from speculation off's where two tokens are nearly tied, as on
Flash-Next; within 8 rows it stays the same
([ADR 0056](../../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)).
The quality does not move: the KLD against the BF16 model stays within the
[quality rule](../configuration/speed-options.md). The dense matrices of a
load that holds them in six bits (`--model-dense-six-bit`) are read 8 rows at a
time, every row with speculation off's bits.

**On an RTX 30 or RTX 40 card a round reads them once from 2 rows**, from
0.12.1. Within 8 rows a round computes its dense matrices a row at a time,
which on the RTX 5090 is the faster way for so few rows (a round of
8 rows: 7.8 ms against 10.0 read once). On an RTX 30 or RTX 40 card it is the
slower one: on an RTX 3090 with the trellis file a round of 2, 4 and 8 rows
takes 14.6, 19.3 and 27.8 ms a row at a time and 12.6, 16.8 and 19.4 read
once, so one request writes code 16% faster (144 to 167 tokens a second) and
sampled text 12% (112 to 125). Two requests or more write the same: their
rounds already pass 8 rows
([finding](../../findings/2026-12-18-on-an-rtx-3090-a-qwen4-35b-a3b-verify-round-within-8-rows-is-faster-in-one-launch.md)).
So those cards read them once from 2 rows, under either drafter (DFlash2's
rounds take the same route and were not timed), the card the
source of the setting (`--spec-draft-launch-rows`, `9` on every other card).
There one request's greedy text too may part from speculation off's where two
tokens are nearly tied; the KLD against the BF16 model stays within the
quality rule (0.994 times, read on the RTX 5090 with the setting at 2), and
`--qwen435ba3b-spec-draft-launch-rows 9` keeps a round within 8 rows on
speculation off's bits. Not measured on an RTX 4090.

On the RTX 5090 with the NVFP4 file, 900-token answers about source files, at a
budget of 8 (the default), 16 and 32 rows, 7 drafts, the whole window verified
past 8 (`--spec-draft-column-cost 0`), tokens a second for each request
([finding](../../findings/2026-12-17-qwen4-35b-a3bs-verify-rounds-past-8-rows-in-one-launch-a-product.md)):

| Requests together | Drafter | 8 rows | 16 rows | 32 rows |
|--:|---|--:|--:|--:|
| 8 | MTP head | 142 | 161 | 176 |
| 4 | MTP head | 274 | 303 | 281 |
| 8 | DFlash2 | – | – | 157 |
| 4 | DFlash2 | – | – | 207 |

For one request the budget of 8 already holds every draft.

**Qwen4-35B-A3B's MTP head takes 32 rows** from 0.12.1, unless the dense
matrices are in six bits. Named by no one, its row budget is 32, and its draft length allots
within them, past 8 rows only where the drafts pay for the round's price
([the head drafts as many as pay](#qwen4-35b-a3bs-two-drafters)); elsewhere,
and for DFlash2, it stays 8. A budget a profile names is kept (`rtx-16gb` and
`rtx-12gb` name 8). On the RTX 5090 eight requests at once write code 72% faster
than at 8 rows and sampled text 34%, four 39% and the same; with the trellis
file 67% and 29%, and four 30% faster and 3% slower. On an RTX 4090
and an RTX 3090, with the trellis file, eight requests write code 92% and 101%
faster and sampled text 79% and 87%, four 46% and 60%, and 29% and 45%.
([finding](../../findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md)).
One request never goes past 8 rows, its 7 drafts and the
token it writes; with two requests or more, a round past 8 rows can make the
greedy text differ from speculation off's where two tokens are nearly tied
([ADR 0056](../../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)),
and on an RTX 30 or RTX 40 card one request's round can too, read once from 2
rows. `spec.draft_rows: 8` (`--qwen435ba3b-spec-draft-rows 8`) keeps it the same,
every round within 8 rows (on an RTX 30 or RTX 40 card with
`--qwen435ba3b-spec-draft-launch-rows 9` beside it).

A budget past 8 also reserves the wider rounds' VRAM, taken from the expert
cache.

## Why MTP is off on the RTX 5090 and on for the RTX PRO 6000

The two cards differ in where Flash-Next's experts are.

On a **32 GB RTX 5090** the experts are in host RAM and the VRAM cache holds
only part of them. Decode there is bound by copying the experts a token needs
across PCIe (Gen 3 on the measured host). A verify round selects experts for
every column, so it copies more of them, and speculation barely reduces the
copies per token. Measured on 2026-10-07: one lane runs 1.02 to 1.30 times
faster, and two and three lanes run 7 to 15 percent slower at the default row
budget (1 to 2 percent slower at `--spec-draft-rows 3`, which drafts at one lane
only), before counting the 1.1 GB the head takes from the cache
([finding](../../findings/2026-10-07-flash-next-mtp-speculation-is-pcie-bound.md)).
So MTP is off by default there, and worth turning on only for one user or one
agent at a time (`--spec-backend mtp --spec-draft-rows 3`, or one lane).

On a **96 GB RTX PRO 6000** the cache holds nearly every expert, few cross PCIe,
and decode is limited by streaming weights as the 27B's is. There speculation
pays wherever it drafts, and the `rtxpro6000` profile turns it on with 3 draft
tokens. Measured on a Server Edition, with every lane decoding: one lane 1.85
times speculation off on code and 1.44 times on prose, two lanes 1.24 to 1.53,
four 1.12 to 1.19, and eight 0.97 to 0.98 (no drafts at that width, only the
head's fixed cost). With simulated agents, whose lanes wait on tools between
turns, four agents generated 1.21 times the tokens and eight 1.05 times
([finding](../../findings/2026-10-18-rtxpro6000-profile-measured.md)).

## Where the knobs are

`--spec-backend` (the 27B's and Qwen4-35B-A3B's `dflash2` or `mtp`, Flash-Next's
`mtp`), `--spec-draft-tokens`, `--spec-draft-rows`,
`--spec-draft-head`, `--spec-draft-rule` and the sampled draft's
`--spec-drafter-temperature-factor` and `--spec-drafter-top-p` are in
[context, KV and speculation](../configuration/context-and-speculation.md);
the choice of when to turn Flash-Next's MTP on is worked through in
[Flash-Next speculation](../configuration/flash-next-mtp.md). The profiles set
them per card ([profiles](profiles.md)).

### Where a draft setting counts

A draft setting counts only where the speculation that reads it
runs. Elsewhere it is ignored wherever you name it (a flag, an env var, a
config file, a profile or a live change): nothing is refused, dropped or
logged for it.

- **Speculation off.** Under `--spec-backend off`, for both models or for one
  (`--qwen38-spec-backend off`), and with no backend at all, every draft
  setting is ignored: the window, the head, the draft rule and the drafter's
  two settings, the shape options, the row budget and Qwen4-35B-A3B's column
  and step costs and costs past 8 rows, the rows a round reads its matrices
  once from, the draft length's rows and round
  costs and the draft vocabulary. A config file
  keeps them, and a `PATCH` that turns speculation off leaves them there, so
  turning it back on runs them again.
- **An MTP head.** Beside `--spec-backend mtp`, on any model, the settings
  only DFlash2 reads are ignored: the shortlist head, the shape options and
  the draft length's round costs, and the draft rule, the drafter's two
  settings, the column cost, the step cost, the costs past 8 rows, the draft
  length's rows and the draft vocabulary but on Qwen4-35B-A3B, whose head
  reads them all (the rule, its settings, the costs and the rows on its draft
  vocabulary alone: with it off, the head ignores them); its rounds are priced
  by their rows on every profile, never at measured round times. The head's own window counts,
  and a window past its range is still refused, except on a switch where a
  profile chose the head: `--spec-draft-tokens 10` for the 27B's DFlash2 leaves
  Qwen4-35B-A3B's head the window of its profile, and the log names the flag.
- **The other model's drafter.** A setting only the 27B's DFlash2 reads is
  ignored on a Flash-Next or Qwen4-35B-A3B load, Qwen4-35B-A3B's DFlash2 among
  them, and on a switch to one, the row budget is ignored on the 27B, and
  the column cost, the step cost, the costs past 8 rows, the draft length's
  rows and round costs and the draft vocabulary on Flash-Next, whose head
  states no chance and has no list, and so are the rows a round reads its
  matrices once from, which both of Qwen4-35B-A3B's drafters read. DFlash2
  ignores the step cost and the costs past 8 rows, the MTP head's alone.

So a profile's DFlash2 settings beside `off` change nothing, and the effective
configuration (`config print`, `GET /v1/config`) writes them as they resolved
and reads back to the same load. A file `config generate` writes does too,
but for the 27B's shape policy where a profile gave it, which the file leaves
to the profile, so that a start from it keeps `rtx5090`'s `mixed` the NVFP4
artifact's ([profiles](profiles.md#rtx5090)); written as `config print` or
the Playground's download shows it, the policy reads back as yours. What a
load runs is in its `ignis.model.loaded` line.
