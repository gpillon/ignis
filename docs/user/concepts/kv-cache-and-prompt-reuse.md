---
title: "The KV cache and prompt reuse"
description: "How the KV pool, retained state and the host and disk tiers let a request skip work an earlier request did, what that saves, and when it does not apply."
sidebar:
  order: 3
---

Every request carries history: the system prompt, the tools, the earlier turns
of a conversation. Reading that history is the expensive part of a request, and
it is the same history the last request read. ignis keeps the result of that
reading and gives it to the next request whose prompt starts the same way. This
page explains what is kept, where, for how long, and what it saves.

## What a sequence is made of

A sequence (a request in flight) holds three kinds of state:

- **KV pages.** The keys and values of the full-attention layers, in fixed-size
  pages of 64 tokens ([ADR 0045](../../adr/0045-the-kv-pool-follows-residency-and-state-goes-down-to-disk.md)).
  They grow with the context.
- **Recurrent state.** The text models are hybrids: the 27B has 48
  linear-attention layers, Flash-Next 36 and Qwen4-35B-A3B 30.
  Each keeps a fixed-size recurrent state that summarizes everything read so
  far. On the 27B it is about 144 MiB per sequence, whatever the context, and on
  Qwen4-35B-A3B 60 MiB.
- **Small extras**: the convolution history of those layers, the position, and
  the window of exact recent keys that the compressed KV format keeps.
- **The drafter's state**, on a load that drafts: the DFlash2 drafter's window
  of the last 2,048 positions (40 MiB on the 27B; on Qwen4-35B-A3B,
  10 MiB) or an MTP head's attention state. It moves with the rest, so a
  conversation that comes back from KV-RAM or from disk drafts as it would have
  ([speculative decoding](speculative-decoding.md#qwen4-35b-a3bs-two-drafters)).

The **KV pool** is the device memory for the pages. It is shared by all the
lanes, and a request is charged for the pages it has used, so a lane costs its
state, not a whole context. The serving KV format, `hq-e8-2b`, stores a token in
9,216 bytes on the 27B where BF16 would need 65,536, a factor of 7.11, which is
what makes long contexts and many lanes fit on one card. BF16 stays available as
the format the correctness checks run against
([ADR 0022](../../adr/0022-two-kv-formats-bf16-as-oracle.md)).

How the pool is sized is part of [the VRAM plan](vram-plan.md); its flags are on
[VRAM budget and the KV pool](../configuration/vram-and-kv-pool.md).

## Why reuse needs more than the KV pages

On a plain transformer, reusing a prefix means keeping its KV pages. These
models are hybrids: the linear-attention layers carry a state that exists only
at the positions where it was captured, and the only way to rebuild it is to run
the prefix again. Sharing pages alone would save nothing, because prefill must
still traverse every layer to produce that state.

So reuse keeps two things together: the KV pages of the prefix (shared in place,
reference counted) and an image of the mutable state at its end (copied). And it
can only resume at points where an image was taken, not at an arbitrary longest
common prefix. The server predicts those points before prefill
([ADR 0024](../../adr/0024-sequence-state-transfer.md),
[ADR 0029](../../adr/0029-cross-request-state-reuse.md)).

## What is kept

Two kinds of **retained state** outlive their request:

- **A prompt checkpoint** is the whole state of a request at its *generation
  opener*, the point where the rendered prompt hands over to the model
  (`<|im_start|>assistant`). It serves the next turn of the same conversation.
  The opener is chosen because the next turn re-renders the previous assistant
  message differently (reasoning dropped, tool arguments re-serialized), so the
  state after generation never matches; the opener is the last point every later
  turn provably shares, and costs two or three tokens to re-prefill. A
  conversation keeps at most two: its latest, and the one right after its last
  real user message. A `json_schema` request whose schema is
  [described to the model](../api/structured-output.md#the-schema-described-to-the-model)
  takes its checkpoint where its conversation ends, before the description:
  the next turn writes this turn's answer there, so the description is
  prefilled again with each turn and the conversation before it is not.
  Qwen4-35B-A3B keeps the reasoning of earlier turns, and its
  next turn resumes at the opener too: the model reads its last answer again,
  with the reasoning the client sent back, and nothing before it.
- **A retained prefix** is a shared prefix kept alive with no request holding
  it, published at the end of the system and tools block (rounded down to whole
  KV pages). It serves the next subagent of a burst, which starts with the same
  system block as its siblings. On Qwen4-35B-A3B the tools and the client's
  first system message are two blocks, and the prefix covers both.

Both are found **by content**. A request reuses the longest retained state whose
tokens, images included, are a prefix of its own prompt. No session identifier
is sent or needed, and a stale or wrong identifier cannot hand one conversation
another's state; a content match can only hand over identical history. Reusing
copies and never consumes, so a retry, a regenerate or two forks from one point
all hit.

Each image of mutable state occupies a **retained slot**, reserved at load. By
default there are none on the device and two per decode lane in one pinned host
block (8 in all on Flash-Next and on Qwen4-35B-A3B, where one is
73 MiB); the `rtx-24gb` profile also keeps two on the device for the 27B
([Profiles and defaults](profiles.md#rtx-24gb)). A host slot costs a PCIe copy where a device slot costs a device copy
(a claim of 182 MiB measured 15.6 ms from the host against 0.29 ms on the
device) but no VRAM, so the KV pool gets that room: at the default load it raised
the pool from about 475K to about 680K tokens at level throughput, and in an
eight-agent run 51 of 52 checkpoint hits came back from host slots
([retained slots on the host](../../findings/2026-09-28-retained-slots-on-the-host.md)).
When no slot is free, the lowest-ranked retained state gives one up; when none
can, the capture is skipped and the request runs without leaving reuse behind.
From 0.12.2, what a [`/v1/decide`](../api/decide.md) request has kept is not
given up to another request's need of a slot while a step of it still follows,
at the latest until it is answered. Two limits: questions asked together that
keep more than the slots hold give up their own, and a request short of KV
pages can still take kept state, after all other retained state. Interactive
use pays for it: a decision of many questions can take the slots of earlier
conversations' prompts, which go to KV-RAM where it has room, and a
conversation's turn that ends while the decision holds every slot may leave
nothing to reuse, so the next one reads its prompt again.

## Where it lives: three tiers

State lives in three tiers and moves down one when the tier above needs room
([ADR 0045](../../adr/0045-the-kv-pool-follows-residency-and-state-goes-down-to-disk.md)):

| Tier | Where | Held how |
|---|---|---|
| Device | VRAM | The KV pool and the device retained slots |
| KV-RAM | Pinned host memory | One arena (`--reuse-kv-host-pool-bytes`, `2G` by default) page-locked whole at start and held for the life of the load, even idle |
| KV-disk | A file per state | A byte ceiling (`--kv-disk-bytes`: `4G` on Flash-Next and on Qwen4-35B-A3B, off on the 27B) |

Retained state goes first for the room it holds: on the device it never delays
or refuses an admission, and in KV-RAM it is discarded before any evicted live
sequence. It goes only for a request it can let in: one that has to wait
anyway, behind work ranked above it or for a sequence that cannot move yet,
leaves it on the device for the requests that reuse it, and so does a prompt
head that has no room to come back from KV-RAM. It goes only for
pages, too, since it holds no place for a sequence: when the device already
holds as many sequences as it can, a request that needs a place for its own
takes one from a lower-ranked request reading its state back from KV-disk
where that and retained state make all its room, and otherwise moves a
lower-ranked sequence first, giving up retained state only for the pages it
still lacks after that move. A move that starts and then fails can still cost
it. Retained state the device gives up for a request moves into KV-RAM only
beside the room of a sequence that request moves there, and is dropped where
that leaves it none ([KV-disk](../configuration/kv-disk.md) has the cost). On
the device, prompt checkpoints go before retained prefixes, the
least recently used first within each: a checkpoint serves one conversation's
next turn, a retained prefix every later request that opens with the same
system block. State reaches KV-RAM lazily, only when the device is about to discard
it, never as a copy of what is still resident. With KV-disk on,
KV-RAM keeps room for the next checkpoint the device moves down, writing ahead
to the disk the state that move would send there, so in most cases the
checkpoint is not dropped while a file is written (the cases where it still
is are on the [KV-disk](../configuration/kv-disk.md) page). A request still
waiting for room
holds the state it chose to resume from; when a request ranked above it needs
those pages, it lets them go and looks again once it is its turn, resuming from
KV-RAM if the state went there or prefilling the part it matched. That includes a prompt checkpoint being read back from KV-disk, or read and not
yet run on: the read is dropped, the file stays, and the request reads it again
on its turn. While a long prompt
prefills, though, the request above waits for that prefill either way, and
the request whose read lands meanwhile may
[overtake](../configuration/context-and-speculation.md#overtakes) the long
prompt first.

The tiers also hold *live* sequences. When a request ranked above another
cannot fit, the lower-ranked sequence (an `agent` one before an `interactive`
one) is moved down a tier a window at a time between decode rounds, so the other
lanes keep generating, and it resumes bit-exact where it stopped. The room a
move makes counts the prompt pages the sequence left behind for reuse once only
retained state holds them, so a request that published its prompt's head moves
as readily as one that did not; pages several moved sequences share count once
they have all moved. With KV-disk
on, no evicted live sequence is discarded to make room; when every tier is full
of live work the new request waits in the queue
([KV-disk](../configuration/kv-disk.md)).

A match found in a lower tier is only worth taking if it reuses enough: each
tier below the device has a **restore floor**, the prompt tokens it must reuse
beyond the best match above it (for KV-disk, 8,192 on Flash-Next and
Qwen4-35B-A3B and 16,384 on the 27B), so a tie always goes to the tier above.

## What it saves, and what it costs

- **Time to first token.** A request that resumes skips prefilling the part it
  matched. At the 27B's cold rate of about 11,300 tokens per second on a 46K
  prompt, reading such a prompt cold takes roughly 4.1 seconds (arithmetic from
  the README's figure, measured on 0.10.0: 0.11.0's prefill changes have a cold prompt of 16K to 64K tokens read about 14-18% sooner on the RTX 5090, [measured](../../findings/2026-11-18-the-27bs-cold-prefill-served-on-the-rtx-5090-after-spec-646.md)); the resumed part costs a copy instead. A
  device-to-device clone of 148 MiB of state measured 0.25 ms, and a full-context
  snapshot and restore round trip through host RAM about 90 ms, both far below
  the prefill they replace
  ([clone cost](../../findings/2026-09-12-device-prefix-clone-cost.md),
  [transfer cost](../../findings/2026-09-12-sequence-snapshot-transfer-cost.md)).
- **What the client sees.** `usage.prompt_tokens_details.cached_tokens` is the
  part of the prompt the request resumed (0 when none), and the request's `done`
  log line names the tier and the kind of reuse.
- **A tax on short cold prompts.** To be reusable, a prompt is cut at its
  reuse points: at the generation opener, where its checkpoint is captured,
  and at the end of its system block when that block is a KV page or more.
  Each cut adds a traversal of the model, which costs a fixed time because it
  re-streams the weights: about 19 ms on the RTX 5090, measured on 2026-09-18,
  when a prompt cut at its publish point and again at the opener took three
  traversals, 37 percent of the TTFT of a 1,024-token cold request and under 2
  percent on a 70K prompt
  ([the finding](../../findings/2026-09-18-prompt-reuse-tax-on-short-ttft.md)).
  The bet is that a later request skips more than that. On Flash-Next, and
  on the 27B on every card, the opener's page floor has no cut of
  its own: the capture at the opener hands over the whole pages below it.
  Earlier releases cut the 27B there on an RTX 50 or RTX PRO card;
  measured, that cut cost 45 to 55 ms per request (its traversal and a copy of
  the state into a host retained slot), so it is gone. What that
  gives up is the image at the opener's page floor, which only a prompt
  parting from this one in the last 63 tokens before its opener would have
  resumed from: that request now
  resumes from the reuse point before it (the previous turn's checkpoint, or
  the system block). An identical retry, a conversation's next turn and a
  subagent burst resume as before. The 27B's splits move on Blackwell, so its
  greedy text can change where two tokens are nearly tied.
- **A reused request may differ in the last bit.** A reused request and a cold
  prefill split their chunks differently, so they can diverge at near-ties of
  the model's own choice. A question of `/v1/decide` is the exception from
  0.12.2: it is cut only where its answer stays the same to the last digit, on
  Qwen4-35B-A3B at any length and on the 27B, over text, up to 480 tokens
  ([the same question asked again](../api/decide.md#the-same-question-asked-again)).

## When reuse misses

Reuse is a prefix match, so it fails whenever the prompt does not start with the
retained tokens:

- **The prompt changed before the retained point.** Anything that differs early
  moves the match point back to it, and everything after is prefilled again.
- **A volatile system prompt.** This is the common cause. If the system prompt
  contains text that changes on every request (the current time, a request or
  session id, a counter, a randomly ordered list), the prompt differs from its
  first lines. The match is a chain over the tokens from the start, so no
  retained prefix or checkpoint from an earlier request matches past the change,
  and every request prefills from there. Keep the system prompt and the tools
  block byte-stable across requests, and put anything that varies after them, in
  the last user message. Settings that re-render history when a message arrives
  mid-conversation (`--server-developer-message-policy into-system` or
  `after-system`) trade reuse for fewer system blocks for the same reason
  ([prompting](../configuration/prompting.md)).
- **Another reasoning effort on Qwen4-35B-A3B.** The effort is the first line
  of its prompt, so a request that changes it resumes nothing.
- **One long document, many fresh conversations.** A conversation's checkpoint
  is taken at its generation opener, after its last question, so it serves
  only a prompt that starts with that whole prompt: the same conversation's
  next turn. Two fresh conversations share a reuse point only at the end of
  their system block. A document pasted into the user message, with a
  different question each time, is therefore prefilled again by every
  conversation, and so is one sent as a user message of its own with the
  question in the next: no reuse point falls between the two. Send the
  document as the system message instead (the first of them, when the
  conversation opens with several system messages, which ignis joins into one
  block cut after the first), byte for byte the same each time and with the
  same tools, and the question in the user message: from the second
  conversation on, each resumes from the retained prefix at the end of that
  block, rounded down to whole KV pages, and prefills only the last partial
  page, the question and the opener, for as long as the server keeps that
  prefix. Asked as the turns of one conversation instead, each question
  resumes from the previous turn's checkpoint, but every earlier answer is
  then part of what the model reads.
- **The retained state is gone.** A model switch, an idle unload and a restart
  free VRAM, pinned memory and KV-RAM; KV-disk does not outlive its process. The
  first request after any of them finds nothing
  ([switching and idle unload](switching-and-idle-unload.md)).
- **No slot, or no room.** A conversation past its two checkpoints, an
  exhausted slot pool, or KV-RAM full of newer state drops the oldest and
  lowest-ranked first. `--reuse-retained-interactive-ttl` (300 s) lets an idle
  main-conversation checkpoint in KV-RAM rank as a subagent's.
- **Reuse is off.** `--reuse-prompt off` captures and reuses nothing.
- **A different artifact, KV format or drafter.** Retained state is stamped
  with the artifact's structural hash, the KV format and the drafter, and a
  mismatch is refused before any byte moves. On Qwen4-35B-A3B a
  load that drafts with DFlash2 reads no state of a load that drafts with the
  head or not at all, nor they its state. Nor does it read the state of a load
  of another DFlash2 file: the identity includes the drafter file's content
  hash, so a conversation saved (in KV-RAM or on disk) with one file's drafter
  window and resumed after the file was rebuilt, or replaced by another, is
  prefilled again from its start. Its text is the text it would have been
  without drafting, since the model verifies every draft; only the drafter's
  window and the reuse of the saved prompt are lost. The same file reuses
  everything as before.
- **An image inside the matched part.** A chat's prefix never ends inside an
  image; it walks back to before it. A `/v1/decide` question's may end inside
  the last one from 0.12.2 on Qwen4-35B-A3B, 64 to 127 tokens before its end:
  those are read again, from the image's encoding, made again if it is no
  longer kept
  ([what it costs](../api/decide.md#the-same-question-asked-again)). Either
  way an image's identity is part of the match. The
  prompt checkpoint at the opener still forms after a picture, even when a
  short question puts the opener in the picture's last KV page, so an
  identical repeat and the conversation's next turn resume there. A
  multimodal claim always leaves at least one prompt token to prefill, so a
  prompt that ends exactly at a retained opener resumes from the longest
  recorded point before the prompt's end.

`ignis_retained_state_misses_total` counts, by tier and kind, each prefill run
(a re-queued request counts again) that found nothing retained of that kind
matching where the load could have held some, so a series that can never hit,
such as a prefix's on the disk, stays at zero
([ADR 0017](../../adr/0017-prometheus-metrics.md),
[metrics](../reference/metrics.md)).

## Who can see it

Reuse is global to the server. Anyone who can reach it could tell from the time
to first token whether a prefix was seen before; ADR 0029 accepts that side
channel while there is a single API key.
