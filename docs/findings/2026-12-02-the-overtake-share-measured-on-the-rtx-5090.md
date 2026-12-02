# The overtake share measured on the RTX 5090: a short conversation behind a 120,000-token prompt answers in 1.1 to 1.4 s instead of 10.8 to 12.9 s from a share of 10, the long prompt's prefill 1.4 to 3.3% longer at every share

- Kind: experiment
- Status: current
- Observed: 2026-12-02
- Last verified: 2026-12-02
- Scope: core scheduler, the overtake share (`model.overtake_share`); bench `ignis-bench overtake`
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/767, https://github.com/gpillon/ignis/issues/777,
  [ADR 0018](../adr/0018-chunk-level-prefill-decode-interleaving.md)
- Superseded by: none
- Summary: RTX 5090, 27B NVFP4, 120K-token prompt + image: from share 10 a short conversation behind it answers in 1.1-1.4 s, not 10.8-12.9; at 5 an early one's second turn waits 2.4 s; the long prompt's prefill +1.4-3.3% at every share.

## Question

Spec #767 lets a short prompt take the prefill lane's next call from a long
prompt that holds it, within the overtake share: overtakes may spend at most
`s` of the holder's prefill time. Its default ships at 0 and #777 asks what a
measured value would buy and cost, on the default profile and under
`rtx-16gb`, so that the owner can decide the default.

## Evidence

Spec #767's integration branch (`767-integration`, 6565ca93), release build,
`make start` on the RTX 5090 (WDDM, PCIe Gen 3), then `make bench-overtake
OVERTAKE_SHARE=<s>` once per share: each invocation plays the scene at share 0
and then at `s`, each run cold (its own 120,000-token text, `cached_tokens`
under 1%). The scene is the bench's (`docs/agents/testing/bench.md`): a
~120,000-token prompt with an image, then `--entry-gap` seconds later a short
conversation (first turn ends in a `read_file` tool call, the harness answers
it, second turn), and two neighbours 200 ms behind the first turn, neighbour 1
too big to overtake (512 tokens past the wider of the chunk and the solo
width), neighbour 2 short. The user's own `config.yaml` was in force for both
runs of each pair (`server.request_timeout`, `model.host_margin_bytes`, the
27B's FP8 exception weights, VRAM headrooms) and was put back byte for byte
after the runs. Raw output, the JSON records and the server logs: `.scratch/767/bench/`
(`matrix.sh`, `gap1.sh`, `rtx5090-s*.{log,json}`, `gap1-s*`, `rtx16-s*`,
`server-*.log`).

**Default profile (`rtx5090`), 27B NVFP4 v2, chunk 2048, solo width 2048, entry gap 3 s.**
Times in ms, share 0 then `s`:

| share | short conversation, full reply | its first turn | neighbour 2 (short) | neighbour 1 (too big) | long prompt prefill | long prompt total |
|---|---|---|---|---|---|---|
| 5 | 11,290 → 1,233 (-89.1%) | 11,064 → 618 | 10,885 → 763 | -1.6% | 13,440 → 13,627 (+1.4%) | +0.5% |
| 10 | 11,023 → 1,244 (-88.7%) | 10,798 → 621 | 10,619 → 776 | -2.0% | 13,184 → 13,389 (+1.6%) | -1.1% |
| 25 | 10,840 → 1,118 (-89.7%) | 10,614 → 767 | 10,436 → 583 | +0.5% | 13,020 → 13,451 (+3.3%) | +1.4% |
| 25 (again) | 10,891 → 1,154 (-89.4%) | 10,661 → 773 | 10,571 → 691 | +0.1% | 13,088 → 13,474 (+3.0%) | +1.9% |
| 50 | 10,912 → 1,206 (-88.9%) | 10,688 → 595 | 10,509 → 740 | +0.6% | 13,098 → 13,525 (+3.3%) | +2.7% |

**Same, entry gap 1 s** (`--entry-gap 1`: the conversation arrives when the
long prompt has run 1 s, so the share's balance is small):

| share | short conversation, full reply | its first turn | neighbour 2 | neighbour 1 | long prompt prefill | long prompt total |
|---|---|---|---|---|---|---|
| 5 | 12,963 → 3,189 (-75.4%) | 12,717 → 739 | 12,641 → 693 | +0.4% | 13,127 → 13,552 (+3.2%) | +0.8% |
| 10 | 12,854 → 1,442 (-88.8%) | 12,622 → 686 | 12,530 → 657 | +0.9% | 13,067 → 13,505 (+3.3%) | +3.8% |
| 25 | 12,941 → 1,110 (-91.4%) | 12,713 → 668 | 12,534 → 621 | -0.2% | 13,133 → 13,458 (+2.5%) | +2.4% |

The server's `ignis.scheduler.overtake` events for the gap-1 runs
(`server-gap1.log`): at 5, the first turn and neighbour 2 overtook in one
165 ms call that left the balance at -110.9 ms, and the second turn overtook
2.42 s later, once the long prompt's time had paid that back; at 10 the same
pair left -53.3 ms and the second turn overtook 0.76 s later; at 25 the three
overtook one at a time with the balance never below +151 ms.

**`rtx-16gb` on the same card**, 27B trellis 16 GB artifact (`sc30-v2`), chunk
and solo width 1024, 2 decode lanes, entry gap 3 s. Every invocation is void
by the bench's rule: both neighbours were refused at both shares with `503
... the engine cannot admit the request right now (all lanes in use)`, since
the scene's four concurrent requests do not fit two lanes. The conversation's
and the long prompt's times were measured all the same:

| share | short conversation, full reply | its first turn | long prompt prefill | long prompt total |
|---|---|---|---|---|
| 5 | 34,318 → 1,870 (-94.6%) | 34,167 → 930 | 36,759 → 37,198 (+1.2%) | +0.6% |
| 10 | 34,513 → 1,562 (-95.5%) | 34,361 → 890 | 36,956 → 37,184 (+0.6%) | -0.2% |
| 25 | 34,449 → 1,569 (-95.4%) | 34,300 → 894 | 36,923 → 37,204 (+0.8%) | +0.1% |
| 50 | 34,412 → 1,382 (-96.0%) | 34,255 → 708 | 36,896 → 37,288 (+1.1%) | +0.6% |

No run raised the bench's flag (a long prompt slower than `1/(1-s) × 1/(1-d)`
plus 10%, or a conversation that did not improve).

## Finding

Observed:

- Any share above 0 takes the short conversation from waiting out the long
  prompt (10.8 to 12.9 s on the default profile, 34.3 to 34.5 s under
  `rtx-16gb`) to about a second: -88.7 to -91.4% when the conversation came
  3 s after the long prompt, -94.6 to -96.0% under `rtx-16gb`. Neighbour 2, short,
  gains the same way (-92.7 to -95.0%); neighbour 1, too big to overtake,
  is unchanged (-2.0 to +0.9%).
- At 5 the gain holds only if the conversation comes late enough. Arriving 1 s
  into the long prompt, its second turn waited 2.4 s for the balance: 3,189 ms
  against 1,442 at 10 and 1,110 at 25.
- The long prompt's prefill was 1.4 to 3.3% longer on the default profile and
  0.6 to 1.2% under `rtx-16gb`, with no order by share: 5 and 25 both cost
  about 3% at gap 1, and 10 cost 1.6% and 3.3% at the two gaps. The share-0 runs
  of the same scene spread 13,020 to 13,440 ms (3.2%), so the cost is at the
  edge of the noise. It is far below the bound each share allows (x1.40 at 5,
  x1.78 at 25, with the decode share's 25).

Inferred:

- In this scene the cost to the long prompt is the overtakers' own calls (a few
  calls of 26 to 165 ms), not the share. The share sets how many short prompts
  may pass in a row before the rest wait. It bounds the worst case, a steady stream of short
  prompts, to `s/(1-s)` of the long prompt's prefill: +11% at 10, +33% at 25.
- The two sides are not symmetric. A short prompt that cannot overtake waits
  the long prompt's whole remaining prefill (seconds on the 5090, tens of
  seconds on a 16 GB card's settings), while the long prompt loses at most its
  bound. That argues for a share large enough that an agent's turns do not run
  out of balance: at least 10, where an early arrival's second turn waited
  0.76 s, and 25, where it did not wait.

Recommended for #777's decision: **25**, which gave the full gain in every
scene, including the early one, at the same measured cost as 10 (prefill
+2.5 to +3.3%), and bounds a steady stream to a third of the long prompt's
prefill, the same quarter of the round the decode share already gives up.
10 is the conservative alternative: nearly the same gain here (1,442 against
1,110 ms at gap 1) and a worst case of +11%.

## Implications

- The owner made 25 the default (`model.overtake_share`, 2026-12-03, #777).
- A default above 0 is the visible change of spec #767: the conversation a
  developer types while an agent's long prompt prefills answers in about a
  second instead of after it.
- The bench scene cannot play its neighbours on a profile with two lanes: under
  `rtx-16gb` the server refuses them while the long prompt and the
  conversation hold both lanes, so `rtx-16gb` runs are void by its rule.

## Limits and unknowns

- One scene, one run per share and gap (25 at gap 3 twice); the long prompt's
  prefill cost sits inside the 3.2% spread of its share-0 runs, so no
  difference between shares in cost is established.
- The worst case the share bounds (a steady stream of short prompts behind one
  long prompt) was not measured; its numbers above are the rule's, not
  measurements.
- `rtx-16gb` ran on the 5090: the profile's settings (chunk 1024, two lanes,
  the 16 GB artifact), not a 16 GB card's compute or memory. Its neighbours
  were not measured.
- The user's `config.yaml` was in force; it changes absolute times, and both
  runs of each pair ran under it.

## Follow-ups

- #777: decided, 25.
- The bench's scene on a two-lane profile: neighbours refused with 503 void every
  `rtx-16gb` run; a scene with fewer concurrent requests there, or retries, would
  measure them.
