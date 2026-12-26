---
status: accepted
---

# Cross-request state reuse: content-matched retained state across three residency tiers

A later request resumes from the longest retained state whose content is a prefix of its prompt, so a chat turn, an
agent iteration or a subagent after its sibling does not pay its whole prefill again. It resumes only at recorded
points, never at an arbitrary longest common prefix, because GDN state exists only where it was captured. It is on
by default (`--reuse-prompt`).

- **Match by content, never by session**, on the match key (`GLOSSARY.md`): clients send no session id, and a wrong
  one could hand over another conversation's state. Reuse is global under the one API key, its time-to-first-token
  side channel accepted; a second key would join the match key.
- **A prompt checkpoint at the generation opener serves the next turn.** The next turn renders the assistant message
  anew (thinking dropped, tool arguments serialized again), so the state after generation never matches, and a
  checkpoint after `<think>\n` misses once history drops the thinking. A conversation keeps at most two, its latest
  and the one after its last real user message.
- **A retained prefix at each reuse boundary** (`GLOSSARY.md`), floored to whole KV pages, serves the next request
  that opens the same way; a `/v1/decide` fan-out head goes when its fan-out ends, never to KV-RAM.
- **Reuse copies, never consumes**, in every tier: retries, regenerates and forks all hit.
- **Retained state is free until the room is needed.** It goes first for pages and never for a resident slot, which
  it does not hold (ADR 0045); it never delays or refuses an admission, nor does a waiting claim on it; with no
  retained slot free (ADR 0030) no checkpoint is taken.
- **Prompt checkpoints go before retained prefixes**, least recently used first in each kind: a checkpoint serves
  one conversation, a prefix every request opening with its block, and a checkpoint's discard frees as many pages or
  more. The owner may reverse the order.
- **Three tiers** (ADR 0045). A tier takes retained state lazily, as the tier above gives it up, never as an eager
  copy at request end, which charges every request a PCIe crossing; a restore must beat the best reuse above it by
  its tier's restore floor (`KV_RAM_RESTORE_FLOOR_TOKENS`, `kv_disk.restore_floor_tokens`).
- **A reusable prompt is cut once, at the opener**, its whole pages below lent to a pages-only link
  (`GLOSSARY.md`): each cut is a model traversal, and a second at the opener's page floor cost the 27B 45-55 ms a
  request on the RTX 5090, for a point only a prompt parting in that page resumes from.
  `config::arch::opener_page_rides_capture` decides, so the core reads no card; a request whose image spans that
  floor lends on any load
  ([the finding](../findings/2026-10-31-a-checkpoint-forms-when-an-image-spans-the-openers-page-floor.md)).
- **A question's prompt is cut by one rule, whatever is kept of it** (`crates/core/src/question_cuts.rs`). A cut is
  either always made (between two images, and inside the last one, where alone a state is kept in an image), or falls
  on a whole KV page with the width the prompt kernels start at (`ignis_gdn_prefill_min_tokens`) on both sides. A
  `number` or `scalar` step takes no checkpoint at its opener, since no turn follows it. The price is less than two
  such widths read again, of an image too, and a prompt shorter than that never kept. A chat keeps its checkpoint: its
  next turn is worth more than its bits
  ([the finding](../findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)).
- **Where the prompt attention reads a key by its chunk, a question over an image is held to no such rule**
  (`ModelFamily::prompt_keys_by_chunk`: the 27B, Flash-Next): it is cut and kept as a chat's prompt. Cut inside the
  image the 27B lost four right answers of 36 and won none.
- **A multimodal claim leaves one prompt token to prefill**, since only a prefill span gives the leaf its
  `rope_delta` (#201), and no publish point but one by that rule ends inside a media item.
- **A blob is reused only under the load's blob identity** (`GLOSSARY.md`). Its content hash digests the container's
  directory, not the weights, so an in-place re-quantization under the same layout is the one hole
  (`a_rewritten_payload_alone_is_the_proxys_known_limit`); a payload digest in the container is open.

## Consequences

- **Bit-exactness is against a cold prefill split at the same boundaries.** A reused request splits its chunks unlike
  a cold prefill of its whole prompt and can diverge at near-ties, information and not a failure, and moving a cut
  moves greedy text there (ADR 0007). A question is the exception on Qwen4-35B-A3B, whose cuts move nothing, and,
  over text, on the 27B up to 480 tokens.
- **Rendering must be stable.** A template that renders history unlike the reference (tool-argument order,
  `preserve_thinking`) turns every match into a miss.
