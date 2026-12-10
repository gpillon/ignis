---
status: proposed
---

# A solo read borrows the scratch its width adds from the expert cache's LRU, and gives it back

An expert model whose experts stream reads a long prompt faster at a **solo width** wider than its prefill
chunk: each missing expert is copied once for more tokens. Reserved for the whole load, that width's scratch came
out of the expert cache, and writing paid for it at every token with fewer hits. So the scratch is a **loan**,
taken for the **solo read** alone:

- **The plan is the chunk's.** The workspace line holds the program's buffers at the chunk, and the expert cache
  holds what the solo width adds, so writing has the cache a load at the chunk has.
- **Out of the LRU for one span at a time.** The loan is lent to the cache's LRU, beside ADR 0107's staging ring
  and apart from it, from the load on; a span wider than the chunk takes it back and gives it back when it ends,
  before any lane is decode-ready. A prompt read at the chunk while lanes write leaves it lent, as does an image
  that fits the chunk's scratch; a larger image takes it as a wide span does, so a vision load's largest image is
  the solo width's.
- **Never the fixed part.** The fixed part is the one the cache keeps without the loan, and under
  `vram.expert_lru_bytes` writing's LRU is the bytes asked. ADR 0107's rules hold: no fixed expert is lent or
  evicted, and a prefill moves no extent. Nothing writes while the loan is out, so the cache is never below its
  floor (ADR 0045) while anything writes.
- **Every output bit stays.** A solo read runs the kernels at the width a scratch planned at load ran, on that
  plan's cache. `IGNIS_SOLO_LOAN=0` is that plan, for a comparison.
- **Where it runs.** A load whose experts stream, which lends its ring, and whose solo width is wider than its
  chunk. The plan decides it once; a load that cannot run it is refused, never run on a plan sized for it.

## Considered Options

- **The KV pool's free pages first**, as #356's loan to the speech model plans (ADR 0067): a page's bytes are cut
  over every attention layer's planes and the indexer's keys, in pieces of tens of MB against the scratch's
  hundreds. It needs the scratch cut to those pieces, or the pool mapped a second time into one range; left to the
  owner.
- **The scratch planned at load**: writing pays for a read it is not doing.
- **Lent with the ring as one**: every prefill and encode would hand the loan back too, and a prompt read at the
  chunk while lanes write would run on the cache less the loan.

## Consequences

- `ignis.runtime.solo_loan` names the loan and where it came from; `ignis_expert_cache_lent_bytes` counts it with
  the ring.
- Each wide span pays the loan's hand-back (the coldest experts of its slots evicted, the rest copied on the card)
  and its lend after it; between the spans of one read nothing fills its slots.
- Qwen4-35B-A3B's `auto` solo width widens only on a plan that keeps the loan (#935), within the bound
  `model.prefill_chunk_solo_wait` sets on a request's wait during a solo read; a served measurement decides that
  bound's default, and the served measurement of #926 holds the default the field carries: a short request's wait 
  stays inside it, at no loss in KLD past #866's rule 
  ([finding](../findings/2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md)). `rtx-16gb` names its own bound, from
  #946's measurement, until #946 makes the width adapt.
