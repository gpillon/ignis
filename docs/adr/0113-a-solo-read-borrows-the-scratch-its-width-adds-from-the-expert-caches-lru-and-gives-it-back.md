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
  before any lane is decode-ready. A prompt read at the chunk leaves it lent, as does an image the chunk's scratch
  holds; a larger one takes it as a wide span does, so a vision load's largest image is the solo width's.
- **Never the fixed part.** The fixed part is the one the cache keeps without the loan, expert for expert, and
  under `vram.expert_lru_bytes` writing's LRU is the bytes asked. ADR 0107's rules hold: no fixed expert is lent
  or evicted, and a prefill moves no extent.
- **The decode minimum while anything writes.** With the loan out a class keeps its fixed experts and its widest
  decode step's selection, not always its lookahead, taking slots from the classes with the most spare bytes where
  short; lent, the loan gives every class back that step. Only a prefill runs with the loan out, so the cache is
  never below its floor (ADR 0045) while anything writes. Where giving the loan back fails, writing runs on the
  cache less the loan: a decode step finds its selection's room, its lookahead may find none, so it is slower,
  never refused.
- **Every output bit stays.** A solo read runs the kernels at the width a scratch planned at load ran.
  `IGNIS_SOLO_LOAN=0` is that plan, for a comparison.
- **Where it runs.** A load whose experts stream, which lends its ring, and whose solo width is wider than its
  chunk. The plan decides it once; a load that cannot run it is refused, never run on a plan sized for it, as is a
  loan the cache does not hold as above (`SoloLoanUnheld`): `auto` takes a narrower width.

## Considered Options

- **The KV pool's free pages first** (ADR 0067): a page's bytes are cut over every attention plane, in pieces
  of tens of MB against the scratch's hundreds; left to the owner.
- **The scratch planned at load**: writing pays for a read it is not doing.
- **Lent with the ring as one**: every prefill and encode would hand the loan back, and a prompt read while lanes
  write would run on the cache less the loan.
- **Every class's whole decode step while the loan is out**: the fixed part shrinks, for writing too (#1016).

## Consequences

- `ignis.runtime.solo_loan` names the loan and where it came from; `ignis_expert_cache_lent_bytes` counts it with
  the ring.
- Each wide span pays the loan's hand-back (the coldest experts of its slots evicted, the rest copied on the card)
  and its lend after it; between the spans of one read nothing fills its slots.
- Qwen4-35B-A3B's `auto` solo width widens only on a plan that keeps the loan (#935), each span adapting below it
  within `model.prefill_solo_wait_ms` (#946): a short request's wait stays inside that bound, at no loss in KLD
  past #866's rule ([finding](../findings/2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md)).
