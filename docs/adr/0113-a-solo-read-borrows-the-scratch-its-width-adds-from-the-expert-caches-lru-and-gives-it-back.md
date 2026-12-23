---
status: proposed
---

# A solo read borrows the scratch its width adds from the expert cache's LRU, and gives it back

An expert model whose experts stream reads a long prompt faster at a **solo width** wider than its prefill
chunk. Reserved for the whole load, that width's scratch came out of the expert cache, and writing paid for it
with fewer hits. So the scratch is a **loan**, taken for the **solo read** alone:

- **The plan is the chunk's.** The workspace line holds the program's buffers at the chunk, and the expert cache
  holds what the solo width adds, so writing has the cache a load at the chunk has.
- **Out of the LRU for one span at a time.** The loan is lent to the cache's LRU apart from ADR 0107's staging
  ring, from the load on; a span wider than the chunk takes it back and gives it back when it ends,
  before any lane is decode-ready. A prompt read at the chunk leaves it lent; an image too large for the
  chunk's scratch takes it as a wide span does.
- **Never the fixed part.** The fixed part is the one the cache keeps without the loan, expert for expert. The
  own pools are the split of a cache the loan smaller, and the loan is lent as the slots that give each class
  back its pool of the whole cache: writing has the fixed part and the LRU of a load without the loan, but for
  what slot sizes round away. No fixed expert is lent or evicted, and a prefill moves no extent (ADR 0107).
- **Below the decode minimum while the read runs.** With the loan out, a class keeps its fixed experts and its
  widest decode step's selection, not always its lookahead: beside the fixed part the cache less the loan cannot
  hold both at a drafter's 32 rows. It is safe: the loan is out only inside one prefill call, which a request
  that arrives waits for, a prefill stages what finds no free slot, and a decode step after a failed hand-back
  still finds its selection's room. The cache is never below its floor (ADR 0045) while anything writes.
- **Every output bit stays.** A solo read runs the kernels at the width a scratch planned at load ran.
  `IGNIS_SOLO_LOAN=0` is that plan, for a comparison.
- **Where it runs.** A load whose experts stream, which lends its ring, and whose solo width is wider than its
  chunk. The plan decides it once; a load that cannot run it is refused, never run on a plan sized for it.

## Considered Options

- **The KV pool's free pages first** (ADR 0067): a page's bytes are cut over every attention plane, in pieces
  of tens of MB against the scratch's hundreds; left to the owner.
- **The scratch planned at load**: writing pays for a read it is not doing.
- **Lent with the ring as one**: every prefill would hand the loan back, and a prompt read while lanes write
  would run on the cache less the loan.
- **Every class's whole decode minimum while the loan is out**: the fixed part shrinks instead, for writing too
  (211 MB on Qwen4-35B-A3B at 32 rows, #1016).

## Consequences

- `ignis.runtime.solo_loan` names the loan and where it came from; `ignis_expert_cache_lent_bytes` counts it with
  the ring.
- Each wide span pays the loan's hand-back and its lend after it.
- Qwen4-35B-A3B's `auto` solo width widens only on a plan that keeps the loan (#935), and each span adapts below
  it within `model.prefill_solo_wait_ms` (#946).
