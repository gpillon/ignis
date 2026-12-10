---
status: proposed
---

# A solo read borrows the scratch its width adds from the expert cache's LRU, and gives it back

An expert model whose experts stream reads a long prompt faster at a **solo width** wider than its prefill
chunk: each missing expert is copied once for more tokens. Reserved at load, the wider width's scratch came out of
the expert cache for the whole load, and writing paid for it, a smaller cache and fewer hits, at every token. So
the scratch is a **loan**, for the **solo read** alone, beside ADR 0107's lending:

- **The plan is the chunk's.** The workspace line holds the program's buffers at the chunk; the expert cache holds
  what the solo width adds over them (`SoloLoan::lent_bytes`), so writing has the cache a load at the chunk has.
- **Lent with the staging ring.** The loan sits in one block with the program's buffers at the chunk and the ring,
  between them, and is cut into lent LRU slots with the ring (ADR 0107): every prefill and encode hands both back,
  and the first decode round lends both. A span wider than the chunk carves the program's buffers over the narrow
  part and the loan, and carves them back at the chunk when it ends, so a captured round reads the same addresses.
- **From the LRU alone.** The fixed part is the one the cache keeps without the loan, so under
  `vram.expert_lru_bytes` the own LRU is the bytes asked less the loan, and the loan's lent slots give them back
  while writing. ADR 0107's rules hold: no fixed expert is lent or evicted, a prefill moves no extent, and no
  device swaps a fixed expert. Nothing writes while the loan is out (a lane decode-ready ends the solo read), so the
  cache is never below its floor (ADR 0045) while anything writes.
- **Every output bit stays.** The solo read runs the kernels at the width the scratch planned at load ran, on the
  cache that plan gave. `IGNIS_SOLO_LOAN=0` is that plan, for a comparison at a named width: under Qwen4-35B-A3B's
  `auto` it also keeps the prefill chunk (#935), so its reads differ.
- **Where it runs.** A load whose experts stream, which lends, and whose solo width is wider than its chunk. A
  vision load's item bound is the chunk's: an image encodes in the scratch at the chunk and the ring.

## Considered Options

- **The KV pool's free pages first**, as #356's loan to the speech model plans (ADR 0067): a page's bytes are cut
  over every attention layer's planes and the indexer's keys, so free pages give pieces of tens of MB, and the
  scratch's buffers are hundreds. It needs the scratch cut to those pieces, or the pool's bytes mapped a second
  time into one range; left to the owner.
- **The scratch planned at load**, as before: writing pays for a read it is not doing.
- **A loan of its own, handed back only before a solo read**: no prefill at the chunk would evict the loan's
  slots, at the cost of a second group of lent extents in the residency; the measurement decides.

## Consequences

- `ignis.runtime.solo_loan` names the loan and where it came from; `ignis_expert_cache_lent_bytes` counts it with
  the ring while lent.
- Every prefill and encode hands back the loan with the ring: a prompt read at the chunk while lanes write runs on
  the cache less the loan, and each of its hand-backs evicts the coldest of the loan's slots too, which the decode
  after it climbs back from. A long prompt arriving while lanes write is the measurement that decides it.
- Qwen4-35B-A3B's `auto` solo width widens only on a plan that keeps the loan (#935): the widest of 8,192, 4,096
  and 2,048 within `model.prefill_chunk_solo_wait`, the most a request arriving during the solo read waits for its
  chunk, in percent of a prefill chunk's wait. Nothing at load gives a card's seconds a token, so the wait is counted
  as the chunk's tokens', the compute-bound case and the widest it grows; where copies bind, a wider chunk waits less.
  200 keeps 4,096 on a 2,048-token chunk; a served measurement of the bound decides its value.
