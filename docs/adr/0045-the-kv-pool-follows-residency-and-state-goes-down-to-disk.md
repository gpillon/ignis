---
status: accepted
---

# The KV pool is sized by whether the model is resident, and evicted state goes down to disk

The KV pool and an expert cache trade VRAM byte for byte, and the cache sets decode speed, so a load sizes its pool
by whether every weight is on the device: a **resident** load gives the pool the rest of the budget, and an
**offloaded** one reserves a default pool (`OFFLOADED_KV_POOL_TOKENS`) and leaves the rest to the cache. When the
pool runs out, a sequence ranked below the requester moves down a tier and resumes bit-exact: no work lost,
never a 503, on both models by one mechanism (`docs/design/kv-tiers-and-live-moves.md`).

- **The invariant**: the pool holds one `--model-max-context` sequence and a page per retained slot (ADR 0030), and
  a smaller pool refuses the start, naming the knobs, rather than silently cutting concurrency. That context bounds
  every request, so a sequence alone always fits.
- **Each model's expert cache floor** is a rule of speed (ADR 0055): writing slows in proportion to the bytes the
  cache lacks, with no cliff, so a load below it starts with a warning; `vram.allow_expert_cache_below_floor` off
  refuses it. A cache short of one decode step's slots in every class is refused either way.
- **A reservation is the prompt plus the generation cap**, whole and never grown. A request naming no cap gets
  `--model-default-max-tokens`, clamped to what its prompt leaves: three uncapped clients fit the default pool
  where whole contexts fit two. Concurrency follows the lanes' caps, not their use.
- **Only an admission moves a live sequence** (ADR 0023), and only when free pages, retained state, the waiting
  claims below it and the moves it can start make the whole room together; otherwise nothing is given up and it
  waits. Retained state goes first, for pages only: it holds no resident slot, so an entry short of one frees one
  first and gives retained state up only for the pages still short.
- **Rank gates the victim**: class, `Interactive` above `Agent`, then submission order, kept across a move. A need
  moves only what ranks below it, so the top-ranked sequence always progresses; within a class the older may move
  the younger, never the reverse, so newcomers cannot keep moving the sequence that did the work. Entries go in rank
  order, each when its whole reservation fits, so a moved sequence comes back before any newcomer ranked below it.
- **KV-disk**, below KV-RAM, takes what KV-RAM gives up of a checkpoint and the live victim it cannot take; a
  retained prefix is discarded, since nothing brings one back from the disk. With the tier on, no evicted live
  sequence is discarded for room: only a failed read loses one. It is off by default on the 27B
  (`kv_disk::default_bytes`), whose large KV-RAM arena and fast prefill leave the disk little to save.
- **Lazy, one push ahead**: a blob reaches the disk only when KV-RAM gives it up, never eagerly, which writes state
  never needed and wears the drive; the one write ahead is the one the device's next push would start (room
  standing). A write holds back a live move only when it makes that move's room.
- **A cache, not a reservation**: the budget is a ceiling, a write past the volume's margin is refused, and the tier
  never refuses a start. It keeps nothing across a restart or a model switch, where it would hold every
  conversation's state at rest; its files carry the load's identity, so keeping them needs no format change.

## Considered Options

- **Reservations that grow page by page**, preferred for concurrency, put a leaf call on decode at every page; their
  gate moved the 27B's ITL p99 past the owner's rule
  ([the finding](../findings/2026-10-08-kv-page-growth-gate.md)), and growth was never gated at its 32-page step.
