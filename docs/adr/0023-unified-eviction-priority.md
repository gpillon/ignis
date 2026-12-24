---
status: accepted
---

# One eviction priority across GPU residency and the host tier

One priority model decides what loses residency on the device, in KV-RAM and on KV-disk, and its shared key is the
request class, `Agent` before `Interactive`. Two independent policies, the admission machine's and a tier with no
notion of class, would let a class change meaning when its state crosses the PCIe bus. One ordering for every level
was rejected too, so it is one model: on the device something is being served, and the admission machinery's
protection and entitlement (ADR 0004) outrank class, since a protected lane mid-stream is not a victim because its
owner is an agent; below the device nothing is served, and class alone says whose work costs most to lose. Eviction is
reactive, never pre-emptive.

**Retained state goes first**, on the device and below (ADR 0029): an evicted live sequence is work certainly
redone, a retained entry only a bet. On the device it never refuses or delays an admission, and it goes for pages
only: it holds no resident slot, so a need short of one frees a slot first and gives retained state up only for the
pages still short after that (ADR 0045). A retained entry carries the class of the request that produced it.

**What a decision in flight has kept stays until it ends**, whatever its class and that of what is retained already.
The retained state the prompts of a `/v1/decide` request leave, or find there, is not given up for a retained slot
while that request is answered. By class alone an `agent` decision, the default, gave up its own prompts before older
`Interactive` ones, its `found` steps were refused, and a retry lost more. Ended in any way, it ranks by class again.

- With every slot kept so, a new prompt is not retained; nothing waits and no slot is added. A decision that keeps
  more than the slots hold gives up its own oldest first, never another's.
- A live request short of pages still takes it, after all other retained state: retained state never delays an
  admission, and a decision's own next prompt could otherwise wait on its last.
- In KV-RAM and on KV-disk it goes after all other retained state, so only live work displaces it, and it asks its
  room in KV-RAM as an `Interactive` entry just used. A fan-out's head never goes there (ADR 0029).

**What leaves the device.**

- Retained state, prompt checkpoints before retained prefixes (ADR 0029). It spills to KV-RAM, displacing only
  retained entries that rank strictly below it there and never a live snapshot; when they cannot make its room, it is
  discarded and nothing in KV-RAM is, since the room is planned before anything goes.
- Then a live sequence, at a chunk or round boundary, protected lanes last. One that holds a shared prefix is a victim
  like any other: its snapshot materializes the prefix's pages (ADR 0024).
- A shortage of lanes takes a lane holder before a lane-less request, which frees no lane, then class, then least
  recently used.
- A shortage of pages moves only what ranks below its requester, by class then submission order (ADR 0045): `Agent`
  first, then what is not in the decode round, then the latest-submitted, since every decode lane carries the same
  use tick. What it never moves is in `docs/design/kv-tiers-and-live-moves.md`.

**What leaves KV-RAM.** Retained entries before evicted live sequences, then class, then probation before protected,
then least recently used. An `Interactive` entry idle past `--reuse-retained-interactive-ttl` ranks as an `Agent`'s
probation entry, or conversations nobody returns to would hold KV-RAM against every subagent; `Agent` entries have no
TTL.

**What leaves KV-disk** (ADR 0045). With the tier on, leaving KV-RAM is a move to the disk and leaving the disk a
discard, in KV-RAM's order, and a spill displaces only what ranks below it: no evicted live sequence is discarded for
room, only a failed read loses one, and when no tier has room the request waits. Without it, KV-RAM may discard a
live blob for a newer victim, which re-prefills.

## Consequences

- The asymmetry between the device and the tiers below is deliberate and tested as such: an `Interactive`
  snapshot in probation outlives an `Agent` snapshot in protected.
- A decision costs interactive use the retained prompts it displaces: up to every slot, for as long as it is
  answered, where by class it would have taken few. Those go to KV-RAM where it has room. Prompts that end meanwhile
  may leave nothing, and a second decision may be refused its `found` steps until the first ends.
- The class has to arrive from the workload. Where no request states one, every request is `Interactive` and the
  orderings collapse to what they were before class: a safe default.
- A third request class would change two orderings, not one.
- The ordering is expected to change as workloads teach more, and it is recorded so that a change is a decision,
  not a drift. A retention score in place of these orderings is open (#199).
