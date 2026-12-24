---
status: accepted
---

# One eviction priority across GPU residency and the host tier

One priority model decides what loses residency on the device, in KV-RAM and on KV-disk, and its shared key is the
request class, `Agent` before `Interactive`. Two independent policies would let a class change meaning when its state
crosses the PCIe bus. One ordering for every level was rejected too: on the device something is being served, and
protection and entitlement (ADR 0004) outrank class; below it nothing is, and class alone says whose work costs most
to lose. Eviction is reactive, never pre-emptive.

**Retained state goes first**, on the device and below (ADR 0029): an evicted live sequence is work certainly
redone, a retained entry only a bet. On the device it never refuses or delays an admission, and it goes for pages
only, not for a resident slot, which it does not hold (ADR 0045). It carries the class of the request that produced it.

**What a decision has kept is not given up for a retained slot while a step of its request still follows it**, at the
latest until the request ends, whatever its class and that of what is retained already. It covers the retained state a
`/v1/decide` request's prompts leave or find there. Class alone was rejected: an `agent` decision, the default, would
give up its own prompts before older `Interactive` ones, and its `found` steps be refused. Then it ranks by class
again. Keeping all of it to the request's end was rejected: a long decision would hold every slot throughout.

- With every slot kept so, a new prompt is not retained; nothing waits and no slot is added. Prompts asked together
  that keep more than the slots hold give up their own, in the usual order, never another's.
- A live request short of pages still takes it, after all other retained state: retained state never delays an
  admission, and a decision's own next prompt could otherwise wait on its last.
- In KV-RAM and on KV-disk it goes after all other retained state. A fan-out's head never goes there (ADR 0029).

**What leaves the device.**

- Retained state, prompt checkpoints before retained prefixes (ADR 0029). It spills to KV-RAM, displacing only
  retained entries that rank strictly below it there, never a live snapshot; without that room it is discarded.
- Then a live sequence, protected lanes last, one that holds a shared prefix like any other (ADR 0024).
- A shortage of lanes takes a lane holder before a lane-less request, then class, then least recently used.
- A shortage of pages moves only what ranks below its requester, by class then submission order (ADR 0045); the order
  and what it never moves are in `docs/design/kv-tiers-and-live-moves.md`.

**What leaves KV-RAM.** Retained entries before evicted live sequences, then class, then probation before protected,
then least recently used. An `Interactive` entry idle past `--reuse-retained-interactive-ttl` ranks as an `Agent`'s
probation entry, or conversations nobody returns to would hold KV-RAM against every subagent.

**What leaves KV-disk** (ADR 0045). With the tier on, leaving KV-RAM is a move to the disk and leaving the disk a
discard, in KV-RAM's order: no evicted live sequence is discarded for room, and when no tier has room the request
waits. Without it, KV-RAM may discard a live blob for a newer victim, which re-prefills.

## Consequences

- The asymmetry is deliberate: below the device an `Interactive` snapshot in probation outlives an `Agent` snapshot in
  protected.
- A decision costs interactive use the retained prompts it displaces, up to every slot where the questions it asks
  together fill them, to KV-RAM where it has room. A prompt that ends while they do may leave nothing.
- Decisions at the same time compete for slots: one whose prompt finds them all kept by another's current questions
  has the step that follows refused.
- Where no request states a class, every request is `Interactive`: a safe default.
- A retention score in place of these orderings is open (#199).
