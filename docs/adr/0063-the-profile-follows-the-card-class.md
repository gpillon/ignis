---
status: accepted
---

# The profile follows the card class, and its defaults adapt to the budget

`--profile` defaults to `auto`, the built-in profile of the card's **card class**. And since a card's free memory
varies with what else holds it, a load whose VRAM plan (ADR 0030) refuses what its profile or the defaults gave
lowers those values until the plan fits, the **adaptation**, in place of a refusal.

**The class and its profile**

- A class is total memory alone, with one built-in profile each; the GPU generation is a second axis (ADR 0079),
  and the 12 GB class has no lower bound (ADR 0098). A total of no class is refused, naming `--profile`; a named
  profile always wins, `none` included. `rtx50-16gb`, the 16 GB profile's first name, stays an alias.
- What each profile sets is the code's, and every value of it a default: the operator overrides it, the load adapts
  it.

**Adaptation** is the 27B's ladder, and a narrower one for the expert models (the rules:
`crates/server/src/adaptation.rs`'s opening comment):

- Only a value the profile or the default gave adapts, by its source alone. A value the operator named never
  adapts, a file's equal to the default included, since a generated file names another card's numbers: on purpose
  unlike ADR 0046's `explicit`. A named solo width may narrow to the prefill chunk; a hand-built shape, as a GPU
  gate's, adapts nothing.
- The 27B's order puts speed before context length: the solo width (ADR 0018), the drafter's proposal head, the
  context, the lanes; DFlash2 stays on. An adapted context or `auto` solo width is kept only where, at more than one
  lane, the KV pool still holds one full sequence and a spare reservation. The context step, also the floor, and the
  spare reservation are config fields (ADR 0098).
- An expert model's load moves only the context, by the same step, and by another criterion: who pays the
  **shortfall**, the bytes by which every routed expert and one full sequence pass the budget. The **context
  priority**, `vram.context_priority` from 0 to 100, splits it: the context pays 100 less it percent, a step at a
  time, and the experts the rest, streamed from host memory. Their offloaded plan also holds the staging ring and,
  for a context below the offloaded pool's default (ADR 0045) at more than one lane, a larger pool than the one
  sequence the shortfall counts, so there the experts pay more than the rest. A context the operator named, or one
  beside a KV pool they sized, is planned as given, its priority ignored, which the load says.
- A load logs each step it took, and a refusal names those it tried. The values kept are the load's after the plan
  (ADR 0057); `GET /v1/config` keeps those configured.

## Considered Options

- **Detect whether the card drives a display.** Rejected by the owner: the free memory at start says it.
- **A profile per card of a class**, only once real-card measurements justify one.
- **Refuse instead of adapting.** A small card's free memory varies run to run.

## Consequences

- A load may run a smaller context than its profile names, and says so in the log.
- The drafter's head `auto` is the full head on every class, so the head's step never fires on a built-in profile.
  The classes below 32 GB pin the 27B's solo width to their prefill chunk, and the 16 GB profile turns vision on,
  which under the `host` residency (ADR 0075) costs no context while no image is in flight.
