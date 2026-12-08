---
status: accepted
---

# The profile follows the card class, and its defaults adapt to the budget

`--profile` defaults to `auto`, which picks the built-in profile by the card's **card class**, its total memory
alone: the profile used to be chosen by name only, the RTX 5090's by default, and nothing read the card, so a 16 GB
card would have started under the 5090's profile without a word. And since the memory a card has free at start
varies with what else holds it, a 27B load whose VRAM plan (ADR 0030) refuses what its profile or the hardcoded
defaults gave lowers those values in a fixed order until the plan fits, the **adaptation**, where it used to be
refused with the byte deficit; and where an expert model's experts and such a context do not fit together, its
load splits the bytes missing between the two, where it used to stream the experts.

**The class and its profile**

- There is one class, with one built-in profile, for the 12, 16, 24, 32 and 96 GB cards. A total of no class is
  refused, naming `--profile`; a named profile always wins, `none` included. A profile per card of a class comes
  only if real-card measurements justify it.
- The class is memory alone, and the GPU generation is a second axis beside it (ADR 0079): RTX 30 and RTX 40 cards
  are in scope beside Blackwell, and the 24 GB class is the RTX 3090's and the RTX 4090's. The 12 GB class is a class
  of its own, with no lower bound (ADR 0098), so the 16 GB class no longer holds every smaller card. A catalog entry
  states the smallest class it loads on (ADR 0064).
- `rtx50-16gb`, the 16 GB profile's first name, is a permanent alias wherever a profile is named.
- What each built-in profile sets is the code's. Every value of a profile is a default: the operator overrides it,
  and the load adapts it.

**Adaptation** is the 27B's ladder, and a narrower one for the expert models, Flash-Next and Qwen4-35B-A3B. The
rules both ladders walk by are the opening comment of `crates/server/src/adaptation.rs`; what is decided:

- Only a value the profile or the hardcoded default gave adapts, by its source alone, and only when the plan is
  refused below its minimum. A value the operator named, by a flag, an environment variable, a file or a live patch,
  never adapts and is refused as before, a file's value equal to the default included: a file `config generate`
  wrote names the numbers of the card it was generated on. That differs on purpose from ADR 0046's `explicit`, where
  a value equal to the default counts as unnamed. The one exception is a solo width the operator named, which may
  narrow to the prefill chunk.
- A shape built by hand, as every GPU gate's is, adapts nothing, so a gate the card cannot hold is refused, never
  served at a context it did not ask for.
- The order is fixed: the solo width (ADR 0018) first, for its own reason, room for a second request before a wider
  chunk; then the drafter's proposal head, the context and the decode lanes, an order that puts speed before context
  length, on purpose. DFlash2 is never switched off by adaptation.
- An adapted context, and an `auto` solo width, is kept only where, at more than one lane, the KV pool still holds one
  full sequence and a spare reservation: room for a second request comes before a wider chunk. When none does and the
  operator named the lanes, the load keeps the largest context the plan holds, and the log says so.
- The context step, which is also the floor, and the spare reservation are config fields, which a profile may set
  (ADR 0098): a threshold that decides whether or how a load starts is a field, its value the default.
- An expert model's load moves only the context, by the same step, and by another criterion: not whether its plan
  fits, which sizes an expert cache from what is left, but who pays the **shortfall**, the bytes by which every
  routed expert and one full sequence pass the budget at the context given. The **context priority**,
  `vram.context_priority` from 0 to 100, splits it: the context pays 100 less it percent, by the fewest steps that
  save that share and never below one step, and the experts the rest, streamed from host memory. At 0 the context
  goes down until every expert fits, or to its last step; at 100 it is never lowered. A context the operator named,
  or one beside a KV pool they sized, is planned as given, its priority ignored, which the load says.
- A load names each step it took in the VRAM plan's log event, and a refusal must say which adaptations it tried.
  The values the load kept are the load's everywhere after the plan, an `auto` rope table resolved again for the
  context kept (ADR 0057); `GET /v1/config` keeps the values configured, `GET /v1/models` names the ones kept.

## Considered Options

- **Detect whether the card drives a display** and choose the context from it. Rejected by the owner: the free
  memory at start already says what the desktop holds, and adaptation answers it.
- **A profile per card of a class.** Memory-shaped fields are the same on every card of a class; bandwidth-shaped
  ones, the lanes and the draft tokens, need a real card to tune.
- **Refuse instead of adapting.** A small card's free memory varies run to run, and refusing what a smaller context
  would serve helps no one.

## Consequences

- A load may run a smaller context than its profile names, and says so in the log. An expert model trades the
  context its profile names for experts on the device as far as its context priority says: at 0, a card that holds
  every expert only below that context serves the smaller one, at the speed of experts that never leave the device,
  and one that holds them at no step serves the last step, its experts streamed beyond it.
- The drafter's head `auto` is the full head on every card class, so the head's step never fires on a built-in
  profile: the shortlist head is bound beside the full one and frees no bytes, and the one card that measured it
  found it slower too. The rule is revisited when a real 16 GB card measures the trade.
- The profiles of the classes below 32 GB pin the 27B's solo width to their prefill chunk: on a small class the KV
  pool comes before a wider chunk. `auto` stays the default for the RTX 30 and RTX 40 cards no profile pins.
- The 16 GB profile has vision on because under the `host` residency (ADR 0075) vision costs it no context while no
  image is in flight, at an envelope small enough that the encode fits the prefill scratch the profile reserves
  anyway.
