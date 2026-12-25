# A folded log's heads drop the row an exact id names

- Kind: experiment
- Status: current
- Observed: 2026-12-25
- Last verified: 2026-12-25
- Scope: `/v1/decide` `locate` over a log on the 27B's served NVFP4 file: which step loses a line that exists
- Topic: decide-locate
- Related: [GitHub #1031](https://github.com/gpillon/ignis/issues/1031);
    [the shortlist's acceptance](2026-09-28-locate-shortlist-acceptance-partial.md);
    [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md); `tools/locate-sets/id_lookups.py`
- Superseded by: none
- Summary: Registered, not yet run: how often a folded log's `locate` on the 27B keeps the row an exact id names, against the 34 of 37 set R3 kept at the same step.

## Question

"Which line is the payment request r4024?" is answered "absent" though the
line is in the log. Which step loses it, how often, and is that rate the one
the shortlist was accepted at?

## Evidence

### Registered before any question of the set was asked

- **The set**: `tools/locate-sets/id_lookups.py write`, seeds 1031 to 1035;
  30, 120 or 480 lines of the asked template; ids in sequence (`r4024`), six
  random digits, or eight random hex digits; 45 logs, eight questions each,
  360 questions, every target present.
- **The recorded rate**: on set R3, of the 37 present questions whose template
  level 1 had right and whose template has more than sixteen rows, the end
  heads kept the target among their sixteen on 34 (91.9%), and the last
  `choice` named every target it was given.
- **The rule** (`id_lookups.verdict`): over the 360 questions asked with the
  defaults, *worse than recorded* when the 95% Wilson interval of the share
  answered right lies under 91.9%, *better* when it lies over, *as recorded*
  otherwise. Questions of one log are not independent, which the interval
  does not count.
- **Beside the rule**, read and not judged: the same questions with
  `compression: none`; and the asked template's rows sent as a log of their
  own and read whole, the same reading by the same heads, in four renders: the
  fold's (`cut`), its values with no shared prefix cut (`full`), those with
  the id at the row's end (`last`), the lines as sent (`lines`). A difference
  of ten points between `cut` and `full` puts the prefix cut among the causes;
  between `full` and `last`, the id's place in the row.

- **Added before any question of the set was asked**, after eleven questions
  of the state that raised the ticket were asked again: the 27B's rotary
  table follows its context, and what the heads keep moved with it. The server
  that raised the ticket ran at `yarn:4`; set R3 was asked at a context of
  262,144, with no scaling. So the rule is judged at `yarn:4`, and the same
  questions are asked at 262,144 beside it: a difference of ten points puts
  the scaling among the causes.

## Finding

Not run yet.

## Implications

None yet.

## Limits and unknowns

None yet.

## Follow-ups

None yet.
