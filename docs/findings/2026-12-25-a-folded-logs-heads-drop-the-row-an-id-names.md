# A folded log's rows lose the digits of the id a question names, and the heads drop the row

- Kind: experiment
- Status: corrected
- Observed: 2026-12-25
- Last verified: 2026-12-25
- Scope: `/v1/decide` `locate` over a log on the 27B's served NVFP4 file: which step loses a line that exists
- Topic: decide-locate
- Related: [GitHub #1031](https://github.com/gpillon/ignis/issues/1031);
    [the shortlist's acceptance](2026-09-28-locate-shortlist-acceptance-partial.md);
    [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md); `tools/locate-sets/id_lookups.py`
- Superseded by: none
- Corrected by: [the fold that cuts only at a separator](2026-12-26-a-folded-logs-rows-with-their-ids-whole.md)
- Summary: 27B, `yarn:4`, through 0.12.1: the fold cut the prefix ids share inside the id (`r4024` shown as `024`) and the end heads kept the asked row on 34 of 120 lookups in sequence, 117 with ids whole; since, ids stay whole.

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

### The state that raised the ticket, one question end to end

150 lines, twenty questions, asked again with no reasoning at `yarn:4`
(RTX 5090 limited to 450 W): the same six questions of twenty answer "absent"
as in the twelve reasoned runs, all lookups of a payment by its id. "Which
line is the payment request r4024?":

| step | what it had | the target |
|---|---|---|
| the state | line 24, `2026-09-28T09:00:24Z INFO payments request=r4024 user=u7 amount=88.12 status=200` | present once |
| the fold | 4 templates; line 24 in the payments' one, of 115 rows | kept, its row `024 \| 7 \| 88.12 @ 2026-09-28T09:00:24Z` |
| level 1 | all 4 templates to the `choice`, no heads (five or fewer) | the payments' template picked |
| level 2, the end heads | 115 rows, 16 kept | **95th of 115**: score -2.6, the sixteenth's 8.7; attention at its end 0.0007, the rows' mean 0.0017 and largest 0.0189 |
| the last `choice` | rows r4004, r4009, r4012, ... r4122 as sent | not among them |
| the answer | `p_none` 0.9993, `p_yes` 0.006 | `found` 0.003, `segment` null |

The target ranked 115, 95, 62, 55, 17 and 57 on the six, and 3 to 8 on the
five payment lookups answered right. In the twelve reasoned runs every
reasoning of the six lists sixteen ids without the asked one. The same sixteen
rows barely move with the question: four rows are kept for all eleven payment
lookups, and three of the five right answers are among those four. The same
eleven, the 115 rows sent whole: with the prefix left in, nine kept; the lines
as sent, eleven.

### The registered set

Answered right at `yarn:4`; a row the heads kept was named by the `choice` on
269 of 270.

| | all | in sequence | six digits | hex | 30 rows | 120 | 480 |
|---|---|---|---|---|---|---|---|
| defaults (`template_fold`) | **269/360** | **34/120** | 118/120 | 117/120 | 99/120 | 85/120 | 85/120 |
| `compression: none` | 280/360 | 78/120 | 96/120 | 106/120 | 120/120 | 99/120 | 61/120 |

- **The rule: worse than recorded.** 74.7%, interval 70.0 to 78.9%, against
  91.9%. Of the 91 missed, 90 answer "absent" with `found` at most 0.017, and
  one names another line.
- **The scaling is not a cause**: at 262,144, 275/360, and 36/120 in sequence.
- `none` carries no `found`: its 80 misses each **name a wrong line**.

The template's rows sent alone, the target kept among the sixteen:

| render of a row | all | in sequence | six digits | hex |
|---|---|---|---|---|
| `cut`, the fold's: `69 \| 25 \| 98.71 @ time` | 272/360 | 35/120 | 118/120 | 119/120 |
| `full`: `request=r5069 \| user=u25 \| amount=98.71 @ time` | 321/360 | 98/120 | 103/120 | 120/120 |
| `lines`, as sent | 324/360 | 95/120 | 110/120 | 119/120 |
| `last`: `user=u25 \| amount=98.71 @ time \| request=r5069` | 360/360 | 120/120 | 120/120 | 120/120 |
| `whole`: `r5069 \| u25 \| 98.71 @ time` | 355/360 | 117/120 | 119/120 | 119/120 |

`whole` was added after the first four were read, so it is exploratory. At
262,144 it keeps 354 of 360, 115 in sequence.
Both registered differences pass ten points: `cut` to `full` 13.6 over the
set and 52.5 in sequence, `full` to `last` 10.8.

Keeping more rows does less: the fold's own ranking holds the target of an id
in sequence in its first 32 on 65 of 120 and in its first 64 on 80.

### Set R3 read again

Of its 37 questions at this step, ten ask for values every one of which the
cut had shortened: 7 of those ten kept, against 27 of the other 27. All three
misses are there (`core.194` shown as `194`, `R32-M0-NF-C:J08-U01` as
`2-M0-NF-C:J08-U0`). Its other ten misses are at level 1: seven had the right
template among the five and the `choice` picked another, three did not.

## Finding

Observed: the line is in the log and in its template; the end heads, at the
fold's second level, do not keep its row, and the last `choice`, which names
nearly every target it is given, says rightly that none of its sixteen
answers. It does not depend on reasoning, which starts after that step. On
lookups by an id in sequence the defaults find 28% of the lines, far under
what the shortlist was accepted at; on ids that share no leading digits they
find 98%.

Observed: the fold's second level cuts the prefix a slot's values share
wherever they stop agreeing, inside an id too. Leaving the id whole, and
changing nothing else, keeps 97% of the same rows. (2026-12-26: true through
0.12.1. Since, the cut stops at a separator, so an id written without one is
whole: [the change and its measurement](2026-12-26-a-folded-logs-rows-with-their-ids-whole.md).)

Inferred: that cut is the cause. The row no longer holds what the question
names, so the heads rank by what is left (in the ticket's state, rows of user
`42` for questions about `r40..`). A second effect adds to it at length: the
end heads read a row where it closes, and the id stands at its start.

Observed: the answer misleads. "Absent" with `found` near 0 is the answer of a
log that does not hold the line, and here means "not among the 16 of 115 rows
that were read". The server knows which it is: the row count and the
candidates are in its `ignis.decide.located` event and not in the answer.
(2026-12-26: from 0.12.2 the answer carries them, as
[`shortlist`](../user/api/decide.md#finding-a-line-or-an-item).)

## Implications

- A lookup by exact id over a folded log is not to be trusted when it answers
  "absent" and the ids share their leading characters.
- A cut that stops at a separator is the change to measure first: it is one
  host function, costs about 5% more characters a row, and moves what R2's and
  R3's rows look like, so R3 and the `found` rates need asking again, on both
  models that fold a log.
- An "absent" over a shortlist that left rows unread can be told from one over
  every row, with no request more.

## Limits and unknowns

- One synthetic log shape, one question wording, one id slot, the first; eight
  questions share a log. `last` puts the asked slot at the end knowing which it
  is, which a fold does not.
- Every target is present: what a whole id does to a question whose id is
  absent was not asked.
- The 27B alone. Qwen4-35B-A3B's folded logs show the same rows to their own
  heads, not measured here.
- The server ran with 4 retained slots in host memory and no KV-RAM, the host
  being short of memory; the six misses are the default server's.
- R3's count is by the fold as it is now; ten of its questions, on windows
  whose fold was corrected since, are left out.

## Follow-ups

- Both changes are made. The answer says how many rows it was given
  (`shortlist`), and the fold cuts at a separator, so its rows are the `whole`
  render's:
  [the build and its registered measurement](2026-12-26-a-folded-logs-rows-with-their-ids-whole.md).
  `ids_in_sequence_keep_the_id_a_question_names_them_by`
  (`crates/core/tests/core_cpu/locate_fold.rs`) holds it, and
  `id_lookups.py` writes the rows this set was asked over itself.
