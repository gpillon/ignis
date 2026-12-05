---
status: accepted
---

# Qwen4-35B-A3B has two drafters, its MTP head by default, which the recorded agent requests chose

Qwen4-35B-A3B drafts with its own MTP head or with a DFlash2 drafter, a second small model of its publisher's, one
drafter a load, chosen at start with the settings the 27B's two drafters take (ADR 0095): `--spec-backend`,
`--spec-draft-tokens`, the row budget of Flash-Next's program (`--spec-draft-rows`), and the model's own scope
(`--qwen435ba3b-spec-backend dflash2`). The head is the default where a profile drafts (#817).

- **The default is the faster drafter on the recorded agent requests.** A real agent session, sent again to the
  server, which the model answers in its own format, decides each profile's default, and for a 16 GB card it is
  chosen under a simulated 16 GB budget: agent work is what this model is served for, and both drafters' figures on
  short code, JSON or prose requests go to the guide. Those answers are timed by the server's clock, from its first
  token to its end: an agent's answer is mostly a tool call the server sends whole at its end, which a client's clock
  times as no token. On the RTX 5090 the head wrote them about a third faster than DFlash2 at 7 drafts, whose rounds
  commit about 2.5 tokens there against 5 to 6 on code, and faster than DFlash2 at fewer drafts; DFlash2 is the
  choice for code and JSON one or two requests at a time (finding
  2026-12-05-qwen4-35b-a3bs-two-drafters-on-the-recorded-agent-requests). Under a 16 GB budget the head wrote them
  about a fifth faster than no drafting and DFlash2 slower than none, so `rtx-16gb` drafts with the head too.
- **The drafter's dimensions are its file's.** Its sizes come from the `config.json` its container carries; the
  plan sizes its weights, its round buffers and its window (about 10 MiB a lane and device retained slot) from them,
  and a load without it opens neither its file nor any memory for it (ADR 0109: a part of the model's file of its
  own). A drafter missing, incomplete or another model's is refused by name before the checksum is read and before a
  weight is read, at a start and on a switch.
- **Its window is named for it.** DFlash2 has no default window here: a window a profile gives the head beside its
  own choice is the head's, so a DFlash2 named without one of its own is refused at start, naming the flag. A switch
  drops one with no window of its own or with one past the 7 Flash-Next's program verifies, the 27B's (make's start
  names an unscoped `dflash2` at the profile's window), as it drops a backend a model does not draft with, and a live
  change that names it so is refused with the flags it needs.
- **Lanes share the round's verify rows**, 8 by default: at 7 drafts one lane drafts 7, two 3, three and four 1, and
  from five lanes a round is a one-token round. That round still taps and appends, so the drafter's window has no
  hole, and it drafts again once fewer lanes share the rows. A load of eight lanes is no refusal. The row budget is
  the setting that makes a drafter step aside as requests join, and drafting at several requests at once is not
  slower than none unless it steps aside: the head's 2 drafts at 8 rows draft up to four lanes, faster than none up
  to three and even at four, and DFlash2 at 7 drafts one token a lane at three and four lanes, slower than none, so
  where it is named for several requests at once a row budget of 5 (4 drafts at one lane, 1 at two) steps it aside
  from three. On a 16 GB card `rtx-16gb` gives the head that budget, 2 drafts at one lane and 1 at two, which stay
  faster than none, and none from three: there a drafter's memory comes out of the expert cache, so stepped aside it
  is still slower than no drafting, the price of its gain for one agent at a time.
- **Its window moves with the conversation** (#816). It is a state section of the pool, so prompt reuse, KV-RAM,
  KV-disk and live moves carry it and its frontier, and the drafts the next verify round takes ride the sequence's
  blob: a conversation moved and brought back writes as one never moved, and drafts as one, up to the
  draft vocabulary's context rows, which are the load's (ADR 0111). The blob identity names DFlash2,
  the drafter on this program that keeps a window in every slot, so no state of a load with the head or with no
  drafter is read as its own, nor the reverse.
- **A lane that samples verifies the fixed draft**, the drafter's single best path. The 27B's DFlash2 settings (the
  sampled draft, the shortlist head, the round shapes) are the 27B's alone and ignored here.
- **The text is the model's.** Greedy output is the spec-off text under ADR 0056's near-tie rule, and the state a
  verify round leaves is the one a round with no drafts leaves.
- **Flash-Next has no DFlash2 drafter** and refuses one by name, at start and in the program's load.

## Considered Options

- **DFlash2 as the default on its first agent figures**, two to three times the head's: the client's clock had timed
  the tool calls as no token, and by the server's clock DFlash2 is the slower drafter on those requests.
- **A setting of its own for the lanes above which a drafter steps aside**, apart from the row budget: the head's
  2 drafts need none, and DFlash2's 7 at one lane with no drafts from three is what it would buy, for a drafter that
  is not the default.
- **DFlash2 as the default at once.** The publisher's acceptance was measured on another target format and another
  engine; the default waits for the measurement on ignis's own build.
- **A profile's window carried to DFlash2.** It is the head's, measured for the head; taking it would run the drafter
  at a window nobody chose for it.
- **Proposing a moved lane's next drafts again from its restored window**, rather than carrying them: an eager
  proposal outside the round's graphs that serving needs for nothing else, where the drafts are at most 7 ids beside
  the n-gram context the blob already carries.
- **Refusing a load whose widest round fits no draft**, as the program did first: a server whose eight lanes are
  rarely all busy would lose DFlash2 for its quiet hours, when it helps most.
