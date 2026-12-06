---
status: accepted
---

# Qwen4-35B-A3B has two drafters, its MTP head by default, which the recorded agent requests chose

Qwen4-35B-A3B drafts with its own MTP head or with a DFlash2 drafter, a second small model of its publisher's, one
drafter a load, chosen at start with the settings the 27B's two drafters take (ADR 0095), in the model's own scope
too. The head is the default where a profile drafts (#817).

- **The default is the faster drafter on the recorded agent requests.** A real agent session, sent again to the
  server and timed by the server's clock (an agent's answer is mostly a tool call sent whole at its end), decides
  each profile's default, under a simulated 16 GB budget for a 16 GB card: agent work is what this model is served
  for, and the figures on code, JSON or prose go to the guide. The head won them on the RTX 5090 and under the 16 GB
  budget (finding 2026-12-05-qwen4-35b-a3bs-two-drafters-on-the-recorded-agent-requests). Both drafters now verify
  the drafts that pay (ADR 0112): DFlash2 gained most where its drafts are seldom taken, conversation, prose and the
  agent requests (#829, #834), and #834's served pair, on a card not declared quiet, put it a few percent ahead of
  the head there, while the head drafts as many as pay too (#833). The head stays the default until a quiet
  measurement of both on the agent requests says otherwise (#826).
- **The drafter's dimensions are its file's.** The plan sizes its weights, its round buffers and its window from
  the `config.json` its container carries, and a load without it opens neither its file nor any memory for it
  (ADR 0109). A drafter missing, incomplete or another model's is refused by name before the checksum or any weight
  is read, at a start and on a switch.
- **Its window is named for it.** A window a profile gives the head is the head's, so a DFlash2 named without one of
  its own is refused at start, naming the flag; a switch drops one with no window of its own or one past what
  Flash-Next's program verifies, as it drops a backend a model does not draft with, and a live change that names it
  so is refused with the flags it needs.
- **Lanes share the round's verify rows** (`spec.draft_rows`): each lane drafts fewer as lanes join, and a round the
  rows leave no draft is a one-token round that still feeds the drafter's window, so it drafts again once fewer
  lanes share the rows; no lane count is refused. The row budget is the one setting that makes a drafter step aside
  as requests join; the guide says where each drafter is faster than none.
- **Its window moves with the conversation** (#816). It is a state section of the pool, so prompt reuse, KV-RAM,
  KV-disk and live moves carry it, and the drafts the next round takes ride the sequence's blob: a conversation
  moved and brought back drafts and writes as one never moved. The blob identity names DFlash2, so no state of a
  load with the head or with no drafter is read as its own, nor the reverse.
- **A lane that samples verifies the fixed draft.** The 27B's DFlash2 settings (the sampled draft, the shortlist
  head, the round shapes) are the 27B's alone.
- **The text is the model's.** Greedy output is the spec-off text under ADR 0056's near-tie rule, and the state a
  verify round leaves is the one a round with no drafts leaves.
- **Flash-Next has no DFlash2 drafter** and refuses one by name, at start and in the program's load.

## Considered Options

- **DFlash2 as the default on its first agent figures**: the client's clock had timed the tool calls as no token.
- **A setting of its own for the lanes above which a drafter steps aside**, apart from the row budget: the head
  needs none, and it would buy DFlash2's whole window alone, for a drafter that is not the default.
- **DFlash2 as the default at once.** The publisher's acceptance was measured on another target format; the default
  waits for the measurement on ignis's own build.
- **A profile's window carried to DFlash2.** It is the head's, measured for the head.
- **Proposing a moved lane's next drafts again from its restored window**, rather than carrying them: an eager
  proposal outside the round's graphs, where the drafts are a window's ids beside the n-gram context the blob
  already carries.
- **Refusing a load whose widest round fits no draft**: a server whose lanes are rarely all busy would lose DFlash2
  for its quiet hours, when it helps most.
