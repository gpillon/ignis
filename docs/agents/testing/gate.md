# Running the gate

ADR 0082's gate admits an artifact, or a change to a served route's numerics,
by three legs measured on ignis alone, in the load the artifact serves. The
decision, what passes each leg, the limits and who approves one are the
ADR's. This page says how each leg is run. The release's sm_86 gate is in
[testing.md](../testing.md#the-sm_86-gate).

The sets the legs read are not in the repo (ADR 0082), so the gate runs where
they are: check `make gpu-status` first, as for any GPU run.

## KLD against BF16

- The engine's `span_logits` dump of set A, at the serving configuration
  (hq-e8-2b KV, the served chunk), is scored per position against the model's
  own BF16 checkpoint, run layer by layer: KL(BF16 ‖ engine) over the full
  vocabulary, the mean over every position, with top-1 and a window-bootstrap
  95% CI beside it. The tools, set A's windows and the commands are in
  [`tools/kld-gate/README.md`](../../../tools/kld-gate/README.md) (`ref_kld.py`,
  `gate1.py`).
- A fine-tune is scored against its own BF16, with `gate1.py`'s two cross
  terms.
- Where the card cannot run the checkpoint, the reference is the BF16 model's
  64 most probable tokens per position, built once on the RTX 5090
  (`ref_top64.py`, `score_top64.py`).

### Two routes

The leg reads a model's logits two ways, scored alike: KL against the BF16
reference per position, and top-1, over the whole set and per domain.

- **The prompt route**: each window read in by prefill, every row a
  prefill's. The `span_logits` dump above is this route. It never runs a
  decode or verify round, so a kernel that moves only those rounds' bits
  cannot fail it: #831's and #838's were held by ADR 0056's tests alone.
- **The writing route** (#872): the same windows walked through the rounds
  that write a reply, teacher-forced: each lane's round is fed the text's next
  token whatever the model would have picked. Through plain decode rounds on a
  load without speculation, and through verify rounds on a verify-only load,
  whose drafts are the text's next tokens, so every column a round verifies is
  a position of the text. At one lane, and at several in one round: a round of
  `w` lanes verifies at the load's window at that width. A window's first row
  is its opening prefill's; every other row is a round's, on the round graphs
  the load captured.
- **The after-prompt route** (#938): what a user receives after a long
  prompt. Each window's first half, its first `valid / 2` tokens rounded
  down, is read as one prompt by prefill, a chunk at a time as the prompt
  route reads it; the second half is then written through plain decode
  rounds, teacher-forced, several lanes at once. It scores the rows of the
  second half's tokens alone, the prompt's last row (the one the first
  written token is drawn from) included, so its rounds read a KV the prompt
  route wrote. Beside it the prompt route still sees damage to the prompt's
  own positions that the written tokens may hide.

**When each is required.** A change to a prefill route's numerics runs the
prompt route. A change to a decode or verify round's numerics (a kernel those
rounds launch, the KV they read, the head they draw from) runs the writing
route, through the rounds it changes, at one lane and at several. The release
gate runs both routes, each on BF16 KV and on hq-e8-2b. A route's figures are
held to the same route's before the change (ADR 0082: the KLD over the whole
set at most 1.05 times, top-1 within 0.5 points, each domain reported).

The writing route walks Flash-Next's rounds, so it runs on Qwen4-35B-A3B; the
27B's harness has the prompt route alone. On Qwen4-35B-A3B both routes run
from one runner, on the sets its conversion recorded beside the artifact
(`references/test2048`, `references/long8192`), with the card to itself:

```bash
# --route prompt | decode | verify | after-prompt; --kv hq-e8-2b | bf16; --lanes N;
# verify: --drafts 7 --rows 0, the load's window at each width
cargo run -p ignis-server --features cuda --example qwen4_kld -- --route verify --kv bf16 --lanes 4
```

It prints `RESULT` lines per set and domain (positions, KLD, top-1, the
conversion's own figure), a pooled line per set and one over every position.
The conversion's figure is the whole windows', so on the after-prompt route,
which scores half of each window, only its KLD and top-1 compare, with the
same route's on another build.
The writing route's CI case is the small model of
`crates/bench/tests/bench_cpu/flash_next_scorers.rs`, walked through mock rounds at one
lane and at three, as the prompt route's is through a mock prefill.

## DFlash2 on against off

- Nine decode cells, the ones #340 measured: 8,192, 65,536 and 253,440 tokens
  of context, each at one lane cold, at two lanes, and at one lane with reuse.
  Decode tok/s, the drafter on against off.
- Reported beside it, not binding: #267's teacher-forced replay of 200 recorded
  agent turns, tokens per round against the counterpart's, with the 0.90 floor
  that #340 and #422 held as binding.

## Loop rate

- #340's loop set, four prompts at seeds 101 to 108, 32 requests, runs on the
  artifact and on its counterpart: one build, the same prompts and seeds.
- A request loops if the guard rewound it, if its reasoning holds a 6-gram at
  least 25 times, or if its worst 3,000-character zlib window compresses below
  0.20.
- The leg fails if the artifact loops more, at a one-sided Fisher exact p
  below 0.05 on the pooled counts.
- The loop guard stays at its default for this leg alone (ADR 0082).
