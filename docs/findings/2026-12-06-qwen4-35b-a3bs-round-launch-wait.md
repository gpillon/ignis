# Qwen4-35B-A3B's wait for each round's launch, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: kernel / Flash-Next program: a decode round's, a verify pass's and a verify commit's graph launch
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/836, https://github.com/gpillon/ignis/issues/811,
  https://github.com/gpillon/ignis/issues/810
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B: the copy calls that staged a round's inputs, not the graph launch, held the card idle (54-82 us a launch); graphs that take their inputs from mapped memory decode 0.5-3.1% faster with the same bits

## Question

A Qwen4-35B-A3B round depends on the token the round before produced, so the card has nothing to do from the moment it
hands its results back until the next round's graph starts. A profiler's trace of the host's calls put the graph launch
at 106-164 us a launch, a profiler's trace of the card's nodes put the card's wait at 0.7-0.8 ms a round. How long does
the card wait for each round's launch without a profiler, which host calls hold it, and what does removing them gain?

## Evidence

- Instrument (`kernel/src/flash_next/gpu_clock.h`, under `IGNIS_ROUND_TIMING=1`): each graph opens with a node that
  records an event; the clock's opening event before a round's first input copy and an event after its copies give the
  card's time from the first copy to the graph's first node, and from the copies' end; `steady_clock` around the copy
  calls, the launch's call and the queue's flush gives the host's. Counted by kind: a plain round's graph, a verify
  round's pass, its commit. The server's chain timing lines carry them (`docs/user/contributing/testing.md`).
- Runs: the release server alone on the card under the GPU lock, Qwen4-35B-A3B trellis 3.0, `--profile rtx5090`,
  262,144 context, hq-e8-2b, greedy, six 400-token answers one at a time, then three pairs and two sets of four at once;
  decode-only windows (a set's last first token to its first end). Drafting off, the MTP head at 2 drafts, DFlash2 at 7.
  A run with a compiler on the host at its start or end is VOID and left out. Scripts and logs:
  `.scratch/836/wait-arm.sh`, `wait3.py`, `wait-3/`, `wait-g2/` of the #836 worktree.
- Before (030c3a6d with the instrument), microseconds a launch, one lane:

| arm | kind | card: first copy to first node | card: copies' end to first node | host: copy calls | host: launch call |
|---|---|--:|--:|--:|--:|
| off | round | 86 | 3 | 54 | 24 |
| MTP | pass / commit | 179 / 29 | 13 / 7 | 71 / 28 | 25 / 17 |
| DFlash2 | pass / commit | 188 / 169 | 16 / 116 | 82 / 62 | 31 / 21 |

- The switch itself costs the build before 1.5-3% of decode (mirrored starts with and without it: MTP two of each,
  drafting off and DFlash2 one timed start each, the other void); the build after pays less, 0.8-1.1% at
  one lane. The host's copy calls are not the instrument's: a capture of the host's calls with the switch off (Nsight
  Systems' API trace) gives 6 copy calls and 53-61 us a launch, as above.
- After: the round's, the pass's and the commit's graphs take their inputs with one kernel at their head from a
  page-locked mapped block the host writes in place (`kernel/src/flash_next/round_inputs.h`), the same bytes into the
  same buffers. One lane: card first copy to first node 15 / 18 / 17 / 17 / 16 us (off; MTP pass, commit; DFlash2 pass,
  commit), the host's time before the launch call 11-14 us (no copy left: the clock's own opening event), the launch
  call 20-30 us.
- Speed, switch off, before (A) against after (C), mirrored A C C A, the same prompts, seconds a phase. The greedy
  answers are the same in all four starts at one lane; at two and four lanes one start of either build differs from the
  other three on a few answers, whichever build it is: the rounds the lanes share depend on when each request comes,
  and before #831 the attention's split followed a round's width.

| arm | one lane | two at once | four at once |
|---|--:|--:|--:|
| off | 8.753 -> 8.480 (-3.1%) | 5.335 -> 5.230 (-2.0%) | 4.562 -> 4.495 (-1.5%) |
| MTP | 6.524 -> 6.406 (-1.8%) | 4.515 -> 4.492 (-0.5%) | 4.190 -> 4.136 (-1.3%) |
| DFlash2 | 6.258 -> 6.115 (-2.3%) | 4.381 -> 4.300 (-1.8%) | 4.416 -> 4.395 (-0.5%) |

  The starts of one build agree within 0.1-0.6% but for MTP's two at once (1.7%) and DFlash2's four (0.7%).

## Conclusion

- Without a profiler the graph launch call is 17-31 us, not 106-164: the profiler's trace inflates it. What held the card
  was the copy calls that staged a round's inputs, 6 to 11 a launch at about 9 us each. The copies' end to the graph's
  first node, the ticket's first definition of the wait, is 3-16 us
  (0.08-0.7% of the wall) but on DFlash2's commit, 108-116 us, which went with its copies.
- Taking the inputs from mapped memory removes 40-70 us of host calls a launch and 70-170 us of card idle; decode is
  0.5-3.1% faster with the same bits: a digest of plain, MTP and DFlash2 runs at one, two and four lanes, rows staged
  and deferred, with and without the switch, equals the build before.
- What is left between rounds is the launch call (20-37 us a launch) and the host's own work (the scheduler, the tokens,
  the n-gram rows): the card's idle time is 1.7-2.3% of the wall after the change, against 2.8-7.5% before (under the
  switch). A round launched before its predecessor ends could take back the launch call, about 0.5-1% a round.

## Reproduce

Under the GPU lock, start the release server with the flags above and an empty config file, with
`IGNIS_ROUND_TIMING=1` for the clock's lines or `0` for a speed arm, send the six prompts one at a time, then the pairs
and the sets of four, and read each phase's wall time on the client and the clock's `launch` totals from the server's
`ignis chain timing` lines between a set's last `first_token` mark and its first `done`. The driving scripts were the
#836 worktree's scratch (`.scratch/836/wait-arm.sh`, `wait3.py`), not kept.
