# Qwen4-35B-A3B's expert residency step in its parts, offloaded and device-only, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: kernel / Flash-Next program: the expert residency's step in a decode round (the resolve, the demand copy, the
  lookahead's branch, the rebalance), Qwen4-35B-A3B under a simulated 16 GB budget and on the whole card
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/854, https://github.com/gpillon/ignis/issues/853,
  https://github.com/gpillon/ignis/issues/860, https://github.com/gpillon/ignis/issues/856,
  https://github.com/gpillon/ignis/issues/839
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B at a simulated 16 GB, undrafted: the expert residency's step costs 0.98/1.07 ms a token at 1/4 requests, over half of it the round waiting on the previous layer's prefetch copy

## Question

Before the step that finds which experts are on the card is redesigned (#860): what does each of its parts cost a
written token, offloaded and device-only, which is the largest, and what could removing each give back at most?

## Evidence

**Build.** The `develop` prerelease of today's main (`8c2f6f1`), its release `ignis-server`, alone on the card under
the GPU lock, the sessions' quiet window up (their builds asked to pause), an empty config file, no `IGNIS_` variable but the one an arm
names. Every load was started twice, in mirrored order (A B C, then C B A). Writing is undrafted: the step's parts are
a decode round's.

**Requests.** After a 16-token warm-up (`Say hello.`, not streamed), the long-reply prompts of
`crates/bench/fixtures/small_card/long_reply_<i>.txt` (request `k` takes prompt `k mod 4`), 512 tokens each,
temperature 0, streamed, 1 or 4 at once. ms a token: from the last request's first streamed chunk to the first
request's last, over the chunks inside that window. Per start one untraced load wrote three passes at each count, the
expert counters of `/metrics` read around each pass; one traced load per count wrote one pass under Nsight Systems
(`profile --trace=cuda --cuda-graph-trace=node`), split by `ignis-bench step-parts` (below).

**The loads.** #810's simulated 16 GB plan: a budget of 15,753,940,042 bytes with the expert cache's floor lifted,
131,072 context, 4 lanes, hq-e8-2b, prefill chunk 2,048, 1 GiB of n-gram table; it gives the expert cache 9.03 GB
with the 606 MB staging ring lent, rebalancing every 16 rounds by 64 MiB. Three arms on those flags: **A** the budget
(offloaded), **B** the whole card with `IGNIS_FN_FIXED_SLOTS=0` (the step runs, nothing to copy), **C** the whole card
as served (#856: no step). ms a token, the mean of 2 starts x 3 passes (the first passes in brackets: the traced loads
are first passes):

| arm | 1 request | 4 at once |
|---|--:|--:|
| A, offloaded | 4.230 (4.335) | 2.360 (2.380) |
| B, device-only, the step on | 3.481 | 1.353 |
| C, device-only, served | 3.359 | 1.306 |
| **A - C, the step offloaded** | **0.871 (0.976)** | **1.054 (1.074)** |
| **B - C, the step device-only** | **0.122** | **0.047** |

The starts of an arm agree within 1.6% (A at four: 3.3%). A's counters a token, 1 / 4 at once: the demand copies'
stall (`ignis_expert_residency_stall_seconds_total`, decode) 0.213 / 0.228 ms (first passes 0.261 / 0.230), misses
5.5 / 5.1, prefetches issued 27.4 / 28.5 and used 11.1 / 13.9, 14.1 / 16.6 MB moved.

The parts, ms a token of device time, the mean of the two starts' traced loads (A; B in brackets where it runs):

| part | where | 1 request | 4 at once |
|---|---|--:|--:|
| the resolve (`resolve_demand_routed`), the router's top-k with it | the round's path | 0.210 (0.189) | 0.071 (0.060) |
| the rebalance's check, in layer 0's resolve | the round's path | 0.005 | 0.003 |
| the rebalance's relocation copy | the round's path | 0.002 | 0.002 |
| the demand copy (`copy_jobs_timed`) | the round's path | 0.334 (0.068) | 0.260 (0.007) |
| the round waiting on the previous layer's prefetch copy | the round's path | **0.642** (0) | **0.837** (0) |
| the lookahead's router | beside the experts | 0.084 (0.084) | 0.028 (0.028) |
| the lookahead's ranking (`rank_lookahead`) | beside the experts | 0.360 (0.330) | 0.086 (0.090) |
| the prefetch's placement (`resolve_prefetch`) | beside the experts | 0.565 (0.110) | 0.307 (0.031) |
| the prefetch's copy (`copy_jobs`) | beside the experts | **1.247** (0.035) | **1.296** (0.012) |
| the step, all its parts but the wait | | 2.808 | 2.052 |
| the same, each instant split with the work beside it | | 1.910 | 1.578 |
| the routed experts (`experts_decode`), C's in brackets | | 0.840 (0.837) | 0.381 (0.369) |

**The parts against the step.** C runs the router's top-k in its own kernel (`router_select_kernel`, 0.159 / 0.049
ms a token), which A and B fold into the resolve; the other kernels on the round's path add up to the same time in the
three arms (within 0.03 ms a token), though one alone may move (C's router logits take 0.05 ms a token more at one
request). Against C's traced load of the same count and start, the round's path of A
carries: the resolve net of the top-k 0.056 / 0.026, the demand copy (with the relocation) 0.336 / 0.262, the other
kernels -0.025 / +0.028, the wait 0.642 / 0.837: **1.010 / 1.150 ms a token**, against the step measured on first
passes, 0.976 / 1.074. B's path carries 0.064 / 0.038 against its measured 0.122 / 0.047: about 0.06 ms a token at
one request is in no kernel (the step's event and join nodes, launch gaps). At four at once the traced loads were
colder than any untraced pass (5.9 misses a token against 5.3, 11% more bytes moved).

**Where the wait comes from.** The next layer's step joins the lookahead's branch before its resolve; the branch runs
the lookahead's router, the ranking, the placement and then the prefetch's copy. 40% of the layers wait at one request
(90th percentile 57 us), 72% at four (median 66 us, 90th percentile 216 us). B runs the whole branch and never waits:
the wait is the copy's. From the traced timings (an inference: each layer's wait shortened by the time removed ahead
of its copy, the rest unmoved), the wait would be 0.18 / 0.51 ms a token with no time in the router, the ranking and
the placement, 0.18 / 0.28 with the copy's bytes halved.

**Device-only.** B - C is the step a device-only load pays when it runs: 0.122 ms a token at one request, 122 us a
round (the four pairings of starts give 0.084-0.160), and 0.047 at four, about 190 us a round of four rows
(0.037-0.055 ms a token, 150-220 us a round); #839 put it at 0.183 ms a token as a ceiling, #856's rebuilt
knock-out at about 120, 60 and 135 us a round at 1, 3 and 8 rows. These are the 16 GB plan's flags on the
whole card. The same A/B on the `rtx5090` profile (`make bench-qwen4-compare`, below) ran once and was void (a build
beside it, 12.7% between a build's starts at one request): its figures are not used here.

**Commands.** The legs ran from `tools/expert-residency-step/` (`leg.sh` with `ARMS="A B C"`; its README gives
the command and the analysis scripts, `py/summarize.py`, `py/budget.py`, `py/whatif.py`). Each run under the GPU lock
(`make gpu-run`), the card quiet. One load, arm A (B: without the last line's two flags, `IGNIS_FN_FIXED_SLOTS=0` in
its environment; C: without them), its config file empty:

```sh
ignis-server --config empty.yaml --server-bind 127.0.0.1:18854 --server-metrics-bind 127.0.0.1:19854 \
  --server-ui false --model-idle-unload 0 --model-loop-guard off \
  --model-id qwen4-35b-a3b --model-artifact <qwen4_35b_a3b_trellis_3p0-v2.ninfer> --profile none \
  --model-max-context 131072 --model-kv-format hq-e8-2b --model-prefill-chunk 2048 --model-prefill-chunk-solo 2048 \
  --spec-decode-lanes 4 --spec-backend off --vision-enabled false --ngram-hot-bytes 1G \
  --server-request-timeout 0 --server-stream-timeout 0 \
  --vram-budget-bytes 15753940042 --vram-allow-expert-cache-below-floor true
```

Once `/v1/models` says `serving`: the warm-up, `{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content":
"Say hello."}], "max_tokens": 16, "temperature": 0, "stream": false}`; then each pass, `/metrics` read before and
after, sends its requests at once to `/v1/chat/completions`, request `k` (from 0) with the content of
`long_reply_<k mod 4 + 1>.txt`, `"max_tokens": 512, "temperature": 0, "stream": true, "stream_options":
{"include_usage": true}`. The counters: `ignis_expert_residency_stall_seconds_total`,
`ignis_expert_cache_misses_total`, `ignis_expert_prefetches_issued_total`, `ignis_expert_prefetches_used_total`,
`ignis_expert_bytes_moved_total`, their decode series, the pass's difference over its tokens.

A traced load: the same server command after `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none
--cpuctxsw=none --cuda-flush-interval=500 -o capture`, with an environment of the system's variables alone (a capture
records it), one pass; then:

```sh
nsys stats -q -r cuda_gpu_trace -f csv --force-export=true -o capture capture.nsys-rep
ignis-bench step-parts --trace capture_cuda_gpu_trace.csv --tokens <the pass's tokens> --skip 16
```

`--skip` leaves out the warm-up's rounds. The parts against C, the top-k kernel and the what-if waits come from the
same CSV, by kernel name and by the rule `step-parts` uses for the wait (`docs/agents/testing/bench.md`, "The expert
residency's step in its parts").

The device-only A/B on the `rtx5090` profile, one build against itself:

```sh
make bench-qwen4-compare MODEL=qwen4-35b-a3b ARTIFACT=<qwen4_35b_a3b_trellis_3p0-v2.ninfer> \
  QWEN4_BASELINE=<ignis-server> QWEN4_CANDIDATE=<ignis-server> \
  QWEN4_COMPARE_ARGS='--exact-only --drafting off --at-once 3,8 --longest-tokens 0 --baseline-env IGNIS_FN_FIXED_SLOTS=0'
```

## Finding

Observed, one request / four at once:

- Offloaded, the step costs 0.98 ms of a 4.34 ms token and 1.07 of 2.38 (first passes; 0.87 and 1.05 over all three
  passes, as the cache settles). Its parts on the round's path add up to 1.01 and 1.15 ms traced, and the nodes with
  no kernel to about 0.06 and 0.01 more: 3-10% above the measured step, inside the first passes' spread between starts
  (0.12 ms for C at one request) and the traced loads' colder cache at four.
- **The largest part is the round waiting on the previous layer's prefetch copy: 0.64 and 0.84 ms a token traced,
  0.55 and 0.75 untraced, more than half and about seven tenths of the step.** The demand copy follows, 0.33 and
  0.26 (its stall 0.21-0.26 untraced). The resolve costs 0.06 and 0.03 more than the router's own top-k it replaces,
  the rebalance's check and relocation 0.007 and 0.005.
- The largest part by device time is the prefetch's copy, 1.25 and 1.30 ms a token, beside the experts. The round
  pays for it, and for the router, ranking and placement ahead of it on the branch (1.01 and 0.42), only where the
  branch outlasts the layer: through the wait.
- Device-only, the step costs 0.12 and 0.05 ms a token (122 and about 190 us a round), at #856's knock-out at one
  row and under #839's 0.183 ms ceiling; at four rows it is above the knock-out's 60 and 135 us at three and eight,
  the served round paying more than the knock-out's sublayers do.
- The ticket's 1.80 ms of a 3.41 ms token is the step's share of the work's instants (here 1.91 and 1.58 ms,
  undrafted), not what the token pays for it.

What removing each part could save at most, ms a token, one request / four at once, offloaded. The wait's row is
what the measured step leaves after the kernels (the traced wait in brackets), so that the rows add up to the whole
step (1.01 and 1.06 against 0.98 and 1.07):

| part | at most | how much of it, inferred from the trace |
|---|--:|---|
| the whole step | 0.98 / 1.07 | |
| the wait on the previous layer's prefetch copy | 0.55 / 0.75 (0.64 / 0.84) | of the traced wait, 0.46 / 0.33 with no router, ranking or placement time ahead of the copy; 0.47 / 0.55 with half its bytes |
| the demand copy | 0.33 / 0.26 | the misses it copies, 5.5 / 5.1 a token |
| the step's nodes with no kernel | 0.06 / 0.01 | |
| the resolve, over the top-k it replaces | 0.06 / 0.03 | |
| the rebalance's check and relocation | 0.007 / 0.005 | |
| the lookahead's router, ranking, placement, the prefetch's copy | 0 by themselves | only through the wait |

## Implications

Inferred, for the redesign (#860):

- Offloaded, the step is its copies: the wait on the prefetch copy and the demand copy are 0.88 of the 0.98 ms at one
  request and 1.01 of the 1.07 at four. A faster resolve, ranking or placement gives back at most their 0.06 ms on
  the round's path by itself; it pays through the wait, by starting the prefetch's copy earlier.
- The wait is what to take: a prefetch copy that ends before the next layer joins it (started sooner, fewer bytes),
  or a next layer that waits only for the experts it reads, not for the whole copy.
- Device-only, the step served is already gone (#856); a design that ran it on such a load would pay about 0.12 ms a
  token at one request.

## Limits and unknowns

- A profiler's node trace lengthens a token, the more the more graph nodes a round has: C by 14% (3.82 against 3.36
  ms a token at one request), B by 30%, A by 28%; A - C traced is 1.72 ms a token against 0.98 untraced. Kernels keep
  their durations (C's and A's routed experts agree within 0.4% at one request); gaps and spin-waits do not, so the
  step is measured from its kernels and the one wait, not from the traced round. The n-gram gate's wait
  (`gate_slice`) is left out of every sum: it waits on the host, and the tracer moves it. The wait on the copy is the
  traced one; untraced it is what the step leaves after its kernels, about 0.55 / 0.75 ms a token, inside 0.1 ms of
  the traced.
- The what-if waits assume the main path unmoved; they bound a redesign's gain, they do not predict it.
- Drafting off. A verify round steps once over its rows; the ticket's 1.80 ms came from the MTP head's starts of the
  bench (`qwen4-compare --16gb`), as each instant's share of the work, the method of the "split" line above. That line
  was not measured again on today's build.
- The device-only A/B on the `rtx5090` profile is still to be measured: the one here is on the 16 GB plan's flags.
- Flash-Next is not measured here.

## Follow-ups

- #860 redesigns the step on these numbers and re-runs the commands above after it.
