# The expert residency's step, measured in its parts on a served load

The drivers and the analysis behind two findings of spec #853, kept as they were run
(GitHub #854 and #860), so that a change to the offloaded decode step can be measured
the same way:

- [the step in its parts](../../docs/findings/2026-12-08-qwen4-35b-a3bs-expert-residency-step-in-its-parts-on-the-rtx-5090.md)
  (#854, arms A, B and C on one build);
- [the step redesigned](../../docs/findings/2026-12-08-qwen4-35b-a3bs-expert-residency-step-redesigned-on-the-rtx-5090.md)
  (#860, arms A and C on a build before the change and on one after it).

Qwen4-35B-A3B's trellis artifact is served on the simulated 16 GB card's flags (a VRAM
budget of 15,753,940,042 bytes with the expert cache's floor lifted, 131,072 context,
4 lanes, `hq-e8-2b`, a 2,048-token chunk, 1 GiB of n-gram table, drafting off). Arm
**A** runs on that budget, its experts offloaded; **B** on the whole card with the step
run (`IGNIS_FN_FIXED_SLOTS=0`, nothing to copy); **C** on the whole card as served (no
step). The step offloaded is A - C, device-only B - C. The scripts run under Git Bash on
Windows, as the runs were made (`cygpath`, `tasklist`, `netstat`, `taskkill`), with
`curl`, `jq` and Python 3 on `PATH`; nothing here loads another model.

| File | What it is |
|---|---|
| `leg.sh` | One leg: each arm of `ARMS` started twice in mirrored order (A B C, then C B A), per start an untraced load writing three passes at 1 and at 4 requests and a traced load per count. A start waits for the host's builds to end, and a load a build ran beside is marked `VOID`. |
| `trace.sh` | One start: the server (under `nsys profile --trace=cuda --cuda-graph-trace=node` when traced, with an environment of the system's variables alone, since a capture records it), a 16-token warm-up, the passes with `/metrics` read before and after each, then the CUDA trace exported to `capture_cuda_gpu_trace.csv`, the capture deleted, and with `BENCH` set `ignis-bench step-parts` on it (`step-parts.md`). |
| `py/drive.py` | One pass: N streamed requests at once, the long-reply prompts of `crates/bench/fixtures/small_card/` (request `k` takes `long_reply_<k mod 4 + 1>.txt`), 512 tokens at temperature 0; ms a token over the window from the last request's first chunk to the first request's last; the texts. |
| `py/summarize.py`, `py/passes.py` | A leg's ms a token per arm and count, the spread between starts, and the expert counters of `/metrics` a token (stall, misses, prefetches issued and used, bytes moved, decode series), per start and per pass. |
| `py/bykernel.py` | Device time a token by kernel name over traced starts, the warm-up's rounds left out. |
| `py/budget.py` | #854: a traced arm's parts on the round's path against C's of the same count and start. |
| `py/common.py` | What `bykernel.py` and `budget.py` share: a traced leg's device time a token by kernel name. |
| `py/whatif.py` | #854: per layer the round's wait on the previous layer's prefetch copy, and what is left of it with no time in the lookahead's router, ranking and placement, or with the copy's bytes halved. |
| `py/layers.py` | #860: per layer the branch's parts and gaps, and the what-ifs written before the change (the ranking at 1.5 us, the placement at 4 us, the resolve beside the copy, nothing ahead of the copy). |
| `py/hidden.py` | #860: the time a resolve runs beside the previous layer's still-running prefetch copy. |
| `py/same_text.py` | #860: arm A's texts against arm C's, pass by pass. |

## Running it

Each leg under the GPU lock, the card otherwise idle, an `ignis-server` and an
`ignis-bench` of the build in one directory:

```sh
make gpu-run CMD='ARTIFACT=<trellis artifact> EXE_DIR=<build> OUT=.scratch/step/q16 ARMS="A B C" bash tools/expert-residency-step/leg.sh'   # #854, about 15 min
make gpu-run CMD='ARTIFACT=<trellis artifact> EXE_DIR=<before> OUT=.scratch/step/before ARMS="A C" C_TRACED=first bash tools/expert-residency-step/leg.sh'   # #860, about 8 min a build
```

Then, on the CPU (`<csv>` a traced start's `capture_cuda_gpu_trace.csv`, `<skip>` the
warm-up's tokens, 16, `<tokens>` the pass's, the sum of its `drive-*.json` summaries):

```sh
python -I tools/expert-residency-step/py/summarize.py .scratch/step/q16
python -I tools/expert-residency-step/py/passes.py .scratch/step/q16
python -I tools/expert-residency-step/py/bykernel.py .scratch/step/q16 A-n1-s1-traced C-n1-s1-traced
python -I tools/expert-residency-step/py/budget.py .scratch/step/q16 1 1
python -I tools/expert-residency-step/py/whatif.py <csv> <skip> <tokens>
python -I tools/expert-residency-step/py/layers.py <csv> <skip> <tokens> 1.5 4
python -I tools/expert-residency-step/py/hidden.py <csv> <skip> <tokens>
python -I tools/expert-residency-step/py/same_text.py .scratch/step/after
```

`ignis-bench step-parts` splits a trace by the rule in `docs/agents/testing/bench.md`
("The expert residency's step in its parts"); a `.nsys-rep` stays on disk, never in a
commit (`docs/agents/findings.md`).
