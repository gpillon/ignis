---
title: "Why not DGX Spark?"
description: "Why ignis does not target the DGX Spark (GB10, SM121), and what running it there takes."
sidebar:
  order: 30
---

Ignis targets NVIDIA RTX cards: every model on an **RTX 5090** or an **RTX PRO
6000**, both compute capability 12.0, and the 27B on the 16 GB RTX 50 cards and
the RTX 3090 too ([What it runs on](../start/index.md#what-it-runs-on)). The DGX
Spark is the obvious question — a Blackwell GPU with native NVFP4, 128 GB of
memory, on a desk. Why is it not on the list?

## The goal is speed, for coding

Ignis was built for one job: to be a **very fast** local engine for coding
agents. An agent does not read one long answer. It works in loops: read a file,
call a tool, wait for the result, think, call the next tool, and one main agent
often has a handful of subagents doing the same thing on the same card. Every
turn waits on the model, and the waits add up. For this workload the numbers
that matter are how fast each lane decodes and how fast a long prompt is
prefilled. How big a model fits comes second.

Those numbers come from memory bandwidth, and that is where the Spark falls
short of the target:

|                    | RTX 5090      | DGX Spark (GB10)          |
|--------------------|---------------|---------------------------|
| Memory bandwidth   | ~1,792 GB/s   | ~273 GB/s                 |
| Streaming multiprocessors | 170    | 48                        |
| Memory             | 32 GB GDDR7   | 128 GB LPDDR5x, unified   |

Ignis's decode round is weight streaming at the card's bandwidth: on a 5090 it
is 15.81 ms of device time with the backbone GEMM at roofline (see the
[decode round](../why-ignis/decode-round.md)). A round that is bound by
bandwidth gets slower in step with the bandwidth, so the same round on a Spark
would take roughly **6.5× longer, around 100 ms instead of 16**. Prefill leans
on compute, and with a bit more than a quarter of the SMs it would likely be
**around 3.5× slower**. For an interactive coding loop, that is probably not
enough. It would be a different product, not a slower version of this one.

## But the road is not closed

That is an estimate, not a measurement. The port has since run on one — it
builds, starts, serves and generates, end to end, below — but no benchmark
has, and a smoke completion's rate is the drafter's acceptance on predictable
output, not the card's decode round. A few things argue against dismissing it
too quickly:

- **128 GB changes the budget.** On a 5090 the KV cache, the retained
  conversations and the vision workspace all fight over 32 GB. On a Spark they
  would have about four times the room: longer contexts, more retained state,
  and no need for a host-RAM spill tier.
- **Speculation earns more where bandwidth is scarce.** DFlash2 turns one pass
  over the weights into several accepted tokens. The fewer bytes per second a
  machine has, the more each accepted draft token is worth. How much of the
  gap it would close is unknown.
- **Throughput can matter more than latency.** A quiet, always-on box running
  background agents cares more about total tokens across all lanes than about
  how fast any single lane answers.

So the Spark is not a target today, and the argument above says it probably
should not be the main one. Still, it is worth exploring, and the first
measurement on real hardware would settle more than any further reasoning.

## The port, on real hardware

What follows was a reading of the code at v0.3.1, done without a Spark. It has
since been run on one: a DGX Spark (GB10), under RHEL 10.3 aarch64, driver
580.196.07, CUDA 13.4, ignis 0.12.0-beta.1. Each blocker's state there, and
what closing it took (ADR 0115):

1. **GPU architecture — closed.** The kernel leaf compiles for `121a`: every
   target, the NVFP4 W4A4 and TMA sources with the block-scaled FP4 MMA
   (`mma.sync…kind::mxf4nvf4.block_scale`,
   [`common/mma.cuh`](../../../kernel/vendor/src/ops/common/mma.cuh)), the TMA
   bulk tensor copies and `setmaxnreg`
   ([`nvfp4_w4a4_tma.cuh`](../../../kernel/vendor/src/ops/linear/nvfp4/nvfp4_w4a4_tma.cuh))
   included. The reading expected the architecture-specific instructions to
   exist on `121a`; the compile confirmed them, `setmaxnreg` most of all. The
   build that ships is `120a;121a` — one binary carrying both card families,
   every RTX Blackwell kernel intact beside the Spark's. The build steps are
   the same two scripts, [`kernel/build.sh`](../../../kernel/build.sh) and
   `kernel/build.ps1`, with the knob set:

   ```bash
   IGNIS_CUDA_ARCHITECTURES='121a' bash kernel/build.sh
   IGNIS_CUDA_ARCHITECTURES='120a;121a' bash kernel/build.sh
   ```

   On Windows, set `$env:IGNIS_CUDA_ARCHITECTURES` before running
   `kernel\build.ps1`. The knob needs an arch-specific Blackwell entry (`120a`
   or `121a`): without one, the configure step stops with an error that names
   it ([`kernel/CMakeLists.txt`](../../../kernel/CMakeLists.txt),
   [building](../contributing/building.md#other-card-architectures)).
2. **CPU architecture — closed.** The Spark is ARM (`aarch64`), and a native
   build runs: `mk/os/linux.mk` reads the triple from `uname -m` (an explicit
   `TARGET_TRIPLE` still wins), the Rust code uses no x86 intrinsics, and the
   build script links from `$CUDA_HOME/lib64`, which ARM installs of CUDA also
   provide. There is still no ARM release archive or container image — the
   [Containerfile](../../../Containerfile) names `linux/amd64` — so on a Spark
   ignis is built, not pulled.

   Speech was the one piece that refused aarch64: its quantized kernels were
   AVX2-only, and the CPU executor answered with "the CPU lacks AVX2". A NEON
   kernel family now carries the same matmul tiles and quantizers,
   bit-identical to the scalar reference — NEON is the architecture's baseline,
   so there is nothing to detect and nothing to refuse — and the speech model,
   with the diarizer that computes on it, serves on a Spark.
3. **NVML memory query — closed with a fallback.** On the Spark's unified
   memory NVML reports no memory at all (`nvmlDeviceGetMemoryInfo` answers not
   supported; `nvidia-smi` shows N/A), and the start refuses where the free
   memory is unreadable (GitHub #210). The leaf now falls back where NVML has
   no figure: `cudaMemGetInfo` reads the same pool, latched once per process,
   and says the swap on stderr once
   ([`kernel/src/device.cu`](../../../kernel/src/device.cu)). What the reading
   could not know without a Spark to measure on:
   - `cudaMemGetInfo`'s first call makes the process's primary context (~170
     MiB on the Spark, which NVML's per-process figure — one NVML query that
     does work on the Spark — confirms), so the plan's "read before the
     context" order relaxes to "read through the context". The accounting
     stays consistent: the reading counts the caller's own context as used,
     and the plan's add-back of the context (GitHub #604) then measures
     nothing to add, or the small residue the first device's stream and event
     add beyond it; where the reading falls no lower, the plan falls back to
     its constant context figure, a little over the Spark's real one — a
     smaller plan, never a refused one.
   - The reading is a conservative floor: it tracks the OS's `MemFree` and
     does not count reclaimable page cache, so a busy machine reads lower than
     it could serve — `cudaMalloc` succeeded far past a reported free figure,
     and the figure self-corrected upward after allocation pressure. The plan
     budgets from it, so the cost of the imprecision is a smaller plan, not a
     refused one.
4. **The memory plan assumes a discrete card — stands, deferred.** The VRAM
   budget (#210) and the KV arena in pinned host RAM (#213) treat device memory
   and host memory as two separate pools. On a Spark they are the same
   LPDDR5x: moving KV pages "to RAM" frees nothing and costs copies. A
   unified-memory mode would plan one pool and switch the spill tier off. It
   is owed with the first measurement rather than before it (ADR 0115): the
   two-pool assumption costs copies, not correctness.
5. **Launch shapes tuned on 170 SMs — stands.** Two vendored launchers read
   the SM count at runtime (the GDN gating projection plan and GQA prefill
   attention). Other grid shapes were tuned on a 5090. On 48 SMs that affects
   speed, not correctness.

### What the reading missed

6. **The card class.** A 128 GB machine reports 120.8 GiB of total memory, and
   no card class covered it: `--profile auto` refused the start with "a card
   of 120.8 GiB is no card class". The Spark is the 128 GB class now (112 to
   144 GiB), and `auto` resolves `dgx-spark` on it — a profile derived from
   `rtxpro6000`'s values, nothing of them measured on a Spark yet (ADR 0115).

## Running it on a Spark

On the Spark itself (aarch64, a CUDA 13.x toolkit, the kernel build
toolchain):

```bash
IGNIS_CUDA_ARCHITECTURES='120a;121a' make build      # one binary, both card families
ignis-server model download qwen3.8-27b --out ./models
ARTIFACT=./models/qwen3_8_27b_nvfp4full-v2.ninfer make start
```

`auto` reads the card, finds the 128 GB class and serves `dgx-spark`; no
profile need be named. `make doctor` reports the advisory checks (rustup, npm)
as missing where they are — neither is needed for a native build.

A verified run — GB10, RHEL 10.3 aarch64, driver 580.196.07, the 27B NVFP4
artifact — went like this: `ignis.config.source` logged `profile: dgx-spark,
profile_by: auto` over the 120.8 GiB total the fallback read; the load planned
a 35.5 GiB KV pool — 4,137,856 tokens at the profile's 1,048,576 context;
`/ready` answered; and the first completion came back correct, 145 tokens in
2.3 s on one lane. That rate is DFlash2 accepting most of its 7 drafts on
predictable output (counting 1 to 40, one number per line): it is not a decode
round, and one request is not a sustained load. The estimates below are
untouched by it.

## What to expect

The estimate above stands until a measurement replaces it: a decode round
bound by the Spark's ~273 GB/s takes roughly **6.5× the 5090's time, around
100 ms instead of 16**, and a prefill with a quarter of the SMs around
**3.5× slower**. What the 128 GB buys is room, not speed: longer contexts,
more retained state, no host-RAM spill tier to fight over — and, where
bandwidth is scarce, speculation that earns more per accepted token. A quiet,
always-on box running background agents cares about total tokens across its
lanes more than about one lane's answer; that is the case for a Spark, and a
benchmark on real hardware — the verified run above is a start, not one — is
what would settle the rest.
