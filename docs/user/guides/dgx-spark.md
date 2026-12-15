---
title: "DGX Spark"
description: "Ignis on the DGX Spark (GB10): what has run, how to start it, how its one memory is planned, and what is missing."
sidebar:
  order: 30
---

The DGX Spark is becoming a card ignis supports
([#965](https://github.com/gpillon/ignis/issues/965)). From 0.12.0 a release
carries a build for it, **experimental**: one model has been measured on one
Spark. The 0.11 releases do not run there: they are built for x86-64 and compute
capabilities 8.6 and 12.0, and the Spark is `aarch64` and 12.1.

|                    | RTX 5090      | DGX Spark (GB10)          |
|--------------------|---------------|---------------------------|
| Memory bandwidth   | ~1,792 GB/s   | ~273 GB/s                 |
| Streaming multiprocessors | 170    | 48                        |
| Memory             | 32 GB GDDR7   | 128 GB LPDDR5x, shared with the CPU |

Writing is bound by how fast the weights are read, and reading a long prompt
mostly by compute, so a Spark is slower than an RTX 5090 at both. What it has
is room: models and conversations that a 32 GB card cannot hold.

## Start it

From 0.12.0 each release, and the `develop` build of every push to `main`, has
two builds for the Spark, from one compile. Neither runs on another arm64
machine.

**The container image** is the same `ghcr.io/gpillon/ignis` as everywhere: a
pull on a Spark takes its `linux/arm64` side, which carries the CUDA runtime.

```sh
mkdir -p models && sudo chown 10001 models
docker run --rm --gpus all -p 8000:8000 -v "$PWD/models:/models" \
  ghcr.io/gpillon/ignis:latest --model-id qwen4-35b-a3b --download-path /models
```

**The archive**, `ignis-v<version>-aarch64-unknown-linux-gnu.tar.gz`, carries
the CUDA 13 runtime (`libcudart.so.13`) beside its binaries, which load it
from there: nothing of CUDA needs installing
([Install](../start/install.md#on-linux) says how to check the libraries):

```sh
./ignis-server --model-id qwen4-35b-a3b
```

With no profile and no budget named, the server recognizes the machine by its
128 GB and by the memory being the CPU's too, takes the
[`dgx-spark` profile](../concepts/profiles.md#dgx-spark), and loads the trellis
file of Qwen4-35B-A3B. The model must be on disk, or the server asks to fetch
it ([Get a model](models.md)).

## One memory, planned as two

On a card with a memory of its own, the [VRAM plan](../concepts/vram-plan.md)
and the [host plan](../configuration/host-ram.md) share nothing. On a Spark they
divide the same 128 GB, and each would count what is free at start as its own.
So the profile leaves 48 GiB out of the GPU's budget (`vram.headroom_bytes`),
for the host's part of a load, the system and your other programs:

| With 123 GB free at start | GPU budget | Host's part | Left |
|---|--:|--:|--:|
| Qwen4-35B-A3B | 72 GB | 14 GB | 37 GB |
| Qwen3.8-27B | 72 GB | 7 GB | 44 GB |
| Flash-Next | 72 GB | 33 GB | 18 GB |

These are the plans' own figures, not measurements on a Spark. What a model
does not need of its budget holds conversations.

- **Free memory is read from the system** (`MemAvailable` in `/proc/meminfo`),
  because NVML has no figure for this memory. It counts the page cache the
  system can give back.
- **To use less**, name a budget: `--vram-budget-bytes 32G`. It replaces the
  headroom.
- **Flash-Next needs about 104 GB free at start** for every expert in the GPU's
  part and a whole 1,048,576-token conversation. With less, its context is
  shortened; below about 100 GB some of its experts are kept twice in the one
  memory, which is slow and frees nothing. `--qwen38flashnext-ngram-hot-bytes 2G`
  with `--qwen38flashnext-vram-headroom-bytes 24G` asks for about 78 GB, and
  reads the rest of its n-gram table from the disk.

## What was measured

Qwen4-35B-A3B's trellis file, MTP with 2 drafts (the profile's then; from
0.12.0 it drafts up to 7 at costs of 0.2, as the 96 GB profile does, not yet
measured on a Spark), one request at a time, on one Spark, 2026-12-11, with
`ignis-bench small-card`, one run:

| | |
|---|--:|
| Writing code, long replies, median | 121 tok/s |
| Short replies, median | 98 tok/s |
| First token, 8,192-token prompt | 2.8 s |
| First token, 65,536-token prompt | 12.8 s |

Nothing else has run there: not the 27B, Flash-Next, the NVFP4 file, the image
model, nor several requests at once.

## What is missing

- A start of the container image on a Spark: only the archive's binaries have
  run there.
- The drafters, the lanes and the prefill chunks measured on a Spark: the
  profile's are starting points.
- One plan for the one memory: today experts and KV pages that do not fit are
  still moved "to RAM", which frees nothing here.

[#965](https://github.com/gpillon/ignis/issues/965) tracks each. To build it
yourself, on the Spark or any arm64 Linux, the `Containerfile` needs no CUDA
toolkit on the machine, only the Spark's architecture named
([building](../contributing/building.md#other-card-architectures)):

```bash
docker build -t ignis:dev -f Containerfile --build-arg CUDA_ARCHITECTURES=121a .
```
