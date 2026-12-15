---
title: "Building from source"
description: "The kernel leaf, the Rust workspace, the tests and the canary suite."
sidebar:
  order: 2
---

Two parts, in this order: the C++/CUDA kernel leaf, then the Rust workspace that
links it.

**Prerequisites**

- **Rust** — the workspace (Cargo).
- **A C++ toolchain** — MSVC C++ build tools (Visual Studio 2022, C++ workload)
  on Windows; GCC on Linux.
- **The NVIDIA CUDA Toolkit** (`nvcc`), target `120a` unless you name more
  ([below](#other-card-architectures)). Set `CUDA_PATH` (`CUDA_HOME` on Linux)
  if it is not on the default install path. Beyond `nvcc` and the runtime, the
  leaf includes two of the toolkit's headers, `nvml.h` and `nvtx3/` (the NVTX
  headers), which a CUDA environment installed piecemeal (from a package
  manager's components, or a Python environment's) can lack: check for them
  before the compiler stops on one. On Linux the link takes the runtime,
  `libcudart.so`, from `$CUDA_HOME/lib64`, or from
  `$CUDA_HOME/targets/x86_64-linux/lib` where an environment's CUDA has no
  `lib64`, and refuses naming both paths when neither holds it.
- **CMake 3.28 or newer + Ninja** — the kernel leaf builds with the Ninja
  generator, and `kernel/CMakeLists.txt` asks for CMake 3.28. Ubuntu 22.04's
  packaged CMake is 3.22, too old: take a newer one from
  [cmake.org](https://cmake.org/download/) or `pip install cmake`.
- **Node.js**, for the Playground.

On Linux, `make doctor` reports each of these: `nvcc`, `libcudart.so`,
`nvml.h` and `nvtx3/` in either layout, and the CMake version against 3.28.

## 1. The kernel leaf

`kernel/build.ps1` (Windows) and `kernel/build.sh` (Linux) configure and build
the leaf with CMake + Ninja + `nvcc`, targeting `SM120a` unless
`IGNIS_CUDA_ARCHITECTURES` names more ([below](#other-card-architectures)), in a
Release build, into `kernel/build/` —
which `crates/*/build.rs` link. The PowerShell script imports the MSVC
environment itself, so no developer prompt is needed. In a shell that already
has one (`cl.exe` on `PATH`) it uses that environment as it is, so a toolchain
the Visual Studio installer does not list builds too. It finds `ninja.exe` on
`PATH`, or, from 0.12.0, in the directory `IGNIS_NINJA_DIR` names (`make`
exports it from `local.mk`). From 0.12.0 the environment it imports ends with
it: a session that runs it, as the GPU profile does, gets its own back, so a
cargo run after it sees the `VCINSTALLDIR` and `VSCMD_ARG_TGT_ARCH` one before
it saw (two variables in the build fingerprints of the C dependencies,
`onig_sys`, `esaxx-rs` and `ring`) and rebuilds none of them.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File kernel\build.ps1
```

A second argument is an alternate build directory (`kernel\build.ps1 build-a`),
so a parallel workstream can verify new `.cu` files without contending on the
canonical `kernel/build/`.

Run by hand, the script builds the whole project, the leaf's CTest executables
included. A `--features cuda` cargo build passes `-ArchivesOnly` (`--archives-only`
to `build.sh`) and compiles only the two archives it links, `ignis_kernel` and
`ignis_vendor`, so it skips the tests' share of a cold build. `-Test` builds
everything and then runs CTest.

### Other card architectures

`IGNIS_CUDA_ARCHITECTURES` names the architectures the leaf is compiled for,
as a CMake list. Unset, it is `120a` alone: compute capability 12.0, the RTX 50
and RTX PRO 6000 Blackwell cards. It is read in one place,
`kernel/CMakeLists.txt`; both build scripts, the `--features cuda` cargo build
(which rebuilds the leaf when the variable changes) and the container build
(`--build-arg CUDA_ARCHITECTURES=…`) pass it through. A `make build` sets
nothing, so it builds `120a` alone.

```powershell
$env:IGNIS_CUDA_ARCHITECTURES = '86;120a'
powershell -NoProfile -ExecutionPolicy Bypass -File kernel\build.ps1
```

`86;120a` adds Ampere (RTX 30). The sm_86 machine code also runs on Ada
(RTX 40), and `89;120a` adds Ada alone. `80;120a` adds compute capability
8.0, which from 0.12.0 the catalog reads as Ampere; its sm_80 code also runs on
the RTX 30 and RTX 40, outside the full-rate rule below, which reads sm_86
code alone. From 0.12.0 the release builds the Linux tarball and the image
for `80;120a` too, beside the `86;120a` ones and apart from them
([Install](../start/install.md)): nvcc compiles the same kernels to more
instructions for sm_80 than for sm_86, so the two lists are not one build. From 0.12.0 `.github/workflows/image-architectures.yml` builds
and publishes the container image for a list the release does not build, or
for a branch before it is merged, as
`ghcr.io/gpillon/ignis:archs-<list>` (the list's `;` as `-`): run by hand with
the list, or by a push to a branch under `image/`, which builds `80;120a`. Each list keeps an arch-specific
Blackwell entry such as `120a`: the NVFP4 W4A4 prefill GEMMs, the block-scaled
FP8 kernels and Flash-Next's decode clusters and staged kernel compile for that
entry alone, and so do three vendored kernels that declare more than 48 KiB of
static shared memory per block (the W8 linear's small-T and split-K routes, the
i8 decode attention), on no route the 27B's trellis artifact takes. A launch
of one on another card fails with CUDA's "no kernel image is available".
ignis's attention route of the 27B's decode and verify rounds over
`hq-e8-2b` compiles for that entry alone too, and a load on another card keeps
the vendored route ([Context and speculation](../configuration/context-and-speculation.md)).
Every architecture added costs another device compile of nearly every
translation unit.

**Releases are built for `86;120a`**, on Windows and on Linux, the container
image included: `.github/workflows/release.yml` sets the variable for both
builds. From 0.12.0 the arm64 Linux archive and image are built for `121a`, the
DGX Spark's, and held to it in the same way. Before packaging, `mk/cuda-build-check.sh` reads each binary
(`ignis-server`, `ignis-bench`, `ignis-artifact-inspect`) and refuses one that
carries no machine code for an architecture of the list, or for 8.6 or 12.0,
which the workflow requires apart from the list (`--require`): a release
without code for 8.6, or without code for 12.0, is not published, whatever
the list says. The sm_120a code in such a build is the same, byte for byte, as
a `120a`-only build's.
The same check refuses a build whose 8.6 code holds, in any kernel, listed or not
(a kernel no line names is held too, and named in the refusal), a tensor-core form
those cards run at half rate (`mk/full-rate-kernels.txt`). The kernels that predate
the rule are listed there as declared exceptions, each naming the issue that
parks its conversion. One of them the head runs: the vendored small-T attention
over hq-e8-2b, BF16 with an f32 accumulator, which the target's attention
layers run in their decode rounds on those cards, and the head in its rounds
and its prefill calls of 8 rows or fewer
([issue #642](https://github.com/gpillon/ignis/issues/642)).

Which cards are supported is in [What it runs on](../start/index.md#what-it-runs-on).
A card none of the listed architectures runs on is refused at start
([Troubleshooting](../troubleshooting.md#starting)).

On a card below compute capability 9.0, programmatic dependent launch, an
sm_90 feature, is off: a kernel that would start early waits for the one
before it on the stream instead.

On a card below compute capability 12.0 the server picks what the card runs:

- the 27B's prompt attention left unset, or named `8bit` or `fp8`, runs the
  integer band, and its trellis prefill left unset runs the dense prefill;
  `GET /v1/config` reports both as `int8`, the card their source, and `fp16`
  for either, named or a profile's, keeps the FP16 band or the fused prefill
  ([Context and speculation](../configuration/context-and-speculation.md));
- `--model-exception-weights fp8` is refused: the exception tensors stay
  BF16, since in FP8 they prefill on the block-scaled FP8 tensor cores;
- the 27B NVFP4 artifact, the image model and Flash-Next's staged decode
  (`IGNIS_FN_MOE_STAGED=1`) are refused before the load, by name
  ([Troubleshooting](../troubleshooting.md#starting)). The 27B loads from its
  trellis artifact (`--model-id qwen3.8-27b-16g`, or
  `qwen3.8-27b-12g` on a 12 GB card).

On every card the 27B's 48 linear-attention (GDN) layers prefill on ignis's
own kernels, in the tensor-core forms a GeForce card runs at full rate
([Context and speculation](../configuration/context-and-speculation.md)).
That route has no option; the load logs which one runs
(`ignis.runtime.prefill_routes`), and the measurement switch that compares
it with the vendored kernels is a contributor's
([Testing](testing.md#measurement-switches)).

## 2. The Rust workspace

```
# GPU-backed: the real model, needs the kernel leaf built
cargo build --release -p ignis-server --features cuda

# CPU-only mock: protocol and loop work, no GPU, no kernel leaf
cargo build --release -p ignis-server
```

`--features cuda` enables the production GPU backend. Without it, or without an
artifact, the server runs the deterministic CPU mock: the endpoints, streaming,
telemetry and scheduler behaviour are real, the generated text is not, and every
completion reports `finish_reason: "length"` because the mock has no EOS token.

The cargo build reuses an already-built `kernel/build/ignis_kernel.lib` when
present, so it does not recompile the C++ leaf each time. On the MSVC triple the
binary lands in `target/x86_64-pc-windows-msvc/release/`.

Windows is the development host; Linux builds the same engine and is what the
container image is built from. Every `make` target runs on both hosts.

`.cargo/config.toml` pins the build target to the Windows (MSVC) triple, so a
bare `cargo build` or `cargo test` on Linux needs
`CARGO_BUILD_TARGET=x86_64-unknown-linux-gnu` in the environment; `make` passes
`--target` itself and needs nothing.

From 0.12.0 the `dev` and `test` profiles, which `cargo test`, the GPU profile
and `make build PROFILE=dev` build with, keep line tables only
(`debug = "line-tables-only"` in the root `Cargo.toml`) in place of full
debuginfo; the release profile is unchanged. A panic and a backtrace still
name each frame's file and line, and a debugger still steps line by line, but
shows no local variables. On Windows the workspace's test build
(`cargo test --workspace --no-run`) leaves a target of about 24 GB instead of
62 GB, most of the difference in PDBs, and builds faster: `ignis-runtime`'s
tests, built side by side from empty targets, took 321 s instead of 380 s. A
debugging session that needs the locals builds with full debuginfo, into a
target of its own:

```sh
CARGO_PROFILE_DEV_DEBUG=full CARGO_PROFILE_TEST_DEBUG=full CARGO_TARGET_DIR=target/full-debug cargo test -p ignis-server --test <file> --no-run
```

The profile is part of every artifact's name, so a target built before 0.12.0
keeps its full-debuginfo files beside the new ones until they are deleted:
delete it once (`cargo clean`, or the worktree's `target/`).

macOS is not a target: a Mac compiles the workspace without `cuda`
(`cargo check --workspace --all-targets --target aarch64-apple-darwin`) and
runs nothing, and CI checks that on every code push to `main` or `ci/**`
without ever blocking the run (#496).

## Tests

```
cargo test          # workspace-wide, CPU-only and fast — never touches the GPU
```

GPU work is checked by a separate, **explicit** suite (the GPU profile): it
requires the card to be free and **fails** — never skips — when the GPU is busy
or a kernel errors ([ADR 0006](../../adr/0006-exclusive-gpu-testing.md)). The
kernel leaf additionally has its own CTest executable running each vendored op's
reference test at real 27B geometry. The card fits one run at a time: check
`make gpu-status` first.

## Canary check

`ignis-bench canary` runs the fixed high-signal prompt suite against a live
server and checks each output is *sane* and *deterministic* — greedy plus a
fixed seed means an identical output on a repeat run
([ADR 0007](../../adr/0007-correctness-is-self-checked-not-matched-against-a-reference-engine.md)):

```bash
cargo run -p ignis-bench -- canary --endpoint http://127.0.0.1:8000
```
