---
title: "Cutting a release"
description: "Version bump, changelog, tag, and what the release workflow publishes."
sidebar:
  order: 6
---

The version lives in four files: `Cargo.toml` and `web/package.json` (the
Playground ships inside the binary) and the two lockfiles, which the next
build would rewrite. The release workflow runs the same `mk/version.sh check`
`make version-check` does, so all four have to agree there too.

```
make version                     # what each of the four declares
make version-bump T=patch        # or minor, major
make version-bump V=1.2.3-rc.1   # or an exact version: x.y.z, -prerelease optional
make version-check               # all four files agree, before you tag
```

`version-bump` edits and stops there: the commit and the tag are printed, not
run, because pushing a `v*` tag publishes a release.

Before the tag is pushed, the machine-local tests run for real on
the owner's machine, on the commit the tag will name. The test targets
`mk/machine-local-tests.txt` lists read an artifact, a tokenizer, a recording
or a venv only that machine holds, so on CI they print a skip and pass; no
other run has them. A red test stops the release. The run is CPU only and
takes no GPU lock, and it ends with every skip line the tests printed, where a
fixture the machine lacks shows.

```
make test-machine-local          # every listed target, as cargo test runs it
```

What the release changed is drafted from the range, not written from memory:

```
make changelog                   # since the last v* tag, to HEAD
make changelog FROM=v0.1.1 TO=v0.1.2
```

It reads the issues the range's commits name, the ADRs added, amended or
removed in it, and the commits that name no issue, and prints Markdown for the version-bump
commit and the GitHub release body. It is a draft: the headings are sorted by
what the range can prove, not by what matters most.

`.github/workflows/release.yml` runs the CPU-only test suite on Linux, on
arm64 Linux and on Windows, split into four shards per host that together run every test once,
and, beside them, the one ignored test a runner can run, which downloads the
speech catalog's smallest entry from Hugging Face and checks it against its
pins; it builds the GPU engine for x86-64 Linux, arm64 Linux and Windows beside
them and at the same time, each on a runner of its own — on every push to `main`
or a `ci/**` branch. Nothing is published until the tests pass: a push to
`main` then moves the `develop` image and prerelease, and a `ci/**` branch
publishes nothing. A `v*` tag — which must match
`workspace.package.version`, or the job refuses it — turns the same run into a
GitHub Release and pushes the container image. The image is built by the same
job as the Linux tarball, out of the same compile, so the two can never carry
different binaries. That job runs once per architecture, and a later one, once
the tests have passed, joins the two images under one tag and pushes it (ADR
0032); on a `ci/**` branch it joins them and stops there, so the run's summary
says the joined image holds both. Both x86-64 hosts build the kernel for `86;120a`, so
every artifact runs on RTX 30 and RTX 40 cards as well as on Blackwell
([Building from source](building.md#other-card-architectures)); the arm64
build is for `121a`, the DGX Spark alone. From 0.12.0 a third leg of the
Linux job builds x86-64 again for `80;120a`, for cards of compute capability
8.0: its tarball is named `-archs-80-120a` and published with the others, and
its image is joined with no other, pushed to each tag with `-archs-80-120a`
after it. No build
packages a server that is not a CUDA build: `mk/cuda-build-check.sh` reads the
binaries and refuses a server that would fall back to the CPU mock, which
v0.9.0 and v0.9.1 shipped (#408), or any binary that carries no machine code
for 8.6, or none for 12.0 (on arm64, none for 12.1), which the workflow requires apart from the list the
build is given (#482). It also reads the 8.6 code of every kernel of the build, those added for the
RTX 30 and RTX 40 prefill and for the 27B's MTP head on those cards and any other
(one no line of the list names is held too), and refuses
one that uses a tensor-core form those cards run at half rate (HMMA with an f32
accumulator, BF16, TF32, FP8), naming the kernel
and the opcode (`mk/full-rate-kernels.txt`, #512); `cuobjdump`, which comes with
nvcc, must be on the build host. The Containerfile's build stage installs the
CUDA toolkit's `cuobjdump` package if its devel image lacks it, and points the
check at it (`IGNIS_CUOBJDUMP`).

## An alpha, a beta or a release candidate

A version with a prerelease part, after a hyphen (`0.11.3-alpha.1`,
`0.11.3-beta.1`, `1.0.0-rc.1`), is cut as any release: `make version-bump
V=0.11.3-alpha.1`, the machine-local tests, then the tag `v0.11.3-alpha.1`.
The workflow publishes it as a GitHub **prerelease**, never the
repository's latest release: `releases/latest`, where
[Install](../start/install.md) and the agent path send new users, stays the
newest `x.y.z`. Its image is tagged with its version alone
(`ghcr.io/gpillon/ignis:0.11.3-alpha.1`), never `latest` nor
`<major>.<minor>`. The guide is not deployed for it, and its Changelog section
does not list it: both read the `x.y.z` releases alone.

The guide's "from X.Y.Z" markings stay through the alphas and betas: a reader
of the latest release still runs the release before. The final release's version-bump
commit removes them (below). `make version-bump T=patch` on a prerelease gives
its own release, `0.11.3-beta.1` to `0.11.3`.

## The sm_86 gate

A release built for `86;120a` promises RTX 30 cards a kernel that was only ever
tested on the RTX 5090, so a release whose range touched the leaf or the routes
is checked on an sm_86 card before it ships. The release's coordinator runs it
on that card; CI has none. A release that touched neither skips it, and costs no
card time. Ask the range:

```
git diff --stat "$(git describe --tags --abbrev=0 --match 'v*')".. -- kernel/ crates/server/src/config/arch.rs
```

Any line of output means the gate runs; none means it does not. The gate has
three parts, and a failure of any of them stops the release.

**Quality.** The method is the
[first-light finding's](../../findings/2026-11-03-first-light-on-sm86.md): the
16 windows of 4,096 tokens of #340's gate 1, dumped by the `span_logits`
example at prefill chunk 1024 with the `hq-e8-2b` KV format, on the route a
card below compute capability 12.0 runs when nothing names one: the dense
prefill, the integer band and ignis's own gated delta net prefill. The example
reads the variables rather than the card's default, so the gate names the
route: `IGNIS_MODEL_PREFILL_LINEAR=int8 IGNIS_MODEL_PREFILL_ATTENTION=int8
IGNIS_GDN_PREFILL=ours`. The dump is scored against the BF16 checkpoint's 64
most probable next tokens per position (`kl_top64`,
`crates/bench/src/flash_next/kld.rs`). That reference is a set of about 90 MB,
the windows included, which stays out of the repo: `tools/kld-gate/ref_top64.py`
builds it from the BF16 checkpoint on the RTX 5090
([its README](../../../tools/kld-gate/README.md)), and the coordinator carries
it to the card. `tools/kld-gate/score_top64.py` scores a dump against it. The
limits are derived from the RTX 5090 on the same route: the same dump there,
under the same three variables, with the same windows, chunk and reference
set, scored by the same command. Its figures are 0.03887 for the top-64 KLD
and 93.35% for top-1 (the base 16 GB entry), and the limits, read on the `all`
row of the scorer's table, follow from them:

| | limit |
|---|---|
| `KLD top64`, all windows | at most 0.04081, 1.05 times the 5090's |
| `top-1` | at least 92.85%, 0.5 points under the 5090's |

```sh
# On the sm_86 card, from the release's checkout, the set ref27b-top64/ beside it
# (tools/kld-gate/README.md) and 32.5 GB free for the dump. ignis-server is the
# release candidate's; on Linux every cargo command here also needs
# CARGO_BUILD_TARGET=x86_64-unknown-linux-gnu.
export IGNIS_CUDA_ARCHITECTURES='86;120a'
ignis-server model download qwen3.8-27b-16g      # into ./models
# The dump under the GPU lock (make gpu-run), the switches reaching it from the environment.
IGNIS_MODEL_PREFILL_LINEAR=int8 IGNIS_MODEL_PREFILL_ATTENTION=int8 IGNIS_GDN_PREFILL=ours make gpu-run \
    CMD='cargo run --release -p ignis-core --features cuda --example span_logits -- models/qwen3_8_27b_trellis_sc30-v2.ninfer hq-e8-2b ref27b-top64/windows.json dump-sm86 1024'
python3 tools/kld-gate/score_top64.py ref27b-top64 dump-sm86 --json gate-sm86.json
```

A change that alters the 5090's numerics on this route records the 5090's new
figures in a finding first, from the same dump and score on the 5090, and the
limits follow them. Releases before 0.10.0 gated the FP16 band instead (0.04016
and 92.92%, from the 5090's 0.03825 and 93.42%); naming
`IGNIS_MODEL_PREFILL_LINEAR=fp16 IGNIS_MODEL_PREFILL_ATTENTION=fp16` still runs
that route on the card, and it is no longer the gate.

**The leaf's tests.** Built for `86;120a`, `ctest -LE sm120a-only` passes every
test, the MTP head's route among them (`ignis_kernel_w8_imma_test`). `ignis_kernel_gdn_gating_proj_tests` prints `budget` lines and names with
`FALLBACK`, and the SM count or cap of the pass, each case whose route's
cooperative schedule the card cannot hold resident, which runs a smaller split
or the composed route in its place (#478, #602): fallbacks there are expected,
failures are not.

```sh
bash kernel/build.sh            # kernel\build.ps1 on Windows: the whole project, tests included
ctest --test-dir kernel/build -LE sm120a-only --output-on-failure
```

**Smoke.** Start the server under `--profile auto` (on a 24 GB card that is
`rtx-24gb`, which turns DFlash2 and vision on). Its `GET /v1/config` reports
`prefill_linear` and `prefill_attention` as `int8`, the card their source: the
smoke runs the route the card's users run. Ask for:

- a greedy chat completion;
- a small image: the smallest the processor accepts, since it upscales every
  image to its 65,536-pixel floor, which is 256 patches at the vision tower and
  64 tokens after the merge (the request's `media.vision_tokens` in the
  server's log). The tower's W8 shapes have no small-token route (the SIMT
  routes serve up to 16 tokens, the merger's up to 4 or 5, and `mma_r64_c128`
  above), so no image reaches a kernel only an sm_120a build holds;
- a large image, at the processor's item bound: 16,384 tokens, 4096 x 4096
  pixels at 32 x 32 a merged token, under the profile's `vision.max_tokens`;
- the greedy chat completion again on an MTP load: a second start with
  `--spec-backend mtp`, the 27B's own head, whose matrices run on the route
  these cards run (its `ignis.runtime.decode_routes` line says
  `mtp_head_linear=ours`), with the profile's vision on as it is. The
  profile's DFlash2 window is DFlash2's, so the head drafts at its own default
  of 7.

```sh
ignis-server --profile auto      # its ignis.config.source line names rtx-24gb
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"model":"qwen3.8-27b","temperature":0,"enable_thinking":false,"max_tokens":64,"messages":[{"role":"user","content":"What is the capital of France? One word."}]}'
# Two solid-colour PNGs: 32 x 32 red, upscaled to the floor; 4096 x 4096 blue, the item bound.
python3 - <<'EOF'
import struct, zlib
def png(path, side, rgb):
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes(rgb) * side) * side
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
png("small.png", 32, (220, 30, 30))
png("large.png", 4096, (30, 60, 220))
EOF
for image in small large; do
  printf '{"model":"qwen3.8-27b","temperature":0,"enable_thinking":false,"max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"What colour is this image? One word."},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}]}]}' \
    "$(base64 -w0 "$image.png")" > "$image.json"
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d "@$image.json"
done
# The MTP load, once the first server has stopped: the same greedy request.
ignis-server --profile auto --spec-backend mtp   # decode_routes: mtp_head_linear=ours
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"model":"qwen3.8-27b","temperature":0,"enable_thinking":false,"max_tokens":64,"messages":[{"role":"user","content":"What is the capital of France? One word."}]}'
```

Each must be answered correctly: `Paris`, red, blue, and `Paris` on the MTP
load. 0.11.0, 0.11.1 and 0.11.2 shipped without the gate, though their ranges
touched the kernel, so the next release runs the gate whatever its own range touched,
and that gate is the first to start the 27B's MTP head: no RTX 30 or RTX 40
card was at hand when the head's route for them was written (#627), so that
start is the route's first run on such a card. It is also the first run on
such a card of 0.11.1's fix to the vendored hq-e8-2b attention, the route
those cards decode on (#726).

The release binary must also carry machine code for 8.6 and 12.0: the release
check above does that in CI, whatever list the build was given.

The gate records correctness only: the two KLD and top-1 figures, pass or fail
for each part, and the small image's patch count. It records no speed and no
description of the machine.

The user guide follows the release. `.github/workflows/docs.yml` builds the
site from the tag and publishes it once the release run has ended, and,
from 0.12.0, again whenever the release is edited. The edit's run is on the
tag, and a deployment from a run on a tag of a commit already deployed left
the guide as it was (#902), so that run builds and starts a run on `main`
that deploys the tag. 0.11.3's tag holds the earlier workflow: its edited
notes reach the guide by `gh workflow run docs.yml --ref main -f tag=v0.11.3`.
The guide's Changelog section is read from the release notes, so the notes
written with `gh release edit` after publishing are what its page for the
release shows (ADR 0066). The guide and the README mark what was merged ahead
of the release with "from" and its version ("from X.Y.Z"): the version-bump
commit of the final `X.Y.Z` removes the markings of the version it releases,
never an alpha's or a beta's (`docs/agents/user-docs.md`).

CI cannot run the GPU profile: no runner has an NVIDIA card. Correctness on
the card stays on the development machine (`docs/agents/testing.md`).
