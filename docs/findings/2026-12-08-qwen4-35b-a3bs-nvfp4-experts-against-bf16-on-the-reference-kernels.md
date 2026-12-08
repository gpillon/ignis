# Qwen4-35B-A3B's NVFP4 experts against BF16 on the reference kernels: the writing route reads 0.85x the trellis file's KLD, the prompt route, whose expert activations are 4-bit, 1.13x

- Kind: experiment
- Status: current
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: Flash-Next program on Qwen4-35B-A3B, the file whose routed experts are NVFP4 (`qwen4_35b_a3b_nvfp4.ignis`,
  GitHub #845) on #847's reference expert kernels, KL divergence and top-1 agreement against the BF16 reference over
  the test2048 and long8192 sets, the prompt route and the writing route on hq-e8-2b; the RTX 5090
- Topic: flash-next
- Related: [GitHub #847](https://github.com/gpillon/ignis/issues/847), [GitHub #842](https://github.com/gpillon/ignis/issues/842),
  [GitHub #850](https://github.com/gpillon/ignis/issues/850),
  [the quality baseline of the 0.11.3 beta](2026-12-07-qwen4-35b-a3bs-quality-baseline-of-the-writing-route-on-the-0-11-3-beta.md),
  [#891's prompt reads](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B, hq-e8-2b, 197,440 positions: NVFP4 experts on the reference kernels, writing route 0.053925 (trellis 0.063671, 0.847x), prompt route with 4-bit expert activations 0.071957 (trellis 0.063446, 1.134x)

## Question

Qwen4-35B-A3B's file whose routed experts are NVFP4, as the published NVFP4 checkpoint stores them, runs its experts
on #847's reference kernels: a prompt chunk's rows multiply them with their activations quantized to FP4 by each
layer's static scale from the checkpoint (W4A4), a decode or verify row with its activations in BF16 (A16). How far is
each route from BF16, against the trellis file's figures on the same sets?

## Evidence

**Build and cells.** Branch `842-847b` (#847's reference kernels and the load that names each layer's activation
scales to the leaf, on 842-integration with #891), the file `qwen4_35b_a3b_nvfp4.ignis`, every expert in VRAM (an
expert cache of 17 GiB, above its 18,124,636,160 bytes), the `qwen4_kld` example (`crates/server/examples/qwen4_kld.rs`)
on the sets test2048 (131,912 positions over eleven domains) and long8192 (65,528 over two), against the BF16 model's
logits per position. Two cells, both on hq-e8-2b KV:

| Cell | Route | Command |
|---|---|---|
| prompt | prompt chunks of 2,048, expert activations FP4 | `qwen4_kld --route prompt --kv hq-e8-2b --artifact <file> --expert-cache-gib 17` |
| writing | decode at 4 lanes, expert activations BF16 | `qwen4_kld --route decode --lanes 4 --kv hq-e8-2b --artifact <file> --expert-cache-gib 17` |

The trellis columns are the trellis file's on the same sets and KV format: the prompt route after #891
([its finding](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md)), the writing route the
beta's baseline, which #891 left as it was
([the baseline](2026-12-07-qwen4-35b-a3bs-quality-baseline-of-the-writing-route-on-the-0-11-3-beta.md)). The load
took 29.8 s (prompt) and 20.0 s (writing). The prompt route's agreement with BF16's own greedy text (G1) reads 0.9216,
against the trellis file's 0.9804 on the beta.

**Per domain** (KL in nats, top-1 in percent):

| Set, domain | Positions | Prompt NVFP4 | Prompt trellis | Writing NVFP4 | Writing trellis |
|---|---:|---|---|---|---|
| test2048 chat | 4,094 | 0.029709, 94.92 | 0.023758, 95.36 | 0.023400, 95.34 | 0.023154, 95.36 |
| test2048 code | 8,188 | 0.056732, 91.29 | 0.041052, 92.71 | 0.042638, 92.38 | 0.041807, 92.62 |
| test2048 de | 8,188 | 0.123003, 86.46 | 0.160511, 84.26 | 0.080448, 88.72 | 0.164455, 84.18 |
| test2048 en | 8,188 | 0.095802, 86.20 | 0.074406, 88.08 | 0.067136, 88.25 | 0.075784, 88.45 |
| test2048 it | 8,188 | 0.107455, 86.72 | 0.068381, 89.39 | 0.067395, 89.35 | 0.068733, 89.73 |
| test2048 ja | 8,188 | 0.116591, 84.89 | 0.205730, 79.08 | 0.080938, 87.16 | 0.205747, 79.10 |
| test2048 math | 8,188 | 0.106455, 91.81 | 0.071159, 93.00 | 0.077218, 93.04 | 0.071520, 93.20 |
| test2048 mmlu | 58,220 | 0.052102, 92.14 | 0.042500, 93.03 | 0.038429, 93.28 | 0.042755, 92.93 |
| test2048 prose | 4,094 | 0.081806, 85.69 | 0.062304, 87.54 | 0.060765, 87.89 | 0.060912, 87.54 |
| test2048 py | 8,188 | 0.059137, 96.14 | 0.039368, 96.78 | 0.045239, 96.78 | 0.039210, 96.73 |
| test2048 zh | 8,188 | 0.095224, 83.49 | 0.070955, 85.88 | 0.067138, 86.11 | 0.071363, 85.64 |
| test2048 pooled | 131,912 | 0.073655, 90.16 | 0.066838, 90.75 | 0.052356, 91.66 | 0.067326, 90.74 |
| long8192 code | 32,764 | 0.063733, 90.36 | 0.049898, 91.32 | 0.052739, 91.62 | 0.050352, 91.50 |
| long8192 prose | 32,764 | 0.073346, 88.25 | 0.063339, 89.41 | 0.061425, 89.35 | 0.062271, 89.29 |
| long8192 pooled | 65,528 | 0.068539, 89.31 | 0.056618, 90.37 | 0.057082, 90.49 | 0.056312, 90.40 |
| **all positions** | 197,440 | **0.071957, 89.87** | **0.063446, 90.63** | **0.053925, 91.27** | **0.063671, 90.63** |

Raw output: `.scratch/kld.log` in the branch's worktree (not kept in the repository).

**Reproduce.** On the build above, `842-847b`: from #849 on the format runs on its MMA kernels, which these commands
then measure instead (#850). The file's directory is `IGNIS_QWEN4_NVFP4_DIR` in `local.mk`, the references are in
`IGNIS_QWEN4_DIR`'s; `make gpu-run` hands `CMD` to sh as written, so the variable `make` exports names the file:

```text
cargo build -p ignis-server --features cuda --example qwen4_kld
make gpu-run CMD='target/x86_64-pc-windows-msvc/debug/examples/qwen4_kld.exe --route prompt --kv hq-e8-2b --artifact "$IGNIS_QWEN4_NVFP4_DIR/qwen4_35b_a3b_nvfp4.ignis" --expert-cache-gib 17'
make gpu-run CMD='target/x86_64-pc-windows-msvc/debug/examples/qwen4_kld.exe --route decode --lanes 4 --kv hq-e8-2b --artifact "$IGNIS_QWEN4_NVFP4_DIR/qwen4_35b_a3b_nvfp4.ignis" --expert-cache-gib 17'
```

## Finding

1. **The writing route reads 0.847x the trellis file's KLD** (0.053925 against 0.063671, top-1 +0.64 points). The gain
   is on the 2,048-token set (0.052356 against 0.067326), most of it German and Japanese, which the trellis file's
   3-bit experts served worst (0.080 against 0.164 and 0.081 against 0.206); the long set reads the trellis file's
   (0.057082 against 0.056312), and no domain of either set is more than 0.0061 nats worse than trellis's (the
   2,048-token Python, 0.0060).
2. **The prompt route reads 1.134x the trellis file's** (0.071957 against 0.063446, top-1 -0.76 points), and 1.334x the
   same file's writing route. Only German and Japanese beat trellis there; every other domain is worse, Italian by
   1.57x, the long code set by 1.28x. Inferred: the trellis file's two routes read within 0.0003 nats of each other,
   so the NVFP4 file's gap between them is consistent with the prompt route's FP4 activations, quantized by the
   checkpoint's static per-layer scales.

## Implications

These figures are what #850 holds the fast kernels to: a faster kernel of the same arithmetic reads them within its
own summation order.

## Limits and unknowns

- These are the reference kernels' figures, on FP32 CUDA cores, not the served kernels'.
- No cell ran the prompt route with BF16 expert activations, so the prompt route's gap is not isolated to its FP4
  activations.

## Follow-ups

- [GitHub #850](https://github.com/gpillon/ignis/issues/850): the final quality figures, run once on the final
  kernels.
