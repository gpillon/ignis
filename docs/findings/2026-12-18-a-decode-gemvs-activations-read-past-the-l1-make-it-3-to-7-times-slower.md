# A decode GEMV's activations read past the L1 (`__ldcg`) make it 3 to 7 times slower: after a programmatic wait they are read with plain loads through a pointer that is not `__restrict__`

- Kind: experiment
- Status: current
- Observed: 2026-12-18
- Last verified: 2026-12-18
- Scope: kernel / what a programmatic dependent reads after its wait (`fp8_linear.cu`, `f6_linear.cu`,
  `fp8_gemv_rows.cuh`, `f6_rows.cuh`, `flash_next/shared_fp8.cu`, `moe_nvfp4_decode.cu`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/985
- Superseded by: none
- Summary: After griddepcontrol.wait, activations through a const __restrict__ pointer compile to non-coherent loads; plain loads through a plain pointer cost nothing, __ldcg made a round's dense GEMVs 3 to 7 times slower

## Question

A kernel launched as a programmatic dependent reads what the launch before it writes only after
`griddepcontrol.wait`. Two decode kernels read their activations there with loads ptxas is free to move above the
wait. Which load is both safe and free?

## Evidence

Compiled for sm_120a (`cuobjdump -sass`, the instruction after `ACQBULK`, the wait):

| How `x` is read | Compiles to | ptxas may move it above the wait |
|---|---|---|
| dereference through `const T *__restrict__ x`, or `__ldg` | `LDG.E.128.CONSTANT` | yes |
| dereference through `const T *x` | `LDG.E.128` | no |
| `__ldcg` | `LDG.E.128.STRONG.GPU` | no |

`fp8_gemv_paired_sized_kernel` and `f6_gemv_kernel` took `x` as `const __nv_bfloat16 *__restrict__` and dereferenced
it: 2,496 and 2,448 loads after the wait across their instantiations, every one `.CONSTANT`. `quantize_rows`
(`shared_fp8.cu`) read the shared expert's intermediate the same way. In the compiled code at hand each of these loads
sat below the wait. After the change the minimal GPU profile passes, its 118 kernel tests among them the bit-for-bit
ones of these kernels.

`ignis_kernel_fp8_decode_bench`, RTX 5090, 300 replays, the dense FP8 calls of one decode round, each call the
programmatic dependent of the one before, median of three passes, us. Two sessions, each with `main`'s kernels beside
the change's:

| Round's dense calls | `main` | `__ldcg` | `main` | plain pointer |
|---|--:|--:|--:|--:|
| Qwen4-35B-A3B, 1 row | 1324 | 4775 | 1325 | 1324 |
| Qwen4-35B-A3B, 8 rows | 1640 | 11109 | 1636 | 1637 |
| Qwen4-35B-A3B, six-bit, 1 row | 1195 | 4810 | 1199 | 1198 |
| Qwen4-35B-A3B, six-bit, 8 rows | 1833 | 11866 | 1834 | 1836 |
| Flash-Next, 1 row | 2441 | 7598 | 2443 | 2443 |
| Flash-Next, 8 rows | 3013 | 15158 | 3016 | 3015 |

With `__ldcg` a served round followed: Qwen4-35B-A3B's trellis file with speculation off took 7.83 ms at one lane
where it takes 3.78, and 10.66 at four where it takes 5.78. With the plain pointer, over 46 kinds of round
(`qwen4_dflash2_round_costs --shaped`, speculation off and DFlash2 at one to four lanes), two passes against three of
`main`: the trellis file +0.0% and +1.9% on average (the second pass had nine rounds more than 3% up, the first two),
the NVFP4 file +0.1% and +0.4%.

An audit of every kernel of ours that waits on the launch before it (source, then the compiled code) found no other
read of a launch's output through a non-coherent load. `nvfp4_decode_kernel` reads `x` before its wait by design:
every launch that precedes it in the leaf releases it only once `x`'s writer is done (the router's logits launch
releases past its own wait, a plain launch at its end).

## Finding

- Every warp of a GEMV reads the call's whole `x`, so the L1 serves all but the first read on each SM. `__ldcg`
  goes past the L1 on every read: 3.1 to 6.8 times the time. It is the right load for what a thread reads once
  (`quantize_rows`, the mixes' partials, a selection's ids).
- A plain load through a pointer that is neither `__restrict__` nor proven read-only stays below the wait and is
  served by the L1: the same time as before to within 0.1% on the kernel bench.
- The rule for a dependent's activations is therefore: after the wait, through a plain pointer where the kernel reads
  them many times, with `__ldcg` where it reads them once.

## Implications

- `fp8_gemv_paired_sized_kernel` and `f6_gemv_kernel` take `x` as a plain pointer; `quantize_rows` and
  `nvfp4_decode_kernel`'s `load_x` read with `__ldcg`.
- `kernel/tests/check_dependent_loads.py`, a kernel test, reads the compiled code of the four kernels: no `.CONSTANT`
  load where they read a launch's output. A new dependent kernel is added to it.

## Limits and unknowns

- sm_120a only: the other architectures' compiled code was not read.
- The vendored kernels and the ops that instantiate them were not audited, and one of them has the pattern:
  `nvfp4_gemv_kernel` reads a `const ... *__restrict__ x` after its wait.
- Flash-Next was timed on the kernel bench alone, not served. `nvfp4_decode_kernel` was timed through the tool's own
  load of the NVFP4 file, whose rounds are not the served ones.
- That a plain load stays below the wait is read in one architecture's compiled code and follows from the wait's
  memory clobber; no document of the compiler states it.
- Through the public entry `ignis_moe_nvfp4_experts_decode_mma`, a caller that launches it after a kernel releasing
  its dependents before its own wait could have `x` read early; no path in the leaf does.
- No wrong output was ever observed from the loads corrected here.

## Follow-ups

- The vendored kernels and the other architectures: https://github.com/gpillon/ignis/issues/989.
