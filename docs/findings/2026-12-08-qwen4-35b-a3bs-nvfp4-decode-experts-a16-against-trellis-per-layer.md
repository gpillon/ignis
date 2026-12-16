# Qwen4-35B-A3B's NVFP4 experts on the decode route: the A16 tensor-core kernel against the trellis kernel, per layer at one to eight rows, on the RTX 5090

- Kind: experiment
- Status: corrected
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: kernel / routed experts' decode and verify rows: `ignis_moe_nvfp4_experts_decode_mma` on the NVFP4 file's
  records against `ignis_moe_experts_decode` (selected route) on the trellis file's, layer 20, real routing
- Topic: flash-next
- Related: [GitHub #849](https://github.com/gpillon/ignis/issues/849), [GitHub #842](https://github.com/gpillon/ignis/issues/842),
  [GitHub #850](https://github.com/gpillon/ignis/issues/850),
  [the written token by stage](2026-12-07-qwen4-35b-a3bs-written-token-and-prompt-by-stage-on-the-0-11-3-beta.md),
  [NVFP4 experts against BF16](2026-12-08-qwen4-35b-a3bs-nvfp4-experts-against-bf16-on-the-reference-kernels.md)
- Superseded by: none
- Corrected by: [the kernel made faster](2026-12-16-qwen4-35b-a3bs-nvfp4-file-drafting-with-dflash2-the-prompt-as-graphs-a-solo-chunk-of-8-192-and-faster-experts.md)
- Summary: RTX 5090, Qwen4-35B-A3B layer 20, real routing: the NVFP4 A16 decode kernel reads 1.29x the trellis bytes yet takes 7-10 µs less a layer at 1-4 rows; from #974 it takes 2-6 µs less still

## Question

The 2026-12-07 finding measured the trellis experts at 0.583 ms of a 3.276 ms written token (one request, no drafting),
its Measured - Lost putting their byte floor at 43% of that. An NVFP4 record reads more bytes than a trellis one but needs no trellis decode. Before the kernel: how much
of a written token can NVFP4 experts on the decode route save or cost at most? After it: does #849's kernel
(`kernel/src/moe_nvfp4_decode.cu`) take less time a layer than the served trellis kernel at 1, 2, 4 and 8 rows, and by
how much?

## Evidence

**The whole chain first**, from the 2026-12-07 finding's routed-expert row (Measured / Lost, ms a token; the floor is
Measured - Lost at 1,792 GB/s) and the byte ratio measured below, 1.29 (NVFP4 data over trellis data of the experts real
routing selects: frequently routed experts carry the higher trellis K, so the ratio is not the layer's 1.49 over all
its experts):

| cell | trellis measured | trellis floor | NVFP4 floor | NVFP4 saves at most | NVFP4 costs at trellis's reach |
|---|--:|--:|--:|--:|--:|
| no drafting, 1 request | 0.583 | 0.248 | 0.320 | 0.263 (8.0% of 3.276) | +0.169 |
| no drafting, 4 requests | 0.352 | 0.227 | 0.293 | 0.059 (4.8% of 1.225) | +0.102 |
| MTP head, 1 request | 0.450 | 0.220 | 0.284 | 0.166 (7.4% of 2.230) | +0.131 |
| MTP head, 4 requests | 0.263 | 0.180 | 0.232 | 0.031 (3.1% of 1.014) | +0.076 |

**The kernel.** One persistent launch for every selected expert: gate/up units of 16 gate and 16 up rows, down units of
128 rows, BF16 `m16n8k16` MMAs with the weights as A (e2m1 x e4m3 exact in BF16) and the call's rows as B's columns, each
row's sums in FP32 in one fixed order scaled once by the record's weight scale, `h` in BF16, the experts meeting only in
the fixed-point accumulator. `test_moe_nvfp4_decode` holds it to fp64 (worst relative L2 3.4e-5), to #847's reference
kernel (4.8e-5) and to the eight-row call's bits for 576 rows at widths 1..8.

**The microbenchmark** (`kernel/tests/bench_moe_nvfp4_decode.cu`, at `30ae343a`): layer 20's 256 experts from each file
(`crates/artifact/examples/dump_expert_pool.rs`); routing from the converter's traces of the trellis model
(`<traces>/<domain>/experts.i16`, 7 texts); rows either consecutive positions of one text (a verify round) or one
position of each of w texts (w requests); BF16 activations from a hash; 96 calls a cell, each timed alone between CUDA
event nodes in a graph, cold after a 256 MB read that evicts the L2, warm right after itself. Three runs in a quiet
window, the card alone, under `make gpu-run CMD='bash .scratch/run-bench.sh'`, which runs

    kernel/build/tests/ignis_kernel_moe_nvfp4_decode_bench.exe --trellis <trellis-l20.pool> --nvfp4 <nvfp4-l20.pool>
        --traces <the trellis file's traces directory> --tokens 1,2,3,4,8

**Corrected 2026-12-16** by [#974's finding](2026-12-16-qwen4-35b-a3bs-nvfp4-file-drafting-with-dflash2-the-prompt-as-graphs-a-solo-chunk-of-8-192-and-faster-experts.md): the NVFP4 kernel has since been made 2 to 6 µs a layer faster
(16.4 µs at one row, 32.5 at 8 consecutive, 65.4 at 8 spread, cold); its columns below are the kernel of `30ae343a`.

Medians of the three runs (each run's medians within 2 µs of these), µs a layer:

| rows | D | MB NVFP4 / trellis | cold trellis | cold NVFP4 | difference | warm trellis | warm NVFP4 |
|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | 8.0 | 14.2 / 11.1 | 28.0 | 20.5 | -7.5 | 20.1 | 18.9 |
| 2 consecutive | 11.1 | 19.7 / 15.3 | 32.6 | 24.4 | -8.2 | 22.5 | 20.5 |
| 3 consecutive | 13.7 | 24.2 / 18.5 | 36.9 | 28.4 | -8.5 | 26.6 | 22.6 |
| 4 consecutive | 15.7 | 27.8 / 21.2 | 40.9 | 30.7 | -10.2 | 28.7 | 24.2 |
| 8 consecutive | 22.2 | 39.3 / 29.6 | 48.6 | 40.8 | -7.8 | 36.9 | 29.1 |
| 2 spread | 15.3 | 27.0 / 20.9 | 38.6 | 28.6 | -10.0 | 25.7 | 22.5 |
| 3 spread | 22.2 | 39.4 / 30.3 | 45.1 | 36.9 | -8.2 | 30.7 | 26.7 |
| 4 spread | 29.3 | 51.8 / 39.8 | 52.3 | 45.1 | -7.2 | 35.2 | 32.3 |
| 8 spread | 53.2 | 94.1 / 71.8 | 77.9 | 73.7 | -4.2 | 53.2 | 49.2 |

Each width's first call, on the real records: the NVFP4 kernel within 3e-7 to 1.4e-5 (relative L2) of an fp64
product of the records; 0.21-0.39 from the trellis kernel's output, the distance between the two quantizations.

## Finding

- Observed: the NVFP4 kernel takes less time a layer than the trellis kernel at every width and both kinds of rows,
  7-10 µs at 1-4 rows and 4.2 µs at 8 spread rows, while reading 1.28-1.33x the bytes.
- Observed: the bench's own cost is in both columns. Its trellis kernel at one row reads 20.1 µs warm, where the
  2026-12-07 finding's back-to-back graph (a synthetic pool, fewer bytes a call) read 15.5 µs from L2 and 19.2 µs from
  DRAM, against 28.0 µs cold here.
- Inferred: each call carries a constant of the bench's, the event nodes and, cold, the start after the eviction
  (instructions, slot table, routing and counters from DRAM): about 4.5 µs, up to about 9 µs cold. The differences
  carry no such constant; the ratios do (0.72-0.95 here).
- Inferred: without that constant, the NVFP4 kernel reads one row's 14.2 MB at about 50-69% of 1,792 GB/s and 8 spread
  rows' 94.1 MB at about 76-81%, against the trellis kernel's about 26-33% and 55-58%. At one row it is bound by latency
  rather than bytes (warm 18.9 against cold 20.5 µs); at 8 spread rows by bytes (49.2 against 73.7).
- Inferred, for the served token: kept at the bench's ratio, raw or without up to 9 µs, the NVFP4 experts would take
  0.583 ms down to about 0.35-0.43 ms a token at one request (0.15-0.23 ms saved, 5-7%), under the 0.263 ms bound; at
  four requests about 0.05 ms; under the MTP head 0.11-0.14 ms at one request (4 consecutive rows, D 15.7 against the
  round's 15.8) and about 0.03 ms at four.

## Implications

- A16 writes faster than trellis: #842's "if NVFP4 writes slower, try 8-bit activations" does not apply, and A16, the
  better KLD (0.847x trellis on the reference kernels), stays the design.
- The MTP head's trellis experts (its table stays trellis) cost about 7-8 µs more a draft step than NVFP4 A16 would at
  layer 20's sizes: a few hundredths of a millisecond in a 4.8 ms round, under 1% of a written token.
- The remaining gap to the floor is largest at one row: about 3.5-8 µs of latency a layer, 0.14-0.32 ms a token.

## Limits and unknowns

- One layer, 20; its NVFP4 records and its routing stand in for the 40. The routing is the trellis model's; the NVFP4
  model routes a little differently.
- The served comparison (#811's `ignis-bench qwen4-compare`, 1 and 4 requests, drafting off and MTP) is #850's, on the
  final build; the whole-chain cells above are bounds and an extrapolation, not served numbers.
- Another session's builds may have run on the host during the window; the timing is on the GPU's clock and the three
  runs agree within 2 µs.

## Follow-ups

- [GitHub #850](https://github.com/gpillon/ignis/issues/850): the served writing comparison, the near-tie suite with
  drafting on and the writing-route KLD on this kernel.
