# Qwen4-35B-A3B's dense FP8 GEMVs at one to eight rows as programmatic dependents, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: kernel / FP8 row-scale linear: the sized paired GEMV of a decode or verify call of 1 to 8 rows
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/874, https://github.com/gpillon/ignis/issues/866,
  https://github.com/gpillon/ignis/issues/819, https://github.com/gpillon/ignis/issues/821,
  [the dense FP8 matrices in decode](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-in-decode.md)
- Superseded by: none
- Summary: RTX 5090: the sized FP8 GEMV as a programmatic dependent on at least 170 CTAs takes 3.0-3.9% off Qwen4-35B-A3B's dense decode GEMV chains at 1-8 rows, same bits; the QSA half moves under 0.5 us; two other levers lose

## Question

A Qwen4-35B-A3B or Flash-Next call of 1 to 8 rows runs its dense FP8 projections (the QSA layer's q|k|v and o_proj,
the indexer's projection, the shared expert's gate|up and down, the head) on the paired GEMV sized to its columns
(`fp8_gemv_paired_sized_kernel`, `kernel/src/fp8_linear.cu`, #819). Each launch waited for the launch before it to
finish before it loaded a byte, and the 640-row indexer projection and the 512- or 640-row shared gate|up ran on 160 or
128 CTAs of two warps, fewer than the card's 170 SMs. What do these take off, with the same bits: the weights' first
batch loaded before a programmatic wait (`kernel/src/pdl_launch.cuh`), the activations after it; a grid of one warp a
CTA where two would leave SMs idle; and, tried beside them, the indexer's projection moved ahead of q|k|v on the
layer's stream in the QSA half, and the GDN chain's out projection loading all 8 of its chunks before its wait?

## Evidence

- Build: `faa61ebe` (the GEMV as a dependent and its grid; `ignis_fp8_linear_set_dependent` gives the plain launch
  back to a test or a bench) against `f3dd0698` (`866-integration`), each bench built from its tree; the two other
  levers measured from the working tree before they were dropped (not committed). RTX 5090, 170 SMs, under the GPU
  lock on 2026-12-07, other agents compiling on the host; raw logs in `.scratch/874/gpu` and `.scratch/874/gpu2` of
  the ticket's worktree.
- Bits: `ignis_kernel_fp8_linear_test` and `_qwen4_test` (arm `dependent`): the indexer's projection, q|k|v, GDN's
  four projections, o_proj, and gate|up then down (down reading gate|up's output), 1..8 tokens, behind a producer that
  releases its dependent at entry and writes x 100 us later over the poison the stream wrote first, as a dependent and
  plainly, eagerly and from a graph: the one-row form's bytes, every case. A test kernel launched as the producer's
  dependent reads the poison from the graph (the window is open there) and the producer's words eagerly (the card
  started no dependent early outside a graph, as `test_flash_next_gdn`'s probe also prints). The QSA half test, both
  geometries: the reference's GEMVs plain, the half's routes' as dependents, eager and graph: every output, selection,
  recorded key and store word equal. The layers bench's GDN, QSA BF16 and QSA hq-e8-2b digests equal across the builds
  on both models.
- The 27B: `nvcc -ptx` of `fp8_linear.cu` at `compute_120a` and `compute_86`, before and after: 14 of 46 entries
  identical, the 32 that differ all instantiations of the sized kernel, which no 27B call reaches (its 5120 columns
  take no sized kernel).
- Tool 1, `ignis_kernel_fp8_decode_bench <model> <rows> 30 [plain]` (`kernel/tests/bench_fp8_decode.cu`): each kind's
  calls, one weight a layer, back to back in one graph; the round's microseconds, the lower of two passes (the passes
  agree within 1% but for one plain-form cell). Old build, then this build as a dependent, then plainly:

| model, rows | q\|k\|v | o_proj | indexer | gate\|up | down | head | all eight kinds |
|---|--:|--:|--:|--:|--:|--:|--:|
| Qwen4, 1 | 130.0 / 127.6 | 70.2 / 66.0 | 30.7 / 26.3 | 143.8 / 131.6 | 90.8 / 75.9 | 300.1 / 301.2 | 1499.4 / 1440.8 (-3.9%) / 1480.2 |
| Qwen4, 3 | 145.3 / 142.4 | 77.0 / 74.0 | 33.6 / 30.2 | 164.9 / 151.2 | 96.0 / 84.4 | 306.1 / 306.9 | 1603.6 / 1556.1 (-3.0%) / 1600.4 |
| Qwen4, 8 | 172.7 / 171.1 | 102.1 / 96.9 | 46.1 / 44.4 | 224.8 / 217.3 | 123.4 / 98.8 | 321.7 / 320.2 | 1921.3 / 1855.5 (-3.4%) / 1903.8 |
| Flash-Next, 1 | 270.4 / 262.2 | 143.9 / 144.0 | 41.3 / 37.1 | 216.3 / 201.0 | 127.9 / 111.8 | 377.9 / 378.8 | 2580.1 / 2521.9 (-2.3%) / 2569.5 |
| Flash-Next, 3 | 295.3 / 291.5 | 151.2 / 150.7 | 49.8 / 45.8 | 257.5 / 237.4 | 153.8 / 133.6 | 381.4 / 382.5 | 2797.7 / 2772.7 (-0.9%) / 2810.0 |
| Flash-Next, 8 | 339.8 / 335.4 | 204.8 / 204.0 | 65.7 / 62.2 | 331.3 / 317.2 | 207.3 / 179.6 | 397.9 / 399.2 | 3332.3 / 3296.6 (-1.1%) / 3355.7 |

  The "all" column holds the bench's GDN in- and out-projection lines too, which a decode call takes on the GDN chain's
  own kernels instead (`gdn_decode.cu`); among them Flash-Next's in-projection at 3 rows is 2.3% slower on both new
  forms (1053.0 to 1076.9 and 1085.6 us), the one cell of the table that lost. Flash-Next's o_proj (6144 columns) stays
  on the 27B's 12-chunk kernel, unchanged.
- Tool 2, `ignis_kernel_flash_next_layers_bench <model> 50` (`kernel/tests/bench_flash_next_layers.cu`): the QSA half
  (`qsa::run_decode`, the program's route) as a graph of 12 calls at 4,096 and 65,536 tokens a lane, its GEMVs plain
  and as dependents alternated five times a run; the median of four runs (Qwen4) and two (Flash-Next), us a call:

| model | 4K, 1 lane | 4K, 3 lanes | 64K, 1 lane | 64K, 3 lanes |
|---|--:|--:|--:|--:|
| Qwen4, plain / dependent | 51.20 / 50.95 | 64.26 / 63.86 | 66.73 / 66.33 | 81.50 / 81.56 |
| Flash-Next, plain / dependent | 65.16 / 65.55 | 80.96 / 80.78 | 80.20 / 80.33 | 98.47 / 98.59 |

- The levers dropped, same tools, same runs. The indexer's projection ahead of q|k|v (q|k|v its dependent), against
  the program's route with dependent GEMVs: Qwen4 51.30 / 65.30 / 66.88 / 82.87 us in the table's order (+0.35 to
  +1.44 us), Flash-Next 66.31 / 82.33 / 81.09 / 100.16 (+0.76 to +1.57); with plain GEMVs within 0.5 us of the
  program's route either way. The GDN out projection's 8 chunks all loaded before its wait (Qwen4): the GDN layer's
  decode 26.82-27.47 us at 1 lane against the old build's 26.28-26.99, 30.40-31.68 at 3 lanes against 29.88-30.99,
  four alternated runs each.

## Finding

- Observed: as a dependent the sized GEMV takes 3.0-3.9% off Qwen4-35B-A3B's chains of dense decode GEMVs at 1, 3
  and 8 rows and 0.9-2.3% off Flash-Next's, most of it on the smaller matrices (shared down 12-20%, the indexer 4-14%,
  gate|up 3-9%, o_proj 4-6%), 1-3% on q|k|v, nothing on the head. The grid alone (launched plainly) takes 1.3% at 1
  row on Qwen4, under 1% at 3 and 8. The bytes are the one-row form's in every case tested.
- Observed: inside the QSA half, where the launch before each GEMV is another kind of kernel, the dependent form moves
  the half by 0.4 us or less either way, on both models, at 4K and 64K tokens.
- Inferred: the chains' gain is the next GEMV's weights streaming while the one before drains; behind the half's
  short kernels there is little such tail to hide. The served gain should then be far smaller than the chains' 3%,
  coming mostly from the shared expert's two GEMVs, which run beside the routed experts on the side branch.
- Observed: neither dropped lever pays. Alone on the layer's stream the indexer's projection does not shorten the
  half, which suggests the indexer branch did not hold the half's critical path at these contexts with zeroed pages.

## Implications

The change stays on for Qwen4-35B-A3B and Flash-Next, the same kernel at their hidden widths, with their bits. The 27B
does not reach it. Served: measured by the coordinator's pair (#811's command), not here. A GEMV gains more where the
launch before it releases its dependents early: the hyper-connection's up kernel before the indexer's projection and
q|k|v (#873), the sparse attention's combine before o_proj (#875).

## Limits and unknowns

- Microbenchmarks only: same-kind chains overstate what a GEMV gains behind other kernels; the half ran on zeroed
  pages and keys. No served timing here.
- Eagerly the card started no programmatic dependent early on this Windows host, so the eager rows of the bits test
  hold the bytes but not the overlap; the graph rows hold both.
- Host-timed medians: the layers bench's own per-layer decode lines swing by up to 25% between runs, which is why the
  half's forms alternate inside one run.

## Follow-ups

- #873 (the hyper-connection's up kernel) and #875 (the combine before o_proj): early releases there are where the
  dependent GEMV has a tail to hide.
