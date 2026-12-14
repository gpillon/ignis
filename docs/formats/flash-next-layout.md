# Flash-Next artifact: the converter's output contract

GitHub: #299 (spec 01). Owner of this document: the converter (`tools/flash-next-converter/`).
Readers: the Rust packer and reader (`crates/artifact`), the MoE kernels (spec 02),
residency (spec 03), the forward and its gates (spec 04). A spec named by its number here
is the Flash-Next spec of that number: GitHub #299 to #304 for specs 01 to 06, #307 for spec 07. Why the format is what
it is: ADR 0044 (the trellis experts) and ADR 0002 (the `.ninfer` container). Three more
converters write by it: the 16 GB 27B's (`tools/27b-16gb-converter/`) §2's work tree and §3's
records, the image model's (`tools/image-converter/`) §2's work tree and §6's encodings, and the
27B NVFP4 converter (#468) §2's completion protocol, under its own contract
(`27b-nvfp4-work-tree.md`).

This is the byte-level contract between the Python converter, which writes **work
files**, and everything that reads them: the Rust packer that assembles the `.ninfer`
v2 container, the kernels that decode expert projections, and the harnesses that
replay the stored references and routing traces. Spec 01 says *what* is stored; this
document says *how*. Changing anything here means a re-conversion.

All integers and floats are **little-endian**. "fp16" is IEEE binary16, "bf16" is
bfloat16, "fp32" is IEEE binary32. Shapes are row-major, outermost first.

## 1. The output tree

```
F:/ai/models/Qwen3.8-Flash-Next-ignis/
  work/                         converter output, consumed (and deleted) by the packer
    converter.json              run record: everything the sidecar needs from the converter (§9)
    frontend/                   tokenizer and config resources (§8)
    global/                     non-layer tensors (§6)
    ngram/                      n-gram table shards, hash buffers, hot rows (§7)
    layers/L00 .. layers/L47/   one directory per decoder layer (§3-§6)
    state/                      resume bookkeeping, run.json (never read by the packer)
  qwen3_8_flash_next_trellis_a25-v2.ninfer                  the container (the packer's)
  qwen3_8_flash_next_trellis_a25-v2.ninfer.conversion.json  its sidecar (§9)
  references/                   stored references, the G1 fixture, kernel references (§10, §11)
  traces/                       routing traces per domain (§12)
  report.txt                    the plain end-of-run report
  convert.log                   one progress line per layer
  qwen3_8_flash_next_mtp_3p0-v2.ninfer (+ .conversion.json), work-mtp/   the MTP companion (§13)
  qwen3_8_flash_next_vision-v2.ninfer (+ .conversion.json, .sha256)    the vision companion (§14)
```

- The container's identity is `model_id` `qwen3.8-flash-next`, `weights_id`
  `trellis-a25-fp8rows-q4g32-de4b8e4`: it cannot be mistaken for a 27B artifact.
- `references/` and `traces/` are not container objects: they are kept as files beside
  the artifact (about 1.2 GB).
- **A work tree belongs to one configuration.** `work/state/run.json` records the
  revision, the corpus manifest, the canary sequences, `--layers`, `--table-shards`,
  `--budget`, the hot-row sample and the long windows; the converter refuses to continue
  a tree made with any other value. A dry run therefore goes to its own directory.

## 2. Completion protocol

- A directory under `work/` is **complete** only when it contains a file named
  `DONE`. `DONE` is written last, by writing `DONE.tmp`, flushing it and renaming it,
  after every other file of the directory was flushed to disk. Its content is a JSON
  object, `{"files": {"<name>": {"bytes": n, "sha256": "..."}}}`, listing every other file
  of the directory (not its subdirectories).
- A directory without `DONE`, or whose files no longer match it, is garbage: the
  converter checks every `DONE` on resume and redoes such a directory, and the packer
  refuses it.
- `work/layers/LNN/` is complete when the layer is converted. `work/frontend/` and
  `work/global/` are complete before layer 0 starts. `work/ngram/table/` (the 128 shards)
  and then `work/ngram/` (the small files) are complete during layer 0 or 1.
  `work/converter.json` is written last of all, after the end-of-run measurements;
  `"status": "complete"` means a full conversion (`"dry-run"` otherwise).
- The packer reads only `experts.bin`, `experts.idx`, `tensors.json` and the files
  `tensors.json` lists, the `ngram/` files of §7 and `frontend/`. Everything else in a
  layer directory (`layer.json`, `route_*.npy`, `moe_block/`) is the converter's own
  record, read by its end-of-run steps. The packer deletes nothing before
  `converter.json` exists, and a unit's files only after they are durably appended.

## 3. Expert projections: the trellis record

Each routed expert has two **expert projections**:

| projection | code | weight as exllamav3 takes it `(in, out)` | HF tensor |
|---|---|---|---|
| fused gate/up | `gu` (0) | `(2560, 1280)` | `mlp.experts.gate_up_proj[e].T`; output columns `[0, 640)` are **gate**, `[640, 1280)` are **up** (HF `chunk(2, dim=-1)`) |
| down | `dn` (1) | `(640, 2560)` | `mlp.experts.down_proj[e].T` |

Each projection is encoded by `exllamav3==1.5.3`'s `quantize_exl3_batch` with the
**mul1** codebook (`mul1: True`, no `mcg`), `apply_out_scales: True`, at one bit
width **K ∈ {2, 2.5, 3, 4}**, quantized as one matrix (gate/up: one K, one `suh`, one
`svh`). Its record is the quantizer's output tensors, unchanged, laid out as:

| bytes | content | type, shape |
|---|---|---|
| `[0, T)` | `trellis` | int16 `(in/16, out/16, 16·K)`, row-major: tile `(tk, tn)` starts at word `(tk·(out/16) + tn)·16K` |
| `[T, T + 2·in)` | `suh` (input channel scales) | fp16 `(in,)` |
| `[T + 2·in, T + 2·in + 2·out)` | `svh` (output channel scales) | fp16 `(out,)` |
| up to the next multiple of 4096 | zero padding | |

with `T = in · out · K / 8` bytes. Every section starts 16-byte aligned. The record's
size is a pure function of (projection, K): there are **eight K classes**.

| class | K | `k2` | trellis bytes | data bytes | **record bytes** | stored b/w incl. padding |
|---|---|---|---|---|---|---|
| gu-2 | 2 | 4 | 819,200 | 826,880 | **827,392** | 2.0200 |
| gu-2.5 | 2.5 | 5 | 1,024,000 | 1,031,680 | **1,032,192** | 2.5200 |
| gu-3 | 3 | 6 | 1,228,800 | 1,236,480 | **1,236,992** | 3.0200 |
| gu-4 | 4 | 8 | 1,638,400 | 1,646,080 | **1,646,592** | 4.0200 |
| dn-2 | 2 | 4 | 409,600 | 416,000 | **417,792** | 2.0400 |
| dn-2.5 | 2.5 | 5 | 512,000 | 518,400 | **520,192** | 2.5400 |
| dn-3 | 3 | 6 | 614,400 | 620,800 | **622,592** | 3.0400 |
| dn-4 | 4 | 8 | 819,200 | 825,600 | **827,392** | 4.0400 |

- **K is never a float in a file.** It is `k2 = 2·K` (4, 5, 6, 8) in the work files and
  the format code in the container (§4).
- **Half step (K = 2.5).** exllamav3's fractional encoding (`frac_k`): alternating
  2- and 3-bit trellis steps, step mask `0xAAAA` (period 16), packed by
  `ext.pack_trellis_frac`; 40 int16 words per 256-weight tile. Integer K packs with
  `ext.pack_trellis`; 16·K words per tile.
- **The codebook is not stored per record.** exllamav3 emits a constant `mul1` tensor
  (`0x83DCD12D` as int32) only as a flag; every record of this artifact is mul1, so
  the flag is implied by the format code. There is no `mcg` tensor.
- **`suh`/`svh` are real fp16 scales**, not sign vectors: exllamav3's
  `refit_scales` polishes them after quantization. There is no packed `su`/`sv`.
- **Tile content** (the order of a tile's 256 weights inside the trellis) is
  exllamav3's own: see `exllamav3/modules/quant/exl3_lib/quantize.py`,
  `tensor_core_perm` (lines 22-50), and the extension's `reconstruct`; the clean-room
  decoder `kernel/tests/fixtures/flash_next/record.py` (`decode_inner`) pins it.
- **Decode (the oracle).** The weight a record stands for is exactly what this
  produces (it is the converter's `decode`, used for the quantized reference and the
  self-checks):

  ```python
  from exllamav3.ext import exllamav3_ext as ext
  from exllamav3.modules.quant.exl3_lib import quantize as xq
  w = torch.empty((in_, out), dtype=torch.half, device="cuda")
  ext.reconstruct(w, trellis, K, False, True)        # mcg=False, mul1=True; K a float for 2.5
  w = xq.preapply_had_l(w.float(), 128)              # H128/sqrt(128) on each 128-row block
  w *= suh.float()[:, None]
  w = xq.preapply_had_r(w, 128)                      # H128/sqrt(128) on each 128-column block
  w *= svh.float()[None, :]
  W_hf = w.T.to(torch.bfloat16)                      # (out, in), what the quantized reference runs
  ```

  `H128` is `exllamav3.util.hadamard.get_hadamard(128)`. Equivalently, for an input
  row `x` (length `in`): `y = had128(x ∘ suh) · W_rot`, then `y = had128(y) ∘ svh`,
  with `had128` the per-128-block multiplication by `H128/√128` and `W_rot` the
  reconstructed `(in, out)` fp16 matrix. How a kernel fuses this is its own business;
  the bytes are fixed.
- **Bit compatibility.** A record's `trellis`, `suh` and `svh` bytes are exactly the
  tensors `quantize_exl3_batch` returned; `LinearEXL3(trellis=..., suh=..., svh=...,
  mul1=...)` accepts them unchanged.

## 4. Per-layer expert file and index; the container's expert objects

`work/layers/LNN/experts.bin` is the concatenation of the layer's 1024 records in the
order **expert id 0..511, and for each expert `gu` before `dn`**. Every record is a
multiple of 4096 bytes, so every record starts 4096-aligned relative to the file start.

`work/layers/LNN/experts.idx` is the index, 1024 entries of 16 bytes, in the same order:

| offset | type | field |
|---|---|---|
| 0 | u16 | expert id |
| 2 | u8 | projection (0 = `gu`, 1 = `dn`) |
| 3 | u8 | `k2` (4, 5, 6 or 8) |
| 4 | u32 | record bytes (from the class table) |
| 8 | u64 | record offset in `experts.bin` |

Readers check: entries in order, offsets contiguous from 0, sizes equal to the class
table, file size equal to the sum.

**In the container** each expert projection is one tensor object:
- name `layers.{L}.mlp.experts.{E}.gate_up_proj` / `layers.{L}.mlp.experts.{E}.down_proj`;
- format `TRELLIS_MUL1_K2`, `TRELLIS_MUL1_K2P5`, `TRELLIS_MUL1_K3` or `TRELLIS_MUL1_K4`
  (from `k2` 4, 5, 6, 8); layout `trellis-tile16-v1`, 4096-byte alignment;
- shape `[out, in]` (`gu` `[1280, 2560]`, `dn` `[2560, 640]`), stored bytes = the record
  bytes of the class table, padding included;
- within a layer, the `tensors.json` objects come first, then the 1024 records in index
  order, so a layer's experts are one contiguous range. `experts.idx` is not stored: the
  per-layer index is rebuilt from the directory.

## 5. Rate accounting

Acceptance 2's rate is computed as in run 8:

- a projection costs `K + 16·(in + out)/(in·out)` bits per weight: the trellis at
  exactly K, plus the fp16 `suh`/`svh`. The scale overhead is **0.01875** b/w for `gu`
  and **0.03125** for `dn`;
- the layer's rate per projection kind is the mean over its 512 experts; the allocation
  keeps it **≤ `--budget`** (2.50; the fallback re-conversion uses 3.0) separately for
  `gu` and for `dn` (run 8: 2.4992 / 2.5000);
- the **4 KiB padding is not in the rate**. The stored rate including padding (the
  class table's last column) is reported beside it in the sidecar and the report.

## 6. Non-expert tensors

### 6.1 Encodings

Every non-expert tensor is a file whose bytes are **exactly its container payload**,
so the packer copies bytes and the reader's `tensor_encoded_size` validates them:

- **FP8**: format `FP8_E4M3FN_ROW_BF16S`, layout `row-scale-v1` (the container's
  existing registry entries): a u8 E4M3FN code plane `rows × cols`, zero padding to the
  next multiple of 256, then a bf16 scale plane `rows`. Element `(r, c)` decodes to
  `e4m3fn(code[r, c]) · bf16(scale[r])`.
  - The scale of a row is `amax(|W[r, :]|) / 448` rounded **up** to the next bf16
    (so no code saturates or becomes NaN), or 1.0 for an all-zero row; codes are
    `round_to_nearest_even_e4m3fn(W / scale_bf16)`. Every stream that runs "FP8"
    weights in the converter dequantizes the stored bytes: `code · scale` in fp32,
    rounded to bf16, since the reference runs the checkpoint's modules in bf16 (the
    decoded trellis experts are rounded to bf16 the same way). An engine that keeps the
    product in fp32 differs from the reference by that rounding only.
  - **Departure from specs 01/04**, decided by the coordinator (2026-10-05): they say
    "one fp32 scale per output row" *and* "the container's existing row-scale layout",
    whose scale is bf16. The existing layout wins (no new format code). Quality is
    unaffected: the codes are computed against the stored scale, and a bf16 scale moves
    a row's grid by < 0.4 %, against E4M3's 12.5 % relative step.
- **BF16**: format `BF16`, layout `contiguous-le-v1`, the checkpoint's own bf16 values
  copied bit for bit (no conversion).

### 6.2 Which tensor gets which

FP8 (row scale): every 2-D linear weight whose rows and columns are both at least 16,
except the router and the experts:

| tensor (HF suffix) | layers | measured in FP8 by the study |
|---|---|---|
| `linear_attn.in_proj_qkv` [10240,2560], `in_proj_z` [6144,2560], `in_proj_a` [48,2560], `in_proj_b` [48,2560], `out_proj` [2560,6144] | GDN (36) | yes |
| `self_attn.q_proj` [12288,2560], `k_proj` [512,2560], `v_proj` [512,2560], `o_proj` [2560,6144], `self_attn.indexer.index_qk_proj` [640,2560] | attention (12) | yes |
| `mlp.shared_expert.gate_proj` [640,2560], `up_proj` [640,2560], `down_proj` [2560,640] (three tensors, not fused) | all | yes |
| `attn_hyper_connection.input_mix_weight_down` [320,10240], `.input_mix_weight_up` [10240,320], same for `mlp_hyper_connection` | all | **no** |
| `ple.key_proj` [10240,2560], `ple.value_proj` [2560,2560] | 1 | **no** |
| `embed_tokens` [248320,2560], `lm_head` [248320,2560], `hyper_connection_mixer.input_mix_weight_down` / `_up` | global | **no** |

BF16, copied: the router `mlp.gate.weight` [512,2560]; `mlp.shared_expert_gate`
[1,2560]; `*_hyper_connection.block_inject_weight` [4,10240]; every norm
(`*norm*.weight`, `hc_norm`), `linear_attn.conv1d.weight` [10240,1,4], `A_log` [48],
`dt_bias` [48], `ple.conv1d.weight` [10240,1,4].

The FP8 parts the study did not measure are measured in the pass: the FP8-only stream
(BF16 experts, FP8 non-experts, BF16 table) gives their total cost per domain beside the
quantized stream's, the head's FP8 cost is isolated, and an FP8-only KLD above 0.01 on
any domain is flagged in the report. Moving a part to BF16 is a re-conversion.

Not converted: `model.visual.*` (vision is out of this spec). `mtp.*` goes to the companion
container (§13), never to this one.

### 6.3 Files

`work/layers/LNN/tensors.json` and `work/global/tensors.json`:

```json
{"tensors": [
  {"name": "layers.0.linear_attn.in_proj_qkv.weight",
   "file": "linear_attn.in_proj_qkv.weight.bin",
   "format": "FP8_E4M3FN_ROW_BF16S", "layout": "row-scale-v1",
   "shape": [10240, 2560], "bytes": 26234880, "sha256": "...",
   "fp8_measured_by_study": true}
]}
```

- `name` is the checkpoint name without the `model.language_model.` prefix (globals:
  `embed_tokens.weight`, `lm_head.weight`, `hyper_connection_mixer.*`; the checkpoint
  has no separate final norm, the mixer's `hc_norm` is it). It is the container name,
  verbatim.
- Tensors are **not fused**: one file per checkpoint tensor. Row-concatenating FP8
  row-scale tensors (e.g. GDN `qkv` + `z`) is a byte-level operation on the code and
  scale planes and needs no re-quantization.
- `shape` is the checkpoint shape (`[out, in]` for linears, original rank for the
  rest).

## 7. The n-gram table

### 7.1 Table rows

The checkpoint's table is `layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}`,
each `[2,500,012, 160]` bf16; concatenated in shard order they are the table's
**320,001,536 rows** of 160 values (16 heads × 160 = 2560 after the gather). A row is
**90 bytes**, INT4 in groups of 32:

| bytes | content |
|---|---|
| `[0, 80)` | 160 4-bit codes: byte `j` holds value `2j` in its low nibble and value `2j+1` in its high nibble |
| `[80, 90)` | 5 fp16 scales, group `g` (values `32g .. 32g+31`) at `80 + 2g` |

- Value `i` decodes to `(nibble_i − 8) · scale[i / 32]`.
- Encoding: `scale = fp16_round_nearest(amax_g / 7)`; `q = clamp(round_half_even(x /
  scale), −7, 7)`, computed in fp32 against the **fp16-rounded** scale; `nibble = q + 8`
  (1..15, 0 is never written). A group whose fp16 scale is 0 stores `q = 0`.
- Because quantization is per row, quantizing a gathered row gives exactly the stored
  row. The quantized reference feeds layer 1's PLE with the decoded rows rounded to bf16.

`work/ngram/table/shard_NNN.int4` (NNN = 000..127) holds rows
`[NNN · 2,500,012, (NNN+1) · 2,500,012)`, 225,001,080 bytes each, row `r` at
`(r − NNN·2,500,012) · 90`; `work/ngram/table/DONE` lists the shards. The table is
sharded so the packer can append and delete shard by shard.

**In the container** the table is one tensor `layers.1.ple.ple_embedding.ngram_embedding.weight`,
format `Q4G32_F16S`, layout `row-interleaved-v1`, shape `[320001536, 160]`, 4096-byte
alignment: the shards concatenated, row `r` at `r · 90` from the object's start, no
index. The binder hands its file range to the n-gram reader (host-streamed); nothing in
the directory marks that role.

### 7.2 Hash buffers and per-head sizes

`work/ngram/` also holds, each as raw little-endian **int64**, the checkpoint's own
buffers verbatim:

| file | container object (format `I64`, `contiguous-le-v1`) | shape | value at revision `de4b8e4…` |
|---|---|---|---|
| `layer_multipliers.i64` | `layers.1.ple.ple_embedding.layer_multipliers` | `[3]` | 23703573157769, 20109073645365, 8052911324071 |
| `ngram_heads_vocab_sizes.i64` | `layers.1.ple.ple_embedding.ngram_heads_vocab_sizes` | `[16]` | 20000003 … 20000171 |
| `ngram_heads_offsets.i64` | `layers.1.ple.ple_embedding.ngram_heads_offsets` | `[16]` | 0 … 300001275 |

The multipliers do not fit int32. The hashing is the checkpoint's
`Qwen4ExpTextNGramEmbedding.forward` (transformers 5.17): n-gram orders 2 and 3, 8
heads each, eos-aware right shifts, `ids = (Σ_xor tok_shift_p · mult_p) mod
vocab_size_h + offset_h`.

### 7.3 Hot rows

`work/ngram/hot_rows.u32`: u32 row indices (all below 2^31), ranked by lookup count,
**count descending, ties by row index ascending**, only rows with count ≥ 1, capped at
`floor(2 GiB / 90)` rows. The counts are taken over the union of
- the calibration chunks' valid tokens (16 lookups per token), and
- the research session's n-gram coverage sample (`review/ngram_coverage.py`): up to
  1.2M tokens each of this repository's code and docs (files at `--repo`'s HEAD with
  extensions rs md py ts tsx toml cu h, sorted then shuffled with seed 0),
  Italian Wikipedia (`20231101.it`, first shard) and WikiText-103, documents alternated
  train/test with every 4th held out and only the train documents counted.

The list is expected around 1.2-1.5 GB. `work/ngram/hot_rows.json` records the row
count, the bytes, the shard count (`shards`), `table_rows` and `complete`, and the
lookups and sample tokens behind it. In the container the list is the tensor
`layers.1.ple.ple_embedding.ngram_embedding.hot_rows`, format `I32`, shape `[n]` (the
same bytes). The engine decides how much of it to load.

## 8. Frontend

`work/frontend/` holds, fetched from the pinned revision byte for byte:
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
`generation_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json`
(the 27B's `FRONTEND_RESOURCES` names), plus `config.json` (the checkpoint's model
config, which a load reads the model's dimensions from: its `text_config`, every field
by the name the checkpoint gives it). Each file is the container resource
`frontend/<file>`.

## 9. `work/converter.json`: the converter half of the sidecar

The packer merges this object into the sidecar `<artifact>.conversion.json` and adds
what only it knows (`recipe_id`, `artifact.bytes`, `objects.count`, as `Sidecar::load`
requires); each side read-modify-writes only its own keys. Fields:

```jsonc
{
  "schema": "flash-next-converter-v1",
  "status": "complete",                       // "dry-run" for a reduced run
  "verdict": "PASS",                          // PASS | FAIL | DRY-RUN
  "flags": [],                                // e.g. FP8-only KLD above 0.01 on a domain
  "source": {"repo": "Qwen/Qwen3.8-Flash-Next", "revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540"},
  "converter": {"commit": "<git sha>", "dirty": false, "seed_rule": "...", "command": "<argv>",
                "run": {...}},                // work/state/run.json
  "versions": {"exllamav3": "1.5.3", "transformers": "5.17.0", "torch": "...", "python": "..."},
  "quantizer": {"codebook": "mul1", "apply_out_scales": true, "K_set": [2, 2.5, 3, 4],
                "hessian": "...", "budget_bits": 2.5, "batch": 32,
                "hessian_fallback": {"<layer>": [expert ids with no calibration token]}},
  "corpus": {"manifest": [{"file", "sha256", "sources"}], "licences": {"<source>": {"what", "licence"}},
             "calibration_chunks": 224, "test_chunks": 66,
             "tokens_per_domain": {"calibration": {...}, "test": {...}},
             "long8192": [{"window": 3, "start": 0, "kind": "code"}, ...],
             "canary": ["rust-hello", ...], "hot_sample_tokens": {...}},
  "k_map": {"layers": [{"layer": 0, "gu": [k2 x 512], "dn": [k2 x 512]}]},
  "k_hist": [{"layer": 0, "gu": {"2": n, "2.5": n, "3": n, "4": n}, "dn": {...}}],
  "rates": {"per_layer": [{"layer": 0, "gu": 2.4992, "dn": 2.5000, "gu_stored": 2.52, "dn_stored": 2.54}],
            "mean": {"gu": ..., "dn": ..., "gu_stored": ..., "dn_stored": ...}},
  "k_classes": [{"class": "gu-2", "k2": 4, "projections": n, "record_bytes": 827392,
                 "selections": n, "traffic_share": 0.0}],   // calibration selections landing on the class
  "expert_traffic": {"layers": [{"layer": 0, "counts": [n x 512]}]},   // selections per expert, BF16 stream
  "moe_error_db": [{"layer": 0, "db": ..., "run6_db": -19.96, "run8_db": -20.97, "per_kind_db": {...}}],
  "acceptance2": {"pass": true, "budget": 2.5},
  "acceptance3": {"mean_db_layers_1_5": ..., "run8_mean_db_layers_1_5": -16.8,
                  "named_layers_worse_than_run6_by_1db": [], "pass": true},
  "kld": {"quantized": {"<domain>": {"kld", "kld_top64", "top1", "ppl", "ppl_bf16", "run6", "limit", "within"}},
          "fp8_only": {"<domain>": {"kld", "kld_top64", "top1", "run6_fp8"}}},
  "kld_long8192": {...}, "kld_head_fp8_only": {"<domain>": ...},
  "mmlu": {"n": 281, "bf16": ..., "quantized": ..., "fp8_only": ...,
           "mcnemar": {"quantized": {"lost": n, "gained": n, "p": ...}, "fp8_only": {...}}},
  "acceptance4": {"pass": true, "kld_pass": true, "mmlu_pass": true, "fallback": "..."},   // every pass of 3 and 4 is null for a model without baselines
  "experts_bin": [{"layer": 0, "bytes": n, "sha256": "..."}],     // each layer's experts.bin, as DONE has it
  "decode_sha256": [{"layer": 0, "class": "gu-2.5", "expert": 7, "sha256": "..."}],
  "self_check": {"work_files": {"projections_checked": n, "bit_identical": true, "mismatches": []},
                 "container": "convert.py verify, after packing"},
  "ngram": {"rows": 320001536, "row_bytes": 90, "hot_rows": n, "hot_rows_bytes": n, "shards_converted": 128},
  "references": {...}, "traces": {...}, "time_s": {"total": ..., "per_layer": [...]}
}
```

- `decode_sha256`: per layer, the first expert of every K class present: the sha256 of
  its decoded weight (§3's oracle, bf16 `(out, in)` bytes). `convert.py verify` decodes
  the same projections from the packed container's bytes and must match them; the
  sidecar keeps them after the work files are gone.
- `kld.quantized.*.limit` is run 6's per-domain KLD × 1.1 (code 0.119, prose 0.177, en
  0.114, it 0.056, zh 0.089, math 0.044, py 0.028, de 0.224, ja 0.211); `chat` (0.059)
  and `mmlu` (0.132) are reported without a limit. The FP8-only variant is shown beside
  run 6's FP8-only figures (code 0.058, prose 0.084, en 0.029, it 0.015, zh 0.025, math
  0.015, py 0.009, de 0.024, ja 0.022, chat 0.026, mmlu 0.065).

## 10. Stored references

`references/<set>/` per window set. Sets: `test2048` (the study's 66 held-out chunks,
2048 tokens), `long8192` (8 windows of 8192 tokens: offsets 0, 8192, 16384, 24576 of the
27B KLD study's long window 3, `crates rs` part 1, and of its long window 5, `docs`
prose part 1; neither is in the calibration, which uses long windows 0-2), `canary`
(the G1 sequences, §11).

| file | type, shape | content |
|---|---|---|
| `manifest.json` | | windows in order: `{index, kind, source, length, valid, first_position}`; `P = Σ valid` |
| `tokens.u32` | u32, each window's `length` tokens, concatenated in window order | the fed token ids (EOS padding past `valid`) |
| `bf16_top64_ids.i32` | i32 `(P, 64)` | BF16 stream: the 64 most probable next tokens, descending |
| `bf16_top64_lp.f32` | f32 `(P, 64)` | their log-probabilities (nats) |
| `bf16_lse.f32` | f32 `(P,)` | `logsumexp` of the position's logits |
| `q_argmax.i32` | i32 `(P,)` | quantized stream: argmax |
| `q_top64_ids.i32`, `q_top64_lp.f32`, `q_lse.f32` | as above | quantized stream |

- Position `p` of a window is the distribution after consuming tokens `[0..p]`
  (predicting token `p+1`); positions `0..valid−1` are stored for every window,
  concatenated in window order (`first_position` is the window's first row).
- Logits are the head's bf16 output (`final mixer → lm_head`, bf16 matmul) upcast to
  fp32; log-probabilities and `lse` are computed in fp32. Ties in top-64 and argmax
  resolve to the lower token id.
- **The top-64 scorer** (spec 04 uses the same): with the reference's top-64 ids `I`,
  log-probs `r_i`, tail mass `R = 1 − Σ_{i∈I} e^{r_i}`, and the candidate's full
  log-softmax `c`:
  `KL ≈ Σ_{i∈I} e^{r_i}(r_i − c_i) + R · (log R − log(1 − Σ_{i∈I} e^{c_i}))`,
  with the tail term dropped when `R < 1e-12`. It is a lower bound of the exact KL; the
  converter reports both so the engine's figure is compared like with like.
- **Proposed for the next conversion** (not in the 2026-10-05 run's output):
  `q_lp_at_bf16_ids.f32`, f32 `(P, 64)`, the quantized stream's log-probs at the BF16
  row's top-64 ids (`lq.gather(-1, r_ids)` in `finish.py` `_score_window`, about 35 MB for
  `test2048`). With it the quantized `kld_top64` is reproducible from the set alone;
  without it, only at the positions whose BF16 top-64 ids are all in the quantized top-64,
  since a quantized log-prob outside its own top-64 is not stored: at most 0.01% of the
  positions of any domain in the 2026-10-05 run. The acceptance scorers
  (`crates/bench/src/flash_next/references.rs`) read the file when it is present.

**Kernel references (spec 02).**
- `references/moe_block/LNN/` for layers 2, 24 and 46: 64 tokens (positions
  1024..1087) of the first test chunk through the layer's quantized MoE block —
  `x.bf16` (64, 2560) the block's input, `y.f32` (64, 2560) its output (bf16 upcast),
  `ids.i32` (64, 10) the router's top-10, descending, `weights.f32` (64, 10) their
  weights, `shared.f32` (64, 2560) `sigmoid(shared_expert_gate(x)) · shared_expert(x)`
  alone, and `manifest.json`.
- `references/trellis_checksums.json`: at layers 0, 24 and 47, two projections per K
  class present, `{layer, expert, proj, k2, checksum}` with checksum
  `Σ_i u16(reconstruct_fp16_bits[i]) · (lowbias32(i) | 1) mod 2^64` over the row-major
  `(in, out)` output of `ext.reconstruct(w, trellis, K, False, True)` (hex), as
  `checksum_u16` in `kernel/tests/fixtures/flash_next/record.py`.

## 11. The G1 fixture

`references/g1_flash_next.json` keeps the bench crate's `Fixture` shape verbatim
(`model`, `max_tokens`, `prompts[{id, prompt, text, token_ids}]`) so the existing
reader parses it, and adds per prompt:

- `prompt_token_ids`: the prompt rendered with Flash-Next's `chat_template.jinja`
  from the pinned revision, messages `[{"role": "user", "content": prompt}]`,
  `add_generation_prompt=True`, `enable_thinking=False` (the template then ends with
  `<think>\n\n</think>\n\n`; the 27B fixture's texts are answers only), tokenized with
  the artifact's tokenizer, no special tokens added;
- `token_ids`: the 27B fixture's completion `text` re-tokenized with Flash-Next's
  tokenizer (identical to the 27B's at this revision; recorded anyway);
- `expected_argmax`: `len == len(token_ids)`; entry `i` is the **quantized reference's**
  argmax after `prompt_token_ids + token_ids[0..i)` — `score_canary`'s expected column;
- `bf16_argmax`: the same from the BF16 stream (information only).

Top level adds `"render": {"template": "chat_template.jinja@de4b8e4…",
"enable_thinking": false, "add_generation_prompt": true}` and
`"reference": "quantized"`. `model` is `qwen3.8-flash-next-ignis`.

Qwen4-35B-A3B's is `g1_qwen4_35b_a3b.json`: its `render` names the encoder that
made the prompts, `{"encoding": "segments", "reasoning_effort": "off",
"add_generation_prompt": true}`, as that model's published template is not rendered.

## 12. Routing traces and traffic

`traces/<domain>/` for every domain of the test chunks (`chat`, `code`, `prose`, `en`,
`it`, `zh`, `math`, `py`, `de`, `ja`, `mmlu`) and `traces/long8192/`:

| file | type, shape | content |
|---|---|---|
| `manifest.json` | | chunks in order, their `valid` lengths, token count `N` (a replay resets at chunk boundaries) |
| `experts.i16` | i16 `(N, 48, 10)` | quantized stream: the router's top-10 expert ids per token and layer, in the router's descending-weight order |
| `weights.f16` | f16 `(N, 48, 10)` | the matching routing weights |
| `lookahead.i16` | i16 `(N, 48, 20)` | layer L's MoE input through router L+1 (BF16 weights), top-20, descending; layer 47's row is −1 |

Token-major, so a replay walks token by token and layer by layer. Only valid tokens are
included. `manifest.json` is exactly:

```json
{"tokens": N, "layers": 48, "set": "test", "chunks": [0, 1, 6, 7], "valid": [2048, 2048, 2048, 2048],
 "stream": "quantized", "order": "token-major (N, layers, k)"}
```

`set` is `"test"` (the 2048-token test chunks) or `"long"` (`traces/long8192/`); `chunks`
are indices within that set, in file order; `valid` has the same length and sums to `N`.
Chunk indices are unique within a set but not across sets (long8192's 0.. collide with
the test chunks'), so a replay keys a chunk by (set, index) and resets its state at each
chunk boundary. Residency takes the first W (default 16) lookahead ids, and its pool sizes
and warm-start order from `converter.json`'s `k_map`, `k_classes[].record_bytes` and
`expert_traffic`.

## 13. The MTP companion container (spec 07, phase B)

The checkpoint's MTP head (31 `mtp.*` tensors, 5.21 GB BF16) is converted into a **second,
small container beside the main one**. The main container is never touched: appending to it
would be a re-conversion (this document's rule) and would change the identity the owner
accepted. A later phase of spec 07 merges the two.

### 13.1 Files

```
F:/ai/models/Qwen3.8-Flash-Next-ignis/
  qwen3_8_flash_next_mtp_3p0-v2.ninfer                   the companion container (the packer's)
  qwen3_8_flash_next_mtp_3p0-v2.ninfer.conversion.json   its sidecar (§13.5)
  work-mtp/                                              the head converter's work tree, consumed by the packer
    converter.json                                       the converter half of the sidecar
    mtp/                                                 the one unit: tensors.json + its files, experts.bin, experts.idx, DONE
    state/                                               the head converter's own records (never read by the packer)
```

- One unit, `mtp/`, under the §2 completion protocol, packed like a layer directory:
  `tensors.json` objects first, then the 1024 expert records in index order.
- The packer is the same binary in a companion mode; its header reservation is 1 MiB (the
  directory is ~0.2 MB), not the main container's 64 MiB.

### 13.2 Identity and the pair pin

- `model_id` **`qwen3.8-flash-next-mtp`**, `weights_id` **`mtp-trellis-a30-fp8rows-de4b8e4`**.
  The `model_id` differs from the main container's on purpose: a load handed the companion
  as a model is refused at the identity check, not deep in the bind.
- **The pair pin.** The companion belongs to exactly one main container. Its sidecar records
  that container (§13.5 `pair.main`): `model_id`, `weights_id`, `content_hash` and the whole
  file's `file_sha256`. Hashes are compared, never file names:
  - **At pack time** the converter has recorded the `file_sha256` of the main container it
    calibrated on; the packer hashes the main container it is pointed at and refuses a
    different or missing value. It writes `model_id`, `weights_id`, `bytes`, `objects`,
    `content_hash` and `file_sha256` from that container.
  - **At load** the loader that binds the head (with `--speculative mtp` only), before it
    reads any byte of the head, compares `model_id`, `weights_id` and `content_hash` with
    the opened main container's (`content_hash` is `ignis_artifact::Reader::content_hash` as
    lowercase hex: the directory hash the Flash-Next leaf already computes at load for its
    retained state). It refuses a mismatch **by name**: the field, the recorded value, the
    main container's value. A companion without its sidecar, or a sidecar without
    `pair.main`, is refused the same way.
  - **Offline** the head converter's verify re-hashes the main container's file (§13.6).
- A load does not hash the 71.8 GB file: that is not a price a compatibility check may charge
  (`content_hash`'s own rationale). The load check's known limit is therefore
  `content_hash`'s: a re-quantization that kept every name, format, shape and offset of the
  main container passes it. A mismatched pair costs acceptance, never correctness: the verify
  round decides every token.

### 13.3 Objects

Every name is the checkpoint's own, **verbatim, `mtp.` prefix kept** (there is no
`model.language_model.` prefix to strip). The 31 checkpoint tensors become **1053 objects**:
29 non-expert tensors and 1024 expert projections.

**Expert projections** (§3 and §4 unchanged). The fused checkpoint tensors
`mtp.layers.0.mlp.experts.gate_up_proj` `[512, 1280, 2560]` and `.down_proj` `[512, 2560, 640]`
become `mtp.layers.0.mlp.experts.{E}.gate_up_proj` `[1280, 2560]` and
`mtp.layers.0.mlp.experts.{E}.down_proj` `[2560, 640]`, E = 0..511:
- the trunk's record format, the same format codes `TRELLIS_MUL1_K2/K2P5/K3/K4`, the same
  eight K classes and record bytes, layout `trellis-tile16-v1`, 4096-aligned;
- `experts.idx` and `experts.bin` are §4's files for this one layer.

**Non-expert tensors**: the §6.1 encodings, chosen by §6.2's rule on the layer-local name,
so exactly the trunk's choice for the same tensor (all names end in `.weight`):

| format | tensors |
|---|---|
| FP8 row-scale (16) | `mtp.fc_embedding` [2560,2560], `mtp.fc_hidden` [2560,2560]; `mtp.hyper_connection_mixer.input_mix_weight_down` [320,10240] and `_up` [10240,320]; the same pair for `mtp.layers.0.attn_hyper_connection` and `mtp.layers.0.mlp_hyper_connection`; `mtp.layers.0.self_attn.q_proj` [12288,2560], `k_proj` [512,2560], `v_proj` [512,2560], `o_proj` [2560,6144], `self_attn.indexer.index_qk_proj` [640,2560]; `mtp.layers.0.mlp.shared_expert.gate_proj` [640,2560], `up_proj` [640,2560], `down_proj` [2560,640] |
| BF16 (13) | `mtp.pre_fc_norm_embedding` [2560], `mtp.pre_fc_norm_hidden` [10240] (4 groups of 2560, one per stream); the `hc_norm` [10240] of `mtp.hyper_connection_mixer`, `mtp.layers.0.attn_hyper_connection` and `mtp.layers.0.mlp_hyper_connection`; the two `block_inject_weight` [4,10240]; `mtp.layers.0.self_attn.q_norm`, `k_norm` [256]; `self_attn.indexer.q_layernorm`, `k_layernorm` [128]; the router `mtp.layers.0.mlp.gate` [512,2560]; `mtp.layers.0.mlp.shared_expert_gate` [1,2560] |

- The token embedding and the output head are not in the companion: the head uses the main
  container's `embed_tokens.weight` and `lm_head.weight` (the config's
  `mtp_use_dedicated_embeddings: False`; the checkpoint has no `mtp.embed_tokens` or
  `mtp.lm_head`).
- Sizes: non-experts ~91 MB; experts ~0.95 GB at the 3.0-bit mean.

### 13.4 Experts: budget and calibration

- **Budget 3.0** bits per weight (owner, 2026-10-06). §5's rate: the mean over the 512
  experts is **≤ 3.0 separately for `gu` and for `dn`**, K ∈ {2, 2.5, 3, 4}. The trunk's
  Lagrangian allocation, quantizer and settings (§3) are unchanged.
- **Hessians from the engine's states.**
  - The served engine (the main container, hq-e8-2b KV) prefills the trunk's calibration
    corpus (the 224 calibration chunks of `corpus_manifest.json`, each chunk's `valid`
    tokens) with the residual tap (`crates/core/src/residual_tap.rs`) armed.
  - Entry p is built from the tapped pre-mixer stack `S_p` and token p+1 by spec 07's
    convention (comb a, norm a), with the main container's token embedding (FP8 decoded,
    as served): only `mtp.*` is fetched from the checkpoint. The BF16 head layer runs
    each chunk causally, dense: a chunk of ≤ 2,048 tokens gives ≤ 2,047 entries, under
    the 2,051-token threshold where the indexer starts to select.
  - The tap records what the states came from (`tap.json`: the container, its directory,
    the KV format); the converter refuses states tapped from another file than the main
    container it pairs the head with.
  - The MoE sublayer's inputs and router top-10 over those entries feed the trunk's rule:
    g²-weighted Hessians per expert, shrink 0.05 toward the layer H (gate/up) and the
    identity (down), and the zero-token fallback (the layer H; the down activations' second
    moment over the first 64K calibration tokens).
  - First-step entries only (draft 1): a chained draft's input is not in the calibration.
- **Error.** The MoE error on the entries of the 66 test chunks, as §9's `moe_error_db`
  (there is no run 6 / run 8 baseline for this layer).
- **Seeds:** `48 · 10000 + 1000 · proj + e` (proj 0 = gu, 1 = dn): the trunk's rule at
  layer index 48, so no MTP seed equals a trunk layer's.

### 13.5 The sidecar

`<companion>.conversion.json` is `work-mtp/converter.json` merged with the packer's keys
(`recipe_id`, `artifact.bytes`, `objects.count`, as in §9). The packer is pointed at the main
container, opens it with the reader and writes `pair.main`'s fields itself (Rust computes the
`content_hash` the binder compares), after checking its `file_sha256` against the
converter's (§13.2). The converter writes the rest:

```jsonc
{
  "schema": "flash-next-mtp-converter-v1",
  "status": "complete",
  "source": {"repo": "Qwen/Qwen3.8-Flash-Next", "revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540",
             "tensors": 31, "prefix": "mtp."},
  "pair": {"main": {"file": "qwen3_8_flash_next_trellis_a25-v2.ninfer",
                    "model_id": "qwen3.8-flash-next", "weights_id": "trellis-a25-fp8rows-q4g32-de4b8e4",
                    "bytes": 71760711680, "objects": 50231,
                    "content_hash": "<64 hex: Reader::content_hash>",
                    "file_sha256": "<64 hex: offline check only>"}},
  "head": {"comb": "a", "norm": "a", "chain": "a", "idx": "own"},   // spec 07's phase A conventions
  "converter": {"commit": "...", "dirty": false, "command": "<argv>", "seed_rule": "48*10000 + 1000*proj + e"},
  "versions": {"exllamav3": "1.5.3", "transformers": "5.17.0", "torch": "...", "python": "..."},
  "quantizer": {"codebook": "mul1", "apply_out_scales": true, "K_set": [2, 2.5, 3, 4], "budget_bits": 3.0,
                "hessian": "...", "batch": 32, "hessian_fallback": [expert ids]},
  "verdict": "PASS",                                               // the rates within the budget
  "calibration": {"source": "engine residual tap", "artifact": "<main file>", "kv_format": "hq-e8-2b",
                  "embed_tokens": "the main container's (FP8 decoded)",
                  "chunks": 224, "entries": n, "test_chunks": 66, "test_entries": n, "steps": [1]},
  "k_map": {"gu": [k2 x 512], "dn": [k2 x 512]},
  "k_hist": {"gu": {"2": n, "2.5": n, "3": n, "4": n}, "dn": {...}},
  "rates": {"gu": ..., "dn": ..., "gu_stored": ..., "dn_stored": ...},
  "k_classes": [{"class": "gu-3", "k2": 6, "projections": n, "record_bytes": 1236992, "selections": n,
                 "traffic_share": ...}],
  "expert_traffic": [n x 512],                                      // calibration selections per expert
  "curve_db": {"gu": [4 x dB], "dn": [...]}, "unrouted": {"gu": n, "dn": n},   // the K sweep, as layer.json's
  "moe_error_db": {"db": ..., "per_kind_db": {"<kind>": ...}},
  "experts_bin": {"bytes": n, "sha256": "..."},
  "decode_sha256": [{"class": "gu-3", "proj": "gu", "k2": 6, "expert": e, "sha256": "..."}],  // all 1024
  "self_check": {"work_files": "...", "container": "..."},
  // written by the head converter's alpha step, after packing (the packer keeps the key):
  "acceptance": {"trunk": "bf16", "alpha_bf16": [0.828, 0.800, 0.811, 0.821], "alpha_quantized": [...],
                 "delta_alpha1": [mean, 95% half-width], "limit": 0.03, "pass": true,
                 "windows": "spec 07 phase A's 16 texts", "by_class": {...}, "index_long": {...}},
  "acceptance_served": {...},              // the same with the main container's FP8 embed and lm_head
  "time_s": {...}
}
```

### 13.6 Checks

- The packer refuses a `tensors.json` name outside `mtp.`, an `experts.idx` out of its class
  sizes (§4) and a unit whose `DONE` does not match, as for the main container, and a
  `converter.json` whose `pair.main.file_sha256` is missing or is not the main container's.
- The head converter's verify, after packing: all 1024 expert projections decoded from the
  companion's bytes equal `decode_sha256` bit for bit, and `pair.main.file_sha256` equals
  the main container's file.
- AC2 (spec 07): with phase A's BF16 embedding and output head, the quantized head's α₁ on
  phase A's texts is within 0.03 of the BF16 head's (`acceptance.pass`).
- The binder (spec 07's Rust seam) checks the identity and the pair pin of §13.2, and every
  one of the 1053 objects with its format and shape, nothing more (ADR 0002).

## 14. The vision companion container (ADR 0087)

The checkpoint is multimodal: its first shard holds the vision tower, 333 `model.visual.*`
tensors (897,862,112 bytes of BF16) that the main container left out. They are converted into
a **third container beside the main one**, as the MTP head is (§13), so the main container and
its content hash stay as they are. The tower has the 27B's shape and its own weights, and its
merger writes Flash-Next's hidden width, 2,560 columns, where the 27B's writes 5,120.

### 14.1 Files and the one command

```
F:/ai/models/Qwen3.8-Flash-Next-ignis/
  qwen3_8_flash_next_vision-v2.ninfer                   the companion container (the packer's)
  qwen3_8_flash_next_vision-v2.ninfer.conversion.json   its sidecar (§14.4)
  qwen3_8_flash_next_vision-v2.ninfer.sha256            its SHA-256, in sha256sum format
<work>/                                                 the tool's work tree, consumed by the packer
  converter.json                                        the converter half of the sidecar
  vision/                                               the one unit: tensors.json, one file per object, DONE
<source>/                                               the cache of the checkpoint's visual range
  visual.bin, visual.json                               the range's bytes; its revision, shard, offset, SHA-256 and tensors
```

```
python tools/flash-next-vision/convert.py build --main <main .ninfer> --work <absent or empty> --source <cache>
```

- `build` reads the index, `config.json`, the first shard's header (by HTTP range) and then
  the tower's own range of that shard, `[142,293,832, 1,040,155,944)`: the 333 tensors are
  contiguous there, and no other byte of the checkpoint is read. The range is cached in
  `<source>` and pinned by its SHA-256 (`665127be…4eb0`, in the tool); a later run reads the
  cache and nothing from the hub.
- It encodes the tower (§14.3) into `vision/`, writes `converter.json`, runs the packer
  (`ignis-artifact-pack --family flash-next-vision --pair-main <main>`, 1 MiB header), reads the
  companion back against the bytes it encoded and writes the `.sha256`.
- A second run gives the same bytes, the sidecar and the checksum included: the record holds
  no clock and no local path (`converter.command` names the containers by file name and the
  directories by placeholders).

### 14.2 Identity and the pair pin

- `model_id` **`qwen3.8-flash-next-vision`**, `weights_id` **`vision-w8-bf16-de4b8e4`**:
  neither the main container's nor the MTP companion's, so none binds as another. The weights
  id names the encoding (§14.3): `check_identity` refuses a companion of another one, such as
  the grouped `vision-w8q4q5q6-bf16-de4b8e4` first shipped, naming both ids.
- **The pair pin is §13.2's**, field for field. The tool records the whole-file `file_sha256`
  of the main container it is given (`pair.main`); the packer hashes the main container it is
  pointed at, refuses a different or missing value, and writes `model_id`, `weights_id`,
  `bytes`, `objects`, `content_hash` and `file_sha256` from it. At load,
  `ignis_artifact::flash_next::vision::check_pair` compares `model_id`, `weights_id` and
  `content_hash` with the opened main container's and refuses a mismatch by name, and
  `check_identity` refuses a container that is not a vision companion.

### 14.3 Objects

The 27B tower's 333 objects under the same names, at Flash-Next's widths, in Flash-Next's own
recipe (GitHub #556): **every matrix W8**, the norms, biases and position table BF16. The
owner chose it on #560's alarm (2026-11-10): in the 27B's grouped formats (Q6 patch embedding,
Q4 qkv and fc1, Q5 output and fc2) the served tower's rows sat 0.305 in relative L2 from its
BF16 tower's against the 27B's 0.183, the error growing at its retrained merger; with every
matrix W8 the CPU simulation gave 0.029. The tool builds the objects itself
(`flash_next_objects`) and encodes them with the 27B converter's routes and encoders
(`tools/27b-nvfp4-converter`, unchanged). The packer holds the work tree to
`ignis_artifact::flash_next::vision::entries`,
and a load binds the tower by the same table (`flash_next::vision::scope`), which a test holds
to `ignis_artifact::inventory::vision_scope(2560)` (the 27B's table at Flash-Next's width) in
names, layouts and shapes, every matrix W8.

| object | format | shape |
|---|---|---|
| `vision/patch_embedding` (the checkpoint's `[1152, 3, 2, 16, 16]`, flattened) | W8G32_F16S | [1152, 1536] |
| `vision/patch_embedding_bias` | BF16 | [1152] |
| `vision/position_embedding` | BF16 | [2304, 1152] |
| `vision/layers/{0..26}/attention/qkv` | W8G32_F16S | [3456, 1152] |
| `vision/layers/{b}/attention/output` | W8G32_F16S | [1152, 1152] |
| `vision/layers/{b}/mlp/fc1` | W8G32_F16S | [4304, 1152] |
| `vision/layers/{b}/mlp/fc2` (K stored 4,352 wide, the padded path) | W8G32_F16S | [1152, 4304] |
| `vision/layers/{b}/` the four biases, `norm1/` and `norm2/` `weight` and `bias` | BF16 | their vectors |
| `vision/merger/fc1` | W8G32_F16S | [4608, 4608] |
| `vision/merger/fc2` | W8G32_F16S | **[2560, 4608]** |
| `vision/merger/fc2_bias` | BF16 | **[2560]** |
| `vision/merger/fc1_bias`, `norm/weight`, `norm/bias` | BF16 | [4608], [1152], [1152] |

- W8G32_F16S is `row-split-k128-v1` (one int8 code per weight, a binary16 scale per group of
  32, each row K-padded to 128), BF16 `contiguous-le-v1`; every matrix is encoded on the CPU,
  its group scales computed on the host (the 27B encoder's rule). Every (format, shape) has a
  W8 route the image model's tower (#320) and the merger (#557) already take: no new kernel
  route, and the `host` residency's staging slot stays the merger's norm and fc1 stage.
- The image preprocessor's settings are not in the companion: the main container already
  carries `frontend/preprocessor_config.json` (§8).
- Payload: 481,445,216 bytes (the 27B's tower, 5,120 wide and grouped, is 295,711,648; the
  grouped companion first shipped held 283,172,768). The companion built from the pinned
  revision is 482,499,840 bytes, SHA-256 `0110bb79…1724`, its sidecar 1,795 bytes.

### 14.4 The sidecar

`<companion>.conversion.json` is the tool's `converter.json` merged with the packer's keys
(`recipe_id`, `artifact.bytes`, `objects.count`, `pair.main`'s fields from the main
container). Measured values only: no verdict, no limit.

```jsonc
{
  "schema": "flash-next-vision-converter-v1",
  "status": "complete",
  "source": {"repo": "Qwen/Qwen3.8-Flash-Next", "revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540",
             "file": "model-00001-of-00131.safetensors", "prefix": "model.visual.", "tensors": 333,
             "offset": 142293832, "bytes": 897862112, "sha256": "<the range's>"},
  "pair": {"main": {"file": "qwen3_8_flash_next_trellis_a25-v2.ninfer", "file_sha256": "...",
                    "model_id": "...", "weights_id": "...", "bytes": n, "objects": n, "content_hash": "..."}},
  "tower": {"layers": 27, "hidden": 1152, "intermediate": 4304, "patch": 1536, "positions": 2304, "out_hidden": 2560},
  "recipe": {"of": "Flash-Next's own: every matrix W8G32_F16S, ...", "objects": 333,
             "formats": {"BF16": 222, "W8G32_F16S": 111}, "payload_bytes": 481445216},
  "converter": {"commit": "...", "dirty": false, "command": "<argv, no local path>"},
  "versions": {"python": "...", "torch": "...", "numpy": "..."},
  "recipe_id": "qwen3_8_flash_next_vision-v2", "artifact": {"bytes": n}, "objects": {"count": 333}
}
```

### 14.5 Checks

- The tool refuses, before it writes anything to the work tree or the companion: a
  `vision_config` that is not the tower's (each member named), a visual tensor missing, extra,
  of another shape or not BF16, a tower over two shards or not one contiguous range, a range
  whose size or SHA-256 is not the pin's, a cache that does not match its own record, a work
  tree that is not empty and a companion that exists.
- The packer plans `vision/` from the inventory: a missing object, one of another format,
  layout or shape (a merger 5,120 wide among them), and one the inventory does not name are
  refused by name before a byte of the unit is appended; so is a `converter.json` whose
  `pair.main.file_sha256` is missing or is not the main container's.
- The load binds the companion only with vision on (GitHub #557): the identity, the pair pin of
  §14.2, then every object with its format and shape.

## 15. Qwen4-35B-A3B's container (GitHub #800, ADR 0108)

Same converter, work tree, records and objects, at the model's own dimensions, which the load reads from the
container's `frontend/config.json`. What differs from Flash-Next's:

| | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| `model_id` | `qwen3.8-flash-next` | `qwen4-35b-a3b` |
| `weights_id` | `trellis-a25-fp8rows-q4g32-de4b8e4` | `trellis-3p0-fp8rows-q4g32-849378c` |
| File name | `qwen3_8_flash_next_trellis_a25-v2.ninfer` | `qwen4_35b_a3b_trellis_3p0-v2.ninfer` |
| Layers, hidden width | 48, 2560 | 40, 2048 |
| Experts | 512 of 640, 10 per token | 256 of 512, 8 per token |
| Projection shapes `gu`, `dn` (§3, `(in, out)`) | `(2560, 1280)`, `(640, 2560)` | `(2048, 1024)`, `(512, 2048)` |
| Mean bits per weight (§5) | 2.5 | 3 |
| n-gram table (§7.1) | 320,001,536 rows of 160 values, 90 bytes | 160,003,584 rows of 128 values, 72 bytes |
| One table shard | 2,500,012 rows, 225,001,080 bytes | 1,250,028 rows, 90,002,016 bytes |

- **Frontend (§8):** the same seven resources. Upstream keeps `tokenizer.json`, `tokenizer_config.json` and
  `chat_template.jinja` under `tokenizer-compat/`; the converter stores them by their plain names, and the
  other files come from the root.
- **`converter.json` (§9):** a `model` field names the model; the fields that compare with Flash-Next's study (`run6_db`,
  `run8_db`, `run6`, `run6_fp8`, `limit`, `acceptance3.pass`) are null, because it has no such baselines.
- The G1 fixture (§11) is `g1_qwen4_35b_a3b.json`.
- The packer's `--family qwen4-35b-a3b` packs it.
- **The MTP companion (§13, GitHub #806)** is made the same way, from this checkpoint's own 31 `mtp.*` tensors
  (1.72 GB BF16): `convert_head.py run --model qwen4-35b-a3b`, then `--family mtp`, which takes the identity and
  the sizes from the `--pair-main` container. What differs from Flash-Next's: `model_id` `qwen4-35b-a3b-mtp`,
  `weights_id` `mtp-trellis-3p0-fp8rows-c93e56b`, file `qwen4_35b_a3b_mtp_3p0-v2.ninfer`, 541 objects (29 tensors
  and the projections of 256 experts), seeds at layer index 40. The load opens only the companion of the main
  container's model, and refuses another model's by name; it holds the head to its `model_id`, not its weights.
  **The head's revision** (GitHub #972): Qwen updated the 31 `mtp.*` tensors after the trunk's revision ("Update
  MTP weights (1207)", `e45bb952` and `c93e56b8`, files 31 to 33, the same headers; of their other tensors 1,012
  hashed whole and 10 sampled are the same bytes, 185 large ones not compared). The head is read at `c93e56b88723044caa5fb44d752795e41f7a0cc8` (`checkpoint.py`'s `head_revision`, its
  header cache `work/state/hub-c93e56b`) and the trunk stays converted from `849378c8`; the head's `converter.json`
  records the revision it was read at. Files packed before #972 hold the head of `849378c8`, `weights_id`
  `mtp-trellis-3p0-fp8rows-849378c`, and still load. `ignis-artifact-file replace` put the new head into the four
  catalog files (`ignis-file.md`, "The command"), every other part as it was but the record part, whose
  `record/mtp.json` is the new conversion's.
- **The DFlash2 drafter (GitHub #813)** is a container of its own beside the main one, as the MTP head's is, made from
  the published drafter alone (`config.json` and `model.safetensors` at a pinned revision): `tools/27b-nvfp4-converter`'s
  `convert.py drafter --model qwen4-35b-a3b` writes the one unit `dflash2/` with the 27B drafter's objects and encoder
  (its matrices NVFP4, weight-only; its norms and conv base kernels BF16) at the drafter's own sizes, and its
  `config.json` byte for byte as `dflash2/config.json`; then `--family dflash2 --pair-main <main>` packs it, pinned to
  that main container (`pair.main`, §13.2). `model_id` `qwen4-35b-a3b-dflash2`, `weights_id` `dflash2-nvfp4-cb9d9b2`,
  file `qwen4_35b_a3b_dflash2_nvfp4-v2.ninfer`, 67 objects, 223,491,076 bytes. A load reads every size and setting
  from `dflash2/config.json` (`ignis_artifact::flash_next::dflash2::Dflash2Geometry`), the layers it reads and whether
  its block is causal among them, refuses a member that is missing or that it does not run by its name, and holds the
  sizes to the main container's. In a `.ignis` model it is the part `dflash2`, loaded on its own.
- **The vision companion (§14, GitHub #827)** is made the same way, `convert.py build --main <this container>`
  (the tool takes the model from `--main`'s identity), from this checkpoint's own 333 `model.visual.*` tensors.
  They are in four files, one contiguous range in each: 19,850,656 bytes of `model-00011-of-00033`, 188,157,248
  of `-00031-`, 383,602,880 of `-00032-` and 301,531,712 of `-00033-`, 893,142,496 bytes in all, pinned by the
  SHA-256 of the four ranges one after another (`f4a49a20…b964`); the cache's record and the sidecar's `source`
  list them as `files` (`{file, offset, bytes}`) where Flash-Next's one range is `file` and `offset`, and
  `--weights-dir` names a folder of files somebody downloaded, a whole one read instead of the hub's. What
  differs from Flash-Next's: `model_id` `qwen4-35b-a3b-vision`, `weights_id` `vision-w8-bf16-849378c`, file
  `qwen4_35b_a3b_vision-v2.ninfer`, the merger's fc2 `[2048, 4608]` and its bias `[2048]`, every matrix W8 as
  §14.3's; payload 478,937,440 bytes. Built from the pinned revision: 479,992,064 bytes, SHA-256
  `a4bddca3…2acf`, its sidecar 2,211 bytes. The packer's `--family flash-next-vision` takes the companion's
  identity, widths and file name from the `--pair-main` container; the load opens only the companion of the
  main container's model, and refuses another model's by name. In a `.ignis` file it is the part `vision`.

### 15.1 Routed experts in NVFP4 (GitHub #845)

A second Qwen4-35B-A3B file has its 10,240 routed experts in NVFP4, taken from the published NVFP4 checkpoint,
`RadixArk/Qwen4-35B-A3B-NVFP4` at revision `7d83fac3c8f038eebf69d6373e332853fb5001a7` (Apache 2.0, made with
NVIDIA's Model Optimizer); everything else is the trellis file's (§15), byte for byte: the dense FP8 matrices, the
n-gram table, the MTP head with its trellis experts, the vision tower.

**The expert format.** A file's routed experts are all in one **expert format**, trellis or NVFP4, which the bind
reads from each expert object's descriptor (`ignis_artifact::flash_next::expert_format`) and never from a setting:

| Expert format | Format | Layout | Alignment |
|---|---|---|---|
| trellis, at its K | `TRELLIS_MUL1_K2`, `_K2P5`, `_K3`, `_K4` | `trellis-tile16-v1` (§3, §4) | 4096 |
| NVFP4 | `NVFP4` | `blockscale-k16-m128x4-expert-v1` | 256 |

A routed expert in any other format and layout is refused by its name, with what it is; so is a file whose experts
mix the two. The MTP head's experts are trellis in either file, and bind as §13 says. In the converter's work tree
the expert format is an `experts.idx` entry's byte 3, the **expert format tag**: a trellis record stores its `k2`
there (4, 5, 6 or 8, never above 12), an NVFP4 record `0x80`; the packer refuses any other tag by its value.

**The checkpoint.** Each routed expert is three projections, `gate_proj` and `up_proj` `[512, 2048]` and
`down_proj` `[2048, 512]`, each four tensors under `model.language_model.layers.{L}.mlp.experts.{E}.{projection}.`:
`weight` (U8 `[rows, columns/2]`, two E2M1 codes a byte, the even column in the low nibble, bit 3 the sign),
`weight_scale` (F8_E4M3 `[rows, columns/16]`, one scale per 16 elements), `weight_scale_2` (F32, rank 0) and
`input_scale` (F32, rank 0). They are in shards 6 to 10. The tool's dequantization of an element is
`bf16(e2m1 · fp32(e4m3 · weight_scale_2))`. On every one of the 40 layers gate's and up's `weight_scale_2` are one
value, and a layer's 256 experts share one `input_scale` for gate and up and one for down; the converter refuses a
checkpoint where they are not, by the expert's name. The converter reads nothing else of the checkpoint.

**The record.** An expert's gate and up are one plane `[1024, 2048]`, gate's 512 rows first, as a trellis `gu` record
is; down is another, `[2048, 512]`. Each is `blockscale-k16-m128x4-v1`'s bytes (the 27B's NVFP4 layout, ADR 0002;
`docs/formats/27b-nvfp4-work-tree.md` §3), then the checkpoint's FP32 `weight_scale_2` the divisor was made from,
then zeros to a multiple of 256 bytes, the residency's slot alignment, so a layer's 512 records sit back to back:

| | `gate_up_proj` `[1024, 2048]` | `down_proj` `[2048, 512]` |
|---|---|---|
| E2M1 codes, row-major | 0 .. 1,048,576 | 0 .. 524,288 |
| E4M3FN block scales, swizzled (128 rows by 4 groups to a 512-byte tile) | 1,048,576 .. 1,179,648 | 524,288 .. 589,824 |
| FP32 weight divisor | 1,179,648 | 589,824 |
| FP32 weight scale, as the checkpoint stores it | 1,179,652 | 589,828 |
| zeros, to | 1,179,904 | 590,080 |

The 10,240 experts' records take 18,124,636,160 bytes.

**The divisors.** Every divisor follows ignis's convention, `d = binary32(2688 / amax)`, the one the 27B's
encoder writes (`NVFP4_MAXABS_DIVISOR_RNE_V1`). The checkpoint stores `scale = amax / 2688`, so `d` is the scale's
reciprocal, rounded to nearest. Above a mantissa of √2 the reciprocals of binary32s lie further apart than binary32s
do, so a growing share of the binary32s there (none at √2, about half near 2) is the rounded reciprocal of no binary32:
for such a scale no divisor's reciprocal is the scale, and the nearest one's is one unit in the last place from it. Of the checkpoint's 20,480 weight scales 2,942 are such, and 9 of its 80 activation scales; for every other
scale the divisor's reciprocal is the scale. The record and the file keep each scale beside its divisor, so a
record, decoded with its scale, is the checkpoint's dequantized values exactly.

**The container's objects.** In the text part, each layer's experts' range starts with four rank-0 FP32 objects
(`contiguous-le-v1`): `layers.{L}.mlp.experts.gate_up_proj.input_scale_divisor`, `...gate_up_proj.input_scale`,
`...down_proj.input_scale_divisor`, `...down_proj.input_scale`, the activation divisor and the scale it was made
from, which the bind keeps on the host; then the layer's 512 records in the trellis file's order (§4), named as
there, format `NVFP4`, layout `blockscale-k16-m128x4-expert-v1`. Identity: `model_id` `qwen4-35b-a3b`, `weights_id`
`nvfp4-7d83fac-fp8rows-q4g32-849378c`; file `qwen4_35b_a3b_nvfp4.ignis`, its metadata's `smallest_card_gb` 32. The
parts are the trellis file's (`text`, `ngram`, `mtp`, `vision`, `record`); `ngram`, `mtp` and `vision` keep their
bytes and SHA-256 and are pinned to the new model's hash (ADR 0109); the record part keeps the trellis file's
record and adds `record/experts.json`, the converter's.

**The work tree** (`ignis_artifact::flash_next::nvfp4::convert`):

```text
work/
  layers/LNN/experts.bin       the layer's records: expert 0..255, gate/up before down
  layers/LNN/experts.idx       16 bytes a record: expert u16, projection u8 (0 gu, 1 dn), tag u8 (0x80),
                               record bytes u32, offset in experts.bin u64
  layers/LNN/input_scales.bin  gate/up's divisor and scale, then down's (FP32 little-endian, 16 bytes)
  layers/LNN/oracle.json       the oracle's counts for the layer
  layers/LNN/DONE              every other file's bytes and SHA-256, written last
  converter.json               once every layer is done: the source (repository, revision, each shard's
                               bytes and SHA-256), the geometry, the record layout, the oracle's totals
```

**The oracle.** Before a layer is marked done, its records are read back from `experts.bin` and the checkpoint's
tensors read again: each record's codes and block scales are the checkpoint's bit for bit, its weight scale is the
checkpoint's, its divisor is that scale's reciprocal rounded to nearest, and every element it decodes to is the
element the checkpoint's tool dequantizes, BF16 bit for bit; the same holds of the activation divisors and scales.
How each divisor's reciprocal stands to its scale is counted: the scale, no binary32's, or missed (none so far).

**The commands.** `tools/qwen4-nvfp4-experts/fetch.py --dest <dir>` reads the hub's listing of the repository at the
pinned revision first, and stops at any file the checkpoint does not publish; it downloads the eleven shards and the
JSON files at the root only, holds each shard to its LFS SHA-256, and writes `ignis-source.json`. Then
`ignis-artifact-experts convert --checkpoint <dir> --base qwen4_35b_a3b.ignis --work <work>` (at most 4 threads),
`ignis-artifact-experts pack --base qwen4_35b_a3b.ignis --work <work> --weights-id <id> --date <day>
--smallest-card 32 --added-part dflash2 --out qwen4_35b_a3b_nvfp4.ignis`, which ends by `check`: it reads both files
whole, and every object of the trellis file that is not a routed expert is in the new one, in the same part, with
the same descriptor and the same SHA-256; every routed expert is the work tree's record; nothing else is there but
the parts added beside the trellis file that `--added-part` names.

**The drafter** (GitHub #851). The DFlash2 drafter is added beside the trellis file in a file of its own,
`qwen4_35b_a3b.dflash2.ignis`, pinned to the trellis model's hash (#818, `ignis-file.md`). `--added-part dflash2`
carries it into the NVFP4 file as its `dflash2` part, after the trellis file's parts: its objects, its SHA-256, its
identity, version and date as they are, and its conversion's record as `record/dflash2.json` in the record part. The
NVFP4 model is the trellis model with its routed experts re-quantized, so the drafter is its own: the part is pinned
to the NVFP4 model's hash, which it does not enter (it loads on its own), so the file's hash is the one it has
without the drafter. Only the trellis model's added file is carried: one that is missing or another model's is
refused by its name, and beside the NVFP4 file the trellis file's drafter is another model's, refused at a load.
`check` holds each part after the trellis file's, and its record, to the added file beside the trellis file.
From GitHub #912 the catalog's trellis file holds the drafter as a part of its own, which `pack` carries as it carries
every part of the trellis file, with no `--added-part`; named for a part the trellis file holds, `--added-part` is
refused.

### 15.2 An abliteration's routed experts in NVFP4 (GitHub #963)

huihui-ai's abliteration of Qwen4-35B-A3B (`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated` at
`ab982bc91941d8fb1404683ba9e8d3baef3ebe39`) changed the routed experts' down projection in layers 3 to 31 and no other
routed expert tensor (#962's CPU check). No NVFP4 checkpoint of it exists. Its NVFP4 file is §15.1's with the
abliteration's trellis file as the base, and a work tree that keeps the standard NVFP4 file's records but those.

**The encoder** (`ignis_artifact::flash_next::nvfp4::quantize`) writes a BF16 matrix as §15.1's words, weight-only, by
the rule Model Optimizer exports a weight with, in the FP32 arithmetic of its GPU export, where every division is a
multiplication by the divisor's FP32 reciprocal:

| | Rule |
|---|---|
| Weight scale | `fp32(amax · fp32(1/2688))`, `amax` the plane's largest magnitude; gate and up are one plane |
| Block scale, per 16 along a row | `e4m3(fp32(fp32(bamax · fp32(1/6)) · fp32(1/scale)))`, rounded to nearest even; 1.0 (0x38) for a group of zeros |
| Code | `x = fp32(w · fp32(1/fp32(e4m3 · scale)))` to the nearest E2M1 magnitude; a tie at 0.75, 1.75 or 3.5 rounds up, at 0.25, 1.25, 2.5 or 5 down; past 5 is 6 |
| Sign | bit 3 is `x < 0`: a negative that rounds to zero is code 8, a negative zero code 0 |
| Divisor | the weight scale's reciprocal, as §15.1 |

**What the published records hold.** Held to the BF16 weights the abliteration did not change (every `gate_up_proj`,
and `down_proj` in layers 0-2 and 32-39: 13,056 records), all 13,056 have the rule's weight scale and divisor, and
under their own block scales the rule's codes, bit for bit: none of their 24,427,626,496 elements differs. The
reciprocals decide the elements whose quotient sits on a bound; an exact division would round some of them the other
way. Their block scales are not the maxima's: 439,188,814 of 1,526,726,656 (28.8%) are, and no record is the rule's
byte for byte. The checkpoint's model card says it was calibrated with `local_hessian`, which picks each block scale
against the calibration's activations; those are not published, so no rule derives those block scales from the
weights. The maxima's block scales, which Model Optimizer makes without that calibration, are the only part of the rule
the published records do not hold: their arithmetic follows the weight scale's, and no published record can check it.

**The work tree** is §15.1's, written by `ignis-artifact-experts reencode`. Each layer's records are the standard
NVFP4 file's, byte for byte, but the down records of the layers `--layers` names, which ignis encodes from the
abliterated checkpoint's `down_proj` on the scales `--scales` names. Each layer's `input_scales.bin` holds the standard
file's four scalars, so the activation scales are RadixArk's, not measured again. A layer's `reencode.json` says
whether its down records are re-encoded, on which scales (`scales`) and how many took each way (`ways`), with the
oracle's counts; `DONE` lists it. `converter.json` names the file the records come from (its name, `model_id`,
`weights_id`, hash and its own `record/experts.json`), the BF16 checkpoint's source record, the layers, the scales,
the ways, the criterion and the rule, the geometry `pack` reads, and the oracle's totals. With `--layers 3-31` it
holds 7,424 re-encoded records and 13,056 of the standard file's, the same 18,124,636,160 bytes of records as §15.1's.

**The scales of a re-encoded record** (`--scales`, in `converter.json` as `reencoded.scales`):

| `--scales` | A changed record |
|---|---|
| `maxima`, the default | the rule's encoding of the abliterated weights: weight scale, divisor and block scales from their maxima, the codes on those |
| `published` | per record, the published record's weight scale, divisor and block scales, kept, with the rule's codes of the abliterated weights on them, when its squared weight error is at most that of the maxima's record; the maxima's record otherwise |

The squared weight error is the sum over the record's elements of `(w - v)²` in f64, `w` the BF16 weight and `v` its
value `e2m1 · fp32(e4m3(block) · scale)`; a tie keeps the published scales. The published block scales come from the
calibration, so no rule makes them from the abliterated weights; `published` keeps them where they fit those weights
no worse than the maxima. On weights the abliteration did not change, the kept scales give the published record back
byte for byte: it is the oracle's result on the weight scale and the codes, restated, and the oracle counts it as
`records_identical_on_published_scales`. `converter.json`'s `reencoded.ways` counts the records each way took
(`on_published_scales`, `on_maxima`); `reencoded.criterion` states the criterion under `published` and is null under
`maxima`; `reencoded.rule` is the rule of each way. A layer done on other scales than those asked is written again.

**Measured** on the published NVFP4 checkpoint's down records, the relative weight error `‖W − deq‖ / ‖W‖` of each
record, mean (largest):

| Down records | Held to | Published record | Maxima's record | Published scales, codes again | `--scales published` |
|---|---|---|---|---|---|
| layers 3-31, changed (7,424) | the abliterated weights | 0.0925 (0.284) | 0.0948 (0.0953) | 0.0869 (0.282) | 0.0869 (0.0952) |
| layers 0-2 and 32-39 (2,816) | their own weights | 0.0865 (0.131) | 0.0947 (0.0953) | 0.0865 (0.131) | |

Under `published`, 7,363 changed records keep the published scales and 61 take the maxima. The 61 are the records the
abliteration moved most: 51 of them are among the 75 (1%) whose published record is farthest from the abliterated
weights, and none is among the half nearest. A weight grown past the record's range (`6 · 448 · scale`) does not
explain them: 2 of the 61 have one. On their own weights, 110 of the 2,816 unchanged published records have a larger
weight error than the maxima's. The table is weight error, not the error of the layer's output that the calibration
minimised on its activations: it does not rank the two ways on the model's output.

**The oracle** (`--oracle`) holds every record the abliteration did not change, whose BF16 weights are on disk, to
them: the weight scale is the rule's, and so are the codes encoded under the record's own block scales. It counts the
block scales that are the maxima's, the records the rule gives back byte for byte, those it gives back on their own
scales, and the records whose shard is not on disk, and names the first code that is not the rule's.

**The commands.** `ignis-artifact-experts reencode --nvfp4 qwen4_35b_a3b_nvfp4.ignis --checkpoint <dir> --source
<record> --layers 3-31 [--scales published] --work <work> --oracle` (at most 4 threads); the source record lists each
shard's bytes and SHA-256, as `ignis-source.json` does, and the shards read must be its size. Then §15.1's `pack` with
the abliteration's trellis file as `--base`. `ignis-artifact-file compare <a.ignis> <b.ignis>` reads both models whole and says, object
by object, which are the same bytes under the same description in the same part, which differ and how, and which one
side alone holds, grouped by name with its numbers as `N`, with each group's count and first numbers (the layers).
