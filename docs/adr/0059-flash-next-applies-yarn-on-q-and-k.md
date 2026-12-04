---
status: accepted
---

# Flash-Next applies YaRN, the attention factor folded into cos and sin on q and k

ignis serves Flash-Next past the positions it is trained over. The model card's recipe for ultra-long text is static
YaRN, and the three reference engines (HF transformers, vLLM, SGLang) run the same math on this model
([finding](../findings/2026-10-19-flash-next-yarn-in-the-reference-engines.md)). So Flash-Next runs the table
`model.rope_scaling` resolves to, as the 27B does (ADR 0057): one table per load, on attention, the indexer and the
MTP head alike.

- **The attention factor `m` is folded into cos and sin on both q and k**, rounded to BF16 where HF rounds. The angle
  stays an FP32 product, as in all three references.
- **The ramp is measured in the model's own trained positions**, which the load's topology carries
  (`ignis_topology::trained_positions`, from the container's config). A model of this program trained over more
  positions has its own table, and a YaRN load whose topology states none is refused by name.
- **The table is the 27B's own builder's** (`ignis::rope_yarn_frequencies`), within 2 FP32 ulps of HF's formula in FP64.
- **`none` is bit-identical**: the linear table, untouched, its scale exactly 1.0f.
- **The same resolved value reaches the plan, the load and the KV-disk identity.**

## Considered Options

- **The 27B's convention**, one convention across families (`m^2` on q's rotated dims, k unscaled): rejected. The
  indexer's output is a discrete top-k, so Flash-Next's kernels, which are ours (ADR 0043), agree with HF's BF16
  arithmetic step by step, and rounding `m^2` on q alone moves scores near the k-th block. That convention belongs to
  the vendored `ops::rope`, ninfer's file (ADR 0010), whose factor-free K is its contract.
- **HF's own FP32 builder sequence**: rejected for now. The shared builder is close enough and keeps one double table
  as the source of truth. Revisit if a long-context measurement says otherwise.
- **One constant for the trained positions, shared with the 27B**: rejected. It would build the ramp of a model trained
  over more positions on the wrong denominator, in silence.

## Consequences

- Short contexts at a YaRN factor change too, since `m` multiplies every position: the cost every reference and the
  model card warn about.
- The hq-e8-2b codec encodes K whose rotated dims are up to `m` larger. BF16 KV is the oracle for checking it
  (ADR 0022).
- KV-disk labels Flash-Next's files with the table they were rotated with. A version that reuses files across restarts
  must bump `FORMAT_VERSION`.
- vLLM is no oracle for the MTP head past the trained positions: under its command-line recipe the draft runs the
  linear table. ignis follows HF and SGLang.
