---
status: accepted
---

# Qwen4-35B-A3B reads a prompt's products at 8 bits where the quality rule allows, by file and by card

A long prompt's read is mostly matrix products, and the tensor cores run them on 8-bit activations at least twice
the 16-bit rate. A product reads its prompt at 8 bits by default only where it passes the quality rule of ADR 0082
against BF16, on the prompt route and on the tokens written after a prompt, alone and together with every other
product on by default. A product that misses waits behind its own field, grouped under `speed.options`:

- **The trellis file's routed experts** read a prompt with 8-bit activations on the integer MMA, on every card.
  `IGNIS_MOE_PREFILL` keeps the 16-bit route reachable for a measurement.
- **The hyper-connection mixes** take FP8 activations on compute capability 12, on both files
  (`model.prefill_hc_activations`, `auto`). Below it they keep BF16 until their INT8 form is measured alone.
- **The dense products and the shared expert** take FP8 activations by default on the NVFP4 file alone
  (`model.prefill_dense_activations`, `auto`). On the trellis file they pass alone and miss together with the 8-bit
  experts, so there they stay behind the field. Their INT8 form (`model.prefill_dense_format`) misses the rule and
  is off on every card.
- **A product's format is chosen per call, never per width.** A call of 8 rows or fewer keeps BF16 on every product,
  so where a prompt is cut moves a token's bits no more than BF16 already does.
- **Writing keeps BF16 activations.** Decode, verify and the MTP head are unchanged, and so is the 27B's prompt route.

## Considered Options

- **One default set for both files:** rejected. The dense products' price differs by file, because the trellis
  file's 8-bit experts already take the room the rule leaves.
- **Dense FP8 on the trellis file instead of the 8-bit experts:** rejected. It passes only at the rule's edge, and
  the 8-bit experts serve every card where dense FP8 serves compute capability 12 alone.
- **Per-token activation scales on the NVFP4 experts' prompt products:** no gain on the final code (#939).
- **The NVFP4 file as the default on 16 GB cards:** not for now (#944). Fewer of its larger experts stay on such a
  card, so a long prompt's read copies more of them over PCIe, and it reads and writes slower than the trellis file,
  which stays the default there (ADR 0108). The choice is interim, weighed again once the solo read adapts its width
  (#946).
