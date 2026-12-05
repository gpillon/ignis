---
status: accepted
---

# Qwen4-35B-A3B's experts are trellis-coded at 3 bits, one artifact for every card

Qwen4-35B-A3B has Flash-Next's architecture at smaller dimensions, so its routed experts are stored in the trellis of
ADR 0044, on the expert kernels that read it, at a mean of 3 bits per weight. One artifact is for every card: a 32 GB
card holds every expert, and a smaller one keeps the least used in host RAM, as Flash-Next does.

## Considered Options

- **NVFP4 on the 32 GB card from the first release.** Read nearer the memory bandwidth, but the expert kernels for it
  do not exist: rejected for the release date. Spec #810 keeps the experts in trellis while it makes the model faster
  (its DFlash2 drafter in NVFP4, the round's kernels), and reconsiders NVFP4 experts at its end, with its measurements:
  they would take about 5.6 GiB more of the card and cut the room for conversations from about 2.9M to 1.3M tokens
  (estimate).
- **2.5 bits, Flash-Next's rate.** More experts would fit a smaller card, at a quality cost on every card.
- **4 bits on the 32 GB card.** It would need a second artifact for the smaller ones.
