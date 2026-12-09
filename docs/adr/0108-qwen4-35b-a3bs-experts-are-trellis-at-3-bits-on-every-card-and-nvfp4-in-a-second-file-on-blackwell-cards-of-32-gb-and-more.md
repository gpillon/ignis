---
status: accepted
---

# Qwen4-35B-A3B's experts are trellis at 3 bits on every card, and NVFP4 in a second file on Blackwell cards of 32 GB and more

Qwen4-35B-A3B has Flash-Next's architecture at smaller dimensions. Its routed experts come in two files of the one
model, each with its catalog id, and a file's **expert format** is read from the file, never configured; everything
else in the two files is the same bytes, the DFlash2 drafter a file beside the trellis one and a part of the NVFP4
one.

- **Trellis at 3 bits on every class the model loads on** (`qwen4-35b-a3b-trellis-3bpw`): ADR 0044's code at a mean
  of 3 bits per weight, one artifact for every card. A 32 or 24 GB card holds every expert; a 16 or 12 GB card of any
  generation keeps the least used in host RAM, as Flash-Next does, pinning 12.1 GB more.
- **NVFP4 on Blackwell cards of 32 GB and more** (`qwen4-35b-a3b-nvfp4`): the experts of a published, calibrated
  checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`, made with NVIDIA's Model Optimizer), at the revision
  `docs/formats/flash-next-layout.md` §15.1 pins, never our own calibration. Only Blackwell has the FP4 tensor
  cores, so another generation is refused by name.
  - A prompt chunk multiplies them on FP4 activations, quantized once per layer and side by the checkpoint's static
    scale, at eight times the 16-bit rate: the experts were the largest item of a long prompt's first token.
  - A written row, decode or verify, multiplies them on 16-bit activations at every width, so a row's result does
    not depend on how many rows share its round (ADR 0056), and writing is bound by the bytes it reads anyway.
  - Its experts, about 6 GB more than trellis, offload as trellis ones do (ADR 0054, #864): those the card cannot
    hold stay in host RAM, the cache a fixed part and an LRU, the ring two layers of the NVFP4 records outside the
    fixed part, the shortfall paid as the context priority says (ADR 0063). The kernels read their records through
    the residency's slot table, so the residency needed no NVFP4 route of its own. The cache's floor is the
    family's, the trellis file's; below it the refusal also names the trellis id.
  - The MTP head keeps its trellis experts in both files, so drafting answers alike whichever file runs.
- **Each card's file, the owner's choice.** `qwen4-35b-a3b` answers with the trellis file on every card older than
  Blackwell and with the NVFP4 file on a Blackwell card of 32 GB or more, for the numbers below. A Blackwell card
  below 32 GB keeps the trellis file until both files are measured on its class.
- **The default on Blackwell cards of 32 GB and more.** The family name `qwen4-35b-a3b` answers there with the NVFP4
  file, measured on the RTX 5090: a prompt's first token 15-18% sooner from 8,192 tokens up in every drafting arm,
  writing within -3 to +4%, the written tokens nearer BF16 and the prompt's further, and half the KV room or less,
  about a million tokens at a context of 983,040. The other file stays loadable by its id. Below that class the
  family name answers with the trellis file and the NVFP4 file loads by its path, offloaded (#864); on another
  generation the trellis file is the only one.

## Considered Options

- **2.5 bits, Flash-Next's rate.** More experts would fit a smaller card, at a quality cost on every card.
- **4-bit trellis on the 32 GB card.** A second file without the FP4 tensor cores' rate.
- **FP4 activations for written rows.** Writing is bound by the bytes it reads, so they would buy little. FP8 or
  8-bit integer activations come next only if 16-bit writing measures slower than trellis, the owner choosing with
  the numbers.
- **An NVFP4 MTP head.** NVFP4 writing measured 1-4% faster than trellis writing, too little for a second head:
  not made, on the owner's word.
- **NVFP4 experts on the device only.** Taken first (#847) while no route read them from the host; the expert
  residency spec's slot table reads them as it reads trellis ones (#864).
- **NVFP4 for the dense matrices.** They stay the trellis file's FP8, byte for byte.
