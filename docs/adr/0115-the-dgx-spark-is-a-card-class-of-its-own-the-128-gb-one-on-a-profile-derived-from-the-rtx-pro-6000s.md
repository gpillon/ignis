---
status: accepted
---

# The DGX Spark is a card class of its own, the 128 GB one, on a profile derived from the RTX PRO 6000's

The DGX Spark (GB10 Grace Blackwell: 128 GB of unified LPDDR5x shared by CPU and GPU,
sm_121) runs ignis, built natively for aarch64 with the kernel leaf for `120a;121a` —
one binary carrying both the RTX Blackwell kernels and the Spark's, every Blackwell
optimization intact. Its total memory, 120.8 GiB as the CUDA runtime reads it, is the
128 GB card class (112 to 144 GiB), and `--profile auto` resolves `dgx-spark` on it: a
profile derived from `rtxpro6000`'s values, with nothing of them measured on a Spark.
The port guide asks for the first measurement on real hardware before any of those
values is defended, and for a unified-memory memory plan — the device and the host are
one pool, and today's plan still treats them as two — owed with that measurement.

Two things on the Spark's road to a start are not the RTX cards':

- **NVML has no memory figure for the unified pool** (`nvmlDeviceGetMemoryInfo` answers
  not supported; `nvidia-smi` shows N/A). Where NVML cannot read the total, the leaf
  reads the same pool with `cudaMemGetInfo` and says so once: the plan's free memory,
  the card class and the context measurement all read through it. Unlike NVML's figure,
  it counts the caller's own context as used, and its first call makes the process's
  primary context; the plan's add-back of the context then measures nothing to add, or
  the small residue the first device's stream and event add beyond it, which is the
  consistent reading, the context already counted by the first reading. Where the
  measurement read no lower the plan charges its `CUDA_CONTEXT_BYTES` constant
  instead — some 260 MiB over the Spark's real context, which NVML's per-process
  figure (one query that does work on the Spark) reads at ~170 MiB: a plan smaller
  than the card serves, never a refused one, and the deviation is accepted for the
  minimal port.
- **The Spark's compute capability is 12.1**, which the `121a` kernels serve: the
  architecture-specific instructions the leaf uses — block-scaled FP4 MMA, TMA bulk
  tensor copies and `setmaxnreg` — compile for `sm_121a` and run on it.

## Considered Options

- **Extending the 96 GB class's bound to cover 120.8 GiB:** rejected. No RTX card
  reports above 104 GiB, so the extension would exist for the Spark alone, and the
  Spark would inherit a profile named for another machine's card. A class of its own
  names what it is, and its profile is free to diverge once a Spark is measured.
- **No class; the operator names `IGNIS_PROFILE`:** rejected. `--profile auto` is the
  default, and a machine ignis runs on should not need an environment variable to
  start. The refusal stays for totals of no class.
- **A unified-memory memory plan now:** deferred. The guide's own argument is that the
  first measurement on real hardware settles more than further reasoning; the plan's
  two-pool assumption costs copies, not correctness, on a Spark, and the class and
  profile above are what a measurement needs first.
