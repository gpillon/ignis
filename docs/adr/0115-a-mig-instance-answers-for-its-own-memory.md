---
status: proposed
---

# A MIG instance answers for its own memory

The leaf reads a card's memory, name and processes from NVML before the CUDA context exists (GitHub #210),
through the handle of its PCI bus id, and the card class, the VRAM plan and the context measurement are made from
that reading. With MIG enabled the bus id names the physical card: its memory is every instance's, and an
unprivileged process, as in a container, may not read it at all. So on a card with MIG enabled the leaf asks the
instance the CUDA device runs on (`kernel/src/nvml_mig.h`):

- **The instance whose UUID is the device's**: `MIG-` and the 16 bytes the CUDA runtime reports for it, as NVML
  spells a MIG instance's UUID.
- **Else the only instance the process can see**, which is what a container is given, whatever UUID the runtime
  reported.
- **Else the physical card**, as before. A card without MIG, or a driver without the MIG queries, takes the path it
  took before.

An instance then takes the card class of its own memory, and the profile and the plan follow it. NVIDIA documents
MIG on the RTX PRO 6000 Blackwell, up to four instances; ignis has not run on one split this way.

## Considered Options

- **The free memory from `cudaMemGetInfo` on a MIG card.** It needs the context the plan is made before (GitHub
  #210), and the card class is read before any context too.
- **Refuse a card with MIG enabled.** A split card is a whole card to the process that runs on an instance, and a
  container sees nothing else.

## Consequences

- The choice is host code with no NVML types, held by `ignis_kernel_nvml_mig_test`, which needs no card. No MIG
  instance is on the development machine: the GPU profile runs the path a card without MIG takes.
