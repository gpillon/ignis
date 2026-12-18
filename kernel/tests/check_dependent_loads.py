#!/usr/bin/env python3
"""GitHub #985: what a programmatic dependent reads of the launch before it, in its compiled code.

A kernel launched as a programmatic dependent reads what an earlier launch of the request writes
after its griddepcontrol.wait (SASS: ACQBULK), or before it where every launch that releases it has
that writer behind it. A load the compiler takes for a read-only one (SASS: LDG...CONSTANT: `__ldg`,
or a dereference of a `const ... *__restrict__` parameter) may be moved above the wait by ptxas, so
none of the kernels below may hold one where it reads such data. Their weights they read with
`__ldcs` (LDG.E.EF) or before the wait, so a .CONSTANT load on the checked side is the activations'.

  check_dependent_loads.py <cuobjdump> <the kernel leaf's build directory>

Reads the leaf's own objects, as built. An architecture below sm_90 compiles the wait to nothing
(pdl_launch.cuh) and is left out. Exits 1 with every offending load, or where a kernel is not found.
"""
import pathlib
import re
import subprocess
import sys

# (object file's stem, the kernel's name in its symbol, the side of the wait that reads the launch's output)
KERNELS = (
    ("fp8_linear.cu", "fp8_gemv_paired_sized_kernel", "after"),
    ("f6_linear.cu", "f6_gemv_kernel", "after"),
    ("shared_fp8.cu", "quantize_rows", "after"),
    ("moe_nvfp4_decode.cu", "nvfp4_decode_kernel", "before"),
)

OPCODE = re.compile(r"\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)")


def functions(sass):
    """Each function of a disassembly: (architecture, symbol, its opcodes in order)."""
    arch, name, ops = None, None, []
    for line in sass.splitlines():
        m = re.match(r"\s*arch = sm_(\d+)", line)
        if m:
            arch = int(m.group(1))
            continue
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            if name:
                yield arch_of, name, ops
            arch_of, name, ops = arch, m.group(1), []
            continue
        m = OPCODE.search(line)
        if m and name:
            ops.append(m.group(1))
    if name:
        yield arch_of, name, ops


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cuobjdump, build = sys.argv[1], pathlib.Path(sys.argv[2])
    problems = []
    for stem, kernel, side in KERNELS:
        objects = [p for p in build.rglob(stem + ".*") if p.suffix in (".obj", ".o")]
        checked = 0
        for obj in objects:
            run = subprocess.run([cuobjdump, "-sass", str(obj)], capture_output=True, text=True, errors="replace")
            if run.returncode != 0:
                problems.append(f"{obj}: cuobjdump failed: {run.stderr.strip()[:200]}")
                continue
            for arch, name, ops in functions(run.stdout):
                if kernel not in name or arch is None or arch < 90:
                    continue
                if not any(op.startswith("ACQBULK") for op in ops):
                    problems.append(f"{obj.name} {name}: no griddepcontrol.wait in a kernel launched as a dependent")
                    continue
                wait = next(i for i, op in enumerate(ops) if op.startswith("ACQBULK"))
                region = ops[wait:] if side == "after" else ops[:wait]
                loads = [op for op in region if op.startswith("LDG") and "CONSTANT" in op]
                checked += 1
                if loads:
                    problems.append(f"{obj.name} {name}: {len(loads)} read-only load(s) {side} the wait ({loads[0]})")
        if checked == 0:
            problems.append(f"{kernel}: not found in any {stem} object under {build}")
        else:
            print(f"{kernel}: {checked} kernel(s), no read-only load {side} the wait")
    for problem in problems:
        print("FAILED:", problem)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
