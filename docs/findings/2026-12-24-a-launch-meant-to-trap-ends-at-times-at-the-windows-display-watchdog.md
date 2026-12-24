# A launch meant to trap ends at times at the Windows display watchdog, its kernel's work stopped within 21 ms all the same

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: kernel leaf / the expert kernels' trap test (`test_moe_slot_trap`), RTX 5090, Windows 11, driver 610.88 (WDDM)
- Topic: host-and-gpu
- Related: [GitHub #1015](https://github.com/gpillon/ignis/issues/1015), [GitHub #913](https://github.com/gpillon/ignis/issues/913),
  [GitHub #424](https://github.com/gpillon/ignis/issues/424)
- Superseded by: none
- Summary: RTX 5090, WDDM: a launch meant to trap ended as error 702 at 6-8 s in 5 of 139 runs alone and 52 of 100 in a second leg, whose kernel's ticket counter stopped within 21 ms either way: inferred, a trap the driver did not report.

## Question

`ignis_kernel_moe_slot_trap_qwen4_decode-selected_test` launches the expert
decode kernel on a slot with no record and expects its `__trap()`,
`cudaErrorLaunchFailure` (719). Now and then the launch ends with
`cudaErrorLaunchTimeout` (702) instead. Does the kernel run long before its
trap, is the card still recovering from the case before, or is it something
else?

## Evidence

Every run is a process of its own, under the GPU lock, on `main` at
`455916bf8` with the time from the launch to the error added to the test's
`trap (...)` line. The times and errors below are read from those lines. A leg
is a loop that starts the executable again as soon as it exits, 900 s at most:

    make gpu-run CMD='<loop> kernel/build/tests/ignis_kernel_moe_slot_trap_qwen4_test.exe decode-selected'

| Leg | Runs | 719 | 702 | 719 after, ms | 702 after, ms |
|---|---|---|---|---|---|
| the case alone, back to back | 139 | 134 | 5 | median 58, max 86 | 7,366-8,133 |
| the Flash-Next set's case, then this one, as CTest orders them | 100 | 48 | 52 | median 56, max 108 | 6,301-7,864 |

No run ended between 108 ms and 6.3 s. The five of the first leg stood
alone: the run after each trapped as usual. The 52 of the second came in two
episodes, 49 runs in a row (02:03:38 to 02:09:50) and 3 in a row, and split
evenly between the two sets (26 and 26).

The second leg looped over a throwaway copy of the test, built once for each
set and not kept in the repository. The copy allocates the op's workspace with
`cudaHostAlloc(..., cudaHostAllocMapped)` in place of device memory; the
workspace's first word is the kernel's ticket counter. A host thread started
just before the launch reads that word every millisecond and prints each new
value with its time. Each of the grid's thread blocks takes a ticket, then a
second one just before it reads its slot, where the trap is. The probe sees the
counter alone: not the trap, nor whether a block is halted.

| Ended with | Tickets taken, min / median / max | Counter last moved |
|---|---|---|
| 719 | 532 / 552 / 680 | within 21 ms |
| 702 | 508 / 579 / 612 | within 21 ms |

The Windows event log holds one event 153 of `nvlddmkm` a run
(`Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='nvlddmkm'}`,
matched in order to the runs of the first leg). It comes a median 0.4 s after
the process starts on a run that ends with 719, though 2.5 s or more on a few,
and 1.8 to 2.6 s after on four of the five that end with 702 (the fifth's
process was slow to start). The event of the run before came at its usual time
on all five.

Read in `kernel/src/moe_decode.cu`: before the trap the kernel lists the call's
experts and takes two tickets, and on the missing-slot case it has no loop that
waits. In both legs the case ran 2 tokens, below the selected route's 3
(`kSelectedMinTokens`), so it launched the register kernel.

A third leg ran another throwaway copy, which launches a kernel that spins
without a fault (`while (*p == 0) {}` on a volatile device word, one thread
block) just before the op, on the same stream. The card was not reset: the
launch ran 9.6 minutes, until its process was killed (the time is from the
leg's start and the kill; the run itself printed nothing).

Earlier outputs of the test hold the same ending on the Flash-Next set's
`decode-nan-registers` case: once in 50 runs of a loop over every mode on
2026-10-31 (GitHub #424), and in CTest's stage of `make gpu-profile` on
2026-11-18 and 2026-11-23, each 7 to 8.5 s for the whole process.

## Finding

Observed: some launches meant to trap end with 702 after 6 to 8 s. In the
second leg the kernel's ticket counter stops within 21 ms of the launch on
those as on the ones that end with 719, at counts in the same range. In the
first leg the driver's event for the run before came at its usual time.

Inferred, not observed: the trap happens on a 702 run too, and the driver does
not report it. The watchdog finds the halted launch at its 2 s limit, the reset
takes about 5 s more, and the process is told of a timeout. Neither a kernel
that runs long nor a card still recovering fits the counters and the event
times. The spinning kernel suggests why the watchdog acts on this one: a
running kernel can be preempted for the display, a halted one cannot.

## Implications

- A 702 from a launch meant to trap does not show a missing trap, and is not
  proof of the trap either: another fault that halts the kernel, such as an
  out-of-bounds access, could go unreported the same way.
- `test_moe_slot_trap`, and the trap modes of `test_moe_nvfp4_decode`, read
  the launch's end by one rule (`kernel/tests/moe_trap_verdict.h`):
  - 719 passes;
  - 702 on a card with a run time limit is named as a watchdog reset, and the
    mode runs once more in a new process, which must end with 719. That covers
    a reset that stands alone. In an episode the second run is reset too and
    the test fails, saying so: run it again later;
  - a kernel that never traps fails the test however it ends: one that
    completes, or faults with another error, fails at once with no second run;
    one that hangs without a reset never returns, and CTest's timeout fails
    it; one that is reset both times fails as above.
- A trap missing only now and then can still pass, if the first run ends with
  702 for another cause and the second traps.
- The rule's own test, `ignis_kernel_moe_trap_verdict_test`, needs no card. No
  CI job runs CTest executables: it runs with the op tests.
- The selected route's cases now run 3 tokens, so by the op's condition they
  launch its own kernel. All six end with 719, as the other 35 trap cases do
  (`ctest --test-dir kernel/build -R "moe_slot_trap|moe_nvfp4_decode_trap" -V`,
  one pass, none reset).
- No kernel changes.

## Limits and unknowns

- What starts and ends an episode is unknown. Other work ran on the host
  during both legs.
- The second leg changed the workspace's memory as well as the order, so its
  higher rate is not evidence that the order matters.
- No run that ended with a real 702 has gone through the test's second run:
  only a dry run of it was made.
- Linux was not run, and no run there is planned. A card there with no display
  has no run time limit (`cudaDevAttrKernelExecTimeout` is 0), and the test
  reads 702 as a failure on it, as before.

## Follow-ups

None planned.
