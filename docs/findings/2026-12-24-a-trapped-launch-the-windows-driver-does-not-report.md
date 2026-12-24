# A trapped launch the Windows driver does not report ends at the display watchdog

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: kernel leaf / the expert kernels' trap test (`test_moe_slot_trap`), RTX 5090, Windows 11, driver 610.88 (WDDM)
- Topic: host-and-gpu
- Related: [GitHub #1015](https://github.com/gpillon/ignis/issues/1015), [GitHub #913](https://github.com/gpillon/ignis/issues/913),
  [GitHub #424](https://github.com/gpillon/ignis/issues/424)
- Superseded by: none
- Summary: RTX 5090, WDDM: a kernel that traps halts within 21 ms, but the driver at times never reports it and the watchdog ends it at 6-8 s as error 702: 5 of 139 runs alone, 52 of 100 in two episodes of a second leg.

## Question

`ignis_kernel_moe_slot_trap_qwen4_decode-selected_test` launches the expert
decode kernel on a slot with no record and expects its `__trap()`,
`cudaErrorLaunchFailure` (719). Now and then the launch ends with
`cudaErrorLaunchTimeout` (702) instead. Does the kernel run long before its
trap, is the card still recovering from the case before, or is it something
else?

## Evidence

Every run is a process of its own, under the GPU lock, on `main` at
`455916bf8` with the time from the launch to the error added to the test.

| Leg | Runs | 719 | 702 | 719 after, ms | 702 after, ms |
|---|---|---|---|---|---|
| the case alone, back to back | 139 | 134 | 5 | median 58, max 86 | 7,366-8,133 |
| the Flash-Next set's case, then this one, as CTest orders them | 100 | 48 | 52 | median 56, max 108 | 6,301-7,864 |

No run ended between 108 ms and 6.3 s. The five of the first leg stood
alone: the run after each trapped as usual. The 52 of the second came in two
episodes, 49 runs in a row (02:03:38 to 02:09:50) and 3 in a row, and split
evenly between the two sets (26 and 26).

The second leg ran a throwaway copy of the test with the op's workspace in
page-locked host memory, so the host could read the kernel's ticket counter
while the launch was stuck. Each of the grid's thread blocks takes a ticket,
then a second one just before it reads its slot, where the trap is.

| Ended with | Tickets taken, min / median / max | Counter last moved |
|---|---|---|
| 719 | 532 / 552 / 680 | within 21 ms |
| 702 | 508 / 579 / 612 | within 21 ms |

The Windows event log (`nvlddmkm`, event 153) holds one event a run. In the
first leg it comes a median 0.4 s after the process starts on a run that ends
with 719, though 2.5 s or more on a few, and 1.8 to 2.6 s after on four of the
five that end with 702 (the fifth's process was slow to start). The event of the run before came at its
usual time on all five.

Before the trap the kernel lists the call's experts and takes two tickets:
on the missing-slot case it has no loop that waits. The case also runs at 2
tokens, below the selected route's 3 (`kSelectedMinTokens`), so it launches
the register kernel.

A kernel that spins without a fault (one thread block, launched in the same
test in place of the trap) was not reset: it ran 9.6 minutes until its
process was killed.

Earlier logs hold the same ending on the Flash-Next set's
`decode-nan-registers` case: once in 50 runs on 2026-10-31, and in the GPU
profiles of 2026-11-18 and 2026-11-23, each at 7 to 8.5 s.

## Finding

Observed: the kernel gets to its trap and stops as fast on a run that ends
with 702 as on one that ends with 719. The previous case's recovery was over
in both.

Inferred: the trap happens, and the driver does not report it. The watchdog
finds the halted launch at its 2 s limit, the reset takes about 5 s more, and
the process is told of a timeout. Neither a kernel that runs long nor a card
still recovering fits the counters and the event times. The spinning kernel
suggests why the watchdog acts on this one: a running kernel can be
preempted for the display, a halted one cannot.

## Implications

- A 702 from a launch meant to trap is not a missing trap: a kernel that does
  not trap completes. It is not proof of the trap either: another fault that
  halts the kernel, such as an out-of-bounds access, could go unreported the
  same way.
- `test_moe_slot_trap` therefore names a watchdog reset, runs the mode once
  more in a new process, and passes only if that one traps. That covers a
  reset that stands alone. In an episode the second run is reset too and the
  test fails, saying so: run it again later.
- No kernel changes.

## Limits and unknowns

- What starts and ends an episode is unknown. Other work ran on the host
  during both legs.
- The second leg changed the workspace's memory as well as the order, so its
  higher rate is not evidence that the order matters.
- Linux was not run. A card there with no display has no run time limit
  (`cudaDevAttrKernelExecTimeout` is 0), and the test reads 702 as a failure
  on it, as before.

## Follow-ups

None planned.
