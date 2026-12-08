# The GPU profile on a whole spec's diff, after the tiers, the test diet, line tables and the CPU test suites: 8 minutes of build, 106 minutes on the card, 26 GB of target, and 56% of the card time in model loads, mostly first opens

- Kind: experiment
- Status: corrected
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: the GPU profile (`scripts/gpu-profile.ps1`, `mk/gpu-tests.txt`, `ignis-gpu-plan`) on Windows, RTX 5090, one
  worktree; the test build's profile (`Cargo.toml`) and the CPU test suites; CI's test shards
- Topic: harness-and-build
- Related: [#892](https://github.com/gpillon/ignis/issues/892), [#901](https://github.com/gpillon/ignis/issues/901),
  [#904](https://github.com/gpillon/ignis/issues/904), [#906](https://github.com/gpillon/ignis/issues/906),
  [#907](https://github.com/gpillon/ignis/issues/907), [#895](https://github.com/gpillon/ignis/issues/895),
  [#710](https://github.com/gpillon/ignis/issues/710), [#908](https://github.com/gpillon/ignis/issues/908),
  [#910](https://github.com/gpillon/ignis/issues/910), [#866](https://github.com/gpillon/ignis/issues/866)
- Superseded by: none
- Corrected by: [#710](https://github.com/gpillon/ignis/issues/710)
- Summary: Quick tier, every area touched: 500 s build, 106.4 min on the card, 145 binaries green, 26 GB target (0.11.3: 4 h 25 min, 158 GB). Loads take 56%, mostly first opens: same-binary repeats are 11.5 min.

## Question

0.11.3's release check (#866, 2026-12-07) held the card for 4 h 25 min, built its tests for about 22 minutes and
left a 158 GB target. Several changes landed together on 2026-12-08:

- the profile tiers (#892);
- the test diet (#901);
- the machine check before the lock (#904);
- line-table debuginfo for dev and test builds (#907);
- one CPU test executable per crate (#895);
- per-load timing (#710).

What does a profile cost after them, on a diff as wide as a spec's? Where does the remaining time go?

## Evidence

**Before.** 0.11.3's release check, 2026-12-07, worktree of #866's integration branch:

- The full profile was stopped after 93.7 min under the lock: CTest 17 min, Rust tests 76.6 min.
- A run limited to #866's areas took another 151.3 min, and a rerun of three tests about 20 min. The card total
  was about 4 h 25 min.
- The `cargo test` build took 21.8 min.
- The target held 158 GB: `deps` 116 GB, with 444 test executables (53 GB) and their pdbs.
- In the area-limited run, six files took 89 of the 151 minutes. `round_identity_gpu` alone took 2,573 s.

**After.** 2026-12-08, the quick tier (`make gpu-profile-quick`, base `main`) on the integration of the changes
above:

- **Diff.** It touches `Cargo.toml`, an unclaimed path, so every quick file ran: the same breadth as a spec that
  touches the engine's core.
- **Build.** Cold, `CARGO_INCREMENTAL=0`, the old debug directory deleted first (#907 renames every artifact).
  The `cargo test` build took 500.3 s.
- **Card.** The GPU stage took 6,385.7 s (106.4 min): 145 test binaries, 0 failures, no CTest (no kernel file
  in the diff).
- **Narrowed file.** `round_identity_gpu` took 371 s, against 2,573 s.
- **Full-tier cuts.** Each was checked once on the card against its old results:
  - vision speculative: 731 s to 552 s;
  - Flash-Next acceptance: 704 s to 434 s, with the remaining KLD rows identical.
- **Silent skip.** The only skip line in the run was a test that never ran on Flash-Next. It now loads Qwen4 and
  passes in 18 s.
- **Disk.** `target/x86_64-pc-windows-msvc/debug` was 26 GB after the run. This build did not yet have #895's
  CPU suites, which shrink a CPU-only test target's `deps` from 46.2 to 16.8 GB (448 to 254 test executables).
- **Loads.** The per-binary table (#710's load lines):
  - 467 loads that name a model; 184 repeat a configuration the same binary had loaded before; 52 repeat one an
    earlier binary loaded;
  - 61.7 min in load lines, 59.7 min once the trunk-placement line (inside the open line) is not counted twice: 56%
    of the 106.4 min;
  - the loads that repeat a configuration the same binary had loaded cost 11.5 min; those of a configuration an
    earlier binary loaded, 9.6 min; first loads of a configuration, the other 38.6 min;
  - (Corrected 2026-12-08, [#710](https://github.com/gpillon/ignis/issues/710): the first version read the table's
    total row as a binary and doubled the counts, to 934, 368 and 104, and did not split the seconds.)
  - one open: 29-36 s on Flash-Next, about 12.5 s on Qwen4, about 8.6 s on the 27B.
- **CI.** CI's longest Windows test shard went from 16 to 12 min with #895, one run each. The Linux shards went
  from 6-8 to 3-7 min.

The raw logs are local to the machine that ran them and are not in the repository.

## Finding

1. **Card time.** A spec-wide quick tier holds the card for about 1 h 47 min. 0.11.3's check, full profile plus a
   targeted rest, held it for 4 h 25 min. The quick tier leaves out the exhaustive full-tier files, so the two
   are not the same set; the full tier is for minor versions.
2. **Build time.** The test build went from about 22 min to about 8 min. Line tables (#907) and building only
   the tier's packages account for it. The two were not separated in this run.
3. **Disk.** The profile's target went from 158 GB to 26 GB.
4. **Next lever: the opens themselves.** Model loads are the largest single share of the card time, 56%. Most of
   it is a configuration's first load; repeats inside one binary are 11.5 min. So:
   - not reading the 36 GB Flash-Next expert store again at each open (#908) reaches every Flash-Next load;
   - sharing a load between a binary's tests (#710) saves at most the 11.5 min.

   (Corrected 2026-12-08, [#710](https://github.com/gpillon/ignis/issues/710): the first version ranked #710
   first, from the count of repeats, not their seconds.)
5. **The profile's sweep did not sweep (#906).** The build list spans two deps directories, so the sweep of the
   stale executables refused to run. It failed safe: the run went on and the target kept the files. (Fixed on
   2026-12-08 in 5fe875af: each deps directory is swept with its own reported paths.)

## Implications

- A spec's end-of-work check fits a morning, not a day. The full tier, about 4 h, is for minor versions.
- **Before the first build on a new profile setting,** delete the worktree's debug directory once.
  `CARGO_INCREMENTAL=0` keeps a GPU worktree's target from growing an incremental directory: one reached about
  180 GB on 2026-12-08. The measured runs set it on the command line; the profile scripts did not set it then.
- Work on the profile's speed should go to the engine's opens first (#908), then load sharing (#710).

## Limits and unknowns

- **Not apples to apples.**
  - The before and after runs are different sets of tests: full plus area-limited against quick.
  - The before run's machine was busier: builds and a full volume caused three environmental failures.
- **Single samples.** Every timing is one run. The CI shard times and #895's cold build pair are noisy.
- **Load share.** The split of load seconds reads the log's load lines in order; a line a test printed without a
  newline could shift a few seconds between loads.
- **No CTest.** The diff had no kernel file, so the run had no kernel build and no kernel tests; a kernel-touching
  spec adds both (882 s of kernel tests in an earlier minimal run).
- **#895's CPU suites** were not in the measured GPU build, so the profile's target after them was not measured.

## Follow-ups

- #908, #909: engine opens, first.
- #710: share a load between a binary's tests where the configuration repeats.
- #910: group the GPU test files, each still in a process of its own.
- #901: the remaining exhaustive files and the owner's decisions.
