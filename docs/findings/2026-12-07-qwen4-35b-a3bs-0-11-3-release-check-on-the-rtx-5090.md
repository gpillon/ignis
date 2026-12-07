# Qwen4-35B-A3B's 0.11.3 release check on the RTX 5090: the default build writes the beta's bits, a prompt's first token 9-16% sooner, and the speed options take a 65,536-token prompt on to 4.19 s

- Kind: experiment
- Status: current
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: Qwen4-35B-A3B served on the RTX 5090, 866-integration at `f07f240d` (0.11.3's engine: the commits after it
  change how the metrics are stored, the guide and tests, no kernel and no scheduling) against 0.11.3-beta.1
  (`a7380f33`) and 0.11.3-alpha.1; its KLD against BF16; the drafting suite and the GPU profile on the same tree
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/866, https://github.com/gpillon/ignis/issues/883,
  https://github.com/gpillon/ignis/issues/886, https://github.com/gpillon/ignis/issues/880,
  https://github.com/gpillon/ignis/issues/881, https://github.com/gpillon/ignis/issues/882,
  https://github.com/gpillon/ignis/issues/890,
  [the wave served](2026-12-07-qwen4-35b-a3bs-first-wave-of-0-11-3-served-on-the-rtx-5090.md),
  [the beta's quality baseline](2026-12-07-qwen4-35b-a3bs-quality-baseline-of-the-writing-route-on-the-0-11-3-beta.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B, 0.11.3 against its beta: same KLD to the last digit, answers identical, a prompt's first token 9-16% sooner; `--speed-options on` 65K 5.00 -> 4.19 s (MTP), short prompts 20-36% later

## Question

Is the tree 0.11.3 is cut from ready: does its default build write the beta's bits, how much sooner and faster is it
than the beta and the alpha served on the RTX 5090, what do the speed options (#886: #880's FP8 prompt activations and
#881's six-bit dense decode) add and cost together, and does the GPU profile pass? #883's acceptance asks for this.

## Evidence

**Served** (`ignis-bench qwen4-compare`, #811's command, under the GPU lock): the `.ninfer` artifact, the whole card, two
starts a build, mirrored. Beta against the tree 16:38-17:34Z, alpha against the tree 17:34-17:48Z. "Sooner" and
"faster" are outside the spread of the starts; the bench's own words.

Beta (`a7380f33`) against the tree, the default build:

| measure | MTP head | DFlash2 |
|---|--:|--:|
| writing, 1 request (code / JSON / conversation / prose) | +7.7 / +7.9 / +7.4 / +9.4%, within the beta's 12-13% spread | -0.1 / +0.6 / +1.9 / +2.7% |
| writing, 2-4 requests at once | +5.6 to +8.7%, within the beta's 10-14% spread | -0.9 to +0.6% |
| first token, 8,192 tokens, 1 request / 4 at once | -14.1 / -14.3% | -10.3 / -9.5% |
| first token, 65,536 tokens | -10.6% (5.59 -> 5.00 s), within 14.1% | -9.0% (5.33 -> 4.85 s) |
| agent requests: first token / sent again, prompts reused | -13.2% / -10.9% | -9.7% / -9.5% |

With no drafting, the first token: 8,192 tokens -16.2% (one request) and -15.4% (four), 65,536 tokens -14.8% (5.47 ->
4.66 s), agent requests -11.8%. Its writing rows' starts were 14-24% apart and give no reading; the wave's quiet pair
measured +4.4 to +5.0% there ([its finding](2026-12-07-qwen4-35b-a3bs-first-wave-of-0-11-3-served-on-the-rtx-5090.md)).

Alpha (0.11.3-alpha.1) against the tree: writing +43 to +49% one request at a time and +38 to +43% four at once, a
prompt's first token -40.7 to -43.0%, with no drafting and with the MTP head.

**`--speed-options on`** against the same tree's default build, same run:

| measure | MTP head | DFlash2 |
|---|--:|--:|
| writing, 1 request | +3.1 to +4.5% | -2.1% (code) to +3.3% |
| writing, 2-4 requests at once | -1.2 to +4.2% | -0.4 to +12.0% |
| agent requests, writing | +7.5 to +9.3%, within the starts' 12% spread | +3.6 to +7.4% |
| first token, 8,192 tokens | -11.4% | -4.7% |
| first token, 65,536 tokens | -16.2% (5.00 -> 4.19 s) | -6.3% (4.85 -> 4.54 s) |
| first token, agent requests | -14.1% | -5.5% |
| first token of a short prompt | +28.9% (44 -> 57 ms) | +20.2% |

**Answers**, each request alone at temperature 0: the tree equal to the beta, 50 of 50, in each drafting arm; drafted
equal to undrafted, 50 of 50, for the default build and with the speed options, in each arm. The drafting suite
(`flash_next_speculative_gpu`, ADR 0056) on Qwen4-35B-A3B: 21 of 21 with the default build, 21 of 21 with the speed
options (`IGNIS_TEST_SPEED_OPTIONS=on`).

**The two rows asked of the gate:** the MTP head's window at 3 drafts against 2, the default build: -1 to -2% at one
request, -3 to -8% at two to four. DFlash2's row budget at 16 against 8: -3.3/-4.5% at two requests (t=0/t=1), -6.0/
-11.7% at three, -7.4/-9.1% at four.

**KLD against BF16** (`qwen4_kld`, 197,440 positions, the beta's baseline in
[its finding](2026-12-07-qwen4-35b-a3bs-quality-baseline-of-the-writing-route-on-the-0-11-3-beta.md)):

| cell | beta | the tree, default | the tree, speed options |
|---|--:|--:|--:|
| prompt route, `hq-e8-2b` KV | 0.058110 / top-1 0.91064 | 0.058110 / 0.91064 | 0.061807 / 0.90689 (1.064x, -0.38) |
| writing route at four lanes, `hq-e8-2b` KV | 0.063671 / top-1 0.90625 | 0.063671 / 0.90625 | 0.064929 / 0.90519 (1.020x, -0.11) |

With both speed options on, the prompt route passes the 1.05x limit: 2,048-token prose (1.139x) and 8,192-token code
(1.107x) go past 1.10x, and 2,048-token Chinese and English lose 1.00 and 0.81 top-1 points. #880's option alone was
1.046x there ([its finding](2026-12-07-qwen4-35b-a3bs-dense-prompt-matrices-on-fp8-activations.md)), so the six-bit
form adds to it on a prompt; the writing route is #881's price alone.

**GPU profile** on the tree: CTest 248 of 248; the full Rust sweep through `ignis-artifact`, `ignis-bench` and
`ignis-core` up to `host_arena_gpu`, green; then, the rest cut to the binaries whose areas #866 touched (128: the
Flash-Next engine and Qwen4-35B-A3B, the 27B's shared kernels and step, MTP, DFlash2, prefill, model load, VRAM plan,
KV tiers, the server's canaries), left out: image generation, the pointing and readout-decision tests, n-gram, speech,
the vision tests beyond one canary a path. Five binaries failed, none in what #866 changed:
- `flash_next_serving_gpu`: two plans' budgets 256 KiB apart (29,843,910,656 against 29,843,648,512 bytes), the card's
  free reading moving between them; the test asserts them equal.
- `kv_disk_contention_gpu` ("a spill lost work") and `live_move_contention_gpu` (the KV-disk leg: "the run went idle
  first"): their KV-disk files on a volume with 10.9 GB free, short of the 8 GiB tier and its margin. Run again with
  the files on a volume with 70 GB free: no work lost, but A2 did not go to the disk (`kv_disk_contention_gpu`), and
  the KV-disk move outlasted the baseline's window, 1,249 steps against 799 (`live_move_contention_gpu`), the volume
  being written by builds (#897).
- `vram_reload_gpu`: the 27B's mixed reload planned 16,346 pages against 16,165 cold, 1.1% apart against 1% (#708,
  #732).
- `vram_reload_lanes_gpu`, four lanes of DFlash2 on the 27B: a reload adds back 491,724,800 bytes against 479,862,784
  held after the teardown, 11.9 MB over the 4 MiB bound (#731's family). The one-lane case passed, 0 bytes over.

## Finding

- 0.11.3's default build writes the beta's bits: the KLD equal to the last digit on both routes, the answers equal.
- Against the beta it brings a prompt's first token 9-16% sooner with every drafter, and writes up to 2.7% faster with
  DFlash2; the MTP head's writing gain (+6 to +9%) is inside the beta's spread here, the wave's quiet pair measured
  +1.4 to +2.6%.
- Against the alpha it writes 38-49% faster and brings the first token 40-43% sooner.
- The speed options together add up to 16% on a long prompt's first token and 3-4.5% on writing with the MTP head,
  at 1.064x the prompt's KLD, past the 1.05x limit, and 1.020x the writing's;
  they cost a short prompt 20-36% of its first token (44 -> 57 ms), which no single option's bench showed (#898).
- Neither row the gate measured is worth taking: the MTP window stays at 2 drafts and DFlash2's budget at 8 rows.

## Implications

- 0.11.3 ships the default build; the speed options stay off, the owner's choice with both prices measured (the
  guide's [speed options page](../user/configuration/speed-options.md)).
- A short prompt's first token is where the speed options lose: a ticket finds which of the two costs it (each
  chunk's six-bit matrices widened back to 8 bits is the suspect) before either becomes a default.

## Limits and unknowns

- Two starts a build, one run; the beta's MTP arm and the no-drafting arm's writing rows were too spread to read.
- The speed options' KLD together is measured on the default `hq-e8-2b` KV only; each option's own finding has both KV
  formats.
- The GPU profile left out the areas listed above; they did not run for 0.11.3.
- Only the RTX 5090; the `.ninfer` artifact, not the `.ignis` one.

## Follow-ups

- #889: a faster six-bit kernel, toward the 22% the bytes allow.
- #892: the GPU profile's quick tier, chosen by the diff's areas; #895: one test executable per crate.
- #708, #731, #732: the reload tests' fragility, tonight's numbers added; #896: the budget test; #897: the KV-disk
  contention tests and #840.
- #898: the speed options' short-prompt cost; #899: #890's replay against the served 16 rows; #900: the reviews'
  leftovers.
