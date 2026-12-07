# Qwen4-35B-A3B's first wave of 0.11.3 served on the RTX 5090: a 65,536-token prompt's first token 10.7% sooner with the same bits and 22% sooner with the FP8 prompt activations, a token written up to 5% faster

- Kind: experiment
- Status: current
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: Qwen4-35B-A3B served on the RTX 5090 (#811's bench), and the kernel-level measurements of #856 (no residency
  step on a device-only load), #874 (dense FP8 GEMVs as programmatic dependents), #878 (a prompt chunk as one
  captured graph), #879 (the hyper-connection mix's prompt route) and #880 (FP8 prompt activations)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/866, https://github.com/gpillon/ignis/issues/856,
  https://github.com/gpillon/ignis/issues/874, https://github.com/gpillon/ignis/issues/878,
  https://github.com/gpillon/ignis/issues/879, https://github.com/gpillon/ignis/issues/880,
  https://github.com/gpillon/ignis/issues/811,
  [the budget the wave was cut on](2026-12-07-qwen4-35b-a3bs-written-token-and-prompt-by-stage-on-the-0-11-3-beta.md),
  [#874's GEMVs](2026-12-07-qwen4-35b-a3bs-dense-fp8-gemvs-as-programmatic-dependents.md),
  [#878's graphs](2026-12-07-qwen4-35b-a3bs-prompt-chunk-as-one-captured-graph.md),
  [#880's activations](2026-12-07-qwen4-35b-a3bs-dense-prompt-matrices-on-fp8-activations.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B served: #856, #874, #878 and #879 take a 65,536-token prompt's first token from 5.19 to 4.63 s (-10.7%), an 8K one's -11.8%, writing 4.4-5.0% faster undrafted, same bits; #880's option: 4.04 s

## Question

What do the same-bits tickets of #866's first wave (#856, #874, #878, #879) give Qwen4-35B-A3B served on the RTX
5090, a token written and a prompt's first token, with each drafter; what does #880's option add on top; and what did
each ticket measure at the kernel level? #856's and #879's acceptance asks a finding to carry their numbers: this is
it.

## Evidence

**Served** (#811's scripted command, `ignis-bench qwen4-compare`, run by the coordinator under the GPU lock):
Qwen4-35B-A3B's `.ninfer` artifact, the whole RTX 5090, two starts a build, mirrored. Baseline in both pairs:
866-integration at `f3dd0698` (wave 1). A positive writing figure is faster; a negative first-token figure is sooner.

Pair 1 (2026-12-07 13:13-13:29Z, [#866's comment](https://github.com/gpillon/ignis/issues/866#issuecomment-7483594500)),
candidate `d80b6c64`: #878, #874 and #856.

| measure | no drafting | MTP head | DFlash2 |
|---|--:|--:|--:|
| writing, 1 request (code / JSON / conversation / prose) | +4.2 / +3.5 / +3.5 / +4.1% | +2.0 / +1.3 / +2.4 / +2.0% | +1.6 / +1.7 / +2.3 / +0.9% |
| writing, 4 requests at once (t=0 / t=1) | +0.1 / -0.3% | -0.5 / -0.6% | +1.4 / +1.9% |
| first token, 8,192 tokens, 1 request | -6.9% | -6.8% | -4.5% |
| first token, 65,536 tokens | -8.1% | -5.6% | -2.5% |
| agent requests: writing t=0 / first token | +5.1% / -7.9% | +1.5% / -7.6% | +1.8% / -2.9% |

Pair 2 (2026-12-07 14:08-14:29Z, [#866's comment](https://github.com/gpillon/ignis/issues/866#issuecomment-7485191410), a
quiet card, no run void), candidate `58cf5dc1`: #878, #874, #856 and #879, #880's option off.

| measure | no drafting | MTP head | DFlash2 |
|---|--:|--:|--:|
| writing, 1 request (code / JSON / conversation / prose) | +4.8 / +5.0 / +4.9 / +4.4% | +1.4 / +1.5 / +2.2 / +2.6% | -0.1 / +0.4 / +0.8 / +1.1% |
| writing, 4 requests at once (t=0 / t=1) | +0.6 / 0.0% | -3.2% (spread 6.9%) / +0.2% | +0.4 / +0.1% |
| first token, 8,192 tokens, 1 request / 4 at once | -11.8 / -12.0% | -11.6 / -11.8% | -10.3 / -10.0% |
| first token, 65,536 tokens | -10.7% (5.189 -> 4.632 s) | -10.6% | -8.9% |
| agent requests: writing t=0 / first token | +4.4% / -11.4% | +1.8% / -11.3% | +0.6% / -9.4% |

In both pairs the answers were identical everywhere (25 of 25, 50 of 50; drafted equal to undrafted, 50 of 50).

#880's option in pair 2, `58cf5dc1` exact against the same build with `--model-prefill-dense-activations fp8`, no
drafting: the first token of 8,192 tokens -11.3% (one request) and -12.7% (four at once), of 65,536 tokens -12.3%
(4.602 -> 4.038 s), of the agent requests -12.2%; writing unchanged; 34 of 50 answers equal to the exact build's, the
long prompts' and the agent requests' differing. Its quality price is #880's finding.

**Kernel level**, on the RTX 5090:

- #856 (`1856f6fc`): #839's knock-out, rebuilt, 3 x 50 rounds: with the residency step gone from a device-only load,
  a round's 40 MoE sublayers take about 120, 60 and 135 us less at 1, 3 and 8 rows, of rounds of 2.2, 2.8 and
  4.35 ms. `crates/core/tests/qwen4_fixed_slots_gpu.rs` held the logits and tokens equal over 5 prompt chunks, 16
  plain rounds and 8 MTP verify rounds, the fixed load counting no expert-cache hit or miss.
- #879 (`88dcf150`): the hyper-connection mix's prompt route from 65 rows, its kernel bench at 2,048 rows, us a mix:
  Qwen4-35B-A3B 264 -> 210, after an inject 330 -> 217, after the combine 400 -> 295; Flash-Next 400 -> 278,
  482 -> 294, 567 -> 389. At 65 rows, where the route starts: 72 -> 59 and 91 -> 72. Launches a wave: 5 -> 3. The
  commit's own run gives, after an inject, 314 -> 218 (Qwen4-35B-A3B) and 488 -> 296 (Flash-Next). About 8 ms of a
  2,048-token chunk on Qwen4-35B-A3B, 18 ms on Flash-Next. Same bits as the route of before (`hc_test`,
  `hc_qwen4_test`, 9 to 2,048 rows, graph replay included).
- #874: [its finding](2026-12-07-qwen4-35b-a3bs-dense-fp8-gemvs-as-programmatic-dependents.md) (dense decode GEMV
  chains 3.0-3.9% shorter at 1-8 rows as dependents, 0.2-8.7% more with the early release, some kinds slower at 6-8
  rows).
- #878: [its finding](2026-12-07-qwen4-35b-a3bs-prompt-chunk-as-one-captured-graph.md): a later chunk's span 468.0 ->
  459.2 ms (every expert on the card), 630.1 -> 595.3 ms (a 6 GiB cache), 1,539.9 -> 1,422.2 ms (Flash-Next), in a
  test process; one exec a shape (a prompt's first chunk, its later ones), at most 16 MiB measured, against the VRAM
  plan's `prefill_graphs` line.
- #880: [its finding](2026-12-07-qwen4-35b-a3bs-dense-prompt-matrices-on-fp8-activations.md): the five wide dense
  projections of a 2,048-token chunk 33.3 -> 12.4 ms, 20.8 ms less a chunk.
- #881 (`model.dense_six_bit`, an option, off): its bench's dense decode GEMVs 10% shorter at 1-3 rows, 12% at 4, the
  same at 8. Its KLD against the original model, relative to the 8-bit load's, passes the whole-set rule on all four
  legs: the prompt route 1.020x (top-1 -0.13 points) on `hq-e8-2b` KV and 1.024x (-0.18) on BF16 KV, decode on 4
  lanes 1.020x (-0.11) and 1.022x (-0.12); per domain, top-1 loses more than 0.5 points on 2,048-token English
  (-0.71) and Chinese (-0.62) prompts (the prompt route, both KV formats) and on prose written on BF16 KV (-0.66).
  Served: not measured.

## Finding

Observed:

- With the same bits, the wave brings Qwen4-35B-A3B's prompt 10-12% sooner on the RTX 5090: 8,192 tokens -11.8%
  undrafted (-10.3% with DFlash2), 65,536 tokens 5.19 -> 4.63 s (-10.7%), the agent requests' first token -11.4%.
  From pair 1 to pair 2, which adds #879 alone, the undrafted first token's gain grows by 4.9 points at 8,192 tokens
  and by 2.6 at 65,536.
- A token written alone is 4.4-5.0% faster with no drafting, 1.4-2.6% with the MTP head and within 1.1% with DFlash2;
  four requests at once move within the spread.
- #880's option takes the 65K prompt on to 4.04 s, 22% below wave 1, and moves bits as its finding says.

Inferred:

- The undrafted writing gain is #856's and #874's, the two that change a decode round. The prompt gain is mostly
  #878's and #879's: #874 changes decode alone, and #856 takes from a prompt chunk only its residency step. The
  pairs measure the tickets together, not one by one.
- DFlash2 gains least on the prompt because its loads tap every chunk for the drafter and so run every chunk eagerly
  (#878's finding). Its writing plausibly gains least because its verify rounds are the widest, 6 to 8 rows, where
  #874's release gains least or loses.

## Implications

- The wave's same-bits prompt gain is in hand for 0.11.3; #880's option adds about as much again at its quality price,
  which is the owner's call (the speed options' page carries both).
- On a DFlash2 load the prompt graphs capture nothing (#878): graphing a tapped chunk is where its prompt gain would
  come from.
- Four requests at once are where the wave does least: a ticket that aims at writing under load measures it there.

## Limits and unknowns

- Two starts a build, one pair a configuration; the tickets are measured together, not one by one.
- Pair 1: one baseline DFlash2 start had a build beside it (the bench marked the run void); its DFlash2 arm was
  measured again in pair 2.
- The MTP head at four requests, -3.2%, is inside a spread of 6.9%: not shown faster or slower.
- #874's release loses at 6-8 rows on some kinds (its finding); #879's route is unmeasured below 65 rows, where the
  verify rounds keep the route of before.
- #878 graphs no chunk of a DFlash2 load; its test ran no MTP-head load's graphed chunks on the card, nor its
  fallback (a capture that fails, the chunk run eagerly).
- At 65 rows the two #879 figures are given in the order of the 2,048-row ones; which model each is, is not recorded
  with them.
- #881's option was in neither pair: its gain is its bench's alone.
- Only the RTX 5090; the `.ninfer` artifact, not the `.ignis` one.

## Follow-ups

- #883: the wave's final served pair and the full GPU profile.
- #881: the 6-bit dense decode option's served writing speed, beside its quality price on the speed options' page.
