# The scalar's sign is the spaced minus: after the forced `":` the model writes `": -0.75`

- Kind: experiment
- Status: current
- Observed: 2026-12-03
- Last verified: 2026-12-03
- Scope: server / `/v1/decide`'s `scalar`
- Topic: decide-options
- Related: https://github.com/gpillon/ignis/issues/671, https://github.com/gpillon/ignis/issues/670,
  [a number that closes its own object](2026-09-21-a-number-that-closes-its-own-object.md) (its −0.75, corrected here)
- Superseded by: none
- Summary: On the 27B (RTX 5090) a literal negative puts 0.88-1.00 of the next token on a minus, 0.77-0.998 on ` -`; offering `-` alone read 18 of 32 as positive, ` -` as the scalar's one sign 64 of 64 items right.

## Question

Why does `scalar` read most literal negatives as positive on the 27B
(GitHub #671), and which token should spell its sign?

## Evidence

**The tokenizer** (the served artifact's, ids read through the server):

| text | tokens |
|---|---|
| the prefill `{"value":` | `{"` 4754, `value` 927, `":` 763 |
| `{"value":0.75}` | … `":` 763, `0` 15, … |
| `{"value":-0.75}` | … `":-` 50303, `0` 15, … |
| `{"value": -0.75}` | … `":` 763, ` -` 471, `0` 15, … |

**The probe.** A measurement-only branch read the full vocabulary at the
scalar's opening position (the rendered prompt with the prefill appended) and
one token earlier (the prefill without its last token), through the prefill
readout `choice` uses, beside the scalar run as served. The set: 8 topics, each
with a literal negative and its positive twin, each asked as "What was the
change in X, in U?" and "By how much did X change, in U?", 32 items; the arms
`h-bf16` and `h-fp8` (`support/decide_arms.rs`). The served opening draw's
probability equals the readout's restricted one on all 64 item-arms (difference
under 1e-4), so the probe reads the prefill the service draws from.

| | negatives | positives |
|---|---|---|
| read right with `-` as the sign (today) | 8/16 BF16, 6/16 FP8 | 32/32 |
| full-vocabulary mass on a minus at the opening | 0.88-1.00 on every item | at most 3e-4 |
| on ` -` (471) | 0.77-0.998 | at most 1e-4 |
| on `-` (12) | 4e-5-0.22 | at most 1e-4 |
| on the ten digits | 1e-4-0.12 | 0.88-0.999 |
| one token earlier, `":-` against `":` | 0.68-0.996 `":-` | at most 1e-3 `":-` |

Both phrasings put the same mass on the minus: medians 0.98-0.99 for "by how
much", 0.99-1.00 for "what was the change".

**Served with the sign changed** (both arms, whole runs):

| opening sign | items right | the sign's draw on the negatives, min / median |
|---|---|---|
| ` -` alone | 64/64 | 0.87 / 0.99 |
| `-` and ` -` | 64/64 | 0.77 / 0.97-0.99 |

`decide_scalar_gpu.rs` with ` -` as the sign: every case right on all 14
registered arms, the balance's −0.75 included, which read right on 3 of the 14
on 2026-11-18.

Raw logs, the probe's patch and the analysis scripts: `.scratch/671/` of the
measuring checkout (not committed).

## Finding

- **Observed:** on every negative item the model puts 0.88-1.00 of the next
  token on a minus, under both phrasings: it means the sign, and reads no
  magnitude into "by how much".
- **Observed:** that mass is on ` -`, which the opening step did not offer;
  the `-` it offered held 4e-5-0.22, and the digits 1e-4-0.12. A restricted
  draw over `-` and the digits compared two leftovers, and the sign came out
  as a coin, moved by any switch of the route.
- **Inferred:** the tokenizer merges a compact `":-` into one token, so the
  model has hardly seen `":` followed by `-`; after the forced `":` it writes
  the spaced form, the one whose tokens it has seen.
- **Observed:** with ` -` as the opening's one sign every item reads right, and
  the sign's draw is the model's sign against the digits (0.87 at worst). Offering
  both minus tokens reads right too, but the drawn one's probability leaves out
  the other's mass (0.77 at worst), which a sign's doubt cannot use.

## Implications

- The scalar plan takes ` -` as its sign wherever the tokenizer spells it as
  one token, and the plain `-` otherwise (#671).
- With one sign token, the sign's draw probability is the sign's own doubt,
  which `uncertainty` can carry (#670).
- A forced prefill that ends on a token the tokenizer would merge with the
  answer's first character has the same hazard: check how the prefill
  tokenizes against its natural continuations before trusting a restricted
  step after it.

## Limits and unknowns

- The probe ran on 2 of the 14 arms, over 8 topics with one evidence sentence
  each, in English; the fixture's 6 cases ran on all 14.
- The 27B only. Flash-Next shares the tokenizer family but was not measured.
- The fallback to `-` on a tokenizer with no single ` -` is held by a unit test
  only.

## Follow-ups

- The sign in `uncertainty` and in the trace: #670.
