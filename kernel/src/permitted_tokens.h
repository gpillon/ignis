// Per-lane permitted token sets for the decode round (GitHub #242, ADR 0034).
//
// A **constrained decode** restricts a lane's next token to a declared set of
// ids — the ten digits for a number read digit by digit, or a single id for a
// literal the caller forces. ADR 0034 puts that set in the sampling ABI rather
// than in the host: the alternative is to bring a 248,320-wide logits row back
// per step, which is six synchronizations and 607 KB per three-digit number,
// and it would also cost the seam its composition with temperature, seeds and
// speculation — the leaf still samples and still returns a token id.
//
// Two device steps, either side of the vendored sampler
// (`ninfer::ops::sample`, ADR 0010 — not patched):
//
//   * `ignis_permit_mask` drives every column that is not in a lane's set to
//     a value no softmax or argmax can pick, *before* the draw. Greedy then
//     takes the set's argmax and temperature draws from the set alone, so the
//     constraint composes with the sampler rather than replacing it.
//   * `ignis_permit_probability` reports, *after* the draw, how much of the
//     restricted distribution sat on the token that won. That is one float per
//     lane, not a logits row: the per-digit confidence a number's uncertainty
//     is summed from (spec 06) has to come from somewhere, and this is the
//     cheapest thing that is not the host reading logits.
//
// GitHub #586 (spec #287) adds the permitted set's **second form**: a mask
// over the whole vocabulary, one bit per column, which is what a **repair**
// restricts a position to (`ignis_program_repair`). A grammar's permitted set
// runs to any number of ids, so it cannot ride the fixed 32-id row above; the
// short form stays for schedules and forced literals. Either form only drives
// columns down: no logits come up (ADR 0034).
#ifndef IGNIS_PERMITTED_TOKENS_H
#define IGNIS_PERMITTED_TOKENS_H

#include <cstdint>

#include <cuda_runtime.h>

// GitHub #586: the sampler's RNG purpose key of a repair's draw. The vendored
// sampler keys its counter-based RNG by (seed, position, purpose) and names
// purposes 0..4 (`ninfer::ops::SamplePurpose`); a repair draws a position the
// prefill or the round already drew at, so it needs a key of its own to be a
// fresh draw rather than the miss's own uniform again, which would bias the
// repaired token towards what missed. Far past the vendored values, so a
// purpose the vendored enum adds later cannot take it.
inline constexpr int32_t kIgnisSamplePurposeRepair = 16;

// Drive every non-permitted column of each constrained lane's logits to
// `-1e30`. `logits` is the round's BF16 `[vocab, lanes]` staging buffer in the
// sampler's own column layout — lane `b`'s column is contiguous at `b * vocab`.
// `permitted` is `[lanes][max_permitted]` device I32 and `counts` is `[lanes]`;
// a lane whose count is 0 is left exactly as it was, which is what makes this
// safe to run on every round rather than only on constrained ones.
//
// `-1e30` rather than `-inf`: it is representable in BF16, it underflows every
// exponential the sampler takes, and it cannot produce the `inf - inf` NaN a
// max-subtraction would if a row were ever entirely masked.
int32_t ignis_permit_mask(void *logits, int32_t vocab, uint32_t lanes,
                          const int32_t *permitted, const int32_t *counts,
                          int32_t max_permitted, cudaStream_t stream);

// For each constrained lane, the softmax probability of `chosen[lane]` over
// that lane's permitted ids alone, written to `out[lane]`. An unconstrained
// lane gets 0. Reads the same logits the mask left, and only the permitted
// columns of them, which the mask does not touch.
//
// Free of the sampling temperature on purpose: this is the model's own
// confidence in the token it committed, which is what a per-digit trace is
// read as, not the sampler's probability of having drawn it.
//
// GitHub #1004: `temperatures`, when not null, is `[lanes]` device F32, each
// lane's **permitted temperature** (`ignis_sampling_params`): the set's logits
// are divided by it before the softmax, so an operator can soften or sharpen
// what a decision reports without touching the draw. A lane at 0 or 1, and
// every lane when the pointer is null, is computed exactly as before the
// argument existed. It may be `out` itself: each lane's thread reads its
// temperature before it writes its probability, so the callers stage the
// temperatures into the probabilities' own row and the load allocates
// nothing for them.
int32_t ignis_permit_probability(const void *logits, int32_t vocab, uint32_t lanes,
                                 const int32_t *permitted, const int32_t *counts,
                                 int32_t max_permitted, const int32_t *chosen,
                                 const float *temperatures, float *out, cudaStream_t stream);

// GitHub #1001: for one lane, the softmax share of `measured` over the lane's
// permitted ids and `measured` itself -- counted once if the set names it --
// written to `out[0]`. Reads `logits` as they are, so it runs *before* the
// mask: a token the set does not name still weighs what the model gave it.
// `permitted` and `count` are lane 0's staging (`[max_permitted]` and one
// I32, device). `temperature` is the lane's permitted temperature, applied as
// `ignis_permit_probability` applies it: 0 or 1 is the model's own share. With
// `measured` in the set this is, bit for bit, the probability that kernel
// reports for a draw of it.
int32_t ignis_permit_share(const void *logits, int32_t vocab, const int32_t *permitted,
                           const int32_t *count, int32_t measured, float temperature, float *out,
                           cudaStream_t stream);

// GitHub #586: drive every column of one BF16 `[vocab]` row whose bit in
// `mask` is clear to the same `-1e30` the short form uses, and leave every
// other column exactly as it was. `mask` is device memory, `ceil(vocab / 64)`
// words: column `v` is bit `v % 64` (least significant first) of word
// `v / 64`, so a host bitset of 64-bit words crosses as it is. Bits past
// `vocab` in the last word are never read.
int32_t ignis_permit_mask_bits(void *logits, int32_t vocab, const uint64_t *mask,
                               cudaStream_t stream);

#endif  // IGNIS_PERMITTED_TOKENS_H
