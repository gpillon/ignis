// ignis kernel leaf -- the drafting head's four-bit copy of its draft vocabulary (GitHub #977; OURS,
// ADR 0043).
//
// A chain step of Qwen4-35B-A3B's MTP head picks one token from the FP8 rows of its draft vocabulary
// (draft_vocab.h), 168 MB a step. This copy holds the same rows, in the list's order and contiguous,
// on four bits a weight:
//   codes   [listed][cols / 2]: 16 evenly spaced values, (code - 7.5) times the row's scale, code k of a
//           row in the k-th nibble from the low one up;
//   scales  FP32 [listed]: the head row's scale times the step of least squared error among kSteps,
// made on the card at load from the FP8 rows: no artifact holds it.
//
// A draft step then runs three kernels:
//   screen  every listed row's logit from the copy, FP32;
//   select  each slice's few best rows, and the softmax mass of its others;
//   finish  the candidates, the kept rows nearest the copy's best, kCandidates at most: each scored again
//           from the head's FP8 rows as draft_vocab.cu scores them, BF16 rounding included; the best of
//           them, larger value first and ties to the smaller token id, and its chance, 1 / (the
//           candidates' mass from their FP8 logits + the other rows' from the copy's).
// So where the candidates hold the FP8 rows' best, the draft is the FP8 rows' own, and no draft names
// a logit the head does not give. The sums run in one order whatever the call's rows, so a lane
// drafts the same beside any others. The verify round reads the whole FP8 head and never this copy.

#pragma once

#include "flash_next_internal.h"
#include "sampled_chain.h"

#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ignis::flash_next::draft_vocab {

// The most rows scored again from the FP8 head.
inline constexpr int kCandidates = 16;
// The one hidden width the copy is made for, Qwen4-35B-A3B's.
inline constexpr int32_t kCopyCols = 2048;

struct Copy {
  int32_t listed = 0;
  std::unique_ptr<ninfer::DeviceBuffer> codes;   // U8 [listed][kCopyCols / 2]
  std::unique_ptr<ninfer::DeviceBuffer> scales;  // FP32 [listed]
};

// Whether a list of `listed` rows of `head` takes a copy: an FP8 row-scale head of kCopyCols columns
// whose BF16 logit row holds the listed rows' FP32 ones.
bool copy_fits(const Linear &head, uint32_t listed);

// The device bytes `make_copy` holds (the plan's), and those it did.
std::size_t copy_bytes(uint32_t listed);
std::size_t held_bytes(const Copy &c);

// The copy of `head`'s rows `ids` (I32 [listed], DEVICE), made on `stream`, which it synchronizes;
// null and *error on a head `copy_fits` refuses or a failure.
std::unique_ptr<Copy> make_copy(const Linear &head, const int32_t *ids, int32_t listed, cudaStream_t stream,
                                std::string *error);

// The bytes of `partial` a call of `rows` rows takes.
std::size_t select_bytes(int32_t listed, int32_t rows);

// The best of each of `rows` rows of `x` (BF16 [rows][kCopyCols]): its token id into `out` (I32 [rows]),
// its logit into `values` (BF16 [rows], or null), its chance into `chances` (FP32 [rows]). `logits` is
// scratch of FP32 [rows][listed], `partial` of select_bytes. Graph-safe. 0, or -1 with fn_set_error.
// GitHub #976: with `draw`, a row of a lane that samples gives in place of its best the draft drawn from
// the candidates' FP8 logits, and the chance a drawn draft states, its q over them kept for the accept
// (sampled_chain.h); a greedy lane's row gives what it gives without.
int32_t copy_best(const Copy &c, const Linear &head, const int32_t *ids, const void *x, int32_t rows, void *logits,
                  void *partial, int32_t *out, void *values, float *chances, cudaStream_t stream,
                  const sampled_chain::Draw *draw = nullptr);

}  // namespace ignis::flash_next::draft_vocab
