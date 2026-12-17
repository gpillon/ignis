// ignis kernel leaf -- the drafting head on a draft vocabulary (GitHub #829; OURS, ADR 0043).
//
// A draft step of Qwen4-35B-A3B's MTP head or DFlash2 drafter scores the target's head rows of a
// list of token ids (the model's draft vocabulary, crates/core/src/draft_vocab.rs) and of the
// load's context rows, in place of all its rows. The verify round still reads the whole head, so
// what a round commits is the target's choice: a token outside the rows is still written, only
// never drafted.
//
//   rows      the listed ids, in the list's order. With `context` (a measurement's arm, off where
//             the server loads it), then kContextRows context rows: the tokens outside the list
//             that the load's conversations used, each lane's committed tokens of every round
//             (`note_committed`, in the commit) and a prompt's latest kPromptRows (`note_prompt`,
//             in the prefill), oldest replaced first. An empty context row scores -inf and never
//             wins. The rows are the load's, shared by its lanes: a draft then depends on what
//             other conversations wrote, which a list alone never makes it do.
//   score     each row's logit is the FP8 head row's sum in the order of fp8_gemv_rows.cuh, scaled
//             and rounded as the head's GEMV route stores it: up to IGNIS_FP8_GEMV_MAX_TOKENS
//             rows, the whole head's logit at that id, bit for bit (past them the head takes its
//             MMA route and the two differ by rounding). Rows are read in place, through the ids.
//   top       each row's k best, the larger value first and on a tie the SMALLER TOKEN ID, the
//             whole head's rule: where the rows hold the whole head's k best, these are its ids,
//             in its order, with its values.
//   whole     with `context`, the share of committed tokens outside the list, a running mean over
//             about kRateTokens, past kWholeHeadRate scores every row of the head instead (the ids
//             0..vocab - 1): a text in a language the list does not hold drafts as with no list.
//
// Everything a round reads lives at fixed device addresses and the mode is read on the device,
// so the same calls run eagerly and in the round's graphs. No instruction past sm_86.

#pragma once

#include "draft_copy.h"
#include "flash_next_internal.h"
#include "sampled_chain.h"

#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ignis::flash_next::draft_vocab {

// The load's context rows, and a prompt's share of them.
inline constexpr int32_t kContextRows = 1024;
inline constexpr int32_t kPromptRows = 768;
// The most candidates a row keeps (DFlash2's selector reads 16).
inline constexpr int32_t kMaxTop = 16;
// The committed tokens' share outside the list: a running mean that moves by 1 / kRateTokens a
// token; past kWholeHeadRate the head is scored whole.
inline constexpr int32_t kRateTokens = 32;
inline constexpr float kWholeHeadRate = 0.15F;

// The mode and the ring, on the device.
struct Control {
  int32_t next = 0;    // the context row the next note fills
  int32_t whole = 0;   // 1: every row of the head is scored
  float rate = 0.0F;   // the running share of committed tokens outside the list
  int32_t noted = 0;   // context rows filled since the load (a test's readout)
};

struct Vocab {
  int32_t listed = 0;
  int32_t vocab = 0;
  int32_t max_rows = 0;
  bool context = false;  // the context rows and the whole-head mode
  std::vector<uint8_t> in_list;                       // host [vocab]: 1 for a listed id
  std::unique_ptr<ninfer::DeviceBuffer> ids;          // I32 [listed + kContextRows], -1 an empty row
  std::unique_ptr<ninfer::DeviceBuffer> member;       // U8 [vocab]: 0 none, 1 listed, 2 a context row
  std::unique_ptr<ninfer::DeviceBuffer> control;      // Control
  std::unique_ptr<ninfer::DeviceBuffer> partial;      // top's partial lists
  std::unique_ptr<ninfer::DeviceBuffer> staged;       // I32 [kPromptRows]: a prompt's tokens
  std::unique_ptr<ninfer::PinnedHostBuffer> staging;  // the host side of `staged`
  cudaEvent_t staged_copy = nullptr;                  // the last copy out of `staging`
  std::unique_ptr<Copy> copy;                         // GitHub #977: the four-bit copy, or none
  ~Vocab();
  int32_t rows() const { return listed + (context ? kContextRows : 0); }
};

// Why `count` ids cannot be a draft vocabulary of a `vocab`-row head, or empty: none, an id
// outside 0..vocab - 1, an id twice.
std::string refusal(const int32_t *ids, uint32_t count, int32_t vocab);

// The device bytes `create` holds for a list of `listed` ids, a `vocab`-row head, calls of up to
// `max_rows` rows and the context rows or not (the plan's line; `held_bytes` of what it made is
// the same).
std::size_t device_bytes(uint32_t listed, int32_t vocab, int32_t max_rows, bool context);
std::size_t held_bytes(const Vocab &v);

// GitHub #977: gives `v` its list's four-bit copy of `head`'s rows (draft_copy.h), made on `stream`,
// which it synchronizes; its copy_bytes are beside `device_bytes`, and in `held_bytes`. Refused with
// `context`, whose rows are no list's. 0, or -1 and *error.
int32_t add_copy(Vocab &v, const Linear &head, cudaStream_t stream, std::string *error);

// The state of a list `refusal` accepted, with its context rows (empty) and the mode (off) when
// `context`; null and *error on a refusal or an allocation's failure.
std::unique_ptr<Vocab> create(const int32_t *ids, uint32_t count, int32_t vocab, int32_t max_rows, bool context,
                              std::string *error);

// The k best of each of `rows` rows of `x` (BF16 [rows][head.cols]) against the FP8 head `head`
// ([vocab][cols]): token ids into `ids` (I32 [rows][k]), their logits into `values` (BF16
// [rows][k], or null). `logits` is the caller's BF16 [rows][vocab] scratch. 1 <= k <= kMaxTop,
// rows <= max_rows. Graph-safe. 0, or -1 with fn_set_error.
//
// GitHub #833: with k 1 and `chances` (FP32 [rows], or null), each row's best's chance too, its
// softmax share of the rows the call scored: 1 / sum_j exp(logit_j - best), over the list (and the
// filled context rows, or every row in the whole mode), in a fixed order, so the same logits state
// the same chance on every run. The MTP head states it for each draft; the ids are top's either way.
// GitHub #986: stated as the share of such drafts a round takes (sampled_chain.cuh's `stated`).
//
// GitHub #976: with `draw` too (k 1, `chances` and no `values`), a row of a lane that samples gives
// the draft drawn from its kMaxTop best and the chance a drawn draft states (sampled_chain.h), in the
// same launches; a greedy lane's row gives what it gives without.
//
// GitHub #977: such a call on a Vocab with a four-bit copy ranks the list on the copy and scores its best
// rows on the head: the best of those, and its chance with the other rows' share from the copy
// (draft_copy.h). Every other call reads the head's rows alone.
int32_t top(const Vocab &v, const Linear &head, const void *x, int32_t rows, int32_t k, void *logits, int32_t *ids,
            void *values, cudaStream_t stream, float *chances = nullptr, const sampled_chain::Draw *draw = nullptr);

// `top`'s selection alone, over `logits` as it scored them, for rows whose lanes draw their drafts.
// Graph-safe.
int32_t top_drawn(const Vocab &v, const void *logits, int32_t rows, const sampled_chain::Draw &draw, int32_t *picks,
                  float *chances, cudaStream_t stream);

// A round's committed tokens into the context rows and the mode: lane l's `commit[l]` leading
// tokens of `licensed` (I32 [lanes][columns], DEVICE, as the verify round leaves them). Graph-safe;
// nothing without `context`.
int32_t note_committed(const Vocab &v, const int32_t *licensed, const int32_t *commit, int32_t lanes,
                       int32_t columns, cudaStream_t stream);

// A prompt's latest kPromptRows distinct tokens outside the list (HOST `tokens`, `count` of them)
// into the context rows, in the prompt's order; the mode is the committed tokens' alone. Eager;
// nothing without `context`.
int32_t note_prompt(Vocab &v, const int32_t *tokens, uint64_t count, cudaStream_t stream);

// The control word, copied to the host (a test's readout; synchronizes `stream`).
int32_t read_control(const Vocab &v, Control *out, cudaStream_t stream);

}  // namespace ignis::flash_next::draft_vocab
