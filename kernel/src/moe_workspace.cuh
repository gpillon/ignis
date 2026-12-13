// ignis kernel leaf: the MoE ops' workspace layout -- OURS (kernel/include/ignis_moe.h).
// Leaf-internal: offsets of every region inside the one workspace buffer the load reserves.
#ifndef IGNIS_MOE_WORKSPACE_CUH
#define IGNIS_MOE_WORKSPACE_CUH

#include "moe_set.cuh"

#include <cstddef>
#include <cstdint>

namespace ignis_moe::IGNIS_MOE_SET {

constexpr int kDecodeMaxTokens = IGNIS_MOE_DECODE_MAX_TOKENS;
constexpr int kDecodeMaxUnique = kDecodeMaxTokens * kTopK;  // distinct experts in one decode call
constexpr int kGateUpBlocks = kInter / 128;                  // output blocks of gate (and of up): 5 on Flash-Next
constexpr int kDownBlocks = kHidden / 128;                   // output blocks of down: 20
constexpr int kDecodeSplits = 4;                             // k-splits of a gate/up unit (hidden / 4 each)

inline std::size_t align256(std::size_t v) { return (v + 255) / 256 * 256; }

// Decode route: counters and the gate/up fixed-point sums (zero between calls), and the SwiGLU
// output h of every distinct expert.
struct DecodeCounters {
  uint32_t ticket;
  uint32_t done;
  uint32_t pad[30];
  uint32_t gate_up_arrivals[kDecodeMaxUnique * kGateUpBlocks];
  uint32_t h_ready[kDecodeMaxUnique];
};

// Prefill route: tokens are grouped by expert in 64-token chunks of the call.
constexpr int kGroupChunk = 64;  // tokens per grouping chunk
constexpr int kTileRows = 64;    // assignments per GEMM work item

inline uint32_t group_chunks(uint32_t tokens) { return (tokens + kGroupChunk - 1) / kGroupChunk; }

// Work items (expert, first row) of a call: at most one partial tile per expert that has rows.
inline uint32_t max_items(uint32_t tokens) {
  const uint32_t assignments = tokens * kTopK;
  const uint32_t partial = assignments < static_cast<uint32_t>(kExperts) ? assignments : kExperts;
  return assignments / kTileRows + partial;
}

// The sizes in the comments are Flash-Next's.
struct WorkspaceLayout {
  std::size_t decode_counters = 0;
  std::size_t decode_gate_up = 0;   // int64 [10 D][D][1280], fixed point (D = decode tokens)
  std::size_t decode_h = 0;         // f32 [10 D][D][640]
  std::size_t chunk_hist = 0;       // u32 [chunks][512]: assignments per expert per chunk, then bases
  std::size_t expert_offset = 0;    // u32 [513]: first sorted row of each expert, then the total
  std::size_t item_count = 0;       // u32 [1]
  std::size_t items = 0;            // int2 [max_items]: (expert, first row within the expert)
  std::size_t sorted = 0;           // i32 [10 T]: assignment (t * 10 + rank) of each sorted row
  std::size_t prefill_h = 0;        // f32 [10 T][640]: each sorted row's SwiGLU output
  // The W8A8 route (moe_prefill_w8a8.cu, GitHub #825) keeps down's input inside prefill_h: int8
  // [10 T][640] first, then per (row, 128-block) its scale and its scale times its sum of codes,
  // f32 [10 T][5] each.
  std::size_t w8a8_scale = 0;
  std::size_t w8a8_term = 0;
  // Then (GitHub #959 round 4) down's token waves: each wave's first item, u32 [chunks + 1], and the
  // waves' items, int4 [at most a row each and an eighth]: (expert, first row within it, rows).
  std::size_t w8a8_wave_start = 0;
  std::size_t w8a8_wave_items = 0;
  std::size_t prefill_a = 0;        // fp16 [10 T][max(hidden, inter)], kPreparedPrefill only: each
                                    // sorted row's prepared operand, gate/up's then down's
  std::size_t prefill_scale = 0;    // f32 [10 T], kPreparedPrefill only: each sorted row's scale
  // The W8A8 route keeps gate/up's prepared input (GitHub #940) inside prefill_a: int8
  // [10 T][hidden] in MMA order first, then per (row, 128-block) its scale, f32 [10 T][hidden / 128];
  // each row's d-term sum in prefill_scale.
  std::size_t w8a8_a_scale = 0;
  std::size_t total = 0;
};

// The layout for a workspace whose decode regions hold `decode_tokens` tokens (the load's lane
// count) and whose prefill regions hold `max_tokens` (the load's maximum prefill chunk).
inline WorkspaceLayout workspace_layout(uint32_t decode_tokens, uint32_t max_tokens) {
  WorkspaceLayout l;
  const std::size_t d = decode_tokens;
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) {
    const std::size_t at = off;
    off = align256(off + bytes);
    return at;
  };
  l.decode_counters = take(sizeof(DecodeCounters));
  l.decode_gate_up = take(sizeof(int64_t) * kTopK * d * d * kGateUpOut);
  l.decode_h = take(sizeof(float) * kTopK * d * d * kInter);
  l.chunk_hist = take(sizeof(uint32_t) * group_chunks(max_tokens) * kExperts);
  l.expert_offset = take(sizeof(uint32_t) * (kExperts + 1));
  l.item_count = take(sizeof(uint32_t));
  l.items = take(sizeof(int2) * max_items(max_tokens));
  l.sorted = take(sizeof(int32_t) * static_cast<std::size_t>(max_tokens) * kTopK);
  l.prefill_h = take(sizeof(float) * static_cast<std::size_t>(max_tokens) * kTopK * kInter);
  l.w8a8_scale = l.prefill_h + align256(static_cast<std::size_t>(max_tokens) * kTopK * kInter);
  l.w8a8_term = l.w8a8_scale + align256(sizeof(float) * static_cast<std::size_t>(max_tokens) * kTopK * kGateUpBlocks);
  l.w8a8_wave_start = l.w8a8_term + align256(sizeof(float) * static_cast<std::size_t>(max_tokens) * kTopK * kGateUpBlocks);
  l.w8a8_wave_items = l.w8a8_wave_start + align256(sizeof(uint32_t) * (group_chunks(max_tokens) + 1));
  static_assert(kInter >= 128 && 2 * 4 * kGateUpBlocks + 4 + 17 + 4 * 256 <= 3 * kInter,
                "the W8A8 route's down input, scales and terms, and its waves' table and items, fit in prefill_h");
  const std::size_t rows = kPreparedPrefill ? static_cast<std::size_t>(max_tokens) * kTopK : 0;
  l.prefill_a = take(sizeof(uint16_t) * rows * (kHidden > kInter ? kHidden : kInter));
  l.w8a8_a_scale = l.prefill_a + align256(rows * kHidden);
  static_assert(kHidden + sizeof(float) * (kHidden / 128) + 256 <= sizeof(uint16_t) * kHidden,
                "the W8A8 route's gate/up input and its scales fit in a row of prefill_a");
  l.prefill_scale = take(sizeof(float) * rows);
  l.total = off;
  return l;
}

// A prefill call's grouping (moe_prefill.cu), the trellis route's and the NVFP4 tensor-core route's
// (moe_nvfp4_mma.cu): three launches that sort the call's assignments by expert, experts in id
// order and an expert's in call order, into the layout's `expert_offset`, `item_count`, `items`
// (64-row work items) and `sorted`, through `chunk_hist`. 0, or -1 with the launch error for `op`.
int32_t group_prefill(const char *op, const int32_t *ids, uint32_t tokens, const WorkspaceLayout &l, char *ws,
                      cudaStream_t s);

}  // namespace ignis_moe::IGNIS_MOE_SET

#endif  // IGNIS_MOE_WORKSPACE_CUH
