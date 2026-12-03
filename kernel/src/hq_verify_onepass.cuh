// The 27B's extended verify round's hq-e8-2b attention in one pass: each K/V tile of a split
// decoded once for both 8-column chunks of a lane's 9..16 columns -- an ADAPTED op (ADR 0051 tier
// 2; ADR 0093: the vendored kernel's routes stay as the oracle; GitHub #778).
//
// Upstream: the reference, gpillon/ninfer, commit a00648cb828457986cf5b4b4f712b4cbcd7af0d1
// (the commit kernel/vendor/manifest.json pins), Apache-2.0 (kernel/vendor/LICENSE):
//   src/ops/kernel/gqa_attention_decode_bf16.cuh
//       gqa_attention_small_t_tc_partial_bf16_kernel's hq route, through ignis's
//       kernel/src/hq_verify_ws.cuh, which restates it: the masked columns' count and the
//       per-lane offsets of q, the positions, the new rows, the table row and the partials;
//       write_neutral (the neutral partials); the bounds and their early returns; the split
//       arithmetic (the active splits, tile or key units, the split's key range, its tiles); the
//       ring-valid row; the fused append's per-unit body (the encode, the residual row, the ring
//       mark); and the epilogue (each output row un-rotated in shared memory, then the partial
//       stores).
// From the vendored reference, called and not copied: the geometry and partial-index helpers
// (gqa_small_t_tc_row_to_qt, gqa_valid_q_head, gqa_partial_stat_index, gqa_partial_acc_index,
// gqa_small_t_active_splits, gqa_kv_new_index), the codec's (hq_encode_row_warp,
// hq_store_rotated_row_warp, hq_ring_mark_valid, hq_ring_slot_valid, hq_residual_row,
// hq_ifwht256_sign, hq_fwht256_sign, hq_engine_signs_fill, the row addresses and the dither seed),
// div_up, load_vec, store_vec, pdl::sync and pdl::publish; from hq_verify_ws.cuh, its ldmatrix,
// swizzle and mbarrier helpers.
//
// Changes from upstream (ours). The chunk loop (kernel/src/extended_attention.cu) runs
// hq_verify_ws.cuh's block once per chunk, and each launch decodes the whole window again; here one
// launch serves both chunks from one decode of each tile, with the same partials bit for bit:
//   - hq_extended_append_kernel: the fused append of both chunks' columns, out of the attention
//     and before it, because one launch serving both chunks cannot keep the loop's order (chunk 0
//     reads the residual ring before chunk 1's append overwrites the slots of the keys
//     [window 0 - 512, window 1 - 512), the band, from a block that may not be the one reading
//     them). It first saves, for each lane and KV head, the ring rows chunk 1's columns overwrite
//     (both roles) and their ring bits into the band scratch, then encodes and stores every column,
//     its codes, metadata, side row and ring mark, as each chunk's launch does. One block per
//     (KV head, chunk, lane); the ring words, which a lane's KV heads share, are read and marked by
//     its KV head 0 blocks alone, so the saved bits are the ones before the round.
//   - hq_verify_onepass_kernel: one block per (KV head, split, lane), the production grid. Two sets
//     of hq_verify_ws.cuh's eight consumer warps, set c serving chunk c's 48 query rows with that
//     kernel's consumer code (its own q rows, P tile, maxima, rescales and sums, its own named
//     barrier), so every row's arithmetic is in the production order; eight producer warps decode
//     each tile of the hull of the two chunks' tiles once into a ring of two role tiles both sets
//     read. A tile on which both chunks agree is entered once; a tile both own that holds a band
//     key (a residual row for chunk 0, a codec row for chunk 1) is entered once per chunk, chunk
//     0's version first, and each set releases the other's version unread. A key outside one
//     chunk's split range carries the other chunk's row: its score is masked, its P exactly 0.
//     Chunk 0 reads a band key's side row and ring bit from the band scratch.
//   - The producers' fast path: a block whose two chunks are both live with the same first tile,
//     key blocks and split start, chunk 0's split end no later than chunk 1's, and no tile entered
//     twice (84 of 85 blocks at 253,440 keys) takes entry e as (tile e / 2, role e % 2) by shifts
//     and chunk 1's row kind by the production kernel's single test; every other block takes the
//     general path. The checked instantiation (Checked) also derives the general path's entry and
//     row on the fast path and counts every difference (kernel/tests/test_hq_verify_chunked_exact.cu).
//   - setmaxnreg moves registers from the producers (48 a thread) to the consumers (96): the
//     launch holds 768 threads at 80, and 512 x 96 + 256 x 48 = 61,440 is the launch's budget, as
//     the static assert holds it. The producers take the launch count back only after the
//     consumers' release of the last entry, which follows the consumers' own increase: a
//     setmaxnreg.inc waits with no bound, so the two increases must never compete for the same
//     registers. The ring waits trap after 2 s, so a fault in the ring's protocol is a launch
//     failure, not a hung card.
// The partial layout, the masks, the neutral partials, the append, the residual window and the
// rotated frame are the vendored kernel's. 98,720 bytes of static shared memory, one block per SM.
// Bit-exact against the chunk loop on ignis's route, partials, output and cache:
// kernel/tests/test_hq_verify_chunked_exact.cu, and past 696,320 keys kernel/tests/test_hq_long_window.cu.
//
// Blackwell's arch-specific targets only, as hq_verify_ws.cuh is Blackwell's: the block's static
// shared memory is more than an sm_8x block takes, the ring waits on mbarrier.try_wait and the
// register split is setmaxnreg, which compiles for an arch-specific target alone. A build for an
// older card, or for a generic sm_120, compiles the one-pass kernel there as a trap; the append
// kernel compiles everywhere.
#pragma once

#include "hq_decode_attention.h"
#include "hq_verify_ws.cuh"

#include <cstdint>
#include <type_traits>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200 || !defined(__CUDA_ARCH_SPECIFIC__))
#define IGNIS_HQ_VERIFY_ONEPASS 0
#else
#define IGNIS_HQ_VERIFY_ONEPASS 1
#endif

namespace ignis_hq_verify {

using ignis::hq_decode_attention::OnePassLaunch;

inline constexpr int kHqOnePassChunk          = 8;  // the small-T tile over hq-e8-2b
inline constexpr int kHqOnePassAppendWarps    = 16;
inline constexpr int kHqOnePassAppendThreads  = kHqOnePassAppendWarps * 32;
inline constexpr int kHqOnePassProducers      = 8;
inline constexpr int kHqOnePassThreads        = (16 + kHqOnePassProducers) * 32;  // 768
// The registers a thread the launch holds at one block an SM: the 64K register file in warp
// allocations of 256 (8 a thread), 80 at 768 threads; the producers give and the consumers take
// within it.
inline constexpr int kHqOnePassLaunchRegs     = (65536 / ((kHqOnePassThreads / 32) * 256)) * 8;
inline constexpr int kHqOnePassProducerRegs   = 48;
inline constexpr int kHqOnePassConsumerRegs   = 96;
// The checked instantiation's counts (Checked): blocks on the fast path, blocks on the general path,
// fast-path entries and fast-path rows that differ from the general path's.
inline constexpr int kHqOnePassCensusFast     = 0;
inline constexpr int kHqOnePassCensusGeneral  = 1;
inline constexpr int kHqOnePassCensusEntries  = 2;
inline constexpr int kHqOnePassCensusRows     = 3;
inline constexpr int kHqOnePassCensusWords    = 4;

static_assert(kHqOnePassLaunchRegs == 80, "768 threads at one block an SM hold 80 registers a thread");
static_assert(16 * 32 * kHqOnePassConsumerRegs + kHqOnePassProducers * 32 * kHqOnePassProducerRegs <=
                  kHqOnePassThreads * kHqOnePassLaunchRegs,
              "the register split hands out no more than the launch holds: 512 x 96 + 256 x 48 = 61,440");

// One chunk's bounds in one block of the call, by the production kernel's own arithmetic and early
// exits (hq_verify_ws.cuh): `live` 0 where the chunk's partials are neutral in the block.
struct OnePassChunk {
    int live = 0;
    int split_start = 0, split_end = 0, window = 0, first_tile = 0, key_blocks = 0;
};

template <typename Geometry>
__device__ __forceinline__ OnePassChunk onepass_chunk(const std::int32_t* lane_pos, const std::int32_t* valid_columns,
                                                      int batch, int column_begin, int tokens, int split,
                                                      int split_count, int logical_capacity) {
    constexpr int TokenTile = kHqOnePassChunk;
    constexpr int Bc        = 32;
    OnePassChunk b;
    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    if (valid_tokens == 0) { return b; }
    const std::int32_t* p        = lane_pos + column_begin;
    const std::int32_t first_pos = p[0];
    const std::int32_t last_pos  = p[tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) { return b; }
    const int window = last_pos + 1;
    const int active_split_count = gqa_small_t_active_splits<Geometry, false>(window, split_count, TokenTile);
    if (split >= active_split_count) { return b; }
    const int logical_tiles = div_up(window, Bc);
    const bool tile_split   = logical_tiles >= active_split_count;
    const int units_per_split =
        tile_split ? div_up(logical_tiles, active_split_count) : div_up(window, active_split_count);
    const int split_start = split * units_per_split * (tile_split ? Bc : 1);
    const int split_limit = split_start + units_per_split * (tile_split ? Bc : 1);
    const int split_end   = (split_limit < window) ? split_limit : window;
    if (split_start >= split_end) { return b; }
    b.live        = 1;
    b.split_start = split_start;
    b.split_end   = split_end;
    b.window      = window;
    b.first_tile  = (split_start / Bc) * Bc;
    b.key_blocks  = div_up(split_end - b.first_tile, Bc);
    return b;
}

// What a chunk's own appended columns are at the chunk level, before any split: the columns its
// launch appends (`valid_tokens`, 0 where it appends none) and its window.
struct OnePassAppended {
    int valid_tokens = 0;
    int window = 0;
};

__device__ __forceinline__ OnePassAppended onepass_appended(const std::int32_t* lane_pos,
                                                            const std::int32_t* valid_columns, int batch,
                                                            int column_begin, int tokens, int logical_capacity) {
    OnePassAppended a;
    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    if (valid_tokens == 0) { return a; }
    const std::int32_t first_pos = lane_pos[column_begin];
    const std::int32_t last_pos  = lane_pos[column_begin + tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) { return a; }
    a.valid_tokens = valid_tokens;
    a.window       = last_pos + 1;
    return a;
}

// The band scratch's row of (lane, role, KV head, chunk 1's column j).
__device__ __forceinline__ std::int64_t onepass_band_row(int batch, int role, int kv_head, int j) {
    return (((static_cast<std::int64_t>(batch) * 2 + role) * 4 + kv_head) * kHqOnePassChunk + j) * kGqaHeadDim;
}

// The fused append of both chunks' columns (see the file's head): grid (2 * KV heads, lanes),
// blockIdx.x = 2 * KV head + chunk, kHqOnePassAppendThreads threads, no dynamic shared memory.
// Each column is appended where its chunk's launch would append it: the chunk live at the
// chunk's level (valid columns, positions within the capacity) and the column's position inside
// the chunk's window, which the chunk's active splits cover.
template <typename Geometry>
__launch_bounds__(kHqOnePassAppendThreads, 1) __global__ void hq_extended_append_kernel(const OnePassLaunch p) {
    pdl::sync();
    constexpr int TokenTile = kHqOnePassChunk;
    constexpr int Warps     = kHqOnePassAppendWarps;
    __shared__ float scratch_s[Warps][kHqSmemFloatsPerRow + kHqSmemSymbolsPerRow];
    __shared__ std::int8_t signs_s[kGqaHeadDim];

    const int kv_head = static_cast<int>(blockIdx.x) >> 1;
    const int chunk   = static_cast<int>(blockIdx.x) & 1;
    const int batch   = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int column_begin = chunk * TokenTile;
    const int tokens = chunk == 0 ? (p.full_width < TokenTile ? p.full_width : TokenTile) : p.full_width - TokenTile;
    if (kv_head >= Geometry::KVHeads || tokens < 1 || tokens > TokenTile) { return; }
    const std::int32_t* lane_pos = p.positions + static_cast<std::int64_t>(batch) * p.full_width;
    const OnePassAppended own =
        onepass_appended(lane_pos, p.valid_columns, batch, column_begin, tokens, p.logical_capacity);
    if (own.valid_tokens == 0) { return; }
    const std::int32_t* pos = lane_pos + column_begin;
    const int table_row = p.table_rows == nullptr ? 0 : p.table_rows[batch];
    const std::int32_t* block_table = p.block_tables + static_cast<std::int64_t>(table_row) * p.table_stride;
    constexpr int kRingWords = static_cast<int>(kGqaHqRecentKeys) / 32;
    std::uint32_t* ring_valid_row =
        p.ring_valid == nullptr ? nullptr : p.ring_valid + static_cast<std::int64_t>(table_row) * kRingWords;
    const bool residual = p.residual_k != nullptr;
    hq_engine_signs_fill(signs_s);

    // The band: the ring rows chunk 1's columns are about to overwrite, as chunk 0 must read them,
    // and their ring bits. A sink position has no ring slot.
    if (chunk == 1 && residual) {
        for (int unit = warp; unit < own.valid_tokens * 2; unit += Warps) {
            const int t          = unit >> 1;
            const int role       = unit & 1;
            const std::int32_t k = pos[t];
            if (k < static_cast<int>(kGqaHqSinkKeys) || k >= own.window) { continue; }
            const __nv_bfloat16* src = hq_residual_row<Geometry>(role != 0 ? p.residual_v : p.residual_k,
                                                                 table_row, kv_head, k);
            store_vec(p.band_rows + onepass_band_row(batch, role, kv_head, t) + lane * 8,
                      load_vec<int4>(src + lane * 8));
        }
        if (kv_head == 0 && tid == 0) {
            std::uint32_t bits = 0;
            for (int t = 0; t < own.valid_tokens; ++t) {
                const std::int32_t k = pos[t];
                if (k >= static_cast<int>(kGqaHqSinkKeys) && k < own.window && hq_ring_slot_valid(ring_valid_row, k)) {
                    bits |= 1u << t;
                }
            }
            p.band_valid[batch] = bits;
        }
    }
    __syncthreads();

    // The fused append's per-unit body, each (column, role) one warp's encode.
    const std::int64_t column_base = column_begin + static_cast<std::int64_t>(batch) * p.full_width;
    const __nv_bfloat16* k_new = p.k + static_cast<std::int64_t>(kGqaHeadDim) * Geometry::KVHeads * column_base;
    const __nv_bfloat16* v_new = p.v + static_cast<std::int64_t>(kGqaHeadDim) * Geometry::KVHeads * column_base;
    float* u            = scratch_s[warp];
    std::uint32_t* syms = reinterpret_cast<std::uint32_t*>(u + kHqSmemFloatsPerRow);
    for (int unit = warp; unit < own.valid_tokens * 2; unit += Warps) {
        const int t            = unit >> 1;
        const bool role_v      = (unit & 1) != 0;
        const std::int32_t key = pos[t];
        if (key < 0 || key >= own.window) { continue; }
        const std::int64_t base  = static_cast<std::int64_t>(t) * Geometry::KVHeads * kGqaHeadDim;
        const __nv_bfloat16* src = (role_v ? v_new : k_new) + base + gqa_kv_new_index<Geometry>(kv_head, 0, 0);
        hq_encode_row_warp(src, signs_s, 0, u, syms,
                           hq_row_codes_mut<Geometry>(role_v ? p.codes_v : p.codes_k, block_table, kv_head, key),
                           hq_row_meta_mut<Geometry>(role_v ? p.meta_v : p.meta_k, block_table, kv_head, key),
                           hq_dither_row_seed(kv_head, key, role_v));
        if (residual) {
            hq_store_rotated_row_warp(src, signs_s,
                                      hq_residual_row<Geometry>(role_v ? p.residual_v : p.residual_k, table_row,
                                                                kv_head, key));
            if (kv_head == 0) { hq_ring_mark_valid(ring_valid_row, key); }
        }
    }
    pdl::publish();
}

#if IGNIS_HQ_VERIFY_ONEPASS

// A ring wait that traps after 2 s: the ring's protocol keeps every waiter within one phase of
// its barrier, so a wait that long is a fault, and the trap makes it a launch failure.
__device__ __forceinline__ bool onepass_try_wait(std::uint32_t addr, std::uint32_t parity) {
    std::uint32_t done = 0;
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2, %3;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(addr), "r"(parity), "r"(1000000u)
        : "memory");
    return done != 0;
}

__device__ __forceinline__ std::uint64_t onepass_global_ns() {
    std::uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void onepass_wait(std::uint32_t addr, std::uint32_t parity) {
    if (onepass_try_wait(addr, parity)) { return; }
    const std::uint64_t t0 = onepass_global_ns();
    while (!onepass_try_wait(addr, parity)) {
        if (onepass_global_ns() - t0 > 2000000000ull) { __trap(); }
    }
}

// Set s's own barrier (named barriers 1 and 2; __syncthreads is barrier 0).
__device__ __forceinline__ void onepass_set_sync(int set) {
    asm volatile("bar.sync %0, 256;" ::"r"(1 + set) : "memory");
}

// setmaxnreg acts per warpgroup of four aligned warps: the consumers are warps 0-15, the producers
// 16-23.
template <int N>
__device__ __forceinline__ void onepass_regs_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N) : "memory");
}

template <int N>
__device__ __forceinline__ void onepass_regs_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N) : "memory");
}

// What a producer writes into the ring for one key of a tile, for one chunk.
enum OnePassRowKind : int { kOnePassZeroRow = 0, kOnePassSideRow = 1, kOnePassCodecRow = 2 };

#endif // IGNIS_HQ_VERIFY_ONEPASS

// The one-pass attention (see the file's head): grid `p.grid`, (KV heads, split capacity, lanes),
// kHqOnePassThreads threads, no dynamic shared memory. `census` is read by the Checked
// instantiation alone (kHqOnePassCensusWords counters, zeroed by the caller), null otherwise.
template <typename Geometry, bool Checked>
__launch_bounds__(kHqOnePassThreads, 1) __global__ void hq_verify_onepass_kernel(const OnePassLaunch p,
                                                                                 std::uint32_t* census) {
#if !IGNIS_HQ_VERIFY_ONEPASS
    __trap();
#else
    pdl::sync();
    constexpr int TokenTile = kHqOnePassChunk;
    constexpr int Producers = kHqOnePassProducers;
    constexpr int Sets      = 2;
    constexpr int SetWarps  = 8;
    constexpr int Consumers = Sets * SetWarps;
    constexpr int Warps     = Consumers + Producers;
    constexpr int Threads   = Warps * 32;
    constexpr int Groups    = 3;
    constexpr int Br        = Groups * 16;
    constexpr int Bc        = 32;
    constexpr int D         = kGqaHeadDim;
    constexpr int QKKs      = D / 16;
    constexpr int OutNt     = D / 8 / SetWarps;
    constexpr int QkWarps   = Groups * 2;
    constexpr int kQRows    = Geometry::GroupSize * TokenTile;
    constexpr int Ring      = 2;
    constexpr int kCallRows = 4;                                // rows per producer warp call
    constexpr int kCallsPerTile = Bc / kCallRows;               // 8
    constexpr int kStageBytes   = kCallRows * (kHqRowBudgetBytes + kHqMetaBytes);  // 288
    constexpr int kSinkKeys     = static_cast<int>(kGqaHqSinkKeys);
    constexpr int kRecentKeys   = static_cast<int>(kGqaHqRecentKeys);
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(Threads == kHqOnePassThreads);
    static_assert(kQRows == Br && OutNt == 4 && D == 256, "the 27B geometry: 48 query rows in three row groups");
    static_assert(Producers <= kCallsPerTile, "every producer warp touches every ring entry in order");
    static_assert(Producers % 4 == 0 && Consumers % 4 == 0, "the roles fill whole warpgroups");
    static_assert(Ring == 2, "the fast path's slot and use");

    __shared__ __align__(1024) __nv_bfloat16 q_s[Sets][Br * D];
    __shared__ __align__(1024) __nv_bfloat16 ring_s[Ring][Bc * D];
    __shared__ __align__(16) __nv_bfloat16 p_s[Sets][Br * Bc];
    __shared__ __align__(16) std::uint8_t stage_s[Producers][2][kStageBytes];
    __shared__ __align__(8) std::uint64_t full_bar[Ring];
    __shared__ __align__(8) std::uint64_t empty_bar[Ring];
    __shared__ std::int8_t signs_s[kGqaHeadDim];
    __shared__ float max_s[Sets][2][Br];
    __shared__ float alpha_s[Sets][Br];
    __shared__ float sum_lo_s[Sets][Groups][2][32];
    __shared__ float sum_hi_s[Sets][Groups][4][32];

    const int kv_head     = static_cast<int>(blockIdx.x);
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = static_cast<int>(blockIdx.z);
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int full_width  = p.full_width;
    const int tokens_of[Sets] = {min(TokenTile, full_width), min(TokenTile, full_width - TokenTile)};
    if (kv_head < 0 || kv_head >= Geometry::KVHeads || tokens_of[1] < 1 || full_width > 2 * TokenTile ||
        split_count <= 0) {
        return;
    }
    const std::int32_t* lane_pos = p.positions + static_cast<std::int64_t>(batch) * full_width;
    OnePassChunk bnd[Sets];
#pragma unroll
    for (int s = 0; s < Sets; ++s) {
        bnd[s] = onepass_chunk<Geometry>(lane_pos, p.valid_columns, batch, s * TokenTile, tokens_of[s], split,
                                         split_count, p.logical_capacity);
    }
    const int table_row = p.table_rows == nullptr ? 0 : p.table_rows[batch];
    const std::int32_t* block_table = p.block_tables + static_cast<std::int64_t>(table_row) * p.table_stride;
    auto partial_acc = [&](int s) {
        return p.partial_acc[s] +
               static_cast<std::int64_t>(batch) * kGqaHeadDim * Geometry::QHeads * tokens_of[s] * split_count;
    };
    auto partial_m = [&](int s) {
        return p.partial_m[s] + static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens_of[s] * split_count;
    };
    auto partial_l = [&](int s) {
        return p.partial_l[s] + static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens_of[s] * split_count;
    };

    auto write_neutral = [&](int s) {
        const int tokens    = tokens_of[s];
        const int row_count = tokens * Geometry::GroupSize;
        float* pm           = partial_m(s);
        float* pl           = partial_l(s);
        __nv_bfloat16* pa   = partial_acc(s);
        for (int row = tid; row < row_count; row += Threads) {
            int q_head = 0;
            int token  = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                pm[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = -CUDART_INF_F;
                pl[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = tid; idx < row_count * D; idx += Threads) {
            const int row = idx / D;
            const int d   = idx - row * D;
            int q_head    = 0;
            int token     = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                pa[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] = __float2bfloat16(0.0f);
            }
        }
    };
#pragma unroll
    for (int s = 0; s < Sets; ++s) {
        if (bnd[s].live == 0) { write_neutral(s); }
    }
    if (bnd[0].live == 0 && bnd[1].live == 0) {
        pdl::publish();
        return;
    }

    // The hull of the live chunks' tiles.
    int hull_first = bnd[0].live ? bnd[0].first_tile : bnd[1].first_tile;
    int hull_end   = bnd[0].live ? bnd[0].first_tile + bnd[0].key_blocks * Bc
                                 : bnd[1].first_tile + bnd[1].key_blocks * Bc;
    if (bnd[0].live && bnd[1].live) {
        hull_first = min(bnd[0].first_tile, bnd[1].first_tile);
        hull_end   = max(bnd[0].first_tile + bnd[0].key_blocks * Bc, bnd[1].first_tile + bnd[1].key_blocks * Bc);
    }
    const int first_tile = hull_first;
    const int key_blocks = (hull_end - hull_first) / Bc;
    const bool residual  = p.residual_k != nullptr;

    // The band, as the append saved it: chunk 1's appended column j overwrote the ring slot of key
    // pos[8 + j] - 512, which chunk 0 reads from the scratch. Keys [band_first, band_first +
    // band_count), sinks aside (a sink reads its own row).
    int band_first = 0, band_count = 0;
    std::uint32_t band_valid = 0;
    if (residual) {
        const OnePassAppended second =
            onepass_appended(lane_pos, p.valid_columns, batch, TokenTile, tokens_of[1], p.logical_capacity);
        if (second.valid_tokens > 0) {
            band_first = lane_pos[TokenTile] - kRecentKeys;
            band_count = second.valid_tokens;
            band_valid = p.band_valid[batch];
        }
    }

    // The tiles entered once per chunk, [split_lo, split_hi) of the hull: those both chunks own
    // that meet [window 0 - 512, window 1 - 512) (a residual row for one, a codec row for the other).
    int split_lo = 0, split_hi = 0;
    if (residual && bnd[0].live && bnd[1].live) {
        const int band_lo = max(bnd[0].window - kRecentKeys, 0);
        const int band_hi = bnd[1].window - kRecentKeys;
        const int both_lo = max(bnd[0].first_tile, bnd[1].first_tile);
        const int both_hi =
            min(bnd[0].first_tile + bnd[0].key_blocks * Bc, bnd[1].first_tile + bnd[1].key_blocks * Bc);
        const int lo = max((band_lo / Bc) * Bc, both_lo);
        const int hi = min(div_up(band_hi, Bc) * Bc, both_hi);
        if (band_hi > band_lo && hi > lo) {
            split_lo = (lo - first_tile) / Bc;
            split_hi = (hi - first_tile) / Bc;
        }
    }
    const int entries = 2 * key_blocks + 2 * (split_hi - split_lo);
    // Entry e: hull tile, role (0 K, 1 V) and version (-1 both chunks, else that chunk's alone).
    auto entry_of = [&](int e, int& kb, int& role, int& version) {
        if (e < 2 * split_lo) {
            kb = e >> 1, role = e & 1, version = -1;
        } else if (e < 2 * split_lo + 4 * (split_hi - split_lo)) {
            const int t = e - 2 * split_lo;
            kb = split_lo + (t >> 2), role = t & 1, version = (t >> 1) & 1;
        } else {
            const int t = e - 2 * split_lo - 4 * (split_hi - split_lo);
            kb = split_hi + (t >> 1), role = t & 1, version = -1;
        }
    };

    hq_engine_signs_fill(signs_s);
    if (tid == 0) {
#pragma unroll
        for (int b = 0; b < Ring; ++b) {
            mbar_init(static_cast<std::uint32_t>(__cvta_generic_to_shared(&full_bar[b])), kCallsPerTile * 32);
            mbar_init(static_cast<std::uint32_t>(__cvta_generic_to_shared(&empty_bar[b])), Consumers * 32);
        }
    }
    __syncthreads();

    constexpr int kRingWords = kRecentKeys / 32;
    const std::uint32_t* ring_valid_row = nullptr;
    if (p.ring_valid != nullptr) {
        ring_valid_row = p.ring_valid + static_cast<std::int64_t>(table_row) * kRingWords;
    }
    auto wait_full = [&](int e) {
        onepass_wait(static_cast<std::uint32_t>(__cvta_generic_to_shared(&full_bar[e % Ring])),
                     static_cast<std::uint32_t>((e / Ring) & 1));
    };
    auto release = [&](int e) {
        mbar_arrive(static_cast<std::uint32_t>(__cvta_generic_to_shared(&empty_bar[e % Ring])));
    };

    if (warp >= Consumers) {
        // ---- producers ----
        onepass_regs_dec<kHqOnePassProducerRegs>();
        const int pw          = warp - Consumers;
        const int total_calls = entries * kCallsPerTile;
        // Chunk 0's band column of a key, -1 where the key is none: its ring slot was saved
        // before chunk 1's append overwrote it (a sink reads its own row).
        auto band_column = [&](int key) {
            const int j = key - band_first;
            return key >= kSinkKeys && j >= 0 && j < band_count ? j : -1;
        };
        // A key's row kind for chunk `s` of a tile the chunk owns (`owned`), the production
        // kernel's single test: a zero row outside the chunk's split range, a side row where the
        // residual window serves it, a code row otherwise; for chunk 0, a band key's ring bit is
        // the band scratch's.
        auto kind_of = [&](int s, bool owned, int key) {
            const OnePassChunk& b = bnd[s];
            if (!owned || key < b.split_start || key >= b.split_end) { return static_cast<int>(kOnePassZeroRow); }
            const auto slot_valid = [&]() {
                const int j = s == 0 ? band_column(key) : -1;
                return j >= 0 ? ((band_valid >> j) & 1u) != 0 : hq_ring_slot_valid(ring_valid_row, key);
            };
            const bool side_row =
                residual && (key < kSinkKeys || (key >= b.window - kRecentKeys && slot_valid()));
            return static_cast<int>(side_row ? kOnePassSideRow : kOnePassCodecRow);
        };
        // A side row's source for chunk `s`: for chunk 0, a band key's is the band scratch.
        auto side_of = [&](int s, int key, int role) {
            const int j = s == 0 ? band_column(key) : -1;
            return j >= 0 ? static_cast<const __nv_bfloat16*>(p.band_rows + onepass_band_row(batch, role, kv_head, j))
                          : hq_residual_row<Geometry>(role != 0 ? p.residual_v : p.residual_k, table_row, kv_head,
                                                      key);
        };
        auto owns_tile = [&](int s, int k0) {
            return bnd[s].live != 0 && k0 >= bnd[s].first_tile && k0 < bnd[s].first_tile + bnd[s].key_blocks * Bc;
        };
        // The general path's row kind: a codec row if either chunk's is one, else a side row if
        // either's is (`source`, the chunk whose side row it is: chunk 0's where both are, the same
        // row), else a zero row.
        auto merged_kind = [&](int k0, int version, int key, int& source) {
            const int kind0 = kind_of(0, owns_tile(0, k0) && version != 1, key);
            const int kind1 = kind_of(1, owns_tile(1, k0) && version != 0, key);
            source = kind0 == kOnePassSideRow ? 0 : 1;
            if (kind0 == kOnePassCodecRow || kind1 == kOnePassCodecRow) { return static_cast<int>(kOnePassCodecRow); }
            return (kind0 == kOnePassSideRow || kind1 == kOnePassSideRow) ? static_cast<int>(kOnePassSideRow)
                                                                          : static_cast<int>(kOnePassZeroRow);
        };
        // The producers' body; Fast is the fast path (see the file's head).
        auto produce = [&](auto fast_tag) {
            constexpr bool Fast = decltype(fast_tag)::value;
            // Call g's entry and the call within it; entry e's hull tile, role and version.
            auto call_of = [&](int g, int& e, int& j) {
                if constexpr (Fast) {
                    e = static_cast<int>(static_cast<unsigned>(g) / kCallsPerTile);
                    j = static_cast<int>(static_cast<unsigned>(g) % kCallsPerTile);
                } else {
                    e = g / kCallsPerTile;
                    j = g - e * kCallsPerTile;
                }
            };
            auto entry = [&](int e, int& kb, int& role, int& version) {
                if constexpr (Fast) {
                    kb = static_cast<int>(static_cast<unsigned>(e) >> 1), role = e & 1, version = -1;
                    if constexpr (Checked) {
                        int kb2, role2, version2;
                        entry_of(e, kb2, role2, version2);
                        if (kb2 != kb || role2 != role || version2 != version) {
                            atomicAdd(&census[kHqOnePassCensusEntries], 1u);
                        }
                    }
                } else {
                    entry_of(e, kb, role, version);
                }
            };
            int cached_tile = -1;
            int page        = 0;
            auto stage_call = [&](int g, int buf) {
                if (g < total_calls) {
                    int e, j;
                    call_of(g, e, j);
                    int kb, role, version;
                    entry(e, kb, role, version);
                    const bool rv = role != 0;
                    const int k0  = first_tile + kb * Bc + j * kCallRows;
                    // The page of the last tile this warp staged, from the block table: one load a
                    // tile (GitHub #726).
                    if (kb != cached_tile) {
                        cached_tile = kb;
                        page        = block_table[k0 >> kPagedKVPageShift];
                    }
                    const std::uint8_t* codes =
                        (rv ? p.codes_v : p.codes_k) +
                        paged_kv_element_offset<kHqCodePlaneExtent, Geometry::KVHeads>(page, kv_head,
                                                                                       k0 & kPagedKVPageMask, 0);
                    const std::uint8_t* meta =
                        (rv ? p.meta_v : p.meta_k) +
                        paged_kv_element_offset<kHqMetaPlaneExtent, Geometry::KVHeads>(page, kv_head,
                                                                                       k0 & kPagedKVPageMask, 0);
                    constexpr int kCodeChunks = kCallRows * kHqRowBudgetBytes / 16;  // 16
                    constexpr int kMetaChunks = kCallRows * kHqMetaBytes / 16;       // 2
                    if (lane < kCodeChunks) {
                        cp_async<16, Cache::cg>(&stage_s[pw][buf][lane * 16], codes + lane * 16);
                    } else if (lane < kCodeChunks + kMetaChunks) {
                        cp_async<16, Cache::cg>(
                            &stage_s[pw][buf][(lane - kCodeChunks) * 16 + kCallRows * kHqRowBudgetBytes],
                            meta + (lane - kCodeChunks) * 16);
                    }
                }
                cp_commit();
            };
            int buf = 0;
            stage_call(pw, 0);
            for (int g = pw; g < total_calls; g += Producers, buf ^= 1) {
                stage_call(g + Producers, buf ^ 1);
                int e, j;
                call_of(g, e, j);
                int kb, role, version;
                entry(e, kb, role, version);
                const bool role_v = role != 0;
                const int slot    = Fast ? (e & 1) : e % Ring;
                const int use     = Fast ? static_cast<int>(static_cast<unsigned>(e) >> 1) : e / Ring;
                if (use > 0) {
                    onepass_wait(static_cast<std::uint32_t>(__cvta_generic_to_shared(&empty_bar[slot])),
                                 static_cast<std::uint32_t>((use - 1) & 1));
                }
                cp_wait<1>();
                __syncwarp();
                const int k0    = first_tile + kb * Bc;
                const int row_g = lane >> 3;
                const int lane8 = lane & 7;
                const int key_l = j * kCallRows + row_g;
                const int key   = k0 + key_l;
                __nv_bfloat16* row_dst = &ring_s[slot][key_l * D];
                int kind;
                int source = 1;
                if constexpr (Fast) {
                    kind = kind_of(1, true, key);
                    if constexpr (Checked) {
                        int source2 = 1;
                        const int kind2 = merged_kind(k0, version, key, source2);
                        if (kind2 != kind ||
                            (kind == kOnePassSideRow && side_of(source2, key, role) != side_of(1, key, role))) {
                            atomicAdd(&census[kHqOnePassCensusRows], 1u);
                        }
                    }
                } else {
                    kind = merged_kind(k0, version, key, source);
                }
                if (kind == kOnePassSideRow) {
                    const __nv_bfloat16* side = side_of(Fast ? 1 : source, key, role);
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int chunk = ((lane8 * 4 + jj) ^ (key_l & 7)) << 3;
                        store_vec(row_dst + chunk, load_vec<int4>(side + lane8 * 32 + jj * 8));
                    }
                } else if (kind == kOnePassZeroRow) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int chunk = ((lane8 * 4 + jj) ^ (key_l & 7)) << 3;
                        store_vec(row_dst + chunk, make_int4(0, 0, 0, 0));
                    }
                }
                hq_decode_row_group_lean(&stage_s[pw][buf][row_g * kHqRowBudgetBytes],
                                         &stage_s[pw][buf][kCallRows * kHqRowBudgetBytes + row_g * kHqMetaBytes],
                                         row_dst, lane8, key_l & 7, hq_dither_row_seed(kv_head, key, role_v),
                                         kind == kOnePassCodecRow);
                mbar_arrive(static_cast<std::uint32_t>(__cvta_generic_to_shared(&full_bar[slot])));
            }
        };
        const bool fast = bnd[0].live && bnd[1].live && bnd[0].first_tile == bnd[1].first_tile &&
                          bnd[0].key_blocks == bnd[1].key_blocks && bnd[0].split_start == bnd[1].split_start &&
                          bnd[0].split_end <= bnd[1].split_end && split_lo == split_hi;
        if constexpr (Checked) {
            if (warp == Consumers && lane == 0) {
                atomicAdd(&census[fast ? kHqOnePassCensusFast : kHqOnePassCensusGeneral], 1u);
            }
        }
        if (fast) {
            produce(std::true_type{});
        } else {
            produce(std::false_type{});
        }
        cp_wait<0>();
        // The launch count back only once every consumer has taken its own: the consumers release
        // the last entry after their increase, so its release orders the two. A block of one tile
        // ends this loop with no release to wait for, and an increase here before the consumers'
        // would take back the registers theirs waits for, which no wait traps.
        const int last = entries - 1;
        onepass_wait(static_cast<std::uint32_t>(__cvta_generic_to_shared(&empty_bar[last % Ring])),
                     static_cast<std::uint32_t>((last / Ring) & 1));
        onepass_regs_inc<kHqOnePassLaunchRegs>();  // waits for the consumers' return
    }

    // ---- consumers: set `set`, the production kernel's eight warps, as warp `cw` of them ----
    const int set       = warp >= Consumers ? 0 : warp / SetWarps;
    const int cw        = warp & (SetWarps - 1);
    const int tokens    = tokens_of[set];
    const int row_count = tokens * Geometry::GroupSize;
    const OnePassChunk own = bnd[set];
    const int gid = lane >> 2;
    const int lid = lane & 3;
    float acc[Groups][OutNt][4];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int n = 0; n < OutNt; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[g][n][i] = 0.0f; }
        }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;
    const bool qk_warp = warp < Consumers && cw < QkWarps;
    const int qk_group = cw >> 1;
    const int qk_half  = cw & 1;
    const int qk_row0  = qk_group * 16 + gid;
    const int qk_row1  = qk_row0 + 8;
    if (warp < Consumers) {
        onepass_regs_inc<kHqOnePassConsumerRegs>();
        const std::int64_t column_base = set * TokenTile + static_cast<std::int64_t>(batch) * full_width;
        const __nv_bfloat16* q  = p.q + static_cast<std::int64_t>(kGqaHeadDim) * Geometry::QHeads * column_base;
        const std::int32_t* pos = p.positions + column_base;
        __nv_bfloat16* qs = q_s[set];
        __nv_bfloat16* ps = p_s[set];
        const int split_start = own.split_start;
        const int split_end   = own.split_end;
        const int ctid        = cw * 32 + lane;
        // q rows, rotated into the codec frame, by the set alone while the producers decode the
        // first tiles.
        if (own.live) {
            for (int chunk = ctid; chunk < kQRows * (D / 8); chunk += SetWarps * 32) {
                const int row = chunk / (D / 8);
                const int d   = (chunk - row * (D / 8)) * 8;
                int q_head    = 0;
                int token     = 0;
                gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
                int4 value = make_int4(0, 0, 0, 0);
                if (row < row_count && gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                    value = load_vec<int4>(&q[gqa_q_index<Geometry>(q_head, d, token)]);
                }
                store_vec(&qs[row * D + gqa_small_t_tc_swz(row, d)], value);
            }
            onepass_set_sync(set);
            for (int row = cw; row < row_count; row += SetWarps) {
                float reg[8];
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    reg[s] = __bfloat162float(qs[row * D + gqa_small_t_tc_swz(row, s * 32 + lane)]);
                }
                hq_fwht256_sign(reg, signs_s, 0, lane);
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    qs[row * D + gqa_small_t_tc_swz(row, s * 32 + lane)] = __float2bfloat16(reg[s]);
                }
            }
            onepass_set_sync(set);
        }

        const int a_mat    = lane >> 3;
        const int a_rin    = lane & 7;
        const int a_rowoff = a_rin + ((a_mat & 1) << 3);
        const int a_coloff = (a_mat >> 1) << 3;
        const int b_rin    = lane & 7;
        const int b_koff   = ((lane >> 3) & 1) << 3;
        int qabs0 = -1, qabs1 = -1;
        {
            int q_head = 0, token0 = 0, token1 = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(qk_row0, tokens, kv_head, q_head, token0);
            gqa_small_t_tc_row_to_qt<Geometry>(qk_row1, tokens, kv_head, q_head, token1);
            if (qk_warp) {
                qabs0 = (qk_row0 < row_count) ? pos[token0] : -1;
                qabs1 = (qk_row1 < row_count) ? pos[token1] : -1;
            }
        }
        auto skip = [&](int e) {
            wait_full(e);
            release(e);
        };
        for (int kb = 0; kb < key_blocks; ++kb) {
            const int k0     = first_tile + kb * Bc;
            const bool twice = kb >= split_lo && kb < split_hi;
            const int eb     = kb < split_lo ? 2 * kb
                                             : (kb < split_hi ? 2 * split_lo + 4 * (kb - split_lo)
                                                              : 2 * kb + 2 * (split_hi - split_lo));
            const int ek = twice ? eb + 2 * set : eb;
            const int ev = ek + 1;
            if (twice && set == 1) {
                skip(eb);
                skip(eb + 1);
            }
            if (!(own.live != 0 && k0 >= own.first_tile && k0 < own.first_tile + own.key_blocks * Bc)) {
                skip(ek);
                skip(ev);
                continue;
            }
            wait_full(ek);
            const __nv_bfloat16* k_s = ring_s[ek % Ring];

            float score[2][4];
            if (qk_warp) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
                }
                {
                    std::uint32_t abase[4], bbase[4];
                    swz256_bases(abase, smem_addr(qs), qk_group * 16 + a_rowoff, a_coloff);
                    swz256_bases(bbase, smem_addr(k_s), (qk_half * 2 + (lane >> 4)) * 8 + b_rin, b_koff);
                    unsigned af[2][4], bf[2][4];
                    ldsm_swz256_x4<0>(af[0], abase);
                    ldsm_swz256_x4<0>(bf[0], bbase);
                    auto qk_step = [&](auto kc) {
                        constexpr int k = decltype(kc)::value;
                        if constexpr (k + 1 < QKKs) {
                            ldsm_swz256_x4<k + 1>(af[(k + 1) & 1], abase);
                            ldsm_swz256_x4<k + 1>(bf[(k + 1) & 1], bbase);
                        }
                        const unsigned(&a)[4] = af[k & 1];
                        const unsigned(&b)[4] = bf[k & 1];
                        mma_bf16(score[0][0], score[0][1], score[0][2], score[0][3], a[0], a[1], a[2], a[3], b[0],
                                 b[1]);
                        mma_bf16(score[1][0], score[1][1], score[1][2], score[1][3], a[0], a[1], a[2], a[3], b[2],
                                 b[3]);
                    };
                    [&]<int... K>(std::integer_sequence<int, K...>) {
                        (qk_step(std::integral_constant<int, K>{}), ...);
                    }(std::make_integer_sequence<int, QKKs>{});
                }
                float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col0 = (qk_half * 2 + j) * 8 + 2 * lid;
                    const int key0 = k0 + col0;
                    const int key1 = col0 + 1 + k0;
                    score[j][0] = (qk_row0 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs0)
                                      ? score[j][0] * p.scale
                                      : -CUDART_INF_F;
                    score[j][1] = (qk_row0 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs0)
                                      ? score[j][1] * p.scale
                                      : -CUDART_INF_F;
                    score[j][2] = (qk_row1 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs1)
                                      ? score[j][2] * p.scale
                                      : -CUDART_INF_F;
                    score[j][3] = (qk_row1 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs1)
                                      ? score[j][3] * p.scale
                                      : -CUDART_INF_F;
                    bm0 = fmaxf(bm0, fmaxf(score[j][0], score[j][1]));
                    bm1 = fmaxf(bm1, fmaxf(score[j][2], score[j][3]));
                }
                bm0 = warp_max<4>(bm0, FullMask);
                bm1 = warp_max<4>(bm1, FullMask);
                if (lid == 0) {
                    max_s[set][qk_half][qk_row0] = bm0;
                    max_s[set][qk_half][qk_row1] = bm1;
                }
            }
            onepass_set_sync(set);  // the K slot read; both halves' maxima published
            release(ek);

            if (qk_warp) {
                const float bm0    = fmaxf(max_s[set][0][qk_row0], max_s[set][1][qk_row0]);
                const float bm1    = fmaxf(max_s[set][0][qk_row1], max_s[set][1][qk_row1]);
                const float nm0    = fmaxf(m0, bm0);
                const float nm1    = fmaxf(m1, bm1);
                const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx((m0 - nm0) * Log2E);
                const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx((m1 - nm1) * Log2E);
                __nv_bfloat16* p_g = ps + qk_group * 16 * Bc;
                float part0[2], part1[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col0  = (qk_half * 2 + j) * 8 + 2 * lid;
                    const int col1  = col0 + 1;
                    const float p00 = (nm0 > -CUDART_INF_F && score[j][0] > -CUDART_INF_F)
                                          ? exp2_approx((score[j][0] - nm0) * Log2E)
                                          : 0.0f;
                    const float p01 = (nm0 > -CUDART_INF_F && score[j][1] > -CUDART_INF_F)
                                          ? exp2_approx((score[j][1] - nm0) * Log2E)
                                          : 0.0f;
                    const float p10 = (nm1 > -CUDART_INF_F && score[j][2] > -CUDART_INF_F)
                                          ? exp2_approx((score[j][2] - nm1) * Log2E)
                                          : 0.0f;
                    const float p11 = (nm1 > -CUDART_INF_F && score[j][3] > -CUDART_INF_F)
                                          ? exp2_approx((score[j][3] - nm1) * Log2E)
                                          : 0.0f;
                    part0[j] = p00 + p01;
                    part1[j] = p10 + p11;
                    p_g[gid * Bc + gqa_small_t_tc_swz32(gid, col0)]           = __float2bfloat16(p00);
                    p_g[gid * Bc + gqa_small_t_tc_swz32(gid, col1)]           = __float2bfloat16(p01);
                    p_g[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col0)] = __float2bfloat16(p10);
                    p_g[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col1)] = __float2bfloat16(p11);
                }
                if (qk_half == 0) {
                    float b0 = 0.0f, b1 = 0.0f;
                    b0 += part0[0];
                    b1 += part1[0];
                    b0 += part0[1];
                    b1 += part1[1];
                    sum_lo_s[set][qk_group][0][lane] = b0;
                    sum_lo_s[set][qk_group][1][lane] = b1;
                    if (lid == 0) {
                        alpha_s[set][qk_row0] = alpha0;
                        alpha_s[set][qk_row1] = alpha1;
                    }
                } else {
                    sum_hi_s[set][qk_group][0][lane] = part0[0];
                    sum_hi_s[set][qk_group][1][lane] = part0[1];
                    sum_hi_s[set][qk_group][2][lane] = part1[0];
                    sum_hi_s[set][qk_group][3][lane] = part1[1];
                }
                m0 = nm0;
                m1 = nm1;
            }
            onepass_set_sync(set);  // P, the rescales and the sums published

            if (qk_warp) {
                float b0 = sum_lo_s[set][qk_group][0][lane];
                float b1 = sum_lo_s[set][qk_group][1][lane];
                b0 += sum_hi_s[set][qk_group][0][lane];
                b1 += sum_hi_s[set][qk_group][2][lane];
                b0 += sum_hi_s[set][qk_group][1][lane];
                b1 += sum_hi_s[set][qk_group][3][lane];
                b0 = warp_sum<4>(b0, FullMask);
                b1 = warp_sum<4>(b1, FullMask);
                const float alpha0 = alpha_s[set][qk_row0];
                const float alpha1 = alpha_s[set][qk_row1];
                l0 = l0 * alpha0 + b0;
                l1 = l1 * alpha1 + b1;
            }

            wait_full(ev);
            const __nv_bfloat16* v_s = ring_s[ev % Ring];
            {
                const int vrow         = (lane >> 4) * 16 + b_koff + b_rin;
                const std::uint32_t vb = smem_addr(v_s) + 512u * static_cast<std::uint32_t>(vrow);
                unsigned vf[OutNt][4];
                ldsm_x4_t<0>(vf[0], vb + 16u * static_cast<std::uint32_t>((cw * OutNt + 0) ^ b_rin));
                ldsm_x4_t<0>(vf[1], vb + 16u * static_cast<std::uint32_t>((cw * OutNt + 1) ^ b_rin));
                ldsm_x4_t<0>(vf[2], vb + 16u * static_cast<std::uint32_t>((cw * OutNt + 2) ^ b_rin));
                ldsm_x4_t<0>(vf[3], vb + 16u * static_cast<std::uint32_t>((cw * OutNt + 3) ^ b_rin));
                release(ev);
                const std::uint32_t pb = smem_addr(ps) + 64u * static_cast<std::uint32_t>(a_rowoff);
                const std::uint32_t p0 = pb + 16u * static_cast<std::uint32_t>((0 + (a_coloff >> 3)) ^ (a_rowoff & 3));
                const std::uint32_t p1 = pb + 16u * static_cast<std::uint32_t>((2 + (a_coloff >> 3)) ^ (a_rowoff & 3));
                unsigned pfa[Groups][2][4];
                ldsm_x4<0>(pfa[0][0], p0);
                ldsm_x4<0>(pfa[0][1], p1);
                ldsm_x4<1024>(pfa[1][0], p0);
                ldsm_x4<1024>(pfa[1][1], p1);
                ldsm_x4<2048>(pfa[2][0], p0);
                ldsm_x4<2048>(pfa[2][1], p1);
#pragma unroll
                for (int g = 0; g < Groups; ++g) {
                    const float alpha0 = alpha_s[set][g * 16 + gid];
                    const float alpha1 = alpha_s[set][g * 16 + gid + 8];
                    const unsigned(&pf)[2][4] = pfa[g];
#pragma unroll
                    for (int n = 0; n < OutNt; ++n) {
                        acc[g][n][0] *= alpha0;
                        acc[g][n][1] *= alpha0;
                        acc[g][n][2] *= alpha1;
                        acc[g][n][3] *= alpha1;
                        mma_bf16(acc[g][n][0], acc[g][n][1], acc[g][n][2], acc[g][n][3], pf[0][0], pf[0][1],
                                 pf[0][2], pf[0][3], vf[n][0], vf[n][1]);
                        mma_bf16(acc[g][n][0], acc[g][n][1], acc[g][n][2], acc[g][n][3], pf[1][0], pf[1][1],
                                 pf[1][2], pf[1][3], vf[n][2], vf[n][3]);
                    }
                }
            }
            if (twice && set == 0) {
                skip(eb + 2);
                skip(eb + 3);
            }
        }
        onepass_regs_dec<kHqOnePassLaunchRegs>();
    }
    __syncthreads();  // every entry released; q no longer read

    // ---- the epilogue, the production kernel's, for each live chunk ----
    if (warp < Consumers && own.live) {
        float* pm = partial_m(set);
        float* pl = partial_l(set);
        if (qk_warp && qk_half == 0 && lid == 0) {
            if (qk_row0 < row_count) {
                int q_head = 0;
                int token  = 0;
                gqa_small_t_tc_row_to_qt<Geometry>(qk_row0, tokens, kv_head, q_head, token);
                pm[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m0;
                pl[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l0;
            }
            if (qk_row1 < row_count) {
                int q_head = 0;
                int token  = 0;
                gqa_small_t_tc_row_to_qt<Geometry>(qk_row1, tokens, kv_head, q_head, token);
                pm[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m1;
                pl[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l1;
            }
        }
        __nv_bfloat16* qs = q_s[set];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
            for (int n = 0; n < OutNt; ++n) {
                const int d0   = (cw * OutNt + n) * 8 + 2 * lid;
                const int d1   = d0 + 1;
                const int row0 = g * 16 + gid;
                const int row1 = row0 + 8;
                if (row0 < row_count) {
                    qs[row0 * D + d0] = __float2bfloat16(acc[g][n][0]);
                    qs[row0 * D + d1] = __float2bfloat16(acc[g][n][1]);
                }
                if (row1 < row_count) {
                    qs[row1 * D + d0] = __float2bfloat16(acc[g][n][2]);
                    qs[row1 * D + d1] = __float2bfloat16(acc[g][n][3]);
                }
            }
        }
    }
    __syncthreads();
    for (int rr = warp; rr < Sets * Br; rr += Warps) {
        const int s   = rr / Br;
        const int row = rr - s * Br;
        if (bnd[s].live == 0 || row >= tokens_of[s] * Geometry::GroupSize) { continue; }
        float reg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { reg[i] = __bfloat162float(q_s[s][row * D + i * 32 + lane]); }
        hq_ifwht256_sign(reg, signs_s, 0, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) { q_s[s][row * D + i * 32 + lane] = __float2bfloat16(reg[i]); }
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < Sets; ++s) {
        if (bnd[s].live == 0) { continue; }
        const int tk      = tokens_of[s];
        __nv_bfloat16* pa = partial_acc(s);
        for (int chunk = tid; chunk < tk * Geometry::GroupSize * (D / 8); chunk += Threads) {
            const int row = chunk / (D / 8);
            const int d   = (chunk - row * (D / 8)) * 8;
            int q_head    = 0;
            int token     = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tk, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                const std::int64_t dst = gqa_partial_acc_index<Geometry>(q_head, d, token, split, tk);
                store_vec(&pa[dst], load_vec<int4>(&q_s[s][row * D + d]));
            }
        }
    }
    pdl::publish();
#endif // IGNIS_HQ_VERIFY_ONEPASS
}

} // namespace ignis_hq_verify
