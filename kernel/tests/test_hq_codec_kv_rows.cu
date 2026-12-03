// P4-03 (GitHub #119): the hq-e8-2b codec's measured-tolerance test at this
// model's real 27B geometry -- OURS, not vendored. The vendored oracle
// (kernel/vendor/tools/test_kv/test_hq_codec.cu, built as
// ignis_hq_codec_test) already proves the codec's internal correctness
// against an FP64 brute-force nearest-point search on a synthetic Gaussian
// corpus with random signs and a fixed (kv_head=0, role=K) seed; this test
// does not repeat any of that. It answers the part of the ticket the
// vendored oracle cannot: what the codec's round-trip error actually IS on
// real captured K/V rows at this model's 4-kv-head / 256-head-dim geometry,
// broken down by depth (GQA layer ordinal) and role (K vs V), and it derives
// its enforced tolerance FROM that measurement rather than copying one from
// elsewhere -- GitHub #96 is the project's own record of what copying a
// tolerance costs.
//
// Fixture: kernel/tests/fixtures/hq_kv_rows_27b.bin (+ its
// .provenance.json sidecar), captured once from a real prefill of the real
// qwen3.8-27b-nvfp4full-v2 artifact by
// crates/core/tests/hq_kv_fixture_capture_gpu.rs. A missing, truncated or
// corrupt fixture is a HARD FAILURE (ADR 0006 / docs/agents/testing.md:
// compute tests never skip), naming that capture test as how to regenerate
// it. The path is resolved from IGNIS_HQ_KV_FIXTURE_PATH, a compile
// definition kernel/tests/CMakeLists.txt sets from
// CMAKE_CURRENT_SOURCE_DIR -- never a relative path, which would depend on
// whatever directory CTest happens to run from. A second registration,
// ignis_hq_codec_kv_rows_flash_next_test, runs the same measurement on real
// Flash-Next rows (hq_kv_rows_flash_next.bin, spec flash-next/04 acceptance
// 7), IGNIS_HQ_KV_FLASH_NEXT selecting the tolerances derived from them.
//
// Uses the engine's REAL rotation (hq_engine_sign / hq_engine_signs_fill,
// not the vendored oracle's random per-run sign vector) and REAL per-row
// dither seeds (hq_dither_row_seed(kv_head, position, role_v), each row
// seeded with the true (kv_head, position, role) triple the fixture
// recorded it under, reconstructed from the fixture's documented row
// order) -- a measurement that sets a shipped tolerance must be taken
// through the exact transform and seeding the production engine applies,
// not a stand-in.
//
// Follows the vendored oracle's check()/g_failed convention so the two read
// alike; no SKIP_RETURN_CODE anywhere this file is registered
// (kernel/tests/CMakeLists.txt).

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ops/kernel/hq_codec.cuh"

#include "hq_decode_lean.cuh"
#include "hq_decode_lean_oracle.cuh"

using namespace ninfer::ops;

#ifndef IGNIS_HQ_KV_FIXTURE_PATH
#error "IGNIS_HQ_KV_FIXTURE_PATH must be defined by kernel/tests/CMakeLists.txt"
#endif

namespace {

int g_failed = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "  FAIL: %s\n", msg);
        ++g_failed;
    }
}

double bf16_bits_to_float(std::uint16_t bits) {
    __nv_bfloat16 v;
    std::memcpy(&v, &bits, sizeof(bits));
    return __bfloat162float(v);
}

std::uint16_t float_to_bf16_bits(float f) {
    const __nv_bfloat16 v = __float2bfloat16(f);
    std::uint16_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

#define CUDA_CHECK(expr)                                                                        \
    do {                                                                                        \
        const cudaError_t _err = (expr);                                                        \
        if (_err != cudaSuccess) {                                                              \
            std::fprintf(stderr, "FATAL: %s failed: %s\n", #expr, cudaGetErrorString(_err));    \
            std::exit(EXIT_FAILURE);                                                            \
        }                                                                                        \
    } while (0)

// ---- fixture ----------------------------------------------------------------

// Corruption/version detection, not cryptography -- mirrors
// crates/core/tests/hq_kv_fixture_capture_gpu.rs's fnv1a64 exactly.
std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t n) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

struct Fixture {
    std::uint32_t head_dim       = 0;
    std::uint32_t kv_heads       = 0;
    std::uint32_t role_count     = 0;
    std::vector<std::uint32_t> layer_ordinals;
    std::uint32_t first_position = 0;
    std::uint32_t rows_per_block = 0;
    std::uint32_t total_rows     = 0;
    // total_rows * head_dim raw bf16 bit patterns, row order:
    // for layer in layer_ordinals { for role in [K,V] { for kv_head in
    // 0..kv_heads { for position in first_position..+rows_per_block {
    // head_dim x u16 } } } } -- documented in the fixture's own
    // .provenance.json "row_order" field.
    std::vector<std::uint16_t> rows;
};

[[noreturn]] void fatal_fixture(const char* path, const char* why) {
    std::fprintf(stderr,
                "FATAL: fixture %s is invalid: %s\n"
                "Regenerate it: stop ninfer, then `scripts/gpu-profile.ps1` (or, scoped, "
                "`cargo test -p ignis-core --features cuda -- --ignored "
                "hq_kv_fixture_capture_gpu --test-threads=1` after a `scripts/gpu-preflight.ps1` "
                "pass) -- see crates/core/tests/hq_kv_fixture_capture_gpu.rs.\n",
                path, why);
    std::exit(EXIT_FAILURE);
}

// Reads and fully validates the fixture: magic, format version, head_dim,
// the declared row count's internal consistency, the file size against the
// header's own accounting, and the FNV-1a64 payload checksum. Every failure
// path here is fatal (ADR 0006): a missing or corrupt fixture proves
// nothing about the codec, so it must never read as a skip.
Fixture load_fixture(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) {
        std::fprintf(stderr,
                    "FATAL: cannot open fixture %s (%s)\n"
                    "Regenerate it: stop ninfer, then `scripts/gpu-profile.ps1` -- see "
                    "crates/core/tests/hq_kv_fixture_capture_gpu.rs.\n",
                    path, std::strerror(errno));
        std::exit(EXIT_FAILURE);
    }
    std::vector<std::uint8_t> data;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (size < 0) {
        std::fclose(f);
        fatal_fixture(path, "cannot determine file size");
    }
    data.resize(static_cast<std::size_t>(size));
    const std::size_t got = data.empty() ? 0 : std::fread(data.data(), 1, data.size(), f);
    std::fclose(f);
    if (got != data.size()) { fatal_fixture(path, "short read"); }

    constexpr std::size_t kFixedHeaderBytes = 8 /*magic*/ + 4 * 6 /*version..layer_count*/;
    if (data.size() < kFixedHeaderBytes) { fatal_fixture(path, "truncated header"); }
    if (std::memcmp(data.data(), "IGNHQKV1", 8) != 0) { fatal_fixture(path, "bad magic"); }

    auto read_u32 = [&](std::size_t off) {
        std::uint32_t v;
        std::memcpy(&v, data.data() + off, 4);
        return v;
    };

    std::size_t off              = 8;
    const std::uint32_t version  = read_u32(off);
    off += 4;
    if (version != 1) { fatal_fixture(path, "unsupported format_version (expected 1)"); }

    Fixture fx;
    fx.head_dim   = read_u32(off); off += 4;
    fx.kv_heads   = read_u32(off); off += 4;
    fx.role_count = read_u32(off); off += 4;
    const std::uint32_t layer_count = read_u32(off); off += 4;

    const std::size_t tail_bytes = 4u * layer_count + 4 * 3 + 8;
    if (data.size() < off + tail_bytes) { fatal_fixture(path, "truncated header (layers/tail)"); }

    fx.layer_ordinals.resize(layer_count);
    for (std::uint32_t i = 0; i < layer_count; ++i) {
        fx.layer_ordinals[i] = read_u32(off);
        off += 4;
    }
    fx.first_position = read_u32(off); off += 4;
    fx.rows_per_block = read_u32(off); off += 4;
    fx.total_rows     = read_u32(off); off += 4;
    std::uint64_t checksum;
    std::memcpy(&checksum, data.data() + off, 8);
    off += 8;

    if (fx.head_dim != static_cast<std::uint32_t>(kHqHeadDim)) {
        fatal_fixture(path, "head_dim does not match kHqHeadDim (fixture was captured for a "
                            "different geometry)");
    }
    const std::uint64_t expected_rows = static_cast<std::uint64_t>(layer_count) * fx.role_count *
                                        fx.kv_heads * fx.rows_per_block;
    if (expected_rows != fx.total_rows) {
        fatal_fixture(path, "total_rows does not match layer_count * role_count * kv_heads * "
                            "rows_per_block");
    }
    const std::size_t payload_bytes = static_cast<std::size_t>(fx.total_rows) * fx.head_dim * 2;
    if (data.size() != off + payload_bytes) {
        fatal_fixture(path, "file size does not match the header's declared payload size");
    }
    const std::uint64_t actual_checksum = fnv1a64(data.data() + off, payload_bytes);
    if (actual_checksum != checksum) {
        fatal_fixture(path, "FNV-1a64 checksum mismatch over the row payload (corrupted)");
    }

    fx.rows.resize(static_cast<std::size_t>(fx.total_rows) * fx.head_dim);
    std::memcpy(fx.rows.data(), data.data() + off, payload_bytes);
    return fx;
}

// Row index -> (layer_index, role, kv_head, position). ONE canonical
// definition, used identically on host (for grouping the measurement) and
// on device (for seeding); the fixture's row order guarantees this matches
// what was actually captured.
struct RowId {
    int layer_index;
    int role; // 0 = K, 1 = V
    int kv_head;
    int position;
};

__host__ __device__ inline RowId decompose_row(int r, int role_count, int kv_heads,
                                               int rows_per_block, int first_position) {
    const int block_size = kv_heads * rows_per_block;
    const int per_layer  = role_count * block_size;
    const int layer_index = r / per_layer;
    const int rem1        = r % per_layer;
    const int role         = rem1 / block_size;
    const int rem2         = rem1 % block_size;
    const int kv_head       = rem2 / rows_per_block;
    const int pos_off       = rem2 % rows_per_block;
    return RowId{layer_index, role, kv_head, first_position + pos_off};
}

// ---- device kernels -----------------------------------------------------------

__global__ void fill_engine_signs_kernel(std::int8_t* signs) { hq_engine_signs_fill(signs); }

__global__ void encode_kv_rows_kernel(const __nv_bfloat16* rows, const std::int8_t* signs,
                                      std::uint8_t* codes, std::uint8_t* meta, int n_rows,
                                      int role_count, int kv_heads, int rows_per_block,
                                      int first_position) {
    extern __shared__ float smem[];
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n_rows) { return; }
    const RowId id = decompose_row(warp, role_count, kv_heads, rows_per_block, first_position);
    float* u             = smem + (threadIdx.x >> 5) * (kHqSmemFloatsPerRow + kHqSmemSymbolsPerRow);
    std::uint32_t* syms  = reinterpret_cast<std::uint32_t*>(u + kHqSmemFloatsPerRow);
    hq_encode_row_warp(rows + static_cast<std::size_t>(warp) * kHqHeadDim, signs, 0, u, syms,
                       codes + static_cast<std::size_t>(warp) * kHqRowBudgetBytes,
                       meta + static_cast<std::size_t>(warp) * kHqMetaBytes,
                       hq_dither_row_seed(id.kv_head, id.position, id.role == 1));
}

__global__ void decode_kv_rows_kernel(const std::uint8_t* codes, const std::uint8_t* meta,
                                      __nv_bfloat16* out, int n_rows, int role_count,
                                      int kv_heads, int rows_per_block, int first_position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) { return; }
    const RowId id = decompose_row(i, role_count, kv_heads, rows_per_block, first_position);
    hq_decode_row_thread(codes + static_cast<std::size_t>(i) * kHqRowBudgetBytes,
                         meta + static_cast<std::size_t>(i) * kHqMetaBytes,
                         out + static_cast<std::size_t>(i) * kHqHeadDim,
                         hq_dither_row_seed(id.kv_head, id.position, id.role == 1));
}

// The prompt scratch decoder's two spellings of the 8-lane group decode:
// symbols staged into the output row itself (every caller but one), and
// symbols staged in shared memory with each lattice word moved as one vector
// (the prompt scratch kernel, gqa_attention_prefill_hq.cuh). Same threads per
// block as that kernel, eight lanes per row.
constexpr int kGroupDecodeThreads = 256;

__global__ void group_decode_rows_kernel(const std::uint8_t* codes, const std::uint8_t* meta,
                                         __nv_bfloat16* staged_in_row,
                                         __nv_bfloat16* staged_on_chip, int n_rows,
                                         int role_count, int kv_heads, int rows_per_block,
                                         int first_position) {
    __shared__ __align__(16) std::uint16_t symbols[(kGroupDecodeThreads / 8) * kHqHeadDim];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid >> 3;
    if (row >= n_rows) { return; }
    const int lane8 = tid & 7;
    const RowId id  = decompose_row(row, role_count, kv_heads, rows_per_block, first_position);
    const std::uint64_t seed = hq_dither_row_seed(id.kv_head, id.position, id.role == 1);
    const std::uint8_t* row_codes = codes + static_cast<std::size_t>(row) * kHqRowBudgetBytes;
    const std::uint8_t* row_meta  = meta + static_cast<std::size_t>(row) * kHqMetaBytes;
    hq_decode_row_group(row_codes, row_meta,
                        staged_in_row + static_cast<std::size_t>(row) * kHqHeadDim, lane8, 0, seed);
    hq_decode_row_group<true>(row_codes, row_meta,
                              staged_on_chip + static_cast<std::size_t>(row) * kHqHeadDim, lane8, 0,
                              seed, symbols + (threadIdx.x / 8) * kHqHeadDim);
}

// GitHub #268: the verify attention kernel's throughput decoder
// (hq_decode_row_group_fast), the fourth way, called exactly as the kernel
// calls it: every lane of every warp together, each 8-lane group decoding its
// row in place with the symbols staged in the output row itself, into the XOR
// swizzle the kernel gives key row r of a tile (xor_chunk = r & 7), and groups
// without a row taking part inactive. The reference group decode writes the
// same placement next to it. With `inactive_mod` > 0, every row r with
// r % inactive_mod == inactive_mod - 1 is inactive as well, and its output row
// must keep the sentinel the host filled it with. Seeds are passed per row,
// so the same kernel serves every corpus below.
__global__ void fast_decode_rows_kernel(const std::uint8_t* codes, const std::uint8_t* meta,
                                        const std::uint64_t* seeds,
                                        __nv_bfloat16* reference_swizzled,
                                        __nv_bfloat16* fast_swizzled, int n_rows,
                                        int inactive_mod) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int row   = tid >> 3;
    const int lane8 = tid & 7;
    const bool real = row < n_rows;
    const int at    = real ? row : 0;
    const std::uint8_t* row_codes = codes + static_cast<std::size_t>(at) * kHqRowBudgetBytes;
    const std::uint8_t* row_meta  = meta + static_cast<std::size_t>(at) * kHqMetaBytes;
    const std::size_t out_row     = static_cast<std::size_t>(at) * kHqHeadDim;
    if (real) {
        hq_decode_row_group<true>(row_codes, row_meta, reference_swizzled + out_row, lane8,
                                  row & 7, seeds[row]);
    }
    const bool active =
        real && (inactive_mod == 0 || row % inactive_mod != inactive_mod - 1);
    hq_decode_row_group_fast(row_codes, row_meta, fast_swizzled + out_row, lane8, at & 7,
                             real ? seeds[row] : 0ull, active);
}

// GitHub #571: the warp-specialized verify route (kernel/src/hq_verify_ws.cuh) decodes with
// hq_decode_row_group_lean, the fifth way, called here as that route's decode warps call it:
// each warp decodes four rows, one per 8-lane group, from code and meta rows staged in shared
// memory in the route's layout (the four rows' codes, then their meta), into a tile of shared
// memory whose rows are 512-byte aligned, the tile's row r at xor_chunk r & 7. Each block first
// copies its 32 output rows' current contents into the tile, so an inactive row keeps the
// host's sentinel, decodes there and copies them back. The reference group decode writes the
// same placement next to it, from the rows in global memory.
__global__ void lean_decode_rows_kernel(const std::uint8_t* codes, const std::uint8_t* meta,
                                        const std::uint64_t* seeds,
                                        __nv_bfloat16* reference_swizzled,
                                        __nv_bfloat16* lean_swizzled, int n_rows,
                                        int inactive_mod) {
    constexpr int kCallRows   = 4;  // rows per decode-warp call
    constexpr int kStageBytes = kCallRows * (kHqRowBudgetBytes + kHqMetaBytes);
    __shared__ __align__(1024) __nv_bfloat16 tile[(kGroupDecodeThreads / 8) * kHqHeadDim];
    __shared__ __align__(16) std::uint8_t stage[kGroupDecodeThreads / 32][kStageBytes];
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int row   = tid >> 3;
    const int lane8 = tid & 7;
    const int row_g = (threadIdx.x >> 3) & (kCallRows - 1);
    const bool real = row < n_rows;
    const int at    = real ? row : 0;
    const std::uint8_t* row_codes = codes + static_cast<std::size_t>(at) * kHqRowBudgetBytes;
    const std::uint8_t* row_meta  = meta + static_cast<std::size_t>(at) * kHqMetaBytes;
    const std::size_t out_row     = static_cast<std::size_t>(at) * kHqHeadDim;
    __nv_bfloat16* staged         = tile + (threadIdx.x >> 3) * kHqHeadDim;
    std::uint8_t* call            = stage[threadIdx.x >> 5];
    std::uint8_t* call_codes      = call + row_g * kHqRowBudgetBytes;
    std::uint8_t* call_meta       = call + kCallRows * kHqRowBudgetBytes + row_g * kHqMetaBytes;
    if (lane8 < kHqRowBudgetBytes / 16) {
        reinterpret_cast<uint4*>(call_codes)[lane8] =
            reinterpret_cast<const uint4*>(row_codes)[lane8];
    } else if (lane8 == kHqRowBudgetBytes / 16) {
        *reinterpret_cast<uint2*>(call_meta) = *reinterpret_cast<const uint2*>(row_meta);
    }
    if (real) {
        hq_decode_row_group<true>(row_codes, row_meta, reference_swizzled + out_row, lane8,
                                  row & 7, seeds[row]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            reinterpret_cast<uint4*>(staged)[lane8 * 4 + j] =
                reinterpret_cast<const uint4*>(lean_swizzled + out_row)[lane8 * 4 + j];
        }
    }
    __syncwarp();
    const bool active =
        real && (inactive_mod == 0 || row % inactive_mod != inactive_mod - 1);
    ignis_hq_verify::hq_decode_row_group_lean(call_codes, call_meta, staged, lane8, at & 7,
                                              real ? seeds[row] : 0ull, active);
    __syncwarp();
    if (real) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            reinterpret_cast<uint4*>(lean_swizzled + out_row)[lane8 * 4 + j] =
                reinterpret_cast<const uint4*>(staged)[lane8 * 4 + j];
        }
    }
}

// GitHub #779: the lean decode against its oracle, hq_decode_row_group_lean_oracle
// (kernel/tests/hq_decode_lean_oracle.cuh, the body before #779 took instructions out of it),
// byte for byte. Both are called as the route's decode warps call them: each warp fills a tile of
// 32 rows of 512 bytes in shared memory, row r at xor_chunk r & 7, so every swizzle value occurs,
// by eight calls of four rows, one per 8-lane group, from the four rows' codes and then their meta
// staged in shared memory in the route's layout. The tile starts as a sentinel no decode writes
// and is copied out whole, so a row decoded inactive must keep it and a stray store shows.
constexpr int kOracleTileRows      = 32;
constexpr int kOracleWarpsPerBlock = 2;

__host__ __device__ inline std::uint16_t oracle_sentinel(long long r, int e) {
    return static_cast<std::uint16_t>(0xA5A5u ^ static_cast<unsigned>(r * 131 + e * 7));
}

template <bool Oracle>
__global__ void lean_tiles_kernel(const std::uint8_t* codes, const std::uint8_t* meta,
                                  const std::uint64_t* seeds, const std::uint8_t* active,
                                  __nv_bfloat16* out, long long n_rows) {
    constexpr int kCallRows   = 4;
    constexpr int kStageBytes = kCallRows * (kHqRowBudgetBytes + kHqMetaBytes);
    __shared__ __align__(1024) __nv_bfloat16 tile[kOracleWarpsPerBlock][kOracleTileRows * kHqHeadDim];
    __shared__ __align__(16) std::uint8_t stage[kOracleWarpsPerBlock][kStageBytes];
    const int w          = static_cast<int>(threadIdx.x >> 5);
    const int lane       = static_cast<int>(threadIdx.x & 31u);
    const long long row0 = (static_cast<long long>(blockIdx.x) * kOracleWarpsPerBlock + w) * kOracleTileRows;
    if (row0 >= n_rows) { return; }
    auto* t16 = reinterpret_cast<std::uint16_t*>(tile[w]);
    for (int i = lane; i < kOracleTileRows * kHqHeadDim; i += 32) {
        t16[i] = oracle_sentinel(row0 + i / kHqHeadDim, i % kHqHeadDim);
    }
    __syncwarp();
    for (int j = 0; j < kOracleTileRows / kCallRows; ++j) {
        const long long r = row0 + j * kCallRows;  // the call's first row
        if (lane < kCallRows * kHqRowBudgetBytes / 16) {
            reinterpret_cast<uint4*>(stage[w])[lane] =
                reinterpret_cast<const uint4*>(codes + r * kHqRowBudgetBytes)[lane];
        } else if (lane < kCallRows * kHqRowBudgetBytes / 16 + kCallRows * kHqMetaBytes / 16) {
            const int m = lane - kCallRows * kHqRowBudgetBytes / 16;
            reinterpret_cast<uint4*>(stage[w] + kCallRows * kHqRowBudgetBytes)[m] =
                reinterpret_cast<const uint4*>(meta + r * kHqMetaBytes)[m];
        }
        __syncwarp();
        const int row_g          = lane >> 3;
        const int lane8          = lane & 7;
        const int key_l          = j * kCallRows + row_g;
        const long long rr       = row0 + key_l;
        const bool act           = active[rr] != 0;
        __nv_bfloat16* dst       = &tile[w][key_l * kHqHeadDim];
        const std::uint8_t* cc   = &stage[w][row_g * kHqRowBudgetBytes];
        const std::uint8_t* mm   = &stage[w][kCallRows * kHqRowBudgetBytes + row_g * kHqMetaBytes];
        if constexpr (Oracle) {
            ignis_hq_oracle::hq_decode_row_group_lean_oracle(cc, mm, dst, lane8, key_l & 7, seeds[rr], act);
        } else {
            ignis_hq_verify::hq_decode_row_group_lean(cc, mm, dst, lane8, key_l & 7, seeds[rr], act);
        }
        __syncwarp();
    }
    for (int i = lane; i < kOracleTileRows * kHqHeadDim / 8; i += 32) {
        reinterpret_cast<uint4*>(out + row0 * kHqHeadDim)[i] = reinterpret_cast<const uint4*>(tile[w])[i];
    }
}

__global__ void fixture_seeds_kernel(std::uint64_t* seeds, int n_rows, int role_count,
                                     int kv_heads, int rows_per_block, int first_position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) { return; }
    const RowId id = decompose_row(i, role_count, kv_heads, rows_per_block, first_position);
    seeds[i]       = hq_dither_row_seed(id.kv_head, id.position, id.role == 1);
}

__global__ void listed_seeds_kernel(std::uint64_t* seeds, int n_rows, const int* kv_heads_in,
                                    const int* positions_in, const std::uint8_t* roles_in) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) { return; }
    seeds[i] = hq_dither_row_seed(kv_heads_in[i], positions_in[i], roles_in[i] != 0);
}

__global__ void thread_decode_seeded_kernel(const std::uint8_t* codes, const std::uint8_t* meta,
                                            const std::uint64_t* seeds, __nv_bfloat16* out,
                                            int n_rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) { return; }
    hq_decode_row_thread(codes + static_cast<std::size_t>(i) * kHqRowBudgetBytes,
                         meta + static_cast<std::size_t>(i) * kHqMetaBytes,
                         out + static_cast<std::size_t>(i) * kHqHeadDim, seeds[i]);
}

// Differing elements between the fast decoder and each reference, over n rows
// already on device, in two launches: every row active, then every third row
// inactive over a sentinel-filled output. `thread_rows` (host, linear) is the
// per-thread decode, or null where that decoder is not a reference (rows the
// engine never writes, whose streams the per-thread reader bounds by their
// used bits).
struct FastDecodeDiffs {
    std::size_t elements = 0;
    std::size_t vs_group = 0;          // all rows active: fast vs the group decode, same placement
    std::size_t vs_thread = 0;         // all rows active: fast vs the per-thread decode
    std::size_t masked_vs_group = 0;   // every third row inactive: the active rows vs the group decode
    std::size_t inactive_touched = 0;  // elements of inactive rows that lost the sentinel
};

FastDecodeDiffs fast_decode_diffs(const std::uint8_t* d_codes, const std::uint8_t* d_meta,
                                  const std::uint64_t* d_seeds, int n_rows,
                                  const std::vector<std::uint16_t>* thread_rows,
                                  bool lean = false) {
    constexpr int kInactiveMod = 3;
    const std::size_t n_elems = static_cast<std::size_t>(n_rows) * kHqHeadDim;
    __nv_bfloat16 *d_reference, *d_fast;
    CUDA_CHECK(cudaMalloc(&d_reference, n_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_fast, n_elems * 2));
    const long long threads = static_cast<long long>(n_rows) * 8;
    const int blocks = static_cast<int>((threads + kGroupDecodeThreads - 1) / kGroupDecodeThreads);
    std::vector<std::uint16_t> reference(n_elems), fast(n_elems), masked(n_elems);
    auto decode = [&](int inactive_mod) {
        if (lean) {
            lean_decode_rows_kernel<<<blocks, kGroupDecodeThreads>>>(
                d_codes, d_meta, d_seeds, d_reference, d_fast, n_rows, inactive_mod);
        } else {
            fast_decode_rows_kernel<<<blocks, kGroupDecodeThreads>>>(
                d_codes, d_meta, d_seeds, d_reference, d_fast, n_rows, inactive_mod);
        }
    };
    decode(0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(reference.data(), d_reference, n_elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fast.data(), d_fast, n_elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(d_fast, 0xFF, n_elems * 2));
    decode(kInactiveMod);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(masked.data(), d_fast, n_elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_reference));
    CUDA_CHECK(cudaFree(d_fast));
    FastDecodeDiffs d;
    d.elements = n_elems;
    for (int r = 0; r < n_rows; ++r) {
        const std::size_t row = static_cast<std::size_t>(r) * kHqHeadDim;
        const bool inactive   = r % kInactiveMod == kInactiveMod - 1;
        for (int e = 0; e < kHqHeadDim; ++e) {
            const std::size_t at = row + static_cast<std::size_t>(e ^ ((r & 7) << 3));
            d.vs_group += fast[at] != reference[at] ? 1 : 0;
            if (thread_rows != nullptr) { d.vs_thread += fast[at] != (*thread_rows)[row + e] ? 1 : 0; }
            if (inactive) {
                d.inactive_touched += masked[at] != 0xFFFFu ? 1 : 0;
            } else {
                d.masked_vs_group += masked[at] != reference[at] ? 1 : 0;
            }
        }
    }
    return d;
}

void check_fast_decode(const FastDecodeDiffs& d, const char* corpus, bool with_thread,
                       const char* way = "fast group decode (the verify kernel's call)") {
    std::printf("%s on %s: %zu elements; differing vs the group decode %zu", way, corpus,
                d.elements, d.vs_group);
    if (with_thread) { std::printf(", vs the per-thread decode %zu", d.vs_thread); }
    std::printf("; with every third row inactive: %zu differing, %zu inactive elements written\n",
                d.masked_vs_group, d.inactive_touched);
    check(d.vs_group == 0 && d.masked_vs_group == 0,
          (std::string(way) + " disagrees with hq_decode_row_group").c_str());
    check(d.inactive_touched == 0, (std::string(way) + " wrote an inactive row").c_str());
    if (with_thread) {
        check(d.vs_thread == 0,
              (std::string(way) + " disagrees with hq_decode_row_thread").c_str());
    }
}

// A corpus of the oracle comparison on the host: n rows (whole tiles; padding rows inactive),
// their codes, meta, dither seeds and active flags.
struct OracleCorpus {
    long long n = 0;
    std::vector<std::uint8_t> codes, meta, active;
    std::vector<std::uint64_t> seeds;
    void resize(long long rows) {
        n = (rows + kOracleTileRows - 1) / kOracleTileRows * kOracleTileRows;
        codes.assign(static_cast<std::size_t>(n) * kHqRowBudgetBytes, 0);
        meta.assign(static_cast<std::size_t>(n) * kHqMetaBytes, 0);
        active.assign(static_cast<std::size_t>(n), 0);
        seeds.assign(static_cast<std::size_t>(n), 0);
    }
};

// The decode paths the corpora reach, counted from their meta, so a corpus that stops reaching
// one fails rather than passing on less.
struct OracleTally {
    long long rows = 0, general_k = 0, high_k = 0, unwritten = 0, inactive = 0;
    long long fast[4] = {0, 0, 0, 0};  // by escalation
    void add(const OracleCorpus& c) {
        for (long long r = 0; r < c.n; ++r) {
            const std::uint8_t* m = &c.meta[static_cast<std::size_t>(r) * kHqMetaBytes];
            const unsigned used   = m[3] | ((m[4] & 3u) << 8);
            const unsigned k      = m[2] & 0xFu;
            ++rows;
            if (!c.active[r]) {
                ++inactive;
            } else if (used == 0) {
                ++unwritten;
            } else if (k > static_cast<unsigned>(kHqMaxRiceK)) {
                ++high_k;
            } else if (k != 0) {
                ++general_k;
            } else {
                ++fast[(m[2] >> 4) & 3u];
            }
        }
    }
};

// The lean decode and its oracle over the corpus (lean_tiles_kernel): every byte of the two
// outputs the same, and every element of an inactive row still the sentinel.
void check_lean_against_oracle(const char* corpus, const OracleCorpus& c, OracleTally& tally) {
    tally.add(c);
    const std::size_t out_bytes = static_cast<std::size_t>(c.n) * kHqHeadDim * 2;
    std::uint8_t *d_codes, *d_meta, *d_active;
    std::uint64_t* d_seeds;
    __nv_bfloat16 *d_oracle, *d_lean;
    CUDA_CHECK(cudaMalloc(&d_codes, c.codes.size()));
    CUDA_CHECK(cudaMalloc(&d_meta, c.meta.size()));
    CUDA_CHECK(cudaMalloc(&d_active, c.active.size()));
    CUDA_CHECK(cudaMalloc(&d_seeds, c.seeds.size() * 8));
    CUDA_CHECK(cudaMalloc(&d_oracle, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_lean, out_bytes));
    CUDA_CHECK(cudaMemcpy(d_codes, c.codes.data(), c.codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_meta, c.meta.data(), c.meta.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_active, c.active.data(), c.active.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seeds, c.seeds.data(), c.seeds.size() * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_oracle, 0x11, out_bytes));
    CUDA_CHECK(cudaMemset(d_lean, 0x22, out_bytes));
    const long long tiles = c.n / kOracleTileRows;
    const unsigned blocks = static_cast<unsigned>((tiles + kOracleWarpsPerBlock - 1) / kOracleWarpsPerBlock);
    lean_tiles_kernel<true><<<blocks, kOracleWarpsPerBlock * 32>>>(d_codes, d_meta, d_seeds, d_active,
                                                                     d_oracle, c.n);
    CUDA_CHECK(cudaGetLastError());
    lean_tiles_kernel<false><<<blocks, kOracleWarpsPerBlock * 32>>>(d_codes, d_meta, d_seeds, d_active,
                                                                      d_lean, c.n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> oracle(out_bytes / 2), lean(out_bytes / 2);
    CUDA_CHECK(cudaMemcpy(oracle.data(), d_oracle, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lean.data(), d_lean, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_meta));
    CUDA_CHECK(cudaFree(d_active));
    CUDA_CHECK(cudaFree(d_seeds));
    CUDA_CHECK(cudaFree(d_oracle));
    CUDA_CHECK(cudaFree(d_lean));
    const bool same = std::memcmp(oracle.data(), lean.data(), out_bytes) == 0;
    long long differ = 0, first = -1, inactive_touched = 0;
    for (std::size_t i = 0; i < lean.size(); ++i) {
        const long long r = static_cast<long long>(i / kHqHeadDim);
        if (!same && lean[i] != oracle[i]) {
            if (first < 0) { first = static_cast<long long>(i); }
            ++differ;
        }
        if (!c.active[r] && lean[i] != oracle_sentinel(r, static_cast<int>(i % kHqHeadDim))) {
            ++inactive_touched;
        }
    }
    std::printf("lean decode vs its oracle on %s: %lld rows, %zu bytes, %lld elements differ, "
                "%lld inactive elements written",
                corpus, c.n, out_bytes, differ, inactive_touched);
    if (first >= 0) {
        const long long r     = first / kHqHeadDim;
        const std::uint8_t* m = &c.meta[static_cast<std::size_t>(r) * kHqMetaBytes];
        std::printf(" (first: row %lld element %lld, oracle %04x, lean %04x; active %d, meta "
                    "%02x %02x %02x %02x %02x)",
                    r, first % kHqHeadDim, oracle[first], lean[first], c.active[r], m[0], m[1], m[2],
                    m[3], m[4]);
    }
    std::printf("\n");
    check(same, (std::string("the lean decode disagrees with its oracle on ") + corpus).c_str());
    check(inactive_touched == 0,
          (std::string("the lean decode wrote an inactive row on ") + corpus).c_str());
}

std::uint64_t splitmix64(std::uint64_t& s) {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void set_code_word(std::uint8_t* codes, int w, std::uint32_t v) { std::memcpy(codes + 4 * w, &v, 4); }

// A k = 0 meta with these used bits, escalation and norm (the decode reads nothing else).
void fast_path_meta(std::uint8_t* m, unsigned used, unsigned escalation, std::uint16_t norm) {
    std::memset(m, 0, kHqMetaBytes);
    std::memcpy(m, &norm, 2);
    m[2] = static_cast<std::uint8_t>(escalation << 4);
    m[3] = static_cast<std::uint8_t>(used & 0xFFu);
    m[4] = static_cast<std::uint8_t>((used >> 8) & 3u);
}

// Un-rotate a decoded (rotated-frame) row back to the original frame, the
// same inverse transform a real consumer applies once per output row
// (hq_codec.cuh's own docs) -- reuses the vendored hq_ifwht256_sign exactly,
// no reimplementation.
__global__ void unrotate_rows_kernel(const __nv_bfloat16* rotated, const std::int8_t* signs,
                                     __nv_bfloat16* original, int n_rows) {
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n_rows) { return; }
    const int lane = static_cast<int>(threadIdx.x & 31u);
    float reg[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        reg[s] = __bfloat162float(
            rotated[static_cast<std::size_t>(warp) * kHqHeadDim + s * 32 + lane]);
    }
    hq_ifwht256_sign(reg, signs, 0, lane);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        original[static_cast<std::size_t>(warp) * kHqHeadDim + s * 32 + lane] =
            __float2bfloat16(reg[s]);
    }
}

// Same as encode_kv_rows_kernel, but for the deliberately heavy-tailed arm
// below: that corpus is a small, separately indexed buffer, each row
// carrying the true (kv_head, position, role) triple of the real row it was
// copied and amplified from (arrays, not a formula).
__global__ void encode_rows_with_seeds_kernel(const __nv_bfloat16* rows, const std::int8_t* signs,
                                              std::uint8_t* codes, std::uint8_t* meta, int n_rows,
                                              const int* kv_heads_in, const int* positions_in,
                                              const std::uint8_t* roles_in) {
    extern __shared__ float smem[];
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n_rows) { return; }
    float* u            = smem + (threadIdx.x >> 5) * (kHqSmemFloatsPerRow + kHqSmemSymbolsPerRow);
    std::uint32_t* syms = reinterpret_cast<std::uint32_t*>(u + kHqSmemFloatsPerRow);
    hq_encode_row_warp(rows + static_cast<std::size_t>(warp) * kHqHeadDim, signs, 0, u, syms,
                       codes + static_cast<std::size_t>(warp) * kHqRowBudgetBytes,
                       meta + static_cast<std::size_t>(warp) * kHqMetaBytes,
                       hq_dither_row_seed(kv_heads_in[warp], positions_in[warp],
                                          roles_in[warp] != 0));
}

// ---- byte-occupancy check -----------------------------------------------------
//
// Every row's code plane must be exactly kHqRowBudgetBytes (64) and its meta
// plane exactly kHqMetaBytes (8) -- guaranteed by the fixed-stride buffers
// themselves, so the property actually worth checking is the documented
// stored-stream invariant (hq_codec.cuh's header comment): the tail of the
// row past its used bits is zero. That is a genuine per-row occupancy
// property distinct from the bit-count check the vendored oracle already
// does ([3] budget invariant there checks only that used_bits <= 512).
//
// Checked at 32-bit WORD granularity, not raw byte granularity: the stream
// is word-addressed everywhere it is produced or consumed (HqBitReader,
// hq_decode_row_group's two-word lane windows, the packer's
// `atomicOr(&syms[pos >> 5], ...)`), and each word's 32 bits are packed
// MSB-first while the codes buffer is a little-endian byte view of those
// same uint32 values -- so byte index and bitstream position are NOT the
// same sequence (byte 0 of a word holds that word's LAST 8 stream bits, not
// its first). A raw byte-index boundary check silently compares the wrong
// bytes; comparing whole words to zero sidesteps that reversal entirely
// (endianness cannot matter to an equality-with-zero test) while still
// checking real content, not just the bit count.
bool row_byte_occupancy_ok(const std::uint8_t* meta_row, const std::uint8_t* codes_row) {
    const unsigned used_bits =
        static_cast<unsigned>(meta_row[3]) | (static_cast<unsigned>(meta_row[4] & 3) << 8);
    if (used_bits == 0 || used_bits > 512u) { return false; }
    const unsigned tail_start_word = (used_bits + 31) / 32;
    const auto* words              = reinterpret_cast<const std::uint32_t*>(codes_row);
    for (unsigned w = tail_start_word; w < static_cast<unsigned>(kHqRowBudgetBytes) / 4; ++w) {
        if (words[w] != 0u) { return false; }
    }
    return true;
}

bool row_is_terminal_fallback(const std::uint8_t* codes_row) {
    for (int b = 0; b < 32; ++b) {
        if (codes_row[b] != 0xFFu) { return false; }
    }
    return true;
}

double median_of(std::vector<double> v) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct GroupStats {
    int layer_ordinal = 0;
    int role          = 0;
    int rows          = 0;
    int escalated     = 0;
    int fallback      = 0;
    double sig        = 0.0;
    double noise      = 0.0;
    double cos_xy     = 0.0;
    double cos_xx     = 0.0;
    double cos_yy     = 0.0;
    std::vector<double> rel_l2;
};

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    const Fixture fx = load_fixture(IGNIS_HQ_KV_FIXTURE_PATH);
    const int layer_count = static_cast<int>(fx.layer_ordinals.size());
    const int role_count  = static_cast<int>(fx.role_count);
    const int kv_heads    = static_cast<int>(fx.kv_heads);
    const int rows_per_block = static_cast<int>(fx.rows_per_block);
    const int first_position = static_cast<int>(fx.first_position);
    const int n_rows          = static_cast<int>(fx.total_rows);
    std::printf("fixture: %s -- %d rows (%d layers x %d roles x %d kv_heads x %d positions), "
                "head_dim %u\n",
                IGNIS_HQ_KV_FIXTURE_PATH, n_rows, layer_count, role_count, kv_heads,
                rows_per_block, fx.head_dim);

    // ---- engine signs, real rows on device --------------------------------
    std::int8_t* d_signs;
    CUDA_CHECK(cudaMalloc(&d_signs, kHqHeadDim));
    fill_engine_signs_kernel<<<1, 256>>>(d_signs);
    CUDA_CHECK(cudaDeviceSynchronize());

    __nv_bfloat16* d_rows;
    CUDA_CHECK(cudaMalloc(&d_rows, fx.rows.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_rows, fx.rows.data(), fx.rows.size() * 2, cudaMemcpyHostToDevice));

    std::uint8_t* d_codes;
    std::uint8_t* d_meta;
    CUDA_CHECK(cudaMalloc(&d_codes, static_cast<std::size_t>(n_rows) * kHqRowBudgetBytes));
    CUDA_CHECK(cudaMalloc(&d_meta, static_cast<std::size_t>(n_rows) * kHqMetaBytes));

    constexpr int kWarpsPerBlock = 8;
    const std::size_t smem_bytes =
        kWarpsPerBlock * (kHqSmemFloatsPerRow + kHqSmemSymbolsPerRow) * 4;
    encode_kv_rows_kernel<<<(n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32,
                           smem_bytes>>>(d_rows, d_signs, d_codes, d_meta, n_rows, role_count,
                                        kv_heads, rows_per_block, first_position);
    CUDA_CHECK(cudaDeviceSynchronize());

    __nv_bfloat16* d_decoded_rotated;
    CUDA_CHECK(cudaMalloc(&d_decoded_rotated, fx.rows.size() * 2));
    decode_kv_rows_kernel<<<(n_rows + 255) / 256, 256>>>(d_codes, d_meta, d_decoded_rotated,
                                                        n_rows, role_count, kv_heads,
                                                        rows_per_block, first_position);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- the prompt scratch decoder's on-chip staging is bit-exact ---------
    // Upstream's fork (cometkim feat/1m-context, 2026-09-10) moved the group
    // decode's temporary symbols out of the output row; that is only a port if
    // every real row decodes to the same bits both ways and to the per-thread
    // reference decode above.
    {
        __nv_bfloat16* d_in_row;
        __nv_bfloat16* d_on_chip;
        CUDA_CHECK(cudaMalloc(&d_in_row, fx.rows.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_on_chip, fx.rows.size() * 2));
        const long long group_threads = static_cast<long long>(n_rows) * 8;
        group_decode_rows_kernel<<<static_cast<int>((group_threads + kGroupDecodeThreads - 1) /
                                                    kGroupDecodeThreads),
                                   kGroupDecodeThreads>>>(d_codes, d_meta, d_in_row, d_on_chip,
                                                          n_rows, role_count, kv_heads,
                                                          rows_per_block, first_position);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<std::uint16_t> thread_rows(fx.rows.size());
        std::vector<std::uint16_t> in_row(fx.rows.size());
        std::vector<std::uint16_t> on_chip(fx.rows.size());
        CUDA_CHECK(cudaMemcpy(thread_rows.data(), d_decoded_rotated, thread_rows.size() * 2,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(in_row.data(), d_in_row, in_row.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(
            cudaMemcpy(on_chip.data(), d_on_chip, on_chip.size() * 2, cudaMemcpyDeviceToHost));
        std::size_t differ_in_row = 0, differ_thread = 0;
        for (std::size_t i = 0; i < on_chip.size(); ++i) {
            differ_in_row += on_chip[i] != in_row[i] ? 1 : 0;
            differ_thread += on_chip[i] != thread_rows[i] ? 1 : 0;
        }
        std::printf("group decode, symbols on chip vs in the row: %zu of %zu elements differ; "
                    "vs the per-thread decode: %zu\n",
                    differ_in_row, on_chip.size(), differ_thread);
        check(differ_in_row == 0, "on-chip symbol staging changes a decoded bit");
        check(differ_thread == 0, "on-chip group decode disagrees with hq_decode_row_thread");
        CUDA_CHECK(cudaFree(d_in_row));
        CUDA_CHECK(cudaFree(d_on_chip));
    }

    // ---- the verify kernel's throughput decoder is bit-exact (GitHub #268) --
    // The fourth way: every real row, through both of its call-site shapes,
    // against the reference group decode and the per-thread decode.
    std::uint64_t* d_seeds;
    CUDA_CHECK(cudaMalloc(&d_seeds, static_cast<std::size_t>(n_rows) * sizeof(std::uint64_t)));
    fixture_seeds_kernel<<<(n_rows + 255) / 256, 256>>>(d_seeds, n_rows, role_count, kv_heads,
                                                        rows_per_block, first_position);
    CUDA_CHECK(cudaGetLastError());
    {
        std::vector<std::uint16_t> thread_rows(fx.rows.size());
        CUDA_CHECK(cudaMemcpy(thread_rows.data(), d_decoded_rotated, thread_rows.size() * 2,
                              cudaMemcpyDeviceToHost));
        check_fast_decode(fast_decode_diffs(d_codes, d_meta, d_seeds, n_rows, &thread_rows),
                          "the real rows", true);
        check_fast_decode(fast_decode_diffs(d_codes, d_meta, d_seeds, n_rows, &thread_rows, true),
                          "the real rows", true, "lean group decode (the ws12 route's call)");
    }

    // Rows the engine's encoder never writes, built from real rows: every
    // branch of the decoder that real rows do not reach (never written, an
    // out-of-range or a general Rice k, stream tails that are not zero, fewer
    // than 256 terminators, more than 256, a lone terminator at the last bit,
    // the terminal fallback). The reference group decode is the oracle here.
    {
        constexpr int kCases = 9, kPerCase = 16;
        const int n_edge     = kCases * kPerCase;
        std::vector<std::uint8_t> ecodes(static_cast<std::size_t>(n_edge) * kHqRowBudgetBytes);
        std::vector<std::uint8_t> emeta(static_cast<std::size_t>(n_edge) * kHqMetaBytes);
        std::vector<std::uint8_t> hc(static_cast<std::size_t>(n_rows) * kHqRowBudgetBytes);
        std::vector<std::uint8_t> hm(static_cast<std::size_t>(n_rows) * kHqMetaBytes);
        std::vector<std::uint64_t> hseeds(static_cast<std::size_t>(n_rows));
        CUDA_CHECK(cudaMemcpy(hc.data(), d_codes, hc.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hm.data(), d_meta, hm.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hseeds.data(), d_seeds, hseeds.size() * 8, cudaMemcpyDeviceToHost));
        std::vector<std::uint64_t> eseeds(static_cast<std::size_t>(n_edge));
        auto set_word = [](std::uint8_t* codes, int w, std::uint32_t v) {
            std::memcpy(codes + 4 * w, &v, 4);
        };
        for (int e = 0; e < n_edge; ++e) {
            const int kind = e / kPerCase;
            const int src  = (e * 509) % n_rows;
            std::uint8_t* c = &ecodes[static_cast<std::size_t>(e) * kHqRowBudgetBytes];
            std::uint8_t* m = &emeta[static_cast<std::size_t>(e) * kHqMetaBytes];
            std::memcpy(c, &hc[static_cast<std::size_t>(src) * kHqRowBudgetBytes], kHqRowBudgetBytes);
            std::memcpy(m, &hm[static_cast<std::size_t>(src) * kHqMetaBytes], kHqMetaBytes);
            eseeds[e] = hseeds[src];
            const unsigned used = static_cast<unsigned>(m[3]) | ((m[4] & 3u) << 8);
            switch (kind) {
            case 0: std::memset(m, 0, kHqMetaBytes); break;                 // never written
            case 1: m[2] = static_cast<std::uint8_t>((m[2] & 0xF0u) | 9u); break;  // k > max
            case 2: m[2] = static_cast<std::uint8_t>((m[2] & 0xF0u) | 2u); break;  // general k
            case 3:                                                           // non-zero tail
                for (unsigned b = (used + 31) / 32 * 4; b < kHqRowBudgetBytes; ++b) { c[b] = 0xA5u; }
                break;
            case 4:                                                           // < 256 terminators
                for (int w = 12; w < 16; ++w) { set_word(c, w, 0u); }
                break;
            case 5:                                                           // > 256 terminators
                std::memset(c, 0xFF, kHqRowBudgetBytes);
                break;
            case 6:                                                           // one terminator, last bit
                std::memset(c, 0, kHqRowBudgetBytes);
                set_word(c, 15, 1u);
                break;
            case 7:                                                           // no terminator at all
                std::memset(c, 0, kHqRowBudgetBytes);
                break;
            default:                                                          // terminal fallback row
                std::memset(c, 0, kHqRowBudgetBytes);
                std::memset(c, 0xFF, 32);
                m[2] = 0u;
                m[3] = 0u;
                m[4] = 1u;
                break;
            }
        }
        std::uint8_t *d_ecodes, *d_emeta;
        std::uint64_t* d_eseeds;
        CUDA_CHECK(cudaMalloc(&d_ecodes, ecodes.size()));
        CUDA_CHECK(cudaMalloc(&d_emeta, emeta.size()));
        CUDA_CHECK(cudaMalloc(&d_eseeds, eseeds.size() * 8));
        CUDA_CHECK(cudaMemcpy(d_ecodes, ecodes.data(), ecodes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emeta, emeta.data(), emeta.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eseeds, eseeds.data(), eseeds.size() * 8, cudaMemcpyHostToDevice));
        check_fast_decode(fast_decode_diffs(d_ecodes, d_emeta, d_eseeds, n_edge, nullptr),
                          "rows the encoder never writes", false);
        check_fast_decode(fast_decode_diffs(d_ecodes, d_emeta, d_eseeds, n_edge, nullptr, true),
                          "rows the encoder never writes", false,
                          "lean group decode (the ws12 route's call)");
        CUDA_CHECK(cudaFree(d_ecodes));
        CUDA_CHECK(cudaFree(d_emeta));
        CUDA_CHECK(cudaFree(d_eseeds));
    }

    // ---- the lean decode against its oracle, byte for byte (GitHub #779) ----
    // The real rows, all active and with every third inactive; their streams under every norm
    // bit pattern (infinities, NaNs, subnormals) at each escalation; random rows in which fast,
    // general-k, out-of-range-k, never-written and inactive groups share warps; and structured
    // streams (no terminator, all ones, one terminator at each bit, about 256 terminators, empty
    // or full words, chains of very unequal length), each at every position of the tile.
    {
        OracleTally tally;
        OracleCorpus fixture_rows;
        fixture_rows.resize(n_rows);
        CUDA_CHECK(cudaMemcpy(fixture_rows.codes.data(), d_codes,
                              static_cast<std::size_t>(n_rows) * kHqRowBudgetBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fixture_rows.meta.data(), d_meta,
                              static_cast<std::size_t>(n_rows) * kHqMetaBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fixture_rows.seeds.data(), d_seeds,
                              static_cast<std::size_t>(n_rows) * 8, cudaMemcpyDeviceToHost));
        for (int r = 0; r < n_rows; ++r) { fixture_rows.active[r] = 1; }
        check_lean_against_oracle("the real rows", fixture_rows, tally);
        {
            OracleCorpus c = fixture_rows;
            for (int r = 0; r < n_rows; ++r) { c.active[r] = r % 3 == 2 ? 0 : 1; }
            check_lean_against_oracle("the real rows, every third inactive", c, tally);
        }

        {
            OracleCorpus c;
            c.resize(65536LL * 4);
            for (long long r = 0; r < c.n; ++r) {
                const long long src = (r * 7919) % n_rows;
                std::memcpy(&c.codes[r * kHqRowBudgetBytes], &fixture_rows.codes[src * kHqRowBudgetBytes],
                            kHqRowBudgetBytes);
                std::uint8_t* m = &c.meta[r * kHqMetaBytes];
                std::memcpy(m, &fixture_rows.meta[src * kHqMetaBytes], kHqMetaBytes);
                const std::uint16_t norm = static_cast<std::uint16_t>(r & 0xFFFF);
                std::memcpy(m, &norm, 2);
                m[2] = static_cast<std::uint8_t>((m[2] & 0x0Fu) | (((r >> 16) & 3u) << 4));
                c.seeds[r]  = fixture_rows.seeds[src] ^ static_cast<std::uint64_t>(r);
                c.active[r] = 1;
            }
            check_lean_against_oracle("every norm bit pattern at escalations 0..3 (real streams)", c, tally);
        }

        constexpr int kRandomBatches = 32;
        std::uint64_t rng = 0x1234ABCD5678EF01ull;
        for (int b = 0; b < kRandomBatches; ++b) {
            OracleCorpus c;
            c.resize(65536);
            for (long long r = 0; r < c.n; ++r) {
                std::uint8_t* code = &c.codes[r * kHqRowBudgetBytes];
                // A row's stream density, a set bit's probability 1/64 .. 63/64.
                static const int kDensityShift[] = {6, 3, 2, 1, -2, -3, -6};
                const int dens = kDensityShift[splitmix64(rng) % 7];
                for (int w = 0; w < kHqRowBudgetBytes / 4; ++w) {
                    const std::uint64_t pick = splitmix64(rng);
                    std::uint32_t v;
                    switch (pick % 16) {
                    case 0: case 1: v = 0u; break;
                    case 2: v = 0xFFFFFFFFu; break;
                    case 3: v = 1u << (pick >> 8) % 32; break;
                    default: {
                        const int sh = dens < 0 ? -dens : dens;
                        std::uint32_t mask = 0xFFFFFFFFu;
                        for (int i = 0; i < sh; ++i) { mask &= static_cast<std::uint32_t>(splitmix64(rng)); }
                        v = dens < 0 ? ~mask : mask;
                    }
                    }
                    set_code_word(code, w, v);
                }
                std::uint8_t* m = &c.meta[r * kHqMetaBytes];
                const std::uint64_t mz = splitmix64(rng);
                std::memcpy(m, &mz, kHqMetaBytes);  // a random norm and offsets
                const unsigned sel = static_cast<unsigned>(splitmix64(rng) % 100);
                unsigned k = 0, used = 1 + static_cast<unsigned>(splitmix64(rng) % 1023);
                if (sel < 6) {
                    k = 1 + static_cast<unsigned>(splitmix64(rng) % 7);   // a general k
                } else if (sel < 10) {
                    k = 8 + static_cast<unsigned>(splitmix64(rng) % 8);   // k past kHqMaxRiceK
                } else if (sel < 14) {
                    used = 0;                                                // never written
                }
                m[2] = static_cast<std::uint8_t>(k | ((mz >> 20) & 0x30u));
                m[3] = static_cast<std::uint8_t>(used & 0xFFu);
                m[4] = static_cast<std::uint8_t>((m[4] & 0xFCu) | ((used >> 8) & 3u));
                c.seeds[r]  = splitmix64(rng);
                c.active[r] = (splitmix64(rng) % 100) < 85 ? 1 : 0;
            }
            const std::string name = "random rows, batch " + std::to_string(b);
            check_lean_against_oracle(name.c_str(), c, tally);
        }

        {
            std::vector<std::vector<std::uint32_t>> streams;
            streams.push_back(std::vector<std::uint32_t>(16, 0u));           // no terminator
            streams.push_back(std::vector<std::uint32_t>(16, 0xFFFFFFFFu));  // 512 terminators
            for (int bit = 0; bit < 512; ++bit) {                            // one terminator
                std::vector<std::uint32_t> s(16, 0u);
                s[bit / 32] = 0x80000000u >> (bit % 32);
                streams.push_back(s);
            }
            for (int count : {255, 256, 257, 128, 300}) {                    // exactly count, spread
                std::vector<std::uint32_t> s(16, 0u);
                for (int i = 0; i < count; ++i) {
                    const int bit = static_cast<int>((static_cast<long long>(i) * 512) / count);
                    s[bit / 32] |= 0x80000000u >> (bit % 32);
                }
                streams.push_back(s);
            }
            for (int pat = 0; pat < 4; ++pat) {                              // empty or full x0, x1
                std::vector<std::uint32_t> s(16);
                for (int w = 0; w < 16; ++w) {
                    const bool even = (w & 1) == 0;
                    s[w] = pat == 0 ? (even ? 0u : 0x55555555u)
                         : pat == 1 ? (even ? 0x55555555u : 0u)
                         : pat == 2 ? (even ? 0xFFFFFFFFu : 0x00010000u)
                                    : (even ? 0x00000001u : 0xFFFFFFFFu);
                }
                streams.push_back(s);
            }
            {                                                                // the last bit only
                std::vector<std::uint32_t> s(16, 0u);
                s[15] = 1u;
                streams.push_back(s);
            }
            OracleCorpus c;
            c.resize(static_cast<long long>(streams.size()) * kOracleTileRows * 2);
            long long r = 0;
            for (std::size_t si = 0; si < streams.size(); ++si) {
                for (int copy = 0; copy < kOracleTileRows * 2; ++copy, ++r) {
                    for (int w = 0; w < 16; ++w) { set_code_word(&c.codes[r * kHqRowBudgetBytes], w, streams[si][w]); }
                    fast_path_meta(&c.meta[r * kHqMetaBytes], 1 + static_cast<unsigned>((si * 37 + copy) % 512),
                                   static_cast<unsigned>(copy & 3), static_cast<std::uint16_t>(0x3C00u + si + copy));
                    c.seeds[r]  = 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(r + 1);
                    c.active[r] = copy < kOracleTileRows || (copy % 5 != 4) ? 1 : 0;
                }
            }
            check_lean_against_oracle("structured streams at every tile position", c, tally);
        }

        std::printf("lean decode vs its oracle: %lld rows: fast at escalation 0 / 1 / 2 / 3: %lld / %lld / "
                    "%lld / %lld, general k %lld, k > %d %lld, never written %lld, inactive %lld\n",
                    tally.rows, tally.fast[0], tally.fast[1], tally.fast[2], tally.fast[3],
                    tally.general_k, kHqMaxRiceK, tally.high_k, tally.unwritten, tally.inactive);
        check(tally.fast[0] > 0 && tally.fast[1] > 0 && tally.fast[2] > 0 && tally.fast[3] > 0 &&
                  tally.general_k > 0 && tally.high_k > 0 && tally.unwritten > 0 && tally.inactive > 0,
              "the oracle corpora no longer reach every decode path");
    }

    __nv_bfloat16* d_reconstructed;
    CUDA_CHECK(cudaMalloc(&d_reconstructed, fx.rows.size() * 2));
    unrotate_rows_kernel<<<(n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32>>>(
        d_decoded_rotated, d_signs, d_reconstructed, n_rows);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint8_t> hmeta(static_cast<std::size_t>(n_rows) * kHqMetaBytes);
    std::vector<std::uint8_t> hcodes(static_cast<std::size_t>(n_rows) * kHqRowBudgetBytes);
    std::vector<std::uint16_t> hreconstructed(fx.rows.size());
    CUDA_CHECK(cudaMemcpy(hmeta.data(), d_meta, hmeta.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hcodes.data(), d_codes, hcodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hreconstructed.data(), d_reconstructed, hreconstructed.size() * 2,
                         cudaMemcpyDeviceToHost));

    // ---- byte-occupancy check (every row, escalated included) -------------
    int byte_bad = 0, byte_bad_escalated = 0, escalated_checked = 0;
    for (int r = 0; r < n_rows; ++r) {
        const std::uint8_t* meta_row  = &hmeta[static_cast<std::size_t>(r) * kHqMetaBytes];
        const std::uint8_t* codes_row = &hcodes[static_cast<std::size_t>(r) * kHqRowBudgetBytes];
        const bool escalated          = ((meta_row[2] >> 4) & 3u) != 0;
        if (escalated) { ++escalated_checked; }
        if (!row_byte_occupancy_ok(meta_row, codes_row)) {
            ++byte_bad;
            if (escalated) { ++byte_bad_escalated; }
        }
    }
    std::printf("[budget] byte-occupancy check: %d/%d rows exactly %d+%d bytes with correct "
                "tail-zero padding (%d of them escalated; %d escalated rows failed)\n",
                n_rows - byte_bad, n_rows, kHqRowBudgetBytes, kHqMetaBytes, escalated_checked,
                byte_bad_escalated);
    check(byte_bad == 0, "a row's code plane is not exactly the fixed budget with zero tail "
                        "padding past ceil(used_bits/8)");

    // ---- per-(layer, role) round-trip measurement --------------------------
    std::vector<GroupStats> groups(static_cast<std::size_t>(layer_count) * role_count);
    for (int li = 0; li < layer_count; ++li) {
        for (int ro = 0; ro < role_count; ++ro) {
            GroupStats& g   = groups[static_cast<std::size_t>(li) * role_count + ro];
            g.layer_ordinal = static_cast<int>(fx.layer_ordinals[li]);
            g.role          = ro;
        }
    }
    int fallback_total = 0;
    for (int r = 0; r < n_rows; ++r) {
        const RowId id = decompose_row(r, role_count, kv_heads, rows_per_block, first_position);
        GroupStats& g  = groups[static_cast<std::size_t>(id.layer_index) * role_count + id.role];
        ++g.rows;
        const std::uint8_t* meta_row  = &hmeta[static_cast<std::size_t>(r) * kHqMetaBytes];
        const std::uint8_t* codes_row = &hcodes[static_cast<std::size_t>(r) * kHqRowBudgetBytes];
        if (((meta_row[2] >> 4) & 3u) != 0) { ++g.escalated; }
        if (row_is_terminal_fallback(codes_row)) {
            ++g.fallback;
            ++fallback_total;
        }

        double err2 = 0.0, sig2 = 0.0;
        for (int d = 0; d < kHqHeadDim; ++d) {
            const double orig  = bf16_bits_to_float(fx.rows[static_cast<std::size_t>(r) * kHqHeadDim + d]);
            const double recon = bf16_bits_to_float(hreconstructed[static_cast<std::size_t>(r) * kHqHeadDim + d]);
            const double e     = recon - orig;
            err2 += e * e;
            sig2 += orig * orig;
            g.cos_xy += orig * recon;
            g.cos_xx += orig * orig;
            g.cos_yy += recon * recon;
        }
        g.sig += sig2;
        g.noise += err2;
        g.rel_l2.push_back(sig2 > 0.0 ? std::sqrt(err2 / sig2) : 0.0);
    }
    check(fallback_total == 0, "a real captured row hit the terminal fallback (silently zeroed "
                              "K/V) instead of the alpha-halving rescue");

    std::printf("\n[per-layer/per-role round-trip error, real captured rows]\n");
    std::printf("%-6s %-4s %6s %10s %10s %10s %10s %6s %6s\n", "layer", "role", "rows",
               "med_relL2", "max_relL2", "cosine", "snr_dB", "esc", "fbk");
    double overall_sig = 0.0, overall_noise = 0.0, overall_cos_xy = 0.0, overall_cos_xx = 0.0,
          overall_cos_yy = 0.0;
    double worst_group_median = 0.0, worst_group_max = 0.0;
    double min_group_cosine = 1.0, min_group_snr = 1e300;
    for (auto& g : groups) {
        const double med   = median_of(g.rel_l2);
        const double worst = g.rel_l2.empty() ? 0.0 : *std::max_element(g.rel_l2.begin(), g.rel_l2.end());
        const double cosn  = g.cos_xy / (std::sqrt(g.cos_xx) * std::sqrt(g.cos_yy) + 1e-300);
        const double snr   = 10.0 * std::log10(g.sig / g.noise);
        std::printf("%-6d %-4s %6d %10.6f %10.6f %10.6f %10.2f %6d %6d\n", g.layer_ordinal,
                   g.role == 0 ? "K" : "V", g.rows, med, worst, cosn, snr, g.escalated,
                   g.fallback);
        worst_group_median = std::max(worst_group_median, med);
        worst_group_max     = std::max(worst_group_max, worst);
        min_group_cosine     = std::min(min_group_cosine, cosn);
        min_group_snr         = std::min(min_group_snr, snr);
        overall_sig += g.sig;
        overall_noise += g.noise;
        overall_cos_xy += g.cos_xy;
        overall_cos_xx += g.cos_xx;
        overall_cos_yy += g.cos_yy;
    }
    const double overall_cosine = overall_cos_xy / (std::sqrt(overall_cos_xx) * std::sqrt(overall_cos_yy) + 1e-300);
    const double overall_snr    = 10.0 * std::log10(overall_sig / overall_noise);
    std::printf("%-6s %-4s %6d %10s %10s %10.6f %10.2f\n", "ALL", "-", n_rows, "-", "-",
               overall_cosine, overall_snr);
    std::printf("[summary] worst per-group median relL2 %.6f, worst per-group max relL2 %.6f, "
                "min per-group cosine %.6f, min per-group SNR %.2f dB\n",
                worst_group_median, worst_group_max, min_group_cosine, min_group_snr);

    // ---- derived tolerance --------------------------------------------------
    //
    // Measured 2026-09-12 on kernel/tests/fixtures/hq_kv_rows_27b.bin
    // (provenance: capture_date_utc 2026-09-11T21:53:42Z, bin_sha256
    // 7513c00634557473ebcb76b95e40e733a7f213776d0b15d43bacbec6f1f764f3), 8
    // groups (GQA layer ordinals 0/5/10/15 x K/V), 1024 real captured rows
    // per group:
    //   worst per-group median relative L2 error: 0.369634 (layer 10, K)
    //   worst per-group max relative L2 error:    0.773022 (layer 0, V)
    //   min per-group original-frame cosine:      0.934583 (layer 0, K)
    //   min per-group SNR:                        8.40 dB  (layer 0, K)
    // Margin: ~22% headroom on the median bound, ~16% on the max bound
    // (rounded outward to a clean 2nd decimal -- max relative error is
    // already close to "no correlation" territory, so it gets a tighter
    // relative margin than the median), ~0.02 absolute off the cosine
    // floor, ~1.9 dB off the SNR floor. Generous enough to absorb ordinary
    // run-to-run FP32/GPU nondeterminism, tight enough to trip on an actual
    // regression. This is a tripwire on what this codec measurably does to
    // THIS model's real KV rows through THIS fixture -- never a constant
    // copied from the vendored synthetic oracle (whose 0.93 cosine floor is
    // a different corpus, different signs, different seeding) or from any
    // other test (GitHub #96 is the project's own record of what copying a
    // tolerance costs).
#ifdef IGNIS_HQ_KV_FLASH_NEXT
    // Spec flash-next/04 acceptance 7: measured 2026-10-06 on
    // kernel/tests/fixtures/hq_kv_rows_flash_next.bin (its provenance names
    // the prompt and the bin_sha256), 8 groups (KV layer ordinals 0/4/8/11,
    // model layers 3/19/35/47, x K/V), 512 real captured rows per group:
    //   worst per-group median relative L2 error: 0.370397 (layer 11, K)
    //   worst per-group max relative L2 error:    0.768519 (layer 11, K)
    //   min per-group original-frame cosine:      0.932612 (layer 0, V)
    //   min per-group SNR:                        8.27 dB  (layer 0, V)
    // The same margins as the 27B's below, from Flash-Next's own figures;
    // they land on the same bounds but the SNR floor, which is 0.1 dB lower.
    constexpr double kMaxGroupMedianRelL2 = 0.45;
    constexpr double kMaxGroupMaxRelL2    = 0.90;
    constexpr double kMinGroupCosine      = 0.91;
    constexpr double kMinGroupSnrDb       = 6.4;
#else
    constexpr double kMaxGroupMedianRelL2 = 0.45;
    constexpr double kMaxGroupMaxRelL2    = 0.90;
    constexpr double kMinGroupCosine      = 0.91;
    constexpr double kMinGroupSnrDb       = 6.5;
#endif
    check(worst_group_median <= kMaxGroupMedianRelL2,
         "worst per-group median relative L2 error exceeded the measured tolerance");
    check(worst_group_max <= kMaxGroupMaxRelL2,
         "worst per-group max relative L2 error exceeded the measured tolerance");
    check(min_group_cosine >= kMinGroupCosine,
         "a group's original-frame cosine fell below the measured tolerance");
    check(min_group_snr >= kMinGroupSnrDb,
         "a group's SNR fell below the measured tolerance");

    // ---- deliberate heavy-tailed arm: escalation must fire, budget must ----
    // ---- still hold, terminal fallback must not ----------------------------
    //
    // Real rows may or may not escalate on their own (the census above is
    // honest either way); this arm does not rely on that. It takes a
    // spread sample of REAL rows and amplifies a handful of their raw
    // channels before the same real encode path, so the row keeps its real
    // identity (kv_head/position/role, hence its real dither seed) but its
    // energy is now heavy-tailed enough that escalation must engage.
    // Amplifying raw channels (not rotated-frame words) is deliberate: the
    // Hadamard rotation is global, so a few huge raw inputs raise every
    // rotated coordinate's typical magnitude, which is what actually
    // stresses the row-wide bit budget rather than one lattice word.
    {
        constexpr int kHeavySamples    = 64;
        // Additive, row-norm-relative injection rather than a multiplicative
        // amplification of whatever value already sits at a fixed channel:
        // a real row's value at any single fixed index can be tiny (or
        // near-zero), making a pure multiplier a no-op regardless of its
        // size. Adding +/- kHeavyFactor * (this row's own L2 norm) to a
        // handful of channels instead guarantees a substantial, controlled
        // energy injection scaled to what "substantial" means for THIS row,
        // whether it is a layer-0 row (norm ~tens) or a layer-15 V row
        // (norm ~thousands, per the owner's own decode of the fixture).
        constexpr double kHeavyFactor  = 3.0;
        constexpr int kHeavyChannels[8] = {0, 32, 64, 96, 128, 160, 192, 224};
        const int stride                = std::max(1, n_rows / kHeavySamples);

        std::vector<std::uint16_t> heavy_rows(static_cast<std::size_t>(kHeavySamples) * kHqHeadDim);
        std::vector<int> heavy_kv_heads(kHeavySamples), heavy_positions(kHeavySamples);
        std::vector<std::uint8_t> heavy_roles(kHeavySamples);
        for (int i = 0; i < kHeavySamples; ++i) {
            const int r    = std::min(n_rows - 1, i * stride);
            const RowId id = decompose_row(r, role_count, kv_heads, rows_per_block, first_position);
            heavy_kv_heads[i]  = id.kv_head;
            heavy_positions[i] = id.position;
            heavy_roles[i]     = static_cast<std::uint8_t>(id.role);
            double row_norm = 0.0;
            for (int d = 0; d < kHqHeadDim; ++d) {
                const std::uint16_t bits = fx.rows[static_cast<std::size_t>(r) * kHqHeadDim + d];
                heavy_rows[static_cast<std::size_t>(i) * kHqHeadDim + d] = bits;
                const double v = bf16_bits_to_float(bits);
                row_norm += v * v;
            }
            row_norm = std::sqrt(row_norm);
            int sign = 1;
            for (int c : kHeavyChannels) {
                const double v = bf16_bits_to_float(heavy_rows[static_cast<std::size_t>(i) * kHqHeadDim + c]);
                heavy_rows[static_cast<std::size_t>(i) * kHqHeadDim + c] =
                    float_to_bf16_bits(static_cast<float>(v + sign * kHeavyFactor * row_norm));
                sign = -sign;
            }
        }

        __nv_bfloat16* d_heavy_rows;
        int* d_heavy_kv_heads;
        int* d_heavy_positions;
        std::uint8_t* d_heavy_roles;
        std::uint8_t* d_heavy_codes;
        std::uint8_t* d_heavy_meta;
        CUDA_CHECK(cudaMalloc(&d_heavy_rows, heavy_rows.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_heavy_kv_heads, kHeavySamples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_heavy_positions, kHeavySamples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_heavy_roles, kHeavySamples));
        CUDA_CHECK(cudaMalloc(&d_heavy_codes, static_cast<std::size_t>(kHeavySamples) * kHqRowBudgetBytes));
        CUDA_CHECK(cudaMalloc(&d_heavy_meta, static_cast<std::size_t>(kHeavySamples) * kHqMetaBytes));
        CUDA_CHECK(cudaMemcpy(d_heavy_rows, heavy_rows.data(), heavy_rows.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_heavy_kv_heads, heavy_kv_heads.data(), kHeavySamples * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_heavy_positions, heavy_positions.data(), kHeavySamples * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_heavy_roles, heavy_roles.data(), kHeavySamples, cudaMemcpyHostToDevice));

        encode_rows_with_seeds_kernel<<<(kHeavySamples + kWarpsPerBlock - 1) / kWarpsPerBlock,
                                       kWarpsPerBlock * 32, smem_bytes>>>(
            d_heavy_rows, d_signs, d_heavy_codes, d_heavy_meta, kHeavySamples, d_heavy_kv_heads,
            d_heavy_positions, d_heavy_roles);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<std::uint8_t> heavy_hmeta(static_cast<std::size_t>(kHeavySamples) * kHqMetaBytes);
        std::vector<std::uint8_t> heavy_hcodes(static_cast<std::size_t>(kHeavySamples) * kHqRowBudgetBytes);
        CUDA_CHECK(cudaMemcpy(heavy_hmeta.data(), d_heavy_meta, heavy_hmeta.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(heavy_hcodes.data(), d_heavy_codes, heavy_hcodes.size(), cudaMemcpyDeviceToHost));

        int heavy_escalated = 0, heavy_fallback = 0, heavy_byte_bad = 0;
        for (int i = 0; i < kHeavySamples; ++i) {
            const std::uint8_t* meta_row  = &heavy_hmeta[static_cast<std::size_t>(i) * kHqMetaBytes];
            const std::uint8_t* codes_row = &heavy_hcodes[static_cast<std::size_t>(i) * kHqRowBudgetBytes];
            if (((meta_row[2] >> 4) & 3u) != 0) { ++heavy_escalated; }
            if (row_is_terminal_fallback(codes_row)) { ++heavy_fallback; }
            if (!row_byte_occupancy_ok(meta_row, codes_row)) { ++heavy_byte_bad; }
        }
        std::printf("\n[heavy-tailed arm] %d rows, +/-%.1fx-row-norm injected on channels "
                    "{0,32,...,224}: escalated %d/%d, terminal fallback %d/%d, byte-occupancy "
                    "bad %d/%d\n",
                    kHeavySamples, kHeavyFactor, heavy_escalated, kHeavySamples, heavy_fallback,
                    kHeavySamples, heavy_byte_bad, kHeavySamples);
        check(heavy_escalated == kHeavySamples,
             "the deliberately amplified heavy-tailed rows did not all report the escalation "
             "flag (meta byte 2 bits 4..5) nonzero");
        check(heavy_fallback == 0,
             "a deliberately amplified row hit the terminal fallback instead of the "
             "alpha-halving rescue -- the amplification factor is too extreme");
        check(heavy_byte_bad == 0,
             "a deliberately amplified row's code plane is not exactly the fixed budget with "
             "zero tail padding");

        // Escalated streams through the fourth decode way too (GitHub #268).
        {
            std::uint64_t* d_heavy_seeds;
            __nv_bfloat16* d_heavy_thread;
            CUDA_CHECK(cudaMalloc(&d_heavy_seeds, kHeavySamples * sizeof(std::uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_heavy_thread, heavy_rows.size() * 2));
            listed_seeds_kernel<<<1, kHeavySamples>>>(d_heavy_seeds, kHeavySamples,
                                                      d_heavy_kv_heads, d_heavy_positions,
                                                      d_heavy_roles);
            thread_decode_seeded_kernel<<<1, kHeavySamples>>>(d_heavy_codes, d_heavy_meta,
                                                              d_heavy_seeds, d_heavy_thread,
                                                              kHeavySamples);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<std::uint16_t> heavy_thread(heavy_rows.size());
            CUDA_CHECK(cudaMemcpy(heavy_thread.data(), d_heavy_thread, heavy_thread.size() * 2,
                                  cudaMemcpyDeviceToHost));
            check_fast_decode(fast_decode_diffs(d_heavy_codes, d_heavy_meta, d_heavy_seeds,
                                                kHeavySamples, &heavy_thread),
                              "the escalated heavy-tailed rows", true);
            check_fast_decode(fast_decode_diffs(d_heavy_codes, d_heavy_meta, d_heavy_seeds,
                                                kHeavySamples, &heavy_thread, true),
                              "the escalated heavy-tailed rows", true,
                              "lean group decode (the ws12 route's call)");
            CUDA_CHECK(cudaFree(d_heavy_seeds));
            CUDA_CHECK(cudaFree(d_heavy_thread));
        }

        CUDA_CHECK(cudaFree(d_heavy_rows));
        CUDA_CHECK(cudaFree(d_heavy_kv_heads));
        CUDA_CHECK(cudaFree(d_heavy_positions));
        CUDA_CHECK(cudaFree(d_heavy_roles));
        CUDA_CHECK(cudaFree(d_heavy_codes));
        CUDA_CHECK(cudaFree(d_heavy_meta));
    }

    CUDA_CHECK(cudaFree(d_signs));
    CUDA_CHECK(cudaFree(d_rows));
    CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_meta));
    CUDA_CHECK(cudaFree(d_decoded_rotated));
    CUDA_CHECK(cudaFree(d_seeds));
    CUDA_CHECK(cudaFree(d_reconstructed));

    if (g_failed != 0) {
        std::fprintf(stderr, "test_hq_codec_kv_rows: %d failures\n", g_failed);
        return EXIT_FAILURE;
    }
    std::printf("test_hq_codec_kv_rows: ALL PASSED\n");
    return 0;
}
