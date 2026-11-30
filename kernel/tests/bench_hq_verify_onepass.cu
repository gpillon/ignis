// GitHub #778: the 27B's extended verify round's attention in one pass against the chunk loop,
// priced alone on the production kernels -- an ADAPTED op's bench (ADR 0051 tier 2): it launches
// the adapted kernels of kernel/src/hq_verify_ws.cuh and kernel/src/hq_verify_onepass.cuh, whose
// headers name their upstream (the reference, gpillon/ninfer, commit
// a00648cb828457986cf5b4b4f712b4cbcd7af0d1, Apache-2.0, kernel/vendor/LICENSE); its history fill
// and partial checks are kernel/tests/bench_hq_verify_attention.cu's, ours. NOT a CTest test (a
// timing is a finding, not a pass/fail; docs/agents/testing.md): the bench of record of the one
// pass.
//
// An extended round (ADR 0104, 9..16 columns a lane) on ignis's warp-specialized hq-e8-2b route
// ran hq_verify_ws_kernel once per 8-column chunk (kernel/src/extended_attention.cu), so each chunk
// decoded the whole window again; the one pass (hq_verify_onepass_kernel) serves both chunks from
// one decode of each tile. Two arms, paired and alternated, L2 flushed before each:
//   - two-pass: the production hq_verify_ws_kernel, chunk 0 then chunk 1, as the chunk loop runs it;
//   - one-pass: the production hq_verify_onepass_kernel, its band scratch holding the cache's own
//     side rows of chunk 1's slots (no append runs in this arm, so they are what chunk 0 reads).
// Both read the cache as GqaCachedInput: both paths append the same rows in a round, so the append
// is left out of both, as kernel/tests/bench_hq_verify_attention.cu leaves it out. --append adds
// the two arms with their appends: two-pass with each chunk's fused append, and the one pass's
// append kernel then the one-pass kernel (the cache's chunk columns are rewritten with the same
// rows at every iteration; these arms are timed, not byte-checked).
//
// Before any timing, every chunk's partials of the one-pass arm are held byte for byte to the
// two-pass arm's, over poisoned buffers; a shape where they differ is refused. The one-pass
// kernel's register count is checked first: its register split is built on 80 a thread.
//
//   ignis_hq_onepass_bench --ctx KEYS [--lanes N] [--width W] [--iters N] [--residual] [--valid V]
//                          [--identity-only] [--append]
//
// --width is the call's columns a lane (9..16, default 16: 15 drafts + bonus); the lane's positions
// are ctx - W .. ctx - 1. --valid gives every lane V valid columns (the round's masked lanes).
// --residual turns the hq residual window on (as served).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "hq_verify_onepass.cuh"
#include "hq_verify_ws.cuh"

using namespace ninfer;
using namespace ninfer::ops;

#ifndef IGNIS_HQ_KV_FIXTURE_PATH
#error "IGNIS_HQ_KV_FIXTURE_PATH must be defined by kernel/tests/CMakeLists.txt"
#endif

namespace {

#define CUDA_CHECK(expr)                                                                        \
    do {                                                                                        \
        const cudaError_t _err = (expr);                                                        \
        if (_err != cudaSuccess) {                                                              \
            std::fprintf(stderr, "FATAL: %s failed: %s\n", #expr, cudaGetErrorString(_err));    \
            std::exit(EXIT_FAILURE);                                                            \
        }                                                                                       \
    } while (0)

using Geometry = Gqa27Geometry;
constexpr int kSplits = Geometry::DecodeSplits;
constexpr int kChunk  = 8;  // the small-T tile over hq-e8-2b
constexpr int kLogicalCapacity = 262144;

// The fixture's rows, as kernel/tests/bench_hq_verify_attention.cu reads them.
struct Rows {
    int kv_heads = 0, roles = 0, layers = 0, per_block = 0;
    std::vector<std::uint16_t> bits;
};

Rows load_rows(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "FATAL: cannot open fixture %s\n", path);
        std::exit(EXIT_FAILURE);
    }
    std::vector<std::uint8_t> data;
    std::fseek(f, 0, SEEK_END);
    data.resize(static_cast<std::size_t>(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(data.data(), 1, data.size(), f) != data.size()) {
        std::fprintf(stderr, "FATAL: short read on %s\n", path);
        std::exit(EXIT_FAILURE);
    }
    std::fclose(f);
    auto u32 = [&](std::size_t off) {
        std::uint32_t v;
        std::memcpy(&v, data.data() + off, 4);
        return static_cast<int>(v);
    };
    if (data.size() < 32 || std::memcmp(data.data(), "IGNHQKV1", 8) != 0 || u32(12) != kHqHeadDim) {
        std::fprintf(stderr, "FATAL: %s is not an IGNHQKV1 fixture at head_dim 256\n", path);
        std::exit(EXIT_FAILURE);
    }
    Rows r;
    r.kv_heads = u32(16);
    r.roles    = u32(20);
    r.layers   = u32(24);
    std::size_t off = 28 + 4 * static_cast<std::size_t>(r.layers);
    r.per_block      = u32(off + 4);
    const int total  = u32(off + 8);
    off += 12 + 8;
    r.bits.resize(static_cast<std::size_t>(total) * kHqHeadDim);
    std::memcpy(r.bits.data(), data.data() + off, r.bits.size() * 2);
    return r;
}

// kernel/tests/bench_hq_verify_attention.cu's history fill, unchanged: one warp encodes one
// (lane, position, KV head, role) row from the fixture row of the same head and role; the residual
// planes take the sink rows and the last kGqaHqRecentKeys positions.
__global__ void fill_history_kernel(const __nv_bfloat16* rows, int kv_heads, int layers,
                                    int per_block, const std::int32_t* block_tables,
                                    int table_stride, int ctx, int lanes, GqaTcKVHq kv) {
    extern __shared__ float smem[];
    __shared__ std::int8_t signs[kHqHeadDim];
    hq_engine_signs_fill(signs);
    __syncthreads();
    const long long unit = static_cast<long long>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const long long units = static_cast<long long>(lanes) * ctx * Geometry::KVHeads * 2;
    if (unit >= units) { return; }
    const bool role_v = (unit & 1) != 0;
    const int head    = static_cast<int>((unit >> 1) % Geometry::KVHeads);
    const long long lp = (unit >> 1) / Geometry::KVHeads;
    const int pos     = static_cast<int>(lp % ctx);
    const int lane    = static_cast<int>(lp / ctx);
    const int layer   = (pos / per_block + lane) % layers;
    const int src_row = ((layer * 2 + (role_v ? 1 : 0)) * kv_heads + head) * per_block +
                        (pos + 37 * lane) % per_block;
    float* u            = smem + (threadIdx.x >> 5) * (kHqSmemFloatsPerRow + kHqSmemSymbolsPerRow);
    std::uint32_t* syms = reinterpret_cast<std::uint32_t*>(u + kHqSmemFloatsPerRow);
    const std::int32_t* table = block_tables + static_cast<long long>(lane) * table_stride;
    hq_encode_row_warp(rows + static_cast<long long>(src_row) * kHqHeadDim, signs, 0, u, syms,
                       hq_row_codes_mut<Geometry>(role_v ? kv.codes_v : kv.codes_k, table, head, pos),
                       hq_row_meta_mut<Geometry>(role_v ? kv.meta_v : kv.meta_k, table, head, pos),
                       hq_dither_row_seed(head, pos, role_v));
    if (kv.residual_k != nullptr &&
        (pos < static_cast<int>(kGqaHqSinkKeys) || pos >= ctx - static_cast<int>(kGqaHqRecentKeys))) {
        hq_store_rotated_row_warp(rows + static_cast<long long>(src_row) * kHqHeadDim, signs,
                                  hq_residual_row<Geometry>(role_v ? kv.residual_v : kv.residual_k,
                                                            lane, head, pos));
    }
}

__global__ void fill_bf16_kernel(__nv_bfloat16* q, long long n, std::uint32_t salt) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    std::uint32_t x = static_cast<std::uint32_t>(i) * 0x9E3779B9u ^ salt;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    q[i] = __float2bfloat16((static_cast<float>(x & 0xFFFFu) / 65535.0f - 0.5f) * 4.0f);
}

// The band as chunk 0 reads it from a cache no append touched: each chunk-1 column's ring slot as
// it stands, its bit set (no ring bitmap: every slot valid). One block a lane.
__global__ void fill_band_kernel(ignis::hq_decode_attention::OnePassLaunch p, int lanes) {
    const int batch = static_cast<int>(blockIdx.x);
    if (batch >= lanes || p.residual_k == nullptr) { return; }
    const std::int32_t* pos = p.positions + static_cast<long long>(batch) * p.full_width + kChunk;
    const int columns   = p.full_width - kChunk;
    const int table_row = p.table_rows == nullptr ? 0 : p.table_rows[batch];
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    for (int unit = static_cast<int>(threadIdx.x) >> 5; unit < columns * 2 * Geometry::KVHeads;
         unit += static_cast<int>(blockDim.x) >> 5) {
        const int j    = unit / (2 * Geometry::KVHeads);
        const int role = (unit / Geometry::KVHeads) & 1;
        const int head = unit % Geometry::KVHeads;
        if (pos[j] < static_cast<int>(kGqaHqSinkKeys)) { continue; }
        const __nv_bfloat16* src =
            hq_residual_row<Geometry>(role != 0 ? p.residual_v : p.residual_k, table_row, head, pos[j]);
        store_vec(p.band_rows + ignis_hq_verify::onepass_band_row(batch, role, head, j) + lane * 8,
                  load_vec<int4>(src + lane * 8));
    }
    if (threadIdx.x == 0) { p.band_valid[batch] = 0xFFu; }
}

// One chunk's partials: BF16 [256, 24, C, S * B] and FP32 [24, C, S * B] twice.
struct Partials {
    __nv_bfloat16* acc = nullptr;
    float* m           = nullptr;
    float* l           = nullptr;
    std::size_t acc_bytes = 0, stat_bytes = 0;
};

Partials alloc_partials(int tokens, int lanes) {
    Partials p;
    p.acc_bytes  = static_cast<std::size_t>(kGqaHeadDim) * Geometry::QHeads * tokens * kSplits * lanes * 2;
    p.stat_bytes = static_cast<std::size_t>(Geometry::QHeads) * tokens * kSplits * lanes * 4;
    CUDA_CHECK(cudaMalloc(&p.acc, p.acc_bytes));
    CUDA_CHECK(cudaMalloc(&p.m, p.stat_bytes));
    CUDA_CHECK(cudaMalloc(&p.l, p.stat_bytes));
    return p;
}

void poison(const Partials& p) {
    CUDA_CHECK(cudaMemset(p.acc, 0xA5, p.acc_bytes));
    CUDA_CHECK(cudaMemset(p.m, 0xA5, p.stat_bytes));
    CUDA_CHECK(cudaMemset(p.l, 0xA5, p.stat_bytes));
}

// Byte comparison of two chunks' partials; prints the first differing element. True if equal.
bool same_partials(const Partials& a, const Partials& b, int tokens, const char* what) {
    bool ok = true;
    auto cmp = [&](const void* da, const void* db, std::size_t bytes, int elem, const char* name) {
        std::vector<std::uint8_t> ha(bytes), hb(bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), da, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb.data(), db, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(ha.data(), hb.data(), bytes) == 0) { return; }
        ok = false;
        std::size_t diffs = 0, first = bytes;
        for (std::size_t i = 0; i < bytes; i += elem) {
            if (std::memcmp(ha.data() + i, hb.data() + i, elem) != 0) {
                if (first == bytes) { first = i; }
                ++diffs;
            }
        }
        const std::size_t e = first / elem;
        std::fprintf(stderr, "MISMATCH %s %s: %zu of %zu elements differ; first element %zu (token %zu)\n", what,
                     name, diffs, bytes / elem, e,
                     elem == 4 ? (e / Geometry::QHeads) % tokens
                               : (e / (static_cast<std::size_t>(kGqaHeadDim) * Geometry::QHeads)) % tokens);
    };
    cmp(a.acc, b.acc, a.acc_bytes, 2, "acc");
    cmp(a.m, b.m, a.stat_bytes, 4, "m");
    cmp(a.l, b.l, a.stat_bytes, 4, "l");
    return ok;
}

std::uint64_t fnv1a64(const void* p, std::size_t n, std::uint64_t h) {
    const auto* data = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

std::uint64_t hash_partials(const Partials& p, std::uint64_t h) {
    std::vector<std::uint8_t> host(p.acc_bytes);
    CUDA_CHECK(cudaMemcpy(host.data(), p.acc, p.acc_bytes, cudaMemcpyDeviceToHost));
    h = fnv1a64(host.data(), host.size(), h);
    host.resize(p.stat_bytes);
    CUDA_CHECK(cudaMemcpy(host.data(), p.m, p.stat_bytes, cudaMemcpyDeviceToHost));
    h = fnv1a64(host.data(), host.size(), h);
    CUDA_CHECK(cudaMemcpy(host.data(), p.l, p.stat_bytes, cudaMemcpyDeviceToHost));
    return fnv1a64(host.data(), host.size(), h);
}

// The host's copy of the split arithmetic, to say whether the chunks' partitions agree.
int host_active_splits(int window) {
    int target = 480;
    if (window <= 4096) {
        target = 64;
    } else if (window <= 8198) {
        target = 128;
    } else if (window <= 16390) {
        target = 256;
    }
    int splits = (window + target - 1) / target;
    splits     = std::max(splits, 4);
    return std::min(splits, kSplits);
}

void host_partition(int window, int& active, int& units, bool& tile_split) {
    active                  = host_active_splits(window);
    const int logical_tiles = (window + 31) / 32;
    tile_split              = logical_tiles >= active;
    units = tile_split ? (logical_tiles + active - 1) / active : (window + active - 1) / active;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int lanes = 1, ctx = 30720, iters = 20, width = 16, valid = -1;
    bool residual = false, identity_only = false, append = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--lanes" && i + 1 < argc) { lanes = std::atoi(argv[++i]); }
        else if (a == "--ctx" && i + 1 < argc) { ctx = std::atoi(argv[++i]); }
        else if (a == "--iters" && i + 1 < argc) { iters = std::atoi(argv[++i]); }
        else if (a == "--width" && i + 1 < argc) { width = std::atoi(argv[++i]); }
        else if (a == "--valid" && i + 1 < argc) { valid = std::atoi(argv[++i]); }
        else if (a == "--residual") { residual = true; }
        else if (a == "--identity-only") { identity_only = true; }
        else if (a == "--append") { append = true; }
        else {
            std::fprintf(stderr, "usage: %s --ctx KEYS [--lanes N] [--width 9..16] [--iters N] [--residual] "
                                 "[--valid V] [--identity-only] [--append]\n", argv[0]);
            return 2;
        }
    }
    if (lanes < 1 || ctx < width || ctx > kLogicalCapacity || iters < 1 || width <= kChunk || width > 2 * kChunk) {
        return 2;
    }
    int major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 12) {
        std::fprintf(stderr, "the warp-specialized route is Blackwell's; this card is %d.x\n", major);
        return 2;
    }
    cudaFuncAttributes one_attr{}, ws_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&one_attr, ignis_hq_verify::hq_verify_onepass_kernel<Geometry, false>));
    CUDA_CHECK(cudaFuncGetAttributes(&ws_attr, ignis_hq_verify::hq_verify_ws_kernel<Geometry, GqaCachedInput>));
    std::printf("kernels: hq_verify_ws_kernel %d regs, %zu B smem; hq_verify_onepass_kernel %d regs, %zu B smem, "
                "%zu B local\n",
                ws_attr.numRegs, ws_attr.sharedSizeBytes, one_attr.numRegs, one_attr.sharedSizeBytes,
                one_attr.localSizeBytes);
    if (one_attr.numRegs != ignis_hq_verify::kHqOnePassLaunchRegs || one_attr.sharedSizeBytes == 0) {
        std::fprintf(stderr, "FATAL: the one-pass kernel holds %d registers a thread, not the %d its register split "
                             "is built on\n", one_attr.numRegs, ignis_hq_verify::kHqOnePassLaunchRegs);
        return 1;
    }
    const int tokens0 = kChunk, tokens1 = width - kChunk;

    // The chunks' partitions, from their windows (the last position of each chunk + 1).
    {
        int a0, u0, a1, u1;
        bool t0, t1;
        const int w0 = ctx - width + tokens0, w1 = ctx;
        host_partition(w0, a0, u0, t0);
        host_partition(w1, a1, u1, t1);
        std::printf("partition: chunk 0 window %d: %d splits x %d %s; chunk 1 window %d: %d splits x %d %s; %s\n",
                    w0, a0, u0, t0 ? "tiles" : "keys", w1, a1, u1, t1 ? "tiles" : "keys",
                    (a0 == a1 && u0 == u1 && t0 == t1) ? "same" : "DIFFERENT (the hull path)");
    }

    const Rows rows = load_rows(IGNIS_HQ_KV_FIXTURE_PATH);
    const int pages_per_lane = (ctx + kPagedKVPageSize - 1) / kPagedKVPageSize;
    const long long pages    = static_cast<long long>(pages_per_lane) * lanes;
    const long long plane_rows = pages * Geometry::KVHeads * kPagedKVPageSize;

    std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
    for (int b = 0; b < lanes; ++b) {
        for (int p = 0; p < pages_per_lane; ++p) {
            table[static_cast<std::size_t>(b) * pages_per_lane + p] = b * pages_per_lane + (pages_per_lane - 1 - p);
        }
    }
    std::vector<std::int32_t> table_rows(lanes), pos(static_cast<std::size_t>(lanes) * width), valid_cols(lanes, valid);
    for (int b = 0; b < lanes; ++b) {
        table_rows[b] = b;
        for (int t = 0; t < width; ++t) { pos[b * width + t] = ctx - width + t; }
    }
    std::int32_t *d_table, *d_table_rows, *d_pos, *d_valid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_table, table.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_table_rows, table_rows.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, pos.size() * 4));
    CUDA_CHECK(cudaMemcpy(d_table, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table_rows, table_rows.data(), table_rows.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
    if (valid >= 0) {
        CUDA_CHECK(cudaMalloc(&d_valid, valid_cols.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_valid, valid_cols.data(), valid_cols.size() * 4, cudaMemcpyHostToDevice));
    }

    GqaTcKVHq kv{};
    CUDA_CHECK(cudaMalloc(&kv.codes_k, plane_rows * kHqCodePlaneExtent));
    CUDA_CHECK(cudaMalloc(&kv.codes_v, plane_rows * kHqCodePlaneExtent));
    CUDA_CHECK(cudaMalloc(&kv.meta_k, plane_rows * kHqMetaPlaneExtent));
    CUDA_CHECK(cudaMalloc(&kv.meta_v, plane_rows * kHqMetaPlaneExtent));
    if (residual) {
        const std::size_t side = static_cast<std::size_t>(lanes) * (kGqaHqSinkKeys + kGqaHqRecentKeys) *
                                 Geometry::KVHeads * kHqHeadDim * 2;
        CUDA_CHECK(cudaMalloc(&kv.residual_k, side));
        CUDA_CHECK(cudaMalloc(&kv.residual_v, side));
    }
    __nv_bfloat16* d_rows;
    CUDA_CHECK(cudaMalloc(&d_rows, rows.bits.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_rows, rows.bits.data(), rows.bits.size() * 2, cudaMemcpyHostToDevice));
    {
        constexpr int kWarps = 8;
        const long long units = static_cast<long long>(lanes) * ctx * Geometry::KVHeads * 2;
        const std::size_t smem = kWarps * (kHqSmemFloatsPerRow + kHqSmemSymbolsPerRow) * 4;
        fill_history_kernel<<<static_cast<unsigned>((units + kWarps - 1) / kWarps), kWarps * 32, smem>>>(
            d_rows, rows.kv_heads, rows.layers, rows.per_block, d_table, pages_per_lane, ctx, lanes, kv);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const long long q_elems  = static_cast<long long>(lanes) * width * Geometry::QHeads * kGqaHeadDim;
    const long long kv_elems = static_cast<long long>(lanes) * width * Geometry::KVHeads * kGqaHeadDim;
    __nv_bfloat16 *d_q, *d_k_new, *d_v_new;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_k_new, kv_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_v_new, kv_elems * 2));
    fill_bf16_kernel<<<static_cast<unsigned>((q_elems + 255) / 256), 256>>>(d_q, q_elems, 0x85EBCA6Bu);
    fill_bf16_kernel<<<static_cast<unsigned>((kv_elems + 255) / 256), 256>>>(d_k_new, kv_elems, 0xC2B2AE35u);
    fill_bf16_kernel<<<static_cast<unsigned>((kv_elems + 255) / 256), 256>>>(d_v_new, kv_elems, 0x27D4EB2Fu);
    CUDA_CHECK(cudaGetLastError());

    const Partials two0 = alloc_partials(tokens0, lanes), two1 = alloc_partials(tokens1, lanes);
    const Partials one0 = alloc_partials(tokens0, lanes), one1 = alloc_partials(tokens1, lanes);
    __nv_bfloat16* d_band_rows;
    std::uint32_t* d_band_valid;
    CUDA_CHECK(cudaMalloc(&d_band_rows,
                          static_cast<std::size_t>(lanes) * 2 * Geometry::KVHeads * kChunk * kGqaHeadDim * 2));
    CUDA_CHECK(cudaMalloc(&d_band_valid, static_cast<std::size_t>(lanes) * 4));

    constexpr std::size_t kFlushBytes = 256ull << 20;  // more than the 5090's 96 MiB L2
    void* d_flush;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));

    const float scale = 1.0f / 16.0f;
    const dim3 grid(Geometry::KVHeads, kSplits, lanes);
    const unsigned threads = ignis_hq_verify::kHqVerifyWsThreads;

    ignis::hq_decode_attention::OnePassLaunch launch;
    launch.grid = grid;
    launch.q = d_q;
    launch.k = d_k_new;
    launch.v = d_v_new;
    launch.positions = d_pos;
    launch.codes_k = kv.codes_k;
    launch.codes_v = kv.codes_v;
    launch.meta_k = kv.meta_k;
    launch.meta_v = kv.meta_v;
    launch.residual_k = kv.residual_k;
    launch.residual_v = kv.residual_v;
    launch.ring_valid = kv.ring_valid;
    launch.block_tables = d_table;
    launch.valid_columns = d_valid;
    launch.table_rows = d_table_rows;
    launch.table_stride = pages_per_lane;
    launch.full_width = width;
    launch.logical_capacity = kLogicalCapacity;
    launch.scale = scale;
    launch.band_rows = d_band_rows;
    launch.band_valid = d_band_valid;
    launch.partial_acc[0] = one0.acc;
    launch.partial_m[0] = one0.m;
    launch.partial_l[0] = one0.l;
    launch.partial_acc[1] = one1.acc;
    launch.partial_m[1] = one1.m;
    launch.partial_l[1] = one1.l;
    fill_band_kernel<<<static_cast<unsigned>(lanes), 256>>>(launch, lanes);
    CUDA_CHECK(cudaGetLastError());

    // Two-pass: the production kernel, chunk 0 then chunk 1, as kernel/src/extended_attention.cu's loop runs it.
    auto two_pass = [&]() {
        ignis_hq_verify::hq_verify_ws_kernel<Geometry, GqaCachedInput><<<grid, threads>>>(
            d_q, GqaCachedInput{}, d_pos, kv, d_table, d_valid, d_table_rows, pages_per_lane, tokens0, width, 0,
            kLogicalCapacity, scale, two0.acc, two0.m, two0.l);
        ignis_hq_verify::hq_verify_ws_kernel<Geometry, GqaCachedInput><<<grid, threads>>>(
            d_q, GqaCachedInput{}, d_pos, kv, d_table, d_valid, d_table_rows, pages_per_lane, tokens1, width, kChunk,
            kLogicalCapacity, scale, two1.acc, two1.m, two1.l);
    };
    auto one_pass = [&]() {
        ignis_hq_verify::hq_verify_onepass_kernel<Geometry, false>
            <<<grid, ignis_hq_verify::kHqOnePassThreads>>>(launch, nullptr);
    };
    // --append: each path with its appends.
    auto two_pass_append = [&]() {
        for (int c = 0; c < 2; ++c) {
            const Partials& out = c == 0 ? two0 : two1;
            ignis_hq_verify::hq_verify_ws_kernel<Geometry, GqaAppendInput><<<grid, threads>>>(
                d_q, GqaAppendInput{d_k_new, d_v_new}, d_pos, kv, d_table, d_valid, d_table_rows, pages_per_lane,
                c == 0 ? tokens0 : tokens1, width, c * kChunk, kLogicalCapacity, scale, out.acc, out.m, out.l);
        }
    };
    auto one_pass_append = [&]() {
        ignis_hq_verify::hq_extended_append_kernel<Geometry>
            <<<dim3(2 * Geometry::KVHeads, lanes), ignis_hq_verify::kHqOnePassAppendThreads>>>(launch);
        one_pass();
    };

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto time_once = [&](const std::function<void()>& fn, int it) {
        CUDA_CHECK(cudaMemsetAsync(d_flush, it & 0xFF, kFlushBytes));
        CUDA_CHECK(cudaEventRecord(e0));
        fn();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(e1));
        float t = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
        return t * 1000.0f;
    };

    // Identity: both paths over poisoned partials, every byte compared, before any append.
    poison(two0);
    poison(two1);
    poison(one0);
    poison(one1);
    two_pass();
    CUDA_CHECK(cudaGetLastError());
    one_pass();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool identical =
        same_partials(two0, one0, tokens0, "chunk 0") & same_partials(two1, one1, tokens1, "chunk 1");
    std::uint64_t h = hash_partials(two0, 0xcbf29ce484222325ull);
    h = hash_partials(two1, h);
    std::printf("identity (one-pass against two production launches): lanes %d ctx %d width %d residual %s valid %d: "
                "%s; two-pass partials fnv1a64 %016llx\n",
                lanes, ctx, width, residual ? "on" : "off", valid, identical ? "BYTE-IDENTICAL" : "DIFFERENT",
                static_cast<unsigned long long>(h));
    if (identity_only) { return identical ? 0 : 1; }
    if (!identical) {
        std::fprintf(stderr, "refusing to time a shape whose partials differ\n");
        return 1;
    }

    // Paired and alternated: each iteration times every arm once, the order turning each time.
    std::vector<std::pair<const char*, std::function<void()>>> arms;
    arms.emplace_back("two-pass (2 x production)", two_pass);
    arms.emplace_back("one-pass", one_pass);
    if (append) {
        arms.emplace_back("two-pass, fused appends", two_pass_append);
        arms.emplace_back("append + one-pass", one_pass_append);
    }
    std::vector<std::vector<float>> times(arms.size());
    for (int it = 0; it < iters + 2; ++it) {
        for (std::size_t k = 0; k < arms.size(); ++k) {
            const std::size_t a = (it & 1) ? arms.size() - 1 - k : k;
            const float t = time_once(arms[a].second, it);
            if (it >= 2) { times[a].push_back(t); }
        }
    }
    for (auto& v : times) { std::sort(v.begin(), v.end()); }
    for (std::size_t a = 0; a < arms.size(); ++a) {
        const std::vector<float>& v = times[a];
        const std::vector<float>& b = times[a < 2 ? 0 : 2];
        const float med  = v[v.size() / 2];
        const float base = b[b.size() / 2];
        std::printf("  %-28s lanes %d ctx %d width %d residual %s: median %8.1f us (min %.1f, max %.1f) a layer, "
                    "%6.2f ms a round (x16), %+6.1f%% against %s\n",
                    arms[a].first, lanes, ctx, width, residual ? "on" : "off", med, v.front(), v.back(),
                    med * 16.0f / 1000.0f, 100.0f * (med - base) / base,
                    a < 2 ? "two-pass" : "two-pass with appends");
    }
    return 0;
}
