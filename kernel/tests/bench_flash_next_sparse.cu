// The QSA sparse attention of a decode or verify call (kernel/src/flash_next/qsa_sparse.cu) at one model's
// geometry: a tool, NOT a CTest (GitHub #831). What sparse::attend costs, its combine included, at 1 to 8 rows
// over 1 to 4 lanes, each row's list the checkpoint's selection shape at a context of 2K, 8K, 32K or 128K tokens,
// read from BF16 pages (the BF16 KV route) or by list index from the hq-e8-2b route's decoded rows. A sample
// from the pages is one call after the L2 cache is flushed, as a round finds a layer's pages after the rest of
// the model has streamed through it; one by index is a CUDA graph of kByIndexCalls calls, as a round runs
// them, replayed after its rows are written again, as the hq decode leaves them hot just before the attention
// reads them, timed together so that the card's event clock (it steps about 2 us on the RTX 5090) is a small
// part of the time and the host's launches none of it. Prints the call's
// splits, the median and the mean of the middle 80% of a call's time, and the 10th and 90th percentiles.
//   ignis_kernel_flash_next_sparse_bench [flash-next|qwen4-35b-a3b] [samples]

#include "flash_next_sparse_test_common.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace sparse_test;

namespace {

struct Model {
  const char *name;
  int32_t q_heads;
};
constexpr Model kModels[] = {{"flash-next", 24}, {"qwen4-35b-a3b", 16}};

constexpr int kLanes = 4;
constexpr int kRows = 8;
constexpr int kContexts[] = {2048, 8192, 32768, 131072};
constexpr int kBenchLogicalPages = (131072 + 64) / 64 + 1;  // a lane's pages at the widest context, its rows past it
constexpr std::size_t kFlushBytes = 256u << 20;             // past the RTX 5090's L2
constexpr int kByIndexCalls = 10;

struct Shape {
  int lanes, tokens;
};
// 1, 3 and 8 rows over 1 to 4 lanes, and the widths between.
constexpr Shape kShapes[] = {{1, 1}, {2, 1}, {1, 3}, {3, 1}, {4, 1}, {2, 3}, {3, 2}, {1, 8}, {2, 4}, {4, 2}};

__global__ void fill_bf16(__nv_bfloat16 *p, std::size_t n, uint32_t seed, float amplitude) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B1u ^ static_cast<uint32_t>(i >> 32) * 0x85EBCA77u ^ seed;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    p[i] = __float2bfloat16((static_cast<float>(h >> 8) * (2.0F / 16777216.0F) - 1.0F) * amplitude);
  }
}

void fill(DeviceBytes &d, uint32_t seed, float amplitude) {
  fill_bf16<<<1024, 256>>>(d.as<__nv_bfloat16>(), d.bytes / 2, seed, amplitude);
  MOE_CUDA(cudaGetLastError());
}

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1))];
}

// The mean of the samples between the 10th and the 90th percentile.
double middle_mean(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t lo = v.size() / 10, hi = v.size() - v.size() / 10;
  double sum = 0.0;
  for (std::size_t i = lo; i < hi; ++i) sum += v[i];
  return sum / static_cast<double>(hi - lo);
}

}  // namespace

int main(int argc, char **argv) {
  const std::string name = argc > 1 ? argv[1] : "qwen4-35b-a3b";
  const int samples = argc > 2 ? std::atoi(argv[2]) : 200;
  const Model *model = nullptr;
  for (const Model &m : kModels) model = name == m.name ? &m : model;
  if (model == nullptr || samples <= 0) {
    std::fprintf(stderr, "usage: %s [flash-next|qwen4-35b-a3b] [samples]\n", argv[0]);
    return 1;
  }
  MOE_CUDA(cudaSetDevice(0));
  fn::Geometry g = geometry();
  g.q_heads = model->q_heads;
  SP_OK(sp::check_geometry(g));
  const int width = g.selection_width();

  // Every lane's pages at the widest context, permuted over the whole pool.
  const int pages = kLanes * kBenchLogicalPages;
  DeviceBytes pk(static_cast<std::size_t>(pages) * kKvHeads * 64 * kHd * 2), pv(pk.bytes);
  fill(pk, 0x831A, 1.0F);
  fill(pv, 0x831B, 1.0F);
  std::vector<int32_t> tables(pages);
  for (int i = 0; i < pages; ++i) tables[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 7919 + 13) % pages);
  DeviceBytes d_tables(tables.size() * 4);
  upload(d_tables, tables);
  // The by-index source: [rows][width][kv_heads][head_dim], written again from `listed` before every sample.
  DeviceBytes listed(static_cast<std::size_t>(kRows) * width * kKvHeads * kHd * 2), bk(listed.bytes), bv(listed.bytes);
  fill(listed, 0x831C, 1.0F);
  DeviceBytes q(static_cast<std::size_t>(kRows) * g.q_heads * kHd * 2), out(q.bytes);
  fill(q, 0x831D, 3.0F);
  std::size_t partial = 256;
  for (int r = 1; r <= kRows; ++r) partial = std::max(partial, sp::partial_bytes(g, r));
  DeviceBytes partials(partial), flush(kFlushBytes);
  DeviceBytes tokens(static_cast<std::size_t>(kRows) * width * 4), counts(kRows * 4), slots(kLanes * 4);
  upload(slots, std::vector<int32_t>{0, 1, 2, 3});
  MOE_CUDA(cudaDeviceSynchronize());

  sp::KvSource paged;
  paged.k = pk.as<__nv_bfloat16>();
  paged.v = pv.as<__nv_bfloat16>();
  paged.block_tables = d_tables.as<int32_t>();
  paged.logical_pages = kBenchLogicalPages;
  paged.kv_heads = kKvHeads;
  sp::KvSource by_index;
  by_index.k = bk.as<__nv_bfloat16>();
  by_index.v = bv.as<__nv_bfloat16>();
  by_index.kv_heads = kKvHeads;
  by_index.mode = sp::KvSource::Mode::ByIndex;

  cudaStream_t stream = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t start = nullptr, stop = nullptr;
  MOE_CUDA(cudaEventCreate(&start));
  MOE_CUDA(cudaEventCreate(&stop));
  std::printf("%s: %d query heads over 2 KV heads of 256, lists of up to %d tokens; %d samples a cell, L2 flushed\n",
              model->name, g.q_heads, width, samples);
  for (int context : kContexts) {
    for (const Shape &shape : kShapes) {
      const int rows = shape.lanes * shape.tokens;
      // Lane l's rows end at context - 1 - l: one lane's last row sees `context` tokens.
      std::vector<int32_t> tok(static_cast<std::size_t>(rows) * width, -1), cnt(rows);
      for (int r = 0; r < rows; ++r) {
        const int lane = r / shape.tokens;
        const int position = context - 1 - lane - (shape.tokens - 1 - r % shape.tokens);
        const std::vector<int32_t> list = make_list(position, static_cast<uint32_t>(lane + 1));
        cnt[r] = static_cast<int32_t>(list.size());
        std::copy(list.begin(), list.end(), tok.begin() + static_cast<std::size_t>(r) * width);
      }
      upload(tokens, tok);
      upload(counts, cnt);
      fn::Batch batch;
      batch.lanes = shape.lanes;
      batch.tokens = shape.tokens;
      batch.slots = slots.as<int32_t>();
      batch.max_visible = context;
      const fn::Selection selection{tokens.as<int32_t>(), counts.as<int32_t>()};
      for (int source = 0; source < 2; ++source) {
        const sp::KvSource &kv = source == 0 ? paged : by_index;
        const std::size_t rows_bytes = static_cast<std::size_t>(rows) * width * kKvHeads * kHd * 2;
        std::vector<double> us;
        cudaGraphExec_t calls_graph = nullptr;
        if (source == 1) {
          cudaGraph_t graph = nullptr;
          MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          for (int c = 0; c < kByIndexCalls; ++c) {
            SP_OK(sp::attend(g, kv, batch, q.as<__nv_bfloat16>(), selection, out.as<__nv_bfloat16>(), partials.p,
                             stream));
          }
          MOE_CUDA(cudaStreamEndCapture(stream, &graph));
          MOE_CUDA(cudaGraphInstantiate(&calls_graph, graph, 0));
          MOE_CUDA(cudaGraphDestroy(graph));
        }
        for (int i = 0; i < samples + 3; ++i) {
          MOE_CUDA(cudaMemsetAsync(flush.p, i & 0xFF, flush.bytes, stream));
          if (source == 1) {
            MOE_CUDA(cudaMemcpyAsync(bk.p, listed.p, rows_bytes, cudaMemcpyDeviceToDevice, stream));
            MOE_CUDA(cudaMemcpyAsync(bv.p, listed.p, rows_bytes, cudaMemcpyDeviceToDevice, stream));
          }
          const int calls = source == 0 ? 1 : kByIndexCalls;
          MOE_CUDA(cudaEventRecord(start, stream));
          if (source == 0) {
            SP_OK(sp::attend(g, kv, batch, q.as<__nv_bfloat16>(), selection, out.as<__nv_bfloat16>(), partials.p,
                             stream));
          } else {
            MOE_CUDA(cudaGraphLaunch(calls_graph, stream));
          }
          MOE_CUDA(cudaEventRecord(stop, stream));
          MOE_CUDA(cudaEventSynchronize(stop));
          float ms = 0.0F;
          MOE_CUDA(cudaEventElapsedTime(&ms, start, stop));
          if (i >= 3) us.push_back(1000.0 * ms / calls);
        }
        if (calls_graph != nullptr) MOE_CUDA(cudaGraphExecDestroy(calls_graph));
        std::printf("  %-14s %-12s ctx %6d  %d x %d = %d rows  splits %3d  median %7.2f us  mean %7.2f  p10 %7.2f  "
                    "p90 %7.2f\n",
                    model->name, source == 0 ? "bf16-pages" : "hq-by-index", context, shape.lanes, shape.tokens,
                    rows, sp::splits_for(g, rows), percentile(us, 0.5), middle_mean(us), percentile(us, 0.1),
                    percentile(us, 0.9));
      }
    }
  }
  MOE_CUDA(cudaEventDestroy(start));
  MOE_CUDA(cudaEventDestroy(stop));
  MOE_CUDA(cudaStreamDestroy(stream));
  return 0;
}
