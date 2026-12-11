// ignis kernel bench (OURS, GitHub #951): what the first launch of a prompt chunk graph's exec costs,
// model-free. A fresh exec of about a 16,384-token chunk's node count (some 7,200 kernels) whose
// launches before the n-gram rows' gate run tens of ms, then the gate's host node and the rows'
// copy from page-locked memory, then the rest; and the same graph without the host node. For each:
// the host's time instantiating it, uploading it (cudaGraphUpload) where the variant does, and in
// the launch call, and when the card started it, passed the gate and finished, against an event
// recorded just before the launch; its first launch and its second. The gate's rows are ready before
// each launch, so a gate passed long after the launches before it ended is the launch call's own.
//
// Run: ignis_kernel_prefill_graph_launch_bench (no arguments), under the GPU lock.

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr int kBefore = 120;     // launches before the gate, each kSpinNanos
constexpr uint64_t kSpinNanos = 300'000;
constexpr int kAfter = 7'000;    // tiny launches after it
constexpr size_t kRowsBytes = 18u << 20;

void check(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

__global__ void spin(uint64_t nanos) {
  uint64_t start = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  uint64_t now = start;
  while (now - start < nanos) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
}

__global__ void tiny(int *counts) {
  if (threadIdx.x == 0) counts[blockIdx.x] += 1;
}

std::atomic<int> g_open{0};

void CUDART_CB gate(void *) {
  while (g_open.load() == 0) std::this_thread::yield();
}

double ms_since(std::chrono::steady_clock::time_point at) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at).count();
}

struct Events {
  cudaEvent_t before, start, passed, end;
};

cudaGraph_t capture(cudaStream_t stream, bool host_node, const Events &e, void *rows, const void *pinned, int *counts) {
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  check(cudaEventRecordWithFlags(e.start, stream, cudaEventRecordExternal), "start event");
  for (int i = 0; i < kBefore; ++i) spin<<<1, 32, 0, stream>>>(kSpinNanos);
  if (host_node) check(cudaLaunchHostFunc(stream, gate, nullptr), "host node");
  check(cudaMemcpyAsync(rows, pinned, kRowsBytes, cudaMemcpyHostToDevice, stream), "rows copy");
  check(cudaEventRecordWithFlags(e.passed, stream, cudaEventRecordExternal), "passed event");
  for (int i = 0; i < kAfter; ++i) tiny<<<1, 32, 0, stream>>>(counts);
  check(cudaEventRecordWithFlags(e.end, stream, cudaEventRecordExternal), "end event");
  cudaGraph_t graph = nullptr;
  check(cudaStreamEndCapture(stream, &graph), "end capture");
  return graph;
}

void launch_once(cudaGraphExec_t exec, cudaStream_t stream, const Events &e, const char *which) {
  g_open.store(1);  // the rows ready before the launch
  check(cudaEventRecord(e.before, stream), "before event");
  const auto at = std::chrono::steady_clock::now();
  check(cudaGraphLaunch(exec, stream), "launch");
  const double call = ms_since(at);
  check(cudaStreamSynchronize(stream), "synchronize");
  float start = 0, passed = 0, end = 0;
  check(cudaEventElapsedTime(&start, e.before, e.start), "elapsed start");
  check(cudaEventElapsedTime(&passed, e.before, e.passed), "elapsed passed");
  check(cudaEventElapsedTime(&end, e.before, e.end), "elapsed end");
  std::printf("  %-6s launch call %7.2f ms | card: started %6.2f, passed the gate %7.2f, ended %7.2f ms after the launch's event "
              "(the launches before the gate %.1f ms)\n",
              which, call, start, passed, end, kBefore * kSpinNanos / 1e6);
}

void variant(const char *name, bool host_node, bool upload, cudaStream_t stream, void *rows, const void *pinned, int *counts) {
  Events e{};
  for (cudaEvent_t *ev : {&e.before, &e.start, &e.passed, &e.end}) check(cudaEventCreate(ev), "event");
  g_open.store(0);
  cudaGraph_t graph = capture(stream, host_node, e, rows, pinned, counts);
  size_t nodes = 0;
  check(cudaGraphGetNodes(graph, nullptr, &nodes), "nodes");
  size_t free_before = 0, free_after = 0, total = 0;
  check(cudaMemGetInfo(&free_before, &total), "memory");
  auto at = std::chrono::steady_clock::now();
  cudaGraphExec_t exec = nullptr;
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  const double instantiate = ms_since(at);
  check(cudaMemGetInfo(&free_after, &total), "memory");
  double upload_call = 0, upload_done = 0;
  if (upload) {
    at = std::chrono::steady_clock::now();
    check(cudaGraphUpload(exec, stream), "upload");
    upload_call = ms_since(at);
    check(cudaStreamSynchronize(stream), "upload's synchronize");
    upload_done = ms_since(at);
  }
  std::printf("%s: %zu nodes; instantiate %.2f ms, exec %.1f MiB; upload call %.2f ms, done %.2f ms\n", name, nodes, instantiate,
              (free_before - free_after) / 1048576.0, upload_call, upload_done);
  launch_once(exec, stream, e, "first");
  launch_once(exec, stream, e, "second");
  check(cudaGraphExecDestroy(exec), "exec destroy");
  check(cudaGraphDestroy(graph), "graph destroy");
  for (cudaEvent_t ev : {e.before, e.start, e.passed, e.end}) check(cudaEventDestroy(ev), "event destroy");
}

}  // namespace

int main() {
  check(cudaSetDevice(0), "device");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  void *rows = nullptr;
  int *counts = nullptr;
  void *pinned = nullptr;
  check(cudaMalloc(&rows, kRowsBytes), "rows");
  check(cudaMalloc(&counts, sizeof(int)), "counts");
  check(cudaMemset(counts, 0, sizeof(int)), "counts zero");
  check(cudaMallocHost(&pinned, kRowsBytes), "pinned");
  // Warm the kernels and the copy path once, outside any capture.
  spin<<<1, 32, 0, stream>>>(1000);
  tiny<<<1, 32, 0, stream>>>(counts);
  check(cudaMemcpyAsync(rows, pinned, kRowsBytes, cudaMemcpyHostToDevice, stream), "warm copy");
  check(cudaStreamSynchronize(stream), "warm");
  variant("the gate's host node, no upload", true, false, stream, rows, pinned, counts);
  variant("the gate's host node, uploaded", true, true, stream, rows, pinned, counts);
  variant("no host node, no upload", false, false, stream, rows, pinned, counts);
  variant("no host node, uploaded", false, true, stream, rows, pinned, counts);
  check(cudaFreeHost(pinned), "free pinned");
  check(cudaFree(counts), "free counts");
  check(cudaFree(rows), "free rows");
  check(cudaStreamDestroy(stream), "stream destroy");
  return 0;
}
