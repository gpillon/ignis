// ignis kernel bench (OURS, GitHub #951): what the first launch of a prompt chunk graph's exec costs,
// model-free. A fresh exec of about a 16,384-token chunk's node count (some 7,200 kernels) whose
// launches before the n-gram rows' gate run tens of ms, then the gate's host node and the rows'
// copy from page-locked memory, then the rest; and the same graph without the host node. For each:
// the host's time instantiating it, uploading it (cudaGraphUpload) where the variant does, and in
// the launch call, and when the card started it, passed the gate and finished, against an event
// recorded just before the launch; its first launch and its second. The gate's rows are ready before
// each launch, so a gate passed long after the launches before it ended is the launch call's own.
//
// GitHub #951, round 3 (`memory`): what an exec holds of the card and when the driver makes the host
// wait for the card. Graphs of N kernels whose arguments are 128 bytes (a prompt chunk's kernels
// take tens to hundreds): the device memory each instantiation, upload and destroy takes or gives
// back (cudaMemGetInfo), and the host's time in each call with the card idle; then, while the card
// runs a graph of 400 ms, the time of a destroy of another exec (launched before, or never), of an
// instantiation that the driver's memory holds room for and of one it does not, of an upload, of an
// update in place, and of a destroy on another host thread while this one captures, instantiates
// and uploads.
//
// `growth` (a process of its own): instantiations that grow that memory while the card runs a graph,
// and a destroy of the graph running.
//
// `reserve` (a process of its own): a reserve of placeholder execs, then execs of a prompt chunk's node counts.
//
// Run: ignis_kernel_prefill_graph_launch_bench [memory | growth | reserve], under the GPU lock.

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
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

// GitHub #951 round 3: the memory and serialization probe.
struct Wide {
  int *counts;
  uint64_t pad[15];
};

__global__ void wide(Wide w) {
  if (threadIdx.x == 0 && w.pad[blockIdx.x % 15] == 1) w.counts[0] += 1;
}

size_t free_bytes() {
  size_t free = 0, total = 0;
  check(cudaMemGetInfo(&free, &total), "memory");
  return free;
}

double mib(long long bytes) { return static_cast<double>(bytes) / 1048576.0; }

cudaGraph_t capture_wide(cudaStream_t stream, int n, int *counts, uint64_t salt) {
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  Wide w{};
  w.counts = counts;
  for (int i = 0; i < n; ++i) {
    w.pad[0] = salt + static_cast<uint64_t>(i);
    wide<<<1, 32, 0, stream>>>(w);
  }
  cudaGraph_t graph = nullptr;
  check(cudaStreamEndCapture(stream, &graph), "end capture");
  return graph;
}

cudaGraphExec_t instantiate_timed(cudaGraph_t graph, double *ms, long long *took) {
  const size_t before = free_bytes();
  const auto at = std::chrono::steady_clock::now();
  cudaGraphExec_t exec = nullptr;
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  *ms = ms_since(at);
  *took = static_cast<long long>(before) - static_cast<long long>(free_bytes());
  return exec;
}

// A graph of 100 spins of 4 ms: the card busy 400 ms, as a 16,384-token chunk's graph keeps it.
cudaGraphExec_t busy_exec(cudaStream_t stream) {
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  for (int i = 0; i < 100; ++i) spin<<<1, 32, 0, stream>>>(4'000'000);
  cudaGraph_t graph = nullptr;
  check(cudaStreamEndCapture(stream, &graph), "end capture");
  cudaGraphExec_t exec = nullptr;
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  check(cudaGraphUpload(exec, stream), "upload");
  check(cudaGraphLaunch(exec, stream), "launch");
  check(cudaStreamSynchronize(stream), "synchronize");
  check(cudaGraphDestroy(graph), "graph destroy");
  return exec;
}

// An exec of `n` wide kernels, instantiated, uploaded and launched once, the card idle after.
cudaGraphExec_t used_exec(cudaStream_t stream, int n, int *counts, uint64_t salt) {
  cudaGraph_t graph = capture_wide(stream, n, counts, salt);
  cudaGraphExec_t exec = nullptr;
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  check(cudaGraphUpload(exec, stream), "upload");
  check(cudaGraphLaunch(exec, stream), "launch");
  check(cudaStreamSynchronize(stream), "synchronize");
  check(cudaGraphDestroy(graph), "graph destroy");
  return exec;
}

int memory_probe() {
  check(cudaSetDevice(0), "device");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  int *counts = nullptr;
  check(cudaMalloc(&counts, sizeof(int)), "counts");
  check(cudaMemset(counts, 0, sizeof(int)), "counts zero");
  wide<<<1, 32, 0, stream>>>(Wide{counts, {}});
  spin<<<1, 32, 0, stream>>>(1000);
  check(cudaStreamSynchronize(stream), "warm");
  cudaGraphExec_t busy = busy_exec(stream);

  std::printf("A. one exec at a time, the card idle (MiB taken from the card's free memory; ms of the host's)\n");
  for (int n : {1000, 2000, 4000, 6000, 8000, 6000}) {
    cudaGraph_t graph = capture_wide(stream, n, counts, 0);
    double inst_ms = 0;
    long long inst = 0;
    cudaGraphExec_t exec = instantiate_timed(graph, &inst_ms, &inst);
    size_t at = free_bytes();
    auto t = std::chrono::steady_clock::now();
    check(cudaGraphUpload(exec, stream), "upload");
    check(cudaStreamSynchronize(stream), "synchronize");
    const double up_ms = ms_since(t);
    const long long up = static_cast<long long>(at) - static_cast<long long>(free_bytes());
    at = free_bytes();
    check(cudaGraphLaunch(exec, stream), "launch");
    check(cudaStreamSynchronize(stream), "synchronize");
    const long long run = static_cast<long long>(at) - static_cast<long long>(free_bytes());
    at = free_bytes();
    t = std::chrono::steady_clock::now();
    check(cudaGraphExecDestroy(exec), "exec destroy");
    const double destroy_ms = ms_since(t);
    const long long back = static_cast<long long>(free_bytes()) - static_cast<long long>(at);
    check(cudaGraphDestroy(graph), "graph destroy");
    std::printf("  %5d kernels: instantiate %6.2f ms %+6.1f MiB | upload %6.2f ms %+6.1f MiB | first launch %+6.1f MiB | "
                "destroy %6.2f ms, %+6.1f MiB back\n",
                n, inst_ms, mib(inst), up_ms, mib(up), mib(run), destroy_ms, mib(back));
  }

  std::printf("B. two execs of 6,000 kernels alive, then one destroyed and a third instantiated, the card idle\n");
  {
    cudaGraph_t ga = capture_wide(stream, 6000, counts, 1);
    cudaGraph_t gb = capture_wide(stream, 6000, counts, 2);
    cudaGraph_t gc = capture_wide(stream, 6000, counts, 3);
    double ms = 0;
    long long took = 0;
    cudaGraphExec_t a = instantiate_timed(ga, &ms, &took);
    std::printf("  a: instantiate %6.2f ms %+6.1f MiB\n", ms, mib(took));
    cudaGraphExec_t b = instantiate_timed(gb, &ms, &took);
    std::printf("  b: instantiate %6.2f ms %+6.1f MiB\n", ms, mib(took));
    size_t at = free_bytes();
    check(cudaGraphExecDestroy(a), "destroy a");
    std::printf("  a destroyed: %+6.1f MiB back\n", mib(static_cast<long long>(free_bytes()) - static_cast<long long>(at)));
    cudaGraphExec_t c = instantiate_timed(gc, &ms, &took);
    std::printf("  c: instantiate %6.2f ms %+6.1f MiB\n", ms, mib(took));
    at = free_bytes();
    check(cudaGraphExecDestroy(b), "destroy b");
    check(cudaGraphExecDestroy(c), "destroy c");
    std::printf("  b and c destroyed: %+6.1f MiB back\n", mib(static_cast<long long>(free_bytes()) - static_cast<long long>(at)));
    for (cudaGraph_t g : {ga, gb, gc}) check(cudaGraphDestroy(g), "graph destroy");
  }

  std::printf("C. while the card runs a 400 ms graph (host ms of each call)\n");
  const auto busy_call = [&](const char *what, const std::function<void()> &call) {
    check(cudaGraphLaunch(busy, stream), "busy launch");
    const auto t = std::chrono::steady_clock::now();
    call();
    const double ms = ms_since(t);
    check(cudaStreamSynchronize(stream), "synchronize");
    std::printf("  %-78s %8.2f ms\n", what, ms);
  };
  {
    cudaGraphExec_t used = used_exec(stream, 6000, counts, 4);
    busy_call("destroy of another exec, launched before", [&] { check(cudaGraphExecDestroy(used), "destroy"); });
    cudaGraph_t g = capture_wide(stream, 6000, counts, 5);
    cudaGraphExec_t fresh = nullptr;
    check(cudaGraphInstantiate(&fresh, g, 0), "instantiate");
    busy_call("destroy of another exec, never uploaded nor launched", [&] { check(cudaGraphExecDestroy(fresh), "destroy"); });
    check(cudaGraphInstantiate(&fresh, g, 0), "instantiate");
    check(cudaGraphUpload(fresh, stream), "upload");
    check(cudaStreamSynchronize(stream), "synchronize");
    busy_call("destroy of another exec, uploaded, never launched", [&] { check(cudaGraphExecDestroy(fresh), "destroy"); });
    cudaGraphExec_t room = nullptr;
    busy_call("instantiate 6,000 kernels just after an exec of 6,000 was destroyed", [&] {
      check(cudaGraphInstantiate(&room, g, 0), "instantiate");
    });
    busy_call("upload it (the stream busy)", [&] { check(cudaGraphUpload(room, stream), "upload"); });
    cudaGraph_t g2 = capture_wide(stream, 6000, counts, 6);
    busy_call("update it in place from another capture of its shape", [&] {
      cudaGraphExecUpdateResultInfo info{};
      check(cudaGraphExecUpdate(room, g2, &info), "update");
    });
    cudaGraph_t g3 = capture_wide(stream, 6000, counts, 7);
    cudaGraphExec_t second = nullptr;
    long long grew = 0;
    busy_call("instantiate 6,000 more with that one alive", [&] {
      const size_t before = free_bytes();
      check(cudaGraphInstantiate(&second, g3, 0), "instantiate");
      grew = static_cast<long long>(before) - static_cast<long long>(free_bytes());
    });
    std::printf("    (it took %+.1f MiB)\n", mib(grew));
    cudaGraph_t g4 = capture_wide(stream, 2000, counts, 8);
    cudaGraphExec_t small = nullptr;
    busy_call("instantiate 2,000 more with both alive", [&] { check(cudaGraphInstantiate(&small, g4, 0), "instantiate"); });
    check(cudaGraphExecDestroy(small), "destroy");
    // A destroy on another host thread while this one captures, instantiates and uploads.
    double helper_ms = 0, capture_ms = 0, inst_ms = 0, upload_ms = 0;
    check(cudaGraphLaunch(busy, stream), "busy launch");
    std::thread helper([&] {
      const auto t = std::chrono::steady_clock::now();
      check(cudaGraphExecDestroy(second), "helper destroy");
      helper_ms = ms_since(t);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    cudaStream_t side = nullptr;
    check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "side stream");
    auto t = std::chrono::steady_clock::now();
    cudaGraph_t g5 = capture_wide(side, 6000, counts, 9);
    capture_ms = ms_since(t);
    t = std::chrono::steady_clock::now();
    cudaGraphExec_t third = nullptr;
    check(cudaGraphInstantiate(&third, g5, 0), "instantiate");
    inst_ms = ms_since(t);
    t = std::chrono::steady_clock::now();
    check(cudaGraphUpload(third, stream), "upload");
    upload_ms = ms_since(t);
    helper.join();
    check(cudaStreamSynchronize(stream), "synchronize");
    std::printf("  a destroy on another thread %.2f ms, while this one captured 6,000 kernels in %.2f ms, instantiated them in "
                "%.2f ms and uploaded in %.2f ms\n",
                helper_ms, capture_ms, inst_ms, upload_ms);
    // The same work with the busy graph on another stream than the destroyed exec's uploads.
    cudaGraphExec_t other = used_exec(side, 6000, counts, 10);
    busy_call("destroy of an exec uploaded and launched on another stream", [&] { check(cudaGraphExecDestroy(other), "destroy"); });
    const auto t2 = std::chrono::steady_clock::now();
    check(cudaGraphExecDestroy(third), "destroy");
    std::printf("  the card idle: destroy of an exec of 6,000 kernels, uploaded, never launched %.2f ms\n", ms_since(t2));
    const auto t3 = std::chrono::steady_clock::now();
    check(cudaGraphExecDestroy(room), "destroy");
    std::printf("  the card idle: destroy of an exec of 6,000 kernels, uploaded and launched %.2f ms\n", ms_since(t3));
    for (cudaGraph_t each : {g, g2, g3, g4, g5}) check(cudaGraphDestroy(each), "graph destroy");
    check(cudaStreamDestroy(side), "side destroy");
  }
  std::printf("D. the driver's memory for execs trimmed (cudaDeviceGraphMemTrim), and a prompt chunk's node kinds\n");
  {
    size_t at = free_bytes();
    auto t = std::chrono::steady_clock::now();
    check(cudaDeviceGraphMemTrim(0), "trim");
    std::printf("  trim with only the busy exec alive: %.2f ms, %+.1f MiB back\n", ms_since(t),
                mib(static_cast<long long>(free_bytes()) - static_cast<long long>(at)));
    cudaGraph_t ga = capture_wide(stream, 6000, counts, 11);
    cudaGraph_t gb = capture_wide(stream, 6000, counts, 12);
    double ms = 0;
    long long took = 0;
    cudaGraphExec_t a = instantiate_timed(ga, &ms, &took);
    std::printf("  then 6,000 kernels: instantiate %.2f ms %+.1f MiB\n", ms, mib(took));
    // Instantiated while the card runs a graph, the driver's memory growing.
    cudaGraphExec_t b = nullptr;
    busy_call("instantiate 6,000 more, the driver's memory growing", [&] {
      const size_t before = free_bytes();
      check(cudaGraphInstantiate(&b, gb, 0), "instantiate");
      took = static_cast<long long>(before) - static_cast<long long>(free_bytes());
    });
    std::printf("    (it took %+.1f MiB)\n", mib(took));
    cudaStream_t side = nullptr;
    check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "side stream");
    busy_call("upload it on another stream, idle", [&] { check(cudaGraphUpload(b, side), "upload"); });
    check(cudaStreamSynchronize(side), "side synchronize");
    check(cudaGraphLaunch(b, stream), "launch after a side upload");
    check(cudaStreamSynchronize(stream), "synchronize");
    at = free_bytes();
    check(cudaGraphExecDestroy(a), "destroy");
    busy_call("trim after a destroy", [&] { check(cudaDeviceGraphMemTrim(0), "trim"); });
    std::printf("    (%+.1f MiB back)\n", mib(static_cast<long long>(free_bytes()) - static_cast<long long>(at)));
    // A chunk's node kinds: a host node, a copy from page-locked memory, and a fork to another stream
    // joined by events.
    void *dst = nullptr;
    void *pinned = nullptr;
    check(cudaMalloc(&dst, 1 << 20), "dst");
    check(cudaMallocHost(&pinned, 1 << 20), "pinned");
    cudaEvent_t fork = nullptr, join = nullptr;
    check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming), "fork event");
    check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming), "join event");
    g_open.store(1);
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    Wide w{};
    w.counts = counts;
    for (int i = 0; i < 3000; ++i) {
      wide<<<1, 32, 0, stream>>>(w);
      if (i % 500 == 0) {
        check(cudaEventRecord(fork, stream), "fork");
        check(cudaStreamWaitEvent(side, fork, 0), "fork wait");
        wide<<<1, 32, 0, side>>>(w);
        check(cudaEventRecord(join, side), "join");
        check(cudaStreamWaitEvent(stream, join, 0), "join wait");
      }
    }
    check(cudaLaunchHostFunc(stream, gate, nullptr), "host node");
    check(cudaMemcpyAsync(dst, pinned, 1 << 20, cudaMemcpyHostToDevice, stream), "rows copy");
    for (int i = 0; i < 3000; ++i) wide<<<1, 32, 0, stream>>>(w);
    cudaGraph_t gk = nullptr;
    check(cudaStreamEndCapture(stream, &gk), "end capture");
    cudaGraphExec_t k = nullptr;
    busy_call("instantiate 6,000 with a host node, a page-locked copy and forks", [&] {
      check(cudaGraphInstantiate(&k, gk, 0), "instantiate");
    });
    check(cudaGraphUpload(k, side), "upload");
    check(cudaStreamSynchronize(side), "side synchronize");
    check(cudaGraphLaunch(k, stream), "launch");
    check(cudaStreamSynchronize(stream), "synchronize");
    busy_call("destroy it, launched before", [&] { check(cudaGraphExecDestroy(k), "destroy"); });
    check(cudaGraphExecDestroy(b), "destroy");
    for (cudaGraph_t each : {ga, gb, gk}) check(cudaGraphDestroy(each), "graph destroy");
    check(cudaEventDestroy(fork), "fork destroy");
    check(cudaEventDestroy(join), "join destroy");
    check(cudaFreeHost(pinned), "free pinned");
    check(cudaFree(dst), "free dst");
    check(cudaStreamDestroy(side), "side destroy");
  }
  check(cudaGraphExecDestroy(busy), "busy destroy");
  check(cudaFree(counts), "free counts");
  check(cudaStreamDestroy(stream), "stream destroy");
  return 0;
}

// `growth`, in a process of its own: instantiations that grow the driver's memory for execs while the
// card runs a graph, the first ones of the process, and a destroy of the graph running.
int growth_probe() {
  check(cudaSetDevice(0), "device");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  int *counts = nullptr;
  check(cudaMalloc(&counts, sizeof(int)), "counts");
  check(cudaMemset(counts, 0, sizeof(int)), "counts zero");
  wide<<<1, 32, 0, stream>>>(Wide{counts, {}});
  check(cudaStreamSynchronize(stream), "warm");
  cudaGraphExec_t busy = busy_exec(stream);
  std::printf("E. a fresh process: instantiations growing the driver's memory while the card runs a 400 ms graph\n");
  for (int n : {6000, 8000, 2000}) {
    cudaGraph_t g = capture_wide(stream, n, counts, static_cast<uint64_t>(n));
    cudaGraphExec_t exec = nullptr;
    check(cudaGraphLaunch(busy, stream), "busy launch");
    const size_t before = free_bytes();
    const auto t = std::chrono::steady_clock::now();
    check(cudaGraphInstantiate(&exec, g, 0), "instantiate");
    const double ms = ms_since(t);
    const long long took = static_cast<long long>(before) - static_cast<long long>(free_bytes());
    check(cudaStreamSynchronize(stream), "synchronize");
    std::printf("  instantiate %5d kernels %8.2f ms, %+.1f MiB (all alive)\n", n, ms, mib(took));
    check(cudaGraphDestroy(g), "graph destroy");
    (void)exec;  // kept alive, so the next grows the memory again
  }
  // The graph running destroyed: the call's time, and an instantiation right after.
  cudaGraph_t g = capture_wide(stream, 6000, counts, 77);
  check(cudaGraphLaunch(busy, stream), "busy launch");
  auto t = std::chrono::steady_clock::now();
  check(cudaGraphExecDestroy(busy), "destroy running");
  std::printf("  destroy of the graph running: %.2f ms\n", ms_since(t));
  const size_t before = free_bytes();
  t = std::chrono::steady_clock::now();
  cudaGraphExec_t after = nullptr;
  check(cudaGraphInstantiate(&after, g, 0), "instantiate");
  std::printf("  instantiate 6,000 right after it: %.2f ms, %+.1f MiB\n", ms_since(t),
              mib(static_cast<long long>(before) - static_cast<long long>(free_bytes())));
  check(cudaStreamSynchronize(stream), "synchronize");
  check(cudaGraphExecDestroy(after), "destroy");
  check(cudaGraphDestroy(g), "graph destroy");
  check(cudaFree(counts), "free counts");
  check(cudaStreamDestroy(stream), "stream destroy");
  return 0;
}

// `reserve`, in a process of its own: a reserve of the line tried for #951 and dropped -- placeholder
// execs of 1,000 explicit kernel nodes of 512 bytes of arguments until they took 24 MiB, destroyed --
// after a kept exec as the rounds' graphs are, then execs of a prompt chunk's node counts instantiated
// beside each other: whether they take the memory the placeholders gave up (they did not, and one
// placeholder exec took 94 MiB).
struct Big {
  uint64_t words[64];
};

__global__ void big(Big) {}

int reserve_probe() {
  check(cudaSetDevice(0), "device");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  int *counts = nullptr;
  check(cudaMalloc(&counts, sizeof(int)), "counts");
  check(cudaMemset(counts, 0, sizeof(int)), "counts zero");
  wide<<<1, 32, 0, stream>>>(Wide{counts, {}});
  check(cudaStreamSynchronize(stream), "warm");
  cudaGraphExec_t rounds = used_exec(stream, 836, counts, 1);
  std::printf("F. the leaf's reserve replayed, after a kept exec of 836 kernels\n");
  cudaGraph_t graph = nullptr;
  check(cudaGraphCreate(&graph, 0), "graph");
  Big args{};
  void *params[] = {&args};
  cudaKernelNodeParams kernel{};
  kernel.func = reinterpret_cast<void *>(big);
  kernel.gridDim = dim3(1);
  kernel.blockDim = dim3(32);
  kernel.kernelParams = params;
  for (int i = 0; i < 1000; ++i) {
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddKernelNode(&node, graph, nullptr, 0, &kernel), "add node");
  }
  std::vector<cudaGraphExec_t> placeholders;
  long long taken = 0;
  for (int i = 0; i < 16 && taken < (24ll << 20); ++i) {
    double ms = 0;
    long long took = 0;
    placeholders.push_back(instantiate_timed(graph, &ms, &took));
    taken += took;
    std::printf("  placeholder %2d: %6.2f ms %+6.1f MiB (%.1f in all)\n", i, ms, mib(took), mib(taken));
  }
  size_t at = free_bytes();
  for (cudaGraphExec_t exec : placeholders) check(cudaGraphExecDestroy(exec), "destroy");
  std::printf("  destroyed: %+.1f MiB back\n", mib(static_cast<long long>(free_bytes()) - static_cast<long long>(at)));
  std::vector<cudaGraphExec_t> real;
  for (int n : {2300, 2300, 1200, 5000, 7000}) {
    cudaGraph_t g = capture_wide(stream, n, counts, static_cast<uint64_t>(n));
    double ms = 0;
    long long took = 0;
    real.push_back(instantiate_timed(g, &ms, &took));
    check(cudaGraphDestroy(g), "graph destroy");
    std::printf("  %5d kernels of 128 bytes, the ones before alive: %6.2f ms %+6.1f MiB\n", n, ms, mib(took));
  }
  for (cudaGraphExec_t exec : real) check(cudaGraphExecDestroy(exec), "destroy");
  check(cudaGraphDestroy(graph), "graph destroy");
  check(cudaGraphExecDestroy(rounds), "destroy");
  check(cudaFree(counts), "free counts");
  check(cudaStreamDestroy(stream), "stream destroy");
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "reserve") return reserve_probe();
  if (argc > 1 && std::string(argv[1]) == "memory") return memory_probe();
  if (argc > 1 && std::string(argv[1]) == "growth") return growth_probe();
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
