// ignis kernel leaf -- a round's n-gram gate (OURS, ADR 0043; GitHub #820). See ngram_gate.h.

#include "ngram_gate.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace ignis::flash_next {

namespace {

thread_local std::string g_error;

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// The host's words, read through the mapped view: a system-scope acquire, so the rows the host
// wrote before `ready` are read after it.
__device__ __forceinline__ unsigned long long load_acquire_sys(const unsigned long long *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long load_volatile(const unsigned long long *p) {
  return *reinterpret_cast<const volatile unsigned long long *>(p);
}

// One slice of the gate, the WHILE node's body: one block. Thread 0 waits for `ready` to hold the
// expected ticket, or its abort, for at most the slice; with neither it leaves the condition set,
// and the node runs the slice again. Otherwise the block copies the rows into `dst`, or zeroes
// `dst` on an abort, and thread 0 writes the outcome, then the ticket, and ends the loop.
__global__ void gate_slice(NgramGateControl *control, const uint4 *rows, uint4 *dst, uint32_t vectors,
                           cudaGraphConditionalHandle loop) {
  __shared__ uint32_t outcome;
  __shared__ unsigned long long ticket;
  if (threadIdx.x == 0) {
    const unsigned long long expected = load_volatile(reinterpret_cast<unsigned long long *>(&control->expected));
    const unsigned long long slice = load_volatile(reinterpret_cast<unsigned long long *>(&control->slice_nanos));
    const unsigned long long began = globaltimer();
    uint32_t o = kGatePending;
    for (;;) {
      const unsigned long long ready = load_acquire_sys(reinterpret_cast<unsigned long long *>(&control->ready));
      if (ready == expected) {
        o = kGatePassed;
        break;
      }
      if (ready == (expected | kGateAbortBit)) {
        o = kGateAborted;
        break;
      }
      if (globaltimer() - began >= slice) break;
      __nanosleep(256);
    }
    outcome = o;
    ticket = expected;
    if (o == kGatePending) cudaGraphSetConditional(loop, 1U);
  }
  __syncthreads();
  if (outcome == kGatePending) return;
  const bool passed = outcome == kGatePassed;
  for (uint32_t i = threadIdx.x; i < vectors; i += blockDim.x) {
    dst[i] = passed ? __ldcv(rows + i) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile uint32_t *>(&control->gate_outcome) = outcome;
    __threadfence_system();
    *reinterpret_cast<volatile unsigned long long *>(&control->gate_ticket) = ticket;
    cudaGraphSetConditional(loop, 0U);
  }
}

// One warp: `n0` ids from `src0` into the block's `dst0` and `n1` from `src1` into `dst1`, then the
// expected ticket into `word` (`drawn`, or a verify pass's `accepted_ticket`).
__global__ void publish_kernel(NgramGateControl *control, int32_t *dst0, const int32_t *src0, uint32_t n0,
                               int32_t *dst1, const int32_t *src1, uint32_t n1, unsigned long long *word) {
  for (uint32_t i = threadIdx.x; i < n0; i += blockDim.x) reinterpret_cast<volatile int32_t *>(dst0)[i] = src0[i];
  for (uint32_t i = threadIdx.x; i < n1; i += blockDim.x) reinterpret_cast<volatile int32_t *>(dst1)[i] = src1[i];
  __threadfence_system();
  __syncwarp();
  if (threadIdx.x == 0) {
    const unsigned long long expected = load_volatile(reinterpret_cast<unsigned long long *>(&control->expected));
    *reinterpret_cast<volatile unsigned long long *>(word) = expected;
  }
}

void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#endif
}

// A field of the block's device view, by its offset: an address the host only hands on.
template <class T>
T *device_field(NgramGateControl *device, std::size_t offset) {
  return reinterpret_cast<T *>(reinterpret_cast<unsigned char *>(device) + offset);
}

uint64_t read_word(const uint64_t *p) { return *reinterpret_cast<const volatile uint64_t *>(p); }

void write_word(uint64_t *p, uint64_t value) {
  // Every store before it (the rows) is visible before it (x86 orders stores; the fence keeps the
  // compiler from moving them past it).
  std::atomic_thread_fence(std::memory_order_seq_cst);
  *reinterpret_cast<volatile uint64_t *>(p) = value;
}

int32_t fail(const std::string &why) {
  g_error = why;
  return -1;
}

std::string cuda_failure(const char *what, cudaError_t err) {
  (void)cudaGetLastError();
  return std::string(what) + ": " + cudaGetErrorString(err);
}

// A WHILE node whose body is one gate slice, added to `graph` after `deps`. 0, or -1 and *error.
int32_t add_gate(cudaGraph_t graph, const cudaGraphNode_t *deps, const cudaGraphEdgeData *edges, std::size_t count,
                 NgramGateControl *control, const uint4 *rows, uint4 *dst, uint32_t vectors, cudaGraphNode_t *out,
                 std::string *error) {
  cudaGraphConditionalHandle loop{};
  cudaError_t err = cudaGraphConditionalHandleCreate(&loop, graph, 1, cudaGraphCondAssignDefault);
  if (err != cudaSuccess) {
    *error = cuda_failure("cudaGraphConditionalHandleCreate", err);
    return -1;
  }
  cudaGraphNodeParams node{};
  node.type = cudaGraphNodeTypeConditional;
  node.conditional.handle = loop;
  node.conditional.type = cudaGraphCondTypeWhile;
  node.conditional.size = 1;
  err = cudaGraphAddNode(out, graph, deps, edges, count, &node);
  if (err != cudaSuccess) {
    *error = cuda_failure("cudaGraphAddNode(the gate's WHILE node)", err);
    return -1;
  }
  void *args[] = {&control, &rows, &dst, &vectors, &loop};
  cudaKernelNodeParams kernel{};
  kernel.func = reinterpret_cast<void *>(gate_slice);
  kernel.gridDim = dim3(1);
  kernel.blockDim = dim3(256);
  kernel.kernelParams = args;
  cudaGraphNode_t slice = nullptr;
  err = cudaGraphAddKernelNode(&slice, node.conditional.phGraph_out[0], nullptr, 0, &kernel);
  if (err != cudaSuccess) {
    *error = cuda_failure("cudaGraphAddKernelNode(the gate's slice)", err);
    return -1;
  }
  return 0;
}

// Whether this driver builds and instantiates a graph holding the gate, tried once on a graph of
// its own with nothing launched.
int32_t probe_conditional_nodes(NgramGateControl *device, std::string *error) {
  cudaGraph_t graph = nullptr;
  cudaError_t err = cudaGraphCreate(&graph, 0);
  if (err != cudaSuccess) {
    *error = cuda_failure("cudaGraphCreate", err);
    return -1;
  }
  cudaGraphNode_t node = nullptr;
  int32_t rc = add_gate(graph, nullptr, nullptr, 0, device, nullptr, nullptr, 0, &node, error);
  if (rc == 0) {
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    if (err != cudaSuccess) {
      *error = cuda_failure("cudaGraphInstantiate(a graph holding the gate)", err);
      rc = -1;
    } else {
      cudaGraphExecDestroy(exec);
    }
  }
  cudaGraphDestroy(graph);
  return rc;
}

}  // namespace

const char *ngram_gate_error() { return g_error.c_str(); }

NgramGate::~NgramGate() {
  if (host_ != nullptr) cudaFreeHost(host_);
}

int32_t NgramGate::prepare(uint32_t rows, std::size_t row_bytes, std::string *error) {
  if (host_ != nullptr) {
    if (rows <= rows_ && row_bytes == row_bytes_) return 0;
    *error = "the n-gram gate's block was made for " + std::to_string(rows_) + " rows of " +
             std::to_string(row_bytes_) + " bytes";
    return -1;
  }
  if (rows == 0 || rows > kGateMaxRows || row_bytes == 0 || row_bytes % sizeof(uint4) != 0) {
    *error = "the n-gram gate takes 1.." + std::to_string(kGateMaxRows) + " rows of 16-byte multiples, not " +
             std::to_string(rows) + " of " + std::to_string(row_bytes);
    return -1;
  }
  static_assert(sizeof(NgramGateControl) <= kRowsOffset, "the rows follow the control words");
  const std::size_t bytes = kRowsOffset + static_cast<std::size_t>(rows) * row_bytes;
  void *host = nullptr;
  cudaError_t err = cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (err != cudaSuccess) {
    *error = cuda_failure("cudaHostAlloc(mapped) of the n-gram gate's block", err);
    return -1;
  }
  std::memset(host, 0, bytes);
  void *device = nullptr;
  err = cudaHostGetDevicePointer(&device, host, 0);
  if (err != cudaSuccess) {
    cudaFreeHost(host);
    *error = cuda_failure("cudaHostGetDevicePointer of the n-gram gate's block", err);
    return -1;
  }
  if (probe_conditional_nodes(static_cast<NgramGateControl *>(device), error) != 0) {
    cudaFreeHost(host);
    *error = "the n-gram gate needs a conditional graph node: " + *error;
    return -1;
  }
  host_ = static_cast<NgramGateControl *>(host);
  device_ = static_cast<NgramGateControl *>(device);
  rows_ = rows;
  row_bytes_ = row_bytes;
  return 0;
}

void NgramGate::arm(bool gate, bool publish) {
  armed_ = gate && host_ != nullptr;
  armed_publish_ = publish && host_ != nullptr;
}

void NgramGate::disarm() {
  armed_ = false;
  armed_publish_ = false;
}

void NgramGate::set_captured(bool gate, bool publish) {
  captured_ = gate && host_ != nullptr;
  captured_publish_ = publish && host_ != nullptr;
}

void NgramGate::set_verify_captured(bool gate, bool publish) {
  verify_captured_ = gate && host_ != nullptr;
  verify_publish_ = publish && host_ != nullptr;
}

int32_t NgramGate::wait(void *dst, int32_t rows, cudaStream_t stream) {
  if (!armed_) return 0;
  if (rows <= 0 || static_cast<uint32_t>(rows) > rows_) {
    return fail("the n-gram gate holds " + std::to_string(rows_) + " rows, not " + std::to_string(rows));
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
  const cudaGraphNode_t *deps = nullptr;
  const cudaGraphEdgeData *edges = nullptr;
  std::size_t count = 0;
  cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &count);
  if (err != cudaSuccess) return fail(cuda_failure("cudaStreamGetCaptureInfo", err));
  if (status != cudaStreamCaptureStatusActive) return fail("the n-gram gate is added to a round's graph only");
  const auto vectors = static_cast<uint32_t>(static_cast<std::size_t>(rows) * row_bytes_ / sizeof(uint4));
  const auto *src = reinterpret_cast<const uint4 *>(reinterpret_cast<const unsigned char *>(device_) + kRowsOffset);
  cudaGraphNode_t node = nullptr;
  std::string why;
  if (add_gate(graph, deps, edges, count, device_, src, static_cast<uint4 *>(dst), vectors, &node, &why) != 0) {
    return fail(why);
  }
  err = cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies);
  return err == cudaSuccess ? 0 : fail(cuda_failure("cudaStreamUpdateCaptureDependencies", err));
}

int32_t NgramGate::publish(const int32_t *ids, uint32_t lanes, cudaStream_t stream) {
  if (!armed_publish_) return 0;
  if (lanes == 0 || lanes > IGNIS_DECODE_MAX_BATCH) {
    return fail("the mapped draw holds " + std::to_string(IGNIS_DECODE_MAX_BATCH) + " lanes' ids, not " +
                std::to_string(lanes));
  }
  publish_kernel<<<1, 32, 0, stream>>>(device_, device_field<int32_t>(device_, offsetof(NgramGateControl, ids)), ids,
                                       lanes, nullptr, nullptr, 0,
                                       device_field<unsigned long long>(device_, offsetof(NgramGateControl, drawn)));
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string("the mapped draw's launch: ") + cudaGetErrorString(err));
}

int32_t NgramGate::publish_accept(const int32_t *licensed, uint32_t rows, const int32_t *accepted, uint32_t lanes,
                                  cudaStream_t stream) {
  if (!armed_publish_) return 0;
  if (rows == 0 || rows > kGateMaxRows || lanes == 0 || lanes > IGNIS_DECODE_MAX_BATCH) {
    return fail("the mapped accept holds " + std::to_string(kGateMaxRows) + " licensed tokens and " +
                std::to_string(IGNIS_DECODE_MAX_BATCH) + " lanes, not " + std::to_string(rows) + " and " +
                std::to_string(lanes));
  }
  publish_kernel<<<1, 32, 0, stream>>>(
      device_, device_field<int32_t>(device_, offsetof(NgramGateControl, licensed)), licensed, rows,
      device_field<int32_t>(device_, offsetof(NgramGateControl, accepted)), accepted, lanes,
      device_field<unsigned long long>(device_, offsetof(NgramGateControl, accepted_ticket)));
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string("the mapped accept's launch: ") + cudaGetErrorString(err));
}

int32_t NgramGate::publish_drafts(const int32_t *drafts, uint32_t count, const float *chances, cudaStream_t stream) {
  if (!armed_publish_) return 0;
  if (count > kGateMaxRows) {
    return fail("the mapped drafts hold " + std::to_string(kGateMaxRows) + " drafts, not " + std::to_string(count));
  }
  // The chances ride as their bits: the kernel copies words.
  publish_kernel<<<1, 32, 0, stream>>>(device_, device_field<int32_t>(device_, offsetof(NgramGateControl, drafts)),
                                       drafts, count, device_field<int32_t>(device_, offsetof(NgramGateControl, chances)),
                                       reinterpret_cast<const int32_t *>(chances), chances == nullptr ? 0 : count,
                                       device_field<unsigned long long>(device_, offsetof(NgramGateControl, drawn)));
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string("the mapped drafts' launch: ") + cudaGetErrorString(err));
}

uint64_t NgramGate::begin() {
  const uint64_t ticket = ++next_ticket_;
  write_word(&host_->slice_nanos, slice_nanos_);
  write_word(&host_->expected, ticket);
  return ticket;
}

uint8_t *NgramGate::rows() const { return reinterpret_cast<uint8_t *>(host_) + kRowsOffset; }

void NgramGate::deliver(uint64_t ticket) { write_word(&host_->ready, ticket); }

void NgramGate::abort(uint64_t ticket) { write_word(&host_->ready, ticket | kGateAbortBit); }

std::string NgramGate::refusal(uint64_t ticket) const {
  if (read_word(&host_->gate_ticket) != ticket) return "the n-gram gate never finished this round";
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const uint32_t outcome = *reinterpret_cast<const volatile uint32_t *>(&host_->gate_outcome);
  switch (outcome) {
    case kGatePassed:
      return {};
    case kGateAborted:
      return "the round's n-gram rows failed after its graph's launch; the graph ran past its gate on zero rows";
    default:
      return "the n-gram gate reported outcome " + std::to_string(outcome);
  }
}

int32_t NgramGate::await(const uint64_t *word, uint64_t ticket, cudaStream_t stream, const char *what,
                         std::string *error) const {
  using Clock = std::chrono::steady_clock;
  auto queried = Clock::now();
  uint32_t spins = 0;
  while (read_word(word) != ticket) {
    cpu_relax();
    if ((++spins & 1023U) != 0) continue;
    const auto now = Clock::now();
    if (now - queried < std::chrono::milliseconds(1)) continue;
    queried = now;
    // Also flushes the driver's queue, so the graph runs.
    const cudaError_t q = cudaStreamQuery(stream);
    if (q == cudaErrorNotReady) (void)cudaGetLastError();
    if (q == cudaErrorNotReady || read_word(word) == ticket) continue;
    (void)cudaGetLastError();
    *error = q == cudaSuccess ? std::string("the round's graph finished without handing back ") + what
                              : std::string("the round's graph failed: ") + cudaGetErrorString(q);
    return -1;
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  return 0;
}

int32_t NgramGate::await_drawn(uint64_t ticket, cudaStream_t stream, std::string *error) const {
  return await(&host_->drawn, ticket, stream, "its draws", error);
}

int32_t NgramGate::await_accepted(uint64_t ticket, cudaStream_t stream, std::string *error) const {
  return await(&host_->accepted_ticket, ticket, stream, "its pass's accept", error);
}

}  // namespace ignis::flash_next
