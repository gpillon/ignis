// ignis kernel leaf -- a decode round's n-gram gate and mapped draw (OURS, ADR 0043). See
// ngram_gate.h.

#include "ngram_gate.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace ignis::flash_next {

namespace {

constexpr int32_t kSwitches = static_cast<int32_t>(RoundSwitch::kCount);
constexpr const char *kEnv[] = {"IGNIS_FN_NGRAM_GATE", "IGNIS_FN_MAPPED_DRAW"};
static_assert(sizeof(kEnv) / sizeof(kEnv[0]) == kSwitches, "every switch names its environment variable");

// As fusion.cu's: kUnread until the first read seeds it from the environment.
constexpr int kUnread = 0, kOff = 1, kOn = 2;
std::atomic<int> g_on[kSwitches] = {};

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

// One block. Thread 0 waits for `ready` to hold the expected ticket (or its abort, or the bound to
// pass); then the block copies the rows into `dst`, or zeroes `dst` on any other outcome, and
// thread 0 writes the outcome and then the ticket.
__global__ void gate_kernel(NgramGateControl *control, const uint4 *rows, uint4 *dst, uint32_t vectors) {
  __shared__ uint32_t outcome;
  __shared__ unsigned long long ticket;
  if (threadIdx.x == 0) {
    const unsigned long long expected = load_volatile(reinterpret_cast<unsigned long long *>(&control->expected));
    const unsigned long long bound = load_volatile(reinterpret_cast<unsigned long long *>(&control->wait_nanos));
    const unsigned long long began = globaltimer();
    uint32_t o = kGatePending;
    while (o == kGatePending) {
      const unsigned long long ready = load_acquire_sys(reinterpret_cast<unsigned long long *>(&control->ready));
      if (ready == expected) {
        o = kGatePassed;
      } else if (ready == (expected | kGateAbortBit)) {
        o = kGateAborted;
      } else if (globaltimer() - began >= bound) {
        o = kGateTimedOut;
      } else {
        __nanosleep(256);
      }
    }
    outcome = o;
    ticket = expected;
  }
  __syncthreads();
  const bool passed = outcome == kGatePassed;
  for (uint32_t i = threadIdx.x; i < vectors; i += blockDim.x) {
    dst[i] = passed ? __ldcv(rows + i) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile uint32_t *>(&control->gate_outcome) = outcome;
    __threadfence_system();
    *reinterpret_cast<volatile unsigned long long *>(&control->gate_ticket) = ticket;
  }
}

// One warp: `n0` ids from `src0` into the block's `dst0` and `n1` from `src1` into `dst1`, then the
// expected ticket into `word` (`drawn`, or a verify pass's `accepted_ticket`).
__global__ void publish_kernel(NgramGateControl *control, int32_t *dst0, const int32_t *src0, uint32_t n0,
                               int32_t *dst1, const int32_t *src1, uint32_t n1, uint64_t *word) {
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

// A field of the block's device view, by its offset: an address the host only hands on.
template <class T>
T *device_field(NgramGateControl *device, std::size_t offset) {
  return reinterpret_cast<T *>(reinterpret_cast<unsigned char *>(device) + offset);
}

}  // namespace

bool round_switch(RoundSwitch s) {
  const auto i = static_cast<int32_t>(s);
  int on = g_on[i].load(std::memory_order_relaxed);
  if (on == kUnread) {
    const char *env = std::getenv(kEnv[i]);
    const int seeded = env != nullptr && std::strcmp(env, "0") == 0 ? kOff : kOn;
    on = g_on[i].compare_exchange_strong(on, seeded, std::memory_order_relaxed) ? seeded : on;
  }
  return on == kOn;
}

void set_round_switch(RoundSwitch s, bool on) {
  g_on[static_cast<int32_t>(s)].store(on ? kOn : kOff, std::memory_order_relaxed);
}

const char *ngram_gate_error() { return g_error.c_str(); }

NgramGate::~NgramGate() {
  if (host_ != nullptr) cudaFreeHost(host_);
}

int32_t NgramGate::prepare(uint32_t lanes, std::size_t lane_bytes, std::string *error) {
  if (host_ != nullptr) {
    if (lanes <= lanes_ && lane_bytes == lane_bytes_) return 0;
    *error = "the n-gram gate's block was made for " + std::to_string(lanes_) + " lanes";
    return -1;
  }
  if (lanes == 0 || lanes > kGateMaxRows || lane_bytes == 0 || lane_bytes % sizeof(uint4) != 0) {
    *error = "the n-gram gate takes 1.." + std::to_string(kGateMaxRows) + " rows of 16-byte multiples, not " +
             std::to_string(lanes) + " of " + std::to_string(lane_bytes);
    return -1;
  }
  static_assert(sizeof(NgramGateControl) <= kRowsOffset, "the rows follow the control words");
  const std::size_t bytes = kRowsOffset + static_cast<std::size_t>(lanes) * lane_bytes;
  void *host = nullptr;
  cudaError_t err = cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    *error = std::string("cudaHostAlloc(mapped) of the n-gram gate's block: ") + cudaGetErrorString(err);
    return -1;
  }
  std::memset(host, 0, bytes);
  void *device = nullptr;
  err = cudaHostGetDevicePointer(&device, host, 0);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    cudaFreeHost(host);
    *error = std::string("cudaHostGetDevicePointer of the n-gram gate's block: ") + cudaGetErrorString(err);
    return -1;
  }
  host_ = static_cast<NgramGateControl *>(host);
  device_ = static_cast<NgramGateControl *>(device);
  lanes_ = lanes;
  lane_bytes_ = lane_bytes;
  return 0;
}

void NgramGate::arm(bool gate, bool publish) {
  armed_gate_ = gate && host_ != nullptr;
  armed_publish_ = publish && host_ != nullptr;
}

void NgramGate::disarm() {
  armed_gate_ = false;
  armed_publish_ = false;
}

void NgramGate::set_captured(bool gate, bool publish) {
  captured_gate_ = gate && host_ != nullptr;
  captured_publish_ = publish && host_ != nullptr;
}

void NgramGate::set_verify_captured(bool gate, bool publish) {
  verify_gate_ = gate && host_ != nullptr;
  verify_publish_ = publish && host_ != nullptr;
}

int32_t NgramGate::wait(void *dst, int32_t lanes, cudaStream_t stream) {
  if (!armed_gate_) return 0;
  if (lanes <= 0 || static_cast<uint32_t>(lanes) > lanes_) {
    return fail("the n-gram gate holds " + std::to_string(lanes_) + " lanes' rows, not " + std::to_string(lanes));
  }
  const auto vectors = static_cast<uint32_t>(static_cast<std::size_t>(lanes) * lane_bytes_ / sizeof(uint4));
  const auto *rows = reinterpret_cast<const uint4 *>(reinterpret_cast<const unsigned char *>(device_) + kRowsOffset);
  gate_kernel<<<1, 256, 0, stream>>>(device_, rows, static_cast<uint4 *>(dst), vectors);
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string("the n-gram gate's launch: ") + cudaGetErrorString(err));
}

int32_t NgramGate::publish(const int32_t *ids, uint32_t lanes, cudaStream_t stream) {
  if (!armed_publish_) return 0;
  if (lanes == 0 || lanes > lanes_ || lanes > IGNIS_DECODE_MAX_BATCH) {
    return fail("the mapped draw holds " + std::to_string(lanes_) + " lanes' ids, not " + std::to_string(lanes));
  }
  publish_kernel<<<1, 32, 0, stream>>>(device_, device_field<int32_t>(device_, offsetof(NgramGateControl, ids)), ids,
                                       lanes, nullptr, nullptr, 0,
                                       device_field<uint64_t>(device_, offsetof(NgramGateControl, drawn)));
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
  publish_kernel<<<1, 32, 0, stream>>>(device_, device_field<int32_t>(device_, offsetof(NgramGateControl, licensed)),
                                       licensed, rows,
                                       device_field<int32_t>(device_, offsetof(NgramGateControl, accepted)), accepted,
                                       lanes, device_field<uint64_t>(device_, offsetof(NgramGateControl, accepted_ticket)));
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string("the mapped accept's launch: ") + cudaGetErrorString(err));
}

int32_t NgramGate::publish_drafts(const int32_t *drafts, uint32_t count, cudaStream_t stream) {
  if (!armed_publish_) return 0;
  if (count > kGateMaxRows) {
    return fail("the mapped drafts hold " + std::to_string(kGateMaxRows) + " drafts, not " + std::to_string(count));
  }
  publish_kernel<<<1, 32, 0, stream>>>(device_, device_field<int32_t>(device_, offsetof(NgramGateControl, drafts)),
                                       drafts, count, nullptr, nullptr, 0,
                                       device_field<uint64_t>(device_, offsetof(NgramGateControl, drawn)));
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : fail(std::string("the mapped drafts' launch: ") + cudaGetErrorString(err));
}

uint64_t NgramGate::begin(uint64_t wait_nanos) {
  const uint64_t ticket = ++next_ticket_;
  write_word(&host_->wait_nanos, wait_nanos);
  write_word(&host_->expected, ticket);
  return ticket;
}

uint8_t *NgramGate::rows() const { return reinterpret_cast<uint8_t *>(host_) + kRowsOffset; }

void NgramGate::deliver(uint64_t ticket) { write_word(&host_->ready, ticket); }

void NgramGate::abort(uint64_t ticket) { write_word(&host_->ready, ticket | kGateAbortBit); }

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
  return await(&host_->drawn, ticket, stream, "its drawn ids", error);
}

int32_t NgramGate::await_accepted(uint64_t ticket, cudaStream_t stream, std::string *error) const {
  return await(&host_->accepted_ticket, ticket, stream, "its pass's accept", error);
}

const int32_t *NgramGate::drawn_ids() const { return host_->ids; }
const int32_t *NgramGate::accepted() const { return host_->accepted; }
const int32_t *NgramGate::licensed() const { return host_->licensed; }
const int32_t *NgramGate::drafts() const { return host_->drafts; }

std::string NgramGate::refusal(uint64_t ticket) const {
  if (read_word(&host_->gate_ticket) != ticket) {
    return "the n-gram gate never finished this round";
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  const uint32_t outcome = *reinterpret_cast<const volatile uint32_t *>(&host_->gate_outcome);
  switch (outcome) {
    case kGatePassed:
      return {};
    case kGateAborted:
      return "the round's n-gram rows failed after its graph's launch; the graph ran past its gate on zero rows";
    case kGateTimedOut:
      return "the round's n-gram rows did not reach the card within its " +
             std::to_string(read_word(&host_->wait_nanos) / 1000000) +
             " ms wait (ngram.rows_wait_ms); the graph ran past its gate on zero rows";
    default:
      return "the n-gram gate reported outcome " + std::to_string(outcome);
  }
}

}  // namespace ignis::flash_next
