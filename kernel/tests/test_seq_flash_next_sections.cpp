// GitHub #302, #303 (spec flash-next/05): a sequence pool built with
// Flash-Next's indexer and n-gram sections -- OURS.
//
// On the device, the sections are carried by every way a sequence's state
// moves (ADR 0024's "by all or by none"):
// - a slot's indexer tails and n-gram conv columns come back zeroed to its
//   next sequence;
// - a prefix publish into a device retained slot, and its claim, hand the
//   claimant the publisher's tails and conv state at the prefix, and the
//   prefix's pages -- with their block keys -- in place;
// - a checkpoint capture into a host retained slot, and its claim, hand over
//   the state at the opener and a copy of the partial page's block keys;
// - a snapshot (of a sequence standing on a prefix) and a materialized
//   checkpoint blob restore into a fresh sequence with every page's keys,
//   the tails and the conv state, and its blobs carry Flash-Next's own layout
//   version.
// The program writes these sections; here the test writes known bytes into
// them and moves the frontier by hand, as a program's chunk would.
//
// GitHub #816: on a pool built with Qwen4-35B-A3B's DFlash2 drafter its
// window is one more of them, 10 MiB a slot at the drafter's geometry, and
// every move above carries it and its frontier; a blob of a pool without the
// drafter, or with the MTP head's layer, is refused by name, and the reverse.
//
// GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing device fails.

#include "dflash2_test_geometry.h"
#include "ignis_model.h"
#include "ignis_seq.h"
#include "ignis_seq_internal.h"
#include "ignis_seq_prefix_internal.h"
#include "ignis_seq_sections.h"
#include "seq_window_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;

void check(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++g_failed;
  }
}

std::vector<unsigned char> read(const void *device, std::size_t bytes) {
  std::vector<unsigned char> host(bytes);
  cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost);
  return host;
}

constexpr int32_t kLayers = 12;

// A slot's Flash-Next state, as the pool lays it out.
struct SlotState {
  std::vector<unsigned char> tails, conv;
};

SlotState state_of(const ignis_seq_pool &pool, int32_t slot) {
  SlotState s;
  for (int32_t layer = 0; layer < kLayers; ++layer) {
    const auto tail = read(pool.indexer_slot_tail(layer, slot), pool.indexer_tail_slot_bytes);
    s.tails.insert(s.tails.end(), tail.begin(), tail.end());
  }
  s.conv = read(pool.ngram_slot_conv(slot), pool.ngram_conv_slot_bytes);
  return s;
}

void write_state(const ignis_seq_pool &pool, int32_t slot, unsigned char value) {
  for (int32_t layer = 0; layer < kLayers; ++layer) {
    cudaMemset(pool.indexer_slot_tail(layer, slot), value + layer, pool.indexer_tail_slot_bytes);
  }
  cudaMemset(pool.ngram_slot_conv(slot), value, pool.ngram_conv_slot_bytes);
}

std::vector<unsigned char> keys_of(const ignis_seq_pool &pool, const std::vector<int32_t> &pages) {
  std::vector<unsigned char> out;
  for (int32_t layer = 0; layer < kLayers; ++layer) {
    for (int32_t page : pages) {
      const auto keys = read(pool.indexer_page_keys(layer, page), pool.indexer_page_bytes());
      out.insert(out.end(), keys.begin(), keys.end());
    }
  }
  return out;
}

void write_keys(const ignis_seq_pool &pool, int32_t page, unsigned char value) {
  for (int32_t layer = 0; layer < kLayers; ++layer) {
    cudaMemset(pool.indexer_page_keys(layer, page), value + 3 * layer, pool.indexer_page_bytes());
  }
}

// What a program's completed chunk leaves: every frontier at `position`.
void stand_at(ignis_seq &seq, uint64_t position) {
  seq.position = position;
  seq.pending_token = 5;
  for (auto &f : seq.gqa_positions) f = static_cast<uint32_t>(position);
  for (auto &f : seq.gdn_positions) f = static_cast<uint32_t>(position);
}

std::vector<int32_t> pages_of(const ignis_seq &seq, uint32_t count) {
  std::vector<int32_t> pages = ignis_seq_prefix_chain_page_ids(seq.prefix);
  const auto own = seq.kv.page_ids();
  pages.insert(pages.end(), own.begin(), own.end());
  pages.resize(count);
  return pages;
}

// Flash-Next's geometry at a small scale: 12 attention layers of 2 KV heads,
// 2 GDN layers, 16 pages, 3 lanes, a device retained slot and a host one.
ignis_seq_pool_spec small_flash_next_spec() {
  ignis_seq_pool_spec spec{};
  spec.num_kv_heads = 2;
  spec.head_dim = 256;
  spec.kv_format = IGNIS_KV_FORMAT_HQ_E8_2B;
  spec.kv_page_group_count = 16;
  spec.max_context_tokens = 256;
  spec.slot_count = 3;
  spec.gdn_num_layers = 2;
  spec.gdn_conv_channels = 10240;
  spec.gdn_value_heads = 48;
  spec.gdn_head_dim = 128;
  spec.vocab = 1024;
  spec.kv_num_layers = kLayers;
  spec.indexer_key_dim = 128;
  spec.indexer_compress_tokens = 4;
  spec.ngram_conv_columns = 9;
  spec.ngram_conv_channels = 10240;
  spec.retained_slot_count = 1;
  spec.retained_host_slot_count = 1;
  return spec;
}

// GitHub #816: slot `slot`'s lane of the drafter window, every layer's K then V, as the section packs it.
std::vector<unsigned char> window_of(const ignis_seq_pool &pool, int32_t slot) {
  std::vector<unsigned char> out;
  for (uint32_t layer = 0; layer < pool.dflash2_window->layer_count(); ++layer) {
    const ninfer::CyclicKVCacheLayerView view = pool.dflash2_window->layer_view(layer);
    for (const ninfer::Tensor *plane : {&view.k, &view.v}) {
      const ninfer::Tensor lane = plane->slice(3, slot, 1);
      const auto bytes = read(lane.data, lane.bytes());
      out.insert(out.end(), bytes.begin(), bytes.end());
    }
  }
  return out;
}

void write_window(const ignis_seq_pool &pool, int32_t slot, unsigned char value) {
  for (uint32_t layer = 0; layer < pool.dflash2_window->layer_count(); ++layer) {
    const ninfer::CyclicKVCacheLayerView view = pool.dflash2_window->layer_view(layer);
    const ninfer::Tensor k = view.k.slice(3, slot, 1), v = view.v.slice(3, slot, 1);
    cudaMemset(k.data, value + 2 * layer, k.bytes());
    cudaMemset(v.data, value + 2 * layer + 1, v.bytes());
  }
}

// What a DFlash2 load's chunk or round leaves: the window's frontier with the sequence's.
void stand_drafting_at(ignis_seq &seq, uint64_t position) {
  stand_at(seq, position);
  seq.dflash2_position = position;
}

// GitHub #816: the drafter window of Qwen4-35B-A3B's DFlash2 load moves with every other section of
// its sequence, and its frontier with it; a blob is never read by a pool of another drafter.
void check_the_drafter_window_travels() {
  ignis_seq_pool_spec spec = small_flash_next_spec();
  spec.speculative_backend = IGNIS_SPECULATIVE_DFLASH2;
  spec.dflash2 = &test_dflash2::kQwen4_35bA3b;
  ignis_seq_pool *pool = nullptr;
  if (ignis_seq_pool_create(&spec, &pool) != 0) {
    check(false, std::string("window: pool create: ") + ignis_seq_last_error());
    return;
  }
  // 5 layers x 2,048 positions x 2 KV heads x 128 x (K + V) in BF16, from the drafter's geometry.
  check(pool->dflash2_lane_bytes() == 10ull << 20, "window: 10 MiB a slot at Qwen4-35B-A3B's drafter geometry");
  check(ignis_seq_pool_snapshot_format_version(pool) == kIgnisSeqSnapshotFormatVersionFlashNext,
        "window: the pool writes Flash-Next's layout");

  ignis_seq *first = nullptr;
  check(ignis_seq_alloc(pool, 256, &first) == 0, std::string("window: alloc: ") + ignis_seq_last_error());
  if (first == nullptr) {
    ignis_seq_pool_free(pool);
    return;
  }
  const int32_t reused = first->slot;
  write_window(*pool, reused, 0x81);
  cudaDeviceSynchronize();
  ignis_seq_release(pool, first);
  ignis_seq *a = nullptr;
  check(ignis_seq_alloc(pool, 256, &a) == 0 && a->slot == reused, std::string("window: alloc A: ") + ignis_seq_last_error());
  if (a == nullptr) {
    ignis_seq_pool_free(pool);
    return;
  }
  const std::vector<unsigned char> zero = window_of(*pool, a->slot);
  check(std::all_of(zero.begin(), zero.end(), [](unsigned char b) { return b == 0; }),
        "window: a slot's window is zero for its next sequence");

  // A at 64 publishes a prefix into the device retained slot, then at 100 captures into the host one.
  write_state(*pool, a->slot, 0x20);
  write_window(*pool, a->slot, 0x21);
  stand_drafting_at(*a, 64);
  cudaDeviceSynchronize();
  const std::vector<unsigned char> at_prefix = window_of(*pool, a->slot);
  ignis_seq_prefix *prefix = nullptr;
  check(ignis_seq_prefix_publish(pool, a, 64, 0, &prefix) == 0, std::string("window: publish: ") + ignis_seq_last_error());
  write_state(*pool, a->slot, 0x40);
  write_window(*pool, a->slot, 0x41);
  stand_drafting_at(*a, 100);
  cudaDeviceSynchronize();
  const std::vector<unsigned char> at_opener = window_of(*pool, a->slot);
  check(at_opener != at_prefix, "window: A's window moved on past the prefix");
  ignis_seq_checkpoint *checkpoint = nullptr;
  check(ignis_seq_checkpoint_capture(pool, a, 100, 1, &checkpoint) == 0,
        std::string("window: capture: ") + ignis_seq_last_error());

  const auto holds = [&](ignis_seq *s, const std::vector<unsigned char> &window, uint64_t position, const std::string &what) {
    check(window_of(*pool, s->slot) == window, "window: " + what + " holds the window");
    check(s->position == position && s->dflash2_position == position,
          "window: " + what + "'s window stands at its frontier, " + std::to_string(position));
  };
  ignis_seq *c = nullptr;
  check(ignis_seq_alloc_shared(pool, 256, prefix, &c) == 0, std::string("window: claim the prefix: ") + ignis_seq_last_error());
  if (c != nullptr) {
    holds(c, at_prefix, 64, "the prefix's claimant (device retained slot)");
    ignis_seq_release(pool, c);
  }
  ignis_seq *d = nullptr;
  check(ignis_seq_alloc_from_checkpoint(pool, 256, checkpoint, &d) == 0,
        std::string("window: claim the checkpoint: ") + ignis_seq_last_error());
  if (d != nullptr) {
    holds(d, at_opener, 100, "the checkpoint's claimant (host retained slot)");
    ignis_seq_release(pool, d);
  }

  // A snapshotted, whole and a window at a time, and the checkpoint's and the prefix's blobs.
  uint64_t bytes = 0;
  check(ignis_seq_snapshot_size(pool, a, &bytes) == 0, std::string("window: size: ") + ignis_seq_last_error());
  std::vector<unsigned char> blob(bytes);
  check(ignis_seq_snapshot(pool, a, blob.data(), blob.size(), nullptr) == 0,
        std::string("window: snapshot: ") + ignis_seq_last_error());
  const auto restored = [&](const std::vector<unsigned char> &from, uint64_t window, const std::string &what) {
    ignis_seq *r = nullptr;
    check(ignis_seq_alloc(pool, 256, &r) == 0, "window: alloc for " + what + ": " + ignis_seq_last_error());
    if (r == nullptr) {
      return r;
    }
    const int32_t rc = window == 0 ? ignis_seq_restore(pool, r, from.data(), from.size(), nullptr)
                                   : seq_restore_windows(pool, r, from, window);
    check(rc == 0, "window: " + what + ": " + ignis_seq_last_error());
    return r;
  };
  if (ignis_seq *e = restored(blob, 0, "the whole restore")) {
    holds(e, at_opener, 100, "a sequence restored whole");
    ignis_seq_release(pool, e);
  }
  for (const uint64_t window : seq_window_sizes()) {
    const std::string at = " (window " + std::to_string(window) + ")";
    check(seq_take_windows(pool, blob.size(), window,
                           [&](unsigned char *dst, uint64_t n, const ignis_seq_transfer &t) {
                             return ignis_seq_snapshot(pool, a, dst, n, &t);
                           }) == blob,
          "window: the windows are the whole snapshot's bytes" + at);
    if (ignis_seq *w = restored(blob, window, "the windowed restore" + at)) {
      holds(w, at_opener, 100, "a sequence restored window by window" + at);
      ignis_seq_release(pool, w);
    }
  }
  uint64_t ckpt_bytes = 0;
  check(ignis_seq_checkpoint_snapshot_size(pool, checkpoint, &ckpt_bytes) == 0,
        std::string("window: checkpoint blob size: ") + ignis_seq_last_error());
  std::vector<unsigned char> ckpt_blob(ckpt_bytes);
  check(ignis_seq_checkpoint_snapshot(pool, checkpoint, ckpt_blob.data(), ckpt_blob.size(), nullptr) == 0,
        std::string("window: checkpoint blob: ") + ignis_seq_last_error());
  if (ignis_seq *f = restored(ckpt_blob, 0, "the checkpoint blob's restore")) {
    holds(f, at_opener, 100, "the checkpoint's blob");
    ignis_seq_release(pool, f);
  }
  uint64_t prefix_bytes = 0;
  check(ignis_seq_prefix_snapshot_size(pool, prefix, &prefix_bytes) == 0,
        std::string("window: prefix blob size: ") + ignis_seq_last_error());
  std::vector<unsigned char> prefix_blob(prefix_bytes);
  check(ignis_seq_prefix_snapshot(pool, prefix, prefix_blob.data(), prefix_blob.size(), nullptr) == 0,
        std::string("window: prefix blob: ") + ignis_seq_last_error());
  if (ignis_seq *p = restored(prefix_blob, 32ull << 20, "the prefix blob's windowed restore")) {
    holds(p, at_prefix, 64, "the prefix's blob");
    ignis_seq_release(pool, p);
  }

  // A pool of another drafter reads none of it, and none of its blobs is read here.
  for (const int32_t added : {0, 1}) {
    const std::string what = added == 0 ? "a pool without a drafter" : "a pool with the MTP head's layer";
    ignis_seq_pool_spec other_spec = small_flash_next_spec();
    other_spec.kv_num_layers = kLayers + added;
    ignis_seq_pool *other = nullptr;
    if (ignis_seq_pool_create(&other_spec, &other) != 0) {
      check(false, "window: " + what + ": " + ignis_seq_last_error());
      continue;
    }
    ignis_seq *o = nullptr;
    check(ignis_seq_alloc(other, 256, &o) == 0, "window: alloc in " + what);
    if (o != nullptr) {
      const int32_t into = ignis_seq_restore(other, o, blob.data(), blob.size(), nullptr);
      const std::string why = ignis_seq_last_error();
      check(into == IGNIS_SEQ_ERR_BAD_SNAPSHOT &&
                why.find(added == 0 ? "dflash2 drafter state" : "kv plane count") != std::string::npos,
            "window: the drafter's blob is refused by name by " + what + ": " + why);
      stand_at(*o, 100);
      uint64_t theirs_bytes = 0;
      check(ignis_seq_snapshot_size(other, o, &theirs_bytes) == 0, "window: size in " + what);
      std::vector<unsigned char> theirs(theirs_bytes);
      check(ignis_seq_snapshot(other, o, theirs.data(), theirs.size(), nullptr) == 0, "window: snapshot in " + what);
      ignis_seq *back = nullptr;
      check(ignis_seq_alloc(pool, 256, &back) == 0, "window: alloc for a blob of " + what);
      if (back != nullptr) {
        const int32_t from = ignis_seq_restore(pool, back, theirs.data(), theirs.size(), nullptr);
        const std::string refused = ignis_seq_last_error();
        check(from == IGNIS_SEQ_ERR_BAD_SNAPSHOT &&
                  refused.find(added == 0 ? "dflash2 drafter state" : "kv plane count") != std::string::npos,
              "window: a blob of " + what + " is refused by name by the drafter's pool: " + refused);
        ignis_seq_release(pool, back);
      }
      ignis_seq_release(other, o);
    }
    ignis_seq_pool_free(other);
  }

  ignis_seq_checkpoint_release(pool, checkpoint);
  ignis_seq_release(pool, a);
  ignis_seq_prefix_release(pool, prefix);
  ignis_seq_pool_free(pool);
}

double ms_since(std::chrono::steady_clock::time_point began) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
}

// GitHub #309: the whole calls copy a sequence's block keys one run of
// consecutive physical pages at a time. A sequence whose pages are two runs
// -- the allocator found no free run of four -- snapshots to the bytes its
// windows take, and restores into another such sequence with every page's
// keys.
void check_runs_with_a_gap() {
  ignis_seq_pool_spec spec = small_flash_next_spec();
  spec.kv_page_group_count = 8;
  spec.slot_count = 6;
  spec.retained_slot_count = 0;
  spec.retained_host_slot_count = 0;
  ignis_seq_pool *pool = nullptr;
  if (ignis_seq_pool_create(&spec, &pool) != 0) {
    check(false, std::string("gap: pool create: ") + ignis_seq_last_error());
    return;
  }
  // Four two-page sequences fill the pool; letting the first and the third go
  // leaves pages {0, 1} and {4, 5} free, and no run of four.
  ignis_seq *pairs[4] = {};
  for (ignis_seq *&s : pairs) {
    check(ignis_seq_alloc(pool, 128, &s) == 0, std::string("gap: alloc a pair: ") + ignis_seq_last_error());
  }
  ignis_seq_release(pool, pairs[0]);
  ignis_seq_release(pool, pairs[2]);
  ignis_seq *t = nullptr;
  check(ignis_seq_alloc(pool, 256, &t) == 0, std::string("gap: alloc T: ") + ignis_seq_last_error());
  if (t == nullptr) {
    ignis_seq_pool_free(pool);
    return;
  }
  const std::vector<int32_t> t_pages = pages_of(*t, 4);
  check(t_pages[1] + 1 != t_pages[2], "T's pages are two runs");
  for (std::size_t i = 0; i < t_pages.size(); ++i) {
    write_keys(*pool, t_pages[i], static_cast<unsigned char>(0x11 * (i + 1)));
  }
  write_state(*pool, t->slot, 0x33);
  stand_at(*t, 256);
  cudaDeviceSynchronize();
  const std::vector<unsigned char> t_keys = keys_of(*pool, t_pages);

  uint64_t bytes = 0;
  check(ignis_seq_snapshot_size(pool, t, &bytes) == 0, std::string("gap: size: ") + ignis_seq_last_error());
  std::vector<unsigned char> blob(bytes);
  check(ignis_seq_snapshot(pool, t, blob.data(), blob.size(), nullptr) == 0,
        std::string("gap: snapshot: ") + ignis_seq_last_error());
  for (const uint64_t window : seq_window_sizes()) {
    check(seq_take_windows(pool, blob.size(), window,
                           [&](unsigned char *dst, uint64_t n, const ignis_seq_transfer &w) {
                             return ignis_seq_snapshot(pool, t, dst, n, &w);
                           }) == blob,
          "gap: the whole call's bytes are the windows' (window " + std::to_string(window) + ")");
  }

  // The other two pairs go: {2, 3} and {6, 7} free, two runs again.
  ignis_seq_release(pool, pairs[1]);
  ignis_seq_release(pool, pairs[3]);
  ignis_seq *u = nullptr;
  check(ignis_seq_alloc(pool, 256, &u) == 0, std::string("gap: alloc U: ") + ignis_seq_last_error());
  if (u != nullptr) {
    const std::vector<int32_t> u_pages = pages_of(*u, 4);
    check(u_pages[1] + 1 != u_pages[2], "U's pages are two runs");
    check(ignis_seq_restore(pool, u, blob.data(), blob.size(), nullptr) == 0,
          std::string("gap: restore: ") + ignis_seq_last_error());
    check(keys_of(*pool, u_pages) == t_keys, "gap: every page's block keys come back, run by run");
    ignis_seq_release(pool, u);
  }
  ignis_seq_release(pool, t);
  ignis_seq_pool_free(pool);
}

// GitHub #309: a windowed restore's copies run on the transfer stream, which
// is non-blocking, while its sequence was zeroed on the default stream when it
// was drawn. Keep the default stream busy past the draw, and the restore has
// to wait for the zeroing rather than land under it.
void check_restore_lands_after_the_draw(ignis_seq_pool *pool, const std::vector<unsigned char> &blob,
                                        const std::vector<unsigned char> &keys) {
  check(cudaLaunchHostFunc(
            nullptr, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }, nullptr) ==
            cudaSuccess,
        "a busy default stream");
  ignis_seq *r = nullptr;
  check(ignis_seq_alloc(pool, 256, &r) == 0, std::string("alloc R behind the busy stream: ") + ignis_seq_last_error());
  if (r == nullptr) {
    return;
  }
  check(seq_restore_windows(pool, r, blob, 32ull << 20) == 0,
        std::string("restore R at once: ") + ignis_seq_last_error());
  cudaDeviceSynchronize();
  check(keys_of(*pool, pages_of(*r, 2)) == keys, "the restore landed after the draw's zeroing, not under it");
  std::vector<unsigned char> again(blob.size());
  check(ignis_seq_snapshot(pool, r, again.data(), again.size(), nullptr) == 0 && again == blob,
        "and the restored sequence snapshots to the source's bytes");
  ignis_seq_release(pool, r);
}

// GitHub #309: what a live move of a 236,000-token sequence costs at
// Flash-Next's real geometry, each way, measured rather than assumed (spec
// vram-budget/03 AC 37). Printed, not asserted: the whole calls, the windowed
// calls in one window and in 16 MiB ones, the per-page copies the block keys
// took before they were coalesced, and the link itself.
void report_transfer_cost() {
  constexpr uint32_t kTokens = 236000;
  ignis_seq_pool_spec spec = small_flash_next_spec();
  spec.kv_page_group_count = (kTokens + 63) / 64;
  spec.max_context_tokens = spec.kv_page_group_count * 64;
  spec.slot_count = 1;
  spec.gdn_num_layers = 36;
  spec.vocab = 248320;
  spec.retained_slot_count = 0;
  spec.retained_host_slot_count = 0;
  ignis_seq_pool *pool = nullptr;
  if (ignis_seq_pool_create(&spec, &pool) != 0) {
    check(false, std::string("cost: pool create: ") + ignis_seq_last_error());
    return;
  }
  ignis_seq *seq = nullptr;
  check(ignis_seq_alloc(pool, kTokens, &seq) == 0, std::string("cost: alloc: ") + ignis_seq_last_error());
  if (seq == nullptr) {
    ignis_seq_pool_free(pool);
    return;
  }
  stand_at(*seq, kTokens);
  uint64_t bytes = 0;
  check(ignis_seq_snapshot_size(pool, seq, &bytes) == 0, std::string("cost: size: ") + ignis_seq_last_error());
  unsigned char *pinned = nullptr;
  if (cudaMallocHost(reinterpret_cast<void **>(&pinned), bytes) != cudaSuccess) {
    check(false, "cost: cudaMallocHost");
    ignis_seq_release(pool, seq);
    ignis_seq_pool_free(pool);
    return;
  }
  void *stream = ignis_seq_pool_transfer_stream(pool);
  const auto fenced = [&] {
    uint64_t fence = 0;
    return ignis_seq_pool_fence(pool, stream, &fence) == 0 && ignis_seq_pool_fence_wait(pool, fence) == 0;
  };
  const auto windowed_out = [&](uint64_t window) {
    bool ok = true;
    for (uint64_t at = 0; at < bytes; at += window) {
      const ignis_seq_transfer t{at, std::min(window, bytes - at), bytes, stream};
      ok = ok && ignis_seq_snapshot(pool, seq, pinned + at, t.bytes, &t) == 0;
    }
    return ok && fenced();
  };
  const auto windowed_in = [&](uint64_t window) {
    bool ok = true;
    for (uint64_t at = 0; at < bytes; at += window) {
      const ignis_seq_transfer t{at, std::min(window, bytes - at), bytes, stream};
      ok = ok && ignis_seq_restore(pool, seq, pinned + at, t.bytes, &t) == 0;
    }
    return ok && fenced();
  };
  // One untimed pass: a fresh pinned region pays page-table work first.
  check(ignis_seq_snapshot(pool, seq, pinned, bytes, nullptr) == 0, "cost: warm-up snapshot");
  constexpr int kReps = 3;
  const auto timed = [&](const char *what, auto &&call) {
    double total = 0;
    for (int rep = 0; rep < kReps; ++rep) {
      const auto began = std::chrono::steady_clock::now();
      check(call(), std::string("cost: ") + what + ": " + ignis_seq_last_error());
      total += ms_since(began);
    }
    const double ms = total / kReps;
    std::printf("  %-34s %8.1f ms  %5.2f GB/s\n", what, ms, static_cast<double>(bytes) / (ms * 1e6));
  };
  std::printf("transfer cost at Flash-Next's geometry, %u tokens, hq-e8-2b: %llu B\n", kTokens,
              static_cast<unsigned long long>(bytes));
  timed("whole snapshot (device -> host)", [&] { return ignis_seq_snapshot(pool, seq, pinned, bytes, nullptr) == 0; });
  timed("whole restore (host -> device)", [&] { return ignis_seq_restore(pool, seq, pinned, bytes, nullptr) == 0; });
  timed("windowed snapshot, one window", [&] { return windowed_out(bytes); });
  timed("windowed snapshot, 16 MiB windows", [&] { return windowed_out(16ull << 20); });
  timed("windowed restore, one window", [&] { return windowed_in(bytes); });
  timed("windowed restore, 16 MiB windows", [&] { return windowed_in(16ull << 20); });

  // The block keys as the whole calls copied them before #309: one 4 KiB
  // copy per page per attention layer, on the default stream.
  const std::size_t page_bytes = pool->indexer_page_bytes();
  const auto pages = seq->kv.page_ids();
  const auto began = std::chrono::steady_clock::now();
  std::size_t copies = 0;
  for (int32_t layer = 0; layer < pool->kv_num_layers; ++layer) {
    for (const int32_t page : pages) {
      cudaMemcpyAsync(pinned + copies * page_bytes, pool->indexer_page_keys(layer, page), page_bytes,
                      cudaMemcpyDeviceToHost, nullptr);
      ++copies;
    }
  }
  check(cudaStreamSynchronize(nullptr) == cudaSuccess, "cost: per-page copies");
  const double per_page_ms = ms_since(began);
  std::printf("  the block keys a page at a time: %zu copies of %zu B, %.1f ms (%.2f us each)\n", copies, page_bytes,
              per_page_ms, per_page_ms * 1e3 / static_cast<double>(copies));

  // The link: one copy of the same bytes from one device buffer.
  void *device = nullptr;
  if (cudaMalloc(&device, bytes) == cudaSuccess) {
    timed("one cudaMemcpy, device -> host", [&] {
      return cudaMemcpy(pinned, device, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    });
    timed("one cudaMemcpy, host -> device", [&] {
      return cudaMemcpy(device, pinned, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    });
    cudaFree(device);
  }
  cudaFreeHost(pinned);
  ignis_seq_release(pool, seq);
  ignis_seq_pool_free(pool);
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return 1;
  }

  ignis_seq_pool_spec spec = small_flash_next_spec();

  struct ignis_seq_pool_plan plan{};
  check(ignis_seq_pool_plan(&spec, &plan) == 0, std::string("plans: ") + ignis_seq_last_error());
  ignis_seq_pool *pool = nullptr;
  if (ignis_seq_pool_create(&spec, &pool) != 0) {
    std::fprintf(stderr, "FATAL: ignis_seq_pool_create: %s\n", ignis_seq_last_error());
    return 1;
  }
  struct ignis_seq_pool_stats stats{};
  check(ignis_seq_pool_stats(pool, &stats) == 0, "stats");
  check(stats.indexer_bytes == plan.indexer_bytes && stats.ngram_conv_bytes == plan.ngram_conv_bytes &&
            stats.retained_host_bytes == plan.retained_host_bytes,
        "the pool holds what its plan named");
  check(ignis_seq_pool_snapshot_format_version(pool) == kIgnisSeqSnapshotFormatVersionFlashNext,
        "a Flash-Next pool writes its own family's layout version");

  // --- a slot's sections are zero for its next sequence ---------------------
  ignis_seq *first = nullptr;
  check(ignis_seq_alloc(pool, 256, &first) == 0, std::string("alloc: ") + ignis_seq_last_error());
  const int32_t reused = first->slot;
  write_state(*pool, reused, 0xA5);
  cudaDeviceSynchronize();
  ignis_seq_release(pool, first);
  ignis_seq *a = nullptr;
  check(ignis_seq_alloc(pool, 256, &a) == 0, std::string("alloc A: ") + ignis_seq_last_error());
  check(a->slot == reused, "the pool hands the freed slot back (LIFO)");
  const SlotState zero = state_of(*pool, a->slot);
  bool zeroed = true;
  for (unsigned char b : zero.tails) zeroed = zeroed && b == 0;
  for (unsigned char b : zero.conv) zeroed = zeroed && b == 0;
  check(zeroed, "the slot's indexer tails and n-gram conv columns are zero for its next sequence");

  // --- A writes its first page and publishes it as a prefix -----------------
  const std::vector<int32_t> a_own = [&] {
    const auto ids = a->kv.page_ids();
    return std::vector<int32_t>(ids.begin(), ids.end());
  }();
  write_keys(*pool, a_own[0], 0x10);
  write_state(*pool, a->slot, 0x20);
  stand_at(*a, 64);
  cudaDeviceSynchronize();
  const SlotState at_prefix = state_of(*pool, a->slot);
  ignis_seq_prefix *prefix = nullptr;
  check(ignis_seq_prefix_publish(pool, a, 64, 0, &prefix) == 0,
        std::string("publish 64 tokens into the device retained slot: ") + ignis_seq_last_error());

  // A goes on to 100 tokens: its second page's keys, new tails and conv.
  const std::vector<int32_t> a_pages = pages_of(*a, 2);
  write_keys(*pool, a_pages[1], 0x30);
  write_state(*pool, a->slot, 0x40);
  stand_at(*a, 100);
  cudaDeviceSynchronize();
  const SlotState at_opener = state_of(*pool, a->slot);
  const std::vector<unsigned char> a_keys = keys_of(*pool, a_pages);
  ignis_seq_checkpoint *checkpoint = nullptr;
  check(ignis_seq_checkpoint_capture(pool, a, 100, 1, &checkpoint) == 0,
        std::string("capture at 100 into the host retained slot: ") + ignis_seq_last_error());

  // --- the prefix's claimant: the state at 64, the prefix's page in place ---
  ignis_seq *c = nullptr;
  check(ignis_seq_alloc_shared(pool, 256, prefix, &c) == 0, std::string("claim the prefix: ") + ignis_seq_last_error());
  if (c != nullptr) {
    const SlotState got = state_of(*pool, c->slot);
    check(got.tails == at_prefix.tails && got.conv == at_prefix.conv,
          "the prefix's claimant holds the publisher's tails and conv state at the prefix");
    check(pages_of(*c, 1)[0] == a_own[0], "the claimant reads the prefix's page in place");
    check(c->position == 64, "the claimant stands at the prefix");
    ignis_seq_release(pool, c);
  }

  // --- the checkpoint's claimant: the state at 100, its own copy of page 1 --
  ignis_seq *d = nullptr;
  check(ignis_seq_alloc_from_checkpoint(pool, 256, checkpoint, &d) == 0,
        std::string("claim the checkpoint: ") + ignis_seq_last_error());
  if (d != nullptr) {
    const SlotState got = state_of(*pool, d->slot);
    check(got.tails == at_opener.tails && got.conv == at_opener.conv,
          "the checkpoint's claimant holds the tails and conv state at the opener (through the host slot)");
    const std::vector<int32_t> d_pages = pages_of(*d, 2);
    check(d_pages[0] == a_pages[0] && d_pages[1] != a_pages[1], "page 0 shared, page 1 the claimant's own");
    check(keys_of(*pool, d_pages) == a_keys, "the claimant's copy of the partial page carries its block keys");
    ignis_seq_release(pool, d);
  }

  // --- a snapshot of A (standing on the prefix) into a fresh sequence --------
  uint64_t bytes = 0;
  check(ignis_seq_snapshot_size(pool, a, &bytes) == 0, std::string("snapshot size: ") + ignis_seq_last_error());
  std::vector<unsigned char> blob(bytes);
  check(ignis_seq_snapshot(pool, a, blob.data(), blob.size(), nullptr) == 0, std::string("snapshot: ") + ignis_seq_last_error());
  ignis_seq_snapshot_header header{};
  std::memcpy(&header, blob.data(), sizeof(header));
  check(header.format_version == kIgnisSeqSnapshotFormatVersionFlashNext, "the blob names Flash-Next's layout");
  ignis_seq *e = nullptr;
  check(ignis_seq_alloc(pool, 256, &e) == 0, std::string("alloc E: ") + ignis_seq_last_error());
  check(ignis_seq_restore(pool, e, blob.data(), blob.size(), nullptr) == 0, std::string("restore: ") + ignis_seq_last_error());
  {
    const SlotState got = state_of(*pool, e->slot);
    check(got.tails == at_opener.tails && got.conv == at_opener.conv, "the restored tails and conv state are A's");
    check(keys_of(*pool, pages_of(*e, 2)) == a_keys, "the restored pages carry A's block keys");
    check(e->position == 100, "the restored sequence stands at 100");
  }
  ignis_seq_release(pool, e);

  // --- the checkpoint materialized and restored ------------------------------
  uint64_t ckpt_bytes = 0;
  check(ignis_seq_checkpoint_snapshot_size(pool, checkpoint, &ckpt_bytes) == 0,
        std::string("checkpoint blob size: ") + ignis_seq_last_error());
  std::vector<unsigned char> ckpt_blob(ckpt_bytes);
  check(ignis_seq_checkpoint_snapshot(pool, checkpoint, ckpt_blob.data(), ckpt_blob.size(), nullptr) == 0,
        std::string("checkpoint blob: ") + ignis_seq_last_error());
  ignis_seq *f = nullptr;
  check(ignis_seq_alloc(pool, 256, &f) == 0, std::string("alloc F: ") + ignis_seq_last_error());
  check(ignis_seq_restore(pool, f, ckpt_blob.data(), ckpt_blob.size(), nullptr) == 0,
        std::string("restore the checkpoint blob: ") + ignis_seq_last_error());
  {
    const SlotState got = state_of(*pool, f->slot);
    check(got.tails == at_opener.tails && got.conv == at_opener.conv, "the checkpoint blob carries the opener's state");
    check(keys_of(*pool, pages_of(*f, 2)) == a_keys, "and both pages' block keys");
  }
  ignis_seq_release(pool, f);

  // --- spec vram-budget/03: the same blobs a window at a time ----------------
  // A standing on the prefix, the prefix itself (its image in the device
  // retained slot) and the checkpoint (in the host one): windows laid end to
  // end are the whole calls' bytes, and a restore fed window by window gives
  // the sequence the whole restore gave.
  uint64_t prefix_bytes = 0;
  check(ignis_seq_prefix_snapshot_size(pool, prefix, &prefix_bytes) == 0,
        std::string("prefix blob size: ") + ignis_seq_last_error());
  std::vector<unsigned char> prefix_blob(prefix_bytes);
  check(ignis_seq_prefix_snapshot(pool, prefix, prefix_blob.data(), prefix_blob.size(), nullptr) == 0,
        std::string("prefix blob: ") + ignis_seq_last_error());
  for (const uint64_t window : seq_window_sizes()) {
    const std::string at = " (window " + std::to_string(window) + ")";
    check(seq_take_windows(pool, blob.size(), window,
                           [&](unsigned char *dst, uint64_t n, const ignis_seq_transfer &t) {
                             return ignis_seq_snapshot(pool, a, dst, n, &t);
                           }) == blob,
          "a sequence on a prefix, window by window" + at);
    check(seq_take_windows(pool, prefix_blob.size(), window,
                           [&](unsigned char *dst, uint64_t n, const ignis_seq_transfer &t) {
                             return ignis_seq_prefix_snapshot(pool, prefix, dst, n, &t);
                           }) == prefix_blob,
          "a prefix blob, window by window" + at);
    check(seq_take_windows(pool, ckpt_blob.size(), window,
                           [&](unsigned char *dst, uint64_t n, const ignis_seq_transfer &t) {
                             return ignis_seq_checkpoint_snapshot(pool, checkpoint, dst, n, &t);
                           }) == ckpt_blob,
          "a checkpoint blob from a host retained slot, window by window" + at);
    ignis_seq *w = nullptr;
    check(ignis_seq_alloc(pool, 256, &w) == 0, std::string("alloc W: ") + ignis_seq_last_error());
    check(seq_restore_windows(pool, w, blob, window) == 0,
          std::string("a restore fed window by window") + at + ": " + ignis_seq_last_error());
    {
      const SlotState got = state_of(*pool, w->slot);
      check(got.tails == at_opener.tails && got.conv == at_opener.conv, "the windowed restore's tails and conv" + at);
      check(keys_of(*pool, pages_of(*w, 2)) == a_keys, "the windowed restore's block keys" + at);
      check(w->position == 100 && w->restoring == nullptr, "the windowed restore stands at 100, complete" + at);
      uint64_t again_bytes = 0;
      check(ignis_seq_snapshot_size(pool, w, &again_bytes) == 0 && again_bytes == blob.size(), "same size" + at);
      std::vector<unsigned char> again(again_bytes);
      check(ignis_seq_snapshot(pool, w, again.data(), again.size(), nullptr) == 0 && again == blob,
            "the windowed restore snapshots to the source's bytes" + at);
    }
    ignis_seq_release(pool, w);
  }
  check_restore_lands_after_the_draw(pool, blob, a_keys);

  ignis_seq_checkpoint_release(pool, checkpoint);

  // --- GitHub #306: a capture standing on nothing lends page 0 -------------
  // The pages below the opener are lent to a pages-only link and stay where
  // they are; a claimant of the checkpoint reads both pages' keys -- the
  // partial page's through its copy -- and the opener's state, and the link
  // takes page 0 when the sequence is released.
  struct ignis_seq_pool_stats before_g{};
  check(ignis_seq_pool_stats(pool, &before_g) == 0, "stats before G");
  ignis_seq *g = nullptr;
  check(ignis_seq_alloc(pool, 256, &g) == 0, std::string("alloc G: ") + ignis_seq_last_error());
  const std::vector<int32_t> g_pages = pages_of(*g, 2);
  write_keys(*pool, g_pages[0], 0x50);
  write_keys(*pool, g_pages[1], 0x60);
  write_state(*pool, g->slot, 0x70);
  stand_at(*g, 100);
  cudaDeviceSynchronize();
  const SlotState g_state = state_of(*pool, g->slot);
  const std::vector<unsigned char> g_keys = keys_of(*pool, g_pages);
  ignis_seq_checkpoint *handed = nullptr;
  check(ignis_seq_checkpoint_capture(pool, g, 100, 1, &handed) == 0,
        std::string("capture at 100 over a page that is no prefix yet: ") + ignis_seq_last_error());
  if (handed != nullptr) {
    check(g->lent_to != nullptr && g->lent_to->lent.size() == 1 && g->lent_to->lent[0] == g_pages[0] &&
              g->shared_pages == 0 && pages_of(*g, 2) == g_pages,
          "page 0 is lent to a link, and the sequence's pages are where they were");
    check(keys_of(*pool, g_pages) == g_keys, "with their block keys");
    check(state_of(*pool, g->slot).tails == g_state.tails && state_of(*pool, g->slot).conv == g_state.conv,
          "and its tails and conv state are untouched");
    ignis_seq *h = nullptr;
    check(ignis_seq_alloc_from_checkpoint(pool, 256, handed, &h) == 0,
          std::string("claim the checkpoint over the link: ") + ignis_seq_last_error());
    if (h != nullptr) {
      const SlotState got = state_of(*pool, h->slot);
      check(got.tails == g_state.tails && got.conv == g_state.conv, "the claimant holds the opener's tails and conv");
      check(keys_of(*pool, pages_of(*h, 2)) == g_keys, "and reads both pages' block keys");
      ignis_seq_release(pool, h);
    }
    ignis_seq_checkpoint_release(pool, handed);
  }
  ignis_seq_release(pool, g);
  struct ignis_seq_pool_stats after_g{};
  check(ignis_seq_pool_stats(pool, &after_g) == 0, "stats after G");
  check(after_g.kv_free_pages == before_g.kv_free_pages,
        "the link took page 0 from its lender and went with its last holder: every page came back");

  ignis_seq_release(pool, a);
  ignis_seq_prefix_release(pool, prefix);
  ignis_seq_pool_free(pool);

  check_the_drafter_window_travels();
  check_runs_with_a_gap();
  report_transfer_cost();
  if (g_failed != 0) {
    std::fprintf(stderr, "seq flash-next sections test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("seq flash-next sections test: ok\n");
  return 0;
}
