// The Flash-Next QSA sparse attention (spec flash-next/04, GitHub #302, slice S3) at real
// geometry over BF16 KV -- OURS (ADR 0043): 24 query heads over 2 KV heads of 256, every row
// attending to the tokens its selection lists (up to 2051), against fp64 attention masked to
// those tokens (flash_next_sparse_test_common.h states the tolerance).
//
//   prefill  one lane, 300 rows at positions 5000..5299, each with its own 512 blocks + tail
//            (one split per row), and a call straddling the dense threshold (rows <= 2050 list
//            every visible token);
//   decode   three lanes of one token (a long sparse row, a short sparse row, a dense row): the
//            lists spread over 65 splits and merged; also captured in a CUDA graph and replayed;
//   index    the same decode rows read from a [rows][width][kv_heads][256] scratch by list index
//            (the hq-e8-2b decode route's source) must equal the paged run bit for bit;
//   rows     GitHub #831: every row of a call of 1 to 8 rows over 1 to 4 lanes against its own
//            one-row call, from the pages and by index: bit for bit on Qwen4-35B-A3B, while
//            Flash-Next's split still follows the call's rows (until #826);
//   staged   GitHub #837: a prefill call's Staged walk (each tile's K/V copied while the tile
//            before it computes) against the PerTile walk on the same call, bit for bit, from the
//            pages, by position and by index, one split a row and several with the gate in the
//            combine (Qwen4-35B-A3B splits no call past 8 rows: its split call is 8 rows, GitHub
//            #891), lists of 0, 1, 31, 32, 33 and 100 tokens beside full ones; which walk a
//            prefill, a decode and a verify call take;
//   coded    position-coded pages (flash_next_sparse_test_common.h): with every weight exactly 1
//            the output is exactly the listed positions' code histogram, so one wrong, missing or
//            repeated row of 2051 shows as ~16 BF16 ulps -- prefill and decode, and a MUTATION arm
//            (one listed token swapped for an unlisted one) that the check must catch; needle
//            keys, one per decode lane, that the output must return as their V rows;
//   prompt   GitHub #891's follow-up, Qwen4-35B-A3B: a dense prompt call's Dense form against its
//            PerRow form (qsa_sparse.h, PromptForm) on the same PromptRows, bit for bit, at 1 to 2,048
//            rows, first and later chunks; the Dense form refuses a listed selection;
//   listed   GitHub #932, #949, Qwen4-35B-A3B: a listed prompt call's Union form of 2 (the pair walk),
//            4 and 8 rows and its Rows form of 2, 4 and 8 rows, exactly on coded rows and within the fp64
//            bound on random ones, with the PerRow form; a row below 2,048 bit for bit its PerRow form's in
//            every form, and in the Union form a row alone in its group in the call; a call cut at a multiple
//            of the group bit for bit the uncut one; the Rows form's units in parts of the output dimensions
//            bit for bit its whole units; attend_prompt at the group the card's plan gives a load
//            (union_rows_here) that size's call, bit for bit; the Union and Rows forms refuse a dense
//            selection and a group of 3; GitHub #926, the full-rate rule (kernel/src/full_rate.h): they run
//            from compute capability 12.0, so on an older card the arm checks they are refused by name;
//   refusals a dense selection, a GQA group other than 12 or 8.
//
// K, V and q are counter-hash BF16 values in [-1, 1) (q in [-3, 3) for peaked softmaxes) outside
// the coded arms; pages are permuted so the gather goes through the block table. The random arms'
// bound is derived per output in reference().
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "flash_next_sparse_test_common.h"
#include "../src/flash_next/heads.h"
#include "../src/full_rate.h"

#include "ninfer/ops/gqa_attention.h"

#include <set>
#include <utility>

using namespace sparse_test;

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  const fn::Geometry g = geometry();
  std::printf("%s QSA sparse attention (BF16 KV): %d q / 2 KV heads of 256, lists of up to 2051 tokens\n",
              test_geometry::kModel, kQHeads);
  const Pages pg = make_pages();
  const RowFn exact = exact_rows(pg);
  std::vector<uint16_t> q(static_cast<size_t>(kMaxRows) * kQHeads * kHd);
  for (size_t i = 0; i < q.size(); ++i) q[i] = f32_to_bf16(hash_uniform(kQ, i, 3.0F));

  DeviceBytes dk(pg.k.size() * 2), dv(pg.v.size() * 2), dtables(pg.tables.size() * 4);
  upload(dk, pg.k);
  upload(dv, pg.v);
  upload(dtables, pg.tables);
  size_t partial = 256;
  for (int rows = 1; rows <= 8; ++rows) partial = std::max(partial, sp::partial_bytes(g, rows));
  Device d(partial);
  upload(d.q, q);
  cudaStream_t stream = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  sp::KvSource paged;
  paged.k = dk.as<__nv_bfloat16>();
  paged.v = dv.as<__nv_bfloat16>();
  paged.block_tables = dtables.as<int32_t>();
  paged.logical_pages = kLogicalPages;
  paged.kv_heads = kKvHeads;
  auto attend_on = [&](const sp::KvSource &kv) -> Enqueue {
    return [&, kv](const fn::Batch &b, const fn::Selection &sel, cudaStream_t s) {
      SP_OK(sp::attend(g, kv, b, d.q.as<__nv_bfloat16>(), sel, d.out.as<__nv_bfloat16>(), d.partials.p, s));
    };
  };

  // Prefill-shaped: one lane, its own list per row.
  for (int first : {5000, 1900}) {
    Call c;
    c.slots = {0};
    c.positions = {first};
    c.tokens = kMaxRows;
    for (int r = 0; r < kMaxRows; ++r) c.lists.push_back(make_list(first + r, 0));
    const auto got = run(d, c, attend_on(paged), stream);
    check_call("prefill rows " + std::to_string(first) + "..", exact, q, c, got, 7);
  }

  // Decode-shaped: three lanes, one token each, split over 65 CTAs per (row, KV head).
  Call dec;
  dec.slots = {0, 1, 2};
  dec.positions = {5999, 2100, 1000};
  dec.tokens = 1;
  for (int l = 0; l < 3; ++l) dec.lists.push_back(make_list(dec.positions[l], static_cast<uint32_t>(l + 1)));
  const auto eager = run(d, dec, attend_on(paged), stream);
  check_call("decode 3 lanes, 65 splits", exact, q, dec, eager, 1);
  check(run(d, dec, attend_on(paged), stream, true) == eager, "decode: the graph replay differs from eager");

  // The by-index source: the same rows' listed K/V copied into [rows][width][kv_heads][256].
  {
    const size_t n = static_cast<size_t>(3) * kWidth * kKvHeads * kHd;
    std::vector<uint16_t> sk(n, 0), sv(n, 0);
    for (int r = 0; r < 3; ++r) {
      for (size_t i = 0; i < dec.lists[r].size(); ++i) {
        for (int h = 0; h < kKvHeads; ++h) {
          const size_t src = pg.row_at(dec.slots[r], dec.lists[r][i], h);
          const size_t dst = ((static_cast<size_t>(r) * kWidth + i) * kKvHeads + h) * kHd;
          std::copy(&pg.k[src], &pg.k[src] + kHd, &sk[dst]);
          std::copy(&pg.v[src], &pg.v[src] + kHd, &sv[dst]);
        }
      }
    }
    DeviceBytes scratch_k(n * 2), scratch_v(n * 2);
    upload(scratch_k, sk);
    upload(scratch_v, sv);
    sp::KvSource by_index;
    by_index.k = scratch_k.as<__nv_bfloat16>();
    by_index.v = scratch_v.as<__nv_bfloat16>();
    by_index.kv_heads = kKvHeads;
    by_index.mode = sp::KvSource::Mode::ByIndex;
    check(run(d, dec, attend_on(by_index), stream) == eager, "by-index source differs from the paged run");
  }

  // GitHub #831: a row's output does not depend on how many rows its call carries. Calls of 1 to 4 lanes
  // of 1 to 8 / lanes columns (a decode round's lanes, a verify round's columns), each lane's rows listing
  // the full 2051 or ending around the first, second and third 32-token tile of a split, every row against
  // its own one-row call, from the pages and by list index. On Qwen4-35B-A3B every call of up to 8 rows
  // splits a row's list as a one-row call does, so every row is its one-row call's bit for bit. Flash-Next
  // keeps the split that follows the call's rows until #826: its split counts are today's, and the same
  // check sees its rows move, which shows the check catches a split that follows the rows.
  {
#ifdef IGNIS_TEST_QWEN4_35B_A3B
    constexpr bool kRowsIndependent = true;
#else
    constexpr bool kRowsIndependent = false;
#endif
    const int32_t starts[4] = {5990, 28, 61, 93};  // lane l's first position: lists of 2051, 29.., 62.., 94..
    const int32_t lane_slots[4] = {0, 1, 2, 0};
    const size_t row_elems = static_cast<size_t>(kWidth) * kKvHeads * kHd;
    DeviceBytes index_k(8 * row_elems * 2), index_v(8 * row_elems * 2);
    // A call's listed K/V laid out by list index ([rows][width][kv_heads][256]), as the hq decode leaves them.
    auto by_index_of = [&](const Call &c) {
      std::vector<uint16_t> sk(c.lists.size() * row_elems, 0), sv(sk.size(), 0);
      for (size_t r = 0; r < c.lists.size(); ++r) {
        const int slot = c.slots[r / c.tokens];
        for (size_t i = 0; i < c.lists[r].size(); ++i) {
          for (int h = 0; h < kKvHeads; ++h) {
            const size_t src = pg.row_at(slot, c.lists[r][i], h);
            const size_t dst = r * row_elems + (i * kKvHeads + h) * kHd;
            std::copy(&pg.k[src], &pg.k[src] + kHd, &sk[dst]);
            std::copy(&pg.v[src], &pg.v[src] + kHd, &sv[dst]);
          }
        }
      }
      upload(index_k, sk);
      upload(index_v, sv);
      sp::KvSource kv;
      kv.k = index_k.as<__nv_bfloat16>();
      kv.v = index_v.as<__nv_bfloat16>();
      kv.kv_heads = kKvHeads;
      kv.mode = sp::KvSource::Mode::ByIndex;
      return kv;
    };
    const size_t row_out = static_cast<size_t>(kQHeads) * kHd;
    // A one-row call reads its row's q: the call's row r's.
    auto attend_from = [&](const sp::KvSource &kv, int q_row) -> Enqueue {
      return [&, kv, q_row](const fn::Batch &b, const fn::Selection &sel, cudaStream_t s) {
        SP_OK(sp::attend(g, kv, b, d.q.as<__nv_bfloat16>() + static_cast<size_t>(q_row) * row_out, sel,
                         d.out.as<__nv_bfloat16>(), d.partials.p, s));
      };
    };
    int rows_checked = 0, rows_moved = 0;
    for (int source = 0; source < 2; ++source) {
      for (int lanes = 1; lanes <= 4; ++lanes) {
        for (int tokens = 1; lanes * tokens <= 8; ++tokens) {
          Call c;
          c.tokens = tokens;
          for (int l = 0; l < lanes; ++l) {
            c.slots.push_back(lane_slots[l]);
            c.positions.push_back(starts[l]);
            for (int t = 0; t < tokens; ++t) c.lists.push_back(make_list(starts[l] + t, static_cast<uint32_t>(l + 1)));
          }
          const auto got = run(d, c, attend_from(source == 0 ? paged : by_index_of(c), 0), stream);
          for (int r = 0; r < lanes * tokens; ++r) {
            Call one;
            one.slots = {c.slots[r / tokens]};
            one.positions = {c.positions[r / tokens] + r % tokens};
            one.tokens = 1;
            one.lists = {c.lists[r]};
            const auto alone = run(d, one, attend_from(source == 0 ? paged : by_index_of(one), r), stream);
            const bool same = std::equal(alone.begin(), alone.end(), got.begin() + static_cast<size_t>(r) * row_out);
            ++rows_checked;
            rows_moved += same ? 0 : 1;
            if (kRowsIndependent) {
              check(same, std::string(source == 0 ? "paged" : "by-index") + " call of " + std::to_string(lanes) +
                              " lane(s) x " + std::to_string(tokens) + ": row " + std::to_string(r) + " (" +
                              std::to_string(c.lists[r].size()) + " listed) is not its one-row call's");
            }
          }
        }
      }
    }
    std::printf("  rows against their one-row calls: %d of %d rows moved (%s)\n", rows_moved, rows_checked,
                kRowsIndependent ? "none may" : "the split follows the rows until #826");
    if (kRowsIndependent) {
      for (int rows = 1; rows <= 8; ++rows) {
        check(sp::splits_for(g, rows) == sp::splits_for(g, 1),
              "a call of " + std::to_string(rows) + " rows splits a row's list unlike a one-row call");
      }
      // GitHub #838: a verify call past 8 rows, in launches of 8, splits every row as a one-row call.
      for (int rows = 9; rows <= 32; ++rows) {
        check(sp::splits_for(g, rows, fn::kVerifyLaunchRows) == sp::splits_for(g, 1),
              "a verify call of " + std::to_string(rows) + " rows in launches splits a row unlike a one-row call");
      }
      // GitHub #891: past them, a prefill call's rows one split each at any width, so a prompt row's bits
      // do not depend on its chunk's width.
      for (int rows = sp::kOneRowSplitRows + 1; rows <= 300; ++rows) {
        check(sp::splits_for(g, rows) == 1, "a prefill call of " + std::to_string(rows) + " rows splits a row's list");
      }
    } else {
      check(rows_moved > 0, "Flash-Next's split follows the rows until #826, and the check sees no row move");
      // Today's split counts on Flash-Next (512 CTAs over rows x 2 KV heads, at most 65 tiles; one past 127 rows).
      const int32_t want[9] = {0, 65, 65, 65, 64, 52, 43, 37, 32};
      for (int rows = 1; rows <= 8; ++rows) {
        check(sp::splits_for(g, rows) == want[rows], "Flash-Next's split at " + std::to_string(rows) + " rows moved");
      }
      check(sp::splits_for(g, 128) == 1 && sp::splits_for(g, 127) == 3, "Flash-Next's prefill split moved");
      for (int rows = 9; rows <= 32; ++rows) {
        check(sp::splits_for(g, rows, fn::kVerifyLaunchRows) == sp::splits_for(g, rows),
              "Flash-Next's verify split at " + std::to_string(rows) + " rows follows launches before #826");
      }
    }
  }

  // GitHub #837: a prefill call's rows walk their lists Staged and give the PerTile walk's bits: every source
  // a prefill reads (the pages on BF16 KV, by position on hq-e8-2b) and by list index, a call of one split a
  // row (300 rows) and one of several with the output gate in the combine (50 rows; 8 on Qwen4-35B-A3B,
  // which splits no wider call, GitHub #891), some rows' lists cut to
  // 0, 1, 31, 32, 33 and 100 tokens so that empty, single, exact and partial tiles run beside full lists.
  {
    fn::Batch prefill, decode, verify;
    prefill.lanes = 1;
    prefill.tokens = kMaxRows;
    decode.lanes = 3;
    decode.tokens = 1;
    const fn::VerifyRecords records{};
    verify.lanes = 1;
    verify.tokens = 9;
    verify.verify = &records;
    check(sp::walk_for(prefill) == sp::Walk::Staged, "a prefill call does not walk Staged");
    check(sp::walk_for(decode) == sp::Walk::PerTile, "a decode call does not walk PerTile");
    check(sp::walk_for(verify) == sp::Walk::PerTile, "a verify call does not walk PerTile");
    fn::Batch narrow = prefill;
    narrow.tokens = sp::kOneRowSplitRows;
    check(sp::walk_for(narrow) == sp::Walk::PerTile, "a prefill call of kOneRowSplitRows rows does not walk PerTile");

    const int first = 5000;
    // Slot 0's K/V by position, [kSeqTokens][kv_heads][256]: the hq route's prefill source.
    const size_t pos_elems = static_cast<size_t>(kSeqTokens) * kKvHeads * kHd;
    std::vector<uint16_t> bk(pos_elems), bv(pos_elems);
    for (int p = 0; p < kSeqTokens; ++p) {
      for (int h = 0; h < kKvHeads; ++h) {
        const size_t src = pg.row_at(0, p, h), dst = (static_cast<size_t>(p) * kKvHeads + h) * kHd;
        std::copy(&pg.k[src], &pg.k[src] + kHd, &bk[dst]);
        std::copy(&pg.v[src], &pg.v[src] + kHd, &bv[dst]);
      }
    }
    DeviceBytes pos_k(pos_elems * 2), pos_v(pos_elems * 2);
    upload(pos_k, bk);
    upload(pos_v, bv);
    sp::KvSource by_position;
    by_position.k = pos_k.as<__nv_bfloat16>();
    by_position.v = pos_v.as<__nv_bfloat16>();
    by_position.kv_heads = kKvHeads;
    by_position.mode = sp::KvSource::Mode::ByPosition;
    const size_t cut[6] = {0, 1, 31, 32, 33, 100};
    auto call_of = [&](int rows) {
      Call c;
      c.slots = {0};
      c.positions = {first};
      c.tokens = rows;
      for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> list = make_list(first + r, 3);
        if (r % 8 < 6) list.resize(std::min(list.size(), cut[r % 8]));
        c.lists.push_back(list);
      }
      return c;
    };
    // A call's listed K/V by list index, [rows][width][kv_heads][256].
    auto by_index_of = [&](const Call &c, DeviceBytes &k, DeviceBytes &v) {
      const size_t row_elems = static_cast<size_t>(kWidth) * kKvHeads * kHd;
      std::vector<uint16_t> sk(c.lists.size() * row_elems, 0), sv(sk.size(), 0);
      for (size_t r = 0; r < c.lists.size(); ++r) {
        for (size_t i = 0; i < c.lists[r].size(); ++i) {
          for (int h = 0; h < kKvHeads; ++h) {
            const size_t src = pg.row_at(0, c.lists[r][i], h);
            const size_t dst = r * row_elems + (i * kKvHeads + h) * kHd;
            std::copy(&pg.k[src], &pg.k[src] + kHd, &sk[dst]);
            std::copy(&pg.v[src], &pg.v[src] + kHd, &sv[dst]);
          }
        }
      }
      k = DeviceBytes(sk.size() * 2);
      v = DeviceBytes(sv.size() * 2);
      upload(k, sk);
      upload(v, sv);
      sp::KvSource kv;
      kv.k = k.as<__nv_bfloat16>();
      kv.v = v.as<__nv_bfloat16>();
      kv.kv_heads = kKvHeads;
      kv.mode = sp::KvSource::Mode::ByIndex;
      return kv;
    };
    std::vector<uint16_t> gate(static_cast<size_t>(kMaxRows) * kQHeads * 2 * kHd);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = f32_to_bf16(hash_uniform(kQ + 7, i, 4.0F));
#ifdef IGNIS_TEST_QWEN4_35B_A3B
    constexpr int kSplitRows = sp::kOneRowSplitRows;  // GitHub #891: no wider call splits
#else
    constexpr int kSplitRows = 50;
#endif
    DeviceBytes d_gate(gate.size() * 2), walk_partials(sp::partial_bytes(g, kSplitRows));
    upload(d_gate, gate);
    auto walk_on = [&](sp::Walk walk, const sp::KvSource &kv, bool gated) -> Enqueue {
      return [&, walk, kv, gated](const fn::Batch &b, const fn::Selection &sel, cudaStream_t s) {
        SP_OK(sp::attend_walk(walk, g, kv, b, d.q.as<__nv_bfloat16>(), sel, d.out.as<__nv_bfloat16>(),
                              walk_partials.p, s, gated ? d_gate.as<__nv_bfloat16>() : nullptr));
      };
    };
    int calls = 0;
    for (int rows : {kMaxRows, kSplitRows}) {
      const Call c = call_of(rows);
      const bool split = sp::splits_for(g, rows) > 1;
      check(split == (rows == kSplitRows), "the staged arm's narrow call does not split, or its 300-row call does");
      DeviceBytes ik, iv;
      const sp::KvSource index = rows == kSplitRows ? by_index_of(c, ik, iv) : sp::KvSource{};
      for (int source = 0; source < (rows == kSplitRows ? 3 : 2); ++source) {
        const sp::KvSource &kv = source == 0 ? paged : source == 1 ? by_position : index;
        const char *name = source == 0 ? "pages" : source == 1 ? "by position" : "by index";
        for (bool gated : {false, true}) {
          if (gated && !split) continue;
          const auto per_tile = run(d, c, walk_on(sp::Walk::PerTile, kv, gated), stream);
          const auto staged = run(d, c, walk_on(sp::Walk::Staged, kv, gated), stream);
          check(staged == per_tile, std::string("staged walk, ") + name + ", " + std::to_string(rows) + " rows" +
                                        (gated ? " gated" : "") + ": not the PerTile walk's bits");
          ++calls;
        }
      }
    }
    // (The prefill arm above holds the walk attend() picks for a prefill call, Staged, to fp64 attention.)
    std::printf("  staged walk: %d calls bit for bit the PerTile walk's\n", calls);
  }

  // Coded pages: every weight exactly 1 (q = 1, K = 0), or a needle.
  {
    std::vector<std::pair<int, int>> needles;
    for (int l = 0; l < 3; ++l) needles.emplace_back(dec.slots[l], dec.lists[l][dec.lists[l].size() / 2]);
    const Pages flat = make_coded_pages({}), pinned = make_coded_pages(needles);
    DeviceBytes fk(flat.k.size() * 2), fv(flat.v.size() * 2), nk(pinned.k.size() * 2);
    upload(fk, flat.k);
    upload(fv, flat.v);
    upload(nk, pinned.k);
    const std::vector<uint16_t> ones(q.size(), f32_to_bf16(1.0F));
    upload(d.q, ones);
    sp::KvSource coded = paged;
    coded.k = fk.as<__nv_bfloat16>();
    coded.v = fv.as<__nv_bfloat16>();

    Call pre;
    pre.slots = {0};
    pre.positions = {5000};
    pre.tokens = kMaxRows;
    for (int r = 0; r < kMaxRows; ++r) pre.lists.push_back(make_list(5000 + r, 0));
    const auto got_pre = run(d, pre, attend_on(coded), stream);
    int bad = 0;
    for (int r = 0; r < kMaxRows; ++r) bad += coded_mismatches(pre, got_pre, r);
    check(bad == 0, "coded prefill: " + std::to_string(bad) + " outputs off the exact histogram");
    const auto got_dec = run(d, dec, attend_on(coded), stream);
    bad = 0;
    for (int r = 0; r < 3; ++r) bad += coded_mismatches(dec, got_dec, r);
    check(bad == 0, "coded decode: " + std::to_string(bad) + " outputs off the exact histogram");

    // The mutation: lane 0's 101st listed token swapped for a visible position the list lacks.
    Call wrong = dec;
    const std::set<int32_t> listed(dec.lists[0].begin(), dec.lists[0].end());
    int32_t other = 0;
    while (listed.count(other) != 0 || code_of(other, 0) == code_of(dec.lists[0][100], 0)) ++other;
    wrong.lists[0][100] = other;
    const int caught = coded_mismatches(dec, run(d, wrong, attend_on(coded), stream), 0);
    std::printf("  coded: prefill and decode exact; one swapped row of %zu moves %d outputs past an ulp\n",
                dec.lists[0].size(), caught);
    check(caught > 0, "mutation arm: the coded check misses one wrong row");

    sp::KvSource needled = coded;
    needled.k = nk.as<__nv_bfloat16>();
    const auto got_needle = run(d, dec, attend_on(needled), stream);
    bool found = true;
    for (int r = 0; r < 3; ++r) {
      for (int h = 0; h < kQHeads; ++h) {
        const int code = code_of(needles[r].second, h / (kQHeads / kKvHeads));
        for (int dd = 0; dd < kHd; ++dd) {
          const double o = bf16_to_f32(got_needle[(static_cast<size_t>(r) * kQHeads + h) * kHd + dd]);
          found = found && std::fabs(o - (dd == code ? 1.0 : 0.0)) <= 1e-6;
        }
      }
    }
    check(found, "needle keys: an output is not its needle's V row");
    upload(d.q, q);
  }

#ifdef IGNIS_TEST_QWEN4_35B_A3B
  // GitHub #891's follow-up: a dense prompt call on PromptRows (qsa_sparse.h), attend_prompt's Dense form
  // against its PerRow form (#891's route), bit for bit: calls of 1, 7, 64, 257 and 2,048 rows, a first
  // chunk (position 0) and later ones whose rows read an earlier chunk's keys from the window and the far
  // rows (first 1,021, odd, so the call's first row pairs with the position before it; first 3 with
  // 2,048 rows, 2,051 visible). Every copy of a key -- its own row, its window row, its far row -- holds
  // its own values, so a row of the Dense form that reads another copy than the PerRow form moves.
  {
    constexpr int kPromptRows = 2048;
    const std::vector<std::pair<int, int>> calls = {{0, 1},    {0, 7},    {0, 64},    {0, 257},    {0, 2048},
                                                    {1021, 1}, {1021, 7}, {1021, 64}, {1021, 257}, {3, 2048}};
    const size_t row_elems = static_cast<size_t>(kKvHeads) * kHd;
    // The far and window rows of the widest call (2,051 visible, 2,048 rows): every call's fit.
    const size_t decoded = sp::prompt_hq_bytes(g, kPromptRows, kWidth) / 2;
    std::vector<uint16_t> rk(decoded), rv(decoded), ok(static_cast<size_t>(kPromptRows) * row_elems), ov(ok.size());
    std::vector<uint16_t> pq(static_cast<size_t>(kPromptRows) * kQHeads * kHd);
    for (size_t i = 0; i < rk.size(); ++i) {
      rk[i] = f32_to_bf16(hash_uniform(kK + 0x10, i, 1.0F));
      rv[i] = f32_to_bf16(hash_uniform(kV + 0x10, i, 1.0F));
    }
    for (size_t i = 0; i < ok.size(); ++i) {
      ok[i] = f32_to_bf16(hash_uniform(kK + 0x11, i, 1.0F));
      ov[i] = f32_to_bf16(hash_uniform(kV + 0x11, i, 1.0F));
    }
    for (size_t i = 0; i < pq.size(); ++i) pq[i] = f32_to_bf16(hash_uniform(kQ + 0x10, i, 3.0F));
    DeviceBytes d_rk(rk.size() * 2), d_rv(rv.size() * 2), d_ok(ok.size() * 2), d_ov(ov.size() * 2), d_pq(pq.size() * 2);
    DeviceBytes per_row_out(pq.size() * 2), dense_out(pq.size() * 2), d_slot(4), d_first(4);
    upload(d_rk, rk);
    upload(d_rv, rv);
    upload(d_ok, ok);
    upload(d_ov, ov);
    upload(d_pq, pq);
    upload(d_slot, std::vector<int32_t>{0});
    fn::Selection dense_selection;
    dense_selection.dense = true;
    int moved_calls = 0;
    for (const auto &[first, rows] : calls) {
      upload(d_first, std::vector<int32_t>{first});
      fn::Batch b;
      b.lanes = 1;
      b.tokens = rows;
      b.slots = d_slot.as<int32_t>();
      b.positions = d_first.as<int32_t>();
      b.max_visible = first + rows;
      sp::PromptRows pr;
      pr.k = d_rk.as<__nv_bfloat16>();
      pr.v = d_rv.as<__nv_bfloat16>();
      pr.own_k = d_ok.as<__nv_bfloat16>();
      pr.own_v = d_ov.as<__nv_bfloat16>();
      pr.positions = d_first.as<int32_t>();
      pr.window_row = std::max(b.max_visible - static_cast<int32_t>(ninfer::ops::kGqaHqRecentKeys), 0);
      const size_t out_bytes = static_cast<size_t>(rows) * kQHeads * kHd * 2;
      MOE_CUDA(cudaMemsetAsync(per_row_out.p, 0xFF, out_bytes, stream));
      MOE_CUDA(cudaMemsetAsync(dense_out.p, 0xFF, out_bytes, stream));
      SP_OK(sp::attend_prompt_form(sp::PromptForm::PerRow, g, pr, b, d_pq.as<__nv_bfloat16>(), dense_selection,
                                   per_row_out.as<__nv_bfloat16>(), stream));
      SP_OK(sp::attend_prompt_form(sp::PromptForm::Dense, g, pr, b, d_pq.as<__nv_bfloat16>(), dense_selection,
                                   dense_out.as<__nv_bfloat16>(), stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      const std::vector<uint16_t> want = download<uint16_t>(per_row_out.p, out_bytes / 2);
      const std::vector<uint16_t> got = download<uint16_t>(dense_out.p, out_bytes / 2);
      int moved = 0;
      for (int r = 0; r < rows; ++r) {
        const size_t at = static_cast<size_t>(r) * kQHeads * kHd;
        moved += !std::equal(want.begin() + at, want.begin() + at + kQHeads * kHd, got.begin() + at);
      }
      std::printf("  prompt, Dense form against PerRow: first %4d, %4d rows: %d rows moved\n", first, rows, moved);
      check(moved == 0, "prompt: the Dense form at first " + std::to_string(first) + ", " + std::to_string(rows) +
                            " rows, is not the PerRow form's bits");
      moved_calls += moved != 0;
    }
    std::printf("  prompt: %zu dense calls, %d of them off the PerRow form's bits\n", calls.size(), moved_calls);
    fn::Batch one;
    one.lanes = 1;
    one.tokens = 1;
    one.slots = d_slot.as<int32_t>();
    one.positions = d_first.as<int32_t>();
    one.max_visible = 1;
    fn::Selection listed{d.tokens.as<int32_t>(), d.counts.as<int32_t>()};
    sp::PromptRows pr;
    check(sp::attend_prompt_form(sp::PromptForm::Dense, g, pr, one, d_pq.as<__nv_bfloat16>(), listed,
                                 dense_out.as<__nv_bfloat16>(), stream) != nullptr,
          "the Dense prompt form must refuse a listed selection");
    check(sp::attend_prompt_form(sp::PromptForm::Union, g, pr, one, d_pq.as<__nv_bfloat16>(), dense_selection,
                                 dense_out.as<__nv_bfloat16>(), stream, 4) != nullptr,
          "the Union prompt form must refuse a dense selection");
    check(sp::attend_prompt_form(sp::PromptForm::Union, g, pr, one, d_pq.as<__nv_bfloat16>(), listed,
                                 dense_out.as<__nv_bfloat16>(), stream, 3) != nullptr,
          "the Union prompt form must refuse a group of 3 rows");
    check(sp::attend_prompt_form(sp::PromptForm::Rows, g, pr, one, d_pq.as<__nv_bfloat16>(), dense_selection,
                                 dense_out.as<__nv_bfloat16>(), stream, 8) != nullptr,
          "the Rows prompt form must refuse a dense selection");
    check(sp::attend_prompt_form(sp::PromptForm::Rows, g, pr, one, d_pq.as<__nv_bfloat16>(), listed,
                                 dense_out.as<__nv_bfloat16>(), stream, 3) != nullptr,
          "the Rows prompt form must refuse a group of 3 rows");
    // GitHub #926, #949: below compute capability 12.0 the Union and Rows forms are refused by name, the arm below
    // not run.
    if (!ignis::full_rate::f32_accumulate_here()) {
      for (const sp::PromptForm form : {sp::PromptForm::Union, sp::PromptForm::Rows}) {
        const char *why = sp::attend_prompt_form(form, g, pr, one, d_pq.as<__nv_bfloat16>(), listed,
                                                 dense_out.as<__nv_bfloat16>(), stream, 4);
        check(why != nullptr && std::string(why).find("compute capability 12.0") != std::string::npos,
              "below compute capability 12.0 the Union and Rows prompt forms are refused by name");
      }
    }
  }

  // GitHub #932, #949: a listed prompt call's Union form of 2 (#932's pair walk), 4 and 8 rows and its Rows form of
  // 2, 4 and 8 rows (qsa_sparse.h, PromptForm) against its PerRow form, past the dense threshold (first 5,000) and across it (first 2,000), each
  // key of three copies with values of its own: the far rows, the window rows, the call's own rows. The rows of an
  // aligned group of 8 share a fraction of their 512 blocks (all, about 90%, half, none; among them the blocks of
  // the keys its rows read from different copies, its first rows' and the keys kGqaHqRecentKeys before them, where
  // complete), some lists cut to 0, 1, 31, 33 or 100 tokens, so the unions' tiles start and end anywhere; a row
  // below 2,051 lists every key up to its own (the indexer's selection there). Calls: 300 rows from 5,000; 7 rows
  // from an odd first and from an even one; 1 row; 10 rows from 5,007 (at each end a group of every size with one
  // row in the call); the 300 rows cut at 5,064, a multiple of every group; 100 rows from 2,000 (rows below
  // union_first); 16 rows from 9,000 listing a few keys thousands of positions apart (the union's window of
  // 4,096 positions cuts a tile short).
  //   coded   every K row zero, every V row one-hot at a dimension coding its position, KV head and copy: every
  //           weight is exactly 1, so each output is exactly the histogram of what its row reads, and a wrong
  //           copy, a missing, an extra or another row's key moves it by 1/count; every form;
  //   values  counter-hash K/V/q, rows of every form (every third of the 300-row call) against fp64 attention
  //           over their own keys, within reference()'s bound; a row below union_first has the PerRow form's
  //           bits, and in the Union form a row alone in its pair or group in the call;
  //   cuts    the grouped forms' rows of the 300-row call have the same bits in the two calls cut at 5,064;
  //   parts   the Rows form of 8 with every unit whole (set_rows_tail_parts_cap(1)) has the bits of its call in
  //           the plan's parts (on the RTX 5090 every call here holds fewer units than SMs, so all split).
  if (ignis::full_rate::f32_accumulate_here()) {
    constexpr int kRecent = static_cast<int>(ninfer::ops::kGqaHqRecentKeys);
    constexpr int kShares[] = {512, 460, 256, 0};
    constexpr int kCuts[] = {0, 1, 31, 33, 100};
    struct Listed {
      const char *name;
      sp::PromptForm form;
      int group;           // the rows whose keys it gathers together
      int parts_cap = 0;   // the Rows form's parts at most (set_rows_tail_parts_cap)
    };
    const std::vector<Listed> forms = {{"Union of 2", sp::PromptForm::Union, 2},
                                       {"Union of 4", sp::PromptForm::Union, 4},
                                       {"Union of 8", sp::PromptForm::Union, 8},
                                       {"Rows of 2", sp::PromptForm::Rows, 2},
                                       {"Rows of 4", sp::PromptForm::Rows, 4},
                                       {"Rows of 8", sp::PromptForm::Rows, 8},
                                       {"Rows of 8, whole", sp::PromptForm::Rows, 8, 1}};
    constexpr size_t kRows8 = 5, kRows8Whole = 6;  // forms' indices: the parts against the whole units
    // The form a plan's group size names (attend_prompt): 2 the pair walk, 4 and 8 the Rows form.
    const auto planned_form = [](int rows) -> size_t { return rows == 2 ? 0 : rows == 4 ? 4 : 5; };
    const int union_first = sp::union_first(g);
    // The group a load takes on this card (its launch plan's, launch_plan.h sparse_union_rows): a prompt chunk's call
    // through attend_prompt with it must be that form's call, bit for bit.
    const int plan_rows = sp::union_rows_here();
    std::printf("  listed forms: this card's plan groups %d rows\n", plan_rows);
    check(plan_rows == 2 || plan_rows == 4 || plan_rows == 8,
          "listed forms: on compute capability 12 the card's plan groups 2, 4 or 8 rows, got " + std::to_string(plan_rows));
    int planned_moved = 0, parts_moved = 0;
    const std::vector<std::pair<int, int>> calls = {{5000, kMaxRows}, {5001, 7},  {5000, 7},   {5000, 1},  {5007, 10},
                                                    {5000, 64},       {5064, 236}, {2000, 100}, {9000, 16}};
    constexpr size_t kWhole = 0, kCutHead = 5, kCutTail = 6;  // the 300-row call and its two halves
    // The copy row x reads key pos from: 0 far, 1 window, 2 own.
    const auto copy_of = [&](int pos, int x) { return pos == x ? 2 : pos >= x - kRecent ? 1 : 0; };
    // A row's list: every key up to its own while it has at most 512 blocks; else 512 blocks, `share` of them
    // its group of 8's (q8 = x & ~7), the blocks of [q8, q8 + 8) and [q8 - kRecent, q8 + 8 - kRecent) among them
    // where complete, the rest its own; then its incomplete block's tokens.
    const auto make_group_list = [&](int x, int share) {
      const int q8 = x & ~7, blocks = (x + 1) / 4;
      std::vector<int32_t> list;
      if (x >= 9000 && x < 9016) {
        // A few keys thousands of positions apart, every one loaded in the merge's first read: its window of
        // 4,096 positions ends a tile short of 32 keys.
        for (const int b : {x & 7, 1100 + (x & 3), 2000})
          for (int t = 0; t < 4; ++t) list.push_back(4 * b + t);
        for (int t = blocks * 4; t <= x; ++t) list.push_back(t);
        return list;
      }
      if (blocks <= 512) {
        for (int t = 0; t <= x; ++t) list.push_back(t);
        return list;
      }
      std::set<int> picked;
      for (const int base : {q8, q8 - kRecent}) {
        for (int b = base / 4; b <= (base + 7) / 4; ++b) {
          if (b >= 0 && b < blocks) picked.insert(b);
        }
      }
      for (uint32_t i = 0; static_cast<int>(picked.size()) < share; ++i) {
        picked.insert(static_cast<int>(hash_u32(kPick + 0x949, static_cast<uint64_t>(q8) * 65536 + i) % blocks));
      }
      for (uint32_t i = 0; picked.size() < 512; ++i) {
        picked.insert(static_cast<int>(hash_u32(kPick + 0x94A, static_cast<uint64_t>(x) * 65536 + i) % blocks));
      }
      for (const int b : picked)
        for (int t = 0; t < 4; ++t) list.push_back(4 * b + t);
      for (int t = blocks * 4; t <= x; ++t) list.push_back(t);
      return list;
    };
    size_t rows_per_role = 0;
    for (const auto &[first, rows] : calls) {
      rows_per_role = std::max(rows_per_role, sp::prompt_hq_bytes(g, rows, first + rows) / 2 / (kKvHeads * kHd));
    }
    DeviceBytes d_far(rows_per_role * kKvHeads * kHd * 2), d_farv(d_far.bytes);
    DeviceBytes d_own(static_cast<size_t>(kMaxRows) * kKvHeads * kHd * 2), d_ownv(d_own.bytes);
    DeviceBytes d_pq(static_cast<size_t>(kMaxRows) * kQHeads * kHd * 2), d_first(4), d_slot(4);
    DeviceBytes d_tokens(static_cast<size_t>(kMaxRows) * kWidth * 4), d_counts(kMaxRows * 4);
    DeviceBytes per_row_out(d_pq.bytes), form_out(d_pq.bytes);
    upload(d_slot, std::vector<int32_t>{0});
    std::vector<int> alone(forms.size(), 0), below(forms.size(), 0);
    int coded_rows = 0;
    for (const bool coded : {true, false}) {
      // The q rows of position x, whatever the call: row r of a call from `first` is position first + r.
      const auto q_of = [&](int x, size_t i) {
        return coded ? uint16_t{0} : f32_to_bf16(hash_uniform(kQ + 0x20, static_cast<uint64_t>(x) * kQHeads * kHd + i, 3.0F));
      };
      // Each call's outputs of every form, for the cuts' check.
      std::vector<std::vector<std::vector<uint16_t>>> outputs(calls.size());
      for (size_t ci = 0; ci < calls.size(); ++ci) {
        const auto [first, rows] = calls[ci];
        const int end = first + rows, w = std::max(0, first - kRecent), window_row = std::max(0, end - kRecent);
        std::vector<uint16_t> pq(static_cast<size_t>(rows) * kQHeads * kHd);
        for (int r = 0; r < rows; ++r) {
          for (size_t i = 0; i < static_cast<size_t>(kQHeads) * kHd; ++i) {
            pq[static_cast<size_t>(r) * kQHeads * kHd + i] = q_of(first + r, i);
          }
        }
        upload(d_pq, pq);
        // Dimension d of copy c of key pos on KV head h, role 0 K or 1 V.
        const auto value = [&](int role, int c, int pos, int h, int d) -> float {
          if (coded) return role == 0 ? 0.0F : d == (pos * 7 + h * 3 + c * 101) % kHd ? 1.0F : 0.0F;
          const uint64_t i = ((static_cast<uint64_t>(pos) * 3 + c) * kKvHeads + h) * kHd + d;
          return hash_uniform(role == 0 ? kK + 0x20 : kV + 0x20, i, 1.0F);
        };
        std::vector<uint16_t> fk(rows_per_role * kKvHeads * kHd, 0), fv(fk.size(), 0);
        std::vector<uint16_t> ok(static_cast<size_t>(rows) * kKvHeads * kHd), ov(ok.size());
        for (int pos = 0; pos < end; ++pos) {
          for (int h = 0; h < kKvHeads; ++h) {
            for (int d = 0; d < kHd; ++d) {
              if (pos < end - kRecent) {
                const size_t at = (static_cast<size_t>(pos) * kKvHeads + h) * kHd + d;
                fk[at] = f32_to_bf16(value(0, 0, pos, h, d));
                fv[at] = f32_to_bf16(value(1, 0, pos, h, d));
              }
              if (pos >= w) {
                const size_t at = (static_cast<size_t>(window_row + pos - w) * kKvHeads + h) * kHd + d;
                fk[at] = f32_to_bf16(value(0, 1, pos, h, d));
                fv[at] = f32_to_bf16(value(1, 1, pos, h, d));
              }
              if (pos >= first) {
                const size_t at = (static_cast<size_t>(pos - first) * kKvHeads + h) * kHd + d;
                ok[at] = f32_to_bf16(value(0, 2, pos, h, d));
                ov[at] = f32_to_bf16(value(1, 2, pos, h, d));
              }
            }
          }
        }
        upload(d_far, fk);
        upload(d_farv, fv);
        upload(d_own, ok);
        upload(d_ownv, ov);
        upload(d_first, std::vector<int32_t>{first});
        std::vector<std::vector<int32_t>> lists(rows);
        std::vector<int32_t> tokens(static_cast<size_t>(rows) * kWidth, -1), counts(rows);
        for (int r = 0; r < rows; ++r) {
          const int x = first + r, pair = x >> 1;
          lists[r] = make_group_list(x, kShares[(x >> 3) % 4]);
          if (x >= union_first && pair % 7 == 3) lists[r].resize(std::min<size_t>(lists[r].size(), kCuts[(x / 7) % 5]));
          counts[r] = static_cast<int32_t>(lists[r].size());
          std::copy(lists[r].begin(), lists[r].end(), tokens.begin() + static_cast<size_t>(r) * kWidth);
        }
        upload(d_tokens, tokens);
        upload(d_counts, counts);
        fn::Batch b;
        b.lanes = 1;
        b.tokens = rows;
        b.slots = d_slot.as<int32_t>();
        b.positions = d_first.as<int32_t>();
        b.max_visible = end;
        sp::PromptRows pr;
        pr.k = d_far.as<__nv_bfloat16>();
        pr.v = d_farv.as<__nv_bfloat16>();
        pr.own_k = d_own.as<__nv_bfloat16>();
        pr.own_v = d_ownv.as<__nv_bfloat16>();
        pr.positions = d_first.as<int32_t>();
        pr.window_row = window_row;
        const fn::Selection listed{d_tokens.as<int32_t>(), d_counts.as<int32_t>()};
        const size_t out_bytes = static_cast<size_t>(rows) * kQHeads * kHd * 2;
        MOE_CUDA(cudaMemsetAsync(per_row_out.p, 0xFF, out_bytes, stream));
        SP_OK(sp::attend_prompt_form(sp::PromptForm::PerRow, g, pr, b, d_pq.as<__nv_bfloat16>(), listed,
                                     per_row_out.as<__nv_bfloat16>(), stream));
        MOE_CUDA(cudaStreamSynchronize(stream));
        const std::vector<uint16_t> per_row = download<uint16_t>(per_row_out.p, out_bytes / 2);
        std::vector<std::vector<uint16_t>> &got = outputs[ci];
        for (const Listed &f : forms) {
          MOE_CUDA(cudaMemsetAsync(form_out.p, 0xFF, out_bytes, stream));
          sp::set_rows_tail_parts_cap(f.parts_cap);
          SP_OK(sp::attend_prompt_form(f.form, g, pr, b, d_pq.as<__nv_bfloat16>(), listed,
                                       form_out.as<__nv_bfloat16>(), stream, f.group));
          sp::set_rows_tail_parts_cap(0);
          MOE_CUDA(cudaStreamSynchronize(stream));
          got.push_back(download<uint16_t>(form_out.p, out_bytes / 2));
        }
        {
          fn::Batch planned = b;
          planned.prompt_union_rows = plan_rows;
          MOE_CUDA(cudaMemsetAsync(form_out.p, 0xFF, out_bytes, stream));
          SP_OK(sp::attend_prompt(g, pr, planned, d_pq.as<__nv_bfloat16>(), listed, form_out.as<__nv_bfloat16>(), stream));
          MOE_CUDA(cudaStreamSynchronize(stream));
          const std::vector<uint16_t> served = download<uint16_t>(form_out.p, out_bytes / 2);
          planned_moved += served != got[planned_form(plan_rows)];
          parts_moved += got[kRows8] != got[kRows8Whole];
        }
        const std::string call = "first " + std::to_string(first) + ", " + std::to_string(rows) + " rows";
        int bad = 0, checked = 0;
        std::vector<int> moved(forms.size(), 0);
        std::vector<double> worst(forms.size() + 1, 0.0);
        for (int r = 0; r < rows; ++r) {
          const int x = first + r;
          const size_t at = static_cast<size_t>(r) * kQHeads * kHd;
          // Rows that keep the PerRow form's bits: below union_first; in the Union form, alone in their pair or
          // group in the call.
          for (size_t fi = 0; fi < forms.size(); ++fi) {
            const int n = forms[fi].group, g0 = x & ~(n - 1);
            bool lone = forms[fi].form == sp::PromptForm::Union;
            for (int y = g0; y < g0 + n; ++y) lone = lone && (y == x || y < first || y >= end);
            const bool low = x < union_first;
            if ((lone && !low) || low) {
              moved[fi] += !std::equal(per_row.begin() + at, per_row.begin() + at + kQHeads * kHd, got[fi].begin() + at);
              if (!coded) (low ? below : alone)[fi] += 1;
            }
          }
          if (coded) {
            // The histogram of the dimensions coding what row x reads, over its count (coded_mismatches' rule).
            for (int h = 0; h < kQHeads; ++h) {
              const int kvh = h / (kQHeads / kKvHeads);
              std::vector<double> want(kHd, 0.0);
              for (const int32_t pos : lists[r]) want[(pos * 7 + kvh * 3 + copy_of(pos, x) * 101) % kHd] += 1.0;
              for (int d = 0; d < kHd; ++d) {
                const double wd = lists[r].empty() ? 0.0 : want[d] / static_cast<double>(lists[r].size());
                const double ulp = wd == 0.0 ? 0.0 : std::ldexp(1.0, std::ilogb(wd) - 7);
                const size_t i = at + static_cast<size_t>(h) * kHd + d;
                bad += !(std::fabs(bf16_to_f32(per_row[i]) - wd) <= ulp);
                for (const std::vector<uint16_t> &f : got) bad += !(std::fabs(bf16_to_f32(f[i]) - wd) <= ulp);
              }
            }
            ++coded_rows;
            continue;
          }
          if (rows > 8 && r % 3 != 0) continue;
          const RowFn reads = [&](int role, int, int pos, int h, double *out) {
            for (int d = 0; d < kHd; ++d) out[d] = bf16_to_f32(f32_to_bf16(value(role, copy_of(pos, x), pos, h, d)));
          };
          const Reference ref = reference(reads, pq, r, 0, lists[r]);
          for (size_t fi = 0; fi <= forms.size(); ++fi) {
            const std::vector<uint16_t> &o = fi == 0 ? per_row : got[fi - 1];
            for (size_t i = 0; i < ref.out.size(); ++i) {
              const double err = std::fabs(bf16_to_f32(o[at + i]) - ref.out[i]);
              worst[fi] = std::max(worst[fi], err / ref.bound[i]);
              bad += !(err <= ref.bound[i]);
            }
          }
          ++checked;
        }
        if (coded) {
          std::printf("  listed forms, coded, %s: %d outputs off the exact histogram\n", call.c_str(), bad);
        } else {
          std::printf("  listed forms, values, %s: %d rows, worst error of the bound: PerRow %.3f", call.c_str(),
                      checked, worst[0]);
          for (size_t fi = 0; fi < forms.size(); ++fi) std::printf(", %s %.3f", forms[fi].name, worst[fi + 1]);
          std::printf("\n");
        }
        check(bad == 0, std::string("listed forms, ") + (coded ? "coded" : "values") + ", " + call + ": " +
                            std::to_string(bad) + " outputs off");
        for (size_t fi = 0; fi < forms.size(); ++fi) {
          check(moved[fi] == 0, std::string("listed forms, ") + forms[fi].name + ", " + call +
                                    ": a row alone in its group, or below union_first, moved from the PerRow form's bits");
        }
      }
      // The cuts: the 300-row call's rows against the same rows of its two halves, cut at 5,064.
      for (size_t fi = 0; fi < forms.size(); ++fi) {
        const size_t row = static_cast<size_t>(kQHeads) * kHd;
        const std::vector<uint16_t> &whole = outputs[kWhole][fi];
        const int head = calls[kCutHead].second;
        int cut_moved = 0;
        for (int r = 0; r < kMaxRows; ++r) {
          const std::vector<uint16_t> &part = r < head ? outputs[kCutHead][fi] : outputs[kCutTail][fi];
          const size_t at = static_cast<size_t>(r < head ? r : r - head) * row;
          cut_moved += !std::equal(whole.begin() + r * row, whole.begin() + (r + 1) * row, part.begin() + at);
        }
        std::printf("  listed forms, %s, %s: the 300-row call cut at 5,064, %d rows moved\n", forms[fi].name,
                    coded ? "coded" : "values", cut_moved);
        check(cut_moved == 0, std::string("listed forms, ") + forms[fi].name +
                                  ": a call cut at a multiple of its group moved its rows' bits");
      }
    }
    for (size_t fi = 0; fi < forms.size(); ++fi) {
      std::printf("  listed forms, %s: %d rows alone in their group, %d rows below union_first, the PerRow form's bits\n",
                  forms[fi].name, alone[fi], below[fi]);
      check(forms[fi].form != sp::PromptForm::Union || alone[fi] > 0,
            std::string("listed forms, ") + forms[fi].name + ": no call holds a row alone in its group");
      check(below[fi] > 0, std::string("listed forms, ") + forms[fi].name + ": no call holds a row below union_first");
    }
    std::printf("  listed forms: %d coded rows exact on every form; attend_prompt at the card's %d rows, %d calls off "
                "that form's bits; the Rows form of 8 in parts, %d calls off its whole units' bits\n",
                coded_rows, plan_rows, planned_moved, parts_moved);
    check(planned_moved == 0, "listed forms: attend_prompt at the card's plan is not its form's call of its size");
    check(parts_moved == 0, "listed forms: the Rows form's units in parts moved from its whole units' bits");
  }
#endif

  // Refusals.
  {
    fn::Selection dense;
    dense.dense = true;
    fn::Batch b;
    b.lanes = 1;
    b.tokens = 1;
    check(sp::attend(g, paged, b, d.q.as<__nv_bfloat16>(), dense, d.out.as<__nv_bfloat16>(), nullptr, stream) != nullptr,
          "a dense selection must be refused");
    fn::Geometry wrong = g;
    wrong.q_heads = 32;
    check(sp::check_geometry(wrong) != nullptr, "a GQA group other than 12 or 8 must be refused");
  }

  MOE_CUDA(cudaStreamDestroy(stream));
  if (g_failed != 0) {
    std::fprintf(stderr, "test_flash_next_sparse_attention: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_flash_next_sparse_attention: OK\n");
  return 0;
}
