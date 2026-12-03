// GitHub #687, #688 (spec #684): which batch rounds run their attention in chunks of the small-T tile,
// and on which route (kernel/src/extended_attention.h), from tables -- OURS, host-only.
//
// The batch body (kernel/src/gqa_layer.cu `run_gqa_layer_batch`) hands every round's attention to
// the vendored wrapper, `ninfer::ops::gqa_attention`, or, over hq-e8-2b on an RTX 50 or RTX PRO card,
// to ignis's route in one pass, with one exception the extended round shape brought: its 9..16
// columns a lane run the one chunk loop, on ignis's route or on the vendored chunks. Three tables:
//
//   1. A load at seven drafts or fewer is main's. No round of such a load is at an extended shape,
//      and none takes the chunk loop, whatever its lanes, columns or cache format: the small-T tile
//      is 8 columns under hq-e8-2b and 6 under BF16, so a one-lane verify round of 7 or 8 columns
//      over BF16 is past the tile and still the wrapper's (its prompt route, which this test
//      names). A round that took the chunk loop there would run other kernels than main's on the
//      format every correctness oracle loads. A base round of a load of two shapes is the same
//      round.
//   2. The extended round. Over hq-e8-2b and BF16, at 1..4 lanes, its 9..16 columns run in chunks:
//      the loop stands in for the wrapper's own chunked small-T route at two lanes or more, and for
//      its prompt route at one lane, whose workspace a decode load does not reserve.
//   3. The route of its chunks: ignis's exactly where the load takes ignis's route for its base
//      rounds, the route serves the call (the 27B's 24 heads over hq-e8-2b, past one tile and
//      within two) and IGNIS_EXTENDED_ATTENTION does not name `vendored`; the vendored chunks in
//      every other case. GitHub #778: on ignis's route, both chunks in one pass exactly where the
//      one pass may run (IGNIS_EXTENDED_ONE_PASS not `0`, its kernels here, the call one it
//      serves), whatever the vendored chunks' cases say; the switch's spellings, read from the
//      process environment, `1` the unset default, and a bad value refused by name.
//   4. GitHub #778: the attention workspace a load reserves for its extended rounds covers every
//      such round's own: uniform at 1..4 lanes on each route, and each mixed round's two groups
//      side by side; and a one-pass call's workspace holds both chunks' partials at once.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE -- but nothing here needs a GPU.

#include "extended_attention.h"
#include "hq_decode_attention.h"
#include "ignis_model.h"

#include "core/dtype.h"
#include "ninfer/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using ignis::RouteSwitch;
using ignis::extended_attention::in_chunks;
using ignis::extended_attention::Route;
using ignis::extended_attention::route_of;
using ninfer::DType;
using ninfer::ops::detail::GqaAttentionRoute;

int g_failed = 0;

void check(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_failed;
}

constexpr std::int32_t kQHeads = 24;
// The widest round of the base shape, the widest of an extended one, and the lanes a round has at
// most at each.
constexpr std::int32_t kBaseColumns = IGNIS_BASE_SHAPE_DRAFT_TOKENS + 1;
constexpr std::int32_t kExtendedColumns = IGNIS_DFLASH2_MAX_DRAFT_TOKENS + 1;
constexpr std::int32_t kMostLanes = 8;
constexpr std::int32_t kExtendedLanes = IGNIS_EXTENDED_SHAPE_MAX_LANES;
// An envelope as a round declares it: the load's context.
constexpr ninfer::ops::GqaExecutionEnvelope kEnvelope{1, 262144};

const char *name_of(DType dtype) { return dtype == DType::U8 ? "hq-e8-2b" : "BF16"; }

GqaAttentionRoute wrapper_route(std::int32_t columns, std::int32_t lanes, DType dtype) {
  return ninfer::ops::detail::gqa_attention_resolve_route(kQHeads, columns, lanes, dtype, kEnvelope);
}

// Table 1: no round of a load at seven drafts or fewer, and no base round, takes the chunk loop.
void check_the_base_shape_is_main() {
  check(kBaseColumns == 8 && kExtendedColumns == 16 && kExtendedLanes == 4,
        "the base shape is 8 columns a lane, an extended one at most 16 at 4 lanes");
  for (const DType dtype : {DType::U8, DType::BF16}) {
    const std::int32_t tile = ninfer::ops::detail::gqa_small_t_chunk_tokens(dtype);
    check(tile == (dtype == DType::U8 ? 8 : 6), std::string(name_of(dtype)) + ": the small-T tile is " +
                                                    std::to_string(tile) + " columns");
    for (std::int32_t columns = 1; columns <= kBaseColumns; ++columns) {
      check(!in_chunks(/*extended_round=*/false, columns, tile),
            std::string(name_of(dtype)) + ", " + std::to_string(columns) +
                " columns a lane: a round of a load at seven drafts or fewer takes no chunk loop");
    }
  }
  // What main runs where BF16's tile ends: one lane of 7 and of 8 columns is the wrapper's prompt
  // route, two lanes or more its chunked small-T; over hq-e8-2b one lane is one small-T tile.
  for (const std::int32_t columns : {7, 8}) {
    check(wrapper_route(columns, 1, DType::BF16) == GqaAttentionRoute::Prompt,
          "BF16, one lane of " + std::to_string(columns) + " columns: the wrapper's prompt route");
    for (std::int32_t lanes = 2; lanes <= kMostLanes; ++lanes) {
      check(wrapper_route(columns, lanes, DType::BF16) == GqaAttentionRoute::ChunkedSmallT,
            "BF16, " + std::to_string(lanes) + " lanes of " + std::to_string(columns) +
                " columns: the wrapper's chunked small-T route");
    }
    check(wrapper_route(columns, 1, DType::U8) == GqaAttentionRoute::SmallT,
          "hq-e8-2b, one lane of " + std::to_string(columns) + " columns: one small-T tile");
  }
}

// Table 2: the extended round, at every lane count it runs.
void check_the_extended_round() {
  for (const DType dtype : {DType::U8, DType::BF16}) {
    const std::int32_t tile = ninfer::ops::detail::gqa_small_t_chunk_tokens(dtype);
    for (std::int32_t columns = kBaseColumns + 1; columns <= kExtendedColumns; ++columns) {
      const std::string at = std::string(name_of(dtype)) + ", " + std::to_string(columns) + " columns a lane";
      check(in_chunks(/*extended_round=*/true, columns, tile), at + ": an extended round runs in chunks of the tile");
      // What the loop stands in for.
      check(wrapper_route(columns, 1, dtype) == GqaAttentionRoute::Prompt,
            at + ": the wrapper would send one lane to its prompt route");
      for (std::int32_t lanes = 2; lanes <= kExtendedLanes; ++lanes) {
        check(wrapper_route(columns, lanes, dtype) == GqaAttentionRoute::ChunkedSmallT,
              at + ", " + std::to_string(lanes) + " lanes: the wrapper would chunk by the tile itself");
      }
    }
  }
}

// Table 3: the route of the chunks.
void check_the_route() {
  // The calls ignis's route serves in chunks: 24 heads over hq-e8-2b, a second chunk of 1..8 columns.
  for (std::int32_t columns = 1; columns <= kExtendedColumns + 1; ++columns) {
    const bool extended = columns > kBaseColumns && columns <= kExtendedColumns;
    check(ignis::hq_decode_attention::serves_chunked(kQHeads, columns, DType::U8) == extended,
          "hq-e8-2b, " + std::to_string(columns) + " columns a lane: the route serves it in chunks " +
              (extended ? "(a second chunk of " + std::to_string(columns - kBaseColumns) + ")" : "never"));
    check(!ignis::hq_decode_attention::serves_chunked(kQHeads, columns, DType::BF16),
          "BF16, " + std::to_string(columns) + " columns a lane: never on the route");
    check(!ignis::hq_decode_attention::serves_chunked(16, columns, DType::U8),
          "16 query heads, " + std::to_string(columns) + " columns a lane: never on the route");
  }
  // load takes ours | the switch | the route serves the call | the one pass may run -> the call's route.
  struct Row {
    bool load_ours;
    RouteSwitch named;
    bool serves;
    bool one_pass;
    Route want;
    const char *what;
  };
  const Row rows[] = {
      {true, RouteSwitch::Unset, true, false, Route::kOurs, "the load's route ours, the switch unset"},
      {true, RouteSwitch::Ours, true, false, Route::kOurs, "the load's route ours, `ours`"},
      {true, RouteSwitch::Vendored, true, false, Route::kVendored, "the load's route ours, `vendored`"},
      {true, RouteSwitch::Unset, false, false, Route::kVendored, "the load's route ours, a call it does not serve"},
      {false, RouteSwitch::Unset, true, false, Route::kVendored, "the load's route vendored (another card, a BF16 load)"},
      {false, RouteSwitch::Ours, true, false, Route::kVendored, "the load's route vendored, `ours`"},
      {false, RouteSwitch::Vendored, false, false, Route::kVendored, "the load's route vendored, `vendored`"},
      {true, RouteSwitch::Unset, true, true, Route::kOursOnePass, "the load's route ours, the one pass here"},
      {true, RouteSwitch::Ours, true, true, Route::kOursOnePass, "the load's route ours, `ours`, the one pass here"},
      {true, RouteSwitch::Vendored, true, true, Route::kVendored, "`vendored`, the one pass here"},
      {true, RouteSwitch::Unset, false, true, Route::kVendored, "a call the route does not serve, the one pass here"},
      {false, RouteSwitch::Unset, true, true, Route::kVendored, "the load's route vendored, the one pass here"},
  };
  const auto name = [](Route route) {
    return route == Route::kOursOnePass ? "ignis's route in one pass"
           : route == Route::kOurs      ? "ignis's route, one chunk at a time"
                                        : "the vendored chunks";
  };
  for (const Row &row : rows) {
    check(route_of(row.load_ours, row.named, row.serves, row.one_pass) == row.want,
          std::string(row.what) + ": the call on " + name(row.want));
  }
}

// Sets (or, with null, removes) a variable in the operating system's environment, as a host
// process's own runtime does (Rust's std::env::set_var).
void set_environment(const char *name, const char *value) {
#ifdef _WIN32
  SetEnvironmentVariableA(name, value);
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

// GitHub #778: IGNIS_EXTENDED_ONE_PASS, `1` unset or empty, `1` and `0` by name, any other value
// refused naming the variable.
void check_the_one_pass_switch() {
  constexpr const char *kName = "IGNIS_EXTENDED_ONE_PASS";
  using ignis::extended_attention::read_one_pass_switch;
  set_environment(kName, nullptr);
  check(read_one_pass_switch(), "IGNIS_EXTENDED_ONE_PASS unset: the one pass");
  set_environment(kName, "");
  check(read_one_pass_switch(), "IGNIS_EXTENDED_ONE_PASS empty: the one pass");
  set_environment(kName, "1");
  check(read_one_pass_switch(), "IGNIS_EXTENDED_ONE_PASS=1: the one pass");
  set_environment(kName, "0");
  check(!read_one_pass_switch(), "IGNIS_EXTENDED_ONE_PASS=0: the chunk loop");
  for (const char *bad : {"on", "true", "2", "ours"}) {
    set_environment(kName, bad);
    bool refused = false;
    try {
      (void)read_one_pass_switch();
    } catch (const std::invalid_argument &e) {
      refused = std::string(e.what()).find(kName) != std::string::npos;
    }
    check(refused, std::string("IGNIS_EXTENDED_ONE_PASS=") + bad + ": refused, naming the variable");
  }
  set_environment(kName, nullptr);
}

// GitHub #778: the reservation against every extended round's own workspace, at the 27B's envelope
// of a 262,144-token pool and of the rtx5090 profile's 1,048,576, the most visible keys the attention
// serves (hq-e8-2b alone there), over hq-e8-2b and BF16; and at that envelope the one pass serves every
// extended width, both chunks on one split capacity.
void check_the_reservation() {
  using ignis::extended_attention::reserved_bytes;
  using ignis::extended_attention::workspace_bytes;
  constexpr std::int32_t kExtendedLanes = 4;
  for (std::int32_t width = kBaseColumns + 1; width <= kExtendedColumns; ++width) {
    const ninfer::ops::GqaExecutionEnvelope limit{1, ninfer::ops::kGqaAttentionMaximumVisibleKeys};
    check(ignis::hq_decode_attention::serves_one_pass(kQHeads, width, DType::U8, limit),
          "hq-e8-2b, " + std::to_string(width) + " columns, 1,048,576 keys: the one pass serves the call");
  }
  for (const std::uint32_t context : {262144u, ninfer::ops::kGqaAttentionMaximumVisibleKeys}) {
    const ninfer::ops::GqaExecutionEnvelope envelope{1, context};
    for (const DType dtype : {DType::U8, DType::BF16}) {
      if (context > ninfer::ops::kGqaAttentionMaximumLinearVisibleKeys && dtype == DType::BF16) {
        continue;  // past a BF16 pool's envelope
      }
      for (std::int32_t width = kBaseColumns + 1; width <= kExtendedColumns; ++width) {
        const bool hq = dtype == DType::U8;
        for (std::int32_t lanes = 1; lanes <= kMostLanes; ++lanes) {
          const std::int32_t extended = std::min(lanes, kExtendedLanes);
          const std::size_t reserved = reserved_bytes(dtype, envelope, extended, lanes, width, true);
          const std::string at = std::string(hq ? "hq-e8-2b" : "BF16") + ", " + std::to_string(context) +
                                 " keys, " + std::to_string(width) + " columns, " + std::to_string(lanes) +
                                 " lanes: ";
          for (std::int32_t e = 1; e <= extended; ++e) {
            for (const Route route : {Route::kVendored, Route::kOurs, Route::kOursOnePass}) {
              if (route == Route::kOursOnePass && !hq) {
                continue;
              }
              check(workspace_bytes(route, dtype, envelope, e, width) <= reserved,
                    at + "the reservation holds a uniform round of " + std::to_string(e) + " on its route");
            }
          }
          for (const auto &mix : ignis::round_layout::kMixTable) {
            const auto w = static_cast<std::int32_t>(mix[0]);
            const auto n = static_cast<std::int32_t>(mix[1]);
            if (w > extended || w + n > lanes) {
              continue;
            }
            const auto span = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
            const std::size_t base = ninfer::ops::gqa_attention_workspace_capacity_bytes(kQHeads, dtype, envelope, n,
                                                                                         kBaseColumns, kBaseColumns);
            check(span(workspace_bytes(hq ? Route::kOursOnePass : Route::kVendored, dtype, envelope, w, width)) +
                          span(base) <=
                      reserved,
                  at + "the reservation holds the mix of " + std::to_string(w) + " extended and " +
                      std::to_string(n) + " base lanes");
          }
        }
        if (hq) {
          // Both chunks' partials at once, past one chunk's, at every lane count.
          for (std::int32_t lanes = 1; lanes <= kExtendedLanes; ++lanes) {
            const std::size_t loop = workspace_bytes(Route::kOurs, dtype, envelope, lanes, width);
            const std::size_t one = workspace_bytes(Route::kOursOnePass, dtype, envelope, lanes, width);
            check(one > loop, "hq-e8-2b, " + std::to_string(width) + " columns, " + std::to_string(lanes) +
                                  " lanes: the one pass holds more than one chunk's partials");
          }
        }
      }
    }
  }
  // The bytes, for the record: one pass against the chunk loop at the rtx5090 profile's context.
  const ninfer::ops::GqaExecutionEnvelope envelope{1, ninfer::ops::kGqaAttentionMaximumVisibleKeys};
  for (std::int32_t lanes = 1; lanes <= kExtendedLanes; ++lanes) {
    const std::size_t loop = workspace_bytes(Route::kOurs, DType::U8, envelope, lanes, kExtendedColumns);
    const std::size_t one = workspace_bytes(Route::kOursOnePass, DType::U8, envelope, lanes, kExtendedColumns);
    std::printf("     %d lane(s), 16 columns, 1,048,576 keys: the chunk loop %zu bytes, the one pass %zu (+%zu); "
                "reserved at %d extended of %d lanes: %zu\n",
                lanes, loop, one, one - loop, lanes, lanes,
                reserved_bytes(DType::U8, envelope, lanes, lanes, kExtendedColumns, true));
  }
}

} // namespace

int main() {
  check_the_base_shape_is_main();
  check_the_extended_round();
  check_the_route();
  check_the_one_pass_switch();
  check_the_reservation();
  if (g_failed != 0) {
    std::fprintf(stderr, "one_lane_chunks: %d check(s) failed\n", g_failed);
    return EXIT_FAILURE;
  }
  std::printf("one_lane_chunks: all checks passed\n");
  return 0;
}
