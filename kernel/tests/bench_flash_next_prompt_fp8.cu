// GitHub #941, #957 and #960 (spec #937, #954): the timed sessions and profiler runs of a Qwen4-35B-A3B
// prompt chunk's products on FP8 activations -- OURS. A tool and NOT a CTest: timing wants the card to
// itself (moved out of test_flash_next_prompt_fp8.cu by the review of spec #954, the code as it was).
//
//               IGNIS_DENSE_FP8_TIMING=1, alone: the timed session (dense_timing; `chunk`, its CHUNK rows
//               alone; `power`, long arms for the clock and power each runs at, dense_power; round 3: the
//               ceilings on the ring filled once and the pick's walk, the loaders' extra instructions);
//               IGNIS_DENSE_FP8_PROFILE=1, alone: each of their kernels once at 2,048 and 4,096
//               rows, for a profiler (round 2: the persistent form's ceilings among them). With IGNIS_SHARED_FP8_TIMING or _PROFILE beside it, the shared
//               expert's runs after it in the same invocation.
//   timing      IGNIS_SHARED_FP8_TIMING=1, alone: the BF16 shared expert, the oracle and the route, each
//               quantizer and each product on every tile, and the four steps composed on the picked or
//               round 1's tiles, as programmatic dependent launches or not, at 16 to 8,192 rows (CUDA
//               graphs).
//               IGNIS_SHARED_FP8_PROFILE=1, alone: each of those kernels once at 2,048 and 8,192 rows,
//               for a profiler.
//               IGNIS_PRODUCER_CODES_TIMING=1, alone: the timed session (producer_timing);
//               IGNIS_PRODUCER_CODES_PROFILE=1, alone: each producer and its pass once, for a profiler.
//
// sm_120a only (the W8A8 GEMM's image).

#include "prompt_fp8_common.cuh"

namespace {


// The time of one call of `run` (one layer's), 20 calls captured into one graph so that the host's
// launch cost (which a chunk's call hides behind the GPU's work) is not what is timed.
template <class F> double graph_ms(cudaStream_t stream, cudaEvent_t t0, cudaEvent_t t1, F run) {
  constexpr int kCalls = 20, kLaunches = 10;
  cudaGraph_t graph = nullptr;
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  int32_t rc = 0;
  for (int i = 0; i < kCalls; ++i) rc |= run();
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  check(rc == 0, "timing: the arm captures");
  cudaGraphExec_t exec = nullptr;
  cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  for (int i = 0; i < 3; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
  cuda_ok(cudaStreamSynchronize(stream), "sync");
  cuda_ok(cudaEventRecord(t0, stream), "event");
  for (int i = 0; i < kLaunches; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
  cuda_ok(cudaEventRecord(t1, stream), "event");
  cuda_ok(cudaEventSynchronize(t1), "sync");
  float elapsed = 0;
  cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  return elapsed / (kCalls * kLaunches);
}

// Round 1's tile: the rule's pick with round 2's 128-byte stages folded back to 128 x 128.
uint32_t round1_tile(uint32_t picked) {
  return picked == IGNIS_IMAGE_TILE_128X128_K128 || picked == IGNIS_IMAGE_TILE_128X112_K128 ? IGNIS_IMAGE_TILE_128X128
                                                                                               : picked;
}

// IGNIS_SHARED_FP8_TIMING=1: per call (one layer's), in ms: the BF16 shared expert, the oracle and
// the route; each quantizer and each product on every tile alone (an ordinary launch); and the four
// steps composed on the picked or round 1's tiles, as dependent launches or not.
void shared_timing(const SharedFixture &f) {
  const ignis_moe_geometry moe = IGNIS_MOE_QWEN4_35B_A3B;
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  const uint32_t sms = device_sms();
  std::printf("shared expert, one layer's call (ms) on %u SMs\n", sms);
  for (int32_t tokens : {16, 128, 512, 1024, 2048, 4096, 8192}) {
    const auto t = static_cast<uint32_t>(tokens);
    const auto x = activations(tokens, kSharedHidden, 0x9412U);
    Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
        ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4), ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
    OracleWorkspace ow(tokens);
    upload(dx, x);
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    auto *shared = static_cast<float *>(ds.p);
    auto *xs = static_cast<float *>(ow.x_scales.p);
    auto *hs = static_cast<float *>(ow.h_scales.p);
    check(oracle_shared(f, dx.p, tokens, ow, dh.p, shared, stream) == 0, "timing: the oracle runs");
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    const double bf16 = graph_ms(stream, t0, t1, [&] {
      return ignis_moe_shared_expert(&moe, f.gate.p, f.up.p, f.down.p, dx.p, t, dh.p, shared, stream);
    });
    const double oracle = graph_ms(stream, t0, t1, [&] { return oracle_shared(f, dx.p, tokens, ow, dh.p, shared, stream); });
    const double route = graph_ms(stream, t0, t1, [&] {
      return fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p, dh.p,
                                      shared, stream);
    });
    const uint32_t pick_gu = ignis_image_gemm_pick_tile(sms, t, 2 * kSharedInter);
    const uint32_t pick_down = ignis_image_gemm_pick_tile(sms, t, kSharedHidden);
    std::printf("  TIMING %5d  bf16 %.4f  oracle %.4f  route %.4f  (x40 layers: %.3f %.3f %.3f)  tiles %s %s\n", tokens,
                bf16, oracle, route, bf16 * 40, oracle * 40, route * 40, tile_name(pick_gu), tile_name(pick_down));
    const double xq = graph_ms(stream, t0, t1, [&] {
      return ignis_image_quantize_tokens(dx.p, t, kSharedHidden, ow.x_codes.p, xs, stream);
    });
    const double xr = graph_ms(stream, t0, t1, [&] { return fn::fn_quantize_rows(dx.p, t, kSharedHidden, ow.x_codes.p, xs, stream); });
    const double hq = graph_ms(stream, t0, t1, [&] {
      return ignis_image_quantize_tokens(dh.p, t, kSharedInter, ow.h_codes.p, hs, stream);
    });
    const double hr = graph_ms(stream, t0, t1, [&] { return fn::fn_quantize_rows(dh.p, t, kSharedInter, ow.h_codes.p, hs, stream); });
    std::printf("  QUANT %5d  x: tokens %.4f rows %.4f  h: tokens %.4f rows %.4f\n", tokens, xq, xr, hq, hr);
    std::printf("  TILES %5d  gate+up swiglu / down:", tokens);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      const double gu = persistent_tile(tile) ? 0.0 : graph_ms(stream, t0, t1, [&] {
        return ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, ow.x_codes.p, xs, t, dh.p,
                                            tile, 0, stream);
      });
      const double down = graph_ms(stream, t0, t1, [&] {
        return ignis_image_gemm_w8a8_tiled(f.down.p, kSharedHidden, kSharedInter, ow.h_codes.p, hs, t, shared, tile, 0,
                                           stream);
      });
      std::printf("  %s %.4f / %.4f", tile_name(tile), gu, down);
    }
    std::printf("\n");
    const uint32_t r1_gu = round1_tile(pick_gu), r1_down = round1_tile(pick_down);
    const struct {
      const char *name;
      bool rows_x;
      uint32_t gu, down;
      uint32_t dependent;
    } arms[] = {{"picked dep", false, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK, 1},
                {"picked plain", false, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK, 0},
                {"round1 dep", false, r1_gu, r1_down, 1},
                {"round1 plain", false, r1_gu, r1_down, 0},
                {"picked dep x-rows", true, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK, 1}};
    std::printf("  STEPS %5d", tokens);
    for (const auto &a : arms) {
      const double ms = graph_ms(stream, t0, t1, [&] {
        return route_steps(f, dx.p, tokens, ow, dh.p, shared, a.rows_x, true, a.gu, a.down, a.dependent, stream);
      });
      std::printf("  [%s] %.4f", a.name, ms);
    }
    std::printf("\n");
    cudaStreamDestroy(stream);
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_SHARED_FP8_TIMING=pdl: the route and its steps on the picked tiles as ordinary launches (0)
// or as dependents (1), interleaved, five times at 512, 2,048 and 8,192 rows: every repeat, then the
// median of each.
void shared_pdl_timing(const SharedFixture &f) {
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  std::printf("shared expert, one layer's call (ms), dependent launches, %u SMs\n", device_sms());
  for (int32_t tokens : {512, 2048, 8192}) {
    const auto x = activations(tokens, kSharedHidden, 0x9412U);
    Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
        ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4), ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
    OracleWorkspace ow(tokens);
    upload(dx, x);
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    auto *shared = static_cast<float *>(ds.p);
    constexpr int kArms = 3, kReps = 5;
    const char *names[kArms] = {"route", "plain", "dep"};
    double ms[kArms][kReps];
    for (int r = 0; r < kReps; ++r) {
      ms[0][r] = graph_ms(stream, t0, t1, [&] {
        return fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p,
                                        dh.p, shared, stream);
      });
      for (uint32_t d = 0; d < 2; ++d) {
        ms[1 + d][r] = graph_ms(stream, t0, t1, [&] {
          return route_steps(f, dx.p, tokens, ow, dh.p, shared, false, true, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK,
                             d, stream);
        });
      }
    }
    for (int a = 0; a < kArms; ++a) {
      std::vector<double> v(ms[a], ms[a] + kReps);
      std::sort(v.begin(), v.end());
      std::printf("  PDL %5d %-9s median %.4f  reps", tokens, names[a], v[kReps / 2]);
      for (int r = 0; r < kReps; ++r) std::printf(" %.4f", ms[a][r]);
      std::printf("\n");
    }
    cudaStreamDestroy(stream);
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_SHARED_FP8_PROFILE=1: at 2,048 and 8,192 rows, each candidate kernel once, ordinary launches:
// x and h by either quantizer, then each product on every tile but the two smallest.
void shared_profile(const SharedFixture &f) {
  for (int32_t tokens : {2048, 8192}) {
    const auto t = static_cast<uint32_t>(tokens);
    const auto x = activations(tokens, kSharedHidden, 0x9412U);
    Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
        ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4);
    OracleWorkspace ow(tokens);
    upload(dx, x);
    auto *xs = static_cast<float *>(ow.x_scales.p);
    auto *hs = static_cast<float *>(ow.h_scales.p);
    auto *shared = static_cast<float *>(ds.p);
    int32_t rc = ignis_image_quantize_tokens(dx.p, t, kSharedHidden, ow.x_codes.p, xs, nullptr);
    rc |= fn::fn_quantize_rows(dx.p, t, kSharedHidden, ow.x_codes.p, xs, nullptr);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      if (tile == IGNIS_IMAGE_TILE_64X64 || tile == IGNIS_IMAGE_TILE_32X64 || persistent_tile(tile)) continue;
      rc |= ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, ow.x_codes.p, xs, t, dh.p, tile,
                                         0, nullptr);
    }
    rc |= ignis_image_quantize_tokens(dh.p, t, kSharedInter, ow.h_codes.p, hs, nullptr);
    rc |= fn::fn_quantize_rows(dh.p, t, kSharedInter, ow.h_codes.p, hs, nullptr);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      if (tile == IGNIS_IMAGE_TILE_64X64 || tile == IGNIS_IMAGE_TILE_32X64) continue;
      rc |= ignis_image_gemm_w8a8_tiled(f.down.p, kSharedHidden, kSharedInter, ow.h_codes.p, hs, t, shared, tile, 0,
                                        nullptr);
    }
    check(rc == 0, "profile: every kernel runs");
    cuda_ok(cudaDeviceSynchronize(), "sync");
  }
}

// L2-sized rings for the timing: `count` copies of a weight payload, so a run of calls reads its
// weights from DRAM as a chunk's layers do, not from a cache the previous call warmed.
struct WeightRing {
  std::vector<std::unique_ptr<Device>> copies;
  WeightRing(const std::vector<uint8_t> &payload, int count) {
    for (int i = 0; i < count; ++i) {
      copies.push_back(std::make_unique<Device>(payload.size()));
      upload(*copies.back(), payload);
    }
  }
  const void *at(int i) const { return copies[static_cast<std::size_t>(i) % copies.size()]->p; }
};
uint32_t trimmed_ctas(uint32_t tokens, uint32_t rows, uint32_t cols, int32_t ctas_per_sm) {
  namespace plan = ignis::launch_plan;
  if (persistent_pick(tokens, rows, cols, ctas_per_sm) != IGNIS_IMAGE_TILE_PERSISTENT) return 0;
  plan::DeviceRecord card;
  check(plan::current_device_record(&card) == nullptr, "the device record");
  const plan::Fp8PersistentPlan p = plan::fp8_persistent_plan(card, ctas_per_sm, tokens, rows, false);
  const uint32_t rounds = (p.work + p.ctas - 1) / p.ctas;
  return (p.work + rounds - 1) / rounds;
}

int device_l2_bytes() {
  int device = 0, l2 = 0;
  cuda_ok(cudaGetDevice(&device), "cudaGetDevice");
  cuda_ok(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device), "L2 size");
  return l2;
}

// Median, minimum and maximum of `v`.
struct Spread {
  double median, low, high;
};
Spread spread_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v.front(), v.back()};
}

// IGNIS_DENSE_FP8_TIMING=1: GitHub #957's timed session. Per call (ms), each arm a CUDA graph of 20
// calls over a ring of weights twice the L2, five interleaved repeats (median [min..max]):
//   DENSE  each shape at 512 to 16,384 rows: the route before (quantize + the default tile), the route
//          (fn_linear: quantize + the picked tile), the quantizer alone, and the GEMM on every tile alone;
//          round 2: the persistent form's balanced walk loading nothing (`noload`), loading and storing
//          nothing (`ceiling`), and on 36 CTAs (`cta36`, a 36-SM card's grid on this card's L2 and DRAM);
//   CHUNK  a chunk's five products in order (30 GDN layers' qkv, z, out and 10 attention layers' q, o,
//          each its own weights), at 2,048 and 4,096 rows, the stage's time: before, and quantize + the
//          GEMM on the grid's tile (IGNIS_IMAGE_TILE_PICK_GRID: round 1's route), on the persistent form in
//          stride and on the persistent form balanced, each tile named, and the route (fn_linear);
//   STAGE  ignis_f6_to_fp8 on each six-bit shape the prompt stages (one launch), for the six-bit
//          staging's share before and after GitHub #957's staged-once placement.
// IGNIS_DENSE_FP8_TIMING=chunk: the CHUNK rows alone (a fix's measurement again).
void dense_timing(ninfer::DeviceArena &scratch, bool chunk_only) {
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  const uint32_t sms = device_sms();
  const int l2 = device_l2_bytes();
  const int32_t persistent_ctas = persistent_measured_prepare();
  std::printf("dense products on FP8 activations, one call (ms), %u SMs, %d-byte L2, persistent CTAs an SM %d\n", sms, l2,
              persistent_ctas);
  constexpr int kReps = 5;
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  for (const DenseShape &shape : kDenseShapes) {
    if (chunk_only) break;
    std::vector<uint8_t> codes;
    std::vector<double> wscale;
    const auto payload = fp8_payload(shape.rows, shape.cols, 0x957AU, codes, wscale);
    const int ring_count = std::max(2, static_cast<int>((2 * static_cast<std::size_t>(l2)) / payload.size()) + 1);
    const WeightRing ring(payload, ring_count);
    for (int32_t tokens : {512, 1024, 2048, 4096, 8192, 16384}) {
      const auto t = static_cast<uint32_t>(tokens);
      const auto x = activations(tokens, shape.cols, 0x957BU);
      Device dx(x.size() * 2), xc(static_cast<std::size_t>(tokens) * shape.cols), xs(static_cast<std::size_t>(tokens) * 4),
          dy(static_cast<std::size_t>(tokens) * shape.rows * 2);
      upload(dx, x);
      cuda_ok(cudaDeviceSynchronize(), "sync");
      auto *scales = static_cast<float *>(xs.p);
      int call = 0;
      const auto rows = static_cast<uint32_t>(shape.rows), cols = static_cast<uint32_t>(shape.cols);
      // Arms: 0 before, 1 route, 2 quantizer, 3.. the tiles, then noload, ceiling (round 3: on the pick's walk,
      // the ring filled once), cta36 (balanced and in stride). (Round 3's first session also ran the six-bit
      // form staged and decoded by the loaders, and the pick's stride grid trimmed: commit 3d66fb12.)
      constexpr int kTileArms = 3 + IGNIS_IMAGE_TILE_COUNT;
      constexpr int kArms = kTileArms + 4;
      const uint32_t pick = persistent_pick(t, static_cast<uint32_t>(shape.rows), static_cast<uint32_t>(shape.cols),
                                            persistent_ctas);
      const bool pick_balanced = pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
      const uint32_t trim = trimmed_ctas(t, static_cast<uint32_t>(shape.rows), static_cast<uint32_t>(shape.cols),
                                         persistent_ctas);
      std::vector<double> ms[kArms];
      for (int r = 0; r < kReps; ++r) {
        ms[0].push_back(graph_ms(stream, t0, t1, [&] {
          return dense_oracle(ring.at(call++), shape.rows, shape.cols, dx.p, tokens, xc.p, scales, dy.p, false, stream);
        }));
        ms[1].push_back(graph_ms(stream, t0, t1, [&] {
          const fn::Linear w{ring.at(call++), shape.rows, shape.cols, fn::WeightFormat::Fp8RowScale};
          return fn::fn_linear(w, dx.p, tokens, dy.p, false, scratch, stream, 0, true);
        }));
        ms[2].push_back(graph_ms(stream, t0, t1, [&] { return ignis_image_quantize_tokens(dx.p, t, cols, xc.p, scales, stream); }));
        for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
          ms[3 + tile].push_back(graph_ms(stream, t0, t1, [&] {
            return ignis_image_gemm_w8a8_sized(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, 0, tile, 0, stream);
          }));
        }
        ms[kTileArms].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<1>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, pick_balanced, 0,
                                        stream);
        }));
        ms[kTileArms + 1].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<2>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, pick_balanced, 0,
                                        stream);
        }));
        ms[kTileArms + 2].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<0>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, true, 36, stream);
        }));
        ms[kTileArms + 3].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<0>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, false, 36, stream);
        }));
      }
      std::printf("  DENSE %-16s %6d  picked %-11s walk %s trim %u", shape.name, tokens,
                  tile_name(ignis_image_gemm_pick_tile_long(sms, t, rows)),
                  pick == IGNIS_IMAGE_TILE_COUNT ? "none" : pick_balanced ? "balanced" : "stride", trim);
      const char *arm_names[3] = {"before", "route", "quantize"};
      const char *probe_names[4] = {"noload", "ceiling", "cta36", "cta36s"};
      for (int a = 0; a < kArms; ++a) {
        const Spread sp = spread_of(ms[a]);
        std::printf("  [%s] %.4f [%.4f..%.4f]",
                    a < 3 ? arm_names[a] : a < kTileArms ? tile_name(static_cast<uint32_t>(a - 3)) : probe_names[a - kTileArms],
                    sp.median, sp.low, sp.high);
      }
      std::printf("\n");
    }
  }
  // CHUNK: the stage, each layer's weights its own.
  {
    std::vector<std::unique_ptr<Device>> weights;
    std::vector<std::pair<const DenseShape *, const void *>> calls;  // in a chunk's order
    std::vector<uint8_t> payloads[3];
    for (int s = 0; s < 3; ++s) {
      std::vector<uint8_t> codes;
      std::vector<double> wscale;
      payloads[s] = fp8_payload(kDenseShapes[s].rows, kDenseShapes[s].cols, 0x957CU + static_cast<uint32_t>(s), codes, wscale);
    }
    for (int layer = 0; layer < 40; ++layer) {
      const bool attention = (layer + 1) % 4 == 0;
      for (int s : attention ? std::vector<int>{0, 2} : std::vector<int>{0, 1, 2}) {
        weights.push_back(std::make_unique<Device>(payloads[s].size()));
        upload(*weights.back(), payloads[s]);
        calls.emplace_back(&kDenseShapes[s], weights.back()->p);
      }
    }
    for (int32_t tokens : {2048, 4096}) {
      Device dx(static_cast<std::size_t>(tokens) * 4096 * 2), xc(static_cast<std::size_t>(tokens) * 4096),
          xs(static_cast<std::size_t>(tokens) * 4), dy(static_cast<std::size_t>(tokens) * 8192 * 2);
      const auto x = activations(tokens, 4096, 0x957DU);
      upload(dx, x);
      cuda_ok(cudaDeviceSynchronize(), "sync");
      std::vector<double> before, grid, route, stride, now, extra, copies;
      // 0 before, 1 the grid's tiles (round 1's route), 2 the persistent form balanced, 3 in stride, 4 the route;
      // round 3: 5 the route with its loaders' ~60 extra instructions a stage (PROBE 3, on the pick's walk, the
      // copies' loader), 6 the route on the loader warpgroup's copies (IGNIS_FP8_W8A8_TMA=0). (Round 3's first
      // session also ran the trimmed stride grids and six-bit weights: commit 3d66fb12.)
      const auto chunk_ms = [&](int arm) {
        cudaGraph_t graph = nullptr;
        if (arm == 6) {
          set_environment("IGNIS_FP8_W8A8_TMA", "0");
          check(ignis_image_gemm_prepare() == 0, "timing: prepare under the TMA switch's 0");
        }
        cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        int32_t rc = 0;
        for (std::size_t i = 0; i < calls.size(); ++i) {
          const auto &c = calls[i];
          const auto t = static_cast<uint32_t>(tokens), rows = static_cast<uint32_t>(c.first->rows),
                     cols = static_cast<uint32_t>(c.first->cols);
          if (arm == 5) {
            rc |= ignis_image_quantize_tokens(dx.p, t, cols, xc.p, static_cast<float *>(xs.p), stream);
            const auto scales = static_cast<const float *>(xs.p);
            const uint32_t pick = persistent_pick(t, rows, cols, persistent_ctas);
            if (pick != IGNIS_IMAGE_TILE_COUNT) {
              rc |= persistent_measured<3>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas,
                                           pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED, 0, stream);
            } else {
              rc |= ignis_image_gemm_w8a8_sized(c.second, rows, cols, xc.p, scales, t, dy.p, 0, IGNIS_IMAGE_TILE_PICK, 0, stream);
            }
          } else if (arm == 4 || arm == 6) {
            const fn::Linear w{c.second, c.first->rows, c.first->cols, fn::WeightFormat::Fp8RowScale};
            rc |= fn::fn_linear(w, dx.p, tokens, dy.p, false, scratch, stream, 0, true);
          } else if (arm != 0) {
            const auto t = static_cast<uint32_t>(tokens), cols = static_cast<uint32_t>(c.first->cols);
            const uint32_t tile = arm == 1   ? IGNIS_IMAGE_TILE_PICK_GRID
                                  : arm == 2 ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED
                                             : IGNIS_IMAGE_TILE_PERSISTENT;
            rc |= ignis_image_quantize_tokens(dx.p, t, cols, xc.p, static_cast<float *>(xs.p), stream);
            rc |= ignis_image_gemm_w8a8_sized(c.second, static_cast<uint32_t>(c.first->rows), cols, xc.p,
                                              static_cast<const float *>(xs.p), t, dy.p, 0, tile, 0, stream);
          } else {
            rc |= dense_oracle(c.second, c.first->rows, c.first->cols, dx.p, tokens, xc.p, static_cast<float *>(xs.p), dy.p,
                               false, stream);
          }
        }
        cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
        if (arm == 6) {
          set_environment("IGNIS_FP8_W8A8_TMA", nullptr);
          check(ignis_image_gemm_prepare() == 0, "timing: prepare, the TMA switch unset");
        }
        check(rc == 0, "timing: the chunk captures");
        cudaGraphExec_t exec = nullptr;
        cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
        cuda_ok(cudaStreamSynchronize(stream), "sync");
        constexpr int kLaunches = 5;
        cuda_ok(cudaEventRecord(t0, stream), "event");
        for (int i = 0; i < kLaunches; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
        cuda_ok(cudaEventRecord(t1, stream), "event");
        cuda_ok(cudaEventSynchronize(t1), "sync");
        float elapsed = 0;
        cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        return elapsed / kLaunches;
      };
      for (int r = 0; r < kReps; ++r) {
        before.push_back(chunk_ms(0));
        grid.push_back(chunk_ms(1));
        route.push_back(chunk_ms(2));
        stride.push_back(chunk_ms(3));
        now.push_back(chunk_ms(4));
        extra.push_back(chunk_ms(5));
        copies.push_back(chunk_ms(6));
      }
      const Spread b = spread_of(before), gr = spread_of(grid), n = spread_of(route), st = spread_of(stride),
                   rt = spread_of(now);
      std::printf("  CHUNK %5d rows, the five products of 40 layers (%zu calls): before %.3f [%.3f..%.3f]  grid %.3f "
                  "[%.3f..%.3f]  balanced %.3f [%.3f..%.3f]  stride %.3f [%.3f..%.3f]  now %.3f [%.3f..%.3f] ms\n",
                  tokens, calls.size(), b.median, b.low, b.high, gr.median, gr.low, gr.high, n.median, n.low, n.high,
                  st.median, st.low, st.high, rt.median, rt.low, rt.high);
      const Spread ex = spread_of(extra), cp = spread_of(copies);
      std::printf("  CHUNK %5d rows, round 3: the route with its loaders' extra instructions %.3f [%.3f..%.3f]  the route on "
                  "the copies %.3f [%.3f..%.3f] ms\n",
                  tokens, ex.median, ex.low, ex.high, cp.median, cp.low, cp.high);
    }
  }
  // STAGE: the six-bit staging, one launch of each shape.
  if (!chunk_only) {
    const struct {
      const char *name;
      int32_t rows, cols;
    } shapes[] = {{"qkv/q/n-gram key", 8192, 2048}, {"z", 4096, 2048},   {"out/o", 2048, 4096},
                  {"a/b", 32, 2048},                 {"k/v", 512, 2048},  {"indexer qk", 640, 2048},
                  {"shared gate/up", 512, 2048},     {"shared down", 2048, 512}, {"n-gram value", 2048, 2048}};
    for (const auto &sh : shapes) {
      std::vector<uint8_t> codes;
      std::vector<double> wscale;
      const auto payload = fp8_payload(sh.rows, sh.cols, 0x957EU, codes, wscale);
      const int ring_count = std::max(2, static_cast<int>((2 * static_cast<std::size_t>(l2)) / payload.size()) + 1);
      std::vector<std::unique_ptr<Device>> forms;
      for (int i = 0; i < std::min(ring_count, 64); ++i) {
        forms.push_back(std::make_unique<Device>(payload.size()));
        upload(*forms.back(), payload);
        uint64_t unheld = 0;
        check(ignis_f6_rewrite(forms.back()->p, sh.rows, sh.cols, &unheld) == 0, "timing: the six-bit form");
      }
      Device out(payload.size());
      int call = 0;
      std::vector<double> ms;
      for (int r = 0; r < kReps; ++r) {
        ms.push_back(graph_ms(stream, t0, t1, [&] {
          return ignis_f6_to_fp8(forms[static_cast<std::size_t>(call++) % forms.size()]->p, static_cast<uint32_t>(sh.rows),
                                 static_cast<uint32_t>(sh.cols), out.p, stream);
        }));
      }
      const Spread sp = spread_of(ms);
      std::printf("  STAGE %-18s [%d,%d] %.4f [%.4f..%.4f] ms\n", sh.name, sh.rows, sh.cols, sp.median, sp.low, sp.high);
    }
  }
  cudaStreamDestroy(stream);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// The local time, as nvidia-smi's CSV prints it (2026/12/11 07:05:36.681), to align its samples.
std::string local_time_ms() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t secs = std::chrono::system_clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &secs);
#else
  localtime_r(&secs, &tm);
#endif
  char text[40];
  std::strftime(text, sizeof text, "%Y/%m/%d %H:%M:%S", &tm);
  char out[48];
  std::snprintf(out, sizeof out, "%s.%03d", text, static_cast<int>(ms));
  return out;
}

// IGNIS_DENSE_FP8_TIMING=power: GitHub #957's long arms, for the SM clock and the board power each runs at
// (nvidia-smi beside it, its samples aligned by the local times printed). Each arm replays its graph for at
// least 2 s after 1.5 s idle, in the order A B C ... A B C. Round 3 (round 2's grid, stride, balanced and CTA
// sweep measured, not run again): a chunk's five products (each layer's own weights, quantize + the GEMM)
// at 2,048 and 4,096 rows:
//   route     the GEMM on the device's pick (the persistent form's loads as TMA boxes, the default);
//   copies    that on the loader warpgroup's cp.async copies (IGNIS_FP8_W8A8_TMA=0);
//   extra     the copies with ~60 extra loader instructions a stage (PROBE 3, the pick's walk);
//   noload    the pick's walk filling the ring once with the call's codes and then loading nothing (PROBE 1);
//   ceiling   that, storing nothing either (PROBE 2): the multiplying warps' own rate on real operands, at
//             the clock the card holds them at, the limit's clock.
// (Round 3's first session also ran six-bit weights staged and decoded by the loaders: commit 3d66fb12.)
void dense_power(ninfer::DeviceArena &scratch) {
  (void)scratch;
  const int32_t persistent_ctas = persistent_measured_prepare();
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  constexpr int32_t kMaxTokens = 4096;
  Device dx(static_cast<std::size_t>(kMaxTokens) * 4096 * 2), xc(static_cast<std::size_t>(kMaxTokens) * 4096),
      xs(static_cast<std::size_t>(kMaxTokens) * 4), dy(static_cast<std::size_t>(kMaxTokens) * 8192 * 2);
  upload(dx, activations(kMaxTokens, 4096, 0x957DU));
  // A chunk's weights, each layer's its own, as dense_timing's CHUNK.
  std::vector<std::unique_ptr<Device>> weights;
  std::vector<std::pair<const DenseShape *, const void *>> calls;
  std::vector<uint8_t> payloads[3];
  for (int sh = 0; sh < 3; ++sh) {
    std::vector<uint8_t> codes;
    std::vector<double> wscale;
    payloads[sh] = fp8_payload(kDenseShapes[sh].rows, kDenseShapes[sh].cols, 0x957CU + static_cast<uint32_t>(sh), codes, wscale);
  }
  for (int layer = 0; layer < 40; ++layer) {
    const bool attention = (layer + 1) % 4 == 0;
    for (int sh : attention ? std::vector<int>{0, 2} : std::vector<int>{0, 1, 2}) {
      weights.push_back(std::make_unique<Device>(payloads[sh].size()));
      upload(*weights.back(), payloads[sh]);
      calls.emplace_back(&kDenseShapes[sh], weights.back()->p);
    }
  }
  const auto graph_of = [&](const std::function<int32_t()> &capture) {
    cudaGraph_t graph = nullptr;
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    const int32_t rc = capture();
    cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
    check(rc == 0, "power: the arm captures");
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cudaGraphDestroy(graph);
    return exec;
  };
  enum Arm { kRoute, kCopies, kExtra, kNoload, kCeiling, kArms };
  const char *names[kArms] = {"route", "copies", "extra", "noload", "ceiling"};
  const auto chunk_graph = [&](int32_t tokens, int arm) {
    // The copies' arm captured under IGNIS_FP8_W8A8_TMA=0 (read at each launch).
    struct Copies {
      bool on;
      explicit Copies(bool o) : on(o) { if (on) set_environment("IGNIS_FP8_W8A8_TMA", "0"); }
      ~Copies() { if (on) set_environment("IGNIS_FP8_W8A8_TMA", nullptr); }
    } copies(arm == kCopies);
    return graph_of([&] {
      int32_t rc = 0;
      const auto t = static_cast<uint32_t>(tokens);
      const auto scales = static_cast<const float *>(xs.p);
      for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto &c = calls[i];
        const auto rows = static_cast<uint32_t>(c.first->rows), cols = static_cast<uint32_t>(c.first->cols);
        const uint32_t pick = persistent_pick(t, rows, cols, persistent_ctas);
        const bool balanced = pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
        rc |= ignis_image_quantize_tokens(dx.p, t, cols, xc.p, static_cast<float *>(xs.p), stream);
        switch (arm) {
          case kRoute:
          case kCopies:
            rc |= ignis_image_gemm_w8a8_sized(c.second, rows, cols, xc.p, scales, t, dy.p, 0, IGNIS_IMAGE_TILE_PICK, 0, stream);
            break;
          case kExtra:
            rc |= persistent_measured<3>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, stream);
            break;
          case kNoload:
            rc |= persistent_measured<1>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, stream);
            break;
          default:
            rc |= persistent_measured<2>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, stream);
            break;
        }
      }
      return rc;
    });
  };
  // One arm: 1.5 s idle, then its graph replayed for at least 2 s; the time per replay.
  const auto long_arm = [&](const char *kind, const std::string &name, cudaGraphExec_t exec, double per_replay_flop) {
    cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    cuda_ok(cudaEventRecord(t0, stream), "event");
    cuda_ok(cudaGraphLaunch(exec, stream), "probe");
    cuda_ok(cudaEventRecord(t1, stream), "event");
    cuda_ok(cudaEventSynchronize(t1), "sync");
    float one = 0;
    cuda_ok(cudaEventElapsedTime(&one, t0, t1), "elapsed");
    const int replays = std::max(1, static_cast<int>(std::ceil(2000.0 / std::max(one, 0.001F))));
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    const std::string start = local_time_ms();
    cuda_ok(cudaEventRecord(t0, stream), "event");
    for (int i = 0; i < replays; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
    cuda_ok(cudaEventRecord(t1, stream), "event");
    cuda_ok(cudaEventSynchronize(t1), "sync");
    const std::string end = local_time_ms();
    float elapsed = 0;
    cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
    const double ms = elapsed / replays;
    std::printf("  %s %-24s start %s end %s replays %d  %.4f ms a replay  %.1f TFLOPS\n", kind, name.c_str(), start.c_str(),
                end.c_str(), replays, ms, per_replay_flop / (ms * 1e-3) / 1e12);
    std::fflush(stdout);
  };
  for (int32_t tokens : {2048, 4096}) {
    double chunk_flop = 0;
    for (const auto &c : calls) chunk_flop += 2.0 * tokens * c.first->rows * c.first->cols;
    cudaGraphExec_t execs[kArms];
    for (int a = 0; a < kArms; ++a) execs[a] = chunk_graph(tokens, a);
    std::printf("dense products, long arms (power), %d rows, %.4f TFLOP a chunk\n", tokens, chunk_flop / 1e12);
    for (int round = 0; round < 2; ++round) {
      for (int a = 0; a < kArms; ++a) long_arm("POWER", std::string(names[a]) + " " + std::to_string(tokens), execs[a], chunk_flop);
    }
    for (cudaGraphExec_t exec : execs) cudaGraphExecDestroy(exec);
  }
  cudaStreamDestroy(stream);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_DENSE_FP8_PROFILE=1: at 2,048 and 4,096 rows, each shape's quantizer, its default-tile GEMM
// and its GEMM on every tile once, ordinary launches, for a profiler.
void dense_profile() {
  const int32_t persistent_ctas = persistent_measured_prepare();
  for (int32_t tokens : {2048, 4096}) {
    for (const DenseShape &shape : kDenseShapes) {
      const auto t = static_cast<uint32_t>(tokens);
      std::vector<uint8_t> codes;
      std::vector<double> wscale;
      const auto payload = fp8_payload(shape.rows, shape.cols, 0x957AU, codes, wscale);
      const auto x = activations(tokens, shape.cols, 0x957BU);
      Device dw(payload.size()), dx(x.size() * 2), xc(static_cast<std::size_t>(tokens) * shape.cols),
          xs(static_cast<std::size_t>(tokens) * 4), dy(static_cast<std::size_t>(tokens) * shape.rows * 2);
      upload(dw, payload);
      upload(dx, x);
      const auto rows = static_cast<uint32_t>(shape.rows), cols = static_cast<uint32_t>(shape.cols);
      auto *scales = static_cast<float *>(xs.p);
      int32_t rc = ignis_image_quantize_tokens(dx.p, t, cols, xc.p, scales, nullptr);
      rc |= ignis_image_gemm_w8a8(dw.p, rows, cols, xc.p, scales, t, dy.p, 0, nullptr);
      for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
        rc |= ignis_image_gemm_w8a8_sized(dw.p, rows, cols, xc.p, scales, t, dy.p, 0, tile, 0, nullptr);
      }
      // GitHub #957, round 2: the persistent form's ceilings (round 3: on the pick's walk, the ring filled once;
      // its first session also captured the six-bit form's products: commit 3d66fb12).
      const uint32_t pick = persistent_pick(t, rows, cols, persistent_ctas);
      const bool balanced = pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
      rc |= persistent_measured<1>(dw.p, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, nullptr);
      rc |= persistent_measured<2>(dw.p, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, nullptr);
      check(rc == 0, "profile: every kernel runs");
      cuda_ok(cudaDeviceSynchronize(), "sync");
    }
  }
}

// GitHub #960's timed session: the producers' inputs and outputs at Qwen4-35B-A3B's shapes (hidden 2,048,
// rank 256, 32 GDN value heads, 16 query heads) for up to `rows` rows (the up product's in waves of 1,024).
constexpr int32_t kWave = 1024, kHcRank = 256, kQwen4Hidden = 2048, kValueWidth = 4096, kOutWidth = 4096;

struct HcUp {
  std::vector<uint8_t> payload;  // mix_up [4 x hidden][rank]
  const void *scales_of(const void *codes) const {
    return static_cast<const uint8_t *>(codes) + (static_cast<std::size_t>(4) * kQwen4Hidden * kHcRank + 255) / 256 * 256;
  }
};

struct ProducerBuffers {
  int32_t rows;
  Device act, normed, part, x, inj, x_codes, x_scales, o, z, split, n_codes, n_scales, qg, att, g_codes, g_scales, norm_w,
      partials;
  explicit ProducerBuffers(int32_t r)
      : rows(r), act(static_cast<std::size_t>(kWave) * kHcRank * 2), normed(static_cast<std::size_t>(kWave) * 4 * kQwen4Hidden * 2),
        part(static_cast<std::size_t>(kWave) * 16 * 4), x(static_cast<std::size_t>(r) * kQwen4Hidden * 2),
        inj(static_cast<std::size_t>(r) * 4 * 4), x_codes(static_cast<std::size_t>(r) * kQwen4Hidden),
        x_scales(static_cast<std::size_t>(r) * 4), o(static_cast<std::size_t>(r) * kValueWidth * 2),
        z(static_cast<std::size_t>(r) * kValueWidth * 2), split(static_cast<std::size_t>(r) * kValueWidth * 2),
        n_codes(static_cast<std::size_t>(r) * kValueWidth), n_scales(static_cast<std::size_t>(r) * 4),
        qg(static_cast<std::size_t>(r) * 2 * kOutWidth * 2), att(static_cast<std::size_t>(r) * kOutWidth * 2),
        g_codes(static_cast<std::size_t>(r) * kOutWidth), g_scales(static_cast<std::size_t>(r) * 4), norm_w(128 * 2),
        partials(static_cast<std::size_t>(1024) * 64 * 4) {
    upload(act, activations(kWave, kHcRank, 0x960AU));
    upload(normed, activations(kWave, 4 * kQwen4Hidden, 0x960BU));
    cuda_ok(cudaMemset(part.p, 0, static_cast<std::size_t>(kWave) * 16 * 4), "zero");
    upload(o, activations(r, kValueWidth, 0x960CU));
    upload(z, activations(r, kValueWidth, 0x960DU));
    upload(qg, activations(r, 2 * kOutWidth, 0x960EU));
    upload(att, activations(r, kOutWidth, 0x960FU));
    upload(norm_w, activations(1, 128, 0x9610U));
  }
};

// One 1,024-row wave (or the call's last rows from `first`) of the up product on `w_codes`, with x's codes
// into `codes` (null: none), over `groups` CTAs a row tile (0: the device's plan).
int32_t up_wave(ProducerBuffers &b, const void *w_codes, const HcUp &hc, int32_t first, int32_t rows,
                const fn::Fp8Activations *codes, cudaStream_t stream, int32_t groups = 0) {
  namespace h8 = fn::hc_prompt8;
  h8::Up u;
  u.act = static_cast<const __nv_bfloat16 *>(b.act.p);
  u.rows = rows;
  u.hidden = kQwen4Hidden;
  u.rank = kHcRank;
  u.w_codes = static_cast<const uint8_t *>(w_codes);
  u.w_scales = hc.scales_of(w_codes);
  u.normed = static_cast<const __nv_bfloat16 *>(b.normed.p);
  u.inject_part = static_cast<const float *>(b.part.p);
  u.x = static_cast<__nv_bfloat16 *>(b.x.p) + static_cast<std::size_t>(first) * kQwen4Hidden;
  u.inj = static_cast<float *>(b.inj.p) + static_cast<std::size_t>(first) * 4;
  u.groups = groups;
  if (codes != nullptr) {
    u.x_codes = codes->codes + static_cast<std::size_t>(first) * kQwen4Hidden;
    u.x_scales = codes->scales + first;
    u.x_partials = static_cast<float *>(b.partials.p);
    u.x_partial_bytes = static_cast<std::size_t>(1024) * 64 * 4;
  }
  return h8::launch_up(fn::PromptEightBit::Fp8, u, stream) ? 0 : -1;
}

// A mix's up product over `rows` rows in waves.
int32_t up_mix(ProducerBuffers &b, const void *w_codes, const HcUp &hc, int32_t rows, const fn::Fp8Activations *codes,
               cudaStream_t stream) {
  int32_t rc = 0;
  for (int32_t first = 0; first < rows; first += kWave) rc |= up_wave(b, w_codes, hc, first, std::min(kWave, rows - first), codes, stream);
  return rc;
}

// The kernel nodes of a graph.
int graph_kernels(cudaGraph_t graph) {
  std::size_t count = 0;
  cuda_ok(cudaGraphGetNodes(graph, nullptr, &count), "nodes");
  std::vector<cudaGraphNode_t> nodes(count);
  cuda_ok(cudaGraphGetNodes(graph, nodes.data(), &count), "nodes");
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    cuda_ok(cudaGraphNodeGetType(node, &type), "node type");
    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
  }
  return kernels;
}

// IGNIS_PRODUCER_CODES_TIMING=1: GitHub #960's timed session (ms, median [min..max] of five interleaved
// repeats, each arm a CUDA graph):
//   UP     one 1,024-row wave of the 8-bit up product (each call's weights the next of a ring twice the
//          L2): without x's codes, with them, and the pass they replace (ignis_image_quantize_tokens of x);
//          and both on 4 CTAs a row tile, a 36-SM card's plan at that wave (each CTA's run 16 tiles);
//   NORM   the GDN's gated norm at a chunk's rows: the norm before (one warp a head, BF16 out), the codes
//          form (a row a CTA, codes out), the pass on its output;
//   GATE   the attention's output gate at a chunk's rows: the gate before (in place), the codes form,
//          the pass;
//   CHUNK  a chunk's producers and every product that reads their codes, a prompt's 40 layers in order
//          (30 GDN layers: the mix's up, qkv, z, the gated norm, out; 10 attention layers: the mix's up,
//          q, the gate, o; 40 MoE mixes' up and shared experts), each layer's weights its own: before (the
//          passes), now (the producers' codes), now with x's codes from the GDN layers' mixes alone
//          (the attention layers' query and the shared experts quantizing x themselves), and now with
//          the gated norm's and the gate's codes alone (every product of x quantizing it), each graph's
//          launches.
void producer_timing() {
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const int l2 = device_l2_bytes();
  std::printf("producers' codes (GitHub #960), %u SMs, %d-byte L2\n", device_sms(), l2);
  constexpr int kReps = 5;
  HcUp hc;
  std::vector<uint8_t> hc_codes;
  std::vector<double> hc_scales;
  hc.payload = fp8_payload(4 * kQwen4Hidden, kHcRank, 0x9611U, hc_codes, hc_scales);
  const int hc_ring = std::max(2, static_cast<int>(2 * static_cast<std::size_t>(l2) / hc.payload.size()) + 1);
  const WeightRing up_ring(hc.payload, hc_ring);
  const auto report = [](const char *what, int32_t rows, std::vector<double> *ms, const char *const *names, int arms) {
    std::printf("  %-5s %5d", what, rows);
    for (int a = 0; a < arms; ++a) {
      const Spread sp = spread_of(ms[a]);
      std::printf("  [%s] %.4f [%.4f..%.4f]", names[a], sp.median, sp.low, sp.high);
    }
    std::printf("\n");
  };
  {
    ProducerBuffers b(kWave);
    fn::Fp8Activations xa{static_cast<uint8_t *>(b.x_codes.p), static_cast<float *>(b.x_scales.p), kQwen4Hidden};
    // The codes kernels' CTAs an SM, as codes_fit reads them: two (a grid of 340 fits, 341 does not) or fewer.
    std::printf("  the up kernels with x's codes: a grid of 340 CTAs %s, of 341 %s (%u SMs)\n",
                fn::hc_prompt8::codes_fit(64, kQwen4Hidden, 340) ? "fits" : "does not fit",
                fn::hc_prompt8::codes_fit(64, kQwen4Hidden, 341) ? "fits" : "does not fit", device_sms());
    int call = 0;
    std::vector<double> ms[5];
    for (int r = 0; r < kReps; ++r) {
      ms[0].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, nullptr, stream); }));
      ms[1].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, &xa, stream); }));
      ms[2].push_back(graph_ms(stream, t0, t1, [&] {
        return ignis_image_quantize_tokens(b.x.p, kWave, kQwen4Hidden, xa.codes, xa.scales, stream);
      }));
      ms[3].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, nullptr, stream, 4); }));
      ms[4].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, &xa, stream, 4); }));
    }
    const char *names[5] = {"up", "up+codes", "pass x", "up 4 CTAs", "up+codes 4 CTAs"};
    report("UP", kWave, ms, names, 5);
  }
  for (int32_t rows : {2048, 4096}) {
    ProducerBuffers b(rows);
    fn::Fp8Activations nc{static_cast<uint8_t *>(b.n_codes.p), static_cast<float *>(b.n_scales.p), kValueWidth};
    fn::Fp8Activations gc{static_cast<uint8_t *>(b.g_codes.p), static_cast<float *>(b.g_scales.p), kOutWidth};
    fn::Geometry g;
    g.q_heads = fn::kQwen4Heads.q_heads;
    fn::Batch batch;
    batch.lanes = 1;
    batch.tokens = rows;
    const auto *qg = static_cast<const __nv_bfloat16 *>(b.qg.p);
    auto *att = static_cast<__nv_bfloat16 *>(b.att.p);
    std::vector<double> norm[3], gate[3];
    for (int r = 0; r < kReps; ++r) {
      norm[0].push_back(graph_ms(stream, t0, t1, [&] {
        return fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, b.split.p, nullptr, stream);
      }));
      norm[1].push_back(graph_ms(stream, t0, t1, [&] {
        return fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, nullptr, &nc, stream);
      }));
      norm[2].push_back(graph_ms(stream, t0, t1, [&] {
        return ignis_image_quantize_tokens(b.split.p, static_cast<uint32_t>(rows), kValueWidth, nc.codes, nc.scales, stream);
      }));
      gate[0].push_back(graph_ms(stream, t0, t1, [&] { return fn::qsa::gate(g, batch, qg, att, stream) == nullptr ? 0 : -1; }));
      gate[1].push_back(graph_ms(stream, t0, t1, [&] {
        return fn::qsa::gate(g, batch, qg, att, stream, &gc, false) == nullptr ? 0 : -1;
      }));
      gate[2].push_back(graph_ms(stream, t0, t1, [&] {
        return ignis_image_quantize_tokens(att, static_cast<uint32_t>(rows), kOutWidth, gc.codes, gc.scales, stream);
      }));
    }
    const char *norm_names[3] = {"norm", "norm+codes", "pass out"};
    const char *gate_names[3] = {"gate", "gate+codes", "pass o"};
    report("NORM", rows, norm, norm_names, 3);
    report("GATE", rows, gate, gate_names, 3);
  }
  // CHUNK: each layer's weights its own.
  {
    std::vector<uint8_t> codes;
    std::vector<double> scales;
    const auto qkv = fp8_payload(8192, kQwen4Hidden, 0x9612U, codes, scales);
    const auto z = fp8_payload(kValueWidth, kQwen4Hidden, 0x9613U, codes, scales);
    const auto out = fp8_payload(kQwen4Hidden, kValueWidth, 0x9614U, codes, scales);
    const auto sg = fp8_payload(kSharedInter, kSharedHidden, 0x9615U, codes, scales);
    const auto su = fp8_payload(kSharedInter, kSharedHidden, 0x9616U, codes, scales);
    const auto sd = fp8_payload(kSharedHidden, kSharedInter, 0x9617U, codes, scales);
    struct Layer {
      bool attention;
      std::unique_ptr<Device> up_attn, up_mlp, in, z, out, gate, up, down;
    };
    std::vector<Layer> layers;
    const auto copy = [](const std::vector<uint8_t> &payload) {
      auto d = std::make_unique<Device>(payload.size());
      upload(*d, payload);
      return d;
    };
    for (int l = 0; l < 40; ++l) {
      Layer layer;
      layer.attention = (l + 1) % 4 == 0;
      layer.up_attn = copy(hc.payload);
      layer.up_mlp = copy(hc.payload);
      layer.in = copy(qkv);  // the GDN's qkv, or the attention's query: [8,192][2,048] both
      if (!layer.attention) layer.z = copy(z);
      layer.out = copy(out);  // the GDN's out, or the attention's o: [2,048][4,096] both
      layer.gate = copy(sg);
      layer.up = copy(su);
      layer.down = copy(sd);
      layers.push_back(std::move(layer));
    }
    ninfer::DeviceArena arena(fn::fp8_activation_bytes(4096, 4096) + 4096);
    for (int32_t rows : {2048, 4096}) {
      ProducerBuffers b(rows);
      Device y_in(static_cast<std::size_t>(rows) * 8192 * 2), y_z(static_cast<std::size_t>(rows) * kValueWidth * 2),
          y_out(static_cast<std::size_t>(rows) * kQwen4Hidden * 2), ws(fn::shared_fp8_bytes(rows, kSharedHidden, kSharedInter)),
          h(static_cast<std::size_t>(rows) * kSharedInter * 2), shared(static_cast<std::size_t>(rows) * kSharedHidden * 4);
      const fn::Fp8Activations xa = fn::shared_fp8_x(ws.p, rows, kQwen4Hidden);
      fn::Fp8Activations nc{static_cast<uint8_t *>(b.n_codes.p), static_cast<float *>(b.n_scales.p), kValueWidth};
      fn::Fp8Activations gc{static_cast<uint8_t *>(b.g_codes.p), static_cast<float *>(b.g_scales.p), kOutWidth};
      fn::Geometry g;
      g.q_heads = fn::kQwen4Heads.q_heads;
      fn::Batch batch;
      batch.lanes = 1;
      batch.tokens = rows;
      // The chunk: before (arm 0), now (1), now with x's codes from the GDN layers' mixes alone (2), now
      // with no x codes (3).
      const auto chunk = [&](int arm) {
        int32_t rc = 0;
        const bool now = arm != 0;
        for (const Layer &layer : layers) {
          const fn::Fp8Activations *x_codes = arm == 1 || (arm == 2 && !layer.attention) ? &xa : nullptr;
          rc |= up_mix(b, layer.up_attn->p, hc, rows, x_codes, stream);
          const fn::Linear in{layer.in->p, 8192, kQwen4Hidden, fn::WeightFormat::Fp8RowScale};
          const fn::Linear out_w{layer.out->p, kQwen4Hidden, kOutWidth, fn::WeightFormat::Fp8RowScale};
          rc |= fn::fn_linear(in, b.x.p, rows, y_in.p, false, arena, stream, 0, true, x_codes);
          if (!layer.attention) {
            const fn::Linear zw{layer.z->p, kValueWidth, kQwen4Hidden, fn::WeightFormat::Fp8RowScale};
            rc |= fn::fn_linear(zw, b.x.p, rows, y_z.p, false, arena, stream, 0, true, x_codes);
            rc |= fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, now ? nullptr : b.split.p, now ? &nc : nullptr,
                                      stream);
            rc |= fn::fn_linear(out_w, b.split.p, rows, y_out.p, false, arena, stream, 0, true, now ? &nc : nullptr);
          } else {
            rc |= fn::qsa::gate(g, batch, static_cast<const __nv_bfloat16 *>(y_in.p), static_cast<__nv_bfloat16 *>(b.att.p),
                                stream, now ? &gc : nullptr, false) == nullptr
                      ? 0
                      : -1;
            rc |= fn::fn_linear(out_w, b.att.p, rows, y_out.p, false, arena, stream, 0, true, now ? &gc : nullptr);
          }
          const fn::Fp8Activations *mlp_codes = arm == 1 ? &xa : nullptr;
          rc |= up_mix(b, layer.up_mlp->p, hc, rows, mlp_codes, stream);
          rc |= fn::fn_shared_expert_fp8(layer.gate->p, layer.up->p, layer.down->p, kSharedHidden, kSharedInter, b.x.p, rows,
                                         ws.p, h.p, static_cast<float *>(shared.p), stream, mlp_codes != nullptr);
        }
        return rc;
      };
      int kernels[4] = {};
      std::vector<double> ms[4];
      for (int r = 0; r < kReps; ++r) {
        for (int now = 0; now < 4; ++now) {
          cudaGraph_t graph = nullptr;
          cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
          const int32_t rc = chunk(now);
          cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
          check(rc == 0, std::string("timing: the chunk captures: ") + fn::fn_last_error());
          kernels[now] = graph_kernels(graph);
          cudaGraphExec_t exec = nullptr;
          cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
          cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
          cuda_ok(cudaStreamSynchronize(stream), "sync");
          constexpr int kLaunches = 3;
          cuda_ok(cudaEventRecord(t0, stream), "event");
          for (int i = 0; i < kLaunches; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
          cuda_ok(cudaEventRecord(t1, stream), "event");
          cuda_ok(cudaEventSynchronize(t1), "sync");
          float elapsed = 0;
          cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
          cudaGraphExecDestroy(exec);
          cudaGraphDestroy(graph);
          ms[now].push_back(elapsed / kLaunches);
        }
      }
      const Spread before = spread_of(ms[0]), now = spread_of(ms[1]), gdn = spread_of(ms[2]), none = spread_of(ms[3]);
      std::printf("  CHUNK %5d rows, 40 layers: before %.3f [%.3f..%.3f] ms, %d launches; now %.3f [%.3f..%.3f] ms, %d "
                  "launches; x codes from the GDN mixes alone %.3f [%.3f..%.3f] ms, %d launches; no x codes %.3f "
                  "[%.3f..%.3f] ms, %d launches\n",
                  rows, before.median, before.low, before.high, kernels[0], now.median, now.low, now.high, kernels[1],
                  gdn.median, gdn.low, gdn.high, kernels[2], none.median, none.low, none.high, kernels[3]);
    }
  }
  cudaStreamDestroy(stream);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_PRODUCER_CODES_PROFILE=1: at 2,048 rows, each producer with and without its codes and its pass
// once, ordinary launches, for a profiler.
void producer_profile() {
  constexpr int32_t rows = 2048;
  HcUp hc;
  std::vector<uint8_t> hc_codes;
  std::vector<double> hc_scales;
  hc.payload = fp8_payload(4 * kQwen4Hidden, kHcRank, 0x9611U, hc_codes, hc_scales);
  Device w(hc.payload.size());
  upload(w, hc.payload);
  ProducerBuffers b(rows);
  fn::Fp8Activations xa{static_cast<uint8_t *>(b.x_codes.p), static_cast<float *>(b.x_scales.p), kQwen4Hidden};
  fn::Fp8Activations nc{static_cast<uint8_t *>(b.n_codes.p), static_cast<float *>(b.n_scales.p), kValueWidth};
  fn::Fp8Activations gc{static_cast<uint8_t *>(b.g_codes.p), static_cast<float *>(b.g_scales.p), kOutWidth};
  fn::Geometry g;
  g.q_heads = fn::kQwen4Heads.q_heads;
  fn::Batch batch;
  batch.lanes = 1;
  batch.tokens = rows;
  int32_t rc = up_wave(b, w.p, hc, 0, kWave, nullptr, nullptr);
  rc |= up_wave(b, w.p, hc, 0, kWave, &xa, nullptr);
  rc |= ignis_image_quantize_tokens(b.x.p, kWave, kQwen4Hidden, xa.codes, xa.scales, nullptr);
  rc |= fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, b.split.p, nullptr, nullptr);
  rc |= fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, nullptr, &nc, nullptr);
  rc |= ignis_image_quantize_tokens(b.split.p, rows, kValueWidth, nc.codes, nc.scales, nullptr);
  rc |= fn::qsa::gate(g, batch, static_cast<const __nv_bfloat16 *>(b.qg.p), static_cast<__nv_bfloat16 *>(b.att.p), nullptr) ==
                nullptr
            ? 0
            : -1;
  rc |= fn::qsa::gate(g, batch, static_cast<const __nv_bfloat16 *>(b.qg.p), static_cast<__nv_bfloat16 *>(b.att.p), nullptr, &gc,
                      false) == nullptr
            ? 0
            : -1;
  rc |= ignis_image_quantize_tokens(b.att.p, rows, kOutWidth, gc.codes, gc.scales, nullptr);
  check(rc == 0, "profile: every producer runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
}

}  // namespace

int main() {
  int devices = 0;
  cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return 1;
  }
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  if (ignis_image_gemm_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_image_gemm_prepare: %s\n", ignis_image_gemm_last_error());
    return 1;
  }
  // GitHub #960: the producers' codes, alone.
  const char *producer_timing_mode = std::getenv("IGNIS_PRODUCER_CODES_TIMING");
  const char *producer_profile_mode = std::getenv("IGNIS_PRODUCER_CODES_PROFILE");
  const bool producer_timed = producer_timing_mode != nullptr && producer_timing_mode[0] == '1';
  const bool producer_profiled = producer_profile_mode != nullptr && producer_profile_mode[0] == '1';
  if (producer_timed || producer_profiled) {
    if (!fn::fn_hc_prepare_eight_bit(fn::PromptEightBit::Fp8)) {
      std::fprintf(stderr, "FATAL: the 8-bit up product has no FP8 image on this device\n");
      return 1;
    }
    if (producer_profiled) producer_profile();
    if (producer_timed) producer_timing();
    std::printf("flash-next prompt FP8 test: measurement mode (%d check(s) failed)\n", g_failed);
    return g_failed == 0 ? 0 : 1;
  }
  // The measurement modes run alone: the suite is not run again beside them.
  // GitHub #957: the five dense products' (an arena for a call of 16,384 rows of 4,096 inputs).
  const char *dense_profile_mode = std::getenv("IGNIS_DENSE_FP8_PROFILE");
  const char *dense_timing_mode = std::getenv("IGNIS_DENSE_FP8_TIMING");
  const bool dense_chunk = dense_timing_mode != nullptr && std::string(dense_timing_mode) == "chunk";
  const bool dense_power_mode = dense_timing_mode != nullptr && std::string(dense_timing_mode) == "power";
  const bool dense_measured = (dense_profile_mode != nullptr && dense_profile_mode[0] == '1') ||
                              (dense_timing_mode != nullptr && dense_timing_mode[0] == '1') || dense_chunk ||
                              dense_power_mode;
  if (dense_measured) {
    ninfer::DeviceArena wide(fn::fp8_activation_bytes(16384, 4096) + 4096);
    if (dense_profile_mode != nullptr && dense_profile_mode[0] == '1') dense_profile();
    if ((dense_timing_mode != nullptr && dense_timing_mode[0] == '1') || dense_chunk) dense_timing(wide, dense_chunk);
    if (dense_power_mode) dense_power(wide);
  }
  // With a dense mode, a shared expert's runs in the same invocation (one timed session).
  const char *profile = std::getenv("IGNIS_SHARED_FP8_PROFILE");
  const char *timing = std::getenv("IGNIS_SHARED_FP8_TIMING");
  if (dense_measured && !((profile != nullptr && profile[0] == '1') || (timing != nullptr && timing[0] != '\0'))) {
    std::printf("flash-next prompt FP8 test: measurement mode (%d check(s) failed)\n", g_failed);
    return g_failed == 0 ? 0 : 1;
  }
  if ((profile != nullptr && profile[0] == '1') || (timing != nullptr && (timing[0] == '1' || std::string(timing) == "pdl"))) {
    const auto fixture = make_shared_fixture();
    if (profile != nullptr && profile[0] == '1') shared_profile(*fixture);
    if (timing != nullptr && timing[0] == '1') shared_timing(*fixture);
    if (timing != nullptr && std::string(timing) == "pdl") shared_pdl_timing(*fixture);
    std::printf("flash-next prompt FP8 test: measurement mode (%d check(s) failed)\n", g_failed);
    return g_failed == 0 ? 0 : 1;
  }

  std::fprintf(stderr, "flash-next prompt FP8 bench: name a session: IGNIS_DENSE_FP8_TIMING (1, chunk, power), "
               "IGNIS_DENSE_FP8_PROFILE=1, IGNIS_SHARED_FP8_TIMING (1, pdl), IGNIS_SHARED_FP8_PROFILE=1, "
               "IGNIS_PRODUCER_CODES_TIMING=1 or IGNIS_PRODUCER_CODES_PROFILE=1\n");
  return 2;
}
