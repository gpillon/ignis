// ignis kernel leaf -- Flash-Next's hyper-connections (spec flash-next/04,
// GitHub #302; OURS, ADR 0043). S1-private: the layer driver's own ops.
//
// transformers' Qwen4ExpTextGatedResidual, per token, `hidden` the
// [streams * hidden] residual:
//   normed = hc_norm(hidden)                 grouped RMSNorm, (1 + w), per stream
//   m      = sigmoid(up(silu(down(normed) / streams)))
//   x      = mean_s(m_s * normed_s)          the sublayer's input, [hidden]
//   inj    = 2 * sigmoid(block_inject(normed) / streams)        [streams]
// and after the sublayer's output y: hidden_s += y * inj_s. The final mixer is
// the mix with no inject weights. The reference runs these modules in BF16:
// every module output is rounded to BF16 where it is, and the arithmetic
// inside a module is fp32 (fn_hc_mix rounds at the same points).

#pragma once

#include "flash_next_internal.h"

namespace ignis::flash_next {

// x (BF16 [rows][hidden]) = the mix of `hidden` (BF16 [rows][streams * hidden]);
// `inj` (fp32 [rows][streams], the BF16-rounded injection weights) unless
// w.block_inject is null (the final mixer) or `inj` is null. With `launch_rows` (GitHub #838, heads.h's
// verify_launch_rows) in waves of at most that many rows, each the decode route's where it takes them;
// GitHub #986: or, where w.verify_launch says the load's dense matrices take a verify call in one launch,
// at Qwen4-35B-A3B's geometry with FP8 projections on a card that runs the dense matrices' verify route,
// a call of up to 64 rows, from the load's (GitHub #987, Geometry::verify_launch_from: 9 unless it names
// fewer), in one launch a product (hc_verify.h): moves bits, a row's the same in any such call.
// With `eight_bit` (GitHub #943, a prompt chunk's Batch::hc_eight_bit), a call past the decode route's
// rows (and no `launch_rows`) takes its two products on 8-bit activations in that format on every
// wave, its last one of 1..8 rows too, where hc_prompt8.h's kernels take it (Qwen4-35B-A3B's
// geometry, FP8 projections, for INT8 the weights' INT8 copies, a device fn_hc_prepare_eight_bit
// found ready); moves bits, a row's the same in any such call. A call of 8 rows or fewer keeps the
// routes before it, as the dense products' FP8 activations do. Off: the routes before it, bit for bit.
int32_t fn_hc_mix(const Geometry &g, const HcWeights &w, const void *hidden, int32_t rows, void *x,
                  float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t launch_rows = 0,
                  PromptEightBit eight_bit = PromptEightBit::Off);
std::size_t fn_hc_mix_scratch_bytes(const Geometry &g, int32_t rows);

// The decode route's norm folded into its mix_down launch (GitHub #306, the fusion study): two
// launches per mix of up to three rows instead of three, the same bits. Read when a mix is
// launched (a decode graph keeps the route it was captured with); on unless
// IGNIS_FN_HC_FUSED=0 is set at the first mix.
void fn_hc_set_decode_fused(bool on);

// For the tests (GitHub #819): off, the overlap route's (hc.cu: a mix at Flash-Next's or
// Qwen4-35B-A3B's geometry with FP8 projections, up to the decode route's rows) up launch is a plain
// launch at every width, the route a card below compute capability 9.0 runs; on (the default), a
// programmatic dependent of its down launch where the device has them, up to two rows on
// Flash-Next and three on Qwen4-35B-A3B (GitHub #823).
void fn_hc_set_overlap_dependent(bool on);

// Configures the device for the prefill route's products (GitHub #879, hc_prefill.h), once per device,
// at load and outside any capture (finish_load; a test or bench that calls the mix directly calls it
// first): where the device holds their image, a wave of 65 rows or more at Flash-Next's or
// Qwen4-35B-A3B's geometry with FP8 projections runs mix_down and mix_up with the activation and the
// reduce in their epilogues, two launches where there were four; elsewhere, or unprepared, through
// fn_linear as before. The same bits either way. GitHub #958: and the prompt waves' norm on one CTA a
// row (fn_hc_set_row_norm) takes the least shared memory, so the L1 keeps its weights; unprepared it
// runs at the device's default carveout, the same bits. `beside_copies`: the load's prompts run beside the expert
// residency's copies (it does not hold every expert), so the norm's loop and the 8-bit up product may leave
// them their SMs (hc_prompt8.h's beside_copies); the device's last prepare holds, the same bits either way.
void fn_hc_prepare(bool beside_copies = false);

// GitHub #943: configures the device for the 8-bit prompt products in `format` (hc_prompt8.h), once
// per device and format, at load and outside any capture: true when the device holds the format's
// image (FP8: the sm_120a set, and not under IGNIS_SM120A_ROUTES=0; INT8: every card), false when it
// does not (fn_hc_mix then keeps BF16 activations for that format).
bool fn_hc_prepare_eight_bit(PromptEightBit format);

// For the tests and benches (GitHub #879): off, a mix of 65 rows or more runs the prefill
// route of before -- a pending inject (fn_hc_mix_after) applied on its own first, then each wave's
// norm, its products through fn_linear, the activation and the reduce; on (the default), the pending
// inject inside each wide wave's norm and, where fn_hc_prepare found them, hc_prefill.h's products.
// The same bits either way.
void fn_hc_set_prefill_fused(bool on);

// GitHub #958: for the tests and benches: off, a prompt wave's norm runs as before, one CTA a (row,
// stream) writing the normed rows, which the 8-bit up product reads, and a pending combine on its own
// first; on (the default), one CTA a row and all its streams, y loaded once a row: on an 8-bit call's
// waves (Qwen4-35B-A3B) it also takes a pending combine inside its load (fn_hc_mix_after); on a 16-bit
// wave of 65 rows or more (either model, the prefill route's fusions on) it replaces the norm of before
// launch for launch. Either way it writes the normed rows, which the up product reads. The same bits
// either way.
void fn_hc_set_row_norm(bool on);
// GitHub #958: for the tests and benches: on, an 8-bit call's norm on one CTA a row writes each (row,
// stream)'s inverse RMS instead of the normed rows and the up product rebuilds them from the residual
// (hc_prompt8.h's Up::residual); off (the default), it writes them and the up product reads them.
// #958's timed session (RTX 5090, a 1,024-row wave): the rebuild cost the up product 4.8 us against the
// 1.5-3.5 us the norm's stores took, so it stays off; kept for the owner's review of that no-go. The
// same bits either way.
void fn_hc_set_row_norm_rebuild(bool on);
// GitHub #958, round 2: for the tests and benches: off, a prompt wave's norm on one CTA a row runs as
// above, a CTA a row; on (the default), at Qwen4-35B-A3B's hidden with the normed rows written, on a
// device fn_hc_prepare made ready, in a loop over the wave's rows (hc.cu's hc_row_norm_loop): as many
// CTAs as the SMs hold, each walking rows with its loads and stores 16 bytes wide. `ctas` (0:
// launch_plan.h's hc_row_loop_plan's) and `ahead` (-1: the plan's; 0 a row's loads at its top; 1 the
// next row into registers before this one's reductions, a measured loss kept for the owner's review; 2
// the next row's residual copied into shared memory while this one finishes) override its plan, so a
// test runs any card's. The same bits either way.
void fn_hc_set_row_norm_loop(bool on, int32_t ctas = 0, int32_t ahead = -1);
// GitHub #958, round 3: for the tests and benches: a prompt call's waves hold `rows` rows (0, the default:
// launch_plan.h's hc_mix_wave_rows for the device and the products' kernels, the most that keeps the rows'
// bytes the wave's norm moves within the card's L2 where the down product of so many rows fills the card,
// else 1,024: 1,024 on the RTX 5090, 512 on a 36-SM card of 32 MiB; at most 1,024, the scratch the load
// plans), and with `dependent_down` (the default) an 8-bit wave's down launch is the norm
// launch's programmatic dependent. The same bits either way.
void fn_hc_set_wave_plan(int32_t rows = 0, bool dependent_down = true);

// hidden_s += y * inj_s for every stream, in place, in BF16 (each product and
// each sum rounded, as the reference's bf16 ops do).
int32_t fn_hc_inject(const Geometry &g, const void *y, const float *inj, int32_t rows, void *hidden,
                     cudaStream_t stream);

// The inject a sublayer leaves for the next mix (GitHub #306, step 2): hidden_s += y * inj_s, y
// the sublayer's BF16 output -- or, with `acc`, the MoE combine's, ignis_moe_combine(acc, shared,
// x, w_gate) written to `y` first (on an 8-bit prompt call's waves combined inside the norm instead,
// `y` not written: GitHub #958). `inj` is the injection weights of the mix before the sublayer.
struct PendingInject {
  void *y = nullptr;           // BF16 [rows][hidden]
  const float *inj = nullptr;  // fp32 [rows][streams]; null: nothing pending
  int64_t *acc = nullptr;      // the combine's operands, or null for none
  const float *shared = nullptr;
  const void *x = nullptr;
  const void *w_gate = nullptr;
  bool pending() const { return inj != nullptr; }
};

// fn_hc_mix of `hidden` after `pending` is applied to it. On the fused decode route at one row
// (fusion.h's HcNorm and Inject; past it the fold loses to the launches it saves) one down launch rebuilds each stream as the inject (and the
// combine) would leave it and the up launch stores it, the combine's accumulator zeroed. Past one
// row, while Inject is on (GitHub #823): an inject with no combine rides the overlap route's down
// launch the same way up to four rows on Qwen4-35B-A3B and two on Flash-Next, and a combine and its
// inject run in one launch before the mix, up to the decode route's rows and on a verify call past them
// (`launch_rows`, GitHub #986). From 65 rows, past every
// verify round's (a prompt chunk's waves, GitHub #879), the combine runs on its own and the inject
// inside each wave's norm; on an 8-bit call (`eight_bit`, GitHub #958) the combine runs inside each
// wave's norm too, which zeroes the accumulator and does not write y (fn_hc_set_row_norm). All of it
// the same bits (x, the injection weights, the residual, the accumulator)
// as ignis_moe_combine, fn_hc_inject and fn_hc_mix one after another, which is what runs anywhere
// else. `inj` (this mix's) must not be `pending.inj`, nor `pending.y` the mix's x. `launch_rows`
// and `eight_bit`: fn_hc_mix's.
// GitHub #960 (spec #954): with `codes`, a call whose every wave runs the 8-bit products in FP8 (on the
// card's image, every wave's up launch fitting the card: hc_prompt8::codes_fit) writes x's FP8
// activations there too, ignis_image_quantize_tokens' bytes of x (Fp8Activations of hidden columns),
// for the products that read x, and sets codes->written; any other call leaves it false.
struct MixCodes {
  Fp8Activations x;
  bool written = false;
};
int32_t fn_hc_mix_after(const Geometry &g, const HcWeights &w, const PendingInject &pending, void *hidden,
                        int32_t rows, void *x, float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream,
                        int32_t launch_rows = 0, PromptEightBit eight_bit = PromptEightBit::Off,
                        MixCodes *codes = nullptr);

// `pending` applied on its own (its combine, then fn_hc_inject): before anything else reads the
// residual. Nothing pending: nothing launched.
int32_t fn_hc_flush(const Geometry &g, const PendingInject &pending, void *hidden, int32_t rows,
                    cudaStream_t stream);

// For the tests (GitHub #819): fn_hc_mix and fn_hc_mix_after on the decode route wherever the overlap
// route would run, the route it replaced there and the reference test_flash_next_hc holds it to, bit
// for bit. Nothing in the program calls them.
int32_t fn_hc_mix_without_overlap(const Geometry &g, const HcWeights &w, const void *hidden, int32_t rows, void *x,
                                  float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream);
int32_t fn_hc_mix_after_without_overlap(const Geometry &g, const HcWeights &w, const PendingInject &pending,
                                        void *hidden, int32_t rows, void *x, float *inj, ninfer::DeviceArena &scratch,
                                        cudaStream_t stream);

}  // namespace ignis::flash_next
