// ignis kernel leaf -- the switches of GitHub #306's decode fusions (OURS, ADR 0043).
//
// Each fusion merges launches of the one-lane decode round without changing a bit of what they
// compute (docs/findings/2026-10-08-flash-next-decode-fusion.md, the plan's steps 1-7). Each is on
// by default; its own environment variable set to "0" turns it off at its first read, and
// IGNIS_FN_FUSION=0 turns every one off, so a regression can be isolated without bisecting. A
// switch is read when a call is launched: a decode graph keeps the route it was captured with.
// set_fused is for the tests and benches, and wins over the environment from then on.
//
// What they reach since #580's round kernels came in with GitHub #819, without a switch of their
// own: a call whose shape one of those routes takes runs it (qsa_decode.h's QSA half, gdn_decode.h's
// GDN chain and its verify form, hc.cu's overlap route, ignis_fp8_linear.h's paired GEMV), any
// other call the routes these switches choose between. A call the GDN chain or the QSA half takes
// runs their own grouped projections whatever Gdn or Qsa say: IGNIS_FN_GDN_FUSED=0 and
// IGNIS_FN_QSA_FUSED=0 change only the calls those routes leave to gdn::run and qsa::run (prefill
// chunks of several tokens, verify calls outside their shapes, BF16 K/V, other geometries). GitHub
// #956: in a prompt chunk the same two put the projections of x on the 16-bit route in one
// tensor-core launch (prompt_groupable, fn_linear_segments), the same bits as one launch each. The
// overlap route carries the norm in its down launch, so IGNIS_FN_HC_FUSED=0 (or IGNIS_FN_FUSION=0)
// turns it off too.

#pragma once

#include <cstdint>

namespace ignis::flash_next {

enum class Fusion : int32_t {
  HcNorm,   // step 1: the HC norm inside the mix's down launch (1-3 rows)     IGNIS_FN_HC_FUSED
  Inject,   // step 2: the pending inject (and combine) in the next mix (1 row) IGNIS_FN_INJECT_FUSED
            //   and past one row (GitHub #823) the inject in the overlap route's mix, the combine with
            //   its inject in one launch
  Score,    // step 3: a round's score keys staged in 16-byte loads (#978: verify too) IGNIS_FN_SCORE_FUSED
  Gdn,      // step 4: one grouped GEMV for qkv, z, a, b; the gating in conv   IGNIS_FN_GDN_FUSED
  Route,    // step 5: the router's select inside residency's demand resolve   IGNIS_FN_ROUTE_FUSED
  Qsa,      // step 6: one grouped GEMV for q, k, v; the gate in the combine   IGNIS_FN_QSA_FUSED
  Staging,  // step 7: a round's input copies from page-locked memory          IGNIS_FN_STAGING_FUSED
            //   (an eager round's: since GitHub #836 a decode graph takes its inputs itself and
            //   queues no copy, round_inputs.h)
  kCount
};

bool fused(Fusion f);
void set_fused(Fusion f, bool on);

}  // namespace ignis::flash_next
