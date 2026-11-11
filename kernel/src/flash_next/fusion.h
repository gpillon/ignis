// ignis kernel leaf -- the switches of the Flash-Next decode round's routes (OURS, ADR 0043): GitHub
// #306's decode fusions and #580's round kernels.
//
// #306's fusions (HcNorm .. Staging) each merge launches of the one-lane decode round without
// changing a bit of what they compute (docs/findings/2026-10-08-flash-next-decode-fusion.md, the
// plan's steps 1-7). #580's routes (QsaBranch .. GdnChainVerify) take work off the critical path of
// a decode or verify call of 1 to 8 rows, bit for bit (qsa_decode.h, gdn_decode.h, hc.cu's overlap
// route). Each is on by default; its own environment variable set to "0" turns it off at its first
// read, and IGNIS_FN_FUSION=0 turns every one here off. A switch is read when a call is launched:
// a decode graph keeps the route it was captured with. set_fused is for the tests and benches, and
// wins over the environment from then on.
//
// What each switch reaches. A call the GDN chain or the QSA half takes runs their own grouped
// projections whatever Gdn or Qsa say: IGNIS_FN_GDN_FUSED=0 and IGNIS_FN_QSA_FUSED=0 change only
// the calls those routes leave to gdn::run and qsa::run (prefill chunks of several tokens, verify
// calls outside their shapes, BF16 K/V, other geometries), so a decode round only with GdnChain or
// QsaBranch off too. HcOverlap needs HcNorm: the overlap route carries the norm in its down launch,
// so IGNIS_FN_HC_FUSED=0 turns it off too. The paired FP8 GEMV (ignis_fp8_linear.h) has its own
// switch, IGNIS_FP8_GEMV_PAIRED, which IGNIS_FN_FUSION does not reach.

#pragma once

#include <cstdint>

namespace ignis::flash_next {

enum class Fusion : int32_t {
  HcNorm,   // step 1: the HC norm inside the mix's down launch (1-3 rows)     IGNIS_FN_HC_FUSED
  Inject,   // step 2: the pending inject (and combine) in the next mix (1 row) IGNIS_FN_INJECT_FUSED
  Score,    // step 3: the decode score's keys staged in 16-byte loads         IGNIS_FN_SCORE_FUSED
  Gdn,      // step 4: one grouped GEMV for qkv, z, a, b; the gating in conv   IGNIS_FN_GDN_FUSED
  Route,    // step 5: the router's select inside residency's demand resolve   IGNIS_FN_ROUTE_FUSED
  Qsa,      // step 6: one grouped GEMV for q, k, v; the gate in the combine   IGNIS_FN_QSA_FUSED
  Staging,  // step 7: a round's input copies from page-locked memory          IGNIS_FN_STAGING_FUSED
  // A decode round's QSA half on the forward's side branch (qsa_decode.h): the indexer beside
  // q/k/v, the K/V append beside the attention                                IGNIS_FN_QSA_BRANCH_FUSED
  QsaBranch,
  // A decode call's GDN core in three launches, the second and third each a programmatic
  // dependent of the one before it (gdn_decode.h)                              IGNIS_FN_GDN_CHAIN_FUSED
  GdnChain,
  // The HC mix's decode launches with every independent load at entry, the norm in the down
  // launch at 1-8 rows, at one row the up launch a programmatic dependent of the down launch
  // (hc.cu's overlap route)                                                    IGNIS_FN_HC_OVERLAP_FUSED
  HcOverlap,
  // QsaBranch's half for a verify call too (qsa_decode.h), while QsaBranch is on IGNIS_FN_QSA_BRANCH_VERIFY
  QsaBranchVerify,
  // GdnChain's chain for a verify call too, its records written as the vendored replay record writes
  // them (gdn_decode.h), while GdnChain is on                                 IGNIS_FN_GDN_CHAIN_VERIFY
  GdnChainVerify,
  kCount
};

bool fused(Fusion f);
void set_fused(Fusion f, bool on);

}  // namespace ignis::flash_next
