// ignis kernel leaf -- the Flash-Next program: its model object, its plan
// lines, and the prefill and decode drivers behind the step ABI (spec
// flash-next/04, GitHub #302, slice S1; OURS, ADR 0043).
//
// A Flash-Next load is an ignis_model whose `flash_next` member is set: the
// handle keeps the step ABI's shared pieces (its stream, the prefill scratch
// arena, the decode round's arena, the sampling staging, the decode graphs)
// and FlashNextModel holds the rest -- the bound weights, the activations,
// the MoE block's buffers, the n-gram rows' staging and a borrowed pointer to
// the load's expert residency. The program ABI entry points (step.cu,
// decode_graph.cu) dispatch here on that member; the 27B's paths are
// untouched.
//
// What a chunk and a round run is the layer sequence of
// flash_next_internal.h, over a Batch: a prefill chunk is one lane of up to
// prefill_chunk_tokens tokens, run eagerly; a decode round is 1..decode_lanes
// lanes of one token, replayed from a graph captured per width.

#pragma once

#include "draft_vocab.h"
#include "flash_next_internal.h"
#include "gpu_clock.h"
#include "kept_scores.h"
#include "mtp.h"
#include "sampled_chain.h"
#include "ngram_gate.h"
#include "prefill_graph.h"
#include "round_inputs.h"
#include "side_branch.h"

#include "ignis_model.h"
#include "ignis_moe.h"
#include "ignis_residency.h"
#include "ignis_step.h"
#include "../model_internal.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ignis_seq;

namespace ignis::flash_next {

struct Weights;
namespace verify {
struct State;
}
namespace dflash2 {
struct Drafter;
}
namespace routing_trace {
class Recorder;
}

// The decode lanes a load serves when its options name none (spec 04: three
// agents), and the most it may name: the MoE decode route's and the GDN
// per-lane forms' widest call, within the step ABI's own bound.
inline constexpr uint32_t kDefaultDecodeLanes = 3;
uint32_t max_decode_lanes();

// GitHub #856: the measurement switch IGNIS_FN_FIXED_SLOTS, read at each load
// (process_environment.h): unset or `1`, a load whose expert residency holds
// every expert reads its fixed slot tables with no residency step; `0` runs the
// step there as an offloaded load does, the comparison a measurement needs.
// Throws std::invalid_argument, naming the variable, on any other value.
bool fixed_slots_switch();

// GitHub #931: the measurement switch IGNIS_FN_INDEXER_MMA, read at each load
// (process_environment.h): unset or `1`, a load's prompt chunks score the QSA
// indexer's blocks on the tensor cores (Batch::indexer_mma); `0`, on the CUDA
// cores as before, the comparison a measurement of the route needs. A card
// below compute capability 12.0 scores on the CUDA cores whatever it says
// (finish_load, the full-rate rule: kernel/src/full_rate.h), as it attends one
// row at a time whatever IGNIS_FN_PROMPT_UNION says. Throws
// std::invalid_argument, naming the variable, on any other value.
bool indexer_mma_switch();

// GitHub #943: the measurement switch IGNIS_PREFILL_HC_ACTIVATIONS, read at each load of
// Qwen4-35B-A3B (process_environment.h): unset (Follow), the load option prefill_hc_activations
// decides the hyper-connection mixes' prompt products (GitHub #944; ignis_model.h's enum
// ignis_prefill_hc_activations, whose zeroed FOLLOW takes the 8-bit dense route's activations);
// `bf16`, BF16 whatever the options; `fp8` or `int8`, that format whatever they (hc_prompt8.h), so
// each piece is measured alone. Throws std::invalid_argument, naming the variable, on any other
// value.
enum class HcActivations { Follow, Bf16, Fp8, Int8 };
HcActivations hc_activations_switch();

// GitHub #939: how a load's NVFP4 routed experts run prompt rows, read at each load from two
// switches (process_environment.h). IGNIS_NVFP4_PROMPT_SCALES: unset or `static`, the layer's
// static activation scales; `token`, each row's own (ignis_moe.h). IGNIS_NVFP4_PROMPT_KERNEL, a
// measurement switch: unset or `mma`, the tensor-core kernel; `reference`, #847's reference
// kernels, the oracle served. Each throws std::invalid_argument, naming the variable, on any other
// value.
struct Nvfp4Prompt {
  bool static_scales = true;
  bool reference = false;
};
Nvfp4Prompt nvfp4_prompt_switches();

// GitHub #949: the measurement switch IGNIS_FN_PROMPT_UNION, read at each load
// of a model that runs the Union form (heads.h reads_prompt_union): unset (-1),
// the load option prefill_attention_pairs decides (its AUTO the card's plan,
// PromptForm::Union's pair walk or one row at a time, never the Rows form);
// `0`, one row at a time, the bits of before (the grouped forms' oracle); `2`,
// the pairs; `4` or `8`, the Rows form (qsa_sparse.h PromptForm::Rows, GitHub
// #949's no-go, held for the owner's review), whatever the card or the
// option, so one card measures another's. A card below compute capability 12.0
// attends one row at a time whatever it says (finish_load, the full-rate rule).
// GitHub #932's IGNIS_FN_PROMPT_PAIRS is its `2`. Throws std::invalid_argument,
// naming the variable, on any other value.
int32_t prompt_union_switch();

// GitHub #949: the rows a load's listed prompt calls attend together (Batch::prompt_union_rows) from the load
// option (enum ignis_prefill_attention_pairs), the switch above (-1 unset) and the full-rate rule (`full_rate`):
// 0 off the rule, else the switch's value where set, else the option's (the card's plan for AUTO).
int32_t prompt_union_rows_for(uint32_t option, int32_t union_switch, bool full_rate);

// Every device reservation a Flash-Next load makes beside its weights (ADR
// 0030), computed once from the load's arguments and allocated exactly.
struct Sizes {
  std::size_t prefill_scratch = 0;  // one chunk's peak over the layer's ops
  std::size_t decode_scratch = 0;   // one round's, at decode_lanes
  std::size_t activations = 0;      // residual, x, y, injections, ids, slots, positions, n-gram rows
  std::size_t moe = 0;              // ignis_moe_plan's total and a second router line (the lookahead)
  std::size_t sampling_logits = 0;  // [IGNIS_DECODE_MAX_BATCH][vocab] BF16
  std::size_t sampling_workspace = 0;
  std::size_t verify = 0;           // the verify round's buffers (verify.h), 0 without speculation
  std::size_t drafter = 0;          // GitHub #814: a DFlash2 load's round buffers (dflash2.h), else 0
  std::size_t int8_copies = 0;      // GitHub #943: the mixes' INT8 copies (int8_prompt.h), 0 unless they run INT8
};

struct FlashNextModel {
  Geometry g;
  std::unique_ptr<Weights> weights;
  int32_t kv_format = 0;
  uint32_t prefill_chunk_tokens = 0;
  uint32_t max_context_tokens = 0;
  uint32_t decode_lanes = 0;
  ninfer::ops::RopeFrequencies rope{};
  // Borrowed: the caller's residency outlives the model (ignis_model.h).
  ignis_residency *residency = nullptr;
  // GitHub #846: the expert kernel entries the routed experts' slot tables run on, and the MTP
  // head's (ignis_moe.h's IGNIS_MOE_FORMAT_*), by their records' expert format (fn_moe_experts).
  uint32_t expert_format = IGNIS_MOE_FORMAT_TRELLIS;
  uint32_t mtp_expert_format = IGNIS_MOE_FORMAT_TRELLIS;
  // GitHub #940: the routed experts' prefill route (ignis_moe.h's IGNIS_MOE_PREFILL_*), chosen at
  // bind (moe_prefill_route in program.cu): the MoE workspace of every call but the MTP head's.
  uint32_t moe_prefill_route = IGNIS_MOE_PREFILL_F16;
  // GitHub #847: each layer's static activation scales, the NVFP4 routed experts' prompt rows
  // quantized by them (fn_moe_experts); one per layer, or none: an NVFP4 load without them is
  // refused at bind (fn_expert_format_refusal). Copied at bind from the load options'
  // nvfp4_activation_scales, as the checkpoint stores them.
  std::vector<ignis_moe_nvfp4_scales> nvfp4_scales;
  // GitHub #939: an NVFP4 load's prompt rows, the switches read at bind (nvfp4_prompt_switches).
  Nvfp4Prompt nvfp4_prompt;
  // GitHub #856: set by finish_load when the residency's slot tables are fixed
  // (ignis_residency_slots_fixed) and IGNIS_FN_FIXED_SLOTS does not turn it off: every call's
  // MoE then reads them with the router's own selection and runs no residency step.
  bool fixed_slots = false;
  // GitHub #855: under the measurement switch IGNIS_ROUTING_TRACE=<dir> (routing_trace.h), the
  // recorder of every plain decode round's routing and the page-locked block its forward copies each
  // layer's selection and lookahead logits into; both null when the variable is unset. Such a load
  // runs its rounds eagerly, never from a captured graph.
  std::unique_ptr<routing_trace::Recorder> routing_trace;
  std::unique_ptr<ninfer::PinnedHostBuffer> routing_block;
  // Speculation (spec flash-next/07): the load's backend (enum ignis_speculative_backend), its
  // draft tokens and row budget, and the verify round's buffers (verify.h; null without).
  int32_t speculative_backend = 0;
  uint32_t draft_tokens = 0;
  uint32_t draft_row_budget = 0;
  std::unique_ptr<verify::State> verify;
  // The decode route's widest call: a round's lanes, or a verify round's rows (verify::decode_rows).
  uint32_t decode_rows = 0;
  // GitHub #1006 (spec #997): the stamps of the columns of the handle's `sampling_decode_logits`, one
  // a column, which a repair reads a draw's kept scores against (kept_scores.h); sized by finish_load.
  KeptColumns kept_columns;
  // An MTP load's head (spec flash-next/07 phase D): its weights, its expert slot table (host until
  // the load uploads it), and the tokens of the entries a call writes (I32 [rows]).
  std::unique_ptr<MtpWeights> mtp;
  std::vector<ignis_moe_slot> mtp_slot_table;
  std::unique_ptr<ninfer::DeviceBuffer> mtp_slots;
  std::unique_ptr<ninfer::DeviceBuffer> mtp_tokens;
  // GitHub #814: a DFlash2 load's drafter (dflash2.h; its weights are the handle's `dflash2`), null
  // on every other load, which then taps nothing and reserves nothing for it.
  std::unique_ptr<dflash2::Drafter> dflash2;
  // GitHub #829: the drafter's head on the model's draft vocabulary (draft_vocab.h): its ids as the
  // load named them (bind_model), then its state (finish_load); null drafts over the whole head.
  std::vector<int32_t> draft_vocab_ids;
  bool draft_vocab_context = false;
  std::unique_ptr<draft_vocab::Vocab> draft_vocab;
  // GitHub #833: how an MTP load on a draft vocabulary stops its head's chain (ignis_model.h's
  // mtp_chain_*), all 0 drafting the whole window every round.
  mtp::MtpChain mtp_chain;
  // GitHub #976: the sampled draft on that chain (ignis_model.h's draft_rule and drafter_*).
  sampled_chain::Rule draft_rule;
  // GitHub #880: a Qwen4-35B-A3B load's prompt chunks take FP8 activations in their dense FP8
  // matrices (ignis_model.h's prefill_dense_activations; Batch::fp8_activations).
  bool prompt_fp8 = false;
  // GitHub #941: the shared expert's prompt products take them too (fn_shared_expert_fp8), unless
  // IGNIS_PREFILL_SHARED_FP8=0 holds them at BF16, the route of #880.
  bool shared_fp8 = false;
  // GitHub #960: the FP8 products of its prompt chunks read the codes their activations' producer
  // wrote (Batch::producer_codes: the GDN's gated norm, the attention's gate), unless the measurement
  // switch IGNIS_PREFILL_PRODUCER_CODES=0 keeps their passes of before: the same bytes either way. x's
  // codes come from the mixes only under `gdn` (the GDN layers' mixes: `gdn_mix_codes`) or `all` (every
  // mix: `every_mix_codes`): #960's timed session measured no gain from the up product's codes.
  bool producer_codes = true;
  bool gdn_mix_codes = false;
  bool every_mix_codes = false;
  // GitHub #942: they take INT8 activations instead, on INT8 copies of them each call converts
  // (GitHub #971; int8_prompt.h; Batch::fp8_activations carries either route), and the shared
  // expert's too (shared_int8), unless IGNIS_PREFILL_SHARED_FP8=0 holds it at BF16.
  bool prompt_int8 = false;
  bool shared_int8 = false;
  // GitHub #931: a load's prompt chunks score the indexer's blocks on the tensor cores, set by
  // finish_load from IGNIS_FN_INDEXER_MMA (Batch::indexer_mma).
  bool prompt_indexer_mma = true;
  // GitHub #943, #944: the format a Qwen4-35B-A3B load's prompt chunks take their hyper-connection
  // products in (Batch::hc_eight_bit, flash_next_internal.h's hc_prompt_format), whether a code named it
  // (a card without its image then refuses the load; one FOLLOW or AUTO brings keeps BF16 there), and
  // whether that code was IGNIS_PREFILL_HC_ACTIVATIONS's rather than the load option's.
  PromptEightBit prompt_hc = PromptEightBit::Off;
  bool prompt_hc_named = false;
  bool prompt_hc_by_switch = false;
  // GitHub #949: the rows a load's listed prompt calls attend together (Batch::prompt_union_rows), set by
  // finish_load from IGNIS_FN_PROMPT_UNION, the load option prefill_attention_pairs and the card's plan on
  // a load that reads them; 0, one at a time.
  int32_t prompt_union_rows = 0;
  // The load option prefill_attention_pairs (enum ignis_prefill_attention_pairs), kept by the bind.
  uint32_t prompt_pairs_option = IGNIS_PREFILL_ATTENTION_PAIRS_AUTO;
  // GitHub #933, #926: a load's prompt chunks run the GDN prefill's prepare on the tensor cores
  // (gdn_prefill.h Products::TensorCores) where they take ignis's own GDN prefill: set by finish_load
  // on a card the full-rate rule leaves their fp32 accumulator to (full_rate.h), the CUDA cores' form, the
  // 27B's, elsewhere (Batch::gdn_prefill_tensor_cores). The full-rate rule also leaves
  // prompt_indexer_mma and prompt_union_rows off on such a card.
  bool prompt_gdn_tensor_cores = false;
  Sizes sizes;
  // GitHub #934 (ADR 0113): the solo read's loan. On a load whose residency names the solo read's
  // block, the widths its buffers are carved at -- the prefill chunk (`narrow_tokens`), and the
  // solo width (`solo_tokens`, the load's prefill_chunk_tokens) while a wider span runs -- and the
  // block (ignis_residency_solo_block); all 0 on any other load, whose buffers are its own.
  // `prefill_chunk_tokens` is then the width they are carved at now (carve_solo).
  uint32_t narrow_tokens = 0;
  uint32_t solo_tokens = 0;
  void *solo_base = nullptr;
  uint64_t solo_narrow_bytes = 0;
  uint64_t solo_wide_bytes = 0;

  // The rows every activation buffer holds: a chunk's, or a round's widest call.
  int32_t rows() const;

  // Activations, token-major (flash_next_internal.h), each at a stable
  // address so a captured round reads and writes the same bytes on replay.
  std::unique_ptr<ninfer::DeviceBuffer> residual;    // BF16 [rows][streams * hidden]
  std::unique_ptr<ninfer::DeviceBuffer> x;           // BF16 [rows][hidden]: a sublayer's input
  std::unique_ptr<ninfer::DeviceBuffer> y;           // BF16 [rows][hidden]: its output
  std::unique_ptr<ninfer::DeviceBuffer> injections;  // fp32 [2][rows][streams]: two mixes' (forward)
  // A call's inputs, staged by the host before the forward: token ids
  // [rows], each lane's slot and first position [lanes], and the n-gram
  // table rows [rows][ngram_heads][ngram_row_bytes].
  std::unique_ptr<ninfer::DeviceBuffer> token_ids;
  std::unique_ptr<ninfer::DeviceBuffer> slots;
  std::unique_ptr<ninfer::DeviceBuffer> positions;
  std::unique_ptr<ninfer::DeviceBuffer> ngram_rows;
  // A decode round's inputs on the host, page-locked (GitHub #306, step 7): its copies to the
  // buffers above are then queued without a staging pass through the driver's own.
  std::unique_ptr<ninfer::PinnedHostBuffer> round_inputs;
  // GitHub #836: the same inputs in mapped memory, which a decode graph captured with them takes
  // itself (round_inputs.h), at the same offsets; and whether the decode graphs hold that take.
  MappedInputs mapped_inputs;
  bool graphs_take_inputs = false;
  // And a verify round's pass and commit theirs, from a block of their own (speculative.cu).
  MappedInputs verify_mapped_inputs;
  bool verify_graphs_take_inputs = false;
  // The MoE block (kern's ignis_moe.h): its workspace and routed
  // accumulator, this layer's router outputs and the next layer's (the
  // lookahead residency ranks), and the shared expert's buffers.
  std::unique_ptr<ninfer::DeviceBuffer> moe_workspace;
  std::unique_ptr<ninfer::DeviceBuffer> moe_acc;
  std::unique_ptr<ninfer::DeviceBuffer> router_ids;
  std::unique_ptr<ninfer::DeviceBuffer> router_weights;
  std::unique_ptr<ninfer::DeviceBuffer> router_logits;
  std::unique_ptr<ninfer::DeviceBuffer> lookahead_ids;
  std::unique_ptr<ninfer::DeviceBuffer> lookahead_weights;
  std::unique_ptr<ninfer::DeviceBuffer> lookahead_logits;
  std::unique_ptr<ninfer::DeviceBuffer> shared_h;
  std::unique_ptr<ninfer::DeviceBuffer> shared_out;
  // GitHub #941: the shared expert's FP8 activations' workspace (shared_fp8_bytes); null unless
  // shared_fp8.
  std::unique_ptr<ninfer::DeviceBuffer> shared_fp8_workspace;
  // GitHub #943: the mixes' INT8 copies (Sizes::int8_copies; HcWeights' mix_*_int8 point into it), on
  // the plan's trellis_dense line; null unless the mixes run INT8. GitHub #971: the dense matrices'
  // and the shared expert's copies are their calls' own, in the prefill scratch and in the shared
  // expert's INT8 workspace (shared_int8_bytes), which is shared_fp8_workspace.
  std::unique_ptr<ninfer::DeviceBuffer> int8_copies;
  // GitHub #557: a vision load's embedding pool -- its bytes and whether it is in mapped host
  // memory (the vision residency), allocated by finish_load as the handle's `vision_pool`
  // (model_internal.h, the 27B's) -- and a round's rope deltas (I32 [decode_lanes], staged with
  // the positions, read by the round graphs at this stable address). GitHub #558 (ADR 0087): a
  // vision load reserves nothing a text load does not. The rope deltas sit after the positions
  // in `positions`' own 256-byte reservation; a prefill chunk's three axes and media rows are
  // carved, per chunk, from the decode graph scratch, idle while a chunk runs (prefill_vision_
  // inputs_bytes); the verify round's axis records live at the prefill scratch's base, idle
  // while a round runs (verify::State::axis_record_words). Null without vision.
  uint64_t vision_pool_bytes = 0;
  bool vision_pool_host = false;
  int32_t *rope_deltas = nullptr;
  bool vision() const { return vision_pool_bytes != 0; }
  // Recorded on residency's lookahead branch once the lookahead router has read `x`; the
  // layer's stream waits on it before the next sublayer's mix rewrites `x`.
  cudaEvent_t lookahead_read = nullptr;
  // The shared expert's branch: forked from the layer's stream after the MoE mix, joined before
  // the combine.
  SideBranch shared_branch;
  // GitHub #811: how long the GPU has worked, under IGNIS_ROUND_TIMING=1.
  GpuClock gpu_clock;
  // GitHub #820: the round graphs' n-gram gate (ngram_gate.h): its mapped block, made by the first
  // capture, and whether the graphs hold it.
  NgramGate ngram_gate;
  // GitHub #837: a deferred prefill's rows (ignis_program_prefill_deferred), which its first chunk's
  // forward asks for at the n-gram layer, after the launches before it: the span's source and the
  // host block its fill writes, set by program_prefill for that chunk alone and taken (cleared) by
  // the forward; and the page-locked block the chunk's rows go to the card from, made by the first
  // deferred span.
  // GitHub #951: a graphed chunk's (`after_launch`) are filled after its launch, the forward under
  // its capture gating them (`gated`) at late_gate.
  struct LateRows {
    const ignis_ngram_rows_source *source = nullptr;
    uint8_t *host = nullptr;
    std::size_t span_bytes = 0;
    std::size_t chunk_bytes = 0;
    bool after_launch = false;
    bool gated = false;
    // Filled already (before a fresh exec's first launch), and how: a run after a launch that
    // failed takes them from the page-locked block instead of filling again.
    bool filled = false;
    std::string fill_error;
  };
  LateRows late_rows;
  std::unique_ptr<ninfer::PinnedHostBuffer> late_rows_pinned;
  // GitHub #1020: the page-locked block an attention readout's layers copy their scores to
  // (attention_readout.h), made at the first prefill that names one and kept; none before.
  std::unique_ptr<ninfer::PinnedHostBuffer> readout_staging;
  // GitHub #951: the host block a span of one chunk's fill writes, made with the page-locked one.
  std::unique_ptr<uint8_t[]> late_rows_host;
  LateRowsGate late_gate;
  // GitHub #878: a chunk of the full prefill width with no media, no rope delta and no drafter
  // taps runs its forward as one graph captured for it (prefill_graph.h), on from the load.
  PrefillGraphs prefill_graphs;
  // GitHub #951: the program's calls (prefills and rounds), so a chunk's graph readied ahead serves
  // the next call alone (PrefillGraphs::Key::calls).
  uint64_t program_calls = 0;

  // The lane-state views of the pool the decode graphs were captured
  // against (a replay reads these addresses): one indexer section per
  // attention layer, and the n-gram conv state.
  const ignis_seq_pool *captured_pool = nullptr;

  FlashNextModel();
  ~FlashNextModel();
};

// Binds a Flash-Next load's weights and checks every option and geometry it
// runs, allocating nothing: the half of a load ignis_model_plan_reservations
// shares. `rope_scaling` is the load's rotary table (ADR 0059), already read
// off `options` and refused by name if it builds none (validate_and_bind,
// model.cu). `vision_pool_bytes` is a vision load's embedding pool, already
// floored and rounded to whole pages there (0 without vision), in mapped host
// memory when `vision_pool_host`. Null and *error on any refusal.
std::unique_ptr<FlashNextModel> bind_model(const ignis_bound_tensor *tensors, uint64_t count,
                                           const ignis_topology &topology, uint32_t prefill_chunk_tokens,
                                           uint32_t max_context_tokens, int32_t kv_format,
                                           const ignis_model_load_options *options, const RopeScaling &rope_scaling,
                                           uint64_t vision_pool_bytes, bool vision_pool_host, std::string *error);

// The load's plan lines, from a bound model.
ignis_model_reservations reservations(const FlashNextModel &fn);
// What a loaded model holds, read off its buffers (ignis_model_stats).
ignis_model_reservations reserved(const ignis_model &model);

// GitHub #934 (ADR 0113): a buffer carve_solo carves in the residency's solo read's block, and its
// bytes at the width the program is carved at now (prefill_chunk_tokens).
struct SoloBuffer {
  std::unique_ptr<ninfer::DeviceBuffer> *buffer;
  std::size_t bytes;
};

// The buffers that follow the chunk's width, in carve_solo's order, the one list it carves and the
// model's destructor lets go of (views into the block, which the residency frees): those the same at
// every width first; an MTP load's head's two among them.
std::vector<SoloBuffer> solo_buffers(FlashNextModel &fn);

// GitHub #934 (ADR 0113): the activations, the MoE block and the call scratch carved over the
// residency's solo read's block at `width` -- the load's prefill chunk (`narrow_tokens`), or its
// solo width while a wider span runs -- each where a load at that width allocates it, and
// `prefill_chunk_tokens` set to it. The lanes' slots and positions and the MTP head's slot table
// come first, the same bytes at every width, so their addresses and contents stay; the narrow
// carve's other addresses are the load's too, which captured rounds read. The MoE workspace and its
// accumulator are zeroed on `stream` (a carve at the other width wrote over them), the device not
// prepared again. 0, or -1 and *error when the buffers pass the block's bytes for that width.
int32_t carve_solo(ignis_model &model, FlashNextModel &fn, uint32_t width, cudaStream_t stream, std::string *error);
// GitHub #951: carve_solo's addresses alone, with no device work (the memsets): what a forward
// captured for a call at `width` reads on the host, for a prompt chunk's graph readied ahead across
// the loan's take. 0, or -1 and *error.
int32_t carve_buffers(ignis_model &model, FlashNextModel &fn, uint32_t width, std::string *error);

// GitHub #934 (ADR 0113): the solo read's loan taken for a call that needs the program's buffers at
// the solo width -- a span wider than the chunk, a media encode past the chunk's scratch: its lent
// slots handed back from the expert cache (ignis_residency_take_solo) and the buffers carved over it
// (carve_solo). 0 on a load with no loan, which takes nothing; or -1 and *error.
int32_t take_solo_loan(ignis_model &model, cudaStream_t stream, std::string *error);

// GitHub #934: the loan given back when that call ends, however it ended, before any lane is
// decode-ready: the buffers carved at the chunk again, at the addresses the captured rounds read, and
// the loan lent to the expert cache again (ignis_residency_lend_solo). 0, or -1 and *error.
int32_t return_solo_loan(ignis_model &model, cudaStream_t stream, std::string *error);

// Allocates every reservation and prepares the device (the MoE ops, the FP8
// linear). `model` carries the bound FlashNextModel. 0, or -1 and *error.
int32_t finish_load(ignis_model &model, std::string *error);

// The step ABI, for a model with `flash_next` set. Errors go to the step
// ABI's channel (ignis_step_last_error).
// GitHub #837: `source` (ignis_program_prefill_deferred, or null) gives the span's n-gram rows in
// place of `options->ngram_rows`, asked for once by the first chunk's forward at the n-gram layer.
int32_t program_prefill(ignis_model *model, ignis_seq_pool *pool, ignis_seq *seq, const int32_t *token_ids,
                        uint64_t num_tokens, uint64_t start_position, const ignis_sampling_params *sampling,
                        const ignis_prefill_options *options, float *out_logits,
                        const ignis_ngram_rows_source *source = nullptr);
// GitHub #820: `source` (ignis_program_decode_deferred, or null) gives the round's n-gram rows in
// place of `options->ngram_rows`: after the graph's launch when the graphs hold the n-gram gate,
// before the staging copies otherwise.
int32_t program_decode(ignis_model *model, ignis_seq_pool *pool, ignis_seq *const *sequences,
                       uint64_t batch_size, const ignis_sampling_params *sampling, int32_t *out_token_ids,
                       const ignis_decode_options *options, const ignis_ngram_rows_source *source = nullptr);
// Captures a round's graph per width 1..decode_lanes; never fails a width
// for good (it stays eager). *error names the last width that failed.
int32_t capture_decode_graphs(ignis_model *model, ignis_seq_pool *pool, uint32_t *out_ready_mask,
                              std::string *error);

// The program's steps the verify round (speculative.cu) shares.
// The lanes' state sections the ops read, from the pool a call runs on.
struct Views {
  std::vector<IndexerLayerState> indexer;
  Context ctx;
};
Views views_of(const FlashNextModel &fn, ignis_seq_pool *pool);
// The KV positions a decode round's indexer and attention are sized for.
int32_t decode_max_visible(const FlashNextModel &fn);
// The call's whole forward to the final residual: embed (and, GitHub #557, the `media` runs over
// their rows' embeddings, in every stream; MediaRun is embed_head.h's), every layer. `phase` is
// residency's.
int32_t forward(FlashNextModel &fn, const Context &ctx, const Batch &batch, uint32_t phase,
                ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error,
                const std::vector<MediaRun> *media = nullptr);
// Every per-layer frontier of the sequence moves with its program frontier.
void advance_frontiers(ignis_seq *seq, uint32_t tokens);
// The MTP head's entries for a call's rows (spec flash-next/07): entry r from the stack the trunk
// (or the head's previous step) left in the residual and tokens[r] (DEVICE), at the batch's
// positions, in the head's own attention section; S' is left in the residual. GitHub #564:
// `media` (or null) the runs of vision columns over the entries whose token is an image
// placeholder, each embedding the column the trunk took for it (mtp::combine). GitHub #833: with
// `last` (DEVICE [lanes], a verify round's committed counts), only each lane's last committed entry
// runs past the attention: S' is left in the residual's first `batch.lanes` rows (mtp::layer).
int32_t mtp_entries(FlashNextModel &fn, const Context &ctx, const Batch &batch, const int32_t *tokens,
                    ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error,
                    const std::vector<MediaRun> *media = nullptr, const int32_t *last = nullptr);
// GitHub #837: a prompt chunk's head entries, whose S' nothing reads (a verify round runs the head
// again on its own columns; a decode round's forward overwrites the residual): mtp_entries' combine,
// then only the writes to the head's section (mtp::keys), which it leaves as mtp_entries does. The
// residual is left as the combine leaves it.
int32_t mtp_prompt_entries(FlashNextModel &fn, const Context &ctx, const Batch &batch, const int32_t *tokens,
                           ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error,
                           const std::vector<MediaRun> *media = nullptr);

// The verify round (spec flash-next/07, speculative.cu): ignis_program_decode with a speculative
// window on a load with one, after program_decode's own checks. `source` as program_decode's: every
// column's rows, after the pass's launch when its graphs hold the n-gram gate.
int32_t program_verify(ignis_model *model, ignis_seq_pool *pool, ignis_seq *const *sequences,
                       uint64_t batch_size, const ignis_sampling_params *sampling, int32_t *out_token_ids,
                       const ignis_decode_options *options, const ignis_ngram_rows_source *source = nullptr);
// Its pass and commit graphs per width that verifies; a width that fails stays eager.
int32_t capture_verify_graphs(ignis_model *model, ignis_seq_pool *pool, std::string *error);
// ignis_program_stats' verify_graph_ready_mask.
uint32_t verify_ready_mask(const ignis_model &model);

}  // namespace ignis::flash_next
