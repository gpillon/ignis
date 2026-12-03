//! GPU coverage for the load's VRAM plan (GitHub #210, ADR 0030): what the
//! leaf says a load will reserve, asked before the weights are on the device,
//! is to the byte what the loaded model and pool then hold -- every workspace,
//! every lane's state, the retained slots and the KV arena.
//!
//! Run at the Makefile's serving shape (262K hq-e8-2b, DFlash2 with a
//! 7-token window, vision), where every line is nonzero. Its own test binary:
//! it materializes the artifact, and the card fits one at a time.

#![cfg(feature = "cuda")]

use std::path::Path;
use std::sync::Arc;

use ignis_artifact::{CudaDevice, Reader, bind_model_scope_27b_with, materialize};
use ignis_core::gpu_profile;
use ignis_core::lane_lines::lane_lines;
use ignis_core::{DraftRule, DrafterSampling, ExceptionWeights, KvFormat, KvGeometry, N_DECODE_LANES, Speculation, SpeculativeBackend, Vision, VisionResidency, model_load};
use ignis_runtime::{CudaLeaf, CudaLeafConfig, Model, ReservedBytes};

const ARTIFACT: &str = r"F:\ai\q38\ninfer-models\qwen3_8_27b_nvfp4full-v2.ninfer";
const MAX_CONTEXT: u32 = 262_144;

/// One retained image at the serving shape (hq-e8-2b, DFlash2), as the host
/// block packs it: 196,880,384 bytes of slot state and the hq residual
/// window's 35,651,648 rounded up to the packed image's 256-byte section
/// alignment (35,651,840).
const HOST_IMAGE_BYTES: u64 = 232_532_224;
/// One slot's hq residual window.
const HQ_WINDOW_BYTES: u64 = 35_651_648;

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_planned_reservations_are_what_the_load_holds() {
    planned_reservations_are_held(ExceptionWeights::Bf16);
}

/// GitHub #341: the same with the BF16 exception tensors held in FP8 -- the
/// plan reads their conversions' format and bytes off the binder's plan, the
/// load off the materialized views, and the two lay out the same arenas.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_planned_reservations_are_what_an_fp8_exceptions_load_holds() {
    planned_reservations_are_held(ExceptionWeights::Fp8);
}

fn planned_reservations_are_held(exceptions: ExceptionWeights) {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let speculation = Speculation::new(SpeculativeBackend::Dflash2, 7).expect("dflash2-7");
    // The tower and the pool on the device (ADR 0075's `device`), where the
    // media embedding is a VRAM line of its own.
    let vision = Vision::new(ignis_core::DEFAULT_VISION_MAX_TOKENS)
        .expect("default envelope")
        .with_residency(VisionResidency::Device);
    let scope = model_load::model_scope(Some(speculation), Some(vision), exceptions);
    let (plan, handles) =
        bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));

    // One full context of pages: every line is exercised, and the pool stays
    // small enough to sit beside a desktop.
    let pages = MAX_CONTEXT.div_ceil(64);
    let page_bytes = KvFormat::HqE8_2b.page_bytes(KvGeometry::qwen38_27b());
    let config = CudaLeafConfig {
        max_context_tokens: MAX_CONTEXT,
        kv_format: KvFormat::HqE8_2b,
        kv_pool_bytes: u64::from(pages) * page_bytes,
        speculation: Some(speculation),
        vision: Some(vision),
        // GitHub #211: device retained slots are a line of their own; the
        // host ones (GitHub #281) are host memory beside the plan.
        retained_device_slots: 2,
        retained_host_slots: 3,
        ..CudaLeafConfig::default()
    };
    // Planned before any device memory exists, as the server does.
    let planned = config
        .plan_reservations(&reader, &plan, &handles)
        .unwrap_or_else(|e| panic!("plan the reservations: {e}"));
    let kv_arena = config.kv_pool_arena_bytes(pages).unwrap_or_else(|e| panic!("plan the pool: {e}"));
    for (line, bytes) in [
        ("workspace", planned.reserved.workspace),
        ("media_embedding", planned.reserved.media_embedding),
        ("sampling", planned.reserved.sampling),
        ("decode_graph", planned.reserved.decode_graph),
        ("verify_round", planned.reserved.verify_round),
        ("drafter_round", planned.reserved.drafter_round),
        ("lane_state", planned.reserved.lane_state),
        ("retained_slots", planned.reserved.retained_slots),
        // GitHub #257: an hq-e8-2b load keeps the residual window.
        ("hq_residual_window", planned.reserved.hq_residual_window),
    ] {
        assert!(bytes > 0, "{line} is planned at 0 bytes on a load that reserves it");
    }
    assert!(
        kv_arena > u64::from(pages) * page_bytes,
        "the KV arena carries its block tables beside the pages"
    );
    assert_eq!(planned.retained_host_bytes, 3 * HOST_IMAGE_BYTES, "one packed image per host slot");
    assert_eq!(
        planned.reserved.hq_residual_window,
        (N_DECODE_LANES as u64 + 2) * HQ_WINDOW_BYTES,
        "the residual window is the lanes' and the device slots', never a host slot's"
    );

    let mut device = match CudaDevice::create(0) {
        Ok(device) => device,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                return;
            }
            unreachable!();
        }
    };
    let artifact = match materialize(&reader, &plan, &mut device, None) {
        Ok(artifact) => artifact,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("materialize: {e}")) {
                return;
            }
            unreachable!();
        }
    };
    // GitHub #213: KV-RAM is one arena pinned at the load, so a leaf without
    // one refuses every spill. A gibibyte costs this load nothing it notices
    // and keeps a leg that starts spilling from failing for the wrong reason.
    let leaf = CudaLeaf::new(device, reader, artifact, handles, config)
        .with_kv_ram_arena(1024 * 1024 * 1024)
        .unwrap_or_else(|e| panic!("pin KV-RAM: {e}"));
    let model = Arc::new(Model::load(Arc::new(leaf)).unwrap_or_else(|e| panic!("model load: {e:?}")));
    let stats = model.stats().unwrap_or_else(|e| panic!("stats: {e:?}"));
    assert_eq!(stats.kv_page_count, pages);
    assert_eq!(
        stats.reserved,
        ReservedBytes {
            kv_pool: kv_arena,
            ..planned.reserved
        },
        "the load holds what its plan laid out"
    );
}

/// GitHub #624: a 27B load with vision and the MTP head binds both scopes
/// under each vision residency and holds to the byte what its plan laid out;
/// under `host` the media embedding is no VRAM line. What vision adds to the
/// head's own lines is its rows' rotation: one I32 a column of the widest
/// round (64 columns at 8 lanes and a 7-token window, 256 bytes aligned) beside
/// the rounds' rotation positions (8 lanes' I32s), and a multimodal chunk's
/// three axes a row in the prefill (inside the encoder-sized arena here); a
/// text-only MTP load plans no media embedding, no rotation and no encoder.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn an_mtp_load_with_vision_holds_its_plan_under_each_residency_and_a_text_one_plans_nothing_for_vision() {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let speculation = Speculation::new(SpeculativeBackend::Mtp, 7).expect("mtp-7");
    let cfg = ignis_core::compute::ModelConfig::qwen38_27b();
    let pages = MAX_CONTEXT.div_ceil(64);
    let page_bytes =
        KvFormat::HqE8_2b.page_bytes(ignis_core::seq::kv_geometry(&cfg, Some(SpeculativeBackend::Mtp)));
    let config = |vision: Option<Vision>| CudaLeafConfig {
        max_context_tokens: MAX_CONTEXT,
        kv_format: KvFormat::HqE8_2b,
        kv_pool_bytes: u64::from(pages) * page_bytes,
        speculation: Some(speculation),
        vision,
        retained_device_slots: 2,
        retained_host_slots: 0,
        ..CudaLeafConfig::default()
    };
    // The leaf's plan alone, of a load with `speculation` and `vision`.
    let plan_of = |speculation: Speculation, vision: Option<Vision>| {
        let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
        let (plan, handles) =
            bind_model_scope_27b_with(&reader, model_load::model_scope(Some(speculation), vision, ExceptionWeights::Bf16))
                .unwrap_or_else(|e| panic!("bind ({speculation:?}, {vision:?}): {e}"));
        CudaLeafConfig { speculation: Some(speculation), ..config(vision) }
            .plan_reservations(&reader, &plan, &handles)
            .unwrap_or_else(|e| panic!("plan ({speculation:?}, {vision:?}): {e}"))
            .reserved
    };
    let text = plan_of(speculation, None);
    assert_eq!(text.media_embedding, 0, "a text-only MTP load plans no media embedding");
    // What vision adds to a DFlash2 load's round line: its rotation positions.
    let dflash2 = Speculation::new(SpeculativeBackend::Dflash2, 7).expect("dflash2-7");
    let device_vision = Vision::new(ignis_core::DEFAULT_VISION_MAX_TOKENS).expect("default envelope");
    let dflash2_vision = plan_of(dflash2, Some(device_vision)).decode_graph - plan_of(dflash2, None).decode_graph;
    eprintln!("vision adds {dflash2_vision} B to a DFlash2 load's decode_graph line");
    // The prefill's three axes a row, where the prefill sizes the arena: a
    // 4,096-token chunk is past the item-bounded encoder (the 16,384-token
    // item the processor lets through), so the head's workspace beside the
    // verify substrate's is its prefill line on a vision load, the CPU's.
    let bounded = device_vision.with_item_max_tokens(16_384);
    let wide = |speculation: Speculation| {
        let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
        let (plan, handles) =
            bind_model_scope_27b_with(&reader, model_load::model_scope(Some(speculation), Some(bounded), ExceptionWeights::Bf16))
                .unwrap_or_else(|e| panic!("bind ({speculation:?}): {e}"));
        CudaLeafConfig { speculation: Some(speculation), prefill_chunk_tokens: 4096, ..config(Some(bounded)) }
            .plan_reservations(&reader, &plan, &handles)
            .unwrap_or_else(|e| panic!("plan ({speculation:?}) at a 4,096-token chunk: {e}"))
            .reserved
            .workspace
    };
    let substrate = Speculation::new(SpeculativeBackend::VerifyOnly, 7).expect("verify-only-7");
    assert_eq!(
        wide(speculation) - wide(substrate),
        speculation.prefill_scratch_bytes(4096, true),
        "a vision load's head prefill line, three rotation axes a row, as the CPU states it"
    );
    for residency in [VisionResidency::Device, VisionResidency::Host] {
        let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
        let vision = Vision::new(ignis_core::DEFAULT_VISION_MAX_TOKENS)
            .expect("default envelope")
            .with_residency(residency);
        let scope = model_load::model_scope(Some(speculation), Some(vision), ExceptionWeights::Bf16);
        let (plan, handles) =
            bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind the head and vision: {e}"));
        let config = config(Some(vision));
        let planned = config
            .plan_reservations(&reader, &plan, &handles)
            .unwrap_or_else(|e| panic!("plan ({residency:?}): {e}"));
        let kv_arena = config.kv_pool_arena_bytes(pages).unwrap_or_else(|e| panic!("plan the pool: {e}"));
        eprintln!("{residency:?}: planned {:#?}", planned.reserved);
        assert_eq!(
            planned.reserved.media_embedding == 0,
            residency == VisionResidency::Host,
            "{residency:?}: the media embedding is a VRAM line under device alone"
        );
        assert_eq!(planned.reserved.drafter_round, 0, "the head has no drafter round");
        assert_eq!(
            planned.reserved.decode_graph - text.decode_graph,
            dflash2_vision + 256,
            "{residency:?}: what vision adds to a DFlash2 load's rounds, and the head's rotation beside its 64 columns"
        );
        assert!(planned.reserved.workspace >= text.workspace, "{residency:?}: the encoder's arena holds the prefill's");
        assert_eq!(
            (planned.reserved.lane_state, planned.reserved.retained_slots, planned.reserved.hq_residual_window),
            (text.lane_state, text.retained_slots, text.hq_residual_window),
            "{residency:?}: vision moves none of the head's state lines"
        );

        let mut device = match CudaDevice::create(0) {
            Ok(device) => device,
            Err(e) => {
                if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                    return;
                }
                unreachable!();
            }
        };
        let artifact = match materialize(&reader, &plan, &mut device, None) {
            Ok(artifact) => artifact,
            Err(e) => {
                if gpu_profile::skip_or_fail(&format!("materialize: {e}")) {
                    return;
                }
                unreachable!();
            }
        };
        let leaf = CudaLeaf::new(device, reader, artifact, handles, config)
            .with_kv_ram_arena(1024 * 1024 * 1024)
            .unwrap_or_else(|e| panic!("pin KV-RAM: {e}"));
        let model = Arc::new(Model::load(Arc::new(leaf)).unwrap_or_else(|e| panic!("model load ({residency:?}): {e:?}")));
        let stats = model.stats().unwrap_or_else(|e| panic!("stats: {e:?}"));
        assert_eq!(stats.kv_page_count, pages);
        assert_eq!(
            stats.reserved,
            ReservedBytes { kv_pool: kv_arena, ..planned.reserved },
            "{residency:?}: the load holds what its plan laid out"
        );
    }
}

/// GitHub #281: a load at the server's defaults keeps no retained slot in
/// VRAM -- the `retained_slots` line is 0 and the residual window is the
/// lanes' alone -- and sixteen in the pinned host block. Asked of the leaf's
/// plan only, so nothing here touches the device.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_default_retained_slots_are_on_the_host() {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let speculation = Speculation::new(SpeculativeBackend::Dflash2, 7).expect("dflash2-7");
    let scope = model_load::model_scope(Some(speculation), None, ExceptionWeights::Bf16);
    let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
    let config = CudaLeafConfig {
        max_context_tokens: MAX_CONTEXT,
        kv_format: KvFormat::HqE8_2b,
        speculation: Some(speculation),
        ..CudaLeafConfig::default()
    };
    let planned = config
        .plan_reservations(&reader, &plan, &handles)
        .unwrap_or_else(|e| panic!("plan the reservations: {e}"));
    assert_eq!(planned.reserved.retained_slots, 0, "no retained slot in VRAM by default");
    assert_eq!(
        planned.reserved.hq_residual_window,
        N_DECODE_LANES as u64 * HQ_WINDOW_BYTES,
        "the lanes' window alone"
    );
    assert_eq!(
        planned.retained_host_bytes,
        u64::from(ignis_runtime::DEFAULT_RETAINED_HOST_SLOTS) * HOST_IMAGE_BYTES,
        "the default host slots, one packed image each"
    );
}

/// GitHub #212: the prefill scratch and the vision encoder's workspace are one
/// arena sized for the larger of the two, not two arenas added up. Asked of
/// the leaf's plan only, so nothing here touches the device.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_vision_encoder_workspace_is_the_prefill_scratch_not_beside_it() {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let speculation = Speculation::new(SpeculativeBackend::Dflash2, 7).expect("dflash2-7");
    // The device residency (ADR 0075's `device`): its workspace has no staging
    // ring, and its media embedding is a VRAM line.
    let vision = Vision::new(ignis_core::DEFAULT_VISION_MAX_TOKENS)
        .expect("default envelope")
        .with_residency(VisionResidency::Device);
    let reserved_as = |prefill_chunk_tokens: u32, max_context_tokens: u32, vision: Option<Vision>, exceptions| {
        let scope = model_load::model_scope(Some(speculation), vision, exceptions);
        let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
        let config = CudaLeafConfig {
            max_context_tokens,
            kv_format: KvFormat::HqE8_2b,
            prefill_chunk_tokens,
            speculation: Some(speculation),
            vision,
            ..CudaLeafConfig::default()
        };
        config
            .plan_reservations(&reader, &plan, &handles)
            .unwrap_or_else(|e| panic!("plan the reservations: {e}"))
            .reserved
    };
    let reserved = |prefill_chunk_tokens: u32, max_context_tokens: u32, vision: Option<Vision>| {
        reserved_as(prefill_chunk_tokens, max_context_tokens, vision, ExceptionWeights::Bf16)
    };

    // The serving context, where the encoder's 32,768-token workspace is the
    // larger: the chunk width moves a text load's scratch and not a vision
    // load's. Added up, both would move by the same amount.
    let text = reserved(1024, MAX_CONTEXT, None);
    let narrow_text = reserved(128, MAX_CONTEXT, None);
    let with_vision = reserved(1024, MAX_CONTEXT, Some(vision));
    let narrow_with_vision = reserved(128, MAX_CONTEXT, Some(vision));
    eprintln!(
        "workspace: text {} (128-token chunk {}), vision {} (128-token chunk {})",
        text.workspace, narrow_text.workspace, with_vision.workspace, narrow_with_vision.workspace
    );
    assert!(narrow_text.workspace < text.workspace, "the chunk width sizes a text load's scratch");
    assert!(with_vision.workspace > text.workspace, "the encoder's workspace is the larger here");
    assert_eq!(with_vision.workspace, narrow_with_vision.workspace, "one arena, sized by the encoder alone");
    // For each of the 384 heads a set may name, its packed result (8 bytes,
    // GitHub #263) and its four neighbour scores (16 bytes, GitHub #264).
    const HEAD_SET_BYTES: u64 = 16 * 24 * (8 + 16);
    // GitHub #275 (ADR 0041), #278 (ADR 0042): the served artifact is
    // calibrated for `locate`, so every load of it -- text or vision --
    // reserves a text readout's room over `LOCATE_WINDOW_KEYS`, the widest
    // span one reading reads: one f32 per key (rounded to the arena's
    // 256-byte alignment), the head set's buffers, and 32 whole rows.
    let text_keys = u64::from(ignis_core::locate::calibration(ignis_core::ArtifactHash::from_bytes(reader.content_hash()))
        .expect("the served artifact is calibrated for locate")
        .window_keys);
    let aligned = |bytes: u64| bytes.div_ceil(256) * 256;
    let text_scores = aligned(text_keys * 4);
    let text_room = text_scores + HEAD_SET_BYTES + aligned(32 * text_keys * 4);
    assert_eq!(text_room, 26_409_216, "200,000 keys: 800,000 B of scores, 9,216 of set results, 25,600,000 of rows");

    // A text load reserves its layers' prefill scratch and the text
    // readout's room beside it. GitHub #335 (ADR 0061): without the prompt
    // planes that scratch is 461,427,968 B, where the plan logged
    // 1,481,902,336 at these options on 2026-09-17.
    assert_eq!(text.workspace, 461_427_968 + text_room);
    assert_eq!(text.media_embedding, 0);
    assert!(with_vision.media_embedding > 0, "the media embedding keeps its own reservation");

    // Where the prefill scratch is the larger, vision grows the arena by the
    // attention readout alone (GitHub #260) -- one f32 per token of an item,
    // less the text scores it shares the room with: one readout reads at a
    // time, and the head set's buffers are the text room's already.

    // The serving load's item bound: this artifact's processor lets no item
    // through past 16,384 merged tokens, and the encoder holds one at a
    // time. Sized for that, the encoder fell below the prefill scratch while
    // the prompt planes were in it; without them (GitHub #335) it is the
    // larger again, and the arena is the encoder's alone -- still far below
    // the unbounded envelope's.
    const ITEM_BOUND: u32 = 16_384;
    let bounded = reserved(1024, MAX_CONTEXT, Some(vision.with_item_max_tokens(ITEM_BOUND)));
    let narrow_bounded = reserved(128, MAX_CONTEXT, Some(vision.with_item_max_tokens(ITEM_BOUND)));
    eprintln!("workspace: vision with a {ITEM_BOUND}-token item bound {}", bounded.workspace);
    assert!(bounded.workspace > text.workspace, "the item-bounded encoder is the larger without the planes");
    assert!(bounded.workspace < with_vision.workspace, "the item bound shrinks the encoder's workspace");
    assert_eq!(bounded.workspace, narrow_bounded.workspace, "one arena, sized by the bounded encoder alone");
    assert_eq!(bounded.media_embedding, with_vision.media_embedding, "the pool keeps the envelope's floor");

    // GitHub #341: the rtx5090 profile prefills 2,048 tokens a chunk. Its text scratch is still
    // below the bounded encoder, so with vision on the wider chunk costs no byte; at 4,096 the
    // scratch passes the encoder and the arena grows.
    let wide_text = reserved(2048, MAX_CONTEXT, None);
    let wide_bounded = reserved(2048, MAX_CONTEXT, Some(vision.with_item_max_tokens(ITEM_BOUND)));
    let widest_bounded = reserved(4096, MAX_CONTEXT, Some(vision.with_item_max_tokens(ITEM_BOUND)));
    eprintln!(
        "workspace: text at a 2,048-token chunk {}, bounded vision at 2,048 {} and at 4,096 {}",
        wide_text.workspace, wide_bounded.workspace, widest_bounded.workspace
    );
    // 26,832,384 B short of the bounded encoder at 2,048, 578,540,032 B past it at 4,096 (the same
    // arena the rtx5090 profile plans at 917,504 tokens). Since the review of spec #503 the GDN
    // layer's prefill holds no conv plane (its conv writes q, k and v split, GitHub #507): at 2,048
    // the GQA layer is the larger, 14,704,384 B under the 870,055,680 the plan held before, and at
    // 4,096 the GDN layer was still, 83,886,080 B (the plane, 10,240 x 4,096 BF16) under
    // 1,578,309,632, at 1,494,423,552. Since GitHub #536 the GDN prefill runs our kernels on this
    // card too, whose workspace grows about 14.8 KB a token against the vendored op's 69.8 KB
    // (15,171,584 and 71,499,776 B at 1,024, test_model_load_trellis): at 4,096 that takes the GDN
    // layer about 225 MB down, below the GQA layer, whose scratch the arena now is, 7,290,624 B
    // under the vendored GDN layer's.
    assert_eq!(wide_text.workspace, 855_351_296 + text_room);
    assert!(wide_text.workspace < bounded.workspace, "at 2,048 the bounded encoder is still the larger");
    assert_eq!(wide_bounded.workspace, bounded.workspace, "with vision on, the 2,048 chunk is free");
    assert_eq!(widest_bounded.workspace, 1_487_132_928, "at 4,096 the text scratch is the larger");

    // GitHub #341: held in FP8, the exception tensors' prefill quantizes its
    // activations into the call's workspace (a code per input and a scale per
    // token). Printed with the bounded encoder beside it: whether the 2,048
    // chunk stays free with vision on.
    let fp8_text = reserved_as(2048, MAX_CONTEXT, None, ExceptionWeights::Fp8);
    let fp8_bounded =
        reserved_as(2048, MAX_CONTEXT, Some(vision.with_item_max_tokens(ITEM_BOUND)), ExceptionWeights::Fp8);
    eprintln!(
        "workspace with FP8 exception tensors at 2,048: text {} ({:+} B), bounded vision {}",
        fp8_text.workspace,
        fp8_text.workspace as i64 - wide_text.workspace as i64,
        fp8_bounded.workspace
    );
    // 10,108,928 B more: a 2,048-token exception call's E4M3 codes and scales (12,591,104 B at
    // K = 6,144), less the room the layer's scratch already had at that step (5,513,216 B more
    // while the GDN layer's conv plane was reserved, before the review of spec #503).
    assert_eq!(fp8_text.workspace, 865_460_224 + text_room);
    assert_eq!(fp8_bounded.workspace, bounded.workspace, "with vision on, still the encoder's arena");

    // A short context caps the envelope, and with it the item, below the
    // prefill scratch the same way -- and caps the text span too, to the
    // same 2,048 keys, so a head point's readout is the text room already.
    const SHORT_CONTEXT: u32 = 2048;
    assert_eq!(
        reserved(1024, SHORT_CONTEXT, Some(vision)).workspace,
        reserved(1024, SHORT_CONTEXT, None).workspace,
        "the prefill scratch already fits the encoder, and the text room a head point's readout"
    );
}

/// GitHub #336 (spec 27b-16gb/04 acceptance 1): every line that scales with
/// the round follows the load's decode lanes, and at eight lanes the plan is
/// main 75210360's to the byte. Two shapes: a 27B load of 917,504 tokens of
/// hq-e8-2b, DFlash2 at 7, vision with the processor's 16,384-token item
/// bound and 2,048-token chunks (the `rtx5090` profile's shape when main
/// 75210360 planned it, a sample here: the profile asks 1,048,576 tokens at
/// 15 drafts) and a 262,144-token text
/// load at 1,024; two device and sixteen host retained slots on both, so
/// the lines the lanes do not move are there to stay put. Asked of the
/// leaf's plan only, so nothing here touches the device.
///
/// At 1, 2 and 8 lanes the leaf plans, to the byte, what
/// `ignis_core::lane_lines` computes on the CPU -- sampling, the verify and
/// the drafter's rounds, the lanes' state and the hq residual window -- which
/// `cargo test` holds to main's eight-lane bytes and PIANO-VRAM's per-lane
/// costs. The decode round is the kernel's alone (that module's doc says
/// why): pinned here at one and two lanes, and exactly affine in them --
/// ~10.27 MB a lane beside 1,024 bytes, and vision's rope positions -- so the
/// four round lines are ~35.4 MB a lane beside ~33.6 MB that does not move
/// (the drafter's 32 MiB allowance and its fixed buffers): PIANO-VRAM's
/// "~35 MB a lane + 34 MB fixed" at DFlash2 7, fitted on 39 measured plans.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_round_lines_follow_the_loads_lanes() {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let speculation = Speculation::new(SpeculativeBackend::Dflash2, 7).expect("dflash2-7");
    // What main planned is the device residency's (ADR 0075's `device`).
    let vision = Vision::new(ignis_core::DEFAULT_VISION_MAX_TOKENS)
        .expect("default envelope")
        .with_item_max_tokens(16_384)
        .with_residency(VisionResidency::Device);
    let topology = ignis_core::ModelConfig::qwen38_27b();

    // What main planned at eight lanes, and the decode round at one and two.
    struct Shape {
        label: &'static str,
        max_context_tokens: u32,
        prefill_chunk_tokens: u32,
        vision: Option<Vision>,
        main: ReservedBytes,
        decode_graph: [u64; 2],
    }
    let main = |workspace, media_embedding, decode_graph, verify_round| ReservedBytes {
        workspace,
        // GitHub #339: the served artifact's body is NVFP4.
        trellis_workspace: 0,
        // GitHub #509: and runs the fused prefill.
        trellis_dense: 0,
        // GitHub #650: set per shape below.
        tma_descriptors: 0,
        media_embedding,
        sampling: 4_623_344,
        decode_graph,
        verify_round,
        drafter_round: 78_027_552,
        // GitHub #714: a 7-draft load holds no mixed graph.
        mixed_graphs: 0,
        lane_state: 1_575_043_072,
        retained_slots: 393_760_768,
        hq_residual_window: 356_516_480,
        kv_pool: 0,
    };
    // GitHub #650: on Windows the NVFP4 body's 247 W4A4 TMA products (the 64
    // layers' four parents less the nine exception tensors) keep a 512-byte
    // descriptor slot at each width the route takes up to the chunk: five at
    // 2,048 tokens, one at 1,024. Linux passes the descriptors by value.
    let descriptor_slots = |widths: u64| if cfg!(windows) { 247 * widths * 512 } else { 0 };
    let shapes = [
        Shape {
            label: "rtx5090",
            max_context_tokens: 917_504,
            prefill_chunk_tokens: 2048,
            vision: Some(vision),
            main: ReservedBytes { tma_descriptors: descriptor_slots(5), ..main(908_592_896, 335_544_320, 82_125_920, 152_139_488) },
            decode_graph: [10_266_636, 20_532_248],
        },
        Shape {
            label: "text262k",
            max_context_tokens: 262_144,
            prefill_chunk_tokens: 1024,
            vision: None,
            main: ReservedBytes { tma_descriptors: descriptor_slots(1), ..main(487_837_184, 0, 82_125_888, 152_139_232) },
            decode_graph: [10_266_632, 20_532_240],
        },
    ];
    for shape in &shapes {
        let scope = model_load::model_scope(Some(speculation), shape.vision, ExceptionWeights::Bf16);
        let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
        let planned_at = |lanes: u32| {
            let config = CudaLeafConfig {
                max_context_tokens: shape.max_context_tokens,
                kv_format: KvFormat::HqE8_2b,
                slot_count: lanes,
                prefill_chunk_tokens: shape.prefill_chunk_tokens,
                speculation: Some(speculation),
                vision: shape.vision,
                retained_device_slots: 2,
                retained_host_slots: 16,
                ..CudaLeafConfig::default()
            };
            config.plan_reservations(&reader, &plan, &handles).unwrap_or_else(|e| panic!("plan at {lanes} lanes: {e}"))
        };
        let eight = planned_at(N_DECODE_LANES as u32);
        assert_eq!(eight.reserved, shape.main, "{}: eight lanes are main's plan to the byte", shape.label);
        assert_eq!(eight.retained_host_bytes, 16 * HOST_IMAGE_BYTES, "{}", shape.label);

        let [decode_one, decode_two] = shape.decode_graph;
        let mut rounds = Vec::new();
        for (lanes, decode_graph) in [(1, decode_one), (2, decode_two), (8, shape.main.decode_graph)] {
            let at = planned_at(lanes).reserved;
            let lines = lane_lines(&topology, KvFormat::HqE8_2b, Some(speculation), shape.vision.is_some(), lanes, 2);
            assert_eq!(
                at,
                ReservedBytes {
                    sampling: lines.sampling,
                    decode_graph,
                    verify_round: lines.verify_round,
                    drafter_round: lines.drafter_round,
                    lane_state: lines.lane_state,
                    hq_residual_window: lines.hq_residual_window,
                    ..shape.main
                },
                "{} at {lanes} lanes: the CPU's lines, and the workspace, the media pool and the retained slots stay put",
                shape.label
            );
            rounds.push(at.sampling + at.decode_graph + at.verify_round + at.drafter_round);
        }
        assert_eq!(
            shape.main.decode_graph,
            decode_one + 7 * (decode_two - decode_one),
            "{}: the decode round is one lane and seven more of the step from one to two",
            shape.label
        );
        let (per_lane, fixed) = (rounds[1] - rounds[0], 2 * rounds[0] - rounds[1]);
        assert!(per_lane.abs_diff(35_000_000) <= 500_000, "{}: the round lines cost {per_lane} B a lane", shape.label);
        assert!(fixed.abs_diff(34_000_000) <= 500_000, "{}: {fixed} B of round lines do not move", shape.label);
    }
}

/// GitHub #576 (ADR 0090): under the sampled draft the drafter's line also
/// holds its distribution from the draw to the accept, on both sides of the
/// plan: the leaf's plan is the CPU's line at 1, 2 and 8 lanes, the fixed
/// draft's plus 896 bytes a lane (16 candidates' ids and probabilities at 7
/// drafts), and no other line moves. Asked of the leaf's plan only, so
/// nothing here touches the device.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_sampled_draft_keeps_its_draws_on_the_drafters_line() {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let fixed = Speculation::new(SpeculativeBackend::Dflash2, 7).expect("dflash2-7");
    let sampled = fixed.with_draft_rule(DraftRule::Sampled, DrafterSampling::default());
    let topology = ignis_core::ModelConfig::qwen38_27b();
    let scope = model_load::model_scope(Some(sampled), None, ExceptionWeights::Bf16);
    let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
    let planned = |speculation: Speculation, lanes: u32| {
        let config = CudaLeafConfig {
            max_context_tokens: 262_144,
            kv_format: KvFormat::HqE8_2b,
            slot_count: lanes,
            prefill_chunk_tokens: 1024,
            speculation: Some(speculation),
            retained_device_slots: 2,
            retained_host_slots: 16,
            ..CudaLeafConfig::default()
        };
        config.plan_reservations(&reader, &plan, &handles).unwrap_or_else(|e| panic!("plan at {lanes} lanes: {e}")).reserved
    };
    for lanes in [1, 2, N_DECODE_LANES as u32] {
        let (at_fixed, at_sampled) = (planned(fixed, lanes), planned(sampled, lanes));
        let lines = lane_lines(&topology, KvFormat::HqE8_2b, Some(sampled), false, lanes, 2);
        assert_eq!(at_sampled.drafter_round, lines.drafter_round, "{lanes} lanes: the leaf's drafter line is the CPU's");
        assert_eq!(at_sampled.drafter_round - at_fixed.drafter_round, 896 * u64::from(lanes), "{lanes} lanes: the draws");
        assert_eq!(ReservedBytes { drafter_round: at_fixed.drafter_round, ..at_sampled }, at_fixed, "{lanes} lanes: another line moved");
    }
}

/// GitHub #687: a DFlash2 load past seven drafts holds two round shapes on one
/// set of buffers, and the leaf's plan for it is the CPU's lines
/// (`ignis_core::lane_lines`) at the windows' ends and one between and at 1,
/// 2, 4, 5 and 8 lanes: the verify round's and the drafter's lines, which hold
/// both shapes, and sampling, the lanes' state and the hq window, which do
/// not move. Against the plan of the same load at seven drafts, no line moves
/// but those two and the decode round's scratch, which holds the extended
/// round's traversal, and at eight lanes, where both shapes are 64 columns,
/// not that one either. The decode round's line has no CPU mirror (its
/// routes are the body's, `ignis_core::lane_lines`'s header), so it is held
/// where the leaf's sizing makes it exact without one: a one-lane load sizes
/// the extended traversal at two lanes, as a two-lane load does, so the two
/// loads' lines differ by one lane's token staging and (GitHub #778) the
/// extended attention's second lane in one pass ([`ONE_PASS_GROWTH`]). Each
/// delta is printed: the configuration reference quotes them. Asked of the
/// leaf's plan only, so nothing here touches the device.
///
/// GitHub #714 (spec #711): and with mixed rounds asked
/// ([`MIXED_ROUNDS`]`=1`), the leaf's `mixed_graphs` line is the CPU's
/// (`ignis_core::lane_lines::mixed_graphs`) at each of those lanes and at 0,
/// 1 and 2 device retained slots -- the twelve mixes' graphs at 15 drafts
/// and eight lanes, (1,1)'s alone at two lanes beside one retained slot, none
/// at two lanes without one, at one lane, or at 8 and 12 drafts -- and no
/// other line moves; with the switch unset (GitHub #715) a load under the
/// shape policy `mixed` plans the same line and one under `aggregate` or `all`
/// none. The line
/// prints in bytes and in the KV pages it takes from a pool the budget sizes
/// (at most, rounded up): the configuration reference and the profiles page
/// quote them.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_two_shape_loads_round_lines_are_the_cpus_at_every_lanes_count() {
    let path = Path::new(ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let at_window = |window: u32| {
        Speculation::new(SpeculativeBackend::Dflash2, window)
            .unwrap_or_else(|e| panic!("dflash2-{window}: {e}"))
            .with_draft_rule(DraftRule::Sampled, DrafterSampling::default())
    };
    let seven = at_window(7);
    let topology = ignis_core::ModelConfig::qwen38_27b();
    let scope = model_load::model_scope(Some(seven), None, ExceptionWeights::Bf16);
    let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
    let planned_with = |speculation: Speculation, lanes: u32, retained_device_slots: u32| {
        let config = CudaLeafConfig {
            max_context_tokens: 262_144,
            kv_format: KvFormat::HqE8_2b,
            slot_count: lanes,
            prefill_chunk_tokens: 1024,
            speculation: Some(speculation),
            retained_device_slots,
            retained_host_slots: 16,
            ..CudaLeafConfig::default()
        };
        config.plan_reservations(&reader, &plan, &handles).unwrap_or_else(|e| panic!("plan at {lanes} lanes: {e}")).reserved
    };
    let planned = |speculation: Speculation, lanes: u32| planned_with(speculation, lanes, 2);
    // GitHub #714: the mixed graphs, asked by the switch the plan reads.
    let page_bytes =
        KvFormat::HqE8_2b.page_bytes(ignis_core::seq::kv_geometry(&topology, Some(SpeculativeBackend::Dflash2)));
    let _switch = MIXED_ROUNDS_HELD.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let asking = |asked: bool| {
        // SAFETY (test-only): the leaf reads the switch on this thread, during the plan, and no
        // other test of this binary sets it while [`MIXED_ROUNDS_HELD`] is held.
        unsafe {
            if asked {
                std::env::set_var(MIXED_ROUNDS, "1");
            } else {
                std::env::remove_var(MIXED_ROUNDS);
            }
        }
    };
    for window in [8, 12, 15] {
        let wide = at_window(window);
        for lanes in [1, 2, 4, 5, N_DECODE_LANES as u32] {
            for retained in [0, 1, 2] {
                let unasked = planned_with(wide, lanes, retained);
                asking(true);
                let asked = planned_with(wide, lanes, retained);
                asking(false);
                let mirror = ignis_core::lane_lines::mixed_graphs(Some(wide), true, lanes, retained, ignis_artifact::Body27b::Nvfp4);
                let what = format!("{window} drafts at {lanes} lanes and {retained} device retained slots");
                assert_eq!(unasked.mixed_graphs, 0, "{what}: no mixed graph unasked");
                assert_eq!(asked.mixed_graphs, mirror.bytes, "{what}: the leaf's mixed graphs line is the CPU's {:?}", mirror.mixes);
                // GitHub #715: with the switch unset the shape policy asks: `mixed` plans the same
                // line, `all` (and `aggregate`, `wide`'s own, above) none.
                for policy in [ignis_core::ShapePolicy::Mixed, ignis_core::ShapePolicy::All] {
                    let by_policy = wide.with_shape_policy(policy, ignis_core::ShapeEstimate::default());
                    let asks = ignis_core::lane_lines::mixed_rounds_asked(None, Some(by_policy));
                    assert_eq!(
                        planned_with(by_policy, lanes, retained),
                        if asks { asked } else { unasked },
                        "{what}: the shape policy `{}`",
                        policy.as_str()
                    );
                }
                assert_eq!(ReservedBytes { mixed_graphs: 0, ..asked }, unasked, "{what}: another line moved with the mixed graphs");
                if !mirror.mixes.is_empty() {
                    println!(
                        "vram_plan_gpu: {what}: the mixed graphs of {} mixes {:?}: {} B, at most {} KV pages of {page_bytes} B",
                        mirror.mixes.len(),
                        mirror.mixes,
                        asked.mixed_graphs,
                        asked.mixed_graphs.div_ceil(page_bytes)
                    );
                }
            }
        }
    }
    assert_eq!(
        ignis_core::lane_lines::mixed_graphs(Some(at_window(15)), true, N_DECODE_LANES as u32, 0, ignis_artifact::Body27b::Nvfp4).mixes.len(),
        12,
        "the `rtx5090` profile's lanes hold every mix"
    );
    for window in [8, 12, 15] {
        let wide = at_window(window);
        let mut decode_round = std::collections::BTreeMap::new();
        for lanes in [1, 2, 4, 5, N_DECODE_LANES as u32] {
            let (at, base) = (planned(wide, lanes), planned(seven, lanes));
            decode_round.insert(lanes, at.decode_graph);
            let lines = lane_lines(&topology, KvFormat::HqE8_2b, Some(wide), false, lanes, 2);
            let what = format!("{window} drafts at {lanes} lanes");
            assert_eq!(at.verify_round, lines.verify_round, "{what}: the leaf's verify line is the CPU's");
            assert_eq!(at.drafter_round, lines.drafter_round, "{what}: the leaf's drafter line is the CPU's");
            assert_eq!(
                (at.sampling, at.lane_state, at.hq_residual_window),
                (lines.sampling, lines.lane_state, lines.hq_residual_window),
                "{what}: the lines that hold no round shape"
            );
            assert_eq!(
                ReservedBytes { verify_round: base.verify_round, drafter_round: base.drafter_round, decode_graph: base.decode_graph, ..at },
                base,
                "{what}: a line moved from the seven-draft load's that holds no round shape"
            );
            assert!(at.decode_graph >= base.decode_graph, "{what}: the decode round's scratch holds the base shape");
            if lanes == N_DECODE_LANES as u32 {
                assert_eq!(at.decode_graph, base.decode_graph, "{what}: both shapes are 64 columns");
            }
            println!(
                "vram_plan_gpu: {what}: past the seven-draft load, verify +{} B, drafter +{} B, decode round +{} B",
                at.verify_round - base.verify_round,
                at.drafter_round - base.drafter_round,
                at.decode_graph - base.decode_graph
            );
        }
        let (_, at_one, at_two) = one_pass_growth(window);
        assert_eq!(
            decode_round[&2] - decode_round[&1],
            DECODE_TOKEN_STAGING_WORDS * 4 + at_two - at_one,
            "{window} drafts: one lane's decode round holds the two-lane extended traversal, a two-lane load's, and one lane's token ids \
             and slot, and the one pass's attention at one lane"
        );
    }
}

/// GitHub #714: the switch that asks for the mixed rounds' graphs, read at the
/// plan (and at the load and its capture), and the lock a test holds while it
/// sets it: the tests of this binary may run on threads side by side, and
/// every plan at 15 drafts reads the process's environment.
const MIXED_ROUNDS: &str = "IGNIS_MIXED_ROUNDS";
static MIXED_ROUNDS_HELD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A decode round's token staging a lane (`decode_graph_token_ids` and
/// `decode_graph_slots`, `kernel/src/model.cu`), in 4-byte words: a load with
/// vision stages each lane's rope position too.
const DECODE_TOKEN_STAGING_WORDS: u64 = 2;

/// GitHub #778: what an extended round's attention in one pass, both chunks'
/// partials and the band at once (`kernel/include/ignis_gqa_workspace.h`),
/// adds to the decode round's line over the chunk loop's one chunk at a time,
/// at each window past 7 and at one and at two lanes, on either body at the
/// 85 splits a context past about 41K keys gives (the 262,144 and 1,048,576
/// tokens these tests plan): (window, one lane, two lanes). At one lane, whose
/// extended traversal is sized at two lanes, the chunk loop's chunk of two
/// lanes already holds the one pass's call of one lane, but for 33,024 B at 16
/// columns; at two lanes the one pass holds the second chunk's partials beside
/// the first's, 1,060,800 B a column a lane, and its band. At eight lanes,
/// where both shapes are 64 columns, the line does not move.
const ONE_PASS_GROWTH: [(u32, u64, u64); 3] = [(8, 0, 2_187_520), (12, 0, 10_673_920), (15, 33_024, 17_038_592)];

fn one_pass_growth(window: u32) -> (u32, u64, u64) {
    *ONE_PASS_GROWTH.iter().find(|&&(w, _, _)| w == window).unwrap_or_else(|| panic!("no one-pass growth at {window} drafts"))
}

/// GitHub #695: the trellis body the 16 GB and 24 GB profiles load.
const TRELLIS_ARTIFACT: &str = r"F:\ai\q38\ninfer-models\qwen3_8_27b_trellis_sc30-v2.ninfer";

/// GitHub #695: a two-shape load of the trellis body at each profile's own
/// shape -- `rtx-16gb`'s 262,144 tokens, 1,024-token chunk and 2 lanes,
/// `rtx-24gb`'s 1,048,576, 2,048 and 8 lanes with 2 device retained slots,
/// vision on in host memory as both have it -- plans the CPU's lines
/// (`ignis_core::lane_lines`) at windows of 8, 12 and 15: the verify round's
/// and the drafter's lines, which hold both shapes, and sampling, the lanes'
/// state and the hq window, which do not move. Against the plan of the same
/// load at seven drafts, no line moves but those two and the decode round's
/// scratch: the trellis workspace does not, whose head's widest call is the
/// span-logits block's 32 columns at 2 lanes and 64 columns at 8 at either
/// window. The decode round's scratch has no CPU mirror (the body's routes
/// size it, `ignis_core::lane_lines`'s header): at `rtx-16gb`'s 2 lanes,
/// where the extended traversal is the larger, its delta is pinned to the
/// leaf's measured figures, 165,888 B a column of the traversal past the base
/// one's 16 (2,654,208 B at 15 drafts, as #695 measured, and at 8 and 12 what
/// that load's measured totals leave past the CPU's verify and drafter
/// lines) and (GitHub #778) the extended attention in one pass
/// ([`ONE_PASS_GROWTH`]), and a one-lane load's line to the two-lane load's,
/// which sizes the same traversal, less one lane's token staging and the one
/// pass's second lane. Each delta prints in bytes
/// and in the KV pages it takes from a pool the budget sizes (at most,
/// rounded up) before it is held: the configuration reference and the
/// profiles page quote them. Asked of the leaf's plan only, so nothing here
/// touches the device but the trellis op's own queries.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_two_shape_trellis_loads_round_lines_are_the_cpus_at_the_profiles_lanes() {
    let path = Path::new(TRELLIS_ARTIFACT);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {TRELLIS_ARTIFACT}")) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let at_window = |window: u32| {
        Speculation::new(SpeculativeBackend::Dflash2, window)
            .unwrap_or_else(|e| panic!("dflash2-{window}: {e}"))
            .with_draft_rule(DraftRule::Sampled, DrafterSampling::default())
    };
    let seven = at_window(7);
    let topology = ignis_core::ModelConfig::qwen38_27b();
    let page_bytes =
        KvFormat::HqE8_2b.page_bytes(ignis_core::seq::kv_geometry(&topology, Some(SpeculativeBackend::Dflash2)));
    struct Profile {
        label: &'static str,
        max_context_tokens: u32,
        prefill_chunk_tokens: u32,
        lanes: u32,
        vision: Vision,
        retained_device_slots: u32,
    }
    let host = |max_tokens: u32| Vision::new(max_tokens).expect("an envelope").with_residency(VisionResidency::Host);
    let profiles = [
        Profile {
            label: "rtx-16gb",
            max_context_tokens: 262_144,
            prefill_chunk_tokens: 1024,
            lanes: 2,
            vision: host(4096),
            retained_device_slots: 0,
        },
        Profile {
            label: "rtx-24gb",
            max_context_tokens: 1_048_576,
            prefill_chunk_tokens: 2048,
            lanes: N_DECODE_LANES as u32,
            vision: host(ignis_core::DEFAULT_VISION_MAX_TOKENS),
            retained_device_slots: 2,
        },
    ];
    for profile in &profiles {
        let scope = model_load::model_scope(Some(seven), Some(profile.vision), ExceptionWeights::Bf16);
        let (plan, handles) = bind_model_scope_27b_with(&reader, scope).unwrap_or_else(|e| panic!("bind: {e}"));
        let planned_at = |speculation: Speculation, lanes: u32| {
            let config = CudaLeafConfig {
                max_context_tokens: profile.max_context_tokens,
                kv_format: KvFormat::HqE8_2b,
                slot_count: lanes,
                prefill_chunk_tokens: profile.prefill_chunk_tokens,
                speculation: Some(speculation),
                vision: Some(profile.vision),
                retained_device_slots: profile.retained_device_slots,
                ..CudaLeafConfig::default()
            };
            config
                .plan_reservations(&reader, &plan, &handles)
                .unwrap_or_else(|e| panic!("{}: plan at {} drafts: {e}", profile.label, speculation.draft_tokens()))
                .reserved
        };
        let planned = |speculation: Speculation| planned_at(speculation, profile.lanes);
        let base = planned(seven);
        assert!(base.trellis_workspace > 0, "{}: a trellis body plans its workspace", profile.label);
        // GitHub #714, #720: the trellis body plans the mixed graphs the CPU does when asked: none at
        // `rtx-16gb`'s 2 lanes and no device retained slot, all twelve at `rtx-24gb`'s 8.
        let asked = {
            let _switch = MIXED_ROUNDS_HELD.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY (test-only): as in the NVFP4 body's test, under the same lock.
            unsafe { std::env::set_var(MIXED_ROUNDS, "1") };
            let asked = planned(at_window(15));
            unsafe { std::env::remove_var(MIXED_ROUNDS) };
            asked
        };
        let mirror = ignis_core::lane_lines::mixed_graphs(
            Some(at_window(15)),
            true,
            profile.lanes,
            profile.retained_device_slots,
            ignis_artifact::Body27b::Trellis,
        );
        assert_eq!(asked.mixed_graphs, mirror.bytes, "{}: the trellis body's mixed graphs", profile.label);
        let want = if profile.lanes == 2 { 0 } else { ignis_core::lane_lines::MIXES.len() };
        assert_eq!(mirror.mixes.len(), want, "{}: the mixes the trellis body's plan holds", profile.label);
        for (window, two_lane_traversal) in [(8, 331_776), (12, 1_658_880), (15, 2_654_208)] {
            let (_, one_pass_at_one, one_pass_at_two) = one_pass_growth(window);
            let wide = at_window(window);
            let at = planned(wide);
            let lines = lane_lines(&topology, KvFormat::HqE8_2b, Some(wide), true, profile.lanes, profile.retained_device_slots);
            let what = format!("{}: {window} drafts at {} lanes", profile.label, profile.lanes);
            assert_eq!(at.verify_round, lines.verify_round, "{what}: the leaf's verify line is the CPU's");
            assert_eq!(at.drafter_round, lines.drafter_round, "{what}: the leaf's drafter line is the CPU's");
            assert_eq!(
                (at.sampling, at.lane_state, at.hq_residual_window),
                (lines.sampling, lines.lane_state, lines.hq_residual_window),
                "{what}: the lines that hold no round shape"
            );
            assert_eq!(
                ReservedBytes { verify_round: base.verify_round, drafter_round: base.drafter_round, decode_graph: base.decode_graph, ..at },
                base,
                "{what}: a line moved from the seven-draft load's that holds no round shape (the trellis workspace among them)"
            );
            assert!(at.decode_graph >= base.decode_graph, "{what}: the decode round's scratch holds the base shape");
            if profile.lanes == N_DECODE_LANES as u32 {
                assert_eq!(at.decode_graph, base.decode_graph, "{what}: both shapes are 64 columns");
            }
            let delta = (at.verify_round - base.verify_round) + (at.drafter_round - base.drafter_round) + (at.decode_graph - base.decode_graph);
            println!(
                "vram_plan_gpu: trellis {what}: past the seven-draft load, verify +{} B, drafter +{} B, decode round +{} B: \
                 {delta} B in all, at most {} KV pages of {page_bytes} B (trellis workspace {} B both)",
                at.verify_round - base.verify_round,
                at.drafter_round - base.drafter_round,
                at.decode_graph - base.decode_graph,
                delta.div_ceil(page_bytes),
                at.trellis_workspace
            );
            if profile.lanes == 2 {
                assert_eq!(
                    at.decode_graph - base.decode_graph,
                    two_lane_traversal + one_pass_at_two,
                    "{what}: the decode round's scratch past the seven-draft load's"
                );
                assert_eq!(
                    at.decode_graph - planned_at(wide, 1).decode_graph,
                    (DECODE_TOKEN_STAGING_WORDS + 1) * 4 + one_pass_at_two - one_pass_at_one,
                    "{what}: one lane's decode round holds the two-lane extended traversal, and one lane's token ids, slot and rope position, \
                     and the one pass's attention at one lane"
                );
            }
        }
    }
}
