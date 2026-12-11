//! Flash-Next's mixture-of-experts ops in the kernel leaf (spec flash-next/02, GitHub #300):
//! the flat C ABI of `kernel/include/ignis_moe.h`, 1:1, and thin wrappers that turn its return
//! codes into `Result`s carrying the leaf's own message.
//!
//! The ops are program-side ops (ADR 0009): the Flash-Next layer program (spec 04) calls them
//! inside the leaf, and these bindings exist for Rust-side tests and tools that drive them
//! directly. Every pointer argument is a device pointer the caller vouches for, so the
//! wrappers are `unsafe`; the shapes and counts they take are checked by the leaf.
//!
//! All of them are our own implementation, with no port claim (ADR 0010 / ADR 0043).

#![cfg(feature = "cuda")]

use std::ffi::CStr;
use std::os::raw::c_void;

/// A model's MoE sizes, 1:1 with `struct ignis_moe_geometry`. The ops match the whole set against
/// the ones the leaf compiled and refuse any other by name ([`check_geometry`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGeometry {
    /// The MoE block's hidden width.
    pub hidden: u32,
    /// Routed experts per layer.
    pub experts: u32,
    /// Experts the router selects per token.
    pub top_k: u32,
    /// Each expert's (and the shared expert's) intermediate width.
    pub intermediate: u32,
}

impl MoeGeometry {
    pub const FLASH_NEXT: Self = Self { hidden: 2560, experts: 512, top_k: 10, intermediate: 640 };
    pub const QWEN4_35B_A3B: Self = Self { hidden: 2048, experts: 256, top_k: 8, intermediate: 512 };
}
/// Tokens the decode route serves in one launch.
pub const DECODE_MAX_TOKENS: u32 = 8;

/// The fused gate/up expert projection, (in, out) = (hidden, 2 x intermediate).
pub const PROJ_GATE_UP: u32 = 0;
/// The down expert projection, (in, out) = (intermediate, hidden).
pub const PROJ_DOWN: u32 = 1;

/// The decode route of a workspace (`MoeWorkspace::decode_route`, `IGNIS_MOE_DECODE_*`): one
/// persistent launch of work items taken by ticket (up to 4 tokens streamed through shared
/// memory, GitHub #306), one thread-block cluster per selected expert, the ticket launch
/// before #306 whose units hold their weights in registers, or that launch's units and bits with
/// each expert's units on the tokens that selected it only (GitHub #824).
pub const DECODE_TICKETS: u32 = 0;
pub const DECODE_CLUSTERS: u32 = 1;
pub const DECODE_REGISTERS: u32 = 2;
pub const DECODE_SELECTED: u32 = 3;

/// The prefill route of a workspace (`MoeWorkspace::prefill_route`, `IGNIS_MOE_PREFILL_*`): fp16
/// operands on the f16 MMA with an fp32 accumulator, or the integer MMA with each trellis weight
/// and each rotated input in 8 bits (GitHub #825), which has its own bits; or the same integer route's
/// bits on kernels whose warps split into decoding producers and multiplying consumers (GitHub #959,
/// Qwen4-35B-A3B's set alone).
pub const PREFILL_F16: u32 = 0;
pub const PREFILL_W8A8: u32 = 1;
pub const PREFILL_W8A8_SPLIT: u32 = 2;

/// One slot-table entry, 1:1 with `struct ignis_moe_slot`: the device address of an expert
/// projection's record (flash-next-layout.md §3) and its bit width as `k2 = 2 K`. A layer's table is
/// `experts * 2` entries indexed `expert * 2 + projection`; a selected entry with a NULL
/// record traps the kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeSlot {
    pub record: *const c_void,
    pub k2: u32,
    pub reserved: u32,
}

impl MoeSlot {
    /// The entry of a projection that is not resident.
    pub const ABSENT: MoeSlot = MoeSlot { record: std::ptr::null(), k2: 0, reserved: 0 };
}

/// A MoE workspace, 1:1 with `struct ignis_moe_workspace`: its device base, the two capacities it
/// was sized for (`workspace_bytes`), and the decode route and sizes of the model instance that
/// owns it, passed to every routed-expert call.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeWorkspace {
    pub base: *mut c_void,
    pub decode_tokens: u32,
    pub prefill_tokens: u32,
    pub decode_route: u32,
    pub geometry: MoeGeometry,
    pub prefill_route: u32,
}

/// The device buffers one MoE block needs, 1:1 with `struct ignis_moe_plan`: the plan lines a
/// Flash-Next load reserves (ADR 0030), each rounded up to 256 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoePlan {
    pub workspace: u64,
    pub acc: u64,
    pub router: u64,
    pub shared: u64,
    pub total: u64,
}

/// A layer's static activation scales for its NVFP4 experts, 1:1 with `struct
/// ignis_moe_nvfp4_scales`: the checkpoint's `input_scale` of gate/up (gate's and up's are one
/// value) and of down, shared by the layer's experts (GitHub #847).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nvfp4Scales {
    pub gate_up: f32,
    pub down: f32,
}

/// 1:1 with `kernel/include/ignis_moe.h`.
pub mod ffi {
    use super::{MoeGeometry, MoePlan, MoeSlot, MoeWorkspace, Nvfp4Scales};
    use std::os::raw::{c_char, c_void};

    unsafe extern "C" {
        pub fn ignis_moe_check_geometry(geometry: *const MoeGeometry) -> i32;
        pub fn ignis_moe_record_bytes(geometry: *const MoeGeometry, projection: u32, k2: u32, bytes: *mut u64) -> i32;
        pub fn ignis_moe_trellis_reconstruct(
            trellis: *const c_void,
            k2: u32,
            in_features: u32,
            out_features: u32,
            w_f16: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_router(
            geometry: *const MoeGeometry,
            x: *const c_void,
            tokens: u32,
            w_router: *const c_void,
            ids: *mut i32,
            weights: *mut f32,
            logits: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_experts_decode(
            x: *const c_void,
            tokens: u32,
            ids: *const i32,
            weights: *const f32,
            slots: *const MoeSlot,
            workspace: *const MoeWorkspace,
            acc: *mut i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_experts_prefill(
            x: *const c_void,
            tokens: u32,
            ids: *const i32,
            weights: *const f32,
            slots: *const MoeSlot,
            workspace: *const MoeWorkspace,
            acc: *mut i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_fp8_linear_prepare() -> i32;
        pub fn ignis_fp8_linear(
            weight: *const c_void,
            rows: u32,
            cols: u32,
            x: *const c_void,
            tokens: u32,
            y: *mut c_void,
            y_f32: u32,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_fp8_linear_swiglu(
            gate: *const c_void,
            up: *const c_void,
            rows: u32,
            cols: u32,
            x: *const c_void,
            tokens: u32,
            h: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_shared_expert(
            geometry: *const MoeGeometry,
            gate: *const c_void,
            up: *const c_void,
            down: *const c_void,
            x: *const c_void,
            tokens: u32,
            h: *mut c_void,
            shared: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_combine(
            hidden: u32,
            acc: *mut i64,
            shared: *const f32,
            x: *const c_void,
            w_gate: *const c_void,
            tokens: u32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_prepare(geometry: *const MoeGeometry) -> i32;
        pub fn ignis_moe_decode_cluster_size(geometry: *const MoeGeometry) -> i32;
        pub fn ignis_moe_workspace_bytes(geometry: *const MoeGeometry, decode_tokens: u32, prefill_tokens: u32) -> u64;
        pub fn ignis_moe_workspace_init(
            workspace: *const MoeWorkspace,
            acc: *mut i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_plan_bytes(
            geometry: *const MoeGeometry,
            decode_tokens: u32,
            prefill_tokens: u32,
            plan: *mut MoePlan,
        ) -> i32;
        pub fn ignis_moe_stream_sync(stream: *mut c_void) -> i32;
        pub fn ignis_moe_last_error() -> *const c_char;
        pub fn ignis_moe_nvfp4_record_bytes(geometry: *const MoeGeometry, projection: u32, bytes: *mut u64) -> i32;
        pub fn ignis_moe_nvfp4_quantize(
            x: *const c_void,
            rows: u32,
            width: u32,
            scale: f32,
            codes: *mut u8,
            block_scales: *mut u8,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_nvfp4_experts_decode(
            x: *const c_void,
            tokens: u32,
            ids: *const i32,
            weights: *const f32,
            slots: *const MoeSlot,
            workspace: *const MoeWorkspace,
            acc: *mut i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_moe_nvfp4_experts_prefill(
            x: *const c_void,
            tokens: u32,
            ids: *const i32,
            weights: *const f32,
            slots: *const MoeSlot,
            scales: *const Nvfp4Scales,
            workspace: *const MoeWorkspace,
            acc: *mut i64,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The leaf's message for the most recent failed MoE call on this thread.
pub fn last_error() -> String {
    unsafe { CStr::from_ptr(ffi::ignis_moe_last_error()) }.to_string_lossy().into_owned()
}

fn check(rc: i32) -> Result<(), String> {
    if rc == 0 { Ok(()) } else { Err(last_error()) }
}

/// Whether the leaf's MoE ops are compiled for `geometry`; the reason when not. Reads no device.
pub fn check_geometry(geometry: &MoeGeometry) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_check_geometry(geometry) })
}

/// Bytes of one expert-projection record, padding included (flash-next-layout.md's class table).
pub fn record_bytes(geometry: &MoeGeometry, projection: u32, k2: u32) -> Result<u64, String> {
    let mut bytes = 0u64;
    check(unsafe { ffi::ignis_moe_record_bytes(geometry, projection, k2, &mut bytes) })?;
    Ok(bytes)
}

/// Prepares the current device for every MoE op of `geometry` and the FP8 linear (kernel attributes, launch
/// geometry); once per device at load, outside any stream capture. The ops refuse to run on a
/// device that was not prepared.
pub fn prepare(geometry: &MoeGeometry) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_prepare(geometry) })
}

/// The CTAs per expert cluster the current device runs `DECODE_CLUSTERS` with (16 or 8), or 0 if
/// the device was not prepared or runs no such cluster.
pub fn decode_cluster_size(geometry: &MoeGeometry) -> i32 {
    unsafe { ffi::ignis_moe_decode_cluster_size(geometry) }
}

/// The routed-expert workspace for `decode_tokens` lanes and prefill chunks of `prefill_tokens`
/// (the `acc` buffer is the caller's own plan line).
pub fn workspace_bytes(geometry: &MoeGeometry, decode_tokens: u32, prefill_tokens: u32) -> u64 {
    unsafe { ffi::ignis_moe_workspace_bytes(geometry, decode_tokens, prefill_tokens) }
}

/// Zeroes a fresh workspace and `acc` and prepares the device; once at load.
///
/// # Safety
/// `workspace.base` and `acc` are device buffers of the sizes the plan gives.
pub unsafe fn workspace_init(workspace: &MoeWorkspace, acc: *mut i64, stream: *mut c_void) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_workspace_init(workspace, acc, stream) })
}

/// The MoE block's plan lines for `decode_tokens` lanes and prefill chunks of `prefill_tokens`.
pub fn plan_bytes(geometry: &MoeGeometry, decode_tokens: u32, prefill_tokens: u32) -> Result<MoePlan, String> {
    let mut plan = MoePlan::default();
    check(unsafe { ffi::ignis_moe_plan_bytes(geometry, decode_tokens, prefill_tokens, &mut plan) })?;
    Ok(plan)
}

/// Blocks until `stream` (null: the legacy default stream) is idle.
pub fn stream_sync(stream: *mut c_void) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_stream_sync(stream) })
}

/// Decodes a trellis tensor to its fp16 `[in][out]` inner weight.
///
/// # Safety
/// `trellis` and `w_f16` are device pointers of the sizes `in`, `out` and `k2` imply.
pub unsafe fn trellis_reconstruct(
    trellis: *const c_void,
    k2: u32,
    in_features: u32,
    out_features: u32,
    w_f16: *mut c_void,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_trellis_reconstruct(trellis, k2, in_features, out_features, w_f16, stream) })
}

/// The router: ids and weights `[tokens][top_k]` and fp32 logits `[tokens][experts]`.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` implies.
pub unsafe fn router(
    geometry: &MoeGeometry,
    x: *const c_void,
    tokens: u32,
    w_router: *const c_void,
    ids: *mut i32,
    weights: *mut f32,
    logits: *mut f32,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_router(geometry, x, tokens, w_router, ids, weights, logits, stream) })
}

/// The routed experts on the decode route (1..=8 tokens), into the fixed-point `acc`.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` and the workspace plan imply.
pub unsafe fn experts_decode(
    x: *const c_void,
    tokens: u32,
    ids: *const i32,
    weights: *const f32,
    slots: *const MoeSlot,
    workspace: &MoeWorkspace,
    acc: *mut i64,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_experts_decode(x, tokens, ids, weights, slots, workspace, acc, stream) })
}

/// The routed experts on the prefill route, into the fixed-point `acc`.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` and the workspace plan imply.
pub unsafe fn experts_prefill(
    x: *const c_void,
    tokens: u32,
    ids: *const i32,
    weights: *const f32,
    slots: *const MoeSlot,
    workspace: &MoeWorkspace,
    acc: *mut i64,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_experts_prefill(x, tokens, ids, weights, slots, workspace, acc, stream) })
}

/// Bytes of one NVFP4 expert-projection record, padding included (flash-next-layout.md §15.1).
pub fn nvfp4_record_bytes(geometry: &MoeGeometry, projection: u32) -> Result<u64, String> {
    let mut bytes = 0u64;
    check(unsafe { ffi::ignis_moe_nvfp4_record_bytes(geometry, projection, &mut bytes) })?;
    Ok(bytes)
}

/// The NVFP4 activation quantizer alone (ignis_moe.h): `rows` BF16 rows of `width` by `scale`,
/// or with a `scale` of 0 each row by its own (GitHub #939), into E2M1 codes `[rows][width / 2]`
/// and E4M3 block scales `[rows][width / 16]`.
///
/// # Safety
/// Every pointer is a device pointer of the size the shapes imply; `codes` 4-byte aligned.
pub unsafe fn nvfp4_quantize(
    x: *const c_void,
    rows: u32,
    width: u32,
    scale: f32,
    codes: *mut u8,
    block_scales: *mut u8,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_nvfp4_quantize(x, rows, width, scale, codes, block_scales, stream) })
}

/// Qwen4-35B-A3B's routed experts in NVFP4 on decode and verify rows (1..=decode_tokens, A16), into
/// the fixed-point `acc`; the slot table's entries are NVFP4 records.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` and the workspace plan imply.
pub unsafe fn nvfp4_experts_decode(
    x: *const c_void,
    tokens: u32,
    ids: *const i32,
    weights: *const f32,
    slots: *const MoeSlot,
    workspace: &MoeWorkspace,
    acc: *mut i64,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_nvfp4_experts_decode(x, tokens, ids, weights, slots, workspace, acc, stream) })
}

/// Qwen4-35B-A3B's routed experts in NVFP4 on prompt rows (W4A4, by the layer's activation
/// `scales`, or with `None` each row by its own scale, GitHub #939), into the fixed-point `acc`.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` and the workspace plan imply.
pub unsafe fn nvfp4_experts_prefill(
    x: *const c_void,
    tokens: u32,
    ids: *const i32,
    weights: *const f32,
    slots: *const MoeSlot,
    scales: Option<&Nvfp4Scales>,
    workspace: &MoeWorkspace,
    acc: *mut i64,
    stream: *mut c_void,
) -> Result<(), String> {
    let scales = scales.map_or(std::ptr::null(), |s| s as *const Nvfp4Scales);
    check(unsafe {
        ffi::ignis_moe_nvfp4_experts_prefill(x, tokens, ids, weights, slots, scales, workspace, acc, stream)
    })
}

/// The FP8 row-scale linear; `y_f32` selects fp32 output, else BF16.
///
/// # Safety
/// Every pointer is a device pointer of the size the shapes imply.
pub unsafe fn fp8_linear(
    weight: *const c_void,
    rows: u32,
    cols: u32,
    x: *const c_void,
    tokens: u32,
    y: *mut c_void,
    y_f32: bool,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_fp8_linear(weight, rows, cols, x, tokens, y, y_f32 as u32, stream) })
}

/// The shared expert into fp32 `shared` `[tokens][hidden]`, `h` its BF16 `[tokens][intermediate]` scratch.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` implies.
pub unsafe fn shared_expert(
    geometry: &MoeGeometry,
    gate: *const c_void,
    up: *const c_void,
    down: *const c_void,
    x: *const c_void,
    tokens: u32,
    h: *mut c_void,
    shared: *mut f32,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_shared_expert(geometry, gate, up, down, x, tokens, h, shared, stream) })
}

/// The combine of rows `hidden` wide into BF16 `out`, zeroing the `acc` rows it read.
///
/// # Safety
/// Every pointer is a device pointer of the size `tokens` implies.
pub unsafe fn combine(
    hidden: u32,
    acc: *mut i64,
    shared: *const f32,
    x: *const c_void,
    w_gate: *const c_void,
    tokens: u32,
    out: *mut c_void,
    stream: *mut c_void,
) -> Result<(), String> {
    check(unsafe { ffi::ignis_moe_combine(hidden, acc, shared, x, w_gate, tokens, out, stream) })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FN: MoeGeometry = MoeGeometry::FLASH_NEXT;
    const QWEN4: MoeGeometry = MoeGeometry::QWEN4_35B_A3B;

    #[test]
    fn workspace_matches_the_c_struct() {
        // struct ignis_moe_workspace { void *base; uint32_t decode_tokens, prefill_tokens, decode_route;
        // struct ignis_moe_geometry geometry; uint32_t prefill_route; }, the geometry four uint32_t
        assert_eq!(std::mem::size_of::<MoeGeometry>(), 16);
        assert_eq!(std::mem::size_of::<MoeWorkspace>(), 40);
        let ws = MoeWorkspace {
            base: std::ptr::null_mut(),
            decode_tokens: 3,
            prefill_tokens: 8192,
            decode_route: DECODE_CLUSTERS,
            geometry: FN,
            prefill_route: PREFILL_W8A8,
        };
        let base = &ws as *const MoeWorkspace as usize;
        assert_eq!(&ws.decode_tokens as *const u32 as usize - base, 8);
        assert_eq!(&ws.prefill_tokens as *const u32 as usize - base, 12);
        assert_eq!(&ws.decode_route as *const u32 as usize - base, 16);
        assert_eq!(&ws.geometry as *const MoeGeometry as usize - base, 20);
        assert_eq!(&ws.prefill_route as *const u32 as usize - base, 36);
    }

    #[test]
    fn slot_entry_matches_the_c_struct() {
        // struct ignis_moe_slot { const void *record; uint32_t k2; uint32_t reserved; }
        assert_eq!(std::mem::size_of::<MoeSlot>(), 16);
        assert_eq!(std::mem::align_of::<MoeSlot>(), 8);
        let slot = MoeSlot { record: std::ptr::null(), k2: 5, reserved: 0 };
        let base = &slot as *const MoeSlot as usize;
        assert_eq!(&slot.k2 as *const u32 as usize - base, 8);
        assert_eq!(&slot.reserved as *const u32 as usize - base, 12);
    }

    #[test]
    fn a_mix_of_two_models_sizes_is_refused_by_name() {
        assert_eq!(check_geometry(&FN), Ok(()));
        assert_eq!(check_geometry(&QWEN4), Ok(()));
        let refused = check_geometry(&MoeGeometry { top_k: 8, ..FN }).unwrap_err();
        assert!(refused.contains("512 experts, top-8"), "{refused}");
        assert_eq!(workspace_bytes(&MoeGeometry { hidden: 2560, ..QWEN4 }, 8, 4096), 0);
    }

    #[test]
    fn record_bytes_are_layout_mds_class_table() {
        // docs/formats/flash-next-layout.md §3, record bytes with padding, k2 = 4, 5, 6, 8.
        let gate_up = [827_392u64, 1_032_192, 1_236_992, 1_646_592];
        let down = [417_792u64, 520_192, 622_592, 827_392];
        for (i, k2) in [4u32, 5, 6, 8].into_iter().enumerate() {
            assert_eq!(record_bytes(&FN, PROJ_GATE_UP, k2), Ok(gate_up[i]));
            assert_eq!(record_bytes(&FN, PROJ_DOWN, k2), Ok(down[i]));
        }
        let refused = record_bytes(&FN, PROJ_DOWN, 7).unwrap_err();
        assert!(refused.contains("k2"), "{refused}");
    }

    #[test]
    fn plan_lines_at_a_4096_token_chunk() {
        // By hand from the layout (kernel/src/moe_workspace.cuh) at 4096 tokens: decode counters
        // 2,048 + gate/up sums 6,553,600 + h 1,638,400; prefill chunk histograms 131,072, expert
        // offsets 2,304, item count 256, 1,152 items 9,216, sorted rows 163,840, h 104,857,600.
        let plan = plan_bytes(&FN, 8, 4096).unwrap();
        assert_eq!(plan.workspace, 113_358_336);
        assert_eq!(plan.acc, 4096 * 2560 * 8);
        assert_eq!(plan.router, 163_840 + 163_840 + 8_388_608);
        assert_eq!(plan.shared, 5_242_880 + 41_943_040);
        assert_eq!(plan.total, 253_146_624);
        assert!(plan_bytes(&FN, 0, 4096).is_err());
        assert!(plan_bytes(&FN, 9, 4096).is_err());
        assert!(plan_bytes(&FN, 8, 0).is_err());
    }

    #[test]
    fn qwen4_workspace_holds_the_prepared_prompt_operands() {
        // By hand from the layout (kernel/src/moe_workspace.cuh) at 8 lanes and a 2,048-token
        // chunk: decode counters 1,536 + gate/up sums 4,194,304 + h 1,048,576; prefill chunk
        // histograms 32,768, expert offsets 1,280, item count 256, 512 items 4,096, sorted rows
        // 65,536, h 33,554,432; then each sorted row's prepared operand, fp16 [16,384][2,048]
        // 67,108,864, and its scale, 65,536 (GitHub #837). Flash-Next's set has neither.
        assert_eq!(workspace_bytes(&QWEN4, 8, 2048), 106_077_184);
    }

    #[test]
    fn workspace_grows_with_the_chunk() {
        let decode_only = workspace_bytes(&FN, 1, 1);
        let chunk = workspace_bytes(&FN, 1, 4096);
        assert!(decode_only > 0);
        // The prefill rows dominate: at least the SwiGLU outputs of 4096 tokens x 10 experts.
        assert!(chunk - decode_only >= 4096 * 10 * 640 * 4 - 640 * 10 * 4);
    }

    #[test]
    fn decode_regions_follow_the_lane_count() {
        // gate/up sums int64 [10 D][D][1280] and h f32 [10 D][D][640]: 8 lanes against 3.
        let eight = workspace_bytes(&FN, 8, 4096);
        let three = workspace_bytes(&FN, 3, 4096);
        assert_eq!(eight - three, (6_553_600 - 921_600) + (1_638_400 - 230_400));
    }
}
