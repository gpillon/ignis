//! Qwen4-35B-A3B's routed experts in NVFP4, the reference kernels (GitHub #847, spec #842), through
//! the Rust bindings at the model's shapes, the records read through a slot table, against a host
//! reference computed from the records' decoded words (`ignis_artifact::flash_next::nvfp4::decode`)
//! by the arithmetic `kernel/include/ignis_moe.h` defines: weights e2m1 x e4m3 x the record's weight
//! scale, prompt rows W4A4 by the layer's static activation scales, decode rows A16.
//!
//! The records are synthetic, in the layout (`nvfp4::encode`): every code and a spread of block
//! scales, each expert its own weight scale, and a divisor that is no scale's reciprocal, so a
//! kernel that read it would fail. The host sums each row in the kernels' order (a product of two
//! such values is exact in FP32), so the comparisons are tight; what they leave is SiLU's
//! exponential, which the device and the host each round their own way.
//!
//! Explicit GPU profile (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1` a missing GPU or a
//! kernel error is a skip, under it a hard failure (`ignis_core::gpu_profile`). Run via
//! `scripts/gpu-profile.ps1`.

#![cfg(feature = "cuda")]

use std::os::raw::c_void;

use ignis_artifact::flash_next::nvfp4::{self, Words, E2M1};
use ignis_artifact::fp8::{e4m3_from_f32, e4m3_to_f32};
use ignis_artifact::{CudaDevice, Device, DeviceBuffer};
use ignis_core::gpu_profile;
use ignis_core::moe::{self, MoeGeometry, MoeSlot, MoeWorkspace, Nvfp4Scales};

const G: MoeGeometry = MoeGeometry::QWEN4_35B_A3B;
const HIDDEN: usize = 2048;
const INTER: usize = 512;
const TOP_K: usize = 8;
const EXPERTS: usize = 256;
const SLOT_NVFP4: u32 = ignis_core::expert_format::NVFP4_SLOT_TAG as u32;
/// A divisor no weight scale of these records is the reciprocal of.
const UNRELATED_DIVISOR: f32 = 777.0;

// ---- the device --------------------------------------------------------------------------------

/// The device, prepared for Qwen4-35B-A3B's MoE ops, or `None` after the profile's verdict.
fn device() -> Option<CudaDevice> {
    let dev = match CudaDevice::create(0) {
        Ok(d) => d,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no CUDA device: {e}"));
            return None;
        }
    };
    if let Err(e) = moe::prepare(&G) {
        gpu_profile::skip_or_fail(&format!("ignis_moe_prepare: {e}"));
        return None;
    }
    Some(dev)
}

fn upload(dev: &mut CudaDevice, bytes: &[u8]) -> DeviceBuffer {
    let buf = dev.allocate(bytes.len() as u64).expect("device allocation");
    dev.copy_h2d(&buf, 0, bytes).expect("upload");
    dev.synchronize().expect("upload sync");
    buf
}

fn download(dev: &mut CudaDevice, buf: &DeviceBuffer) -> Vec<u8> {
    let mut out = vec![0u8; buf.len() as usize];
    dev.copy_d2h(buf, 0, &mut out).expect("download");
    dev.synchronize().expect("download sync");
    out
}

fn ptr(buf: &DeviceBuffer) -> *mut c_void {
    buf.base_ptr() as *mut c_void
}

/// Runs a binding, under the profile's rule for a kernel error.
fn ran(result: Result<(), String>, what: &str) -> bool {
    match result.and_then(|_| moe::stream_sync(std::ptr::null_mut())) {
        Ok(()) => true,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("{what}: {e}"));
            false
        }
    }
}

fn bytes_of<T: Copy>(values: &[T], each: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    values.iter().flat_map(|&v| each(v)).collect()
}

fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes.chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

// ---- synthetic values ------------------------------------------------------------------------

fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

fn hash(stream: u32, i: u64) -> u32 {
    lowbias32((i as u32).wrapping_mul(0x9E37_79B9) ^ (i >> 32) as u32 ^ stream.wrapping_mul(0x85EB_CA6B))
}

/// Uniform in [-1, 1).
fn uniform(stream: u32, i: u64) -> f32 {
    (hash(stream, i) >> 8) as f32 * (1.0 / 8_388_608.0) - 1.0
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_round(v: f32) -> f32 {
    bf16_value(nvfp4::bf16_bits(v))
}

/// The pool's `i`th expert: spread over the table, every other slot absent.
fn pool_expert(i: usize) -> usize {
    (i * 37 + 5) % EXPERTS
}

/// A projection's synthetic words: every code, block scales from 1/4 to 4, the expert's own weight
/// scale.
fn synthetic_words(expert: usize, projection: u32, rows: u64, columns: u64) -> Words {
    let stream = (expert as u32) * 2 + projection + 101;
    let codes = (0..rows * columns / 2).map(|i| hash(stream, i) as u8).collect();
    let scales = (0..rows * columns / 16).map(|i| 0x28 + (hash(stream + 7919, i) % 0x21) as u8).collect();
    let scale = f32::from_bits(0x3C60_0000 + expert as u32 * 0x1357 + projection * 0x2_0000);
    Words { rows, columns, codes, scales, scale, divisor: UNRELATED_DIVISOR }
}

/// An expert's two records and the words the host reads back from them.
struct Expert {
    id: usize,
    records: [Vec<u8>; 2],
    words: [Words; 2],
}

const SHAPES: [[u64; 2]; 2] = [[2 * INTER as u64, HIDDEN as u64], [HIDDEN as u64, INTER as u64]];

fn pool(count: usize) -> Vec<Expert> {
    (0..count)
        .map(|i| {
            let id = pool_expert(i);
            let records = [0u32, 1].map(|p| {
                let [rows, columns] = SHAPES[p as usize];
                nvfp4::encode(&synthetic_words(id, p, rows, columns)).expect("an NVFP4 record")
            });
            let words = [0usize, 1].map(|p| nvfp4::decode(&records[p], SHAPES[p]).expect("the record's words"));
            Expert { id, records, words }
        })
        .collect()
}

/// The experts' records in one device buffer and the slot table naming them, NVFP4-tagged.
struct Table {
    _records: DeviceBuffer,
    slots: DeviceBuffer,
}

fn slot_table(dev: &mut CudaDevice, experts: &[Expert]) -> Table {
    let mut blob = Vec::new();
    let mut at = Vec::new();
    for e in experts {
        for r in &e.records {
            at.push((e.id, blob.len()));
            blob.extend_from_slice(r);
        }
    }
    let records = upload(dev, &blob);
    let mut slots = vec![MoeSlot::ABSENT; EXPERTS * 2];
    for (n, (id, offset)) in at.into_iter().enumerate() {
        slots[id * 2 + n % 2] = MoeSlot { record: unsafe { (ptr(&records) as *const u8).add(offset) } as *const c_void, k2: SLOT_NVFP4, reserved: 0 };
    }
    let slots = upload(dev, &slot_bytes(&slots));
    Table { _records: records, slots }
}

fn slot_bytes(slots: &[MoeSlot]) -> Vec<u8> {
    slots
        .iter()
        .flat_map(|s| {
            let mut b = (s.record as u64).to_le_bytes().to_vec();
            b.extend_from_slice(&s.k2.to_le_bytes());
            b.extend_from_slice(&s.reserved.to_le_bytes());
            b
        })
        .collect()
}

/// `tokens` rows of BF16 activations, each its own amplitude.
fn activations(stream: u32, tokens: usize) -> Vec<u16> {
    (0..tokens * HIDDEN)
        .map(|i| {
            let amplitude = 0.25 + (i / HIDDEN % 7) as f32 * 0.5;
            nvfp4::bf16_bits(uniform(stream, i as u64) * amplitude)
        })
        .collect()
}

struct Routing {
    ids: Vec<i32>,
    weights: Vec<f32>,
}

/// Each token's eight distinct experts of `experts`: rank 0 always the first (two tiles of a
/// 128-row prompt), rank 1 one of the next two, the rest spread over the others, so the experts'
/// rows run from none to two tiles and a partial one.
fn routing(experts: &[Expert], tokens: usize, salt: usize) -> Routing {
    let rest = experts.len() - 3;
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for t in 0..tokens {
        for r in 0..TOP_K {
            let i = match r {
                0 => 0,
                1 => 1 + (t + salt) % 2,
                _ => 3 + ((t + salt) * 7 + r * 5) % rest,
            };
            ids.push(experts[i].id as i32);
            weights.push(0.05 + 0.3 * (hash(77 + salt as u32, (t * TOP_K + r) as u64) % 1000) as f32 / 1000.0);
        }
    }
    Routing { ids, weights }
}

// ---- the host reference (kernel/include/ignis_moe.h's arithmetic) ----------------------------

/// The E2M1 code of `v`, rounded to nearest even and saturated to +-6; the sign in bit 3.
fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let mut best = 7u8;
    if a < 6.0 {
        let mut gap = f32::INFINITY;
        for c in 0..8u8 {
            let d = (a - E2M1[usize::from(c)]).abs();
            if d < gap || (d == gap && c % 2 == 0) {
                gap = d;
                best = c;
            }
        }
    }
    best | if v.is_sign_negative() { 8 } else { 0 }
}

/// One block of 16 activations by the static scale `s`: its E2M1 codes and E4M3 block scale.
fn quantize_block(v: &[f32], s: f32) -> ([u8; 16], u8) {
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let b = e4m3_from_f32((amax / 6.0) / s);
    let mut codes = [0u8; 16];
    if b != 0 {
        let d = e4m3_to_f32(b) * s;
        for (c, x) in codes.iter_mut().zip(v) {
            *c = e2m1_code(x / d);
        }
    }
    (codes, b)
}

/// GitHub #939: a row's own activation scale (ignis_moe.h): its largest |v| over E2M1's 6 times
/// E4M3's 448, one division; 1 where that is not a positive finite float.
fn row_scale(v: &[f32]) -> f32 {
    let g = v.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 2688.0;
    if g > 0.0 && g <= f32::MAX {
        g
    } else {
        1.0
    }
}

/// A row quantized by `s` and read back: each element e2m1 x b, without `s`.
fn quantized_row(v: &[f32], s: f32, stats: &mut Stats) -> Vec<f32> {
    v.chunks(16)
        .flat_map(|block| {
            let (codes, b) = quantize_block(block, s);
            let amax = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            stats.blocks += 1;
            stats.clipped += usize::from((amax / 6.0) / s > 448.0);
            stats.codes += 16;
            stats.nonzero += codes.iter().filter(|&&c| c & 7 != 0).count();
            codes.map(|c| E2M1[usize::from(c)] * e4m3_to_f32(b))
        })
        .collect()
}

#[derive(Default)]
struct Stats {
    blocks: usize,
    /// Blocks whose scale saturated at 448 below what the block asked for.
    clipped: usize,
    codes: usize,
    nonzero: usize,
}

/// A projection's elements e2m1 x e4m3, without the weight scale, `[rows][columns]`.
fn dense(w: &Words) -> Vec<f32> {
    let (rows, columns) = (w.rows as usize, w.columns as usize);
    let mut out = vec![0.0f32; rows * columns];
    for r in 0..rows {
        for c in 0..columns {
            let byte = w.codes[(r * columns + c) / 2];
            let code = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
            out[r * columns + c] = E2M1[usize::from(code)] * e4m3_to_f32(w.scales[r * (columns / 16) + c / 16]);
        }
    }
    out
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// The fixed-point accumulator's word for `v` (32 fractional bits, nearest even).
fn to_fixed(v: f32) -> i64 {
    assert!(v.abs() < 2_147_483_648.0, "an expert output the accumulator cannot hold: {v}");
    (f64::from(v) * 4_294_967_296.0).round_ties_even() as i64
}

/// A row's sum in order: each product exact, each addition rounded.
fn dot(a: &[f32], w: &[f32]) -> f32 {
    a.iter().zip(w).fold(0.0f32, |s, (x, y)| s + x * y)
}

/// A row's sum as a decode warp takes it: lane `l` the columns [l n, (l + 1) n) in order, then the
/// butterfly over the 32 lanes.
fn warp_dot(a: &[f32], w: &[f32]) -> f32 {
    let n = a.len() / 32;
    let mut lanes: Vec<f32> = (0..32).map(|l| dot(&a[l * n..(l + 1) * n], &w[l * n..(l + 1) * n])).collect();
    for m in [16, 8, 4, 2, 1] {
        lanes = (0..32).map(|l| lanes[l] + lanes[l ^ m]).collect();
    }
    lanes[0]
}

/// Prompt rows, gate/up: each assignment's h, x quantized by `s_gu` (`None`: each token's own scale).
fn prompt_h(x: &[u16], routing: &Routing, experts: &[Expert], s_gu: Option<f32>, stats: &mut Stats) -> Vec<f32> {
    let (xq, xs): (Vec<Vec<f32>>, Vec<f32>) = x
        .chunks(HIDDEN)
        .map(|row| {
            let v: Vec<f32> = row.iter().map(|&b| bf16_value(b)).collect();
            let s = s_gu.unwrap_or_else(|| row_scale(&v));
            (quantized_row(&v, s, stats), s)
        })
        .unzip();
    let mut h = vec![0.0f32; routing.ids.len() * INTER];
    for e in experts {
        let w = dense(&e.words[0]);
        for (a, _) in routing.ids.iter().enumerate().filter(|&(_, &id)| id as usize == e.id) {
            let alpha = e.words[0].scale * xs[a / TOP_K];
            let xa = &xq[a / TOP_K];
            for j in 0..INTER {
                let g = dot(xa, &w[j * HIDDEN..(j + 1) * HIDDEN]);
                let u = dot(xa, &w[(INTER + j) * HIDDEN..(INTER + j + 1) * HIDDEN]);
                h[a * INTER + j] = bf16_round(silu(g * alpha) * (u * alpha));
            }
        }
    }
    h
}

/// Prompt rows, down: the accumulator, each assignment's h quantized by `s_d` (`None`: each row's
/// own scale).
fn prompt_down(h: &[f32], routing: &Routing, experts: &[Expert], s_d: Option<f32>, tokens: usize, stats: &mut Stats) -> Vec<i64> {
    let mut acc = vec![0i64; tokens * HIDDEN];
    for e in experts {
        let w = dense(&e.words[1]);
        for (a, _) in routing.ids.iter().enumerate().filter(|&(_, &id)| id as usize == e.id) {
            let row = &h[a * INTER..(a + 1) * INTER];
            let s = s_d.unwrap_or_else(|| row_scale(row));
            let alpha = e.words[1].scale * s;
            let hq = quantized_row(row, s, stats);
            for n in 0..HIDDEN {
                let y = dot(&hq, &w[n * INTER..(n + 1) * INTER]);
                acc[(a / TOP_K) * HIDDEN + n] += to_fixed(routing.weights[a] * (y * alpha));
            }
        }
    }
    acc
}

/// Decode rows, A16: the accumulator of `tokens` rows.
fn decode_reference(x: &[u16], routing: &Routing, experts: &[Expert], tokens: usize) -> Vec<i64> {
    let mut acc = vec![0i64; tokens * HIDDEN];
    for e in experts {
        let assignments: Vec<usize> =
            routing.ids.iter().enumerate().filter(|&(a, &id)| id as usize == e.id && a / TOP_K < tokens).map(|(a, _)| a).collect();
        if assignments.is_empty() {
            continue;
        }
        let (wg, wd) = (dense(&e.words[0]), dense(&e.words[1]));
        let (sg, sd) = (e.words[0].scale, e.words[1].scale);
        for a in assignments {
            let xa: Vec<f32> = x[(a / TOP_K) * HIDDEN..(a / TOP_K + 1) * HIDDEN].iter().map(|&b| bf16_value(b)).collect();
            let h: Vec<f32> = (0..INTER)
                .map(|j| {
                    let g = warp_dot(&xa, &wg[j * HIDDEN..(j + 1) * HIDDEN]);
                    let u = warp_dot(&xa, &wg[(INTER + j) * HIDDEN..(INTER + j + 1) * HIDDEN]);
                    bf16_round(silu(g * sg) * (u * sg))
                })
                .collect();
            for n in 0..HIDDEN {
                let y = warp_dot(&h, &wd[n * INTER..(n + 1) * INTER]);
                acc[(a / TOP_K) * HIDDEN + n] += to_fixed(routing.weights[a] * (y * sd));
            }
        }
    }
    acc
}

/// Relative L2 and the largest difference over the largest magnitude, of two accumulators.
fn compare(got: &[i64], want: &[i64]) -> (f64, f64) {
    let (mut num, mut den, mut worst, mut top) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (g as f64 / 4_294_967_296.0, w as f64 / 4_294_967_296.0);
        num += (g - w).powi(2);
        den += w.powi(2);
        worst = worst.max((g - w).abs());
        top = top.max(w.abs());
    }
    ((num / den).sqrt(), worst / top)
}

/// GitHub #939: the worst relative L2 of the tokens' accumulator rows, each against its own row.
fn worst_row(got: &[i64], want: &[i64]) -> f64 {
    got.chunks(HIDDEN).zip(want.chunks(HIDDEN)).map(|(g, w)| compare(g, w).0).fold(0.0, f64::max)
}

fn workspace(dev: &mut CudaDevice, decode_tokens: u32, prefill_tokens: u32, route: u32) -> (DeviceBuffer, MoeWorkspace) {
    let bytes = moe::workspace_bytes(&G, decode_tokens, prefill_tokens);
    assert!(bytes > 0, "Qwen4-35B-A3B's workspace");
    let buf = upload(dev, &vec![0u8; bytes as usize]);
    let ws = MoeWorkspace { base: ptr(&buf), decode_tokens, prefill_tokens, decode_route: route, geometry: G, prefill_route: moe::PREFILL_F16 };
    (buf, ws)
}

// ---- the tests --------------------------------------------------------------------------------

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn nvfp4_activation_quantizer_is_the_headers_definition_bit_for_bit() {
    let Some(mut dev) = device() else { return };
    // Six rows: ordinary values; zeros (a block scale of 0); spikes that saturate their blocks'
    // scale at 448; values whose scale is subnormal; values whose scale rounds to 0 (every code
    // 0); and a sign mix with negative zeros.
    let (rows, width) = (6usize, HIDDEN);
    let s = 1.0f32 / 2688.0;
    let x: Vec<u16> = (0..rows * width)
        .map(|i| {
            let (row, col) = (i / width, i % width);
            let u = uniform(5, i as u64);
            let v = match row {
                0 => u,
                1 => 0.0,
                2 => if col % 37 == 0 { 1000.0 * u.signum() } else { u },
                3 => u * 2e-5,
                4 => u * 1e-7,
                _ => if col % 3 == 0 { -0.0 } else { u * 3.0 },
            };
            nvfp4::bf16_bits(v)
        })
        .collect();
    let d_x = upload(&mut dev, &bytes_of(&x, |v: u16| v.to_le_bytes().to_vec()));
    let codes = upload(&mut dev, &vec![0u8; rows * width / 2]);
    let scales = upload(&mut dev, &vec![0u8; rows * width / 16]);
    let call = unsafe { moe::nvfp4_quantize(ptr(&d_x), rows as u32, width as u32, s, ptr(&codes) as *mut u8, ptr(&scales) as *mut u8, std::ptr::null_mut()) };
    if !ran(call, "ignis_moe_nvfp4_quantize") {
        return;
    }
    let (got_codes, got_scales) = (download(&mut dev, &codes), download(&mut dev, &scales));
    let (mut saturated, mut subnormal, mut zero_scale) = (0, 0, 0);
    for block in 0..rows * width / 16 {
        let v: Vec<f32> = x[block * 16..block * 16 + 16].iter().map(|&b| bf16_value(b)).collect();
        let (want_codes, want_scale) = quantize_block(&v, s);
        assert_eq!(got_scales[block], want_scale, "block {block}: the block scale");
        saturated += usize::from(want_scale == 0x7E);
        subnormal += usize::from(want_scale != 0 && want_scale < 0x08);
        zero_scale += usize::from(want_scale == 0);
        for (i, &want) in want_codes.iter().enumerate() {
            let byte = got_codes[block * 8 + i / 2];
            let got = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
            // A zero's sign is no value of the product: the codes agree as E2M1 values.
            assert_eq!(E2M1[usize::from(got)], E2M1[usize::from(want)], "block {block} element {i}: code {got:#x}, want {want:#x}");
        }
    }
    assert!(saturated > 0 && subnormal > 0 && zero_scale >= 2 * width / 16, "the rows reach every case: {saturated} saturated, {subnormal} subnormal, {zero_scale} zero scales");
}

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn nvfp4_prompt_rows_w4a4_are_the_host_reference_of_the_decoded_records() {
    let Some(mut dev) = device() else { return };
    let experts = pool(32);
    for (p, projection) in [moe::PROJ_GATE_UP, moe::PROJ_DOWN].into_iter().enumerate() {
        assert_eq!(moe::nvfp4_record_bytes(&G, projection), Ok(experts[0].records[p].len() as u64), "the leaf's record size is the layout's");
    }
    let tokens = 128usize;
    let x = activations(11, tokens);
    let routing = routing(&experts, tokens, 0);
    let amax = x.iter().fold(0.0f32, |m, &b| m.max(bf16_value(b).abs()));
    let s_gu = amax / 2688.0;
    let mut stats = Stats::default();
    let h = prompt_h(&x, &routing, &experts, Some(s_gu), &mut stats);
    let s_d = h.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 2688.0;
    let want = prompt_down(&h, &routing, &experts, Some(s_d), tokens, &mut stats);
    assert!(
        stats.clipped == 0 && stats.nonzero * 2 > stats.codes,
        "the quantized activations are not degenerate: {} of {} codes nonzero, {} of {} blocks clipped",
        stats.nonzero,
        stats.codes,
        stats.clipped,
        stats.blocks
    );

    let table = slot_table(&mut dev, &experts);
    let (_ws_buf, ws) = workspace(&mut dev, 8, tokens as u32, moe::DECODE_SELECTED);
    let d_x = upload(&mut dev, &bytes_of(&x, |v: u16| v.to_le_bytes().to_vec()));
    let d_ids = upload(&mut dev, &bytes_of(&routing.ids, |v: i32| v.to_le_bytes().to_vec()));
    let d_w = upload(&mut dev, &bytes_of(&routing.weights, |v: f32| v.to_le_bytes().to_vec()));
    let acc = upload(&mut dev, &vec![0u8; tokens * HIDDEN * 8]);
    let scales = Nvfp4Scales { gate_up: s_gu, down: s_d };
    let run = |acc: &DeviceBuffer| unsafe {
        moe::nvfp4_experts_prefill(
            ptr(&d_x),
            tokens as u32,
            ptr(&d_ids) as *const i32,
            ptr(&d_w) as *const f32,
            ptr(&table.slots) as *const MoeSlot,
            Some(&scales),
            &ws,
            ptr(acc) as *mut i64,
            std::ptr::null_mut(),
        )
    };
    if !ran(run(&acc), "ignis_moe_nvfp4_experts_prefill") {
        return;
    }
    let got = i64s(&download(&mut dev, &acc));
    let (rel, worst) = compare(&got, &want);
    assert!(rel <= 2e-3 && worst <= 1e-2, "W4A4 prompt rows against the host reference: relative L2 {rel:.3e}, largest difference {worst:.3e} of the largest output");

    // The accumulator adds: a second call without zeroing it doubles every word exactly.
    if !ran(run(&acc), "ignis_moe_nvfp4_experts_prefill (again)") {
        return;
    }
    let twice = i64s(&download(&mut dev, &acc));
    assert!(twice.iter().zip(&got).all(|(t, g)| *t == 2 * g), "a second call adds the same words");
    // Deterministic: a fresh accumulator gives the same bits, whatever order the grouping's
    // atomics left the rows in.
    let again = upload(&mut dev, &vec![0u8; tokens * HIDDEN * 8]);
    if !ran(run(&again), "ignis_moe_nvfp4_experts_prefill (rerun)") {
        return;
    }
    assert_eq!(i64s(&download(&mut dev, &again)), got, "a rerun is bit-equal");
}

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn nvfp4_activation_quantizer_by_each_rows_own_scale_is_the_headers_definition_bit_for_bit() {
    let Some(mut dev) = device() else { return };
    // GitHub #939, a scale of 0: each row by its own. Rows three orders of magnitude apart, a zero
    // row (g = 1, every code 0), a row of BF16 subnormals (a subnormal g), one whose spikes leave its
    // other blocks small, and a sign mix with negative zeros.
    let (rows, width) = (6usize, HIDDEN);
    let x: Vec<u16> = (0..rows * width)
        .map(|i| {
            let (row, col) = (i / width, i % width);
            let u = uniform(6, i as u64);
            let v = match row {
                0 => u,
                1 => 0.0,
                2 => u * 1e3,
                3 => u * 3e-39,
                4 => if col % 37 == 0 { 500.0 * u.signum() } else { u * 1e-2 },
                _ => if col % 3 == 0 { -0.0 } else { u * 3e-3 },
            };
            nvfp4::bf16_bits(v)
        })
        .collect();
    let d_x = upload(&mut dev, &bytes_of(&x, |v: u16| v.to_le_bytes().to_vec()));
    let codes = upload(&mut dev, &vec![0u8; rows * width / 2]);
    let scales = upload(&mut dev, &vec![0u8; rows * width / 16]);
    let call = unsafe { moe::nvfp4_quantize(ptr(&d_x), rows as u32, width as u32, 0.0, ptr(&codes) as *mut u8, ptr(&scales) as *mut u8, std::ptr::null_mut()) };
    if !ran(call, "ignis_moe_nvfp4_quantize (each row's own scale)") {
        return;
    }
    let (got_codes, got_scales) = (download(&mut dev, &codes), download(&mut dev, &scales));
    let blocks = width / 16;
    for row in 0..rows {
        let v: Vec<f32> = x[row * width..(row + 1) * width].iter().map(|&b| bf16_value(b)).collect();
        let s = row_scale(&v);
        for block in row * blocks..(row + 1) * blocks {
            let (want_codes, want_scale) = quantize_block(&v[(block - row * blocks) * 16..][..16], s);
            assert_eq!(got_scales[block], want_scale, "row {row} block {block}: the block scale");
            for (i, &want) in want_codes.iter().enumerate() {
                let byte = got_codes[block * 8 + i / 2];
                let got = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                assert_eq!(E2M1[usize::from(got)], E2M1[usize::from(want)], "row {row} block {block} element {i}: code {got:#x}, want {want:#x}");
            }
        }
        // By its own scale a row's largest block takes E4M3's largest scale, whatever its magnitude:
        // what no one static scale gives rows a thousand times apart. The zero row's are all 0.
        let row_scales = &got_scales[row * blocks..(row + 1) * blocks];
        if row == 1 {
            assert!(row_scales.iter().all(|&b| b == 0), "the zero row's block scales are 0");
        } else if row != 3 {
            assert_eq!(row_scales.iter().max(), Some(&0x7E), "row {row}: its largest block at 448");
        }
    }
}

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn nvfp4_prompt_rows_by_each_rows_own_scale_are_the_host_reference_and_a_rows_bits_do_not_depend_on_its_call() {
    let Some(mut dev) = device() else { return };
    let experts = pool(32);
    let table = slot_table(&mut dev, &experts);
    let (_ws_buf, ws) = workspace(&mut dev, 8, 128, moe::DECODE_SELECTED);
    // GitHub #939: tokens about 4,000 times apart (0.01 x 4^(t mod 7)), each quantized by its own
    // scale, and each assignment's h by its own.
    let tokens = 128usize;
    let x: Vec<u16> = (0..tokens * HIDDEN)
        .map(|i| nvfp4::bf16_bits(uniform(31, i as u64) * 0.01 * 4f32.powi((i / HIDDEN % 7) as i32)))
        .collect();
    let routes = routing(&experts, tokens, 3);
    let loud = routing(&experts, 60, 5);
    let run = |dev: &mut CudaDevice, x: &[u16], r: &Routing| -> Option<Vec<i64>> {
        let n = r.ids.len() / TOP_K;
        let d_x = upload(dev, &bytes_of(x, |v: u16| v.to_le_bytes().to_vec()));
        let d_ids = upload(dev, &bytes_of(&r.ids, |v: i32| v.to_le_bytes().to_vec()));
        let d_w = upload(dev, &bytes_of(&r.weights, |v: f32| v.to_le_bytes().to_vec()));
        let acc = upload(dev, &vec![0u8; n * HIDDEN * 8]);
        let call = unsafe {
            moe::nvfp4_experts_prefill(
                ptr(&d_x),
                n as u32,
                ptr(&d_ids) as *const i32,
                ptr(&d_w) as *const f32,
                ptr(&table.slots) as *const MoeSlot,
                None,
                &ws,
                ptr(&acc) as *mut i64,
                std::ptr::null_mut(),
            )
        };
        ran(call, "ignis_moe_nvfp4_experts_prefill (each row's own scale)").then(|| i64s(&download(dev, &acc)))
    };
    let Some(got) = run(&mut dev, &x, &routes) else { return };

    let mut stats = Stats::default();
    let h = prompt_h(&x, &routes, &experts, None, &mut stats);
    let want = prompt_down(&h, &routes, &experts, None, tokens, &mut stats);
    // A row's largest block may ask for 448 and an ulp: no other block clips.
    assert!(
        stats.clipped <= tokens * (1 + TOP_K) && stats.nonzero * 2 > stats.codes,
        "by each row's own scale the quantized activations are not degenerate: {} of {} codes nonzero, {} of {} blocks clipped",
        stats.nonzero,
        stats.codes,
        stats.clipped,
        stats.blocks
    );
    // Each token against its own row's norm too: the small tokens' outputs are millions of times
    // the large ones' smaller, and a sum over every token would not see them.
    let (rel, worst) = compare(&got, &want);
    let row = worst_row(&got, &want);
    assert!(
        rel <= 2e-3 && worst <= 1e-2 && row <= 1e-2,
        "each row's own scale against the host reference: relative L2 {rel:.3e}, largest difference {worst:.3e} of the largest output, the worst token's relative L2 {row:.3e}"
    );
    // The comparison tells the two arithmetics apart: by static scales, a calibration's (the
    // largest |x| and |h| at E4M3's largest), the small tokens' h quantize to nothing.
    let s_gu = x.iter().fold(0.0f32, |m, &b| m.max(bf16_value(b).abs())) / 2688.0;
    let h_static = prompt_h(&x, &routes, &experts, Some(s_gu), &mut Stats::default());
    let s_d = h_static.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 2688.0;
    let static_want = prompt_down(&h_static, &routes, &experts, Some(s_d), tokens, &mut Stats::default());
    let apart = worst_row(&got, &static_want);
    assert!(apart > 0.5, "the static scales' reference is within {apart:.3e} of the kernel on every token: the comparison proves nothing");

    // The reuse property: 40 of these tokens again, in another order, two in every five rows of a
    // call whose other 60 tokens are as large as the largest and share their experts (every token's
    // first expert is the pool's first), so their tiles, items and call differ: each token keeps its
    // accumulator row bit for bit.
    let again: Vec<usize> = (0..40).map(|i| (i * 53 + 7) % tokens).collect();
    let (mut x2, mut ids2, mut w2, mut at) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for t in 0..again.len() + loud.ids.len() / TOP_K {
        if t % 5 < 2 && at.len() < again.len() {
            let from = again[at.len()];
            at.push((t, from));
            x2.extend_from_slice(&x[from * HIDDEN..(from + 1) * HIDDEN]);
            ids2.extend_from_slice(&routes.ids[from * TOP_K..(from + 1) * TOP_K]);
            w2.extend_from_slice(&routes.weights[from * TOP_K..(from + 1) * TOP_K]);
        } else {
            let l = t - at.len();
            x2.extend((0..HIDDEN).map(|k| nvfp4::bf16_bits(uniform(41, (l * HIDDEN + k) as u64) * 40.0)));
            ids2.extend_from_slice(&loud.ids[l * TOP_K..(l + 1) * TOP_K]);
            w2.extend_from_slice(&loud.weights[l * TOP_K..(l + 1) * TOP_K]);
        }
    }
    assert_eq!(at.len(), again.len(), "every reused token has its row");
    let Some(got2) = run(&mut dev, &x2, &Routing { ids: ids2, weights: w2 }) else { return };
    for &(t, from) in &at {
        assert!(
            got2[t * HIDDEN..(t + 1) * HIDDEN] == got[from * HIDDEN..(from + 1) * HIDDEN],
            "token {from}, row {t} of the second call: its accumulator row moved with the rows beside it"
        );
    }
}

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn nvfp4_decode_rows_a16_are_the_reference_and_a_rows_bits_do_not_depend_on_its_round() {
    let Some(mut dev) = device() else { return };
    let experts = pool(24);
    let rows = 8usize;
    let x = activations(23, rows);
    let routing = routing(&experts, rows, 1);
    let want = decode_reference(&x, &routing, &experts, rows);
    let table = slot_table(&mut dev, &experts);
    let (_ws_buf, ws) = workspace(&mut dev, 8, 64, moe::DECODE_SELECTED);
    // One call over the rows `order` names, in that order: each row's accumulator.
    let call = |dev: &mut CudaDevice, order: &[usize]| -> Option<Vec<Vec<i64>>> {
        let xs: Vec<u16> = order.iter().flat_map(|&r| x[r * HIDDEN..(r + 1) * HIDDEN].to_vec()).collect();
        let ids: Vec<i32> = order.iter().flat_map(|&r| routing.ids[r * TOP_K..(r + 1) * TOP_K].to_vec()).collect();
        let ws_: Vec<f32> = order.iter().flat_map(|&r| routing.weights[r * TOP_K..(r + 1) * TOP_K].to_vec()).collect();
        let d_x = upload(dev, &bytes_of(&xs, |v: u16| v.to_le_bytes().to_vec()));
        let d_ids = upload(dev, &bytes_of(&ids, |v: i32| v.to_le_bytes().to_vec()));
        let d_w = upload(dev, &bytes_of(&ws_, |v: f32| v.to_le_bytes().to_vec()));
        let acc = upload(dev, &vec![0u8; order.len() * HIDDEN * 8]);
        let rc = unsafe {
            moe::nvfp4_experts_decode(
                ptr(&d_x),
                order.len() as u32,
                ptr(&d_ids) as *const i32,
                ptr(&d_w) as *const f32,
                ptr(&table.slots) as *const MoeSlot,
                &ws,
                ptr(&acc) as *mut i64,
                std::ptr::null_mut(),
            )
        };
        if !ran(rc, &format!("ignis_moe_nvfp4_experts_decode over rows {order:?}")) {
            return None;
        }
        let out = i64s(&download(dev, &acc)).chunks(HIDDEN).map(<[i64]>::to_vec).collect();
        for b in [d_x, d_ids, d_w, acc] {
            dev.deallocate(b).unwrap();
        }
        Some(out)
    };
    // Each row alone, against the reference.
    let mut solo = Vec::new();
    for r in 0..rows {
        let Some(mut out) = call(&mut dev, &[r]) else { return };
        solo.push(out.remove(0));
    }
    let (rel, worst) = compare(&solo.concat(), &want);
    assert!(rel <= 1e-3 && worst <= 1e-2, "A16 decode rows against the host reference: relative L2 {rel:.3e}, largest difference {worst:.3e} of the largest output");
    // Every width 1..8: each row the bits it has alone.
    for width in 1..=rows {
        let order: Vec<usize> = (0..width).collect();
        let Some(out) = call(&mut dev, &order) else { return };
        for (at, &r) in order.iter().enumerate() {
            assert_eq!(out[at], solo[r], "row {r} at width {width} differs from the row alone");
        }
    }
    // Row 0 at every position of a full round, its neighbours the other rows rotated.
    for position in 0..rows {
        let order: Vec<usize> = (0..rows).map(|i| (i + rows - position) % rows).collect();
        let Some(out) = call(&mut dev, &order) else { return };
        for (at, &r) in order.iter().enumerate() {
            assert_eq!(out[at], solo[r], "row {r} at position {at} of {order:?} differs from the row alone");
        }
    }
}

/// A trellis record of Qwen4-35B-A3B's `projection` at K = 2: hashed trellis words, its input
/// and output scales 1/16 (fp16).
fn trellis_record(expert: usize, projection: u32) -> Vec<u8> {
    let (inputs, outputs) = if projection == moe::PROJ_GATE_UP { (HIDDEN, 2 * INTER) } else { (INTER, HIDDEN) };
    let bytes = moe::record_bytes(&G, projection, 4).expect("a trellis record size") as usize;
    let trellis = inputs * outputs / 16 * 4;
    let mut record = vec![0u8; bytes];
    for (i, b) in record[..trellis].iter_mut().enumerate() {
        *b = hash(900 + expert as u32 * 2 + projection, i as u64) as u8;
    }
    for i in 0..inputs + outputs {
        record[trellis + 2 * i..trellis + 2 * i + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
    }
    record
}

#[test]
#[ignore = "GPU: run under scripts/gpu-profile.ps1"]
fn nvfp4_and_trellis_experts_share_one_workspace() {
    let Some(mut dev) = device() else { return };
    // Another model's workspace is refused by name, before any launch.
    let foreign = MoeWorkspace { base: 16 as *mut c_void, decode_tokens: 1, prefill_tokens: 1, decode_route: moe::DECODE_SELECTED, geometry: MoeGeometry::FLASH_NEXT, prefill_route: moe::PREFILL_F16 };
    let refused = unsafe {
        moe::nvfp4_experts_decode(16 as *const c_void, 1, 16 as *const i32, 16 as *const f32, 16 as *const MoeSlot, &foreign, 16 as *mut i64, std::ptr::null_mut())
    }
    .unwrap_err();
    assert!(refused.contains("Qwen4-35B-A3B"), "{refused}");

    let experts = pool(16);
    let nvfp4_table = slot_table(&mut dev, &experts);
    // The MTP head's experts are trellis: the same ids, trellis records.
    let mut blob = Vec::new();
    let mut slots = vec![MoeSlot::ABSENT; EXPERTS * 2];
    let mut at = Vec::new();
    for e in &experts {
        for p in [moe::PROJ_GATE_UP, moe::PROJ_DOWN] {
            at.push((e.id * 2 + p as usize, blob.len()));
            blob.extend_from_slice(&trellis_record(e.id, p));
        }
    }
    let trellis_records = upload(&mut dev, &blob);
    for (slot, offset) in at {
        slots[slot] = MoeSlot { record: unsafe { (ptr(&trellis_records) as *const u8).add(offset) } as *const c_void, k2: 4, reserved: 0 };
    }
    let trellis_slots = upload(&mut dev, &slot_bytes(&slots));

    let (decode_rows, prompt_rows) = (8usize, 64usize);
    let (_ws_buf, ws) = workspace(&mut dev, decode_rows as u32, prompt_rows as u32, moe::DECODE_TICKETS);
    let x = activations(31, prompt_rows);
    let routing = routing(&experts, prompt_rows, 2);
    let d_x = upload(&mut dev, &bytes_of(&x, |v: u16| v.to_le_bytes().to_vec()));
    let d_ids = upload(&mut dev, &bytes_of(&routing.ids, |v: i32| v.to_le_bytes().to_vec()));
    let d_w = upload(&mut dev, &bytes_of(&routing.weights, |v: f32| v.to_le_bytes().to_vec()));
    let acc = upload(&mut dev, &vec![0u8; prompt_rows * HIDDEN * 8]);
    let null = std::ptr::null_mut();
    if !ran(unsafe { moe::workspace_init(&ws, ptr(&acc) as *mut i64, null) }, "workspace init") {
        return;
    }
    let scales = Nvfp4Scales { gate_up: 3.5 / 2688.0, down: 1.0 / 2688.0 };
    let (xp, ids, w, a) = (ptr(&d_x), ptr(&d_ids) as *const i32, ptr(&d_w) as *const f32, ptr(&acc) as *mut i64);
    let (nv, tr) = (ptr(&nvfp4_table.slots) as *const MoeSlot, ptr(&trellis_slots) as *const MoeSlot);
    // Each step's accumulator, the accumulator zeroed behind it.
    let step = |dev: &mut CudaDevice, what: &str, rc: Result<(), String>| -> Option<Vec<i64>> {
        if !ran(rc, what) {
            return None;
        }
        let out = i64s(&download(dev, &acc));
        dev.copy_h2d(&acc, 0, &vec![0u8; prompt_rows * HIDDEN * 8]).expect("zero the accumulator");
        dev.synchronize().expect("zero sync");
        Some(out)
    };
    // The trellis decode at 4 rows, where the tickets route runs its staged kernel, whose counters
    // the workspace carries from one call to the next.
    let (d, p, td) = (decode_rows as u32, prompt_rows as u32, 4u32);
    let Some(trellis_decode) = step(&mut dev, "trellis decode", unsafe { moe::experts_decode(xp, td, ids, w, tr, &ws, a, null) }) else { return };
    let Some(trellis_prompt) = step(&mut dev, "trellis prefill", unsafe { moe::experts_prefill(xp, p, ids, w, tr, &ws, a, null) }) else { return };
    let Some(nvfp4_prompt) = step(&mut dev, "NVFP4 prefill", unsafe { moe::nvfp4_experts_prefill(xp, p, ids, w, nv, Some(&scales), &ws, a, null) }) else { return };
    let Some(nvfp4_decode) = step(&mut dev, "NVFP4 decode", unsafe { moe::nvfp4_experts_decode(xp, d, ids, w, nv, &ws, a, null) }) else { return };
    assert!(nvfp4_decode.iter().any(|&v| v != 0) && trellis_decode.iter().any(|&v| v != 0), "both formats produce outputs");
    let Some(again) = step(&mut dev, "trellis decode after NVFP4", unsafe { moe::experts_decode(xp, td, ids, w, tr, &ws, a, null) }) else { return };
    assert_eq!(again, trellis_decode, "the trellis decode route after NVFP4 calls is bit-equal to its first");
    let Some(again) = step(&mut dev, "trellis prefill after NVFP4", unsafe { moe::experts_prefill(xp, p, ids, w, tr, &ws, a, null) }) else { return };
    assert_eq!(again, trellis_prompt, "the trellis prompt route after NVFP4 calls is bit-equal to its first");
    let Some(again) = step(&mut dev, "NVFP4 prefill after trellis", unsafe { moe::nvfp4_experts_prefill(xp, p, ids, w, nv, Some(&scales), &ws, a, null) }) else { return };
    assert_eq!(again, nvfp4_prompt, "the NVFP4 prompt rows after trellis calls are bit-equal to their first");
    let Some(again) = step(&mut dev, "NVFP4 decode after trellis", unsafe { moe::nvfp4_experts_decode(xp, d, ids, w, nv, &ws, a, null) }) else { return };
    assert_eq!(again, nvfp4_decode, "the NVFP4 decode rows after trellis calls are bit-equal to their first");
}
