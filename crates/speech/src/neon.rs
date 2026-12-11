//! The NEON kernels for aarch64 (spec speech/01 §1, ADR 0068's run-time
//! dispatch on the Spark's A64).
//!
//! Compiled only on aarch64, where NEON is the baseline: nothing sets a global
//! `target-cpu` and no function carries `#[target_feature]` — the kernels are
//! plain A64 code, reached only through an [`Isa`](crate::cpu::Isa) that
//! [`cpu::select`](crate::cpu::select) built, which on A64 serves every
//! [`Features`](crate::cpu::Features) because there is nothing to detect and
//! nothing to refuse.
//!
//! Every kernel is **bit-identical to its scalar reference** in
//! [`crate::quant`], a stronger contract than the AVX2 family's 1e-5 gate:
//! the integer dots are exact i32 arithmetic, and each f32 epilogue mirrors
//! the reference's expression order, with no reassociation and no fused
//! multiply-add (the compiler contracts neither `vmulq` + `vaddq` nor
//! `vmulq` + `vsubq` here, and the quantizers reproduce the scalar's NaN,
//! infinity and tie behavior lane for lane).
//!
//! # Safety
//!
//! Every `unsafe fn` here needs pointers valid for the rows, row strides and
//! block counts it is given.

use std::arch::aarch64::*;

use crate::quant::*;

/// One register tile: `out[r * ldo + c] = dot(weight row c, activation row r)`
/// for MR activation rows and NR weight rows (or NR groups of 8 rows for the
/// interleaved Q4_K). `n` is the block count along k (elements for F16/F32).
pub type TileFn = unsafe fn(w: *const u8, wrb: usize, a: *const u8, arb: usize, n: usize, out: *mut f32, ldo: usize);

/// 32 low nibbles against 32 signed activations, exact i32: the i16 products
/// stay under 15 · 128, and `vpaddlq` widens each pair to i32 as it adds.
#[inline]
unsafe fn dot32_lo(w: *const u8, a: *const i8) -> i32 {
    unsafe {
        let m4 = vdupq_n_s16(0xF);
        let mut acc = vdupq_n_s32(0);
        for k in 0..4 {
            let wn = vandq_s16(vmovl_s8(vld1_s8(w.add(8 * k) as *const i8)), m4);
            let a16 = vmovl_s8(vld1_s8(a.add(8 * k)));
            acc = vaddq_s32(acc, vpaddlq_s16(vmulq_s16(wn, a16)));
        }
        vaddvq_s32(acc)
    }
}

/// 32 high nibbles against 32 signed activations, exact i32.
#[inline]
unsafe fn dot32_hi(w: *const u8, a: *const i8) -> i32 {
    unsafe {
        let m4 = vdupq_n_s16(0xF);
        let mut acc = vdupq_n_s32(0);
        for k in 0..4 {
            let wn = vandq_s16(vshrq_n_s16(vmovl_s8(vld1_s8(w.add(8 * k) as *const i8)), 4), m4);
            let a16 = vmovl_s8(vld1_s8(a.add(8 * k)));
            acc = vaddq_s32(acc, vpaddlq_s16(vmulq_s16(wn, a16)));
        }
        vaddvq_s32(acc)
    }
}

// ---------------------------------------------------------------- activation quantizers

/// f32 → Q8_K, bit-identical to [`crate::quant::quantize_q8k`].
pub unsafe fn quantize_q8k(x: *const f32, y: *mut BlockQ8K, nb: usize) {
    unsafe {
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        let lim = vdupq_n_s32(127);
        for i in 0..nb {
            let xb = x.add(i * QK_K);
            let yb = &mut *y.add(i);
            // amax = max |v| with NaN lanes read as −inf (the scalar's strict-`>` scan skips
            // NaN), folded from 0: an all-NaN and an all-zero block both give 0.0, as the
            // scalar's does.
            let mut vmax = vdupq_n_f32(0.0);
            for j in 0..64 {
                let v = vld1q_f32(xb.add(4 * j));
                vmax = vmaxq_f32(vmax, vbslq_f32(vceqq_f32(v, v), vabsq_f32(v), ninf));
            }
            let amax = vmaxvq_f32(vmax);
            // The signed value of the first element with |v| == amax, as the scalar rule takes it.
            let vam = vdupq_n_f32(amax);
            let mut max = amax;
            for j in 0..64 {
                let v = vld1q_f32(xb.add(4 * j));
                let mask = vceqq_f32(vabsq_f32(v), vam);
                let hit = if vgetq_lane_u32(mask, 0) != 0 {
                    0
                } else if vgetq_lane_u32(mask, 1) != 0 {
                    1
                } else if vgetq_lane_u32(mask, 2) != 0 {
                    2
                } else if vgetq_lane_u32(mask, 3) != 0 {
                    3
                } else {
                    4
                };
                if hit != 4 {
                    max = *xb.add(4 * j + hit as usize);
                    break;
                }
            }
            let iscale = -127.0f32 / max;
            if amax == 0.0 || !iscale.is_finite() {
                yb.d = 0.0;
                yb.qs = [0; 256];
                yb.bsums = [0; 16];
                continue;
            }
            let vis = vdupq_n_f32(iscale);
            for g in 0..8 {
                // The sub-block's 32 values: multiply, round half to even, convert, cap at 127.
                let mut iv = [vdupq_n_s32(0); 8];
                for (q, v4) in iv.iter_mut().enumerate() {
                    let s = vmulq_f32(vld1q_f32(xb.add(32 * g + 4 * q)), vis);
                    *v4 = vminq_s32(vcvtq_s32_f32(vrndnq_f32(s)), lim);
                }
                // The two sums of 16, from the same i32 vectors the bytes pack from.
                let mut s0 = vdupq_n_s32(0);
                let mut s1 = vdupq_n_s32(0);
                for q in 0..4 {
                    s0 = vaddq_s32(s0, iv[q]);
                    s1 = vaddq_s32(s1, iv[q + 4]);
                }
                yb.bsums[2 * g] = vaddvq_s32(s0) as i16;
                yb.bsums[2 * g + 1] = vaddvq_s32(s1) as i16;
                // 8 × 4 i32 in order to 32 i8: saturating narrowing, then packing.
                let mut n16 = [vdup_n_s16(0); 8];
                for q in 0..8 {
                    n16[q] = vqmovn_s32(iv[q]);
                }
                for m in 0..4 {
                    let c16 = vcombine_s16(n16[2 * m], n16[2 * m + 1]);
                    vst1_s8(yb.qs.as_mut_ptr().add(32 * g + 8 * m) as *mut i8, vqmovn_s16(c16));
                }
            }
            yb.d = 1.0 / iscale;
        }
    }
}

/// f32 → Q8_0, bit-identical to [`crate::quant::quantize_q80`].
pub unsafe fn quantize_q80(x: *const f32, y: *mut BlockQ80, nb: usize) {
    unsafe {
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        for i in 0..nb {
            let xb = x.add(i * QK8_0);
            let yb = &mut *y.add(i);
            let mut m = vdupq_n_f32(0.0);
            for j in 0..8 {
                let v = vld1q_f32(xb.add(4 * j));
                m = vmaxq_f32(m, vbslq_f32(vceqq_f32(v, v), vabsq_f32(v), ninf));
            }
            let amax = vmaxvq_f32(m);
            let d = amax / 127.0;
            let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
            let id = if id.is_finite() { id } else { 0.0 };
            // One scalar f16 conversion per block, as the reference does.
            yb.d = f32_to_f16(d);
            let vid = vdupq_n_f32(id);
            let mut iv = [vdupq_n_s32(0); 8];
            for (q, v4) in iv.iter_mut().enumerate() {
                *v4 = vcvtq_s32_f32(vrndnq_f32(vmulq_f32(vld1q_f32(xb.add(4 * q)), vid)));
            }
            // No cap at 127: the multi-stage saturating narrowing equals the scalar's
            // saturating f32 → i8 cast for every f32 input (NaN reaches 0 at the vcvt stage,
            // as `as i8` does).
            let mut n16 = [vdup_n_s16(0); 8];
            for q in 0..8 {
                n16[q] = vqmovn_s32(iv[q]);
            }
            for m2 in 0..4 {
                let c16 = vcombine_s16(n16[2 * m2], n16[2 * m2 + 1]);
                vst1_s8(yb.qs.as_mut_ptr().add(8 * m2) as *mut i8, vqmovn_s16(c16));
            }
        }
    }
}

// ---------------------------------------------------------------- Q4_K × Q8_K, the file's layout

/// Q4_K in the file's layout × Q8_K, bit-identical to
/// [`crate::quant::dot_q4k_q8k`]: exact i32 sub-block dots, the scalar's
/// per-block f32 epilogue in its own order.
pub unsafe fn tile_q4k<const MR: usize, const NR: usize>(
    w: *const u8,
    wrb: usize,
    a: *const u8,
    arb: usize,
    nb: usize,
    out: *mut f32,
    ldo: usize,
) {
    unsafe {
        let mut sumf = [[0f32; NR]; MR];
        for i in 0..nb {
            for r in 0..MR {
                let ab = &*(a.add(r * arb) as *const BlockQ8K).add(i);
                for c in 0..NR {
                    let wb = &*(w.add(c * wrb) as *const BlockQ4K).add(i);
                    let (sc, m) = q4k_scales(&wb.scales);
                    let mut sumi = 0i32;
                    for j in 0..4 {
                        let q = wb.qs.as_ptr().add(32 * j);
                        let slo = dot32_lo(q, ab.qs.as_ptr().add(64 * j) as *const i8);
                        let shi = dot32_hi(q, ab.qs.as_ptr().add(64 * j + 32) as *const i8);
                        sumi += sc[2 * j] as i32 * slo + sc[2 * j + 1] as i32 * shi;
                    }
                    let mut summ = 0i32;
                    for j in 0..8 {
                        summ += m[j] as i32 * (ab.bsums[2 * j] as i32 + ab.bsums[2 * j + 1] as i32);
                    }
                    let d = f16_to_f32(wb.d) * ab.d;
                    let dmin = f16_to_f32(wb.dmin) * ab.d;
                    sumf[r][c] += d * sumi as f32 - dmin * summ as f32;
                }
            }
        }
        for r in 0..MR {
            for c in 0..NR {
                *out.add(r * ldo + c) = sumf[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------- Q6_K × Q8_K

/// Q6_K × Q8_K, bit-identical to [`crate::quant::dot_q6k_q8k`]. The 6-bit
/// values are used unsigned (0..63) and the −32 offset is applied once per
/// block through the activation's group sums:
/// `sumi = Σ sc·u·a − 32·Σ sc·bsums`, in exact i32.
pub unsafe fn tile_q6k<const MR: usize, const NR: usize>(
    w: *const u8,
    wrb: usize,
    a: *const u8,
    arb: usize,
    nb: usize,
    out: *mut f32,
    ldo: usize,
) {
    unsafe {
        let m4 = vdupq_n_s16(0xF);
        let m3 = vdupq_n_s16(3);
        let mut sumf = [[0f32; NR]; MR];
        for i in 0..nb {
            for r in 0..MR {
                let ab = &*(a.add(r * arb) as *const BlockQ8K).add(i);
                for c in 0..NR {
                    let wb = &*(w.add(c * wrb) as *const BlockQ6K).add(i);
                    let mut sumi = 0i32;
                    for half in 0..2 {
                        let ql = wb.ql.as_ptr().add(64 * half);
                        let qh = wb.qh.as_ptr().add(32 * half);
                        let q8 = ab.qs.as_ptr().add(128 * half);
                        for is in 0..2 {
                            for k in 0..4 {
                                let mut acc = vdupq_n_s32(0);
                                for t in 0..2 {
                                    let l0 = 16 * is + 8 * t;
                                    let s1 = vmovl_s8(vld1_s8(ql.add(l0) as *const i8));
                                    let s2 = vmovl_s8(vld1_s8(ql.add(l0 + 32) as *const i8));
                                    let sh = vmovl_s8(vld1_s8(qh.add(l0) as *const i8));
                                    let a16 = vmovl_s8(vld1_s8(q8.add(32 * k + l0)));
                                    let u = match k {
                                        0 => vorrq_s16(vandq_s16(s1, m4), vshlq_n_s16(vandq_s16(sh, m3), 4)),
                                        1 => vorrq_s16(vandq_s16(s2, m4), vshlq_n_s16(vandq_s16(vshrq_n_s16(sh, 2), m3), 4)),
                                        2 => vorrq_s16(vandq_s16(vshrq_n_s16(s1, 4), m4), vshlq_n_s16(vandq_s16(vshrq_n_s16(sh, 4), m3), 4)),
                                        _ => vorrq_s16(vandq_s16(vshrq_n_s16(s2, 4), m4), vshlq_n_s16(vandq_s16(vshrq_n_s16(sh, 6), m3), 4)),
                                    };
                                    acc = vaddq_s32(acc, vpaddlq_s16(vmulq_s16(u, a16)));
                                }
                                sumi += wb.scales[8 * half + is + 2 * k] as i32 * vaddvq_s32(acc);
                            }
                        }
                    }
                    let mut corr = 0i32;
                    for g in 0..16 {
                        corr += wb.scales[g] as i32 * ab.bsums[g] as i32;
                    }
                    let sumi = sumi - 32 * corr;
                    sumf[r][c] += f16_to_f32(wb.d) * ab.d * sumi as f32;
                }
            }
        }
        for r in 0..MR {
            for c in 0..NR {
                *out.add(r * ldo + c) = sumf[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------- Q8_0 × Q8_0

/// Q8_0 × Q8_0, bit-identical to [`crate::quant::dot_q80_q80`]: signed ×
/// signed through `vmull_s8`, exact i32.
pub unsafe fn tile_q80<const MR: usize, const NR: usize>(
    w: *const u8,
    wrb: usize,
    a: *const u8,
    arb: usize,
    nb: usize,
    out: *mut f32,
    ldo: usize,
) {
    unsafe {
        let mut sumf = [[0f32; NR]; MR];
        for i in 0..nb {
            for r in 0..MR {
                let ab = &*(a.add(r * arb) as *const BlockQ80).add(i);
                for c in 0..NR {
                    let wb = &*(w.add(c * wrb) as *const BlockQ80).add(i);
                    let mut acc = vdupq_n_s32(0);
                    for k in 0..4 {
                        let p = vmull_s8(vld1_s8(wb.qs.as_ptr().add(8 * k)), vld1_s8(ab.qs.as_ptr().add(8 * k)));
                        acc = vaddq_s32(acc, vpaddlq_s16(p));
                    }
                    let sumi = vaddvq_s32(acc);
                    sumf[r][c] += f16_to_f32(wb.d) * f16_to_f32(ab.d) * sumi as f32;
                }
            }
        }
        for r in 0..MR {
            for c in 0..NR {
                *out.add(r * ldo + c) = sumf[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------- F16 and F32 weights × f32

/// F16 weights against f32 activations, bit-identical to
/// [`crate::quant::dot_f16_f32`]: eight lanes as two 4-lane accumulators,
/// paired elementwise at the end (the scalar `lanes_sum` pairs acc[j] with
/// acc[j + 4]), then the scalar tail. A tail under 8 is summed after the
/// lanes, as the scalar reference does.
pub unsafe fn tile_f16<const MR: usize, const NR: usize>(
    w: *const u8,
    wrb: usize,
    a: *const u8,
    arb: usize,
    k: usize,
    out: *mut f32,
    ldo: usize,
) {
    unsafe {
        let k8 = k / 8 * 8;
        for r in 0..MR {
            for c in 0..NR {
                let wp = w.add(c * wrb);
                let ap = a.add(r * arb);
                let mut acc_lo = vdupq_n_f32(0.0);
                let mut acc_hi = vdupq_n_f32(0.0);
                let mut i = 0;
                while i < k8 {
                    let av = vld1q_f32(ap.add(4 * i) as *const f32);
                    let wv = vcvt_f32_f16(vreinterpret_f16_s16(vld1_s16(wp.add(2 * i) as *const i16)));
                    acc_lo = vaddq_f32(acc_lo, vmulq_f32(wv, av));
                    let av2 = vld1q_f32(ap.add(4 * (i + 4)) as *const f32);
                    let wv2 = vcvt_f32_f16(vreinterpret_f16_s16(vld1_s16(wp.add(2 * (i + 4)) as *const i16)));
                    acc_hi = vaddq_f32(acc_hi, vmulq_f32(wv2, av2));
                    i += 8;
                }
                // vaddq is elementwise, not the pairwise vpaddq: the scalar lanes_sum pairs
                // acc[j] with acc[j + 4], then (x0 + x2) + (x1 + x3) in scalar.
                let x = vaddq_f32(acc_lo, acc_hi);
                let mut o = [0f32; 4];
                vst1q_f32(o.as_mut_ptr(), x);
                let mut s = (o[0] + o[2]) + (o[1] + o[3]);
                for j in k8..k {
                    s += f16_to_f32(*(wp.add(2 * j) as *const u16)) * *(ap.add(4 * j) as *const f32);
                }
                *out.add(r * ldo + c) = s;
            }
        }
    }
}

/// F32 weights against f32 activations, bit-identical to
/// [`crate::quant::dot_f32_f32`], in the same eight-lane order as
/// [`tile_f16`].
pub unsafe fn tile_f32<const MR: usize, const NR: usize>(
    w: *const u8,
    wrb: usize,
    a: *const u8,
    arb: usize,
    k: usize,
    out: *mut f32,
    ldo: usize,
) {
    unsafe {
        let k8 = k / 8 * 8;
        for r in 0..MR {
            for c in 0..NR {
                let wp = w.add(c * wrb);
                let ap = a.add(r * arb);
                let mut acc_lo = vdupq_n_f32(0.0);
                let mut acc_hi = vdupq_n_f32(0.0);
                let mut i = 0;
                while i < k8 {
                    let av = vld1q_f32(ap.add(4 * i) as *const f32);
                    acc_lo = vaddq_f32(acc_lo, vmulq_f32(vld1q_f32(wp.add(4 * i) as *const f32), av));
                    let av2 = vld1q_f32(ap.add(4 * (i + 4)) as *const f32);
                    acc_hi = vaddq_f32(acc_hi, vmulq_f32(vld1q_f32(wp.add(4 * (i + 4)) as *const f32), av2));
                    i += 8;
                }
                // vaddq is elementwise, not the pairwise vpaddq — see [`tile_f16`].
                let x = vaddq_f32(acc_lo, acc_hi);
                let mut o = [0f32; 4];
                vst1q_f32(o.as_mut_ptr(), x);
                let mut s = (o[0] + o[2]) + (o[1] + o[3]);
                for j in k8..k {
                    s += *(wp.add(4 * j) as *const f32) * *(ap.add(4 * j) as *const f32);
                }
                *out.add(r * ldo + c) = s;
            }
        }
    }
}

/// The register tiles every non-interleaved format offers, (activation rows, weight rows).
pub const TILES: [(usize, usize); 16] =
    [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (6, 1), (6, 2), (8, 1)];

pub fn tile_fn(ty: WType, mr: usize, nr: usize) -> Option<TileFn> {
    macro_rules! pick {
        ($f:ident) => {
            match (mr, nr) {
                (1, 1) => Some($f::<1, 1> as TileFn),
                (1, 2) => Some($f::<1, 2> as TileFn),
                (1, 3) => Some($f::<1, 3> as TileFn),
                (1, 4) => Some($f::<1, 4> as TileFn),
                (2, 1) => Some($f::<2, 1> as TileFn),
                (2, 2) => Some($f::<2, 2> as TileFn),
                (2, 3) => Some($f::<2, 3> as TileFn),
                (2, 4) => Some($f::<2, 4> as TileFn),
                (3, 1) => Some($f::<3, 1> as TileFn),
                (3, 2) => Some($f::<3, 2> as TileFn),
                (4, 1) => Some($f::<4, 1> as TileFn),
                (4, 2) => Some($f::<4, 2> as TileFn),
                (4, 3) => Some($f::<4, 3> as TileFn),
                (6, 1) => Some($f::<6, 1> as TileFn),
                (6, 2) => Some($f::<6, 2> as TileFn),
                (8, 1) => Some($f::<8, 1> as TileFn),
                _ => None,
            }
        };
    }
    match ty {
        WType::Q4K => pick!(tile_q4k),
        WType::Q6K => pick!(tile_q6k),
        WType::Q80 => pick!(tile_q80),
        WType::F16 => pick!(tile_f16),
        WType::F32 => pick!(tile_f32),
        WType::Q4Kx8 => None,
    }
}

// ---------------------------------------------------------------- Q4_K × Q8_K, our interleaved layout

/// MR activation rows × 8·G weight rows over [`BlockQ4Kx8`] groups (stride
/// `wgs` bytes), bit-identical to [`crate::quant::dot_q4kx8_q8k`]. Rows 2h
/// and 2h + 1 come from bytes 8h..8h + 8 of each 32-byte chunk, and the four
/// matching activation bytes are duplicated into both halves of the i16
/// lanes, so one `vmovl` pair feeds both rows' products. The kernel stores 8
/// floats per (row, group) at `out[r * ldo + 8 * g + c]`: callers pass
/// `ldo = 8·G`.
pub unsafe fn tile_q4kx8<const MR: usize, const G: usize>(
    w: *const u8,
    wgs: usize,
    a: *const u8,
    arb: usize,
    nb: usize,
    out: *mut f32,
    ldo: usize,
) {
    unsafe {
        let m4 = vdupq_n_s16(0xF);
        let mut sumf = [[[0f32; 8]; G]; MR];
        for i in 0..nb {
            for r in 0..MR {
                let ab = &*(a.add(r * arb) as *const BlockQ8K).add(i);
                for g in 0..G {
                    let bp = &*((w.add(g * wgs) as *const BlockQ4Kx8).add(i));
                    let mut sumi = [0i32; 8];
                    for j64 in 0..4 {
                        for h in 0..4 {
                            let mut acc_lo = vdupq_n_s32(0);
                            let mut acc_hi = vdupq_n_s32(0);
                            for q in 0..8 {
                                let s16 = vmovl_s8(vld1_s8(bp.qs.as_ptr().add(32 * (8 * j64 + q) + 8 * h) as *const i8));
                                let wlo = vandq_s16(s16, m4);
                                let whi = vandq_s16(vshrq_n_s16(s16, 4), m4);
                                let xlo = std::ptr::read_unaligned(ab.qs.as_ptr().add(64 * j64 + 4 * q) as *const i32);
                                let alo = vmovl_s8(vget_low_s8(vreinterpretq_s8_s32(vdupq_n_s32(xlo))));
                                let xhi = std::ptr::read_unaligned(ab.qs.as_ptr().add(64 * j64 + 32 + 4 * q) as *const i32);
                                let ahi = vmovl_s8(vget_low_s8(vreinterpretq_s8_s32(vdupq_n_s32(xhi))));
                                acc_lo = vaddq_s32(acc_lo, vpaddlq_s16(vmulq_s16(wlo, alo)));
                                acc_hi = vaddq_s32(acc_hi, vpaddlq_s16(vmulq_s16(whi, ahi)));
                            }
                            let lo0 = vgetq_lane_s32(acc_lo, 0) + vgetq_lane_s32(acc_lo, 1);
                            let lo1 = vgetq_lane_s32(acc_lo, 2) + vgetq_lane_s32(acc_lo, 3);
                            let hi0 = vgetq_lane_s32(acc_hi, 0) + vgetq_lane_s32(acc_hi, 1);
                            let hi1 = vgetq_lane_s32(acc_hi, 2) + vgetq_lane_s32(acc_hi, 3);
                            sumi[2 * h] += bp.scales[2 * j64][2 * h] as i32 * lo0 + bp.scales[2 * j64 + 1][2 * h] as i32 * hi0;
                            sumi[2 * h + 1] += bp.scales[2 * j64][2 * h + 1] as i32 * lo1 + bp.scales[2 * j64 + 1][2 * h + 1] as i32 * hi1;
                        }
                    }
                    let mut summ = [0i32; 8];
                    for j in 0..8 {
                        for c in 0..8 {
                            summ[c] += bp.mins[j][c] as i32 * (ab.bsums[2 * j] as i32 + ab.bsums[2 * j + 1] as i32);
                        }
                    }
                    for c in 0..8 {
                        let d = f16_to_f32(bp.d[c]) * ab.d;
                        let dmin = f16_to_f32(bp.dmin[c]) * ab.d;
                        sumf[r][g][c] += d * sumi[c] as f32 - dmin * summ[c] as f32;
                    }
                }
            }
        }
        for r in 0..MR {
            for g in 0..G {
                for c in 0..8 {
                    *out.add(r * ldo + 8 * g + c) = sumf[r][g][c];
                }
            }
        }
    }
}

/// The interleaved tiles, (activation rows, groups of 8 weight rows).
pub const TILES_X8: [(usize, usize); 11] = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2), (6, 1), (8, 1)];

pub fn tile_x8_fn(mr: usize, g: usize) -> Option<TileFn> {
    match (mr, g) {
        (1, 1) => Some(tile_q4kx8::<1, 1> as TileFn),
        (1, 2) => Some(tile_q4kx8::<1, 2> as TileFn),
        (1, 4) => Some(tile_q4kx8::<1, 4> as TileFn),
        (2, 1) => Some(tile_q4kx8::<2, 1> as TileFn),
        (2, 2) => Some(tile_q4kx8::<2, 2> as TileFn),
        (3, 1) => Some(tile_q4kx8::<3, 1> as TileFn),
        (3, 2) => Some(tile_q4kx8::<3, 2> as TileFn),
        (4, 1) => Some(tile_q4kx8::<4, 1> as TileFn),
        (4, 2) => Some(tile_q4kx8::<4, 2> as TileFn),
        (6, 1) => Some(tile_q4kx8::<6, 1> as TileFn),
        (8, 1) => Some(tile_q4kx8::<8, 1> as TileFn),
        _ => None,
    }
}