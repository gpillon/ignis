//! The NVFP4 encoder (GitHub #963, flash-next-layout.md §15.2): a BF16 matrix
//! as NVFP4 [`Words`], weight-only, by the rule NVIDIA's Model Optimizer
//! exports a weight with, in the FP32 arithmetic its GPU export runs: every
//! division is a multiplication by the divisor's FP32 reciprocal.
//!
//! - The weight scale is `fp32(amax · fp32(1 / 2688))`, `amax` the matrix's
//!   largest magnitude: 2688 is 6 · 448, the largest E2M1 value times the
//!   largest E4M3FN one.
//! - A group of 16 along a row has the block scale
//!   `e4m3(fp32(fp32(bamax · fp32(1 / 6)) · fp32(1 / scale)))`, `bamax` its
//!   largest magnitude, rounded to nearest even; a group whose `bamax · 1/6` is
//!   zero gets 1.0 (0x38).
//! - An element `w` is `x = fp32(w · fp32(1 / fp32(e4m3 · scale)))` rounded to
//!   the nearest E2M1 magnitude, as Model Optimizer's `_cast_fp4` rounds: a tie
//!   at 0.75, 1.75 or 3.5 goes up and one at 0.25, 1.25, 2.5 or 5 goes down
//!   (to the even code), past 5 is 6; the sign bit is `x < 0`, so a negative
//!   that rounds to zero is code 8 and a negative zero is code 0.
//!
//! The published NVFP4 checkpoint's records hold the weight scale and the
//! codes to this arithmetic bit for bit, the reciprocals included (the oracle,
//! [`super::reencode`]). Its block scales are not the maxima's: its model card
//! says the checkpoint was calibrated with `local_hessian`, which picks each
//! block scale against the calibration's activations. [`quantize_with`]
//! encodes under given block scales, which is how the oracle holds the codes;
//! [`quantize_on`] keeps a published record's scales and divisor and rounds
//! other weights' codes on them (`reencode --scales published`).

use super::{divisor_of, Words};
use crate::fp8::{e4m3_from_f32, e4m3_to_f32};
use crate::{fail, Result};

/// A group's elements, along a row.
pub const GROUP: u64 = 16;

/// The block scale of a group whose largest magnitude is zero: 1.0.
pub const ONE: u8 = 0x38;

/// The E2M1 magnitudes' rounding bounds, and which of them a tie rounds up at.
const BOUNDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
const UP: [bool; 7] = [false, true, false, true, false, true, false];

/// What the rule is, for a work tree's record.
pub const RULE: &str = "Model Optimizer's NVFP4 weight export, weight-only from the matrix's maxima: \
     scale = fp32(amax * fp32(1/2688)); block = e4m3_rne(fp32(fp32(bamax * fp32(1/6)) * fp32(1/scale))), 1.0 for a zero group; \
     code = e2m1(fp32(w * fp32(1/fp32(e4m3(block) * scale)))), ties at 0.75/1.75/3.5 up and at 0.25/1.25/2.5/5 down, sign bit x < 0";

/// How a code is rounded under its scales, the end of [`RULE`].
pub const CODE_RULE: &str = "code = e2m1(fp32(w * fp32(1/fp32(e4m3(block) * scale)))), ties at 0.75/1.75/3.5 up and at 0.25/1.25/2.5/5 down, sign bit x < 0";

/// The weight scale of a matrix whose largest magnitude is `amax`.
pub fn weight_scale(amax: f32) -> f32 {
    amax * (1.0f32 / 2688.0)
}

/// The block scale, an E4M3FN code, of a group whose largest magnitude is
/// `amax` in a matrix of weight scale `scale`.
pub fn block_scale(amax: f32, scale: f32) -> u8 {
    let per_block = amax * (1.0f32 / 6.0);
    if per_block == 0.0 {
        return ONE;
    }
    e4m3_from_f32(per_block * (1.0f32 / scale))
}

/// What a group of block scale `block`, in a matrix of weight scale `scale`,
/// multiplies its elements by before they are rounded.
pub fn reciprocal(block: u8, scale: f32) -> f32 {
    1.0f32 / (e4m3_to_f32(block) * scale)
}

/// The E2M1 code of the scaled element `x`: a NaN is code 0, an infinity the
/// largest magnitude.
pub fn code(x: f32) -> u8 {
    let a = x.abs();
    let mut code = 0u8;
    for (bound, up) in BOUNDS.into_iter().zip(UP) {
        if a > bound || (a == bound && up) {
            code += 1;
        }
    }
    if x < 0.0 { code | 8 } else { code }
}

/// The BF16 bits `bits` as an FP32.
fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn check_shape(weights: &[u16], rows: u64, columns: u64) -> Result<()> {
    if weights.len() as u64 != rows * columns || columns % GROUP != 0 {
        return Err(fail(format!("{} BF16 words are not a [{rows}, {columns}] matrix of groups of {GROUP}", weights.len())));
    }
    if let Some(at) = weights.iter().position(|&w| !widen(w).is_finite()) {
        return Err(fail(format!("element ({}, {}) of the BF16 matrix is not finite", at as u64 / columns, at as u64 % columns)));
    }
    Ok(())
}

/// The packed codes of `weights` (`[rows, columns]` BF16, row-major) under
/// the block scales `scales` (`[rows, columns / 16]`) and the weight scale
/// `scale`: two to a byte, the even column in the low nibble.
fn codes(weights: &[u16], scales: &[u8], scale: f32) -> Vec<u8> {
    let mut codes = vec![0u8; weights.len() / 2];
    for ((group, out), &block) in weights.chunks_exact(GROUP as usize).zip(codes.chunks_exact_mut(GROUP as usize / 2)).zip(scales) {
        let r = reciprocal(block, scale);
        for (byte, pair) in out.iter_mut().zip(group.chunks_exact(2)) {
            *byte = code(widen(pair[0]) * r) | code(widen(pair[1]) * r) << 4;
        }
    }
    codes
}

/// The NVFP4 words of the BF16 matrix `weights` (`[rows, columns]`,
/// row-major), every scale from its maxima. A matrix of zeros has no weight
/// scale, and is refused.
pub fn quantize(weights: &[u16], rows: u64, columns: u64) -> Result<Words> {
    check_shape(weights, rows, columns)?;
    let amax = weights.iter().map(|&w| widen(w).abs()).fold(0.0f32, f32::max);
    let scale = weight_scale(amax);
    if scale == 0.0 {
        return Err(fail(format!("a [{rows}, {columns}] matrix of zeros has no NVFP4 weight scale")));
    }
    let scales: Vec<u8> = weights
        .chunks_exact(GROUP as usize)
        .map(|group| block_scale(group.iter().map(|&w| widen(w).abs()).fold(0.0f32, f32::max), scale))
        .collect();
    let codes = codes(weights, &scales, scale);
    Ok(Words { rows, columns, codes, scales, scale, divisor: divisor_of(scale)? })
}

/// The NVFP4 words of the BF16 matrix `weights` under the block scales
/// `scales` (`[rows, columns / 16]`, natural order) and the weight scale
/// `scale` given: the codes alone are the rule's.
pub fn quantize_with(weights: &[u16], rows: u64, columns: u64, scales: &[u8], scale: f32) -> Result<Words> {
    check_shape(weights, rows, columns)?;
    if scales.len() as u64 != rows * columns / GROUP {
        return Err(fail(format!("a [{rows}, {columns}] matrix has {} block scales, not {}", rows * columns / GROUP, scales.len())));
    }
    let codes = codes(weights, scales, scale);
    Ok(Words { rows, columns, codes, scales: scales.to_vec(), scale, divisor: divisor_of(scale)? })
}

/// The squared weight error of `words` against the BF16 matrix `weights` it
/// encodes: the sum, in f64 and in row-major order, of `(w - v)²`, `v` each
/// element's value `e2m1 · fp32(e4m3(block) · scale)` in FP32.
pub fn squared_error(weights: &[u16], words: &Words) -> f64 {
    let mut sum = 0.0f64;
    for ((group, codes), &block) in weights.chunks_exact(GROUP as usize).zip(words.codes.chunks_exact(GROUP as usize / 2)).zip(&words.scales) {
        let step = e4m3_to_f32(block) * words.scale;
        for (pair, &byte) in group.chunks_exact(2).zip(codes) {
            for (w, code) in [(pair[0], byte & 15), (pair[1], byte >> 4)] {
                let error = f64::from(widen(w)) - f64::from(super::E2M1[usize::from(code)] * step);
                sum += error * error;
            }
        }
    }
    sum
}

/// The NVFP4 words of the BF16 matrix `weights` on the scales of the record
/// `published` of its shape: its weight scale, divisor and block scales kept,
/// the codes the rule's under them.
pub fn quantize_on(weights: &[u16], published: &Words) -> Result<Words> {
    let mut words = quantize_with(weights, published.rows, published.columns, &published.scales, published.scale)?;
    words.divisor = published.divisor;
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::nvfp4::bf16_bits;

    /// The scaled elements on a bound: up at 0.75, 1.75 and 3.5, down at the
    /// others; past 5 is 6, and the sign is `x < 0`.
    #[test]
    fn an_element_rounds_as_cast_fp4_does() {
        let at = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
        assert_eq!(at.map(code), [0, 2, 2, 4, 4, 6, 6]);
        assert_eq!(at.map(|x| code(-x)), [8, 10, 10, 12, 12, 14, 14]);
        assert_eq!([0.2499, 0.2501, 4.9999, 5.0001, 6.0, 1e9, f32::INFINITY].map(code), [0, 1, 6, 7, 7, 7, 7]);
        assert_eq!(code(-0.1), 8, "a negative that rounds to zero keeps its sign");
        assert_eq!(code(-0.0), 0, "a negative zero is not below zero");
        assert_eq!(code(f32::NAN), 0);
        assert_eq!(code(f32::NEG_INFINITY), 15);
    }

    /// Elements of the published checkpoint whose exact quotient sits on a
    /// bound: the record's code is the one the FP32 reciprocal gives, on
    /// either side of it (layer 1's down projection, experts 3 and 4).
    #[test]
    fn the_reciprocal_decides_an_element_on_a_bound() {
        let cases = [
            (0xBCAEu16, 0x6Cu8, 0x3904_9249u32, 1.75f32, 11u8),
            (0x3C68, 0x68, 0x3904_9249, 1.75, 4),
            (0xBD2E, 0x6C, 0x3904_9249, 3.5, 13),
            (0x3CE8, 0x68, 0x3904_9249, 3.5, 6),
            (0xBBB4, 0x67, 0x3900_0000, 0.75, 10),
            (0xBC16, 0x67, 0x3900_0000, 1.25, 11),
            (0x3C96, 0x67, 0x3900_0000, 2.5, 5),
            (0x3D16, 0x67, 0x3900_0000, 5.0, 7),
        ];
        for (w, block, scale, bound, expected) in cases {
            let scale = f32::from_bits(scale);
            let quotient = widen(w) / (e4m3_to_f32(block) * scale);
            assert_eq!(quotient.abs(), bound, "{w:#06x}: the division is on the bound");
            let x = widen(w) * reciprocal(block, scale);
            assert_ne!(x.abs(), bound, "{w:#06x}: the reciprocal is not");
            assert_eq!(code(x), expected, "{w:#06x}");
        }
    }

    /// The weight scale is the maximum times the FP32 reciprocal of 2688: for
    /// layer 2 expert 5's down projection of the published checkpoint
    /// (amax 0.32421875) the record's scale is one unit in the last place above
    /// the quotient.
    #[test]
    fn the_weight_scale_is_the_maximum_times_a_reciprocal() {
        let amax = widen(0x3EA6);
        assert_eq!(weight_scale(amax).to_bits(), 0x38FC_F3D0);
        assert_eq!((amax / 2688.0).to_bits(), 0x38FC_F3CF);
        assert_eq!(weight_scale(widen(0x3EAE)).to_bits(), 0x3904_9249);
    }

    /// A group of zeros gets 1.0 and codes 0; the matrix's largest element
    /// gets the largest block scale, 448, and the largest code; negative zeros
    /// are code 0.
    #[test]
    fn a_zero_group_the_maximum_and_negative_zeros() {
        let (rows, columns) = (128u64, 64u64);
        let mut w: Vec<u16> = (0..rows * columns).map(|i| bf16_bits(((i * 37 % 101) as f32 - 50.0) * 0.001)).collect();
        w[16..32].fill(0x8000);
        w[32..48].fill(0);
        w[100] = bf16_bits(-0.75);
        let words = quantize(&w, rows, columns).unwrap();
        assert_eq!(words.scale, weight_scale(0.75));
        assert_eq!((words.scales[1], words.scales[2]), (ONE, ONE));
        assert!(words.codes[8..24].iter().all(|&b| b == 0));
        assert_eq!(words.scales[100 / 16], 0x7E);
        assert_eq!(words.codes[50] & 15, 15, "-0.75 is -6 under the largest block scale");
        assert_eq!(words.divisor, 1.0 / words.scale);
        assert!(quantize(&vec![0u16; 2048], 128, 16).unwrap_err().to_string().contains("matrix of zeros"));
        assert!(quantize(&w[..100], 10, 10).is_err());
        let mut nan = w.clone();
        nan[64 * 3 + 5] = 0x7FC0;
        assert!(quantize(&nan, rows, columns).unwrap_err().to_string().contains("element (3, 5)"));
    }

    /// Under given block scales the codes alone are the rule's: a group whose
    /// block scale is zero multiplies by infinity, so its elements are the
    /// largest code or, zeros, code 0.
    #[test]
    fn codes_under_given_block_scales() {
        let w: Vec<u16> = (0..128u64 * 64).map(|i| bf16_bits(((i * 13 % 29) as f32 - 14.0) * 0.01)).collect();
        let words = quantize(&w, 128, 64).unwrap();
        assert_eq!(quantize_with(&w, 128, 64, &words.scales, words.scale).unwrap(), words);
        let mut scales = words.scales.clone();
        scales[0] = 0;
        let zero = quantize_with(&w, 128, 64, &scales, words.scale).unwrap();
        let expected: Vec<u8> = w[..16].chunks(2).map(|p| [p[0], p[1]].map(|b| code(widen(b) * f32::INFINITY))).map(|[a, b]| a | b << 4).collect();
        assert_eq!(zero.codes[..8], expected[..]);
        assert!(expected.iter().any(|&b| b & 15 == 0 || b >> 4 == 0) && expected.iter().any(|&b| b & 7 == 7));
        assert!(quantize_with(&w, 128, 64, &scales[1..], words.scale).is_err());
    }

    /// On a record's own scales the weights it was made from give it back,
    /// its divisor as it is; other weights keep its scales and take their own
    /// codes.
    #[test]
    fn codes_on_a_records_scales() {
        let w: Vec<u16> = (0..128u64 * 64).map(|i| bf16_bits(((i * 13 % 29) as f32 - 14.0) * 0.01)).collect();
        let words = quantize(&w, 128, 64).unwrap();
        assert_eq!(quantize_on(&w, &words).unwrap(), words);
        let odd = Words { divisor: f32::from_bits(words.divisor.to_bits() + 1), ..words.clone() };
        assert_eq!(quantize_on(&w, &odd).unwrap().divisor, odd.divisor, "the divisor is kept, not made again");
        let other: Vec<u16> = (0..128u64 * 64).map(|i| bf16_bits(((i * 7 % 31) as f32 - 15.0) * 0.01)).collect();
        let on = quantize_on(&other, &words).unwrap();
        assert_eq!((on.scale, &on.scales), (words.scale, &words.scales));
        assert_eq!(on.codes, quantize_with(&other, 128, 64, &words.scales, words.scale).unwrap().codes);
        assert_ne!(on.codes, words.codes);
        assert!(RULE.ends_with(CODE_RULE));
    }

    /// The squared error sums each element's distance to its value: a matrix
    /// of 0.5 is code 7 (6.0) under the largest block scale, almost exactly;
    /// one element's code made 6 (4.0) adds its distance to 4.0 · step and
    /// takes away its distance to 6.0 · step.
    #[test]
    fn the_squared_error_is_the_sum_over_the_elements() {
        let w = vec![bf16_bits(0.5); 128 * 16];
        let words = quantize(&w, 128, 16).unwrap();
        assert!(words.codes.iter().all(|&b| b == 0x77) && words.scales.iter().all(|&s| s == 0x7E));
        let step = f64::from(e4m3_to_f32(0x7E) * words.scale);
        let at = (0.5 - f64::from(6.0 * (e4m3_to_f32(0x7E) * words.scale))).powi(2);
        assert!((squared_error(&w, &words) - at * 2048.0).abs() <= at * 1e-9, "{} {}", squared_error(&w, &words), at * 2048.0);
        let mut bumped = words.clone();
        bumped.codes[0] = 0x76;
        let expected = squared_error(&w, &words) - at + (0.5 - 4.0 * step).powi(2);
        assert!((squared_error(&w, &bumped) - expected).abs() < 1e-15, "{} {expected}", squared_error(&w, &bumped));
    }
}
