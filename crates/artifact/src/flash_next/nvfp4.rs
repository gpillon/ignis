//! Qwen4-35B-A3B's routed experts in NVFP4 (GitHub #845, spec #842,
//! flash-next-layout.md §15): one expert projection's record, its divisor,
//! and the published checkpoint's dequantization they are held to.
//!
//! A record ([`LAYOUT`]) is the 27B's NVFP4 layout (`blockscale-k16-m128x4-v1`:
//! the packed E2M1 codes, zeros to a multiple of 256, the swizzled E4M3FN
//! block scales, the FP32 weight divisor), then the FP32 weight scale the
//! divisor was made from, as the checkpoint stores it, then zeros to a
//! multiple of 256 bytes: a layer's records sit back to back on the
//! residency's slot alignment. The gate/up record is one plane, gate's rows
//! first, as a trellis record is; down's is another. Each layer has two
//! activation divisors, gate/up's and down's, which its experts share.
//!
//! Every divisor follows ignis's convention, `d = binary32(2688 / amax)`. The
//! checkpoint stores `scale = amax / 2688`, so `d` is the scale's reciprocal
//! rounded to nearest ([`divisor_of`]). About one scale in seven is not the
//! binary32 reciprocal of any binary32, so its divisor's reciprocal is one
//! unit in the last place from it: the record keeps the scale too, and with
//! it decodes to the checkpoint's own values exactly ([`Words::dequantized`]).
//!
//! GitHub #963: [`quantize`] writes the words of a BF16 matrix by Model
//! Optimizer's weight rule, and [`reencode`] the work tree of an abliteration,
//! the published records but those whose weights it changed.

use super::{FlashNextGeometry, Projection};
use crate::{block_scale_geometry, fail, tensor_encoded_size, NumericFormat, Result, StorageLayout};

pub mod checkpoint;
pub mod convert;
pub mod fixture;
pub mod pack;
pub mod quantize;
pub mod reencode;

/// An NVFP4 record's format code.
pub const FORMAT: NumericFormat = NumericFormat::Nvfp4;

/// An NVFP4 record's layout.
pub const LAYOUT: StorageLayout = StorageLayout::BlockScaleK16M128x4ExpertV1;

/// The expert format tag of an NVFP4 record in a work tree's `experts.idx`
/// (an entry's byte 3, where a trellis record stores its `2·K`): never a
/// trellis width, which is at most 12.
pub const TAG: u8 = 0x80;

/// The E2M1 values of the sixteen codes (bit 3 the sign).
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The bytes of one NVFP4 record of `projection`'s shape.
pub fn record_bytes(geometry: &FlashNextGeometry, projection: Projection) -> Result<u64> {
    tensor_encoded_size(LAYOUT, FORMAT, &geometry.projection_shape(projection))
}

/// The object name of layer `layer`'s activation divisor for `projection`, a
/// rank-0 FP32 its experts share.
pub fn divisor_name(layer: usize, projection: Projection) -> String {
    format!("layers.{layer}.mlp.experts.{}.input_scale_divisor", projection.suffix())
}

/// The object name of the checkpoint's activation scale that divisor was made
/// from, a rank-0 FP32 as the checkpoint stores it.
pub fn scale_name(layer: usize, projection: Projection) -> String {
    format!("layers.{layer}.mlp.experts.{}.input_scale", projection.suffix())
}

/// One NVFP4 matrix `[rows, columns]` as its words: the packed E2M1 codes,
/// row-major, two to a byte with the even column in the low nibble; the
/// E4M3FN block scales in their natural order, `[rows, columns / 16]`; the
/// checkpoint's FP32 weight scale (its `weight_scale_2`), and the divisor made
/// from it.
#[derive(Debug, Clone, PartialEq)]
pub struct Words {
    pub rows: u64,
    pub columns: u64,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub scale: f32,
    pub divisor: f32,
}

impl Words {
    /// Element `(row, column)` as NVIDIA's Model Optimizer, which made the
    /// checkpoint, dequantizes it (`NVFP4QTensor.dequantize`): the block
    /// scale times the weight scale in FP32, times the code's E2M1 value in
    /// FP32, then BF16, the original weights' type. As BF16 bits.
    pub fn dequantized(&self, row: u64, column: u64) -> u16 {
        let byte = self.codes[((row * self.columns + column) / 2) as usize];
        let code = if column % 2 == 0 { byte & 15 } else { byte >> 4 };
        let block = self.scales[(row * (self.columns / 16) + column / 16) as usize];
        bf16_bits(E2M1[usize::from(code)] * (crate::fp8::e4m3_to_f32(block) * self.scale))
    }
}

/// Where the block scale of `row` and 16-column `group` sits in the scale
/// plane of a matrix `columns` wide: `blockscale-k16-m128x4-v1`'s swizzle, 128
/// rows by 4 groups to a 512-byte tile, the tiles row-major.
pub fn scale_position(row: u64, group: u64, columns: u64) -> u64 {
    let k_tiles = columns / 64;
    ((((row / 128) * k_tiles + group / 4) * 32 + row % 32) * 4 + (row % 128) / 32) * 4 + group % 4
}

/// The record of `words`.
pub fn encode(words: &Words) -> Result<Vec<u8>> {
    let shape = [words.rows, words.columns];
    let g = block_scale_geometry(FORMAT, &shape)?;
    if words.codes.len() as u64 != g.code_plane_bytes || words.scales.len() as u64 != g.scale_plane_bytes {
        return Err(fail(format!(
            "an NVFP4 {shape:?} matrix has {} code and {} scale bytes, not {} and {}",
            g.code_plane_bytes,
            g.scale_plane_bytes,
            words.codes.len(),
            words.scales.len()
        )));
    }
    if let Some(at) = words.scales.iter().position(|&s| s & 0x80 != 0 || s == 0x7F) {
        return Err(fail(format!("NVFP4 block scale {at} is {:#04x}: not a nonnegative finite E4M3FN", words.scales[at])));
    }
    for (what, value) in [("weight scale", words.scale), ("weight divisor", words.divisor)] {
        if !(value.is_finite() && value > 0.0) {
            return Err(fail(format!("the NVFP4 {what} {value:e} is not finite and positive")));
        }
    }
    let mut record = vec![0u8; tensor_encoded_size(LAYOUT, FORMAT, &shape)? as usize];
    record[..words.codes.len()].copy_from_slice(&words.codes);
    let (groups, scales) = (words.columns / 16, g.scale_plane_offset as usize);
    for row in 0..words.rows {
        for group in 0..groups {
            record[scales + scale_position(row, group, words.columns) as usize] = words.scales[(row * groups + group) as usize];
        }
    }
    let divisor = g.weight_divisor_offset as usize;
    record[divisor..divisor + 4].copy_from_slice(&words.divisor.to_le_bytes());
    record[divisor + 4..divisor + 8].copy_from_slice(&words.scale.to_le_bytes());
    Ok(record)
}

/// The words of a record of `shape`, [`encode`]'s inverse; a record of
/// another size, or whose padding is not zeros, is refused.
pub fn decode(record: &[u8], shape: [u64; 2]) -> Result<Words> {
    let g = block_scale_geometry(FORMAT, &shape)?;
    let size = tensor_encoded_size(LAYOUT, FORMAT, &shape)?;
    if record.len() as u64 != size {
        return Err(fail(format!("an NVFP4 {shape:?} record is {size} bytes, not {}", record.len())));
    }
    let (code_end, scales, divisor) = (g.code_plane_bytes as usize, g.scale_plane_offset as usize, g.weight_divisor_offset as usize);
    if record[code_end..scales].iter().chain(&record[divisor + 8..]).any(|&b| b != 0) {
        return Err(fail("an NVFP4 record's padding is not zeros"));
    }
    let [rows, columns] = shape;
    let groups = columns / 16;
    let mut natural = vec![0u8; g.scale_plane_bytes as usize];
    for row in 0..rows {
        for group in 0..groups {
            natural[(row * groups + group) as usize] = record[scales + scale_position(row, group, columns) as usize];
        }
    }
    let word = |at: usize| f32::from_le_bytes(record[at..at + 4].try_into().expect("4 bytes"));
    Ok(Words { rows, columns, codes: record[..code_end].to_vec(), scales: natural, scale: word(divisor + 4), divisor: word(divisor) })
}

/// The divisor of a checkpoint scale, weight or activation: its reciprocal
/// rounded to nearest. A scale that is not finite and positive, or whose
/// reciprocal is not, is refused.
pub fn divisor_of(scale: f32) -> Result<f32> {
    let divisor = 1.0f32 / scale;
    if !(scale.is_finite() && scale > 0.0 && divisor.is_finite()) {
        return Err(fail(format!("the scale {scale:e} has no binary32 divisor")));
    }
    Ok(divisor)
}

/// How a divisor's binary32 reciprocal stands to the scale it was made from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reciprocal {
    /// It is the scale.
    Scale,
    /// It is not, and no binary32's is: the reciprocal never increases with
    /// the divisor, and the divisor's neighbour on the scale's side already
    /// has its reciprocal past the scale.
    Unreachable,
    /// It is not, and the divisor's neighbour does not show that no
    /// binary32's is: a divisor nearer the scale's reciprocal might reach it.
    Missed,
}

/// How `divisor`'s binary32 reciprocal stands to `scale`.
pub fn reciprocal(scale: f32, divisor: f32) -> Reciprocal {
    let at = 1.0f32 / divisor;
    let next = |steps: i32| 1.0f32 / f32::from_bits(divisor.to_bits().wrapping_add_signed(steps));
    match at.partial_cmp(&scale) {
        Some(std::cmp::Ordering::Equal) => Reciprocal::Scale,
        Some(std::cmp::Ordering::Greater) if next(1) < scale => Reciprocal::Unreachable,
        Some(std::cmp::Ordering::Less) if next(-1) > scale => Reciprocal::Unreachable,
        _ => Reciprocal::Missed,
    }
}

/// An FP32 rounded to the nearest BF16 (ties to even), as BF16 bits.
pub fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn words(rows: u64, columns: u64) -> Words {
        let codes = (0..rows).flat_map(|r| (0..columns / 2).map(move |c| ((r * 31 + c * 7) % 256) as u8)).collect();
        let scales = (0..rows).flat_map(|r| (0..columns / 16).map(move |g| ((r + g * 5) % 127) as u8)).collect();
        Words { rows, columns, codes, scales, scale: 1.25, divisor: 0.75 }
    }

    /// The swizzle and the planes are the 27B encoder's: its `nvfp4_layout`
    /// (tools/27b-nvfp4-converter/encode.py), given these words, writes a
    /// payload of this SHA-256, which a record follows with the scale and
    /// zeros to 256.
    #[test]
    fn a_record_is_the_27b_encoders_payload_then_its_scale() {
        let words = words(256, 128);
        let record = encode(&words).unwrap();
        assert_eq!(record.len(), 18_688, "18,436 bytes and the scale, then zeros to 256");
        let payload: String = Sha256::digest(&record[..18_436]).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(payload, "4e5dc61340801dad02a983067d5a37d27179f7e0d41299317508eadf0f1ee578");
        assert_eq!(record[18_436..18_440], 1.25f32.to_le_bytes());
        assert!(record[18_440..].iter().all(|&b| b == 0));
        // The encoder's scale bytes by hand: the tile's first four are row
        // 0's groups 0..3, the next four row 32's.
        assert_eq!(&record[16_384..16_392], &[0, 5, 10, 15, 32, 37, 42, 47]);
        assert_eq!(decode(&record, [256, 128]).unwrap(), words);
    }

    #[test]
    fn a_record_with_other_bytes_in_its_padding_is_refused() {
        let words = Words { rows: 128, columns: 64, codes: vec![0x21; 4096], scales: vec![0x38; 512], scale: 0.5, divisor: 2.0 };
        let mut record = encode(&words).unwrap();
        *record.last_mut().unwrap() = 1;
        assert!(decode(&record, [128, 64]).unwrap_err().to_string().contains("padding"));
        let err = decode(&record[..4608], [128, 64]).unwrap_err().to_string();
        assert!(err.contains("4864 bytes, not 4608"), "{err}");
        let negative = Words { scales: vec![0xB8; 512], ..words.clone() };
        assert!(encode(&negative).unwrap_err().to_string().contains("0xb8"));
        let unscaled = Words { scale: 0.0, ..words };
        assert!(encode(&unscaled).unwrap_err().to_string().contains("weight scale"));
    }

    /// Two scales of the checkpoint, layer 0's activation scales: gate/up's
    /// is its divisor's reciprocal; down's is no binary32's, and its divisor's
    /// is one unit in the last place from it.
    #[test]
    fn a_divisor_is_the_scales_reciprocal_rounded_to_nearest() {
        let gate_up = f32::from_bits(0x3AD6_DB6E);
        let d = divisor_of(gate_up).unwrap();
        assert_eq!(d.to_bits(), 0x4418_82B9);
        assert_eq!(reciprocal(gate_up, d), Reciprocal::Scale);

        let down = f32::from_bits(0x3BF5_5556);
        let d = divisor_of(down).unwrap();
        assert_eq!(d.to_bits(), 0x4305_90B2);
        assert_eq!((1.0f32 / d).to_bits(), 0x3BF5_5555);
        assert_eq!(reciprocal(down, d), Reciprocal::Unreachable);
        for steps in -3..=3 {
            assert_ne!(1.0f32 / f32::from_bits(d.to_bits().wrapping_add_signed(steps)), down, "{steps}");
        }
        assert_eq!(reciprocal(down, f32::from_bits(d.to_bits() + 4)), Reciprocal::Missed);

        assert_eq!(divisor_of(2.0f32.powi(-9)).unwrap(), 512.0);
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(divisor_of(scale).is_err(), "{scale:e}");
        }
    }

    /// Model Optimizer's dequantization by hand: code 5 (3.0) under block
    /// scale 0x38 (1.0) and a weight scale of 0.25 is 0.75 (BF16 0x3F40);
    /// code 13 is -3.0, the high nibble the odd column.
    #[test]
    fn an_element_dequantizes_as_the_checkpoints_tool_does() {
        let words = Words { rows: 128, columns: 64, codes: vec![0xD5; 4096], scales: vec![0x38; 512], scale: 0.25, divisor: 4.0 };
        assert_eq!(words.dequantized(0, 0), 0x3F40);
        assert_eq!(words.dequantized(0, 1), 0xBF40);
        assert_eq!(bf16_bits(1.0 + 2.0f32.powi(-8)), 0x3F80, "a tie rounds to even");
        assert_eq!(bf16_bits(1.0 + 3.0 * 2.0f32.powi(-8)), 0x3F82);
    }
}
