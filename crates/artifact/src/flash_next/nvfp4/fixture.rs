//! A reduced checkpoint in the published one's layout (GitHub #845), for
//! tests: the routed experts of a model of `geometry`'s sizes as NVIDIA's
//! Model Optimizer exports them, in two shards behind an index, with a dense
//! tensor and the MTP head's fused BF16 experts beside them, which the
//! converter never reads. The words are a fixed function of their place.
//!
//! Every name, type and shape is the published checkpoint's, at the reduced
//! sizes: per expert and projection (`gate_proj`, `up_proj`, `down_proj`)
//! `weight` (U8 `[rows, columns / 2]`), `weight_scale` (F8_E4M3
//! `[rows, columns / 16]`), `weight_scale_2` and `input_scale` (F32, rank 0).
//! Gate's and up's `weight_scale_2` are one value, and a layer's
//! `input_scale`s are one value per projection kind (gate and up share one),
//! as the published checkpoint's are.
//!
//! GitHub #963 adds a BF16 checkpoint in an abliteration's layout
//! ([`write_bf16`]), with weights that are a fixed function of their place
//! ([`bf16_weights`]), and the NVFP4 one of given words ([`write_with`]).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::super::{FlashNextGeometry, Projection};
use super::Words;
use crate::{fail, Result};

/// The prefix of every routed expert tensor's name.
pub const PREFIX: &str = "model.language_model.layers.";

/// The checkpoint's three projections, with each one's `[rows, columns]`.
pub fn projections(geometry: &FlashNextGeometry) -> [(&'static str, [u64; 2]); 3] {
    let (hidden, intermediate) = (geometry.hidden, geometry.expert_intermediate);
    [("gate_proj", [intermediate, hidden]), ("up_proj", [intermediate, hidden]), ("down_proj", [hidden, intermediate])]
}

/// A weight scale of the fixture's: one in three layers' experts get the
/// published down projection's of layer 0, which no binary32 divisor's
/// reciprocal is.
pub fn weight_scale(layer: usize, expert: u64, projection: &str) -> f32 {
    let bits = match (layer % 3, projection) {
        (0, _) => 0x3BF5_5556 + (expert as u32 % 4) * 0x100,
        (1, "down_proj") => 0x3A80_0000 + expert as u32 * 0x1234,
        (_, _) => 0x3AD6_DB6E + expert as u32 * 0x777,
    };
    f32::from_bits(bits)
}

/// A layer's activation scales: gate/up's (gate's and up's), then down's.
pub fn input_scales(layer: usize) -> [f32; 2] {
    [f32::from_bits(0x3AD6_DB6E + layer as u32 * 0x31), f32::from_bits(0x3BF5_5556 + layer as u32 * 0x100)]
}

/// The packed codes of a projection's matrix: every byte value occurs.
pub fn codes(layer: usize, expert: u64, projection: usize, rows: u64, columns: u64) -> Vec<u8> {
    let seed = (layer as u64 * 131 + expert * 17 + projection as u64 * 7) % 256;
    (0..rows * columns / 2).map(|at| ((at * 37 + seed + at / 61) % 256) as u8).collect()
}

/// The block scales of a projection's matrix, every one a nonnegative finite
/// E4M3FN code (0x00..=0x7E).
pub fn block_scales(layer: usize, expert: u64, projection: usize, rows: u64, columns: u64) -> Vec<u8> {
    let seed = (layer as u64 * 13 + expert * 5 + projection as u64) % 127;
    (0..rows * columns / 16).map(|at| ((at * 11 + seed) % 127) as u8).collect()
}

/// The reduced Qwen4-35B-A3B's expert sizes (its trellis fixture's): hidden
/// 128, intermediate 128, 4 layers of 4 experts.
pub fn reduced_geometry() -> FlashNextGeometry {
    let mut geometry = FlashNextGeometry::qwen4_35b_a3b();
    (geometry.layers, geometry.hidden, geometry.experts, geometry.expert_intermediate) = (4, 128, 4, 128);
    geometry
}

/// Write the reduced checkpoint of `geometry`'s experts into `dir`, with
/// `config` as its `config.json`: layers `0..layers / 2` in the first shard,
/// the rest in the second, and the source record a download leaves
/// ([`SOURCE`](super::convert::SOURCE)), of repository and revision
/// `fixture`.
pub fn write(dir: &Path, geometry: &FlashNextGeometry, config: &Value) -> Result<()> {
    let [(_, [i, h]), _, (_, [h2, i2])] = projections(geometry);
    write_with(dir, geometry, config, &|layer, expert| {
        let gate_up = Words {
            rows: 2 * i,
            columns: h,
            codes: [codes(layer, expert, 0, i, h), codes(layer, expert, 1, i, h)].concat(),
            scales: [block_scales(layer, expert, 0, i, h), block_scales(layer, expert, 1, i, h)].concat(),
            scale: weight_scale(layer, expert, "gate_proj"),
            divisor: 0.0,
        };
        let down = Words {
            rows: h2,
            columns: i2,
            codes: codes(layer, expert, 2, h2, i2),
            scales: block_scales(layer, expert, 2, h2, i2),
            scale: weight_scale(layer, expert, "down_proj"),
            divisor: 0.0,
        };
        [gate_up, down]
    })
}

/// [`write`] with each expert's words `words` gives, gate/up's (gate's rows,
/// then up's) and down's, as the published checkpoint stores them: gate's and
/// up's halves each under the plane's weight scale.
pub fn write_with(dir: &Path, geometry: &FlashNextGeometry, config: &Value, words: &dyn Fn(usize, u64) -> [Words; 2]) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| fail(format!("create {}: {e}", dir.display())))?;
    let shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
    let mut tensors: [Vec<(String, &str, Vec<u64>, Vec<u8>)>; 2] = [Vec::new(), Vec::new()];
    tensors[0].push(("model.language_model.embed_tokens.weight".into(), "BF16", vec![4, geometry.hidden], vec![0x3F; 8 * geometry.hidden as usize]));
    for layer in 0..geometry.layers {
        let shard = usize::from(layer >= geometry.layers / 2);
        for expert in 0..geometry.experts {
            let [gate_up, down] = words(layer, expert);
            for (at, (projection, [rows, columns])) in projections(geometry).into_iter().enumerate() {
                let name = |what: &str| format!("{PREFIX}{layer}.mlp.experts.{expert}.{projection}.{what}");
                let (plane, half) = if at == 2 { (&down, 0) } else { (&gate_up, at as u64) };
                let (code_bytes, scale_bytes) = ((rows * columns / 2) as usize, (rows * columns / 16) as usize);
                let (half_codes, half_scales) = (half as usize * code_bytes, half as usize * scale_bytes);
                let input = input_scales(layer)[usize::from(projection == "down_proj")];
                let list = &mut tensors[shard];
                list.push((name("weight"), "U8", vec![rows, columns / 2], plane.codes[half_codes..half_codes + code_bytes].to_vec()));
                list.push((name("weight_scale"), "F8_E4M3", vec![rows, columns / 16], plane.scales[half_scales..half_scales + scale_bytes].to_vec()));
                list.push((name("weight_scale_2"), "F32", vec![], plane.scale.to_le_bytes().to_vec()));
                list.push((name("input_scale"), "F32", vec![], input.to_le_bytes().to_vec()));
            }
        }
    }
    let (rows, columns) = (2 * geometry.expert_intermediate, geometry.hidden);
    tensors[1].push(("mtp.layers.0.mlp.experts.gate_up_proj".into(), "BF16", vec![geometry.experts, rows, columns], vec![0; (2 * geometry.experts * rows * columns) as usize]));
    finish(dir, &shards, &tensors, config)
}

/// A BF16 checkpoint of `geometry`'s routed experts in the abliterated
/// checkpoint's layout (GitHub #963): per layer, `gate_up_proj`
/// `[experts, 2 · intermediate, hidden]` and `down_proj`
/// `[experts, hidden, intermediate]`, each `weights` gives row-major, layers
/// `0..layers / 2` in the first shard and the rest in the second, with a
/// dense tensor beside them, the index and the source record.
pub fn write_bf16(dir: &Path, geometry: &FlashNextGeometry, weights: &dyn Fn(usize, Projection) -> Vec<u16>) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| fail(format!("create {}: {e}", dir.display())))?;
    let shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
    let mut tensors: [Vec<(String, &str, Vec<u64>, Vec<u8>)>; 2] = [Vec::new(), Vec::new()];
    tensors[0].push(("model.language_model.embed_tokens.weight".into(), "BF16", vec![4, geometry.hidden], vec![0x3F; 8 * geometry.hidden as usize]));
    for layer in 0..geometry.layers {
        for projection in Projection::ALL {
            let [rows, columns] = geometry.projection_shape(projection);
            let words = weights(layer, projection);
            let name = format!("{PREFIX}{layer}.mlp.experts.{}", projection.suffix());
            let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            tensors[usize::from(layer >= geometry.layers / 2)].push((name, "BF16", vec![geometry.experts, rows, columns], bytes));
        }
    }
    finish(dir, &shards, &tensors, &json!({}))
}

/// The NVFP4 words of the BF16 matrix `weights` on block scales unlike the
/// maxima's, as a stand-in for a calibrated checkpoint's: the rule's weight
/// scale, and each group's block scale the E4M3FN code of least squared
/// weight error under the rule's codes (the maxima's unless another is
/// strictly better; a group of zeros keeps 1.0).
pub fn swept(weights: &[u16], rows: u64, columns: u64) -> Result<Words> {
    use super::quantize::{code, quantize, quantize_with, reciprocal};
    let maxima = quantize(weights, rows, columns)?;
    let widen = |w: u16| f32::from_bits(u32::from(w) << 16);
    let error = |group: &[u16], block: u8| -> f64 {
        let (r, step) = (reciprocal(block, maxima.scale), crate::fp8::e4m3_to_f32(block) * maxima.scale);
        group.iter().map(|&w| (f64::from(widen(w)) - f64::from(super::E2M1[usize::from(code(widen(w) * r))] * step)).powi(2)).sum()
    };
    let scales: Vec<u8> = weights
        .chunks_exact(16)
        .zip(&maxima.scales)
        .map(|(group, &own)| match group.iter().all(|&w| widen(w) == 0.0) {
            true => own,
            false => (1u8..0x7F).fold((own, error(group, own)), |best, block| match error(group, block) {
                e if e < best.1 => (block, e),
                _ => best,
            }).0,
        })
        .collect();
    quantize_with(weights, rows, columns, &scales, maxima.scale)
}

/// BF16 weights of layer `layer`'s fused `projection`, `[experts, rows,
/// columns]` row-major, a fixed function of their place and `seed`: up to
/// about 0.06 in magnitude, a larger one in every 97th group, and in each
/// expert a group of zeros and one of negative zeros.
pub fn bf16_weights(geometry: &FlashNextGeometry, layer: usize, projection: Projection, seed: u64) -> Vec<u16> {
    let [rows, columns] = geometry.projection_shape(projection);
    let each = rows * columns;
    (0..geometry.experts * each)
        .map(|at| {
            let (expert, element) = (at / each, at % each);
            match element / 16 {
                3 => return 0,
                5 => return 0x8000,
                _ => {}
            }
            let mut x = (at ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((layer as u64) << 40) ^ (u64::from(projection.code()) << 50)).wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            let unit = (x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            let size = if (element / 16 + expert) % 97 == 7 { 0.4 } else { 0.06 };
            super::bf16_bits(unit * size)
        })
        .collect()
}

/// Write the shards, their index, `config` as `config.json` and the source
/// record of repository and revision `fixture`.
fn finish(dir: &Path, shards: &[&str; 2], tensors: &[Vec<(String, &str, Vec<u64>, Vec<u8>)>; 2], config: &Value) -> Result<()> {
    let mut weight_map = BTreeMap::new();
    let mut files = serde_json::Map::new();
    for (shard, list) in shards.iter().zip(tensors) {
        let bytes = write_safetensors(&dir.join(shard), list)?;
        let sha256: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        files.insert(shard.to_string(), json!({"bytes": bytes.len(), "sha256": sha256}));
        for (name, ..) in list {
            weight_map.insert(name.clone(), json!(shard));
        }
    }
    let source = json!({"repository": "fixture", "revision": "fixture", "files": files});
    let index = json!({"metadata": {"total_size": 0}, "weight_map": weight_map});
    for (name, value) in [("model.safetensors.index.json", &index), ("config.json", config), (super::convert::SOURCE, &source)] {
        std::fs::write(dir.join(name), value.to_string()).map_err(|e| fail(format!("write {name}: {e}")))?;
    }
    Ok(())
}

/// A safetensors file: the 8-byte length of its JSON header, the header
/// padded with spaces to a multiple of 8, then the tensors' bytes. Returns
/// the file's bytes.
pub fn write_safetensors(path: &Path, tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) -> Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut at = 0u64;
    for (name, dtype, shape, data) in tensors {
        let end = at + data.len() as u64;
        header.insert(name.clone(), json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}));
        at = end;
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    text.resize(text.len().div_ceil(8) * 8, b' ');
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&text);
    for (.., data) in tensors {
        file.extend_from_slice(data);
    }
    std::fs::write(path, &file).map_err(|e| fail(format!("write {}: {e}", path.display())))?;
    Ok(file)
}
