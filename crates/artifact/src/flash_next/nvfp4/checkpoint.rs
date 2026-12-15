//! The published NVFP4 checkpoint's routed experts (GitHub #845): its
//! safetensors shards behind their index, read for the expert tensors only,
//! one shard open at a time, by seek and read.
//!
//! [`Checkpoint::open`] reads the index and the headers of the shards that
//! hold experts, and refuses before any weight is read a tensor under an
//! expert's name that is not one of the layout's, a type or shape that is not
//! the geometry's, and a missing tensor, each by name.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use super::fixture::{projections, PREFIX};
use super::{divisor_of, Words};
use crate::flash_next::FlashNextGeometry;
use crate::{fail, Result};

/// What each expert projection holds, with its type.
const WHATS: [(&str, &str); 4] = [("weight", "U8"), ("weight_scale", "F8_E4M3"), ("weight_scale_2", "F32"), ("input_scale", "F32")];

/// The routed experts of a checkpoint.
#[derive(Debug)]
pub struct Checkpoint {
    dir: PathBuf,
    layers: usize,
    experts: u64,
    shapes: [(&'static str, [u64; 2]); 3],
    shards: Arc<Vec<String>>,
    tensors: Arc<HashMap<String, Tensor>>,
    /// The shard open now, and its handle.
    open: Option<(usize, File)>,
}

/// Where a tensor's bytes are.
#[derive(Debug, Clone, Copy)]
struct Tensor {
    shard: usize,
    start: u64,
    bytes: u64,
}

impl Checkpoint {
    /// The checkpoint in `dir` (its `model.safetensors.index.json` and the
    /// shards it names), whose experts are `geometry`'s.
    pub fn open(dir: &Path, geometry: &FlashNextGeometry) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let index: Value = serde_json::from_slice(&std::fs::read(&index_path).map_err(|e| fail(format!("read {}: {e}", index_path.display())))?)
            .map_err(|e| fail(format!("{}: {e}", index_path.display())))?;
        let map = index.get("weight_map").and_then(Value::as_object).ok_or_else(|| fail("the checkpoint's index has no weight_map"))?;
        let (layers, experts, shapes) = (geometry.layers, geometry.experts, projections(geometry));
        let mut shards: Vec<String> = Vec::new();
        let mut wanted: HashMap<String, (usize, &str, Vec<u64>)> = HashMap::new();
        for (name, shard) in map {
            let Some(rest) = name.strip_prefix(PREFIX).filter(|rest| rest.contains(".mlp.experts.")) else { continue };
            let (dtype, shape) = expected(rest, layers, experts, &shapes).ok_or_else(|| {
                fail(format!("the checkpoint's {name} is not a tensor of the NVFP4 experts of a {layers}-layer, {experts}-expert model"))
            })?;
            let shard = shard.as_str().filter(|s| plain(s)).ok_or_else(|| fail(format!("the checkpoint's index puts {name} in {shard}: not a shard of its own directory")))?;
            let at = shards.iter().position(|s| s == shard).unwrap_or_else(|| {
                shards.push(shard.to_owned());
                shards.len() - 1
            });
            wanted.insert(name.clone(), (at, dtype, shape));
        }
        let all = layers as u64 * experts * 12;
        if wanted.len() as u64 != all {
            let mut missing = String::new();
            'find: for l in 0..layers {
                for e in 0..experts {
                    for ((p, _), (w, _)) in shapes.iter().flat_map(|p| WHATS.iter().map(move |w| (p, w))) {
                        let name = format!("{PREFIX}{l}.mlp.experts.{e}.{p}.{w}");
                        if !wanted.contains_key(&name) {
                            missing = name;
                            break 'find;
                        }
                    }
                }
            }
            return Err(fail(format!("the checkpoint has {} of its experts' {all} tensors: {missing} is missing", wanted.len())));
        }
        let mut tensors = HashMap::with_capacity(wanted.len());
        for (at, shard) in shards.iter().enumerate() {
            let path = dir.join(shard);
            let (base, header, size) = read_header(&path)?;
            for (name, (_, dtype, shape)) in wanted.iter().filter(|(_, (s, ..))| *s == at) {
                let entry = header.get(name).ok_or_else(|| fail(format!("{shard} has no {name}, which the index puts there")))?;
                let found = (entry.get("dtype").and_then(Value::as_str), entry.get("shape").and_then(Value::as_array));
                let found_shape: Option<Vec<u64>> = found.1.and_then(|s| s.iter().map(Value::as_u64).collect());
                if found.0 != Some(*dtype) || found_shape.as_deref() != Some(shape.as_slice()) {
                    return Err(fail(format!("{shard}: {name} is {:?} {:?}, not {dtype} {shape:?}", found.0, found.1)));
                }
                let offsets: Option<Vec<u64>> = entry.get("data_offsets").and_then(Value::as_array).and_then(|o| o.iter().map(Value::as_u64).collect());
                let bytes = shape.iter().product::<u64>() * if *dtype == "F32" { 4 } else { 1 };
                let tensor = match offsets.as_deref() {
                    Some(&[a, b]) if b >= a && b - a == bytes && base + b <= size => Tensor { shard: at, start: base + a, bytes },
                    _ => return Err(fail(format!("{shard}: {name}'s data_offsets are not its {bytes} bytes inside the file"))),
                };
                tensors.insert(name.clone(), tensor);
            }
        }
        Ok(Self { dir: dir.to_path_buf(), layers, experts, shapes, shards: Arc::new(shards), tensors: Arc::new(tensors), open: None })
    }

    /// The same checkpoint, with no shard open: one for another thread.
    pub fn handle(&self) -> Self {
        Self { dir: self.dir.clone(), open: None, shards: self.shards.clone(), tensors: self.tensors.clone(), ..*self }
    }

    /// The shards that hold experts, by file name.
    pub fn shards(&self) -> &[String] {
        &self.shards
    }

    /// The bytes of `what` (`weight`, `weight_scale`, `weight_scale_2`,
    /// `input_scale`) of `projection` (`gate_proj`, `up_proj`, `down_proj`) of
    /// expert `expert` of layer `layer`, as the checkpoint stores them.
    pub fn raw(&mut self, layer: usize, expert: u64, projection: &str, what: &str) -> Result<Vec<u8>> {
        let name = format!("{PREFIX}{layer}.mlp.experts.{expert}.{projection}.{what}");
        let tensor = *self.tensors.get(&name).ok_or_else(|| fail(format!("the checkpoint has no {name}")))?;
        if self.open.as_ref().map(|(at, _)| *at) != Some(tensor.shard) {
            self.open = None;
            let path = self.dir.join(&self.shards[tensor.shard]);
            self.open = Some((tensor.shard, File::open(&path).map_err(|e| fail(format!("open {}: {e}", path.display())))?));
        }
        let (_, file) = self.open.as_mut().expect("opened above");
        let mut bytes = vec![0u8; tensor.bytes as usize];
        file.seek(SeekFrom::Start(tensor.start))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| fail(format!("read {name}: {e}")))?;
        Ok(bytes)
    }

    fn scalar(&mut self, layer: usize, expert: u64, projection: &str, what: &str) -> Result<f32> {
        Ok(f32::from_le_bytes(self.raw(layer, expert, projection, what)?.try_into().expect("an F32 scalar is 4 bytes")))
    }

    /// Expert `expert` of layer `layer` as its two matrices' words: gate/up
    /// (gate's rows, then up's) and down. Gate's and up's weight scales must
    /// be one value, which their fused plane takes.
    pub fn expert(&mut self, layer: usize, expert: u64) -> Result<[Words; 2]> {
        let gate = self.scalar(layer, expert, "gate_proj", "weight_scale_2")?;
        let up = self.scalar(layer, expert, "up_proj", "weight_scale_2")?;
        if gate.to_bits() != up.to_bits() {
            return Err(fail(format!(
                "layer {layer} expert {expert}: gate's weight_scale_2 {gate:e} is not up's {up:e}, and the two are one plane"
            )));
        }
        let [(_, [rows, columns]), _, (_, [down_rows, down_columns])] = self.shapes;
        let mut codes = self.raw(layer, expert, "gate_proj", "weight")?;
        codes.extend(self.raw(layer, expert, "up_proj", "weight")?);
        let mut scales = self.raw(layer, expert, "gate_proj", "weight_scale")?;
        scales.extend(self.raw(layer, expert, "up_proj", "weight_scale")?);
        let gate_up = Words { rows: 2 * rows, columns, codes, scales, scale: gate, divisor: divisor_of(gate)? };
        let scale = self.scalar(layer, expert, "down_proj", "weight_scale_2")?;
        let down = Words {
            rows: down_rows,
            columns: down_columns,
            codes: self.raw(layer, expert, "down_proj", "weight")?,
            scales: self.raw(layer, expert, "down_proj", "weight_scale")?,
            scale,
            divisor: divisor_of(scale)?,
        };
        Ok([gate_up, down])
    }

    /// Layer `layer`'s activation scales, gate/up's then down's: one value for
    /// gate and up of every expert, and one for down of every expert.
    pub fn input_scales(&mut self, layer: usize) -> Result<[f32; 2]> {
        let first = [self.scalar(layer, 0, "gate_proj", "input_scale")?, self.scalar(layer, 0, "down_proj", "input_scale")?];
        for expert in 0..self.experts {
            for (projection, of) in [("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)] {
                let scale = self.scalar(layer, expert, projection, "input_scale")?;
                if scale.to_bits() != first[of].to_bits() {
                    let kind = if of == 0 { "gate's" } else { "down's" };
                    return Err(fail(format!(
                        "layer {layer} expert {expert}: {projection}'s input_scale {scale:e} is not expert 0 {kind} {:e}, and a layer's experts share one",
                        first[of]
                    )));
                }
            }
        }
        Ok(first)
    }

    /// The layers.
    pub fn layers(&self) -> usize {
        self.layers
    }
}

/// The type and shape of the expert tensor whose name is `rest` after
/// [`PREFIX`], or `None` when it is not one of the layout's.
fn expected(rest: &str, layers: usize, experts: u64, shapes: &[(&str, [u64; 2]); 3]) -> Option<(&'static str, Vec<u64>)> {
    let parts: Vec<&str> = rest.split('.').collect();
    let [layer, "mlp", "experts", expert, projection, what] = parts[..] else { return None };
    let number = |s: &str| s.parse::<u64>().ok().filter(|n| n.to_string() == s);
    if number(layer)? >= layers as u64 || number(expert)? >= experts {
        return None;
    }
    let [rows, columns] = shapes.iter().find(|(p, _)| *p == projection)?.1;
    let (_, dtype) = WHATS.iter().find(|(w, _)| *w == what)?;
    let shape = match what {
        "weight" => vec![rows, columns / 2],
        "weight_scale" => vec![rows, columns / 16],
        _ => vec![],
    };
    Some((dtype, shape))
}

/// Whether `name` is a safetensors file's name in the checkpoint's own
/// directory: the index is the download's, and is not trusted further.
pub(super) fn plain(name: &str) -> bool {
    name.ends_with(".safetensors") && !name.starts_with('.') && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

/// The JSON header of the safetensors file at `path`: where its data starts,
/// the header, and the file's size.
pub(super) fn read_header(path: &Path) -> Result<(u64, serde_json::Map<String, Value>, u64)> {
    let io = |e: std::io::Error| fail(format!("read {}: {e}", path.display()));
    let mut file = File::open(path).map_err(io)?;
    let size = file.metadata().map_err(io)?.len();
    let mut length = [0u8; 8];
    file.read_exact(&mut length).map_err(io)?;
    let length = u64::from_le_bytes(length);
    if length > size.saturating_sub(8) || length > 256 << 20 {
        return Err(fail(format!("{}: its header length {length} does not fit the file", path.display())));
    }
    let mut header = vec![0u8; length as usize];
    file.read_exact(&mut header).map_err(io)?;
    let header: Value = serde_json::from_slice(&header).map_err(|e| fail(format!("{}: its header: {e}", path.display())))?;
    match header {
        Value::Object(map) => Ok((8 + length, map, size)),
        _ => Err(fail(format!("{}: its header is no object", path.display()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::nvfp4::fixture;

    use fixture::reduced_geometry as geometry;

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn written(name: &str) -> Scratch {
        let dir = Scratch(std::env::temp_dir().join(format!("ignis-nvfp4-checkpoint-{name}-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&dir.0);
        fixture::write(&dir.0, &geometry(), &serde_json::json!({})).unwrap();
        dir
    }

    /// The published checkpoint's names and types, read from its shard 6's
    /// header, at the reduced sizes.
    #[test]
    fn the_fixture_is_the_published_layout() {
        let dir = written("layout");
        let (_, header, _) = read_header(&dir.0.join("model-00001-of-00002.safetensors")).unwrap();
        for (name, dtype, shape) in [
            ("model.language_model.layers.0.mlp.experts.0.down_proj.input_scale", "F32", vec![]),
            ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", "U8", vec![128u64, 64]),
            ("model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale", "F8_E4M3", vec![128, 8]),
            ("model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_2", "F32", vec![]),
            ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", "U8", vec![128, 64]),
            ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", vec![128, 8]),
            ("model.language_model.layers.0.mlp.experts.0.up_proj.input_scale", "F32", vec![]),
        ] {
            assert_eq!(header[name]["dtype"], dtype, "{name}");
            assert_eq!(header[name]["shape"], serde_json::json!(shape), "{name}");
        }
    }

    /// An expert's fused gate/up plane is gate's rows, then up's, as the
    /// checkpoint stores each; its words are the checkpoint's bytes.
    #[test]
    fn an_expert_reads_as_its_fused_gate_up_and_its_down() {
        let dir = written("expert");
        let mut checkpoint = Checkpoint::open(&dir.0, &geometry()).unwrap();
        assert_eq!(checkpoint.shards(), ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        let [gate_up, down] = checkpoint.expert(3, 2).unwrap();
        assert_eq!((gate_up.rows, gate_up.columns, down.rows, down.columns), (256, 128, 128, 128));
        assert_eq!(gate_up.codes[..8192], fixture::codes(3, 2, 0, 128, 128)[..]);
        assert_eq!(gate_up.codes[8192..], fixture::codes(3, 2, 1, 128, 128)[..]);
        assert_eq!(gate_up.scales[1024..], fixture::block_scales(3, 2, 1, 128, 128)[..]);
        assert_eq!(down.codes, fixture::codes(3, 2, 2, 128, 128));
        assert_eq!(gate_up.scale.to_bits(), 0x3BF5_5556 + 0x200);
        assert_eq!(gate_up.divisor.to_bits(), (1.0f32 / gate_up.scale).to_bits());
        assert_eq!(checkpoint.input_scales(3).unwrap().map(f32::to_bits), [0x3AD6_DB6E + 3 * 0x31, 0x3BF5_5556 + 0x300]);
        let mut other = checkpoint.handle();
        assert_eq!(other.raw(0, 0, "down_proj", "weight").unwrap(), fixture::codes(0, 0, 2, 128, 128));
    }

    /// What is not the layout is refused before a weight is read, by name.
    #[test]
    fn a_checkpoint_that_is_not_the_layout_is_refused_by_name() {
        let dir = written("refused");
        let index_path = dir.0.join("model.safetensors.index.json");
        let index: Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
        let refused = |edit: &dyn Fn(&mut Value)| {
            let mut changed = index.clone();
            edit(&mut changed);
            std::fs::write(&index_path, changed.to_string()).unwrap();
            Checkpoint::open(&dir.0, &geometry()).unwrap_err().to_string()
        };
        let err = refused(&|v| {
            v["weight_map"].as_object_mut().unwrap().remove("model.language_model.layers.2.mlp.experts.1.up_proj.weight_scale");
        });
        assert!(err.contains("layers.2.mlp.experts.1.up_proj.weight_scale is missing"), "{err}");
        let err = refused(&|v| {
            v["weight_map"]["model.language_model.layers.0.mlp.experts.gate_up_proj"] = "model-00001-of-00002.safetensors".into();
        });
        assert!(err.contains("layers.0.mlp.experts.gate_up_proj is not a tensor of the NVFP4 experts"), "{err}");
        let err = refused(&|v| {
            v["weight_map"]["model.language_model.layers.4.mlp.experts.0.up_proj.weight"] = "model-00002-of-00002.safetensors".into();
        });
        assert!(err.contains("layers.4.mlp.experts.0.up_proj.weight"), "{err}");
        let err = refused(&|v| {
            v["weight_map"]["model.language_model.layers.0.mlp.experts.0.up_proj.weight"] = "../model-00001-of-00002.safetensors".into();
        });
        assert!(err.contains("not a shard of its own directory"), "{err}");

        // A type the layout does not have, in the shard's header.
        std::fs::write(&index_path, index.to_string()).unwrap();
        let shard = dir.0.join("model-00002-of-00002.safetensors");
        let bytes = std::fs::read(&shard).unwrap();
        let text = String::from_utf8_lossy(&bytes[8..8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize]).into_owned();
        let swapped = text.replacen("\"F8_E4M3\"", "\"U8\"     ", 1);
        let mut changed = bytes.clone();
        changed[8..8 + swapped.len()].copy_from_slice(swapped.as_bytes());
        std::fs::write(&shard, changed).unwrap();
        let err = Checkpoint::open(&dir.0, &geometry()).unwrap_err().to_string();
        assert!(err.contains("model-00002-of-00002.safetensors") && err.contains("not F8_E4M3"), "{err}");
    }

    /// Gate's and up's weight scales are one plane's: an expert whose two
    /// differ is refused by name, and so is a layer whose experts do not share
    /// an activation scale.
    #[test]
    fn scales_that_are_not_shared_are_refused_by_name() {
        let dir = written("shared");
        let mut checkpoint = Checkpoint::open(&dir.0, &geometry()).unwrap();
        let shard = dir.0.join("model-00001-of-00002.safetensors");
        let mut bytes = std::fs::read(&shard).unwrap();
        let at = |checkpoint: &Checkpoint, name: &str| checkpoint.tensors[&format!("{PREFIX}{name}")].start as usize;
        let up = at(&checkpoint, "1.mlp.experts.3.up_proj.weight_scale_2");
        bytes[up] ^= 1;
        let input = at(&checkpoint, "0.mlp.experts.2.down_proj.input_scale");
        bytes[input] ^= 1;
        std::fs::write(&shard, bytes).unwrap();
        let err = checkpoint.expert(1, 3).unwrap_err().to_string();
        assert!(err.contains("layer 1 expert 3: gate's weight_scale_2"), "{err}");
        let err = checkpoint.input_scales(0).unwrap_err().to_string();
        assert!(err.contains("layer 0 expert 2: down_proj's input_scale"), "{err}");
        checkpoint.input_scales(1).unwrap();
    }
}
