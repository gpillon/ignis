//! The converter (GitHub #845, flash-next-layout.md §15.4): the published
//! checkpoint's routed experts as NVFP4 records in a work tree, each layer
//! checked by the oracle before it is marked done.
//!
//! ```text
//! work/
//!   layers/LNN/experts.bin       the layer's records, expert 0..E, gate/up before down
//!   layers/LNN/experts.idx       16 bytes a record: expert u16, projection u8, tag u8 (0x80),
//!                                record bytes u32, offset in experts.bin u64
//!   layers/LNN/input_scales.bin  gate/up's divisor and scale, down's divisor and scale (FP32)
//!   layers/LNN/oracle.json       what the oracle counted
//!   layers/LNN/DONE              every other file's bytes and SHA-256, written last
//!   converter.json               the source, the geometry and the oracle's totals, once every layer is done
//! ```
//!
//! The oracle reads each record back from `experts.bin` and the checkpoint's
//! tensors again: the record's codes, block scales and weight scale are the
//! checkpoint's bit for bit, its divisor is the scale's reciprocal rounded to
//! nearest, and every element it decodes to is the checkpoint's own
//! dequantized value. So is each activation scale and divisor. How each
//! divisor's reciprocal stands to its scale is counted.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::checkpoint::Checkpoint;
use super::{bf16_bits, decode, divisor_of, encode, reciprocal, Reciprocal, E2M1, LAYOUT, TAG};
use crate::flash_next::{FlashNextGeometry, Projection};
use crate::{fail, Result};

/// The file a checkpoint's download leaves beside its shards: the repository,
/// the revision, and each file's bytes and SHA-256.
pub const SOURCE: &str = "ignis-source.json";

/// The most threads the converter takes.
pub const MAX_THREADS: usize = 4;

/// What to convert, and where to.
#[derive(Debug, Clone)]
pub struct Convert {
    pub checkpoint: PathBuf,
    pub work: PathBuf,
    /// Layers converted at a time, at most [`MAX_THREADS`].
    pub threads: usize,
}

/// How divisors' reciprocals stand to their scales ([`Reciprocal`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub scale: u64,
    pub unreachable: u64,
    pub missed: u64,
}

impl Counts {
    fn add(&mut self, of: Reciprocal) {
        match of {
            Reciprocal::Scale => self.scale += 1,
            Reciprocal::Unreachable => self.unreachable += 1,
            Reciprocal::Missed => self.missed += 1,
        }
    }

    fn value(&self) -> Value {
        json!({"reciprocal_is_scale": self.scale, "no_binary32_reciprocal_is_scale": self.unreachable, "missed": self.missed})
    }

    fn read(value: &Value) -> Option<Self> {
        let n = |key: &str| value.get(key).and_then(Value::as_u64);
        Some(Self { scale: n("reciprocal_is_scale")?, unreachable: n("no_binary32_reciprocal_is_scale")?, missed: n("missed")? })
    }
}

/// What the oracle checked: every record and element it found exact, and
/// the divisors.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Oracle {
    pub records: u64,
    pub elements: u64,
    pub weight: Counts,
    pub activation: Counts,
}

impl Oracle {
    fn add(&mut self, other: &Oracle) {
        self.records += other.records;
        self.elements += other.elements;
        for (mine, theirs) in [(&mut self.weight, &other.weight), (&mut self.activation, &other.activation)] {
            mine.scale += theirs.scale;
            mine.unreachable += theirs.unreachable;
            mine.missed += theirs.missed;
        }
    }

    fn value(&self) -> Value {
        json!({
            "records_exact": self.records, "elements_exact": self.elements,
            "weight_divisors": self.weight.value(), "activation_divisors": self.activation.value(),
        })
    }

    fn read(value: &Value) -> Option<Self> {
        Some(Self {
            records: value.get("records_exact")?.as_u64()?,
            elements: value.get("elements_exact")?.as_u64()?,
            weight: Counts::read(value.get("weight_divisors")?)?,
            activation: Counts::read(value.get("activation_divisors")?)?,
        })
    }
}

/// The directory of layer `layer` in the work tree `work`.
pub fn layer_dir(work: &Path, layer: usize) -> PathBuf {
    work.join("layers").join(format!("L{layer:02}"))
}

/// Convert the routed experts of the checkpoint of `options` into its work
/// tree, the layers already done there left as they are, and write
/// `converter.json` once every layer is. Returns the oracle's totals.
pub fn convert(options: &Convert, geometry: &FlashNextGeometry, progress: &(dyn Fn(&str) + Sync)) -> Result<Oracle> {
    let checkpoint = Checkpoint::open(&options.checkpoint, geometry)?;
    let source = source(&options.checkpoint, checkpoint.shards())?;
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(None);
    let threads = options.threads.clamp(1, MAX_THREADS).min(geometry.layers.max(1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let mut handle = checkpoint.handle();
            let (next, failed) = (&next, &failed);
            scope.spawn(move || loop {
                let layer = next.fetch_add(1, Ordering::Relaxed);
                if layer >= geometry.layers || failed.lock().expect("lock").is_some() {
                    return;
                }
                let dir = layer_dir(&options.work, layer);
                if dir.join("DONE").exists() {
                    continue;
                }
                match convert_layer(&mut handle, geometry, layer, &dir) {
                    Ok(oracle) => progress(&format!(
                        "layer {layer}: {} records and {} elements exact; weight divisors {:?}, activation divisors {:?}",
                        oracle.records, oracle.elements, oracle.weight, oracle.activation
                    )),
                    Err(e) => {
                        failed.lock().expect("lock").get_or_insert(e);
                    }
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().expect("lock") {
        return Err(e);
    }
    let mut total = Oracle::default();
    for layer in 0..geometry.layers {
        let path = layer_dir(&options.work, layer).join("oracle.json");
        let value: Value = serde_json::from_slice(&std::fs::read(&path).map_err(|e| fail(format!("read {}: {e}", path.display())))?)
            .map_err(|e| fail(format!("{}: {e}", path.display())))?;
        total.add(&Oracle::read(&value).ok_or_else(|| fail(format!("{} is not the oracle's", path.display())))?);
    }
    let record = json!({
        "converter": "ignis-artifact-experts convert",
        "record_layout": LAYOUT.name(),
        "expert_format_tag": TAG,
        "divisor_rule": "the reciprocal of the checkpoint's FP32 scale, rounded to nearest",
        "source": source,
        "geometry": {"layers": geometry.layers, "experts": geometry.experts, "hidden": geometry.hidden, "expert_intermediate": geometry.expert_intermediate},
        "oracle": total.value(),
    });
    write_file(&options.work.join("converter.json"), record.to_string().as_bytes())?;
    Ok(total)
}

/// The checkpoint's source record, with the shards that hold experts there
/// at the size it lists.
fn source(dir: &Path, shards: &[String]) -> Result<Value> {
    source_at(&dir.join(SOURCE), dir, shards)
}

/// The source record at `path` of the checkpoint in `dir`, with `shards`
/// there at the size it lists.
pub(super) fn source_at(path: &Path, dir: &Path, shards: &[String]) -> Result<Value> {
    let value: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| fail(format!("read {}: {e}", path.display())))?)
        .map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let text = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| fail(format!("{} has no {key}", path.display())));
    let (repository, revision) = (text("repository")?, text("revision")?);
    let mut listed = serde_json::Map::new();
    for shard in shards {
        let entry = value.pointer(&format!("/files/{shard}")).ok_or_else(|| fail(format!("{} does not list {shard}", path.display())))?;
        let (bytes, sha256) = (entry.get("bytes").and_then(Value::as_u64), entry.get("sha256").and_then(Value::as_str));
        let on_disk = std::fs::metadata(dir.join(shard)).map(|m| m.len()).ok();
        match (bytes, sha256) {
            (Some(bytes), Some(sha256)) if on_disk == Some(bytes) => listed.insert(shard.clone(), json!({"bytes": bytes, "sha256": sha256})),
            _ => return Err(fail(format!("{shard} is not the {} bytes {} lists", bytes.unwrap_or_default(), path.display()))),
        };
    }
    Ok(json!({"repository": repository, "revision": revision, "shards": listed}))
}

fn convert_layer(checkpoint: &mut Checkpoint, geometry: &FlashNextGeometry, layer: usize, dir: &Path) -> Result<Oracle> {
    if dir.exists() {
        std::fs::remove_dir_all(dir).map_err(|e| fail(format!("remove {}: {e}", dir.display())))?;
    }
    std::fs::create_dir_all(dir).map_err(|e| fail(format!("create {}: {e}", dir.display())))?;
    let bin = dir.join("experts.bin");
    let io = |e: std::io::Error| fail(format!("write {}: {e}", bin.display()));
    let mut out = BufWriter::with_capacity(8 << 20, File::create(&bin).map_err(io)?);
    let (mut hash, mut index, mut offset) = (Sha256::new(), Vec::new(), 0u64);
    for expert in 0..geometry.experts {
        for (projection, words) in Projection::ALL.into_iter().zip(checkpoint.expert(layer, expert)?) {
            let record = encode(&words)?;
            out.write_all(&record).map_err(io)?;
            hash.update(&record);
            index.extend_from_slice(&(expert as u16).to_le_bytes());
            index.extend_from_slice(&[projection.code(), TAG]);
            index.extend_from_slice(&(record.len() as u32).to_le_bytes());
            index.extend_from_slice(&offset.to_le_bytes());
            offset += record.len() as u64;
        }
    }
    out.into_inner().map_err(|e| io(e.into_error()))?.sync_all().map_err(io)?;
    let [gate_up, down] = checkpoint.input_scales(layer)?;
    let mut scales = Vec::new();
    for scale in [gate_up, down] {
        scales.extend_from_slice(&divisor_of(scale)?.to_le_bytes());
        scales.extend_from_slice(&scale.to_le_bytes());
    }
    write_file(&dir.join("input_scales.bin"), &scales)?;
    let oracle = oracle(checkpoint, geometry, layer, dir)?;
    let oracle_json = oracle.value().to_string();
    write_file(&dir.join("oracle.json"), oracle_json.as_bytes())?;
    write_file(&dir.join("experts.idx"), &index)?;
    let digest = |bytes: &[u8]| hex(&Sha256::digest(bytes));
    let done = json!({"files": {
        "experts.bin": {"bytes": offset, "sha256": hex(&hash.finalize())},
        "experts.idx": {"bytes": index.len(), "sha256": digest(&index)},
        "input_scales.bin": {"bytes": scales.len(), "sha256": digest(&scales)},
        "oracle.json": {"bytes": oracle_json.len(), "sha256": digest(oracle_json.as_bytes())},
    }});
    write_file(&dir.join("DONE"), done.to_string().as_bytes())?;
    Ok(oracle)
}

/// Element `(row, column)` of a matrix `columns` wide as the checkpoint's
/// tool dequantizes it, from the checkpoint's own tensors: its packed codes
/// (`[rows, columns / 2]`, the even column in the low nibble), its block
/// scales (`[rows, columns / 16]`) and its FP32 weight scale.
fn checkpoint_value(codes: &[u8], blocks: &[u8], scale: f32, columns: u64, row: u64, column: u64) -> u16 {
    let byte = codes[(row * columns / 2 + column / 2) as usize];
    let code = (byte >> (4 * (column % 2))) & 15;
    let block = crate::fp8::e4m3_to_f32(blocks[(row * columns / 16 + column / 16) as usize]);
    bf16_bits(E2M1[code as usize] * (block * scale))
}

/// Check layer `layer`'s records as `experts.bin` and `input_scales.bin` in
/// `dir` hold them against the checkpoint.
fn oracle(checkpoint: &mut Checkpoint, geometry: &FlashNextGeometry, layer: usize, dir: &Path) -> Result<Oracle> {
    let bin = dir.join("experts.bin");
    let mut file = BufReader::with_capacity(8 << 20, File::open(&bin).map_err(|e| fail(format!("open {}: {e}", bin.display())))?);
    let mut oracle = Oracle::default();
    let scalar = |bytes: Vec<u8>| f32::from_le_bytes(bytes.try_into().expect("an F32 scalar"));
    for expert in 0..geometry.experts {
        for projection in Projection::ALL {
            let shape = geometry.projection_shape(projection);
            let mut record = vec![0u8; crate::tensor_encoded_size(LAYOUT, super::FORMAT, &shape)? as usize];
            file.read_exact(&mut record).map_err(|e| fail(format!("read {}: {e}", bin.display())))?;
            let words = decode(&record, shape)?;
            let sources: &[&str] = match projection {
                Projection::GateUp => &["gate_proj", "up_proj"],
                Projection::Down => &["down_proj"],
            };
            let at = |what: &str| format!("layer {layer} expert {expert} {}: {what}", projection.suffix());
            let scale = scalar(checkpoint.raw(layer, expert, sources[0], "weight_scale_2")?);
            if words.scale.to_bits() != scale.to_bits() || words.divisor.to_bits() != (1.0f32 / scale).to_bits() {
                return Err(fail(at(&format!("the record's scale {:e} and divisor {:e} are not the checkpoint's scale {scale:e} and its reciprocal", words.scale, words.divisor))));
            }
            oracle.weight.add(reciprocal(scale, words.divisor));
            let rows_each = shape[0] / sources.len() as u64;
            let (codes_each, blocks_each) = ((rows_each * shape[1] / 2) as usize, (rows_each * shape[1] / 16) as usize);
            for (part, source) in sources.iter().enumerate() {
                let codes = checkpoint.raw(layer, expert, source, "weight")?;
                let blocks = checkpoint.raw(layer, expert, source, "weight_scale")?;
                if words.codes[part * codes_each..(part + 1) * codes_each] != codes[..] || words.scales[part * blocks_each..(part + 1) * blocks_each] != blocks[..] {
                    return Err(fail(at(&format!("the record's {source} rows are not the checkpoint's codes and block scales"))));
                }
                for row in 0..rows_each {
                    for column in 0..shape[1] {
                        let ours = words.dequantized(part as u64 * rows_each + row, column);
                        let theirs = checkpoint_value(&codes, &blocks, scale, shape[1], row, column);
                        if ours != theirs {
                            return Err(fail(at(&format!("{source} element ({row}, {column}) decodes to {ours:#06x}, the checkpoint's is {theirs:#06x}"))));
                        }
                    }
                }
                oracle.elements += rows_each * shape[1];
            }
            oracle.records += 1;
        }
    }
    let mut rest = Vec::new();
    file.read_to_end(&mut rest).map_err(|e| fail(format!("read {}: {e}", bin.display())))?;
    if !rest.is_empty() {
        return Err(fail(format!("{} has {} bytes past its last record", bin.display(), rest.len())));
    }
    let stored = std::fs::read(dir.join("input_scales.bin")).map_err(|e| fail(format!("read input_scales.bin: {e}")))?;
    for (at, source) in ["gate_proj", "down_proj"].into_iter().enumerate() {
        let scale = scalar(checkpoint.raw(layer, 0, source, "input_scale")?);
        let word = |i: usize| f32::from_le_bytes(stored[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        let (divisor, kept) = (word(2 * at), word(2 * at + 1));
        if kept.to_bits() != scale.to_bits() || divisor.to_bits() != (1.0f32 / scale).to_bits() {
            return Err(fail(format!("layer {layer}: the stored {source} activation scale {kept:e} and divisor {divisor:e} are not the checkpoint's {scale:e} and its reciprocal")));
        }
        oracle.activation.add(reciprocal(scale, divisor));
    }
    Ok(oracle)
}

pub(super) fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let partial = path.with_extension("partial");
    std::fs::write(&partial, bytes)
        .and_then(|_| std::fs::rename(&partial, path))
        .map_err(|e| fail(format!("write {}: {e}", path.display())))
}

pub(super) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::nvfp4::fixture::{self, reduced_geometry as geometry};

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(name: &str) -> Scratch {
        let dir = Scratch(std::env::temp_dir().join(format!("ignis-nvfp4-convert-{name}-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&dir.0);
        fixture::write(&dir.0.join("checkpoint"), &geometry(), &json!({})).unwrap();
        dir
    }

    fn options(dir: &Scratch) -> Convert {
        Convert { checkpoint: dir.0.join("checkpoint"), work: dir.0.join("work"), threads: 2 }
    }

    /// Every layer's records, read back, are the checkpoint's; the index
    /// tags each one NVFP4; the oracle counts every record and element, and
    /// the fixture's weight scales of layers 0 and 3 (one in four of them
    /// layer 0's published down scale) and its down activation scales.
    #[test]
    fn the_converter_writes_records_the_oracle_finds_exact() {
        let dir = scratch("exact");
        let messages = Mutex::new(Vec::new());
        let oracle = convert(&options(&dir), &geometry(), &|m| messages.lock().unwrap().push(m.to_owned())).unwrap();
        assert_eq!(messages.into_inner().unwrap().len(), 4);
        assert_eq!((oracle.records, oracle.elements), (4 * 4 * 2, 4 * 4 * (256 * 128 + 128 * 128)));
        assert_eq!(oracle.weight.missed + oracle.activation.missed, 0);
        assert!(oracle.weight.unreachable >= 2 && oracle.activation.unreachable >= 1, "{oracle:?}");
        assert_eq!(oracle.weight.scale + oracle.weight.unreachable, 32);

        let layer = layer_dir(&dir.0.join("work"), 2);
        let index = std::fs::read(layer.join("experts.idx")).unwrap();
        assert_eq!(index.len(), 8 * 16);
        // By hand: gate/up [256, 128] is 16,384 code bytes, 2,048 scale
        // bytes, the divisor and the scale (18,440), padded to 18,688; down
        // [128, 128] is 8,192 + 1,024 + 8, padded to 9,472.
        assert_eq!(index[16..32], [0, 0, 1, 0x80, 0x00, 0x25, 0, 0, 0x00, 0x49, 0, 0, 0, 0, 0, 0], "expert 0's down, 9,472 bytes at 18,688");
        let bin = std::fs::read(layer.join("experts.bin")).unwrap();
        assert_eq!(bin.len(), 4 * (18_688 + 9_472));
        let [gate_up, _] = Checkpoint::open(&dir.0.join("checkpoint"), &geometry()).unwrap().expert(2, 1).unwrap();
        assert_eq!(decode(&bin[28_160..46_848], [256, 128]).unwrap(), gate_up);
        let record: Value = serde_json::from_slice(&std::fs::read(dir.0.join("work/converter.json")).unwrap()).unwrap();
        assert_eq!(record["source"]["revision"], "fixture");
        assert_eq!(record["oracle"]["records_exact"], 32);
        assert_eq!(record["record_layout"], "blockscale-k16-m128x4-expert-v1");
    }

    /// A layer already done is left as it is; one whose record differs from
    /// the checkpoint is not marked done, and the converter says where.
    #[test]
    fn a_record_that_is_not_the_checkpoints_is_refused_where_it_is() {
        let dir = scratch("refused");
        let geometry = geometry();
        convert(&options(&dir), &geometry, &|_| {}).unwrap();
        let done = layer_dir(&dir.0.join("work"), 1).join("DONE");
        let before = std::fs::metadata(&done).unwrap().modified().unwrap();
        std::fs::remove_dir_all(layer_dir(&dir.0.join("work"), 3)).unwrap();
        convert(&options(&dir), &geometry, &|_| {}).unwrap();
        assert_eq!(std::fs::metadata(&done).unwrap().modified().unwrap(), before);
        assert!(layer_dir(&dir.0.join("work"), 3).join("DONE").exists());

        // The oracle reads the written file back: one flipped code is found.
        let mut checkpoint = Checkpoint::open(&dir.0.join("checkpoint"), &geometry).unwrap();
        let layer = layer_dir(&dir.0.join("work"), 0);
        let mut bin = std::fs::read(layer.join("experts.bin")).unwrap();
        bin[28_160 + 8192 + 5] ^= 0x10;
        std::fs::write(layer.join("experts.bin"), bin).unwrap();
        let err = oracle(&mut checkpoint, &geometry, 0, &layer).unwrap_err().to_string();
        assert!(err.contains("layer 0 expert 1 gate_up_proj") && err.contains("up_proj rows"), "{err}");
    }

    #[test]
    fn a_checkpoint_without_its_source_record_is_refused() {
        let dir = scratch("source");
        std::fs::remove_file(dir.0.join("checkpoint").join(SOURCE)).unwrap();
        let err = convert(&options(&dir), &geometry(), &|_| {}).unwrap_err().to_string();
        assert!(err.contains(SOURCE), "{err}");
    }
}
