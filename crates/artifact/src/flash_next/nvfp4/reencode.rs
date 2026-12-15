//! An abliteration's NVFP4 work tree (GitHub #963, flash-next-layout.md
//! §15.2): every record and activation scalar of a standard NVFP4 file, byte
//! for byte, but the down projections of the layers the abliteration changed,
//! which ignis encodes from the abliterated BF16 checkpoint ([`quantize`]),
//! on scales of the weights' maxima or on the published record's own
//! ([`Scales`]). `pack` takes the tree as it takes the converter's.
//!
//! ```text
//! work/
//!   layers/LNN/experts.bin       the layer's records, expert 0..E, gate/up before down
//!   layers/LNN/experts.idx       as the converter's
//!   layers/LNN/input_scales.bin  the standard file's four scalars of the layer
//!   layers/LNN/reencode.json     whether the layer's down records are re-encoded, and the oracle's counts
//!   layers/LNN/DONE              every other file's bytes and SHA-256, written last
//!   converter.json               the file the records come from, the checkpoint, the layers, the rule
//! ```
//!
//! **The oracle** (`--oracle`): every record the abliteration did not change
//! whose BF16 weights are on disk is held to them. The weight scale must be
//! the rule's, and so must the codes encoded under the record's own block
//! scales. How many block scales are the maxima's, how many records the rule
//! gives back byte for byte, and how many it gives back on the record's own
//! scales ([`Scales::Published`]), is counted: the published checkpoint chose
//! its block scales with `local_hessian` (its model card), against its
//! calibration's activations, which are not here.
//!
//! [`quantize`]: super::quantize

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::checkpoint::{plain, read_header};
use super::convert::{hex, layer_dir, source_at, write_file, MAX_THREADS, SOURCE};
use super::fixture::PREFIX;
use super::quantize::{quantize, quantize_on, squared_error, CODE_RULE, RULE};
use super::{decode, divisor_name, encode, record_bytes, scale_name, FORMAT, LAYOUT, TAG};
use crate::flash_next::{expert_name, FlashNextGeometry, Projection};
use crate::{fail, Object, Reader, Result};

/// What to write, from what.
#[derive(Debug, Clone)]
pub struct Reencode {
    /// The standard NVFP4 file, whose records and scalars the tree keeps.
    pub nvfp4: PathBuf,
    /// The abliterated BF16 checkpoint: its `model.safetensors.index.json` and
    /// shards.
    pub checkpoint: PathBuf,
    /// Its source record (repository, revision, each shard's bytes and
    /// SHA-256); `None` is `<checkpoint>/ignis-source.json`.
    pub source: Option<PathBuf>,
    /// The layers whose down projections the abliteration changed.
    pub layers: Vec<usize>,
    pub work: PathBuf,
    /// Layers written at a time, at most [`MAX_THREADS`].
    pub threads: usize,
    /// Hold every record the abliteration did not change to its BF16 weights.
    pub oracle: bool,
    /// Which scales a changed record is encoded on.
    pub scales: Scales,
}

/// Which scales a changed record is encoded on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Scales {
    /// The rule's from the abliterated weights' maxima: weight scale, divisor
    /// and block scales made again.
    #[default]
    Maxima,
    /// Per record, the published record's weight scale, divisor and block
    /// scales, kept, with the codes the rule's from the abliterated weights on
    /// them, when that record's squared weight error
    /// ([`squared_error`](super::quantize::squared_error)) is at most the
    /// maxima rule's; else the maxima rule's record. The published block
    /// scales come from a calibration on activations nobody published, so no
    /// rule makes them from the weights; on weights the abliteration did not
    /// change they give the published record back byte for byte.
    Published,
}

/// The criterion of [`Scales::Published`], in one sentence.
pub const CRITERION: &str = "each changed record keeps the published record's weight scale, divisor and block scales, \
     its codes rounded again from the abliterated weights, when the sum over its elements of the squared distance \
     between each BF16 weight and its value (f64, row-major) is at most that of the maxima rule's record, \
     and is the maxima rule's record otherwise";

impl Scales {
    /// Its name on the command line and in the records.
    pub fn name(self) -> &'static str {
        match self {
            Scales::Maxima => "maxima",
            Scales::Published => "published",
        }
    }

    /// The scales `name` names.
    pub fn named(name: &str) -> Option<Self> {
        [Scales::Maxima, Scales::Published].into_iter().find(|scales| scales.name() == name)
    }

    /// The rule a changed record is encoded by, in words.
    fn rule(self) -> String {
        match self {
            Scales::Maxima => RULE.to_owned(),
            Scales::Published => format!("on the published record's scales, {CODE_RULE}; or by the maxima: {RULE}"),
        }
    }
}

/// How many changed records took each way: kept the published record's
/// scales, or the maxima rule's.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Ways {
    pub on_published_scales: u64,
    pub on_maxima: u64,
}

impl Ways {
    fn value(&self) -> Value {
        json!({"on_published_scales": self.on_published_scales, "on_maxima": self.on_maxima})
    }

    fn read(value: &Value) -> Option<Self> {
        let n = |key: &str| value.get(key).and_then(Value::as_u64);
        Some(Self { on_published_scales: n("on_published_scales")?, on_maxima: n("on_maxima")? })
    }
}

/// What the oracle counted.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Oracle {
    /// The records held to their BF16 weights.
    pub records: u64,
    /// Whose weight scale and divisor are the rule's.
    pub weight_scales: u64,
    /// Whose codes, encoded under the record's own block scales and weight
    /// scale, are the record's.
    pub codes: u64,
    pub code_elements: u64,
    pub code_elements_differing: u64,
    /// The block scales, and those the maxima give.
    pub blocks: u64,
    pub blocks_max_rule: u64,
    /// The records the rule gives back byte for byte.
    pub identical: u64,
    /// The records the rule gives back byte for byte on their own scales
    /// ([`Scales::Published`]).
    pub identical_on_published_scales: u64,
    /// The records whose BF16 weights are in a shard not on disk.
    pub not_on_disk: u64,
    /// Where the first code that is not the rule's is, and what it is.
    pub first_difference: Option<String>,
}

impl Oracle {
    fn add(&mut self, other: &Oracle) {
        self.records += other.records;
        self.weight_scales += other.weight_scales;
        self.codes += other.codes;
        self.code_elements += other.code_elements;
        self.code_elements_differing += other.code_elements_differing;
        self.blocks += other.blocks;
        self.blocks_max_rule += other.blocks_max_rule;
        self.identical += other.identical;
        self.identical_on_published_scales += other.identical_on_published_scales;
        self.not_on_disk += other.not_on_disk;
        if self.first_difference.is_none() {
            self.first_difference.clone_from(&other.first_difference);
        }
    }

    fn value(&self) -> Value {
        json!({
            "records": self.records, "weight_scales_rule": self.weight_scales,
            "codes_rule_under_own_block_scales": self.codes,
            "code_elements": self.code_elements, "code_elements_differing": self.code_elements_differing,
            "blocks": self.blocks, "blocks_max_rule": self.blocks_max_rule,
            "records_identical": self.identical, "records_identical_on_published_scales": self.identical_on_published_scales,
            "records_not_on_disk": self.not_on_disk, "first_difference": self.first_difference,
        })
    }

    fn read(value: &Value) -> Option<Self> {
        let n = |key: &str| value.get(key).and_then(Value::as_u64);
        Some(Self {
            records: n("records")?,
            weight_scales: n("weight_scales_rule")?,
            codes: n("codes_rule_under_own_block_scales")?,
            code_elements: n("code_elements")?,
            code_elements_differing: n("code_elements_differing")?,
            blocks: n("blocks")?,
            blocks_max_rule: n("blocks_max_rule")?,
            identical: n("records_identical")?,
            identical_on_published_scales: n("records_identical_on_published_scales")?,
            not_on_disk: n("records_not_on_disk")?,
            first_difference: value.get("first_difference")?.as_str().map(str::to_owned),
        })
    }

    /// Hold the record `record` of `shape` to the BF16 `weights` it was made
    /// from; `at` names it.
    fn hold(&mut self, weights: &[u16], record: &[u8], shape: [u64; 2], at: &str) -> Result<()> {
        let [rows, columns] = shape;
        let theirs = decode(record, shape)?;
        let ours = quantize(weights, rows, columns)?;
        let on = quantize_on(weights, &theirs)?;
        self.records += 1;
        if ours.scale.to_bits() == theirs.scale.to_bits() && ours.divisor.to_bits() == theirs.divisor.to_bits() {
            self.weight_scales += 1;
        }
        let mut differing = 0u64;
        for (at_byte, (a, b)) in on.codes.iter().zip(&theirs.codes).enumerate() {
            if a == b {
                continue;
            }
            for nibble in 0..2 {
                let (x, y) = ((a >> (4 * nibble)) & 15, (b >> (4 * nibble)) & 15);
                if x != y {
                    differing += 1;
                    if self.first_difference.is_none() {
                        let element = 2 * at_byte as u64 + nibble;
                        let (row, column) = (element / columns, element % columns);
                        let block = theirs.scales[(element / 16) as usize];
                        self.first_difference = Some(format!(
                            "{at}: element ({row}, {column}), BF16 {:#06x} under block scale {block:#04x} and weight scale {:#010x}, is code {x} by the rule, {y} in the record",
                            weights[element as usize],
                            theirs.scale.to_bits()
                        ));
                    }
                }
            }
        }
        self.code_elements += rows * columns;
        self.code_elements_differing += differing;
        self.codes += u64::from(differing == 0);
        self.blocks += theirs.scales.len() as u64;
        self.blocks_max_rule += ours.scales.iter().zip(&theirs.scales).filter(|(a, b)| a == b).count() as u64;
        self.identical += u64::from(encode(&ours)? == record);
        self.identical_on_published_scales += u64::from(encode(&on)? == record);
        Ok(())
    }
}

/// What [`reencode`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reencoded {
    /// The records encoded by ignis, and those kept as the standard file's.
    pub encoded: u64,
    pub kept: u64,
    /// How the encoded records were made.
    pub ways: Ways,
    /// The oracle's totals, when it ran.
    pub oracle: Option<Oracle>,
}

/// Where an expert's BF16 weights are in a shard.
#[derive(Debug, Clone, Copy)]
struct Place {
    shard: usize,
    start: u64,
    /// One expert's bytes: the tensor is `[experts, rows, columns]`.
    expert_bytes: u64,
}

/// The routed experts of a BF16 checkpoint, fused per layer as
/// `gate_up_proj` `[experts, 2 · intermediate, hidden]` (gate's rows, then
/// up's) and `down_proj` `[experts, hidden, intermediate]`, read one expert at
/// a time.
#[derive(Debug)]
struct Weights {
    dir: PathBuf,
    shards: Arc<Vec<String>>,
    /// The tensors whose shard is on disk.
    places: Arc<HashMap<(usize, u8), Place>>,
    /// Of the others, the shard the index puts each in.
    absent: Arc<HashMap<(usize, u8), String>>,
    open: Option<(usize, File)>,
}

/// The checkpoint's name of layer `layer`'s fused `projection`.
fn fused_name(layer: usize, projection: Projection) -> String {
    format!("{PREFIX}{layer}.mlp.experts.{}", projection.suffix())
}

impl Weights {
    /// The checkpoint in `dir`: its index names every layer's two fused
    /// tensors, and each shard of them that is on disk holds them as BF16 of
    /// `geometry`'s shapes.
    fn open(dir: &Path, geometry: &FlashNextGeometry) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let index: Value = serde_json::from_slice(&std::fs::read(&index_path).map_err(|e| fail(format!("read {}: {e}", index_path.display())))?)
            .map_err(|e| fail(format!("{}: {e}", index_path.display())))?;
        let map = index.get("weight_map").and_then(Value::as_object).ok_or_else(|| fail("the checkpoint's index has no weight_map"))?;
        let mut shards: Vec<String> = Vec::new();
        let mut wanted: Vec<((usize, u8), String, usize)> = Vec::new();
        for layer in 0..geometry.layers {
            for projection in Projection::ALL {
                let name = fused_name(layer, projection);
                let shard = map.get(&name).ok_or_else(|| fail(format!("the checkpoint's index has no {name}")))?;
                let shard = shard.as_str().filter(|s| plain(s)).ok_or_else(|| fail(format!("the checkpoint's index puts {name} in {shard}: not a shard of its own directory")))?;
                let at = shards.iter().position(|s| s == shard).unwrap_or_else(|| {
                    shards.push(shard.to_owned());
                    shards.len() - 1
                });
                wanted.push(((layer, projection.code()), name, at));
            }
        }
        let (mut places, mut absent) = (HashMap::new(), HashMap::new());
        for (at, shard) in shards.iter().enumerate() {
            let path = dir.join(shard);
            if !path.exists() {
                for (key, _, _) in wanted.iter().filter(|(_, _, s)| *s == at) {
                    absent.insert(*key, shard.clone());
                }
                continue;
            }
            let (base, header, size) = read_header(&path)?;
            for ((layer, code), name, _) in wanted.iter().filter(|(_, _, s)| *s == at) {
                let projection = Projection::ALL[usize::from(*code)];
                let [rows, columns] = geometry.projection_shape(projection);
                let shape = [geometry.experts, rows, columns];
                let entry = header.get(name).ok_or_else(|| fail(format!("{shard} has no {name}, which the index puts there")))?;
                let dtype = entry.get("dtype").and_then(Value::as_str);
                let found: Option<Vec<u64>> = entry.get("shape").and_then(Value::as_array).and_then(|s| s.iter().map(Value::as_u64).collect());
                if dtype != Some("BF16") || found.as_deref() != Some(&shape[..]) {
                    return Err(fail(format!("{shard}: {name} is {dtype:?} {found:?}, not BF16 {shape:?}")));
                }
                let expert_bytes = rows * columns * 2;
                let offsets: Option<Vec<u64>> = entry.get("data_offsets").and_then(Value::as_array).and_then(|o| o.iter().map(Value::as_u64).collect());
                let place = match offsets.as_deref() {
                    Some(&[a, b]) if b >= a && b - a == geometry.experts * expert_bytes && base + b <= size => Place { shard: at, start: base + a, expert_bytes },
                    _ => return Err(fail(format!("{shard}: {name}'s data_offsets are not its bytes inside the file"))),
                };
                places.insert((*layer, *code), place);
            }
        }
        Ok(Self { dir: dir.to_path_buf(), shards: Arc::new(shards), places: Arc::new(places), absent: Arc::new(absent), open: None })
    }

    /// The same checkpoint, with no shard open: one for another thread.
    fn handle(&self) -> Self {
        Self { dir: self.dir.clone(), shards: self.shards.clone(), places: self.places.clone(), absent: self.absent.clone(), open: None }
    }

    /// The shard that holds layer `layer`'s `projection`, which must be on
    /// disk.
    fn require(&self, layer: usize, projection: Projection) -> Result<&str> {
        match self.places.get(&(layer, projection.code())) {
            Some(place) => Ok(&self.shards[place.shard]),
            None => Err(fail(format!(
                "{} is in {}, which is not in {}",
                fused_name(layer, projection),
                self.absent.get(&(layer, projection.code())).map_or("no shard", String::as_str),
                self.dir.display()
            ))),
        }
    }

    /// The shards on disk that hold the fused tensors, by file name.
    fn present(&self) -> Vec<String> {
        let mut used: Vec<usize> = self.places.values().map(|place| place.shard).collect();
        used.sort_unstable();
        used.dedup();
        used.into_iter().map(|at| self.shards[at].clone()).collect()
    }

    /// Expert `expert`'s BF16 words of layer `layer`'s `projection`, or
    /// `None` when its shard is not on disk.
    fn expert(&mut self, layer: usize, projection: Projection, expert: u64) -> Result<Option<Vec<u16>>> {
        let Some(&place) = self.places.get(&(layer, projection.code())) else { return Ok(None) };
        if self.open.as_ref().map(|(at, _)| *at) != Some(place.shard) {
            self.open = None;
            let path = self.dir.join(&self.shards[place.shard]);
            self.open = Some((place.shard, File::open(&path).map_err(|e| fail(format!("open {}: {e}", path.display())))?));
        }
        let (_, file) = self.open.as_mut().expect("opened above");
        let mut bytes = vec![0u8; place.expert_bytes as usize];
        file.seek(SeekFrom::Start(place.start + expert * place.expert_bytes))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| fail(format!("read {} expert {expert}: {e}", fused_name(layer, projection))))?;
        Ok(Some(bytes.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect()))
    }
}

/// What a layer's `reencode.json` says: whether its down records are
/// re-encoded and on which scales (`changed`), and the oracle's counts when it
/// ran.
fn layer_record(changed: Option<Scales>, ways: Ways, oracle: Option<&Oracle>) -> Value {
    json!({
        "reencoded": if changed.is_some() { vec![Projection::Down.suffix()] } else { vec![] },
        "scales": changed.map(Scales::name),
        "ways": ways.value(),
        "oracle": oracle.map(Oracle::value),
    })
}

/// The layer `dir` holds as asked, if it is done: how its records were
/// made and the oracle's counts, read back.
fn done_as_asked(dir: &Path, changed: Option<Scales>, oracle: bool) -> Option<(Ways, Option<Oracle>)> {
    if !dir.join("DONE").exists() {
        return None;
    }
    let value: Value = serde_json::from_slice(&std::fs::read(dir.join("reencode.json")).ok()?).ok()?;
    let asked = layer_record(changed, Ways::default(), None);
    if value["reencoded"] != asked["reencoded"] || value["scales"] != asked["scales"] {
        return None;
    }
    let ways = Ways::read(value.get("ways")?)?;
    match (oracle, value.get("oracle")) {
        (false, Some(Value::Null)) => Some((ways, None)),
        (true, Some(counted)) if !counted.is_null() => Oracle::read(counted).map(|counted| (ways, Some(counted))),
        _ => None,
    }
}

/// Write the work tree of `options`: the layers already done there as asked
/// are left as they are; `converter.json` is written once every layer is.
pub fn reencode(options: &Reencode, progress: &(dyn Fn(&str) + Sync)) -> Result<Reencoded> {
    let reader = Reader::open(&options.nvfp4)?;
    let model = reader.model().ok_or_else(|| fail(format!("{} is not a .ignis file", options.nvfp4.display())))?;
    let geometry = FlashNextGeometry::of(&reader)?;
    let mut layers = options.layers.clone();
    layers.sort_unstable();
    layers.dedup();
    match layers.iter().find(|&&layer| layer >= geometry.layers) {
        Some(layer) => return Err(fail(format!("layer {layer} is not one of the model's {}", geometry.layers))),
        None if layers.is_empty() => return Err(fail("no layer is named to re-encode")),
        None => {}
    }
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            for projection in Projection::ALL {
                let name = expert_name(layer, expert, projection);
                let nvfp4 = matches!(reader.find(&name), Some(Object::Tensor(t)) if t.format == FORMAT && t.layout == LAYOUT && t.shape == geometry.projection_shape(projection));
                if !nvfp4 {
                    return Err(fail(format!("{}'s {name} is not an NVFP4 record of its shape", options.nvfp4.display())));
                }
            }
        }
    }
    let weights = Weights::open(&options.checkpoint, &geometry)?;
    let mut used: Vec<String> = Vec::new();
    for &layer in &layers {
        used.push(weights.require(layer, Projection::Down)?.to_owned());
    }
    if options.oracle {
        used.extend(weights.present());
    }
    used.sort();
    used.dedup();
    let source_path = options.source.clone().unwrap_or_else(|| options.checkpoint.join(SOURCE));
    let source = source_at(&source_path, &options.checkpoint, &used)?;

    let next = AtomicUsize::new(0);
    let failed = Mutex::new(None);
    let threads = options.threads.clamp(1, MAX_THREADS).min(geometry.layers.max(1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let mut handle = weights.handle();
            let (next, failed, geometry, layers) = (&next, &failed, &geometry, &layers);
            scope.spawn(move || {
                // A reader is no thread's but the one that opened it.
                let reader = match Reader::open(&options.nvfp4) {
                    Ok(reader) => reader,
                    Err(e) => {
                        failed.lock().expect("lock").get_or_insert(e);
                        return;
                    }
                };
                loop {
                    let layer = next.fetch_add(1, Ordering::Relaxed);
                    if layer >= geometry.layers || failed.lock().expect("lock").is_some() {
                        return;
                    }
                    let dir = layer_dir(&options.work, layer);
                    let changed = layers.contains(&layer).then_some(options.scales);
                    if done_as_asked(&dir, changed, options.oracle).is_some() {
                        continue;
                    }
                    match write_layer(&reader, &mut handle, geometry, layer, changed, options.oracle, &dir) {
                        Ok((ways, counted)) => progress(&said(layer, changed, ways, counted.as_ref())),
                        Err(e) => {
                            failed.lock().expect("lock").get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().expect("lock") {
        return Err(e);
    }
    let (mut total, mut ways) = (options.oracle.then(Oracle::default), Ways::default());
    for layer in 0..geometry.layers {
        let dir = layer_dir(&options.work, layer);
        let (made, counted) = done_as_asked(&dir, layers.contains(&layer).then_some(options.scales), options.oracle)
            .ok_or_else(|| fail(format!("{} is not the layer as asked", dir.display())))?;
        ways.on_published_scales += made.on_published_scales;
        ways.on_maxima += made.on_maxima;
        if let (Some(total), Some(counted)) = (total.as_mut(), counted) {
            total.add(&counted);
        }
    }
    let encoded = layers.len() as u64 * geometry.experts;
    let kept = geometry.layers as u64 * geometry.experts * 2 - encoded;
    let name = model.name();
    let converter = match reader.part("record").and_then(|record| Ok(record.payload(super::pack::RECORD)?.data.to_vec())) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        Err(_) => Value::Null,
    };
    let record = json!({
        "converter": "ignis-artifact-experts reencode",
        "record_layout": LAYOUT.name(),
        "expert_format_tag": TAG,
        "divisor_rule": "the reciprocal of the FP32 weight scale, rounded to nearest",
        "records_from": {
            "file": reader.file_name(), "model_id": name.model_id, "weights_id": name.weights_id, "hash": name.hash,
            "converter": converter,
        },
        "source": source,
        "reencoded": {
            "layers": layers, "projection": Projection::Down.suffix(), "records": encoded,
            "scales": options.scales.name(), "ways": ways.value(),
            "criterion": (options.scales == Scales::Published).then_some(CRITERION), "rule": options.scales.rule(),
        },
        "kept": {"records": kept, "activation_scales": "every layer's, as the records_from file holds them"},
        "geometry": {"layers": geometry.layers, "experts": geometry.experts, "hidden": geometry.hidden, "expert_intermediate": geometry.expert_intermediate},
        "oracle": total.as_ref().map(Oracle::value),
    });
    write_file(&options.work.join("converter.json"), record.to_string().as_bytes())?;
    Ok(Reencoded { encoded, kept, ways, oracle: total })
}

/// What is said of layer `layer` once it is written.
fn said(layer: usize, changed: Option<Scales>, ways: Ways, counted: Option<&Oracle>) -> String {
    let what = match changed {
        Some(scales) => format!(
            "down re-encoded ({}): {} on the published scales, {} by the maxima",
            scales.name(),
            ways.on_published_scales,
            ways.on_maxima
        ),
        None => "as the NVFP4 file".to_owned(),
    };
    match counted {
        Some(o) => format!(
            "layer {layer}, {what}: oracle {} records, weight scales {}, codes {} ({} of {} elements differ), block scales of the maxima {} of {}, identical {}, identical on their own scales {}, not on disk {}",
            o.records, o.weight_scales, o.codes, o.code_elements_differing, o.code_elements, o.blocks_max_rule, o.blocks, o.identical, o.identical_on_published_scales, o.not_on_disk
        ),
        None => format!("layer {layer}, {what}"),
    }
}

/// The record of the changed BF16 matrix `weights` whose published record is
/// `published`, made as `scales` says, and the way it took.
fn changed_record(weights: &[u16], published: &[u8], shape: [u64; 2], scales: Scales) -> Result<(Vec<u8>, bool)> {
    let maxima = quantize(weights, shape[0], shape[1])?;
    if scales == Scales::Maxima {
        return Ok((encode(&maxima)?, false));
    }
    let kept = quantize_on(weights, &decode(published, shape)?)?;
    match squared_error(weights, &kept) <= squared_error(weights, &maxima) {
        true => Ok((encode(&kept)?, true)),
        false => Ok((encode(&maxima)?, false)),
    }
}

/// Write layer `layer` into `dir`, its down records re-encoded as `changed`
/// says when it says any; how they were made, and the oracle's counts when it
/// ran.
fn write_layer(reader: &Reader, weights: &mut Weights, geometry: &FlashNextGeometry, layer: usize, changed: Option<Scales>, oracle: bool, dir: &Path) -> Result<(Ways, Option<Oracle>)> {
    if dir.exists() {
        std::fs::remove_dir_all(dir).map_err(|e| fail(format!("remove {}: {e}", dir.display())))?;
    }
    std::fs::create_dir_all(dir).map_err(|e| fail(format!("create {}: {e}", dir.display())))?;
    let bin = dir.join("experts.bin");
    let io = |e: std::io::Error| fail(format!("write {}: {e}", bin.display()));
    let mut out = BufWriter::with_capacity(8 << 20, File::create(&bin).map_err(io)?);
    let (mut hash, mut index, mut offset) = (Sha256::new(), Vec::new(), 0u64);
    let (mut counted, mut ways) = (Oracle::default(), Ways::default());
    for expert in 0..geometry.experts {
        for projection in Projection::ALL {
            let name = expert_name(layer, expert, projection);
            let theirs = reader.payload(&name)?.data;
            let [rows, columns] = geometry.projection_shape(projection);
            let encoded;
            let record = if let Some(scales) = changed.filter(|_| projection == Projection::Down) {
                let words = weights.expert(layer, projection, expert)?.ok_or_else(|| fail(format!("{} is not on disk", fused_name(layer, projection))))?;
                let (made, on_published) = changed_record(&words, theirs, [rows, columns], scales).map_err(|e| fail(format!("{name}: {e}")))?;
                match on_published {
                    true => ways.on_published_scales += 1,
                    false => ways.on_maxima += 1,
                }
                encoded = made;
                &encoded[..]
            } else {
                if oracle {
                    match weights.expert(layer, projection, expert)? {
                        Some(words) => counted.hold(&words, theirs, [rows, columns], &name)?,
                        None => counted.not_on_disk += 1,
                    }
                }
                theirs
            };
            if record.len() as u64 != record_bytes(geometry, projection)? {
                return Err(fail(format!("{name} is {} bytes, not an NVFP4 record of its shape", record.len())));
            }
            out.write_all(record).map_err(io)?;
            hash.update(record);
            index.extend_from_slice(&(expert as u16).to_le_bytes());
            index.extend_from_slice(&[projection.code(), TAG]);
            index.extend_from_slice(&(record.len() as u32).to_le_bytes());
            index.extend_from_slice(&offset.to_le_bytes());
            offset += record.len() as u64;
        }
    }
    out.into_inner().map_err(|e| io(e.into_error()))?.sync_all().map_err(io)?;
    let mut scales = Vec::with_capacity(16);
    for projection in Projection::ALL {
        for name in [divisor_name(layer, projection), scale_name(layer, projection)] {
            let data = reader.payload(&name)?.data;
            if data.len() != 4 {
                return Err(fail(format!("{name} is {} bytes, not an FP32", data.len())));
            }
            scales.extend_from_slice(data);
        }
    }
    write_file(&dir.join("input_scales.bin"), &scales)?;
    let counted = oracle.then_some(counted);
    let layer_json = layer_record(changed, ways, counted.as_ref()).to_string();
    write_file(&dir.join("reencode.json"), layer_json.as_bytes())?;
    write_file(&dir.join("experts.idx"), &index)?;
    let digest = |bytes: &[u8]| hex(&Sha256::digest(bytes));
    let done = json!({"files": {
        "experts.bin": {"bytes": offset, "sha256": hex(&hash.finalize())},
        "experts.idx": {"bytes": index.len(), "sha256": digest(&index)},
        "input_scales.bin": {"bytes": scales.len(), "sha256": digest(&scales)},
        "reencode.json": {"bytes": layer_json.len(), "sha256": digest(layer_json.as_bytes())},
    }});
    write_file(&dir.join("DONE"), done.to_string().as_bytes())?;
    Ok((ways, counted))
}

/// The layers `text` names: numbers and ranges, `3-31` or `0,3-5`.
pub fn parse_layers(text: &str) -> Option<Vec<usize>> {
    let mut layers = BTreeMap::new();
    for piece in text.split(',') {
        let (a, b) = piece.split_once('-').unwrap_or((piece, piece));
        let (a, b) = (a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?);
        if a > b {
            return None;
        }
        for layer in a..=b {
            layers.insert(layer, ());
        }
    }
    Some(layers.into_keys().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_are_numbers_and_ranges() {
        assert_eq!(parse_layers("3-31").unwrap(), (3..=31).collect::<Vec<_>>());
        assert_eq!(parse_layers("5,0,2-3,3").unwrap(), [0, 2, 3, 5]);
        for wrong in ["", "3-", "a", "4-2", "1,,2"] {
            assert_eq!(parse_layers(wrong), None, "{wrong}");
        }
    }
}
