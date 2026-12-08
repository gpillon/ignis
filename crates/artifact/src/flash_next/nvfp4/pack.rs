//! The packer and its check (GitHub #845, flash-next-layout.md §15.5): a
//! `.ignis` Qwen4-35B-A3B whose routed experts are trellis, written again with
//! the converter's NVFP4 records in their place and everything else as it is.
//!
//! Each layer's two activation divisors and the scales they were made from
//! come first in its experts' range, then its records in the trellis file's
//! order, so a layer's records stay one contiguous run. The parts that load on
//! their own (the n-gram table, the MTP head, the vision tower) are held to
//! their SHA-256 and pinned to the new model's hash (ADR 0109); the record
//! part gains `record/experts.json`, the converter's record.
//!
//! A part added beside the trellis file in a file of its own, pinned to the
//! trellis model's hash (#818: the DFlash2 drafter), is carried into the new
//! file when asked for ([`Pack::added_parts`], GitHub #851): a part of its
//! own after the trellis file's, its bytes held to its SHA-256, its version
//! and date as they are, pinned to the new model's hash, and its conversion's
//! record, `record/<part>.json`, in the record part. The new model is the
//! trellis one with its routed experts re-quantized, so the part is its own;
//! another model's is refused, by its file's name, as a load refuses it.
//!
//! [`check`] reads both files whole: every object of the trellis file that is
//! not a routed expert is in the new one, in the same part, with the same
//! descriptor and the same bytes; every routed expert is the work tree's
//! record; every part after the trellis file's is one added beside it,
//! carried as it is; nothing else is there.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::convert::layer_dir;
use super::{divisor_name, record_bytes, scale_name, FORMAT, LAYOUT, TAG};
use crate::flash_next::{expert_name, FlashNextGeometry, Projection};
use crate::ignis::pack::{check_date, resource, write, Content, Layout};
use crate::ignis::{hex, Model, Part, RECORD_PART};
use crate::{fail, ArtifactIdentity, NumericFormat, Object, Reader, Result, StorageLayout, TensorDescriptor};

/// The name of the converter's record in the file's record part.
pub const RECORD: &str = "record/experts.json";

/// What to pack.
#[derive(Debug, Clone)]
pub struct Pack {
    /// Any file of the trellis model.
    pub base: PathBuf,
    /// The converter's work tree, every layer done.
    pub work: PathBuf,
    /// The new model's `weights_id`: not the trellis file's.
    pub weights_id: String,
    /// The day of the parts that change (`YYYY-MM-DD`).
    pub date: String,
    /// The memory, in GB, of the smallest card the file is for; `None` keeps
    /// the trellis file's.
    pub smallest_card_gb: Option<u64>,
    /// The parts added beside the trellis file, each in its file of added
    /// parts (`<model>.<part>.ignis`), to carry into the new file.
    pub added_parts: Vec<String>,
}

/// A part added beside the trellis file: the part as its file lists it, its
/// objects, and the record part they came with.
struct Added {
    part: Part,
    objects: Reader,
    record: Reader,
}

impl Added {
    /// What its conversion recorded, in a record part.
    fn record_name(&self) -> String {
        format!("{RECORD_PART}/{}.json", self.part.name)
    }

    fn record_data(&self) -> Result<&[u8]> {
        let name = self.record_name();
        let data = self.record.payload(&name).map_err(|e| fail(format!("the {} part added beside the trellis file: {e}", self.part.name)))?;
        Ok(data.data)
    }
}

/// The parts `names` added beside the trellis file `reader` opened, as a load
/// finds them: refused, by name, when the trellis file holds such a part
/// itself, and when the file beside it is missing, is another model's or
/// holds no such part.
fn added_parts(reader: &Reader, model: &Model, names: &[String]) -> Result<Vec<Added>> {
    let mut added = Vec::with_capacity(names.len());
    for name in names {
        if model.parts().iter().any(|part| part.name == *name) {
            return Err(fail(format!("{} holds its {name} part already", model.name())));
        }
        if names.iter().filter(|other| *other == name).count() > 1 {
            return Err(fail(format!("the {name} part is named twice")));
        }
        let objects = reader.part(name)?;
        let file = objects.model().expect("a part of a .ignis file");
        let part = file.parts().iter().find(|part| part.name == *name).expect("the part it was read as").clone();
        let record = objects.part(RECORD_PART)?;
        added.push(Added { part, objects, record });
    }
    Ok(added)
}

/// The work tree: each layer's `experts.bin` mapped and its activation
/// divisors and scales, and the converter's record.
pub struct Work {
    layers: Vec<(Mmap, Vec<u8>)>,
    record: Vec<u8>,
}

impl Work {
    /// The work tree at `dir`, for a model of `geometry`: every layer done,
    /// each file of it its `DONE`'s size and SHA-256, each index entry the
    /// NVFP4 record it should be.
    pub fn open(dir: &Path, geometry: &FlashNextGeometry, progress: &mut dyn FnMut(&str)) -> Result<Self> {
        let record_path = dir.join("converter.json");
        let record = std::fs::read(&record_path)
            .map_err(|e| fail(format!("{}: {e}; the converter writes it once every layer is done", record_path.display())))?;
        let value: Value = serde_json::from_slice(&record).map_err(|e| fail(format!("{}: {e}", record_path.display())))?;
        let stated = |key: &str| value.pointer(&format!("/geometry/{key}")).and_then(Value::as_u64);
        let own = [geometry.layers as u64, geometry.experts, geometry.hidden, geometry.expert_intermediate];
        let keys = ["layers", "experts", "hidden", "expert_intermediate"];
        if keys.map(stated) != own.map(Some) {
            return Err(fail(format!("{} is of another model: its geometry is not {keys:?} {own:?}", record_path.display())));
        }
        let mut layers = Vec::with_capacity(geometry.layers);
        for layer in 0..geometry.layers {
            let unit = layer_dir(dir, layer);
            let done = read_done(&unit)?;
            let file = |name: &str| -> Result<Vec<u8>> {
                let bytes = std::fs::read(unit.join(name)).map_err(|e| fail(format!("read {}: {e}", unit.join(name).display())))?;
                check_done(&done, &unit, name, &bytes)?;
                Ok(bytes)
            };
            let index = file("experts.idx")?;
            let scales = file("input_scales.bin")?;
            if scales.len() != 16 {
                return Err(fail(format!("{} is {} bytes, not 16", unit.join("input_scales.bin").display(), scales.len())));
            }
            let entries = 2 * geometry.experts as usize;
            if index.len() != 16 * entries {
                return Err(fail(format!("{} is {} bytes, {entries} entries of 16 expected", unit.join("experts.idx").display(), index.len())));
            }
            let mut offset = 0u64;
            for (at, entry) in index.chunks_exact(16).enumerate() {
                let projection = Projection::ALL[at % 2];
                let of = format!("{} entry {at}", unit.join("experts.idx").display());
                if entry[3] != TAG {
                    return Err(fail(format!("{of}: expert format tag {:#04x} is not NVFP4's, {TAG:#04x}", entry[3])));
                }
                let expected = record_bytes(geometry, projection)?;
                let (expert, bytes) = (u16::from_le_bytes([entry[0], entry[1]]), u64::from(u32::from_le_bytes(entry[4..8].try_into().expect("4 bytes"))));
                let record_offset = u64::from_le_bytes(entry[8..16].try_into().expect("8 bytes"));
                if usize::from(expert) != at / 2 || entry[2] != projection.code() || bytes != expected || record_offset != offset {
                    return Err(fail(format!(
                        "{of} is expert {expert} projection {} of {bytes} bytes at {record_offset}; expert {} projection {} of {expected} bytes at {offset} expected",
                        entry[2],
                        at / 2,
                        projection.code()
                    )));
                }
                offset += bytes;
            }
            let path = unit.join("experts.bin");
            let opened = File::open(&path).map_err(|e| fail(format!("open {}: {e}", path.display())))?;
            // SAFETY: the work tree is the converter's, and nothing writes it while it is packed.
            let map = unsafe { Mmap::map(&opened) }.map_err(|e| fail(format!("map {}: {e}", path.display())))?;
            if map.len() as u64 != offset {
                return Err(fail(format!("{} is {} bytes, its index covers {offset}", path.display(), map.len())));
            }
            check_done(&done, &unit, "experts.bin", &map)?;
            progress(&format!("layer {layer}: {offset} bytes of NVFP4 records, as its DONE records them"));
            layers.push((map, scales));
        }
        Ok(Self { layers, record })
    }

    /// Layer `layer`'s record of `expert` and `projection`.
    fn record(&self, geometry: &FlashNextGeometry, layer: usize, expert: u64, projection: Projection) -> Result<&[u8]> {
        let [gate_up, down] = Projection::ALL.map(|p| record_bytes(geometry, p));
        let (gate_up, down) = (gate_up?, down?);
        let start = expert * (gate_up + down) + if projection == Projection::Down { gate_up } else { 0 };
        let bytes = if projection == Projection::Down { down } else { gate_up };
        Ok(&self.layers[layer].0[start as usize..(start + bytes) as usize])
    }

    /// Layer `layer`'s four scalars: gate/up's divisor and scale, down's
    /// divisor and scale, each with its object's name.
    fn scalars(&self, layer: usize) -> [(String, &[u8]); 4] {
        let bytes = &self.layers[layer].1;
        [
            (divisor_name(layer, Projection::GateUp), &bytes[0..4]),
            (scale_name(layer, Projection::GateUp), &bytes[4..8]),
            (divisor_name(layer, Projection::Down), &bytes[8..12]),
            (scale_name(layer, Projection::Down), &bytes[12..16]),
        ]
    }
}

type Done = HashMap<String, (u64, String)>;

fn read_done(unit: &Path) -> Result<Done> {
    let path = unit.join("DONE");
    let value: Value = serde_json::from_slice(&std::fs::read(&path).map_err(|e| fail(format!("{}: {e}; the layer is not converted", path.display())))?)
        .map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let files = value.get("files").and_then(Value::as_object).ok_or_else(|| fail(format!("{} has no files", path.display())))?;
    files
        .iter()
        .map(|(name, entry)| {
            let bytes = entry.get("bytes").and_then(Value::as_u64);
            let sha256 = entry.get("sha256").and_then(Value::as_str);
            match (bytes, sha256) {
                (Some(bytes), Some(sha256)) => Ok((name.clone(), (bytes, sha256.to_ascii_lowercase()))),
                _ => Err(fail(format!("{}: {name} has no bytes and sha256", path.display()))),
            }
        })
        .collect()
}

fn check_done(done: &Done, unit: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let (size, sha256) = done.get(name).ok_or_else(|| fail(format!("{}'s DONE does not list {name}", unit.display())))?;
    if bytes.len() as u64 != *size || hex(&Sha256::digest(bytes)) != *sha256 {
        return Err(fail(format!("{} is not what its DONE records", unit.join(name).display())));
    }
    Ok(())
}

/// The routed experts' `(layer, expert, projection)`, by object name.
fn routed(geometry: &FlashNextGeometry) -> HashMap<String, (usize, u64, Projection)> {
    let mut names = HashMap::new();
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            for projection in Projection::ALL {
                names.insert(expert_name(layer, expert, projection), (layer, expert, projection));
            }
        }
    }
    names
}

/// A model's own text part, and its record part.
fn own_parts(model: &Model, of: &str) -> Result<(usize, usize)> {
    let find = |name: &str, own: bool| model.parts().iter().position(|part| part.name == name && part.identity.is_none() == own);
    match (find("text", true), find(RECORD_PART, false)) {
        (Some(text), Some(record)) => Ok((text, record)),
        _ => Err(fail(format!("{of} has no text part of its own and record part"))),
    }
}

fn model_of<'a>(reader: &'a Reader, path: &Path) -> Result<&'a Model> {
    let model = reader.model().ok_or_else(|| fail(format!("{} is not a .ignis file", path.display())))?;
    if let Some(missing) = model.missing().iter().flatten().next() {
        return Err(fail(missing));
    }
    Ok(model)
}

/// Write the trellis model of `options` again as `out` (one file), its routed
/// experts the work tree's NVFP4 records. Returns the file.
pub fn pack(options: &Pack, out: &Path, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    check_date(&options.date)?;
    let reader = Reader::open(&options.base)?;
    let model = model_of(&reader, &options.base)?;
    let of = model.name().to_string();
    if options.weights_id == model.name().weights_id {
        return Err(fail(format!("{of} has weights_id {} already: the NVFP4 file needs one of its own", options.weights_id)));
    }
    let geometry = FlashNextGeometry::of(&reader)?;
    let (text, record_part) = own_parts(model, &of)?;
    let added = added_parts(&reader, model, &options.added_parts)?;
    let work = Work::open(&options.work, &geometry, progress)?;

    let routed = routed(&geometry);
    let mut seen = vec![0usize; geometry.layers];
    let mut content = Content {
        identity: ArtifactIdentity { model_id: model.name().model_id.clone(), weights_id: options.weights_id.clone() },
        metadata: model.metadata().clone(),
        parts: model.parts().iter().map(|part| Part { bytes: 0, ..part.clone() }).collect(),
        objects: Vec::new(),
        added_to: None,
    };
    if let Some(gb) = options.smallest_card_gb {
        content.metadata.insert("smallest_card_gb".into(), gb.into());
    }
    for at in [text, record_part] {
        let part = &mut content.parts[at];
        (part.sha256, part.date) = (String::new(), options.date.clone());
        if let Some(identity) = &mut part.identity {
            identity.weights_id = options.weights_id.clone();
        }
    }
    let per_layer = 2 * geometry.experts as usize;
    for (part, object) in model.objects() {
        let Some(&(layer, expert, projection)) = routed.get(object.name()).filter(|_| *part == text) else {
            content.add(*part, object.clone(), reader.payload_at(object)?.data);
            continue;
        };
        let at = (expert as usize) * 2 + projection.code() as usize;
        let trellis = matches!(object, Object::Tensor(t) if t.layout == StorageLayout::TrellisTile16V1);
        if !trellis || seen[layer] != at || (at > 0 && !matches!(content.objects.last(), Some((_, last, _)) if last.name() == expert_name(layer, (at as u64 - 1) / 2, Projection::ALL[(at - 1) % 2]))) {
            return Err(fail(format!("{of}'s {} is not the trellis record of a layer's experts in their order, one after the other", object.name())));
        }
        if at == 0 {
            for (name, data) in work.scalars(layer) {
                content.add(text, scalar(&name), data);
            }
        }
        let data = work.record(&geometry, layer, expert, projection)?;
        let shape = geometry.projection_shape(projection).to_vec();
        let descriptor = TensorDescriptor { name: object.name().to_owned(), shape, format: FORMAT, layout: LAYOUT, offset: 0, bytes: data.len() as u64 };
        content.add(text, Object::Tensor(descriptor), data);
        seen[layer] += 1;
    }
    if let Some(layer) = seen.iter().position(|&n| n != per_layer) {
        return Err(fail(format!("{of} has {} of layer {layer}'s {per_layer} trellis records", seen[layer])));
    }
    // A carried part keeps its SHA-256, which the write holds its bytes to.
    for carried in &added {
        content.parts.push(Part { bytes: 0, ..carried.part.clone() });
        let at = content.parts.len() - 1;
        for object in carried.objects.objects() {
            content.add(at, object.clone(), carried.objects.payload_at(object)?.data);
        }
    }
    content.add(record_part, resource(RECORD, &work.record), &work.record);
    for carried in &added {
        let data = carried.record_data()?;
        content.add(record_part, resource(&carried.record_name(), data), data);
    }
    write(content, out, Layout::One, progress)
}

/// A rank-0 FP32.
fn scalar(name: &str) -> Object {
    Object::Tensor(TensorDescriptor { name: name.to_owned(), shape: vec![], format: NumericFormat::Fp32, layout: StorageLayout::ContiguousLeV1, offset: 0, bytes: 4 })
}

/// What [`check`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checked {
    /// The trellis file's objects that are not routed experts, all in the
    /// new file as they are, and their bytes.
    pub kept: usize,
    pub kept_bytes: u64,
    /// The SHA-256 over each kept object's name and SHA-256, in the trellis
    /// file's order: the same of both files.
    pub kept_sha256: String,
    /// The NVFP4 records, each the work tree's.
    pub records: usize,
    /// The activation divisors and scales.
    pub scalars: usize,
    /// The objects of the parts added beside the trellis file and their
    /// records, carried as they are.
    pub added: usize,
    /// The parts, in the index's order.
    pub parts: Vec<String>,
}

/// Check the file at `file` against the trellis file at `base` and the work
/// tree at `work` it was packed from.
pub fn check(base: &Path, file: &Path, work: &Path, progress: &mut dyn FnMut(&str)) -> Result<Checked> {
    let (old, new) = (Reader::open(base)?, Reader::open(file)?);
    let (before, after) = (model_of(&old, base)?, model_of(&new, file)?);
    let geometry = FlashNextGeometry::of(&old)?;
    let work = Work::open(work, &geometry, progress)?;
    let (text, record_part) = own_parts(before, &before.name().to_string())?;
    let parts: Vec<String> = after.parts().iter().map(|part| part.name.clone()).collect();
    let own = before.parts().len();
    let added = added_parts(&old, before, parts.get(own..).unwrap_or_default())?;
    let named = before.parts().iter().map(|part| &part.name).chain(added.iter().map(|carried| &carried.part.name));
    if !parts.iter().eq(named) {
        return Err(fail(format!("{} has the parts {parts:?}, not the trellis file's and the ones added beside it", file.display())));
    }
    for (at, (old_part, new_part)) in before.parts().iter().zip(after.parts()).enumerate() {
        if at != text && at != record_part && (old_part.sha256 != new_part.sha256 || old_part.identity != new_part.identity) {
            return Err(fail(format!("{}'s {} part is not the trellis file's", file.display(), new_part.name)));
        }
    }
    for (carried, new_part) in added.iter().zip(&after.parts()[own..]) {
        let (a, b) = (&carried.part, new_part);
        if (&a.identity, &a.sha256, a.bytes, a.version, &a.date) != (&b.identity, &b.sha256, b.bytes, b.version, &b.date) {
            return Err(fail(format!("{}'s {} part is not the one added beside the trellis file", file.display(), b.name)));
        }
    }
    if let Some(part) = after.parts().iter().find(|part| part.model != *after.name()) {
        return Err(fail(format!("{}'s {} part is not pinned to the model's hash", file.display(), part.name)));
    }
    let mut found: HashMap<&str, (usize, &Object)> = after.objects().iter().map(|(part, object)| (object.name(), (*part, object))).collect();
    let routed = routed(&geometry);
    let mut checked = Checked { kept: 0, kept_bytes: 0, kept_sha256: String::new(), records: 0, scalars: 0, added: 0, parts };
    let mut kept_hash = Sha256::new();
    let missing = |name: &str| fail(format!("{} has no {name}", file.display()));
    for (part, object) in before.objects() {
        let name = object.name();
        let (new_part, new_object) = found.remove(name).ok_or_else(|| missing(name))?;
        let new_data = new.payload_at(new_object)?.data;
        if let Some(&(layer, expert, projection)) = routed.get(name).filter(|_| *part == text) {
            let shape = geometry.projection_shape(projection);
            let nvfp4 = matches!(new_object, Object::Tensor(t) if t.format == FORMAT && t.layout == LAYOUT && t.shape == shape);
            if new_part != text || !nvfp4 || new_data != work.record(&geometry, layer, expert, projection)? {
                return Err(fail(format!("{}'s {name} is not the work tree's NVFP4 record", file.display())));
            }
            checked.records += 1;
            continue;
        }
        let same = |o: &Object, p: usize| (strip(o), before.parts()[p].name.clone());
        let data = old.payload_at(object)?.data;
        let sha256 = Sha256::digest(data);
        if same(object, *part) != (strip(new_object), after.parts()[new_part].name.clone()) || Sha256::digest(new_data) != sha256 {
            return Err(fail(format!("{}'s {name} is not the trellis file's", file.display())));
        }
        kept_hash.update(name.as_bytes());
        kept_hash.update(sha256);
        checked.kept += 1;
        checked.kept_bytes += object.bytes();
        if checked.kept.is_multiple_of(2000) {
            progress(&format!("{} objects of the trellis file found as they are", checked.kept));
        }
    }
    for layer in 0..geometry.layers {
        for (name, data) in work.scalars(layer) {
            let (part, object) = found.remove(name.as_str()).ok_or_else(|| missing(&name))?;
            if part != text || strip(object) != strip(&scalar(&name)) || new.payload_at(object)?.data != data {
                return Err(fail(format!("{}'s {name} is not the work tree's", file.display())));
            }
            checked.scalars += 1;
        }
    }
    let (part, object) = found.remove(RECORD).ok_or_else(|| missing(RECORD))?;
    if part != record_part || new.payload_at(object)?.data != work.record {
        return Err(fail(format!("{}'s {RECORD} is not the work tree's converter.json", file.display())));
    }
    for (at, carried) in (own..).zip(&added) {
        let of = format!("the {} part added beside the trellis file", carried.part.name);
        for object in carried.objects.objects() {
            let name = object.name();
            let (part, new_object) = found.remove(name).ok_or_else(|| missing(name))?;
            if part != at || strip(new_object) != strip(object) || new.payload_at(new_object)?.data != carried.objects.payload_at(object)?.data {
                return Err(fail(format!("{}'s {name} is not {of}'s", file.display())));
            }
            checked.added += 1;
        }
        let name = carried.record_name();
        let (part, object) = found.remove(name.as_str()).ok_or_else(|| missing(&name))?;
        if part != record_part || new.payload_at(object)?.data != carried.record_data()? {
            return Err(fail(format!("{}'s {name} is not {of}'s record", file.display())));
        }
        checked.added += 1;
    }
    if let Some(name) = found.keys().next() {
        return Err(fail(format!("{} holds {name}, which is neither the trellis file's nor the converter's", file.display())));
    }
    checked.kept_sha256 = hex(&kept_hash.finalize());
    Ok(checked)
}

/// An object's descriptor without where it is.
fn strip(object: &Object) -> Object {
    let mut object = object.clone();
    match &mut object {
        Object::Tensor(t) => t.offset = 0,
        Object::Resource(r) => r.offset = 0,
    }
    object
}
