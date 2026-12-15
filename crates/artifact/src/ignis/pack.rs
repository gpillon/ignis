//! Writing `.ignis` files: a `.ninfer` model repacked, a model's files joined
//! into one or split into several, a part added beside a model's file in a
//! file of its own, their bytes checked, their metadata edited.
//!
//! An object's bytes are copied as they are and in the index's order, so a
//! model says the same of itself whatever files it is in: only where its
//! objects are differs. The objects are written first and the headers last,
//! under names that nothing opens until every file is complete.

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use super::{
    check_metadata, file_name, hex, payload_after, places, read as read_files, Card, Header, ModelName, Part, ADDED_PARTS,
    EXPERT_TRAFFIC, MAGIC, PREFIX_BYTES, RECORD_PART, SMALLEST_CARD, VERSION,
};
use crate::flash_next::check_companion_pair;
use crate::packer::sidecar_path;
use crate::writer::object_value;
use crate::{
    align_up, fail, verify as verify_sidecar, ArtifactIdentity, NumericFormat, Object, Reader, ResourceDescriptor,
    ResourceEncoding, Result, Sidecar, StorageLayout, TensorDescriptor,
};

/// What a file's card may take of its header: the names and sizes of some
/// seven hundred files.
const CARD_BYTES: u64 = 64 << 10;

/// What the first file's header keeps free for metadata to grow into.
const METADATA_ROOM_BYTES: u64 = 1 << 20;

/// Copied and hashed at a time.
const CHUNK_BYTES: usize = 8 << 20;

/// The files a model is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// One file.
    One,
    /// The first part and the record in the main file, each other part in a
    /// file of its own.
    Parts,
    /// Pieces of at most `bytes` each, cut between objects.
    Pieces { bytes: u64 },
}

/// A `.ninfer` model to repack.
#[derive(Debug, Clone)]
pub struct Repack {
    /// The main container.
    pub main: PathBuf,
    /// The companions loaded on their own, each with the name of its part.
    pub companions: Vec<(String, PathBuf)>,
    pub smallest_card_gb: u64,
    /// The version of every part, and the day it is from (`YYYY-MM-DD`).
    pub version: u64,
    pub date: String,
}

/// A companion container to add to a `.ignis` model whose file has no such
/// part, in a file of its own beside the model's.
#[derive(Debug, Clone)]
pub struct Add {
    /// Any file of the model.
    pub model: PathBuf,
    /// The `.ninfer` main container the model was repacked from, which the
    /// companion is pinned to.
    pub main: PathBuf,
    /// The part's name, and the companion that holds it.
    pub part: String,
    pub companion: PathBuf,
    /// The part's version, and the day it is from (`YYYY-MM-DD`).
    pub version: u64,
    pub date: String,
}

/// The parts of a `.ninfer` main container, by what its objects' names say:
/// the n-gram table, the 27B's drafters and vision tower, the image model's
/// units; the rest, the frontend included, is the text model's.
fn part_of(object: &str) -> &str {
    const UNITS: [&str; 6] = ["mtp", "vision", "dflash2", "text_encoder", "transformer", "vae"];
    if object.ends_with(".ngram_embedding.weight") {
        return "ngram";
    }
    object.split_once('/').map(|(unit, _)| unit).filter(|unit| UNITS.contains(unit)).unwrap_or("text")
}

/// A model to write: its parts, and every object with its part and its bytes.
/// A part whose SHA-256 is set is held to it.
pub(crate) struct Content<'a> {
    pub identity: ArtifactIdentity,
    pub metadata: Map<String, Value>,
    pub parts: Vec<Part>,
    pub objects: Vec<(usize, Object, &'a [u8])>,
    /// The model a file of added parts belongs to; `None` for a model.
    pub added_to: Option<ModelName>,
}

impl<'a> Content<'a> {
    fn part(&mut self, name: &str, (version, date): (u64, &str), identity: Option<ArtifactIdentity>) -> usize {
        if let Some(at) = self.parts.iter().position(|part| part.name == name && part.identity == identity) {
            return at;
        }
        let model = ModelName { model_id: String::new(), weights_id: String::new(), hash: String::new() };
        self.parts.push(Part { name: name.into(), version, date: date.into(), model, identity, bytes: 0, sha256: String::new() });
        self.parts.len() - 1
    }

    pub fn add(&mut self, part: usize, object: Object, data: &'a [u8]) {
        self.parts[part].bytes += object.bytes();
        self.objects.push((part, object, data));
    }
}

/// Repack the `.ninfer` model of `options` as the `.ignis` file `out`, in
/// `layout`, every object as it is. What the model's sidecars record goes with
/// it. Returns the first file.
pub fn repack(options: &Repack, out: &Path, layout: Layout, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    repack_with(options, None, out, layout, progress)
}

/// [`repack`], with the parts loaded on their own of the `.ignis` model that
/// the file at `carried` is one of: each as it is, its bytes held to its
/// SHA-256, its version and date its own, pinned to the new model's hash, and
/// what its conversion recorded in the record part (GitHub #962). The new
/// model is that one's family with other weights, an abliteration's, whose
/// MTP head, vision tower and drafter are the published model's: another
/// model's parts, the same weights' and a part `options` names a companion
/// for are refused.
pub fn repack_carrying(options: &Repack, carried: &Path, out: &Path, layout: Layout, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    repack_with(options, Some(carried), out, layout, progress)
}

/// The parts loaded on their own of the model at `path`, for a model of
/// `main`'s family to carry: each part as its file lists it and its objects,
/// and the reader that holds them and the records.
fn carried_parts<'a>(reader: &'a Reader, path: &Path, main: &Reader, companions: &[(String, PathBuf)]) -> Result<Vec<(&'a Part, Vec<&'a Object>)>> {
    let model = reader.model().ok_or_else(|| fail(format!("{} is not a .ignis file", path.display())))?;
    if let Some(missing) = model.missing().iter().flatten().next() {
        return Err(fail(missing));
    }
    let (theirs, ours) = (model.name(), main.identity());
    if theirs.model_id != ours.model_id {
        return Err(fail(format!("{} is another model, {theirs}: its parts are not {}'s", file_name(path), ours.model_id)));
    }
    if theirs.weights_id == ours.weights_id {
        return Err(fail(format!("{} has the weights id {} too: a model that carries another's parts needs one of its own", file_name(path), ours.weights_id)));
    }
    let mut carried = Vec::new();
    for (at, part) in model.parts().iter().enumerate().filter(|(_, part)| part.identity.is_some() && part.name != RECORD_PART) {
        if companions.iter().any(|(name, _)| *name == part.name) {
            return Err(fail(format!("the {} part is named twice: a companion, and {}'s", part.name, file_name(path))));
        }
        let objects = model.objects().iter().filter(|(of, _)| *of == at).map(|(_, object)| object).collect();
        carried.push((part, objects));
    }
    Ok(carried)
}

fn repack_with(options: &Repack, carried: Option<&Path>, out: &Path, layout: Layout, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    check_date(&options.date)?;
    let of = (options.version, options.date.as_str());
    let main = open_ninfer(&options.main)?;
    let sidecar = sidecar_of(&options.main)?;
    let report = verify_sidecar(&main, &Sidecar::load(&sidecar)?)?;
    if !report.is_clean() {
        let name = file_name(&sidecar);
        return Err(fail(format!("{} is not what {name} records: {:?} {:?}", file_name(&options.main), report.global_flags, report.flagged())));
    }
    let mut companions = Vec::new();
    for (name, path) in &options.companions {
        let (reader, record) = pinned_companion(path, &main, name)?;
        companions.push((name.clone(), reader, record));
    }

    let carried_reader = carried.map(Reader::open).transpose()?;
    let carried = match (&carried_reader, carried) {
        (Some(reader), Some(path)) => carried_parts(reader, path, &main, &options.companions)?,
        _ => Vec::new(),
    };

    let record = read(&sidecar)?;
    let counts = expert_counts(&record, &sidecar)?;
    let counted = counts.as_ref().map(|(shape, counts)| (shape, counts.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>()));

    let mut content = Content {
        identity: main.identity().clone(),
        metadata: Map::from_iter([(SMALLEST_CARD.to_owned(), json!(options.smallest_card_gb))]),
        parts: Vec::new(),
        objects: Vec::new(),
        added_to: None,
    };
    for object in main.objects() {
        let part = content.part(part_of(object.name()), of, None);
        content.add(part, object.clone(), main.payload_at(object)?.data);
    }
    for (name, reader, _) in &companions {
        let part = content.part(name, of, Some(reader.identity().clone()));
        for object in reader.objects() {
            content.add(part, object.clone(), reader.payload_at(object)?.data);
        }
    }
    // A carried part keeps its SHA-256, which the write holds its bytes to.
    let mut carried_records = Vec::new();
    for (theirs, objects) in &carried {
        let reader = carried_reader.as_ref().expect("the reader the parts were read from");
        content.parts.push(Part { bytes: 0, ..(*theirs).clone() });
        let part = content.parts.len() - 1;
        for object in objects {
            content.add(part, (*object).clone(), reader.payload_at(object)?.data);
        }
        let name = format!("{RECORD_PART}/{}.json", theirs.name);
        let model = reader.model().expect("a .ignis file");
        if let Some((_, object)) = model.objects().iter().find(|(of, object)| model.parts()[*of].name == RECORD_PART && object.name() == name) {
            carried_records.push((name, reader.payload_at(object)?.data));
        }
    }
    let of_record = ArtifactIdentity { model_id: format!("{}-record", main.identity().model_id), weights_id: main.identity().weights_id.clone() };
    let part = content.part(RECORD_PART, of, Some(of_record));
    if let Some((shape, bytes)) = &counted {
        content.add(part, tensor(EXPERT_TRAFFIC, NumericFormat::I64, &shape[..]), bytes);
    }
    content.add(part, resource("record/model.json", &record), &record);
    for (name, _, record) in &companions {
        content.add(part, resource(&format!("record/{name}.json"), record), record);
    }
    for (name, data) in &carried_records {
        content.add(part, resource(name, data), data);
    }
    write(content, out, layout, progress)
}

/// Write the model that the `.ignis` file at `path` is one of again, as `out`
/// in `layout`: joined into one file, or split, every part there. Returns the
/// first file.
pub fn rewrite(path: &Path, out: &Path, layout: Layout, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let reader = Reader::open(path)?;
    let model = reader.model().ok_or_else(|| fail(format!("{} is not a .ignis file", file_name(path))))?;
    if let Some(missing) = model.missing().iter().flatten().next() {
        return Err(fail(missing));
    }
    let objects = model
        .objects()
        .iter()
        .map(|(part, object)| Ok((*part, object.clone(), reader.payload_at(object)?.data)))
        .collect::<Result<_>>()?;
    let content = Content {
        identity: reader.identity().clone(),
        metadata: model.metadata().clone(),
        parts: model.parts().to_vec(),
        objects,
        added_to: None,
    };
    write(content, out, layout, progress)
}

/// A part loaded on its own of a `.ignis` model to write again from a later
/// conversion of it, such as an MTP head its publisher updated after the
/// trunk (GitHub #972).
#[derive(Debug, Clone)]
pub struct Replace {
    /// Any file of the model.
    pub model: PathBuf,
    /// The `.ninfer` main container the companion is pinned to: one of the
    /// model's family, its own weights or the ones it carries the parts of.
    pub main: PathBuf,
    /// The part's name, and the companion that holds its new conversion.
    pub part: String,
    pub companion: PathBuf,
    /// The new part's version, the one it replaces' next when `None`, and the
    /// day it is from (`YYYY-MM-DD`).
    pub version: Option<u64>,
    pub date: String,
}

/// The companion `.ninfer` at `path` for the part `name`, and its sidecar's
/// bytes, held to the main container `main` its sidecar pins it to.
fn pinned_companion(path: &Path, main: &Reader, name: &str) -> Result<(Reader, Vec<u8>)> {
    let companion = open_ninfer(path)?;
    let record = read(&sidecar_of(path)?)?;
    let pin: Value = serde_json::from_slice(&record).map_err(|e| fail(format!("{}'s sidecar: {e}", file_name(path))))?;
    check_companion_pair(&pin, main, name)?;
    Ok((companion, record))
}

/// Write the model that the `.ignis` file at `options.model` is one of again,
/// as `out` in `layout`, with its part `options.part` the companion's: every
/// other part as it is, its bytes held to its SHA-256, and its record the
/// conversion's in the record part. A part loaded on its own does not enter
/// the model's hash, so the model keeps its name and every pin to it. The
/// companion is held to the main container it is pinned to, which must be of
/// the model's family, and must be another conversion of the same part: a
/// part the model does not hold as one loaded on its own, a companion of
/// another kind and the conversion it holds already are refused. Returns the
/// first file.
pub fn replace(options: &Replace, out: &Path, layout: Layout, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    check_date(&options.date)?;
    let reader = Reader::open(&options.model)?;
    let of = file_name(&options.model);
    let model = reader.model().ok_or_else(|| fail(format!("{of} is not a .ignis file")))?;
    if model.is_added() {
        return Err(fail(format!("{of} holds added parts: give a file of the model")));
    }
    if let Some(missing) = model.missing().iter().flatten().next() {
        return Err(fail(missing));
    }
    let name = options.part.as_str();
    let at = model
        .parts()
        .iter()
        .position(|part| part.name == name && part.identity.is_some() && part.name != RECORD_PART)
        .ok_or_else(|| fail(format!("{of} holds no {name} part loaded on its own")))?;
    let held = model.parts()[at].identity.clone().expect("a part loaded on its own");

    let main = open_ninfer(&options.main)?;
    if main.identity().model_id != model.name().model_id {
        return Err(fail(format!(
            "{} is {}: not the family of {of}, {}",
            file_name(&options.main),
            main.identity().model_id,
            model.name().model_id
        )));
    }
    let (companion, record) = pinned_companion(&options.companion, &main, name)?;
    let theirs = companion.identity();
    if theirs.model_id != held.model_id {
        return Err(fail(format!(
            "{} is no {name} part: it is {}/{}, and the {name} part of {of} is {}/{}",
            file_name(&options.companion),
            theirs.model_id,
            theirs.weights_id,
            held.model_id,
            held.weights_id
        )));
    }
    if *theirs == held {
        return Err(fail(format!("{of} holds that {name} already: {}/{}", held.model_id, held.weights_id)));
    }

    let old = &model.parts()[at];
    let version = options.version.unwrap_or(old.version + 1);
    let mut parts = model.parts().to_vec();
    parts[at] = Part { version, date: options.date.clone(), identity: Some(theirs.clone()), bytes: 0, sha256: String::new(), ..old.clone() };
    let record_name = format!("{RECORD_PART}/{name}.json");
    let record_at = parts.iter().position(|part| part.name == RECORD_PART);
    // The record part's bytes change with the conversion's record: its hash is the write's.
    if let Some(record_at) = record_at {
        parts[record_at].sha256.clear();
    }
    for part in &mut parts {
        part.bytes = 0;
    }
    let mut content = Content { identity: reader.identity().clone(), metadata: model.metadata().clone(), parts, objects: Vec::new(), added_to: None };
    let (mut placed, mut recorded) = (false, false);
    for (part, object) in model.objects() {
        if *part == at {
            if !placed {
                for object in companion.objects() {
                    content.add(at, object.clone(), companion.payload_at(object)?.data);
                }
                placed = true;
            }
            continue;
        }
        if Some(*part) == record_at && object.name() == record_name {
            content.add(*part, resource(&record_name, &record), &record);
            recorded = true;
            continue;
        }
        content.add(*part, object.clone(), reader.payload_at(object)?.data);
    }
    if !recorded {
        let record_at = record_at.ok_or_else(|| fail(format!("{of} has no record part to hold {record_name}")))?;
        content.add(record_at, resource(&record_name, &record), &record);
    }
    // Every other part keeps its SHA-256, which the write holds its bytes to: the model's own parts, and so
    // its name, are the same.
    write(content, out, layout, progress)
}

/// Add the companion of `options` to the `.ignis` model whose file has no such
/// part, in a file of its own beside the model's first file, under the name a
/// load looks for it by (`<model>.<part>.ignis`), with what the companion's
/// sidecar records: the model's files are left as they are. The companion is
/// held to the `.ninfer` main container it is pinned to, and that container
/// to the model, by the hash of the parts it was repacked into. Returns the
/// file.
pub fn add(options: &Add, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    check_date(&options.date)?;
    let name = options.part.as_str();
    let plain = !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !plain || name == RECORD_PART {
        return Err(fail(format!("{name:?} cannot name an added part")));
    }
    let (model, _) = read_files(&options.model)?;
    let of = file_name(&options.model);
    if model.is_added() {
        return Err(fail(format!("{of} holds added parts: give a file of the model")));
    }
    if model.parts().iter().any(|part| part.name == name) {
        return Err(fail(format!("{of} holds its {name} part already")));
    }
    let out = model.added_path(name);
    if out.exists() {
        return Err(fail(format!("{} is there already", out.display())));
    }

    let main = open_ninfer(&options.main)?;
    let (companion, record) = pinned_companion(&options.companion, &main, name)?;
    let repacked = repacked_name(&main, progress)?;
    if repacked != *model.name() {
        return Err(fail(format!(
            "{} is not the model of {of}: repacked, it would be {repacked}, and the model is {}",
            file_name(&options.main),
            model.name()
        )));
    }

    let of_part = (options.version, options.date.as_str());
    let mut content = Content {
        identity: ArtifactIdentity { model_id: model.name().model_id.clone(), weights_id: model.name().weights_id.clone() },
        metadata: Map::new(),
        parts: Vec::new(),
        objects: Vec::new(),
        added_to: Some(model.name().clone()),
    };
    let part = content.part(name, of_part, Some(companion.identity().clone()));
    for object in companion.objects() {
        content.add(part, object.clone(), companion.payload_at(object)?.data);
    }
    let of_record = ArtifactIdentity { model_id: format!("{}-record", content.identity.model_id), weights_id: content.identity.weights_id.clone() };
    let part = content.part(RECORD_PART, of_part, Some(of_record));
    content.add(part, resource(&format!("record/{name}.json"), &record), &record);
    write(content, &out, Layout::One, progress)
}

/// The name of the model `main` repacks into: the hash of its own parts,
/// which reads every byte of it.
fn repacked_name(main: &Reader, progress: &mut dyn FnMut(&str)) -> Result<ModelName> {
    let mut parts: Vec<(String, Sha256)> = Vec::new();
    let (mut read, total) = (0u64, main.objects().iter().map(Object::bytes).sum::<u64>());
    for object in main.objects() {
        let name = part_of(object.name());
        let at = match parts.iter().position(|(part, _)| part == name) {
            Some(at) => at,
            None => {
                parts.push((name.to_owned(), Sha256::new()));
                parts.len() - 1
            }
        };
        hash_object(&mut parts[at].1, object, main.payload_at(object)?.data, |_| Ok(()))?;
        if (read + object.bytes()) >> 30 != read >> 30 {
            progress(&format!("{} of {total} bytes of {} read", read + object.bytes(), main.identity().model_id));
        }
        read += object.bytes();
    }
    let unnamed = ModelName { model_id: String::new(), weights_id: String::new(), hash: String::new() };
    let parts: Vec<Part> = parts
        .into_iter()
        .map(|(name, hash)| Part {
            name,
            version: 1,
            date: String::new(),
            model: unnamed.clone(),
            identity: None,
            bytes: 0,
            sha256: hex(&hash.finalize()),
        })
        .collect();
    Ok(ModelName::of(main.identity(), &parts))
}

/// Check every byte of the model that the `.ignis` file at `path` is one of,
/// or of the added parts it holds, against its parts' hashes. Returns the parts whose bytes are not theirs; one
/// with a missing file is told to `progress` and not checked.
pub fn verify(path: &Path, progress: &mut dyn FnMut(&str)) -> Result<Vec<String>> {
    let (model, files) = read_files(path)?;
    let identity = ArtifactIdentity { model_id: model.name().model_id.clone(), weights_id: model.name().weights_id.clone() };
    let reader = model.reader(&files, |_| true, identity, &model.name().hash)?;
    let mut hashes = vec![Sha256::new(); model.parts().len()];
    for (part, object) in model.objects() {
        hash_object(&mut hashes[*part], object, reader.payload_at(object)?.data, |_| Ok(()))?;
    }
    let mut damaged = Vec::new();
    for ((part, missing), hash) in model.parts().iter().zip(model.missing()).zip(hashes) {
        if let Some(missing) = missing {
            progress(&format!("{}: not checked, {missing}", part.name));
            continue;
        }
        let intact = hex(&hash.finalize()) == part.sha256;
        progress(&format!("{}: {} bytes, {}", part.name, part.bytes, if intact { "intact" } else { "DAMAGED" }));
        if !intact {
            damaged.push(part.name.clone());
        }
    }
    Ok(damaged)
}

/// Set `key` of the metadata of the model that the `.ignis` file at `path` is
/// one of to `value`, or take it away with `None`: in the header's own room,
/// so nothing of the model moves.
pub fn set_metadata(path: &Path, key: &str, value: Option<Value>) -> Result<()> {
    Reader::open(path)?;
    let first = places(path)?.swap_remove(0).path;
    let header = Header::read(&first)?;
    let mut index = header.index(&first)?;
    let metadata = index["metadata"].as_object_mut().ok_or_else(|| fail("the model's metadata is no object"))?;
    match value {
        Some(value) => metadata.insert(key.to_owned(), value),
        None => metadata.remove(key),
    };
    check_metadata(metadata, &file_name(&first))?;
    let file = OpenOptions::new().write(true).open(&first).map_err(|e| fail(format!("open {}: {e}", first.display())))?;
    write_header(file, &first, &header.card, &index.to_string(), header.payload)
}

/// Feed `object`'s description and its bytes into its part's hash, each chunk
/// of them to `each` too.
fn hash_object(hash: &mut Sha256, object: &Object, data: &[u8], mut each: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    let described = match object {
        Object::Tensor(t) => json!([t.name, t.format.name(), t.layout.name(), t.shape, t.bytes]),
        Object::Resource(r) => json!([r.name, r.encoding.name(), r.bytes]),
    };
    hash.update(described.to_string());
    for chunk in data.chunks(CHUNK_BYTES) {
        hash.update(chunk);
        each(chunk)?;
    }
    Ok(())
}

/// Files being written, deleted unless every one is finished.
struct Partial(Vec<PathBuf>);

impl Drop for Partial {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(crate) fn write(mut content: Content, out: &Path, layout: Layout, progress: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let longest = index(&content, &vec![(u64::MAX, usize::MAX); content.objects.len()]).len() as u64;
    let headers = [payload_after(PREFIX_BYTES + CARD_BYTES + longest + METADATA_ROOM_BYTES)?, payload_after(PREFIX_BYTES + CARD_BYTES)?];
    let header = |file: usize| headers[file.min(1)];
    let file_of = assign(&content, layout, header)?;
    let files = file_of.iter().max().map_or(0, |last| last + 1);
    let names = file_names(out, &content, layout, files, &file_of)?;

    let paths: Vec<PathBuf> = names.iter().map(|name| out.with_file_name(name)).collect();
    if let Some(path) = paths.iter().find(|path| path.exists()) {
        return Err(fail(format!("{} is there already", path.display())));
    }
    let mut partial = Partial(paths.iter().map(|path| path.with_file_name(format!("{}.partial", file_name(path)))).collect());
    let mut open = partial
        .0
        .iter()
        .enumerate()
        .map(|(file, path)| {
            let mut opened = File::create(path).map_err(|e| fail(format!("create {}: {e}", path.display())))?;
            opened.seek(SeekFrom::Start(header(file))).map_err(|e| fail(format!("write {}: {e}", path.display())))?;
            Ok(opened)
        })
        .collect::<Result<Vec<File>>>()?;

    // The objects, in the index's order, each file's one after the other.
    let mut cursors = vec![0u64; files];
    let mut placed = Vec::with_capacity(content.objects.len());
    let mut hashes = vec![Sha256::new(); content.parts.len()];
    let mut written = 0u64;
    let total: u64 = content.parts.iter().map(|part| part.bytes).sum();
    for ((part, object, data), &file) in content.objects.iter().zip(&file_of) {
        let offset = align_up(cursors[file], object.alignment(), "object offset")?;
        let to = &mut open[file];
        let mut put = |bytes: &[u8]| to.write_all(bytes).map_err(|e| fail(format!("write {}: {e}", names[file])));
        put(&vec![0u8; (offset - cursors[file]) as usize])?;
        hash_object(&mut hashes[*part], object, data, &mut put)?;
        cursors[file] = offset + object.bytes();
        placed.push((offset, file));
        if (written + object.bytes()) >> 30 != written >> 30 {
            progress(&format!("{} of {total} bytes written", written + object.bytes()));
        }
        written += object.bytes();
    }
    for (part, hash) in content.parts.iter_mut().zip(hashes) {
        let hash = hex(&hash.finalize());
        if !part.sha256.is_empty() && part.sha256 != hash {
            return Err(fail(format!("the {} part is damaged: its bytes are not the ones it was written with", part.name)));
        }
        part.sha256 = hash;
    }

    // Then what the files say of themselves.
    let model = content.added_to.clone().unwrap_or_else(|| ModelName::of(&content.identity, &content.parts));
    for part in &mut content.parts {
        part.model = model.clone();
    }
    let listed: Vec<(String, u64)> = names.iter().cloned().zip(cursors.iter().enumerate().map(|(file, end)| header(file) + end)).collect();
    for (file, opened) in open.into_iter().enumerate() {
        let card = Card { model: model.clone(), piece: file + 1, files: listed.clone() };
        let index = if file == 0 { index(&content, &placed) } else { String::new() };
        write_header(opened, &paths[file], &card, &index, header(file))?;
    }
    // The first file last: until it is there, the others are pieces of a
    // model that says which one is missing.
    for (from, to) in partial.0.iter().zip(&paths).rev() {
        std::fs::rename(from, to).map_err(|e| fail(format!("rename {}: {e}", from.display())))?;
    }
    partial.0.clear();
    Ok(paths[0].clone())
}

/// The file each object goes in.
fn assign(content: &Content, layout: Layout, header: impl Fn(usize) -> u64) -> Result<Vec<usize>> {
    let most = match layout {
        Layout::One => return Ok(vec![0; content.objects.len()]),
        Layout::Parts => {
            let mut next = 0;
            let files: Vec<usize> = (content.parts.iter().enumerate())
                .map(|(at, part)| if at == 0 || part.name == RECORD_PART { 0 } else { next += 1; next })
                .collect();
            return Ok(content.objects.iter().map(|(part, ..)| files[*part]).collect());
        }
        Layout::Pieces { bytes } => bytes,
    };
    let (mut file, mut end) = (0, header(0));
    let mut files = Vec::with_capacity(content.objects.len());
    for (_, object, _) in &content.objects {
        let mut after = align_up(end, object.alignment(), "object offset")? + object.bytes();
        if after > most {
            file += 1;
            after = header(file) + object.bytes();
            if after > most || files.is_empty() {
                return Err(fail(format!("a piece cannot be as small as {most} bytes: {} alone takes {}", object.name(), header(0) + object.bytes())));
            }
        }
        end = after;
        files.push(file);
    }
    Ok(files)
}

fn file_names(out: &Path, content: &Content, layout: Layout, files: usize, file_of: &[usize]) -> Result<Vec<String>> {
    let main = file_name(out);
    let stem = main.strip_suffix(".ignis").unwrap_or(&main);
    Ok(match layout {
        _ if files == 1 => vec![main],
        Layout::Pieces { .. } => (1..=files).map(|piece| format!("{stem}-{piece:05}-of-{files:05}.ignis")).collect(),
        _ => {
            let part = |file| content.objects.iter().zip(file_of).find(|(_, of)| **of == file).map_or("", |((part, ..), _)| &content.parts[*part].name);
            (0..files).map(|file| if file == 0 { main.clone() } else { format!("{stem}.{}.ignis", part(file)) }).collect()
        }
    })
}

/// The index of `content`, its objects at `placed`: each one's offset in its
/// file's objects, and which file.
fn index(content: &Content, placed: &[(u64, usize)]) -> String {
    let objects: Vec<Value> = content
        .objects
        .iter()
        .zip(placed)
        .map(|((part, object, _), &(offset, file))| {
            let mut entry = object_value(object);
            entry["offset"] = json!(offset);
            entry["file"] = json!(file.saturating_add(1));
            entry["part"] = json!(content.parts[*part].name);
            entry
        })
        .collect();
    let parts: Vec<Value> = content.parts.iter().map(Part::value).collect();
    let requires: Vec<&str> = content.added_to.iter().map(|_| ADDED_PARTS).collect();
    json!({"requires": requires, "metadata": content.metadata, "parts": parts, "objects": objects}).to_string()
}

/// Write a file's header, its first `payload` bytes, and flush the file.
fn write_header(mut file: File, path: &Path, card: &Card, index: &str, payload: u64) -> Result<()> {
    let card = card.to_json();
    let mut header = Vec::with_capacity(payload as usize);
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(card.len() as u32).to_le_bytes());
    header.extend_from_slice(&(index.len() as u64).to_le_bytes());
    header.extend_from_slice(&payload.to_le_bytes());
    header.extend_from_slice(card.as_bytes());
    header.extend_from_slice(index.as_bytes());
    if header.len() as u64 > payload {
        return Err(fail(format!("{} has no room for {} bytes of header", file_name(path), header.len())));
    }
    header.resize(payload as usize, 0);
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.write_all(&header))
        .and_then(|_| file.sync_all())
        .map_err(|e| fail(format!("write {}: {e}", path.display())))
}

fn tensor(name: &str, format: NumericFormat, shape: &[u64]) -> Object {
    let bytes = shape.iter().product::<u64>() * 8;
    Object::Tensor(TensorDescriptor { name: name.into(), shape: shape.to_vec(), format, layout: StorageLayout::ContiguousLeV1, offset: 0, bytes })
}

pub(crate) fn resource(name: &str, data: &[u8]) -> Object {
    Object::Resource(ResourceDescriptor { name: name.into(), encoding: ResourceEncoding::RawBytesV1, offset: 0, bytes: data.len() as u64 })
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| fail(format!("read {}: {e}", path.display())))
}

fn open_ninfer(path: &Path) -> Result<Reader> {
    let reader = Reader::open(path)?;
    match reader.model() {
        None => Ok(reader),
        Some(_) => Err(fail(format!("{} is a .ignis already", file_name(path)))),
    }
}

/// The sidecar beside a `.ninfer`, the graft's before the conversion's.
fn sidecar_of(path: &Path) -> Result<PathBuf> {
    let graft = path.with_file_name(format!("{}.graft.json", file_name(path)));
    [graft, sidecar_path(path)]
        .into_iter()
        .find(|sidecar| sidecar.exists())
        .ok_or_else(|| fail(format!("{} has no sidecar beside it: what it records goes into the .ignis", file_name(path))))
}

/// The experts' calibration traffic the sidecar `record` holds, as
/// `[layers, experts]` counts.
fn expert_counts(record: &[u8], sidecar: &Path) -> Result<Option<([u64; 2], Vec<u64>)>> {
    let record: Value = serde_json::from_slice(record).map_err(|e| fail(format!("{}: {e}", sidecar.display())))?;
    let Some(layers) = record.pointer("/expert_traffic/layers") else { return Ok(None) };
    let rows = layers.as_array().into_iter().flatten().map(|layer| {
        layer.get("counts").and_then(Value::as_array)?.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>()
    });
    let rows = rows.collect::<Option<Vec<_>>>().filter(|rows| rows.first().is_some_and(|first| !first.is_empty() && rows.iter().all(|row| row.len() == first.len())));
    let rows = rows.ok_or_else(|| fail(format!("{}: its expert_traffic is no table of counts", file_name(sidecar))))?;
    Ok(Some(([rows.len() as u64, rows[0].len() as u64], rows.concat())))
}

pub(crate) fn check_date(date: &str) -> Result<()> {
    let digits = |part: &str, len: usize| part.len() == len && part.bytes().all(|b| b.is_ascii_digit());
    match date.split('-').collect::<Vec<_>>()[..] {
        [year, month, day] if digits(year, 4) && digits(month, 2) && digits(day, 2) => Ok(()),
        _ => Err(fail(format!("{date} is no date: a part's is YYYY-MM-DD"))),
    }
}
