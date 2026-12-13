//! The `.ignis` container (GitHub #809, `docs/formats/ignis-file.md`): a
//! model's parts and what a load must know of them, behind one index, in one
//! file or in several.
//!
//! Every file starts with a prefix and a **card**: the model it belongs to,
//! which piece of it this is, and the name and size of each of its files. The
//! first file's index then lists the parts and every object. So any file of a
//! model leads to the others, and [`open`] holds them all to each other from
//! their headers and sizes alone, before a byte of a weight is read. A file
//! that holds only parts loaded on their own may be absent until one is asked
//! for. Such a part may also come later, in a file of **added parts** of its
//! own beside the model's (GitHub #818): it names the model it belongs to, and
//! is looked for under `<model>.<part>.ignis` when the model's index has no
//! such part.
//!
//! [`Reader::open`] comes here for a file with this module's magic, and what
//! it returns is the reader a `.ninfer` gives. [`pack`] writes, joins, splits
//! and checks the files; [`compare`] holds two models to each other object by
//! object.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::files::{MappedFiles, Place};
use crate::{
    align_up, check_place, checked_add, fail, parse_entry, require_unsigned, ArtifactIdentity, NumericFormat, Object,
    Reader, Result, PAYLOAD_ALIGNMENT,
};

pub mod compare;
pub mod pack;

pub(crate) const MAGIC: [u8; 8] = *b"IGNISMDL";

/// The version of the framing this ignis reads and writes.
pub(crate) const VERSION: u32 = 1;

/// The prefix: the magic, the version, the card's length, the index's length
/// and where the objects start.
pub(crate) const PREFIX_BYTES: u64 = 32;

/// The feature of a file of added parts: its parts belong to a model whose
/// index is in another file, which its card names.
pub(crate) const ADDED_PARTS: &str = "added-parts";

/// The features an index may require of its reader.
const FEATURES: [&str; 1] = [ADDED_PARTS];

/// The metadata every load needs: the memory, in GB, of the smallest card the
/// model is for.
const SMALLEST_CARD: &str = "smallest_card_gb";

/// The part that keeps what the model's conversion recorded, and the experts'
/// calibration traffic in it.
pub(crate) const RECORD_PART: &str = "record";
pub(crate) const EXPERT_TRAFFIC: &str = "record/expert_traffic";

/// Which model something belongs to: its identity, and the hash of the
/// weights of its own parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelName {
    pub model_id: String,
    pub weights_id: String,
    /// 64 lowercase hexadecimal digits.
    pub hash: String,
}

impl ModelName {
    /// `identity`'s model with `parts`: the hash is over its own parts, those
    /// loaded with it, so a new MTP head leaves it as it is.
    pub(crate) fn of(identity: &ArtifactIdentity, parts: &[Part]) -> Self {
        let own: Vec<_> = parts.iter().filter(|part| part.identity.is_none()).map(|part| (&part.name, &part.sha256)).collect();
        let text = json!(["ignis-model-v1", identity.model_id, identity.weights_id, own]).to_string();
        Self { model_id: identity.model_id.clone(), weights_id: identity.weights_id.clone(), hash: hex(&Sha256::digest(text)) }
    }

    fn read(value: &Value, of: &str) -> Result<Self> {
        let value = member(value, "model", of)?;
        let of = format!("{of}'s model");
        let name = Self {
            model_id: text(value, "model_id", &of)?,
            weights_id: text(value, "weights_id", &of)?,
            hash: text(value, "hash", &of)?,
        };
        unhex(&name.hash)?;
        Ok(name)
    }

    fn value(&self) -> Value {
        json!({"model_id": self.model_id, "weights_id": self.weights_id, "hash": self.hash})
    }
}

impl std::fmt::Display for ModelName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{} ({})", self.model_id, self.weights_id, self.hash.get(..12).unwrap_or(&self.hash))
    }
}

/// What a file says of itself: the same in every file of a model, but for
/// `piece`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Card {
    pub model: ModelName,
    /// Which of `files` this one is, from 1.
    pub piece: usize,
    /// Every file of the model, by its plain name, with its size.
    pub files: Vec<(String, u64)>,
}

impl Card {
    fn read(text_of: &str, path: &Path) -> Result<Self> {
        let of = file_name(path);
        let value: Value = serde_json::from_str(text_of).map_err(|e| fail(format!("{of}: its card: {e}")))?;
        let files = list(&value, "files", &of)?
            .iter()
            .map(|file| {
                let name = text(file, "name", &of)?;
                let plain = !name.contains(['/', '\\', ':']) && name != "." && name != "..";
                match plain {
                    true => Ok((name, number(file, "bytes", &of)?)),
                    false => Err(fail(format!("{of} names a file that is not beside it: {name}"))),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let piece = number(&value, "piece", &of)? as usize;
        if piece == 0 || piece > files.len() {
            return Err(fail(format!("{of} says it is piece {piece} of {}", files.len())));
        }
        Ok(Self { model: ModelName::read(&value, &of)?, piece, files })
    }

    pub fn to_json(&self) -> String {
        let files: Vec<Value> = self.files.iter().map(|(name, bytes)| json!({"name": name, "bytes": bytes})).collect();
        json!({"model": self.model.value(), "piece": self.piece, "files": files}).to_string()
    }
}

/// A file's header, up to its index.
#[derive(Debug, Clone)]
pub(crate) struct Header {
    pub card: Card,
    pub card_bytes: u64,
    pub index_bytes: u64,
    /// Where the file's objects start.
    pub payload: u64,
}

impl Header {
    pub fn read(path: &Path) -> Result<Self> {
        let of = file_name(path);
        let io = |e: std::io::Error| fail(format!("read {}: {e}", path.display()));
        let mut file = File::open(path).map_err(io)?;
        let bytes = file.metadata().map_err(io)?.len();
        let mut prefix = [0u8; PREFIX_BYTES as usize];
        file.read_exact(&mut prefix).map_err(io)?;
        if prefix[..8] != MAGIC {
            return Err(fail(format!("{of} is not a .ignis file")));
        }
        let version = u32::from_le_bytes(prefix[8..12].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(fail(format!("{of} has version {version} of the .ignis format; this ignis reads version {VERSION}")));
        }
        let word = |at: usize| u64::from_le_bytes(prefix[at..at + 8].try_into().expect("8 bytes"));
        let card_bytes = u64::from(u32::from_le_bytes(prefix[12..16].try_into().expect("4 bytes")));
        let (index_bytes, payload) = (word(16), word(24));
        let header = checked_add(checked_add(PREFIX_BYTES, card_bytes, "card")?, index_bytes, "index")?;
        if header > payload || payload > bytes || !payload.is_multiple_of(PAYLOAD_ALIGNMENT) {
            return Err(fail(format!("{of} ends inside its header, or its header is damaged")));
        }
        let mut card = vec![0u8; card_bytes as usize];
        file.read_exact(&mut card).map_err(io)?;
        let card = Card::read(std::str::from_utf8(&card).map_err(|_| fail(format!("{of}: its card is not text")))?, path)?;
        Ok(Self { card, card_bytes, index_bytes, payload })
    }

    /// The index after the card: the first file's alone.
    pub fn index(&self, path: &Path) -> Result<Value> {
        let io = |e: std::io::Error| fail(format!("read {}: {e}", path.display()));
        let mut file = File::open(path).map_err(io)?;
        std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(PREFIX_BYTES + self.card_bytes)).map_err(io)?;
        let mut index = Vec::new();
        file.take(self.index_bytes).read_to_end(&mut index).map_err(io)?;
        serde_json::from_slice(&index).map_err(|e| fail(format!("{}: its index: {e}", file_name(path))))
    }

    /// Every file of the model, this one at `path` and the rest beside it.
    fn places(&self, path: &Path) -> Result<Vec<Place>> {
        Place::in_order(self.card.files.iter().enumerate().map(|(at, (name, bytes))| {
            (if at + 1 == self.card.piece { path.to_path_buf() } else { path.with_file_name(name) }, *bytes)
        }))
    }
}

/// Whether the file at `path` is a `.ignis`, by its magic; a file that cannot
/// be read is not.
pub fn is_ignis(path: &Path) -> bool {
    let mut magic = [0u8; 8];
    File::open(path).and_then(|mut file| file.read_exact(&mut magic)).is_ok() && magic == MAGIC
}

/// The files of the `.ignis` model that the file at `path` is one of.
pub(crate) fn places(path: &Path) -> Result<Vec<Place>> {
    Header::read(path)?.places(path)
}

/// The first file of the model that `path` is one of, which names it: `path`
/// itself for a `.ninfer`, for what cannot be read, and when the first file is
/// not there, which opening `path` refuses by name.
pub fn first_file(path: &Path) -> PathBuf {
    match is_ignis(path).then(|| places(path)) {
        Some(Ok(places)) if places[0].path.exists() => places[0].path.clone(),
        _ => path.to_path_buf(),
    }
}

/// One part of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    /// Which version of the part this is, from 1.
    pub version: u64,
    /// The day the version is from, `YYYY-MM-DD`.
    pub date: String,
    /// The model the part belongs to.
    pub model: ModelName,
    /// The identity of a part that is loaded on its own, when it is asked for;
    /// `None` for a part that is the model's own, always loaded with it.
    pub identity: Option<ArtifactIdentity>,
    /// The bytes its objects take.
    pub bytes: u64,
    /// The SHA-256 of its objects, in the index's order.
    pub sha256: String,
}

impl Part {
    /// Whether every load reads the part: the model's own, and the record.
    fn always_needed(&self) -> bool {
        self.identity.is_none() || self.name == RECORD_PART
    }

    fn read(value: &Value, file: &str) -> Result<Self> {
        let name = text(value, "name", &format!("{file}: a part"))?;
        let of = format!("the {name} part");
        let identity = match value.get("identity") {
            None => None,
            Some(identity) => Some(ArtifactIdentity {
                model_id: text(identity, "model_id", &of)?,
                weights_id: text(identity, "weights_id", &of)?,
            }),
        };
        let part = Self {
            version: number(value, "version", &of)?,
            date: text(value, "date", &of)?,
            model: ModelName::read(value, &of)?,
            identity,
            bytes: number(value, "bytes", &of)?,
            sha256: text(value, "sha256", &of)?,
            name,
        };
        unhex(&part.sha256)?;
        Ok(part)
    }

    pub(crate) fn value(&self) -> Value {
        let mut value = json!({
            "name": self.name, "version": self.version, "date": self.date, "model": self.model.value(),
            "bytes": self.bytes, "sha256": self.sha256,
        });
        if let Some(identity) = &self.identity {
            value["identity"] = json!({"model_id": identity.model_id, "weights_id": identity.weights_id});
        }
        value
    }
}

/// A `.ignis` model's index.
#[derive(Debug)]
pub struct Model {
    name: ModelName,
    metadata: Map<String, Value>,
    parts: Vec<Part>,
    /// For each part, which of its files is missing, if one is.
    missing: Vec<Option<String>>,
    /// Every object whose file is there, its offset from the first file's
    /// payload, with its part.
    objects: Vec<(usize, Object)>,
    /// Where the first file's payload starts.
    payload: u64,
    /// Whether the file holds added parts, not a model.
    added: bool,
    /// The first file, and its name in the card: an added part is looked for
    /// beside it, under that name's.
    first: PathBuf,
    first_name: String,
}

impl Model {
    /// Read the index `value` of the model whose first file's header is
    /// `first`, and every file's, in order, is in `headers`: of a missing one,
    /// what says so.
    fn read(value: &Value, first: &Header, headers: &[std::result::Result<Header, String>], places: &[Place]) -> Result<Self> {
        let of = file_name(&places[0].path);
        let requires = list(value, "requires", &of)?;
        for feature in requires {
            if !FEATURES.iter().any(|known| feature == known) {
                return Err(fail(format!("{of} needs {feature}, a feature this ignis does not have")));
            }
        }
        let added = requires.iter().any(|feature| feature == ADDED_PARTS);
        let metadata = member(value, "metadata", &of)?.as_object().cloned().unwrap_or_default();
        if !added {
            check_metadata(&metadata, &of)?;
        }

        let name = first.card.model.clone();
        let parts: Vec<Part> =
            list(value, "parts", &of)?.iter().map(|part| Part::read(part, &of)).collect::<Result<_>>()?;
        for (at, part) in parts.iter().enumerate() {
            if parts[..at].iter().any(|other| other.name == part.name) {
                return Err(fail(format!("{of} has two parts named {}", part.name)));
            }
            if part.model != name {
                return Err(fail(format!("the {} part belongs to another model: {}, not {name}", part.name, part.model)));
            }
            if added && part.identity.is_none() {
                return Err(fail(format!("{of} adds the {} part, which is the model's own: an added part is one loaded on its own", part.name)));
            }
        }
        // The hash of an added file's model is over parts it does not hold:
        // the model's file holds it to them.
        let identity = ArtifactIdentity { model_id: name.model_id.clone(), weights_id: name.weights_id.clone() };
        if !added && ModelName::of(&identity, &parts) != name {
            return Err(fail(format!("{of}: the model's hash is not its parts'")));
        }

        let mut objects = Vec::new();
        let mut held = vec![0u64; parts.len()];
        let mut missing: Vec<Option<String>> = vec![None; parts.len()];
        let mut cursors = vec![0u64; headers.len()];
        for entry in list(value, "objects", &of)? {
            let mut object = parse_entry(entry, require_present)?;
            let label = format!("object {}", object.name());
            let part = text(entry, "part", &label)?;
            let part = parts.iter().position(|p| p.name == part).ok_or_else(|| fail(format!("{label} is of no part: {part}")))?;
            let file = (number(entry, "file", &label)? as usize)
                .checked_sub(1)
                .filter(|&file| file < headers.len())
                .ok_or_else(|| fail(format!("{label} is in no file of the model")))?;
            held[part] = checked_add(held[part], object.bytes(), "part bytes")?;
            match &headers[file] {
                Ok(header) => {
                    cursors[file] = check_place(&object, cursors[file], places[file].bytes - header.payload)?;
                    object.move_by(places[file].base + header.payload - first.payload);
                    objects.push((part, object));
                }
                Err(_) if missing[part].is_some() => {}
                Err(file) if parts[part].always_needed() => return Err(fail(file)),
                Err(file) => missing[part] = Some(file.clone()),
            }
        }
        for (part, held) in parts.iter().zip(held) {
            if held != part.bytes {
                return Err(fail(format!("the {} part is incomplete: the index places {held} of its {} bytes", part.name, part.bytes)));
            }
        }
        let (first_path, first_name) = (places[0].path.clone(), first.card.files[0].0.clone());
        Ok(Self { name, metadata, parts, missing, objects, payload: first.payload, added, first: first_path, first_name })
    }

    pub fn name(&self) -> &ModelName {
        &self.name
    }

    /// The parts the index lists.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// What the index says of the model beside its parts: what every load
    /// needs is in it, and it may carry anything else.
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }

    /// The memory, in GB, of the smallest card the model is for.
    pub fn smallest_card_gb(&self) -> u64 {
        self.metadata.get(SMALLEST_CARD).and_then(Value::as_u64).expect("checked when the index was read")
    }

    /// For each of [`Model::parts`], which of its files is missing, if one is.
    pub(crate) fn missing(&self) -> &[Option<String>] {
        &self.missing
    }

    /// Every object whose file is there with its part, in the index's order.
    pub(crate) fn objects(&self) -> &[(usize, Object)] {
        &self.objects
    }

    /// The reader of the parts `of` names: the model's own, or one loaded on
    /// its own.
    fn reader(self: &Arc<Self>, files: &Arc<MappedFiles>, of: impl Fn(&Part) -> bool, identity: ArtifactIdentity, hash: &str) -> Result<Reader> {
        let objects: Vec<Object> =
            self.objects.iter().filter(|(part, _)| of(&self.parts[*part])).map(|(_, object)| object.clone()).collect();
        let mut index = HashMap::with_capacity(objects.len());
        for (at, object) in objects.iter().enumerate() {
            if index.insert(object.name().to_owned(), at).is_some() {
                return Err(fail(format!("duplicate object name: {}", object.name())));
            }
        }
        Ok(Reader {
            files: Arc::clone(files),
            identity,
            objects,
            index,
            payload_start: self.payload,
            model: Some(Arc::clone(self)),
            recorded_hash: Some(unhex(hash)?),
        })
    }

    /// [`Reader::part`]: from the model's own files, or else from the file
    /// of added parts beside them that is named for it.
    pub(crate) fn part(self: &Arc<Self>, name: &str, files: &Arc<MappedFiles>) -> Result<Reader> {
        let part = self.parts.iter().zip(&self.missing).find(|(part, _)| part.name == name);
        match part.and_then(|(part, missing)| Some((part, missing, part.identity.clone()?))) {
            Some((_, Some(file), _)) => Err(fail(format!("the {name} part is not all there: {file}"))),
            Some((part, None, identity)) => self.reader(files, |other| other.name == name, identity, &part.sha256),
            None if self.added || part.is_some() => {
                Err(fail(format!("{} holds no {name} part loaded on its own: {}", self.first_name, self.name)))
            }
            None => self.added_part(name),
        }
    }

    /// Where the part `name` is looked for when the model's index has none:
    /// beside its first file, under the model's own name for that file.
    pub(crate) fn added_path(&self, name: &str) -> PathBuf {
        let stem = self.first_name.strip_suffix(".ignis").unwrap_or(&self.first_name);
        self.first.with_file_name(format!("{stem}.{name}.ignis"))
    }

    /// The part `name` from the file of added parts beside the model,
    /// refused by that file's name when it is not there, when it is not a
    /// file of added parts or is another model's, or holds no such part.
    fn added_part(&self, name: &str) -> Result<Reader> {
        let path = self.added_path(name);
        let label = file_name(&path);
        if !path.exists() {
            return Err(fail(format!("the model's file has no {name} part, and {label} is not beside it: {}", self.name)));
        }
        let (added, files) = read(&path).map_err(|e| fail(format!("{label}: {e}")))?;
        if !added.added {
            return Err(fail(format!("{label} is not a file of parts added to a model")));
        }
        if added.name != self.name {
            return Err(fail(format!("{label} belongs to another model: {}, not {}", added.name, self.name)));
        }
        added.part(name, &files)
    }

    /// Whether the file holds parts added to a model, not a model.
    pub(crate) fn is_added(&self) -> bool {
        self.added
    }
}

/// Open the model the `.ignis` file at `path` is one of, whichever it is: the
/// files are held to each other from their headers and sizes, and the reader
/// is of the model's own parts ([`Reader::part`] gives the others). A file of
/// added parts is refused by its name: it is no model.
pub fn open(path: &Path) -> Result<Reader> {
    let (model, files) = read(path)?;
    if model.added {
        return Err(fail(format!(
            "{} holds parts added to the model {}, and is not the model: load the model's own file, beside which it is found",
            file_name(path),
            model.name
        )));
    }
    let identity = ArtifactIdentity { model_id: model.name.model_id.clone(), weights_id: model.name.weights_id.clone() };
    model.reader(&files, |part| part.identity.is_none(), identity, &model.name.hash)
}

/// The index of the files that the `.ignis` file at `path` is one of, a
/// model's or added parts', and those files mapped: held to each other from
/// their headers and sizes.
pub(crate) fn read(path: &Path) -> Result<(Arc<Model>, Arc<MappedFiles>)> {
    let given = Header::read(path)?;
    let places = given.places(path)?;
    let mut headers = Vec::with_capacity(places.len());
    for (at, place) in places.iter().enumerate() {
        let (piece, pieces) = (at + 1, places.len());
        let name = file_name(&place.path);
        let label = if pieces == 1 { name.clone() } else { format!("{name} (piece {piece} of {pieces})") };
        let bytes = match std::fs::metadata(&place.path) {
            Ok(metadata) => metadata.len(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                headers.push(Err(format!("{label} is missing: it is not beside {}", path.display())));
                continue;
            }
            Err(e) => return Err(fail(format!("read {}: {e}", place.path.display()))),
        };
        let incomplete = || fail(format!("{label} is incomplete: {bytes} of its {} bytes", place.bytes));
        let header = match Header::read(&place.path) {
            Ok(header) => header,
            Err(_) if bytes < place.bytes => return Err(incomplete()),
            Err(error) => return Err(error),
        };
        if header.card.model != given.card.model {
            return Err(fail(format!("{label} belongs to another model: {}, not {}", header.card.model, given.card.model)));
        }
        if header.card.piece != piece || header.card.files != given.card.files {
            return Err(fail(format!(
                "{label} is not that piece of the model: it says it is piece {} of {}",
                header.card.piece,
                header.card.files.len()
            )));
        }
        if bytes != place.bytes {
            return Err(incomplete());
        }
        headers.push(Ok(header));
    }
    let first = headers[0].as_ref().map_err(fail)?;
    let index = first.index(&places[0].path)?;
    let model = Arc::new(Model::read(&index, first, &headers, &places)?);
    let files = Arc::new(MappedFiles::open(Place::present(places))?);
    Ok((model, files))
}

/// What the experts of `main`'s model were used for in its calibration, as
/// `[layers, experts]` counts: `None` when its file records none.
pub fn expert_traffic(main: &Reader) -> Result<Option<([u64; 2], Vec<u64>)>> {
    let recorded = main.model().is_some_and(|model| model.parts.iter().any(|part| part.name == RECORD_PART));
    if !recorded {
        return Ok(None);
    }
    let record = main.part(RECORD_PART)?;
    let shape = match record.find(EXPERT_TRAFFIC) {
        None => return Ok(None),
        Some(Object::Tensor(t)) if t.format == NumericFormat::I64 && t.shape.len() == 2 => [t.shape[0], t.shape[1]],
        Some(_) => return Err(fail(format!("{EXPERT_TRAFFIC} is no table of counts"))),
    };
    let counts = record.payload(EXPERT_TRAFFIC)?.data.chunks_exact(8);
    Ok(Some((shape, counts.map(|count| u64::from_le_bytes(count.try_into().expect("8 bytes"))).collect())))
}

/// The metadata a load needs, refused by name when it is missing.
pub(crate) fn check_metadata(metadata: &Map<String, Value>, of: &str) -> Result<()> {
    match metadata.get(SMALLEST_CARD) {
        Some(value) => require_unsigned(value, SMALLEST_CARD, true).map(drop),
        None => Err(fail(format!("{of} states no {SMALLEST_CARD}, which a load needs"))),
    }
}

/// Every one of `members` is there: an entry may carry others.
fn require_present(value: &Value, members: &[&str], label: &str) -> Result<()> {
    match members.iter().find(|member| value.get(**member).is_none()) {
        Some(missing) => Err(fail(format!("{label} states no {missing}"))),
        None => Ok(()),
    }
}

fn member<'a>(value: &'a Value, key: &str, of: &str) -> Result<&'a Value> {
    value.get(key).ok_or_else(|| fail(format!("{of} states no {key}")))
}

fn list<'a>(value: &'a Value, key: &str, of: &str) -> Result<&'a Vec<Value>> {
    member(value, key, of)?.as_array().ok_or_else(|| fail(format!("{of}: its {key} is no list")))
}

fn text(value: &Value, key: &str, of: &str) -> Result<String> {
    let value = member(value, key, of)?;
    value.as_str().filter(|text| !text.is_empty()).map(str::to_owned).ok_or_else(|| fail(format!("{of}: its {key} is no text")))
}

fn number(value: &Value, key: &str, of: &str) -> Result<u64> {
    member(value, key, of)?.as_u64().ok_or_else(|| fail(format!("{of}: its {key} is no whole number")))
}

pub(crate) fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &str) -> Result<[u8; 32]> {
    let mut bytes = [0u8; 32];
    let digits = text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit());
    for (at, byte) in bytes.iter_mut().enumerate().filter(|_| digits) {
        *byte = u8::from_str_radix(&text[2 * at..2 * at + 2], 16).expect("hexadecimal digits");
    }
    digits.then_some(bytes).ok_or_else(|| fail(format!("{text} is no SHA-256")))
}

/// Where a header holding `bytes` ends, and the objects start.
pub(crate) fn payload_after(bytes: u64) -> Result<u64> {
    align_up(bytes, PAYLOAD_ALIGNMENT, "payload offset")
}
