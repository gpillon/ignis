//! The catalog (ADR 0047, spec
//! of GitHub #313): every model
//! the server knows how to fetch, each pinned file by file.
//!
//! Two layers, with two trust standings. The **built-in catalog**
//! (`catalog.yaml`, compiled in with `include_str!`) holds the owner's
//! releases, and its pins are the trust anchor ADR 0033 made them. The
//! **operator catalog** is the file `download.catalog` names, in the same
//! format: the operator's own word about the operator's own files, never a
//! built-in entry's — an operator id equal to a built-in one is refused, so
//! no editable file can silently re-pin an official id.
//!
//! Both are read by [`parse`], which refuses a catalog whole: every refusal
//! names the file, the entry and the key, so the operator knows which line
//! to fix, and nothing downstream ever sees an entry that could write outside
//! its destination directory or fetch a file it cannot verify.
//!
//! An entry may state the smallest **card class** it loads on (every built-in
//! text and image model does) and the oldest **GPU generation** (ADR 0079),
//! and may list **aliases**: its family's default id, or another entry's
//! served id of its family, which it answers to on a card that cannot load
//! that id's own entry (ADR 0064, spec 27b-16gb/04 §6). It may state
//! its **model family**, and must where an alias involves it and neither its
//! id nor its aliases name one: the header stays the authority, checked where
//! an alias resolves. [`Catalog::answering`] is the one card-aware step a
//! requested id goes through — at start, for a switch, a request, a download
//! and `GET /v1/models` — so a model the card cannot load is refused before
//! anything is torn down or fetched. `GET /v1/models` lists an entry above
//! the card as unavailable with its reason, which names the entry that
//! answers to its id here when one does ([`Catalog::unavailable`]).
//!
//! The rules of that step and of the aliases it reads (ADR 0064). An entry
//! that states no class is never refused by class, and the VRAM plan's
//! refusal still guards it, so a catalog written before card classes still
//! starts; a number that is no card class refuses the catalog. An id stands
//! when its own entry fits the card; else the entry of its family that lists
//! it as an alias and fits answers to it, the one of the largest card class
//! where several do, never the catalog's order; else it is refused, naming
//! what the entry needs and the card. An alias is matched exactly, as a
//! request's `model` is; it resolves only within one model family, and only
//! to an entry the card can load. The catalog is refused whole for an alias
//! that is its entry's own id, that is neither a family's own id nor another
//! entry's served id, that is of another family than its entry, or that
//! entries of one card class claim within a layer with no class default or
//! two; an operator entry claims none a built-in entry claims, whatever its
//! class (`claimed_once`).
//!
//! A **variant's name** (GitHub #962: `qwen4-35b-a3b-abliterated`) is the one
//! other alias: an id no entry has and no family's own, which the entries of
//! one family's variant share. It is answered as a family's name is, by the
//! entry of the largest class that fits the card and, within it, the class
//! default. Every entry listing it states `default: true`, so that a misspelt
//! alias is still refused, and they are of one family.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use ignis_core::compute::{ModelFamily, ModelKind};
use serde_json::{Map, Value};

use crate::config::arch::GpuGeneration;
use crate::config::file::{Files, Format};
use crate::config::profile::{CardClass, CardReading};

/// The built-in catalog's text, as shipped.
const BUILT_IN_TEXT: &str = include_str!("catalog.yaml");

/// The built-in catalog, parsed once. A binary whose own catalog does not
/// parse is a build that must not ship: the test below parses it on every
/// `cargo test`.
pub static BUILT_IN_CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    let document = Format::Yaml.read(BUILT_IN_TEXT).expect("the built-in catalog is YAML");
    let entries = parse(&document, "built into this binary", CatalogLayer::BuiltIn).expect("the built-in catalog is valid");
    aliases_within_families(&entries).expect("the built-in catalog's aliases stay within their families");
    Catalog { entries }
});

/// The keys an entry takes; every one but `kind`, `card_class`,
/// `generation`, `family`, `aliases`, `default` and `license` is required (`license` is
/// required of a built-in entry, ADR 0078).
const ENTRY_KEYS: [&str; 12] = ["id", "repo", "revision", "artifact", "kind", "card_class", "generation", "family", "aliases", "default", "license", "files"];

/// The name an entry's audio encoder carries beside its decoder (`kind:
/// speech`): the speech adapter finds the encoder by this prefix.
pub const SPEECH_ENCODER_PREFIX: &str = "mmproj-";

/// Whether a file name is a speech entry's audio encoder: the `mmproj-` prefix
/// and a `.gguf` extension. The catalog and the adapter share this rule.
pub fn is_speech_encoder(name: &str) -> bool {
    name.starts_with(SPEECH_ENCODER_PREFIX) && name.ends_with(".gguf")
}

/// The keys one of an entry's files takes.
const FILE_KEYS: [&str; 3] = ["name", "bytes", "sha256"];

/// Which catalog an entry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogLayer {
    /// Compiled into the binary: the owner's releases.
    BuiltIn,
    /// The file `download.catalog` names.
    Operator,
}

impl CatalogLayer {
    /// `built-in` or `operator`, as `model list` shows it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BuiltIn => "built-in",
            Self::Operator => "operator",
        }
    }
}

/// One file an entry needs: the artifact, a sidecar, a companion container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogFile {
    /// Its name in the repo and on disk — a plain name, never a path, so the
    /// destination stays flat and nothing lands outside it.
    pub name: String,
    /// Its exact size.
    pub bytes: u64,
    /// Its SHA-256, lowercase hex.
    pub sha256: String,
}

/// The license an entry's weights are published under (`license`, ADR 0078).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct License {
    /// The license's identifier as Hugging Face cards name it (`apache-2.0`,
    /// `qwen-community-1.0`, `openmdw-1.1`...).
    pub id: String,
    /// A link to its text: the license file in the entry's repo at the
    /// pinned revision when the repo holds one, else the canonical text.
    pub url: String,
}

/// One published model (`GLOSSARY.md`, **Catalog entry**): its served id,
/// where it is published, and every file it needs with its byte count and
/// digest pinned.
///
/// The pins are never read from the repo: the published `.sha256` sits in
/// the same trust domain as the artifact it describes, so it can attest
/// nothing about it (ADR 0033).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogEntry {
    /// The served id: what `--model-id` names and `GET /v1/models` reports.
    pub id: String,
    /// The repo, `<owner>/<name>`.
    pub repo: String,
    /// The commit, tag or branch the pins are of. The built-in entries name
    /// a commit, so a republish never breaks a binary already shipped.
    pub revision: String,
    /// The file the server loads, one of [`CatalogEntry::files`].
    pub artifact: String,
    /// What the entry is, when the catalog says it: `Some(ModelKind::Speech)`
    /// for a speech model (`kind: speech`; ADR 0067), never switched to,
    /// whose files are GGUFs with no sidecar; `Some(ModelKind::Diarizer)`
    /// for the diarizer (`kind: diarizer`; ADR 0069), one GGUF, also never
    /// switched to. `None` for the rest: a text or image model, told apart
    /// by its artifact's header.
    pub kind: Option<ModelKind>,
    /// The smallest card class it loads on (`card_class`, in GB; ADR 0064),
    /// when it states one. Optional in both layers, by one rule: an
    /// entry that states none is never refused by class, and the VRAM plan's
    /// refusal still guards it — so an operator catalog written before card
    /// classes still starts. Every built-in text and image model states one.
    pub card_class: Option<CardClass>,
    /// The oldest GPU generation it loads on (`generation`, ADR 0079), when it
    /// states one. Optional in both layers: an entry that states none loads
    /// on every generation the build runs on, the route checks of GitHub #456
    /// still guarding a load with no route on the card.
    pub generation: Option<GpuGeneration>,
    /// The model family it states (`family`, ADR 0064), by the family's own
    /// id, when it states one: required where an alias involves the entry
    /// and neither its id nor its aliases is a family's own id, and agreeing
    /// with them where they are. [`CatalogEntry::family()`] is the family the
    /// catalog tells, whichever says it.
    pub family: Option<ModelFamily>,
    /// The ids it also answers to (`aliases`, ADR 0064): its family's
    /// default id, or another entry's served id of its family, so
    /// that on a card class below that id's own entry a request naming it is
    /// served by this one. Usually none.
    pub aliases: Vec<String>,
    /// Whether it is the default of its card class for the ids it answers to
    /// (`default: true`, spec #842): where several entries of one class answer
    /// to one id, as the trellis and the NVFP4 files of Qwen4-35B-A3B answer to
    /// the family's name, the one declared the default serves it. Needs
    /// aliases; at most one entry of a class declares it for an id.
    pub default: bool,
    /// The license its weights are published under (`license`, ADR 0078),
    /// when it states one: required of a built-in entry, optional of an
    /// operator's, so a catalog written before it still loads.
    pub license: Option<License>,
    /// Every file, as the catalog lists them.
    pub files: Vec<CatalogFile>,
    /// Which catalog it came from.
    pub layer: CatalogLayer,
}

impl CatalogEntry {
    /// Whether the entry is a speech model (`kind: speech`).
    pub fn is_speech(&self) -> bool {
        self.kind == Some(ModelKind::Speech)
    }

    /// Whether the entry is a diarizer (`kind: diarizer`, spec speech/08).
    pub fn is_diarizer(&self) -> bool {
        self.kind == Some(ModelKind::Diarizer)
    }

    /// The model family the entry is of, as far as the catalog tells it
    /// (ADR 0064): the one it states, else the family whose own id it is, or
    /// whose own id it answers to as an alias — the catalog refuses an entry
    /// where these disagree. `None` for any other: no alias involves it, and
    /// the family stays the artifact's header's (ADR 0047).
    pub fn family(&self) -> Option<ModelFamily> {
        self.family
            .or_else(|| ModelFamily::of_model_id(&self.id))
            .or_else(|| self.aliases.iter().find_map(|alias| ModelFamily::of_model_id(alias)))
    }

    /// The model kind the catalog tells of the entry (GitHub #448): the
    /// `kind` it states (a speech model, the diarizer), else its family's
    /// ([`CatalogEntry::family()`]); `None` when it tells neither, which only
    /// the artifact's header can then say.
    pub fn model_kind(&self) -> Option<ModelKind> {
        self.kind.or_else(|| self.family().map(ModelFamily::kind))
    }

    /// Where the artifact lives under `dir` (flat: every file of an entry
    /// sits beside the others under the name the repo publishes it under).
    pub fn artifact_path(&self, dir: &Path) -> PathBuf {
        dir.join(&self.artifact)
    }

    /// The file among [`CatalogEntry::files`] that is the artifact's
    /// sidecar, as the loader looks for it; `None` for an entry that lists
    /// none (a speech model, the diarizer, a `.ignis` model).
    pub fn sidecar(&self) -> Option<&CatalogFile> {
        sidecar_of(&self.artifact, &self.files)
    }

    /// Every file's bytes together: what a fetch of the whole entry spends.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    /// [`CatalogEntry::total_bytes`] in GiB — for the question and the
    /// listing, never for a decision.
    pub fn gib(&self) -> f64 {
        (self.total_bytes() as f64) / (1024.0 * 1024.0 * 1024.0)
    }

    /// The files in the order they are fetched: ascending byte count, so a
    /// repo that cannot serve its small files fails in a second instead of
    /// after the large one.
    pub fn files_by_size(&self) -> Vec<&CatalogFile> {
        let mut files: Vec<&CatalogFile> = self.files.iter().collect();
        files.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.name.cmp(&b.name)));
        files
    }

    /// The rule (ADR 0064, ADR 0079), the one place it is written: why
    /// the entry does not load on `card` — its class above the card's, its
    /// generation newer than the card's, or both. `None` when it fits both:
    /// an axis the entry states nothing on, or the card has nothing known of
    /// (a total of no class, a capability of no generation), refuses nothing.
    pub fn refusal_on(&self, card: &CardReading) -> Option<CardRefusal> {
        let class = self.card_class.zip(card.class()).filter(|(needs, class)| needs > class).map(|(needs, class)| ClassGap { needs, card: class });
        let generation = self.generation.zip(card.generation()).filter(|(needs, generation)| needs > generation).map(|(needs, generation)| GenerationGap { needs, card: generation });
        (class.is_some() || generation.is_some()).then(|| CardRefusal { model: self.id.clone(), card: card.clone(), class, generation, other_family: None })
    }
}

/// The models a server knows how to fetch: the built-in entries, then the
/// operator's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    entries: Vec<CatalogEntry>,
}

impl Catalog {
    /// The built-in catalog alone.
    pub fn built_in() -> &'static Catalog {
        &BUILT_IN_CATALOG
    }

    /// A catalog of exactly `entries`: for a server built in process, which
    /// reads no catalog file (the speech slot's tests, whose models are
    /// fixtures).
    pub fn from_entries(entries: Vec<CatalogEntry>) -> Catalog {
        Catalog { entries }
    }

    /// Every entry, the built-in ones first.
    pub fn entries(&self) -> &[CatalogEntry] {
        &self.entries
    }

    /// The entry for `id`, matched case-insensitively: a served id is a
    /// name, not a checksum.
    pub fn entry(&self, id: &str) -> Option<&CatalogEntry> {
        self.entries.iter().find(|entry| entry.id.eq_ignore_ascii_case(id.trim()))
    }

    /// Every entry's id, in order — what an unknown id is answered with.
    pub fn ids(&self) -> Vec<&str> {
        self.entries.iter().map(|entry| entry.id.as_str()).collect()
    }

    /// The entry `id` itself does not load on `card` (ADR 0064, ADR
    /// 0079): its refusal ([`CatalogEntry::refusal_on`]), naming what the entry
    /// needs and the card. `None` when it fits, no card was read (`None`: a
    /// build with no CUDA, NVML unread by a `model` verb, the CPU tests), or
    /// no entry has the id: an operator's own model is not the catalog's to
    /// judge. A card the catalog knows nothing of on an axis (a total of no
    /// class, a capability of no generation) refuses nothing on it; the VRAM
    /// plan's refusal and the route checks still guard.
    ///
    /// Ids are matched exactly, as a request's `model`, the switch's known
    /// models and the engine match them — not case-insensitively as
    /// [`Catalog::entry`] does for the `model` command line, whose callers
    /// take the entry's own id first.
    pub fn refusal_on(&self, id: &str, card: Option<&CardReading>) -> Option<CardRefusal> {
        let card = card?;
        let Some(entry) = self.entries.iter().find(|entry| entry.id == id) else {
            return self.family_refusal(id, card);
        };
        entry.refusal_on(card)
    }

    /// The entries that answer to `id` as a family's name, an id no entry has
    /// (`qwen4-35b-a3b`, spec #842), or as a variant's
    /// (`qwen4-35b-a3b-abliterated`, GitHub #962): each lists it among its
    /// aliases.
    fn answering_family_name<'a, 'b>(&'a self, id: &'b str) -> impl Iterator<Item = &'a CatalogEntry> + use<'a, 'b> {
        let named = self.entries.iter().all(|entry| entry.id != id);
        self.entries.iter().filter(move |entry| named && entry.aliases.iter().any(|alias| alias == id))
    }

    /// Whether `id` is a family's name, or a variant's: no entry has it as
    /// its id, and an entry answers to it.
    pub fn is_family_name(&self, id: &str) -> bool {
        self.answering_family_name(id).next().is_some()
    }

    /// Whether `name` is a family's name the entry `id` answers to (spec
    /// #842): a request naming it is served by `id` when that is the loaded
    /// model, whichever entry is the card's default. Matched exactly, as a
    /// request's `model` is.
    pub fn answers_to_family_name(&self, id: &str, name: &str) -> bool {
        self.answering_family_name(name).any(|entry| entry.id == id)
    }

    /// A family's name is refused on `card` when none of its entries loads
    /// there: the refusal of the entry that asks least of the card, under the
    /// name that was requested.
    fn family_refusal(&self, id: &str, card: &CardReading) -> Option<CardRefusal> {
        let mut claimants = self.answering_family_name(id).peekable();
        claimants.peek()?;
        let mut least: Option<CardRefusal> = None;
        for entry in claimants {
            let refusal = entry.refusal_on(card)?;
            let asks = |refusal: &CardRefusal| (refusal.class.as_ref().map(|gap| gap.needs), refusal.generation.as_ref().map(|gap| gap.needs));
            if least.as_ref().is_none_or(|kept| asks(&refusal) < asks(kept)) {
                least = Some(refusal);
            }
        }
        least.map(|refusal| CardRefusal { model: id.to_owned(), ..refusal })
    }

    /// The card-aware step (ADR 0064, ADR 0079, spec 27b-16gb/04 §6)
    /// every adapter takes — the start, a switch, a request, a download, the
    /// model lists: which entry answers to `requested` on `card` in its place.
    /// `Ok(None)` when `requested` stands as it is — its own entry is not
    /// [`Catalog::refusal_on`]; `Ok(Some(entry))` when its own entry is, and
    /// `entry`, of its family, lists it as an alias and fits the card's class
    /// and generation both; refused, naming what the requested entry needs and
    /// the card, when no entry that answers to it fits. Where several that
    /// answer to it fit, the one of the largest card class does (ADR 0098:
    /// the 16 GB 27B on a 16 GB card, the 12 GB one on a 12 GB card), never
    /// the catalog's order; an entry that states no class is the smallest.
    /// Matched exactly, as
    /// [`Catalog::refusal_on`] matches. The family is the one the catalog
    /// tells of `requested`'s entry ([`CatalogEntry::family()`]): its id's,
    /// or the one it states (ADR 0064) — an entry of no family the catalog
    /// tells has none to answer to it.
    pub fn answering(&self, requested: &str, card: Option<&CardReading>) -> Result<Option<&CatalogEntry>, CardRefusal> {
        if self.is_family_name(requested) {
            // A family's name has no entry of its own: the entries answering to
            // it that the card loads, the largest class first (the smallest
            // where the CPU shares the memory, below) and in it the declared
            // default (spec #842), else the refusal of the one that asks least.
            let fits = |entry: &&CatalogEntry| card.and_then(|card| entry.refusal_on(card)).is_none();
            // On a card whose generation is unknown no entry is refused by generation (ADR 0079), yet an
            // entry that states one needs it: the entries that state none come first, and the others
            // answer only where none of those fits (#919).
            let unknown = card.is_some_and(|card| card.generation().is_none());
            // Where the CPU shares the card's memory (the DGX Spark), the smallest class comes first: its
            // file reads the fewest bytes a token, and that memory's bandwidth is what bounds writing
            // there, not the room a larger class's file needs (GitHub #965).
            let shared = card.is_some_and(|card| card.unified_memory);
            let rank = |class: Option<CardClass>| class.map_or(0, |class| i64::from(class.gb())) * if shared { -1 } else { 1 };
            let chosen = self.answering_family_name(requested).filter(fits).max_by_key(|entry| (unknown && entry.generation.is_none(), rank(entry.card_class), entry.default));
            return match chosen {
                Some(entry) => Ok(Some(entry)),
                None => Err(card.and_then(|card| self.family_refusal(requested, card)).expect("a card refused every entry answering to the name")),
            };
        }
        let Some(refusal) = self.refusal_on(requested, card) else {
            return Ok(None);
        };
        let family = self.family_of(requested);
        let answering = self.entries.iter().filter(|entry| {
            card.and_then(|card| entry.refusal_on(card)).is_none()
                && family.is_some()
                && entry.family() == family
                && entry.aliases.iter().any(|alias| alias == requested)
        });
        let answering = answering.max_by_key(|entry| entry.card_class);
        answering.map(Some).ok_or(refusal)
    }

    /// Why the entry `id` itself is not available on `card`, as `model list`
    /// says it (ADR 0064, ADR 0079): its refusal, and the entry that
    /// serves a request naming it here when one answers to it
    /// ([`Catalog::answering`]). `None` for an entry that loads, an id no
    /// entry has, or no card read. The server's lists say the same, with the
    /// answering entry's artifact checked too
    /// ([`crate::model_switch::Switcher::unavailable`]).
    pub fn unavailable(&self, id: &str, card: Option<&CardReading>) -> Option<Unavailable> {
        let refusal = self.refusal_on(id, card)?;
        let served_by = self.answering(id, card).ok().flatten().map(|serving| serving.id.clone());
        Some(Unavailable { refusal, served_by })
    }

    /// The family the catalog tells of the entry whose id is exactly `id`
    /// ([`CatalogEntry::family()`]); `None` for none, or no such entry.
    fn family_of(&self, id: &str) -> Option<ModelFamily> {
        match self.entries.iter().find(|entry| entry.id == id) {
            Some(entry) => entry.family(),
            // A family's name is the family's own id; a variant's is of the family its entries are of,
            // one family over the whole catalog ([`aliases_within_families`]).
            None => self.answering_family_name(id).find_map(|entry| entry.family()),
        }
    }

    /// ADR 0064 on the artifact itself, read once it is on disk: `entry`,
    /// which answers to `requested` on `card` ([`Catalog::answering`]),
    /// holds an artifact whose header names
    /// `header` (ADR 0047: the header is the authority, the catalog's family
    /// a claim it checks). An alias only ever resolves within one model
    /// family, so that must be `requested`'s family as the catalog tells it
    /// — its id's, or the one its entry states (ADR 0064); else the alias
    /// does not resolve, refused naming both families — a header that names
    /// no family is refused too, the safe side. `Ok` when no alias is in
    /// play: `requested`'s own entry loads on the card.
    pub fn alias_holds(&self, requested: &str, entry: &CatalogEntry, header: Option<ModelFamily>, card: Option<&CardReading>) -> Result<(), CardRefusal> {
        let Some(mut refusal) = self.refusal_on(requested, card).or_else(|| {
            // A family's name that an entry answers to: an alias is in play on any card read.
            let card = card?;
            self.is_family_name(requested).then(|| CardRefusal { model: requested.to_owned(), card: card.clone(), class: None, generation: None, other_family: None })
        }) else {
            return Ok(());
        };
        let alias_family = self.family_of(requested);
        if header.is_some() && header == alias_family {
            return Ok(());
        }
        refusal.other_family = Some(OtherFamily { entry: entry.id.clone(), artifact: header, alias_family });
        Err(refusal)
    }
}

/// A catalog entry the card cannot load (ADR 0064, ADR 0079): refused
/// before anything is torn down or fetched. Its class, its generation, or
/// both are above the card's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardRefusal {
    /// The entry's id: the one requested.
    pub model: String,
    /// The card it is refused on, as the start read it: a refusal by
    /// generation names it by its name and compute capability.
    pub card: CardReading,
    /// The entry's class and the card's, when the class refuses it.
    pub class: Option<ClassGap>,
    /// The entry's generation and the card's, when the generation refuses it.
    pub generation: Option<GenerationGap>,
    /// The entry that lists `model` as an alias and fits this card, when one
    /// does but its artifact is of another family than `model`'s
    /// ([`Catalog::alias_holds`]): it does not answer to the alias.
    pub other_family: Option<OtherFamily>,
}

impl CardRefusal {
    /// The error code a client reads (ADR 0079): `model_above_gpu_generation`
    /// whenever the generation refuses it, alone or with the class, since a
    /// larger card of the same generation would not load it either;
    /// `model_above_card_class` for the class alone.
    pub fn code(&self) -> &'static str {
        if self.generation.is_some() {
            "model_above_gpu_generation"
        } else {
            "model_above_card_class"
        }
    }
}

/// An entry's class above the card's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassGap {
    /// The entry's `card_class`.
    pub needs: CardClass,
    /// The card's class.
    pub card: CardClass,
}

/// An entry's generation newer than the card's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationGap {
    /// The entry's `generation`.
    pub needs: GpuGeneration,
    /// The card's generation.
    pub card: GpuGeneration,
}

/// An entry that would answer to an alias but holds an artifact of another
/// family than the alias's (ADR 0064).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtherFamily {
    /// The entry's id.
    pub entry: String,
    /// The family its artifact's header names; `None` for none.
    pub artifact: Option<ModelFamily>,
    /// The alias's family, as the catalog tells it (ADR 0064): the family
    /// whose own id the alias is, or the one its entry states.
    pub alias_family: Option<ModelFamily>,
}

impl std::fmt::Display for CardRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // What the entry needs, and what the card is: the generation first, as
        // the code names it, then the class; the card by name and capability
        // where its generation is what refuses it.
        let mut needs = Vec::new();
        let mut is = Vec::new();
        let mut card = String::new();
        if let Some(generation) = &self.generation {
            needs.push(format!("a card of the {} generation ({}) or newer (its catalog entry's generation)", generation.needs, generation.needs.cards()));
            is.push(format!("of the {} generation", generation.card));
            card = format!(", {} (compute capability {}),", self.card.name, self.card.capability);
        }
        if let Some(class) = &self.class {
            needs.push(format!("a {} card or larger (its catalog entry's card_class)", class.needs));
            is.push(format!("of the {} class", class.card));
        }
        write!(f, "{} needs {}, and this card{card} is {}", self.model, needs.join(" and "), is.join(" and "))?;
        if let Some(other) = &self.other_family {
            let alias_family = other.alias_family.map_or("no model family", ModelFamily::name);
            let artifact = other.artifact.map_or("no model family", ModelFamily::name);
            write!(
                f,
                "; {} lists it as an alias, but its artifact is {artifact} and {} is {alias_family}: an alias resolves only within one model family",
                other.entry, self.model
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for CardRefusal {}

/// Why a catalog entry is not available on the card, as the model lists say
/// it (ADR 0064, ADR 0079): the refusal a switch to it or a download of
/// it answers, and the entry that serves a request naming it here, when one
/// answers to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unavailable {
    /// The refusal: the entry's own, or the one an alias whose entry holds
    /// another family's artifact gives ([`Catalog::alias_holds`]).
    pub refusal: CardRefusal,
    /// The id of the entry a request naming it is served by on this card.
    pub served_by: Option<String>,
}

impl Unavailable {
    /// The code its refusal answers ([`CardRefusal::code`]).
    pub fn code(&self) -> &'static str {
        self.refusal.code()
    }
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.refusal)?;
        match &self.served_by {
            Some(id) => write!(f, "; a request naming it is served by {id}"),
            None => Ok(()),
        }
    }
}

/// A catalog that cannot be used: unreadable, malformed, or naming an entry
/// it may not. Refuses the start, and every `model` subcommand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogError(pub String);

impl std::fmt::Display for CatalogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CatalogError {}

/// The catalog a server runs with: the built-in one, and the operator's file
/// over it when `path` (`download.catalog`, already resolved against the
/// config file that named it) names one. A path that cannot be read is
/// refused, not skipped: an operator who named a catalog meant it.
pub fn load(files: &dyn Files, path: Option<&Path>) -> Result<Catalog, CatalogError> {
    let Some(path) = path else {
        return Ok(Catalog::built_in().clone());
    };
    let text = files
        .read(path)
        .map_err(|err| CatalogError(format!("the catalog {} (`download.catalog`) cannot be read: {err}", path.display())))?;
    parse_operator(&text, Format::of_file(path), &path.display().to_string())
}

/// An operator catalog's text, read in `format` and put after the built-in
/// entries. `origin` (the file's path) is named in every refusal.
///
/// An operator entry may answer to a built-in entry's id as an alias (ADR
/// 0064: an operator's own build of Flash-Next for a smaller class
/// answering to `qwen3.8-flash-next`). That is not the silent re-pin ADR 0047
/// refuses: the built-in entry keeps its id and its pins and serves it
/// wherever it fits, the alias is consulted only on a card below its class,
/// and the served id a response reports is the operator entry's, so a client
/// can tell which model answered. An alias a built-in entry already claims is
/// refused, whatever the operator entry's class ([`claimed_once`]).
pub fn parse_operator(text: &str, format: Format, origin: &str) -> Result<Catalog, CatalogError> {
    parse_operator_over(Catalog::built_in(), text, format, origin)
}

/// [`parse_operator`] over `built_in` in the built-in catalog's place: the
/// seam a test puts a built-in entry with an alias behind, which the shipped
/// catalog does not hold yet.
fn parse_operator_over(built_in: &Catalog, text: &str, format: Format, origin: &str) -> Result<Catalog, CatalogError> {
    let document = format
        .read(text)
        .map_err(|err| CatalogError(format!("the catalog {origin} is not valid: {err}")))?;
    let operator = parse(&document, origin, CatalogLayer::Operator)?;
    let mut entries = built_in.entries.clone();
    for entry in operator {
        if let Some(official) = built_in.entry(&entry.id) {
            return Err(CatalogError(format!(
                "the catalog {origin}: entry `{}` reuses the built-in id `{}` — an operator entry never re-pins an official model (a mirror of it is `download.endpoint`, a variant of it a new id)",
                entry.id, official.id
            )));
        }
        entries.push(entry);
    }
    claimed_once(&entries).map_err(|reason| CatalogError(format!("the catalog {origin}: {reason}")))?;
    aliases_within_families(&entries).map_err(|reason| CatalogError(format!("the catalog {origin}: {reason}")))?;
    Ok(Catalog { entries })
}

/// A catalog document's entries, every one validated: the one reader both
/// layers go through, so the built-in catalog is held to the rules an
/// operator's is.
pub fn parse(document: &Value, origin: &str, layer: CatalogLayer) -> Result<Vec<CatalogEntry>, CatalogError> {
    let refuse = |reason: String| CatalogError(format!("the catalog {origin}: {reason}"));
    let Value::Object(top) = document else {
        return Err(refuse("must be a map holding a `models` list".to_owned()));
    };
    if let Some(key) = top.keys().find(|key| *key != "models") {
        return Err(refuse(format!("`{key}` is not a catalog key (the one key is `models`)")));
    }
    let Some(Value::Array(models)) = top.get("models") else {
        return Err(refuse("`models` must be a list of entries".to_owned()));
    };
    let mut entries: Vec<CatalogEntry> = Vec::new();
    for (index, value) in models.iter().enumerate() {
        let named = match value.get("id").and_then(Value::as_str).map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => format!("entry {} (`{id}`)", index + 1),
            None => format!("entry {}", index + 1),
        };
        let entry = read_entry(value, layer).map_err(|reason| refuse(format!("{named}: {reason}")))?;
        if let Some(earlier) = entries.iter().find(|earlier| earlier.id.eq_ignore_ascii_case(&entry.id)) {
            return Err(refuse(format!(
                "{named}: the id is already `{}`'s, an earlier entry (ids are compared case-insensitively)",
                earlier.id
            )));
        }
        entries.push(entry);
    }
    claimed_once(&entries).map_err(refuse)?;
    Ok(entries)
}

/// Every alias claimed within a layer by one entry of each card class, or by
/// any number of one class of which exactly one states `default: true`, and
/// an operator entry claiming none a built-in entry claims (ADR 0064, ADR
/// 0098, spec #842): where several entries answer to an id, the one of the
/// largest class that fits answers and, within it, the class default
/// ([`Catalog::answering`]), so entries of one class with no default or two
/// would leave it to the catalog's order. An entry that states no class is
/// one class of its own here. Checked over one file's entries, and again over
/// the merged catalog once an operator's join the built-in ones. That an alias
/// is another entry's id is the point of it, not a collision.
fn claimed_once(entries: &[CatalogEntry]) -> Result<(), String> {
    for (index, entry) in entries.iter().enumerate() {
        for alias in &entry.aliases {
            if let Some(earlier) = entries[..index].iter().find(|earlier| earlier.layer != entry.layer && earlier.aliases.contains(alias)) {
                return Err(format!(
                    "entry `{}`: alias `{alias}` is already `{}`'s, a built-in entry: an operator entry never answers to an id a built-in one answers to",
                    entry.id, earlier.id
                ));
            }
            // Its class's entries in its layer that claim the alias, itself
            // among them: refused at the second, unless exactly one is declared the default.
            let class: Vec<&CatalogEntry> =
                entries.iter().filter(|other| other.layer == entry.layer && other.card_class == entry.card_class && other.aliases.contains(alias)).collect();
            if !std::ptr::eq(class[0], entry) && class.iter().filter(|other| other.default).count() != 1 {
                let named = entry.card_class.map_or_else(|| "no card class".to_owned(), |class| format!("the {class} class"));
                return Err(format!(
                    "entry `{}`: alias `{alias}` is already `{}`'s, an entry of {named} too: an id answers for one entry of each card class, unless exactly one of them states `default: true`",
                    entry.id, class[0].id
                ));
            }
        }
    }
    Ok(())
}

/// Every alias within its entry's model family (ADR 0064),
/// over a whole catalog — the built-in one, and the merged one once an
/// operator's entries join it, since an operator's alias may be a built-in
/// entry's id. An alias that is an entry's served id, matched exactly as a
/// request's `model` is, names an entry of a family the catalog tells, and
/// of the aliasing entry's own: so an entry another entry's alias names
/// states `family` when its id and aliases name none. An alias that is a
/// family's own id [`aliases`] held to the entry's family already. Any other
/// is a variant's name (GitHub #962), which no entry has as its id: every
/// entry listing it states `default: true`, the mark that it is meant, so
/// that a misspelt served id is still refused, and they are of one family.
fn aliases_within_families(entries: &[CatalogEntry]) -> Result<(), String> {
    for entry in entries {
        for alias in &entry.aliases {
            let Some(named) = entries.iter().find(|named| named.id == *alias) else {
                if ModelFamily::of_model_id(alias).is_some() {
                    continue;
                }
                if !entry.default {
                    return Err(format!(
                        "entry `{}`: alias `{alias}` is no model family's own id ({}) and no entry's served id (ids match exactly): an alias answers for an id on a smaller card, and a name no entry has is one that each entry listing it states `default: true` for",
                        entry.id,
                        family_ids()
                    ));
                }
                if let Some(other) = entries.iter().find(|other| other.aliases.contains(alias) && other.family() != entry.family()) {
                    return Err(format!(
                        "entry `{}`: alias `{alias}` is `{}`'s too, an entry of {} while this one is of {}: a name no entry has is answered within one model family",
                        entry.id,
                        other.id,
                        other.family().map_or("no family the catalog tells", ModelFamily::name),
                        entry.family().map_or("no family the catalog tells", ModelFamily::name)
                    ));
                }
                continue;
            };
            match (named.family(), entry.family()) {
                (None, _) => {
                    return Err(format!(
                        "entry `{}`: alias `{alias}` names an entry whose family nothing states — its id and aliases name none, so `{}` must state `family` ({}): an alias resolves only within one model family",
                        entry.id,
                        named.id,
                        family_ids()
                    ))
                }
                (Some(theirs), Some(own)) if theirs != own => {
                    return Err(format!(
                        "entry `{}`: alias `{alias}` names an entry of {} and the entry is of {}: an alias resolves only within one model family",
                        entry.id,
                        theirs.name(),
                        own.name()
                    ))
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Every model family's own id, as a refusal lists them.
fn family_ids() -> String {
    ModelFamily::ALL.iter().map(|family| family.model_id()).collect::<Vec<_>>().join(", ")
}

/// One entry, or why it is refused (the caller names the entry).
fn read_entry(value: &Value, layer: CatalogLayer) -> Result<CatalogEntry, String> {
    let Value::Object(map) = value else {
        return Err(format!("must be a map of {}", ENTRY_KEYS.join(", ")));
    };
    known_keys(map, &ENTRY_KEYS, "an entry")?;
    let id = text(map, "id")?;
    let repo = text(map, "repo")?;
    let plain_part = |part: &str| plain_name(part) && !part.contains(char::is_whitespace);
    if !repo.split_once('/').is_some_and(|(owner, name)| plain_part(owner) && plain_part(name)) {
        return Err(format!("`repo` must be `<owner>/<name>`, got `{repo}`"));
    }
    let revision = text(map, "revision")?;
    let artifact = text(map, "artifact")?;
    let kind = kind(map)?;
    let card_class = card_class(map)?;
    let generation = generation(map)?;
    let family = family(map, &id)?;
    let aliases = aliases(map, &id, family)?;
    let default = match map.get("default") {
        None => false,
        Some(Value::Bool(default)) => *default,
        Some(other) => return Err(format!("`default` must be true or false, got {other}")),
    };
    if default && aliases.is_empty() {
        return Err("`default: true` declares the entry's class default for the ids it answers to, and it lists no `aliases`".to_owned());
    }
    let license = license(map)?;
    if layer == CatalogLayer::BuiltIn && license.is_none() {
        return Err("`license` is missing: every built-in entry states the license its weights are published under".to_owned());
    }
    let Some(Value::Array(listed)) = map.get("files") else {
        return Err("`files` must be a list of `{ name, bytes, sha256 }`".to_owned());
    };
    let mut files: Vec<CatalogFile> = Vec::new();
    for (index, value) in listed.iter().enumerate() {
        let named = match value.get("name").and_then(Value::as_str) {
            Some(name) => format!("file {} (`{name}`)", index + 1),
            None => format!("file {}", index + 1),
        };
        let file = read_file(value).map_err(|reason| format!("{named}: {reason}"))?;
        if files.iter().any(|earlier| earlier.name == file.name) {
            return Err(format!("{named}: listed twice"));
        }
        files.push(file);
    }
    if !files.iter().any(|file| file.name == artifact) {
        return Err(format!("`artifact` `{artifact}` is not among its `files`"));
    }
    if kind == Some(ModelKind::Speech) {
        // A speech model is two GGUFs and no sidecar: the decoder is the
        // artifact, the encoder the `mmproj-` file beside it.
        if !artifact.ends_with(".gguf") {
            return Err(format!("a speech model's `artifact` is its decoder GGUF, got `{artifact}`"));
        }
        if files.iter().filter(|file| file.name != artifact && is_speech_encoder(&file.name)).count() != 1 {
            return Err(format!(
                "a speech model needs its audio encoder among its `files`, exactly one `{SPEECH_ENCODER_PREFIX}*.gguf` file beside `{artifact}`"
            ));
        }
    } else if kind == Some(ModelKind::Diarizer) {
        // A diarizer is one GGUF: no sidecar, no encoder beside it.
        if !artifact.ends_with(".gguf") {
            return Err(format!("a diarizer's `artifact` is its GGUF, got `{artifact}`"));
        }
        if files.len() != 1 {
            return Err(format!("a diarizer is one GGUF: its `files` list `{artifact}` alone, with no sidecar"));
        }
    } else if !is_ignis_name(&artifact) && sidecar_of(&artifact, &files).is_none() {
        let sidecars: Vec<String> = crate::loader::SIDECAR_SUFFIXES.iter().map(|suffix| format!("{artifact}{suffix}")).collect();
        return Err(format!(
            "no file is the artifact's sidecar ({}): the loader refuses a load without one (a `.ignis` artifact needs none)",
            sidecars.join(" or ")
        ));
    }
    Ok(CatalogEntry { id, repo, revision, artifact, kind, card_class, generation, family, aliases, default, license, files, layer })
}

/// Whether the artifact named `artifact` is a `.ignis` model (ADR 0109), by
/// its name, the one thing the catalog has of it before it is fetched: its
/// index records what a sidecar would, so it lists none. The load tells it by
/// its magic, and refuses a `.ignis`-named file that is not one for the
/// sidecar it then lacks.
fn is_ignis_name(artifact: &str) -> bool {
    artifact.ends_with(".ignis")
}

/// The file of `files` that is `artifact`'s sidecar: its name the artifact's
/// plus one of [`crate::loader::SIDECAR_SUFFIXES`], in their order, as
/// [`crate::loader::find_sidecar`] looks for it on disk.
fn sidecar_of<'a>(artifact: &str, files: &'a [CatalogFile]) -> Option<&'a CatalogFile> {
    crate::loader::SIDECAR_SUFFIXES
        .iter()
        .find_map(|suffix| files.iter().find(|file| file.name.strip_prefix(artifact) == Some(*suffix)))
}

/// `license`, when stated: a map of `id` and `url`, both text.
fn license(map: &Map<String, Value>) -> Result<Option<License>, String> {
    let Some(value) = map.get("license") else {
        return Ok(None);
    };
    let Value::Object(parts) = value else {
        return Err(format!("`license` must be a map of `id` and `url`, got {value}"));
    };
    known_keys(parts, &["id", "url"], "`license`").map_err(|reason| format!("`license`: {reason}"))?;
    let part = |key| text(parts, key).map_err(|reason| format!("`license`: {reason}"));
    Ok(Some(License { id: part("id")?, url: part("url")? }))
}

/// `kind`, when stated: `speech` or `diarizer`, the kinds a catalog says. A
/// text or an image model is told apart by its artifact's header (ADR 0047),
/// so stating either here would be a second word that could disagree with
/// the file.
fn kind(map: &Map<String, Value>) -> Result<Option<ModelKind>, String> {
    match map.get("kind") {
        None => Ok(None),
        Some(Value::String(kind)) if kind.trim() == "speech" => Ok(Some(ModelKind::Speech)),
        Some(Value::String(kind)) if kind.trim() == "diarizer" => Ok(Some(ModelKind::Diarizer)),
        Some(other) => Err(format!("`kind` must be `speech` or `diarizer` when stated (a text or image model's kind is read from its artifact), got {other}")),
    }
}

/// `card_class`, when stated: the GB of the smallest card class the entry
/// loads on, one of [`CardClass::ALL`]'s — `CardClass::from_gb` reads it, so
/// any other number refuses the catalog. Left out, the entry states none.
fn card_class(map: &Map<String, Value>) -> Result<Option<CardClass>, String> {
    let classes = CardClass::ALL.map(|class| class.gb().to_string()).join(", ");
    let refuse = |got: &dyn std::fmt::Display| format!("`card_class` must be {classes} (the GB of the smallest card it loads on), got {got}");
    match map.get("card_class") {
        Some(Value::Number(number)) => {
            number.as_u64().and_then(|gb| u32::try_from(gb).ok()).and_then(CardClass::from_gb).map(Some).ok_or_else(|| refuse(number))
        }
        Some(other) => Err(refuse(other)),
        None => Ok(None),
    }
}

/// `generation`, when stated: the oldest GPU generation the entry loads on,
/// one of [`GpuGeneration::ALL`]'s by its name, matched exactly — any other
/// value refuses the catalog. Left out, the entry states none, and loads on
/// every generation the build runs on.
fn generation(map: &Map<String, Value>) -> Result<Option<GpuGeneration>, String> {
    let names = GpuGeneration::ALL.map(GpuGeneration::as_str).join(", ");
    let refuse = |got: &Value| format!("`generation` must be one of {names} (the oldest GPU generation it loads on), got {got}");
    match map.get("generation") {
        Some(Value::String(name)) => GpuGeneration::from_name(name.trim()).map(Some).ok_or_else(|| refuse(&Value::String(name.clone()))),
        Some(other) => Err(refuse(other)),
        None => Ok(None),
    }
}

/// `family`, when stated: a model family's own id ([`ModelFamily::ALL`]),
/// matched exactly, and the family the entry's own id is, when it is one's
/// (ADR 0064). Its aliases are held to it by [`aliases`].
fn family(map: &Map<String, Value>, id: &str) -> Result<Option<ModelFamily>, String> {
    let Some(value) = map.get("family") else {
        return Ok(None);
    };
    let Some(stated) = value.as_str().and_then(|stated| ModelFamily::of_model_id(stated.trim())) else {
        return Err(format!("`family` must be a model family's own id ({}), got {value}", family_ids()));
    };
    if let Some(own) = ModelFamily::of_model_id(id).filter(|own| *own != stated) {
        return Err(format!(
            "`family` is {} and the entry's own id `{id}` is {}'s: a stated family agrees with what the id says",
            stated.name(),
            own.name()
        ));
    }
    Ok(Some(stated))
}

/// `aliases`, when listed: none the entry's own id, none twice. One that is
/// a model family's own id is of the family the entry's own id names, when
/// it names one, of the family it states (`stated`), and of the family its
/// other such aliases are. One that is not names another entry's served id,
/// held to the entry's family over the whole catalog
/// ([`aliases_within_families`]) — so an entry listing one, whose id and
/// aliases name no family, states `family` (ADR 0064). That is what keeps an
/// alias within one family.
fn aliases(map: &Map<String, Value>, id: &str, stated: Option<ModelFamily>) -> Result<Vec<String>, String> {
    let listed = match map.get("aliases") {
        None => return Ok(Vec::new()),
        Some(Value::Array(listed)) => listed,
        Some(other) => return Err(format!("`aliases` must be a list of served ids, got {other}")),
    };
    let mut aliases: Vec<String> = Vec::new();
    for value in listed {
        let Some(alias) = value.as_str().map(str::trim).filter(|alias| !alias.is_empty()) else {
            return Err(format!("`aliases` must be a list of served ids, got {value}"));
        };
        if alias.eq_ignore_ascii_case(id) {
            return Err(format!("`aliases` lists the entry's own id `{alias}`"));
        }
        if aliases.iter().any(|earlier| earlier == alias) {
            return Err(format!("alias `{alias}` is listed twice"));
        }
        if let Some(family) = ModelFamily::of_model_id(alias) {
            if let Some(own) = ModelFamily::of_model_id(id).filter(|own| *own != family) {
                return Err(format!(
                    "alias `{alias}` is {}'s own id and the entry's own id `{id}` is {}'s: an alias resolves only within one model family",
                    family.name(),
                    own.name()
                ));
            }
            if let Some(stated) = stated.filter(|stated| *stated != family) {
                return Err(format!(
                    "alias `{alias}` is {}'s own id and the entry states `family` {}: an alias resolves only within one model family",
                    family.name(),
                    stated.name()
                ));
            }
            if let Some(first) = aliases.iter().find(|earlier| ModelFamily::of_model_id(earlier).is_some_and(|earlier| earlier != family)) {
                return Err(format!("aliases `{first}` and `{alias}` name two model families: an alias resolves only within one"));
            }
        }
        aliases.push(alias.to_owned());
    }
    let named = ModelFamily::of_model_id(id).is_some() || aliases.iter().any(|alias| ModelFamily::of_model_id(alias).is_some());
    if !aliases.is_empty() && stated.is_none() && !named {
        return Err(format!(
            "it lists aliases, and neither its id nor its aliases is a model family's own id, so it must state `family` ({}), the family it is of (ADR 0064)",
            family_ids()
        ));
    }
    Ok(aliases)
}

/// One of an entry's files, or why it is refused.
fn read_file(value: &Value) -> Result<CatalogFile, String> {
    let Value::Object(map) = value else {
        return Err(format!("must be a map of {}", FILE_KEYS.join(", ")));
    };
    known_keys(map, &FILE_KEYS, "a file")?;
    let name = text(map, "name")?;
    if !plain_name(&name) {
        return Err(format!(
            "`{name}` is not a plain file name (letters, digits, `.`, `_` and `-`, not starting or ending with `.`, not a Windows device name): a catalog never writes outside the destination directory"
        ));
    }
    let bytes = match map.get("bytes") {
        Some(Value::Number(number)) => number.as_u64().ok_or_else(|| format!("`bytes` must be a whole number of bytes, got {number}"))?,
        Some(other) => return Err(format!("`bytes` must be a whole number of bytes, got {other}")),
        None => return Err("has no `bytes`".to_owned()),
    };
    if bytes == 0 {
        return Err("`bytes` is 0: an empty file pins nothing".to_owned());
    }
    let sha256 = text(map, "sha256")?;
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err(format!("`sha256` must be 64 lowercase hex digits, got `{sha256}`"));
    }
    Ok(CatalogFile { name, bytes, sha256 })
}

/// Refuse a key `map` should not hold, naming it and the ones it may.
fn known_keys(map: &Map<String, Value>, keys: &[&str], what: &str) -> Result<(), String> {
    match map.keys().find(|key| !keys.contains(&key.as_str())) {
        Some(key) => Err(format!("`{key}` is not a key of {what} (the keys are {})", keys.join(", "))),
        None => Ok(()),
    }
}

/// `map[key]` as non-empty text, trimmed.
fn text(map: &Map<String, Value>, key: &str) -> Result<String, String> {
    match map.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.trim().to_owned()),
        Some(Value::String(_)) | Some(Value::Null) | None => Err(format!("`{key}` is empty or missing")),
        Some(other) => Err(format!("`{key}` must be text, got {other}")),
    }
}

/// A name that stays inside the directory it is joined to on every host. A
/// security predicate lists the safe side, not the unsafe one: only letters,
/// digits, `.`, `_` and `-` (so no separator of either kind, no drive, no
/// control character, no space), neither starting nor ending with `.`
/// (`.`, `..`, and the trailing dot Windows silently drops), and not a
/// Windows device name (`CON`, `NUL`, `COM1`...), which Windows opens as the
/// device whatever follows its first `.`.
fn plain_name(name: &str) -> bool {
    const DEVICES: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5",
        "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let stem = name.split('.').next().unwrap_or(name);
    !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        && !name.starts_with('.')
        && !name.ends_with('.')
        && !DEVICES.iter().any(|device| stem.eq_ignore_ascii_case(device))
}

/// Test fixtures other modules' tests share.
#[cfg(test)]
pub(crate) mod testing {
    /// The 16 GB 27B's entry as an operator catalog would state it: its own
    /// served id, the 16 GB class, and the 27B's default id as its alias.
    /// The built-in catalog holds the real one (GitHub #338), so this one is
    /// parsed over [`thirty_two`]: the input of the parsing tests.
    pub(crate) const SIXTEEN: &str = include_str!("../../tests/fixtures/catalog/sixteen.yaml");

    /// The built-in catalog, which holds the 16 GB 27B (GitHub #338), the
    /// uncensored variant's 16 GB build (GitHub #423) and the 12 GB 27B
    /// (GitHub #638).
    pub(crate) fn built_in() -> super::Catalog {
        super::Catalog::built_in().clone()
    }

    /// The built-in catalog without its 16 GB and 12 GB entries: a catalog in
    /// which no entry answers to the 27B's default id, nor to the uncensored
    /// variant's or Swift 1.5's, on a 16 GB card.
    pub(crate) fn thirty_two() -> super::Catalog {
        use super::CardClass::{Gb12, Gb16};
        let entries = super::Catalog::built_in().entries.iter().filter(|entry| !matches!(entry.card_class, Some(Gb12 | Gb16)));
        super::Catalog { entries: entries.cloned().collect() }
    }

    /// [`SIXTEEN`] as an operator's catalog over [`thirty_two`].
    pub(crate) fn sixteen_over_thirty_two(text: &str) -> Result<super::Catalog, super::CatalogError> {
        super::parse_operator_over(&thirty_two(), text, crate::config::file::Format::Yaml, "acme.catalog.yaml")
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{sixteen_over_thirty_two, thirty_two, SIXTEEN};
    use super::*;
    use crate::config::profile::testing::{dgx_spark, on, reading, rtx_3090, rtx_4090, rtx_5090, twelve_gb_cards};

    /// The revision Qwen4-35B-A3B's NVFP4 file is pinned at (GitHub #851),
    /// written once for the tests that pin it: its entry's and its license
    /// link's.
    macro_rules! qwen4_nvfp4_revision {
        () => {
            "ec6749e56b78af1eaa837d87a7e05d4fb2566c8f"
        };
    }

    /// The revision Qwen4-35B-A3B's uncensored trellis file is pinned at
    /// (GitHub #962), written once for the tests that pin it.
    macro_rules! qwen4_abliterated_revision {
        () => {
            "dc82b60a046a81174329186aacb3ed767bd53683"
        };
    }

    /// The revision Qwen4-35B-A3B's uncensored NVFP4 file is pinned at
    /// (GitHub #963), written once for the tests that pin it.
    macro_rules! qwen4_abliterated_nvfp4_revision {
        () => {
            "85ddd8b247c0246f9bca5812a34c703b8490565c"
        };
    }

    /// The spec's table, written out again: what the built-in catalog must
    /// hold, value for value (`id`, `repo`, `revision`, `artifact`, its
    /// `card_class` in GB, its `generation`, its model family, its aliases,
    /// then each file's name, bytes and SHA-256 in the order listed). Every
    /// built-in entry states its card class (ADR 0064: an operator's may
    /// leave it out, a built-in one never does), the 32 GB one for each but
    /// the three 16 GB entries, the two 12 GB ones and Qwen4-35B-A3B's
    /// trellis file, the 24 GB one (GitHub #862), and its generation by
    /// one rule (spec #474, ADR 0079): `blackwell` for an NVFP4 artifact,
    /// Flash-Next and the image model, none for the 27B's
    /// trellis builds (Swift
    /// 1.5's since GitHub #529, the 12 GB 27B's by ADR 0098, and the
    /// uncensored variant's 12 GB build's as the 12 GB 27B's, spec #701) and
    /// Qwen4-35B-A3B's trellis file (GitHub #862). The
    /// entries with an alias are the 27B's trellis builds, the 16 GB 27B's
    /// (GitHub #338, spec 27b-16gb/01) and the 12 GB 27B's (spec #630)
    /// `qwen3.8-27b`, its uncensored variant's two builds' (GitHub #423,
    /// GitHub #706, ADR 0064) `qwen3.8-27b-abliterated`, and Swift 1.5's
    /// (GitHub #473) `swift-1.5-27b`, each the 32 GB entry's served id; and
    /// Qwen4-35B-A3B's two files (spec #842), each `qwen4-35b-a3b`, the
    /// family's name, which no entry has as its id. Every
    /// one is of a family the catalog tells (ADR 0064): its own id's, its
    /// alias's, or the one it states — the abliterated 27B's, Swift's and
    /// their trellis builds', whose ids name none.
    #[allow(clippy::type_complexity)]
    const RELEASES: [(&str, &str, &str, &str, u32, Option<GpuGeneration>, ModelFamily, &[&str], &[(&str, u64, &str)]); 14] = [
        (
            "qwen3.8-27b",
            "gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer",
            "e961b419b672e183aa55df8c4b975abc82006e8a",
            "qwen3_8_27b_nvfp4full-v2.ninfer",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::Qwen38_27b,
            &[],
            &[
                ("qwen3_8_27b_nvfp4full-v2.ninfer.graft.json", 6_981, "b87e3c005fb1daf7d6b208da52790f95a3f478732f767f87417a5d7fc23491d1"),
                ("qwen3_8_27b_nvfp4full-v2.ninfer", 19_406_942_468, "abb1e120d5f1f32d61689604d238227ff579ab76cbd9319628f3b3904fffd9af"),
            ],
        ),
        (
            "qwen3.8-27b-abliterated",
            "gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer",
            "ef3216949e42c42fc713feffb2e05849d57f0f3b",
            "qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::Qwen38_27b,
            &[],
            &[
                (
                    "qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer.graft.json",
                    41_707,
                    "09b0df892c314563192b0a4f102139939d4ef6261fcd210439d4e2636d12e6fe",
                ),
                (
                    "qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer",
                    19_406_942_468,
                    "18954280c794cb2ff1fc24ada8158de1df11bf0a0a2ea63f109045af48905ef1",
                ),
            ],
        ),
        (
            "qwen3.8-flash-next",
            "gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis",
            "6457921d4e2d4869452b373053b0374381046ba2",
            "qwen3_8_flash_next_trellis_a25-v2.ninfer",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::FlashNext,
            &[],
            &[
                (
                    "qwen3_8_flash_next_vision-v2.ninfer.conversion.json",
                    1_795,
                    "a1f3f7afd0c58586b11c2e8a15d5e6f85d886570334f11a785c343796173c03c",
                ),
                (
                    "qwen3_8_flash_next_mtp_3p0-v2.ninfer.conversion.json",
                    179_029,
                    "a5b2c10fe0745cfe6b8e2914135e44903cfb80acb3f0db21e549e76641f14127",
                ),
                (
                    "qwen3_8_flash_next_trellis_a25-v2.ninfer.conversion.json",
                    1_183_942,
                    "9858d9fb03dd66fa2558b5dc6aa6463ee70f00024ffbd746545b231c9514f7a0",
                ),
                ("qwen3_8_flash_next_vision-v2.ninfer", 482_499_840, "0110bb795ddf70a6f9f3a73efd4a0d2094140e8d4bac2bdf28bf89d229ee1724"),
                ("qwen3_8_flash_next_mtp_3p0-v2.ninfer", 1_037_905_920, "432fe5c0838027047c5b46c4fde526f3d3ef3d126f00fed1213921f8705988d2"),
                ("qwen3_8_flash_next_trellis_a25-v2.ninfer", 71_760_711_680, "12e3b265b0678ba935a4b05d1b612ba4b68b3a96c3026d818ad65838985fd864"),
            ],
        ),
        // The image model: the upload's hub commit, and the published sidecar
        // (converter.command paths replaced by placeholders).
        (
            "ignis-image-2.1-turbo",
            "gpillon/ignis-image-2.1-turbo",
            "d6912417aa47320cd71c78e19d99872faa5cb63b",
            "ignis_image_2_1_turbo-v2.ninfer",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::QwenImage21,
            &[],
            &[
                ("ignis_image_2_1_turbo-v2.ninfer.conversion.json", 617_924, "a97f04912b9a6d76e828efc02b7e458d0f45d00bc00d794cca39d703ad0f33ca"),
                ("ignis_image_2_1_turbo-v2.ninfer", 16_721_644_544, "4205dd1932f0801804b0a544fe1340697e4e0a0dea4a276996bcb981006050af"),
            ],
        ),
        // The 16 GB 27B: the upload's hub commit (2026-10-23).
        (
            "qwen3.8-27b-16g",
            "gpillon/Qwen3.8-27B-trellis-3bpw-ignis",
            "f5bbd2cc14c9ca573ef5553c100ac69410f1fe58",
            "qwen3_8_27b_trellis_sc30-v2.ninfer",
            16,
            None,
            ModelFamily::Qwen38_27b,
            &["qwen3.8-27b"],
            &[
                ("qwen3_8_27b_trellis_sc30-v2.ninfer.conversion.json", 309_495, "210ab54bfe8b04e5fc4337ee3755c340ea3f21239aa625c505aa2406645a340d"),
                ("qwen3_8_27b_trellis_sc30-v2.ninfer", 13_379_877_124, "2c4c9ee4d6b25c08da6c2d85840126e73d120564e230f926b6230b5b95ee8b3c"),
            ],
        ),
        // The 16 GB build of the uncensored variant: the upload's hub commit
        // (2026-10-30, GitHub #423).
        (
            "qwen3.8-27b-abliterated-16g",
            "gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis",
            "94a8bfc0f47ce86403f274be03e2c0f79500727c",
            "qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer",
            16,
            None,
            ModelFamily::Qwen38_27b,
            &["qwen3.8-27b-abliterated"],
            &[
                (
                    "qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer.conversion.json",
                    339_543,
                    "b5b61863b218bf722e4786ec8ca5e7ffde03548068f92184f10ecd95f6fd0f61",
                ),
                (
                    "qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer",
                    13_379_877_124,
                    "4929bc8e1fbc747092f96aebae6b81a0b619db452d05a56df3499fbe1afe9ac5",
                ),
            ],
        ),
        // Swift 1.5, a fine-tune of the 27B's family (spec #449, GitHub
        // #473): the NVFP4 artifact (GitHub #470), the upload's hub commit.
        (
            "swift-1.5-27b",
            "gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis",
            "890d5744d116caff2ee6746285bf839da175a63e",
            "qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::Qwen38_27b,
            &[],
            &[
                (
                    "qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer.conversion.json",
                    51_122,
                    "3cf455bb5943d26027a5c7a436405a915992ec7e5819bc029a522ead28c708fb",
                ),
                ("qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer", 19_410_923_780, "c387c6d019b1e6a42f9e1bb1c2864cee29ea4f501db9de27eedfdfd8248b8912"),
            ],
        ),
        // And its 16 GB build (GitHub #472), the upload's hub commit.
        (
            "swift-1.5-27b-16g",
            "gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis",
            "3fe94555a30b3df89a283bf61338281243642166",
            "qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer",
            16,
            None,
            ModelFamily::Qwen38_27b,
            &["swift-1.5-27b"],
            &[
                (
                    "qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer.conversion.json",
                    308_144,
                    "c3116f23756f7c759d84616cf78486618d424ecc5001bfd823c3ddf08cbb3d2d",
                ),
                ("qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer", 13_379_877_124, "3a039cb76d2291e3c68f8df5f7b37ac3e83981eb8090625f8a730a670bab63df"),
            ],
        ),
        // The 12 GB 27B (spec #630, GitHub #638): the admitted `trellis-ig28`,
        // the upload's hub commit (2026-11-16).
        (
            "qwen3.8-27b-12g",
            "gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis",
            "15333a0829f055e7ee25d6d5ef84fd8d521518c6",
            "qwen3_8_27b_trellis_ig28-v2.ninfer",
            12,
            None,
            ModelFamily::Qwen38_27b,
            &["qwen3.8-27b"],
            &[
                ("qwen3_8_27b_trellis_ig28-v2.ninfer.conversion.json", 309_831, "b19eb010025276cfb59f93db40e41d52db30e104fa89867218ebd6b789ea4ac9"),
                ("qwen3_8_27b_trellis_ig28-v2.ninfer", 12_754_663_684, "fab06bea49ce114da99ca69588f00b10fb5081c564f9ce60ecbef8b3dbf6d6a5"),
            ],
        ),
        // The 12 GB build of the uncensored variant (spec #701, GitHub #706):
        // the 12 GB 27B's artifact with the 70 abliterated matrices
        // re-quantized, the upload's hub commit.
        (
            "qwen3.8-27b-abliterated-12g",
            "gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis",
            "e8c856577476cedd7a0b762e8a13512bb4a2c089",
            "qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer",
            12,
            None,
            ModelFamily::Qwen38_27b,
            &["qwen3.8-27b-abliterated"],
            &[
                (
                    "qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer.conversion.json",
                    340_043,
                    "8538a616e669fd99f341e46f56ca33677984bd2b31f414e16f9c3dc0e326078d",
                ),
                (
                    "qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer",
                    12_754_663_684,
                    "8075d0b73c367625b30b90a4d147182fd767ba76784f0080a784b3a0875fb329",
                ),
            ],
        ),
        // Qwen4-35B-A3B (spec #796, GitHub #808): its one `.ignis` file and no
        // sidecar, the upload's hub commit; from GitHub #912 the file that
        // holds the DFlash2 drafter.
        (
            "qwen4-35b-a3b-trellis-3bpw",
            "gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis",
            "59fecd8826976b7a88173226a415eccaf77d738f",
            "qwen4_35b_a3b.ignis",
            12,
            None,
            ModelFamily::Qwen4_35bA3b,
            &["qwen4-35b-a3b"],
            &[("qwen4_35b_a3b.ignis", 27_645_565_444, "5f9baa0e20bfc2099c9556cfd2969b6655720fb9af45fa0c9529462f481be527")],
        ),
        // Its NVFP4 file (spec #842, GitHub #851): one `.ignis` file, the
        // DFlash2 drafter a part of it, the upload's hub commit.
        (
            "qwen4-35b-a3b-nvfp4",
            "gpillon/Qwen4-35B-A3B-NVFP4-ignis",
            qwen4_nvfp4_revision!(),
            "qwen4_35b_a3b_nvfp4.ignis",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::Qwen4_35bA3b,
            &["qwen4-35b-a3b"],
            &[("qwen4_35b_a3b_nvfp4.ignis", 33_640_189_339, "881541f0d5adc76e68960352f8dca161134829512fc14e3be223e0a21ca9863d")],
        ),
        // Its uncensored trellis file (GitHub #962): one `.ignis` file, the
        // upload's hub commit. It states its family, which neither its id nor
        // the variant's name it answers to is.
        (
            "qwen4-35b-a3b-abliterated-trellis-3bpw",
            "gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis",
            qwen4_abliterated_revision!(),
            "qwen4_35b_a3b_abliterated.ignis",
            12,
            None,
            ModelFamily::Qwen4_35bA3b,
            &["qwen4-35b-a3b-abliterated"],
            &[("qwen4_35b_a3b_abliterated.ignis", 27_644_688_971, "6eaeaac3fd38b57d8b6a560916f612ad8afc310a388c6c8dfe0090e79c8810d2")],
        ),
        // Its uncensored NVFP4 file (GitHub #963): one `.ignis` file, the
        // upload's hub commit; the variant's name answers with it on a
        // Blackwell card of 32 GB or more.
        (
            "qwen4-35b-a3b-abliterated-nvfp4",
            "gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis",
            qwen4_abliterated_nvfp4_revision!(),
            "qwen4_35b_a3b_abliterated_nvfp4.ignis",
            32,
            Some(GpuGeneration::Blackwell),
            ModelFamily::Qwen4_35bA3b,
            &["qwen4-35b-a3b-abliterated"],
            &[("qwen4_35b_a3b_abliterated_nvfp4.ignis", 33_639_776_918, "f2b3574e0bbe93c79beb89b10775522b6c8ae71215533162bf55be21d14387e5")],
        ),
    ];

    /// The speech releases (ADR 0067, spec speech/01 AC 22): `(id, repo,
    /// revision, decoder, [(file, bytes, sha256)])`, written out again from
    /// the repos' `SHA256SUMS`. A speech entry states no card class: it runs
    /// on the CPU, so no card refuses it.
    #[allow(clippy::type_complexity)]
    const SPEECH_RELEASES: [(&str, &str, &str, &str, &[(&str, u64, &str)]); 3] = [
        (
            "qwen3-asr-1.7b",
            "gpillon/Qwen3-ASR-1.7B-GGUF-ignis",
            "f8a5263e398c1b3606abedc6b9c74dcbced9f93f",
            "Qwen3-ASR-1.7B-Q4_K_M.gguf",
            &[
                ("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", 355_709_472, "f325a44bdbc23b2df78ed35ad6342da3aabf1e618e1a9ffd1ef8861cb3b1b0f6"),
                ("Qwen3-ASR-1.7B-Q4_K_M.gguf", 1_282_435_136, "5c5f878af090a70b25dc7a0f1090620e734654e9eceb6f4ac4656423c243974c"),
            ],
        ),
        (
            "qwen3-asr-1.7b-q8",
            "gpillon/Qwen3-ASR-1.7B-GGUF-ignis",
            "f8a5263e398c1b3606abedc6b9c74dcbced9f93f",
            "Qwen3-ASR-1.7B-Q8_0.gguf",
            &[
                ("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", 355_709_472, "f325a44bdbc23b2df78ed35ad6342da3aabf1e618e1a9ffd1ef8861cb3b1b0f6"),
                ("Qwen3-ASR-1.7B-Q8_0.gguf", 2_165_035_072, "9039c0cbbc13be5c25f2b34fcb70258f68f06b64f67a48831c7e13c72593e1e7"),
            ],
        ),
        (
            "qwen3-asr-0.6b",
            "gpillon/Qwen3-ASR-0.6B-GGUF-ignis",
            "af02916ea7a532a667a907c2a163b16a8c04b433",
            "Qwen3-ASR-0.6B-Q8_0.gguf",
            &[
                ("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf", 214_392_608, "ee5e87436bcf8b1c550edd4300fd0516067d55b547611734d27fbc55ecaec3bc"),
                ("Qwen3-ASR-0.6B-Q8_0.gguf", 804_749_376, "027ad3329549cd2c14e4ebd7d104e0390566e06570270c33062529474ec56015"),
            ],
        ),
    ];

    /// A minimal valid speech entry, YAML, for the refusal table.
    const SPEECH_OPERATOR: &str = "models:
  - id: acme-asr
    repo: acme/asr
    revision: v1
    artifact: acme-decoder.gguf
    kind: speech
    files:
      - { name: mmproj-acme.gguf, bytes: 10, sha256: 9c1e000000000000000000000000000000000000000000000000000000000001 }
      - { name: acme-decoder.gguf, bytes: 20, sha256: abb1000000000000000000000000000000000000000000000000000000000002 }
";

    /// A minimal valid operator entry, YAML, for the refusal table to break
    /// one thing at a time.
    const OPERATOR: &str = "models:
  - id: acme-qwen3.8-27b-ft
    repo: acme/qwen-ft-ninfer
    revision: v1
    artifact: acme_ft.ninfer
    card_class: 32
    files:
      - { name: acme_ft.ninfer.graft.json, bytes: 48211, sha256: 9c1e000000000000000000000000000000000000000000000000000000000001 }
      - { name: acme_ft.ninfer, bytes: 19406942468, sha256: abb1000000000000000000000000000000000000000000000000000000000002 }
";

    fn operator(text: &str) -> Result<Catalog, CatalogError> {
        parse_operator(text, Format::Yaml, "acme.catalog.yaml")
    }

    /// AC 1: the built-in catalog is the data file, it parses under every
    /// rule an operator's does, and it holds exactly the spec's releases
    /// with those values.
    #[test]
    fn the_built_in_catalog_holds_exactly_the_releases_with_their_pins() {
        let document = Format::Yaml.read(BUILT_IN_TEXT).expect("YAML");
        let parsed = parse(&document, "built into this binary", CatalogLayer::BuiltIn).expect("every invariant holds");
        assert_eq!(parsed, BUILT_IN_CATALOG.entries);
        assert_eq!(parsed.len(), RELEASES.len() + SPEECH_RELEASES.len() + 1, "and the diarizer");
        for (entry, (id, repo, revision, artifact, card_class, generation, family, aliases, files)) in parsed.iter().zip(RELEASES) {
            assert_eq!(entry.kind, None, "{id}: a text or image model states no kind");
            assert_eq!((entry.id.as_str(), entry.repo.as_str(), entry.revision.as_str(), entry.artifact.as_str()), (id, repo, revision, artifact));
            assert_eq!(entry.card_class.map(CardClass::gb), Some(card_class), "{id}: every built-in entry states its class");
            assert_eq!(entry.generation, generation, "{id}");
            assert_eq!(entry.family(), Some(family), "{id}: every built-in entry is of a family the catalog tells");
            assert_eq!(entry.aliases, aliases, "{id}");
            assert_eq!(entry.layer, CatalogLayer::BuiltIn, "{id}");
            let listed: Vec<(&str, u64, &str)> = entry.files.iter().map(|f| (f.name.as_str(), f.bytes, f.sha256.as_str())).collect();
            assert_eq!(listed, files, "{id}");
            // Listed small first, which is also the order a fetch takes.
            let by_size: Vec<&str> = entry.files_by_size().iter().map(|f| f.name.as_str()).collect();
            assert_eq!(by_size, files.iter().map(|f| f.0).collect::<Vec<_>>(), "{id}");
        }
    }

    /// Spec speech/01 AC 22: the three speech entries, pin for pin, each a
    /// `kind: speech` entry of GGUFs with no sidecar and no card class or
    /// generation, the
    /// decoder its artifact and the encoder the `mmproj-` file beside it.
    #[test]
    fn the_built_in_catalog_holds_the_three_speech_entries_with_their_pins() {
        let catalog = Catalog::built_in();
        for (id, repo, revision, decoder, files) in SPEECH_RELEASES {
            let entry = catalog.entry(id).unwrap_or_else(|| panic!("{id} is built in"));
            assert_eq!((entry.repo.as_str(), entry.revision.as_str(), entry.artifact.as_str()), (repo, revision, decoder), "{id}");
            assert!(entry.is_speech(), "{id}");
            assert_eq!((entry.card_class, entry.generation, entry.aliases.as_slice(), entry.layer), (None, None, &[][..], CatalogLayer::BuiltIn), "{id}");
            assert_eq!(entry.family(), None, "{id}: of no family the catalog tells: its id names none, and it states none");
            let listed: Vec<(&str, u64, &str)> = entry.files.iter().map(|f| (f.name.as_str(), f.bytes, f.sha256.as_str())).collect();
            assert_eq!(listed, files, "{id}");
            assert_eq!(entry.files.iter().filter(|f| f.name.starts_with(SPEECH_ENCODER_PREFIX)).count(), 1, "{id}: one encoder");
        }
        assert_eq!(crate::config::AUTO_SPEECH_MODEL_ID, "qwen3-asr-1.7b");
        assert_eq!(catalog.entries().iter().filter(|entry| entry.is_speech()).count(), SPEECH_RELEASES.len());
        assert!(!catalog.entry("qwen3.8-27b").unwrap().is_speech());
        // The two 1.7B entries share one encoder file, byte for byte, so a
        // download of both lands it once.
        let (a, b) = (catalog.entry("qwen3-asr-1.7b").unwrap(), catalog.entry("qwen3-asr-1.7b-q8").unwrap());
        assert_eq!(a.files[0], b.files[0]);
    }

    /// `kind: speech` takes the speech rules in place of the sidecar rule,
    /// and no other kind is stated in a catalog.
    #[test]
    fn a_speech_entry_needs_its_encoder_and_no_sidecar_and_no_other_kind_is_stated() {
        let catalog = operator(SPEECH_OPERATOR).expect("a speech entry has no sidecar");
        let acme = catalog.entry("acme-asr").unwrap();
        assert_eq!(acme.kind, Some(ModelKind::Speech));
        assert!(acme.is_speech());
        for (from, to, says) in [
            ("    kind: speech\n", "    kind: text\n", vec!["acme-asr", "`kind`", "`speech`"]),
            ("    kind: speech\n", "    kind: 3\n", vec!["acme-asr", "`kind`"]),
            ("mmproj-acme.gguf", "encoder-acme.gguf", vec!["acme-asr", "audio encoder", "mmproj-"]),
            ("mmproj-acme.gguf", "mmproj-acme.bin", vec!["acme-asr", "audio encoder"]),
            ("artifact: acme-decoder.gguf", "artifact: mmproj-acme.gguf", vec!["acme-asr", "audio encoder"]),
            ("acme-decoder.gguf", "acme-decoder.ninfer", vec!["acme-asr", "decoder GGUF"]),
            ("      - { name: acme-decoder.gguf,", "      - { name: mmproj-second.gguf, bytes: 5, sha256: 9c1e000000000000000000000000000000000000000000000000000000000003 }
      - { name: acme-decoder.gguf,", vec!["acme-asr", "exactly one"]),
        ] {
            let text = SPEECH_OPERATOR.replace(from, to);
            let error = operator(&text).expect_err(to).to_string();
            for want in says {
                assert!(error.contains(want), "{to}: {error} lacks {want}");
            }
        }
        // A text entry without a kind still needs its sidecar.
        let text = OPERATOR.replace("acme_ft.ninfer.graft.json", "acme_ft.ninfer.notes.json");
        assert!(operator(&text).expect_err("sidecar").to_string().contains("sidecar"));
    }

    /// GitHub #808 (ADR 0109): a `.ignis` model carries what a sidecar would in
    /// its own index, so an entry whose artifact is one lists no sidecar: one
    /// file is the whole entry. A `.ninfer` artifact still needs its sidecar.
    #[test]
    fn an_entry_whose_artifact_is_a_ignis_file_needs_no_sidecar() {
        let one_file = "models:
  - id: acme-moe
    repo: acme/moe-ignis
    revision: v1
    artifact: acme_moe.ignis
    card_class: 32
    generation: blackwell
    files:
      - { name: acme_moe.ignis, bytes: 27423106707, sha256: abb1000000000000000000000000000000000000000000000000000000000002 }
";
        let catalog = operator(one_file).unwrap_or_else(|refused| panic!("{refused}"));
        let acme = catalog.entry("acme-moe").expect("the entry");
        assert_eq!((acme.files.len(), acme.sidecar(), acme.total_bytes()), (1, None, 27_423_106_707));
        assert_eq!(acme.artifact_path(Path::new("models")), Path::new("models").join("acme_moe.ignis"));
        // The name says it: the same file under a `.ninfer` name is refused for
        // its missing sidecar, as before.
        let refused = operator(&one_file.replace("acme_moe.ignis", "acme_moe.ninfer")).expect_err("no sidecar").to_string();
        assert!(refused.contains("acme-moe") && refused.contains("sidecar") && refused.contains("acme_moe.ninfer.graft.json"), "{refused}");
    }
    /// A minimal valid diarizer entry, YAML.
    const DIARIZER_OPERATOR: &str = "models:
  - id: acme-diarizer
    repo: acme/diarizer
    revision: v1
    artifact: acme-diarizer.gguf
    kind: diarizer
    files:
      - { name: acme-diarizer.gguf, bytes: 20, sha256: abb1000000000000000000000000000000000000000000000000000000000002 }
";

    /// Spec speech/08 (Q118): `kind: diarizer` is one GGUF with no sidecar
    /// and no card class; a second file, a sidecar or another artifact is
    /// refused naming the entry.
    #[test]
    fn a_diarizer_entry_is_one_gguf_and_no_sidecar() {
        let catalog = operator(DIARIZER_OPERATOR).expect("a diarizer entry has no sidecar");
        let acme = catalog.entry("acme-diarizer").unwrap();
        assert_eq!(acme.kind, Some(ModelKind::Diarizer));
        assert!(acme.is_diarizer() && !acme.is_speech());
        assert_eq!(acme.card_class, None);
        assert!(!catalog.entry("acme-diarizer").unwrap().is_speech());
        for (from, to, says) in [
            ("acme-diarizer.gguf", "acme-diarizer.bin", vec!["acme-diarizer", "diarizer's `artifact`"]),
            (
                "      - { name: acme-diarizer.gguf,",
                "      - { name: acme-diarizer.gguf.graft.json, bytes: 5, sha256: 9c1e000000000000000000000000000000000000000000000000000000000003 }
      - { name: acme-diarizer.gguf,",
                vec!["acme-diarizer", "one GGUF"],
            ),
        ] {
            let text = DIARIZER_OPERATOR.replace(from, to);
            let error = operator(&text).expect_err(to).to_string();
            for want in says {
                assert!(error.contains(want), "{to}: {error} lacks {want}");
            }
        }
        let error = operator(&DIARIZER_OPERATOR.replace("kind: diarizer", "kind: image")).expect_err("image").to_string();
        assert!(error.contains("`speech` or `diarizer`"), "{error}");
        // The built-in diarizer, pin for pin: the F16 GGUF (spec speech/08, AC 2) on its own repo.
        let built_in: Vec<&CatalogEntry> = Catalog::built_in().entries().iter().filter(|entry| entry.is_diarizer()).collect();
        let [entry] = built_in.as_slice() else { panic!("one built-in diarizer: {built_in:?}") };
        assert_eq!(
            (entry.id.as_str(), entry.repo.as_str(), entry.revision.as_str(), entry.artifact.as_str(), entry.card_class, entry.generation),
            ("nemotron-3-diarization", "gpillon/Nemotron-3-Diarization-GGUF-ignis", "d46d59d03be709db18e223b6bf92e8c32d14f422", "Nemotron-3-Diarization-F16.gguf", None, None)
        );
        assert_eq!(entry.family(), Some(ModelFamily::Nemotron3Diarization), "its id is the family's own");
        let listed: Vec<(&str, u64, &str)> = entry.files.iter().map(|f| (f.name.as_str(), f.bytes, f.sha256.as_str())).collect();
        assert_eq!(listed, [("Nemotron-3-Diarization-F16.gguf", 198_805_760, "f7a80981d178be5d683aee225166bc03806aac2d9b629f42f418d4e5fd2c8623")]);
    }

    /// The invariants the rest of the server leans on, stated once more over
    /// the built-in catalog on their own.
    #[test]
    fn the_built_in_catalog_serves_the_default_id_and_the_flash_next_companion() {
        let catalog = Catalog::built_in();
        assert_eq!(catalog.entry(crate::config::DEFAULT_MODEL).map(|e| e.artifact.as_str()), Some("qwen3_8_27b_nvfp4full-v2.ninfer"));
        assert_eq!(catalog.entry("QWEN3.8-27B").map(|e| e.id.as_str()), Some("qwen3.8-27b"), "case-insensitive");
        assert!(catalog.entry("qwen3.8-27b-instruct").is_none());
        // `model download ignis-image-2.1-turbo` (spec image-model/05): the image
        // model resolves like the others, its container beside the sidecar the
        // loader verifies it against.
        let image = catalog.entry("Ignis-Image-2.1-Turbo").expect("the image model");
        assert_eq!(image.id, "ignis-image-2.1-turbo");
        assert_eq!(image.artifact, "ignis_image_2_1_turbo-v2.ninfer");
        assert_eq!(image.files.len(), 2);
        // The loader finds Flash-Next's companions beside the main container
        // under their fixed names, so the entry must land them under those
        // names: the MTP head and the vision encoder (ADR 0087).
        let flash = catalog.entry("qwen3.8-flash-next").expect("Flash-Next");
        for companion in [ignis_artifact::packer::MTP_ARTIFACT_FILE_NAME, ignis_artifact::packer::VISION_ARTIFACT_FILE_NAME] {
            assert!(flash.files.iter().any(|f| f.name == companion), "{companion}");
            assert!(flash.files.iter().any(|f| f.name == format!("{companion}.conversion.json")), "{companion}'s sidecar");
        }
        assert_eq!(flash.artifact, ignis_artifact::packer::ARTIFACT_FILE_NAME);
        assert_eq!(format!("{:.1}", flash.gib()), "68.2", "73.3 GB, the six files together");
        for entry in catalog.entries() {
            for file in &entry.files {
                assert!(plain_name(&file.name), "{}", file.name);
            }
        }
    }

    /// AC 2: an operator catalog adds its entries after the built-in ones,
    /// read as YAML or as JSON.
    #[test]
    fn an_operator_catalog_adds_its_entries_in_either_format() {
        let from_yaml = operator(OPERATOR).expect("valid");
        let json = serde_json::to_string(&Format::Yaml.read(OPERATOR).unwrap()).unwrap();
        let from_json = parse_operator(&json, Format::Json, "acme.catalog.json").expect("valid");
        assert_eq!(from_yaml, from_json);
        assert_eq!(from_yaml.ids(), ["qwen3.8-27b", "qwen3.8-27b-abliterated", "qwen3.8-flash-next", "ignis-image-2.1-turbo", "qwen3.8-27b-16g", "qwen3.8-27b-abliterated-16g", "swift-1.5-27b", "swift-1.5-27b-16g", "qwen3.8-27b-12g", "qwen3.8-27b-abliterated-12g", "qwen4-35b-a3b-trellis-3bpw", "qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b-abliterated-trellis-3bpw", "qwen4-35b-a3b-abliterated-nvfp4", "qwen3-asr-1.7b", "qwen3-asr-1.7b-q8", "qwen3-asr-0.6b", "nemotron-3-diarization", "acme-qwen3.8-27b-ft"]);
        let acme = from_yaml.entry("acme-qwen3.8-27b-ft").unwrap();
        assert_eq!(acme.layer, CatalogLayer::Operator);
        assert_eq!(acme.revision, "v1");
        assert_eq!(acme.artifact_path(Path::new("models")), Path::new("models").join("acme_ft.ninfer"));
        assert_eq!(acme.total_bytes(), 48_211 + 19_406_942_468);
    }

    /// AC 2: every refusal *The catalog file* lists, each naming the entry
    /// or the key it is about — the built-in-id collision and the non-plain
    /// file name among them.
    #[test]
    fn each_refusal_names_the_offending_entry_or_key() {
        let entry = "acme-qwen3.8-27b-ft";
        for (from, to, says) in [
            ("    revision: v1\n", "    revision: v1\n    mirror: x\n", vec!["`acme-qwen3.8-27b-ft`", "`mirror`"]),
            ("models:\n", "endpoint: x\nmodels:\n", vec!["`endpoint`"]),
            ("bytes: 48211,", "bytes: 48211, size: 1,", vec!["`size`", "acme_ft.ninfer.graft.json"]),
            ("id: acme-qwen3.8-27b-ft", "id: \"\"", vec!["entry 1", "`id`"]),
            ("id: acme-qwen3.8-27b-ft", "id: QWEN3.8-27B", vec!["`QWEN3.8-27B`", "built-in id `qwen3.8-27b`"]),
            ("id: acme-qwen3.8-27b-ft", "id: qwen3.8-flash-next", vec!["`qwen3.8-flash-next`", "built-in"]),
            ("repo: acme/qwen-ft-ninfer", "repo: acme-qwen-ft-ninfer", vec![entry, "`repo`", "<owner>/<name>"]),
            ("repo: acme/qwen-ft-ninfer", "repo: acme/qwen/ft", vec![entry, "`repo`"]),
            ("repo: acme/qwen-ft-ninfer", "repo: /qwen", vec![entry, "`repo`"]),
            ("revision: v1", "revision: \"\"", vec![entry, "`revision`"]),
            ("artifact: acme_ft.ninfer", "artifact: acme_other.ninfer", vec![entry, "`acme_other.ninfer`", "not among"]),
            ("acme_ft.ninfer.graft.json", "acme_ft.ninfer.notes.json", vec![entry, "sidecar", "acme_ft.ninfer.graft.json"]),
            ("sha256: 9c1e0", "sha256: 9C1E0", vec![entry, "`sha256`", "lowercase"]),
            ("sha256: abb1000000000000000000000000000000000000000000000000000000000002", "sha256: abb1", vec![entry, "`sha256`", "64"]),
            ("bytes: 48211", "bytes: 0", vec![entry, "`bytes` is 0"]),
            ("bytes: 48211", "bytes: lots", vec![entry, "`bytes`"]),
            // ADR 0064: a card class stated is one of the classes there
            // are.
            ("card_class: 32", "card_class: 48", vec![entry, "`card_class`", "12, 16, 24, 32, 96", "got 48"]),
            ("card_class: 32", "card_class: \"32\"", vec![entry, "`card_class`", "12, 16, 24, 32, 96"]),
            ("card_class: 32", "card_class: -16", vec![entry, "`card_class`"]),
            // ADR 0064: an alias is of one family, never the entry's own
            // id.
            ("card_class: 32", "card_class: 32\n    aliases: qwen3.8-27b", vec![entry, "`aliases` must be a list"]),
            ("card_class: 32", "card_class: 32\n    aliases: [acme-qwen3.8-27b-ft]", vec![entry, "own id"]),
            ("card_class: 32", "card_class: 32\n    aliases: [qwen3.8-27b, qwen3.8-flash-next]", vec![entry, "`qwen3.8-27b`", "`qwen3.8-flash-next`", "two model families"]),
            ("card_class: 32", "card_class: 32\n    aliases: [qwen3.8-27b, qwen3.8-27b]", vec![entry, "`qwen3.8-27b`", "twice"]),
        ] {
            assert!(OPERATOR.contains(from), "{from}");
            let text = OPERATOR.replacen(from, to, 1);
            let err = operator(&text).expect_err(&text).0;
            assert!(err.contains("acme.catalog.yaml"), "{err}");
            for said in says {
                assert!(err.contains(said), "{to:?}: `{said}` missing from: {err}");
            }
        }
    }

    /// ADR 0064: `family` is a model family's own id and agrees with what
    /// the entry's id and aliases say; an alias is a family's own id or
    /// another entry's served id, of the entry's own family, and an entry an
    /// alias involves is of a family the catalog tells. Each refusal names
    /// the entry.
    #[test]
    fn a_family_or_an_alias_that_does_not_hold_is_refused_naming_the_entry() {
        let entry = "`acme-qwen3.8-27b-ft`";
        for (to, says) in [
            // A `family` that is no family's own id.
            ("card_class: 32\n    family: qwen3.8-27b-abliterated", vec![entry, "`family`", "qwen3.8-27b-abliterated", "qwen3.8-27b, qwen3.8-flash-next"]),
            ("card_class: 32\n    family: Qwen3.8-27B", vec![entry, "`family`", "Qwen3.8-27B"]),
            ("card_class: 32\n    family: 27", vec![entry, "`family`"]),
            // A `family` contradicting an alias that is a family's own id.
            ("card_class: 32\n    family: qwen3.8-flash-next\n    aliases: [qwen3.8-27b]", vec![entry, "`family`", "`qwen3.8-27b`", "Qwen3.8-Flash-Next", "Qwen3.8-27B"]),
            // An alias naming an entry of another family: the built-in
            // abliterated 16 GB build is a Qwen3.8-27B by the `family` it
            // states. (The abliterated 27B's own id is that build's alias,
            // which no other entry may claim.)
            ("card_class: 32\n    family: qwen3.8-flash-next\n    aliases: [qwen3.8-27b-abliterated-16g]", vec![entry, "`qwen3.8-27b-abliterated-16g`", "Qwen3.8-27B", "Qwen3.8-Flash-Next", "one model family"]),
            // An alias naming neither a family nor an entry: ids match
            // exactly, as a request's `model` does.
            ("card_class: 32\n    family: qwen3.8-27b\n    aliases: [acme-nothing]", vec![entry, "`acme-nothing`", "no entry's"]),
            ("card_class: 32\n    family: qwen3.8-27b\n    aliases: [QWEN3.8-27B-ABLITERATED]", vec![entry, "`QWEN3.8-27B-ABLITERATED`", "no entry's"]),
            // An entry listing an alias, whose id and aliases name no family,
            // and that states none.
            ("card_class: 32\n    aliases: [qwen3.8-27b-abliterated-16g]", vec![entry, "`family`", "neither its id nor its aliases"]),
        ] {
            let text = OPERATOR.replacen("card_class: 32", to, 1);
            let err = operator(&text).expect_err(to).0;
            assert!(err.contains("acme.catalog.yaml"), "{err}");
            for said in says {
                assert!(err.contains(said), "{to:?}: `{said}` missing from: {err}");
            }
        }

        // An alias naming an entry whose family nothing states: the
        // operator's own 16 GB build answering to its fine-tune, whose id
        // names none.
        let sixteen = OPERATOR
            .strip_prefix("models:\n")
            .unwrap()
            .replacen("id: acme-qwen3.8-27b-ft", "id: acme-qwen3.8-27b-ft-16g", 1)
            .replacen("card_class: 32", "card_class: 16\n    family: qwen3.8-27b\n    aliases: [acme-qwen3.8-27b-ft]", 1)
            .replace("acme_ft.ninfer", "acme_ft_16g.ninfer");
        let pair = format!("{OPERATOR}{sixteen}");
        let err = operator(&pair).unwrap_err().0;
        for said in ["acme.catalog.yaml", "`acme-qwen3.8-27b-ft-16g`", "alias `acme-qwen3.8-27b-ft`", "`family`"] {
            assert!(err.contains(said), "`{said}` missing from: {err}");
        }
        // Stated, the pair holds: the fine-tune's id is served by its 16 GB
        // build on a 16 GB card.
        let pair = operator(&pair.replacen("card_class: 32", "card_class: 32\n    family: qwen3.8-27b", 1)).expect("an alias of the operator's own entry");
        assert_eq!(resolved(&pair, "acme-qwen3.8-27b-ft", Some(&on(CardClass::Gb16))), Ok("acme-qwen3.8-27b-ft-16g"));
        assert_eq!(resolved(&pair, "acme-qwen3.8-27b-ft", Some(&on(CardClass::Gb32))), Ok("acme-qwen3.8-27b-ft"));

        // A `family` contradicting the entry's own id, a family's own id (a
        // built-in id, so read as the built-in layer).
        let text = OPERATOR.replacen("acme-qwen3.8-27b-ft", "qwen3.8-flash-next", 1).replacen("card_class: 32", "card_class: 32\n    family: qwen3.8-27b", 1);
        let err = parse(&Format::Yaml.read(&text).unwrap(), "test", CatalogLayer::BuiltIn).unwrap_err().0;
        for said in ["`qwen3.8-flash-next`", "`family`", "Qwen3.8-27B", "Qwen3.8-Flash-Next"] {
            assert!(err.contains(said), "`{said}` missing from: {err}");
        }
    }

    /// ADR 0064: a catalog written before `family` existed loads unchanged:
    /// an entry no alias involves, and one whose alias is a family's own id,
    /// state none and need none.
    #[test]
    fn an_operator_catalog_without_family_loads_unchanged() {
        let catalog = operator(OPERATOR).expect("an entry no alias involves");
        let acme = catalog.entry("acme-qwen3.8-27b-ft").unwrap();
        assert_eq!((acme.family, acme.family()), (None, None));
        let (_, entries) = SIXTEEN.split_once("models:\n").unwrap();
        let first = entries.split("\n  - ").next().unwrap();
        assert!(!first.contains("family:"), "{first}");
        let catalog = sixteen_over_thirty_two(&format!("models:\n{first}\n")).expect("an alias that is the family's own id");
        let sixteen = catalog.entry("qwen3.8-27b-16g").unwrap();
        assert_eq!((sixteen.family, sixteen.family()), (None, Some(ModelFamily::Qwen38_27b)));
        assert_eq!(resolved(&catalog, "qwen3.8-27b", Some(&on(CardClass::Gb16))), Ok("qwen3.8-27b-16g"));
    }

    /// ADR 0078: an entry may state its `license`, as an `id` and a `url`; a
    /// `license` without either is refused naming the entry, and an operator
    /// catalog that states none loads unchanged.
    #[test]
    fn an_operator_entry_may_state_a_license_and_one_missing_a_part_is_refused() {
        let stated = OPERATOR.replacen(
            "    card_class: 32
",
            "    card_class: 32
    license: { id: acme-1.0, url: \"https://acme.example/LICENSE\" }
",
            1,
        );
        let catalog = operator(&stated).expect("a license of both parts");
        let license = catalog.entry("acme-qwen3.8-27b-ft").unwrap().license.as_ref().expect("stated");
        assert_eq!((license.id.as_str(), license.url.as_str()), ("acme-1.0", "https://acme.example/LICENSE"));
        assert_eq!(operator(OPERATOR).unwrap().entry("acme-qwen3.8-27b-ft").unwrap().license, None);
        for (license, says) in [
            ("{ url: \"https://acme.example/LICENSE\" }", "`id`"),
            ("{ id: acme-1.0 }", "`url`"),
            ("{ id: \"\", url: x }", "`id`"),
            ("{ id: acme-1.0, url: x, text: y }", "`text`"),
            ("acme-1.0", "`license`"),
        ] {
            let text = OPERATOR.replacen("    card_class: 32
", &format!("    card_class: 32
    license: {license}
"), 1);
            let err = operator(&text).expect_err(&text).0;
            for said in ["acme-qwen3.8-27b-ft", "`license`", says] {
                assert!(err.contains(said), "{license}: `{said}` missing from: {err}");
            }
        }
    }

    /// ADR 0078: every built-in entry states its license, pinned here; the
    /// identifier is the card's at the pinned revision, the link the license
    /// file in the entry's repo at that revision when the repo holds one, else
    /// the license's canonical text.
    #[test]
    fn every_built_in_entry_states_its_license() {
        let pinned = [
            ("qwen3.8-27b", "apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0"),
            ("qwen3.8-27b-abliterated", "apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0"),
            ("qwen3.8-flash-next", "qwen-community-1.0", "https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis/blob/6457921d4e2d4869452b373053b0374381046ba2/LICENSE"),
            ("ignis-image-2.1-turbo", "qwen-research", "https://huggingface.co/gpillon/ignis-image-2.1-turbo/blob/d6912417aa47320cd71c78e19d99872faa5cb63b/LICENSE"),
            ("qwen3.8-27b-16g", "apache-2.0", "https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-ignis/blob/f5bbd2cc14c9ca573ef5553c100ac69410f1fe58/LICENSE"),
            ("qwen3.8-27b-abliterated-16g", "apache-2.0", "https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis/blob/94a8bfc0f47ce86403f274be03e2c0f79500727c/LICENSE"),
            ("swift-1.5-27b", "swift-open-license-1.0", "https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis/blob/890d5744d116caff2ee6746285bf839da175a63e/LICENSE"),
            ("swift-1.5-27b-16g", "swift-open-license-1.0", "https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis/blob/3fe94555a30b3df89a283bf61338281243642166/LICENSE"),
            ("qwen3.8-27b-12g", "apache-2.0", "https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis/blob/15333a0829f055e7ee25d6d5ef84fd8d521518c6/LICENSE"),
            ("qwen3.8-27b-abliterated-12g", "apache-2.0", "https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis/blob/e8c856577476cedd7a0b762e8a13512bb4a2c089/LICENSE"),
            ("qwen4-35b-a3b-trellis-3bpw", "apache-2.0", "https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis/blob/59fecd8826976b7a88173226a415eccaf77d738f/LICENSE"),
            ("qwen4-35b-a3b-nvfp4", "apache-2.0", concat!("https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis/blob/", qwen4_nvfp4_revision!(), "/LICENSE")),
            (
                "qwen4-35b-a3b-abliterated-trellis-3bpw",
                "apache-2.0",
                concat!("https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis/blob/", qwen4_abliterated_revision!(), "/LICENSE"),
            ),
            (
                "qwen4-35b-a3b-abliterated-nvfp4",
                "apache-2.0",
                concat!("https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis/blob/", qwen4_abliterated_nvfp4_revision!(), "/LICENSE"),
            ),
            ("qwen3-asr-1.7b", "apache-2.0", "https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis/blob/f8a5263e398c1b3606abedc6b9c74dcbced9f93f/LICENSE"),
            ("qwen3-asr-1.7b-q8", "apache-2.0", "https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis/blob/f8a5263e398c1b3606abedc6b9c74dcbced9f93f/LICENSE"),
            ("qwen3-asr-0.6b", "apache-2.0", "https://huggingface.co/gpillon/Qwen3-ASR-0.6B-GGUF-ignis/blob/af02916ea7a532a667a907c2a163b16a8c04b433/LICENSE"),
            ("nemotron-3-diarization", "openmdw-1.1", "https://huggingface.co/gpillon/Nemotron-3-Diarization-GGUF-ignis/blob/d46d59d03be709db18e223b6bf92e8c32d14f422/LICENSE"),
        ];
        let entries = BUILT_IN_CATALOG.entries();
        assert_eq!(entries.len(), pinned.len());
        for (entry, (id, license, url)) in entries.iter().zip(pinned) {
            assert_eq!(entry.id, id);
            let stated = entry.license.as_ref().unwrap_or_else(|| panic!("{id}: every built-in entry states its license"));
            assert_eq!((stated.id.as_str(), stated.url.as_str()), (license, url), "{id}");
            // A link into the entry's own repo pins the revision the entry states.
            let own = format!("https://huggingface.co/{}/", entry.repo);
            if stated.url.starts_with(&own) {
                assert_eq!(stated.url, format!("{own}blob/{}/LICENSE", entry.revision), "{id}: the LICENSE at the entry's revision");
            }
        }
    }

    /// A built-in entry that states no license is refused at parse.
    #[test]
    fn a_built_in_entry_without_a_license_is_refused() {
        let text = OPERATOR;
        let document = Format::Yaml.read(text).unwrap();
        let err = parse(&document, "built into this binary", CatalogLayer::BuiltIn).expect_err("no license").0;
        assert!(err.contains("acme-qwen3.8-27b-ft") && err.contains("`license`"), "{err}");
        assert!(parse(&document, "x", CatalogLayer::Operator).is_ok());
    }

    #[test]
    fn a_duplicate_id_is_refused_case_insensitively_within_the_file() {
        let body = OPERATOR.strip_prefix("models:\n").unwrap();
        let twice = format!("{OPERATOR}{}", body.replacen("acme-qwen3.8-27b-ft", "ACME-Qwen3.8-27B-FT", 1));
        let err = operator(&twice).unwrap_err().0;
        assert!(err.contains("entry 2 (`ACME-Qwen3.8-27B-FT`)") && err.contains("`acme-qwen3.8-27b-ft`"), "{err}");
    }

    /// ADR 0064: an entry states the smallest card class it loads on
    /// and may list the ids it also answers to; the family the catalog can
    /// tell is the one whose own id it is or answers to, or the one it
    /// states (ADR 0064), and no other — the rest is the artifact's header's
    /// (ADR 0047).
    #[test]
    fn an_entry_states_its_card_class_and_may_list_aliases() {
        use ignis_core::compute::ModelFamily;

        let catalog = sixteen_over_thirty_two(SIXTEEN).expect("valid");
        let sixteen = catalog.entry("qwen3.8-27b-16g").expect("listed");
        assert_eq!(sixteen.card_class, Some(CardClass::Gb16));
        assert_eq!(sixteen.aliases, ["qwen3.8-27b"]);
        assert_eq!(sixteen.layer, CatalogLayer::Operator);
        assert_eq!(sixteen.family(), Some(ModelFamily::Qwen38_27b), "the family whose own id it answers to");
        assert_eq!(catalog.entry("qwen3.8-27b").unwrap().family(), Some(ModelFamily::Qwen38_27b));
        assert_eq!(catalog.entry("ignis-image-2.1-turbo").unwrap().family(), Some(ModelFamily::QwenImage21));
        let abliterated = catalog.entry("qwen3.8-27b-abliterated").unwrap();
        assert_eq!((abliterated.family, abliterated.family()), (Some(ModelFamily::Qwen38_27b), Some(ModelFamily::Qwen38_27b)), "its id names none: it states it (ADR 0064)");
        assert_eq!((sixteen.family, catalog.entry("qwen3.8-27b").unwrap().family), (None, None), "their ids and aliases say it: they state none");
        let json = serde_json::to_string(&Format::Yaml.read(SIXTEEN).unwrap()).unwrap();
        assert_eq!(parse_operator_over(&thirty_two(), &json, Format::Json, "acme.json").unwrap(), catalog);
        let built_in = Catalog::built_in().entry("qwen3.8-27b-16g").expect("the built-in 16 GB 27B");
        assert_eq!((built_in.card_class, built_in.aliases.as_slice(), built_in.layer), (Some(CardClass::Gb16), &["qwen3.8-27b".to_owned()][..], CatalogLayer::BuiltIn));
        assert_eq!(built_in.family(), Some(ModelFamily::Qwen38_27b));
    }

    /// GitHub #480: `card_class: 24` names the 24 GB class, the RTX 3090's and
    /// RTX 4090's: an operator entry stating it is above a 16 GB card and fits
    /// a 24 GB one and every larger one.
    #[test]
    fn an_operator_entry_may_state_the_24gb_class() {
        use CardClass::*;
        let catalog = operator(&OPERATOR.replacen("card_class: 32", "card_class: 24", 1)).expect("24 is a card class");
        let id = "acme-qwen3.8-27b-ft";
        assert_eq!(catalog.entry(id).unwrap().card_class, Some(Gb24));
        let refusal = catalog.refusal_on(id, Some(&on(Gb16))).expect("above a 16 GB card");
        assert!(refusal.to_string().contains("needs a 24 GB card or larger"), "{refusal}");
        for card in [Gb24, Gb32, Gb96] {
            assert_eq!(catalog.refusal_on(id, Some(&on(card))), None, "{card}");
        }
    }

    /// ADR 0064: `card_class` is optional, by one rule — an
    /// entry that states none is never refused by class, as its own id or
    /// answering to an alias; the VRAM plan's refusal still guards it. So an
    /// operator catalog written before card classes still starts.
    #[test]
    fn an_entry_that_states_no_card_class_is_never_refused_by_class() {
        use CardClass::*;
        let catalog = operator(&OPERATOR.replacen("    card_class: 32\n", "", 1)).expect("a catalog from before card classes");
        let acme = catalog.entry("acme-qwen3.8-27b-ft").unwrap();
        assert_eq!(acme.card_class, None);
        for card in [Some(&on(Gb16)), Some(&on(Gb32)), None] {
            assert_eq!(catalog.refusal_on(&acme.id, card), None, "{card:?}");
            assert_eq!(resolved(&catalog, &acme.id, card), Ok(acme.id.as_str()), "{card:?}");
        }
        let classless = sixteen_over_thirty_two(&SIXTEEN.replacen("    card_class: 16\n", "", 1)).unwrap();
        assert_eq!(resolved(&classless, "qwen3.8-27b", Some(&on(Gb16))), Ok("qwen3.8-27b-16g"), "it answers to its alias on any card");
    }

    /// ADR 0064: an alias resolves only within one model family — an
    /// entry whose own id is a family's may not answer to another's.
    #[test]
    fn an_alias_of_another_family_than_the_entrys_own_id_is_refused() {
        let text = OPERATOR.replacen("acme-qwen3.8-27b-ft", "qwen3.8-flash-next", 1).replacen("card_class: 32", "card_class: 32\n    aliases: [qwen3.8-27b]", 1);
        let err = parse(&Format::Yaml.read(&text).unwrap(), "test", CatalogLayer::BuiltIn).unwrap_err().0;
        assert!(err.contains("`qwen3.8-flash-next`") && err.contains("`qwen3.8-27b`") && err.contains("one model family"), "{err}");
    }

    /// ADR 0064, ADR 0098: an id answers for one entry of each card class,
    /// or which one served it would be the catalog's order — two of one class
    /// neither of which is the class default are refused within a file. Two of different classes both answer to it,
    /// the larger one where both fit, the smaller one below it.
    #[test]
    fn an_alias_two_entries_of_one_class_claim_is_refused() {
        let (_, body) = SIXTEEN.split_once("models:\n").unwrap();
        let first = body.split("\n  - ").next().unwrap();
        let twice = format!("{SIXTEEN}\n{}\n", first.replacen("id: qwen3.8-27b-16g", "id: acme-27b-16g", 1));
        let err = sixteen_over_thirty_two(&twice).unwrap_err().0;
        assert!(
            err.contains("acme.catalog.yaml") && err.contains("`acme-27b-16g`") && err.contains("`qwen3.8-27b-16g`") && err.contains("alias `qwen3.8-27b`") && err.contains("the 16 GB class"),
            "{err}"
        );
        let twelve = first.replacen("id: qwen3.8-27b-16g", "id: acme-27b-12g", 1).replacen("card_class: 16", "card_class: 12", 1).replace("q16.ninfer", "q12.ninfer");
        let catalog = sixteen_over_thirty_two(&format!("models:\n{twelve}\n{body}")).expect("two classes, one entry each");
        assert_eq!(resolved(&catalog, "qwen3.8-27b", Some(&on(CardClass::Gb16))), Ok("qwen3.8-27b-16g"));
        assert_eq!(resolved(&catalog, "qwen3.8-27b", Some(&on(CardClass::Gb12))), Ok("acme-27b-12g"));
    }

    /// ADR 0064 across the two layers: an operator entry claiming an alias
    /// a built-in entry claims is refused by the check over the merged
    /// catalog, each file being valid on its own, of whatever class it is
    /// (ADR 0098: the per-class rule holds within a layer); an operator entry
    /// reusing the built-in 16 GB 27B's id is refused as any built-in id is.
    #[test]
    fn an_alias_a_built_in_entry_claims_is_refused_to_an_operator_entry() {
        for class in ["12", "16", "24"] {
            let claiming = SIXTEEN.replacen("id: qwen3.8-27b-16g", "id: acme-27b-16g", 1).replacen("card_class: 16", &format!("card_class: {class}"), 1);
            let err = operator(&claiming).unwrap_err().0;
            assert!(err.contains("acme.catalog.yaml") && err.contains("entry `acme-27b-16g`: alias `qwen3.8-27b` is already `qwen3.8-27b-16g`'s, a built-in entry"), "{class}: {err}");
        }
        assert!(operator(SIXTEEN).unwrap_err().0.contains("reuses the built-in id `qwen3.8-27b-16g`"));
        let joined = operator(OPERATOR).expect("an entry claiming no alias joins");
        assert_eq!(joined.ids().last(), Some(&"acme-qwen3.8-27b-ft"));
        assert!(joined.ids().contains(&"qwen3.8-27b-16g"));
        // A built-in id no built-in entry answers to is the operator's to
        // claim: a Flash-Next build of a smaller class serves it there.
        let flash = OPERATOR.replacen("id: acme-qwen3.8-27b-ft", "id: acme-flash-next-24g", 1).replacen("card_class: 32", "card_class: 24\n    aliases: [qwen3.8-flash-next]", 1);
        let flash = operator(&flash).expect("an alias no built-in entry claims");
        assert_eq!(resolved(&flash, "qwen3.8-flash-next", Some(&on(CardClass::Gb24))), Ok("acme-flash-next-24g"));
        assert_eq!(resolved(&flash, "qwen3.8-flash-next", Some(&on(CardClass::Gb32))), Ok("qwen3.8-flash-next"));
    }

    /// The class-aware step's answer, as the id that serves `id` on a card
    /// of class `card` or the refusal's words.
    fn resolved<'a>(catalog: &'a Catalog, id: &'a str, card: Option<&CardReading>) -> Result<&'a str, String> {
        match catalog.answering(id, card) {
            Ok(Some(entry)) => Ok(entry.id.as_str()),
            Ok(None) => Ok(id),
            Err(refusal) => Err(refusal.to_string()),
        }
    }

    /// Spec 27b-16gb/04 §6: an id whose own entry fits the card is served by
    /// it — on its class and on every larger one.
    #[test]
    fn an_id_resolves_to_its_own_entry_when_the_card_class_fits() {
        use CardClass::*;
        let catalog = Catalog::built_in();
        for (id, card) in [("qwen3.8-27b", Gb32), ("qwen3.8-27b", Gb96), ("qwen3.8-flash-next", Gb32), ("ignis-image-2.1-turbo", Gb96), ("qwen3.8-27b-16g", Gb16), ("qwen3.8-27b-16g", Gb32), ("qwen3.8-27b-abliterated", Gb32), ("qwen3.8-27b-abliterated-16g", Gb16), ("swift-1.5-27b", Gb32), ("swift-1.5-27b", Gb96), ("swift-1.5-27b-16g", Gb16), ("swift-1.5-27b-16g", Gb32), ("qwen3.8-27b-16g", Gb24), ("qwen3.8-27b-abliterated-16g", Gb24), ("swift-1.5-27b-16g", Gb24), ("qwen3.8-27b-12g", Gb12), ("qwen3.8-27b-12g", Gb16), ("qwen3.8-27b-12g", Gb32), ("qwen3.8-27b-abliterated-12g", Gb12), ("qwen3.8-27b-abliterated-12g", Gb16), ("qwen3.8-27b-abliterated-12g", Gb32)] {
            assert_eq!(catalog.refusal_on(id, Some(&on(card))), None, "{id} on {card}");
            assert_eq!(catalog.answering(id, Some(&on(card))), Ok(None), "{id} on {card}: it stands as it is");
        }
    }

    /// ADR 0064: on a card below the id's own entry, the entry of its
    /// family that answers to it, and fits, serves it — each id its own
    /// answering entry: the 27B's default id the 16 GB 27B, the uncensored
    /// variant's its 16 GB build (ADR 0064), Swift 1.5's its own (GitHub #473);
    /// on a 16 GB card and on a 24 GB one (GitHub #480), which no built-in
    /// entry states.
    #[test]
    fn an_id_above_the_card_class_resolves_to_the_entry_that_answers_to_it() {
        let catalog = Catalog::built_in();
        for card in [CardClass::Gb16, CardClass::Gb24] {
            for (id, answering) in [("qwen3.8-27b", "qwen3.8-27b-16g"), ("qwen3.8-27b-abliterated", "qwen3.8-27b-abliterated-16g"), ("swift-1.5-27b", "swift-1.5-27b-16g")] {
                assert_eq!(resolved(&catalog, id, Some(&on(card))), Ok(answering), "{card}");
                assert!(catalog.refusal_on(id, Some(&on(card))).is_some(), "{id}: its own entry is still above the {card} class");
            }
        }
    }

    /// ADR 0064: with no entry answering to it, the id is refused naming
    /// its entry's class and the card's — the 27B's default id on a 16 GB
    /// card in a catalog without the 16 GB 27B.
    #[test]
    fn an_id_above_the_card_class_with_no_entry_answering_to_it_is_refused_naming_both_classes() {
        let err = resolved(&thirty_two(), "qwen3.8-27b", Some(&on(CardClass::Gb16))).unwrap_err();
        assert!(err.contains("qwen3.8-27b") && err.contains("32 GB") && err.contains("16 GB"), "{err}");
        let said = "ignis-image-2.1-turbo needs a 32 GB card or larger (its catalog entry's card_class), and this card is of the 16 GB class";
        let refused = |refusal: CardRefusal| (refusal.code(), refusal.to_string());
        let card = on(CardClass::Gb16);
        assert_eq!(Catalog::built_in().answering("ignis-image-2.1-turbo", Some(&card)).map_err(refused), Err(("model_above_card_class", said.to_owned())));
        assert_eq!(Catalog::built_in().refusal_on("ignis-image-2.1-turbo", Some(&card)).map(refused), Some(("model_above_card_class", said.to_owned())));
    }

    /// Spec #630 (GitHub #638): on a card below 14 GiB, the 12 GB class, the
    /// 27B's id is served by `qwen3.8-27b-12g`, the class's own entry, which
    /// stands as it is there; each 16 GB entry is refused by name, and so is
    /// Swift 1.5's id, which only a 16 GB entry answers to. The listing says
    /// which entry serves the 27B's id, and none for a 16 GB entry. An RTX 30
    /// or 40 card of 12 GB is the class
    /// too: the entry states no generation. A start on that card loads an
    /// artifact named by its path, which the catalog does not judge.
    #[test]
    fn on_a_12gb_card_the_27bs_id_is_served_by_the_12gb_entry_and_a_16gb_entry_is_refused_by_name() {
        let catalog = Catalog::built_in();
        let refused = |refusal: CardRefusal| (refusal.code(), refusal.to_string());
        for card in twelve_gb_cards() {
            assert_eq!(card.class(), Some(CardClass::Gb12), "{}", card.name);
            let card = Some(&card);
            assert_eq!(resolved(catalog, "qwen3.8-27b", card), Ok("qwen3.8-27b-12g"), "{card:?}");
            assert_eq!(catalog.answering("qwen3.8-27b-12g", card), Ok(None), "{card:?}: it stands as it is");
            let unavailable = catalog.unavailable("qwen3.8-27b", card).expect("its own entry is above the class");
            assert_eq!(unavailable.served_by.as_deref(), Some("qwen3.8-27b-12g"), "{unavailable}");
            assert!(unavailable.to_string().ends_with("; a request naming it is served by qwen3.8-27b-12g"), "{unavailable}");
            for id in ["qwen3.8-27b-16g", "qwen3.8-27b-abliterated-16g", "swift-1.5-27b-16g"] {
                let said = format!("{id} needs a 16 GB card or larger (its catalog entry's card_class), and this card is of the 12 GB class");
                assert_eq!(catalog.answering(id, card).map_err(refused), Err(("model_above_card_class", said.clone())), "{card:?}");
                assert_eq!(catalog.unavailable(id, card).map(|unavailable| (unavailable.to_string(), unavailable.served_by)), Some((said, None)));
            }
        }
        let card = on(CardClass::Gb12);
        let twelve = catalog.entry("qwen3.8-27b-12g").unwrap();
        assert_eq!(catalog.alias_holds("qwen3.8-27b", twelve, Some(ModelFamily::Qwen38_27b), Some(&card)), Ok(()));
        let other = catalog.alias_holds("qwen3.8-27b", twelve, Some(ModelFamily::FlashNext), Some(&card)).unwrap_err().to_string();
        assert!(other.contains("qwen3.8-27b-12g lists it as an alias") && other.contains("one model family"), "{other}");
        let err = resolved(catalog, "swift-1.5-27b", Some(&card)).unwrap_err();
        assert!(err.starts_with("swift-1.5-27b needs a 32 GB card") && err.ends_with("this card is of the 12 GB class"), "{err}");
        assert_eq!(catalog.refusal_on("some-other-model", Some(&card)), None, "an artifact the catalog has no entry for");
    }

    /// Spec #701 (GitHub #706, ADR 0064, ADR 0098): on a 12 GB card of each
    /// generation the uncensored variant's id is served by
    /// `qwen3.8-27b-abliterated-12g`, which stands as it is there, and the
    /// listing names it as the entry that serves the 32 GB entry's id; the
    /// 16 GB build is still refused by name, served by none. Its artifact
    /// must be of the 27B's family by its header, else the alias is refused
    /// naming both families.
    #[test]
    fn on_a_12gb_card_the_uncensored_variants_id_is_served_by_its_12gb_build() {
        let catalog = Catalog::built_in();
        let entry = catalog.entry("qwen3.8-27b-abliterated-12g").expect("listed");
        assert_eq!((entry.card_class, entry.family, entry.aliases.as_slice()), (Some(CardClass::Gb12), Some(ModelFamily::Qwen38_27b), &["qwen3.8-27b-abliterated".to_owned()][..]));
        for card in twelve_gb_cards() {
            assert_eq!(card.class(), Some(CardClass::Gb12), "{}", card.name);
            let card = Some(&card);
            assert_eq!(resolved(catalog, "qwen3.8-27b-abliterated", card), Ok("qwen3.8-27b-abliterated-12g"), "{card:?}");
            assert_eq!(catalog.answering("qwen3.8-27b-abliterated-12g", card), Ok(None), "{card:?}: it stands as it is");
            let unavailable = catalog.unavailable("qwen3.8-27b-abliterated", card).expect("its own entry is above the class");
            assert_eq!(unavailable.served_by.as_deref(), Some("qwen3.8-27b-abliterated-12g"), "{unavailable}");
            assert!(unavailable.to_string().ends_with("; a request naming it is served by qwen3.8-27b-abliterated-12g"), "{unavailable}");
            assert_eq!(catalog.unavailable("qwen3.8-27b-abliterated-16g", card).map(|unavailable| unavailable.served_by), Some(None), "{card:?}");
        }
        let card = on(CardClass::Gb12);
        assert_eq!(catalog.alias_holds("qwen3.8-27b-abliterated", entry, Some(ModelFamily::Qwen38_27b), Some(&card)), Ok(()));
        let other = catalog.alias_holds("qwen3.8-27b-abliterated", entry, Some(ModelFamily::FlashNext), Some(&card)).unwrap_err().to_string();
        for named in ["qwen3.8-27b-abliterated needs a 32 GB card", "12 GB class", "qwen3.8-27b-abliterated-12g lists it as an alias", "one model family"] {
            assert!(other.contains(named), "{named}: {other}");
        }
    }

    /// Spec #630 (GitHub #638, ADR 0098): two entries answer to
    /// `qwen3.8-27b`, the 16 GB 27B and the 12 GB one, and where both fit the
    /// one of the larger class answers, whatever their order in the catalog:
    /// the 16 GB entry on a 16 or 24 GB card, an RTX 3090 or 4090 and an Ada
    /// card of no class, the 12 GB entry on a 12 GB card. On a 32 or 96 GB
    /// card the id is its own entry's, and on every class the 12 GB entry
    /// loads by its own id. The uncensored variant's id has its two builds
    /// answering to it the same way (spec #701, GitHub #706).
    #[test]
    fn of_the_entries_answering_to_an_id_the_one_of_the_largest_class_that_fits_answers() {
        use CardClass::*;
        let reversed = Catalog::from_entries(Catalog::built_in().entries().iter().rev().cloned().collect());
        for catalog in [Catalog::built_in(), &reversed] {
            for (id, twelve, sixteen) in [("qwen3.8-27b", "qwen3.8-27b-12g", "qwen3.8-27b-16g"), ("qwen3.8-27b-abliterated", "qwen3.8-27b-abliterated-12g", "qwen3.8-27b-abliterated-16g")] {
                let ada = reading(48 << 30, "NVIDIA RTX (Ada)", 8, 9);
                for (card, answering) in [(on(Gb12), twelve), (on(Gb16), sixteen), (on(Gb24), sixteen), (rtx_3090(), sixteen), (rtx_4090(), sixteen), (ada, sixteen)] {
                    assert_eq!(resolved(catalog, id, Some(&card)), Ok(answering), "{id} on {}", card.name);
                }
                for card in [on(Gb32), on(Gb96), rtx_5090()] {
                    assert_eq!(catalog.answering(id, Some(&card)), Ok(None), "{id} on {}: its own entry", card.name);
                }
                for card in [on(Gb12), on(Gb16), on(Gb24), on(Gb32), on(Gb96), rtx_3090(), rtx_4090(), rtx_5090()] {
                    assert_eq!(catalog.refusal_on(twelve, Some(&card)), None, "{twelve} on {}", card.name);
                    assert_eq!(catalog.answering(twelve, Some(&card)), Ok(None), "{twelve} on {}: by its own id", card.name);
                }
            }
        }
    }

    /// ADR 0064 on the artifact: the entry that answers to an alias must
    /// hold an artifact of the alias's family by its header (ADR 0047) —
    /// else the alias does not resolve, refused naming both families, and a
    /// header of no family is refused too. With no alias in play (the id's
    /// own entry fits) there is nothing to check.
    #[test]
    fn an_alias_resolves_only_to_an_artifact_of_its_family() {
        let catalog = Catalog::built_in();
        let sixteen = catalog.entry("qwen3.8-27b-16g").unwrap();
        let sixteen_gb = on(CardClass::Gb16);
        let card = Some(&sixteen_gb);
        assert_eq!(catalog.alias_holds("qwen3.8-27b", sixteen, Some(ModelFamily::Qwen38_27b), card), Ok(()));
        let refusal = catalog.alias_holds("qwen3.8-27b", sixteen, Some(ModelFamily::FlashNext), card).unwrap_err();
        assert_eq!(
            refusal.other_family,
            Some(OtherFamily { entry: "qwen3.8-27b-16g".to_owned(), artifact: Some(ModelFamily::FlashNext), alias_family: Some(ModelFamily::Qwen38_27b) })
        );
        let said = refusal.to_string();
        for named in ["qwen3.8-27b needs a 32 GB card", "16 GB class", "qwen3.8-27b-16g lists it as an alias", "Qwen3.8-Flash-Next", "Qwen3.8-27B", "one model family"] {
            assert!(said.contains(named), "{named}: {said}");
        }
        assert!(catalog.alias_holds("qwen3.8-27b", sixteen, None, card).unwrap_err().to_string().contains("artifact is no model family"));
        for card in [Some(&on(CardClass::Gb32)), None] {
            assert_eq!(catalog.alias_holds("qwen3.8-27b", sixteen, Some(ModelFamily::FlashNext), card), Ok(()), "{card:?}: no alias in play");
        }
    }

    /// ADR 0064: an alias may be another entry's served id of the same
    /// family, answered on a card below that entry's class. The built-in
    /// 16 GB build of the uncensored variant (GitHub #423) states the 27B's
    /// family and answers to `qwen3.8-27b-abliterated`, whose entry states it
    /// too, on a 16 GB card; on a 32 GB card, a 96 GB one or one of no known
    /// class the id is its own entry's.
    #[test]
    fn an_alias_may_be_another_entrys_served_id_of_the_same_family() {
        use CardClass::*;
        let catalog = Catalog::built_in();
        let entry = catalog.entry("qwen3.8-27b-abliterated-16g").expect("listed");
        assert_eq!((entry.card_class, entry.family, entry.aliases.as_slice()), (Some(Gb16), Some(ModelFamily::Qwen38_27b), &["qwen3.8-27b-abliterated".to_owned()][..]));
        assert_eq!(resolved(&catalog, "qwen3.8-27b-abliterated", Some(&on(Gb16))), Ok("qwen3.8-27b-abliterated-16g"));
        assert_eq!(resolved(&catalog, "qwen3.8-27b", Some(&on(Gb16))), Ok("qwen3.8-27b-16g"), "each id its own answering entry");
        for card in [Some(&on(Gb32)), Some(&on(Gb96)), None] {
            assert_eq!(catalog.answering("qwen3.8-27b-abliterated", card), Ok(None), "{card:?}: its own entry");
        }
    }

    /// ADR 0064 on the artifact: the alias's family is the one its entry
    /// states when its id names none, and the header stays the authority —
    /// the abliterated 16 GB build holding an artifact of another family does
    /// not answer to `qwen3.8-27b-abliterated`, refused naming both families.
    #[test]
    fn an_alias_of_a_stated_family_resolves_only_to_an_artifact_of_that_family() {
        let catalog = Catalog::built_in();
        let entry = catalog.entry("qwen3.8-27b-abliterated-16g").unwrap();
        let sixteen_gb = on(CardClass::Gb16);
        let card = Some(&sixteen_gb);
        assert_eq!(catalog.alias_holds("qwen3.8-27b-abliterated", entry, Some(ModelFamily::Qwen38_27b), card), Ok(()));
        let refusal = catalog.alias_holds("qwen3.8-27b-abliterated", entry, Some(ModelFamily::FlashNext), card).unwrap_err();
        let said = refusal.to_string();
        for named in [
            "qwen3.8-27b-abliterated needs a 32 GB card",
            "16 GB class",
            "qwen3.8-27b-abliterated-16g lists it as an alias",
            "its artifact is Qwen3.8-Flash-Next and qwen3.8-27b-abliterated is Qwen3.8-27B",
            "one model family",
        ] {
            assert!(said.contains(named), "{named}: {said}");
        }
        assert!(catalog.alias_holds("qwen3.8-27b-abliterated", entry, None, card).unwrap_err().to_string().contains("artifact is no model family"));
        assert_eq!(catalog.alias_holds("qwen3.8-27b-abliterated", entry, Some(ModelFamily::FlashNext), Some(&on(CardClass::Gb32))), Ok(()), "no alias in play");
    }

    /// ADR 0064: an entry answering to an alias never serves another
    /// family's id: on a 16 GB card, where the 27B's two 16 GB entries answer
    /// to their own aliases, Flash-Next's and the image model's are refused.
    #[test]
    fn an_alias_never_resolves_across_families() {
        let catalog = Catalog::built_in();
        for id in ["qwen3.8-flash-next", "ignis-image-2.1-turbo"] {
            let err = resolved(&catalog, id, Some(&on(CardClass::Gb16))).unwrap_err();
            assert!(err.contains(id) && err.contains("32 GB") && err.contains("16 GB"), "{err}");
        }
    }

    /// Spec #474, ADR 0079: an entry may state the oldest GPU generation it
    /// loads on, `ampere`, `ada` or `blackwell`; any other value is refused
    /// at parse, naming the entry. An operator catalog that states none still
    /// loads, and its entry is never refused by generation; one an operator
    /// entry states is honoured: above an older card, fitting its own and a
    /// newer one.
    #[test]
    fn an_entry_states_its_generation_and_any_other_value_is_refused_naming_the_entry() {
        for bad in ["generation: turing", "generation: Blackwell", "generation: 12", "generation: [ada]", "generation: \"\""] {
            let err = operator(&OPERATOR.replacen("card_class: 32", &format!("card_class: 32\n    {bad}"), 1)).expect_err(bad).0;
            for said in ["acme.catalog.yaml", "`acme-qwen3.8-27b-ft`", "`generation`", "ampere, ada, blackwell"] {
                assert!(err.contains(said), "{bad}: `{said}` missing from: {err}");
            }
        }
        let id = "acme-qwen3.8-27b-ft";
        let none = operator(OPERATOR).expect("a catalog written before `generation` loads");
        assert_eq!(none.entry(id).unwrap().generation, None);
        for (card, code) in [(rtx_3090(), Some("model_above_card_class")), (rtx_4090(), Some("model_above_card_class")), (on(CardClass::Gb32), None)] {
            assert_eq!(none.refusal_on(id, Some(&card)).map(|refusal| refusal.code()), code, "{}: its class alone", card.name);
        }

        let ada = operator(&OPERATOR.replacen("card_class: 32", "card_class: 24\n    generation: ada", 1)).expect("ada is a generation");
        assert_eq!(ada.entry(id).unwrap().generation, Some(GpuGeneration::Ada));
        let refusal = ada.refusal_on(id, Some(&rtx_3090())).expect("above an Ampere card");
        assert_eq!(refusal.code(), "model_above_gpu_generation");
        let said = refusal.to_string();
        assert!(!said.contains("card_class"), "the 24 GB class fits: {said}");
        assert!(said.starts_with("acme-qwen3.8-27b-ft needs a card of the Ada generation (RTX 40) or newer (its catalog entry's generation)"), "{said}");
        assert!(said.ends_with("this card, NVIDIA GeForce RTX 3090 (compute capability 8.6), is of the Ampere generation"), "{said}");
        for card in [rtx_4090(), on(CardClass::Gb24), on(CardClass::Gb96)] {
            assert_eq!(ada.refusal_on(id, Some(&card)), None, "{}", card.name);
        }
    }

    /// Spec #474 on an RTX 3090 and an RTX 4090 (24 GiB; 8.6 and 8.9): the
    /// 27B's, the uncensored variant's and Swift 1.5's ids are served by their
    /// 16 GB builds, which state no generation (Swift's since GitHub #529).
    /// Every Blackwell-only entry is refused `model_above_gpu_generation`,
    /// naming what it needs and the card — its name, compute capability and
    /// generation — and its class as well, which is above the card's too.
    #[test]
    fn on_an_rtx_3090_or_4090_the_blackwell_only_entries_are_refused_by_generation() {
        let catalog = Catalog::built_in();
        for (card, capability, generation) in [(rtx_3090(), "8.6", "Ampere"), (rtx_4090(), "8.9", "Ada")] {
            assert_eq!((card.class(), card.generation().map(|generation| generation.to_string())), (Some(CardClass::Gb24), Some(generation.to_owned())));
            let card = Some(&card);
            for (id, answering) in [
                ("qwen3.8-27b", "qwen3.8-27b-16g"),
                ("qwen3.8-27b-abliterated", "qwen3.8-27b-abliterated-16g"),
                ("swift-1.5-27b", "swift-1.5-27b-16g"),
            ] {
                assert_eq!(resolved(catalog, id, card), Ok(answering), "{generation}");
                assert_eq!(catalog.answering(answering, card), Ok(None), "{answering} on {generation}: it stands as it is");
            }
            for id in ["qwen3.8-27b", "qwen3.8-flash-next", "ignis-image-2.1-turbo", "swift-1.5-27b"] {
                let refusal = catalog.refusal_on(id, card).unwrap_or_else(|| panic!("{id} on {generation}"));
                assert_eq!(refusal.code(), "model_above_gpu_generation", "{id}");
                let said = refusal.to_string();
                let card_said = format!("this card, {} (compute capability {capability}), is of the {generation} generation and of the 24 GB class", card.unwrap().name);
                for named in [id, "needs a card of the Blackwell generation (RTX 50, RTX PRO) or newer (its catalog entry's generation) and a 32 GB card or larger", &card_said] {
                    assert!(said.contains(named), "{named}: {said}");
                }
            }
            for id in ["qwen3.8-flash-next", "ignis-image-2.1-turbo"] {
                assert_eq!(catalog.answering(id, card).map_err(|refusal| refusal.code()), Err("model_above_gpu_generation"), "{id} on {generation}");
            }
        }
    }

    /// GitHub #808, #862, #863: Qwen4-35B-A3B's trellis entry is its one
    /// `.ignis` file, of its own family, for the 12 GB class and every
    /// generation the release builds for (ADR 0079: opened before a run on an
    /// older card verified it), its class's default: a 12 and a 16 GB card of
    /// each generation, an RTX 3090, an RTX 4090, a 24 GB Blackwell card, an
    /// RTX 5090 and a 96 GB Blackwell card load it by its id, and the family's
    /// name answers with it on each card the NVFP4 file (spec #842) does not
    /// load on, below 32 GB or below Blackwell. No card of a class the
    /// release serves is refused it.
    #[test]
    fn qwen4_35b_a3b_is_one_ignis_file_a_12gb_card_of_every_generation_loads() {
        let catalog = Catalog::built_in();
        let entry = catalog.entry("qwen4-35b-a3b-trellis-3bpw").expect("built in");
        assert_eq!((entry.artifact.as_str(), entry.files.len(), entry.sidecar()), ("qwen4_35b_a3b.ignis", 1, None));
        assert_eq!((entry.family(), entry.kind, entry.aliases.as_slice(), entry.default), (Some(ModelFamily::Qwen4_35bA3b), None, &["qwen4-35b-a3b".to_owned()][..], true));
        assert!(catalog.entry("qwen4-35b-a3b").is_none() && catalog.is_family_name("qwen4-35b-a3b"), "the family's name is no entry's id");
        let license = entry.license.as_ref().map(|license| (license.id.as_str(), license.url.as_str()));
        let url = "https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis/blob/59fecd8826976b7a88173226a415eccaf77d738f/LICENSE";
        assert_eq!(license, Some(("apache-2.0", url)), "the LICENSE in its repo at the pinned revision");
        assert_eq!(format!("{:.1}", entry.gib()), "25.7", "27.6 GB, the guide's size");
        assert_eq!((entry.card_class, entry.generation), (Some(CardClass::Gb12), None), "the 12 GB class, no generation");
        let below_32 = qwen4_small_cards();
        let every = below_32.iter().cloned().chain([rtx_5090(), on(CardClass::Gb96)]);
        for card in every {
            assert_eq!(catalog.unavailable("qwen4-35b-a3b-trellis-3bpw", Some(&card)), None, "{}", card.name);
            assert_eq!(catalog.answering("qwen4-35b-a3b-trellis-3bpw", Some(&card)), Ok(None), "{}: by its id, where it loaded before", card.name);
        }
        for card in &below_32 {
            let by_name = catalog.answering("qwen4-35b-a3b", Some(card)).expect("fits").map(|entry| entry.id.as_str());
            assert_eq!(by_name, Some("qwen4-35b-a3b-trellis-3bpw"), "the family's name answers with the trellis file on {}", card.name);
        }
    }

    /// GitHub #863: a card of each class below 32 GB and of each generation the
    /// release builds for: the 12 GB cards (an RTX 50, an RTX 3060, an RTX
    /// 4070), a 16 GB card of each generation, an RTX 3090, an RTX 4090 and a
    /// 24 GB Blackwell card.
    fn qwen4_small_cards() -> Vec<CardReading> {
        let sixteen = [on(CardClass::Gb16), reading(16 << 30, "NVIDIA RTX (Ampere)", 8, 6), reading(16 << 30, "NVIDIA GeForce RTX 4080", 8, 9)];
        twelve_gb_cards().into_iter().chain(sixteen).chain([rtx_3090(), rtx_4090(), on(CardClass::Gb24)]).collect()
    }

    /// Every card Qwen4-35B-A3B's NVFP4 file is refused on, each with the code
    /// and the words of its refusal: the 24 and 16 GB classes by class, an RTX
    /// 3090 and an RTX 4090 by generation, and the 12 GB cards by class on
    /// Blackwell and by generation below it.
    fn qwen4_refusing_cards() -> Vec<(CardReading, &'static str, &'static str)> {
        let older = "needs a card of the Blackwell generation (RTX 50, RTX PRO) or newer (its catalog entry's generation)";
        let class = "needs a 32 GB card or larger (its catalog entry's card_class)";
        let mut cards: Vec<(CardReading, &str, &str)> = vec![
            (on(CardClass::Gb24), "model_above_card_class", class),
            (on(CardClass::Gb16), "model_above_card_class", class),
            (rtx_3090(), "model_above_gpu_generation", older),
            (rtx_4090(), "model_above_gpu_generation", older),
        ];
        cards.extend(twelve_gb_cards().into_iter().map(|card| match card.generation() {
            Some(GpuGeneration::Blackwell) => (card, "model_above_card_class", class),
            _ => (card, "model_above_gpu_generation", older),
        }));
        cards
    }

    /// Spec #842 (GitHub #851): Qwen4-35B-A3B's NVFP4 file is one `.ignis`
    /// file of its family, for the 32 GB class and the Blackwell generation,
    /// and the default of its class for the family's name: on an RTX 5090 and
    /// an RTX PRO 6000, and with no card read, `qwen4-35b-a3b` answers with it
    /// while the trellis file stays loadable by its id. Below Blackwell, and on
    /// a smaller class, the NVFP4 file is refused by its id, and the name
    /// answers with the trellis file, which loads on each of those cards
    /// (GitHub #863: 12 GB and up, any generation).
    #[test]
    fn qwen4_35b_a3bs_name_answers_with_the_nvfp4_file_on_32gb_blackwell_cards() {
        let catalog = Catalog::built_in();
        let entry = catalog.entry("qwen4-35b-a3b-nvfp4").expect("built in");
        assert_eq!((entry.artifact.as_str(), entry.files.len(), entry.sidecar()), ("qwen4_35b_a3b_nvfp4.ignis", 1, None));
        assert_eq!((entry.family(), entry.kind, entry.aliases.as_slice(), entry.default), (Some(ModelFamily::Qwen4_35bA3b), None, &["qwen4-35b-a3b".to_owned()][..], true));
        assert_eq!((entry.card_class, entry.generation), (Some(CardClass::Gb32), Some(GpuGeneration::Blackwell)));
        let license = entry.license.as_ref().map(|license| (license.id.as_str(), license.url.as_str()));
        let url = concat!("https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis/blob/", qwen4_nvfp4_revision!(), "/LICENSE");
        assert_eq!(license, Some(("apache-2.0", url)), "the LICENSE in its repo at the pinned revision");
        assert_eq!(format!("{:.1}", entry.gib()), "31.3", "33.6 GB, the guide's size");
        let named = |card: Option<&CardReading>| catalog.answering("qwen4-35b-a3b", card).map(|found| found.map(|entry| entry.id.as_str()));
        for card in [rtx_5090(), on(CardClass::Gb96)] {
            assert_eq!(named(Some(&card)), Ok(Some("qwen4-35b-a3b-nvfp4")), "the family's name on {}", card.name);
            assert_eq!(catalog.unavailable("qwen4-35b-a3b-nvfp4", Some(&card)), None, "{}", card.name);
            assert_eq!(catalog.answering("qwen4-35b-a3b-nvfp4", Some(&card)), Ok(None), "{}: by its own id", card.name);
        }
        assert_eq!(named(None), Ok(Some("qwen4-35b-a3b-nvfp4")), "no card read: the default of the largest class");
        for (card, code, says) in qwen4_refusing_cards() {
            let unavailable = catalog.unavailable("qwen4-35b-a3b-nvfp4", Some(&card)).unwrap_or_else(|| panic!("unavailable on {}", card.name));
            assert_eq!((unavailable.code(), unavailable.served_by.as_deref()), (code, None), "{}", card.name);
            assert!(unavailable.to_string().starts_with("qwen4-35b-a3b-nvfp4 ") && unavailable.to_string().contains(says), "{}: {unavailable}", card.name);
            // The family's name falls to the trellis file, which loads there.
            assert_eq!(named(Some(&card)), Ok(Some("qwen4-35b-a3b-trellis-3bpw")), "{}", card.name);
        }
    }

    /// An operator's two files of one fine-tune of Qwen4-35B-A3B, a trellis
    /// one for every card and an NVFP4 one for Blackwell cards of 32 GB, which
    /// share the name `acme-qwen4-ft`, no entry's id and no family's own.
    const VARIANT: &str = "models:
  - id: acme-qwen4-ft-trellis
    repo: acme/qwen4-ft-ignis
    revision: v1
    artifact: acme_qwen4_ft.ignis
    card_class: 12
    family: qwen4-35b-a3b
    aliases: [acme-qwen4-ft]
    default: true
    files:
      - { name: acme_qwen4_ft.ignis, bytes: 27645565444, sha256: 9c1e000000000000000000000000000000000000000000000000000000000003 }
  - id: acme-qwen4-ft-nvfp4
    repo: acme/qwen4-ft-nvfp4-ignis
    revision: v1
    artifact: acme_qwen4_ft_nvfp4.ignis
    card_class: 32
    generation: blackwell
    family: qwen4-35b-a3b
    aliases: [acme-qwen4-ft]
    default: true
    files:
      - { name: acme_qwen4_ft_nvfp4.ignis, bytes: 33640189339, sha256: abb1000000000000000000000000000000000000000000000000000000000004 }
";

    /// GitHub #962, #963 (ADR 0064): a variant's name, an id no entry has and
    /// no family's own, is answered as a family's name is. The entries of one
    /// family that list it, each its class's default, answer to it: the one of
    /// the largest class the card loads, and on a card of unknown generation
    /// the one that states none (#919). The answering entry's artifact is held
    /// to their family, as an alias's is.
    #[test]
    fn a_variants_name_is_answered_as_a_familys_name_is() {
        let catalog = operator(VARIANT).expect("two files of one variant");
        assert!(catalog.entry("acme-qwen4-ft").is_none() && catalog.is_family_name("acme-qwen4-ft"), "no entry's id, and a name entries answer to");
        let named = |card: Option<&CardReading>| catalog.answering("acme-qwen4-ft", card).map(|found| found.map(|entry| entry.id.as_str()));
        for card in [rtx_5090(), on(CardClass::Gb96)] {
            assert_eq!(named(Some(&card)), Ok(Some("acme-qwen4-ft-nvfp4")), "{}", card.name);
        }
        assert_eq!(named(None), Ok(Some("acme-qwen4-ft-nvfp4")), "no card read: the largest class");
        for (card, ..) in qwen4_refusing_cards() {
            assert_eq!(named(Some(&card)), Ok(Some("acme-qwen4-ft-trellis")), "{}", card.name);
        }
        let unknown = reading(32 << 30, "NVIDIA unknown generation", 10, 0);
        assert_eq!(named(Some(&unknown)), Ok(Some("acme-qwen4-ft-trellis")), "a card of unknown generation: the entry that states none");
        // A request naming it is served by whichever of its entries is loaded, and the family's own name
        // stays the built-in entries'.
        assert!(catalog.answers_to_family_name("acme-qwen4-ft-trellis", "acme-qwen4-ft") && catalog.answers_to_family_name("acme-qwen4-ft-nvfp4", "acme-qwen4-ft"));
        assert!(!catalog.answers_to_family_name("acme-qwen4-ft-trellis", "qwen4-35b-a3b") && !catalog.answers_to_family_name("qwen4-35b-a3b-nvfp4", "acme-qwen4-ft"));
        assert_eq!(catalog.answering("qwen4-35b-a3b", Some(&rtx_5090())).map(|found| found.map(|entry| entry.id.as_str())), Ok(Some("qwen4-35b-a3b-nvfp4")));
        // The artifact's header is the authority (ADR 0047): the name is of its entries' family.
        let trellis = catalog.entry("acme-qwen4-ft-trellis").unwrap();
        let sixteen = on(CardClass::Gb16);
        assert_eq!(catalog.alias_holds("acme-qwen4-ft", trellis, Some(ModelFamily::Qwen4_35bA3b), Some(&sixteen)), Ok(()));
        let refusal = catalog.alias_holds("acme-qwen4-ft", trellis, Some(ModelFamily::FlashNext), Some(&sixteen)).unwrap_err().to_string();
        assert!(refusal.contains("its artifact is Qwen3.8-Flash-Next and acme-qwen4-ft is Qwen4-35B-A3B"), "{refusal}");
        // A card that loads neither: refused under the name, by what the entry that asks least needs.
        let from_sixteen = operator(&VARIANT.replacen("card_class: 12", "card_class: 16", 1)).expect("a trellis file for 16 GB");
        let refused = from_sixteen.answering("acme-qwen4-ft", Some(&on(CardClass::Gb12))).unwrap_err().to_string();
        assert!(refused.starts_with("acme-qwen4-ft needs a 16 GB card"), "{refused}");
    }

    /// GitHub #962: a name no entry has is one its entries mean. An alias that
    /// is no family's own id and no entry's served id is refused unless its
    /// entry states `default: true`, so a misspelt served id still is; and
    /// the entries sharing such a name are of one family.
    #[test]
    fn a_variants_name_needs_its_entries_default_and_one_family() {
        let undeclared = VARIANT.replacen("    default: true\n", "", 1);
        let err = operator(&undeclared).unwrap_err().0;
        for said in ["acme.catalog.yaml", "`acme-qwen4-ft-trellis`", "alias `acme-qwen4-ft`", "no entry's served id", "`default: true`"] {
            assert!(err.contains(said), "`{said}` missing from: {err}");
        }
        let two_families = VARIANT.replacen("generation: blackwell\n    family: qwen4-35b-a3b", "generation: blackwell\n    family: qwen3.8-flash-next", 1);
        let err = operator(&two_families).unwrap_err().0;
        for said in ["acme.catalog.yaml", "alias `acme-qwen4-ft`", "`acme-qwen4-ft-nvfp4`", "Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "one model family"] {
            assert!(err.contains(said), "`{said}` missing from: {err}");
        }
    }

    /// GitHub #962, #963: Qwen4-35B-A3B's uncensored files are `.ignis` files
    /// of the model's family, which they state: a trellis file for the 12 GB
    /// class and every generation, as the standard trellis file is, and an
    /// NVFP4 file for the 32 GB class and the Blackwell generation, as the
    /// standard NVFP4 file is. The variant's name, `qwen4-35b-a3b-abliterated`,
    /// no entry's id, answers on every card with the uncensored sibling of the
    /// file the family's name answers with there: the NVFP4 file on a Blackwell
    /// card of 32 GB or more, the trellis file on every other card, a card of
    /// unknown generation and no card read included. Each loads by its own id
    /// where its class and generation fit, and is refused by it, by name,
    /// where they do not. The family's own name never answers with an
    /// uncensored file, nor the variant's with a standard one.
    #[test]
    fn qwen4_35b_a3bs_uncensored_name_answers_with_the_uncensored_sibling_of_the_family_names_file() {
        let catalog = Catalog::built_in();
        let (trellis_id, nvfp4_id, name) = ("qwen4-35b-a3b-abliterated-trellis-3bpw", "qwen4-35b-a3b-abliterated-nvfp4", "qwen4-35b-a3b-abliterated");
        let trellis = catalog.entry(trellis_id).expect("built in");
        assert_eq!((trellis.artifact.as_str(), trellis.files.len(), trellis.sidecar()), ("qwen4_35b_a3b_abliterated.ignis", 1, None));
        assert_eq!((trellis.family, trellis.kind, trellis.aliases.as_slice(), trellis.default), (Some(ModelFamily::Qwen4_35bA3b), None, &[name.to_owned()][..], true));
        assert_eq!((trellis.card_class, trellis.generation), (Some(CardClass::Gb12), None), "the standard trellis file's class, no generation");
        let nvfp4 = catalog.entry(nvfp4_id).expect("built in");
        assert_eq!((nvfp4.artifact.as_str(), nvfp4.files.len(), nvfp4.sidecar()), ("qwen4_35b_a3b_abliterated_nvfp4.ignis", 1, None));
        assert_eq!((nvfp4.family, nvfp4.kind, nvfp4.aliases.as_slice(), nvfp4.default), (Some(ModelFamily::Qwen4_35bA3b), None, &[name.to_owned()][..], true));
        assert_eq!((nvfp4.card_class, nvfp4.generation), (Some(CardClass::Gb32), Some(GpuGeneration::Blackwell)), "the standard NVFP4 file's class and generation");
        let license = nvfp4.license.as_ref().map(|license| (license.id.as_str(), license.url.as_str()));
        let url = concat!("https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis/blob/", qwen4_abliterated_nvfp4_revision!(), "/LICENSE");
        assert_eq!(license, Some(("apache-2.0", url)), "the LICENSE in its repo at the pinned revision");
        assert!(catalog.entry(name).is_none() && catalog.is_family_name(name), "the variant's name is no entry's id");
        assert_eq!(ModelFamily::of_model_id(name), None, "and no family's own id");
        for (uncensored, standard) in [(trellis, "qwen4-35b-a3b-trellis-3bpw"), (nvfp4, "qwen4-35b-a3b-nvfp4")] {
            let standard = catalog.entry(standard).expect("built in");
            assert_eq!(format!("{:.1}", uncensored.gib()), format!("{:.1}", standard.gib()), "the standard file's size, the guide's");
        }
        let unknown = reading(32 << 30, "NVIDIA unknown generation", 10, 0);
        let cards = qwen4_small_cards().into_iter().chain([rtx_5090(), on(CardClass::Gb96), unknown, dgx_spark()]);
        let sibling = |standard: &str| match standard {
            "qwen4-35b-a3b-nvfp4" => nvfp4_id,
            "qwen4-35b-a3b-trellis-3bpw" => trellis_id,
            other => panic!("the family's name answered with {other}"),
        };
        fn ids<E>(found: Result<Option<&CatalogEntry>, E>) -> Result<Option<&str>, E> {
            found.map(|found| found.map(|entry| entry.id.as_str()))
        }
        for card in cards {
            let standard = ids(catalog.answering("qwen4-35b-a3b", Some(&card))).expect("fits").expect("an entry");
            assert_eq!(ids(catalog.answering(name, Some(&card))).ok().flatten(), Some(sibling(standard)), "the name on {}", card.name);
            assert_eq!(catalog.answering(trellis_id, Some(&card)), Ok(None), "{}: by its own id", card.name);
            assert_eq!(catalog.unavailable(trellis_id, Some(&card)), None, "{}", card.name);
        }
        let standard = ids(catalog.answering("qwen4-35b-a3b", None)).expect("fits").expect("an entry");
        assert_eq!(ids(catalog.answering(name, None)), Ok(Some(sibling(standard))), "no card read, as the family's name");
        // The explicit cases.
        let named = |card: &CardReading| ids(catalog.answering(name, Some(card)));
        for card in [rtx_5090(), on(CardClass::Gb96)] {
            assert_eq!(named(&card), Ok(Some(nvfp4_id)), "{}", card.name);
            assert_eq!(catalog.unavailable(nvfp4_id, Some(&card)), None, "{}", card.name);
            assert_eq!(catalog.answering(nvfp4_id, Some(&card)), Ok(None), "{}: by its own id", card.name);
        }
        let unknown = reading(32 << 30, "NVIDIA unknown generation", 10, 0);
        for card in [rtx_3090(), rtx_4090(), on(CardClass::Gb24), on(CardClass::Gb16), on(CardClass::Gb12), unknown] {
            assert_eq!(named(&card), Ok(Some(trellis_id)), "{}", card.name);
        }
        // The NVFP4 file is refused by its own id where the standard one is, naming it.
        for (card, code, says) in qwen4_refusing_cards() {
            let unavailable = catalog.unavailable(nvfp4_id, Some(&card)).unwrap_or_else(|| panic!("unavailable on {}", card.name));
            assert_eq!((unavailable.code(), unavailable.served_by.as_deref()), (code, None), "{}", card.name);
            assert!(unavailable.to_string().starts_with("qwen4-35b-a3b-abliterated-nvfp4 ") && unavailable.to_string().contains(says), "{}: {unavailable}", card.name);
            assert_eq!(named(&card), Ok(Some(trellis_id)), "{}", card.name);
        }
        // Neither name answers with the other's files.
        for id in [trellis_id, nvfp4_id] {
            assert!(catalog.answers_to_family_name(id, name) && !catalog.answers_to_family_name(id, "qwen4-35b-a3b"), "{id}");
        }
        for id in ["qwen4-35b-a3b-trellis-3bpw", "qwen4-35b-a3b-nvfp4"] {
            assert!(!catalog.answers_to_family_name(id, name) && catalog.answers_to_family_name(id, "qwen4-35b-a3b"), "{id}");
        }
        // The artifact's header is the authority: the name is its entry's family's.
        let sixteen = on(CardClass::Gb16);
        for entry in [trellis, nvfp4] {
            assert_eq!(catalog.alias_holds(name, entry, Some(ModelFamily::Qwen4_35bA3b), Some(&sixteen)), Ok(()));
            assert!(catalog.alias_holds(name, entry, Some(ModelFamily::FlashNext), Some(&sixteen)).is_err());
        }
    }

    /// GitHub #919 (ADR 0079, ADR 0108): a card of 32 GB whose compute
    /// capability maps to no generation refuses no entry by generation, yet
    /// the family's name answers there with the trellis file, which states no
    /// generation, and not the NVFP4 file, which needs Blackwell's FP4 tensor
    /// cores. The NVFP4 file named by its own id is still served there; a
    /// family whose every entry states a generation still answers.
    #[test]
    fn qwen4_35b_a3bs_name_answers_with_the_trellis_file_on_a_card_of_unknown_generation() {
        let catalog = Catalog::built_in();
        let card = reading(32 << 30, "NVIDIA unknown generation", 10, 0);
        assert_eq!((card.class(), card.generation()), (Some(CardClass::Gb32), None));
        let named = catalog.answering("qwen4-35b-a3b", Some(&card)).map(|found| found.map(|entry| entry.id.as_str()));
        assert_eq!(named, Ok(Some("qwen4-35b-a3b-trellis-3bpw")), "the family's name");
        assert_eq!(catalog.answering("qwen4-35b-a3b-nvfp4", Some(&card)), Ok(None), "by its own id");
        assert_eq!(catalog.unavailable("qwen4-35b-a3b-nvfp4", Some(&card)), None);
        let mut entries: Vec<CatalogEntry> = catalog.entries().to_vec();
        for entry in entries.iter_mut().filter(|entry| entry.id == "qwen4-35b-a3b-trellis-3bpw") {
            entry.generation = Some(GpuGeneration::Blackwell);
        }
        let stated = Catalog { entries };
        let named = stated.answering("qwen4-35b-a3b", Some(&card)).map(|found| found.map(|entry| entry.id.as_str()));
        assert_eq!(named, Ok(Some("qwen4-35b-a3b-nvfp4")), "every entry states a generation: today's choice");
    }

    /// GitHub #965: where the CPU shares the card's memory the family's name
    /// answers with the trellis file, the smaller class's, which reads fewer
    /// bytes a token; the NVFP4 file still loads by its own id. The same
    /// card with a memory of its own answers with the NVFP4 file, as an RTX
    /// PRO 6000 does.
    #[test]
    fn qwen4_35b_a3bs_name_answers_with_the_trellis_file_where_the_cpu_shares_the_memory() {
        let catalog = Catalog::built_in();
        let spark = dgx_spark();
        let named = |card: &CardReading| catalog.answering("qwen4-35b-a3b", Some(card)).map(|found| found.map(|entry| entry.id.as_str()));
        assert_eq!(named(&spark), Ok(Some("qwen4-35b-a3b-trellis-3bpw")));
        for id in ["qwen4-35b-a3b-trellis-3bpw", "qwen4-35b-a3b-nvfp4", "qwen3.8-flash-next", "qwen3.8-27b"] {
            assert_eq!(catalog.unavailable(id, Some(&spark)), None, "{id}");
            assert_eq!(catalog.answering(id, Some(&spark)), Ok(None), "{id}: by its own id");
        }
        assert_eq!(named(&CardReading { unified_memory: false, ..spark }), Ok(Some("qwen4-35b-a3b-nvfp4")));
    }

    /// Spec #842: a family's name answers with the card class's declared
    /// default among any number of entries of one class, by class and by GPU
    /// generation; the largest class that fits comes first. The NVFP4 entry,
    /// moved to other classes and generations and declared the default or
    /// not, stands in for any second file. The rule's cases hold the trellis
    /// entry where #842 found it, 32 GB and Blackwell; the last holds both as
    /// built in, the trellis entry where #862 put it, 24 GB and every
    /// generation, beside the Blackwell-only NVFP4 entry of the 32 GB class.
    #[test]
    fn a_family_name_answers_with_each_card_classs_declared_default() {
        let nvfp4 = |default: bool, class: u32, generation: Option<&str>| {
            let mut entry = Catalog::built_in().entry("qwen4-35b-a3b-nvfp4").unwrap().clone();
            entry.card_class = CardClass::from_gb(class);
            entry.generation = generation.and_then(GpuGeneration::from_name);
            entry.default = default;
            entry
        };
        let built_in = |trellis_default: bool, fixture: CatalogEntry, pinned: bool| {
            let mut entries: Vec<CatalogEntry> = Catalog::built_in().entries().iter().filter(|entry| entry.id != fixture.id).cloned().collect();
            for entry in entries.iter_mut().filter(|entry| entry.id == "qwen4-35b-a3b-trellis-3bpw") {
                entry.default = trellis_default;
                if pinned {
                    (entry.card_class, entry.generation) = (Some(CardClass::Gb32), Some(GpuGeneration::Blackwell));
                }
            }
            entries.push(fixture);
            claimed_once(&entries).map(|()| Catalog { entries })
        };
        let with = |trellis_default: bool, fixture: CatalogEntry| built_in(trellis_default, fixture, true);
        let named = |catalog: &Catalog, card: &CardReading| catalog.answering("qwen4-35b-a3b", Some(card)).map(|found| found.map(|entry| entry.id.clone()));
        let (trellis, fixture) = (Some("qwen4-35b-a3b-trellis-3bpw".to_owned()), Some("qwen4-35b-a3b-nvfp4".to_owned()));
        // Two of the 32 GB class: the declared default answers, on every card of the class and above.
        let trellis_default = with(true, nvfp4(false, 32, Some("blackwell"))).expect("one default of the class");
        let fixture_default = with(false, nvfp4(true, 32, Some("blackwell"))).expect("one default of the class");
        for card in [rtx_5090(), on(CardClass::Gb96)] {
            assert_eq!(named(&trellis_default, &card), Ok(trellis.clone()), "{}", card.name);
            assert_eq!(named(&fixture_default, &card), Ok(fixture.clone()), "{}", card.name);
        }
        // Each entry's own id still stands as itself.
        assert_eq!(trellis_default.answering("qwen4-35b-a3b-nvfp4", Some(&rtx_5090())), Ok(None));
        // The largest class that fits comes before any default of a smaller one.
        let larger = with(true, nvfp4(false, 96, Some("blackwell"))).expect("one entry of each class");
        assert_eq!(named(&larger, &on(CardClass::Gb96)), Ok(fixture.clone()));
        assert_eq!(named(&larger, &rtx_5090()), Ok(trellis.clone()));
        // By GPU generation: an Ada entry of the 24 GB class answers on an RTX 4090 and not on an RTX 3090.
        let ada = with(true, nvfp4(true, 24, Some("ada"))).expect("one default each class");
        assert_eq!(named(&ada, &rtx_4090()), Ok(fixture.clone()));
        assert_eq!(named(&ada, &rtx_5090()), Ok(trellis.clone()));
        assert_eq!(named(&ada, &rtx_3090()).map_err(|refusal| refusal.code()), Err("model_above_gpu_generation"));
        // Two entries of one class and no declared default, or two, are refused when the catalog is read.
        for (trellis_default, fixture_default) in [(false, false), (true, true)] {
            let err = with(trellis_default, nvfp4(fixture_default, 32, Some("blackwell"))).unwrap_err();
            assert!(err.contains("`qwen4-35b-a3b-nvfp4`") && err.contains("alias `qwen4-35b-a3b`") && err.contains("default: true"), "{err}");
        }
        // GitHub #862, #863: the trellis entry as built in, each class's default: on a 12, 16 or 24 GB card of
        // every generation the trellis file answers, where the Blackwell-only NVFP4 entry of the 32 GB class is
        // refused by its generation on the RTX 3090 and RTX 4090 and by its class on a 24 GB Blackwell card; from
        // 32 GB the largest class that fits answers.
        let opened = built_in(true, nvfp4(true, 32, Some("blackwell")), false).expect("one default each class");
        for card in qwen4_small_cards() {
            assert_eq!(named(&opened, &card), Ok(trellis.clone()), "{}", card.name);
        }
        for (card, code) in [(rtx_3090(), "model_above_gpu_generation"), (rtx_4090(), "model_above_gpu_generation"), (on(CardClass::Gb24), "model_above_card_class")] {
            assert_eq!(opened.answering("qwen4-35b-a3b-nvfp4", Some(&card)).map_err(|refusal| refusal.code()), Err(code), "{}", card.name);
        }
        assert_eq!(named(&opened, &rtx_5090()), Ok(fixture.clone()));
    }

    /// Spec #842: a model takes any number of files of one class, a later
    /// trellis rate one more entry. Three entries of the 32 GB class answer to
    /// the family's name where exactly one of them states `default: true`,
    /// whichever it is and wherever the catalog lists it, and the catalog is
    /// refused where none of them does or two do. The trellis files are held
    /// in the NVFP4 file's class and generation, where #842 found the first.
    #[test]
    fn three_entries_of_one_class_answer_to_a_name_where_exactly_one_is_the_default() {
        let pin = |entry: &mut CatalogEntry| (entry.card_class, entry.generation) = (Some(CardClass::Gb32), Some(GpuGeneration::Blackwell));
        let third = |default: bool| {
            let mut entry = Catalog::built_in().entry("qwen4-35b-a3b-trellis-3bpw").unwrap().clone();
            entry.id = "qwen4-35b-a3b-trellis-4bpw".to_owned();
            entry.artifact = "qwen4_35b_a3b_4bpw.ignis".to_owned();
            entry.default = default;
            pin(&mut entry);
            entry
        };
        let with = |defaults: [bool; 3], third_first: bool| {
            let mut entries: Vec<CatalogEntry> = Catalog::built_in().entries().to_vec();
            for (id, default) in [("qwen4-35b-a3b-trellis-3bpw", defaults[0]), ("qwen4-35b-a3b-nvfp4", defaults[1])] {
                entries.iter_mut().filter(|entry| entry.id == id).for_each(|entry| entry.default = default);
            }
            entries.iter_mut().filter(|entry| entry.id == "qwen4-35b-a3b-trellis-3bpw").for_each(pin);
            if third_first {
                entries.insert(0, third(defaults[2]));
            } else {
                entries.push(third(defaults[2]));
            }
            claimed_once(&entries).map(|()| Catalog { entries })
        };
        for third_first in [false, true] {
            for (default, id) in ["qwen4-35b-a3b-trellis-3bpw", "qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b-trellis-4bpw"].into_iter().enumerate() {
                let mut defaults = [false; 3];
                defaults[default] = true;
                let catalog = with(defaults, third_first).unwrap_or_else(|err| panic!("{id} the default, third first {third_first}: {err}"));
                let named = catalog.answering("qwen4-35b-a3b", Some(&rtx_5090())).map(|found| found.map(|entry| entry.id.clone()));
                assert_eq!(named, Ok(Some(id.to_owned())), "third first: {third_first}");
            }
            for defaults in [[false; 3], [true, true, false], [false, true, true], [true, true, true]] {
                let err = with(defaults, third_first).unwrap_err();
                assert!(err.contains("alias `qwen4-35b-a3b`") && err.contains("default: true") && err.contains("the 32 GB class"), "{defaults:?}: {err}");
            }
        }
    }

    /// Spec #842, read from a catalog's text: `default` is true or false and
    /// declares nothing on an entry that answers to no id.
    #[test]
    fn a_default_is_a_boolean_on_an_entry_with_aliases() {
        // Without the line ending: a Windows checkout reads the catalog with CRLF.
        let mut text = BUILT_IN_TEXT.replacen("    default: true", "    default: yes", 1);
        let err = parse(&Format::Yaml.read(&text).unwrap(), "x.yaml", CatalogLayer::BuiltIn).unwrap_err().0;
        assert!(err.contains("`default` must be true or false"), "{err}");
        // The aliases of the entry that states the default, whichever it is.
        let default = BUILT_IN_TEXT.find("    default: true").expect("one entry states it");
        let aliases = BUILT_IN_TEXT[..default].rfind("    aliases:").expect("its aliases");
        let end = aliases + BUILT_IN_TEXT[aliases..].find('\n').unwrap();
        text = format!("{}{}", &BUILT_IN_TEXT[..aliases], &BUILT_IN_TEXT[end..]);
        let err = parse(&Format::Yaml.read(&text).unwrap(), "x.yaml", CatalogLayer::BuiltIn).unwrap_err().0;
        assert!(err.contains("`default: true`") && err.contains("no `aliases`"), "{err}");
    }

    /// Spec #474: the cards that change nothing by generation — a 24 GB
    /// Blackwell card and an RTX 5090, whose generation every entry fits, and
    /// no card read at all (a capability unread or absent). On the 24 GB
    /// Blackwell card the class alone refuses, as before, and Swift 1.5's id
    /// is served by its trellis build.
    #[test]
    fn on_a_blackwell_card_or_none_nothing_is_refused_by_generation() {
        let catalog = Catalog::built_in();
        let five_090 = rtx_5090();
        for entry in catalog.entries() {
            for card in [Some(&on(CardClass::Gb24)), Some(&five_090), None] {
                let code = catalog.refusal_on(&entry.id, card).map(|refusal| refusal.code());
                assert_ne!(code, Some("model_above_gpu_generation"), "{} on {card:?}", entry.id);
            }
            assert_eq!(catalog.answering(&entry.id, Some(&five_090)), Ok(None), "{}", entry.id);
        }
        assert_eq!(catalog.answering("qwen3.8-flash-next", Some(&on(CardClass::Gb24))).map_err(|refusal| refusal.code()), Err("model_above_card_class"));
        assert_eq!(resolved(catalog, "swift-1.5-27b", Some(&on(CardClass::Gb24))), Ok("swift-1.5-27b-16g"));
    }

    /// Spec #474: a card whose total is no class (48 GiB) but whose
    /// generation is Ada (8.9). The NVFP4 entry is refused by its generation
    /// alone, and the alias serves the 16 GB entry, which states no generation
    /// and is never refused by class on a card of no class.
    #[test]
    fn on_an_ada_card_of_no_class_the_alias_serves_the_16gb_entry() {
        let card = reading(48 << 30, "NVIDIA RTX (Ada)", 8, 9);
        assert_eq!((card.class(), card.generation()), (None, Some(GpuGeneration::Ada)));
        let catalog = Catalog::built_in();
        let refusal = catalog.refusal_on("qwen3.8-27b", Some(&card)).expect("refused by generation");
        assert_eq!(refusal.code(), "model_above_gpu_generation");
        assert!(!refusal.to_string().contains("card_class"), "a card of no class refuses nothing by class: {refusal}");
        assert_eq!(resolved(catalog, "qwen3.8-27b", Some(&card)), Ok("qwen3.8-27b-16g"));
        assert_eq!(catalog.answering("qwen3.8-flash-next", Some(&card)).map_err(|refusal| refusal.code()), Err("model_above_gpu_generation"));
    }

    /// Spec 27b-16gb/04 §6: a card of no known class refuses nothing — the
    /// VRAM plan's refusal still guards — and an id is its own entry's.
    #[test]
    fn an_unknown_card_class_refuses_nothing() {
        let catalog = Catalog::built_in();
        for id in ["qwen3.8-27b", "qwen3.8-27b-abliterated", "qwen3.8-flash-next", "ignis-image-2.1-turbo", "qwen3.8-27b-16g", "qwen3.8-27b-abliterated-16g", "swift-1.5-27b", "swift-1.5-27b-16g", "qwen3.8-27b-12g", "qwen3.8-27b-abliterated-12g"] {
            assert_eq!(catalog.answering(id, None), Ok(None), "{id}: the id's own entry, never the one answering to it");
            assert_eq!(catalog.refusal_on(id, None), None, "{id}");
        }
    }

    /// An id no entry holds is not the catalog's to judge: a known model's,
    /// or a typo the route's own check refuses by name. Matched exactly, as
    /// a request's `model` is.
    #[test]
    fn an_id_the_catalog_does_not_hold_is_not_its_to_resolve() {
        let catalog = Catalog::built_in();
        for card in [None, Some(&on(CardClass::Gb16)), Some(&on(CardClass::Gb32))] {
            for id in ["acme-model", "QWEN3.8-27B"] {
                assert_eq!(catalog.answering(id, card), Ok(None), "{id} {card:?}");
                assert_eq!(catalog.refusal_on(id, card), None, "{id} {card:?}");
            }
        }
    }

    /// AC 2: a catalog must never write outside the destination directory —
    /// a separator of either kind, `..`, an absolute path or a drive.
    #[test]
    fn a_file_name_that_is_not_a_plain_name_is_refused() {
        for name in ["../escape.ninfer", "..", ".", "sub/acme_ft.ninfer", "sub\\acme_ft.ninfer", "/etc/acme.ninfer", "C:acme.ninfer", "C:\\models\\acme.ninfer"] {
            // Single-quoted: YAML reads no escape in it, so a `\` stays one.
            let text = OPERATOR.replacen("{ name: acme_ft.ninfer,", &format!("{{ name: '{name}',"), 1);
            assert_ne!(text, OPERATOR);
            let err = operator(&text).expect_err(name).0;
            assert!(err.contains("not a plain file name") && err.contains("acme-qwen3.8-27b-ft") && err.contains(name), "{name}: {err}");
        }
    }

    /// The allowlist behind AC 2: every built-in file name passes, the
    /// shapes that escape a directory or name a Windows device do not.
    #[test]
    fn plain_name_is_an_allowlist() {
        for entry in Catalog::built_in().entries() {
            for file in &entry.files {
                assert!(plain_name(&file.name), "{}", file.name);
            }
        }
        for name in ["qwen3_8_27b_nvfp4full-v2.ninfer", "a.b.c", "x-1_2", "console.ninfer", "COM10", "LPT0"] {
            assert!(plain_name(name), "{name}");
        }
        for name in [
            "", ".", "..", "NUL", "nul", "con.ninfer", "Com1.tar.gz", "aux", "lpt9.x", "a.ninfer.", ".hidden", "a b", "a\tb", "a\u{7f}b", "../x", "/x", "C:x", "a/b", r"a\b",
            "a*b", "a?b", "a<b", "a|b", "a\"b", "caf\u{e9}",
        ] {
            assert!(!plain_name(name), "{name:?}");
        }
    }

    #[test]
    fn a_catalog_that_is_not_a_list_of_entries_is_refused() {
        for (text, says) in [("[]", "`models` list"), ("{}", "`models`"), ("models: {}", "`models`"), ("models:\n  - just-a-name\n", "entry 1")] {
            let err = operator(text).expect_err(text).0;
            assert!(err.contains(says), "{text}: {err}");
        }
        assert!(operator("models: [").unwrap_err().0.contains("not valid"));
        assert_eq!(operator("models: []").unwrap(), *Catalog::built_in(), "an empty operator catalog adds nothing");
    }

    /// A `download.catalog` naming a file that is not there refuses, naming
    /// the path and the field.
    #[test]
    fn a_catalog_path_that_cannot_be_read_is_refused() {
        use crate::config::file::testing::MemFiles;
        let files = MemFiles::with(&[("acme.json", &serde_json::to_string(&Format::Yaml.read(OPERATOR).unwrap()).unwrap())]);
        assert_eq!(load(&files, None).unwrap(), *Catalog::built_in());
        assert!(load(&files, Some(Path::new("acme.json"))).unwrap().entry("acme-qwen3.8-27b-ft").is_some(), "read as JSON by extension");
        let err = load(&files, Some(Path::new("missing.yaml"))).unwrap_err().0;
        assert!(err.contains("missing.yaml") && err.contains("download.catalog"), "{err}");
    }
}
