//! Fetching a model (GitHub #234 and #313, each with its spec;
//! ADR 0033, ADR 0047).
//!
//! A server started with no `.ninfer` artifact used to fall back to the
//! placeholder template and `MockCompute` without a word about where the real
//! model comes from. The models are published, so the server fetches its
//! own: it asks first when somebody is there to answer (stdin is a TTY), and
//! just downloads when nobody is (a container, a daemon, CI). `ignis-server
//! model download` fetches from the same catalog through the same transfer,
//! and never asks — a typed command is the operator's yes.
//!
//! In parts, each its own seam, so nothing here needs the network to be
//! tested:
//!
//! - `catalog.rs` — the [`Catalog`]: the built-in entries and the
//!   operator's, parsed and validated;
//! - [`artifact_source`] — the start-time **decision**: pure, given the
//!   catalog, an `exists` probe and whatever the operator answered; every
//!   cell of spec 01's table is a unit test below;
//! - [`start_model`] and [`served_start_options`] — the start fitted to the
//!   card (ADR 0064, ADR 0079): with no artifact named, an id another entry
//!   of its family answers to on this card starts that entry, under that
//!   entry's own id, its artifact and id over the start options as a switch
//!   to it would serve it, once its artifact's header names the id's family;
//!   an id no entry loads on this card refuses the start before anything is
//!   fetched;
//! - [`bearer_token`] — which token a request carries: pure;
//! - `transfer.rs` — the [`Downloader`], and the [`Download`] it runs in the
//!   background, driven against loopback `axum` servers
//!   (`tests/model_download.rs`);
//! - `lock.rs` — the [`EntryLock`] every fetch holds: one writer per entry
//!   in a folder, the server's and `model download`'s alike;
//! - `command.rs` — `model download` and `model list`.

use std::path::{Path, PathBuf};

use crate::config::ApiKey;

pub mod catalog;
pub mod command;
mod lock;
mod transfer;

pub use catalog::{CardRefusal, Catalog, CatalogEntry, CatalogError, CatalogFile, CatalogLayer, License, Unavailable, BUILT_IN_CATALOG};
pub use command::{ListFormat, ModelCommand, OnDisk};
pub use lock::{EntryLock, Holder, NotLocked};
pub use transfer::{Download, DownloadError, Downloader, Ended, Report};

/// The host whose own credential `HF_TOKEN` is.
const HUGGINGFACE_HOST: &str = "huggingface.co";

/// Where the server's artifact comes from, decided once at start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactSource {
    /// Load this file (it is on disk, or the operator named it and owns the
    /// consequences of it not being).
    Use(PathBuf),
    /// Fetch `entry` — every file of it — into `dir` first, then load what
    /// lands there.
    Download {
        entry: CatalogEntry,
        dir: PathBuf,
    },
    /// No artifact: the placeholder template and `MockCompute`, as before.
    Placeholder(PlaceholderReason),
}

/// Why a start carries no artifact — one warn line each, so the operator is
/// never left guessing which of these happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceholderReason {
    /// This binary was built without `--features cuda`: it could not run the
    /// weights it downloaded, so it never downloads them.
    NotSupported,
    /// `--model-id` names a model the catalog has no entry for.
    UnknownModel,
    /// `--download-enabled false` / `IGNIS_DOWNLOAD_ENABLED=false`.
    DownloadsDisabled,
    /// The operator was asked and said no.
    Declined,
}

impl PlaceholderReason {
    /// The reason as a log field value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotSupported => "not-supported",
            Self::UnknownModel => "unknown-model",
            Self::DownloadsDisabled => "downloads-disabled",
            Self::Declined => "declined",
        }
    }
}

/// What the config says about fetching a missing model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadSettings<'a> {
    /// `--model-artifact` / `IGNIS_MODEL_ARTIFACT`, when the operator named one.
    pub artifact: Option<&'a Path>,
    /// `--model-id` / `IGNIS_MODEL_ID` — the catalog key.
    pub model: &'a str,
    /// `--download-enabled` / `--download-enabled false`.
    pub enabled: bool,
    /// `--download-path`: where a downloaded artifact lands.
    pub dir: &'a Path,
    /// Whether this binary can run a model at all (built with `cuda`).
    pub supported: bool,
    /// The merged catalog: the built-in entries and the operator's.
    pub catalog: &'a Catalog,
}

/// Decide where the artifact comes from (the spec's table, in one pure
/// function).
///
/// `exists` probes the filesystem; `ask` puts the question to the operator
/// and returns `Some(answer)`, or `None` when there is nobody to ask (stdin
/// is not a TTY). It is called only when the answer can still change the
/// outcome, so a start that already has its model is never interrupted by a
/// question.
pub fn artifact_source(
    settings: &DownloadSettings<'_>,
    exists: impl Fn(&Path) -> bool,
    ask: impl FnOnce(&CatalogEntry, &Path) -> Option<bool>,
) -> ArtifactSource {
    // The operator's own path wins whatever else is true, missing or not:
    // `main` refuses the start on a path it cannot open, and a typo must stay
    // a typo rather than become a 19 GB download somewhere else.
    if let Some(artifact) = settings.artifact {
        return ArtifactSource::Use(artifact.to_path_buf());
    }
    if !settings.supported {
        return ArtifactSource::Placeholder(PlaceholderReason::NotSupported);
    }
    let Some(entry) = settings.catalog.entry(settings.model) else {
        return ArtifactSource::Placeholder(PlaceholderReason::UnknownModel);
    };
    let path = entry.artifact_path(settings.dir);
    // Already downloaded (by this server, by `model download`, by hand, or
    // by the shared model store this directory points at): load it, never
    // fetch it again.
    if exists(&path) {
        return ArtifactSource::Use(path);
    }
    if !settings.enabled {
        return ArtifactSource::Placeholder(PlaceholderReason::DownloadsDisabled);
    }
    let answer = ask(entry, &path);
    let download = ArtifactSource::Download {
        entry: entry.clone(),
        dir: settings.dir.to_path_buf(),
    };
    match answer {
        // Nobody to ask: a container or a daemon cannot answer a question,
        // and coming up on the placeholder would be the wrong surprise.
        None | Some(true) => download,
        Some(false) => ArtifactSource::Placeholder(PlaceholderReason::Declined),
    }
}

/// The served id a start with no artifact named loads (ADR 0064, ADR 0079,
/// spec 27b-16gb/04 §6): the catalog's card-aware step
/// ([`Catalog::answering`]) on `model` and the card the start read, `card`,
/// before [`artifact_source`] looks it up. `model` itself when its own entry
/// fits the card, no card was read, or the catalog does not hold it (for
/// [`artifact_source`] to answer as before); on a card that cannot load its
/// entry, by class or by generation, the entry of its family that answers to
/// it there — the default id `qwen3.8-27b` on a 16 GB card or an RTX 3090 is
/// the 16 GB 27B's, which is how the `rtx-16gb` and `rtx-24gb` profiles'
/// default model is realized, served under that entry's own id; refused,
/// naming what the entry needs and the card, when no entry that answers to it
/// fits: the start is refused before anything is fetched. Matched as
/// [`artifact_source`] matches `model`, case-insensitively. A start naming its
/// artifact never comes here: that path is the operator's word.
pub fn start_model(catalog: &Catalog, model: &str, card: Option<&crate::config::profile::CardReading>) -> Result<String, CardRefusal> {
    // A family's name (`qwen4-35b-a3b`) has no entry: the entries answering to
    // it do, the card's default among them (spec #842).
    let requested = catalog.entry(model).map_or(model.trim(), |own| own.id.as_str());
    if catalog.entry(model).is_none() && !catalog.is_family_name(requested) {
        return Ok(model.to_owned());
    }
    Ok(catalog.answering(requested, card)?.map_or_else(|| model.to_owned(), |serving| serving.id.clone()))
}

/// The start options a start runs with once [`start_model`] has said which
/// id it serves and [`artifact_source`] where its artifact is (ADR 0064):
/// `options` as they are when it serves the id they were resolved with — a
/// named artifact, or an id whose own entry fits the card — or loads no
/// artifact (the placeholder); else `served`, the entry that answers to
/// `options.model` on this card, under its own id: its artifact and id over
/// the options, as a switch to it would serve it
/// ([`crate::config::target_patch`]), so `GET /v1/config`, the switcher and
/// the load all name the model that runs.
///
/// An alias resolves only within one model family (ADR 0064), and the
/// family is the artifact's header's (ADR 0047), which is known only once the
/// artifact is on disk — after the fetch when the start fetched it: `header`
/// reads it (`loader::artifact_family`), and an artifact of another family
/// than the configured id's refuses the start before it loads, naming both
/// ([`Catalog::alias_holds`]).
pub fn served_start_options(
    options: crate::config::Config,
    served: &str,
    artifact: Option<&Path>,
    catalog: &Catalog,
    card: Option<&crate::config::profile::CardReading>,
    header: &dyn Fn(&Path) -> Option<ignis_core::compute::ModelFamily>,
) -> Result<crate::config::Config, StartRefusal> {
    let Some(path) = artifact.filter(|_| served != options.model) else {
        return Ok(options);
    };
    if let (Some(own), Some(entry)) = (catalog.entry(&options.model), catalog.entry(served)) {
        catalog.alias_holds(&own.id, entry, header(path), card).map_err(StartRefusal::RefusedOnCard)?;
    }
    crate::config::target_patch(path, served).and_then(|patch| options.general_with(&patch)).map_err(StartRefusal::Config)
}

/// The command that fetches the sidecar a start found missing beside
/// `artifact` (GitHub #497): `ignis-server model download <id>
/// --download-path <dir>` when the artifact's file name is the artifact of a
/// `catalog` entry that lists a sidecar for it, `<dir>` the artifact's own
/// folder, and `--download-catalog <catalog_file>` after it for an
/// operator's entry, so the command reads the catalog that lists it. The
/// command keeps an artifact already at its published size and fetches what
/// is missing beside it. `None` for an artifact no catalog lists, whose
/// refusal stays as it was.
pub fn sidecar_fetch_command(catalog: &Catalog, artifact: &Path, catalog_file: Option<&Path>) -> Option<String> {
    let name = artifact.file_name()?.to_str()?;
    let entry = catalog.entries().iter().find(|entry| entry.artifact == name && entry.sidecar().is_some())?;
    // A path as a shell takes it: quoted when it holds a space.
    let shell = |path: &Path| {
        let text = path.display().to_string();
        if text.contains(char::is_whitespace) { format!("\"{text}\"") } else { text }
    };
    let dir = artifact.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut command = format!("ignis-server model download {} --download-path {}", entry.id, shell(dir));
    if let (CatalogLayer::Operator, Some(file)) = (entry.layer, catalog_file) {
        command.push_str(&format!(" --download-catalog {}", shell(file)));
    }
    Some(command)
}

/// Why a start fitted to the card is refused once its artifact is on disk
/// ([`served_start_options`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartRefusal {
    /// The entry that answers to the configured id holds an artifact of
    /// another family (ADR 0064): the alias does not resolve.
    RefusedOnCard(CardRefusal),
    /// Its artifact and id over the start options do not resolve.
    Config(crate::config::ConfigError),
}

/// The start-time fetch ([`ArtifactSource::Download`]): every file of `entry`
/// into `dir` from `endpoint` with `token`, once the volume `dir` is on has
/// room for what of it is still missing plus `free_margin`
/// (`download.free_margin`, GitHub #378), checked before a byte is written,
/// as the Server view's Download and `model download` check it
/// ([`command::room_for`]). Whatever stops it — no room, an HTTP client that
/// cannot be built, the transfer's own failure — is logged as
/// `ignis.model.download_failed` at ERROR, "refusing to start", and
/// returned: `main` refuses the start on it, with exit code 1. The artifact's
/// path once every file verified.
pub async fn fetch_at_start(entry: &CatalogEntry, dir: &Path, endpoint: &str, token: Option<ApiKey>, free_margin: u64) -> Result<PathBuf, DownloadError> {
    let refused = |err: DownloadError| {
        tracing::error!(
            name: "ignis.model.download_failed",
            model = %entry.id,
            repo = %entry.repo,
            endpoint = %endpoint,
            error = %err,
            "refusing to start"
        );
        err
    };
    command::room_for(entry, dir, free_margin).map_err(|reason| refused(DownloadError(reason)))?;
    let downloader = Downloader::new(endpoint, token).map_err(refused)?;
    downloader.fetch(entry, dir).await.map_err(refused)
}

/// Which token a request to `endpoint` carries (spec model-download/02
/// §Endpoint and token): `download.token` when it is set; else `HF_TOKEN`,
/// but **only** when the endpoint's host is `huggingface.co` itself — a
/// personal Hugging Face credential is never handed to a mirror; else none.
/// No request carries it across a redirect to another host (the
/// [`Downloader`]'s own rule).
pub fn bearer_token(endpoint: &str, configured: Option<&ApiKey>, hf_token: Option<&str>) -> Option<ApiKey> {
    if let Some(token) = configured.filter(|token| !token.as_str().trim().is_empty()) {
        return Some(token.clone());
    }
    let hf_token = hf_token.map(str::trim).filter(|token| !token.is_empty())?;
    is_huggingface(endpoint).then(|| ApiKey::new(hf_token))
}

/// Whether `endpoint`'s host is `huggingface.co` itself, the one host
/// `HF_TOKEN` is sent to ([`bearer_token`]).
pub(crate) fn is_huggingface(endpoint: &str) -> bool {
    reqwest::Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(|host| host.eq_ignore_ascii_case(HUGGINGFACE_HOST)))
        .unwrap_or(false)
}

/// Put the question to the operator on stderr and read the answer from stdin.
///
/// `None` when stdin is not a terminal — there is nobody to ask, and blocking
/// a container's start on a prompt nobody will ever answer is the one outcome
/// worse than either answer. The question goes to **stderr** because stdout
/// carries the plain lines `mk/windows/common.ps1` parses (the generated API
/// key, the public URL).
pub fn ask_on_terminal(entry: &CatalogEntry, path: &Path, endpoint: &str) -> Option<bool> {
    use std::io::IsTerminal;

    if !std::io::stdin().is_terminal() {
        return None;
    }
    Some(ask(
        entry,
        path,
        endpoint,
        &mut std::io::stderr(),
        &mut std::io::stdin().lock(),
    ))
}

/// The question itself, over any pair of streams — the seam the tests drive.
/// It names what the fetch spends (every file of the entry), where it comes
/// from (the configured endpoint, not a hard-coded Hugging Face) and where it
/// lands.
///
/// Everything that is not a plain yes is a no, EOF and a stdin that cannot be
/// read included: past this point the terminal is known to be there, so the
/// only safe reading of "no answer" is the one that spends nothing.
pub fn ask(
    entry: &CatalogEntry,
    path: &Path,
    endpoint: &str,
    out: &mut impl std::io::Write,
    input: &mut impl std::io::BufRead,
) -> bool {
    let _ = writeln!(
        out,
        "\nignis-server: no model at {}\n  {} is published at {}/{} ({:.1} GiB in {} files)\n  it will be saved as {}\n  (--download-enabled false never asks; --download-path puts it elsewhere)",
        path.display(),
        entry.id,
        endpoint.trim_end_matches('/'),
        entry.repo,
        entry.gib(),
        entry.files.len(),
        path.display(),
    );
    let _ = write!(out, "Download it now? [y/N] ");
    let _ = out.flush();

    let mut answer = String::new();
    match input.read_line(&mut answer) {
        Ok(0) | Err(_) => {
            let _ = writeln!(out);
            false
        }
        Ok(_) => matches!(
            answer.trim().to_ascii_lowercase().as_str(),
            "y" | "yes"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::profile::testing::{on, rtx_3090};
    use ignis_core::compute::ModelFamily;

    const DIR: &str = "models";

    fn settings<'a>(model: &'a str, dir: &'a Path) -> DownloadSettings<'a> {
        DownloadSettings {
            artifact: None,
            model,
            enabled: true,
            dir,
            supported: true,
            catalog: Catalog::built_in(),
        }
    }

    /// The built-in entry the server starts on by default.
    fn default_entry() -> &'static CatalogEntry {
        Catalog::built_in().entry(crate::config::DEFAULT_MODEL).expect("the default model is in the catalog")
    }

    /// An `ask` that must never be reached.
    fn never_asked(_: &CatalogEntry, _: &Path) -> Option<bool> {
        panic!("the operator must not be asked in this cell");
    }

    fn nothing_exists(_: &Path) -> bool {
        false
    }

    /// GitHub #497: an artifact a catalog lists, named by its entry's file
    /// name, gets the command that fetches its sidecar beside it: the
    /// entry's id and the artifact's folder, and the catalog file for an
    /// operator's entry. An artifact no catalog lists, or one whose entry
    /// lists no sidecar, gets none.
    #[test]
    fn a_catalog_artifact_names_the_command_that_fetches_its_sidecar() {
        let entry = default_entry();
        let dir = PathBuf::from(DIR).join("27b");
        assert_eq!(
            sidecar_fetch_command(Catalog::built_in(), &entry.artifact_path(&dir), None),
            Some(format!("ignis-server model download {} --download-path {}", entry.id, dir.display()))
        );
        assert_eq!(
            sidecar_fetch_command(Catalog::built_in(), Path::new(&entry.artifact), None),
            Some(format!("ignis-server model download {} --download-path .", entry.id)),
            "a bare file name is in the working directory"
        );
        let spaced = PathBuf::from("My Models");
        assert_eq!(
            sidecar_fetch_command(Catalog::built_in(), &entry.artifact_path(&spaced), None),
            Some(format!("ignis-server model download {} --download-path \"My Models\"", entry.id))
        );
        assert_eq!(sidecar_fetch_command(Catalog::built_in(), &dir.join("custom.ninfer"), None), None);

        let pin = |name: &str| CatalogFile { name: name.to_owned(), bytes: 1, sha256: "0".repeat(64) };
        let mut own = entry.clone();
        own.id = "my-27b".to_owned();
        own.artifact = "my-27b.ninfer".to_owned();
        own.aliases.clear();
        own.layer = CatalogLayer::Operator;
        own.files = vec![pin("my-27b.ninfer"), pin("my-27b.ninfer.conversion.json")];
        assert_eq!(
            sidecar_fetch_command(&Catalog::from_entries(vec![own.clone()]), &dir.join("my-27b.ninfer"), Some(Path::new("ops.catalog.yaml"))),
            Some(format!("ignis-server model download my-27b --download-path {} --download-catalog ops.catalog.yaml", dir.display()))
        );
        own.files.truncate(1);
        assert_eq!(sidecar_fetch_command(&Catalog::from_entries(vec![own]), &dir.join("my-27b.ninfer"), None), None, "no sidecar to fetch");
    }

    #[test]
    fn a_named_artifact_wins_whether_or_not_it_is_there() {
        // AC1: `--model-artifact` is the operator's word. Present or missing, the
        // decision is the same — `main` owns the failure, not the downloader.
        let dir = PathBuf::from(DIR);
        let named = PathBuf::from("/elsewhere/custom.ninfer");
        let mut settings = settings(crate::config::DEFAULT_MODEL, &dir);
        settings.artifact = Some(&named);
        assert_eq!(
            artifact_source(&settings, nothing_exists, never_asked),
            ArtifactSource::Use(named.clone())
        );
        assert_eq!(
            artifact_source(&settings, |_| true, never_asked),
            ArtifactSource::Use(named)
        );
    }

    /// ADR 0064, spec 27b-16gb/04 §6: with no artifact named, the configured
    /// id is fitted to the card's class before the catalog is searched for
    /// its file — on a 16 GB card the 27B's default id starts the 16 GB
    /// entry; on a 32 GB card, or one of no known class, it is its own.
    #[test]
    fn a_start_with_no_artifact_loads_the_entry_that_serves_its_id_on_the_card() {
        use crate::config::profile::CardClass;
        let catalog = catalog::testing::built_in();
        assert_eq!(start_model(&catalog, crate::config::DEFAULT_MODEL, Some(&on(CardClass::Gb16))), Ok("qwen3.8-27b-16g".to_owned()));
        for card in [Some(&on(CardClass::Gb32)), Some(&on(CardClass::Gb96)), None] {
            assert_eq!(start_model(&catalog, crate::config::DEFAULT_MODEL, card), Ok(crate::config::DEFAULT_MODEL.to_owned()), "{card:?}");
        }
        assert_eq!(start_model(&catalog, "qwen3.8-27b-16g", Some(&on(CardClass::Gb32))), Ok("qwen3.8-27b-16g".to_owned()), "a 16 GB entry fits a larger card");
        assert_eq!(start_model(&catalog, "some-other-model", Some(&on(CardClass::Gb16))), Ok("some-other-model".to_owned()), "artifact_source's to answer");
        // The decision then finds the entry the start serves.
        let dir = PathBuf::from(DIR);
        let mut settings = settings("qwen3.8-27b-16g", &dir);
        settings.catalog = &catalog;
        assert_eq!(artifact_source(&settings, |_| true, never_asked), ArtifactSource::Use(dir.join("qwen3_8_27b_trellis_sc30-v2.ninfer")));
    }

    /// ADR 0108, GitHub #865: the file Qwen4-35B-A3B's family name answers
    /// with on each card, as a start naming `qwen4-35b-a3b` loads it and
    /// `model download qwen4-35b-a3b` fetches it: the NVFP4 file on a
    /// Blackwell card of 32 GB or more (the 32 GB class, a total of no class
    /// above it, the 96 GB class) and with no card read; the trellis file on
    /// every card older than Blackwell, whatever its memory, and on a
    /// Blackwell card below 32 GB, down to the 12 GB class, the trellis file's
    /// own (GitHub #863), so every card of these loads the family. The other
    /// file goes by its id: the trellis file beside the NVFP4 one, while the
    /// NVFP4 file's id is refused by class on a Blackwell card below 32 GB
    /// and by generation on an older card. Beside the download's own test of
    /// the family name (`command.rs`) and the catalog's
    /// (`catalog.rs`), it adds the start's half and the older cards of 32, 48
    /// and 96 GiB.
    #[test]
    fn qwen4_35b_a3bs_name_starts_and_fetches_nvfp4_on_blackwell_from_32gb_and_trellis_on_every_other_card() {
        use crate::config::profile::testing::{reading, rtx_5090};
        use crate::config::profile::CardReading;
        let catalog = catalog::testing::built_in();
        let (name, nvfp4, trellis) = ("qwen4-35b-a3b", "qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b-trellis-3bpw");
        let fetched = |id: &str, card: Option<&CardReading>| {
            command::entries_to_fetch(&catalog, &[id.to_owned()], false, crate::config::DEFAULT_MODEL, card).map(|entries| entries.into_iter().map(|entry| entry.id).collect::<Vec<_>>())
        };
        for card in [None, Some(rtx_5090())] {
            let card = card.as_ref();
            assert_eq!(start_model(&catalog, name, card), Ok(nvfp4.to_owned()), "{card:?}");
            assert_eq!(fetched(name, card), Ok(vec![nvfp4.to_owned()]), "{card:?}");
        }
        let (n, t) = (nvfp4, trellis);
        // The file chosen at 12, 16, 24, 32, 48 (a total of no class) and 96 GiB, and how the NVFP4 file's id is refused
        // where the trellis file is chosen.
        for (generation, (major, minor), chosen, nvfp4_refused) in [
            ("Ampere", (8, 6), [t, t, t, t, t, t], "model_above_gpu_generation"),
            // #953: 8.0 is Ampere, in a build that carries `80`.
            ("Ampere 8.0", (8, 0), [t, t, t, t, t, t], "model_above_gpu_generation"),
            ("Ada", (8, 9), [t, t, t, t, t, t], "model_above_gpu_generation"),
            ("Blackwell", (12, 0), [t, t, t, n, n, n], "model_above_card_class"),
        ] {
            for (gib, chosen) in [12u64, 16, 24, 32, 48, 96].into_iter().zip(chosen) {
                let card = reading(gib << 30, &format!("NVIDIA RTX ({generation}, {gib} GiB)"), major, minor);
                assert!(catalog.refusal_on(chosen, Some(&card)).is_none(), "{}: the file chosen loads there", card.name);
                assert_eq!(start_model(&catalog, name, Some(&card)), Ok(chosen.to_owned()), "{}", card.name);
                assert_eq!(fetched(name, Some(&card)), Ok(vec![chosen.to_owned()]), "{}", card.name);
                if chosen == nvfp4 {
                    assert_eq!(start_model(&catalog, trellis, Some(&card)), Ok(trellis.to_owned()), "{}", card.name);
                    assert_eq!(fetched(trellis, Some(&card)), Ok(vec![trellis.to_owned()]), "{}", card.name);
                } else {
                    assert_eq!(start_model(&catalog, nvfp4, Some(&card)).map_err(|refusal| refusal.code()), Err(nvfp4_refused), "{}", card.name);
                }
            }
        }
    }

    /// The start options a configuration resolves to on a card of `total`
    /// bytes, as `main` reads them (`config::resolve_on`, the probe injected).
    fn start_config_on(total: u64) -> crate::config::Config {
        start_config_with(&[], total)
    }

    /// [`start_config_on`] with `flags` on the command line.
    fn start_config_with(flags: &[&str], total: u64) -> crate::config::Config {
        start_config_reading(flags, crate::config::profile::Card::blackwell(total))
    }

    /// [`start_config_with`] on the card the probe reads as `card`.
    fn start_config_reading(flags: &[&str], card: crate::config::profile::Card) -> crate::config::Config {
        let card = move || card.clone();
        let flags: Vec<String> = flags.iter().map(|flag| flag.to_string()).collect();
        match crate::config::resolve_on(&flags, |_: &str| None, &crate::config::file::NoFiles, &card).expect("resolves") {
            crate::config::ConfigOutcome::Config(config) => config,
            other => panic!("expected a start, got {other:?}"),
        }
    }

    /// ADR 0064, `main`'s start path end to end: a start with no artifact
    /// named on a 16 GB card — the class `Config::card_class` reads from the
    /// probe's total — finds the entry that answers to the default id on
    /// disk and serves it under that entry's own id, its artifact and id over
    /// the start options, as a switch to it would serve it. On a 32 GB card
    /// the options are the start's own; so are they on the placeholder path,
    /// which loads no artifact. A 24 GB card (GitHub #480), whose class no
    /// built-in entry states, starts the 16 GB entry the same way.
    #[test]
    fn a_start_the_card_class_fitted_serves_the_answering_entry_under_its_own_id() {
        use crate::config::profile::CardClass;
        let catalog = catalog::testing::built_in();
        let dir = PathBuf::from(DIR);
        let options = start_config_on(16 << 30);
        assert_eq!(options.card_class(), Some(CardClass::Gb16));
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen3.8-27b-16g");
        let mut settings = settings(&served, &dir);
        settings.catalog = &catalog;
        let ArtifactSource::Use(path) = artifact_source(&settings, |_| true, never_asked) else { panic!("on disk") };
        let card = options.card();
        let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, card, &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
        assert_eq!((serving.model.as_str(), serving.artifact.as_deref()), ("qwen3.8-27b-16g", Some(dir.join("qwen3_8_27b_trellis_sc30-v2.ninfer").as_path())));
        let placeholder = served_start_options(options.clone(), &served, None, &catalog, card, &|_| panic!("no artifact, no header"));
        assert_eq!(placeholder.unwrap(), options, "a placeholder start loads nothing");

        let options = start_config_on(24 << 30);
        assert_eq!((options.basis.sources().profile_name.as_str(), options.card_class()), ("rtx-24gb", Some(CardClass::Gb24)));
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen3.8-27b-16g");
        let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
        assert_eq!((serving.model.as_str(), serving.artifact.as_deref()), ("qwen3.8-27b-16g", Some(path.as_path())));

        let options = start_config_on(crate::config::profile::RTX_5090_TOTAL_BYTES);
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, crate::config::DEFAULT_MODEL);
        let own = dir.join("qwen3_8_27b_nvfp4full-v2.ninfer");
        assert_eq!(served_start_options(options.clone(), &served, Some(&own), &catalog, options.card(), &|_| panic!("its own entry")).unwrap(), options);
    }

    /// Spec #630 (GitHub #638), `main`'s start path end to end: a start with
    /// no artifact named on a 12 GB card, an RTX 50 or an RTX 30, resolves
    /// `rtx-12gb` and serves the 27B's default id from the 12 GB entry under
    /// that entry's own id, its artifact and id over the start options, or
    /// fetches it when it is not on disk; a start naming a 16 GB entry is
    /// refused by name before anything is fetched. On a 16 GB card the
    /// default id is still the 16 GB entry's, and a start naming the 12 GB
    /// entry serves it by its own id.
    #[test]
    fn a_start_on_a_12gb_card_serves_the_12gb_entry_under_rtx_12gb() {
        use crate::config::profile::{testing::reading, Card, CardClass};
        let catalog = catalog::testing::built_in();
        let dir = PathBuf::from(DIR);
        let gib = |gib: f64| (gib * (1u64 << 30) as f64) as u64;
        for card in [Card::blackwell(gib(11.9)), Card::Read(reading(gib(11.8), "NVIDIA GeForce RTX 3060", 8, 6))] {
            let options = start_config_reading(&[], card.clone());
            assert_eq!((options.basis.sources().profile_name.as_str(), options.card_class()), ("rtx-12gb", Some(CardClass::Gb12)), "{card:?}");
            let served = start_model(&catalog, &options.model, options.card()).unwrap();
            assert_eq!(served, "qwen3.8-27b-12g", "{card:?}");
            let mut settings = settings(&served, &dir);
            settings.catalog = &catalog;
            let ArtifactSource::Use(path) = artifact_source(&settings, |_| true, never_asked) else { panic!("on disk") };
            assert_eq!(path, dir.join("qwen3_8_27b_trellis_ig28-v2.ninfer"));
            let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
            assert_eq!((serving.model.as_str(), serving.artifact.as_deref()), ("qwen3.8-27b-12g", Some(path.as_path())));
            assert_eq!(serving.basis.sources().profile_name, "rtx-12gb");
            let ArtifactSource::Download { entry, .. } = artifact_source(&settings, nothing_exists, |_, _| None) else { panic!("fetched") };
            assert_eq!(entry.id, "qwen3.8-27b-12g");

            let options = start_config_reading(&["--model-id", "qwen3.8-27b-16g"], card.clone());
            let refusal = start_model(&catalog, &options.model, options.card()).unwrap_err();
            assert_eq!(
                (refusal.code(), refusal.to_string().ends_with("qwen3.8-27b-16g needs a 16 GB card or larger (its catalog entry's card_class), and this card is of the 12 GB class")),
                ("model_above_card_class", true),
                "{refusal}"
            );
        }
        assert_eq!(start_model(&catalog, crate::config::DEFAULT_MODEL, Some(&on(CardClass::Gb16))), Ok("qwen3.8-27b-16g".to_owned()));
        for card in [on(CardClass::Gb16), on(CardClass::Gb32), rtx_3090()] {
            assert_eq!(start_model(&catalog, "qwen3.8-27b-12g", Some(&card)), Ok("qwen3.8-27b-12g".to_owned()), "{}: by its own id", card.name);
        }
    }

    /// Spec #701 (GitHub #706), `main`'s start path end to end:
    /// `--model-id qwen3.8-27b-abliterated` on a 12 GB card, an RTX 50, an
    /// RTX 30 or an RTX 40, resolves `rtx-12gb` and starts the uncensored
    /// variant's 12 GB build, which answers to it, under its own id, its
    /// artifact and id over the start options, when its artifact's header
    /// names the 27B's family, or fetches it when it is not on disk; a header
    /// of another family refuses the start before it loads, naming both. A
    /// start naming its 16 GB build is refused by name before anything is
    /// fetched. On a 16 GB card the id is still the 16 GB build's, and a start
    /// naming the 12 GB build serves it by its own id on every larger card.
    #[test]
    fn a_start_naming_the_uncensored_variant_on_a_12gb_card_serves_its_12gb_build_under_rtx_12gb() {
        use crate::config::profile::{testing::twelve_gb_cards, Card, CardClass};
        let catalog = catalog::testing::built_in();
        let dir = PathBuf::from(DIR);
        for card in twelve_gb_cards().map(Card::Read) {
            let options = start_config_reading(&["--model-id", "qwen3.8-27b-abliterated"], card.clone());
            assert_eq!((options.basis.sources().profile_name.as_str(), options.card_class()), ("rtx-12gb", Some(CardClass::Gb12)), "{card:?}");
            let served = start_model(&catalog, &options.model, options.card()).unwrap();
            assert_eq!(served, "qwen3.8-27b-abliterated-12g", "{card:?}");
            let mut settings = settings(&served, &dir);
            settings.catalog = &catalog;
            let ArtifactSource::Use(path) = artifact_source(&settings, |_| true, never_asked) else { panic!("on disk") };
            assert_eq!(path, dir.join("qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer"));
            let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
            assert_eq!((serving.model.as_str(), serving.artifact.as_deref()), ("qwen3.8-27b-abliterated-12g", Some(path.as_path())));
            assert_eq!(serving.basis.sources().profile_name, "rtx-12gb");
            let Err(StartRefusal::RefusedOnCard(refusal)) = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| Some(ModelFamily::FlashNext)) else {
                panic!("{card:?}: a header of another family refuses the start")
            };
            let said = refusal.to_string();
            for named in ["qwen3.8-27b-abliterated-12g lists it as an alias", "Qwen3.8-Flash-Next", "Qwen3.8-27B", "one model family"] {
                assert!(said.contains(named), "{named}: {said}");
            }
            let ArtifactSource::Download { entry, .. } = artifact_source(&settings, nothing_exists, |_, _| None) else { panic!("fetched") };
            assert_eq!(entry.id, "qwen3.8-27b-abliterated-12g");

            let options = start_config_reading(&["--model-id", "qwen3.8-27b-abliterated-16g"], card.clone());
            let refusal = start_model(&catalog, &options.model, options.card()).unwrap_err();
            let said = "qwen3.8-27b-abliterated-16g needs a 16 GB card or larger (its catalog entry's card_class), and this card is of the 12 GB class";
            assert_eq!((refusal.code(), refusal.to_string().ends_with(said)), ("model_above_card_class", true), "{refusal}");
        }
        assert_eq!(start_model(&catalog, "qwen3.8-27b-abliterated", Some(&on(CardClass::Gb16))), Ok("qwen3.8-27b-abliterated-16g".to_owned()));
        for card in [on(CardClass::Gb16), on(CardClass::Gb32), rtx_3090()] {
            assert_eq!(start_model(&catalog, "qwen3.8-27b-abliterated-12g", Some(&card)), Ok("qwen3.8-27b-abliterated-12g".to_owned()), "{}: by its own id", card.name);
        }
    }

    /// ADR 0064: an alias resolves only within one model family, by the
    /// artifact's header (ADR 0047). A start that has to fetch the entry
    /// answering to the default id knows the header only once the fetch has
    /// landed: an artifact of another family — or of none — then refuses the
    /// start before it loads, naming both families.
    #[test]
    fn a_start_whose_answering_entry_holds_another_family_is_refused_once_fetched() {
        let catalog = catalog::testing::built_in();
        let dir = PathBuf::from(DIR);
        let options = start_config_on(16 << 30);
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        let mut settings = settings(&served, &dir);
        settings.catalog = &catalog;
        let ArtifactSource::Download { entry, dir } = artifact_source(&settings, nothing_exists, |_, _| None) else { panic!("fetched") };
        let fetched = entry.artifact_path(&dir);
        for header in [Some(ModelFamily::FlashNext), None] {
            let Err(StartRefusal::RefusedOnCard(refusal)) = served_start_options(options.clone(), &served, Some(&fetched), &catalog, options.card(), &|_| header) else {
                panic!("{header:?}: refused")
            };
            let said = refusal.to_string();
            assert!(said.contains("qwen3.8-27b-16g lists it as an alias") && said.contains("one model family"), "{said}");
        }
    }

    /// ADR 0064, `main`'s start path end to end with the built-in catalog
    /// (GitHub #423): `--model-id qwen3.8-27b-abliterated` on a 16 GB card
    /// starts the abliterated 16 GB build, which answers to it, under its own
    /// id — its artifact and id over the start options — when its artifact's
    /// header names the 27B's family, the one both entries state; one of
    /// another family refuses the start before it loads, naming both. On a
    /// 32 GB card, a 96 GB one or one of no known class the id is its own
    /// entry's.
    #[test]
    fn a_start_naming_the_uncensored_variant_on_a_16gb_card_serves_its_16gb_build() {
        use crate::config::profile::CardClass;
        let catalog = catalog::testing::built_in();
        let dir = PathBuf::from(DIR);
        let options = start_config_with(&["--model-id", "qwen3.8-27b-abliterated"], 16 << 30);
        assert_eq!((options.model.as_str(), options.card_class()), ("qwen3.8-27b-abliterated", Some(CardClass::Gb16)));
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen3.8-27b-abliterated-16g");
        let mut settings = settings(&served, &dir);
        settings.catalog = &catalog;
        let ArtifactSource::Use(path) = artifact_source(&settings, |_| true, never_asked) else { panic!("on disk") };
        assert_eq!(path, dir.join("qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer"));
        let card = options.card();
        let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, card, &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
        assert_eq!((serving.model.as_str(), serving.artifact.as_deref()), ("qwen3.8-27b-abliterated-16g", Some(path.as_path())));
        let Err(StartRefusal::RefusedOnCard(refusal)) = served_start_options(options.clone(), &served, Some(&path), &catalog, card, &|_| Some(ModelFamily::FlashNext)) else {
            panic!("a header of another family refuses the start")
        };
        let said = refusal.to_string();
        for named in ["qwen3.8-27b-abliterated-16g lists it as an alias", "Qwen3.8-Flash-Next", "Qwen3.8-27B", "one model family"] {
            assert!(said.contains(named), "{named}: {said}");
        }

        for card in [Some(&on(CardClass::Gb32)), Some(&on(CardClass::Gb96)), None] {
            assert_eq!(start_model(&catalog, "qwen3.8-27b-abliterated", card), Ok("qwen3.8-27b-abliterated".to_owned()), "{card:?}");
        }
        let options = start_config_with(&["--model-id", "qwen3.8-27b-abliterated"], crate::config::profile::RTX_5090_TOTAL_BYTES);
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen3.8-27b-abliterated");
        let own = dir.join("qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer");
        assert_eq!(served_start_options(options.clone(), &served, Some(&own), &catalog, options.card(), &|_| panic!("its own entry")).unwrap(), options);
    }

    /// ADR 0064, `main`'s start path end to end with the built-in catalog
    /// (GitHub #473): `--model-id swift-1.5-27b` on a 16 GB card starts Swift
    /// 1.5's 16 GB build, which answers to it, under its own id, when its
    /// artifact's header names the 27B's family; one of another family
    /// refuses the start before it loads. `--model-id swift-1.5-27b-16g`
    /// names the build itself. On a 32 GB card, a 96 GB one or one of no
    /// known class `swift-1.5-27b` is the NVFP4 entry's.
    #[test]
    fn a_start_naming_swift_on_a_16gb_card_serves_its_16gb_build() {
        use crate::config::profile::CardClass;
        let catalog = catalog::testing::built_in();
        let dir = PathBuf::from(DIR);
        let options = start_config_with(&["--model-id", "swift-1.5-27b"], 16 << 30);
        assert_eq!((options.model.as_str(), options.card_class()), ("swift-1.5-27b", Some(CardClass::Gb16)));
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "swift-1.5-27b-16g");
        let mut settings = settings(&served, &dir);
        settings.catalog = &catalog;
        let ArtifactSource::Use(path) = artifact_source(&settings, |_| true, never_asked) else { panic!("on disk") };
        assert_eq!(path, dir.join("qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer"));
        let card = options.card();
        let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, card, &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
        assert_eq!((serving.model.as_str(), serving.artifact.as_deref()), ("swift-1.5-27b-16g", Some(path.as_path())));
        let Err(StartRefusal::RefusedOnCard(refusal)) = served_start_options(options.clone(), &served, Some(&path), &catalog, card, &|_| Some(ModelFamily::FlashNext)) else {
            panic!("a header of another family refuses the start")
        };
        let said = refusal.to_string();
        for named in ["swift-1.5-27b-16g lists it as an alias", "Qwen3.8-Flash-Next", "Qwen3.8-27B", "one model family"] {
            assert!(said.contains(named), "{named}: {said}");
        }
        assert_eq!(start_model(&catalog, "swift-1.5-27b-16g", card), Ok("swift-1.5-27b-16g".to_owned()), "named itself");

        for card in [Some(&on(CardClass::Gb32)), Some(&on(CardClass::Gb96)), None] {
            assert_eq!(start_model(&catalog, "swift-1.5-27b", card), Ok("swift-1.5-27b".to_owned()), "{card:?}");
        }
        let options = start_config_with(&["--model-id", "swift-1.5-27b"], crate::config::profile::RTX_5090_TOTAL_BYTES);
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "swift-1.5-27b");
        let mut own_settings = self::settings(&served, &dir);
        own_settings.catalog = &catalog;
        let ArtifactSource::Use(own) = artifact_source(&own_settings, |_| true, never_asked) else { panic!("on disk") };
        assert_eq!(own, dir.join("qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer"));
        assert_eq!(served_start_options(options.clone(), &served, Some(&own), &catalog, options.card(), &|_| panic!("its own entry")).unwrap(), options);
    }

    /// Spec #474, `main`'s start path on an RTX 3090 (24 GiB, 8.6): a start
    /// with no artifact named, under `rtx-24gb`, serves the 27B's default id
    /// from the 16 GB entry, which states no generation, under its own id, and
    /// one naming Swift 1.5 from Swift's 16 GB build (GitHub #529), and one
    /// naming Qwen4-35B-A3B from its trellis file (GitHub #862); one naming
    /// Flash-Next or the image model is refused before anything is fetched,
    /// by generation, naming the card and its capability.
    #[test]
    fn a_start_on_an_rtx_3090_serves_the_16gb_entry_and_refuses_the_blackwell_only_ones() {
        use crate::config::profile::Card;
        let catalog = catalog::testing::built_in();
        let options = start_config_reading(&[], Card::Read(rtx_3090()));
        assert_eq!(options.basis.sources().profile_name, "rtx-24gb");
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen3.8-27b-16g");
        let path = PathBuf::from(DIR).join("qwen3_8_27b_trellis_sc30-v2.ninfer");
        let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| Some(ModelFamily::Qwen38_27b)).unwrap();
        assert_eq!(serving.model, "qwen3.8-27b-16g");
        let options = start_config_reading(&["--model-id", "swift-1.5-27b"], Card::Read(rtx_3090()));
        assert_eq!(start_model(&catalog, &options.model, options.card()).unwrap(), "swift-1.5-27b-16g");
        let options = start_config_reading(&["--model-id", "qwen4-35b-a3b"], Card::Read(rtx_3090()));
        assert_eq!(start_model(&catalog, &options.model, options.card()).unwrap(), "qwen4-35b-a3b-trellis-3bpw");
        for model in ["qwen3.8-flash-next", "ignis-image-2.1-turbo"] {
            let options = start_config_reading(&["--model-id", model], Card::Read(rtx_3090()));
            let refusal = start_model(&catalog, &options.model, options.card()).unwrap_err();
            assert_eq!(refusal.code(), "model_above_gpu_generation", "{model}");
            assert!(refusal.to_string().contains("NVIDIA GeForce RTX 3090 (compute capability 8.6), is of the Ampere generation"), "{refusal}");
        }
    }

    /// GitHub #962, #963, `main`'s start path: a start naming the uncensored
    /// variant's name, `qwen4-35b-a3b-abliterated`, and no artifact serves
    /// Qwen4-35B-A3B's uncensored NVFP4 file under its own id on an RTX 5090
    /// and its uncensored trellis file on an RTX 3090, finds the one `.ignis`
    /// file under `--download-path` and fetches it when it is not there. The
    /// file's header is held to the model's family: one of another family
    /// refuses the start before the load, naming both. The NVFP4 file's id on
    /// an RTX 3090 is refused by name.
    #[test]
    fn a_start_naming_the_uncensored_qwen4_serves_the_file_its_card_loads_under_its_own_id() {
        use crate::config::profile::Card;
        let catalog = catalog::testing::built_in();
        let (name, trellis, nvfp4) = ("qwen4-35b-a3b-abliterated", "qwen4-35b-a3b-abliterated-trellis-3bpw", "qwen4-35b-a3b-abliterated-nvfp4");
        for (card, id, file) in [
            (crate::config::profile::testing::rtx_5090(), nvfp4, "qwen4_35b_a3b_abliterated_nvfp4.ignis"),
            (rtx_3090(), trellis, "qwen4_35b_a3b_abliterated.ignis"),
        ] {
            let options = start_config_reading(&["--model-id", name], Card::Read(card.clone()));
            let served = start_model(&catalog, &options.model, options.card()).unwrap();
            assert_eq!(served, id, "{}", card.name);
            let dir = PathBuf::from(DIR);
            let mut named = settings(&served, &dir);
            named.catalog = &catalog;
            let ArtifactSource::Use(path) = artifact_source(&named, |_| true, never_asked) else { panic!("on disk") };
            assert_eq!(path, dir.join(file));
            let ArtifactSource::Download { entry, .. } = artifact_source(&named, |_| false, |_, _| None) else { panic!("fetched") };
            assert_eq!((entry.id.as_str(), entry.artifact.as_str()), (id, file));
            let serving = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| Some(ModelFamily::Qwen4_35bA3b)).unwrap();
            assert_eq!(serving.model, id, "{}", card.name);
        }
        let by_id = start_config_reading(&["--model-id", trellis], Card::Read(rtx_3090()));
        assert_eq!(start_model(&catalog, &by_id.model, by_id.card()).unwrap(), trellis, "by its own id");
        let refused = start_config_reading(&["--model-id", nvfp4], Card::Read(rtx_3090()));
        let refusal = start_model(&catalog, &refused.model, refused.card()).unwrap_err();
        assert_eq!(refusal.code(), "model_above_gpu_generation");
        assert!(refusal.to_string().starts_with("qwen4-35b-a3b-abliterated-nvfp4 "), "{refusal}");
    }

    /// GitHub #808, `main`'s start path on an RTX 5090: a start naming
    /// `qwen4-35b-a3b-trellis-3bpw` and no artifact finds the catalog entry's
    /// one `.ignis` file under `--download-path`, asks nothing, and prepares
    /// the model from it under its own id, with no sidecar beside it (the
    /// reduced model the converter wrote, repacked as one file under the
    /// entry's name). Spec #842: a start naming the family's name,
    /// `qwen4-35b-a3b`, which found that file until 0.12.0, serves the card's
    /// default entry, the NVFP4 file, and fetches it: the trellis file on disk
    /// does not answer for it. A start naming no model still serves the 27B,
    /// the default: Qwen4-35B-A3B's file on disk changes nothing, and the
    /// 27B's is what it fetches.
    // The reduced artifact is the load tests' helper, built without `cuda`.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn a_start_naming_qwen4_35b_a3b_loads_its_ignis_file_from_the_download_path() {
        use ignis_artifact::ignis::pack::{repack, Layout, Repack};
        let catalog = catalog::testing::built_in();
        let entry = catalog.entry("qwen4-35b-a3b-trellis-3bpw").expect("built in");
        let converted = crate::load::tests::qwen4_artifact("start-from-catalog");
        let dir = converted.0.parent().unwrap().join("models");
        std::fs::create_dir(&dir).unwrap();
        let options = Repack { main: converted.0.clone(), companions: Vec::new(), smallest_card_gb: 32, version: 1, date: "2026-12-05".into() };
        let file = repack(&options, &entry.artifact_path(&dir), Layout::One, &mut |_| {}).expect("it repacks");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "one file, no sidecar");

        let dir_text = dir.display().to_string();
        let options = start_config_with(&["--model-id", "qwen4-35b-a3b-trellis-3bpw", "--profile", "none", "--download-path", &dir_text], crate::config::profile::RTX_5090_TOTAL_BYTES);
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen4-35b-a3b-trellis-3bpw", "its own entry");
        let mut named = settings(&served, &options.model_download_path);
        named.catalog = &catalog;
        let ArtifactSource::Use(path) = artifact_source(&named, |path| path.exists(), never_asked) else { panic!("on disk") };
        assert_eq!(path, file);
        let options = served_start_options(options.clone(), &served, Some(&path), &catalog, options.card(), &|_| panic!("its own entry")).unwrap();
        let prepared = crate::load::prepare_model(&options, &path).unwrap_or_else(|refused| panic!("{refused}"));
        assert_eq!((prepared.family, prepared.model.as_str()), (ModelFamily::Qwen4_35bA3b, "qwen4-35b-a3b-trellis-3bpw"));

        let by_name = start_config_with(&["--model-id", "qwen4-35b-a3b", "--profile", "none", "--download-path", &dir_text], crate::config::profile::RTX_5090_TOTAL_BYTES);
        let served = start_model(&catalog, &by_name.model, by_name.card()).unwrap();
        assert_eq!(served, "qwen4-35b-a3b-nvfp4", "the family's name is served by the card's default entry");
        let mut named = settings(&served, &by_name.model_download_path);
        named.catalog = &catalog;
        let ArtifactSource::Download { entry, .. } = artifact_source(&named, |path| path.exists(), |_, _| None) else { panic!("fetched") };
        assert_eq!((entry.id.as_str(), entry.artifact.as_str()), ("qwen4-35b-a3b-nvfp4", "qwen4_35b_a3b_nvfp4.ignis"));

        let options = start_config_with(&["--download-path", &dir_text], crate::config::profile::RTX_5090_TOTAL_BYTES);
        let served = start_model(&catalog, &options.model, options.card()).unwrap();
        assert_eq!(served, "qwen3.8-27b", "the default model");
        let mut default = settings(&served, &options.model_download_path);
        default.catalog = &catalog;
        let ArtifactSource::Download { entry, .. } = artifact_source(&default, |path| path.exists(), |_, _| None) else { panic!("fetched") };
        assert_eq!((entry.id.as_str(), entry.artifact.as_str()), ("qwen3.8-27b", "qwen3_8_27b_nvfp4full-v2.ninfer"));
    }

    /// ADR 0064: a start whose model no entry loads on this card is
    /// refused naming both classes — the default model on a 16 GB card in a
    /// catalog without the 16 GB 27B.
    #[test]
    fn a_start_with_no_artifact_the_card_cannot_load_is_refused_naming_both_classes() {
        use crate::config::profile::CardClass;
        let refusal = start_model(&catalog::testing::thirty_two(), crate::config::DEFAULT_MODEL, Some(&on(CardClass::Gb16))).unwrap_err();
        assert_eq!(
            (refusal.code(), refusal.to_string()),
            ("model_above_card_class", "qwen3.8-27b needs a 32 GB card or larger (its catalog entry's card_class), and this card is of the 16 GB class".to_owned())
        );
        let refusal = start_model(&catalog::testing::built_in(), "Qwen3.8-Flash-Next", Some(&on(CardClass::Gb16))).unwrap_err();
        assert!(refusal.to_string().contains("qwen3.8-flash-next needs a 32 GB card"), "{refusal}");
    }

    #[test]
    fn a_build_that_cannot_run_the_model_never_downloads_it() {
        // AC1: no `cuda`, no download — `make mock` and every CPU test job
        // stay off the network by construction, not by remembering a flag.
        let dir = PathBuf::from(DIR);
        let mut settings = settings(crate::config::DEFAULT_MODEL, &dir);
        settings.supported = false;
        assert_eq!(
            artifact_source(&settings, nothing_exists, never_asked),
            ArtifactSource::Placeholder(PlaceholderReason::NotSupported)
        );
    }

    #[test]
    fn an_unknown_model_falls_through_to_the_placeholder() {
        let dir = PathBuf::from(DIR);
        let settings = settings("some-other-model", &dir);
        assert_eq!(
            artifact_source(&settings, nothing_exists, never_asked),
            ArtifactSource::Placeholder(PlaceholderReason::UnknownModel)
        );
    }

    #[test]
    fn an_artifact_already_on_disk_is_loaded_and_not_fetched_again() {
        // The everyday case on a machine that has the model: nothing is
        // asked, nothing is downloaded, and the path is the flat one.
        let dir = PathBuf::from(DIR);
        let settings = settings(crate::config::DEFAULT_MODEL, &dir);
        let expected = dir.join(&default_entry().artifact);
        let probed = std::cell::RefCell::new(Vec::new());
        let source = artifact_source(
            &settings,
            |p| {
                probed.borrow_mut().push(p.to_path_buf());
                true
            },
            never_asked,
        );
        assert_eq!(source, ArtifactSource::Use(expected.clone()));
        assert_eq!(probed.into_inner(), vec![expected]);
    }

    #[test]
    fn downloads_off_keeps_the_placeholder_and_asks_nothing() {
        let dir = PathBuf::from(DIR);
        let mut settings = settings(crate::config::DEFAULT_MODEL, &dir);
        settings.enabled = false;
        assert_eq!(
            artifact_source(&settings, nothing_exists, never_asked),
            ArtifactSource::Placeholder(PlaceholderReason::DownloadsDisabled)
        );
    }

    #[test]
    fn downloads_off_still_loads_an_artifact_that_is_there() {
        // `--download-enabled false` forbids the download, not the model: a file
        // already on disk is still what the server loads.
        let dir = PathBuf::from(DIR);
        let mut settings = settings(crate::config::DEFAULT_MODEL, &dir);
        settings.enabled = false;
        assert_eq!(
            artifact_source(&settings, |_| true, never_asked),
            ArtifactSource::Use(dir.join(&default_entry().artifact))
        );
    }

    #[test]
    fn a_tty_is_asked_and_yes_downloads() {
        let dir = PathBuf::from(DIR);
        let settings = settings(crate::config::DEFAULT_MODEL, &dir);
        let source = artifact_source(&settings, nothing_exists, |entry, path| {
            // The question knows what it is about to spend, and where.
            assert_eq!(entry.id, crate::config::DEFAULT_MODEL);
            assert_eq!(path, dir.join(&entry.artifact));
            Some(true)
        });
        assert_eq!(
            source,
            ArtifactSource::Download {
                entry: default_entry().clone(),
                dir: dir.clone()
            }
        );
    }

    #[test]
    fn a_tty_that_says_no_keeps_the_placeholder() {
        let dir = PathBuf::from(DIR);
        let settings = settings(crate::config::DEFAULT_MODEL, &dir);
        assert_eq!(
            artifact_source(&settings, nothing_exists, |_, _| Some(false)),
            ArtifactSource::Placeholder(PlaceholderReason::Declined)
        );
    }

    #[test]
    fn nobody_to_ask_downloads() {
        // A container or a daemon: no TTY, so no question — and coming up on
        // the placeholder would be the wrong surprise.
        let dir = PathBuf::from(DIR);
        let settings = settings(crate::config::DEFAULT_MODEL, &dir);
        assert_eq!(
            artifact_source(&settings, nothing_exists, |_, _| None),
            ArtifactSource::Download {
                entry: default_entry().clone(),
                dir
            }
        );
    }

    /// Spec model-download/02 AC 10: the decision is the same pure function
    /// over the merged catalog, so an operator's entry is fetched, found and
    /// loaded exactly as a built-in one is — and a built-in id other than
    /// the default one too.
    #[test]
    fn an_operator_entry_and_any_built_in_one_take_the_same_decision() {
        let operator = catalog::parse_operator(
            "models:
  - id: acme-ft
    repo: acme/ft
    revision: v1
    artifact: acme_ft.ninfer
    card_class: 32
    files:
      - { name: acme_ft.ninfer.conversion.json, bytes: 10, sha256: 0000000000000000000000000000000000000000000000000000000000000001 }
      - { name: acme_ft.ninfer, bytes: 20, sha256: 0000000000000000000000000000000000000000000000000000000000000002 }
",
            crate::config::file::Format::Yaml,
            "acme.yaml",
        )
        .expect("valid");
        let dir = PathBuf::from(DIR);
        for id in ["acme-ft", "qwen3.8-flash-next", "qwen3.8-27b-abliterated"] {
            let mut settings = settings(id, &dir);
            settings.catalog = &operator;
            let entry = operator.entry(id).expect("listed");
            assert_eq!(
                artifact_source(&settings, nothing_exists, |asked, _| {
                    assert_eq!(asked, entry);
                    None
                }),
                ArtifactSource::Download { entry: entry.clone(), dir: dir.clone() },
                "{id}"
            );
            assert_eq!(artifact_source(&settings, |_| true, never_asked), ArtifactSource::Use(dir.join(&entry.artifact)), "{id}");
        }
        // Without the operator's catalog, its id is just an unknown model.
        assert_eq!(
            artifact_source(&settings("acme-ft", &dir), nothing_exists, never_asked),
            ArtifactSource::Placeholder(PlaceholderReason::UnknownModel)
        );
    }

    /// Spec model-download/02 AC 5, one cell each: the configured token wins
    /// everywhere; `HF_TOKEN` reaches Hugging Face itself and nothing else;
    /// otherwise no token.
    #[test]
    fn the_token_is_the_configured_one_else_hf_token_for_hugging_face_only() {
        let configured = ApiKey::new("tok-configured");
        let token = |endpoint: &str, configured: Option<&ApiKey>, hf: Option<&str>| {
            bearer_token(endpoint, configured, hf).map(|key| key.as_str().to_owned())
        };
        let hf = "https://huggingface.co";
        let mirror = "https://artifactory.example.com/api/huggingfaceml/hf-remote";
        // download.token set: it wins, whatever the endpoint and HF_TOKEN.
        assert_eq!(token(hf, Some(&configured), Some("hf_personal")).as_deref(), Some("tok-configured"));
        assert_eq!(token(mirror, Some(&configured), Some("hf_personal")).as_deref(), Some("tok-configured"));
        assert_eq!(token(mirror, Some(&configured), None).as_deref(), Some("tok-configured"));
        // Unset: HF_TOKEN, on huggingface.co only (any case, any port, a
        // trailing slash or a path).
        assert_eq!(token(hf, None, Some("hf_personal")).as_deref(), Some("hf_personal"));
        assert_eq!(token("https://HuggingFace.co/", None, Some("hf_personal")).as_deref(), Some("hf_personal"));
        assert_eq!(token(mirror, None, Some("hf_personal")), None, "a mirror never gets a personal Hugging Face credential");
        for lookalike in ["https://huggingface.co.example.com", "https://cdn-lfs.huggingface.co", "http://127.0.0.1:8080"] {
            assert_eq!(token(lookalike, None, Some("hf_personal")), None, "{lookalike}");
        }
        // Neither: none. An empty value is no value.
        assert_eq!(token(hf, None, None), None);
        assert_eq!(token(hf, None, Some("  ")), None);
        assert_eq!(token(hf, Some(&ApiKey::new("")), Some("hf_personal")).as_deref(), Some("hf_personal"));
    }

    /// A stdin that fails instead of answering (a pipe that broke, a byte
    /// sequence `read_line` cannot decode).
    struct FailingInput;

    impl std::io::Read for FailingInput {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("stdin is gone"))
        }
    }

    impl std::io::BufRead for FailingInput {
        fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
            Err(std::io::Error::other("stdin is gone"))
        }
        fn consume(&mut self, _: usize) {}
    }

    #[test]
    fn the_question_names_the_size_the_source_and_the_destination() {
        // AC6: what the operator is about to spend, where it comes from and
        // where it lands — all three in the question, on the stream the
        // caller gives it (stderr in `ask_on_terminal`, never stdout, which
        // carries the lines `mk/windows/common.ps1` parses).
        let entry = default_entry();
        let path = PathBuf::from(DIR).join(&entry.artifact);
        let mut out = Vec::new();
        let answered = ask(entry, &path, "https://huggingface.co", &mut out, &mut &b"y\n"[..]);
        let asked = String::from_utf8(out).expect("utf-8");
        assert!(answered);
        assert!(asked.contains(&entry.id), "{asked}");
        assert!(asked.contains(&format!("https://huggingface.co/{}", entry.repo)), "{asked}");
        assert!(asked.contains("18.1 GiB"), "{asked}");
        assert!(asked.contains(&path.display().to_string()), "{asked}");
        assert!(asked.contains("[y/N]"), "{asked}");
    }

    /// Spec model-download/02 AC 11: the question names the endpoint the
    /// bytes will come from — a mirror, when one is configured — never a
    /// hard-coded Hugging Face.
    #[test]
    fn the_question_names_the_configured_endpoint() {
        let entry = default_entry();
        let path = PathBuf::from(DIR).join(&entry.artifact);
        let mut out = Vec::new();
        ask(entry, &path, "https://mirror.example.com/hf/", &mut out, &mut &b"n\n"[..]);
        let asked = String::from_utf8(out).expect("utf-8");
        assert!(asked.contains(&format!("https://mirror.example.com/hf/{}", entry.repo)), "{asked}");
        assert!(!asked.contains("huggingface.co"), "{asked}");
    }

    #[test]
    fn only_a_plain_yes_spends_the_bandwidth() {
        // AC6: EOF reads as no, and so does everything that is not a yes —
        // 19.4 GB is not something to spend on a stray Enter.
        let entry = default_entry();
        let path = PathBuf::from(DIR).join(&entry.artifact);
        for (answer, want) in [
            ("y\n", true),
            ("Y\n", true),
            ("yes\n", true),
            ("  yes  \n", true),
            ("n\n", false),
            ("\n", false),
            ("later\n", false),
            ("", false), // EOF: stdin closed without an answer
        ] {
            let mut out = Vec::new();
            assert_eq!(
                ask(entry, &path, "https://huggingface.co", &mut out, &mut answer.as_bytes()),
                want,
                "{answer:?}"
            );
        }
    }

    #[test]
    fn a_stdin_that_cannot_be_read_is_a_no() {
        // The terminal was there (`ask_on_terminal` checked), so a read that
        // fails is not "nobody to ask" — it is an operator who never said
        // yes, and the fail-closed answer is the one that downloads nothing.
        let entry = default_entry();
        let path = PathBuf::from(DIR).join(&entry.artifact);
        let mut out = Vec::new();
        assert!(!ask(entry, &path, "https://huggingface.co", &mut out, &mut FailingInput));
    }
}
