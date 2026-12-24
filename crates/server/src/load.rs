//! Loading a model (spec model-switch/01): the sequence `main` has always
//! run at start — find, verify and name the artifact, check the start
//! options against it, build its template, then load it on the GPU and start
//! its engine — as two functions the model switch runs too.
//!
//! [`prepare_model`] is everything that can refuse a load short of the GPU;
//! [`load_model`] is the load itself. The split is what lets a switch refuse
//! a bad target while the old model is still serving. The image model (ADR
//! 0050) takes the same two steps: its artifact verified, then its runner
//! loaded (spec image-model/05). Start-up code, not the
//! per-token path: its logging is the once-per-load kind (`hotpath_lint`
//! watches `runtime.rs`, the scheduler construction it calls into).
//!
//! A 27B load may run at other values than the configured ones: its
//! adaptation lowers what the VRAM plan refuses ([`crate::adaptation`], ADR
//! 0063). What the load kept is what it serves from then on: the vision
//! processor is built before the load at the configured context, to check
//! the model contract, and served at the context the load runs
//! (`serve_vision`); `ignis.model.loaded` names the kept values; and a VRAM
//! plan refused after every adaptation reads as the plan's deficit and the
//! adaptations tried.

use std::sync::Arc;

use ignis_core::compute::{ModelFamily, ModelKind};
use ignis_core::image::ImageRunner;
use ignis_core::{ConcreteScheduler, SchedulerConfig, TokenId};

use crate::runtime::EngineShape;

/// The mock-backed scheduler (ADR 0006, CPU-only): what serves when no
/// artifact is configured, or the binary was not built with `--features
/// cuda` — the entrypoint never silently blocks startup on a missing GPU
/// backend.
pub fn mock_scheduler(model: &str, default_max_tokens: u32) -> Box<dyn ignis_core::Scheduler> {
    let compute: Arc<dyn ignis_core::Compute> = Arc::new(ignis_core::mock::MockCompute::new());
    Box::new(ConcreteScheduler::with_config(
        SchedulerConfig {
            model: model.into(),
            // ADR 0045: the operator's default cap holds on the mock too.
            default_max_tokens,
            ..SchedulerConfig::default()
        },
        compute,
    ))
}

/// The one count of request ids every model this process loads draws from:
/// a switch or a reload builds a new scheduler, and its requests go on from
/// where the last load's stopped, so a `request_id` in the log names one
/// request for the process's life (ADR 0012), not one per load.
fn process_request_ids() -> ignis_core::RequestIds {
    static IDS: std::sync::OnceLock<ignis_core::RequestIds> = std::sync::OnceLock::new();
    IDS.get_or_init(ignis_core::RequestIds::default).clone()
}

/// The engine over a loaded `scheduler`, its request ids drawn from
/// [`process_request_ids`], and its model thread's handle: how every model
/// this process serves text with starts — the start-up load, a switch's, a
/// reload's ([`load_model`]), and the placeholder ([`placeholder_model`]).
fn start_engine(mut scheduler: Box<dyn ignis_core::Scheduler>) -> (crate::engine::Engine, std::thread::JoinHandle<()>) {
    scheduler.share_request_ids(process_request_ids());
    crate::engine::Engine::with_clock_and_driver(scheduler, Arc::new(crate::telemetry::SystemClock))
}

/// What a start with no artifact serves as `model`: the mock compute under
/// the plain template, its engine started as a load's is.
pub fn placeholder_model(model: &str, default_max_tokens: u32) -> crate::ActiveModel {
    let (engine, driver) = start_engine(mock_scheduler(model, default_max_tokens));
    crate::ActiveModel::new(engine, Arc::new(crate::template::SimpleTemplateProvider)).with_driver(driver)
}

/// Why loading a model refused (spec model-switch/01): each variant is one
/// of the refusals the start-up load has always logged under its own event
/// name ([`LoadError::log`], which `main` calls before it exits). The model
/// switch meets the same refusals and does not stop the process: it reports
/// one through its `Display` as the `reason` of `ignis.model.switch_failed`
/// and of `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// The artifact path names no file (`ignis.artifact.missing`).
    ArtifactMissing,
    /// No sidecar to verify the artifact against
    /// (`ignis.artifact.sidecar_missing`).
    SidecarMissing(String),
    /// The artifact did not verify, or its identity could not be read
    /// (`ignis.artifact.load_failed`).
    ArtifactInvalid(String),
    /// The start options and the artifact's model disagree
    /// (`ignis.config.model_mismatch`, spec flash-next/04).
    ModelMismatch(String),
    /// A default thinking budget with no close to force
    /// (`ignis.config.thinking_budget_inert`, spec server/08).
    ThinkingBudgetInert(String),
    /// A thinking default the template cannot honour
    /// (`ignis.config.thinking_invalid`, GitHub #68).
    ThinkingInvalid(String),
    /// The artifact's vision processor does not fit the model contract
    /// (`ignis.vision.processor_invalid`, GitHub #179).
    VisionProcessorInvalid(String),
    /// Vision is on, and Flash-Next's vision companion is missing beside the
    /// artifact or is not its own (`ignis.vision.companion_refused`, GitHub
    /// #557, ADR 0087): the refusal names the file.
    VisionCompanion(ignis_core::flash_next_vision::CompanionRefused),
    /// The load drafts with DFlash2, and the model's drafter -- the `dflash2`
    /// part of its `.ignis` file, or its container beside the artifact -- is
    /// missing, incomplete or another model's
    /// (`ignis.model.dflash2_drafter_refused`, GitHub #816): the refusal
    /// names the file or the part.
    Dflash2Drafter(String),
    /// `generation_config.json` carries no `eos_token_id`
    /// (`ignis.model.eos_missing`): a backend that can never stop on EOS
    /// would run every request to its cap.
    EosMissing,
    /// The model needs a route the card does not run
    /// (`ignis.model.route_unsupported`, GitHub #456): kernels this build
    /// compiles for its arch-specific Blackwell targets alone.
    RouteUnsupported(String),
    /// The GPU load itself failed (`ignis.model.load_failed`).
    LoadFailed(String),
    /// `model.point_head_cells` or `model.box_head_cells` is set past the
    /// largest image the loaded file's heads were measured to answer on
    /// (`ignis.config.head_cells_unmeasured`, GitHub #1011): it would serve
    /// a size nobody measured. Or `model.point_enlarge_cells` is set under the
    /// smallest they were measured to pass on enlarged (GitHub #1027). The
    /// refusal names the field and the bound.
    HeadCellsUnmeasured(String),
    /// A host plan refused the load -- Flash-Next's, or the 27B's (ADR
    /// 0062): not enough RAM for its pinned lines and the margin
    /// (`ignis.model.load_failed`; the lines in bytes are
    /// `ignis.runtime.flash_next_host_plan_refused`'s or
    /// `ignis.runtime.qwen27b_host_plan_refused`'s).
    HostPlan(ignis_core::residency::HostPlanError),
}

impl From<crate::runtime::Qwen27bLoadError> for LoadError {
    fn from(error: crate::runtime::Qwen27bLoadError) -> Self {
        match error {
            crate::runtime::Qwen27bLoadError::HostPlan(refusal) => Self::HostPlan(refusal),
            // The VRAM plan's refusal reads as it always did: its deficit and
            // the adaptations tried (ADR 0063).
            crate::runtime::Qwen27bLoadError::VramPlan(refusal) => Self::LoadFailed(refusal.to_string()),
            crate::runtime::Qwen27bLoadError::Other(message) => Self::LoadFailed(message),
        }
    }
}

impl From<crate::runtime::FlashNextLoadError> for LoadError {
    fn from(error: crate::runtime::FlashNextLoadError) -> Self {
        match error {
            crate::runtime::FlashNextLoadError::HostPlan(refusal) => Self::HostPlan(refusal),
            crate::runtime::FlashNextLoadError::PinnedExperts(refusal) => Self::LoadFailed(refusal.to_string()),
            crate::runtime::FlashNextLoadError::Other(message) => Self::LoadFailed(message),
        }
    }
}

impl LoadError {
    /// A Flash-Next load's failure under `config`: a pinned hot set it cannot
    /// hold names its budget as `config` took it (GitHub #329 item 12) -- the
    /// flag, the environment variable, the file key or the profile -- and
    /// anything else reads as [`LoadError::from`] has it.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn from_flash_next(error: crate::runtime::FlashNextLoadError, config: &crate::config::Config) -> Self {
        match error {
            crate::runtime::FlashNextLoadError::PinnedExperts(refusal) => {
                Self::LoadFailed(refusal.naming(&config.basis.resolution().spelled("vram", "pinned_expert_bytes")))
            }
            error => Self::from(error),
        }
    }
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ArtifactMissing => write!(f, "no such file"),
            Self::EosMissing => write!(f, "generation_config.json has no eos_token_id"),
            Self::SidecarMissing(message)
            | Self::ArtifactInvalid(message)
            | Self::ModelMismatch(message)
            | Self::ThinkingBudgetInert(message)
            | Self::ThinkingInvalid(message)
            | Self::VisionProcessorInvalid(message)
            | Self::RouteUnsupported(message)
            | Self::Dflash2Drafter(message)
            | Self::HeadCellsUnmeasured(message)
            | Self::LoadFailed(message) => write!(f, "{message}"),
            Self::VisionCompanion(refusal) => write!(f, "{refusal}"),
            Self::HostPlan(refusal) => write!(f, "{refusal}"),
        }
    }
}

impl LoadError {
    /// A missing sidecar's refusal, naming `command`, the command that
    /// fetches it, when there is one (GitHub #497,
    /// [`crate::download::sidecar_fetch_command`]). Every other refusal is
    /// returned as it is.
    pub fn naming_the_fetch(self, command: Option<String>) -> Self {
        match (self, command) {
            (Self::SidecarMissing(error), Some(command)) => {
                Self::SidecarMissing(format!("{error}; the catalog lists it: `{command}` fetches the sidecar beside it and keeps the artifact"))
            }
            (other, _) => other,
        }
    }

    /// Log the refusal of `artifact` under the event name the start-up load
    /// has always used for it, with `outcome` (what happens next: "refusing
    /// to start") as the message. Event names are static in `tracing`, so
    /// each variant names its own.
    pub fn log(&self, artifact: &std::path::Path, outcome: &str) {
        let artifact = artifact.display();
        match self {
            Self::ArtifactMissing => tracing::error!(
                name: "ignis.artifact.missing",
                %artifact,
                "no such file — {outcome}; drop --model-artifact/IGNIS_MODEL_ARTIFACT to fetch the model into --download-path instead"
            ),
            Self::SidecarMissing(error) => {
                tracing::error!(name: "ignis.artifact.sidecar_missing", %artifact, %error, "{outcome}")
            }
            Self::ArtifactInvalid(error) => {
                tracing::error!(name: "ignis.artifact.load_failed", %artifact, %error, "{outcome}")
            }
            Self::ModelMismatch(error) => tracing::error!(name: "ignis.config.model_mismatch", %error, "{outcome}"),
            Self::ThinkingBudgetInert(error) => {
                tracing::error!(name: "ignis.config.thinking_budget_inert", %error, "{outcome}")
            }
            Self::ThinkingInvalid(error) => tracing::error!(name: "ignis.config.thinking_invalid", %error, "{outcome}"),
            Self::HeadCellsUnmeasured(error) => {
                tracing::error!(name: "ignis.config.head_cells_unmeasured", %artifact, %error, "{outcome}")
            }
            Self::VisionProcessorInvalid(error) => {
                tracing::error!(name: "ignis.vision.processor_invalid", %error, "{outcome}")
            }
            Self::VisionCompanion(error) => {
                tracing::error!(name: "ignis.vision.companion_refused", %artifact, %error, "{outcome}")
            }
            Self::Dflash2Drafter(error) => {
                tracing::error!(name: "ignis.model.dflash2_drafter_refused", %artifact, %error, "{outcome}")
            }
            Self::EosMissing => tracing::error!(
                name: "ignis.model.eos_missing",
                %artifact,
                "generation_config.json has no eos_token_id — {outcome}"
            ),
            Self::RouteUnsupported(error) => {
                tracing::error!(name: "ignis.model.route_unsupported", %artifact, %error, "{outcome}")
            }
            Self::LoadFailed(error) => tracing::error!(name: "ignis.model.load_failed", %artifact, %error, "{outcome}"),
            Self::HostPlan(error) => tracing::error!(name: "ignis.model.load_failed", %artifact, %error, "{outcome}"),
        }
    }
}

/// A model load with everything that can refuse it short of the GPU already
/// done (spec model-switch/01): the artifact found, verified and named, the
/// start options checked against its model, its template, thinking close and
/// vision processor built. [`load_model`] finishes it.
///
/// The split is what lets a model switch refuse a bad target — a wrong path,
/// a checksum that is not clean, flags the target cannot take — while the
/// old model is still serving: only [`load_model`] needs the GPU the old
/// model holds.
pub struct PreparedModel {
    /// The container the load opens.
    pub artifact: std::path::PathBuf,
    /// The id the load is served under ([`crate::config::Config::for_family`]).
    pub model: String,
    /// The artifact's model (ADR 0043).
    pub family: ModelFamily,
    /// The start options the load runs with.
    config: crate::config::Config,
    /// What only a text model's load prepares; `None` for the image model,
    /// whose runner — the adapter [`cuda_image_runner`] builds — reads the
    /// tokenizer and templates itself (spec image-model/03 §Seams, 05).
    text: Option<PreparedText>,
}

/// The template, thinking close and vision processor of a text model's load.
struct PreparedText {
    provider: crate::artifact_template::ArtifactTemplateProvider,
    /// The vision processor, checked against the model contract at the
    /// configured context; [`load_model`] serves it at the context the load
    /// runs ([`serve_vision`]).
    processor: Option<ignis_artifact::vision::VisionProcessor>,
    /// The vision processor's largest item at the configured context, in
    /// tokens: what the encoder's workspace is sized for (a load that adapts
    /// its context lowers it with the envelope, `EngineShape::at`).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    item_bound: Option<u64>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    eos: Option<TokenId>,
    /// GitHub #886: the speed options this model runs, said at the load and
    /// carried to the metrics.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    speed_options: crate::config::speed_options::SpeedOptions,
}

impl PreparedModel {
    /// The configuration the load runs with, fitted to its family.
    pub fn config(&self) -> &crate::config::Config {
        &self.config
    }
}

/// A loaded model and what its load reserved (`/metrics`, GitHub #216):
/// `None` where nothing was planned (a build without `cuda`).
pub struct LoadedModel {
    /// The model, its engine running, its driver handle kept.
    pub model: crate::ActiveModel,
    /// What the load's VRAM plan reserved.
    pub reservations: Option<crate::metrics::LoadReservations>,
}

/// Everything the start-up load does before the GPU, for `artifact` under
/// `config` (the verified loader path, server-03): the file must exist, its
/// sidecar be present and its checksum report clean; the artifact names its
/// model, which the start options must fit; the thinking defaults must be
/// ones its template honours, and with `--vision-enabled` its processor must match
/// the model contract. Any of those is a [`LoadError`], never a silent
/// fallback to the placeholder.
pub fn prepare_model(config: &crate::config::Config, artifact: &std::path::Path) -> Result<PreparedModel, LoadError> {
    use crate::template::TemplateProvider;

    // A path that is not there at all gets its own refusal (GitHub #234):
    // the sidecar error below would otherwise name a file next to a file
    // that does not exist.
    if !artifact.exists() {
        return Err(LoadError::ArtifactMissing);
    }
    // GitHub #809: a `.ignis` model is its first file, whichever was given,
    // and has no sidecar: its index is what it is checked against.
    let first = ignis_artifact::ignis::first_file(artifact);
    let artifact = first.as_path();
    let sidecar = match ignis_artifact::ignis::is_ignis(artifact) {
        true => None,
        false => Some(crate::loader::find_sidecar(artifact).map_err(|e| LoadError::SidecarMissing(e.to_string()))?),
    };
    // GitHub #456: a model whose kernels the card does not run is refused
    // before its checksum is read. An artifact whose header cannot be read
    // is checked as the 27B, and refused below for what it is.
    let named = crate::loader::artifact_family(artifact).ok().flatten();
    // The leaf reads the variable as it does (`kernel/src/flash_next/program.cu`).
    let staged = std::env::var("IGNIS_FN_MOE_STAGED").is_ok_and(|value| value.starts_with('1'));
    let nvfp4_body = || crate::loader::has_nvfp4_body(artifact).unwrap_or(false);
    if let Some(refusal) =
        crate::config::arch::load_refusal(config.card(), named.unwrap_or(ModelFamily::Qwen38_27b), nvfp4_body, staged)
    {
        return Err(LoadError::RouteUnsupported(refusal));
    }
    // GitHub #509: a named dense prefill on the NVFP4 artifact, by the option's
    // spelling, before the leaf refuses it by number. Options the 27B cannot
    // take are refused below, where it is fitted.
    if named.unwrap_or(ModelFamily::Qwen38_27b) == ModelFamily::Qwen38_27b {
        if let Ok(the_27b) = fitted(config, ModelFamily::Qwen38_27b) {
            let spelled = the_27b.basis.resolution().spelled("model", "prefill_linear");
            if let Some(refusal) = crate::config::arch::prefill_linear_refusal(the_27b.prefill_linear, nvfp4_body, &spelled) {
                return Err(LoadError::RouteUnsupported(refusal));
            }
        }
    }
    // GitHub #557 (ADR 0087): before the checksum is read and before anything
    // loads. GitHub #816: and so is a DFlash2 load's drafter.
    check_vision_companion(config, named, artifact)?;
    check_dflash2_drafter(config, named, artifact)?;
    // The image model's container holds no text frontend (spec
    // image-model/01): it is verified, and its runner reads the rest.
    if named.map(ModelFamily::kind) == Some(ModelKind::Image) {
        return prepare_image_model(config, artifact, sidecar.as_deref());
    }
    let frontend =
        crate::loader::load_artifact(artifact, sidecar.as_deref()).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    tracing::info!(
        name: "ignis.artifact.verified",
        artifact = %artifact.display(),
        "checksum clean — tokenizer + chat template loaded"
    );

    // ADR 0043: the artifact names its model, and the start options meet it
    // in one place, which decides the served id or refuses naming the model
    // (spec flash-next/04). An artifact of neither model is served as the
    // 27B always was.
    let family = crate::loader::artifact_family(artifact)
        .map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?
        .unwrap_or(ModelFamily::Qwen38_27b);
    let config = fitted(config, family)?;
    let model = config.model.clone();
    // GitHub #886: the speed options this model runs, said at every load of
    // a text model, a start's and a switch's.
    let speed_options = crate::config::speed_options::SpeedOptions::of(config.basis.resolution(), family);
    // A Flash-Next program's load says it itself, once the file's dense route is resolved (#944).
    if !(cfg!(feature = "cuda") && matches!(family, ModelFamily::FlashNext | ModelFamily::Qwen4_35bA3b)) {
        speed_options.log();
    }

    // The thinking budget's forced close (2026-09-24), in this model's own
    // tokens. A tokenizer that splits `</think>` leaves every budget inert:
    // with a default budget configured that is a refusal (spec server/08),
    // since the operator would believe one is active; without one it is said
    // once here rather than discovered per request.
    let thinking_close = crate::thinking::thinking_close(crate::thinking::close_text(frontend.chat_format()), |text| {
        frontend.tokenizer().encode(text).map_err(|e| e.to_string())
    });
    crate::thinking::check_default_budget_close(config.thinking_budget, &thinking_close)
        .map_err(LoadError::ThinkingBudgetInert)?;
    let thinking_close = match thinking_close {
        Ok(close) => Some(Arc::new(close)),
        Err(error) => {
            tracing::warn!(name: "ignis.model.thinking_close_unavailable", %error, "thinking budgets are inert");
            None
        }
    };

    // GitHub #179: a `--vision-enabled` load prepares images with the artifact's
    // processor and acquires them before admission. A tokenizer whose
    // placeholder ids are not the model contract's is refused. Built before
    // the load, which sizes the encoder for the processor's item bound; the
    // load serves it at the context it runs (`serve_vision`, ADR 0063).
    let processor = config
        .vision
        .map(|v| crate::media::load_processor(&frontend, v, config.max_context))
        .transpose()
        .map_err(|e| LoadError::VisionProcessorInvalid(e.to_string()))?;
    // Only the GPU backend needs it; the mock never stops on EOS.
    let eos = frontend.eos_token_id();
    if cfg!(feature = "cuda") && eos.is_none() {
        return Err(LoadError::EosMissing);
    }

    let item_bound = processor.as_ref().map(|p| p.options().max_item_tokens());
    // GitHub #587, #588: a model that serves structured output compiles its
    // grammars within `model.grammar_*`, over its own logits row (#994).
    let width = match family.serves_structured_output() {
        true => logits_width(family, artifact)?,
        false => 0,
    };
    let provider = crate::artifact_template::ArtifactTemplateProvider::serving(frontend, family, width, config.grammar);

    // A default the template cannot honour is a refusal (a model swap must
    // not silently change behaviour), as a missing EOS token or an unclean
    // checksum is.
    let defaults = crate::thinking::ThinkingDefaults {
        enable_thinking: config.enable_thinking,
        reasoning_effort: config.reasoning_effort,
    };
    crate::thinking::validate_defaults(&defaults, &provider.thinking_capabilities())
        .map_err(LoadError::ThinkingInvalid)?;
    // GitHub #1011: a head size past the largest its file's heads were
    // measured on, and an enlarging floor under the smallest (GitHub #1027),
    // before anything loads.
    if config.vision.is_some()
        && (config.point_head_cells.is_some() || config.box_head_cells.is_some() || config.point_enlarge_cells.is_some())
    {
        let hash = ignis_artifact::Reader::open(artifact)
            .map(|reader| ignis_core::ArtifactHash::from_bytes(reader.content_hash()))
            .map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
        if let Some(calibration) = ignis_core::pointing::calibration(hash) {
            calibration
                .with_head_cells(config.point_head_cells, config.box_head_cells)
                .map_err(|refused| head_cells_unmeasured(&config, refused))?
                .with_point_enlarge_cells(config.point_enlarge_cells)
                .map_err(|refused| enlarge_cells_unmeasured(&config, refused))?;
        }
    }

    Ok(PreparedModel {
        artifact: artifact.to_path_buf(),
        model,
        family,
        config,
        text: Some(PreparedText { provider, processor, item_bound, thinking_close, eos, speed_options }),
    })
}

/// GitHub #557 (ADR 0087): Flash-Next sees with its vision companion's tower,
/// and Qwen4-35B-A3B with its own (GitHub #827), so a load of `artifact`, of
/// `family`, under `config` with vision on for that model is refused, naming
/// the file, when the companion is not beside
/// the artifact or is not its own -- held to it by its pair pin, its identity
/// and the width its merger writes, against the model's hidden width
/// ([`ignis_core::flash_next_vision::Companion::open`]). Nothing of the
/// tower is read. Any other load asks for no companion. What a start's and
/// a switch's prepare check, and what `POST /v1/models/switch` asks before
/// it begins (GitHub #563).
pub(crate) fn check_vision_companion(
    config: &crate::config::Config,
    family: Option<ModelFamily>,
    artifact: &std::path::Path,
) -> Result<(), LoadError> {
    let Some(family) = family.filter(|family| family.runs_flash_next()) else { return Ok(()) };
    if !fitted(config, family).is_ok_and(|c| c.vision.is_some()) {
        return Ok(());
    }
    let main = ignis_artifact::Reader::open(artifact).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&main).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    ignis_core::flash_next_vision::Companion::open(artifact, &main, geometry.hidden).map(drop).map_err(LoadError::VisionCompanion)
}

/// GitHub #816 (#815's): a load that drafts with DFlash2 on a model of the
/// program Flash-Next and Qwen4-35B-A3B share opens the model's drafter --
/// the `dflash2` part of its `.ignis` file, or its container beside the
/// artifact -- held to the artifact before the checksum is read and before
/// any weight loads, and is refused by name when it is missing, incomplete or
/// another model's ([`ignis_artifact::flash_next::dflash2::open`]). A load
/// that drafts otherwise, or not at all, never opens it.
pub(crate) fn check_dflash2_drafter(
    config: &crate::config::Config,
    family: Option<ModelFamily>,
    artifact: &std::path::Path,
) -> Result<(), LoadError> {
    let Some(family) = family.filter(|family| family.runs_flash_next()) else { return Ok(()) };
    let drafts = fitted(config, family).is_ok_and(|c| {
        !c.speculation_off && c.speculation.is_some_and(|s| s.backend() == ignis_core::SpeculativeBackend::Dflash2)
    });
    if !drafts {
        return Ok(());
    }
    let main = ignis_artifact::Reader::open(artifact).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&main).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    ignis_artifact::flash_next::dflash2::open(artifact, &main, &geometry)
        .map(drop)
        .map_err(|e| LoadError::Dflash2Drafter(e.to_string()))
}

/// GitHub #994 (spec #997): the columns of the logits row a load of `family`
/// from `artifact` draws from, which a held answer's grammar reads as bytes:
/// the vocabulary a file of the Flash-Next program names (Qwen4-35B-A3B's),
/// the 27B's own otherwise.
fn logits_width(family: ModelFamily, artifact: &std::path::Path) -> Result<usize, LoadError> {
    if !family.runs_flash_next() {
        return Ok(ignis_core::compute::ModelConfig::qwen38_27b().vocab as usize);
    }
    let main = ignis_artifact::Reader::open(artifact).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&main).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    usize::try_from(geometry.vocab).map_err(|_| LoadError::ArtifactInvalid(format!("a vocabulary of {} rows", geometry.vocab)))
}

/// The options fitted to `family` (spec config-v2/01): at start, its scoped
/// values applied and anything the family cannot take refused; a switch
/// hands over options it already fitted (`config::fit_to_family`, which
/// drops instead of refusing), and those are used as they are.
fn fitted(config: &crate::config::Config, family: ModelFamily) -> Result<crate::config::Config, LoadError> {
    match config.basis.family() {
        Some(fitted) if fitted == family => Ok(config.clone()),
        _ => config.for_family(family).map_err(|e| LoadError::ModelMismatch(e.to_string())),
    }
}

/// [`prepare_model`] for the image model (spec image-model/05): the checksum
/// against `sidecar` (none for a `.ignis`) must report clean, and the start
/// options must fit the image family — a speculative backend or the vision tower named for it is
/// refused at start, dropped on a switch, as for any family.
fn prepare_image_model(
    config: &crate::config::Config,
    artifact: &std::path::Path,
    sidecar: Option<&std::path::Path>,
) -> Result<PreparedModel, LoadError> {
    crate::loader::verify_artifact(artifact, sidecar).map_err(|e| LoadError::ArtifactInvalid(e.to_string()))?;
    tracing::info!(
        name: "ignis.artifact.verified",
        artifact = %artifact.display(),
        "checksum clean — the image model's runner reads its own frontend"
    );
    let family = ModelFamily::QwenImage21;
    let config = fitted(config, family)?;
    Ok(PreparedModel { artifact: artifact.to_path_buf(), model: config.model.clone(), family, config, text: None })
}

/// Finish a [`PreparedModel`]: build its scheduler — the real GPU-backed one
/// under `cuda` (GitHub #61 / P1-25, its own program and leaf on Flash-Next,
/// GitHub #302), `MockCompute` over the real template otherwise — and start
/// its engine, keeping the model thread's handle so a switch can join it.
///
/// Blocking for the length of a GPU load (tens of seconds); an async caller
/// runs it on `spawn_blocking`. It needs a tokio runtime context: the
/// engine's telemetry consumer is spawned onto it.
pub fn load_model(prepared: PreparedModel) -> Result<LoadedModel, LoadError> {
    let PreparedModel { artifact, model, family, config, text } = prepared;
    let Some(PreparedText { provider, processor, item_bound, thinking_close, eos, speed_options }) = text else {
        return load_image_model(artifact, model, &config);
    };
    #[cfg(feature = "cuda")]
    let (scheduler, reservations, max_context, adapted, vision, expert_context, retained_slots) = {
        let eos = eos.ok_or(LoadError::EosMissing)?;
        // GitHub #886: with the speed options the load said, which its reservations carry to the metrics.
        let (scheduler, reserved, shape, adapted, expert_context) =
            cuda_scheduler_for(&artifact, &model, family, eos, &config, item_bound, thinking_close, speed_options)?;
        (scheduler, Some(reserved), shape.max_context, adapted, shape.vision, expert_context, shape.retained_slots())
    };
    #[cfg(not(feature = "cuda"))]
    let (scheduler, reservations, max_context, adapted, vision, expert_context, retained_slots) = {
        let _ = (item_bound, thinking_close, eos, speed_options);
        tracing::warn!(
            name: "ignis.model.mock_compute",
            "built without --features cuda — MockCompute despite --model-artifact/IGNIS_MODEL_ARTIFACT (the templated text is real, the completions are not)"
        );
        let retained_slots = EngineShape::from(&config).for_family(family).retained_slots();
        (mock_scheduler(&model, config.default_max_tokens), None, config.max_context, String::new(), config.vision, None, retained_slots)
    };
    let (provider, acquirer) = serve_vision(provider, processor, vision, &config, max_context);
    let (engine, driver) = start_engine(scheduler);
    let mut active = crate::ActiveModel::new(engine, Arc::new(provider))
        .with_driver(driver)
        .with_family(family)
        .with_source(crate::ModelSource { artifact, model })
        .with_adapted(adapted)
        .with_expert_context(expert_context)
        .with_decision_temperature(f64::from(config.decision_temperature_milli) / 1000.0);
    // GitHub #1011: the head sizes, which only a load that sees reads
    // (`prepare_model` refused one past its file's largest).
    if config.vision.is_some() {
        active = active
            .with_head_cells(config.point_head_cells, config.box_head_cells)
            .map_err(|refused| head_cells_unmeasured(&config, refused))?
            .with_point_enlarge_cells(config.point_enlarge_cells)
            .map_err(|refused| enlarge_cells_unmeasured(&config, refused))?;
    }
    if let Some(acquirer) = acquirer {
        active = active.with_media(acquirer);
    }
    // GitHub #1012: a `locate`'s cuts and lengths, where the load sets them,
    // and the kinds it serves with the retained slots it keeps.
    active = active.with_locate_settings(config.locate.settings()).with_retained_slots(retained_slots);
    Ok(LoadedModel { model: active, reservations })
}

/// The refusal of a head size past the largest image its reading was
/// measured on (GitHub #1011), naming the field as the operator gave it and
/// the bound.
fn head_cells_unmeasured(config: &crate::config::Config, refused: ignis_core::pointing::HeadCellsUnmeasured) -> LoadError {
    let field = config.basis.resolution().spelled("model", &format!("{}_head_cells", refused.reading));
    LoadError::HeadCellsUnmeasured(format!(
        "`{field}` is {} image cells, past the {} the loaded file's heads were measured to answer a {} on (the largest size measured); set it at most {}, or leave it unset for the file's own size",
        refused.cells, refused.largest_cells, refused.reading, refused.largest_cells
    ))
}

/// The refusal of an enlarging floor under the smallest image the loaded
/// file's heads were measured to pass on enlarged (GitHub #1027), naming the
/// field as the operator gave it and the bound.
fn enlarge_cells_unmeasured(config: &crate::config::Config, refused: ignis_core::pointing::EnlargeCellsUnmeasured) -> LoadError {
    let field = config.basis.resolution().spelled("model", "point_enlarge_cells");
    LoadError::HeadCellsUnmeasured(format!(
        "`{field}` is {} image cells, under the {} the loaded file's heads were measured to answer a point on enlarged (the smallest size that passed); set it at least {}, or leave it unset for the file's own size",
        refused.cells, refused.smallest_cells, refused.smallest_cells
    ))
}

/// `provider` with the vision processor a `--vision-enabled` load serves,
/// and the acquirer that prepares images with it, both at `max_context`:
/// the context the load runs, which its adaptation may have lowered from
/// the configured one (ADR 0063). So the processor's request budget and
/// item bound are the envelope the leaf planned, never the configured
/// context's; `vision` is the load's, its item bound what the encoder holds
/// (GitHub #557: Flash-Next's, in its prefill scratch, may be below the
/// processor's).
fn serve_vision(
    provider: crate::artifact_template::ArtifactTemplateProvider,
    processor: Option<ignis_artifact::vision::VisionProcessor>,
    vision: Option<ignis_core::Vision>,
    config: &crate::config::Config,
    max_context: u32,
) -> (crate::artifact_template::ArtifactTemplateProvider, Option<Arc<crate::media::MediaAcquirer>>) {
    let Some((processor, vision)) = processor.zip(vision) else {
        return (provider, None);
    };
    let processor = crate::media::processor_at(processor, vision, max_context);
    let acquirer = crate::media::MediaAcquirer::new(
        Arc::new(processor.clone()),
        processor.options().clone(),
        crate::media::MediaPolicy::new(config.media.allow_private_network, config.media.cache_bytes),
    );
    (provider.with_vision(processor), Some(Arc::new(acquirer)))
}

/// The shape a text model's GPU load is handed (`cuda_scheduler_for`): the
/// resolution's ([`EngineShape::from`]), its vision encoder
/// sized for the processor's item bound (`vision_item_bound`), and -- spec
/// 27b-16gb/04 AC 5 -- a drafter's head left to `auto` says what it
/// resolved to (`ignis.runtime.draft_head`, ADR 0063), once per load.
pub fn load_shape(config: &crate::config::Config, vision_item_bound: Option<u64>) -> EngineShape {
    let shape = EngineShape::from(config);
    // The encoder holds one item at a time, and the processor bounds an item
    // below the envelope (`ProcessorOptions::max_item_tokens`): the load
    // sizes the encoder's workspace for that.
    let shape = EngineShape {
        vision: shape.vision.map(|vision| match vision_item_bound {
            // Never above the processor's request budget, the u32 envelope.
            Some(bound) => vision.with_item_max_tokens(u32::try_from(bound).expect("an item bound is at most the envelope")),
            None => vision,
        }),
        ..shape
    };
    // GitHub #623: the 27B's MTP head has no head to choose, whatever a
    // profile's `auto` says (rtx-16gb's); GitHub #729: nor has Flash-Next's,
    // beside which the setting is ignored.
    if let Some(speculation) = shape
        .speculation
        .filter(|s| s.backend() != ignis_core::SpeculativeBackend::Mtp && config.settings().spec.draft_head.is_some_and(|head| head.is_auto()))
    {
        crate::runtime::log_draft_head_auto(speculation.proposal_head());
    }
    shape
}

/// GitHub #682 (ADR 0065): a 27B load of `shape` says, once, which exception
/// weights it holds, the setting they resolved from and where the setting
/// came from (`ignis.runtime.exception_weights`); on a `body` with no BF16
/// exception tensor, the trellis artifacts', that it holds none, whatever the
/// setting resolved to.
pub fn log_exception_weights(config: &crate::config::Config, shape: &EngineShape, body: ignis_artifact::Body27b) {
    let origin = config.basis.resolution().origin("model", "exception_weights");
    let origin = origin.map_or(crate::config::source::Source::Default, |origin| origin.source);
    crate::runtime::log_exception_weights(
        shape.exception_weights,
        config.settings().model.exception_weights,
        origin.as_str(),
        body == ignis_artifact::Body27b::Nvfp4,
    );
}

/// The image model's load (spec image-model/05): its runner — the image
/// leaf's under `cuda` ([`cuda_image_runner`]), [`ignis_core::image::FakeImageRunner`]
/// otherwise, as a build without `cuda` serves `MockCompute`, its largest
/// target the leaf's ([`crate::images::leaf::max_target_cells`]) — and the
/// model over it, its source kept for a switch back and for the idle unload,
/// with what the leaf's plan reserved (GitHub #324; nothing on the fake). A
/// size of `image.sizes` past the largest target is not served: the load
/// warns of it.
fn load_image_model(
    artifact: std::path::PathBuf,
    model: String,
    config: &crate::config::Config,
) -> Result<LoadedModel, LoadError> {
    #[cfg(feature = "cuda")]
    let (runner, reservations) = cuda_image_runner(&artifact, config)?;
    #[cfg(not(feature = "cuda"))]
    let (runner, reservations): (Box<dyn ImageRunner>, _) = {
        tracing::warn!(
            name: "ignis.model.fake_image_runner",
            "built without --features cuda — the fake image runner despite --model-artifact (its images are deterministic noise, not the prompt's)"
        );
        let image = &config.settings().image;
        let max_target_cells = crate::images::leaf::max_target_cells(&image.sizes, image.max_target_cells);
        let runner = ignis_core::image::FakeImageRunner::new(ignis_core::image::ImagePlan {
            max_target_cells,
            ..ignis_core::image::fake_plan()
        });
        // The fake plans no device memory, as `MockCompute` plans none.
        (Box::new(runner), None)
    };
    tracing::info!(
        name: "ignis.model.loaded",
        artifact = %artifact.display(),
        kind = ModelKind::Image.as_str(),
        condition_budget_tokens = runner.plan().condition_budget_tokens,
        sample_sigmas = runner.plan().sample_sigmas.len(),
        max_target_cells = runner.plan().max_target_cells,
        "image model loaded"
    );
    // A size this load cannot make is dropped from what it serves, and said
    // so; the config keeps it, for a load that can.
    let past: Vec<String> =
        config.settings().image.sizes.iter().filter(|&&size| !runner.plan().takes(size)).map(ToString::to_string).collect();
    if !past.is_empty() {
        tracing::warn!(
            name: "ignis.image.sizes_not_served",
            sizes = %past.join(", "),
            max_target_cells = runner.plan().max_target_cells,
            "image.sizes names sizes past the largest image this load makes (image.max_target_cells): they are not served"
        );
    }
    let image = crate::images::ImageModel::new(model.clone(), runner);
    let active = crate::ActiveModel::image(image).with_source(crate::ModelSource { artifact, model });
    Ok(LoadedModel { model: active, reservations })
}

/// The image leaf's runner for `artifact` (spec image-model/04, GitHub #321):
/// the adapter in the server over the leaf ([`crate::images::leaf::LeafRunner`])
/// — the artifact's tokenizer, templates and Qwen3-VL preprocessing on the
/// host (spec image-model/03 §Seams), the leaf's calls on the device — and
/// what its plan reserved, for `/metrics` (GitHub #324). A load the leaf's
/// plan refuses names the shortfall.
#[cfg(feature = "cuda")]
fn cuda_image_runner(
    artifact: &std::path::Path,
    config: &crate::config::Config,
) -> Result<(Box<dyn ImageRunner>, Option<crate::metrics::LoadReservations>), LoadError> {
    let runner = crate::images::leaf::LeafRunner::load(artifact, config).map_err(|why| {
        LoadError::LoadFailed(format!("{} cannot load {}: {why}", ModelFamily::QwenImage21.name(), artifact.display()))
    })?;
    let reserved = crate::metrics::LoadReservations::image(runner.leaf_plan());
    Ok((Box::new(runner), Some(reserved)))
}

/// The GPU-backed scheduler for `artifact` (GitHub #61 / P1-25), logged as
/// `ignis.model.loaded` with the shape it runs: the 27B's at the values its
/// adaptation kept (ADR 0063), Flash-Next's at the item bound its encoder
/// holds (GitHub #557) and the context it kept (#843, #861). Beside it, what
/// the load reserved, that shape, the adaptations it took, as
/// `ignis.runtime.vram_plan` spells them (empty where it adapted nothing),
/// and on an expert model what it made of its context, which `GET
/// /v1/config` names (#861). GitHub #649: the measurement switch
/// `IGNIS_SECOND_TAIL_CUT` is read here, once per load, a value it does not
/// know refusing the load by name, and the shape decides with it where the
/// opener's page is published. What it reserved carries `speed_options`,
/// the speed options [`prepare_model`] said (GitHub #886).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_scheduler_for(
    artifact: &std::path::Path,
    model: &str,
    family: ignis_core::compute::ModelFamily,
    eos: TokenId,
    config: &crate::config::Config,
    vision_item_bound: Option<u64>,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    speed_options: crate::config::speed_options::SpeedOptions,
) -> Result<
    (Box<dyn ignis_core::Scheduler>, crate::metrics::LoadReservations, EngineShape, String, Option<crate::adaptation::ExpertContext>),
    LoadError,
> {
    let second_tail_cut = crate::config::arch::second_tail_cut_for_load().map_err(LoadError::LoadFailed)?;
    let shape = load_shape(config, vision_item_bound).with_second_tail_cut(config.basis.family(), second_tail_cut);
    // GitHub #720: the 27B's body, whose cost table its load runs.
    let mut body = None;
    // GitHub #711: the 27B's shape policy as its config gives it, and where from.
    let given = ShapePolicyGiven::of(config);
    // GitHub #302: a Flash-Next artifact runs its own program and leaf, and so
    // does a Qwen4-35B-A3B one (GitHub #804).
    let loaded = match family {
        ModelFamily::FlashNext | ModelFamily::Qwen4_35bA3b => crate::runtime::flash_next_load(
            artifact,
            model.into(),
            eos,
            shape,
            thinking_close,
            config.ngram_cache.clone(),
            &config.kv_disk_location,
            speed_options,
        )
        .map(|(scheduler, reserved, shape, context)| (scheduler, reserved, shape, context.adapted.clone(), Some(context)))
        .map_err(|error| LoadError::from_flash_next(error, config)),
        ModelFamily::Qwen38_27b => {
            // An artifact whose body cannot be read fails its load below.
            if let Ok(read) = crate::loader::body_27b(artifact) {
                log_exception_weights(config, &shape, read);
                body = Some(read);
            }
            // GitHub #711 (ADR 0106): the shape policy a profile gives is the NVFP4 body's.
            let speculation = body.map_or(shape.speculation, |body| speculation_on(shape.speculation, given, body));
            crate::runtime::qwen27b_load_with_speed_options(
                artifact,
                model.into(),
                eos,
                EngineShape { speculation, ..shape.with_family_decode_share(ModelFamily::Qwen38_27b) },
                thinking_close,
                &config.kv_disk_location,
                speed_options,
            )
            .map(|(scheduler, reserved, shape, adapted)| (scheduler, reserved, shape, adapted, None))
            .map_err(LoadError::from)
        }
        // The image model has no token scheduler: `load_image_model` loads
        // it, never this; nor has the diarizer, which no artifact carries.
        ModelFamily::QwenImage21 | ModelFamily::Nemotron3Diarization => Err(LoadError::LoadFailed(format!("{} has no token scheduler", family.name()))),
    };
    // The 27B's context, lanes and head are the ones its plan kept, and an
    // expert model's context (#843), and so their rope table: what the
    // scheduler admits and `GET /v1/models` says.
    let (scheduler, reserved, shape, adapted, expert_context) = loaded?;
    // GitHub #711: a load the operator gave `mixed` whose pool holds no mix runs `aggregate`, which it says, and why.
    if let Some((lanes, gdn_slots)) =
        pool_without_a_mix(shape.speculation.filter(|_| family == ModelFamily::Qwen38_27b), given, shape.decode_lanes_for(family), shape.retained_device_slots)
    {
        tracing::warn!(
            name: "ignis.runtime.mixed_rounds_hold_no_mix",
            lanes,
            gdn_slots,
            "the shape policy mixed: this load holds no mix (w extended lanes beside n base lanes take w + n lanes and 2w + n GDN slots, \
             the lanes' and the device retained slots'; 1+1 two lanes and three slots), so it runs aggregate"
        );
    }
    // GitHub #729: `mixed` at a window mixed rounds do not run at runs `aggregate`, which it says, and whose it was.
    if let Some((draft_tokens, source)) = mixed_at_another_window(shape.speculation.filter(|_| family == ModelFamily::Qwen38_27b), given) {
        tracing::warn!(
            name: "ignis.runtime.mixed_rounds_need_15_drafts",
            draft_tokens,
            shape_policy_source = source.as_str(),
            "the shape policy mixed runs mixed rounds at 15 drafts only, so this load of {draft_tokens} drafts runs aggregate"
        );
    }
    // GitHub #489: the solo width as configured and as the load resolved it.
    // GitHub #946: and the bound Qwen4-35B-A3B's `auto` adapts each span within.
    let solo_wait_ms = shape
        .solo_read(family, config.prefill_chunk_solo == crate::config::SoloWidth::Auto)
        .and_then(|read| read.adapt)
        .map(|adapt| adapt.wait.as_millis() as u64);
    let solo_text = shape.solo_text(config.prefill_chunk_solo);
    tracing::info!(
        name: "ignis.runtime.prefill_chunk_solo",
        prefill_chunk_solo = %config.prefill_chunk_solo,
        width = shape.solo_width(),
        prefill_chunk = shape.prefill_chunk,
        solo_wait_ms,
        "{}",
        solo_wait_ms.map_or(solo_text.clone(), |ms| format!("{solo_text}, each span within {ms} ms"))
    );
    tracing::info!(
        name: "ignis.model.loaded",
        artifact = %artifact.display(),
        eos,
        prefill_chunk = shape.prefill_chunk,
        prefill_chunk_solo = shape.solo_width(),
        max_context = shape.max_context,
        // #861: the context configured beside the one kept, an expert
        // model's priority, which decided between them, and the experts'
        // bytes its plan left in host memory.
        max_context_configured = config.max_context,
        context_priority = expert_context.as_ref().map(|context| context.priority),
        experts_offloaded_bytes = expert_context.as_ref().map(|context| context.experts_offloaded_bytes),
        // GitHub #858: the prefill staging ring the load reserved.
        prefill_staging_bytes = expert_context.as_ref().map(|context| context.staging_ring_bytes),
        // GitHub #336: the 27B's are a load setting too.
        decode_lanes = shape.decode_lanes_for(family),
        kv_format = shape.kv_format.as_str(),
        speculation = %speculation_text(family, LoadSpeculation::of(config, family, shape.speculation), given, body, reserved.lines.mixed_graphs > 0),
        vision = %shape.vision.map_or_else(
            || "off".to_owned(),
            |v| format!("max_tokens={} item_max_tokens={}", v.max_tokens(), v.item_max_tokens())
        ),
        // ADR 0057: the table the load runs, beside the setting it came
        // from (`auto`, `none` or `yarn:F...`, as configured).
        rope_scaling = %shape.rope_scaling,
        rope_scaling_setting = %config.settings().model.rope_scaling,
        // GitHub #649: whether a reusable prompt is cut a second time, at its
        // opener's page floor: only the 27B on Blackwell, or with no card
        // read, under IGNIS_SECOND_TAIL_CUT=1.
        second_tail_cut = !shape.opener_page_rides_capture,
        "model loaded on the GPU"
    );
    Ok((Box::new(scheduler), reserved, shape, crate::adaptation::steps_text(&adapted), expert_context))
}

/// What a load's `ignis.model.loaded` line says of its speculation (GitHub
/// #623): the speculation it runs, or none, or none because it named the
/// 27B's MTP head at a window of 0, which the line tells from `off`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
enum LoadSpeculation {
    /// The speculation the load runs, `None` for none.
    Runs(Option<ignis_core::Speculation>),
    /// None: the config named the 27B's MTP head at a window of 0.
    MtpWindowZero,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl LoadSpeculation {
    /// The speculation of `family`'s load of `config`, which runs `runs`.
    fn of(config: &crate::config::Config, family: ModelFamily, runs: Option<ignis_core::Speculation>) -> Self {
        let named = config.settings().spec.backend.and_then(crate::config::SpecChoice::backend);
        if config.speculation_off && crate::config::the_27bs_mtp(Some(family), named) {
            Self::MtpWindowZero
        } else {
            Self::Runs(runs)
        }
    }
}

/// A load's speculation as `ignis.model.loaded` spells it: the backend, the
/// draft window and the proposal head, then (GitHub #576, ADR 0090) the
/// draft rule and the drafter's two settings, which a report of what was
/// measured names; `off` without one. GitHub #623: the 27B's MTP load names
/// its drafter and window alone, none of DFlash2's settings being its own,
/// and its window of 0 is `off` saying so; Flash-Next's line is what it was.
/// GitHub #690: a load of two round shapes then names the shape rule's
/// thresholds and the shape policy with its window and its period ratios,
/// which no other load reads. GitHub #715: the policy is the one the load
/// runs, with the one it was given beside it where they differ, GitHub #711:
/// the one its config gives (`given`), named as a profile's or the
/// operator's ([`ShapePolicyGiven::field`]). GitHub #720:
/// the table is the one the load runs on its `body`
/// ([`ignis_core::PeriodTableSetting::of_body`]), the setting where the body
/// was not read. GitHub #711: `mixed` runs only where the load holds a mix
/// (`holds_a_mix`, its plan's mixed graphs line), `aggregate` elsewhere: where
/// its pool holds none ([`pool_without_a_mix`]), or `IGNIS_MIXED_ROUNDS=0`
/// asked for none.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn speculation_text(
    family: ModelFamily,
    speculation: LoadSpeculation,
    given: ShapePolicyGiven,
    body: Option<ignis_artifact::Body27b>,
    holds_a_mix: bool,
) -> String {
    let speculation = match speculation {
        LoadSpeculation::MtpWindowZero => return "off (mtp draft_tokens=0)".to_owned(),
        LoadSpeculation::Runs(Some(s)) if crate::config::the_27bs_mtp(Some(family), Some(s.backend())) => {
            return format!("mtp draft_tokens={}", s.draft_tokens());
        }
        LoadSpeculation::Runs(runs) => runs,
    };
    speculation.map_or_else(
        || "off".to_owned(),
        |s| {
            let drafter = s.drafter_sampling();
            let line = format!(
                "{} draft_tokens={} draft_head={} draft_rule={} drafter_temperature_factor={} drafter_top_p={}",
                s.backend().as_str(),
                s.draft_tokens(),
                s.proposal_head().as_str(),
                s.draft_rule().as_str(),
                crate::config::decimal_text(drafter.temperature_factor_milli),
                crate::config::decimal_text(drafter.top_p_milli)
            );
            if !s.has_extended_shape() {
                return line;
            }
            let (rule, estimate) = (s.shape_rule(), s.shape_estimate());
            // GitHub #715: the policy the load runs, and the one it was given where they differ
            // (`mixed` on a load that runs no mixed round runs `aggregate`), GitHub #711: by whom.
            let runs = match s.shape_policy_runs() {
                ignis_core::ShapePolicy::Mixed if !holds_a_mix => ignis_core::ShapePolicy::Aggregate,
                runs => runs,
            };
            // GitHub #729: a profile's `mixed` at a window mixed rounds do not run
            // at is not named beside it; the load's WARN says so ([`mixed_at_another_window`]).
            let named = runs != given.policy && (given.source != crate::config::source::Source::Profile || s.holds_mixed_rounds());
            let given = if named { format!(" {}={}", given.field(), given.policy.as_str()) } else { String::new() };
            format!(
                "{line} shape_enter_accepted={} shape_stay_accepted={} shape_policy={}{given} shape_estimate_rounds={} shape_period_ratios={}",
                rule.enter_accepted(),
                rule.stay_accepted(),
                runs.as_str(),
                estimate.rounds(),
                body.map_or_else(
                    || crate::config::setting_text(estimate.period_table_setting()),
                    |body| crate::config::ratios_text(estimate.period_table(body))
                )
            )
        },
    )
}

/// GitHub #711 (ADR 0106): the shape policy a 27B load's config gives, and
/// where it came from: a profile (`rtx5090`'s `mixed`) or the operator (a
/// flag, the environment, a file or a patch).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
struct ShapePolicyGiven {
    policy: ignis_core::ShapePolicy,
    source: crate::config::source::Source,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl ShapePolicyGiven {
    /// The shape policy `config`'s speculation carries, and its source.
    fn of(config: &crate::config::Config) -> Self {
        let origin = config.basis.resolution().origin("spec", "shape_policy");
        Self {
            policy: config.speculation.map_or_else(ignis_core::ShapePolicy::default, |s| s.shape_policy()),
            source: origin.map_or(crate::config::source::Source::Default, |origin| origin.source),
        }
    }

    /// The field a load's line names it in beside the policy the load runs
    /// where they differ: `shape_policy_profile` for a profile's,
    /// `shape_policy_given` for the operator's.
    fn field(self) -> &'static str {
        if self.source == crate::config::source::Source::Profile { "shape_policy_profile" } else { "shape_policy_given" }
    }
}

/// GitHub #711 (ADR 0106): the speculation a 27B load of `body` runs of
/// `speculation`, whose shape policy is `given`'s: the policy a profile gives
/// (`rtx5090`'s `mixed`) is the NVFP4 body's, measured and served there, so a
/// trellis body runs `aggregate` under it, its plan asking for no mixed graph,
/// and `mixed` where the operator names it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn speculation_on(speculation: Option<ignis_core::Speculation>, given: ShapePolicyGiven, body: ignis_artifact::Body27b) -> Option<ignis_core::Speculation> {
    speculation.map(|s| match s.shape_policy() {
        ignis_core::ShapePolicy::Mixed if body == ignis_artifact::Body27b::Trellis && given.source == crate::config::source::Source::Profile => {
            s.with_shape_policy(ignis_core::ShapePolicy::Aggregate, s.shape_estimate())
        }
        _ => s,
    })
}

/// GitHub #711 (spec #711): a 27B load of `speculation` that runs `mixed`
/// ([`ignis_core::Speculation::shape_policy_runs`]) the operator gave
/// (`given`) over a pool of `lanes` lanes and `retained_device_slots` device
/// retained slots that holds no mix (`ignis_core::lane_lines::mixed_graphs`):
/// its lanes and GDN slots, which its load names; `None` for any other load,
/// a profile's `mixed` among them, which its line names beside the
/// `aggregate` it runs.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn pool_without_a_mix(speculation: Option<ignis_core::Speculation>, given: ShapePolicyGiven, lanes: u32, retained_device_slots: u32) -> Option<(u32, u32)> {
    let mixed = speculation.filter(|s| given.source != crate::config::source::Source::Profile && s.shape_policy_runs() == ignis_core::ShapePolicy::Mixed)?;
    let held = ignis_core::lane_lines::mixed_graphs(Some(mixed), true, lanes, retained_device_slots, ignis_artifact::Body27b::Nvfp4);
    held.mixes.is_empty().then_some((lanes, lanes + retained_device_slots))
}

/// GitHub #729: a 27B load of `speculation` whose shape policy is `mixed`, a
/// profile's or the operator's (`given`), at a DFlash2 window mixed rounds do
/// not run at ([`ignis_core::Speculation::holds_mixed_rounds`], 15 drafts):
/// its window and the policy's source, which its WARN names, the load running
/// `aggregate`; `None` for any other load. `speculation` is the one the load
/// runs ([`speculation_on`]): a profile's `mixed` on a trellis body is not in
/// force there.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn mixed_at_another_window(speculation: Option<ignis_core::Speculation>, given: ShapePolicyGiven) -> Option<(u32, crate::config::source::Source)> {
    let s = speculation.filter(|s| s.backend() == ignis_core::SpeculativeBackend::Dflash2 && s.shape_policy() == ignis_core::ShapePolicy::Mixed)?;
    (!s.holds_mixed_rounds()).then_some((s.draft_tokens(), given.source))
}

#[cfg(all(test, not(feature = "cuda")))]
pub(crate) mod tests {
    use super::*;
    use ignis_core::image::ImageSize;

    /// GitHub #720: the body a 27B load log of these tests names its cost table on.
    const NVFP4: Option<ignis_artifact::Body27b> = Some(ignis_artifact::Body27b::Nvfp4);

    /// GitHub #711: the shape policy `speculation` carries, as the operator named it.
    fn named(speculation: Option<ignis_core::Speculation>) -> ShapePolicyGiven {
        let policy = speculation.map_or_else(ignis_core::ShapePolicy::default, |s| s.shape_policy());
        ShapePolicyGiven { policy, source: crate::config::source::Source::Flag }
    }

    /// A request on `engine`'s model: its id.
    async fn submitted(engine: &crate::engine::Engine) -> ignis_core::RequestId {
        let input = ignis_core::RequestInput {
            decision: None,
            multimodal: None,
            opener_tokens: None,
            user_turn_tokens: None,
            system_block_tokens: None,
            reuse_boundaries: Vec::new(),
            model: "m".into(),
            tokens: vec![1, 2, 3],
            params: ignis_core::DecodeParams { max_tokens: Some(1), ..Default::default() },
            constrained: None,
            forced_literal: None,
            grammar: None,
            warm_up: false,
        };
        engine.submit(input, ignis_core::RequestClass::Interactive).await.expect("admitted").0
    }

    /// A text model's load prepared over a fixture artifact that holds only
    /// its frontend: on a build without `cuda`, [`load_model`] serves it on
    /// the mock compute, through the path a GPU load takes.
    fn prepared(model: &str) -> (ignis_artifact::fixture::TempArtifact, PreparedModel) {
        use ignis_artifact::fixture::{self, FixtureObject};
        let tokenizer = r#"{"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"user":0,"unk":1},"unk_token":"unk"}}"#;
        let resources: [(&'static str, &[u8]); 6] = [
            ("frontend/tokenizer.json", tokenizer.as_bytes()),
            ("frontend/tokenizer_config.json", b"{}"),
            ("frontend/chat_template.jinja", b"{%- for m in messages -%}{{ m.role }} {{ m.content }} {%- endfor -%}"),
            ("frontend/generation_config.json", b"{}"),
            ("frontend/preprocessor_config.json", b"{}"),
            ("frontend/video_preprocessor_config.json", b"{}"),
        ];
        let (mut objects, mut payload) = (Vec::new(), Vec::new());
        for (name, bytes) in resources {
            objects.push(FixtureObject::Resource { name, encoding: "raw-bytes-v1", offset: payload.len() as u64, bytes: bytes.len() as u64 });
            payload.extend_from_slice(bytes);
        }
        let artifact = fixture::write_fixture(&objects, &payload, "load-request-ids").expect("fixture");
        let reader = ignis_artifact::Reader::open(&artifact.path).expect("open fixture artifact");
        let provider = crate::artifact_template::ArtifactTemplateProvider::new(ignis_artifact::FrontendSet::from_reader(&reader).expect("frontend set"));
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&[], |_| None).expect("the options resolve") else {
            panic!("a config")
        };
        let text = PreparedText { provider, processor: None, item_bound: None, thinking_close: None, eos: None, speed_options: Default::default() };
        let prepared = PreparedModel { artifact: artifact.path.clone(), model: model.into(), family: ModelFamily::Qwen38_27b, config, text: Some(text) };
        (artifact, prepared)
    }

    /// GitHub #456: on an Ampere card of a build for it, the 27B NVFP4
    /// artifact is refused before its checksum is read, naming its W4A4
    /// GEMMs; on a Blackwell card the same artifact gets past that check, to
    /// be refused for what it lacks.
    #[test]
    fn a_load_the_card_has_no_route_for_is_refused_before_its_checksum() {
        use crate::config::{arch, profile};
        use ignis_artifact::fixture::{self, FixtureObject};
        let body = FixtureObject::Tensor {
            name: "layers.0.mlp.gate_up",
            shape: vec![128, 64],
            format: "NVFP4",
            layout: "blockscale-k16-m128x4-v1",
            offset: 0,
            bytes: 4612,
        };
        let artifact = fixture::write_fixture(&[body], &vec![0u8; 4612], "route-nvfp4").expect("fixture");
        let name = artifact.path.file_name().unwrap().to_str().unwrap().to_owned();
        // Found, and never read on the Ampere card: the refusal comes first.
        let sidecar = artifact.path.with_file_name(format!("{name}.graft.json"));
        std::fs::write(&sidecar, "{}").expect("sidecar");
        let on = |major: u32, minor: u32| {
            let card = profile::Card::Read(profile::CardReading {
                total: 24 << 30,
                unified_memory: false,
                name: "a test card".to_owned(),
                capability: arch::ComputeCapability::new(major, minor),
                built_for: arch::BuiltArchitectures::parse("86;120a").unwrap(),
            });
            let args: Vec<String> = ["--profile", "none"].map(String::from).to_vec();
            match crate::config::resolve_on(&args, |_| None, &crate::config::file::NoFiles, &|| card.clone()).expect("resolves") {
                crate::config::ConfigOutcome::Config(config) => config,
                other => panic!("expected a start, got {other:?}"),
            }
        };
        match prepare_model(&on(8, 6), &artifact.path) {
            Err(LoadError::RouteUnsupported(refusal)) => {
                assert!(refusal.contains("W4A4") && refusal.contains("a test card (8.6)"), "{refusal}")
            }
            Err(other) => panic!("expected the route refused, got {other}"),
            Ok(_) => panic!("expected the route refused"),
        }
        match prepare_model(&on(12, 0), &artifact.path) {
            Err(LoadError::RouteUnsupported(refusal)) => panic!("a Blackwell card runs it: {refusal}"),
            Err(_) => {}
            Ok(_) => panic!("the fixture holds no frontend"),
        }
        let _ = std::fs::remove_file(&sidecar);
    }

    /// GitHub #509 (the review of spec #503): on a Blackwell card a named
    /// dense prefill on the 27B's NVFP4 artifact is refused before its
    /// checksum is read, naming the option as the operator spelled it, by
    /// flag or by the environment; unnamed, the same load goes past that
    /// check, to be refused for what the fixture lacks.
    #[test]
    fn a_named_dense_prefill_on_the_nvfp4_artifact_is_refused_naming_the_option() {
        use crate::config::{arch, profile};
        use ignis_artifact::fixture::{self, FixtureObject};
        let body = FixtureObject::Tensor {
            name: "layers.0.mlp.gate_up",
            shape: vec![128, 64],
            format: "NVFP4",
            layout: "blockscale-k16-m128x4-v1",
            offset: 0,
            bytes: 4612,
        };
        let artifact = fixture::write_fixture(&[body], &vec![0u8; 4612], "dense-nvfp4").expect("fixture");
        let name = artifact.path.file_name().unwrap().to_str().unwrap().to_owned();
        let sidecar = artifact.path.with_file_name(format!("{name}.graft.json"));
        std::fs::write(&sidecar, "{}").expect("sidecar");
        let card = profile::Card::Read(profile::CardReading {
            total: 32 << 30,
            unified_memory: false,
            name: "a test card".to_owned(),
            capability: arch::ComputeCapability::new(12, 0),
            built_for: arch::BuiltArchitectures::parse("86;120a").unwrap(),
        });
        let on = |flags: &[&str], env: &'static [(&'static str, &'static str)]| {
            let args: Vec<String> = [&["--profile", "none"][..], flags].concat().into_iter().map(String::from).collect();
            let env = move |key: &str| env.iter().find(|(name, _)| *name == key).map(|(_, value)| value.to_string());
            match crate::config::resolve_on(&args, env, &crate::config::file::NoFiles, &|| card.clone()).expect("resolves") {
                crate::config::ConfigOutcome::Config(config) => config,
                other => panic!("expected a start, got {other:?}"),
            }
        };
        let named = [
            (on(&["--model-prefill-linear", "int8"], &[]), "--model-prefill-linear"),
            (on(&[], &[("IGNIS_MODEL_PREFILL_LINEAR", "int8")]), "IGNIS_MODEL_PREFILL_LINEAR"),
        ];
        for (config, spelled) in named {
            match prepare_model(&config, &artifact.path) {
                Err(LoadError::RouteUnsupported(refusal)) => {
                    assert!(refusal.starts_with(&format!("`{spelled} int8` names the dense prefill")), "{refusal}");
                    assert!(refusal.contains("NVFP4"), "{refusal}");
                }
                Err(other) => panic!("expected the dense prefill refused, got {other}"),
                Ok(_) => panic!("expected the dense prefill refused"),
            }
        }
        match prepare_model(&on(&[], &[]), &artifact.path) {
            Err(LoadError::RouteUnsupported(refusal)) => panic!("the fused prefill runs it: {refusal}"),
            Err(_) => {}
            Ok(_) => panic!("the fixture holds no frontend"),
        }
        let _ = std::fs::remove_file(&sidecar);
    }

    /// Every model the process serves text with starts its engine as a
    /// load's does: the placeholder, then two loads ([`load_model`], the
    /// start-up load's path and a switch's or a reload's), and each one's
    /// requests go on from the one before's ids instead of from 0 again.
    #[tokio::test]
    async fn every_loads_request_ids_go_on_from_the_load_before() {
        let placeholder = placeholder_model("m", 16);
        let mut ids = vec![submitted(placeholder.text_engine()).await];
        drop(placeholder);
        for _ in 0..2 {
            let (_artifact, prepared) = prepared("m");
            let loaded = load_model(prepared).expect("the mock loads");
            ids.push(submitted(loaded.model.text_engine()).await);
        }
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "{ids:?}");
    }

    /// Review-321d F2: a size of `image.sizes` past `image.max_target_cells`
    /// neither grows the load's largest target nor is served, and the load
    /// says so (`ignis.image.sizes_not_served`); the fake plans what the
    /// leaf would.
    #[test]
    fn a_size_past_the_cap_is_not_served_and_the_load_warns() {
        let args: Vec<String> = ["--image-sizes", "4096x4096;1024x1024", "--image-max-target-cells", "8000"].map(String::from).to_vec();
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
            panic!("a config")
        };
        use tracing_subscriber::layer::SubscriberExt;
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        let loaded = tracing::subscriber::with_default(subscriber, || {
            load_image_model("image.ninfer".into(), "ignis-image-2.1-turbo".into(), &config).map_err(|e| e.to_string())
        })
        .expect("the fake loads");
        let image = loaded.model.image_model().expect("the image model").clone();
        assert_eq!(image.plan().max_target_cells, 4096, "1024x1024, the largest size within 8,000 cells");
        assert_eq!(crate::images::served_sizes(&config.settings().image.sizes, image.plan()), [ImageSize::new(1024, 1024)]);
        let records: Vec<serde_json::Value> = sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
        let warned = records.iter().find(|event| event["event_name"] == "ignis.image.sizes_not_served").expect("the warning");
        let field = |name: &str| warned.get(name).or_else(|| warned["attributes"].get(name)).cloned();
        assert_eq!(field("sizes"), Some(serde_json::json!("4096x4096")), "{warned}");
        assert_eq!(field("max_target_cells"), Some(serde_json::json!(4096)), "{warned}");
    }

    /// GitHub #329 item 12, second review 2026-10-18: a pinned hot set the
    /// load cannot hold is refused naming where its budget was set -- the
    /// profile, the flag -- not always the flag; any other failure reads as
    /// it did.
    #[test]
    fn a_refused_pin_names_where_its_budget_was_set() {
        use crate::runtime::FlashNextLoadError;
        let resolved = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
                panic!("a config")
            };
            config
        };
        let refused = ignis_core::residency::PinRefused { asked: 2 << 30, most: 1 << 30, keep: 78, rows: 3, lanes: 3 };
        let message = |config: &crate::config::Config, error: FlashNextLoadError| LoadError::from_flash_next(error, config).to_string();
        let profiled = message(&resolved(&[]), FlashNextLoadError::PinnedExperts(refused.clone()));
        assert!(profiled.starts_with("`vram.pinned_expert_bytes (profile rtx5090 in the built-in profiles)` asks for 2147483648 bytes"), "{profiled}");
        let flagged = message(&resolved(&["--vram-pinned-expert-bytes", "2G"]), FlashNextLoadError::PinnedExperts(refused));
        assert!(flagged.starts_with("`--vram-pinned-expert-bytes` asks for"), "{flagged}");
        assert_eq!(message(&resolved(&[]), FlashNextLoadError::from("no MTP head")), "no MTP head");
    }

    /// GitHub #804: a local Qwen4-35B-A3B artifact is prepared as its own
    /// model, under its own id, from its header: the reduced model the
    /// converter wrote, with the published frontend. One named Flash-Next's
    /// is refused, as any other model's id is.
    #[test]
    fn a_qwen4_35b_a3b_artifact_is_prepared_as_its_own_model() {
        let artifact = qwen4_artifact("prepare");
        let prepare = |args: &[&str]| {
            let args: Vec<String> = ["--profile", "none"].iter().chain(args).map(|arg| arg.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
                panic!("a config")
            };
            prepare_model(&config, &artifact.0)
        };
        let prepared = prepare(&[]).unwrap_or_else(|refused| panic!("{refused}"));
        assert_eq!((prepared.family, prepared.model.as_str()), (ModelFamily::Qwen4_35bA3b, "qwen4-35b-a3b"));
        let refusal = prepare(&["--model-id", "qwen3.8-flash-next"]).err().expect("another model's id").to_string();
        assert!(refusal.contains("Qwen4-35B-A3B") && refusal.contains("qwen3.8-flash-next"), "{refusal}");
    }

    /// GitHub #809: kept as `.ignis`, the model is prepared from its own files
    /// alone, whichever of them the start is given, with no sidecar to check it
    /// against; a missing one is refused by its name.
    #[test]
    fn an_ignis_model_is_prepared_from_any_of_its_files_with_no_sidecar() {
        use ignis_artifact::ignis::pack::{repack, Layout, Repack};
        let artifact = qwen4_artifact("ignis");
        let dir = artifact.0.parent().unwrap().join("ignis");
        std::fs::create_dir(&dir).unwrap();
        let options = Repack { main: artifact.0.clone(), companions: Vec::new(), smallest_card_gb: 32, version: 1, date: "2026-12-04".into() };
        let first = repack(&options, &dir.join("qwen4.ignis"), Layout::Parts, &mut |_| {}).expect("it repacks");
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().path()).collect();
        files.sort();
        assert!(files.len() > 1 && files.iter().all(|file| file.extension().is_some_and(|e| e == "ignis")), "{files:?}");
        let args: Vec<String> = ["--profile", "none"].map(String::from).to_vec();
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
            panic!("a config")
        };
        for file in &files {
            let prepared = prepare_model(&config, file).unwrap_or_else(|refused| panic!("{}: {refused}", file.display()));
            assert_eq!((prepared.family, prepared.artifact), (ModelFamily::Qwen4_35bA3b, first.clone()), "{}", file.display());
        }
        let other = files.iter().find(|file| **file != first).unwrap();
        for (gone, given) in [(other, &first), (&first, other)] {
            let away = gone.with_extension("away");
            std::fs::rename(gone, &away).unwrap();
            let refused = prepare_model(&config, given).err().expect("a file is missing");
            assert!(matches!(refused, LoadError::ArtifactInvalid(_)), "{refused}");
            let name = gone.file_name().unwrap().to_str().unwrap();
            assert!(refused.to_string().contains(&format!("{name} (piece")) && refused.to_string().contains("is missing"), "{refused}");
            std::fs::rename(&away, gone).unwrap();
        }
    }

    /// The reduced Qwen4-35B-A3B the converter wrote (GitHub #800), packed in
    /// `name`'s scratch directory, which goes with it.
    pub(crate) struct Qwen4Artifact(pub(crate) std::path::PathBuf);

    impl Drop for Qwen4Artifact {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.0.parent().expect("its directory"));
        }
    }

    pub(crate) fn qwen4_artifact(name: &str) -> Qwen4Artifact {
        use ignis_artifact::packer::{pack, PackOptions};
        let work = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifact/tests/fixtures/qwen4_35b_a3b_work");
        let dir = std::env::temp_dir().join(format!("ignis-load-qwen4-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let artifact = Qwen4Artifact(dir.join("reduced-v2.ninfer"));
        let config = serde_json::from_slice(&std::fs::read(work.join("frontend/config.json")).expect("its config")).expect("json");
        let geometry = ignis_artifact::flash_next::FlashNextGeometry::from_config(&config, 512).expect("its geometry");
        let options = PackOptions::qwen4_35b_a3b(work, artifact.0.clone(), geometry);
        let options = PackOptions { keep_work: true, accept_status: vec!["fixture".into()], header_bytes: 1 << 20, ..options };
        pack(&options, &mut |_| {}).expect("it packs");
        artifact
    }

    /// GitHub #557 (ADR 0087): a Flash-Next start with vision on is refused
    /// before anything loads, naming the file, when its vision companion is
    /// not beside the artifact or is not its own -- pinned to another main
    /// container, or a merger of another width than Flash-Next's (the
    /// fixture's tower writes 64 rows, which the pin and the identity let
    /// through). With vision off nothing asks for the companion.
    #[test]
    fn a_flash_next_start_with_vision_refuses_a_missing_or_mismatched_companion_by_name() {
        use ignis_artifact::packer::{sidecar_path, VISION_ARTIFACT_FILE_NAME};
        use ignis_core::flash_next_vision::CompanionRefused;
        let config = |vision: bool| {
            let args: Vec<String> = ["--profile", "none"].into_iter().chain(vision.then_some("--vision-enabled")).map(String::from).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
                panic!("a config")
            };
            config
        };
        let refusal = |vision: bool, artifact: &std::path::Path| prepare_model(&config(vision), artifact).err();
        let main = ignis_artifact::flash_next::fixture::build("load-vision-companion").expect("the main fixture");
        let off = refusal(false, &main.path);
        assert!(!matches!(off, Some(LoadError::VisionCompanion(_))), "vision off asks for no companion: {off:?}");

        let Some(LoadError::VisionCompanion(missing)) = refusal(true, &main.path) else {
            panic!("no companion is refused by it")
        };
        assert!(matches!(missing, CompanionRefused::Missing { .. }), "{missing:?}");
        assert!(missing.to_string().contains(VISION_ARTIFACT_FILE_NAME), "{missing}");

        let companion = main.with_vision_companion().expect("its vision companion");
        let Some(LoadError::VisionCompanion(width)) = refusal(true, &main.path) else { panic!("refused for its width") };
        let width = width.to_string();
        assert!(width.contains(VISION_ARTIFACT_FILE_NAME) && width.contains("vision/merger/fc2") && width.contains("is 256 wide"), "{width}");

        let sidecar = sidecar_path(&companion);
        let mut pinned: serde_json::Value = serde_json::from_slice(&std::fs::read(&sidecar).expect("the sidecar")).expect("json");
        pinned["pair"]["main"]["content_hash"] = serde_json::json!("00");
        std::fs::write(&sidecar, pinned.to_string()).expect("pin it elsewhere");
        let Some(LoadError::VisionCompanion(elsewhere)) = refusal(true, &main.path) else { panic!("refused for its pin") };
        let elsewhere = elsewhere.to_string();
        assert!(elsewhere.contains(VISION_ARTIFACT_FILE_NAME) && elsewhere.contains("pair.main.content_hash is 00"), "{elsewhere}");
    }

    /// GitHub #827: a Qwen4-35B-A3B start with vision on asks for its own
    /// vision companion, refused before anything loads by its file's name when
    /// none is beside the artifact; the one of its widths opens, and with
    /// vision off nothing asks for one.
    #[test]
    fn a_qwen4_35b_a3b_start_with_vision_refuses_a_missing_companion_by_name() {
        use ignis_artifact::packer::QWEN4_35B_A3B_VISION_ARTIFACT_FILE_NAME;
        use ignis_core::flash_next_vision::CompanionRefused;
        let config = |flags: &[&str]| {
            let args: Vec<String> = ["--profile", "none"].iter().chain(flags).map(|flag| flag.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
                panic!("a config")
            };
            config
        };
        let artifact = qwen4_artifact("vision-companion");
        let companion = |flags: &[&str]| match prepare_model(&config(flags), &artifact.0) {
            Err(LoadError::VisionCompanion(refused)) => Some(refused),
            _ => None,
        };
        assert!(companion(&[]).is_none(), "vision off asks for no companion");
        let missing = companion(&["--qwen435ba3b-vision-enabled"]).expect("refused for its companion");
        assert!(matches!(missing, CompanionRefused::Missing { family: ModelFamily::Qwen4_35bA3b, .. }), "{missing:?}");
        let text = missing.to_string();
        assert!(text.contains(QWEN4_35B_A3B_VISION_ARTIFACT_FILE_NAME) && text.contains("Qwen4-35B-A3B"), "{text}");
        // No catalog entry downloads its tower alone: the refusal says where it comes from.
        assert!(!text.contains("model download") && text.contains("`vision` part"), "{text}");

        let main = ignis_artifact::Reader::open(&artifact.0).expect("the artifact");
        let hidden = ignis_artifact::flash_next::FlashNextGeometry::of(&main).expect("its geometry").hidden;
        ignis_artifact::flash_next::fixture::vision_companion_beside(&artifact.0, hidden).expect("a tower of its widths beside it");
        assert!(companion(&["--qwen435ba3b-vision-enabled"]).is_none(), "its own companion opens");
    }

    /// GitHub #816 (#815's): a Qwen4-35B-A3B start that drafts with DFlash2
    /// opens its drafter before the checksum is read and before anything
    /// loads, from the `dflash2` part of a `.ignis` file or its container
    /// beside the artifact, and refuses by name one that is missing, a file
    /// without the part, and another model's container in its place. A start
    /// that drafts with the MTP head, or not at all, opens none. The drafter is
    /// the reduced one its converter wrote (#813), packed beside the reduced model.
    #[test]
    fn a_qwen4_35b_a3b_start_with_dflash2_reads_its_drafter_and_refuses_a_missing_or_foreign_one_by_name() {
        use ignis_artifact::flash_next::{dflash2, QWEN4_35B_A3B_MODEL_ID};
        use ignis_artifact::ignis::pack::{repack, Layout, Repack};
        use ignis_artifact::packer::{pack, PackOptions};
        let config = |flags: &[&str]| {
            let args: Vec<String> = ["--profile", "none"].iter().chain(flags).map(|flag| flag.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("the options resolve") else {
                panic!("a config")
            };
            config
        };
        const DFLASH2: [&str; 4] = ["--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "3"];
        const MTP: [&str; 2] = ["--qwen435ba3b-spec-backend", "mtp"];
        let refused = |flags: &[&str], artifact: &std::path::Path| match prepare_model(&config(flags), artifact) {
            Err(LoadError::Dflash2Drafter(why)) => Some(why),
            Ok(_) => None,
            Err(other) => panic!("refused for another reason: {other}"),
        };
        let artifact = qwen4_artifact("dflash2-drafter");
        let dir = artifact.0.parent().expect("its directory").to_path_buf();
        let own = dflash2::Companion::of(QWEN4_35B_A3B_MODEL_ID).expect("Qwen4-35B-A3B has a drafter");
        let drafter = dir.join(own.file_name);

        assert!(refused(&[], &artifact.0).is_none() && refused(&MTP, &artifact.0).is_none(), "no drafter asked for");
        let missing = refused(&DFLASH2, &artifact.0).expect("no drafter beside it");
        assert!(missing.contains(own.file_name) && missing.contains("not beside"), "{missing}");

        let work = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifact/tests/fixtures/qwen4_35b_a3b_work_dflash2");
        let tree = dir.join("work-dflash2");
        copy_tree(&work, &tree);
        let options = PackOptions::dflash2(own.clone(), tree, drafter.clone(), artifact.0.clone());
        let options = PackOptions { keep_work: true, accept_status: vec!["fixture".into()], ..options };
        pack(&options, &mut |_| {}).expect("the reduced drafter packs beside its model");
        assert_eq!(refused(&DFLASH2, &artifact.0), None, "its own drafter beside it opens");

        let repacked = |name: &str, parts: Vec<(String, std::path::PathBuf)>| {
            let options = Repack { main: artifact.0.clone(), companions: parts, smallest_card_gb: 32, version: 1, date: "2026-12-05".into() };
            repack(&options, &dir.join(name), Layout::Parts, &mut |_| {}).expect("it repacks")
        };
        let with_part = repacked("with.ignis", vec![(dflash2::PART.into(), drafter.clone())]);
        let bare = repacked("bare.ignis", Vec::new());
        assert_eq!(refused(&DFLASH2, &with_part), None, "the drafter is read from its part");
        let no_part = refused(&DFLASH2, &bare).expect("a file without the part");
        assert!(no_part.contains("no dflash2 part"), "{no_part}");

        // Another model's container under the drafter's name, with its pin.
        std::fs::copy(&artifact.0, &drafter).expect("the main container in the drafter's place");
        let foreign = refused(&DFLASH2, &artifact.0).expect("another model's container");
        assert!(foreign.contains("qwen4-35b-a3b-dflash2") && foreign.contains("artifact model_id qwen4-35b-a3b "), "{foreign}");
    }

    fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
        std::fs::create_dir_all(to).expect("a directory");
        for entry in std::fs::read_dir(from).expect("a fixture tree") {
            let entry = entry.expect("an entry");
            if entry.file_type().expect("a type").is_dir() {
                copy_tree(&entry.path(), &to.join(entry.file_name()));
            } else {
                std::fs::copy(entry.path(), to.join(entry.file_name())).expect("a copy");
            }
        }
    }

    /// GitHub #576: the load's log names the draft rule and the drafter's
    /// settings after what it named before, whichever rule runs.
    #[test]
    fn the_load_log_names_the_draft_rule_and_the_drafter_settings() {
        use ignis_core::{DraftRule, DrafterSampling, Speculation, SpeculativeBackend};
        let the_27b = ModelFamily::Qwen38_27b;
        let spec = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
        assert_eq!(
            speculation_text(the_27b, LoadSpeculation::Runs(Some(spec)), named(Some(spec)), NVFP4, true),
            "dflash2 draft_tokens=7 draft_head=full draft_rule=fixed drafter_temperature_factor=0.9 drafter_top_p=0.95"
        );
        let sampled = spec.with_draft_rule(DraftRule::Sampled, DrafterSampling { temperature_factor_milli: 1000, top_p_milli: 875 });
        assert_eq!(
            speculation_text(the_27b, LoadSpeculation::Runs(Some(sampled)), named(Some(sampled)), NVFP4, true),
            "dflash2 draft_tokens=7 draft_head=full draft_rule=sampled drafter_temperature_factor=1 drafter_top_p=0.875"
        );
        assert_eq!(speculation_text(the_27b, LoadSpeculation::Runs(None), named(None), NVFP4, false), "off");
    }

    /// GitHub #690 (spec #684, user story 25): a load of two round shapes
    /// names after them the shape rule's thresholds and the shape policy it
    /// resolved, with the policy's window and period ratios; a load at 7
    /// drafts or fewer reads none of them, and its line is what it was.
    /// GitHub #715: the cost table's seven rows, and the policy the load runs:
    /// `mixed` where it runs mixed rounds, `aggregate` with the `mixed` it was
    /// given beside it at 8 to 14 drafts (GitHub #720: on either body).
    #[test]
    fn the_load_log_names_a_two_shape_loads_shape_rule_and_shape_policy() {
        use ignis_core::{PeriodTableSetting, ShapeEstimate, ShapePolicy, ShapeRule, Speculation, SpeculativeBackend};
        let the_27b = ModelFamily::Qwen38_27b;
        let table = |uniform| PeriodTableSetting::uniform(uniform).unwrap();
        let wide = Speculation::new(SpeculativeBackend::Dflash2, 15).unwrap();
        assert_eq!(
            speculation_text(the_27b, LoadSpeculation::Runs(Some(wide)), named(Some(wide)), NVFP4, false),
            "dflash2 draft_tokens=15 draft_head=full draft_rule=fixed drafter_temperature_factor=0.9 drafter_top_p=0.95 \
             shape_enter_accepted=7 shape_stay_accepted=6 shape_policy=aggregate shape_estimate_rounds=16 \
             shape_period_ratios=1.128/1.159,1.29/1.112,1.249,1.363/1.132,1.217,1.344,1.344/1.083,1.196,1.196/1.109,1.109/1"
        );
        let all = wide
            .with_shape_rule(ShapeRule::new(5, 12).unwrap())
            .unwrap()
            .with_shape_policy(ShapePolicy::All, ShapeEstimate::new(8, table([1000, 1200, 1250, 2000])).unwrap());
        assert_eq!(
            speculation_text(the_27b, LoadSpeculation::Runs(Some(all)), named(Some(all)), NVFP4, false),
            "dflash2 draft_tokens=15 draft_head=full draft_rule=fixed drafter_temperature_factor=0.9 drafter_top_p=0.95 \
             shape_enter_accepted=5 shape_stay_accepted=12 shape_policy=all shape_estimate_rounds=8 \
             shape_period_ratios=1/1.159,1.2/1.112,1.249,1.25/1.132,1.217,1.344,2/1.083,1.196,1.196/1.109,1.109/1"
        );
        let line_holding = |draft_tokens: u32, holds_a_mix: bool| {
            let mixed = Speculation::new(SpeculativeBackend::Dflash2, draft_tokens)
                .unwrap()
                .with_shape_policy(ShapePolicy::Mixed, ShapeEstimate::new(16, table([1100, 1200, 1300, 1400])).unwrap());
            speculation_text(the_27b, LoadSpeculation::Runs(Some(mixed)), named(Some(mixed)), NVFP4, holds_a_mix)
        };
        let line = |draft_tokens: u32| line_holding(draft_tokens, draft_tokens == 15);
        let shapes = |draft_tokens: u32, policy: &str| {
            format!(
                "dflash2 draft_tokens={draft_tokens} draft_head=full draft_rule=fixed drafter_temperature_factor=0.9 drafter_top_p=0.95 \
                 shape_enter_accepted=7 shape_stay_accepted=6 shape_policy={policy} shape_estimate_rounds=16 \
                 shape_period_ratios=1.1/1.159,1.2/1.112,1.249,1.3/1.132,1.217,1.344,1.4/1.083,1.196,1.196/1.109,1.109/1"
            )
        };
        assert_eq!(line(15), shapes(15, "mixed"), "15 drafts run `mixed`, on either body (#720)");
        assert_eq!(line(10), shapes(10, "aggregate shape_policy_given=mixed"), "10 drafts run `aggregate`");
        // GitHub #711: and at 15 drafts where the load holds no mix (its pool's, or IGNIS_MIXED_ROUNDS=0's).
        assert_eq!(line_holding(15, false), shapes(15, "aggregate shape_policy_given=mixed"), "a load that holds no mix");
        let seven = Speculation::new(SpeculativeBackend::Dflash2, 7)
            .unwrap()
            .with_shape_policy(ShapePolicy::Mixed, ShapeEstimate::new(8, table([1000, 1200, 1250, 2000])).unwrap());
        assert_eq!(
            speculation_text(the_27b, LoadSpeculation::Runs(Some(seven)), named(Some(seven)), NVFP4, false),
            "dflash2 draft_tokens=7 draft_head=full draft_rule=fixed drafter_temperature_factor=0.9 drafter_top_p=0.95"
        );
    }

    /// GitHub #720 (spec #711): a 27B load runs its body's cost table, the
    /// trellis body's on a trellis artifact and the NVFP4 body's on the NVFP4
    /// one, unless a table is named whole, by flag or in a file, which either
    /// body runs as it is (the NVFP4 body's table among them); the four-value
    /// form's mixed entries are the body's, and an earlier build's file, its
    /// four ratios at their default, names none. Its load log names the table
    /// it runs.
    #[test]
    fn a_27b_load_runs_its_bodys_cost_table_unless_one_is_named_whole() {
        use ignis_artifact::Body27b;
        let ratios = |flags: &[&str], file: Option<&str>, body| {
            let mut args: Vec<String> = ["--spec-backend", "dflash2", "--spec-draft-tokens", "15"].iter().chain(flags).map(|f| f.to_string()).collect();
            let files = crate::config::file::testing::MemFiles::with(&[("c.yaml", file.unwrap_or(""))]);
            if file.is_some() {
                args.extend(["--config".to_owned(), "c.yaml".to_owned()]);
            }
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve_with(&args, |_| None, &files).unwrap() else { unreachable!() };
            let config = config.for_family(ModelFamily::Qwen38_27b).unwrap();
            let line = speculation_text(ModelFamily::Qwen38_27b, LoadSpeculation::Runs(config.speculation), ShapePolicyGiven::of(&config), Some(body), true);
            line.split_once("shape_period_ratios=").map(|(_, table)| table.to_owned()).unwrap_or_else(|| panic!("{line}"))
        };
        let trellis = "1.364/1.214,1.407/1.162,1.502,1.629/1.291,1.391,1.55,1.606/1.082,1.204,1.243/1.117,1.154/1.036";
        let nvfp4 = "1.128/1.159,1.29/1.112,1.249,1.363/1.132,1.217,1.344,1.344/1.083,1.196,1.196/1.109,1.109/1";
        assert_eq!(ratios(&[], None, Body27b::Trellis), trellis, "the trellis body's default");
        assert_eq!(ratios(&[], None, Body27b::Nvfp4), nvfp4, "the NVFP4 body's default");
        let named = "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,1.24/1.5";
        let in_file = |rows: &str| format!("spec:
  qwen38:
    shape_period_ratios: [[{}]]
", rows.replace(',', ", ").replace('/', "], ["));
        for body in [Body27b::Trellis, Body27b::Nvfp4] {
            assert_eq!(ratios(&["--spec-shape-period-ratios", named], None, body), named, "{body:?}: the named table");
            assert_eq!(ratios(&["--spec-shape-period-ratios", nvfp4], None, body), nvfp4, "{body:?}: the NVFP4 table, named");
            assert_eq!(ratios(&[], Some(&in_file(nvfp4)), body), nvfp4, "{body:?}: the NVFP4 table, in a file");
            assert_eq!(ratios(&["--spec-shape-period-ratios", "auto"], None, body), ratios(&[], None, body), "{body:?}: auto");
        }
        // The four-value form: its uniform entries beside the body's mixed ones.
        let four = ["--spec-shape-period-ratios", "1.1,1.2,1.3,1.4"];
        assert_eq!(ratios(&four, None, Body27b::Trellis), "1.1/1.214,1.2/1.162,1.502,1.3/1.291,1.391,1.55,1.4/1.082,1.204,1.243/1.117,1.154/1.036");
        assert_eq!(ratios(&four, None, Body27b::Nvfp4), "1.1/1.159,1.2/1.112,1.249,1.3/1.132,1.217,1.344,1.4/1.083,1.196,1.196/1.109,1.109/1");
        let earlier = "spec:
  qwen38:
    shape_period_ratios: [1.128, 1.29, 1.363, 1.344]
";
        assert_eq!(ratios(&[], Some(earlier), Body27b::Trellis), trellis, "an earlier build's file names no table");
    }

    /// A 27B config resolved from `args` beside a config file `file` (empty: none).
    fn the_27b(args: &[&str], file: &str) -> crate::config::Config {
        let mut args: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
        let files = crate::config::file::testing::MemFiles::with(&[("c.yaml", file)]);
        if !file.is_empty() {
            args.extend(["--config".to_owned(), "c.yaml".to_owned()]);
        }
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve_with(&args, |_| None, &files).unwrap() else { unreachable!() };
        config.for_family(ModelFamily::Qwen38_27b).unwrap()
    }

    /// GitHub #711 (ADR 0106): the shape policy a profile gives is the NVFP4
    /// body's, measured and served on the RTX 5090: under `rtx5090` a trellis
    /// body runs `aggregate` and plans no mixed graph, the NVFP4 body `mixed`
    /// with its twelve; `mixed` the operator names, by flag or in a file, a
    /// trellis body runs, its graphs planned.
    #[test]
    fn a_trellis_body_runs_a_profiles_mixed_as_aggregate_and_a_named_mixed_as_mixed() {
        use ignis_artifact::Body27b;
        use ignis_core::ShapePolicy;
        let on = |args: &[&str], file: &str, body| {
            let config = the_27b(args, file);
            let runs = speculation_on(config.speculation, ShapePolicyGiven::of(&config), body);
            let asked = ignis_core::lane_lines::mixed_rounds_asked(None, runs);
            let planned = ignis_core::lane_lines::mixed_graphs(runs, asked, 8, 2, body);
            (runs.map(|s| s.shape_policy_runs()), planned.mixes.len())
        };
        let profile = ["--profile", "rtx5090"];
        assert_eq!(on(&profile, "", Body27b::Trellis), (Some(ShapePolicy::Aggregate), 0), "the profile's, on a trellis body");
        assert_eq!(on(&profile, "", Body27b::Nvfp4), (Some(ShapePolicy::Mixed), 12), "the profile's, on the NVFP4 body");
        let named = ["--profile", "rtx5090", "--spec-backend", "dflash2", "--spec-draft-tokens", "15", "--spec-shape-policy", "mixed"];
        assert_eq!(on(&named, "", Body27b::Trellis), (Some(ShapePolicy::Mixed), 12), "named by flag");
        let file = "spec:\n  qwen38:\n    backend: dflash2\n    draft_tokens: 15\n    shape_policy: mixed\n";
        assert_eq!(on(&profile, file, Body27b::Trellis), (Some(ShapePolicy::Mixed), 12), "named in a file");
    }

    /// GitHub #711: a load the operator gave `mixed` whose pool holds no mix (a mix of
    /// `w` extended lanes beside `n` base lanes takes `w + n` lanes and `2w +
    /// n` GDN slots) is named with its lanes and GDN slots, so its load can say
    /// why it runs `aggregate`; one that holds a mix, one given another policy
    /// and one at another window, which runs `aggregate` and says so, are not.
    #[test]
    fn a_mixed_load_whose_pool_holds_no_mix_is_named_with_its_lanes_and_slots() {
        use ignis_core::{ShapeEstimate, ShapePolicy, Speculation, SpeculativeBackend};
        let at = |draft_tokens: u32, policy| {
            Some(Speculation::new(SpeculativeBackend::Dflash2, draft_tokens).unwrap().with_shape_policy(policy, ShapeEstimate::default()))
        };
        let pool = |speculation, lanes, retained| pool_without_a_mix(speculation, named(speculation), lanes, retained);
        assert_eq!(pool(at(15, ShapePolicy::Mixed), 2, 0), Some((2, 2)), "`rtx-16gb`'s two lanes");
        assert_eq!(pool(at(15, ShapePolicy::Mixed), 1, 2), Some((1, 3)), "one lane");
        assert_eq!(pool(at(15, ShapePolicy::Mixed), 2, 1), None, "1+1 in three slots");
        assert_eq!(pool(at(15, ShapePolicy::Mixed), 8, 0), None, "the twelve");
        assert_eq!(pool(at(15, ShapePolicy::Aggregate), 2, 0), None, "`aggregate`");
        assert_eq!(pool(at(10, ShapePolicy::Mixed), 2, 0), None, "10 drafts");
        assert_eq!(pool(None, 2, 0), None, "no speculation");
    }

    /// GitHub #711: the no-mix WARN is the operator's `mixed`. Under the
    /// `rtx5090` profile's own, a load that holds no mix (one lane, two
    /// without a retained slot, a trellis body) runs `aggregate` without it,
    /// and its line names the profile's policy beside the one it runs
    /// (`shape_policy_profile`); a load the operator gave `mixed` warns at
    /// those lanes, and its line names the policy given. A window named past
    /// the profile's is GitHub #729's
    /// (`mixed_at_a_window_other_than_15_runs_aggregate_and_warns_naming_whose_it_was`).
    #[test]
    fn a_profiles_mixed_that_holds_no_mix_runs_aggregate_without_a_warn_and_its_line_says_whose_it_was() {
        use ignis_artifact::Body27b;
        let load = |args: &[&str], body, lanes, retained| {
            let config = the_27b(args, "");
            let given = ShapePolicyGiven::of(&config);
            let runs = speculation_on(config.speculation, given, body);
            let asked = ignis_core::lane_lines::mixed_rounds_asked(None, runs);
            let holds_a_mix = !ignis_core::lane_lines::mixed_graphs(runs, asked, lanes, retained, body).mixes.is_empty();
            let line = speculation_text(ModelFamily::Qwen38_27b, LoadSpeculation::Runs(runs), given, Some(body), holds_a_mix);
            let policy: Vec<&str> = line.split(' ').filter(|field| field.starts_with("shape_policy")).collect();
            (pool_without_a_mix(runs, given, lanes, retained), policy.join(" "))
        };
        let profile = ["--profile", "rtx5090"];
        let named = ["--profile", "rtx5090", "--spec-backend", "dflash2", "--spec-draft-tokens", "15", "--spec-shape-policy", "mixed"];
        let (by_profile, by_name) = ("shape_policy=aggregate shape_policy_profile=mixed", "shape_policy=aggregate shape_policy_given=mixed");
        assert_eq!(load(&profile, Body27b::Nvfp4, 8, 0), (None, "shape_policy=mixed".to_owned()), "the profile's, the twelve held");
        for (lanes, retained) in [(1, 2), (2, 0)] {
            assert_eq!(load(&profile, Body27b::Nvfp4, lanes, retained), (None, by_profile.to_owned()), "the profile's at {lanes} lanes");
            let warned = Some((lanes, lanes + retained));
            assert_eq!(load(&named, Body27b::Nvfp4, lanes, retained), (warned, by_name.to_owned()), "named, at {lanes} lanes");
        }
        assert_eq!(load(&profile, Body27b::Trellis, 8, 0), (None, by_profile.to_owned()), "the profile's on a trellis body");
    }

    /// GitHub #729: `mixed` at a DFlash2 window mixed rounds do not run at
    /// (15) runs `aggregate`, and one WARN says so, naming the window and
    /// whose `mixed` it was: the `rtx5090` profile's under a window the
    /// operator names, whose line then names no policy beside the one it
    /// runs, or the operator's, whose line still names it. At 15, where the
    /// profile's `mixed` is not in force (a trellis body), for another policy
    /// and on an MTP load there is none.
    #[test]
    fn mixed_at_a_window_other_than_15_runs_aggregate_and_warns_naming_whose_it_was() {
        use crate::config::source::Source;
        use ignis_artifact::Body27b;
        let load = |args: &[&str], body| {
            let config = the_27b(args, "");
            let given = ShapePolicyGiven::of(&config);
            let runs = speculation_on(config.speculation, given, body);
            let line = speculation_text(ModelFamily::Qwen38_27b, LoadSpeculation::Runs(runs), given, Some(body), false);
            let policy: Vec<&str> = line.split(' ').filter(|field| field.starts_with("shape_policy")).collect();
            (mixed_at_another_window(runs, given), policy.join(" "))
        };
        let at = |window: &'static str, more: &[&'static str]| -> Vec<&'static str> {
            ["--profile", "rtx5090", "--spec-backend", "dflash2", "--spec-draft-tokens", window].iter().chain(more).copied().collect()
        };
        for (window, drafts) in [("8", 8), ("10", 10), ("14", 14)] {
            let by_profile = (Some((drafts, Source::Profile)), "shape_policy=aggregate".to_owned());
            assert_eq!(load(&at(window, &[]), Body27b::Nvfp4), by_profile, "the profile's at {window}");
            let by_name = (Some((drafts, Source::Flag)), "shape_policy=aggregate shape_policy_given=mixed".to_owned());
            assert_eq!(load(&at(window, &["--spec-shape-policy", "mixed"]), Body27b::Nvfp4), by_name, "named at {window}");
            assert_eq!(load(&at(window, &["--spec-shape-policy", "mixed"]), Body27b::Trellis).0, by_name.0, "named, on a trellis body");
            assert_eq!(load(&at(window, &[]), Body27b::Trellis), (None, "shape_policy=aggregate".to_owned()), "the NVFP4 body's");
            assert_eq!(load(&at(window, &["--spec-shape-policy", "all"]), Body27b::Nvfp4).0, None, "`all`");
        }
        // A load of one round shape names no policy, and still warns.
        assert_eq!(load(&at("7", &[]), Body27b::Nvfp4), (Some((7, Source::Profile)), String::new()), "7 drafts");
        assert_eq!(load(&["--profile", "rtx5090"], Body27b::Nvfp4).0, None, "the profile's own 15");
        assert_eq!(load(&at("15", &["--spec-shape-policy", "mixed"]), Body27b::Nvfp4).0, None, "15 named");
        let mtp = ["--profile", "rtx5090", "--spec-backend", "mtp"];
        assert_eq!(load(&mtp, Body27b::Nvfp4).0, None, "the MTP head");
    }

    /// GitHub #729: a file `config generate` writes under `rtx5090` leaves the
    /// profile's `mixed` to the profile, so a start from it keeps the policy
    /// the NVFP4 body's: a trellis body runs `aggregate`, and the NVFP4 body
    /// `mixed`.
    #[test]
    fn a_generated_files_profile_mixed_stays_the_nvfp4_bodys() {
        use crate::config::file::{generated_document, Format};
        use ignis_artifact::Body27b;
        let text = Format::Yaml.write(&generated_document(&the_27b(&["--profile", "rtx5090"], "")));
        let read = the_27b(&[], &text);
        let given = ShapePolicyGiven::of(&read);
        let runs = |body| speculation_on(read.speculation, given, body).map(|s| s.shape_policy());
        assert_eq!(runs(Body27b::Trellis), Some(ignis_core::ShapePolicy::Aggregate), "{text}");
        assert_eq!(runs(Body27b::Nvfp4), Some(ignis_core::ShapePolicy::Mixed));
    }

    /// GitHub #623: the 27B's MTP load names its drafter and its window, and
    /// nothing of DFlash2's; at a window of 0 it says it is off for that.
    /// Flash-Next's line is what it was.
    #[test]
    fn the_load_log_names_the_27bs_mtp_drafter_and_its_window() {
        use ignis_core::{DraftRule, DrafterSampling, Speculation, SpeculativeBackend};
        let mtp = Speculation::new(SpeculativeBackend::Mtp, 5).unwrap().with_draft_rule(DraftRule::Fixed, DrafterSampling::default());
        assert_eq!(speculation_text(ModelFamily::Qwen38_27b, LoadSpeculation::Runs(Some(mtp)), named(Some(mtp)), NVFP4, false), "mtp draft_tokens=5");
        assert_eq!(speculation_text(ModelFamily::Qwen38_27b, LoadSpeculation::MtpWindowZero, named(None), NVFP4, false), "off (mtp draft_tokens=0)");
        assert_eq!(
            speculation_text(ModelFamily::FlashNext, LoadSpeculation::Runs(Some(mtp)), named(Some(mtp)), None, false),
            "mtp draft_tokens=5 draft_head=full draft_rule=fixed drafter_temperature_factor=0.9 drafter_top_p=0.95"
        );
        let config = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|f| f.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).unwrap() else { unreachable!() };
            config.for_family(ModelFamily::Qwen38_27b).unwrap()
        };
        let of = |flags: &[&str], family| LoadSpeculation::of(&config(flags), family, None);
        let zero = ["--spec-backend", "mtp", "--spec-draft-tokens", "0", "--vision-enabled", "false"];
        assert_eq!(of(&zero, ModelFamily::Qwen38_27b), LoadSpeculation::MtpWindowZero);
        assert_eq!(of(&["--spec-backend", "off"], ModelFamily::Qwen38_27b), LoadSpeculation::Runs(None), "off is off, not the head's window of 0");
        let runs = Speculation::new(SpeculativeBackend::Mtp, 7).unwrap();
        let default = config(&["--spec-backend", "mtp", "--vision-enabled", "false"]);
        assert_eq!(LoadSpeculation::of(&default, ModelFamily::Qwen38_27b, Some(runs)), LoadSpeculation::Runs(Some(runs)));
        assert_eq!(of(&zero, ModelFamily::FlashNext), LoadSpeculation::Runs(None), "only the 27B's MTP load names its window of 0");
    }
}
