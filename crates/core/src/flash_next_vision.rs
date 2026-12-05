//! The vision tower of a model Flash-Next's program runs, at load (GitHub
//! #557, ADR 0087): its vision
//! companion opened beside the main container and held to it before any
//! byte of the tower is read -- the sidecar's pair pin
//! ([`ignis_artifact::flash_next::vision::check_pair`]), the container's
//! identity, and the width its merger writes, which must be the text
//! model's hidden width ([`EmbeddingWidth::from_inventory`]) -- then bound
//! where the vision residency keeps the tower: in mapped pinned host memory,
//! staged into the prefill scratch for each encode, or on the device (ADR
//! 0075). A start with vision on refuses a missing or mismatched companion
//! naming its file; the server checks it before the load starts.

use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::vision;
use ignis_artifact::packer::{
    sidecar_path, QWEN4_35B_A3B_ARTIFACT_FILE_NAME, QWEN4_35B_A3B_VISION_ARTIFACT_FILE_NAME, VISION_ARTIFACT_FILE_NAME,
};
use ignis_artifact::{InventoryEntry, Reader, VisionResidency};

use crate::compute::ModelFamily;
use crate::vision::EmbeddingWidth;

/// The part of a `.ignis` model that holds its vision encoder.
const PART: &str = "vision";

/// Where a model directory keeps the vision companion of the model it holds:
/// Qwen4-35B-A3B's where it holds that one, else Flash-Next's.
pub fn companion_in(model_dir: &Path) -> PathBuf {
    let qwen4 = model_dir.join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME).exists();
    model_dir.join(if qwen4 { QWEN4_35B_A3B_VISION_ARTIFACT_FILE_NAME } else { VISION_ARTIFACT_FILE_NAME })
}

/// Why a load with vision on refuses a model's vision companion: each names
/// the companion's file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompanionRefused {
    /// No companion beside the artifact of `family`.
    Missing { family: ModelFamily, path: PathBuf },
    /// One that is not this artifact's: its sidecar unreadable, its pair pin
    /// another main container's, another container in its place, or a
    /// merger writing another width than the model's.
    Mismatched { family: ModelFamily, path: PathBuf, reason: String },
    /// A `.ignis` model whose vision part cannot be had: it has none, or the
    /// file that holds it is missing.
    NoPart { path: PathBuf, reason: String },
}

impl std::fmt::Display for CompanionRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing { family, path } => {
                write!(f, "vision is on, and {}'s vision companion {} is not beside its artifact: ", family.name(), path.display())?;
                // Flash-Next's catalog entry downloads the companion beside
                // its artifact; Qwen4-35B-A3B's tower ships in its `.ignis`
                // file alone (GitHub #827).
                match family {
                    ModelFamily::FlashNext => write!(f, "`ignis-server model download {}` fetches it", family.model_id())?,
                    _ => write!(f, "its `.ignis` file holds it as its `vision` part")?,
                }
                write!(f, ", or turn vision off (--vision-enabled false)")
            }
            Self::Mismatched { family, path, reason } => {
                write!(f, "{}'s vision companion {} is not this artifact's: {reason}", family.name(), path.display())
            }
            Self::NoPart { path, reason } => write!(
                f,
                "vision is on, and {} cannot load its encoder: {reason}; turn vision off (--vision-enabled false)",
                path.display()
            ),
        }
    }
}

impl std::error::Error for CompanionRefused {}

/// The vision companion, opened beside the main container and held to it.
pub struct Companion {
    own: vision::Companion,
    path: PathBuf,
    reader: Reader,
    width: EmbeddingWidth,
}

impl Companion {
    /// The companion beside the main container at `main_path` (opened as
    /// `main`), for a text model `model_hidden` wide: its sidecar's pair pin
    /// against `main`, its identity (the model's own vision companion, of the
    /// encoding this build binds), then its merger's width against the
    /// model's, each refused naming the file. A model with no vision
    /// companion is refused by name.
    pub fn open(main_path: &Path, main: &Reader, model_hidden: u64) -> Result<Self, CompanionRefused> {
        let model_id = &main.identity().model_id;
        let no_tower = |reason: String| CompanionRefused::NoPart { path: main_path.to_path_buf(), reason };
        let own = vision::Companion::of(model_id).map_err(|e| no_tower(e.to_string()))?;
        let path = vision::companion_path(main_path, main).map_err(|e| no_tower(e.to_string()))?;
        let family = ModelFamily::of_flash_next_program(model_id).map_err(no_tower)?;
        if !path.exists() {
            return Err(CompanionRefused::Missing { family, path });
        }
        let mismatched = |reason: String| CompanionRefused::Mismatched { family, path: path.clone(), reason };
        // A `.ignis` model's part is held to it by its file's index.
        let reader = if main.model().is_some() {
            main.part(PART).map_err(|e| CompanionRefused::NoPart { path: path.clone(), reason: e.to_string() })?
        } else {
            let sidecar = sidecar_path(&path);
            let text = std::fs::read(&sidecar).map_err(|e| mismatched(format!("read {}: {e}", sidecar.display())))?;
            let sidecar: serde_json::Value =
                serde_json::from_slice(&text).map_err(|e| mismatched(format!("{}: {e}", sidecar.display())))?;
            vision::check_pair(&sidecar, main).map_err(|e| mismatched(e.to_string()))?;
            Reader::open(&path).map_err(|e| mismatched(format!("open: {e}")))?
        };
        vision::check_identity(&reader, &own).map_err(|e| mismatched(e.to_string()))?;
        let rows = vision::merger_width(&reader).map_err(|e| mismatched(e.to_string()))?;
        let width = EmbeddingWidth::from_inventory(&vision::scope(&own.tower_writing(rows)), model_hidden).map_err(|e| mismatched(e.to_string()))?;
        Ok(Self { own, path, reader, width })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    /// The width the merger writes: the model's hidden width.
    pub fn width(&self) -> EmbeddingWidth {
        self.width
    }

    /// Bind the tower where `residency` keeps it, every object of the
    /// companion consumed, in the companion's own formats.
    pub fn bind(&self, residency: VisionResidency) -> Result<TowerPlan, String> {
        let tower = self.own.tower_writing(self.width.hidden());
        let plan = vision::bind(&self.reader, &self.own, &tower, residency)
            .map_err(|e| format!("bind the vision companion {}: {e}", self.path.display()))?;
        let host_mapped_bytes = ignis_artifact::vision_host_mapped_bytes(&self.reader, &plan.plan);
        Ok(TowerPlan { entries: vision::scope(&tower), plan, host_mapped_bytes })
    }
}

/// The tower's bind: what the reservation plan, the host plan and the load
/// all read.
pub struct TowerPlan {
    /// The tower's objects, in the order [`TowerPlan::plan`] bound them.
    pub entries: Vec<InventoryEntry>,
    pub plan: vision::VisionPlan,
    host_mapped_bytes: u64,
}

impl TowerPlan {
    /// What the tower pins in mapped host memory under the `host` residency:
    /// its spans, with their 4 KiB padding -- the host plan's `vision_tower`
    /// line. 0 on the device.
    pub fn host_mapped_bytes(&self) -> u64 {
        self.host_mapped_bytes
    }

    /// What the tower takes in VRAM under the `device` residency: a weights
    /// line. 0 in host memory.
    pub fn device_bytes(&self) -> u64 {
        self.plan.plan.device_capacity_bytes
    }
}

#[cfg(feature = "cuda")]
pub use device::Tower;

#[cfg(feature = "cuda")]
mod device {
    use std::ffi::CString;
    use std::path::Path;

    use ignis_artifact::{materialize, CudaDevice, MaterializedArtifact, Reader, VisionResidency};

    use super::{Companion, TowerPlan};
    use crate::model_load::ffi;

    /// The tower placed where its residency keeps it, and its descriptors:
    /// what a Flash-Next load with vision hands the leaf beside the trunk's
    /// (`vision/*`). The model that loads it must be dropped first: its
    /// descriptors point into this tower's memory.
    pub struct Tower {
        _names: Vec<CString>,
        tensors: Vec<ffi::IgnisBoundTensor>,
        plan: TowerPlan,
        artifact: MaterializedArtifact,
        device: CudaDevice,
    }

    impl Tower {
        /// A Flash-Next load's tower, `None` without `vision`: the companion
        /// beside the main container at `main_path` (opened as `main`), held
        /// to it and to the model's `model_hidden` width before any byte of
        /// it is read ([`Companion::open`]), then bound and placed where
        /// `vision`'s residency keeps it.
        pub fn for_load(
            vision: Option<crate::vision::Vision>,
            main_path: &Path,
            main: &Reader,
            model_hidden: u64,
        ) -> Result<Option<Self>, String> {
            let Some(vision) = vision else {
                return Ok(None);
            };
            let companion = Companion::open(main_path, main, model_hidden).map_err(|e| e.to_string())?;
            Self::load(&companion, vision.residency()).map(Some)
        }

        /// `companion`'s tower, bound and placed under `residency`.
        pub fn load(companion: &Companion, residency: VisionResidency) -> Result<Self, String> {
            let plan = companion.bind(residency)?;
            let mut device = CudaDevice::create(0).map_err(|e| format!("CUDA device: {e}"))?;
            let artifact = materialize(companion.reader(), &plan.plan.plan, &mut device, None)
                .map_err(|e| format!("materialize the vision tower: {e}"))?;
            let (names, tensors) = crate::model_load::vision_tower_tensors(&plan, &artifact)?;
            Ok(Self { _names: names, tensors, plan, artifact, device })
        }

        pub(crate) fn bound_tensors(&self) -> &[ffi::IgnisBoundTensor] {
            &self.tensors
        }

        /// The bind the tower was placed by (a plan's descriptors read it).
        pub fn plan(&self) -> &TowerPlan {
            &self.plan
        }
    }

    impl Drop for Tower {
        fn drop(&mut self) {
            let _ = self.artifact.release_arena(&mut self.device);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ignis_artifact::flash_next::fixture;

    /// GitHub #557: the companion is held to the main container before any
    /// of the tower is read, each refusal naming its file: none beside it,
    /// one pinned to another main container, one whose merger writes another
    /// width than the model's; the one packed for it opens, at its width.
    #[test]
    fn a_companion_is_held_to_its_main_container_and_the_models_width() {
        let tower = vision::fixture_geometry();
        let alone = fixture::build("vision-companion-missing").expect("the main fixture");
        let main = Reader::open(&alone.path).expect("open the main container");
        let err = Companion::open(&alone.path, &main, tower.out_hidden).err().expect("no companion");
        let path = companion_in(alone.path.parent().unwrap());
        assert_eq!(err, CompanionRefused::Missing { family: ModelFamily::FlashNext, path: path.clone() });
        let text = err.to_string();
        assert!(text.contains(&path.display().to_string()) && text.contains("--vision-enabled false"), "{text}");

        let paired = fixture::build("vision-companion-paired").expect("the main fixture");
        let beside = paired.with_vision_companion().expect("its vision companion");
        assert_eq!(beside, companion_in(paired.path.parent().unwrap()));
        let main = Reader::open(&paired.path).expect("open the main container");
        let companion = Companion::open(&paired.path, &main, tower.out_hidden).expect("its own companion");
        assert_eq!((companion.path(), companion.width().hidden()), (beside.as_path(), tower.out_hidden));

        let err = Companion::open(&paired.path, &main, 2560).err().expect("another width").to_string();
        assert!(err.contains("vision/merger/fc2") && err.contains("2560") && err.contains(&tower.out_hidden.to_string()), "{err}");
        // Pinned to another main container: the pin names the field.
        let sidecar = sidecar_path(&beside);
        let mut pinned: serde_json::Value = serde_json::from_slice(&std::fs::read(&sidecar).expect("the sidecar")).expect("json");
        pinned["pair"]["main"]["weights_id"] = serde_json::json!("another");
        std::fs::write(&sidecar, pinned.to_string()).expect("pin it elsewhere");
        let err = Companion::open(&paired.path, &main, tower.out_hidden).err().expect("pinned elsewhere").to_string();
        assert!(err.contains("pair.main.weights_id is another") && err.contains(VISION_ARTIFACT_FILE_NAME), "{err}");
        // A model with no tower has no companion to open.
        let vision = Reader::open(&beside).expect("a container of no text model");
        let err = Companion::open(&paired.path, &vision, tower.out_hidden).err().expect("no text model").to_string();
        assert!(err.contains("qwen3.8-flash-next-vision has no vision companion"), "{err}");
    }

    /// GitHub #827: Qwen4-35B-A3B's companion is its own, under its own name,
    /// its merger 2,048 wide, and a missing one is refused naming the model
    /// and its `.ignis` file's part, where Flash-Next's names the download.
    #[test]
    fn qwen4_35b_a3b_opens_the_companion_of_its_own_name() {
        let own = vision::Companion::of(ModelFamily::Qwen4_35bA3b.model_id()).expect("it has a tower");
        assert_eq!((own.tower().out_hidden, own.file_name), (2048, QWEN4_35B_A3B_VISION_ARTIFACT_FILE_NAME));
        let refused = CompanionRefused::Missing { family: ModelFamily::Qwen4_35bA3b, path: own.file_name.into() };
        let text = refused.to_string();
        assert!(text.contains("Qwen4-35B-A3B's vision companion") && text.contains("its `vision` part"), "{text}");
        assert!(!text.contains("model download"), "no catalog entry downloads its tower alone: {text}");
        let flash_next = CompanionRefused::Missing { family: ModelFamily::FlashNext, path: VISION_ARTIFACT_FILE_NAME.into() };
        assert!(flash_next.to_string().contains("`ignis-server model download qwen3.8-flash-next` fetches it"), "{flash_next}");
    }

    /// GitHub #556: a companion of the grouped encoding first shipped,
    /// pinned to this main container, is refused when it opens, naming its
    /// file and both weights ids: a start or a switch refuses it before
    /// anything loads, not when the tower binds.
    #[test]
    fn a_companion_of_another_encoding_is_refused_when_it_opens() {
        let stale = fixture::build("vision-companion-stale").expect("the main fixture");
        let beside = stale
            .with_vision_companion_of(ignis_artifact::ArtifactIdentity {
                model_id: ignis_artifact::flash_next::VISION_MODEL_ID.into(),
                weights_id: "vision-w8q4q5q6-bf16-de4b8e4".into(),
            })
            .expect("a companion of the grouped encoding");
        let main = Reader::open(&stale.path).expect("open the main container");
        let err = Companion::open(&stale.path, &main, vision::fixture_geometry().out_hidden).err().expect("another encoding");
        assert!(matches!(err, CompanionRefused::Mismatched { ref path, .. } if *path == beside), "{err:?}");
        let text = err.to_string();
        assert!(text.contains("vision-w8q4q5q6-bf16-de4b8e4") && text.contains("vision-w8-bf16-de4b8e4"), "{text}");
    }
}
