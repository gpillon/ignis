//! Qwen4-35B-A3B's DFlash2 drafter on the device (GitHub #813): its part or
//! its container, held to the main container and bound
//! ([`ignis_artifact::flash_next::dflash2::open`]) before a byte of a weight
//! is read, then every tensor placed in one device arena. A load that does
//! not draft with it never calls this, so it needs neither the file nor the
//! memory.
//!
//! What a load prints of it is [`ignis_artifact::flash_next::dflash2::Opened::describe`]:
//! the layers it reads and the bytes it takes.
//!
//! GitHub #814: what the leaf is handed of it ([`Dflash2Load`]): its
//! descriptors, its file's geometry ([`Dflash2Geometry::of_file`]) and the
//! program layer whose attention input fills each feature tap -- the layers
//! its model names ([`ignis_artifact::flash_next::dflash2::Companion::tapped_layers`],
//! the one place that decides them), which Flash-Next's program reads as it
//! is told. GitHub #816: its window is a state section of the pool, carried by
//! every move of a sequence.

use std::ffi::{c_void, CString};
use std::path::Path;

use ignis_artifact::flash_next::dflash2::{self, Opened};
use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::{materialize, CudaDevice, MaterializedArtifact, Reader, TensorView};

use crate::dflash2_geometry::Dflash2Geometry;
use crate::model_load::{dflash2_bound_tensors, ffi};

/// What a Flash-Next load hands the leaf of its DFlash2 drafter: the leaf's
/// geometry of it, the program layers its taps read, and its descriptors
/// (`ignis_bound_tensor`s, with the names they point into), placed or, for
/// a plan, not.
pub struct Dflash2Load {
    geometry: Dflash2Geometry,
    attention_inputs: Vec<u32>,
    _names: Vec<CString>,
    tensors: Vec<ffi::IgnisBoundTensor>,
}

impl Dflash2Load {
    /// The load of `opened`, its tensors at the addresses `placement` gives
    /// (bytes, data, scale plane).
    fn of(
        opened: &Opened,
        placement: impl Fn(ignis_artifact::ObjectHandle) -> Result<(u64, *const c_void, *const c_void), String>,
    ) -> Result<Self, String> {
        let geometry = Dflash2Geometry::of_file(&opened.geometry)?;
        geometry.check_window()?;
        let attention_inputs = opened
            .companion
            .tapped_layers(&opened.geometry)
            .into_iter()
            .map(|layer| u32::try_from(layer).map_err(|_| format!("the DFlash2 drafter reads layer {layer}")))
            .collect::<Result<Vec<u32>, String>>()?;
        let (names, tensors) =
            dflash2_bound_tensors(&opened.reader, &opened.geometry.entries(), &opened.plan.handles, placement)?;
        Ok(Self { geometry, attention_inputs, _names: names, tensors })
    }

    /// The load of `opened` for a plan (GitHub #210): its descriptors placed
    /// nowhere yet, which is all a plan reads.
    pub fn planned(opened: &Opened) -> Result<Self, String> {
        Self::of(opened, |handle| {
            opened
                .plan
                .plan
                .device_objects
                .iter()
                .find(|placed| placed.handle == handle)
                .map(|placed| (placed.bytes, std::ptr::null(), std::ptr::null()))
                .ok_or_else(|| "a DFlash2 tensor is not a device object of its plan".to_string())
        })
    }

    /// The leaf's geometry of the drafter, from its file.
    pub fn geometry(&self) -> &Dflash2Geometry {
        &self.geometry
    }

    /// The program layer whose attention input fills each feature tap, in
    /// the drafter's tap order.
    pub fn attention_inputs(&self) -> &[u32] {
        &self.attention_inputs
    }

    pub(crate) fn bound_tensors(&self) -> &[ffi::IgnisBoundTensor] {
        &self.tensors
    }

    /// Test-only: this load with other attention inputs, which the leaf must
    /// refuse by name when they are not the model's layers.
    #[doc(hidden)]
    pub fn with_attention_inputs(mut self, inputs: Vec<u32>) -> Self {
        self.attention_inputs = inputs;
        self
    }
}

/// The drafter, bound and on the device.
pub struct Dflash2Drafter {
    load: Dflash2Load,
    opened: Opened,
    artifact: MaterializedArtifact,
    device: CudaDevice,
}

impl Dflash2Drafter {
    /// The drafter of the main container at `artifact`, opened as `main` at
    /// `target`: refused by name, before anything is placed, when it is
    /// missing, incomplete or another model's.
    pub fn load(artifact: &Path, main: &Reader, target: &FlashNextGeometry) -> Result<Self, String> {
        let opened = dflash2::open(artifact, main, target).map_err(|e| e.to_string())?;
        let mut device = CudaDevice::create(0).map_err(|e| format!("CUDA device: {e}"))?;
        let artifact = materialize(&opened.reader, &opened.plan.plan, &mut device, None)
            .map_err(|e| format!("materialize the DFlash2 drafter: {e}"))?;
        let load = Dflash2Load::of(&opened, |handle| {
            let view = artifact.device_view(handle).map_err(|e| e.to_string())?;
            let scales = view.scale_plane().map_or(std::ptr::null(), |p| p as *const c_void);
            Ok((view.bytes, view.base as *const c_void, scales))
        })?;
        // hotpath-lint-allow: one line per model load.
        tracing::info!(
            name: "ignis.runtime.dflash2",
            device_bytes = opened.device_bytes(),
            file_hash = %crate::identity::ArtifactHash::from_bytes(opened.reader.content_hash()),
            "{}",
            opened.describe()
        );
        Ok(Self { load, opened, artifact, device })
    }

    /// What was opened: its geometry, its plan, what it reads.
    pub fn opened(&self) -> &Opened {
        &self.opened
    }

    /// GitHub #870: the content hash of the drafter's file, which the file's
    /// index records: reading it costs nothing at load (hashing the file's
    /// ~224 MB would take its read). It is the drafter's identity beside the
    /// window it is bound with.
    pub fn content_hash(&self) -> [u8; 32] {
        self.opened.reader.content_hash()
    }

    /// What a load hands the leaf of it, placed on the device.
    pub fn leaf(&self) -> &Dflash2Load {
        &self.load
    }

    /// The bytes its weights take on the device.
    pub fn device_bytes(&self) -> u64 {
        self.opened.device_bytes()
    }

    /// Where the tensor `name` is on the device.
    pub fn view(&self, name: &str) -> Result<&TensorView, String> {
        let handle = self.opened.plan.handles.get(name).ok_or_else(|| format!("the DFlash2 drafter has no {name}"))?;
        self.artifact.device_view(*handle).map_err(|e| e.to_string())
    }
}

impl Drop for Dflash2Drafter {
    fn drop(&mut self) {
        let _ = self.artifact.release_arena(&mut self.device);
    }
}
