//! Qwen4-35B-A3B's DFlash2 drafter on the device (GitHub #813): its part or
//! its container, held to the main container and bound
//! ([`ignis_artifact::flash_next::dflash2::open`]) before a byte of a weight
//! is read, then every tensor placed in one device arena. A load that does
//! not draft with it never calls this, so it needs neither the file nor the
//! memory.
//!
//! What a load prints of it is [`ignis_artifact::flash_next::dflash2::Opened::describe`]:
//! the layers it reads and the bytes it takes. The drafter's forward and its
//! window come with the tickets after this one (#814, #816).

use std::path::Path;

use ignis_artifact::flash_next::dflash2::{self, Opened};
use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::{materialize, CudaDevice, MaterializedArtifact, Reader, TensorView};

/// The drafter, bound and on the device.
pub struct Dflash2Drafter {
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
        // hotpath-lint-allow: one line per model load.
        tracing::info!(name: "ignis.runtime.dflash2", device_bytes = opened.device_bytes(), "{}", opened.describe());
        Ok(Self { opened, artifact, device })
    }

    /// What was opened: its geometry, its plan, what it reads.
    pub fn opened(&self) -> &Opened {
        &self.opened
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
