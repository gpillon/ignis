//! The MTP head on the device (spec flash-next/07 phase D, GitHub #307):
//! the companion container opened beside the main one, held to it and bound
//! ([`ignis_artifact::flash_next::mtp::open`]), and every object placed on
//! the device -- its 29 tensors, which the load hands the leaf as `mtp.*`
//! descriptors beside the trunk's, and its expert projections, which are
//! resident for the life of the load (outside the trunk's expert cache) and
//! reach the leaf as one slot table.

use std::ffi::{c_void, CString};
use std::path::Path;

use ignis_artifact::flash_next::{mtp, FlashNextGeometry};
use ignis_artifact::{materialize, CudaDevice, MaterializedArtifact, Reader};

use crate::expert_format::slot_tag;
use crate::model_load::{ffi, mtp_bound_tensors};

/// The head's companion, bound and on the device. The model that loads it
/// must be dropped first: its descriptors and slots point into this arena.
pub struct MtpHead {
    _names: Vec<CString>,
    tensors: Vec<ffi::IgnisBoundTensor>,
    slots: Vec<ffi::IgnisMoeSlot>,
    plan: mtp::MtpPlan,
    artifact: MaterializedArtifact,
    device: CudaDevice,
}

impl MtpHead {
    /// The companion beside the main container at `artifact`, opened as `main`.
    pub fn load(artifact: &Path, main: &Reader, geometry: &FlashNextGeometry) -> Result<Self, String> {
        let (reader, plan) = mtp::open(artifact, main, geometry).map_err(|e| e.to_string())?;
        let mut device = CudaDevice::create(0).map_err(|e| format!("CUDA device: {e}"))?;
        let artifact =
            materialize(&reader, &plan.plan, &mut device, None).map_err(|e| format!("materialize the MTP head: {e}"))?;
        let placement = |handle| {
            let view = artifact.device_view(handle).map_err(|e| e.to_string())?;
            Ok((view.bytes, view.base as *const c_void))
        };
        let (names, tensors) = mtp_bound_tensors(&plan, geometry, placement)?;
        let slots = plan
            .experts
            .iter()
            .map(|expert| {
                let view = artifact.device_view(expert.handle).map_err(|e| e.to_string())?;
                Ok(ffi::IgnisMoeSlot { record: view.base as *const c_void, k2: u32::from(slot_tag(expert.format)), reserved: 0 })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { _names: names, tensors, slots, plan, artifact, device })
    }

    pub(crate) fn bound_tensors(&self) -> &[ffi::IgnisBoundTensor] {
        &self.tensors
    }

    pub(crate) fn slots(&self) -> &[ffi::IgnisMoeSlot] {
        &self.slots
    }

    /// The bind the head was placed by (a plan's descriptors read it).
    pub fn plan(&self) -> &mtp::MtpPlan {
        &self.plan
    }
}

impl Drop for MtpHead {
    fn drop(&mut self) {
        let _ = self.artifact.release_arena(&mut self.device);
    }
}
