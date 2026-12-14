//! The MTP head's companion container (spec flash-next/07, flash-next-layout.md §13):
//! its pair pin against the main container, and its bind.
//!
//! A load with the head opens the companion beside the main container and,
//! before reading any byte of the head, holds the companion's sidecar
//! `pair.main` to the opened main container: `model_id`, `weights_id` and
//! `content_hash` ([`Reader::content_hash`], lowercase hex), each mismatch
//! refused by name. Then every object of the head is bound with its exact
//! format and shape -- the 29 tensors of [`mtp_entries`] and two projections
//! for each expert -- all on the device: the head's experts are resident for
//! the life of the load, outside the trunk's expert cache.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::{fail, mtp_entries, mtp_expert_name, ExpertFormat, FlashNextGeometry, Projection, ShapeRule, TrellisK};
use crate::binder::{Binder, MaterializationPlan, ObjectHandle};
use crate::packer::{
    mtp_identity, qwen4_35b_a3b_mtp_identity, sidecar_path, MTP_ARTIFACT_FILE_NAME, QWEN4_35B_A3B_MTP_ARTIFACT_FILE_NAME,
};
use crate::{ArtifactIdentity, Reader, Result, StorageLayout};

/// The part of a `.ignis` model that holds its head.
const PART: &str = "mtp";

/// A model's MTP companion (flash-next-layout.md §13.2): its identity, never
/// the main container's, so neither binds as the other, and its file beside
/// the main one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Companion {
    /// The `model_id` of the main container it belongs to.
    pub main: &'static str,
    pub identity: ArtifactIdentity,
    pub file_name: &'static str,
}

impl Companion {
    /// The companion of the main container whose `model_id` is `main`; a model
    /// with none is refused by name.
    pub fn of(main: &str) -> Result<Self> {
        let (main, identity, file_name) = match main {
            super::MODEL_ID => (super::MODEL_ID, mtp_identity(), MTP_ARTIFACT_FILE_NAME),
            super::QWEN4_35B_A3B_MODEL_ID => {
                (super::QWEN4_35B_A3B_MODEL_ID, qwen4_35b_a3b_mtp_identity(), QWEN4_35B_A3B_MTP_ARTIFACT_FILE_NAME)
            }
            _ => return Err(fail(format!("{main} has no MTP companion"))),
        };
        Ok(Self { main, identity, file_name })
    }
}

/// One expert projection of the head: where it is, and its expert format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpExpert {
    pub handle: ObjectHandle,
    pub format: ExpertFormat,
}

/// What [`bind`] placed: every object on the device, the 29 tensors by name,
/// and the experts in slot order (`expert * 2 + projection`, gate/up first).
pub struct MtpPlan {
    pub plan: MaterializationPlan,
    pub handles: BTreeMap<String, ObjectHandle>,
    pub experts: Vec<MtpExpert>,
}

/// The companion's sidecar `pair.main` against the main container `main`:
/// `Ok` when its `model_id`, `weights_id` and `content_hash` are the main
/// container's, else the first field that differs, both values named.
pub fn check_pair(sidecar: &serde_json::Value, main: &Reader) -> Result<()> {
    super::check_companion_pair(sidecar, main, "MTP")
}

/// Where the companion of the main container at `artifact`, opened as `main`,
/// is kept: beside it, under the model's own name for it. A `.ignis` model's
/// head is a part of its own file.
pub fn companion_path(artifact: &Path, main: &Reader) -> Result<PathBuf> {
    super::companion_path(artifact, main, |model| Ok(Companion::of(model)?.file_name))
}

/// The companion beside the main container at `artifact`, opened as `main`:
/// held to that container before any byte of the head is read
/// ([`check_pair`]), and bound ([`bind`]). A `.ignis` model's head is the part
/// [`PART`], whose file `Reader::open` held to the model's.
pub fn open(artifact: &Path, main: &Reader, geometry: &FlashNextGeometry) -> Result<(Reader, MtpPlan)> {
    if main.model().is_some() {
        let reader = main.part(PART)?;
        let plan = bind(&reader, &Companion::of(&main.identity().model_id)?, geometry)
            .map_err(|e| fail(format!("bind the MTP head: {e}")))?;
        return Ok((reader, plan));
    }
    let path = companion_path(artifact, main)?;
    let sidecar = sidecar_path(&path);
    let text = std::fs::read(&sidecar).map_err(|e| fail(format!("the MTP head: read {}: {e}", sidecar.display())))?;
    let sidecar: serde_json::Value =
        serde_json::from_slice(&text).map_err(|e| fail(format!("the MTP head: {}: {e}", sidecar.display())))?;
    check_pair(&sidecar, main)?;
    let reader = Reader::open(&path).map_err(|e| fail(format!("the MTP head: open {}: {e}", path.display())))?;
    let plan = bind(&reader, &Companion::of(&main.identity().model_id)?, geometry)
        .map_err(|e| fail(format!("bind the MTP head: {e}")))?;
    Ok((reader, plan))
}

/// Bind the companion `own`: its identity, then every head object required
/// with its exact format, layout and shape, all placed on the device, and any
/// object the inventory does not name refused (ADR 0002).
pub fn bind(reader: &Reader, own: &Companion, geometry: &FlashNextGeometry) -> Result<MtpPlan> {
    if reader.identity().model_id != own.identity.model_id {
        return Err(fail(format!(
            "artifact model_id {} is not {}'s MTP companion ({})",
            reader.identity().model_id,
            own.main,
            own.identity.model_id
        )));
    }
    let mut binder = Binder::new(reader);
    let mut handles = BTreeMap::new();
    for entry in mtp_entries(geometry) {
        let ShapeRule::Exact(shape) = &entry.shape else {
            return Err(fail(format!("{}: the head's tensors have exact shapes", entry.name)));
        };
        let handle = binder.require_tensor(&entry.name, entry.format, entry.layout, shape)?;
        binder.materialize_on_device(handle)?;
        handles.insert(entry.name.clone(), handle);
    }
    let mut experts = Vec::with_capacity(geometry.experts as usize * 2);
    for expert in 0..geometry.experts {
        for projection in Projection::ALL {
            let (handle, format) = binder.require_tensor_of(
                &mtp_expert_name(expert, projection),
                &TrellisK::ALL.map(TrellisK::format),
                StorageLayout::TrellisTile16V1,
                &geometry.projection_shape(projection),
            )?;
            binder.materialize_on_device(handle)?;
            let format = ExpertFormat::Trellis(TrellisK::from_format(format).expect("a trellis format"));
            experts.push(MtpExpert { handle, format });
        }
    }
    Ok(MtpPlan { plan: binder.finish()?, handles, experts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packer::{pack, PackOutcome};

    /// A fixture companion packed beside its main container: the pin holds
    /// against that container and names the field that differs against any
    /// other; the bind places all 29 tensors and every expert projection,
    /// and refuses the main container as a companion.
    #[test]
    fn a_companion_binds_every_head_object_and_pins_its_main_container() {
        let main = super::super::fixture::build("mtp-bind").expect("the main fixture");
        main.tree.write_mtp(&main.path).expect("the head's work tree");
        let outcome = pack(&main.tree.mtp_pack_options(main.path.clone()), &mut |_| {}).expect("pack the head");
        assert!(matches!(outcome, PackOutcome::Finished { .. }), "{outcome:?}");
        let companion_path = main.tree.mtp_artifact_path();
        let companion = Reader::open(&companion_path).expect("open the companion");
        let main_reader = Reader::open(&main.path).expect("open the main container");
        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(sidecar_path(&companion_path)).expect("the sidecar")).expect("json");

        check_pair(&sidecar, &main_reader).expect("the companion is pinned to its own main container");
        for (field, value) in [("model_id", "another"), ("weights_id", "another"), ("content_hash", "00")] {
            let mut other = sidecar.clone();
            other["pair"]["main"][field] = serde_json::json!(value);
            let err = check_pair(&other, &main_reader).expect_err("another main container").to_string();
            assert!(err.contains(&format!("pair.main.{field} is {value}")), "{err}");
        }
        let err = check_pair(&serde_json::json!({}), &main_reader).expect_err("no pair").to_string();
        assert!(err.contains("no pair.main"), "{err}");

        let g = &main.tree.geometry;
        let own = Companion::of(&main_reader.identity().model_id).expect("Flash-Next has a head");
        let plan = bind(&companion, &own, g).expect("bind the companion");
        assert_eq!(plan.handles.len(), mtp_entries(g).len());
        assert_eq!(plan.experts.len(), g.experts as usize * 2);
        assert_eq!(plan.plan.device_objects.len(), plan.handles.len() + plan.experts.len(), "everything on the device");
        let err = bind(&main_reader, &own, g).err().expect("the main container is no companion").to_string();
        assert!(err.contains("not qwen3.8-flash-next's MTP companion"), "{err}");
    }

    /// GitHub #972: Qwen4-35B-A3B's head is the one of `c93e56b8`, and a load
    /// holds a head to its `model_id` alone, so a head of other weights, as a
    /// file packed before holds, binds as its own.
    #[test]
    fn a_head_of_other_weights_binds_by_its_model_id() {
        let qwen4 = Companion::of(super::super::QWEN4_35B_A3B_MODEL_ID).expect("Qwen4-35B-A3B has a head");
        assert_eq!(qwen4.identity.model_id, "qwen4-35b-a3b-mtp");
        assert_eq!(qwen4.identity.weights_id, "mtp-trellis-3p0-fp8rows-c93e56b");

        let main = super::super::fixture::build("mtp-earlier").expect("the main fixture");
        main.tree.write_mtp(&main.path).expect("the head's work tree");
        let mut options = main.tree.mtp_pack_options(main.path.clone());
        options.identity.weights_id = "mtp-earlier-weights".into();
        let outcome = pack(&options, &mut |_| {}).expect("pack the head");
        assert!(matches!(outcome, PackOutcome::Finished { .. }), "{outcome:?}");
        let companion = Reader::open(&main.tree.mtp_artifact_path()).expect("open the companion");
        let own = Companion::of(&Reader::open(&main.path).expect("open the main container").identity().model_id).expect("a head");
        assert_ne!(companion.identity().weights_id, own.identity.weights_id);
        bind(&companion, &own, &main.tree.geometry).expect("a head of other weights binds");
    }
}
