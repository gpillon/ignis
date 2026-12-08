//! The expert format (GitHub #846) where the kernel leaf meets it: the tag a
//! slot-table entry carries for its record (`struct ignis_moe_slot`'s `k2`,
//! `kernel/include/ignis_moe.h`), and the expert kernel entries a slot table
//! runs on, chosen on the host by its records' format.
//!
//! A file declares one expert format for its routed experts, and the MTP
//! head's table its own; each table runs on the entries of its format, with
//! a record's K (a trellis table's) read per slot on the device as before. A
//! table of two formats is refused here, by name, before any launch: never
//! handed to a kernel that would trap on its tags.

use ignis_artifact::flash_next::{ExpertFormat, TrellisK};

use crate::residency::ClassSet;

/// The tag of an NVFP4 record's slot (`IGNIS_MOE_SLOT_NVFP4`): outside every
/// trellis `2 K`, so a trellis kernel never reads such a record as its own.
/// The tag the converter's work tree gives such a record
/// ([`nvfp4::TAG`](ignis_artifact::flash_next::nvfp4::TAG)), its one value.
pub const NVFP4_SLOT_TAG: u8 = ignis_artifact::flash_next::nvfp4::TAG;

/// The tag a slot holding a record of `format` carries: `2 K` for trellis
/// (4, 5, 6, 8), [`NVFP4_SLOT_TAG`] for NVFP4.
pub fn slot_tag(format: ExpertFormat) -> u8 {
    match format {
        ExpertFormat::Trellis(k) => k.k2(),
        ExpertFormat::Nvfp4 => NVFP4_SLOT_TAG,
    }
}

/// The format a slot's `tag` names, `None` for a tag no format has.
pub fn format_of_tag(tag: u8) -> Option<ExpertFormat> {
    if tag == NVFP4_SLOT_TAG {
        return Some(ExpertFormat::Nvfp4);
    }
    TrellisK::from_k2(tag).ok().map(ExpertFormat::Trellis)
}

/// The expert kernel entries a slot table runs on (`IGNIS_MOE_FORMAT_*`,
/// `ignis_model_load_options`' `expert_format` and `mtp_expert_format`):
/// trellis, at every K, on `ignis_moe_experts_decode` and `_prefill`; NVFP4
/// on `ignis_moe_nvfp4_experts_decode_mma` (GitHub #849) and
/// `ignis_moe_nvfp4_experts_prefill_mma` (GitHub #848), held to #847's
/// reference kernels, which the leaf compiles for Qwen4-35B-A3B's routed
/// experts on Blackwell and refuses at load anywhere else, by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertKernels {
    Trellis,
    Nvfp4,
}

impl ExpertKernels {
    /// The entries a table of `formats` (every record's) runs on: one
    /// format's, refused by name for a table of two formats or one with no
    /// record. `table` names it in the refusal.
    pub fn of_table(table: &str, formats: impl IntoIterator<Item = ExpertFormat>) -> Result<Self, String> {
        let mut formats = formats.into_iter().map(ClassSet::of);
        let first = formats.next().ok_or_else(|| format!("{table} have no record"))?;
        if let Some(other) = formats.find(|&set| set != first) {
            return Err(format!(
                "{table} are in two expert formats, {} and {}: a slot table runs on one format's kernels",
                first.as_str(),
                other.as_str()
            ));
        }
        Ok(match first {
            ClassSet::Trellis => ExpertKernels::Trellis,
            ClassSet::Nvfp4 => ExpertKernels::Nvfp4,
        })
    }

    /// The code the leaf takes (`IGNIS_MOE_FORMAT_*`).
    pub fn abi_code(self) -> u32 {
        match self {
            ExpertKernels::Trellis => 0,
            ExpertKernels::Nvfp4 => 1,
        }
    }
}
