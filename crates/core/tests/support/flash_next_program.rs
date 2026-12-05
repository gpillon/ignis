//! Which model the GPU tests of Flash-Next's program run on (GitHub #806,
//! #827), shared by `ignis-core`'s and `ignis-server`'s: the model a
//! directory's main container is.

use std::path::Path;

use ignis_core::compute::ModelFamily;

/// The family of the model whose main container is `artifact`
/// (`ignis_core::flash_next::artifact_in`): Qwen4-35B-A3B where it is that
/// model's file, else Flash-Next.
pub fn family_of(artifact: &Path) -> ModelFamily {
    if artifact.ends_with(ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME) {
        ModelFamily::Qwen4_35bA3b
    } else {
        ModelFamily::FlashNext
    }
}
