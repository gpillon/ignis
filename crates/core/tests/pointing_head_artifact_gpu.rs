//! The **pointing head** is keyed to the artifact (spec 13 acceptance 3,
//! GitHub #260): the served artifact's content hash must be in the
//! calibration table, and this test fails the day it is not.
//!
//! The head is a calibrated constant — L39.h10 was chosen on labelled scenes
//! by cross-validation on *this* artifact — so a new artifact that shipped
//! without a recalibration would have `/v1/decide` fall back to the chain
//! silently, or, worse, read a head chosen for a different model if the
//! table were keyed loosely. The table is keyed by the full hash; this test
//! is what notices the served artifact moving under it.
//!
//! Since spec 14 (GitHub #263) the table also carries the served artifact's
//! **head set**, keyed the same way, and this test holds it too: a load that
//! found its pointing head but not its set would quietly answer `point` with
//! spec 13's reading and refuse every head `box`.
//!
//! It touches no GPU — the hash is of the container's declared structure —
//! but it lives in the explicit GPU profile with the artifact it reads
//! (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1` a missing artifact
//! is a **skip**; under the profile it is a **hard failure**.

use std::path::PathBuf;

use ignis_artifact::Reader;
use ignis_artifact::machine_path;
use ignis_core::gpu_profile;
use ignis_core::pointing::{PointingHead, calibrated_artifacts, calibrated_head, calibration};
use ignis_core::ArtifactHash;

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }

#[test]
#[ignore = "needs the served artifact on disk; run via scripts/gpu-profile.ps1 (ADR 0006)"]
fn the_served_artifact_has_a_calibrated_pointing_head() {
    if !artifact().exists() {
        gpu_profile::skip_or_fail(&format!("artifact not found at {}", artifact().display()));
        return;
    }
    let reader = Reader::open(&artifact()).expect("the served artifact opens");
    let hash = ArtifactHash::from_bytes(reader.content_hash());
    let known: Vec<String> = calibrated_artifacts().map(|h| hex(h.as_bytes())).collect();
    let head = calibrated_head(hash).unwrap_or_else(|| {
        panic!(
            "the served artifact {artifact} (content hash {}) has no calibrated pointing head, \
             so `/v1/decide` would answer every `point` with the digit chain. The table knows \
             {known:?}. Recalibrate before shipping this artifact: the procedure is \
             tools/pointing-scenes/README.md and the spec GitHub #260 links, \
             § Further Notes (run \
             crates/server/tests/attention_head_point_gpu.rs over the labelled scene sets with \
             every GQA layer armed, choose the head by cross-validation on the region rule's \
             inside rate, add the hash to crates/core/src/pointing.rs, re-run spec 13's \
             acceptance).",
            hex(hash.as_bytes()), artifact = artifact().display()
        )
    });
    assert_eq!(
        head,
        PointingHead {
            gqa_ordinal: 9,
            query_head: 10
        },
        "the served artifact's head is the one the findings chose, L39.h10"
    );
    let set = calibration(hash).and_then(|calibration| calibration.set).unwrap_or_else(|| {
        panic!(
            "the served artifact {artifact} (content hash {}) has a pointing head but no head set, \
             so `/v1/decide` would answer `point` off the pointing head alone and refuse every \
             head `box`. Recalibrate the set: tools/pointing-scenes/README.md, \"Recalibrating the \
             head set\" (rectangles.py distractor and blank sets, the attention-head harness with \
             every GQA layer armed, `ensemble_score.py select`, the set and its fallback cells into \
             crates/core/src/pointing.rs beside the head, and spec 14's acceptance re-run).",
            hex(hash.as_bytes()), artifact = artifact().display()
        )
    });
    assert_eq!(set.heads.len(), 96, "the served set is the 96 heads spec 14 records");
}

/// GitHub #275 (spec 18 acceptance 5): the `locate` vote is keyed the same
/// way, and a served artifact without one would have `/v1/decide` refuse
/// every `locate` — or, keyed loosely, vote with heads chosen for another
/// model.
#[test]
#[ignore = "needs the served artifact on disk; run via scripts/gpu-profile.ps1 (ADR 0006)"]
fn the_served_artifact_has_a_calibrated_locate_vote() {
    if !artifact().exists() {
        gpu_profile::skip_or_fail(&format!("artifact not found at {}", artifact().display()));
        return;
    }
    let reader = Reader::open(&artifact()).expect("the served artifact opens");
    let hash = ArtifactHash::from_bytes(reader.content_hash());
    let known: Vec<String> = ignis_core::locate::calibrated_artifacts().map(|h| hex(h.as_bytes())).collect();
    let vote = ignis_core::locate::calibration(hash).unwrap_or_else(|| {
        panic!(
            "the served artifact {artifact} (content hash {}) has no calibrated `locate` vote, so \
             `/v1/decide` refuses every `locate`. The table knows {known:?}. Recalibrate before \
             shipping this artifact: tools/locate-sets/README.md, \"Recalibrating for a new \
             artifact\" (fresh development sets, crates/server/tests/attention_head_locate_gpu.rs \
             over them, spec 19 phase 0's procedure in score.py, the heads and LOCATE_MAX_KEYS into \
             crates/core/src/locate.rs, and spec 18's acceptance re-run on a fresh set).",
            hex(hash.as_bytes()), artifact = artifact().display()
        )
    });
    assert_eq!(vote.heads.len(), 32, "the served vote is the 32 heads spec 19 registered");
    assert_eq!(vote.max_keys, 4_554, "and set D's length ceiling");
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
