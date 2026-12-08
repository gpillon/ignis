//! Qwen4-35B-A3B's NVFP4 experts at load (GitHub #847, spec #842): every
//! expert in VRAM (ADR 0054), or no load. A residency whose expert cache
//! holds fewer than all of them is refused by the bytes it misses, before
//! any expert is read; a trellis one goes on to its offloaded plan as before.

use ignis_artifact::flash_next::{nvfp4, ExpertFormat, FlashNextGeometry, Projection as ArtifactProjection, TrellisK};
use ignis_core::residency::{offloaded_nvfp4_refusal, ExpertCatalog, KClass};

/// Qwen4-35B-A3B's 40 layers of 256 experts in `format`, each class's
/// record `gate_up` and `down` bytes.
fn qwen4_catalog(format: ExpertFormat, gate_up: u64, down: u64) -> ExpertCatalog {
    let mut slot_bytes = [16; KClass::COUNT];
    slot_bytes[KClass::of(ignis_core::residency::Projection::GateUp, format).index()] = gate_up;
    slot_bytes[KClass::of(ignis_core::residency::Projection::Down, format).index()] = down;
    ExpertCatalog::with_formats(40, 256, vec![(format, format); 40 * 256], slot_bytes).expect("one format's catalog")
}

/// An NVFP4 record is its codes, its swizzled block scales and its two FP32
/// words, rounded up to 256 bytes: gate/up's 1,048,576 + 131,072 + 8 and
/// down's 524,288 + 65,536 + 8 bytes; 10,240 experts of both are
/// 18,124,636,160 bytes, all of which the cache must hold.
#[test]
fn an_nvfp4_load_holds_every_expert_or_is_refused_by_the_bytes_it_misses() {
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let gate_up = nvfp4::record_bytes(&geometry, ArtifactProjection::GateUp).unwrap();
    let down = nvfp4::record_bytes(&geometry, ArtifactProjection::Down).unwrap();
    assert_eq!((gate_up, down), (1_179_904, 590_080));
    let catalog = qwen4_catalog(ExpertFormat::Nvfp4, gate_up, down);
    assert_eq!(catalog.total_bytes(), 18_124_636_160);

    assert_eq!(offloaded_nvfp4_refusal(&catalog, 18_124_636_160), Ok(()), "a cache of every expert");
    assert_eq!(offloaded_nvfp4_refusal(&catalog, 20 << 30), Ok(()), "a cache above them");
    let err = offloaded_nvfp4_refusal(&catalog, 14 << 30).expect_err("14 GiB holds fewer");
    assert!(err.contains("NVFP4") && err.contains("is 3092250624 bytes short of their 18124636160"), "{err}");
    let err = offloaded_nvfp4_refusal(&catalog, 18_124_636_159).expect_err("one byte short");
    assert!(err.contains("is 1 bytes short"), "{err}");
}

/// A trellis catalog's cache below its experts is the offloaded load, as
/// before: nothing to refuse.
#[test]
fn a_trellis_load_below_its_experts_is_not_refused() {
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let k3 = |projection| ignis_artifact::flash_next::record_bytes(&geometry, projection, TrellisK::K3);
    let catalog =
        qwen4_catalog(ExpertFormat::Trellis(TrellisK::K3), k3(ArtifactProjection::GateUp), k3(ArtifactProjection::Down));
    assert!(catalog.total_bytes() > 8 << 30);
    assert_eq!(offloaded_nvfp4_refusal(&catalog, 8 << 30), Ok(()));
}
