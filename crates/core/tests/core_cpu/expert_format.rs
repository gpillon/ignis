//! The expert format through the residency, the slot table and the kernel
//! entries (GitHub #846): a load's classes are keyed by projection and
//! format, trellis with its K inside and NVFP4 beside it; a slot carries its
//! format's tag; a table runs on its format's kernel entries (NVFP4's since
//! GitHub #847); and a table of two formats is refused by name before any
//! launch, never trapped in a kernel.

use ignis_artifact::flash_next::{ExpertFormat, TrellisK};
use ignis_core::residency::{
    plan_expert_cache, ClassSet, ExpertCachePlan, ExpertCacheRequest, ExpertCatalog, ExpertTraffic, KBits, KClass, Projection,
    ProjectionId,
};

fn gate_up(layer: u16, expert: u16) -> ProjectionId {
    ProjectionId::new(layer, expert, Projection::GateUp)
}

fn down(layer: u16, expert: u16) -> ProjectionId {
    ProjectionId::new(layer, expert, Projection::Down)
}

/// Two layers of four NVFP4 experts: gate/up's records at its projection's
/// first slot, down's at its own, the other slots sized but unused.
fn nvfp4_catalog() -> ExpertCatalog {
    let mut slot_bytes = [16; KClass::COUNT];
    slot_bytes[0] = 1_179_648;
    slot_bytes[4] = 589_824;
    ExpertCatalog::with_formats(2, 4, vec![(ExpertFormat::Nvfp4, ExpertFormat::Nvfp4); 8], slot_bytes)
        .expect("an NVFP4 catalog")
}

#[test]
fn an_nvfp4_catalog_names_its_two_classes_by_projection_and_format() {
    let catalog = nvfp4_catalog();
    let names: Vec<_> = catalog.classes().iter().map(|c| c.as_str()).collect();
    assert_eq!(names, ["gate_up_nvfp4", "down_nvfp4"]);
    assert_eq!(catalog.class_set(), ClassSet::Nvfp4);
    assert_eq!(catalog.class_of(gate_up(1, 2)), KClass::of(Projection::GateUp, ExpertFormat::Nvfp4));
    assert_eq!(catalog.class_of(down(0, 3)).format, ExpertFormat::Nvfp4);
    assert_eq!(catalog.bytes(gate_up(1, 2)), 1_179_648);
    assert_eq!(catalog.bytes(down(0, 3)), 589_824);
    assert_eq!(catalog.total_bytes(), 8 * (1_179_648 + 589_824));
    assert_eq!(catalog.class_counts(), [8, 0, 0, 0, 8, 0, 0, 0]);
    assert_eq!(catalog.layer_bytes(1), 4 * (1_179_648 + 589_824));
}

#[test]
fn a_trellis_catalog_keeps_its_eight_classes_with_their_k_inside_the_format() {
    let ks = [KBits::K2, KBits::K2_5, KBits::K3, KBits::K4];
    let by_k: Vec<_> = (0..2).flat_map(|_| ks.iter().map(|&k| (k, KBits::K3))).collect();
    let by_format = by_k
        .iter()
        .map(|&(g, d)| (ExpertFormat::Trellis(g.trellis_k()), ExpertFormat::Trellis(d.trellis_k())))
        .collect();
    let slot_bytes = [200, 250, 300, 400, 100, 125, 150, 200];
    let catalog = ExpertCatalog::with_formats(2, 4, by_format, slot_bytes).expect("a trellis catalog");
    assert_eq!(catalog, ExpertCatalog::new(2, 4, by_k, slot_bytes).expect("the same, by K"));
    assert_eq!(catalog.class_set(), ClassSet::Trellis);
    let names: Vec<_> = catalog.classes().iter().map(|c| c.as_str()).collect();
    assert_eq!(
        names,
        ["gate_up_k2", "gate_up_k2_5", "gate_up_k3", "gate_up_k4", "down_k2", "down_k2_5", "down_k3", "down_k4"]
    );
    let class = catalog.class_of(gate_up(1, 2));
    assert_eq!(class.format, ExpertFormat::Trellis(TrellisK::K3));
    assert_eq!(class.k(), Some(KBits::K3));
    assert_eq!(class, KClass::new(Projection::GateUp, KBits::K3));
    assert_eq!(KClass::of(Projection::Down, ExpertFormat::Nvfp4).k(), None);
}

#[test]
fn a_catalog_of_two_expert_formats_is_refused_naming_both() {
    let mut map = vec![(ExpertFormat::Trellis(TrellisK::K3), ExpertFormat::Trellis(TrellisK::K3)); 8];
    map[5] = (ExpertFormat::Nvfp4, ExpertFormat::Nvfp4);
    let err = ExpertCatalog::with_formats(2, 4, map, [16; KClass::COUNT]).expect_err("two formats in one file");
    let text = err.to_string();
    assert!(text.contains("trellis") && text.contains("nvfp4"), "{text}");
}

// ---- the plan line --------------------------------------------------------------

/// The plan line a load prints, on `catalog`'s experts at a cache of half
/// their bytes.
fn plan_line(catalog: &ExpertCatalog) -> (ExpertCachePlan, String) {
    let experts = catalog.layers() as usize * catalog.experts() as usize;
    let traffic = ExpertTraffic::new(catalog, (0..experts as u64).map(|i| 1 + i % 3).collect()).expect("traffic");
    let plan = plan_expert_cache(&ExpertCacheRequest {
        budget_bytes: catalog.total_bytes() / 2,
        planned_bytes: 0,
        staging_ring_bytes: 0,
        table_bytes: 0,
        floor_bytes: 0,
        allow_below_floor: false,
        catalog,
        traffic: &traffic,
        min_slots: 1,
    })
    .expect("plan");
    let line = plan.to_string();
    (plan, line)
}

#[test]
fn the_plan_line_names_an_nvfp4_load_s_two_classes_and_a_trellis_load_s_eight() {
    let (plan, line) = plan_line(&nvfp4_catalog());
    assert_eq!(plan.classes, ClassSet::Nvfp4);
    let gate_up = plan.pools[0].slots;
    let down = plan.pools[4].slots;
    assert!(gate_up > 0 && down > 0, "{line}");
    assert!(line.contains(&format!("; slots gate_up_nvfp4 {gate_up} down_nvfp4 {down}), ")), "{line}");

    let k2 = vec![(KBits::K2, KBits::K2); 8];
    let trellis = ExpertCatalog::new(2, 4, k2, [200, 250, 300, 400, 100, 125, 150, 200]).expect("a trellis catalog");
    let (plan, line) = plan_line(&trellis);
    assert_eq!(plan.classes, ClassSet::Trellis);
    let (gate_up, down) = (plan.pools[0].slots, plan.pools[4].slots);
    assert!(
        line.contains(&format!(
            "; slots gate_up_k2 {gate_up} gate_up_k2_5 0 gate_up_k3 0 gate_up_k4 0 down_k2 {down} down_k2_5 0 down_k3 0 down_k4 0), "
        )),
        "{line}"
    );
}

// ---- the slot table's tag and the kernel entries ------------------------------

use ignis_core::expert_format::{format_of_tag, slot_tag, ExpertKernels, NVFP4_SLOT_TAG};

/// `kernel/include/ignis_moe.h`, where the leaf spells the tag and the codes.
fn moe_header() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernel/include/ignis_moe.h");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn a_slot_carries_its_trellis_k_as_2k_and_an_nvfp4_record_a_tag_no_k_has() {
    for (k, tag) in [(TrellisK::K2, 4), (TrellisK::K2p5, 5), (TrellisK::K3, 6), (TrellisK::K4, 8)] {
        assert_eq!(slot_tag(ExpertFormat::Trellis(k)), tag);
        assert_eq!(format_of_tag(tag), Some(ExpertFormat::Trellis(k)));
    }
    assert_eq!(slot_tag(ExpertFormat::Nvfp4), NVFP4_SLOT_TAG);
    assert_eq!(format_of_tag(NVFP4_SLOT_TAG), Some(ExpertFormat::Nvfp4));
    for tag in [0, 3, 7, 10, 12, 16] {
        assert_eq!(format_of_tag(tag), None, "{tag}");
    }
    let header = moe_header();
    assert!(header.contains(&format!("#define IGNIS_MOE_SLOT_NVFP4 {NVFP4_SLOT_TAG:#x}u")), "the leaf's tag");
    assert!(header.contains(&format!("#define IGNIS_MOE_FORMAT_TRELLIS {}u", ExpertKernels::Trellis.abi_code())));
    assert!(header.contains(&format!("#define IGNIS_MOE_FORMAT_NVFP4 {}u", ExpertKernels::Nvfp4.abi_code())));
}

#[test]
fn a_table_of_any_trellis_k_runs_on_the_trellis_entries() {
    let formats = TrellisK::ALL.map(ExpertFormat::Trellis);
    assert_eq!(ExpertKernels::of_table("the routed experts", formats), Ok(ExpertKernels::Trellis));
}

#[test]
fn an_nvfp4_table_runs_on_the_nvfp4_entries() {
    assert_eq!(ExpertKernels::of_table("the routed experts", [ExpertFormat::Nvfp4; 4]), Ok(ExpertKernels::Nvfp4));
    assert_ne!(ExpertKernels::Nvfp4.abi_code(), ExpertKernels::Trellis.abi_code());
}

#[test]
fn a_table_of_two_expert_formats_is_refused_naming_both() {
    let formats = [ExpertFormat::Trellis(TrellisK::K3), ExpertFormat::Nvfp4];
    let err = ExpertKernels::of_table("the MTP head's experts", formats).expect_err("one table, one format");
    assert!(err.contains("the MTP head's experts") && err.contains("trellis") && err.contains("nvfp4"), "{err}");
    assert!(ExpertKernels::of_table("the MTP head's experts", []).is_err(), "a table with no record");
}
