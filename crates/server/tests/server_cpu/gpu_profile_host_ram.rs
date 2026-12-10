//! The GPU profile's host-RAM needs (#904, #928): before its lock the
//! profile asks the machine, for each test file of `mk/gpu-tests.txt` with a
//! `needs host-ram` line, that size and the `margin host-ram` line. A file
//! whose tests load Flash-Next through the server asks what that load holds
//! at its peak, the host plan's `planned_bytes`: a line below it lets a run
//! through whose load the host plan then refuses after the lock, for the
//! machine and not the code (#924). Here that peak is the library's own: the
//! host plan (`ignis_core::residency::plan_host`) of a Flash-Next server load
//! on the defaults' lines, every expert on the host as a load with no fixed
//! part holds them, and with vision on under `host` its tower and embedding
//! pool beside them. Every Flash-Next line is held to it.
//!
//! The manifest is read as text, as `kv_disk_volume` reads it, and its sizes
//! as `crates/gpu-plan` reads them. A file is Flash-Next's when its source
//! names the variable that gives the artifact's directory
//! (`IGNIS_FLASH_NEXT_DIR`, or `support::flash_next_program_model`, which
//! reads it), and a vision one when it turns vision on (`vision-enabled`, or
//! a shape's `vision: Some(..)`).
//!
//! Two lines come from the model's files, which CI does not have: the
//! experts' bytes and the tower's, as the loads on the RTX 5090 logged them.

use std::path::Path;

use ignis_core::compute::ModelFamily;
use ignis_core::ngram_table::HotBudget;
use ignis_core::residency::{HostPlanRequest, plan_host};
use ignis_core::{EmbeddingWidth, ModelConfig, Vision, VisionResidency};
use ignis_server::runtime::{EngineShape, flash_next_vision_host_bytes};

/// Every expert projection of the production artifact
/// (`qwen3_8_flash_next_trellis_a25-v2`), the plan's `expert_bytes`: the
/// expert pool of a load with no fixed part, which holds every expert on the
/// host (`host_expert_lines`), where a fixed part's records go to VRAM and
/// stay out of it. A load reads it from the artifact's catalog.
const EXPERT_BYTES: u64 = 37_795_446_784;

/// The vision companion's tower in mapped host memory under the `host`
/// residency, its spans with their 4 KiB padding: the plan's `vision_tower`
/// line, which core's `flash_next_vision_companion` holds to the file where
/// the machine has it.
const TOWER_HOST_BYTES: u64 = 482_705_408;

const GIB: f64 = (1u64 << 30) as f64;

/// What a Flash-Next server load on the defaults holds at its peak
/// (`HostPlan::total_bytes`, the `planned_bytes` its host plan logs), with
/// `vision`: the request `flash_next_scheduler` lays out from the shape --
/// the expert pool, the n-gram hot rows, KV-disk's staging with the tier on,
/// the default retained host slots of Flash-Next's state image and the
/// KV-RAM arena, and under `host` the tower and the pool at the shape's
/// context.
fn planned_peak(vision: Option<Vision>) -> u64 {
    let family = ModelFamily::FlashNext;
    let shape = EngineShape { vision, ..EngineShape::default() }.for_family(family);
    let HotBudget::Bytes(ngram_hot_rows_bytes) = shape.ngram_hot_bytes else {
        panic!("the default n-gram hot budget is {}, no bytes", shape.ngram_hot_bytes)
    };
    let config = ModelConfig::qwen38_flash_next();
    let tower = ignis_artifact::flash_next::vision::scope(&ignis_artifact::flash_next::vision::geometry());
    let width = EmbeddingWidth::from_inventory(&tower, config.hidden).expect("the merger writes Flash-Next's hidden width");
    let (vision_tower_bytes, vision_pool_bytes) = flash_next_vision_host_bytes(&shape, TOWER_HOST_BYTES, width);
    let request = HostPlanRequest {
        available_physical_bytes: u64::MAX,
        scope: ignis_server::config::field::scope(family),
        token_embedding_bytes: 0,
        vision_tower_bytes,
        vision_pool_bytes,
        expert_pool_bytes: EXPERT_BYTES,
        load_staging_bytes: 0,
        ngram_hot_rows_bytes,
        staging_bytes: if shape.kv_disk_bytes_for(family) > 0 { ignis_runtime::kv_disk::STAGING_BYTES } else { 0 },
        retained_host_slots_bytes: u64::from(shape.retained_host_slots) * config.state_image(shape.kv_format).slot_bytes(),
        kv_ram_arena_bytes: shape.host_pool_bytes,
        margin_bytes: shape.host_margin_bytes,
    };
    plan_host(&request).expect("no available memory refuses it").total_bytes
}

/// A `needs` size as `crates/gpu-plan` reads it: `39.3G` (GiB, up to three
/// decimals, the fraction's bytes rounded down), `473M` (MiB) or a count of
/// bytes.
fn size(word: &str) -> u64 {
    let (number, unit) = match (word.strip_suffix('G'), word.strip_suffix('M')) {
        (Some(number), _) => (number, 1u64 << 30),
        (_, Some(number)) => (number, 1 << 20),
        _ => (word, 1),
    };
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let whole: u64 = whole.parse().unwrap_or_else(|e| panic!("`{word}`: {e}"));
    let fraction = match fraction {
        "" => 0,
        digits => digits.parse::<u64>().unwrap_or_else(|e| panic!("`{word}`: {e}")) * unit / 10u64.pow(digits.len() as u32),
    };
    whole * unit + fraction
}

#[test]
fn every_flash_next_host_ram_line_holds_its_loads_planned_peak() {
    let plain = planned_peak(None);
    let vision = planned_peak(Some(Vision::default().with_residency(VisionResidency::Host)));
    assert!(vision > plain, "vision under host adds the tower and the pool: {vision} against {plain}");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |path: &Path| std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n");
    let manifest = read(&root.join("mk/gpu-tests.txt"));
    let (mut plain_files, mut vision_files, mut short) = (0, 0, Vec::new());
    for rest in manifest.lines().filter_map(|line| line.split('#').next().unwrap_or("").trim().strip_prefix("needs host-ram ")) {
        let mut words = rest.split_whitespace();
        let asked = size(words.next().expect("a needs line's size"));
        for file in words {
            let source = read(&root.join(file));
            if !(source.contains("IGNIS_FLASH_NEXT_DIR") || source.contains("flash_next_program_model")) {
                continue;
            }
            let (peak, load) = if source.contains("vision-enabled") || source.contains("vision: Some(") {
                vision_files += 1;
                (vision, "a load with vision under host")
            } else {
                plain_files += 1;
                (plain, "a load")
            };
            if asked < peak {
                short.push(format!("{file}: {asked} bytes ({:.3} GiB), below the {peak} ({:.3} GiB) {load} plans", asked as f64 / GIB, peak as f64 / GIB));
            }
        }
    }
    assert!(plain_files > 0 && vision_files > 0, "mk/gpu-tests.txt names {plain_files} Flash-Next files and {vision_files} vision ones");
    assert!(
        short.is_empty(),
        "mk/gpu-tests.txt asks less host RAM than a Flash-Next server load plans at its peak: {plain} bytes ({:.3} GiB), \
         {vision} bytes ({:.3} GiB) with vision under host; give each line at least its load's planned_bytes:\n  {}",
        plain as f64 / GIB,
        vision as f64 / GIB,
        short.join("\n  ")
    );
}
