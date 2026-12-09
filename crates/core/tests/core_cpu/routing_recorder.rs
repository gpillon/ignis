//! The routing recorder's files (GitHub #855, `support/routing_record.rs`):
//! the committed file the kernel's writer is held to reads back as the
//! format gives it, a stopped process's partial row is dropped, a recording
//! cuts into a tree the residency replay loads and replays, and the plan
//! lines of Qwen4-35B-A3B's logged loads give back the caches those loads
//! planned.

use std::path::{Path, PathBuf};

use ignis_core::residency::{DEFAULT_PREFETCH_WIDTH, ExpertCatalog, ExpertTraffic, KBits, residency_table_bytes};
use ignis_core::{ExpertResidency, KvPoolPolicy};

use crate::residency_replay::{
    CARD_16GB_BUDGET_BYTES, Levers, Protocol, QWEN4_16GB_PLAN, QWEN4_RTX5090_BUDGET_BYTES, QWEN4_RTX5090_PLAN, Split,
    StepShape, card_budget_bytes, model, replay,
};
use crate::routing_record::{Recording, Row, converter_json, cut, parse};
use crate::routing_traces::load_sets;

/// The kernel test's fixture (`kernel/tests/test_flash_next_routing_trace.cpp`).
fn fixture() -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernel/tests/fixtures/routing_trace/v1.rtr");
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn row(round: u32, sequence: u32, position: u32, ids: [[i16; 2]; 3], ranks: [[i16; 4]; 2]) -> Row {
    Row {
        round,
        sequence,
        position,
        ids: ids.concat(),
        ranking: [ranks[0], ranks[1], [-1; 4]].concat(),
    }
}

/// The fixture's rows as its scenario gives them: two lanes on slots 5 and
/// 9, slot 9 prefilled again before round 2 (a new sequence), slot 5's
/// position skipping before round 3 (another), a NaN logit ranked last; in
/// round 3, two logits of one BF16 value ranked by id (expert 2 before 7,
/// above it in fp32) and a NaN ranked as -inf, by id (expert 1 before 2).
fn expected_rows() -> Vec<Row> {
    vec![
        row(0, 0, 10, [[0, 5], [3, 0], [6, 3]], [[3, 1, 6, 4], [1, 6, 4, 2]]),
        row(0, 1, 3, [[2, 7], [5, 2], [0, 5]], [[1, 6, 4, 2], [4, 2, 7, 0]]),
        row(1, 0, 11, [[1, 6], [4, 1], [7, 4]], [[1, 4, 2, 7], [4, 2, 7, 0]]),
        row(1, 1, 4, [[3, 0], [6, 3], [1, 6]], [[4, 2, 7, 0], [2, 7, 0, 5]]),
        row(2, 2, 20, [[2, 7], [5, 2], [0, 5]], [[4, 2, 7, 0], [2, 7, 0, 5]]),
        row(2, 0, 12, [[4, 1], [7, 4], [2, 7]], [[2, 7, 0, 5], [0, 5, 3, 1]]),
        row(3, 3, 14, [[3, 0], [6, 3], [1, 6]], [[2, 7, 0, 5], [0, 7, 1, 2]]),
    ]
}

#[test]
fn the_kernels_fixture_reads_as_the_format_gives_it() {
    let recording = parse(&fixture()).expect("the fixture");
    assert_eq!((recording.layers, recording.experts, recording.top_k, recording.width), (3, 8, 2, 4));
    assert_eq!(recording.rows, expected_rows());
    assert_eq!(recording.dropped_bytes, 0);
    assert_eq!(recording.rounds(), 4);
    assert_eq!(recording.sequences().unwrap(), vec![vec![0, 2, 5], vec![1, 3], vec![4], vec![6]]);
}

/// The recorder stores the prefetch's width: routing_trace.h's `kWidth`, the
/// load's `LOOKAHEAD_WIDTH` (`src/flash_next.rs`, behind `cuda`) and the
/// policy's `DEFAULT_PREFETCH_WIDTH`, read off their sources, are one number.
#[test]
fn the_recorders_width_is_the_prefetchs() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let constant = |file: &str, prefix: &str| -> usize {
        let path = crate_root.join(file);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let value = text.lines().find_map(|line| line.trim().strip_prefix(prefix)).unwrap_or_else(|| panic!("{file} declares no `{prefix}`"));
        value.trim().trim_end_matches(';').parse().unwrap_or_else(|e| panic!("{file}: `{prefix}{value}`: {e}"))
    };
    assert_eq!(constant("../../kernel/src/flash_next/routing_trace.h", "inline constexpr uint32_t kWidth = "), DEFAULT_PREFETCH_WIDTH);
    assert_eq!(constant("src/flash_next.rs", "pub const LOOKAHEAD_WIDTH: u32 = "), DEFAULT_PREFETCH_WIDTH);
}

#[test]
fn a_stopped_recorders_partial_row_is_dropped_and_a_broken_one_refused() {
    let bytes = fixture();
    let cut_short = parse(&bytes[..bytes.len() - 5]).unwrap();
    assert_eq!((cut_short.rows.len(), cut_short.dropped_bytes), (6, 43));
    assert!(parse(&bytes[..32]).unwrap().rows.is_empty(), "a header alone is an empty recording");
    // Row 0's layer 1 selects expert 3 twice.
    let mut repeated = bytes.clone();
    repeated[32 + 12 + 6..32 + 12 + 8].copy_from_slice(&3i16.to_le_bytes());
    let refused = parse(&repeated).unwrap_err();
    assert!(refused.contains("row 0") && refused.contains("layer 1") && refused.contains("repeats"), "{refused}");
    // Row 1's last layer ranks an expert.
    let mut ranked = bytes.clone();
    ranked[32 + 48 + 12 + 12 + 16..32 + 48 + 12 + 12 + 18].copy_from_slice(&2i16.to_le_bytes());
    let refused = parse(&ranked).unwrap_err();
    assert!(refused.contains("row 1") && refused.contains("last layer"), "{refused}");
    let mut version = bytes;
    version[4] = 2;
    assert!(parse(&version).unwrap_err().contains("version is 2"));
}

/// A catalog of the fixture's 3 layers x 8 experts, two K classes on each
/// projection, and calibration counts no two the same.
fn catalog() -> (ExpertCatalog, Vec<u64>) {
    let map = (0..24).map(|i| if i % 2 == 0 { (KBits::K2, KBits::K2_5) } else { (KBits::K3, KBits::K2_5) }).collect();
    let catalog = ExpertCatalog::new(3, 8, map, [1_000, 1_250, 1_500, 2_000, 500, 625, 750, 1_000]).unwrap();
    (catalog, (0..24).map(|i| 100 + 7 * i).collect())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ignis-routing-record-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("work")).unwrap();
    dir
}

#[test]
fn a_cut_recording_loads_and_replays_as_the_converters_traces() {
    let recording: Recording = parse(&fixture()).unwrap();
    let root = scratch("cut");
    let (catalog, counts) = catalog();
    std::fs::write(root.join("work/converter.json"), converter_json(&catalog, &counts).to_string()).unwrap();
    let written = cut(&[("agent".to_owned(), recording.clone())], &root, "test", 1).unwrap();
    assert_eq!((written.chunks, written.tokens, written.short), (4, 7, 0));

    let study = load_sets(&root, |set| set == "test");
    assert_eq!(study.catalog, catalog);
    assert_eq!(study.traffic, ExpertTraffic::new(&catalog, counts).unwrap());
    assert_eq!((study.top_k, study.lookahead), (2, 4));
    let shape: Vec<(u64, usize)> = study.chunks.iter().map(|c| (c.id, c.tokens)).collect();
    assert_eq!(shape, [(0, 3), (1, 2), (2, 1), (3, 1)]);
    // Sequence 0's third token is round 2's second row; its lookahead at layer 1 ranks layer 2.
    assert_eq!(study.chunks[0].selected(2, 0), [4, 1]);
    assert_eq!(study.chunks[0].lookahead(2, 1, DEFAULT_PREFETCH_WIDTH), [0, 5, 3, 1]);
    assert!(study.chunks[0].lookahead(2, 2, DEFAULT_PREFETCH_WIDTH).is_empty(), "the last layer ranks nothing");

    // One lane, every expert cached: each token a round, each of its 3 x 2
    // selections two projections used.
    let split = Split::new(&study.catalog, &study.traffic, StepShape { rows: 1, step_tokens: 2_048, top_k: 2 }, catalog.total_bytes(), 0);
    let tally = replay(&study, &mut model(&study, &split, Levers::NONE), 1, Protocol::Life, None);
    assert_eq!((tally.decoded, tally.rounds, tally.uses), (7, 7, 84));
    let _ = std::fs::remove_dir_all(&root);

    // Sequences shorter than the minimum are left out, the ids still in order.
    let root = scratch("short");
    std::fs::write(root.join("work/converter.json"), converter_json(&catalog, &[1; 24]).to_string()).unwrap();
    let written = cut(&[("agent".to_owned(), recording.clone()), ("long".to_owned(), recording)], &root, "test", 2).unwrap();
    assert_eq!((written.chunks, written.tokens, written.short), (4, 10, 4));
    let ids: Vec<u64> = load_sets(&root, |set| set == "test").chunks.iter().map(|c| c.id).collect();
    assert_eq!(ids, [0, 1, 2, 3]);
    let _ = std::fs::remove_dir_all(root);
}

/// Qwen4-35B-A3B's tables at the logged loads' 2,048-token chunk: the 16 GB
/// load's residency less its 606,601,216-byte staging ring.
const QWEN4_TABLE_BYTES: u64 = 1_159_168;

fn qwen4_residency(staging_ring_bytes: u64) -> ExpertResidency {
    ExpertResidency {
        expert_pool_bytes: 12_130_058_240,
        staging_ring_bytes,
        table_bytes: residency_table_bytes(40, 256, 2_048, DEFAULT_PREFETCH_WIDTH as u64),
        decode_lanes: 0,
    }
}

#[test]
fn qwen4s_plan_lines_give_back_the_logged_loads_caches() {
    let residency = qwen4_residency(606_601_216);
    assert_eq!(residency.table_bytes, QWEN4_TABLE_BYTES);
    assert_eq!(QWEN4_16GB_PLAN.expert_cache_bytes(CARD_16GB_BUDGET_BYTES, residency).unwrap(), 9_034_098_266);
    assert_eq!(QWEN4_RTX5090_PLAN.expert_cache_bytes(QWEN4_RTX5090_BUDGET_BYTES, residency).unwrap(), 12_130_058_240);
    // Naming no pool, the 16 GB load's context gets the offloaded default it logged.
    let plan = QWEN4_16GB_PLAN.plan_at(CARD_16GB_BUDGET_BYTES, residency, 131_072).unwrap();
    assert_eq!((plan.kv_pool_policy, plan.kv_page_count, plan.expert_cache_bytes), (KvPoolPolicy::Offloaded, 8_192, 9_034_098_266));
    // At 1M tokens the pool is one whole context, 16,384 pages, and the cache smaller by the 8,192 more.
    let plan = QWEN4_16GB_PLAN.plan_at(card_budget_bytes(12), residency, 1 << 20).unwrap();
    assert_eq!(plan.kv_page_count, 16_384);
    assert_eq!(plan.expert_cache_bytes, card_budget_bytes(12) - (CARD_16GB_BUDGET_BYTES - 9_034_098_266) - 1_845_557_248);
}
