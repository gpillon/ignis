//! The GPU residency's oracle (spec flash-next/03, GitHub #301, acceptance 4):
//! a routing trace and, for every step, what the CPU policy model does with
//! it, written as the text fixture the kernel leaf's residency CTest replays
//! (`kernel/tests/fixtures/residency/trace_v1.txt`). The GPU's hits, misses,
//! evictions and prefetches must equal these, step by step.
//!
//! This test regenerates the fixture from the model and compares it with the
//! committed file byte for byte, so the GPU is always held to what the model
//! does today. After a deliberate change to the policy, rewrite it with
//! `IGNIS_WRITE_RESIDENCY_FIXTURE=1 cargo test -p ignis-core --test core_cpu expert_residency_fixture::`.
//!
//! The trace covers decode rounds of one to three lanes with a lookahead,
//! prefill chunks with a lookahead (the rank-interleaved first-occurrence
//! order over tokens), a prefetch budget that bites and grows with a round's
//! rows, a warm start, steps the model refuses (a class that cannot hold its
//! selection), and forwards restarted at a layer (the same layer twice in a
//! row, in decode and in prefill).
//!
//! Format, whitespace-separated, one record per line:
//! ```text
//! ignis-residency-fixture 3
//! layers <L> experts <E> top_k <K>
//! record_bytes <8 values, KClass order>
//! capacity <8 values>
//! width <W> prefill_width <a prefill step's W> budget_one_row <a one-row decode step's bytes, 18446744073709551615 = none> budget_per_row <bytes per further row>
//! k2 <L * E * 2 values, key order>
//! warm <n> <keys, hottest first>
//! steps <n>
//! step <layer> <phase 0 decode|1 prefill> <tokens> <tokens * top_k ids> <rows> <stride> <rows * stride ids, -1 = none>
//! expect <status 0 | 1 + class refused>
//! hits <n> <keys>
//! prefetch_hits <n> <keys>
//! misses <n> <key admission>...      (admission 0 slot, 1 staging)
//! evictions <n> <keys>
//! prefetches <n> <key admission>...
//! dropped <n> <keys>
//! bytes <bytes moved>
//! ```
//! A key is `(layer * experts + expert) * 2 + projection` (gate/up 0, down 1):
//! the canonical order. Every list is in key order.
//!
//! A second fixture, `trace_rebalance_v1.txt` (version 4), runs another trace
//! of the same shape with the class pools rebalancing
//! (`ResidencyModel::set_rebalance`): after the budget line,
//! ```text
//! rebalance <period_rounds> <extent_bytes> <ratio_permille> <min_slots> min_gain <min_gain_permille> max_slots <8 values>
//! ```
//! and after every step's expectation, refused or not,
//! ```text
//! capacity <8 values: the LRU slots per class after the step>
//! ```
//!
//! A third, `trace_lend_v1.txt` (version 5), runs a third seed's trace
//! rebalancing and lending the staging ring (`ResidencyModel::set_lend`) on
//! a [`LendSchedule`]: after the rebalance line,
//! ```text
//! lend <8 values: the lent LRU slots per class> extent_bytes <bytes>
//! ```
//! and between rounds, counted among the steps, a lend before a decode round
//! and a hand-back before a prefill one:
//! ```text
//! lend
//! capacity <8 values> lent <8 values>
//! hand_back
//! evictions <n> <keys>
//! capacity <8 values> lent <8 values>
//! ```
//!
//! A fourth, `trace_top8_v1.txt` (version 3), is another seed's trace of eight
//! experts a token, as Qwen4-35B-A3B selects them (GitHub #798).

use std::fmt::Write as _;

use ignis_core::residency::{
    Admission, ExpertCatalog, KBits, KClass, LayerStep, Lend, LendCounts, LendSchedule, PolicyConfig, PrefetchBudget,
    Projection, ProjectionId, Rebalance, ResidencyModel, StepError,
};

/// The rebalancing fixture's settings: extents of 16 KiB (four 4 KiB slots,
/// two of 8 KiB, one of 12 or 16 KiB, re-cut with waste as they move), a
/// check every second round, any cost above the donor's, a floor of 0.3 of
/// an extent's bytes (one ghost hit of a 4 KiB slot does not reach it, two
/// do, as does one of 8 KiB), 8 slots kept.
const REBALANCE: Rebalance =
    Rebalance { period_rounds: 2, extent_bytes: 16_384, ratio_permille: 1000, min_gain_permille: 300, min_slots: 8 };

/// The lending fixture's lent slots (606,208 bytes of a ring of two of the
/// heaviest layer, about 2 MB), cut into extents of 16 KiB: one to four slots
/// each, about forty extents, each handed back on its own.
const LEND: Lend = Lend { slots: [12, 10, 10, 8, 12, 10, 10, 6] };
const LEND_EXTENT_BYTES: u64 = 16_384;
/// Lend after one quiet round: the trace's prefill every fifth round hands
/// back, and its first decode round after one does not lend.
const LEND_AFTER_ROUNDS: u32 = 1;

const LAYERS: u16 = 4;
const EXPERTS: u16 = 64;
const TOP_K: usize = 10;
/// Qwen4-35B-A3B's.
const TOP_8: usize = 8;
const WIDTH: usize = 4;
/// Narrower than [`WIDTH`], so the GPU is held to a prefill step's own width.
const PREFILL_WIDTH: usize = 3;
/// Small records keep the GPU test's pools tiny: gate/up 1-4 pages, down 1-2.
const RECORD_BYTES: [u64; 8] = [4096, 8192, 12288, 16384, 4096, 4096, 8192, 8192];
/// Tight enough to evict, and for the down K4 class tight enough that a
/// three-lane round can be refused.
const CAPACITY: [u32; 8] = [40, 36, 36, 30, 44, 34, 34, 8];
/// A one-lane round's prefetch budget and what each further lane adds
/// (GitHub #306): 12, 20 and 28 KiB at one, two and three lanes.
const BUDGET: PrefetchBudget = PrefetchBudget { one_row_bytes: 12_288, per_row_bytes: 8_192 };

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// `count` distinct experts, skewed toward the low ids as real routing is
    /// toward its hot experts.
    fn experts(&mut self, count: usize) -> Vec<u16> {
        let mut out: Vec<u16> = Vec::with_capacity(count);
        while out.len() < count {
            let e = if self.below(3) == 0 {
                self.below(u64::from(EXPERTS))
            } else {
                self.below(u64::from(EXPERTS) / 4)
            } as u16;
            if !out.contains(&e) {
                out.push(e);
            }
        }
        out
    }
}

fn key(layer: u16, expert: u16, projection: Projection) -> u32 {
    (u32::from(layer) * u32::from(EXPERTS) + u32::from(expert)) * 2
        + u32::from(projection == Projection::Down)
}

fn key_of(id: ProjectionId) -> u32 {
    key(id.layer, id.expert, id.projection)
}

fn k_of_class(index: u64) -> KBits {
    KBits::ALL[index as usize]
}

struct Step {
    /// The first step of a round (layer 0, never a restart).
    first: bool,
    layer: u16,
    prefill: bool,
    /// `[tokens][top_k]`, the router's selection.
    ids: Vec<Vec<u16>>,
    /// `[rows][WIDTH]`: per lane (decode) or per token (prefill), the next
    /// layer's lookahead ranking; empty at the last layer.
    lookahead: Vec<Vec<i32>>,
}

/// Rounds of decode (one to three lanes) and, every fifth round, a prefill
/// chunk, each round walking the layers in order. The lookahead of layer L
/// is mostly what layer L+1 then selects, with a wrong guess mixed in.
fn trace(rng: &mut Rng, rounds: usize, top_k: usize) -> Vec<Step> {
    let mut steps = Vec::new();
    for round in 0..rounds {
        let prefill = round % 5 == 4;
        let rows = if prefill { 6 + rng.below(7) as usize } else { 1 + rng.below(3) as usize };
        let per_layer: Vec<Vec<Vec<u16>>> = (0..LAYERS)
            .map(|_| (0..rows).map(|_| rng.experts(top_k)).collect())
            .collect();
        for layer in 0..LAYERS {
            let lookahead = if layer + 1 < LAYERS {
                (0..rows)
                    .map(|row| {
                        let next = &per_layer[usize::from(layer) + 1][row];
                        (0..WIDTH)
                            .map(|r| {
                                if rng.below(4) == 0 {
                                    i32::from(rng.below(u64::from(EXPERTS)) as u16)
                                } else if rng.below(16) == 0 {
                                    -1
                                } else {
                                    i32::from(next[r])
                                }
                            })
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            steps.push(Step {
                first: layer == 0,
                layer,
                prefill,
                ids: per_layer[usize::from(layer)].clone(),
                lookahead: lookahead.clone(),
            });
            // A forward restarted at this layer: the same layer twice in a row, the second with
            // other tokens. The first step's staging is released before the second classifies.
            let restart = (round == 24 || round == 34) && layer == 1 || round == 12 && layer == 2;
            if restart {
                steps.push(Step {
                    first: false,
                    layer,
                    prefill,
                    ids: (0..rows).map(|_| rng.experts(top_k)).collect(),
                    lookahead,
                });
            }
        }
    }
    steps
}

fn catalog(rng: &mut Rng) -> ExpertCatalog {
    let map = (0..usize::from(LAYERS) * usize::from(EXPERTS))
        .map(|_| (k_of_class(rng.below(4)), k_of_class(rng.below(4))))
        .collect();
    ExpertCatalog::new(LAYERS, EXPERTS, map, RECORD_BYTES).expect("catalog")
}

fn list(out: &mut String, name: &str, keys: &[u32]) {
    let _ = write!(out, "{name} {}", keys.len());
    for k in keys {
        let _ = write!(out, " {k}");
    }
    out.push('\n');
}

fn admitted(out: &mut String, name: &str, entries: &[(ProjectionId, Admission)]) {
    let _ = write!(out, "{name} {}", entries.len());
    for (id, admission) in entries {
        let _ = write!(out, " {} {}", key_of(*id), u32::from(*admission == Admission::Staging));
    }
    out.push('\n');
}

fn fixture_text() -> String {
    fixture_text_with(None)
}

/// The version 3 fixture; with `rebalance`, the version 4 one, whose trace
/// (another seed's) runs with the class pools rebalancing.
fn fixture_text_with(rebalance: Option<Rebalance>) -> String {
    fixture_text_lending(rebalance, None)
}

/// [`fixture_text_with`]; with `lend` too, the version 5 one, whose trace (a
/// third seed's) also lends the staging ring and hands it back.
fn fixture_text_lending(rebalance: Option<Rebalance>, lend: Option<Lend>) -> String {
    let seed = if lend.is_some() { 307 } else if rebalance.is_some() { 303 } else { 301 };
    fixture_text_of(seed, TOP_K, rebalance, lend)
}

fn fixture_text_of(seed: u64, top_k: usize, rebalance: Option<Rebalance>, lend: Option<Lend>) -> String {
    let mut rng = Rng(seed);
    let catalog = catalog(&mut rng);
    let mut model = ResidencyModel::new(
        catalog.clone(),
        PolicyConfig {
            capacity: CAPACITY,
            prefetch_width: WIDTH,
            prefill_prefetch_width: PREFILL_WIDTH,
            prefetch_budget: Some(BUDGET),
        },
    );
    if let Some(r) = rebalance {
        model.set_rebalance(r).expect("the fixture's settings");
    }
    if let Some(l) = lend {
        model.set_lend(l).expect("the fixture's lent slots");
    }
    // A warm start from a made-up calibration ranking: the low experts of
    // every layer, hottest first.
    let warm: Vec<ProjectionId> = (0..12u16)
        .flat_map(|e| (0..LAYERS).map(move |l| (l, e)))
        .flat_map(|(l, e)| Projection::ALL.map(|p| ProjectionId::new(l, e, p)))
        .collect();
    model.warm_start(&warm);
    let steps = trace(&mut rng, 40, top_k);

    let mut out = String::new();
    let version = if lend.is_some() { 5 } else if rebalance.is_some() { 4 } else { 3 };
    let _ = writeln!(out, "ignis-residency-fixture {version}");
    let _ = writeln!(out, "layers {LAYERS} experts {EXPERTS} top_k {top_k}");
    let line = |name: &str, values: Vec<String>| format!("{name} {}\n", values.join(" "));
    out.push_str(&line("record_bytes", RECORD_BYTES.iter().map(u64::to_string).collect()));
    out.push_str(&line("capacity", CAPACITY.iter().map(u32::to_string).collect()));
    let _ = writeln!(
        out,
        "width {WIDTH} prefill_width {PREFILL_WIDTH} budget_one_row {} budget_per_row {}",
        BUDGET.one_row_bytes, BUDGET.per_row_bytes
    );
    if let Some(r) = rebalance {
        let max_slots = catalog.class_counts().map(|n| n.to_string());
        let _ = writeln!(
            out,
            "rebalance {} {} {} {} min_gain {} max_slots {}",
            r.period_rounds,
            r.extent_bytes,
            r.ratio_permille,
            r.min_slots,
            r.min_gain_permille,
            max_slots.join(" ")
        );
    }
    if let Some(l) = lend {
        let _ = writeln!(out, "lend {} extent_bytes {LEND_EXTENT_BYTES}", l.slots.map(|s| s.to_string()).join(" "));
    }
    // The same trace without the floor, which must move more extents: the
    // floor held some move back, so the device is held to it too.
    let mut unfloored = model.clone();
    if let Some(r) = rebalance {
        unfloored.set_rebalance(Rebalance { min_gain_permille: 0, ..r }).expect("the fixture's settings");
    }
    let mut k2 = Vec::new();
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            for projection in Projection::ALL {
                let class = catalog.class_of(ProjectionId::new(layer, expert, projection));
                k2.push(class.k().expect("the fixture is trellis").half_bits().to_string());
            }
        }
    }
    out.push_str(&line("k2", k2));
    let warm_keys: Vec<u32> = warm.iter().map(|&id| key_of(id)).collect();
    let _ = write!(out, "warm {}", warm_keys.len());
    for k in &warm_keys {
        let _ = write!(out, " {k}");
    }
    out.push('\n');
    // The records after the header, and how many: a lend and a hand-back count among the steps.
    let header = std::mem::take(&mut out);
    let mut records = 0usize;
    let mut schedule = lend.map(|_| LendSchedule::new(LEND_AFTER_ROUNDS));
    let state = |out: &mut String, model: &ResidencyModel| {
        let _ = writeln!(
            out,
            "capacity {} lent {}",
            model.capacity().map(|c| c.to_string()).join(" "),
            model.lent_slots().map(|c| c.to_string()).join(" ")
        );
    };

    let (mut refused, mut past_one_row) = (0, 0);
    for s in &steps {
        if let (Some(schedule), true) = (schedule.as_mut(), s.first) {
            if s.prefill && schedule.prefill() {
                let hand_back = model.hand_back();
                unfloored.hand_back();
                out.push_str("hand_back\n");
                list(&mut out, "evictions", &hand_back.evictions.iter().map(|&id| key_of(id)).collect::<Vec<_>>());
                state(&mut out, &model);
                records += 1;
            } else if !s.prefill && schedule.round() {
                model.lend();
                unfloored.lend();
                out.push_str("lend\n");
                state(&mut out, &model);
                records += 1;
            }
        }
        records += 1;
        let _ = write!(out, "step {} {} {}", s.layer, u32::from(s.prefill), s.ids.len());
        for row in &s.ids {
            for e in row {
                let _ = write!(out, " {e}");
            }
        }
        let stride = if s.lookahead.is_empty() { 0 } else { WIDTH };
        let _ = write!(out, " {} {stride}", s.lookahead.len());
        for row in &s.lookahead {
            for e in row {
                let _ = write!(out, " {e}");
            }
        }
        out.push('\n');

        let selected: Vec<u16> = s.ids.iter().flatten().copied().collect();
        // The model takes a lane's ranking without its holes, as the GPU's
        // walk skips them.
        let rows: Vec<Vec<u16>> = s
            .lookahead
            .iter()
            .map(|row| row.iter().filter(|&&e| e >= 0).map(|&e| e as u16).collect())
            .collect();
        let lanes: Vec<&[u16]> = rows.iter().map(Vec::as_slice).collect();
        let step = if s.prefill {
            LayerStep::prefill(s.layer, &selected)
        } else {
            LayerStep::decode(s.layer, &selected)
        };
        match model.step(&step.lookahead(&lanes)) {
            Ok(o) => {
                let _ = writeln!(out, "expect 0");
                list(&mut out, "hits", &o.hits.iter().map(|&id| key_of(id)).collect::<Vec<_>>());
                list(
                    &mut out,
                    "prefetch_hits",
                    &o.prefetch_hits.iter().map(|&id| key_of(id)).collect::<Vec<_>>(),
                );
                admitted(&mut out, "misses", &o.misses);
                list(&mut out, "evictions", &o.evictions.iter().map(|&id| key_of(id)).collect::<Vec<_>>());
                admitted(&mut out, "prefetches", &o.prefetches);
                list(
                    &mut out,
                    "dropped",
                    &o.prefetch_dropped.iter().map(|&id| key_of(id)).collect::<Vec<_>>(),
                );
                let _ = writeln!(out, "bytes {}", o.bytes_moved);
                let prefetched: u64 = o.prefetches.iter().map(|&(id, _)| catalog.bytes(id)).sum();
                if !s.prefill && !o.prefetch_dropped.is_empty() && prefetched > BUDGET.one_row_bytes {
                    past_one_row += 1;
                }
            }
            Err(StepError::NoEvictableSlot { class, .. }) => {
                refused += 1;
                let _ = writeln!(out, "expect {}", 1 + class.index());
            }
            Err(e) => panic!("{e}"),
        }
        if rebalance.is_some() {
            out.push_str(&line("capacity", model.capacity().iter().map(u32::to_string).collect()));
            let _ = unfloored.step(&step.lookahead(&lanes));
        }
    }
    let out = format!("{header}steps {records}\n{out}");
    if lend.is_some() {
        // The device must lend and hand back many times, its hand-backs
        // evicting and relocating, beside a rebalancing that still moves.
        let LendCounts { lends, hand_backs } = model.lend_counts();
        assert!(lends > 4 && hand_backs > 4, "{lends} lends, {hand_backs} hand-backs");
        assert!(out.lines().any(|l| l.starts_with("evictions ") && !l.starts_with("evictions 0")), "a hand-back evicts");
        assert!(model.transfers() > 5, "{} extents moved", model.transfers());
        return out;
    }
    if rebalance.is_some() {
        // The device must move extents, relocate what they held and cut them
        // again: many moves, between several pairs of classes.
        assert!(model.transfers() > 10, "{} extents moved", model.transfers());
        assert!(
            unfloored.transfers() > model.transfers(),
            "the floor held no move back: {} moves without it, {} with it",
            unfloored.transfers(),
            model.transfers()
        );
        return out;
    }
    assert!(refused > 0, "the trace must exercise a refused step");
    // The device must take the budget from a step's rows: rounds of several
    // lanes that the budget bit only past one lane's.
    assert!(past_one_row > 5, "a budget that grows with the rows: {past_one_row} rounds");
    out
}

fn fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../kernel/tests/fixtures/residency/trace_v1.txt")
}

fn rebalance_fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../kernel/tests/fixtures/residency/trace_rebalance_v1.txt")
}

fn lend_fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernel/tests/fixtures/residency/trace_lend_v1.txt")
}

/// The committed fixture at `path` is `text`, what the policy model produces
/// now; `IGNIS_WRITE_RESIDENCY_FIXTURE=1` writes it there first.
fn assert_committed(path: &std::path::Path, text: &str) {
    if std::env::var_os("IGNIS_WRITE_RESIDENCY_FIXTURE").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let committed = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e} (write it with IGNIS_WRITE_RESIDENCY_FIXTURE=1)", path.display()));
    assert!(
        committed == text,
        "{} is not what the policy model produces now; if the policy changed on purpose, \
         rewrite it with IGNIS_WRITE_RESIDENCY_FIXTURE=1",
        path.display()
    );
}

/// The lending fixture, regenerated and compared as the first one is. Its
/// lent slots fit the ring the device makes of two of the heaviest layer.
#[test]
fn the_committed_lending_fixture_is_what_the_policy_model_produces() {
    let text = fixture_text_lending(Some(REBALANCE), Some(LEND));
    assert_committed(&lend_fixture_path(), &text);
    let mut rng = Rng(307);
    let catalog = catalog(&mut rng);
    let heaviest = (0..LAYERS).map(|l| catalog.layer_bytes(l)).max().unwrap();
    assert!(LEND.bytes(&catalog) <= 2 * heaviest, "{} lent bytes, a {}-byte ring", LEND.bytes(&catalog), 2 * heaviest);
    // The lends lend: some state line holds lent slots.
    let lent_lines: Vec<&str> = text.lines().filter(|l| l.starts_with("capacity ") && l.contains(" lent ")).collect();
    assert!(lent_lines.iter().any(|l| !l.ends_with(" lent 0 0 0 0 0 0 0 0")), "something is lent");
}

/// The rebalancing fixture, regenerated and compared as the first one is.
#[test]
fn the_committed_rebalancing_fixture_is_what_the_policy_model_produces() {
    let text = fixture_text_with(Some(REBALANCE));
    assert_committed(&rebalance_fixture_path(), &text);
    // It moves capacity: the LRU slots per class differ from the load's somewhere.
    let initial = format!("capacity {}", CAPACITY.map(|c| c.to_string()).join(" "));
    assert!(text.lines().filter(|l| l.starts_with("capacity ")).any(|l| l != initial));
}

/// The top-8 fixture, regenerated and compared as the first one is.
#[test]
fn the_committed_top8_fixture_is_what_the_policy_model_produces() {
    let path = fixture_path().with_file_name("trace_top8_v1.txt");
    assert_committed(&path, &fixture_text_of(798, TOP_8, None, None));
}

#[test]
fn the_committed_gpu_fixture_is_what_the_policy_model_produces() {
    assert_committed(&fixture_path(), &fixture_text());
}

#[test]
fn the_fixture_exercises_every_path_the_gpu_must_match() {
    let text = fixture_text();
    let count = |prefix: &str| {
        text.lines()
            .filter(|l| l.starts_with(prefix))
            .filter(|l| l.split_whitespace().nth(1).is_some_and(|n| n != "0"))
            .count()
    };
    assert!(count("evictions") > 10, "evictions");
    assert!(count("prefetch_hits") > 10, "prefetch hits");
    assert!(count("dropped") > 10, "a budget that bites");
    // Staging admissions appear in prefill misses or prefetches.
    assert!(
        text.lines()
            .filter(|l| l.starts_with("misses") || l.starts_with("prefetches"))
            .any(|l| {
                let v: Vec<&str> = l.split_whitespace().skip(2).collect();
                v.chunks(2).any(|p| p.get(1) == Some(&"1"))
            }),
        "staging"
    );
    let _ = KClass::ALL;
}

/// GitHub #858: with a fixed part beside the LRU, what the policy model
/// stages for one layer -- its prompt chunk's misses with no free slot, and
/// what the previous layer's lookahead staged for it -- never passes half
/// the ring two layers of the projections outside the fixed part make
/// (`staging_ring_bytes_outside`), on the fixture's trace with its hottest
/// experts fixed. A fixed projection is a hit and never stages; an LRU one
/// can be evicted, and stages again. The device refuses a smaller half and
/// traps on a stage past it (`expert_residency_gpu.rs` replays a recorded
/// trace at this half).
#[test]
fn a_layer_never_stages_more_than_its_projections_outside_the_fixed_part() {
    use ignis_core::residency::{ExpertTraffic, pin_hot_experts, staging_ring_bytes_outside};
    let mut rng = Rng(301);
    let catalog = catalog(&mut rng);
    // The calibration traffic the warm start ranks by: the low experts hottest.
    let counts = (0..usize::from(LAYERS) * usize::from(EXPERTS)).map(|i| (EXPERTS as usize - i % EXPERTS as usize) as u64).collect();
    let traffic = ExpertTraffic::new(&catalog, counts).expect("traffic");
    let fixed = pin_hot_experts(&catalog, &traffic, CAPACITY, 6, u64::MAX);
    assert!(fixed.experts() >= 2 * usize::from(LAYERS), "{} experts fixed", fixed.experts());
    let half = staging_ring_bytes_outside(&catalog, &fixed) / 2;
    let whole = (0..LAYERS).map(|l| catalog.layer_bytes(l)).max().expect("layers");
    assert!(half < whole, "the fixed part takes part of the heaviest layer: {half} of {whole}");
    let mut model = ResidencyModel::new(
        catalog.clone(),
        PolicyConfig {
            capacity: fixed.lru_capacity(CAPACITY),
            prefetch_width: WIDTH,
            prefill_prefetch_width: PREFILL_WIDTH,
            prefetch_budget: Some(BUDGET),
        },
    );
    assert_eq!(model.pin(&fixed.projections), fixed.projections.len());
    let staged_bytes = |entries: &[(ProjectionId, Admission)]| -> u64 {
        entries.iter().filter(|&&(_, a)| a == Admission::Staging).map(|&(id, _)| catalog.bytes(id)).sum()
    };
    // The next layer's bytes the last step's lookahead staged.
    let (mut carried, mut most) = (None::<(u16, u64)>, 0u64);
    for s in trace(&mut rng, 40, TOP_K) {
        let selected: Vec<u16> = s.ids.iter().flatten().copied().collect();
        let rows: Vec<Vec<u16>> =
            s.lookahead.iter().map(|row| row.iter().filter(|&&e| e >= 0).map(|&e| e as u16).collect()).collect();
        let lanes: Vec<&[u16]> = rows.iter().map(Vec::as_slice).collect();
        let step = if s.prefill { LayerStep::prefill(s.layer, &selected) } else { LayerStep::decode(s.layer, &selected) };
        let o = match model.step(&step.lookahead(&lanes)) {
            Ok(o) => o,
            Err(StepError::NoEvictableSlot { .. }) => continue,
            Err(e) => panic!("{e}"),
        };
        assert!(o.misses.iter().chain(&o.prefetches).all(|(id, _)| !fixed.projections.contains(id)), "a fixed projection copied");
        let held = carried.filter(|&(layer, _)| layer == s.layer).map_or(0, |(_, bytes)| bytes) + staged_bytes(&o.misses);
        let ahead = staged_bytes(&o.prefetches);
        assert!(held <= half && ahead <= half, "layer {}: {held} and {ahead} staged, a half of {half}", s.layer);
        most = most.max(held).max(ahead);
        carried = Some((s.layer + 1, ahead));
    }
    println!("at most {most} bytes staged for one layer, a half of {half}, a whole layer {whole}");
    assert!(most > 0, "the trace stages nothing: it proves nothing about the ring");
}
