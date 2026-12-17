//! What `ignis-bench small-card` copies from the server, held to the server
//! (#340, spec 27b-16gb/05 AC 7). The bench crate cannot depend on this one
//! (this one dev-depends on it), so the copies are checked from this side: a
//! field renamed or hidden, or the metrics listener's default moved, fails
//! here instead of a value silently dropping out of the record a user pastes.
//! CPU-only.

use ignis_bench::small_card::{config_keys, DEFAULT_METRICS_PORT};
use ignis_server::config::schema::GROUPS;
use ignis_server::config::DEFAULT_METRICS_BIND;

/// The fields the preset reads off `GET /v1/config` beside its whitelist:
/// where the metrics listener is (`small_card::metrics_url_from_config`).
const METRICS_KEYS: [&str; 2] = ["server.metrics", "server.metrics_bind"];

#[test]
fn every_config_key_the_small_card_reads_is_a_field_get_v1_config_shows() {
    for key in config_keys().chain(METRICS_KEYS) {
        let (group, name) = key.split_once('.').unwrap_or_else(|| panic!("`{key}` is not group.field"));
        let field = GROUPS
            .iter()
            .find(|(g, _)| *g == group)
            .and_then(|(_, fields)| fields.iter().find(|f| f.name == name))
            .unwrap_or_else(|| panic!("`{key}` is no config field"));
        assert!(field.visible, "`{key}` is hidden: GET /v1/config never shows it");
    }
}

#[test]
fn the_small_cards_default_metrics_port_is_the_servers() {
    let port = DEFAULT_METRICS_BIND.rsplit_once(':').and_then(|(_, port)| port.parse::<u16>().ok());
    assert_eq!(port, Some(DEFAULT_METRICS_PORT), "DEFAULT_METRICS_BIND is {DEFAULT_METRICS_BIND}");
}

// ── `ignis-bench qwen4` (#807) ───────────────────────────────────────────

mod qwen4 {
    use ignis_bench::qwen4::{launch_args, plan_in, refusal_in, Plan, Setting};
    use ignis_core::compute::ModelFamily;
    use ignis_core::residency::{plan_host, ClassSet, ExpertCachePlanError, HostPlanRequest};
    use ignis_core::{plan_vram, VramPlan, VramPlanError, VramRequest};
    use ignis_server::config::{resolve, ConfigOutcome};
    use ignis_server::load::LoadError;
    use ignis_server::runtime::{log_flash_next_host_plan, log_flash_next_plan, FlashNextHostDetails, FlashNextLoadError, PlannedExperts};
    use tracing_subscriber::layer::SubscriberExt;

    /// The bench crate cannot depend on this one: what it copies is held here.
    #[test]
    fn the_model_the_bench_measures_is_the_servers() {
        use ignis_bench::qwen4::{FAMILY, MODEL_ID, NATIVE_CONTEXT};
        let family = ModelFamily::Qwen4_35bA3b;
        assert_eq!(MODEL_ID, family.model_id());
        assert_eq!(FAMILY, ignis_server::config::field::scope(family));
        assert_eq!(NATIVE_CONTEXT, family.trained_positions());
    }

    /// Every launch's flags start the server on the setting the table shows.
    #[test]
    fn a_launchs_flags_are_the_setting_it_names() {
        let whole = Setting { speculation: true, lanes: 8, chunk: 8192, context: 1_048_576, budget_bytes: None };
        let sixteen = Setting { speculation: false, lanes: 1, chunk: 2048, context: 131_072, budget_bytes: Some(15_753_940_042) };
        for setting in [whole.clone(), Setting { speculation: false, chunk: 1024, ..whole }, sixteen] {
            let ConfigOutcome::Config(config) = resolve(&launch_args(&setting), |_| None).unwrap_or_else(|e| panic!("{setting:?}: {e}")) else {
                panic!("{setting:?}: no config");
            };
            let config = config.for_family(ModelFamily::Qwen4_35bA3b).unwrap_or_else(|e| panic!("{setting:?}: {e}"));
            let s = config.settings();
            assert_eq!((s.model.max_context, s.model.prefill_chunk), (setting.context, setting.chunk));
            assert_eq!(s.spec.decode_lanes, Some(setting.lanes));
            assert_eq!(config.speculation.is_some(), setting.speculation);
            assert_eq!((s.server.request_timeout, s.server.stream_timeout), (0, 0));
        }
    }

    fn vram(free_at_start_bytes: u64) -> Result<VramPlan, VramPlanError> {
        plan_vram(&VramRequest {
            mode: ignis_core::VramMode::Derived { headroom_bytes: 1 << 30 },
            free_at_start_bytes,
            lines: ignis_core::VramLines { weights: 3 << 30, ..Default::default() },
            kv_page_bytes: 225_280,
            max_context_tokens: 262_144,
            retained_slots: 8,
            holder_pages: 0,
            kv_pool: None,
            residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                expert_pool_bytes: 12 << 30,
                staging_ring_bytes: 1 << 30,
                table_bytes: 3 << 20,
                decode_lanes: 1,
            }),
            embedding_pool_named: false,
            kv_arena_bytes: &|pages| u64::from(pages) * 225_280,
            can_page: true,
        })
    }

    /// The plan the bench reads is off the events a load logs.
    #[test]
    fn the_plan_is_read_off_the_events_a_load_logs() {
        let request = HostPlanRequest {
            available_physical_bytes: 64 << 30,
            scope: "qwen435ba3b",
            token_embedding_bytes: 0,
            vision_tower_bytes: 0,
            vision_pool_bytes: 0,
            expert_pool_bytes: 12 << 30,
            load_staging_bytes: 0,
            ngram_hot_rows_bytes: 1 << 30,
            staging_bytes: 0,
            retained_host_slots_bytes: 0,
            kv_ram_arena_bytes: 2 << 30,
            margin_bytes: 4 << 30,
        };
        let host = plan_host(&request).expect("64 GiB holds it");
        let details = FlashNextHostDetails {
            ngram_hot_budget: ignis_core::ngram_table::HotBudget::default(),
            ngram_hot_budget_bytes: 1 << 30,
            ngram_whole_table: false,
            retained_host_slots: 0,
            vision: None,
            expert_split: Default::default(),
        };
        let start = ignis_runtime::PlanStart {
            free_at_start_bytes: 14 << 30,
            held: ignis_runtime::ProcessHeld { bytes: 0, source: ignis_runtime::HeldSource::PerProcess },
            context: ignis_runtime::ContextCharge { bytes: 0, source: ignis_runtime::ContextSource::Measured },
        };
        let plan = vram(14 << 30).expect("14 GiB streams the experts");
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        tracing::subscriber::with_default(subscriber, || {
            log_flash_next_host_plan(ModelFamily::Qwen4_35bA3b, &request, &host, details);
            let experts = PlannedExperts { format: ClassSet::Trellis, bytes: 12 << 30 };
            log_flash_next_plan(ModelFamily::Qwen4_35bA3b, &plan, 0.9, 1, "off", Default::default(), experts, start, None, &Default::default());
        });
        let read = plan_in(&sink.lines().join("\n")).expect("both events are read");
        assert_eq!(read, Plan { expert_cache_bytes: plan.expert_cache_bytes, expert_pool_bytes: 12 << 30, host_needed_bytes: 19 << 30 });
        assert!((0.01..0.99).contains(&read.experts_in_ram()), "{read:?}");
    }

    /// A context the card has no room for is refused in words the bench
    /// answers with a shorter one.
    #[test]
    fn a_context_too_long_for_the_card_is_refused_in_words_the_bench_knows() {
        let below_floor = ExpertCachePlanError::BelowFloor {
            cache_bytes: 1,
            floor_bytes: 2,
            budget_bytes: 3,
            planned_bytes: 1,
            staging_ring_bytes: 1,
            table_bytes: 1,
        };
        let below_classes = ExpertCachePlanError::BelowClassMinimum { cache_bytes: 1, needed_bytes: 2, min_slots: 3 };
        let refused = [vram(5 << 30).expect_err("5 GiB does not hold it").to_string(), below_floor.to_string(), below_classes.to_string()];
        for error in refused {
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || {
                LoadError::from(FlashNextLoadError::from(error.clone())).log(std::path::Path::new("q.ninfer"), "refusing to start");
            });
            assert!(refusal_in(&sink.lines().join("\n")).expect("a refusal").context_too_long, "{error}");
        }
    }
}

// ── `ignis-bench qwen4-compare` (#811) ───────────────────────────────────

mod qwen4_compare {
    use ignis_bench::chain_budget::{marks_in, PARTS};
    use ignis_bench::qwen4_compare::{launch_args, Arm, Drafting, Options};
    use ignis_core::chain_timing::{Clock, Part};
    use ignis_core::compute::ModelFamily;
    use ignis_server::config::{resolve, ConfigOutcome};

    fn options(simulated_16gb: bool) -> Options {
        let builds = vec![("baseline".to_string(), "ignis-server.exe".to_string())];
        Options { simulated_16gb, ..Options::new("out".into(), "q.ninfer".to_string(), builds, "trace.jsonl".into()) }
    }

    /// Both builds start on the flags the bench names, whatever their
    /// profiles say, a drafter's own row budget among them (GitHub #817);
    /// GitHub #929: a 16 GB card's plan on its profile, its whole context
    /// and its 4 lanes, in its budget for this host's CUDA context.
    #[test]
    fn every_start_is_the_load_the_bench_names() {
        let rows5 = Arm::parse("mtp:rows=5").unwrap();
        for (sim, arm, window, lanes, context, rows) in [
            (false, Arm::from(Drafting::Off), None, 8, 262_144, None),
            // GitHub #972: the profiles' window of 7; GitHub #986: the head's 32 rows on the card assumed.
            (false, Drafting::Mtp.into(), Some(7), 8, 262_144, Some(32)),
            // The card's profile's own row budget of 8, and one of the arm's own.
            (true, Drafting::Mtp.into(), Some(7), 4, 262_144, Some(8)),
            (true, rows5, Some(7), 4, 262_144, Some(5)),
        ] {
            let args = launch_args(&options(sim), arm, 452_161_536);
            let ConfigOutcome::Config(config) = resolve(&args, |_| None).unwrap_or_else(|e| panic!("{args:?}: {e}")) else {
                panic!("{args:?}: no config");
            };
            let config = config.for_family(ModelFamily::Qwen4_35bA3b).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            let s = config.settings();
            assert_eq!((s.model.max_context, s.model.prefill_chunk, s.spec.decode_lanes), (context, 2048, Some(lanes)), "{args:?}");
            assert_eq!(config.speculation.map(|s| s.draft_tokens()), window, "{args:?}");
            assert_eq!(config.draft_rows, rows, "{args:?}");
            if sim {
                let budget = args.iter().position(|a| a == "--vram-budget-bytes").map(|i| args[i + 1].as_str());
                assert_eq!(budget, Some("15317495808"), "the card's 15,004,925,952 less its 139,591,680, plus 452,161,536");
            }
        }
    }

    /// Where a build cannot draft with DFlash2, its refusal names it: the
    /// bench skips the drafter on those words.
    #[test]
    fn a_build_without_dflash2_refuses_it_by_name() {
        let args = launch_args(&options(false), Drafting::Dflash2.into(), 0);
        match resolve(&args, |_| None).map(|outcome| match outcome {
            ConfigOutcome::Config(config) => config.for_family(ModelFamily::Qwen4_35bA3b).map(|_| ()).map_err(|e| e.to_string()),
            _ => Ok(()),
        }) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => assert!(e.to_ascii_lowercase().contains("dflash2"), "{e}"),
            Err(e) => assert!(e.to_string().to_ascii_lowercase().contains("dflash2"), "{e}"),
        }
    }

    /// The server's clock writes what the bench reads.
    #[test]
    fn the_servers_clock_writes_the_marks_the_bench_reads() {
        let start = std::time::Instant::now();
        let mut clock = Clock::new(true);
        clock.lap_at(Part::NgramDisk, start + std::time::Duration::from_millis(3));
        let marks = marks_in(&clock.line("first_token", std::time::Duration::from_secs(1_700_000_000)));
        assert_eq!(marks.len(), 1);
        assert_eq!((marks[0].mark.as_str(), marks[0].unix_us), ("first_token", 1_700_000_000_000_000));
        let names: Vec<&str> = marks[0].parts.keys().map(String::as_str).collect();
        // GitHub #836: `launch` is not a part the clock counts; the line gives
        // it beside the parts, from the GPU's own clock.
        let mut known: Vec<&str> = PARTS.iter().map(|p| p.0).filter(|p| *p != "launch").collect();
        known.sort_unstable();
        assert_eq!(names, known, "every part the server counts is an item of the bench's budget");
        assert!(marks[0].parts["ngram_disk"] >= 2_000, "{:?}", marks[0]);
    }
}
