//! ignis-core's CPU-only integration tests in one executable (GitHub #895):
//! each file here was a test binary of its own, which linked the crate and
//! its dependencies once a file; as modules of this one they link once. A
//! new CPU-only test file goes here, with its `mod` line below. A GPU test
//! (`#[ignore]`d) and a test that needs a process of its own (a `tracing`
//! subscriber it installs or captures through, a signal it raises) stay a
//! file of their own in `tests/` (`docs/agents/testing.md`, "Where tests
//! live").

// The shared test support, compiled once for every module here, which
// reads it as `crate::<name>`.
#[path = "../support/draft_oracle.rs"]
mod draft_oracle;
#[path = "../support/routing_traces.rs"]
mod routing_traces;
#[path = "../support/residency_replay.rs"]
mod residency_replay;
#[path = "../support/routing_record.rs"]
mod routing_record;
#[path = "../support/logit_drift.rs"]
mod logit_drift;

/// What the mock charges a KV-RAM blob in the reuse suites' own runs
/// (`prompt_checkpoint`, `kv_ram_spill`, `prefix_reuse`, `retained_prefix`,
/// `retained_slots`, `reuse_boundaries`, `multimodal_scheduling`): one
/// nominal byte. Each suite reads it as `super::sections()`, so
/// `flash_next_reuse` and `qwen4_reuse`, which mount the same suites, charge
/// their own model's image and per-token bytes instead (spec flash-next/05,
/// GitHub #559, #805).
fn sections() -> ignis_core::MockSections {
    ignis_core::MockSections::NOMINAL
}

mod admission_machine;
mod admission_priority;
mod anchored_reading;
mod answer_readout;
mod attention_readout_request;
mod batched_prefill;
mod compute_errors;
mod constrained_run;
mod decision_request;
mod decode_runs;
mod default_max_tokens;
mod drafter_floor;
mod expert_cache_split;
mod expert_format;
mod expert_residency;
mod expert_residency_fixture;
mod expert_residency_load;
mod expert_residency_plan;
mod expert_residency_split_replay;
mod expert_residency_study_replay;
mod first_token;
mod flash_next_reuse;
mod flash_next_vision_companion;
mod forced_literal;
mod grid_label_rectangle;
mod head_map_reading;
mod held_tool_calls;
mod host_tier;
mod hq_kv_fixture_integrity;
mod ignis_model_load;
mod interleaving;
mod kv_disk;
mod kv_disk_bench_replay;
mod kv_disk_write_ahead;
mod kv_ram_spill;
mod kv_ram_windowed_moves;
mod live_moves;
mod locate_fold;
mod locate_reading;
mod locate_readings;
mod locate_renders;
mod multimodal_scheduling;
mod n8_lanes;
mod next_prompt_token;
mod ngram_gather_plan;
mod ngram_hashing;
mod ngram_hot_budget;
mod overtake;
mod pages_only_link;
mod pointing_by_size;
mod prefill_sequence;
mod prefix_reuse;
mod prompt_checkpoint;
mod question_cuts;
mod qwen27b_host_plan;
mod qwen4_nvfp4_load;
mod qwen4_reuse;
mod reasoning_redirect;
mod repair;
mod replay_seams_test_only;
mod request_ids_across_loads;
mod retained_prefix;
mod retained_slots;
mod reuse_boundaries;
mod round_identity_narrowing;
mod routing_recorder;
mod sampled_chain_length;
mod sampled_draft_forced_oracle;
mod sampled_draft_oracle;
mod sampled_draft_price;
mod solo_read;
mod structured_verify_cut;
mod superseded_checkpoint_claim;
mod thinking_budget;
mod verify_logit_drift;
