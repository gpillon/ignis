//! ignis-server's CPU-only integration tests in one executable (GitHub #895):
//! each file here was a test binary of its own, which linked the crate and
//! its dependencies once a file; as modules of this one they link once. A
//! new CPU-only test file goes here, with its `mod` line below. A GPU test
//! (`#[ignore]`d) and a test that needs a process of its own (a `tracing`
//! subscriber it installs or captures through, a signal it raises) stay a
//! file of their own in `tests/` (`docs/agents/testing.md`, "Where tests
//! live").

// The shared test support, compiled once for every module here, which
// reads it as `crate::<name>`.
#[path = "../support/card.rs"]
mod card;
#[path = "../support/contention_sizing.rs"]
mod contention_sizing_support;
#[path = "../support/decide_arms.rs"]
mod decide_arms;
#[path = "../support/entailment.rs"]
mod entailment;
#[path = "../support/failing_prefill.rs"]
mod failing_prefill;
#[path = "../support/harness.rs"]
mod harness;
#[path = "../support/held_tools_corpus.rs"]
mod held_tools_corpus;
#[path = "../support/kv_disk_volume.rs"]
mod kv_disk_volume_support;
#[path = "../support/kv_pool_pins.rs"]
mod kv_pool_pins_support;
#[path = "../support/lanes.rs"]
mod lanes;
#[path = "../support/locate.rs"]
mod locate;
#[path = "../support/locate_floors.rs"]
mod locate_floors_support;
#[path = "../support/mod.rs"]
mod support;
#[path = "../support/model_routes.rs"]
mod routes;
#[path = "../support/plan_budget.rs"]
mod plan_budget_support;
#[path = "../support/png.rs"]
mod png_test_support;
#[path = "../support/qwen4_enlarged_point.rs"]
mod qwen4_enlarged_point_support;
#[path = "../support/reasoning_template.rs"]
mod reasoning_template;
#[path = "../support/repo.rs"]
mod repo;
#[path = "../support/responses.rs"]
mod responses;
#[path = "../support/round_shapes.rs"]
mod round_shapes;
#[path = "../support/switch.rs"]
mod switch_support;

mod api_key_http;
mod card_class_http;
mod checkpoint_lineage;
mod ci_pipeline;
mod config_http;
mod connector_changes_http;
mod connector_decide_http;
mod connector_http;
mod connector_image_http;
mod connector_skill;
mod contention_sizing;
mod cuda_build_recipes;
mod deadlines;
mod decide_entailment_fixture;
mod decide_http;
mod decide_locate_prompt;
mod decide_part_ends;
mod decide_prompt_tail;
mod decide_reasoned_http;
mod decide_reuse_boundaries;
mod decide_wire;
mod decode_runs_http;
mod default_max_tokens_http;
mod docs_workflow;
mod flash_next_grammar_real_tokenizer;
mod flash_next_http;
/// GitHub #994 (#581): structured output's suite over the mock engine with
/// Flash-Next's identity, which serves it from #994 as Qwen4-35B-A3B does.
mod flash_next_structured_output_http;
mod fork_publishing;
mod held_tools_http;

/// The model `held_tools_http`'s servers serve: the 27B where the file is
/// mounted at the root.
fn held_family() -> ignis_core::compute::ModelFamily {
    ignis_core::compute::ModelFamily::Qwen38_27b
}

/// GitHub #1008 (spec #997): the held tools' suite over the mock engine with
/// Qwen4-35B-A3B's identity and call form, its calls between two tokens.
mod qwen4_held_tools_http;
mod idle_unload;
mod image_encoder_input;
mod image_enhancement;
mod images_http;
mod instruction_policies;
mod kv_disk_volume;
mod kv_pool_pins;
mod locate_auto;
mod locate_floors;
mod locate_segments;
mod loop_guard_metrics;
mod machine_local_tests;
mod machine_paths;
mod macos_check_job;
mod media_acquisition;
mod media_budget_reuse;
mod media_omitted_real_template;
mod metrics_http;
mod metrics_structure;
mod model_catalog_http;
mod model_download;
mod model_download_http;
mod model_remove_http;
mod model_switch_http;
mod model_switch_vision;
mod models_list_http;
mod multimodal_boundaries;
mod openai_http;
mod openai_http_content_parts;
mod openai_http_fields;
mod openai_http_media;
mod openai_http_thinking;
mod openai_http_tool_choice;
mod openai_http_tool_definitions;
mod openai_http_toolcalls;
mod openapi_http;
mod parallel_tool_calls_http;
mod plan_budget;
mod playground_http;
mod qwen4_chat_http;
mod qwen4_enlarged_point;
mod qwen4_grammar_real_tokenizer;
mod qwen4_http;
mod qwen4_locate_http;
mod responses_http;
mod responses_real_template;
mod responses_socket;
mod round_shape_near_tie;
mod sampling_http;
mod schema_description_real_template;
mod serve_exit_load;
mod serve_joins_model_thread;
mod serve_on_listener;
mod serve_shutdown_drain;
mod slot_alphabet;
mod solo_widths_proven;
mod speech_diarizer_models;
mod speech_http;
mod speech_realtime;
mod speech_realtime_speakers;
mod speech_realtime_vad;
mod start_load;
mod stdout_is_one_log_stream;
mod structured_output_http;

/// The model `structured_output_http`'s servers serve: the 27B where the
/// file is mounted at the root.
fn structured_family() -> ignis_core::compute::ModelFamily {
    ignis_core::compute::ModelFamily::Qwen38_27b
}

/// GitHub #994 (spec #997): structured output's suite over the mock engine
/// with Qwen4-35B-A3B's identity, which serves it from #994 as the 27B does.
mod qwen4_structured_output_http;
mod tokenize_http;
mod tool_call_checks_http;
mod tool_choice_real_tokenizer;
mod user_docs_reference;
