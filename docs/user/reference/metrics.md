---
title: "Metrics"
description: "Every Prometheus metric ignis-server exports: its name, type, meaning, and when it appears."
sidebar:
  order: 4
  badge:
    text: generated
    variant: note
editUrl: false
---

:::note
Generated from the code by `make docs-reference` (`crates/server/src/user_docs.rs`); an edit here is overwritten, and `cargo test` fails while this page and the code disagree.
:::

The metrics listener (on by default, keyless, on loopback) serves these in the Prometheus text format, and the Playground's Monitor reads the same set at `/ui/metrics` ([Telemetry and metrics](../guides/telemetry.md)). A family marked *always* is in every scrape from the start, zeros included; the others appear once what the last column names has happened, and then stay.

| Metric | Type | Meaning | Exported |
|---|---|---|---|
| `ignis_build_info` | gauge | Constant build identity with value 1. | always |
| `ignis_condition_budget_used_bytes` | gauge | Bytes of the condition prefixes the image model's jobs hold now. | always |
| `ignis_decide_follower_steps_total` | counter | Requests a decision asked after an earlier one of its own, by step (a locate's heads reading, what its found is read from, a reasoned question's read) and by whether the prompt kept for it was claimed, was lost (the step read its whole prompt) or is never kept. | after the first request a decision asks after one of its own |
| `ignis_decision_answer_mass` | histogram | Share of the next-token distribution held by the answers a decision offered: its declared options, and the undetermined option where it carries one. | after the first decision |
| `ignis_decisions_total` | counter | Questions answered by a readout, by typed primitive. | after the first decision |
| `ignis_decoded_tokens_total` | counter | Tokens generated so far, counted as each one is emitted. | always |
| `ignis_expert_bytes_moved_total` | counter | Bytes of expert projections copied host-to-device, misses and prefetches, by phase. | on a Flash-Next load |
| `ignis_expert_cache_hand_back_evictions_total` | counter | Expert projections the hand-backs evicted: each K class's coldest beyond its own slots. | on a Flash-Next load |
| `ignis_expert_cache_hand_back_relocated_bytes_total` | counter | Bytes of expert projections the hand-backs copied out of the staging ring into their classes' own slots, VRAM to VRAM. | on a Flash-Next load |
| `ignis_expert_cache_hand_backs_total` | counter | Times the VRAM expert cache handed the lent staging ring back, before a prefill or an image encode. | on a Flash-Next load |
| `ignis_expert_cache_hits_total` | counter | Selected expert projections already resident in the VRAM expert cache, or staged for their layer, by K class and phase. A load whose cache holds every expert counts none: its slot tables are fixed and no residency step runs. | on a Flash-Next load |
| `ignis_expert_cache_lends_total` | counter | Times the prefill staging ring was lent to the VRAM expert cache. | on a Flash-Next load |
| `ignis_expert_cache_lent_bytes` | gauge | Bytes of the VRAM expert cache's LRU slots lent from the prefill staging ring now, inside ignis_expert_cache_slots{state="capacity"}: 0 while a prefill or an image encode holds the ring. | on a Flash-Next load |
| `ignis_expert_cache_misses_total` | counter | Selected expert projections copied in from the pinned host pool by their own step, by K class and phase. | on a Flash-Next load |
| `ignis_expert_cache_slots` | gauge | VRAM expert cache LRU slots per K class: capacity (the split made at load, which rebalancing moves between classes as the traffic does, the staging ring's lent slots among them while lent), and in use. A pinned hot set's slots are not among them (the load's ignis.runtime.flash_next_pinned_experts event names them). | on a Flash-Next load |
| `ignis_expert_cache_transfers_total` | counter | Extents of the VRAM expert cache rebalancing moved from one K class's pool (the donor) to another's (the recipient), at most one a check; 0 while the cache keeps the split made at load. | on a Flash-Next load |
| `ignis_expert_prefetches_issued_total` | counter | Expert projections copied ahead for the next layer by the router lookahead. | on a Flash-Next load |
| `ignis_expert_prefetches_used_total` | counter | Prefetched expert projections at their first use, whenever it comes. | on a Flash-Next load |
| `ignis_expert_residency_stall_seconds_total` | counter | Device time the expert kernels waited on their step's demand copies (the misses), while rebalancing on a decode round's relocation copy (the experts an extent held when it moved), and while lending on a hand-back's copy of the experts in the lent staging ring, in the prefill phase, before the prefill or image encode it precedes; by phase. A step with none of them adds nothing. | on a Flash-Next load |
| `ignis_generated_tokens_total` | counter | Generated tokens on completed requests. | always |
| `ignis_image_images_total` | counter | Images the image jobs made. | on a server that has seen an image job |
| `ignis_image_job_duration_seconds` | histogram | Image job duration from its turn to its last image, completed jobs only. | on a server that has seen an image job |
| `ignis_image_job_phase_seconds_total` | counter | Seconds the image jobs spent in each phase: waiting for their turn, encoding the condition, denoising, decoding. | on a server that has seen an image job |
| `ignis_image_jobs_total` | counter | Image jobs ended, by outcome. | on a server that has seen an image job |
| `ignis_image_queue_jobs` | gauge | Image jobs waiting for their turn and running (at most one). | on a server that has seen an image job |
| `ignis_kv_cache_evictions_total` | counter | Cumulative host-tier evictions. | always |
| `ignis_kv_disk_bytes` | gauge | The KV-disk tier: its effective budget, and the bytes its files hold. | on a load with the KV-disk tier |
| `ignis_kv_disk_failures_total` | counter | KV-disk writes refused or failed (nothing lost), and files that failed their check on the way back. | on a load with the KV-disk tier |
| `ignis_kv_disk_spills_total` | counter | Live snapshots written to KV-disk, by the tier they came from. | on a load with the KV-disk tier |
| `ignis_kv_page_bytes` | gauge | One KV page's bytes. | always |
| `ignis_kv_pool_pages` | gauge | Pages the KV pool holds. | always |
| `ignis_kv_pool_used_pages` | gauge | KV pool pages reserved by running requests and retained state. | always |
| `ignis_kv_ram_arena_bytes` | gauge | The pinned host KV-RAM arena: what it holds, and what is used of it. | always |
| `ignis_kv_ram_evictions_total` | counter | Live host-tier snapshots dropped from KV-RAM to make room; the request re-prefills from the start. | always |
| `ignis_locates_total` | counter | Locate questions answered, by resolved kind, method, compression and whether they found an answer. | after the first `locate` |
| `ignis_loop_guard_looped_requests_total` | counter | Watched requests with at least one loop. | once the loop guard has watched a request |
| `ignis_loop_guard_loops_total` | counter | Loops the guard saw, by what it did about them. | once the loop guard has watched a request |
| `ignis_loop_guard_min_ratio` | histogram | Lowest loop score each watched request reached. | once the loop guard has watched a request |
| `ignis_loop_guard_rewound_tokens_total` | counter | Generated tokens the guard's rewinds took back. | once the loop guard has watched a request |
| `ignis_loop_guard_watched_requests_total` | counter | Requests the loop guard watched. | once the loop guard has watched a request |
| `ignis_ngram_read_bytes_total` | counter | Bytes of the n-gram reads issued to the artifact file. | on a Flash-Next load |
| `ignis_ngram_reads_total` | counter | Reads issued to the artifact file for n-gram rows the hot-row cache did not hold. | on a Flash-Next load |
| `ignis_ngram_rows_total` | counter | N-gram embedding rows staged for prefill spans and decode rounds, by source: the RAM hot-row cache or the artifact file. | on a Flash-Next load |
| `ignis_prefill_chunks_total` | counter | Prompt chunks of a Flash-Next load's prefill, by how their forward ran: as one captured graph, or launched kernel by kernel (a chunk of a shape no kept exec has, with an image or a rope shift, one a DFlash2 drafter's window keeps rows of, or once a graph failed). | on a Flash-Next load |
| `ignis_prefill_graph_ahead_total` | counter | Prompt chunk graph execs readied ahead, while the card ran the chunk before theirs, by outcome: launched by the next chunk with no capture of its own, or missed (another call came first). | on a Flash-Next load |
| `ignis_prefill_graph_exec_bytes` | gauge | Device memory of the prompt chunk graph execs: what the kept ones are planned to take, their nodes at vram.prefill_graph_node_bytes each and vram.prefill_graph_margin_bytes once, now and at the most since the load, held within the VRAM plan's prefill_graphs line unless one alone passes it. | on a Flash-Next load |
| `ignis_prefill_graph_execs_total` | counter | Prompt chunk graph execs instantiated from a chunk's capture, or updated in place from it (an exec kept per shape). | on a Flash-Next load |
| `ignis_prefill_graph_failures_total` | counter | Prompt chunks whose graph failed: each ran eagerly, and the load's later chunks run eagerly too (ignis.runtime.prefill_graphs_off). | on a Flash-Next load |
| `ignis_prefill_graph_host_seconds_total` | counter | Host time taking a prompt chunk's graph, by part: before its launch, with nothing of the chunk on the card meanwhile, capturing its forward, updating its shape's exec in place, instantiating one; and ahead, readying the next chunk's exec (capture, update or instantiation, upload) while the card runs the chunk before it. | on a Flash-Next load |
| `ignis_prefix_reused_tokens_total` | counter | Cumulative tokens skipped through sibling-prefix reuse. | always |
| `ignis_request_duration_seconds` | histogram | Submission-to-completion latency. | always |
| `ignis_request_ttft_seconds` | histogram | Submission-to-first-token latency. | always |
| `ignis_requests_accepted_total` | counter | Accepted submissions. | always |
| `ignis_requests_cancelled_total` | counter | Accepted requests cancelled before completion. | always |
| `ignis_requests_completed_total` | counter | Completed requests. | always |
| `ignis_requests_rejected_total` | counter | Rejected submissions by fixed reason. | always |
| `ignis_responses_queued_requests` | gauge | Responses WebSocket requests waiting in the server-wide admission queue. | always |
| `ignis_responses_sockets` | gauge | Open Responses API WebSocket connections. | always |
| `ignis_retained_host_bytes` | gauge | The pinned host block holding the host retained slots' images. | always |
| `ignis_retained_host_slots` | gauge | Of the retained slots, those whose images live in the pinned host block. | always |
| `ignis_retained_reused_tokens_total` | counter | Cumulative tokens skipped through retained state, by residency tier. | always |
| `ignis_retained_slot_skips_total` | counter | Publishes and captures that found no retained slot or no tail page. | always |
| `ignis_retained_slots` | gauge | Retained slots this load hands out, and how many hold an image. | always |
| `ignis_retained_state_discards_total` | counter | Retained checkpoints and prefixes discarded from the tier. | always |
| `ignis_retained_state_hits_total` | counter | Retained state a request resumed from, by residency tier. | always |
| `ignis_retained_state_misses_total` | counter | Prefill runs whose first chunk landed with no retained checkpoint, or no retained prefix, matching in the tier (a re-queued request counts again). | always |
| `ignis_retained_state_restores_total` | counter | Retained state restored from the tier: a prompt checkpoint when the first chunk that resumes from it runs (a read given up, or whose request ends before that chunk, counts none), a retained prefix when it is back on the device. | always |
| `ignis_retained_state_spills_total` | counter | Retained checkpoints and prefixes spilled into the tier. | always |
| `ignis_scheduler_requests` | gauge | Current requests by observable scheduler state. | always |
| `ignis_speculative_accepted_tokens_total` | counter | Draft tokens committed. | after the first request that ran speculative verify rounds |
| `ignis_speculative_drafted_tokens_total` | counter | Draft tokens verified. | after the first request that ran speculative verify rounds |
| `ignis_speculative_drafter_info` | gauge | The drafter the loaded model runs, by name (dflash2 or mtp), with value 1; on Qwen4-35B-A3B's DFlash2 a `file` label also names the first 8 bytes of the drafter file's content hash, the hash its saved conversations are stamped with. | on a load that drafts, from its start |
| `ignis_speculative_position_accepted_total` | counter | Verify rounds that committed the draft at the position. | after the first request that ran speculative verify rounds |
| `ignis_speculative_position_drafted_total` | counter | Verify rounds that proposed a draft at the position. | after the first request that ran speculative verify rounds |
| `ignis_speculative_rounds_total` | counter | Verify rounds run. | after the first request that ran speculative verify rounds |
| `ignis_speculative_shape_rounds_total` | counter | Verify rounds run, counted on each lane's rounds, by round shape: base, extended or mixed (a lane of a round of both shapes). | after the first request that ran speculative verify rounds |
| `ignis_speculative_shape_split_rounds_total` | counter | Verify rounds of two lanes or more some but not all of whose lanes asked the extended round shape. | after the first request that ran speculative verify rounds |
| `ignis_speech_audio_seconds_total` | counter | Seconds of audio the completed transcriptions covered. | on a server that has been asked for a transcription |
| `ignis_speech_commit_wait_seconds` | histogram | Wait from a transcription's commit (a batch request's last byte received) to its transcript, completed ones only. | on a server that has been asked for a transcription |
| `ignis_speech_queue_length` | gauge | Batch transcriptions waiting behind the one running. | on a server that has been asked for a transcription |
| `ignis_speech_sessions_open` | gauge | Realtime transcription sessions open. | on a server that has been asked for a transcription |
| `ignis_speech_transcriptions_total` | counter | Transcriptions ended, by executor and outcome. | on a server that has been asked for a transcription |
| `ignis_speed_option_info` | gauge | Each speed option the loaded model takes, with value 1: `option` its field, `value` the value it runs, `state` on where that is the option's faster value, and `source` where it came from (`speed_options` for the switch, `default`, `profile`, `file`, `env`, `flag`, `patch`). | on a load of a model that takes a speed option, from its start |
| `ignis_speed_options_switch` | gauge | The speed options' switch the loaded model was configured with (`speed.options`): 1 on, 0 off. | on a text model's load, from its start |
| `ignis_structured_misses_total` | counter | Sampled tokens of a structured answer or a held tool call the grammar rejected, by type. | once a request held to a grammar (`response_format`, or a held tool's calls) has ended |
| `ignis_structured_repair_seconds` | histogram | Time to repair one rejected token of a structured answer or a held tool call. | once a request held to a grammar (`response_format`, or a held tool's calls) has ended |
| `ignis_structured_repairs_total` | counter | Rejected tokens sampled again under the grammar, by type. | once a request held to a grammar (`response_format`, or a held tool's calls) has ended |
| `ignis_structured_requests_total` | counter | Completed requests held to a grammar, by the response_format type, or tool for a held tool's calls. | once a request held to a grammar (`response_format`, or a held tool's calls) has ended |
| `ignis_thinking_forced_closes_total` | counter | Completed requests whose reasoning block the thinking budget closed. | once the thinking budget has closed a reasoning block |
| `ignis_tokenize_requests_total` | counter | Calls to the counting routes, which never enter the scheduler, by route. | after the first call to a counting route |
| `ignis_tool_call_undeclared_parameters_total` | counter | Tool calls holding a parameter that an object with no additionalProperties does not declare, in a tool the switch model.tool_arguments at held would hold, once per call, valid or not: what held would change, as JSON Schema admits such a parameter. | once the model wrote a tool call, or a strict tool came outside the strict subset |
| `ignis_tool_call_values_split_total` | counter | String values of calls to tools that are not held, from which the parser dropped text after a tag inside them that a held tool's rule, the confirmed close, would have kept in the value. | once the model wrote a tool call, or a strict tool came outside the strict subset |
| `ignis_tool_call_violations_total` | counter | Invalid tool calls by kind of violation, a call once under each kind it has. | once the model wrote a tool call, or a strict tool came outside the strict subset |
| `ignis_tool_calls_total` | counter | Tool call blocks read from the model's output, checked against the tool's parameters: valid, invalid (a violation, or a tool the request did not declare), or dropped (a closed block that did not parse). | once the model wrote a tool call, or a strict tool came outside the strict subset |
| `ignis_tool_strict_outside_subset_total` | counter | Strict tools (strict: true) whose parameters lie outside OpenAI's strict subset, once per request that sends one, counted as it arrives; the 27B then refuses the request with a 400. | once the model wrote a tool call, or a strict tool came outside the strict subset |
| `ignis_vram_budget_bytes` | gauge | The device budget the plan was laid out inside. | always |
| `ignis_vram_reserved_bytes` | gauge | Device bytes this load reserved, by the plan line that reserved them. | always |
