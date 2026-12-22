//! GPU integration coverage for the production `CudaLeaf` (GitHub #61 /
//! P1-25): the same real artifact + real GPU path as the short prompt of
//! `ignis-core`'s `chunked_prefill_gpu.rs`, but driven through the public
//! `Compute` seam `ignis-server` actually calls — proves the runtime crate's safe wrapper
//! (sequence lifecycle, EOS, max_tokens) works end to end against the real
//! GPU-backed leaf, not just the CPU stub `runtime_compute.rs` exercises.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Arc;

use ignis_artifact::{bind_text_scope_27b, materialize, CudaDevice, FrontendSet, Reader};
use ignis_artifact::machine_path;
use ignis_core::gpu_profile;
use ignis_core::{Compute, DecodeJob, DecodeOutcome, DecodeParams, PrefillJob, RequestId, TokenId};
use ignis_runtime::{CudaLeaf, CudaLeafConfig, Model, RuntimeCompute};

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }
const MAX_GENERATED: usize = 32;

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn the_cuda_leaf_prefills_and_decodes_a_real_prompt_through_the_compute_trait() {
    let path = &artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let frontend = FrontendSet::from_reader(&reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let eos = frontend
        .eos_token_id()
        .unwrap_or_else(|| panic!("qwen3.8-27b generation config must carry eos_token_id"));
    let prompt = frontend
        .tokenizer()
        .encode("In one sentence, what is 2 + 2?")
        .unwrap_or_else(|e| panic!("tokenize prompt: {e}"));
    assert!(!prompt.is_empty());

    let (plan, handles) = bind_text_scope_27b(&reader).unwrap_or_else(|e| panic!("bind: {e}"));
    let mut device = match CudaDevice::create(0) {
        Ok(device) => device,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                return;
            }
            unreachable!();
        }
    };
    let artifact = match materialize(&reader, &plan, &mut device, None) {
        Ok(artifact) => artifact,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("materialize: {e}")) {
                return;
            }
            unreachable!();
        }
    };

    // GitHub #213: KV-RAM is one arena pinned at the load, so a leaf without
    // one refuses every spill. A gibibyte costs this load nothing it notices
    // and keeps a leg that starts spilling from failing for the wrong reason.
    let leaf = CudaLeaf::new(device, reader, artifact, handles, CudaLeafConfig::default())
        .with_kv_ram_arena(1024 * 1024 * 1024)
        .unwrap_or_else(|e| panic!("pin KV-RAM: {e}"));
    let model = Arc::new(
        Model::load(Arc::new(leaf)).unwrap_or_else(|e| panic!("model load: {e:?}")),
    );
    let compute = RuntimeCompute::new(model, eos);
    let params = DecodeParams {
        max_tokens: Some(MAX_GENERATED as u32),
        ..DecodeParams::default()
    };

    // #518: the request served the way the scheduler serves it -- its first
    // token out of the prompt's last job, the first round committing it as
    // its anchor without emitting it -- and the same prompt with every round
    // returning its anchor, as before: the same text either way.
    let serve = |request: RequestId, first_with_the_prefill: bool| -> Vec<TokenId> {
        let outcomes = compute
            .prefill_step(&[PrefillJob {
                checkpoint: None,
                capture_checkpoint: None,
                multimodal: None,
                readout: None,
                request,
                tokens: prompt.clone(),
                context_tokens: 256,
                start_position: 0,
                params,
                shared_prefix: None,
                publish_prefix: None,
                permitted: None,
                attention: None,
                reasoning_close: None,
                drafter_floor: 0,
                next_prompt_token: None,
                checked: false,
            }])
            .unwrap_or_else(|e| panic!("prefill_step: {e}"));
        let mut generated = Vec::new();
        if first_with_the_prefill {
            let first = outcomes[0].emitted.clone().unwrap_or_else(|| panic!("the prompt's last job emits nothing"));
            assert_eq!((first.tokens.len(), first.finish), (1, None), "one token, the request goes on: {first:?}");
            generated.extend(first.tokens);
        }
        for round in 0..MAX_GENERATED {
            let out = compute
                .decode_step(&[DecodeJob {
                    request,
                    lane: 0,
                    params,
                    remaining_tokens: (MAX_GENERATED - generated.len()) as u32,
                    permitted: None,
                    reasoning_close: None,
                    anchor_emitted: first_with_the_prefill && round == 0,
                    emits_draw: false,
                    checked: false,
                }])
                .unwrap_or_else(|e| panic!("decode_step: {e}"));
            let Some(DecodeOutcome { tokens, finish, .. }) = out.into_iter().next() else {
                break;
            };
            if first_with_the_prefill && round == 0 {
                assert!(tokens.is_empty(), "a plain round spends the anchor the prefill emitted: {tokens:?}");
            }
            generated.extend(tokens);
            // A finish: the request hit EOS or its `max_tokens` cap and the
            // adapter already released its leaf sequence.
            if finish.is_some() {
                break;
            }
        }
        compute.release(request);
        generated
    };

    let generated = serve(1, true);
    assert!(
        !generated.is_empty(),
        "the real model must generate at least one token for a real prompt"
    );
    assert!(
        generated.len() <= MAX_GENERATED,
        "decode must stop at max_tokens even without an EOS hit"
    );
    assert_eq!(generated, serve(2, false), "no token twice, none missing");
}
