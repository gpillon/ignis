//! Qwen4-35B-A3B's quality rule on the card (GitHub #804, spec #796): the
//! engine's teacher-forced logits against what the conversion recorded, the
//! only reference there is for a port no other engine runs. On BF16 KV, the
//! oracle format:
//!
//! - the teacher-forced agreement with the quantized reference's argmax, at
//!   least 95%, every mismatch listed;
//! - the top-64 KLD against the original, per domain, on the 2048-token and
//!   the 8192-token windows: at most the quantization's own plus the larger of
//!   0.01 nats and 10%.
//!
//! Machine-local: the artifact, its `references/` and its record in the
//! directory the conversion wrote them to ([`MODEL_DIR`], or
//! `IGNIS_QWEN4_DIR`). Explicit GPU profile (ADR 0006): a missing input is a
//! skip outside it, a failure under it.

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use ignis_artifact::packer::{sidecar_path, QWEN4_35B_A3B_ARTIFACT_FILE_NAME};
use ignis_bench::flash_next::kld::{self, DomainVerdict};
use ignis_bench::flash_next::references::{ConverterRecord, ReferenceSet};
use ignis_bench::flash_next::{g1, run_set, RowSink, SpanLogits};
use ignis_bench::oracle::Fixture;
use ignis_core::flash_next::{EngineOptions, FlashNextEngine};
use ignis_core::{gpu_profile, KvFormat};

const MODEL_DIR: &str = "F:/ai/models/Qwen4-35B-A3B-ignis";

/// The scorers' view of the engine.
struct Engine(FlashNextEngine);

impl SpanLogits for Engine {
    fn vocab(&self) -> usize {
        self.0.vocab()
    }

    fn span_logits(&mut self, tokens: &[u32], sink: &mut RowSink<'_>) -> Result<(), String> {
        self.0.span_logits(tokens, sink)
    }
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its references"]
fn the_engine_holds_to_the_references_the_conversion_recorded() {
    let dir = std::env::var_os("IGNIS_QWEN4_DIR").map_or_else(|| PathBuf::from(MODEL_DIR), PathBuf::from);
    let artifact = dir.join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    let references = dir.join("references");
    let fixture = references.join("g1_qwen4_35b_a3b.json");
    for needed in [&artifact, &fixture, &references.join("test2048").join("manifest.json")] {
        if !needed.exists() {
            gpu_profile::skip_or_fail(&format!("{} does not exist", needed.display()));
            return;
        }
    }
    let work = dir.join("work").join("converter.json");
    let record = ConverterRecord::read(&if work.exists() { work } else { sidecar_path(&artifact) }).unwrap_or_else(|e| panic!("{e}"));
    // 8192-token windows; no decode rounds, so no graphs. Every expert on the
    // card, as the model is served: 14 GiB is above the set of all of them.
    let options = EngineOptions {
        max_context_tokens: 8192,
        kv_format: KvFormat::Bf16,
        expert_cache_bytes: 14 << 30,
        capture_graphs: false,
        ..EngineOptions::default()
    };
    let mut engine = match FlashNextEngine::load_artifact(&artifact, options) {
        Ok(engine) => Engine(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", artifact.display()));
            return;
        }
    };

    let agreement = g1::run(&mut engine, &Fixture::read(&fixture).unwrap_or_else(|e| panic!("{e}"))).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("teacher-forced agreement {:.4}", agreement.overall);
    for result in &agreement.results {
        eprintln!("  {result:?}");
    }
    let mut judged = |set: &str, figures| -> Vec<DomainVerdict> {
        let set = ReferenceSet::read(&references.join(set)).unwrap_or_else(|e| panic!("{e}"));
        let run = run_set(&mut engine, &set, None).unwrap_or_else(|e| panic!("{e}"));
        kld::judge(&run.kld, figures).unwrap_or_else(|e| panic!("{e}"))
    };
    let verdicts = [judged("test2048", &record.kld.quantized), judged("long8192", &record.kld_long8192.q)].concat();
    eprintln!("KLD against the original: engine / quantization-only / limit (top-64 scorer, nats)");
    for v in &verdicts {
        eprintln!("  {:8} {:7} positions  {:.5} / {:.5} / {:.5}", v.domain, v.positions, v.engine, v.quantized, v.limit);
    }
    assert!(agreement.pass, "teacher-forced agreement {:.4} is below 0.95", agreement.overall);
    assert!(verdicts.iter().all(|v| v.pass), "a domain is above its limit");
}
