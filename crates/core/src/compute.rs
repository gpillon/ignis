//! The model topology config (ADR 0001).
//!
//! [`ModelConfig`] describes the shape the forward pass runs against (layer
//! count, per-layer kind (GQA / GDN), head geometry, GDN state dims, the GDN
//! feature layout (q / z / a-b widths), the rotary geometry, FFN width,
//! vocab, block geometry) — a real (artifact) model's config is derived from
//! the container's tensor directory; a synthetic (test) model uses
//! [`ModelConfig::synthetic`].
//!
//! The superseded compute adapter (the flat-C-ABI forward pass, its
//! `Weights`/`HeadWeight`/`Nvfp4Weight` host formats, the CUDA-graph
//! plumbing, and the `CudaCompute` production backend) was deleted by
//! GitHub #39 (ADR 0010): the vendored op-by-op replacement lands under the
//! Phase 1 decomposition (`records-2026-11-27:docs/archive/ROADMAP.md`), starting with the
//! [`crate::scheduler::Compute`] adapter at P1-24 (#60). Until then, the
//! engine drives [`crate::mock::MockCompute`] (ADR 0006).

use crate::hq_ring::{RECENT_KEYS, RING_WORDS, SINK_KEYS};
use crate::kv_format::{KvFormat, KvGeometry};

// ---------------------------------------------------------------------------
// Topology (ADR 0001: the model config the forward pass is parameterized by)
// ---------------------------------------------------------------------------

/// The kind of attention a decoder layer uses (the Qwen 3.8-27B hybrid is a
/// GQA + GDN (Gated DeltaNet linear-attention) mix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// A standard GQA (grouped-query attention) layer. On Flash-Next it is a
    /// QSA layer: the same GQA with the model's [`IndexerGeometry`] in front.
    Gqa,
    /// A GDN (Gated DeltaNet linear-attention, recurrent-state) layer.
    Gdn,
}

/// Which model a topology describes (ADR 0043: two models, one loaded at a
/// time; ADR 0050 adds the image model). It names the program the forward
/// runs; every count and shape is still read off the topology's own fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Qwen 3.8-27B: one residual stream and a dense MLP in every layer. The
    /// synthetic test topology is this program at small dims.
    Qwen38_27b,
    /// Qwen3.8-Flash-Next: four hyper-connection streams, an MoE block in
    /// every layer, QSA layers with an indexer, and the n-gram embedding.
    FlashNext,
    /// Qwen-Image-2.1-Turbo (ADR 0050): a Qwen3-VL text encoder, a diffusion
    /// transformer and a VAE, from its own artifact (spec image-model/01). No
    /// [`ModelConfig`] describes it: that topology is a text model's.
    QwenImage21,
    /// Nemotron 3 Diarization (ADR 0069, spec speech/08): the diarizer, a
    /// Sortformer beside the speech model on the CPU. Its config fields are
    /// the `diarizer` group's; no [`ModelConfig`] describes it.
    Nemotron3Diarization,
    /// Qwen4-35B-A3B (GitHub #800): Flash-Next's architecture at smaller
    /// dimensions, from an artifact of its own ([`Self::runs_flash_next`]).
    Qwen4_35bA3b,
}

/// GitHub #952 (decision F of spec #954): the solo widths a Qwen4-35B-A3B
/// prompt span may take, wider than the served 2,048-token prefill chunk,
/// after the prompt's first span at that chunk, and end on the bits of the
/// served cut, the prompt read in 2,048-token chunks: the last logits and the
/// sequence's state bit for bit, on hq-e8-2b KV under the BF16 dense
/// activations (the hyper-connection mixes at their default, FP8 on compute
/// capability 12, and following them), the FP8 and the INT8 ones, and on
/// BF16 KV (`crates/core/tests/qwen4_solo_widths_gpu.rs`, which holds every one). Each
/// span after the first starts past the attention's dense threshold, as the
/// served cut's do, and on the 2,048-token grid: a span after a reused prefix
/// off that grid is not read. The rungs the adaptive solo width may take
/// (GitHub #946): a width that is not here would answer the same prompt
/// otherwise under another load.
pub const QWEN4_PROVEN_SOLO_WIDTHS: &[u32] = &[4096, 8192, 12_288, 16_384];

/// GitHub #946: the grid [`QWEN4_PROVEN_SOLO_WIDTHS`] are proven on, the
/// served chunk their prompts' first span was read at: a span wider than the
/// prefill chunk starts at a positive multiple of it, past the attention's
/// dense threshold and where the proof's spans start
/// (`crate::solo_read::SoloRead::grid`).
pub const QWEN4_PROVEN_SOLO_GRID: u32 = 2048;

/// GitHub #952: those of [`QWEN4_PROVEN_SOLO_WIDTHS`] proven for the
/// prompt's first span too, a read that starts at the solo width at the
/// prompt's first token, as a fixed solo width reads it, on hq-e8-2b KV, the
/// served format, on the same routes. A wider
/// first span selects blocks for the rows before the attention's dense
/// threshold, which the served cut's first chunk reads densely; on hq-e8-2b
/// a prompt row attends on one kernel either way, read as a decode row
/// (#891), while on BF16 KV a dense call and a selecting one attend on two.
/// There every one of these widths moves the bits from its first span's end
/// (measured 2026-12-11 on the trellis file: 4,096 at position 4,096, 215,447
/// of the last logits; 16,384 at 16,384, 227,811), so a BF16 KV load keeps
/// the served cut's bits only with its first span at the chunk. Every one of
/// them, today.
pub const QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B: &[u32] = QWEN4_PROVEN_SOLO_WIDTHS;

/// What a model produces (ADR 0050, `GLOSSARY.md`): a **text model** tokens,
/// an **image model** pixels. Above the [`ModelFamily`]: every family is of
/// one kind, and a server route serves one kind — a request of the other is
/// refused, or switches models (spec image-model/05).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// The 27B and Flash-Next: an engine, lanes, a KV pool.
    Text,
    /// The image model: an image runner and its job queue.
    Image,
    /// The speech model (ADR 0067, spec speech/02): audio in, its transcript
    /// out, on the CPU, loaded beside the active model and never switched to.
    Speech,
    /// The diarizer (ADR 0069, spec speech/08): audio in, who spoke when out,
    /// never what was said; beside the speech model, on the CPU.
    Diarizer,
}

impl ModelKind {
    /// The kind as the API names it: `text`, `image` or `speech`.
    pub fn as_str(self) -> &'static str {
        match self {
            ModelKind::Text => "text",
            ModelKind::Image => "image",
            ModelKind::Speech => "speech",
            ModelKind::Diarizer => "diarizer",
        }
    }
}

/// Flash-Next's mixture-of-experts block, one per layer: the router picks
/// `experts_per_token` of `num_experts` routed SwiGLU experts, and the shared
/// expert runs for every token behind a sigmoid gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeGeometry {
    pub num_experts: u64,
    pub experts_per_token: u64,
    /// A routed expert's intermediate width (`moe_intermediate_size`).
    pub expert_intermediate: u64,
    /// The shared expert's intermediate width
    /// (`shared_expert_intermediate_size`).
    pub shared_expert_intermediate: u64,
}

impl MoeGeometry {
    /// The rows of an expert's fused gate/up projection (gate, then up).
    pub fn expert_gate_up_rows(&self) -> u64 {
        2 * self.expert_intermediate
    }
}

/// Flash-Next's hyper-connections: `streams` residual streams of `hidden`
/// per token. Each sublayer reads a learned mix of them through a rank-`rank`
/// sigmoid gate and writes back through a gated residual (`hc_count`,
/// `hc_lowrank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperConnections {
    pub streams: u64,
    pub rank: u64,
}

/// The QSA indexer in front of every Flash-Next attention layer: `heads`
/// query heads of `head_dim` score blocks of `compress_ratio` keys of one
/// compressed key head, and the top `budget / compress_ratio` blocks plus the
/// incomplete tail are what the attention reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerGeometry {
    pub heads: u64,
    pub head_dim: u64,
    pub kv_heads: u64,
    pub compress_ratio: u64,
    /// The most tokens selected from complete blocks per query.
    pub budget: u64,
}

impl IndexerGeometry {
    /// Blocks selected per query (`block_topk` in the modeling code).
    pub fn block_top_k(&self) -> u64 {
        self.budget / self.compress_ratio
    }

    /// The most visible tokens for which attention is still dense: every
    /// complete block is selected while `floor(V / compress_ratio) <=
    /// block_top_k`, and the incomplete tail always is.
    pub fn dense_threshold(&self) -> u64 {
        self.block_top_k() * self.compress_ratio + self.compress_ratio - 1
    }

    /// The rows of the indexer's fused query/key projection
    /// (`index_qk_proj`): the query heads, then the key head.
    pub fn qk_projection_rows(&self) -> u64 {
        (self.heads + self.kv_heads) * self.head_dim
    }
}

/// Flash-Next's hashed n-gram embedding (the checkpoint's PLE layer): each
/// token's 2-grams and 3-grams hash to `heads()` rows of `head_dim()` in the
/// n-gram table, concatenated to `embed_dim`, gated per stream and passed
/// through a dilated causal conv before `layer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramGeometry {
    /// The longest n-gram hashed (`ngram_size`).
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    /// The concatenated embedding width (`ple_embed_dim`).
    pub embed_dim: u64,
    /// The dilated conv's kernel width (`ple_conv_kernel_size`).
    pub conv_kernel: u64,
    /// The decoder layer (0-based) whose input the embedding is added to.
    pub layer: usize,
    /// Each head's table size is a prime above this (`ngram_vocab_size_base`).
    pub vocab_size_base: u64,
    /// The table's row count is padded to a multiple of this
    /// (`make_ngram_vocab_size_divisible_by`).
    pub vocab_divisor: u64,
    /// The checkpoint stores the table in this many parts
    /// (`split_ngram_parts`).
    pub split_parts: u64,
    /// The seed the hash multipliers are drawn from (`seed`).
    pub seed: u64,
    /// The token that ends a segment: no n-gram reaches back across it.
    pub eos_token_id: u32,
}

impl NgramGeometry {
    /// Hashed heads per token: `heads_per_ngram` for each n-gram size from 2
    /// to `ngram_size`.
    pub fn heads(&self) -> u64 {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// One head's row width: the embedding split evenly over the heads.
    pub fn head_dim(&self) -> u64 {
        self.embed_dim / self.heads()
    }

    /// One table row as stored: 4-bit weights, then a BF16 scale per 32.
    pub fn row_bytes(&self) -> u64 {
        self.head_dim() / 2 + self.head_dim() / 32 * 2
    }

    /// One token's table rows, a row per head: what the host stages for it.
    pub fn token_bytes(&self) -> u64 {
        self.heads() * self.row_bytes()
    }

    /// The previous tokens a token's n-grams read.
    pub fn context_tokens(&self) -> u64 {
        self.ngram_size - 1
    }

    /// The conv's dilation, which the checkpoint ties to the n-gram size.
    pub fn conv_dilation(&self) -> u64 {
        self.ngram_size
    }

    /// The past positions the dilated conv reads: `(kernel - 1) * dilation`.
    pub fn conv_state_tokens(&self) -> u64 {
        (self.conv_kernel - 1) * self.conv_dilation()
    }
}

/// The model topology the forward pass is parameterized by (ADR 0001).
///
/// A real (artifact) model's config is derived from the container's tensor
/// directory (the per-layer shapes); a synthetic (test) model uses
/// [`ModelConfig::synthetic`].
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// The model this topology describes (ADR 0043).
    pub family: ModelFamily,
    /// The number of decoder layers (in order).
    pub num_layers: usize,
    /// Each layer's kind (GQA / GDN). Must have length `num_layers`.
    pub layer_kinds: Vec<LayerKind>,
    /// The residual-stream width (hidden dim).
    pub hidden: u64,
    /// The vocabulary size (the `lm_head` output dim; token ids in
    /// `[0, vocab)`).
    pub vocab: u64,
    /// GQA query heads.
    pub num_q_heads: u64,
    /// GQA KV heads (`num_q_heads` is a multiple of this — the GQA group).
    pub num_kv_heads: u64,
    /// Per-head dim.
    pub head_dim: u64,
    /// GDN recurrent-state row dim (d_v).
    pub gdn_state_rows: u64,
    /// GDN recurrent-state column dim (d_k). The GDN step's feature dim is
    /// `state_cols + state_rows + 2` (k, v, gate, beta).
    pub gdn_state_cols: u64,
    /// The GDN layer count: one conv + recurrent state per GDN layer. Not
    /// the GDN value-head count ([`ModelConfig::gdn_value_heads`]); the two
    /// are equal on the 27B (48) and differ on Flash-Next (36 and 48).
    pub gdn_num_layers: u64,
    /// The GDN input-projection `q` rows (the GDN feature's query part,
    /// before the k / v parts — `0` for a model without a separate GDN q
    /// part; the Qwen 3.8-27B real model's `gdn/query_key_value_z` is
    /// q 2048 + k 2048 + v 6144 + z 6144 = 16 384 rows, A3 / #30).
    pub gdn_q_width: u64,
    /// The GDN input-projection `z` (output-gate) rows (the rows that
    /// bypass the causal conv and gate the state readout; `0` for a model
    /// without a z part).
    pub gdn_z_width: u64,
    /// The GDN a/b (gate / beta) projection width (`gdn/a_b_projection`,
    /// a bf16 GEMM: the first half is the gate `a`, the second half the
    /// beta `b` — `0` = no a/b projection, the step's g / beta are 0;
    /// the Qwen 3.8-27B real model is 96 = 48 a + 48 b, A3 / #30).
    pub gdn_ab_width: u64,
    /// The GDN recurrence's value-head count (`gdn_state_rows /
    /// gdn_head_dim`; the sequence-state pool's per-layer slot is this many
    /// `gdn_head_dim x gdn_head_dim` fp32 matrices, GitHub #55).
    pub gdn_value_heads: u64,
    /// The GDN recurrence's per-head state dimension — square (the
    /// reference's state matrix is `gdn_head_dim x gdn_head_dim` per value
    /// head: `value_head_dim == key_head_dim`, GitHub #55).
    pub gdn_head_dim: u64,
    /// The GDN causal conv's kernel width (`linear_conv_kernel_dim`): the
    /// conv keeps `gdn_conv_kernel - 1` past taps per channel.
    pub gdn_conv_kernel: u64,
    /// The GQA RoPE rotary dim (of `head_dim` — the first `rotary_dim`
    /// dims of each q / k head are rotated; `rotary_dim / 2` pairs,
    /// GitHub #28).
    pub rotary_dim: u64,
    /// The RoPE base θ (the `inv_freq[pair] = θ^(-2·pair/rotary_dim)`
    /// table — the Qwen 3.8-27B GQA geometry θ = 1e7).
    pub rope_theta: f64,
    /// The positions the model is trained over: past them a context needs a
    /// scaled rotary table ([`crate::RopeSetting::resolve`]).
    pub trained_positions: u32,
    /// The FFN (gated-SiLU) intermediate width. 0 for a model with no dense
    /// MLP (Flash-Next: its MLP is [`ModelConfig::moe`]).
    pub ffn_intermediate: u64,
    /// The paged KV block size (keys per block).
    pub block_size: u64,
    /// The paged KV block count per request (capacity = block_size *
    /// num_blocks keys).
    pub num_blocks: u64,
    /// The RMSNorm epsilon of every norm in the text model.
    pub rms_norm_eps: f32,
    /// The MoE block of every layer; `None` for a dense MLP.
    pub moe: Option<MoeGeometry>,
    /// The hyper-connection streams; `None` for a single residual stream.
    pub hyper_connections: Option<HyperConnections>,
    /// The QSA indexer of every attention layer; `None` for plain GQA.
    pub indexer: Option<IndexerGeometry>,
    /// The hashed n-gram embedding; `None` for a model without one.
    pub ngram: Option<NgramGeometry>,
}

impl ModelConfig {
    /// The GQA query/output width (`num_q_heads * head_dim`).
    pub fn gqa_width(&self) -> u64 {
        self.num_q_heads * self.head_dim
    }

    /// The GQA key/value width (`num_kv_heads * head_dim`).
    pub fn gqa_kv_width(&self) -> u64 {
        self.num_kv_heads * self.head_dim
    }

    /// The GDN step's feature dim (`state_cols + state_rows + 2`).
    pub fn gdn_state_dim(&self) -> u64 {
        self.gdn_state_cols + self.gdn_state_rows + 2
    }

    /// The GDN state matrix width (`state_rows * state_cols`).
    pub fn gdn_state_mat(&self) -> u64 {
        self.gdn_state_rows * self.gdn_state_cols
    }

    /// The GDN input-projection GEMM width (`m` = the GDN feature rows:
    /// the q / k / v / z parts — `gdn_q_width + state_cols + state_rows +
    /// gdn_z_width`; the artifact's `gdn/query_key_value_z` tensor is
    /// exactly this wide, A3 / #30).
    pub fn gdn_in_proj_m(&self) -> u64 {
        self.gdn_q_width + self.gdn_state_cols + self.gdn_state_rows + self.gdn_z_width
    }

    /// The GDN causal-conv channel count (the conv'd q / k / v part of the
    /// input projection — `gdn_q_width + state_cols + state_rows`; the
    /// z rows bypass the conv, A3 / #30).
    pub fn gdn_conv_channels(&self) -> u64 {
        self.gdn_q_width + self.gdn_state_cols + self.gdn_state_rows
    }

    /// The GDN state readout GEMM input dim (`k` = the per-token readout
    /// width `state_rows` — the artifact's `gdn/output` tensor is
    /// `[hidden][state_rows]`, A3 / #30).
    pub fn gdn_readout_k(&self) -> u64 {
        self.gdn_state_rows
    }

    /// The GQA RoPE inverse-frequency pair count (`rotary_dim / 2`).
    pub fn rope_pairs(&self) -> u64 {
        self.rotary_dim / 2
    }

    /// The attention layers (GQA, or QSA on Flash-Next): each keeps its own
    /// paged K/V.
    pub fn attention_layer_count(&self) -> usize {
        self.layer_kinds.iter().filter(|&&kind| kind == LayerKind::Gqa).count()
    }

    /// The GDN layers: each keeps its own conv taps and recurrent state.
    pub fn gdn_layer_count(&self) -> usize {
        self.layer_kinds.iter().filter(|&&kind| kind == LayerKind::Gdn).count()
    }

    /// The paged-KV geometry this topology's attention layers store.
    pub fn kv_geometry(&self) -> KvGeometry {
        KvGeometry {
            gqa_layers: self.attention_layer_count() as u32,
            num_kv_heads: self.num_kv_heads as u32,
            head_dim: self.head_dim as u32,
        }
    }

    /// Residual streams per token: the hyper-connection count, or 1.
    pub fn residual_streams(&self) -> u64 {
        self.hyper_connections.map_or(1, |hyper| hyper.streams)
    }

    /// The residual's features per token across every stream.
    pub fn residual_width(&self) -> u64 {
        self.residual_streams() * self.hidden
    }

    /// The BF16 residual's bytes per token.
    pub fn residual_bytes_per_token(&self) -> u64 {
        self.residual_width() * 2
    }

    /// The indexer's compressed BF16 keys per sequence-token across every
    /// attention layer: one key of `kv_heads * head_dim` per
    /// `compress_ratio` tokens. 0 without an indexer.
    pub fn indexer_bytes_per_token(&self) -> u64 {
        self.indexer.map_or(0, |indexer| {
            self.attention_layer_count() as u64 * indexer.kv_heads * indexer.head_dim * 2
                / indexer.compress_ratio
        })
    }

    /// The indexer's raw keys of a sequence's incomplete block: the
    /// checkpoint pools a block once its `compress_ratio` keys exist, so up
    /// to `compress_ratio - 1` raw BF16 keys wait in every attention layer.
    /// Per sequence, not per token. 0 without an indexer.
    pub fn indexer_tail_bytes(&self) -> u64 {
        self.indexer.map_or(0, |indexer| {
            self.attention_layer_count() as u64
                * (indexer.compress_ratio - 1)
                * indexer.kv_heads
                * indexer.head_dim
                * 2
        })
    }

    /// The n-gram embedding's dilated-conv state per lane: its past
    /// positions of the BF16 PLE output, one channel per residual feature.
    /// 0 without an n-gram embedding.
    pub fn ngram_conv_state_bytes(&self) -> u64 {
        self.ngram
            .map_or(0, |ngram| ngram.conv_state_tokens() * self.residual_width() * 2)
    }

    /// The mutable state a sequence holds whatever its length, under
    /// `kv_format` (spec flash-next/05): what a lane, a retained slot and a
    /// snapshot blob carry beside the KV pages.
    pub fn state_image(&self, kv_format: KvFormat) -> StateImage {
        let gdn_layers = self.gdn_layer_count() as u64;
        let attention_layers = self.attention_layer_count() as u64;
        let hq_residual_window = match kv_format {
            KvFormat::Bf16 => 0,
            KvFormat::HqE8_2b => {
                2 * attention_layers * (SINK_KEYS + RECENT_KEYS) * self.num_kv_heads * self.head_dim * 2
                    + RING_WORDS as u64 * 4
            }
        };
        StateImage {
            gdn_recurrent: gdn_layers * self.gdn_value_heads * self.gdn_head_dim * self.gdn_head_dim * 4,
            gdn_conv_taps: gdn_layers * self.gdn_conv_channels() * (self.gdn_conv_kernel - 1) * 2,
            ngram_conv_state: self.ngram_conv_state_bytes(),
            indexer_tail: self.indexer_tail_bytes(),
            hq_residual_window,
            penalty_counts: self.vocab * 4,
        }
    }

    /// The sections a sequence holds per token under `kv_format`, in pages
    /// shared by refcount (spec flash-next/05).
    pub fn paged_sections(&self, kv_format: KvFormat) -> PagedSections {
        PagedSections {
            kv_per_token: kv_format.bytes_per_token(self.kv_geometry()),
            indexer_keys_per_token: self.indexer_bytes_per_token(),
        }
    }

    /// A small, fast synthetic topology for CPU tests (one GDN + one GQA
    /// layer, small dims, a small paged KV) — exercises every geometry
    /// derivation with a deterministic synthetic model.
    pub fn synthetic() -> Self {
        Self {
            family: ModelFamily::Qwen38_27b,
            num_layers: 2,
            layer_kinds: vec![LayerKind::Gdn, LayerKind::Gqa],
            hidden: 64,
            vocab: 256,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            gdn_state_rows: 16,
            gdn_state_cols: 8,
            gdn_num_layers: 1,
            // The synthetic model has no separate GDN q / z / a-b parts
            // (the input projection is the k / v / g / beta feature
            // directly — the `gdn_state_dim` layout, A3 / #30).
            gdn_q_width: 0,
            gdn_z_width: 0,
            gdn_ab_width: 0,
            // 2 value heads x 8-wide state == gdn_state_rows (16); square
            // state, so key_head_dim is the same 8.
            gdn_value_heads: 2,
            gdn_head_dim: 8,
            gdn_conv_kernel: 4,
            rotary_dim: 8,
            rope_theta: 1e7,
            trained_positions: ModelFamily::Qwen38_27b.trained_positions(),
            ffn_intermediate: 32,
            block_size: 4,
            num_blocks: 8,
            rms_norm_eps: 1e-6,
            moe: None,
            hyper_connections: None,
            indexer: None,
            ngram: None,
        }
    }

    /// The real Qwen 3.8-27B topology (the v1 specialization, GLOSSARY.md: one
    /// model family, one GPU class). The layer pattern + head geometry are
    /// the model constants (ignis is specialized for Qwen 3.8-27B).
    pub fn qwen38_27b() -> Self {
        let num_layers: usize = 64;
        // Layer `i` is GQA (full attention) exactly when `(i + 1) % 4 == 0`
        // (16 GQA + 48 GDN linear-attention layers).
        let layer_kinds: Vec<LayerKind> = (0..num_layers)
            .map(|i| if (i + 1) % 4 == 0 { LayerKind::Gqa } else { LayerKind::Gdn })
            .collect();
        Self {
            family: ModelFamily::Qwen38_27b,
            num_layers,
            layer_kinds,
            hidden: 5120,
            vocab: 248_320,
            num_q_heads: 24,
            num_kv_heads: 4,
            head_dim: 256,
            // GDN recurrent state: 48 V heads x 128 (rows) by 16 Q/K heads x 128
            // (cols). `gdn_num_layers` = the 48 GDN layers.
            gdn_state_rows: 6144,
            gdn_state_cols: 2048,
            gdn_num_layers: 48,
            // The GDN input projection's `gdn/query_key_value_z` layout
            // (the artifact's directory, A1 inventory, A3 / #30): q 2048
            // + k 2048 + v 6144 + z 6144 = 16 384 rows — the causal conv
            // covers the first 10 240 channels (q / k / v), the z rows
            // bypass it. The a/b (gate / beta) projection is 96 rows
            // (`gdn/a_b_projection`: 48 gate + 48 beta, one per v-head).
            gdn_q_width: 2048,
            gdn_z_width: 6144,
            gdn_ab_width: 96,
            // 48 value heads x 128-wide state == gdn_state_rows (6144);
            // square state (the reference's recurrence is 128x128 per
            // head, A3 / #30 / GitHub #55), so key_head_dim is the same
            // 128.
            gdn_value_heads: 48,
            gdn_head_dim: 128,
            gdn_conv_kernel: 4,
            // The GQA RoPE geometry (GitHub #28): the split-half NeoX
            // rotary of `rotary_dim` = 64 of `head_dim` = 256 (32 pairs),
            // base θ = 1e7 (the reference's `rope_linear_frequencies`
            // table).
            rotary_dim: 64,
            rope_theta: 1e7,
            trained_positions: ModelFamily::Qwen38_27b.trained_positions(),
            ffn_intermediate: 17_408,
            // Paged KV: 64-token pages (the reference P=64 granularity); 4096
            // blocks per request (the 262k context envelope, design §2).
            block_size: 64,
            num_blocks: 4096,
            // The Qwen 3.8-27B text config's RMSNorm epsilon (the reference's
            // `TextConfig::rms_epsilon`, `qwen3_6_27b/impl/config.h`).
            rms_norm_eps: 1e-6,
            moe: None,
            hyper_connections: None,
            indexer: None,
            ngram: None,
        }
    }

    /// The Qwen3.8-Flash-Next topology (ADR 0043), every number from the
    /// checkpoint's text config (`Qwen/Qwen3.8-Flash-Next` revision
    /// `de4b8e4d43b917e7706784d8bb445c9af86a3540`, `config.json`
    /// `text_config`).
    pub fn qwen38_flash_next() -> Self {
        let num_layers: usize = 48;
        // `layer_types`: `full_attention` exactly when `(i + 1) %
        // full_attention_interval == 0` (interval 4): 12 QSA + 36 GDN layers.
        let layer_kinds: Vec<LayerKind> = (0..num_layers)
            .map(|i| if (i + 1) % 4 == 0 { LayerKind::Gqa } else { LayerKind::Gdn })
            .collect();
        Self {
            family: ModelFamily::FlashNext,
            num_layers,
            layer_kinds,
            hidden: 2560,
            vocab: 248_320,
            num_q_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            // GDN: 48 value heads x 128 (rows) by 16 key heads x 128 (cols),
            // the 27B's head geometry at hidden 2560 (`linear_num_value_heads`,
            // `linear_num_key_heads`, `linear_*_head_dim`).
            gdn_state_rows: 6144,
            gdn_state_cols: 2048,
            gdn_num_layers: 36,
            // `in_proj_qkv` is q 2048 + k 2048 + v 6144 (the conv'd part),
            // `in_proj_z` 6144, `in_proj_a` and `in_proj_b` 48 each.
            gdn_q_width: 2048,
            gdn_z_width: 6144,
            gdn_ab_width: 96,
            gdn_value_heads: 48,
            gdn_head_dim: 128,
            gdn_conv_kernel: 4,
            // `partial_rotary_factor` 0.25 of `head_dim` 256. The config's
            // interleaved M-RoPE sections (11, 11, 10 pairs) rotate one text
            // position on all three axes, which is the 1-D table.
            rotary_dim: 64,
            rope_theta: 1e7,
            trained_positions: ModelFamily::FlashNext.trained_positions(),
            ffn_intermediate: 0,
            // Paged KV: 64-token pages, 4096 per request for the checkpoint's
            // 262,144 `max_position_embeddings`.
            block_size: 64,
            num_blocks: 4096,
            rms_norm_eps: 1e-6,
            moe: Some(MoeGeometry {
                num_experts: 512,
                experts_per_token: 10,
                expert_intermediate: 640,
                shared_expert_intermediate: 640,
            }),
            hyper_connections: Some(HyperConnections { streams: 4, rank: 320 }),
            indexer: Some(IndexerGeometry {
                heads: 4,
                head_dim: 128,
                kv_heads: 1,
                compress_ratio: 4,
                budget: 2048,
            }),
            ngram: Some(NgramGeometry {
                ngram_size: 3,
                heads_per_ngram: 8,
                embed_dim: 2560,
                conv_kernel: 4,
                // `ple_layer_ids` [2] is one-indexed: the modeling code puts
                // the PLE layer in decoder layer `i` when `i + 1` is listed.
                layer: 2 - 1,
                vocab_size_base: 20_000_000,
                vocab_divisor: 128,
                split_parts: 128,
                // Not in `text_config`: the config class's default.
                seed: 1234,
                eos_token_id: 248_044,
            }),
        }
    }

    /// The topology of `family`, a model Flash-Next's program runs
    /// ([`ModelFamily::runs_flash_next`]), of geometry `g`, the model's own
    /// numbers throughout (a load's are `FlashNextGeometry::of` its
    /// container's). A reduced fixture geometry gives a reduced topology of
    /// the same program.
    pub fn flash_next_from(family: ModelFamily, g: &ignis_artifact::flash_next::FlashNextGeometry) -> Self {
        let layer_kinds: Vec<LayerKind> = (0..g.layers)
            .map(|i| if g.is_attention_layer(i) { LayerKind::Gqa } else { LayerKind::Gdn })
            .collect();
        let gdn_layers = layer_kinds.iter().filter(|&&kind| kind == LayerKind::Gdn).count() as u64;
        let key_width = g.gdn_key_heads * g.gdn_head_dim;
        let value_width = g.gdn_value_heads * g.gdn_head_dim;
        Self {
            family,
            num_layers: g.layers,
            layer_kinds,
            hidden: g.hidden,
            vocab: g.vocab,
            num_q_heads: g.attention_heads,
            num_kv_heads: g.kv_heads,
            head_dim: g.head_dim,
            gdn_state_rows: value_width,
            gdn_state_cols: key_width,
            gdn_num_layers: gdn_layers,
            gdn_q_width: key_width,
            gdn_z_width: value_width,
            gdn_ab_width: 2 * g.gdn_value_heads,
            gdn_value_heads: g.gdn_value_heads,
            gdn_head_dim: g.gdn_head_dim,
            gdn_conv_kernel: g.conv_kernel,
            rotary_dim: g.rotary_dim,
            rope_theta: g.rope_theta,
            trained_positions: g.trained_positions,
            ffn_intermediate: 0,
            // Paged KV: 64-token pages, a request's over the trained positions.
            block_size: 64,
            num_blocks: u64::from(g.trained_positions) / 64,
            rms_norm_eps: g.rms_norm_eps,
            moe: Some(MoeGeometry {
                num_experts: g.experts,
                experts_per_token: g.experts_per_token,
                expert_intermediate: g.expert_intermediate,
                shared_expert_intermediate: g.shared_intermediate,
            }),
            hyper_connections: Some(HyperConnections { streams: g.hc_streams, rank: g.hc_rank }),
            indexer: Some(IndexerGeometry {
                heads: g.indexer_heads,
                head_dim: g.indexer_head_dim,
                kv_heads: g.indexer_kv_heads,
                compress_ratio: g.indexer_compress_ratio,
                budget: g.indexer_budget,
            }),
            ngram: Some(NgramGeometry {
                ngram_size: g.ngram_size,
                heads_per_ngram: g.heads_per_ngram,
                embed_dim: g.ple_embed_dim(),
                conv_kernel: g.ple_conv_kernel,
                layer: g.ple_layer,
                vocab_size_base: g.ngram_vocab_base,
                vocab_divisor: g.ngram_vocab_divisor,
                split_parts: g.ngram_parts,
                seed: g.ngram_seed,
                eos_token_id: g.eos_token_id,
            }),
        }
    }

    /// [`ModelConfig::flash_next_from`] for a load: refused, naming the
    /// dimension as the model's config does, where this build cannot run the
    /// model or its options were resolved for another -- the expert sizes the
    /// kernels are built for ([`EXPERT_SIZES`]), and the trained positions
    /// `auto` rope scaling was decided against
    /// ([`ModelFamily::trained_positions`]). The attention and GDN layouts
    /// are the leaf's to refuse (`program.cu`'s `geometry_refusal`).
    pub fn flash_next_to_load(
        family: ModelFamily,
        g: &ignis_artifact::flash_next::FlashNextGeometry,
    ) -> Result<Self, String> {
        let model = ExpertSizes {
            hidden: g.hidden,
            experts: g.experts,
            experts_per_token: g.experts_per_token,
            intermediate: g.expert_intermediate,
            shared_intermediate: g.shared_intermediate,
        };
        let differs = |built: &ExpertSizes| -> Vec<String> {
            model
                .named()
                .into_iter()
                .zip(built.named())
                .filter(|((_, has), (_, runs))| has != runs)
                .map(|((name, has), (_, runs))| format!("{name} is {has} and this build's expert kernels run {runs}"))
                .collect()
        };
        // The nearest set's differences: what would have to change to run it.
        let refused = EXPERT_SIZES.iter().map(differs).min_by_key(Vec::len).expect("a set of expert sizes");
        if !refused.is_empty() {
            return Err(format!("the model cannot run on this build: {}", refused.join("; ")));
        }
        let trained = family.trained_positions();
        if g.trained_positions != trained {
            return Err(format!(
                "the model's max_position_embeddings is {}, and this server decides the rope scaling for the {trained} of {}",
                g.trained_positions,
                family.name()
            ));
        }
        Ok(Self::flash_next_from(family, g))
    }
}

/// The sizes of a Flash-Next model's MoE block the expert kernels are built
/// for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExpertSizes {
    hidden: u64,
    experts: u64,
    experts_per_token: u64,
    intermediate: u64,
    shared_intermediate: u64,
}

impl ExpertSizes {
    /// Each size under the name the model's config gives it.
    fn named(&self) -> [(&'static str, u64); 5] {
        [
            ("hidden_size", self.hidden),
            ("num_experts", self.experts),
            ("num_experts_per_tok", self.experts_per_token),
            ("moe_intermediate_size", self.intermediate),
            ("shared_expert_intermediate_size", self.shared_intermediate),
        ]
    }
}

/// Every set of expert sizes this build's kernels run
/// (`kernel/include/ignis_moe.h`): one per model they are built for.
const EXPERT_SIZES: &[ExpertSizes] = &[
    ExpertSizes { hidden: 2560, experts: 512, experts_per_token: 10, intermediate: 640, shared_intermediate: 640 },
    ExpertSizes { hidden: 2048, experts: 256, experts_per_token: 8, intermediate: 512, shared_intermediate: 512 },
];

// ---------------------------------------------------------------------------
// A sequence's state, section by section (ADR 0024)
// ---------------------------------------------------------------------------

/// Where every section of a slot starts: a multiple of this
/// (`kIgnisSeqSectionAlign`), so a host-to-device copy of a section never
/// starts mid-word.
pub const STATE_SECTION_ALIGN: u64 = 256;

/// A sequence's mutable state image (ADR 0024, spec flash-next/05): the
/// sections a second sequence must copy rather than share, which a lane, a
/// retained slot and a snapshot blob hold whatever the prompt length. Each
/// is derived from the topology, so no section of one model's size reaches
/// the other's.
///
/// Two things that travel with a sequence are not here. The drafter's
/// window is a load option (speculation), not topology: the 27B's image with
/// DFlash2 is this plus the window. The position and last token are the
/// leaf's progress scalars, a few hundred bytes kept beside a slot, not in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateImage {
    /// Every GDN layer's recurrent state: `gdn_value_heads` fp32 square
    /// matrices of `gdn_head_dim`.
    pub gdn_recurrent: u64,
    /// Every GDN layer's causal-conv taps: the last `gdn_conv_kernel - 1`
    /// BF16 inputs of each conv channel.
    pub gdn_conv_taps: u64,
    /// The n-gram embedding's conv input columns
    /// ([`ModelConfig::ngram_conv_state_bytes`]); 0 without one.
    pub ngram_conv_state: u64,
    /// The indexer's raw keys of the incomplete compression block
    /// ([`ModelConfig::indexer_tail_bytes`]): per slot, not in a page; 0
    /// without an indexer.
    pub indexer_tail: u64,
    /// The hq-e8-2b residual window: every attention layer's exact sink and
    /// ring rows, K then V, plus the ring's validity words; 0 under BF16 KV.
    pub hq_residual_window: u64,
    /// One int32 presence/frequency penalty count per vocab entry.
    pub penalty_counts: u64,
}

impl StateImage {
    /// `(name, bytes)` per section.
    pub fn entries(&self) -> [(&'static str, u64); 6] {
        [
            ("gdn_recurrent", self.gdn_recurrent),
            ("gdn_conv_taps", self.gdn_conv_taps),
            ("ngram_conv_state", self.ngram_conv_state),
            ("indexer_tail", self.indexer_tail),
            ("hq_residual_window", self.hq_residual_window),
            ("penalty_counts", self.penalty_counts),
        ]
    }

    /// Every section's bytes.
    pub fn total_bytes(&self) -> u64 {
        self.entries().iter().map(|(_, bytes)| bytes).sum()
    }

    /// What one slot holds: every present section from a
    /// [`STATE_SECTION_ALIGN`] boundary.
    pub fn slot_bytes(&self) -> u64 {
        self.entries()
            .iter()
            .map(|(_, bytes)| bytes.div_ceil(STATE_SECTION_ALIGN) * STATE_SECTION_ALIGN)
            .sum()
    }
}

impl std::fmt::Display for StateImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "state image {} bytes (", self.total_bytes())?;
        for (i, (name, bytes)) in self.entries().iter().enumerate() {
            write!(f, "{}{name} {bytes}", if i == 0 { "" } else { ", " })?;
        }
        write!(f, ")")
    }
}

/// The sections a sequence holds per token, in pages a second sequence
/// shares by refcount (spec flash-next/05).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedSections {
    /// K and V of every attention layer, in the load's KV format.
    pub kv_per_token: u64,
    /// The indexer's compressed keys, one per block of `compress_ratio`
    /// tokens; 0 without an indexer.
    pub indexer_keys_per_token: u64,
}

impl PagedSections {
    pub fn bytes_per_token(&self) -> u64 {
        self.kv_per_token + self.indexer_keys_per_token
    }
}

impl std::fmt::Display for PagedSections {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "paged {} bytes per token (kv {}, indexer_keys {})",
            self.bytes_per_token(),
            self.kv_per_token,
            self.indexer_keys_per_token
        )
    }
}

// ---------------------------------------------------------------------------
// The topology at the step ABI (`struct ignis_topology`, ADR 0009)
// ---------------------------------------------------------------------------

impl LayerKind {
    /// `enum ignis_layer_kind`.
    pub fn abi_code(self) -> i32 {
        match self {
            LayerKind::Gdn => 0,
            LayerKind::Gqa => 1,
        }
    }
}

impl ModelFamily {
    /// Every family, in declaration order: the one list a caller walks, so
    /// a family added here reaches every one of them.
    pub const ALL: [ModelFamily; 5] = [
        ModelFamily::Qwen38_27b,
        ModelFamily::FlashNext,
        ModelFamily::QwenImage21,
        ModelFamily::Nemotron3Diarization,
        ModelFamily::Qwen4_35bA3b,
    ];

    /// Whether the family runs Flash-Next's program: Flash-Next, and
    /// Qwen4-35B-A3B, the same blocks at dimensions of its own (GitHub #804).
    /// What follows the model rather than its program -- its settings, its
    /// trained positions, its name -- is the family's, never asked of this.
    pub fn runs_flash_next(self) -> bool {
        Self::WITH_EXPERTS.contains(&self)
    }

    /// The family an artifact's identity `model_id` names, of those
    /// Flash-Next's program runs; any other is refused, naming it.
    pub fn of_flash_next_program(model_id: &str) -> Result<Self, String> {
        Self::of_model_id(model_id)
            .filter(|family| family.runs_flash_next())
            .ok_or_else(|| format!("the artifact's model_id is {model_id}, which Flash-Next's program does not run"))
    }

    /// The models with a vision tower to take image parts with, the one list
    /// of them: the 27B's in its container, Flash-Next's and Qwen4-35B-A3B's
    /// in their vision companions (GitHub #557, #827, ADR 0087). What the
    /// vision and media config fields apply to.
    pub const WITH_VISION: &'static [ModelFamily] = &[ModelFamily::Qwen38_27b, ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b];

    /// The models Flash-Next's program runs ([`Self::runs_flash_next`]): what
    /// the config fields of the expert cache and of the n-gram table apply to.
    pub const WITH_EXPERTS: &'static [ModelFamily] = &[ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b];

    /// The family an artifact's identity `model_id` names, or `None` for an
    /// artifact of no family (a test fixture).
    pub fn of_model_id(model_id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|family| family.model_id() == model_id)
    }

    /// The positions the family's checkpoint is trained over
    /// (`max_position_embeddings`): what `auto` rope scaling is decided
    /// against, before the artifact is open ([`crate::RopeSetting::resolve`]).
    /// A Flash-Next load holds its artifact's own number to it
    /// ([`ModelConfig::flash_next_to_load`]). The image model and the diarizer
    /// serve no context of tokens, so no table is ever built from theirs.
    pub const fn trained_positions(self) -> u32 {
        match self {
            ModelFamily::Qwen38_27b
            | ModelFamily::FlashNext
            | ModelFamily::QwenImage21
            | ModelFamily::Nemotron3Diarization => 262_144,
            ModelFamily::Qwen4_35bA3b => 1_048_576,
        }
    }

    /// Whether the family's prompt attention **reads a key by the chunk it
    /// falls in**, so that where a prompt is cut moves its answer (GitHub
    /// #1032): the one statement of that property, by which a question over a
    /// picture is held to no cut of its own
    /// ([`crate::SchedulerConfig::prompt_keys_by_chunk`]). On the 27B a chunk
    /// reads the keys it computed as it computed them and those more than 512
    /// before it from the KV codec, and splits a row's keys by its own width
    /// (`kernel/src/hq_prompt_attention.cu`, `pick_splits`); Flash-Next's does
    /// both too (`kernel/src/flash_next/qsa_sparse.h`, `HqSource`,
    /// `splits_for`). A Qwen4-35B-A3B row reads each key as its own position
    /// has it, whatever chunk computed it (GitHub #891). The others hold no
    /// prompt.
    pub const fn prompt_keys_by_chunk(self) -> bool {
        match self {
            ModelFamily::Qwen38_27b | ModelFamily::FlashNext => true,
            ModelFamily::Qwen4_35bA3b | ModelFamily::QwenImage21 | ModelFamily::Nemotron3Diarization => false,
        }
    }

    /// The decode lanes a load of this family runs when none is named
    /// (`--spec-decode-lanes`, GitHub #336): the 27B's 8, every lane the
    /// leaf's round serves ([`crate::N_DECODE_LANES`]); Flash-Next's 3, where
    /// its expert-streamed decode peaks on the 5090 (GitHub #306), and
    /// Qwen4-35B-A3B's too until its own are measured (GitHub #807). None on
    /// the image model, which decodes no tokens.
    pub const fn default_decode_lanes(self) -> u32 {
        match self {
            ModelFamily::Qwen38_27b => crate::N_DECODE_LANES as u32,
            ModelFamily::FlashNext | ModelFamily::Qwen4_35bA3b => 3,
            ModelFamily::QwenImage21 | ModelFamily::Nemotron3Diarization => 0,
        }
    }

    /// The decode lanes a load of this family runs (GitHub #336): `named`,
    /// the operator's or the profile's, else -- 0 names none -- the family's
    /// own ([`ModelFamily::default_decode_lanes`]).
    pub const fn decode_lanes(self, named: u32) -> u32 {
        match named {
            0 => self.default_decode_lanes(),
            lanes => lanes,
        }
    }

    /// Host retained slots a load of this family keeps by default with
    /// prompt reuse on (`--reuse-retained-host`): two per decode lane on the 27B
    /// (GitHub #281), of the load's lanes as named (GitHub #336; 0, none
    /// named, is the family's own, [`ModelFamily::decode_lanes`]) -- 16 at its
    /// default 8; 8 on Flash-Next whatever its lanes, a chain link and a
    /// checkpoint for three agents and a shared system block, ~1 GiB of
    /// pinned images beside 37.7 GB of pinned experts (spec flash-next/05),
    /// and on Qwen4-35B-A3B, whose images are smaller (~0.6 GiB), until its
    /// lanes are measured (GitHub #805, #807).
    /// None on the image model, which keeps no sequences.
    ///
    /// The one declaration of the default (ADR 0046): the server's config
    /// resolves the 27B's with it and `EngineShape::for_family` a load's
    /// family's, both from the lanes as named, so the two cannot drift.
    pub const fn default_retained_host_slots(self, named_lanes: u32) -> u32 {
        match self {
            ModelFamily::Qwen38_27b => 2 * self.decode_lanes(named_lanes),
            ModelFamily::FlashNext | ModelFamily::Qwen4_35bA3b => 8,
            ModelFamily::QwenImage21 | ModelFamily::Nemotron3Diarization => 0,
        }
    }

    /// The percent of the model's time decoding lanes keep while a prompt
    /// prefills, unless the operator names one (`--model-decode-share`, GitHub
    /// #306): a quarter on both. A reader reads ~5-8 tok/s, so the decoding
    /// lanes stay fluent (Flash-Next measured 15.6-18.3 tok/s per lane during
    /// a 34K prefill) while a long prompt's TTFT under load grows ~x1.33
    /// instead of ~x2 at 50. The total work is the same at any share; only
    /// who waits changes, and a prompt alone is unaffected. `--model-decode-share 0`
    /// is one decode round per chunk (ADR 0018); 50 splits time evenly.
    pub fn default_decode_share_percent(self) -> u32 {
        match self {
            ModelFamily::Qwen38_27b
            | ModelFamily::FlashNext
            | ModelFamily::QwenImage21
            | ModelFamily::Nemotron3Diarization
            | ModelFamily::Qwen4_35bA3b => 25,
        }
    }

    /// The `model_id` of this family's artifacts, and the id it is served
    /// under by default. The image model's is its published name (ADR 0050:
    /// "Qwen" is never the primary name of a derivative of its weights).
    pub fn model_id(self) -> &'static str {
        match self {
            ModelFamily::Qwen38_27b => "qwen3.8-27b",
            ModelFamily::FlashNext => "qwen3.8-flash-next",
            ModelFamily::QwenImage21 => "ignis-image-2.1-turbo",
            ModelFamily::Nemotron3Diarization => "nemotron-3-diarization",
            ModelFamily::Qwen4_35bA3b => "qwen4-35b-a3b",
        }
    }

    /// What the model produces (ADR 0050).
    pub fn kind(self) -> ModelKind {
        match self {
            ModelFamily::Qwen38_27b | ModelFamily::FlashNext | ModelFamily::Qwen4_35bA3b => ModelKind::Text,
            ModelFamily::QwenImage21 => ModelKind::Image,
            ModelFamily::Nemotron3Diarization => ModelKind::Diarizer,
        }
    }

    /// Whether the model has a vision tower to take image parts with
    /// ([`ModelFamily::WITH_VISION`]).
    pub fn takes_images(self) -> bool {
        Self::WITH_VISION.contains(&self)
    }

    /// Whether the model serves **structured output** (GitHub #587, ADR
    /// 0089): an answer held to `json_object` or a schema. The 27B, whose
    /// leaf repairs a miss from the scores its round kept, and
    /// Qwen4-35B-A3B, whose program keeps them on a plain round, a prefill's
    /// draw (GitHub #1006) and a verify round the host cut, with either
    /// drafter (GitHub #994), and Flash-Next, which runs that program with
    /// its MTP head (GitHub #994, #581).
    pub fn serves_structured_output(self) -> bool {
        matches!(self, ModelFamily::Qwen38_27b | ModelFamily::Qwen4_35bA3b | ModelFamily::FlashNext)
    }

    /// Whether the model holds a **tool's calls** to its schema (strict
    /// tools, the operator's switch at `held`; GitHub #611, ADR 0094): the
    /// 27B, and Qwen4-35B-A3B, whose calls stand between two tokens and are
    /// held in that form (GitHub #1008). Flash-Next holds none (#581).
    pub fn serves_held_tools(self) -> bool {
        matches!(self, ModelFamily::Qwen38_27b | ModelFamily::Qwen4_35bA3b)
    }

    /// Whether the model serves `/v1/decide`'s readouts: the 27B, and
    /// Qwen4-35B-A3B (GitHub #990) and Flash-Next, whose program it runs
    /// (GitHub #1007), the ones read from their logits or drawn under a
    /// constraint, with no head calibrated for an attention readout (GitHub
    /// #561).
    pub fn serves_readouts(self) -> bool {
        matches!(self, ModelFamily::Qwen38_27b | ModelFamily::Qwen4_35bA3b | ModelFamily::FlashNext)
    }

    /// The speculative backends the model drafts with, its default first:
    /// the 27B's DFlash2 drafter and, chosen at load, its own MTP head (spec
    /// #618, GitHub #623); Flash-Next's own MTP head (spec flash-next/07);
    /// Qwen4-35B-A3B's own MTP head (GitHub #806) and, chosen at load, its
    /// DFlash2 drafter (GitHub #815). The image model and the diarizer
    /// decode no tokens and have none.
    pub fn drafters(self) -> &'static [crate::SpeculativeBackend] {
        match self {
            ModelFamily::Qwen38_27b => &[crate::SpeculativeBackend::Dflash2, crate::SpeculativeBackend::Mtp],
            ModelFamily::FlashNext => &[crate::SpeculativeBackend::Mtp],
            ModelFamily::Qwen4_35bA3b => &[crate::SpeculativeBackend::Mtp, crate::SpeculativeBackend::Dflash2],
            ModelFamily::QwenImage21 | ModelFamily::Nemotron3Diarization => &[],
        }
    }

    /// Whether the model drafts with `backend` ([`Self::drafters`]).
    pub fn drafts_with(self, backend: crate::SpeculativeBackend) -> bool {
        self.drafters().contains(&backend)
    }

    /// The model's name, as a refusal names it to a client.
    pub fn name(self) -> &'static str {
        match self {
            ModelFamily::Qwen38_27b => "Qwen3.8-27B",
            ModelFamily::FlashNext => "Qwen3.8-Flash-Next",
            ModelFamily::QwenImage21 => "Qwen-Image-2.1",
            ModelFamily::Nemotron3Diarization => "Nemotron 3 Diarization",
            ModelFamily::Qwen4_35bA3b => "Qwen4-35B-A3B",
        }
    }

    /// `enum ignis_model_family`: the program the leaf runs the model with
    /// (ADR 0043), so Qwen4-35B-A3B's is Flash-Next's, its dimensions the
    /// topology's. The text leaf's enum has no image entry:
    /// the image model never builds a [`ModelConfig`] (its leaf is spec
    /// image-model/04's), so 2 is reserved for it here, and 3 for the
    /// diarizer, which runs on the CPU and never reaches a leaf.
    pub fn abi_code(self) -> i32 {
        match self {
            ModelFamily::Qwen38_27b => 0,
            ModelFamily::FlashNext | ModelFamily::Qwen4_35bA3b => 1,
            ModelFamily::QwenImage21 => 2,
            ModelFamily::Nemotron3Diarization => 3,
        }
    }
}

/// 1:1 with `struct ignis_moe_topology`; all zero for a dense MLP.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnisMoeTopology {
    pub num_experts: u64,
    pub experts_per_token: u64,
    pub expert_intermediate: u64,
    pub shared_expert_intermediate: u64,
}

/// 1:1 with `struct ignis_hyper_topology`; all zero for one residual stream.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnisHyperTopology {
    pub streams: u64,
    pub rank: u64,
}

/// 1:1 with `struct ignis_indexer_topology`; all zero for plain GQA.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnisIndexerTopology {
    pub heads: u64,
    pub head_dim: u64,
    pub kv_heads: u64,
    pub compress_ratio: u64,
    pub budget: u64,
}

/// 1:1 with `struct ignis_ngram_topology`: what the device side of the
/// n-gram embedding is shaped by (the hashing is the host's, `crate::ngram`).
/// All zero without an n-gram embedding.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnisNgramTopology {
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub embed_dim: u64,
    pub conv_kernel: u64,
    pub layer: u64,
}

/// 1:1 with `struct ignis_topology` (`kernel/include/ignis_model.h`). Not
/// `Clone`: its `layer_kinds` pointer is valid only inside the
/// [`TopologyAbi`] that owns the array.
#[repr(C)]
#[derive(Debug)]
pub struct IgnisTopology {
    pub num_layers: u32,
    pub layer_kinds: *const i32,
    pub hidden: u64,
    pub vocab: u64,
    pub num_q_heads: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub rotary_dim: u64,
    pub rope_theta: f64,
    pub gdn_state_rows: u64,
    pub gdn_state_cols: u64,
    pub gdn_num_layers: u64,
    pub gdn_q_width: u64,
    pub gdn_z_width: u64,
    pub gdn_ab_width: u64,
    pub ffn_intermediate: u64,
    pub rms_norm_eps: f32,
    pub family: i32,
    pub gdn_value_heads: u64,
    pub gdn_head_dim: u64,
    pub gdn_conv_kernel: u64,
    pub moe: IgnisMoeTopology,
    pub hyper: IgnisHyperTopology,
    pub indexer: IgnisIndexerTopology,
    pub ngram: IgnisNgramTopology,
    pub trained_positions: u64,
}

/// A topology descriptor and the layer-kind array its pointer reads, owned
/// together so the pointer cannot outlive the array.
#[derive(Debug)]
pub struct TopologyAbi {
    /// Read only through `raw.layer_kinds`: held so that pointer stays valid.
    #[allow(dead_code)]
    layer_kinds: Vec<i32>,
    raw: IgnisTopology,
}

impl TopologyAbi {
    /// The descriptor `ignis_model_load` reads, valid while `self` lives.
    pub fn raw(&self) -> &IgnisTopology {
        &self.raw
    }
}

impl ModelConfig {
    /// This topology as it crosses the step ABI.
    pub fn topology_abi(&self) -> TopologyAbi {
        assert_eq!(
            self.num_layers,
            self.layer_kinds.len(),
            "ModelConfig: num_layers is not the number of layer kinds"
        );
        let layer_kinds: Vec<i32> = self.layer_kinds.iter().map(|kind| kind.abi_code()).collect();
        let moe = self.moe.map_or_else(IgnisMoeTopology::default, |moe| IgnisMoeTopology {
            num_experts: moe.num_experts,
            experts_per_token: moe.experts_per_token,
            expert_intermediate: moe.expert_intermediate,
            shared_expert_intermediate: moe.shared_expert_intermediate,
        });
        let hyper = self
            .hyper_connections
            .map_or_else(IgnisHyperTopology::default, |hyper| IgnisHyperTopology { streams: hyper.streams, rank: hyper.rank });
        let indexer = self.indexer.map_or_else(IgnisIndexerTopology::default, |indexer| IgnisIndexerTopology {
            heads: indexer.heads,
            head_dim: indexer.head_dim,
            kv_heads: indexer.kv_heads,
            compress_ratio: indexer.compress_ratio,
            budget: indexer.budget,
        });
        let ngram = self.ngram.map_or_else(IgnisNgramTopology::default, |ngram| IgnisNgramTopology {
            ngram_size: ngram.ngram_size,
            heads_per_ngram: ngram.heads_per_ngram,
            embed_dim: ngram.embed_dim,
            conv_kernel: ngram.conv_kernel,
            layer: ngram.layer as u64,
        });
        let raw = IgnisTopology {
            num_layers: layer_kinds.len() as u32,
            // The Vec's heap buffer does not move when the Vec does.
            layer_kinds: layer_kinds.as_ptr(),
            hidden: self.hidden,
            vocab: self.vocab,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            rope_theta: self.rope_theta,
            gdn_state_rows: self.gdn_state_rows,
            gdn_state_cols: self.gdn_state_cols,
            gdn_num_layers: self.gdn_num_layers,
            gdn_q_width: self.gdn_q_width,
            gdn_z_width: self.gdn_z_width,
            gdn_ab_width: self.gdn_ab_width,
            ffn_intermediate: self.ffn_intermediate,
            rms_norm_eps: self.rms_norm_eps,
            family: self.family.abi_code(),
            gdn_value_heads: self.gdn_value_heads,
            gdn_head_dim: self.gdn_head_dim,
            gdn_conv_kernel: self.gdn_conv_kernel,
            moe,
            hyper,
            indexer,
            ngram,
            trained_positions: u64::from(self.trained_positions),
        };
        TopologyAbi { layer_kinds, raw }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_format::{KvFormat, KvGeometry};

    /// ADR 0050: the two text families are text models, the image family the
    /// one image model, the diarizer's family the diarizer (ADR 0069), and
    /// the API spells each kind one way.
    #[test]
    fn every_family_is_of_one_kind() {
        assert_eq!(ModelFamily::Qwen38_27b.kind(), ModelKind::Text);
        assert_eq!(ModelFamily::FlashNext.kind(), ModelKind::Text);
        assert_eq!(ModelFamily::QwenImage21.kind(), ModelKind::Image);
        assert_eq!(ModelFamily::Nemotron3Diarization.kind(), ModelKind::Diarizer);
        assert_eq!(
            (ModelKind::Text.as_str(), ModelKind::Image.as_str(), ModelKind::Speech.as_str(), ModelKind::Diarizer.as_str()),
            ("text", "image", "speech", "diarizer")
        );
    }

    /// The layer pattern of `fn_config.json` (the checkpoint's text config):
    /// `full_attention` at every fourth layer, 3, 7, ..., 47, and
    /// `linear_attention` (GDN) everywhere else.
    #[test]
    fn flash_next_is_twelve_blocks_of_three_gdn_and_one_qsa() {
        let cfg = ModelConfig::qwen38_flash_next();
        assert_eq!(cfg.family, ModelFamily::FlashNext);
        assert_eq!(cfg.num_layers, 48);
        assert_eq!(cfg.layer_kinds.len(), 48);
        let attention: Vec<usize> = (0..cfg.num_layers)
            .filter(|&i| cfg.layer_kinds[i] == LayerKind::Gqa)
            .collect();
        assert_eq!(attention, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]);
        assert_eq!(cfg.attention_layer_count(), 12);
        assert_eq!(cfg.gdn_layer_count(), 36);
    }

    /// The GDN layer count and the GDN value-head count are different
    /// numbers on Flash-Next (36 and 48); on the 27B both are 48, which is
    /// what let the two be conflated.
    #[test]
    fn the_gdn_layer_count_and_value_head_count_are_separate_fields() {
        let flash = ModelConfig::qwen38_flash_next();
        assert_eq!(flash.gdn_num_layers, 36);
        assert_eq!(flash.gdn_value_heads, 48);
        let dense = ModelConfig::qwen38_27b();
        assert_eq!((dense.gdn_num_layers, dense.gdn_value_heads), (48, 48));
        for cfg in [ModelConfig::synthetic(), dense, flash] {
            assert_eq!(cfg.gdn_num_layers, cfg.gdn_layer_count() as u64, "{:?}", cfg.family);
        }
    }

    /// `fn_config.json`: hidden 2560, 24 query / 2 KV heads of 256, partial
    /// rotary 0.25 (64 of 256), θ 1e7, eps 1e-6; GDN 16 key / 48 value heads
    /// of 128, conv kernel 4; no dense MLP.
    #[test]
    fn flash_next_head_and_gdn_geometry_is_the_checkpoints() {
        let cfg = ModelConfig::qwen38_flash_next();
        assert_eq!(cfg.hidden, 2560);
        assert_eq!(cfg.vocab, 248_320);
        assert_eq!((cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim), (24, 2, 256));
        assert_eq!(cfg.rotary_dim, 64);
        assert_eq!(cfg.rope_theta, 1e7);
        assert_eq!(cfg.rms_norm_eps, 1e-6);
        // in_proj_qkv = q 2048 + k 2048 + v 6144; in_proj_z 6144; in_proj_a
        // and in_proj_b 48 each.
        assert_eq!(cfg.gdn_q_width, 2048);
        assert_eq!(cfg.gdn_state_cols, 2048);
        assert_eq!(cfg.gdn_state_rows, 6144);
        assert_eq!(cfg.gdn_z_width, 6144);
        assert_eq!(cfg.gdn_ab_width, 96);
        assert_eq!(cfg.gdn_head_dim, 128);
        assert_eq!(cfg.gdn_conv_channels(), 10_240);
        assert_eq!(cfg.gdn_in_proj_m(), 16_384);
        assert_eq!(cfg.gqa_width(), 6144);
        assert_eq!(cfg.gqa_kv_width(), 512);
        assert_eq!(cfg.ffn_intermediate, 0, "every Flash-Next layer is MoE");
        assert_eq!(cfg.block_size, 64);
        assert_eq!(cfg.block_size * cfg.num_blocks, 262_144, "max_position_embeddings");
    }

    /// `fn_config.json`: 512 experts, 10 per token, intermediate 640, a
    /// shared expert of 640.
    #[test]
    fn flash_next_moe_geometry() {
        let moe = ModelConfig::qwen38_flash_next().moe.expect("Flash-Next is MoE");
        assert_eq!(moe.num_experts, 512);
        assert_eq!(moe.experts_per_token, 10);
        assert_eq!(moe.expert_intermediate, 640);
        assert_eq!(moe.shared_expert_intermediate, 640);
        // gate_up_proj [512, 1280, 2560], down_proj [512, 2560, 640].
        assert_eq!(moe.expert_gate_up_rows(), 1280);
    }

    /// `fn_config.json`: hc_count 4, hc_lowrank 320. The residual is four
    /// streams of 2560 BF16 per token: 20,480 bytes, the 20 KB/token the
    /// study's RAM estimate used.
    #[test]
    fn flash_next_carries_four_hyper_connection_streams() {
        let cfg = ModelConfig::qwen38_flash_next();
        let hyper = cfg.hyper_connections.expect("Flash-Next has hyper-connections");
        assert_eq!((hyper.streams, hyper.rank), (4, 320));
        assert_eq!(cfg.residual_streams(), 4);
        assert_eq!(cfg.residual_width(), 10_240);
        assert_eq!(cfg.residual_bytes_per_token(), 20_480);
    }

    /// `fn_config.json`: indexer 4 heads of 128 over 1 key head, compress
    /// ratio 4, budget 2048. Attention stays dense while every complete
    /// block fits the budget: floor(V / 4) <= 512, so up to V = 2051 visible
    /// tokens (the checkpoint's own threshold, spec 04).
    #[test]
    fn flash_next_indexer_geometry_and_dense_threshold() {
        let cfg = ModelConfig::qwen38_flash_next();
        let indexer = cfg.indexer.expect("Flash-Next's QSA layers have an indexer");
        assert_eq!((indexer.heads, indexer.head_dim, indexer.kv_heads), (4, 128, 1));
        assert_eq!((indexer.compress_ratio, indexer.budget), (4, 2048));
        assert_eq!(indexer.block_top_k(), 512);
        assert_eq!(indexer.dense_threshold(), 2051);
        // index_qk_proj: (4 + 1) x 128 rows.
        assert_eq!(indexer.qk_projection_rows(), 640);
        // One compressed BF16 key of 128 per 4 tokens, in each of the 12 QSA
        // layers: 64 bytes per layer per token.
        assert_eq!(cfg.indexer_bytes_per_token(), 12 * 64);
    }

    /// `fn_config.json`: n-gram size 3, 8 heads per n-gram (16 heads in all,
    /// the 2-grams then the 3-grams), embedding 2560 (160 per head), conv
    /// kernel 4 at dilation 3 (the n-gram size), 128 table parts, base vocab
    /// 20,000,000 padded to a multiple of 128, seed 1234 (the config's
    /// default), EOS 248044. `ple_layer_ids` is one-indexed: `[2]` is the
    /// second decoder layer, index 1.
    #[test]
    fn flash_next_ngram_geometry() {
        let cfg = ModelConfig::qwen38_flash_next();
        let ngram = cfg.ngram.expect("Flash-Next has the n-gram embedding");
        assert_eq!((ngram.ngram_size, ngram.heads_per_ngram), (3, 8));
        assert_eq!(ngram.heads(), 16);
        assert_eq!(ngram.embed_dim, 2560);
        assert_eq!(ngram.head_dim(), 160);
        assert_eq!(ngram.context_tokens(), 2);
        assert_eq!((ngram.conv_kernel, ngram.conv_dilation()), (4, 3));
        assert_eq!(ngram.conv_state_tokens(), 9);
        assert_eq!(ngram.layer, 1);
        assert_eq!(ngram.split_parts, 128);
        assert_eq!((ngram.vocab_size_base, ngram.vocab_divisor), (20_000_000, 128));
        assert_eq!(ngram.seed, 1234);
        assert_eq!(ngram.eos_token_id, 248_044);
        // The dilated conv runs over the PLE's output, one channel per
        // stream feature: 9 past columns of 4 x 2560 BF16 per lane.
        assert_eq!(cfg.ngram_conv_state_bytes(), 9 * 10_240 * 2);
    }

    /// Spec 04's KV numbers: 24,576 bytes per token under BF16 and 3,456
    /// under hq-e8-2b (factor 7.11, as for the 27B's 65,536 / 9,216).
    #[test]
    fn kv_bytes_per_token_derive_from_the_topology() {
        let flash = ModelConfig::qwen38_flash_next().kv_geometry();
        assert_eq!(flash, KvGeometry { gqa_layers: 12, num_kv_heads: 2, head_dim: 256 });
        assert_eq!(KvFormat::Bf16.bytes_per_token(flash), 24_576);
        assert_eq!(KvFormat::HqE8_2b.bytes_per_token(flash), 3_456);
        let dense = ModelConfig::qwen38_27b().kv_geometry();
        assert_eq!(dense, KvGeometry::qwen38_27b());
        assert_eq!(KvFormat::Bf16.bytes_per_token(dense), 65_536);
        assert_eq!(KvFormat::HqE8_2b.bytes_per_token(dense), 9_216);
    }

    /// The 27B's topology is exactly what it was before Flash-Next: every
    /// field, and none of Flash-Next's blocks.
    #[test]
    fn the_27b_topology_is_unchanged() {
        let cfg = ModelConfig::qwen38_27b();
        assert_eq!(cfg.family, ModelFamily::Qwen38_27b);
        assert_eq!(cfg.num_layers, 64);
        assert_eq!(cfg.attention_layer_count(), 16);
        assert_eq!(cfg.gdn_layer_count(), 48);
        assert_eq!((cfg.hidden, cfg.vocab), (5120, 248_320));
        assert_eq!((cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim), (24, 4, 256));
        assert_eq!((cfg.gdn_state_rows, cfg.gdn_state_cols), (6144, 2048));
        assert_eq!((cfg.gdn_q_width, cfg.gdn_z_width, cfg.gdn_ab_width), (2048, 6144, 96));
        assert_eq!((cfg.gdn_value_heads, cfg.gdn_head_dim), (48, 128));
        assert_eq!((cfg.rotary_dim, cfg.rope_theta), (64, 1e7));
        assert_eq!(cfg.ffn_intermediate, 17_408);
        assert_eq!((cfg.block_size, cfg.num_blocks), (64, 4096));
        assert_eq!(cfg.rms_norm_eps, 1e-6);
        assert!(cfg.moe.is_none() && cfg.hyper_connections.is_none());
        assert!(cfg.indexer.is_none() && cfg.ngram.is_none());
        assert_eq!(cfg.residual_streams(), 1);
        assert_eq!(cfg.residual_bytes_per_token(), 10_240);
        assert_eq!(cfg.indexer_bytes_per_token(), 0);
        assert_eq!(cfg.ngram_conv_state_bytes(), 0);
    }

    fn kinds_of(abi: &TopologyAbi) -> Vec<i32> {
        let raw = abi.raw();
        unsafe { std::slice::from_raw_parts(raw.layer_kinds, raw.num_layers as usize) }.to_vec()
    }

    /// The 27B's descriptor is the one `model_load` built before Flash-Next
    /// (every field below is its old literal), with the value heads that
    /// field held implicitly and none of Flash-Next's blocks.
    #[test]
    fn the_27b_topology_crosses_the_abi_field_for_field() {
        let abi = ModelConfig::qwen38_27b().topology_abi();
        let raw = abi.raw();
        assert_eq!(raw.num_layers, 64);
        let kinds = kinds_of(&abi);
        assert_eq!(kinds.len(), 64);
        for (i, &kind) in kinds.iter().enumerate() {
            assert_eq!(kind, if (i + 1) % 4 == 0 { 1 } else { 0 }, "layer {i}: GQA = 1, GDN = 0");
        }
        assert_eq!((raw.hidden, raw.vocab), (5120, 248_320));
        assert_eq!((raw.num_q_heads, raw.num_kv_heads, raw.head_dim), (24, 4, 256));
        assert_eq!((raw.rotary_dim, raw.rope_theta), (64, 1e7));
        assert_eq!((raw.gdn_state_rows, raw.gdn_state_cols, raw.gdn_num_layers), (6144, 2048, 48));
        assert_eq!((raw.gdn_q_width, raw.gdn_z_width, raw.gdn_ab_width), (2048, 6144, 96));
        assert_eq!(raw.ffn_intermediate, 17_408);
        assert_eq!(raw.rms_norm_eps, 1.0e-6);
        assert_eq!(raw.family, 0, "IGNIS_MODEL_FAMILY_QWEN38_27B");
        assert_eq!(raw.gdn_value_heads, 48);
        assert_eq!(raw.moe, IgnisMoeTopology::default());
        assert_eq!(raw.hyper, IgnisHyperTopology::default());
        assert_eq!(raw.indexer, IgnisIndexerTopology::default());
        assert_eq!(raw.ngram, IgnisNgramTopology::default());
    }

    /// Flash-Next's descriptor carries its 36 GDN layers and its 48 GDN value
    /// heads as two fields, and every block the leaf will derive its buffers
    /// from.
    #[test]
    fn flash_next_crosses_the_abi_with_its_gdn_layers_and_value_heads_apart() {
        let abi = ModelConfig::qwen38_flash_next().topology_abi();
        let raw = abi.raw();
        assert_eq!(raw.family, 1, "IGNIS_MODEL_FAMILY_FLASH_NEXT");
        assert_eq!(raw.num_layers, 48);
        assert_eq!(kinds_of(&abi).iter().filter(|&&kind| kind == 1).count(), 12);
        assert_eq!((raw.gdn_num_layers, raw.gdn_value_heads), (36, 48));
        assert_eq!((raw.hidden, raw.num_kv_heads, raw.ffn_intermediate), (2560, 2, 0));
        assert_eq!(
            raw.moe,
            IgnisMoeTopology { num_experts: 512, experts_per_token: 10, expert_intermediate: 640, shared_expert_intermediate: 640 }
        );
        assert_eq!(raw.hyper, IgnisHyperTopology { streams: 4, rank: 320 });
        assert_eq!(
            raw.indexer,
            IgnisIndexerTopology { heads: 4, head_dim: 128, kv_heads: 1, compress_ratio: 4, budget: 2048 }
        );
        assert_eq!(
            raw.ngram,
            IgnisNgramTopology { ngram_size: 3, heads_per_ngram: 8, embed_dim: 2560, conv_kernel: 4, layer: 1 }
        );
    }

    /// `struct ignis_topology` has no `size` field, so both sides pin its
    /// layout: kernel/include/ignis_model.h static_asserts the same size and
    /// offsets. The fields before `family` keep the offsets they had.
    #[test]
    fn the_topology_descriptor_is_the_leafs_layout() {
        use std::mem::{offset_of, size_of};
        assert_eq!(offset_of!(IgnisTopology, rms_norm_eps), 128);
        assert_eq!(offset_of!(IgnisTopology, family), 132);
        assert_eq!(offset_of!(IgnisTopology, gdn_value_heads), 136);
        assert_eq!(offset_of!(IgnisTopology, gdn_head_dim), 144);
        assert_eq!(offset_of!(IgnisTopology, gdn_conv_kernel), 152);
        assert_eq!(offset_of!(IgnisTopology, moe), 160);
        assert_eq!(offset_of!(IgnisTopology, hyper), 192);
        assert_eq!(offset_of!(IgnisTopology, indexer), 208);
        assert_eq!(offset_of!(IgnisTopology, ngram), 248);
        assert_eq!(offset_of!(IgnisTopology, trained_positions), 288);
        assert_eq!(size_of::<IgnisTopology>(), 296);
    }

    /// The artifact crate keeps its own Flash-Next geometry (it sits below
    /// core); the topology built from it is the one this crate states, field
    /// for field, so the two can never drift apart unnoticed.
    #[test]
    fn the_artifacts_flash_next_geometry_is_this_topology() {
        use ignis_artifact::flash_next::FlashNextGeometry;
        let from_artifact = ModelConfig::flash_next_from(ModelFamily::FlashNext, &FlashNextGeometry::qwen38_flash_next());
        let stated = ModelConfig::qwen38_flash_next();
        assert_eq!(format!("{from_artifact:?}"), format!("{stated:?}"));
    }

    /// A published sibling of Flash-Next, its dimensions its own wherever the
    /// two models' differ.
    fn qwen4() -> ModelConfig {
        ModelConfig::flash_next_from(ModelFamily::Qwen4_35bA3b, &qwen4_geometry())
    }

    fn qwen4_geometry() -> ignis_artifact::flash_next::FlashNextGeometry {
        let config = serde_json::from_str(include_str!("../../artifact/tests/fixtures/configs/qwen4_35b_a3b.json")).unwrap();
        ignis_artifact::flash_next::FlashNextGeometry::from_config(&config, 160_003_584).unwrap()
    }

    /// GitHub #797: the topology of a Flash-Next model is all its own: none
    /// of these is Flash-Next's 10 experts per token, 20,000,000 and 128 of
    /// its n-gram table, 160-wide rows or 262,144 trained positions.
    #[test]
    fn another_models_geometry_gives_its_own_topology() {
        let cfg = qwen4();
        let moe = cfg.moe.unwrap();
        assert_eq!((moe.num_experts, moe.experts_per_token, moe.expert_intermediate), (256, 8, 512));
        let ngram = cfg.ngram.unwrap();
        assert_eq!((ngram.vocab_size_base, ngram.vocab_divisor, ngram.head_dim()), (10_000_000, 512, 128));
        assert_eq!((ngram.row_bytes(), ngram.token_bytes()), (64 + 8, 16 * 72));
        assert_eq!((cfg.trained_positions, cfg.indexer.unwrap().budget), (1_048_576, 2048));
        let abi = cfg.topology_abi();
        assert_eq!((abi.raw().moe.experts_per_token, abi.raw().trained_positions), (8, 1_048_576));
        let flash = ModelConfig::qwen38_flash_next();
        assert_eq!((flash.trained_positions, flash.ngram.unwrap().token_bytes()), (262_144, 1_440));
        assert_eq!(ModelConfig::qwen38_27b().trained_positions, 262_144);
    }

    /// GitHub #797: a dimension this build cannot run stops a load by the name
    /// the model's config gives it, with the model's value and the build's.
    #[test]
    fn a_model_this_build_cannot_run_is_refused_naming_the_dimension() {
        use ignis_artifact::flash_next::FlashNextGeometry;
        let flash = FlashNextGeometry::qwen38_flash_next();
        assert!(ModelConfig::flash_next_to_load(ModelFamily::FlashNext, &flash).is_ok());
        let cases: [(&str, u64, u64, fn(&mut FlashNextGeometry)); 6] = [
            ("num_experts", 256, 512, |g| g.experts = 256),
            ("num_experts_per_tok", 8, 10, |g| g.experts_per_token = 8),
            ("moe_intermediate_size", 512, 640, |g| g.expert_intermediate = 512),
            ("shared_expert_intermediate_size", 512, 640, |g| g.shared_intermediate = 512),
            ("hidden_size", 2048, 2560, |g| g.hidden = 2048),
            ("max_position_embeddings", 1_048_576, 262_144, |g| g.trained_positions = 1_048_576),
        ];
        for (name, has, runs, change) in cases {
            let mut other = flash.clone();
            change(&mut other);
            let refusal = ModelConfig::flash_next_to_load(ModelFamily::FlashNext, &other).unwrap_err();
            assert!(refusal.contains(&format!("{name} is {has}")) && refusal.contains(&runs.to_string()), "{refusal}");
        }
    }

    /// GitHub #798: every set of sizes a load accepts is one the kernels run.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_expert_sizes_a_load_accepts_are_the_kernels() {
        for s in EXPERT_SIZES {
            let [hidden, experts, top_k, intermediate] =
                [s.hidden, s.experts, s.experts_per_token, s.intermediate].map(|v| v as u32);
            assert_eq!(crate::moe::check_geometry(&crate::moe::MoeGeometry { hidden, experts, top_k, intermediate }), Ok(()));
            assert_eq!(s.shared_intermediate, s.intermediate);
        }
    }

    /// GitHub #798, #804: Qwen4-35B-A3B loads at its own sizes and trained
    /// positions, as Flash-Next's program; one it does not have is refused by
    /// the nearest set's name, and so is its geometry under Flash-Next's name,
    /// whose options decide the rope scaling for other positions.
    #[test]
    fn qwen4_35b_a3b_loads_at_its_own_dimensions() {
        let (qwen4, flash_next) = (ModelFamily::Qwen4_35bA3b, ModelFamily::FlashNext);
        let cfg = ModelConfig::flash_next_to_load(qwen4, &qwen4_geometry()).expect("its own dimensions");
        assert_eq!((cfg.family, cfg.trained_positions), (qwen4, 1_048_576));
        assert_eq!(cfg.topology_abi().raw().family, ModelConfig::qwen38_flash_next().topology_abi().raw().family);

        let refusal = ModelConfig::flash_next_to_load(flash_next, &qwen4_geometry()).unwrap_err();
        assert!(refusal.contains("max_position_embeddings is 1048576") && refusal.contains("Qwen3.8-Flash-Next"), "{refusal}");
        let mut short = qwen4_geometry();
        short.trained_positions = 262_144;
        let refusal = ModelConfig::flash_next_to_load(qwen4, &short).unwrap_err();
        assert!(refusal.contains("the 1048576 of Qwen4-35B-A3B"), "{refusal}");
        let mut top6 = qwen4_geometry();
        top6.experts_per_token = 6;
        let refusal = ModelConfig::flash_next_to_load(qwen4, &top6).unwrap_err();
        assert!(refusal.ends_with("num_experts_per_tok is 6 and this build's expert kernels run 8"), "{refusal}");
    }

    /// GitHub #804: a load names its model from the artifact, of those
    /// Flash-Next's program runs.
    #[test]
    fn only_the_models_flash_nexts_program_runs_load_as_one() {
        for family in [ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b] {
            assert_eq!(ModelFamily::of_flash_next_program(family.model_id()), Ok(family));
        }
        for other in ["qwen3.8-27b", "ignis-image-2.1-turbo", "fixture-model"] {
            assert!(ModelFamily::of_flash_next_program(other).unwrap_err().contains(other));
        }
    }

    /// The artifact crate's reduced fixture geometry gives a consistent
    /// reduced topology: its own counts and Flash-Next's blocks.
    #[test]
    fn the_fixture_geometry_gives_a_reduced_flash_next_topology() {
        use ignis_artifact::flash_next::FlashNextGeometry;
        let cfg = ModelConfig::flash_next_from(ModelFamily::FlashNext, &FlashNextGeometry::fixture());
        assert_eq!(cfg.family, ModelFamily::FlashNext);
        assert_eq!(cfg.num_layers, 2);
        assert_eq!(cfg.layer_kinds, vec![LayerKind::Gdn, LayerKind::Gqa]);
        assert_eq!((cfg.hidden, cfg.vocab), (256, 512));
        assert_eq!((cfg.gdn_num_layers, cfg.gdn_value_heads, cfg.gdn_head_dim), (1, 4, 32));
        assert_eq!(cfg.gdn_value_heads * cfg.gdn_head_dim, cfg.gdn_state_rows);
        assert_eq!((cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rotary_dim), (2, 1, 64, 16));
        assert_eq!(cfg.moe.unwrap().num_experts, 8);
        assert_eq!(cfg.moe.unwrap().experts_per_token, 2);
        assert_eq!(cfg.hyper_connections.unwrap().rank, 32);
        assert_eq!(cfg.ngram.unwrap().heads(), 2);
        assert_eq!(cfg.ngram.unwrap().layer, 1);
    }

    /// The descriptor's layer count is its kinds array's length, so the leaf
    /// can never read past it; a config whose count disagrees is a bug, not
    /// a topology.
    #[test]
    #[should_panic(expected = "num_layers")]
    fn a_config_whose_layer_count_is_not_its_kinds_is_refused() {
        let mut cfg = ModelConfig::qwen38_27b();
        cfg.num_layers = 65;
        let _ = cfg.topology_abi();
    }

    /// The GDN head dim and conv kernel cross as topology fields:
    /// `linear_key_head_dim` / `linear_value_head_dim` 128 and
    /// `linear_conv_kernel_dim` 4, the same on both models.
    #[test]
    fn the_gdn_head_dim_and_conv_kernel_cross_the_abi() {
        for cfg in [ModelConfig::qwen38_27b(), ModelConfig::qwen38_flash_next()] {
            assert_eq!((cfg.gdn_head_dim, cfg.gdn_conv_kernel), (128, 4), "{:?}", cfg.family);
            let abi = cfg.topology_abi();
            assert_eq!((abi.raw().gdn_head_dim, abi.raw().gdn_conv_kernel), (128, 4));
        }
    }

    /// The indexer pools only complete blocks (`update_indexer` keeps raw
    /// keys; a block's pooled key exists once its 4 keys do), so a sequence
    /// also holds the incomplete block's raw keys: up to 3 BF16 keys of 128
    /// in each of the 12 QSA layers.
    #[test]
    fn the_indexer_state_counts_the_incomplete_blocks_raw_keys() {
        assert_eq!(ModelConfig::qwen38_flash_next().indexer_tail_bytes(), 12 * 3 * 128 * 2);
        assert_eq!(ModelConfig::qwen38_27b().indexer_tail_bytes(), 0);
    }

    /// An artifact's identity names its model: the 27B container's
    /// `model_id` is `qwen3.8-27b` (crates/artifact/tests/real_artifact.rs),
    /// Flash-Next's `qwen3.8-flash-next` (docs/formats/flash-next-layout.md);
    /// each is also the id the model is served under by default.
    #[test]
    fn a_model_id_names_its_family() {
        assert_eq!(ModelFamily::of_model_id("qwen3.8-27b"), Some(ModelFamily::Qwen38_27b));
        assert_eq!(ModelFamily::of_model_id("qwen3.8-flash-next"), Some(ModelFamily::FlashNext));
        // ADR 0050: served as `ignis-image-2.1-turbo`, "Qwen" never its primary name.
        assert_eq!(ModelFamily::of_model_id("ignis-image-2.1-turbo"), Some(ModelFamily::QwenImage21));
        assert_eq!(ModelFamily::QwenImage21.model_id(), ignis_artifact::qwen_image::MODEL_ID);
        // GitHub #800: a family of its own, whose header is never Flash-Next's.
        assert_eq!(ModelFamily::of_model_id("qwen4-35b-a3b"), Some(ModelFamily::Qwen4_35bA3b));
        assert_eq!(ModelFamily::Qwen4_35bA3b.model_id(), ignis_artifact::flash_next::QWEN4_35B_A3B_MODEL_ID);
        assert_eq!(ModelFamily::Qwen4_35bA3b.trained_positions(), 1_048_576);
        assert_eq!(ModelFamily::of_model_id("fixture-model"), None);
        for family in ModelFamily::ALL {
            assert_eq!(ModelFamily::of_model_id(family.model_id()), Some(family));
        }
    }

    /// The image model (ADR 0050) is a family without the text machinery: no
    /// vision tower taking chat image parts, no readouts, no drafter, no
    /// retained host slots. Its name is the architecture's.
    #[test]
    fn the_image_model_has_no_text_machinery() {
        let image = ModelFamily::QwenImage21;
        assert_eq!(image.name(), "Qwen-Image-2.1");
        assert!(!image.takes_images() && !image.serves_readouts());
        assert!(image.drafters().is_empty());
        assert_eq!(image.default_retained_host_slots(image.default_decode_lanes()), 0);
        assert_eq!(image.default_decode_lanes(), 0);
        assert_eq!(ModelFamily::FlashNext.drafters(), [crate::SpeculativeBackend::Mtp]);
    }

    /// GitHub #336: each family's lanes when none is named -- the 27B every
    /// lane its round serves, Flash-Next its three agents -- and the 27B's
    /// host retained slots, two per lane of the load.
    #[test]
    fn each_family_names_its_own_default_decode_lanes() {
        assert_eq!(ModelFamily::Qwen38_27b.default_decode_lanes(), crate::N_DECODE_LANES as u32);
        assert_eq!(ModelFamily::FlashNext.default_decode_lanes(), 3);
        assert_eq!(ModelFamily::Qwen38_27b.default_retained_host_slots(2), 4);
        assert_eq!(ModelFamily::Qwen38_27b.default_retained_host_slots(8), 16);
        // No lanes named is the family's own, for the lanes and the slots alike.
        assert_eq!((ModelFamily::Qwen38_27b.decode_lanes(0), ModelFamily::Qwen38_27b.decode_lanes(2)), (8, 2));
        assert_eq!((ModelFamily::FlashNext.decode_lanes(0), ModelFamily::FlashNext.decode_lanes(5)), (3, 5));
        assert_eq!(ModelFamily::Qwen4_35bA3b.decode_lanes(0), 3);
        assert_eq!(ModelFamily::Qwen38_27b.default_retained_host_slots(0), 16);
        assert_eq!(ModelFamily::FlashNext.default_retained_host_slots(0), 8);
    }

    /// What each model can serve beyond text: Flash-Next takes images with
    /// its vision companion's tower (GitHub #557, ADR 0087) and, since GitHub
    /// #1007, the readouts its program hands over as Qwen4-35B-A3B's does,
    /// and drafts with its own MTP head (spec flash-next/07); the 27B drafts
    /// with DFlash2 by default and with its own MTP head when a load chooses
    /// it (GitHub #623).
    #[test]
    fn flash_next_takes_images_and_serves_readouts() {
        let dense = ModelFamily::Qwen38_27b;
        assert!(dense.takes_images() && dense.serves_readouts());
        assert_eq!(dense.drafters(), [crate::SpeculativeBackend::Dflash2, crate::SpeculativeBackend::Mtp]);
        assert!(dense.drafts_with(crate::SpeculativeBackend::Mtp) && !dense.drafts_with(crate::SpeculativeBackend::VerifyOnly));
        let flash = ModelFamily::FlashNext;
        assert!(flash.takes_images() && flash.serves_readouts());
        assert_eq!(flash.drafters(), [crate::SpeculativeBackend::Mtp]);
        assert!(!flash.drafts_with(crate::SpeculativeBackend::Dflash2));
        // GitHub #806: its own head; GitHub #815: and its DFlash2 drafter, the head staying the default.
        let qwen4 = ModelFamily::Qwen4_35bA3b;
        assert_eq!(qwen4.drafters(), [crate::SpeculativeBackend::Mtp, crate::SpeculativeBackend::Dflash2]);
        assert!(!qwen4.drafts_with(crate::SpeculativeBackend::VerifyOnly));
        // GitHub #990: it runs Flash-Next's program and serves readouts all the same.
        assert!(qwen4.takes_images() && qwen4.serves_readouts());
    }

    const MIB: u64 = 1024 * 1024;

    /// Spec flash-next/05's mutable image, section by section, from the
    /// checkpoint's own numbers: 36 GDN layers of 48 fp32 128 x 128 state
    /// matrices; 3 BF16 conv taps of 10,240 channels per GDN layer; the
    /// n-gram conv's 9 past columns over 4 streams x 2560 (the spec's ~45
    /// KiB counted one stream of 2560 and 2.25 columns); 3 raw BF16 indexer
    /// keys of 128 per QSA layer; the hq residual window's 32 sink + 512
    /// ring rows of 2 heads x 256 in 12 layers, both roles, plus 16 ring
    /// words; one int32 penalty count per vocab entry. ~124 MiB as the spec
    /// estimated, 130,014,272 bytes as derived.
    #[test]
    fn flash_next_mutable_image_is_derived_from_its_topology() {
        let image = ModelConfig::qwen38_flash_next().state_image(KvFormat::HqE8_2b);
        assert_eq!(image.gdn_recurrent, 36 * 48 * 128 * 128 * 4);
        assert_eq!(image.gdn_recurrent, 108 * MIB);
        assert_eq!(image.gdn_conv_taps, 36 * 10_240 * 3 * 2);
        assert_eq!(image.ngram_conv_state, 9 * 4 * 2560 * 2);
        assert_eq!(image.indexer_tail, 12 * 3 * 128 * 2);
        assert_eq!(image.hq_residual_window, 2 * 12 * (544 * 2 * 256 * 2) + 16 * 4);
        assert_eq!(image.penalty_counts, 248_320 * 4);
        assert_eq!(image.total_bytes(), 130_014_272);
        assert_eq!(image.total_bytes() / MIB, 123, "~124 MiB");
        // A slot lays each section out at the leaf's 256-byte alignment: the
        // window's 64 ring-word bytes round up to 256.
        assert_eq!(image.slot_bytes(), 130_014_272 + 192);

        // BF16 KV has no residual window.
        let bf16 = ModelConfig::qwen38_flash_next().state_image(KvFormat::Bf16);
        assert_eq!(bf16.hq_residual_window, 0);
        assert_eq!(bf16.total_bytes(), 130_014_272 - image.hq_residual_window);
    }

    /// GitHub #805: Qwen4-35B-A3B's state has its own size in every section but the penalty counts.
    #[test]
    fn another_models_state_is_sized_by_its_own_topology() {
        let image = qwen4().state_image(KvFormat::HqE8_2b);
        assert_eq!((image.gdn_recurrent, image.gdn_conv_taps), (60 * MIB, 1_474_560));
        assert_eq!((image.ngram_conv_state, image.indexer_tail), (147_456, 7_680));
        assert_eq!((image.hq_residual_window, image.penalty_counts), (11_141_184, 993_280));
        assert_eq!(image.slot_bytes(), 76_678_912);
        let paged = qwen4().paged_sections(KvFormat::HqE8_2b);
        assert_eq!((paged.kv_per_token, paged.indexer_keys_per_token), (2_880, 640));
    }

    /// The same derivation gives the 27B's sections the leaf documents: its
    /// 144 MiB GDN floor (`IGNIS_SEQ_SECTION_GDN_RECURRENT`) and its 34 MiB
    /// residual window (spec flash-next/05), and none of Flash-Next's. The
    /// drafter's window is a load option, not topology, so the 27B's 221.8
    /// MiB with DFlash2 is this plus the drafter's ~40 MiB.
    #[test]
    fn the_27b_mutable_image_has_its_own_sections_and_no_flash_next_ones() {
        let image = ModelConfig::qwen38_27b().state_image(KvFormat::HqE8_2b);
        assert_eq!(image.gdn_recurrent, 144 * MIB);
        assert_eq!(image.gdn_conv_taps, 48 * 10_240 * 3 * 2);
        assert_eq!(image.hq_residual_window, 34 * MIB + 16 * 4);
        assert_eq!(image.penalty_counts, 248_320 * 4);
        assert_eq!((image.ngram_conv_state, image.indexer_tail), (0, 0));
    }

    /// The sections a sequence holds per token, shared by refcount: KV
    /// (3,456 bytes in hq-e8-2b, 24,576 in BF16) and the indexer's
    /// compressed keys (768). Spec flash-next/05's retained 30K-token
    /// conversation: ~127 MB of pages (104 MB KV, 23 MB indexer).
    #[test]
    fn flash_next_paged_sections_are_kv_and_indexer_keys() {
        let cfg = ModelConfig::qwen38_flash_next();
        let hq = cfg.paged_sections(KvFormat::HqE8_2b);
        assert_eq!((hq.kv_per_token, hq.indexer_keys_per_token), (3_456, 768));
        assert_eq!(hq.bytes_per_token(), 4_224);
        assert_eq!(30_000 * hq.kv_per_token, 103_680_000);
        assert_eq!(30_000 * hq.indexer_keys_per_token, 23_040_000);
        let bf16 = cfg.paged_sections(KvFormat::Bf16);
        assert_eq!((bf16.kv_per_token, bf16.indexer_keys_per_token), (24_576, 768));
        let dense = ModelConfig::qwen38_27b().paged_sections(KvFormat::HqE8_2b);
        assert_eq!((dense.kv_per_token, dense.indexer_keys_per_token), (9_216, 0));
    }

    /// What a load prints: every section by name with its bytes.
    #[test]
    fn the_image_and_the_paged_sections_print_every_section() {
        let cfg = ModelConfig::qwen38_flash_next();
        let image = cfg.state_image(KvFormat::HqE8_2b).to_string();
        for needle in [
            "130014272",
            "gdn_recurrent 113246208",
            "gdn_conv_taps 2211840",
            "ngram_conv_state 184320",
            "indexer_tail 9216",
            "hq_residual_window 13369408",
            "penalty_counts 993280",
        ] {
            assert!(image.contains(needle), "{needle} missing: {image}");
        }
        let paged = cfg.paged_sections(KvFormat::HqE8_2b).to_string();
        for needle in ["4224", "kv 3456", "indexer_keys 768"] {
            assert!(paged.contains(needle), "{needle} missing: {paged}");
        }
    }

    /// `gdn_value_heads * gdn_head_dim` must equal `gdn_state_rows` (the
    /// sequence-state pool's per-layer slot is `gdn_value_heads` square
    /// `gdn_head_dim x gdn_head_dim` matrices, GitHub #55) — pins the
    /// relationship so the two representations cannot silently drift.
    #[test]
    fn gdn_value_heads_and_head_dim_agree_with_state_rows() {
        for cfg in [ModelConfig::synthetic(), ModelConfig::qwen38_27b(), ModelConfig::qwen38_flash_next()] {
            assert_eq!(
                cfg.gdn_value_heads * cfg.gdn_head_dim,
                cfg.gdn_state_rows,
                "gdn_value_heads * gdn_head_dim must equal gdn_state_rows"
            );
        }
    }
}
