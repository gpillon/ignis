//! A Flash-Next model's dimensions, read from the model itself (GitHub #797):
//! its `frontend/config.json`, the checkpoint's config the converter copies
//! into every container, gives the [`FlashNextGeometry`] the inventory, the
//! forward and the plans are shaped by.
//!
//! Nothing here falls back on another model's value: a field the config lacks
//! and one that does not fit the rest are refused by their name in it. The
//! one field a config may leave out is `seed`, whose default is the config
//! class's ([`DEFAULT_SEED`]).

use serde_json::Value;

use super::{ngram_table_name, FlashNextGeometry};
use crate::{fail, NumericFormat, Object, Reader, Result};

/// The config's resource in the container.
const CONFIG: &str = "frontend/config.json";

/// The seed of the n-gram hash multipliers where the config states none: the
/// checkpoint's config class draws them from 1234.
const DEFAULT_SEED: u64 = 1234;

/// A config's `text_config`, its fields read by name.
struct TextConfig<'a>(&'a Value);

impl TextConfig<'_> {
    fn field(&self, name: &str) -> Result<&Value> {
        match self.0.get(name) {
            None | Some(Value::Null) => Err(fail(format!("the model's config states no {name}"))),
            Some(value) => Ok(value),
        }
    }

    /// A count or a width: a whole number above 0.
    fn count(&self, name: &str) -> Result<u64> {
        let value = self.field(name)?;
        value.as_u64().filter(|&n| n > 0).ok_or_else(|| refused(name, value, "is not a whole number above 0"))
    }

    fn real(&self, pointer: &str) -> Result<f64> {
        let name = pointer.rsplit('/').next().unwrap_or(pointer);
        self.0
            .pointer(pointer)
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| fail(format!("the model's config states no usable {name}")))
    }
}

fn refused(name: &str, value: impl std::fmt::Display, why: &str) -> crate::ArtifactError {
    fail(format!("the model's {name} is {value}, which {why}"))
}

impl FlashNextGeometry {
    /// The geometry of the model in the container `reader` opened: what
    /// [`bind`](super::bind) holds its tensors to.
    pub fn of(reader: &Reader) -> Result<Self> {
        let payload = reader.payload(CONFIG)?;
        let config: Value =
            serde_json::from_slice(payload.data).map_err(|e| fail(format!("{CONFIG}: {e}")))?;
        let mut geometry = Self::from_config(&config, 0)?;
        // The rows are the table's own: what its hashing needs of them is the
        // table's to check, when it opens.
        let name = ngram_table_name(&geometry);
        geometry.ngram_rows = match reader.find(&name) {
            Some(Object::Tensor(t)) if t.format == NumericFormat::Q4G32F16S && t.shape.len() == 2 => t.shape[0],
            _ => return Err(fail(format!("{name} is not the model's n-gram table"))),
        };
        Ok(geometry)
    }

    /// The geometry the checkpoint's `config.json` states, of a model whose
    /// n-gram table holds `ngram_rows` rows (a number the config does not
    /// state: it follows from the primes the hashing draws).
    pub fn from_config(config: &Value, ngram_rows: u64) -> Result<Self> {
        let text = config.get("text_config").ok_or_else(|| fail("the model's config has no text_config"))?;
        let c = TextConfig(text);
        let layers = c.count("num_hidden_layers")? as usize;
        let full_attention_interval = c.count("full_attention_interval")? as usize;
        let layer_types = c.field("layer_types")?;
        let kinds: Vec<&str> = layer_types.as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        if kinds.len() != layers {
            return Err(refused("layer_types", layer_types, "does not name a kind for each of num_hidden_layers"));
        }
        for (layer, kind) in kinds.iter().enumerate() {
            let full = *kind != "linear_attention";
            if full != ((layer + 1) % full_attention_interval == 0) {
                return Err(refused("layer_types", kind, &format!("layer {layer} does not have at full_attention_interval {full_attention_interval}")));
            }
        }
        let experts = c.count("num_experts")?;
        let experts_per_token = c.count("num_experts_per_tok")?;
        if experts_per_token > experts {
            return Err(refused("num_experts_per_tok", experts_per_token, &format!("is more than num_experts, {experts}")));
        }
        let gdn_head_dim = c.count("linear_key_head_dim")?;
        let gdn_value_head_dim = c.count("linear_value_head_dim")?;
        if gdn_value_head_dim != gdn_head_dim {
            return Err(refused("linear_value_head_dim", gdn_value_head_dim, &format!("is not linear_key_head_dim, {gdn_head_dim}")));
        }
        let head_dim = c.count("head_dim")?;
        let rotary_dim = head_dim as f64 * c.real("/rope_parameters/partial_rotary_factor")?;
        if rotary_dim.fract() != 0.0 || rotary_dim > head_dim as f64 || rotary_dim as u64 % 2 != 0 {
            return Err(refused("partial_rotary_factor", rotary_dim, &format!("rotates no even width of head_dim {head_dim}")));
        }
        let ngram_size = c.count("ngram_size")?;
        if ngram_size < 2 {
            return Err(refused("ngram_size", ngram_size, "is no n-gram"));
        }
        let heads_per_ngram = c.count("heads_per_ngram")?;
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let ple_embed_dim = c.count("ple_embed_dim")?;
        if ple_embed_dim % ngram_heads != 0 {
            return Err(refused("ple_embed_dim", ple_embed_dim, &format!("does not split over {ngram_heads} n-gram heads")));
        }
        let ngram_head_dim = ple_embed_dim / ngram_heads;
        if crate::row_interleaved_geometry(NumericFormat::Q4G32F16S, &[1, ngram_head_dim]).is_err() {
            return Err(refused("ple_embed_dim", ple_embed_dim, &format!("gives n-gram rows of {ngram_head_dim}, no row of the table's format")));
        }
        let ple_layer_ids = c.field("ple_layer_ids")?;
        // One-indexed: the modeling code puts the block in layer `i` when
        // `i + 1` is listed. The program runs one.
        let ple_layer = match ple_layer_ids.as_array().map(Vec::as_slice) {
            Some([id]) => id.as_u64().filter(|&id| id >= 1 && id <= layers as u64),
            _ => None,
        }
        .ok_or_else(|| refused("ple_layer_ids", ple_layer_ids, "names no single layer of the model"))?;
        let trained_positions = c.count("max_position_embeddings")?;
        let trained_positions = u32::try_from(trained_positions)
            .map_err(|_| refused("max_position_embeddings", trained_positions, "is past every context"))?;
        let eos = c.field("eos_token_id")?;
        let eos_token_id =
            eos.as_u64().and_then(|id| u32::try_from(id).ok()).ok_or_else(|| refused("eos_token_id", eos, "is no single token"))?;
        let seed = match text.get("seed") {
            None | Some(Value::Null) => DEFAULT_SEED,
            Some(seed) => seed.as_u64().ok_or_else(|| refused("seed", seed, "is no seed"))?,
        };
        Ok(Self {
            layers,
            full_attention_interval,
            hidden: c.count("hidden_size")?,
            vocab: c.count("vocab_size")?,
            hc_streams: c.count("hc_count")?,
            hc_rank: c.count("hc_lowrank")?,
            gdn_key_heads: c.count("linear_num_key_heads")?,
            gdn_value_heads: c.count("linear_num_value_heads")?,
            gdn_head_dim,
            conv_kernel: c.count("linear_conv_kernel_dim")?,
            attention_heads: c.count("num_attention_heads")?,
            kv_heads: c.count("num_key_value_heads")?,
            head_dim,
            rotary_dim: rotary_dim as u64,
            rope_theta: c.real("/rope_parameters/rope_theta")?,
            trained_positions,
            rms_norm_eps: c.real("/rms_norm_eps")? as f32,
            indexer_heads: c.count("indexer_n_heads")?,
            indexer_kv_heads: c.count("indexer_kv_heads")?,
            indexer_head_dim: c.count("indexer_head_dim")?,
            indexer_compress_ratio: c.count("indexer_compress_ratio")?,
            indexer_budget: c.count("indexer_budget")?,
            experts,
            experts_per_token,
            expert_intermediate: c.count("moe_intermediate_size")?,
            shared_intermediate: c.count("shared_expert_intermediate_size")?,
            ple_layer: ple_layer as usize - 1,
            ple_conv_kernel: c.count("ple_conv_kernel_size")?,
            ngram_size,
            heads_per_ngram,
            ngram_head_dim,
            ngram_rows,
            ngram_vocab_base: c.count("ngram_vocab_size_base")?,
            ngram_vocab_divisor: c.count("make_ngram_vocab_size_divisible_by")?,
            ngram_parts: c.count("split_ngram_parts")?,
            ngram_seed: seed,
            eos_token_id,
        })
    }
}
