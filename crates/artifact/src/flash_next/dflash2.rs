//! Qwen4-35B-A3B's DFlash2 drafter (GitHub #813): a container of its own
//! beside the main one, or the `dflash2` part of a `.ignis` model (ADR 0109),
//! opened only by a load that drafts with it.
//!
//! The drafter has the 27B drafter's objects under the same names
//! ([`crate::nvfp4_27b::drafter_objects`]), at its own sizes, and the
//! publisher's `config.json` byte for byte as `dflash2/config.json`. Every
//! value the drafter brings is read from that file ([`Dflash2Geometry`]): its
//! sizes, and what no shape tells -- the target layers it reads and in which
//! order, whether its block attends causally, its mask token, its window, its
//! block, its top-k. A member the file lacks, one that does not fit the rest,
//! and a value this build does not run are refused by their name in it.
//!
//! What a tapped layer gives the drafter is the one thing the file does not
//! say: it is the target's ([`Companion::tapped_layers`]).
//!
//! [`open`] holds the drafter to its model before a byte of a weight is read:
//! the part or the file is there and complete, it is pinned to this main
//! container (`pair.main`, as the MTP head's companion is), it is a drafter of
//! this model, its sizes are its target's. Then [`bind`] places every tensor
//! on the device.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{check_companion_pair, fail, FlashNextGeometry, QWEN4_35B_A3B_MODEL_ID};
use crate::binder::{Binder, MaterializationPlan, ObjectHandle};
use crate::nvfp4_27b::{drafter_objects, DrafterSizes, Entry};
use crate::packer::sidecar_path;
use crate::{ArtifactIdentity, Reader, ResourceEncoding, Result};

/// The part of a `.ignis` model that holds the drafter, and the unit of its
/// work tree.
pub const PART: &str = "dflash2";

/// The publisher's `config.json`, byte for byte.
pub const CONFIG: &str = "dflash2/config.json";

/// The drafter container's header reservation: its directory is ~0.02 MB.
pub const HEADER_BYTES: u64 = 1 << 20;

/// A model's drafter container: its identity, never the main container's,
/// its file beside the main one, and the model it drafts for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Companion {
    /// The `model_id` of the main container it belongs to.
    pub main: &'static str,
    pub identity: ArtifactIdentity,
    pub file_name: &'static str,
}

impl Companion {
    /// The drafter of the main container whose `model_id` is `main`; a model
    /// with none is refused by name.
    pub fn of(main: &str) -> Result<Self> {
        match main {
            QWEN4_35B_A3B_MODEL_ID => Ok(Self {
                main: QWEN4_35B_A3B_MODEL_ID,
                identity: ArtifactIdentity {
                    model_id: "qwen4-35b-a3b-dflash2".into(),
                    weights_id: "dflash2-nvfp4-cb9d9b2".into(),
                },
                file_name: "qwen4_35b_a3b_dflash2_nvfp4-v2.ninfer",
            }),
            _ => Err(fail(format!("{main} has no DFlash2 drafter of its own"))),
        }
    }

    /// The target layers whose **attention input** the drafter reads, in its
    /// order: layer `k + 1` for each tapped layer `k` of `geometry`, its
    /// hyper-connection read's mixed row before attention, with no norm after
    /// it. The config's ids name the layer before the one read: the public
    /// code that serves this drafter reads the layer after each id; the 27B's
    /// drafter reads its layers' outputs instead, which no config says
    /// either. GitHub #814: the one place that decides it -- a load hands
    /// these layers to the program (`ignis_model_load_options::dflash2_attention_inputs`),
    /// which reads the layers it is told.
    pub fn tapped_layers(&self, geometry: &Dflash2Geometry) -> Vec<usize> {
        geometry.target_layer_ids.iter().map(|&id| id as usize + 1).collect()
    }
}

/// The drafter's sizes and settings, as its `config.json` states them.
#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Geometry {
    pub layers: usize,
    pub hidden: u64,
    pub vocab: u64,
    pub intermediate: u64,
    pub attention_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// `dflash_config.target_layer_ids`: the target layers it reads, in the
    /// order its feature projection concatenates them.
    pub target_layer_ids: Vec<u64>,
    /// `is_causal`: whether a block's rows see the rows after them (no) or
    /// every row of the block (the 27B's drafter).
    pub causal: bool,
    pub mask_token_id: u32,
    pub sliding_window: u64,
    /// The anchor and its proposals.
    pub block_size: u64,
    /// The dynamic convolution's taps and its channels per group.
    pub conv_kernel: u64,
    pub conv_group: u64,
    pub selector_rank: u64,
    pub selector_top_k: u64,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
}

/// A config's members, read by name; `scope` names where they are.
struct Members<'a> {
    value: &'a Value,
    scope: &'static str,
}

impl Members<'_> {
    fn name(&self, name: &str) -> String {
        format!("{}{name}", self.scope)
    }

    fn field(&self, name: &str) -> Result<&Value> {
        match self.value.get(name) {
            None | Some(Value::Null) => Err(fail(format!("the drafter's config states no {}", self.name(name)))),
            Some(value) => Ok(value),
        }
    }

    fn count(&self, name: &str) -> Result<u64> {
        let value = self.field(name)?;
        value.as_u64().filter(|&n| n > 0).ok_or_else(|| refused(&self.name(name), value, "is not a whole number above 0"))
    }

    fn real(&self, name: &str) -> Result<f64> {
        let value = self.field(name)?;
        value.as_f64().filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| refused(&self.name(name), value, "is no positive number"))
    }

    /// A member this build runs at one value only: left out, it is that
    /// value.
    fn only(&self, name: &str, ours: &Value, why: &str) -> Result<()> {
        match self.value.get(name) {
            None | Some(Value::Null) => Ok(()),
            Some(value) if value == ours || value.as_f64().is_some_and(|x| Some(x) == ours.as_f64()) => Ok(()),
            Some(value) => Err(refused(&self.name(name), value, why)),
        }
    }
}

fn refused(name: &str, value: impl std::fmt::Display, why: &str) -> crate::ArtifactError {
    fail(format!("the drafter's {name} is {value}, which {why}"))
}

impl Dflash2Geometry {
    /// The geometry of the drafter in the container `reader` opened.
    pub fn of(reader: &Reader) -> Result<Self> {
        let payload = reader.payload(CONFIG).map_err(|e| fail(format!("the drafter has no {CONFIG}: {e}")))?;
        let config: Value = serde_json::from_slice(payload.data).map_err(|e| fail(format!("{CONFIG}: {e}")))?;
        Self::from_config(&config)
    }

    /// The geometry the drafter's `config.json` states.
    pub fn from_config(config: &Value) -> Result<Self> {
        let c = Members { value: config, scope: "" };
        let dflash = c.field("dflash_config")?;
        let d = Members { value: dflash, scope: "dflash_config." };
        let not_run = "this build does not run";

        let layers = c.count("num_hidden_layers")? as usize;
        let layer_types = c.field("layer_types")?;
        let kinds: Vec<&str> = layer_types.as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        if kinds.len() != layers || kinds.iter().any(|kind| *kind != "sliding_attention") {
            return Err(refused("layer_types", layer_types, "does not name a sliding_attention layer for each of num_hidden_layers"));
        }
        let hidden = c.count("hidden_size")?;
        let vocab = c.count("vocab_size")?;
        let attention_heads = c.count("num_attention_heads")?;
        let kv_heads = c.count("num_key_value_heads")?;
        if attention_heads % kv_heads != 0 {
            return Err(refused("num_key_value_heads", kv_heads, &format!("does not divide num_attention_heads, {attention_heads}")));
        }
        let head_dim = c.count("head_dim")?;
        if head_dim % 2 != 0 {
            return Err(refused("head_dim", head_dim, "rotates no whole pairs"));
        }
        let causal = c.field("is_causal")?;
        let causal = causal.as_bool().ok_or_else(|| refused("is_causal", causal, "is neither true nor false"))?;

        let ids = d.field("target_layer_ids")?;
        let target_layer_ids: Vec<u64> = ids
            .as_array()
            .filter(|ids| !ids.is_empty())
            .and_then(|ids| ids.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
            .filter(|got| got.iter().enumerate().all(|(at, id)| !got[..at].contains(id)))
            .ok_or_else(|| refused("dflash_config.target_layer_ids", ids, "names no list of distinct layers"))?;
        let mask = d.field("mask_token_id")?;
        let mask_token_id = mask
            .as_u64()
            .filter(|&id| id < vocab)
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| refused("dflash_config.mask_token_id", mask, &format!("is no token of the vocabulary of {vocab}")))?;
        let block_size = d.count("block_size")?;
        if block_size < 2 {
            return Err(refused("dflash_config.block_size", block_size, "proposes nothing after its anchor"));
        }
        let conv_kernel = d.count("conv_kernel_size")?;
        if conv_kernel != 2 {
            return Err(refused("dflash_config.conv_kernel_size", conv_kernel, "this build does not run: its base kernels are [2, 2, hidden]"));
        }
        let conv_group = d.count("conv_group_size")?;
        if hidden % conv_group != 0 {
            return Err(refused("dflash_config.conv_group_size", conv_group, &format!("does not divide hidden_size, {hidden}")));
        }

        // The rotary base: `rope_parameters.rope_theta`, or the older
        // `rope_theta`; both, they must agree.
        let rope = config.get("rope_parameters").filter(|v| !v.is_null());
        let theta = match (rope.and_then(|r| r.get("rope_theta")), config.get("rope_theta").filter(|v| !v.is_null())) {
            (Some(a), Some(b)) if a.as_f64() != b.as_f64() => {
                return Err(refused("rope_theta", b, &format!("is not rope_parameters.rope_theta, {a}")))
            }
            (Some(_), _) => Members { value: rope.expect("present"), scope: "rope_parameters." }.real("rope_theta")?,
            (None, _) => c.real("rope_theta")?,
        };
        if let Some(rope) = rope {
            let r = Members { value: rope, scope: "rope_parameters." };
            r.only("rope_type", &Value::from("default"), not_run)?;
            r.only("partial_rotary_factor", &Value::from(1.0), not_run)?;
            r.only("use_fope", &Value::Bool(false), not_run)?;
        }
        c.only("hidden_act", &Value::from("silu"), not_run)?;
        c.only("use_gemma_norm", &Value::Bool(false), not_run)?;
        d.only("attention_mode", &Value::from("gqa"), not_run)?;
        c.only("attention_bias", &Value::Bool(false), not_run)?;
        c.only("attention_sink_bias", &Value::Bool(false), not_run)?;
        d.only("attention_sink_bias", &Value::Bool(false), not_run)?;
        d.only("output_multiplier", &Value::from(1.0), not_run)?;
        d.only("final_logit_softcapping", &Value::Null, not_run)?;
        d.only("attention_value_scale", &Value::Null, not_run)?;
        d.only("projector_type", &Value::Null, not_run)?;

        Ok(Self {
            layers,
            hidden,
            vocab,
            intermediate: c.count("intermediate_size")?,
            attention_heads,
            kv_heads,
            head_dim,
            target_layer_ids,
            causal,
            mask_token_id,
            sliding_window: c.count("sliding_window")?,
            block_size,
            conv_kernel,
            conv_group,
            selector_rank: d.count("selector_rank")?,
            selector_top_k: d.count("selector_top_k")?,
            rope_theta: theta,
            rms_norm_eps: c.real("rms_norm_eps")? as f32,
        })
    }

    /// The widths its objects take.
    pub fn sizes(&self) -> DrafterSizes {
        DrafterSizes {
            layers: self.layers,
            hidden: self.hidden,
            vocab: self.vocab,
            intermediate: self.intermediate,
            heads: self.attention_heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            taps: self.target_layer_ids.len() as u64,
            conv_rows: self.hidden / self.conv_group * self.conv_kernel * 2,
            selector_rank: self.selector_rank,
        }
    }

    /// Its objects in container order: the config, then the 27B drafter's
    /// objects at [`Self::sizes`].
    pub fn entries(&self) -> Vec<Entry> {
        let mut entries = vec![Entry::Resource { name: CONFIG.into() }];
        entries.extend(drafter_objects(&self.sizes()));
        entries
    }

    /// Refuse a drafter of another target than `target`: its hidden width
    /// and vocabulary are the target's, and every layer it reads, `read`
    /// ([`Companion::tapped_layers`], in its taps' order), is one of the
    /// target's.
    pub fn check_target(&self, target: &FlashNextGeometry, read: &[usize]) -> Result<()> {
        if self.hidden != target.hidden {
            return Err(refused("hidden_size", self.hidden, &format!("is not its target's, {}", target.hidden)));
        }
        if self.vocab != target.vocab {
            return Err(refused("vocab_size", self.vocab, &format!("is not its target's, {}", target.vocab)));
        }
        if let Some((id, layer)) = self.target_layer_ids.iter().zip(read).find(|(_, layer)| **layer >= target.layers) {
            return Err(refused(
                "dflash_config.target_layer_ids",
                format!("{:?}", self.target_layer_ids),
                &format!("names layer {id}, whose read is layer {layer}, and its target has {} layers", target.layers),
            ));
        }
        Ok(())
    }
}

/// What [`bind`] placed: every tensor on the device, by name, and the config
/// in host memory.
pub struct Dflash2Plan {
    pub plan: MaterializationPlan,
    pub handles: BTreeMap<String, ObjectHandle>,
}

/// A drafter held to its model and bound: what a load places.
pub struct Opened {
    pub reader: Reader,
    pub companion: Companion,
    pub geometry: Dflash2Geometry,
    pub plan: Dflash2Plan,
}

impl Opened {
    /// The bytes its weights take on the device.
    pub fn device_bytes(&self) -> u64 {
        self.plan.plan.device_capacity_bytes
    }

    /// What a start says of it: its sizes, the layers it reads, the memory it
    /// takes.
    pub fn describe(&self) -> String {
        let read: Vec<String> = self.companion.tapped_layers(&self.geometry).iter().map(usize::to_string).collect();
        format!(
            "DFlash2 drafter: {} layers of {}, {} proposals a round, reads the attention input of target layers {}; \
             {:.1} MiB of weights on the device",
            self.geometry.layers,
            self.geometry.hidden,
            self.geometry.block_size - 1,
            read.join(", "),
            self.device_bytes() as f64 / f64::from(1 << 20)
        )
    }
}

/// Where the drafter of the main container at `artifact`, opened as `main`,
/// is kept: beside it, under the model's own name for it. A `.ignis`
/// model's is a part of its own file.
pub fn companion_path(artifact: &Path, main: &Reader) -> Result<PathBuf> {
    if main.model().is_some() {
        return Ok(artifact.to_path_buf());
    }
    Ok(artifact.with_file_name(Companion::of(&main.identity().model_id)?.file_name))
}

/// The drafter of the main container at `artifact`, opened as `main` and of
/// the geometry `target`, held to it and bound, before any of its weights is
/// read: refused, by name, when it is missing or incomplete, when it is
/// pinned to another main container, when it is not this model's drafter and
/// when its sizes are not its target's.
pub fn open(artifact: &Path, main: &Reader, target: &FlashNextGeometry) -> Result<Opened> {
    let companion = Companion::of(&main.identity().model_id)?;
    let reader = if main.model().is_some() {
        main.part(PART).map_err(|e| fail(format!("the DFlash2 drafter: {e}")))?
    } else {
        let path = companion_path(artifact, main)?;
        if !path.exists() {
            return Err(fail(format!(
                "the DFlash2 drafter's container {} is not beside {}",
                companion.file_name,
                artifact.display()
            )));
        }
        let sidecar = sidecar_path(&path);
        let text = std::fs::read(&sidecar).map_err(|e| fail(format!("the DFlash2 drafter: read {}: {e}", sidecar.display())))?;
        let sidecar: Value =
            serde_json::from_slice(&text).map_err(|e| fail(format!("the DFlash2 drafter: {}: {e}", sidecar.display())))?;
        check_companion_pair(&sidecar, main, "DFlash2")?;
        Reader::open(&path).map_err(|e| fail(format!("the DFlash2 drafter: open {}: {e}", path.display())))?
    };
    check_identity(&reader, &companion)?;
    let geometry = Dflash2Geometry::of(&reader)?;
    geometry.check_target(target, &companion.tapped_layers(&geometry))?;
    let plan = bind(&reader, &companion, &geometry).map_err(|e| fail(format!("bind the DFlash2 drafter: {e}")))?;
    Ok(Opened { reader, companion, geometry, plan })
}

fn check_identity(reader: &Reader, own: &Companion) -> Result<()> {
    let ArtifactIdentity { model_id, .. } = reader.identity();
    if *model_id != own.identity.model_id {
        return Err(fail(format!(
            "artifact model_id {model_id} is not {}'s DFlash2 drafter ({})",
            own.main, own.identity.model_id
        )));
    }
    Ok(())
}

/// Bind the drafter `own` at `geometry`: its identity, its config kept in
/// host memory, then every tensor with its exact format, layout and shape on
/// the device, and any object the inventory does not name refused (ADR 0002).
pub fn bind(reader: &Reader, own: &Companion, geometry: &Dflash2Geometry) -> Result<Dflash2Plan> {
    check_identity(reader, own)?;
    let mut binder = Binder::new(reader);
    let mut handles = BTreeMap::new();
    for entry in geometry.entries() {
        match entry {
            Entry::Resource { name } => {
                let handle = binder.require_resource(&name, ResourceEncoding::RawBytesV1)?;
                binder.retain_on_host(handle)?;
            }
            Entry::Tensor { name, format, layout, shape } => {
                let handle = binder.require_tensor(&name, format, layout, &shape)?;
                binder.materialize_on_device(handle)?;
                handles.insert(name, handle);
            }
        }
    }
    Ok(Dflash2Plan { plan: binder.finish()?, handles })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The published drafter's `config.json` (its members this module reads,
    /// as the pinned revision states them).
    fn published() -> Value {
        json!({
            "hidden_size": 2048, "vocab_size": 248320, "hidden_act": "silu", "use_gemma_norm": false, "num_hidden_layers": 5, "intermediate_size": 6144,
            "rms_norm_eps": 1e-06, "num_attention_heads": 16, "attention_bias": false, "is_causal": true,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
            "sliding_window": 2048, "rope_theta": 10000000,
            "rope_scaling": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
            "attention_sink_bias": false, "num_key_value_heads": 2, "head_dim": 128, "block_size": 8,
            "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
                              "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
                              "selector_top_k": 16, "output_multiplier": 1.0, "final_logit_softcapping": null,
                              "projector_type": null, "attention_sink_bias": false, "attention_value_scale": null}
        })
    }

    /// Every value comes from the file, the ones no shape tells included,
    /// and the objects are the published file's tensors at those sizes: the
    /// fused attention input 2,560 rows, the MLP's gate and up 12,288, each
    /// conv projection 512, the feature projection five taps of 2,048.
    #[test]
    fn the_published_config_gives_the_drafters_sizes_and_settings() {
        let g = Dflash2Geometry::from_config(&published()).unwrap();
        assert_eq!((g.layers, g.hidden, g.vocab, g.intermediate), (5, 2048, 248_320, 6144));
        assert_eq!((g.attention_heads, g.kv_heads, g.head_dim), (16, 2, 128));
        assert_eq!(g.target_layer_ids, [19, 23, 27, 31, 35]);
        assert!(g.causal);
        assert_eq!((g.mask_token_id, g.sliding_window, g.block_size, g.selector_top_k), (248_077, 2048, 8, 16));
        assert_eq!((g.rope_theta, g.rms_norm_eps), (1e7, 1e-6));
        let own = Companion::of(QWEN4_35B_A3B_MODEL_ID).unwrap();
        assert_eq!(own.tapped_layers(&g), [20, 24, 28, 32, 36]);

        let shapes: BTreeMap<String, Vec<u64>> = g
            .entries()
            .into_iter()
            .filter_map(|e| match e {
                Entry::Tensor { name, shape, .. } => Some((name, shape)),
                Entry::Resource { .. } => None,
            })
            .collect();
        assert_eq!(shapes.len(), 66);
        assert_eq!(shapes["dflash2/feature_projection"], [2048, 10_240]);
        assert_eq!(shapes["dflash2/layers/0/attention/query_key_value"], [2560, 2048]);
        assert_eq!(shapes["dflash2/layers/4/mlp/gate_up"], [12_288, 2048]);
        assert_eq!(shapes["dflash2/layers/2/mlp/conv_proj"], [512, 2048]);
        assert_eq!(shapes["dflash2/selector/successor"], [248_320, 256]);
        let payload: u64 = g
            .entries()
            .iter()
            .filter_map(|e| match e {
                Entry::Tensor { format, layout, shape, .. } => Some(crate::tensor_encoded_size(*layout, *format, shape).unwrap()),
                Entry::Resource { .. } => None,
            })
            .sum();
        assert_eq!(payload, 222_431_880, "about 0.22 GB in NVFP4");
    }

    /// A member the file lacks, and one this build does not run, are refused
    /// by their name in it: never a value assumed in their place.
    #[test]
    fn a_missing_or_unsupported_member_is_refused_by_name() {
        let cases: [(&str, fn(&mut Value)); 12] = [
            ("is_causal", |c| drop(c.as_object_mut().unwrap().remove("is_causal"))),
            ("dflash_config.mask_token_id", |c| drop(c["dflash_config"].as_object_mut().unwrap().remove("mask_token_id"))),
            ("dflash_config.target_layer_ids", |c| c["dflash_config"]["target_layer_ids"] = json!([19, 19])),
            ("sliding_window", |c| drop(c.as_object_mut().unwrap().remove("sliding_window"))),
            ("dflash_config.conv_kernel_size", |c| c["dflash_config"]["conv_kernel_size"] = json!(3)),
            ("dflash_config.output_multiplier", |c| c["dflash_config"]["output_multiplier"] = json!(2.0)),
            ("dflash_config.final_logit_softcapping", |c| c["dflash_config"]["final_logit_softcapping"] = json!(30.0)),
            ("rope_theta", |c| c["rope_theta"] = json!(1000)),
            ("layer_types", |c| c["layer_types"][2] = json!("full_attention")),
            ("hidden_act", |c| c["hidden_act"] = json!("gelu")),
            ("use_gemma_norm", |c| c["use_gemma_norm"] = json!(true)),
            ("dflash_config.attention_mode", |c| c["dflash_config"]["attention_mode"] = json!("mla")),
        ];
        for (named, edit) in cases {
            let mut config = published();
            edit(&mut config);
            let err = Dflash2Geometry::from_config(&config).unwrap_err().to_string();
            assert!(err.contains(named), "{named}: {err}");
        }
    }

    /// A drafter whose sizes are not its target's, or that names a layer its
    /// target cannot give, is another model's.
    #[test]
    fn a_drafter_of_another_target_is_refused_by_name() {
        let g = Dflash2Geometry::from_config(&published()).unwrap();
        let read = Companion::of(QWEN4_35B_A3B_MODEL_ID).unwrap().tapped_layers(&g);
        let qwen4 = FlashNextGeometry::qwen4_35b_a3b();
        g.check_target(&qwen4, &read).expect("its own target");
        let err = g.check_target(&FlashNextGeometry::qwen38_flash_next(), &read).unwrap_err().to_string();
        assert!(err.contains("hidden_size is 2048") && err.contains("2560"), "{err}");
        let short = FlashNextGeometry { layers: 36, ..qwen4 };
        let err = g.check_target(&short, &read).unwrap_err().to_string();
        assert!(err.contains("target_layer_ids") && err.contains("layer 35") && err.contains("layer 36"), "{err}");
        let err = Companion::of(super::super::MODEL_ID).unwrap_err().to_string();
        assert!(err.contains("qwen3.8-flash-next has no DFlash2 drafter"), "{err}");
    }
}
