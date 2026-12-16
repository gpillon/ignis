//! A DFlash2 drafter's dimensions, 1:1 with `struct ignis_dflash2_geometry`
//! (`kernel/include/ignis_dflash2.h`, GitHub #812): what the loader fills from
//! the drafter's file and hands the leaf, whose operations run Qwen3.8-27B's
//! drafter and Qwen4-35B-A3B's in one build and refuse any other by name
//! ([`check_geometry`]). A load that names none runs Qwen3.8-27B's
//! ([`Dflash2Geometry::QWEN38_27B`]), whose container states no config; a
//! drafter whose file carries its config.json takes it from what the
//! artifact read of it ([`Dflash2Geometry::of_file`]), each value from that
//! one source.

use crate::speculation::DFLASH2_WINDOW_TOKENS;

/// What a drafter's file says of it; in comments, the field of the published
/// config it is.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dflash2Geometry {
    /// `num_hidden_layers`.
    pub layers: u32,
    /// `hidden_size`, the target's too.
    pub hidden: u32,
    /// `vocab_size`, the target's too.
    pub vocab: u32,
    /// `intermediate_size`.
    pub intermediate: u32,
    /// `num_attention_heads`.
    pub query_heads: u32,
    /// `num_key_value_heads`.
    pub kv_heads: u32,
    /// `head_dim`.
    pub head_dim: u32,
    /// `dflash_config.conv_kernel_size`.
    pub conv_taps: u32,
    /// `dflash_config.conv_group_size`.
    pub conv_group_size: u32,
    /// `dflash_config.selector_rank`.
    pub selector_rank: u32,
    /// `dflash_config.selector_top_k`.
    pub selector_top_k: u32,
    /// The most drafts a lane's round takes: `block_size` - 1.
    pub max_draft_tokens: u32,
    /// `sliding_window`.
    pub window_tokens: u32,
    /// `dflash_config.mask_token_id`.
    pub mask_token: u32,
    /// `is_causal`: 1 where a block's column attends no later column of it.
    pub causal: u32,
    /// How many `dflash_config.target_layer_ids` there are.
    pub taps: u32,
    /// `dflash_config.target_layer_ids`, in the file's order.
    pub tap_layers: [u32; TAPS],
    /// `rms_norm_eps`.
    pub rms_norm_eps: f32,
    /// `rope_theta`.
    pub rope_theta: f32,
}

/// The target layers a drafter reads (`IGNIS_DFLASH2_TAPS`).
pub const TAPS: usize = 5;

/// The selector's candidates per draft column (`kDflash2SelectorTopK`), in
/// both drafters.
pub const SELECTOR_TOP_K: usize = 16;

impl Dflash2Geometry {
    /// Qwen3.8-27B's drafter (`IGNIS_DFLASH2_QWEN38_27B`).
    pub const QWEN38_27B: Self = Self {
        layers: 5,
        hidden: 5120,
        vocab: 248_320,
        intermediate: 17_408,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        conv_taps: 2,
        conv_group_size: 16,
        selector_rank: 256,
        selector_top_k: 16,
        max_draft_tokens: 15,
        window_tokens: 2048,
        mask_token: 248_070,
        causal: 0,
        taps: 5,
        tap_layers: [5, 19, 33, 47, 61],
        rms_norm_eps: 1.0e-6,
        rope_theta: 1.0e7,
    };
}

impl Dflash2Geometry {
    /// The leaf's geometry of the drafter whose `config.json` the artifact
    /// read as `file` (`ignis_artifact::flash_next::dflash2::Dflash2Geometry`),
    /// the same values under the leaf's names: `block_size` - 1 drafts a
    /// round, `sliding_window` positions, `num_attention_heads` query heads,
    /// `target_layer_ids` the taps. A value past what the leaf's struct holds
    /// -- more than [`TAPS`] tapped layers, a size past 32 bits -- is refused
    /// by name here; any other is handed on whole, and what no operation
    /// runs is the leaf's to refuse by name ([`check_geometry`]), the 3 taps
    /// of a reduced drafter among them.
    pub fn of_file(file: &ignis_artifact::flash_next::dflash2::Dflash2Geometry) -> Result<Self, String> {
        let narrow = |name: &str, value: u64| {
            u32::try_from(value).map_err(|_| format!("the DFlash2 drafter's {name} is {value}, past the leaf's 32 bits"))
        };
        let ids = &file.target_layer_ids;
        if ids.len() > TAPS {
            return Err(format!(
                "the DFlash2 drafter reads {} target layers; the leaf's geometry holds at most {TAPS}",
                ids.len()
            ));
        }
        let mut tap_layers = [0u32; TAPS];
        for (at, &id) in ids.iter().enumerate() {
            tap_layers[at] = narrow("target_layer_ids", id)?;
        }
        Ok(Self {
            layers: narrow("num_hidden_layers", file.layers as u64)?,
            hidden: narrow("hidden_size", file.hidden)?,
            vocab: narrow("vocab_size", file.vocab)?,
            intermediate: narrow("intermediate_size", file.intermediate)?,
            query_heads: narrow("num_attention_heads", file.attention_heads)?,
            kv_heads: narrow("num_key_value_heads", file.kv_heads)?,
            head_dim: narrow("head_dim", file.head_dim)?,
            conv_taps: narrow("conv_kernel_size", file.conv_kernel)?,
            conv_group_size: narrow("conv_group_size", file.conv_group)?,
            selector_rank: narrow("selector_rank", file.selector_rank)?,
            selector_top_k: narrow("selector_top_k", file.selector_top_k)?,
            max_draft_tokens: narrow("block_size", file.block_size)? - 1,
            window_tokens: narrow("sliding_window", file.sliding_window)?,
            mask_token: file.mask_token_id,
            causal: u32::from(file.causal),
            taps: ids.len() as u32,
            tap_layers,
            rms_norm_eps: file.rms_norm_eps,
            rope_theta: file.rope_theta as f32,
        })
    }

    /// Refuses a window other than the one the scheduler counts a prompt's
    /// drafter floor with ([`DFLASH2_WINDOW_TOKENS`]). The leaf runs 1,024,
    /// 2,048 and 4,096 positions, and a prompt chunk below the floor keeps
    /// nothing for the drafter (GitHub #506, #974): with a wider window its
    /// earliest rows would be missing, and only the acceptance would show it.
    pub fn check_window(&self) -> Result<(), String> {
        if u64::from(self.window_tokens) == DFLASH2_WINDOW_TOKENS {
            return Ok(());
        }
        Err(format!(
            "the DFlash2 drafter's sliding_window is {} positions; this build schedules a prompt for {DFLASH2_WINDOW_TOKENS}",
            self.window_tokens
        ))
    }
}

#[cfg(feature = "cuda")]
mod ffi {
    use super::Dflash2Geometry;
    use std::os::raw::c_char;

    unsafe extern "C" {
        pub fn ignis_dflash2_check_geometry(geometry: *const Dflash2Geometry) -> i32;
        pub fn ignis_dflash2_last_error() -> *const c_char;
    }
}

/// Whether the leaf's drafter operations run `geometry`; the reason, which
/// names the field, when not. Reads no device.
#[cfg(feature = "cuda")]
pub fn check_geometry(geometry: &Dflash2Geometry) -> Result<(), String> {
    if unsafe { ffi::ignis_dflash2_check_geometry(geometry) } == 0 {
        return Ok(());
    }
    let reason = unsafe { std::ffi::CStr::from_ptr(ffi::ignis_dflash2_last_error()) };
    Err(reason.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No `size` field: both sides pin the layout (`kernel/include/ignis_dflash2.h`).
    #[test]
    fn the_geometry_mirror_is_the_leafs_layout() {
        assert_eq!(std::mem::size_of::<Dflash2Geometry>(), 92);
        assert_eq!(std::mem::offset_of!(Dflash2Geometry, causal), 56);
        assert_eq!(std::mem::offset_of!(Dflash2Geometry, tap_layers), 64);
        assert_eq!(std::mem::offset_of!(Dflash2Geometry, rms_norm_eps), 84);
    }

    /// Qwen4-35B-A3B's drafter as its published config.json states it, which
    /// the loader of its file fills.
    const QWEN4_35B_A3B: Dflash2Geometry = Dflash2Geometry {
        layers: 5,
        hidden: 2048,
        vocab: 248_320,
        intermediate: 6144,
        query_heads: 16,
        kv_heads: 2,
        head_dim: 128,
        conv_taps: 2,
        conv_group_size: 16,
        selector_rank: 256,
        selector_top_k: 16,
        max_draft_tokens: 7,
        window_tokens: 2048,
        mask_token: 248_077,
        causal: 1,
        taps: 5,
        tap_layers: [19, 23, 27, 31, 35],
        rms_norm_eps: 1.0e-6,
        rope_theta: 1.0e7,
    };

    /// The published config.json of Qwen4-35B-A3B's drafter, its fields this
    /// test reads (huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
    fn published_qwen4_config() -> serde_json::Value {
        serde_json::json!({
            "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144,
            "hidden_act": "silu", "rms_norm_eps": 1e-06, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 128, "attention_bias": false, "is_causal": true, "sliding_window": 2048,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
            "rope_theta": 10000000, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default"},
            "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
                "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                "output_multiplier": 1.0, "final_logit_softcapping": null, "attention_sink_bias": false,
                "attention_value_scale": null, "attention_mode": "gqa"}
        })
    }

    /// Each value of the leaf's geometry is the one the artifact read of the
    /// file, under the leaf's name.
    #[test]
    fn the_geometry_of_a_drafters_file_is_what_the_artifact_read() {
        use ignis_artifact::flash_next::dflash2::Dflash2Geometry as File;
        let file = File::from_config(&published_qwen4_config()).unwrap();
        assert_eq!(Dflash2Geometry::of_file(&file), Ok(QWEN4_35B_A3B));
        // The reduced drafter CI packs: its 3 taps are handed on, for the leaf to refuse.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../artifact/tests/fixtures/qwen4_35b_a3b_work_dflash2/dflash2/config.json");
        let reduced: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let reduced = Dflash2Geometry::of_file(&File::from_config(&reduced).unwrap()).unwrap();
        assert_eq!((reduced.taps, &reduced.tap_layers[..3], reduced.max_draft_tokens), (3, &[0, 1, 2][..], 3));
        // More taps than the leaf's struct holds, by name.
        let mut six = published_qwen4_config();
        six["dflash_config"]["target_layer_ids"] = serde_json::json!([3, 7, 11, 19, 27, 35]);
        let refused = Dflash2Geometry::of_file(&File::from_config(&six).unwrap()).unwrap_err();
        assert!(refused.contains("reads 6 target layers") && refused.contains("at most 5"), "{refused}");
    }

    /// GitHub #974: the floor is counted for one window, so a file with
    /// another is refused at load, not drafted from with rows missing.
    #[test]
    fn a_window_the_scheduler_does_not_count_with_is_refused() {
        assert_eq!(Dflash2Geometry::QWEN38_27B.check_window(), Ok(()));
        assert_eq!(QWEN4_35B_A3B.check_window(), Ok(()));
        for window_tokens in [1024, 4096] {
            let refused = Dflash2Geometry { window_tokens, ..QWEN4_35B_A3B }.check_window().unwrap_err();
            assert!(refused.contains(&format!("sliding_window is {window_tokens}")) && refused.contains("2048"), "{refused}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn the_leaf_runs_both_drafters_and_names_what_it_refuses() {
        assert_eq!(check_geometry(&Dflash2Geometry::QWEN38_27B), Ok(()));
        assert_eq!(check_geometry(&QWEN4_35B_A3B), Ok(()));
        let refused = check_geometry(&Dflash2Geometry { kv_heads: 8, ..QWEN4_35B_A3B }).unwrap_err();
        assert!(refused.contains("kv_heads is 8") && refused.contains("Qwen4-35B-A3B's 2"), "{refused}");
        let refused = check_geometry(&Dflash2Geometry { hidden: 4096, ..QWEN4_35B_A3B }).unwrap_err();
        assert!(refused.contains("hidden is 4096"), "{refused}");
        let three = Dflash2Geometry { taps: 3, tap_layers: [19, 27, 35, 0, 0], ..QWEN4_35B_A3B };
        let refused = check_geometry(&three).unwrap_err();
        assert!(refused.contains("taps is 3") && refused.contains("Qwen4-35B-A3B's 5"), "{refused}");
    }
}
