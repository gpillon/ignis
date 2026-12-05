//! A DFlash2 drafter's dimensions, 1:1 with `struct ignis_dflash2_geometry`
//! (`kernel/include/ignis_dflash2.h`, GitHub #812): what the loader fills from
//! the drafter's file and hands the leaf, whose operations run Qwen3.8-27B's
//! drafter and Qwen4-35B-A3B's in one build and refuse any other by name
//! ([`check_geometry`]). A load that names none runs Qwen3.8-27B's
//! ([`Dflash2Geometry::QWEN38_27B`]), whose container states no config.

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
    #[cfg(feature = "cuda")]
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

    #[cfg(feature = "cuda")]
    #[test]
    fn the_leaf_runs_both_drafters_and_names_what_it_refuses() {
        assert_eq!(check_geometry(&Dflash2Geometry::QWEN38_27B), Ok(()));
        assert_eq!(check_geometry(&QWEN4_35B_A3B), Ok(()));
        let refused = check_geometry(&Dflash2Geometry { kv_heads: 8, ..QWEN4_35B_A3B }).unwrap_err();
        assert!(refused.contains("kv_heads is 8") && refused.contains("Qwen4-35B-A3B's 2"), "{refused}");
        let refused = check_geometry(&Dflash2Geometry { hidden: 4096, ..QWEN4_35B_A3B }).unwrap_err();
        assert!(refused.contains("hidden is 4096"), "{refused}");
    }
}
