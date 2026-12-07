//! Qwen4-35B-A3B's dense matrices in six bits (GitHub #881): an option of the load, off by
//! default. On, the load rewrites the FP8 row-scale codes of the matrices [`holds`] names --
//! every decoder layer's attention, GDN and indexer projections, its shared expert, the n-gram
//! embedding's two projections and the output head -- in place to their six-bit form
//! (`kernel/include/ignis_f6_linear.h`): each code an E4M3 value again, every 16 codes sharing one
//! shift, 25 bytes where 32 were, the scales untouched. The decode round's GEMVs read the form; a
//! prompt's chunks read the same values staged back as E4M3 codes. The token embedding, the
//! hyper-connection mixes, the router, the experts and the MTP head's own layer keep their formats.
//! The rewrite holds the device bytes the FP8 payload held, so the room the load leaves for
//! conversations is what it was. Flash-Next and the 27B never take it.

use crate::compute::ModelFamily;

/// The leaf's `IGNIS_QTYPE_F6B16_ROW_BF16S` (`kernel/include/ignis_model.h`): a payload the load
/// rewrote to the six-bit form, bound by the program as a linear.
pub const QTYPE_F6B16_ROW_BF16S: i32 = 80;

/// Whether a load of `family` may take the six-bit form: Qwen4-35B-A3B's alone.
pub fn applies(family: ModelFamily) -> bool {
    family == ModelFamily::Qwen4_35bA3b
}

/// Whether the trunk's bound tensor `name` is one of the matrices the six-bit form rewrites:
/// `lm_head.weight`, and under `layers.<n>.` the GDN projections, the attention and indexer
/// projections, the shared expert's three and the n-gram embedding's key and value projections.
pub fn holds(name: &str) -> bool {
    if name == "lm_head.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("layers.") else {
        return false;
    };
    let Some((index, tail)) = rest.split_once('.') else {
        return false;
    };
    !index.is_empty()
        && index.bytes().all(|b| b.is_ascii_digit())
        && matches!(
            tail,
            "linear_attn.in_proj_qkv.weight"
                | "linear_attn.in_proj_z.weight"
                | "linear_attn.in_proj_a.weight"
                | "linear_attn.in_proj_b.weight"
                | "linear_attn.out_proj.weight"
                | "self_attn.q_proj.weight"
                | "self_attn.k_proj.weight"
                | "self_attn.v_proj.weight"
                | "self_attn.o_proj.weight"
                | "self_attn.indexer.index_qk_proj.weight"
                | "mlp.shared_expert.gate_proj.weight"
                | "mlp.shared_expert.up_proj.weight"
                | "mlp.shared_expert.down_proj.weight"
                | "ple.key_proj.weight"
                | "ple.value_proj.weight"
        )
}

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::{c_char, c_void};

    unsafe extern "C" {
        pub fn ignis_f6_rewrite(payload: *mut c_void, rows: u32, cols: u32, unheld: *mut u64) -> i32;
        pub fn ignis_f6_linear_last_error() -> *const c_char;
    }
}

/// Rewrites the FP8 row-scale payload of `rows` x `cols` at the device address `payload` in place
/// to its six-bit form (`ignis_f6_rewrite`), on the calling thread's current device; refused when
/// a code would not be held exactly.
///
/// # Safety
///
/// `payload` is a device allocation holding the payload's `ignis_fp8_payload_bytes(rows, cols)`
/// bytes that nothing reads or writes during the call, and that is rewritten once.
#[cfg(feature = "cuda")]
pub unsafe fn rewrite(payload: *mut std::ffi::c_void, rows: u32, cols: u32) -> Result<(), String> {
    let mut unheld = 0u64;
    let rc = unsafe { ffi::ignis_f6_rewrite(payload, rows, cols, &mut unheld) };
    if rc != 0 {
        let message = unsafe { std::ffi::CStr::from_ptr(ffi::ignis_f6_linear_last_error()) };
        return Err(message.to_string_lossy().into_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_six_bit_form_holds_the_dense_matrices_of_every_layer_and_the_head() {
        for name in [
            "lm_head.weight",
            "layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.linear_attn.in_proj_z.weight",
            "layers.0.linear_attn.in_proj_a.weight",
            "layers.0.linear_attn.in_proj_b.weight",
            "layers.38.linear_attn.out_proj.weight",
            "layers.3.self_attn.q_proj.weight",
            "layers.3.self_attn.k_proj.weight",
            "layers.3.self_attn.v_proj.weight",
            "layers.3.self_attn.o_proj.weight",
            "layers.39.self_attn.indexer.index_qk_proj.weight",
            "layers.12.mlp.shared_expert.gate_proj.weight",
            "layers.12.mlp.shared_expert.up_proj.weight",
            "layers.12.mlp.shared_expert.down_proj.weight",
            "layers.1.ple.key_proj.weight",
            "layers.1.ple.value_proj.weight",
        ] {
            assert!(holds(name), "{name}");
        }
    }

    #[test]
    fn the_six_bit_form_leaves_the_embedding_the_mixes_the_router_the_experts_and_the_mtp_head() {
        for name in [
            "embed_tokens.weight",
            "hyper_connection_mixer.input_mix_weight_down.weight",
            "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "layers.0.mlp.gate.weight",
            "layers.0.mlp.shared_expert_gate.weight",
            "layers.0.mlp.experts.0.gate_proj.weight",
            "layers.0.linear_attn.conv1d.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.fc_hidden.weight",
            "layers.x.self_attn.q_proj.weight",
            "layers..self_attn.q_proj.weight",
            "layers.3.self_attn.q_proj.weight.extra",
        ] {
            assert!(!holds(name), "{name}");
        }
    }

    #[test]
    fn only_qwen4_35b_a3b_takes_the_six_bit_form() {
        assert!(applies(ModelFamily::Qwen4_35bA3b));
        assert!(!applies(ModelFamily::FlashNext));
        assert!(!applies(ModelFamily::Qwen38_27b));
    }
}
