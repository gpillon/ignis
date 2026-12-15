//! The precision of the 27B's prompt attention band pass (GitHub #335, spec
//! 27b-16gb/03 solution 6): the 8-bit band by default, the FP16-accumulate fallback
//! behind a load option. A load argument, fixed for the life of the load:
//! `kernel/src/gqa_layer.cu` hands it to every hq-e8-2b prefill chunk.
//!
//! Spec #503 (GitHub #505) adds the integer band of the 8.x cards, `int8`, and
//! the **prefill linear** route beside it ([`PrefillLinear`]).

use std::fmt;

use crate::compute::ModelFamily;
use crate::residency::ClassSet;

/// `--model-prefill-attention`: the 8-bit band (the default), `fp16` or
/// `int8`. `8bit` and `fp8` are two spellings of the 8-bit band (spec #503):
/// [`Self::parse`] reads both as [`Self::Fp8`], which is the block-scaled FP8
/// band on an RTX 50 or RTX PRO card and the integer band on an 8.x card,
/// where the server's decision makes it [`Self::Int8`]. It renders `fp8`
/// ([`Self::as_str`]), so a report reads `fp8` on Blackwell and `int8` on 8.x.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillAttention {
    /// The band pass in 8 bits: Q·Kᵀ in INT8, P·V in E4M3.
    #[default]
    Fp8,
    /// The FP16-accumulate fallback.
    Fp16,
    /// The integer band: Q·Kᵀ in INT8, P·V on the u8×s8 MMA. The 8-bit band of
    /// the 8.x cards (`8bit` and `fp8` resolve to it there); on any other
    /// card only when named.
    Int8,
}

impl PrefillAttention {
    /// The spellings `parse` accepts: `8bit` and `fp8` name the same band,
    /// rendered `fp8`.
    pub const NAMES: [&'static str; 4] = ["8bit", "fp8", "fp16", "int8"];

    /// `struct ignis_model_load_options::prefill_attention`: 0 = 8-bit,
    /// 1 = FP16 accumulate, 2 = the integer band.
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Fp8 => 0,
            Self::Fp16 => 1,
            Self::Int8 => 2,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        }
    }

    /// Case-insensitive.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "8bit" | "fp8" => Ok(Self::Fp8),
            "fp16" => Ok(Self::Fp16),
            "int8" => Ok(Self::Int8),
            other => Err(format!("unknown prefill attention `{other}` (expected `8bit`, `fp8`, `fp16` or `int8`)")),
        }
    }
}

impl fmt::Display for PrefillAttention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `--model-prefill-linear`: how the 27B's trellis prefill multiplies its
/// matrices (spec #503, GitHub #505).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillLinear {
    /// The fused prefill: the trellis decoded inside the GEMM's inner loop,
    /// the multiply in f16. The field's default, which an RTX 50 or RTX PRO
    /// card runs; an 8.x card left to it runs the dense prefill (GitHub #515).
    #[default]
    Fp16,
    /// The dense prefill: each matrix decoded once per chunk into one INT8
    /// buffer and multiplied on the integer MMA.
    Int8,
}

impl PrefillLinear {
    /// The spellings `parse` accepts, canonical first.
    pub const NAMES: [&'static str; 2] = ["fp16", "int8"];

    /// `struct ignis_model_load_options::prefill_linear`: 0 = the fused
    /// prefill, 1 = the dense prefill.
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Fp16 => 0,
            Self::Int8 => 1,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        }
    }

    /// Case-insensitive.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp16" => Ok(Self::Fp16),
            "int8" => Ok(Self::Int8),
            other => Err(format!("unknown prefill linear `{other}` (expected `fp16` or `int8`)")),
        }
    }
}

impl fmt::Display for PrefillLinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `model.prefill_dense_activations` (GitHub #880, spec #866) with
/// `model.prefill_dense_format` (GitHub #941, spec #937): the activations
/// Qwen4-35B-A3B's prompt chunks feed their dense FP8 matrices, and the
/// shared expert's. The decode and verify rounds and the MTP head keep BF16
/// either way.
///
/// The config field `prefill_dense_activations` is the on/off switch
/// ([`PrefillDenseSwitch`], GitHub #944); the load reads the route it makes
/// with the format field and the file ([`PrefillDenseSwitch::route`]).
/// [`Self::parse`] reads the switch's two named spellings as
/// [`Self::Bf16`] or [`Self::Fp8`] ("8-bit on"), for a caller that names the
/// route itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillDenseActivations {
    /// BF16 activations on the FP8 weights' tensor-core route: every load's
    /// before the field.
    #[default]
    Bf16,
    /// Each call's activations quantized per token to E4M3, then the W8A8
    /// GEMM, on the matrices where that runs faster and on the shared
    /// expert. Moves bits. Named, so the load refuses it on a card with no
    /// image of the GEMM (compute capability 12.0 alone).
    Fp8,
    /// The 8-bit route by the card's capability: FP8 on compute capability
    /// 12, and below it INT8 (spec #937's #942). Never refused on a card.
    Auto,
    /// The INT8 route (spec #937's #942): each call's activations
    /// quantized per token to INT8, then the dense prefill's integer GEMM
    /// on an INT8 copy of the matrix the call converts first (GitHub #971:
    /// a load held every copy before, 1.39 GB; both operands coded after a
    /// 128-wide Hadamard). Moves bits. Runs on every card, the RTX 5090
    /// included.
    Int8,
    /// A trellis file's default (GitHub #971): [`Self::Int8`] on a card of
    /// compute capability 8 to 11 (the RTX 30 and RTX 40 cards), where it
    /// stays within #866's quality rule beside the W8A8 experts and the
    /// INT8 mixes and costs the writing nothing; [`Self::Bf16`] on any
    /// other. The leaf decides from the card. Never refused on a card.
    Int8Below12,
}

/// `model.prefill_dense_format` (GitHub #941, spec #937): the format of the
/// 8-bit dense prompt products, once `model.prefill_dense_activations` turns
/// 8-bit activations on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillDenseFormat {
    /// By the card's capability: FP8 on compute capability 12, INT8 below
    /// it (the RTX 30 and RTX 40 cards, where INT8 runs at full rate).
    #[default]
    Auto,
    /// FP8 by FP8: the file's FP8 weights as they are. Refused by the load
    /// on a card below compute capability 12.
    Fp8,
    /// INT8 by INT8, each matrix's INT8 copy converted by the call that
    /// multiplies by it (GitHub #971).
    Int8,
}

impl PrefillDenseFormat {
    /// The spellings `parse` accepts, canonical first.
    pub const NAMES: [&'static str; 3] = ["auto", "fp8", "int8"];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
        }
    }

    /// Case-insensitive.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fp8" => Ok(Self::Fp8),
            "int8" => Ok(Self::Int8),
            other => Err(format!("unknown prefill dense format `{other}` (expected `auto`, `fp8` or `int8`)")),
        }
    }
}

impl fmt::Display for PrefillDenseFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl PrefillDenseActivations {
    /// The spellings `parse` accepts, canonical first: the on/off switch's.
    pub const NAMES: [&'static str; 2] = ["bf16", "fp8"];

    /// `struct ignis_model_load_options::prefill_dense_activations`: 0 =
    /// BF16, 1 = FP8, 2 = by capability, 3 = INT8, 4 = INT8 on compute
    /// capability 8 to 11.
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Fp8 => 1,
            Self::Auto => 2,
            Self::Int8 => 3,
            Self::Int8Below12 => 4,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Auto => "auto",
            Self::Int8 => "int8",
            Self::Int8Below12 => "int8-below-12",
        }
    }

    /// The route the switch (`bf16` off, `fp8` on) and the format make: off
    /// stays BF16 whatever the format; on takes the format's route.
    pub const fn in_format(self, format: PrefillDenseFormat) -> Self {
        match (self, format) {
            (Self::Bf16, _) => Self::Bf16,
            (_, PrefillDenseFormat::Auto) => Self::Auto,
            (_, PrefillDenseFormat::Fp8) => Self::Fp8,
            (_, PrefillDenseFormat::Int8) => Self::Int8,
        }
    }

    /// Case-insensitive: the switch's two spellings.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            other => Err(format!("unknown prefill dense activations `{other}` (expected `bf16` or `fp8`)")),
        }
    }
}

impl fmt::Display for PrefillDenseActivations {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `model.prefill_dense_activations` as the config names it (GitHub #880;
/// `auto` GitHub #944, spec #937's default set): the on/off switch of 8-bit
/// activations on Qwen4-35B-A3B's dense prompt products. The route a load
/// reads is [`Self::route`]'s, made with the format field and the file the
/// load binds, which the config never sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillDenseSwitch {
    /// On for an NVFP4 file, whose prompt with them on stayed within #866's
    /// quality rule (1.041x KLD). For a trellis file, off on compute
    /// capability 12, where on FP8 beside its W8A8 experts it did not
    /// (1.052x), and, from GitHub #971, on on 8 to 11 (the RTX 30 and RTX
    /// 40 cards), INT8 by INT8: within the rule beside the experts and the
    /// INT8 mixes (1.038x), the first token a third sooner on an RTX 3090
    /// and the writing held.
    #[default]
    Auto,
    /// Off: BF16 activations, on any file.
    Bf16,
    /// On, on any file: the format field picks FP8 or INT8.
    Fp8,
}

impl PrefillDenseSwitch {
    /// The spellings `parse` accepts, canonical first.
    pub const NAMES: [&'static str; 3] = ["auto", "bf16", "fp8"];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }

    /// Case-insensitive.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            other => Err(format!("unknown prefill dense activations `{other}` (expected `auto`, `bf16` or `fp8`)")),
        }
    }

    /// The route a load of `family` from a file whose routed experts are
    /// `experts` reads: on, the route `format` makes
    /// ([`PrefillDenseActivations::in_format`]); off, BF16. `auto` on a
    /// trellis file is [`PrefillDenseActivations::Int8Below12`], which the
    /// leaf runs INT8 on compute capability 8 to 11 and BF16 elsewhere,
    /// unless the format names FP8, which no such card runs: BF16 then.
    /// Every model but Qwen4-35B-A3B keeps BF16, which the leaf alone takes
    /// there.
    pub fn route(self, format: PrefillDenseFormat, family: ModelFamily, experts: ClassSet) -> PrefillDenseActivations {
        if family != ModelFamily::Qwen4_35bA3b {
            return PrefillDenseActivations::Bf16;
        }
        match (self, experts) {
            (Self::Bf16, _) => PrefillDenseActivations::Bf16,
            (Self::Auto, ClassSet::Trellis) if format == PrefillDenseFormat::Fp8 => PrefillDenseActivations::Bf16,
            (Self::Auto, ClassSet::Trellis) => PrefillDenseActivations::Int8Below12,
            (Self::Auto, ClassSet::Nvfp4) | (Self::Fp8, _) => PrefillDenseActivations::Fp8.in_format(format),
        }
    }
}

impl fmt::Display for PrefillDenseSwitch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `model.prefill_hc_activations` (GitHub #944, spec #937): the activations
/// Qwen4-35B-A3B's prompt chunks feed the hyper-connection mixes' two
/// products (GitHub #943), the mixes' own field, which wins over
/// `model.prefill_dense_activations`. Crosses the leaf as
/// `enum ignis_prefill_hc_activations`; the measurement switch
/// `IGNIS_PREFILL_HC_ACTIVATIONS`, where it is set, wins over it there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillHcActivations {
    /// The dense products' 8-bit route, the load before the field: a zeroed
    /// option's, and [`crate::flash_next::EngineOptions`]'s default. No
    /// spelling of the field.
    Follow,
    /// BF16 whatever the dense products take.
    Bf16,
    /// FP8, on the block-scaled FP8 MMA: a card without its image refuses
    /// the load.
    Fp8,
    /// INT8 by INT8, on INT8 copies of the mixes the load makes, on every
    /// card.
    Int8,
    /// The field's default: FP8 on compute capability 12, where the prompt
    /// stayed within #866's rule with it on (1.010x KLD alone), and, from
    /// GitHub #971, INT8 on 8 to 11 (the RTX 30 and RTX 40 cards), within
    /// the rule since the up product's activations are coded rotated. The
    /// leaf decides from the card, and keeps BF16 on one without the
    /// format's image.
    Auto,
}

impl PrefillHcActivations {
    /// The field's spellings, canonical first: [`Self::Follow`] is none.
    pub const NAMES: [&'static str; 4] = ["auto", "bf16", "fp8", "int8"];

    /// `struct ignis_model_load_options::prefill_hc_activations`: 0 follow,
    /// 1 BF16, 2 FP8, 3 INT8, 4 by the card.
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Follow => 0,
            Self::Bf16 => 1,
            Self::Fp8 => 2,
            Self::Int8 => 3,
            Self::Auto => 4,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Follow => "follow",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::Auto => "auto",
        }
    }

    /// Case-insensitive: the field's spellings.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "int8" => Ok(Self::Int8),
            other => Err(format!("unknown prefill hc activations `{other}` (expected `auto`, `bf16`, `fp8` or `int8`)")),
        }
    }

    /// What a load of `family` crosses: the value on Qwen4-35B-A3B, the
    /// one model with the mixes' 8-bit products; [`Self::Follow`] on any
    /// other, whose load reads none.
    pub fn for_family(self, family: ModelFamily) -> Self {
        if family == ModelFamily::Qwen4_35bA3b { self } else { Self::Follow }
    }
}

impl fmt::Display for PrefillHcActivations {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `model.prefill_attention_pairs` (GitHub #949, spec #954): whether
/// Qwen4-35B-A3B's listed prompt calls attend their selected rows in pairs
/// (the Union form's pair walk, `kernel/src/flash_next/qsa_sparse.h`), which
/// moves the prompt's bits, or one row at a time, the bits of before. Its own
/// field, one of the speed options, so the spec's KLD verdict only sets its
/// default. Crosses the leaf as `enum ignis_prefill_attention_pairs`; the
/// measurement switch `IGNIS_FN_PROMPT_UNION`, where it is set, wins over it
/// there. A card below compute capability 12.0 attends one row at a time
/// whatever it says (the full-rate rule).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillAttentionPairs {
    /// The field's default: the card's launch plan (`launch_plan.h`
    /// `sparse_union_rows`), the pairs on compute capability 12.0 and up; a
    /// zeroed option's.
    Auto,
    /// The pairs, on compute capability 12.0 and up.
    On,
    /// One row at a time.
    Off,
}

impl PrefillAttentionPairs {
    /// The field's spellings, canonical first.
    pub const NAMES: [&'static str; 3] = ["auto", "on", "off"];

    /// `struct ignis_model_load_options::prefill_attention_pairs`: 0 the
    /// card's plan, 1 one row at a time, 2 the pairs.
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Auto => 0,
            Self::Off => 1,
            Self::On => 2,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    /// Case-insensitive: the field's spellings.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            other => Err(format!("unknown prefill attention pairs `{other}` (expected `auto`, `on` or `off`)")),
        }
    }

    /// What a load of `family` crosses: the value on Qwen4-35B-A3B, the one
    /// model whose prompt calls run the pairs; [`Self::Auto`] on any other,
    /// whose load reads none.
    pub fn for_family(self, family: ModelFamily) -> Self {
        if family == ModelFamily::Qwen4_35bA3b { self } else { Self::Auto }
    }
}

impl fmt::Display for PrefillAttentionPairs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The gated delta net prefill route (GitHub #514), which no load option
/// names: the leaf decides it once per load from the card's generation and the
/// model (GitHub #933 and #539: all three models' ours where the generation
/// runs it), or from the measurement switch
/// `IGNIS_GDN_PREFILL`, and reports it
/// ([`crate::model_load::Model::gdn_prefill`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnPrefill {
    /// The vendored chunked kernels: what `IGNIS_GDN_PREFILL=vendored` names.
    Vendored,
    /// ignis's own kernels in full-rate forms: what every card runs unless the
    /// switch names the other (on Blackwell since GitHub #536, by #514's rule),
    /// Flash-Next's GDN layers only when the switch names them (GitHub #933).
    Ours,
}

impl GdnPrefill {
    /// `enum ignis_gdn_prefill`: 0 the vendored kernels, 1 ours; `None` for
    /// any other code.
    pub const fn from_abi(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Vendored),
            1 => Some(Self::Ours),
            _ => None,
        }
    }

    /// The switch's own spellings.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vendored => "vendored",
            Self::Ours => "ours",
        }
    }
}

/// The route of the 27B prefill's MLP gate and up product on its NVFP4 body,
/// and the epilogue it runs (GitHub #651, #653, spec #646), which no load
/// option names: the leaf reads the measurement switch `IGNIS_PREFILL_SWIGLU`
/// once per load and reports it
/// ([`crate::model_load::Model::prefill_swiglu`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillSwiglu {
    /// The vendored dispatch: the product, then SiLU-mul, and at exactly
    /// 1,024 tokens the vendored fused kernel; what `IGNIS_PREFILL_SWIGLU=split`
    /// names.
    Split,
    /// ignis's fused op (`kernel/src/prefill_swiglu.h`) with its BF16
    /// epilogue, the split route's bytes, at every width the W4A4 TMA route
    /// takes from 1,024 tokens; what `IGNIS_PREFILL_SWIGLU=fused` names.
    Fused,
    /// ignis's fused op with its NVFP4 epilogue, which writes the down
    /// product's quantized input, wherever the down product runs on the W4A4
    /// TMA route, and its BF16 epilogue at every other width the op takes: the
    /// default (GitHub #653).
    Quant,
}

impl PrefillSwiglu {
    /// `enum ignis_prefill_swiglu`: `Ok(None)` for a load whose prefill runs
    /// no W4A4 TMA product (0: the trellis body, Flash-Next, a card below
    /// compute capability 12, a chunk below 1,024 tokens), `Ok(Some(..))` for 1
    /// (split), 2 (fused) and 3 (quant), and the code back as the error for any
    /// other.
    pub const fn from_abi(code: u32) -> Result<Option<Self>, u32> {
        match code {
            0 => Ok(None),
            1 => Ok(Some(Self::Split)),
            2 => Ok(Some(Self::Fused)),
            3 => Ok(Some(Self::Quant)),
            unknown => Err(unknown),
        }
    }

    /// The switch's own spellings, which the load's
    /// `ignis.runtime.prefill_routes` line reports (`none` without the product).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Fused => "fused",
            Self::Quant => "quant",
        }
    }
}

/// The layout the 27B's W4A4 prefill products read their activations in
/// (GitHub #652, spec #646), which no load option names: the leaf decides it
/// once per load, K-tile-major unless the measurement switch
/// `IGNIS_W4A4_ACTIVATION_LAYOUT=token` names the token-major one, and reports
/// it ([`crate::model_load::Model::w4a4_activation_layout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum W4a4ActivationLayout {
    /// Token by token, the layout before GitHub #652: what the switch's
    /// `token` names.
    Token,
    /// K tile by K tile: what a load whose prefill runs the route reads unless
    /// the switch names the other.
    KTile,
}

impl W4a4ActivationLayout {
    /// `enum ignis_w4a4_activation_layout`: `Ok(None)` for a load whose
    /// prefill runs no W4A4 TMA product (0: the trellis body, Flash-Next, a
    /// card below compute capability 12, a chunk below 1,024 tokens),
    /// `Ok(Some(..))` for 1 (token-major) and 2 (K-tile-major), and the code
    /// back as the error for any other.
    pub const fn from_abi(code: u32) -> Result<Option<Self>, u32> {
        match code {
            0 => Ok(None),
            1 => Ok(Some(Self::Token)),
            2 => Ok(Some(Self::KTile)),
            unknown => Err(unknown),
        }
    }

    /// The switch's own spellings, which the load's
    /// `ignis.runtime.prefill_routes` line reports (`none` without the products).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Token => "token",
            Self::KTile => "ktile",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_is_the_default_and_the_abi_codes_are_the_headers() {
        assert_eq!(PrefillAttention::default(), PrefillAttention::Fp8);
        assert_eq!(PrefillAttention::Fp8.abi_code(), 0);
        assert_eq!(PrefillAttention::Fp16.abi_code(), 1);
        assert_eq!(PrefillAttention::Int8.abi_code(), 2);
        assert_eq!(PrefillLinear::default(), PrefillLinear::Fp16);
        assert_eq!((PrefillLinear::Fp16.abi_code(), PrefillLinear::Int8.abi_code()), (0, 1));
    }

    /// GitHub #880: BF16 is the default; the codes are `enum ignis_prefill_dense_activations`'s.
    #[test]
    fn bf16_dense_activations_are_the_default_and_fp8_parses() {
        assert_eq!(PrefillDenseActivations::default(), PrefillDenseActivations::Bf16);
        assert_eq!((PrefillDenseActivations::Bf16.abi_code(), PrefillDenseActivations::Fp8.abi_code()), (0, 1));
        assert_eq!(PrefillDenseActivations::parse(" FP8 "), Ok(PrefillDenseActivations::Fp8));
        assert_eq!(PrefillDenseActivations::parse("bf16"), Ok(PrefillDenseActivations::Bf16));
        assert!(PrefillDenseActivations::parse("int8").unwrap_err().contains("`bf16` or `fp8`"));
    }

    /// GitHub #941: the format field's names and default, the codes of the routes its pair with
    /// the switch makes, and that off stays off whatever the format.
    #[test]
    fn the_dense_format_picks_the_route_the_switch_turns_on() {
        use PrefillDenseActivations::{Auto, Bf16, Fp8, Int8};
        assert_eq!(PrefillDenseFormat::default(), PrefillDenseFormat::Auto);
        assert_eq!(PrefillDenseFormat::parse(" INT8 "), Ok(PrefillDenseFormat::Int8));
        assert_eq!(PrefillDenseFormat::parse("fp8"), Ok(PrefillDenseFormat::Fp8));
        assert!(PrefillDenseFormat::parse("bf16").unwrap_err().contains("`auto`, `fp8` or `int8`"));
        assert_eq!(PrefillDenseFormat::NAMES, ["auto", "fp8", "int8"]);
        for format in [PrefillDenseFormat::Auto, PrefillDenseFormat::Fp8, PrefillDenseFormat::Int8] {
            assert_eq!(Bf16.in_format(format), Bf16, "off stays off: {format}");
        }
        assert_eq!(Fp8.in_format(PrefillDenseFormat::Auto), Auto);
        assert_eq!(Fp8.in_format(PrefillDenseFormat::Fp8), Fp8);
        assert_eq!(Fp8.in_format(PrefillDenseFormat::Int8), Int8);
        assert_eq!([Bf16, Fp8, Auto, Int8, PrefillDenseActivations::Int8Below12].map(PrefillDenseActivations::abi_code), [0, 1, 2, 3, 4]);
        // The default pair is today's default: BF16 prompt activations.
        assert_eq!(PrefillDenseActivations::default().in_format(PrefillDenseFormat::default()), Bf16);
    }

    /// GitHub #944: the switch's `auto`, its default, turns 8-bit dense prompt products on for an
    /// NVFP4 file; GitHub #971: and gives a trellis file the route the leaf runs INT8 on compute
    /// capability 8 to 11 and BF16 elsewhere, unless the format names FP8, which stays BF16;
    /// `bf16` and `fp8` are the file's whatever it holds; the format picks the route once on, and
    /// every model but Qwen4-35B-A3B keeps BF16.
    #[test]
    fn the_dense_switchs_auto_is_on_for_an_nvfp4_file_and_by_the_card_for_a_trellis_one() {
        use PrefillDenseActivations::{Auto, Bf16, Fp8, Int8, Int8Below12};
        use PrefillDenseSwitch as Switch;
        let qwen4 = ModelFamily::Qwen4_35bA3b;
        assert_eq!(Switch::default(), Switch::Auto);
        assert_eq!(Switch::NAMES, ["auto", "bf16", "fp8"]);
        assert_eq!(Switch::parse(" AUTO "), Ok(Switch::Auto));
        assert_eq!(Switch::parse("fp8"), Ok(Switch::Fp8));
        assert!(Switch::parse("int8").unwrap_err().contains("`auto`, `bf16` or `fp8`"));
        let auto = PrefillDenseFormat::Auto;
        assert_eq!(Switch::Auto.route(auto, qwen4, ClassSet::Nvfp4), Auto, "on, the card's format");
        assert_eq!(Switch::Auto.route(PrefillDenseFormat::Int8, qwen4, ClassSet::Nvfp4), Int8);
        assert_eq!(Switch::Auto.route(auto, qwen4, ClassSet::Trellis), Int8Below12, "a trellis file: by the card");
        assert_eq!(Switch::Auto.route(PrefillDenseFormat::Int8, qwen4, ClassSet::Trellis), Int8Below12, "INT8 named changes nothing");
        assert_eq!(Switch::Auto.route(PrefillDenseFormat::Fp8, qwen4, ClassSet::Trellis), Bf16, "FP8 is not the default's");
        assert_eq!(Switch::Bf16.route(auto, qwen4, ClassSet::Trellis), Bf16, "named off");
        assert_eq!((Int8Below12.abi_code(), Int8Below12.as_str()), (4, "int8-below-12"));
        assert_eq!(Switch::Bf16.route(auto, qwen4, ClassSet::Nvfp4), Bf16);
        assert_eq!(Switch::Fp8.route(auto, qwen4, ClassSet::Trellis), Auto);
        assert_eq!(Switch::Fp8.route(PrefillDenseFormat::Fp8, qwen4, ClassSet::Trellis), Fp8);
        for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
            for switch in [Switch::Auto, Switch::Fp8] {
                assert_eq!(switch.route(auto, family, ClassSet::Nvfp4), Bf16, "{family:?} {switch}");
            }
        }
    }

    /// GitHub #944: the mixes' own field names `auto`, `bf16`, `fp8` and `int8`, crossing the leaf
    /// as `enum ignis_prefill_hc_activations`'s codes; `follow`, a zeroed option's, is no spelling of
    /// it, and a model without the mixes crosses it.
    #[test]
    fn the_hc_activations_cross_as_the_headers_codes() {
        use PrefillHcActivations::{Auto, Bf16, Follow, Fp8, Int8};
        assert_eq!(PrefillHcActivations::NAMES, ["auto", "bf16", "fp8", "int8"]);
        for name in PrefillHcActivations::NAMES {
            assert_eq!(PrefillHcActivations::parse(name).map(PrefillHcActivations::as_str), Ok(name));
        }
        assert_eq!(PrefillHcActivations::parse(" Int8 "), Ok(Int8));
        assert!(PrefillHcActivations::parse("follow").unwrap_err().contains("`auto`, `bf16`, `fp8` or `int8`"));
        assert_eq!([Follow, Bf16, Fp8, Int8, Auto].map(PrefillHcActivations::abi_code), [0, 1, 2, 3, 4]);
        assert_eq!(Auto.for_family(ModelFamily::Qwen4_35bA3b), Auto);
        for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
            assert_eq!(Fp8.for_family(family), Follow, "{family:?}");
        }
    }

    /// GitHub #949: `model.prefill_attention_pairs` crosses as `enum
    /// ignis_prefill_attention_pairs`'s codes, its default the zeroed
    /// option's, the card's plan; another model's load reads none.
    #[test]
    fn the_attention_pairs_cross_as_the_headers_codes() {
        use PrefillAttentionPairs::{Auto, Off, On};
        assert_eq!(PrefillAttentionPairs::NAMES, ["auto", "on", "off"]);
        for name in PrefillAttentionPairs::NAMES {
            assert_eq!(PrefillAttentionPairs::parse(name).map(PrefillAttentionPairs::as_str), Ok(name));
        }
        assert!(PrefillAttentionPairs::parse("2").unwrap_err().contains("`auto`, `on` or `off`"));
        assert_eq!([Auto, Off, On].map(PrefillAttentionPairs::abi_code), [0, 1, 2]);
        assert_eq!(Off.for_family(ModelFamily::Qwen4_35bA3b), Off);
        for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
            assert_eq!(On.for_family(family), Auto, "{family:?}");
        }
    }

    /// The leaf's codes, and the switch's spellings.
    #[test]
    fn the_gdn_prefill_routes_are_the_headers_codes() {
        assert_eq!(GdnPrefill::from_abi(0), Some(GdnPrefill::Vendored));
        assert_eq!(GdnPrefill::from_abi(1), Some(GdnPrefill::Ours));
        assert_eq!(GdnPrefill::from_abi(2), None);
        assert_eq!((GdnPrefill::Vendored.as_str(), GdnPrefill::Ours.as_str()), ("vendored", "ours"));
    }

    /// The leaf's codes, and the switch's spellings (GitHub #652).
    #[test]
    fn the_w4a4_activation_layouts_are_the_headers_codes() {
        assert_eq!(W4a4ActivationLayout::from_abi(0), Ok(None));
        assert_eq!(W4a4ActivationLayout::from_abi(1), Ok(Some(W4a4ActivationLayout::Token)));
        assert_eq!(W4a4ActivationLayout::from_abi(2), Ok(Some(W4a4ActivationLayout::KTile)));
        assert_eq!(W4a4ActivationLayout::from_abi(3), Err(3));
        assert_eq!((W4a4ActivationLayout::Token.as_str(), W4a4ActivationLayout::KTile.as_str()), ("token", "ktile"));
    }

    #[test]
    fn the_integer_band_and_the_8bit_alias_parse() {
        assert_eq!(PrefillAttention::parse("INT8"), Ok(PrefillAttention::Int8));
        assert_eq!(PrefillAttention::parse("8bit"), Ok(PrefillAttention::Fp8));
        assert_eq!(PrefillAttention::parse("fp8"), Ok(PrefillAttention::Fp8));
        assert_eq!(PrefillLinear::parse("Int8"), Ok(PrefillLinear::Int8));
        for name in PrefillLinear::NAMES {
            assert_eq!(PrefillLinear::parse(name).map(PrefillLinear::as_str), Ok(name));
        }
        assert!(PrefillLinear::parse("fp8").unwrap_err().contains("int8"));
    }

    /// Every spelling reads back as itself, but `8bit`: it and `fp8` are two
    /// spellings of the 8-bit band, which renders `fp8`.
    #[test]
    fn parse_is_case_insensitive_and_refuses_the_rest() {
        assert_eq!(PrefillAttention::parse("FP16"), Ok(PrefillAttention::Fp16));
        for name in PrefillAttention::NAMES {
            let rendered = if name == "8bit" { "fp8" } else { name };
            assert_eq!(PrefillAttention::parse(name).map(PrefillAttention::as_str), Ok(rendered), "{name}");
        }
        assert!(PrefillAttention::parse("bf16").unwrap_err().contains("fp16"));
    }
}
