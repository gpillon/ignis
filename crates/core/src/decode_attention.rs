//! The attention route of the 27B's decode and verify rounds over hq-e8-2b
//! (GitHub #572, spec #570), which no load option names: the leaf decides it
//! once per load from the card, or the measurement switch
//! `IGNIS_HQ_DECODE_ATTENTION` names today's route, and reports it
//! ([`crate::model_load::Model::hq_decode_attention`]).

/// `enum ignis_hq_decode_attention` (`kernel/include/ignis_model.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HqDecodeAttention {
    /// The vendored kernel's small-T route: every card but Blackwell, a BF16
    /// load, and what `IGNIS_HQ_DECODE_ATTENTION=vendored` names.
    Vendored,
    /// ignis's warp-specialized route (`kernel/src/hq_verify_ws.cuh`): a
    /// Blackwell card's hq-e8-2b load unless the switch names the other.
    Ours,
}

impl HqDecodeAttention {
    /// The leaf's code: 0 the vendored route, 1 ours; `None` for any other.
    pub const fn from_abi(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Vendored),
            1 => Some(Self::Ours),
            _ => None,
        }
    }

    /// GitHub #688 (spec #684): the leaf's code for the route of an extended
    /// round's attention chunks (`enum ignis_extended_attention`): 0 a load
    /// without an extended round shape, 1 the vendored chunked small-T route,
    /// 2 ours one chunk at a time; `Err` with any other.
    pub const fn from_extended_abi(code: u32) -> Result<Option<Self>, u32> {
        match code {
            0 => Ok(None),
            1 => Ok(Some(Self::Vendored)),
            2 => Ok(Some(Self::Ours)),
            _ => Err(code),
        }
    }

    /// GitHub #778: the leaf's code for how an extended round on ignis's route
    /// runs its two chunks (`enum ignis_extended_one_pass`): 0 not on ignis's
    /// route (or no extended round shape), `None`; 1 one chunk at a time,
    /// `Some(false)`; 2 both in one pass, `Some(true)`; `Err` with any other.
    pub const fn one_pass_from_abi(code: u32) -> Result<Option<bool>, u32> {
        match code {
            0 => Ok(None),
            1 => Ok(Some(false)),
            2 => Ok(Some(true)),
            _ => Err(code),
        }
    }

    /// The switch's own spellings, which the load's `ignis.runtime.decode_routes`
    /// line reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vendored => "vendored",
            Self::Ours => "ours",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The leaf's codes, and the switch's spellings.
    #[test]
    fn the_hq_decode_attention_routes_are_the_headers_codes() {
        assert_eq!(HqDecodeAttention::from_abi(0), Some(HqDecodeAttention::Vendored));
        assert_eq!(HqDecodeAttention::from_abi(1), Some(HqDecodeAttention::Ours));
        assert_eq!(HqDecodeAttention::from_abi(2), None);
        assert_eq!(
            (HqDecodeAttention::Vendored.as_str(), HqDecodeAttention::Ours.as_str()),
            ("vendored", "ours")
        );
    }

    /// #688, #778: the extended round's codes, `enum ignis_extended_attention`
    /// and `enum ignis_extended_one_pass`.
    #[test]
    fn the_extended_round_routes_are_the_headers_codes() {
        assert_eq!(HqDecodeAttention::from_extended_abi(0), Ok(None));
        assert_eq!(HqDecodeAttention::from_extended_abi(1), Ok(Some(HqDecodeAttention::Vendored)));
        assert_eq!(HqDecodeAttention::from_extended_abi(2), Ok(Some(HqDecodeAttention::Ours)));
        assert_eq!(HqDecodeAttention::from_extended_abi(3), Err(3));
        assert_eq!(HqDecodeAttention::one_pass_from_abi(0), Ok(None));
        assert_eq!(HqDecodeAttention::one_pass_from_abi(1), Ok(Some(false)));
        assert_eq!(HqDecodeAttention::one_pass_from_abi(2), Ok(Some(true)));
        assert_eq!(HqDecodeAttention::one_pass_from_abi(3), Err(3));
    }
}
