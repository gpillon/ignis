//! `struct ignis_decode_options` and `struct ignis_prefill_options`
//! (`kernel/include/ignis_step.h`) as plain `repr(C)` mirrors: no kernel is
//! needed to lay them out, so their layout pins run in the CPU suite (GitHub
//! #340, #520) while [`crate::step`], which fills them, is `cuda`-only.

#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::ffi::c_void;

/// 1:1 with `struct ignis_decode_options` (ADR 0016; P5-04, GitHub
/// #153). `size` must be `sizeof(struct ignis_decode_options)`; a null
/// options pointer is today's round.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IgnisDecodeOptions {
    pub size: u32,
    pub speculative_window: u32,
    pub drafts: *const i32,
    pub draft_counts: *const u32,
    pub out_committed_counts: *mut i32,
    /// P5-05 (GitHub #155): each lane's extent this round, or null.
    pub out_extents: *mut u32,
    /// P6-06 (GitHub #242): each lane's committed token's probability
    /// within its own permitted set, or 0 for a lane that declared
    /// none. Null asks for nothing. One float per lane rather than a
    /// logits row — the per-digit confidence a number's uncertainty is
    /// summed from has to come from somewhere, and this is the cheapest
    /// thing that is not the host reading logits (ADR 0034).
    pub out_permitted_probs: *mut f32,
    /// GitHub #302: each lane's n-gram table rows on a Flash-Next load,
    /// host `[batch][16][90]` (a verify round: `[batch][window + 1]
    /// [16][90]`); null on the 27B.
    pub ngram_rows: *const u8,
    /// GitHub #307: a Flash-Next MTP load's drafts for each lane's next
    /// round, `[batch][window]`; null asks for nothing.
    pub out_drafts: *mut i32,
    /// GitHub #315 (ADR 0048): per lane, 1 when the round redirected the
    /// lane's successor to its `reasoning_close_id`, else 0; null asks
    /// for nothing.
    pub out_reasoning_redirected: *mut i32,
    /// GitHub #329 item 5 (ADR 0056): a Flash-Next round's BF16 logits,
    /// every row its head produced (`[batch][vocab]`, a verify round
    /// `[batch][window + 1][vocab]`); null asks for nothing.
    pub out_logits: *mut u16,
    /// GitHub #267, test-only: a verify round's teacher forcing, host
    /// `[batch][window + 1]`, or null -- see
    /// `step::decode_program_verify_forced`.
    pub forced_tokens: *const i32,
    /// A Flash-Next plain round's host side, timed by the round
    /// ([`IgnisRoundHostTimes`]); null asks for nothing.
    pub out_host_times: *mut IgnisRoundHostTimes,
}

/// 1:1 with `struct ignis_round_host_times`: a Flash-Next plain round's
/// host segments in nanoseconds, each ending where the next begins, and,
/// one round late, the previous timed round's graph on the device and the
/// device's gap from it to this round (0 without one). `replayed` is 1 for
/// a round that replayed its captured graph; a round that wrote nothing
/// leaves it 0. `rows_after_launch` is 1 when the rows' source ran after
/// the graph's launch, inside `wait_nanos`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnisRoundHostTimes {
    pub prepare_nanos: u64,
    pub staging_nanos: u64,
    pub launch_nanos: u64,
    pub wait_nanos: u64,
    pub commit_nanos: u64,
    pub device_nanos: u64,
    pub device_gap_nanos: u64,
    pub replayed: u32,
    pub rows_after_launch: u32,
}

/// 1:1 with `struct ignis_verify_round_times`: a Flash-Next verify round's
/// host segments in nanoseconds, each ending where the next begins, and,
/// one round late, the previous timed verify round's pass, cut and commit
/// on the device and the device's gap from the previous timed round of
/// either kind to this one (0 without one). `size` is set by the caller;
/// `replayed` is 1 for a round that replayed both its graphs, and a round
/// that wrote nothing leaves it 0. `rows_after_launch` is 1 when the rows'
/// source ran after the pass's launch, inside `wait_nanos`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnisVerifyRoundTimes {
    pub size: u32,
    pub replayed: u32,
    pub prepare_nanos: u64,
    pub staging_nanos: u64,
    pub launch_nanos: u64,
    pub wait_nanos: u64,
    pub cut_nanos: u64,
    pub commit_launch_nanos: u64,
    pub commit_wait_nanos: u64,
    pub commit_nanos: u64,
    pub device_pass_nanos: u64,
    pub device_cut_nanos: u64,
    pub device_commit_nanos: u64,
    pub device_gap_nanos: u64,
    pub rows_after_launch: u32,
    pub reserved: u32,
}

impl IgnisVerifyRoundTimes {
    /// An empty record with its `size` set, as the leaf asks.
    pub fn sized() -> Self {
        Self { size: std::mem::size_of::<Self>() as u32, ..Self::default() }
    }
}

/// 1:1 with `struct ignis_ngram_rows_source`: a deferred round's n-gram
/// rows, which the leaf asks for through `fill` (after the graph's launch
/// on a load whose graphs hold the n-gram gate, before its staging
/// otherwise); the device waits at most `wait_nanos` for them.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IgnisNgramRowsSource {
    pub size: u32,
    pub reserved: u32,
    pub wait_nanos: u64,
    pub fill: Option<unsafe extern "C" fn(context: *mut c_void, rows: *mut u8, bytes: u64) -> i32>,
    pub context: *mut c_void,
}

/// The Rust side of an [`IgnisNgramRowsSource`]: the caller's fill, and
/// the error it returned, which the leaf cannot carry back. A panic in the
/// fill is caught at the boundary and kept as its error.
pub struct RowsFill<'a> {
    fill: &'a mut dyn FnMut(&mut [u8]) -> Result<(), String>,
    pub error: Option<String>,
}

impl<'a> RowsFill<'a> {
    pub fn new(fill: &'a mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Self {
        Self { fill, error: None }
    }

    /// The source the leaf calls, pointing at `self`, which must stay put
    /// and outlive the call it is handed to.
    pub fn source(&mut self, wait_nanos: u64) -> IgnisNgramRowsSource {
        IgnisNgramRowsSource {
            size: std::mem::size_of::<IgnisNgramRowsSource>() as u32,
            reserved: 0,
            wait_nanos,
            fill: Some(fill_rows),
            context: (self as *mut Self).cast(),
        }
    }
}

/// `fill`'s trampoline: 0 when the caller's fill wrote the rows, -1 when it
/// returned an error or panicked (kept in its [`RowsFill`]).
unsafe extern "C" fn fill_rows(context: *mut c_void, rows: *mut u8, bytes: u64) -> i32 {
    // SAFETY: `context` is the `RowsFill` that made the source, alive for
    // the call (`RowsFill::source`); `rows` is the leaf's `bytes`-long block.
    let state = unsafe { &mut *context.cast::<RowsFill<'_>>() };
    let out = unsafe { std::slice::from_raw_parts_mut(rows, bytes as usize) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.fill)(out))) {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => {
            state.error = Some(error);
            -1
        }
        Err(_) => {
            state.error = Some("the n-gram rows' fill panicked".to_string());
            -1
        }
    }
}

/// 1:1 with `struct ignis_prefill_options` (ADR 0016, P2-02, GitHub
/// #84). `size` must be `sizeof(struct ignis_prefill_options)`; the
/// leaf rejects a size it does not recognize.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IgnisPrefillOptions {
    pub size: u32,
    pub route: i32,
    pub compute_policy: i32,
    /// GitHub #178: the span's axis-major `[3, T]` positions, or null
    /// for a text span (whose media fields are then empty).
    pub mrope_positions: *const i32,
    pub rope_delta: i32,
    pub media_column_count: u32,
    pub media: *const IgnisMediaEmbedding,
    pub media_scatter_indices: *const i32,
    pub media_first_column: u32,
    /// P6-06 (GitHub #242): the span's own draw's probability within its
    /// permitted set, or null. A constrained run's **first** token is
    /// drawn here — a decode round returns the successor the previous
    /// call made ready — so this is where its confidence comes back.
    pub out_permitted_prob: *mut f32,
    /// GitHub #260 (ADR 0038): the attention readout — none when the
    /// ordinal is negative. One query head of one GQA layer at the
    /// span's last position, over the keys of
    /// `[attention_key_begin, + attention_key_count)` as that layer's
    /// attention read them; one pre-softmax score per key into
    /// `out_attention_scores`, and `*out_attention_read` 1 when the leaf
    /// could read them, 0 when it could not.
    pub attention_gqa_ordinal: i32,
    pub attention_query_head: i32,
    pub attention_key_begin: i64,
    pub attention_key_count: i64,
    pub out_attention_scores: *mut f32,
    pub out_attention_read: *mut i32,
    /// GitHub #263 (ADR 0039): the head set read beside the attention
    /// readout, or none when `attention_set_count` is 0. Head `i` is
    /// query head `attention_set_query_heads[i]` of GQA layer
    /// `attention_set_gqa_ordinals[i]`; its argmax over the span minus
    /// the `attention_excluded` span-relative keys lands in
    /// `out_attention_set_argmax[i]`. Every armed layer must read, or
    /// `*out_attention_read` is 0.
    pub attention_set_count: u32,
    pub attention_set_gqa_ordinals: *const i32,
    pub attention_set_query_heads: *const i32,
    pub attention_excluded_count: u32,
    pub attention_excluded: *const i32,
    pub out_attention_set_argmax: *mut i32,
    /// GitHub #264 (ADR 0040): with the set, head `i`'s own score at its
    /// argmax, and the four scores around it — the argmax's left, right,
    /// up and down neighbours in an image grid of `attention_grid_cols`
    /// columns, `NaN` for one off the grid.
    pub attention_grid_cols: u32,
    pub out_attention_set_peak: *mut f32,
    pub out_attention_set_neighbours: *mut f32,
    /// The measurement readout: every position's BF16 logits, host,
    /// `[num_tokens][vocab]` ([`super::prefill_program_span_logits`]).
    pub out_span_logits: *mut u16,
    /// GitHub #275 (ADR 0041): with the set, every head's whole row,
    /// host, `[attention_set_count][attention_key_count]`, or null. With
    /// rows the grid's columns may be 0 and the neighbours null.
    pub out_attention_set_rows: *mut f32,
    /// GitHub #302: the span's n-gram table rows on a Flash-Next load,
    /// host `[num_tokens][16][90]`; null on the 27B.
    pub ngram_rows: *const u8,
    /// GitHub #315 (ADR 0048): 1 when the span's draw was redirected to
    /// its `reasoning_close_id`, else 0; null asks for nothing.
    pub out_reasoning_redirected: *mut i32,
    /// GitHub #506: the first absolute position whose feature taps a
    /// later drafter window reads. The span taps from the later of its
    /// last 2048 positions and this; 0 is that span rule alone.
    pub drafter_floor: u64,
    /// GitHub #519: the prompt token after the span, or -1 on the
    /// prompt's last span. With a token the leaf runs no output head and
    /// draws nothing, unless `keeps_draw`; Flash-Next's MTP head builds
    /// its entry at the span's last position from it (GitHub #520).
    pub next_prompt_token: i32,
    /// GitHub #520: nonzero when a prefix image or a prompt checkpoint
    /// retains the state after the span, which then draws with a next
    /// prompt token too, as the image carries the draw.
    pub keeps_draw: i32,
}

/// Opaque `struct ignis_media_embedding` (GitHub #178).
#[repr(C)]
pub struct IgnisMediaEmbedding {
    _private: [u8; 0],
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GitHub #267: `ignis_decode_options` with the teacher forcing appended
    /// after every field the serving path set then, and the round's host
    /// times after it. uint32 size and window, then eleven pointers; the leaf
    /// pins the same numbers (kernel/include/ignis_step.h) and refuses any
    /// other `size`.
    #[test]
    fn the_decode_options_mirror_is_the_leaf_structs_layout() {
        assert_eq!(std::mem::size_of::<IgnisDecodeOptions>(), 96);
        assert_eq!(std::mem::offset_of!(IgnisDecodeOptions, out_logits), 72);
        assert_eq!(std::mem::offset_of!(IgnisDecodeOptions, forced_tokens), 80);
        assert_eq!(std::mem::offset_of!(IgnisDecodeOptions, out_host_times), 88);
    }

    /// `ignis_round_host_times`: seven u64 segments and spans, then two u32;
    /// the leaf pins the same numbers.
    #[test]
    fn the_round_host_times_mirror_is_the_leaf_structs_layout() {
        assert_eq!(std::mem::size_of::<IgnisRoundHostTimes>(), 64);
        assert_eq!(std::mem::offset_of!(IgnisRoundHostTimes, device_nanos), 40);
        assert_eq!(std::mem::offset_of!(IgnisRoundHostTimes, device_gap_nanos), 48);
        assert_eq!(std::mem::offset_of!(IgnisRoundHostTimes, replayed), 56);
        assert_eq!(std::mem::offset_of!(IgnisRoundHostTimes, rows_after_launch), 60);
    }

    /// `ignis_verify_round_times`: two u32, twelve u64 segments and spans,
    /// two u32; the leaf pins the same numbers.
    #[test]
    fn the_verify_round_times_mirror_is_the_leaf_structs_layout() {
        assert_eq!(std::mem::size_of::<IgnisVerifyRoundTimes>(), 112);
        assert_eq!(std::mem::offset_of!(IgnisVerifyRoundTimes, prepare_nanos), 8);
        assert_eq!(std::mem::offset_of!(IgnisVerifyRoundTimes, device_pass_nanos), 72);
        assert_eq!(std::mem::offset_of!(IgnisVerifyRoundTimes, device_gap_nanos), 96);
        assert_eq!(std::mem::offset_of!(IgnisVerifyRoundTimes, rows_after_launch), 104);
        assert_eq!(IgnisVerifyRoundTimes::sized().size, 112);
    }

    /// `ignis_ngram_rows_source`: two u32, the bound, the fill and its
    /// context; the leaf pins the same numbers.
    #[test]
    fn the_rows_source_mirror_is_the_leaf_structs_layout() {
        assert_eq!(std::mem::size_of::<IgnisNgramRowsSource>(), 32);
        assert_eq!(std::mem::offset_of!(IgnisNgramRowsSource, wait_nanos), 8);
        assert_eq!(std::mem::offset_of!(IgnisNgramRowsSource, fill), 16);
        assert_eq!(std::mem::offset_of!(IgnisNgramRowsSource, context), 24);
    }

    fn call(source: &IgnisNgramRowsSource, rows: &mut [u8]) -> i32 {
        let fill = source.fill.expect("a fill");
        unsafe { fill(source.context, rows.as_mut_ptr(), rows.len() as u64) }
    }

    /// The leaf's call reaches the caller's fill with its block, and comes
    /// back 0 with the rows written.
    #[test]
    fn a_source_hands_the_leafs_block_to_the_fill() {
        let mut fill = |out: &mut [u8]| -> Result<(), String> {
            for (i, byte) in out.iter_mut().enumerate() {
                *byte = i as u8;
            }
            Ok(())
        };
        let mut state = RowsFill::new(&mut fill);
        let source = state.source(7_000);
        assert_eq!(source.size, 32);
        assert_eq!(source.wait_nanos, 7_000);
        let mut rows = vec![0u8; 40];
        assert_eq!(call(&source, &mut rows), 0);
        assert_eq!(rows, (0..40).collect::<Vec<u8>>());
        assert_eq!(state.error, None);
    }

    /// A fill's error, and a panic, come back as -1 with the error kept for
    /// the caller; the panic never crosses into the leaf.
    #[test]
    fn a_failed_or_panicking_fill_answers_minus_one_and_keeps_why() {
        let mut failing = |_: &mut [u8]| -> Result<(), String> { Err("n-gram read 3: gone".to_string()) };
        let mut state = RowsFill::new(&mut failing);
        let source = state.source(1);
        assert_eq!(call(&source, &mut [0u8; 8]), -1);
        assert_eq!(state.error.as_deref(), Some("n-gram read 3: gone"));

        let mut panicking = |_: &mut [u8]| -> Result<(), String> { panic!("a reader thread stopped") };
        let mut state = RowsFill::new(&mut panicking);
        let source = state.source(1);
        assert_eq!(call(&source, &mut [0u8; 8]), -1);
        assert_eq!(state.error.as_deref(), Some("the n-gram rows' fill panicked"));
    }

    /// GitHub #520: `keeps_draw` filled the tail padding after
    /// `next_prompt_token`, so `size` alone no longer tells the layout before
    /// it from the layout after. The leaf pins the same numbers
    /// (kernel/include/ignis_step.h), as for the decode options.
    #[test]
    fn the_prefill_options_mirror_is_the_leaf_structs_layout() {
        assert_eq!(std::mem::size_of::<IgnisPrefillOptions>(), 224);
        assert_eq!(std::mem::offset_of!(IgnisPrefillOptions, out_reasoning_redirected), 200);
        assert_eq!(std::mem::offset_of!(IgnisPrefillOptions, drafter_floor), 208);
        assert_eq!(std::mem::offset_of!(IgnisPrefillOptions, next_prompt_token), 216);
        assert_eq!(std::mem::offset_of!(IgnisPrefillOptions, keeps_draw), 220);
    }
}
