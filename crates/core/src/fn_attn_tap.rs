//! Test-only attention-score tap of the Flash-Next program
//! (`kernel/include/ignis_fn_attention_tap.h`, GitHub #1010).
//!
//! Qwen4-35B-A3B's attention never materializes its scores, so nothing could
//! read what its heads score. Armed, the program scores the query row of one
//! cache position -- a prefill's last -- in every armed attention layer, for
//! each query head, over a named span of keys: `q . k / 16` before the
//! softmax, from the query row as the layer roped it and each key as the
//! attention read it, after the attention of the prompt chunk that holds the
//! position.
//!
//! Two readings ([`AttentionScores::read`], [`AttentionScores::every`]):
//! past `dense_threshold()` visible keys (2,051) a row reads only the keys its
//! indexer lists, so the first gives the scores of the keys the attention
//! read and `-inf` on the others (a softmax over the span then weighs what the
//! attention weighed), the second every key of the span. Below the threshold
//! the row reads every key and the two are the same bits.
//!
//! For a reference outside the program, the tap also copies, on request
//! ([`ScoreTap::reference_positions`]), the query row and every key before
//! the cache, and [`AttentionScores::reference`] scores them on the host.
//!
//! Gated behind the non-default `attn-tap` feature, the 27B's
//! ([`crate::attn_tap`]): no production build declares these symbols, so
//! none can arm the tap; the only production-side trace is the disarmed flag
//! load in the program's attention.

use std::ffi::{CStr, c_char};
use std::ops::Range;

/// Head dimension of the program's attention.
///
/// This and the constants below restate the program's geometry (the
/// indexer's for [`DENSE_KEYS`],
/// [`crate::compute::IndexerGeometry::dense_threshold`]): the kernel's tap
/// checks its own copy against the geometry when it records, this test-only
/// side checks none, so a change of the geometry changes them here too.
pub const HEAD_DIM: usize = 256;
/// KV heads per attention layer; query head `h` reads KV head
/// `h / (q_heads / KV_HEADS)`.
pub const KV_HEADS: usize = 2;
/// Qwen4-35B-A3B's query heads per attention layer.
pub const QWEN4_Q_HEADS: usize = 16;
/// Qwen4-35B-A3B's attention layers.
pub const QWEN4_ATTENTION_LAYERS: usize = 10;
/// The most visible keys a row reads densely (the geometry's
/// `dense_threshold()`: an indexer budget of 2,048 plus a block of 4, less
/// one); past it a row reads the keys its indexer lists.
pub const DENSE_KEYS: usize = 2_051;

mod ffi {
    use super::c_char;

    unsafe extern "C" {
        pub fn ignis_fn_attention_tap_arm(
            attn_ordinals: *const i32,
            n_layers: i32,
            q_heads: i32,
            query_position: i64,
            key_begin: i64,
            key_count: i64,
            read_out: *mut f32,
            every_out: *mut f32,
            q_out: *mut u16,
            k_out: *mut u16,
            max_positions: i64,
        ) -> i32;
        pub fn ignis_fn_attention_tap_disarm(seen: *mut i32, read_keys: *mut i64, k_rows: *mut i64) -> i32;
        pub fn ignis_fn_attention_tap_last_error() -> *const c_char;
    }
}

fn last_error() -> String {
    let msg = unsafe { CStr::from_ptr(ffi::ignis_fn_attention_tap_last_error()) };
    msg.to_string_lossy().into_owned()
}

/// What one armed prefill scores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreTap {
    /// The attention layers, by their place among the model's (0..10 on
    /// Qwen4-35B-A3B), each at most once.
    pub ordinals: Vec<i32>,
    /// The query heads a layer has.
    pub q_heads: usize,
    /// The cache position whose row is scored: a prefill's last.
    pub query: u64,
    /// The keys scored, cache positions at or before `query`.
    pub span: Range<u64>,
    /// Copy the query row, and every key before the cache below this
    /// position, for [`AttentionScores::reference`]; 0 copies none.
    pub reference_positions: u64,
}

impl ScoreTap {
    /// Every head of every attention layer of Qwen4-35B-A3B, at `query`,
    /// over `span`.
    pub fn qwen4(query: u64, span: Range<u64>) -> Self {
        Self {
            ordinals: (0..QWEN4_ATTENTION_LAYERS as i32).collect(),
            q_heads: QWEN4_Q_HEADS,
            query,
            span,
            reference_positions: 0,
        }
    }

    /// The same, with the rows a reference reads, for every position up to
    /// the query's.
    pub fn with_reference(self) -> Self {
        Self { reference_positions: self.query + 1, ..self }
    }
}

/// What one armed prefill scored.
#[derive(Debug, Clone)]
pub struct AttentionScores {
    pub tap: ScoreTap,
    /// `[layer][q_head][key]`: the keys the attention read, `-inf` on the
    /// others; NaN in a layer the prefill never scored.
    pub read: Vec<f32>,
    /// `[layer][q_head][key]`: every key of the span.
    pub every: Vec<f32>,
    /// Per armed layer, whether the query row was scored.
    pub seen: Vec<bool>,
    /// Per armed layer, how many keys the row's attention read: every
    /// visible key on a dense call, its indexer list's length otherwise.
    pub read_keys: Vec<i64>,
    /// `[layer][q_head][HEAD_DIM]` BF16 bits, the query row; empty without a
    /// reference.
    pub q: Vec<u16>,
    /// `[layer][reference_positions][KV_HEADS][HEAD_DIM]` BF16 bits, the keys
    /// before the cache; empty without a reference.
    pub k: Vec<u16>,
    /// Per armed layer, how many key rows were copied.
    pub k_rows: Vec<i64>,
}

impl AttentionScores {
    pub fn keys(&self) -> usize {
        (self.tap.span.end - self.tap.span.start) as usize
    }

    fn at(&self, layer: usize, q_head: usize) -> Range<usize> {
        let at = (layer * self.tap.q_heads + q_head) * self.keys();
        at..at + self.keys()
    }

    /// Armed layer `layer`'s head `q_head` over the span, on the keys its
    /// attention read (`-inf` elsewhere).
    pub fn read(&self, layer: usize, q_head: usize) -> &[f32] {
        &self.read[self.at(layer, q_head)]
    }

    /// Armed layer `layer`'s head `q_head` over every key of the span.
    pub fn every(&self, layer: usize, q_head: usize) -> &[f32] {
        &self.every[self.at(layer, q_head)]
    }

    /// The host's `q . k / 16` for armed layer `layer`'s head `q_head` over
    /// the span, in f64, from the copied query row and keys before the
    /// cache: a reference outside the program. Panics without the rows.
    pub fn reference(&self, layer: usize, q_head: usize) -> Vec<f64> {
        let positions = self.tap.reference_positions as usize;
        assert!(!self.q.is_empty() && self.tap.span.end as usize <= positions, "the tap copied no rows for the span");
        let kv_head = q_head / (self.tap.q_heads / KV_HEADS);
        let q_at = (layer * self.tap.q_heads + q_head) * HEAD_DIM;
        let q: Vec<f64> = self.q[q_at..q_at + HEAD_DIM].iter().map(|&b| f64::from(bf16_to_f32(b))).collect();
        self.tap
            .span
            .clone()
            .map(|p| {
                let k_at = ((layer * positions + p as usize) * KV_HEADS + kv_head) * HEAD_DIM;
                let k = &self.k[k_at..k_at + HEAD_DIM];
                q.iter().zip(k).map(|(a, &b)| a * f64::from(bf16_to_f32(b))).sum::<f64>() / 16.0
            })
            .collect()
    }
}

/// Arm the tap as `tap` names, run `f` (one sequence's prefill), and disarm
/// -- always, even when `f` panics -- returning `f`'s value and what was
/// scored.
///
/// The arm is process-wide: nothing else may prefill while `f` runs.
pub fn with_score_tap<T>(tap: &ScoreTap, f: impl FnOnce() -> T) -> Result<(T, AttentionScores), String> {
    if tap.span.start >= tap.span.end || tap.span.end > tap.query + 1 {
        return Err(format!("the span {:?} is not a nonempty run of keys at or before the query {}", tap.span, tap.query));
    }
    let layers = tap.ordinals.len();
    let keys = (tap.span.end - tap.span.start) as usize;
    let positions = tap.reference_positions as usize;
    // The buffers outlive the guard, which may copy into them as it disarms.
    let mut read = vec![f32::NAN; layers * tap.q_heads * keys];
    let mut every = vec![f32::NAN; read.len()];
    let mut q = vec![0u16; if positions == 0 { 0 } else { layers * tap.q_heads * HEAD_DIM }];
    let mut k = vec![0u16; layers * positions * KV_HEADS * HEAD_DIM];
    let (q_out, k_out) = match positions {
        0 => (std::ptr::null_mut(), std::ptr::null_mut()),
        _ => (q.as_mut_ptr(), k.as_mut_ptr()),
    };
    let rc = unsafe {
        ffi::ignis_fn_attention_tap_arm(
            tap.ordinals.as_ptr(),
            layers as i32,
            tap.q_heads as i32,
            tap.query as i64,
            tap.span.start as i64,
            keys as i64,
            read.as_mut_ptr(),
            every.as_mut_ptr(),
            q_out,
            k_out,
            positions as i64,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }

    struct Disarm {
        seen: Vec<i32>,
        read_keys: Vec<i64>,
        k_rows: Vec<i64>,
        done: bool,
    }
    impl Drop for Disarm {
        fn drop(&mut self) {
            if !self.done {
                unsafe {
                    ffi::ignis_fn_attention_tap_disarm(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
                }
            }
        }
    }
    let mut guard = Disarm { seen: vec![0; layers], read_keys: vec![-1; layers], k_rows: vec![0; layers], done: false };
    let value = f();
    let rc = unsafe {
        ffi::ignis_fn_attention_tap_disarm(guard.seen.as_mut_ptr(), guard.read_keys.as_mut_ptr(), guard.k_rows.as_mut_ptr())
    };
    guard.done = true;
    if rc != 0 {
        return Err(last_error());
    }
    Ok((
        value,
        AttentionScores {
            tap: tap.clone(),
            read,
            every,
            seen: guard.seen.iter().map(|&s| s != 0).collect(),
            read_keys: std::mem::take(&mut guard.read_keys),
            q,
            k,
            k_rows: std::mem::take(&mut guard.k_rows),
        },
    ))
}

/// A BF16 bit pattern as f32 (exact: BF16 is f32's top half).
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_query_head_of_qwen4_reads_its_own_kv_head() {
        // 16 query heads over 2 KV heads: eight per group, in order.
        let group = |h: usize| h / (QWEN4_Q_HEADS / KV_HEADS);
        assert_eq!((group(0), group(7), group(8), group(15)), (0, 0, 1, 1));
    }

    #[test]
    fn the_reference_scores_the_rows_of_its_head_and_position() {
        // One layer, 16 heads, three positions; head 9 lives on KV head 1.
        let tap = ScoreTap { ordinals: vec![4], q_heads: QWEN4_Q_HEADS, query: 2, span: 1..3, reference_positions: 3 };
        let mut scores = AttentionScores {
            tap,
            read: vec![0.0; QWEN4_Q_HEADS * 2],
            every: vec![0.0; QWEN4_Q_HEADS * 2],
            seen: vec![true],
            read_keys: vec![3],
            q: vec![0; QWEN4_Q_HEADS * HEAD_DIM],
            k: vec![0; 3 * KV_HEADS * HEAD_DIM],
            k_rows: vec![3],
        };
        scores.q[9 * HEAD_DIM] = 0x4000; // head 9, dim 0 = 2
        for (p, v) in [(0usize, 0x3f80u16), (1, 0x4040), (2, 0x4080)] {
            scores.k[(p * KV_HEADS + 1) * HEAD_DIM] = v; // KV head 1, dim 0 = 1, 3, 4
            scores.k[(p * KV_HEADS) * HEAD_DIM] = 0x4120; // KV head 0 must not be read
        }
        // The span's positions 1 and 2: 2 * 3 / 16 and 2 * 4 / 16.
        assert_eq!(scores.reference(0, 9), vec![0.375, 0.5]);
        // and the scores' own rows are indexed [layer][head][key]
        scores.every[9 * 2 + 1] = 7.0;
        assert_eq!(scores.every(0, 9), &[0.0, 7.0]);
    }
}
