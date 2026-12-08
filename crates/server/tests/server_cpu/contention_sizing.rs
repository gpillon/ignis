//! The KV contention tests' request sizes (#911), on the CPU: the pages a
//! request reserves as the scheduler counts them, and a last baseline long
//! enough for any move's window.

use crate::contention_sizing_support as sizing;

/// #897's analysis of `kv_disk_contention_gpu`: A2, F at its old 64 tokens,
/// and G, against a pool of one context.
#[test]
fn a_reservation_is_its_prompt_and_max_tokens_in_whole_pages() {
    assert_eq!(sizing::reserved_pages(210_000, 8000), 3_407, "A2");
    assert_eq!(sizing::reserved_pages(16_384, 64), 257, "F at 64 tokens");
    assert_eq!(sizing::reserved_pages(40_000, 1), 626, "G");
    assert_eq!(sizing::reserved_pages(16_384, 0), 256, "a whole number of pages");
}

#[test]
fn a_quiet_move_keeps_the_baseline_at_800_tokens() {
    assert_eq!(sizing::baseline_tokens(0), sizing::BASELINE_TOKENS);
    assert_eq!(sizing::baseline_tokens(104), 800, "12-08's quiet move out");
    assert_eq!(sizing::baseline_tokens(400), 800);
}

#[test]
fn a_longer_move_doubles_into_the_baseline() {
    assert_eq!(sizing::baseline_tokens(401), 802);
    assert_eq!(sizing::baseline_tokens(1_249), 2_498, "12-07's move out on a busy volume");
}

/// The pair decodes a step a token past its prefill, so it has a token less
/// than its `max_tokens` of steady steps: as many as the move's, at any pace.
/// The move's steps are those B1 decoded in, at most its 2,000 tokens.
#[test]
fn the_baseline_has_as_many_steady_steps_as_any_move() {
    for steps in 0..=2_000usize {
        let steady = sizing::baseline_tokens(steps) as usize - 1;
        assert!(steady >= steps.max(1), "{steps} steps: {steady} steady");
    }
}
