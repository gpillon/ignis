//! The KV contention tests' request sizes, held to what each scenario needs
//! whatever the volume's pace (#911). `kv_disk_contention_gpu` checks its pool
//! with [`reserved_pages`]; `live_move_contention_gpu` sizes its last baseline
//! with [`baseline_tokens`]. Included via `#[path]` by the two tests;
//! `server_cpu`'s `contention_sizing` checks the arithmetic.

// Each binary uses a subset of it.
#![allow(dead_code)]

/// The tokens a KV page holds on Flash-Next.
pub const PAGE_TOKENS: u32 = 64;

/// The fewest tokens `live_move_contention_gpu`'s last baseline pair, B1' and
/// B2', decodes: 799 steady steps, against a quiet move's 104.
pub const BASELINE_TOKENS: u32 = 800;

/// The KV pages a request of `prompt` tokens generating `max_tokens`
/// reserves, as the scheduler counts them (`ConcreteScheduler::reservation`):
/// both, in whole pages.
pub fn reserved_pages(prompt: u32, max_tokens: u32) -> u32 {
    (prompt + max_tokens).div_ceil(PAGE_TOKENS)
}

/// B1' and B2''s `max_tokens` once the leg's longest move took
/// `longest_move_steps` steps at width 2: [`BASELINE_TOKENS`], or twice the
/// move when that is more. The baseline window is as many of the pair's
/// steady steps as the move's, from the middle of their run, and the pair
/// decodes a step a token past its prefill, so the window fits whatever the
/// move's pace: on 2026-12-07 a busy volume's move out took 1,249 steps,
/// against the 799 a pair of 800 tokens had.
pub fn baseline_tokens(longest_move_steps: usize) -> u32 {
    u32::try_from(longest_move_steps.saturating_mul(2)).unwrap_or(u32::MAX).max(BASELINE_TOKENS)
}
