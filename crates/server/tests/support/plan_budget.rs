//! Two VRAM plans of one test on one card, one budget (#896). Each plan reads
//! the card's free memory, and on a shared card that reading moves between
//! two plans: on 0.11.3's release check (2026-12-07), with a desktop on the
//! card, `flash_next_serving_gpu`'s second plan read 262,144 bytes less, then
//! 4,653,056 bytes less; on 2026-12-08 57,344,000 bytes more, the two plans
//! otherwise apart by exactly the chunk's cost of 2026-11-06; and
//! `vram_reload_gpu` recorded the card's free memory moving by 84 MB within
//! one reload on 2026-10-15. So two budgets are one within
//! [`BUDGET_JITTER_BYTES`], not to the byte. Included via `#[path]` by
//! `flash_next_serving_gpu`; `server_cpu`'s `plan_budget` checks the bound and
//! the message.

/// How far apart two plans' budgets, read moments apart on one card, may be
/// and still be one budget: about three times the largest movement recorded
/// (84 MB), and about 0.9% of the RTX 5090's 29.8 GB budget, near the 1%
/// `vram_reload_gpu` holds its pages to. Below the 617,001,830 bytes of room
/// `flash_next_serving_gpu`'s cost assertion has above the chunk's cost of
/// 1,100,985,088 bytes, which a difference in the budgets adds to the cost it
/// reads, so a difference let through here does not fail that assertion by
/// itself; and a quarter of that cost, so a budget that moved with the chunk
/// still fails.
pub const BUDGET_JITTER_BYTES: u64 = 256 << 20;

/// Why `first` and `second`, two plans' budgets in bytes, are not one budget:
/// more than [`BUDGET_JITTER_BYTES`] apart, both named with the difference.
/// `None` when they are within it, in either order.
pub fn apart(first: u64, second: u64) -> Option<String> {
    let difference = first.abs_diff(second);
    (difference > BUDGET_JITTER_BYTES).then(|| {
        format!(
            "one card, one budget (#896): the plans' budgets are {first} and {second} bytes, {difference} bytes ({:.2} MiB) apart, \
             more than the {BUDGET_JITTER_BYTES} bytes a free-memory reading moves on a shared card",
            difference as f64 / (1u64 << 20) as f64,
        )
    })
}
