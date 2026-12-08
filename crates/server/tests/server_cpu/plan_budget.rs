//! Two VRAM plans' budgets on one card held as one budget (#896), on the CPU:
//! within the jitter of a free-memory reading on a shared card, and, past it,
//! refused naming both budgets and the difference.

use crate::plan_budget_support as plan_budget;

/// 0.11.3's release check (2026-12-07), with a desktop on the card: the
/// second plan's budget lower each time, by a different amount.
#[test]
fn the_two_readings_of_the_0_11_3_release_check_are_one_budget() {
    assert_eq!(plan_budget::apart(29_843_910_656, 29_843_648_512), None, "262,144 bytes apart");
    assert_eq!(plan_budget::apart(29_561_544_704, 29_556_891_648), None, "4,653,056 bytes apart");
}

/// 2026-12-08, with a desktop on the card: the second plan's budget higher,
/// by 57,344,000 bytes, the two plans otherwise the cost of 2026-11-06 apart.
#[test]
fn the_reading_of_12_08_with_the_second_budget_higher_is_one_budget() {
    assert_eq!(plan_budget::apart(29_745_451_008, 29_802_795_008), None, "57,344,000 bytes apart");
}

#[test]
fn equal_budgets_are_one_budget_and_the_order_does_not_matter() {
    assert_eq!(plan_budget::apart(29_843_910_656, 29_843_910_656), None);
    assert_eq!(plan_budget::apart(29_556_891_648, 29_561_544_704), None, "the first plan's budget lower");
}

#[test]
fn the_bound_is_one_budget_and_a_byte_past_it_is_not() {
    let budget = 29_843_910_656;
    assert_eq!(plan_budget::apart(budget, budget - plan_budget::BUDGET_JITTER_BYTES), None, "exactly the bound");
    let reason = plan_budget::apart(budget, budget - plan_budget::BUDGET_JITTER_BYTES - 1).expect("a byte past the bound");
    assert!(reason.contains(&format!("{budget} and {} bytes", budget - plan_budget::BUDGET_JITTER_BYTES - 1)), "both budgets: {reason}");
    assert!(reason.contains(&format!("{} bytes", plan_budget::BUDGET_JITTER_BYTES + 1)), "the difference: {reason}");
}

/// What the assertion is there to catch: a budget that moved with the prefill
/// chunk, by the 1,100,985,088 bytes the 8,192-token chunk costs the expert
/// cache against the 1,024-token one (2026-11-06, and 2026-12-08's two plans
/// apart from their budgets).
#[test]
fn a_budget_that_moved_with_the_chunk_is_refused_naming_both_and_the_difference() {
    let reason = plan_budget::apart(29_802_795_008, 28_701_809_920).expect("1.03 GiB apart");
    assert!(reason.contains("29802795008 and 28701809920 bytes"), "both budgets: {reason}");
    assert!(reason.contains("1100985088 bytes (1049.98 MiB) apart"), "the difference: {reason}");
}
