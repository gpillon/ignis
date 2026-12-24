//! What a decision's prompts keep is kept while a step of it still follows
//! (GitHub #1030, ADR 0023): retained state such a prompt leaves or finds is
//! not given up for a retained slot until then, whatever its class.
//!
//! The server opens a [`KeptScope`] around prompts that follow one another: a
//! group of a `/v1/decide` request's questions with their later steps. Each of
//! those prompts carries a [`KeptFor`] to it, and the retained state they keep
//! or resume from is marked with it ([`Keepers`]). Nothing tells the engine
//! that a scope closed: the [`KeptScope`] is dropped, its steps answered,
//! refused or timed out or the request's client gone, and every mark it left
//! stops counting there and then.

use std::sync::{Arc, Weak};

/// The time over which prompts that follow one another are asked: what they
/// keep is protected until this is dropped.
#[derive(Debug, Default)]
pub struct KeptScope(Arc<()>);

impl KeptScope {
    pub fn new() -> Self {
        Self::default()
    }

    /// What the prompts asked in this scope carry to the engine.
    pub fn kept_for(&self) -> KeptFor {
        KeptFor(Arc::downgrade(&self.0))
    }
}

/// The scope a prompt is asked in, which may have closed since.
#[derive(Debug, Clone)]
pub struct KeptFor(Weak<()>);

impl KeptFor {
    fn is_open(&self) -> bool {
        self.0.strong_count() > 0
    }

    fn is(&self, other: &KeptFor) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

/// The scopes a piece of retained state is kept for. It is **kept** while one
/// of them is open.
#[derive(Debug, Clone, Default)]
pub struct Keepers(Vec<KeptFor>);

impl Keepers {
    /// Keep it for `scope` too; those that closed are forgotten here, so the
    /// list is never longer than the scopes open.
    pub fn add(&mut self, scope: &KeptFor) {
        self.0.retain(|k| k.is_open() && !k.is(scope));
        self.0.push(scope.clone());
    }

    /// Whether an open scope keeps it.
    pub fn any(&self) -> bool {
        self.0.iter().any(KeptFor::is_open)
    }

    /// Whether `scope` is the only open one that keeps it.
    pub fn only(&self, scope: &KeptFor) -> bool {
        self.any() && self.0.iter().all(|k| k.is(scope) || !k.is_open())
    }
}
