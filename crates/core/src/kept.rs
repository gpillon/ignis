//! Whose prompts are kept while a request is in flight (GitHub #1030, ADR
//! 0023): retained state a `/v1/decide` request has kept is not given up for
//! a retained slot until that request ends, whatever its class.
//!
//! The server holds one [`InFlight`] for as long as it answers the request,
//! and each prompt it asks of the engine carries a [`KeptFor`] to it. The
//! retained state those prompts keep or resume from is marked with it
//! ([`Keepers`]). Nothing says the request ended: its [`InFlight`] is dropped,
//! answered, refused, timed out or its client gone, and every mark it left
//! stops counting there and then.

use std::sync::{Arc, Weak};

/// A request the server is answering: what it keeps is protected until this
/// is dropped.
#[derive(Debug, Default)]
pub struct InFlight(Arc<()>);

impl InFlight {
    pub fn new() -> Self {
        Self::default()
    }

    /// What this request's prompts carry to the engine.
    pub fn kept_for(&self) -> KeptFor {
        KeptFor(Arc::downgrade(&self.0))
    }
}

/// The request a prompt is asked for, which may have ended since.
#[derive(Debug, Clone)]
pub struct KeptFor(Weak<()>);

impl KeptFor {
    fn in_flight(&self) -> bool {
        self.0.strong_count() > 0
    }

    fn is(&self, other: &KeptFor) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

/// The requests a piece of retained state is kept for.
#[derive(Debug, Clone, Default)]
pub struct Keepers(Vec<KeptFor>);

impl Keepers {
    /// Keep it for `request` too; those that ended are forgotten here, so the
    /// list is never longer than the requests in flight.
    pub fn add(&mut self, request: &KeptFor) {
        self.0.retain(|k| k.in_flight() && !k.is(request));
        self.0.push(request.clone());
    }

    /// Whether a request still in flight keeps it.
    pub fn any(&self) -> bool {
        self.0.iter().any(KeptFor::in_flight)
    }

    /// Whether `request` is the only one in flight that keeps it.
    pub fn only(&self, request: &KeptFor) -> bool {
        self.any() && self.0.iter().all(|k| k.is(request) || !k.in_flight())
    }
}
