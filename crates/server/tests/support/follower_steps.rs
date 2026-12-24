//! GitHub #1025: how many **follower steps** -- requests a decision asks after
//! one of its own, over the prompt that one kept -- claimed that prompt, as
//! the server counts them (`ignis_decide_follower_steps_total`). Mounted by
//! the GPU tests of the routes that ask one.

use ignis_server::Server;
use ignis_server::metrics::{FollowerPrefix, FollowerStep};

/// The counts of a server's follower steps at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FollowerSteps([[u64; 3]; 3]);

const STEPS: [FollowerStep; 3] = [FollowerStep::Reading, FollowerStep::Found, FollowerStep::Reasoned];
const PREFIXES: [FollowerPrefix; 3] = [FollowerPrefix::Claimed, FollowerPrefix::Lost, FollowerPrefix::Unkept];

impl FollowerSteps {
    /// `server`'s counts now; it has its metrics on.
    pub fn of(server: &Server) -> Self {
        let metrics = server.metrics.as_ref().expect("the server counts: with_metrics");
        Self(STEPS.map(|step| PREFIXES.map(|prefix| metrics.follower_steps(step, prefix))))
    }

    /// What was counted since `before`.
    pub fn since(self, before: Self) -> Self {
        Self(std::array::from_fn(|step| std::array::from_fn(|prefix| self.0[step][prefix] - before.0[step][prefix])))
    }

    /// Whether every heads reading and every `found` step claimed the prompt
    /// kept for it: what a `locate` holds to on a server with no other
    /// traffic, whatever number of questions one request asks.
    pub fn locates_all_claimed(&self) -> bool {
        self.0[..2].iter().all(|&[_, lost, unkept]| lost == 0 && unkept == 0)
    }

    /// Whether no step found the prompt kept for it gone.
    #[allow(dead_code)] // Not every test that mounts this file asks.
    pub fn none_lost(&self) -> bool {
        self.0.iter().all(|&[_, lost, _]| lost == 0)
    }

    /// Each step that was asked, "claimed/lost/unkept".
    pub fn line(&self) -> String {
        let named = ["readings", "found steps", "reasoned reads"];
        let asked = named.iter().zip(self.0).filter(|(_, counts)| counts.iter().sum::<u64>() > 0);
        let lines: Vec<String> = asked.map(|(name, [claimed, lost, unkept])| format!("{name} {claimed} claimed, {lost} lost, {unkept} unkept")).collect();
        lines.join("; ")
    }
}
