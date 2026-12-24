//! `locate`: which **segment** of a text state — a line of a string, an
//! element of an array — an instruction names.
//!
//! Two methods (ADR 0041, ADR 0042):
//!
//! - **the head vote** (spec 18's
//!   phase B read as spec 19's track L registered it — GitHub #275, ADR
//!   0041), up to the length it was measured at;
//! - **the shortlist** (spec 22,
//!   GitHub #278, ADR 0042): attention heads narrow a very long text to a few
//!   candidates ([`reading`]) — after [`fold`]ing a log into templates, window
//!   by window for prose and record arrays — and a labelled `choice` decides
//!   among them ([`render`]), with no token generated; the same `choice` says
//!   when **nothing** answers ([`found_log`], [`found_by_none`]).
//!
//! **The vote.** The model already knows before it writes anything: at the
//! copy scaffold `{"quote":"`, a few dozen heads of the later GQA layers look
//! at the segment it is about to copy. No one of them is reliable, but they
//! fail on different questions, and a majority of them finds the segment as
//! often as a `choice` over labelled segments does
//! (`docs/findings/2026-09-27-locate-by-head-vote-go.md`). What lives here is
//! the host's whole part of it:
//!
//! - **How rows become shares** ([`segment_shares`]): one head's softmax over
//!   the span, summed per segment.
//! - **How shares become an answer** ([`read_vote`]): each head votes for
//!   the segment its question lifts most above the content-free prefill's,
//!   and the most-voted segment wins.
//!
//! Both are ported from `tools/locate-sets/score.py` (`features`,
//! `vote_reading`) and held to it by golden cases it writes
//! (`crates/core/tests/core_cpu/locate_reading.rs`).

pub mod fold;
pub mod reading;
pub mod render;

use std::ops::Range;

use crate::identity::ArtifactHash;
use crate::pointing::{PointingHead, layer_head};

/// How many segments a `locate`'s ranking names at most.
pub const RANKING_LEN: usize = 5;

/// Which reading a `locate`'s text gets (spec 22 § Solution): the kind a
/// caller names, or the one `auto` tells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Log,
    Prose,
    Records,
}

/// How a `locate` is answered (spec 22).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// The heads narrow the text to a few candidates, a labelled `choice`
    /// decides (ADR 0042).
    Shortlist,
    /// The head vote, as served before (ADR 0041).
    Vote,
}

/// What a `locate`'s text is read as (spec 22).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    /// Folded into templates and their values first ([`fold`]).
    TemplateFold,
    /// Read as it is.
    None,
}

impl Kind {
    /// The wire's spelling.
    pub fn label(self) -> &'static str {
        match self {
            Self::Log => "log",
            Self::Prose => "prose",
            Self::Records => "records",
        }
    }

    /// The compression a `locate` of this kind gets when it names none: a
    /// log is folded, prose and records are read as they are.
    pub fn default_compression(self) -> Compression {
        match self {
            Self::Log => Compression::TemplateFold,
            Self::Prose | Self::Records => Compression::None,
        }
    }
}

impl Method {
    /// The wire's spelling.
    pub fn label(self) -> &'static str {
        match self {
            Self::Shortlist => "shortlist",
            Self::Vote => "vote",
        }
    }
}

impl Compression {
    /// The wire's spelling.
    pub fn label(self) -> &'static str {
        match self {
            Self::TemplateFold => "template_fold",
            Self::None => "none",
        }
    }
}

/// Templates a fold's level 1 keeps for its labelled `choice`.
pub const SHORTLIST_TEMPLATES: usize = 5;
/// Candidates every other shortlist keeps: a fold's level-2 rows, or lines,
/// sentences or records read without a fold.
pub const SHORTLIST_LEN: usize = 16;
/// The share a candidate of the last `choice` needs to be a **pointer** —
/// chosen on spec 23's prose development split and frozen there.
pub const POINTER_SHARE: f64 = 0.05;
/// `found` below this names no segment (spec 22 § Not found). Not a
/// calibrated probability: the rule the third research round measured.
pub const FOUND_THRESHOLD: f64 = 0.5;
/// Segments with content `auto` folds to tell a log from prose.
pub const AUTO_SEGMENTS: usize = 2_000;
/// The share of those in shared templates at which `auto` says `log`.
pub const AUTO_LOG_SHARE: f64 = 0.5;

/// The option a log's or a record array's last `choice` adds for "not
/// found".
pub const NONE_LINE: &str = "No line of the evidence answers the criterion";
/// The option prose's last `choice` adds for "not found".
pub const NONE_SENTENCE: &str = "No sentence of the evidence answers the criterion";
/// The yes/no a log's last request adds, before the instruction as sent.
pub const FOUND_QUESTION: &str = "Is there a line in the evidence that answers this question: ";

/// `found` for a folded log (spec 22 § Not found): the "none" option's
/// probability `p_none` and the yes/no's `p_yes`, averaged as
/// `(1 - p_none + p_yes) / 2`.
pub fn found_log(p_none: f64, p_yes: f64) -> f64 {
    (1.0 - p_none + p_yes) / 2.0
}

/// `found` for prose and records: `1 - p_none`.
pub fn found_by_none(p_none: f64) -> f64 {
    1.0 - p_none
}

/// The yes/no [`FoundRule::Picked`] asks of a pick (GitHub #1019), over the
/// same labelled text its `choice` was asked over: whether the line labelled
/// `label` answers `instruction`, as the study registered it.
pub fn picked_question(label: &str, instruction: &str) -> String {
    format!("Does the line labelled {label} answer this question: {instruction}")
}

/// How a route of a `locate` reads **`found`** (GitHub #1019,
/// `GLOSSARY.md`): whether anything in the text answers, a number its route's
/// cut ([`Route::cut`]) is read against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoundRule {
    /// No `found`: the answer always names a segment — the 27B's log read
    /// whole and folded records, and a route served by its picks alone
    /// where every measured rule missed (the **fallback**, which no
    /// calibrated file takes).
    Unmeasured,
    /// Spec 22's: the last `choice` asked again with a "none" option
    /// ([`found_by_none`]), and over a folded log averaged with the yes/no
    /// [`FOUND_QUESTION`] ([`found_log`]).
    NoneOption,
    /// One minus the undetermined option's share in the last `choice`,
    /// asked once under `hidden` with its default wording; the pick is that
    /// same request's, among the candidates alone.
    Undetermined,
    /// The yes/no [`picked_question`] on the last `choice`'s pick: its
    /// `p_yes`.
    Picked,
    /// The pick by the plain last `choice`, as [`FoundRule::Unmeasured`]
    /// picks, and `found` read apart from it (GitHub #1022): one minus the
    /// undetermined option's share in the same `choice` asked once more under
    /// `hidden`, with its default wording, over the same labelled text.
    UndeterminedApart,
}

impl FoundRule {
    /// The rule's name, as the load's start event and the guide spell it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Unmeasured => "none",
            Self::NoneOption => "none_option",
            Self::Undetermined => "undetermined",
            Self::Picked => "picked",
            Self::UndeterminedApart => "undetermined_apart",
        }
    }

    /// Whether its route's cut is one a study chose on the file, which a
    /// load's setting moves ([`LocateSettings`]): not spec 22's
    /// [`FOUND_THRESHOLD`] under the "none" option, nor the cut no `found`
    /// is read against.
    pub fn has_study_cut(self) -> bool {
        match self {
            Self::Undetermined | Self::Picked | Self::UndeterminedApart => true,
            Self::Unmeasured | Self::NoneOption => false,
        }
    }
}

/// Which of the heads' readings a route narrows its text by (spec 22, GitHub
/// #1019).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Narrowing {
    /// The end heads' end reading ([`reading::Reading::End`]).
    End,
    /// The sum heads' sum reading ([`reading::Reading::Sum`]).
    Sum,
    /// Both, each standardized over the candidates, summed
    /// ([`reading::end_plus_sum`]): Qwen4-35B-A3B's records.
    EndPlusSum,
}

/// How one kind of evidence, read one way, is served (spec 22, GitHub
/// #1019): by the shortlist, its narrowing, its `found` and the longest
/// target it was admitted on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    /// How `found` is read.
    pub found: FoundRule,
    /// `found` below this names no segment: spec 22's [`FOUND_THRESHOLD`],
    /// or the cut a study chose for this rule on this file. Unread under
    /// [`FoundRule::Unmeasured`].
    pub cut: f64,
    /// The most segments with content a target may hold — the longest its
    /// admission set covered — or `None` where any length is read, window
    /// by window (the 27B).
    pub most_segments: Option<u32>,
    /// The reading the heads narrow by.
    pub narrowing: Narrowing,
    /// The cut the route held its floors at where each question reads its
    /// whole prompt (GitHub #1012's first run), which a load that keeps no
    /// retained slot serves in place of [`cut`](Self::cut)
    /// ([`LocateCalibration::with_retained_slots`]): `found` differs between
    /// the two readings, and a cut is served where a run read it. `None`
    /// where the route was measured only with each question claiming its
    /// content-free baseline's prefix: such a load refuses the kind, and a
    /// question that finds that prefix gone fails rather than answer from a
    /// reading that missed.
    pub whole_prompt: Option<f64>,
}

impl Route {
    /// Whether its answer carries `found`.
    pub fn finds(&self) -> bool {
        self.found != FoundRule::Unmeasured
    }

    /// Whether `found` reaches the cut: always where the route carries none.
    pub fn names(&self, found: Option<f64>) -> bool {
        found.is_none_or(|found| found >= self.cut)
    }
}

/// What a file serves a `locate` with, kind by kind (GitHub #1019): `None`
/// for a kind read a way its study did not pass, which is refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Routes {
    /// A log read whole (`compression: none`).
    pub log: Option<Route>,
    /// A log folded into templates (`template_fold`).
    pub folded_log: Option<Route>,
    /// Prose, read whole.
    pub prose: Option<Route>,
    /// A records array, read whole.
    pub records: Option<Route>,
    /// A records array folded over its spaced JSON.
    pub folded_records: Option<Route>,
}

impl Routes {
    /// The route `kind` read with `compression` takes, if served.
    pub fn get(&self, kind: Kind, compression: Compression) -> Option<Route> {
        match (kind, compression) {
            (Kind::Log, Compression::None) => self.log,
            (Kind::Log, Compression::TemplateFold) => self.folded_log,
            (Kind::Prose, Compression::None) => self.prose,
            (Kind::Prose, Compression::TemplateFold) => None,
            (Kind::Records, Compression::None) => self.records,
            (Kind::Records, Compression::TemplateFold) => self.folded_records,
        }
    }

    /// Every route served, by kind and compression, in the wire's order.
    pub fn served(&self) -> impl Iterator<Item = (Kind, Compression, Route)> + '_ {
        [
            (Kind::Log, Compression::None, self.log),
            (Kind::Log, Compression::TemplateFold, self.folded_log),
            (Kind::Prose, Compression::None, self.prose),
            (Kind::Records, Compression::None, self.records),
            (Kind::Records, Compression::TemplateFold, self.folded_records),
        ]
        .into_iter()
        .filter_map(|(kind, compression, route)| route.map(|route| (kind, compression, route)))
    }
}

/// A load's settings for a calibrated `locate` (GitHub #1012): each in place
/// of the value its file's calibration gives, where set and where the route
/// has one — a cut where a study chose it ([`FoundRule::has_study_cut`]), a
/// length where the route is served to one.
/// `None` keeps the calibrated value.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LocateSettings {
    /// The cut of a log read whole.
    pub log_cut: Option<f64>,
    /// The cut of a folded log.
    pub folded_log_cut: Option<f64>,
    /// The cut of a records array.
    pub records_cut: Option<f64>,
    /// The most lines with content a log read whole may hold.
    pub log_lines: Option<u32>,
    /// The most lines with content a folded log may hold.
    pub folded_log_lines: Option<u32>,
    /// The most records a records array may hold.
    pub records_count: Option<u32>,
}

impl Route {
    /// This route with `cut` and `segments` in place of its own, each where
    /// set and where the route has one; the cut in place of both its own,
    /// with retained slots and without.
    fn with(self, cut: Option<f64>, segments: Option<u32>) -> Self {
        let set = cut.filter(|_| self.found.has_study_cut());
        Self {
            cut: set.unwrap_or(self.cut),
            whole_prompt: self.whole_prompt.map(|own| set.unwrap_or(own)),
            most_segments: self.most_segments.map(|own| segments.unwrap_or(own)),
            ..self
        }
    }
}

/// What one artifact is calibrated with for `locate`: the heads each method
/// reads, best first, the longest span the vote was measured to hold at, and
/// the window the shortlist's readings are cut into.
///
/// The rest of the reading is fixed, not calibrated: the copy scaffold
/// `{"quote":"`, the content-free prefill subtracted, one vote per head (the
/// vote) or each head's lift standardized and summed (the shortlist). Spec 19
/// phase 0 chose those on the development sets for every configuration it
/// tried, and a recalibration repeats its procedure
/// (`tools/locate-sets/README.md`) to choose the heads and measure the
/// ceiling again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocateCalibration {
    /// The heads that vote, in the order they were ranked when chosen — the
    /// order a tie is broken in, and the order the leaf's rows come back in.
    /// Also the **sum heads**: the shortlist's reading of prose (spec 22).
    pub heads: &'static [PointingHead],
    /// The **end heads** (spec 22): the shortlist's reading of logs and
    /// records, at each segment's closing keys, in the order they were
    /// ranked when chosen.
    pub end_heads: &'static [PointingHead],
    /// `LOCATE_MAX_KEYS`: the most keys of state the **vote** reads. Spec
    /// 18's rule 3 — the longest measured length whose top-1 stays within
    /// five points of the shortest's — on the set that judged the vote. A
    /// longer span is refused before any prefill, never answered unmeasured.
    pub max_keys: u32,
    /// `LOCATE_WINDOW_KEYS` (spec 22): the most keys of text one of the
    /// shortlist's readings reads in one prefill. A longer text is read in
    /// windows of at most this many; on the 27B the rows' room reserved at
    /// load is sized for it. Qwen4-35B-A3B reserves nothing: its rows are
    /// host memory (GitHub #1020).
    pub window_keys: u32,
    /// Whether the **vote** is served after a reasoning (GitHub #1003): its
    /// heads were chosen reading right after the question, so this is `true`
    /// only where the set the vote was admitted on, asked again with a
    /// reasoning, held the floors it was admitted on. `false` refuses a vote
    /// asked with a reasoning. The shortlist's narrowing is never reasoned,
    /// so it needs no such measurement.
    pub vote_after_reasoning: bool,
    /// Whether the **head vote** is served at all (GitHub #1012): `false`
    /// refuses it by name, where it missed its floors.
    pub vote: bool,
    /// Whether the shortlist's last request may reason first (GitHub
    /// #1003): `false` refuses a `locate` asked with a reasoning, where
    /// `found` was chosen on unreasoned steps (GitHub #1012).
    pub shortlist_after_reasoning: bool,
    /// Whether a row may come back with keys the attention did not read
    /// (GitHub #1020): past 2,051 keys Qwen4-35B-A3B's attention reads the
    /// keys its indexer lists, and the others come back `-inf`, carrying no
    /// mass ([`reading::window_scores_listed`]). `false` refuses a row that
    /// is not finite.
    pub listed_keys: bool,
    /// Whether a text past one window is read window by window (spec 22);
    /// `false` refuses it (`locate_too_long`), where no window was measured
    /// beside another.
    pub windows: bool,
    /// What each kind is served with, and how its `found` is read.
    pub routes: Routes,
}

impl LocateCalibration {
    /// The heads `reading` is read with: the sum heads or the end heads.
    pub fn heads_for(&self, reading: reading::Reading) -> &'static [PointingHead] {
        match reading {
            reading::Reading::Sum => self.heads,
            reading::Reading::End => self.end_heads,
        }
    }

    /// The heads a narrowing's prefill reads rows of, each once: the end
    /// heads, the sum heads, or the end heads and then the sum heads not
    /// among them.
    pub fn heads_read(&self, narrowing: Narrowing) -> Vec<PointingHead> {
        match narrowing {
            Narrowing::End => self.end_heads.to_vec(),
            Narrowing::Sum => self.heads.to_vec(),
            Narrowing::EndPlusSum => {
                let mut heads = self.end_heads.to_vec();
                heads.extend(self.heads.iter().filter(|head| !self.end_heads.contains(head)));
                heads
            }
        }
    }

    /// This calibration under a load's `settings` ([`LocateSettings`]).
    pub fn with_settings(self, settings: LocateSettings) -> Self {
        let routes = self.routes;
        Self {
            routes: Routes {
                log: routes.log.map(|route| route.with(settings.log_cut, settings.log_lines)),
                folded_log: routes.folded_log.map(|route| route.with(settings.folded_log_cut, settings.folded_log_lines)),
                records: routes.records.map(|route| route.with(settings.records_cut, settings.records_count)),
                ..routes
            },
            ..self
        }
    }

    /// This calibration on a load that keeps `slots` retained slots: with
    /// none, every question reads its whole prompt, and a route is served at
    /// the cut it held at there ([`Route::whole_prompt`]); one measured only
    /// with each question claiming its baseline's prefix is not served — the
    /// kind refused before any prefill, naming the kinds that are (GitHub
    /// #1012).
    pub fn with_retained_slots(self, slots: u32) -> Self {
        if slots > 0 {
            return self;
        }
        let held = |route: Option<Route>| route.and_then(|route| route.whole_prompt.map(|cut| Route { cut, ..route }));
        let routes = self.routes;
        Self {
            routes: Routes {
                log: held(routes.log),
                folded_log: held(routes.folded_log),
                prose: held(routes.prose),
                records: held(routes.records),
                folded_records: held(routes.folded_records),
            },
            ..self
        }
    }
}

/// Spec 22's routes, the 27B's: every kind by the shortlist, `found` read
/// by the "none" option on a folded log, prose and records read whole, and
/// none on a log read whole and folded records; any length, window by
/// window.
const SPEC_22_ROUTES: Routes = {
    const fn route(found: FoundRule, narrowing: Narrowing) -> Option<Route> {
        Some(Route { found, cut: FOUND_THRESHOLD, most_segments: None, narrowing, whole_prompt: Some(FOUND_THRESHOLD) })
    }
    Routes {
        log: route(FoundRule::Unmeasured, Narrowing::End),
        folded_log: route(FoundRule::NoneOption, Narrowing::End),
        prose: route(FoundRule::NoneOption, Narrowing::Sum),
        records: route(FoundRule::NoneOption, Narrowing::End),
        folded_records: route(FoundRule::Unmeasured, Narrowing::End),
    }
};

/// The served NVFP4 27B's vote: the 32 heads with the most training hits as
/// one-head readings on sets A+B, fitted by spec 19 phase 0's procedure
/// (`.scratch/locate/phase0/vote-choice.json`, recorded in spec 19 § Phase
/// 3, track L before set D was read), and set D's ceiling
/// (`docs/findings/2026-09-27-locate-by-head-vote-go.md`).
///
/// Its end heads are spec 23's (`.scratch/locate/zd/endheads.json`): the 32
/// with the best single-head top-1 on sets A+B at a line's last key, the
/// next line's first key or the separator
/// (`docs/findings/2026-09-28-zero-decode-locate-exploration.md`); its
/// window is the length spec 23 and the records round read one prefill at
/// (`docs/findings/2026-09-28-zero-decode-locate-very-long-logs-and-prose.md`).
const SERVED_NVFP4_27B_VOTE: LocateCalibration = LocateCalibration {
    heads: &[
        layer_head(39, 12),
        layer_head(47, 20),
        layer_head(59, 16),
        layer_head(55, 17),
        layer_head(59, 17),
        layer_head(59, 7),
        layer_head(59, 6),
        layer_head(55, 0),
        layer_head(59, 8),
        layer_head(59, 10),
        layer_head(63, 5),
        layer_head(39, 15),
        layer_head(59, 2),
        layer_head(55, 21),
        layer_head(39, 23),
        layer_head(55, 9),
        layer_head(39, 10),
        layer_head(63, 0),
        layer_head(35, 16),
        layer_head(55, 14),
        layer_head(51, 6),
        layer_head(47, 17),
        layer_head(51, 12),
        layer_head(59, 12),
        layer_head(55, 18),
        layer_head(47, 15),
        layer_head(43, 13),
        layer_head(59, 9),
        layer_head(63, 1),
        layer_head(59, 14),
        layer_head(47, 18),
        layer_head(43, 9),
    ],
    end_heads: &[
        layer_head(47, 20),
        layer_head(47, 4),
        layer_head(51, 4),
        layer_head(47, 17),
        layer_head(47, 1),
        layer_head(51, 12),
        layer_head(51, 23),
        layer_head(47, 5),
        layer_head(47, 3),
        layer_head(47, 15),
        layer_head(39, 15),
        layer_head(47, 9),
        layer_head(47, 13),
        layer_head(51, 16),
        layer_head(39, 0),
        layer_head(39, 12),
        layer_head(43, 22),
        layer_head(43, 20),
        layer_head(47, 2),
        layer_head(39, 23),
        layer_head(55, 13),
        layer_head(43, 9),
        layer_head(43, 18),
        layer_head(51, 17),
        layer_head(55, 23),
        layer_head(43, 7),
        layer_head(51, 2),
        layer_head(55, 20),
        layer_head(47, 23),
        layer_head(35, 18),
        layer_head(43, 8),
        layer_head(43, 14),
    ],
    max_keys: 4_554,
    window_keys: 200_000,
    // GitHub #1003: measured on set F at `medium`
    // (`docs/findings/2026-12-22-the-27b-heads-after-a-reasoning.md`): it
    // missed every family's floor, records by thirty-one questions.
    vote_after_reasoning: false,
    vote: true,
    shortlist_after_reasoning: true,
    listed_keys: false,
    windows: true,
    routes: SPEC_22_ROUTES,
};

/// The longest log its study read whole: 10,500 lines (GitHub #1019).
const QWEN4_LOG_LINES: u32 = 10_500;
/// The longest log its study folded: 30,000 lines.
const QWEN4_FOLDED_LOG_LINES: u32 = 30_000;
/// The longest records array its study read: 3,300 records.
const QWEN4_RECORDS: u32 = 3_300;

/// A Qwen4-35B-A3B route by the shortlist (GitHub #1019): `found` by `found`
/// at `cut`, to `segments`. A log's held where each question read its whole
/// prompt, at the cut `whole_prompt`; records did not (GitHub #1012's first
/// run).
const fn qwen4_route(found: FoundRule, cut: f64, segments: u32, narrowing: Narrowing, whole_prompt: Option<f64>) -> Option<Route> {
    Some(Route { found, cut, most_segments: Some(segments), narrowing, whole_prompt })
}

/// The logs' cuts where each question reads its whole prompt, on a load that
/// keeps no retained slot: GitHub #1019's, the smallest that flag the study's
/// rates, at which GitHub #1012's first run read them so. GitHub #1029's
/// higher ones were read over kept prefixes alone. The trellis file's log
/// read whole.
const QWEN4_TRELLIS_LOG_WHOLE_PROMPT_CUT: f64 = 0.002994983996525924;
/// The trellis file's folded log, on the yes/no on the pick.
const QWEN4_TRELLIS_FOLDED_LOG_WHOLE_PROMPT_CUT: f64 = 0.02763479397457661;
/// The NVFP4 file's log read whole.
const QWEN4_NVFP4_LOG_WHOLE_PROMPT_CUT: f64 = 0.01172991646640631;
/// The NVFP4 file's folded log, and its uncensored twin's.
const QWEN4_NVFP4_FOLDED_LOG_WHOLE_PROMPT_CUT: f64 = 0.015374822204839489;

/// What a Qwen4-35B-A3B file's calibration shares, whatever it serves: the
/// heads GitHub #992 chose on its `read` capture
/// (`.scratch/992/results/<file>/choice-read.json`), no vote, no reasoning,
/// one window of rows the attention may have left unread, and the routes
/// `routes` gives.
const fn qwen4(heads: &'static [PointingHead], end_heads: &'static [PointingHead], routes: Routes) -> LocateCalibration {
    LocateCalibration {
        heads,
        end_heads,
        // No vote is served (GitHub #992 missed its floor on records).
        max_keys: 0,
        // The length the study read in one prefill: a log of 10,500 lines
        // was about 185,000 keys.
        window_keys: 200_000,
        vote_after_reasoning: false,
        vote: false,
        // `found` was chosen on unreasoned steps (GitHub #1019).
        shortlist_after_reasoning: false,
        listed_keys: true,
        windows: false,
        routes,
    }
}

/// The trellis file's sum heads (GitHub #992's vote, best first): prose's
/// reading, and the records' second one.
const QWEN4_TRELLIS_SUM_HEADS: &[PointingHead] =
    &[layer_head(35, 3), layer_head(23, 4), layer_head(23, 15), layer_head(27, 3), layer_head(35, 11)];
/// The trellis file's end heads (GitHub #992), best first.
const QWEN4_TRELLIS_END_HEADS: &[PointingHead] = &[
    layer_head(23, 2),
    layer_head(31, 10),
    layer_head(23, 15),
    layer_head(23, 7),
    layer_head(23, 5),
    layer_head(23, 4),
    layer_head(19, 4),
    layer_head(27, 1),
];
/// The NVFP4 file's sum heads (GitHub #992), best first.
const QWEN4_NVFP4_SUM_HEADS: &[PointingHead] =
    &[layer_head(23, 15), layer_head(35, 3), layer_head(27, 3), layer_head(23, 4), layer_head(35, 11)];
/// The NVFP4 file's end heads (GitHub #992), best first.
const QWEN4_NVFP4_END_HEADS: &[PointingHead] = &[
    layer_head(23, 2),
    layer_head(23, 15),
    layer_head(31, 10),
    layer_head(23, 4),
    layer_head(23, 5),
    layer_head(23, 7),
    layer_head(23, 0),
    layer_head(23, 8),
];

/// The trellis file's records (GitHub #1019, #1028): by the shortlist to
/// 3,300, narrowed by the end and sum readings, the plain `choice` picking
/// and `found` read apart from it as the NVFP4 file's, cut 0.003028 (chosen
/// on GitHub #1019's calibration, `.scratch/1028/chosen-trellis.json`). It
/// missed the NVFP4 file's floors once, two of them, and then held the bars
/// written for this file on fresh questions
/// (`docs/findings/2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md`).
/// Not where each question reads its whole prompt: there its
/// short arrays missed (GitHub #1012's first run).
const QWEN4_TRELLIS_RECORDS: Option<Route> =
    qwen4_route(FoundRule::UndeterminedApart, 0.003027506314926154, QWEN4_RECORDS, Narrowing::EndPlusSum, None);
/// The NVFP4 file's folded logs: `found` by the undetermined option, cut
/// 0.196566 (GitHub #1029, as the logs' other cuts).
const QWEN4_NVFP4_FOLDED_LOG: Option<Route> = qwen4_route(
    FoundRule::Undetermined,
    0.19656610558203003,
    QWEN4_FOLDED_LOG_LINES,
    Narrowing::End,
    Some(QWEN4_NVFP4_FOLDED_LOG_WHOLE_PROMPT_CUT),
);
/// The NVFP4 file's records (GitHub #1022): by the shortlist to 3,300,
/// narrowed by the end and sum readings, the plain `choice` picking and
/// `found` read apart from it, cut 0.110074 (chosen on GitHub #1019's
/// calibration, `.scratch/1022/chosen-nvfp4.json`), its fresh questions held
/// to GitHub #1012's floors
/// (`docs/findings/2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md`).
/// Not where each question reads its whole prompt, as the trellis file's.
const QWEN4_NVFP4_RECORDS: Option<Route> =
    qwen4_route(FoundRule::UndeterminedApart, 0.11007376298083899, QWEN4_RECORDS, Narrowing::EndPlusSum, None);

/// Qwen4-35B-A3B's trellis file (GitHub #1019,
/// `docs/findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md`;
/// each log cut the largest that keeps every right pick of its calibration,
/// GitHub #1029,
/// `docs/findings/2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md`): logs read whole to
/// 10,500 lines, `found` by the undetermined option; folded logs to 30,000,
/// `found` by the yes/no on the pick; records to 3,300, `found` by the
/// undetermined option read apart from the pick (GitHub #1028);
/// prose refused (its pointers missed).
const QWEN4_TRELLIS_LOCATE: LocateCalibration = qwen4(
    QWEN4_TRELLIS_SUM_HEADS,
    QWEN4_TRELLIS_END_HEADS,
    Routes {
        log: qwen4_route(
            FoundRule::Undetermined,
            0.9929252313509408,
            QWEN4_LOG_LINES,
            Narrowing::End,
            Some(QWEN4_TRELLIS_LOG_WHOLE_PROMPT_CUT),
        ),
        folded_log: qwen4_route(
            FoundRule::Picked,
            0.3924370344220374,
            QWEN4_FOLDED_LOG_LINES,
            Narrowing::End,
            Some(QWEN4_TRELLIS_FOLDED_LOG_WHOLE_PROMPT_CUT),
        ),
        prose: None,
        records: QWEN4_TRELLIS_RECORDS,
        folded_records: None,
    },
);

/// Qwen4-35B-A3B's NVFP4 file (GitHub #1019, its log cuts GitHub #1029's as
/// the trellis file's): logs read whole to 10,500 lines
/// and folded to 30,000, each with `found` by the undetermined option at its
/// own cut; prose refused. Records by GitHub #1022's arm: by the undetermined
/// option alone they passed GitHub #1019's study and then missed two floors
/// by one question each on fresh questions through the served route (GitHub
/// #1012, `docs/findings/2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md`).
const QWEN4_NVFP4_LOCATE: LocateCalibration = qwen4(
    QWEN4_NVFP4_SUM_HEADS,
    QWEN4_NVFP4_END_HEADS,
    Routes {
        log: qwen4_route(
            FoundRule::Undetermined,
            0.999148033621232,
            QWEN4_LOG_LINES,
            Narrowing::End,
            Some(QWEN4_NVFP4_LOG_WHOLE_PROMPT_CUT),
        ),
        folded_log: QWEN4_NVFP4_FOLDED_LOG,
        prose: None,
        records: QWEN4_NVFP4_RECORDS,
        folded_records: None,
    },
);

/// The uncensored trellis file, on its standard file's calibration where
/// the check on the same fresh sets passed (GitHub #1019): records alone,
/// with `found` at its standard file's cut (GitHub #1028).
const QWEN4_UNCENSORED_TRELLIS_LOCATE: LocateCalibration = qwen4(
    QWEN4_TRELLIS_SUM_HEADS,
    QWEN4_TRELLIS_END_HEADS,
    Routes { log: None, folded_log: None, prose: None, records: QWEN4_TRELLIS_RECORDS, folded_records: None },
);

/// The uncensored NVFP4 file, likewise: folded logs, and records by GitHub
/// #1022's arm (its check on the standard file's fresh questions held every
/// floor), each at its standard file's cut.
const QWEN4_UNCENSORED_NVFP4_LOCATE: LocateCalibration = qwen4(
    QWEN4_NVFP4_SUM_HEADS,
    QWEN4_NVFP4_END_HEADS,
    Routes { log: None, folded_log: QWEN4_NVFP4_FOLDED_LOG, prose: None, records: QWEN4_NVFP4_RECORDS, folded_records: None },
);

/// The calibration table: artifact content hash → how it locates. The
/// served 27B, beside its pointing calibration, and Qwen4-35B-A3B's four
/// files (GitHub #1012).
const CALIBRATED: &[([u8; 32], LocateCalibration)] = &[
    (crate::pointing::SERVED_NVFP4_27B, SERVED_NVFP4_27B_VOTE),
    // Their content hashes, as the pointing table keys them.
    (crate::pointing::QWEN4_TRELLIS, QWEN4_TRELLIS_LOCATE),
    (crate::pointing::QWEN4_NVFP4, QWEN4_NVFP4_LOCATE),
    (crate::pointing::QWEN4_UNCENSORED_TRELLIS, QWEN4_UNCENSORED_TRELLIS_LOCATE),
    (crate::pointing::QWEN4_UNCENSORED_NVFP4, QWEN4_UNCENSORED_NVFP4_LOCATE),
];

/// The `locate` calibration recorded for `artifact`, or `None` when nobody
/// calibrated it — and then `/v1/decide` refuses a `locate` rather than read
/// heads chosen for another model. Looked up by the full 32-byte hash.
pub fn calibration(artifact: ArtifactHash) -> Option<LocateCalibration> {
    CALIBRATED
        .iter()
        .find(|(hash, _)| hash == artifact.as_bytes())
        .map(|&(_, calibration)| calibration)
}

/// Every artifact hash the table names — for the test that fails when the
/// served artifact changes without a recalibration.
pub fn calibrated_artifacts() -> impl Iterator<Item = ArtifactHash> {
    CALIBRATED.iter().map(|(hash, _)| ArtifactHash::from_bytes(*hash))
}

/// One head's **share** of each segment: the softmax of its scores over the
/// whole span, summed over the segment's keys — `None` for a segment that
/// owns no key. Keys no segment owns (the separators between lines, the
/// quotes and commas of an array) take their part of the softmax and credit
/// nobody, so the shares may sum to less than one.
///
/// In the reference's arithmetic: `exp(s - max s)` in f64, each segment's
/// mass as a difference of the running sum at its two ends, divided by the
/// total, and **stored as an f32** — the precision `score.py` kept them in.
/// The calibration read the harness's f16 dumps where the served path reads
/// the leaf's f32 rows, so a near-tie can vote differently from the dump; the
/// served acceptance measured the path as it serves
/// (`docs/findings/2026-09-27-locate-through-decide.md`).
pub fn segment_shares(scores: &[f32], keys: &[Option<Range<usize>>]) -> Vec<Option<f32>> {
    let top = scores.iter().fold(f64::NEG_INFINITY, |a, &s| a.max(f64::from(s)));
    let mut running = Vec::with_capacity(scores.len() + 1);
    running.push(0.0f64);
    let mut sum = 0.0f64;
    for &score in scores {
        sum += (f64::from(score) - top).exp();
        running.push(sum);
    }
    keys.iter()
        .map(|range| range.as_ref().map(|r| ((running[r.end] - running[r.start]) / sum) as f32))
        .collect()
}

/// What [`read_vote`] reads out of the heads' rows.
#[derive(Debug, Clone, PartialEq)]
pub struct VoteReading {
    /// The segment each head voted for, in the heads' order.
    pub voted: Vec<usize>,
    /// Each segment's votes.
    pub votes: Vec<u32>,
    /// The answer: the most-voted segment, a tie going to the segment the
    /// best-ranked head (the earliest in the heads' order) voted for.
    pub winner: usize,
    /// The winner's share of the votes, in `(0, 1]`. How much the heads
    /// agree — not a calibrated probability.
    pub confidence: f64,
    /// The voted segments with their share of the votes, ordered as the
    /// winner is chosen — by votes, then by the best-ranked voter — at most
    /// [`RANKING_LEN`] of them. A segment no head voted for is not ranked.
    pub ranking: Vec<(usize, f64)>,
}

/// Read the **head vote** over `heads` score rows of one span.
///
/// `question` and `baseline` are the heads' pre-softmax scores, row-major
/// `[heads][span]`, in the order the heads were ranked when they were chosen
/// (best first): `question` at the copy scaffold's last position, `baseline`
/// at the same position of the **content-free** prefill — the same state
/// and scaffold with the instruction replaced by `N/A`. `keys` is each
/// segment's keys as a range of the span, or `None` for a segment that owns
/// none.
///
/// Each head votes for the owned segment whose share of its softmax the
/// question raised most over the baseline's — the first such segment on a
/// tie, even when every difference is negative. The rule
/// `tools/locate-sets/score.py vote_reading` measured, in its arithmetic.
///
/// `None` when the rows are not whole: no heads, rows that are not `heads`
/// by one span, the two prefills disagreeing on the span, a score that is
/// not finite, a segment reaching past the span, or no segment owning a key.
/// A readout the leaf did not bring back whole is not an answer.
pub fn read_vote(
    question: &[f32],
    baseline: &[f32],
    heads: usize,
    keys: &[Option<Range<usize>>],
) -> Option<VoteReading> {
    if heads == 0 || question.len() != baseline.len() || question.len() % heads != 0 {
        return None;
    }
    let span = question.len() / heads;
    if span == 0 || question.iter().chain(baseline).any(|s| !s.is_finite()) {
        return None;
    }
    if keys.iter().flatten().any(|r| r.start >= r.end || r.end > span) || keys.iter().all(Option::is_none) {
        return None;
    }
    let mut voted = Vec::with_capacity(heads);
    for (asked, content_free) in question.chunks_exact(span).zip(baseline.chunks_exact(span)) {
        let lifted = segment_shares(asked, keys);
        let prior = segment_shares(content_free, keys);
        let mut best: Option<(usize, f64)> = None;
        for (segment, (q, na)) in lifted.iter().zip(&prior).enumerate() {
            let (Some(q), Some(na)) = (q, na) else {
                continue;
            };
            let lift = f64::from(*q) - f64::from(*na);
            // Strictly greater: the earlier segment keeps a tie.
            if best.is_none_or(|(_, most)| lift > most) {
                best = Some((segment, lift));
            }
        }
        voted.push(best.expect("a segment owns a key").0);
    }
    let mut votes = vec![0u32; keys.len()];
    let mut first_voter = vec![usize::MAX; keys.len()];
    for (rank, &segment) in voted.iter().enumerate() {
        votes[segment] += 1;
        first_voter[segment] = first_voter[segment].min(rank);
    }
    let mut ranked: Vec<usize> = (0..keys.len()).filter(|&segment| votes[segment] > 0).collect();
    ranked.sort_by_key(|&segment| (std::cmp::Reverse(votes[segment]), first_voter[segment]));
    let share = |segment: usize| f64::from(votes[segment]) / heads as f64;
    let winner = ranked[0];
    Some(VoteReading {
        confidence: share(winner),
        ranking: ranked.iter().take(RANKING_LEN).map(|&segment| (segment, share(segment))).collect(),
        winner,
        votes,
        voted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spec 19 § Phase 3, track L: the 32 heads registered before set D
    /// was read, best first, as the spec lists them.
    const REGISTERED: [&str; 32] = [
        "L39.h12", "L47.h20", "L59.h16", "L55.h17", "L59.h17", "L59.h7", "L59.h6", "L55.h0", "L59.h8", "L59.h10",
        "L63.h5", "L39.h15", "L59.h2", "L55.h21", "L39.h23", "L55.h9", "L39.h10", "L63.h0", "L35.h16", "L55.h14",
        "L51.h6", "L47.h17", "L51.h12", "L59.h12", "L55.h18", "L47.h15", "L43.h13", "L59.h9", "L63.h1", "L59.h14",
        "L47.h18", "L43.h9",
    ];

    fn served() -> ArtifactHash {
        crate::pointing::calibrated_artifacts().next().expect("the served artifact is calibrated for point")
    }

    #[test]
    fn the_served_artifact_votes_with_the_registered_heads() {
        let calibration = calibration(served()).expect("the served artifact is calibrated for locate");
        let names: Vec<String> = calibration.heads.iter().map(ToString::to_string).collect();
        assert_eq!(names, REGISTERED, "all 32, in the order they were ranked");
        assert!(calibration.heads.len() <= crate::pointing::MAX_ROW_HEADS);
        // Spec 18's rule 3 on set D (`docs/findings/2026-09-27-locate-by-head-vote-go.md`).
        assert_eq!(calibration.max_keys, 4_554);
    }

    /// Spec 22 § The heads and their readings: the end heads in rank order
    /// (spec 23's `endheads.json`), the sum heads the vote's, a 200,000-key
    /// window — and at most the rows the leaf reads at once.
    #[test]
    fn the_served_artifact_reads_the_shortlist_with_spec_22s_heads() {
        const END_HEADS: [&str; 32] = [
            "L47.h20", "L47.h4", "L51.h4", "L47.h17", "L47.h1", "L51.h12", "L51.h23", "L47.h5", "L47.h3", "L47.h15",
            "L39.h15", "L47.h9", "L47.h13", "L51.h16", "L39.h0", "L39.h12", "L43.h22", "L43.h20", "L47.h2", "L39.h23",
            "L55.h13", "L43.h9", "L43.h18", "L51.h17", "L55.h23", "L43.h7", "L51.h2", "L55.h20", "L47.h23", "L35.h18",
            "L43.h8", "L43.h14",
        ];
        let calibration = calibration(served()).expect("the served artifact is calibrated for locate");
        let names: Vec<String> = calibration.end_heads.iter().map(ToString::to_string).collect();
        assert_eq!(names, END_HEADS);
        assert_eq!(calibration.heads_for(reading::Reading::End), calibration.end_heads);
        assert_eq!(calibration.heads_for(reading::Reading::Sum), calibration.heads);
        assert!(calibration.end_heads.len() <= crate::pointing::MAX_ROW_HEADS);
        assert_eq!(calibration.window_keys, 200_000);
    }

    /// Spec 22 § The wire: a kind names its default compression.
    #[test]
    fn a_log_is_folded_by_default_and_prose_and_records_are_not() {
        assert_eq!(Kind::Log.default_compression(), Compression::TemplateFold);
        assert_eq!(Kind::Prose.default_compression(), Compression::None);
        assert_eq!(Kind::Records.default_compression(), Compression::None);
    }

    /// Keyed by the whole hash: heads chosen for one model are never read on
    /// another, and a load nobody calibrated has no `locate`.
    #[test]
    fn any_other_artifact_has_no_locate() {
        let mut other = *served().as_bytes();
        other[0] ^= 1;
        assert_eq!(calibration(ArtifactHash::from_bytes(other)), None);
        assert_eq!(calibration(ArtifactHash::UNKNOWN), None);
        assert_eq!(calibrated_artifacts().next(), Some(served()), "the 27B first, then Qwen4-35B-A3B's files");
    }

    /// The 27B is served as spec 22 serves it: the vote, every kind by the
    /// shortlist at any length, `found` by the "none" option where spec 22
    /// measured it, a reasoning before the last request.
    #[test]
    fn the_27b_serves_every_kind_by_spec_22s_routes() {
        let calibration = calibration(served()).expect("calibrated");
        assert!(calibration.vote && calibration.shortlist_after_reasoning && calibration.windows);
        assert!(!calibration.listed_keys);
        let found: Vec<(&str, &str, &str)> = calibration
            .routes
            .served()
            .map(|(kind, compression, route)| (kind.label(), compression.label(), route.found.label()))
            .collect();
        assert_eq!(
            found,
            [
                ("log", "none", "none"),
                ("log", "template_fold", "none_option"),
                ("prose", "none", "none_option"),
                ("records", "none", "none_option"),
                ("records", "template_fold", "none"),
            ]
        );
        for (_, _, route) in calibration.routes.served() {
            assert_eq!((route.cut, route.most_segments), (FOUND_THRESHOLD, None));
        }
    }

    fn qwen4(hex: &str) -> LocateCalibration {
        calibration(ArtifactHash::from_hex(hex).expect("a content hash")).unwrap_or_else(|| panic!("{hex} is calibrated"))
    }

    const TRELLIS: &str = "c6e645474d9e5c20c127cb497c43d70dab47ae5211752297b6546be683d40508";
    const NVFP4: &str = "a090c0140040e45d099bf668772e6a742db34bbdcbd5312dce57d9a3b8b957e5";
    const UNCENSORED_TRELLIS: &str = "c05fa615d8e360ac80ba7a65f489ce5c6eea96f8e9f494e90633f409f834654e";
    const UNCENSORED_NVFP4: &str = "6aa9216c2da81ea13c1968c930b62f18819351aba7be4aa8ff7da394a200453f";

    fn names(heads: &[PointingHead]) -> Vec<String> {
        heads.iter().map(ToString::to_string).collect()
    }

    /// A route as the finding names it: the rule, the cut and the length.
    fn routes_of(calibration: &LocateCalibration) -> Vec<(&'static str, &'static str, &'static str, f64, Option<u32>)> {
        calibration
            .routes
            .served()
            .map(|(kind, compression, route)| (kind.label(), compression.label(), route.found.label(), route.cut, route.most_segments))
            .collect()
    }

    /// GitHub #1012: Qwen4-35B-A3B's two standard files are calibrated with
    /// GitHub #992's heads and serve what GitHub #1019 passed on each, with
    /// its rule and its length, the logs' cuts GitHub #1029's (to the last
    /// digit its finding registers); no
    /// vote, no reasoning, rows the attention may have left unread, one
    /// window.
    #[test]
    fn qwen4s_standard_files_serve_what_their_study_passed() {
        let trellis = qwen4(TRELLIS);
        assert_eq!(names(trellis.heads), ["L35.h3", "L23.h4", "L23.h15", "L27.h3", "L35.h11"]);
        assert_eq!(names(trellis.end_heads), ["L23.h2", "L31.h10", "L23.h15", "L23.h7", "L23.h5", "L23.h4", "L19.h4", "L27.h1"]);
        assert_eq!(
            routes_of(&trellis),
            [
                ("log", "none", "undetermined", 0.9929252313509408, Some(10_500)),
                ("log", "template_fold", "picked", 0.3924370344220374, Some(30_000)),
                ("records", "none", "undetermined_apart", 0.003027506314926154, Some(3_300)),
            ]
        );
        assert_eq!(trellis.routes.records.unwrap().narrowing, Narrowing::EndPlusSum);
        assert_eq!(trellis.routes.records.unwrap().whole_prompt, None, "measured over its baseline's prefix alone");
        let nvfp4 = qwen4(NVFP4);
        assert_eq!(names(nvfp4.heads), ["L23.h15", "L35.h3", "L27.h3", "L23.h4", "L35.h11"]);
        assert_eq!(names(nvfp4.end_heads), ["L23.h2", "L23.h15", "L31.h10", "L23.h4", "L23.h5", "L23.h7", "L23.h0", "L23.h8"]);
        assert_eq!(
            routes_of(&nvfp4),
            [
                ("log", "none", "undetermined", 0.999148033621232, Some(10_500)),
                ("log", "template_fold", "undetermined", 0.19656610558203003, Some(30_000)),
                ("records", "none", "undetermined_apart", 0.11007376298083899, Some(3_300)),
            ]
        );
        assert_eq!(nvfp4.routes.records.unwrap().narrowing, Narrowing::EndPlusSum);
        assert_eq!(nvfp4.routes.records.unwrap().whole_prompt, None, "measured over its baseline's prefix alone");
        for file in [trellis, nvfp4] {
            assert!(!file.vote && !file.shortlist_after_reasoning && !file.windows && file.listed_keys);
            assert_eq!(file.routes.log.unwrap().narrowing, Narrowing::End);
            assert_eq!(file.routes.prose, None, "prose missed on its pointers");
            assert_eq!(file.routes.folded_records, None, "never measured");
            assert!(file.heads_read(Narrowing::EndPlusSum).len() <= crate::pointing::MAX_ROW_HEADS);
        }
    }

    /// GitHub #1012: each uncensored file serves, on its standard file's
    /// heads, rule and cut, only what its check passed: the trellis one
    /// records, their `found` read apart from GitHub #1028, the NVFP4 one
    /// folded logs and, from GitHub #1022, records read apart.
    #[test]
    fn qwen4s_uncensored_files_serve_what_their_check_passed_on_their_standard_files_rules() {
        let (trellis, nvfp4) = (qwen4(TRELLIS), qwen4(NVFP4));
        let uncensored = qwen4(UNCENSORED_TRELLIS);
        assert_eq!((uncensored.heads, uncensored.end_heads), (trellis.heads, trellis.end_heads));
        assert_eq!(routes_of(&uncensored), [("records", "none", "undetermined_apart", 0.003027506314926154, Some(3_300))]);
        assert_eq!(uncensored.routes.records, trellis.routes.records, "its standard file's arm and cut");
        let uncensored = qwen4(UNCENSORED_NVFP4);
        assert_eq!((uncensored.heads, uncensored.end_heads), (nvfp4.heads, nvfp4.end_heads));
        assert_eq!(
            routes_of(&uncensored),
            [
                ("log", "template_fold", "undetermined", 0.19656610558203003, Some(30_000)),
                ("records", "none", "undetermined_apart", 0.11007376298083899, Some(3_300)),
            ]
        );
        assert_eq!(uncensored.routes.records, nvfp4.routes.records, "its standard file's arm and cut");
    }

    /// The end and sum heads read in one prefill, each once.
    #[test]
    fn the_records_prefill_reads_the_end_heads_then_the_sum_heads_not_among_them() {
        let trellis = qwen4(TRELLIS);
        assert_eq!(
            names(&trellis.heads_read(Narrowing::EndPlusSum)),
            ["L23.h2", "L31.h10", "L23.h15", "L23.h7", "L23.h5", "L23.h4", "L19.h4", "L27.h1", "L35.h3", "L27.h3", "L35.h11"]
        );
        assert_eq!(trellis.heads_read(Narrowing::End), trellis.end_heads);
        assert_eq!(trellis.heads_read(Narrowing::Sum), trellis.heads);
    }

    /// GitHub #1012: a setting moves a cut a study chose and a length a
    /// route is served to, and nothing else: not a route with no `found`,
    /// not spec 22's threshold, not the 27B's unlimited lengths.
    #[test]
    fn a_setting_moves_a_measured_cut_or_length_and_nothing_else() {
        let settings = LocateSettings {
            log_cut: Some(0.5),
            folded_log_cut: Some(0.25),
            records_cut: Some(0.75),
            log_lines: Some(100),
            folded_log_lines: Some(200),
            records_count: Some(300),
        };
        let trellis = qwen4(TRELLIS).with_settings(settings);
        assert_eq!(
            routes_of(&trellis),
            [
                ("log", "none", "undetermined", 0.5, Some(100)),
                ("log", "template_fold", "picked", 0.25, Some(200)),
                ("records", "none", "undetermined_apart", 0.75, Some(300)),
            ]
        );
        let nvfp4 = qwen4(NVFP4).with_settings(settings);
        assert_eq!(nvfp4.routes.log.map(|route| (route.cut, route.most_segments)), Some((0.5, Some(100))));
        assert_eq!(nvfp4.routes.records.map(|route| (route.cut, route.most_segments)), Some((0.75, Some(300))), "GitHub #1022's cut");
        assert_eq!(qwen4(UNCENSORED_TRELLIS).with_settings(settings).routes.log, None, "a setting serves no route the file does not");
        let the_27b = calibration(served()).unwrap();
        assert_eq!(the_27b.with_settings(settings), the_27b);
        assert_eq!(qwen4(TRELLIS).with_settings(LocateSettings::default()), qwen4(TRELLIS));
    }

    /// GitHub #1022: a route reading `found` apart from its pick carries a
    /// measured cut, which a setting moves; its name is the start event's.
    #[test]
    fn a_found_read_apart_has_a_measured_cut_a_setting_moves() {
        let route =
            Route { found: FoundRule::UndeterminedApart, cut: 0.11, most_segments: Some(3_300), narrowing: Narrowing::EndPlusSum, whole_prompt: None };
        assert!(route.finds());
        assert_eq!(route.found.label(), "undetermined_apart");
        let moved = route.with(Some(0.25), Some(1_000));
        assert_eq!((moved.cut, moved.most_segments, moved.narrowing, moved.whole_prompt), (0.25, Some(1_000), Narrowing::EndPlusSum, None));
        assert!(!route.names(Some(0.1)) && route.names(Some(0.11)));
    }

    /// The rules whose cut a study chose, the ones a setting moves: not the
    /// 27B's "none" option at spec 22's threshold, nor a route with no
    /// `found`.
    #[test]
    fn a_setting_moves_the_cut_of_a_rule_a_study_cut_alone() {
        let rules =
            [FoundRule::Unmeasured, FoundRule::NoneOption, FoundRule::Undetermined, FoundRule::Picked, FoundRule::UndeterminedApart];
        assert_eq!(rules.map(FoundRule::has_study_cut), [false, false, true, true, true]);
        for found in rules {
            let route = Route { found, cut: 0.5, most_segments: None, narrowing: Narrowing::End, whole_prompt: Some(0.5) };
            assert_eq!(route.with(Some(0.25), None).cut, if found.has_study_cut() { 0.25 } else { 0.5 }, "{found:?}");
        }
    }

    /// GitHub #1012 (spec #1017's review): a load that keeps no retained
    /// slot reads every question over its whole prompt, under which records
    /// missed and logs held: there a Qwen4-35B-A3B file serves its logs, at
    /// the cuts that run read (GitHub #1029's were read over kept prefixes
    /// alone), and no records. Any slot, and the 27B, keep every route.
    #[test]
    fn with_no_retained_slot_a_file_serves_only_the_routes_that_held_over_whole_prompts() {
        let trellis = qwen4(TRELLIS);
        let whole = trellis.with_retained_slots(0);
        assert_eq!(
            routes_of(&whole),
            [
                ("log", "none", "undetermined", 0.002994983996525924, Some(10_500)),
                ("log", "template_fold", "picked", 0.02763479397457661, Some(30_000)),
            ]
        );
        assert_eq!(qwen4(UNCENSORED_TRELLIS).with_retained_slots(0).routes.served().count(), 0, "its records alone");
        let uncensored = qwen4(UNCENSORED_NVFP4).with_retained_slots(0);
        assert_eq!(routes_of(&uncensored), [("log", "template_fold", "undetermined", 0.015374822204839489, Some(30_000))], "its folded logs held");
        let nvfp4 = qwen4(NVFP4).with_retained_slots(0);
        assert_eq!(nvfp4.routes.records, None, "its records were measured over their baseline's prefix alone");
        assert_eq!(
            routes_of(&nvfp4),
            [
                ("log", "none", "undetermined", 0.01172991646640631, Some(10_500)),
                ("log", "template_fold", "undetermined", 0.015374822204839489, Some(30_000)),
            ],
            "its logs, both held"
        );
        assert_eq!(trellis.with_retained_slots(1), trellis);
        let the_27b = calibration(served()).unwrap();
        assert_eq!(the_27b.with_retained_slots(0), the_27b);
    }

    /// GitHub #1029: a cut the user set is the load's whatever slots it
    /// keeps, in place of either of the file's own, and in whichever order
    /// the load applies the two; the one left unset is the file's for that
    /// load.
    #[test]
    fn a_users_cut_is_served_with_and_without_retained_slots() {
        let settings = LocateSettings { log_cut: Some(0.5), ..LocateSettings::default() };
        let cuts = |calibration: LocateCalibration| (calibration.routes.log.unwrap().cut, calibration.routes.folded_log.unwrap().cut);
        for (slots, folded) in [(8, 0.19656610558203003), (0, 0.015374822204839489)] {
            assert_eq!(cuts(qwen4(NVFP4).with_settings(settings).with_retained_slots(slots)), (0.5, folded), "{slots} slots");
            assert_eq!(cuts(qwen4(NVFP4).with_retained_slots(slots).with_settings(settings)), (0.5, folded), "{slots} slots");
        }
    }
}
