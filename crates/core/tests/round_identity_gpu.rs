//! The round identity test (GitHub #674, spec #672): two arms of the 27B's
//! decode round, chosen by measurement switches, run the same prompts and the
//! same draws and must commit the same tokens, at every width a load serves
//! and at its draft window, on every 27B load the spec names, under each
//! exception setting the load has, with greedy lanes and with sampled ones.
//!
//! Every arm is paired with the reference: the decode and verify graphs
//! replayed with every measurement switch unset, today's path. The first two
//! arms are pairs main already keeps byte for byte: `eager`, the same
//! traversal enqueued directly with no graph captured, and `round-timing`,
//! `IGNIS_ROUND_TIMING=1`, an instrument that moves no token, whose arm also
//! captures the graphs a second time on the same load. Each lever of spec
//! #672 appends its switch as an arm.
//!
//! # How a lever adds its arm
//!
//! One entry in [`ARMS`], under its ticket's line: a name for
//! `IGNIS_ROUND_IDENTITY_ARMS`, the switches the arm sets (main's path, as
//! `("IGNIS_DECODE_GRAPH_COPIES", "1")`) and `graphs: true`. Before each arm
//! the test unsets every switch any arm names and sets the arm's own, captures
//! the graphs again on the same load and pool (a switch read at capture takes
//! effect there, a switch read per round at its next round), runs the session
//! once with greedy lanes and once with sampled ones, and holds both to the
//! reference's tokens. An arm with `graphs: false` runs eagerly, before the
//! load's first capture: a load has no way back to eager rounds once a width
//! is captured, so a switch read only at capture never reaches such an arm.
//! A lever that needs a load the table lacks adds a [`LOADS`] entry; a wider
//! draft window (#666) is a load at that window: `window` is a field of the
//! load, and the session's context grows with it.
//!
//! # The session
//!
//! On one sequence pool of the load's lanes, lanes join one at a time: lane
//! `w - 1` is prefilled between the rounds of the lanes already there, then
//! the `w` lanes ride [`PLAIN_ROUNDS`] plain rounds and [`VERIFY_ROUNDS`]
//! verify rounds together, each verify round drafting the load's whole window
//! (no budget, no stop ids). Halfway through the verify rounds come a
//! constrained round, lane 0 held to a permitted set (the ten digits), which
//! runs eagerly whatever the arm, then a verify round whose every run the
//! host cuts one token short, as a grammar's check-first cut does (GitHub
//! #590): a sampled lane's count of the token cut off comes back to the host,
//! and the session fails if no run of two or more was cut; then a
//! teacher-forced verify round (GitHub #267), each lane forced to a run of
//! the digits, which runs eagerly where a lane samples under the sampled
//! draft (its recording is on the device, which no graph was captured with)
//! and so holds the eager verify traversal of each arm, the copy-free one
//! included, to the reference through the rounds after it. At the widest,
//! every odd lane is released and the rest ride verify rounds; each of them
//! is then snapshotted and restored from its snapshot, right after a verify
//! round that left its fold in flight where the arm defers, so that a
//! snapshot taken behind a fold still on the device has to carry the
//! committed state (the `sync-verify` arm's, taken after a synchronized fold,
//! is the comparison); then they ride plain rounds. So every width from 1 to
//! the load's lanes runs every kind of round,
//! from the graphs or eagerly as the arm says (every round asserts which), and
//! the transitions a lever that keeps work in flight has to survive all
//! happen: a prefill and a release between rounds, a width that grows and one
//! that shrinks, a plain or a constrained round after a verify round and the
//! reverse. Every round's tokens are compared, each verify run ended by -1 in
//! its lane's stream.
//!
//! GitHub #676: a DFlash2 load's verify rounds return with their fold in
//! flight once its graphs are captured, unless the arm sets
//! `IGNIS_DEFER_VERIFY=0`, and an MTP load's never do; so the `eager` arm's,
//! run before the load's first capture, return as `sync-verify`'s do. Each
//! arm's sessions assert which from the load's count of such rounds, and a
//! capture's drafter append graphs from their ready mask. The NVFP4 body
//! loads once per exception setting in one process, so a run of both settings
//! holds a second load's deferred rounds, on staging of its own, to main's
//! tokens: what the host-mapped memory following the load, not the process,
//! has to keep.
//!
//! On the vision load, lane 0's prompt is a multimodal span whose first four
//! tokens rotate as a 2x2 image at the prompt's start would, which leaves the
//! sequence a rope delta of [`IMAGE_ROPE_DELTA`]: every round after rotates
//! the lane at its positions plus that delta, the input a round stages for a
//! lane with an image.
//!
//! # Round shapes (#687)
//!
//! A DFlash2 load whose window is past [`BASE_WINDOW`] holds two round
//! shapes: the base shape, [`BASE_WINDOW`] + 1 columns a lane at every width,
//! and the extended shape, the load's window + 1 columns a lane at up to
//! [`EXTENDED_LANES`] lanes. `nvfp4-dflash2-w15`, `nvfp4-dflash2-w10` (a
//! window whose second attention chunk is 3 columns, not a whole tile) and
//! `nvfp4-vision-w15` (lane 0 under a rope delta) are such loads, and every
//! arm of them runs, the reference included, under [`ROUND_SHAPE`]`=extended`
//! ([`Load::round_shape`]): their verify rounds are extended at widths 1 to
//! [`EXTENDED_LANES`], and at the base shape past them; a round whose runs the
//! host cuts takes its shape like any other (#691). Every verify round asserts
//! the drafts its shape carries ([`round_drafts`]), so each arm holds the
//! extended round -- from its graphs, eager, deferred and synchronized, timed,
//! host-cut, teacher-forced -- to the reference's tokens beside the base one,
//! and the program's stats report both shapes ([`round_shape_stats`]).
//!
//! The base shape of such a load is the round of a load at [`BASE_WINDOW`]
//! drafts, token for token: the second test here
//! ([`a_fifteen_draft_loads_base_rounds_commit_a_seven_draft_loads_tokens`])
//! runs the session on each load of [`TWO_SHAPE_LOADS`] under
//! [`ROUND_SHAPE`]`=base` and on a load at [`BASE_WINDOW`] of the same body
//! and lanes that reserves its context ([`Load::sized_for`]), and compares
//! the two, greedy lanes and sampled ones, at every width; then a verify
//! round under a value the switch does not know is refused, naming it.
//!
//! # The shape rule (#689) and the shape policy (#690)
//!
//! With the switch unset a two-shape load's rounds take the shape the shape
//! rule and the shape policy give them: a lane asks from its own earlier
//! rounds, and the default policy `aggregate` runs a round of 1 to
//! [`EXTENDED_LANES`] lanes extended at one lane where the lane asks, and at
//! two or more where a lane asks with no extended round in its window
//! (granted) or the asking lanes' expected drafts past 7 exceed the wider
//! round's cost to every lane. `nvfp4-dflash2-w15-rule` is such a load
//! ([`Load::follows_the_rule`]), every arm of it, the reference included. The
//! session keeps a mirror of each lane's ask and recent rounds, written from
//! the spec's rule and policy at their defaults (`support/shape_policy.rs`),
//! moves it by every verify round's extent and accept (a cut round's by what
//! the target accepted, before the cut; a restore keeps the ask and empties
//! the rounds), and holds each round's shape to it, so the shape changes fall
//! wherever the text puts them, the same in every arm as in the reference. Then, at each width the extended shape runs, the session takes
//! the same lanes from the base shape to the extended one and back, on a live
//! verify round, on one the host cuts (#691) and on a teacher-forced one, by
//! naming [`ROUND_SHAPE`] for one round at a time ([`CROSSING`]), and gives
//! the rule the round after: a fold in flight, a cut, a forced round and each
//! arm's switch all cross the change.
//!
//! # The trellis body's two shapes (#695)
//!
//! The 16 GB and 24 GB profiles load the trellis body (the `sc30` artifact)
//! at 2 and 8 lanes. `trellis-16gb-w15-rule` and `trellis-24gb-w15-rule` are
//! it at 15 drafts under the shape rule at those lanes, so its rounds cross
//! the shapes as the NVFP4 body's do: at 2 lanes the extended shape, 32
//! columns against the base shape's 16, sizes the buffers both shapes share,
//! and at 8 both shapes are 64 columns
//! ([`ROUND_COLUMNS`], held of each shape the load reports). Both are held to
//! a 7-draft load of the same lanes by the second test, and
//! `trellis-16gb-w8` runs every arm under `extended` at the smallest window
//! past the base shape's, 9 columns a lane. On the RTX 5090 the extended
//! round attends on ignis's chunks there too; the arm on the vendored chunks
//! holds the route a card without ignis's route takes.
//!
//! #720: `trellis-24gb-w15-rule` is a load of [`MIXED_LOADS`], so its
//! sessions end with the mixed rounds below, under the shape rule, all twelve
//! mixes at its 8 lanes; `trellis-16gb-w15-rule`'s pool of 2 lanes and no
//! retained slot holds no mix (the 1+1 mix's fold wants 3 slots), and the
//! mixed arms' captures there make none ([`mixed_graph_nodes`]).
//!
//! # Loads and weights
//!
//! [`LOADS`]: the NVFP4 body with DFlash2 at 7, with its MTP head at the
//! window the 12 GB class drafts at, and with vision bound beside DFlash2 (the
//! RTX 5090 profile's load, the tower in host memory); the trellis bodies of
//! the 16 GB class (the `sc30` artifact, DFlash2 at 7) and of the 12 GB class
//! (`ig28`, MTP at 7). Each drafts by the server's default rule for its
//! drafter, over hq-e8-2b KV, at 8 lanes: past the 16 and 12 GB profiles' 2
//! and 1, which an operator can raise, so that widths 1-8 run on both bodies
//! (#695's two-shape trellis loads at their profiles' lanes, above).
//! Every load names its exception weights. The NVFP4 body runs under `bf16`
//! and under `fp8`, which needs compute capability 12.0 (on another card, set
//! `IGNIS_ROUND_IDENTITY_WEIGHTS=bf16`). The trellis body holds no BF16
//! exception tensor, so `fp8` would load it byte for byte as `bf16` does: it
//! runs once, as `bf16`, whichever setting the weights filter names. The test
//! binds and loads the model itself and reads
//! no config file, the user's included. One materialize per load and weights,
//! released before the next; one model load and one pool serve every arm.
//! Each load then prints its seconds and its checks' (#710).
//!
//! # The decode graph's nodes
//!
//! On the NVFP4 body with DFlash2 the reference's capture and the
//! `decode-graph-copies` arms' are also held to their copies (#677, #680,
//! [`copy_free_graphs`]): on a card of compute capability 12 the reference's
//! decode graphs copy nothing at any width, its width-1 graph is
//! [`COPY_FREE_WIDTH_1_NODES`] nodes, and its verify graphs keep only the
//! drafter's [`DRAFTER_COPIES`]; the `decode-graph-copies` arm's are main's,
//! with their copies, and the `decode-graph-copies-wide` arm's main's but the
//! width-1 decode graph, which is the reference's. #681: each `gdn-gating-*`
//! arm's capture reports the home its switch names
//! (`ProgramStats::gdn_gating`), and its graphs copy as the reference's do.
//! #712: on every load the reference's verify and drafter append graphs, each
//! round shape's at each width, are printed, and held node for node to main's
//! where [`MAIN_GRAPH_NODES`] names the load, on a card of compute capability
//! 12 ([`uniform_graph_nodes`]); a digest of the reference's tokens is printed
//! beside them, so that two builds' runs say whether they commit one text.
//!
//! # Mixed rounds (#713)
//!
//! A mixed round carries lanes of both shapes, an extended group beside a
//! base group; the test forces a round's mix by naming each lane's shape
//! ([`decode_program_verify_mixed`], and a teacher-forced round's
//! `lane_shapes`), never by a switch. On each load of [`MIXED_LOADS`] every
//! session ends with [`MIXED_RIDES`]: two of the lanes left after the release
//! ride a mix of one extended lane beside one base lane, live, teacher-forced
//! and live again, the second lane extended first so that the round's rows are
//! not the caller's; each lane drafts its own shape's window and reports its
//! own shape, and each round replays the mix's graph where the arm captured it
//! (`IGNIS_MIXED_ROUNDS=1`, [`MIXED_ROUNDS`]), eagerly otherwise, the
//! reference's included. So the arms that capture the mixed graphs again, time
//! them and run them synchronized hold the graph's rounds to the reference's
//! eager ones, and every other arm holds its eager mixed rounds; each arm's
//! capture reports the graphs' nodes of every mix the load holds where it asks
//! for them and none where it does not ([`mixed_graph_nodes`], #714: all twelve
//! at 8 lanes, each mix's measured bytes within the plan's line), and the
//! reference prints a digest of its tokens before those rounds, which a build
//! that leaves the uniform rounds as they were keeps.
//!
//! #714: then every lane is released, the load's lanes are prefilled afresh
//! and they ride [`MIX_RIDES`]: each of the twelve mixes once, lane 0 (the
//! vision load's image lane, under its rope delta) at both shapes; three lanes
//! from a mix to the uniform base round, the uniform extended round and
//! another mix; a teacher-forced mix of five lanes; and a mix of five lanes, a
//! snapshot and a restore of each of them right after it, and the same mix
//! again. Every arm holds those rounds to the reference's too. The
//! `mixed-capture-failure` arm is not held to the reference: the test seam
//! fails one mix's capture, and that mix's forced round runs at the uniform
//! shape `aggregate` gives its lanes, from that shape's graph, counted in the
//! program's stats ([`capture_failure`]). With `IGNIS_ROUND_IDENTITY_TIMING_ROUNDS` set,
//! the round-timing arm of the mixed rounds first rides two lanes that many
//! rounds at the uniform extended shape, as many at the mix and as many at the
//! uniform base shape ([`time_mixed_rounds`]), so that the leaf's round timing
//! prints a block of each on the GPU clock, beside each lane's tokens a round
//! and how far its text at the mix follows its text at its own shape; nothing
//! is compared there.
//!
//! #716: after [`MIX_RIDES`] the same lanes ride [`HELD_RIDES`], mixed rounds
//! with lanes held to a grammar, the host cutting each held lane's run one
//! token short as a grammar's check-first cut does: held lanes in both groups
//! beside a free lane, all but one away from their caller's row. The host
//! is handed exactly the held lanes, by the caller's index, each its own run
//! at its own shape's window, and each commits what the host kept; each held
//! lane is then repaired from the scores its round kept, which on greedy lanes
//! a repair permitting every token proves are its own group's column (it draws
//! the pending token again), then by a mask without the pending token. A
//! mixed round of two other lanes follows, after which a repair of a lane the
//! last held round cut is refused (one stamp across both shapes and the
//! mixes), then the held lanes ride a teacher-forced mix, each in the other
//! group (a teacher-forced round takes no host cut). Every arm holds those
//! rounds and the repaired tokens to the reference's, and none of them falls
//! back to a uniform round.
//!
//! #718: under the mixed graph's build (the switch `IGNIS_MIXED_GRAPH_BUILD`
//! unset) every captured mix's graphs have one root and no memset node; the
//! `mixed-graph-build-off` arm captures them without it (`0`), two roots and
//! the vendored argmax's memset node in each verify graph
//! ([`mixed_graph_nodes`]), and holds their rounds to the reference's. It times
//! as `mixed-round-timing` does, and with
//! `IGNIS_ROUND_IDENTITY_TIMING_ROUNDS` set each of the two then also rides
//! that many rounds at 1+3, 2+2 and 1+5 ([`TIMED_MIXES`]), each after a capture
//! again, so that each mix prints `verify mixed` blocks of its own and a
//! digest of its text: one leg of the build's timing against its comparison.
//!
//! #720: with `IGNIS_ROUND_IDENTITY_TIMING_TABLE=1` beside
//! `IGNIS_ROUND_IDENTITY_TIMING_ROUNDS`, a timing arm rides every cell of the
//! cost table in place of those rides ([`time_cost_table`]): at each lane
//! count, the base round and each count of extended lanes 64 columns hold,
//! each after a capture again, so that each cell's period on the GPU clock
//! stands beside the base rounds of every column count, one leg of the
//! table's measurement on the load (the NVFP4 body's or the trellis body's).
//! #721: `IGNIS_ROUND_IDENTITY_TIMING_TABLE=reverse` rides the same cells in
//! the reverse order, so that legs alternating the two orders are mirrored.
//!
//! # The one pass (#778)
//!
//! On ignis's route an extended round runs its two 8-column chunks in one pass
//! with the switch unset. The `extended-one-pass-off` arm captures the graphs
//! under `IGNIS_EXTENDED_ONE_PASS=0`, one chunk at a time, and
//! `extended-one-pass-off-mixed` the mixed graphs under it too, so that a mix's
//! extended group replays the chunk loop beside its base group; both are held
//! to the reference's tokens exactly, the two forms writing the same partials
//! byte for byte, and every arm's capture says which form its extended rounds
//! took ([`extended_attention`]). Every load runs at its own context, the
//! envelope the attention splits by, under no rope scaling, so no profile's
//! context reaches the comparison.
//!
//! # Narrow runs
//!
//! `IGNIS_ROUND_IDENTITY_LOADS` (a comma list of load names),
//! `IGNIS_ROUND_IDENTITY_ARMS` (a comma list of arm names) and
//! `IGNIS_ROUND_IDENTITY_WEIGHTS` (`bf16`, `fp8`, or both) narrow the run;
//! each, unset, is everything. The weights filter narrows the settings a load
//! runs under, never the loads (#901): the trellis body, whose `fp8` load is
//! its `bf16` one, runs once as `bf16` whichever setting it names
//! (`support/round_identity_narrowing.rs`, held on the CPU by
//! `core_cpu/round_identity_narrowing.rs`). A name the test does not know fails it, naming
//! the ones it knows, and so does a run that compares nothing. The second
//! test runs the loads of [`TWO_SHAPE_LOADS`] the loads filter selects, and
//! nothing where it selects none of them.
//!
//! #901: `IGNIS_ROUND_IDENTITY_UNREACHED=skip` keeps every arm's capture and
//! every check the capture answers (its graphs' widths, nodes and copies, the
//! GDN gating's home, the mixed graphs, the round shapes, the extended round's
//! route) and leaves out the two sessions of an arm that would repeat others'
//! on the load, printing why: where no code the load runs acts on a switch
//! the arm sets (the FP8 products' off an `fp8` load, the drafter's and the
//! deferred verify's off a DFlash2 load, the extended round's off a load of
//! two shapes, the mixed graphs' off a load that holds no mix and rides
//! none), or the switch names what it gives unset on this card (the GDN
//! gating's home the reference's capture took), its sessions are the
//! reference's, or, where the switches
//! left are exactly another held arm's, that arm's. A switch the table in
//! `support/round_identity_narrowing.rs` does not name runs its sessions
//! everywhere. The quick tier sets it; the full profile does not.
//!
//! ```text
//! IGNIS_ROUND_IDENTITY_LOADS=nvfp4-dflash2 cargo test -p ignis-core --features cuda --test round_identity_gpu -- --ignored --nocapture
//! ```
//!
//! Explicit GPU profile (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1`
//! a missing artifact or GPU is a **skip**; under the profile the same
//! condition is a **hard failure**. Run via `scripts/gpu-profile.ps1`.

#![cfg(feature = "cuda")]

#[path = "support/shape_policy.rs"]
mod shape_policy;
#[path = "support/round_identity_narrowing.rs"]
mod narrowing;

use ignis_artifact::{bind_model_scope_27b_with, materialize, CudaDevice, FrontendSet, Reader, VisionResidency};
use ignis_artifact::machine_path;
use ignis_core::compute::ModelConfig;
use ignis_core::constrained::PermittedMask;
use ignis_core::gpu_profile;
use ignis_core::model_load::{load_qwen38_27b_with_decode_lanes, model_scope, Model};
use ignis_core::seq::{Seq, SeqPool, SeqPoolBudget};
use ignis_core::speculation::QWEN38_MTP_DEFAULT_DRAFT_TOKENS;
use ignis_core::step::{
    capture_decode_graphs, decode_program_batch_permitted, decode_program_batch_sampled, decode_program_verify_cut,
    decode_program_verify_forced, decode_program_verify_forced_with, decode_program_verify_mixed, decode_program_verify_mixed_cut,
    decode_program_verify_runs, fail_mixed_capture, prefill_program_multimodal, prefill_program_sampled, program_stats,
    repair_program, MixedFallback, MultimodalPrefill, PermittedLane, Redirect, SamplingParams, TeacherForcing, VerifyLane,
};
use ignis_core::{
    DraftRule, DrafterSampling, ExceptionWeights, HqDecodeAttention, KvFormat, PrefillAttention, PrefillLinear,
    RopeScaling, ShapePolicy, Speculation, SpeculativeBackend, Vision,
};

/// One arm of the round: the measurement switches it sets (every other switch
/// an arm names is unset) and whether its rounds replay the captured graphs.
#[derive(Debug)]
struct Arm {
    name: &'static str,
    switches: &'static [(&'static str, &'static str)],
    graphs: bool,
}

/// What every arm is held to: the graphs replayed, every switch unset.
const REFERENCE: Arm = Arm { name: "reference", switches: &[], graphs: true };

/// The arms, each held to [`REFERENCE`]. A lever appends its own under its
/// ticket's line, so that levers built side by side merge without a conflict.
const ARMS: &[Arm] = &[
    // #674: the eager round, which main keeps byte for byte with the graph's replay.
    Arm { name: "eager", switches: &[], graphs: false },
    // #674: the round timing, an instrument; its arm captures the graphs a second time.
    Arm { name: "round-timing", switches: &[("IGNIS_ROUND_TIMING", "1")], graphs: true },
    // #676's arm, below this line.
    Arm { name: "sync-verify", switches: &[("IGNIS_DEFER_VERIFY", "0")], graphs: true },

    // #677's arm, below this line.
    Arm { name: "decode-graph-copies", switches: &[("IGNIS_DECODE_GRAPH_COPIES", "1")], graphs: true },

    // #678's arm, below this line.
    // The FP8 q|k|gate|v projection's one-row GEMV: an `fp8` load's lever (`bf16` runs no FP8 GEMV).
    Arm { name: "fp8-gemv-one-row", switches: &[("IGNIS_FP8_GEMV_PAIRED", "0")], graphs: true },

    // #679's arm, below this line.

    // #680's arm, below this line.
    Arm { name: "decode-graph-copies-wide", switches: &[("IGNIS_DECODE_GRAPH_COPIES", "wide")], graphs: true },

    // #681's arms, below this line: both homes of the GDN gating, so that the
    // one the unset switch does not take is held to the one it takes, whichever
    // that is (kernel/src/gdn_gating_home.h `kUnset`, `branch` on compute
    // capability 12 today; every other card keeps `chain`).
    Arm { name: "gdn-gating-chain", switches: &[("IGNIS_GDN_GATING", "chain")], graphs: true },
    Arm { name: "gdn-gating-branch", switches: &[("IGNIS_GDN_GATING", "branch")], graphs: true },

    // #688's arm, below this line.
    // An extended round's attention on the vendored chunked route, to which the unset switch's
    // chunks on ignis's route are held at 1-4 lanes, on the loads of two shapes.
    Arm { name: "extended-attention-vendored", switches: &[(EXTENDED_ATTENTION, "vendored")], graphs: true },

    // #689's arms, below this line.

    // #691's arms, below this line.
    // None: a round whose runs the host cuts is a kind of round every arm rides
    // ([`Round::Cut`]), at both shapes on the two-shape loads and across them in
    // the rule load's crossings ([`CROSSING_KINDS`]).

    // #693's arm, below this line.
    // The FP8 exception products' 128-token tile at 9-16 tokens, main's: an `fp8` load's lever
    // (`bf16` runs no W8A8 product). It reaches a one-lane extended round (16 columns, 11 on the
    // window of 10), a two-lane base round (16) and a prefill chunk of 9-16 tokens
    // (`a_prefill_whose_last_chunk_is_9_to_16_tokens_writes_the_same_bytes_on_both_fp8_tiles`);
    // an extended round of 2-4 lanes (32-64 columns) takes the 128-token tile either way.
    Arm { name: TILE128_ARM, switches: &[("IGNIS_FP8_W8A8_TILE16", "0")], graphs: true },

    // #694's arms, below this line.
    // The drafter's append projecting its whole q | k | v product, main's: the lever projects only
    // the key and value rows it keeps in an append of 5-32 columns (a base round at 1-4 lanes, an
    // extended one at 1-2, 11 and 22 columns on the window of 10); a wider append, a prefill
    // chunk's taps and a carried anchor project the whole product either way.
    Arm { name: "dflash2-append-qkv", switches: &[("IGNIS_DFLASH2_APPEND_KV_ONLY", "0")], graphs: true },
    // The drafter forward's conv projections and q | k | v on the vendored launch, main's: the lever
    // runs them on 4 warps a CTA at 5-16 columns (a base round at 1-2 lanes, an extended one at 1,
    // 11 columns on the window of 10); a wider round runs the vendored launch either way.
    Arm { name: "dflash2-small-t-vendored", switches: &[("IGNIS_DFLASH2_SMALL_T_FILL", "0")], graphs: true },

    // #695's arms, below this line.

    // #713's arms, below this line.
    // The mixed rounds' graphs, captured again on the same load under IGNIS_MIXED_ROUNDS=1, whose
    // replays of the sessions' forced mixes are held to the reference's eager rounds; then timed;
    // then with the deferred verify's synchronous form.
    Arm { name: "mixed-rounds", switches: &[(MIXED_ROUNDS, "1")], graphs: true },
    Arm { name: "mixed-round-timing", switches: &[(MIXED_ROUNDS, "1"), ("IGNIS_ROUND_TIMING", "1")], graphs: true },
    Arm { name: "mixed-sync-verify", switches: &[(MIXED_ROUNDS, "1"), ("IGNIS_DEFER_VERIFY", "0")], graphs: true },

    // #714's arms, below this line.
    // Not held to the reference: on a load of [`MIXED_LOADS`], the capture of one mix fails at the
    // test seam's ask, and its forced rounds run at the uniform round shape `aggregate` chooses,
    // counted ([`capture_failure`]).
    Arm { name: CAPTURE_FAILURE_ARM, switches: &[(MIXED_ROUNDS, "1")], graphs: true },

    // #716's arms, below this line.
    // None: mixed rounds with lanes held to a grammar, the repair after each cut and a repair
    // refused after a mixed round the lane sat out are rides every arm's sessions take on the
    // loads of [`MIXED_LOADS`] ([`HELD_RIDES`]).

    // #718's arms, below this line.
    // The mixed graphs built without the mixed graph's build (two roots, the argmax zeroed by a
    // memset node, no stream priority), captured again on the same load and timed as the
    // `mixed-round-timing` arm's are (with the build), so that IGNIS_ROUND_IDENTITY_TIMING_ROUNDS
    // times both builds' mixes ([`time_mixed_rounds`]); held to the reference's eager rounds, which
    // take the build, and to the old graphs' form ([`mixed_graph_nodes`]).
    Arm { name: MIXED_GRAPH_BUILD_OFF_ARM, switches: &[(MIXED_ROUNDS, "1"), (MIXED_GRAPH_BUILD, "0"), ("IGNIS_ROUND_TIMING", "1")], graphs: true },

    // #720's arms, below this line.
    // None: the trellis body's 24 GB load rides the mixed rounds every arm's sessions take
    // ([`MIXED_LOADS`]), and its 16 GB load, which holds no mix, captures none under the mixed
    // arms ([`mixed_graph_nodes`]).

    // #778's arms, below this line.
    // An extended round's attention on ignis's route one chunk at a time, the chunk loop, to which
    // the unset switch's one pass is held at 1-4 lanes on the loads of two shapes: the two write the
    // same partials byte for byte, so the tokens are equal, not ADR 0104's class. Then the same with
    // the mixed rounds' graphs captured, so that a mix's extended group runs the chunk loop from its
    // graph beside the base group, held to the reference's eager mixed rounds in one pass.
    Arm { name: "extended-one-pass-off", switches: &[(EXTENDED_ONE_PASS, "0")], graphs: true },
    Arm { name: "extended-one-pass-off-mixed", switches: &[(MIXED_ROUNDS, "1"), (EXTENDED_ONE_PASS, "0")], graphs: true },
];

/// #713: the switch that captures the mixed rounds' graphs, read at capture;
/// the loads whose sessions end with forced mixed rounds (#720: and the
/// trellis body's at the 24 GB profile's 8 lanes); and those rounds: each a
/// kind of round and the shapes of its two riders, extended where `true`.
const MIXED_ROUNDS: &str = "IGNIS_MIXED_ROUNDS";
const MIXED_LOADS: [&str; 3] = ["nvfp4-dflash2-w15", "nvfp4-vision-w15", "trellis-24gb-w15-rule"];
const MIXED_RIDES: [(Round, &[bool]); 3] =
    [(Round::Verify, &[false, true]), (Round::Forced, &[true, false]), (Round::Verify, &[true, false])];

/// #714: on the same loads, after [`MIXED_RIDES`], every lane is released and
/// the load's lanes are prefilled afresh (so the context the session reserves
/// is the build's before mixed rounds), and they ride every mix of the leaf's
/// table once, each a live round of the lanes named, extended where `true`,
/// lane 0 (the vision load's image lane) at both shapes and the rows mostly
/// not the caller's; then three lanes from a mix to the uniform base round, the
/// uniform extended round and another mix; then a teacher-forced mix of five
/// lanes; then a mix of five lanes, a snapshot and a restore of each of them
/// right after it ([`MIX_SNAPSHOT_AFTER`]), and the same mix again.
const MIX_RIDES: &[(Round, &[usize], &[bool])] = &[
    (Round::Verify, &[1, 0], &[false, true]),
    (Round::Verify, &[0, 1, 2], &[false, false, true]),
    (Round::Verify, &[0, 1, 2, 3], &[true, false, false, false]),
    (Round::Verify, &[0, 1, 2, 3, 4], &[false, false, false, false, true]),
    (Round::Verify, &[0, 1, 2, 3, 4, 5], &[false, false, true, false, false, false]),
    (Round::Verify, &[0, 1, 2, 3, 4, 5, 6], &[true, false, false, false, false, false, false]),
    (Round::Verify, &[0, 1, 2], &[true, false, true]),
    (Round::Verify, &[0, 1, 2, 3], &[false, true, false, true]),
    (Round::Verify, &[0, 1, 2, 3, 4], &[true, false, false, false, true]),
    (Round::Verify, &[0, 1, 2, 3, 4, 5], &[false, false, false, true, true, false]),
    (Round::Verify, &[0, 1, 2, 3], &[true, true, false, true]),
    (Round::Verify, &[0, 1, 2, 3, 4], &[false, true, true, false, true]),
    (Round::Verify, &[0, 1, 2], &[true, false, false]),
    (Round::Verify, &[0, 1, 2], &[false, false, false]),
    (Round::Verify, &[0, 1, 2], &[true, true, true]),
    (Round::Verify, &[0, 1, 2], &[false, true, true]),
    (Round::Forced, &[0, 1, 2, 3, 4], &[true, false, true, false, true]),
    (Round::Verify, &[0, 1, 2, 3, 4], &[false, true, false, true, false]),
    (Round::Verify, &[0, 1, 2, 3, 4], &[false, true, false, true, false]),
];
/// #714: the ride of [`MIX_RIDES`] whose lanes are snapshotted and restored right after it.
const MIX_SNAPSHOT_AFTER: usize = 17;
/// #714: the token the session writes in each lane's stream where its mixed
/// rounds begin, which no round commits: what [`before_mixed_rides`] cuts at.
const MIXED_MARK: i32 = -2;
/// #714: the arm that fails one mix's capture, and that mix: two extended
/// lanes beside one base lane.
const CAPTURE_FAILURE_ARM: &str = "mixed-capture-failure";
const FAILED_MIX: (u32, u32) = (2, 1);

/// #716: on the same loads, after [`MIX_RIDES`], on the same lanes: live mixed
/// rounds with lanes held to a grammar ([`ride_held`]), each of the lanes
/// named, extended where the second list says, the host cutting the run of
/// each lane the third marks: held lanes in both groups beside a free lane,
/// all but one of them away from their caller's row, each repaired right
/// after its round.
/// Then two lanes the last of them did not hold ride [`HELD_STAMP_RIDE`], after
/// which a repair of a lane it held is refused; then the held lanes ride a
/// teacher-forced mix, each in the other group ([`HELD_FORCED_RIDE`]): a
/// teacher-forced round takes no host cut (#590).
const HELD_RIDES: [(&[usize], &[bool], &[bool]); 2] = [
    (&[0, 1, 2], &[false, true, false], &[true, true, false]),
    (&[0, 1, 2, 3], &[true, false, false, true], &[true, false, true, true]),
];
const HELD_STAMP_RIDE: (&[usize], &[bool]) = (&[0, 1], &[true, false]);
const HELD_FORCED_RIDE: (&[usize], &[bool]) = (&[0, 1, 2, 3], &[false, true, true, false]);

/// #718: the switch that builds the mixed graphs without the mixed graph's
/// build, read at capture, and its arm; and the mixes [`time_mixed_rounds`]
/// times beside the two-lane one, each lane extended where `true`: 1+3, 2+2
/// and 1+5.
const MIXED_GRAPH_BUILD: &str = "IGNIS_MIXED_GRAPH_BUILD";
const MIXED_GRAPH_BUILD_OFF_ARM: &str = "mixed-graph-build-off";
const TIMED_MIXES: [&[bool]; 3] =
    [&[true, false, false, false], &[true, true, false, false], &[true, false, false, false, false, false]];

/// #721 (opt-in): `IGNIS_ROUND_IDENTITY_TIMING_CONTEXT=<tokens>` beside the
/// cost table's timing prefills each timed lane to that many tokens, its
/// prompt behind [`TIMING_TEXT`]'s, and rides it [`TIMING_RIDE_TOKENS`] more,
/// and the load takes the served gate's context, [`TIMING_MAX_CONTEXT`], from
/// which its attention's envelope, and so its route, is chosen; the sessions
/// keep their own context. Unset: none.
fn timing_context() -> Option<u32> {
    let raw = std::env::var("IGNIS_ROUND_IDENTITY_TIMING_CONTEXT").ok()?;
    Some(raw.parse().unwrap_or_else(|e| panic!("IGNIS_ROUND_IDENTITY_TIMING_CONTEXT={raw}: {e}")))
}
const TIMING_MAX_CONTEXT: u32 = 262_144;
const TIMING_RIDE_TOKENS: u32 = 1_536;
const TIMING_TEXT: &str = include_str!("../../../docs/user/concepts/speculative-decoding.md");

/// #687: the switch that names a two-shape load's round shape, read at each
/// verify round; the base shape's drafts a lane, and the most lanes a round
/// at the extended shape runs.
const ROUND_SHAPE: &str = "IGNIS_ROUND_SHAPE";
const BASE_WINDOW: u32 = 7;
const EXTENDED_LANES: usize = 4;
/// The most columns a round of either shape carries: 8 lanes of 8, 4 of 16.
const ROUND_COLUMNS: u32 = 64;
/// The loads whose base shape the second test holds to a 7-draft load's:
/// the NVFP4 body's, and (#695) the trellis body's at each of its profiles'
/// lanes.
const TWO_SHAPE_LOADS: [&str; 3] = ["nvfp4-dflash2-w15", "trellis-16gb-w15-rule", "trellis-24gb-w15-rule"];
/// #689: the shapes [`ROUND_SHAPE`] names, one round each, after which a
/// rule load's lanes cross at each width the extended shape runs: from the
/// base shape to the extended one and back, then the rule's own.
const CROSSING: [Option<&str>; 4] = [Some("base"), Some("extended"), Some("base"), None];
/// The kinds of round each crossing runs on: live, host-cut (#691) and
/// teacher-forced.
const CROSSING_KINDS: [Round; 3] = [Round::Verify, Round::Cut, Round::Forced];

/// #688: the switch that names the route of an extended round's attention,
/// read at each capture ([`extended_attention`]).
const EXTENDED_ATTENTION: &str = "IGNIS_EXTENDED_ATTENTION";
/// #778: the switch that runs an extended round's two chunks on ignis's route
/// in one pass (`1`, unset) or one at a time (`0`), read at each capture
/// ([`extended_attention`]).
const EXTENDED_ONE_PASS: &str = "IGNIS_EXTENDED_ONE_PASS";

/// #687: the drafts a verify round of `width` lanes carries each lane on
/// `load`: the load's window on a load of one shape; on a load of two, the
/// window at the extended shape, where the round has no more than
/// [`EXTENDED_LANES`] lanes and the shape [`ROUND_SHAPE`]
/// names (`named`) is `extended`, or (#689, #690) with it unset the shape
/// policy extends the round from its lanes' asks (`policy_extends`), and the
/// base shape's [`BASE_WINDOW`] otherwise. #691: a round whose runs the host
/// cuts is no exception.
fn round_drafts(load: &Load, width: usize, named: Option<&str>, policy_extends: bool) -> u32 {
    if !load.two_shapes() {
        return load.window;
    }
    let extended = width <= EXTENDED_LANES
        && match named {
            Some(value) => value == "extended",
            None => policy_extends,
        };
    if extended { load.window } else { BASE_WINDOW }
}

/// One 27B load every arm runs on.
struct Load {
    /// Its name in `IGNIS_ROUND_IDENTITY_LOADS`.
    name: &'static str,
    /// The variable that names its artifact ([`machine_path`]).
    artifact: &'static str,
    /// The drafter, the draft window every verify round drafts, and the draft
    /// rule the server's default gives that drafter.
    backend: SpeculativeBackend,
    window: u32,
    draft_rule: DraftRule,
    /// The widest round: the session runs every width from 1 to it.
    lanes: u32,
    /// Vision bound, the tower in host memory as the RTX 5090 profile has it.
    vision: bool,
    /// Whether the body holds BF16 exception tensors, which `fp8` converts.
    exceptions: bool,
    /// #687: the window the session's context is sized for where it is not
    /// the load's own: a load held to another load's tokens reserves that
    /// load's context, the envelope its attention splits by.
    sized_for: Option<u32>,
    /// #687: [`ROUND_SHAPE`]'s value on every arm of the load, the reference
    /// included.
    round_shape: Option<&'static str>,
}

/// The variables that name the NVFP4 artifact, the 16 GB class's trellis
/// artifact and the 12 GB class's.
const NVFP4: &str = "IGNIS_ARTIFACT_27B";
const TRELLIS_16GB: &str = "IGNIS_ARTIFACT_27B_16G";
const TRELLIS_12GB: &str = "IGNIS_ARTIFACT_27B_12G";

const LOADS: &[Load] = &[
    Load {
        name: "nvfp4-dflash2",
        artifact: NVFP4,
        backend: SpeculativeBackend::Dflash2,
        window: 7,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: false,
        exceptions: true,
        sized_for: None,
        round_shape: None,
    },
    Load {
        name: "nvfp4-mtp",
        artifact: NVFP4,
        backend: SpeculativeBackend::Mtp,
        window: QWEN38_MTP_DEFAULT_DRAFT_TOKENS,
        draft_rule: DraftRule::Fixed,
        lanes: 8,
        vision: false,
        exceptions: true,
        sized_for: None,
        round_shape: None,
    },
    Load {
        name: "nvfp4-vision",
        artifact: NVFP4,
        backend: SpeculativeBackend::Dflash2,
        window: 7,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: true,
        exceptions: true,
        sized_for: None,
        round_shape: None,
    },
    // #687: DFlash2 at 15 drafts, both round shapes, every arm under
    // `IGNIS_ROUND_SHAPE=extended`: its rounds are extended at widths 1-4 (16
    // columns a lane) and at the base shape at 5-8 (8).
    Load {
        name: "nvfp4-dflash2-w15",
        artifact: NVFP4,
        backend: SpeculativeBackend::Dflash2,
        window: 15,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: false,
        exceptions: true,
        sized_for: None,
        round_shape: Some("extended"),
    },
    // #687: a window between the two shapes' ends, 11 columns a lane: the
    // extended round's second attention chunk is 3 columns, not a whole tile.
    Load {
        name: "nvfp4-dflash2-w10",
        artifact: NVFP4,
        backend: SpeculativeBackend::Dflash2,
        window: 10,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: false,
        exceptions: true,
        sized_for: None,
        round_shape: Some("extended"),
    },
    // #687: both round shapes with vision bound, so that lane 0's extended
    // rounds rotate at its positions plus a rope delta, staged at the extended
    // shape's stride.
    Load {
        name: "nvfp4-vision-w15",
        artifact: NVFP4,
        backend: SpeculativeBackend::Dflash2,
        window: 15,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: true,
        exceptions: true,
        sized_for: None,
        round_shape: Some("extended"),
    },
    // #688's loads, below this line.

    // #689's loads, below this line.
    // DFlash2 at 15 drafts under the shape rule, every arm with the switch
    // unset: its rounds take the shape their lanes ask, and its session
    // crosses the shapes at widths 1-4.
    Load {
        name: "nvfp4-dflash2-w15-rule",
        artifact: NVFP4,
        backend: SpeculativeBackend::Dflash2,
        window: 15,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: false,
        exceptions: true,
        sized_for: None,
        round_shape: None,
    },

    // #691's loads, below this line.

    // #693's loads, below this line.

    // #694's loads, below this line.

    // #695's loads, below this line.
    // The trellis body the 16 GB and 24 GB profiles load (the `sc30` artifact) with DFlash2 at 15
    // drafts under the shape rule, every arm with the switch unset, at each profile's lanes: at the
    // 16 GB profile's 2 the extended shape (2 x 16 columns) is the larger and sizes the shared
    // buffers; at the 24 GB profile's 8 both shapes are 64.
    Load {
        name: "trellis-16gb-w15-rule",
        artifact: TRELLIS_16GB,
        backend: SpeculativeBackend::Dflash2,
        window: 15,
        draft_rule: DraftRule::Sampled,
        lanes: 2,
        vision: false,
        exceptions: false,
        sized_for: None,
        round_shape: None,
    },
    Load {
        name: "trellis-24gb-w15-rule",
        artifact: TRELLIS_16GB,
        backend: SpeculativeBackend::Dflash2,
        window: 15,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: false,
        exceptions: false,
        sized_for: None,
        round_shape: None,
    },
    // The same body at the smallest window past the base shape's, every arm under `extended`
    // at the 16 GB profile's 2 lanes: 9 columns a lane, a second attention chunk of one.
    Load {
        name: "trellis-16gb-w8",
        artifact: TRELLIS_16GB,
        backend: SpeculativeBackend::Dflash2,
        window: 8,
        draft_rule: DraftRule::Sampled,
        lanes: 2,
        vision: false,
        exceptions: false,
        sized_for: None,
        round_shape: Some("extended"),
    },

    Load {
        name: "trellis-16gb",
        artifact: TRELLIS_16GB,
        backend: SpeculativeBackend::Dflash2,
        window: 7,
        draft_rule: DraftRule::Sampled,
        lanes: 8,
        vision: false,
        exceptions: false,
        sized_for: None,
        round_shape: None,
    },
    Load {
        name: "trellis-12gb",
        artifact: TRELLIS_12GB,
        backend: SpeculativeBackend::Mtp,
        window: QWEN38_MTP_DEFAULT_DRAFT_TOKENS,
        draft_rule: DraftRule::Fixed,
        lanes: 8,
        vision: false,
        exceptions: false,
        sized_for: None,
        round_shape: None,
    },
];

/// #677, #680: the load whose decode and verify graphs [`copy_free_graphs`]
/// pins, and its copy-free width-1 decode graph's nodes on a card of compute
/// capability 12, every one a kernel; main's decode round copies each of the
/// 64 layers' residual and each of the 48 GDN layers' q, k and v out of the
/// conv plane, at every width, and main's verify round each layer's residual
/// beside the drafter's copies: its five feature taps, the final hidden it
/// keeps and its own forward's sixteen, which no copy-free round removes.
const COPY_FREE_LOAD: &str = "nvfp4-dflash2";
const COPY_FREE_WIDTH_1_NODES: u32 = 677;
/// #681: the GDN gating's homes, as `ProgramStats::gdn_gating` reports them.
const GATING_HOMES: [(&str, u32); 2] = [("chain", 0), ("branch", 1)];
const MAIN_COPIES: u32 = 64 + 3 * 48;
const RESIDUAL_COPIES: u32 = 64;
const DRAFTER_COPIES: u32 = 5 + 1 + 16;

/// #712: a load's uniform verify graphs and drafter append graphs as main
/// captures them with every switch unset, node for node, on a card of compute
/// capability 12: for each round shape the load builds, the base shape first,
/// the verify graph's nodes and the append graph's at each width (entry
/// `w - 1`; 0 past the shape's lanes, and for the append on a load that
/// captures none). Keyed by the session's label, the load and its exception
/// weights; [`uniform_graph_nodes`] holds the reference's capture to it.
struct GraphNodes {
    label: &'static str,
    shapes: &'static [ShapeNodes],
}

struct ShapeNodes {
    verify: [u32; 8],
    append: [u32; 8],
}

const MAIN_GRAPH_NODES: &[GraphNodes] = &[
    GraphNodes { label: "nvfp4-dflash2 bf16", shapes: &[BASE_BF16] },
    GraphNodes { label: "nvfp4-dflash2 fp8", shapes: &[BASE_FP8] },
    GraphNodes { label: "nvfp4-mtp bf16", shapes: &[ShapeNodes { verify: [1125, 1077, 1077, 1077, 1077, 1077, 1077, 1077], append: [0; 8] }] },
    GraphNodes { label: "nvfp4-mtp fp8", shapes: &[ShapeNodes { verify: [1125, 1086, 1086, 1086, 1086, 1086, 1086, 1086], append: [0; 8] }] },
    GraphNodes {
        label: "nvfp4-dflash2-w15 bf16",
        shapes: &[BASE_BF16, ShapeNodes { verify: [1042, 1047, 1078, 1068, 0, 0, 0, 0], append: EXTENDED_APPEND }],
    },
    GraphNodes {
        label: "nvfp4-dflash2-w15 fp8",
        shapes: &[BASE_FP8, ShapeNodes { verify: [1051, 1056, 1087, 1077, 0, 0, 0, 0], append: EXTENDED_APPEND }],
    },
];
/// The NVFP4 body's DFlash2 rounds at 7 drafts, a 7-draft load's and a
/// 15-draft load's base shape alike, under each exception setting; and the
/// append after an extended round of 1-4 lanes.
const BASE_BF16: ShapeNodes = ShapeNodes { verify: [1058, 1010, 1015, 1015, 1046, 1046, 1051, 1036], append: BASE_APPEND };
const BASE_FP8: ShapeNodes = ShapeNodes { verify: [1058, 1019, 1024, 1024, 1055, 1055, 1060, 1045], append: BASE_APPEND };
const BASE_APPEND: [u32; 8] = [32, 32, 32, 32, 38, 38, 38, 32];
const EXTENDED_APPEND: [u32; 8] = [32, 32, 38, 32, 0, 0, 0, 0];

/// Plain rounds, then verify rounds, at each width of the session.
const PLAIN_ROUNDS: u32 = 4;
const VERIFY_ROUNDS: u32 = 4;
/// And, halfway through the verify rounds, one constrained round, one
/// verify round the host cuts and one teacher-forced verify round.
const CONSTRAINED_ROUNDS: u32 = 1;
const CUT_ROUNDS: u32 = 1;
const FORCED_ROUNDS: u32 = 1;
/// The most tokens a prompt below takes.
const PROMPT_TOKENS: u32 = 64;
/// The load's prefill chunk: every prompt fits one.
const CHUNK: u32 = 128;
/// The vision lane's rope delta: a 2x2 image's four tokens take two positions.
const IMAGE_ROPE_DELTA: i32 = -2;

/// One prompt per lane, in a user turn with thinking closed.
const PROMPTS: [&str; 8] = [
    "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
    "List the planets of the solar system in order, one per line.",
    "Explain in two sentences what a hash map is.",
    "Write a JSON object describing a book with its title, author, year and three tags.",
    "Compute, step by step, 17 * 23 and give the final number on the last line.",
    "Write a Rust function that reverses a string, with a doc comment.",
    "Name five prime numbers greater than 100 and say why each one is prime.",
    "Describe how a binary search works, as a numbered list of steps.",
];

impl Load {
    fn speculation(&self) -> Speculation {
        Speculation::new(self.backend, self.window)
            .unwrap_or_else(|e| panic!("{}: speculation: {e}", self.name))
            .with_draft_rule(self.draft_rule, DrafterSampling::default())
    }

    fn vision(&self) -> Option<Vision> {
        self.vision.then(|| Vision::default().with_residency(VisionResidency::Host))
    }

    /// #720: the load's body, whose cost table it runs.
    fn body(&self) -> ignis_artifact::Body27b {
        if self.artifact == NVFP4 { ignis_artifact::Body27b::Nvfp4 } else { ignis_artifact::Body27b::Trellis }
    }

    /// The context the session's longest-lived lane needs: its prompt, then
    /// at each width and once more after the release its plain and
    /// constrained tokens and whole verify runs, the forced one's included.
    fn context(&self) -> u32 {
        let window = self.sized_for.unwrap_or(self.window);
        let rounds = PLAIN_ROUNDS + CONSTRAINED_ROUNDS + (VERIFY_ROUNDS + CUT_ROUNDS + FORCED_ROUNDS) * (window + 1);
        // #689: and on a rule load, a crossing at each width the extended
        // shape runs.
        let crossings = if self.follows_the_rule() {
            self.lanes.min(EXTENDED_LANES as u32) * (CROSSING.len() * CROSSING_KINDS.len()) as u32 * (window + 1)
        } else {
            0
        };
        // #713: and its mixed rounds' runs.
        let mixed = if self.mixes() { MIXED_RIDES.len() as u32 * (window + 1) } else { 0 };
        let tokens = PROMPT_TOKENS + (self.lanes + 1) * rounds + crossings + mixed;
        tokens.div_ceil(128) * 128
    }

    /// #713: whether the load's sessions end with [`MIXED_RIDES`] (#714: and
    /// [`MIX_RIDES`]): a load of [`MIXED_LOADS`] under
    /// [`ROUND_SHAPE`]`=extended` (#720: or under the shape rule; not the
    /// second test's twins of it, at the base shape or at 7 drafts).
    fn mixes(&self) -> bool {
        self.two_shapes() && self.round_shape != Some("base") && MIXED_LOADS.contains(&self.name) && self.lanes > 2
    }

    /// #689: whether the load's rounds take the shape the shape rule gives
    /// them: a load of two shapes with [`ROUND_SHAPE`] unset.
    fn follows_the_rule(&self) -> bool {
        self.two_shapes() && self.round_shape.is_none()
    }

    /// #687: whether the load holds two round shapes: DFlash2 past
    /// [`BASE_WINDOW`] drafts.
    fn two_shapes(&self) -> bool {
        self.backend == SpeculativeBackend::Dflash2 && self.window > BASE_WINDOW
    }
}

/// What a session commits, by lane: every plain round's token and every
/// verify round's run, each run followed by -1, in the order the lane rode
/// them.
type Committed = Vec<Vec<i32>>;

fn greedy(_lane: usize) -> SamplingParams {
    SamplingParams::greedy()
}

/// Each lane its own seed, temperature, truncation and penalties, so that the
/// sampler's per-lane settings, the penalty counts and a verify round's
/// take-back of a cut run's counts are all under the comparison.
fn sampled(lane: usize) -> SamplingParams {
    SamplingParams {
        temperature: 0.6 + 0.1 * lane as f32,
        top_k: if lane % 2 == 0 { 10 } else { 0 },
        top_p: if lane % 3 == 0 { 0.95 } else { 1.0 },
        presence_penalty: 0.1 * (lane % 3) as f32,
        frequency_penalty: 0.2 * (lane % 2) as f32,
        seed: 0x0674_0000 + lane as u64,
    }
}

const KINDS: [(&str, fn(usize) -> SamplingParams); 2] = [("greedy", greedy), ("sampled", sampled)];

/// The names `variable` selects among `known`: all of them when it is unset
/// or empty. Panics on a name it does not know, naming the ones it knows.
fn selected(variable: &str, known: &[&'static str]) -> Vec<&'static str> {
    let Ok(value) = std::env::var(variable) else {
        return known.to_vec();
    };
    if value.trim().is_empty() {
        return known.to_vec();
    }
    value
        .split(',')
        .map(str::trim)
        .map(|name| {
            *known
                .iter()
                .find(|&&k| k == name)
                .unwrap_or_else(|| panic!("{variable}: `{name}` is none of {}", known.join(", ")))
        })
        .collect()
}

/// #901: `IGNIS_ROUND_IDENTITY_UNREACHED=skip` leaves out the sessions of
/// each arm whose sessions would repeat others' on a load: where no code the
/// load runs reads a switch it sets, or the switch names what it gives unset
/// on this card ([`narrowing::repeats`]), keeping its capture and every check
/// the capture answers. Unset, every arm's sessions run.
const UNREACHED: &str = "IGNIS_ROUND_IDENTITY_UNREACHED";

/// Whether [`UNREACHED`] is `skip`; any other value fails the run, naming it.
fn skips_unreached() -> bool {
    match std::env::var(UNREACHED) {
        Err(_) => false,
        Ok(value) if value.trim().is_empty() => false,
        Ok(value) if value.trim() == "skip" => true,
        Ok(value) => panic!("{UNREACHED}: `{value}` is not `skip`"),
    }
}

/// Unsets every switch an arm names and [`ROUND_SHAPE`], then sets the load's
/// round shape, if it names one (#687), and `arm`'s own switches.
fn apply(arm: &Arm, round_shape: Option<&str>) {
    for name in ARMS.iter().flat_map(|a| a.switches).map(|&(name, _)| name).chain([ROUND_SHAPE]) {
        // SAFETY (test-only): this binary's one test reads and writes the
        // environment on its own thread, where the leaf reads it too.
        unsafe { std::env::remove_var(name) };
    }
    if let Some(value) = round_shape {
        // SAFETY: as above.
        unsafe { std::env::set_var(ROUND_SHAPE, value) };
    }
    for &(name, value) in arm.switches {
        // SAFETY: as above.
        unsafe { std::env::set_var(name, value) };
    }
}

/// #689: [`ROUND_SHAPE`] set to `named` for the rounds after, or removed.
fn set_round_shape(named: Option<&str>) {
    // SAFETY (test-only): as in `apply`.
    unsafe {
        match named {
            Some(value) => std::env::set_var(ROUND_SHAPE, value),
            None => std::env::remove_var(ROUND_SHAPE),
        }
    }
}

/// What every session reads: one prompt per lane, and the ids the
/// constrained round holds lane 0 to.
struct Script {
    prompts: Vec<Vec<i32>>,
    permitted: Vec<i32>,
    /// #721: a long text's tokens, the prefix of each timed lane under
    /// [`timing_context`]; empty without it.
    long: Vec<i32>,
}

fn script(reader: &Reader) -> Script {
    let frontend = FrontendSet::from_reader(reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let encode = |text: &str| -> Vec<i32> {
        frontend
            .tokenizer()
            .encode(text)
            .unwrap_or_else(|e| panic!("tokenize: {e}"))
            .into_iter()
            .map(|id| i32::try_from(id).expect("token id fits i32"))
            .collect()
    };
    let prompts = PROMPTS
        .iter()
        .map(|prompt| {
            let tokens = encode(&format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
            assert!(tokens.len() as u32 <= PROMPT_TOKENS, "a prompt of {} tokens", tokens.len());
            tokens
        })
        .collect();
    let permitted = (0..10)
        .map(|digit| match encode(&digit.to_string())[..] {
            [id] => id,
            ref ids => panic!("the digit {digit} is {} tokens", ids.len()),
        })
        .collect();
    let long = if timing_context().is_some() { encode(TIMING_TEXT) } else { Vec::new() };
    Script { prompts, permitted, long }
}

/// Axis-major `[3, n]` positions of a prompt whose first four tokens rotate
/// as a 2x2 image at its start would (temporal 0, height and width over the
/// grid) and whose later tokens rotate at their index plus
/// [`IMAGE_ROPE_DELTA`].
fn image_positions(n: usize) -> Vec<i32> {
    let mut axes = vec![0i32; 3 * n];
    for i in 0..n {
        let (t, h, w) = if i < 4 {
            (0, (i / 2) as i32, (i % 2) as i32)
        } else {
            let p = i as i32 + IMAGE_ROPE_DELTA;
            (p, p, p)
        };
        axes[i] = t;
        axes[n + i] = h;
        axes[2 * n + i] = w;
    }
    axes
}

fn prefill(model: &Model, pool: &SeqPool, seq: &mut Seq<'_>, prompt: &[i32], sampling: SamplingParams, image: bool, what: &str) {
    if image {
        let positions = image_positions(prompt.len());
        let span = MultimodalPrefill { positions: &positions, rope_delta: IMAGE_ROPE_DELTA, media: None, previous: None };
        prefill_program_multimodal(model, pool, seq, prompt, 0, 0, None, false, false, sampling, &[], Redirect::NONE, span, None, None)
            .unwrap_or_else(|e| panic!("{what}: multimodal prefill: {e}"));
    } else {
        prefill_program_sampled(model, pool, seq, prompt, 0, sampling, None).unwrap_or_else(|e| panic!("{what}: prefill: {e}"));
    }
}

/// The riding lanes' sequences, in `riding`'s order.
fn riders<'a, 'p>(seqs: &'a mut [Option<Seq<'p>>], riding: &[usize]) -> Vec<&'a mut Seq<'p>> {
    let mut remaining: Vec<Option<&'a mut Seq<'p>>> = seqs.iter_mut().map(Option::as_mut).collect();
    riding.iter().map(|&lane| remaining[lane].take().expect("a live lane, once")).collect()
}

/// #677, #680: on [`COPY_FREE_LOAD`], the decode and verify graphs the
/// arm's capture left, for the reference and the arms that name main's
/// copying rounds. On a card of compute capability 12 with every switch
/// unset, no decode graph copies, the width-1 one is
/// [`COPY_FREE_WIDTH_1_NODES`] nodes, and every verify graph copies only the
/// drafter's [`DRAFTER_COPIES`]; under `IGNIS_DECODE_GRAPH_COPIES=1`, and on
/// any other card, every decode graph copies main's [`MAIN_COPIES`] and every
/// verify graph the drafter's and the [`RESIDUAL_COPIES`]; under `wide`, the
/// same but the width-1 decode graph, the reference's. #681: and for the
/// `gdn-gating-*` arms, which copy as the reference does; on every load each
/// of them reports its switch's home on a card of compute capability 12 and
/// main's chain on any other.
fn copy_free_graphs(model: &Model, pool: &SeqPool, load: &Load, arm: &Arm, label: &str) {
    let named = arm.switches.iter().find(|&&(name, _)| name == "IGNIS_DECODE_GRAPH_COPIES").map(|&(_, value)| value);
    let gating = arm.switches.iter().find(|&&(name, _)| name == "IGNIS_GDN_GATING").map(|&(_, value)| value);
    let (_, (major, _)) = CudaDevice::identity(0).unwrap_or_else(|e| panic!("{label}: device identity: {e}"));
    let stats = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    if let Some(home) = gating {
        let (_, value) = GATING_HOMES.iter().find(|&&(name, _)| name == home).expect("a home the switch names");
        let want = if major == 12 { *value } else { 0 };
        assert_eq!(stats.gdn_gating, want, "{label}: arm `{}`: the GDN gating's home", arm.name);
    }
    if load.name != COPY_FREE_LOAD || !(arm.switches.is_empty() || named.is_some() || gating.is_some()) {
        return;
    }
    let lanes = load.lanes as usize;
    let (nodes, copies) = (&stats.decode_graph_nodes[..lanes], &stats.decode_graph_copy_nodes[..lanes]);
    let (verify_nodes, verify_copies) = (&stats.verify_graph_nodes[..lanes], &stats.verify_graph_copy_nodes[..lanes]);
    println!(
        "round_identity_gpu {label}: arm `{}`: decode graph nodes {nodes:?}, copies {copies:?}; verify graph nodes \
         {verify_nodes:?}, copies {verify_copies:?}; GDN gating home {}",
        arm.name, stats.gdn_gating
    );
    let blackwell = major == 12;
    let width_1_free = blackwell && named != Some("1");
    let wide_free = blackwell && named.is_none();
    assert_eq!(copies[0], if width_1_free { 0 } else { MAIN_COPIES }, "{label}: arm `{}`: width 1's copy nodes", arm.name);
    if blackwell {
        assert_eq!(nodes[0], COPY_FREE_WIDTH_1_NODES + copies[0], "{label}: arm `{}`: width 1's nodes", arm.name);
    }
    let wide = if wide_free { 0 } else { MAIN_COPIES };
    assert!(copies[1..].iter().all(|&c| c == wide), "{label}: arm `{}`: widths 2-{lanes} copy {wide} nodes", arm.name);
    let verify = DRAFTER_COPIES + if wide_free { 0 } else { RESIDUAL_COPIES };
    assert!(verify_copies.iter().all(|&c| c == verify), "{label}: arm `{}`: the verify graphs copy {verify} nodes", arm.name);
}

/// #712: the reference's verify and drafter append graphs, each shape's at
/// each width, printed on every load and held to [`MAIN_GRAPH_NODES`] where it
/// names the load on a card of compute capability 12: a round that takes each
/// lane's layout captures, at a uniform layout, main's graphs.
fn uniform_graph_nodes(model: &Model, pool: &SeqPool, arm: &Arm, label: &str) {
    if arm.name != REFERENCE.name {
        return;
    }
    let (_, (major, _)) = CudaDevice::identity(0).unwrap_or_else(|e| panic!("{label}: device identity: {e}"));
    let stats = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    for shape in stats.shapes() {
        println!(
            "round_identity_gpu {label}: the reference's shape at {} drafts: verify graph nodes {:?}, append graph nodes {:?}",
            shape.window, shape.verify_graph_nodes, shape.drafter_append_graph_nodes
        );
    }
    let Some(main) = MAIN_GRAPH_NODES.iter().find(|nodes| nodes.label == label) else {
        return;
    };
    // #721: main's nodes are its graphs' at the session's context, not at the timing's.
    if major != 12 || timing_context().is_some() {
        return;
    }
    assert_eq!(stats.shapes().len(), main.shapes.len(), "{label}: the round shapes main captures");
    for (shape, want) in stats.shapes().iter().zip(main.shapes) {
        assert_eq!(shape.verify_graph_nodes, want.verify, "{label}: the verify graphs' nodes at {} drafts", shape.window);
        assert_eq!(shape.drafter_append_graph_nodes, want.append, "{label}: the append graphs' nodes at {} drafts", shape.window);
    }
}

/// #713: the mixed graphs the arm's capture made: under
/// `IGNIS_MIXED_ROUNDS=1`, a verify graph and, where the arm's rounds defer,
/// a drafter append graph for each mix the load holds (#714: every mix the
/// plan's rule picks, `ignis_core::lane_lines::mixed_graphs`, on this pool of
/// the load's lanes and no retained slot: all twelve at 8 lanes on either
/// body at 15 drafts, #720), and no other mix's; none anywhere else. What the
/// captured mixes' graphs took, as the device's free memory reads them, prints
/// beside the plan's line, held to nothing: the reading moves with anything
/// else on the card, and an arm's capture after another's may read none,
/// where the driver reuses what the earlier graphs left it (`vram_reload_gpu`
/// holds the line on the process's own counter). #718: each captured mix's
/// graphs have one root and no memset node under the mixed graph's build, and
/// under [`MIXED_GRAPH_BUILD`]`=0` the verify graph has two roots (a branch
/// forked at the capture's start) and one memset node (the vendored argmax's),
/// the append graph one root and none, on these loads' hq-e8-2b KV cache.
fn mixed_graph_nodes(model: &Model, pool: &SeqPool, load: &Load, arm: &Arm, label: &str) {
    let stats = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    let (verify, append) = (stats.mixed_verify_graph_nodes, stats.mixed_append_graph_nodes);
    let asked = arm.switches.contains(&(MIXED_ROUNDS, "1"));
    let built = !arm.switches.contains(&(MIXED_GRAPH_BUILD, "0"));
    let held = mixes_held(load);
    assert_eq!(stats.mixed_graphs_asked, asked && arm.graphs && load.two_shapes(), "{label}: arm `{}`: the mixed graphs asked", arm.name);
    let failed = if arm.name == CAPTURE_FAILURE_ARM { held.iter().position(|&mix| mix == FAILED_MIX) } else { None };
    for (at, &mix) in ignis_core::lane_lines::MIXES.iter().enumerate() {
        let captured = asked && held.contains(&mix) && failed != Some(at);
        let what = format!("{label}: arm `{}`: the {}+{} mixed", arm.name, mix.0, mix.1);
        assert_eq!(verify[at] > 0, captured, "{what} verify graph");
        assert_eq!(append[at] > 0, captured && defers_verify(load, arm), "{what} append graph");
        let verify_form = (stats.mixed_verify_graph_roots[at], stats.mixed_verify_graph_memset_nodes[at]);
        let append_form = (stats.mixed_append_graph_roots[at], stats.mixed_append_graph_memset_nodes[at]);
        let want = if !captured { (0, 0) } else if built { (1, 0) } else { (2, 1) };
        assert_eq!(verify_form, want, "{what} verify graph's roots and memset nodes");
        let want = if append[at] > 0 { (1, 0) } else { (0, 0) };
        assert_eq!(append_form, want, "{what} append graph's roots and memset nodes");
        // A mix with no graph took none; a captured one took what the driver had to add, none where
        // it reused what an earlier capture's graphs left it.
        assert!(captured || stats.mixed_graph_bytes[at] == 0, "{what} graphs' bytes, with no graph");
    }
    let measured: u64 = stats.mixed_graph_bytes.iter().sum();
    if asked && !held.is_empty() {
        let planned = ignis_core::lane_lines::mixed_graphs(Some(load.speculation()), true, load.lanes, 0, load.body());
        println!(
            "round_identity_gpu {label}: arm `{}`: the mixed graphs of {} mixes, verify nodes {verify:?}, append nodes {append:?}, \
             bytes {:?}: {measured} B measured, {} B planned; verify roots {:?}, memset nodes {:?}",
            arm.name,
            held.len(),
            stats.mixed_graph_bytes,
            planned.bytes,
            stats.mixed_verify_graph_roots,
            stats.mixed_verify_graph_memset_nodes
        );
    }
}

/// #714: the mixes whose graphs a capture asking for them makes on the load
/// and the test's pool (its lanes, no retained slot): the plan's rule
/// (`ignis_core::lane_lines::mixed_graphs`), on either body (#720): none at
/// the trellis body's 16 GB load's 2 lanes.
fn mixes_held(load: &Load) -> Vec<(u32, u32)> {
    ignis_core::lane_lines::mixed_graphs(Some(load.speculation()), true, load.lanes, 0, load.body()).mixes
}

/// #712: a digest of a session's tokens, every lane's in order (FNV-1a over
/// each token and each lane's end), printed for the reference so that two
/// builds' logs say whether they commit the same text.
fn digest(sessions: &[Committed]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for token in sessions.iter().flatten().flat_map(|lane| lane.iter().copied().chain([i32::MIN])) {
        for byte in token.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// #688: the route the arm's extended rounds attend on. On a load of two
/// shapes, ignis's own route in chunks wherever the load's rounds take
/// ignis's route ([`Model::hq_decode_attention`]), unless the arm's capture
/// read [`EXTENDED_ATTENTION`]`=vendored`, and the vendored chunked route
/// otherwise; an arm with no graph runs before the load's first capture, as
/// the switch unset decides. Nothing on a load of one shape. So the arm on
/// the vendored chunks, whose tokens equal the reference's, ran on them, and
/// the reference and the `eager` arm on ignis's. #778: on ignis's route, both
/// chunks in one pass, unless the arm's capture read
/// [`EXTENDED_ONE_PASS`]`=0` and ran them one at a time; so the arms on the
/// chunk loop, whose tokens equal the reference's, ran on it, and every other
/// arm on ignis's route in one pass.
fn extended_attention(model: &Model, load: &Load, arm: &Arm, label: &str) {
    let vendored = arm.graphs && arm.switches.contains(&(EXTENDED_ATTENTION, "vendored"));
    let ours = model.hq_decode_attention() == HqDecodeAttention::Ours && !vendored;
    let want = load.two_shapes().then_some(if ours { HqDecodeAttention::Ours } else { HqDecodeAttention::Vendored });
    let got = model.extended_attention();
    assert_eq!(got, want, "{label}: arm `{}`: the route of the extended round's attention", arm.name);
    let chunk_loop = arm.graphs && arm.switches.contains(&(EXTENDED_ONE_PASS, "0"));
    let one_pass = model.extended_one_pass();
    assert_eq!(
        one_pass,
        (got == Some(HqDecodeAttention::Ours)).then_some(!chunk_loop),
        "{label}: arm `{}`: whether ignis's route runs the extended round's chunks in one pass",
        arm.name
    );
    if let Some(route) = got {
        let how = match one_pass {
            Some(true) => ", both in one pass",
            Some(false) => ", one at a time",
            None => "",
        };
        println!("round_identity_gpu {label}: arm `{}`: the extended round attends on the {} chunks{how}", arm.name, route.as_str());
    }
}

/// #686 (spec #684): the round shapes a load builds, and the program's stats
/// report each apart. Its base shape, at the load's window and lanes (#687:
/// at [`BASE_WINDOW`] on a load of two shapes): its graphs are the load's
/// verify and drafter append graphs, and its VRAM the load's verify round and
/// drafter round lines. #687: on a DFlash2 load past [`BASE_WINDOW`] drafts,
/// its extended shape too, at the load's window and up to [`EXTENDED_LANES`]
/// lanes, which holds the base shape's buffers and none of its own; its
/// verify graphs are captured at its every width whenever the base shape's
/// are, and its append graphs where the base shape's are.
fn round_shape_stats(model: &Model, pool: &SeqPool, load: &Load, label: &str) {
    let stats = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    let shapes = stats.shapes();
    assert_eq!(shapes.len(), if load.two_shapes() { 2 } else { 1 }, "{label}: the round shapes");
    let base = &shapes[0];
    let base_window = if load.two_shapes() { BASE_WINDOW } else { load.window };
    assert_eq!((base.window, base.lanes), (base_window, load.lanes), "{label}: the base shape's window and lanes");
    assert_eq!(
        (base.verify_graph_ready_mask, base.drafter_append_graph_ready_mask, base.verify_folds_in_flight),
        (stats.verify_graph_ready_mask, stats.drafter_append_graph_ready_mask, stats.verify_folds_in_flight),
        "{label}: the base shape's graphs and folds"
    );
    assert_eq!(
        (base.verify_graph_nodes, base.verify_graph_copy_nodes),
        (stats.verify_graph_nodes, stats.verify_graph_copy_nodes),
        "{label}: the base shape's graph nodes"
    );
    let reserved = model.stats().reserved;
    assert_eq!(base.vram_bytes, reserved.verify_round_bytes + reserved.drafter_round_bytes, "{label}: the base shape's VRAM");
    // #695: neither shape's widest round carries more than [`ROUND_COLUMNS`].
    for shape in shapes {
        assert!(shape.lanes * (shape.window + 1) <= ROUND_COLUMNS, "{label}: {} lanes of {} columns", shape.lanes, shape.window + 1);
    }
    if let [_, extended] = shapes {
        let lanes = load.lanes.min(EXTENDED_LANES as u32);
        assert_eq!(
            (extended.window, extended.lanes, extended.vram_bytes),
            (load.window, lanes, 0),
            "{label}: the extended shape's window, lanes and own VRAM"
        );
        let every = (1u32 << lanes) - 1;
        let captured = base.verify_graph_ready_mask != 0;
        assert_eq!(extended.verify_graph_ready_mask, if captured { every } else { 0 }, "{label}: the extended shape's verify graphs");
        let appends = base.drafter_append_graph_ready_mask != 0;
        assert_eq!(extended.drafter_append_graph_ready_mask, if appends { every } else { 0 }, "{label}: the extended shape's append graphs");
        assert!(
            extended.verify_graph_nodes[..lanes as usize].iter().all(|&nodes| (nodes > 0) == captured),
            "{label}: the extended shape's graph nodes {:?}",
            extended.verify_graph_nodes
        );
    }
}

fn expect_replay(model: &Model, pool: &SeqPool, graphs: bool, what: &str) {
    let stats = program_stats(model, pool).unwrap_or_else(|e| panic!("{what}: stats: {e}"));
    assert_eq!(stats.graph_launches, u64::from(graphs), "{what}: graph replay");
}

/// A kind of round the session rides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Round {
    Plain,
    Verify,
    /// A plain round, lane 0 held to [`Script::permitted`]: eager on every
    /// arm, as a constrained round always is.
    Constrained,
    /// A verify round whose every run of two or more the host cuts one
    /// token short.
    Cut,
    /// A teacher-forced verify round, each lane forced to a run of
    /// [`Script::permitted`]: eager where a lane samples under the sampled
    /// draft, from the graphs otherwise (the fixed draft forces greedy lanes).
    Forced,
}

/// `count` rounds of one kind over the riding lanes; a cut round counts the
/// runs it cut into `cuts`.
#[allow(clippy::too_many_arguments)]
fn ride(
    model: &Model,
    pool: &SeqPool,
    load: &Load,
    script: &Script,
    seqs: &mut [Option<Seq<'_>>],
    riding: &[usize],
    sampling: fn(usize) -> SamplingParams,
    graphs: bool,
    (round, count): (Round, u32),
    committed: &mut Committed,
    cuts: &mut u32,
    mirror: &mut [shape_policy::Lane],
    named: Option<&str>,
    label: &str,
) {
    let width = riding.len();
    let spec = load.speculation();
    let rule = spec.shape_rule();
    for at in 0..count {
        let what = format!("{label}: width {width} {round:?} round {at}");
        let mut refs = riders(seqs, riding);
        // #689, #690: the drafts each lane's round shape carries, from what
        // its lanes ask, their recent rounds and the shape the switch names.
        let riders_mirror: Vec<&shape_policy::Lane> = riding.iter().map(|&lane| &mirror[lane]).collect();
        let policy_extends = shape_policy::extends(spec.shape_policy(), spec.shape_estimate(), load.body(), &riders_mirror);
        match round {
            Round::Verify | Round::Cut => {
                let lanes: Vec<VerifyLane<'_>> =
                    riding.iter().map(|&lane| VerifyLane { sampling: sampling(lane), ..VerifyLane::greedy(&[]) }).collect();
                // #689: what the target accepted of a cut lane's run, before the cut.
                let mut accepted_before_cut = vec![0u32; width];
                let runs = if round == Round::Cut {
                    let mut cut = |lane: usize, run: &[i32]| -> usize {
                        accepted_before_cut[lane] = run.len() as u32 - 1;
                        if run.len() < 2 {
                            return 1;
                        }
                        *cuts += 1;
                        run.len() - 1
                    };
                    decode_program_verify_cut(model, pool, &mut refs, &lanes, load.window, &vec![true; width], &mut cut)
                } else {
                    decode_program_verify_runs(model, pool, &mut refs, &lanes, load.window)
                }
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                expect_replay(model, pool, graphs, &what);
                // #687: every lane drafts its round shape's whole window.
                let drafts = round_drafts(load, width, named, policy_extends);
                for (index, (&lane, run)) in riding.iter().zip(runs).enumerate() {
                    assert_eq!(run.extent, drafts, "{what}: lane {lane} drafts its round shape's whole window");
                    assert_eq!(run.extended, load.two_shapes() && drafts == load.window, "{what}: lane {lane}'s round shape");
                    let accepted = if round == Round::Cut { accepted_before_cut[index] } else { run.tokens.len() as u32 - 1 };
                    mirror[lane].after(rule, run.extended, run.extent, accepted);
                    committed[lane].extend(run.tokens);
                    committed[lane].push(-1);
                }
            }
            Round::Plain => {
                let params: Vec<SamplingParams> = riding.iter().map(|&lane| sampling(lane)).collect();
                let drawn = decode_program_batch_sampled(model, pool, &mut refs, &params).unwrap_or_else(|e| panic!("{what}: {e}"));
                expect_replay(model, pool, graphs, &what);
                for (&lane, token) in riding.iter().zip(drawn) {
                    committed[lane].push(token);
                }
            }
            Round::Forced => {
                let sampled_draft = load.draft_rule == DraftRule::Sampled;
                let lanes: Vec<VerifyLane<'_>> = riding
                    .iter()
                    .map(|&lane| VerifyLane {
                        sampling: if sampled_draft { sampling(lane) } else { SamplingParams::greedy() },
                        ..VerifyLane::greedy(&[])
                    })
                    .collect();
                let recordings: Vec<Vec<i32>> = riding
                    .iter()
                    .map(|&lane| (0..=load.window as usize).map(|at| script.permitted[(lane + at) % script.permitted.len()]).collect())
                    .collect();
                let forced: Vec<&[i32]> = recordings.iter().map(Vec::as_slice).collect();
                let runs = decode_program_verify_forced(model, pool, &mut refs, &lanes, load.window, &forced)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let on_device = lanes.iter().any(|lane| lane.sampling.temperature > 0.0);
                expect_replay(model, pool, graphs && !on_device, &what);
                // #689: a teacher-forced round takes its shape as a live one does.
                let drafts = round_drafts(load, width, named, policy_extends);
                for (&lane, run) in riding.iter().zip(runs) {
                    assert_eq!(run.extent, drafts, "{what}: lane {lane} drafts its round shape's whole window");
                    assert_eq!(run.extended, load.two_shapes() && drafts == load.window, "{what}: lane {lane}'s round shape");
                    mirror[lane].after(rule, run.extended, run.extent, run.tokens.len() as u32 - 1);
                    committed[lane].extend(run.tokens);
                    committed[lane].push(-1);
                }
            }
            Round::Constrained => {
                let lanes: Vec<PermittedLane<'_>> = riding
                    .iter()
                    .map(|&lane| PermittedLane { sampling: sampling(lane), permitted: if lane == 0 { &script.permitted } else { &[] } })
                    .collect();
                let (drawn, _) =
                    decode_program_batch_permitted(model, pool, &mut refs, &lanes).unwrap_or_else(|e| panic!("{what}: {e}"));
                expect_replay(model, pool, false, &what);
                for (&lane, token) in riding.iter().zip(drawn) {
                    committed[lane].push(token);
                }
            }
        }
    }
}

/// #713: one round of `riding` at the mix `extended` names (lane
/// `riding[i]` extended where `extended[i]`), live or teacher-forced as
/// `round` says: each lane drafts its own shape's whole window and reports
/// its shape, and the round replays the mix's graph where the arm captured it
/// (`mixed`), a teacher-forced round of sampling lanes eagerly whatever it
/// captured, as every such round runs. #714: every lane at one shape is that
/// uniform round, which replays its graph wherever the arm captured graphs
/// (`graphs`).
#[allow(clippy::too_many_arguments)]
fn ride_mixed(
    model: &Model,
    pool: &SeqPool,
    load: &Load,
    script: &Script,
    seqs: &mut [Option<Seq<'_>>],
    riding: &[usize],
    sampling: fn(usize) -> SamplingParams,
    (graphs, mixed): (bool, bool),
    (round, extended): (Round, &[bool]),
    committed: &mut Committed,
    mirror: &mut [shape_policy::Lane],
    label: &str,
) {
    let what = format!("{label}: lanes {riding:?} at the mix {extended:?}, a {round:?} round");
    let rule = load.speculation().shape_rule();
    let mut refs = riders(seqs, riding);
    let (runs, on_device) = match round {
        Round::Verify => {
            let lanes: Vec<VerifyLane<'_>> =
                riding.iter().map(|&lane| VerifyLane { sampling: sampling(lane), ..VerifyLane::greedy(&[]) }).collect();
            (decode_program_verify_mixed(model, pool, &mut refs, &lanes, load.window, extended), false)
        }
        Round::Forced => {
            let lanes: Vec<VerifyLane<'_>> =
                riding.iter().map(|&lane| VerifyLane { sampling: sampling(lane), ..VerifyLane::greedy(&[]) }).collect();
            let recordings: Vec<Vec<i32>> = riding
                .iter()
                .map(|&lane| (0..=load.window as usize).map(|at| script.permitted[(lane + at) % script.permitted.len()]).collect())
                .collect();
            let forced: Vec<&[i32]> = recordings.iter().map(Vec::as_slice).collect();
            let forcing = TeacherForcing { shape_window: None, drafts: None, lane_shapes: Some(extended) };
            let on_device = lanes.iter().any(|lane| lane.sampling.temperature > 0.0);
            (decode_program_verify_forced_with(model, pool, &mut refs, &lanes, load.window, &forced, forcing), on_device)
        }
        _ => unreachable!("a mixed round is a verify round, live or teacher-forced"),
    };
    let runs = runs.unwrap_or_else(|e| panic!("{what}: {e}"));
    let uniform = extended.iter().all(|&at| at == extended[0]);
    expect_replay(model, pool, if uniform { graphs } else { mixed } && !on_device, &what);
    for ((&lane, run), &at_extended) in riding.iter().zip(runs).zip(extended) {
        let drafts = if at_extended { load.window } else { BASE_WINDOW };
        assert_eq!((run.extent, run.extended), (drafts, at_extended), "{what}: lane {lane} drafts its own shape's whole window");
        mirror[lane].after(rule, run.extended, run.extent, run.tokens.len() as u32 - 1);
        committed[lane].extend(run.tokens);
        committed[lane].push(-1);
    }
}

/// #716: a repair's mask permitting every token of the vocabulary, or every
/// one but `excluded`.
fn every_token_but(excluded: Option<i32>) -> PermittedMask {
    let vocab = ModelConfig::qwen38_27b().vocab as usize;
    let mut words = vec![u64::MAX; vocab.div_ceil(64)];
    if vocab % 64 != 0 {
        words[vocab / 64] = (1u64 << (vocab % 64)) - 1;
    }
    if let Some(excluded) = excluded {
        words[excluded as usize / 64] &= !(1u64 << (excluded as usize % 64));
    }
    PermittedMask::from_words(vocab as u32, words).unwrap_or_else(|e| panic!("mask: {e}"))
}

/// #716: one live round of `riding` at the mix `extended` names whose runs the
/// host cuts on the lanes `held` marks, as a grammar's check-first cut does,
/// one token short where a run is two or more (counted into `cuts`), the
/// round replaying the mix's graph where the arm captured it (`mixed`): the
/// host is handed exactly the held lanes, each by its caller's index whatever
/// its row in the round, each its own run from its own anchor at its own
/// shape's window, and each held lane commits the prefix the host kept. Then
/// each held lane's pending token, the draft the cut ended at, is repaired
/// from the scores the round kept for it: with greedy lanes a repair that
/// permits every token draws it again, the argmax of the held lane's own
/// column in its group, which a column at another lane's or another shape's
/// stride would not be; then a repair that permits every token but it draws
/// another, which the lane's next round consumes.
#[allow(clippy::too_many_arguments)]
fn ride_held(
    model: &Model,
    pool: &SeqPool,
    load: &Load,
    seqs: &mut [Option<Seq<'_>>],
    riding: &[usize],
    sampling: fn(usize) -> SamplingParams,
    mixed: bool,
    (extended, held): (&[bool], &[bool]),
    committed: &mut Committed,
    cuts: &mut u32,
    mirror: &mut [shape_policy::Lane],
    label: &str,
) {
    let what = format!("{label}: lanes {riding:?} at the mix {extended:?}, a round the host cuts on {held:?}");
    let rule = load.speculation().shape_rule();
    let anchors: Vec<Option<i32>> = riding.iter().map(|&lane| seqs[lane].as_ref().and_then(|seq| seq.pending_token())).collect();
    let lanes: Vec<VerifyLane<'_>> =
        riding.iter().map(|&lane| VerifyLane { sampling: sampling(lane), ..VerifyLane::greedy(&[]) }).collect();
    let mut seen: Vec<Option<Vec<i32>>> = vec![None; riding.len()];
    let mut kept = vec![0usize; riding.len()];
    let runs = {
        let mut refs = riders(seqs, riding);
        let mut cut = |index: usize, run: &[i32]| -> usize {
            assert!(seen[index].is_none(), "lane {index}'s run handed to the host twice");
            seen[index] = Some(run.to_vec());
            kept[index] = if run.len() < 2 { 1 } else { run.len() - 1 };
            *cuts += u32::from(run.len() >= 2);
            kept[index]
        };
        decode_program_verify_mixed_cut(model, pool, &mut refs, &lanes, load.window, extended, held, &mut cut)
    }
    .unwrap_or_else(|e| panic!("{what}: {e}"));
    expect_replay(model, pool, mixed, &what);
    println!(
        "round_identity_gpu {what}: runs of {:?} tokens, the host handed {:?}",
        runs.iter().map(|run| run.tokens.len()).collect::<Vec<_>>(),
        seen.iter().map(|run| run.as_ref().map(Vec::len)).collect::<Vec<_>>()
    );
    for (index, ((&lane, run), &at_extended)) in riding.iter().zip(runs).zip(extended).enumerate() {
        let drafts = if at_extended { load.window } else { BASE_WINDOW };
        assert_eq!((run.extent, run.extended), (drafts, at_extended), "{what}: lane {lane} drafts its own shape's whole window");
        let accepted = match &seen[index] {
            Some(handed) => {
                assert!(held[index], "{what}: the host was handed lane {lane}'s run, which it does not hold");
                assert!(handed.len() as u32 <= drafts + 1, "{what}: held lane {lane}'s run of {} past its window of {drafts}", handed.len());
                assert_eq!(Some(handed[0]), anchors[index], "{what}: the run the host was handed for lane {lane} starts at its anchor");
                assert_eq!(run.tokens, handed[..kept[index]], "{what}: held lane {lane} commits the prefix of its run the host kept");
                handed.len() as u32 - 1
            }
            None => {
                assert!(!held[index], "{what}: the host was not handed held lane {lane}'s run");
                run.tokens.len() as u32 - 1
            }
        };
        mirror[lane].after(rule, run.extended, run.extent, accepted);
        committed[lane].extend(run.tokens);
        committed[lane].push(-1);
    }
    for (&lane, _) in riding.iter().zip(held).filter(|&(_, &at)| at) {
        let seq = seqs[lane].as_mut().expect("a riding lane");
        let pending = seq.pending_token().unwrap_or_else(|| panic!("{what}: held lane {lane} has a pending token"));
        if sampling(lane).temperature <= 0.0 {
            let again = repair_program(model, pool, seq, sampling(lane), &every_token_but(None))
                .unwrap_or_else(|e| panic!("{what}: held lane {lane}'s repair permitting every token: {e}"));
            assert_eq!(again, pending, "{what}: held lane {lane}'s kept scores are not its own column's: their argmax is not its pending token");
        }
        let repaired = repair_program(model, pool, seq, sampling(lane), &every_token_but(Some(pending)))
            .unwrap_or_else(|e| panic!("{what}: held lane {lane}'s repair: {e}"));
        assert_ne!(repaired, pending, "{what}: held lane {lane}'s repair drew the token its mask leaves out");
        assert_eq!(seq.pending_token(), Some(repaired), "{what}: held lane {lane}'s repaired token waits as its pending token");
        committed[lane].push(repaired);
    }
}

/// #713: each lane's tokens before the session's [`MIXED_RIDES`] (#714: and
/// [`MIX_RIDES`]): the session of a build before mixed rounds. #714: each
/// lane's stream up to the [`MIXED_MARK`] the session wrote where they begin.
fn before_mixed_rides(sessions: &[Committed]) -> Vec<Committed> {
    sessions
        .iter()
        .map(|session| {
            session
                .iter()
                .map(|lane| lane.iter().copied().take_while(|&token| token != MIXED_MARK).collect())
                .collect()
        })
        .collect()
}

/// #713: the two lanes that ride [`MIXED_RIDES`], of those the release left.
fn mixed_riders(load: &Load) -> Vec<usize> {
    (0..load.lanes as usize).step_by(2).take(2).collect()
}

/// #713 (opt-in): two lanes ride `rounds` greedy verify rounds at the uniform
/// extended shape, then as many at the mix of one extended lane beside one
/// base lane, then as many at the uniform base shape, a fresh pair prefilled
/// whenever a lane nears its context, so that the leaf's round timing, on in
/// the arm that runs this, prints a block of each kind on stderr (`verify
/// extended`, `verify mixed`, `verify`: 256 periods a block, each round's
/// period to the next round's launch): the two lanes' periods on the GPU
/// clock, read off the log. Beside them, each lane's tokens a round, and where
/// the first pair's text of each lane at the mix first leaves its text at its
/// own shape's uniform round (a greedy lane commits the target's text at
/// either shape, but for a near tie the two rounds' widths rank apart).
/// #718: then, after a capture again under the arm's switches, which starts
/// the timing's blocks afresh, as many rounds at each mix of [`TIMED_MIXES`]
/// on as many fresh lanes, so that each prints `verify mixed` blocks of its
/// own; each ride prints a digest of its first lanes' text, so that two arms'
/// rides say whether they commit one text. Nothing is compared.
fn time_mixed_rounds(model: &Model, pool: &SeqPool, load: &Load, script: &Script, rounds: u32, label: &str) {
    let mut texts: Vec<Committed> = Vec::new();
    let rides = [&[true, true][..], &[true, false], &[false, false]].into_iter().chain(TIMED_MIXES);
    for (at, extended) in rides.enumerate() {
        if at >= 3 {
            capture_decode_graphs(model, pool).unwrap_or_else(|e| panic!("{label}: timing capture: {e}"));
        }
        texts.push(ride_timed(model, pool, load, script, rounds, extended, label));
    }
    // Each lane's text at each pair of the two-lane rounds.
    let names = ["uniform extended", "mixed", "uniform base"];
    for lane in 0..2 {
        for (a, b) in [(1, 0), (1, 2), (0, 2)] {
            let (one, other) = (&texts[a][lane], &texts[b][lane]);
            let same = one.iter().zip(other).take_while(|(x, y)| x == y).count();
            println!(
                "round_identity_gpu {label}: lane {lane}'s text at the {} round and at the {} round: the first {same} tokens alike ({} and {} committed)",
                names[a],
                names[b],
                one.len(),
                other.len()
            );
        }
    }
}

/// #713, #718: `rounds` greedy verify rounds of as many fresh lanes as
/// `extended` names, each lane extended where it says, a fresh set prefilled
/// whenever a lane nears its context; prints each lane's tokens a round and a
/// digest of the first set's text, which it returns.
fn ride_timed(model: &Model, pool: &SeqPool, load: &Load, script: &Script, rounds: u32, extended: &[bool], label: &str) -> Committed {
    let width = extended.len();
    let lanes = vec![VerifyLane::greedy(&[]); width];
    let mut ridden = 0;
    let mut tokens = vec![0u64; width];
    let mut first: Option<Committed> = None;
    while ridden < rounds {
        // #721: under `IGNIS_ROUND_IDENTITY_TIMING_CONTEXT`, each lane's prompt
        // behind a long text, to that many tokens, and as many more to ride.
        let (prompts, context) = match timing_context() {
            Some(tokens) => {
                let prompts: Vec<Vec<i32>> = (0..width)
                    .map(|lane| {
                        let own = &script.prompts[lane];
                        let before = (tokens as usize).checked_sub(own.len()).filter(|&n| n <= script.long.len());
                        let before = before.unwrap_or_else(|| panic!("{label}: a timing context of {tokens} tokens past the text's {}", script.long.len()));
                        script.long[..before].iter().chain(own).copied().collect()
                    })
                    .collect();
                (prompts, tokens + TIMING_RIDE_TOKENS)
            }
            None => (script.prompts[..width].to_vec(), load.context()),
        };
        let mut riders: Vec<Seq<'_>> = (0..width)
            .map(|lane| {
                let mut seq = pool.alloc(context).unwrap_or_else(|e| panic!("{label}: timing alloc: {e}"));
                prefill(model, pool, &mut seq, &prompts[lane], greedy(lane), false, label);
                seq
            })
            .collect();
        let mut text: Committed = vec![Vec::new(); width];
        let mut used = prompts.iter().map(Vec::len).max().unwrap_or(0) as u32;
        while ridden < rounds && used + 2 * (load.window + 1) <= context {
            let mut refs: Vec<&mut Seq<'_>> = riders.iter_mut().collect();
            let runs = decode_program_verify_mixed(model, pool, &mut refs, &lanes, load.window, extended)
                .unwrap_or_else(|e| panic!("{label}: timing at {extended:?}: {e}"));
            used += runs.iter().map(|run| run.tokens.len() as u32).max().unwrap_or(0);
            for (lane, run) in runs.iter().enumerate() {
                tokens[lane] += run.tokens.len() as u64;
                text[lane].extend(&run.tokens);
            }
            ridden += 1;
        }
        first.get_or_insert(text);
    }
    let per_round: Vec<String> = tokens.iter().map(|&lane| format!("{:.2}", lane as f64 / f64::from(ridden.max(1)))).collect();
    let first = first.unwrap_or_default();
    println!(
        "round_identity_gpu {label}: {ridden} timed rounds of {width} lanes at {extended:?}, {} tokens a round, \
         digest {:016x} of the first lanes' text",
        per_round.join(" and "),
        digest(std::slice::from_ref(&first))
    );
    first
}

/// #720 (opt-in, `IGNIS_ROUND_IDENTITY_TIMING_TABLE=1` beside
/// `IGNIS_ROUND_IDENTITY_TIMING_ROUNDS`, in place of [`time_mixed_rounds`]'s
/// rides): every cell of the cost table, each against measured base rounds of
/// the same columns. At each lane count of 1 to the load's lanes, after a
/// capture again, which starts the round timing's blocks afresh, `rounds`
/// rounds at the base shape, then, each after a capture again, as many at each
/// count of extended lanes the round's 64 columns hold at that lane count (its
/// last lanes extended; all of them the uniform extended round), so that each
/// cell prints `verify`, `verify extended` or `verify mixed` blocks of its own
/// after its line here: an entry is its cell's period over the base round's at
/// its lane count, and a mix of `w` extended lanes stands beside the base round
/// of `w` lanes more, its columns. Nothing is compared.
/// #721: `reverse` rides the same cells in the reverse order, the widest
/// lane count first and each row from its most extended lanes to its base
/// round, so that legs alternating the two orders mirror what drifts over a
/// leg.
fn time_cost_table(model: &Model, pool: &SeqPool, load: &Load, script: &Script, rounds: u32, reverse: bool, label: &str) {
    // #721: `IGNIS_ROUND_IDENTITY_TIMING_CELLS=uniform`, the base and uniform extended rounds alone at 1 to
    // [`EXTENDED_LANES`] lanes.
    let uniform = std::env::var("IGNIS_ROUND_IDENTITY_TIMING_CELLS").is_ok_and(|value| value == "uniform");
    let mut cells: Vec<(u32, u32)> = (1..=load.lanes)
        .flat_map(|width| (0..=ignis_core::PeriodTable::row_entries(width)).map(move |extended| (width, extended)))
        .filter(|&(width, extended)| !uniform || (width <= EXTENDED_LANES as u32 && (extended == 0 || extended == width)))
        .collect();
    if reverse {
        cells.reverse();
    }
    for (width, extended) in cells {
        let shapes: Vec<bool> = (0..width).map(|lane| lane >= width - extended).collect();
        capture_decode_graphs(model, pool).unwrap_or_else(|e| panic!("{label}: timing capture: {e}"));
        println!("round_identity_gpu {label}: the cost table's cell of {width} lanes, {extended} of them extended");
        ride_timed(model, pool, load, script, rounds, &shapes, label);
    }
}

/// #714: on a load of [`MIXED_LOADS`], the test seam fails [`FAILED_MIX`]'s
/// capture and the arm captures the mixed graphs: that mix has neither graph,
/// its bit is the capture's failed mask and every other mix the load holds
/// is captured ([`mixed_graph_nodes`]). Three lanes prefilled afresh ride a
/// teacher-forced round at the uniform base shape whose drafts are its
/// recording, so that each takes its whole 7 and asks the extended shape with
/// no extended round behind it; then the failed mix, live: every lane runs at
/// the uniform round shape the shape rule and `aggregate` give them (the
/// mirror's, the extended one, which a base round would not be; with
/// `IGNIS_ROUND_SHAPE` read by no mix), from that shape's graph, never
/// eagerly, and the program counts one round under
/// [`MixedFallback::CaptureFailed`]; then another mix of the same lanes runs
/// as that mix from its graph, and counts none. The arms compared: 1, or 0 on
/// any other load.
fn capture_failure(model: &Model, pool: &SeqPool, load: &Load, script: &Script, arm: &Arm, label: &str) -> usize {
    if !load.mixes() {
        println!("round_identity_gpu {label}: arm `{}`: no mixed round on this load", arm.name);
        return 0;
    }
    apply(arm, load.round_shape);
    fail_mixed_capture(model, FAILED_MIX.0, FAILED_MIX.1).unwrap_or_else(|e| panic!("{label}: the seam: {e}"));
    capture_decode_graphs(model, pool).unwrap_or_else(|e| panic!("{label}: {}: capture: {e}", arm.name));
    let stats = || program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    let failed = ignis_core::lane_lines::MIXES.iter().position(|&mix| mix == FAILED_MIX).expect("a mix");
    assert_eq!(stats().mixed_graph_failed_mask, 1 << failed, "{label}: {}: the failed mix", arm.name);
    mixed_graph_nodes(model, pool, load, arm, label);
    let spec = load.speculation();
    let rule = spec.shape_rule();
    let riding = [0usize, 1, 2];
    let mut seqs: Vec<Option<Seq<'_>>> = riding
        .iter()
        .map(|&lane| {
            let mut seq = pool.alloc(load.context()).unwrap_or_else(|e| panic!("{label}: alloc lane {lane}: {e}"));
            prefill(model, pool, &mut seq, &script.prompts[lane], greedy(lane), load.vision && lane == 0, &format!("{label}: lane {lane}"));
            Some(seq)
        })
        .collect();
    let mut mirror = vec![shape_policy::Lane::default(); riding.len()];
    let lanes: Vec<VerifyLane<'_>> = riding.iter().map(|_| VerifyLane::greedy(&[])).collect();
    let recordings: Vec<Vec<i32>> = riding
        .iter()
        .map(|&lane| (0..=load.window as usize).map(|at| script.permitted[(lane + at) % script.permitted.len()]).collect())
        .collect();
    let forced: Vec<&[i32]> = recordings.iter().map(Vec::as_slice).collect();
    let drafts: Vec<&[i32]> = recordings.iter().map(|recording| &recording[..load.window as usize]).collect();
    let forcing = TeacherForcing { shape_window: None, drafts: Some(&drafts), lane_shapes: Some(&[false, false, false]) };
    let mut refs = riders(&mut seqs, &riding);
    let runs = decode_program_verify_forced_with(model, pool, &mut refs, &lanes, load.window, &forced, forcing)
        .unwrap_or_else(|e| panic!("{label}: a full base round: {e}"));
    for (lane, run) in riding.iter().zip(runs) {
        assert_eq!((run.extent, run.extended, run.tokens.len() as u32 - 1), (BASE_WINDOW, false, BASE_WINDOW), "{label}: lane {lane}'s full base round");
        mirror[*lane].after(rule, run.extended, run.extent, run.tokens.len() as u32 - 1);
    }
    let counted = || stats().mixed_fallback_rounds;
    let before = counted();
    let mirrors: Vec<&shape_policy::Lane> = mirror.iter().collect();
    let want = shape_policy::extends(ShapePolicy::Aggregate, spec.shape_estimate(), load.body(), &mirrors);
    assert!(want, "{label}: lanes that took a full base round ask the extended shape with no extended round behind them");
    let mut refs = riders(&mut seqs, &riding);
    let runs = decode_program_verify_mixed(model, pool, &mut refs, &lanes, load.window, &[true, false, true])
        .unwrap_or_else(|e| panic!("{label}: the failed mix: {e}"));
    expect_replay(model, pool, true, &format!("{label}: the failed mix's round"));
    let drafts = if want { load.window } else { BASE_WINDOW };
    for (lane, run) in riding.iter().zip(&runs) {
        assert_eq!((run.extent, run.extended), (drafts, want), "{label}: lane {lane} at the failed mix runs aggregate's uniform shape");
        mirror[*lane].after(rule, run.extended, run.extent, run.tokens.len() as u32 - 1);
    }
    let after = counted();
    assert_eq!(after[MixedFallback::CaptureFailed as usize], before[MixedFallback::CaptureFailed as usize] + 1, "{label}: the fallback counted");
    assert_eq!(after[MixedFallback::NotCaptured as usize], before[MixedFallback::NotCaptured as usize], "{label}: no other reason");
    let mut refs = riders(&mut seqs, &riding);
    let runs = decode_program_verify_mixed(model, pool, &mut refs, &lanes, load.window, &[true, false, false])
        .unwrap_or_else(|e| panic!("{label}: a captured mix: {e}"));
    expect_replay(model, pool, true, &format!("{label}: a captured mix's round"));
    for ((lane, run), extended) in riding.iter().zip(&runs).zip([true, false, false]) {
        assert_eq!(run.extended, extended, "{label}: lane {lane} at a captured mix keeps its own shape");
    }
    assert_eq!(counted(), after, "{label}: a captured mix counts no fallback");
    println!(
        "round_identity_gpu {label}: arm `{}`: the {}+{} mix failed to capture and its round ran at the uniform {} shape, counted; the 1+2 mix ran from its graph",
        arm.name,
        FAILED_MIX.0,
        FAILED_MIX.1,
        if want { "extended" } else { "base" }
    );
    apply(&REFERENCE, None);
    1
}

/// The session (see the module's note) on `pool`, under the arm's graphs or
/// eagerly. #713: `mixed`, whether the arm captured the mixed rounds' graphs.
#[allow(clippy::too_many_arguments)]
fn session(
    model: &Model,
    pool: &SeqPool,
    load: &Load,
    script: &Script,
    sampling: fn(usize) -> SamplingParams,
    graphs: bool,
    mixed: bool,
    label: &str,
) -> Committed {
    let lanes = load.lanes as usize;
    let mut seqs: Vec<Option<Seq<'_>>> = Vec::with_capacity(lanes);
    let mut committed: Committed = vec![Vec::new(); lanes];
    let mut cuts = 0;
    // #689, #690: each lane's ask and recent rounds, as the spec's rule moves
    // them; a lane with no history asks nothing.
    let mut mirror = vec![shape_policy::Lane::default(); lanes];
    let mut rides = |seqs: &mut [Option<Seq<'_>>], riding: &[usize], rounds: (Round, u32), named: Option<&str>, mirror: &mut [shape_policy::Lane]| {
        ride(model, pool, load, script, seqs, riding, sampling, graphs, rounds, &mut committed, &mut cuts, mirror, named, label);
    };
    for width in 1..=lanes {
        let lane = width - 1;
        let mut seq = pool.alloc(load.context()).unwrap_or_else(|e| panic!("{label}: alloc lane {lane}: {e}"));
        prefill(model, pool, &mut seq, &script.prompts[lane], sampling(lane), load.vision && lane == 0, &format!("{label}: lane {lane}"));
        seqs.push(Some(seq));
        let riding: Vec<usize> = (0..width).collect();
        rides(&mut seqs, &riding, (Round::Plain, PLAIN_ROUNDS), load.round_shape, &mut mirror);
        rides(&mut seqs, &riding, (Round::Verify, VERIFY_ROUNDS / 2), load.round_shape, &mut mirror);
        rides(&mut seqs, &riding, (Round::Constrained, CONSTRAINED_ROUNDS), load.round_shape, &mut mirror);
        rides(&mut seqs, &riding, (Round::Cut, CUT_ROUNDS), load.round_shape, &mut mirror);
        rides(&mut seqs, &riding, (Round::Forced, FORCED_ROUNDS), load.round_shape, &mut mirror);
        rides(&mut seqs, &riding, (Round::Verify, VERIFY_ROUNDS - VERIFY_ROUNDS / 2), load.round_shape, &mut mirror);
        if load.follows_the_rule() && width <= EXTENDED_LANES {
            // #689: the same lanes from the base shape to the extended one and
            // back, one round at each shape the switch names, then the rule's.
            for kind in CROSSING_KINDS {
                for named in CROSSING {
                    set_round_shape(named);
                    rides(&mut seqs, &riding, (kind, 1), named, &mut mirror);
                }
            }
        }
    }
    if lanes > 1 {
        for seq in seqs.iter_mut().skip(1).step_by(2) {
            *seq = None;
        }
        let riding: Vec<usize> = (0..lanes).step_by(2).collect();
        rides(&mut seqs, &riding, (Round::Verify, VERIFY_ROUNDS), load.round_shape, &mut mirror);
        // GitHub #676: each lane's state through a snapshot taken right after
        // that verify round, and back: #689, #690, its ask kept, its recent
        // rounds emptied.
        for &lane in &riding {
            let seq = seqs[lane].as_mut().expect("a riding lane");
            let blob = seq.snapshot().unwrap_or_else(|e| panic!("{label}: snapshot lane {lane}: {e}"));
            seq.restore(&blob).unwrap_or_else(|e| panic!("{label}: restore lane {lane}: {e}"));
            let asks = mirror[lane].asks;
            mirror[lane].restored(asks);
        }
        rides(&mut seqs, &riding, (Round::Plain, PLAIN_ROUNDS), load.round_shape, &mut mirror);
    }
    // #713: two of the lanes left, at forced mixes.
    if load.mixes() {
        for lane in committed.iter_mut() {
            lane.push(MIXED_MARK);
        }
        let riding = mixed_riders(load);
        for ride in MIXED_RIDES {
            ride_mixed(model, pool, load, script, &mut seqs, &riding, sampling, (graphs, graphs && mixed), ride, &mut committed, &mut mirror, label);
        }
        // #714: every mix, on lanes prefilled afresh.
        for seq in seqs.iter_mut() {
            *seq = None;
        }
        for (lane, seq) in seqs.iter_mut().enumerate() {
            let mut fresh = pool.alloc(load.context()).unwrap_or_else(|e| panic!("{label}: alloc lane {lane} again: {e}"));
            prefill(model, pool, &mut fresh, &script.prompts[lane], sampling(lane), load.vision && lane == 0, &format!("{label}: lane {lane} again"));
            *seq = Some(fresh);
            mirror[lane] = shape_policy::Lane::default();
        }
        for (at, &(round, riding, extended)) in MIX_RIDES.iter().enumerate() {
            ride_mixed(model, pool, load, script, &mut seqs, riding, sampling, (graphs, graphs && mixed), (round, extended), &mut committed, &mut mirror, label);
            if at == MIX_SNAPSHOT_AFTER {
                // A snapshot right after a mixed round, its fold in flight where the arm defers, and back.
                for &lane in riding {
                    let seq = seqs[lane].as_mut().expect("a riding lane");
                    let blob = seq.snapshot().unwrap_or_else(|e| panic!("{label}: snapshot lane {lane} after a mixed round: {e}"));
                    seq.restore(&blob).unwrap_or_else(|e| panic!("{label}: restore lane {lane} after a mixed round: {e}"));
                    let asks = mirror[lane].asks;
                    mirror[lane].restored(asks);
                }
            }
        }
        // #716: lanes held to a grammar in mixed rounds, on the same lanes; no round falls back.
        let fallbacks = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}")).mixed_fallback_rounds;
        let mut held_cuts = 0;
        for (riding, extended, held) in HELD_RIDES {
            ride_held(model, pool, load, &mut seqs, riding, sampling, graphs && mixed, (extended, held), &mut committed, &mut held_cuts, &mut mirror, label);
        }
        assert!(held_cuts > 0, "{label}: no held lane's run of two or more was cut in a mixed round");
        cuts += held_cuts;
        let (riding, extended) = HELD_STAMP_RIDE;
        ride_mixed(model, pool, load, script, &mut seqs, riding, sampling, (graphs, graphs && mixed), (Round::Verify, extended), &mut committed, &mut mirror, label);
        let (last, _, last_held) = HELD_RIDES[HELD_RIDES.len() - 1];
        let stale = last.iter().zip(last_held).find(|&(lane, &at)| at && !riding.contains(lane)).map(|(&lane, _)| lane).expect("a held lane that sat out");
        let seq = seqs[stale].as_mut().expect("a held lane");
        let pending = seq.pending_token();
        let refused = repair_program(model, pool, seq, sampling(stale), &every_token_but(pending));
        assert!(
            refused.as_ref().is_err_and(|e| e.contains("written over")),
            "{label}: lane {stale}'s repair after a mixed round it sat out read the scores that round wrote over: {refused:?}"
        );
        assert_eq!(seq.pending_token(), pending, "{label}: a refused repair leaves lane {stale}'s pending token");
        let (riding, extended) = HELD_FORCED_RIDE;
        ride_mixed(model, pool, load, script, &mut seqs, riding, sampling, (graphs, graphs && mixed), (Round::Forced, extended), &mut committed, &mut mirror, label);
        let after = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}")).mixed_fallback_rounds;
        assert_eq!(after, fallbacks, "{label}: a mixed round with a lane held to a grammar fell back to a uniform one");
    }
    assert!(cuts > 0, "{label}: no verify run of two or more was cut, so no cut took a count back");
    committed
}

/// GitHub #676: whether the arm's verify rounds return with their fold in
/// flight: a DFlash2 load's do once its graphs are captured, unless the arm
/// sets `IGNIS_DEFER_VERIFY=0`; an MTP load's never, nor the `eager` arm's,
/// which run before the load's first capture.
fn defers_verify(load: &Load, arm: &Arm) -> bool {
    load.backend == SpeculativeBackend::Dflash2 && arm.graphs && !arm.switches.contains(&("IGNIS_DEFER_VERIFY", "0"))
}

/// The arm's sessions, greedy then sampled, its switches set and, for an arm
/// that replays graphs, the graphs captured under them.
fn run(model: &Model, pool: &SeqPool, load: &Load, script: &Script, arm: &Arm, label: &str) -> Vec<Committed> {
    capture_arm(model, pool, load, script, arm, label);
    sessions_of(model, pool, load, script, arm, label)
}

/// The arm's switches set and, for an arm that replays graphs, the graphs
/// captured under them, with every check the capture answers: what an arm
/// whose sessions `IGNIS_ROUND_IDENTITY_UNREACHED=skip` leaves out still
/// runs (#901).
fn capture_arm(model: &Model, pool: &SeqPool, load: &Load, script: &Script, arm: &Arm, label: &str) {
    apply(arm, load.round_shape);
    let stats = || program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    if arm.graphs {
        let capture = capture_decode_graphs(model, pool).unwrap_or_else(|e| panic!("{label}: {}: capture: {e}", arm.name));
        let every = (1u32 << load.lanes) - 1;
        let verify = stats().verify_graph_ready_mask;
        assert_eq!((capture.ready_mask, verify), (every, every), "{label}: {}: every width's decode and verify graph", arm.name);
        let append = stats().drafter_append_graph_ready_mask;
        let want = if defers_verify(load, arm) { every } else { 0 };
        assert_eq!(append, want, "{label}: {}: the drafter's append graphs", arm.name);
        copy_free_graphs(model, pool, load, arm, label);
        uniform_graph_nodes(model, pool, arm, label);
        mixed_graph_nodes(model, pool, load, arm, label);
        // #713: the mixed rounds' period beside the uniform extended round's, where asked.
        let timed = arm.switches.contains(&("IGNIS_ROUND_TIMING", "1")) && arm.switches.contains(&(MIXED_ROUNDS, "1"));
        let rounds = std::env::var("IGNIS_ROUND_IDENTITY_TIMING_ROUNDS").ok().and_then(|value| value.parse::<u32>().ok());
        if let (true, true, Some(rounds)) = (timed, load.mixes(), rounds) {
            // #720: or every cell of the cost table, where asked (#721: in either order).
            match std::env::var("IGNIS_ROUND_IDENTITY_TIMING_TABLE").as_deref() {
                Ok("1") => time_cost_table(model, pool, load, script, rounds, false, label),
                Ok("reverse") => time_cost_table(model, pool, load, script, rounds, true, label),
                _ => time_mixed_rounds(model, pool, load, script, rounds, label),
            }
        }
    }
    round_shape_stats(model, pool, load, &format!("{label}: {}", arm.name));
    extended_attention(model, load, arm, label);
}

/// The arm's sessions, greedy then sampled, on what [`capture_arm`] left.
fn sessions_of(model: &Model, pool: &SeqPool, load: &Load, script: &Script, arm: &Arm, label: &str) -> Vec<Committed> {
    let stats = || program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}"));
    // #687: the folds left in flight by a round of either shape, and the
    // rounds at the extended shape, with those of them that ran eagerly.
    let folds_in_flight = || stats().shapes().iter().map(|shape| shape.verify_folds_in_flight).sum::<u64>();
    let extended_rounds = || stats().shapes().get(1).map(|shape| (shape.verify_rounds, shape.eager_verify_rounds));
    let folds = folds_in_flight();
    let extended_before = extended_rounds();
    let sessions = KINDS
        .iter()
        .map(|&(kind, sampling)| {
            let mixed = arm.switches.contains(&(MIXED_ROUNDS, "1"));
            session(model, pool, load, script, sampling, arm.graphs, mixed, &format!("{label} {} {kind}", arm.name))
        })
        .collect();
    // Where the arm defers, every verify round but a cut or a forced one
    // leaves its fold in flight: the rest cut nothing, draft the whole window
    // and take no penalty count back. A cut round does too when its lanes are
    // greedy; a forced round never does.
    let left = folds_in_flight() - folds;
    let uncut = KINDS.len() as u64 * u64::from((load.lanes + u32::from(load.lanes > 1)) * VERIFY_ROUNDS);
    if defers_verify(load, arm) {
        assert!(left >= uncut, "{label}: {}: {left} verify rounds left their fold in flight, not the {uncut} uncut ones", arm.name);
    } else {
        assert_eq!(left, 0, "{label}: {}: verify rounds left their fold in flight", arm.name);
    }
    println!("round_identity_gpu {label}: arm `{}`: {left} verify rounds returned with their fold in flight", arm.name);
    // #687: a load under `extended` ran extended rounds, and an arm with no
    // graph ran every one of them eagerly; one under the base shape ran none.
    // #689: so did a load under the rule, whose crossings name `extended`.
    if let (Some((rounds_before, eager_before)), Some((rounds_after, eager_after))) = (extended_before, extended_rounds()) {
        let (rounds, eager) = (rounds_after - rounds_before, eager_after - eager_before);
        if load.round_shape == Some("base") {
            assert_eq!(rounds, 0, "{label}: {}: verify rounds ran at the extended shape", arm.name);
        } else {
            assert!(rounds > 0, "{label}: {}: no verify round ran at the extended shape", arm.name);
        }
        if !arm.graphs {
            assert_eq!(eager, rounds, "{label}: {}: an extended round replayed a graph", arm.name);
        }
        println!("round_identity_gpu {label}: arm `{}`: {rounds} verify rounds at the extended shape, {eager} of them eager", arm.name);
    }
    apply(&REFERENCE, None);
    sessions
}

/// The first lane, and the first token of it, where `got` leaves `want`.
fn first_difference(want: &Committed, got: &Committed) -> Option<(usize, usize)> {
    want.iter().zip(got).enumerate().find_map(|(lane, (w, g))| {
        (w != g).then(|| (lane, w.iter().zip(g).position(|(a, b)| a != b).unwrap_or(w.len().min(g.len()))))
    })
}

/// One load under one exception setting, handed to `body` with its label: one
/// materialize, one model load, one pool, released before returning. What
/// `body` returns, or `None` where the profile allows a skip.
fn with_load<T>(
    device: &mut CudaDevice,
    reader: &Reader,
    load: &Load,
    exceptions: ExceptionWeights,
    body: impl FnOnce(&Model, &SeqPool, &str) -> T,
) -> Option<T> {
    let label = format!("{} {exceptions}", load.name);
    // #710: the load's seconds and its checks', on one line after the release.
    let started = std::time::Instant::now();
    let spec = load.speculation();
    let (plan, handles) = bind_model_scope_27b_with(reader, model_scope(Some(spec), load.vision(), exceptions))
        .unwrap_or_else(|e| panic!("{label}: bind: {e}"));
    let mut artifact = match materialize(reader, &plan, device, None) {
        Ok(artifact) => artifact,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("{label}: materialize: {e}")) {
                return None;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let converted = artifact.stats().fp8_device_bytes;
    assert_eq!(converted > 0, exceptions.is_fp8(), "{label}: {converted} bytes of exception tensors held in FP8");
    // #721: under `IGNIS_ROUND_IDENTITY_TIMING_CONTEXT` the model loads at the
    // served gate's context and the pool holds every lane at the timing's.
    let (model_context, lane_tokens) = match timing_context() {
        Some(tokens) => (TIMING_MAX_CONTEXT, load.context().max(tokens + TIMING_RIDE_TOKENS)),
        None => (load.context(), load.context()),
    };
    let returned = {
        let model = load_qwen38_27b_with_decode_lanes(
            reader,
            &artifact,
            &handles,
            CHUNK,
            model_context,
            KvFormat::HqE8_2b,
            Some(spec),
            load.vision(),
            RopeScaling::NONE,
            PrefillAttention::default(),
            PrefillLinear::default(),
            load.lanes,
        )
        .unwrap_or_else(|e| panic!("{label}: model load: {e}"));
        let pool = SeqPool::create_with_speculation(
            &ModelConfig::qwen38_27b(),
            &SeqPoolBudget {
                kv_format: KvFormat::HqE8_2b,
                kv_page_group_count: lane_tokens.div_ceil(64) * load.lanes,
                max_context_tokens: model_context,
                slot_count: load.lanes,
                retained_slot_count: 0,
                retained_host_slot_count: 0,
            },
            Some(load.backend),
        )
        .unwrap_or_else(|e| panic!("{label}: pool: {e}"));
        let loaded = started.elapsed().as_secs_f64();
        let returned = body(&model, &pool, &label);
        (loaded, returned)
    };
    let (loaded, returned) = returned;
    artifact.release_arena(device).unwrap_or_else(|e| panic!("{label}: release: {e}"));
    println!(
        "round_identity_gpu {label}: load {loaded:.1} s, checks and release {:.1} s ({} lanes, {} drafts, context {model_context})",
        started.elapsed().as_secs_f64() - loaded,
        load.lanes,
        load.window
    );
    Some(returned)
}

/// Every selected arm against the reference on one load under one exception
/// setting. The arms compared, or `None` where the profile allows a skip.
/// #901: under `skip_unreached`, an arm whose sessions would repeat the
/// reference's or another held arm's on the load ([`narrowing::repeats`])
/// has its capture and every check it answers, and no session.
#[allow(clippy::too_many_arguments)]
fn hold(
    device: &mut CudaDevice,
    reader: &Reader,
    load: &Load,
    exceptions: ExceptionWeights,
    arms: &[&Arm],
    script: &Script,
    skip_unreached: bool,
) -> Option<usize> {
    with_load(device, reader, load, exceptions, |model, pool, label| {
        // An eager arm runs before the load's first capture.
        let eager: Vec<(&Arm, Vec<Committed>)> =
            arms.iter().filter(|arm| !arm.graphs).map(|&arm| (arm, run(model, pool, load, script, arm, label))).collect();
        let reference = run(model, pool, load, script, &REFERENCE, label);
        // #901: the GDN gating's home the reference's capture took, the switch unset, on this card.
        let unset_home = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}")).gdn_gating;
        assert_ne!(reference[0], reference[1], "{label}: the sampled lanes commit the greedy lanes' tokens: their settings never reached the sampler");
        println!("round_identity_gpu {label}: the reference's tokens, greedy and sampled lanes: digest {:016x}", digest(&reference));
        if load.mixes() {
            println!(
                "round_identity_gpu {label}: the reference's tokens before its mixed rounds: digest {:016x}",
                digest(&before_mixed_rides(&reference))
            );
        }
        let mut compared = 0;
        let mut hold_arm = |arm: &Arm, sessions: Vec<Committed>| {
            for (((kind, _), want), got) in KINDS.iter().zip(&reference).zip(&sessions) {
                if let Some((lane, at)) = first_difference(want, got) {
                    let from = at.saturating_sub(4);
                    panic!(
                        "{label}: arm `{}`, {kind} lanes: lane {lane} leaves the reference at token {at}: \
                         reference {:?}, arm {:?}",
                        arm.name,
                        &want[lane][from..want[lane].len().min(at + 8)],
                        &got[lane][from..got[lane].len().min(at + 8)]
                    );
                }
            }
            let tokens: usize = sessions.iter().flatten().flatten().filter(|&&t| t >= 0).count();
            println!(
                "round_identity_gpu {label}: arm `{}` commits the reference's {tokens} tokens, widths 1..={}, \
                 verify rounds at {}, greedy and sampled lanes",
                arm.name, load.lanes, load.window
            );
            compared += 1;
        };
        for (arm, sessions) in eager {
            hold_arm(arm, sessions);
        }
        // #901: what the load runs, as the arms' switches go, and the arms
        // whose sessions run, which another arm's may repeat.
        let reach = narrowing::Reach {
            dflash2: load.backend == SpeculativeBackend::Dflash2,
            fp8: exceptions.is_fp8(),
            two_shapes: load.two_shapes(),
            mixes: load.mixes() || !mixes_held(load).is_empty(),
        };
        let held: Vec<(&'static str, &[(&str, &str)])> =
            arms.iter().filter(|arm| arm.graphs && arm.name != CAPTURE_FAILURE_ARM).map(|arm| (arm.name, arm.switches)).collect();
        // #714: held to its own expectation, not to the reference's tokens.
        let (mut failures, mut left_out) = (0, 0);
        for &arm in arms.iter().filter(|arm| arm.graphs) {
            if arm.name == CAPTURE_FAILURE_ARM {
                failures += capture_failure(model, pool, load, script, arm, label);
                continue;
            }
            capture_arm(model, pool, load, script, arm, label);
            if skip_unreached {
                // A GDN gating switch whose home, as the arm's capture took it, is the reference's.
                let home = program_stats(model, pool).unwrap_or_else(|e| panic!("{label}: stats: {e}")).gdn_gating;
                let at_unset: Vec<(&str, &str)> =
                    arm.switches.iter().copied().filter(|&(name, _)| name == "IGNIS_GDN_GATING" && home == unset_home).collect();
                if let Some(why) = narrowing::repeats(arm.switches, reach, &at_unset, &held) {
                    println!("round_identity_gpu {label}: arm `{}`: its capture checked, its sessions left out ({UNREACHED}=skip): {why}", arm.name);
                    apply(&REFERENCE, None);
                    left_out += 1;
                    continue;
                }
            }
            let sessions = sessions_of(model, pool, load, script, arm, label);
            hold_arm(arm, sessions);
        }
        if skip_unreached {
            println!("round_identity_gpu {label}: {compared} arms held to the reference, {left_out} arms' sessions left out ({UNREACHED}=skip)");
        }
        compared + failures
    })
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn every_arm_commits_the_reference_rounds_tokens_at_every_width_and_the_draft_window() {
    let loads = selected("IGNIS_ROUND_IDENTITY_LOADS", &LOADS.iter().map(|load| load.name).collect::<Vec<_>>());
    let arm_names = selected("IGNIS_ROUND_IDENTITY_ARMS", &ARMS.iter().map(|arm| arm.name).collect::<Vec<_>>());
    let weights = selected("IGNIS_ROUND_IDENTITY_WEIGHTS", &ExceptionWeights::NAMES);
    let skip_unreached = skips_unreached();
    let arms: Vec<&Arm> = ARMS.iter().filter(|arm| arm_names.contains(&arm.name)).collect();
    let mut device = match CudaDevice::create(0) {
        Ok(device) => device,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let (mut compared, mut skipped) = (0, false);
    for load in LOADS.iter().filter(|load| loads.contains(&load.name)) {
        let path = &machine_path(load.artifact);
        if !path.exists() && gpu_profile::skip_or_fail(&format!("{}: artifact absent: {}", load.name, path.display())) {
            skipped = true;
            continue;
        }
        let reader = Reader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let script = script(&reader);
        if !load.exceptions && weights.contains(&ExceptionWeights::Fp8.as_str()) {
            println!("round_identity_gpu {}: no BF16 exception tensor, so fp8 is its bf16 load: run once, as bf16", load.name);
        }
        // #901: the weights filter narrows a load's settings, never the loads.
        let settings = narrowing::exception_settings(load.exceptions, &weights);
        assert!(!settings.is_empty(), "{}: IGNIS_ROUND_IDENTITY_WEIGHTS leaves the load out", load.name);
        for exceptions in settings {
            match hold(&mut device, &reader, load, exceptions, &arms, &script, skip_unreached) {
                Some(arms_held) => compared += arms_held,
                None => skipped = true,
            }
        }
    }
    assert!(compared > 0 || skipped, "no arm was held to the reference: check the IGNIS_ROUND_IDENTITY_* filters");
}

/// #687: a 15-draft load's rounds at the base shape commit what a load at
/// [`BASE_WINDOW`] drafts commits, token for token, at every width, with
/// greedy lanes and with sampled ones, under each exception setting the body
/// has: each load of [`TWO_SHAPE_LOADS`] the `IGNIS_ROUND_IDENTITY_LOADS`
/// filter selects, under [`ROUND_SHAPE`]`=base`, against a load at
/// [`BASE_WINDOW`] of the same body and lanes that reserves its context (the
/// context is the envelope the round's attention splits by, so a load at
/// another context is another summation order, not another round). Then, on
/// the 15-draft load, a verify round under a value the switch does not know
/// is refused, naming it: the proof that a round reads it, which every
/// two-shape load's `extended` rests on. #695: the trellis body's loads at 2
/// lanes, where the extended shape sizes the buffers the base round reads,
/// and at 8; it holds no BF16 exception tensor, so it runs once, as `bf16`.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_fifteen_draft_loads_base_rounds_commit_a_seven_draft_loads_tokens() {
    let loads = selected("IGNIS_ROUND_IDENTITY_LOADS", &LOADS.iter().map(|load| load.name).collect::<Vec<_>>());
    let wides: Vec<&Load> = TWO_SHAPE_LOADS
        .iter()
        .map(|&name| LOADS.iter().find(|load| load.name == name).expect("a two-shape load in LOADS"))
        .filter(|load| loads.contains(&load.name))
        .collect();
    if wides.is_empty() {
        println!("round_identity_gpu: the IGNIS_ROUND_IDENTITY_LOADS filter leaves out every one of {TWO_SHAPE_LOADS:?}");
        return;
    }
    let weights = selected("IGNIS_ROUND_IDENTITY_WEIGHTS", &ExceptionWeights::NAMES);
    let mut device = match CudaDevice::create(0) {
        Ok(device) => device,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let (mut compared, mut skipped) = (0, false);
    for wide in wides {
        assert!(wide.two_shapes() && wide.window == 15, "{}: a load of two shapes at 15 drafts", wide.name);
        let base = Load { round_shape: Some("base"), ..*wide };
        let name: &'static str = Box::leak(format!("{}-w7-at-the-w15-context", wide.name).into_boxed_str());
        let seven = Load { name, window: BASE_WINDOW, sized_for: Some(wide.window), round_shape: None, ..*wide };
        assert_eq!(seven.context(), base.context(), "{}: both loads reserve one context", wide.name);
        let path = &machine_path(base.artifact);
        if !path.exists() && gpu_profile::skip_or_fail(&format!("{}: artifact absent: {}", base.name, path.display())) {
            skipped = true;
            continue;
        }
        let reader = Reader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let script = script(&reader);
        if !base.exceptions && weights.contains(&ExceptionWeights::Fp8.as_str()) {
            println!("round_identity_gpu {}: no BF16 exception tensor, so fp8 is its bf16 load: run once, as bf16", base.name);
        }
        // #901: the weights filter narrows a load's settings, never the loads.
        let settings = narrowing::exception_settings(base.exceptions, &weights);
        assert!(!settings.is_empty(), "{}: IGNIS_ROUND_IDENTITY_WEIGHTS leaves the load out", base.name);
        for exceptions in settings {
            // The load at seven drafts first, released before the 15-draft one.
            let Some(want) = with_load(&mut device, &reader, &seven, exceptions, |model, pool, label| {
                run(model, pool, &seven, &script, &REFERENCE, label)
            }) else {
                skipped = true;
                continue;
            };
            let Some(got) = with_load(&mut device, &reader, &base, exceptions, |model, pool, label| {
                let sessions = run(model, pool, &base, &script, &REFERENCE, label);
                apply(&REFERENCE, Some("no-such-value"));
                let mut seq = pool.alloc(base.context()).unwrap_or_else(|e| panic!("{label}: alloc: {e}"));
                prefill(model, pool, &mut seq, &script.prompts[0], greedy(0), false, label);
                let mut refs = vec![&mut seq];
                let lanes = [VerifyLane::greedy(&[])];
                let Err(refused) = decode_program_verify_runs(model, pool, &mut refs, &lanes, base.window) else {
                    panic!("{label}: a verify round under {ROUND_SHAPE}=no-such-value was not refused");
                };
                assert!(refused.contains(ROUND_SHAPE), "{label}: the round's refusal names the variable: {refused}");
                apply(&REFERENCE, None);
                sessions
            }) else {
                skipped = true;
                continue;
            };
            for (((kind, _), want), got) in KINDS.iter().zip(&want).zip(&got) {
                if let Some((lane, at)) = first_difference(want, got) {
                    let from = at.saturating_sub(4);
                    panic!(
                        "{} {exceptions}: at the base shape, {kind} lanes: lane {lane} leaves the load at {BASE_WINDOW} \
                         drafts at token {at}: that load {:?}, the base shape {:?}",
                        base.name,
                        &want[lane][from..want[lane].len().min(at + 8)],
                        &got[lane][from..got[lane].len().min(at + 8)]
                    );
                }
            }
            let tokens: usize = got.iter().flatten().flatten().filter(|&&t| t >= 0).count();
            println!(
                "round_identity_gpu {} {exceptions}: the base shape commits the {tokens} tokens of the load at \
                 {BASE_WINDOW} drafts, widths 1..={}, greedy and sampled lanes",
                base.name, base.lanes
            );
            compared += 1;
        }
    }
    assert!(compared > 0 || skipped, "no exception setting was compared: check IGNIS_ROUND_IDENTITY_WEIGHTS");
}

/// #693: the arm that gives the FP8 exception products their 128-token tile
/// back at 9 to 16 tokens, and the load the prefill test below holds it to the
/// reference on.
const TILE128_ARM: &str = "fp8-w8a8-tile128";
const TILE128_PREFILL_LOAD: &str = "nvfp4-dflash2";

/// #693: a prefill whose last chunk is 9 to 16 tokens -- a prompt of one
/// [`CHUNK`] and that many more -- writes the same bytes on the FP8 exception
/// products' 16-token tile (the reference, every switch unset) as on
/// [`TILE128_ARM`]'s 128-token one: the span's last logits bit for bit, then
/// [`PLAIN_ROUNDS`] greedy plain rounds' tokens, which read the keys, values
/// and GDN state the chunk wrote. Eager, on `fp8` exception weights only
/// (`bf16` runs no W8A8 product). The first test's session never takes the
/// 16-token tile at a prefill: its prompts fit one chunk of more than 16
/// tokens. It runs where the `IGNIS_ROUND_IDENTITY_*` filters select its load,
/// its arm and `fp8`.
#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_prefill_whose_last_chunk_is_9_to_16_tokens_writes_the_same_bytes_on_both_fp8_tiles() {
    let load = LOADS.iter().find(|load| load.name == TILE128_PREFILL_LOAD).expect("the prefill test's load is in LOADS");
    let arm = ARMS.iter().find(|arm| arm.name == TILE128_ARM).expect("the 128-token tile's arm is in ARMS");
    let loads = selected("IGNIS_ROUND_IDENTITY_LOADS", &LOADS.iter().map(|load| load.name).collect::<Vec<_>>());
    let arms = selected("IGNIS_ROUND_IDENTITY_ARMS", &ARMS.iter().map(|arm| arm.name).collect::<Vec<_>>());
    let weights = selected("IGNIS_ROUND_IDENTITY_WEIGHTS", &ExceptionWeights::NAMES);
    if !(loads.contains(&load.name) && arms.contains(&arm.name) && weights.contains(&ExceptionWeights::Fp8.as_str())) {
        println!("round_identity_gpu: the IGNIS_ROUND_IDENTITY_* filters leave out {}, `{}` or fp8", load.name, arm.name);
        return;
    }
    let mut device = match CudaDevice::create(0) {
        Ok(device) => device,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let path = &machine_path(load.artifact);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("{}: artifact absent: {}", load.name, path.display())) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let script = script(&reader);
    let lengths: Vec<usize> = script.prompts.iter().map(Vec::len).collect();
    println!("round_identity_gpu {}: the session's prompts are {lengths:?} tokens", load.name);
    // One long prompt: the session's prompts end to end.
    let long: Vec<i32> = script.prompts.concat();
    let tails = 9..=16u32;
    assert!(long.len() as u32 >= CHUNK + tails.end(), "the prompts end to end are {} tokens", long.len());
    let vocab = ModelConfig::qwen38_27b().vocab as usize;
    // `None` is a skip the profile allows (`with_load`).
    let _ = with_load(&mut device, &reader, load, ExceptionWeights::Fp8, |model, pool, label| {
        let spans = |arm: &Arm| -> Vec<(Vec<u32>, Vec<i32>)> {
            apply(arm, None);
            let written = tails
                .clone()
                .map(|tail| {
                    let what = format!("{label}: arm `{}`, a last chunk of {tail} tokens", arm.name);
                    let prompt = &long[..(CHUNK + tail) as usize];
                    let mut seq = pool.alloc(load.context()).unwrap_or_else(|e| panic!("{what}: alloc: {e}"));
                    let mut logits = vec![0f32; vocab];
                    prefill_program_sampled(model, pool, &mut seq, prompt, 0, SamplingParams::greedy(), Some(&mut logits))
                        .unwrap_or_else(|e| panic!("{what}: prefill: {e}"));
                    let mut tokens = Vec::new();
                    for _ in 0..PLAIN_ROUNDS {
                        let mut refs = vec![&mut seq];
                        let drawn = decode_program_batch_sampled(model, pool, &mut refs, &[SamplingParams::greedy()])
                            .unwrap_or_else(|e| panic!("{what}: plain round: {e}"));
                        expect_replay(model, pool, false, &what);
                        tokens.extend(drawn);
                    }
                    (logits.iter().map(|v| v.to_bits()).collect(), tokens)
                })
                .collect();
            apply(&REFERENCE, None);
            written
        };
        let want = spans(&REFERENCE);
        let got = spans(arm);
        for ((tail, (want_logits, want_tokens)), (got_logits, got_tokens)) in tails.clone().zip(&want).zip(&got) {
            let moved = want_logits.iter().zip(got_logits).filter(|(a, b)| a != b).count();
            assert_eq!(moved, 0, "{label}: a last chunk of {tail} tokens: {moved} of {vocab} logits differ between the tiles");
            assert_eq!(want_tokens, got_tokens, "{label}: a last chunk of {tail} tokens: the plain rounds' tokens");
        }
        println!(
            "round_identity_gpu {label}: arm `{}`: prefills of {CHUNK} + 9..=16 tokens write the reference's logits bit \
             for bit and its {PLAIN_ROUNDS} plain rounds' tokens",
            arm.name
        );
    });
}
