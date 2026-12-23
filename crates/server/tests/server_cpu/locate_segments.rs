//! The `locate` evidence's segments and their keys (spec 18 phase A, GitHub
//! #274): the pure host functions `attention_head_locate_gpu.rs` measures
//! with, held to tables here.
//!
//! The last test renders a real prompt with the served artifact's own
//! template and tokenizer and checks that every line owns its own tokens.
//! It is machine-local and CPU-only: it skips when the artifact is absent
//! (`docs/agents/testing.md`).

use std::path::PathBuf;

use ignis_artifact::machine_path;

use ignis_server::decide::OrderedValue;

use crate::locate;

use locate::{
    Region, SPAN_KIND, Scaffold, Segment, SharePrefix, Unit, chunks, evidence, key_bytes, key_span, map_segments, owners,
    regions, segment_keys, share_prefix_named, shared_prefix_len, span_user_text, user_text, variants_named,
};

fn state(json: &str) -> OrderedValue {
    serde_json::from_str(json).expect("a JSON state")
}

/// Each segment's text as the system message carries it, and whether it owns keys.
fn spelled(json: &str) -> (Unit, Vec<(String, bool)>) {
    let evidence = evidence(&state(json)).expect("segmentable");
    let segments = evidence
        .segments
        .iter()
        .map(|segment| (evidence.system[segment.bytes.clone()].to_owned(), segment.owns))
        .collect();
    (evidence.unit, segments)
}

#[test]
fn a_strings_segments_are_its_lines_as_written() {
    let cases: &[(&str, &[(&str, bool)])] = &[
        (r#""a\nb""#, &[("a", true), ("b", true)]),
        // Empty and all-whitespace lines keep their index and own nothing.
        (r#""a\n\n  \nb""#, &[("a", true), ("", false), ("  ", false), ("b", true)]),
        // Split on `\n` exactly: a `\r` stays part of its line.
        (r#""a\r\nb""#, &[("a\\r", true), ("b", true)]),
        // Two identical lines are two segments.
        (r#""x\nx""#, &[("x", true), ("x", true)]),
        (r#""é\n日本""#, &[("é", true), ("日本", true)]),
        // A line's range is its escaped text.
        (r#""say \"hi\"\ttab""#, &[("say \\\"hi\\\"\\ttab", true)]),
        (r#""one line""#, &[("one line", true)]),
        (r#""trailing\n""#, &[("trailing", true), ("", false)]),
    ];
    for (json, expected) in cases {
        let (unit, segments) = spelled(json);
        assert_eq!(unit, Unit::Line, "{json}");
        let expected: Vec<(String, bool)> = expected.iter().map(|&(t, o)| (t.to_owned(), o)).collect();
        assert_eq!(segments, expected, "{json}");
    }
}

#[test]
fn an_arrays_segments_are_its_elements_without_separators() {
    let cases: &[(&str, &[(&str, bool)])] = &[
        (r#"["a", " ", "b"]"#, &[("a", true), (" ", false), ("b", true)]),
        (r#"[{"k":1},{"k":"two","z":null}]"#, &[(r#"{"k":1}"#, true), (r#"{"k":"two","z":null}"#, true)]),
        (r#"[1, [2, 3], true]"#, &[("1", true), ("[2,3]", true), ("true", true)]),
        // An object's own key order is kept, as the endpoint keeps it.
        (r#"[{"z":1,"a":2}]"#, &[(r#"{"z":1,"a":2}"#, true)]),
    ];
    for (json, expected) in cases {
        let (unit, segments) = spelled(json);
        assert_eq!(unit, Unit::Item, "{json}");
        let expected: Vec<(String, bool)> = expected.iter().map(|&(t, o)| (t.to_owned(), o)).collect();
        assert_eq!(segments, expected, "{json}");
    }
}

#[test]
fn the_evidence_is_the_bytes_the_endpoint_writes() {
    // `1.50` is written `1.5`: whatever the endpoint writes, the evidence is.
    let evidence = evidence(&state(r#"[{"b":1.50,"a":"x"}, "y"]"#)).expect("segmentable");
    assert_eq!(evidence.system, r#"{"evidence":[{"b":1.5,"a":"x"},"y"]}"#);
    let evidence = locate::evidence(&state(r#""l0\nl1""#)).expect("segmentable");
    assert_eq!(evidence.system, r#"{"evidence":"l0\nl1"}"#);
}

#[test]
fn only_a_string_or_a_non_empty_array_is_segmented() {
    for json in [r#"{"log": "a\nb"}"#, "[]", "17", "null", "true"] {
        assert!(evidence(&state(json)).is_err(), "{json} must not segment");
    }
}

fn segments(ranges: &[(usize, usize, bool)]) -> Vec<Segment> {
    ranges.iter().map(|&(a, b, owns)| Segment { bytes: a..b, owns }).collect()
}

#[test]
fn a_token_belongs_to_the_segment_holding_most_of_its_bytes() {
    // Segments at 0..3 and 5..8, a keyless one at 10..12, then 14..16.
    let layout = segments(&[(0, 3, true), (5, 8, true), (10, 12, false), (14, 16, true)]);
    let cases: &[((usize, usize), Option<u32>)] = &[
        ((0, 3), Some(0)),
        // Separator bytes belong to no segment.
        ((3, 5), None),
        // One byte each side: the tie goes to the earlier segment.
        ((2, 6), Some(0)),
        // `\nERROR` counts for the line it begins ...
        ((3, 8), Some(1)),
        // ... and `x\n` for the line it ends.
        ((7, 9), Some(1)),
        // A segment that owns no key never wins, even when it holds the most.
        ((9, 15), Some(3)),
        ((10, 12), None),
        ((16, 20), None),
    ];
    let offsets: Vec<(usize, usize)> = cases.iter().map(|&(range, _)| range).collect();
    let expected: Vec<Option<u32>> = cases.iter().map(|&(_, owner)| owner).collect();
    assert_eq!(owners(&offsets, &layout), expected);
}

#[test]
fn the_span_runs_from_the_first_owned_key_to_the_last() {
    assert_eq!(key_span(&[None, Some(0), None, Some(1), None]), Some(1..4));
    assert_eq!(key_span(&[Some(0)]), Some(0..1));
    assert_eq!(key_span(&[None, None]), None);
}

#[test]
fn a_segments_keys_are_a_range_of_the_span() {
    let owned = [None, Some(0), Some(0), None, Some(2), None];
    let span = key_span(&owned).expect("some key is owned");
    assert_eq!(span, 1..5);
    assert_eq!(segment_keys(&owned, &span, 3), vec![Some(0..2), None, Some(3..4)]);
}

#[test]
fn the_last_chunk_keeps_the_readouts_tail() {
    let cases: &[(u32, &[(u64, u64)])] = &[
        (2050, &[(0, 1024), (1024, 1017), (2041, 9)]),
        (2060, &[(0, 1024), (1024, 1024), (2048, 12)]),
        (2053, &[(0, 1024), (1024, 1020), (2044, 9)]),
        (1030, &[(0, 1021), (1021, 9)]),
        (1024, &[(0, 1024)]),
        // A prompt shorter than the tail is one chunk.
        (5, &[(0, 5)]),
    ];
    for &(total, expected) in cases {
        assert_eq!(chunks(total, 1024, 9), expected.to_vec(), "{total} tokens");
    }
}

/// A harness dumps the prefills `IGNIS_LOCATE_VARIANTS` names (GitHub
/// #992), in dump order whatever the list's, all four when it names none;
/// a name that is no variant, one named twice and an empty list are
/// refused by name.
#[test]
fn a_dump_takes_the_variants_its_list_names_in_dump_order() {
    let all = [(Scaffold::Index, false), (Scaffold::Index, true), (Scaffold::Quote, false), (Scaffold::Quote, true)];
    assert_eq!(variants_named(None), Ok(all.to_vec()));
    assert_eq!(variants_named(Some("s2,s2-na")), Ok(vec![(Scaffold::Quote, false), (Scaffold::Quote, true)]));
    assert_eq!(variants_named(Some("s2-na, s2")), Ok(vec![(Scaffold::Quote, false), (Scaffold::Quote, true)]));
    assert_eq!(variants_named(Some("s2-na,s1,s2,s1-na")), Ok(all.to_vec()));
    for (list, says) in [("s3", "\"s3\" is no variant"), ("s2,s2", "s2 is named twice"), ("", "\"\" is no variant")] {
        let error = variants_named(Some(list)).expect_err(list);
        assert!(error.contains(says), "{list:?}: {error}");
    }
}

/// GitHub #1019: a dump shares a state's prefix only when
/// `IGNIS_LOCATE_SHARE_PREFIX` is 1, kept as its mode says; and the prefix it
/// shares is the prompts' common tokens less the margin, and only where it
/// holds the state's keys and reaches past the first page.
#[test]
fn a_dump_shares_a_states_prefix_as_its_switches_name() {
    assert_eq!(share_prefix_named(None, Some("snapshot")), Ok(SharePrefix::Whole));
    assert_eq!(share_prefix_named(Some("0"), None), Ok(SharePrefix::Whole));
    assert_eq!(share_prefix_named(Some("1"), None), Ok(SharePrefix::Checkpoint { name_next: true }));
    assert_eq!(share_prefix_named(Some("1"), Some("checkpoint-bare")), Ok(SharePrefix::Checkpoint { name_next: false }));
    assert_eq!(share_prefix_named(Some("1"), Some("snapshot")), Ok(SharePrefix::Snapshot));
    for (share, mode, says) in [(Some("yes"), None, "0 or 1"), (Some("1"), Some("pages"), "checkpoint-bare or snapshot")] {
        let error = share_prefix_named(share, mode).expect_err(says);
        assert!(error.contains(says), "{error}");
    }

    let state: Vec<u32> = (0..200).collect();
    let prompt = |tail: &[u32]| [state.as_slice(), tail].concat();
    let (question, twin, other) = (prompt(&[900, 901, 902, 903]), prompt(&[800, 801]), prompt(&[900, 1, 2]));
    assert_eq!(shared_prefix_len(&[&question, &twin], 150, 8, 64), Some(192));
    assert_eq!(shared_prefix_len(&[&question, &other], 150, 8, 64), Some(193), "the common tokens, less the margin");
    assert_eq!(shared_prefix_len(&[&question, &twin], 195, 8, 64), None, "it must hold the state's keys");
    assert_eq!(shared_prefix_len(&[&question[..70], &twin[..70]], 10, 8, 64), None, "it must reach past the first page");
}

#[test]
fn the_user_turn_is_the_kind_text_then_the_instruction() {
    assert_eq!(
        user_text(Scaffold::Quote, Unit::Line, "Which line says \"hi\"?"),
        "Find the one line of the evidence that the instruction asks for. Answer with only a JSON \
         object {\"quote\": \"<that line, copied exactly>\"}.\n\n{\"instruction\":\"Which line says \\\"hi\\\"?\"}"
    );
    assert_eq!(Scaffold::Index.opening(Unit::Line), "{\"line\":");
    assert_eq!(Scaffold::Index.opening(Unit::Item), "{\"item\":");
    assert_eq!(Scaffold::Quote.opening(Unit::Item), "{\"quote\":\"");
    // The index scaffold's words, whole: the harness measures with them, and
    // set D's `s1` dumps were read under exactly these bytes.
    assert_eq!(
        Scaffold::Index.kind_text(Unit::Item),
        "Find the one item of the evidence that the instruction asks for. The evidence's items are \
         numbered from 0. Answer with only a JSON object {\"item\": <its number>}."
    );
}

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }

/// With the served artifact's own template and tokenizer: the render opens
/// the evidence where the system message was written, and every line owns
/// tokens that spell it.
#[test]
fn every_line_of_a_served_render_owns_its_own_tokens() {
    use ignis_artifact::{FrontendSet, Reader};
    use ignis_server::artifact_template::ArtifactTemplateProvider;
    use ignis_server::template::{ChatMessage, TemplateProvider};
    use ignis_server::thinking::ThinkingOptions;

    let path = &artifact();
    if !path.exists() {
        eprintln!("skip: {} does not exist", artifact().display());
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", artifact().display()));
    let provider = ArtifactTemplateProvider::new(FrontendSet::from_reader(&reader).expect("frontend"));
    let set = FrontendSet::from_reader(&reader).expect("frontend");
    let tokenizer = set.tokenizer();

    // Identical lines, a line that starts with a digit, a line that is one
    // letter, an empty line, non-ASCII, quotes and a `\r`.
    let log = "09:21 ERROR billing: provider returned 503\n09:21 ERROR billing: provider returned 503\n\
               x\n\nÉtat: prêt à démarrer\nsaid \"no\"\r\nDEBUG done";
    let evidence = evidence(&OrderedValue::String(log.to_owned())).expect("segmentable");
    let thinking = ThinkingOptions { enable_thinking: false, ..ThinkingOptions::default() };
    let messages = [
        ChatMessage::text("system", evidence.system.clone()),
        ChatMessage::text("user", user_text(Scaffold::Quote, evidence.unit, "Which line says no?")),
    ];
    let rendered = provider.render_text(&messages, &thinking, &[]).expect("render");
    let served = provider.apply_chat_template(&messages, &thinking, &[]).expect("tokens").tokens;
    let (ids, offsets) = tokenizer.encode_with_offsets(&rendered).expect("encode");
    assert_eq!(ids, served, "the served prompt is the rendered text's tokenization");

    let (span, keys) = map_segments(&rendered, &offsets, &evidence).expect("the evidence maps to keys");
    for (index, (segment, keys)) in evidence.segments.iter().zip(&keys).enumerate() {
        match keys {
            None => assert!(!segment.owns, "segment {index} owns content and no token"),
            Some(range) => {
                assert!(segment.owns, "segment {index} owns no content and got tokens");
                let tokens = &ids[span.start + range.start..span.start + range.end];
                let text = tokenizer.decode(tokens).expect("decode");
                // A line's first token may carry the `\n` escape before it,
                // which belongs to no segment; the rest is the line exactly.
                let spelled = text.strip_prefix("\\n").unwrap_or(&text);
                let wanted = &evidence.system[segment.bytes.clone()];
                assert_eq!(spelled, wanted, "segment {index}: its tokens spell {text:?}");
            }
        }
    }
    // The two identical lines are two places.
    assert_ne!(keys[0], keys[1]);
}

#[test]
fn a_span_questions_user_turn_is_the_span_kind_text_then_the_instruction() {
    assert_eq!(
        span_user_text("Which job?"),
        format!("{SPAN_KIND}\n\n{{\"instruction\":\"Which job?\"}}")
    );
}

#[test]
fn every_prompt_token_is_labelled_by_where_its_first_byte_sits() {
    // One token per byte: a character-level tokenization makes every
    // boundary visible.
    let ev = evidence(&state(r#""ab\ncd""#)).expect("segmented");
    let user = "K.\n\n{\"instruction\":\"go\"}".to_owned();
    let rendered = format!("<s>{}</s><u>{user}</u>", ev.system);
    let offsets: Vec<(usize, usize)> = (0..rendered.len()).map(|i| (i, i + 1)).collect();
    let runs = regions(&rendered, &offsets, &ev, "K.", &user).expect("regions");
    let label = |byte: usize| runs.iter().find(|(r, _)| r.contains(&byte)).expect("covered").1;
    let ev_at = rendered.find(&ev.system).expect("evidence");
    let us = rendered.find(&user).expect("user");
    assert_eq!(label(0), Region::Template);
    assert_eq!(label(ev_at), Region::Evidence);
    assert_eq!(label(ev_at + ev.system.len() - 1), Region::Evidence);
    assert_eq!(label(ev_at + ev.system.len()), Region::Template);
    assert_eq!(label(us), Region::Kind);
    assert_eq!(label(us + 2), Region::Template, "the blank line after the kind text");
    let go = us + user.find("go").expect("instruction");
    assert_eq!((label(go), label(go + 1)), (Region::Instruction, Region::Instruction));
    assert_eq!(label(go + 2), Region::Template, "the closing quote");
    // runs are contiguous and cover every token
    assert_eq!(runs.first().expect("a run").0.start, 0);
    assert!(runs.windows(2).all(|w| w[0].0.end == w[1].0.start));
    assert_eq!(runs.last().expect("a run").0.end, offsets.len());
}

#[test]
fn a_keys_bytes_are_relative_to_the_evidence() {
    let ev = evidence(&state(r#""ab\ncd""#)).expect("segmented");
    let rendered = format!("xyz{}", ev.system);
    let offsets: Vec<(usize, usize)> = (0..rendered.len()).map(|i| (i, i + 1)).collect();
    let bytes = key_bytes(&rendered, &offsets, &ev, &(3..6)).expect("key bytes");
    assert_eq!(bytes, vec![[0, 1], [1, 2], [2, 3]]);
}

// ── phase B: the served segmentation (GitHub #275) ───────────────────────

use ignis_server::locate::{TargetError, evidence_within};

/// `within` names the part of the state to search (RFC 6901): the whole
/// state is still written — its bytes are the endpoint's, whatever is
/// searched — and the segments are the target's, where the target sits.
#[test]
fn within_names_the_part_of_the_state_whose_segments_are_read() {
    let cases: &[(&str, &str, Unit, &[&str])] = &[
        (r#"{"meta":{"id":1},"log":"a\nb"}"#, "/log", Unit::Line, &["a", "b"]),
        (r#"{"runs":[{"out":"x\ny"},{"out":"z"}]}"#, "/runs/0/out", Unit::Line, &["x", "y"]),
        (r#"{"items":[{"k":1},"two"]}"#, "/items", Unit::Item, &[r#"{"k":1}"#, "two"]),
        // `~1` is a `/` in a key and `~0` a `~`.
        (r#"{"a/b":{"m~n":"p\nq"}}"#, "/a~1b/m~0n", Unit::Line, &["p", "q"]),
        // The empty pointer is the whole state; `/` is the key "".
        (r#""r\ns""#, "", Unit::Line, &["r", "s"]),
        (r#"{"":["u","v"]}"#, "/", Unit::Item, &["u", "v"]),
    ];
    for &(json, pointer, unit, spelled) in cases {
        let ev = evidence_within(&state(json), pointer).unwrap_or_else(|e| panic!("{json} {pointer}: {e}"));
        assert_eq!(ev.system, format!("{{\"evidence\":{}}}", state(json).to_text()), "{json}: the whole state");
        assert_eq!(ev.unit, unit, "{json} {pointer}");
        let got: Vec<&str> = ev.segments.iter().map(|s| &ev.system[s.bytes.clone()]).collect();
        assert_eq!(got, spelled, "{json} {pointer}");
    }
}

/// Each segment's value is what the caller sent: a line as a string, an
/// element as its JSON.
#[test]
fn a_segments_value_is_the_callers_own() {
    let ev = evidence_within(&state(r#"{"log":"a \"q\"\n\nb"}"#), "/log").expect("segmented");
    assert_eq!(ev.values, vec![
        OrderedValue::String("a \"q\"".to_owned()),
        OrderedValue::String(String::new()),
        OrderedValue::String("b".to_owned()),
    ]);
    let ev = evidence_within(&state(r#"[{"z":1,"a":[2]},3]"#), "").expect("segmented");
    assert_eq!(ev.values[0].to_text(), r#"{"z":1,"a":[2]}"#);
    assert_eq!(ev.values[1].to_text(), "3");
}

/// A pointer that is not one, that names nothing, that names a key written
/// twice, or that names something with no segments is refused by name.
#[test]
fn a_target_that_cannot_be_read_says_why() {
    let doc = r#"{"log":"a\nb","meta":{"id":1},"runs":[1,2],"empty":[],"n":7,"twice":"x","twice":"y"}"#;
    let cases: &[(&str, fn(&TargetError) -> bool)] = &[
        ("log", |e| matches!(e, TargetError::Malformed(_))),
        ("/log~2", |e| matches!(e, TargetError::Malformed(_))),
        ("/missing", |e| matches!(e, TargetError::NotFound(_))),
        ("/runs/2", |e| matches!(e, TargetError::NotFound(_))),
        ("/runs/-", |e| matches!(e, TargetError::NotFound(_))),
        ("/runs/01", |e| matches!(e, TargetError::NotFound(_))),
        ("/log/0", |e| matches!(e, TargetError::NotFound(_))),
        ("/twice", |e| matches!(e, TargetError::Ambiguous(_))),
        ("/meta", |e| matches!(e, TargetError::Unsegmentable { found: "an object", .. })),
        ("/empty", |e| matches!(e, TargetError::Unsegmentable { found: "an empty array", .. })),
        ("/n", |e| matches!(e, TargetError::Unsegmentable { found: "a number", .. })),
        ("", |e| matches!(e, TargetError::Unsegmentable { found: "an object", .. })),
    ];
    for &(pointer, expected) in cases {
        let error = evidence_within(&state(doc), pointer).expect_err(pointer);
        assert!(expected(&error), "{pointer:?}: {error:?}");
        assert!(error.to_string().contains(&format!("{pointer:?}")), "{pointer:?}: the message names it: {error}");
    }
}
