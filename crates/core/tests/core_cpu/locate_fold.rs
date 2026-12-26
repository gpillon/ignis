//! **`template_fold`** (spec 22, GitHub #278): the fold a `locate` over a log
//! reads first, held to the Python that measured it.
//!
//! Every case is written by `tools/locate-sets/golden22.py` from
//! `tools/locate-sets/compress.py` itself — labels, times in every shape,
//! masked variables, the SIM boundary, the 600-character budget, long
//! values, non-ASCII, repeats, affixes, whitespace Python and Rust disagree
//! on, carriage returns, a bracket-opened line, records as spaced JSON,
//! string elements. Synthetic inputs only.

use ignis_core::locate::fold::{Level2, fold};
use serde_json::Value;

fn fixture() -> Value {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/locate_fold.json"))
        .expect("the fold's golden cases");
    serde_json::from_str(&text).expect("golden JSON")
}

fn strings(value: &Value) -> Vec<String> {
    value.as_array().expect("an array").iter().map(|v| v.as_str().expect("a string").to_owned()).collect()
}

fn indices(value: &Value) -> Vec<usize> {
    value.as_array().expect("an array").iter().map(|v| v.as_u64().expect("an index") as usize).collect()
}

#[test]
fn the_fold_reproduces_every_golden_case() {
    let golden = fixture();
    assert_eq!(golden["sim"], 0.5, "the settings R2 was judged with");
    let cases = golden["cases"].as_array().expect("cases");
    assert!(cases.len() >= 12, "{} cases", cases.len());
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let lines = strings(&case["lines"]);
        let folded = fold(&lines);
        let clusters = case["clusters"].as_array().expect("clusters");
        assert_eq!(folded.clusters.len(), clusters.len(), "{name}: clusters");
        for (got, want) in folded.clusters.iter().zip(clusters) {
            assert_eq!(got.label, want["label"].as_str().expect("label"), "{name}");
            assert_eq!(got.template, strings(&want["template"]), "{name}");
            assert_eq!(got.members, indices(&want["members"]), "{name}");
        }
        assert_eq!(folded.level1, strings(&case["level1"]), "{name}: level 1");
        for (index, want) in case["level2"].as_array().expect("level2").iter().enumerate() {
            let Level2 { texts, members } = folded.level2(&lines, index);
            assert_eq!(texts, strings(&want["texts"]), "{name}: level 2 of cluster {index}");
            let want_members: Vec<Vec<usize>> =
                want["members"].as_array().expect("members").iter().map(indices).collect();
            assert_eq!(members, want_members, "{name}: level 2 members of cluster {index}");
        }
    }
}

/// A folded line maps back to the lines it stands for, every folded line
/// exactly once — the map a `locate` answers through.
#[test]
fn every_line_is_in_exactly_one_template_and_one_row() {
    let lines: Vec<String> = (0..300).map(|i| format!("2026-09-28T10:00:{:02}Z pod-{} ready in {}ms", i % 60, i % 7, i)).collect();
    let folded = fold(&lines);
    let mut seen = vec![0u32; lines.len()];
    for index in 0..folded.clusters.len() {
        for row in folded.level2(&lines, index).members {
            for line in row {
                seen[line] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n == 1), "{seen:?}");
    assert!(folded.templated_share() >= 0.5);
}

/// GitHub #1031: a row holds the id a question names it by, whole. Cut
/// wherever the values stopped agreeing, `r4024` was shown as `24`, and the
/// heads kept the asked row among their sixteen about three times in ten,
/// against 97 in a hundred over these rows
/// (`docs/findings/2026-12-25-a-folded-logs-heads-drop-the-row-an-id-names.md`).
#[test]
fn ids_in_sequence_keep_the_id_a_question_names_them_by() {
    let lines: Vec<String> = (0..60)
        .map(|i| format!("2026-09-28T09:00:{i:02}Z INFO payments request=r{} user=u{} amount={i}.50 status=200", 4000 + i, 7 + i % 5))
        .collect();
    let folded = fold(&lines);
    assert_eq!(folded.clusters.len(), 1);
    let rows = folded.level2(&lines, 0);
    assert_eq!(rows.texts[24], "r4024 | u11 | 24.50 @ 2026-09-28T09:00:24Z");
}

/// GitHub #1031: what the values of a slot share at their ends is cut at a
/// character that sets two values apart: a quote, a bracket, `=`, `;`, `,` and
/// `|`. `.`, `:`, `/`, `-` and `_`, and a `,` between two digits, join the
/// parts of one id, address, path or number. The shapes are those of the logs
/// the fold is measured on, their values invented.
#[test]
fn what_a_slots_values_share_is_cut_at_a_separator_and_never_inside_a_value() {
    for (values, shown) in [
        // An id whole, whatever its parts.
        (["dump.207", "dump.2071"], ["dump.207", "dump.2071"]),
        (["K07-M2-PX-D:S14-T03", "K07-M2-PX-D:S15-T03"], ["K07-M2-PX-D:S14-T03", "K07-M2-PX-D:S15-T03"]),
        (["seg_9000000000000000417", "seg_9000000000000000422"], ["seg_9000000000000000417", "seg_9000000000000000422"]),
        (["/10.0.0.11:7001", "/10.0.0.12:7001"], ["/10.0.0.11:7001", "/10.0.0.12:7001"]),
        (["/var/log/pods/api-1/0.log", "/var/log/pods/api-2/0.log"], ["/var/log/pods/api-1/0.log", "/var/log/pods/api-2/0.log"]),
        (["2026-09-28-06.46.36.100001", "2026-09-28-06.47.09.100002"], ["2026-09-28-06.46.36.100001", "2026-09-28-06.47.09.100002"]),
        (["12ms", "17ms"], ["12ms", "17ms"]),
        // The name of a field, the quotes and the brackets around a value.
        (["request=r4024", "request=r4031"], ["r4024", "r4031"]),
        (["application=\"foo\",", "application=\"fob\","], ["foo", "fob"]),
        (["courier[301]:", "courier[322]:"], ["301", "322"]),
        (["{\"id\":\"a-1\",\"ok\":true}", "{\"id\":\"a-2\",\"ok\":true}"], ["a-1", "a-2"]),
        (["/v1/users?role=admin&id=12", "/v1/users?role=admin&id=13"], ["12", "13"]),
        // An id written with one of them is cut there.
        (["pod=\"a[1]\"", "pod=\"a[2]\""], ["1", "2"]),
        // `=` opens a value; the `==` an encoded one ends with is its own.
        (["tok=dGVzdA==", "tok=YWJjZA=="], ["dGVzdA==", "YWJjZA=="]),
        (["tok=\"dGVzdA==\",", "tok=\"YWJjZA==\","], ["dGVzdA==", "YWJjZA=="]),
        // Fields set apart by `|`, as the rows set values apart.
        ([":961|Main_Valve|700|onTurn", ":360|Main_Valve|700|onTurn"], [":961", ":360"]),
        // A `,` separates, and joins a number's digits.
        (["type=17,old=5", "type=18,old=5"], ["17", "18"]),
        (["amount=1,234.50", "amount=1,239.50"], ["1,234.50", "1,239.50"]),
        (["1,234", "2,234"], ["1,234", "2,234"]),
    ] {
        let lines = values.map(|value| format!("event {value} done"));
        let folded = fold(&lines);
        assert_eq!(folded.clusters.len(), 1, "{values:?}");
        assert_eq!(folded.level2(&lines, 0).texts, shown, "{values:?}");
    }
}

/// GitHub #1031: a `,` joins two digits in one of the values, so it is cut
/// in none of them, whichever line comes first.
#[test]
fn a_cut_does_not_turn_on_the_first_lines_value() {
    let mut lines = ["event 1,234 done", "event 1,x done"];
    assert_eq!(fold(&lines).level2(&lines, 0).texts, ["1,234", "1,x"]);
    lines.reverse();
    assert_eq!(fold(&lines).level2(&lines, 0).texts, ["1,x", "1,234"]);
}
