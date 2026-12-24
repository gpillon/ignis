//! GitHub #239 — the `/v1/decide` wire shape, its validation and its
//! arithmetic, none of which needs an engine.
//!
//! The shape is TypeSafe's Jev (`POST /v1/systemone`), copied so an
//! unmodified Jev client reaches this server by changing the URL. Their own
//! documented examples are reproduced here verbatim: if one of them stops
//! parsing, or stops producing an answer of their documented shape, this
//! endpoint has stopped being reachable by the clients it exists for.

use ignis_core::decision::{AnswerAlphabet, LabelTokenizer};
use ignis_core::types::TokenId;
use serde_json::{Value as JsonValue, json};

use ignis_server::decide::{
    Answer, DecideRequest, Evidence, MAX_OPTIONS, Ordered, OrderedValue, PreparedQuestion, Question,
    QuestionKind, Refusal, Undetermined, UndeterminedSettings, answer_for, constrained_answer_for,
    expected_level, messages_for, prepare, prepare_with, score_confidence,
};

/// A tokenizer that names every single character and every uppercase bigram
/// — 738 labels, enough to reach the 256-option ceiling and past it.
///
/// The endpoint's real alphabet is the loaded model's (GitHub #237); this is
/// what lets the *wire* rules be tested without one.
struct WideTokenizer {
    entries: Vec<String>,
}

impl WideTokenizer {
    fn new() -> Self {
        let mut entries: Vec<String> = ('A'..='Z')
            .chain('a'..='z')
            .chain('0'..='9')
            .map(|c| c.to_string())
            .collect();
        for a in 'A'..='Z' {
            for b in 'A'..='Z' {
                entries.push(format!("{a}{b}"));
            }
        }
        Self { entries }
    }
}

impl LabelTokenizer for WideTokenizer {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        self.entries
            .iter()
            .position(|entry| entry == text)
            .map(|index| vec![index as TokenId])
    }

    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        ids.iter()
            .map(|&id| self.entries.get(id as usize).cloned())
            .collect::<Option<Vec<String>>>()
            .map(|pieces| pieces.concat())
    }
}

fn alphabet() -> AnswerAlphabet {
    AnswerAlphabet::from_tokenizer(&WideTokenizer::new())
}

/// The literal encoder a **constrained decode** question's plan needs (GitHub #242):
/// one token per character, so every digit is a single vocabulary entry and
/// an arbitrary forced literal has an encoding.
///
/// Separate from [`WideTokenizer`], which only knows the labels it was built
/// from and would refuse `{"x":` — the real tokenizer encodes anything.
fn encoder(text: &str) -> Option<Vec<TokenId>> {
    Some(text.chars().map(|c| c as TokenId).collect())
}

/// Parse a request from **raw JSON text**, the way axum's extractor will.
///
/// Never from a `serde_json::Value`: this build's `Value::Object` is a
/// sorted map, so a `json!` literal has already lost the declared option
/// order by the time it is deserialized. A test that went through one could
/// not see the order rule at all -- which is exactly the mistake the rule
/// exists to prevent, made one layer up.
fn parse(body: &str) -> DecideRequest {
    serde_json::from_str(body).expect("a well-formed request parses")
}

fn prepared(body: &str) -> Vec<PreparedQuestion> {
    prepare(&parse(body).questions, &alphabet(), &encoder, None).expect("a valid request prepares")
}

/// [`prepared`] for a body built with `json!`, where no declared order is
/// under test.
fn prepared_value(body: JsonValue) -> Vec<PreparedQuestion> {
    prepared(&body.to_string())
}

/// A readout standing in for the model's: the named logits, and everything
/// else far below them.
fn readout(logits: &[f32]) -> ignis_core::decision::Readout {
    let mut vocab = vec![-60.0f32; 1024];
    for (slot, &logit) in logits.iter().enumerate() {
        vocab[slot] = logit;
    }
    let ids: Vec<TokenId> = (0..logits.len() as TokenId).collect();
    ignis_core::decision::Readout::gather(&vocab, &ids)
}

/// A readout that lands the given probabilities on the answer tokens
/// exactly — logits are `ln(p)`, which renormalizes back to `p`.
fn readout_of(probabilities: &[f64]) -> ignis_core::decision::Readout {
    let logits: Vec<f32> = probabilities.iter().map(|p| p.ln() as f32).collect();
    readout(&logits)
}

// ── Jev's own documented examples (acceptance 1) ─────────────────────────

/// Jev's `noul` example, verbatim from `docs.typesafe.ai/api`.
const JEV_NOUL: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "jev-latest",
  "questions": {
    "is_urgent": {
      "type": "noul",
      "instructions": "Does this convey urgency?",
      "criteria": {
        "true": "Explicitly time-sensitive",
        "false": "No urgency expressed"
      }
    }
  }
}"#;

/// Jev's `choice` example, verbatim.
const JEV_CHOICE: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "jev-latest",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Payments, invoicing, refunds",
        "technical": "Bugs, outages, integrations",
        "sales": "Pricing, upgrades, new accounts"
      }
    }
  }
}"#;

/// Jev's `score` example, verbatim.
const JEV_SCORE: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "jev-latest",
  "questions": {
    "frustration": {
      "type": "score",
      "instructions": "How frustrated is the customer?",
      "criteria": ["Calm", "Frustrated", "Very angry"]
    }
  }
}"#;

/// Jev's first example: a noul with no `criteria` at all.
const JEV_BARE_NOUL: &str = r#"{
  "state": "Help! My payouts have been failing for 3 days.",
  "model": "jev-latest",
  "questions": {
    "is_urgent": {
      "type": "noul",
      "instructions": "Does this convey urgency?"
    }
  }
}"#;

#[test]
fn jevs_noul_example_answers_in_jevs_noul_shape() {
    let questions = prepared(JEV_NOUL);
    assert_eq!(questions.len(), 1);
    let question = &questions[0];
    assert_eq!(question.id, "is_urgent");
    assert_eq!(question.kind, QuestionKind::Noul);
    assert_eq!(
        question.options.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(),
        vec!["true", "false"],
        "the true option is slot 0, because the answer is the probability of yes"
    );

    let answer = answer_for(question, &readout_of(&[0.92, 0.08]));
    let json = serde_json::to_value(&answer).expect("serializes");
    assert_eq!(json["type"], "noul");
    let noul = json["noul"].as_f64().expect("a number");
    assert!((noul - 0.92).abs() < 1e-6, "{noul}");
    assert_eq!(
        json.as_object().expect("an object").len(),
        2,
        "Jev's noul answer carries `type` and `noul` and nothing else: {json}"
    );
}

#[test]
fn jevs_choice_example_answers_in_jevs_choice_shape() {
    let questions = prepared(JEV_CHOICE);
    let question = &questions[0];
    assert_eq!(question.id, "department");
    assert_eq!(
        question.options.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(),
        vec!["billing", "technical", "sales"],
        "in the order the caller declared them, not sorted"
    );

    let answer = answer_for(question, &readout_of(&[0.08, 0.85, 0.07]));
    let json = serde_json::to_value(&answer).expect("serializes");
    assert_eq!(json["type"], "choice");
    assert_eq!(json["choice"], "technical", "the highest-probability option");
    let probabilities = json["probabilities"].as_object().expect("a map");
    assert_eq!(probabilities.len(), 3);
    assert!(
        (probabilities["technical"].as_f64().unwrap() - 0.85).abs() < 1e-6,
        "{probabilities:?}"
    );
    let sum: f64 = probabilities.values().map(|p| p.as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-9, "the distribution sums to one: {sum}");
    let confidence = json["confidence"].as_f64().expect("a number");
    assert!(
        (confidence - 0.85).abs() < 1e-6,
        "our confidence is the top probability, documented as such: {confidence}"
    );
}

#[test]
fn jevs_score_example_answers_in_jevs_score_shape() {
    let questions = prepared(JEV_SCORE);
    let question = &questions[0];
    assert_eq!(question.id, "frustration");
    assert_eq!(
        question.options.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(),
        vec!["0", "1", "2"],
        "a level is named by its index, which is what the score is over"
    );

    let answer = answer_for(question, &readout_of(&[0.05, 0.3, 0.65]));
    let json = serde_json::to_value(&answer).expect("serializes");
    assert_eq!(json["type"], "score");
    // Acceptance 2, and Jev's own number for this distribution.
    let score = json["score"].as_f64().expect("a number");
    assert!((score - 1.6).abs() < 1e-6, "expected 1.6, got {score}");
    assert_eq!(
        json["legend"],
        json!({ "0": "Calm", "1": "Frustrated", "2": "Very angry" }),
        "each level number mapped back to its description"
    );
    let probabilities = json["probabilities"].as_object().expect("a map");
    assert_eq!(probabilities.len(), 3);
    assert!((probabilities["2"].as_f64().unwrap() - 0.65).abs() < 1e-6);
    assert!(json["confidence"].is_number());
}

/// GitHub #1004: a question read at a temperature reports the shares of its
/// logits divided by it. The figures are worked by hand from the shares at
/// 1: each raised to the temperature's inverse, then renormalized.
#[test]
fn a_question_read_at_a_temperature_reports_the_shares_of_its_logits_divided_by_it() {
    let at = |body: &str, temperature: f64| PreparedQuestion { temperature, ..prepared(body)[0].clone() };
    let close = |got: f64, want: f64| (got - want).abs() < 1e-6;

    let soft = answer_for(&at(JEV_CHOICE, 2.0), &readout_of(&[0.08, 0.85, 0.07]));
    let Answer::Choice { choice, probabilities, confidence, .. } = &soft else { panic!("{soft:?}") };
    assert_eq!(choice.as_deref(), Some("technical"), "the winner is the winner at any temperature");
    assert!(close(probabilities["billing"], 0.192492205), "{probabilities:?}");
    assert!(close(probabilities["technical"], 0.627447824), "{probabilities:?}");
    assert!(close(probabilities["sales"], 0.180059971), "{probabilities:?}");
    assert!(close(*confidence, 0.627447824), "{confidence}");
    let sharp = answer_for(&at(JEV_CHOICE, 0.5), &readout_of(&[0.08, 0.85, 0.07]));
    let Answer::Choice { choice, confidence, .. } = &sharp else { panic!("{sharp:?}") };
    assert_eq!(choice.as_deref(), Some("technical"));
    assert!(close(*confidence, 0.984600709), "{confidence}");

    let Answer::Noul { noul, .. } = answer_for(&at(JEV_NOUL, 2.0), &readout_of(&[0.92, 0.08])) else { panic!() };
    assert!(close(noul, 0.772270001), "{noul}");
    let Answer::Noul { noul, .. } = answer_for(&at(JEV_NOUL, 0.5), &readout_of(&[0.92, 0.08])) else { panic!() };
    assert!(close(noul, 0.99249531), "{noul}");

    let soft = answer_for(&at(JEV_SCORE, 2.0), &readout_of(&[0.05, 0.3, 0.65]));
    let Answer::Score { score, probabilities, confidence, .. } = &soft else { panic!("{soft:?}") };
    assert!(close(*score, 1.369317665), "a score is read on its tempered levels: {score}");
    assert!(close(probabilities["2"], 0.511060285), "{probabilities:?}");
    let Answer::Score { confidence: at_1, .. } = answer_for(&prepared(JEV_SCORE)[0], &readout_of(&[0.05, 0.3, 0.65])) else {
        panic!()
    };
    assert!(*confidence < at_1, "softer, so more spread: {confidence} against {at_1}");
}

#[test]
fn jevs_bare_noul_example_needs_no_criteria() {
    // Jev's first example carries no `criteria` at all: for a noul they are
    // optional descriptions of what a yes and a no mean.
    let questions = prepared(JEV_BARE_NOUL);
    assert_eq!(questions[0].options.len(), 2);
    assert_eq!(
        questions[0].options.iter().map(|o| o.description.as_str()).collect::<Vec<_>>(),
        vec!["Yes", "No"]
    );
}

// ── the arithmetic (acceptance 2) ────────────────────────────────────────

#[test]
fn a_score_is_the_expected_value_over_the_level_indices() {
    assert!((expected_level(&[0.05, 0.3, 0.65]) - 1.6).abs() < 1e-12);
    assert!((expected_level(&[1.0, 0.0, 0.0]) - 0.0).abs() < 1e-12);
    assert!((expected_level(&[0.0, 0.0, 1.0]) - 2.0).abs() < 1e-12);
    assert!(
        (expected_level(&[0.0, 0.5, 0.5]) - 1.5).abs() < 1e-12,
        "a state the model splits between two adjacent levels lands between them"
    );
}

#[test]
fn a_score_straddling_two_adjacent_levels_is_confident() {
    // The reason a score's confidence is not its top probability. Both of
    // these have a top probability of 0.5; only one of them knows anything.
    let adjacent = score_confidence(&[0.0, 0.5, 0.5, 0.0]);
    let opposite = score_confidence(&[0.5, 0.0, 0.0, 0.5]);
    assert!(
        adjacent > 0.6,
        "half-way between two neighbouring levels is a confident answer: {adjacent}"
    );
    assert!(
        opposite < 0.05,
        "half-way between the extremes knows nothing: {opposite}"
    );
    assert!(adjacent > opposite);
}

#[test]
fn a_certain_score_is_fully_confident_and_never_leaves_the_unit_interval() {
    assert!((score_confidence(&[0.0, 1.0, 0.0]) - 1.0).abs() < 1e-12);
    for distribution in [
        vec![0.5, 0.5],
        vec![1.0, 0.0],
        vec![0.25, 0.25, 0.25, 0.25],
        vec![0.05, 0.3, 0.65],
    ] {
        let confidence = score_confidence(&distribution);
        assert!(
            (0.0..=1.0).contains(&confidence),
            "{distribution:?} gave {confidence}"
        );
    }
    assert!(
        score_confidence(&[0.5, 0.5]) < 1e-12,
        "the widest a two-level score can be spread scores zero"
    );
}

// ── criteria (acceptance 3) ──────────────────────────────────────────────

#[test]
fn a_null_criterion_makes_the_option_id_its_own_description() {
    let questions = prepared(
        r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"Which?","criteria":{"billing":null,"technical":"Bugs and outages"}}}}"#,
    );
    let options = &questions[0].options;
    assert_eq!(options[0].name, "billing");
    assert_eq!(
        options[0].description, "billing",
        "null means the option needs no extra detail, so the id describes it"
    );
    assert_eq!(options[1].description, "Bugs and outages");
}

#[test]
fn our_own_names_for_jevs_fields_are_read_as_aliases() {
    let questions = prepared_value(json!({
        "state": "s",
        "questions": {
            "q": { "type": "boolean", "question": "Urgent?", "options": { "true": "yes", "false": "no" } }
        }
    }));
    assert_eq!(questions[0].kind, QuestionKind::Noul);
    assert_eq!(questions[0].instructions, OrderedValue::String("Urgent?".to_owned()));
    assert_eq!(questions[0].options[0].description, "yes");
}

// ── option order is an input (acceptance 4) ──────────────────────────────

#[test]
fn the_same_options_in_two_orders_are_two_different_prompts() {
    let of = |criteria: &str| -> String {
        let body = format!(
            r#"{{"state":"s","questions":{{"department":{{"type":"choice","instructions":"Which team?","criteria":{criteria}}}}}}}"#
        );
        let questions = prepared(&body);
        let messages = messages_for(&Evidence::Json(OrderedValue::from_json(&json!("evidence"))), &questions[0]);
        messages[1].content.text()
    };
    let forward = of(r#"{"billing":"Payments","technical":"Bugs"}"#);
    let reversed = of(r#"{"technical":"Bugs","billing":"Payments"}"#);

    assert_ne!(
        forward, reversed,
        "a different option order is a different prompt, so it must reach the model as one"
    );
    assert!(
        forward.find("Payments").unwrap() < forward.find("Bugs").unwrap(),
        "declared order survives into the prompt: {forward}"
    );
    assert!(
        reversed.find("Bugs").unwrap() < reversed.find("Payments").unwrap(),
        "and so does the other one: {reversed}"
    );
}

#[test]
fn the_answer_tokens_follow_the_declared_order() {
    let questions = prepared(
        r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"Which?","criteria":{"zebra":null,"aardvark":null}}}}"#,
    );
    let question = &questions[0];
    assert_eq!(question.answers[0].label, "A", "the first declared option is A");
    assert_eq!(question.answers[1].label, "B");
    assert_eq!(question.options[0].name, "zebra", "even when sorting would say otherwise");

    // And the winning label maps back to the option that carried it.
    let answer = answer_for(question, &readout_of(&[0.1, 0.9]));
    assert!(matches!(&answer, Answer::Choice { choice, .. } if choice.as_deref() == Some("aardvark")));
}

// ── an evidence's own order is an input too ─────────────────────────────

/// The system block one question is asked under, for a `state` written exactly
/// as the caller wrote it.
fn system_block_for(state: &str) -> String {
    let body = format!(
        r#"{{"state":{state},"questions":{{"q":{{"type":"noul","instructions":"Is it?"}}}}}}"#
    );
    let request: DecideRequest = serde_json::from_str(&body).expect("a valid request");
    let questions = prepare(&request.questions, &alphabet(), &encoder, None).expect("a valid decision");
    messages_for(&Evidence::read(&request.state), &questions[0])[0].content.text()
}

#[test]
fn a_json_evidence_reaches_the_model_in_the_order_it_was_written() {
    // The same argument option order gets, one level up. `serde_json::Map` is
    // a `BTreeMap` in this build, so without `OrderedValue` this record would
    // arrive alphabetised — and it is not a presentation detail: on the loaded
    // model the authored order and the sorted order answered 0.82 and 0.32 to
    // the same question.
    let authored = system_block_for(r#"{"order":"A-4471","note":"it is a gift","amount":12}"#);
    assert!(
        authored.find(r#""order""#).unwrap() < authored.find(r#""note""#).unwrap(),
        "the caller wrote `order` first: {authored}"
    );
    assert!(
        authored.find(r#""note""#).unwrap() < authored.find(r#""amount""#).unwrap(),
        "and `note` before `amount`: {authored}"
    );

    // Written the other way round it is a different prompt, which is the whole
    // claim: a sorted-away order would make these two identical.
    let reversed = system_block_for(r#"{"amount":12,"note":"it is a gift","order":"A-4471"}"#);
    assert_ne!(authored, reversed);
}

#[test]
fn a_nested_object_keeps_its_order_too() {
    let block = system_block_for(r#"{"shipping":{"method":"standard","country":"IT"}}"#);
    assert!(
        block.find(r#""method""#).unwrap() < block.find(r#""country""#).unwrap(),
        "the order holds all the way down: {block}"
    );
}

#[test]
fn a_number_keeps_the_spelling_the_caller_gave_it() {
    // `149.0` and `149` are different bytes in the prompt, and the model reads
    // bytes. Parsing through an `f64` would have made them the same.
    assert!(system_block_for(r#"{"price":149.0}"#).contains("149.0"));
    assert!(!system_block_for(r#"{"price":149}"#).contains("149.0"));
}

#[test]
fn an_object_instruction_keeps_its_order() {
    let body = r#"{"state":"s","questions":{"q":{"type":"noul","instructions":{"ask":"is it?","about":"the order"}}}}"#;
    let request: DecideRequest = serde_json::from_str(body).expect("a valid request");
    let questions = prepare(&request.questions, &alphabet(), &encoder, None).expect("a valid decision");
    let user = messages_for(&Evidence::read(&request.state), &questions[0])[1].content.text();
    assert!(
        user.find(r#""ask""#).unwrap() < user.find(r#""about""#).unwrap(),
        "`instructions` is a `state` in miniature: {user}"
    );
}

#[test]
fn the_options_keep_the_two_keys_in_the_order_they_were_measured_with() {
    // `description` before `letter`. Not the order anyone would choose, but
    // the order `serde_json` used to emit, and the order every number this
    // endpoint rests on was measured against.
    let questions = prepared(
        r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"Which?","criteria":{"billing":"Payments"}}}}"#,
    );
    let user = messages_for(&Evidence::Json(OrderedValue::from_json(&json!("s"))), &questions[0])[1]
        .content
        .text();
    assert!(
        user.contains(r#"{"description":"Payments","letter":"A"}"#),
        "the measured option shape is kept: {user}"
    );
}

// ── the ceiling (acceptance 6) ───────────────────────────────────────────

fn wide_choice(count: usize) -> String {
    let criteria: Vec<String> = (0..count)
        .map(|index| format!("\"option{index}\":null"))
        .collect();
    format!(
        r#"{{"state":"s","questions":{{"q":{{"type":"choice","instructions":"Which?","criteria":{{{}}}}}}}}}"#,
        criteria.join(",")
    )
}

#[test]
fn the_measured_ceiling_is_served_and_one_past_it_is_refused() {
    let at_ceiling = prepare(&parse(&wide_choice(MAX_OPTIONS)).questions, &alphabet(), &encoder, None);
    assert!(
        at_ceiling.is_ok(),
        "{MAX_OPTIONS} options is measured and served: {:?}",
        at_ceiling.err()
    );
    let past = prepare(&parse(&wide_choice(MAX_OPTIONS + 1)).questions, &alphabet(), &encoder, None)
        .expect_err("one past the ceiling is refused");
    assert_eq!(past.code, "too_many_options");
    assert!(
        past.message.contains("257") && past.message.contains("256"),
        "the refusal names both numbers: {}",
        past.message
    );
}

/// A tokenizer that names two labels, `A` and `B`.
struct OnlyTwo;

impl LabelTokenizer for OnlyTwo {
    fn encode(&self, text: &str) -> Option<Vec<TokenId>> {
        match text {
            "A" => Some(vec![0]),
            "B" => Some(vec![1]),
            _ => None,
        }
    }
    fn decode(&self, ids: &[TokenId]) -> Option<String> {
        match ids {
            [0] => Some("A".to_owned()),
            [1] => Some("B".to_owned()),
            _ => None,
        }
    }
}

#[test]
fn a_model_whose_tokenizer_cannot_name_the_options_refuses_rather_than_collides() {
    // The alphabet is the loaded model's. A narrow one does not silently
    // give two options the same logit.
    let narrow = AnswerAlphabet::from_tokenizer(&OnlyTwo);
    assert_eq!(narrow.len(), 2);
    let refusal = prepare(&parse(&wide_choice(3)).questions, &narrow, &encoder, None)
        .expect_err("three options do not fit a two-label alphabet");
    assert_eq!(refusal.code, "alphabet_exhausted");

    // GitHub #998: the undetermined option needs a label of its own too, and
    // is never given one of the declared options'.
    let two = |undetermined: &str| {
        format!(r#"{{"state":"s","questions":{{"q":{{"type":"choice","instructions":"Which?","criteria":{{"a":null,"b":null}},"undetermined":"{undetermined}"}}}}}}"#)
    };
    assert!(prepare(&parse(&two("off")).questions, &narrow, &encoder, None).is_ok(), "two options fit");
    let refusal = prepare(&parse(&two("hidden")).questions, &narrow, &encoder, None)
        .expect_err("two options and the undetermined option do not fit a two-label alphabet");
    assert_eq!(refusal.code, "alphabet_exhausted");
    assert!(refusal.message.contains("undetermined"), "{}", refusal.message);
}

/// GitHub #998: the server's default reaches a question only where it can be
/// honoured, as it passes by a constrained decode on a load that cannot spell
/// "no value". A question that uses every label the tokenizer names, asked
/// with no `undetermined`, is served without the option under a `hidden`
/// default; asked for it, on the question or the request, it is refused.
#[test]
fn the_default_passes_by_a_question_that_has_no_label_left_for_the_option() {
    let narrow = AnswerAlphabet::from_tokenizer(&OnlyTwo);
    let body = |field: &str, question: &str| {
        format!(r#"{{"state":"s"{field},"questions":{{"q":{{"type":"choice","instructions":"Which?","criteria":{{"a":null,"b":null}}{question}}}}}}}"#)
    };
    let settings = |request: Option<&'static str>| UndeterminedSettings {
        request,
        default: Undetermined::Hidden,
        ..UndeterminedSettings::OFF
    };

    let prepared = prepare_with(&parse(&body("", "")).questions, &narrow, &encoder, None, &settings(None))
        .expect("the default passes by a question with no label left for it");
    assert!(prepared[0].undetermined.is_none(), "served as under `off`");
    assert_eq!(prepared[0].answers.len(), 2, "with its two declared options");

    for (field, question, request) in
        [("", r#","undetermined":"hidden""#, None), (r#","undetermined":"hidden""#, "", Some("hidden"))]
    {
        let refusal = prepare_with(&parse(&body(field, question)).questions, &narrow, &encoder, None, &settings(request))
            .expect_err("asked for, the option is refused where no label is left for it");
        assert_eq!(refusal.code, "alphabet_exhausted", "{field}{question}");
    }
}

// ── refusals are all-or-nothing (acceptance 7) ───────────────────────────

/// Each of these refuses the **whole** request, naming its offender.
#[test]
fn a_malformed_question_refuses_the_whole_request() {
    let cases: Vec<(&str, JsonValue)> = vec![
        (
            "empty_instructions",
            json!({ "bad": { "type": "noul", "instructions": " " } }),
        ),
        (
            "missing_criteria",
            json!({ "bad": { "type": "choice", "instructions": "Which?" } }),
        ),
        (
            "malformed_criteria",
            json!({ "bad": { "type": "choice", "instructions": "Which?", "criteria": ["a", "b"] } }),
        ),
        (
            "malformed_criteria",
            json!({ "bad": { "type": "score", "instructions": "How?", "criteria": { "a": "b" } } }),
        ),
        (
            "too_few_levels",
            json!({ "bad": { "type": "score", "instructions": "How?", "criteria": ["only"] } }),
        ),
        (
            "malformed_criteria",
            json!({ "bad": { "type": "score", "instructions": "How?", "criteria": ["ok", 7] } }),
        ),
        (
            "no_options",
            json!({ "bad": { "type": "choice", "instructions": "Which?", "criteria": {} } }),
        ),
        (
            "malformed_criteria",
            json!({ "bad": { "type": "choice", "instructions": "Which?", "criteria": { "a": 7 } } }),
        ),
    ];
    for (code, questions) in cases {
        // A good question beside the bad one, so the refusal is visibly
        // about the request and not about the only thing in it.
        let mut all = serde_json::Map::new();
        all.insert(
            "good".to_owned(),
            json!({ "type": "noul", "instructions": "Fine?" }),
        );
        for (id, question) in questions.as_object().expect("an object") {
            all.insert(id.clone(), question.clone());
        }
        let body = json!({ "state": "s", "questions": all }).to_string();
        let refusal = prepare(&parse(&body).questions, &alphabet(), &encoder, None)
            .err()
            .unwrap_or_else(|| panic!("{code}: expected a refusal"));
        assert_eq!(refusal.code, code, "{}", refusal.message);
        assert!(
            refusal.message.contains("bad"),
            "the refusal names the offending question: {}",
            refusal.message
        );
    }
}

#[test]
fn a_request_with_no_questions_is_refused() {
    let refusal = prepare(&Ordered(Vec::<(String, Question)>::new()), &alphabet(), &encoder, None)
        .expect_err("nothing to decide");
    assert_eq!(refusal.code, "no_questions");
}

#[test]
fn a_duplicate_question_id_is_refused_rather_than_silently_halved() {
    // `serde_json::json!` cannot express a duplicate key, so this is raw.
    let body: DecideRequest = serde_json::from_str(
        r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"a"},"q":{"type":"noul","instructions":"b"}}}"#,
    )
    .expect("parses");
    assert_eq!(body.questions.len(), 2, "both copies survive the parse");
    let refusal = prepare(&body.questions, &alphabet(), &encoder, None).expect_err("ambiguous");
    assert_eq!(refusal.code, "duplicate_question");
}

// ── the evidence (acceptance 8's wire half) ──────────────────────────────

#[test]
fn a_state_that_is_content_parts_is_read_as_content_parts() {
    let state = json!([
        { "type": "image_url", "image_url": { "url": "https://example.test/a.png" } },
        { "type": "text", "text": "the receipt above" }
    ]);
    let evidence = Evidence::read(&OrderedValue::from_json(&state));
    let Evidence::Parts(parts) = &evidence else {
        panic!("expected content parts, got {evidence:?}");
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].kind.as_deref(), Some("image_url"));
    assert!(evidence.has_media(), "an image is media");
}

#[test]
fn a_json_array_of_records_is_evidence_not_content_parts() {
    // The ambiguity worth getting right: Jev's `state` may be an array, and
    // an array of records is not a parts array. The rule is that every
    // element must carry a `type` string.
    for state in [
        json!([{ "id": 1, "title": "Payout failed" }, { "id": 2, "title": "Retry" }]),
        json!(["a", "b"]),
        json!([]),
        json!({ "ticket": 12 }),
        json!("a plain string"),
    ] {
        let evidence = Evidence::read(&OrderedValue::from_json(&state));
        assert!(
            matches!(evidence, Evidence::Json(_)),
            "{state} should be evidence, got {evidence:?}"
        );
        assert!(!evidence.has_media());
    }
}

#[test]
fn image_evidence_leads_the_prompt_and_drops_the_evidence_field() {
    // The shape `classify_vision_readout_gpu.rs` measured: the image is the
    // evidence, so it comes first as a content part and the JSON payload
    // carries only the criterion and the options.
    let questions = prepared_value(json!({
        "state": "s",
        "questions": { "q": { "type": "choice", "instructions": "Which number?", "criteria": { "42": null, "47": null } } }
    }));
    let state = json!([{ "type": "image_url", "image_url": { "url": "https://example.test/a.png" } }]);
    let messages = messages_for(&Evidence::read(&OrderedValue::from_json(&state)), &questions[0]);

    assert_eq!(messages[0].content.text(), ignis_server::decide::DIRECT_SYSTEM);
    let ignis_server::template::MessageContent::Parts(parts) = &messages[1].content else {
        panic!("the user message carries parts");
    };
    assert_eq!(parts[0].kind.as_deref(), Some("image_url"), "the image leads");
    let payload: JsonValue = serde_json::from_str(
        parts.last().expect("a text part").text.as_deref().expect("text"),
    )
    .expect("the payload is JSON");
    assert!(
        payload.get("evidence").is_none(),
        "the image is the evidence, so there is no evidence field: {payload}"
    );
    assert_eq!(payload["criterion"], "Which number?");
    assert_eq!(payload["options"][0]["letter"], "A");
}

#[test]
fn text_evidence_rides_in_the_system_block() {
    // GitHub #240. The evidence used to lead the user payload, which made it
    // *first* without making it *shared*: the only tier a decision's sibling
    // can claim is a retained prefix, and a retained prefix is cut inside the
    // system block and nowhere else (`decide::messages_for` says why).
    let questions = prepared(JEV_CHOICE);
    let messages = messages_for(
        &Evidence::read(&OrderedValue::from_json(&json!("Help! My payouts have been failing for 3 days."))),
        &questions[0],
    );
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");

    let system = messages[0].content.text();
    assert!(
        system.starts_with(ignis_server::decide::DIRECT_SYSTEM),
        "the instruction leads, so it is the same bytes for every state: {system}"
    );
    let evidence: JsonValue = serde_json::from_str(
        system.strip_prefix(ignis_server::decide::DIRECT_SYSTEM).unwrap().trim(),
    )
    .expect("the evidence is the block's JSON tail");
    assert_eq!(evidence["evidence"], "Help! My payouts have been failing for 3 days.");

    // And the question is the user turn, which is this request's alone.
    let payload: JsonValue =
        serde_json::from_str(&messages[1].content.text()).expect("the payload is JSON");
    assert!(payload.get("evidence").is_none(), "not repeated: {payload}");
    assert_eq!(payload["criterion"], "Which team should handle this?");
    assert_eq!(payload["options"][1]["letter"], "B");
    assert_eq!(payload["options"][1]["description"], "Bugs, outages, integrations");
}

#[test]
fn two_questions_over_one_state_have_the_same_system_block() {
    // The property the fan-out rests on, at the seam that decides it: what
    // two questions share has to be a whole *prefix*, byte for byte, or the
    // page floor of the block is a page of two different prompts.
    let body = r#"{
      "state": "Help! My payouts have been failing for 3 days.",
      "questions": {
        "is_urgent": { "type": "noul", "instructions": "Urgent?" },
        "department": { "type": "choice", "instructions": "Which team?", "criteria": { "billing": null, "technical": null } }
      }
    }"#;
    let questions = prepared(body);
    let evidence = Evidence::read(&OrderedValue::from_json(&json!("Help! My payouts have been failing for 3 days.")));
    let first = messages_for(&evidence, &questions[0]);
    let second = messages_for(&evidence, &questions[1]);

    assert_eq!(
        first[0].content.text(),
        second[0].content.text(),
        "one state is one system block"
    );
    assert_ne!(
        first[1].content.text(),
        second[1].content.text(),
        "and the questions are still two different prompts"
    );
}

#[test]
fn an_image_state_stays_in_the_user_turn() {
    // Spec 04's acceptance 2 is **not met**, and this is where that is
    // recorded rather than forgotten: an image `state` does not go where
    // the retained prefix is cut, so a fan-out over one re-encodes it per
    // question.
    //
    // Not because it *cannot*. `check_content_parts` refuses media in a
    // system message (GitHub #175) but never runs on the decide path, so
    // what keeps the image in the user turn is a choice — see
    // `decide::messages_for` for the two things that argue for it. This
    // test pins the choice; it does not pretend to pin a law.
    let questions = prepared_value(json!({
        "state": "s",
        "questions": { "q": { "type": "choice", "instructions": "Which number?", "criteria": { "42": null, "47": null } } }
    }));
    let state = json!([{ "type": "image_url", "image_url": { "url": "https://example.test/a.png" } }]);
    let messages = messages_for(&Evidence::read(&OrderedValue::from_json(&state)), &questions[0]);

    assert_eq!(
        messages[0].content.text(),
        ignis_server::decide::DIRECT_SYSTEM,
        "the system block carries the instruction and nothing else"
    );
    let ignis_server::template::MessageContent::Parts(parts) = &messages[1].content else {
        panic!("the image rides in the user turn");
    };
    assert_eq!(parts[0].kind.as_deref(), Some("image_url"), "and leads it");

    // What the rest of the server would say about the other arrangement,
    // recorded so the choice is visible next to its cost: the chat and
    // responses routes refuse exactly this.
    let mut moved = messages.clone();
    moved[0].content = messages[1].content.clone();
    let rejection = ignis_server::template::check_content_parts(&moved, true)
        .expect_err("media in a system message is refused on the routes that check");
    assert_eq!(rejection.code, "invalid_media");
}

#[test]
fn a_structured_instruction_reaches_the_prompt_whole() {
    // Jev's `instructions` is `string | object | array`.
    let questions = prepared_value(json!({
        "state": "s",
        "questions": {
            "q": {
                "type": "noul",
                "instructions": { "ask": "Is it urgent?", "note": "consider the tone" }
            }
        }
    }));
    let text = messages_for(&Evidence::Json(OrderedValue::from_json(&json!("s"))), &questions[0]).remove(1).content.text();
    let payload: JsonValue = serde_json::from_str(&text).expect("JSON");
    assert_eq!(payload["criterion"]["ask"], "Is it urgent?");
}

// ── number, point and box: the wire rules (GitHub #242) ─────────────────

/// Prepare one question from raw JSON text, or the refusal it earned.
fn prepare_one_wire(body: &str) -> Result<Vec<PreparedQuestion>, Refusal> {
    prepare(&parse(body).questions, &alphabet(), &encoder, None)
}

fn program_body(kind: &str, extra: &str) -> String {
    format!(
        r#"{{"state":"s","questions":{{"q":{{"type":"{kind}","instructions":"where?"{extra}}}}}}}"#
    )
}

/// Acceptance 6: `digits` outside 1..=6 is refused, and the refusal names
/// the field.
#[test]
fn digits_outside_the_served_range_is_refused() {
    for digits in ["0", "7", "64"] {
        let refusal = prepare_one_wire(&program_body("number", &format!(r#","digits":{digits}"#)))
            .expect_err("a width this endpoint does not serve");
        assert_eq!(refusal.code, "digits_out_of_range", "{digits}: {}", refusal.message);
        assert!(
            refusal.message.contains("digits"),
            "and names the field: {}",
            refusal.message
        );
    }
    for digits in ["1", "3", "6"] {
        prepare_one_wire(&program_body("number", &format!(r#","digits":{digits}"#)))
            .unwrap_or_else(|e| panic!("{digits} digits is served: {}", e.message));
    }
}

/// The width the caller did not name is the width that was measured.
#[test]
fn a_program_without_digits_takes_the_measured_width() {
    let prepared = prepare_one_wire(&program_body("point", "")).expect("a point");
    assert_eq!(prepared[0].digits, ignis_server::numbers::DEFAULT_DIGITS);
    let plan = prepared[0].plan.as_ref().expect("a point carries a schedule");
    // Two axes of three digits, with the separator's tokens between them.
    assert_eq!(plan.axes.len(), 2);
    assert_eq!(plan.axes[0].digits.len(), 3);
    assert_eq!(plan.axes[1].digits.len(), 3);
}

/// A field this primitive cannot honour is refused, never dropped.
#[test]
fn a_field_the_primitive_cannot_honour_is_refused_not_ignored() {
    let on_a_readout = prepare_one_wire(
        r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"urgent?","digits":3}}}"#,
    )
    .expect_err("a readout has no digits");
    assert_eq!(on_a_readout.code, "digits_unsupported", "{}", on_a_readout.message);

    let on_a_program = prepare_one_wire(&program_body("number", r#","criteria":{"a":"b"}"#))
        .expect_err("a constrained decode declares no options");
    assert_eq!(on_a_program.code, "criteria_unsupported", "{}", on_a_program.message);
}

/// The system text a constrained decode is put under declares the shape and the scale,
/// and its user turn carries the instruction alone.
#[test]
fn a_constrained_questions_prompt_declares_its_shape_and_asks_the_instruction_alone() {
    let prepared = prepare_one_wire(&program_body("point", "")).expect("a point");
    let messages = messages_for(&Evidence::Json(OrderedValue::from_json(&json!("s"))), &prepared[0]);
    let system = messages[0].content.text();
    assert!(
        system.starts_with(&ignis_server::numbers::point_system(3)),
        "the measured point instruction leads the system block: {system}"
    );
    assert!(
        system.contains("\"evidence\""),
        "with the evidence after it, as every decision's is (GitHub #240)"
    );
    let ask: JsonValue =
        serde_json::from_str(&messages[1].content.text()).expect("the user turn is JSON");
    assert_eq!(ask["instruction"], "where?");
    assert!(
        ask.get("options").is_none(),
        "a constrained decode declares no options: the alphabet is forced, not listed"
    );
}

/// Each primitive's forced layout, spelled out where a reader can check it
/// against the finding.
#[test]
fn each_primitive_forces_the_json_shape_its_prompt_declared() {
    let ids = |text: &str| encoder(text).expect("the stand-in tokenizer encodes anything");
    for (kind, prefix, separators) in [
        ("number", "{\"value\":", vec![]),
        ("point", "{\"x\":", vec![",\"y\":"]),
        ("box", "{\"x0\":", vec![",\"y0\":", ",\"x1\":", ",\"y1\":"]),
    ] {
        let prepared = prepare_one_wire(&program_body(kind, r#","digits":2"#))
            .unwrap_or_else(|e| panic!("{kind}: {}", e.message));
        let plan = prepared[0].plan.as_ref().expect("a schedule");
        assert_eq!(plan.prefix, ids(prefix), "{kind}'s opening literal is prompt");
        let forced: usize = separators.iter().map(|s| ids(s).len()).sum();
        let axes = separators.len() + 1;
        assert_eq!(
            plan.schedule.len(),
            axes * 2 + forced,
            "{kind}: two digits per axis plus every separator, one step per token"
        );
        for step in plan.schedule.steps() {
            assert!(
                step.len() == 10 || step.len() == 1,
                "{kind}: a step is the ten digits or one forced token"
            );
        }
    }
}

/// GitHub #263: a head `box` is read in a point's pass — the point's system
/// text and forced `{"x":`, the prompt the head set was chosen and measured
/// on — while a chain box keeps the box's own.
#[test]
fn a_head_box_is_put_under_the_points_prompt_and_a_chain_box_under_its_own() {
    let calibration = ignis_core::pointing::calibrated_artifacts()
        .next()
        .and_then(ignis_core::pointing::calibration)
        .expect("the served artifact is calibrated");
    let body = |method: &str| {
        format!(
            r#"{{"state":"s","questions":{{"q":{{"type":"box","instructions":"the button","method":"{method}"}}}}}}"#
        )
    };
    let head = prepare(&parse(&body("head")).questions, &alphabet(), &encoder, Some(calibration))
        .expect("a head box prepares on a load with a head set");
    let chain = prepare(&parse(&body("chain")).questions, &alphabet(), &encoder, Some(calibration))
        .expect("a chain box prepares");
    let system = |question: &PreparedQuestion| {
        messages_for(&Evidence::Json(OrderedValue::from_json(&json!("s"))), question)[0].content.text()
    };
    assert_eq!(head[0].kind, QuestionKind::Box);
    assert_eq!(head[0].prompt_kind(), QuestionKind::Point);
    assert!(system(&head[0]).starts_with(&ignis_server::numbers::point_system(3)), "{}", system(&head[0]));
    assert_eq!(head[0].plan.as_ref().expect("a plan").prefix, encoder("{\"x\":").unwrap());
    assert_eq!(chain[0].prompt_kind(), QuestionKind::Box);
    assert!(system(&chain[0]).starts_with(&ignis_server::numbers::box_system(3)), "{}", system(&chain[0]));
    assert_eq!(chain[0].plan.as_ref().expect("a plan").prefix, encoder("{\"x0\":").unwrap());
}

/// GitHub #263: what a load says about `point` and `box`, for every kind of
/// calibration — the branches `main.rs` logs and no CPU test can load.
#[test]
fn a_load_says_how_point_and_box_will_be_answered() {
    use ignis_server::decide::load_methods;
    let served = ignis_core::pointing::calibrated_artifacts()
        .next()
        .and_then(ignis_core::pointing::calibration)
        .expect("the served artifact is calibrated");
    let head_only = ignis_core::pointing::Calibration { set: None, ..served };
    let said = |calibration, vision| {
        let m = load_methods(calibration, vision);
        (m.point, m.box_methods, m.box_default)
    };
    // Spec 14 § Acceptance 6: the head box by name alone, the chain by default.
    let default = "chain";
    assert_eq!(said(Some(served), true), ("head_set", "chain,head", default));
    assert_eq!(said(Some(head_only), true), ("head", "chain", "chain"));
    assert_eq!(said(None, true), ("chain", "chain", "chain"));
    for calibration in [Some(served), Some(head_only), None] {
        assert_eq!(said(calibration, false), ("none", "none", "none"), "no vision, no image to answer on");
    }
    // The 27B's heads answer every image: the load names no size.
    let m = load_methods(Some(served), true);
    assert_eq!((m.point_cells, m.point_largest_cells, m.box_cells), (None, None, None));
}

/// GitHub #1011: a Qwen4-35B-A3B file's load says its heads answer a `point`
/// from its size to the largest image measured, in image cells, and that a
/// `box` is the chain's, its box field set or not: the field moves only a
/// box the calibration serves.
#[test]
fn a_qwen4_load_names_the_size_its_heads_answer_from() {
    use ignis_server::decide::load_methods;
    let trellis = ignis_core::pointing::calibrated_artifacts()
        .filter_map(ignis_core::pointing::calibration)
        .find(|calibration| calibration.unread == ignis_core::pointing::UnreadKeys::NoMass)
        .expect("a Qwen4-35B-A3B file is calibrated");
    let m = load_methods(Some(trellis), true);
    assert_eq!((m.point, m.box_methods, m.box_default), ("head_set", "chain", "chain"));
    assert_eq!((m.point_cells, m.point_largest_cells, m.box_cells), (trellis.point_served.and_then(|s| s.default_cells), Some(16_384), None));
    assert!(m.summary.contains("image cells") && m.summary.contains("digit chain"), "{}", m.summary);
    // GitHub #1027: and from which smaller image it is enlarged to that size.
    assert_eq!(m.point_enlarge_cells, Some(2_304));
    assert!(m.summary.contains("enlarged"), "{}", m.summary);
    let off = load_methods(Some(trellis.with_point_enlarge_cells(Some(6_400)).expect("over the floor")), true);
    assert_eq!(off.point_enlarge_cells, None);
    assert!(!off.summary.contains("enlarged"), "{}", off.summary);
    let boxed = load_methods(Some(trellis.with_head_cells(None, Some(9_216)).expect("nothing to bound")), true);
    assert_eq!((boxed.box_methods, boxed.box_default, boxed.box_cells), ("chain", "chain", None));
}

// ── the scalar (GitHub #255, spec 10) ────────────────────────────────────

fn scalar_body(extra: &str) -> String {
    format!(
        r#"{{"state":"s","questions":{{"q":{{"type":"scalar","instructions":"how much?"{extra}}}}}}}"#
    )
}

/// A caller who does not know the magnitude writes nothing, and gets a
/// ceiling wide enough not to have to (spec 10).
#[test]
fn a_scalar_needs_no_width_from_its_caller() {
    let prepared = prepare_one_wire(&scalar_body("")).expect("a bare scalar is legal");
    let question = &prepared[0];
    assert_eq!(question.digits, ignis_server::scalar::DEFAULT_DIGITS);
    // The default is not the maximum: saying nothing is "I do not know the
    // magnitude", not "give me the widest run you serve".
    assert!(
        ignis_server::scalar::DEFAULT_DIGITS < ignis_server::scalar::DIGITS.end - 1,
        "a caller who needs more than the default must have somewhere to go"
    );
    assert!(question.plan.is_none(), "a scalar has no axis layout");
    let plan = question.scalar.as_ref().expect("its own plan");
    assert_eq!(plan.prefix, encoder(ignis_server::scalar::PREFIX).expect("the opening"));
    assert!(plan.schedule.terminator().is_some(), "the run can close itself");
    assert!(question.options.is_empty(), "a scalar names no options");
}

/// The first step opens a number and the rest may close it — the difference
/// between `{"value":-3.5}` and `{"value":.}`.
#[test]
fn the_terminator_and_the_point_are_not_permitted_where_they_make_nonsense() {
    let prepared = prepare_one_wire(&scalar_body(r#","digits":3"#)).expect("a scalar");
    let plan = prepared[0].scalar.as_ref().expect("a plan");
    let end = plan.schedule.terminator().expect("a terminator");
    let opening = plan.schedule.step(0).expect("a first step");
    assert!(!opening.contains(&end), "a number cannot be nothing at all");
    let rest = plan.schedule.step(1).expect("a second step");
    assert!(rest.contains(&end), "and it can end after one digit");
    assert_eq!(
        opening.len(),
        11,
        "ten digits and a sign: {opening:?}"
    );
    assert_eq!(rest.len(), 12, "ten digits, a point and the brace: {rest:?}");
}

/// A field this primitive cannot honour is refused, never dropped — the
/// same policy `digits` has everywhere else.
#[test]
fn a_scalar_declares_no_options_and_says_so() {
    let refusal = prepare_one_wire(&scalar_body(r#","criteria":{"a":"b"}"#))
        .expect_err("a scalar forces an alphabet");
    assert_eq!(refusal.code, "criteria_unsupported", "{}", refusal.message);

    let wide = prepare_one_wire(&scalar_body(r#","digits":16"#))
        .expect_err("sixteen digits is past what an f64 carries exactly");
    assert_eq!(wide.code, "digits_out_of_range", "{}", wide.message);
    assert!(wide.message.contains("ceiling"), "{}", wide.message);
}

/// A ceiling is not a field, so it is not bounded like one: every width a
/// `number` refuses past its own six is legal here, and the schedule grows
/// with it while the spend does not.
#[test]
fn a_scalar_is_allowed_ceilings_a_number_refuses_as_widths() {
    for digits in (ignis_server::numbers::DIGITS.end)..ignis_server::scalar::DIGITS.end {
        let body = scalar_body(&format!(r#","digits":{digits}"#));
        let prepared = prepare_one_wire(&body).unwrap_or_else(|e| panic!("{digits}: {}", e.message));
        let plan = prepared[0].scalar.as_ref().expect("a plan");
        // The sign, the point and the brace, on top of the digits allowed.
        assert_eq!(plan.schedule.len(), digits as usize + 3, "{digits}");
        assert!(plan.schedule.terminator().is_some(), "{digits}: it can still close itself");
    }
}

/// The prompt is the scalar's own: it declares a maximum and asks the model
/// to close, and it must not carry #254's padding clause, which would tell
/// the model to fill the very field the terminator exists to avoid.
#[test]
fn a_scalar_is_put_under_its_own_system_text() {
    let prepared = prepare_one_wire(&scalar_body(r#","digits":4"#)).expect("a scalar");
    let state = Evidence::Json(OrderedValue::String("s".to_owned()));
    let messages = messages_for(&state, &prepared[0]);
    let system = match &messages[0].content {
        ignis_server::template::MessageContent::Text(text) => text.clone(),
        other => panic!("a system message is text: {other:?}"),
    };
    assert!(system.contains("at most 4 digits"), "{system}");
    assert!(system.contains("close the object"), "{system}");
    assert!(!system.contains("padded on the left"), "{system}");
}

/// A terminated run is the number before the brace, and the brace is not a
/// digit (acceptance 1 and 5).
#[test]
fn a_scalar_answers_with_what_it_wrote_and_how_sure_it_was() {
    let prepared = prepare_one_wire(&scalar_body(r#","digits":4"#)).expect("a scalar");
    let plan = prepared[0].scalar.as_ref().expect("a plan");
    let ids = |text: &str| encoder(text).expect("the stand-in tokenizer encodes anything")[0];
    let draw = |text: &str, probability: f32| ignis_core::constrained::Draw {
        token: ids(text),
        probability,
        measured: None,
    };
    let drawn = [draw("3", 1.0), draw(".", 1.0), draw("5", 0.5), draw("}", 1.0)];
    let Answer::Scalar { value, text, uncertainty, digits, sign, undetermined } =
        constrained_answer_for(&prepared[0], &drawn, None)
    else {
        panic!("a scalar answers with a scalar");
    };
    assert_eq!(value, Some(3.5));
    assert_eq!(text.as_deref(), Some("3.5"));
    assert_eq!(digits.map(|digits| digits.len()), Some(2), "the point and the brace are not digits");
    // Half a unit of doubt one place after the point is 0.05, not 0.5.
    let uncertainty = uncertainty.expect("a value's uncertainty");
    assert!((uncertainty - 0.05).abs() < 1e-6, "{uncertainty}");
    assert_eq!(sign, None, "a positive run draws no sign");
    assert_eq!(undetermined, None, "a question that offered no \"no value\" carries none");
    let _ = plan;
}

/// A negative's sign is in its trace and in its uncertainty, and a positive
/// answer carries no `sign` at all (GitHub #670).
#[test]
fn a_negative_scalar_carries_its_sign_on_the_wire() {
    let prepared = prepare_one_wire(&scalar_body("")).expect("a scalar");
    let ids = |text: &str| encoder(text).expect("encodable")[0];
    let draw = |text: &str, probability: f32| ignis_core::constrained::Draw {
        token: ids(text),
        probability,
        measured: None,
    };
    // The stand-in tokenizer has no single ` -`, so the sign is `-`.
    let drawn = [draw("-", 0.5), draw("2", 1.0), draw("}", 1.0)];
    let answer = constrained_answer_for(&prepared[0], &drawn, None);
    let json = serde_json::to_value(&answer).expect("serializes");
    assert_eq!(json["value"], json!(-2.0), "{json}");
    assert_eq!(json["sign"], json!({"probability": 0.5}), "{json}");
    // Even odds on a sign that moves the answer by 4.
    assert_eq!(json["uncertainty"], json!(2.0), "{json}");

    let positive = constrained_answer_for(&prepared[0], &[draw("2", 1.0), draw("}", 1.0)], None);
    let json = serde_json::to_value(&positive).expect("serializes");
    assert!(json.get("sign").is_none(), "{json}");
}

/// The three ways a run ends, and the one that is an error (spec 10).
#[test]
fn only_a_run_the_engine_cut_short_is_an_error() {
    let prepared = prepare_one_wire(&scalar_body(r#","digits":1"#)).expect("a scalar");
    let ids = |text: &str| encoder(text).expect("encodable")[0];
    let draw = |text: &str| ignis_core::constrained::Draw { token: ids(text), probability: 1.0, measured: None };

    // Spent its schedule without closing. A well-formed answer could have
    // closed itself — the schedule has room for the sign, the point and the
    // brace — so this one wrote past its ceiling, and it is named as that
    // rather than as a number or as a cut-off run.
    let over = [draw("1"), draw("2"), draw("3"), draw("4")];
    let Answer::Error { code, .. } = constrained_answer_for(&prepared[0], &over, None) else {
        panic!("a one-digit question cannot answer 1234");
    };
    assert_eq!(code, "too_many_digits");

    // Stopped without closing and short: the engine cut it off.
    let Answer::Error { code, .. } = constrained_answer_for(&prepared[0], &[draw("1")], None)
    else {
        panic!("a cut-off run is an error");
    };
    assert_eq!(code, "run_cut_short");

    // Allowed by the schedule, not a number: refused and never repaired.
    let nonsense = [draw("3"), draw("."), draw("}")];
    let Answer::Error { code, .. } = constrained_answer_for(&prepared[0], &nonsense, None) else {
        panic!("`3.` is not a number");
    };
    assert_eq!(code, "malformed_scalar");
}

// ── the undetermined option (GitHub #998) ────────────────────────────────

/// A `noul`, a `choice` and a `score` over one text, `request` written at the
/// request's level and `field` inside each question (each empty for none).
fn undetermined_body(request: &str, field: &str) -> String {
    format!(
        r#"{{"state":"my payouts fail"{request},"questions":{{"urgent":{{"type":"noul","instructions":"Is it urgent?"{field}}},"team":{{"type":"choice","instructions":"Which team?","criteria":{{"billing":"Payments","technical":"Bugs"}}{field}}},"anger":{{"type":"score","instructions":"How angry?","criteria":["Calm","Angry"]{field}}}}}}}"#
    )
}

/// `body` prepared under the server's `settings`, the request's own
/// `undetermined` read from it as `serve` reads it.
fn prepared_under(body: &str, settings: &UndeterminedSettings<'_>) -> Result<Vec<PreparedQuestion>, Refusal> {
    let request = parse(body);
    let settings = UndeterminedSettings { request: request.undetermined.as_deref(), ..*settings };
    prepare_with(&request.questions, &alphabet(), &encoder, None, &settings)
}

/// [`undetermined_body`]'s evidence, as a text and as an image.
fn text_and_image() -> [Evidence; 2] {
    [
        Evidence::read(&OrderedValue::from_json(&json!("my payouts fail"))),
        Evidence::read(&OrderedValue::from_json(
            &json!([{ "type": "image_url", "image_url": { "url": "https://example.test/a.png" } }]),
        )),
    ]
}

/// The ask of one question's prompt — the user turn's text over a text, its
/// last part over an image — after checking the system message is the one
/// that evidence is put under.
fn ask_of(evidence: &Evidence, question: &PreparedQuestion) -> String {
    let messages = messages_for(evidence, question);
    assert_eq!(messages.len(), 2);
    let system = ignis_server::decide::DIRECT_SYSTEM;
    match &messages[1].content {
        ignis_server::template::MessageContent::Parts(parts) => {
            assert_eq!(messages[0].content.text(), system, "over an image the instruction alone");
            assert_eq!(parts.len(), 2, "the image, then the ask");
            parts[1].text.clone().expect("the ask is text")
        }
        content => {
            assert_eq!(
                messages[0].content.text(),
                format!("{system}\n\n{}", r#"{"evidence":"my payouts fail"}"#),
                "over a text the instruction and the evidence"
            );
            content.text()
        }
    }
}

/// The user turns [`undetermined_body`]'s three questions were served with
/// before the undetermined option existed, written out.
const TODAYS_ASKS: [&str; 3] = [
    r#"{"criterion":"Is it urgent?","options":[{"description":"Yes","letter":"A"},{"description":"No","letter":"B"}]}"#,
    r#"{"criterion":"Which team?","options":[{"description":"Payments","letter":"A"},{"description":"Bugs","letter":"B"}]}"#,
    r#"{"criterion":"How angry?","options":[{"description":"Calm","letter":"A"},{"description":"Angry","letter":"B"}]}"#,
];

/// Their answers to a readout that puts everything on the first option, as
/// they were served, written out.
const TODAYS_ANSWERS: [&str; 3] = [
    r#"{"type":"noul","noul":1.0}"#,
    r#"{"type":"choice","choice":"billing","probabilities":{"billing":1.0,"technical":0.0},"confidence":1.0}"#,
    r#"{"type":"score","score":0.0,"legend":{"0":"Calm","1":"Angry"},"probabilities":{"0":1.0,"1":0.0},"confidence":1.0}"#,
];

/// GitHub #998: under `off` — on each question, on the request over a server
/// whose default is `hidden`, or unset while the default is `off` — the
/// prompt, the answer tokens and the answer are the ones served before the
/// option existed, byte for byte, over a text and over an image. The 27B's
/// gates rest on these bytes.
#[test]
fn under_off_and_unset_while_the_default_is_off_a_readout_is_todays_prompt_and_answer_byte_for_byte() {
    let hidden_default = UndeterminedSettings { default: Undetermined::Hidden, ..UndeterminedSettings::OFF };
    for (how, body, settings) in [
        ("unset, the default off", undetermined_body("", ""), UndeterminedSettings::OFF),
        ("off on each question", undetermined_body("", r#","undetermined":"off""#), hidden_default),
        ("off on the request", undetermined_body(r#","undetermined":"off""#, ""), hidden_default),
    ] {
        let questions = prepared_under(&body, &settings).expect(how);
        assert_eq!(questions.len(), 3);
        for (slot, question) in questions.iter().enumerate() {
            assert!(question.undetermined.is_none(), "{how}: {}", question.id);
            let labels: Vec<&str> = question.answers.iter().map(|answer| answer.label.as_str()).collect();
            assert_eq!(labels, ["A", "B"], "{how}: {}", question.id);
            for evidence in text_and_image() {
                assert_eq!(ask_of(&evidence, question), TODAYS_ASKS[slot], "{how}: {}", question.id);
            }
            let answer = answer_for(question, &readout(&[0.0, f32::NEG_INFINITY]));
            assert_eq!(serde_json::to_string(&answer).unwrap(), TODAYS_ANSWERS[slot], "{how}: {}", question.id);
        }
    }
    // `prepare`, which every caller before the option used, is `off` too.
    let questions = prepare(&parse(&undetermined_body("", "")).questions, &alphabet(), &encoder, None).unwrap();
    assert!(questions.iter().all(|question| question.undetermined.is_none()));
}

/// GitHub #998: under `hidden` or `answer` the prompt declares one more
/// option, after the declared ones and in their shape, worded as the server
/// says, on the label after theirs, a token of its own; the declared options
/// keep their labels, over a text and over an image.
#[test]
fn under_hidden_or_answer_the_prompt_declares_one_more_option_with_an_answer_token_of_its_own() {
    let asks = [
        r#"{"criterion":"Is it urgent?","options":[{"description":"Yes","letter":"A"},{"description":"No","letter":"B"},{"description":"Not settled by what is given","letter":"C"}]}"#,
        r#"{"criterion":"Which team?","options":[{"description":"Payments","letter":"A"},{"description":"Bugs","letter":"B"},{"description":"Not settled by what is given","letter":"C"}]}"#,
        r#"{"criterion":"How angry?","options":[{"description":"Calm","letter":"A"},{"description":"Angry","letter":"B"},{"description":"Not settled by what is given","letter":"C"}]}"#,
    ];
    let settings = UndeterminedSettings { wording: "Not settled by what is given", ..UndeterminedSettings::OFF };
    for setting in [Undetermined::Hidden, Undetermined::Answer] {
        let body = undetermined_body(&format!(r#","undetermined":"{}""#, setting.as_str()), "");
        let questions = prepared_under(&body, &settings).expect("a valid request");
        for (slot, question) in questions.iter().enumerate() {
            let option = question.undetermined.as_ref().expect("the option is carried");
            assert_eq!(option.setting, setting);
            assert_eq!(option.answer.label, "C", "the label after the declared options'");
            assert!(question.answers.iter().all(|answer| answer.id != option.answer.id), "a token of its own");
            let labels: Vec<&str> = question.answers.iter().map(|answer| answer.label.as_str()).collect();
            assert_eq!(labels, ["A", "B"], "the declared options keep their labels");
            for evidence in text_and_image() {
                assert_eq!(ask_of(&evidence, question), asks[slot], "{setting:?}: {}", question.id);
            }
        }
    }
}

/// GitHub #998: under `hidden` the declared options' probabilities are
/// shares of the whole, the undetermined option's share beside them, and the
/// option never wins a `choice`; under `answer` it may, and a `choice` it
/// wins chooses none, while a `noul` and a `score` read as under `hidden`.
#[test]
fn the_answer_is_shares_of_the_whole_and_carries_the_undetermined_share() {
    let close = |value: &JsonValue, expected: f64| {
        let value = value.as_f64().unwrap_or_else(|| panic!("a number: {value}"));
        (value - expected).abs() < 1e-6
    };
    let under = |setting: &str| {
        prepared_under(&undetermined_body("", &format!(r#","undetermined":"{setting}""#)), &UndeterminedSettings::OFF)
            .expect("a valid request")
    };
    let json = |question: &PreparedQuestion, readout: &ignis_core::decision::Readout| {
        serde_json::to_value(answer_for(question, readout)).unwrap()
    };
    // The undetermined option holds the largest share.
    let undecided = readout_of(&[0.2, 0.1, 0.7]);
    for setting in ["hidden", "answer"] {
        let questions = under(setting);
        let noul = json(&questions[0], &undecided);
        assert!(close(&noul["noul"], 0.2) && close(&noul["undetermined"], 0.7), "{setting}: {noul}");
        assert_eq!(noul.as_object().unwrap().len(), 3, "{setting}: {noul}");

        let score = json(&questions[2], &undecided);
        assert!(close(&score["probabilities"]["0"], 0.2) && close(&score["probabilities"]["1"], 0.1), "{setting}: {score}");
        assert!(close(&score["undetermined"], 0.7), "{setting}: {score}");
        assert!(close(&score["score"], 1.0 / 3.0), "the levels alone, 0.2 against 0.1: {score}");

        let choice = json(&questions[1], &undecided);
        assert!(close(&choice["probabilities"]["billing"], 0.2) && close(&choice["probabilities"]["technical"], 0.1), "{setting}: {choice}");
        assert!(close(&choice["undetermined"], 0.7), "{setting}: {choice}");
        match setting {
            "hidden" => {
                assert_eq!(choice["choice"], "billing", "the option never wins: {choice}");
                assert!(close(&choice["confidence"], 0.2), "the winner's share of the whole: {choice}");
            }
            _ => {
                assert_eq!(choice["choice"], JsonValue::Null, "no option chosen: {choice}");
                assert!(close(&choice["confidence"], 0.7), "the winner is the option: {choice}");
            }
        }
    }
    // Under `answer` a declared option that holds the largest share wins.
    let settled = json(&under("answer")[1], &readout_of(&[0.6, 0.1, 0.3]));
    assert_eq!(settled["choice"], "billing", "{settled}");
    assert!(close(&settled["confidence"], 0.6) && close(&settled["undetermined"], 0.3), "{settled}");
}

/// GitHub #998: a `score`'s value and its confidence are read on its levels
/// alone — Jev's own 1.6 for 0.05, 0.3 and 0.65 — whether the undetermined
/// option took a tenth of the whole or most of it.
#[test]
fn a_scores_value_is_the_same_whatever_the_undetermined_share() {
    let body = r#"{"state":"s","questions":{"frustration":{"type":"score","instructions":"How frustrated?","criteria":["Calm","Frustrated","Very angry"],"undetermined":"hidden"}}}"#;
    let questions = prepared(body);
    let levels = [0.05, 0.3, 0.65];
    let answers: Vec<JsonValue> = [0.1, 0.8]
        .iter()
        .map(|&share| {
            let mut shares: Vec<f64> = levels.iter().map(|level| level * (1.0 - share)).collect();
            shares.push(share);
            serde_json::to_value(answer_for(&questions[0], &readout_of(&shares))).unwrap()
        })
        .collect();
    for (answer, share) in answers.iter().zip([0.1, 0.8]) {
        let score = answer["score"].as_f64().unwrap();
        assert!((score - 1.6).abs() < 1e-6, "{answer}");
        assert!((answer["undetermined"].as_f64().unwrap() - share).abs() < 1e-6, "{answer}");
        let sum: f64 = answer["probabilities"].as_object().unwrap().values().map(|p| p.as_f64().unwrap()).sum();
        assert!((sum - (1.0 - share)).abs() < 1e-6, "shares of the whole: {answer}");
    }
    let confidence = |answer: &JsonValue| answer["confidence"].as_f64().unwrap();
    assert!((confidence(&answers[0]) - confidence(&answers[1])).abs() < 1e-6, "{answers:?}");
    assert!((confidence(&answers[0]) - score_confidence(&levels)).abs() < 1e-6, "{answers:?}");
}

/// GitHub #998: a question's `undetermined` wins over the request's, and the
/// request's over the server's; a `locate` takes neither the request's nor the
/// server's, and since GitHub #1001 a constrained decode takes both.
#[test]
fn a_questions_undetermined_wins_over_the_requests_and_the_requests_over_the_servers() {
    use Undetermined::Hidden;
    let carried = |body: &str, settings: &UndeterminedSettings<'_>| -> Vec<Option<Undetermined>> {
        let questions = prepared_under(body, settings).expect("a valid request");
        questions.iter().map(|question| question.undetermined.as_ref().map(|option| option.setting)).collect()
    };
    let hidden_default = UndeterminedSettings { default: Hidden, no_value: Some(NULL), ..UndeterminedSettings::OFF };
    assert_eq!(carried(&undetermined_body("", ""), &hidden_default), [Some(Hidden); 3], "the server's");
    assert_eq!(carried(&undetermined_body(r#","undetermined":"answer""#, ""), &hidden_default), [Some(Undetermined::Answer); 3], "the request's");
    let body = r#"{"state":"s","undetermined":"hidden","questions":{
        "a":{"type":"noul","instructions":"Is it?","undetermined":"off"},
        "b":{"type":"noul","instructions":"Is it?"},
        "c":{"type":"choice","instructions":"Which?","criteria":{"x":null,"y":null},"undetermined":"answer"}}}"#;
    assert_eq!(carried(body, &UndeterminedSettings::OFF), [None, Some(Hidden), Some(Undetermined::Answer)], "each question's");
    let others = r#"{"state":"s","questions":{"n":{"type":"number","instructions":"How many?"},"l":{"type":"locate","instructions":"Which line?"}}}"#;
    assert_eq!(carried(others, &hidden_default), [Some(Hidden), None], "the server's default reaches the number, not the locate");
    let off = r#"{"state":"s","undetermined":"off","questions":{"n":{"type":"number","instructions":"How many?","undetermined":"off"}}}"#;
    assert_eq!(carried(off, &hidden_default), [None], "`off` on a number is honoured");
    let request = r#"{"state":"s","undetermined":"answer","questions":{"n":{"type":"number","instructions":"How many?"},"s":{"type":"scalar","instructions":"How much?","undetermined":"hidden"}}}"#;
    assert_eq!(carried(request, &UndeterminedSettings { no_value: Some(NULL), ..UndeterminedSettings::OFF }), [Some(Undetermined::Answer), Some(Hidden)], "the request's, and the question's over it");
    let split = UndeterminedSettings { default: Hidden, ..UndeterminedSettings::OFF };
    assert_eq!(carried(others, &split), [None, None], "on a load that cannot spell \"no value\", the server's default reaches no constrained decode");
}

/// GitHub #998: an `undetermined` this endpoint does not know is refused by
/// name, on the request or on a question, naming the three values; so is the
/// field on a `locate`, which keeps its own not-found. GitHub #1001: `hidden`
/// or `answer` asked of a `number`, `scalar`, `point` or `box` — by the
/// question or by the request — on a load whose tokenizer splits "null" is
/// refused by its own name.
#[test]
fn an_unknown_undetermined_or_one_a_question_cannot_honour_is_refused_by_name() {
    for (what, body, code) in [
        ("unknown on the request", r#"{"state":"s","undetermined":"maybe","questions":{"q":{"type":"noul","instructions":"Is it?"}}}"#, "undetermined_unknown"),
        ("unknown on the request of a locate", r#"{"state":"s","undetermined":"maybe","questions":{"q":{"type":"locate","instructions":"Which line?"}}}"#, "undetermined_unknown"),
        ("unknown on a question", r#"{"state":"s","questions":{"q":{"type":"choice","instructions":"Which?","criteria":{"x":null},"undetermined":"Hidden"}}}"#, "undetermined_unknown"),
        ("off on a locate", r#"{"state":"s","questions":{"q":{"type":"locate","instructions":"Which line?","undetermined":"off"}}}"#, "undetermined_unsupported"),
        ("hidden on a number, \"null\" split", r#"{"state":"s","questions":{"q":{"type":"number","instructions":"How many?","undetermined":"hidden"}}}"#, "undetermined_unnameable"),
        ("answer on a scalar, \"null\" split", r#"{"state":"s","questions":{"q":{"type":"scalar","instructions":"How much?","undetermined":"answer"}}}"#, "undetermined_unnameable"),
        ("the request's on a point, \"null\" split", r#"{"state":"s","undetermined":"hidden","questions":{"q":{"type":"point","instructions":"The button"}}}"#, "undetermined_unnameable"),
        ("the request's on a box, \"null\" split", r#"{"state":"s","undetermined":"answer","questions":{"q":{"type":"box","instructions":"The button"}}}"#, "undetermined_unnameable"),
    ] {
        let refusal = prepared_under(body, &UndeterminedSettings::OFF).expect_err(what);
        assert_eq!(refusal.code, code, "{what}: {}", refusal.message);
        if code == "undetermined_unknown" {
            for value in ["\"hidden\"", "\"answer\"", "\"off\""] {
                assert!(refusal.message.contains(value), "{what}: {}", refusal.message);
            }
        }
    }
}

// ── "no value" on a constrained decode (GitHub #1001) ────────────────────

/// "null" as a load that spells it as one token gives it: an id no
/// character of [`encoder`] takes.
const NULL: TokenId = 2_000_000;

/// A load that can spell "null", its default `default`, the option worded
/// as these tests word it.
fn null_settings(default: Undetermined) -> UndeterminedSettings<'static> {
    UndeterminedSettings { default, no_value: Some(NULL), wording: "Not settled by what is given", ..UndeterminedSettings::OFF }
}

/// One question of each constrained kind over the text "s", `field` inside
/// each (empty for none): a `number`, a `scalar`, a `point`, a `box`.
fn constrained_body(field: &str) -> String {
    format!(
        r#"{{"state":"s","questions":{{"n":{{"type":"number","instructions":"How many?"{field}}},"v":{{"type":"scalar","instructions":"How much?"{field}}},"p":{{"type":"point","instructions":"The button"{field}}},"b":{{"type":"box","instructions":"The button"{field}}}}}}}"#
    )
}

/// The system message `question` is put under over the text "s".
fn system_of(question: &PreparedQuestion) -> String {
    messages_for(&Evidence::Json(OrderedValue::from_json(&json!("s"))), question)[0].content.text()
}

/// The schedule [`constrained_body`]'s question `slot` runs under, as the
/// plans build it with no option.
fn todays_schedule(slot: usize) -> ignis_core::constrained::Schedule {
    use ignis_server::numbers::{BOX_LAYOUT, NUMBER_LAYOUT, POINT_LAYOUT, plan};
    match slot {
        0 => plan(NUMBER_LAYOUT, 3, &encoder).expect("a number's plan").schedule,
        1 => ignis_server::scalar::plan(ignis_server::scalar::DEFAULT_DIGITS, &encoder).expect("a scalar's plan").schedule,
        2 => plan(POINT_LAYOUT, 3, &encoder).expect("a point's plan").schedule,
        _ => plan(BOX_LAYOUT, 3, &encoder).expect("a box's plan").schedule,
    }
}

fn schedule_of(question: &PreparedQuestion) -> &ignis_core::constrained::Schedule {
    match (&question.plan, &question.scalar) {
        (Some(plan), _) => &plan.schedule,
        (None, Some(plan)) => &plan.schedule,
        (None, None) => panic!("{} is a constrained decode", question.id),
    }
}

/// A digit's draw under [`encoder`], with no share measured.
fn digit(digit: u32, probability: f32) -> ignis_core::constrained::Draw {
    ignis_core::constrained::Draw { token: encoder(&digit.to_string()).expect("a digit")[0], probability, measured: None }
}

/// GitHub #1001: under `off` — on each question, on the request over a
/// server whose default is `hidden` or `answer`, or unset while the default
/// is `off` — a `number`, a `scalar`, a `point` and a `box` are put under
/// today's system text and today's schedule, byte for byte, and answer
/// today's bytes. The 27B's gates rest on them.
#[test]
fn under_off_a_constrained_decode_is_todays_prompt_schedule_and_answer_byte_for_byte() {
    let todays_texts = [
        ignis_server::numbers::number_system(3),
        ignis_server::scalar::scalar_system(ignis_server::scalar::DEFAULT_DIGITS),
        ignis_server::numbers::point_system(3),
        ignis_server::numbers::box_system(3),
    ];
    for (how, body, settings) in [
        ("unset, the default off", constrained_body(""), null_settings(Undetermined::Off)),
        ("off on each question", constrained_body(r#","undetermined":"off""#), null_settings(Undetermined::Hidden)),
        (
            "off on the request",
            constrained_body("").replace(r#""questions""#, r#""undetermined":"off","questions""#),
            null_settings(Undetermined::Answer),
        ),
    ] {
        let questions = prepared_under(&body, &settings).expect(how);
        for (slot, question) in questions.iter().enumerate() {
            assert!(question.undetermined.is_none(), "{how}: {}", question.id);
            assert_eq!(system_of(question), format!("{}\n\n{{\"evidence\":\"s\"}}", todays_texts[slot]), "{how}: {}", question.id);
            assert_eq!(schedule_of(question), &todays_schedule(slot), "{how}: {}", question.id);
        }
        let number = constrained_answer_for(&questions[0], &[digit(0, 1.0), digit(4, 0.5), digit(2, 0.75)], None);
        assert_eq!(
            serde_json::to_string(&number).unwrap(),
            r#"{"type":"number","number":42,"uncertainty":5.25,"digits":[{"digit":0,"probability":1.0},{"digit":4,"probability":0.5},{"digit":2,"probability":0.75}]}"#,
            "{how}"
        );
        let mut drawn = vec![digit(1, 1.0), digit(2, 1.0), digit(3, 1.0)];
        drawn.extend(encoder(",\"y\":").unwrap().into_iter().map(|token| ignis_core::constrained::Draw { token, probability: 1.0, measured: None }));
        drawn.extend([digit(4, 1.0), digit(5, 1.0), digit(6, 0.5)]);
        let point = constrained_answer_for(&questions[2], &drawn, Some((999, 999)));
        assert_eq!(
            serde_json::to_string(&point).unwrap(),
            r#"{"type":"point","method":"chain","pixels":{"x":123,"y":456},"normalized":{"x":123,"y":456},"uncertainty":{"x":0.0,"y":0.5},"digits":{"x":[{"digit":1,"probability":1.0},{"digit":2,"probability":1.0},{"digit":3,"probability":1.0}],"y":[{"digit":4,"probability":1.0},{"digit":5,"probability":1.0},{"digit":6,"probability":0.5}]}}"#,
            "{how}"
        );
    }
}

/// GitHub #1001: under `hidden` or `answer` the system text offers "no
/// value" in the server's `decide.no_value_wording`, the same text for every
/// kind, not the option's wording, which lists one more option and a
/// constrained decode lists none: `{null}` is the answer's own object with
/// no value, `{form}` the kind's own sentence giving the reply's form, and a
/// text without `{form}` follows that sentence. The first step measures
/// "null": beside the step's set under `hidden`, inside it under `answer`,
/// every other step today's.
#[test]
fn under_hidden_or_answer_a_constrained_decodes_first_step_offers_no_value() {
    let after = "If it is not given, reply with {null} instead.";
    let after_texts = [
        r#"Apply the supplied instruction to the supplied evidence and answer with a single whole number from 0 to 999. Reply with only a JSON object of the form {"value":NNN}, three digits, right-aligned and padded on the left with zeros. If it is not given, reply with {"value":null} instead."#.to_owned(),
        r#"Apply the supplied instruction to the supplied evidence and answer with a single number, which may have a decimal part and may be negative. Reply with only a JSON object of the form {"value":N}, using at most 8 digits, and close the object as soon as the number is complete. If it is not given, reply with {"value":null} instead."#.to_owned(),
        format!(r#"{} If it is not given, reply with {{"x":null}} instead."#, ignis_server::numbers::point_system(3)),
        format!(r#"{} If it is not given, reply with {{"x0":null}} instead."#, ignis_server::numbers::box_system(3)),
    ];
    let around = "If it is not given, reply with {null}. Otherwise: {form} That is all.";
    let around_texts = [
        r#"Apply the supplied instruction to the supplied evidence and answer with a single whole number from 0 to 999. If it is not given, reply with {"value":null}. Otherwise: Reply with only a JSON object of the form {"value":NNN}, three digits, right-aligned and padded on the left with zeros. That is all."#.to_owned(),
        r#"Apply the supplied instruction to the supplied evidence and answer with a single number, which may have a decimal part and may be negative. If it is not given, reply with {"value":null}. Otherwise: Reply with only a JSON object of the form {"value":N}, using at most 8 digits, and close the object as soon as the number is complete. That is all."#.to_owned(),
        r#"You are given a screenshot and an instruction. Answer with the position on the screen the instruction refers to. Use a 0-999 scale on each axis, where x=0 is the left edge, x=999 the right edge, y=0 the top edge and y=999 the bottom edge. If it is not given, reply with {"x":null}. Otherwise: Reply with only a JSON object of the form {"x":NNN,"y":NNN}, three digits each. That is all."#.to_owned(),
        r#"You are given a screenshot and an instruction. Answer with the bounding box on the screen the instruction refers to. Use a 0-999 scale on each axis, where x=0 is the left edge, x=999 the right edge, y=0 the top edge and y=999 the bottom edge. If it is not given, reply with {"x0":null}. Otherwise: Reply with only a JSON object of the form {"x0":NNN,"y0":NNN,"x1":NNN,"y1":NNN}, where (x0,y0) is the top-left corner and (x1,y1) the bottom-right, three digits each. That is all."#.to_owned(),
    ];
    // An empty text says nothing of it: the kind's own text, the option
    // measured all the same.
    let silent_texts = [
        ignis_server::numbers::number_system(3),
        ignis_server::scalar::scalar_system(ignis_server::scalar::DEFAULT_DIGITS),
        ignis_server::numbers::point_system(3),
        ignis_server::numbers::box_system(3),
    ];
    let cases = [(after, &after_texts), (around, &around_texts), ("", &silent_texts)]
        .into_iter()
        .flat_map(|(wording, offered)| [Undetermined::Hidden, Undetermined::Answer].map(move |setting| (wording, offered, setting)));
    for (wording, offered, setting) in cases {
        let body = constrained_body(&format!(r#","undetermined":"{}""#, setting.as_str()));
        let settings = UndeterminedSettings { no_value_wording: wording, ..null_settings(Undetermined::Off) };
        let questions = prepared_under(&body, &settings).expect("a valid request");
        for (slot, question) in questions.iter().enumerate() {
            let option = question.undetermined.as_ref().expect("the option is carried");
            assert_eq!((option.setting, option.answer.id), (setting, NULL), "{}", question.id);
            assert_eq!(system_of(question), format!("{}\n\n{{\"evidence\":\"s\"}}", offered[slot]), "{wording:?} {setting:?}: {}", question.id);
            let (schedule, today) = (schedule_of(question), todays_schedule(slot));
            let drawable = setting == Undetermined::Answer;
            assert_eq!(schedule.no_value(), Some(ignis_core::constrained::NoValue { token: NULL, drawable }), "{}", question.id);
            assert_eq!(schedule.len(), today.len(), "no step of its own: {}", question.id);
            let mut first = today.steps()[0].to_vec();
            if drawable {
                first.push(NULL);
            }
            assert_eq!(&schedule.steps()[0][..], &first[..], "{setting:?}: {}", question.id);
            assert_eq!(&schedule.steps()[1..], &today.steps()[1..], "every later step today's: {}", question.id);
        }
    }
}

/// GitHub #1001: a server that names no text of its own offers "no value"
/// in the measured one, after the reply's form and with nothing said of
/// zero, the prompt the finding chose among five
/// (`docs/findings/2026-12-22-a-constrained-decode-says-no-value.md`).
#[test]
fn the_default_no_value_text_is_the_measured_one() {
    let questions = prepared_under(&constrained_body(r#","undetermined":"hidden""#), &null_settings(Undetermined::Off)).expect("a valid request");
    assert_eq!(
        system_of(&questions[0]),
        "Apply the supplied instruction to the supplied evidence and answer with a single whole number from 0 to 999. Reply with only a JSON object of the form {\"value\":NNN}, three digits, right-aligned and padded on the left with zeros. If the evidence does not give the answer, reply with {\"value\":null} instead.\n\n{\"evidence\":\"s\"}"
    );
    assert_eq!(
        system_of(&questions[2]),
        "You are given a screenshot and an instruction. Answer with the position on the screen the instruction refers to. Use a 0-999 scale on each axis, where x=0 is the left edge, x=999 the right edge, y=0 the top edge and y=999 the bottom edge. Reply with only a JSON object of the form {\"x\":NNN,\"y\":NNN}, three digits each. If the evidence does not give the answer, reply with {\"x\":null} instead.\n\n{\"evidence\":\"s\"}"
    );
}

/// GitHub #1001: the answer carries "no value"'s share at the first step.
/// Under `hidden` the value and every digit are today's; under `answer` a
/// drawn digit's probability is its share of the digits alone, and a run
/// that drew "null" answers with no value — no number, no scalar, nothing
/// to point at — in one shape per kind. A run whose share did not come back
/// is the engine's fault, never a value read as if none was offered.
#[test]
fn a_constrained_answer_carries_no_values_share_and_under_answer_may_be_no_value() {
    let under = |setting: Undetermined| {
        prepared_under(&constrained_body(&format!(r#","undetermined":"{}""#, setting.as_str())), &null_settings(Undetermined::Off))
            .expect("a valid request")
    };
    let measured = |mut drawn: Vec<ignis_core::constrained::Draw>, share: f32| {
        drawn[0].measured = Some(share);
        drawn
    };
    let json = |answer: Answer| serde_json::to_string(&answer).unwrap();
    let hidden = under(Undetermined::Hidden);
    let drawn = measured(vec![digit(0, 1.0), digit(4, 0.5), digit(2, 0.75)], 0.25);
    assert_eq!(
        json(constrained_answer_for(&hidden[0], &drawn, None)),
        r#"{"type":"number","number":42,"uncertainty":5.25,"digits":[{"digit":0,"probability":1.0},{"digit":4,"probability":0.5},{"digit":2,"probability":0.75}],"undetermined":0.25}"#
    );
    let answer = under(Undetermined::Answer);
    let drawn = measured(vec![digit(1, 0.375), digit(4, 0.5), digit(2, 0.75)], 0.25);
    assert_eq!(
        json(constrained_answer_for(&answer[0], &drawn, None)),
        r#"{"type":"number","number":142,"uncertainty":55.25,"digits":[{"digit":1,"probability":0.5},{"digit":4,"probability":0.5},{"digit":2,"probability":0.75}],"undetermined":0.25}"#,
        "0.375 of a set that held 0.25 for null is half the digits'"
    );
    let null = [ignis_core::constrained::Draw { token: NULL, probability: 0.75, measured: Some(0.75) }];
    for (question, expected) in answer.iter().zip([
        r#"{"type":"number","number":null,"undetermined":0.75}"#,
        r#"{"type":"scalar","value":null,"undetermined":0.75}"#,
        r#"{"type":"point","method":"chain","pixels":null,"undetermined":0.75}"#,
        r#"{"type":"box","method":"chain","pixels":null,"undetermined":0.75}"#,
    ]) {
        assert_eq!(json(constrained_answer_for(question, &null, Some((999, 999)))), expected, "{}", question.id);
    }
    let unread = [digit(0, 1.0), digit(4, 0.5), digit(2, 0.75)];
    let Answer::Error { code, .. } = constrained_answer_for(&hidden[0], &unread, None) else {
        panic!("a first step that offered null and reported no share is a fault");
    };
    assert_eq!(code, "no_value_unread");
}

/// GitHub #1001: the heads read no "no value". Asked on a `point` they
/// answer, the option is refused by name; the request's passes it by, as it
/// passes a `locate`, and reaches a point asked of the chain.
#[test]
fn a_point_the_heads_answer_refuses_the_option_asked_of_it_and_the_requests_passes_it_by() {
    let calibration = ignis_core::pointing::calibrated_artifacts()
        .next()
        .and_then(ignis_core::pointing::calibration)
        .expect("the served artifact is calibrated");
    let settings = null_settings(Undetermined::Hidden);
    let asked = parse(r#"{"state":"s","questions":{"q":{"type":"point","instructions":"The button","undetermined":"hidden"}}}"#);
    let refusal = prepare_with(&asked.questions, &alphabet(), &encoder, Some(calibration), &settings)
        .expect_err("the heads cannot honour it");
    assert_eq!(refusal.code, "undetermined_unsupported", "{}", refusal.message);
    let request = parse(
        r#"{"state":"s","undetermined":"answer","questions":{"h":{"type":"point","instructions":"The button"},"c":{"type":"point","instructions":"The button","method":"chain"}}}"#,
    );
    let settings = UndeterminedSettings { request: request.undetermined.as_deref(), ..settings };
    let questions = prepare_with(&request.questions, &alphabet(), &encoder, Some(calibration), &settings)
        .expect("the request's passes the heads by");
    assert!(questions[0].head.is_some() && questions[0].undetermined.is_none(), "{:?}", questions[0].undetermined);
    assert_eq!(questions[1].undetermined.as_ref().map(|option| option.setting), Some(Undetermined::Answer), "the chain takes it");
}
