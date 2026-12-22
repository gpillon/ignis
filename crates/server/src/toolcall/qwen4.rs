//! A tool call as Qwen4-35B-A3B writes one (GitHub #803), read as the model's own parsers read it
//! (`parse_assistant_response_ids`, and `qwen4_detector.py` for the types). The call is the text
//! between its two tokens, so nothing its values quote ends it.
//!
//! A **held tool**'s call (GitHub #1008, [`ToolSchemas::holding`]) is read as its grammar held it:
//! each value up to its first `\n</parameter>`, a carriage return before that its own, read as its
//! `call::Reading` says, and the arguments in the schema's order, a parameter left out that is
//! delivered `null` when omitted as `null`.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::value::RawValue;
use serde_json::Value as JsonValue;

use ignis_grammar::call;

use super::{tag_prefix_holdback, ToolSchemas};

static CALL: LazyLock<Regex> = LazyLock::new(|| pattern(r"\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z"));
static PARAMETER: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>"));
/// The same, as far as a generation that ended inside the call wrote them.
static OPEN_CALL: LazyLock<Regex> = LazyLock::new(|| pattern(r"\A\r?\n<function=(.*?)>\r?\n(.*)\z"));
static OPEN_PARAMETER: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*)\z"));
/// A held tool's parameter, as its grammar holds it (GitHub #1008): the value runs to its first
/// `\n</parameter>`, and the line breaks around it are line feeds alone.
static HELD_PARAMETER: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?:\A|\n)<parameter=(.*?)>\n(.*?)\n</parameter>"));
/// The same, as far as a generation that ended inside the value wrote it.
static OPEN_HELD_PARAMETER: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?:\A|\n)<parameter=(.*?)>\n(.*)\z"));

fn pattern(pattern: &str) -> Regex {
    Regex::new(&format!("(?s){pattern}")).expect("a valid pattern")
}

/// The function a closed call names, and its arguments: a JSON object, its keys in the order
/// written. `None` for a text that is no call.
pub(super) fn call(text: &str, schemas: &ToolSchemas) -> Option<(String, String)> {
    let (_, [name, body]) = CALL.captures(text)?.extract();
    if let Some(held) = schemas.held.get(name) {
        let (values, _) = held_values(body);
        return Some((name.to_owned(), format!("{{{}}}", held_fields(&values, held, true))));
    }
    let (arguments, _) = parameters(name, body, schemas);
    Some((name.to_owned(), format!("{{{}}}", fields(&arguments))))
}

/// [`call`] for a call the generation's end cut (GitHub #583): the object's JSON as far as it was
/// written. `None` while its name is not whole.
pub(super) fn cut_call(text: &str, schemas: &ToolSchemas) -> Option<(String, String)> {
    let (_, [name, body]) = OPEN_CALL.captures(text)?.extract();
    if let Some(held) = schemas.held.get(name) {
        return Some((name.to_owned(), held_cut(body, held)));
    }
    let (mut arguments, rest) = parameters(name, body, schemas);
    if let Some(open) = OPEN_PARAMETER.captures(rest) {
        let (_, [parameter, value]) = open.extract();
        // What may be the start of the closing tag is not in the value.
        let value = &value[..value.len() - tag_prefix_holdback(value, "\n</parameter>")];
        let value = value.strip_suffix('\r').unwrap_or(value);
        let value = match schemas.kind(name, parameter) {
            None | Some("string") => {
                let mut text = JsonValue::from(value).to_string();
                text.pop();
                text
            }
            Some(_) => value.to_owned(),
        };
        arguments.retain(|(name, _)| *name != parameter);
        arguments.push((parameter, value));
    }
    Some((name.to_owned(), format!("{{{}", fields(&arguments))))
}

/// The closed parameters of a call's `body`, each its name and its value's JSON, and the text after
/// them. A parameter written twice keeps its last value.
fn parameters<'a>(function: &str, body: &'a str, schemas: &ToolSchemas) -> (Vec<(&'a str, String)>, &'a str) {
    let mut arguments: Vec<(&str, String)> = Vec::new();
    let mut end = 0;
    for parameter in PARAMETER.captures_iter(body) {
        let (_, [name, text]) = parameter.extract();
        end = parameter.get_match().end();
        let value = argument(text, schemas.kind(function, name));
        match arguments.iter_mut().find(|(written, _)| *written == name) {
            Some((_, last)) => *last = value,
            None => arguments.push((name, value)),
        }
    }
    (arguments, &body[end..])
}

/// The closed values of a held call's `body`, each its parameter's name and its text, in the order
/// written, and the text after them.
fn held_values(body: &str) -> (Vec<(&str, &str)>, &str) {
    let mut values = Vec::new();
    let mut end = 0;
    for parameter in HELD_PARAMETER.captures_iter(body) {
        let (_, [name, text]) = parameter.extract();
        end = parameter.get_match().end();
        values.push((name, text));
    }
    (values, &body[end..])
}

/// A held call's fields: each parameter `parameters` declares that `values` hold, in the schema's
/// order, read by its `call::Reading`; once the call is `closed`, one left out that is delivered
/// `null` when omitted as `null` (GitHub #612).
fn held_fields(values: &[(&str, &str)], parameters: &call::Parameters, closed: bool) -> String {
    let fields: Vec<String> = parameters
        .declared()
        .iter()
        .enumerate()
        .filter_map(|(index, key)| {
            let value = match values.iter().rev().find(|(name, _)| name == key) {
                Some((_, text)) => parameters.reading_of(index).read(text),
                None if closed && parameters.nulled_when_omitted(index) => "null".to_owned(),
                None => return None,
            };
            Some(format!("{}:{value}", JsonValue::from(key.as_str())))
        })
        .collect();
    fields.join(",")
}

/// [`held_fields`] of a held call the generation's end cut (GitHub #583): the closed values, then
/// the one in progress last, a string's text so far as an unterminated JSON string, another
/// type's as written; never closed.
fn held_cut(body: &str, parameters: &call::Parameters) -> String {
    let (values, rest) = held_values(body);
    let in_progress = OPEN_HELD_PARAMETER.captures(rest).map(|open| {
        let (_, [name, value]) = open.extract();
        // What may be the start of the closer is not in the value.
        (name, &value[..value.len() - tag_prefix_holdback(value, "\n</parameter>")])
    });
    let closed: Vec<(&str, &str)> = values.into_iter().filter(|(name, _)| in_progress.is_none_or(|(open, _)| open != *name)).collect();
    let mut fields = held_fields(&closed, parameters, false);
    if let Some((name, value)) = in_progress {
        let value = match parameters.index(name).is_none_or(|index| parameters.reading_of(index) != call::Reading::Json) {
            true => {
                let mut json = call::Reading::Text.read(value);
                json.pop();
                json
            }
            false => value.to_owned(),
        };
        if !fields.is_empty() {
            fields.push(',');
        }
        fields += &format!("{}:{value}", JsonValue::from(name));
    }
    format!("{{{fields}")
}

fn fields(arguments: &[(&str, String)]) -> String {
    let fields: Vec<_> = arguments.iter().map(|(name, value)| format!("{}:{value}", JsonValue::from(*name))).collect();
    fields.join(",")
}

/// The JSON of a value of type `kind`, as the model wrote it. A text that is no JSON of that type
/// stays text; with no type, any JSON is taken as it is.
fn argument(text: &str, kind: Option<&str>) -> String {
    let string = || JsonValue::from(text).to_string();
    if kind == Some("string") {
        return string();
    }
    let Ok(json) = serde_json::from_str::<&RawValue>(text).map(RawValue::get) else { return string() };
    let number = json.starts_with(|c: char| c == '-' || c.is_ascii_digit());
    let fits = match kind {
        Some("integer") if number && json.contains(['.', 'e', 'E']) => {
            let whole = json.parse().ok().filter(|value: &f64| value.is_finite() && value.fract() == 0.0);
            return whole.map_or_else(string, |value| format!("{value:.0}"));
        }
        Some("integer" | "number") => number,
        Some("boolean") => matches!(json, "true" | "false"),
        Some("object") => json.starts_with('{'),
        Some("array") => json.starts_with('['),
        Some("null") => json == "null",
        _ => true,
    };
    if fits { json.to_owned() } else { string() }
}

/// The one type a parameter's schema gives its values, if it names one.
pub(super) fn kind(schema: &JsonValue) -> Option<String> {
    match &schema["type"] {
        JsonValue::String(name) => return Some(name.to_lowercase()),
        JsonValue::Array(names) => {
            let name = names.iter().filter_map(JsonValue::as_str).find(|name| *name != "null");
            return Some(name.unwrap_or("null").to_lowercase());
        }
        _ => {}
    }
    if let Some(choices) = ["anyOf", "oneOf"].iter().find_map(|union| schema[union].as_array()) {
        return choices.iter().filter_map(kind).find(|name| name != "null");
    }
    let values: Vec<_> = schema["enum"].as_array().into_iter().flatten().filter(|value| !value.is_null()).collect();
    let all = |is: fn(&JsonValue) -> bool| values.iter().all(|value| is(value));
    let name = if schema.get("properties").is_some() {
        "object"
    } else if schema.get("items").is_some() {
        "array"
    } else if !schema["enum"].is_array() {
        return None;
    } else if values.is_empty() {
        "null"
    } else if all(JsonValue::is_string) {
        "string"
    } else if all(JsonValue::is_boolean) {
        "boolean"
    } else if all(|value| value.is_i64() || value.is_u64()) {
        "integer"
    } else if all(JsonValue::is_number) {
        "number"
    } else {
        return None;
    };
    Some(name.to_owned())
}
