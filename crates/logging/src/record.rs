//! The canonical event model: [`LogRecord`], built once per `tracing::Event`
//! from its `Metadata` + fields, and shared verbatim by both layers
//! (`json_layer.rs` renders it as JSONL, `pretty_layer.rs` renders it as a
//! human-readable line) — the two never see different data, only different
//! rendering (issue #78, "the canonical event *is* `tracing::Event` +
//! `Metadata`").
//!
//! `event_name` comes from `Metadata::name()`: call sites that want a
//! stable `ignis.<subsystem>.<event>` name pass it via the `name:` macro
//! argument (`info!(name: "ignis.foo.bar", key = value, "human body")`) —
//! nothing here invents or rewrites it. Sites that don't pass `name:` get
//! `tracing`'s default (`"event <file>:<line>"`); migrating call sites to
//! real names is Phase 2 (#79), out of scope here. `<file>` is `file!()`'s
//! compile-time value: already relative for a workspace crate, but for a
//! dependency (e.g. `tower-http`'s own internal `debug!` events) it is the
//! machine-local absolute path into `~/.cargo/registry` — [`shorten_event_name`]
//! trims that down to `<crate>-<version>/...` so the rendered name is the
//! same on every machine.

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;
use tracing::field::{Field, Visit};
use tracing::{Event, Level};

/// The service resource attributes (OTel semantic conventions
/// `service.name`/`service.version`, GitHub #79): every event carries these
/// so a log is self-identifying without the reader having to know which
/// binary emitted it from context alone. `ignis` is a single service across
/// all its binaries (`ignis-server`, `vendor-ninfer`, …) — there is no
/// per-crate name here, only one version shared by the whole workspace
/// (`workspace.package.version`), so reading it from this crate's own
/// `CARGO_PKG_VERSION` is equivalent to reading it from the caller's.
pub const SERVICE_NAME: &str = "ignis";
pub const SERVICE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Whole words (case-insensitive, `_`/`-`/`.`-delimited) that mark an
/// attribute key as sensitive by construction (GitHub #79, ADR 0013:
/// discipline + tests, not a typed attribute registry) — a call site that
/// names a field `authorization`, `user_password`, `session_cookie`, etc.
/// gets it redacted automatically, so a future call site that accidentally
/// attaches a secret under an obviously-named field is caught before it
/// ships, without requiring every call site to remember to redact by hand.
///
/// Whole-word, not substring: `tokens` (a completion token *count* — fine to
/// log, e.g. `ignis.request.done`'s attribute) must not collide with
/// `token`/`bearer_token` (a credential) just because one contains the
/// other's letters.
const SENSITIVE_KEY_WORDS: &[&str] =
    &["password", "secret", "token", "authorization", "bearer", "cookie", "credential"];

/// Words that, beside `token`, make a key a *measurement* of this engine's
/// unit of work rather than a credential (GitHub #218). `token` stays in
/// [`SENSITIVE_KEY_WORDS`] and this exempts the counting uses, rather than the
/// reverse, because the two sides are not symmetric: the names a credential
/// can be given are open-ended (`api_token`, `github_token`, `csrf_token`, a
/// bare `headers.token`) and must keep failing closed, while the ways this
/// codebase counts tokens are a handful that live in this repository.
///
/// Found by the #214 gate: `ignis.runtime.kv_pool` reported `token_capacity`
/// and `bytes_per_token` as `[REDACTED]`, so the capacity had to be derived
/// from the page count instead of read.
const TOKEN_MEASUREMENT_WORDS: &[&str] = &["capacity", "count", "per", "id", "ids"];

/// Adjacent-word pairs (after splitting on `_`/`-`/`.`, joined without the
/// separator) that mark a key as sensitive even though neither word alone
/// is in [`SENSITIVE_KEY_WORDS`] — `api_key`/`private_key` are credentials;
/// `key` alone is too common a word (e.g. a cache or map key) to blanket-flag.
const SENSITIVE_KEY_WORD_PAIRS: &[&str] = &["apikey", "privatekey"];

/// The text a redacted attribute value is replaced with.
const REDACTED: &str = "[REDACTED]";

fn is_sensitive_key(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let sensitive_word = words.iter().enumerate().any(|(i, word)| {
        SENSITIVE_KEY_WORDS.contains(word) && !(*word == "token" && measures_tokens(&words, i))
    });
    if sensitive_word {
        return true;
    }
    words.windows(2).any(|pair| {
        let joined = format!("{}{}", pair[0], pair[1]);
        SENSITIVE_KEY_WORD_PAIRS.contains(&joined.as_str())
    })
}

/// Whether the `token` at `index` is being counted rather than carried: it
/// sits next to one of [`TOKEN_MEASUREMENT_WORDS`], on either side
/// (`token_capacity`, `bytes_per_token`). A `token` with no such neighbour —
/// standing alone, or qualified by anything this file does not recognize —
/// is treated as a credential.
fn measures_tokens(words: &[&str], index: usize) -> bool {
    let before = index.checked_sub(1).and_then(|i| words.get(i));
    let after = words.get(index + 1);
    [before, after].into_iter().flatten().any(|word| TOKEN_MEASUREMENT_WORDS.contains(word))
}

/// `tracing`'s default name for an unnamed event is `"event <file>:<line>"`.
/// For a dependency's source file, `<file>` is the machine-local absolute
/// path into `~/.cargo/registry/src/<index>/<crate>-<version>/...` — this
/// trims that machine-specific prefix, keeping `<crate>-<version>/...`
/// onward, so the same event renders identically across machines. A custom
/// `name:` (anything not starting with `"event "`) or a file with no
/// `registry/src/` anchor (a workspace crate's own, already-relative path)
/// passes through unchanged.
fn shorten_event_name(name: &str) -> String {
    let Some(rest) = name.strip_prefix("event ") else {
        return name.to_owned();
    };
    let Some(colon) = rest.rfind(':') else {
        return name.to_owned();
    };
    let (file, line) = rest.split_at(colon);
    match shorten_registry_path(file) {
        Some(short_file) => format!("event {short_file}{line}"),
        None => name.to_owned(),
    }
}

/// Strips a `.../registry/src/<index>/` prefix, returning `<crate>-<version>/...`.
/// `None` when `file` has no such anchor (already relative, or some other
/// out-of-tree layout this doesn't recognize).
fn shorten_registry_path(file: &str) -> Option<&str> {
    for sep in ['\\', '/'] {
        let anchor = format!("registry{sep}src{sep}");
        let Some(anchor_at) = file.find(&anchor) else { continue };
        let after_anchor = &file[anchor_at + anchor.len()..];
        let Some(index_dir_end) = after_anchor.find(sep) else { continue };
        return Some(&after_anchor[index_dir_end + 1..]);
    }
    None
}

/// One canonical logging event, OTel LogRecord-shaped (spec §5-8): the same
/// value both layers render, just rendered differently.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogRecord {
    pub timestamp: String,
    pub severity_text: &'static str,
    pub severity_number: u8,
    pub event_name: String,
    pub body: String,
    pub attributes: BTreeMap<String, Value>,
    #[serde(rename = "service.name")]
    pub service_name: &'static str,
    #[serde(rename = "service.version")]
    pub service_version: &'static str,
    /// The OTel `trace_id` (GitHub #81, ADR 0012: the request's own
    /// `RequestId`, never a fabricated identifier) — omitted from the
    /// serialized record entirely (not `null`) when no active trace context
    /// exists (spec §19).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
    /// The OTel `span_id`: the innermost active span's own id. Always
    /// present exactly when `trace_id` is (see `crate::trace_context`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub span_id: Option<String>,
}

impl LogRecord {
    /// Build a record from a live `tracing::Event`, timestamped `now`, with
    /// the `(trace_id, span_id)` pair the caller already resolved from the
    /// event's active span scope (`crate::trace_context::resolve` — this
    /// module never inspects spans itself, only the event's own fields).
    pub fn from_event(
        event: &Event<'_>,
        now: SystemTime,
        trace_id: Option<String>,
        span_id: Option<String>,
    ) -> Self {
        let meta = event.metadata();
        let level = *meta.level();
        let mut visitor = RecordVisitor::default();
        event.record(&mut visitor);
        LogRecord {
            timestamp: format_rfc3339(now),
            severity_text: severity_text(level),
            severity_number: severity_number(level),
            event_name: shorten_event_name(meta.name()),
            body: visitor.body,
            attributes: visitor.attributes,
            service_name: SERVICE_NAME,
            service_version: SERVICE_VERSION,
            trace_id,
            span_id,
        }
    }
}

/// OTel severity text: the level's own name, uppercase (spec §6).
pub fn severity_text(level: Level) -> &'static str {
    match level {
        Level::TRACE => "TRACE",
        Level::DEBUG => "DEBUG",
        Level::INFO => "INFO",
        Level::WARN => "WARN",
        Level::ERROR => "ERROR",
    }
}

/// OTel severity number: the base of each level's 1-4 range (TRACE=1,
/// DEBUG=5, INFO=9, WARN=13, ERROR=17 — OTel logs data model §"Severity
/// fields").
pub fn severity_number(level: Level) -> u8 {
    match level {
        Level::TRACE => 1,
        Level::DEBUG => 5,
        Level::INFO => 9,
        Level::WARN => 13,
        Level::ERROR => 17,
    }
}

/// Collects one `tracing::Event`'s fields into `body` (the `message` field,
/// tracing's name for a macro's trailing format-string argument) and
/// `attributes` (everything else), preserving each field's native serde
/// type (`record_i64` → a JSON number, never a string) — spec's "typed
/// structured attributes" requirement.
#[derive(Debug, Default)]
struct RecordVisitor {
    body: String,
    attributes: BTreeMap<String, Value>,
}

impl RecordVisitor {
    fn set(&mut self, field: &Field, value: Value) {
        if field.name() == "message" {
            self.body = match value {
                Value::String(s) => s,
                other => other.to_string(),
            };
        } else if is_sensitive_key(field.name()) {
            self.attributes
                .insert(field.name().to_owned(), Value::String(REDACTED.to_owned()));
        } else {
            self.attributes.insert(field.name().to_owned(), value);
        }
    }
}

impl Visit for RecordVisitor {
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.set(field, Value::Bool(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.set(field, Value::from(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.set(field, Value::from(value));
    }

    fn record_i128(&mut self, field: &Field, value: i128) {
        // No native JSON i128; fall back to its decimal text rather than
        // silently truncating to i64/u64.
        self.set(field, Value::String(value.to_string()));
    }

    fn record_u128(&mut self, field: &Field, value: u128) {
        self.set(field, Value::String(value.to_string()));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        let json = serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null);
        self.set(field, json);
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.set(field, Value::String(value.to_owned()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        // tracing's own message field is recorded as `fmt::Arguments`,
        // whose `Debug` impl is identical to its `Display` impl (plain
        // text, no surrounding quotes) — this is the same path
        // `tracing_subscriber`'s own formatters rely on.
        let text = format!("{value:?}");
        self.set(field, Value::String(text));
    }
}

/// RFC 3339, UTC, millisecond precision (spec §9: "ordering and correlation
/// unambiguous regardless of local timezone") — hand-rolled instead of
/// pulling in a datetime crate: this is the only place in the crate that
/// needs one, and the calendar math (Howard Hinnant's `civil_from_days`) is
/// a few pure lines, easily unit-tested against known epoch values.
pub fn format_rfc3339(time: SystemTime) -> String {
    let since_epoch = time.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let total_millis = since_epoch.as_millis() as i64;
    let days = total_millis.div_euclid(86_400_000);
    let millis_of_day = total_millis.rem_euclid(86_400_000);

    let (year, month, day) = civil_from_days(days);
    let hour = millis_of_day / 3_600_000;
    let minute = (millis_of_day / 60_000) % 60;
    let second = (millis_of_day / 1_000) % 60;
    let millis = millis_of_day % 1_000;

    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z"
    )
}

/// Days-since-epoch → (year, month, day), UTC civil calendar. Howard
/// Hinnant's `civil_from_days` (public domain algorithm, chrono-compatible
/// for the proleptic Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_formats_as_the_unix_epoch_instant() {
        assert_eq!(format_rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
    }

    #[test]
    fn a_known_instant_formats_correctly() {
        // 2021-01-01T00:00:00.000Z == 1609459200 s since epoch.
        let t = UNIX_EPOCH + Duration::from_secs(1_609_459_200);
        assert_eq!(format_rfc3339(t), "2021-01-01T00:00:00.000Z");
    }

    #[test]
    fn sub_second_precision_is_preserved() {
        let t = UNIX_EPOCH + Duration::from_millis(1_609_459_200_500);
        assert_eq!(format_rfc3339(t), "2021-01-01T00:00:00.500Z");
    }

    #[test]
    fn resource_attributes_use_otel_semconv_key_names() {
        let record = LogRecord {
            timestamp: format_rfc3339(UNIX_EPOCH),
            severity_text: "INFO",
            severity_number: 9,
            event_name: "ignis.test.resource".to_owned(),
            body: "x".to_owned(),
            attributes: BTreeMap::new(),
            service_name: SERVICE_NAME,
            service_version: SERVICE_VERSION,
            trace_id: None,
            span_id: None,
        };
        let json = serde_json::to_value(&record).expect("serializes");
        assert_eq!(json["service.name"], "ignis");
        assert_eq!(json["service.version"], SERVICE_VERSION);
    }

    /// spec §19: an event outside an active trace context must have
    /// `trace_id`/`span_id` genuinely absent from the serialized record —
    /// not present as `null` — so a consumer's "does this field exist"
    /// check (not "is this field non-null") is the correct test.
    #[test]
    fn absent_trace_context_omits_the_fields_entirely_not_as_null() {
        let record = LogRecord {
            timestamp: format_rfc3339(UNIX_EPOCH),
            severity_text: "INFO",
            severity_number: 9,
            event_name: "ignis.test.no_trace".to_owned(),
            body: "x".to_owned(),
            attributes: BTreeMap::new(),
            service_name: SERVICE_NAME,
            service_version: SERVICE_VERSION,
            trace_id: None,
            span_id: None,
        };
        let json = serde_json::to_value(&record).expect("serializes");
        let obj = json.as_object().expect("object");
        assert!(!obj.contains_key("trace_id"), "{json}");
        assert!(!obj.contains_key("span_id"), "{json}");
    }

    #[test]
    fn sensitive_key_names_are_flagged_case_insensitively() {
        for key in ["Authorization", "API_KEY", "Bearer-Token", "user_password", "session_cookie"] {
            assert!(is_sensitive_key(key), "{key} should be flagged sensitive");
        }
        for key in ["model", "duration_ms", "artifact_path"] {
            assert!(!is_sensitive_key(key), "{key} should not be flagged sensitive");
        }
    }

    /// A `token` that is being *counted* keeps its value; a `token` that is
    /// carried stays redacted however it is qualified (GitHub #218). The two
    /// the #214 gate needed, `token_capacity` and `bytes_per_token` on
    /// `ignis.runtime.kv_pool`, came out as `[REDACTED]`.
    #[test]
    fn a_counted_token_is_logged_and_a_carried_one_is_not() {
        for key in ["token_capacity", "bytes_per_token", "token_count", "eos_token_id", "token_ids"] {
            assert!(!is_sensitive_key(key), "{key} counts tokens and should be logged");
        }
        // The names a credential can be given are open-ended, so anything this
        // file does not recognize has to keep failing closed.
        for key in ["token", "Token", "headers.token", "x-token", "access_token", "refresh_token", "auth-token", "api_token", "github_token", "csrf_token", "oauth_token", "jwt_token", "token_value", "token_hash"] {
            assert!(is_sensitive_key(key), "{key} is a credential and should be redacted");
        }
    }

    #[test]
    fn shortens_a_windows_registry_path_to_crate_and_version_onward() {
        let name = r"event C:\Users\someone\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\tower-http-0.6.11\src\trace\on_request.rs:80";
        assert_eq!(
            shorten_event_name(name),
            r"event tower-http-0.6.11\src\trace\on_request.rs:80"
        );
    }

    #[test]
    fn shortens_a_unix_registry_path_to_crate_and_version_onward() {
        let name = "event /home/user/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tower-http-0.6.11/src/trace/on_request.rs:80";
        assert_eq!(
            shorten_event_name(name),
            "event tower-http-0.6.11/src/trace/on_request.rs:80"
        );
    }

    #[test]
    fn a_workspace_crate_path_with_no_registry_anchor_is_unchanged() {
        let name = r"event crates\server\src\api.rs:42";
        assert_eq!(shorten_event_name(name), name);
    }

    #[test]
    fn a_custom_event_name_is_never_touched() {
        assert_eq!(shorten_event_name("ignis.request.admitted"), "ignis.request.admitted");
    }

    #[test]
    fn windows_drive_letter_colon_does_not_confuse_the_line_number_split() {
        // The rightmost ':' must win, not the drive letter's — otherwise
        // "C" would be misread as the file and ":\Users\...:80" as "the line".
        let name = r"event C:\repo\src\main.rs:1";
        let shortened = shorten_event_name(name);
        assert!(shortened.ends_with(":1"), "{shortened}");
    }

    #[test]
    fn severity_mapping_matches_the_otel_range_bases() {
        assert_eq!(severity_number(Level::TRACE), 1);
        assert_eq!(severity_number(Level::DEBUG), 5);
        assert_eq!(severity_number(Level::INFO), 9);
        assert_eq!(severity_number(Level::WARN), 13);
        assert_eq!(severity_number(Level::ERROR), 17);
        assert_eq!(severity_text(Level::INFO), "INFO");
        assert_eq!(severity_text(Level::ERROR), "ERROR");
    }
}
