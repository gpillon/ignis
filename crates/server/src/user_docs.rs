//! The user guide's generated reference (ADR 0066, GitHub #347): the pages the
//! code can write about itself — every config field, the built-in profiles,
//! the built-in catalog, the metrics a server exports, the HTTP routes,
//! the command line and the JSON Schema keywords structured output takes —
//! rendered as Markdown for `docs/user/reference/`.
//!
//! Each page is read from the table the server itself runs on (the field
//! table, `profile::built_in`, `Catalog::built_in`, `Metrics::render`,
//! `api::openapi`, `config::help_text`), so it cannot describe a field,
//! route or metric the binary does not have. `tests/server_cpu/user_docs_reference.rs`
//! holds the committed pages equal to these renderings and rewrites them
//! under `IGNIS_BLESS_USER_DOCS=1` (`make docs-reference`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::Value;

use crate::config::arch::{BuiltArchitectures, GpuGeneration};
use crate::config::cli::default_text;
use crate::config::field::FieldMeta;
use crate::config::profile::{built_in, CardClass, CardReading, AUTO_PROFILE, DEFAULT_PROFILE, LEGACY_16GB_PROFILE, NONE_PROFILE};
use crate::config::schema::GROUPS;
use crate::download::catalog::{Catalog, Unavailable};
use crate::metrics::{FollowerPrefix, FollowerStep, LoadReservations, LocateFound, Metrics, Primitive, TokenizeRoute};
use ignis_core::flash_next_counters::FlashNextCounters;
use ignis_core::locate::{Compression, Kind as LocateKind, Method as LocateMethod};

/// One generated page: its file name under `docs/user/reference/` and its text.
pub struct Page {
    pub file: &'static str,
    pub text: String,
}

/// Every generated page, in the order the reference lists them.
pub fn pages() -> Vec<Page> {
    vec![
        Page { file: "configuration.md", text: configuration() },
        Page { file: "profiles.md", text: profiles() },
        Page { file: "models.md", text: models() },
        Page { file: "metrics.md", text: metrics() },
        Page { file: "http-routes.md", text: http_routes() },
        Page { file: "cli.md", text: cli() },
        Page { file: "json-schema.md", text: json_schema() },
    ]
}

const GENERATED: &str = "Generated from the code by `make docs-reference` \
     (`crates/server/src/user_docs.rs`); an edit here is overwritten, and \
     `cargo test` fails while this page and the code disagree.";

fn front_matter(title: &str, description: &str, order: u32) -> String {
    format!(
        "---\ntitle: \"{title}\"\ndescription: \"{description}\"\nsidebar:\n  order: {order}\n  badge:\n    text: generated\n    variant: note\neditUrl: false\n---\n\n:::note\n{GENERATED}\n:::\n\n"
    )
}

/// A value inside a table cell: one line, its pipes escaped.
fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

/// A doc comment as Markdown: rustdoc's leading spaces trimmed, its
/// paragraphs kept.
fn paragraphs(description: &str) -> String {
    description
        .split("\n\n")
        .map(|p| p.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" "))
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn field_entry(out: &mut String, meta: &FieldMeta) {
    let _ = writeln!(out, "### `{}`\n", meta.file_key());
    let _ = writeln!(out, "| | |\n|---|---|");
    let _ = writeln!(out, "| Flag | `{}`{} |", meta.flag(), if meta.switch { " (may stand bare: `true`)" } else { "" });
    let _ = writeln!(out, "| Env var | `{}` |", meta.env());
    let _ = writeln!(out, "| Kind | `{}`{} |", cell(meta.kind), if meta.repeatable { ", repeatable" } else { "" });
    let _ = writeln!(out, "| Default | `{}` |", cell(&default_text(meta)));
    let rule = meta.validator.describe();
    if !rule.is_empty() {
        let _ = writeln!(out, "| Rule | {} |", cell(&rule));
    }
    let _ = writeln!(out, "| Models | {} |", cell(&meta.applies.describe()));
    if meta.scoped {
        let scoped: Vec<String> = meta.scoped_flags().iter().map(|flag| format!("`{flag}`")).collect();
        let _ = writeln!(out, "| Per model | {} |", scoped.join(", "));
    }
    let patch = match (meta.patchable, meta.reload_required) {
        (false, _) => "not patchable",
        (true, false) => "patchable live",
        (true, true) => "patchable, with a model reload",
    };
    let get = if meta.visible { "shown by `GET`" } else { "hidden from `GET`" };
    let _ = writeln!(out, "| `/v1/config` | {get}, {patch} |\n");
    let text = paragraphs(meta.description);
    if !text.is_empty() {
        let _ = writeln!(out, "{text}\n");
    }
}

/// Every field, by group, from the table `help --fields` prints.
pub fn configuration() -> String {
    let mut out = front_matter(
        "Every config field",
        "Every field ignis-server takes, by group: its flag, env var, default, rule, the models it applies to and whether it changes live.",
        1,
    );
    out.push_str(
        "Every setting is one field with the same name on every surface: the flag \
         `--<group>-<field>`, the env var `IGNIS_<GROUP>_<FIELD>` and the config-file key \
         `<group>.<field>`. Precedence, highest first: the per-model flag, the flag, the per-model \
         env var, the env var, the per-model file key, the file key, the profile, the default. \
         [Configuration](../configuration/index.md) explains the model; `ignis-server help --fields` \
         prints this same table from the binary you run.\n\n",
    );
    for (group, fields) in GROUPS {
        let _ = writeln!(out, "## {group}\n");
        for meta in *fields {
            field_entry(&mut out, meta);
        }
    }
    finish(out)
}

/// The built-in profiles, every value each one sets.
pub fn profiles() -> String {
    let mut out = front_matter(
        "Built-in profiles",
        "The hardware profiles built into ignis-server and every value each one sets, general and per model.",
        2,
    );
    let _ = writeln!(
        out,
        "A profile is a layer of defaults for one kind of card, between the config file and the \
         built-in defaults: any flag, env var or file value still wins over it. An unset `--profile` \
         is `{DEFAULT_PROFILE}`, and `{AUTO_PROFILE}` takes the built-in profile of the card's class, \
         read from its total memory; `--profile {NONE_PROFILE}` skips the layer. A config file's \
         `profiles:` section defines more, or shadows these \
         ([Profiles and defaults](../concepts/profiles.md)). `{LEGACY_16GB_PROFILE}` is the former \
         name of `{}` and is still accepted everywhere a profile is named, as the same profile.\n",
        CardClass::Gb16.profile()
    );
    let _ = writeln!(
        out,
        "A profile follows the card's memory, not its generation, and what a card loads follows \
         from both: [Where each model loads](models.md#where-each-model-loads) gives each built-in \
         model on each card ignis runs on ([What it runs on](../start/index.md#what-it-runs-on)).\n"
    );
    for (name, layer) in built_in() {
        let _ = writeln!(out, "## {name}\n");
        if let Some(class) = CardClass::ALL.into_iter().find(|class| class.profile() == name) {
            let _ = writeln!(out, "`--profile {AUTO_PROFILE}` picks it on a card of the {class} class: a total memory {}.\n", class.totals());
        }
        let _ = writeln!(out, "| Field | Model | Value |\n|---|---|---|");
        let mut rows: Vec<(String, String, String)> = layer
            .entries()
            .map(|(meta, family, candidate)| {
                let model = family.map_or("every model", |f| f.name());
                (meta.file_key(), model.to_owned(), candidate.raw.clone())
            })
            .collect();
        rows.sort();
        for (key, model, value) in rows {
            let _ = writeln!(out, "| [`{key}`](configuration.md#{}) | {model} | `{}` |", anchor(&key), cell(&value));
        }
        out.push('\n');
    }
    finish(out)
}

/// The anchor GitHub and the site give a field's heading (`` `server.bind` ``
/// is `serverbind`).
fn anchor(file_key: &str) -> String {
    file_key.chars().filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-').collect::<String>().to_lowercase()
}

/// The built-in catalog: every entry, every file it pins.
pub fn models() -> String {
    let mut out = front_matter(
        "Built-in models",
        "The catalog compiled into ignis-server: every model it can fetch, the repository and revision it is pinned at, the cards each loads on, and every file's size and SHA-256.",
        3,
    );
    out.push_str(
        "The models the server knows how to fetch without an operator catalog. Each is pinned \
         file by file, byte count and SHA-256, at a fixed revision of its Hugging Face repository, \
         and nothing outside the binary can change a pin. Each entry states the license its weights are \
         published under, linked to its text ([Get a model](../guides/models.md), \
         [an operator catalog](../guides/operator-catalog.md)).\n\n",
    );
    let catalog = Catalog::built_in();
    let _ = writeln!(out, "| Id | Repository | Size | License | Artifact |\n|---|---|---|---|---|");
    for entry in catalog.entries() {
        let _ = writeln!(
            out,
            "| [`{id}`](#{anchor}) | [`{repo}`](https://huggingface.co/{repo}) | {gib:.1} GiB | {license} | `{artifact}` |",
            id = entry.id,
            anchor = anchor(&entry.id),
            repo = entry.repo,
            gib = entry.gib(),
            license = entry.license.as_ref().map_or_else(|| "—".to_owned(), |license| format!("[`{}`]({})", license.id, license.url)),
            artifact = entry.artifact
        );
    }
    out.push('\n');
    where_each_model_loads(&mut out, catalog);
    for entry in catalog.entries() {
        let _ = writeln!(out, "## {}\n", entry.id);
        let _ = writeln!(
            out,
            "[`{repo}`](https://huggingface.co/{repo}) at revision `{rev}`, {bytes} bytes in {n} file{s}.\n",
            repo = entry.repo,
            rev = entry.revision,
            bytes = thousands(entry.total_bytes()),
            n = entry.files.len(),
            s = if entry.files.len() == 1 { "" } else { "s" }
        );
        let _ = writeln!(out, "| File | Bytes | SHA-256 |\n|---|---|---|");
        for file in entry.files_by_size() {
            let _ = writeln!(out, "| `{}` | {} | `{}` |", file.name, thousands(file.bytes), file.sha256);
        }
        out.push('\n');
    }
    finish(out)
}

/// The cards the guide names (`docs/user/start/index.md`, What it runs on),
/// one column each of the models page's table: their names, their GPU
/// generation and card class. How far each is verified stays on that page
/// alone. The 12 GB class's three, one a generation, since its entry
/// (GitHub #638).
const CARDS: [(&str, GpuGeneration, CardClass); 9] = [
    ("RTX PRO 6000", GpuGeneration::Blackwell, CardClass::Gb96),
    ("RTX 5090", GpuGeneration::Blackwell, CardClass::Gb32),
    ("RTX 5060 Ti 16 GB, 5070 Ti, 5080", GpuGeneration::Blackwell, CardClass::Gb16),
    ("RTX 5070", GpuGeneration::Blackwell, CardClass::Gb12),
    ("RTX 3090, 3090 Ti", GpuGeneration::Ampere, CardClass::Gb24),
    ("RTX 3060 12 GB, 3080 Ti", GpuGeneration::Ampere, CardClass::Gb12),
    ("RTX 4090", GpuGeneration::Ada, CardClass::Gb24),
    ("RTX 4060 Ti 16 GB, 4080", GpuGeneration::Ada, CardClass::Gb16),
    ("RTX 4070, 4070 Super, 4070 Ti", GpuGeneration::Ada, CardClass::Gb12),
];

/// A card of `generation` and `class` as the start reads it, under the
/// release's build (`86;120a`): the class's size in GiB, the generation's
/// compute capability.
fn card_of(generation: GpuGeneration, class: CardClass) -> CardReading {
    CardReading {
        total: u64::from(class.gb()) << 30,
        unified_memory: class == CardClass::Gb128,
        name: format!("NVIDIA RTX ({generation}, {class})"),
        capability: generation.capability(),
        built_for: BuiltArchitectures::parse("86;120a").expect("the release's list parses"),
    }
}

/// What the catalog does with a request for `id` on `card`, as `model list`
/// says it ([`Catalog::unavailable`]): the entry loads, another entry answers
/// to its id there, or it is refused, by class, generation or both.
fn loads_on(catalog: &Catalog, id: &str, card: &CardReading) -> String {
    match catalog.unavailable(id, Some(card)) {
        None => "loads".to_owned(),
        Some(Unavailable { served_by: Some(serving), .. }) => format!("served by `{serving}`"),
        Some(Unavailable { refusal, served_by: None }) => match (refusal.class.is_some(), refusal.generation.is_some()) {
            (true, true) => "refused (class, generation)".to_owned(),
            (true, false) => "refused (class)".to_owned(),
            _ => "refused (generation)".to_owned(),
        },
    }
}

/// The models page's table: each built-in text and image model on each card
/// of [`CARDS`], as the catalog decides it from the entry's card class and
/// GPU generation (ADR 0064, ADR 0079); the models that run on the CPU in a
/// sentence under it.
fn where_each_model_loads(out: &mut String, catalog: &Catalog) {
    out.push_str(
        "## Where each model loads\n\n\
         Each built-in model on each card ignis runs on, as the server decides it from the entry's \
         [card class and GPU generation](../guides/models.md#the-catalog), by the rule `model list` \
         and a switch apply: it **loads**; it is **served by** another entry, which answers to its id \
         on that card; or it is **refused**, by its class (`409 model_above_card_class`) or its \
         generation (`409 model_above_gpu_generation`, also when the class refuses it too). A model \
         that loads still has its context and lanes fitted by the [VRAM plan](../concepts/vram-plan.md). \
         The columns are the cards [What it runs on](../start/index.md#what-it-runs-on) names, which \
         also says how far each is verified.\n\n",
    );
    out.push_str("| Model |");
    for (name, ..) in CARDS {
        let _ = write!(out, " {name} |");
    }
    out.push_str("\n|---|");
    out.push_str(&"---|".repeat(CARDS.len()));
    out.push_str("\n| *Generation, class* |");
    for (_, generation, class) in CARDS {
        let _ = write!(out, " {generation} ({}), {class} |", generation.capability());
    }
    out.push('\n');
    let (on_cpu, on_card): (Vec<_>, Vec<_>) = catalog.entries().iter().partition(|entry| entry.kind.is_some());
    for entry in on_card {
        let _ = write!(out, "| `{}` |", entry.id);
        for (_, generation, class) in CARDS {
            let _ = write!(out, " {} |", loads_on(catalog, &entry.id, &card_of(generation, class)));
        }
        out.push('\n');
    }
    let ids: Vec<String> = on_cpu.iter().map(|entry| format!("`{}`", entry.id)).collect();
    let _ = writeln!(
        out,
        "\nThe speech models and the diarizer ({}) run on the CPU, beside whichever model the card \
         holds, on every card.\n",
        ids.join(", ")
    );
}

fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// One family of metrics a server exports only once something happened, and
/// the step that makes a fresh [`Metrics`] export it.
struct Activation {
    when: &'static str,
    activate: fn(&Metrics),
}

/// Every family that is absent from a fresh server's exposition, with what
/// brings it in. A family added behind a new condition shows up here as a
/// metric with no row until it gets one: `every_metric_the_code_names_is_listed`
/// fails.
const ACTIVATIONS: &[Activation] = &[
    Activation { when: "after the first decision", activate: |m| m.record_decision(Primitive::Choice, Some(0.5)) },
    Activation {
        when: "after the first `locate`",
        activate: |m| m.record_locate(LocateKind::Prose, LocateMethod::Shortlist, Compression::None, LocateFound::False),
    },
    Activation {
        when: "after the first request a decision asks after one of its own",
        activate: |m| m.record_follower_step(FollowerStep::Found, FollowerPrefix::Claimed),
    },
    Activation { when: "once the thinking budget has closed a reasoning block", activate: |m| m.record_thinking_forced_close() },
    Activation {
        when: "once a request held to a grammar (`response_format`, or a held tool's calls) has ended",
        activate: |m| {
            m.record_structured(&crate::telemetry::StructuredSummary {
                kind: ignis_core::structured::StructuredKind::JsonObject,
                misses: 1,
                repair_micros: vec![100],
            })
        },
    },
    Activation {
        when: "once the model wrote a tool call, or a strict tool came outside the strict subset",
        activate: |m| m.record_tool_call(&crate::toolcall::CallVerdict::Valid),
    },
    Activation { when: "once the loop guard has watched a request", activate: |m| m.record_loop_guard_watched() },
    Activation {
        when: "after the first request that ran speculative verify rounds",
        activate: |m| m.record_speculation(&ignis_core::types::SpecCounters::round(1, 1)),
    },
    Activation {
        when: "on a load that drafts, from its start",
        activate: |m| {
            m.set_load_reservations(LoadReservations {
                drafter: Some(ignis_core::SpeculativeBackend::Mtp),
                drafter_file: None,
                ..LoadReservations::none()
            })
        },
    },
    // GitHub #886: the switch on every text model's load; the options on a model that takes one.
    Activation {
        when: "on a text model's load, from its start",
        activate: |m| {
            m.set_load_reservations(LoadReservations {
                speed_options: crate::config::speed_options::SpeedOptions {
                    family: Some(ignis_core::compute::ModelFamily::Qwen38_27b),
                    ..Default::default()
                },
                ..LoadReservations::none()
            })
        },
    },
    Activation {
        when: "on a load of a model that takes a speed option, from its start",
        activate: |m| {
            let speed_options = crate::config::speed_options::SpeedOptions::switched_on(ignis_core::compute::ModelFamily::Qwen4_35bA3b);
            m.set_load_reservations(LoadReservations { speed_options, ..LoadReservations::none() })
        },
    },
    Activation { when: "after the first call to a counting route", activate: |m| m.record_tokenize(TokenizeRoute::Tokenize) },
    Activation { when: "on a server that has seen an image job", activate: |m| m.set_image_queue(0, 0) },
    Activation { when: "on a server that has been asked for a transcription", activate: |m| m.set_speech_gauges(0, 0) },
    Activation {
        when: "on a load with the KV-disk tier",
        activate: |m| m.set_load_reservations(LoadReservations { kv_disk_bytes: Some(1), ..LoadReservations::none() }),
    },
    Activation { when: "on a Flash-Next load", activate: |m| m.set_flash_next(Some(&FlashNextCounters::default())) },
];

/// `name -> (type, help)` for every family an exposition declares.
fn declared(text: &str) -> BTreeMap<String, (String, String)> {
    let mut help: BTreeMap<String, String> = BTreeMap::new();
    let mut declared = BTreeMap::new();
    for line in text.lines() {
        if let Some((name, text)) = line.strip_prefix("# HELP ").and_then(|rest| rest.split_once(' ')) {
            help.insert(name.to_owned(), text.to_owned());
        } else if let Some((name, kind)) = line.strip_prefix("# TYPE ").and_then(|rest| rest.split_once(' ')) {
            declared.insert(name.to_owned(), (kind.to_owned(), help.remove(name).unwrap_or_default()));
        }
    }
    declared
}

/// Every metric family the listener can declare, from its own exposition:
/// a fresh server's, then each conditional family's with its condition.
pub fn metrics() -> String {
    let mut out = front_matter(
        "Metrics",
        "Every Prometheus metric ignis-server exports: its name, type, meaning, and when it appears.",
        4,
    );
    out.push_str(
        "The metrics listener (on by default, keyless, on loopback) serves these in the Prometheus \
         text format, and the Playground's Monitor reads the same set at `/ui/metrics` \
         ([Telemetry and metrics](../guides/telemetry.md)). A family marked *always* is in every \
         scrape from the start, zeros included; the others appear once what the last column names \
         has happened, and then stay.\n\n",
    );
    let mut rows: BTreeMap<String, (String, String, &'static str)> = BTreeMap::new();
    for (name, (kind, help)) in declared(&Metrics::new().render()) {
        rows.insert(name, (kind, help, "always"));
    }
    for activation in ACTIVATIONS {
        let metrics = Metrics::new();
        (activation.activate)(&metrics);
        for (name, (kind, help)) in declared(&metrics.render()) {
            rows.entry(name).or_insert((kind, help, activation.when));
        }
    }
    let _ = writeln!(out, "| Metric | Type | Meaning | Exported |\n|---|---|---|---|");
    for (name, (kind, help, when)) in &rows {
        let _ = writeln!(out, "| `{name}` | {kind} | {} | {when} |", cell(help));
    }
    finish(out)
}

/// Every HTTP route the OpenAPI document describes.
pub fn http_routes() -> String {
    let mut out = front_matter(
        "HTTP routes",
        "Every route of the HTTP surface, from the OpenAPI document the server builds from its handlers.",
        5,
    );
    out.push_str(
        "The routes as the server's own OpenAPI document lists them: a route cannot exist without \
         its entry ([ADR 0036](../../adr/0036-the-v1-surface-documents-itself.md)). A running server \
         serves the full document, schemas included, at `/v1/openapi.json` and a browsable page at \
         `/v1/docs/`, both without a key. [The API](../api/index.md) explains each route.\n\n",
    );
    let document = serde_json::to_value(crate::api::openapi()).expect("the OpenAPI document serializes");
    let mut rows: Vec<(String, String, String, String)> = Vec::new();
    if let Some(paths) = document["paths"].as_object() {
        for (path, operations) in paths {
            let Some(operations) = operations.as_object() else { continue };
            for (method, operation) in operations {
                let tag = operation["tags"][0].as_str().unwrap_or("").to_owned();
                let summary = summary_of(operation);
                rows.push((tag, path.clone(), method.to_uppercase(), summary));
            }
        }
    }
    rows.sort();
    let mut current: Option<String> = None;
    for (tag, path, method, summary) in rows {
        if current.as_deref() != Some(tag.as_str()) {
            if current.is_some() {
                out.push('\n');
            }
            let heading = if tag.is_empty() { "Other" } else { tag.as_str() };
            let _ = writeln!(out, "## {heading}\n\n| Method | Path | What it does |\n|---|---|---|");
            current = Some(tag.clone());
        }
        let _ = writeln!(out, "| {method} | `{path}` | {} |", cell(&summary));
    }
    finish(out)
}

fn summary_of(operation: &Value) -> String {
    let summary = operation["summary"].as_str().unwrap_or("").trim();
    if !summary.is_empty() {
        return summary.to_owned();
    }
    operation["description"].as_str().unwrap_or("").split("\n\n").next().unwrap_or("").trim().to_owned()
}

/// The command line: the usage block of `ignis-server --help`.
pub fn cli() -> String {
    let mut out = front_matter(
        "Command line",
        "ignis-server's commands and subcommands, as its --help prints them.",
        6,
    );
    out.push_str(
        "The commands as `ignis-server --help` prints them. Every field's flag is in \
         [every config field](configuration.md); `ignis-server help --fields --format json` gives \
         the same table to a tool.\n\n",
    );
    let help = crate::config::help_text();
    let first_group = format!("\n{}:\n", GROUPS[0].0.to_ascii_uppercase());
    let usage = help.split(&first_group).next().unwrap_or(&help).trim_end();
    let _ = writeln!(out, "```text\n{usage}\n```");
    finish(out)
}

/// The keywords of JSON Schema 2020-12, vocabulary by vocabulary (core,
/// applicator, unevaluated, validation, meta-data, format, content), and the
/// `definitions`, `dependencies` and `additionalItems` of the drafts before
/// it: what a schema may carry, so the page can list the ones the grammar
/// leaves inert.
const JSON_SCHEMA_KEYWORDS: &[&str] = &[
    "$schema", "$id", "$ref", "$anchor", "$dynamicRef", "$dynamicAnchor", "$vocabulary", "$comment", "$defs",
    "prefixItems", "items", "contains", "additionalProperties", "properties", "patternProperties", "dependentSchemas",
    "propertyNames", "if", "then", "else", "allOf", "anyOf", "oneOf", "not", "unevaluatedItems", "unevaluatedProperties",
    "type", "const", "enum", "multipleOf", "maximum", "exclusiveMaximum", "minimum", "exclusiveMinimum", "maxLength",
    "minLength", "pattern", "maxItems", "minItems", "uniqueItems", "maxContains", "minContains", "maxProperties",
    "minProperties", "required", "dependentRequired", "title", "description", "default", "deprecated", "readOnly",
    "writeOnly", "examples", "format", "contentEncoding", "contentMediaType", "contentSchema", "definitions",
    "dependencies", "additionalItems",
];

/// A schema compiled as a request's would be, over a vocabulary of single
/// bytes: what the page says of a keyword or a limit is what the grammar
/// answers for it.
fn compile_probe(schema: &str, strict: bool) -> Result<std::sync::Arc<ignis_grammar::Grammar>, ignis_grammar::Refusal> {
    use ignis_grammar::{Vocab, VocabEntry};
    let mut entries: Vec<VocabEntry> = (0..=255u8).map(|b| VocabEntry::Text(vec![b])).collect();
    entries.push(VocabEntry::Control);
    ignis_grammar::Grammar::json_schema(Vocab::new(entries, &[256]), schema, strict)
}

/// `keywords` as one line of code spans.
fn code_list(keywords: &[&str]) -> String {
    keywords.iter().map(|k| format!("`{k}`")).collect::<Vec<_>>().join(", ")
}

/// What `response_format`'s `json_schema` takes (GitHub #588): the keywords
/// the grammar enforces, its formats, the annotations, the keywords it
/// leaves inert without `strict` and refuses under it, and OpenAI's four
/// limits -- each read from the grammar crate's lists, and each inert
/// keyword and limit compiled here, so the page says what the grammar does.
pub fn json_schema() -> String {
    use ignis_grammar::{ANNOTATIONS, FORMATS, MAX_ENUM_VALUES, MAX_NESTING, MAX_PROPERTIES, MAX_SCHEMA_CHARS, STRICT_SUBSET};
    let mut out = front_matter(
        "JSON Schema keywords",
        "The JSON Schema keywords structured output enforces, its formats and annotations, the keywords it leaves inert without strict, and OpenAI's four limits.",
        7,
    );
    out.push_str(
        "What a `json_schema` in `response_format` may carry, as the grammar reads it. \
         [Structured output](../api/structured-output.md) explains how an answer is held to it, \
         what the grammar writes, and the refusals.\n\n",
    );
    let _ = writeln!(
        out,
        "## Enforced\n\nOpenAI's strict subset, held in every answer with `strict: true` or without it: a `pattern` \
         that is a regular expression, a `format` among the nine below, a bound a decimal holds exactly \
         ([otherwise inert](../api/structured-output.md#without-strict), or refused under `strict`).\n\n{}\n",
        code_list(STRICT_SUBSET)
    );
    let unsupported = compile_probe(r#"{"type":"object","properties":{"a":{"type":"string","format":"uri"}},"required":["a"],"additionalProperties":false}"#, true)
        .expect_err("a format outside the nine is refused under strict");
    let _ = writeln!(
        out,
        "## Formats\n\n`format` holds a string to one of these nine. Any other is refused under `strict: true` \
         (`{}`) and inert without it.\n\n{}\n",
        unsupported.code,
        code_list(FORMATS)
    );
    let _ = writeln!(
        out,
        "## Annotations\n\nAccepted anywhere, with `strict: true` or without it, and never enforced.\n\n{}\n",
        code_list(ANNOTATIONS)
    );
    let others: Vec<&str> = JSON_SCHEMA_KEYWORDS
        .iter()
        .copied()
        .filter(|k| !STRICT_SUBSET.contains(k) && !ANNOTATIONS.contains(k))
        .collect();
    let mut code = None;
    for keyword in &others {
        let schema = format!(r#"{{"type":"object","properties":{{}},"required":[],"additionalProperties":false,"{keyword}":true}}"#);
        let refusal = compile_probe(&schema, true).expect_err("a keyword outside the subset is refused under strict");
        assert_eq!(refusal.keyword, *keyword, "the refusal names the keyword: {refusal:?}");
        code.get_or_insert(refusal.code);
        let served = compile_probe(&schema, false).unwrap_or_else(|r| panic!("`{keyword}` without strict: {r}"));
        assert!(served.inert().iter().any(|inert| inert.keyword == *keyword), "`{keyword}` is inert without strict");
    }
    let _ = writeln!(
        out,
        "## Inert without `strict`\n\nAny other keyword is refused under `strict: true` (`{}`, naming it). Without \
         `strict` the schema is served and the keyword is inert: the answer is not held to it. These are JSON \
         Schema 2020-12's, with the earlier drafts' `dependencies` and `additionalItems`:\n\n{}\n",
        code.unwrap_or_default(),
        code_list(&others)
    );
    // One schema just past each limit: the refusal names the limit.
    let object = |inner: String| format!(r#"{{"type":"object","properties":{{"a":{inner}}},"required":["a"],"additionalProperties":false}}"#);
    let properties = {
        let props: Vec<String> = (0..=MAX_PROPERTIES).map(|i| format!(r#""p{i}":{{"type":"null"}}"#)).collect();
        format!(r#"{{"type":"object","properties":{{{}}}}}"#, props.join(","))
    };
    let nesting = (0..=MAX_NESTING).fold(r#"{"type":"string"}"#.to_owned(), |inner, _| object(inner));
    let enums = {
        let values: Vec<String> = (0..=MAX_ENUM_VALUES).map(|i| format!(r#""v{i}""#)).collect();
        object(format!(r#"{{"type":"string","enum":[{}]}}"#, values.join(",")))
    };
    let characters = object(format!(r#"{{"type":"string","enum":["{}"]}}"#, "x".repeat(MAX_SCHEMA_CHARS + 1)));
    let _ = writeln!(
        out,
        "## Limits\n\nOpenAI's limits on a schema, held with `strict: true` and without it. A schema past one is \
         refused with the code below, naming the limit.\n\n| Limit | At most | Code |\n|---|---|---|"
    );
    for (schema, most) in [(properties, MAX_PROPERTIES), (nesting, MAX_NESTING), (enums, MAX_ENUM_VALUES), (characters, MAX_SCHEMA_CHARS)] {
        let refusal = compile_probe(&schema, false).expect_err("a schema past a limit is refused");
        let _ = writeln!(out, "| {} | {} | `{}` |", refusal.keyword, thousands(most as u64), refusal.code);
    }
    finish(out)
}

/// One trailing newline, whatever the last section left.
fn finish(mut out: String) -> String {
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_anchor_is_its_headings_slug() {
        assert_eq!(anchor("server.bind"), "serverbind");
        assert_eq!(anchor("reuse.kv_host_pool_bytes"), "reusekv_host_pool_bytes");
        assert_eq!(anchor("qwen3.8-27b"), "qwen38-27b");
    }

    #[test]
    fn thousands_groups_by_three() {
        assert_eq!(thousands(7), "7");
        assert_eq!(thousands(6981), "6,981");
        assert_eq!(thousands(19406942468), "19,406,942,468");
    }

    /// ADR 0078: the built-in models page names each entry's license, linked.
    #[test]
    fn the_built_in_models_page_links_each_entrys_license() {
        let page = models();
        assert!(page.contains("| License |"), "{page}");
        assert!(page.contains("[`qwen-community-1.0`](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis/blob/6457921d4e2d4869452b373053b0374381046ba2/LICENSE)"));
        assert!(page.contains("[`openmdw-1.1`]"));
        // An entry of one file says so in the singular (GitHub #808).
        assert!(page.contains("`db0157b1a88a36a4bc84d2d5c32aa1e3060798b7`, 27,645,635,093 bytes in 1 file.\n"), "{page}");
        assert!(page.contains("19,406,949,449 bytes in 2 files.\n"), "{page}");
    }

    /// The built-in models page says where each model loads: a row per text
    /// and image model, a column per card the guide names, each cell the
    /// catalog's own decision on that card, the alias's entry named where it
    /// serves the id.
    #[test]
    fn the_built_in_models_page_says_where_each_model_loads() {
        for (name, generation, class) in CARDS {
            let card = card_of(generation, class);
            assert_eq!((card.class(), card.generation()), (Some(class), Some(generation)), "{name}");
        }
        let page = models();
        let row = |id: &str| {
            let start = format!("| `{id}` |");
            page.lines().find(|line| line.starts_with(&start)).unwrap_or_else(|| panic!("no row for {id}: {page}")).to_owned()
        };
        // PRO 6000, 5090, 16 GB RTX 50, 12 GB RTX 50, 3090, 12 GB RTX 30,
        // 4090, 16 GB RTX 40, 12 GB RTX 40.
        let (sixteen, twelve) = ("served by `qwen3.8-27b-16g`", "served by `qwen3.8-27b-12g`");
        assert_eq!(
            row("qwen3.8-27b"),
            format!("| `qwen3.8-27b` | loads | loads | {sixteen} | {twelve} | {sixteen} | {twelve} | {sixteen} | {sixteen} | {twelve} |")
        );
        let class = "refused (class)";
        assert_eq!(row("qwen3.8-27b-16g"), format!("| `qwen3.8-27b-16g` | loads | loads | loads | {class} | loads | {class} | loads | loads | {class} |"));
        assert_eq!(row("qwen3.8-27b-12g"), "| `qwen3.8-27b-12g` | loads | loads | loads | loads | loads | loads | loads | loads | loads |", "GitHub #638");
        let both = "refused (class, generation)";
        let (abliterated, abliterated_12) = ("served by `qwen3.8-27b-abliterated-16g`", "served by `qwen3.8-27b-abliterated-12g`");
        assert_eq!(
            row("qwen3.8-27b-abliterated"),
            format!(
                "| `qwen3.8-27b-abliterated` | loads | loads | {abliterated} | {abliterated_12} | {abliterated} | {abliterated_12} | {abliterated} | {abliterated} | {abliterated_12} |"
            ),
            "GitHub #706"
        );
        assert_eq!(
            row("qwen3.8-27b-abliterated-12g"),
            "| `qwen3.8-27b-abliterated-12g` | loads | loads | loads | loads | loads | loads | loads | loads | loads |",
            "GitHub #706"
        );
        assert_eq!(
            row("qwen3.8-27b-abliterated-16g"),
            format!("| `qwen3.8-27b-abliterated-16g` | loads | loads | loads | {class} | loads | {class} | loads | loads | {class} |")
        );
        let swift = "served by `swift-1.5-27b-16g`";
        assert_eq!(row("swift-1.5-27b"), format!("| `swift-1.5-27b` | loads | loads | {swift} | {class} | {swift} | {both} | {swift} | {swift} | {both} |"));
        assert_eq!(row("swift-1.5-27b-16g"), format!("| `swift-1.5-27b-16g` | loads | loads | loads | {class} | loads | {class} | loads | loads | {class} |"), "GitHub #529");
        for id in ["qwen3.8-flash-next", "ignis-image-2.1-turbo", "qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b-abliterated-nvfp4"] {
            assert_eq!(row(id), format!("| `{id}` | loads | loads | {class} | {class} | {both} | {both} | {both} | {both} | {both} |"));
        }
        assert_eq!(
            row("qwen4-35b-a3b-trellis-3bpw"),
            "| `qwen4-35b-a3b-trellis-3bpw` | loads | loads | loads | loads | loads | loads | loads | loads | loads |",
            "GitHub #862, #863"
        );
        assert_eq!(
            row("qwen4-35b-a3b-abliterated-trellis-3bpw"),
            "| `qwen4-35b-a3b-abliterated-trellis-3bpw` | loads | loads | loads | loads | loads | loads | loads | loads | loads |",
            "GitHub #962: wherever the standard trellis file loads"
        );
        assert!(!page.contains("| *Status* |"), "how far a card is verified stays on What it runs on: {page}");
        assert!(
            page.contains("| *Generation, class* | Blackwell (12.0), 96 GB | Blackwell (12.0), 32 GB | Blackwell (12.0), 16 GB | Blackwell (12.0), 12 GB | Ampere (8.6), 24 GB | Ampere (8.6), 12 GB | Ada (8.9), 24 GB | Ada (8.9), 16 GB | Ada (8.9), 12 GB |"),
            "{page}"
        );
        assert!(!page.contains("| `qwen3-asr-1.7b` |"), "a model on the CPU has no row: {page}");
        assert!(page.contains("The speech models and the diarizer (`qwen3-asr-1.7b`, `qwen3-asr-1.7b-q8`, `qwen3-asr-0.6b`, `nemotron-3-diarization`) run on the CPU"), "{page}");
    }

    /// GitHub #480: the profiles page says, under each built-in profile, the
    /// card class `auto` picks it for and the totals that class covers.
    #[test]
    fn the_profiles_page_names_the_class_auto_picks_each_profile_for() {
        let page = profiles();
        assert!(page.contains("[Where each model loads](models.md#where-each-model-loads)"), "{page}");
        assert!(page.contains("## rtx-24gb\n\n`--profile auto` picks it on a card of the 24 GB class: a total memory from 20 to under 28 GiB.\n"), "{page}");
        assert!(page.contains("## rtx-12gb\n\n`--profile auto` picks it on a card of the 12 GB class: a total memory below 14 GiB.\n"), "{page}");
        assert!(page.contains("## rtx-16gb\n\n`--profile auto` picks it on a card of the 16 GB class: a total memory from 14 to under 20 GiB.\n"), "{page}");
        assert!(page.contains("## rtx5090\n\n`--profile auto` picks it on a card of the 32 GB class: a total memory from 28 to 40 GiB.\n"), "{page}");
        assert!(page.contains("## rtxpro6000\n\n`--profile auto` picks it on a card of the 96 GB class: a total memory from 88 to 104 GiB.\n"), "{page}");
        assert!(page.contains("## dgx-spark\n\n`--profile auto` picks it on a card of the 128 GB class: a total memory from 112 to 144 GiB shared with the CPU.\n"), "{page}");
    }

    #[test]
    fn a_table_cell_stays_one_cell() {
        assert_eq!(cell("a | b\nc"), "a \\| b c");
    }

    /// Every `ignis_*` family name the metrics module spells out is a row of
    /// the page, so a family behind a new condition cannot go unlisted.
    #[test]
    fn every_metric_the_code_names_is_listed() {
        let page = metrics();
        let source = include_str!("metrics.rs");
        let mut missing = Vec::new();
        for (at, _) in source.match_indices("\"ignis_") {
            let name: String = source[at + 1..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            // A prefix (`"ignis_kv_disk_"` in a `contains` check), and the
            // series a histogram family derives, are not families.
            if name.ends_with('_') || ["_bucket", "_count", "_sum"].iter().any(|s| name.ends_with(s)) {
                continue;
            }
            if !page.contains(&format!("| `{name}` |")) && !missing.contains(&name) {
                missing.push(name);
            }
        }
        assert!(missing.is_empty(), "metrics the page does not list: {missing:?}");
    }

    #[test]
    fn every_field_has_its_heading_and_every_page_its_front_matter() {
        let page = configuration();
        for meta in crate::config::schema::all_fields() {
            assert!(page.contains(&format!("### `{}`\n", meta.file_key())), "{}", meta.file_key());
        }
        for page in pages() {
            assert!(page.text.starts_with("---\ntitle: \""), "{}", page.file);
            assert!(page.text.ends_with('\n') && !page.text.ends_with("\n\n"), "{}", page.file);
        }
    }

    /// GitHub #886: the speed options' page has a row of each option of the
    /// group: its flag at its "on" value, each model it names, and what it
    /// changes, as the group's table says it.
    #[test]
    fn the_speed_options_page_has_a_row_of_each_option() {
        use crate::config::speed_options::MEMBERS;
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/user/configuration/speed-options.md");
        let page = std::fs::read_to_string(&path).expect("the guide's page");
        for member in MEMBERS {
            let meta = crate::config::schema::field(member.group, member.name).expect("a declared field");
            let flag = format!("| `{} {}`", meta.flag(), member.on);
            let row = page.lines().find(|line| line.starts_with(&flag)).unwrap_or_else(|| panic!("no row of {flag} in {}", path.display()));
            for family in member.families {
                assert!(row.contains(family.name()), "{flag}: {} is not named", family.name());
            }
            assert!(row.to_lowercase().contains(&member.changes.to_lowercase()), "{flag}: not `{}`", member.changes);
        }
    }
}
