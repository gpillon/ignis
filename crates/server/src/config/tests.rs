//! `config::resolve` end to end: every field by flag and by env var, the
//! rules that tie fields together, and the fit to a model family. The
//! behaviour each test pins is the one the flat flag set had before ADR 0046
//! regrouped it; only the spellings moved.

use super::*;
use crate::instruction::{DeveloperMessagePolicy, SystemMessagePolicy};
use crate::thinking::ReasoningEffort;
use ignis_core::compute::ModelFamily;
use ignis_core::residency::ClassSet;
use ignis_core::speculation::{
    FLASH_NEXT_DEFAULT_DRAFT_TOKENS, FLASH_NEXT_DEFAULT_VERIFY_ROWS, FLASH_NEXT_MAX_VERIFY_ROWS, QWEN38_MTP_DEFAULT_DRAFT_TOKENS,
};
use ignis_core::{DraftRule, DrafterSampling};

fn no_env(_: &str) -> Option<String> {
    None
}

fn env_map(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |key| pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string())
}

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn expect_config(outcome: ConfigOutcome) -> Config {
    match outcome {
        ConfigOutcome::Config(c) => c,
        other => panic!("expected Config, got {other:?}"),
    }
}

fn config(flags: &[&str]) -> Config {
    expect_config(resolve(&args(flags), no_env).expect("resolve"))
}

fn refused(flags: &[&str]) -> String {
    resolve(&args(flags), no_env).expect_err("must be refused").0
}

fn help() -> String {
    let ConfigOutcome::Help(text) = resolve(&args(&["--help"]), no_env).expect("resolve") else {
        panic!("--help is help");
    };
    text
}

/// A field's two help lines (flag, env and default; then its summary).
fn help_block(flag: &str) -> String {
    let text = help();
    let lines: Vec<&str> = text.lines().collect();
    let at = lines
        .iter()
        .position(|line| line.trim_start().starts_with(&format!("{flag} ")))
        .unwrap_or_else(|| panic!("help documents {flag}:\n{text}"));
    format!("{}\n{}", lines[at], lines.get(at + 1).unwrap_or(&""))
}

// ── the config file (spec config-v2/01 §The config file) ─────────────────

use file::testing::MemFiles;
use file::Format;

fn with_files(flags: &[&str], env: impl Fn(&str) -> Option<String>, files: &MemFiles) -> Result<Config, ConfigError> {
    resolve_with(&args(flags), env, files).map(expect_config)
}

/// Spec config-v2/01, Testing: a file written with every default reads back
/// to the same config in both formats — and starts either model, though it
/// names fields only one of them has (at their defaults).
#[test]
fn a_file_of_every_default_reads_back_to_the_defaults_in_both_formats() {
    let defaults = config(&["--profile", "none"]);
    let mut document = defaults.settings().render();
    document.insert("profile".to_owned(), serde_json::Value::String("none".into()));
    let document = serde_json::Value::Object(document);
    for (name, format) in [("c.yaml", Format::Yaml), ("c.json", Format::Json)] {
        let files = MemFiles::with(&[(name, &format.write(&document))]);
        let read = with_files(&["--config", name], no_env, &files).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(read.settings(), defaults.settings(), "{name}");
        assert_eq!(read.basis.sources().file_source, source::FileSource::Explicit(PathBuf::from(name)));
        for family in field::FAMILIES {
            read.for_family(family).unwrap_or_else(|e| panic!("{name} on {}: {e}", family.name()));
        }
    }
}

#[test]
fn a_file_value_sits_below_the_environment_and_the_flags() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "reuse:\n  kv_host_pool_bytes: 3G\nmodel:\n  max_context: 65536\n  prefill_chunk: 512\n",
    )]);
    let env = env_map(&[("IGNIS_MODEL_MAX_CONTEXT", "32768")]);
    let config = with_files(&["--config", "c.yaml", "--model-prefill-chunk", "256"], env, &files).unwrap();
    assert_eq!(config.host_pool_bytes, 3 * GIB, "the file over the default");
    assert_eq!(config.max_context, 32_768, "the env over the file");
    assert_eq!(config.prefill_chunk, 256, "the flag over the file");
}

#[test]
fn a_file_is_named_by_the_flag_or_the_env_var_and_must_exist() {
    let files = MemFiles::with(&[("e.json", r#"{"server": {"request_timeout": 77}}"#)]);
    let env = env_map(&[("IGNIS_CONFIG", "e.json")]);
    assert_eq!(with_files(&[], env, &files).unwrap().request_timeout_secs, 77);
    let err = with_files(&["--config", "missing.yaml"], no_env, &files).unwrap_err().0;
    assert!(err.contains("missing.yaml"), "{err}");
    let err = with_files(&[], env_map(&[("IGNIS_CONFIG", "gone.yaml")]), &files).unwrap_err().0;
    assert!(err.contains("gone.yaml"), "an operator who named a file meant it to exist: {err}");
    assert!(resolve(&args(&["--config", "e.json"]), no_env).is_err(), "`resolve` reads no filesystem");
}

/// Spec config-v2/01, Testing: an unknown field or the wrong type is a
/// `ConfigError` naming the field.
#[test]
fn a_file_naming_an_unknown_field_or_a_bad_value_is_refused_by_name() {
    for (text, says) in [
        ("server:\n  bnd: x\n", "server.bnd"),
        ("model:\n  max_context: lots\n", "model.max_context"),
        ("model:\n  max_context: [1, 2]\n", "model.max_context"),
        ("vram:\n  headroom_bytes: true\n", "vram.headroom_bytes"),
        ("model: [\n", "not valid"),
    ] {
        let files = MemFiles::with(&[("c.yaml", text)]);
        let err = with_files(&["--config", "c.yaml"], no_env, &files).unwrap_err().0;
        assert!(err.contains(says) && err.contains("c.yaml"), "{text}: {err}");
    }
}

/// The family sections are the file's half of family scope.
#[test]
fn a_files_family_section_applies_to_that_family_alone() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "reuse:\n  kv_host_pool_bytes: 8G\n  qwen38flashnext:\n    kv_host_pool_bytes: 1G\nngram:\n  hot_bytes: 4G\n",
    )]);
    let config = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(config.for_family(ModelFamily::FlashNext).unwrap().host_pool_bytes, GIB);
    assert_eq!(config.for_family(ModelFamily::Qwen38_27b).unwrap_err().0.contains("ngram.hot_bytes"), true);
    let (switched, dropped) = fit_to_family(&config, ModelFamily::Qwen38_27b).unwrap();
    assert_eq!((switched.host_pool_bytes, dropped), (8 * GIB, vec!["--ngram-hot-bytes".to_owned()]));
}

/// Every group struct and `Settings` derive their serde through the field
/// table: JSON and YAML round-trip, and a bad document is refused by name.
#[test]
fn the_settings_and_every_group_serialize_and_deserialize_in_both_formats() {
    let settings = config(&["--reuse-kv-host-pool-bytes", "3G", "--switch-known-models", "a=F:/a.ninfer", "--server-api-key", "k"])
        .settings()
        .clone();
    let json = serde_json::to_string(&settings).unwrap();
    assert_eq!(serde_json::from_str::<schema::Settings>(&json).unwrap(), settings);
    let yaml = serde_yaml::to_string(&settings).unwrap();
    assert_eq!(serde_yaml::from_str::<schema::Settings>(&yaml).unwrap(), settings);
    let reuse: schema::ReuseGroup = serde_json::from_str(r#"{"kv_host_pool_bytes": "3G"}"#).unwrap();
    assert_eq!(reuse, settings.reuse);
    let err = serde_json::from_str::<schema::ReuseGroup>(r#"{"kv_host_pool": 1}"#).unwrap_err().to_string();
    assert!(err.contains("reuse.kv_host_pool"), "{err}");
}

// ── config-file auto-discovery (spec config-v2/02) ───────────────────────

/// The per-user config directory's candidate, as discovery spells it here.
fn user_candidate() -> (&'static [(&'static str, &'static str)], &'static str) {
    if cfg!(windows) {
        (&[("APPDATA", "U")], "U/ignis/config.yaml")
    } else {
        (&[("XDG_CONFIG_HOME", "U")], "U/ignis/config.yaml")
    }
}

/// Spec config-v2/02, Testing: the working directory is found before the
/// user config directory when both hold a file; either is used when it is
/// the only one; none found is the no-file case, not an error.
#[test]
fn discovery_finds_the_working_directory_first_then_the_user_directory() {
    let (env, user_path) = user_candidate();
    let user = PathBuf::from("U").join("ignis").join("config.yaml");
    assert_eq!(user, PathBuf::from(user_path).components().collect::<PathBuf>());
    let both = MemFiles::with(&[("ignis.config.yaml", "server:\n  request_timeout: 11\n")]);
    both.files.lock().unwrap().insert(user.clone(), "server:\n  request_timeout: 22\n".to_owned());
    let found = with_files(&[], env_map(env), &both).unwrap();
    assert_eq!(found.request_timeout_secs, 11);
    assert_eq!(found.basis.sources().file_source, source::FileSource::Discovered(PathBuf::from("ignis.config.yaml")));

    let json_only = MemFiles::with(&[("ignis.config.json", r#"{"server": {"request_timeout": 33}}"#)]);
    assert_eq!(with_files(&[], env_map(env), &json_only).unwrap().request_timeout_secs, 33);

    let user_only = MemFiles::default();
    user_only.files.lock().unwrap().insert(user.clone(), "server:\n  request_timeout: 22\n".to_owned());
    let found = with_files(&[], env_map(env), &user_only).unwrap();
    assert_eq!((found.request_timeout_secs, found.basis.sources().file_source.kind()), (22, "discovered"));

    let none = with_files(&[], env_map(env), &MemFiles::default()).unwrap();
    assert_eq!(none.basis.sources().file_source, source::FileSource::None);
}

/// Spec config-v2/02, Testing: a file named by `--config` or `IGNIS_CONFIG`
/// short-circuits discovery entirely — no candidate is even looked at.
#[test]
fn a_named_file_short_circuits_discovery_without_looking() {
    let (env, _) = user_candidate();
    let files = MemFiles::with(&[("named.yaml", "server: {}\n"), ("ignis.config.yaml", "server:\n  request_timeout: 11\n")]);
    let named = with_files(&["--config", "named.yaml"], env_map(env), &files).unwrap();
    assert_eq!(named.request_timeout_secs, DEFAULT_REQUEST_TIMEOUT_SECS);
    assert_eq!(named.basis.sources().file_source.kind(), "explicit");
    assert!(files.looked_at.lock().unwrap().is_empty(), "{:?}", files.looked_at.lock().unwrap());
    let from_env = with_files(&[], env_map(&[("IGNIS_CONFIG", "named.yaml")]), &files).unwrap();
    assert_eq!(from_env.basis.sources().file_source, source::FileSource::Explicit(PathBuf::from("named.yaml")));
    assert!(files.looked_at.lock().unwrap().is_empty());
}

/// Spec config-v2/02, Testing: the startup line, for all three sources.
#[test]
fn the_startup_log_names_the_config_source_in_all_three_states() {
    use tracing_subscriber::layer::SubscriberExt;
    let (env, _) = user_candidate();
    let files = MemFiles::with(&[("named.yaml", "server: {}\n"), ("ignis.config.yaml", "server: {}\n")]);
    let cases = [
        (with_files(&["--config", "named.yaml"], env_map(env), &files).unwrap(), "explicit", "named.yaml"),
        (with_files(&[], env_map(env), &files).unwrap(), "discovered", "ignis.config.yaml"),
        (config(&[]), "none", "none"),
    ];
    for (config, source, path) in cases {
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        tracing::subscriber::with_default(subscriber, || log_source(&config));
        let lines = sink.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let event: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(event["event_name"], "ignis.config.source", "{event}");
        let field = |name: &str| event.get(name).or_else(|| event["attributes"].get(name)).cloned();
        assert_eq!(field("source"), Some(source.into()), "{event}");
        assert_eq!(field("path"), Some(path.into()), "{event}");
        assert_eq!(field("profile"), Some("rtx5090".into()), "{event}");
        assert_eq!(field("profile_by"), Some("auto".into()), "{event}");
        assert_eq!(field("card_total_bytes"), Some(profile::RTX_5090_TOTAL_BYTES.into()), "{event}");
    }
}

// ── hardware profiles (spec config-v2/02 §`--profile`) ───────────────────

/// The implicit default profile restates the hardcoded defaults: an unset
/// `--profile` changes nothing on the owner's machine.
#[test]
fn the_default_profile_changes_nothing() {
    let unset = config(&[]);
    let named = config(&["--profile", "rtx5090"]);
    assert_eq!(unset.settings(), named.settings());
    assert_eq!(unset.basis.sources().profile_name, "rtx5090");
    let headroom = unset.basis.resolution().origin("vram", "headroom_bytes").expect("the profile gave it");
    assert_eq!(headroom.source, source::Source::Profile);
}

/// Spec config-v2/02, Testing: a profile's value resolves exactly where no
/// flag, env var or file names the field, and a profile defined in the file
/// resolves by the same path as a built-in one.
#[test]
fn a_profile_value_applies_only_where_nothing_else_names_the_field() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "profiles:\n  small-card:\n    vram:\n      headroom_bytes: 3G\n    reuse:\n      kv_host_pool_bytes: 1G\n      qwen38flashnext:\n        kv_host_pool_bytes: 512M\n",
    )]);
    let profiled = with_files(&["--config", "c.yaml", "--profile", "small-card"], no_env, &files).unwrap();
    assert_eq!(profiled.vram, VramMode::Derived { headroom_bytes: 3 * GIB });
    assert_eq!(profiled.host_pool_bytes, GIB);
    assert_eq!(profiled.for_family(ModelFamily::FlashNext).unwrap().host_pool_bytes, 512 << 20, "a profile has family sections too");
    let flag = with_files(&["--config", "c.yaml", "--profile", "small-card", "--vram-headroom-bytes", "2G"], no_env, &files).unwrap();
    assert_eq!(flag.vram, VramMode::Derived { headroom_bytes: 2 * GIB }, "a flag over the profile");
    let env = env_map(&[("IGNIS_VRAM_HEADROOM_BYTES", "4G")]);
    assert_eq!(with_files(&["--config", "c.yaml", "--profile", "small-card"], env, &files).unwrap().vram, VramMode::Derived { headroom_bytes: 4 * GIB });
    // A profile value is a default: an operator's budget wins over its
    // headroom without the two being refused as a pair.
    let budget = with_files(&["--config", "c.yaml", "--profile", "small-card", "--vram-budget-bytes", "20G"], no_env, &files).unwrap();
    assert_eq!(budget.vram, VramMode::Explicit { budget_bytes: 20 * GIB, allow_oversubscription: false });
}

#[test]
fn the_file_value_wins_over_its_own_profile_and_the_profile_is_named_by_flag_env_or_file() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "profile: from-file\nvram:\n  headroom_bytes: 5G\nreuse:\n  kv_host_pool_bytes: 3G\nprofiles:\n  from-file:\n    reuse:\n      kv_host_pool_bytes: 1G\n      retained_device: 2\n  from-env:\n    reuse:\n      retained_device: 4\n",
    )]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.basis.sources().profile_name, "from-file");
    assert_eq!(from_file.host_pool_bytes, 3 * GIB, "the file over its profile");
    assert_eq!(from_file.retained_device_slots, 2);
    let env = env_map(&[("IGNIS_PROFILE", "from-env")]);
    assert_eq!(with_files(&["--config", "c.yaml"], env, &files).unwrap().retained_device_slots, 4, "the env var over the file's choice");
    let env = env_map(&[("IGNIS_PROFILE", "from-env")]);
    assert_eq!(with_files(&["--config", "c.yaml", "--profile", "from-file"], env, &files).unwrap().retained_device_slots, 2, "the flag over the env var");
    let err = with_files(&["--config", "c.yaml", "--profile", "no-such-card"], no_env, &files).unwrap_err().0;
    assert!(err.contains("`no-such-card`") && err.contains("from-env, from-file, rtx-12gb, rtx-16gb, rtx-24gb, rtx5090"), "{err}");
    assert!(refused(&["--profile", "nope"]).contains("rtx5090"));
}

/// A profile and the family scope compose (spec config-v2/02 AC 10): the
/// card's shape from the profile, each model's on top from the file.
#[test]
fn a_family_override_wins_over_the_profile() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "profile: card\nreuse:\n  qwen38flashnext:\n    kv_host_pool_bytes: 1G\nprofiles:\n  card:\n    reuse:\n      kv_host_pool_bytes: 6G\n",
    )]);
    let config = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(config.for_family(ModelFamily::Qwen38_27b).unwrap().host_pool_bytes, 6 * GIB, "the card's");
    assert_eq!(config.for_family(ModelFamily::FlashNext).unwrap().host_pool_bytes, GIB, "the model's over the card's");
}

// ── the n-gram cache and KV-disk ─────────────────────────────────────────

/// The n-gram cache is on and beside the model by default; `model` says so
/// explicitly, `auto` is the OS cache directory, anything else a directory;
/// flags win over the environment; bad values are refused.
#[test]
fn ngram_cache_defaults_flags_env_and_invalid_values() {
    use ignis_core::ngram_cache::CacheLocation;
    let default = config(&[]);
    assert!(default.ngram_cache.enabled);
    assert_eq!(default.ngram_cache.location, CacheLocation::Model);

    let env = env_map(&[("IGNIS_NGRAM_PERSIST", "false"), ("IGNIS_NGRAM_PERSIST_PATH", "custom")]);
    let config_env = expect_config(resolve(&[], &env).unwrap());
    assert!(!config_env.ngram_cache.enabled);
    assert_eq!(config_env.ngram_cache.location, CacheLocation::Directory(PathBuf::from("custom")));

    let flags = args(&["--ngram-persist", "true", "--ngram-persist-path", "auto"]);
    let config_flags = expect_config(resolve(&flags, &env).unwrap());
    assert!(config_flags.ngram_cache.enabled);
    assert_eq!(config_flags.ngram_cache.location, CacheLocation::Auto);

    let config_model = expect_config(resolve(&args(&["--ngram-persist-path", "model"]), &env).unwrap());
    assert_eq!(config_model.ngram_cache.location, CacheLocation::Model);
    // A bool's flag may stand bare.
    assert!(config(&["--ngram-persist"]).ngram_cache.enabled);
    // An empty value is an unset one, as everywhere.
    assert_eq!(config(&["--ngram-persist-path", ""]).ngram_cache.location, CacheLocation::Model);

    for flags in [vec!["--ngram-persist", "yes"], vec!["--ngram-persist-path"]] {
        assert!(resolve(&args(&flags), no_env).is_err(), "{flags:?}");
    }
}

/// KV-disk (spec vram-budget/03): unnamed is the family's budget and restore
/// floor, and beside the model; a size or `0`, a token count, `model`, `auto`
/// or a directory by flag or environment, the flag winning; a bad size or
/// floor is refused.
#[test]
fn kv_disk_defaults_flags_env_and_invalid_values() {
    use ignis_core::ngram_cache::CacheLocation;
    let default = config(&[]);
    assert_eq!((default.kv_disk_bytes, default.kv_disk_restore_floor_tokens), (None, None), "the family's");
    assert_eq!(default.kv_disk_location, CacheLocation::Model);

    let env = env_map(&[("IGNIS_KV_DISK_BYTES", "8G"), ("IGNIS_KV_DISK_PATH", "auto"), ("IGNIS_KV_DISK_RESTORE_FLOOR_TOKENS", "2048")]);
    let from_env = expect_config(resolve(&[], &env).unwrap());
    assert_eq!((from_env.kv_disk_bytes, from_env.kv_disk_restore_floor_tokens), (Some(8 << 30), Some(2048)));
    assert_eq!(from_env.kv_disk_location, CacheLocation::Auto);

    let flags = args(&["--kv-disk-bytes", "0", "--kv-disk-path", "D:/kv", "--kv-disk-restore-floor-tokens", "4096"]);
    let from_flags = expect_config(resolve(&flags, &env).unwrap());
    assert_eq!(from_flags.kv_disk_restore_floor_tokens, Some(4096));
    assert_eq!(from_flags.kv_disk_bytes, Some(0), "0 is off, and the flag wins");
    assert_eq!(from_flags.kv_disk_location, CacheLocation::Directory(PathBuf::from("D:/kv")));

    let model = expect_config(resolve(&args(&["--kv-disk-path", "model"]), &env).unwrap());
    assert_eq!(model.kv_disk_location, CacheLocation::Model);

    for flags in [
        vec!["--kv-disk-bytes", "lots"],
        vec!["--kv-disk-bytes"],
        vec!["--kv-disk-path"],
        vec!["--kv-disk-restore-floor-tokens", "0"],
    ] {
        assert!(resolve(&args(&flags), no_env).is_err(), "{flags:?}");
    }
    assert!(resolve(&[], &env_map(&[("IGNIS_KV_DISK_BYTES", "-1")])).is_err());
    assert!(help().contains("--kv-disk-bytes") && help().contains("--kv-disk-path"));
}

// ── precedence, aliases and the CLI's own flags ──────────────────────────

#[test]
fn no_args_no_env_falls_back_to_defaults() {
    let config = config(&[]);
    assert_eq!(config.model, DEFAULT_MODEL);
    assert!(!config.model_named);
    assert_eq!(config.bind, DEFAULT_BIND);
    assert_eq!(config.artifact, None);
    assert!(config.enable_thinking);
    assert_eq!(config.reasoning_effort, None);
    assert_eq!(config.prefill_chunk, DEFAULT_PREFILL_CHUNK);
    assert_eq!(config.max_context, DEFAULT_MAX_CONTEXT);
    assert_eq!(config.kv_format, KvFormat::HqE8_2b);
    assert_eq!(config.kv_pool, None, "the KV pool policy's size");
    assert!(config.allow_expert_cache_below_floor, "GitHub #923: below the floor, a warning");
    assert_eq!(config.vram, VramMode::Derived { headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES });
    assert_eq!(config.host_pool_bytes, DEFAULT_HOST_POOL_BYTES);
    assert_eq!(config.speculation, None);
    assert_eq!(config.request_timeout_secs, DEFAULT_REQUEST_TIMEOUT_SECS);
    assert_eq!(config.switch_drain_timeout_secs, DEFAULT_SWITCH_DRAIN_TIMEOUT_SECS);
    assert!(config.allow_model_switch);
    assert!(config.known_models.is_empty());
    assert_eq!(config.basis.family(), None);
}

#[test]
fn env_only_wins_over_defaults() {
    let env = env_map(&[
        ("IGNIS_MODEL_ID", "custom-model"),
        ("IGNIS_SERVER_BIND", "0.0.0.0:9000"),
        ("IGNIS_MODEL_ARTIFACT", "/path/to.ninfer"),
        ("IGNIS_MODEL_ENABLE_THINKING", "false"),
        ("IGNIS_MODEL_REASONING_EFFORT", "low"),
    ]);
    let config = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(config.model, "custom-model");
    assert!(config.model_named);
    assert_eq!(config.bind, "0.0.0.0:9000");
    assert_eq!(config.artifact, Some(PathBuf::from("/path/to.ninfer")));
    assert!(!config.enable_thinking);
    assert_eq!(config.reasoning_effort, Some(ReasoningEffort::Low));
}

#[test]
fn flag_only_wins_over_defaults() {
    let config = config(&[
        "--model-id",
        "flag-model",
        "--server-bind",
        "0.0.0.0:1234",
        "--model-artifact",
        "/flag/artifact.ninfer",
        "--model-enable-thinking",
        "false",
        "--model-reasoning-effort",
        "high",
    ]);
    assert_eq!(config.model, "flag-model");
    assert_eq!(config.bind, "0.0.0.0:1234");
    assert_eq!(config.artifact, Some(PathBuf::from("/flag/artifact.ninfer")));
    assert!(!config.enable_thinking);
    assert_eq!(config.reasoning_effort, Some(ReasoningEffort::High));
}

/// ADR 0046 renamed every flag into its group, with one spelling per field:
/// the old short aliases went with the old names.
#[test]
fn the_old_short_aliases_and_flat_names_are_refused() {
    for flag in ["-m", "-b", "-a", "--model", "--bind", "--artifact", "--kv-host-pool-bytes", "--no-ui"] {
        let err = refused(&[flag, "x"]);
        assert!(err.contains(&format!("`{flag}`")), "{err}");
    }
    assert!(refused(&["--kv-host-pool-bytes", "8G"]).contains("`--reuse-kv-host-pool-bytes`"), "a hint at the new name");
}

#[test]
fn the_retired_telemetry_sink_flag_is_refused_and_its_env_var_ignored() {
    // ADR 0025: the interval counters are a log event now, so there is no
    // separate sink to point anywhere. A leftover `--telemetry` in a launch
    // script must fail loudly rather than be silently dropped.
    for flag in ["--telemetry", "-t"] {
        let err = refused(&[flag, "/tmp/telemetry.jsonl"]);
        assert!(err.contains(flag), "{err}");
    }
    let env = env_map(&[("IGNIS_TELEMETRY", "/tmp/telemetry.jsonl")]);
    assert_eq!(
        resolve(&[], env).expect("resolve"),
        resolve(&[], no_env).expect("resolve"),
        "IGNIS_TELEMETRY no longer changes the resolved config"
    );
    assert!(!help().contains("telemetry"), "help must not document it");
}

#[test]
fn a_flag_wins_over_a_matching_env_var_per_field_independently() {
    let env = env_map(&[("IGNIS_SERVER_BIND", "0.0.0.0:9000"), ("IGNIS_MODEL_ARTIFACT", "/env/artifact.ninfer")]);
    let config = expect_config(resolve(&args(&["--server-bind", "0.0.0.0:1234"]), env).expect("resolve"));
    assert_eq!(config.bind, "0.0.0.0:1234", "flag must win over env");
    assert_eq!(
        config.artifact,
        Some(PathBuf::from("/env/artifact.ninfer")),
        "env must still apply to a field the flag didn't touch"
    );
}

#[test]
fn an_unrecognized_flag_is_a_config_error() {
    assert!(refused(&["--nope"]).contains("--nope"));
}

#[test]
fn a_flag_missing_its_value_is_a_config_error() {
    assert!(refused(&["--server-bind"]).contains("--server-bind"));
}

#[test]
fn an_invalid_enable_thinking_is_refused_naming_where_it_came_from() {
    let flag_err = refused(&["--model-enable-thinking", "nope"]);
    assert!(flag_err.starts_with("`--model-enable-thinking` ") && flag_err.contains("`nope`"), "{flag_err}");
    let env_err = resolve(&[], env_map(&[("IGNIS_MODEL_ENABLE_THINKING", "nope")])).unwrap_err().0;
    assert_eq!(
        env_err.replacen("IGNIS_MODEL_ENABLE_THINKING", "--model-enable-thinking", 1),
        flag_err,
        "one reason, whichever way it arrived"
    );
}

#[test]
fn the_thinking_budget_ships_on_and_off_turns_it_off() {
    // Spec server/08: a measured default, so that a client that knows
    // nothing of the extension still gets an answer at `xhigh`.
    assert_eq!(config(&[]).thinking_budget, Some(DEFAULT_THINKING_BUDGET));
    assert_eq!(DEFAULT_THINKING_BUDGET, 32_768);
    // An empty env var is an unset one, as for the other defaults.
    let from_empty = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_THINKING_BUDGET", "")])).expect("resolve"));
    assert_eq!(from_empty.thinking_budget, Some(DEFAULT_THINKING_BUDGET));
    // `off`, by flag or by env: no default budget at all.
    assert_eq!(config(&["--model-thinking-budget", "off"]).thinking_budget, None);
    let off = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_THINKING_BUDGET", "off")])).expect("resolve"));
    assert_eq!(off.thinking_budget, None);
    // A number, and the flag over the env var.
    let env = env_map(&[("IGNIS_MODEL_THINKING_BUDGET", "off")]);
    let flag = expect_config(resolve(&args(&["--model-thinking-budget", "12288"]), env).expect("resolve"));
    assert_eq!(flag.thinking_budget, Some(12288));
    let six = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_THINKING_BUDGET", "6144")])).expect("resolve"));
    assert_eq!(six.thinking_budget, Some(6144));
}

#[test]
fn a_thinking_budget_that_is_neither_a_count_nor_off_refuses_the_start() {
    for bad in ["0", "-1", "lots", "8k", "OFF"] {
        let err = refused(&["--model-thinking-budget", bad]);
        assert!(err.contains("off") && err.contains(bad), "{bad}: the message names the way to say none: {err}");
    }
}

#[test]
fn the_help_names_the_thinking_budget_default_and_off() {
    let block = help_block("--model-thinking-budget");
    assert!(block.contains("IGNIS_MODEL_THINKING_BUDGET"), "{block}");
    assert!(block.contains(&format!("default: {DEFAULT_THINKING_BUDGET}")), "{block}");
    assert!(block.contains("off"), "{block}");
}

/// GitHub #307: the help names Flash-Next's MTP backend and its row budget,
/// so an operator finds them without the user docs.
#[test]
fn the_help_names_mtp_and_the_draft_row_budget() {
    let spec = help_block("--spec-backend");
    assert!(spec.contains("mtp") && spec.contains("off"), "{spec}");
    let rows = help_block("--spec-draft-rows");
    assert!(rows.contains("IGNIS_SPEC_DRAFT_ROWS"), "{rows}");
    assert!(rows.contains(&format!("0 (= {FLASH_NEXT_DEFAULT_VERIFY_ROWS})")), "{rows}");
    assert!(rows.contains(&format!("2..={FLASH_NEXT_MAX_VERIFY_ROWS}")), "{rows}");
}

#[test]
fn an_invalid_reasoning_effort_is_refused_naming_every_value() {
    let err = refused(&["--model-reasoning-effort", "nonsense"]);
    assert!(err.contains("--model-reasoning-effort") && err.contains("nonsense") && err.contains("xhigh"), "{err}");
    let env_err = resolve(&[], env_map(&[("IGNIS_MODEL_REASONING_EFFORT", "nonsense")])).unwrap_err().0;
    assert!(env_err.starts_with("`IGNIS_MODEL_REASONING_EFFORT`"), "{env_err}");
}

#[test]
fn help_short_circuits_before_other_flags_are_validated() {
    assert!(matches!(resolve(&args(&["--help", "--nonsense"]), no_env).expect("resolve"), ConfigOutcome::Help(_)));
}

#[test]
fn help_short_circuits_even_where_it_would_otherwise_be_consumed_as_a_value() {
    // `--server-bind` normally requires a following value; `--help` still
    // wins rather than being swallowed as that value.
    assert!(matches!(resolve(&args(&["--server-bind", "--help"]), no_env).expect("resolve"), ConfigOutcome::Help(_)));
}

#[test]
fn help_alias_short_circuits_too() {
    assert!(matches!(resolve(&args(&["-h"]), no_env).expect("resolve"), ConfigOutcome::Help(_)));
}

#[test]
fn version_short_circuits_before_other_flags_are_validated() {
    assert!(matches!(resolve(&args(&["--version", "--nonsense"]), no_env).expect("resolve"), ConfigOutcome::Version(_)));
}

#[test]
fn version_alias_short_circuits_too() {
    assert!(matches!(resolve(&args(&["-V"]), no_env).expect("resolve"), ConfigOutcome::Version(_)));
}

// ── the engine-shape fields (GitHub #87) ─────────────────────────────────

#[test]
fn the_default_context_admits_a_32k_prompt_plus_a_generation_budget() {
    // G2's largest cell is a 32,768-token prompt; the default cap must admit
    // it *and* leave room to generate, without editing code.
    let config = config(&[]);
    assert!(config.max_context > 32_768, "{}", config.max_context);
    // The pool is the policy's, which the load's plan refuses when it cannot
    // hold one such sequence (GitHub #210, ADR 0045).
    assert_eq!(config.kv_pool, None);
}

#[test]
fn the_engine_shape_env_vars_win_over_the_defaults() {
    let env = env_map(&[("IGNIS_MODEL_PREFILL_CHUNK", "2048"), ("IGNIS_MODEL_MAX_CONTEXT", "16384")]);
    let config = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(config.prefill_chunk, 2048);
    assert_eq!(config.max_context, 16_384);
}

#[test]
fn the_engine_shape_flags_win_over_their_env_vars() {
    let env = env_map(&[("IGNIS_MODEL_PREFILL_CHUNK", "2048"), ("IGNIS_MODEL_MAX_CONTEXT", "16384")]);
    let a = args(&["--model-prefill-chunk", "128", "--model-max-context", "8192"]);
    let config = expect_config(resolve(&a, env).expect("resolve"));
    assert_eq!(config.prefill_chunk, 128, "flag must win over env");
    assert_eq!(config.max_context, 8_192, "flag must win over env");
}

#[test]
fn the_decode_share_is_a_percent_below_100_and_unset_by_default() {
    // GitHub #306: unset, the model family's own (`EngineShape::for_family`).
    assert_eq!(config(&[]).decode_share_percent, None);
    assert_eq!(config(&["--model-decode-share", "50"]).decode_share_percent, Some(50));
    let zero = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_DECODE_SHARE", "0")])).expect("resolve"));
    assert_eq!(zero.decode_share_percent, Some(0), "0 is ADR 0018's one round per chunk");
    for bad in ["100", "150", "-1", "0.5", "half"] {
        let err = refused(&["--model-decode-share", bad]);
        assert!(err.contains("--model-decode-share") && err.contains(bad), "{bad}: {err}");
    }
}

#[test]
fn the_overtake_share_is_a_percent_below_100_and_25_by_default() {
    // GitHub #777: 25, the measured default; 0 is no overtake, the prefill
    // lane as before.
    assert_eq!(config(&[]).overtake_share_percent, 25);
    assert_eq!(config(&["--model-overtake-share", "0"]).overtake_share_percent, 0);
    assert_eq!(config(&["--model-overtake-share", "20"]).overtake_share_percent, 20);
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_OVERTAKE_SHARE", "30")])).expect("resolve"));
    assert_eq!(env.overtake_share_percent, 30);
    let files = MemFiles::with(&[("c.yaml", "model:
  overtake_share: 10
  qwen38flashnext:
    overtake_share: 40
")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(file.overtake_share_percent, 10, "the general value");
    assert_eq!(file.for_family(ModelFamily::FlashNext).unwrap().overtake_share_percent, 40, "Flash-Next's own");
    assert_eq!(config(&["--qwen38flashnext-model-overtake-share", "50"]).overtake_share_percent, 25, "scoped to Flash-Next");
    for bad in ["100", "150", "-1", "0.5", "half"] {
        let err = refused(&["--model-overtake-share", bad]);
        assert!(err.contains("--model-overtake-share") && err.contains(bad), "{bad}: {err}");
    }
}

#[test]
fn the_overtake_pass_cap_is_at_least_1_and_2_by_default() {
    assert_eq!(config(&[]).overtake_max_passes, 2);
    assert_eq!(config(&["--model-overtake-max-passes", "1"]).overtake_max_passes, 1);
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_OVERTAKE_MAX_PASSES", "5")])).expect("resolve"));
    assert_eq!(env.overtake_max_passes, 5);
    let files = MemFiles::with(&[("c.yaml", "model:
  overtake_max_passes: 3
")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().overtake_max_passes, 3);
    for bad in ["0", "-1", "many"] {
        let err = refused(&["--model-overtake-max-passes", bad]);
        assert!(err.contains("--model-overtake-max-passes") && err.contains(bad), "{bad}: {err}");
    }
}

#[test]
fn the_decision_temperature_is_1_by_default_each_models_own_and_refused_out_of_its_range() {
    // GitHub #1004: kept in thousandths, as every decimal field is.
    assert_eq!(config(&[]).decision_temperature_milli, 1_000, "1: what a decision reports is the model's own");
    assert_eq!(config(&["--model-decision-temperature", "1.5"]).decision_temperature_milli, 1_500);
    assert_eq!(config(&["--model-decision-temperature", "0.1"]).decision_temperature_milli, 100);
    assert_eq!(config(&["--model-decision-temperature", "10"]).decision_temperature_milli, 10_000);
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_DECISION_TEMPERATURE", "2")])).expect("resolve"));
    assert_eq!(env.decision_temperature_milli, 2_000);
    // One value for each text model: a section of the file, or a flag scoped
    // to the family, sets one model's and leaves the others at the general.
    let files = MemFiles::with(&[("c.yaml", "model:
  decision_temperature: 1.25
  qwen435ba3b:
    decision_temperature: 1.6
  qwen38flashnext:
    decision_temperature: 0.8
")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(file.decision_temperature_milli, 1_250, "the general value");
    assert_eq!(file.for_family(ModelFamily::Qwen38_27b).unwrap().decision_temperature_milli, 1_250, "the 27B's");
    assert_eq!(file.for_family(ModelFamily::Qwen4_35bA3b).unwrap().decision_temperature_milli, 1_600, "Qwen4-35B-A3B's own");
    assert_eq!(file.for_family(ModelFamily::FlashNext).unwrap().decision_temperature_milli, 800, "Flash-Next's own");
    let scoped = config(&["--qwen435ba3b-model-decision-temperature", "1.4"]);
    assert_eq!(scoped.decision_temperature_milli, 1_000, "scoped to Qwen4-35B-A3B");
    assert_eq!(scoped.for_family(ModelFamily::Qwen4_35bA3b).unwrap().decision_temperature_milli, 1_400);
    // No logit is divided by 0, and none by a value that turns every answer
    // into a certainty or into a coin.
    for bad in ["0", "0.05", "10.5", "-1", "hot"] {
        let err = refused(&["--model-decision-temperature", bad]);
        assert!(err.contains("--model-decision-temperature") && err.contains(bad), "{bad}: {err}");
    }
}

#[test]
fn the_head_sizes_are_unset_by_default_each_models_own_and_counted_in_image_cells() {
    // GitHub #1011: unset, the loaded file's calibration says.
    let unset = config(&[]);
    assert_eq!((unset.point_head_cells, unset.box_head_cells), (None, None));
    let set = config(&["--model-point-head-cells", "4096", "--model-box-head-cells", "9216"]);
    assert_eq!((set.point_head_cells, set.box_head_cells), (Some(4_096), Some(9_216)));
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_POINT_HEAD_CELLS", "6400")])).expect("resolve"));
    assert_eq!(env.point_head_cells, Some(6_400));
    let files = MemFiles::with(&[("c.yaml", "model:
  qwen435ba3b:
    point_head_cells: 2304
")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(file.point_head_cells, None, "the general value");
    assert_eq!(file.for_family(ModelFamily::Qwen4_35bA3b).unwrap().point_head_cells, Some(2_304), "Qwen4-35B-A3B's own");
    assert_eq!(file.for_family(ModelFamily::Qwen38_27b).unwrap().point_head_cells, None, "the 27B's untouched");
    // GitHub #1027: the size a smaller image is enlarged from, the same way.
    assert_eq!(unset.point_enlarge_cells, None);
    assert_eq!(config(&["--model-point-enlarge-cells", "2304"]).point_enlarge_cells, Some(2_304));
    let scoped = config(&["--qwen435ba3b-model-point-enlarge-cells", "4096"]);
    assert_eq!(scoped.point_enlarge_cells, None, "scoped to Qwen4-35B-A3B");
    assert_eq!(scoped.for_family(ModelFamily::Qwen4_35bA3b).unwrap().point_enlarge_cells, Some(4_096));
    for bad in ["0", "-1", "many", "2.5"] {
        let err = refused(&["--model-point-enlarge-cells", bad]);
        assert!(err.contains("--model-point-enlarge-cells") && err.contains(bad), "{bad}: {err}");
        let err = refused(&["--model-point-head-cells", bad]);
        assert!(err.contains("--model-point-head-cells") && err.contains(bad), "{bad}: {err}");
    }
}

#[test]
fn an_unaligned_prefill_chunk_is_a_usage_error() {
    // The alignment rule is the reference's own; an unaligned width is
    // rejected before any loader work, not at the first long prompt.
    let err = refused(&["--model-prefill-chunk", "1000"]);
    assert!(err.contains("128"), "the message must name the rule: {err}");
    assert!(err.contains("1000"), "the message must name the value: {err}");
}

#[test]
fn a_zero_prefill_chunk_is_a_usage_error() {
    assert!(refused(&["--model-prefill-chunk", "0"]).contains("nonzero"));
}

#[test]
fn a_non_numeric_prefill_chunk_is_a_usage_error() {
    assert!(refused(&["--model-prefill-chunk", "wide"]).contains("--model-prefill-chunk"));
}

#[test]
fn an_invalid_prefill_chunk_env_var_is_a_usage_error_too() {
    // Same rule whichever way the value arrived: the env var is not a back
    // door around the validation.
    let err = resolve(&[], env_map(&[("IGNIS_MODEL_PREFILL_CHUNK", "300")])).expect_err("must reject");
    assert!(err.0.contains("128") && err.0.contains("IGNIS_MODEL_PREFILL_CHUNK"), "{err}");
}

#[test]
fn the_solo_width_is_auto_unless_named_or_pinned_by_the_8x_class_profiles() {
    // GitHub #489: a flag, its env var or a family's section names a width.
    assert_eq!(config(&[]).prefill_chunk_solo, SoloWidth::Auto);
    assert_eq!(config(&["--model-prefill-chunk-solo", "8192"]).prefill_chunk_solo, SoloWidth::Tokens(8192));
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_PREFILL_CHUNK_SOLO", "4096")])).expect("resolve"));
    assert_eq!(env.prefill_chunk_solo, SoloWidth::Tokens(4096));
    let scoped = config(&["--qwen38-model-prefill-chunk-solo", "4096"]);
    assert_eq!(scoped.for_family(ModelFamily::Qwen38_27b).unwrap().prefill_chunk_solo, SoloWidth::Tokens(4096));
    assert_eq!(scoped.for_family(ModelFamily::FlashNext).unwrap().prefill_chunk_solo, SoloWidth::Auto, "the 27B's section");
    // The Blackwell profiles name none: `auto`, which is the prefill chunk
    // there. The 12, 16 and 24 GB classes pin the 27B's to its chunk, one
    // width, the KV pool before a wider chunk (the owner, 2026-11-06, and
    // spec #630).
    for (profile, qwen) in [
        ("rtx5090", SoloWidth::Auto),
        ("rtxpro6000", SoloWidth::Auto),
        ("dgx-spark", SoloWidth::Auto),
        ("rtx-12gb", SoloWidth::Tokens(512)),
        ("rtx-16gb", SoloWidth::Tokens(1024)),
        ("rtx-24gb", SoloWidth::Tokens(2048)),
    ] {
        let named = config(&["--profile", profile]);
        let s27 = named.for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!(s27.prefill_chunk_solo, qwen, "{profile}");
        assert_eq!(crate::runtime::EngineShape::from(&s27).solo_width(), s27.prefill_chunk, "{profile}: one width");
        assert_eq!(named.for_family(ModelFamily::FlashNext).unwrap().prefill_chunk_solo, SoloWidth::Auto, "{profile} Flash-Next");
    }
}

#[test]
fn an_unaligned_zero_or_non_numeric_solo_width_is_a_usage_error() {
    let err = refused(&["--model-prefill-chunk-solo", "1000"]);
    assert!(err.contains("128") && err.contains("1000") && err.contains("--model-prefill-chunk-solo"), "{err}");
    assert!(refused(&["--model-prefill-chunk-solo", "0"]).contains("nonzero"));
    assert!(refused(&["--model-prefill-chunk-solo", "wide"]).contains("auto"));
}

#[test]
fn a_solo_width_narrower_than_a_named_prefill_chunk_is_refused_naming_both() {
    // GitHub #489: the operator named two widths that contradict each other.
    let err = refused(&["--model-prefill-chunk", "4096", "--model-prefill-chunk-solo", "2048"]);
    assert!(err.contains("--model-prefill-chunk-solo 2048") && err.contains("--model-prefill-chunk 4096"), "{err}");
    let err = refused(&["--qwen38flashnext-model-prefill-chunk", "8192", "--model-prefill-chunk-solo", "4096"]);
    assert!(err.contains("--model-prefill-chunk-solo 4096") && err.contains("--qwen38flashnext-model-prefill-chunk 8192"), "{err}");
    // As wide as the chunk is the chunk itself.
    let equal = config(&["--model-prefill-chunk", "2048", "--model-prefill-chunk-solo", "2048"]);
    assert_eq!(equal.prefill_chunk_solo, SoloWidth::Tokens(2048));
}

#[test]
fn a_solo_width_narrower_than_a_profiles_prefill_chunk_starts_and_follows_it() {
    // Below a chunk the profile gave -- Flash-Next's 8,192 under `rtx5090`,
    // for a width named for every model -- the start goes on, and the load
    // runs the chunk (`EngineShape::solo_width`, its line says so).
    let named = config(&["--profile", "rtx5090", "--model-prefill-chunk-solo", "4096"]);
    let flash = named.for_family(ModelFamily::FlashNext).unwrap();
    assert_eq!((flash.prefill_chunk, flash.prefill_chunk_solo), (8192, SoloWidth::Tokens(4096)));
    let shape = crate::runtime::EngineShape::from(&flash);
    assert_eq!(shape.solo_width(), 8192);
    assert_eq!(shape.solo_text(flash.prefill_chunk_solo), "prefill_chunk_solo 4096 -> 8192 (= prefill_chunk)");
    assert_eq!(crate::runtime::EngineShape::from(&named.for_family(ModelFamily::Qwen38_27b).unwrap()).solo_width(), 4096);
}

#[test]
fn a_solo_width_wider_than_the_context_is_refused() {
    let err = refused(&["--model-max-context", "8192", "--model-prefill-chunk-solo", "16384"]);
    assert!(err.contains("--model-prefill-chunk-solo 16384") && err.contains("--model-max-context 8192"), "{err}");
}

/// GitHub #935: `model.prefill_chunk_solo_wait`, read by no load since
/// GitHub #954's review of #946 but accepted so a configuration that names
/// it still starts, is 200 unless named, from its flag or its environment
/// variable; below 100 is
/// refused by name, and a named value refuses the 27B's and Flash-Next's
/// starts, whose `auto` it does not bound.
#[test]
fn the_solo_wait_bound_is_two_prefill_chunks_unless_named_and_qwen4s_alone() {
    let qwen4 = |config: &Config| config.for_family(ModelFamily::Qwen4_35bA3b).expect("starts Qwen4-35B-A3B").prefill_chunk_solo_wait;
    assert_eq!(qwen4(&config(&[])), 200);
    assert_eq!(qwen4(&config(&["--model-prefill-chunk-solo-wait", "400"])), 400);
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_PREFILL_CHUNK_SOLO_WAIT", "300")])).expect("resolve"));
    assert_eq!(qwen4(&env), 300);
    let err = refused(&["--model-prefill-chunk-solo-wait", "99"]);
    assert!(err.contains("--model-prefill-chunk-solo-wait") && err.contains("100"), "{err}");
    let named = config(&["--model-prefill-chunk-solo-wait", "400"]);
    for (family, name) in [(ModelFamily::Qwen38_27b, "Qwen3.8-27B"), (ModelFamily::FlashNext, "Qwen3.8-Flash-Next")] {
        let err = served_model_for(&named, family).expect_err("Qwen4-35B-A3B's").0;
        assert!(err.contains("--model-prefill-chunk-solo-wait") && err.contains(name), "{family:?}: {err}");
        assert!(served_model_for(&config(&[]), family).is_ok(), "{family:?}: unnamed");
    }
}

/// GitHub #946 (decision D of spec #954): the wait bound Qwen4-35B-A3B's
/// adaptive solo width holds a span to is 2,000 ms unless named (decision D as amended by the owner), from its
/// flag or its environment variable, on every built-in profile; 0 and more
/// than a minute are refused by name, and a named value refuses the 27B's and
/// Flash-Next's starts, whose solo width it does not bound.
#[test]
fn the_solo_read_s_wait_bound_is_two_seconds_unless_named_and_qwen4s_alone() {
    let qwen4 = |config: &Config| config.for_family(ModelFamily::Qwen4_35bA3b).expect("starts Qwen4-35B-A3B").prefill_solo_wait_ms;
    assert_eq!(qwen4(&config(&[])), 2000);
    for profile in ["rtx5090", "rtx-24gb", "rtx-16gb", "rtx-12gb"] {
        assert_eq!(qwen4(&config(&["--profile", profile])), 2000, "{profile}");
    }
    assert_eq!(qwen4(&config(&["--model-prefill-solo-wait-ms", "600"])), 600);
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_PREFILL_SOLO_WAIT_MS", "1500")])).expect("resolve"));
    assert_eq!(qwen4(&env), 1500);
    for refused_value in ["0", "60001"] {
        let err = refused(&["--model-prefill-solo-wait-ms", refused_value]);
        assert!(err.contains("--model-prefill-solo-wait-ms"), "{refused_value}: {err}");
    }
    let named = config(&["--model-prefill-solo-wait-ms", "600"]);
    for (family, name) in [(ModelFamily::Qwen38_27b, "Qwen3.8-27B"), (ModelFamily::FlashNext, "Qwen3.8-Flash-Next")] {
        let err = served_model_for(&named, family).expect_err("Qwen4-35B-A3B's").0;
        assert!(err.contains("--model-prefill-solo-wait-ms") && err.contains(name), "{family:?}: {err}");
    }
}

#[test]
fn a_zero_max_context_is_a_usage_error() {
    assert!(refused(&["--model-max-context", "0"]).contains("--model-max-context"));
}

// ── the default max_tokens (ADR 0045, GitHub #309) ───────────────────────

#[test]
fn the_default_max_tokens_is_38912_and_takes_a_value_from_every_spelling() {
    assert_eq!(config(&[]).default_max_tokens, 38_912);
    // AC 10: a non-default value, 8,192, from the flag and from the env var
    // in turn (make's knob: `mk/flags-selftest.sh`).
    assert_eq!(config(&["--model-default-max-tokens", "8192"]).default_max_tokens, 8_192);
    let env = env_map(&[("IGNIS_MODEL_DEFAULT_MAX_TOKENS", "8192")]);
    assert_eq!(expect_config(resolve(&[], &env).expect("resolve")).default_max_tokens, 8_192);
    let flag = expect_config(resolve(&args(&["--model-default-max-tokens", "4096"]), &env).expect("resolve"));
    assert_eq!(flag.default_max_tokens, 4_096, "the flag wins over the env var");
    assert_eq!(config(&["--model-default-max-tokens", "0"]).default_max_tokens, 0, "0 is none");
    // Past the context it is accepted: the scheduler clamps it to what each
    // prompt leaves, so it acts as the context.
    let past = config(&["--model-max-context", "40960", "--model-default-max-tokens", "1000000"]);
    assert_eq!(past.default_max_tokens, 1_000_000);
}

#[test]
fn a_malformed_default_max_tokens_is_refused_naming_where_it_came_from() {
    for bad in ["eight", "-1", "8k", "1.5"] {
        assert!(refused(&["--model-default-max-tokens", bad]).contains("--model-default-max-tokens"), "{bad}");
    }
    let err = resolve(&[], env_map(&[("IGNIS_MODEL_DEFAULT_MAX_TOKENS", "lots")])).expect_err("env");
    assert!(err.0.contains("IGNIS_MODEL_DEFAULT_MAX_TOKENS"), "{err}");
}

#[test]
fn the_help_names_the_default_max_tokens_and_none() {
    let block = help_block("--model-default-max-tokens");
    assert!(block.contains("IGNIS_MODEL_DEFAULT_MAX_TOKENS"), "{block}");
    assert!(block.contains("default: 38912"), "{block}");
    assert!(block.contains("0 = none"), "{block}");
}

#[test]
fn an_unnamed_pool_is_left_to_the_vram_plan_at_any_context() {
    // No auto budget to outgrow any more (GitHub #210): the pool is what the
    // VRAM budget leaves, in either format and at any cap, and the plan —
    // not this config — refuses a start where that is short.
    for (format, context) in [("bf16", 200_000u32), ("hq-e8-2b", 600_000)] {
        let config = config(&["--model-kv-format", format, "--model-max-context", &context.to_string()]);
        assert_eq!(config.max_context, context);
        assert_eq!(config.kv_pool, None, "{format} at {context}");
    }
}

#[test]
fn help_lists_the_engine_shape_flags() {
    let text = help();
    for flag in ["--model-prefill-chunk", "--model-max-context", "--model-kv-format", "--vram-kv-pool-bytes"] {
        assert!(text.contains(flag), "help must document {flag}:\n{text}");
    }
    assert!(text.contains("hq-e8-2b"), "help must name both formats:\n{text}");
}

// ── the KV format and pool budget (GitHub #122) ──────────────────────────

#[test]
fn the_kv_format_flag_wins_over_the_env_var_and_the_default() {
    let env = env_map(&[("IGNIS_MODEL_KV_FORMAT", "bf16")]);
    let flag = expect_config(resolve(&args(&["--model-kv-format", "hq-e8-2b"]), env).expect("resolve"));
    assert_eq!(flag.kv_format, KvFormat::HqE8_2b);
    // Both halves name the format the default is *not*, so neither can pass
    // by agreeing with it (GitHub #123 made the default hq-e8-2b).
    let env = env_map(&[("IGNIS_MODEL_KV_FORMAT", "bf16")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).kv_format, KvFormat::Bf16);
}

#[test]
fn an_unknown_kv_format_is_a_usage_error() {
    let err = refused(&["--model-kv-format", "fp8"]);
    assert!(err.contains("--model-kv-format") && err.contains("fp8") && err.contains("bf16"), "{err}");
}

// ── the prompt attention precision (GitHub #335) ─────────────────────────

#[test]
fn the_prefill_attention_is_fp8_unless_named_and_flag_beats_env() {
    assert_eq!(config(&[]).prefill_attention, PrefillAttention::Fp8);
    let env = env_map(&[("IGNIS_MODEL_PREFILL_ATTENTION", "fp16")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).prefill_attention, PrefillAttention::Fp16);
    let env = env_map(&[("IGNIS_MODEL_PREFILL_ATTENTION", "fp16")]);
    let flag = expect_config(resolve(&args(&["--model-prefill-attention", "FP8"]), env).expect("resolve"));
    assert_eq!(flag.prefill_attention, PrefillAttention::Fp8);
}

/// The field is the 27B's alone (Flash-Next's QSA has no band pass): an
/// explicit value reaches the 27B and refuses a Flash-Next start by name.
#[test]
fn the_prefill_attention_is_the_27bs_and_refuses_flash_next() {
    let fp16 = config(&["--model-prefill-attention", "fp16"]);
    assert_eq!(fp16.for_family(ModelFamily::Qwen38_27b).unwrap().prefill_attention, PrefillAttention::Fp16);
    assert!(served_model_for(&fp16, ModelFamily::Qwen38_27b).is_ok());
    let err = served_model_for(&fp16, ModelFamily::FlashNext).expect_err("the 27B's").0;
    assert!(err.contains("--model-prefill-attention") && err.contains("Qwen3.8-Flash-Next"), "{err}");
    assert!(served_model_for(&config(&[]), ModelFamily::FlashNext).is_ok(), "unnamed, it is no one's business");
}

#[test]
fn an_unknown_prefill_attention_is_a_usage_error() {
    let err = refused(&["--model-prefill-attention", "fp4"]);
    assert!(err.contains("--model-prefill-attention") && err.contains("fp4") && err.contains("fp16"), "{err}");
}

// ── a Qwen4-35B-A3B prompt chunk's dense activations (GitHub #880) ────────

/// `auto` unless named (GitHub #944); `fp8` and `bf16` by flag or env var
/// reach Qwen4-35B-A3B's load; any other spelling is a usage error naming
/// the flag.
#[test]
fn the_prefill_dense_activations_are_auto_unless_named() {
    assert_eq!(config(&[]).prefill_dense_activations, PrefillDenseSwitch::Auto);
    let fp8 = config(&["--model-prefill-dense-activations", "FP8"]);
    assert_eq!(fp8.for_family(ModelFamily::Qwen4_35bA3b).unwrap().prefill_dense_activations, PrefillDenseSwitch::Fp8);
    let env = env_map(&[("IGNIS_MODEL_PREFILL_DENSE_ACTIVATIONS", "bf16")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(from_env.for_family(ModelFamily::Qwen4_35bA3b).unwrap().prefill_dense_activations, PrefillDenseSwitch::Bf16);
    let err = refused(&["--model-prefill-dense-activations", "int8"]);
    assert!(err.contains("--model-prefill-dense-activations") && err.contains("int8") && err.contains("auto"), "{err}");
}

/// The routes a Qwen4-35B-A3B load of `config` from a file whose routed
/// experts are `experts` crosses the leaf (GitHub #944).
fn qwen4_routes(config: &Config, experts: ClassSet) -> (PrefillDenseActivations, PrefillHcActivations) {
    let fitted = config.for_family(ModelFamily::Qwen4_35bA3b).expect("starts Qwen4-35B-A3B");
    crate::runtime::EngineShape::from(&fitted).prompt_activations(ModelFamily::Qwen4_35bA3b, experts)
}

/// GitHub #944 (spec #937's default set): with nothing named, a trellis
/// file's prompt reads its dense products on the route the leaf runs INT8 on
/// compute capability 8 to 11 and BF16 elsewhere (GitHub #971) and an NVFP4
/// file's on 8-bit ones (the card's format), and both hand the
/// hyper-connection mixes `auto`, which the leaf runs FP8 on compute
/// capability 12 and, from GitHub #971, INT8 on 8 to 11; the codes are the
/// ones the leaf reads.
#[test]
fn the_default_set_is_hc_auto_on_both_files_and_dense_8_bit_on_nvfp4_and_by_the_card_on_trellis() {
    let defaults = config(&[]);
    let trellis = qwen4_routes(&defaults, ClassSet::Trellis);
    let nvfp4 = qwen4_routes(&defaults, ClassSet::Nvfp4);
    assert_eq!(trellis, (PrefillDenseActivations::Int8Below12, PrefillHcActivations::Auto));
    assert_eq!(nvfp4, (PrefillDenseActivations::Auto, PrefillHcActivations::Auto));
    assert_eq!((trellis.0.abi_code(), trellis.1.abi_code()), (4, 4), "the trellis file's codes");
    assert_eq!((nvfp4.0.abi_code(), nvfp4.1.abi_code()), (2, 4), "the NVFP4 file's codes");
    let named = config(&["--model-prefill-dense-activations", "bf16", "--model-prefill-hc-activations", "bf16"]);
    assert_eq!(qwen4_routes(&named, ClassSet::Nvfp4), (PrefillDenseActivations::Bf16, PrefillHcActivations::Bf16), "named off");
    for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
        let shape = crate::runtime::EngineShape::from(&defaults.for_family(family).unwrap());
        for experts in [ClassSet::Trellis, ClassSet::Nvfp4] {
            let routes = shape.prompt_activations(family, experts);
            assert_eq!((routes.0.abi_code(), routes.1.abi_code()), (0, 0), "{family:?}: the leaf reads neither");
        }
    }
}

/// GitHub #944: the mixes' own field, `auto` unless named by flag, env var
/// or file, wins over the dense switch either way; `follow`, the leaf's
/// zeroed value, is no spelling of it.
#[test]
fn the_prefill_hc_activations_are_auto_unless_named_and_win_over_the_dense_switch() {
    assert_eq!(config(&[]).prefill_hc_activations, PrefillHcActivations::Auto);
    let int8 = config(&["--model-prefill-hc-activations", "INT8"]);
    assert_eq!(int8.for_family(ModelFamily::Qwen4_35bA3b).unwrap().prefill_hc_activations, PrefillHcActivations::Int8);
    let env = env_map(&[("IGNIS_MODEL_PREFILL_HC_ACTIVATIONS", "bf16")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).prefill_hc_activations, PrefillHcActivations::Bf16);
    let files = MemFiles::with(&[("hc.yaml", "model:\n  qwen435ba3b:\n    prefill_hc_activations: fp8\n")]);
    let from_file = with_files(&["--config", "hc.yaml"], no_env, &files).unwrap();
    assert_eq!(qwen4_routes(&from_file, ClassSet::Trellis).1, PrefillHcActivations::Fp8, "the file");
    let dense_on = config(&["--model-prefill-dense-activations", "fp8", "--model-prefill-dense-format", "int8"]);
    assert_eq!(qwen4_routes(&dense_on, ClassSet::Trellis), (PrefillDenseActivations::Int8, PrefillHcActivations::Auto));
    let held = config(&["--model-prefill-dense-activations", "fp8", "--model-prefill-hc-activations", "bf16"]);
    assert_eq!(qwen4_routes(&held, ClassSet::Trellis), (PrefillDenseActivations::Auto, PrefillHcActivations::Bf16));
    let err = refused(&["--model-prefill-hc-activations", "follow"]);
    assert!(err.contains("--model-prefill-hc-activations") && err.contains("follow") && err.contains("int8"), "{err}");
}

/// GitHub #949 (the review of spec #954): the pairs' field is `auto`, the
/// card's plan, unless named, from its flag, its environment variable or the
/// file; Qwen4-35B-A3B's alone; one of the speed options, which turns it
/// `on` where it is not named, its own field winning. It reaches the load's
/// engine options, and another model's load reads none.
#[test]
fn the_prefill_attention_pairs_are_qwen4s_speed_option() {
    use ignis_core::PrefillAttentionPairs::{Auto, Off, On};
    let qwen4 = |config: &Config| config.for_family(ModelFamily::Qwen4_35bA3b).expect("starts Qwen4-35B-A3B").prefill_attention_pairs;
    assert_eq!(qwen4(&config(&[])), Auto);
    assert_eq!(qwen4(&config(&["--model-prefill-attention-pairs", "OFF"])), Off);
    let env = env_map(&[("IGNIS_MODEL_PREFILL_ATTENTION_PAIRS", "off")]);
    assert_eq!(qwen4(&expect_config(resolve(&[], env).expect("resolve"))), Off);
    let files = MemFiles::with(&[("pairs.yaml", "model:\n  qwen435ba3b:\n    prefill_attention_pairs: on\n")]);
    assert_eq!(qwen4(&with_files(&["--config", "pairs.yaml"], no_env, &files).unwrap()), On, "the file");
    assert_eq!(qwen4(&config(&["--speed-options", "on"])), On, "the switch");
    assert_eq!(qwen4(&config(&["--speed-options", "on", "--model-prefill-attention-pairs", "off"])), Off, "its own field wins");
    let err = refused(&["--model-prefill-attention-pairs", "4"]);
    assert!(err.contains("--model-prefill-attention-pairs") && err.contains("auto, on, off"), "{err}");
    let named = config(&["--model-prefill-attention-pairs", "off"]);
    for (family, name) in [(ModelFamily::Qwen38_27b, "Qwen3.8-27B"), (ModelFamily::FlashNext, "Qwen3.8-Flash-Next")] {
        let err = served_model_for(&named, family).expect_err("Qwen4-35B-A3B's").0;
        assert!(err.contains("--model-prefill-attention-pairs") && err.contains(name), "{family:?}: {err}");
    }
    let shape = crate::runtime::EngineShape::from(&named.for_family(ModelFamily::Qwen4_35bA3b).unwrap());
    assert_eq!(shape.prefill_attention_pairs, Off, "the load's shape");
}

/// GitHub #951 (the review of spec #954): the prompt chunk graphs' line is
/// two config fields, the graphs kept (1 or 2, every one the leaf keeps by
/// default) and an exec's planned bytes (12 MiB by default), and GitHub #1024
/// what the execs take of it two more, a node's bytes and a margin past their
/// nodes (none allowed), by which the leaf fits the execs it keeps in the
/// line: all four reach the load's shape and so its plan's line and the
/// leaf's bound.
#[test]
fn the_prefill_graphs_line_and_its_execs_are_four_fields_with_the_measured_defaults() {
    let budget = |config: &Config| crate::runtime::EngineShape::from(&config.for_family(ModelFamily::Qwen4_35bA3b).unwrap()).prefill_graphs;
    assert_eq!(budget(&config(&[])), ignis_core::vram::PrefillGraphBudget { slots: 2, exec_bytes: 12 << 20, node_bytes: 2_400, margin_bytes: 9 << 20 });
    assert_eq!(budget(&config(&[])).bytes(), 24 << 20);
    let named = config(&["--vram-prefill-graph-slots", "1", "--vram-prefill-graph-exec-bytes", "16M", "--vram-prefill-graph-node-bytes", "6K", "--vram-prefill-graph-margin-bytes", "4M"]);
    assert_eq!(budget(&named), ignis_core::vram::PrefillGraphBudget { slots: 1, exec_bytes: 16 << 20, node_bytes: 6 << 10, margin_bytes: 4 << 20 });
    let env = env_map(&[("IGNIS_VRAM_PREFILL_GRAPH_EXEC_BYTES", "8M")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(budget(&from_env).exec_bytes, 8 << 20);
    assert_eq!(budget(&config(&["--vram-prefill-graph-margin-bytes", "0"])).margin_bytes, 0, "no margin is a choice");
    for (flag, value) in [("--vram-prefill-graph-slots", "3"), ("--vram-prefill-graph-slots", "0"), ("--vram-prefill-graph-exec-bytes", "0"), ("--vram-prefill-graph-node-bytes", "0"), ("--vram-prefill-graph-margin-bytes", "4G")] {
        let err = refused(&[flag, value]);
        assert!(err.contains(flag), "{flag} {value}: {err}");
    }
}

/// GitHub #944: the mixes' field is Qwen4-35B-A3B's alone, as the dense
/// switch is, and the speed options leave it as it is.
#[test]
fn the_prefill_hc_activations_are_qwen4s_and_no_speed_option() {
    let named = config(&["--model-prefill-hc-activations", "int8"]);
    assert!(served_model_for(&named, ModelFamily::Qwen4_35bA3b).is_ok());
    for (family, name) in [(ModelFamily::Qwen38_27b, "Qwen3.8-27B"), (ModelFamily::FlashNext, "Qwen3.8-Flash-Next")] {
        let err = served_model_for(&named, family).expect_err("Qwen4-35B-A3B's").0;
        assert!(err.contains("--model-prefill-hc-activations") && err.contains(name), "{family:?}: {err}");
        assert!(served_model_for(&config(&[]), family).is_ok(), "{family:?}: unnamed");
    }
    let on = config(&["--speed-options", "on"]).for_family(ModelFamily::Qwen4_35bA3b).unwrap();
    assert_eq!(on.prefill_hc_activations, PrefillHcActivations::Auto);
    assert_eq!(on.basis.resolution().origin("model", "prefill_hc_activations"), None, "the switch gives it nothing");
}

/// The field is Qwen4-35B-A3B's alone: a named value refuses a 27B and a
/// Flash-Next start by name, and an unnamed one is no one's business.
#[test]
fn the_prefill_dense_activations_are_qwen4s_and_refuse_the_other_models() {
    let fp8 = config(&["--model-prefill-dense-activations", "fp8"]);
    assert!(served_model_for(&fp8, ModelFamily::Qwen4_35bA3b).is_ok());
    for (family, name) in [(ModelFamily::Qwen38_27b, "Qwen3.8-27B"), (ModelFamily::FlashNext, "Qwen3.8-Flash-Next")] {
        let err = served_model_for(&fp8, family).expect_err("Qwen4-35B-A3B's").0;
        assert!(err.contains("--model-prefill-dense-activations") && err.contains(name), "{family:?}: {err}");
        assert!(served_model_for(&config(&[]), family).is_ok(), "{family:?}: unnamed");
    }
}

/// GitHub #941: the format of the 8-bit dense prompt products is `auto` unless named, from the flag,
/// the env var and a file; the switch stays the on/off, so the route the load reads is BF16 whatever
/// the format while the switch is off, and the format's route once it is on: the leaf runs `auto`
/// FP8 on compute capability 12 and INT8 below it, `int8` INT8 on every card (spec #937's #942).
#[test]
fn the_prefill_dense_format_picks_the_route_the_switch_turns_on() {
    use PrefillDenseActivations::{Auto, Bf16, Fp8, Int8};
    assert_eq!(config(&[]).prefill_dense_format, PrefillDenseFormat::Auto);
    assert_eq!(
        qwen4_routes(&config(&[]), ClassSet::Trellis).0,
        PrefillDenseActivations::Int8Below12,
        "nothing named: a trellis file's INT8 on compute capability 8 to 11, BF16 elsewhere"
    );
    let route = |args: &[&str]| qwen4_routes(&config(args), ClassSet::Trellis).0;
    assert_eq!(route(&["--model-prefill-dense-activations", "fp8"]), Auto, "on, the format unnamed");
    assert_eq!(route(&["--model-prefill-dense-activations", "fp8", "--model-prefill-dense-format", "fp8"]), Fp8);
    assert_eq!(route(&["--model-prefill-dense-activations", "fp8", "--model-prefill-dense-format", "INT8"]), Int8);
    assert_eq!(
        route(&["--model-prefill-dense-format", "int8"]),
        PrefillDenseActivations::Int8Below12,
        "the format alone does not turn 8-bit on: the file's default stays"
    );
    assert_eq!(route(&["--model-prefill-dense-format", "fp8"]), Bf16, "nor does FP8, which the file's default is not");
    let env = env_map(&[("IGNIS_MODEL_PREFILL_DENSE_FORMAT", "fp8")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(from_env.for_family(ModelFamily::Qwen4_35bA3b).unwrap().prefill_dense_format, PrefillDenseFormat::Fp8);
    let err = refused(&["--model-prefill-dense-format", "bf16"]);
    assert!(err.contains("--model-prefill-dense-format") && err.contains("bf16") && err.contains("auto"), "{err}");
}

/// GitHub #941: the format is Qwen4-35B-A3B's alone, as the switch is.
#[test]
fn the_prefill_dense_format_is_qwen4s_and_refuses_the_other_models() {
    let named = config(&["--model-prefill-dense-format", "int8"]);
    assert!(served_model_for(&named, ModelFamily::Qwen4_35bA3b).is_ok());
    for (family, name) in [(ModelFamily::Qwen38_27b, "Qwen3.8-27B"), (ModelFamily::FlashNext, "Qwen3.8-Flash-Next")] {
        let err = served_model_for(&named, family).expect_err("Qwen4-35B-A3B's").0;
        assert!(err.contains("--model-prefill-dense-format") && err.contains(name), "{family:?}: {err}");
        assert!(served_model_for(&config(&[]), family).is_ok(), "{family:?}: unnamed");
    }
}

// ── the speed options: one switch for the options that move bits (GitHub #886) ──

/// The dense prompt switch a Qwen4-35B-A3B load of `config` runs.
fn qwen4_activations(config: &Config) -> PrefillDenseSwitch {
    config.for_family(ModelFamily::Qwen4_35bA3b).expect("starts Qwen4-35B-A3B").prefill_dense_activations
}

/// Off by default. On, every member its own field leaves unset takes its
/// "on" value; a member's own field wins over the switch either way, a
/// value equal to its default included, from every source the operator
/// writes.
#[test]
fn the_speed_options_turn_on_every_member_its_own_field_leaves_unset() {
    use PrefillDenseSwitch::{Auto, Bf16, Fp8};
    for (flags, runs) in [
        (&[][..], Auto),
        (&["--speed-options", "off"][..], Auto),
        (&["--speed-options", "on"][..], Fp8),
        (&["--speed-options"][..], Fp8),
        (&["--speed-options", "on", "--model-prefill-dense-activations", "bf16"][..], Bf16),
        (&["--speed-options", "off", "--model-prefill-dense-activations", "fp8"][..], Fp8),
        (&["--model-prefill-dense-activations", "fp8"][..], Fp8),
    ] {
        assert_eq!(qwen4_activations(&config(flags)), runs, "{flags:?}");
    }
    let env = env_map(&[("IGNIS_SPEED_OPTIONS", "on")]);
    assert_eq!(qwen4_activations(&expect_config(resolve(&[], env).expect("resolve"))), Fp8, "the env var");
    let env = env_map(&[("IGNIS_SPEED_OPTIONS", "on"), ("IGNIS_MODEL_PREFILL_DENSE_ACTIVATIONS", "bf16")]);
    assert_eq!(qwen4_activations(&expect_config(resolve(&[], env).expect("resolve"))), Bf16, "the member's env var");
    let files = MemFiles::with(&[
        ("on.yaml", "speed:\n  options: on\n"),
        ("held.yaml", "speed:\n  options: on\nmodel:\n  qwen435ba3b:\n    prefill_dense_activations: bf16\n"),
    ]);
    assert_eq!(qwen4_activations(&with_files(&["--config", "on.yaml"], no_env, &files).unwrap()), Fp8, "the file");
    assert_eq!(qwen4_activations(&with_files(&["--config", "held.yaml"], no_env, &files).unwrap()), Bf16, "the member's file key");
    let flag_over_file = with_files(&["--config", "on.yaml", "--speed-options", "off"], no_env, &files).unwrap();
    assert_eq!(qwen4_activations(&flag_over_file), Auto, "a flag over the file");
}

/// A member the switch turned on says so where its value came from, by the
/// switch's own spelling; one the operator named keeps its own origin.
#[test]
fn a_member_the_switch_turned_on_comes_from_the_switch() {
    let origin = |config: &Config| {
        let fitted = config.for_family(ModelFamily::Qwen4_35bA3b).unwrap();
        fitted.basis.resolution().origin("model", "prefill_dense_activations").cloned()
    };
    let on = origin(&config(&["--speed-options", "on"])).expect("the switch's");
    assert_eq!((on.source, on.spelling.as_str()), (source::Source::SpeedOptions, "--speed-options"));
    assert!(!on.source.explicit(), "the operator named the switch, not the field");
    let by_env = expect_config(resolve(&[], env_map(&[("IGNIS_SPEED_OPTIONS", "1")])).unwrap());
    let by_env = origin(&by_env).expect("the switch's");
    assert_eq!((by_env.source, by_env.spelling.as_str()), (source::Source::SpeedOptions, "IGNIS_SPEED_OPTIONS"));
    let named = origin(&config(&["--speed-options", "on", "--model-prefill-dense-activations", "bf16"])).expect("the flag's");
    assert_eq!(named.source, source::Source::Flag);
    assert_eq!(origin(&config(&["--speed-options", "off"])), None, "off: the hardcoded default");
}

/// The 27B and Flash-Next take none of Qwen4-35B-A3B's options through the
/// switch, at a start or a switch to them, and neither refuses it.
#[test]
fn the_other_models_take_none_of_qwen4s_speed_options() {
    let on = config(&["--speed-options", "on"]);
    for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
        let fitted = on.for_family(family).unwrap_or_else(|e| panic!("{family:?}: {e}"));
        assert_eq!(fitted.prefill_dense_activations, PrefillDenseSwitch::Auto, "{family:?}");
        assert_eq!(fitted.basis.resolution().origin("model", "prefill_dense_activations"), None, "{family:?}");
        assert!(!fitted.dense_six_bit, "{family:?}: GitHub #881's six-bit form");
        let (switched, dropped) = fit_to_family(&on, family).unwrap();
        assert_eq!(switched.prefill_dense_activations, PrefillDenseSwitch::Auto, "{family:?}: a switch to it");
        assert!(dropped.is_empty(), "{family:?}: {dropped:?}");
    }
    assert_eq!(on.prefill_dense_activations, PrefillDenseSwitch::Auto, "before an artifact names a family");
}

/// The load's `ignis.config.speed_options` line, of `config` fitted to
/// `family`.
fn speed_line(config: &Config, family: ModelFamily) -> String {
    let fitted = config.for_family(family).unwrap();
    speed_options::SpeedOptions::of(fitted.basis.resolution(), family).line()
}

/// The load's line names the switch, how many of the options the model takes
/// are on, each with its value and where it came from, and while some are
/// off with the switch off, the switch that turns them on.
#[test]
fn the_load_line_names_the_switch_and_each_options_state() {
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    assert_eq!(
        speed_line(&config(&[]), qwen4),
        "speed options off: 0 of 3 on for Qwen4-35B-A3B; off: model.prefill_dense_activations auto (default), model.dense_six_bit false (default), model.prefill_attention_pairs auto (default); --speed-options on turns them on"
    );
    assert_eq!(
        speed_line(&config(&["--speed-options", "on"]), qwen4),
        "speed options on: 3 of 3 on for Qwen4-35B-A3B; on: model.prefill_dense_activations fp8 (--speed-options), model.dense_six_bit true (--speed-options), model.prefill_attention_pairs on (--speed-options)"
    );
    assert_eq!(
        speed_line(&config(&["--speed-options", "on", "--model-prefill-dense-activations", "bf16"]), qwen4),
        "speed options on: 2 of 3 on for Qwen4-35B-A3B; on: model.dense_six_bit true (--speed-options), model.prefill_attention_pairs on (--speed-options); off: model.prefill_dense_activations bf16 (--model-prefill-dense-activations)"
    );
    assert_eq!(
        speed_line(&config(&["--model-prefill-dense-activations", "fp8"]), qwen4),
        "speed options off: 1 of 3 on for Qwen4-35B-A3B; on: model.prefill_dense_activations fp8 (--model-prefill-dense-activations); off: model.dense_six_bit false (default), model.prefill_attention_pairs auto (default); --speed-options on turns them on"
    );
    assert_eq!(speed_line(&config(&["--speed-options", "on"]), ModelFamily::Qwen38_27b), "speed options on: none for Qwen3.8-27B");
    assert_eq!(speed_line(&config(&[]), ModelFamily::FlashNext), "speed options off: none for Qwen3.8-Flash-Next");
}

/// The file `config generate` writes names the switch and leaves each option
/// the operator did not name to it: a start reading the file back turns the
/// options on or off with the switch, the file's or a flag's, as the start
/// that wrote it did. An option the operator named is written, and holds
/// against the switch read back as it did. What `GET /v1/config` shows
/// keeps every option's value, the one in force.
#[test]
fn a_generated_file_leaves_each_option_no_one_named_to_the_switch() {
    use PrefillDenseSwitch::{Auto, Bf16, Fp8};
    let shown = Format::Yaml.write(&file::effective_document(&config(&[])));
    assert!(shown.contains("prefill_dense_activations: auto"), "{shown}");
    let generated = |flags: &[&str]| Format::Yaml.write(&file::generated_document(&config(flags)));
    let (off, on, named) = (generated(&[]), generated(&["--speed-options", "on"]), generated(&["--speed-options", "on", "--model-prefill-dense-activations", "bf16"]));
    assert!(!off.contains("prefill_dense_activations") && !on.contains("prefill_dense_activations"), "{off}\n{on}");
    assert!(named.contains("prefill_dense_activations: bf16"), "{named}");
    let files = MemFiles::with(&[("off.yaml", &off), ("on.yaml", &on), ("named.yaml", &named)]);
    let read = |flags: &[&str]| qwen4_activations(&with_files(flags, no_env, &files).unwrap());
    for (flags, runs) in [
        (&["--config", "off.yaml"][..], Auto),
        (&["--config", "off.yaml", "--speed-options", "on"][..], Fp8),
        (&["--config", "on.yaml"][..], Fp8),
        (&["--config", "on.yaml", "--speed-options", "off"][..], Auto),
        (&["--config", "named.yaml"][..], Bf16),
    ] {
        assert_eq!(read(flags), runs, "{flags:?}");
    }
}

/// The switch turns on no option where the card cannot run it: left to the
/// switch, the option keeps its own value there, as a setting is ignored
/// where its feature does not run, and the load's line says it is off. Named,
/// it is the operator's, whatever the card: the load refuses it by name.
#[test]
fn the_switch_turns_on_no_option_the_card_cannot_run() {
    use PrefillDenseSwitch::{Auto, Fp8};
    for (label, card, runs) in [
        ("8.6", card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a"), Auto),
        ("12.0", card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "86;120a"), Fp8),
    ] {
        let on = |flags: &[&str]| resolve_on(&args(flags), no_env, &file::NoFiles, &|| card.clone()).map(expect_config).unwrap();
        let switched = on(&["--speed-options", "on"]);
        assert_eq!(qwen4_activations(&switched), runs, "{label}");
        let line = speed_line(&switched, ModelFamily::Qwen4_35bA3b);
        let said = if runs == Fp8 { "model.prefill_dense_activations fp8 (--speed-options)" } else { "model.prefill_dense_activations auto (default)" };
        assert!(line.starts_with("speed options on: ") && line.contains(said), "{label}: {line}");
        assert_eq!(qwen4_activations(&on(&["--speed-options", "on", "--model-prefill-dense-activations", "fp8"])), Fp8, "{label}: the operator's");
    }
}

/// A card the start did not read (the mock build, or NVML unread under a
/// named profile) is a card that cannot run an option some cards cannot run:
/// the switch turns on none of those there, so it never gives one to a card
/// it did not read, and turns on those every card runs (GitHub #881's). Named,
/// the option is the operator's and goes to the load as before.
#[test]
fn the_switch_turns_on_no_option_some_cards_cannot_run_on_a_card_it_did_not_read() {
    use PrefillDenseSwitch::{Auto, Fp8};
    for (label, card) in [("absent", profile::Card::Absent), ("unreadable", profile::Card::Unreadable("NVML is not installed".to_owned()))] {
        let on = |flags: &[&str]| resolve_on(&args(flags), no_env, &file::NoFiles, &|| card.clone()).map(expect_config).unwrap();
        let switched = on(&["--profile", "none", "--speed-options", "on"]);
        assert_eq!(qwen4_activations(&switched), Auto, "{label}");
        let line = speed_line(&switched, ModelFamily::Qwen4_35bA3b);
        let fitted = switched.for_family(ModelFamily::Qwen4_35bA3b).expect("starts Qwen4-35B-A3B");
        assert!(fitted.dense_six_bit, "{label}: GitHub #881's form runs on every card");
        assert!(
            line.starts_with("speed options on: 1 of 3")
                && line.contains("model.prefill_dense_activations auto (default)")
                && line.contains("model.prefill_attention_pairs auto (default)")
                && line.contains("model.dense_six_bit true (--speed-options)"),
            "{label}: {line}"
        );
        let named = on(&["--profile", "none", "--speed-options", "on", "--model-prefill-dense-activations", "fp8"]);
        assert_eq!(qwen4_activations(&named), Fp8, "{label}: the operator's");
    }
}

/// With the switch off and no option named, every model's load is the one
/// before the switch existed: the same shape, field for field.
#[test]
fn the_switch_off_loads_every_model_as_before() {
    for family in [ModelFamily::Qwen4_35bA3b, ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
        let before = crate::runtime::EngineShape::from(&config(&[]).for_family(family).unwrap());
        let off = crate::runtime::EngineShape::from(&config(&["--speed-options", "off"]).for_family(family).unwrap());
        assert_eq!(off, before, "{family:?}");
        // GitHub #971: Qwen4-35B-A3B's trellis file takes the route the card decides, the others BF16.
        let dense = if family == ModelFamily::Qwen4_35bA3b { PrefillDenseActivations::Int8Below12 } else { PrefillDenseActivations::Bf16 };
        assert_eq!(before.prompt_activations(family, ClassSet::Trellis).0, dense, "{family:?}");
    }
}

/// A value that is neither on nor off is refused by the spelling it came
/// under.
#[test]
fn an_unknown_speed_options_value_is_refused_by_name() {
    let err = refused(&["--speed-options", "fast"]);
    assert!(err.contains("--speed-options") && err.contains("fast"), "{err}");
    let err = resolve(&[], env_map(&[("IGNIS_SPEED_OPTIONS", "most")])).expect_err("refused").0;
    assert!(err.contains("IGNIS_SPEED_OPTIONS") && err.contains("most"), "{err}");
}

#[test]
fn the_same_named_budget_buys_more_tokens_under_hq() {
    // The format is a real option: one budget, two capacities. This is the
    // whole reason the pool is described in bytes.
    let geometry = ignis_core::KvGeometry::qwen38_27b();
    let named = |format| config(&["--model-kv-format", format, "--vram-kv-pool-bytes", "4G"]);
    let (bf16, hq) = (named("bf16"), named("hq-e8-2b"));
    assert_eq!(bf16.kv_pool, hq.kv_pool);
    let Some(KvPoolSize::Bytes(bytes)) = hq.kv_pool else {
        panic!("named in bytes: {:?}", hq.kv_pool);
    };
    let bf16_capacity = ignis_core::plan_kv_pool(bf16.kv_format, geometry, bytes).token_capacity;
    let hq_capacity = ignis_core::plan_kv_pool(hq.kv_format, geometry, bytes).token_capacity;
    assert!(hq_capacity > bf16_capacity * 7, "{hq_capacity} vs {bf16_capacity}");
    // And it clears the standard target profile: 8 lanes x 40,960.
    assert!(hq_capacity >= 8 * 40_960);
}

#[test]
fn a_named_pool_budget_resolves_from_the_flag_and_the_env() {
    assert_eq!(config(&["--vram-kv-pool-bytes", "8G"]).kv_pool, Some(KvPoolSize::Bytes(8 * 1024 * 1024 * 1024)));
    let env = env_map(&[("IGNIS_VRAM_KV_POOL_BYTES", "6144MiB")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).kv_pool, Some(KvPoolSize::Bytes(6144 * 1024 * 1024)));
    // A bare count is still a byte count.
    assert_eq!(config(&["--vram-kv-pool-bytes", "4294967296"]).kv_pool, Some(KvPoolSize::Bytes(4 << 30)));
}

#[test]
fn a_named_pool_takes_a_token_count_with_binary_multipliers() {
    // ADR 0045 (AC 5): the quantity the owner decides in, the same context
    // on either model and either format.
    for (raw, tokens) in [("512Ktok", 524_288), ("2Mtok", 2 * 1024 * 1024), ("1000tok", 1_000), ("512ktok", 524_288), (" 64Ktok ", 65_536)] {
        assert_eq!(config(&["--vram-kv-pool-bytes", raw]).kv_pool, Some(KvPoolSize::Tokens(tokens)), "{raw}");
    }
    // The env var takes the same spellings, and the flag wins over it.
    let env = env_map(&[("IGNIS_VRAM_KV_POOL_BYTES", "512Ktok")]);
    assert_eq!(expect_config(resolve(&[], &env).expect("env")).kv_pool, Some(KvPoolSize::Tokens(524_288)));
    let flag = expect_config(resolve(&args(&["--vram-kv-pool-bytes", "4G"]), &env).expect("flag"));
    assert_eq!(flag.kv_pool, Some(KvPoolSize::Bytes(4 << 30)));
}

#[test]
fn the_config_only_parses_a_pool_and_the_plan_judges_it() {
    // ADR 0045: a byte count is a different context on each model, and only
    // the load knows which. The config accepts it in either format, and the
    // plan refuses it below one context and a page per retained slot
    // (`vram.rs`'s `a_named_pool_below_one_context_refuses_*`).
    for format in ["bf16", "hq-e8-2b"] {
        assert_eq!(config(&["--vram-kv-pool-bytes", "1M", "--model-kv-format", format]).kv_pool, Some(KvPoolSize::Bytes(1 << 20)));
    }
    // What the plan will make of 512 MiB on the 27B at the default context:
    // under hq it buys more than one context and the retained slots' pages,
    // under BF16 not -- the format still decides.
    let geometry = ignis_core::KvGeometry::qwen38_27b();
    let floor = DEFAULT_MAX_CONTEXT.div_ceil(64) + DEFAULT_RETAINED_HOST_SLOTS + DEFAULT_RETAINED_DEVICE_SLOTS;
    let pages = |format: KvFormat| KvPoolSize::Bytes(512 << 20).pages(format.page_bytes(geometry));
    assert!(pages(KvFormat::HqE8_2b) >= floor, "{} vs {floor}", pages(KvFormat::HqE8_2b));
    assert!(pages(KvFormat::Bf16) < floor, "{} vs {floor}", pages(KvFormat::Bf16));
}

#[test]
fn a_malformed_pool_budget_is_a_usage_error() {
    for raw in ["", "4 GiB please", "-1", "4TB", "G", "tok", "Ktok", "4Gtok", "1.5Ktok", "-1tok", "12 tok"] {
        match resolve(&args(&["--vram-kv-pool-bytes", raw]), no_env) {
            // An empty value is an unset one, the same as every other flag.
            Ok(config) if raw.is_empty() => assert_eq!(expect_config(config).kv_pool, None),
            Ok(_) => panic!("`{raw}` must not parse as a byte or token count"),
            Err(err) => assert!(err.0.contains("--vram-kv-pool-bytes"), "{}", err.0),
        }
    }
}

/// ADR 0045, GitHub #923: `--vram-allow-expert-cache-below-floor` is the
/// expert models'; on by default for both, so a cache below its floor starts
/// with a warning; off from the flag, the environment or a model's own flag,
/// which turns it off for that model alone; and ignored by the 27B, which has
/// no expert cache (GitHub #729's rule).
#[test]
fn the_expert_cache_floor_warning_is_on_by_default_parses_and_the_27b_ignores_it() {
    let experts = [ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b];
    let allowed = |config: &Config, family: ModelFamily| {
        config.for_family(family).unwrap_or_else(|e| panic!("a {family:?} start: {e}")).allow_expert_cache_below_floor
    };
    let default = config(&[]);
    assert!(default.allow_expert_cache_below_floor);
    for family in experts {
        assert!(allowed(&default, family), "{family:?}: on by default");
    }
    let off = config(&["--vram-allow-expert-cache-below-floor", "false"]);
    assert!(!off.allow_expert_cache_below_floor);
    for family in experts {
        assert!(!allowed(&off, family), "{family:?}: off restores the refusal");
    }
    let qwen4_off = config(&["--qwen435ba3b-vram-allow-expert-cache-below-floor", "false"]);
    assert_eq!((allowed(&qwen4_off, ModelFamily::Qwen4_35bA3b), allowed(&qwen4_off, ModelFamily::FlashNext)), (false, true));
    let flash_next_off = config(&["--qwen38flashnext-vram-allow-expert-cache-below-floor", "false"]);
    assert_eq!((allowed(&flash_next_off, ModelFamily::FlashNext), allowed(&flash_next_off, ModelFamily::Qwen4_35bA3b)), (false, true));
    let flag = config(&["--vram-allow-expert-cache-below-floor"]);
    assert!(flag.allow_expert_cache_below_floor);
    for (raw, on) in [("true", true), ("1", true), ("off", false)] {
        let env = move |key: &str| (key == "IGNIS_VRAM_ALLOW_EXPERT_CACHE_BELOW_FLOOR").then(|| raw.to_owned());
        assert_eq!(expect_config(resolve(&[], env).expect(raw)).allow_expert_cache_below_floor, on, "{raw}");
    }
    let err = resolve(&[], env_map(&[("IGNIS_VRAM_ALLOW_EXPERT_CACHE_BELOW_FLOOR", "maybe")])).expect_err("bad");
    assert!(err.0.contains("IGNIS_VRAM_ALLOW_EXPERT_CACHE_BELOW_FLOOR"), "{}", err.0);
    assert!(served_model_for(&off, ModelFamily::FlashNext).is_ok());
    assert!(served_model_for(&default, ModelFamily::Qwen38_27b).is_ok());
    assert!(served_model_for(&off, ModelFamily::Qwen38_27b).is_ok(), "no expert cache: ignored");
}

/// GitHub #329 item 12: `--vram-pinned-expert-bytes` is the expert models':
/// 0 (no pin) as the field's own default, 2 GiB under the default `rtx5090`
/// profile (ADR 0055), a byte count from the flag, the environment or a
/// file, changed only through a reload, and ignored by the 27B, named or a
/// profile's, neither refused nor dropped by a switch to it (GitHub #729's
/// rule). Each source is spelled as a refused pin names it (second review
/// 2026-10-18).
#[test]
fn the_pinned_expert_budget_is_0_by_default_2_gib_under_the_rtx5090_profile_and_flash_next_s() {
    let spelled = |config: &Config| config.basis.resolution().spelled("vram", "pinned_expert_bytes");
    let pinned = |config: &Config| config.settings().vram.pinned_expert_bytes;
    let unprofiled = config(&["--profile", "none"]);
    assert_eq!((pinned(&unprofiled), spelled(&unprofiled)), (0, "--vram-pinned-expert-bytes".to_owned()));
    let profiled = config(&[]);
    assert_eq!(pinned(&profiled), 2 * GIB, "the rtx5090 profile");
    assert_eq!(spelled(&profiled), "vram.pinned_expert_bytes (profile rtx5090 in the built-in profiles)");
    assert!(served_model_for(&profiled, ModelFamily::Qwen38_27b).is_ok(), "a profile's value is passed over");
    let flag = config(&["--vram-pinned-expert-bytes", "1G"]);
    assert_eq!((pinned(&flag), spelled(&flag)), (GIB, "--vram-pinned-expert-bytes".to_owned()));
    let env = env_map(&[("IGNIS_VRAM_PINNED_EXPERT_BYTES", "2G")]);
    let from_env = expect_config(resolve(&[], env).expect("env"));
    assert_eq!((pinned(&from_env), spelled(&from_env)), (2 * GIB, "IGNIS_VRAM_PINNED_EXPERT_BYTES".to_owned()));
    let files = MemFiles::with(&[("c.yaml", "vram:\n  pinned_expert_bytes: 1536M\n")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(pinned(&from_file), 1536 << 20);
    assert!(spelled(&from_file).starts_with("vram.pinned_expert_bytes (") && spelled(&from_file).contains("c.yaml"), "{}", spelled(&from_file));
    let meta = schema::field("vram", "pinned_expert_bytes").expect("declared");
    assert!(meta.visible && meta.patchable && meta.reload_required && meta.scoped);
    assert!(served_model_for(&flag, ModelFamily::FlashNext).is_ok());
    assert!(served_model_for(&flag, ModelFamily::Qwen38_27b).is_ok(), "no expert cache: ignored");
    let (fitted, dropped) = fit_to_family(&flag, ModelFamily::Qwen38_27b).unwrap();
    assert_eq!((pinned(&fitted), dropped), (0, Vec::<String>::new()), "ignored, not dropped");
}

/// GitHub #857 (ADR 0055): one field splits an offloaded expert cache into
/// its fixed part and its LRU. Flash-Next under `rtx5090` keeps its 2 GiB
/// pinned hot set, byte for byte; Qwen4-35B-A3B takes the profile's LRU
/// bytes for its card class (#855's replay); the field the operator
/// writes beats the profile's other; both written are refused, by name.
#[test]
fn one_field_splits_the_expert_cache_and_both_named_are_refused() {
    use ignis_core::residency::ExpertSplit;
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let split = |config: &Config, family: ModelFamily| config.for_family(family).unwrap().expert_split;
    let rtx5090 = config(&["--profile", "rtx5090"]);
    assert_eq!(split(&rtx5090, ModelFamily::FlashNext), ExpertSplit::Fixed(2 * GIB), "Flash-Next's plans unchanged");
    assert_eq!(split(&rtx5090, qwen4), ExpertSplit::Lru(4 * GIB));
    for (profile, lru) in [("rtx-24gb", 4 * GIB), ("rtx-16gb", 12 * GIB), ("rtx-12gb", 12 * GIB)] {
        let config = config(&["--profile", profile]);
        assert_eq!((split(&config, qwen4), split(&config, ModelFamily::FlashNext)), (ExpertSplit::Lru(lru), ExpertSplit::Fixed(0)), "{profile}");
    }
    let none = config(&["--profile", "none"]);
    assert_eq!((split(&none, qwen4), split(&none, ModelFamily::FlashNext)), (ExpertSplit::Fixed(0), ExpertSplit::Fixed(0)));
    // The operator's field beats the profile's other.
    let lru = config(&["--profile", "rtx5090", "--vram-expert-lru-bytes", "12G"]);
    assert_eq!(split(&lru, ModelFamily::FlashNext), ExpertSplit::Lru(12 * GIB), "over the profile's pinned hot set");
    let pinned = config(&["--profile", "rtx5090", "--qwen435ba3b-vram-pinned-expert-bytes", "1G"]);
    assert_eq!(split(&pinned, qwen4), ExpertSplit::Fixed(GIB), "over the profile's LRU");
    let zero = config(&["--profile", "rtx5090", "--qwen435ba3b-vram-pinned-expert-bytes", "0"]);
    assert_eq!(split(&zero, qwen4), ExpertSplit::Lru(4 * GIB), "a 0 written is the field's default: it names nothing");
    let whole = config(&["--profile", "rtx5090", "--qwen435ba3b-vram-expert-lru-bytes", "1024G"]);
    assert_eq!(split(&whole, qwen4), ExpertSplit::Lru(1 << 40), "an LRU past the cache fixes nothing");
    // A generated file and the effective document read back the split that ran.
    for flags in [&["--profile", "rtx5090", "--vram-expert-lru-bytes", "12G"][..], &["--profile", "rtx5090"][..]] {
        for family in [ModelFamily::FlashNext, qwen4] {
            let started = config(flags).for_family(family).unwrap();
            for (file, document) in [("g.yaml", file::generated_document(&started)), ("c.yaml", file::effective_document(&started))] {
                let files = MemFiles::with(&[(file, &Format::Yaml.write(&document))]);
                let read = with_files(&["--config", file, "--profile", "rtx5090"], no_env, &files).and_then(|read| read.for_family(family));
                let read = read.unwrap_or_else(|e| panic!("{flags:?} on {family:?}, {file}: {e}
{document}"));
                assert_eq!(read.expert_split, started.expert_split, "{flags:?} on {family:?}, {file}");
            }
        }
    }
    // Both written: refused, naming both.
    let err = refused(&["--vram-pinned-expert-bytes", "1G", "--vram-expert-lru-bytes", "8G"]);
    assert!(err.contains("--vram-pinned-expert-bytes") && err.contains("--vram-expert-lru-bytes"), "{err}");
    assert!(err.contains("mutually exclusive"), "{err}");
    let meta = schema::field("vram", "expert_lru_bytes").expect("declared");
    assert!(meta.visible && meta.patchable && meta.reload_required && meta.scoped);
    // The 27B has no expert cache: the field named is ignored there.
    assert!(served_model_for(&lru, ModelFamily::Qwen38_27b).is_ok(), "no expert cache: ignored");
}

/// GitHub #857: an offloaded load's floor is its family's unless named; the
/// operator's floor reaches the load, and the 27B ignores it.
#[test]
fn the_expert_cache_floor_is_the_family_s_unless_named() {
    let default = config(&[]);
    assert_eq!(default.expert_cache_floor_bytes, None, "the family's");
    let named = config(&["--vram-expert-cache-floor-bytes", "6G"]);
    assert_eq!(named.expert_cache_floor_bytes, Some(6 * GIB));
    let shape = crate::runtime::EngineShape::from(&named);
    assert_eq!(shape.expert_cache_floor_for(ModelFamily::Qwen4_35bA3b), 6 * GIB);
    let meta = schema::field("vram", "expert_cache_floor_bytes").expect("declared");
    assert!(meta.visible && meta.patchable && meta.reload_required && meta.scoped);
    assert!(served_model_for(&named, ModelFamily::Qwen38_27b).is_ok(), "no expert cache: ignored");
}

/// GitHub #729's rule, as for the expert cache's levers (GitHub #783), for
/// its floor and split (GitHub #329 item 12, #857) and the context priority
/// (#861): the 27B, which has no expert cache, ignores each of the five
/// where it is named, from a flag, the environment, a file or the effective
/// document of an expert model's start, on a switch and in a live patch,
/// neither refusing nor dropping one, and starts as it does without them.
/// The pinned hot set's bytes and the LRU's both written are still refused:
/// one value against another, which no model takes.
#[test]
fn the_27b_ignores_the_expert_cache_s_floor_and_split_and_the_context_priority() {
    let plain = config(&[]).for_family(ModelFamily::Qwen38_27b).expect("a 27B start");
    let as_plain = |the_27b: &Config, how: &str| {
        assert_eq!(
            (
                the_27b.allow_expert_cache_below_floor,
                the_27b.expert_cache_floor_bytes,
                the_27b.expert_split,
                the_27b.settings().vram.context_priority
            ),
            (
                plain.allow_expert_cache_below_floor,
                plain.expert_cache_floor_bytes,
                plain.expert_split,
                plain.settings().vram.context_priority
            ),
            "{how}"
        );
    };
    // GitHub #923: the floor's setting named off, since on is its default.
    let pinned = [
        "--vram-allow-expert-cache-below-floor",
        "false",
        "--vram-expert-cache-floor-bytes",
        "6G",
        "--vram-pinned-expert-bytes",
        "1G",
        "--vram-context-priority",
        "50",
    ];
    let lru = ["--vram-expert-lru-bytes", "8G", "--vram-context-priority", "30"];
    // Qwen4-35B-A3B's priority with none named, which both flags move.
    let profiles = config(&[]).for_family(ModelFamily::Qwen4_35bA3b).expect("Qwen4-35B-A3B's").settings().vram.context_priority;
    for flags in [&pinned[..], &lru[..]] {
        let named = config(flags);
        assert!(served_model_for(&named, ModelFamily::Qwen38_27b).is_ok(), "{flags:?}");
        let the_27b = named.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("a 27B start refused {flags:?}: {e}"));
        as_plain(&the_27b, "a 27B start passes them over");
        let qwen4 = named.for_family(ModelFamily::Qwen4_35bA3b).expect("Qwen4-35B-A3B's");
        assert_ne!(qwen4.settings().vram.context_priority, profiles, "Qwen4-35B-A3B takes them: {flags:?}");
        let (switched, dropped) = fit_to_family(&qwen4, ModelFamily::Qwen38_27b).expect("a switch to the 27B");
        assert!(dropped.is_empty(), "a switch drops none of them: {dropped:?}");
        as_plain(&switched, "switched");
        let document = Format::Yaml.write(&file::effective_document(&qwen4));
        let files = MemFiles::with(&[("e.yaml", &document)]);
        let read = with_files(&["--config", "e.yaml"], no_env, &files).and_then(|read| read.for_family(ModelFamily::Qwen38_27b));
        as_plain(&read.unwrap_or_else(|e| panic!("a 27B start from {flags:?}'s effective document: {e}\n{document}")), "effective document");
        // GitHub #857: the document reads back Qwen4-35B-A3B's split too,
        // the operator's pinned hot set beating the profile's LRU.
        let back = with_files(&["--config", "e.yaml"], no_env, &files).and_then(|read| read.for_family(ModelFamily::Qwen4_35bA3b));
        assert_eq!(back.map(|back| back.expert_split).map_err(|e| e.to_string()), Ok(qwen4.expert_split), "{flags:?}\n{document}");
    }
    let env = env_map(&[("IGNIS_VRAM_CONTEXT_PRIORITY", "50"), ("IGNIS_VRAM_EXPERT_LRU_BYTES", "8G")]);
    let from_env = expect_config(resolve(&[], env).expect("env")).for_family(ModelFamily::Qwen38_27b);
    as_plain(&from_env.expect("from the environment"), "from the environment");
    let files = MemFiles::with(&[("c.yaml", "vram:\n  expert_cache_floor_bytes: 6G\n  pinned_expert_bytes: 1G\n  context_priority: 0\n")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).and_then(|read| read.for_family(ModelFamily::Qwen38_27b));
    as_plain(&from_file.expect("from a file"), "from a file");
    for (name, raw) in [
        ("allow_expert_cache_below_floor", "false"),
        ("expert_cache_floor_bytes", "6G"),
        ("pinned_expert_bytes", "1G"),
        ("expert_lru_bytes", "8G"),
        ("context_priority", "0"),
    ] {
        let mut patch = source::Layer::default();
        let spelling = format!("vram.{name} (patch)");
        patch.set(schema::field("vram", name).unwrap(), None, source::Candidate { raw: raw.into(), spelling }).unwrap();
        let patched = plain.with_patch(&patch).unwrap_or_else(|e| panic!("a patch of {name} on a running 27B: {e}"));
        as_plain(&patched, name);
    }
    let both = refused(&["--vram-pinned-expert-bytes", "1G", "--vram-expert-lru-bytes", "8G"]);
    assert!(both.contains("mutually exclusive"), "{both}");
}

/// Flash-Next's expert cache rebalancing (its class pools following the
/// decode traffic): on by default, every 16 decode rounds, 64 MiB extents, a
/// ratio of 3, a floor of 10% of an extent's bytes; each setting from a flag,
/// the environment or a file; `off` keeps the split made at load; changed
/// only through a reload; an extent under 32 MiB or over 256 MiB, a ratio
/// under 1 and a floor over 1 refused by name. The extent is
/// `vram.expert_extent_bytes`, the cache's unit of movement (GitHub #783),
/// and the research build's `--vram-expert-rebalance-extent-bytes` is no
/// flag. GitHub #729's rule: the 27B, which has no expert cache, ignores the
/// five where they are named, at start, on a switch and in a live patch,
/// neither refusing nor dropping one.
#[test]
fn expert_rebalancing_is_on_by_default_and_flash_next_s() {
    use ignis_core::residency::ExpertRebalance;
    let default = config(&[]);
    let defaults = ExpertRebalance { period_rounds: 16, extent_bytes: 64 << 20, ratio_permille: 3000, min_gain_permille: 100 };
    assert_eq!(default.expert_rebalance, Some(defaults));
    assert_eq!(config(&["--profile", "none"]).expert_rebalance, Some(defaults), "no profile's value: the field's own");
    let off = config(&["--vram-expert-rebalance", "off"]);
    assert_eq!(off.expert_rebalance, None);
    let named = config(&[
        "--vram-expert-rebalance-rounds",
        "32",
        "--vram-expert-extent-bytes",
        "128M",
        "--vram-expert-rebalance-ratio",
        "1.5",
        "--vram-expert-rebalance-min-gain",
        "0.125",
    ]);
    assert_eq!(
        named.expert_rebalance,
        Some(ExpertRebalance { period_rounds: 32, extent_bytes: 128 << 20, ratio_permille: 1500, min_gain_permille: 125 })
    );
    let env = env_map(&[("IGNIS_VRAM_EXPERT_REBALANCE", "false"), ("IGNIS_VRAM_EXPERT_REBALANCE_ROUNDS", "8")]);
    assert_eq!(expect_config(resolve(&[], env).expect("env")).expert_rebalance, None);
    let env = env_map(&[("IGNIS_VRAM_EXPERT_REBALANCE_MIN_GAIN", "0")]);
    assert_eq!(
        expect_config(resolve(&[], env).expect("env")).expert_rebalance,
        Some(ExpertRebalance { min_gain_permille: 0, ..defaults }),
        "no floor: one miss may move an extent"
    );
    let files = MemFiles::with(&[("c.yaml", "vram:\n  expert_extent_bytes: 32M\n  expert_rebalance_ratio: 2\n")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.expert_rebalance, Some(ExpertRebalance { extent_bytes: 32 << 20, ratio_permille: 2000, ..defaults }));
    for name in [
        "expert_rebalance",
        "expert_rebalance_rounds",
        "expert_extent_bytes",
        "expert_rebalance_ratio",
        "expert_rebalance_min_gain",
    ] {
        let meta = schema::field("vram", name).expect("declared");
        assert!(meta.visible && meta.patchable && meta.reload_required && meta.scoped, "{name}");
    }
    let env = env_map(&[("IGNIS_VRAM_EXPERT_EXTENT_BYTES", "96M")]);
    assert_eq!(
        expect_config(resolve(&[], env).expect("env")).expert_rebalance.map(|r| r.extent_bytes),
        Some(96 << 20),
        "the extent's environment variable"
    );
    assert!(resolve(&args(&["--vram-expert-rebalance-extent-bytes", "64M"]), no_env).is_err(), "the research build's flag");
    let small = refused(&["--vram-expert-extent-bytes", "16M"]);
    assert!(small.contains("--vram-expert-extent-bytes"), "{small}");
    assert_eq!(
        config(&["--vram-expert-extent-bytes", "32M"]).expert_rebalance.map(|r| r.extent_bytes),
        Some(32 << 20),
        "the smallest extent the leaf's tables stay within the plan's bound at"
    );
    assert_eq!(
        config(&["--vram-expert-extent-bytes", "256M"]).expert_rebalance.map(|r| r.extent_bytes),
        Some(256 << 20),
        "the largest"
    );
    let large = refused(&["--vram-expert-extent-bytes", "257M"]);
    assert!(large.contains("--vram-expert-extent-bytes"), "{large}");
    let ratio = refused(&["--vram-expert-rebalance-ratio", "0.5"]);
    assert!(ratio.contains("--vram-expert-rebalance-ratio"), "{ratio}");
    let floor = refused(&["--vram-expert-rebalance-min-gain", "1.5"]);
    assert!(floor.contains("--vram-expert-rebalance-min-gain"), "{floor}");
    assert!(refused(&["--vram-expert-rebalance-rounds", "0"]).contains("--vram-expert-rebalance-rounds"));
    assert!(served_model_for(&off, ModelFamily::FlashNext).is_ok());
    assert!(served_model_for(&default, ModelFamily::Qwen38_27b).is_ok(), "the default is passed over");
    // The 27B ignores each of the five where it is named.
    let five = [
        "--vram-expert-rebalance",
        "off",
        "--vram-expert-rebalance-rounds",
        "32",
        "--vram-expert-extent-bytes",
        "128M",
        "--vram-expert-rebalance-ratio",
        "1.5",
        "--vram-expert-rebalance-min-gain",
        "0.125",
    ];
    let named = config(&five);
    let the_27b = named.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("a 27B start refused them: {e}"));
    assert_eq!(the_27b.expert_rebalance, Some(defaults), "a 27B start passes them over");
    let flash_next = named.for_family(ModelFamily::FlashNext).expect("Flash-Next's");
    assert_eq!(flash_next.expert_rebalance, None, "Flash-Next takes them: off");
    let (switched, dropped) = fit_to_family(&flash_next, ModelFamily::Qwen38_27b).expect("a switch to the 27B");
    assert!(dropped.is_empty(), "a switch drops none of them: {dropped:?}");
    assert_eq!(switched.expert_rebalance, Some(defaults));
    let env = env_map(&[("IGNIS_VRAM_EXPERT_REBALANCE", "off"), ("IGNIS_VRAM_EXPERT_EXTENT_BYTES", "32M")]);
    let from_env = expect_config(resolve(&[], env).expect("env"));
    assert!(from_env.for_family(ModelFamily::Qwen38_27b).is_ok(), "from the environment");
    let files = MemFiles::with(&[("r.yaml", "vram:
  expert_rebalance: false
  expert_rebalance_min_gain: 0.5
")]);
    let from_file = with_files(&["--config", "r.yaml"], no_env, &files).unwrap();
    assert!(from_file.for_family(ModelFamily::Qwen38_27b).is_ok(), "from a file");
    let running = default.for_family(ModelFamily::Qwen38_27b).expect("a 27B start");
    for (name, raw) in [
        ("expert_rebalance", "false"),
        ("expert_rebalance_rounds", "8"),
        ("expert_extent_bytes", "32M"),
        ("expert_rebalance_ratio", "2"),
        ("expert_rebalance_min_gain", "0.5"),
    ] {
        let mut patch = source::Layer::default();
        let spelling = format!("vram.{name} (patch)");
        patch.set(schema::field("vram", name).unwrap(), None, source::Candidate { raw: raw.into(), spelling }).unwrap();
        let patched = running.with_patch(&patch).unwrap_or_else(|e| panic!("a patch of {name} on a running 27B: {e}"));
        assert_eq!(patched.expert_rebalance, Some(defaults), "{name}");
    }
}

/// Flash-Next lending its staging ring to the expert cache between prefills:
/// on by default, lending at the first round after a prefill, its extents
/// `vram.expert_extent_bytes`; each setting from a flag, the environment or
/// a file; `off` lends nothing; changed only through a reload. The server's
/// own default shape carries the same. GitHub #729's rule, as for
/// rebalancing's five (GitHub #784): the 27B, which has no expert cache,
/// ignores the two where they are named, at start, on a switch and in a live
/// patch, neither refusing nor dropping one.
#[test]
fn expert_lending_is_on_by_default_and_flash_next_s() {
    use ignis_core::residency::ExpertLend;
    let default = config(&[]);
    let defaults = ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 };
    assert_eq!(default.expert_lend, Some(defaults));
    assert_eq!(crate::config::default_expert_lend(), Some(defaults));
    assert_eq!(crate::runtime::EngineShape::default().expert_lend, Some(defaults), "the server's own shape agrees");
    assert_eq!(config(&["--profile", "none"]).expert_lend, Some(defaults), "no profile's value: the field's own");
    let off = config(&["--vram-expert-lend", "off"]);
    assert_eq!(off.expert_lend, None);
    assert!(off.expert_rebalance.is_some(), "rebalancing stays on");
    let named = config(&["--vram-expert-lend-after-rounds", "64", "--vram-expert-extent-bytes", "128M"]);
    assert_eq!(named.expert_lend, Some(ExpertLend { after_rounds: 64, extent_bytes: 128 << 20 }));
    let env = env_map(&[("IGNIS_VRAM_EXPERT_LEND", "false"), ("IGNIS_VRAM_EXPERT_LEND_AFTER_ROUNDS", "8")]);
    assert_eq!(expect_config(resolve(&[], env).expect("env")).expert_lend, None);
    let files = MemFiles::with(&[("c.yaml", "vram:\n  expert_lend_after_rounds: 16\n")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.expert_lend, Some(ExpertLend { after_rounds: 16, ..defaults }));
    for name in ["expert_lend", "expert_lend_after_rounds"] {
        let meta = schema::field("vram", name).expect("declared");
        assert!(meta.visible && meta.patchable && meta.reload_required && meta.scoped, "{name}");
    }
    assert!(refused(&["--vram-expert-lend-after-rounds", "2000000"]).contains("--vram-expert-lend-after-rounds"));
    assert!(served_model_for(&off, ModelFamily::FlashNext).is_ok());
    assert!(served_model_for(&default, ModelFamily::Qwen38_27b).is_ok(), "the default is passed over");
    assert!(served_model_for(&off, ModelFamily::Qwen38_27b).is_ok(), "named, it is passed over too");

    let two = ["--vram-expert-lend", "off", "--vram-expert-lend-after-rounds", "16"];
    let named = config(&two);
    let the_27b = named.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("a 27B start refused them: {e}"));
    assert_eq!(the_27b.expert_lend, Some(defaults), "a 27B start passes them over");
    let flash_next = named.for_family(ModelFamily::FlashNext).expect("Flash-Next's");
    assert_eq!(flash_next.expert_lend, None, "Flash-Next takes them: off");
    let (switched, dropped) = fit_to_family(&flash_next, ModelFamily::Qwen38_27b).expect("a switch to the 27B");
    assert!(dropped.is_empty(), "a switch drops none of them: {dropped:?}");
    assert_eq!(switched.expert_lend, Some(defaults));
    let env = env_map(&[("IGNIS_VRAM_EXPERT_LEND", "off"), ("IGNIS_VRAM_EXPERT_LEND_AFTER_ROUNDS", "8")]);
    assert!(expect_config(resolve(&[], env).expect("env")).for_family(ModelFamily::Qwen38_27b).is_ok(), "from the environment");
    let files = MemFiles::with(&[("l.yaml", "vram:
  expert_lend: false
  expert_lend_after_rounds: 4
")]);
    let from_file = with_files(&["--config", "l.yaml"], no_env, &files).unwrap();
    assert!(from_file.for_family(ModelFamily::Qwen38_27b).is_ok(), "from a file");
    let running = default.for_family(ModelFamily::Qwen38_27b).expect("a 27B start");
    for (name, raw) in [("expert_lend", "false"), ("expert_lend_after_rounds", "8")] {
        let mut patch = source::Layer::default();
        let spelling = format!("vram.{name} (patch)");
        patch.set(schema::field("vram", name).unwrap(), None, source::Candidate { raw: raw.into(), spelling }).unwrap();
        let patched = running.with_patch(&patch).unwrap_or_else(|e| panic!("a patch of {name} on a running 27B: {e}"));
        assert_eq!(patched.expert_lend, Some(defaults), "{name}");
    }
}

#[test]
fn the_help_says_lanes_share_the_pool_and_names_the_new_spellings() {
    // AC 40 (P1): a lane no longer holds its own whole context.
    let lanes = help_block("--spec-decode-lanes");
    assert!(!lanes.contains("whole context"), "{lanes}");
    assert!(lanes.contains("sharing the KV pool"), "{lanes}");
    assert!(lanes.contains("min(524,288 tokens, lanes x `max_context`)") && lanes.contains("retained slot"), "{lanes}");
    // GitHub #336: the 27B's lanes are a setting too, and say what they cost.
    assert!(lanes.contains("8 on the 27B, 3 on Flash-Next") && lanes.contains("~233 MB"), "{lanes}");
    assert!(!lanes.contains("fixed 8"), "{lanes}");
    let pool = help_block("--vram-kv-pool-bytes");
    assert!(pool.contains("Ktok") && pool.contains("524,288"), "{pool}");
    let floor = help_block("--vram-allow-expert-cache-below-floor");
    assert!(floor.contains("IGNIS_VRAM_ALLOW_EXPERT_CACHE_BELOW_FLOOR") && floor.contains("12 GiB"), "{floor}");
}

// ── the VRAM budget (GitHub #210, ADR 0030) ──────────────────────────────

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn no_memory_flag_derives_the_budget_with_a_one_and_a_half_gib_headroom() {
    assert_eq!(config(&[]).vram, VramMode::Derived { headroom_bytes: 1536 * 1024 * 1024 });
}

#[test]
fn help_names_the_vram_headroom_default() {
    let block = help_block("--vram-headroom-bytes");
    assert!(block.contains("default: 1536M"), "{block}");
}

#[test]
fn the_headroom_and_the_budget_resolve_from_flags_and_env() {
    assert_eq!(config(&["--vram-headroom-bytes", "2G"]).vram, VramMode::Derived { headroom_bytes: 2 * GIB });
    let env = env_map(&[("IGNIS_VRAM_HEADROOM_BYTES", "512M")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).vram, VramMode::Derived { headroom_bytes: 512 << 20 });
    assert_eq!(
        config(&["--vram-budget-bytes", "28G"]).vram,
        VramMode::Explicit { budget_bytes: 28 * GIB, allow_oversubscription: false }
    );
    let env = env_map(&[("IGNIS_VRAM_BUDGET_BYTES", "30G"), ("IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION", "true")]);
    assert_eq!(
        expect_config(resolve(&[], env).expect("resolve")).vram,
        VramMode::Explicit { budget_bytes: 30 * GIB, allow_oversubscription: true }
    );
    assert_eq!(
        config(&["--vram-budget-bytes", "30G", "--vram-allow-oversubscription"]).vram,
        VramMode::Explicit { budget_bytes: 30 * GIB, allow_oversubscription: true }
    );
}

#[test]
fn a_headroom_with_a_budget_is_refused_from_any_mix_of_flags_and_env() {
    let cases: [(Vec<String>, &'static [(&'static str, &'static str)]); 4] = [
        (args(&["--vram-headroom-bytes", "1G", "--vram-budget-bytes", "28G"]), &[]),
        (args(&["--vram-budget-bytes", "28G"]), &[("IGNIS_VRAM_HEADROOM_BYTES", "1G")]),
        (args(&["--vram-headroom-bytes", "1G"]), &[("IGNIS_VRAM_BUDGET_BYTES", "28G")]),
        (vec![], &[("IGNIS_VRAM_HEADROOM_BYTES", "1G"), ("IGNIS_VRAM_BUDGET_BYTES", "28G")]),
    ];
    for (a, env) in cases {
        let err = resolve(&a, env_map(env)).expect_err("mutually exclusive").0;
        assert!(err.contains("HEADROOM") || err.contains("headroom"), "{err}");
        assert!(err.contains("BUDGET") || err.contains("budget"), "{err}");
        assert!(err.contains("mutually exclusive"), "{err}");
    }
}

#[test]
fn oversubscription_without_a_budget_is_refused() {
    let cases: [(Vec<String>, &'static [(&'static str, &'static str)]); 3] = [
        (args(&["--vram-allow-oversubscription"]), &[]),
        (vec![], &[("IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION", "1")]),
        (args(&["--vram-allow-oversubscription", "--vram-headroom-bytes", "2G"]), &[]),
    ];
    for (a, env) in cases {
        let err = resolve(&a, env_map(env)).expect_err("needs a budget").0;
        assert!(err.contains("OVERSUBSCRIPTION") || err.contains("oversubscription"), "{err}");
        assert!(err.contains("--vram-budget-bytes"), "{err}");
    }
}

#[test]
fn malformed_vram_values_are_usage_errors() {
    for (flag, raw) in [("--vram-headroom-bytes", "lots"), ("--vram-budget-bytes", "28 GiB please"), ("--vram-budget-bytes", "0")] {
        assert!(refused(&[flag, raw]).contains(flag), "{flag} {raw}");
    }
    let env = env_map(&[("IGNIS_VRAM_BUDGET_BYTES", "28G"), ("IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION", "maybe")]);
    assert!(resolve(&[], env).expect_err("not a bool").0.contains("IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION"));
}

#[test]
fn help_documents_the_vram_flags() {
    let text = help();
    for name in [
        "--vram-headroom-bytes",
        "IGNIS_VRAM_HEADROOM_BYTES",
        "--vram-budget-bytes",
        "IGNIS_VRAM_BUDGET_BYTES",
        "--vram-allow-oversubscription",
        "IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION",
    ] {
        assert!(text.contains(name), "help must document {name}:\n{text}");
    }
}

// ── the KV-RAM host tier byte budget (P4-07, GitHub #125) ────────────────

#[test]
fn an_explicit_host_pool_budget_overrides_the_default() {
    assert_eq!(config(&["--reuse-kv-host-pool-bytes", "512M"]).host_pool_bytes, 512 << 20);
    let env = env_map(&[("IGNIS_REUSE_KV_HOST_POOL_BYTES", "1G")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).host_pool_bytes, GIB);
}

#[test]
fn the_host_pool_budget_flag_wins_over_its_env_var() {
    let env = env_map(&[("IGNIS_REUSE_KV_HOST_POOL_BYTES", "1G")]);
    let config = expect_config(resolve(&args(&["--reuse-kv-host-pool-bytes", "256M"]), env).expect("resolve"));
    assert_eq!(config.host_pool_bytes, 256 << 20, "flag must win over env");
}

#[test]
fn a_zero_host_pool_budget_is_accepted_and_disables_the_tier() {
    // Unlike an empty string (an unset value), `0` is an explicit, legal
    // operator choice: no host tier at all.
    assert_eq!(config(&["--reuse-kv-host-pool-bytes", "0"]).host_pool_bytes, 0);
}

// ── the host plan's margin (`--model-host-margin-bytes`) ──────────────────

#[test]
fn the_host_margin_is_four_gib_unless_named() {
    assert_eq!(DEFAULT_HOST_MARGIN_BYTES, 4 * GIB);
    assert_eq!(config(&["--profile", "none"]).host_margin_bytes, DEFAULT_HOST_MARGIN_BYTES);
    assert_eq!(config(&["--model-host-margin-bytes", "3G"]).host_margin_bytes, 3 * GIB);
    assert_eq!(config(&["--model-host-margin-bytes", "0"]).host_margin_bytes, 0, "no margin is the operator's call");
    let env = env_map(&[("IGNIS_MODEL_HOST_MARGIN_BYTES", "5G")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).host_margin_bytes, 5 * GIB);
}

/// The owner's flow: the server starts on the 27B and switches to
/// Flash-Next, so Flash-Next's own margin is named on a 27B start, taken
/// without refusal, and reaches the load's shape after the switch.
#[test]
fn a_27b_start_carries_flash_nexts_own_margin_to_the_switch() {
    let config = config(&["--profile", "none", "--qwen38flashnext-model-host-margin-bytes", "3G"]);
    let qwen = config.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(qwen.host_margin_bytes, DEFAULT_HOST_MARGIN_BYTES, "the 27B's is the default");
    let (switched, dropped) = fit_to_family(&qwen, ModelFamily::FlashNext).unwrap();
    assert_eq!(switched.host_margin_bytes, 3 * GIB);
    assert!(dropped.is_empty());
    assert_eq!(crate::runtime::EngineShape::from(&switched).host_margin_bytes, 3 * GIB);
}

/// The image model makes no host plan either (its arena is VRAM), and its
/// start takes Flash-Next's own margin and KV-RAM arena — make passes the
/// arena on every start — for a switch to Flash-Next, where they arrive.
#[test]
fn an_image_start_carries_flash_nexts_margin_and_arena_to_the_switch() {
    let config = config(&[
        "--profile",
        "none",
        "--qwen38flashnext-model-host-margin-bytes",
        "3G",
        "--qwen38flashnext-reuse-kv-host-pool-bytes",
        "2G",
    ]);
    let image = config.for_family(ModelFamily::QwenImage21).expect("an image start takes Flash-Next's values");
    assert_eq!(image.host_margin_bytes, DEFAULT_HOST_MARGIN_BYTES, "the image model's is the default");
    let (switched, dropped) = fit_to_family(&image, ModelFamily::FlashNext).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    let shape = crate::runtime::EngineShape::from(&switched);
    assert_eq!((shape.host_margin_bytes, shape.host_pool_bytes), (3 * GIB, 2 * GIB));
}

/// ADR 0046: the margin's third spelling, the file key, scoped too.
#[test]
fn the_host_margin_reads_from_a_file_per_family() {
    let files = MemFiles::with(&[("c.yaml", "model:\n  host_margin_bytes: 5G\n  qwen38flashnext:\n    host_margin_bytes: 3G\n")]);
    let config = with_files(&["--profile", "none", "--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(config.host_margin_bytes, 5 * GIB, "the general value");
    assert_eq!(config.for_family(ModelFamily::FlashNext).unwrap().host_margin_bytes, 3 * GIB, "Flash-Next's own");
}

#[test]
fn a_malformed_host_pool_budget_is_a_usage_error() {
    assert!(refused(&["--reuse-kv-host-pool-bytes", "not-a-size"]).contains("--reuse-kv-host-pool-bytes"));
}

#[test]
fn help_lists_the_host_pool_budget_flag() {
    assert!(help().contains("--reuse-kv-host-pool-bytes"));
}

// ── structured output's compiled grammars (GitHub #588) ──────────────────

/// The bound on the compiled grammars is a field (CODING_STANDARDS: limits
/// are config fields), 256 MiB unless named, 0 the operator's call.
#[test]
fn the_grammar_cache_holds_256_mib_unless_named() {
    assert_eq!(config(&["--profile", "none"]).grammar.cache_bytes, 256 << 20);
    assert_eq!(config(&["--model-grammar-cache-bytes", "64M"]).grammar.cache_bytes, 64 << 20);
    assert_eq!(config(&["--model-grammar-cache-bytes", "0"]).grammar.cache_bytes, 0, "only the last schema kept");
    let env = env_map(&[("IGNIS_MODEL_GRAMMAR_CACHE_BYTES", "1G")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).grammar.cache_bytes, GIB as usize);
    assert!(refused(&["--model-grammar-cache-bytes", "lots"]).contains("--model-grammar-cache-bytes"));
}

/// The grammar's own limits are fields too (spec #287): the measured values
/// unless named, each refused outside its range, by flag or environment.
#[test]
fn the_grammars_limits_are_the_measured_ones_unless_named() {
    let defaults = config(&["--profile", "none"]).grammar;
    assert_eq!(defaults, ignis_grammar::GrammarLimits::default());
    assert_eq!(
        (defaults.max_pattern_states, defaults.max_depth, defaults.max_ref_chain, defaults.max_whitespace),
        (20_000, 128, 256, 48)
    );
    let named = config(&[
        "--model-grammar-max-pattern-states",
        "5000",
        "--model-grammar-max-depth",
        "64",
        "--model-grammar-max-ref-chain",
        "32",
        "--model-grammar-max-whitespace",
        "8",
    ])
    .grammar;
    assert_eq!((named.max_pattern_states, named.max_depth, named.max_ref_chain, named.max_whitespace), (5000, 64, 32, 8));
    let env = env_map(&[("IGNIS_MODEL_GRAMMAR_MAX_WHITESPACE", "255")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).grammar.max_whitespace, 255);
    for (flag, past) in [
        ("--model-grammar-max-pattern-states", "0"),
        ("--model-grammar-max-depth", "2"),
        ("--model-grammar-max-depth", "129"),
        ("--model-grammar-max-ref-chain", "1025"),
        ("--model-grammar-max-whitespace", "256"),
    ] {
        assert!(refused(&[flag, past]).contains(flag), "{flag} {past}");
    }
}

/// The operator's switch for the tools a request does not send strict
/// (GitHub #616): `as-sent` unless named, `held` from the file, the
/// environment or the command line (the flag over the environment), an
/// unknown value refused by name, visible and patchable with no reload; and
/// a Flash-Next start takes it, where it changes nothing (#581), as the 27B
/// does.
#[test]
fn the_tool_arguments_switch_is_as_sent_unless_named() {
    use crate::api::ToolArguments;
    assert_eq!(config(&[]).tool_arguments, ToolArguments::AsSent);
    assert_eq!(config(&["--model-tool-arguments", "held"]).tool_arguments, ToolArguments::Held);
    assert_eq!(config(&["--model-tool-arguments", "HELD"]).tool_arguments, ToolArguments::Held);
    let env = env_map(&[("IGNIS_MODEL_TOOL_ARGUMENTS", "held")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).tool_arguments, ToolArguments::Held);
    let env = env_map(&[("IGNIS_MODEL_TOOL_ARGUMENTS", "held")]);
    let flag = expect_config(resolve(&args(&["--model-tool-arguments", "as-sent"]), env).expect("resolve"));
    assert_eq!(flag.tool_arguments, ToolArguments::AsSent, "the flag over the environment");
    let files = MemFiles::with(&[("c.yaml", "model:\n  tool_arguments: held\n")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().tool_arguments, ToolArguments::Held);
    for unknown in ["strict", "as_sent", "on"] {
        let err = refused(&["--model-tool-arguments", unknown]);
        assert!(err.contains("--model-tool-arguments") && err.contains("as-sent, held") && err.contains(&format!("`{unknown}`")), "{err}");
    }
    let env = env_map(&[("IGNIS_MODEL_TOOL_ARGUMENTS", "everything")]);
    let err = resolve(&[], env).expect_err("an unknown value").0;
    assert!(err.contains("IGNIS_MODEL_TOOL_ARGUMENTS") && err.contains("`everything`"), "{err}");
    let files = MemFiles::with(&[("c.yaml", "model:\n  tool_arguments: always\n")]);
    let err = with_files(&["--config", "c.yaml"], no_env, &files).expect_err("an unknown value").0;
    assert!(err.contains("model.tool_arguments") && err.contains("`always`"), "{err}");
    let field = schema::field("model", "tool_arguments").expect("declared");
    assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    let held = config(&["--model-tool-arguments", "held"]);
    for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
        assert_eq!(held.for_family(family).unwrap().tool_arguments, ToolArguments::Held, "{family:?}");
    }
}

// ── GitHub #186: cross-request state reuse (ADR 0029) ────────────────────

/// (device, host) retained slots.
fn retained_slots_of(config: &Config) -> (u32, u32) {
    (config.retained_device_slots, config.retained_host_slots)
}

#[test]
fn prompt_reuse_is_on_unless_the_operator_turns_it_off() {
    let on = config(&[]);
    assert!(on.prompt_reuse, "on by default (ADR 0029)");
    assert_eq!(
        retained_slots_of(&on),
        (0, 2 * ignis_core::N_DECODE_LANES as u32),
        "no device slot and two host slots per decode lane by default (GitHub #281)"
    );
    let off = config(&["--reuse-prompt", "off"]);
    assert!(!off.prompt_reuse);
    assert_eq!(retained_slots_of(&off), (0, 0), "reuse off reserves no slot of either kind");
    let env = env_map(&[("IGNIS_REUSE_PROMPT", "off")]);
    assert!(!expect_config(resolve(&[], env).expect("resolve")).prompt_reuse, "the env var turns it off too");
    let env = env_map(&[("IGNIS_REUSE_PROMPT", "off")]);
    assert!(expect_config(resolve(&args(&["--reuse-prompt", "on"]), env).expect("resolve")).prompt_reuse, "flag must win over env");
}

#[test]
fn a_malformed_prompt_reuse_value_is_a_usage_error() {
    let err = refused(&["--reuse-prompt", "maybe"]);
    assert!(err.contains("--reuse-prompt") && err.contains("maybe"), "{err}");
}

#[test]
fn retained_device_and_host_slots_are_configurable_by_flag_or_env() {
    // GitHub #281: each kind is sized on its own, its default kept when only
    // the other is named.
    let host_default = 2 * ignis_core::N_DECODE_LANES as u32;
    assert_eq!(retained_slots_of(&config(&["--reuse-retained-device", "3"])), (3, host_default));
    assert_eq!(retained_slots_of(&config(&["--reuse-retained-host", "5"])), (0, 5));
    // A card with VRAM to spare keeps every image on the device.
    assert_eq!(retained_slots_of(&config(&["--reuse-retained-device", "16", "--reuse-retained-host", "0"])), (16, 0));
    let env = env_map(&[("IGNIS_REUSE_RETAINED_DEVICE", "12"), ("IGNIS_REUSE_RETAINED_HOST", "7")]);
    assert_eq!(retained_slots_of(&expect_config(resolve(&[], env).expect("resolve"))), (12, 7));
    let env = env_map(&[("IGNIS_REUSE_RETAINED_DEVICE", "12"), ("IGNIS_REUSE_RETAINED_HOST", "7")]);
    let a = args(&["--reuse-retained-device", "1", "--reuse-retained-host", "2"]);
    assert_eq!(retained_slots_of(&expect_config(resolve(&a, env).expect("resolve"))), (1, 2), "the flag wins over its env var");
    for flag in ["--reuse-retained-device", "--reuse-retained-host"] {
        assert!(refused(&[flag, "8G"]).contains(flag), "{flag}");
    }
}

#[test]
fn the_config_records_whether_the_host_retained_count_was_named() {
    // Spec flash-next/05: an unnamed count is the 27B's default here and
    // Flash-Next's own once the artifact names its model, so the config
    // keeps which of the two it is.
    assert!(!config(&[]).retained_host_named);
    assert!(!config(&["--reuse-retained-device", "2"]).retained_host_named, "the device count names nothing of the host's");
    assert!(config(&["--reuse-retained-host", "16"]).retained_host_named, "named at the 27B's default value is still named");
    let env = env_map(&[("IGNIS_REUSE_RETAINED_HOST", "3")]);
    assert!(expect_config(resolve(&[], env).expect("resolve")).retained_host_named, "the env var names it too");
}

#[test]
fn the_retained_interactive_ttl_is_configurable_and_needs_reuse_on() {
    assert_eq!(config(&[]).retained_interactive_ttl_secs, 300, "five minutes by default");
    assert_eq!(config(&["--reuse-retained-interactive-ttl", "60"]).retained_interactive_ttl_secs, 60);
    let env = env_map(&[("IGNIS_REUSE_RETAINED_INTERACTIVE_TTL", "0")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).retained_interactive_ttl_secs, 0, "zero is a legal choice");
    assert!(refused(&["--reuse-retained-interactive-ttl", "5m"]).contains("--reuse-retained-interactive-ttl"));
    let err = refused(&["--reuse-prompt", "off", "--reuse-retained-interactive-ttl", "60"]);
    assert!(err.contains("--reuse-prompt"), "names what it needs: {err}");
}

#[test]
fn retained_slots_with_reuse_off_are_accepted_for_live_siblings() {
    // With reuse off nothing outlives a request, but live siblings still
    // share a head when slots are given for it — the engine before #186.
    let device = config(&["--reuse-prompt", "off", "--reuse-retained-device", "4"]);
    assert!(!device.prompt_reuse);
    assert_eq!(retained_slots_of(&device), (4, 0), "the kind not named stays at zero");
    assert_eq!(retained_slots_of(&config(&["--reuse-prompt", "off", "--reuse-retained-host", "3"])), (0, 3));
}

/// GitHub #508 (the review of spec #503): `rtx-24gb`'s device slots serve
/// prompt reuse, so with reuse off the 27B reserves none of them, as it
/// reserves none of its default host slots; a count the operator names is
/// still kept for live siblings, and with reuse on the profile's stand.
#[test]
fn a_profiles_device_slots_are_not_reserved_with_reuse_off() {
    let rtx3090 = card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a");
    let the_27b = |flags: &[&str]| on_card(flags, rtx3090.clone()).unwrap().for_family(ModelFamily::Qwen38_27b).unwrap();
    let slots = profile::RTX_24GB_RETAINED_DEVICE_SLOTS;
    assert_eq!(the_27b(&[]).retained_device_slots, slots, "reuse on: the profile's");
    assert_eq!(retained_slots_of(&the_27b(&["--reuse-prompt", "off"])), (0, 0), "reuse off: none of either kind");
    let named = the_27b(&["--reuse-prompt", "off", "--reuse-retained-device", "1"]);
    assert_eq!(named.retained_device_slots, 1, "a named count with reuse off");
    let env = env_map(&[("IGNIS_REUSE_PROMPT", "off"), ("IGNIS_REUSE_RETAINED_DEVICE", "2")]);
    let from_env = resolve_on(&args(&[]), env, &file::NoFiles, &|| rtx3090.clone()).map(expect_config).unwrap();
    assert_eq!(from_env.for_family(ModelFamily::Qwen38_27b).unwrap().retained_device_slots, 2, "named by the environment");
}

// ── GitHub #209: instruction-message policies ────────────────────────────

#[test]
fn instruction_policies_default_to_merge_and_inplace() {
    assert_eq!(
        config(&[]).instruction_policy,
        InstructionPolicy { system: SystemMessagePolicy::Merge, developer: DeveloperMessagePolicy::Inplace }
    );
}

#[test]
fn every_instruction_policy_value_is_named_by_flag_or_env_and_the_flag_wins() {
    for system in SystemMessagePolicy::ALL {
        assert_eq!(config(&["--server-system-message-policy", system.as_str()]).instruction_policy.system, system);
        let env = move |key: &str| (key == "IGNIS_SERVER_SYSTEM_MESSAGE_POLICY").then(|| system.as_str().to_owned());
        assert_eq!(expect_config(resolve(&[], env).expect("resolve")).instruction_policy.system, system);
    }
    for developer in DeveloperMessagePolicy::ALL {
        assert_eq!(config(&["--server-developer-message-policy", developer.as_str()]).instruction_policy.developer, developer);
        let env = move |key: &str| (key == "IGNIS_SERVER_DEVELOPER_MESSAGE_POLICY").then(|| developer.as_str().to_owned());
        assert_eq!(expect_config(resolve(&[], env).expect("resolve")).instruction_policy.developer, developer);
    }
    let env = env_map(&[("IGNIS_SERVER_SYSTEM_MESSAGE_POLICY", "strict"), ("IGNIS_SERVER_DEVELOPER_MESSAGE_POLICY", "reject")]);
    let a = args(&["--server-system-message-policy", "merge", "--server-developer-message-policy", "into-system"]);
    assert_eq!(
        expect_config(resolve(&a, env).expect("resolve")).instruction_policy,
        InstructionPolicy { system: SystemMessagePolicy::Merge, developer: DeveloperMessagePolicy::IntoSystem },
        "flags win over env"
    );
}

#[test]
fn an_unknown_instruction_policy_names_the_allowed_values() {
    let err = refused(&["--server-system-message-policy", "inplace"]);
    assert!(err.contains("--server-system-message-policy"), "{err}");
    assert!(err.contains("`inplace`"), "names the value: {err}");
    assert!(err.contains("merge, strict"), "names the allowed ones: {err}");

    let err = resolve(&[], env_map(&[("IGNIS_SERVER_DEVELOPER_MESSAGE_POLICY", "drop")])).expect_err("not a developer policy").0;
    assert!(err.contains("`drop`"), "names the value: {err}");
    assert!(err.contains("IGNIS_SERVER_DEVELOPER_MESSAGE_POLICY"), "names the env var it came from: {err}");
    assert!(err.contains("inplace, into-system, after-system, one-after-system, reject"), "names the allowed ones: {err}");

    let padded = config(&["--server-developer-message-policy", " One-After-System "]);
    assert_eq!(padded.instruction_policy.developer, DeveloperMessagePolicy::OneAfterSystem, "case and padding do not matter");
}

// ── the request timeout (GitHub #95) ─────────────────────────────────────

#[test]
fn the_request_timeout_env_var_wins_over_the_default() {
    let env = env_map(&[("IGNIS_SERVER_REQUEST_TIMEOUT", "90")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).request_timeout_secs, 90);
}

#[test]
fn the_request_timeout_flag_wins_over_its_env_var() {
    let env = env_map(&[("IGNIS_SERVER_REQUEST_TIMEOUT", "90")]);
    let config = expect_config(resolve(&args(&["--server-request-timeout", "45"]), env).expect("resolve"));
    assert_eq!(config.request_timeout_secs, 45, "flag must win over env");
}

#[test]
fn a_request_timeout_outside_zero_to_the_ceiling_is_a_usage_error() {
    assert!(refused(&["--server-request-timeout", "soon"]).contains("--server-request-timeout"));
    let err = refused(&["--server-request-timeout", "3601"]);
    assert!(err.contains("0..=3600") && err.contains("3601"), "the range and the value: {err}");
    let err = resolve(&[], env_map(&[("IGNIS_SERVER_REQUEST_TIMEOUT", "3601")])).expect_err("must reject").0;
    assert!(err.contains("IGNIS_SERVER_REQUEST_TIMEOUT"), "{err}");
}

#[test]
fn help_lists_the_request_timeout_flag() {
    assert!(help().contains("--server-request-timeout"));
}

// ── request deadlines on every route (ADR 0058) ──────────────────────────

/// `server.request_timeout` (non-streaming) and `server.stream_timeout`
/// (streaming) both default to 40 minutes, take 0 for no deadline, stop at
/// the same ceiling, and are visible and patchable with no reload; the live
/// knobs carry them, and a server built without a config holds the same
/// defaults.
#[test]
fn both_deadlines_default_to_forty_minutes_take_zero_and_share_the_ceiling() {
    let defaults = config(&[]);
    assert_eq!((defaults.request_timeout_secs, defaults.stream_timeout_secs), (2400, 2400));
    let env = env_map(&[("IGNIS_SERVER_STREAM_TIMEOUT", "90")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).stream_timeout_secs, 90);
    let env = env_map(&[("IGNIS_SERVER_STREAM_TIMEOUT", "90")]);
    let zero = expect_config(resolve(&args(&["--server-stream-timeout", "0", "--server-request-timeout", "0"]), env).expect("resolve"));
    assert_eq!((zero.stream_timeout_secs, zero.request_timeout_secs), (0, 0), "flag must win over env, and 0 is no deadline");
    let err = refused(&["--server-stream-timeout", "3601"]);
    assert!(err.contains("0..=3600") && err.contains("3601"), "{err}");
    for name in ["request_timeout", "stream_timeout"] {
        let field = schema::field("server", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[("c.yaml", "server:\n  stream_timeout: 45\n")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().stream_timeout_secs, 45, "the file key is server.stream_timeout");
    assert!(help().contains("--server-stream-timeout"));
    let live = crate::Live::of(&config(&["--server-request-timeout", "30", "--server-stream-timeout", "0"]));
    assert_eq!((live.request_timeout, live.stream_timeout), (std::time::Duration::from_secs(30), std::time::Duration::ZERO));
    let built = crate::Live::default();
    assert_eq!((built.request_timeout, built.stream_timeout), (std::time::Duration::from_secs(2400), std::time::Duration::from_secs(2400)));
}

/// `server.timeout_reply` says what a passed deadline answers: `partial`
/// (the default) or `error`, any case, refused otherwise naming both; live.
#[test]
fn the_timeout_reply_is_partial_by_default_or_error() {
    use crate::deadline::TimeoutReply;
    assert_eq!(config(&[]).timeout_reply, TimeoutReply::Partial);
    let env = env_map(&[("IGNIS_SERVER_TIMEOUT_REPLY", "Error")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).timeout_reply, TimeoutReply::Error);
    let err = refused(&["--server-timeout-reply", "truncate"]);
    assert!(err.contains("partial") && err.contains("error") && err.contains("truncate"), "{err}");
    let field = schema::field("server", "timeout_reply").expect("declared");
    assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    let files = MemFiles::with(&[("c.yaml", "server:\n  timeout_reply: error\n")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().timeout_reply, TimeoutReply::Error);
    assert_eq!(crate::Live::of(&config(&["--server-timeout-reply", "error"])).timeout_reply, TimeoutReply::Error);
    assert_eq!(crate::Live::default().timeout_reply, TimeoutReply::Partial);
}

// ── the model switch (spec model-switch/01) ──────────────────────────────

#[test]
fn the_switch_drain_timeout_defaults_to_thirty_seconds_takes_zero_and_has_a_ceiling() {
    assert_eq!(config(&[]).switch_drain_timeout_secs, 30);
    let env = env_map(&[("IGNIS_SWITCH_DRAIN_TIMEOUT", "90")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).switch_drain_timeout_secs, 90);
    let env = env_map(&[("IGNIS_SWITCH_DRAIN_TIMEOUT", "90")]);
    let zero = expect_config(resolve(&args(&["--switch-drain-timeout", "0"]), env).expect("resolve"));
    assert_eq!(zero.switch_drain_timeout_secs, 0, "flag must win over env, and 0 cuts at once");
    let err = refused(&["--switch-drain-timeout", "3601"]);
    assert!(err.contains("3600") && err.contains("3601"), "{err}");
}

// ── idle unload (spec model-switch/02, GitHub #317) ──────────────────────

/// AC 1: `model.idle_unload` resolves from flag, env and file with the usual
/// precedence, defaults to five minutes, takes 0 (never), refuses a value
/// past its ceiling naming both, and is visible and patchable with no reload.
#[test]
fn the_idle_unload_defaults_to_five_minutes_takes_zero_and_has_a_ceiling() {
    assert_eq!(config(&[]).idle_unload_secs, 300);
    assert_eq!(DEFAULT_MODEL_IDLE_UNLOAD_SECS, 300);
    let env = env_map(&[("IGNIS_MODEL_IDLE_UNLOAD", "90")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).idle_unload_secs, 90);
    let env = env_map(&[("IGNIS_MODEL_IDLE_UNLOAD", "90")]);
    let zero = expect_config(resolve(&args(&["--model-idle-unload", "0"]), env).expect("resolve"));
    assert_eq!(zero.idle_unload_secs, 0, "flag must win over env, and 0 never unloads");
    let ceiling = MAX_MODEL_IDLE_UNLOAD_SECS.to_string();
    let past = (MAX_MODEL_IDLE_UNLOAD_SECS + 1).to_string();
    let err = refused(&["--model-idle-unload", &past]);
    assert!(err.contains(&ceiling) && err.contains(&past), "{err}");
    let field = schema::field("model", "idle_unload").expect("declared");
    assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    let files = MemFiles::with(&[("c.yaml", "model:\n  idle_unload: 45\n")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().idle_unload_secs, 45, "the file key is model.idle_unload");
}

// ── the Responses socket's idle close (GitHub #329) ──────────────────────

/// `server.socket_idle_close` resolves from flag, env and file with the
/// usual precedence, defaults to five minutes, takes 0 (never), refuses a
/// value past its ceiling naming both, and is visible and patchable with no
/// reload: the live knob a socket reads.
#[test]
fn the_socket_idle_close_defaults_to_five_minutes_takes_zero_and_has_a_ceiling() {
    assert_eq!(config(&[]).socket_idle_close_secs, 300);
    assert_eq!(DEFAULT_SOCKET_IDLE_CLOSE_SECS, 300);
    let env = env_map(&[("IGNIS_SERVER_SOCKET_IDLE_CLOSE", "90")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).socket_idle_close_secs, 90);
    let env = env_map(&[("IGNIS_SERVER_SOCKET_IDLE_CLOSE", "90")]);
    let zero = expect_config(resolve(&args(&["--server-socket-idle-close", "0"]), env).expect("resolve"));
    assert_eq!(zero.socket_idle_close_secs, 0, "flag must win over env, and 0 never closes");
    let ceiling = MAX_SOCKET_IDLE_CLOSE_SECS.to_string();
    let past = (MAX_SOCKET_IDLE_CLOSE_SECS + 1).to_string();
    let err = refused(&["--server-socket-idle-close", &past]);
    assert!(err.contains(&ceiling) && err.contains(&past), "{err}");
    let field = schema::field("server", "socket_idle_close").expect("declared");
    assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    let files = MemFiles::with(&[("c.yaml", "server:\n  socket_idle_close: 45\n")]);
    assert_eq!(
        with_files(&["--config", "c.yaml"], no_env, &files).unwrap().socket_idle_close_secs,
        45,
        "the file key is server.socket_idle_close"
    );
    let live = crate::Live::of(&config(&["--server-socket-idle-close", "30"]));
    assert_eq!(live.socket_idle_close, std::time::Duration::from_secs(30));
    assert_eq!(crate::Live::default().socket_idle_close, std::time::Duration::ZERO, "a server built without a config never closes");
}

// ── loop guard (ADR 0052) ────────────────────────────────────────────────

/// The loop guard scores normalized reasoning at 1,000 characters and 0.265
/// by default; `model.loop_guard_normalize` resolves from flag, env and
/// file, and the scoring knobs are visible and patchable with no reload.
#[test]
fn the_loop_guard_scores_normalized_by_default_and_off_scores_the_text_as_written() {
    let defaults = config(&[]).loop_guard;
    assert_eq!((defaults.normalize, defaults.window_chars, defaults.ratio_permille), (true, 1000, 265));
    assert_eq!(defaults, crate::loop_guard::LoopGuardParams::default());
    assert!(!config(&["--model-loop-guard-normalize", "off"]).loop_guard.normalize);
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_NORMALIZE", "false")]);
    assert!(!expect_config(resolve(&[], env).expect("resolve")).loop_guard.normalize);
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_NORMALIZE", "off")]);
    let flag = expect_config(resolve(&args(&["--model-loop-guard-normalize", "on"]), env).expect("resolve"));
    assert!(flag.loop_guard.normalize, "flag must win over env");
    assert!(refused(&["--model-loop-guard-normalize", "maybe"]).contains("maybe"));
    for name in ["loop_guard_normalize", "loop_guard_window", "loop_guard_ratio"] {
        let field = schema::field("model", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[("c.yaml", "model:\n  loop_guard_normalize: false\n  loop_guard_window: 3000\n  loop_guard_ratio: 120\n")]);
    let prototype = with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard;
    assert_eq!((prototype.normalize, prototype.window_chars, prototype.ratio_permille), (false, 3000, 120), "the prototype's raw score");
}

/// The raw gate (0.30, 0 = none) and the clean window a rewind goes back to
/// (0.40, no margin) resolve from flag, env and file, visible and patchable
/// with no reload.
#[test]
fn the_loop_guards_raw_gate_and_clean_window_resolve_from_flag_env_and_file() {
    let defaults = config(&[]).loop_guard;
    assert_eq!((defaults.raw_gate_permille, defaults.clean_permille, defaults.margin_chars), (300, 400, 0));
    let flags = config(&["--model-loop-guard-raw-gate", "0", "--model-loop-guard-clean", "350"]).loop_guard;
    assert_eq!((flags.raw_gate_permille, flags.clean_permille), (0, 350), "0 turns the gate off");
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_RAW_GATE", "250"), ("IGNIS_MODEL_LOOP_GUARD_CLEAN", "450")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve")).loop_guard;
    assert_eq!((from_env.raw_gate_permille, from_env.clean_permille), (250, 450));
    assert!(refused(&["--model-loop-guard-raw-gate", "1000"]).contains("--model-loop-guard-raw-gate"));
    assert!(refused(&["--model-loop-guard-clean", "0"]).contains("--model-loop-guard-clean"));
    for name in ["loop_guard_raw_gate", "loop_guard_clean", "loop_guard_margin"] {
        let field = schema::field("model", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[("c.yaml", "model:\n  loop_guard_raw_gate: 320\n  loop_guard_clean: 380\n  loop_guard_margin: 200\n")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard;
    assert_eq!((file.raw_gate_permille, file.clean_permille, file.margin_chars), (320, 380, 200));
}

/// The guard rewinds by default (ADR 0052, the owner's 2026-10-14 call) and
/// `off` and `log` stay; a server built without a config runs with none, as
/// it runs with no idle unload.
#[test]
fn the_loop_guard_rewinds_by_default_and_off_and_log_stay() {
    use crate::loop_guard::LoopGuardMode;
    assert_eq!(config(&[]).loop_guard.mode, LoopGuardMode::Rewind);
    assert_eq!(crate::Live::of(&config(&[])).loop_guard.mode, LoopGuardMode::Rewind);
    assert_eq!(crate::Live::default().loop_guard.mode, LoopGuardMode::Off, "no in-process harness meets a rewind it did not ask for");
    assert_eq!(crate::Live::default().loop_guard, crate::loop_guard::LoopGuardParams { mode: LoopGuardMode::Off, ..config(&[]).loop_guard });
    for (raw, mode) in [("off", LoopGuardMode::Off), ("LOG", LoopGuardMode::Log), ("rewind", LoopGuardMode::Rewind)] {
        assert_eq!(config(&["--model-loop-guard", raw]).loop_guard.mode, mode, "{raw}");
    }
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD", "off")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).loop_guard.mode, LoopGuardMode::Off);
    assert!(refused(&["--model-loop-guard", "on"]).contains("on"));
}

/// The holdback: none by default, from flag, env and file, visible and
/// patchable with no reload, and bounded like the other character fields.
#[test]
fn the_loop_guards_holdback_is_off_by_default_and_resolves_from_flag_env_and_file() {
    assert_eq!(config(&[]).loop_guard.holdback_chars, 0);
    assert_eq!(config(&["--model-loop-guard-holdback", "3000"]).loop_guard.holdback_chars, 3000);
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_HOLDBACK", "6000")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).loop_guard.holdback_chars, 6000);
    assert!(refused(&["--model-loop-guard-holdback", "100001"]).contains("--model-loop-guard-holdback"));
    let field = schema::field("model", "loop_guard_holdback").expect("declared");
    assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    let files = MemFiles::with(&[("c.yaml", "model:\n  loop_guard_holdback: 2500\n")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard.holdback_chars, 2500);
}

/// The guard's cadence (a check every 250 characters), the cut's snap to a
/// line break (300), the room a continuation needs (512 tokens) and how
/// long one the engine refuses as full waits (60 s) are config fields too,
/// from flag, env and file, visible and patchable with no reload.
#[test]
fn the_loop_guards_cadence_snap_room_and_submit_wait_resolve_from_flag_env_and_file() {
    let defaults = config(&[]).loop_guard;
    assert_eq!(
        (defaults.check_every_chars, defaults.snap_chars, defaults.min_continuation_tokens, defaults.submit_wait_secs),
        (250, 300, 512, 60)
    );
    let flags = config(&["--model-loop-guard-check-every", "500", "--model-loop-guard-snap", "0"]).loop_guard;
    assert_eq!((flags.check_every_chars, flags.snap_chars), (500, 0), "0 never snaps");
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_MIN_CONTINUATION", "1024"), ("IGNIS_MODEL_LOOP_GUARD_SUBMIT_WAIT", "0")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve")).loop_guard;
    assert_eq!((from_env.min_continuation_tokens, from_env.submit_wait_secs), (1024, 0), "0 tries once");
    assert!(refused(&["--model-loop-guard-check-every", "0"]).contains("--model-loop-guard-check-every"));
    assert!(refused(&["--model-loop-guard-submit-wait", "3601"]).contains("--model-loop-guard-submit-wait"));
    for name in ["loop_guard_check_every", "loop_guard_snap", "loop_guard_min_continuation", "loop_guard_submit_wait"] {
        let field = schema::field("model", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[(
        "c.yaml",
        "model:\n  loop_guard_check_every: 125\n  loop_guard_snap: 600\n  loop_guard_min_continuation: 256\n  loop_guard_submit_wait: 30\n",
    )]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard;
    assert_eq!((file.check_every_chars, file.snap_chars, file.min_continuation_tokens, file.submit_wait_secs), (125, 600, 256, 30));
}

/// A loop must persist 4 checks before the guard acts, and a rewind must
/// keep a character of reasoning, by default; both resolve from flag, env
/// and file, visible and patchable with no reload, and are bounded.
#[test]
fn the_loop_guards_persistence_and_minimum_kept_resolve_from_flag_env_and_file() {
    let defaults = config(&[]).loop_guard;
    assert_eq!((defaults.persist_checks, defaults.min_kept_chars), (4, 1));
    let flags = config(&["--model-loop-guard-persist", "1", "--model-loop-guard-min-kept", "0"]).loop_guard;
    assert_eq!((flags.persist_checks, flags.min_kept_chars), (1, 0), "today's first check, and rewinds from nothing");
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_PERSIST", "6"), ("IGNIS_MODEL_LOOP_GUARD_MIN_KEPT", "500")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve")).loop_guard;
    assert_eq!((from_env.persist_checks, from_env.min_kept_chars), (6, 500));
    assert!(refused(&["--model-loop-guard-persist", "0"]).contains("--model-loop-guard-persist"));
    assert!(refused(&["--model-loop-guard-min-kept", "100001"]).contains("--model-loop-guard-min-kept"));
    for name in ["loop_guard_persist", "loop_guard_min_kept"] {
        let field = schema::field("model", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[("c.yaml", "model:\n  loop_guard_persist: 3\n  loop_guard_min_kept: 200\n")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard;
    assert_eq!((file.persist_checks, file.min_kept_chars), (3, 200));
}

/// The repeat signal's four limits (#727) resolve from flag, env and file,
/// visible and patchable with no reload, and refuse what they cannot take.
#[test]
fn the_loop_guards_repeat_limits_resolve_from_flag_env_and_file() {
    let defaults = config(&[]).loop_guard;
    let limits = |p: &crate::loop_guard::LoopGuardParams| (p.repeat_min_chars, p.repeat_max_chars, p.repeat_copies, p.repeat_varying);
    assert_eq!(limits(&defaults), (150, 16_000, 2, 1));
    let flags = config(&[
        "--model-loop-guard-repeat-min", "200", "--model-loop-guard-repeat-max", "0",
        "--model-loop-guard-repeat-copies", "3", "--model-loop-guard-repeat-varying", "0",
    ])
    .loop_guard;
    assert_eq!(limits(&flags), (200, 0, 3, 0), "0 turns the signal off; every copy verbatim");
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_REPEAT_MAX", "32000"), ("IGNIS_MODEL_LOOP_GUARD_REPEAT_VARYING", "2")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve")).loop_guard;
    assert_eq!(limits(&from_env), (150, 32_000, 2, 2));
    for (flag, value) in [
        ("--model-loop-guard-repeat-min", "0"),
        ("--model-loop-guard-repeat-copies", "1"),
        ("--model-loop-guard-repeat-varying", "11"),
        ("--model-loop-guard-repeat-max", "1000001"),
    ] {
        assert!(refused(&[flag, value]).contains(flag), "{flag} {value}");
    }
    for name in ["loop_guard_repeat_min", "loop_guard_repeat_max", "loop_guard_repeat_copies", "loop_guard_repeat_varying"] {
        let field = schema::field("model", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[("c.yaml", "model:\n  loop_guard_repeat_min: 120\n  loop_guard_repeat_copies: 2\n")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard;
    assert_eq!(limits(&file), (120, 16_000, 2, 1));
}

/// The two nudges are the model's own words by default and config fields
/// like the rest, from flag, env and file, visible and patchable with no
/// reload.
#[test]
fn the_loop_guards_nudges_resolve_from_flag_env_and_file() {
    use crate::loop_guard::{DEFAULT_NUDGE, DEFAULT_NUDGE_AGAIN};
    let defaults = config(&[]).loop_guard;
    assert_eq!((defaults.nudge.as_str(), defaults.nudge_again.as_str()), (DEFAULT_NUDGE, DEFAULT_NUDGE_AGAIN));
    let flags = config(&["--model-loop-guard-nudge", "Wait, I'm repeating myself. Let me go on to the next step."]).loop_guard;
    assert_eq!(flags.nudge, "Wait, I'm repeating myself. Let me go on to the next step.");
    assert_eq!(flags.nudge_again, DEFAULT_NUDGE_AGAIN, "each has its own field");
    let env = env_map(&[("IGNIS_MODEL_LOOP_GUARD_NUDGE_AGAIN", "Enough. Wrap up.")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).loop_guard.nudge_again, "Enough. Wrap up.");
    for name in ["loop_guard_nudge", "loop_guard_nudge_again"] {
        let field = schema::field("model", name).expect("declared");
        assert!(field.visible && field.patchable && !field.reload_required, "{field:?}");
    }
    let files = MemFiles::with(&[("c.yaml", "model:\n  loop_guard_nudge: \"Next step.\"\n  loop_guard_nudge_again: \"Wrap up.\"\n")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap().loop_guard;
    assert_eq!((file.nudge.as_str(), file.nudge_again.as_str()), ("Next step.", "Wrap up."));
}

#[test]
fn a_model_field_may_switch_models_unless_the_operator_says_otherwise() {
    assert!(config(&[]).allow_model_switch);
    for (raw, on) in [("true", true), ("1", true), ("ON", true), ("false", false), ("0", false), ("off", false)] {
        assert_eq!(config(&["--switch-allow-implicit", raw]).allow_model_switch, on, "{raw}");
    }
    let env = env_map(&[("IGNIS_SWITCH_ALLOW_IMPLICIT", "off")]);
    assert!(!expect_config(resolve(&[], env).expect("resolve")).allow_model_switch);
    assert!(refused(&["--switch-allow-implicit", "maybe"]).contains("maybe"));
}

#[test]
fn known_models_come_from_repeated_flags_or_the_env_var_and_a_flag_replaces_the_env() {
    let a = args(&[
        "--switch-known-models",
        "qwen3.8-flash-next=F:/models/Qwen3.8-Flash-Next.ninfer",
        "--switch-known-models",
        " qwen3.8-27b = F:\\models\\Qwen3.8-27B.ninfer ",
    ]);
    let config = expect_config(resolve(&a, no_env).expect("resolve"));
    assert_eq!(
        config.known_models,
        BTreeMap::from([
            ("qwen3.8-flash-next".to_owned(), PathBuf::from("F:/models/Qwen3.8-Flash-Next.ninfer")),
            ("qwen3.8-27b".to_owned(), PathBuf::from("F:\\models\\Qwen3.8-27B.ninfer")),
        ])
    );
    let env = env_map(&[("IGNIS_SWITCH_KNOWN_MODELS", "qwen3.8-27b=F:/27b.ninfer;qwen3.8-flash-next=F:/fn.ninfer")]);
    assert_eq!(expect_config(resolve(&[], &env).expect("resolve")).known_models.len(), 2);
    let flag = expect_config(resolve(&args(&["--switch-known-models", "other=F:/other.ninfer"]), &env).expect("resolve"));
    assert_eq!(flag.known_models.keys().collect::<Vec<_>>(), ["other"], "a flag overrides its env var whole");
    let err = refused(&["--switch-known-models", "m=F:/a.ninfer", "--switch-known-models", "m=F:/b.ninfer"]);
    assert!(err.contains("`m`") && err.contains("twice"), "{err}");
}

// ── speculation as a load option (P5-02, GitHub #150) ────────────────────

#[test]
fn spec_dflash2_with_a_window_in_range_parses() {
    // GitHub #687: DFlash2's range is 1..=15, two round shapes past 7.
    for n in 1..=15u32 {
        let config = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", &n.to_string()]);
        let sampled = Speculation::new(SpeculativeBackend::Dflash2, n).unwrap().with_draft_rule(DraftRule::Sampled, DrafterSampling::default());
        assert_eq!(config.speculation, Some(sampled));
    }
}

#[test]
fn a_draft_window_outside_its_range_is_refused_naming_the_flag_and_the_value() {
    for raw in ["0", "16", "-1", "seven"] {
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", raw]);
        assert!(err.contains("--spec-draft-tokens") && err.contains(raw), "{err}");
    }
    // GitHub #623, #687: the field takes 0..=15 (0 the 27B's MTP window of 0,
    // 15 DFlash2's widest), and DFlash2 refuses 0 by name, naming its own
    // range.
    assert!(refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "16"]).contains("0..=15"));
    assert!(refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "0"]).contains("1..=15"));
}

/// GitHub #687: the widest window is the backend's own. DFlash2 takes 1 to
/// 15; the MTP head keeps its 7 (0 to 7 on the 27B, where 0 loads no
/// speculation), so a window of 8 or 15, which the field's 0..=15 lets
/// through for DFlash2, is refused for the head naming the head's bound and
/// never DFlash2's.
#[test]
fn the_widest_draft_window_is_each_backends_own() {
    // Past the field's bound, whatever the backend: the flag, the value and
    // the field's range.
    for backend in ["dflash2", "mtp"] {
        for raw in ["16", "17", "100"] {
            let err = refused(&["--spec-backend", backend, "--spec-draft-tokens", raw]);
            assert!(err.contains("--spec-draft-tokens") && err.contains(raw) && err.contains("0..=15"), "{backend} {raw}: {err}");
        }
    }
    // DFlash2: every window of 1..=15 is a load at that window, on the 27B too.
    for window in [1u32, 7, 8, 9, 14, 15] {
        let loaded = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", &window.to_string()]);
        let speculation = loaded.speculation.unwrap_or_else(|| panic!("dflash2 at {window} loads speculation"));
        assert_eq!((speculation.backend(), speculation.draft_tokens()), (SpeculativeBackend::Dflash2, window));
        let on_the_27b = loaded.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("dflash2 at {window} on the 27B: {e}"));
        assert_eq!(on_the_27b.speculation.map(|s| s.draft_tokens()), Some(window), "the 27B keeps the window");
    }
    // The MTP head: a window inside the field's bound but past the head's is
    // refused by the head's.
    for raw in ["8", "9", "14", "15"] {
        let err = refused(&["--spec-backend", "mtp", "--spec-draft-tokens", raw]);
        assert!(err.contains("--spec-draft-tokens") && err.contains(raw), "mtp {raw}: {err}");
        assert!(err.contains("..=7") && !err.contains("..=15"), "mtp {raw}: the head's bound, not DFlash2's: {err}");
    }
}

#[test]
fn an_unknown_speculative_backend_is_refused_naming_every_backend() {
    let err = refused(&["--spec-backend", "eagle", "--spec-draft-tokens", "3"]);
    assert!(err.contains("--spec-backend") && err.contains("eagle"), "{err}");
    assert!(err.contains("dflash2") && err.contains("mtp"), "{err}");
}

/// GitHub #307: Flash-Next's head takes a default window, a forced one, a
/// row budget, and `off`.
#[test]
fn spec_mtp_spec_off_and_draft_rows_parse() {
    assert_eq!(
        config(&["--spec-backend", "mtp"]).speculation,
        Some(Speculation::new(SpeculativeBackend::Mtp, FLASH_NEXT_DEFAULT_DRAFT_TOKENS).unwrap())
    );
    let forced = config(&["--spec-backend", "mtp", "--spec-draft-tokens", "3", "--spec-draft-rows", "6"]);
    assert_eq!(forced.speculation, Some(Speculation::new(SpeculativeBackend::Mtp, 3).unwrap()));
    assert_eq!(forced.draft_rows, Some(6));
    let off = config(&["--spec-backend", "off"]);
    assert!(off.speculation_off && off.speculation.is_none());
    let default = config(&[]);
    assert!(!default.speculation_off && default.draft_rows.is_none());
    // GitHub #329 item 5: a budget up to the leaf's maximum, past the default's 8.
    for rows in [9, 16, 24, FLASH_NEXT_MAX_VERIFY_ROWS] {
        let wide = config(&["--spec-backend", "mtp", "--spec-draft-rows", &rows.to_string()]);
        assert_eq!(wide.draft_rows, Some(rows));
    }
    for raw in ["1", "33", "rows"] {
        let err = refused(&["--spec-draft-rows", raw]);
        assert!(err.contains("--spec-draft-rows") && err.contains(raw), "{err}");
    }
}

/// GitHub #829: Qwen4-35B-A3B's DFlash2 draft length reads a column cost, the
/// measured one unless named, 0 to 1 in thousandths, 0 the whole window.
#[test]
fn the_draft_column_cost_parses_from_zero_to_one() {
    use ignis_core::speculation::DraftLength;
    assert_eq!(config(&[]).draft_column_cost, DraftLength::DEFAULT_COLUMN_COST_MILLI);
    assert_eq!(config(&["--spec-draft-column-cost", "0.25"]).draft_column_cost, 250);
    assert_eq!(config(&["--spec-draft-column-cost", "0"]).draft_column_cost, 0);
    for raw in ["1.5", "-0.1", "cheap"] {
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-column-cost", raw]);
        assert!(err.contains("--spec-draft-column-cost") && err.contains(raw), "{err}");
    }
}

/// GitHub #833: Qwen4-35B-A3B's MTP head reads a chain step's cost, the
/// measured one unless named, 0 to 1 in thousandths, a draft setting the
/// other models' drafters ignore.
#[test]
fn the_draft_step_cost_parses_from_zero_to_one() {
    use ignis_core::speculation::MTP_CHAIN_STEP_COST_MILLI;
    assert_eq!(config(&[]).draft_step_cost, MTP_CHAIN_STEP_COST_MILLI);
    assert_eq!(config(&["--spec-draft-step-cost", "0.1"]).draft_step_cost, 100);
    assert_eq!(config(&["--spec-draft-step-cost", "0"]).draft_step_cost, 0);
    for raw in ["1.5", "-0.1", "cheap"] {
        let err = refused(&["--spec-backend", "mtp", "--spec-draft-tokens", "3", "--spec-draft-step-cost", raw]);
        assert!(err.contains("--spec-draft-step-cost") && err.contains(raw), "{err}");
    }
}

/// GitHub #986: Qwen4-35B-A3B's MTP head prices a round past 8 rows at a
/// base and a cost a row, the measured ones unless named, the base 0 to 10
/// and the row 0 to 1 in thousandths, draft settings the other models'
/// drafters ignore; the help names the defaults.
#[test]
fn the_wide_round_costs_parse_and_default_to_the_measured_ones() {
    use ignis_core::speculation::{MTP_WIDE_ROUND_COST_MILLI, MTP_WIDE_ROW_COST_MILLI};
    let costs = |flags: &[&str]| {
        let config = config(flags).for_family(ModelFamily::Qwen4_35bA3b).unwrap();
        (config.draft_wide_round_cost, config.draft_wide_row_cost)
    };
    assert_eq!(costs(&[]), (MTP_WIDE_ROUND_COST_MILLI, MTP_WIDE_ROW_COST_MILLI));
    assert_eq!(costs(&[]), (2300, 70));
    assert_eq!(costs(&["--spec-draft-wide-round-cost", "4.5", "--spec-draft-wide-row-cost", "0.1"]), (4500, 100));
    assert_eq!(costs(&["--qwen435ba3b-spec-draft-wide-round-cost", "0"]), (0, 70));
    for (flag, raw) in [("--spec-draft-wide-round-cost", "10.5"), ("--spec-draft-wide-round-cost", "-1"), ("--spec-draft-wide-row-cost", "1.5"), ("--spec-draft-wide-row-cost", "dear")] {
        let err = refused(&["--spec-backend", "mtp", "--spec-draft-tokens", "3", flag, raw]);
        assert!(err.contains(flag) && err.contains(raw), "{err}");
    }
    let round = help_block("--spec-draft-wide-round-cost");
    assert!(round.contains("IGNIS_SPEC_DRAFT_WIDE_ROUND_COST") && round.contains("default: 2.3"), "{round}");
    let row = help_block("--spec-draft-wide-row-cost");
    assert!(row.contains("IGNIS_SPEC_DRAFT_WIDE_ROW_COST") && row.contains("default: 0.07"), "{row}");
    assert!(schema::field("spec", "draft_wide_round_cost").unwrap().is_draft_setting());
    assert!(schema::field("spec", "draft_wide_row_cost").unwrap().is_draft_setting());
}

/// GitHub #986: an 8.x card prices a round past 8 rows at the costs measured
/// on one, the card their origin; a cost the operator names is kept, and a
/// Blackwell card has the field's defaults, as a load with no card read.
#[test]
fn an_8x_card_prices_a_wide_round_at_its_own_costs() {
    use ignis_core::speculation::{MTP_WIDE_ROUND_COST_8X_MILLI, MTP_WIDE_ROUND_COST_MILLI, MTP_WIDE_ROW_COST_8X_MILLI, MTP_WIDE_ROW_COST_MILLI};
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let costs = |flags: &[&str], card: profile::Card| {
        let fitted = on_card(flags, card).unwrap().for_family(qwen4).unwrap();
        (fitted.draft_wide_round_cost, fitted.draft_wide_row_cost)
    };
    let measured = (MTP_WIDE_ROUND_COST_8X_MILLI, MTP_WIDE_ROW_COST_8X_MILLI);
    for (name, capability) in [("NVIDIA GeForce RTX 3090", (8, 6)), ("NVIDIA GeForce RTX 4090", (8, 9))] {
        let card = card_of(24.0, name, capability, "86;120a");
        assert_eq!(costs(&[], card.clone()), measured, "{name}");
        assert_eq!(costs(&["--spec-draft-wide-round-cost", "1.5"], card.clone()), (1500, measured.1), "{name}");
        let started = on_card(&[], card).unwrap();
        let resolution = source::resolve_settings(started.basis.sources(), Some(qwen4), source::Fit::Start).unwrap();
        for field in ["draft_wide_round_cost", "draft_wide_row_cost"] {
            assert_eq!(resolution.origin("spec", field).map(|origin| origin.source), Some(source::Source::Card), "{name} {field}");
        }
    }
    let defaults = (MTP_WIDE_ROUND_COST_MILLI, MTP_WIDE_ROW_COST_MILLI);
    assert_eq!(costs(&[], profile::Card::blackwell(32 << 30)), defaults);
    assert_eq!(costs(&["--profile", "rtx5090"], profile::Card::Absent), defaults);
}

/// GitHub #987: the rows a Qwen4-35B-A3B verify round takes its dense
/// matrices and mixes in one launch from read 2 to 9, 9 unless named, a
/// value outside refused naming the flag. An 8.x card takes 2, the card the
/// origin, under either drafter; a value the operator names is kept. A
/// Blackwell card, a load with no card read, matrices in six bits (which
/// take no such launch) and Flash-Next keep 9. And the rows reach the load's
/// speculation, which hands them to the leaf.
#[test]
fn an_8x_card_takes_a_verify_round_in_one_launch_from_two_rows() {
    use ignis_core::speculation::{VERIFY_LAUNCH_FROM_ROWS, VERIFY_LAUNCH_FROM_ROWS_8X};
    assert_eq!((VERIFY_LAUNCH_FROM_ROWS, VERIFY_LAUNCH_FROM_ROWS_8X, ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS_MIN), (9, 2, 2));
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let named = |flags: &[&str]| config(flags).for_family(qwen4).unwrap().draft_launch_rows;
    assert_eq!(named(&[]), 9);
    assert_eq!(named(&["--spec-draft-launch-rows", "4"]), 4);
    assert_eq!(named(&["--qwen435ba3b-spec-draft-launch-rows", "2"]), 2);
    for raw in ["1", "10", "0", "few"] {
        let err = refused(&["--spec-backend", "mtp", "--spec-draft-tokens", "3", "--spec-draft-launch-rows", raw]);
        assert!(err.contains("--spec-draft-launch-rows") && err.contains(raw), "{err}");
    }
    let help = help_block("--spec-draft-launch-rows");
    assert!(help.contains("IGNIS_SPEC_DRAFT_LAUNCH_ROWS") && help.contains("default: 9"), "{help}");
    assert!(schema::field("spec", "draft_launch_rows").unwrap().is_draft_setting());

    let rows = |flags: &[&str], card: &profile::Card, family| on_card(flags, card.clone()).unwrap().for_family(family).unwrap().draft_launch_rows;
    let dflash2 = ["--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "7"];
    for (name, capability) in [("NVIDIA GeForce RTX 3090", (8, 6)), ("NVIDIA GeForce RTX 4090", (8, 9))] {
        let card = card_of(24.0, name, capability, "86;120a");
        assert_eq!(rows(&[], &card, qwen4), 2, "{name}");
        assert_eq!(rows(&dflash2, &card, qwen4), 2, "{name}, DFlash2");
        assert_eq!(rows(&["--spec-draft-launch-rows", "9"], &card, qwen4), 9, "{name}, named");
        assert_eq!(rows(&["--model-dense-six-bit", "true"], &card, qwen4), 9, "{name}, six bits");
        assert_eq!(rows(&["--speed-options", "on"], &card, qwen4), 9, "{name}, six bits by the switch");
        assert_eq!(rows(&[], &card, ModelFamily::FlashNext), 9, "{name}, Flash-Next");
        let started = on_card(&[], card).unwrap();
        let resolution = source::resolve_settings(started.basis.sources(), Some(qwen4), source::Fit::Start).unwrap();
        assert_eq!(resolution.origin("spec", "draft_launch_rows").map(|origin| origin.source), Some(source::Source::Card), "{name}");
        let shape = crate::runtime::EngineShape::from(&started.for_family(qwen4).unwrap()).for_family(qwen4);
        let present = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(crate::runtime::flash_next_speculation(&shape, present).unwrap().unwrap().launch_from(), 2, "{name}");
    }
    assert_eq!(rows(&[], &card_of(16.0, "NVIDIA GeForce RTX 4080", (8, 9), "86;120a"), qwen4), 2, "a 16 GB 8.x card");
    assert_eq!(rows(&[], &profile::Card::blackwell(32 << 30), qwen4), 9);
    assert_eq!(rows(&["--profile", "rtx5090"], &profile::Card::Absent, qwen4), 9, "no card read");
}

/// GitHub #986: where a round past 8 rows takes its dense matrices in one
/// launch a product -- every card, the matrices in FP8
/// -- Qwen4-35B-A3B's MTP head with no row budget named takes 32 rows, its
/// draft length allotting within them, the card the origin of both; a budget
/// a profile or the operator names is kept, and so are the rows the operator
/// names for the draft length. With the matrices
/// in six bits (by its field or the speed options' switch), under DFlash2 and
/// on Flash-Next, nothing changes: 8 rows. With no card read, nothing either.
/// And the budget reaches the load's speculation, which sizes its rounds.
#[test]
fn qwen4s_mtp_head_takes_32_rows_where_a_wide_round_runs_in_one_launch_a_product() {
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let blackwell = profile::Card::blackwell(32 << 30);
    let rows = |flags: &[&str], card: &profile::Card, family| {
        let fitted = on_card(flags, card.clone()).unwrap().for_family(family).unwrap();
        (fitted.draft_rows, fitted.draft_length_rows)
    };
    assert_eq!(rows(&[], &blackwell, qwen4), (Some(32), 32));
    let fitted = on_card(&[], blackwell.clone()).unwrap();
    let resolution = source::resolve_settings(fitted.basis.sources(), Some(qwen4), source::Fit::Start).unwrap();
    for name in ["draft_rows", "draft_length_rows"] {
        assert_eq!(resolution.origin("spec", name).map(|origin| origin.source), Some(source::Source::Card), "{name}");
    }
    let shape = crate::runtime::EngineShape::from(&fitted.for_family(qwen4).unwrap()).for_family(qwen4);
    let present = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let speculation = crate::runtime::flash_next_speculation(&shape, present).unwrap().unwrap();
    let speculation = crate::runtime::flash_next_draft_vocab(speculation, &shape, "qwen4-35b-a3b", 248_320).unwrap();
    assert_eq!((speculation.row_budget(), speculation.window(4), speculation.window(8), speculation.decode_rows(8)), (32, 7, 3, 32));
    assert_eq!(speculation.draft_length().rows(), 32);
    // Named budgets and rows are kept.
    assert_eq!(rows(&["--qwen435ba3b-spec-draft-rows", "16"], &blackwell, qwen4), (Some(16), 16));
    assert_eq!(rows(&["--spec-draft-rows", "0"], &blackwell, qwen4), (Some(0), 8));
    assert_eq!(rows(&["--spec-draft-length-rows", "8"], &blackwell, qwen4), (Some(32), 8));
    assert_eq!(rows(&[], &profile::Card::blackwell(16 << 30), qwen4), (Some(8), 8), "rtx-16gb names 8");
    for card in [card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a"), card_of(24.0, "NVIDIA GeForce RTX 4090", (8, 9), "86;120a")] {
        assert_eq!(rows(&[], &card, qwen4), (Some(32), 32), "{card:?}");
    }
    // Elsewhere, 8.
    assert_eq!(rows(&["--model-dense-six-bit", "true"], &blackwell, qwen4), (None, 8), "six bits");
    assert_eq!(rows(&["--speed-options", "on"], &blackwell, qwen4), (None, 8), "six bits by the switch");
    let dflash2 = ["--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "7"];
    assert_eq!(rows(&dflash2, &blackwell, qwen4), (None, 8), "DFlash2");
    assert_eq!(rows(&[], &blackwell, ModelFamily::FlashNext).1, 8, "Flash-Next");
    let unread = on_card(&["--profile", "rtx5090"], profile::Card::Absent).unwrap();
    assert_eq!(unread.for_family(qwen4).unwrap().draft_rows, None, "no card read");
}

/// GitHub #869: the rows Qwen4-35B-A3B's draft length allots a round within
/// read 2 to the widest row budget, 8 unless named, a value outside refused
/// naming the flag; the help names the default.
#[test]
fn the_draft_length_rows_read_two_to_the_widest_budget() {
    use ignis_core::speculation::DraftLength;
    assert_eq!(config(&[]).draft_length_rows, DraftLength::DEFAULT_ROWS);
    assert_eq!(config(&["--spec-draft-length-rows", "16"]).draft_length_rows, 16);
    assert_eq!(config(&["--spec-draft-length-rows", "2"]).draft_length_rows, 2);
    assert_eq!(config(&["--spec-draft-length-rows", "32"]).draft_length_rows, 32);
    for raw in ["0", "1", "33", "rows"] {
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-length-rows", raw]);
        assert!(err.contains("--spec-draft-length-rows") && err.contains(raw), "{err}");
    }
    let rows = help_block("--spec-draft-length-rows");
    assert!(rows.contains("IGNIS_SPEC_DRAFT_LENGTH_ROWS") && rows.contains("default: 8"), "{rows}");
}

/// GitHub #869: Qwen4-35B-A3B's draft vocabulary is on unless turned off,
/// by flag, by its own section's flag or by env var, as any switch reads.
#[test]
fn the_draft_vocabulary_is_on_unless_turned_off() {
    assert!(config(&[]).draft_vocab);
    assert!(!config(&["--spec-draft-vocab", "off"]).draft_vocab);
    let scoped = config(&["--qwen435ba3b-spec-draft-vocab", "false"]);
    assert!(!scoped.for_family(ModelFamily::Qwen4_35bA3b).unwrap().draft_vocab);
    let env = expect_config(resolve(&args(&[]), env_map(&[("IGNIS_SPEC_DRAFT_VOCAB", "0")])).expect("resolve"));
    assert!(!env.draft_vocab);
    let err = refused(&["--spec-draft-vocab", "sometimes"]);
    assert!(err.contains("--spec-draft-vocab") && err.contains("sometimes"), "{err}");
}

/// GitHub #890: the rounds Qwen4-35B-A3B's draft length prices a round at are
/// the column cost's (`linear`) unless named; the `rtx5090` profile names the
/// rounds measured on its card (`rtx5090`) for Qwen4-35B-A3B, and no other
/// profile names any. A value outside is refused naming the flag.
#[test]
fn the_draft_round_costs_are_the_column_costs_unless_the_rtx5090_profile_or_the_operator_names_measured_ones() {
    use ignis_core::speculation::DraftRoundCosts::{Linear, Rtx5090};
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let costs = |flags: &[&str]| config(flags).for_family(qwen4).unwrap().draft_round_costs;
    assert_eq!(costs(&["--profile", "rtx5090"]), Rtx5090);
    assert_eq!(config(&["--profile", "rtx5090"]).draft_round_costs, Linear, "the profile names them for Qwen4-35B-A3B");
    for profile in ["none", "rtx-16gb", "rtx-24gb", "rtxpro6000", "dgx-spark"] {
        assert_eq!(costs(&["--profile", profile]), Linear, "{profile}");
    }
    assert_eq!(costs(&["--profile", "rtx5090", "--qwen435ba3b-spec-draft-round-costs", "linear"]), Linear);
    assert_eq!(costs(&["--profile", "none", "--spec-draft-round-costs", "rtx5090"]), Rtx5090);
    for raw in ["rtx4090", "measured"] {
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-round-costs", raw]);
        assert!(err.contains("--spec-draft-round-costs") && err.contains(raw), "{err}");
    }
    let help = help_block("--spec-draft-round-costs");
    assert!(help.contains("IGNIS_SPEC_DRAFT_ROUND_COSTS") && help.contains("default: linear"), "{help}");
}

/// GitHub #881: Qwen4-35B-A3B's dense matrices in six bits are off unless
/// turned on, by flag or by env var, and a Qwen4-35B-A3B load reads it; a
/// value that is no switch is refused by the flag's name.
#[test]
fn the_dense_six_bit_form_is_off_unless_turned_on() {
    assert!(!config(&[]).dense_six_bit);
    assert!(config(&["--model-dense-six-bit", "on"]).dense_six_bit);
    assert!(config(&["--model-dense-six-bit", "true"]).for_family(ModelFamily::Qwen4_35bA3b).unwrap().dense_six_bit);
    let env = expect_config(resolve(&args(&[]), env_map(&[("IGNIS_MODEL_DENSE_SIX_BIT", "1")])).expect("resolve"));
    assert!(env.dense_six_bit);
    let err = refused(&["--model-dense-six-bit", "sometimes"]);
    assert!(err.contains("--model-dense-six-bit") && err.contains("sometimes"), "{err}");
}

/// With no window anywhere, not named and not a profile's (GitHub #733: a
/// profile's window for the 27B is the unscoped backend's too).
#[test]
fn spec_without_a_draft_window_is_refused() {
    let err = refused(&["--profile", "none", "--spec-backend", "dflash2"]);
    // GitHub #687: the window DFlash2 asks for is one of its own 1..=15.
    assert!(err.contains("--spec-draft-tokens") && err.contains("1..=15"), "{err}");
    assert_eq!(err, refused(&["--profile", "none", "--spec-backend", "dflash2", "--qwen38flashnext-spec-backend", "mtp"]));
}

/// GitHub #733: an unscoped `--spec-backend dflash2` with no window named,
/// as make's start names it (`SPEC=dflash2`, `DRAFT_TOKENS` empty since
/// #684), takes the window the profile gives the 27B: under every built-in
/// profile the 27B fits it as it fits `--qwen38-spec-backend dflash2`, and
/// under `rtx5090` as it fits no spec flag at all. A switch to Flash-Next
/// drops it, and a start on Flash-Next refuses it naming Flash-Next's
/// drafter, as each does beside a named window; the effective document it
/// writes reads back to the same load.
#[test]
fn an_unscoped_dflash2_takes_the_window_the_profile_gives_the_27b() {
    use ignis_core::ShapePolicy;
    let on_27b = |config: &Config| config.for_family(ModelFamily::Qwen38_27b).map(|fitted| fitted.speculation);
    for name in profile::built_in().keys() {
        let under = |backend: &'static str| resolve(&args(&["--profile", name.as_str(), backend, "dflash2"]), no_env).map(expect_config);
        let scoped = under("--qwen38-spec-backend").and_then(|config| on_27b(&config));
        let scoped = scoped.unwrap_or_else(|e| panic!("`{name}`, scoped: {e}"));
        let unscoped = under("--spec-backend").unwrap_or_else(|e| panic!("`{name}`: {e}"));
        assert_eq!(on_27b(&unscoped).unwrap_or_else(|e| panic!("`{name}`: {e}")), scoped, "the `{name}` profile");
        assert_eq!(scoped.map(|s| s.backend()), Some(SpeculativeBackend::Dflash2), "the `{name}` profile");
    }
    let runs = |speculation: Option<Speculation>| speculation.map(|s| (s.backend(), s.draft_tokens(), s.shape_policy_runs()));
    let unscoped = config(&["--profile", "rtx5090", "--spec-backend", "dflash2"]);
    assert_eq!(runs(on_27b(&unscoped).unwrap()), Some((SpeculativeBackend::Dflash2, 15, ShapePolicy::Mixed)));
    assert_eq!(on_27b(&unscoped).unwrap(), on_27b(&config(&["--profile", "rtx5090"])).unwrap(), "as with no spec flag");

    // make's start line on a CUDA build, as `make config` prints it.
    let make = config(&[
        "--server-bind",
        "127.0.0.1:8000",
        "--model-artifact",
        "./models/qwen3_8_27b_nvfp4full-v2.ninfer",
        "--model-kv-format",
        "hq-e8-2b",
        "--reuse-kv-host-pool-bytes",
        "8G",
        "--qwen38flashnext-reuse-kv-host-pool-bytes",
        "2G",
        "--spec-backend",
        "dflash2",
        "--server-ui",
        "--server-system-message-policy",
        "merge",
        "--server-developer-message-policy",
        "inplace",
    ]);
    assert_eq!(runs(on_27b(&make).unwrap()), Some((SpeculativeBackend::Dflash2, 15, ShapePolicy::Mixed)), "make's start");

    let qwen = unscoped.for_family(ModelFamily::Qwen38_27b).unwrap();
    let (switched, dropped) = fit_to_family(&qwen, ModelFamily::FlashNext).expect("a switch to Flash-Next");
    assert!(switched.speculation.is_none(), "{:?}", switched.speculation);
    assert!(dropped.iter().any(|flag| flag == "--spec-backend"), "{dropped:?}");
    let err = unscoped.for_family(ModelFamily::FlashNext).expect_err("Flash-Next drafts with its head").0;
    assert!(err.contains("--spec-backend dflash2") && err.contains("Qwen3.8-Flash-Next") && err.contains("mtp"), "{err}");

    let files = MemFiles::with(&[("c.yaml", &Format::Yaml.write(&file::effective_document(&unscoped)))]);
    let read = with_files(&["--config", "c.yaml"], no_env, &files).expect("the effective document reads back");
    assert_eq!(on_27b(&read).unwrap(), on_27b(&unscoped).unwrap());
}

/// GitHub #729: a DFlash2 setting is ignored where no DFlash2 drafts: with no
/// backend, under `off`, and beside the 27B's MTP head, each load the one it
/// makes without it.
fn ignored_where_no_dflash2_drafts(flag: [&str; 2]) {
    let none = config(&["--profile", "none", flag[0], flag[1]]);
    assert_eq!((none.speculation, none.speculation_off), (None, false), "{flag:?} with no backend");
    let off = config(&["--spec-backend", "off", flag[0], flag[1]]);
    assert_eq!((off.speculation, off.speculation_off), (None, true), "{flag:?} under `off`");
    let head = the_27b_mtp(&["--spec-backend", "mtp", flag[0], flag[1]]).unwrap_or_else(|e| panic!("{flag:?}: {e}"));
    assert_eq!(head.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)), "{flag:?} beside the 27B's MTP head");
}

#[test]
fn the_draft_head_defaults_to_full_and_takes_shortlist_by_flag_or_env() {
    let full = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]);
    assert_eq!(full.speculation.map(|s| s.proposal_head()), Some(ProposalHead::Full));
    let short = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-head", "shortlist"]);
    assert_eq!(short.speculation.map(|s| s.proposal_head()), Some(ProposalHead::Shortlist));
    assert_eq!(short.speculation.map(|s| s.draft_tokens()), Some(7));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "7"), ("IGNIS_SPEC_DRAFT_HEAD", "shortlist")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(from_env.speculation.map(|s| s.proposal_head()), Some(ProposalHead::Shortlist));
}

/// ADR 0063: `auto` is a third spelling of the head, which the config keeps
/// as given and the load's speculation resolves to the full head -- with
/// DFlash2, and with MTP, whose only head it is. GitHub #729: without a
/// backend it is ignored.
#[test]
fn the_draft_head_auto_is_kept_as_configured_and_resolves_to_full() {
    let auto = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-head", "auto"]);
    assert_eq!(auto.settings().spec.draft_head, Some(ProposalHeadSetting::Auto));
    assert_eq!(auto.speculation.map(|s| s.proposal_head()), Some(ProposalHead::Full));
    let mtp = config(&["--spec-backend", "mtp", "--spec-draft-head", "auto"]);
    assert_eq!(mtp.speculation.map(|s| s.proposal_head()), Some(ProposalHead::Full), "mtp's one head");
    assert!(config(&["--profile", "none", "--spec-draft-head", "auto"]).speculation.is_none(), "no backend");
}

#[test]
fn a_draft_head_with_an_unknown_name_is_refused() {
    let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-head", "tiny"]);
    assert!(err.contains("--spec-draft-head") && err.contains("tiny"), "{err}");
}

/// GitHub #576 (ADR 0090): the draft rule and the drafter's two settings ride
/// the load's speculation: the fixed draft at 0.9 and 0.95 unless named, by
/// flag or env var, each a reload, and the effective configuration writes
/// them in the 27B's section, from which a start reads them back.
#[test]
fn the_draft_rule_is_sampled_unless_fixed_is_named_and_rides_the_speculation() {
    use ignis_core::{DraftRule, DrafterSampling};
    let drafter = |factor, top_p| DrafterSampling { temperature_factor_milli: factor, top_p_milli: top_p };
    let rule = |config: &Config| config.speculation.map(|s| (s.draft_rule(), s.drafter_sampling()));
    let default = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]);
    assert_eq!(rule(&default), Some((DraftRule::Sampled, drafter(900, 950))));
    // GitHub #578: today's rule stays selectable, by flag and by env, and the
    // MTP head of Flash-Next drafts the one rule it has.
    let fixed = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-rule", "fixed"]);
    assert_eq!(rule(&fixed), Some((DraftRule::Fixed, drafter(900, 950))));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "7"), ("IGNIS_SPEC_DRAFT_RULE", "fixed")]);
    assert_eq!(rule(&expect_config(resolve(&[], env).expect("resolve"))), Some((DraftRule::Fixed, drafter(900, 950))));
    let mtp = config(&["--spec-backend", "mtp"]);
    assert_eq!(rule(&mtp).map(|r| r.0), Some(DraftRule::Fixed));
    // GitHub #976: Qwen4-35B-A3B's MTP head reads them too, on the draft vocabulary it draws from; its
    // DFlash2 and Flash-Next's head do not.
    let of = |flags: &[&str], family| rule(&config(flags).for_family(family).expect("starts the model"));
    let qwen4 = |flags: &[&str]| of(flags, ModelFamily::Qwen4_35bA3b);
    assert_eq!(qwen4(&["--spec-backend", "mtp"]), Some((DraftRule::Sampled, drafter(900, 950))));
    let named = ["--spec-backend", "mtp", "--spec-drafter-temperature-factor", "0.8", "--spec-drafter-top-p", "1"];
    assert_eq!(qwen4(&named), Some((DraftRule::Sampled, drafter(800, 1000))));
    let fixed_there = ["--spec-backend", "mtp", "--spec-draft-rule", "fixed"];
    assert_eq!(qwen4(&fixed_there).map(|r| r.0), Some(DraftRule::Fixed));
    let whole_head = ["--spec-backend", "mtp", "--spec-draft-vocab", "off"];
    assert_eq!(qwen4(&whole_head).map(|r| r.0), Some(DraftRule::Fixed), "the whole head draws no draft");
    assert_eq!(qwen4(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]).map(|r| r.0), Some(DraftRule::Fixed));
    assert_eq!(of(&["--spec-backend", "mtp"], ModelFamily::FlashNext).map(|r| r.0), Some(DraftRule::Fixed));
    let flags = [
        "--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-rule", "sampled",
        "--spec-drafter-temperature-factor", "0.8", "--spec-drafter-top-p", "1",
    ];
    let sampled = config(&flags);
    assert_eq!(rule(&sampled), Some((DraftRule::Sampled, drafter(800, 1000))));
    assert_eq!(sampled.speculation.map(|s| (s.backend(), s.draft_tokens())), Some((SpeculativeBackend::Dflash2, 7)));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "7"), ("IGNIS_SPEC_DRAFT_RULE", "sampled")]);
    assert_eq!(rule(&expect_config(resolve(&[], env).expect("resolve"))), Some((DraftRule::Sampled, drafter(900, 950))));
    for name in ["draft_rule", "drafter_temperature_factor", "drafter_top_p"] {
        let meta = schema::field("spec", name).unwrap();
        assert!(meta.reload_required && meta.visible && meta.patchable, "spec.{name}: a visible, patchable reload");
        assert!(meta.applies.refused_by(ModelFamily::FlashNext) && !meta.applies.refused_by(ModelFamily::Qwen38_27b), "spec.{name}: the 27B's");
    }
    let document = file::effective_document(&sampled);
    let section = &document["spec"][field::scope(ModelFamily::Qwen38_27b)];
    assert_eq!((section["draft_rule"].clone(), section["drafter_temperature_factor"].clone(), section["drafter_top_p"].clone()), (serde_json::json!("sampled"), serde_json::json!(0.8), serde_json::json!(1.0)), "{document}");
    for (name, format) in [("c.yaml", Format::Yaml), ("c.json", Format::Json)] {
        let files = MemFiles::with(&[(name, &format.write(&document))]);
        let read = with_files(&["--config", name], no_env, &files).unwrap_or_else(|e| panic!("{name}: {e}"));
        let read = read.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rule(&read), Some((DraftRule::Sampled, drafter(800, 1000))), "{name}");
    }
}

/// GitHub #576: the three are refused out of their ranges. GitHub #729: where
/// no DFlash2 drafts -- on Flash-Next, with no backend, with `off` and beside
/// the 27B's MTP head -- each is ignored.
#[test]
fn the_draft_rule_is_ignored_where_no_dflash2_drafts_and_refused_out_of_its_range() {
    let named = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-rule", "sampled"]);
    assert!(served_model_for(&named, ModelFamily::Qwen38_27b).is_ok());
    let head = |flags: &[&str]| config(flags).for_family(ModelFamily::FlashNext).unwrap_or_else(|e| panic!("{flags:?}: {e}")).speculation;
    let alone = head(&["--spec-backend", "mtp"]);
    assert_eq!(head(&["--spec-backend", "mtp", "--spec-draft-rule", "fixed"]), alone, "Flash-Next's head");
    assert_eq!(head(&["--spec-backend", "mtp", "--spec-drafter-temperature-factor", "0.5"]), alone, "Flash-Next's head");

    for flag in [["--spec-draft-rule", "fixed"], ["--spec-drafter-top-p", "0.9"], ["--spec-drafter-temperature-factor", "1"]] {
        ignored_where_no_dflash2_drafts(flag);
    }
    let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-draft-rule", "coupled"]);
    assert!(err.contains("--spec-draft-rule") && err.contains("coupled"), "{err}");
    for (flag, raw) in [("--spec-drafter-top-p", "1.5"), ("--spec-drafter-temperature-factor", "5"), ("--spec-drafter-top-p", "-0.1")] {
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", flag, raw]);
        assert!(err.contains(flag) && err.contains(raw), "{err}");
    }
}

/// GitHub #689: the shape rule's two thresholds ride the speculation, 7 to
/// enter and 6 to stay unless named, by flag or env, each a visible,
/// patchable reload of the 27B's. A stay threshold past the draft window of
/// a load with an extended shape is refused naming the field and the window
/// (no extended round could take it); at 7 drafts or fewer no round reads it.
/// Outside the fields' ranges they are refused by name; where no DFlash2
/// drafts they are ignored (GitHub #729).
#[test]
fn the_shape_rules_thresholds_ride_the_speculation_and_a_stay_past_the_window_is_refused() {
    let thresholds = |config: &Config| config.speculation.map(|s| (s.shape_rule().enter_accepted(), s.shape_rule().stay_accepted()));
    let default = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "15"]);
    assert_eq!(thresholds(&default), Some((7, 6)));
    let named = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "15", "--spec-shape-enter-accepted", "5", "--spec-shape-stay-accepted", "15"]);
    assert_eq!(thresholds(&named), Some((5, 15)));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "10"), ("IGNIS_SPEC_SHAPE_STAY_ACCEPTED", "10")]);
    assert_eq!(thresholds(&expect_config(resolve(&[], env).expect("resolve"))), Some((7, 10)));
    for name in ["shape_enter_accepted", "shape_stay_accepted"] {
        let meta = schema::field("spec", name).unwrap();
        assert!(meta.reload_required && meta.visible && meta.patchable, "spec.{name}: a visible, patchable reload");
        assert!(meta.applies.refused_by(ModelFamily::FlashNext) && !meta.applies.refused_by(ModelFamily::Qwen38_27b), "spec.{name}: the 27B's");
    }
    // Past the window, on a load of two shapes: refused naming the field and the window.
    for window in [8u32, 10, 14] {
        let past = (window + 1).to_string();
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", &window.to_string(), "--spec-shape-stay-accepted", &past]);
        assert!(
            err.contains(&format!("--spec-shape-stay-accepted {past}")) && err.contains(&format!("--spec-draft-tokens {window}")),
            "window {window}: {err}"
        );
        let at = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", &window.to_string(), "--spec-shape-stay-accepted", &window.to_string()]);
        assert_eq!(thresholds(&at), Some((7, window)), "window {window}: a stay of the whole window is taken");
    }
    // A load of one shape never reads it.
    let one_shape = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-shape-stay-accepted", "12"]);
    assert_eq!(thresholds(&one_shape), Some((7, 12)));
    // Outside the fields' ranges.
    for (flag, raw) in [("--spec-shape-enter-accepted", "8"), ("--spec-shape-enter-accepted", "0"), ("--spec-shape-stay-accepted", "16"), ("--spec-shape-stay-accepted", "0")] {
        let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "15", flag, raw]);
        assert!(err.contains(flag) && err.contains(raw), "{flag} {raw}: {err}");
    }
    // Where no DFlash2 drafts: no backend, `off`, and the 27B's MTP head.
    for flag in [["--spec-shape-enter-accepted", "5"], ["--spec-shape-stay-accepted", "4"]] {
        ignored_where_no_dflash2_drafts(flag);
    }
}

/// GitHub #690: the shape policy rides the speculation, `aggregate` over each
/// lane's last 16 rounds at the loaded body's cost table (`auto`, GitHub #720)
/// unless named, by flag, env or file (the ratios a list of four there), each
/// a visible, patchable reload of the 27B's; the effective configuration
/// writes them in the 27B's section, from which a start reads them back. A
/// policy that is neither, a window outside 1..=64 and a table that is not
/// four ratios in 1..=2 are refused by name; where no DFlash2 drafts each is
/// ignored (GitHub #729).
#[test]
fn the_shape_policy_rides_the_speculation_with_its_estimate_window_and_its_period_ratios() {
    use ignis_core::{PeriodTableSetting, ShapePolicy};
    let policy = |config: &Config| {
        config.speculation.map(|s| (s.shape_policy(), s.shape_estimate().rounds(), s.shape_estimate().period_table_setting()))
    };
    let wide = ["--spec-backend", "dflash2", "--spec-draft-tokens", "15"];
    let with = |more: &[&'static str]| -> Vec<&'static str> { wide.iter().chain(more).copied().collect() };
    assert_eq!(policy(&config(&wide)), Some((ShapePolicy::Aggregate, 16, PeriodTableSetting::Auto)));
    let named = config(&with(&["--spec-shape-policy", "all", "--spec-shape-estimate-rounds", "8", "--spec-shape-period-ratios", "1,1.2,1.25,2"]));
    assert_eq!(policy(&named), Some((ShapePolicy::All, 8, PeriodTableSetting::Uniform([1000, 1200, 1250, 2000]))));
    let env = env_map(&[
        ("IGNIS_SPEC_BACKEND", "dflash2"),
        ("IGNIS_SPEC_DRAFT_TOKENS", "10"),
        ("IGNIS_SPEC_SHAPE_POLICY", "aggregate"),
        ("IGNIS_SPEC_SHAPE_ESTIMATE_ROUNDS", "64"),
        ("IGNIS_SPEC_SHAPE_PERIOD_RATIOS", "1.1;1.2;1.3;1.4"),
    ]);
    assert_eq!(policy(&expect_config(resolve(&[], env).expect("resolve"))), Some((ShapePolicy::Aggregate, 64, PeriodTableSetting::Uniform([1100, 1200, 1300, 1400]))));
    for name in ["shape_policy", "shape_estimate_rounds", "shape_period_ratios"] {
        let meta = schema::field("spec", name).unwrap();
        assert!(meta.reload_required && meta.visible && meta.patchable, "spec.{name}: a visible, patchable reload");
        assert!(meta.applies.refused_by(ModelFamily::FlashNext) && !meta.applies.refused_by(ModelFamily::Qwen38_27b), "spec.{name}: the 27B's");
    }
    let document = file::effective_document(&named);
    let section = &document["spec"][field::scope(ModelFamily::Qwen38_27b)];
    assert_eq!(
        (section["shape_policy"].clone(), section["shape_estimate_rounds"].clone(), section["shape_period_ratios"].clone()),
        (
            serde_json::json!("all"),
            serde_json::json!(8),
            // GitHub #720: written as the four ratios it was given, so that its mixed entries stay the
            // loaded body's (GitHub #715 wrote the table, the NVFP4 body's mixed entries beside them).
            serde_json::json!([1.0, 1.2, 1.25, 2.0])
        ),
        "{document}"
    );
    for (name, format) in [("c.yaml", Format::Yaml), ("c.json", Format::Json)] {
        let files = MemFiles::with(&[(name, &format.write(&document))]);
        let read = with_files(&["--config", name], no_env, &files).unwrap_or_else(|e| panic!("{name}: {e}"));
        let read = read.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(policy(&read), Some((ShapePolicy::All, 8, PeriodTableSetting::Uniform([1000, 1200, 1250, 2000]))), "{name}: read back as the four-value form");
    }
    // Outside the fields' ranges, and a table that is not four ratios.
    for (flag, raw) in [
        ("--spec-shape-policy", "some"),
        ("--spec-shape-estimate-rounds", "0"),
        ("--spec-shape-estimate-rounds", "65"),
        ("--spec-shape-period-ratios", "1.15,1.23,1.31"),
        ("--spec-shape-period-ratios", "1.15,1.23,1.27,1.31,1.4"),
        ("--spec-shape-period-ratios", "1.15,0.9,1.27,1.31"),
        ("--spec-shape-period-ratios", "1.15,1.23,2.1,1.31"),
        ("--spec-shape-period-ratios", "1.15,fast,1.27,1.31"),
    ] {
        let err = refused(&with(&[flag, raw]));
        assert!(err.contains(flag) && err.contains(raw), "{flag} {raw}: {err}");
    }
    // Where no DFlash2 drafts: no backend, `off`, and the 27B's MTP head.
    for flag in [["--spec-shape-policy", "all"], ["--spec-shape-estimate-rounds", "8"], ["--spec-shape-period-ratios", "1.1,1.2,1.3,1.4"]] {
        ignored_where_no_dflash2_drafts(flag);
    }
}

/// GitHub #715 (spec #711): `mixed` is a third shape policy, taken by flag,
/// env and file, which the `rtx5090` profile gives (GitHub #722, the owner's
/// decision after its served gate) and every other built-in profile gives
/// `aggregate`; at 7 drafts it
/// is accepted and changes nothing. The cost table is taken in both forms: its
/// seven rows (`/` between rows on a flag or in the env, a list of seven lists
/// in a file), and the four ratios of the form before it, read as its uniform
/// entries beside the loaded body's mixed ones. A table of other rows, a row
/// of the wrong length, a ratio outside 1..=2 or one that is not a number is
/// refused, naming the flag and the value.
#[test]
fn the_mixed_policy_and_the_cost_tables_two_forms_are_taken_and_only_the_rtx5090_profile_gives_mixed() {
    use ignis_core::{PeriodTable, PeriodTableSetting, ShapePolicy};
    let policy = |config: &Config| config.speculation.map(|s| (s.shape_policy(), s.shape_estimate().period_table_setting()));
    let wide = ["--spec-backend", "dflash2", "--spec-draft-tokens", "15"];
    let with = |more: &[&'static str]| -> Vec<&'static str> { wide.iter().chain(more).copied().collect() };
    assert_eq!(policy(&config(&with(&["--spec-shape-policy", "mixed"]))), Some((ShapePolicy::Mixed, PeriodTableSetting::Auto)));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "15"), ("IGNIS_SPEC_SHAPE_POLICY", "mixed")]);
    assert_eq!(policy(&expect_config(resolve(&[], env).expect("resolve"))).map(|(policy, _)| policy), Some(ShapePolicy::Mixed));
    let seven = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--spec-shape-policy", "mixed"]);
    assert_eq!(policy(&seven).map(|(policy, _)| policy), Some(ShapePolicy::Mixed), "taken at 7 drafts");
    assert!(!seven.speculation.unwrap().has_extended_shape(), "where no round shape reads it");
    // Every profile's default, on the 27B.
    let profiles = profile::built_in();
    assert!(profiles.contains_key("rtx5090"), "{:?}", profiles.keys());
    for name in profiles.keys() {
        let config = config(&["--profile", name]).for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{name}: {e}"));
        let given = if name == "rtx5090" { ShapePolicy::Mixed } else { ShapePolicy::Aggregate };
        assert_eq!(config.settings().spec.shape_policy, given, "the `{name}` profile");
    }
    // The table's seven rows, by flag and by env.
    let rows = "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,1.24/1.5";
    let mut want = PeriodTableSetting::Table(PeriodTable::from_rows(&[
        vec![1100],
        vec![1150, 1250],
        vec![1120, 1300, 1400],
        vec![1130, 1220, 1380, 1340],
        vec![1070, 1200, 1330],
        vec![1090, 1240],
        vec![1500],
    ])
    .unwrap());
    assert_eq!(policy(&config(&with(&["--spec-shape-policy", "mixed", "--spec-shape-period-ratios", rows]))), Some((ShapePolicy::Mixed, want)));
    let env = env_map(&[
        ("IGNIS_SPEC_BACKEND", "dflash2"),
        ("IGNIS_SPEC_DRAFT_TOKENS", "15"),
        ("IGNIS_SPEC_SHAPE_PERIOD_RATIOS", "1.1/1.15;1.25/1.12;1.3;1.4/1.13;1.22;1.38;1.34/1.07;1.2;1.33/1.09;1.24/1.5"),
    ]);
    assert_eq!(policy(&expect_config(resolve(&[], env).expect("resolve"))), Some((ShapePolicy::Aggregate, want)));
    // In a file, as the effective configuration writes it, and read back.
    let named = config(&with(&["--spec-shape-policy", "mixed", "--spec-shape-period-ratios", rows]));
    let document = file::effective_document(&named);
    assert_eq!(
        document["spec"][field::scope(ModelFamily::Qwen38_27b)]["shape_period_ratios"],
        serde_json::json!([[1.1], [1.15, 1.25], [1.12, 1.3, 1.4], [1.13, 1.22, 1.38, 1.34], [1.07, 1.2, 1.33], [1.09, 1.24], [1.5]]),
        "{document}"
    );
    for (name, format) in [("c.yaml", Format::Yaml), ("c.json", Format::Json)] {
        let files = MemFiles::with(&[(name, &format.write(&document))]);
        let read = with_files(&["--config", name], no_env, &files).unwrap_or_else(|e| panic!("{name}: {e}"));
        let read = read.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(policy(&read), Some((ShapePolicy::Mixed, want)), "{name}");
    }
    // The four-value form: the uniform entries, the mixed ones the loaded body's, by flag and in a file.
    want = PeriodTableSetting::Uniform([1100, 1200, 1300, 1400]);
    assert_eq!(policy(&config(&with(&["--spec-shape-period-ratios", "1.1,1.2,1.3,1.4"]))), Some((ShapePolicy::Aggregate, want)));
    let files = MemFiles::with(&[("c.yaml", "spec:\n  qwen38:\n    backend: dflash2\n    draft_tokens: 15\n    shape_period_ratios: [1.1, 1.2, 1.3, 1.4]\n")]);
    let read = with_files(&["--config", "c.yaml"], no_env, &files).expect("the four-value form in a file");
    let read = read.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(policy(&read), Some((ShapePolicy::Mixed, want)), "the 27B's, under the `rtx5090` profile");
    // Refusals.
    for raw in [
        "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,1.24",
        "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,1.24/1.5/1.5",
        "1.1/1.15/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,1.24/1.5",
        "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34,1.4/1.07,1.2,1.33/1.09,1.24/1.5",
        "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,0.9/1.5",
        "1.1/1.15,1.25/1.12,1.3,1.4/1.13,1.22,1.38,1.34/1.07,1.2,2.5/1.09,1.24/1.5",
        "1.1/1.15,1.25/1.12,fast,1.4/1.13,1.22,1.38,1.34/1.07,1.2,1.33/1.09,1.24/1.5",
    ] {
        let err = refused(&with(&["--spec-shape-period-ratios", raw]));
        assert!(err.contains("--spec-shape-period-ratios") && err.contains(raw), "{raw}: {err}");
    }
}

/// GitHub #722 (spec #711): the `rtx5090` profile's `mixed` is a default, not
/// a value the operator named, so a start under it that names another drafter
/// or window starts as it did before: the 27B's MTP head and `--spec-backend
/// off` refuse nothing, a window of 7 runs `aggregate` (no round shape reads
/// the policy), and `--spec-shape-policy aggregate` takes the uniform rounds
/// back at 15 drafts.
#[test]
fn under_the_rtx5090_profile_a_start_naming_another_drafter_or_window_starts_as_before() {
    use ignis_core::ShapePolicy;
    let under = |more: &[&'static str]| -> Result<Config, ConfigError> {
        let mut all = vec!["--profile", "rtx5090"];
        all.extend_from_slice(more);
        config(&all).for_family(ModelFamily::Qwen38_27b)
    };
    let runs = |config: &Config| config.speculation.map(|s| (s.backend(), s.draft_tokens(), s.shape_policy_runs()));
    let given = under(&[]).expect("the profile alone");
    assert_eq!(runs(&given), Some((SpeculativeBackend::Dflash2, 15, ShapePolicy::Mixed)));
    let mtp = under(&["--spec-backend", "mtp", "--qwen38-vision-enabled", "false"]).expect("the 27B's MTP head");
    assert_eq!(runs(&mtp), Some((SpeculativeBackend::Mtp, QWEN38_MTP_DEFAULT_DRAFT_TOKENS, ShapePolicy::Aggregate)));
    assert!(under(&["--spec-backend", "off"]).expect("speculation off").speculation.is_none());
    let seven = under(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]).expect("a window of 7");
    assert_eq!(runs(&seven), Some((SpeculativeBackend::Dflash2, 7, ShapePolicy::Aggregate)));
    assert!(!seven.speculation.unwrap().has_extended_shape());
    let uniform = under(&["--spec-backend", "dflash2", "--spec-draft-tokens", "15", "--spec-shape-policy", "aggregate"]).expect("named");
    assert_eq!(runs(&uniform), Some((SpeculativeBackend::Dflash2, 15, ShapePolicy::Aggregate)));
}

/// GitHub #720 (spec #711): the cost table's default is `auto`, the loaded
/// artifact's own table, and the effective configuration writes it so; a file
/// an earlier build's `config generate` wrote, the four-value form at its
/// default, names no table either: the 27B's MTP head and `--spec-backend
/// off` start from it, as from no file.
#[test]
fn the_cost_tables_default_is_auto_and_an_earlier_files_four_default_ratios_name_none() {
    let earlier = "spec:\n  qwen38:\n    shape_period_ratios: [1.128, 1.29, 1.363, 1.344]\n";
    let files = MemFiles::with(&[("c.yaml", earlier)]);
    for backend in ["mtp", "off"] {
        let read = with_files(&["--qwen38-vision-enabled", "false", "--config", "c.yaml", "--spec-backend", backend], no_env, &files)
            .and_then(|config| config.for_family(ModelFamily::Qwen38_27b));
        assert!(read.is_ok(), "`--spec-backend {backend}` beside an earlier file: {:?}", read.err());
    }
    let document = file::effective_document(&config(&["--profile", "none"]));
    let section = &document["spec"][field::scope(ModelFamily::Qwen38_27b)];
    assert_eq!(section["shape_period_ratios"], serde_json::json!("auto"), "{document}");
    let files = MemFiles::with(&[("c.yaml", &Format::Yaml.write(&document))]);
    let read = with_files(&["--config", "c.yaml", "--spec-backend", "mtp", "--qwen38-vision-enabled", "false"], no_env, &files)
        .and_then(|config| config.for_family(ModelFamily::Qwen38_27b));
    assert!(read.is_ok(), "the 27B's MTP head beside a generated file: {:?}", read.err());
}

// ── the 27B's MTP head (spec #618, GitHub #623) ──────────────────────────

/// The 27B fitted from `flags`, its own vision off unless they say otherwise
/// (every built-in profile turns it on, and the head does not draft beside it
/// yet).
fn the_27b_mtp(flags: &[&str]) -> Result<Config, ConfigError> {
    let mut all = vec!["--qwen38-vision-enabled", "false"];
    all.extend_from_slice(flags);
    config(&all).for_family(ModelFamily::Qwen38_27b)
}

fn mtp(window: u32) -> Speculation {
    Speculation::new(SpeculativeBackend::Mtp, window).unwrap().with_draft_rule(DraftRule::Fixed, DrafterSampling::default())
}

/// GitHub #976: Qwen4-35B-A3B's MTP head, whose lanes that sample draw their drafts by default.
fn drawn_mtp(window: u32) -> Speculation {
    mtp(window).with_draft_rule(DraftRule::Sampled, DrafterSampling::default())
}

/// AC 1, 2: the 27B takes `mtp` at a window of 0 to 7, 7 when none is named
/// (the default #628 measured on the 16 GB artifact), the fixed draft its one rule; a
/// window of 0 is the load `off` makes, the same engine shape to the field,
/// so the same scope, plan and pool. Before an artifact names its model the
/// window is still Flash-Next's default (`spec_mtp_spec_off_and_draft_rows_parse`).
#[test]
fn the_27b_takes_mtp_at_a_window_of_0_to_7_and_7_unnamed() {
    use crate::runtime::EngineShape;
    let default = the_27b_mtp(&["--spec-backend", "mtp"]).unwrap();
    assert_eq!(QWEN38_MTP_DEFAULT_DRAFT_TOKENS, 7);
    assert_eq!(default.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    assert!(!default.speculation_off);
    for window in 1..=7u32 {
        let named = the_27b_mtp(&["--spec-backend", "mtp", "--spec-draft-tokens", &window.to_string()]).unwrap();
        assert_eq!(named.speculation, Some(mtp(window)), "window {window}");
    }
    let zero = the_27b_mtp(&["--spec-backend", "mtp", "--spec-draft-tokens", "0"]).unwrap();
    let off = the_27b_mtp(&["--spec-backend", "off"]).unwrap();
    assert!(zero.speculation.is_none() && zero.speculation_off, "a window of 0 loads no speculation");
    assert_eq!(EngineShape::from(&zero), EngineShape::from(&off), "the window of 0 is the load off makes");
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "mtp"), ("IGNIS_SPEC_DRAFT_TOKENS", "0"), ("IGNIS_QWEN38_VISION_ENABLED", "false")]);
    let by_env = expect_config(resolve(&[], env).expect("resolve")).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(EngineShape::from(&by_env), EngineShape::from(&off), "by env var too");
    // GitHub #687: the field takes 0..=15 for DFlash2; the head still refuses
    // 8, by its own bound (`the_widest_draft_window_is_each_backends_own`).
    let err = refused(&["--spec-backend", "mtp", "--spec-draft-tokens", "8"]);
    assert!(err.contains("--spec-draft-tokens") && err.contains("..=7") && !err.contains("..=15"), "{err}");
}

/// AC 1: the window a profile gives beside its own DFlash2 (every built-in
/// profile's 7) is that drafter's: `mtp` named over it takes the head's own
/// default. A profile that chose `mtp` keeps its window, and a named window
/// is the operator's whatever the profile says.
#[test]
fn a_profiles_dflash2_window_is_not_the_27bs_mtp_window() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "profiles:\n  drafts:\n    spec:\n      qwen38: { backend: dflash2, draft_tokens: 5 }\n  heads:\n    spec:\n      qwen38: { backend: mtp, draft_tokens: 5 }\n",
    )]);
    let under = |flags: &[&str]| {
        let mut all = vec!["--config", "c.yaml", "--qwen38-vision-enabled", "false"];
        all.extend_from_slice(flags);
        with_files(&all, no_env, &files).unwrap().for_family(ModelFamily::Qwen38_27b).unwrap().speculation
    };
    let dflash2 = |window| {
        Speculation::new(SpeculativeBackend::Dflash2, window).unwrap().with_draft_rule(DraftRule::Sampled, DrafterSampling::default())
    };
    assert_eq!(under(&["--profile", "drafts"]), Some(dflash2(5)), "the profile's own drafter at its window");
    assert_eq!(under(&["--profile", "drafts", "--spec-backend", "mtp"]), Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    assert_eq!(under(&["--profile", "drafts", "--spec-backend", "mtp", "--spec-draft-tokens", "3"]), Some(mtp(3)));
    assert_eq!(under(&["--profile", "heads"]), Some(mtp(5)), "a profile that chose the head keeps its window");
    assert_eq!(under(&["--profile", "rtx5090", "--spec-backend", "mtp"]), Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
}

/// GitHub #627: the sm_86 gate's MTP smoke (docs/agents/testing.md, "The sm_86
/// gate"; the contributors' releases page) starts `--profile auto --spec-backend
/// mtp` on a 24 GB card, where `auto` is `rtx-24gb`: the 27B's MTP load at the
/// head's default window, whatever the profile's own DFlash2 says, and (GitHub
/// #624) with the profile's vision on beside it.
#[test]
fn the_sm86_gates_mtp_smoke_is_an_mtp_load_under_the_24gb_profile() {
    let smoke = config(&["--profile", "rtx-24gb", "--spec-backend", "mtp"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(smoke.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    assert!(smoke.vision.is_some(), "the profile's vision on beside the head");
    let default = config(&["--profile", "rtx-24gb"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(default.speculation.map(|s| s.backend()), Some(SpeculativeBackend::Dflash2), "the gate's first start is DFlash2's");
}

/// AC 1: Flash-Next's head drafts 1 to 7 tokens: a window of 0 named for it
/// is refused by name, at start and on a switch alike (a bound, not a drop),
/// pointing at the 27B's own flag; DFlash2 refuses 0 on every model.
#[test]
fn a_window_of_0_is_the_27bs_mtp_alone() {
    let both = config(&["--spec-backend", "mtp", "--spec-draft-tokens", "0", "--qwen38-vision-enabled", "false"]);
    let err = both.for_family(ModelFamily::FlashNext).expect_err("Flash-Next's head drafts 1..=7").0;
    assert!(err.contains("--spec-draft-tokens 0") && err.contains("Qwen3.8-Flash-Next"), "{err}");
    assert!(err.contains("--qwen38-spec-draft-tokens 0"), "{err}");
    assert!(fit_to_family(&both, ModelFamily::FlashNext).is_err(), "a switch refuses it too");
    assert!(both.for_family(ModelFamily::Qwen38_27b).unwrap().speculation_off);
    let own = config(&["--spec-backend", "mtp", "--qwen38-spec-draft-tokens", "0", "--qwen38-vision-enabled", "false"]);
    let flash_next = Speculation::new(SpeculativeBackend::Mtp, FLASH_NEXT_DEFAULT_DRAFT_TOKENS).unwrap();
    assert_eq!(own.for_family(ModelFamily::FlashNext).unwrap().speculation, Some(flash_next));
    assert!(own.for_family(ModelFamily::Qwen38_27b).unwrap().speculation_off);
    let err = refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "0"]);
    assert!(err.contains("--spec-draft-tokens 0") && err.contains("1..=15") && err.contains("dflash2"), "{err}");
}

/// The two refusals of a window of 0, held whole: DFlash2's, on every model,
/// and Flash-Next's head's, which points at the 27B's own flag.
#[test]
fn the_refusals_of_a_window_of_0_read_as_one_sentence() {
    assert_eq!(
        refused(&["--spec-backend", "dflash2", "--spec-draft-tokens", "0"]),
        "`--spec-draft-tokens 0`: `--spec-backend dflash2` drafts 1..=15 tokens a round (a window of 0 is the 27B's MTP \
         head's, which then loads no speculation)"
    );
    let both = config(&["--spec-backend", "mtp", "--spec-draft-tokens", "0", "--qwen38-vision-enabled", "false"]);
    assert_eq!(
        both.for_family(ModelFamily::FlashNext).expect_err("Flash-Next's head drafts 1..=7").0,
        "`--spec-draft-tokens 0`: Qwen3.8-Flash-Next's MTP head drafts 1..=7 tokens a round; a window of 0 is the 27B's \
         MTP load with no speculation (`--qwen38-spec-draft-tokens 0` names it for the 27B alone)"
    );
}

/// AC 3, GitHub #729: on the 27B's MTP load each of DFlash2's own settings is
/// ignored wherever it was named -- by flag, env var or file, at any value --
/// and the head drafts the fixed draft through its one head
/// (`an_mtp_head_ignores_dflash2s_own_settings`).
#[test]
fn the_27bs_mtp_load_ignores_dflash2s_own_settings_by_flag_env_or_file() {
    let head = Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "mtp"), ("IGNIS_SPEC_DRAFTER_TOP_P", "0.95"), ("IGNIS_QWEN38_VISION_ENABLED", "false")]);
    let by_env = expect_config(resolve(&[], env).expect("resolve")).for_family(ModelFamily::Qwen38_27b).expect("by env");
    assert_eq!(by_env.speculation, head, "by env");

    let fixed = the_27b_mtp(&["--spec-backend", "mtp", "--spec-draft-rule", "fixed", "--spec-draft-head", "full"]).unwrap();
    assert_eq!(fixed.speculation, head, "the head's own rule and head, named");
    // Under rtx-16gb, whose `draft_head: auto` resolves to the full head.
    let auto = the_27b_mtp(&["--profile", "rtx-16gb", "--spec-backend", "mtp"]).unwrap();
    assert_eq!(auto.speculation, head);
    for (key, value) in [("draft_rule", "sampled"), ("drafter_top_p", "0.95"), ("drafter_top_p", "0.9"), ("draft_rule", "fixed"), ("shape_policy", "mixed")] {
        let files = MemFiles::with(&[("c.yaml", &format!("spec:\n  backend: mtp\n  qwen38:\n    {key}: {value}\n"))]);
        let read = with_files(&["--config", "c.yaml", "--qwen38-vision-enabled", "false"], no_env, &files).unwrap();
        let read = read.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("a file's {key}: {value}: {e}"));
        assert_eq!(read.speculation, head, "a file's {key}: {value}");
    }
}

/// GitHub #624: the 27B's MTP head drafts beside images, so its load keeps
/// vision on wherever vision came from -- a built-in profile (all of them turn
/// it on for the 27B), the operator, a switch's carry -- under either
/// residency, and binds the head beside the tower. A window of 0 binds no head
/// and keeps vision too.
#[test]
fn the_27bs_mtp_load_keeps_vision_on_from_a_profile_the_operator_or_a_switch() {
    let profile = config(&["--spec-backend", "mtp"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert!(profile.vision.is_some(), "the profile's vision");
    assert_eq!(profile.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    let named = config(&["--profile", "none", "--spec-backend", "mtp", "--vision-enabled"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert!(named.vision.is_some() && named.speculation == Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)), "named");
    for residency in ["host", "device"] {
        let on = config(&["--spec-backend", "mtp", "--vision-residency", residency]).for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!(on.vision.map(|v| v.residency().as_str()), Some(residency));
        assert!(on.speculation.is_some(), "{residency}");
    }
    let zero = config(&["--spec-backend", "mtp", "--spec-draft-tokens", "0"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert!(zero.vision.is_some() && zero.speculation.is_none(), "no head, vision kept");
    let started = config(&["--spec-backend", "mtp"]).for_family(ModelFamily::FlashNext).unwrap();
    let (switched, dropped) = fit_to_family(&started, ModelFamily::Qwen38_27b).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    assert!(switched.vision.is_some() && switched.speculation == Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)), "a switch keeps both");
    let carried = switch_target(&started, true, std::path::Path::new("27b.ninfer"), "qwen3.8-27b", ModelFamily::Qwen38_27b).unwrap();
    let (carried, _) = fit_to_family(&carried, ModelFamily::Qwen38_27b).unwrap();
    assert!(carried.vision.is_some() && carried.speculation.is_some(), "a carried vision");
}

/// AC 4: a switch to the 27B keeps an MTP setting named for both models
/// instead of dropping it, at the 27B's own default window when none is
/// named; Flash-Next keeps its own.
#[test]
fn a_switch_to_the_27b_keeps_the_mtp_head() {
    let flash = config(&["--spec-backend", "mtp", "--qwen38-vision-enabled", "false"]).for_family(ModelFamily::FlashNext).unwrap();
    assert_eq!(flash.speculation.map(|s| s.draft_tokens()), Some(FLASH_NEXT_DEFAULT_DRAFT_TOKENS));
    let (on_27b, dropped) = fit_to_family(&flash, ModelFamily::Qwen38_27b).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    assert_eq!(on_27b.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    let (back, dropped) = fit_to_family(&on_27b, ModelFamily::FlashNext).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    assert_eq!(back.speculation.map(|s| s.draft_tokens()), Some(FLASH_NEXT_DEFAULT_DRAFT_TOKENS));
    let named = config(&["--spec-backend", "mtp", "--spec-draft-tokens", "3", "--qwen38-vision-enabled", "false"]);
    let (on_27b, _) = fit_to_family(&named.for_family(ModelFamily::FlashNext).unwrap(), ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(on_27b.speculation, Some(mtp(3)));
}

/// AC 3 on a live change: a running 27B patched to its MTP head keeps the
/// profile's vision (GitHub #624), at the head's default window; the same
/// patch turning the 27B's vision off is taken too.
#[test]
fn a_live_change_to_the_27bs_mtp_head_keeps_vision_on_or_takes_it_off() {
    let running = config(&[]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert!(running.vision.is_some(), "the profile turns the 27B's vision on");
    let next = running.with_patch(&patch_of(&[("spec", "backend", "mtp")])).unwrap();
    assert_eq!(next.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    assert!(next.vision.is_some(), "vision stays on beside the head");
    let mut patch = patch_of(&[("spec", "backend", "mtp")]);
    let enabled = schema::field("vision", "enabled").unwrap();
    let spelling = enabled.scoped_file_key(ModelFamily::Qwen38_27b);
    patch.set(enabled, Some(ModelFamily::Qwen38_27b), source::Candidate { raw: "false".into(), spelling }).unwrap();
    let next = running.with_patch(&patch).unwrap();
    assert_eq!(next.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)));
    assert!(next.vision.is_none());
}

/// AC 6: the effective configuration document of a 27B MTP load reads back
/// to the same speculation, in both formats, at a named window, at 0 and
/// with none; and the backend's scope, the field every model takes, names
/// the MTP head of both.
#[test]
fn the_27bs_mtp_setting_round_trips_and_its_scope_names_both_models() {
    for flags in [&["--spec-backend", "mtp"][..], &["--spec-backend", "mtp", "--spec-draft-tokens", "4"], &["--spec-backend", "mtp", "--spec-draft-tokens", "0"]] {
        let started = the_27b_mtp(flags).unwrap();
        let document = file::effective_document(&started);
        for (name, format) in [("c.yaml", Format::Yaml), ("c.json", Format::Json)] {
            let files = MemFiles::with(&[(name, &format.write(&document))]);
            let read = with_files(&["--config", name], no_env, &files).unwrap_or_else(|e| panic!("{name}: {e}"));
            let read = read.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{flags:?} {name}: {e}\n{document}"));
            assert_eq!((read.speculation, read.speculation_off), (started.speculation, started.speculation_off), "{flags:?} {name}");
        }
    }
    // Under a profile whose DFlash2 window is not the head's default, the
    // document writes the window that runs, not the profile's. GitHub #722:
    // and a profile whose DFlash2 runs `mixed` (the `rtx5090` profile's) gives
    // the head no shape policy, so the load and its document carry the
    // default, at the head's window and at 0.
    let profiles = "profiles:
  drafts:
    spec:
      qwen38: { backend: dflash2, draft_tokens: 15, shape_policy: mixed }
";
    let files = MemFiles::with(&[("p.yaml", profiles)]);
    for (window, runs) in [(&[][..], Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS))), (&["--spec-draft-tokens", "0"], None)] {
        let mut flags = vec!["--config", "p.yaml", "--profile", "drafts", "--qwen38-vision-enabled", "false", "--spec-backend", "mtp"];
        flags.extend_from_slice(window);
        let started = with_files(&flags, no_env, &files).unwrap().for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!(started.speculation, runs, "{window:?}");
        let document = file::effective_document(&started);
        let files = MemFiles::with(&[("c.yaml", &Format::Yaml.write(&document))]);
        let read = with_files(&["--config", "c.yaml"], no_env, &files).and_then(|read| read.for_family(ModelFamily::Qwen38_27b));
        let read = read.unwrap_or_else(|e| panic!("{window:?}: {e}\n{document}"));
        assert_eq!((read.speculation, read.speculation_off), (started.speculation, started.speculation_off), "{window:?} {document}");
    }
    let backend = schema::field("spec", "backend").unwrap();
    assert!(!backend.applies.refused_by(ModelFamily::Qwen38_27b) && !backend.applies.refused_by(ModelFamily::FlashNext));
    let text = backend.description_line();
    assert!(text.contains("`mtp`") && text.contains("27B") && text.contains("Flash-Next"), "{text}");
    let window = schema::field("spec", "draft_tokens").unwrap().description_line();
    assert!(window.contains("0..=7") && window.contains("default 7") && window.contains("default 2"), "{window}");
    // GitHub #687: and DFlash2's own range, since `help --fields`, `GET
    // /v1/config/fields` and the guide's reference print it.
    assert!(window.contains("1..=15"), "DFlash2's range: {window}");
}

#[test]
fn the_speculation_env_vars_apply_and_the_flags_win_over_them() {
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "3")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).speculation.map(|s| s.draft_tokens()), Some(3));
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "3")]);
    let flag = expect_config(resolve(&args(&["--spec-draft-tokens", "7"]), env).expect("resolve"));
    assert_eq!(flag.speculation.map(|s| s.draft_tokens()), Some(7), "flag must win over env");
}

#[test]
fn help_lists_the_speculation_flags() {
    let text = help();
    assert!(text.contains("--spec-backend") && text.contains("--spec-draft-tokens"), "{text}");
}

// ── a draft setting where its speculation does not run (GitHub #729) ─────

/// GitHub #729: a draft setting counts only where the speculation that reads
/// it runs. Under `--spec-backend off`, for every model or for one, it is
/// ignored, whoever names it (a flag, an env var, a profile): the load is the
/// one `off` alone makes, on either model.
#[test]
fn spec_off_ignores_the_draft_settings_named_beside_it() {
    let on_both = |config: &Config| {
        [ModelFamily::Qwen38_27b, ModelFamily::FlashNext].map(|family| {
            let fitted = config.for_family(family).unwrap_or_else(|e| panic!("{family:?}: {e}"));
            (fitted.speculation, fitted.speculation_off)
        })
    };
    let off = on_both(&config(&["--spec-backend", "off"]));
    assert_eq!(off, [(None, true); 2]);
    for flags in [
        &["--spec-backend", "off", "--spec-draft-tokens", "7"][..],
        &["--spec-backend", "off", "--spec-draft-head", "shortlist"],
        &["--profile", "rtx5090", "--spec-backend", "off", "--spec-draft-tokens", "7"],
    ] {
        assert_eq!(on_both(&config(flags)), off, "{flags:?}");
    }
    // DFlash2's own, which the 27B alone takes.
    let rule = config(&["--spec-backend", "off", "--spec-draft-rule", "fixed", "--spec-shape-policy", "mixed", "--spec-drafter-top-p", "0.5"]);
    let on_27b = rule.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!((on_27b.speculation, on_27b.speculation_off), (None, true), "DFlash2's own settings");
    let env = env_map(&[("IGNIS_SPEC_BACKEND", "off"), ("IGNIS_SPEC_DRAFT_TOKENS", "3")]);
    assert_eq!(on_both(&expect_config(resolve(&[], env).expect("resolve"))), off, "by env var");
    let scoped = config(&["--profile", "rtx5090", "--qwen38-spec-backend", "off", "--qwen38-spec-draft-tokens", "7"]);
    let on_27b = scoped.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!((on_27b.speculation, on_27b.speculation_off), (None, true), "`off` for the 27B alone");
}

/// GitHub #729: no backend reads as `off`, so a draft setting named without
/// one is ignored where no backend runs: in the resolution made before the
/// artifact names its model, and on a model no profile gives one. The 27B
/// under a profile that gives it DFlash2 takes the setting there.
#[test]
fn a_draft_setting_named_with_no_backend_is_taken_where_a_backend_runs_and_ignored_elsewhere() {
    use ignis_core::ShapePolicy;
    let on_27b = |flags: &[&str]| config(flags).for_family(ModelFamily::Qwen38_27b).unwrap().speculation.expect("the profile's DFlash2");
    let mixed = on_27b(&["--profile", "rtx5090", "--spec-shape-policy", "mixed"]);
    assert_eq!((mixed.backend(), mixed.draft_tokens(), mixed.shape_policy()), (SpeculativeBackend::Dflash2, 15, ShapePolicy::Mixed));
    let ten = on_27b(&["--profile", "rtx5090", "--spec-draft-tokens", "10"]);
    assert_eq!((ten.backend(), ten.draft_tokens()), (SpeculativeBackend::Dflash2, 10));
    let fixed = on_27b(&["--profile", "rtxpro6000", "--spec-draft-rule", "fixed"]);
    assert_eq!((fixed.backend(), fixed.draft_tokens(), fixed.draft_rule()), (SpeculativeBackend::Dflash2, 7, DraftRule::Fixed));
    for flags in [&["--profile", "none", "--spec-draft-tokens", "7"][..], &["--profile", "none", "--spec-draft-head", "shortlist"]] {
        let unscoped = config(flags);
        assert_eq!((unscoped.speculation, unscoped.speculation_off), (None, false), "{flags:?}");
        let fitted = unscoped.for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!((fitted.speculation, fitted.speculation_off), (None, false), "{flags:?} on the 27B");
    }
}

/// A window named for every model, past what the head a profile gives one model
/// can draft, is another model's: the start resolves, a switch to that model
/// drops it, and a start for that model refuses it by name.
#[test]
fn a_window_for_the_27b_leaves_a_profiles_mtp_head_its_own() {
    for (profile, family, section, own) in [("rtx5090", ModelFamily::Qwen4_35bA3b, "qwen435ba3b", 7), ("rtxpro6000", ModelFamily::FlashNext, "qwen38flashnext", 3)] {
        let started = config(&["--profile", profile, "--spec-draft-tokens", "10"]);
        assert_eq!(started.for_family(ModelFamily::Qwen38_27b).unwrap().speculation.unwrap().draft_tokens(), 10, "{profile}");
        let (switched, dropped) = fit_to_family(&started, family).unwrap_or_else(|e| panic!("{profile}: {e}"));
        let head = if family == ModelFamily::Qwen4_35bA3b { drawn_mtp(own) } else { mtp(own) };
        assert_eq!(switched.speculation, Some(head), "{profile}: the profile's window");
        assert!(dropped.contains(&"--spec-draft-tokens".to_string()), "{profile}: {dropped:?}");
        let refused = started.for_family(family).expect_err("named for this load").0;
        assert!(refused.contains("--spec-draft-tokens 10") && refused.contains("1..=7"), "{refused}");
        let written = file::generated_document(&started);
        assert_eq!(written["spec"][section]["draft_tokens"], own, "{profile}: {}", written["spec"]);
        let running = config(&["--profile", profile]).for_family(family).unwrap();
        let refused = running.with_patch(&patch_of(&[("spec", "draft_tokens", "10")])).expect_err("a live change is refused as a start refuses it").0;
        assert!(refused.contains("10") && refused.contains("1..=7"), "{refused}");
    }
}

/// GitHub #729: an MTP head drafts with none of DFlash2's own settings, so
/// each of them named beside `mtp`, at any value, is ignored: the 27B's head
/// loads as `mtp` alone loads it, at its default window and at a named one,
/// and so does Flash-Next's beside the shortlist head. The head's own window
/// range still refuses (`the_27b_takes_mtp_at_a_window_of_0_to_7_and_7_unnamed`).
#[test]
fn an_mtp_head_ignores_dflash2s_own_settings() {
    let dflash2s = [
        "--spec-draft-head",
        "shortlist",
        "--spec-draft-rule",
        "sampled",
        "--spec-drafter-temperature-factor",
        "0.5",
        "--spec-drafter-top-p",
        "0.5",
        "--spec-shape-enter-accepted",
        "3",
        "--spec-shape-stay-accepted",
        "15",
        "--spec-shape-policy",
        "mixed",
        "--spec-shape-estimate-rounds",
        "4",
        "--spec-shape-period-ratios",
        "1.1,1.2,1.3,1.4",
    ];
    for (window, runs) in [(&[][..], mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)), (&["--spec-draft-tokens", "4"], mtp(4))] {
        let mut flags = vec!["--spec-backend", "mtp"];
        flags.extend_from_slice(window);
        assert_eq!(the_27b_mtp(&flags).unwrap().speculation, Some(runs), "{window:?} alone");
        flags.extend_from_slice(&dflash2s);
        let named = the_27b_mtp(&flags).unwrap_or_else(|e| panic!("{window:?}: {e}"));
        assert_eq!(named.speculation, Some(runs), "{window:?} beside DFlash2's settings");
    }
    let flash_next = |flags: &[&str]| config(flags).for_family(ModelFamily::FlashNext).unwrap_or_else(|e| panic!("{flags:?}: {e}")).speculation;
    let alone = flash_next(&["--spec-backend", "mtp"]);
    assert_eq!(alone.map(|s| s.backend()), Some(SpeculativeBackend::Mtp));
    assert_eq!(flash_next(&["--spec-backend", "mtp", "--spec-draft-head", "shortlist"]), alone, "Flash-Next's head");
}

/// GitHub #729: a draft setting that only the other model's drafter reads is
/// ignored where it is named, neither refused nor dropped: DFlash2's own (the
/// 27B's alone) on a Flash-Next load, at start, on a switch and in a live
/// patch, and on the image model's, which drafts with nothing; Flash-Next's
/// draft rows on the 27B's.
#[test]
fn a_draft_setting_only_the_other_models_drafter_reads_is_ignored_where_it_is_named() {
    let theirs = ["--spec-draft-rule", "fixed", "--spec-drafter-top-p", "0.5", "--spec-shape-policy", "mixed"];
    let on = |flags: &[&str], family| config(flags).for_family(family).unwrap_or_else(|e| panic!("{family:?} {flags:?}: {e}"));
    let profile = ["--profile", "rtxpro6000"];
    let alone = on(&profile, ModelFamily::FlashNext).speculation;
    assert_eq!(alone.map(|s| s.backend()), Some(SpeculativeBackend::Mtp), "the profile's MTP head");
    let named: Vec<&str> = profile.iter().chain(&theirs).copied().collect();
    assert_eq!(on(&named, ModelFamily::FlashNext).speculation, alone, "a Flash-Next start");
    let (switched, dropped) = fit_to_family(&on(&named, ModelFamily::Qwen38_27b), ModelFamily::FlashNext).unwrap();
    assert_eq!(switched.speculation, alone, "a switch to Flash-Next");
    assert!(!dropped.iter().any(|flag| theirs.contains(&flag.as_str())), "nothing of DFlash2's dropped: {dropped:?}");
    let mut patch = source::Layer::default();
    let spelling = "spec.draft_rule (patch)".to_owned();
    patch.set(schema::field("spec", "draft_rule").unwrap(), None, source::Candidate { raw: "fixed".into(), spelling }).unwrap();
    let patched = on(&profile, ModelFamily::FlashNext).with_patch(&patch).unwrap_or_else(|e| panic!("a patch on Flash-Next: {e}"));
    assert_eq!(patched.speculation, alone, "a patch on a running Flash-Next");
    on(&["--spec-draft-rule", "fixed"], ModelFamily::QwenImage21);
    let rtx5090 = on(&["--profile", "rtx5090"], ModelFamily::Qwen38_27b).speculation;
    assert_eq!(on(&["--profile", "rtx5090", "--spec-draft-rows", "16"], ModelFamily::Qwen38_27b).speculation, rtx5090, "draft rows on the 27B");
}

/// GitHub #729, AC 1: under every built-in profile, with speculation off for
/// both models or for one, no backend named, either head, and DFlash2 with
/// the profile's window and each window that holds two round shapes, the
/// effective document of each model's start, and the file `config generate`
/// writes of it, read back, in both formats, to the same load. Every start
/// starts but those refused by design, which have no document to read back:
/// Flash-Next's beside an unscoped `dflash2`, refused naming its drafter
/// (GitHub #733), and Qwen4-35B-A3B's beside one with no window, refused
/// naming the window its own drafter needs (GitHub #815).
#[test]
fn every_profiles_effective_document_reads_back_under_every_backend() {
    let windows: Vec<String> = (8..=15).map(|window| window.to_string()).collect();
    let mut backends: Vec<Vec<&str>> = vec![
        vec!["--spec-backend", "off"],
        vec!["--qwen38-spec-backend", "off"],
        vec!["--qwen38flashnext-spec-backend", "off"],
        vec![],
        vec!["--spec-backend", "mtp"],
        vec!["--spec-backend", "dflash2"],
    ];
    backends.extend(windows.iter().map(|window| vec!["--spec-backend", "dflash2", "--spec-draft-tokens", window.as_str()]));
    for name in profile::built_in().keys() {
        for backend in &backends {
            let mut flags = vec!["--profile", name.as_str()];
            flags.extend_from_slice(backend);
            for family in field::FAMILIES {
                let started = match config(&flags).for_family(family) {
                    Ok(started) => started,
                    // GitHub #815: its drafter takes no window but one named for it.
                    Err(e) if family == ModelFamily::Qwen4_35bA3b && backend == &["--spec-backend", "dflash2"] => {
                        assert!(e.0.contains("--spec-backend dflash2") && e.0.contains("--qwen435ba3b-spec-draft-tokens"), "{flags:?}: {e}");
                        continue;
                    }
                    Err(e) if family == ModelFamily::FlashNext && backend.contains(&"dflash2") => {
                        assert!(e.0.contains("--spec-backend dflash2") && e.0.contains("Qwen3.8-Flash-Next drafts with mtp"), "{flags:?}: {e}");
                        continue;
                    }
                    Err(e) => panic!("{flags:?} on {family:?}: {e}"),
                };
                for (file, format, document) in [
                    ("c.yaml", Format::Yaml, file::effective_document(&started)),
                    ("c.json", Format::Json, file::effective_document(&started)),
                    ("g.yaml", Format::Yaml, file::generated_document(&started)),
                ] {
                    let files = MemFiles::with(&[(file, &format.write(&document))]);
                    let read = with_files(&["--config", file, "--profile", name.as_str()], no_env, &files).and_then(|read| read.for_family(family));
                    let read = read.unwrap_or_else(|e| panic!("{flags:?} on {family:?}, {file}: {e}\n{document}"));
                    assert_eq!((read.speculation, read.speculation_off), (started.speculation, started.speculation_off), "{flags:?} on {family:?}, {file}");
                }
            }
        }
    }
}

// ── rope scaling as a load option (GitHub #227) ──────────────────────────

#[test]
fn rope_scaling_is_auto_by_default_and_none_at_the_default_context() {
    let config = config(&["--profile", "none"]);
    assert!(config.settings().model.rope_scaling.is_auto());
    assert_eq!(config.rope_scaling, RopeScaling::NONE);
    assert!(!config.rope_scaling.is_yarn());
}

#[test]
fn auto_follows_the_context_and_an_explicit_value_overrides_it() {
    for (context, factor) in [("524288", 2.0), ("786432", 3.0), ("1048576", 4.0), ("589824", 2.25)] {
        let auto = config(&["--profile", "none", "--model-max-context", context]);
        assert!(auto.settings().model.rope_scaling.is_auto() && auto.rope_scaling.is_yarn(), "{context}");
        assert_eq!(auto.rope_scaling.factor(), factor, "{context}");
    }
    let at_trained = config(&["--profile", "none", "--model-max-context", "262144"]);
    assert_eq!(at_trained.rope_scaling, RopeScaling::NONE);
    let explicit = config(&["--profile", "none", "--model-max-context", "1048576", "--model-rope-scaling", "yarn:2"]);
    assert!(!explicit.settings().model.rope_scaling.is_auto());
    assert_eq!(explicit.rope_scaling.factor(), 2.0);
    let none = config(&["--profile", "none", "--model-max-context", "1048576", "--model-rope-scaling", "none"]);
    assert_eq!(none.rope_scaling, RopeScaling::NONE);
    let spelled = config(&["--profile", "none", "--model-max-context", "1048576", "--model-rope-scaling", "auto"]);
    assert_eq!(spelled.rope_scaling.factor(), 4.0);
}

#[test]
fn the_rope_scaling_flag_and_env_carry_the_reference_grammar() {
    let yarn = config(&["--model-rope-scaling", "yarn:4,t=0.25"]);
    assert!(yarn.rope_scaling.is_yarn());
    assert_eq!(yarn.rope_scaling.factor(), 4.0);
    assert_eq!(yarn.rope_scaling.temperature(), 0.25);
    let env = env_map(&[("IGNIS_MODEL_ROPE_SCALING", "yarn:2")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).rope_scaling.factor(), 2.0);
    let env = env_map(&[("IGNIS_MODEL_ROPE_SCALING", "yarn:2")]);
    let none = expect_config(resolve(&args(&["--model-rope-scaling", "none"]), env).expect("resolve"));
    assert_eq!(none.rope_scaling, RopeScaling::NONE, "flag must win over env");
}

#[test]
fn rope_scaling_auto_is_settable_from_a_file_and_a_patch_moves_the_factor_with_the_context() {
    let files = MemFiles::with(&[("c.yaml", "model:
  rope_scaling: auto
  max_context: 786432
")]);
    let from_file = with_files(&["--profile", "none", "--config", "c.yaml"], no_env, &files).unwrap();
    assert!(from_file.settings().model.rope_scaling.is_auto());
    assert_eq!(from_file.rope_scaling.factor(), 3.0);

    // A context change under `auto` re-resolves; both fields are ReloadRequired.
    assert!(schema::field("model", "max_context").unwrap().reload_required);
    assert!(schema::field("model", "rope_scaling").unwrap().reload_required);
    let wider = from_file.with_patch(&patch_of(&[("model", "max_context", "1048576")])).unwrap();
    assert_eq!(wider.rope_scaling.factor(), 4.0);
    // An explicit factor stays put under a smaller context; `auto` takes over again.
    let pinned = from_file.with_patch(&patch_of(&[("model", "rope_scaling", "yarn:2"), ("model", "max_context", "65536")])).unwrap();
    assert!(!pinned.settings().model.rope_scaling.is_auto());
    assert_eq!(pinned.rope_scaling.factor(), 2.0);
    let back = pinned.with_patch(&patch_of(&[("model", "rope_scaling", "auto")])).unwrap();
    assert!(back.settings().model.rope_scaling.is_auto());
    assert_eq!(back.rope_scaling, RopeScaling::NONE, "65,536 is inside the trained position envelope");
}

#[test]
fn a_bad_rope_scaling_is_a_startup_error_naming_the_flag() {
    assert!(refused(&["--model-rope-scaling", "yarn:0.5"]).contains("--model-rope-scaling"));
    let shape = refused(&["--model-rope-scaling", "linear"]);
    assert!(shape.contains("--model-rope-scaling") && shape.contains("`auto`, `none` or `yarn:F"), "{shape}");
}

/// ADR 0057: past 64x the trained position envelope `auto` has no table, and
/// the start says so rather than run the linear one, for either model.
#[test]
fn auto_past_the_widest_yarn_factor_is_a_startup_error_naming_the_context() {
    let refusal = refused(&["--profile", "none", "--model-max-context", "16777217"]);
    assert!(refusal.contains("--model-max-context 16777217") && refusal.contains("at most 16777216 tokens"), "{refusal}");
    assert_eq!(config(&["--profile", "none", "--model-max-context", "16777216"]).rope_scaling.factor(), 64.0);
    let flash_next = refused(&["--profile", "none", "--qwen38flashnext-model-max-context", "16777217"]);
    assert!(flash_next.contains("--qwen38flashnext-model-max-context 16777217") && flash_next.contains("at most 16777216 tokens"), "{flash_next}");
}

/// ADR 0057, ADR 0059: Flash-Next runs the table its setting resolves to,
/// as the 27B does -- `auto` from its context, an explicit value as given,
/// its own or the group's -- and the shape the plan and the KV-disk identity
/// read carries that table.
#[test]
fn flash_next_runs_the_table_rope_scaling_resolves_to() {
    use crate::runtime::EngineShape;
    let base = ["--profile", "none", "--model-max-context", "1048576", "--model-kv-format", "hq-e8-2b"];
    for (extra, factor) in [(&[][..], 4.0), (&["--model-rope-scaling", "yarn:3"], 3.0), (&["--qwen38flashnext-model-rope-scaling", "yarn:2"], 2.0), (&["--model-rope-scaling", "none"], 0.0)] {
        let flags = [&base[..], extra].concat();
        let flash_next = config(&flags).for_family(ModelFamily::FlashNext).unwrap();
        assert_eq!(flash_next.rope_scaling.factor(), factor, "{extra:?}");
        assert_eq!(EngineShape::from(&flash_next).rope_scaling, flash_next.rope_scaling, "{extra:?}");
    }
    let qwen = |extra: &[&str]| config(&[&base[..], extra].concat()).for_family(ModelFamily::Qwen38_27b).unwrap().rope_scaling;
    assert_eq!(qwen(&[]).factor(), 4.0);
    assert_eq!(qwen(&["--model-rope-scaling", "yarn:2"]).factor(), 2.0);
}

/// ADR 0057, ADR 0059: a switch resolves `auto` for the family it switches
/// to, against that family's own context, and the shape it loads carries
/// that table -- the 27B at 917,504 runs 3.5, Flash-Next at 589,824 runs
/// 2.25, and back again. The `rtx5090` profile's two contexts are this case
/// too, the 27B's 1,048,576 at 4.
#[test]
fn a_switch_resolves_each_familys_rope_table_against_its_own_context() {
    use crate::runtime::EngineShape;
    let scoped = ["--profile", "none", "--qwen38-model-max-context", "917504", "--qwen38flashnext-model-max-context", "589824", "--model-kv-format", "hq-e8-2b"];
    for (started, context, factor) in [(config(&scoped), 917_504, 3.5), (config(&[]), 1_048_576, 4.0)] {
        let qwen = started.for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!((qwen.max_context, qwen.rope_scaling.factor()), (context, factor));
        let (flash_next, _) = fit_to_family(&qwen, ModelFamily::FlashNext).unwrap();
        assert_eq!((flash_next.max_context, flash_next.rope_scaling.factor()), (589_824, 2.25));
        assert_eq!(EngineShape::from(&flash_next).rope_scaling, flash_next.rope_scaling);
        let (back, _) = fit_to_family(&flash_next, ModelFamily::Qwen38_27b).unwrap();
        assert_eq!((back.max_context, back.rope_scaling.factor()), (context, factor));
        assert_eq!(EngineShape::from(&back).rope_scaling, back.rope_scaling);
    }
}

// ── the loaded model's family (spec flash-next/04, GitHub #302) ──────────

#[test]
fn flash_next_refuses_the_27bs_drafter_at_start_naming_itself() {
    let spec = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]);
    let err = served_model_for(&spec, ModelFamily::FlashNext).expect_err("the 27B's drafter").0;
    assert!(err.contains("--spec-backend dflash2") && err.contains("Qwen3.8-Flash-Next"), "{err}");
    assert!(err.contains("drafts with mtp"), "{err}");
    let mtp = config(&["--spec-backend", "mtp", "--spec-draft-rows", "6"]);
    assert!(served_model_for(&mtp, ModelFamily::FlashNext).is_ok(), "Flash-Next drafts with mtp");
    // `--spec-draft-rows` is Flash-Next's drafter's, so the 27B ignores it (GitHub #729).
    assert!(served_model_for(&mtp, ModelFamily::Qwen38_27b).is_ok(), "Flash-Next's row budget");
    // GitHub #623: the 27B drafts with its own MTP head too.
    let mtp_alone = config(&["--spec-backend", "mtp", "--qwen38-vision-enabled", "false"]);
    assert!(served_model_for(&mtp_alone, ModelFamily::Qwen38_27b).is_ok(), "the 27B drafts with mtp");
}

/// GitHub #557 (ADR 0087): Flash-Next takes images, with vision off unless
/// the operator turns it on. `--vision-enabled` (what `make VISION=1` passes)
/// turns it on for either model; a built-in profile turns it on for the 27B
/// alone, in its own family section, while the profile's residency is both
/// models': host on the RTX 5090's, device on the RTX PRO 6000's.
#[test]
fn vision_is_off_on_flash_next_unless_named_and_takes_the_profiles_residency() {
    use ignis_core::VisionResidency::{Device, Host};
    for (profile, residency) in [("rtx5090", Host), ("rtxpro6000", Device), ("rtx-16gb", Host), ("rtx-24gb", Host)] {
        let started = config(&["--profile", profile]);
        let the_27b = started.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{profile}: {}", e.0));
        assert_eq!(the_27b.vision.map(|v| v.residency()), Some(residency), "{profile} turns vision on for the 27B");
        let flash_next = started.for_family(ModelFamily::FlashNext).unwrap_or_else(|e| panic!("{profile}: {}", e.0));
        assert_eq!(flash_next.vision, None, "{profile} leaves vision off on Flash-Next");
        let named = config(&["--profile", profile, "--vision-enabled"]);
        let flash_next = named.for_family(ModelFamily::FlashNext).unwrap_or_else(|e| panic!("{profile}: {}", e.0));
        assert_eq!(flash_next.vision.map(|v| v.residency()), Some(residency), "{profile}: --vision-enabled on Flash-Next");
    }
    let media = config(&["--profile", "none", "--vision-enabled", "--media-cache-mib", "64", "--media-allow-private-network"]);
    let fitted = media.for_family(ModelFamily::FlashNext).expect("the media settings apply to Flash-Next");
    assert_eq!((fitted.media.cache_bytes, fitted.media.allow_private_network), (64 << 20, true));
    let scoped = config(&["--profile", "none", "--qwen38flashnext-vision-enabled"]);
    assert!(scoped.for_family(ModelFamily::FlashNext).unwrap().vision.is_some(), "Flash-Next's own spelling");
    assert!(scoped.for_family(ModelFamily::Qwen38_27b).unwrap().vision.is_none(), "not the 27B's");
}

/// GitHub #557: every vision and media field keeps a section per model, so a
/// config file written while they were the 27B's alone (`vision.qwen38.*`,
/// where a live patch wrote them) still starts, its values the 27B's, and
/// Flash-Next gets sections of its own.
#[test]
fn the_vision_and_media_fields_keep_a_section_per_model() {
    let files = MemFiles::with(&[(
        "c.yaml",
        "profile: none\nvision:\n  qwen38:\n    enabled: true\n    max_tokens: 16384\n    residency: device\n    embedding_pool_mib: 640\n  \
         qwen38flashnext:\n    enabled: true\n    max_tokens: 4096\nmedia:\n  qwen38:\n    cache_mib: 64\n    allow_private_network: true\n",
    )]);
    let started = with_files(&["--config", "c.yaml"], no_env, &files).expect("the file's family sections are keys");
    let the_27b = started.for_family(ModelFamily::Qwen38_27b).unwrap();
    let vision = the_27b.vision.expect("on for the 27B");
    assert_eq!((vision.max_tokens(), vision.residency(), vision.requested_pool_bytes()), (16384, VisionResidency::Device, 640 << 20));
    assert_eq!((the_27b.media.cache_bytes, the_27b.media.allow_private_network), (64 << 20, true));
    let flash_next = started.for_family(ModelFamily::FlashNext).unwrap();
    let vision = flash_next.vision.expect("on for Flash-Next");
    assert_eq!((vision.max_tokens(), vision.residency()), (4096, VisionResidency::Host), "its own envelope, the default residency");
    assert!(!flash_next.media.allow_private_network, "the 27B's media section is not Flash-Next's");
    // And flags of their own.
    let flagged = config(&["--profile", "none", "--qwen38flashnext-vision-enabled", "--qwen38flashnext-vision-max-tokens", "2048"]);
    assert_eq!(flagged.for_family(ModelFamily::FlashNext).unwrap().vision.map(|v| v.max_tokens()), Some(2048));
}

/// The image model (ADR 0050) decodes no tokens: any speculative backend is
/// refused at start, saying it has no drafter.
#[test]
fn the_image_model_refuses_speculation_saying_it_has_no_drafter() {
    let spec = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]);
    let err = served_model_for(&spec, ModelFamily::QwenImage21).expect_err("no drafter").0;
    assert!(err.contains("--spec-backend dflash2") && err.contains("Qwen-Image-2.1 has no drafter"), "{err}");
}

/// GitHub #228: the 27B's GQA envelope bounds `--model-max-context` per KV
/// format; Flash-Next's QSA is not bound by it.
#[test]
fn max_context_past_the_gqa_envelope_is_refused_for_the_27b_only() {
    let cfg = |ctx: &str, fmt: &str| config(&["--model-max-context", ctx, "--model-kv-format", fmt, "--vram-kv-pool-bytes", "64G"]);
    assert!(served_model_for(&cfg("524288", "bf16"), ModelFamily::Qwen38_27b).is_ok());
    let err = served_model_for(&cfg("524289", "bf16"), ModelFamily::Qwen38_27b).expect_err("past linear").0;
    assert!(err.contains("--model-max-context") && err.contains("524288") && err.contains("bf16"), "{err}");
    assert!(served_model_for(&cfg("1048576", "hq-e8-2b"), ModelFamily::Qwen38_27b).is_ok());
    let err = served_model_for(&cfg("1048577", "hq-e8-2b"), ModelFamily::Qwen38_27b).expect_err("past absolute").0;
    assert!(err.contains("1048576"), "{err}");
    assert!(served_model_for(&cfg("1048577", "hq-e8-2b"), ModelFamily::FlashNext).is_ok());
}

/// GitHub #306, #336: `--spec-decode-lanes` is both models', 1 to the
/// engine's 8, and scoped: each model reads its own section's value over the
/// general one, and with neither its own default -- the 27B 8, Flash-Next 3.
#[test]
fn decode_lanes_parse_bound_and_apply_to_both_models() {
    assert_eq!(config(&["--profile", "none"]).decode_lanes, None);
    let flag = config(&["--spec-decode-lanes", "1"]);
    assert_eq!(flag.decode_lanes, Some(1));
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_SPEC_DECODE_LANES", "8")])).expect("resolve"));
    assert_eq!(env.decode_lanes, Some(8));
    for raw in ["0", "9", "-1", "many"] {
        let err = refused(&["--spec-decode-lanes", raw]);
        assert!(err.contains("--spec-decode-lanes") && err.contains(raw), "{err}");
    }
    for family in [ModelFamily::FlashNext, ModelFamily::Qwen38_27b] {
        assert_eq!(flag.for_family(family).unwrap().decode_lanes, Some(1), "{family:?} takes the general value");
    }
    let scoped = config(&["--qwen38-spec-decode-lanes", "2", "--qwen38flashnext-spec-decode-lanes", "4"]);
    assert_eq!(scoped.for_family(ModelFamily::Qwen38_27b).unwrap().decode_lanes, Some(2));
    assert_eq!(scoped.for_family(ModelFamily::FlashNext).unwrap().decode_lanes, Some(4));
    let bare = config(&["--profile", "none"]);
    let shape = |family| crate::runtime::EngineShape::from(&bare.for_family(family).unwrap()).decode_lanes_for(family);
    assert_eq!(shape(ModelFamily::Qwen38_27b), 8, "the 27B's own default");
    assert_eq!(shape(ModelFamily::FlashNext), 3, "Flash-Next's own default");
}

/// GitHub #336: the 27B's default host retained slots are two per decode
/// lane of its load -- 16 at its default 8 -- and Flash-Next keeps its own
/// 8 whatever its lanes; a named count is the operator's.
#[test]
fn the_27bs_default_host_retained_slots_follow_its_lanes() {
    let host = |args: &[&str], family| config(args).for_family(family).unwrap().retained_host_slots;
    assert_eq!(host(&["--profile", "none"], ModelFamily::Qwen38_27b), DEFAULT_RETAINED_HOST_SLOTS);
    assert_eq!(host(&["--profile", "none", "--spec-decode-lanes", "2"], ModelFamily::Qwen38_27b), 4);
    assert_eq!(host(&["--qwen38-spec-decode-lanes", "1"], ModelFamily::Qwen38_27b), 2);
    assert_eq!(host(&["--spec-decode-lanes", "2", "--reuse-retained-host", "7"], ModelFamily::Qwen38_27b), 7);
    assert_eq!(host(&["--spec-decode-lanes", "2", "--reuse-prompt", "off"], ModelFamily::Qwen38_27b), 0);
    let flash = config(&["--spec-decode-lanes", "2"]).for_family(ModelFamily::FlashNext).unwrap();
    let shape = crate::runtime::EngineShape::from(&flash).for_family(ModelFamily::FlashNext);
    assert_eq!((shape.decode_lanes, shape.retained_host_slots), (2, 8));
    // ADR 0046: the config's 27B default and a load's own re-resolution are
    // one function's, at any lanes.
    for lanes in [None, Some("1"), Some("2"), Some("8")] {
        let mut args = vec!["--profile", "none"];
        args.extend(lanes.map(|lanes| ["--spec-decode-lanes", lanes]).into_iter().flatten());
        let fitted = config(&args).for_family(ModelFamily::Qwen38_27b).unwrap();
        let shape = crate::runtime::EngineShape::from(&fitted);
        let reloaded = crate::runtime::EngineShape { retained_host_slots: 0, ..shape }.for_family(ModelFamily::Qwen38_27b);
        assert_eq!(reloaded.retained_host_slots, fitted.retained_host_slots, "{lanes:?} lanes");
    }
}

/// `--ngram-hot-bytes` (GitHub #306): unnamed is `None`, the 1 GiB default
/// the load always had; a size or `auto`, from the flag or the environment,
/// the flag winning; anything else is refused, and so is any value on the
/// 27B, which has no n-gram table.
#[test]
fn ngram_hot_bytes_parse_and_refuse_the_27b() {
    use ignis_core::ngram_table::HotBudget;
    let default = config(&[]);
    assert_eq!(default.ngram_hot_bytes, None);
    for (raw, budget) in [("4G", HotBudget::Bytes(4 << 30)), ("auto", HotBudget::Auto), ("0", HotBudget::Bytes(0))] {
        assert_eq!(config(&["--ngram-hot-bytes", raw]).ngram_hot_bytes, Some(budget), "{raw}");
    }
    let env = env_map(&[("IGNIS_NGRAM_HOT_BYTES", "auto")]);
    assert_eq!(expect_config(resolve(&[], &env).expect("resolve")).ngram_hot_bytes, Some(HotBudget::Auto));
    let flag = expect_config(resolve(&args(&["--ngram-hot-bytes", "512M"]), &env).expect("resolve"));
    assert_eq!(flag.ngram_hot_bytes, Some(HotBudget::Bytes(512 << 20)), "the flag wins over the env");
    for raw in ["lots", "-1", "auto2"] {
        let err = refused(&["--ngram-hot-bytes", raw]);
        assert!(err.contains("--ngram-hot-bytes") && err.contains("auto") && err.contains(raw), "{err}");
    }
    assert!(resolve(&args(&["--ngram-hot-bytes"]), no_env).is_err());
    assert!(served_model_for(&flag, ModelFamily::FlashNext).is_ok());
    assert!(served_model_for(&default, ModelFamily::Qwen38_27b).is_ok());
    let err = served_model_for(&flag, ModelFamily::Qwen38_27b).expect_err("no n-gram table").0;
    assert!(err.contains("--ngram-hot-bytes 512M") && err.contains("Qwen3.8-27B"), "{err}");
}

#[test]
fn help_lists_the_ngram_hot_bytes_flag_with_its_default_and_auto() {
    let block = help_block("--ngram-hot-bytes");
    for needle in ["IGNIS_NGRAM_HOT_BYTES", "1 GiB", "auto", "whole"] {
        assert!(block.contains(needle), "{needle} missing: {block}");
    }
}

#[test]
fn the_27b_takes_every_start_option_it_took_before() {
    let config = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7", "--vision-enabled"]);
    assert_eq!(served_model_for(&config, ModelFamily::Qwen38_27b), Ok(DEFAULT_MODEL.to_owned()));
}

/// With no `--model-id`, a load is served under its own model's id: the
/// artifact's family decides, not the 27B's default.
#[test]
fn an_unnamed_served_id_is_the_loaded_models_own() {
    let plain = config(&[]);
    assert_eq!(served_model_for(&plain, ModelFamily::FlashNext), Ok("qwen3.8-flash-next".to_owned()));
    assert_eq!(served_model_for(&plain, ModelFamily::Qwen38_27b), Ok("qwen3.8-27b".to_owned()));
}

/// A served id that names the other model is refused at start, whether the
/// flag or the environment named it: the artifact decides the model, and a
/// client must never be told it talks to one while the other answers. Any
/// other id is the operator's to choose.
#[test]
fn a_served_id_naming_the_other_model_is_refused_at_start() {
    let named = |id: &'static str| config(&["--model-id", id]);
    let err = served_model_for(&named("qwen3.8-flash-next"), ModelFamily::Qwen38_27b).expect_err("27B artifact").0;
    assert!(err.contains("qwen3.8-flash-next") && err.contains("Qwen3.8-27B"), "{err}");
    let err = served_model_for(&named("qwen3.8-27b"), ModelFamily::FlashNext).expect_err("Flash-Next artifact").0;
    assert!(err.contains("qwen3.8-27b") && err.contains("Qwen3.8-Flash-Next"), "{err}");
    let from_env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_ID", "qwen3.8-flash-next")])).expect("resolve"));
    assert!(served_model_for(&from_env, ModelFamily::Qwen38_27b).is_err(), "the env form too");
    assert_eq!(served_model_for(&named("my-id"), ModelFamily::FlashNext), Ok("my-id".to_owned()));
    assert_eq!(served_model_for(&named("qwen3.8-27b"), ModelFamily::Qwen38_27b), Ok("qwen3.8-27b".to_owned()));
}

// ── family scope (spec config-v2/01 §Family scope) ───────────────────────

/// The problem ADR 0046 was written for: the 27B's production arena and
/// Flash-Next's own, both named on one command line, each applied to its
/// own model at start and across a switch.
#[test]
fn each_family_keeps_its_own_resource_shape() {
    let config = config(&[
        "--profile",
        "none",
        "--reuse-kv-host-pool-bytes",
        "8G",
        "--qwen38flashnext-reuse-kv-host-pool-bytes",
        "1G",
        "--qwen38-model-max-context",
        "131072",
    ]);
    assert_eq!(config.host_pool_bytes, 8 * GIB, "before a family is known, the general value");
    let qwen = config.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!((qwen.host_pool_bytes, qwen.max_context), (8 * GIB, 131_072));
    let flash = config.for_family(ModelFamily::FlashNext).unwrap();
    assert_eq!((flash.host_pool_bytes, flash.max_context), (GIB, DEFAULT_MAX_CONTEXT));
    let (switched, dropped) = fit_to_family(&qwen, ModelFamily::FlashNext).unwrap();
    assert_eq!(switched.host_pool_bytes, GIB, "a switch takes the target family's own");
    assert!(dropped.is_empty());
    let (back, _) = fit_to_family(&switched, ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(back.host_pool_bytes, 8 * GIB, "and back again");
    assert_eq!(back.basis.family(), Some(ModelFamily::Qwen38_27b));
}

/// A family-scoped value is checked when it is written, not at the first
/// load of its family.
#[test]
fn a_bad_family_scoped_value_is_refused_at_start() {
    let err = refused(&["--qwen38flashnext-model-max-context", "lots"]);
    assert!(err.contains("--qwen38flashnext-model-max-context") && err.contains("lots"), "{err}");
    let env = env_map(&[("IGNIS_QWEN38_MODEL_PREFILL_CHUNK", "1000")]);
    assert!(resolve(&[], env).expect_err("unaligned").0.contains("IGNIS_QWEN38_MODEL_PREFILL_CHUNK"));
    let err = refused(&["--qwen38flashnext-spec-backend", "dflash2"]);
    assert!(err.contains("--spec-draft-tokens"), "the family's own rules apply to its scoped values: {err}");
    // A field only one family has carries no scope to give it.
    assert!(refused(&["--qwen38-ngram-hot-bytes", "1G"]).contains("unrecognized"));
}

/// Spec config-v2/01 AC 8 (and model-switch/01): a switch drops the values
/// named for the other model instead of refusing them, says which, and
/// leaves the rest — a shared value past the target's bound is still refused.
/// GitHub #729: a draft setting of the other model's drafter is ignored, not
/// dropped (Flash-Next's draft rows on the 27B).
#[test]
fn a_switch_drops_the_values_only_the_other_model_takes_and_names_them() {
    let started = config(&["--vision-enabled", "--vision-max-tokens", "8192", "--spec-backend", "dflash2", "--spec-draft-tokens", "7"]);
    let (fitted, dropped) = fit_to_family(&started, ModelFamily::FlashNext).unwrap();
    assert_eq!(dropped, ["--spec-backend", "--spec-draft-tokens"]);
    assert!(fitted.speculation.is_none());
    // GitHub #557: vision is every text model's since Flash-Next takes images.
    assert_eq!(fitted.vision.map(|v| v.max_tokens()), Some(8192), "a switch keeps vision");
    assert_eq!(fitted.model, "qwen3.8-flash-next");

    let flash =
        config(&["--spec-decode-lanes", "1", "--ngram-hot-bytes", "4G", "--vram-allow-expert-cache-below-floor", "false", "--spec-draft-rows", "6"]);
    let (fitted, dropped) = fit_to_family(&flash, ModelFamily::Qwen38_27b).unwrap();
    // GitHub #729: the expert cache's floor is ignored on the 27B, not dropped:
    // its setting named off is the default's, on (GitHub #923), there.
    assert_eq!(dropped, ["--ngram-hot-bytes"]);
    assert!(fitted.ngram_hot_bytes.is_none() && fitted.allow_expert_cache_below_floor);
    // GitHub #336: the lanes are both models'; a general value is the 27B's too.
    assert_eq!(fitted.decode_lanes, Some(1));

    let (kept, dropped) = fit_to_family(&config(&["--vision-enabled"]), ModelFamily::Qwen38_27b).unwrap();
    assert!(kept.vision.is_some() && dropped.is_empty(), "nothing dropped for the model it was named for");

    let wide = config(&["--model-max-context", "600000", "--model-kv-format", "bf16"]);
    assert!(fit_to_family(&wide, ModelFamily::Qwen38_27b).is_err(), "a bound is not a drop");
    assert!(fit_to_family(&wide, ModelFamily::FlashNext).is_ok());
}

/// A patch wins over every start source, is validated as a start would be,
/// and keeps the family the config was fitted for.
#[test]
fn a_patch_wins_over_the_command_line_and_is_validated_whole() {
    let started = config(&["--server-request-timeout", "30", "--reuse-kv-host-pool-bytes", "8G"]).for_family(ModelFamily::FlashNext).unwrap();
    let mut patch = source::Layer::default();
    let timeout = schema::field("server", "request_timeout").unwrap();
    patch.set(timeout, None, source::Candidate { raw: "90".into(), spelling: "server.request_timeout".into() }).unwrap();
    let patched = started.with_patch(&patch).unwrap();
    assert_eq!(patched.request_timeout_secs, 90);
    assert_eq!(patched.host_pool_bytes, 8 * GIB, "the rest unchanged");
    assert_eq!(patched.basis.family(), Some(ModelFamily::FlashNext));
    assert_eq!(patched.model, "qwen3.8-flash-next");

    let rows = schema::field("spec", "draft_rows").unwrap();
    patch.set(rows, None, source::Candidate { raw: "99".into(), spelling: "spec.draft_rows".into() }).unwrap();
    let err = started.with_patch(&patch).unwrap_err().0;
    assert!(err.contains("spec.draft_rows") && err.contains("99"), "{err}");
}

/// Spec speech/08: a live patch of the diarizer's Sortformer fields is taken
/// by a server running any active model, as a start takes them, and stays at
/// its plain key: the patch is not homed into a family's section, so the
/// running configuration and the file written from it agree.
#[test]
fn a_patch_of_the_diarizers_fields_is_taken_by_every_active_model_at_its_plain_key() {
    let patch = patch_of(&[("diarizer", "weak_boost_rate", "2"), ("diarizer", "live_chunk_frames", "30")]);
    for meta in [schema::field("diarizer", "weak_boost_rate").unwrap(), schema::field("diarizer", "live_chunk_frames").unwrap()] {
        assert!(patch.homed(None).get(meta, None).is_some(), "{} stays at its group key", meta.file_key());
    }
    for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext, ModelFamily::QwenImage21] {
        let running = config(&["--profile", "none"]).for_family(family).unwrap();
        let patched = running.with_patch(&patch).unwrap_or_else(|e| panic!("{family:?}: {e}"));
        let diarizer = &patched.settings().diarizer;
        assert_eq!((diarizer.weak_boost_rate, diarizer.live_chunk_frames), (Some(2_000), 30), "{family:?}");
        assert_eq!(crate::Live::of(&patched).diarizer.weak_boost_rate, Some(2_000));
        let document = file::effective_document(&patched);
        assert_eq!((document["diarizer"]["weak_boost_rate"].clone(), document["diarizer"]["live_chunk_frames"].clone()), (serde_json::json!(2.0), serde_json::json!(30)), "{family:?}");
    }
}

/// One patch entry, as `PATCH /v1/config` would give it.
fn patch_of(entries: &[(&str, &str, &str)]) -> source::Layer {
    let mut patch = source::Layer::default();
    for (group, name, raw) in entries {
        let meta = schema::field(group, name).unwrap();
        patch.set(meta, None, source::Candidate { raw: raw.to_string(), spelling: meta.file_key() }).unwrap();
    }
    patch
}

/// A config a switch fitted (dropping what the new family cannot take) can
/// be patched: the start's own values keep the switch's drop semantics,
/// while the patch's entries are held to the active family as a start's
/// would be — the owner's path, the 27B started with its drafter and switched
/// to Flash-Next, then a timeout changed live.
#[test]
fn a_patch_on_a_switched_config_keeps_its_drops_and_judges_only_its_own_entries() {
    let started = config(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    let (switched, dropped) = fit_to_family(&started, ModelFamily::FlashNext).unwrap();
    assert_eq!(dropped, ["--spec-backend", "--spec-draft-tokens"]);
    let patched = switched.with_patch(&patch_of(&[("server", "request_timeout", "90")])).unwrap();
    assert_eq!(patched.request_timeout_secs, 90);
    assert!(patched.speculation.is_none());
    assert_eq!(patched.basis.family(), Some(ModelFamily::FlashNext));
    let err = switched
        .with_patch(&patch_of(&[("spec", "backend", "dflash2"), ("spec", "draft_tokens", "7")]))
        .unwrap_err()
        .0;
    assert!(err.contains("spec.backend") && err.contains("drafts with mtp"), "{err}");
    // GitHub #557: Flash-Next takes images, so a patch may turn its vision on.
    let seeing = switched.with_patch(&patch_of(&[("vision", "enabled", "true")])).expect("Flash-Next takes vision");
    assert!(seeing.vision.is_some());
    // Switching back after the patch: the patch stays, the start's drafter returns.
    let (back, _) = fit_to_family(&patched, ModelFamily::Qwen38_27b).unwrap();
    assert_eq!((back.request_timeout_secs, back.speculation.is_some()), (90, true));
}

/// A value an earlier patch set for the family then running is the switch's
/// to drop on the other family, never a reason to refuse a later patch: the
/// patch judged is the one in the request, not every one before it.
///
/// A field only Flash-Next takes is not even dropped: patched at its group
/// key, it is applied in Flash-Next's own section, as the config file is
/// written (spec playground/05 follow-up 2), so the 27B never reads it — as
/// a 27B start from the rewritten file never would.
#[test]
fn a_patch_from_before_a_switch_never_refuses_a_later_one() {
    // The 27B's vision off: its MTP head does not draft beside it yet (GitHub #623).
    let flash = config(&["--qwen38-vision-enabled", "false"]).for_family(ModelFamily::FlashNext).unwrap();
    let patched = flash.with_patch(&patch_of(&[("spec", "draft_rows", "6"), ("spec", "backend", "mtp")])).unwrap();
    let (on_27b, dropped) = fit_to_family(&patched, ModelFamily::Qwen38_27b).unwrap();
    // GitHub #623: both families draft with `mtp` now, so nothing is dropped;
    // the family-only value waits in its section.
    assert!(dropped.is_empty(), "{dropped:?}");
    assert_eq!(on_27b.speculation.map(|s| s.backend()), Some(SpeculativeBackend::Mtp));
    assert_eq!(on_27b.draft_rows, None);
    let later = on_27b.with_patch(&patch_of(&[("server", "request_timeout", "60")])).unwrap();
    assert_eq!(later.request_timeout_secs, 60);
    let (back, _) = fit_to_family(&later, ModelFamily::FlashNext).unwrap();
    assert_eq!((back.draft_rows, back.request_timeout_secs), (Some(6), 60), "the earlier patch is the Flash-Next load's again");
}

/// GitHub #336: the decode lanes are both models', so a patch at the group
/// key is both models' value, and a patch in one model's section is that
/// model's alone -- a switch takes the other model's own lanes.
#[test]
fn a_decode_lanes_patch_is_scoped_as_it_is_written() {
    let flash = config(&["--profile", "none"]).for_family(ModelFamily::FlashNext).unwrap();
    let mut own = source::Layer::default();
    let lanes = schema::field("spec", "decode_lanes").unwrap();
    own.set(lanes, Some(ModelFamily::FlashNext), source::Candidate { raw: "1".into(), spelling: "spec.qwen38flashnext.decode_lanes".into() })
        .unwrap();
    let patched = flash.with_patch(&own).unwrap();
    assert_eq!(patched.decode_lanes, Some(1));
    let (on_27b, dropped) = fit_to_family(&patched, ModelFamily::Qwen38_27b).unwrap();
    assert!(dropped.is_empty() && on_27b.decode_lanes.is_none(), "the 27B keeps its own: {dropped:?}");
    let general = flash.with_patch(&patch_of(&[("spec", "decode_lanes", "2")])).unwrap();
    let (on_27b, _) = fit_to_family(&general, ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(on_27b.decode_lanes, Some(2), "a general value is both models'");
}

// ── vision as a load option (GitHub #177) ────────────────────────────────

#[test]
fn vision_is_off_by_default() {
    assert_eq!(config(&["--profile", "none"]).vision, None);
}

/// GitHub #557: the vision and media fields apply to the models that take
/// images, and only to them -- one list, `ModelFamily::WITH_VISION`.
#[test]
fn the_vision_and_media_fields_apply_to_the_models_that_take_images() {
    for meta in schema::all_fields().filter(|meta| meta.group == "vision" || meta.group == "media") {
        for family in ModelFamily::ALL {
            assert_eq!(meta.applies.to(family), family.takes_images(), "{}.{} on {family:?}", meta.group, meta.name);
        }
    }
    assert_eq!(ModelFamily::WITH_VISION, [ModelFamily::Qwen38_27b, ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b]);
}

#[test]
fn the_vision_flag_loads_the_default_envelope() {
    let config = config(&["--vision-enabled"]);
    assert_eq!(config.vision, Some(Vision::default()));
    assert_eq!(config.vision.unwrap().max_tokens(), DEFAULT_VISION_MAX_TOKENS);
}

#[test]
fn the_vision_envelope_can_be_lowered() {
    assert_eq!(config(&["--vision-enabled", "--vision-max-tokens", "8192"]).vision.map(|v| v.max_tokens()), Some(8192));
}

#[test]
fn a_vision_envelope_without_vision_is_refused_rather_than_ignored() {
    assert!(refused(&["--profile", "none", "--vision-max-tokens", "8192"]).contains("--vision-enabled"));
    assert!(
        resolve(&args(&["--profile", "none"]), env_map(&[("IGNIS_VISION_MAX_TOKENS", "8192")])).is_err(),
        "the env form too"
    );
}

/// GitHub #491: `--vision-enabled false` (what `make VISION=0` passes) turns
/// off the vision every built-in profile turns on, and a start under it fits
/// the 27B and Flash-Next alike; the envelope beside it is refused as it is
/// without vision. That every built-in profile turns it on for the 27B is
/// what `mk/config.mk` and the guide's make page say an empty `VISION` leaves.
#[test]
fn vision_enabled_false_turns_a_profiles_vision_off_on_both_models() {
    let profiles = profile::built_in();
    assert!(profiles.len() >= 4, "{:?}", profiles.keys());
    for profile in profiles.keys().map(String::as_str) {
        let started = config(&["--profile", profile]);
        assert!(started.for_family(ModelFamily::Qwen38_27b).unwrap().vision.is_some(), "{profile} turns vision on");
        let off = config(&["--profile", profile, "--vision-enabled", "false"]);
        assert_eq!(off.vision, None, "{profile}");
        for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
            let fitted = off.for_family(family).unwrap_or_else(|err| panic!("{profile} on {family:?}: {}", err.0));
            assert_eq!(fitted.vision, None, "{profile} on {family:?}");
        }
        let err = refused(&["--profile", profile, "--vision-enabled", "false", "--vision-max-tokens", "8192"]);
        assert!(err.contains("--vision-enabled"), "{profile}: {err}");
    }
}

#[test]
fn the_embedding_pool_defaults_to_one_envelope_wide_item() {
    // GitHub #243 must not move the VRAM plan for an operator who does not
    // ask: the default pool is the reservation vision always took.
    let vision = config(&["--vision-enabled"]).vision.expect("vision on");
    let width = ignis_core::EmbeddingWidth::qwen38_27b();
    assert_eq!(vision.pool_bytes(262_144, width), vision.output_transient_bytes(262_144, width));
}

#[test]
fn the_embedding_pool_can_be_widened() {
    let vision = config(&["--vision-enabled", "--vision-embedding-pool-mib", "1280"]).vision.expect("vision on");
    let width = ignis_core::EmbeddingWidth::qwen38_27b();
    assert_eq!(vision.pool_bytes(262_144, width), 1280 * 1024 * 1024);
    let env = env_map(&[("IGNIS_VISION_ENABLED", "1"), ("IGNIS_VISION_EMBEDDING_POOL_MIB", "640")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).vision.unwrap().pool_bytes(262_144, width), 640 * 1024 * 1024);
}

#[test]
fn an_embedding_pool_below_the_envelope_is_raised_not_refused() {
    // An operator lowering the pool should not have to recompute the
    // envelope's bytes to keep the load working: the floor is applied, and
    // the plan reports what was actually reserved.
    let vision = config(&["--vision-enabled", "--vision-embedding-pool-mib", "1"]).vision.expect("vision on");
    assert_eq!(vision.requested_pool_bytes(), 1024 * 1024);
    let width = ignis_core::EmbeddingWidth::qwen38_27b();
    assert_eq!(vision.pool_bytes(262_144, width), vision.output_transient_bytes(262_144, width));
}

#[test]
fn an_embedding_pool_without_vision_is_refused_rather_than_ignored() {
    assert!(refused(&["--profile", "none", "--vision-embedding-pool-mib", "640"]).contains("--vision-enabled"));
    assert!(
        resolve(&args(&["--profile", "none"]), env_map(&[("IGNIS_VISION_EMBEDDING_POOL_MIB", "640")])).is_err(),
        "the env form too"
    );
}

#[test]
fn an_embedding_pool_outside_the_range_is_refused_naming_it() {
    for raw in ["0", "65537", "-1", "lots"] {
        let err = refused(&["--vision-enabled", "--vision-embedding-pool-mib", raw]);
        assert!(err.contains("--vision-embedding-pool-mib") && err.contains(raw), "{err}");
    }
}

#[test]
fn a_vision_envelope_outside_the_range_is_refused_naming_it() {
    for raw in ["0", "1048577", "-1", "lots"] {
        let err = refused(&["--vision-enabled", "--vision-max-tokens", raw]);
        assert!(err.contains("--vision-max-tokens") && err.contains(raw), "{err}");
    }
    assert!(refused(&["--vision-enabled", "--vision-max-tokens", "1048577"]).contains("1048576"));
}

#[test]
fn the_vision_env_vars_apply_and_the_flags_win_over_them() {
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_VISION_MAX_TOKENS", "4096")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).vision.map(|v| v.max_tokens()), Some(4096));
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_VISION_MAX_TOKENS", "4096")]);
    let flag = expect_config(resolve(&args(&["--vision-max-tokens", "2048"]), env).expect("resolve"));
    assert_eq!(flag.vision.map(|v| v.max_tokens()), Some(2048), "flag must win over env");
    assert_eq!(expect_config(resolve(&[], env_map(&[("IGNIS_VISION_ENABLED", "false")])).expect("resolve")).vision, None);
    let err = resolve(&[], env_map(&[("IGNIS_VISION_ENABLED", "maybe")])).expect_err("bad bool").0;
    assert!(err.contains("IGNIS_VISION_ENABLED") && err.contains("maybe"), "{err}");
}

#[test]
fn help_lists_the_vision_flags() {
    let text = help();
    assert!(text.contains("--vision-enabled ") && text.contains("--vision-max-tokens"), "{text}");
    // GitHub #248: the flag shrinks an image, and says so.
    assert!(text.contains("is shrunk to fit"), "{text}");
}

// ── the vision residency (GitHub #414, ADR 0075) ─────────────────────────

/// A load that names no residency takes `host` (ADR 0075, GitHub #416); the
/// other values still win from any source.
#[test]
fn the_vision_residency_defaults_to_the_host() {
    let vision = config(&["--profile", "none", "--vision-enabled"]).vision.expect("vision on");
    assert_eq!(vision.residency(), VisionResidency::Host);
    let meta = schema::field("vision", "residency").expect("declared");
    assert_eq!((meta.default)(), serde_json::json!("host"));
    let device = config(&["--profile", "none", "--vision-enabled", "--vision-residency", "device"]);
    assert_eq!(device.vision.map(|v| v.residency()), Some(VisionResidency::Device));
}

/// ADR 0075 (GitHub #416): the 5090 takes `host`; the
/// 96 GB card, where tower and pool are ~0.8% of the KV pool and the host may
/// be short of RAM, takes `device`.
#[test]
fn the_built_in_profiles_pick_the_vision_residency() {
    let at = |profile: &str| config(&["--profile", profile, "--vision-enabled"]).vision.map(|v| v.residency());
    assert_eq!(at("rtx5090"), Some(VisionResidency::Host));
    assert_eq!(at("rtxpro6000"), Some(VisionResidency::Device));
    assert_eq!(at("rtx-16gb"), Some(VisionResidency::Host), "GitHub #418: written in the profile");
    assert_eq!(at("rtx50-16gb"), Some(VisionResidency::Host), "the old name is the same profile");
    let flag = config(&["--profile", "rtxpro6000", "--vision-residency", "host"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(flag.vision.map(|v| v.residency()), Some(VisionResidency::Host), "a flag wins over the profile");
}

#[test]
fn the_vision_residency_is_set_by_flag_env_and_file() {
    let flag = config(&["--profile", "none", "--vision-enabled", "--vision-residency", "host"]);
    assert_eq!(flag.vision.map(|v| v.residency()), Some(VisionResidency::Host));
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_VISION_RESIDENCY", "host")]);
    let from_env = expect_config(resolve(&args(&["--profile", "none"]), env).expect("resolve"));
    assert_eq!(from_env.vision.map(|v| v.residency()), Some(VisionResidency::Host));
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_VISION_RESIDENCY", "host")]);
    let flag_wins = expect_config(resolve(&args(&["--profile", "none", "--vision-residency", "device"]), env).expect("resolve"));
    assert_eq!(flag_wins.vision.map(|v| v.residency()), Some(VisionResidency::Device), "flag must win over env");
    let files = MemFiles::with(&[("c.yaml", "vision:\n  enabled: true\n  residency: host\n")]);
    let from_file = with_files(&["--profile", "none", "--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.vision.map(|v| v.residency()), Some(VisionResidency::Host));
    // The envelope is the residency's neighbour, set beside it.
    let both = config(&["--profile", "none", "--vision-enabled", "--vision-residency", "host", "--vision-max-tokens", "4096"]);
    assert_eq!(both.vision.map(|v| (v.residency(), v.max_tokens())), Some((VisionResidency::Host, 4096)));
}

#[test]
fn the_vision_residency_is_patched_and_takes_effect_at_the_next_load() {
    let meta = schema::field("vision", "residency").expect("declared");
    // GitHub #557: per model, as vision is.
    assert!(meta.visible && meta.patchable && meta.reload_required && meta.scoped, "{meta:?}");
    // A patch reaches the running 27B, whose next load it is.
    let started = config(&["--profile", "none", "--vision-enabled"]).for_family(ModelFamily::Qwen38_27b).unwrap();
    let patched = started.with_patch(&patch_of(&[("vision", "residency", "device")])).unwrap();
    assert_eq!(patched.vision.map(|v| v.residency()), Some(VisionResidency::Device));
}

#[test]
fn a_vision_residency_without_vision_is_refused_rather_than_ignored() {
    let err = refused(&["--profile", "none", "--vision-residency", "device"]);
    assert!(err.contains("--vision-residency device") && err.contains("--vision-enabled"), "{err}");
    assert!(
        resolve(&args(&["--profile", "none"]), env_map(&[("IGNIS_VISION_RESIDENCY", "device")])).is_err(),
        "the env form too"
    );
    // Naming the default is harmless, as for the envelope.
    assert!(config(&["--profile", "none", "--vision-residency", "host"]).vision.is_none());
}

#[test]
fn a_vision_residency_outside_its_values_is_refused_naming_them() {
    for raw in ["cpu", "on-demand", "vram"] {
        let err = refused(&["--profile", "none", "--vision-enabled", "--vision-residency", raw]);
        assert!(err.contains("--vision-residency") && err.contains("host") && err.contains("device"), "{raw}: {err}");
    }
    let shouted = config(&["--profile", "none", "--vision-enabled", "--vision-residency", "HOST"]);
    assert_eq!(shouted.vision.map(|v| v.residency()), Some(VisionResidency::Host), "case-insensitive");
}

#[test]
fn help_lists_the_vision_residency_and_both_values() {
    let block = help_block("--vision-residency");
    assert!(block.contains("host") && block.contains("device"), "{block}");
}

/// The residency is every model's, as vision is (GitHub #557): a switch to
/// Flash-Next keeps it with the rest of the vision group.
#[test]
fn a_flash_next_switch_keeps_the_vision_residency_with_vision() {
    let started = config(&["--profile", "none", "--vision-enabled", "--vision-residency", "device"]);
    let (fitted, dropped) = fit_to_family(&started, ModelFamily::FlashNext).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    assert_eq!(fitted.vision.map(|v| v.residency()), Some(VisionResidency::Device));
}

/// GitHub #563: vision crosses a switch from the 27B to Flash-Next and back
/// with its values and the media options, each fit made from the sources
/// the server started with.
#[test]
fn vision_and_media_cross_a_switch_to_flash_next_and_back_unchanged() {
    let started = config(&["--profile", "none", "--vision-enabled", "--vision-max-tokens", "8192", "--media-cache-mib", "64"]);
    let (flash_next, dropped) = fit_to_family(&started, ModelFamily::FlashNext).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    assert_eq!(flash_next.vision.map(|v| v.max_tokens()), Some(8192));
    assert_eq!(flash_next.media.cache_bytes, 64 << 20);
    let (back, dropped) = fit_to_family(&flash_next, ModelFamily::Qwen38_27b).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    assert_eq!((back.vision, back.media), (started.vision, started.media));
}

/// ADR 0087: a switch from a model serving images carries vision to its
/// target unless vision is named off for the target itself -- by its own
/// flag, env var, config file section or live value -- and a named value
/// wins. Vision named off for every model is not named off for it: a file
/// `config generate` wrote names `vision.enabled: false` beside the 27B's
/// own `true`, and a switch from that 27B carries its vision.
#[test]
fn a_switch_carries_vision_unless_it_is_named_off_for_the_target_itself() {
    let switched = |running: &Config| -> Option<Vision> {
        let running = running.for_family(ModelFamily::Qwen38_27b).expect("a 27B start");
        assert!(running.vision.is_some(), "the 27B serves images");
        let target = switch_target(&running, true, std::path::Path::new("fn.ninfer"), "qwen3.8-flash-next", ModelFamily::FlashNext)
            .expect("the target over the running options");
        fit_to_family(&target, ModelFamily::FlashNext).expect("the fit").0.vision
    };
    assert!(switched(&config(&["--profile", "rtx5090"])).is_some(), "the profile's 27B vision is carried");
    assert!(switched(&config(&["--profile", "rtx5090", "--qwen38flashnext-vision-enabled", "false"])).is_none(), "the flag");
    let env = env_map(&[("IGNIS_QWEN38FLASHNEXT_VISION_ENABLED", "false")]);
    assert!(switched(&expect_config(resolve(&args(&["--profile", "rtx5090"]), env).unwrap())).is_none(), "the env var");
    let files = MemFiles::with(&[("c.yaml", "vision:\n  qwen38flashnext:\n    enabled: false\n")]);
    let from_file = with_files(&["--profile", "rtx5090", "--config", "c.yaml"], no_env, &files).unwrap();
    assert!(switched(&from_file).is_none(), "the file's section");
    let mut patch = source::Layer::default();
    let enabled = schema::field("vision", "enabled").unwrap();
    let off = source::Candidate { raw: "false".into(), spelling: "vision.qwen38flashnext.enabled".into() };
    patch.set(enabled, Some(ModelFamily::FlashNext), off).unwrap();
    let live = config(&["--profile", "rtx5090"]).for_family(ModelFamily::Qwen38_27b).unwrap().with_patch(&patch).unwrap();
    assert!(switched(&live).is_none(), "a live value");
    let generated = MemFiles::with(&[("g.yaml", "profile: none\nvision:\n  enabled: false\n  qwen38:\n    enabled: true\n")]);
    let from_generated = with_files(&["--config", "g.yaml"], no_env, &generated).unwrap();
    assert!(switched(&from_generated).is_some(), "named off for every model, on for the 27B: carried");
}

/// GitHub #557: a built-in profile turns vision on for the 27B (and
/// `rtx5090` for Qwen4-35B-A3B, GitHub #827) and not for Flash-Next, so a
/// vision or media knob named beside it is the 27B's, not a mistake: the
/// start takes it, the 27B's load runs it, and Flash-Next's, whose vision
/// stays off, leaves it unused. With vision off for every model it is
/// refused as before.
#[test]
fn a_vision_knob_named_beside_the_27bs_profile_vision_is_the_27bs() {
    let started = config(&["--profile", "rtx5090", "--vision-max-tokens", "8192", "--media-cache-mib", "64"]);
    let the_27b = started.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(the_27b.vision.map(|v| v.max_tokens()), Some(8192));
    assert_eq!(the_27b.media.cache_bytes, 64 << 20);
    let flash_next = started.for_family(ModelFamily::FlashNext).unwrap();
    assert_eq!(flash_next.vision, None, "Flash-Next's vision stays off");
    let err = refused(&["--profile", "rtx5090", "--vision-enabled", "false", "--media-cache-mib", "64"]);
    assert!(err.contains("--media-cache-mib") && err.contains("--vision-enabled"), "{err}");
}

/// GitHub #557: a vision or media knob named for one model is that model's
/// alone, so with its vision off it is refused rather than ignored, whatever
/// the other model's vision, in every source an operator writes; with its
/// vision on, by either spelling, the model takes it.
#[test]
fn a_vision_knob_named_for_a_model_whose_vision_is_off_is_refused() {
    // The 5090's profile leaves Flash-Next's vision off.
    for flags in [
        &["--profile", "rtx5090", "--qwen38flashnext-vision-max-tokens", "4096"][..],
        &["--profile", "rtx5090", "--qwen38flashnext-vision-residency", "device"],
        &["--profile", "rtx5090", "--qwen38flashnext-vision-embedding-pool-mib", "640"],
        &["--profile", "rtx5090", "--qwen38flashnext-media-cache-mib", "64"],
        &["--profile", "rtx5090", "--qwen38flashnext-media-allow-private-network"],
    ] {
        let err = refused(flags);
        assert!(
            err.contains(flags[2]) && err.contains("Qwen3.8-Flash-Next") && err.contains("--qwen38flashnext-vision-enabled"),
            "{flags:?}: {err}"
        );
    }
    let env = env_map(&[("IGNIS_QWEN38FLASHNEXT_VISION_MAX_TOKENS", "4096")]);
    let err = resolve(&args(&["--profile", "rtx5090"]), env).expect_err("the env form").0;
    assert!(err.contains("IGNIS_QWEN38FLASHNEXT_VISION_MAX_TOKENS 4096"), "{err}");
    let files = MemFiles::with(&[("c.yaml", "vision:\n  qwen38flashnext:\n    residency: device\n")]);
    let err = with_files(&["--profile", "rtx5090", "--config", "c.yaml"], no_env, &files).expect_err("the file form").0;
    assert!(err.contains("vision.qwen38flashnext.residency") && err.contains("Qwen3.8-Flash-Next"), "{err}");
    // The 27B's own, with only Flash-Next's vision on.
    let err = refused(&["--profile", "none", "--qwen38flashnext-vision-enabled", "--qwen38-vision-max-tokens", "4096"]);
    assert!(err.contains("--qwen38-vision-max-tokens 4096") && err.contains("Qwen3.8-27B"), "{err}");
    // With the model's vision on, it is the model's.
    for on in ["--vision-enabled", "--qwen38flashnext-vision-enabled"] {
        let started = config(&["--profile", "rtx5090", on, "--qwen38flashnext-vision-max-tokens", "4096"]);
        assert_eq!(started.for_family(ModelFamily::FlashNext).unwrap().vision.map(|v| v.max_tokens()), Some(4096), "{on}");
    }
}

/// GitHub #557: a vision or media knob named for every model, taken because
/// some model has vision on, is said at start: `ignis.config.vision_options`
/// names the knobs, the models they apply to (those with vision on) and the
/// ones whose vision is off. Nothing is said when none is named, or when one
/// is named for a model alone, which is that model's.
#[test]
fn the_start_says_which_models_a_vision_knob_named_for_every_model_applies_to() {
    use tracing_subscriber::layer::SubscriberExt;
    let logged = |config: &Config| -> Vec<serde_json::Value> {
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        tracing::subscriber::with_default(subscriber, || log_vision_options(config));
        sink.lines().iter().map(|line| serde_json::from_str(line).unwrap()).collect()
    };
    let field = |event: &serde_json::Value, name: &str| event.get(name).or_else(|| event["attributes"].get(name)).cloned();
    let lines = logged(&config(&["--profile", "rtx5090", "--vision-max-tokens", "8192", "--media-cache-mib", "64"]));
    assert_eq!(lines.len(), 1, "{lines:?}");
    let event = &lines[0];
    assert_eq!(event["event_name"], "ignis.config.vision_options", "{event}");
    assert_eq!(field(event, "options"), Some("--vision-max-tokens,--media-cache-mib".into()), "{event}");
    assert_eq!(field(event, "applies_to"), Some("qwen3.8-27b,qwen4-35b-a3b".into()), "{event}");
    assert_eq!(field(event, "vision_off"), Some("qwen3.8-flash-next".into()), "{event}");
    let both = logged(&config(&["--profile", "rtx5090", "--vision-enabled", "--vision-residency", "device"]));
    assert_eq!(field(&both[0], "options"), Some("--vision-residency".into()), "{both:?}");
    assert_eq!(field(&both[0], "applies_to"), Some("qwen3.8-27b,qwen3.8-flash-next,qwen4-35b-a3b".into()), "{both:?}");
    assert_eq!(field(&both[0], "vision_off"), Some("none".into()), "{both:?}");
    assert!(logged(&config(&["--profile", "rtx5090"])).is_empty());
    assert!(logged(&config(&["--profile", "rtx5090", "--qwen38-vision-max-tokens", "8192"])).is_empty(), "the 27B's own");
}

/// GitHub #195: the two are independent load options again.
#[test]
fn vision_and_dflash2_resolve_together_as_two_independent_load_options() {
    let both = config(&["--profile", "none", "--vision-enabled", "--spec-backend", "dflash2", "--spec-draft-tokens", "4"]);
    assert_eq!(both.vision, Some(Vision::default()));
    let sampled = Speculation::new(SpeculativeBackend::Dflash2, 4).unwrap().with_draft_rule(DraftRule::Sampled, DrafterSampling::default());
    assert_eq!(both.speculation, Some(sampled));
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_SPEC_BACKEND", "dflash2"), ("IGNIS_SPEC_DRAFT_TOKENS", "4")]);
    let from_env = expect_config(resolve(&args(&["--profile", "none"]), env).expect("the env form too"));
    assert_eq!((from_env.vision, from_env.speculation), (both.vision, both.speculation));
    let vision_only = config(&["--profile", "none", "--vision-enabled"]);
    assert_eq!((vision_only.vision, vision_only.speculation), (both.vision, None));
    let spec_only = config(&["--profile", "none", "--spec-backend", "dflash2", "--spec-draft-tokens", "4"]);
    assert_eq!((spec_only.vision, spec_only.speculation), (None, both.speculation));
}

// ── media acquisition (GitHub #179) ──────────────────────────────────────

#[test]
fn media_defaults_to_no_private_network_and_a_one_gib_cache() {
    assert_eq!(config(&["--vision-enabled"]).media, MediaOptions { allow_private_network: false, cache_bytes: 1024 << 20 });
    assert_eq!(config(&[]).media, MediaOptions::default());
}

#[test]
fn media_flags_set_the_private_network_opt_in_and_the_cache() {
    let flags = config(&["--vision-enabled", "--media-allow-private-network", "--media-cache-mib", "0"]);
    assert_eq!(flags.media, MediaOptions { allow_private_network: true, cache_bytes: 0 });
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_MEDIA_ALLOW_PRIVATE_NETWORK", "true"), ("IGNIS_MEDIA_CACHE_MIB", "64")]);
    let mixed = expect_config(resolve(&args(&["--media-cache-mib", "128"]), env).expect("resolve"));
    assert_eq!(mixed.media, MediaOptions { allow_private_network: true, cache_bytes: 128 << 20 });
}

#[test]
fn media_flags_without_vision_are_refused_rather_than_ignored() {
    for a in [&["--media-allow-private-network"][..], &["--media-cache-mib", "10"]] {
        let mut flags = vec!["--profile", "none"];
        flags.extend_from_slice(a);
        let err = refused(&flags);
        assert!(err.contains(a[0]) && err.contains("--vision-enabled"), "{err}");
    }
}

#[test]
fn a_media_cache_outside_the_range_is_refused_naming_it() {
    for raw in ["65537", "-1", "lots"] {
        let err = refused(&["--vision-enabled", "--media-cache-mib", raw]);
        assert!(err.contains("--media-cache-mib") && err.contains(raw), "{err}");
    }
    let env = env_map(&[("IGNIS_VISION_ENABLED", "true"), ("IGNIS_MEDIA_ALLOW_PRIVATE_NETWORK", "maybe")]);
    assert!(resolve(&[], env).expect_err("bad bool").0.contains("maybe"));
}

#[test]
fn help_lists_the_media_flags() {
    let text = help();
    assert!(text.contains("--media-allow-private-network") && text.contains("--media-cache-mib"), "{text}");
}

// ── the Playground (GitHub #163, ADR 0026) ───────────────────────────────

#[test]
fn the_playground_is_on_by_default_and_off_when_asked() {
    assert!(config(&[]).ui);
    assert!(config(&["--server-ui"]).ui);
    assert!(!config(&["--server-ui", "false"]).ui);
}

#[test]
fn a_bare_bool_flag_leaves_the_next_flag_alone() {
    // The next argument is parsed as a flag of its own, not as a value.
    for (argv, want) in [(&["--server-ui", "--server-bind", "b"][..], true), (&["--server-ui", "off", "--server-bind", "b"], false)] {
        let config = config(argv);
        assert_eq!(config.ui, want, "{argv:?}");
        assert_eq!(config.bind, "b", "{argv:?}");
    }
}

#[test]
fn the_ui_env_var_applies_and_the_flags_win_over_it() {
    assert!(!expect_config(resolve(&[], env_map(&[("IGNIS_SERVER_UI", "false")])).expect("resolve")).ui);
    assert!(expect_config(resolve(&args(&["--server-ui"]), env_map(&[("IGNIS_SERVER_UI", "off")])).expect("resolve")).ui);
    assert!(!expect_config(resolve(&args(&["--server-ui", "false"]), env_map(&[("IGNIS_SERVER_UI", "true")])).expect("resolve")).ui);
    let err = resolve(&[], env_map(&[("IGNIS_SERVER_UI", "maybe")])).expect_err("not a boolean").0;
    assert!(err.contains("IGNIS_SERVER_UI"), "{err}");
}

#[test]
fn help_lists_the_ui_flag() {
    assert!(help().contains("--server-ui"));
}

// ── fetching a missing model (GitHub #234) ───────────────────────────────

#[test]
fn model_downloads_are_on_by_default_and_land_in_models() {
    let config = config(&[]);
    assert!(config.model_download);
    assert_eq!(config.model_download_path, PathBuf::from(DEFAULT_MODEL_DOWNLOAD_PATH));
}

#[test]
fn the_model_download_flag_stands_bare_or_takes_a_value() {
    for (argv, want) in [(&["--download-enabled", "--server-bind", "b"][..], true), (&["--download-enabled", "false", "--server-bind", "b"], false)] {
        let config = config(argv);
        assert_eq!(config.model_download, want, "{argv:?}");
        assert_eq!(config.bind, "b", "{argv:?}");
    }
}

#[test]
fn the_model_download_env_vars_apply_and_the_flags_win_over_them() {
    let env = env_map(&[("IGNIS_DOWNLOAD_ENABLED", "false"), ("IGNIS_DOWNLOAD_PATH", "/srv/models")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve"));
    assert!(!from_env.model_download);
    assert_eq!(from_env.model_download_path, PathBuf::from("/srv/models"));
    assert!(expect_config(resolve(&args(&["--download-enabled"]), env_map(&[("IGNIS_DOWNLOAD_ENABLED", "off")])).expect("resolve")).model_download);
    let env = env_map(&[("IGNIS_DOWNLOAD_PATH", "/srv/models")]);
    let flag = expect_config(resolve(&args(&["--download-path", "D:/weights"]), env).expect("resolve"));
    assert_eq!(flag.model_download_path, PathBuf::from("D:/weights"));
    let err = resolve(&[], env_map(&[("IGNIS_DOWNLOAD_ENABLED", "maybe")])).expect_err("not a boolean").0;
    assert!(err.contains("IGNIS_DOWNLOAD_ENABLED"), "{err}");
}

#[test]
fn an_empty_model_download_path_is_the_default_not_the_working_directory() {
    // An unset-looking env var (`IGNIS_DOWNLOAD_PATH=`) must not turn the
    // destination into `.`, where a 19 GB file would land wherever the
    // server happened to be started from.
    let config = expect_config(resolve(&[], env_map(&[("IGNIS_DOWNLOAD_PATH", "")])).expect("resolve"));
    assert_eq!(config.model_download_path, PathBuf::from(DEFAULT_MODEL_DOWNLOAD_PATH));
}

#[test]
fn help_lists_both_model_download_flags() {
    let text = help();
    assert!(text.contains("--download-enabled") && text.contains("--download-path"), "{text}");
}

/// Spec model-download/02 AC 4: the endpoint, the token and the catalog are
/// fields like any other — a flag, an env var and a file key each, the flag
/// winning — and the endpoint must be a URL the transfer can use.
#[test]
fn the_download_endpoint_token_and_catalog_are_declared_fields() {
    let defaults = config(&[]);
    assert_eq!(defaults.download_endpoint, DEFAULT_DOWNLOAD_ENDPOINT);
    assert_eq!((defaults.download_token, defaults.download_catalog), (None, None));
    let env = env_map(&[
        ("IGNIS_DOWNLOAD_ENDPOINT", "https://artifactory.example.com/api/huggingfaceml/hf"),
        ("IGNIS_DOWNLOAD_TOKEN", "tok-env"),
        ("IGNIS_DOWNLOAD_CATALOG", "/srv/acme.catalog.yaml"),
    ]);
    let from_env = expect_config(resolve(&[], &env).expect("resolve"));
    assert_eq!(from_env.download_endpoint, "https://artifactory.example.com/api/huggingfaceml/hf");
    assert_eq!(from_env.download_token.as_ref().map(ApiKey::as_str), Some("tok-env"));
    assert_eq!(from_env.download_catalog, Some(PathBuf::from("/srv/acme.catalog.yaml")));
    let flags = expect_config(resolve(&args(&["--download-endpoint", "http://10.0.0.5:8080", "--download-token", "tok-flag"]), &env).expect("resolve"));
    assert_eq!(flags.download_endpoint, "http://10.0.0.5:8080");
    assert_eq!(flags.download_token.as_ref().map(ApiKey::as_str), Some("tok-flag"));
    assert!(!format!("{flags:?}").contains("tok-flag"), "a config dumped into a log line never shows the token");
    let file = MemFiles::with(&[("c.yaml", "download:\n  endpoint: https://mirror.example.com\n  token: tok-file\n")]);
    let from_file = expect_config(resolve_with(&args(&["--config", "c.yaml"]), no_env, &file).expect("resolve"));
    assert_eq!(from_file.download_endpoint, "https://mirror.example.com");
    assert_eq!(from_file.download_token.as_ref().map(ApiKey::as_str), Some("tok-file"));
    for bad in ["ftp://mirror.example.com", "mirror.example.com", "https://", "ftp://user:hunter2@mirror.example.com"] {
        let err = refused(&["--download-endpoint", bad]);
        assert!(err.contains("--download-endpoint") && err.contains("http(s) URL"), "{bad}: {err}");
        assert!(!err.contains("hunter2"), "{bad}: the refusal echoes the URL: {err}");
    }
    // A credential, a query or a fragment would reach `GET /v1/config`, `config
    // print` and the logs: refused, and the refusal never repeats the secret.
    for bad in ["https://user:hunter2@mirror.example.com", "https://hunter2@mirror.example.com", "https://:hunter2@mirror.example.com", "https://mirror.example.com/hf?token=hunter2", "https://mirror.example.com/hf#hunter2"] {
        let err = refused(&["--download-endpoint", bad]);
        assert!(err.contains("--download-endpoint") && err.contains("username, password, query or fragment"), "{bad}: {err}");
        assert!(!err.contains("hunter2"), "{bad}: the refusal echoes the secret: {err}");
    }
}

/// Spec model-download/02 AC 3: a relative `download.catalog` in a config
/// file is read beside that file; from a flag or an env var, from the
/// working directory; an absolute one as it is. The setting keeps the path
/// as written.
#[test]
fn a_relative_catalog_path_resolves_against_the_config_file_that_set_it() {
    let files = MemFiles::with(&[("conf/ignis.config.yaml", "download:\n  catalog: acme.catalog.yaml\n")]);
    let from_file = expect_config(resolve_with(&args(&["--config", "conf/ignis.config.yaml"]), no_env, &files).expect("resolve"));
    assert_eq!(from_file.download_catalog, Some(PathBuf::from("conf").join("acme.catalog.yaml")));
    assert_eq!(from_file.settings().download.catalog, Some(PathBuf::from("acme.catalog.yaml")), "written as given");
    let flagged = expect_config(
        resolve_with(&args(&["--config", "conf/ignis.config.yaml", "--download-catalog", "acme.catalog.yaml"]), no_env, &files).expect("resolve"),
    );
    assert_eq!(flagged.download_catalog, Some(PathBuf::from("acme.catalog.yaml")));
    let from_env = expect_config(
        resolve_with(&args(&["--config", "conf/ignis.config.yaml"]), env_map(&[("IGNIS_DOWNLOAD_CATALOG", "acme.catalog.yaml")]), &files).expect("resolve"),
    );
    assert_eq!(from_env.download_catalog, Some(PathBuf::from("acme.catalog.yaml")));
    let absolute = std::env::temp_dir().join("acme.catalog.yaml");
    let text = format!("download:\n  catalog: '{}'\n", absolute.display());
    let files = MemFiles::with(&[("conf/ignis.config.yaml", &text)]);
    let config = expect_config(resolve_with(&args(&["--config", "conf/ignis.config.yaml"]), no_env, &files).expect("resolve"));
    assert_eq!(config.download_catalog, Some(absolute));
}

// ── Prometheus metrics (GitHub #89, ADR 0017) ────────────────────────────

/// On by default since 2026-10-15 (the owner's call, ADR 0017), on their
/// own loopback listener; each of the three spellings turns them off.
#[test]
fn metrics_are_on_by_default_on_their_own_listener_and_off_when_asked() {
    assert!(DEFAULT_METRICS);
    assert_eq!(config(&[]).metrics, Some(DEFAULT_METRICS_BIND.to_owned()));
    assert_eq!(config(&["--server-metrics"]).metrics, Some(DEFAULT_METRICS_BIND.to_owned()));
    assert_ne!(DEFAULT_METRICS_BIND, DEFAULT_BIND);
    assert!(DEFAULT_METRICS_BIND.starts_with("127.0.0.1:"), "loopback, never exposed");
    for off in ["false", "off", "0"] {
        assert_eq!(config(&["--server-metrics", off]).metrics, None, "{off}");
    }
    let env = env_map(&[("IGNIS_SERVER_METRICS", "false")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).metrics, None);
    let files = MemFiles::with(&[("c.yaml", "server:\n  metrics: false\n")]);
    assert_eq!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().metrics, None);
}

#[test]
fn metrics_bind_moves_the_metrics_listener_in_either_order_or_alone() {
    for argv in [
        &["--server-metrics", "--server-metrics-bind", "127.0.0.1:9100"][..],
        &["--server-metrics-bind", "127.0.0.1:9100", "--server-metrics"],
        &["--server-metrics-bind", "127.0.0.1:9100"],
    ] {
        assert_eq!(config(argv).metrics.as_deref(), Some("127.0.0.1:9100"), "{argv:?}");
    }
}

/// A default address another process holds (a second server on the host)
/// costs a start its listener, never the start; one the operator named is
/// theirs, and refuses it (ADR 0017). Named means an
/// address other than the default, from any of the three spellings.
#[test]
fn only_a_metrics_address_other_than_the_default_counts_as_named() {
    assert!(!config(&[]).metrics_bind_named);
    assert!(!config(&["--server-metrics"]).metrics_bind_named);
    assert!(!config(&["--server-metrics-bind", DEFAULT_METRICS_BIND]).metrics_bind_named, "the default, named");
    assert!(config(&["--server-metrics-bind", "127.0.0.1:9100"]).metrics_bind_named);
    let env = env_map(&[("IGNIS_SERVER_METRICS_BIND", "127.0.0.1:9100")]);
    assert!(expect_config(resolve(&[], env).expect("resolve")).metrics_bind_named);
    let files = MemFiles::with(&[("c.yaml", "server:\n  metrics_bind: 127.0.0.1:9100\n")]);
    assert!(with_files(&["--config", "c.yaml"], no_env, &files).unwrap().metrics_bind_named);
}

#[test]
fn metrics_bind_with_metrics_off_or_without_value_or_on_the_api_address_is_refused() {
    let err = refused(&["--server-metrics", "false", "--server-metrics-bind", "127.0.0.1:9100"]);
    assert!(err.contains("`--server-metrics-bind`") && err.contains("(`--server-metrics` is false)"), "{err}");
    assert!(resolve(&args(&["--server-metrics", "--server-metrics-bind"]), no_env).is_err());
    let err = refused(&["--server-metrics", "--server-bind", "127.0.0.1:7000", "--server-metrics-bind", "127.0.0.1:7000"]);
    assert!(err.contains("--server-bind"), "{err}");
}

/// The host plan's refusal (core `residency/plan.rs`) spells its remedies
/// as literals; each must be a flag a start accepts, or the refusal sends an
/// operator to one that does not parse (5d85aed4 fixed one such).
#[test]
fn every_flag_the_host_plan_refusal_names_is_a_flag_a_start_accepts() {
    for flag in [
        "--ngram-hot-bytes",
        "--qwen38flashnext-kv-disk-bytes",
        "--qwen38flashnext-reuse-retained-host",
        "--qwen38flashnext-reuse-kv-host-pool-bytes",
        "--qwen38flashnext-model-host-margin-bytes",
    ] {
        let resolved = resolve(&args(&[flag, "0"]), no_env);
        assert!(resolved.is_ok(), "{flag}: {:?}", resolved.err());
    }
    // ADR 0075: the 27B's vision tower line names the device residency as a way out.
    let resolved = resolve(&args(&["--vision-enabled", "--vision-residency", "device"]), no_env);
    assert!(resolved.is_ok(), "{:?}", resolved.err());
}

/// The default metrics address is never a reason not to start: an API bound
/// there leaves the metrics listener to the warn path, with no flag named.
#[test]
fn an_api_on_the_default_metrics_address_starts_without_naming_a_metrics_flag() {
    let resolved = config(&["--server-bind", DEFAULT_METRICS_BIND]);
    assert_eq!(resolved.metrics.as_deref(), Some(DEFAULT_METRICS_BIND));
    assert!(!resolved.metrics_bind_named);
}

/// ADR 0046: every field has its env var, metrics included — the drift
/// (`IGNIS_PROMETHEUS` with no flag, `--metrics` with no env var) the one
/// declaration per field exists to end. The old names stay without effect.
#[test]
fn metrics_has_its_env_var_now_and_no_alias() {
    let env = env_map(&[("IGNIS_SERVER_METRICS", "true"), ("IGNIS_SERVER_METRICS_BIND", "127.0.0.1:9100")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).metrics.as_deref(), Some("127.0.0.1:9100"));
    for name in ["IGNIS_METRICS", "IGNIS_PROMETHEUS", "IGNIS_METRICS_BIND"] {
        let env = move |key: &str| (key == name).then(|| "127.0.0.1:9100".to_owned());
        assert_eq!(expect_config(resolve(&[], env).expect("resolve")).metrics.as_deref(), Some(DEFAULT_METRICS_BIND), "{name}");
    }
    for alias in ["-M", "--prometheus", "--server-metrics=true", "--metrics"] {
        assert!(resolve(&args(&[alias]), no_env).is_err(), "`{alias}` is not a metrics alias");
    }
}

#[test]
fn help_lists_the_metrics_flags() {
    let text = help();
    assert!(text.contains("--server-metrics ") && text.contains("--server-metrics-bind"), "{text}");
}

// ── the API key ──────────────────────────────────────────────────────────

#[test]
fn the_api_key_is_unset_by_default_and_an_empty_value_stays_unset() {
    assert_eq!(config(&[]).api_key, None);
    assert_eq!(expect_config(resolve(&[], env_map(&[("IGNIS_SERVER_API_KEY", "")])).expect("resolve")).api_key, None);
}

#[test]
fn the_api_key_resolves_flag_over_env() {
    let env = env_map(&[("IGNIS_SERVER_API_KEY", "from-env")]);
    assert_eq!(expect_config(resolve(&[], &env).expect("resolve")).api_key, Some(ApiKeySetting::Fixed(ApiKey::new("from-env"))));
    let flag = expect_config(resolve(&args(&["--server-api-key", "from-flag"]), &env).expect("resolve"));
    assert_eq!(flag.api_key, Some(ApiKeySetting::Fixed(ApiKey::new("from-flag"))), "flag must win over env");
}

#[test]
fn auto_asks_for_a_generated_key_from_the_flag_or_the_env() {
    assert_eq!(config(&["--server-api-key", "auto"]).api_key, Some(ApiKeySetting::Generate));
    let env = env_map(&[("IGNIS_SERVER_API_KEY", "auto")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).api_key, Some(ApiKeySetting::Generate));
}

#[test]
fn a_generated_key_is_fresh_and_long() {
    let a = ApiKey::generate().expect("random source");
    let b = ApiKey::generate().expect("random source");
    assert_ne!(a, b);
    let hex = a.as_str().strip_prefix("sk-ignis-").expect("prefix");
    assert_eq!(hex.len(), 64);
    assert!(hex.chars().all(|c| c.is_ascii_hexdigit()), "{hex}");
}

#[test]
fn an_api_key_matches_only_itself_and_never_prints() {
    let key = ApiKey::new("sk-secret");
    assert!(key.matches("sk-secret"));
    for other in ["", "sk-secre", "sk-secret!", "sk-Secret"] {
        assert!(!key.matches(other), "{other:?}");
    }
    let config = config(&["--server-api-key", "sk-secret"]);
    assert!(!format!("{config:?}").contains("sk-secret"));
    assert!(!format!("{:?}", config.for_family(ModelFamily::Qwen38_27b).unwrap()).contains("sk-secret"));
}

#[test]
fn help_lists_the_api_key_flag() {
    let text = help();
    assert!(text.contains("--server-api-key") && text.contains("IGNIS_SERVER_API_KEY"), "{text}");
}

// ── exposure (ADR 0028) ──────────────────────────────────────────────────

#[test]
fn nothing_is_exposed_by_default() {
    let config = config(&[]);
    assert_eq!(config.expose, None);
    assert_eq!(config.api_key, None, "no exposure, no forced key");
}

#[test]
fn expose_resolves_flag_over_env() {
    assert_eq!(config(&["--server-expose", "cloudflare-quick"]).expose, Some(Expose::CloudflareQuick));
    let env = env_map(&[("IGNIS_SERVER_EXPOSE", "cloudflare-quick")]);
    assert_eq!(expect_config(resolve(&[], &env).expect("resolve")).expose, Some(Expose::CloudflareQuick));
    let err = resolve(&args(&["--server-expose", "nope"]), &env).expect_err("the flag wins, and is checked");
    assert!(err.0.contains("nope"), "{err}");
}

#[test]
fn an_unknown_expose_mode_is_a_usage_error() {
    let err = refused(&["--server-expose", "ngrok"]);
    assert!(err.contains("--server-expose") && err.contains("ngrok") && err.contains("cloudflare-quick"), "{err}");
}

#[test]
fn exposing_without_a_key_generates_one() {
    assert_eq!(config(&["--server-expose", "cloudflare-quick"]).api_key, Some(ApiKeySetting::Generate));
    // An empty key is no key.
    let env = env_map(&[("IGNIS_SERVER_API_KEY", ""), ("IGNIS_SERVER_EXPOSE", "cloudflare-quick")]);
    assert_eq!(expect_config(resolve(&[], env).expect("resolve")).api_key, Some(ApiKeySetting::Generate));
}

#[test]
fn exposing_keeps_the_key_the_operator_chose() {
    let mine = config(&["--server-expose", "cloudflare-quick", "--server-api-key", "sk-mine"]);
    assert_eq!(mine.api_key, Some(ApiKeySetting::Fixed(ApiKey::new("sk-mine"))));
    let env = env_map(&[("IGNIS_SERVER_API_KEY", "sk-env")]);
    let from_env = expect_config(resolve(&args(&["--server-expose", "cloudflare-quick"]), env).expect("resolve"));
    assert_eq!(from_env.api_key, Some(ApiKeySetting::Fixed(ApiKey::new("sk-env"))));
}

#[test]
fn help_lists_the_expose_flag() {
    let text = help();
    assert!(text.contains("--server-expose") && text.contains("cloudflare-quick"), "{text}");
}

// ── the image model's group (spec image-model/05 AC 10) ─────────────────

/// AC 10: every `image.*` field resolves from its flag, its env var and the
/// config file with config v2's precedence — the flag over the env var over
/// the file over the default — and the server's live knobs carry it.
#[test]
fn image_png_compression_defaults_to_fast_and_accepts_balanced_from_every_source() {
    let value = |config: &Config| config.settings().render()["image"]["png_compression"].clone();
    assert_eq!(value(&config(&[])), "fast");
    assert_eq!(value(&config(&["--image-png-compression", "balanced"])), "balanced");
    let env = env_map(&[("IGNIS_IMAGE_PNG_COMPRESSION", "balanced")]);
    assert_eq!(value(&expect_config(resolve(&[], env).unwrap())), "balanced");
    let files = MemFiles::with(&[("c.yaml", "image:\n  png_compression: balanced\n")]);
    assert_eq!(value(&with_files(&["--config", "c.yaml"], no_env, &files).unwrap()), "balanced");
    let error = refused(&["--image-png-compression", "slow"]);
    assert!(error.contains("--image-png-compression") && error.contains("fast") && error.contains("balanced"), "{error}");
}

#[test]
fn every_image_field_resolves_from_flag_env_and_file_by_precedence() {
    // Per field: the file's value, the env var's, the flag's.
    let cases = [
        ("queue_depth", "1", "2", "3"),
        ("max_n", "4", "5", "6"),
        ("png_compression", "balanced", "fast", "balanced"),
        ("max_condition_images", "7", "8", "9"),
        ("max_condition_mipx", "4", "8", "32"),
        ("max_condition_decodes", "2", "3", "4"),
        ("max_condition_decode_threads", "1", "3", "10"),
        ("sizes", "1024x1024", "2048x2048;1024x1024", "2752x1536"),
        ("max_target_cells", "4096", "8192", "16384"),
        ("condition_budget_tokens", "8192", "16384", "4096"),
        ("min_condition_budget_tokens", "0", "4096", "16384"),
        ("condition_floor_px", "256", "384", "640"),
        ("prompt_enhancement", "true", "false", "true"),
        ("prompt_enhancer", "qwen3.8-flash-next", "my-27b", "qwen3.8-27b"),
        ("prompt_enhancer_max_tokens", "256", "512", "2048"),
    ];
    assert_eq!(cases.len(), schema::ImageGroup::FIELDS.len(), "every image field has a case");
    for (name, file, env, flag) in cases {
        let meta = schema::field("image", name).unwrap();
        let canonical = |raw: &str| (meta.canonical)(raw).unwrap();
        let resolved = |config: &Config| config.settings().render()["image"][name].clone();
        let files = MemFiles::with(&[("c.yaml", &format!("image:\n  {name}: \"{file}\"\n"))]);
        let env_var = |key: &str| (key == meta.env()).then(|| env.to_owned());

        assert_eq!(resolved(&config(&[])), (meta.default)(), "{name}: the default");
        let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
        assert_eq!(resolved(&from_file), canonical(file), "{name}: the file over the default");
        let from_env = with_files(&["--config", "c.yaml"], env_var, &files).unwrap();
        assert_eq!(resolved(&from_env), canonical(env), "{name}: the env var over the file");
        let from_flag = with_files(&["--config", "c.yaml", &meta.flag(), flag], env_var, &files).unwrap();
        assert_eq!(resolved(&from_flag), canonical(flag), "{name}: the flag over the env var");
        assert!(meta.visible && meta.patchable && !meta.reload_required, "{name}: shown and changed live");
    }
    let image = crate::Live::of(&config(&["--image-queue-depth", "2", "--image-sizes", "1024x1024"])).image;
    assert_eq!((image.queue_depth, image.sizes), (2, vec![ImageSize::new(1024, 1024)]));
    assert_eq!(config(&[]).settings().image.sizes, DEFAULT_IMAGE_SIZES);
    assert_eq!(config(&[]).settings().image.prompt_enhancer, "qwen3.8-27b");
}

/// AC 10: a value past an `image.*` field's bounds is refused naming the
/// spelling it came under and the bound, from a flag, an env var or the
/// file alike; at the bound it is taken. The sizes refuse a side that is
/// not a multiple of 32.
#[test]
fn an_image_field_past_its_bounds_is_refused_naming_it() {
    for (name, low, high) in [
        ("queue_depth", 0, 64),
        ("max_n", 1, 64),
        ("max_condition_images", 1, 10),
        ("max_condition_mipx", 1, 64),
        ("max_condition_decodes", 1, 16),
        ("max_condition_decode_threads", 1, 10),
        ("max_target_cells", 1, 1 << 20),
        ("min_condition_budget_tokens", 0, 1 << 20),
        ("condition_floor_px", 32, 1024),
        ("prompt_enhancer_max_tokens", 16, 8192),
    ] {
        let flag = schema::field("image", name).unwrap().flag();
        for taken in [low, high] {
            assert!(resolve(&args(&[&flag, &taken.to_string()]), no_env).is_ok(), "{flag} {taken}");
        }
        let err = refused(&[&flag, &(high + 1).to_string()]);
        assert!(err.contains(&flag) && err.contains(&format!("{low}..={high}")), "{err}");
        if low > 0 {
            assert!(refused(&[&flag, &(low - 1).to_string()]).contains(&format!("{low}..={high}")));
        }
    }
    let env = env_map(&[("IGNIS_IMAGE_MAX_CONDITION_IMAGES", "11")]);
    let err = resolve(&[], env).expect_err("past the encoder's ten").0;
    assert!(err.contains("IGNIS_IMAGE_MAX_CONDITION_IMAGES") && err.contains("1..=10"), "{err}");
    let files = MemFiles::with(&[("c.yaml", "image:\n  queue_depth: 65\n")]);
    let err = with_files(&["--config", "c.yaml"], no_env, &files).expect_err("past the queue's bound").0;
    assert!(err.contains("image.queue_depth") && err.contains("0..=64"), "{err}");
    let err = refused(&["--image-sizes", "1000x1000"]);
    assert!(err.contains("--image-sizes") && err.contains("multiples of 32"), "{err}");
    let err = refused(&["--image-sizes", "16416x32"]);
    assert!(err.contains("--image-sizes") && err.contains("16384"), "{err}");
    assert_eq!(config(&[]).settings().image.max_target_cells, 16_800, "2400x1792, the largest preset");
}

// ── the speech model's group (spec speech/02, spec.md's configuration table) ──

/// Every `speech.*` field resolves from its flag, its env var and the config
/// file with config v2's precedence, and the server's live knobs carry it.
#[test]
fn every_speech_field_resolves_from_flag_env_and_file_by_precedence() {
    // Per field: the file's value, the env var's, the flag's.
    let cases = [
        ("model", "qwen3-asr-0.6b", "qwen3-asr-1.7b-q8", "off"),
        ("compat_names", "whisper-1", "whisper-1;scribe", "scribe;my-asr"),
        ("threads", "2", "3", "auto"),
        ("max_clip_seconds", "300", "600", "900"),
        ("context_max_tokens", "64", "128", "256"),
        ("context_copy_words", "2", "4", "0"),
        ("context_copy_edits", "1", "2", "3"),
        ("pinned_weights", "true", "false", "true"),
        ("idle_unload", "0", "60", "120"),
        ("partial_interval_ms", "500", "1000", "3000"),
        ("partial_cost_factor", "5", "6", "7"),
        ("rollback_tokens", "2", "3", "8"),
        ("unfixed_partials", "1", "3", "4"),
        ("max_sessions", "1", "2", "8"),
        ("max_queue", "0", "1", "2"),
        ("vad_threshold", "0.25", "0.75", "1"),
        ("vad_prefix_padding_ms", "100", "200", "400"),
        ("vad_silence_duration_ms", "100", "200", "800"),
        ("vad_leading_silence_ms", "250", "750", "1500"),
        ("loan_grace_seconds", "10", "20", "40"),
        ("loan_wait_seconds", "1", "2", "9"),
        ("max_utterance_seconds", "0", "60", "240"),
        ("utterance_cut_search_ms", "500", "1000", "4000"),
        ("max_queued_audio_seconds", "61", "90", "300"),
    ];
    assert_eq!(cases.len(), schema::SpeechGroup::FIELDS.len(), "every speech field has a case");
    for (name, file, env, flag) in cases {
        let meta = schema::field("speech", name).unwrap();
        let canonical = |raw: &str| (meta.canonical)(raw).unwrap();
        let resolved = |config: &Config| config.settings().render()["speech"][name].clone();
        let files = MemFiles::with(&[("c.yaml", &format!("speech:\n  {name}: \"{file}\"\n"))]);
        let env_var = |key: &str| (key == meta.env()).then(|| env.to_owned());

        assert_eq!(resolved(&config(&[])), (meta.default)(), "{name}: the default");
        let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
        assert_eq!(resolved(&from_file), canonical(file), "{name}: the file over the default");
        let from_env = with_files(&["--config", "c.yaml"], env_var, &files).unwrap();
        assert_eq!(resolved(&from_env), canonical(env), "{name}: the env var over the file");
        let from_flag = with_files(&["--config", "c.yaml", &meta.flag(), flag], env_var, &files).unwrap();
        assert_eq!(resolved(&from_flag), canonical(flag), "{name}: the flag over the env var");
        assert!(meta.visible && meta.patchable && !meta.reload_required, "{name}: shown and changed live");
    }
    let speech = crate::Live::of(&config(&["--speech-max-queue", "2", "--speech-model", "off"])).speech;
    assert_eq!((speech.max_queue, speech.model.as_str()), (2, "off"));
}

/// The defaults are the table's: `auto`, the five compat names, `auto`
/// threads, 1200 s, 512 tokens, mapped weights, 300 s idle, 2000 ms, 10, 2, 4 and
/// 4, a refresh cost factor of 1, the VAD's 0.5, 300, 500 and 500 ms of leading
/// silence, the loan's 30 and 5.
#[test]
fn the_speech_defaults_are_the_specs() {
    let speech = config(&[]).settings().speech.clone();
    assert_eq!(speech.model, "auto");
    assert_eq!(speech.compat_names, ["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-transcribe", "gpt-live-transcribe"]);
    assert_eq!(speech.threads, None);
    assert_eq!((speech.max_clip_seconds, speech.context_max_tokens, speech.pinned_weights, speech.idle_unload), (1200, 512, false, 300));
    assert_eq!((speech.partial_interval_ms, speech.rollback_tokens, speech.unfixed_partials, speech.max_sessions, speech.max_queue), (2000, 10, 2, 4, 4));
    assert_eq!(speech.partial_cost_factor, 1);
    assert_eq!((speech.context_copy_words, speech.context_copy_edits), (3, 0));
    assert_eq!((speech.vad_threshold, speech.vad_prefix_padding_ms, speech.vad_silence_duration_ms, speech.vad_leading_silence_ms), (500, 300, 500, 500));
    assert_eq!((speech.loan_grace_seconds, speech.loan_wait_seconds), (30, 5));
    let shown = config(&[]).settings().render();
    assert_eq!(shown["speech"]["threads"], "auto");
    assert_eq!(shown["speech"]["vad_threshold"], 0.5);
}

/// A value past a `speech.*` field's bounds is refused naming the spelling
/// it came under and the bound; at the bound it is taken.
#[test]
fn a_speech_field_past_its_bounds_is_refused_naming_it() {
    for (name, low, high) in [
        ("max_clip_seconds", 1, 1200),
        ("context_max_tokens", 0, 4096),
        ("context_copy_words", 0, 32),
        ("context_copy_edits", 0, 3),
        ("partial_interval_ms", 100, 60_000),
        ("partial_cost_factor", 1, 16),
        ("vad_leading_silence_ms", 0, 10_000),
        ("rollback_tokens", 0, 64),
        ("unfixed_partials", 0, 16),
        ("max_sessions", 1, 64),
        ("max_queue", 0, 64),
        ("max_utterance_seconds", 0, 1200),
        ("utterance_cut_search_ms", 0, 60_000),
        ("max_queued_audio_seconds", 1, 3600),
    ] {
        let flag = schema::field("speech", name).unwrap().flag();
        for taken in [low, high] {
            assert!(resolve(&args(&[&flag, &taken.to_string()]), no_env).is_ok(), "{flag} {taken}");
        }
        let err = refused(&[&flag, &(high + 1).to_string()]);
        assert!(err.contains(&flag) && err.contains(&format!("{low}..={high}")), "{err}");
    }
    let err = refused(&["--speech-vad-threshold", "1.5"]);
    assert!(err.contains("--speech-vad-threshold") && err.contains("0 to 1"), "{err}");
    let err = refused(&["--speech-threads", "0"]);
    assert!(err.contains("--speech-threads") && err.contains("auto"), "{err}");
    let err = refused(&["--speech-compat-names", "a;a"]);
    assert!(err.contains("--speech-compat-names") && err.contains("twice"), "{err}");
    let err = refused(&["--speech-compat-names", "my model"]);
    assert!(err.contains("--speech-compat-names") && err.contains("whitespace"), "{err}");
}

/// Spec speech/08: the length guard's defaults (120 s, then 10 s of search,
/// As built) and the queue limit's (120 s, above spec 07's client pace of 60).
#[test]
fn the_length_guard_and_the_queue_limit_default_to_the_specs() {
    let speech = config(&[]).settings().speech.clone();
    assert_eq!((speech.max_utterance_seconds, speech.utterance_cut_search_ms, speech.max_queued_audio_seconds), (120, 10_000, 120));
}

// ── the diarizer's group (spec speech/08, its configuration table) ──

/// Every `diarizer.*` field resolves from its flag, its env var and the
/// config file with config v2's precedence, and the server's live knobs
/// carry it.
#[test]
fn every_diarizer_field_resolves_from_flag_env_and_file_by_precedence() {
    // Per field: the file's value, the env var's, the flag's.
    let cases = [
        ("model", "my-diarizer", "off", "auto"),
        ("threads", "2", "4", "auto"),
        ("min_speaker_seconds", "0", "2.5", "14.5"),
        ("live_speaker_cache_frames", "188", "200", "300"),
        ("live_fifo_frames", "188", "100", "40"),
        ("live_chunk_frames", "6", "12", "30"),
        ("live_right_context_frames", "0", "7", "13"),
        ("live_update_period_frames", "144", "100", "200"),
        ("file_speaker_cache_frames", "188", "200", "300"),
        ("file_fifo_frames", "0", "20", "80"),
        ("file_chunk_frames", "100", "200", "400"),
        ("file_right_context_frames", "0", "20", "80"),
        ("file_update_period_frames", "100", "200", "400"),
        ("prediction_score_threshold", "0.1", "0.3", "auto"),
        ("latest_frames_score_boost", "0", "0.1", "0.2"),
        ("strong_boost_rate", "0.5", "auto", "1"),
        ("weak_boost_rate", "1", "2", "3.5"),
        ("min_positive_scores_rate", "0.25", "0.75", "1"),
        ("speaker_cache_silence_frames_per_speaker", "0", "2", "auto"),
    ];
    assert_eq!(cases.len(), schema::DiarizerGroup::FIELDS.len(), "every diarizer field has a case");
    for (name, file, env, flag) in cases {
        let meta = schema::field("diarizer", name).unwrap();
        let canonical = |raw: &str| (meta.canonical)(raw).unwrap();
        let resolved = |config: &Config| config.settings().render()["diarizer"][name].clone();
        let files = MemFiles::with(&[("c.yaml", &format!("diarizer:\n  {name}: \"{file}\"\n"))]);
        let env_var = |key: &str| (key == meta.env()).then(|| env.to_owned());

        assert_eq!(resolved(&config(&[])), (meta.default)(), "{name}: the default");
        let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
        assert_eq!(resolved(&from_file), canonical(file), "{name}: the file over the default");
        let from_env = with_files(&["--config", "c.yaml"], env_var, &files).unwrap();
        assert_eq!(resolved(&from_env), canonical(env), "{name}: the env var over the file");
        let from_flag = with_files(&["--config", "c.yaml", &meta.flag(), flag], env_var, &files).unwrap();
        assert_eq!(resolved(&from_flag), canonical(flag), "{name}: the flag over the env var");
    }
    let diarizer = crate::Live::of(&config(&["--diarizer-min-speaker-seconds", "2.5", "--diarizer-strong-boost-rate", "0.5"])).diarizer;
    assert_eq!((diarizer.min_speaker_seconds, diarizer.strong_boost_rate), (2_500, Some(500)));
    let shown = config(&[]).settings().render();
    assert_eq!((shown["diarizer"]["min_speaker_seconds"].clone(), shown["diarizer"]["weak_boost_rate"].clone()), (serde_json::json!(2.0), serde_json::json!("auto")));
}

/// Spec speech/08, AC 14: an override of a speaker cache constant is
/// bounded, and a value past its bounds is refused naming the spelling and
/// the bound in the constant's own units; so is a geometry past its own.
#[test]
fn a_diarizer_field_past_its_bounds_is_refused_naming_it() {
    for (name, value, bound) in [
        ("prediction_score_threshold", "0", "0.001..=1"),
        ("prediction_score_threshold", "1.5", "0.001..=1"),
        ("weak_boost_rate", "4.5", "0..=4"),
        ("min_positive_scores_rate", "1.25", "0..=1"),
        ("latest_frames_score_boost", "11", "0..=10"),
        ("min_speaker_seconds", "61", "0..=60"),
        ("speaker_cache_silence_frames_per_speaker", "126", "0..=125"),
        ("live_chunk_frames", "0", "1..=1000"),
        ("file_speaker_cache_frames", "4", "8..=1000"),
    ] {
        let flag = schema::field("diarizer", name).unwrap().flag();
        let err = refused(&[&flag, value]);
        assert!(err.contains(&flag) && err.contains(bound), "{name} {value}: {err}");
    }
    let err = refused(&["--diarizer-weak-boost-rate", "strong"]);
    assert!(err.contains("--diarizer-weak-boost-rate") && err.contains("auto"), "{err}");
    let err = refused(&["--diarizer-threads", "0"]);
    assert!(err.contains("--diarizer-threads") && err.contains("auto"), "{err}");
}

/// Spec speech/08: the Sortformer fields are Nemotron 3 Diarization's alone,
/// and the families a start configures are the active model's, which take
/// them as they take `speech.*` -- every text family and the image model
/// start with one set, and the written configuration keeps it under its
/// plain key, never in a family's section, where no family takes it.
#[test]
fn a_start_of_any_active_model_takes_the_diarizers_fields_under_their_plain_keys() {
    let started = config(&["--profile", "none", "--diarizer-live-chunk-frames", "30", "--diarizer-weak-boost-rate", "2"]);
    for family in ModelFamily::ALL.into_iter().filter(|family| family.kind() != ignis_core::compute::ModelKind::Diarizer) {
        let fitted = started.for_family(family).unwrap_or_else(|e| panic!("{family:?}: {e}"));
        assert_eq!((fitted.settings().diarizer.live_chunk_frames, fitted.settings().diarizer.weak_boost_rate), (30, Some(2_000)), "{family:?}");
    }
    let (switched, dropped) = fit_to_family(&started.for_family(ModelFamily::Qwen38_27b).unwrap(), ModelFamily::FlashNext).unwrap();
    assert!(dropped.is_empty(), "a switch drops none: {dropped:?}");
    assert_eq!(switched.settings().diarizer.live_chunk_frames, 30);
    let document = file::effective_document(&started);
    assert_eq!(document["diarizer"]["live_chunk_frames"], 30, "{document}");
    assert_eq!(document["diarizer"]["weak_boost_rate"], 2.0);
    for family in field::FAMILIES {
        assert!(document["diarizer"].get(field::scope(family)).is_none(), "{document}");
    }
    let files = MemFiles::with(&[("c.yaml", "diarizer:\n  qwen38:\n    live_chunk_frames: 30\n")]);
    let err = with_files(&["--config", "c.yaml"], no_env, &files).expect_err("no family section holds it").0;
    assert!(err.contains("diarizer.live_chunk_frames"), "{err}");
}

/// `speech.model` naming a text or image model is refused (spec speech/02:
/// an id is that catalog entry, a speech one): a built-in entry of another
/// kind, or a model family's id. A speech entry, `auto`, `off` and an id the
/// catalog lacks (unavailable, with its reason, at serve time) are taken.
#[test]
fn a_speech_model_of_another_kind_is_refused() {
    for id in ["qwen3.8-27b", "ignis-image-2.1-turbo"] {
        let err = refused(&["--speech-model", id]);
        assert!(err.contains("--speech-model") && err.contains(id) && err.contains("not a speech model"), "{err}");
    }
    for id in ["qwen3-asr-0.6b", "auto", "off", "an-asr-of-my-own"] {
        assert!(resolve(&args(&["--speech-model", id]), no_env).is_ok(), "{id}");
    }
}

/// Spec speech/08 (AC 14): `diarizer.model` naming a text, image or speech
/// model is refused, a built-in entry of another kind or a model family's
/// id; `auto`, `off` and an id the catalog lacks are taken.
#[test]
fn a_diarizer_model_of_another_kind_is_refused() {
    for id in ["qwen3.8-27b", "ignis-image-2.1-turbo", "qwen3-asr-1.7b"] {
        let err = refused(&["--diarizer-model", id]);
        assert!(err.contains("--diarizer-model") && err.contains(id) && err.contains("not a diarizer"), "{err}");
    }
    for id in ["auto", "off", "nemotron-3-diarization", "a-diarizer-of-my-own"] {
        assert!(resolve(&args(&["--diarizer-model", id]), no_env).is_ok(), "{id}");
    }
}

/// A compat name equal to a served id is refused at start (spec speech/02):
/// a catalog entry's, a model family's, the start model's or the speech
/// model's own.
#[test]
fn a_compat_name_equal_to_a_served_id_is_refused_at_start() {
    for served in ["qwen3.8-27b", "qwen3.8-flash-next", "ignis-image-2.1-turbo", "qwen3-asr-1.7b"] {
        let err = refused(&["--speech-compat-names", &format!("whisper-1;{served}")]);
        assert!(err.contains("--speech-compat-names") && err.contains(served) && err.contains("served model id"), "{served}: {err}");
    }
    let err = refused(&["--speech-model", "my-asr", "--speech-compat-names", "my-asr"]);
    assert!(err.contains("my-asr") && err.contains("served model id"), "{err}");
    let err = refused(&["--model-id", "my-text", "--speech-compat-names", "my-text"]);
    assert!(err.contains("my-text") && err.contains("served model id"), "{err}");
    assert!(resolve(&args(&["--speech-compat-names", "whisper-1;scribe"]), no_env).is_ok());
}

// ── `--profile auto` (ADR 0063, spec 27b-16gb/04) ────────────────────────

const GIB_F: f64 = (1u64 << 30) as f64;

fn on_card(flags: &[&str], card: profile::Card) -> Result<Config, ConfigError> {
    resolve_on(&args(flags), no_env, &file::NoFiles, &|| card.clone()).map(expect_config)
}

fn on_total(flags: &[&str], gib: f64) -> Result<Config, ConfigError> {
    on_card(flags, profile::Card::blackwell((gib * GIB_F) as u64))
}

/// Each card class gets its class's built-in profile, named by what it
/// resolved to, never by `auto`.
#[test]
fn auto_picks_the_profile_of_the_cards_class() {
    for (gib, name, class) in [
        (11.9, "rtx-12gb", profile::CardClass::Gb12),
        (15.9, "rtx-16gb", profile::CardClass::Gb16),
        (24.0, "rtx-24gb", profile::CardClass::Gb24),
        (31.8, "rtx5090", profile::CardClass::Gb32),
        (95.5, "rtxpro6000", profile::CardClass::Gb96),
    ] {
        let config = on_total(&[], gib).unwrap();
        assert_eq!(config.basis.sources().profile_name, name, "{gib} GiB");
        assert!(config.basis.sources().profile_auto);
        assert_eq!(config.card_class(), Some(class));
        assert_eq!(config.card_total_bytes(), Some((gib * GIB_F) as u64));
        // `auto` spelled out is the default.
        assert_eq!(on_total(&["--profile", "auto"], gib).unwrap().basis.sources().profile_name, name);
    }
}

/// GitHub #965: a start on a DGX Spark with no profile and no budget named
/// resolves `dgx-spark`, by its size and its shared memory: every model fits,
/// and a load's budget is the memory free at start less 48 GiB. Without the
/// shared memory the same total names no class and the start is refused.
#[test]
fn auto_picks_dgx_spark_on_a_spark_and_leaves_the_host_48_gib() {
    let spark = profile::testing::dgx_spark();
    let config = on_card(&[], profile::Card::Read(spark.clone())).unwrap();
    assert_eq!(config.basis.sources().profile_name, "dgx-spark");
    assert!(config.basis.sources().profile_auto);
    assert_eq!((config.card_class(), config.card_total_bytes()), (Some(profile::CardClass::Gb128), Some(spark.total)));
    for family in field::FAMILIES {
        let fitted = config.for_family(family).unwrap_or_else(|e| panic!("{family:?}: {e}"));
        assert_eq!(fitted.vram, VramMode::Derived { headroom_bytes: 48 << 30 }, "{family:?}");
    }
    let refused = on_card(&[], profile::Card::Read(profile::CardReading { unified_memory: false, ..spark })).unwrap_err().0;
    assert!(refused.contains("is no card class") && refused.contains("--profile"), "{refused}");
}

/// GitHub #480: the 24 GB class covers 20 GiB up to, but not including, 28
/// GiB of total memory, at a start's config resolution on either side of
/// both its boundaries.
#[test]
fn auto_picks_the_profile_of_the_cards_class_on_either_side_of_the_24gb_boundaries() {
    for (total, name, class) in [
        ((20u64 << 30) - 1, "rtx-16gb", profile::CardClass::Gb16),
        (20 << 30, "rtx-24gb", profile::CardClass::Gb24),
        ((28 << 30) - 1, "rtx-24gb", profile::CardClass::Gb24),
        (28 << 30, "rtx5090", profile::CardClass::Gb32),
    ] {
        let config = on_card(&[], profile::Card::blackwell(total)).unwrap();
        assert_eq!(config.basis.sources().profile_name, name, "{total} bytes");
        assert_eq!(config.card_class(), Some(class), "{total} bytes");
    }
}

/// Spec #630 (GitHub #637): a total below 14 GiB is the 12 GB class and
/// `auto` resolves `rtx-12gb` on it, on either generation; 14 GiB up to 20
/// GiB stays the 16 GB class. The class has no lower bound: a 10 GiB card is
/// read as the class, and its VRAM plan is what refuses it.
#[test]
fn auto_picks_rtx_12gb_below_14_gib_and_rtx_16gb_from_it() {
    for (total, name, class) in [
        (10u64 << 30, "rtx-12gb", profile::CardClass::Gb12),
        ((11.9 * GIB_F) as u64, "rtx-12gb", profile::CardClass::Gb12),
        ((14u64 << 30) - 1, "rtx-12gb", profile::CardClass::Gb12),
        (14 << 30, "rtx-16gb", profile::CardClass::Gb16),
        ((20u64 << 30) - 1, "rtx-16gb", profile::CardClass::Gb16),
    ] {
        let config = on_card(&[], profile::Card::blackwell(total)).unwrap();
        assert_eq!(config.basis.sources().profile_name, name, "{total} bytes");
        assert!(config.basis.sources().profile_auto);
        assert_eq!(config.card_class(), Some(class), "{total} bytes");
    }
    // Memory alone: an RTX 30 or RTX 40 card of 12 GB is the class too.
    for card in [card_of(11.8, "NVIDIA GeForce RTX 3060", (8, 6), "86;120a"), card_of(11.6, "NVIDIA GeForce RTX 4070", (8, 9), "86;120a")] {
        let config = on_card(&[], card.clone()).unwrap();
        assert_eq!((config.basis.sources().profile_name.as_str(), config.card_class()), ("rtx-12gb", Some(profile::CardClass::Gb12)), "{card:?}");
    }
}

/// Spec #630 (GitHub #637): `rtx-12gb` gives the 27B the class's values at
/// configuration resolution, each one the profile's and so each one adapting:
/// one decode lane and its two host retained slots, the MTP head at the
/// window #628 measured, 131,072 tokens whose ladder steps 16,384 at a time,
/// a budget derived at 512M of headroom, a 512-token prefill chunk and solo
/// width, vision on in host memory at 4,096 tokens. Flash-Next resolves
/// under it with none of them, the 27B's alone passed over.
#[test]
fn the_rtx_12gb_profile_serves_the_27b_on_one_lane_drafting_with_mtp() {
    use crate::adaptation::{contexts, Adaptable, Ladder};
    let rtx12 = on_total(&[], 11.9).unwrap();
    let s27 = rtx12.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(s27.max_context, 131_072);
    assert_eq!(s27.decode_lanes, Some(1));
    assert_eq!(s27.retained_host_slots, 2, "two per lane");
    assert_eq!(s27.speculation, Some(mtp(QWEN38_MTP_DEFAULT_DRAFT_TOKENS)), "the head at its measured window");
    assert!(!s27.speculation_off);
    assert_eq!(s27.vram, VramMode::Derived { headroom_bytes: 512 << 20 });
    assert_eq!((s27.prefill_chunk, s27.prefill_chunk_solo), (512, SoloWidth::Tokens(512)));
    assert!(s27.settings().vision.enabled, "vision is on, explicitly");
    assert_eq!(s27.vision.map(|v| (v.residency(), v.max_tokens())), Some((VisionResidency::Host, 4096)));
    assert_eq!(s27.adapt_ladder(), Ladder { context_step: 16_384, spare_tokens: DEFAULT_ADAPT_SPARE_TOKENS });
    assert_eq!(
        contexts(s27.max_context, s27.adapt_ladder().context_step),
        [131_072, 114_688, 98_304, 81_920, 65_536, 49_152, 32_768, 16_384],
        "the ladder it walks"
    );
    assert_eq!(s27.adaptable(), Adaptable::ALL, "every value the profile's or a default, so every one adapts");
    let shape = crate::runtime::EngineShape::from(&s27);
    assert_eq!((shape.adapt_ladder.context_step, shape.solo_width()), (16_384, 512), "the load's shape carries them");
    // Every other class keeps the 65,536-token step.
    for profile in ["rtx-16gb", "rtx-24gb", "rtx5090", "rtxpro6000", "dgx-spark"] {
        assert_eq!(config(&["--profile", profile]).adapt_ladder(), Ladder::default(), "{profile}");
    }
    // Flash-Next starts under it with nothing of the 27B's, the step passed
    // over rather than refused.
    let flash = rtx12.for_family(ModelFamily::FlashNext).expect("Flash-Next resolves under the 27B's profile");
    assert_eq!((flash.decode_lanes, flash.speculation.is_none(), flash.vision.is_none()), (None, true, true));
    assert_eq!(flash.vram, VramMode::Derived { headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES });
}

/// Spec #630 (GitHub #637): a derived budget under `rtx-12gb` is the memory
/// free at the start less 512M, as the VRAM plan computes it.
#[test]
fn under_rtx_12gb_a_derived_budget_is_the_free_memory_less_512m() {
    use ignis_core::{KvFormat, KvGeometry, Residency, VramLines};
    let s27 = on_total(&[], 11.9).unwrap().for_family(ModelFamily::Qwen38_27b).unwrap();
    let free: u64 = 11_500_000_000;
    let page = KvFormat::HqE8_2b.page_bytes(KvGeometry::qwen38_27b());
    let arena = move |pages: u32| u64::from(pages) * page;
    let plan = ignis_core::plan_vram(&ignis_core::VramRequest {
        mode: s27.vram,
        free_at_start_bytes: free,
        lines: VramLines { weights: 1 << 30, ..VramLines::default() },
        kv_page_bytes: page,
        max_context_tokens: s27.max_context,
        retained_slots: s27.retained_host_slots,
        holder_pages: 0,
        kv_pool: None,
        residency: Residency::Resident,
        embedding_pool_named: false,
        kv_arena_bytes: &arena,
        can_page: true,
    })
    .expect("fits");
    assert_eq!(plan.budget_bytes, free - 536_870_912, "512M is 512 MiB");
}

/// Spec #630 (GitHub #637): every value of `rtx-12gb` is a default the
/// operator overrides, and what the class does not default to stays
/// selectable: two lanes, a 256-token chunk (the solo width named with it,
/// or the profile's 512 sizes the scratch), DFlash2 at the profile's window,
/// another step, another headroom, an explicit budget.
#[test]
fn under_rtx_12gb_the_operator_overrides_every_value() {
    use crate::adaptation::Ladder;
    let s27 = |flags: &[&str]| {
        let mut all = vec!["--profile", "rtx-12gb"];
        all.extend_from_slice(flags);
        config(&all).for_family(ModelFamily::Qwen38_27b).unwrap()
    };
    let two = s27(&["--spec-decode-lanes", "2"]);
    assert_eq!((two.decode_lanes, two.retained_host_slots), (Some(2), 4));
    assert!(!two.adaptable().decode_lanes, "the operator's lanes never adapt");
    let narrow = s27(&["--model-prefill-chunk", "256", "--model-prefill-chunk-solo", "256"]);
    assert_eq!((narrow.prefill_chunk, crate::runtime::EngineShape::from(&narrow).solo_width()), (256, 256));
    let chunk_alone = s27(&["--model-prefill-chunk", "256"]);
    assert_eq!((chunk_alone.prefill_chunk, crate::runtime::EngineShape::from(&chunk_alone).solo_width()), (256, 512), "the profile's solo width stays");
    let dflash2 = |window| {
        Speculation::new(SpeculativeBackend::Dflash2, window).unwrap().with_draft_rule(DraftRule::Sampled, DrafterSampling::default())
    };
    // DFlash2 names its window, as everywhere; named for the 27B alone, it
    // takes the profile's.
    assert_eq!(s27(&["--spec-backend", "dflash2", "--spec-draft-tokens", "7"]).speculation, Some(dflash2(7)));
    assert_eq!(s27(&["--qwen38-spec-backend", "dflash2"]).speculation, Some(dflash2(7)), "DFlash2 at the profile's window");
    assert_eq!(s27(&["--spec-backend", "dflash2", "--spec-draft-tokens", "4"]).speculation, Some(dflash2(4)));
    assert_eq!(s27(&["--qwen38-spec-draft-tokens", "3"]).speculation, Some(mtp(3)), "the head at the operator's window");
    let off = s27(&["--spec-backend", "off"]);
    assert!(off.speculation.is_none() && off.speculation_off);
    assert_eq!(s27(&["--model-max-context", "98304"]).max_context, 98_304);
    assert_eq!(s27(&["--model-adapt-context-step", "65536"]).adapt_ladder(), Ladder::default());
    assert_eq!(s27(&["--vram-headroom-bytes", "1G"]).vram, VramMode::Derived { headroom_bytes: 1 << 30 });
    assert_eq!(
        s27(&["--vram-budget-bytes", "12884901888"]).vram,
        VramMode::Explicit { budget_bytes: 12 << 30, allow_oversubscription: false },
        "the 12 GiB budget the class is simulated in"
    );
    let text = s27(&["--vision-enabled", "false"]);
    assert!(text.vision.is_none());
}

/// A total of no class refuses the start, naming the total and `--profile`
/// and the profiles there are.
#[test]
fn auto_refuses_a_card_of_no_class_naming_profile() {
    for gib in [44.0, 48.0] {
        let err = on_total(&[], gib).unwrap_err().0;
        assert!(err.contains(&format!("{gib:.1} GiB")), "{err}");
        assert!(err.contains("--profile") && err.contains("rtx5090") && err.contains("rtx-16gb"), "{err}");
    }
    let unreadable = on_card(&[], profile::Card::Unreadable("NVML is not installed".to_owned())).unwrap_err().0;
    assert!(unreadable.contains("--profile") && unreadable.contains("total"), "{unreadable}");
    assert!(unreadable.contains("NVML is not installed"), "the reason NVML failed is in the refusal: {unreadable}");
}

/// A build with no card (the mock engine, CI on Linux) resolves as `none`
/// would: the hardcoded defaults, said so by the profile's name.
#[test]
fn auto_with_no_card_resolves_as_none() {
    let absent = on_card(&[], profile::Card::Absent).unwrap();
    let none = on_card(&["--profile", "none"], profile::Card::Absent).unwrap();
    assert_eq!(absent.basis.sources().profile_name, "none");
    assert_eq!(absent.settings(), none.settings());
    assert_eq!(absent.card_class(), None);
}

/// A named profile always wins, `none` included, and no refusal of an odd
/// card reaches it; the total is read for the catalog's sake at a start.
#[test]
fn a_named_profile_beats_auto_whatever_the_card() {
    let flag = on_total(&["--profile", "rtxpro6000"], 48.0).unwrap();
    assert_eq!(flag.basis.sources().profile_name, "rtxpro6000");
    assert!(!flag.basis.sources().profile_auto);
    assert_eq!(flag.card_class(), None, "48 GiB is no class; the named profile still starts");
    assert_eq!(on_total(&["--profile", "none"], 31.8).unwrap().basis.sources().profile_name, "none");
    let env = |key: &str| (key == "IGNIS_PROFILE").then(|| "rtx50-16gb".to_owned());
    let from_env = resolve_on(&[], env, &file::NoFiles, &|| profile::Card::blackwell(profile::RTX_5090_TOTAL_BYTES)).map(expect_config).unwrap();
    assert_eq!(from_env.basis.sources().profile_name, "rtx-16gb", "the old name resolves to the new");
    assert_eq!(from_env.card_class(), Some(profile::CardClass::Gb32), "the total read is the card's, not the profile's");
    let files = MemFiles::with(&[("c.yaml", "profile: none\n")]);
    let from_file = resolve_on(&args(&["--config", "c.yaml"]), no_env, &files, &|| profile::Card::blackwell(48 << 30)).map(expect_config).unwrap();
    assert_eq!(from_file.basis.sources().profile_name, "none");
    // A named profile reads no total for the choice: a probe that panics
    // is never called by `gather`.
    let parsed = source::parse_args(&args(&["--profile", "rtx5090"])).unwrap();
    gather(parsed, &no_env, &file::NoFiles, FileChoice::None, &|| panic!("a named profile reads no total")).unwrap();
}

/// AC 2's regression: on a 5090 `auto` resolves every field, for each
/// family, exactly as `--profile rtx5090` does.
#[test]
fn auto_on_a_5090_resolves_exactly_as_rtx5090_does() {
    let auto = on_card(&[], profile::Card::blackwell(profile::RTX_5090_TOTAL_BYTES)).unwrap();
    let named = config(&["--profile", "rtx5090"]);
    assert_eq!(auto.settings(), named.settings());
    for family in field::FAMILIES {
        let (a, n) = (auto.for_family(family).unwrap(), named.for_family(family).unwrap());
        assert_eq!(a.settings(), n.settings(), "{family:?}");
        assert_eq!(a.max_context, n.max_context, "{family:?}");
    }
    assert_eq!(auto.for_family(ModelFamily::Qwen38_27b).unwrap().max_context, 1_048_576);
}

// ── a card the kernels were not built for (GitHub #457) ─────────────────────

/// A card of `gib` named `name`, of compute capability `major.minor`, read by
/// a build whose kernels were compiled for `built_for`.
fn card_of(gib: f64, name: &str, (major, minor): (u32, u32), built_for: &str) -> profile::Card {
    profile::Card::Read(profile::CardReading {
        total: (gib * GIB_F) as u64,
        unified_memory: false,
        name: name.to_owned(),
        capability: arch::ComputeCapability::new(major, minor),
        built_for: arch::BuiltArchitectures::parse(built_for).unwrap(),
    })
}

/// A start on a card the build's kernels do not run on is refused before
/// anything loads, under `auto` and under a named profile alike, naming the
/// card, its compute capability and what the kernels run on: a 16 GB RTX 40
/// card, which `auto` would otherwise put in the 16 GB class, and an RTX 3090,
/// which it would put in the 24 GB class.
#[test]
fn a_start_on_a_card_the_kernels_were_not_built_for_is_refused_by_name() {
    for card in [
        card_of(15.9, "NVIDIA GeForce RTX 4080", (8, 9), "120a"),
        card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "120a"),
    ] {
        let name = card.reading().unwrap().name.clone();
        for flags in [&[][..], &["--profile", "rtx50-16gb"], &["--profile", "none"]] {
            let err = on_card(flags, card.clone()).unwrap_err().0;
            assert!(err.contains(&name), "{flags:?}: {err}");
            assert!(err.contains("compute capability 12.0 (RTX 50, RTX PRO), built for 120a;"), "{flags:?}: {err}");
            assert!(err.contains("built for 120a;") && !err.contains("#456"), "{flags:?}: {err}");
            assert!(err.ends_with("see https://gpillon.github.io/ignis/start/#what-it-runs-on"), "{flags:?}: {err}");
            assert!(!err.contains("card class"), "the card is refused before its class is asked: {err}");
        }
    }
    let ada = on_card(&[], card_of(15.9, "NVIDIA GeForce RTX 4080", (8, 9), "120a")).unwrap_err().0;
    assert!(ada.contains("NVIDIA GeForce RTX 4080 (8.9)"), "{ada}");
}

/// The same card under a build that covers it starts as any card of its
/// total does; a Blackwell card under the default build is unchanged.
#[test]
fn a_card_the_kernels_were_built_for_starts_as_before() {
    let ampere = on_card(&[], card_of(15.9, "NVIDIA RTX A4000", (8, 6), "86;120a")).unwrap();
    assert_eq!(ampere.basis.sources().profile_name, "rtx-16gb");
    assert_eq!(ampere.card_class(), Some(profile::CardClass::Gb16));
    let ada_on_ampere_build = on_card(&[], card_of(15.9, "NVIDIA GeForce RTX 4080", (8, 9), "86;120a")).unwrap();
    assert_eq!(ada_on_ampere_build.basis.sources().profile_name, "rtx-16gb", "8.6 machine code runs on 8.9");
    let blackwell = on_card(&[], card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "120a")).unwrap();
    assert_eq!(blackwell.settings(), config(&["--profile", "rtx5090"]).settings());
    assert_eq!(blackwell.card().map(|card| card.name.as_str()), Some("NVIDIA GeForce RTX 5090"));
}

/// The verbs that load nothing read the card as they always did: `config
/// print` resolves on it, `model list` and `model download` fit to its
/// class, and the mock build (no card) is unchanged.
#[test]
fn the_verbs_read_a_card_the_kernels_were_not_built_for_as_before() {
    let card = card_of(15.9, "NVIDIA GeForce RTX 4080", (8, 9), "120a");
    let print = resolve_on(&args(&["config", "print"]), no_env, &file::NoFiles, &|| card.clone()).unwrap();
    assert!(matches!(print, ConfigOutcome::Print(_)), "{print:?}");
    let list = resolve_on(&args(&["model", "list"]), no_env, &file::NoFiles, &|| card.clone()).unwrap();
    assert!(matches!(list, ConfigOutcome::Model(_)), "{list:?}");
    let download = resolve_on(&args(&["model", "download"]), no_env, &file::NoFiles, &|| card.clone()).unwrap();
    assert!(matches!(download, ConfigOutcome::Model(_)), "{download:?}");
    assert_eq!(profile::Card::Absent.refusal(), None);
    assert!(on_card(&[], profile::Card::Absent).is_ok());
}

/// GitHub #456, #515: on an Ampere card of a build for it, the 27B's prompt
/// attention left unset (or to a profile) runs the integer band, the 8-bit
/// band there (#515 made it the default; until then it was the FP16 band and
/// the integer band ran only when named), a named `fp16` stays the FP16 band,
/// and a named `fp8` runs the integer band; on a Blackwell card of the same
/// build nothing changes.
#[test]
fn the_prefill_attention_on_an_ampere_card_is_the_integer_band_unless_fp16_is_named() {
    let ampere = card_of(15.9, "NVIDIA RTX A4000", (8, 6), "86;120a");
    let on = |flags: &[&str], env: &'static [(&'static str, &'static str)]| {
        let env = move |key: &str| env.iter().find(|(name, _)| *name == key).map(|(_, value)| value.to_string());
        resolve_on(&args(flags), env, &file::NoFiles, &|| ampere.clone()).map(expect_config)
    };
    assert_eq!(on(&[], &[]).unwrap().prefill_attention, PrefillAttention::Int8);
    assert_eq!(on(&["--model-prefill-attention", "fp16"], &[]).unwrap().prefill_attention, PrefillAttention::Fp16);
    assert_eq!(on(&["--model-prefill-attention", "fp8"], &[]).unwrap().prefill_attention, PrefillAttention::Int8);
    assert_eq!(on(&[], &[("IGNIS_MODEL_PREFILL_ATTENTION", "fp8")]).unwrap().prefill_attention, PrefillAttention::Int8);
    let blackwell = card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "86;120a");
    let fp8 = on_card(&["--model-prefill-attention", "fp8"], blackwell.clone()).unwrap();
    assert_eq!(fp8.prefill_attention, PrefillAttention::Fp8);
    assert_eq!(on_card(&[], blackwell).unwrap().prefill_attention, PrefillAttention::Fp8);
}

/// GitHub #477: `GET /v1/config` and its origins report the band the load
/// runs. On an RTX 3090 (8.6) the field left to its default, or given by a
/// profile as `fp8`, reads `int8`, the integer band, with the card as its
/// origin (GitHub #515; it read `fp16` before); a named `fp16` keeps its own
/// origin; a named `fp8` reads `int8` and keeps its own origin. On an RTX 5090 (12.0), and
/// on a start that read no card, it reads `fp8` from the default, as before.
#[test]
fn the_config_reports_the_prefill_attention_band_the_card_runs() {
    use source::{Candidate, Source};
    let field = schema::field("model", "prefill_attention").unwrap();
    let report = |config: &Config| {
        let (shared, families) = file::resolutions(config);
        let (_, family) = families.iter().find(|(family, _)| *family == ModelFamily::Qwen38_27b).expect("the 27B resolves");
        let document = file::effective_document(config);
        let shown = document["model"]["qwen38"]["prefill_attention"].as_str().map(str::to_owned);
        (shared.origin("model", "prefill_attention").cloned(), family.origin("model", "prefill_attention").cloned(), shown)
    };
    let rtx3090 = card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a");
    let default = on_card(&["--profile", "none"], rtx3090.clone()).unwrap();
    let (shared, family, shown) = report(&default);
    assert_eq!(shown.as_deref(), Some("int8"));
    for origin in [shared.unwrap(), family.unwrap()] {
        assert_eq!(origin.source, Source::Card);
        assert_eq!(origin.spelling, "NVIDIA GeForce RTX 3090 (8.6)");
        assert!(!origin.source.explicit());
    }

    // A profile that gives `fp8` reads `int8` too, the card as origin.
    let mut sources = default.basis.sources().clone();
    sources.profile.set(field, None, Candidate { raw: "fp8".into(), spelling: "rtx-test".into() }).unwrap();
    let resolution = source::resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), source::Fit::Switch).unwrap();
    assert_eq!(resolution.settings.render()["model"]["prefill_attention"], "int8");
    assert_eq!(resolution.origin("model", "prefill_attention").unwrap().source, Source::Card);

    let named = on_card(&["--profile", "none", "--model-prefill-attention", "fp16"], rtx3090.clone()).unwrap();
    let (_, family, shown) = report(&named);
    assert_eq!((shown.as_deref(), family.unwrap().source), (Some("fp16"), Source::Flag));
    let named = on_card(&["--profile", "none", "--model-prefill-attention", "fp8"], rtx3090).unwrap();
    assert_eq!(named.prefill_attention, PrefillAttention::Int8);
    let (_, family, shown) = report(&named);
    assert_eq!((shown.as_deref(), family.unwrap().source), (Some("int8"), Source::Flag));

    let rtx5090 = card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "86;120a");
    let blackwell = on_card(&[], rtx5090).unwrap();
    let (shared, family, shown) = report(&blackwell);
    assert_eq!((shown.as_deref(), shared, family), (Some("fp8"), None, None));
    let unread = on_card(&[], profile::Card::Absent).unwrap();
    let (shared, family, shown) = report(&unread);
    assert_eq!((shown.as_deref(), shared, family), (Some("fp8"), None, None));
}

/// Spec #503 (GitHub #505, #509, #510): the prefill route and the integer
/// band, named by every source, on an 8.x and a 12.x capability, the build
/// carrying both routes: a named `int8` runs on either card for the dense
/// prefill and for the integer band; a profile's dense prefill runs on 8.x and
/// falls back to the fused one on 12.x, the card as its origin, and a profile's
/// integer band runs on 8.x alone; `fp16` runs everywhere. On 12.x nothing is
/// `int8` by default; on 8.x both are (GitHub #515, the next test).
#[test]
fn a_named_dense_prefill_and_a_named_integer_band_run_and_a_profiles_follows_the_card() {
    use source::{Candidate, Source};
    let cards = [
        ("8.x", card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a")),
        ("12.x", card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "86;120a")),
    ];
    for (generation, card) in cards {
        let on = |flags: &[&str], env: &'static [(&'static str, &'static str)], files: &MemFiles| {
            let env = move |key: &str| env.iter().find(|(name, _)| *name == key).map(|(_, value)| value.to_string());
            resolve_on(&args(flags), env, files, &|| card.clone()).map(expect_config)
        };
        let no_files = MemFiles::default();
        let file = |text: &str| MemFiles::with(&[("c.yaml", text)]);

        // The defaults: the fused prefill on 12.x, the dense one on 8.x
        // (GitHub #515); `fp16` is accepted from every source.
        let default = on(&[], &[], &no_files).unwrap();
        let default_linear = if generation == "8.x" { PrefillLinear::Int8 } else { PrefillLinear::Fp16 };
        assert_eq!(default.prefill_linear, default_linear, "{generation}");
        let fp16 = on(&["--model-prefill-linear", "fp16"], &[], &no_files).unwrap();
        assert_eq!(fp16.prefill_linear, PrefillLinear::Fp16, "{generation}");
        let env = on(&[], &[("IGNIS_MODEL_PREFILL_LINEAR", "FP16")], &no_files).unwrap();
        assert_eq!(env.prefill_linear, PrefillLinear::Fp16, "{generation}");
        let from_file = on(&["--config", "c.yaml"], &[], &file("model:
  prefill_linear: fp16
  prefill_attention: fp16
")).unwrap();
        assert_eq!((from_file.prefill_linear, from_file.prefill_attention), (PrefillLinear::Fp16, PrefillAttention::Fp16), "{generation}");

        // Named `int8` runs the dense prefill, from every source, on either card.
        let flag = on(&["--model-prefill-linear", "int8"], &[], &no_files).unwrap();
        assert_eq!(flag.prefill_linear, PrefillLinear::Int8, "{generation}");
        let env = on(&[], &[("IGNIS_MODEL_PREFILL_LINEAR", "int8")], &no_files).unwrap();
        assert_eq!(env.prefill_linear, PrefillLinear::Int8, "{generation}");
        let text = on(&["--config", "c.yaml"], &[], &file("model:
  prefill_linear: int8
")).unwrap();
        assert_eq!(text.prefill_linear, PrefillLinear::Int8, "{generation}");
        // A named integer band runs, from every source.
        let flag = on(&["--model-prefill-attention", "int8"], &[], &no_files).unwrap();
        let env = on(&[], &[("IGNIS_MODEL_PREFILL_ATTENTION", "INT8")], &no_files).unwrap();
        let text = on(&["--config", "c.yaml"], &[], &file("model:
  prefill_attention: int8
")).unwrap();
        for named in [flag, env, text] {
            assert_eq!(named.prefill_attention, PrefillAttention::Int8, "{generation}");
        }

        // `8bit` and `fp8` name the same band: the integer one on 8.x, and
        // today's FP8 band on 12.x.
        for spelling in ["8bit", "fp8"] {
            let named = on(&["--model-prefill-attention", spelling], &[], &no_files).unwrap();
            let band = if generation == "8.x" { PrefillAttention::Int8 } else { PrefillAttention::Fp8 };
            assert_eq!(named.prefill_attention, band, "{spelling} on {generation}");
        }

        // A profile's dense prefill runs on 8.x and falls back to the fused
        // one on 12.x, the card as its origin; its integer band runs on 8.x,
        // its own origin kept, and is the FP8 band on 12.x, the card's decision.
        let profile = on(&["--profile", "none"], &[], &no_files).unwrap();
        let mut sources = profile.basis.sources().clone();
        for (name, raw) in [("prefill_linear", "int8"), ("prefill_attention", "int8")] {
            let field = schema::field("model", name).unwrap();
            sources.profile.set(field, None, Candidate { raw: raw.into(), spelling: "rtx-test".into() }).unwrap();
        }
        let resolution = source::resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), source::Fit::Switch).unwrap();
        let shown = resolution.settings.render();
        let (attention, attention_source) = if generation == "8.x" { ("int8", Source::Profile) } else { ("fp8", Source::Card) };
        let linear = if generation == "8.x" { "int8" } else { "fp16" };
        assert_eq!((&shown["model"]["prefill_linear"], &shown["model"]["prefill_attention"]), (&linear.into(), &attention.into()), "{generation}");
        let origin = resolution.origin("model", "prefill_attention").unwrap();
        assert_eq!(origin.source, attention_source, "{generation} prefill_attention");
        assert!(!origin.source.explicit());
        let origin = resolution.origin("model", "prefill_linear").unwrap();
        assert_eq!(origin.source == Source::Card, generation == "12.x", "{generation} prefill_linear: {:?}", origin.source);
        assert!(!origin.source.explicit());
    }
}

/// Spec #503, GitHub #515: on an 8.x capability a load that names neither
/// `prefill_linear` nor `prefill_attention` runs the dense prefill and the
/// integer band, and the effective document and origins (what `GET /v1/config`
/// reports) show both with the card as source; `fp16` for either, named, keeps
/// the fused prefill or the FP16 band with its own source. On 12.x nothing
/// changes: the fused prefill and the FP8 band, no card origin.
#[test]
fn an_8x_card_runs_the_dense_prefill_and_the_integer_band_unless_fp16_is_named() {
    use source::Source;
    let report = |config: &Config| {
        let (shared, families) = file::resolutions(config);
        let (_, family) = families.iter().find(|(family, _)| *family == ModelFamily::Qwen38_27b).expect("the 27B resolves");
        let document = file::effective_document(config);
        let model = &document["model"]["qwen38"];
        let shown = |name: &str| model[name].as_str().map(str::to_owned);
        let source = |name: &str| family.origin("model", name).map(|origin| origin.source);
        let shared_source = |name: &str| shared.origin("model", name).map(|origin| origin.source);
        (
            (shown("prefill_linear"), shown("prefill_attention")),
            (source("prefill_linear"), source("prefill_attention")),
            (shared_source("prefill_linear"), shared_source("prefill_attention")),
        )
    };
    for (name, capability) in [("NVIDIA GeForce RTX 3090", (8, 6)), ("NVIDIA GeForce RTX 4090", (8, 9))] {
        let card = card_of(24.0, name, capability, "86;120a");
        for flags in [&[][..], &["--profile", "none"][..]] {
            let config = on_card(flags, card.clone()).unwrap();
            assert_eq!((config.prefill_linear, config.prefill_attention), (PrefillLinear::Int8, PrefillAttention::Int8), "{name}");
            let (shown, family, shared) = report(&config);
            assert_eq!((shown.0.as_deref(), shown.1.as_deref()), (Some("int8"), Some("int8")), "{name}");
            assert_eq!(family, (Some(Source::Card), Some(Source::Card)), "{name}");
            assert_eq!(shared, (Some(Source::Card), Some(Source::Card)), "{name}");
        }
        let fused = on_card(&["--model-prefill-linear", "fp16", "--model-prefill-attention", "fp16"], card.clone()).unwrap();
        assert_eq!((fused.prefill_linear, fused.prefill_attention), (PrefillLinear::Fp16, PrefillAttention::Fp16), "{name}");
        let (shown, family, _) = report(&fused);
        assert_eq!((shown.0.as_deref(), shown.1.as_deref()), (Some("fp16"), Some("fp16")), "{name}");
        assert_eq!(family, (Some(Source::Flag), Some(Source::Flag)), "{name}");
    }
    let blackwell = on_card(&[], card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "86;120a")).unwrap();
    assert_eq!((blackwell.prefill_linear, blackwell.prefill_attention), (PrefillLinear::Fp16, PrefillAttention::Fp8));
    let (shown, family, shared) = report(&blackwell);
    assert_eq!((shown.0.as_deref(), shown.1.as_deref()), (Some("fp16"), Some("fp8")));
    assert_eq!((family, shared), ((None, None), (None, None)));
}

/// Spec #503's fallback rule (GitHub #456; the review of #515): only a field
/// left to its hardcoded default takes the card's own route. A profile's
/// value is kept where the card runs it, so a profile's `fp16` stays the fused
/// prefill and the FP16 band on an 8.x card as on a 12.x one, its origin the
/// profile, through the config built from it as well as the resolution; a
/// named `fp16` stays, from the flag, the environment or a file. Left unset,
/// an 8.x card runs the dense prefill and the integer band, and a 12.x card
/// the fused prefill and the FP8 band.
#[test]
fn only_a_default_takes_the_cards_prefill_route_and_a_profiles_fp16_stays() {
    use source::{Candidate, Source};
    let cards = [
        ("8.x", card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a")),
        ("12.x", card_of(31.8, "NVIDIA GeForce RTX 5090", (12, 0), "86;120a")),
    ];
    let fp16 = (PrefillLinear::Fp16, PrefillAttention::Fp16);
    for (generation, card) in cards {
        let run = |flags: &[&str], env: &'static [(&'static str, &'static str)], files: &MemFiles| {
            let env = move |key: &str| env.iter().find(|(name, _)| *name == key).map(|(_, value)| value.to_string());
            resolve_on(&args(flags), env, files, &|| card.clone()).map(expect_config).unwrap()
        };
        let routes = |config: &Config| (config.prefill_linear, config.prefill_attention);
        let no_files = MemFiles::default();

        let default = run(&["--profile", "none"], &[], &no_files);
        let card_route = if generation == "8.x" {
            (PrefillLinear::Int8, PrefillAttention::Int8)
        } else {
            (PrefillLinear::Fp16, PrefillAttention::Fp8)
        };
        assert_eq!(routes(&default), card_route, "{generation}: the default");

        let flag = run(&["--model-prefill-linear", "fp16", "--model-prefill-attention", "fp16"], &[], &no_files);
        let env = run(&[], &[("IGNIS_MODEL_PREFILL_LINEAR", "fp16"), ("IGNIS_MODEL_PREFILL_ATTENTION", "fp16")], &no_files);
        let file = MemFiles::with(&[("c.yaml", "model:\n  prefill_linear: fp16\n  prefill_attention: fp16\n")]);
        let file = run(&["--config", "c.yaml"], &[], &file);
        for (source, config) in [("flag", flag), ("env", env), ("file", file)] {
            assert_eq!(routes(&config), fp16, "{generation}: `fp16` named by the {source}");
        }

        let mut sources = default.basis.sources().clone();
        for name in ["prefill_linear", "prefill_attention"] {
            let field = schema::field("model", name).unwrap();
            sources.profile.set(field, None, Candidate { raw: "fp16".into(), spelling: "rtx-test".into() }).unwrap();
        }
        let resolution = source::resolve_settings(&sources, Some(ModelFamily::Qwen38_27b), source::Fit::Switch).unwrap();
        let shown = resolution.settings.render();
        assert_eq!(
            (&shown["model"]["prefill_linear"], &shown["model"]["prefill_attention"]),
            (&"fp16".into(), &"fp16".into()),
            "{generation}: a profile's `fp16`"
        );
        for name in ["prefill_linear", "prefill_attention"] {
            assert_eq!(resolution.origin("model", name).unwrap().source, Source::Profile, "{generation}: {name}'s origin");
        }
        let profiled = Config::from_sources(sources).unwrap().for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!(routes(&profiled), fp16, "{generation}: the config a profile's `fp16` builds");
    }
}

/// `rtx50-16gb` for the 27B: the values the spec derives, and Flash-Next
/// started under it resolves without refusal.
#[test]
fn the_rtx50_16gb_profile_serves_the_27b_with_vision_on_and_flash_next_starts_under_it() {
    let config = on_total(&[], 15.9).unwrap();
    let s27 = config.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(s27.max_context, 262_144);
    assert!(s27.settings().vision.enabled, "vision is on, explicitly");
    assert_eq!(s27.settings().vision.max_tokens, 4096, "the profile's envelope");
    assert_eq!(s27.vision.map(|v| v.residency()), Some(VisionResidency::Host));
    assert_eq!(s27.vram, VramMode::Derived { headroom_bytes: 1200 << 20 });
    assert_eq!(s27.settings().model.prefill_chunk, DEFAULT_PREFILL_CHUNK, "unset: 1,024");
    assert!(s27.speculation.is_some(), "DFlash2 is on");
    assert_eq!(s27.settings().spec.draft_tokens, Some(7));
    // ADR 0063: two lanes, their four default host retained slots, and the
    // head left to `auto`, which is the full head.
    assert_eq!(s27.decode_lanes, Some(2));
    assert_eq!(s27.retained_host_slots, 4, "two per lane");
    assert_eq!(s27.settings().spec.draft_head, Some(ProposalHeadSetting::Auto));
    assert_eq!(s27.speculation.map(|s| s.proposal_head()), Some(ProposalHead::Full));
    assert_eq!(s27.adaptable(), crate::adaptation::Adaptable::ALL, "every value the profile's, so every one adapts");
    let flash = config.for_family(ModelFamily::FlashNext).expect("Flash-Next starts under the 27B's profile");
    assert_eq!(flash.decode_lanes, None, "the 27B's lanes are its own section's");
}

/// GitHub #480: `--profile auto` picks `rtx-24gb` on an RTX 3090 (24 GiB,
/// compute capability 8.6, under a build for it) and on a 24 GB Blackwell
/// card (12.0), named by what it resolved to.
#[test]
fn auto_picks_rtx_24gb_on_an_rtx_3090_and_on_a_24gb_blackwell_card() {
    for card in [card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a"), profile::Card::blackwell(24 << 30)] {
        let config = on_card(&[], card.clone()).unwrap();
        assert_eq!(config.basis.sources().profile_name, "rtx-24gb", "{card:?}");
        assert!(config.basis.sources().profile_auto);
        assert_eq!(config.card_class(), Some(profile::CardClass::Gb24));
        assert_eq!(config.for_family(ModelFamily::Qwen38_27b).unwrap().max_context, 1_048_576, "{card:?}");
    }
}

/// GitHub #480: `rtx-24gb` gives the 27B the RTX 5090 profile's 27B values at
/// the context measured for the 24 GB class, 1,048,576 tokens (YaRN at 4
/// under `auto` rope scaling): headroom 1200M, a 2,048-token chunk, DFlash2
/// at 7 under `aggregate` (the 5090's 15 since GitHub #696 and its `mixed`
/// since GitHub #722 are that card's measurements alone),
/// vision on in host RAM at the default envelope, the default lanes and
/// head, every one a value the load adapts. Flash-Next resolves under it with
/// nothing of its own.
#[test]
fn the_rtx_24gb_profile_serves_the_27b_with_the_5090s_values_at_the_measured_context() {
    let rtx24 = on_card(&[], profile::Card::blackwell(24 << 30)).unwrap();
    let s27 = rtx24.for_family(ModelFamily::Qwen38_27b).unwrap();
    assert_eq!(s27.max_context, 1_048_576);
    assert!(s27.settings().model.rope_scaling.is_auto() && s27.rope_scaling.is_yarn());
    assert_eq!(s27.rope_scaling.factor(), 4.0, "1,048,576 / 262,144");
    assert!(s27.settings().vision.enabled, "vision is on, explicitly");
    assert_eq!(s27.settings().vision.max_tokens, DEFAULT_VISION_MAX_TOKENS, "the default envelope, as on the 5090");
    assert_eq!(s27.vision.map(|v| v.residency()), Some(VisionResidency::Host));
    assert_eq!(s27.vram, VramMode::Derived { headroom_bytes: 1200 << 20 });
    assert_eq!(s27.settings().model.prefill_chunk, 2048);
    assert!(s27.speculation.is_some(), "DFlash2 is on");
    assert_eq!(s27.settings().spec.draft_tokens, Some(7));
    assert_eq!(s27.decode_lanes, None, "the 27B's default lanes");
    assert_eq!(s27.settings().spec.draft_head, None, "the drafter's head at its default");
    assert_eq!(s27.adaptable(), crate::adaptation::Adaptable::ALL, "every value the profile's or a default, so every one adapts");

    // The 5090 profile's 27B values, the context, (GitHub #508) the device
    // retained slots, (GitHub #696) the draft window and (GitHub #722) the
    // shape policy apart: the 5090 drafts 15 under `mixed`, this class 7
    // under `aggregate`.
    let rtx5090 = config(&["--profile", "rtx5090"]);
    let mut want = rtx5090.for_family(ModelFamily::Qwen38_27b).unwrap().settings().clone();
    assert_eq!((want.spec.draft_tokens, want.spec.shape_policy), (Some(15), ignis_core::ShapePolicy::Mixed));
    want.spec.draft_tokens = Some(7);
    want.spec.shape_policy = ignis_core::ShapePolicy::Aggregate;
    want.model.max_context = 1_048_576;
    want.reuse.retained_device = Some(profile::RTX_24GB_RETAINED_DEVICE_SLOTS);
    // GitHub #489: and the solo width pinned to the chunk.
    want.model.prefill_chunk_solo = SoloWidth::Tokens(2048);
    assert_eq!(s27.settings(), &want);

    let flash = rtx24.for_family(ModelFamily::FlashNext).expect("Flash-Next resolves under the 27B's profile");
    assert_eq!(flash.prefill_chunk, 4096, "its section's one value (GitHub #526)");
    assert_eq!(flash.decode_lanes, None, "its own default lanes");
    assert_eq!(flash.settings().vram.pinned_expert_bytes, 0, "no pinned hot set");
    assert!(flash.speculation.is_none());
}

/// GitHub #862: on a 24 GB card of every generation the release builds for
/// (an RTX 3090, an RTX 4090 on the `86` build, a 24 GB Blackwell card),
/// `--profile auto` starts Qwen4-35B-A3B on `rtx-24gb` at 1,048,576 tokens
/// with the RTX 5090 profile's other Qwen4 values (8 lanes, a 2,048-token
/// chunk, its MTP head at 7 drafts at costs of 0.2 (GitHub #972), vision on
/// in host RAM, no pinned experts, the whole n-gram table), its DFlash2 round
/// costs apart: the 5090's are that card's alone, so the class prices them
/// linearly. And the start
/// #811's command makes of the simulation (its own flags, then the words
/// that name the class) is that load under the 24 GiB budget, the
/// comparison's vision off.
#[test]
fn qwen4_35b_a3b_runs_at_1048576_tokens_on_a_24gb_card_of_every_generation() {
    use ignis_core::speculation::DraftRoundCosts;
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let head = Some(drawn_mtp(7));
    let rtx5090 = config(&["--profile", "rtx5090"]).for_family(qwen4).unwrap();
    assert_eq!(rtx5090.draft_round_costs, DraftRoundCosts::Rtx5090);
    for card in [
        card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a"),
        card_of(24.0, "NVIDIA GeForce RTX 4090", (8, 9), "86;120a"),
        profile::Card::blackwell(24 << 30),
    ] {
        let started = on_card(&[], card.clone()).unwrap();
        assert_eq!(started.basis.sources().profile_name, "rtx-24gb", "{card:?}");
        let fitted = started.for_family(qwen4).unwrap_or_else(|e| panic!("{card:?}: {e}"));
        // GitHub #986: a row budget of 32 where a round past 8 rows runs in one launch a product.
        let wide = arch::wide_rounds(card.reading(), false);
        let rows = wide.then_some(32);
        assert_eq!((fitted.max_context, fitted.prefill_chunk, fitted.decode_lanes, fitted.draft_rows), (1_048_576, 2048, Some(8), rows), "{card:?}");
        assert_eq!((fitted.speculation, fitted.draft_round_costs), (head, DraftRoundCosts::Linear), "{card:?}");
        assert_eq!((fitted.draft_column_cost, fitted.draft_step_cost), (200, 73), "{card:?}: GitHub #972's column cost, #986's step");
        assert_eq!(fitted.vision.map(|v| v.residency()), Some(VisionResidency::Host), "{card:?}");
        assert_eq!(fitted.vram, VramMode::Derived { headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES }, "{card:?}");
        assert_eq!(
            (fitted.max_context, fitted.prefill_chunk, fitted.decode_lanes, fitted.speculation),
            (rtx5090.max_context, rtx5090.prefill_chunk, rtx5090.decode_lanes, rtx5090.speculation),
            "the 5090's: {card:?}"
        );
        assert_eq!(
            (fitted.vision, fitted.settings().vram.pinned_expert_bytes, fitted.ngram_hot_bytes, fitted.vram),
            (rtx5090.vision, rtx5090.settings().vram.pinned_expert_bytes, rtx5090.ngram_hot_bytes, rtx5090.vram),
            "the 5090's: {card:?}"
        );
    }

    // #811's start of its `mtp` arm (`ignis_bench::qwen4_compare::launch_args`),
    // then the words the owed run adds to its build.
    let simulated = config(&[
        "--profile", "rtx5090", "--model-max-context", "262144", "--model-kv-format", "hq-e8-2b", "--model-prefill-chunk", "2048",
        "--model-prefill-chunk-solo", "2048", "--spec-decode-lanes", "8", "--spec-backend", "mtp", "--vision-enabled", "false",
        "--ngram-hot-bytes", "auto", "--server-request-timeout", "0", "--server-stream-timeout", "0", "--spec-draft-tokens", "7",
        "--profile", "rtx-24gb", "--vram-budget-bytes", "25769803776", "--model-max-context", "1048576",
    ]);
    assert_eq!(simulated.basis.sources().profile_name, "rtx-24gb", "the last profile named");
    let fitted = simulated.for_family(qwen4).unwrap();
    assert_eq!(fitted.vram, VramMode::Explicit { budget_bytes: profile::RTX_24GB_SIMULATED_BUDGET_BYTES, allow_oversubscription: false });
    assert_eq!((fitted.max_context, fitted.prefill_chunk, fitted.decode_lanes), (1_048_576, 2048, Some(8)));
    assert_eq!((fitted.speculation, fitted.vision, fitted.draft_round_costs), (head, None, DraftRoundCosts::Linear));
}

/// GitHub #863: on a 16 or 12 GB card of every generation the release builds
/// for (an Ampere, an Ada and a Blackwell card of each), `--profile auto`
/// starts Qwen4-35B-A3B on its class's profile at the class's context,
/// 524,288 or 262,144 tokens, kept whatever its experts cost
/// (`vram.context_priority` 100), on 4 lanes, its MTP head at 7 drafts, a row
/// budget of 8 and costs of 0.2 (GitHub #972, measured on a rented RTX 5070 Ti
/// and RTX 3060), vision on in host RAM at the class's 4,096-token envelope and
/// the LRU past every expert: on 16 GB a 2,048-token prompt chunk and the pool
/// the plan sizes; on 12 GB a 4,096-token chunk alone or beside others, a KV
/// pool of one full sequence and a page a host slot, and 512 MiB of headroom.
/// GitHub #935, #946: on 16 GB the solo width is `auto`, its widths 16,384,
/// 12,288, 8,192 and 4,096, each read adapting within the default 2 s wait
/// bound, #935's 200 percent its fallback; on 12 GB it is named at the
/// 4,096-token chunk, until a wider one's wait and loan there are measured.
/// And the start #811's command makes of each simulation (its own flags, then
/// the words that name the class) is that load under the class's whole memory.
#[test]
fn qwen4_35b_a3b_runs_offloaded_on_16_and_12gb_cards_of_every_generation() {
    use crate::adaptation::SoloCandidates;
    use ignis_core::residency::ExpertSplit;
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let head = Some(drawn_mtp(7));
    let one_sequence = Some(ignis_core::KvPoolSize::Tokens(262_144 + 8 * 64));
    // The chunk, the solo width, its fallback, its wait bound and the widths the load tries.
    let classes = [
        (
            "rtx-16gb",
            16.0,
            524_288,
            (2048, SoloWidth::Auto, 200, 2000, SoloCandidates::Auto(vec![16_384, 12_288, 8192, 4096])),
            None,
            DEFAULT_VRAM_HEADROOM_BYTES,
            profile::RTX_16GB_SIMULATED_BUDGET_BYTES,
        ),
        (
            "rtx-12gb",
            12.0,
            262_144,
            (4096, SoloWidth::Tokens(4096), 200, 2000, SoloCandidates::Named(4096)),
            one_sequence,
            512 << 20,
            profile::RTX_12GB_SIMULATED_BUDGET_BYTES,
        ),
    ];
    for (name, gib, context, (chunk, solo, fallback, wait_ms, widths), kv_pool, headroom_bytes, budget) in classes {
        for card in [
            card_of(gib, "NVIDIA RTX (Ampere)", (8, 6), "86;120a"),
            card_of(gib, "NVIDIA GeForce RTX (Ada)", (8, 9), "86;120a"),
            profile::Card::blackwell((gib * GIB_F) as u64),
        ] {
            let started = on_card(&[], card.clone()).unwrap();
            assert_eq!(started.basis.sources().profile_name, name, "{card:?}");
            let fitted = started.for_family(qwen4).unwrap_or_else(|e| panic!("{card:?}: {e}"));
            assert_eq!(
                (fitted.max_context, (fitted.prefill_chunk, fitted.prefill_chunk_solo), fitted.decode_lanes, fitted.draft_rows, fitted.speculation),
                (context, (chunk, solo), Some(4), Some(8), head),
                "{card:?}"
            );
            assert_eq!((fitted.draft_column_cost, fitted.draft_step_cost), (200, 73), "{card:?}: GitHub #972's column cost, #986's step");
            assert_eq!((fitted.prefill_chunk_solo_wait, fitted.prefill_solo_wait_ms), (fallback, wait_ms), "{card:?}");
            let shape = crate::runtime::EngineShape::from(&fitted).for_family(qwen4);
            assert_eq!(shape.solo_widths(qwen4), widths, "{card:?}: the widths the load tries");
            // Flash-Next's `auto` stays its prefill chunk on the class (#526 parked).
            let flash = started.for_family(ModelFamily::FlashNext).expect("Flash-Next resolves under the class's profile");
            let flash_shape = crate::runtime::EngineShape::from(&flash).for_family(ModelFamily::FlashNext);
            assert_eq!(flash_shape.solo_widths(ModelFamily::FlashNext), SoloCandidates::Auto(vec![]), "{card:?}: Flash-Next");
            assert_eq!(flash_shape.solo_width(), flash.prefill_chunk, "{card:?}: Flash-Next's one width");
            assert_eq!(fitted.kv_pool, kv_pool, "{card:?}");
            assert_eq!(fitted.settings().vram.context_priority, 100, "{card:?}: the context kept, the experts pay");
            assert_eq!(fitted.expert_split, ExpertSplit::Lru(12 << 30), "{card:?}: #855's LRU, past every expert");
            assert_eq!(fitted.vision.map(|v| (v.residency(), v.max_tokens())), Some((VisionResidency::Host, 4096)), "{card:?}");
            assert_eq!(fitted.vram, VramMode::Derived { headroom_bytes }, "{card:?}");
        }

        // #811's start of the class's arm (`ignis_bench::qwen4_compare::launch_args`:
        // `mtp:rows=8`, each class's drafter), then the words the run adds to
        // each build of the simulation.
        let (budget_word, context_word) = (budget.to_string(), context.to_string());
        let mut flags = vec![
            "--profile", "rtx5090", "--model-max-context", "262144", "--model-kv-format", "hq-e8-2b", "--model-prefill-chunk", "2048",
            "--model-prefill-chunk-solo", "2048", "--spec-decode-lanes", "8", "--spec-backend", "mtp", "--vision-enabled", "false",
            "--ngram-hot-bytes", "auto", "--server-request-timeout", "0", "--server-stream-timeout", "0", "--spec-draft-tokens", "7",
            "--spec-draft-rows", "8",
        ];
        flags.extend([
            "--profile", name, "--vram-budget-bytes", &budget_word, "--model-max-context", &context_word, "--spec-decode-lanes", "4",
            "--vision-enabled", "true",
        ]);
        if kv_pool.is_some() {
            flags.extend(["--vram-kv-pool-bytes", "262656tok"]);
        }
        let chunk_word = chunk.to_string();
        if chunk != 2048 {
            flags.extend(["--model-prefill-chunk", &chunk_word, "--model-prefill-chunk-solo", &chunk_word]);
        }
        let simulated = config(&flags);
        assert_eq!(simulated.basis.sources().profile_name, name, "the last profile named");
        let fitted = simulated.for_family(qwen4).unwrap();
        assert_eq!(fitted.vram, VramMode::Explicit { budget_bytes: budget, allow_oversubscription: false }, "{name}");
        assert_eq!(
            (fitted.max_context, (fitted.prefill_chunk, fitted.prefill_chunk_solo), fitted.decode_lanes, fitted.draft_rows, fitted.speculation),
            (context, (chunk, SoloWidth::Tokens(chunk)), Some(4), Some(8), head),
            "{name}"
        );
        assert_eq!(fitted.kv_pool, kv_pool, "{name}");
        assert_eq!(fitted.settings().vram.context_priority, 100, "{name}");
        assert_eq!(fitted.expert_split, ExpertSplit::Lru(12 << 30), "{name}");
        assert_eq!(fitted.vision.map(|v| (v.residency(), v.max_tokens())), Some((VisionResidency::Host, 4096)), "{name}");
    }
}

/// GitHub #946: Qwen4-35B-A3B's `auto` keeps the widest proven width, up to
/// 16,384, whose loan its plan lends (its experts offloaded), on the 16 GB
/// class and the whole card's profile alike, no class's constant but the
/// loan's, each read then adapting within the 2 s wait bound; where the plan
/// lends none (the whole card, whose plan holds every expert), its
/// 2,048-token chunk, the whole card's own width as before. The 12 GB class
/// names its 4,096-token chunk.
#[test]
fn qwen4_s_auto_solo_width_is_the_widest_its_loan_holds_and_adapts_below_it() {
    use crate::adaptation::{widest_lent_solo, SoloCandidates};
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let auto = vec![16_384, 12_288, 8192, 4096];
    // The class's widths, and the width the load keeps where its plan lends and where it does not.
    for (gib, solo, widths, lent, unlent) in [
        (16.0, SoloWidth::Auto, auto.clone(), 16_384, 2048),
        (12.0, SoloWidth::Tokens(4096), vec![], 4096, 4096),
        (32.0, SoloWidth::Auto, auto, 16_384, 2048),
    ] {
        let fitted = on_total(&[], gib).unwrap().for_family(qwen4).unwrap_or_else(|e| panic!("{gib} GiB: {e}"));
        assert_eq!(fitted.prefill_chunk_solo, solo, "{gib} GiB");
        assert_eq!((fitted.prefill_chunk_solo_wait, fitted.prefill_solo_wait_ms), (200, 2000), "{gib} GiB");
        let shape = crate::runtime::EngineShape::from(&fitted).for_family(qwen4);
        if solo == SoloWidth::Auto {
            assert_eq!(shape.solo_widths(qwen4), SoloCandidates::Auto(widths.clone()), "{gib} GiB: `auto`'s widths");
        }
        let kept = |lends: bool| {
            widest_lent_solo(&widths, |width| Ok::<_, ()>(width.unwrap_or(fitted.prefill_chunk)), |_| lends).unwrap()
        };
        assert_eq!((kept(true), kept(false)), (lent, unlent), "{gib} GiB");
    }
}

/// GitHub #508 (spec #503): `rtx-24gb` keeps the 27B's prompt checkpoint and
/// prefix images on the device, in its own retained slots beside the host
/// ones, on an RTX 3090 and an RTX 4090 as `--profile auto` finds them; its
/// context and lanes stay #474's. The other profiles, and no profile, keep
/// none on the device; Flash-Next keeps none under any.
#[test]
fn rtx_24gb_keeps_the_27b_s_device_retained_slots_and_its_context() {
    for card in [card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a"), card_of(24.0, "NVIDIA GeForce RTX 4090", (8, 9), "86;120a")] {
        let config = on_card(&[], card.clone()).unwrap();
        let s27 = config.for_family(ModelFamily::Qwen38_27b).unwrap();
        assert_eq!(s27.retained_device_slots, profile::RTX_24GB_RETAINED_DEVICE_SLOTS, "{card:?}");
        assert_eq!(s27.retained_host_slots, 16, "{card:?}: the host slots, two a lane, as before");
        assert_eq!((s27.max_context, s27.decode_lanes), (1_048_576, None), "{card:?}: the context and the lanes of #474");
        let shape = crate::runtime::EngineShape::from(&s27);
        assert_eq!(shape.retained_device_slots, profile::RTX_24GB_RETAINED_DEVICE_SLOTS, "{card:?}: the load reserves them");
        assert_eq!(config.for_family(ModelFamily::FlashNext).unwrap().retained_device_slots, 0, "{card:?}: Flash-Next");
    }
    let named = on_card(&["--reuse-retained-device", "0"], card_of(24.0, "NVIDIA GeForce RTX 3090", (8, 6), "86;120a")).unwrap();
    assert_eq!(named.for_family(ModelFamily::Qwen38_27b).unwrap().retained_device_slots, 0, "the operator's count wins");
    for profile in ["rtx-16gb", "rtx50-16gb", "rtx5090", "rtxpro6000", "none"] {
        let config = config(&["--profile", profile]);
        for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
            assert_eq!(config.for_family(family).unwrap().retained_device_slots, 0, "{profile}: {family:?}");
        }
    }
}

/// GitHub #418 (ADR 0063, ADR 0075): `rtx50-16gb` turns vision
/// on at a 4,096-token envelope, residency `host`; an operator's own
/// `--vision-enabled false` or `--vision-max-tokens` wins, and the 5090's
/// profile keeps the 32,768 default.
#[test]
fn rtx50_16gb_turns_vision_on_at_a_4096_token_envelope_and_the_operator_wins() {
    let envelope = |flags: &[&str], gib: f64| {
        let config = on_total(flags, gib).unwrap();
        config.for_family(ModelFamily::Qwen38_27b).unwrap().vision.map(|v| v.max_tokens())
    };
    assert_eq!(envelope(&[], 15.9), Some(4096), "on, at the profile's envelope");
    assert_eq!(envelope(&["--vision-enabled"], 15.9), Some(4096));
    assert_eq!(envelope(&["--vision-enabled", "false"], 15.9), None, "the operator's off wins");
    assert_eq!(envelope(&["--vision-max-tokens", "1024"], 15.9), Some(1024), "the operator's envelope wins");
    assert_eq!(envelope(&[], 31.8), Some(DEFAULT_VISION_MAX_TOKENS), "rtx5090's vision is on at the default");
}

/// ADR 0063: a value the profile or the hardcoded default gave adapts at
/// load; one the operator wrote -- by flag, env or file, even a file's value
/// at the hardcoded default -- never does, each of the three alone.
#[test]
fn only_the_profiles_and_the_defaults_values_adapt() {
    use crate::adaptation::Adaptable;
    let qwen = |config: Config| config.for_family(ModelFamily::Qwen38_27b).unwrap().adaptable();
    assert_eq!(qwen(config(&[])), Adaptable::ALL, "rtx5090's context, the default lanes and head");
    assert_eq!(qwen(config(&["--model-max-context", "131072"])), Adaptable { max_context: false, ..Adaptable::ALL });
    let env = env_map(&[("IGNIS_QWEN38_SPEC_DECODE_LANES", "2")]);
    assert_eq!(qwen(expect_config(resolve(&[], env).unwrap())), Adaptable { decode_lanes: false, ..Adaptable::ALL });
    let files = MemFiles::with(&[
        ("head.yaml", "spec:\n  backend: dflash2\n  draft_tokens: 7\n  draft_head: auto\n"),
        ("default.yaml", "model:\n  max_context: 40960\n"),
    ]);
    let head = with_files(&["--config", "head.yaml"], no_env, &files).unwrap();
    assert_eq!(qwen(head), Adaptable { draft_head: false, ..Adaptable::ALL }, "an explicit `auto` too");
    let default = with_files(&["--config", "default.yaml"], no_env, &files).unwrap();
    assert_eq!(default.max_context, DEFAULT_MAX_CONTEXT);
    assert!(!qwen(default).max_context, "a file's value is explicit, at the default or not");
    // `--profile none`: the hardcoded defaults adapt as a profile's would.
    assert_eq!(qwen(config(&["--profile", "none"])), Adaptable::ALL);
}

/// ADR 0063, review of #336 part D: the adaptation ladder's step and
/// spare reservation are fields, 65,536 tokens each unless named, by flag,
/// env or file; they reach the 27B's ladder.
#[test]
fn the_adaptation_ladder_is_two_fields_at_65536_tokens() {
    use crate::adaptation::Ladder;
    let defaults = config(&[]);
    assert_eq!((defaults.settings().model.adapt_context_step, defaults.settings().vram.adapt_spare_tokens), (65_536, 65_536));
    assert_eq!((DEFAULT_ADAPT_CONTEXT_STEP, DEFAULT_ADAPT_SPARE_TOKENS), (65_536, 65_536));
    assert_eq!(defaults.adapt_ladder(), Ladder::default());
    let named = config(&["--model-adapt-context-step", "131072", "--vram-adapt-spare-tokens", "0"]);
    assert_eq!(named.adapt_ladder(), Ladder { context_step: 131_072, spare_tokens: 0 }, "0: one sequence is enough");
    let env = env_map(&[("IGNIS_MODEL_ADAPT_CONTEXT_STEP", "4096"), ("IGNIS_VRAM_ADAPT_SPARE_TOKENS", "32768")]);
    let from_env = expect_config(resolve(&[], env).expect("resolve"));
    assert_eq!(from_env.adapt_ladder(), Ladder { context_step: 4_096, spare_tokens: 32_768 });
    let files = MemFiles::with(&[("c.yaml", "model:\n  adapt_context_step: 64\nvram:\n  adapt_spare_tokens: 1000\n")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.adapt_ladder(), Ladder { context_step: 64, spare_tokens: 1_000 }, "one KV page is the smallest step");
}

/// The context step is a whole number of KV pages, at least one: anything
/// else is refused by name.
#[test]
fn an_adaptation_step_that_is_not_whole_kv_pages_is_refused() {
    for raw in ["0", "100", "65537", "-64", "wide"] {
        let err = refused(&["--model-adapt-context-step", raw]);
        assert!(err.contains("--model-adapt-context-step"), "{raw}: {err}");
    }
    assert!(refused(&["--model-adapt-context-step", "100"]).contains("nonzero multiple of 64"));
    assert!(refused(&["--vram-adapt-spare-tokens", "-1"]).contains("--vram-adapt-spare-tokens"));
}

/// The context step is every adapting model's: the expert models lower a
/// context by it too (#843, #861, ADR 0063). The spare
/// reservation is the 27B's alone, which the experts' ladder never reads: an
/// expert model's start refuses an explicit value by name, and the default is
/// no one's business.
#[test]
fn the_context_step_is_every_adapting_models_and_the_spare_reservation_the_27bs() {
    let step = config(&["--model-adapt-context-step", "131072"]);
    for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b] {
        assert!(served_model_for(&step, family).is_ok(), "{family:?}");
    }
    let spare = config(&["--vram-adapt-spare-tokens", "0"]);
    assert!(served_model_for(&spare, ModelFamily::Qwen38_27b).is_ok());
    for (family, name) in [(ModelFamily::FlashNext, "Qwen3.8-Flash-Next"), (ModelFamily::Qwen4_35bA3b, "Qwen4-35B-A3B")] {
        let err = served_model_for(&spare, family).expect_err("the 27B's").0;
        assert!(err.contains("--vram-adapt-spare-tokens") && err.contains(name), "{err}");
    }
}

/// #861: `vram.context_priority` is a whole percent, 0 to 100, by flag, env
/// or file, the expert models' alone: the 27B, whose ladder adapts by its
/// own criterion, ignores it (GitHub #729's rule), and anything past 100 is
/// refused.
#[test]
fn the_context_priority_is_a_percent_the_expert_models_take() {
    assert_eq!(DEFAULT_CONTEXT_PRIORITY, 100);
    let half = config(&["--vram-context-priority", "50"]);
    for family in [ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b] {
        let fitted = half.for_family(family).unwrap_or_else(|e| panic!("{family:?}: {e}"));
        assert_eq!(fitted.settings().vram.context_priority, 50, "{family:?}");
    }
    assert!(served_model_for(&half, ModelFamily::Qwen38_27b).is_ok(), "the expert models': ignored");
    let from_env = expect_config(resolve(&[], env_map(&[("IGNIS_VRAM_CONTEXT_PRIORITY", "0")])).expect("resolve"));
    assert_eq!(from_env.for_family(ModelFamily::FlashNext).unwrap().settings().vram.context_priority, 0);
    let files = MemFiles::with(&[("c.yaml", "vram:\n  qwen435ba3b:\n    context_priority: 25\n")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.for_family(ModelFamily::Qwen4_35bA3b).unwrap().settings().vram.context_priority, 25, "a family's own value");
    assert_eq!(from_file.for_family(ModelFamily::FlashNext).unwrap().settings().vram.context_priority, 100);
    for raw in ["101", "-1", "half"] {
        assert!(refused(&["--vram-context-priority", raw]).contains("--vram-context-priority"), "{raw}");
    }
}

/// The startup line says whether the profile was chosen by `auto` or named.
#[test]
fn the_startup_log_says_a_named_profile_is_named() {
    use tracing_subscriber::layer::SubscriberExt;
    let config = config(&["--profile", "rtxpro6000"]);
    let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
    let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
    tracing::subscriber::with_default(subscriber, || log_source(&config));
    let event: serde_json::Value = serde_json::from_str(&sink.lines()[0]).unwrap();
    let field = |name: &str| event.get(name).or_else(|| event["attributes"].get(name)).cloned();
    assert_eq!(field("profile"), Some("rtxpro6000".into()), "{event}");
    assert_eq!(field("profile_by"), Some("named".into()), "{event}");
}

/// `--help` says which profile each class gets, from the classes themselves.
#[test]
fn help_names_the_profile_of_every_card_class() {
    let help = help_text();
    for class in profile::CardClass::ALL {
        assert!(help.contains(&format!("{class}: {}", class.profile())), "{class}: {help}");
    }
    // Spec #630: the fifth class, smallest first.
    assert!(help.contains("(12 GB: rtx-12gb, 16 GB: rtx-16gb, 24 GB: rtx-24gb"), "{help}");
}

/// The refusal of a card of no class spells the boundaries the constants hold.
#[test]
fn the_refusal_of_a_card_of_no_class_spells_every_boundary() {
    let err = on_total(&[], 48.0).unwrap_err().0;
    for bounds in [
        "12 GB below 14 GiB",
        "16 GB from 14 to under 20 GiB",
        "24 GB from 20 to under 28 GiB",
        "32 GB from 28 to 40 GiB",
        "96 GB from 88 to 104 GiB",
        "128 GB from 112 to 144 GiB shared with the CPU",
    ] {
        assert!(err.contains(bounds), "{bounds}: {err}");
    }
}

/// A `profiles:` entry called `none` or `auto` could never be reached
/// (`gather` resolves both words first): the file is refused when read.
#[test]
fn a_file_cannot_define_a_profile_called_none_or_auto() {
    for name in ["none", "auto"] {
        let contents = format!("profiles:\n  {name}:\n    vram:\n      headroom_bytes: 2G\n");
        let files = MemFiles::with(&[("c.yaml", contents.as_str())]);
        let err = resolve_with(&args(&["--config", "c.yaml"]), no_env, &files).map(expect_config).unwrap_err().0;
        assert!(err.contains(&format!("`{name}`")) && err.contains("c.yaml"), "{name}: {err}");
    }
}

/// `auto` picks by NAME through the lookup a named profile uses, so a file's
/// `profiles:` redefining `rtx5090` replaces what `auto` picks for a 5090.
#[test]
fn a_file_redefining_a_built_in_profile_replaces_what_auto_picks() {
    let files = MemFiles::with(&[("c.yaml", "profiles:\n  rtx5090:\n    model:\n      qwen38:\n        max_context: 131072\n")]);
    let config = resolve_on(&args(&["--config", "c.yaml"]), no_env, &files, &|| profile::Card::blackwell(profile::RTX_5090_TOTAL_BYTES))
        .map(expect_config)
        .unwrap();
    assert_eq!(config.basis.sources().profile_name, "rtx5090");
    assert_eq!(config.for_family(ModelFamily::Qwen38_27b).unwrap().max_context, 131_072);
}

/// The `config` verbs resolve as a start would: on a card of no class,
/// `config print` under `auto` refuses naming `--profile`.
#[test]
fn the_config_verbs_refuse_a_card_of_no_class_under_auto() {
    let refused = resolve_on(&args(&["config", "print"]), no_env, &file::NoFiles, &|| profile::Card::blackwell(48 << 30)).unwrap_err().0;
    assert!(refused.contains("--profile"), "{refused}");
    resolve_on(&args(&["config", "print", "--profile", "none"]), no_env, &file::NoFiles, &|| profile::Card::blackwell(48 << 30)).unwrap();
}

// ── the 16 GB profile's name (GitHub #476) ──────────────────────────────────

/// The old name, by flag, by the environment and as a file's `profile:`, is
/// the new profile: same name reported, same values.
#[test]
fn the_old_16gb_name_resolves_to_rtx_16gb_by_flag_environment_and_file() {
    let new = config(&["--profile", "rtx-16gb"]);
    let old = config(&["--profile", "rtx50-16gb"]);
    assert_eq!(old.basis.sources().profile_name, "rtx-16gb");
    assert_eq!(old.settings(), new.settings());
    let env = env_map(&[("IGNIS_PROFILE", "rtx50-16gb")]);
    let from_env = with_files(&[], env, &MemFiles::with(&[])).unwrap();
    assert_eq!(from_env.basis.sources().profile_name, "rtx-16gb");
    assert_eq!(from_env.settings(), new.settings());
    let files = MemFiles::with(&[("c.yaml", "profile: rtx50-16gb
")]);
    let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(from_file.basis.sources().profile_name, "rtx-16gb");
    assert_eq!(from_file.settings(), new.settings());
}

/// A file's `profiles:` under the old name redefines `rtx-16gb`, and `auto`
/// on a 16 GB card picks the redefinition, under either name.
#[test]
fn a_profiles_key_under_either_16gb_name_replaces_what_auto_picks() {
    for key in ["rtx50-16gb", "rtx-16gb"] {
        let files = MemFiles::with(&[("c.yaml", &format!("profiles:
  {key}:
    spec:
      qwen38:
        decode_lanes: 1
"))]);
        let redefined = with_files(&["--config", "c.yaml", "--profile", "rtx-16gb"], no_env, &files).unwrap();
        let by_old = with_files(&["--config", "c.yaml", "--profile", "rtx50-16gb"], no_env, &files).unwrap();
        assert_eq!(redefined.settings(), by_old.settings(), "{key}");
        assert_ne!(redefined.settings(), config(&["--profile", "rtx-16gb"]).settings(), "{key}: the file's profile replaces the built-in one");
        let args = args(&["--config", "c.yaml"]);
        let auto = resolve_on(&args, no_env, &files, &|| profile::Card::blackwell(15 << 30)).map(expect_config).unwrap();
        assert_eq!(auto.basis.sources().profile_name, "rtx-16gb", "{key}");
        assert_eq!(auto.settings(), redefined.settings(), "{key}: auto picks the redefinition");
    }
}

/// A file defining both names is refused at start, naming both.
#[test]
fn a_file_defining_both_16gb_names_is_refused() {
    let files = MemFiles::with(&[("c.yaml", "profiles:
  rtx-16gb:
    vram:
      headroom_bytes: 2G
  rtx50-16gb:
    vram:
      headroom_bytes: 3G
")]);
    let err = with_files(&["--config", "c.yaml"], no_env, &files).unwrap_err().0;
    assert!(err.contains("`rtx-16gb`") && err.contains("`rtx50-16gb`"), "{err}");
}

// ── the connector's group (spec #656) ──

/// Both connector fields resolve from their flag, their env var and the
/// config file with config v2's precedence; the connector is served by
/// default and lists no tool that changes the server, and neither field is
/// patchable: the tool list depends on the start alone.
#[test]
fn every_connector_field_resolves_by_precedence_and_neither_is_patchable() {
    let connector = config(&[]).settings().connector.clone();
    assert_eq!((connector.enabled, connector.allow_changes), (true, false));
    // Per field: the file's value, the env var's, the flag's.
    let cases = [("enabled", "false", "true", "false"), ("allow_changes", "true", "false", "true")];
    assert_eq!(cases.len(), schema::ConnectorGroup::FIELDS.len(), "every connector field has a case");
    for (name, file, env, flag) in cases {
        let meta = schema::field("connector", name).unwrap();
        assert!(meta.visible && !meta.patchable && !meta.reload_required && !meta.scoped, "{name}");
        let canonical = |raw: &str| (meta.canonical)(raw).unwrap();
        let resolved = |config: &Config| config.settings().render()["connector"][name].clone();
        let files = MemFiles::with(&[("c.yaml", &format!("connector:\n  {name}: {file}\n"))]);
        let env_var = |key: &str| (key == meta.env()).then(|| env.to_owned());
        let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
        assert_eq!(resolved(&from_file), canonical(file), "{name}: the file over the default");
        let from_env = with_files(&["--config", "c.yaml"], env_var, &files).unwrap();
        assert_eq!(resolved(&from_env), canonical(env), "{name}: the env var over the file");
        let from_flag = with_files(&["--config", "c.yaml", &meta.flag(), flag], env_var, &files).unwrap();
        assert_eq!(resolved(&from_flag), canonical(flag), "{name}: the flag over the env var");
    }
    assert_eq!(schema::field("connector", "allow_changes").unwrap().flag(), "--connector-allow-changes");
}

/// GitHub #998: the undetermined option's default and its wording are
/// configuration fields, and so is a constrained decode's "no value" text
/// (GitHub #1001): `hidden` (GitHub #1000) and the measured texts unless
/// named, each from its flag, its env var and the config file with
/// config v2's precedence, shown and changed live, and read per request
/// through the live knobs, which a start turns `off`. A value the field does
/// not take is refused naming the three.
#[test]
fn every_decide_field_resolves_by_precedence_and_is_changed_live() {
    use crate::decide::{Undetermined, DEFAULT_UNDETERMINED_WORDING};
    let decide = config(&[]).settings().decide.clone();
    assert_eq!((decide.undetermined, decide.undetermined_wording.as_str()), (Undetermined::Hidden, DEFAULT_UNDETERMINED_WORDING));
    assert_eq!(decide.no_value_wording, crate::decide::DEFAULT_NO_VALUE_WORDING);
    assert_eq!(decide.thinking_budget, crate::decide::DEFAULT_THINKING_BUDGET);
    // Per field: the file's value, the env var's, the flag's.
    let cases = [
        ("undetermined", "hidden", "answer", "off"),
        ("undetermined_wording", "Not settled by what is given", "Cannot be told", "Open"),
        // GitHub #1001: a constrained decode's "no value", in its own text.
        ("no_value_wording", "Say {null} if not given.", "{form} Or {null}.", "Or {null}."),
        // GitHub #1002: the limit a reasoned decision's reasoning is closed at.
        ("thinking_budget", "64", "128", "256"),
    ];
    assert_eq!(cases.len(), schema::DecideGroup::FIELDS.len(), "every decide field has a case");
    for (name, file, env, flag) in cases {
        let meta = schema::field("decide", name).unwrap();
        assert!(meta.visible && meta.patchable && !meta.reload_required && !meta.scoped, "{name}: shown and changed live");
        let canonical = |raw: &str| (meta.canonical)(raw).unwrap();
        let resolved = |config: &Config| config.settings().render()["decide"][name].clone();
        let files = MemFiles::with(&[("c.yaml", &format!("decide:\n  {name}: \"{file}\"\n"))]);
        let env_var = |key: &str| (key == meta.env()).then(|| env.to_owned());
        assert_eq!(resolved(&config(&[])), (meta.default)(), "{name}: the default");
        let from_file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
        assert_eq!(resolved(&from_file), canonical(file), "{name}: the file over the default");
        let from_env = with_files(&["--config", "c.yaml"], env_var, &files).unwrap();
        assert_eq!(resolved(&from_env), canonical(env), "{name}: the env var over the file");
        let from_flag = with_files(&["--config", "c.yaml", &meta.flag(), flag], env_var, &files).unwrap();
        assert_eq!(resolved(&from_flag), canonical(flag), "{name}: the flag over the env var");
    }
    let live = crate::Live::of(&config(&["--decide-undetermined", "off", "--decide-undetermined-wording", "Open"])).decide;
    assert_eq!((live.undetermined, live.undetermined_wording.as_str()), (Undetermined::Off, "Open"));
    assert!(refused(&["--decide-thinking-budget", "0"]).contains("--decide-thinking-budget"));
    let error = refused(&["--decide-undetermined", "maybe"]);
    assert!(
        error.contains("--decide-undetermined") && ["hidden", "answer", "off"].iter().all(|value| error.contains(value)),
        "{error}"
    );
}

// ── Qwen4-35B-A3B's own settings (GitHub #804) ───────────────────────────

/// A setting named for Qwen4-35B-A3B, by its flag, its env var or its section
/// of the config file, is its own: the 27B and Flash-Next keep theirs, and
/// what is named for Flash-Next never reaches it.
#[test]
fn qwen4_35b_a3b_has_settings_of_its_own() {
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let file = MemFiles::with(&[("c.yaml", "profile: none\nspec:\n  qwen435ba3b:\n    decode_lanes: 5\n")]);
    for (flags, env, files) in [
        (&["--profile", "none", "--qwen435ba3b-spec-decode-lanes", "5"][..], &[][..], MemFiles::default()),
        (&["--profile", "none"], &[("IGNIS_QWEN435BA3B_SPEC_DECODE_LANES", "5")], MemFiles::default()),
        (&["--config", "c.yaml"], &[], file),
    ] {
        let started = with_files(flags, env_map(env), &files).unwrap();
        let lanes = |family: ModelFamily| started.for_family(family).unwrap().settings().spec.decode_lanes;
        assert_eq!((lanes(qwen4), lanes(ModelFamily::FlashNext), lanes(ModelFamily::Qwen38_27b)), (Some(5), None, None), "{flags:?}");
    }
    let tuned = config(&["--profile", "none", "--qwen38flashnext-spec-decode-lanes", "1", "--qwen38flashnext-model-max-context", "65536"]);
    let untouched = config(&["--profile", "none"]).for_family(qwen4).unwrap();
    assert_eq!(tuned.for_family(qwen4).unwrap().settings(), untouched.settings());
}

/// GitHub #806: Qwen4-35B-A3B drafts with its own MTP head when one is named,
/// for it or for every model, at the window and the row budget given for it.
/// The `rtx5090` profile turns it on at 8 lanes (GitHub #807), `rtxpro6000`,
/// `dgx-spark` and `rtx-24gb` as it does, and `rtx-16gb` and `rtx-12gb` at 4
/// lanes and a row budget of 8 written out: every built-in profile at 7
/// drafts and costs of 0.2 since Qwen's updated head (GitHub #972, measured
/// on the RTX 5090 and on rented RTX 5070 Ti and RTX 3060 cards), a chain
/// step 0.073 since GitHub #986, and none with no profile.
#[test]
fn qwen4_35b_a3b_drafts_with_its_own_head_when_named_or_under_the_rtx5090_profile() {
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let head = |tokens| Some(drawn_mtp(tokens));
    for name in profile::built_in().keys() {
        let started = |flags: &[&str]| {
            let mut all = vec!["--profile", name.as_str()];
            all.extend_from_slice(flags);
            config(&all).for_family(qwen4).unwrap_or_else(|e| panic!("{all:?}: {e}"))
        };
        assert_eq!(started(&[]).speculation, head(7), "{name}");
        // GitHub #986: the RTX 5090 these tests read takes 32 rows where no profile names a budget.
        assert_eq!(started(&[]).draft_rows, Some(if matches!(name.as_str(), "rtx-16gb" | "rtx-12gb") { 8 } else { 32 }), "{name}");
        assert_eq!((started(&[]).draft_column_cost, started(&[]).draft_step_cost), (200, 73), "{name}");
        // A backend named for every model keeps the profile's window for the head.
        assert_eq!(started(&["--spec-backend", "mtp"]).speculation, head(7), "{name}");
        let own = started(&["--qwen435ba3b-spec-backend", "mtp", "--qwen435ba3b-spec-draft-tokens", "3", "--qwen435ba3b-spec-draft-rows", "6"]);
        assert_eq!((own.speculation, own.draft_rows), (head(3), Some(6)), "{name}");
    }
    assert_eq!(config(&["--profile", "none"]).for_family(qwen4).unwrap().speculation, None, "no profile, no drafter");
    let measured = config(&["--profile", "rtx5090"]).for_family(qwen4).unwrap();
    assert_eq!((measured.max_context, measured.prefill_chunk), (1_048_576, 2048));
    assert!(config(&["--profile", "rtx5090", "--qwen435ba3b-spec-backend", "off"]).for_family(qwen4).unwrap().speculation_off);
    let flash_nexts = config(&["--profile", "rtx5090", "--qwen38flashnext-spec-draft-rows", "6"]);
    assert_eq!(flash_nexts.for_family(qwen4).unwrap().draft_rows, Some(32), "Flash-Next's rows are its own");
    let err = config(&["--spec-backend", "mtp", "--spec-draft-tokens", "0"]).for_family(qwen4).expect_err("the head drafts 1..=7").0;
    assert!(err.contains("--spec-draft-tokens 0") && err.contains("Qwen4-35B-A3B's MTP head drafts 1..=7"), "{err}");
}

/// GitHub #815: Qwen4-35B-A3B drafts with DFlash2 when it is named, with the
/// settings the 27B's drafter takes -- for it or for every model, by flag or
/// by file, at the window and the row budget given -- and the profile keeps
/// its head. A window the `rtx5090` profile gives beside its head is the
/// head's, so a DFlash2 named with none of its own is refused at start naming
/// the window it needs, and dropped on a switch (make's start names an
/// unscoped `dflash2` for the 27B), as before Qwen4-35B-A3B had a drafter.
/// Flash-Next has none, and refuses it by name.
#[test]
fn qwen4_35b_a3b_drafts_with_dflash2_when_named_and_flash_next_refuses_it() {
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let dflash2 = |tokens| Some(Speculation::new(SpeculativeBackend::Dflash2, tokens).unwrap());
    let on = |flags: &[&str], family| config(flags).for_family(family).map(|fitted| (fitted.speculation, fitted.draft_rows));
    for name in profile::built_in().keys() {
        for flags in [
            vec!["--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "5"],
            vec!["--spec-backend", "dflash2", "--spec-draft-tokens", "5"],
        ] {
            let mut all = vec!["--profile", name.as_str()];
            all.extend_from_slice(&flags);
            // A profile's row budget is the model's, whichever drafter runs.
            let rows = matches!(name.as_str(), "rtx-16gb" | "rtx-12gb").then_some(8);
            assert_eq!(on(&all, qwen4).unwrap_or_else(|e| panic!("{all:?}: {e}")), (dflash2(5), rows), "{all:?}");
        }
        let rows = ["--profile", name.as_str(), "--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "7", "--qwen435ba3b-spec-draft-rows", "16"];
        assert_eq!(on(&rows, qwen4).unwrap(), (dflash2(7), Some(16)), "{name}");
        // The 27B keeps its own: a DFlash2 named for Qwen4-35B-A3B alone is not the 27B's.
        let mut own = vec!["--profile", name.as_str()];
        own.extend_from_slice(&rows[2..]);
        assert_eq!(on(&own, ModelFamily::Qwen38_27b).unwrap().0, on(&["--profile", name.as_str()], ModelFamily::Qwen38_27b).unwrap().0, "{name}");
    }
    let file = "spec:\n  qwen435ba3b:\n    backend: dflash2\n    draft_tokens: 7\n";
    let read = with_files(&["--config", "c.yaml", "--profile", "rtx5090"], no_env, &MemFiles::with(&[("c.yaml", file)])).unwrap();
    assert_eq!(read.for_family(qwen4).unwrap().speculation, dflash2(7), "the config file's fields");

    // The profile's window of 2 is its head's.
    let alone = ["--profile", "rtx5090", "--qwen435ba3b-spec-backend", "dflash2"];
    let err = config(&alone).for_family(qwen4).expect_err("no window of its own").0;
    assert!(err.contains("--qwen435ba3b-spec-backend dflash2") && err.contains("--qwen435ba3b-spec-draft-tokens"), "{err}");
    // make's start: an unscoped `dflash2`, the 27B's window from the profile.
    let make = config(&["--profile", "rtx5090", "--spec-backend", "dflash2"]);
    let err = make.for_family(qwen4).expect_err("no window of its own at start").0;
    assert!(err.contains("--spec-backend dflash2") && err.contains("Qwen4-35B-A3B"), "{err}");
    let (switched, dropped) = fit_to_family(&make.for_family(ModelFamily::Qwen38_27b).unwrap(), qwen4).expect("a switch");
    assert_eq!(switched.speculation, None);
    assert!(dropped.iter().any(|flag| flag == "--spec-backend"), "{dropped:?}");
    // A switch drops it without a window of its own or at the 27B's 15, past what the program verifies: either
    // was named for the 27B. A window named for every model within the program's is the drafter's too.
    for flags in [
        &["--profile", "rtx5090", "--spec-backend", "dflash2", "--spec-draft-tokens", "15"][..],
        &["--profile", "rtx5090", "--qwen435ba3b-spec-backend", "dflash2"],
    ] {
        let (switched, dropped) = fit_to_family(&config(flags).for_family(ModelFamily::Qwen38_27b).unwrap(), qwen4).expect("a switch");
        assert_eq!(switched.speculation, None, "{flags:?}");
        assert!(dropped.iter().any(|flag| flag == "--spec-backend"), "{flags:?}: {dropped:?}");
    }
    for flags in [
        &["--profile", "rtx5090", "--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "7"][..],
        &["--profile", "none", "--spec-backend", "dflash2", "--spec-draft-tokens", "7"],
    ] {
        let (switched, _) = fit_to_family(&config(flags).for_family(ModelFamily::Qwen38_27b).unwrap(), qwen4).expect("a switch");
        assert_eq!(switched.speculation, dflash2(7), "{flags:?}");
    }
    // A live change on a running Qwen4-35B-A3B is judged as a start: one named for it with its window runs, one
    // that a switch would drop is refused naming what it needs, never accepted to run nothing.
    let running = config(&["--profile", "rtx5090"]).for_family(qwen4).unwrap();
    let scoped = |entries: &[(&str, &str)]| {
        let mut patch = source::Layer::default();
        for (name, raw) in entries {
            let meta = schema::field("spec", name).unwrap();
            patch.set(meta, Some(qwen4), source::Candidate { raw: raw.to_string(), spelling: meta.file_key() }).unwrap();
        }
        patch
    };
    let ok = running.with_patch(&scoped(&[("backend", "dflash2"), ("draft_tokens", "7")])).expect("the drafter with its window");
    assert_eq!(ok.speculation, dflash2(7));
    let every = running.with_patch(&patch_of(&[("spec", "backend", "dflash2"), ("spec", "draft_tokens", "7")]));
    assert_eq!(every.expect("named for every model with a window").speculation, dflash2(7));
    for patch in [scoped(&[("backend", "dflash2")]), patch_of(&[("spec", "backend", "dflash2")])] {
        let err = running.with_patch(&patch).expect_err("dropped by a switch").0;
        assert!(err.contains("dflash2") && err.contains("--qwen435ba3b-spec-draft-tokens"), "{err}");
    }
    // A window past the program's, on a Qwen4-35B-A3B drafting with DFlash2, is refused too, never run as none:
    // in its own scope, and for every model where its window is every model's.
    let unscoped = config(&["--profile", "rtx5090", "--spec-backend", "dflash2", "--spec-draft-tokens", "7"]).for_family(qwen4).unwrap();
    assert_eq!(unscoped.speculation, dflash2(7));
    for (running, patch) in [(&ok, scoped(&[("draft_tokens", "9")])), (&unscoped, patch_of(&[("spec", "draft_tokens", "9")]))] {
        let err = running.with_patch(&patch).expect_err("past the program's window").0;
        assert!(err.contains("9") && err.contains("--qwen435ba3b-spec-draft-tokens"), "{err}");
    }
    // Its own window, in its scope, wins over one for every model, as at start.
    assert_eq!(ok.with_patch(&patch_of(&[("spec", "draft_tokens", "9")])).expect("its own window stands").speculation, dflash2(7));
    // The effective document of make's start reads back to the same loads: the profile's window stays the head's.
    for document in [file::effective_document(&make), file::generated_document(&make)] {
        let files = MemFiles::with(&[("c.yaml", &Format::Yaml.write(&document))]);
        let read = with_files(&["--config", "c.yaml", "--profile", "rtx5090"], no_env, &files).expect("it reads back");
        let err = read.for_family(qwen4).expect_err("no window of its own, read back").0;
        assert!(err.contains("--qwen435ba3b-spec-draft-tokens"), "{err}: {document}");
        assert_eq!(read.for_family(ModelFamily::Qwen38_27b).unwrap().speculation, make.for_family(ModelFamily::Qwen38_27b).unwrap().speculation);
    }

    // Flash-Next refuses it at start naming its drafter, unscoped or for it alone.
    for flags in [
        &["--spec-backend", "dflash2", "--spec-draft-tokens", "7"][..],
        &["--qwen38flashnext-spec-backend", "dflash2", "--qwen38flashnext-spec-draft-tokens", "7"],
    ] {
        let err = on(flags, ModelFamily::FlashNext).expect_err("Flash-Next has no DFlash2 drafter").0;
        assert!(err.contains("dflash2") && err.contains("Qwen3.8-Flash-Next drafts with mtp"), "{flags:?}: {err}");
    }
}

/// Its context is trained to 1,048,576 tokens, so `auto` rotates no request by
/// YaRN, where Flash-Next's is past 262,144.
#[test]
fn qwen4_35b_a3bs_whole_trained_context_needs_no_yarn() {
    for context in ["262144", "524288", "1048576"] {
        let started = config(&["--profile", "none", "--model-max-context", context]);
        let of = |family: ModelFamily| started.for_family(family).unwrap().rope_scaling;
        assert_eq!(of(ModelFamily::Qwen4_35bA3b), RopeScaling::NONE, "{context}");
        assert_eq!(of(ModelFamily::FlashNext) == RopeScaling::NONE, context == "262144", "{context}");
    }
}

/// The settings of the expert cache and of the n-gram table are each model's
/// own that has them (Flash-Next and Qwen4-35B-A3B), by its flag, its env var
/// and its section: the profile's, measured on Flash-Next, is Flash-Next's, and
/// a live change or a file written while one is served leaves the other alone.
#[test]
fn the_expert_settings_are_each_models_own() {
    let qwen4 = ModelFamily::Qwen4_35bA3b;
    let pinned = |config: &Config, family: ModelFamily| config.for_family(family).unwrap().settings().vram.pinned_expert_bytes;
    let profile = config(&["--profile", "rtx5090"]);
    assert_eq!((pinned(&profile, ModelFamily::FlashNext), pinned(&profile, qwen4)), (2 * GIB, 0));
    for (flags, env, files) in [
        (&["--profile", "none", "--qwen435ba3b-vram-pinned-expert-bytes", "1G"][..], &[][..], MemFiles::default()),
        (&["--profile", "none"], &[("IGNIS_QWEN435BA3B_VRAM_PINNED_EXPERT_BYTES", "1G")], MemFiles::default()),
        (&["--config", "c.yaml"], &[], MemFiles::with(&[("c.yaml", "profile: none
vram:
  qwen435ba3b:
    pinned_expert_bytes: 1G
")])),
    ] {
        let started = with_files(flags, env_map(env), &files).unwrap();
        assert_eq!((pinned(&started, qwen4), pinned(&started, ModelFamily::FlashNext)), (GIB, 0), "{flags:?}");
    }
    let patch = patch_of(&[("vram", "pinned_expert_bytes", "3G")]);
    for (running, other) in [(qwen4, ModelFamily::FlashNext), (ModelFamily::FlashNext, qwen4)] {
        let patched = config(&["--profile", "none"]).for_family(running).unwrap().with_patch(&patch).unwrap();
        assert_eq!((patched.settings().vram.pinned_expert_bytes, pinned(&patched, other)), (3 * GIB, 0), "patched on {running:?}");
        let document = file::effective_document(&patched);
        assert!(document["vram"].get("pinned_expert_bytes").is_none(), "a start of the 27B reads the group: {document}");
        assert_eq!(document["vram"][field::scope(running)]["pinned_expert_bytes"], "3G", "{document}");
        patched.for_family(ModelFamily::Qwen38_27b).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// GitHub #827: the rtx5090 profile turns Qwen4-35B-A3B's vision on, and the
/// remedy its refusals and `make start VISION=0` name, `--vision-enabled
/// false`, turns it off as its own flag does: an operator's flag beats the
/// profile's scoped field.
#[test]
fn the_rtx5090_profile_turns_qwen4_35b_a3bs_vision_on_and_vision_off_turns_it_off() {
    let qwen4 = |config: &Config| config.for_family(ModelFamily::Qwen4_35bA3b).unwrap().vision;
    let profile = config(&["--profile", "rtx5090"]);
    assert_eq!(qwen4(&profile).map(|v| v.residency()), Some(ignis_core::VisionResidency::Host), "on, its tower in host memory");
    assert_eq!(qwen4(&config(&["--profile", "rtx5090", "--vision-enabled", "false"])), None, "vision off is off for it");
    let own = config(&["--profile", "rtx5090", "--qwen435ba3b-vision-enabled", "false"]);
    assert_eq!(qwen4(&own), None, "its own flag turns it off");
    assert!(own.for_family(ModelFamily::Qwen38_27b).unwrap().vision.is_some(), "and leaves the 27B's on");
}

/// GitHub #827: Qwen4-35B-A3B takes images, so the vision settings named for
/// every model are its too, and each has a flag, an environment variable and a
/// config field for it alone.
#[test]
fn qwen4_35b_a3b_has_vision_settings_of_its_own() {
    let qwen4 = |config: &Config| config.for_family(ModelFamily::Qwen4_35bA3b).unwrap().vision;
    let shared = config(&["--profile", "none", "--vision-enabled", "--vision-max-tokens", "8192"]);
    assert_eq!(qwen4(&shared).map(|v| v.max_tokens()), Some(8192));
    assert_eq!(qwen4(&config(&["--profile", "none"])), None, "off unless something turns it on");
    let files = MemFiles::with(&[("c.yaml", "profile: none
vision:
  qwen435ba3b:
    enabled: true
    max_tokens: 4096
")]);
    let own = [
        config(&["--profile", "none", "--qwen435ba3b-vision-enabled", "--qwen435ba3b-vision-max-tokens", "4096"]),
        expect_config(
            resolve(
                &args(&["--profile", "none"]),
                env_map(&[("IGNIS_QWEN435BA3B_VISION_ENABLED", "true"), ("IGNIS_QWEN435BA3B_VISION_MAX_TOKENS", "4096")]),
            )
            .unwrap(),
        ),
        with_files(&["--config", "c.yaml"], no_env, &files).unwrap(),
    ];
    for started in &own {
        assert_eq!(qwen4(started).map(|v| v.max_tokens()), Some(4096));
        assert!(started.for_family(ModelFamily::FlashNext).unwrap().vision.is_none(), "no other model's");
        assert!(started.for_family(ModelFamily::Qwen38_27b).unwrap().vision.is_none(), "no other model's");
    }
}

/// GitHub #1012: a `locate`'s cuts and lengths, each unset by default — the
/// loaded file's calibrated value — and each model's own, read from a flag,
/// the environment and a file's family section; a cut kept to nine places,
/// a probability, and a length of at least two segments.
#[test]
fn a_locates_cuts_and_lengths_are_unset_by_default_each_models_own_and_bounded() {
    assert_eq!(config(&[]).locate, LocateFields::default(), "the file's calibration decides");
    let flags = config(&[
        "--model-locate-log-cut",
        "0.002994984",
        "--model-locate-folded-log-cut",
        "0.5",
        "--model-locate-records-cut",
        "1",
        "--model-locate-log-lines",
        "12000",
        "--model-locate-folded-log-lines",
        "40000",
        "--model-locate-records-count",
        "5000",
    ]);
    assert_eq!(
        flags.locate,
        LocateFields {
            log_cut: Some(2_994_984),
            folded_log_cut: Some(500_000_000),
            records_cut: Some(1_000_000_000),
            log_lines: Some(12_000),
            folded_log_lines: Some(40_000),
            records_count: Some(5_000),
        }
    );
    let settings = flags.locate.settings();
    assert_eq!((settings.log_cut, settings.records_cut, settings.records_count), (Some(0.002994984), Some(1.0), Some(5_000)));
    let env = expect_config(resolve(&[], env_map(&[("IGNIS_MODEL_LOCATE_RECORDS_CUT", "0.25")])).expect("resolve"));
    assert_eq!(env.locate.records_cut, Some(250_000_000));
    let files = MemFiles::with(&[("c.yaml", "model:
  qwen435ba3b:
    locate_log_cut: 0.01
    locate_log_lines: 9000
")]);
    let file = with_files(&["--config", "c.yaml"], no_env, &files).unwrap();
    assert_eq!(file.locate, LocateFields::default(), "the general value");
    let qwen4 = file.for_family(ModelFamily::Qwen4_35bA3b).unwrap().locate;
    assert_eq!((qwen4.log_cut, qwen4.log_lines), (Some(10_000_000), Some(9_000)), "Qwen4-35B-A3B's own");
    assert_eq!(file.for_family(ModelFamily::Qwen38_27b).unwrap().locate, LocateFields::default(), "not the 27B's");
    let scoped = config(&["--qwen435ba3b-model-locate-folded-log-cut", "0.03"]);
    assert_eq!(scoped.for_family(ModelFamily::Qwen4_35bA3b).unwrap().locate.folded_log_cut, Some(30_000_000));
    for (flag, bad) in [("--model-locate-log-cut", "1.5"), ("--model-locate-records-cut", "-0.1"), ("--model-locate-log-lines", "1")] {
        let err = refused(&[flag, bad]);
        assert!(err.contains(flag) && err.contains(bad), "{flag} {bad}: {err}");
    }
}
