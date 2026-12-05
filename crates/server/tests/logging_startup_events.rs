//! Table test over `ignis-server`'s migrated diagnostic call sites (GitHub
//! #79): each one now emits a structured `ignis.<subsystem>.<event>` event
//! (JSON format, forced via `IGNIS_LOG_FORMAT=json`) instead of a bare
//! `eprintln!`. `ignis serve` keeps its whole event stream on stdout (no
//! severity-based stream split — that split is for one-shot commands like
//! `vendor-ninfer`), so these events land on stdout, not stderr.
//!
//! Coverage: 5 of the 12 migrated `main.rs` sites are exercised here —
//! every one reachable without a real `.ninfer` artifact fixture or a
//! `--features cuda` build. The other 7 are not testable from this
//! CPU-only file:
//! - `ignis.model.eos_missing`, `ignis.model.loaded`, `ignis.model.load_failed`
//!   live in `cuda_scheduler`, `#[cfg(feature = "cuda")]` — not even
//!   compiled into the default test binary (`docs/agents/testing.md`'s GPU
//!   profile: GPU-gated code stays out of the default `cargo test` run).
//! - `ignis.artifact.verified`, `ignis.artifact.load_failed`,
//!   `ignis.model.mock_compute` all require a real `.ninfer` artifact +
//!   sidecar past the checksum-verified loader — the same class of
//!   machine-local fixture dependency as `crates/artifact/tests/real_artifact.rs`,
//!   absent here.
//! - `ignis.config.thinking_invalid` needs a template whose
//!   `ThinkingCapabilities` reject the configured default; the only
//!   template reachable without an artifact (`SimpleTemplateProvider`)
//!   always reports `ThinkingCapabilities::permissive()`
//!   (`crates/server/src/template.rs`), so this path is unreachable without
//!   the same artifact fixture as above.

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Run `ignis-server` to completion and return its last stdout line as a
/// logging JSON record. Only valid for paths that exit before serving
/// (every "refusing to start" site, plus a bind failure). The API listener
/// is bound before the artifact is looked at (GitHub #329): a launch that
/// names no `--server-bind` gets an ephemeral port, so it neither meets a
/// real server's nor another launch's.
fn run(args: &[&str]) -> serde_json::Value {
    run_with_envs(args, &[])
}

/// What every launch in this file carries (GitHub #234): a model is never
/// fetched here, and never looked for in the repo's own `./models`. Without
/// it, the same launches built with `--features cuda` would download 19.4 GB
/// — or find the real artifact next to the test and load it on the GPU.
fn no_download() -> [String; 4] {
    let empty = std::env::temp_dir().join("ignis-logging-test-no-models");
    let _ = std::fs::create_dir_all(&empty);
    [
        "--download-enabled".to_owned(),
        "false".to_owned(),
        "--download-path".to_owned(),
        empty.display().to_string(),
    ]
}

/// Keep a launch away from any config file on the machine (spec
/// config-v2/02 §Config-file auto-discovery): an empty working directory and
/// per-user config directory, and no file or profile named by the
/// environment the test runner inherited.
fn no_config_file(command: &mut Command) {
    let empty = std::env::temp_dir().join("ignis-logging-test-no-config");
    let _ = std::fs::create_dir_all(&empty);
    command
        .current_dir(&empty)
        .env("APPDATA", &empty)
        .env("XDG_CONFIG_HOME", &empty)
        .env_remove("IGNIS_CONFIG")
        .env_remove("IGNIS_PROFILE")
        .env_remove("IGNIS_SERVER_METRICS")
        .env_remove("IGNIS_SERVER_METRICS_BIND");
}

fn run_with_envs(args: &[&str], envs: &[(&str, &str)]) -> serde_json::Value {
    let exe = env!("CARGO_BIN_EXE_ignis-server");
    let mut command = Command::new(exe);
    command
        .args(args)
        .args(no_download())
        .env("IGNIS_LOG_FORMAT", "json")
        .env("IGNIS_LOG_LEVEL", "info");
    if !args.contains(&"--server-bind") {
        command.args(["--server-bind", "127.0.0.1:0"]);
    }
    no_config_file(&mut command);
    for (key, value) in envs {
        command.env(key, value);
    }
    let output = command.output().expect("run ignis-server");
    assert!(!output.status.success(), "expected a startup failure for {args:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let last_line = stdout
        .lines()
        .last()
        .unwrap_or_else(|| panic!("no stdout output for {args:?}"));
    serde_json::from_str(last_line)
        .unwrap_or_else(|error| panic!("stdout line is not a logging JSON record: {error}: {last_line:?}"))
}

/// Kills the child (and reaps it) when dropped — every `run_until` caller
/// reaches a site that never exits on its own (it goes on to bind a
/// socket), so the process must be torn down explicitly once its startup
/// events have been observed.
struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// [`launch_until`] with metrics off: on by default (ADR 0017), they would
/// open the fixed 127.0.0.1:9464 at every launch, a real server's. The
/// metrics tests below launch with them on.
fn run_until(args: &[&str], envs: &[(&str, &str)], until: &[&str]) -> Vec<serde_json::Value> {
    let args: Vec<&str> = args.iter().copied().chain(["--server-metrics", "false"]).collect();
    launch_until(&args, envs, until)
}

/// Spawn `ignis-server`, read stdout lines until one whose `event_name` is
/// in `until` appears (or a 10s timeout elapses), then kill the process.
/// Returns every JSON record observed, in order, up to and including the
/// match. `--server-bind 127.0.0.1:0` (an OS-assigned ephemeral port) is always
/// forced so these never collide with each other or with a real server.
fn launch_until(args: &[&str], envs: &[(&str, &str)], until: &[&str]) -> Vec<serde_json::Value> {
    let exe = env!("CARGO_BIN_EXE_ignis-server");
    let mut command = Command::new(exe);
    command
        .args(args)
        .args(["--server-bind", "127.0.0.1:0"])
        .args(no_download())
        .env("IGNIS_LOG_FORMAT", "json")
        .env("IGNIS_LOG_LEVEL", "info")
        .stdout(Stdio::piped());
    no_config_file(&mut command);
    for (key, value) in envs {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("spawn ignis-server");
    let stdout = child.stdout.take().expect("piped stdout");
    let guard = KillOnDrop(child);

    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });

    let mut seen = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            panic!("timed out waiting for one of {until:?}; saw: {seen:?}");
        }
        let line = rx
            .recv_timeout(remaining)
            .unwrap_or_else(|_| panic!("timed out waiting for one of {until:?}; saw: {seen:?}"));
        let record: serde_json::Value = serde_json::from_str(&line)
            .unwrap_or_else(|error| panic!("stdout line is not a logging JSON record: {error}: {line:?}"));
        let matched = record["event_name"].as_str().is_some_and(|name| until.contains(&name));
        seen.push(record);
        if matched {
            break;
        }
    }
    drop(guard);
    seen
}

fn find<'a>(records: &'a [serde_json::Value], event_name: &str) -> &'a serde_json::Value {
    records
        .iter()
        .find(|record| record["event_name"] == event_name)
        .unwrap_or_else(|| panic!("no {event_name} record among {records:?}"))
}

#[test]
fn an_unrecognized_flag_emits_a_config_invalid_event() {
    let record = run(&["--this-flag-does-not-exist"]);
    assert_eq!(record["event_name"], "ignis.config.invalid");
    assert_eq!(record["severity_text"], "ERROR");
    assert!(
        record["attributes"]["error"].as_str().unwrap().contains("this-flag-does-not-exist"),
        "the offending flag should appear as a typed attribute, not only in body: {record}"
    );
}

#[test]
fn an_artifact_path_that_is_not_there_emits_an_artifact_missing_event() {
    // GitHub #234: a named path that does not exist gets its own line. The
    // sidecar error would otherwise name a record next to a file that is not
    // there, and say nothing about the download that could have produced it.
    let missing = std::env::temp_dir().join("ignis-logging-test-does-not-exist.ninfer");
    let record = run(&["--model-artifact", missing.to_str().unwrap()]);
    assert_eq!(record["event_name"], "ignis.artifact.missing");
    assert_eq!(record["severity_text"], "ERROR");
    assert_eq!(
        record["attributes"]["artifact"], missing.display().to_string(),
        "the artifact path should appear as a typed attribute, not only in body: {record}"
    );
    assert!(
        record["body"].as_str().unwrap_or_default().contains("--download-path"),
        "the refusal should say how the model could be fetched instead: {record}"
    );
}

#[test]
fn a_missing_artifact_sidecar_emits_a_sidecar_missing_event() {
    // A file that is there but carries no provenance record (ADR 0002): the
    // load is refused before anything is read out of the container.
    let artifact = std::env::temp_dir()
        .join(format!("ignis-logging-test-no-sidecar-{}.ninfer", std::process::id()));
    std::fs::write(&artifact, b"not a real container").expect("write the stand-in artifact");
    let record = run(&["--model-artifact", artifact.to_str().unwrap()]);
    assert_eq!(record["event_name"], "ignis.artifact.sidecar_missing");
    assert_eq!(record["severity_text"], "ERROR");
    assert_eq!(
        record["attributes"]["artifact"], artifact.display().to_string(),
        "the artifact path should appear as a typed attribute, not only in body: {record}"
    );
    // GitHub #497: an artifact no catalog lists has no command to name.
    let error = record["attributes"]["error"].as_str().unwrap_or_default();
    assert!(error.starts_with("no sidecar next to ") && !error.contains("model download"), "{record}");
    let _ = std::fs::remove_file(&artifact);
}

#[test]
fn a_catalog_artifact_without_its_sidecar_names_the_command_that_fetches_it() {
    // GitHub #497: a catalog entry's artifact placed by hand, its sidecar
    // left behind. The refusal names the command that fetches the sidecar
    // into the artifact's folder, keeping the artifact (its size is its
    // check there).
    let entry = ignis_server::download::Catalog::built_in()
        .entries()
        .iter()
        .find(|entry| entry.sidecar().is_some())
        .expect("a built-in entry with a sidecar");
    let dir = std::env::temp_dir().join(format!("ignis-logging-test-catalog-sidecar-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("its folder");
    let artifact = dir.join(&entry.artifact);
    std::fs::write(&artifact, b"not a real container").expect("write the stand-in artifact");
    let record = run(&["--model-artifact", artifact.to_str().unwrap()]);
    assert_eq!(record["event_name"], "ignis.artifact.sidecar_missing", "{record}");
    let error = record["attributes"]["error"].as_str().unwrap_or_default();
    let fetch = format!(
        "; the catalog lists it: `ignis-server model download {} --download-path {}` fetches the sidecar beside it and keeps the artifact",
        entry.id,
        dir.display()
    );
    assert!(error.starts_with("no sidecar next to ") && error.ends_with(&fetch), "{error}\nwanted it to end with {fetch}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_bind_conflict_emits_a_server_failed_event() {
    // Reserve a real ephemeral port and hold it open so ignis-server's own
    // bind attempt collides with it (the only CPU-only way to reach the
    // `server.serve` error path — the process exits(1) on failure, so this
    // uses `run`, not `run_until`).
    let held = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve a port");
    let addr = held.local_addr().expect("local_addr").to_string();
    let record = run(&["--server-bind", &addr]);
    assert_eq!(record["event_name"], "ignis.server.failed");
    assert_eq!(record["severity_text"], "ERROR");
    assert!(
        record["attributes"]["error"].as_str().is_some(),
        "the bind error should appear as a typed attribute: {record}"
    );
    drop(held);
}

// ── the metrics listener, on by default (ADR 0017) ────────────────────────

/// No `--server-metrics` and the listener binds; the start line names where
/// — the port a `:0` bind was given, not the `:0`.
#[test]
fn metrics_are_on_by_default_and_the_start_names_the_bound_listener() {
    // `localhost:0`: ephemeral, and not the API's `127.0.0.1:0` spelling,
    // which a metrics listener may not share.
    let records = launch_until(&["--server-metrics-bind", "localhost:0"], &[], &["ignis.process.started"]);
    let started = find(&records, "ignis.process.started");
    let at = started["attributes"]["metrics"].as_str().unwrap_or_else(|| panic!("a typed attribute: {started}"));
    let port = at.rsplit_once(':').and_then(|(_, port)| port.parse::<u16>().ok());
    assert!(port.is_some_and(|port| port != 0), "the bound address, not {at:?}: {started}");
    assert!(!records.iter().any(|r| r["event_name"] == "ignis.server.metrics_unavailable"), "{records:?}");
}

/// A second server on the host finds the default address taken: it warns,
/// naming the address, and starts without the listener.
#[test]
fn a_taken_default_metrics_address_warns_and_the_start_goes_on() {
    // Held here, unless a real server on this machine holds it for good:
    // taken either way. A holder that lets go (a sibling worktree's run of
    // this test) is waited out for ~2 s, so the child never finds it free.
    let mut held = None;
    for _ in 0..20 {
        held = std::net::TcpListener::bind(ignis_server::config::DEFAULT_METRICS_BIND).ok();
        if held.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let _held = held;
    let records = launch_until(&[], &[], &["ignis.process.started"]);
    let warning = find(&records, "ignis.server.metrics_unavailable");
    assert_eq!(warning["severity_text"], "WARN");
    assert_eq!(warning["attributes"]["bind"], ignis_server::config::DEFAULT_METRICS_BIND);
    assert!(warning["attributes"]["error"].as_str().is_some(), "{warning}");
    let started = find(&records, "ignis.process.started");
    assert_eq!(started["attributes"]["metrics"], "unavailable", "{started}");
}

/// An address the operator named is theirs: taken, it refuses the start.
#[test]
fn a_taken_named_metrics_address_refuses_the_start() {
    let held = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve a port");
    let addr = held.local_addr().expect("local_addr").to_string();
    let record = run(&["--server-bind", "127.0.0.1:0", "--server-metrics-bind", &addr]);
    assert_eq!(record["event_name"], "ignis.server.failed");
    assert_eq!(record["attributes"]["bind"], addr, "{record}");
    drop(held);
}

/// `--server-metrics false`, as every other launch here: no listener, and
/// nothing to warn about.
#[test]
fn metrics_off_starts_with_no_listener_and_no_warning() {
    let records = run_until(&[], &[], &["ignis.process.started"]);
    assert_eq!(find(&records, "ignis.process.started")["attributes"]["metrics"], "off");
    assert!(!records.iter().any(|r| r["event_name"] == "ignis.server.metrics_unavailable"), "{records:?}");
}

#[test]
fn a_developer_policy_that_rerenders_history_warns_at_start() {
    // GitHub #209: joining or gathering developer messages loses prefix reuse
    // when one arrives mid-conversation, and the operator is told so once.
    for (policy, via_env) in [("into-system", false), ("after-system", true)] {
        let records = if via_env {
            run_until(&[], &[("IGNIS_SERVER_DEVELOPER_MESSAGE_POLICY", policy)], &["ignis.process.started"])
        } else {
            run_until(&["--server-developer-message-policy", policy], &[], &["ignis.process.started"])
        };
        let warning = find(&records, "ignis.config.developer_policy_rerenders");
        assert_eq!(warning["severity_text"], "WARN");
        assert_eq!(warning["attributes"]["developer_message_policy"], policy);
    }
    for policy in ["inplace", "one-after-system", "reject"] {
        let records = run_until(&["--server-developer-message-policy", policy], &[], &["ignis.process.started"]);
        assert!(
            !records.iter().any(|r| r["event_name"] == "ignis.config.developer_policy_rerenders"),
            "{policy} moves no message and warns about nothing"
        );
    }
}

/// Spec image-model/05 §Prompt enhancement (review-322cf M3): a start whose
/// `image.prompt_enhancer` names no text model it can switch to warns once,
/// naming it — from the flag, which the live knobs now carry from the start
/// — and goes on; one naming the model it serves says nothing.
#[test]
fn an_enhancer_no_switch_reaches_warns_at_start() {
    let records = run_until(&["--image-prompt-enhancer", "nobody"], &[], &["ignis.process.started"]);
    let warning = find(&records, "ignis.config.prompt_enhancer_unknown");
    assert_eq!(warning["severity_text"], "WARN");
    assert_eq!(warning["attributes"]["enhancer"], "nobody");
    assert!(warning["attributes"]["reason"].as_str().unwrap().contains("switch.known_models"), "{warning}");
    let served = find(&records, "ignis.process.started");
    let records = run_until(&[], &[], &["ignis.process.started"]);
    assert!(
        !records.iter().any(|r| r["event_name"] == "ignis.config.prompt_enhancer_unknown"),
        "the default enhancer is the model this start serves: {served}"
    );
}

/// GitHub #260: the load says how `point` will be answered before the first
/// request. A load with no artifact binds no vision, so it says neither
/// method; `chain` and the served artifact's `head` need a `--vision-enabled` load,
/// which is the GPU profile's to see.
#[test]
fn the_load_says_which_method_point_will_use() {
    let records = run_until(&[], &[], &["ignis.process.started"]);
    let method = find(&records, "ignis.decide.pointing_head");
    assert_eq!(method["severity_text"], "INFO");
    assert_eq!(method["attributes"]["point_method"], "none", "{method}");
    // GitHub #263: and whether a box can be asked for `head` — no image, no
    // box either way.
    assert_eq!(method["attributes"]["box_methods"], "none", "{method}");
    assert!(method["attributes"]["artifact"].as_str().is_some(), "{method}");
}

/// GitHub #275: the load says whether `locate` can be answered before the
/// first request. A load with no artifact has nobody's heads, so it cannot.
#[test]
fn the_load_says_whether_locate_is_available() {
    let records = run_until(&[], &[], &["ignis.process.started"]);
    let locate = find(&records, "ignis.decide.locate");
    assert_eq!(locate["severity_text"], "INFO");
    assert_eq!(locate["attributes"]["available"], false, "{locate}");
    assert!(locate["attributes"]["artifact"].as_str().is_some(), "{locate}");
}

#[test]
fn no_artifact_emits_placeholder_template_then_process_started() {
    let records = run_until(&[], &[], &["ignis.process.started"]);

    let placeholder = find(&records, "ignis.model.placeholder_template");
    assert_eq!(placeholder["severity_text"], "WARN");
    // GitHub #234: which of the reasons it was. Without `--features cuda`
    // this binary never fetches weights it could not run; with it, the
    // harness's own `--download-enabled false` is the reason. Either way the
    // record says which, and neither downloads anything.
    let reason = placeholder["attributes"]["reason"].as_str().unwrap_or_default();
    assert!(
        matches!(reason, "not-supported" | "downloads-disabled"),
        "unexpected placeholder reason {reason:?}: {placeholder}"
    );

    let started = find(&records, "ignis.process.started");
    assert_eq!(started["severity_text"], "INFO");
    assert!(
        started["attributes"]["model"].as_str().is_some(),
        "the loaded model should appear as a typed attribute: {started}"
    );
    assert!(
        started["attributes"]["bind"].as_str().is_some(),
        "the bind address should appear as a typed attribute: {started}"
    );
    // GitHub #216: the pinned host arena is locked in RAM for the process's
    // whole life (ADR 0030), and no line anywhere used to say how large it
    // is. It is a typed number, not a rendered size string.
    assert!(
        started["attributes"]["kv_host_pool_bytes"].as_u64().is_some(),
        "the pinned KV-RAM arena's bytes should appear as a typed attribute: {started}"
    );
}

/// GitHub #557: a vision option named for every model beside a profile that
/// turns vision on for some models is taken, and the start says, before
/// anything is loaded, which models it applies to and which have vision off:
/// under `rtx5090` the 27B and Qwen4-35B-A3B (GitHub #827), not Flash-Next.
#[test]
fn the_start_names_the_models_a_vision_option_applies_to() {
    let records = run_until(&["--profile", "rtx5090", "--vision-max-tokens", "4096"], &[], &["ignis.process.started"]);
    let at = |name: &str| records.iter().position(|record| record["event_name"] == name);
    let options = at("ignis.config.vision_options").expect("ignis.config.vision_options is logged");
    for later in ["ignis.model.placeholder_template", "ignis.process.started"] {
        if let Some(index) = at(later) {
            assert!(options < index, "the vision options before {later}: {records:?}");
        }
    }
    let record = &records[options];
    assert_eq!(record["attributes"]["options"], "--vision-max-tokens", "{record}");
    assert_eq!(record["attributes"]["applies_to"], "qwen3.8-27b,qwen4-35b-a3b", "{record}");
    assert_eq!(record["attributes"]["vision_off"], "qwen3.8-flash-next", "{record}");
}

/// Spec config-v2/02 AC 12: where the configuration came from is said at
/// every start, before anything is loaded.
#[test]
fn the_config_source_is_logged_before_anything_is_loaded() {
    let records = run_until(&[], &[], &["ignis.process.started"]);
    let at = |name: &str| records.iter().position(|record| record["event_name"] == name);
    let source = at("ignis.config.source").expect("ignis.config.source is logged");
    for later in ["ignis.model.placeholder_template", "ignis.process.started"] {
        if let Some(index) = at(later) {
            assert!(source < index, "the source before {later}: {records:?}");
        }
    }
    let record = &records[source];
    assert_eq!(record["attributes"]["source"], "none", "{record}");
    // The default is `--profile auto` (ADR 0063). The binary built without
    // CUDA has no card to read, so it resolves as `none` and says so; one
    // built with it reads the machine's card, whose class names the profile.
    let profile = record["attributes"]["profile"].as_str().expect("the profile is named");
    if cfg!(feature = "cuda") {
        let classes = ignis_server::config::profile::CardClass::ALL.map(|class| class.profile());
        assert!(classes.contains(&profile), "the profile of the card's class: {record}");
    } else {
        assert_eq!(profile, "none", "{record}");
    }
    assert_eq!(record["attributes"]["profile_by"], "auto", "{record}");
}

#[test]
fn the_startup_record_names_the_arena_the_operator_asked_for() {
    // The flag reaches the record, rather than the record naming a default
    // whatever was asked for (GitHub #216).
    let records = run_until(&["--reuse-kv-host-pool-bytes", "2G"], &[], &["ignis.process.started"]);
    let started = find(&records, "ignis.process.started");
    assert_eq!(started["attributes"]["kv_host_pool_bytes"], 2u64 << 30);
}
