//! The release workflow's shape since GitHub #552 (ADR 0032): the builds
//! run beside the tests, and nothing is published
//! before the tests pass; the CPU-only suite runs as shards whose count the
//! matrix and the shard script agree on; the Linux build compiles the kernel
//! leaf in a layer of its own, once per architecture on that architecture's
//! own runner (GitHub #965), and its tarball carries the CUDA runtime, its
//! binaries started from it on a runner with no CUDA before it is uploaded
//! (#965); a tag with a prerelease part is published as a
//! GitHub prerelease, never `latest` (GitHub #808); a tag's release notes name
//! every format the catalog's models ship in (GitHub #841).
//!
//! What publishes is read off the workflow, as in fork_publishing.rs, so a
//! publishing job added later is held to `needs: test` as it lands.

use std::collections::BTreeSet;
use std::path::PathBuf;

use ignis_server::download::Catalog;
use serde_yaml::{Mapping, Value};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> String {
    let path = repo().join(path);
    // A checkout that turns LF into CRLF (the Windows runner's) still holds
    // the same recipe.
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

fn workflow() -> Value {
    serde_yaml::from_str(&read(".github/workflows/release.yml")).unwrap_or_else(|e| panic!("release.yml is YAML: {e}"))
}

fn get<'a>(map: &'a Mapping, key: &str) -> Option<&'a Value> {
    map.get(Value::String(key.to_owned()))
}

fn jobs(workflow: &Value) -> &Mapping {
    let workflow = workflow.as_mapping().expect("a workflow is a mapping");
    get(workflow, "jobs").and_then(Value::as_mapping).expect("release.yml has jobs")
}

fn job<'a>(jobs: &'a Mapping, name: &str) -> &'a Mapping {
    get(jobs, name).and_then(Value::as_mapping).unwrap_or_else(|| panic!("release.yml has a `{name}` job"))
}

/// The job names a job's `needs` lists, written as one name or a list.
fn needs(job: &Mapping) -> Vec<String> {
    match get(job, "needs") {
        None => Vec::new(),
        Some(Value::String(name)) => vec![name.clone()],
        Some(Value::Sequence(names)) => names.iter().map(|name| name.as_str().expect("a job name").to_owned()).collect(),
        Some(other) => panic!("needs: {other:?}"),
    }
}

fn steps(job: &Mapping) -> Vec<&Mapping> {
    get(job, "steps")
        .and_then(Value::as_sequence)
        .map(|steps| steps.iter().map(|step| step.as_mapping().expect("a step is a mapping")).collect())
        .unwrap_or_default()
}

fn text<'a>(map: &'a Mapping, key: &str) -> Option<&'a str> {
    get(map, key).and_then(Value::as_str)
}

/// A condition as a run evaluates it: `${{ }}` taken off, whitespace
/// collapsed to single spaces.
fn condition(value: &Value) -> String {
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Bool(flag) => flag.to_string(),
        other => format!("{other:?}"),
    };
    let text = text.trim();
    let text = text.strip_prefix("${{").and_then(|t| t.strip_suffix("}}")).unwrap_or(text);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether a job publishes: a permission it is granted to write (a release,
/// a tag, a package, Pages), a registry login, a release or Pages action, a
/// command that pushes or releases, or a `push` input that is not `false`.
fn publishes(job: &Mapping) -> bool {
    let writes = get(job, "permissions")
        .and_then(Value::as_mapping)
        .is_some_and(|permissions| permissions.values().any(|value| value.as_str() == Some("write")));
    writes
        || steps(job).iter().any(|step| {
            let uses = text(step, "uses").unwrap_or("");
            let run = text(step, "run").unwrap_or("");
            let push = get(step, "with").and_then(Value::as_mapping).and_then(|with| get(with, "push"));
            ["docker/login-action@", "softprops/action-gh-release@", "actions/deploy-pages@", "actions/upload-pages-artifact@"]
                .iter()
                .any(|action| uses.starts_with(action))
                || ["gh release ", "git push", "docker push", "podman push", "skopeo copy"].iter().any(|command| run.contains(command))
                || push.is_some_and(|push| condition(push) != "false")
        })
}

#[test]
fn the_builds_run_beside_the_tests_and_whatever_publishes_waits_for_them() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    for build in ["linux", "windows"] {
        let job = job(jobs, build);
        assert!(!needs(job).iter().any(|need| need == "test"), "the {build} build waits for the tests: {:?}", needs(job));
        assert!(!publishes(job), "the {build} build publishes, and runs before the tests have passed");
    }
    let mut publishing: Vec<&str> = jobs
        .iter()
        .filter(|(_, job)| publishes(job.as_mapping().expect("a job is a mapping")))
        .map(|(name, _)| name.as_str().expect("a job name"))
        .collect();
    publishing.sort();
    assert_eq!(publishing, ["image", "prerelease", "release"], "the jobs that publish");
    for name in publishing {
        for tests_job in ["test", "network"] {
            assert!(needs(job(jobs, name)).iter().any(|need| need == tests_job), "job `{name}` publishes without waiting for the `{tests_job}` job");
        }
    }
    // The image pushed is the one the `linux` job built, from its archives.
    let image = job(jobs, "image");
    assert!(needs(image).iter().any(|need| need == "linux"), "the image job needs the linux build it pushes");
    assert!(
        steps(image).iter().all(|step| !text(step, "uses").unwrap_or("").starts_with("docker/build-push-action@")),
        "the image job builds an image of its own instead of pushing the linux job's"
    );
    // The archive is written without tags: given several, it holds one image
    // per tag, and `skopeo copy` refuses an archive holding more than one.
    let archive = steps(job(jobs, "linux"))
        .into_iter()
        .filter(|step| text(step, "uses").unwrap_or("").starts_with("docker/build-push-action@"))
        .find_map(|step| {
            let with = get(step, "with").and_then(Value::as_mapping)?;
            text(with, "outputs").filter(|outputs| outputs.contains("type=oci")).map(|_| with)
        })
        .expect("the linux job writes the image to an OCI archive");
    assert!(get(archive, "tags").is_none(), "the OCI archive is given tags, and would hold one image per tag");
}

/// GitHub #965: the Linux binaries and image are built once per architecture,
/// each leg on a runner of its own architecture, so that the two compile at
/// the same time: never one build step asked for both platforms, which builds
/// one after the other, the foreign one emulated. Neither leg waits for the
/// other or lets its failure through, and arm64 keeps no layers in the
/// Actions cache, which has no room for a second architecture's (the
/// workflow's comment). GitHub #953: x86-64 is built a second time, for
/// `80;120a`, as a leg named apart by its `suffix`, with a cache scope of its
/// own.
#[test]
fn each_architecture_of_the_linux_build_compiles_beside_the_other_on_its_own_runner() {
    let workflow = workflow();
    let linux = job(jobs(&workflow), "linux");
    let legs: Vec<&Mapping> = matrix_list(linux, "include").into_iter().map(|leg| leg.as_mapping().expect("a leg is a mapping")).collect();
    let value = |leg: &Mapping, key: &str| text(leg, key).unwrap_or_else(|| panic!("a leg names its `{key}`: {leg:?}")).to_owned();
    let built: Vec<[String; 5]> = legs.iter().map(|leg| ["arch", "suffix", "runner", "target", "archive"].map(|key| value(leg, key))).collect();
    assert_eq!(
        built,
        [
            ["amd64", "", "ubuntu-latest", "x86_64-unknown-linux-gnu", "linux-x86_64"],
            ["arm64", "", "ubuntu-24.04-arm", "aarch64-unknown-linux-gnu", "linux-aarch64"],
            ["amd64", "-archs-80-120a", "ubuntu-latest", "x86_64-unknown-linux-gnu", "linux-x86_64-archs-80-120a"],
        ]
    );
    assert_eq!(text(linux, "name"), Some("linux (${{ matrix.arch }}${{ matrix.suffix }})"), "each leg's job has a name of its own");
    assert_eq!(text(linux, "runs-on"), Some("${{ matrix.runner }}"));
    assert_eq!(needs(linux), ["version"], "a build waits for nothing but its name");
    assert!(get(linux, "continue-on-error").is_none(), "a red leg fails the build");
    let strategy = get(linux, "strategy").and_then(Value::as_mapping).unwrap();
    assert!(get(strategy, "max-parallel").is_none(), "the legs run at the same time");
    let caches: Vec<[String; 2]> = legs.iter().map(|leg| ["arch", "cache"].map(|key| value(leg, key))).collect();
    assert_eq!(
        caches,
        [
            ["amd64", "type=gha,scope=linux-cuda"],
            ["arm64", ""],
            ["amd64", "type=gha,scope=linux-cuda-archs-80-120a"],
        ],
        "one architecture's layers are in the Actions cache, each x86-64 build's under its own scope"
    );

    let builds: Vec<&Mapping> = steps(linux)
        .into_iter()
        .filter(|step| text(step, "uses").is_some_and(|uses| uses.starts_with("docker/build-push-action@")))
        .filter_map(|step| get(step, "with").and_then(Value::as_mapping))
        .collect();
    assert_eq!(builds.len(), 2, "the binaries and the image");
    for build in builds {
        assert_eq!(text(build, "platforms"), Some("linux/${{ matrix.arch }}"), "each leg builds its own platform alone");
    }
    assert!(
        !steps(linux).iter().any(|step| text(step, "uses").is_some_and(|uses| uses.starts_with("docker/setup-qemu-action@"))),
        "no architecture is emulated"
    );
}

/// Whether `name` matches `pattern`, of the forms the workflow's artifact
/// downloads use: a `*` at its end or its start, after one `{a,b}` of
/// alternatives at most.
fn matches(pattern: &str, name: &str) -> bool {
    if let Some((alternatives, rest)) = pattern.strip_prefix('{').and_then(|rest| rest.split_once('}')) {
        return alternatives.split(',').any(|first| matches(&format!("{first}{rest}"), name));
    }
    match (pattern.strip_prefix('*'), pattern.strip_suffix('*')) {
        (Some(end), _) => name.ends_with(end),
        (_, Some(start)) => name.starts_with(start),
        _ => name == pattern,
    }
}

/// The archives of every build are in the release and in the `develop`
/// prerelease, and the images' archives are not: each downloads by a pattern
/// that matches the first alone. The `image` job downloads the images' and
/// joins every architecture the `linux` job builds. A run that does not
/// publish joins them too, without the login or the push (GitHub #965). The
/// `80;120a` build's archive is published with the others, and its image is
/// in no index: read back on every run, and pushed in the step that pushes
/// the index, to each of its tags with the build's suffix (GitHub #953).
#[test]
fn what_every_build_uploads_is_published() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    let inputs = |name: &str, action: &str| -> Vec<&Mapping> {
        steps(job(jobs, name))
            .into_iter()
            .filter(|step| text(step, "uses").is_some_and(|uses| uses.starts_with(action)))
            .filter_map(|step| get(step, "with").and_then(Value::as_mapping))
            .collect()
    };
    let legs: Vec<&Mapping> = matrix_list(job(jobs, "linux"), "include").into_iter().filter_map(Value::as_mapping).collect();
    let (mut archives, mut images) = (Vec::new(), Vec::new());
    for upload in ["linux", "windows"].into_iter().flat_map(|name| inputs(name, "actions/upload-artifact@")) {
        match text(upload, "name").expect("an upload is named") {
            "${{ matrix.archive }}" => archives.extend(legs.iter().map(|leg| text(leg, "archive").unwrap().to_owned())),
            "image-oci-${{ matrix.arch }}${{ matrix.suffix }}" => {
                images.extend(legs.iter().map(|leg| format!("image-oci-{}{}", text(leg, "arch").unwrap(), text(leg, "suffix").unwrap())))
            }
            name => archives.push(name.to_owned()),
        }
    }
    assert_eq!(archives, ["linux-x86_64", "linux-aarch64", "linux-x86_64-archs-80-120a", "windows-x86_64"]);
    assert_eq!(images, ["image-oci-amd64", "image-oci-arm64", "image-oci-amd64-archs-80-120a"]);
    let downloads = |name: &str| -> String {
        let [download] = inputs(name, "actions/download-artifact@")[..] else { panic!("the {name} job downloads once") };
        text(download, "pattern").unwrap_or_else(|| panic!("the {name} job downloads by pattern")).to_owned()
    };
    for publishing in ["release", "prerelease"] {
        let pattern = downloads(publishing);
        for archive in &archives {
            assert!(matches(&pattern, archive), "the {publishing} job's `{pattern}` leaves out {archive}");
        }
        for image in &images {
            assert!(!matches(&pattern, image), "the {publishing} job's `{pattern}` takes {image} too");
        }
        for build in ["linux", "windows"] {
            assert!(needs(job(jobs, publishing)).iter().any(|need| need == build), "the {publishing} job waits for the {build} build");
        }
    }
    let pattern = downloads("image");
    assert!(images.iter().all(|image| matches(&pattern, image)), "the image job's `{pattern}` leaves an image out: {images:?}");

    let image = job(jobs, "image");
    assert!(get(image, "if").is_none(), "a run that does not publish joins the images too");
    let join = steps(image)
        .into_iter()
        .find(|step| text(step, "name") == Some("Join the images of both architectures"))
        .expect("the image job joins the images");
    assert!(get(join, "if").is_none(), "on every run");
    let script = text(join, "run").unwrap();
    let architectures: Vec<&str> = legs.iter().filter(|leg| text(leg, "suffix") == Some("")).map(|leg| text(leg, "arch").unwrap()).collect();
    let every = format!("for arch in {}; do\n", architectures.join(" "));
    assert_eq!(script.matches(&every).count(), 2, "joined and read back for each of {architectures:?}: {script}");

    let named: Vec<&str> = legs.iter().filter_map(|leg| text(leg, "suffix")).filter(|suffix| !suffix.is_empty()).collect();
    assert_eq!(named, ["-archs-80-120a"], "one build is named apart");
    let read = steps(image)
        .into_iter()
        .find(|step| text(step, "name") == Some("Read the image built for 80;120a"))
        .expect("the image job reads the 80;120a image back");
    assert!(get(read, "if").is_none(), "on every run");
    let script = text(read, "run").unwrap();
    assert!(script.contains("tar -xf image-oci-amd64-archs-80-120a/ignis-image.tar -C archs-80-120a\n"), "the 80;120a image is unpacked from its own artifact: {script}");
    assert!(!text(join, "run").unwrap().contains("archs-80-120a"), "the 80;120a image is in no index with the other x86-64 one");
    let push = steps(image).into_iter().find(|step| text(step, "name") == Some("Push the image")).expect("the image job pushes");
    let script = text(push, "run").unwrap();
    assert!(script.contains("oci:joined \"docker://$tag\"\n"), "the index goes to each tag: {script}");
    assert!(script.contains("oci:archs-80-120a \"docker://$tag-archs-80-120a\"\n"), "the 80;120a image goes to each tag with its suffix: {script}");
}

/// The publishing check reads what it must: a job that pushes from its own
/// steps without asking for the tests is found.
#[test]
fn the_check_finds_a_build_that_publishes() {
    let job = |yaml: &str| -> Mapping { serde_yaml::from_str(yaml).expect("a job") };
    assert!(publishes(&job("permissions:\n  packages: write\n")));
    assert!(publishes(&job("steps:\n  - run: skopeo copy --all oci-archive:x docker://y\n")));
    assert!(publishes(&job("steps:\n  - uses: docker/build-push-action@v6\n    with:\n      push: ${{ github.ref == 'refs/heads/main' }}\n")));
    assert!(publishes(&job("steps:\n  - uses: docker/login-action@v3\n")));
    assert!(!publishes(&job("permissions:\n  contents: read\nsteps:\n  - uses: docker/build-push-action@v6\n    with:\n      push: false\n")));
}

/// The value of a `${{ matrix.<key> }}`-free list in a job's matrix.
fn matrix_list<'a>(job: &'a Mapping, key: &str) -> Vec<&'a Value> {
    let strategy = get(job, "strategy").and_then(Value::as_mapping).expect("the job has a strategy");
    let matrix = get(strategy, "matrix").and_then(Value::as_mapping).expect("the job has a matrix");
    get(matrix, key).and_then(Value::as_sequence).unwrap_or_else(|| panic!("the job's matrix lists `{key}`")).iter().collect()
}

#[test]
fn the_test_job_runs_every_shard_of_the_count_it_gives_the_script() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    let test = job(jobs, "test");
    let hosts: Vec<&str> = matrix_list(test, "host").into_iter().map(|host| host.as_str().expect("a host")).collect();
    assert_eq!(hosts, ["linux", "linux-arm64", "windows"], "the suite runs on both hosts and on arm64 Linux");
    let shards: Vec<u64> = matrix_list(test, "shard").into_iter().map(|shard| shard.as_u64().expect("a shard number")).collect();
    let count = shards.len() as u64;
    assert!(count >= 1);
    assert_eq!(shards, (1..=count).collect::<Vec<_>>(), "the matrix lists shards 1 to {count}, each once");

    let runs: Vec<&str> = steps(test).iter().filter_map(|step| text(step, "run")).collect();
    let script = format!("bash mk/test-shard.sh ${{{{ matrix.shard }}}} {count} ${{{{ matrix.target }}}}");
    assert_eq!(
        runs.iter().filter(|run| run.trim() == script).count(),
        1,
        "the test job runs `{script}`, the matrix's count: {runs:?}"
    );
    assert!(
        !runs.iter().any(|run| run.contains("cargo test")),
        "the test job runs the suite through mk/test-shard.sh alone, or a part runs twice"
    );
    let name = text(test, "name").expect("the test job is named");
    assert!(name.contains(&format!("/{count})")), "the job's name gives the count: {name}");
    // Line tables only, for every profile `cargo test` builds with.
    let env = get(test, "env").and_then(Value::as_mapping).expect("the test job sets its environment");
    for profile in ["CARGO_PROFILE_DEV_DEBUG", "CARGO_PROFILE_TEST_DEBUG"] {
        assert_eq!(text(env, profile), Some("line-tables-only"), "{profile}");
    }

    // The selftests and the Playground's checks run once per host, in shard 1,
    // the shard script's own test among them.
    for selftest in [
        "bash mk/test-shard-selftest.sh",
        "bash mk/cuda-build-check-selftest.sh",
        "bash mk/linux/doctor-selftest.sh",
        "bash mk/swagger-ui-check-selftest.sh",
        "bash mk/test-machine-local-selftest.sh",
    ] {
        let step = steps(test).into_iter().find(|step| text(step, "run").map(str::trim) == Some(selftest));
        let step = step.unwrap_or_else(|| panic!("the test job runs `{selftest}`"));
        let when = get(step, "if").map(condition);
        assert_eq!(when.as_deref(), Some("matrix.shard == 1"), "`{selftest}` runs in shard 1 of each host");
    }
}

/// GitHub #907: the profiles `cargo test` builds with keep line tables only
/// (`debug = "line-tables-only"` in the workspace's `[profile.dev]` and
/// `[profile.test]`, and the test job's environment above), and that still
/// gives a failure report what it reads from the debuginfo: a backtrace names
/// each frame's file and line. A profile with no debuginfo would name no line.
/// The release profile has none, so under it there is nothing to check.
#[test]
fn a_test_builds_backtrace_names_its_file_and_line() {
    if !cfg!(debug_assertions) {
        return;
    }
    let backtrace = std::backtrace::Backtrace::force_capture().to_string();
    let file = "ci_pipeline.rs:";
    let named = backtrace
        .match_indices(file)
        .any(|(at, _)| backtrace[at + file.len()..].starts_with(|c: char| c.is_ascii_digit()));
    assert!(named, "a backtrace names this file and a line:\n{backtrace}");
}

/// GitHub #965: the suite runs on arm64 as on the other hosts, on a runner of
/// that architecture, since no x86-64 one compiles or runs the speech model's
/// NEON kernels (GitHub #358): each host's target is its runner's own, and no
/// leg's failure is let through.
#[test]
fn each_host_of_the_test_job_runs_its_own_architecture_and_gates() {
    let workflow = workflow();
    let test = job(jobs(&workflow), "test");
    let hosts: Vec<(&str, &str, &str)> = matrix_list(test, "include")
        .into_iter()
        .map(|entry| {
            let entry = entry.as_mapping().expect("a host is a mapping");
            let value = |key: &str| text(entry, key).unwrap_or_else(|| panic!("a host names its `{key}`: {entry:?}"));
            (value("host"), value("os"), value("target"))
        })
        .collect();
    assert_eq!(
        hosts,
        [
            ("linux", "ubuntu-latest", "x86_64-unknown-linux-gnu"),
            ("linux-arm64", "ubuntu-24.04-arm", "aarch64-unknown-linux-gnu"),
            ("windows", "windows-2022", "x86_64-pc-windows-msvc"),
        ]
    );
    assert!(get(test, "continue-on-error").is_none(), "a red leg fails the test job");
    assert!(steps(test).iter().all(|step| get(step, "continue-on-error").is_none()), "a red step fails its leg");
}

/// Spec #287 (the owner's call of 2026-11-13): every shard of every host
/// installs the independent validator structured output's served answers are
/// checked with, before the suite, and hands its Python to the tests, which
/// fail on CI without it.
#[test]
fn every_test_shard_installs_the_grammar_validator_before_the_suite() {
    let workflow = workflow();
    let test = job(jobs(&workflow), "test");
    let steps = steps(test);
    let at = |find: &dyn Fn(&Mapping) -> bool, what: &str| {
        steps.iter().position(|step| find(step)).unwrap_or_else(|| panic!("the test job has {what}"))
    };
    let install = at(&|step| text(step, "run").is_some_and(|run| run.contains("tools/grammar-check/requirements.txt")), "the validator's install");
    let suite = at(&|step| text(step, "run").is_some_and(|run| run.contains("mk/test-shard.sh")), "the suite");
    let python = at(&|step| text(step, "uses").is_some_and(|uses| uses.starts_with("actions/setup-python@")), "a Python");
    assert!(python < install && install < suite, "Python, then the validator, then the suite: {python} {install} {suite}");
    for step in [steps[python], steps[install]] {
        assert!(get(step, "if").is_none(), "on every shard of every host: {step:?}");
    }
    let run = text(steps[install], "run").unwrap();
    assert!(run.contains("IGNIS_GRAMMAR_CHECK_PYTHON=") && run.contains("GITHUB_ENV"), "the tests are handed its Python: {run}");
}

/// GitHub #709: the one `#[ignore]`d test CI can run, the speech catalog's
/// download, runs in a job of its own on Linux beside the shards (the test
/// job runs the suite through mk/test-shard.sh alone), on the shards' cached
/// dependencies. The test it names is still there and still `#[ignore]`d:
/// `--exact` on a name that matches nothing runs no test and passes.
#[test]
fn the_speech_catalogs_download_runs_in_a_job_of_its_own_beside_the_shards() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    let network = job(jobs, "network");
    assert_eq!(text(network, "runs-on"), Some("ubuntu-latest"));
    assert!(needs(network).is_empty(), "the network job runs beside the shards: {:?}", needs(network));
    let test = job(jobs, "test");
    assert_eq!(get(network, "env"), get(test, "env"), "the network job builds with the shards' profile settings");
    let cache = |job: &Mapping| -> Mapping {
        steps(job)
            .into_iter()
            .find(|step| text(step, "uses").is_some_and(|uses| uses.starts_with("Swatinem/rust-cache@")))
            .and_then(|step| get(step, "with").and_then(Value::as_mapping).cloned())
            .expect("the job restores the cargo cache")
    };
    let (ours, shards) = (cache(network), cache(test));
    assert_eq!(get(&ours, "shared-key"), get(&shards, "shared-key"), "the network job restores the shards' dependencies");
    assert_eq!(get(&ours, "save-if").map(condition).as_deref(), Some("false"), "shard 1 saves the cache, not the network job");

    let runs: Vec<&str> = steps(network).iter().filter_map(|step| text(step, "run")).collect();
    let tests: Vec<&str> = runs.iter().copied().filter(|run| run.contains("cargo test")).collect();
    assert_eq!(tests.len(), 1, "the network job runs one cargo test: {runs:?}");
    let command: Vec<&str> = tests[0].split_whitespace().collect();
    let after = |flag: &str| command.iter().position(|word| *word == flag).and_then(|at| command.get(at + 1)).copied();
    assert_eq!(after("--test"), Some("speech_catalog_hf"), "{command:?}");
    assert!(command.contains(&"--ignored") && command.contains(&"--exact"), "{command:?}");
    let name = *command.last().unwrap();

    let source = read("crates/server/tests/speech_catalog_hf.rs");
    let lines: Vec<&str> = source.lines().collect();
    let at = lines
        .iter()
        .position(|line| line.contains(&format!("fn {name}(")))
        .unwrap_or_else(|| panic!("speech_catalog_hf.rs has no test `{name}`, so the network job runs none"));
    let mut attributes = lines[..at].iter().rev().take_while(|line| line.trim_start().starts_with("#[") || line.trim_start().starts_with("///"));
    assert!(attributes.any(|line| line.contains("#[ignore")), "`{name}` is no longer #[ignore]d, and the shards run it too");
}

/// The vendored Swagger UI against the pin in web/package.json (ADR 0036,
/// GitHub #709): the test job compares them once, on Linux, after the step
/// whose `npm ci` installs the pin into web/node_modules, and `make
/// swagger-ui-check` runs the same script.
#[test]
fn the_vendored_swagger_ui_is_compared_with_its_pin_after_the_playground_installs_it() {
    let workflow = workflow();
    let test = job(jobs(&workflow), "test");
    let steps = steps(test);
    let check = "bash mk/swagger-ui-check.sh";
    let at = steps
        .iter()
        .position(|step| text(step, "run").map(str::trim) == Some(check))
        .unwrap_or_else(|| panic!("the test job runs `{check}`"));
    assert_eq!(get(steps[at], "if").map(condition).as_deref(), Some("matrix.host == 'linux' && matrix.shard == 1"), "`{check}` runs once, in Linux's shard 1");
    let install = steps
        .iter()
        .position(|step| {
            text(step, "working-directory") == Some("web") && text(step, "run").is_some_and(|run| run.lines().any(|line| line.trim() == "npm ci"))
        })
        .expect("the test job runs `npm ci` in web/");
    assert_eq!(get(steps[install], "if").map(condition), get(steps[at], "if").map(condition), "the check runs where web/node_modules is installed");
    assert!(install < at, "the check runs before `npm ci` has installed the pin: {install} {at}");

    let makefile = read("Makefile");
    let recipe = makefile
        .split("\nswagger-ui-check:")
        .nth(1)
        .and_then(|rest| rest.lines().nth(1))
        .expect("the Makefile has a swagger-ui-check target with a recipe");
    assert_eq!(recipe.trim(), format!("@{check}"), "make swagger-ui-check runs the script CI runs");
}

/// The Windows build's kernel/build cache (#552): ninja decides by date and
/// the checkout dates every source later than the cached objects, so the
/// cache only helped once the sources are dated back, and that is safe only
/// where they are the very bytes the objects were built from: an exact hit,
/// on exactly the files its key hashes, with no partial restore.
#[test]
fn the_windows_leaf_cache_dates_back_only_what_an_exact_hit_proves_unchanged() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    let windows = steps(job(jobs, "windows"));
    let position = |name: &str| {
        windows.iter().position(|step| text(step, "name") == Some(name)).unwrap_or_else(|| panic!("the windows job has a `{name}` step"))
    };
    let cache = windows[position("Cache the kernel leaf build")];
    assert_eq!(text(cache, "id"), Some("kernel-cache"));
    let with = get(cache, "with").and_then(Value::as_mapping).expect("the cache step has inputs");
    assert_eq!(text(with, "path"), Some("kernel/build"));
    assert!(get(with, "restore-keys").is_none(), "a partial restore would date back sources the cached objects were not built from");
    let key = text(with, "key").expect("the cache step has a key");
    let hashed: Vec<&str> = key
        .split("hashFiles(")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .expect("the key hashes the kernel sources")
        .split(',')
        .map(|path| path.trim().trim_matches('\'').trim_end_matches("/**"))
        .collect();
    assert!(hashed.contains(&"kernel/src") && hashed.contains(&"kernel/vendor/src"), "{hashed:?}");

    let dating = windows[position("Date the kernel sources back to the cached build's")];
    assert_eq!(get(dating, "if").map(condition).as_deref(), Some("steps.kernel-cache.outputs.cache-hit == 'true'"));
    let run = text(dating, "run").expect("the dating step runs a command");
    for path in &hashed {
        assert!(run.contains(path), "the key hashes {path}, and the step does not date it back: {run}");
    }
    assert!(!run.contains("find kernel ") && !run.contains("find kernel\n"), "the step dates back more than the key hashes: {run}");
    assert!(position("Cache the kernel leaf build") < position("Date the kernel sources back to the cached build's"));
    assert!(position("Date the kernel sources back to the cached build's") < position("Build"), "the sources are dated back before the build");
}

/// The build stage of the Containerfile, up to the next stage.
fn build_stage(containerfile: &str) -> &str {
    containerfile.split(" AS build\n").nth(1).and_then(|rest| rest.split("\nFROM ").next()).expect("a build stage")
}

#[test]
fn the_container_build_compiles_the_leaf_in_a_layer_only_kernel_invalidates() {
    let containerfile = read("Containerfile");
    let stage = build_stage(&containerfile);
    let at = |needle: &str| stage.find(needle).unwrap_or_else(|| panic!("the build stage holds `{needle}`"));
    let copy_kernel = at("\nCOPY kernel/ kernel/\n");
    let build_leaf = at("\nRUN bash kernel/build.sh --archives-only\n");
    let copy_all = at("\nCOPY . .\n");
    let cargo = at("cargo build --release");
    assert!(copy_kernel < build_leaf && build_leaf < copy_all, "the leaf is built from kernel/ alone, before `COPY . .`");
    // The dependencies are compiled from the recipe alone, after the leaf (a
    // lock file change must not cost the leaf's compile) and before the
    // sources, which then never invalidate them; the recipe comes from a stage
    // of its own, and cargo-chef is a pinned version.
    let recipe = at("\nCOPY --from=planner /src/recipe.json recipe.json\n");
    let cook = at("\nRUN cargo chef cook --release --locked --target \"$(uname -m)-unknown-linux-gnu\" --recipe-path recipe.json\n");
    assert!(build_leaf < recipe && recipe < cook && cook < copy_all, "the dependencies are cooked from the recipe, after the leaf and before `COPY . .`");
    // The patched crate in vendor/ is no workspace member, so the recipe does
    // not carry it: without its sources the cook fails to read its manifest.
    let vendor = at("\nCOPY vendor/ vendor/\n");
    assert!(build_leaf < vendor && vendor < cook, "vendor/ is in place before the cook");
    let planner = containerfile.split(" AS planner\n").nth(1).and_then(|rest| rest.split("\nFROM ").next()).expect("a planner stage");
    assert!(planner.contains("RUN cargo chef prepare --recipe-path recipe.json"), "{planner}");
    let chef = containerfile
        .lines()
        .find_map(|line| line.strip_prefix("ARG CARGO_CHEF_VERSION="))
        .expect("the Containerfile pins cargo-chef's version");
    assert!(!chef.is_empty() && chef.split('.').all(|part| part.parse::<u32>().is_ok()), "cargo-chef's version is pinned: {chef}");
    assert!(containerfile.contains("cargo install cargo-chef --locked --version \"${CARGO_CHEF_VERSION}\""));
    // What the leaf is built for is set before it is built, or the cargo
    // build's own run of kernel/build.sh would build it again for the list.
    for env in ["ENV IGNIS_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}\n", "ENV IGNIS_KERNEL_BUILD_JOBS=${KERNEL_BUILD_JOBS}\n"] {
        assert!(at(env) < build_leaf, "`{}` is set before the leaf is built", env.trim());
    }
    // The sources `COPY . .` rewrote are dated back before cargo runs ninja.
    let dated = at("find kernel -path kernel/build -prune -o -type f -exec touch -d @1 {} +");
    assert!(copy_all < dated && dated < cargo, "the kernel sources are dated back between `COPY . .` and the cargo build");
    // Built for the machine's own architecture, x86-64 or arm64 (GitHub
    // #965): an instruction that names one builds for it on the other too.
    for line in containerfile.lines().filter(|line| !line.starts_with('#')) {
        assert!(!line.contains("x86_64") && !line.contains("aarch64"), "the Containerfile names an architecture: {line}");
    }
    // Only the shipped binaries leave the build step.
    assert!(stage.contains("&& rm -rf target"), "the cargo build step keeps its target directory in the layer");
    for binary in ["ignis-server", "ignis-bench", "ignis-artifact-inspect"] {
        let copies = containerfile.matches(&format!("COPY --from=build /out/{binary} ")).count();
        assert_eq!(copies, 2, "the artifacts and runtime stages copy {binary} from /out");
    }
}

/// GitHub #965: the Linux tarball carries the CUDA runtime, as the Windows zip
/// carries its DLL, so the host needs the NVIDIA driver alone. The build stage
/// puts the runtime in /out beside the binaries and the `artifacts` stage
/// ships it; the image does not, its base image has its own. Before a
/// tarball is uploaded its binaries are unpacked from it on a runner with no
/// CUDA, where the loader must find the runtime in their own folder, with no
/// LD_LIBRARY_PATH, and the server must start; a runtime LD_LIBRARY_PATH names
/// must still come first, and with none beside the binaries the system's must
/// still be found.
#[test]
fn the_linux_tarball_carries_the_cuda_runtime_and_starts_from_it_where_no_cuda_is_installed() {
    let containerfile = read("Containerfile");
    let stage = build_stage(&containerfile);
    let at = |needle: &str| stage.find(needle).unwrap_or_else(|| panic!("the build stage holds `{needle}`"));
    assert!(at("cargo build --release") < at("\nRUN cp -L /usr/local/cuda/lib64/libcudart.so.13 /out/\n"), "the runtime joins the binaries in /out");
    let artifacts = containerfile.split(" AS artifacts\n").nth(1).and_then(|rest| rest.split("\nFROM ").next()).expect("an artifacts stage");
    assert!(artifacts.contains("\nCOPY --from=build /out/libcudart.so.13 /\n"), "{artifacts}");
    let runtime = containerfile.split(" AS runtime\n").nth(1).expect("a runtime stage");
    assert!(!runtime.contains("libcudart"), "the image's base image carries its own runtime");

    let workflow = workflow();
    let linux = steps(job(jobs(&workflow), "linux"));
    let position = |name: &str| {
        linux.iter().position(|step| text(step, "name") == Some(name)).unwrap_or_else(|| panic!("the linux job has a `{name}` step"))
    };
    let check = position("Start the tarball's binaries where no CUDA is installed");
    let upload = linux
        .iter()
        .position(|step| {
            text(step, "uses").is_some_and(|uses| uses.starts_with("actions/upload-artifact@"))
                && get(step, "with").and_then(Value::as_mapping).and_then(|with| text(with, "name")) == Some("${{ matrix.archive }}")
        })
        .expect("the linux job uploads its tarball");
    assert!(position("Package") < check && check < upload, "the tarball is started once packed, before it is uploaded");
    let run = text(linux[check], "run").expect("the check runs a script");
    for needle in [
        "tar -xzf \"$name.tar.gz\"",
        "unset LD_LIBRARY_PATH",
        "for binary in ignis-server ignis-bench ignis-artifact-inspect; do\n  finds \"$binary\" libcudart.so.13 ",
        "$(realpath \"$found\")\" != \"$(realpath \"$2\")\"",
        "./ignis-server --version",
        "export LD_LIBRARY_PATH=\"$other\"\nfinds ignis-server \"$other/libcudart.so.13\" ",
        "rm libcudart.so.13\nfinds ignis-server /usr/local/lib/libcudart.so.13 ",
    ] {
        assert!(run.contains(needle), "the check holds `{needle}`: {run}");
    }
}

/// `expression`, a `${{ }}` condition of this workflow, evaluated with the
/// values `context` gives its names: a conjunction (`&&`) of `startsWith(name,
/// 'text')`, `contains(name, 'text')`, `name == 'text'` and `name != 'text'`,
/// each one negated by a leading `!`. Any other form fails the test, so a
/// condition rewritten into one is read again rather than misread. The docs
/// workflow's test reads its own conditions with it too.
pub(crate) fn evaluate(expression: &Value, context: &[(&str, &str)]) -> bool {
    let value = |name: &str| context.iter().find(|(known, _)| *known == name).map(|(_, value)| *value).unwrap_or_else(|| panic!("no value for `{name}`"));
    let literal = |text: &str| text.trim().strip_prefix('\'').and_then(|text| text.strip_suffix('\'')).unwrap_or_else(|| panic!("`{text}` is no quoted text")).to_owned();
    let call = |atom: &str, function: &str| {
        let arguments = atom.strip_prefix(function)?.strip_prefix('(')?.strip_suffix(')')?;
        let (name, text) = arguments.split_once(',')?;
        Some((value(name.trim()), literal(text)))
    };
    condition(expression).split(" && ").all(|atom| {
        let (negated, atom) = atom.strip_prefix('!').map_or((false, atom), |atom| (true, atom));
        let holds = if let Some((value, text)) = call(atom, "startsWith") {
            value.starts_with(&text)
        } else if let Some((value, text)) = call(atom, "contains") {
            value.contains(&text)
        } else if let Some((name, text)) = atom.split_once(" == ") {
            value(name) == literal(text)
        } else if let Some((name, text)) = atom.split_once(" != ") {
            value(name) != literal(text)
        } else {
            panic!("`{atom}` is no form this test evaluates")
        };
        holds != negated
    })
}

/// GitHub #808: a version with a prerelease part (`0.11.3-alpha.1`, as
/// mk/version.sh accepts it) is published as a GitHub prerelease, never the
/// repository's latest release, and its image gets no `latest` tag; a plain
/// `x.y.z` tag is published as before: the release is the latest, and so is
/// the image. A push to main tags the image `develop` alone. Each condition is
/// the workflow's own, evaluated for the ref.
#[test]
fn a_tag_with_a_prerelease_part_is_a_github_prerelease_never_latest() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    let outputs = get(job(jobs, "version"), "outputs").and_then(Value::as_mapping).expect("the version job has outputs");
    let output = |name: &str| get(outputs, name).unwrap_or_else(|| panic!("the version job outputs `{name}`"));
    let meta = steps(job(jobs, "linux"))
        .into_iter()
        .find(|step| text(step, "uses").unwrap_or("").starts_with("docker/metadata-action@"))
        .and_then(|step| get(step, "with").and_then(Value::as_mapping))
        .expect("the linux job reads the image's tags off docker/metadata-action");
    // metadata-action's own `latest` (flavor `latest=auto`) is off, so the
    // workflow's one line is the only one that tags it.
    let flavor = text(meta, "flavor").expect("the image's flavor is stated");
    assert!(flavor.lines().any(|line| line.trim() == "latest=false"), "{flavor}");
    let tags = text(meta, "tags").expect("the image's tags");
    let latest = tags.lines().map(str::trim).filter(|line| line.starts_with("type=raw,value=latest,")).collect::<Vec<_>>();
    let [latest] = latest.as_slice() else { panic!("one line tags the image `latest`: {tags}") };
    let latest = Value::String(latest.strip_prefix("type=raw,value=latest,enable=").expect("an `enable` condition").to_owned());
    let release = steps(job(jobs, "release"))
        .into_iter()
        .find(|step| text(step, "uses").unwrap_or("").starts_with("softprops/action-gh-release@"))
        .and_then(|step| get(step, "with").and_then(Value::as_mapping))
        .expect("the release job publishes with softprops/action-gh-release");
    let with = |name: &str| get(release, name).unwrap_or_else(|| panic!("the release states `{name}`"));

    for (reference, name, prerelease) in [("refs/tags/v0.11.3", "v0.11.3", false), ("refs/tags/v0.11.3-alpha.1", "v0.11.3-alpha.1", true), ("refs/tags/v1.0.0-rc.2", "v1.0.0-rc.2", true)] {
        let github = [("github.ref", reference), ("github.ref_name", name)];
        let is_release = evaluate(output("is_release"), &github).to_string();
        let is_prerelease = evaluate(output("prerelease"), &github).to_string();
        assert_eq!((is_release.as_str(), is_prerelease.as_str()), ("true", if prerelease { "true" } else { "false" }), "{name}");
        let needs = [("needs.version.outputs.is_release", is_release.as_str()), ("needs.version.outputs.prerelease", is_prerelease.as_str())];
        assert_eq!(evaluate(with("prerelease"), &needs), prerelease, "{name}: a GitHub prerelease");
        assert_eq!(evaluate(with("make_latest"), &needs), !prerelease, "{name}: the repository's latest release");
        assert_eq!(evaluate(&latest, &needs), !prerelease, "{name}: the image's `latest` tag");
    }
    let main = [("github.ref", "refs/heads/main"), ("github.ref_name", "main")];
    let (is_release, is_prerelease) = (evaluate(output("is_release"), &main).to_string(), evaluate(output("prerelease"), &main).to_string());
    let needs = [("needs.version.outputs.is_release", is_release.as_str()), ("needs.version.outputs.prerelease", is_prerelease.as_str())];
    assert!(!evaluate(&latest, &needs), "main tags no image `latest`");
}

/// The notes a `v*` tag's release is published with, and the `develop`
/// build's, name every format the built-in catalog's models ship in, the
/// models a server is started on or switched to (a speech model and the
/// diarizer are GGUFs, never loaded as the model): the alpha of 0.11.3
/// printed only `.ninfer` when Qwen4-35B-A3B came as one `.ignis` file
/// (GitHub #841).
#[test]
fn the_release_notes_name_every_format_the_catalogs_models_ship_in() {
    let workflow = workflow();
    let jobs = jobs(&workflow);
    let tag = steps(job(jobs, "release"))
        .into_iter()
        .find(|step| text(step, "uses").unwrap_or("").starts_with("softprops/action-gh-release@"))
        .and_then(|step| get(step, "with").and_then(Value::as_mapping))
        .and_then(|with| text(with, "body"))
        .expect("the release job publishes a body");
    let develop = steps(job(jobs, "prerelease"))
        .into_iter()
        .filter_map(|step| text(step, "run"))
        .find(|run| run.contains("## ignis development build"))
        .expect("the prerelease job writes the develop build's notes");
    let formats: BTreeSet<&str> = Catalog::built_in()
        .entries()
        .iter()
        .filter(|entry| entry.kind.is_none())
        .map(|entry| entry.artifact.rsplit_once('.').expect("an artifact's name has an extension").1)
        .collect();
    assert!(formats.contains("ninfer") && formats.contains("ignis"), "the catalog's formats: {formats:?}");
    for (which, notes) in [("the tag's release notes", tag), ("the develop build's notes", develop)] {
        for format in &formats {
            assert!(notes.contains(&format!("`.{format}`")), "{which} do not name `.{format}`:\n{notes}");
        }
    }
}
