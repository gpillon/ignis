//! The CUDA builds turn on the server's `cuda` feature in a form cargo applies
//! to the server (GitHub #408). ignis-server has a dev-dependency on itself
//! (its integration tests' `fake-speech`), and cargo reads
//! `--features ignis-server/cuda` as a feature of that dependency, which a
//! build of the binaries never compiles: v0.9.0 and v0.9.1 shipped a server
//! that served the CPU mock while reporting ready, and no step failed. The
//! rule held here is the general one: no build recipe names a feature as
//! `<member>/<feature>` for a workspace member that has a dependency of its
//! own name. The release's check of the shipped binary
//! (`mk/cuda-build-check.sh`, tested by its own selftest) looks for the
//! warning only a build without `cuda` carries, so the last test holds that
//! text to the server's.

use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> String {
    // A checkout that turns LF into CRLF still holds the same recipe.
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

/// The `name` of a manifest's `[package]` table.
fn package_name(manifest: &str) -> Option<String> {
    let mut in_package = false;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            in_package = line == "[package]";
        } else if in_package && line.starts_with("name") {
            let (_, value) = line.split_once('=')?;
            return Some(value.trim().trim_matches('"').to_string());
        }
    }
    None
}

/// Whether a manifest has a dependency named after its own package, in any
/// of TOML's spellings: `name = { .. }` or `name.path = ".."` inside a
/// dependencies table, or a `[..dependencies.name]` table of its own. Cargo
/// allows that only as a dev-dependency, and it is what captures
/// `--features <name>/<feature>`.
fn depends_on_itself(manifest: &str) -> bool {
    let Some(name) = package_name(manifest) else {
        return false;
    };
    let mut in_dependencies = false;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            let table = line.trim_matches(['[', ']']);
            if table.ends_with(&format!("dependencies.{name}")) {
                return true;
            }
            in_dependencies = table.ends_with("dependencies");
        } else if in_dependencies
            && line.strip_prefix(name.as_str()).is_some_and(|rest| rest.trim_start().starts_with(['=', '.']))
        {
            return true;
        }
    }
    false
}

/// Whether a shell token passes the features flag: `Some("")` when the value
/// is the next token, `Some(value)` for `--features=value`. The flag starts
/// the token, or follows a comma or a parenthesis, as in Make's
/// `$(if $(c),--features x)`.
fn features_flag(token: &str) -> Option<&str> {
    for flag in ["--features", "-F"] {
        let Some(at) = token.rfind(flag) else {
            continue;
        };
        if at > 0 && !token[..at].ends_with([',', '(']) {
            continue;
        }
        let rest = &token[at + flag.len()..];
        if rest.is_empty() {
            return Some("");
        }
        if let Some(value) = rest.strip_prefix('=') {
            return Some(value);
        }
    }
    None
}

/// Every feature a recipe's text passes to `--features` or `-F`, one per
/// name. Comment lines are skipped, a line continued with `\` or a backtick
/// is read with the next one, and a quoted list may be separated by commas or
/// spaces.
fn features_named(text: &str) -> Vec<String> {
    let code: Vec<&str> = text.lines().filter(|line| !line.trim_start().starts_with('#')).collect();
    let code = code.join("\n").replace("\\\n", " ").replace("`\n", " ");
    let tokens: Vec<&str> = code.split_whitespace().collect();
    let mut named = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        let Some(inline) = features_flag(tokens[at]) else {
            at += 1;
            continue;
        };
        at += 1;
        let first = if inline.is_empty() {
            let Some(next) = tokens.get(at) else {
                break;
            };
            at += 1;
            *next
        } else {
            inline
        };
        let mut value = first.to_string();
        // A quoted list runs to the token that closes the quote.
        if let Some(quote) = first.chars().next().filter(|c| *c == '"' || *c == '\'') {
            while (value.len() < 2 || !value.ends_with(quote)) && at < tokens.len() {
                value.push(' ');
                value.push_str(tokens[at]);
                at += 1;
            }
        }
        for feature in value.split([',', ' ']) {
            let feature = feature.trim_matches(|c| matches!(c, '"' | '\'' | '`' | ')'));
            if !feature.is_empty() {
                named.push(feature.to_string());
            }
        }
    }
    named
}

/// The files that build ignis or check a build: the Containerfile, the
/// Makefile and everything under `mk/`, the workflows. `scripts/` drives only
/// local runs, and the release workflow skips a push that touches nothing else.
fn recipes(repo: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else {
                out.push(path);
            }
        }
    }
    let mut files = vec![repo.join("Containerfile"), repo.join("Makefile")];
    walk(&repo.join("mk"), &mut files);
    walk(&repo.join(".github/workflows"), &mut files);
    for path in &files[..2] {
        assert!(path.is_file(), "{} is missing", path.display());
    }
    files
}

#[test]
fn no_build_recipe_names_a_feature_through_a_member_that_depends_on_itself() {
    let repo = repo();
    let mut self_dependent = Vec::new();
    for entry in std::fs::read_dir(repo.join("crates")).unwrap().flatten() {
        let Ok(manifest) = std::fs::read_to_string(entry.path().join("Cargo.toml")) else {
            continue;
        };
        if depends_on_itself(&manifest) {
            self_dependent.push(package_name(&manifest).unwrap());
        }
    }
    // The member that broke v0.9.0 and v0.9.1; without it the rule below
    // would hold of nothing. If ignis-server stops depending on itself, this
    // assertion goes with it.
    assert!(
        self_dependent.iter().any(|name| name == "ignis-server"),
        "crates/server/Cargo.toml no longer reads as depending on itself; self-dependent members found: {self_dependent:?}"
    );
    let mut wrong = Vec::new();
    for path in recipes(&repo) {
        for feature in features_named(&read(&path)) {
            for member in &self_dependent {
                if feature.starts_with(&format!("{member}/")) {
                    wrong.push(format!("{}: --features {feature}", path.strip_prefix(&repo).unwrap_or(&path).display()));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "cargo applies these to a dev-dependency a build never compiles, not to the member: {}. \
         Name the member's own feature (`-p <member> --features <feature>`, or `--workspace --features <feature>`).",
        wrong.join("; ")
    );
}

#[test]
fn the_scan_finds_the_form_that_shipped_without_cuda() {
    // The spellings v0.9.0 and v0.9.1 were built with: the Containerfile's
    // build stage and the release workflow's Windows build.
    let containerfile = "RUN cargo build --release --locked --target x86_64-unknown-linux-gnu \\\n        --workspace --features ignis-server/cuda \\\n    && strip x\n";
    let windows = "        run: |\n          cargo build --release --locked --target x86_64-pc-windows-msvc `\n            --workspace --features ignis-server/cuda\n";
    assert_eq!(features_named(containerfile), ["ignis-server/cuda"]);
    assert_eq!(features_named(windows), ["ignis-server/cuda"]);
    // The Makefile's workspace features, the other forms cargo takes, and a
    // comment that names the spelling without passing it.
    assert_eq!(
        features_named("WORKSPACE_FEATURES := $(if $(filter 1,$(CUDA)),--features ignis-server/cuda)\n"),
        ["ignis-server/cuda"]
    );
    assert_eq!(features_named("cargo check --features=cuda,ignis-core/logits-capture"), ["cuda", "ignis-core/logits-capture"]);
    assert_eq!(features_named("cargo build -F \"cuda ignis-server/cuda\" --workspace"), ["cuda", "ignis-server/cuda"]);
    assert_eq!(features_named("cargo build --features \\\n  ignis-server/cuda"), ["ignis-server/cuda"]);
    assert_eq!(features_named("$(if $(filter 1,$(CUDA)),--features=ignis-server/cuda)"), ["ignis-server/cuda"]);
    assert!(features_named("cargo build --no-default-features --workspace").is_empty());
    assert!(features_named("# never `--features ignis-server/cuda` here\n").is_empty());

    let manifest = "[package]\nname = \"ignis-server\"\n\n[dev-dependencies]\nignis-server = { path = \".\", features = [\"fake-speech\"] }\n";
    assert_eq!(package_name(manifest).as_deref(), Some("ignis-server"));
    assert!(depends_on_itself(manifest));
    assert!(depends_on_itself("[package]\nname = \"ignis-server\"\n\n[dev-dependencies.ignis-server]\npath = \".\"\n"));
    assert!(depends_on_itself("[package]\nname = \"ignis-server\"\n\n[dev-dependencies]\nignis-server.path = \".\"\n"));
    assert!(!depends_on_itself("[package]\nname = \"ignis-server\"\n\n[dependencies]\nignis-server-x = \"1\"\n"));
    assert!(!depends_on_itself("[package]\nname = \"ignis-server\"\n\n[features]\nignis-server = []\n"));
}

#[test]
fn the_release_check_looks_for_the_warning_only_a_build_without_cuda_carries() {
    let repo = repo();
    let script = read(&repo.join("mk/cuda-build-check.sh"));
    let marker = script
        .lines()
        .find_map(|line| line.strip_prefix("marker='")?.strip_suffix('\''))
        .expect("mk/cuda-build-check.sh declares marker='...'");
    let load = read(&repo.join("crates/server/src/load.rs"));
    assert!(load.contains(marker), "crates/server/src/load.rs no longer says {marker:?}: the release check would pass any build");
    for recipe in ["Containerfile", ".github/workflows/release.yml"] {
        assert!(read(&repo.join(recipe)).contains("bash mk/cuda-build-check.sh "), "{recipe} no longer runs mk/cuda-build-check.sh");
    }
}

/// #512 (the review of spec #503): the check reads a binary's 8.6 SASS with
/// cuobjdump and refuses a build it cannot read, so the Containerfile's build
/// stage makes sure the toolkit's cuobjdump is there, installing its package
/// if the devel image lacks it, and points the check at it before the build
/// that runs the check.
#[test]
fn the_container_build_stage_holds_the_cuobjdump_the_check_reads() {
    let text = read(&repo().join("Containerfile"));
    let stage = text.split(" AS build\n").nth(1).and_then(|rest| rest.split("\nFROM ").next()).expect("a build stage");
    let cuobjdump = "/usr/local/cuda/bin/cuobjdump";
    assert!(stage.contains(&format!("test -x {cuobjdump} || {{ apt-get update")), "{stage}");
    assert!(stage.contains("\"cuda-cuobjdump-$(echo \"$CUDA_VERSION\""), "the toolkit's own package: {stage}");
    let pointed = stage.find(&format!("ENV IGNIS_CUOBJDUMP={cuobjdump}\n")).expect("the check is pointed at it");
    let checked = stage.find("bash mk/cuda-build-check.sh ").expect("the stage runs the check");
    assert!(pointed < checked, "pointed at before the check runs");
}

/// Each host checks every binary it packages (#482): the three carry the
/// kernel leaf's machine code (the server all of it, the bench and the
/// inspector the device objects they link), and the server alone can carry
/// the mock's warning.
#[test]
fn the_release_check_runs_on_every_packaged_binary() {
    let repo = repo();
    for recipe in ["Containerfile", ".github/workflows/release.yml"] {
        let text = read(&repo.join(recipe)).replace("\\\n", " ");
        let checked: Vec<&str> = text
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .filter_map(|line| line.split_once("bash mk/cuda-build-check.sh ").map(|(_, rest)| rest.split("&&").next().unwrap()))
            .collect();
        assert_eq!(checked.len(), 1, "{recipe} runs the check once: {checked:?}");
        for binary in ["ignis-server", "ignis-bench", "ignis-artifact-inspect"] {
            assert!(checked[0].contains(binary), "{recipe} packages {binary} without checking it: {}", checked[0]);
        }
    }
}

/// The lines of a workflow's top-level `env:` block.
fn workflow_env(workflow: &str) -> Vec<&str> {
    workflow
        .lines()
        .skip_while(|line| *line != "env:")
        .skip(1)
        .take_while(|line| line.is_empty() || line.starts_with(' ') || line.starts_with('#'))
        .collect()
}

/// What the `linux` job's leg for `arch` gives each docker build as `key`: the
/// workflow environment's entry that the leg names.
fn linux_leg_list<'a>(workflow: &'a str, arch: &str, key: &str) -> &'a str {
    linux_named_leg_list(workflow, arch, "\"\"", key)
}

/// The same for the leg of `arch` whose `suffix` is `suffix`, as the matrix
/// writes it: `""` for an architecture's first build, `-archs-80-120a` for
/// the x86-64 build for another list (GitHub #953).
fn linux_named_leg_list<'a>(workflow: &'a str, arch: &str, suffix: &str, key: &str) -> &'a str {
    let leg = workflow
        .split(&format!("          - arch: {arch}\n"))
        .skip(1)
        .map(|leg| leg.split("\n          - ").next().unwrap())
        .map(|leg| leg.split("\n    name: ").next().unwrap())
        .find(|leg| leg.lines().any(|line| line.strip_prefix("            suffix: ") == Some(suffix)))
        .unwrap_or_else(|| panic!("the linux job has a leg for {arch} with the suffix {suffix}"));
    let name = leg
        .lines()
        .find_map(|line| line.strip_prefix(&format!("            {key}: ")))
        .unwrap_or_else(|| panic!("the {arch} leg names its `{key}`"));
    workflow_env(workflow)
        .into_iter()
        .find_map(|line| line.strip_prefix(&format!("  {name}: ")))
        .unwrap_or_else(|| panic!("release.yml's top-level env sets {name}"))
}

/// Every x86-64 release artifact carries machine code for RTX 30 and RTX 40
/// cards (8.6) as well as for Blackwell (12.0) (#482), and the arm64 ones for
/// the DGX Spark (12.1) alone (#965). Each list is set once, in the
/// release workflow's own environment, where the Windows build and the check
/// after it read it; the Linux builds and their checks read it inside the
/// Containerfile, from the build argument. Both docker builds pass it: they
/// are one compile only while their build arguments are the same (ADR 0032),
/// and the runtime image would otherwise be a second, `120a`-only, build.
/// The x86-64 Linux build is made a second time for 8.0 and 12.0 (#953), from
/// a list of its own: the first build's stays `86;120a`.
#[test]
fn the_release_builds_every_artifact_for_86_and_120a_and_the_arm64_ones_for_121a() {
    let workflow = read(&repo().join(".github/workflows/release.yml"));
    assert!(
        workflow_env(&workflow).contains(&"  IGNIS_CUDA_ARCHITECTURES: \"86;120a\""),
        "release.yml's top-level env no longer sets IGNIS_CUDA_ARCHITECTURES: \"86;120a\""
    );
    let docker_builds = workflow.matches("uses: docker/build-push-action@").count();
    let passing = workflow.matches(" CUDA_ARCHITECTURES=${{ env[matrix.architectures] }}\n").count();
    assert!(docker_builds >= 2, "release.yml builds the Linux binaries and the image with docker/build-push-action");
    assert_eq!(passing, docker_builds, "every docker build in release.yml passes CUDA_ARCHITECTURES from the workflow's list");
    assert_eq!(linux_leg_list(&workflow, "amd64", "architectures"), "\"86;120a\"");
    assert_eq!(linux_leg_list(&workflow, "arm64", "architectures"), "\"121a\"");
    assert_eq!(linux_named_leg_list(&workflow, "amd64", "-archs-80-120a", "architectures"), "\"80;120a\"");
    // The Windows leaf cache: a build directory for another list restored
    // under an exact key would be compiled again on every run, and never saved.
    let key = workflow.lines().find(|line| line.trim_start().starts_with("key: kernel-")).expect("release.yml caches kernel/build");
    assert!(key.contains("${{ env.IGNIS_CUDA_ARCHITECTURES }}"), "the kernel cache key does not name the list: {key}");
}

/// The release requires machine code for 8.6 and for 12.0 of every x86-64
/// binary it packages, and for 12.1 of every arm64 one (#965), whatever list
/// its builds were given (spec #474, #482). The
/// requirement is its own entry of the workflow's environment, never read
/// from IGNIS_CUDA_ARCHITECTURES: a change to the build's list that drops an
/// architecture is refused by the check, not checked against itself. Each
/// host's check is passed it as `--require`, the Windows job from the
/// workflow's environment, the Linux build inside the Containerfile from a
/// build argument both docker builds pass, whose empty default leaves a
/// container build from a checkout checking its own list.
#[test]
fn the_release_check_requires_its_architectures_whatever_the_build_list() {
    let repo = repo();
    let workflow = read(&repo.join(".github/workflows/release.yml"));
    assert!(
        workflow_env(&workflow).contains(&"  IGNIS_CUDA_REQUIRED_ARCHITECTURES: \"86;120a\""),
        "release.yml's top-level env no longer sets IGNIS_CUDA_REQUIRED_ARCHITECTURES: \"86;120a\""
    );
    let docker_builds = workflow.matches("uses: docker/build-push-action@").count();
    let passing = workflow.matches(" CUDA_REQUIRED_ARCHITECTURES=${{ env[matrix.required] }}\n").count();
    assert_eq!(passing, docker_builds, "every docker build in release.yml passes the release's requirement to the Containerfile");
    for (arch, entry, list) in [
        ("amd64", "IGNIS_CUDA_REQUIRED_ARCHITECTURES", "\"86;120a\""),
        ("arm64", "IGNIS_CUDA_REQUIRED_ARCHITECTURES_ARM64", "\"121a\""),
    ] {
        assert!(workflow.contains(&format!("            required: {entry}\n")), "the {arch} leg is held to {entry}, not to its build's list");
        assert_eq!(linux_leg_list(&workflow, arch, "required"), list);
    }
    assert!(
        workflow.contains("            required: IGNIS_CUDA_REQUIRED_ARCHITECTURES_80\n"),
        "the 80;120a leg is held to IGNIS_CUDA_REQUIRED_ARCHITECTURES_80, not to its build's list"
    );
    assert_eq!(linux_named_leg_list(&workflow, "amd64", "-archs-80-120a", "required"), "\"80;120a\"");
    let containerfile = read(&repo.join("Containerfile"));
    assert!(containerfile.lines().any(|line| line == "ARG CUDA_REQUIRED_ARCHITECTURES="), "the Containerfile's requirement has an empty default");
    for (recipe, text, required) in [
        (".github/workflows/release.yml", &workflow, "--require \"$IGNIS_CUDA_REQUIRED_ARCHITECTURES\" "),
        ("Containerfile", &containerfile, "--require \"$CUDA_REQUIRED_ARCHITECTURES\" "),
    ] {
        let check = text
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .find_map(|line| line.split_once("bash mk/cuda-build-check.sh ").map(|(_, rest)| rest))
            .unwrap_or_else(|| panic!("{recipe} no longer runs mk/cuda-build-check.sh"));
        assert!(check.starts_with(required), "{recipe}'s check is not passed the release's requirement: {check}");
    }
}

/// A build from a checkout is unchanged by the release's list (#482): the
/// leaf's own default and the Containerfile's stay `120a` alone, no make file
/// names a list, and the check asks for the leaf's default when none is set.
#[test]
fn a_build_from_a_checkout_stays_120a_alone() {
    let repo = repo();
    let cmake = read(&repo.join("kernel/CMakeLists.txt"));
    assert!(cmake.contains("if(IGNIS_CUDA_ARCHITECTURES STREQUAL \"\")\n  set(IGNIS_CUDA_ARCHITECTURES 120a)\nendif()"));
    let containerfile = read(&repo.join("Containerfile"));
    assert!(containerfile.lines().any(|line| line == "ARG CUDA_ARCHITECTURES="), "the Containerfile's CUDA_ARCHITECTURES has a default");
    assert!(containerfile.lines().any(|line| line == "ENV IGNIS_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}"));
    let mut makefiles = vec![repo.join("Makefile")];
    for dir in [repo.join("mk"), repo.join("mk/os")] {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            if entry.path().extension().is_some_and(|ext| ext == "mk") {
                makefiles.push(entry.path());
            }
        }
    }
    assert!(makefiles.len() > 2, "no make files found under mk/");
    for path in makefiles {
        assert!(!read(&path).contains("IGNIS_CUDA_ARCHITECTURES"), "{} names the CUDA architectures", path.display());
    }
    let check = read(&repo.join("mk/cuda-build-check.sh"));
    assert!(check.contains("list=${IGNIS_CUDA_ARCHITECTURES:-120a}"), "the check's default is not the leaf's");
}

/// One line of `mk/full-rate-kernels.txt`: its role, the kernel's name, the
/// source file it names (covered kernels) and the comment after `#`.
struct Listed {
    role: String,
    name: String,
    file: Option<String>,
    comment: String,
}

fn full_rate_list(repo: &Path) -> Vec<Listed> {
    let mut listed = Vec::new();
    for line in read(&repo.join("mk/full-rate-kernels.txt")).lines() {
        let (code, comment) = line.split_once('#').unwrap_or((line, ""));
        let words: Vec<&str> = code.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        assert!(words.len() >= 2 && words.len() <= 3, "mk/full-rate-kernels.txt: cannot read `{line}`");
        listed.push(Listed {
            role: words[0].to_string(),
            name: words[1].to_string(),
            file: words.get(2).map(|file| file.to_string()),
            comment: comment.to_string(),
        });
    }
    listed
}

/// Every `.cu`, `.cuh` and `.h` source under a directory.
fn kernel_sources(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(kernel_sources(&path));
        } else if path.extension().is_some_and(|ext| ext == "cu" || ext == "cuh" || ext == "h") {
            found.push(path);
        }
    }
    found
}

/// The names of the `__global__` functions of a CUDA source: the identifier
/// before the first `(` once `__launch_bounds__(..)` is cut out of the
/// declaration, whichever side of `__global__` it stands on.
fn kernels_declared(source: &str) -> Vec<String> {
    let mut names = Vec::new();
    for (at, _) in source.match_indices("__global__") {
        let mut declaration = String::new();
        let mut rest = &source[at + "__global__".len()..];
        // Up to the first `(` that is not `__launch_bounds__(`'s own, skipping its arguments.
        loop {
            let Some(open) = rest.find('(') else {
                break;
            };
            let head = &rest[..open];
            if head.trim_end().ends_with("__launch_bounds__") {
                let mut depth = 0;
                let mut end = open;
                for (i, c) in rest[open..].char_indices() {
                    match c {
                        '(' => depth += 1,
                        ')' => {
                            depth -= 1;
                            if depth == 0 {
                                end = open + i + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                declaration.push_str(&head.replace("__launch_bounds__", ""));
                rest = &rest[end..];
            } else {
                declaration.push_str(head);
                break;
            }
        }
        if let Some(name) = declaration.split_whitespace().last() {
            names.push(name.to_string());
        }
    }
    names
}

#[test]
fn the_scan_reads_the_kernel_names_of_every_declaration_form() {
    let source = "__global__ void __launch_bounds__(kThreads, 1) a_kernel(int x) {}\n\
                  __global__ void b_kernel(int x);\n\
                  __launch_bounds__(kernel_dims<N>::THREADS, 4) __global__\n    void c_kernel(const float* y) {}\n\
                  template <int K> __global__ __launch_bounds__(kThreads) void d_kernel(int x) {}\n";
    assert_eq!(kernels_declared(source), ["a_kernel", "b_kernel", "c_kernel", "d_kernel"]);
}

/// The full-rate rule's list is one place (#503, #512): every `__global__`
/// function of a source file it names has its line, so a kernel added to one
/// of those files is held to the rule or the test says so, and every listed
/// kernel is in the file its line names. Each exception names the issue
/// that decided it (#488's, #642's), and no kernel is listed twice.
#[test]
fn the_full_rate_list_holds_every_kernel_of_the_files_it_names() {
    let repo = repo();
    let listed = full_rate_list(&repo);
    let mut seen = std::collections::HashSet::new();
    for line in &listed {
        assert!(["mma", "cuda", "exempt", "control"].contains(&line.role.as_str()), "{}: unknown role {}", line.name, line.role);
        assert!(seen.insert(line.name.clone()), "{} is listed twice", line.name);
        match line.role.as_str() {
            // A covered kernel names its source file, unless that file holds kernels this list does
            // not name (#948: the check holds every kernel of the build anyway); the test below
            // then finds the kernel in the sources.
            "mma" | "cuda" => {}
            _ => assert!(line.file.is_none(), "{}: only a covered kernel names a source file", line.name),
        }
        if line.role == "exempt" {
            let issue = line.comment.trim_start().strip_prefix('#').and_then(|rest| rest.split_once(':')).map(|(issue, _)| issue);
            assert!(
                issue.is_some_and(|issue| !issue.is_empty() && issue.bytes().all(|b| b.is_ascii_digit())),
                "{}: an exception names the issue that decided it (`# #<issue>: ...`)",
                line.name
            );
        }
    }
    assert!(listed.iter().any(|line| line.role == "control"), "the list holds the negative control");
    assert!(listed.iter().any(|line| line.role == "mma"), "the list holds a GEMM or band kernel");
    let mut files: Vec<&str> = listed.iter().filter_map(|line| line.file.as_deref()).collect();
    files.sort();
    files.dedup();
    assert!(files.len() >= 3, "the dense prefill, the band and the split conv are named: {files:?}");
    // A covered kernel with no file is declared by some kernel source: a rename leaves the list.
    let sources = kernel_sources(&repo.join("kernel/src"));
    let declared_anywhere: Vec<String> = sources.iter().flat_map(|source| kernels_declared(&read(source))).collect();
    for line in listed.iter().filter(|line| matches!(line.role.as_str(), "mma" | "cuda") && line.file.is_none()) {
        assert!(declared_anywhere.contains(&line.name), "mk/full-rate-kernels.txt lists {}, which no kernel source declares", line.name);
    }
    for file in files {
        let declared = kernels_declared(&read(&repo.join(file)));
        assert!(!declared.is_empty(), "{file} declares no kernel");
        for name in &declared {
            assert!(
                listed.iter().any(|line| &line.name == name && line.file.as_deref() == Some(file)),
                "{file} declares {name}, which mk/full-rate-kernels.txt does not list for it (docs/agents/testing.md, \"A new kernel and the full-rate rule\")"
            );
        }
        for line in listed.iter().filter(|line| line.file.as_deref() == Some(file)) {
            assert!(declared.contains(&line.name), "mk/full-rate-kernels.txt lists {} for {file}, which does not declare it", line.name);
        }
    }
}

/// #948: the check holds every kernel of the `86` cubin, not only the listed files, and the
/// two prompt routes of spec #926 that a guard in code keeps off 8.x (`kernel/src/full_rate.h`)
/// are held by the check too: each has its `cuda` line and is a kernel of its source, and
/// every kernel of `qsa_sparse.cu` that predates them and runs BF16 MMA is an exception
/// that names #488.
#[test]
fn the_check_holds_every_kernel_and_the_guarded_prompt_routes() {
    let repo = repo();
    let listed = full_rate_list(&repo);
    for (name, file) in [("score_mma_kernel", "kernel/src/flash_next/indexer.cu"), ("pair_prompt_attend_kernel", "kernel/src/flash_next/qsa_sparse.cu")] {
        let line = listed.iter().find(|line| line.name == name).unwrap_or_else(|| panic!("mk/full-rate-kernels.txt does not list {name}"));
        assert_eq!(line.role, "cuda", "{name}: held as a CUDA-core kernel, its 8.x code a trap");
        assert!(kernels_declared(&read(&repo.join(file))).iter().any(|kernel| kernel == name), "{name} is no kernel of {file}");
    }
    let sparse = kernels_declared(&read(&repo.join("kernel/src/flash_next/qsa_sparse.cu")));
    for name in ["attend_kernel", "staged_attend_kernel", "staged_prompt_attend_kernel", "dense_prompt_attend_kernel"] {
        assert!(sparse.iter().any(|kernel| kernel == name), "{name} is no kernel of qsa_sparse.cu");
        let line = listed.iter().find(|line| line.name == name).unwrap_or_else(|| panic!("mk/full-rate-kernels.txt does not list {name}"));
        assert_eq!(line.role, "exempt", "{name}");
        assert!(line.comment.trim_start().starts_with("#488:"), "{name}: {}", line.comment);
    }
    let check = read(&repo.join("mk/cuda-build-check.sh"));
    assert!(check.contains("r = listed ? role[b] : \"unlisted\""), "the check no longer holds a kernel that is in no line of the list");
    let selftest = read(&repo.join("mk/cuda-build-check-selftest.sh"));
    assert!(selftest.contains("a new unlisted f32-accumulate HMMA kernel is refused by name"), "the selftest no longer holds an unlisted kernel");
}

/// GitHub #862: Qwen4-35B-A3B's trellis file loads on cards older than
/// Blackwell, so the release's check reports its expert kernels' sm_86 code:
/// each expert GEMM, the decode round's and the prompt's on both its routes
/// (HMMA with an f32 accumulator), is an exception parked on #884, which
/// converts them, and each is a kernel the expert sources declare, so a
/// renamed one leaves the list.
#[test]
fn qwen4_35b_a3bs_expert_kernels_are_exceptions_parked_on_884() {
    let repo = repo();
    let listed = full_rate_list(&repo);
    let declared: Vec<String> =
        ["kernel/src/moe_decode.cu", "kernel/src/moe_prefill.cu"].iter().flat_map(|file| kernels_declared(&read(&repo.join(file)))).collect();
    for name in ["experts_decode_kernel", "prefill_gate_up_kernel", "prefill_down_kernel", "prepared_gate_up_kernel", "prepared_down_kernel"] {
        let line = listed.iter().find(|line| line.name == name).unwrap_or_else(|| panic!("mk/full-rate-kernels.txt does not list {name}"));
        assert_eq!(line.role, "exempt", "{name}");
        assert!(line.comment.trim_start().starts_with("#884:"), "{name}: {}", line.comment);
        assert!(declared.iter().any(|kernel| kernel == name), "{name} is no kernel of the expert sources");
    }
}

/// The release check holds an `86` build to the list: the check reads the
/// list from the one file, and the selftest, which the release workflow runs
/// on both hosts, covers a forbidden form and the negative control.
#[test]
fn the_release_check_reads_the_full_rate_list_and_the_selftest_covers_it() {
    let repo = repo();
    let check = read(&repo.join("mk/cuda-build-check.sh"));
    assert!(check.contains("full-rate-kernels.txt"), "the check no longer reads mk/full-rate-kernels.txt");
    assert!(check.contains("-sass -arch sm_86"), "the check no longer dumps the sm_86 SASS");
    let selftest = read(&repo.join("mk/cuda-build-check-selftest.sh"));
    for case in ["(the negative control)", "is refused, kernel and opcode named", "a passing build is read"] {
        assert!(selftest.contains(case), "the selftest no longer covers: {case}");
    }
    assert!(read(&repo.join(".github/workflows/release.yml")).contains("bash mk/cuda-build-check-selftest.sh"));
}
