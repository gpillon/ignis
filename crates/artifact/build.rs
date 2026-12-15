//! Build script for the `ignis-artifact` crate.
//!
//! Pure-Rust by default: the `CpuDevice` mock is the ADR 0006 stand-in while
//! the RTX 5090 is held by the reference runner, so the default build links
//! nothing. When the `cuda` feature is enabled this links the kernel leaf's
//! static libraries (its own C ABI surface, which carries the flat C device
//! surface `kernel/src/device.cu`, plus the vendored reference substrate of
//! ADR 0010) and the CUDA runtime, building the leaf first. Never the
//! driver's own libraries (GitHub #329, below).
//!
//! The leaf is built on *every* run of this script, and this script re-runs
//! whenever any kernel source below changes. Both halves matter: until
//! GitHub #94 the build was skipped whenever `kernel/build/*.lib` merely
//! *existed*, and the only `rerun-if-changed` named the `kernel` directory
//! itself -- which cargo does not track recursively. Together those meant an
//! edited `.cu` was silently linked from the previous archive, and a binary
//! could carry a kernel many commits old while every test around it passed.
//! That is what invalidated the first G2 gate run (GitHub #93): the server
//! under measurement still prefilled a span one token at a time, the
//! pre-#84 behaviour, and looked ~175x slower than the reference.
//!
//! `kernel/build.ps1` is cmake + ninja, so a build with nothing to do costs
//! a few seconds and a real change is compiled. The `cuda` feature already
//! requires that toolchain (MSVC, Ninja, nvcc) -- there is no longer a path
//! where a stale archive stands in for it.
//!
//! Two hosts, one contract (GitHub #167): Windows runs `kernel/build.ps1`
//! through powershell and links `ignis_*.lib` plus the runtime's import lib
//! under `$CUDA_PATH/lib/x64`; Linux runs `kernel/build.sh` through bash and
//! links `libignis_*.a` plus the runtime under `$CUDA_HOME/lib64` (or an
//! environment-installed CUDA's `targets/<arch>-linux/lib`, GitHub #498). Only
//! the spellings differ -- the script that runs, the archives it must
//! produce, and the staleness rule above are the same on both.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Where the Linux link finds the CUDA runtime (GitHub #498), in a file of
/// its own so `tests/artifact_cpu/cuda_runtime_dir.rs` compiles the same choice.
#[path = "build/cuda_runtime.rs"]
mod cuda_runtime;

/// The kernel source trees whose contents force a leaf rebuild, relative to
/// `kernel/`. A whitelist rather than a walk of `kernel/` itself: the build
/// directory lives there too, and asking cargo to watch a file cmake writes
/// would rebuild on every single invocation, forever.
const KERNEL_SOURCE_ROOTS: &[&str] = &["src", "include", "tests", "vendor/src", "vendor/include"];

/// Files directly under `kernel/` that decide how the leaf is built. Both
/// host scripts are watched on both hosts: which one runs depends on the
/// target, but an edit to either is an edit to how this leaf is built.
const KERNEL_BUILD_FILES: &[&str] = &["CMakeLists.txt", "build.ps1", "build.sh"];

/// Emit a `rerun-if-changed` for every file under `dir`, recursively. A
/// missing or unreadable directory is silently skipped: the whitelist above
/// is a superset (`tests` is optional), and a directory that does not exist
/// cannot be the thing that went stale.
fn watch_tree(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            watch_tree(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn main() {
    // The Linux archive carries the CUDA runtime beside the binaries (GitHub
    // #965). The loader takes a runtime named in LD_LIBRARY_PATH first, then
    // the one in the binary's own directory, then the system's: a run path
    // (DT_RUNPATH, `--enable-new-dtags`), since the older DT_RPATH would come
    // before LD_LIBRARY_PATH.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,--enable-new-dtags,-rpath,$ORIGIN");
    }

    // The `cuda` feature gates all kernel linking; the default (CPU) build is
    // pure Rust and links nothing.
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let kernel_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("kernel");
    let build_dir = kernel_dir.join("build");
    // Two archives: the leaf's own C ABI surface and the vendored reference
    // substrate it is built on (ADR 0010, kernel/vendor/VENDOR.md).
    let libraries = ["ignis_kernel", "ignis_vendor"];

    // Declared before the build runs, so a build that fails still leaves
    // cargo watching the source that must change to fix it.
    for root in KERNEL_SOURCE_ROOTS {
        watch_tree(&kernel_dir.join(root));
    }
    for file in KERNEL_BUILD_FILES {
        println!("cargo:rerun-if-changed={}", kernel_dir.join(file).display());
    }
    // The CUDA architectures the leaf compiles for (GitHub #456): read by
    // kernel/CMakeLists.txt from the environment the script inherits, so a
    // change to it is a change to how the leaf is built.
    println!("cargo:rerun-if-env-changed=IGNIS_CUDA_ARCHITECTURES");

    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");

    // `bash kernel/build.sh` rather than executing the script directly: the
    // executable bit does not survive every checkout, and a worktree created
    // on Windows never carries it.
    let mut command = if windows {
        let script = kernel_dir.join("build.ps1");
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script.to_str().unwrap()]);
        // Only the two archives the link below uses, not the CTest
        // executables under kernel/tests/ (GitHub #460).
        c.arg("-ArchivesOnly");
        c
    } else {
        let mut c = Command::new("bash");
        c.arg(kernel_dir.join("build.sh"));
        c.arg("--archives-only");
        c
    };
    let script_name = if windows { "kernel/build.ps1" } else { "kernel/build.sh" };
    let out = command.output().unwrap_or_else(|e| panic!("failed to run {script_name}: {e}"));
    if !out.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&out.stdout));
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        panic!(
            "kernel leaf build failed ({}) — check the toolchain \
             (NINFER_WINDOWS_BUILD_NOTES.md on Windows; cmake + ninja + nvcc \
             under CUDA_HOME on Linux) and re-run",
            out.status
        );
    }
    // A build that reported success but produced no archive would otherwise
    // fail much later, as an opaque linker error.
    for name in libraries {
        let lib =
            build_dir.join(if windows { format!("{name}.lib") } else { format!("lib{name}.a") });
        if !lib.exists() {
            eprintln!("{}", String::from_utf8_lossy(&out.stdout));
            panic!("kernel leaf build reported success but {} is missing", lib.display());
        }
    }

    println!("cargo:rustc-link-search={}", build_dir.display());
    for name in libraries {
        println!("cargo:rustc-link-lib=static={name}");
    }
    // The two archives depend on each other (kernel/CMakeLists.txt says why),
    // and on ELF that is an ordering problem: ld walks its inputs once, so a
    // symbol `ignis_vendor` needs from `ignis_kernel` is undefined because
    // `ignis_kernel` was already behind it on the line. Naming the first one
    // again is the ordinary fix, and the second copy contributes nothing when
    // the first already resolved everything. The MSVC linker re-scans on its
    // own and needs no such help.
    if !windows {
        println!("cargo:rustc-link-lib=static={}", libraries[0]);
    }

    // Only the CUDA runtime is linked, never the driver's own libraries
    // (libcuda.so.1 / nvcuda.dll, libnvidia-ml.so.1 / nvml.dll), which ship
    // with the NVIDIA driver rather than the toolkit: a binary that names one
    // does not start on a machine without the driver -- on Linux the loader
    // refuses before `main` -- not even for `--help` or `model download`
    // (GitHub #329). The leaf reaches the driver API through the runtime
    // (kernel/src/cuda_driver_shim.cu) and opens NVML when it first reads it
    // (kernel/src/device.cu).
    if windows {
        // CUDA runtime (dynamic): the static library imports cudart symbols;
        // the import lib is resolved at link time, the DLL (cudart64_*.dll) at
        // runtime from the CUDA toolkit's bin/x64 directory.
        let cuda = env::var("CUDA_PATH")
            .unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1".into());
        let cuda_lib = PathBuf::from(&cuda).join("lib").join("x64");
        if cuda_lib.exists() {
            println!("cargo:rustc-link-search={}", cuda_lib.display());
            println!("cargo:rustc-link-lib=dylib=cudart");
        }
    } else {
        let cuda = env::var("CUDA_HOME")
            .or_else(|_| env::var("CUDA_PATH"))
            .unwrap_or_else(|_| "/usr/local/cuda".into());
        // A toolkit's lib64, else an environment-installed CUDA's
        // targets/<arch>-linux/lib; neither is refused here, naming both,
        // where it used to surface as a link error naming neither.
        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "x86_64".into());
        let cuda_lib = cuda_runtime::cudart_dir(Path::new(&cuda), &arch).unwrap_or_else(|why| panic!("{why}"));
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-lib=dylib=cudart");
        // The leaf opens NVML with dlopen (kernel/src/shared_library.cu),
        // which glibc before 2.34 keeps in libdl.
        println!("cargo:rustc-link-lib=dylib=dl");
        // The vendored substrate is C++ (std::string, std::vector, the
        // vtables and typeinfo of its exception types). On MSVC the Rust link
        // already pulls the CRT that carries all of it; the GNU toolchain
        // links libstdc++ only when asked.
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
}
