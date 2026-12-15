//! The Linux archive carries the CUDA runtime beside `ignis-bench` (GitHub
//! #965): a run path to the binary's own directory, as the build scripts of
//! `ignis-server` and `ignis-artifact` give theirs, which the loader reads
//! after LD_LIBRARY_PATH and before the system's libraries.

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,--enable-new-dtags,-rpath,$ORIGIN");
    }
}
