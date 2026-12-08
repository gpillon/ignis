//! The paths only one machine knows (GitHub #893, #894): a model directory,
//! an artifact or a fixture that a machine-local test, a GPU test, an example
//! or a tool reads. The sources name none of them: each comes from its
//! environment variable alone, which `make` exports to every recipe from the
//! clone's `local.mk` (`MACHINE_PATHS` in `mk/config.mk`; `local.mk.example`
//! lists every one).

use std::ffi::OsString;
use std::path::PathBuf;

/// The path the environment variable `var` names; unset or empty, the path
/// `<VAR unset>`, which no file has (`<` and `>` are not allowed in a Windows
/// file name). A caller treats it as it treats any missing file: its own
/// branch for an absent fixture runs, a skip outside the GPU profile and a
/// failure under it (`ignis_core::gpu_profile::skip_or_fail`), and the path it
/// prints names the variable to set.
pub fn machine_path(var: &str) -> PathBuf {
    machine_path_from(var, std::env::var_os(var))
}

fn machine_path_from(var: &str, set: Option<OsString>) -> PathBuf {
    match set {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => PathBuf::from(format!("<{var} unset>")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_variable_is_the_path() {
        assert_eq!(machine_path_from("A_TEST_VARIABLE", Some("models/x.ninfer".into())), PathBuf::from("models/x.ninfer"));
    }

    /// No machine's path stands in: an unset variable, or an empty one (which
    /// would otherwise make a file name joined to it relative to the working
    /// directory), gives a path that names the variable and holds nothing.
    #[test]
    fn an_unset_or_empty_variable_is_a_path_that_names_it_and_holds_nothing() {
        for set in [None, Some(OsString::new())] {
            let path = machine_path_from("A_TEST_VARIABLE", set);
            assert_eq!(path, PathBuf::from("<A_TEST_VARIABLE unset>"));
            assert!(!path.join("x.ninfer").exists(), "{}", path.display());
        }
    }
}
