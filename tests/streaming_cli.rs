//! Subprocess smoke tests for `llama-rs run --streaming` CLI flag validation.
//!
//! Invokes the `llama-rs` bin, which is `required-features = ["cli"]`; gate on
//! `cli` so these don't run (and fail) under feature sets that never build it.
#![cfg(feature = "cli")]

use assert_cmd::Command;

fn bin() -> Command {
    Command::cargo_bin("llama-rs").unwrap()
}

/// `--streaming-cache` is validated in `streaming_config_from_flags` before
/// the model path is ever resolved/opened (see `src/main.rs`'s `Run` arm),
/// so an invalid cache value fails fast with its own message even when the
/// model file doesn't exist. This keeps the test hermetic: no GGUF fixture
/// needed.
#[test]
fn cli_streaming_bad_cache_value_exits_nonzero() {
    bin()
        .args([
            "run",
            "nonexistent.gguf",
            "--streaming",
            "--streaming-cache",
            "bogus",
        ])
        .assert()
        .failure()
        .stderr(predicates::str::contains("streaming-cache"))
        .stderr(predicates::str::contains("bogus"));
}
