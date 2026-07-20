//! Smoke tests for the standalone `llama-rs-server` binary's CLI wiring.

use std::process::Command;

#[test]
fn help_lists_expected_flags() {
    let output = Command::new(env!("CARGO_BIN_EXE_llama-rs-server"))
        .arg("--help")
        .output()
        .expect("failed to run llama-rs-server --help");
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    for flag in ["--host", "--port", "--config", "<MODEL>"] {
        assert!(help.contains(flag), "missing {flag} in --help:\n{help}");
    }
}

#[test]
fn missing_model_arg_is_an_error() {
    let output = Command::new(env!("CARGO_BIN_EXE_llama-rs-server"))
        .output()
        .expect("failed to run llama-rs-server");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("<MODEL>"),
        "expected usage error:\n{stderr}"
    );
}
