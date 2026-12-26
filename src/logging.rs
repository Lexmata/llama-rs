//! The startup log target, and log-subscriber installation for the crate's
//! binaries (the latter needs the `cli` feature).

/// `tracing` target for a binary's operator-facing startup milestones
/// (config file in use, bind address, model loaded, listening). The default
/// filter shows it at `info` while everything else stays at `warn`.
pub const STARTUP_TARGET: &str = "llama_rs::startup";

/// Install the `tracing` subscriber for a binary.
///
/// Nothing in the library prints: it logs through `tracing`, and a
/// subscriber is what turns those records into output. Without one every
/// `tracing::warn!` in the crate is discarded, which is why several
/// warning sites had been written as `eprintln!` — they were the only way
/// an operator ever saw them. Installing this is what lets those go back
/// to being ordinary log records.
///
/// Defaults to `warn` (plus [`STARTUP_TARGET`] at `info`) so a normal run
/// is quiet; `RUST_LOG` overrides it
/// (`RUST_LOG=llama_rs=debug`, say). Writes to stderr, leaving stdout for
/// generated tokens. Failure is ignored: a subscriber already installed by
/// an embedding process is not an error, and losing logs must never stop
/// inference.
///
/// Lives in the library rather than in each `main` so the policy has one
/// home: every binary shares this filter default, this writer and these
/// `try_init` semantics, and a change to any of them cannot reach one
/// binary without reaching the others.
#[cfg(feature = "cli")]
pub fn install_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(format!("warn,{STARTUP_TARGET}=info")));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
}
