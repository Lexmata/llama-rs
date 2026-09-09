//! Log-subscriber installation for the crate's binaries.

/// Install the `tracing` subscriber for a binary.
///
/// Nothing in the library prints: it logs through `tracing`, and a
/// subscriber is what turns those records into output. Without one every
/// `tracing::warn!` in the crate is discarded, which is why several
/// warning sites had been written as `eprintln!` — they were the only way
/// an operator ever saw them. Installing this is what lets those go back
/// to being ordinary log records.
///
/// Defaults to `warn` so a normal run is quiet; `RUST_LOG` overrides it
/// (`RUST_LOG=llama_rs=debug`, say). Writes to stderr, leaving stdout for
/// generated tokens. Failure is ignored: a subscriber already installed by
/// an embedding process is not an error, and losing logs must never stop
/// inference.
///
/// Lives in the library rather than in each `main` so the policy has one
/// home: every binary shares this filter default, this writer and these
/// `try_init` semantics, and a change to any of them cannot reach one
/// binary without reaching the others.
pub fn install_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
}
