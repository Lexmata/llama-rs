//! The `[cluster]` configuration section for the gateway/worker roles.
//!
//! M1 needs only a role, a mode, a shared secret, a static seed list and the
//! worker port. Discovery, the interconnect prefix, the routing policy and the
//! pipeline layer ranges land in M2/M3/M4; the raw section is deserialized
//! without `deny_unknown_fields`, so a config written for a later milestone
//! still parses here instead of being rejected by an older binary.

use std::fmt;

use serde::Deserialize;

/// Which side of the cluster this process runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Serves the OpenAI surface and routes to peers.
    Gateway,
    /// Serves `Peer.Generate` over a locally loaded model.
    Worker,
}

/// A gateway's routing mode. A worker declares its own role in `Hello`; the
/// section's `mode` is the gateway's business.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Workers run the whole fused model, one sequence at a time.
    Replica,
    /// Workers hold a layer range (M4).
    Pipeline,
}

/// The env var a binary consults to allow a literal secret for local
/// development. The spec refuses a literal by default so a checkpoint's
/// published `cluster` value cannot be an offline guessing oracle.
///
/// The binary's `--role` wiring reads it; `ClusterSection` itself arrives
/// already resolved, so the parsing edge owns the policy and tests can vary it.
pub const ALLOW_LITERAL_SECRET_ENV: &str = "LLAMA_CLUSTER_ALLOW_LITERAL_SECRET";

/// The spec's floor for a shared secret: 32 random bytes. A literal secret is
/// refused outright outside the dev flag; `from_bytes` (an in-process caller)
/// bypasses the floor.
pub const MIN_SECRET_BYTES: usize = 32;

/// The one message every `env:` / `file:` resolution failure reports, so the
/// error text cannot be used to probe whether a secret source exists.
const SECRET_RESOLUTION_FAILED: &str = "secret could not be resolved from the configured source";

/// A `[cluster]` configuration failure.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("invalid [cluster] config: {0}")]
    Toml(#[from] toml::de::Error),

    #[error("cluster secret: {0}")]
    Secret(String),

    #[error("a gateway Router requires role = \"gateway\", got {0:?}")]
    WrongRole(Role),

    #[error("pipeline mode is M4; M1 routes replica peers only")]
    PipelineUnsupported,

    #[error("a gateway needs at least one [[cluster.seed]] address")]
    NoSeeds,
}

/// A shared cluster secret, resolved from `env:VAR` or `file:path`.
///
/// The bytes are never formatted by `Debug`, so a `tracing` call that logs a
/// config value cannot leak the secret.
#[derive(Clone)]
pub struct Secret {
    bytes: Vec<u8>,
}

impl Secret {
    /// A secret from bytes the caller already holds (an embedder, a test).
    /// Skips the spec parsing and the length floor.
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            bytes: bytes.into(),
        }
    }

    /// Resolve a secret spec: `env:VAR`, `file:path`, or a literal that is
    /// accepted only when `allow_literal` is set.
    ///
    /// `env:` and `file:` are held to [`MIN_SECRET_BYTES`]; a trailing newline
    /// is stripped so a secret written with `echo` matches one read from the
    /// environment. Every failure (an unset variable, an unreadable file, a
    /// value below the floor) reports the same message, so a caller cannot
    /// use the error text to distinguish "the secret exists but is wrong"
    /// from "the source is absent".
    pub fn parse(spec: &str, allow_literal: bool) -> Result<Self, ConfigError> {
        if let Some(var) = spec.strip_prefix("env:") {
            if var.is_empty() {
                return Err(ConfigError::Secret(SECRET_RESOLUTION_FAILED.to_string()));
            }
            let value = std::env::var(var)
                .map_err(|_| ConfigError::Secret(SECRET_RESOLUTION_FAILED.to_string()))?;
            return Self::from_entropy(value.into_bytes());
        }
        if let Some(path) = spec.strip_prefix("file:") {
            if path.is_empty() {
                return Err(ConfigError::Secret(SECRET_RESOLUTION_FAILED.to_string()));
            }
            let bytes = std::fs::read(path)
                .map_err(|_| ConfigError::Secret(SECRET_RESOLUTION_FAILED.to_string()))?;
            return Self::from_entropy(bytes);
        }
        if spec.is_empty() {
            return Err(ConfigError::Secret(SECRET_RESOLUTION_FAILED.to_string()));
        }
        if allow_literal {
            return Ok(Self {
                bytes: spec.as_bytes().to_vec(),
            });
        }
        Err(ConfigError::Secret(
            "a literal secret is refused outside the dev flag; use env:VAR or file:/path"
                .to_string(),
        ))
    }

    /// The resolved bytes, for the challenge-response M2 will sign.
    ///
    /// Crate-private until M2's signing is the first out-of-module reader;
    /// only this module's tests read it in M1, so the allow is explicit
    /// rather than a silent unused method.
    #[allow(dead_code)]
    pub(crate) fn expose(&self) -> &[u8] {
        &self.bytes
    }

    fn from_entropy(mut bytes: Vec<u8>) -> Result<Self, ConfigError> {
        while matches!(bytes.last(), Some(b'\n' | b'\r')) {
            bytes.pop();
        }
        if bytes.len() < MIN_SECRET_BYTES {
            return Err(ConfigError::Secret(SECRET_RESOLUTION_FAILED.to_string()));
        }
        Ok(Self { bytes })
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Secret")
            .field("bytes", &format!("<{} bytes redacted>", self.bytes.len()))
            .finish()
    }
}

/// The resolved `[cluster]` section.
///
/// All fields are `pub` so a binary assembling the section from CLI flags
/// (Task 6) and a config-file reader can both produce it.
#[derive(Debug)]
pub struct ClusterSection {
    pub role: Role,
    pub mode: Mode,
    pub secret: Secret,
    /// Static peer addresses, used in M1 as the whole peer set and in M2+ as
    /// the fallback when mDNS yields nothing.
    pub seeds: Vec<String>,
    pub peer_port: u16,
}

impl ClusterSection {
    /// Parse a config document containing a `[cluster]` table.
    ///
    /// `allow_literal_secret` gates a literal `secret = "..."`; the binary
    /// decides it from [`ALLOW_LITERAL_SECRET_ENV`], so the policy is not
    /// buried in a `Deserialize` impl that tests cannot vary.
    pub fn from_toml_str(text: &str, allow_literal_secret: bool) -> Result<Self, ConfigError> {
        #[derive(Deserialize)]
        struct Root {
            cluster: RawSection,
        }
        let root: Root = toml::from_str(text)?;
        root.cluster.resolve(allow_literal_secret)
    }
}

/// Default when a gateway omits `[cluster.peer] port`; matches the spec.
///
/// Public so the binary's `--role` wiring defaults to the same port instead of
/// carrying a second copy of the number.
pub const DEFAULT_PEER_PORT: u16 = 50060;

fn default_peer_port() -> u16 {
    DEFAULT_PEER_PORT
}

fn default_mode() -> Mode {
    Mode::Replica
}

#[derive(Deserialize)]
struct RawSection {
    role: Role,
    #[serde(default = "default_mode")]
    mode: Mode,
    secret: String,
    #[serde(default)]
    peer: RawPeer,
    #[serde(default)]
    seed: Vec<RawSeed>,
}

#[derive(Deserialize)]
struct RawPeer {
    #[serde(default = "default_peer_port")]
    port: u16,
}

impl Default for RawPeer {
    /// A `[cluster.peer]` table that omits `port` still gets the spec default;
    /// a derived `Default` would hand back `0`.
    fn default() -> Self {
        Self {
            port: default_peer_port(),
        }
    }
}

#[derive(Deserialize)]
struct RawSeed {
    address: String,
}

impl RawSection {
    fn resolve(self, allow_literal_secret: bool) -> Result<ClusterSection, ConfigError> {
        Ok(ClusterSection {
            role: self.role,
            mode: self.mode,
            secret: Secret::parse(&self.secret, allow_literal_secret)?,
            seeds: self.seed.into_iter().map(|s| s.address).collect(),
            peer_port: self.peer.port,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_role_mode_seeds_and_peer_port() {
        let text = r#"
            [cluster]
            role = "gateway"
            mode = "replica"
            secret = "dev-secret"
            [cluster.peer]
            port = 50061
            [[cluster.seed]]
            address = "10.99.0.2:50060"
            [[cluster.seed]]
            address = "10.99.0.3:50060"
        "#;
        let section = ClusterSection::from_toml_str(text, true).expect("must parse");
        assert_eq!(section.role, Role::Gateway);
        assert_eq!(section.mode, Mode::Replica);
        assert_eq!(section.peer_port, 50061);
        assert_eq!(section.seeds, vec!["10.99.0.2:50060", "10.99.0.3:50060"]);
    }

    #[test]
    fn mode_and_peer_port_default_when_omitted() {
        let text = r#"
            [cluster]
            role = "worker"
            secret = "dev-secret"
        "#;
        let section = ClusterSection::from_toml_str(text, true).expect("must parse");
        assert_eq!(section.role, Role::Worker);
        assert_eq!(section.mode, Mode::Replica);
        assert_eq!(section.peer_port, 50060);
        assert!(section.seeds.is_empty());
    }

    /// A later milestone's keys must not make an M1 binary reject the file.
    #[test]
    fn unknown_keys_are_ignored_for_forward_compatibility() {
        let text = r#"
            [cluster]
            role = "gateway"
            secret = "dev-secret"
            discovery = true
            interconnect_prefix = "10.99.0.0/24"
            [cluster.policy]
            kind = "throughput"
        "#;
        assert!(ClusterSection::from_toml_str(text, true).is_ok());
    }

    #[test]
    fn literal_secret_is_refused_without_the_dev_flag() {
        let text = r#"
            [cluster]
            role = "gateway"
            secret = "hunter2"
        "#;
        match ClusterSection::from_toml_str(text, false) {
            Err(ConfigError::Secret(msg)) => {
                assert!(msg.contains("literal"), "message was {msg:?}")
            }
            other => panic!("expected a literal-secret refusal, got {other:?}"),
        }
    }

    #[test]
    fn file_secret_reads_entropy_and_redacts_debug() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("cluster.secret");
        let value = b"0123456789abcdef0123456789abcdef";
        std::fs::write(&path, value).unwrap();

        let secret = Secret::parse(&format!("file:{}", path.display()), false).unwrap();
        assert_eq!(secret.expose(), value);
        let rendered = format!("{secret:?}");
        assert!(
            rendered.contains("redacted"),
            "Debug must redact: {rendered}"
        );
        assert!(
            !rendered.contains("0123456789abcdef"),
            "Debug leaked the secret: {rendered}"
        );
    }

    #[test]
    fn short_file_secret_is_refused() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("short.secret");
        std::fs::write(&path, b"too-short").unwrap();
        match Secret::parse(&format!("file:{}", path.display()), false) {
            Err(ConfigError::Secret(msg)) => assert_eq!(msg, SECRET_RESOLUTION_FAILED),
            other => panic!("expected a short-secret refusal, got {other:?}"),
        }
    }

    #[test]
    fn unset_env_secret_is_refused() {
        match Secret::parse("env:LLAMA_RS_CLUSTER_DEFINITELY_UNSET_2026", false) {
            Err(ConfigError::Secret(msg)) => assert_eq!(msg, SECRET_RESOLUTION_FAILED),
            other => panic!("expected an unset-env refusal, got {other:?}"),
        }
    }

    /// The unset-variable, missing-file and short-value failures must be
    /// indistinguishable, so a config probe cannot tell them apart.
    #[test]
    fn all_resolution_failures_share_one_message() {
        let dir = tempfile::TempDir::new().unwrap();
        let missing = dir.path().join("does-not-exist");
        let short = dir.path().join("short");
        std::fs::write(&short, b"short").unwrap();
        let unset = Secret::parse("env:LLAMA_RS_CLUSTER_DEFINITELY_UNSET_2026", false);
        let absent = Secret::parse(&format!("file:{}", missing.display()), false);
        let below = Secret::parse(&format!("file:{}", short.display()), false);
        let message = |r: Result<Secret, ConfigError>| match r {
            Err(ConfigError::Secret(m)) => m,
            other => panic!("expected a secret refusal, got {other:?}"),
        };
        assert_eq!(message(unset), SECRET_RESOLUTION_FAILED);
        assert_eq!(message(absent), SECRET_RESOLUTION_FAILED);
        assert_eq!(message(below), SECRET_RESOLUTION_FAILED);
    }

    #[test]
    fn malformed_toml_is_a_config_error() {
        assert!(matches!(
            ClusterSection::from_toml_str("not = [valid", false),
            Err(ConfigError::Toml(_))
        ));
    }
}
