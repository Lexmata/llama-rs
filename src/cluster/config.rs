//! The `[cluster]` configuration section for the gateway/worker roles.
//!
//! A role, a mode, the shared secret, a static seed list, the worker port and
//! `[cluster.discovery]` (M2). The interconnect prefix, the routing policy and
//! the pipeline layer ranges land in M3/M4; the raw section is deserialized
//! without `deny_unknown_fields`, so a config written for a later milestone
//! still parses here instead of being rejected by an older binary.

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

#[cfg(test)]
use crate::distributed::secret::SECRET_RESOLUTION_FAILED;
pub use crate::distributed::secret::{ALLOW_LITERAL_SECRET_ENV, MIN_SECRET_BYTES, Secret};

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

    #[error("invalid [cluster.discovery]: {0}")]
    Discovery(String),
}

impl Secret {
    /// [`Secret::parse_spec`] with a `[cluster]` error.
    pub fn parse(spec: &str, allow_literal: bool) -> Result<Self, ConfigError> {
        Self::parse_spec(spec, allow_literal).map_err(ConfigError::Secret)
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
    /// Static peer addresses a gateway routes to in addition to the workers
    /// that join it. Seeds pass the same secret challenge as joined workers.
    pub seeds: Vec<String>,
    pub peer_port: u16,
    /// How the gateway is found and how workers join it.
    pub discovery: PeerDiscovery,
    /// Interface the cluster's gRPC services listen on: a worker's Peer
    /// service and a gateway's Join service. Separate from the HTTP host
    /// (which defaults to loopback): workers and gateways must reach each
    /// other across the network, and every call is authenticated. Default
    /// [`DEFAULT_CLUSTER_BIND`], every IPv4 and IPv6 address.
    pub bind: String,
    /// Whether `bind` was set explicitly (in the file or by a flag) rather
    /// than left at the default: a worker otherwise listens on the host the
    /// operator gave the server (`--host`, `LLAMA_HOST`, `[server] host`).
    pub bind_set: bool,
    /// Refuse a worker whose `Hello` names a bound address other than the one
    /// the gateway dialed (relay protection). Turn off only when a NAT or a
    /// container port mapping sits between the gateway and its workers.
    pub verify_peer_address: bool,
}

/// Default `[cluster] bind`: every IPv4 and IPv6 address.
pub const DEFAULT_CLUSTER_BIND: &str = "::";

/// Default port of a gateway's `Gateway.Join` service, and the port a
/// worker's `--cluster-gateway HOST` assumes when it names none.
pub const DEFAULT_GATEWAY_JOIN_PORT: u16 = 50061;

/// The discovery name a gateway and its workers use unless configured.
pub const DEFAULT_DISCOVERY_NAME: &str = "default";

/// `[cluster.discovery]`: gateway advertisement and worker joining.
///
/// A gateway always serves `Gateway.Join` on `join_port`, and also
/// advertises it over mDNS when `mdns` is set. A worker browses mDNS for a
/// gateway of its `name` when `mdns` is set, and joins `gateway` by IP when
/// none is found within `mdns_wait_secs` (or at once without mDNS). A worker
/// with neither just serves, for gateways that list it as a seed.
///
/// In a config file it is either a table or a bare boolean, `discovery =
/// false` being shorthand for "no mDNS" with every other key defaulted.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerDiscovery {
    #[serde(default = "default_true")]
    pub mdns: bool,
    /// Discovery name: workers join only gateways of the same name.
    #[serde(default = "default_discovery_name")]
    pub name: String,
    #[serde(default = "default_join_port")]
    pub join_port: u16,
    /// Worker: the gateway's join address (`HOST[:PORT]`), the fallback
    /// when mDNS finds nothing.
    #[serde(default)]
    pub gateway: Option<String>,
    /// Worker: the host the gateway should dial back, when the address its
    /// Join arrives from is not the right one (NAT, multi-homing).
    #[serde(default)]
    pub advertise_host: Option<String>,
    /// Worker: seconds to look for a gateway over mDNS before falling back to
    /// `gateway`.
    #[serde(default = "default_mdns_wait")]
    pub mdns_wait_secs: u64,
    /// Gateway: run the worker Join service (on `join_port`). Unset: run it
    /// if the port can be bound, else warn and serve seeds only; `true`: a
    /// bind failure is a startup error; `false`: no Join service (and no
    /// mDNS record) at all -- a seeds-only gateway opens no extra port.
    #[serde(default)]
    pub accept_joins: Option<bool>,
}

impl Default for PeerDiscovery {
    fn default() -> Self {
        Self {
            mdns: true,
            name: default_discovery_name(),
            join_port: DEFAULT_GATEWAY_JOIN_PORT,
            gateway: None,
            advertise_host: None,
            mdns_wait_secs: default_mdns_wait(),
            accept_joins: None,
        }
    }
}

impl PeerDiscovery {
    /// Check the name (it is an mDNS TXT value and a log field).
    pub fn validate(&self) -> Result<(), ConfigError> {
        crate::distributed::discovery::validate_cluster_name(&self.name)
            .map_err(|e| ConfigError::Discovery(e.to_string()))?;
        if let Some(host) = &self.advertise_host {
            crate::distributed::discovery::validate_advertise_host(host)
                .map_err(ConfigError::Discovery)?;
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

fn default_discovery_name() -> String {
    DEFAULT_DISCOVERY_NAME.to_string()
}

fn default_join_port() -> u16 {
    DEFAULT_GATEWAY_JOIN_PORT
}

fn default_mdns_wait() -> u64 {
    5
}

impl ClusterSection {
    /// Parse a config document containing a `[cluster]` table.
    ///
    /// `allow_literal_secret` gates a literal `secret = "..."`; the binary
    /// decides it from [`ALLOW_LITERAL_SECRET_ENV`], so the policy is not
    /// buried in a `Deserialize` impl that tests cannot vary.
    pub fn from_toml_str(text: &str, allow_literal_secret: bool) -> Result<Self, ConfigError> {
        let section = Self::from_toml_str_with_secret(text, allow_literal_secret, None)?;
        section.discovery.validate()?;
        Ok(section)
    }

    /// As [`Self::from_toml_str`] for a caller that layers overrides on top:
    /// with `secret` given (an explicit `--cluster-secret`), the file's own
    /// `secret` is neither required nor resolved -- a missing secret file
    /// must not fail a start the flag already answers -- and
    /// `[cluster.discovery]` is left for the caller to validate once its
    /// overrides are applied ([`run_gateway`](super::run_gateway) and
    /// [`run_worker`](super::run_worker) check it again before using it).
    pub fn from_toml_str_with_secret(
        text: &str,
        allow_literal_secret: bool,
        secret: Option<Secret>,
    ) -> Result<Self, ConfigError> {
        #[derive(Deserialize)]
        struct Root {
            cluster: RawSection,
        }
        let root: Root = toml::from_str(text)?;
        root.cluster.resolve(allow_literal_secret, secret)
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
    #[serde(default)]
    secret: Option<String>,
    #[serde(default)]
    peer: RawPeer,
    #[serde(default)]
    seed: Vec<RawSeed>,
    #[serde(default, deserialize_with = "raw_discovery")]
    discovery: RawDiscovery,
    #[serde(default = "default_true")]
    verify_peer_address: bool,
    #[serde(default)]
    bind: Option<String>,
}

/// `discovery = <bool>` or a `[cluster.discovery]` table.
enum RawDiscovery {
    Enabled(bool),
    Table(PeerDiscovery),
}

/// Read `discovery` as a bool or a table, with the table's own error (an
/// unknown key, a wrong type) rather than serde's "did not match any variant".
fn raw_discovery<'de, D>(deserializer: D) -> Result<RawDiscovery, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    match toml::Value::deserialize(deserializer)? {
        toml::Value::Boolean(b) => Ok(RawDiscovery::Enabled(b)),
        table @ toml::Value::Table(_) => PeerDiscovery::deserialize(table)
            .map(RawDiscovery::Table)
            .map_err(|e| D::Error::custom(format!("[cluster.discovery]: {e}"))),
        other => Err(D::Error::custom(format!(
            "discovery must be a boolean or a table, not {}",
            other.type_str()
        ))),
    }
}

impl Default for RawDiscovery {
    fn default() -> Self {
        Self::Table(PeerDiscovery::default())
    }
}

impl RawDiscovery {
    fn resolve(self) -> PeerDiscovery {
        match self {
            Self::Enabled(mdns) => PeerDiscovery {
                mdns,
                ..PeerDiscovery::default()
            },
            Self::Table(table) => table,
        }
    }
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
    fn resolve(
        self,
        allow_literal_secret: bool,
        secret: Option<Secret>,
    ) -> Result<ClusterSection, ConfigError> {
        let secret = match (secret, self.secret) {
            (Some(given), _) => given,
            (None, Some(spec)) => Secret::parse(&spec, allow_literal_secret)?,
            (None, None) => {
                return Err(ConfigError::Secret(
                    "[cluster] has no secret; set secret = \"env:VAR\" or \"file:/path\" (or \
                     pass --cluster-secret)"
                        .to_string(),
                ));
            }
        };
        Ok(ClusterSection {
            role: self.role,
            mode: self.mode,
            secret,
            seeds: self.seed.into_iter().map(|s| s.address).collect(),
            peer_port: self.peer.port,
            discovery: self.discovery.resolve(),
            verify_peer_address: self.verify_peer_address,
            bind_set: self.bind.is_some(),
            bind: self
                .bind
                .unwrap_or_else(|| DEFAULT_CLUSTER_BIND.to_string()),
        })
    }
}

/// The secret every in-process cluster test shares.
#[cfg(test)]
pub(crate) fn test_secret() -> Secret {
    Secret::from_bytes(b"in-process-test-secret".to_vec())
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
            secret = "dev-secret-0123456789abcdef0123456789"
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
            secret = "dev-secret-0123456789abcdef0123456789"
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
            secret = "dev-secret-0123456789abcdef0123456789"
            discovery = true
            interconnect_prefix = "10.99.0.0/24"
            [cluster.policy]
            kind = "throughput"
        "#;
        assert!(ClusterSection::from_toml_str(text, true).is_ok());
    }

    #[test]
    fn discovery_defaults_to_mdns_on_the_default_join_port() {
        let text = r#"
            [cluster]
            role = "gateway"
            secret = "dev-secret-0123456789abcdef0123456789"
        "#;
        let section = ClusterSection::from_toml_str(text, true).unwrap();
        assert_eq!(section.discovery, PeerDiscovery::default());
        assert!(section.discovery.mdns);
        assert_eq!(section.discovery.join_port, DEFAULT_GATEWAY_JOIN_PORT);
        assert!(section.verify_peer_address);
    }

    #[test]
    fn a_discovery_table_is_parsed() {
        let text = r#"
            [cluster]
            role = "worker"
            secret = "dev-secret-0123456789abcdef0123456789"
            verify_peer_address = false
            [cluster.discovery]
            mdns = false
            name = "lab"
            join_port = 6000
            gateway = "10.99.0.1"
            advertise_host = "10.99.0.2"
            mdns_wait_secs = 2
        "#;
        let section = ClusterSection::from_toml_str(text, true).unwrap();
        assert_eq!(
            section.discovery,
            PeerDiscovery {
                mdns: false,
                name: "lab".into(),
                join_port: 6000,
                gateway: Some("10.99.0.1".into()),
                advertise_host: Some("10.99.0.2".into()),
                mdns_wait_secs: 2,
                accept_joins: None,
            }
        );
        assert!(!section.verify_peer_address);
    }

    #[test]
    fn a_bare_discovery_boolean_toggles_mdns() {
        let text = r#"
            [cluster]
            role = "gateway"
            secret = "dev-secret-0123456789abcdef0123456789"
            discovery = false
        "#;
        let section = ClusterSection::from_toml_str(text, true).unwrap();
        assert!(!section.discovery.mdns);
        assert_eq!(section.discovery.name, DEFAULT_DISCOVERY_NAME);
    }

    #[test]
    fn a_misspelt_discovery_key_is_refused_by_name() {
        let text = r#"
            [cluster]
            role = "worker"
            secret = "dev-secret-0123456789abcdef0123456789"
            [cluster.discovery]
            mdsn = false
        "#;
        let err = ClusterSection::from_toml_str(text, true)
            .expect_err("an unknown key must not be ignored")
            .to_string();
        assert!(err.contains("mdsn"), "{err}");
    }

    #[test]
    fn an_invalid_discovery_name_is_refused() {
        let text = r#"
            [cluster]
            role = "gateway"
            secret = "dev-secret-0123456789abcdef0123456789"
            [cluster.discovery]
            name = "no spaces allowed"
        "#;
        assert!(matches!(
            ClusterSection::from_toml_str(text, true),
            Err(ConfigError::Discovery(_))
        ));
    }

    /// The shipped example parses, with the documented defaults.
    #[test]
    fn the_example_router_config_parses() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/cluster-router.toml");
        let text = std::fs::read_to_string(path).unwrap();
        let secret_line = r#"secret = "file:/etc/llama-rs/cluster.secret""#;
        assert!(
            text.contains(secret_line),
            "the example's secret line moved"
        );
        let text = text.replace(
            secret_line,
            r#"secret = "dev-secret-0123456789abcdef0123456789""#,
        );
        let section = ClusterSection::from_toml_str(&text, true).unwrap();
        assert_eq!(section.role, Role::Gateway);
        assert_eq!(section.peer_port, DEFAULT_PEER_PORT);
        assert_eq!(section.discovery, PeerDiscovery::default());
        assert!(section.verify_peer_address);
        assert!(section.seeds.is_empty());
        assert_eq!(section.bind, DEFAULT_CLUSTER_BIND);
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
