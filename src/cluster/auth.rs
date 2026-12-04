//! Secret-based peer authentication for the gateway/worker cluster.
//!
//! Every gateway and worker of a cluster holds the same shared secret
//! ([`super::Secret`]). The secret never crosses the wire; peers prove they
//! hold it by returning HMAC-SHA256 tags over fresh nonces:
//!
//! * **`Hello` (worker → gateway).** The gateway sends a random 32-byte
//!   `client_nonce`. The worker answers with its own `server_nonce`, its
//!   instance id, the address its side of the connection is bound to, and
//!   `proof = HMAC(secret, "hello" ‖ client_nonce ‖ server_nonce ‖ uuid ‖
//!   version ‖ role ‖ bound_address ‖ cluster)`; the gateway also requires
//!   `cluster` to be its own discovery name, so a seed of another cluster
//!   sharing the secret is refused. A fresh `client_nonce` per handshake
//!   rules out replaying an old answer. The bound address lets the gateway
//!   catch a relay: a host that registers its own address and forwards the
//!   gateway's `Hello` to a real worker gets back a proof naming the real
//!   worker's address, which differs from the address the gateway dialed.
//! * **Session token (gateway → worker).** After a verified `Hello`, the
//!   gateway attaches `HMAC(secret, "session" ‖ client_nonce ‖ server_nonce ‖
//!   uuid ‖ window)` (plus the two nonces and the window, the minute it was
//!   minted in) as [`SESSION_METADATA`] on every `Generate` and `Status`,
//!   minting a fresh one each minute; a worker accepts one only while its
//!   window lies within the 5-minute clock skew join claims allow. The worker recomputes the tag with its own secret and
//!   instance id. It keeps no state, so `Hello` spam cannot crowd out a
//!   gateway's session, and a worker restart (new uuid) voids old tokens.
//! * **`Join` claim (worker → gateway).** Every `Join` carries
//!   `HMAC(secret, "join-claim" ‖ cluster ‖ worker_nonce ‖ uuid ‖ peer_port ‖
//!   advertise_host ‖ issued_at_ms ‖ gateway_address)`. The gateway checks it
//!   before doing anything else, so a host without the secret cannot make it
//!   hold a slot, resolve a name, dial out, or touch a member's entry. It
//!   then checks the claim was made for its own address and acts on it once,
//!   within a few minutes of its clock, so a captured claim (or one a fake
//!   gateway collected) cannot be replayed.
//! * **`Join` (gateway → worker).** A worker joining a gateway sends a
//!   `worker_nonce`. The gateway answers with `gateway_nonce` and
//!   `HMAC(secret, "join" ‖ cluster ‖ worker_nonce ‖ gateway_nonce ‖
//!   worker_uuid ‖ gateway_id)`, so a worker can tell a gateway of its own
//!   cluster from a stranger advertising the same mDNS service -- and knows,
//!   unforgeably, WHICH gateway run answered at an address (how it tells a
//!   restarted gateway from another gateway of the cluster).
//!
//! Every field is length-prefixed before it is MACed, and each message kind
//! has its own domain label, so no two inputs encode the same byte string.
//!
//! This is authentication, not confidentiality: the peer link is plaintext
//! gRPC. A host that can read the traffic sees prompts and tokens, and could
//! replay a session token it captured for the few minutes it stays current.
//! Run the cluster on a trusted interconnect (or a VPN).

pub use crate::distributed::secret::{NONCE_LEN, TAG_LEN, nonce, tags_match};
use crate::distributed::secret::{hex_to_array, now_ms, tag, to_hex, token_window};

use super::config::Secret;

/// gRPC metadata key carrying a gateway's session token on `Generate` and
/// `Status`.
pub const SESSION_METADATA: &str = "x-llama-peer-session";

/// What a worker's `Hello` proof covers.
#[derive(Debug, Clone, Copy)]
pub struct HelloTranscript<'a> {
    pub client_nonce: &'a [u8],
    pub server_nonce: &'a [u8],
    pub instance_uuid: &'a str,
    pub version: u32,
    pub role: &'a str,
    pub bound_address: &'a str,
    /// The worker's discovery name: a gateway checks it against its own.
    pub cluster: &'a str,
}

/// The worker's `Hello` proof.
pub fn hello_proof(secret: &Secret, t: &HelloTranscript<'_>) -> [u8; TAG_LEN] {
    tag(
        secret,
        "hello",
        &[
            t.client_nonce,
            t.server_nonce,
            t.instance_uuid.as_bytes(),
            &t.version.to_le_bytes(),
            t.role.as_bytes(),
            t.bound_address.as_bytes(),
            t.cluster.as_bytes(),
        ],
    )
}

/// The tag a gateway attaches to calls to gRPC method `method` (`Generate`,
/// `Status`) on the worker whose `Hello` carried `server_nonce` and
/// `instance_uuid`, in token window `window` (see
/// [`crate::distributed::secret::TOKEN_WINDOW_MS`]).
pub fn session_tag(
    secret: &Secret,
    client_nonce: &[u8],
    server_nonce: &[u8],
    instance_uuid: &str,
    cluster: &str,
    method: &str,
    window: u64,
) -> [u8; TAG_LEN] {
    // The cluster is covered too: a gateway of ANOTHER cluster sharing the
    // secret cannot drive this worker (as its Hello proof already says).
    // And the method: a token captured off a `Status` call never starts a
    // `Generate`.
    tag(
        secret,
        "session",
        &[
            client_nonce,
            server_nonce,
            instance_uuid.as_bytes(),
            cluster.as_bytes(),
            method.as_bytes(),
            &window.to_le_bytes(),
        ],
    )
}

/// A session token's bytes: both nonces, the window (u64 LE), the tag.
const SESSION_BYTES: usize = 2 * NONCE_LEN + 8 + TAG_LEN;

/// The session token in its metadata form for token window `window`: hex of
/// `client_nonce ‖ server_nonce ‖ window ‖ tag`.
pub fn encode_session_at(
    secret: &Secret,
    client_nonce: &[u8; NONCE_LEN],
    server_nonce: &[u8; NONCE_LEN],
    instance_uuid: &str,
    cluster: &str,
    method: &str,
    window: u64,
) -> String {
    let t = session_tag(
        secret,
        client_nonce,
        server_nonce,
        instance_uuid,
        cluster,
        method,
        window,
    );
    let mut raw = [0u8; SESSION_BYTES];
    raw[..NONCE_LEN].copy_from_slice(client_nonce);
    raw[NONCE_LEN..2 * NONCE_LEN].copy_from_slice(server_nonce);
    raw[2 * NONCE_LEN..2 * NONCE_LEN + 8].copy_from_slice(&window.to_le_bytes());
    raw[2 * NONCE_LEN + 8..].copy_from_slice(&t);
    to_hex(&raw)
}

/// [`encode_session_at`] for the current window.
pub fn encode_session(
    secret: &Secret,
    client_nonce: &[u8; NONCE_LEN],
    server_nonce: &[u8; NONCE_LEN],
    instance_uuid: &str,
    cluster: &str,
    method: &str,
) -> String {
    encode_session_at(
        secret,
        client_nonce,
        server_nonce,
        instance_uuid,
        cluster,
        method,
        token_window(now_ms()),
    )
}

/// How a worker judged a session token (see [`session_check`]): the one
/// verdict shard and gateway sessions share.
pub use crate::distributed::secret::TokenVerdict as SessionCheck;

/// How a worker refuses a stale session token: the start of the
/// `Unauthenticated` message, so the gateway can report clock drift as such.
pub const STALE_PEER_SESSION: &str = "the peer session token is not current";

/// [`session_is_valid`], telling a stale token from an invalid one.
pub fn session_check(
    secret: &Secret,
    instance_uuid: &str,
    cluster: &str,
    method: &str,
    token: &str,
) -> SessionCheck {
    let Some(raw) = hex_to_array::<SESSION_BYTES>(token) else {
        return SessionCheck::Invalid;
    };
    let (client_nonce, rest) = raw.split_at(NONCE_LEN);
    let (server_nonce, rest) = rest.split_at(NONCE_LEN);
    let (window, received) = rest.split_at(8);
    let Ok(window) = <[u8; 8]>::try_from(window).map(u64::from_le_bytes) else {
        return SessionCheck::Invalid;
    };
    let expected = session_tag(
        secret,
        client_nonce,
        server_nonce,
        instance_uuid,
        cluster,
        method,
        window,
    );
    crate::distributed::secret::judge_token(window, &expected, received)
}

/// Whether `token` (the metadata form) is a session token this worker
/// issued under `secret` as `instance_uuid`, minted in a window still
/// current on this clock (a captured token expires within minutes).
#[cfg(test)]
pub(crate) fn session_is_valid(
    secret: &Secret,
    instance_uuid: &str,
    cluster: &str,
    method: &str,
    token: &str,
) -> bool {
    session_check(secret, instance_uuid, cluster, method, token) == SessionCheck::Valid
}

/// What a gateway mints a worker's session tokens from (after a verified
/// `Hello`): a fresh token each window, cached in between.
pub struct Session {
    secret: Secret,
    client_nonce: [u8; NONCE_LEN],
    server_nonce: [u8; NONCE_LEN],
    instance_uuid: String,
    cluster: String,
    /// The current window's token per method.
    current: crate::distributed::secret::WindowedCache<
        &'static str,
        tonic::metadata::AsciiMetadataValue,
    >,
}

impl Session {
    /// The session `Hello` established with the worker `instance_uuid`.
    pub fn new(
        secret: Secret,
        client_nonce: [u8; NONCE_LEN],
        server_nonce: [u8; NONCE_LEN],
        instance_uuid: String,
        cluster: String,
    ) -> Self {
        Self {
            secret,
            client_nonce,
            server_nonce,
            instance_uuid,
            cluster,
            current: Default::default(),
        }
    }

    /// The token for calls to `method` in the current window, as the
    /// metadata value it travels as (minted and parsed at most once per
    /// window and method).
    pub fn token(&self, method: &'static str) -> tonic::metadata::AsciiMetadataValue {
        self.current.token(
            |m| *m == method,
            || method,
            |window| {
                encode_session_at(
                    &self.secret,
                    &self.client_nonce,
                    &self.server_nonce,
                    &self.instance_uuid,
                    &self.cluster,
                    method,
                    window,
                )
            },
        )
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("instance_uuid", &self.instance_uuid)
            .finish_non_exhaustive()
    }
}

/// What a worker's `Join` claim covers.
#[derive(Debug, Clone, Copy)]
pub struct JoinClaim<'a> {
    pub cluster: &'a str,
    pub worker_nonce: &'a [u8],
    pub worker_uuid: &'a str,
    pub peer_port: u32,
    pub advertise_host: &'a str,
    /// When it was made (ms since the Unix epoch): used once, while fresh.
    pub issued_at_ms: u64,
    /// The literal ip:port of the gateway it is made for.
    pub gateway_address: &'a str,
    /// The worker's peer protocol: covered, since a mismatch gets the
    /// gateway's PROVEN refusal (a rewritten version must not earn one).
    pub peer_protocol_version: u32,
}

/// The worker's claim on a `Join`: proves the joiner holds the secret before
/// the gateway does any work for it (no slot, no name lookup, no dial).
pub fn join_claim(secret: &Secret, c: &JoinClaim<'_>) -> [u8; TAG_LEN] {
    tag(
        secret,
        "join-claim",
        &[
            c.cluster.as_bytes(),
            c.worker_nonce,
            c.worker_uuid.as_bytes(),
            &c.peer_port.to_le_bytes(),
            c.advertise_host.as_bytes(),
            &c.issued_at_ms.to_le_bytes(),
            c.gateway_address.as_bytes(),
            &c.peer_protocol_version.to_le_bytes(),
        ],
    )
}

/// What the gateway's answer to a worker's `Join` covers.
#[derive(Debug, Clone, Copy)]
pub struct JoinReply<'a> {
    pub cluster: &'a str,
    pub worker_nonce: &'a [u8],
    pub gateway_nonce: &'a [u8],
    pub worker_uuid: &'a str,
    pub gateway_id: &'a str,
    /// Covered, so an acceptance and a refusal cannot pass for each other.
    pub accepted: bool,
    /// Covered, so the reason cannot be rewritten on the way.
    pub message: &'a str,
}

/// The gateway's proof on its answer to a worker's `Join` -- an acceptance
/// or (for a claim that verified) a refusal.
pub fn join_proof(secret: &Secret, r: &JoinReply<'_>) -> [u8; TAG_LEN] {
    tag(
        secret,
        "join",
        &[
            r.cluster.as_bytes(),
            r.worker_nonce,
            r.gateway_nonce,
            r.worker_uuid.as_bytes(),
            r.gateway_id.as_bytes(),
            &[u8::from(r.accepted)],
            r.message.as_bytes(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secret(s: &str) -> Secret {
        Secret::from_bytes(s.as_bytes().to_vec())
    }

    fn reply<'a>(cluster: &'a str, worker_nonce: &'a [u8], gateway_id: &'a str) -> JoinReply<'a> {
        JoinReply {
            cluster,
            worker_nonce,
            gateway_nonce: b"",
            worker_uuid: "u",
            gateway_id,
            accepted: true,
            message: "",
        }
    }

    fn transcript<'a>(cn: &'a [u8], sn: &'a [u8], addr: &'a str) -> HelloTranscript<'a> {
        HelloTranscript {
            client_nonce: cn,
            server_nonce: sn,
            instance_uuid: "uuid-1",
            version: 2,
            role: "replica",
            bound_address: addr,
            cluster: "lab",
        }
    }

    #[test]
    fn a_hello_proof_verifies_only_under_the_same_secret_and_transcript() {
        let (cn, sn) = ([1u8; 32], [2u8; 32]);
        let good = hello_proof(&secret("alpha"), &transcript(&cn, &sn, "10.0.0.2:50060"));
        assert!(tags_match(
            &hello_proof(&secret("alpha"), &transcript(&cn, &sn, "10.0.0.2:50060")),
            &good
        ));
        assert!(!tags_match(
            &hello_proof(&secret("beta"), &transcript(&cn, &sn, "10.0.0.2:50060")),
            &good
        ));
        // A different bound address (the relay case) or nonce fails.
        assert!(!tags_match(
            &hello_proof(&secret("alpha"), &transcript(&cn, &sn, "10.0.0.9:50060")),
            &good
        ));
        assert!(!tags_match(
            &hello_proof(
                &secret("alpha"),
                &transcript(&[3u8; 32], &sn, "10.0.0.2:50060")
            ),
            &good
        ));
        assert!(!tags_match(&good, &good[..31]));
    }

    #[test]
    fn length_prefixing_keeps_field_boundaries_distinct() {
        let s = secret("alpha");
        assert_ne!(
            join_proof(&s, &reply("ab", b"c", "g")),
            join_proof(&s, &reply("a", b"bc", "g"))
        );
    }

    #[test]
    fn the_join_proof_binds_the_gateway_id() {
        let s = secret("alpha");
        assert_ne!(
            join_proof(&s, &reply("lab", b"n", "g1")),
            join_proof(&s, &reply("lab", b"n", "g2"))
        );
        // The outcome and the message are covered too.
        let base = reply("lab", b"n", "g1");
        assert_ne!(
            join_proof(&s, &base),
            join_proof(
                &s,
                &JoinReply {
                    accepted: false,
                    ..base
                }
            )
        );
        assert_ne!(
            join_proof(&s, &base),
            join_proof(
                &s,
                &JoinReply {
                    message: "other",
                    ..base
                }
            )
        );
    }

    #[test]
    fn a_session_token_is_bound_to_the_secret_and_the_worker_instance() {
        let s = secret("alpha");
        let token = encode_session(&s, &[4u8; 32], &[5u8; 32], "uuid-1", "lab", "Generate");
        assert!(session_is_valid(&s, "uuid-1", "lab", "Generate", &token));
        // A token from long ago (or far ahead) has expired, however valid
        // its tag.
        let now = token_window(now_ms());
        let stale = encode_session_at(
            &s,
            &[4u8; 32],
            &[5u8; 32],
            "uuid-1",
            "lab",
            "Generate",
            now - 10,
        );
        assert!(!session_is_valid(&s, "uuid-1", "lab", "Generate", &stale));
        let ahead = encode_session_at(
            &s,
            &[4u8; 32],
            &[5u8; 32],
            "uuid-1",
            "lab",
            "Generate",
            now + 10,
        );
        assert!(!session_is_valid(&s, "uuid-1", "lab", "Generate", &ahead));
        let recent = encode_session_at(
            &s,
            &[4u8; 32],
            &[5u8; 32],
            "uuid-1",
            "lab",
            "Generate",
            now - 2,
        );
        assert!(session_is_valid(&s, "uuid-1", "lab", "Generate", &recent));
        // A genuine stale token is told apart from a forged one.
        assert_eq!(
            session_check(&s, "uuid-1", "lab", "Generate", &stale),
            SessionCheck::Stale
        );
        assert_eq!(
            session_check(&secret("beta"), "uuid-1", "lab", "Generate", &stale),
            SessionCheck::Invalid
        );
        assert!(!session_is_valid(
            &secret("beta"),
            "uuid-1",
            "lab",
            "Generate",
            &token
        ));
        assert!(!session_is_valid(&s, "uuid-2", "lab", "Generate", &token));
        assert!(!session_is_valid(
            &s,
            "uuid-1",
            "lab",
            "Generate",
            &token[..token.len() - 2]
        ));
        assert!(!session_is_valid(
            &s, "uuid-1", "lab", "Generate", "not hex"
        ));
        // Flip one bit of the tag.
        let mut tampered = token.clone().into_bytes();
        let last = tampered.len() - 1;
        tampered[last] = if tampered[last] == b'0' { b'1' } else { b'0' };
        assert!(!session_is_valid(
            &s,
            "uuid-1",
            "lab",
            "Generate",
            std::str::from_utf8(&tampered).unwrap()
        ));
        // A worker of ANOTHER cluster sharing the secret refuses it.
        assert!(!session_is_valid(&s, "uuid-1", "other", "Generate", &token));
        // Bound to the method: a token captured off a `Status` call never
        // starts a `Generate`.
        let status = encode_session(&s, &[4u8; 32], &[5u8; 32], "uuid-1", "lab", "Status");
        assert!(session_is_valid(&s, "uuid-1", "lab", "Status", &status));
        assert!(!session_is_valid(&s, "uuid-1", "lab", "Generate", &status));
    }

    #[test]
    fn hex_round_trips() {
        let bytes: Vec<u8> = (0..=255).collect();
        let back: [u8; 256] = hex_to_array(&to_hex(&bytes)).unwrap();
        assert_eq!(back.as_slice(), bytes.as_slice());
        assert!(hex_to_array::<2>("abc").is_none());
    }
}
