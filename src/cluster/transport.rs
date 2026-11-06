//! Transport abstraction between the cluster gateway and its workers.
//!
//! The gateway talks to a worker only through [`PeerTransport`], so a future
//! RoCE/GPUDirect transport can be dropped in without touching routing code.
//! Methods carry raw token ids and activation buffers, never JSON.

use tokio::sync::mpsc;

use super::proto;

/// Errors surfaced by a [`PeerTransport`].
#[derive(Debug, thiserror::Error)]
pub enum ClusterError {
    #[error("peer transport error: {0}")]
    Transport(#[from] tonic::transport::Error),

    #[error("peer returned an error status: {0}")]
    Status(#[from] tonic::Status),

    #[error("invalid peer address {addr:?}: {reason}")]
    InvalidAddress { addr: String, reason: String },

    #[error("worker engine error: {0}")]
    Engine(#[from] crate::engine::EngineError),

    #[error(transparent)]
    Config(#[from] super::config::ConfigError),

    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] crate::tokenizer::TokenizerError),

    #[error("peer {addr} failed authentication: {reason}")]
    Unauthenticated { addr: String, reason: String },

    #[error("no worker available: {0}")]
    NoPeers(String),
}

/// A stream of token ids produced by a peer's `Generate`.
///
/// The peer streams token ids only; detokenization happens at the gateway. A
/// mid-stream failure is delivered as an `Err` item rather than a panic, so a
/// consumer can tell "the peer stopped early" from "the peer finished".
pub struct TokenStream(mpsc::Receiver<Result<proto::TokenChunk, ClusterError>>);

impl TokenStream {
    pub(crate) fn from_receiver(
        rx: mpsc::Receiver<Result<proto::TokenChunk, ClusterError>>,
    ) -> Self {
        Self(rx)
    }

    /// The next chunk, or `None` once the peer's stream has ended.
    pub async fn next(&mut self) -> Option<Result<proto::TokenChunk, ClusterError>> {
        self.0.recv().await
    }
}

impl std::fmt::Debug for TokenStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenStream").finish_non_exhaustive()
    }
}

/// A single peer's RPC surface.
// `#[async_trait]` marks each boxed-future method `#[must_use]`, and the boxed
// future already is, so `clippy::double_must_use` fires on code the macro
// wrote, not on anything in this trait.
#[allow(clippy::double_must_use)]
#[tonic::async_trait]
pub trait PeerTransport: Send + Sync {
    /// Challenge the peer and learn its identity. The nonce is echoed back
    /// signed; the secret itself never crosses the wire. With the answer,
    /// the literal address the connection that CARRIED it reaches (what the
    /// peer's proven bound address must match -- not whatever the transport
    /// is connected to by the time it is checked); `None` if not known.
    async fn hello(
        &self,
        client_nonce: [u8; 32],
    ) -> Result<(proto::HelloResponse, Option<std::net::SocketAddr>), ClusterError>;

    /// Install (or clear) the session token attached to later `generate` and
    /// `status` calls; minted by the router after a verified `Hello`.
    fn set_session(&self, session: Option<std::sync::Arc<super::auth::Session>>);

    /// The session installed now, if any (the one copy of it).
    fn session(&self) -> Option<std::sync::Arc<super::auth::Session>>;

    /// The literal address the connection reaches, once open (what a
    /// worker's proven bound address must match). `None` before.
    fn connected_literal(&self) -> Option<std::net::SocketAddr> {
        None
    }

    /// Drop the open connection, so the next call resolves the address
    /// again (a host-name worker that moved is found where it now is).
    fn forget_connection(&self) {}

    /// Start a generation and stream its token ids.
    async fn generate(&self, req: proto::GenerateRequest) -> Result<TokenStream, ClusterError>;

    /// Probe a peer's load without starting work.
    async fn status(&self) -> Result<proto::StatusResponse, ClusterError>;
}
