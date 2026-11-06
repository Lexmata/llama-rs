//! Cluster router: a gateway that routes OpenAI requests to gRPC workers.
//!
//! Workers reach the gateway two ways: listed as seeds, or by joining it --
//! over mDNS when the gateway's advertisement is visible, else by IP
//! ([`discovery`]). Either way a worker gets traffic only after proving it
//! holds the cluster's shared secret, and the gateway proves the same to
//! the worker ([`auth`]); `hmac` and `subtle` carry those proofs.

/// Version of the router↔worker gRPC protocol. Independent of
/// [`crate::distributed::PROTOCOL_VERSION`]: the peer service and the shard
/// wire evolve separately, and coupling them would bump both on either change.
///
/// 2: `Hello` carries a real nonce, proof and bound address, `Generate` and
/// `Status` need a session token, and workers can `Join` a gateway.
pub const PEER_PROTOCOL_VERSION: u32 = 2;

/// Generated tonic types for the router↔worker `peer.proto` contract.
///
/// `Forward`/`Configure` RPCs reuse the [`crate::distributed`] messages via a
/// proto import, so there is a single definition of each on the wire.
// Generated code, exempted exactly as `crate::distributed::proto` is: tonic's
// `#[async_trait]` server trait trips `clippy::double_must_use`.
#[allow(clippy::all)]
pub mod proto {
    tonic::include_proto!("peer");
}

// `peer.proto` imports `distributed.proto`, so prost emits its references as
// `super::super::distributed::*` (relative to the generated `peer_client` /
// `peer_server` modules nested under `proto`). Bridge that path to the proto
// types already generated in `crate::distributed` rather than regenerating
// them here.
pub(crate) use crate::distributed::proto as distributed;

pub mod auth;
mod config;
pub mod discovery;
mod grpc;
mod membership;
mod router;
mod run;
mod transport;
mod worker;

pub use config::{
    ALLOW_LITERAL_SECRET_ENV, ClusterSection, ConfigError, DEFAULT_CLUSTER_BIND,
    DEFAULT_DISCOVERY_NAME, DEFAULT_GATEWAY_JOIN_PORT, DEFAULT_PEER_PORT, MIN_SECRET_BYTES, Mode,
    PeerDiscovery, Role, Secret,
};
pub use discovery::{GatewayDiscovery, WorkerJoiner};
pub use grpc::GrpcTransport;
pub use router::{ChatEvent, ChatStream, OpenAiChatRequest, Router};
pub use run::{RoleOptions, run_gateway, run_worker};
pub use transport::{ClusterError, PeerTransport, TokenStream};
pub use worker::WorkerService;

/// The client errors a peer (or the router) answers `InvalidArgument`
/// with. Each travels as a stable code in the status details, and the
/// gateway answers with the locally defined message for that code: a peer's
/// status text is never relayed, and nothing depends on matching it.
pub(crate) mod client_errors {
    /// A client-error kind.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Kind {
        /// The request rendered to no prompt tokens.
        EmptyPrompt,
        /// The prompt leaves no room in the peer's context to generate.
        PromptTooLong,
        /// The request's grammar does not parse.
        GrammarInvalid,
        /// The grammar admits no next token.
        GrammarDeadEnd,
        /// The prompt could not be tokenized.
        TokenizationFailed,
        /// A sampling value is out of range (`crate::sampling::validate_sampling`).
        InvalidSampling,
    }

    pub(crate) const KINDS: [Kind; 6] = [
        Kind::EmptyPrompt,
        Kind::PromptTooLong,
        Kind::GrammarInvalid,
        Kind::GrammarDeadEnd,
        Kind::TokenizationFailed,
        Kind::InvalidSampling,
    ];

    /// Any other `InvalidArgument` (one without a known code).
    pub const OTHER: &str = "the model peer rejected the request as invalid";

    impl Kind {
        /// The stable wire code (status details).
        pub fn code(self) -> &'static str {
            match self {
                Kind::EmptyPrompt => "empty_prompt",
                Kind::PromptTooLong => "prompt_too_long",
                Kind::GrammarInvalid => "grammar_invalid",
                Kind::GrammarDeadEnd => "grammar_dead_end",
                Kind::TokenizationFailed => "tokenization_failed",
                Kind::InvalidSampling => "invalid_sampling",
            }
        }

        /// The locally defined client-facing message.
        pub fn message(self) -> &'static str {
            match self {
                Kind::EmptyPrompt => crate::server::EMPTY_PROMPT,
                Kind::PromptTooLong => {
                    "the prompt does not fit the model's context with room to generate"
                }
                Kind::GrammarInvalid => "the request's grammar does not parse",
                Kind::GrammarDeadEnd => {
                    "the grammar admits no next token; generation cannot continue"
                }
                Kind::TokenizationFailed => crate::server::PROMPT_NOT_TOKENIZABLE,
                // The rules themselves live only in
                // `crate::sampling::validate_sampling`.
                Kind::InvalidSampling => {
                    "a sampling value (temperature, top_p, frequency_penalty or \
                     presence_penalty) is out of range"
                }
            }
        }

        /// The `InvalidArgument` status carrying this kind.
        pub fn status(self) -> tonic::Status {
            tonic::Status::with_details(
                tonic::Code::InvalidArgument,
                self.message(),
                self.code().as_bytes().to_vec().into(),
            )
        }

        /// The kind a status carries, from its details code.
        pub fn of(status: &tonic::Status) -> Option<Kind> {
            KINDS
                .into_iter()
                .find(|k| status.details() == k.code().as_bytes())
        }
    }

    /// The client-facing message for an `InvalidArgument` status: its
    /// kind's local message, else [`OTHER`].
    pub fn local_message(status: &tonic::Status) -> &'static str {
        Kind::of(status).map_or(OTHER, Kind::message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A client error travels as a stable code and maps back to its local
    /// message; a status without a known code (whatever its text, which
    /// could carry peer internals) gets the generic message.
    #[test]
    fn peer_client_errors_map_to_local_messages() {
        use client_errors::*;
        // Every kind (the array the decoder searches), so a new one is
        // covered without editing this test.
        for kind in KINDS {
            let status = kind.status();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert_eq!(Kind::of(&status), Some(kind));
            assert_eq!(local_message(&status), kind.message());
        }
        let raw = tonic::Status::invalid_argument(Kind::GrammarDeadEnd.message());
        assert_eq!(Kind::of(&raw), None, "text alone carries no code");
        assert_eq!(local_message(&raw), OTHER);
    }

    #[test]
    fn peer_protocol_version_is_pinned() {
        // Assert the peer wire version itself. The old `assert_ne!` against
        // `distributed::PROTOCOL_VERSION` was a false proxy for independence:
        // it would fail if the shard wire ever also became 1, which says
        // nothing about whether *this* version changed. The "why independent"
        // rationale lives on the const's doc comment.
        assert_eq!(PEER_PROTOCOL_VERSION, 2);
    }

    /// The wire `SamplingParams` must survive the worker's mapping function
    /// unchanged, including the reserved JSON-grammar marker the gateway sets
    /// for a tools request. This exercises `request_sampling_params` (validation
    /// plus field mapping) rather than reading generated struct fields back.
    #[test]
    fn the_json_grammar_marker_survives_the_wire_mapping() {
        let req = proto::GenerateRequest {
            token_ids: vec![1, 2, 3],
            sampling: Some(proto::SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: Some(7),
                max_tokens: 16,
                stop_token_ids: vec![],
                grammar: Some(crate::engine::JSON_GRAMMAR_SENTINEL.to_string()),
            }),
            sequence_id: 0,
            position: 0,
        };
        let mapped = super::worker::request_sampling_params(&req)
            .expect("a normal-range proto sampling shape must map");
        assert_eq!(
            mapped.grammar.as_deref(),
            Some(crate::engine::JSON_GRAMMAR_SENTINEL),
            "the JSON marker must reach the engine's sampling shape"
        );
        assert_eq!(mapped.max_tokens, 16);
        assert_eq!(mapped.top_k, 1);
    }
}
