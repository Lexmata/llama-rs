//! Cluster router: a gateway that routes OpenAI requests to gRPC workers.
//! See `docs/superpowers/specs/2026-09-21-cluster-router-design.md`.

/// Version of the router↔worker gRPC protocol. Independent of
/// [`crate::distributed::PROTOCOL_VERSION`]: the peer service and the shard
/// wire evolve separately, and coupling them would bump both on either change.
pub const PEER_PROTOCOL_VERSION: u32 = 1;

/// Generated tonic types for the router↔worker `peer.proto` contract.
///
/// `Forward`/`Configure` RPCs reuse the [`crate::distributed`] messages via a
/// proto import, so there is a single definition of each on the wire.
pub mod proto {
    tonic::include_proto!("peer");
}

// `peer.proto` imports `distributed.proto`, so prost emits its references as
// `super::super::distributed::*` (relative to the generated `peer_client` /
// `peer_server` modules nested under `proto`). Bridge that path to the proto
// types already generated in `crate::distributed` rather than regenerating
// them here.
pub(crate) use crate::distributed::proto as distributed;

mod config;
mod grpc;
mod router;
mod run;
mod transport;
mod worker;

pub use config::{
    ALLOW_LITERAL_SECRET_ENV, ClusterSection, ConfigError, DEFAULT_PEER_PORT, Mode, Role, Secret,
};
pub use grpc::GrpcTransport;
pub use router::{ChatEvent, ChatStream, OpenAiChatRequest, Router};
pub use run::{MODEL_NATIVE_CONTEXT, RoleOptions, run_gateway, run_worker};
pub use transport::{ClusterError, PeerTransport, TokenStream};
pub use worker::WorkerService;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_protocol_version_is_pinned() {
        // Assert the peer wire version itself. The old `assert_ne!` against
        // `distributed::PROTOCOL_VERSION` was a false proxy for independence:
        // it would fail if the shard wire ever also became 1, which says
        // nothing about whether *this* version changed. The "why independent"
        // rationale lives on the const's doc comment.
        assert_eq!(PEER_PROTOCOL_VERSION, 1);
    }

    #[test]
    fn generate_request_carries_ids_and_a_normalized_sampling_shape() {
        let req = proto::GenerateRequest {
            token_ids: vec![1, 2, 3],
            sampling: Some(proto::SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: Some(7),
                max_tokens: 16,
                stop_token_ids: vec![],
                grammar: None,
            }),
            sequence_id: 0,
            position: 0,
        };
        assert_eq!(req.token_ids, vec![1, 2, 3]);
        assert_eq!(req.sampling.unwrap().max_tokens, 16);
    }
}
