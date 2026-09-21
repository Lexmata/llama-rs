//! Cluster router: a gateway that routes OpenAI requests to gRPC workers.
//! See `docs/superpowers/specs/2026-09-21-cluster-router-design.md`.

/// Version of the router↔worker gRPC protocol. Independent of
/// [`crate::distributed::PROTOCOL_VERSION`]: the peer service and the shard
/// wire evolve separately, and coupling them would bump both on either change.
pub const PEER_PROTOCOL_VERSION: u32 = 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_protocol_version_is_independent_of_the_shard_wire() {
        // The peer service and the shard wire are separate protocols; a change
        // to one must not bump the other.
        assert_eq!(PEER_PROTOCOL_VERSION, 1);
        assert_ne!(PEER_PROTOCOL_VERSION, crate::distributed::PROTOCOL_VERSION);
    }
}
