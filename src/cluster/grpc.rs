//! gRPC implementation of [`PeerTransport`].
//!
//! One lazy, long-lived HTTP/2 channel per peer; `Generate` is streamed as
//! token ids into a bounded channel so a worker that outruns the gateway is
//! throttled rather than buffered without limit.

use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;
use tonic::transport::{Channel, Endpoint};

use super::proto;
use super::transport::{ClusterError, PeerTransport, TokenStream};

/// Chunks buffered between the gRPC receive task and a [`TokenStream`]
/// consumer. Bounds memory per in-flight request and applies backpressure.
const CHUNK_BUFFER: usize = 16;

/// A [`PeerTransport`] over a gRPC channel.
pub struct GrpcTransport {
    /// The peer address as given (`host:port`, no scheme).
    addr: String,
    /// The channel, and the literal address it reaches -- the first of the
    /// name's addresses that connected -- which the relay check compares a
    /// worker's proven bound address with.
    /// Dropped when the worker fails verification (`forget_connection`), so
    /// a host-name worker that moved is resolved again on the next use.
    channel: std::sync::Mutex<Option<(Channel, std::net::SocketAddr)>>,
    /// Set on *any* `Hello` response; see [`GrpcTransport::hello_completed`].
    hello_completed: AtomicBool,
    /// Session token attached to `Generate` and `Status`, set by the router
    /// once this peer's `Hello` proof verified.
    session: RwLock<Option<std::sync::Arc<super::auth::Session>>>,
}

impl GrpcTransport {
    /// Configure a transport for `addr`, either bare `host:port` or a full
    /// `http://host:port` URI. A supplied scheme other than `http` (for
    /// example `https`, for which no TLS is configured) is rejected rather
    /// than silently mis-prefixed. The channel is opened on first use, so a
    /// worker may not be up yet.
    pub fn connect(addr: &str) -> Result<Self, ClusterError> {
        // Validated now (a bad scheme or address fails here, not at first use).
        let uri = peer_uri(addr)?;
        Endpoint::from_shared(uri.clone())?;
        let addr = uri
            .split_once("://")
            .map_or(uri.as_str(), |(_, rest)| rest)
            .to_string();
        Ok(Self {
            addr,
            channel: std::sync::Mutex::new(None),
            hello_completed: AtomicBool::new(false),
            session: RwLock::new(None),
        })
    }

    /// True once a `Hello` response has been received from this peer.
    ///
    /// **Not a security boundary.** The flag is set on *any* `Hello` response;
    /// the transport does not validate `proof`. The router verifies it (see
    /// [`super::auth`]) before routing to the peer.
    pub fn hello_completed(&self) -> bool {
        self.hello_completed.load(Ordering::Relaxed)
    }

    async fn channel(&self) -> Result<Channel, ClusterError> {
        Ok(self.connected().await?.0)
    }

    /// The channel and the literal it reaches (opened on first use, and
    /// again after `forget_connection`: each of the name's addresses in turn,
    /// IPv4 first, until one connects).
    async fn connected(&self) -> Result<(Channel, std::net::SocketAddr), ClusterError> {
        if let Some(open) = crate::distributed::lock(&self.channel).clone() {
            return Ok(open);
        }
        let (literal, channel) = crate::distributed::discovery::connect_first(&self.addr)
            .await
            .map_err(|e| match e {
                crate::distributed::discovery::ConnectFirstError::Address(e) => {
                    ClusterError::InvalidAddress {
                        addr: self.addr.clone(),
                        reason: e.to_string(),
                    }
                }
                crate::distributed::discovery::ConnectFirstError::Unreachable(e) => {
                    ClusterError::Transport(e)
                }
            })?;
        // Two first uses dialing at once: the first stored wins, and both use
        // it (so `connected_literal` always names the channel in use).
        let mut slot = crate::distributed::lock(&self.channel);
        Ok(slot.get_or_insert((channel, literal)).clone())
    }

    /// `msg` wrapped in a request to gRPC method `method` carrying the
    /// current session token for it.
    fn authed<T>(&self, method: &'static str, msg: T) -> tonic::Request<T> {
        let mut req = tonic::Request::new(msg);
        let session = crate::distributed::read_lock(&self.session).clone();
        if let Some(token) = session.map(|s| s.token(method)) {
            req.metadata_mut()
                .insert(super::auth::SESSION_METADATA, token);
        }
        req
    }
}

/// Resolve `addr` to an http URI: bare `host:port` gets `http://` prepended,
/// a full URI is used as-is, and any other scheme is rejected.
fn peer_uri(addr: &str) -> Result<String, ClusterError> {
    match addr.split_once("://") {
        Some((scheme, _)) if scheme.eq_ignore_ascii_case("http") => Ok(addr.to_string()),
        Some((scheme, _)) => Err(ClusterError::InvalidAddress {
            addr: addr.to_string(),
            reason: format!("unsupported URI scheme {scheme:?}; only http is supported"),
        }),
        None => Ok(format!("http://{addr}")),
    }
}

#[tonic::async_trait]
impl PeerTransport for GrpcTransport {
    async fn hello(
        &self,
        client_nonce: [u8; 32],
    ) -> Result<(proto::HelloResponse, Option<std::net::SocketAddr>), ClusterError> {
        // The channel and its literal taken together: the literal reported
        // is the one this Hello went over.
        let (channel, literal) = self.connected().await?;
        let mut client = proto::peer_client::PeerClient::new(channel);
        let response = client
            .hello(proto::HelloRequest {
                peer_protocol_version: super::PEER_PROTOCOL_VERSION,
                client_nonce: client_nonce.to_vec(),
            })
            .await?;
        self.hello_completed.store(true, Ordering::Relaxed);
        Ok((response.into_inner(), Some(literal)))
    }

    fn connected_literal(&self) -> Option<std::net::SocketAddr> {
        crate::distributed::lock(&self.channel)
            .as_ref()
            .map(|(_, literal)| *literal)
    }

    fn forget_connection(&self) {
        crate::distributed::lock(&self.channel).take();
    }

    fn session(&self) -> Option<std::sync::Arc<super::auth::Session>> {
        crate::distributed::read_lock(&self.session).clone()
    }

    fn set_session(&self, session: Option<std::sync::Arc<super::auth::Session>>) {
        *crate::distributed::write_lock(&self.session) = session;
    }

    async fn generate(&self, req: proto::GenerateRequest) -> Result<TokenStream, ClusterError> {
        let mut client = proto::peer_client::PeerClient::new(self.channel().await?);
        let mut stream = client
            .generate(self.authed("Generate", req))
            .await?
            .into_inner();
        let (tx, rx) = mpsc::channel(CHUNK_BUFFER);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    // Abort the read as soon as the consumer drops its stream,
                    // even if the peer never sends another message.
                    _ = tx.closed() => break,
                    msg = stream.message() => match msg {
                        Ok(Some(chunk)) => {
                            if tx.send(Ok(chunk)).await.is_err() {
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(status) => {
                            let _ = tx.send(Err(ClusterError::Status(status))).await;
                            break;
                        }
                    }
                }
            }
        });
        Ok(TokenStream::from_receiver(rx))
    }

    async fn status(&self) -> Result<proto::StatusResponse, ClusterError> {
        let mut client = proto::peer_client::PeerClient::new(self.channel().await?);
        Ok(client
            .status(self.authed("Status", proto::StatusRequest {}))
            .await?
            .into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::proto;
    use proto::peer_server::{Peer, PeerServer};

    /// Fake peer: `Generate` yields token ids 7 and 8, then a terminal `done`
    /// chunk. The other RPCs report a fixed identity/status.
    struct FakePeer;

    #[tonic::async_trait]
    impl Peer for FakePeer {
        type GenerateStream =
            futures::stream::Iter<std::vec::IntoIter<Result<proto::TokenChunk, tonic::Status>>>;

        async fn hello(
            &self,
            _req: tonic::Request<proto::HelloRequest>,
        ) -> Result<tonic::Response<proto::HelloResponse>, tonic::Status> {
            Ok(tonic::Response::new(proto::HelloResponse {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                server_nonce: vec![1, 2, 3],
                instance_uuid: "fake-instance".to_string(),
                role: "replica".to_string(),
                model: "fake-model".to_string(),
                layers: "all".to_string(),
                context_window: 4096,
                max_inflight: 1,
                proof: vec![],
                bound_address: String::new(),
                cluster: String::new(),
            }))
        }

        async fn generate(
            &self,
            _req: tonic::Request<proto::GenerateRequest>,
        ) -> Result<tonic::Response<Self::GenerateStream>, tonic::Status> {
            let chunks = vec![
                Ok(proto::TokenChunk {
                    token_id: 7,
                    done: false,
                    stop_reason: String::new(),
                }),
                Ok(proto::TokenChunk {
                    token_id: 8,
                    done: false,
                    stop_reason: String::new(),
                }),
                Ok(proto::TokenChunk {
                    token_id: 0,
                    done: true,
                    stop_reason: "stop".to_string(),
                }),
            ];
            Ok(tonic::Response::new(futures::stream::iter(chunks)))
        }

        async fn forward(
            &self,
            _req: tonic::Request<crate::cluster::distributed::ForwardRequest>,
        ) -> Result<tonic::Response<crate::cluster::distributed::ForwardResponse>, tonic::Status>
        {
            Err(tonic::Status::unimplemented("forward is task 4"))
        }

        async fn configure(
            &self,
            _req: tonic::Request<crate::cluster::distributed::ConfigureRequest>,
        ) -> Result<tonic::Response<crate::cluster::distributed::ConfigureResponse>, tonic::Status>
        {
            Err(tonic::Status::unimplemented("configure is task 4"))
        }

        async fn status(
            &self,
            _req: tonic::Request<proto::StatusRequest>,
        ) -> Result<tonic::Response<proto::StatusResponse>, tonic::Status> {
            Ok(tonic::Response::new(proto::StatusResponse {
                in_flight: 2,
                tokens_generated: 42,
            }))
        }
    }

    /// Peer whose stream fails after the first chunk, to pin how a mid-stream
    /// gRPC error reaches the consumer.
    struct FailingPeer;

    #[tonic::async_trait]
    impl Peer for FailingPeer {
        type GenerateStream =
            futures::stream::Iter<std::vec::IntoIter<Result<proto::TokenChunk, tonic::Status>>>;

        async fn hello(
            &self,
            _req: tonic::Request<proto::HelloRequest>,
        ) -> Result<tonic::Response<proto::HelloResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("hello"))
        }

        async fn generate(
            &self,
            _req: tonic::Request<proto::GenerateRequest>,
        ) -> Result<tonic::Response<Self::GenerateStream>, tonic::Status> {
            let chunks = vec![
                Ok(proto::TokenChunk {
                    token_id: 7,
                    done: false,
                    stop_reason: String::new(),
                }),
                Err(tonic::Status::internal("worker exploded")),
            ];
            Ok(tonic::Response::new(futures::stream::iter(chunks)))
        }

        async fn forward(
            &self,
            _req: tonic::Request<crate::cluster::distributed::ForwardRequest>,
        ) -> Result<tonic::Response<crate::cluster::distributed::ForwardResponse>, tonic::Status>
        {
            Err(tonic::Status::unimplemented("forward is task 4"))
        }

        async fn configure(
            &self,
            _req: tonic::Request<crate::cluster::distributed::ConfigureRequest>,
        ) -> Result<tonic::Response<crate::cluster::distributed::ConfigureResponse>, tonic::Status>
        {
            Err(tonic::Status::unimplemented("configure is task 4"))
        }

        async fn status(
            &self,
            _req: tonic::Request<proto::StatusRequest>,
        ) -> Result<tonic::Response<proto::StatusResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("status"))
        }
    }

    async fn spawn_peer<S>(service: S) -> String
    where
        S: Peer,
    {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback bind for a fake peer must succeed");
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            crate::distributed::transport::server()
                .add_service(PeerServer::new(service))
                .serve_with_incoming(crate::distributed::transport::incoming(listener))
                .await
                .unwrap();
        });
        addr.to_string()
    }

    async fn spawn_fake_peer() -> String {
        spawn_peer(FakePeer).await
    }

    #[tokio::test]
    async fn generate_streams_chunks_from_the_peer() {
        let addr = spawn_fake_peer().await;
        let t = GrpcTransport::connect(&addr).unwrap();
        let mut s = t
            .generate(proto::GenerateRequest {
                token_ids: vec![1],
                ..Default::default()
            })
            .await
            .unwrap();
        let mut ids = vec![];
        while let Some(Ok(c)) = s.next().await {
            if c.done {
                break;
            }
            ids.push(c.token_id)
        }
        assert_eq!(ids, vec![7, 8]);
    }

    #[tokio::test]
    async fn hello_reports_the_peer_identity() {
        let addr = spawn_fake_peer().await;
        let t = GrpcTransport::connect(&addr).unwrap();
        assert!(!t.hello_completed());
        let (resp, carried_by) = t.hello([9u8; 32]).await.unwrap();
        // The literal reported is the one the Hello went over.
        assert_eq!(carried_by, t.connected_literal());
        assert_eq!(resp.instance_uuid, "fake-instance");
        assert_eq!(resp.role, "replica");
        assert_eq!(
            resp.peer_protocol_version,
            crate::cluster::PEER_PROTOCOL_VERSION
        );
        assert!(t.hello_completed());
    }

    #[test]
    fn connect_accepts_a_full_http_uri_or_a_bare_host_port() {
        GrpcTransport::connect("127.0.0.1:50051").unwrap();
        GrpcTransport::connect("http://127.0.0.1:50051").unwrap();
    }

    #[test]
    fn connect_rejects_an_unsupported_scheme() {
        // A caller-supplied https URI must not become http://https://...
        match GrpcTransport::connect("https://127.0.0.1:50051") {
            Err(ClusterError::InvalidAddress { addr, reason }) => {
                assert_eq!(addr, "https://127.0.0.1:50051");
                assert!(reason.contains("https"), "reason was {reason:?}");
            }
            Err(other) => panic!("expected an invalid-address error, got {other:?}"),
            Ok(_) => panic!("expected an https address to be rejected"),
        }
    }

    #[tokio::test]
    async fn status_reports_in_flight_and_tokens_generated() {
        let addr = spawn_fake_peer().await;
        let t = GrpcTransport::connect(&addr).unwrap();
        let resp = t.status().await.unwrap();
        assert_eq!(resp.in_flight, 2);
        assert_eq!(resp.tokens_generated, 42);
    }

    #[tokio::test]
    async fn generate_surfaces_a_peer_error_after_a_chunk() {
        let addr = spawn_peer(FailingPeer).await;
        let t = GrpcTransport::connect(&addr).unwrap();
        let mut s = t.generate(proto::GenerateRequest::default()).await.unwrap();
        let first = s.next().await.unwrap().unwrap();
        assert_eq!(first.token_id, 7);
        match s.next().await {
            Some(Err(ClusterError::Status(status))) => {
                assert_eq!(status.code(), tonic::Code::Internal)
            }
            other => panic!("expected a status error, got {other:?}"),
        }
    }
}
