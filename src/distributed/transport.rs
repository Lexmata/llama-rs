//! Network transport tuning shared by every channel and server in a cluster.
//!
//! Pipeline parallelism is latency-bound on decode (one small hidden state
//! per stage per token) and bandwidth-bound on prefill and wire-path loads
//! (`[T, hidden]` f32 per hop, whole layers per load). tonic's defaults are
//! tuned for neither:
//!
//! * HTTP/2's initial flow-control window is 64 KiB per stream. A sender may
//!   only have one window of unacknowledged bytes in flight, so throughput is
//!   capped at `window / RTT` -- about 64 MB/s on a 1 ms LAN, a quarter of a
//!   2.5 GbE link and a small fraction of 10/25 GbE -- no matter how fast the
//!   link is. Large static windows remove that cap without depending on the
//!   BDP estimator converging.
//! * Nagle's algorithm can hold the tail of a small decode message for an
//!   ACK. `TCP_NODELAY` sends it immediately.
//! * An idle cluster (an operator reading output) must keep its connections:
//!   HTTP/2 and TCP keepalives detect a dead peer without a forward having to
//!   time out first, and keep NAT/conntrack state warm.
//!
//! Every endpoint and server in the cluster -- shards, expert workers, the
//! root's Join service, and the gateway/worker peer service -- goes through
//! these builders, so client and server can never disagree on frame or
//! window sizes.

use std::time::Duration;

use tonic::transport::{Endpoint, Server};

use super::{DistributedError, DistributedResult};

/// Per-stream HTTP/2 flow-control window. One prefill message of a 4096-token
/// prompt on an 8192-wide model is 128 MiB; 16 MiB lets a sender keep a
/// multi-gigabit link busy at LAN round-trip times.
pub const STREAM_WINDOW_BYTES: u32 = 16 * 1024 * 1024;

/// Per-connection window: several sequences' streams share one connection
/// (tonic multiplexes), so it is larger than one stream's.
pub const CONNECTION_WINDOW_BYTES: u32 = 64 * 1024 * 1024;

/// HTTP/2 DATA frame ceiling. Bigger frames mean fewer frame headers and
/// fewer wakeups per message; 1 MiB is well inside the 16 MiB protocol limit.
pub const MAX_FRAME_BYTES: u32 = 1024 * 1024;

const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(20);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(20);
const TCP_KEEPALIVE: Duration = Duration::from_secs(30);

/// `address` without a leading `http://` (in any letter case), the one
/// scheme the cluster speaks.
pub fn strip_http(address: &str) -> &str {
    match address.split_once("://") {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("http") => rest,
        _ => address,
    }
}

/// A tuned client endpoint for `address` ("host:port", or a full URI).
pub fn endpoint(address: &str, connect_timeout: Duration) -> DistributedResult<Endpoint> {
    // One scheme rule (`strip_http`): `http://` in any case is dropped,
    // anything else left is refused.
    let bare = strip_http(address);
    let uri = match bare.split_once("://") {
        // No TLS is configured: an `https://` (or any other) address would
        // only fail later with a less obvious error.
        Some((scheme, _)) => {
            return Err(DistributedError::Config(format!(
                "invalid peer address '{address}': scheme {scheme:?} is not supported \
                 (plain gRPC: give HOST:PORT or http://HOST:PORT)"
            )));
        }
        None => format!("http://{bare}"),
    };
    let ep = Endpoint::from_shared(uri)
        .map_err(|e| DistributedError::Config(format!("invalid peer address '{address}': {e}")))?;
    Ok(tuned(ep).connect_timeout(connect_timeout))
}

/// Apply the cluster's transport tuning to an endpoint built elsewhere.
pub fn tuned(ep: Endpoint) -> Endpoint {
    ep.tcp_nodelay(true)
        .tcp_keepalive(Some(TCP_KEEPALIVE))
        .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
        .keep_alive_timeout(KEEPALIVE_TIMEOUT)
        .keep_alive_while_idle(true)
        .initial_stream_window_size(STREAM_WINDOW_BYTES)
        .initial_connection_window_size(CONNECTION_WINDOW_BYTES)
        .max_frame_size(MAX_FRAME_BYTES)
}

/// A tuned server builder, matching [`endpoint`].
pub fn server() -> Server {
    Server::builder()
        .tcp_nodelay(true)
        .tcp_keepalive(Some(TCP_KEEPALIVE))
        .http2_keepalive_interval(Some(KEEPALIVE_INTERVAL))
        .http2_keepalive_timeout(Some(KEEPALIVE_TIMEOUT))
        .initial_stream_window_size(STREAM_WINDOW_BYTES)
        .initial_connection_window_size(CONNECTION_WINDOW_BYTES)
        .max_frame_size(MAX_FRAME_BYTES)
}

/// A tuned accept stream for an already-bound listener.
///
/// `Server::tcp_nodelay`/`tcp_keepalive` only reach sockets the server binds
/// itself (`serve(addr)`); a caller that binds first and passes
/// `TcpIncoming::from(listener)` -- every server here, so the port is held
/// from the moment it is picked -- silently gets Nagle back on every
/// accepted connection. This sets both on the incoming stream instead.
pub fn incoming(listener: tokio::net::TcpListener) -> tonic::transport::server::TcpIncoming {
    tonic::transport::server::TcpIncoming::from(listener)
        .with_nodelay(Some(true))
        .with_keepalive(Some(TCP_KEEPALIVE))
}

/// Bind a TCP listener for a cluster gRPC service on `host:port`.
///
/// `::` (or an empty host) listens on every IPv4 AND IPv6 address: one
/// `[::]` socket with `IPV6_V6ONLY` explicitly off, so the result does not
/// depend on the OS default (on by default on Windows and the BSDs, and on
/// Linux with `net.ipv6.bindv6only=1`). `::` is also the DEFAULT, so where
/// such a socket cannot be had (no IPv6, dual-stack refused) it falls back
/// to `0.0.0.0` with a warning; only a taken port is an error. Any other
/// host -- `0.0.0.0` included, which means every IPv4 address and no IPv6
/// one -- binds as given.
pub async fn bind_listener(host: &str, port: u16) -> std::io::Result<tokio::net::TcpListener> {
    let host = host.trim_matches(|c| c == '[' || c == ']');
    // Dual-stack only for `::` (or no host): an explicit `0.0.0.0` means
    // IPv4 alone, and must not open the service on IPv6 addresses too.
    if host.is_empty() || host == "::" {
        use socket2::{Domain, Protocol, Socket, Type};
        // `::` is also the DEFAULT bind, so a host where dual-stack is not
        // possible (no IPv6, or [::] refused) still starts -- on IPv4, said
        // out loud. Only a taken port is an error: binding IPv4 alone on it
        // would split the service in two.
        match Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP))
            .and_then(|socket| dual_stack(socket, port))
        {
            Ok(listener) => return Ok(listener),
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => return Err(e),
            Err(e) => {
                tracing::warn!(
                    "no dual-stack listener on [::]:{port} ({e}); listening on IPv4 only"
                );
            }
        }
        return tokio::net::TcpListener::bind(("0.0.0.0", port)).await;
    }
    tokio::net::TcpListener::bind((host, port)).await
}

fn dual_stack(socket: socket2::Socket, port: u16) -> std::io::Result<tokio::net::TcpListener> {
    socket.set_only_v6(false).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!(
                "cannot listen dual-stack on [::]:{port} ({e}); bind 0.0.0.0 for IPv4 or a \
                 specific IPv6 address instead"
            ),
        )
    })?;
    #[cfg(unix)]
    {
        socket.set_reuse_address(true)?;
    }
    socket.set_nonblocking(true)?;
    let addr = std::net::SocketAddr::from((std::net::Ipv6Addr::UNSPECIFIED, port));
    socket.bind(&addr.into())?;
    socket.listen(1024)?;
    tokio::net::TcpListener::from_std(socket.into())
}

/// The host a peer should dial back for a service bound to `ip`, when the
/// bind names one specific, routable interface: `None` for a wildcard
/// (`0.0.0.0`, `::` -- the Join's source address is used then), loopback,
/// or a link-local address (IPv6 link-local needs a scope id the dial
/// address cannot carry; IPv4 link-local is not routed).
pub fn advertisable_bind(ip: std::net::IpAddr) -> Option<String> {
    (!ip.is_unspecified() && !ip.is_loopback() && !is_link_local(ip)).then(|| ip.to_string())
}

/// The one link-local rule for the cluster: 169.254/16 (not routed) or
/// fe80::/10 (needs a scope id no dial address can carry). Such an address
/// is never dialed back, advertised or joined from.
pub fn is_link_local(ip: std::net::IpAddr) -> bool {
    match canonical_ip(ip) {
        std::net::IpAddr::V4(v4) => v4.is_link_local(),
        std::net::IpAddr::V6(v6) => v6.is_unicast_link_local(),
    }
}

/// `ip` with an IPv4-mapped IPv6 address unmapped: one spelling per host,
/// so a dual-stack listener's view of an IPv4 peer compares equal to it.
pub(crate) fn canonical_ip(ip: std::net::IpAddr) -> std::net::IpAddr {
    match ip {
        std::net::IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map(std::net::IpAddr::V4)
            .unwrap_or(std::net::IpAddr::V6(v6)),
        v4 => v4,
    }
}

/// `a` with its IP canonical (see [`canonical_ip`]); an IPv6 scope id is
/// kept (it is needed to dial a link-local address).
pub(crate) fn canonical_socket(a: std::net::SocketAddr) -> std::net::SocketAddr {
    match a {
        std::net::SocketAddr::V6(v6) => match v6.ip().to_ipv4_mapped() {
            Some(v4) => std::net::SocketAddr::new(v4.into(), v6.port()),
            None => a,
        },
        v4 => v4,
    }
}

/// [`canonical_socket`] without an IPv6 scope id, for COMPARING addresses
/// seen by two hosts: each host's scope id is its own interface index.
pub(crate) fn scopeless(a: std::net::SocketAddr) -> std::net::SocketAddr {
    match canonical_socket(a) {
        std::net::SocketAddr::V6(v6) => {
            std::net::SocketAddr::V6(std::net::SocketAddrV6::new(*v6.ip(), v6.port(), 0, 0))
        }
        v4 => v4,
    }
}

/// Whether `a` and `b` name the same endpoint (see [`scopeless`]), for the
/// relay checks. (A link-local address is compared without its scope id --
/// each host's own interface index, meaningless to the other -- so a seed an
/// operator lists at a link-local address can be verified. Two hosts holding
/// the SAME link-local address on different links would compare equal; such
/// addresses are interface-derived and practically unique, and joins and
/// advertisements refuse link-local addresses outright.)
pub(crate) fn same_endpoint(a: std::net::SocketAddr, b: std::net::SocketAddr) -> bool {
    scopeless(a) == scopeless(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_have_one_spelling() {
        let mapped: std::net::SocketAddr = "[::ffff:10.0.0.2]:5000".parse().unwrap();
        let plain: std::net::SocketAddr = "10.0.0.2:5000".parse().unwrap();
        assert_eq!(canonical_socket(mapped), plain);
        assert_eq!(canonical_ip(mapped.ip()), plain.ip());
        let s7: std::net::SocketAddr = "[fe80::1%7]:5000".parse().unwrap();
        let s2: std::net::SocketAddr = "[fe80::1%2]:5000".parse().unwrap();
        assert_eq!(canonical_socket(s7), s7, "the scope is kept for dialing");
        assert!(same_endpoint(s7, s2));
        assert!(same_endpoint(mapped, plain));
        assert!(!same_endpoint(plain, "10.0.0.2:5001".parse().unwrap()));
    }

    /// `0.0.0.0` is IPv4 only; `::` is the dual-stack wildcard.
    #[tokio::test]
    async fn an_explicit_ipv4_wildcard_does_not_open_ipv6() {
        let v4 = bind_listener("0.0.0.0", 0).await.unwrap();
        assert!(v4.local_addr().unwrap().is_ipv4());
        // `::` binds IPv6 (dual-stack) where the host has IPv6.
        if let Ok(any) = bind_listener("::", 0).await {
            let a = any.local_addr().unwrap();
            assert!(a.ip().is_unspecified(), "{a}");
        }
    }

    #[test]
    fn only_a_specific_routable_bind_is_advertised() {
        let ip = |s: &str| s.parse::<std::net::IpAddr>().unwrap();
        assert_eq!(
            advertisable_bind(ip("10.99.0.2")).as_deref(),
            Some("10.99.0.2")
        );
        assert_eq!(advertisable_bind(ip("fd00::2")).as_deref(), Some("fd00::2"));
        for none in [
            "0.0.0.0",
            "::",
            "127.0.0.1",
            "::1",
            "169.254.1.2",
            "fe80::1",
        ] {
            assert_eq!(advertisable_bind(ip(none)), None, "{none}");
        }
    }

    #[test]
    fn strip_http_ignores_case_and_keeps_other_schemes() {
        assert_eq!(strip_http("http://h:1"), "h:1");
        assert_eq!(strip_http("HTTP://h:1"), "h:1");
        assert_eq!(strip_http("h:1"), "h:1");
        assert_eq!(strip_http("https://h:1"), "https://h:1");
    }

    #[test]
    fn endpoint_accepts_host_port_and_full_uris() {
        endpoint("10.0.0.5:50051", Duration::from_secs(1)).unwrap();
        endpoint("http://[fe80::1]:50051", Duration::from_secs(1)).unwrap();
        assert!(endpoint("not a uri at all", Duration::from_secs(1)).is_err());
        // No TLS is configured: other schemes are refused up front.
        assert!(endpoint("https://10.0.0.5:50051", Duration::from_secs(1)).is_err());
        assert!(endpoint("HTTP://10.0.0.5:50051", Duration::from_secs(1)).is_ok());
    }

    /// HTTP/2 caps a window at 2^31-1 and a frame at 2^24-1; a value past
    /// either is a protocol error at connection setup, not at compile time.
    #[test]
    fn windows_and_frames_are_inside_protocol_limits() {
        const { assert!(STREAM_WINDOW_BYTES < (1 << 31)) };
        const { assert!(CONNECTION_WINDOW_BYTES < (1 << 31)) };
        const { assert!(MAX_FRAME_BYTES >= 16_384 && MAX_FRAME_BYTES < (1 << 24)) };
    }
}
