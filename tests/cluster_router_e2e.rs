//! End-to-end test of the cluster roles: a `--role worker` process serving
//! `Peer.Generate` over gRPC and a `--role gateway` process serving the OpenAI
//! HTTP surface and routing a chat request to that worker.
//!
//! The two roles are real `llama-rs-server` processes, not in-process
//! instances: this is the only test that exercises the CLI wiring (the
//! `--role`, `--cluster-*` flags, the required secret and a worker joining a
//! gateway by IP) and the process boundary between the gateway and a worker. The in-process coverage of the
//! router and worker lives in `src/cluster`.
//!
//! Whole file is gated on the `cluster` feature so the default build compiles
//! it to nothing.

#![cfg(feature = "cluster")]

mod common;

use llama_rs::cluster::DEFAULT_PEER_PORT;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

/// Generous: the worker `Engine::load`s the checkpoint before it prints its
/// address. The tiny fixture loads in well under a second; CI load and a cold
/// page cache are the only reasons this is not a few seconds.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);

/// A spawned role process. Killed on drop, so an assertion failure mid-test
/// cannot leak a server holding a port.
struct Role {
    child: Child,
    /// The address the process printed once it was listening: `host:port` for
    /// both roles (the gateway prints its HTTP address, the worker its peer
    /// address).
    addr: String,
}

impl Drop for Role {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Spawn `llama-rs-server` with `args`, wait until a stderr line contains
/// `needle`, and return the process plus everything after `needle` on that
/// line (the bound address).
///
/// Reading a framed line and failing loudly on EOF or timeout is what lets the
/// test learn the port from `--cluster-peer-port 0` / `--port 0`; a fixed port
/// would collide with whatever else is running.
fn spawn_role(args: &[&str], needle: &str) -> Role {
    spawn_role_reporting(args, &[needle]).0
}

/// The env var every spawned role reads its cluster secret from.
const SECRET_ENV: &str = "LLAMA_RS_E2E_CLUSTER_SECRET";

/// [`spawn_role`] for several startup lines: waits for each of `needles`
/// (in any order) and returns what followed each one, in `needles` order.
/// The returned [`Role`]'s `addr` is the last needle's value.
///
/// Every role gets the same cluster secret through [`SECRET_ENV`]; the
/// caller passes `--cluster-secret env:...` (or a config file) to use it.
fn spawn_role_reporting(args: &[&str], needles: &[&str]) -> (Role, Vec<String>) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_llama-rs-server"))
        .args(args)
        .env(SECRET_ENV, "e2e-cluster-secret-0123456789abcdef")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn llama-rs-server");

    let stderr = child.stderr.take().expect("stderr was piped");
    let scan: Vec<String> = needles.iter().map(|n| n.to_string()).collect();
    let (tx, rx) = mpsc::channel();
    // The reader must hold the pipe in its own thread: the parent has to stay
    // free to time out if the process never reaches the listening line. When
    // the child exits, `lines()` hits EOF and drops `tx`, so a crashed process
    // fails the recv immediately instead of hanging. It keeps draining after
    // the last needle so later log lines never hit a closed pipe.
    std::thread::spawn(move || {
        // Each line is forwarded, so a failing test shows the child's log.
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            eprintln!("[llama-rs-server] {line}");
            for (i, needle) in scan.iter().enumerate() {
                if let Some(rest) = line.split(needle.as_str()).nth(1) {
                    let _ = tx.send((i, rest.trim().to_string()));
                }
            }
        }
    });

    let mut found: Vec<Option<String>> = vec![None; needles.len()];
    let deadline = std::time::Instant::now() + STARTUP_TIMEOUT;
    while found.iter().any(Option::is_none) {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        match rx.recv_timeout(left) {
            Ok((i, value)) => found[i] = Some(value),
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("llama-rs-server {args:?} did not report all of {needles:?}: {err}");
            }
        }
    }
    let values: Vec<String> = found.into_iter().map(Option::unwrap).collect();
    let addr = values.last().cloned().unwrap_or_default();
    (Role { child, addr }, values)
}

/// One HTTP/1.1 POST, read to EOF (the request sets `Connection: close`).
///
/// Hand-rolled rather than pulling in an HTTP client: the `cluster` feature
/// does not enable `reqwest`, and the test only needs one request.
fn http_post(addr: &str, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap_or_else(|e| panic!("connect {addr}: {e}"));
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .expect("set read timeout");
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).expect("write request");
    stream.flush().expect("flush request");
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .unwrap_or_else(|e| panic!("read response: {e}"));
    response
}

/// One HTTP/1.1 POST whose body is read until the SSE `[DONE]` sentinel, then
/// closed. The response is a `text/event-stream` that stays open (keep-alive),
/// so a read-to-EOF would block until the timeout; stopping at the sentinel is
/// what a streaming client does.
fn http_post_sse(addr: &str, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap_or_else(|e| panic!("connect {addr}: {e}"));
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .expect("set read timeout");
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Accept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).expect("write request");
    stream.flush().expect("flush request");

    let mut response = String::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = stream.read(&mut buf).unwrap_or_else(|e| {
            panic!("read SSE response (have {response:?}): {e}");
        });
        if n == 0 {
            break; // server closed
        }
        response.push_str(&String::from_utf8_lossy(&buf[..n]));
        if response.contains("data: [DONE]") {
            break;
        }
    }
    response
}

/// Spawn a worker role and a gateway role over the tiny fixture, returning both
/// processes (the gateway knows the worker's address). The `TempDir` is the
/// caller's to keep alive for the duration.
fn spawn_pair(model: &str) -> (Role, Role) {
    // `--cluster-peer-port 0` binds an ephemeral port and the worker prints it,
    // so parallel test runs cannot collide on a fixed peer port.
    let secret = format!("env:{SECRET_ENV}");
    // mDNS off: parallel tests must not discover each other's gateways.
    let worker = spawn_role(
        &[
            model,
            "--role",
            "worker",
            "--cluster-peer-port",
            "0",
            "--cluster-secret",
            &secret,
            "--no-cluster-mdns",
            "--cluster-bind",
            "127.0.0.1",
        ],
        "worker peer listening on ",
    );
    // The gateway binds the existing HTTP surface on an ephemeral port too.
    let gateway = spawn_role(
        &[
            model,
            "--role",
            "gateway",
            "--cluster-seed",
            &worker.addr,
            "--port",
            "0",
            "--cluster-secret",
            &secret,
            "--no-cluster-mdns",
            "--cluster-bind",
            "127.0.0.1",
            "--cluster-join-port",
            "0",
        ],
        "gateway listening on http://",
    );
    (worker, gateway)
}

/// A worker role comes up serving gRPC, a gateway role comes up serving HTTP,
/// and a chat request posted to the gateway returns an OpenAI completion
/// produced by the worker's forward pass.
#[test]
fn gateway_role_serves_openai_and_worker_role_serves_grpc() {
    // The tiny synthetic `qwen4exp` fixture every engine-level cluster test
    // loads; the `TempDir` must outlive both processes.
    let (_dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();
    let (_worker, gateway) = spawn_pair(&model);

    let body = http_post(
        &gateway.addr,
        "/v1/chat/completions",
        r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0.0}"#,
    );
    assert!(
        body.contains("\"choices\""),
        "the gateway must return an OpenAI completion, got:\n{body}"
    );
    assert!(
        body.contains("\"chat.completion\""),
        "the response must be an OpenAI chat completion object, got:\n{body}"
    );
}

/// `stream: true` must yield the OpenAI SSE framing — `data: {chunk}\n\n`
/// events ending with `data: [DONE]\n\n` — not a 400 or a JSON body a streaming
/// client would wait forever on.
#[test]
fn gateway_streams_openai_sse() {
    let (_dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();
    let (_worker, gateway) = spawn_pair(&model);

    let body = http_post_sse(
        &gateway.addr,
        "/v1/chat/completions",
        r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0.0,"stream":true}"#,
    );
    assert!(
        body.contains("HTTP/1.1 200"),
        "streaming must be a 200, got:\n{body}"
    );
    assert!(
        body.contains("text/event-stream"),
        "the response must be an SSE stream, got:\n{body}"
    );
    assert!(
        body.contains("chat.completion.chunk"),
        "the SSE chunks must be OpenAI chat.completion.chunk objects, got:\n{body}"
    );
    assert!(
        body.contains("data: [DONE]"),
        "the SSE stream must end with the [DONE] sentinel, got:\n{body}"
    );
}

/// The `[cluster]` table in the server config file is read: a worker role named
/// only by `[cluster].role` (no `--role` flag) still comes up serving gRPC.
/// This is the fix for "the binary only reads flags".
#[test]
fn cluster_role_can_come_from_the_config_file() {
    let (dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();

    let secret_path = dir.path().join("cluster.secret");
    std::fs::write(&secret_path, b"0123456789abcdef0123456789abcdef").unwrap();
    let config_path = dir.path().join("llama-rs.toml");
    std::fs::write(
        &config_path,
        format!(
            "[cluster]\nrole = \"worker\"\nsecret = \"file:{}\"\ndiscovery = false\n\
             [cluster.peer]\nport = 0\n",
            secret_path.display()
        ),
    )
    .unwrap();

    // No `--role` and no `--cluster-peer-port`: both the role and the port
    // come entirely from the config file. `[cluster.peer] port = 0` is an
    // ephemeral bind, so the port the file supplies (and not the built-in
    // default) is the one exercised.
    let worker = spawn_role(
        &[&model, "--config", config_path.to_str().unwrap()],
        "worker peer listening on ",
    );
    assert!(
        !worker.addr.is_empty(),
        "the worker must have bound a peer port from [cluster].role"
    );
    assert!(
        !worker.addr.ends_with(&format!(":{DEFAULT_PEER_PORT}")),
        "the peer port must come from [cluster.peer].port, not the default \
         {DEFAULT_PEER_PORT}; got {}",
        worker.addr,
    );
}

/// `--gpu` reaches the worker role: a worker spawned with `--gpu` still comes
/// up and serves, so the flag is wired through `--role worker` rather than
/// dropped. On a host without a usable GPU, `Engine::load` falls back to CPU
/// (the fused engine's documented tiering), so the load must not fail.
#[test]
fn worker_role_accepts_the_gpu_flag() {
    let (_dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();

    let worker = spawn_role(
        &[
            &model,
            "--role",
            "worker",
            "--gpu",
            "--cluster-peer-port",
            "0",
            "--cluster-secret",
            &format!("env:{SECRET_ENV}"),
            "--no-cluster-mdns",
            "--cluster-bind",
            "127.0.0.1",
        ],
        "worker peer listening on ",
    );
    assert!(
        !worker.addr.is_empty(),
        "a worker with --gpu must still come up on the peer port"
    );
}

/// A gateway with no seeds learns its worker from the worker's Join: the
/// worker dials the gateway's join service by IP, the gateway challenges it
/// with the shared secret, and the next chat request is served by it.
#[test]
fn a_worker_joins_a_seedless_gateway_by_ip_and_serves_it() {
    let (_dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();
    let secret = format!("env:{SECRET_ENV}");

    let (gateway, lines) = spawn_role_reporting(
        &[
            &model,
            "--role",
            "gateway",
            "--port",
            "0",
            "--cluster-secret",
            &secret,
            "--no-cluster-mdns",
            "--cluster-bind",
            "127.0.0.1",
            "--cluster-join-port",
            "0",
        ],
        &["gateway join service on ", "gateway listening on http://"],
    );
    let join = lines[0]
        .split_whitespace()
        .next()
        .expect("the join line names an address")
        .to_string();

    let _worker = spawn_role(
        &[
            &model,
            "--role",
            "worker",
            "--cluster-peer-port",
            "0",
            "--cluster-secret",
            &secret,
            "--no-cluster-mdns",
            "--cluster-bind",
            "127.0.0.1",
            "--cluster-gateway",
            &join,
        ],
        "worker peer listening on ",
    );

    // The gateway holds the request until a worker has joined.
    let body = http_post(
        &gateway.addr,
        "/v1/chat/completions",
        r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.0}"#,
    );
    assert!(
        body.contains("\"chat.completion\""),
        "the joined worker must serve the request, got:\n{body}"
    );
}

/// A cluster role without a secret refuses to start rather than run with a
/// value no peer shares.
#[test]
fn a_role_without_a_secret_refuses_to_start() {
    let (_dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();
    let out = Command::new(env!("CARGO_BIN_EXE_llama-rs-server"))
        .args([&model, "--role", "worker", "--cluster-peer-port", "0"])
        .env_remove("LLAMA_CONFIG")
        .current_dir(_dir.path())
        .output()
        .expect("spawn llama-rs-server");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--cluster-secret"), "stderr was:\n{stderr}");
}

/// The zero-config path over real multicast: the gateway advertises itself,
/// the worker finds it over mDNS (no address given), joins, and serves a
/// chat. Needs an mDNS-capable interface, so not run by default:
/// `cargo test --features cluster --test cluster_router_e2e -- --ignored`.
#[test]
#[ignore]
fn a_worker_finds_the_gateway_over_mdns_and_serves_it() {
    let (_dir, model) = common::write_tiny_qwen4exp_chat_gguf();
    let model = model.to_string_lossy().into_owned();
    let secret = format!("env:{SECRET_ENV}");
    // A unique discovery name keeps other clusters on the LAN out.
    let name = format!(
        "e2e{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    );

    let gateway = spawn_role(
        &[
            &model,
            "--role",
            "gateway",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
            "--cluster-secret",
            &secret,
            "--cluster-name",
            &name,
            "--cluster-join-port",
            "0",
        ],
        "gateway listening on http://",
    );
    let _worker = spawn_role(
        &[
            &model,
            "--role",
            "worker",
            "--host",
            "0.0.0.0",
            "--cluster-peer-port",
            "0",
            "--cluster-secret",
            &secret,
            "--cluster-name",
            &name,
        ],
        "worker peer listening on ",
    );

    let http = gateway.addr.replace("0.0.0.0", "127.0.0.1");
    let body = http_post(
        &http,
        "/v1/chat/completions",
        r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.0}"#,
    );
    assert!(
        body.contains("\"chat.completion\""),
        "the mDNS-joined worker must serve the request, got:\n{body}"
    );
}
