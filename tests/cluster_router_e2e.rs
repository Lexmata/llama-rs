//! End-to-end test of the cluster roles: a `--role worker` process serving
//! `Peer.Generate` over gRPC and a `--role gateway` process serving the OpenAI
//! HTTP surface and routing a chat request to that worker.
//!
//! The two roles are real `llama-rs-server` processes, not in-process
//! instances: this is the only test that exercises the CLI wiring (the
//! `--role`, `--cluster-peer-port` and `--cluster-seed` flags) and the process
//! boundary between the gateway and a worker. The in-process coverage of the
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
    let mut child = Command::new(env!("CARGO_BIN_EXE_llama-rs-server"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn llama-rs-server");

    let stderr = child.stderr.take().expect("stderr was piped");
    let scan = needle.to_string();
    let (tx, rx) = mpsc::channel();
    // The reader must hold the pipe in its own thread: the parent has to stay
    // free to time out if the process never reaches the listening line. When
    // the child exits, `lines()` hits EOF and drops `tx`, so a crashed process
    // fails the recv immediately instead of hanging.
    std::thread::spawn(move || {
        // The reader keeps draining for the child's whole life: closing the
        // pipe once the listening line is seen would make the child's next
        // log write fail (and the logger's own failure report panic), and
        // each line is forwarded so a failing test shows the child's log.
        let mut found = false;
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            eprintln!("[llama-rs-server] {line}");
            if !found && let Some(rest) = line.split(scan.as_str()).nth(1) {
                let _ = tx.send(rest.trim().to_string());
                found = true;
            }
        }
    });

    match rx.recv_timeout(STARTUP_TIMEOUT) {
        Ok(addr) => Role { child, addr },
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("llama-rs-server {args:?} did not report {needle:?}: {err}");
        }
    }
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
    let worker = spawn_role(
        &[model, "--role", "worker", "--cluster-peer-port", "0"],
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
            "[cluster]\nrole = \"worker\"\nsecret = \"file:{}\"\n[cluster.peer]\nport = 0\n",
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
        ],
        "worker peer listening on ",
    );
    assert!(
        !worker.addr.is_empty(),
        "a worker with --gpu must still come up on the peer port"
    );
}
