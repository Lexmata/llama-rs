//! CAI-47: `HfClient::download_range` against a real HTTP server.
//!
//! The converter's planning pass reads each input shard's SafeTensors header
//! by byte range, so the failure modes here decide whether a 756 GB
//! conversion starts correctly or buffers an entire shard into memory. All
//! of that logic -- the 206-vs-200 check, the length verification, the
//! gated-repo message -- was previously untested because it needs a server.
//!
//! A hand-rolled `TcpListener` rather than a mock crate: the behaviour under
//! test is HTTP-level (does a 200 to a Range request get rejected?), so a
//! mock that speaks the client's own abstraction would assume away the thing
//! being checked. No new dependency either.

#![cfg(feature = "huggingface")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;

use llama_rs::huggingface::HfClient;

/// How the stub server should answer.
#[derive(Clone, Copy)]
enum Behaviour {
    /// Honour Range correctly.
    Partial,
    /// Ignore Range and send the whole body with 200 -- what a plain static
    /// file server or a caching proxy does.
    IgnoreRange,
    /// Answer 206 but with fewer bytes than asked for.
    ShortBody,
    Unauthorized,
    Forbidden,
}

const BODY: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

/// Serve exactly one request, then exit. Returns the bound address and the
/// `Range` header the client sent (if any), so tests can assert the request
/// as well as the response handling.
fn serve_once(behaviour: Behaviour) -> (String, mpsc::Receiver<Option<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        let Ok((stream, _)) = listener.accept() else {
            let _ = tx.send(None);
            return;
        };
        let range = handle(stream, behaviour);
        let _ = tx.send(range);
    });

    (format!("http://{addr}"), rx)
}

fn handle(mut stream: TcpStream, behaviour: Behaviour) -> Option<String> {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut range_header = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some(v) = line
            .strip_prefix("Range: ")
            .or_else(|| line.strip_prefix("range: "))
        {
            range_header = Some(v.trim().to_string());
        }
    }

    // Parse `bytes=start-end` so Partial can answer honestly.
    let (start, end) = range_header
        .as_deref()
        .and_then(|r| r.strip_prefix("bytes="))
        .and_then(|r| r.split_once('-'))
        .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
        .unwrap_or((0, BODY.len() - 1));

    let response: Vec<u8> = match behaviour {
        Behaviour::Partial => {
            let slice = &BODY[start..=end.min(BODY.len() - 1)];
            let mut r = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                slice.len()
            )
            .into_bytes();
            r.extend_from_slice(slice);
            r
        }
        Behaviour::IgnoreRange => {
            let mut r = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                BODY.len()
            )
            .into_bytes();
            r.extend_from_slice(BODY);
            r
        }
        Behaviour::ShortBody => {
            let slice = &BODY[start..start + 1];
            let mut r = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                slice.len()
            )
            .into_bytes();
            r.extend_from_slice(slice);
            r
        }
        Behaviour::Unauthorized => {
            b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
        }
        Behaviour::Forbidden => {
            b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
        }
    };

    let _ = stream.write_all(&response);
    let _ = stream.flush();
    // Drain so the client sees a clean close rather than a reset.
    let mut sink = Vec::new();
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(50)));
    let _ = stream.read_to_end(&mut sink);
    range_header
}

/// Each test sets HF_ENDPOINT, which the whole process shares, so they must
/// not run concurrently.
fn with_endpoint<T>(addr: &str, f: impl FnOnce() -> T) -> T {
    use std::sync::Mutex;
    static LOCK: Mutex<()> = Mutex::new(());

    /// Clears the variable even if `f` panics.
    ///
    /// Without this, a panic inside the closure leaves `HF_ENDPOINT` pointing
    /// at a dead port, and every later test in this file fails against that
    /// instead of its own server -- which buries the real failure under a
    /// pile of unrelated ones.
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            // SAFETY: the LOCK guard outlives this, so no other test thread
            // is touching HF_ENDPOINT.
            unsafe { std::env::remove_var("HF_ENDPOINT") };
        }
    }

    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: serialized by LOCK; no other thread reads HF_ENDPOINT here.
    unsafe { std::env::set_var("HF_ENDPOINT", addr) };
    let _clear = Clear;
    f()
}

#[test]
fn a_range_request_returns_exactly_the_requested_bytes() {
    let (addr, rx) = serve_once(Behaviour::Partial);
    let got = with_endpoint(&addr, || {
        HfClient::new().download_range("org/model", "model.safetensors", 4, 11)
    })
    .expect("a well-behaved 206 must succeed");

    assert_eq!(got, b"456789ab".to_vec());
    assert_eq!(
        rx.recv().unwrap().as_deref(),
        Some("bytes=4-11"),
        "the client must send an inclusive byte range"
    );
}

/// The header-reading pass exists so a 5 GB shard is never pulled to read a
/// few KB. A server that ignores `Range` answers 200 with the whole body; if
/// that were accepted, the shard would be buffered into memory anyway and
/// the entire point of the pass would be silently lost.
#[test]
fn a_server_that_ignores_range_is_refused_not_accepted() {
    let (addr, _rx) = serve_once(Behaviour::IgnoreRange);
    let err = with_endpoint(&addr, || {
        HfClient::new().download_range("org/model", "model.safetensors", 0, 7)
    })
    .expect_err("a 200 response to a Range request must not be treated as success");

    let msg = err.to_string();
    assert!(
        msg.contains("206") && msg.contains("whole file"),
        "error must explain what went wrong, got: {msg}"
    );
}

#[test]
fn a_short_partial_response_is_refused() {
    let (addr, _rx) = serve_once(Behaviour::ShortBody);
    let err = with_endpoint(&addr, || {
        HfClient::new().download_range("org/model", "model.safetensors", 0, 7)
    })
    .expect_err("a 206 with the wrong number of bytes must not be trusted");
    assert!(
        err.to_string().contains("expected 8"),
        "error must name the expected length: {err}"
    );
}

/// A gated repository is the single most likely first-contact failure, and
/// before this it surfaced as a bare HTTP status with no hint about tokens.
#[test]
fn a_gated_repository_says_how_to_authenticate() {
    for behaviour in [Behaviour::Unauthorized, Behaviour::Forbidden] {
        let (addr, _rx) = serve_once(behaviour);
        let err = with_endpoint(&addr, || {
            HfClient::new().download_range("org/gated", "model.safetensors", 0, 7)
        })
        .expect_err("401/403 must be an error");
        let msg = err.to_string();
        assert!(
            msg.contains("HF_TOKEN") && msg.contains("gated"),
            "error must point at the token, got: {msg}"
        );
    }
}

#[test]
fn an_inverted_range_is_refused_before_any_request() {
    // No server: this must fail before a connection is attempted.
    let err = with_endpoint("http://127.0.0.1:1", || {
        HfClient::new().download_range("org/model", "f", 10, 4)
    })
    .expect_err("end < start is nonsense");
    assert!(err.to_string().contains("invalid byte range"), "{err}");
}
