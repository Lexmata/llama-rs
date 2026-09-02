//! CAI-52: resumable downloads and real content verification.
//!
//! A checkpoint shard is tens to hundreds of gigabytes, so a dropped
//! connection partway through is the normal case rather than the exceptional
//! one. Two properties follow, and neither had coverage:
//!
//!   * a transfer that dies mid-body must be CONTINUED, not restarted --
//!     otherwise a flaky link never converges;
//!   * a transfer that completes must be checked against what the repository
//!     actually published, because everything downstream reads the cached
//!     file without ever looking at it again.
//!
//! The two interact: a resumed download must hash the bytes already on disk,
//! or resumption and verification are mutually exclusive.

#![cfg(feature = "huggingface")]

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use llama_rs::huggingface::{FileIntegrity, HfClient};

const BODY: &[u8] = b"the quick brown fox jumps over the lazy dog, repeatedly and at length";

/// sha256 of BODY, computed by the same crate the client uses -- a literal
/// would only prove the test and the code agree on a constant.
fn body_sha256() -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(BODY);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Serve `BODY`, cutting the connection after `cut` bytes of the body when
/// `cut` is `Some`. Honours `Range` so a resumed request continues correctly.
fn serve(
    cut: Option<usize>,
    requests: Arc<AtomicUsize>,
) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);

    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            let n = requests.fetch_add(1, Ordering::SeqCst);
            // Only the FIRST response is truncated; a retry must succeed, or
            // the test could not tell "resumed" from "never finished".
            handle(stream, if n == 0 { cut } else { None }, &log_thread);
        }
    });

    (format!("http://{addr}"), log)
}

fn handle(mut stream: TcpStream, cut: Option<usize>, log: &Arc<std::sync::Mutex<Vec<String>>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut first = String::new();
    if reader.read_line(&mut first).unwrap_or(0) == 0 {
        return;
    }
    let mut range = None;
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
            range = Some(v.trim().to_string());
        }
    }
    log.lock()
        .unwrap()
        .push(range.clone().unwrap_or_else(|| "<none>".into()));

    let start = range
        .as_deref()
        .and_then(|r| r.strip_prefix("bytes="))
        .and_then(|r| r.split_once('-'))
        .and_then(|(a, _)| a.parse::<usize>().ok())
        .unwrap_or(0);
    let slice = &BODY[start.min(BODY.len())..];

    let head = if start > 0 {
        format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
            slice.len(),
            start,
            BODY.len() - 1,
            BODY.len()
        )
    } else {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
            slice.len()
        )
    };
    let _ = stream.write_all(head.as_bytes());
    match cut {
        // Write a prefix, then drop the connection: the client sees fewer
        // bytes than Content-Length promised, which is what a real drop looks
        // like.
        Some(n) => {
            let _ = stream.write_all(&slice[..n.min(slice.len())]);
            let _ = stream.flush();
        }
        None => {
            let _ = stream.write_all(slice);
            let _ = stream.flush();
        }
    }
}

fn with_endpoint<T>(addr: &str, f: impl FnOnce() -> T) -> T {
    use std::sync::Mutex;
    static LOCK: Mutex<()> = Mutex::new(());
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            // SAFETY: the LOCK guard outlives this.
            unsafe { std::env::remove_var("HF_ENDPOINT") };
        }
    }
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: serialized by LOCK.
    unsafe { std::env::set_var("HF_ENDPOINT", addr) };
    let _clear = Clear;
    f()
}

/// The core property: an interrupted download continues where it stopped.
#[test]
fn an_interrupted_download_resumes_instead_of_restarting() {
    let cache = tempfile::TempDir::new().unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let (addr, log) = serve(Some(20), Arc::clone(&requests));
    let expect = FileIntegrity {
        size: Some(BODY.len() as u64),
        sha256: Some(body_sha256()),
    };

    let (first, second) = with_endpoint(&addr, || {
        let client = HfClient::with_cache_dir(cache.path().to_path_buf());
        let first = client.download_file_verified("org/m", "shard.bin", &expect, false);
        let second = client.download_file_verified("org/m", "shard.bin", &expect, false);
        (first, second)
    });

    assert!(first.is_err(), "a truncated body must not be accepted");
    let path = second.expect("the retry must complete the download");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        BODY,
        "the resumed file must be the whole object, not a doubled prefix"
    );

    // The point of the exercise: the second request asked for the REMAINDER.
    let ranges = log.lock().unwrap().clone();
    assert_eq!(
        ranges,
        vec!["<none>".to_string(), "bytes=20-".to_string()],
        "the retry must resume from byte 20, not restart"
    );
}

/// Bytes that pass the length check but are the wrong content must be
/// rejected -- and must NOT be left on disk to be resumed onto, or the
/// download would never recover.
#[test]
fn a_checksum_mismatch_is_rejected_and_the_partial_discarded() {
    let cache = tempfile::TempDir::new().unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let (addr, _log) = serve(None, requests);
    let wrong = FileIntegrity {
        size: Some(BODY.len() as u64),
        sha256: Some("0".repeat(64)),
    };

    let err = with_endpoint(&addr, || {
        HfClient::with_cache_dir(cache.path().to_path_buf()).download_file_verified(
            "org/m",
            "shard.bin",
            &wrong,
            false,
        )
    })
    .expect_err("content that does not match the published sha256 must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("sha256") && msg.contains("shard.bin"),
        "the error must name the file and the check: {msg}"
    );

    let tmp = cache.path().join("org--m").join("shard.bin.tmp");
    assert!(
        !tmp.exists(),
        "known-bad bytes were kept for resumption; the next attempt would \
         append onto them and fail forever"
    );
    assert!(
        !cache.path().join("org--m").join("shard.bin").exists(),
        "unverified bytes must never be promoted into the cache"
    );
}

/// A repository that publishes no checksum still downloads. Verification
/// that cannot be performed is skipped, not treated as failure -- otherwise
/// every non-LFS file would be unfetchable.
#[test]
fn a_file_with_no_published_checksum_still_downloads() {
    let cache = tempfile::TempDir::new().unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let (addr, _log) = serve(None, requests);

    let path = with_endpoint(&addr, || {
        HfClient::with_cache_dir(cache.path().to_path_buf()).download_file_verified(
            "org/m",
            "shard.bin",
            &FileIntegrity::default(),
            false,
        )
    })
    .expect("a file without an oid must still be fetchable");
    assert_eq!(std::fs::read(path).unwrap(), BODY);
}

/// The `sha256:` prefix the API sometimes uses must not be compared
/// literally against a bare digest.
#[test]
fn a_prefixed_oid_is_normalised() {
    let info: llama_rs::huggingface::HfFileInfo = serde_json::from_value(serde_json::json!({
        "path": "model.safetensors",
        "type": "file",
        "lfs": {"size": 12, "oid": "SHA256:ABCDEF0123"}
    }))
    .unwrap();
    let got = info.integrity();
    assert_eq!(got.sha256.as_deref(), Some("abcdef0123"));
    assert_eq!(got.size, Some(12));
}

/// The bundle download is the primary user-facing fetch (`llama-rs download`),
/// and it must verify too.
///
/// It was not: it called `list_files`, discarded everything but the path, then
/// went through `download_file`, which hard-codes an empty `FileIntegrity`.
/// So the one path a user actually invokes pulled hundreds of gigabytes with
/// no content check while the converter's own fetch was verified -- and the
/// changelog claimed otherwise.
#[test]
fn the_bundle_download_verifies_against_the_published_digest() {
    let cache = tempfile::TempDir::new().unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let (addr, _log) = serve_repo(/* honest_digest */ false, requests);

    let err = with_endpoint(&addr, || {
        HfClient::with_cache_dir(cache.path().to_path_buf())
            .download_safetensors_bundle("org/m", false)
    })
    .expect_err("a bundle whose listing publishes a digest the bytes do not match must be refused");
    assert!(
        err.to_string().contains("sha256"),
        "the failure must name the content check, got: {err}"
    );

    // And the honest case still works, so the check is not simply refusing
    // everything.
    let cache2 = tempfile::TempDir::new().unwrap();
    let (addr2, _l2) = serve_repo(true, Arc::new(AtomicUsize::new(0)));
    with_endpoint(&addr2, || {
        HfClient::with_cache_dir(cache2.path().to_path_buf())
            .download_safetensors_bundle("org/m", false)
    })
    .expect("a bundle whose digests match must download");
}

/// Serve a two-file repo plus a tree listing. When `honest` is false the
/// listing publishes a digest that does not match the bytes served.
fn serve_repo(
    honest: bool,
    requests: Arc<AtomicUsize>,
) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);

    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            requests.fetch_add(1, Ordering::SeqCst);
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            if reader.read_line(&mut first).unwrap_or(0) == 0 {
                continue;
            }
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if line == "\r\n" || line == "\n" {
                    break;
                }
            }
            let path = first.split_whitespace().nth(1).unwrap_or("/").to_string();
            log_thread.lock().unwrap().push(path.clone());

            let body: Vec<u8> = if path.contains("/tree/main") {
                let oid = if honest {
                    body_sha256()
                } else {
                    "1".repeat(64)
                };
                serde_json::to_vec(&serde_json::json!([
                    {"type":"file","path":"model.safetensors","size":BODY.len(),
                     "lfs":{"size":BODY.len(),"oid":oid}},
                    {"type":"file","path":"config.json","size":BODY.len(),
                     "lfs":{"size":BODY.len(),"oid":if honest { body_sha256() } else { "1".repeat(64) }}}
                ]))
                .unwrap()
            } else {
                BODY.to_vec()
            };
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
            let _ = stream.flush();
        }
    });

    (format!("http://{addr}"), log)
}
