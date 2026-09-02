//! CAI-49: `convert_from_hub` against a stub Hub.
//!
//! Everything below `convert_from_hub` -- the streaming loop, the partition,
//! the index rewriting -- is covered against a local directory in
//! `convert_e2e`. What is NOT covered there is the layer that turns a repo id
//! into shards: `discover_shards`, `HubShards::read_header` (which must use a
//! byte range and NOT make the shard resident), `ensure_local`, and
//! `release`. Those only exist because of HTTP, so they need a server.
//!
//! A hand-rolled `TcpListener` for the same reason as `hf_range_requests`: a
//! mock speaking the client's own abstraction would assume away the byte-range
//! behaviour that is the whole point of the design.

#![cfg(feature = "huggingface")]

mod common;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use common::StEntry;

const HIDDEN: usize = 32;
const VOCAB: usize = 64;

/// A stub Hub holding one repo in memory.
struct Repo {
    files: HashMap<String, Vec<u8>>,
    /// Total bytes served, so a test can prove a header read did not pull the
    /// whole shard.
    served: Arc<AtomicUsize>,
}

fn bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
        .collect()
}

fn ramp(n: usize, off: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32) * 0.001 + off).collect()
}

/// Two BF16 shards plus config and index, built in a temp dir and slurped
/// into memory. Reuses the same SafeTensors writer the local tests use, so
/// the bytes on the wire are the bytes the converter reads locally.
fn build_repo() -> (Repo, tempfile::TempDir) {
    let dir = tempfile::TempDir::new().unwrap();
    let shard_a = "model-00001-of-00002.safetensors";
    let shard_b = "model-00002-of-00002.safetensors";

    let a: Vec<StEntry> = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![VOCAB, HIDDEN],
            "BF16",
            bf16(&ramp(VOCAB * HIDDEN, 0.0)),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![HIDDEN, HIDDEN],
            "BF16",
            bf16(&ramp(HIDDEN * HIDDEN, 1.0)),
        ),
    ];
    let b: Vec<StEntry> = vec![
        (
            "model.layers.0.self_attn.o_proj.weight".to_string(),
            vec![HIDDEN, HIDDEN],
            "BF16",
            bf16(&ramp(HIDDEN * HIDDEN, 2.0)),
        ),
        (
            "model.norm.weight".to_string(),
            vec![HIDDEN],
            "BF16",
            bf16(&ramp(HIDDEN, 3.0)),
        ),
    ];
    common::write_mixed_safetensors(&dir.path().join(shard_a), &a);
    common::write_mixed_safetensors(&dir.path().join(shard_b), &b);

    let mut weight_map = serde_json::Map::new();
    for (n, ..) in a.iter().chain(b.iter()) {
        let shard = if a.iter().any(|(an, ..)| an == n) {
            shard_a
        } else {
            shard_b
        };
        weight_map.insert(n.clone(), serde_json::Value::String(shard.to_string()));
    }

    // A file that looks like a shard but is not part of the checkpoint. Real
    // repos carry these -- adapters, alternate-precision variants -- and
    // feeding one into the plan mixes two checkpoints' tensors.
    // A REAL tensor name, so it would convert cleanly if discovery picked it
    // up. A name the mapper rejects would be dropped as unmapped anyway, and
    // the test would pass whether or not discovery respected the index.
    let adapter: Vec<StEntry> = vec![(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        vec![HIDDEN, HIDDEN],
        "BF16",
        bf16(&ramp(HIDDEN * HIDDEN, 9.0)),
    )];
    common::write_mixed_safetensors(&dir.path().join("adapter.safetensors"), &adapter);

    let mut files = HashMap::new();
    files.insert(
        "adapter.safetensors".to_string(),
        std::fs::read(dir.path().join("adapter.safetensors")).unwrap(),
    );
    for name in [shard_a, shard_b] {
        files.insert(
            name.to_string(),
            std::fs::read(dir.path().join(name)).unwrap(),
        );
    }
    files.insert(
        "model.safetensors.index.json".to_string(),
        serde_json::json!({ "weight_map": weight_map })
            .to_string()
            .into_bytes(),
    );
    files.insert(
        "config.json".to_string(),
        serde_json::json!({
            "model_type": "llama",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": HIDDEN * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "torch_dtype": "bfloat16"
        })
        .to_string()
        .into_bytes(),
    );

    (
        Repo {
            files,
            served: Arc::new(AtomicUsize::new(0)),
        },
        dir,
    )
}

/// Serve the repo until the listener is dropped. Honours `Range` properly --
/// a server that ignored it would make the residency assertion pass for the
/// wrong reason, so this half has to be correct.
fn serve(repo: Repo) -> (String, Arc<AtomicUsize>, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().unwrap();
    let served = Arc::clone(&repo.served);
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let log_for_thread = Arc::clone(&log);

    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            handle(stream, &repo, &log_for_thread);
        }
    });

    (format!("http://{addr}"), served, log)
}

fn handle(mut stream: TcpStream, repo: &Repo, log: &Arc<Mutex<Vec<String>>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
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

    let path = request_line.split_whitespace().nth(1).unwrap_or("/");
    log.lock().unwrap().push(format!(
        "{path}{}",
        range
            .as_deref()
            .map(|r| format!(" [{r}]"))
            .unwrap_or_default()
    ));

    // `/api/models/<repo>/tree/main` -- the listing fallback. Answering it
    // keeps the test honest: if `discover_shards` stopped preferring the
    // index, this would still work, so the preference is asserted separately
    // via the request log rather than by making this 404.
    if path.contains("/tree/main") {
        let entries: Vec<serde_json::Value> = repo
            .files
            .keys()
            .map(|n| {
                let bytes = &repo.files[n];
                use sha2::Digest;
                let mut h = sha2::Sha256::new();
                h.update(bytes);
                let oid: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
                // Real sizes and real digests: a stub that reported zeroes
                // would exercise the "no metadata" path rather than the
                // verification the converter now relies on.
                serde_json::json!({
                    "type": "file",
                    "path": n,
                    "size": bytes.len(),
                    "lfs": {"size": bytes.len(), "oid": oid},
                })
            })
            .collect();
        let body = serde_json::to_vec(&entries).unwrap();
        write_response(&mut stream, 200, "OK", &body, None);
        return;
    }

    // `/<repo>/resolve/main/<file>`
    let Some(file) = path.rsplit("/resolve/main/").next() else {
        write_response(&mut stream, 404, "Not Found", b"", None);
        return;
    };
    let file = file.split('?').next().unwrap_or(file);
    let Some(body) = repo.files.get(file) else {
        write_response(&mut stream, 404, "Not Found", b"", None);
        return;
    };

    match range
        .as_deref()
        .and_then(|r| r.strip_prefix("bytes="))
        .and_then(|r| r.split_once('-'))
        // An open end (`bytes=N-`) is what the resume path sends; a parser
        // requiring both endpoints answers it with a 200 and the whole body,
        // which is precisely the case a resume test must not silently get.
        .and_then(|(a, b)| {
            let start = a.parse::<usize>().ok()?;
            let end = if b.is_empty() {
                usize::MAX
            } else {
                b.parse::<usize>().ok()?
            };
            Some((start, end))
        }) {
        Some((start, end)) if start < body.len() => {
            let end = end.min(body.len() - 1);
            let slice = &body[start..=end];
            repo.served.fetch_add(slice.len(), Ordering::SeqCst);
            let cr = format!("bytes {start}-{end}/{}", body.len());
            write_response(&mut stream, 206, "Partial Content", slice, Some(&cr));
        }
        _ => {
            repo.served.fetch_add(body.len(), Ordering::SeqCst);
            write_response(&mut stream, 200, "OK", body, None);
        }
    }
}

fn write_response(stream: &mut TcpStream, code: u16, reason: &str, body: &[u8], cr: Option<&str>) {
    let mut head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\n",
        body.len()
    );
    if let Some(cr) = cr {
        head.push_str(&format!("Content-Range: {cr}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

/// Point `HF_ENDPOINT` at `addr` for the duration of `f`, clearing it even on
/// panic so a failure here does not cascade into every later test.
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

#[test]
fn converting_a_hub_repo_streams_and_produces_the_right_values() {
    let (repo, _fixture) = build_repo();
    let shard_bytes = repo.files["model-00001-of-00002.safetensors"].len()
        + repo.files["model-00002-of-00002.safetensors"].len();
    let (addr, served, log) = serve(repo);

    let out_dir = tempfile::TempDir::new().unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("hub.gguf");

    let summary = with_endpoint(&addr, || {
        llama_rs::convert::hub::convert_from_hub(
            "stub/model",
            &out,
            scratch.path(),
            &llama_rs::convert::run::ConvertOptions::default(),
            false,
        )
    })
    .expect("the stub repo must convert");

    assert_eq!(summary.tensors, 4);
    assert_eq!(
        summary.shards_written, 2,
        "one output shard per input shard"
    );

    // The values must survive the whole HTTP path, not just the file open.
    let gguf = llama_rs::gguf::GgufFile::open(out_dir.path()).expect("output must open");
    let got: Vec<f32> = gguf
        .tensor_data("output_norm.weight")
        .expect("output_norm.weight missing")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let expected: Vec<f32> = (0..HIDDEN)
        .map(|i| half::bf16::from_f32(i as f32 * 0.001 + 3.0).to_f32())
        .collect();
    assert_eq!(got, expected, "the second shard's values did not survive");

    // The index decided the shard list. The repo also contains
    // `adapter.safetensors`, which a listing-based discovery would have
    // swept in; asserting on the OUTPUT rather than on which endpoints were
    // called keeps this honest now that the listing is fetched anyway (for
    // checksums), so its mere presence proves nothing.
    let requests = log.lock().unwrap().clone();
    assert!(
        requests.iter().any(|r| r.contains("index.json")),
        "the index was never fetched: {requests:?}"
    );
    assert!(
        gguf.data.get_tensor("blk.0.ffn_gate.weight").is_none(),
        "a .safetensors file absent from the index was converted anyway"
    );
    assert!(
        !requests
            .iter()
            .any(|r| r.contains("adapter.safetensors") && !r.contains("[bytes=")),
        "a file outside the checkpoint was downloaded: {requests:?}"
    );

    // Planning must finish reading EVERY shard's header before any shard is
    // downloaded in full. Byte counts alone cannot see this -- the client
    // caches, so a header read that downloaded its shard would be paid for
    // once either way -- but the request ORDER shows it: a full GET appearing
    // between two ranged header reads means planning pulled the checkpoint,
    // which is the bound this whole design exists to avoid.
    let shard_requests: Vec<&String> = requests
        .iter()
        .filter(|r| r.contains("-of-00002.safetensors"))
        .collect();
    let last_ranged = shard_requests
        .iter()
        .rposition(|r| r.contains("[bytes="))
        .expect("no ranged header read at all");
    let first_full = shard_requests
        .iter()
        .position(|r| !r.contains("[bytes="))
        .expect("no shard was ever downloaded in full");
    assert!(
        first_full > last_ranged,
        "a shard was downloaded in full before planning finished reading \
         headers: {shard_requests:?}"
    );
    assert_eq!(
        shard_requests
            .iter()
            .filter(|r| r.contains("[bytes="))
            .count(),
        4,
        "expected two ranged reads per shard (length prefix, then header): \
         {shard_requests:?}"
    );

    // Total bytes served must be close to the checkpoint size plus small
    // metadata -- not a multiple of it. A loop that re-downloaded a shard per
    // output shard, or that fetched whole shards to read headers, blows this.
    let total = served.load(Ordering::SeqCst);
    assert!(
        total < shard_bytes * 2,
        "served {total} bytes for a {shard_bytes}-byte checkpoint; shards are \
         being fetched more than once"
    );
}

/// A repo with no index falls back to listing, and a repo with neither is an
/// error rather than an empty conversion.
#[test]
fn shard_discovery_falls_back_to_listing_and_refuses_an_empty_repo() {
    let (mut repo, _fixture) = build_repo();
    repo.files.remove("model.safetensors.index.json");
    let (addr, _served, log) = serve(repo);

    let out_dir = tempfile::TempDir::new().unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let summary = with_endpoint(&addr, || {
        llama_rs::convert::hub::convert_from_hub(
            "stub/model",
            &out_dir.path().join("hub.gguf"),
            scratch.path(),
            &llama_rs::convert::run::ConvertOptions::default(),
            false,
        )
    })
    .expect("a repo without an index must still convert");
    // Five, not four: with no index to narrow it, the listing fallback takes
    // every .safetensors in the repo -- including the adapter. That is the
    // fallback working as specified, and exactly why the index is preferred
    // when there is one.
    assert_eq!(summary.tensors, 5);
    assert!(
        log.lock().unwrap().iter().any(|r| r.contains("/tree/main")),
        "the listing fallback was never used"
    );

    // Now a repo with metadata but no shards at all.
    let (mut empty, _fixture2) = build_repo();
    empty.files.remove("model.safetensors.index.json");
    empty.files.remove("model-00001-of-00002.safetensors");
    empty.files.remove("model-00002-of-00002.safetensors");
    empty.files.remove("adapter.safetensors");
    let (addr2, _s2, _l2) = serve(empty);
    let scratch2 = tempfile::TempDir::new().unwrap();
    // Its own output directory: the manifest records which repo it belongs
    // to, and reusing the previous one is refused before discovery even runs.
    let out_dir2 = tempfile::TempDir::new().unwrap();
    let err = with_endpoint(&addr2, || {
        llama_rs::convert::hub::convert_from_hub(
            "stub/empty",
            &out_dir2.path().join("empty.gguf"),
            scratch2.path(),
            &llama_rs::convert::run::ConvertOptions::default(),
            false,
        )
    })
    .expect_err("a repo with no shards must be an error");
    assert!(
        err.to_string().contains("no .safetensors"),
        "unhelpful error: {err}"
    );
}
