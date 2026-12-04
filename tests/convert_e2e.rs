//! CAI-47: end-to-end offline conversion.
//!
//! `convert_directory` deliberately takes a local path rather than only a
//! repo id, so the whole pipeline -- planning, metadata emission, FP8
//! dequantization, requantization, split writing -- can be exercised against
//! a fixture instead of a 756 GB download. These are those exercises.

mod common;

use llama_rs::convert::run::{ConvertOptions, convert_directory};
use llama_rs::gguf::GgufFile;

/// The whole point, end to end: an FP8 SafeTensors checkpoint in, a GGUF
/// out, and that GGUF loads.
///
/// This is the only test that exercises the pieces together -- planning,
/// metadata emission, FP8 dequantization, requantization, and the writer
/// -- and it is the reason `convert_directory` takes a local path rather
/// than only a repo id. Nothing here needs a network or a 756 GB
/// checkout.
#[test]
fn an_fp8_checkpoint_converts_to_a_loadable_gguf() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("converted.gguf");

    let summary = convert_directory(&path, &out, &ConvertOptions::default())
        .expect("conversion must succeed");

    assert!(summary.tensors > 0, "converted no tensors");
    assert_eq!(summary.shards_written, 1);
    assert!(out.exists(), "no output file");

    // The real assertion: the reader accepts it. A GGUF with correct
    // weights but absent or wrong metadata is unloadable, which is the
    // failure this whole slice exists to prevent.
    let gguf = GgufFile::open(&out).expect("the converted GGUF must open");
    assert!(
        gguf.data.get_string("general.architecture").is_some(),
        "output carries no architecture"
    );
    assert_eq!(gguf.data.tensors.len(), summary.tensors);
}

/// The converted weights must be the SOURCE weights.
///
/// Every other test here is structural -- the file opens, the counts match.
/// A converter that wrote all zeros, transposed a matrix, or put the right
/// tensors under the wrong names would pass all of them. This one recomputes
/// what expert 0's `down` projection should dequantize to, straight from the
/// fixture's own seeding rule, and compares it to what actually landed in the
/// GGUF.
///
/// The fused expert tensor is 3-D, so the planner routes it to F32 and the
/// comparison is exact rather than tolerance-bounded.
#[test]
fn converted_weights_match_the_source_values() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("converted.gguf");

    convert_directory(&path, &out, &ConvertOptions::default()).unwrap();
    let gguf = GgufFile::open(&out).unwrap();

    let name = "blk.0.ffn_down_exps.weight";
    let info = gguf
        .data
        .get_tensor(name)
        .unwrap_or_else(|| panic!("{name} missing from the converted file"));
    assert_eq!(
        info.dtype,
        llama_rs::gguf::GgmlType::F32,
        "a 3-D fused expert tensor should take the F32 path"
    );

    let bytes = gguf.tensor_data(name).expect("no data for {name}");
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();

    // Expert 0's slice of the fused tensor, recomputed from the fixture's
    // own parameters rather than copied from it.
    let (rows, cols, seed) = common::st_fp8_expert_params(0, 0, "down");
    let (_, _, _, expected) = common::st_fp8_block_scaled(rows, cols, common::ST_FP8_BLOCK, seed);
    let per_expert = rows * cols;
    assert!(
        got.len() >= per_expert,
        "converted tensor is shorter than one expert: {} < {per_expert}",
        got.len()
    );

    assert_eq!(
        &got[..per_expert],
        expected.as_slice(),
        "expert 0's weights are not what the source encodes -- the converter \
         wrote the wrong values, the wrong tensor, or a transposed one"
    );

    // ...and the experts must be distinguishable, so the assertion above
    // could actually have failed.
    let (_, _, seed1) = common::st_fp8_expert_params(0, 1, "down");
    let (_, _, _, expected1) = common::st_fp8_block_scaled(rows, cols, common::ST_FP8_BLOCK, seed1);
    assert_ne!(
        expected, expected1,
        "fixture experts are identical, so the comparison proves nothing"
    );
}

/// A bf16 export is a matching-precision file: the 3-D routed-expert
/// tensors (the bulk of a MoE checkpoint) must be written BF16 rather than
/// falling back to F32, while 1-D norms stay F32.
#[test]
fn a_bf16_export_keeps_3d_experts_bf16() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/qwen4exp/hf_reference");
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("bf16.gguf");
    convert_directory(
        &src,
        &out,
        &ConvertOptions {
            target: llama_rs::gguf::GgmlType::BF16,
            max_shard_bytes: None,
            resume: false,
            threads: None,
        },
    )
    .unwrap();

    let gguf = GgufFile::open(&out).unwrap();
    let dtype = |n: &str| gguf.data.get_tensor(n).unwrap().dtype;
    assert_eq!(
        dtype("blk.2.ffn_down_exps.weight"),
        llama_rs::gguf::GgmlType::BF16,
        "3-D routed experts must carry bf16, not fall back to F32"
    );
    assert_eq!(
        dtype("blk.2.hc_attn_norm.weight"),
        llama_rs::gguf::GgmlType::F32,
        "1-D norms stay F32"
    );
}

/// Re-running over a finished output must skip the work, not redo it or
/// corrupt it.
#[test]
fn a_second_run_resumes_instead_of_redoing_the_work() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("converted.gguf");
    let src_dir = path.as_path();

    let first = convert_directory(src_dir, &out, &ConvertOptions::default()).unwrap();
    assert_eq!(first.shards_written, 1);
    assert_eq!(first.shards_skipped, 0);

    let second = convert_directory(src_dir, &out, &ConvertOptions::default()).unwrap();
    assert_eq!(second.shards_written, 0, "resume rewrote a finished shard");
    assert_eq!(second.shards_skipped, 1);
}

/// Changing the SHARD CAP between runs must be refused, not silently mixed.
/// The shards on disk hold the old partition; continuing would interleave
/// them with a different one and produce a file whose `split.tensors.count`
/// disagrees with its contents.
///
/// The cap is used rather than the quantization because on this fixture the
/// two quantizations resolve to the SAME plan -- the fused expert tensors are
/// 3-D so they take the F32 path, and the rest fall back identically -- which
/// makes resuming correct rather than dangerous there. The fingerprint's
/// sensitivity to the target type is pinned separately by a unit test in
/// `convert::manifest`.
#[test]
fn resuming_with_a_different_partition_is_refused() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("converted.gguf");
    let src_dir = path.as_path();

    convert_directory(src_dir, &out, &ConvertOptions::default()).unwrap();

    let err = convert_directory(
        src_dir,
        &out,
        &ConvertOptions {
            max_shard_bytes: Some(4096),
            ..Default::default()
        },
    )
    .expect_err("a different partition must not resume");
    assert!(
        err.to_string().contains("plan changed"),
        "error must name the reason: {err}"
    );
}

/// A shard cap must actually split, and every shard must be readable as
/// part of the set.
#[test]
fn a_shard_cap_produces_a_readable_split_gguf() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("split.gguf");

    let summary = convert_directory(
        &path,
        &out,
        &ConvertOptions {
            max_shard_bytes: Some(4096),
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        summary.shards_written > 1,
        "cap of 4 KiB should have split this checkpoint, got {} shard(s)",
        summary.shards_written
    );

    // Opening the directory resolves the whole split set, which
    // validates split.no / split.count / split.tensors.count.
    let gguf = GgufFile::open(out_dir.path()).expect("the split set must open");
    assert_eq!(gguf.data.tensors.len(), summary.tensors);
}

/// The CLI path, not just the library one.
///
/// `run_convert` does its own quantization-name parsing, size parsing and
/// local-dir-vs-repo-id dispatch, none of which `convert_directory` sees. A
/// subcommand that compiles and prints help is not a subcommand that works.
// The `llama-rs` binary is `required-features = ["cli"]`, so without it
// `CARGO_BIN_EXE_llama-rs` points at a file that was never built.
#[cfg(feature = "cli")]
#[test]
fn the_convert_subcommand_produces_a_loadable_gguf() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("cli.gguf");

    let exe = env!("CARGO_BIN_EXE_llama-rs");
    let status = std::process::Command::new(exe)
        .arg("convert")
        .arg(path.as_os_str())
        .arg("--output")
        .arg(out.as_os_str())
        .arg("--quantize")
        .arg("q8_0")
        .output()
        .expect("failed to run llama-rs convert");

    assert!(
        status.status.success(),
        "convert exited {:?}\nstdout: {}\nstderr: {}",
        status.status.code(),
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );
    assert!(out.exists(), "no output file was written");
    GgufFile::open(&out).expect("the CLI's output must open");
}

/// An unknown quantization must be refused by name, not silently defaulted.
// The `llama-rs` binary is `required-features = ["cli"]`, so without it
// `CARGO_BIN_EXE_llama-rs` points at a file that was never built.
#[cfg(feature = "cli")]
#[test]
fn the_convert_subcommand_rejects_an_unknown_quantization() {
    let (src, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = src;
    let out_dir = tempfile::TempDir::new().unwrap();

    let exe = env!("CARGO_BIN_EXE_llama-rs");
    let out = std::process::Command::new(exe)
        .arg("convert")
        .arg(path.as_os_str())
        .arg("--output")
        .arg(out_dir.path().join("x.gguf").as_os_str())
        .arg("--quantize")
        .arg("q3_k_xxl")
        .output()
        .expect("failed to run llama-rs convert");

    assert!(!out.status.success(), "an unknown quantization must fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("q3_k_xxl") && stderr.contains("expected one of"),
        "error must name the bad value and the valid ones: {stderr}"
    );
}

/// Build a two-shard BF16 checkpoint with a real `index.json`.
///
/// The existing fixtures write a single `model.safetensors` with no index, so
/// nothing exercised the multi-shard path -- which is the only path where
/// streaming means anything.
#[cfg(feature = "huggingface")]
fn write_two_shard_checkpoint(dir: &std::path::Path) -> Vec<String> {
    use common::StEntry;

    const HIDDEN: usize = 32;
    const VOCAB: usize = 64;

    let bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect()
    };
    let ramp =
        |n: usize, off: f32| -> Vec<f32> { (0..n).map(|i| (i as f32) * 0.001 + off).collect() };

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

    common::write_mixed_safetensors(&dir.join(shard_a), &a);
    common::write_mixed_safetensors(&dir.join(shard_b), &b);

    let mut weight_map = serde_json::Map::new();
    for (n, ..) in &a {
        weight_map.insert(n.clone(), serde_json::Value::String(shard_a.to_string()));
    }
    for (n, ..) in &b {
        weight_map.insert(n.clone(), serde_json::Value::String(shard_b.to_string()));
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "model_type": "llama",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": HIDDEN * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6
        })
        .to_string(),
    )
    .unwrap();

    vec![shard_a.to_string(), shard_b.to_string()]
}

/// Streaming conversion: one input shard resident at a time.
///
/// The output partition follows the input's, so output shard *i* is written
/// from input shard *i* alone. This is the property the converter exists for
/// -- a 756 GB checkpoint on a machine with room for 5 GB of it.
#[cfg(feature = "huggingface")] // ShardSource lives in convert::hub
#[test]
fn streaming_conversion_produces_a_complete_split_gguf() {
    let src = tempfile::TempDir::new().unwrap();
    let shards = write_two_shard_checkpoint(src.path());
    // Captured before conversion so the restoration assertion compares against
    // the real original, not against whatever the loop happened to leave behind.
    let original_index: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(src.path().join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("streamed.gguf");

    let source = llama_rs::convert::hub::LocalShards {
        dir: src.path().to_path_buf(),
        shards: shards.clone(),
    };
    let summary = llama_rs::convert::hub::convert_streaming(
        &source,
        &out,
        &ConvertOptions::default(),
        "test/two-shard",
    )
    .expect("streaming conversion must succeed");

    assert_eq!(
        summary.shards_written, 2,
        "output shards must follow the two input shards"
    );
    assert_eq!(summary.tensors, 4, "all four tensors must be converted");

    // The whole split set must open and expose every tensor.
    let gguf = GgufFile::open(out_dir.path()).expect("the split output must open");
    assert_eq!(gguf.data.tensors.len(), 4);
    for name in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_output.weight",
        "output_norm.weight",
    ] {
        assert!(
            gguf.data.get_tensor(name).is_some(),
            "{name} missing from the streamed output"
        );
    }

    // Every assertion above is structural: a streaming loop that wrote zeros,
    // or that wrote shard A's tensor under shard B's name, passes all of them.
    // `model.norm.weight` comes from the SECOND shard and is 1-D, so the
    // planner routes it to F32 and the comparison against the fixture's own
    // seeding rule is exact.
    let info = gguf
        .data
        .get_tensor("output_norm.weight")
        .expect("output_norm.weight missing");
    assert_eq!(
        info.dtype,
        llama_rs::gguf::GgmlType::F32,
        "a 1-D norm should take the F32 path"
    );
    let got: Vec<f32> = gguf
        .tensor_data("output_norm.weight")
        .expect("no data for output_norm.weight")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    // The fixture seeds this tensor as `i * 0.001 + 3.0`, stored as BF16.
    // Recomputed here rather than copied, so a change to the fixture's rule
    // that the converter does not follow shows up as a failure.
    let expected: Vec<f32> = (0..32)
        .map(|i| half::bf16::from_f32(i as f32 * 0.001 + 3.0).to_f32())
        .collect();
    assert_eq!(got, expected, "the second shard's values did not survive");

    // The source index must be left exactly as it was found -- not merely the
    // same number of entries, which a loop that restored a same-sized but
    // wrong map would also satisfy.
    let restored: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(src.path().join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        restored, original_index,
        "the loop must restore the full index it narrowed, byte for byte"
    );
    assert!(
        summary.index_restored,
        "the summary must report the restoration that in fact happened"
    );
}

/// Resume must work per input shard, not restart the download.
#[cfg(feature = "huggingface")] // ShardSource lives in convert::hub
#[test]
fn streaming_conversion_resumes_per_shard() {
    let src = tempfile::TempDir::new().unwrap();
    let shards = write_two_shard_checkpoint(src.path());
    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("streamed.gguf");
    let source = llama_rs::convert::hub::LocalShards {
        dir: src.path().to_path_buf(),
        shards,
    };

    let first = llama_rs::convert::hub::convert_streaming(
        &source,
        &out,
        &ConvertOptions::default(),
        "test/two-shard",
    )
    .unwrap();
    assert_eq!(first.shards_written, 2);

    let second = llama_rs::convert::hub::convert_streaming(
        &source,
        &out,
        &ConvertOptions::default(),
        "test/two-shard",
    )
    .unwrap();
    assert_eq!(second.shards_written, 0, "resume rewrote finished shards");
    assert_eq!(second.shards_skipped, 2);
}

/// The disk bound itself, asserted rather than described.
///
/// Every other streaming test checks the OUTPUT is right, which a
/// fetch-everything implementation would also satisfy. This one observes
/// residency: a source that physically moves shards in and out of the work
/// directory and records the high-water mark. If the loop ever needs two at
/// once, the count exceeds one and the test fails -- which is exactly what
/// the previous fetch-then-convert version did.
#[cfg(feature = "huggingface")] // ShardSource lives in convert::hub
#[test]
fn streaming_holds_at_most_one_input_shard() {
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};

    let src = tempfile::TempDir::new().unwrap();
    let shards = write_two_shard_checkpoint(src.path());

    // Move the shard files aside; the source restores them one at a time.
    let vault = tempfile::TempDir::new().unwrap();
    for s in &shards {
        std::fs::rename(src.path().join(s), vault.path().join(s)).unwrap();
    }

    struct Observing {
        dir: PathBuf,
        vault: PathBuf,
        shards: Vec<String>,
        peak: RefCell<usize>,
    }
    impl Observing {
        fn resident(&self) -> usize {
            self.shards
                .iter()
                .filter(|s| self.dir.join(s).exists())
                .count()
        }
        /// Record the current residency.
        ///
        /// Called from every trait method, not just `ensure_local`: sampling
        /// only where shards arrive would miss a shard that stays resident
        /// because `release` was never called for it, which is exactly the
        /// regression this test is here to catch.
        fn sample(&self) {
            let now = self.resident();
            let mut peak = self.peak.borrow_mut();
            if now > *peak {
                *peak = now;
            }
        }
    }
    impl llama_rs::convert::hub::ShardSource for Observing {
        fn shards(&self) -> &[String] {
            &self.shards
        }
        fn work_dir(&self) -> &Path {
            &self.dir
        }
        fn ensure_local(&self, shard: &str) -> Result<(), llama_rs::gguf::GgufError> {
            let dst = self.dir.join(shard);
            if !dst.exists() {
                std::fs::copy(self.vault.join(shard), &dst).unwrap();
            }
            self.sample();
            Ok(())
        }
        fn read_header(&self, shard: &str) -> Result<Vec<u8>, llama_rs::gguf::GgufError> {
            // From the vault: reading a header must not make a shard
            // resident, which is the property under test.
            let out = llama_rs::convert::hub::read_header_from_file(&self.vault.join(shard));
            self.sample();
            out
        }
        fn release(&self, shard: &str) {
            let _ = std::fs::remove_file(self.dir.join(shard));
            self.sample();
        }
    }

    let source = Observing {
        dir: src.path().to_path_buf(),
        vault: vault.path().to_path_buf(),
        shards: shards.clone(),
        peak: RefCell::new(0),
    };

    let summary = llama_rs::convert::hub::convert_streaming(
        &source,
        &out_path_in(&src),
        &ConvertOptions::default(),
        "test/observed",
    )
    .expect("streaming conversion must succeed while shards come and go");

    assert_eq!(summary.shards_written, 2);
    assert_eq!(
        source.resident(),
        0,
        "the loop finished with a shard still on disk; `release` was not called \
         for it, and on a real checkpoint that is tens of gigabytes not freed"
    );
    assert_eq!(
        *source.peak.borrow(),
        1,
        "at most one input shard may be resident; peak was {}",
        source.peak.borrow()
    );
}

/// Output beside the source, so the observing test does not need a third dir.
#[cfg(feature = "huggingface")]
fn out_path_in(dir: &tempfile::TempDir) -> std::path::PathBuf {
    dir.path().join("observed-out").join("model.gguf")
}

/// An input shard whose tensors are all unmappable must not desynchronise the
/// output numbering.
///
/// `plan_by_input_shard` closes the gap such a shard leaves, so output shard
/// numbers stop matching physical shard positions. A loop that iterates the
/// shard list with `enumerate()` and uses that index as the output shard
/// number then writes an empty file for the skipped shard AND drops the next
/// shard's tensors entirely -- silently, reporting success.
#[cfg(feature = "huggingface")]
#[test]
fn a_shard_of_unmappable_tensors_does_not_lose_the_next_shards_tensors() {
    use common::StEntry;

    const HIDDEN: usize = 32;
    const VOCAB: usize = 64;
    let bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect()
    };
    let ramp =
        |n: usize, off: f32| -> Vec<f32> { (0..n).map(|i| (i as f32) * 0.001 + off).collect() };

    let src = tempfile::TempDir::new().unwrap();
    let s0 = "model-00001-of-00003.safetensors";
    let s1 = "model-00002-of-00003.safetensors";
    let s2 = "model-00003-of-00003.safetensors";

    let a: Vec<StEntry> = vec![(
        "model.embed_tokens.weight".to_string(),
        vec![VOCAB, HIDDEN],
        "BF16",
        bf16(&ramp(VOCAB * HIDDEN, 0.0)),
    )];
    // Nothing here maps to a GGUF name: a rotary cache is a real thing HF
    // checkpoints ship and this crate does not convert.
    let b: Vec<StEntry> = vec![(
        "model.layers.0.self_attn.rotary_emb.inv_freq".to_string(),
        vec![HIDDEN],
        "BF16",
        bf16(&ramp(HIDDEN, 9.0)),
    )];
    let c: Vec<StEntry> = vec![(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        vec![HIDDEN, HIDDEN],
        "BF16",
        bf16(&ramp(HIDDEN * HIDDEN, 1.0)),
    )];

    common::write_mixed_safetensors(&src.path().join(s0), &a);
    common::write_mixed_safetensors(&src.path().join(s1), &b);
    common::write_mixed_safetensors(&src.path().join(s2), &c);

    let mut weight_map = serde_json::Map::new();
    for (entries, shard) in [(&a, s0), (&b, s1), (&c, s2)] {
        for (n, ..) in entries {
            weight_map.insert(n.clone(), serde_json::Value::String(shard.to_string()));
        }
    }
    std::fs::write(
        src.path().join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();
    std::fs::write(
        src.path().join("config.json"),
        serde_json::json!({
            "model_type": "llama", "vocab_size": VOCAB, "hidden_size": HIDDEN,
            "intermediate_size": HIDDEN * 2, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 4,
            "max_position_embeddings": 128, "rms_norm_eps": 1e-6
        })
        .to_string(),
    )
    .unwrap();

    let out_dir = tempfile::TempDir::new().unwrap();
    let out = out_dir.path().join("gapped.gguf");
    let source = llama_rs::convert::hub::LocalShards {
        dir: src.path().to_path_buf(),
        shards: vec![s0.to_string(), s1.to_string(), s2.to_string()],
    };
    let summary = llama_rs::convert::hub::convert_streaming(
        &source,
        &out,
        &ConvertOptions::default(),
        "test/gapped",
    )
    .expect("conversion must succeed");

    assert_eq!(
        summary.tensors, 2,
        "two mappable tensors across three input shards"
    );

    let gguf = GgufFile::open(out_dir.path()).expect("output must open");
    // The tensor from the shard AFTER the gap is the one that goes missing.
    assert!(
        gguf.data.get_tensor("blk.0.attn_q.weight").is_some(),
        "the shard after the unmappable one lost its tensors: {:?}",
        gguf.data
            .tensors
            .iter()
            .map(|t| &t.name)
            .collect::<Vec<_>>()
    );
    assert!(gguf.data.get_tensor("token_embd.weight").is_some());
    assert_eq!(gguf.data.tensors.len(), 2);
}

/// A conversion that fails partway must leave the source checkpoint's index
/// exactly as it found it.
///
/// The loop narrows `model.safetensors.index.json` in the work directory, and
/// for a local source that is the user's own checkpoint -- a directory this
/// tool only reads from. Restoring at the end of the happy path is not
/// enough: every step can fail with `?`, and any of them would leave the
/// index permanently describing one shard, silently, while the process
/// reports only the conversion error.
#[cfg(feature = "huggingface")]
#[test]
fn a_failed_conversion_still_restores_the_source_index() {
    use std::path::{Path, PathBuf};

    let src = tempfile::TempDir::new().unwrap();
    let shards = write_two_shard_checkpoint(src.path());
    let index_path = src.path().join("model.safetensors.index.json");
    let before = std::fs::read_to_string(&index_path).unwrap();

    /// Fails on the second shard, after the first has already narrowed the
    /// index -- the exact window where the old code abandoned it.
    struct FailsOnSecond {
        dir: PathBuf,
        shards: Vec<String>,
        /// Set once the on-disk index has actually been narrowed, so the
        /// restoration assertion below cannot pass vacuously against a file
        /// that was never touched.
        narrowed: std::rc::Rc<std::cell::Cell<bool>>,
    }
    impl llama_rs::convert::hub::ShardSource for FailsOnSecond {
        fn shards(&self) -> &[String] {
            &self.shards
        }
        fn work_dir(&self) -> &Path {
            &self.dir
        }
        fn ensure_local(&self, shard: &str) -> Result<(), llama_rs::gguf::GgufError> {
            // `-00002-of-`, not `contains("00002")`: every filename in a
            // two-shard set ends `-of-00002`, so the loose predicate failed
            // on the FIRST shard and the narrowing this test exists to
            // observe never happened.
            if shard.starts_with("model-00002-of-") {
                // Observe the narrowed index before failing: this is the exact
                // window the old code abandoned it in.
                let text = std::fs::read_to_string(self.dir.join("model.safetensors.index.json"))
                    .unwrap_or_default();
                let entries = serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| v["weight_map"].as_object().map(|m| m.len()))
                    .unwrap_or(0);
                self.narrowed.set(entries > 0 && entries < 4);
                return Err(llama_rs::gguf::GgufError::InvalidData(
                    "simulated mid-conversion failure".into(),
                ));
            }
            Ok(())
        }
        fn read_header(&self, shard: &str) -> Result<Vec<u8>, llama_rs::gguf::GgufError> {
            llama_rs::convert::hub::read_header_from_file(&self.dir.join(shard))
        }
        fn release(&self, _shard: &str) {}
    }

    let narrowed = std::rc::Rc::new(std::cell::Cell::new(false));
    let out_dir = tempfile::TempDir::new().unwrap();
    let err = llama_rs::convert::hub::convert_streaming(
        &FailsOnSecond {
            dir: src.path().to_path_buf(),
            shards,
            narrowed: std::rc::Rc::clone(&narrowed),
        },
        &out_dir.path().join("partial.gguf"),
        &ConvertOptions::default(),
        "test/fails",
    )
    .expect_err("the source is rigged to fail on the second shard");
    assert!(err.to_string().contains("simulated"), "{err}");

    assert!(
        narrowed.get(),
        "the source never narrowed the index, so this test would pass with or \
         without the restoration it claims to check -- exactly the trap its own \
         history records springing once before"
    );

    let after = std::fs::read_to_string(&index_path).unwrap();
    let (a, b): (serde_json::Value, serde_json::Value) = (
        serde_json::from_str(&before).unwrap(),
        serde_json::from_str(&after).unwrap(),
    );
    assert_eq!(
        a, b,
        "a failed conversion left the user's index narrowed; it must be restored \
         on every exit path, not just success"
    );
}

/// An index that exists but cannot be read must abort, not be deleted.
///
/// `read_to_string(..).ok()` collapsed "there is no index" into "the index
/// could not be read". The guard's `None` arm does not restore, it REMOVES --
/// so a partially written index, an EACCES, or invalid UTF-8 made the run
/// narrow a file it had no backup of and then delete it outright, reporting
/// `index_restored: true` on the way out.
#[cfg(all(feature = "huggingface", unix))]
#[test]
fn an_unreadable_index_aborts_rather_than_being_deleted() {
    use std::os::unix::fs::PermissionsExt;

    let src = tempfile::TempDir::new().unwrap();
    let shards = write_two_shard_checkpoint(src.path());
    let index_path = src.path().join("model.safetensors.index.json");

    // Unreadable, but present. Root ignores mode bits, so skip there rather
    // than assert something the environment cannot produce.
    std::fs::set_permissions(&index_path, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read_to_string(&index_path).is_ok() {
        eprintln!("skipping: running as root, mode 000 is not enforced");
        return;
    }

    let out_dir = tempfile::TempDir::new().unwrap();
    let result = llama_rs::convert::hub::convert_streaming(
        &llama_rs::convert::hub::LocalShards {
            dir: src.path().to_path_buf(),
            shards,
        },
        &out_dir.path().join("out.gguf"),
        &ConvertOptions::default(),
        "test/unreadable",
    );

    std::fs::set_permissions(&index_path, std::fs::Permissions::from_mode(0o644)).unwrap();

    let err = result.expect_err("an index that cannot be read must not be treated as absent");
    assert!(
        err.to_string().contains("cannot read"),
        "the error must say the index could not be read: {err}"
    );
    assert!(
        index_path.exists(),
        "the index was DELETED after failing to be read -- the run destroyed a \
         file it never backed up"
    );
}
