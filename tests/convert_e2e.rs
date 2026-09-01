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
