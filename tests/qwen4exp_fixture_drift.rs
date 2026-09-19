//! Drift guard for the `tests/common/mod.rs` port of the in-crate
//! `qwen4exp` tiny-fixture writer (`write_qwen4exp_model_gguf` in
//! `src/model/qwen4exp.rs`). The port exists because integration tests cannot
//! reach the crate's `#[cfg(test)]` fixture module; nothing else keeps the two
//! byte-exact.
//!
//! The in-crate test
//! `tiny_fixture_bytes_are_pinned_for_the_tests_common_port` asserts the same
//! FNV-1a value over the *in-crate* writer's bytes. The two constants are
//! independent literals — an integration test cannot name a `#[cfg(test)]`
//! item, so there is no shared symbol — which makes this a
//! **convention-maintained** match, not an enforced one. Whoever changes either
//! writer must update *both* literals: editing one writer and its own literal
//! alone leaves the other side green. The constant here is kept equal to
//! `TINY_QWEN4EXP_FNV1A` in `src/model/qwen4exp.rs` by review, and the
//! assertion below catches only this side being left stale.

mod common;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn tests_common_qwen4exp_fixture_matches_the_incrate_pin() {
    // Must equal `TINY_QWEN4EXP_FNV1A` in `src/model/qwen4exp.rs`.
    const TINY_QWEN4EXP_FNV1A: u64 = 0x0f25_249d_6ccc_c0f7;
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        fnv1a64(&bytes),
        TINY_QWEN4EXP_FNV1A,
        "the tests/common qwen4exp fixture drifted from the in-crate writer; \
         update the tests/common port and both pins together"
    );
}
