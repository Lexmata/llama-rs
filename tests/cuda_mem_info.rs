//! On-device checks for `CudaBackend`'s VRAM accessors.
//!
//! These need a real CUDA device. They skip rather than fail when none is
//! present, so the file stays harmless on GPU-less CI runners (the `cuda` CI
//! job only runs clippy) while still being exercised on a GPU host.

#![cfg(feature = "cuda")]

use llama_rs::backend::cuda::CudaBackend;

#[test]
fn mem_info_reports_a_consistent_free_and_total_snapshot() {
    let Ok(backend) = CudaBackend::new() else {
        eprintln!("Skipping: no CUDA device available");
        return;
    };

    let (free, total) = backend.mem_info();

    assert!(
        total > 0,
        "a present device must report non-zero total VRAM"
    );
    assert!(
        free <= total,
        "free ({free}) must never exceed total ({total}) inside a single snapshot"
    );
}

#[test]
fn total_memory_agrees_with_the_snapshot_total() {
    let Ok(backend) = CudaBackend::new() else {
        eprintln!("Skipping: no CUDA device available");
        return;
    };

    let (_free, total) = backend.mem_info();

    // Total VRAM is a fixed property of the device, so the convenience accessor
    // must agree with the snapshot. `free_memory()` is deliberately only
    // bounded, not compared for equality: it moves between calls, which is
    // exactly why callers needing both values must use `mem_info()`.
    assert_eq!(backend.total_memory(), total);
    assert!(backend.free_memory() <= total);
}
