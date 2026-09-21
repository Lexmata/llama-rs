//! Cross-platform physical memory queries.
//!
//! [`crate::model::streaming::config::available_ram_bytes`] (streaming
//! budgets) and the distributed shard planner both need real RAM figures.
//! Historically these read `/proc/meminfo` unconditionally, which is
//! Linux-only: on Windows the read failed and the caller silently fell back
//! to a conservative 4 GiB. This module gives both platforms a real answer.

/// Total and available physical RAM in bytes, or `None` if the platform
/// query is unavailable.
pub(crate) fn memory_info() -> Option<(u64, u64)> {
    platform_memory_info()
}

#[cfg(target_os = "linux")]
fn platform_memory_info() -> Option<(u64, u64)> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo(&contents)
}

/// Pure parser for `/proc/meminfo` contents. Prefers `MemAvailable:`, falling
/// back to half of `MemTotal:` when it is absent (older kernels). `MemTotal:`
/// absent but `MemAvailable:` present yields `(0, available)`, matching the
/// historical shard behaviour. Returns `None` when neither key is parseable.
/// Kept separate so the parsing logic is unit-testable without touching the
/// filesystem.
#[cfg(target_os = "linux")]
fn parse_meminfo(contents: &str) -> Option<(u64, u64)> {
    let read_kb = |key: &str| -> Option<u64> {
        contents.lines().find_map(|line| {
            let rest = line.strip_prefix(key)?;
            rest.trim().strip_suffix(" kB")?.trim().parse::<u64>().ok()
        })
    };
    let total = read_kb("MemTotal:").map(|kb| kb * 1024);
    let available = read_kb("MemAvailable:").map(|kb| kb * 1024);
    match (total, available) {
        (Some(t), Some(a)) => Some((t, a)),
        (Some(t), None) => Some((t, t / 2)),
        (None, Some(a)) => Some((0, a)),
        (None, None) => None,
    }
}

/// Mirrors the Win32 `MEMORYSTATUSEX` layout (64 bytes on x86/x64).
#[cfg(target_os = "windows")]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[cfg(target_os = "windows")]
fn platform_memory_info() -> Option<(u64, u64)> {
    // Raw FFI rather than the `windows` crate: `windows` is an optional
    // dependency enabled only by the `dx12` feature, and this module is
    // compiled into every build.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    // SAFETY: `MemoryStatusEx` is a plain `#[repr(C)]` struct that exactly
    // matches `MEMORYSTATUSEX`; `GlobalMemoryStatusEx` only writes into the
    // pointer we hand it and does not retain it.
    let mut status: MemoryStatusEx = unsafe { std::mem::zeroed() };
    status.length = std::mem::size_of::<MemoryStatusEx>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    status_to_info(ok, status.total_phys, status.avail_phys)
}

/// Pure predicate over the Windows query result, kept separate from the FFI
/// call.
#[cfg(target_os = "windows")]
fn status_to_info(succeeded: i32, total: u64, available: u64) -> Option<(u64, u64)> {
    if succeeded == 0 || total == 0 {
        return None;
    }
    Some((total, available))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn platform_memory_info() -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_info_is_consistent() {
        match memory_info() {
            Some((total, available)) => {
                assert!(total > 0, "total RAM should be positive");
                assert!(
                    available <= total,
                    "available RAM {available} exceeds total {total}"
                );
            }
            None => {
                // Supported platforms must answer; a `None` here means the
                // platform query regressed.
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                panic!("memory_info returned None on a supported platform");
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn meminfo_prefers_mem_available() {
        let contents =
            "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\nMemFree:         100 kB\n";
        assert_eq!(
            parse_meminfo(contents),
            Some((16384000 * 1024, 8192000 * 1024))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn meminfo_falls_back_to_half_mem_total() {
        let contents = "MemTotal:       16384000 kB\nMemFree:         100 kB\n";
        assert_eq!(
            parse_meminfo(contents),
            Some((16384000 * 1024, (16384000 * 1024) / 2))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn meminfo_garbage_returns_none() {
        assert_eq!(parse_meminfo(""), None);
        assert_eq!(parse_meminfo("not meminfo at all\ngarbage\n"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn meminfo_available_without_total() {
        assert_eq!(
            parse_meminfo("MemAvailable: 8192000 kB\n"),
            Some((0, 8192000 * 1024))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn meminfo_real_zero_available_is_not_a_failure() {
        // A genuinely exhausted host must report a real zero, not `None`.
        assert_eq!(
            parse_meminfo("MemTotal: 16384000 kB\nMemAvailable: 0 kB\n"),
            Some((16384000 * 1024, 0))
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn memory_status_ex_layout_matches_win32() {
        assert_eq!(std::mem::size_of::<MemoryStatusEx>(), 64);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn status_to_info_rejects_failures_and_zero_total() {
        assert_eq!(status_to_info(0, 100, 50), None);
        assert_eq!(status_to_info(1, 0, 0), None);
        assert_eq!(status_to_info(1, 100, 50), Some((100, 50)));
        // A real zero available is a valid reading, not a failed query.
        assert_eq!(status_to_info(1, 100, 0), Some((100, 0)));
    }
}
