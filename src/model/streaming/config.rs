//! Streaming configuration (spec §1 table).

/// Which cache implementation the ExpertStore runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// Budget-accounted LRU of owned buffers (milestone 1b, default).
    Lru,
    /// Zero-copy mmap views, no cache, no budget — debug/bring-up (1a).
    ViewOnly,
}

/// Cache requantization mode: shrinks cached tensors' resident footprint by
/// requantizing on materialization (best-effort per tensor — see
/// `materialize_owned`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequantMode {
    Q8_0,
}

/// Background prefetch strategy for not-yet-resident experts (phase 4),
/// selected by `--streaming-prefetch` and wired through
/// `streaming_config_from_flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefetchMode {
    /// No background prefetch (phase-1..3 behavior).
    #[default]
    Off,
    /// Prefetch is deferred until the forward loop's deferred seam triggers it
    /// (submits the routed union for the next layer as demand requests).
    Deferred,
    /// Speculative lookahead prefetch based on usage/heat.
    Lookahead,
}

/// # Stability
///
/// This API is experimental (spec phase 1 of 9) and may change in breaking
/// ways in 0.x minor releases.
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    pub enabled: bool,
    /// RAM cap for the expert cache. None = unlimited (explicit opt-out
    /// only; not reachable from the CLI, which always resolves a default
    /// of 50% of available RAM when streaming is enabled and no
    /// `--streaming-budget` is given).
    pub budget_bytes: Option<u64>,
    pub io_threads: usize,
    pub cache: CacheMode,
    /// Opt-in cache requantization (`--streaming-requant`). `None` (default)
    /// caches tensors at their source dtype.
    pub requant: Option<RequantMode>,
    /// Path to the on-disk expert-usage learning cache. `None` disables
    /// persistence. The CLI derives a default (`<model>.llrs-usage`, or
    /// `llrs-usage` inside the model directory for directory-based models)
    /// after resolving the model path, since this struct alone doesn't know
    /// it.
    pub usage_file: Option<std::path::PathBuf>,
    /// Cap on how much of the shared `budget_bytes` streaming budget may be
    /// occupied by the never-evicted pinned tier — pinning is carved OUT of
    /// the streaming budget, NOT additive to it: total resident (pinned +
    /// LRU) never exceeds `budget_bytes` (see
    /// `ExpertStore::effective_pin_budget`/`evict_to_budget`). `None` =
    /// auto-derive as `budget_bytes - working_set_floor`; `Some(0)` =
    /// pinning disabled. An explicit value larger than `budget_bytes -
    /// working_set_floor` is clamped down to that ceiling (can't starve the
    /// LRU tier below its working-set floor) rather than rejected.
    pub pin_budget: Option<u64>,
    /// How many experts to re-pin per generation step based on updated
    /// usage stats. `0` = off.
    pub repin: usize,
    /// Background prefetch strategy. `Off` (default) matches phase-1..3
    /// behavior (no background loader pool).
    pub prefetch: PrefetchMode,
    /// VRAM cap for the CUDA hybrid expert cache (`--streaming-vram-budget`),
    /// in bytes. `None` = let the DeepSeek GPU path use its default, a fixed
    /// 12 GiB cap (device-aware free-VRAM sizing is not yet implemented; on
    /// GPUs with <24 GB VRAM this default can over-commit — pass an explicit
    /// value on smaller cards). Ignored entirely on non-CUDA builds and on
    /// the CPU streaming path.
    pub vram_budget: Option<u64>,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            budget_bytes: None,
            io_threads: 8,
            cache: CacheMode::Lru,
            requant: None,
            usage_file: None,
            pin_budget: None,
            repin: 0,
            prefetch: PrefetchMode::Off,
            vram_budget: None,
        }
    }
}

/// Build a [`StreamingConfig`] from the CLI's `--streaming*` flags.
///
/// `cache` must be `"lru"` or `"off"` — anything else is a startup error
/// rather than a silent default, so a typo'd flag doesn't quietly disable
/// the cache.
// ponytail: one positional argument per CLI flag it mirrors; a config-struct
// wrapper would just move the same fields one level out for a single
// production call site. Revisit if a second production caller appears.
#[allow(clippy::too_many_arguments)]
pub fn streaming_config_from_flags(
    streaming: bool,
    budget: Option<&str>,
    io_threads: usize,
    cache: &str,
    requant: Option<&str>,
    usage_file: Option<&str>,
    pin_budget: Option<&str>,
    repin: usize,
    prefetch: &str,
    vram_budget: Option<&str>,
    available_ram: u64,
) -> Result<StreamingConfig, String> {
    let cache_mode = match cache {
        "lru" => CacheMode::Lru,
        "off" => CacheMode::ViewOnly,
        other => {
            return Err(format!(
                "invalid --streaming-cache value: {other:?} (expected \"lru\" or \"off\")"
            ));
        }
    };
    let requant_mode = match requant {
        None => None,
        Some("q8_0") => Some(RequantMode::Q8_0),
        Some(other) => {
            return Err(format!(
                "invalid --streaming-requant value: {other:?} (expected \"q8_0\")"
            ));
        }
    };
    let budget_bytes = match budget {
        Some(b) => Some(parse_budget(b, available_ram)?),
        None if streaming => Some(available_ram / 2),
        None => None,
    };
    // "off" explicitly disables persistence; any other value is a path;
    // `None` (flag omitted) also resolves to `None` at this level — the CLI
    // derives the model-relative default afterward, since this function
    // doesn't know the model path.
    let usage_file = match usage_file {
        Some("off") => None,
        Some(path) => Some(std::path::PathBuf::from(path)),
        None => None,
    };
    let pin_budget = match pin_budget {
        Some(b) => Some(parse_budget(b, available_ram)?),
        None => None,
    };
    // Finding 6: pinning/repin require the LRU cache — `ExpertStore` already
    // errors on an explicit `pin_experts` call in ViewOnly mode, but
    // `auto_pin`/`repin_one` silently no-op instead, so
    // `--streaming-cache off --streaming-pin-budget 24G --streaming-repin 8`
    // looked like it should hold experts resident but did nothing. Reject
    // that combination up front, at config-build time, rather than let it
    // silently do nothing at runtime. Only EXPLICIT intent triggers this —
    // the auto-derived (unset) `pin_budget` under ViewOnly must stay a silent
    // no-op, since persistence-on-by-default under ViewOnly should still
    // just record+persist heats without pinning (see `auto_pin`'s doc
    // comment).
    if cache_mode == CacheMode::ViewOnly && (pin_budget.is_some_and(|b| b > 0) || repin > 0) {
        return Err("pinning/repin require the LRU cache (drop --streaming-cache off)".to_string());
    }
    let prefetch_mode = match prefetch {
        "off" => PrefetchMode::Off,
        "deferred" => PrefetchMode::Deferred,
        "lookahead" => PrefetchMode::Lookahead,
        other => {
            return Err(format!(
                "invalid --streaming-prefetch value: {other:?} (expected \"off\", \"deferred\", or \"lookahead\")"
            ));
        }
    };
    // Prefetch requires the LRU cache. Under ViewOnly (`--streaming-cache
    // off`) the loader pool is never built, so a non-Off prefetch mode is
    // silently inert at runtime — worse, `LlamaModel::forward`'s deferred
    // seam still runs a `peek_routed_union` (ffn_norm + router matmul per
    // token per layer) every prefill before calling a no-op `prefetch()`,
    // burning hot-path compute for nothing. Reject the combination up front,
    // mirroring the pinning/repin rejection above.
    if cache_mode == CacheMode::ViewOnly && prefetch_mode != PrefetchMode::Off {
        return Err("prefetch requires the LRU cache (drop --streaming-cache off)".to_string());
    }
    let vram_budget = match vram_budget {
        Some(b) => Some(parse_budget(b, available_ram)?),
        None => None,
    };
    Ok(StreamingConfig {
        enabled: streaming,
        budget_bytes,
        io_threads,
        cache: cache_mode,
        requant: requant_mode,
        usage_file,
        pin_budget,
        repin,
        prefetch: prefetch_mode,
        vram_budget,
    })
}

/// Available RAM, in bytes, for sizing the default streaming budget.
///
/// On Linux, reads `MemAvailable` from `/proc/meminfo` (the kernel's own
/// estimate of RAM available for new allocations without swapping). Falls
/// back to 50% of `MemTotal` if `MemAvailable` isn't present (older
/// kernels), and to a conservative 4 GiB if `/proc/meminfo` can't be read
/// at all (e.g. non-Linux platforms).
pub fn available_ram_bytes() -> u64 {
    const FALLBACK: u64 = 4 * 1024 * 1024 * 1024;

    let Ok(contents) = std::fs::read_to_string("/proc/meminfo") else {
        eprintln!(
            "warning: could not determine available RAM (/proc/meminfo unreadable); \
             assuming 4 GiB — set --streaming-budget explicitly"
        );
        return FALLBACK;
    };

    match available_ram_from_meminfo(&contents) {
        Some(bytes) => bytes,
        None => {
            eprintln!(
                "warning: /proc/meminfo present but unparseable (no MemAvailable/MemTotal); \
                 assuming 4 GiB — set --streaming-budget explicitly"
            );
            FALLBACK
        }
    }
}

/// Pure parser for `/proc/meminfo` contents: prefers `MemAvailable`, falls
/// back to half of `MemTotal`, and returns `None` if neither key is present
/// or parseable (kept separate from [`available_ram_bytes`] so the parsing
/// logic is unit-testable without touching the filesystem).
fn available_ram_from_meminfo(contents: &str) -> Option<u64> {
    let read_kb = |key: &str| -> Option<u64> {
        contents.lines().find_map(|line| {
            let rest = line.strip_prefix(key)?;
            rest.trim().strip_suffix(" kB")?.trim().parse::<u64>().ok()
        })
    };

    if let Some(kb) = read_kb("MemAvailable:") {
        return Some(kb * 1024);
    }
    if let Some(kb) = read_kb("MemTotal:") {
        return Some((kb * 1024) / 2);
    }
    None
}

/// Parse `--streaming-budget` values: `"50%"`, `"24G"`, `"512M"`, or bytes.
pub fn parse_budget(s: &str, available_ram: u64) -> Result<u64, String> {
    let s = s.trim();
    if let Some(pct) = s.strip_suffix('%') {
        let p: u64 = pct.parse().map_err(|_| format!("bad percent: {s}"))?;
        if p == 0 || p > 100 {
            return Err(format!("budget percent must be 1-100, got {p}"));
        }
        // Use u128 to avoid overflow: (available_ram * p / 100) can overflow when available_ram is large.
        // Safe to cast to u64 because p <= 100, so result always fits in u64.
        let result = (available_ram as u128 * p as u128 / 100) as u64;
        return Ok(result);
    }
    let (num, mult) = match s.chars().last() {
        Some('G') | Some('g') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        Some('M') | Some('m') => (&s[..s.len() - 1], 1024u64 * 1024),
        _ => (s, 1),
    };
    num.parse::<u64>()
        .map_err(|_| format!("bad budget value: {s}"))
        .and_then(|n| {
            n.checked_mul(mult)
                .ok_or_else(|| format!("budget value out of range: {s}"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_budget_forms() {
        let ram = 64 * 1024 * 1024 * 1024u64;
        assert_eq!(parse_budget("50%", ram).unwrap(), ram / 2);
        assert_eq!(parse_budget("24G", ram).unwrap(), 24 * 1024 * 1024 * 1024);
        assert_eq!(parse_budget("512M", ram).unwrap(), 512 * 1024 * 1024);
        assert_eq!(parse_budget("1073741824", ram).unwrap(), 1073741824);
        assert!(parse_budget("0%", ram).is_err());
        assert!(parse_budget("150%", ram).is_err());
        assert!(parse_budget("abc", ram).is_err());
    }

    #[test]
    fn default_is_disabled() {
        let c = StreamingConfig::default();
        assert!(!c.enabled);
        assert_eq!(c.io_threads, 8);
        assert!(matches!(c.cache, CacheMode::Lru));
    }

    #[test]
    fn parse_budget_overflow_cases() {
        let ram = 64 * 1024 * 1024 * 1024u64;
        // Oversized input: "18000000000G" causes multiplication overflow.
        assert!(parse_budget("18000000000G", ram).is_err());

        // Percent at u64::MAX: 100% of u64::MAX should return u64::MAX exactly.
        assert_eq!(parse_budget("100%", u64::MAX).unwrap(), u64::MAX);

        // Percent at u64::MAX: 50% of u64::MAX should return u64::MAX / 2 (no wrapping).
        assert_eq!(parse_budget("50%", u64::MAX).unwrap(), u64::MAX / 2);
    }

    #[test]
    fn flags_to_config() {
        let c = streaming_config_from_flags(
            true,
            Some("10%"),
            4,
            "off",
            None,
            None,
            None,
            0,
            "off",
            None,
            1000,
        )
        .unwrap();
        assert!(c.enabled);
        assert_eq!(c.budget_bytes, Some(100));
        assert_eq!(c.io_threads, 4);
        assert_eq!(c.cache, CacheMode::ViewOnly);
        let d = streaming_config_from_flags(
            false, None, 8, "lru", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert!(!d.enabled);
        assert_eq!(d.budget_bytes, None);
        assert!(
            streaming_config_from_flags(
                true, None, 8, "bogus", None, None, None, 0, "off", None, 1000
            )
            .is_err()
        );
    }

    #[test]
    fn default_budget_resolves_to_half_available_ram() {
        let c = streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert_eq!(c.budget_bytes, Some(500));
    }

    #[test]
    fn requant_flag_parses() {
        let c = streaming_config_from_flags(
            true,
            None,
            8,
            "lru",
            Some("q8_0"),
            None,
            None,
            0,
            "off",
            None,
            1000,
        )
        .unwrap();
        assert_eq!(c.requant, Some(RequantMode::Q8_0));
        assert!(
            streaming_config_from_flags(
                true,
                None,
                8,
                "lru",
                Some("q4_k"),
                None,
                None,
                0,
                "off",
                None,
                1000
            )
            .is_err()
        );
        let d = streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert_eq!(d.requant, None);
    }

    #[test]
    fn phase3_flags_parse() {
        let c = streaming_config_from_flags(
            true,
            None,
            8,
            "lru",
            None,
            Some("/tmp/x.usage"),
            Some("1G"),
            4,
            "off",
            None,
            1000,
        )
        .unwrap();
        assert_eq!(c.usage_file, Some(std::path::PathBuf::from("/tmp/x.usage")));
        assert_eq!(c.pin_budget, Some(1 << 30));
        assert_eq!(c.repin, 4);

        let off = streaming_config_from_flags(
            true,
            None,
            8,
            "lru",
            None,
            Some("off"),
            None,
            0,
            "off",
            None,
            1000,
        )
        .unwrap();
        assert_eq!(off.usage_file, None);
        assert_eq!(off.pin_budget, None);
    }

    #[test]
    fn viewonly_rejects_explicit_pin_budget_or_repin() {
        // Finding 6: `--streaming-cache off` with an explicit pin/repin
        // intent must be a config-time error, not a silent no-op.
        let err = streaming_config_from_flags(
            true,
            None,
            8,
            "off",
            None,
            None,
            Some("24G"),
            0,
            "off",
            None,
            1000,
        )
        .unwrap_err();
        assert!(err.contains("pinning/repin"), "err was: {err}");

        let err = streaming_config_from_flags(
            true, None, 8, "off", None, None, None, 8, "off", None, 1000,
        )
        .unwrap_err();
        assert!(err.contains("pinning/repin"), "err was: {err}");

        // An explicit pin_budget of exactly 0 is equivalent to "pinning
        // disabled" and must NOT be rejected.
        assert!(
            streaming_config_from_flags(
                true,
                None,
                8,
                "off",
                None,
                None,
                Some("0"),
                0,
                "off",
                None,
                1000
            )
            .is_ok()
        );
    }

    #[test]
    fn viewonly_auto_derived_pin_budget_is_not_rejected() {
        // Finding 6 note: the auto-derived (unset) pin_budget under ViewOnly
        // must stay a silent no-op — only EXPLICIT pin_budget/repin intent
        // is rejected. persistence-on-by-default under ViewOnly should
        // still just record+persist heats without pinning.
        let c = streaming_config_from_flags(
            true, None, 8, "off", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert_eq!(c.pin_budget, None);
        assert_eq!(c.cache, CacheMode::ViewOnly);
    }

    #[test]
    fn viewonly_rejects_prefetch() {
        // `--streaming-cache off` with a non-Off prefetch mode must be a
        // config-time error, not a silently-inert no-op that still burns
        // hot-path compute in the deferred seam.
        let err = streaming_config_from_flags(
            true, None, 8, "off", None, None, None, 0, "deferred", None, 1000,
        )
        .unwrap_err();
        assert!(
            err.contains("prefetch requires the LRU cache"),
            "err was: {err}"
        );

        let err = streaming_config_from_flags(
            true,
            None,
            8,
            "off",
            None,
            None,
            None,
            0,
            "lookahead",
            None,
            1000,
        )
        .unwrap_err();
        assert!(
            err.contains("prefetch requires the LRU cache"),
            "err was: {err}"
        );

        // `off` prefetch under ViewOnly stays valid.
        assert!(
            streaming_config_from_flags(
                true, None, 8, "off", None, None, None, 0, "off", None, 1000
            )
            .is_ok()
        );
    }

    #[test]
    fn prefetch_flag_parses() {
        let c = streaming_config_from_flags(
            true,
            None,
            8,
            "lru",
            None,
            None,
            None,
            0,
            "lookahead",
            None,
            1000,
        )
        .unwrap();
        assert_eq!(c.prefetch, PrefetchMode::Lookahead);
        let d = streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert_eq!(d.prefetch, PrefetchMode::Off);
        assert!(
            streaming_config_from_flags(
                true, None, 8, "lru", None, None, None, 0, "bogus", None, 1000
            )
            .is_err()
        );
    }

    #[test]
    fn vram_budget_flag_parses() {
        // Present: parsed as a byte budget (G/M/bytes/percent via parse_budget).
        let c = streaming_config_from_flags(
            true,
            None,
            8,
            "lru",
            None,
            None,
            None,
            0,
            "off",
            Some("18G"),
            1000,
        )
        .unwrap();
        assert_eq!(c.vram_budget, Some(18 * 1024 * 1024 * 1024));

        // Absent: None (the DeepSeek GPU path derives free-VRAM behavior itself).
        let d = streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert_eq!(d.vram_budget, None);

        // Bad value is a startup error, not a silent default.
        assert!(
            streaming_config_from_flags(
                true,
                None,
                8,
                "lru",
                None,
                None,
                None,
                0,
                "off",
                Some("nonsense%%"),
                1000
            )
            .is_err()
        );
    }

    #[test]
    fn available_ram_is_positive() {
        assert!(available_ram_bytes() > 0);
    }

    #[test]
    fn meminfo_prefers_mem_available() {
        let contents =
            "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\nMemFree:         100 kB\n";
        assert_eq!(available_ram_from_meminfo(contents), Some(8192000 * 1024));
    }

    #[test]
    fn meminfo_falls_back_to_half_mem_total() {
        let contents = "MemTotal:       16384000 kB\nMemFree:         100 kB\n";
        assert_eq!(
            available_ram_from_meminfo(contents),
            Some((16384000 * 1024) / 2)
        );
    }

    #[test]
    fn meminfo_garbage_returns_none() {
        assert_eq!(available_ram_from_meminfo(""), None);
        assert_eq!(
            available_ram_from_meminfo("not meminfo at all\ngarbage\n"),
            None
        );
    }
}
