//! Streaming configuration (spec §1 table).

/// Which cache implementation the ExpertStore runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// Budget-accounted LRU of owned buffers (milestone 1b, default).
    Lru,
    /// Zero-copy mmap views, no cache, no budget — debug/bring-up (1a).
    ViewOnly,
}

#[derive(Debug, Clone)]
pub struct StreamingConfig {
    pub enabled: bool,
    /// RAM cap for the expert cache. None = 50% of available RAM at load.
    pub budget_bytes: Option<u64>,
    pub io_threads: usize,
    pub cache: CacheMode,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            budget_bytes: None,
            io_threads: 8,
            cache: CacheMode::Lru,
        }
    }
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
}
