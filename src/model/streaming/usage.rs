//! Usage-file persistence format (spec §2): on-disk routing-heat storage.
//! Binary format: magic "LRSU" | version u32 (=1) | fingerprint | entry count u64 |
//! entries [(layer u32, expert u32, heat f32)...] | crc32 u32 (of all preceding bytes).
//! Fingerprint = layer count u32 + per-layer (layer_idx u32, expert_count u32) sorted by layer.

use std::path::Path;

/// On-disk routing-heat persistence. Little-endian binary with atomic save semantics.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageFile {
    /// (layer_idx, expert_count), sorted by layer_idx
    pub fingerprint: Vec<(u32, u32)>,
    /// (layer, expert, heat)
    pub heats: Vec<(u32, u32, f32)>,
}

impl UsageFile {
    /// Save atomically: write to a .tmp file, then rename.
    /// Returns Err on I/O failure.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        use std::fs;
        use std::io::Write;

        let tmp_path = path.with_extension("tmp");

        // Buffer all data before writing (so we can calculate CRC)
        let mut buf = Vec::new();

        // Magic "LRSU"
        buf.extend_from_slice(b"LRSU");

        // Version u32 (=1)
        buf.extend_from_slice(&(1u32).to_le_bytes());

        // Fingerprint: layer count u32 + per-layer (layer_idx u32, expert_count u32)
        buf.extend_from_slice(&(self.fingerprint.len() as u32).to_le_bytes());
        for (layer_idx, expert_count) in &self.fingerprint {
            buf.extend_from_slice(&layer_idx.to_le_bytes());
            buf.extend_from_slice(&expert_count.to_le_bytes());
        }

        // Entry count u64
        buf.extend_from_slice(&(self.heats.len() as u64).to_le_bytes());

        // Entries [(layer u32, expert u32, heat f32)...]
        for (layer, expert, heat) in &self.heats {
            buf.extend_from_slice(&layer.to_le_bytes());
            buf.extend_from_slice(&expert.to_le_bytes());
            buf.extend_from_slice(&heat.to_le_bytes());
        }

        // Calculate CRC32 of all preceding bytes
        let crc = crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        // Write atomically: create temp file
        let mut file = fs::File::create(&tmp_path)
            .map_err(|e| format!("failed to create temp file: {}", e))?;

        file.write_all(&buf)
            .map_err(|e| format!("failed to write to temp file: {}", e))?;

        drop(file);

        // Atomic rename
        match fs::rename(&tmp_path, path) {
            Ok(_) => Ok(()),
            Err(e) => {
                // Best-effort cleanup of temp file on rename failure
                let _ = fs::remove_file(&tmp_path);
                Err(format!("failed to rename temp file: {}", e))
            }
        }
    }

    /// Load from file, validating structure and checksum.
    /// Returns None (never panics, never errors) on:
    /// - Missing file
    /// - Bad magic or version
    /// - Checksum mismatch
    /// - Fingerprint mismatch
    /// - Truncation or other malformed data
    pub fn load(path: &Path, expected_fingerprint: &[(u32, u32)]) -> Option<UsageFile> {
        use std::fs;

        let data = fs::read(path).ok()?;

        // Bounds check: need at least magic (4) + version (4) + crc32 (4)
        if data.len() < 12 {
            return None;
        }

        // Magic "LRSU"
        if &data[0..4] != b"LRSU" {
            return None;
        }

        let mut pos = 4;

        // Version u32 (=1)
        let version = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
        if version != 1 {
            return None;
        }
        pos += 4;

        // Fingerprint: layer count u32 + per-layer (layer_idx u32, expert_count u32)
        let fp_count = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?) as usize;
        pos += 4;

        // Validate fingerprint entries (8 bytes each: layer_idx u32 + expert_count u32)
        const FP_ENTRY_SIZE: usize = 8;
        let fp_bytes_needed = fp_count.checked_mul(FP_ENTRY_SIZE)?;
        let remaining = data.len().checked_sub(pos)?;
        if remaining < fp_bytes_needed {
            return None;
        }

        let mut fingerprint = Vec::with_capacity(fp_count);
        for _ in 0..fp_count {
            let layer_idx = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            let expert_count = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            fingerprint.push((layer_idx, expert_count));
        }

        // Fingerprint mismatch?
        if fingerprint != expected_fingerprint {
            return None;
        }

        // Entry count u64
        let entry_count_u64 = u64::from_le_bytes(data.get(pos..pos + 8)?.try_into().ok()?);
        pos += 8;
        let entry_count = usize::try_from(entry_count_u64).ok()?;

        // Validate heat entries (12 bytes each: layer u32 + expert u32 + heat f32)
        const HEAT_ENTRY_SIZE: usize = 12;
        let heat_bytes_needed = entry_count.checked_mul(HEAT_ENTRY_SIZE)?;
        // Finding 4: `heat_bytes_needed + 4` (the +4 is for the trailing
        // CRC32) can itself overflow for a crafted `entry_count` where the
        // `checked_mul` above succeeds but is within 4 of `usize::MAX` —
        // debug-panics, or in release wraps and bypasses this guard
        // entirely, letting `Vec::with_capacity(entry_count)` below hit a
        // capacity-overflow panic instead. `checked_add` turns that into an
        // ordinary `None` (reject, no panic) like every other malformed-file
        // case here.
        let heat_bytes_needed_plus_crc = heat_bytes_needed.checked_add(4)?;
        let remaining = data.len().checked_sub(pos)?;
        if remaining < heat_bytes_needed_plus_crc {
            return None;
        }

        // Entries [(layer u32, expert u32, heat f32)...]
        // Drop entries with non-finite or non-positive heat, and entries whose
        // (layer, expert) key doesn't correspond to a real layer/expert per the
        // (already fingerprint-matched) expected fingerprint. A fingerprint match
        // only guarantees layer *counts* line up, not that every stored key is
        // in range — a crafted/corrupted file could still smuggle in a bogus
        // key with an arbitrarily large heat that would otherwise become a
        // permanent, unprunable "hottest unpinned" expert.
        // Finding 9: build a layer -> expert_count lookup once, O(1) per
        // entry below, instead of a linear `.any()` scan over the
        // fingerprint per heat entry (was O(entries * layers), which on a
        // model with hundreds of layers and tens of thousands of stored
        // heats made every `load()` call quadratic-ish).
        let expert_count_by_layer: std::collections::HashMap<u32, u32> = expected_fingerprint
            .iter()
            .map(|&(layer, expert_count)| (layer, expert_count))
            .collect();

        let mut heats = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let layer = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            let expert = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            let heat = f32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            // Drop non-finite and non-positive entries.
            if !heat.is_finite() || heat <= 0.0 {
                continue;
            }
            // Drop entries whose (layer, expert) key is out of range for the
            // expected fingerprint.
            let in_range = expert_count_by_layer
                .get(&layer)
                .is_some_and(|&fp_expert_count| expert < fp_expert_count);
            if !in_range {
                continue;
            }
            heats.push((layer, expert, heat));
        }

        // CRC32 check
        if data.len() < pos + 4 {
            return None;
        }
        let stored_crc = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
        let computed_crc = crc32(&data[..pos]);
        if stored_crc != computed_crc {
            return None;
        }

        Some(UsageFile { fingerprint, heats })
    }
}

/// Build the CRC-32 lookup table once and cache it.
fn crc32_table() -> &'static [u32; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        const POLY: u32 = 0xEDB88320;
        for (i, entry) in table.iter_mut().enumerate() {
            let mut crc = i as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ POLY
                } else {
                    crc >> 1
                };
            }
            *entry = crc;
        }
        table
    })
}

/// CRC-32 (IEEE) table-driven implementation.
fn crc32(data: &[u8]) -> u32 {
    let table = crc32_table();
    let mut crc = 0xFFFFFFFF;

    for byte in data {
        let index = ((crc ^ (*byte as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ table[index];
    }

    crc ^ 0xFFFFFFFF
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn usage_file_round_trips() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        let fp = vec![(0u32, 4u32), (1, 4)];
        let uf = UsageFile {
            fingerprint: fp.clone(),
            heats: vec![(0, 3, 7.5), (1, 0, 2.25)],
        };
        uf.save(&path).unwrap();
        let loaded = UsageFile::load(&path, &fp).unwrap();
        assert_eq!(loaded.heats, uf.heats);
    }

    #[test]
    fn usage_file_rejects_corruption_and_mismatch() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        let fp = vec![(0u32, 4u32)];
        UsageFile {
            fingerprint: fp.clone(),
            heats: vec![(0, 1, 1.0)],
        }
        .save(&path)
        .unwrap();

        // Fingerprint mismatch (different expert count) → None
        assert!(UsageFile::load(&path, &[(0, 8)]).is_none());
        // Flip a byte → checksum fails → None
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        assert!(UsageFile::load(&path, &fp).is_none());
        // Truncation → None, no panic
        std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        assert!(UsageFile::load(&path, &fp).is_none());
        // Missing file → None
        assert!(UsageFile::load(&dir.path().join("nope"), &fp).is_none());
    }

    #[test]
    fn usage_file_rejects_overflow_crafted_entry_count() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        // Craft a malicious file: magic + version + zero fp_count + entry_count=u64::MAX
        let mut buf = Vec::new();
        buf.extend_from_slice(b"LRSU");
        buf.extend_from_slice(&(1u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes()); // fp_count = 0
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // entry_count = u64::MAX
        buf.extend_from_slice(&(0u32).to_le_bytes()); // dummy CRC
        std::fs::write(&path, &buf).unwrap();

        // load must return None, never panic
        assert!(UsageFile::load(&path, &[]).is_none());
    }

    #[test]
    fn usage_file_rejects_overflow_crafted_fingerprint_count() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        // Craft a malicious file: magic + version + fp_count=u32::MAX but no fingerprint bytes
        let mut buf = Vec::new();
        buf.extend_from_slice(b"LRSU");
        buf.extend_from_slice(&(1u32).to_le_bytes());
        buf.extend_from_slice(&u32::MAX.to_le_bytes()); // fp_count = u32::MAX
        buf.extend_from_slice(&(0u32).to_le_bytes()); // dummy CRC
        std::fs::write(&path, &buf).unwrap();

        // load must return None, never panic
        assert!(UsageFile::load(&path, &[]).is_none());
    }

    #[test]
    fn usage_file_rejects_second_overflow_boundary_entry_count() {
        // Finding 4: entry_count = 1537228672809129301 makes
        // `entry_count.checked_mul(12)` succeed (== 18446744073709551612,
        // just under u64::MAX) but `+ 4` overflow u64::MAX by exactly 1.
        // The old code computed `heat_bytes_needed + 4` unchecked, which
        // debug-panics (or release-wraps and bypasses the size guard,
        // reaching `Vec::with_capacity(huge)` and panicking there instead).
        // `load` must return `None`, never panic.
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"LRSU");
        buf.extend_from_slice(&(1u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes()); // fp_count = 0
        buf.extend_from_slice(&1537228672809129301u64.to_le_bytes()); // entry_count
        buf.extend_from_slice(&(0u32).to_le_bytes()); // dummy CRC
        std::fs::write(&path, &buf).unwrap();

        let result = std::panic::catch_unwind(|| UsageFile::load(&path, &[]));
        assert!(
            result.is_ok(),
            "load must not panic on the +4 overflow boundary"
        );
        assert!(result.unwrap().is_none());
    }

    #[test]
    fn usage_file_filters_non_finite_heats() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        let fp = vec![(0u32, 4u32)];
        let uf = UsageFile {
            fingerprint: fp.clone(),
            heats: vec![(0, 1, 1.5), (0, 2, f32::NAN), (0, 3, f32::INFINITY)],
        };
        uf.save(&path).unwrap();

        let loaded = UsageFile::load(&path, &fp).unwrap();
        // Only the finite heat entry should be loaded
        assert_eq!(loaded.heats, vec![(0, 1, 1.5)]);
    }

    #[test]
    fn usage_file_drops_out_of_range_and_non_positive_keys() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("m.llrs-usage");
        let fp = vec![(0u32, 4u32)];
        let uf = UsageFile {
            fingerprint: fp.clone(),
            heats: vec![
                (0, 2, 5.0),       // valid: layer 0, expert 2 < 4
                (0, 99, f32::MAX), // invalid: expert out of range for layer 0
                (0, 0, -1.0),      // invalid: non-positive heat
            ],
        };
        uf.save(&path).unwrap();

        let loaded = UsageFile::load(&path, &fp).unwrap();
        // Only the in-range, positive-heat entry should survive.
        assert_eq!(loaded.heats, vec![(0, 2, 5.0)]);
    }
}
