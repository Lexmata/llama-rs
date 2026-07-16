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

        let mut fingerprint = Vec::with_capacity(fp_count);
        for _ in 0..fp_count {
            let layer_idx =
                u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            let expert_count =
                u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            fingerprint.push((layer_idx, expert_count));
        }

        // Fingerprint mismatch?
        if fingerprint != expected_fingerprint {
            return None;
        }

        // Entry count u64
        let entry_count = u64::from_le_bytes(data.get(pos..pos + 8)?.try_into().ok()?) as usize;
        pos += 8;

        // Entries [(layer u32, expert u32, heat f32)...]
        let mut heats = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let layer = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            let expert = u32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
            let heat = f32::from_le_bytes(data.get(pos..pos + 4)?.try_into().ok()?);
            pos += 4;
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

/// CRC-32 (IEEE) table-driven implementation.
fn crc32(data: &[u8]) -> u32 {
    // Standard IEEE CRC-32 polynomial
    let mut crc = 0xFFFFFFFF;

    for byte in data {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB88320
            } else {
                crc >> 1
            };
        }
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
}
