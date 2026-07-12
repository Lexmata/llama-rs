//! Split-GGUF filename convention: `{stem}-{NNNNN}-of-{MMMMM}.gguf`.

use std::path::{Path, PathBuf};

/// A filename matching the split-GGUF convention.
pub(crate) struct SplitName {
    pub stem: String,
    pub no: u32,
    pub count: u32,
}

/// Parse a split-convention filename. Returns `None` if `path`'s file name
/// doesn't match `{stem}-{NNNNN}-of-{MMMMM}.gguf` (exactly 5 ASCII digits in
/// each numeric field).
pub(crate) fn parse_split_name(path: &Path) -> Option<SplitName> {
    let file_name = path.file_name()?.to_str()?;
    let stem_and_suffix = file_name.strip_suffix(".gguf")?;

    let of_idx = stem_and_suffix.rfind("-of-")?;
    let (prefix, count_part) = (
        &stem_and_suffix[..of_idx],
        &stem_and_suffix[of_idx + 4..],
    );
    if count_part.len() != 5 || !count_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    if prefix.len() < 6 {
        return None;
    }
    // Ensure the split point lands on a UTF-8 char boundary; multi-byte characters
    // positioned such that len() - 6 lands mid-character would panic without this check.
    let split_idx = prefix.len() - 6;
    if !prefix.is_char_boundary(split_idx) {
        return None;
    }
    let (base, no_part) = prefix.split_at(split_idx);
    let no_part = no_part.strip_prefix('-')?;
    if no_part.len() != 5 || !no_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    Some(SplitName {
        stem: base.to_string(),
        no: no_part.parse().ok()?,
        count: count_part.parse().ok()?,
    })
}

/// Build the filename for shard `no` of `count`, e.g. `("model", 1, 5)` ->
/// `"model-00001-of-00005.gguf"`.
pub(crate) fn split_file_name(stem: &str, no: u32, count: u32) -> String {
    format!("{stem}-{no:05}-of-{count:05}.gguf")
}

/// Build the path to sibling shard `no` of `count` in `dir`.
pub(crate) fn sibling_shard_path(dir: &Path, stem: &str, no: u32, count: u32) -> PathBuf {
    dir.join(split_file_name(stem, no, count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_split_name_basic() {
        let s = parse_split_name(Path::new("/models/model-00002-of-00005.gguf")).unwrap();
        assert_eq!(s.stem, "model");
        assert_eq!(s.no, 2);
        assert_eq!(s.count, 5);
    }

    #[test]
    fn test_parse_split_name_rejects_non_split_names() {
        assert!(parse_split_name(Path::new("/models/model.gguf")).is_none());
        assert!(parse_split_name(Path::new("/models/model-of-00005.gguf")).is_none());
        assert!(parse_split_name(Path::new("/models/model-00002-of-5.gguf")).is_none());
        assert!(parse_split_name(Path::new("/models/model-00002-of-00005.bin")).is_none());
    }

    #[test]
    fn test_split_file_name_pads_to_five_digits() {
        assert_eq!(split_file_name("model", 1, 12), "model-00001-of-00012.gguf");
    }

    #[test]
    fn test_sibling_shard_path_joins_dir() {
        let p = sibling_shard_path(Path::new("/models"), "model", 3, 5);
        assert_eq!(p, Path::new("/models/model-00003-of-00005.gguf"));
    }

    #[test]
    fn test_parse_split_name_rejects_multibyte_without_panicking() {
        // "é" is 2 UTF-8 bytes; this filename's prefix, once "-of-00005" and
        // ".gguf" are stripped, has its 6-byte numeric suffix boundary land
        // mid-character. Must return None, not panic.
        assert!(parse_split_name(Path::new("/models/aé12345-of-00005.gguf")).is_none());
    }
}
