//! Positional file reads, portable across the platforms CI builds.
//!
//! `std::os::unix::fs::FileExt::read_exact_at` is the whole story on Unix;
//! Windows has `seek_read`, which is positional but not exact, so it loops.
//! Anywhere else there is no positional read and callers fall back to their
//! mmap view (`None`).

use std::fs::File;

/// Fill `buf` from `file` at byte `offset` without moving the file cursor.
/// `None` when the platform has no positional read.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Option<std::io::Result<()>> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        Some(file.read_exact_at(buf, offset))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            match file.seek_read(&mut buf[done..], offset + done as u64) {
                Ok(0) => {
                    return Some(Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)));
                }
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(()))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::read_exact_at;
    use std::io::Write;

    #[test]
    fn reads_the_requested_range_without_moving_the_cursor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&(0u8..=255).collect::<Vec<_>>())
            .unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut buf = [0u8; 4];
        assert!(matches!(read_exact_at(&file, &mut buf, 100), Some(Ok(()))));
        assert_eq!(buf, [100, 101, 102, 103]);
        let mut buf = [0u8; 4];
        assert!(matches!(read_exact_at(&file, &mut buf, 0), Some(Ok(()))));
        assert_eq!(
            buf,
            [0, 1, 2, 3],
            "a second read is not affected by the first"
        );
        let mut buf = [0u8; 4];
        assert!(
            matches!(read_exact_at(&file, &mut buf, 254), Some(Err(_))),
            "a range past the end is an error, not a short read"
        );
    }
}
