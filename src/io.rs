//! Positional file reads, portable across the platforms CI builds.
//!
//! `std::os::unix::fs::FileExt::read_exact_at` is the whole story on Unix;
//! Windows has `seek_read`, which is positional but not exact, so it loops.
//! Anywhere else there is no positional read and callers fall back to their
//! mmap view (`None`).

use std::fs::File;
use std::mem::MaybeUninit;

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

/// Read `len` bytes at `offset` into a freshly allocated `Vec` WITHOUT
/// zero-filling it first.
///
/// `vec![0u8; len]` + [`read_exact_at`] writes every byte twice: once from
/// `calloc`'s memset (glibc serves multi-MB requests from the heap once its
/// mmap threshold has adapted upward, so the memset is real) and once from
/// the kernel's copy. On the expert-streaming hot path the memset alone was
/// ~80% of user-space time. `None` when the platform has no positional read.
pub fn read_vec_at(file: &File, len: usize, offset: u64) -> Option<std::io::Result<Vec<u8>>> {
    let mut buf: Vec<u8> = Vec::with_capacity(len);
    match read_exact_at_uninit(file, &mut buf.spare_capacity_mut()[..len], offset)? {
        Ok(()) => {
            // SAFETY: `read_exact_at_uninit` returned Ok, which means every
            // one of the first `len` bytes of the spare capacity was written.
            unsafe { buf.set_len(len) };
            Some(Ok(buf))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Piece size the tensor readers hand to [`read_vec_at_parallel`]. Large
/// enough that per-request overhead is noise, small enough that a ~2 MB
/// expert projection still splits.
pub const PARALLEL_READ_PIECE: usize = 1 << 20;

/// [`read_vec_at`], but a large range is split into `piece`-sized
/// positional reads issued in parallel on the CURRENT rayon pool.
///
/// One `pread` is one kernel thread copying page-cache pages (or waiting on
/// one device request); a multi-MB expert projection read that way is
/// bounded by single-core memcpy bandwidth when warm and by queue depth 1
/// when cold. Splitting lets several cores copy and keeps several requests
/// in flight. Ranges up to `piece` bytes take the plain single-read path.
pub fn read_vec_at_parallel(
    file: &File,
    len: usize,
    offset: u64,
    piece: usize,
) -> Option<std::io::Result<Vec<u8>>> {
    use rayon::prelude::*;
    let piece = piece.max(4096);
    if len <= piece {
        return read_vec_at(file, len, offset);
    }
    let mut buf: Vec<u8> = Vec::with_capacity(len);
    let results: Vec<Option<std::io::Result<()>>> = buf.spare_capacity_mut()[..len]
        .par_chunks_mut(piece)
        .enumerate()
        .map(|(i, chunk)| read_exact_at_uninit(file, chunk, offset + (i * piece) as u64))
        .collect();
    for r in results {
        match r? {
            Ok(()) => {}
            Err(e) => return Some(Err(e)),
        }
    }
    // SAFETY: every piece's read returned Ok, so all `len` bytes of the
    // spare capacity were written.
    unsafe { buf.set_len(len) };
    Some(Ok(buf))
}

/// [`read_exact_at`] into possibly-uninitialized memory. On `Some(Ok(()))`
/// every byte of `buf` has been written.
pub fn read_exact_at_uninit(
    file: &File,
    buf: &mut [MaybeUninit<u8>],
    offset: u64,
) -> Option<std::io::Result<()>> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        let mut done = 0usize;
        while done < buf.len() {
            let rest = &mut buf[done..];
            // Linux caps one read at 0x7ffff000 bytes; ask for no more.
            let want = rest.len().min(0x7fff_f000);
            // `pread64` on Linux so offsets past 2 GiB work even where
            // `off_t` is 32-bit (32-bit glibc without large-file support).
            #[cfg(target_os = "linux")]
            let n = {
                let Ok(off) = libc::off64_t::try_from(offset + done as u64) else {
                    return Some(Err(std::io::Error::from(std::io::ErrorKind::InvalidInput)));
                };
                // SAFETY: `rest` is a valid, writable region of `want` bytes;
                // pread64 only writes into it and never reads it, so its
                // being uninitialized is fine.
                unsafe { libc::pread64(fd, rest.as_mut_ptr().cast(), want, off) }
            };
            #[cfg(not(target_os = "linux"))]
            let n = {
                let Ok(off) = libc::off_t::try_from(offset + done as u64) else {
                    return Some(Err(std::io::Error::from(std::io::ErrorKind::InvalidInput)));
                };
                // SAFETY: as above, for `pread`.
                unsafe { libc::pread(fd, rest.as_mut_ptr().cast(), want, off) }
            };
            match n {
                0 => return Some(Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof))),
                n if n < 0 => {
                    let e = std::io::Error::last_os_error();
                    if e.kind() != std::io::ErrorKind::Interrupted {
                        return Some(Err(e));
                    }
                }
                n => done += n as usize,
            }
        }
        Some(Ok(()))
    }
    #[cfg(not(unix))]
    {
        // No uninit-aware positional read here: initialize, then delegate.
        for b in buf.iter_mut() {
            b.write(0);
        }
        // SAFETY: every element was just initialized; MaybeUninit<u8> and u8
        // share layout.
        let init = unsafe { &mut *(buf as *mut [MaybeUninit<u8>] as *mut [u8]) };
        read_exact_at(file, init, offset)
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

    #[test]
    fn read_vec_at_matches_read_exact_at() {
        use super::read_vec_at;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&data)
            .unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let got = read_vec_at(&file, 123_457, 4_321).unwrap().unwrap();
        assert_eq!(got, &data[4_321..4_321 + 123_457]);
        assert!(read_vec_at(&file, 0, 0).unwrap().unwrap().is_empty());
        for piece in [4096, 10_000, 1 << 20] {
            let par = super::read_vec_at_parallel(&file, 123_457, 4_321, piece)
                .unwrap()
                .unwrap();
            assert_eq!(par, got, "piece={piece}");
        }
        assert!(matches!(
            super::read_vec_at_parallel(&file, 100_000, 250_000, 4096),
            Some(Err(_))
        ));
        assert!(
            matches!(read_vec_at(&file, 10, 299_995), Some(Err(_))),
            "a range past the end is an error, not a short read"
        );
    }
}
