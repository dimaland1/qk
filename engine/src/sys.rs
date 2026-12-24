//! What differs from one system to the other when reading and writing files: opening a file
//! past the system's file cache, and reading or writing at a position without moving a shared
//! cursor. Windows and Linux each have their own calls; the rest of the engine sees these three
//! functions only. (Sound has its own system calls, in `audio`.)

use std::fs::File;
use std::io;
use std::path::Path;

/// Opens a file for reading past the system's file cache (direct I/O). Offsets, sizes and
/// buffer addresses must then be multiples of a sector (`weights::SECTOR`).
#[cfg(windows)]
pub fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)
}

/// Opens a file for reading past the system's file cache (direct I/O, `O_DIRECT`). Offsets,
/// sizes and buffer addresses must then be multiples of a sector (`weights::SECTOR`).
///
/// Some file systems refuse direct I/O (a Windows drive seen from WSL, a memory disk): the
/// file is then opened the ordinary way, through the file cache, and the engine says so once.
/// The answers are the same; what changes is where the memory is counted — the cache then
/// holds parts of the model outside the engine's own counters.
#[cfg(target_os = "linux")]
pub fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    const O_DIRECT: i32 = 0o40000;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    const O_DIRECT: i32 = 0o200000;
    const EINVAL: i32 = 22;
    static SAID: AtomicBool = AtomicBool::new(false);
    match std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
        Err(e) if e.raw_os_error() == Some(EINVAL) => {
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!("note: this file system refuses direct reads; reading {} through the system's file cache", path.display());
            }
            File::open(path)
        }
        other => other,
    }
}

/// On the other systems there is no direct I/O here: the file goes through the file cache.
#[cfg(not(any(windows, target_os = "linux")))]
pub fn open_direct(path: &Path) -> io::Result<File> {
    File::open(path)
}

/// Reads into `buf` from position `at`, without moving a cursor. Returns the number of bytes read.
#[cfg(windows)]
pub fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, at)
}

/// Reads into `buf` from position `at`, without moving a cursor. Returns the number of bytes read.
#[cfg(unix)]
pub fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, at)
}

/// Writes `buf` at position `at`, without moving a cursor. Returns the number of bytes written.
#[cfg(windows)]
pub fn write_at(file: &File, buf: &[u8], at: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_write(file, buf, at)
}

/// Writes `buf` at position `at`, without moving a cursor. Returns the number of bytes written.
#[cfg(unix)]
pub fn write_at(file: &File, buf: &[u8], at: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::write_at(file, buf, at)
}
