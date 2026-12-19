//! Saved reads. An agent opens every conversation with the same long text: its instructions
//! and the description of its tools, over ten thousand tokens. Processing it takes minutes;
//! doing it again for every new conversation, or at every engine launch, would be wasted time.
//!
//! While the engine reads a long conversation opening for the first time, it therefore writes to disk
//! the state of its memory at a few places in the text: the checkpoints. When a new
//! conversation starts with the same tokens, it reloads the furthest checkpoint and reads only
//! the rest. The reloaded state is, bit for bit, what a full read would have left behind:
//! the answer is the same.
//!
//! One file per read, in the `--saved` directory. It is self-contained:
//!
//! ```text
//! "QKL1", model fingerprint (8 bytes)
//! blocks: kind, position, layer (4 bytes each), size (8 bytes), contents
//!     1  the memory of one layer at a checkpoint: 4 arrays of numbers, 3 lengths
//!     2  the end of a checkpoint: residuals and pending tokens of the MTP module, "result_norm"
//!     3  what only grows within a layer (keys, values, block keys), in full
//!     4  the tokens read
//! block table, its position (8 bytes), "QKLF"
//! ```

use crate::model::{LayerState, Memory, Model, Note};
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Directory of the saved reads; empty: nothing is saved or resumed.
pub static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();

/// One checkpoint every so many tokens, in addition to those the conversation designates.
pub const EVERY: usize = 1024;
/// Below this many tokens to read, the read is not saved: reading it again is cheap. The
/// threshold is low enough to also save the small requests an agent repeats in every
/// conversation (giving the conversation a title: 500 tokens of instructions).
pub const WORTH: usize = 400;
/// A resume that has to re-read at least this many already-saved tokens (the checkpoint was far
/// before the place where the text changes) saves a new checkpoint at that place.
pub const LOST: usize = 256;
/// Disk space the saved reads may use. Beyond that, the oldest
/// are deleted.
const MOST: u64 = 6 << 30;
/// Change whenever the engine's computation changes by a single bit: files written before
/// are then no longer resumed.
const VERSION: u64 = 1;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn dir() -> Option<&'static Path> {
    DIR.get().and_then(|d| d.as_deref())
}

/// The model fingerprint: name and size of each of its files (MTP module included),
/// and the computation version. A saved read is only valid for the same model.
fn identity(m: &Model) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ VERSION;
    let mut eat = |bytes: &[u8]| bytes.iter().for_each(|&b| h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    for f in &m.store.g.files {
        eat(f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default().as_bytes());
        eat(&std::fs::metadata(f).map(|d| d.len()).unwrap_or(0).to_le_bytes());
    }
    h
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers (f32, u32), read as their bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn put<T: Copy>(out: &mut Vec<u8>, v: &[T]) {
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes_of(v));
}

/// A block of the file: kind, position, layer, content offset, size.
#[derive(Clone, Copy)]
struct Entry {
    kind: u32,
    at: u32,
    il: u32,
    pos: u64,
    len: u64,
}

/// A read being written to disk.
pub struct Recorder {
    file: BufWriter<File>,
    tmp: PathBuf,
    path: PathBuf,
    pos: u64,
    entries: Vec<Entry>,
    points: usize,
    failed: Option<io::Error>,
}

impl Recorder {
    /// Starts saving a read. Does nothing if no directory is given.
    pub fn open(m: &Model) -> Option<Recorder> {
        let dir = dir()?;
        let made = (|| {
            std::fs::create_dir_all(dir)?;
            // leftovers of a write cut short (engine stopped in the middle of a read)
            for old in std::fs::read_dir(dir)?.filter_map(|e| e.ok()).filter(|e| e.path().extension().is_some_and(|x| x == "tmp")) {
                if old.metadata().and_then(|d| d.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|age| age.as_secs() > 3600)) {
                    let _ = std::fs::remove_file(old.path());
                }
            }
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
            let path = dir.join(format!("read-{stamp}.qkl"));
            let tmp = path.with_extension("tmp");
            let mut file = BufWriter::with_capacity(4 << 20, File::create(&tmp)?);
            file.write_all(b"QKL1")?;
            file.write_all(&identity(m).to_le_bytes())?;
            Ok::<_, io::Error>(Recorder { file, tmp, path, pos: 12, entries: Vec::new(), points: 0, failed: None })
        })();
        made.map_err(|e| eprintln!("read not saved: {e}")).ok()
    }

    fn append(&mut self, kind: u32, at: usize, il: usize, parts: &[&[u8]]) {
        if self.failed.is_some() {
            return;
        }
        let len: u64 = parts.iter().map(|p| p.len() as u64).sum();
        let mut head = Vec::with_capacity(20);
        for n in [kind, at as u32, il as u32] {
            head.extend_from_slice(&n.to_le_bytes());
        }
        head.extend_from_slice(&len.to_le_bytes());
        let done = self.file.write_all(&head).and_then(|_| parts.iter().try_for_each(|p| self.file.write_all(p)));
        self.entries.push(Entry { kind, at: at as u32, il: il as u32, pos: self.pos + 20, len });
        self.pos += 20 + len;
        self.failed = done.err();
    }

    /// Records what the read yields at a checkpoint. `base`: the tokens read before it.
    pub fn note(&mut self, base: usize, note: Note) {
        match note {
            Note::Layer(at, il, c) => {
                let (fixed, grown) = c.parts();
                let mut small = Vec::new();
                for g in grown {
                    small.extend_from_slice(&(g.len() as u64).to_le_bytes());
                }
                let lens: Vec<[u8; 8]> = fixed.iter().map(|v| (v.len() as u64).to_le_bytes()).collect();
                let mut parts: Vec<&[u8]> = Vec::new();
                for (v, len) in fixed.iter().zip(&lens) {
                    parts.push(len);
                    parts.push(bytes_of(v));
                }
                parts.push(&small);
                self.append(1, base + at, il, &parts);
            }
            Note::End(at, h, wait, last) => {
                let mut all = Vec::new();
                put(&mut all, h);
                put(&mut all, wait);
                put(&mut all, last);
                self.append(2, base + at, 0, &[&all]);
                self.points += 1;
            }
        }
    }

    /// Finishes the file: what grows in each layer, the tokens, the table. The oldest
    /// reads are deleted if space runs out. Returns what was kept: checkpoints, bytes.
    pub fn close(mut self, mem: &Memory) -> io::Result<(usize, u64)> {
        for (il, c) in mem.layers().iter().enumerate() {
            let (_, grown) = c.parts();
            let lens: Vec<[u8; 8]> = grown.iter().map(|v| (v.len() as u64).to_le_bytes()).collect();
            let mut parts: Vec<&[u8]> = Vec::new();
            for (v, len) in grown.iter().zip(&lens) {
                parts.push(len);
                parts.push(bytes_of(v));
            }
            self.append(3, 0, il, &parts);
        }
        let mut words = Vec::new();
        put(&mut words, &mem.tokens);
        self.append(4, 0, 0, &[&words]);
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        let table = self.pos;
        self.file.write_all(&(self.entries.len() as u64).to_le_bytes())?;
        for b in &self.entries {
            for n in [b.kind, b.at, b.il] {
                self.file.write_all(&n.to_le_bytes())?;
            }
            self.file.write_all(&b.pos.to_le_bytes())?;
            self.file.write_all(&b.len.to_le_bytes())?;
        }
        self.file.write_all(&table.to_le_bytes())?;
        self.file.write_all(b"QKLF")?;
        self.file.flush()?;
        let size = table + 8 + self.entries.len() as u64 * 28 + 12;
        std::fs::rename(&self.tmp, &self.path)?;
        prune(&self.path);
        Ok((self.points, size))
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // an interrupted read leaves nothing; after `close`, this file no longer exists
        let _ = std::fs::remove_file(&self.tmp);
    }
}

/// The saved reads in the directory, from newest to oldest, with their size.
fn kept() -> Vec<(PathBuf, std::time::SystemTime, u64)> {
    let Some(dir) = dir() else { return Vec::new() };
    let Ok(list) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut files: Vec<_> = list
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "qkl"))
        .filter_map(|e| e.metadata().ok().and_then(|d| Some((e.path(), d.modified().ok()?, d.len()))))
        .collect();
    files.sort_by(|a, b| b.1.cmp(&a.1));
    files
}

/// Removes the oldest reads while the directory exceeds its limit; `new` stays.
fn prune(new: &Path) {
    let mut total = 0;
    for (path, _, size) in kept() {
        total += size;
        if total > MOST && path != new {
            let _ = std::fs::remove_file(&path);
            total -= size;
        }
    }
}

fn read_u64(f: &mut File) -> io::Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Reads the first `keep` numbers of an array (all if `keep` is empty) and skips the rest.
fn read_vec<T: Copy + Default>(f: &mut File, keep: Option<usize>) -> io::Result<Vec<T>> {
    let len = read_u64(f)? as usize;
    let n = keep.unwrap_or(len);
    if n > len {
        return Err(bad("saved read: array shorter than expected"));
    }
    let mut v = vec![T::default(); n];
    // SAFETY: plain numbers (f32, u32), filled from their bytes.
    f.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) })?;
    f.seek(SeekFrom::Current(((len - n) * std::mem::size_of::<T>()) as i64))?;
    Ok(v)
}

/// Opens a saved read of this model: its block table and its tokens.
fn open(m: &Model, path: &Path) -> io::Result<(File, Vec<Entry>, Vec<u32>)> {
    let mut f = File::open(path)?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head)?;
    if &head[..4] != b"QKL1" || head[4..] != identity(m).to_le_bytes() {
        return Err(bad("saved read made for another model"));
    }
    f.seek(SeekFrom::End(-12))?;
    let table = read_u64(&mut f)?;
    let mut end = [0u8; 4];
    f.read_exact(&mut end)?;
    if &end != b"QKLF" {
        return Err(bad("incomplete saved read"));
    }
    f.seek(SeekFrom::Start(table))?;
    let n = read_u64(&mut f)? as usize;
    let mut raw = vec![0u8; n.min(1 << 20) * 28];
    f.read_exact(&mut raw)?;
    let num = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let entries: Vec<Entry> = raw
        .chunks_exact(28)
        .map(|b| Entry { kind: num(&b[..4]), at: num(&b[4..8]), il: num(&b[8..12]), pos: u64::from_le_bytes(b[12..20].try_into().unwrap()), len: u64::from_le_bytes(b[20..28].try_into().unwrap()) })
        .collect();
    let words = entries.iter().find(|b| b.kind == 4).ok_or_else(|| bad("saved read without its tokens"))?;
    f.seek(SeekFrom::Start(words.pos))?;
    let tokens = read_vec::<u32>(&mut f, None)?;
    Ok((f, entries, tokens))
}

/// Searches the saved reads for the furthest checkpoint within `prompt`. Returns the file,
/// the number of tokens already read at that checkpoint, and the number of tokens `prompt` shares
/// with that read (where it diverges).
pub fn find(m: &Model, prompt: &[u32]) -> Option<(PathBuf, usize, usize)> {
    let mut best: Option<(PathBuf, usize, usize)> = None;
    for (path, _, _) in kept() {
        let Ok((_, entries, tokens)) = open(m, &path) else { continue };
        let common = tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let at = entries.iter().filter(|b| b.kind == 2 && b.at as usize <= common).map(|b| b.at as usize).max().unwrap_or(0);
        if at > best.as_ref().map_or(0, |b| b.1) {
            best = Some((path, at, common));
        }
    }
    best
}

/// Reloads the memory as it was at checkpoint `at` of this read.
pub fn load(m: &Model, path: &Path, at: usize) -> io::Result<Memory> {
    let (mut f, entries, mut tokens) = open(m, path)?;
    tokens.truncate(at);
    let n_layers = m.n_layer + m.mtp.is_some() as usize;
    let mut layers = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        let find = |kind: u32, at: usize| entries.iter().find(|b| b.kind == kind && b.il as usize == il && b.at as usize == at).ok_or_else(|| bad("saved read: missing layer"));
        f.seek(SeekFrom::Start(find(1, at)?.pos))?;
        let fixed = [read_vec::<f32>(&mut f, None)?, read_vec(&mut f, None)?, read_vec(&mut f, None)?, read_vec(&mut f, None)?];
        let lens = [read_u64(&mut f)? as usize, read_u64(&mut f)? as usize, read_u64(&mut f)? as usize];
        f.seek(SeekFrom::Start(find(3, 0)?.pos))?;
        let grown = [read_vec::<f32>(&mut f, Some(lens[0]))?, read_vec(&mut f, Some(lens[1]))?, read_vec(&mut f, Some(lens[2]))?];
        layers.push(LayerState::rebuilt(fixed, grown));
    }
    let end = entries.iter().find(|b| b.kind == 2 && b.at as usize == at).ok_or_else(|| bad("saved read: missing checkpoint"))?;
    f.seek(SeekFrom::Start(end.pos))?;
    let (h, wait, last) = (read_vec::<f32>(&mut f, None)?, read_vec::<u32>(&mut f, None)?, read_vec::<f32>(&mut f, None)?);
    // it was just used: it becomes the most recent again
    if let Ok(file) = File::options().write(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
    Ok(Memory::rebuilt(tokens, last, h, wait, layers))
}
