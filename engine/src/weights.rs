//! Reading the weights from disk and decoding them into floating-point numbers.
//!
//! Phase 2: everything is read directly from the SSD, bypassing the Windows file cache —
//! otherwise the cache would hold the model in memory in our place, outside our
//! counters. Only `BlockReader` touches the system.

use crate::calc::{Mat, Q4K};
use crate::gguf::{Gguf, Tensor};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Physical sector size of the SSD. With direct I/O, the file offset, the
/// read size and the buffer address must be multiples of it.
pub const SECTOR: usize = 4096;

/// Number of reads in flight at once (the SSD was measured with 16).
pub const LANES: usize = 16;

/// A buffer whose first byte is aligned to a sector.
pub struct Buf {
    raw: Vec<u8>,
    at: usize,
    len: usize,
}

impl Buf {
    pub fn new(len: usize) -> Buf {
        let raw = vec![0u8; len + SECTOR];
        let at = (SECTOR - raw.as_ptr() as usize % SECTOR) % SECTOR;
        Buf { raw, at, len }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.raw[self.at..self.at + self.len]
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.raw[self.at..self.at + self.len]
    }
}

/// The only point of contact with the system for reading weights: a Linux port
/// only touches this. Files are opened with direct I/O, Windows keeps nothing in cache.
/// Each lane has its own file handles: on a shared handle, Windows would
/// serialize the reads.
pub struct BlockReader {
    lanes: Vec<Mutex<Vec<File>>>,
    next: AtomicUsize,
}

impl BlockReader {
    pub fn open(paths: &[PathBuf]) -> io::Result<BlockReader> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        let open = |p: &PathBuf| std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(p);
        let lanes = (0..LANES).map(|_| Ok(Mutex::new(paths.iter().map(open).collect::<io::Result<_>>()?))).collect::<io::Result<_>>()?;
        Ok(BlockReader { lanes, next: AtomicUsize::new(0) })
    }

    /// Fills `buf` (aligned, size a multiple of a sector) from `offset` (a multiple of a
    /// sector). Returns the number of bytes read: fewer than requested only at end of file.
    pub fn read(&self, file: usize, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::windows::fs::FileExt;
        let lane = self.lanes[self.next.fetch_add(1, Ordering::Relaxed) % LANES].lock().unwrap();
        let mut done = 0;
        while done < buf.len() {
            let n = lane[file].seek_read(&mut buf[done..], offset + done as u64)?;
            done += n;
            if n == 0 || n % SECTOR != 0 {
                break;
            }
        }
        Ok(done)
    }
}

/// Number of chunks read concurrently for an expert matrix. Measured on December 18: 1, 2
/// or 4 give the same wait; the SSD is at its throughput as soon as the three matrices are read together.
const EXPERT_SPLIT: usize = 1;

/// An expert chunk to read from the SSD: where it is, and where to put it.
pub struct Piece<'a> {
    file: usize,
    offset: u64,
    /// Bytes that must have been read for the chunk to be complete.
    need: usize,
    into: Mutex<&'a mut [u8]>,
}

/// The three matrices of an expert, in the order the computation uses them.
const EXPERT_PARTS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

/// An expert as it is in the file (Q4_K, 4.5 bits per weight): this is the form the cache
/// keeps it in. Each matrix is read as a single block, widened to whole
/// sectors; `skew` is the position of its first byte in the buffer.
pub struct Expert {
    parts: [Buf; 3],
    skew: [usize; 3],
    len: [usize; 3],
    cols: [usize; 3],
    /// True: Q4_0 format (the MTP module's experts) instead of Q4_K. Same size.
    plain: bool,
}

impl Expert {
    /// `bytes`: size of one matrix in the file.
    pub fn new(bytes: usize) -> Expert {
        let span = bytes.next_multiple_of(SECTOR) + SECTOR;
        Expert { parts: [Buf::new(span), Buf::new(span), Buf::new(span)], skew: [0; 3], len: [0; 3], cols: [0; 3], plain: false }
    }

    /// Memory taken by an expert in the cache, for a matrix of `bytes` bytes.
    pub fn footprint(bytes: usize) -> usize {
        3 * (bytes.next_multiple_of(SECTOR) + 2 * SECTOR)
    }

    /// Matrix `i`: 0 and 1 for the two input projections, 2 for the output projection.
    pub fn part(&self, i: usize) -> Q4K<'_> {
        Q4K { cols: self.cols[i], raw: &self.parts[i].bytes()[self.skew[i]..self.skew[i] + self.len[i]], plain: self.plain }
    }
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Non-linear table of the IQ4_NL format (ggml-common.h, `kvalues_iq4nl`).
const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IEEE 16-bit float → 32-bit.
pub fn f16(bits: u16) -> f32 {
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = (bits >> 10 & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    f32::from_bits(match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // denormal number: normalize it
            let shift = frac.leading_zeros() - 21;
            sign | (113 - shift) << 23 | (frac << shift & 0x3FF) << 13
        }
        (31, _) => sign | 0x7F80_0000 | frac << 13,
        _ => sign | (exp + 112) << 23 | frac << 13,
    })
}

/// Decodes raw blocks into floats. `out.len()` must be a multiple of the block size.
pub fn decode(kind: &str, raw: &[u8], out: &mut [f32]) -> io::Result<()> {
    let half = |b: &[u8]| f16(u16::from_le_bytes([b[0], b[1]]));
    match kind {
        "F32" => {
            for (o, b) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        "F16" => {
            for (o, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = half(b);
            }
        }
        "BF16" => {
            for (o, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        // 32 weights: a 16-bit scale, then 32 signed 8-bit integers.
        "Q8_0" => {
            for (o, b) in out.chunks_exact_mut(32).zip(raw.chunks_exact(34)) {
                let d = half(b);
                for (x, &q) in o.iter_mut().zip(&b[2..]) {
                    *x = d * q as i8 as f32;
                }
            }
        }
        // 32 weights: one scale, then 16 bytes; the low nibbles give the first 16
        // weights, the high ones the next 16, through the IQ4NL table.
        "Q4_0" => {
            for (o, b) in out.chunks_exact_mut(32).zip(raw.chunks_exact(18)) {
                let d = half(b);
                for (j, &q) in b[2..].iter().enumerate() {
                    o[j] = d * ((q & 0xF) as i32 - 8) as f32;
                    o[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
                }
            }
        }
        "IQ4_NL" => {
            for (o, b) in out.chunks_exact_mut(32).zip(raw.chunks_exact(18)) {
                let d = half(b);
                for (j, &q) in b[2..].iter().enumerate() {
                    o[j] = d * IQ4NL[(q & 0xF) as usize] as f32;
                    o[j + 16] = d * IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        _ => return Err(bad(format!("format {kind}: decoding not written yet"))),
    }
    Ok(())
}

pub struct WeightStore {
    pub g: Gguf,
    disk: BlockReader,
}

impl WeightStore {
    /// `side`: the MTP module's file, if it must be attached.
    pub fn open(first: &Path, side: Option<&Path>) -> io::Result<WeightStore> {
        let mut g = Gguf::open(first)?;
        if let Some(side) = side {
            g.attach(side)?;
        }
        let disk = BlockReader::open(&g.files)?;
        Ok(WeightStore { g, disk })
    }

    pub fn tensor(&self, name: &str) -> io::Result<&Tensor> {
        self.g.tensors.iter().find(|t| t.name == name).ok_or_else(|| bad(format!("missing tensor: {name}")))
    }

    /// Reads `len` bytes at `offset` into `buf`. The file aligns its tensors on 32 bytes, and
    /// direct I/O wants whole sectors: so we read from the preceding sector to the following
    /// one. Returns the position of the first requested byte in `buf`.
    fn read_wide(&self, file: usize, offset: u64, len: usize, buf: &mut Buf) -> io::Result<usize> {
        let skew = (offset % SECTOR as u64) as usize;
        let span = (skew + len).next_multiple_of(SECTOR);
        let got = self.disk.read(file, offset - skew as u64, &mut buf.bytes_mut()[..span])?;
        if got < skew + len {
            return Err(bad("unexpected end of file"));
        }
        Ok(skew)
    }

    /// The bytes of a whole tensor, passed to `f` in chunks of a whole number of blocks:
    /// a large tensor is never held in memory twice.
    fn pieces(&self, t: &Tensor, mut f: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        let block = t.kind.block_bytes as usize;
        let len = t.bytes() as usize;
        let step = ((16 << 20) / block * block).min(len).max(block);
        let mut buf = Buf::new(step.next_multiple_of(SECTOR) + SECTOR);
        let mut at = 0;
        while at < len {
            let n = step.min(len - at);
            let skew = self.read_wide(t.file, t.offset + at as u64, n, &mut buf)?;
            f(&buf.bytes()[skew..skew + n])?;
            at += n;
        }
        Ok(())
    }

    /// A whole tensor, decoded to floats.
    pub fn vec(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let mut out = vec![0f32; t.items() as usize];
        let mut at = 0;
        self.pieces(t, |raw| {
            let items = raw.len() / t.kind.block_bytes as usize * t.kind.block_items as usize;
            at += items;
            decode(t.kind.name, raw, &mut out[at - items..at])
        })?;
        Ok(out)
    }

    /// A weight matrix [inputs × outputs], ready for the product.
    pub fn mat(&self, name: &str) -> io::Result<Mat> {
        let t = self.tensor(name)?;
        let mut m = Mat::empty(t.kind.name, t.dims[0] as usize, t.bytes() as usize)?;
        self.pieces(t, |raw| {
            m.push(raw);
            Ok(())
        })?;
        Ok(m)
    }

    /// Size in the file of one expert matrix (they are all the same).
    pub fn expert_bytes(&self) -> io::Result<usize> {
        let t = self.tensor(&format!("blk.0.{}.weight", EXPERT_PARTS[0]))?;
        Ok((t.bytes() / t.dims[2]) as usize)
    }

    /// Prepares the read of the three matrices of expert `e` in layer `il`, each taken
    /// as one block from a tensor [inputs × outputs × experts]: adds to `plan` the chunks to
    /// read (`fetch`). Each matrix is split into `EXPERT_SPLIT` chunks, read at the same time.
    pub fn expert<'a>(&self, il: usize, e: usize, into: &'a mut Expert, plan: &mut Vec<Piece<'a>>) -> io::Result<()> {
        let Expert { parts, skew, len, cols, plain } = into;
        for (i, (what, buf)) in EXPERT_PARTS.iter().zip(parts).enumerate() {
            let t = self.tensor(&format!("blk.{il}.{what}.weight"))?;
            if !matches!(t.kind.name, "Q4_K" | "Q4_0") || t.dims.len() != 3 || e as u64 >= t.dims[2] {
                return Err(bad(format!("{}: Q4_K or Q4_0 experts expected", t.name)));
            }
            *plain = t.kind.name == "Q4_0";
            let per = t.bytes() / t.dims[2];
            let offset = t.offset + e as u64 * per;
            skew[i] = (offset % SECTOR as u64) as usize;
            len[i] = per as usize;
            cols[i] = t.dims[0] as usize;
            let span = (skew[i] + len[i]).next_multiple_of(SECTOR);
            let step = span.div_ceil(EXPERT_SPLIT).next_multiple_of(SECTOR);
            // The last sector may extend past the end of the file: only the bytes of the matrix count.
            let (start, mut wanted) = (offset - skew[i] as u64, skew[i] + len[i]);
            for (k, piece) in buf.bytes_mut()[..span].chunks_mut(step).enumerate() {
                let need = piece.len().min(wanted);
                wanted -= need;
                plan.push(Piece { file: t.file, offset: start + (k * step) as u64, need, into: Mutex::new(piece) });
            }
        }
        Ok(())
    }

    /// Reads a chunk prepared by `expert`.
    pub fn fetch(&self, piece: &Piece) -> io::Result<()> {
        let mut into = piece.into.lock().unwrap();
        if self.disk.read(piece.file, piece.offset, &mut into)? < piece.need {
            return Err(bad("unexpected end of file"));
        }
        Ok(())
    }

    /// Decodes `rows.len()` rows of a tensor [columns, rows]: one row per requested index.
    pub fn rows(&self, name: &str, rows: &[u64]) -> io::Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let (cols, n_rows) = match t.dims[..] {
            [c, r] => (c as usize, r),
            _ => return Err(bad(format!("{name}: 2-dimensional tensor expected"))),
        };
        let row_bytes = cols / t.kind.block_items as usize * t.kind.block_bytes as usize;
        let mut buf = Buf::new(row_bytes.next_multiple_of(SECTOR) + SECTOR);
        let mut out = vec![0f32; cols * rows.len()];
        for (o, &r) in out.chunks_exact_mut(cols).zip(rows) {
            if r >= n_rows {
                return Err(bad(format!("{name}: row {r} outside the tensor")));
            }
            let skew = self.read_wide(t.file, t.offset + r * row_bytes as u64, row_bytes, &mut buf)?;
            decode(t.kind.name, &buf.bytes()[skew..skew + row_bytes], o)?;
        }
        Ok(out)
    }
}
