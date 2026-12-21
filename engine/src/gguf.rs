//! Reading a GGUF file (version 3), including one split into several shards.
//!
//! Only the header is read here: the metadata and the list of tensors with
//! their absolute position within their shard. The weights themselves stay on
//! disk.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

/// A metadata value.
#[derive(Debug, Clone)]
pub enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    A(Vec<Val>),
}

impl Val {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Val::U(v) => Some(v),
            Val::I(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Val::U(v) => Some(v as i64),
            Val::I(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Val::F(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Val::S(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Val]> {
        match self {
            Val::A(a) => Some(a),
            _ => None,
        }
    }
}

/// Storage format of a tensor: name, size of a block in bytes, weights per block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kind {
    pub id: u32,
    pub name: &'static str,
    pub block_bytes: u64,
    pub block_items: u64,
}

const KINDS: &[Kind] = &[
    Kind { id: 0, name: "F32", block_bytes: 4, block_items: 1 },
    Kind { id: 1, name: "F16", block_bytes: 2, block_items: 1 },
    Kind { id: 2, name: "Q4_0", block_bytes: 18, block_items: 32 },
    Kind { id: 8, name: "Q8_0", block_bytes: 34, block_items: 32 },
    Kind { id: 12, name: "Q4_K", block_bytes: 144, block_items: 256 },
    Kind { id: 13, name: "Q5_K", block_bytes: 176, block_items: 256 },
    Kind { id: 14, name: "Q6_K", block_bytes: 210, block_items: 256 },
    Kind { id: 20, name: "IQ4_NL", block_bytes: 18, block_items: 32 },
    Kind { id: 23, name: "IQ4_XS", block_bytes: 136, block_items: 256 },
    Kind { id: 24, name: "I8", block_bytes: 1, block_items: 1 },
    Kind { id: 25, name: "I16", block_bytes: 2, block_items: 1 },
    Kind { id: 26, name: "I32", block_bytes: 4, block_items: 1 },
    Kind { id: 27, name: "I64", block_bytes: 8, block_items: 1 },
    Kind { id: 28, name: "F64", block_bytes: 8, block_items: 1 },
    Kind { id: 30, name: "BF16", block_bytes: 2, block_items: 1 },
    Kind { id: 39, name: "MXFP4", block_bytes: 17, block_items: 32 },
];

/// A tensor: where it is, not what it contains.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    /// Dimensions in file order (the first varies fastest).
    pub dims: Vec<u64>,
    pub kind: Kind,
    /// Shard number, starting from 0.
    pub file: usize,
    /// Absolute position of the first byte within that shard.
    pub offset: u64,
}

impl Tensor {
    pub fn items(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn bytes(&self) -> u64 {
        self.items() / self.kind.block_items * self.kind.block_bytes
    }
}

pub struct Gguf {
    pub files: Vec<PathBuf>,
    pub meta: BTreeMap<String, Val>,
    pub tensors: Vec<Tensor>,
    /// Metadata of the MTP module's file, if attached (`attach`); empty otherwise.
    pub side: BTreeMap<String, Val>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Sequential reader that knows its position.
struct Cur<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Cur<R> {
    fn bytes(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b)?;
        self.pos += n as u64;
        Ok(b)
    }
    fn arr<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > 1 << 24 {
            return Err(bad(format!("string of {n} bytes: corrupted file?")));
        }
        // Not all vocabulary tokens are valid UTF-8.
        Ok(String::from_utf8_lossy(&self.bytes(n as usize)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> io::Result<Val> {
        Ok(match ty {
            0 => Val::U(self.arr::<1>()?[0] as u64),
            1 => Val::I(self.arr::<1>()?[0] as i8 as i64),
            2 => Val::U(u16::from_le_bytes(self.arr()?) as u64),
            3 => Val::I(i16::from_le_bytes(self.arr()?) as i64),
            4 => Val::U(self.u32()? as u64),
            5 => Val::I(i32::from_le_bytes(self.arr()?) as i64),
            6 => Val::F(f32::from_le_bytes(self.arr()?) as f64),
            7 => Val::B(self.arr::<1>()?[0] != 0),
            8 => Val::S(self.string()?),
            9 => {
                let item = self.u32()?;
                let n = self.u64()?;
                if item == 9 || n > 1 << 28 {
                    return Err(bad("unsupported array"));
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(item)?);
                }
                Val::A(v)
            }
            10 => Val::U(self.u64()?),
            11 => Val::I(i64::from_le_bytes(self.arr()?)),
            12 => Val::F(f64::from_le_bytes(self.arr()?)),
            _ => return Err(bad(format!("unknown metadata type: {ty}"))),
        })
    }
}

/// Reads the header of a shard and adds its tensors to `tensors`.
fn read_piece(path: &Path, file: usize, tensors: &mut Vec<Tensor>) -> io::Result<BTreeMap<String, Val>> {
    let mut c = Cur { r: BufReader::with_capacity(1 << 20, File::open(path)?), pos: 0 };
    if &c.arr::<4>()? != b"GGUF" {
        return Err(bad(format!("{} is not a GGUF file", path.display())));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(bad(format!("GGUF version {version}: only version 3 is read")));
    }
    let n_tensors = c.u64()?;
    let n_meta = c.u64()?;

    let mut meta = BTreeMap::new();
    for _ in 0..n_meta {
        let key = c.string()?;
        let ty = c.u32()?;
        meta.insert(key, c.value(ty)?);
    }

    let first = tensors.len();
    for _ in 0..n_tensors {
        let name = c.string()?;
        let n_dims = c.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(c.u64()?);
        }
        let id = c.u32()?;
        let kind = *KINDS
            .iter()
            .find(|k| k.id == id)
            .ok_or_else(|| bad(format!("unsupported tensor format {id} ({name})")))?;
        let offset = c.u64()?;
        // some files write every tensor with four sizes, the unused ones at 1: they are dropped
        while dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
        }
        tensors.push(Tensor { name, dims, kind, file, offset });
    }

    // Positions are relative to the start of the data area, itself aligned.
    let align = meta.get("general.alignment").and_then(Val::as_u64).unwrap_or(32);
    let data_start = c.pos.div_ceil(align) * align;
    for t in &mut tensors[first..] {
        t.offset += data_start;
    }
    Ok(meta)
}

impl Gguf {
    /// Opens a model from its first shard (or its single file).
    pub fn open(first: &Path) -> io::Result<Gguf> {
        let mut tensors = Vec::new();
        let meta = read_piece(first, 0, &mut tensors)?;
        let mut files = vec![first.to_path_buf()];

        let count = meta.get("split.count").and_then(Val::as_u64).unwrap_or(1);
        if count > 1 {
            let name = first.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let tag = format!("-00001-of-{count:05}");
            if !name.contains(&tag) {
                return Err(bad(format!("model in {count} shards: open the '{tag}' file")));
            }
            for i in 2..=count {
                let path = first.with_file_name(name.replace(&tag, &format!("-{i:05}-of-{count:05}")));
                read_piece(&path, (i - 1) as usize, &mut tensors)?;
                files.push(path);
            }
        }
        Ok(Gguf { files, meta, tensors, side: BTreeMap::new() })
    }

    /// Attaches the MTP module's file: its tensors are added to those of the model, except those
    /// the model already has (the token table and the output, which it has in higher precision).
    pub fn attach(&mut self, path: &Path) -> io::Result<()> {
        let mut extra = Vec::new();
        self.side = read_piece(path, self.files.len(), &mut extra)?;
        extra.retain(|t| !self.tensors.iter().any(|have| have.name == t.name));
        self.tensors.extend(extra);
        self.files.push(path.to_path_buf());
        Ok(())
    }

    pub fn str(&self, key: &str) -> io::Result<&str> {
        self.meta.get(key).and_then(Val::as_str).ok_or_else(|| bad(format!("missing metadata: {key}")))
    }
    pub fn u64(&self, key: &str) -> io::Result<u64> {
        self.meta.get(key).and_then(Val::as_u64).ok_or_else(|| bad(format!("missing metadata: {key}")))
    }
    pub fn arr(&self, key: &str) -> io::Result<&[Val]> {
        self.meta.get(key).and_then(Val::as_arr).ok_or_else(|| bad(format!("missing metadata: {key}")))
    }
}
