//! The compute operations, in simple and exact form (phase 1).
//!
//! Key point: llama.cpp does not multiply quantized weights by exact
//! activations. It first rounds the activations into an integer format matched to the
//! weights, then does the product in integers. We reproduce those roundings here, otherwise the
//! results do not match — and that is also what the fast kernels will do.

use crate::kernels::{kernel, Packed, PACK, Q4K_BLOCK, SLOT};
use crate::weights::f16;
use std::collections::BTreeMap;
use std::io;
use std::sync::Mutex;
use std::time::Instant;

/// Bytes of weights the products have gone through since the start. A matrix counts once per
/// product, whatever the number of activation vectors it serves: it is what memory has to
/// deliver, not what the processor has to compute.
static WEIGHT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn weight_bytes() -> u64 {
    WEIGHT_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

fn went_through(bytes: usize) {
    WEIGHT_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Per-operation timers, filled only if `profile_on` was called (`qk bench`).
static PROFILE: Mutex<Option<BTreeMap<String, (f64, u64)>>> = Mutex::new(None);

pub fn profile_on() {
    *PROFILE.lock().unwrap() = Some(BTreeMap::new());
}

/// The timed operations: name, seconds, number of calls.
pub fn profile() -> Vec<(String, f64, u64)> {
    PROFILE.lock().unwrap().iter().flatten().map(|(k, v)| (k.clone(), v.0, v.1)).collect()
}

/// Runs `f`; if the timers are enabled, adds its duration under the name given by `key`.
pub fn timed<T>(key: impl FnOnce() -> String, f: impl FnOnce() -> T) -> T {
    if PROFILE.lock().unwrap().is_none() {
        return f();
    }
    let start = Instant::now();
    let out = f();
    let secs = start.elapsed().as_secs_f64();
    if let Some(p) = PROFILE.lock().unwrap().as_mut() {
        let e = p.entry(key()).or_default();
        *e = (e.0 + secs, e.1 + 1);
    }
    out
}

/// If the timers are enabled, adds under the name `key` the time elapsed since `*since`,
/// and resets `*since` to now: for timing the stages of a single function.
pub fn lap(key: &str, since: &mut Instant) {
    let now = Instant::now();
    if let Some(p) = PROFILE.lock().unwrap().as_mut() {
        let e = p.entry(key.to_string()).or_default();
        *e = (e.0 + (now - *since).as_secs_f64(), e.1 + 1);
    }
    *since = now;
}

/// A weight matrix [inputs × outputs] of the dense layers, stored in packs of 16 rows
/// (see `kernels.rs`). The extra rows of the last pack are zero.
pub struct Mat {
    cols: usize,
    rows: usize,
    /// Weights already received (`push`).
    filled: usize,
    /// True: the activations enter the product as they are. By default those meeting BF16
    /// weights are first rounded to 16 bits, as llama.cpp does (the models compared with it).
    exact: bool,
    /// True: the sums of the products are made in single precision (`single`).
    single: bool,
    w: Weights,
    /// The same weights on the graphics card, if the products are computed there (`to_card`).
    card: Option<crate::gpu::Dense>,
}

enum Weights {
    /// 32-bit floats.
    Float(Vec<f32>),
    /// "bf16": the high 16 bits of a float, kept as they are; activations are
    /// rounded to the same format before the product.
    Bf16(Vec<u16>),
    /// Q8_0: per block of 32 weights, a scale `d` (16-bit float) and 32 integers `q`.
    Q8 { d: Vec<u16>, q: Vec<i8> },
    /// Q4_0: as Q8_0, each integer (−8 … 7) kept on 4 bits, plus 8: two per byte, low half
    /// first, in the order of the Q8_0 layout. They are unfolded to one per byte a tile at a
    /// time, right before the Q8_0 kernel: the same products, half the memory to go through.
    Q4 { d: Vec<u16>, q: Vec<u8> },
}

/// Unfolds integers kept on 4 bits (`Weights::Q4`) to one per byte. An AVX-512 version was
/// tried and measured no faster on the voice: this loop is not what costs.
fn unfold(packed: &[u8], wide: &mut [i8]) {
    for (two, &b) in wide.chunks_exact_mut(2).zip(packed) {
        two[0] = (b & 0xF) as i8 - 8;
        two[1] = (b >> 4) as i8 - 8;
    }
}

/// Folds integers of −8 … 7 two per byte (`Weights::Q4`).
fn fold(wide: &[i8]) -> Vec<u8> {
    wide.chunks_exact(2).map(|two| (two[0] + 8) as u8 | ((two[1] + 8) as u8) << 4).collect()
}

/// An expert matrix read as is from the file, in one of the formats of `Packed`. The usual
/// one, Q4_K: per block of 256 weights, 144 bytes. Two 16-bit scales `d` and `dmin`; for each
/// of the 8 sub-blocks of 32 weights, a 6-bit multiplier `sc` and a 6-bit offset `mn`, packed
/// into 12 bytes; then each weight `q` on 4 bits. weight = d × sc × q − dmin × mn.
pub struct PackedMat<'a> {
    pub cols: usize,
    pub raw: &'a [u8],
    pub kind: Packed,
}

/// Activations rounded to Q8_K (`quantize_row_q8_K`), ready for a Q4_K product: per
/// block of 256, a scale and 256 integers; the largest value in the block becomes −127.
pub struct Q8K {
    d: Vec<f32>,
    /// The integers, the 8 sub-blocks of each block in `SLOT` order.
    q: Vec<i8>,
    /// The sum of each sub-block of 32 integers, in natural order.
    sums: Vec<i16>,
}

impl Q8K {
    /// The scales, the integers (sub-blocks in `SLOT` order) and the sums of the sub-blocks.
    pub fn parts(&self) -> (&[f32], &[i8], &[i16]) {
        (&self.d, &self.q, &self.sums)
    }

    pub fn of(v: &[f32]) -> Q8K {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            return unsafe { Self::of_avx2(v) };
        }
        Self::of_plain(v)
    }

    /// The same code, compiled for the processors that round in one instruction (elsewhere each
    /// rounding is a call): same operations, same bits.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn of_avx2(v: &[f32]) -> Q8K {
        Self::of_plain(v)
    }

    #[inline(always)]
    fn of_plain(v: &[f32]) -> Q8K {
        let nb = v.len() / 256;
        let (mut d, mut q, mut sums) = (Vec::with_capacity(nb), vec![0i8; v.len()], Vec::with_capacity(nb * 8));
        for (k, b) in v.chunks_exact(256).enumerate() {
            let top = b.iter().fold(0f32, |m, &a| if a.abs() > m.abs() { a } else { m });
            let iscale = if top != 0.0 { -127.0 / top } else { 0.0 };
            for (j, sub) in b.chunks_exact(32).enumerate() {
                let mut sum = 0i32;
                for (o, &a) in q[k * 256 + SLOT[j] * 32..][..32].iter_mut().zip(sub) {
                    let r = ((iscale * a).round_ties_even() as i32).min(127);
                    *o = r as i8;
                    sum += r;
                }
                sums.push(sum as i16);
            }
            d.push(if top != 0.0 { 1.0 / iscale } else { 0.0 });
        }
        Q8K { d, q, sums }
    }
}

/// Activations rounded to Q8_0 (`quantize_row_q8_0` on this processor), ready for a product with
/// Q8_0 or MXFP4 weights: per block of 32, a scale (kept on 16 bits by llama.cpp, hence rounded
/// to that precision) and 32 integers.
pub struct Q80 {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

impl Q80 {
    pub fn of(v: &[f32]) -> Q80 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            return unsafe { Self::of_avx2(v) };
        }
        Self::of_plain(v)
    }

    /// The same code, compiled for the processors that round in one instruction: same bits.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn of_avx2(v: &[f32]) -> Q80 {
        Self::of_plain(v)
    }

    #[inline(always)]
    fn of_plain(v: &[f32]) -> Q80 {
        let (mut d, mut q) = (Vec::with_capacity(v.len() / 32), Vec::with_capacity(v.len()));
        for b in v.chunks_exact(32) {
            let max = b.iter().fold(0f32, |m, a| m.max(a.abs()));
            let id = if max != 0.0 { 127.0 / max } else { 0.0 };
            d.push(f16(to_f16(max / 127.0)));
            q.extend(b.iter().map(|&a| (a * id).round_ties_even() as i8));
        }
        Q80 { d, q }
    }
}

/// Bytes that `touch` covers in one step.
const TOUCH_STEP: usize = 2 << 20;

/// Reads one value per cache line (64 bytes) of part number `part` out of `parts` of `w`, across all
/// threads, without using it: afterwards, these weights are in the memory close to the cores.
fn skim<T: Sync>(w: &[T], part: usize, parts: usize, read: impl Fn(&T) -> u64 + Sync) {
    let w = &w[w.len() * part / parts..w.len() * (part + 1) / parts];
    let (every, threads) = ((64 / size_of::<T>()).max(1), cores());
    par_map(threads, |t| {
        let mine = &w[w.len() * t / threads..w.len() * (t + 1) / threads];
        std::hint::black_box(mine.iter().step_by(every).fold(0u64, |sum, v| sum.wrapping_add(read(v))))
    });
}

impl PackedMat<'_> {
    pub fn rows(&self) -> usize {
        self.raw.len() / self.kind.block() * 256 / self.cols
    }

    /// Outputs `from..to` of the product by already-rounded activations.
    pub fn mul(&self, x: &Q8K, from: usize, to: usize) -> Vec<f32> {
        let per_row = self.cols / 256 * self.kind.block();
        let mut out = vec![0f32; to - from];
        let raw = &self.raw[from * per_row..to * per_row];
        went_through(raw.len());
        match self.kind {
            Packed::Q4K => kernel().q4k(raw, &x.q, &x.sums, &x.d, &mut out),
            Packed::Q40 => kernel().q40(raw, &x.q, &x.sums, &x.d, &mut out),
            Packed::Q5K => kernel().q5k(raw, &x.q, &x.sums, &x.d, &mut out),
            Packed::Q6K => kernel().q6k(raw, &x.q, &x.sums, &x.d, &mut out),
            Packed::Iq4Xs => kernel().iq4xs(raw, &x.q, &x.sums, &x.d, &mut out),
            Packed::Mxfp4 => panic!("MXFP4 weights take Q8_0 activations (mul_q80)"),
            Packed::Bf16 => panic!("BF16 experts take unrounded activations (mul_bf16)"),
        }
        out
    }

    /// The product of unrounded 16-bit weights by unrounded activations: the checking path,
    /// written plainly (16 partial sums per row, in single precision).
    pub fn mul_bf16(&self, x: &[f32]) -> Vec<f32> {
        assert!(self.kind == Packed::Bf16 && x.len() == self.cols, "mul_bf16: BF16 weights expected");
        went_through(self.raw.len());
        self.raw
            .chunks_exact(self.cols * 2)
            .map(|row| {
                let mut acc = [0f32; 16];
                for (w, x) in row.chunks_exact(32).zip(x.chunks_exact(16)) {
                    for j in 0..16 {
                        acc[j] += f32::from_bits((u16::from_le_bytes([w[2 * j], w[2 * j + 1]]) as u32) << 16) * x[j];
                    }
                }
                acc.iter().sum()
            })
            .collect()
    }

    /// Outputs `from..to` of the product of MXFP4 weights by activations rounded to Q8_0.
    pub fn mul_q80(&self, x: &Q80, from: usize, to: usize) -> Vec<f32> {
        assert!(self.kind == Packed::Mxfp4, "mul_q80: MXFP4 weights expected");
        let per_row = self.cols / 256 * self.kind.block();
        let mut out = vec![0f32; to - from];
        went_through((to - from) * per_row);
        kernel().mxfp4(&self.raw[from * per_row..to * per_row], &x.q, &x.d, &mut out);
        out
    }

    /// `mul` for several activation vectors: the outputs of each, end to end.
    pub fn mul_many(&self, xs: &[&Q8K], from: usize, to: usize) -> Vec<f32> {
        if self.kind != Packed::Q4K {
            return xs.iter().flat_map(|x| self.mul(x, from, to)).collect();
        }
        let per_row = self.cols / 256 * Q4K_BLOCK;
        went_through((to - from) * per_row);
        let mut out = vec![0f32; (to - from) * xs.len()];
        let all: Vec<(&[i8], &[i16], &[f32])> = xs.iter().map(|x| (&x.q[..], &x.sums[..], &x.d[..])).collect();
        kernel().q4k_many(&self.raw[from * per_row..to * per_row], &all, &mut out);
        out
    }
}

/// A block of 32 weights rounded to Q8_0, as `quantize_row_q8_0` does: the scale (the largest
/// magnitude / 127, kept on 16 bits) and 32 integers.
pub fn q8_0(block: &[f32; 32]) -> (u16, [i8; 32]) {
    let d = block.iter().fold(0f32, |m, a| m.max(a.abs())) / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    (to_f16(d), block.map(|a| (a * id).round() as i8))
}

/// A block of 32 weights rounded to Q4_0, as `quantize_row_q4_0` does: the weight of largest
/// magnitude becomes −8 and gives the scale; the others are rounded to −8 … 7.
pub fn q4_0(block: &[f32; 32]) -> (u16, [i8; 32]) {
    let top = block.iter().fold(0f32, |m, &a| if a.abs() > m.abs() { a } else { m });
    let d = top / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    (to_f16(d), block.map(|a| ((a * id + 8.5) as i32).clamp(0, 15) as i8 - 8))
}

/// 32-bit float → IEEE 16-bit, rounded to nearest (ties to even).
pub fn to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = (b >> 16 & 0x8000) as u16;
    let exp = (b >> 23 & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 112; // 5-bit exponent
    if e >= 31 {
        return sign | 0x7C00;
    }
    // (kept value, lost bits, half of the last kept bit)
    let (kept, lost, half) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        let shift = (14 - e) as u32;
        let m = man | 0x80_0000;
        (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1))
    } else {
        ((e as u32) << 10 | man >> 13, man & 0x1FFF, 0x1000)
    };
    let up = lost > half || (lost == half && kept & 1 == 1);
    sign | (kept + up as u32) as u16
}

/// Rounds to what a 16-bit float can represent (llama.cpp's cache is 16-bit).
pub fn round_f16(x: f32) -> f32 {
    f16(to_f16(x))
}

/// 32-bit float → "bf16" (the high 16 bits) → 32 bits, like `ggml_compute_fp32_to_bf16`.
pub fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    if b & 0x7FFF_FFFF > 0x7F80_0000 {
        return x;
    }
    f32::from_bits((b.wrapping_add(0x7FFF + (b >> 16 & 1))) >> 16 << 16)
}

/// Activations ready for the product: in double precision, or in Q8_0 (a scale and 32
/// integers per block, like `quantize_row_q8_0`).
enum Act {
    F(Vec<f64>),
    /// As they are, for the single-precision sums.
    S(Vec<f32>),
    /// `up`: the integers `q` shifted by 128, for the multi-vector kernel.
    Q8 { d: Vec<f32>, q: Vec<i8>, up: Vec<u8> },
}

impl Mat {
    /// An empty matrix of `bytes` bytes in the file, to be filled in chunks (`push`). The
    /// space is allocated once and for all: loading a matrix never costs more than its size.
    pub fn empty(kind: &str, cols: usize, bytes: usize) -> io::Result<Mat> {
        let rows = match kind {
            "Q8_0" => bytes / 34 * 32,
            "Q4_0" => bytes / 18 * 32,
            "BF16" => bytes / 2,
            "F32" => bytes / 4,
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("format {kind}: dense matrix not written yet"))),
        } / cols;
        let padded = rows.next_multiple_of(PACK);
        let w = match kind {
            "Q8_0" => Weights::Q8 { d: vec![0; padded * cols / 32], q: vec![0; padded * cols] },
            // 0x88: two integers of zero
            "Q4_0" => Weights::Q4 { d: vec![0; padded * cols / 32], q: vec![0x88; padded * cols / 2] },
            "BF16" => Weights::Bf16(vec![0; padded * cols]),
            _ => Weights::Float(vec![0.0; padded * cols]),
        };
        Ok(Mat { cols, rows, filled: 0, exact: false, single: false, w, card: None })
    }

    /// The same matrix, whose products no longer round the activations (see `exact`).
    pub fn exact(mut self) -> Mat {
        self.exact = true;
        self
    }

    /// The same matrix, whose products add up in single precision instead of double: half
    /// the work, and results that differ from the exact ones by a few millionths. For BF16
    /// weights only, and for models nobody compares bit for bit (the voice).
    pub fn single(mut self) -> Mat {
        self.single = matches!(self.w, Weights::Bf16(_));
        self
    }

    /// The same matrix with its 16-bit weights rounded when loaded: to Q8_0 (`bits` 8, see
    /// `q8_0`), or to Q4_0 (`bits` 4, see `q4_0`). A matrix whose rows are not a whole
    /// number of blocks of 32, or that is not BF16, is left as it is.
    pub fn rounded(self, bits: u8) -> Mat {
        let Weights::Bf16(w) = &self.w else { return self };
        let (cols, nb) = (self.cols, self.cols / 32);
        if cols % 32 != 0 {
            return self;
        }
        let packs = w.len() / cols / PACK;
        // one pack of 16 rows at a time: its scales [nb × 16], its integers [nb × 8 × 64]
        let done = par_map(packs, |pack| {
            let (mut d, mut q) = (vec![0u16; nb * PACK], vec![0i8; nb * 512]);
            for k in 0..nb {
                for line in 0..PACK {
                    let block: [f32; 32] = std::array::from_fn(|c| f32::from_bits((w[(pack * cols + k * 32 + c) * PACK + line] as u32) << 16));
                    let (scale, ints) = if bits == 4 { q4_0(&block) } else { q8_0(&block) };
                    d[k * PACK + line] = scale;
                    for (c, v) in ints.into_iter().enumerate() {
                        q[(k * 8 + c / 4) * 64 + line * 4 + c % 4] = v;
                    }
                }
            }
            (d, q)
        });
        let (mut d, mut q) = (Vec::with_capacity(packs * nb * PACK), Vec::with_capacity(packs * nb * 512));
        for (dd, qq) in done {
            d.extend(dd);
            q.extend(qq);
        }
        let w = if bits == 4 { Weights::Q4 { d, q: fold(&q) } } else { Weights::Q8 { d, q } };
        Mat { w, single: false, ..self }
    }

    /// Adds a chunk of weights read from the file (a whole number of blocks), storing it
    /// in packs of 16 rows.
    pub fn push(&mut self, piece: &[u8]) {
        let cols = self.cols;
        // position of the weight (row, column) in the float layouts
        let place = |at: usize| (at / cols / PACK * cols + at % cols) * PACK + at / cols % PACK;
        match &mut self.w {
            Weights::Float(w) => {
                for (i, b) in piece.chunks_exact(4).enumerate() {
                    w[place(self.filled + i)] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                self.filled += piece.len() / 4;
            }
            Weights::Bf16(w) => {
                for (i, b) in piece.chunks_exact(2).enumerate() {
                    w[place(self.filled + i)] = u16::from_le_bytes([b[0], b[1]]);
                }
                self.filled += piece.len() / 2;
            }
            Weights::Q8 { d, q } => {
                let nb = cols / 32;
                for (i, b) in piece.chunks_exact(34).enumerate() {
                    let block = self.filled / 32 + i;
                    let (row, k) = (block / nb, block % nb);
                    let at = row / PACK * nb + k;
                    d[at * PACK + row % PACK] = u16::from_le_bytes([b[0], b[1]]);
                    let mut vals = [0i8; 32];
                    vals.iter_mut().zip(&b[2..]).for_each(|(o, &v)| *o = v as i8);
                    for (g, four) in vals.chunks_exact(4).enumerate() {
                        q[(at * 8 + g) * 64 + row % PACK * 4..][..4].copy_from_slice(four);
                    }
                }
                self.filled += piece.len() / 34 * 32;
            }
            Weights::Q4 { d, q } => {
                // the file gives, per block of 32 weights, the low halves of 16 bytes for the
                // first 16 weights and the high halves for the next 16
                let nb = cols / 32;
                for (i, b) in piece.chunks_exact(18).enumerate() {
                    let block = self.filled / 32 + i;
                    let (row, k) = (block / nb, block % nb);
                    let at = row / PACK * nb + k;
                    d[at * PACK + row % PACK] = u16::from_le_bytes([b[0], b[1]]);
                    let val = |c: usize| if c < 16 { b[2 + c] & 0xF } else { b[2 + c - 16] >> 4 };
                    for g in 0..8 {
                        let to = ((at * 8 + g) * 64 + row % PACK * 4) / 2;
                        q[to] = val(g * 4) | val(g * 4 + 1) << 4;
                        q[to + 1] = val(g * 4 + 2) | val(g * 4 + 3) << 4;
                    }
                }
                self.filled += piece.len() / 18 * 32;
            }
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Copies the weights to the graphics card, if there is one, the matrix is Q8_0 and it holds
    /// at least `smallest` weights: its products are then computed there, with the same bits.
    /// The copy in memory stays, for the few computations that read rows one by one.
    pub fn to_card(&mut self, smallest: usize) {
        if self.single || self.card.is_some() || self.rows * self.cols < smallest.max(1) || self.cols % 32 != 0 {
            return;
        }
        if let Weights::Q8 { d, q } = &self.w {
            self.card = crate::gpu::Dense::new(self.rows, self.cols, d, q);
        }
    }

    pub fn on_card(&self) -> bool {
        self.card.is_some()
    }

    /// The matrix on the card, if it is there.
    pub fn dense(&self) -> Option<&crate::gpu::Dense> {
        self.card.as_ref()
    }

    /// How many values a vector it multiplies holds.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of `touch` steps to cover the whole matrix.
    pub fn touch_steps(&self) -> usize {
        let bytes = match &self.w {
            Weights::Float(w) => w.len() * 4,
            Weights::Bf16(w) => w.len() * 2,
            Weights::Q8 { d, q } => q.len() + d.len() * 2,
            Weights::Q4 { d, q } => q.len() + d.len() * 2,
        };
        bytes.div_ceil(TOUCH_STEP)
    }

    /// Reads step `step` of the weights without computing anything, to bring them closer to the cores before the
    /// product that will use them. Returns the number of bytes covered. Used while the computation
    /// waits on the SSD: memory is then idle, so let it get ahead.
    pub fn touch(&self, step: usize) -> usize {
        let parts = self.touch_steps();
        match &self.w {
            Weights::Float(w) => skim(w, step, parts, |v| v.to_bits() as u64),
            Weights::Bf16(w) => skim(w, step, parts, |&v| v as u64),
            Weights::Q8 { d, q } => {
                skim(q, step, parts, |&v| v as u64);
                skim(d, step, parts, |&v| v as u64);
            }
            Weights::Q4 { d, q } => {
                skim(q, step, parts, |&v| v as u64);
                skim(d, step, parts, |&v| v as u64);
            }
        }
        TOUCH_STEP
    }

    fn kind(&self) -> &'static str {
        match self.w {
            Weights::Float(_) => "F32",
            Weights::Bf16(_) => "BF16",
            Weights::Q8 { .. } => "Q8_0",
            Weights::Q4 { .. } => "Q4_0",
        }
    }

    /// Matrix × vectors product: `x` holds vectors of `cols` values laid end
    /// to end, the output holds vectors of `rows` values.
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        timed(|| format!("product {} {} x {}", self.kind(), self.rows, self.cols), || self.mul_plain(x))
    }

    /// The work is split into tiles: a few packs of rows × a few vectors. A
    /// weight tile fits in the memory close to the core and serves all its vectors;
    /// each output is computed by a single thread, so the split changes no rounding.
    fn mul_plain(&self, x: &[f32]) -> Vec<f32> {
        let (cols, rows) = (self.cols, self.rows);
        let n = x.len() / cols;
        if let Some(card) = &self.card {
            let acts: Vec<Q80> = if n == 1 { vec![Q80::of(x)] } else { par_map(n, |i| Q80::of(&x[i * cols..(i + 1) * cols])) };
            match card.mul(&acts) {
                Ok(out) => {
                    went_through(rows.div_ceil(PACK) * (cols * PACK + cols));
                    return out;
                }
                Err(e) => {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| eprintln!("{e}: this product is computed on the processor"));
                }
            }
        }
        let acts = match self.single {
            true => x.chunks_exact(cols).map(|v| Act::S(v.to_vec())).collect(),
            false => par_map(n, |i| self.prepare(&x[i * cols..(i + 1) * cols])),
        };
        let packs = rows.div_ceil(PACK);
        let pack_bytes = cols * PACK * if matches!(self.w, Weights::Float(_)) { 4 } else if matches!(self.w, Weights::Bf16(_)) { 2 } else { 1 };
        // the Q8_0 scales (2 bytes per 32 weights) go through with their weights; Q4_0 weights
        // are half a byte each (`pack_bytes`, which sizes the tiles, is their size once unfolded)
        went_through(match self.w {
            Weights::Q8 { .. } => packs * (pack_bytes + pack_bytes / 16),
            Weights::Q4 { .. } => packs * (pack_bytes / 2 + pack_bytes / 16),
            _ => packs * pack_bytes,
        });
        // a single vector: as many parts as threads, without going below 128 KiB of weights
        let tile = if n == 1 { packs.div_ceil(cores() * 2).max((128 << 10) / pack_bytes) } else { (96 << 10) / pack_bytes };
        // single precision: tiles the kernel takes whole (it does 4 packs at once for 1 or 2 vectors, 2 otherwise)
        let (tile, group) = match self.single {
            true => (if n <= 2 { 8 } else { 2 }, 24),
            false => (tile.max(1), 32),
        };
        let (tiles, groups) = (packs.div_ceil(tile), n.div_ceil(group));
        let done = par_map(tiles * groups, |t| {
            let (from, to) = (t / groups * tile, ((t / groups + 1) * tile).min(packs));
            let vectors = t % groups * group..((t % groups + 1) * group).min(n);
            let mut out = vec![0f32; vectors.len() * (to - from) * PACK];
            self.packs_many(&acts[vectors], from, to, &mut out);
            out
        });
        let mut out = vec![0f32; n * rows];
        for (t, block) in done.iter().enumerate() {
            let from = t / groups * tile * PACK;
            let width = block.len() / ((t % groups * group..((t % groups + 1) * group).min(n)).len());
            for (i, part) in block.chunks_exact(width).enumerate() {
                let keep = width.min(rows - from);
                out[(t % groups * group + i) * rows + from..][..keep].copy_from_slice(&part[..keep]);
            }
        }
        out
    }

    /// Rounds the activations into the format matched to the weights, as llama.cpp does.
    fn prepare(&self, v: &[f32]) -> Act {
        match self.w {
            Weights::Float(_) => Act::F(v.iter().map(|&a| a as f64).collect()),
            Weights::Bf16(_) if self.exact => Act::F(v.iter().map(|&a| a as f64).collect()),
            Weights::Bf16(_) => Act::F(v.iter().map(|&a| round_bf16(a) as f64).collect()),
            Weights::Q8 { .. } | Weights::Q4 { .. } => {
                let Q80 { d, q } = Q80::of(v);
                let up = q.iter().map(|&v| v as u8 ^ 0x80).collect();
                Act::Q8 { d, q, up }
            }
        }
    }

    /// The outputs of just a few rows, in the order of `rows`: for those rows, the
    /// same bits as `mul` (same kernel, on each row's pack). Not written for the
    /// single-precision sums (`single`), which go through another kernel.
    pub fn mul_rows(&self, x: &[f32], rows: &[u32]) -> Vec<f32> {
        assert!(!self.single, "mul_rows: not written for single-precision sums");
        let act = self.prepare(x);
        const STEP: usize = 8;
        par(rows.len().div_ceil(STEP), |c| {
            let (mut out, mut have) = ([0f32; PACK], usize::MAX);
            rows[c * STEP..((c + 1) * STEP).min(rows.len())]
                .iter()
                .map(|&r| {
                    let pack = r as usize / PACK;
                    if pack != have {
                        self.packs(&act, pack, pack + 1, &mut out);
                        have = pack;
                    }
                    out[r as usize % PACK]
                })
                .collect()
        })
    }

    /// A sketch of the matrix: for each row, the sign of each of its weights (one bit,
    /// 64 per word) and its norm. Used to quickly spot the rows that will give the largest
    /// outputs (`Model::shortlist`). Q8_0 weights.
    pub fn sketch(&self) -> (Vec<u64>, Vec<f32>) {
        let Weights::Q8 { d, q } = &self.w else { unreachable!("sketch: Q8_0 weights expected") };
        let (nb, words) = (self.cols / 32, self.cols / 64);
        const STEP: usize = 4096;
        let parts = par_map(self.rows.div_ceil(STEP), |c| {
            let rows = c * STEP..((c + 1) * STEP).min(self.rows);
            let (mut bits, mut norms) = (vec![0u64; rows.len() * words], Vec::with_capacity(rows.len()));
            for (r, sign) in rows.zip(bits.chunks_exact_mut(words)) {
                let (pack, line) = (r / PACK, r % PACK);
                let mut sq = 0f64;
                for k in 0..nb {
                    let scale = f16(d[(pack * nb + k) * PACK + line]);
                    let mut sum = 0i32;
                    for c in 0..32 {
                        let v = q[((pack * nb + k) * 8 + c / 4) * 64 + line * 4 + c % 4];
                        sum += v as i32 * v as i32;
                        if (v < 0) != (scale < 0.0) {
                            sign[k / 2] |= 1 << (k % 2 * 32 + c);
                        }
                    }
                    sq += (scale * scale) as f64 * sum as f64;
                }
                norms.push(sq.sqrt() as f32);
            }
            (bits, norms)
        });
        let (mut bits, mut norms) = (Vec::with_capacity(self.rows * words), Vec::with_capacity(self.rows));
        for (b, n) in parts {
            bits.extend(b);
            norms.extend(n);
        }
        (bits, norms)
    }

    /// The outputs of packs `from..to` for several activation vectors, vector after
    /// vector. Floats go through the multi-vector kernel: same bits, but the
    /// weights are widened only once for all.
    fn packs_many(&self, acts: &[Act], from: usize, to: usize, out: &mut [f32]) {
        let cols = self.cols;
        let floats = || -> Vec<&[f64]> {
            acts.iter().map(|a| if let Act::F(x) = a { &x[..] } else { unreachable!("activations prepared for another format") }).collect()
        };
        match &self.w {
            Weights::Q8 { d, q } if acts.len() > 1 => {
                let xs: Vec<(&[u8], &[f32])> = acts
                    .iter()
                    .map(|a| if let Act::Q8 { d, up, .. } = a { (&up[..], &d[..]) } else { unreachable!("activations prepared for another format") })
                    .collect();
                kernel().q8_many(&q[from * cols * PACK..to * cols * PACK], &d[from * cols / 32 * PACK..to * cols / 32 * PACK], &xs, out)
            }
            Weights::Q4 { d, q } if acts.len() > 1 => {
                let xs: Vec<(&[u8], &[f32])> = acts
                    .iter()
                    .map(|a| if let Act::Q8 { d, up, .. } = a { (&up[..], &d[..]) } else { unreachable!("activations prepared for another format") })
                    .collect();
                let mut wide = vec![0i8; (to - from) * cols * PACK];
                unfold(&q[from * cols * PACK / 2..to * cols * PACK / 2], &mut wide);
                kernel().q8_many(&wide, &d[from * cols / 32 * PACK..to * cols / 32 * PACK], &xs, out)
            }
            Weights::Bf16(w) if self.single => {
                let xs: Vec<&[f32]> = acts.iter().map(|a| if let Act::S(x) = a { &x[..] } else { unreachable!("activations prepared for another format") }).collect();
                kernel().bf16_single(&w[from * cols * PACK..to * cols * PACK], &xs, out)
            }
            Weights::Float(w) if acts.len() > 1 => kernel().f32_many(&w[from * cols * PACK..to * cols * PACK], &floats(), out),
            Weights::Bf16(w) if acts.len() > 1 => kernel().bf16_many(&w[from * cols * PACK..to * cols * PACK], &floats(), out),
            _ => out.chunks_exact_mut((to - from) * PACK).zip(acts).for_each(|(o, act)| self.packs(act, from, to, o)),
        }
    }

    /// The outputs of packs `from..to` for already-rounded activations.
    fn packs(&self, act: &Act, from: usize, to: usize, out: &mut [f32]) {
        let cols = self.cols;
        match (&self.w, act) {
            (Weights::Float(w), Act::F(x)) => kernel().f32(&w[from * cols * PACK..to * cols * PACK], x, out),
            (Weights::Bf16(w), Act::F(x)) => kernel().bf16(&w[from * cols * PACK..to * cols * PACK], x, out),
            (Weights::Q8 { d, q }, Act::Q8 { d: xd, q: xq, .. }) => {
                kernel().q8(&q[from * cols * PACK..to * cols * PACK], &d[from * cols / 32 * PACK..to * cols / 32 * PACK], xq, xd, out)
            }
            (Weights::Q4 { d, q }, Act::Q8 { d: xd, q: xq, .. }) => {
                // a few packs at a time, so that the unfolded weights stay close to the core
                let step = ((64 << 10) / (cols * PACK)).max(1);
                let mut wide = vec![0i8; step.min(to - from) * cols * PACK];
                for at in (from..to).step_by(step) {
                    let end = (at + step).min(to);
                    let wide = &mut wide[..(end - at) * cols * PACK];
                    unfold(&q[at * cols * PACK / 2..end * cols * PACK / 2], wide);
                    kernel().q8(wide, &d[at * cols / 32 * PACK..end * cols / 32 * PACK], xq, xd, &mut out[(at - from) * PACK..(end - from) * PACK]);
                }
            }
            _ => unreachable!("activations prepared for another format"),
        }
    }
}

pub fn cores() -> usize {
    crate::threads::count()
}

/// Computes `f(0)`, `f(1)`, … `f(n − 1)` on all cores and returns the results in order.
/// Each result is computed by a single thread, start to finish: the split therefore
/// changes no rounding.
pub fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    crate::threads::run(n, &|i| *slots[i].lock().unwrap() = Some(f(i)));
    slots.into_iter().map(|s| s.into_inner().unwrap().expect("missing result")).collect()
}

/// Like `par_map`, for result chunks to be glued end to end.
pub fn par(n: usize, f: impl Fn(usize) -> Vec<f32> + Sync) -> Vec<f32> {
    par_map(n, f).into_iter().flatten().collect()
}

/// Replaces each value with `f(rang, valeur)`, on all threads. Each value goes through the
/// same computation as in serial: no rounding changes.
pub fn each(v: &mut [f32], f: impl Fn(usize, f32) -> f32 + Sync) {
    if v.len() < 1024 {
        return v.iter_mut().enumerate().for_each(|(i, x)| *x = f(i, *x));
    }
    let step = v.len().div_ceil(cores()).max(256);
    let parts: Vec<Mutex<&mut [f32]>> = v.chunks_mut(step).map(Mutex::new).collect();
    crate::threads::run(parts.len(), &|p| parts[p].lock().unwrap().iter_mut().enumerate().for_each(|(i, x)| *x = f(p * step + i, *x)));
}

/// Applies `f(rang, morceau)` to each chunk of `size` values of `v`, on all threads.
/// Each chunk is handled by a single thread, start to finish: no rounding changes.
pub fn each_chunk(v: &mut [f32], size: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let parts: Vec<Mutex<&mut [f32]>> = v.chunks_mut(size).map(Mutex::new).collect();
    crate::threads::run(parts.len(), &|p| f(p, &mut parts[p].lock().unwrap()));
}

/// Root-mean-square normalization, over groups of `n` values (`ggml_rms_norm`).
pub fn rms_norm(x: &mut [f32], n: usize, eps: f32) {
    for g in x.chunks_exact_mut(n) {
        let sum: f64 = g.iter().map(|&a| (a * a) as f64).sum();
        let scale = 1.0 / ((sum / n as f64) as f32 + eps).sqrt();
        g.iter_mut().for_each(|a| *a *= scale);
    }
}

/// "L2" normalization of the keys and queries of linear attention (`build_gdn_l2_norm`):
/// each group of `n` values is divided by its norm.
pub fn l2_norm(x: &mut [f32], n: usize, eps: f32) {
    rms_norm(x, n, eps / n as f32);
    let k = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|a| *a *= k);
}

/// The dot products of `a` with each of the rows `rows`, added to `out`, with the same
/// rounding as phase 1: each row adds its products in order, in double precision.
/// Eight rows advance together, so the processor does not wait for the end of an addition
/// before starting the next. The product of two single-precision floats is exact in double
/// precision: doing it in a single instruction with the sum (`mul_add`) changes no bit.
pub fn dots<'a>(a: &[f32], rows: impl Iterator<Item = &'a [f32]>, out: &mut Vec<f32>) {
    let a: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    let rows: Vec<&[f32]> = rows.map(|r| &r[..a.len()]).collect();
    for group in rows.chunks(8) {
        let mut acc = [-0.0f64; 8];
        if let Ok(g) = <[&[f32]; 8]>::try_from(group) {
            for (j, &x) in a.iter().enumerate() {
                for (s, r) in acc.iter_mut().zip(&g) {
                    *s = x.mul_add(r[j] as f64, *s);
                }
            }
        } else {
            for (s, r) in acc.iter_mut().zip(group) {
                *s = a.iter().zip(*r).fold(*s, |sum, (&x, &y)| x.mul_add(y as f64, sum));
            }
        }
        out.extend(acc[..group.len()].iter().map(|&s| s as f32));
    }
}

/// The dot products of 8 vectors `a` (end to end, `n` values each) with each of the
/// rows `rows`: returns, row after row, its 8 products. Same rounding as `dots`. The 8 vectors
/// are stored side by side: one value of the row
/// serves all 8 at once, in a register, and 4 rows advance together.
pub fn dots8<'a>(a: &[f32], n: usize, rows: impl Iterator<Item = &'a [f32]>) -> Vec<f32> {
    let side: Vec<[f64; 8]> = (0..n).map(|j| std::array::from_fn(|l| a[l * n + j] as f64)).collect();
    let rows: Vec<&[f32]> = rows.map(|r| &r[..n]).collect();
    let mut out = Vec::with_capacity(rows.len() * 8);
    let add = |sums: &mut [f64; 8], x: f32, q: &[f64; 8]| {
        let x = x as f64;
        sums.iter_mut().zip(q).for_each(|(s, &y)| *s = x.mul_add(y, *s));
    };
    for group in rows.chunks(4) {
        let mut acc = [[-0.0f64; 8]; 4];
        if let Ok(g) = <[&[f32]; 4]>::try_from(group) {
            for (j, q) in side.iter().enumerate() {
                for (sums, r) in acc.iter_mut().zip(&g) {
                    add(sums, r[j], q);
                }
            }
        } else {
            for (sums, r) in acc.iter_mut().zip(group) {
                side.iter().zip(*r).for_each(|(q, &x)| add(sums, x, q));
            }
        }
        acc[..group.len()].iter().for_each(|sums| out.extend(sums.iter().map(|&s| s as f32)));
    }
    out
}

/// The choice of the experts: the candidates `among` put from the highest `rank` to the lowest
/// (at equal rank, the lowest number first), cut to the first `keep`.
pub fn best(mut among: Vec<usize>, keep: usize, rank: impl Fn(usize) -> f32) -> Vec<usize> {
    among.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(a.cmp(&b)));
    among.truncate(keep);
    among
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
