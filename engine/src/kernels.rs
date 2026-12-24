//! The compute kernels: the product of a weight matrix by a vector of activations,
//! for each file format. They sit behind a single interface, `MatMul`.
//!
//! `Simple` is the reference: the phase 1 computation, written to be read. `Avx512` and `Avx2` do
//! the same thing faster and must return **exactly the same bits** (`qk kernels` checks this).
//! This is possible because the whole core of the computation is in integers, hence exact, and
//! the floating-point additions are done in the same order, row by row.
//!
//! Weight layout. The rows of a matrix go in packs of 16 (`PACK`), interleaved, so
//! that 16 rows advance together in a 512-bit register:
//! - floats and bf16: `w[(pack × columns + column) × 16 + row]`;
//! - Q8_0: per block of 32 columns, 8 groups of 4 columns, and within each group 4 bytes
//!   per row: `q[((pack × blocks + block) × 8 + group) × 64 + row × 4 + byte]`; the
//!   scales, kept on 16 bits as in the file: `d[(pack × blocks + block) × 16 + row]`.
//! Computing a token is limited by memory bandwidth: every byte saved counts.
//! The experts stay as they are in the file, row by row, whatever their format (`Packed`).

use crate::weights::{f16, IQ4NL};
use std::arch::x86_64::*;

/// Number of rows in a pack.
pub const PACK: usize = 16;

/// Bytes in a Q4_K block of 256 weights.
pub const Q4K_BLOCK: usize = 144;

/// Order of the 8 sub-blocks of 32 activations in a Q8_K block prepared for the experts: a
/// group of 64 bytes of the file carries two sub-blocks in its low nibbles (0 and 2, then
/// 4 and 6) and two in its high nibbles (1 and 3, then 5 and 7).
pub const SLOT: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

/// The formats an expert matrix can have in the file: rows of blocks of 256 weights.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Packed {
    /// 4 bits per weight; 8 sub-blocks of 32 with a multiplier and an offset.
    #[default]
    Q4K,
    /// The MTP module's experts: 8 blocks of 32 weights, each with its own scale.
    Q40,
    /// As Q4_K, with a fifth bit per weight.
    Q5K,
    /// 6 bits per weight; 16 sub-blocks of 16 with a signed multiplier, no offset.
    Q6K,
    /// 4 bits per weight read through the IQ4_NL table; 8 sub-blocks of 32 with a multiplier.
    Iq4Xs,
    /// 4 bits per weight (sign, then 8 magnitudes); 8 blocks of 32, each scaled by a power of two.
    Mxfp4,
    /// The high 16 bits of a float, row after row: experts kept as their authors published
    /// them, to check a computation without any rounding of the weights.
    Bf16,
}

/// The 16 values of an MXFP4 nibble (`kvalues_mxfp4`: twice the "E2M1" floats 0 to 6).
pub const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The bits of the scale of an MXFP4 block, as a 32-bit float: 2^(e − 128), half of the power of
/// two its byte names since the table above is doubled (`ggml_e8m0_to_fp32_half`).
pub const fn e8m0_half(e: u8) -> u32 {
    if e < 2 { 0x0020_0000 << e } else { (e as u32 - 1) << 23 }
}

impl Packed {
    /// The format named as in the file, if an expert can have it.
    pub fn of(name: &str) -> Option<Packed> {
        Some(match name {
            "Q4_K" => Packed::Q4K,
            "Q4_0" => Packed::Q40,
            "Q5_K" => Packed::Q5K,
            "Q6_K" => Packed::Q6K,
            "IQ4_XS" => Packed::Iq4Xs,
            "MXFP4" => Packed::Mxfp4,
            "BF16" => Packed::Bf16,
            _ => return None,
        })
    }

    /// Bytes in a block of 256 weights.
    pub const fn block(self) -> usize {
        match self {
            Packed::Q4K | Packed::Q40 => Q4K_BLOCK,
            Packed::Q5K => 176,
            Packed::Q6K => 210,
            Packed::Iq4Xs | Packed::Mxfp4 => 136,
            Packed::Bf16 => 512,
        }
    }
}

pub trait MatMul: Sync {
    fn name(&self) -> &'static str;

    /// Q8_0: `out.len() / 16` packs. `d`: the weight scales, 16-bit floats. `xq`:
    /// activations rounded to integers (−127 to 127), `xd`: their scale per block of 32.
    fn q8(&self, q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]);

    /// Q4_K: `out.len()` rows as in the file. `xq`: activations in Q8_K, the
    /// sub-blocks in `SLOT` order; `xs`: the sum of each sub-block, in natural
    /// order; `xd`: the scale per block of 256.
    fn q4k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]);

    /// Q4_0 (the MTP module's experts): per block of 32 weights, a 16-bit scale then 16
    /// bytes; weight = scale × (nibble − 8), low nibbles first. Same size
    /// as a Q4_K block: 8 blocks make 144 bytes. Activations as for `q4k`. The 8 products
    /// of a group of 256 weights are added pairwise (an order a register can follow),
    /// then the groups one after another.
    fn q40(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        let nb = xd.len();
        for (row, o) in raw.chunks_exact(nb * Q4K_BLOCK).zip(out) {
            let mut sum = 0f64;
            for (k, b) in row.chunks_exact(Q4K_BLOCK).enumerate() {
                let mut p = [0f64; 8];
                for (j, sub) in b.chunks_exact(18).enumerate() {
                    let d = f16(u16::from_le_bytes([sub[0], sub[1]]));
                    let x = &xq[k * 256 + SLOT[j] * 32..][..32];
                    let dot: i32 = (0..16).map(|i| (sub[2 + i] & 0xF) as i32 * x[i] as i32 + (sub[2 + i] >> 4) as i32 * x[i + 16] as i32).sum();
                    p[j] = (d * xd[k]) as f64 * (dot - 8 * xs[k * 8 + j] as i32) as f64;
                }
                sum += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            }
            *o = sum as f32;
        }
    }

    /// Q5_K (`block_q5_K`, 176 bytes): the two scales and the 12 bytes of multipliers and
    /// offsets of Q4_K; then 32 bytes holding the fifth bit of each weight (bit `j` of byte `i`:
    /// weight `i` of sub-block `j`); then the nibbles, laid out as in Q4_K.
    /// weight = d × sc × q − dmin × mn, with q from 0 to 31. Activations as for `q4k`.
    fn q5k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        let (nb, size) = (xd.len(), Packed::Q5K.block());
        for (row, o) in raw.chunks_exact(nb * size).zip(out) {
            let mut sum = 0f64;
            for (k, b) in row.chunks_exact(size).enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16(u16::from_le_bytes([b[2], b[3]]));
                let (sc, mn) = q4k_scales(&b[4..16]);
                let (fifth, nibbles) = (&b[16..48], &b[48..]);
                let (mut dots, mut offs) = (0i32, 0i32);
                for j in 0..8 {
                    let (wq, vq) = (&nibbles[j / 2 * 32..][..32], &xq[k * 256 + SLOT[j] * 32..][..32]);
                    let shift = (j % 2 * 4) as u32;
                    let dot: i32 = (0..32).map(|i| ((wq[i] >> shift & 0xF) as i32 + ((fifth[i] >> j & 1) as i32) * 16) * vq[i] as i32).sum();
                    dots += dot * (sc >> (8 * j) & 0xFF) as i32;
                    offs += xs[k * 8 + j] as i32 * (mn >> (8 * j) & 0xFF) as i32;
                }
                sum += (d * xd[k]) as f64 * dots as f64 - (dmin * xd[k]) as f64 * offs as f64;
            }
            *o = sum as f32;
        }
    }

    /// Q6_K (`block_q6_K`, 210 bytes): 128 bytes of low nibbles, 64 bytes of high pairs of
    /// bits, 16 signed multipliers (one per sub-block of 16 weights), one 16-bit scale `d`.
    /// The block is two halves of 128 weights; in a half, weight `l + 32 × t` (l from 0 to 31,
    /// t from 0 to 3) has its nibble in byte `l + 32 × (t mod 2)`, low for t < 2, high after,
    /// and its two high bits in byte `l`, at bit `2 × t`. weight = d × sc × (q − 32), q from 0 to 63.
    fn q6k(&self, raw: &[u8], xq: &[i8], _xs: &[i16], xd: &[f32], out: &mut [f32]) {
        let (nb, size) = (xd.len(), Packed::Q6K.block());
        for (row, o) in raw.chunks_exact(nb * size).zip(out) {
            let mut sum = 0f64;
            for (k, b) in row.chunks_exact(size).enumerate() {
                let (low, high, sc) = (&b[..128], &b[128..192], &b[192..208]);
                let d = f16(u16::from_le_bytes([b[208], b[209]]));
                let mut dots = 0i32;
                for p in 0..256 {
                    let (half, t, l) = (p / 128, p % 128 / 32, p % 32);
                    let nibble = low[half * 64 + l + 32 * (t % 2)] >> (4 * (t / 2)) & 0xF;
                    let top = high[half * 32 + l] >> (2 * t) & 3;
                    let q = (nibble | top << 4) as i32 - 32;
                    dots += sc[p / 16] as i8 as i32 * q * xq[k * 256 + SLOT[p / 32] * 32 + p % 32] as i32;
                }
                sum += (d * xd[k]) as f64 * dots as f64;
            }
            *o = sum as f32;
        }
    }

    /// IQ4_XS (`block_iq4_xs`, 136 bytes): a 16-bit scale `d`; the 8 multipliers on 6 bits (two
    /// high bits each in a 16-bit word, then four low bits each in 4 bytes); then 16 bytes per
    /// sub-block of 32 weights, low nibbles for the first 16 weights, high ones for the next 16,
    /// each read through the IQ4_NL table. weight = d × (ls − 32) × table[q].
    fn iq4xs(&self, raw: &[u8], xq: &[i8], _xs: &[i16], xd: &[f32], out: &mut [f32]) {
        let (nb, size) = (xd.len(), Packed::Iq4Xs.block());
        for (row, o) in raw.chunks_exact(nb * size).zip(out) {
            let mut sum = 0f64;
            for (k, b) in row.chunks_exact(size).enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let (hi, lo, qs) = (u16::from_le_bytes([b[2], b[3]]), &b[4..8], &b[8..]);
                let mut dots = 0i32;
                for j in 0..8 {
                    let ls = (lo[j / 2] >> (4 * (j % 2)) & 0xF) as i32 | ((hi >> (2 * j) & 3) as i32) << 4;
                    let (wq, vq) = (&qs[j * 16..][..16], &xq[k * 256 + SLOT[j] * 32..][..32]);
                    let dot: i32 = (0..16).map(|i| IQ4NL[(wq[i] & 0xF) as usize] as i32 * vq[i] as i32 + IQ4NL[(wq[i] >> 4) as usize] as i32 * vq[i + 16] as i32).sum();
                    dots += dot * (ls - 32);
                }
                sum += (d * xd[k]) as f64 * dots as f64;
            }
            *o = sum as f32;
        }
    }

    /// MXFP4 (`block_mxfp4`, 17 bytes per 32 weights, 136 per group of 256): a byte `e`, then 16
    /// bytes whose low nibbles give the first 16 weights and the high ones the next 16, through
    /// the `FP4` table. weight = 2^(e − 128) × table[q]. `xq`: activations in Q8_0 (as for `q8`),
    /// in natural order; `xd`: their scale per block of 32. The 8 products of a group of 256
    /// weights are added pairwise, then the groups one after another, as for `q40`.
    fn mxfp4(&self, raw: &[u8], xq: &[i8], xd: &[f32], out: &mut [f32]) {
        let (nb, size) = (xd.len() / 8, Packed::Mxfp4.block());
        for (row, o) in raw.chunks_exact(nb * size).zip(out) {
            let mut sum = 0f64;
            for (k, b) in row.chunks_exact(size).enumerate() {
                let mut p = [0f64; 8];
                for (j, sub) in b.chunks_exact(17).enumerate() {
                    let x = &xq[(k * 8 + j) * 32..][..32];
                    let dot: i32 = (0..16).map(|i| FP4[(sub[1 + i] & 0xF) as usize] as i32 * x[i] as i32 + FP4[(sub[1 + i] >> 4) as usize] as i32 * x[i + 16] as i32).sum();
                    p[j] = (f32::from_bits(e8m0_half(sub[0])) * xd[k * 8 + j]) as f64 * dot as f64;
                }
                sum += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            }
            *o = sum as f32;
        }
    }

    /// 32-bit floats: `out.len() / 16` packs, `x.len()` columns.
    fn f32(&self, w: &[f32], x: &[f64], out: &mut [f32]);

    /// bf16 weights (the high 16 bits of a float): as `f32`.
    fn bf16(&self, w: &[u16], x: &[f64], out: &mut [f32]);

    /// `q4k` for several activation vectors at once (each: `xq`, `xs`, `xd`): `out`
    /// receives, vector after vector, what `q4k` returns for each.
    fn q4k_many(&self, raw: &[u8], xs: &[(&[i8], &[i16], &[f32])], out: &mut [f32]) {
        let per = out.len() / xs.len().max(1);
        xs.iter().zip(out.chunks_exact_mut(per.max(1))).for_each(|((xq, xsum, xd), o)| self.q4k(raw, xq, xsum, xd, o));
    }

    /// `q8` for several activation vectors at once: `out` receives, vector after
    /// vector, what `q8` returns for each. Each vector: its integers shifted by 128 (so
    /// from 1 to 255, unsigned), then its scales.
    fn q8_many(&self, q: &[i8], d: &[u16], xs: &[(&[u8], &[f32])], out: &mut [f32]) {
        let per = out.len() / xs.len().max(1);
        for ((xu, xd), o) in xs.iter().zip(out.chunks_exact_mut(per.max(1))) {
            let xq: Vec<i8> = xu.iter().map(|&v| (v ^ 0x80) as i8).collect();
            self.q8(q, d, &xq, xd, o);
        }
    }

    /// `f32` for several activation vectors at once: `out` receives, vector after
    /// vector, what `f32` returns for each. Used for prompt processing, where many tokens pass
    /// through the same weights.
    fn f32_many(&self, w: &[f32], xs: &[&[f64]], out: &mut [f32]) {
        let per = out.len() / xs.len().max(1);
        xs.iter().zip(out.chunks_exact_mut(per.max(1))).for_each(|(x, o)| self.f32(w, x, o));
    }

    /// `bf16` for several vectors at once, like `f32_many`.
    fn bf16_many(&self, w: &[u16], xs: &[&[f64]], out: &mut [f32]) {
        let per = out.len() / xs.len().max(1);
        xs.iter().zip(out.chunks_exact_mut(per.max(1))).for_each(|(x, o)| self.bf16(w, x, o));
    }

    /// bf16 weights, sums in single precision, for several vectors at once: each row adds its
    /// products in column order, product and sum rounded together (`mul_add`), in single
    /// precision. Half the work of `bf16_many` per product, and not its bits: each sum is
    /// rounded to 24 bits instead of 53. Every kernel gives the same bits as this one.
    fn bf16_single(&self, w: &[u16], xs: &[&[f32]], out: &mut [f32]) {
        let per = out.len() / xs.len().max(1);
        for (x, out) in xs.iter().zip(out.chunks_exact_mut(per.max(1))) {
            for (pack, o) in out.chunks_exact_mut(PACK).enumerate() {
                let mut sums = [0f32; PACK];
                for (c, &v) in x.iter().enumerate() {
                    let weights = &w[(pack * x.len() + c) * PACK..][..PACK];
                    sums.iter_mut().zip(weights).for_each(|(s, &w)| *s = f32::from_bits((w as u32) << 16).mul_add(v, *s));
                }
                o.copy_from_slice(&sums);
            }
        }
    }

    /// Update of a float matrix stored in packs: to each weight (row, column),
    /// `x[colonne] × e[ligne]` is added, in single precision, product then sum.
    fn rank1(&self, w: &mut [f32], x: &[f32], e: &[f32]);
}

/// The 8 multipliers and the 8 offsets (6 bits each) of a Q4_K block, packed into 12
/// bytes (`get_scale_min_k4`). Returned as 8 bytes each, sub-block 0 in the low byte.
#[inline(always)]
pub fn q4k_scales(s: &[u8]) -> (u64, u64) {
    let word = |i: usize| u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
    let (lo, mid, hi) = (word(0), word(4), word(8));
    let sc = (lo & 0x3F3F_3F3F) as u64 | (((hi & 0x0F0F_0F0F) | ((lo >> 6 & 0x0303_0303) << 4)) as u64) << 32;
    let mn = (mid & 0x3F3F_3F3F) as u64 | (((hi >> 4 & 0x0F0F_0F0F) | ((mid >> 6 & 0x0303_0303) << 4)) as u64) << 32;
    (sc, mn)
}

/// The reference: the phase 1 computation.
pub struct Simple;

impl MatMul for Simple {
    fn name(&self) -> &'static str {
        "simple"
    }

    fn q8(&self, q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]) {
        let nb = xd.len();
        for (pack, o) in out.chunks_exact_mut(PACK).enumerate() {
            for (line, o) in o.iter_mut().enumerate() {
                let mut sum = 0f64;
                for k in 0..nb {
                    let at = (pack * nb + k) * 512;
                    let mut dot = 0i32;
                    for g in 0..8 {
                        for b in 0..4 {
                            dot += q[at + g * 64 + line * 4 + b] as i32 * xq[k * 32 + g * 4 + b] as i32;
                        }
                    }
                    sum += dot as f64 * (f16(d[(pack * nb + k) * PACK + line]) * xd[k]) as f64;
                }
                *o = sum as f32;
            }
        }
    }

    fn q4k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        let nb = xd.len();
        for (row, o) in raw.chunks_exact(nb * Q4K_BLOCK).zip(out) {
            let mut sum = 0f64;
            for (k, b) in row.chunks_exact(Q4K_BLOCK).enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16(u16::from_le_bytes([b[2], b[3]]));
                let (sc, mn) = q4k_scales(&b[4..16]);
                let (mut dots, mut offs) = (0i32, 0i32);
                for j in 0..8 {
                    // 32 bytes carry two sub-blocks: the low nibbles, then the high ones
                    let (wq, vq) = (&b[16 + j / 2 * 32..][..32], &xq[k * 256 + SLOT[j] * 32..][..32]);
                    let shift = (j % 2 * 4) as u32;
                    let dot: i32 = wq.iter().zip(vq).map(|(&a, &x)| (a >> shift & 0xF) as i32 * x as i32).sum();
                    dots += dot * (sc >> (8 * j) & 0xFF) as i32;
                    offs += xs[k * 8 + j] as i32 * (mn >> (8 * j) & 0xFF) as i32;
                }
                sum += (d * xd[k]) as f64 * dots as f64 - (dmin * xd[k]) as f64 * offs as f64;
            }
            *o = sum as f32;
        }
    }

    fn f32(&self, w: &[f32], x: &[f64], out: &mut [f32]) {
        for (pack, o) in out.chunks_exact_mut(PACK).enumerate() {
            for (line, o) in o.iter_mut().enumerate() {
                *o = x.iter().enumerate().map(|(c, &v)| w[(pack * x.len() + c) * PACK + line] as f64 * v).sum::<f64>() as f32;
            }
        }
    }

    fn bf16(&self, w: &[u16], x: &[f64], out: &mut [f32]) {
        for (pack, o) in out.chunks_exact_mut(PACK).enumerate() {
            for (line, o) in o.iter_mut().enumerate() {
                let weight = |c: usize| f32::from_bits((w[(pack * x.len() + c) * PACK + line] as u32) << 16);
                *o = x.iter().enumerate().map(|(c, &v)| weight(c) as f64 * v).sum::<f64>() as f32;
            }
        }
    }

    fn rank1(&self, w: &mut [f32], x: &[f32], e: &[f32]) {
        for (pack, e) in w.chunks_exact_mut(x.len() * PACK).zip(e.chunks_exact(PACK)) {
            for (column, &v) in pack.chunks_exact_mut(PACK).zip(x) {
                column.iter_mut().zip(e).for_each(|(w, &e)| *w += v * e);
            }
        }
    }
}

/// The AVX-512 kernel (with VNNI for the 8-bit integer products).
pub struct Avx512(());

impl Avx512 {
    /// Returns the kernel if the processor has what it takes.
    pub fn detect() -> Option<Avx512> {
        let ok = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("f16c");
        ok.then_some(Avx512(()))
    }
}

/// The 8 high halves of a register of 16 floats.
#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn high_ps(v: __m512) -> __m256 {
    _mm512_extractf32x8_ps::<1>(v)
}

/// Packs 16 double-precision sums into 16 floats, rounded as `as f32` does.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store16(lo: __m512d, hi: __m512d, out: *mut f32) {
    unsafe {
        _mm256_storeu_ps(out, _mm512_cvtpd_ps(lo));
        _mm256_storeu_ps(out.add(8), _mm512_cvtpd_ps(hi));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q8_avx512(q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(q.len() >= out.len() / PACK * nb * 512 && d.len() >= out.len() / PACK * nb * PACK && xq.len() >= nb * 32);
    let zero = _mm512_setzero_si512();
    for (pack, o) in out.chunks_exact_mut(PACK).enumerate() {
        let (mut lo, mut hi) = (_mm512_setzero_pd(), _mm512_setzero_pd());
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let at = q.as_ptr().add((pack * nb + k) * 512);
                let mut dot = zero;
                for g in 0..8 {
                    // 4 weights from each of the 16 rows, against the same 4 activations. The
                    // product needs one unsigned side: |weight|, and the sign moves to the activation.
                    let w = _mm512_loadu_si512(at.add(g * 64) as *const _);
                    let x = _mm512_set1_epi32((xq.as_ptr().add(k * 32 + g * 4) as *const i32).read_unaligned());
                    let flipped = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w), zero, x);
                    dot = _mm512_dpbusd_epi32(dot, _mm512_abs_epi8(w), flipped);
                }
                let weights = _mm512_cvtph_ps(_mm256_loadu_si256(d.as_ptr().add((pack * nb + k) * PACK) as *const _));
                let scale = _mm512_mul_ps(weights, _mm512_set1_ps(xd[k]));
                let dot_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dot));
                let dot_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(dot));
                lo = _mm512_add_pd(lo, _mm512_mul_pd(dot_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(scale))));
                hi = _mm512_add_pd(hi, _mm512_mul_pd(dot_hi, _mm512_cvtps_pd(high_ps(scale))));
            }
        }
        unsafe { store16(lo, hi, o.as_mut_ptr()) };
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q4k_avx512(raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * Q4K_BLOCK && xq.len() >= nb * 256 && xs.len() >= nb * 8);
    let low4 = _mm512_set1_epi8(0x0F);
    // To repeat the multiplier of the right sub-block in each half of the register.
    let pick = |a: i16, b: i16| {
        let mut idx = [a; 32];
        idx[16..].fill(b);
        unsafe { _mm512_loadu_si512(idx.as_ptr() as *const _) }
    };
    let picks = [pick(0, 2), pick(1, 3), pick(4, 6), pick(5, 7)];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * Q4K_BLOCK);
                let head = std::slice::from_raw_parts(b, 16);
                let d = f16(u16::from_le_bytes([head[0], head[1]]));
                let dmin = f16(u16::from_le_bytes([head[2], head[3]]));
                let (sc, mn) = q4k_scales(&head[4..]);
                let sc = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc as i64)));
                let x = xq.as_ptr().add(k * 256);
                let mut acc = _mm512_setzero_si512();
                for half in 0..2 {
                    let bytes = _mm512_loadu_si512(b.add(16 + half * 64) as *const _);
                    let lows = _mm512_and_si512(bytes, low4);
                    let highs = _mm512_and_si512(_mm512_srli_epi16::<4>(bytes), low4);
                    let x_low = _mm512_loadu_si512(x.add(half * 128) as *const _);
                    let x_high = _mm512_loadu_si512(x.add(half * 128 + 64) as *const _);
                    let m_low = _mm512_permutexvar_epi16(picks[half * 2], sc);
                    let m_high = _mm512_permutexvar_epi16(picks[half * 2 + 1], sc);
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(lows, x_low), m_low));
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(highs, x_high), m_high));
                }
                let dots = _mm512_reduce_add_epi32(acc);
                let off = _mm_madd_epi16(_mm_loadu_si128(xs.as_ptr().add(k * 8) as *const _), _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn as i64)));
                let off = _mm_add_epi32(off, _mm_shuffle_epi32::<0b01_00_11_10>(off));
                let offs = _mm_cvtsi128_si32(_mm_add_epi32(off, _mm_shuffle_epi32::<0b10_11_00_01>(off)));
                sum += (d * xd[k]) as f64 * dots as f64 - (dmin * xd[k]) as f64 * offs as f64;
            }
        }
        *o = sum as f32;
    }
}

/// Q4_K, 8 rows at a time: the `q4k_avx512` computation, with the 8 running sums of 8 rows
/// side by side in one register. The integer sums are exact whatever the order they are
/// added in; each row then goes through the same floating-point operations, block after
/// block, as when it is computed alone: the same bits. The rows left over (fewer than 8)
/// go through `q4k_avx512`.
///
/// Measured, not used by the engine (`qk kernels` prints the figures). On a matrix that stays in
/// the processor's caches it is about 40 % faster than one row at a time. On weights out of the
/// caches, which is how the engine meets an expert, it is slower: it reads 8 rows in step, 8
/// places in memory at once, where one row at a time reads straight through. And with 6
/// threads either kernel is held by what the memory can deliver, about 60 GB per second. In a
/// real generation: 9.6 tokens/s either way on the working Qwen4, same fingerprints.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q4k8_avx512(raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * Q4K_BLOCK && xq.len() >= nb * 256 && xs.len() >= nb * 8);
    let whole = out.len() / 8 * 8;
    // SAFETY: the sizes are checked by the assertion above.
    unsafe {
        let low4 = _mm512_set1_epi8(0x0F);
        let mut idx = [[0i16; 32]; 4];
        for (i, (a, b)) in [(0, 2), (1, 3), (4, 6), (5, 7)].into_iter().enumerate() {
            idx[i][..16].fill(a);
            idx[i][16..].fill(b);
        }
        let picks: [__m512i; 4] = std::array::from_fn(|i| _mm512_loadu_si512(idx[i].as_ptr() as *const _));
        // the first of each group of 4 sums, brought to the front
        let fronts = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        for (g, o) in out[..whole].chunks_exact_mut(8).enumerate() {
            let mut sums = _mm512_setzero_pd();
            for k in 0..nb {
                let x = xq.as_ptr().add(k * 256);
                let (mut heads, mut mins) = ([0u32; 8], [0u64; 8]);
                let mut folded = [_mm256_setzero_si256(); 8];
                for i in 0..8 {
                    let b = raw.as_ptr().add(((g * 8 + i) * nb + k) * Q4K_BLOCK);
                    let head = std::slice::from_raw_parts(b, 16);
                    heads[i] = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                    let (sc, mn) = q4k_scales(&head[4..]);
                    mins[i] = mn;
                    let sc = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc as i64)));
                    let mut acc = _mm512_setzero_si512();
                    for half in 0..2 {
                        let bytes = _mm512_loadu_si512(b.add(16 + half * 64) as *const _);
                        let lows = _mm512_and_si512(bytes, low4);
                        let highs = _mm512_and_si512(_mm512_srli_epi16::<4>(bytes), low4);
                        let x_low = _mm512_loadu_si512(x.add(half * 128) as *const _);
                        let x_high = _mm512_loadu_si512(x.add(half * 128 + 64) as *const _);
                        let m_low = _mm512_permutexvar_epi16(picks[half * 2], sc);
                        let m_high = _mm512_permutexvar_epi16(picks[half * 2 + 1], sc);
                        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(lows, x_low), m_low));
                        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(highs, x_high), m_high));
                    }
                    folded[i] = _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64::<1>(acc));
                }
                // 8 sums of 8 integers become the 8 `dots`, one per row, in row order
                let mut four = [_mm_setzero_si128(); 2];
                for (h, f) in four.iter_mut().zip(folded.chunks_exact(4)) {
                    let pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(f[0], f[1]), _mm256_hadd_epi32(f[2], f[3]));
                    *h = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256::<1>(pairs));
                }
                let dots = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(four[0]), four[1]);
                // the 8 `offs`: the 8 sums of the vector against the 8 offsets of each row
                let sums8 = _mm512_broadcast_i32x4(_mm_loadu_si128(xs.as_ptr().add(k * 8) as *const _));
                let mn = _mm512_loadu_si512(mins.as_ptr() as *const _);
                for (h, part) in four.iter_mut().zip([_mm512_castsi512_si256(mn), _mm512_extracti64x4_epi64::<1>(mn)]) {
                    let off = _mm512_madd_epi16(sums8, _mm512_cvtepu8_epi16(part));
                    let off = _mm512_add_epi32(off, _mm512_shuffle_epi32::<0b01_00_11_10>(off));
                    let off = _mm512_add_epi32(off, _mm512_shuffle_epi32::<0b10_11_00_01>(off));
                    *h = _mm512_castsi512_si128(_mm512_permutexvar_epi32(fronts, off));
                }
                let offs = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(four[0]), four[1]);
                // the two scales of each row, then the same operations as the row alone
                let both = _mm256_loadu_si256(heads.as_ptr() as *const _);
                let d = _mm256_cvtph_ps(_mm256_cvtepi32_epi16(both));
                let dmin = _mm256_cvtph_ps(_mm256_cvtepi32_epi16(_mm256_srli_epi32::<16>(both)));
                let v = _mm256_set1_ps(*xd.get_unchecked(k));
                let kept = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_mul_ps(d, v)), _mm512_cvtepi32_pd(dots));
                let shifted = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_mul_ps(dmin, v)), _mm512_cvtepi32_pd(offs));
                sums = _mm512_add_pd(sums, _mm512_sub_pd(kept, shifted));
            }
            _mm256_storeu_ps(o.as_mut_ptr(), _mm512_cvtpd_ps(sums));
        }
        if whole < out.len() {
            q4k_avx512(&raw[whole * nb * Q4K_BLOCK..], xq, xs, xd, &mut out[whole..]);
        }
    }
}

/// Q4_0: the computation of `MatMul::q40`, one group of 256 weights at a time. Each block of 32
/// weights gives an exact integer product; the 8 scales of the group are converted together.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]
unsafe fn q40_avx512(raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * Q4K_BLOCK && xq.len() >= nb * 256 && xs.len() >= nb * 8);
    let low4 = _mm_set1_epi8(0x0F);
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * Q4K_BLOCK);
                let x = xq.as_ptr().add(k * 256);
                let mut scales = [0u16; 8];
                let mut part = [_mm_setzero_si128(); 8];
                for j in 0..8 {
                    let sub = b.add(j * 18);
                    scales[j] = u16::from_le_bytes([*sub, *sub.add(1)]);
                    let bytes = _mm_loadu_si128(sub.add(2) as *const _);
                    let highs = _mm_and_si128(_mm_srli_epi16::<4>(bytes), low4);
                    let w = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_and_si128(bytes, low4)), highs);
                    let dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, _mm256_loadu_si256(x.add(SLOT[j] * 32) as *const _));
                    part[j] = _mm_add_epi32(_mm256_castsi256_si128(dot), _mm256_extracti128_si256::<1>(dot));
                }
                // the 8 integer products side by side
                let lo = _mm_hadd_epi32(_mm_hadd_epi32(part[0], part[1]), _mm_hadd_epi32(part[2], part[3]));
                let hi = _mm_hadd_epi32(_mm_hadd_epi32(part[4], part[5]), _mm_hadd_epi32(part[6], part[7]));
                let dots = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                let offs = _mm256_slli_epi32::<3>(_mm256_cvtepi16_epi32(_mm_loadu_si128(xs.as_ptr().add(k * 8) as *const _)));
                let dots = _mm512_cvtepi32_pd(_mm256_sub_epi32(dots, offs));
                let d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(scales.as_ptr() as *const _)), _mm256_set1_ps(xd[k]));
                let p = _mm512_mul_pd(_mm512_cvtps_pd(d), dots);
                // (p0 + p1) + (p2 + p3), then (p4 + p5) + (p6 + p7), then their sum
                let pairs = _mm256_hadd_pd(_mm512_castpd512_pd256(p), _mm512_extractf64x4_pd::<1>(p));
                let two = _mm_add_pd(_mm256_castpd256_pd128(pairs), _mm256_extractf128_pd::<1>(pairs));
                sum += _mm_cvtsd_f64(_mm_add_sd(two, _mm_unpackhi_pd(two, two)));
            }
        }
        *o = sum as f32;
    }
}

/// Q5_K: `q4k_avx512` with the fifth bit of each weight added to its nibble. The 32 bytes of
/// fifth bits serve the whole block: each half of a register reads its own bit of them.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q5k_avx512(raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
    const SIZE: usize = Packed::Q5K.block();
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * SIZE && xq.len() >= nb * 256 && xs.len() >= nb * 8);
    let (low4, sixteen) = (_mm512_set1_epi8(0x0F), _mm512_set1_epi8(16));
    let pick = |a: i16, b: i16| {
        let mut idx = [a; 32];
        idx[16..].fill(b);
        unsafe { _mm512_loadu_si512(idx.as_ptr() as *const _) }
    };
    let picks = [pick(0, 2), pick(1, 3), pick(4, 6), pick(5, 7)];
    let bit = |a: u32, b: u32| {
        let mut one = [1u8 << a; 64];
        one[32..].fill(1 << b);
        unsafe { _mm512_loadu_si512(one.as_ptr() as *const _) }
    };
    let bits = [bit(0, 2), bit(1, 3), bit(4, 6), bit(5, 7)];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * SIZE);
                let head = std::slice::from_raw_parts(b, 16);
                let d = f16(u16::from_le_bytes([head[0], head[1]]));
                let dmin = f16(u16::from_le_bytes([head[2], head[3]]));
                let (sc, mn) = q4k_scales(&head[4..]);
                let sc = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc as i64)));
                let fifth = _mm512_broadcast_i64x4(_mm256_loadu_si256(b.add(16) as *const _));
                let x = xq.as_ptr().add(k * 256);
                let mut acc = _mm512_setzero_si512();
                for half in 0..2 {
                    let bytes = _mm512_loadu_si512(b.add(48 + half * 64) as *const _);
                    let lows = _mm512_and_si512(bytes, low4);
                    let highs = _mm512_and_si512(_mm512_srli_epi16::<4>(bytes), low4);
                    let lows = _mm512_mask_add_epi8(lows, _mm512_test_epi8_mask(fifth, bits[half * 2]), lows, sixteen);
                    let highs = _mm512_mask_add_epi8(highs, _mm512_test_epi8_mask(fifth, bits[half * 2 + 1]), highs, sixteen);
                    let x_low = _mm512_loadu_si512(x.add(half * 128) as *const _);
                    let x_high = _mm512_loadu_si512(x.add(half * 128 + 64) as *const _);
                    let m_low = _mm512_permutexvar_epi16(picks[half * 2], sc);
                    let m_high = _mm512_permutexvar_epi16(picks[half * 2 + 1], sc);
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(lows, x_low), m_low));
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(highs, x_high), m_high));
                }
                let dots = _mm512_reduce_add_epi32(acc);
                let off = _mm_madd_epi16(_mm_loadu_si128(xs.as_ptr().add(k * 8) as *const _), _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn as i64)));
                let off = _mm_add_epi32(off, _mm_shuffle_epi32::<0b01_00_11_10>(off));
                let offs = _mm_cvtsi128_si32(_mm_add_epi32(off, _mm_shuffle_epi32::<0b10_11_00_01>(off)));
                sum += (d * xd[k]) as f64 * dots as f64 - (dmin * xd[k]) as f64 * offs as f64;
            }
        }
        *o = sum as f32;
    }
}

/// To repeat each of 4 multipliers, starting at number `from`, over the 8 pairs of weights it covers.
#[target_feature(enable = "avx512f")]
fn spread(from: i16) -> __m512i {
    let mut idx = [0i16; 32];
    idx.iter_mut().enumerate().for_each(|(i, v)| *v = from + i as i16 / 8);
    // SAFETY: 64 bytes are read from an array of 64 bytes.
    unsafe { _mm512_loadu_si512(idx.as_ptr() as *const _) }
}

/// Q6_K. A weight is `q − 32`, signed, and the 8-bit product wants one unsigned side: so each
/// pair of weights gives `q × x` (q from 0 to 63) minus 32 × the sum of its two activations,
/// which is prepared once for all the rows. The activations are put back in natural order: a
/// register of nibbles then covers 64 weights in a row, and 4 multipliers.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q6k_avx512(raw: &[u8], xq: &[i8], xd: &[f32], out: &mut [f32]) {
    const SIZE: usize = Packed::Q6K.block();
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * SIZE && xq.len() >= nb * 256);
    let mut x = vec![0i8; nb * 256];
    for (j, sub) in x.chunks_exact_mut(32).enumerate() {
        sub.copy_from_slice(&xq[j / 8 * 256 + SLOT[j % 8] * 32..][..32]);
    }
    let x32: Vec<i16> = x.chunks_exact(2).map(|p| 32 * (p[0] as i16 + p[1] as i16)).collect();
    let (low4, top) = (_mm512_set1_epi8(0x0F), _mm256_set1_epi8(0x30));
    let spreads = [spread(0), spread(4), spread(8), spread(12)];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above; `x` and `x32` hold `nb` blocks.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * SIZE);
                let sc = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const _)));
                let d = f16(u16::from_le_bytes([*b.add(208), *b.add(209)]));
                let mut acc = _mm512_setzero_si512();
                for half in 0..2 {
                    let nibbles = _mm512_loadu_si512(b.add(half * 64) as *const _);
                    let h = _mm256_loadu_si256(b.add(128 + half * 32) as *const _);
                    // the two high bits of the 4 groups of 32 weights, brought to bits 4 and 5
                    let (t0, t1) = (_mm256_and_si256(_mm256_slli_epi16::<4>(h), top), _mm256_and_si256(_mm256_slli_epi16::<2>(h), top));
                    let (t2, t3) = (_mm256_and_si256(h, top), _mm256_and_si256(_mm256_srli_epi16::<2>(h), top));
                    let lows = _mm512_or_si512(_mm512_and_si512(nibbles, low4), _mm512_inserti64x4::<1>(_mm512_castsi256_si512(t0), t1));
                    let highs = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(nibbles), low4), _mm512_inserti64x4::<1>(_mm512_castsi256_si512(t2), t3));
                    let at = k * 256 + half * 128;
                    let x_low = _mm512_loadu_si512(x.as_ptr().add(at) as *const _);
                    let x_high = _mm512_loadu_si512(x.as_ptr().add(at + 64) as *const _);
                    let p_low = _mm512_sub_epi16(_mm512_maddubs_epi16(lows, x_low), _mm512_loadu_si512(x32.as_ptr().add(at / 2) as *const _));
                    let p_high = _mm512_sub_epi16(_mm512_maddubs_epi16(highs, x_high), _mm512_loadu_si512(x32.as_ptr().add(at / 2 + 32) as *const _));
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p_low, _mm512_permutexvar_epi16(spreads[half * 2], sc)));
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p_high, _mm512_permutexvar_epi16(spreads[half * 2 + 1], sc)));
                }
                sum += (d * xd[k]) as f64 * _mm512_reduce_add_epi32(acc) as f64;
            }
        }
        *o = sum as f32;
    }
}

/// IQ4_XS. The weights come out of a 16-entry table, signed: the 8-bit product then takes the
/// absolute value of the activation, and the weight with its sign flipped where the activation
/// is negative. Both are prepared once for all the rows, the activations put in the order the
/// nibbles come out of the file: per half block, the first 16 weights of its 4 sub-blocks, then
/// the next 16 of each.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn iq4xs_avx512(raw: &[u8], xq: &[i8], xd: &[f32], out: &mut [f32]) {
    const SIZE: usize = Packed::Iq4Xs.block();
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * SIZE && xq.len() >= nb * 256);
    let (mut ax, mut neg) = (vec![0u8; nb * 256], vec![0u64; nb * 4]);
    for (g, group) in ax.chunks_exact_mut(64).enumerate() {
        let (block, half, part) = (g / 4, g / 2 % 2, g % 2);
        for s in 0..4 {
            let from = &xq[block * 256 + SLOT[half * 4 + s] * 32 + part * 16..][..16];
            for (i, &v) in from.iter().enumerate() {
                group[s * 16 + i] = v.unsigned_abs();
                neg[g] |= ((v < 0) as u64) << (s * 16 + i);
            }
        }
    }
    let low4 = _mm512_set1_epi8(0x0F);
    // SAFETY: 16 bytes are read from a table of 16 bytes.
    let table = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(IQ4NL.as_ptr() as *const _) });
    let spreads = [spread(0), spread(4)];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above; `ax` and `neg` hold `nb` blocks.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * SIZE);
                let head = std::slice::from_raw_parts(b, 8);
                let d = f16(u16::from_le_bytes([head[0], head[1]]));
                let hi = u16::from_le_bytes([head[2], head[3]]);
                let mut ls = [0i16; 8];
                for (j, l) in ls.iter_mut().enumerate() {
                    *l = ((head[4 + j / 2] >> (4 * (j % 2)) & 0xF) as i16 | ((hi >> (2 * j) & 3) as i16) << 4) - 32;
                }
                let sc = _mm512_castsi128_si512(_mm_loadu_si128(ls.as_ptr() as *const _));
                let mut acc = _mm512_setzero_si512();
                for half in 0..2 {
                    let nibbles = _mm512_loadu_si512(b.add(8 + half * 64) as *const _);
                    let first = _mm512_shuffle_epi8(table, _mm512_and_si512(nibbles, low4));
                    let next = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16::<4>(nibbles), low4));
                    let g = k * 4 + half * 2;
                    let first = _mm512_mask_sub_epi8(first, neg[g], _mm512_setzero_si512(), first);
                    let next = _mm512_mask_sub_epi8(next, neg[g + 1], _mm512_setzero_si512(), next);
                    let m = _mm512_permutexvar_epi16(spreads[half], sc);
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_loadu_si512(ax.as_ptr().add(g * 64) as *const _), first), m));
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_loadu_si512(ax.as_ptr().add(g * 64 + 64) as *const _), next), m));
                }
                sum += (d * xd[k]) as f64 * _mm512_reduce_add_epi32(acc) as f64;
            }
        }
        *o = sum as f32;
    }
}

/// MXFP4: the computation of `MatMul::mxfp4`, one group of 256 weights at a time. As for
/// IQ4_XS, the 8-bit product takes the absolute value of the activation and the weight with its
/// sign flipped where the activation is negative; the activations are put in the order the
/// nibbles come out of the file: per half group, the first 16 weights of its 4 blocks, then the
/// next 16 of each. A block of 32 weights then fills a quarter of a register: its 4 partial sums
/// are added, and the 8 integer products of the group meet their 8 scales as in `q40_avx512`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn mxfp4_avx512(raw: &[u8], xq: &[i8], xd: &[f32], out: &mut [f32]) {
    const SIZE: usize = Packed::Mxfp4.block();
    let nb = xd.len() / 8;
    assert!(raw.len() >= out.len() * nb * SIZE && xq.len() >= nb * 256 && xd.len() == nb * 8);
    let (mut ax, mut neg) = (vec![0u8; nb * 256], vec![0u64; nb * 4]);
    for (g, group) in ax.chunks_exact_mut(64).enumerate() {
        let (half, part) = (g / 2, g % 2);
        for s in 0..4 {
            let from = &xq[(half * 4 + s) * 32 + part * 16..][..16];
            for (i, &v) in from.iter().enumerate() {
                group[s * 16 + i] = v.unsigned_abs();
                neg[g] |= ((v < 0) as u64) << (s * 16 + i);
            }
        }
    }
    let low4 = _mm512_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    // SAFETY: 16 bytes are read from a table of 16 bytes.
    let table = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(FP4.as_ptr() as *const _) });
    // the first value of each quarter of two registers: the 8 products of a group
    let firsts = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above; `ax` and `neg` hold `nb` groups.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * SIZE);
                let mut scales = [0u32; 8];
                let mut dots = [zero; 2];
                for (half, dot) in dots.iter_mut().enumerate() {
                    let at = b.add(half * 68);
                    for s in 0..4 {
                        scales[half * 4 + s] = e8m0_half(*at.add(s * 17));
                    }
                    let block = |s: usize| _mm_loadu_si128(at.add(s * 17 + 1) as *const _);
                    let nibbles = _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(_mm512_inserti32x4::<1>(_mm512_castsi128_si512(block(0)), block(1)), block(2)), block(3));
                    let first = _mm512_shuffle_epi8(table, _mm512_and_si512(nibbles, low4));
                    let next = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16::<4>(nibbles), low4));
                    let g = k * 4 + half * 2;
                    let first = _mm512_mask_sub_epi8(first, neg[g], zero, first);
                    let next = _mm512_mask_sub_epi8(next, neg[g + 1], zero, next);
                    let sums = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(ax.as_ptr().add(g * 64) as *const _), first);
                    let sums = _mm512_dpbusd_epi32(sums, _mm512_loadu_si512(ax.as_ptr().add(g * 64 + 64) as *const _), next);
                    // the 4 sums of each quarter added: every value of a quarter becomes its total
                    let sums = _mm512_add_epi32(sums, _mm512_shuffle_epi32::<0b01_00_11_10>(sums));
                    *dot = _mm512_add_epi32(sums, _mm512_shuffle_epi32::<0b10_11_00_01>(sums));
                }
                let dots = _mm512_cvtepi32_pd(_mm512_castsi512_si256(_mm512_permutex2var_epi32(dots[0], firsts, dots[1])));
                let d = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_loadu_si256(scales.as_ptr() as *const _)), _mm256_loadu_ps(xd.as_ptr().add(k * 8)));
                let p = _mm512_mul_pd(_mm512_cvtps_pd(d), dots);
                // (p0 + p1) + (p2 + p3), then (p4 + p5) + (p6 + p7), then their sum
                let pairs = _mm256_hadd_pd(_mm512_castpd512_pd256(p), _mm512_extractf64x4_pd::<1>(p));
                let two = _mm_add_pd(_mm256_castpd256_pd128(pairs), _mm256_extractf128_pd::<1>(pairs));
                sum += _mm_cvtsd_f64(_mm_add_sd(two, _mm_unpackhi_pd(two, two)));
            }
        }
        *o = sum as f32;
    }
}

/// Q4_K, several vectors at once: each weight block is unpacked once (scales,
/// multipliers, nibbles) and serves 16 vectors. For each row and each vector
/// it is the `q4k_avx512` computation, block after block: the same bits.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q4ks_avx512(raw: &[u8], xs: &[(&[i8], &[i16], &[f32])], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let nb = first.2.len();
    let rows = out.len() / xs.len();
    assert!(out.len() == rows * xs.len() && raw.len() >= rows * nb * Q4K_BLOCK);
    assert!(xs.iter().all(|x| x.0.len() >= nb * 256 && x.1.len() >= nb * 8 && x.2.len() == nb));
    let low4 = _mm512_set1_epi8(0x0F);
    let pick = |a: i16, b: i16| {
        let mut idx = [a; 32];
        idx[16..].fill(b);
        unsafe { _mm512_loadu_si512(idx.as_ptr() as *const _) }
    };
    let picks = [pick(0, 2), pick(1, 3), pick(4, 6), pick(5, 7)];
    for (g, group) in xs.chunks(16).enumerate() {
        for r in 0..rows {
            let mut sums = [0f64; 16];
            for k in 0..nb {
                // SAFETY: the sizes are checked by the assertions above.
                unsafe {
                    let b = raw.as_ptr().add((r * nb + k) * Q4K_BLOCK);
                    let head = std::slice::from_raw_parts(b, 16);
                    let d = f16(u16::from_le_bytes([head[0], head[1]]));
                    let dmin = f16(u16::from_le_bytes([head[2], head[3]]));
                    let (sc, mn) = q4k_scales(&head[4..]);
                    let sc = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc as i64)));
                    let mn = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn as i64));
                    let bytes = [_mm512_loadu_si512(b.add(16) as *const _), _mm512_loadu_si512(b.add(80) as *const _)];
                    let lows = [_mm512_and_si512(bytes[0], low4), _mm512_and_si512(bytes[1], low4)];
                    let highs = [_mm512_and_si512(_mm512_srli_epi16::<4>(bytes[0]), low4), _mm512_and_si512(_mm512_srli_epi16::<4>(bytes[1]), low4)];
                    let scale: [__m512i; 4] = std::array::from_fn(|i| _mm512_permutexvar_epi16(picks[i], sc));
                    for (i, (xq, xsum, xd)) in group.iter().enumerate() {
                        let x = xq.as_ptr().add(k * 256);
                        let mut acc = _mm512_setzero_si512();
                        for half in 0..2 {
                            let x_low = _mm512_loadu_si512(x.add(half * 128) as *const _);
                            let x_high = _mm512_loadu_si512(x.add(half * 128 + 64) as *const _);
                            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(lows[half], x_low), scale[half * 2]));
                            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(highs[half], x_high), scale[half * 2 + 1]));
                        }
                        let dots = _mm512_reduce_add_epi32(acc);
                        let off = _mm_madd_epi16(_mm_loadu_si128(xsum.as_ptr().add(k * 8) as *const _), mn);
                        let off = _mm_add_epi32(off, _mm_shuffle_epi32::<0b01_00_11_10>(off));
                        let offs = _mm_cvtsi128_si32(_mm_add_epi32(off, _mm_shuffle_epi32::<0b10_11_00_01>(off)));
                        let xd = *xd.get_unchecked(k);
                        sums[i] += (d * xd) as f64 * dots as f64 - (dmin * xd) as f64 * offs as f64;
                    }
                }
            }
            for (i, &sum) in sums[..group.len()].iter().enumerate() {
                unsafe { *out.get_unchecked_mut((g * 16 + i) * rows + r) = sum as f32 };
            }
        }
    }
}

/// Floats: each row adds its products in column order, in double
/// precision. Two packs advance together, so the processor does not sit waiting for the
/// end of an addition.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn float_avx512<const BF16: bool>(w: *const u8, len: usize, x: &[f64], out: &mut [f32]) {
    let cols = x.len();
    let size = if BF16 { 2 } else { 4 };
    assert!(len >= out.len() * cols * size);
    // 16 weights of a column (one per row), in double precision: the first 8, the other 8.
    let load = |pack: usize, c: usize| unsafe {
        let at = w.add((pack * cols + c) * PACK * size);
        let v = if BF16 {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(at as *const _))))
        } else {
            _mm512_loadu_ps(at as *const f32)
        };
        (_mm512_cvtps_pd(_mm512_castps512_ps256(v)), _mm512_cvtps_pd(high_ps(v)))
    };
    // Product and sum in one instruction (`fmadd`), without changing a bit: both factors are
    // widened single-precision floats, so their product fits in 48 bits and is exact in double
    // precision. The instruction then rounds exactly what the addition used to round. This
    // requires `x` to contain only values representable in single precision.
    // The sum starts from −0, like that of the simple kernel (Rust's `sum`): if all the products
    // of a row are −0, the result is −0 on both sides.
    let start = _mm512_set1_pd(-0.0);
    let packs = out.len() / PACK;
    let mut pack = 0;
    while pack + 2 <= packs {
        let mut acc = [start; 4];
        for (c, &v) in x.iter().enumerate() {
            let v = _mm512_set1_pd(v);
            let (a, b) = load(pack, c);
            let (e, f) = load(pack + 1, c);
            acc[0] = _mm512_fmadd_pd(a, v, acc[0]);
            acc[1] = _mm512_fmadd_pd(b, v, acc[1]);
            acc[2] = _mm512_fmadd_pd(e, v, acc[2]);
            acc[3] = _mm512_fmadd_pd(f, v, acc[3]);
        }
        unsafe {
            store16(acc[0], acc[1], out.as_mut_ptr().add(pack * PACK));
            store16(acc[2], acc[3], out.as_mut_ptr().add((pack + 1) * PACK));
        }
        pack += 2;
    }
    if pack < packs {
        let mut acc = [start; 2];
        for (c, &v) in x.iter().enumerate() {
            let v = _mm512_set1_pd(v);
            let (a, b) = load(pack, c);
            acc[0] = _mm512_fmadd_pd(a, v, acc[0]);
            acc[1] = _mm512_fmadd_pd(b, v, acc[1]);
        }
        unsafe { store16(acc[0], acc[1], out.as_mut_ptr().add(pack * PACK)) };
    }
}

/// Q8_0, several vectors at once. The integer product needs one unsigned side: here these
/// are the activations, received shifted by 128 (from 1 to 255). The product is
/// then the true product plus 128 × the sum of the weights, a sum computed once per block for
/// all the vectors and subtracted. All of this is in integers, hence exact: the product of each
/// block is that of `q8_avx512`, and the rest of the computation is the same. The same bits.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn q8s_avx512(q: &[i8], d: &[u16], xs: &[(&[u8], &[f32])], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let nb = first.1.len();
    let per = out.len() / xs.len();
    assert!(out.len() == per * xs.len() && per % PACK == 0 && q.len() >= per / PACK * nb * 512 && d.len() >= per / PACK * nb * PACK);
    assert!(xs.iter().all(|x| x.0.len() >= nb * 32 && x.1.len() == nb));
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi8(1);
    for pack in 0..per / PACK {
        for (g, group) in xs.chunks(8).enumerate() {
            let mut acc = [_mm512_setzero_pd(); 16];
            for k in 0..nb {
                // SAFETY: the sizes are checked by the assertions above.
                unsafe {
                    let at = q.as_ptr().add((pack * nb + k) * 512);
                    let w: [__m512i; 8] = std::array::from_fn(|i| _mm512_loadu_si512(at.add(i * 64) as *const _));
                    // the sum of the 32 weights of each row, times 128
                    let extra = _mm512_slli_epi32::<7>(w.iter().fold(zero, |sum, &w| _mm512_dpbusd_epi32(sum, ones, w)));
                    let weights = _mm512_cvtph_ps(_mm256_loadu_si256(d.as_ptr().add((pack * nb + k) * PACK) as *const _));
                    for (i, (xu, xd)) in group.iter().enumerate() {
                        let x = xu.as_ptr().add(k * 32);
                        let mut dot = zero;
                        for (j, &w) in w.iter().enumerate() {
                            dot = _mm512_dpbusd_epi32(dot, _mm512_set1_epi32((x.add(j * 4) as *const i32).read_unaligned()), w);
                        }
                        let dot = _mm512_sub_epi32(dot, extra);
                        let scale = _mm512_mul_ps(weights, _mm512_set1_ps(*xd.get_unchecked(k)));
                        let dot_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dot));
                        let dot_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(dot));
                        acc[2 * i] = _mm512_add_pd(acc[2 * i], _mm512_mul_pd(dot_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(scale))));
                        acc[2 * i + 1] = _mm512_add_pd(acc[2 * i + 1], _mm512_mul_pd(dot_hi, _mm512_cvtps_pd(high_ps(scale))));
                    }
                }
            }
            for i in 0..group.len() {
                unsafe { store16(acc[2 * i], acc[2 * i + 1], out.as_mut_ptr().add((g * 8 + i) * per + pack * PACK)) };
            }
        }
    }
}

/// Floats, several vectors at once: the 16 weights of a column are widened once
/// and serve 8 vectors, each with its two sums. For each row and each vector
/// it is the `float_avx512` computation, in the same order: the same bits.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn floats_avx512<const BF16: bool>(w: *const u8, len: usize, xs: &[&[f64]], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let cols = first.len();
    let size = if BF16 { 2 } else { 4 };
    let per = out.len() / xs.len();
    assert!(out.len() == per * xs.len() && per % PACK == 0 && len >= per * cols * size && xs.iter().all(|x| x.len() == cols));
    let start = _mm512_set1_pd(-0.0);
    for pack in 0..per / PACK {
        for (g, group) in xs.chunks(8).enumerate() {
            let mut acc = [start; 16];
            for c in 0..cols {
                // SAFETY: the sizes are checked by the assertion above.
                unsafe {
                    let at = w.add((pack * cols + c) * PACK * size);
                    let v = if BF16 {
                        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(at as *const _))))
                    } else {
                        _mm512_loadu_ps(at as *const f32)
                    };
                    let (a, b) = (_mm512_cvtps_pd(_mm512_castps512_ps256(v)), _mm512_cvtps_pd(high_ps(v)));
                    for (i, x) in group.iter().enumerate() {
                        let x = _mm512_set1_pd(*x.get_unchecked(c));
                        acc[2 * i] = _mm512_fmadd_pd(a, x, acc[2 * i]);
                        acc[2 * i + 1] = _mm512_fmadd_pd(b, x, acc[2 * i + 1]);
                    }
                }
            }
            for i in 0..group.len() {
                unsafe { store16(acc[2 * i], acc[2 * i + 1], out.as_mut_ptr().add((g * 8 + i) * per + pack * PACK)) };
            }
        }
    }
}

/// `bf16_single` for `M` vectors and `S` packs of rows at once: S × M sums advance together,
/// each in its register, so the processor never waits for the end of an addition. The 16
/// weights of a column are loaded and widened once and serve the M vectors. Does the packs
/// from `pack` on, `S` by `S`, and returns the first one it left. The outputs of vector `i`
/// start at `out + i × per`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn single_avx512<const S: usize, const M: usize>(w: *const u16, cols: usize, mut pack: usize, packs: usize, xs: &[&[f32]], out: *mut f32, per: usize) -> usize {
    let x: [*const f32; M] = std::array::from_fn(|i| xs[i].as_ptr());
    while pack + S <= packs {
        let mut acc = [[_mm512_setzero_ps(); M]; S];
        for c in 0..cols {
            for (s, sums) in acc.iter_mut().enumerate() {
                // SAFETY: the caller checked that `w` holds `packs` packs of `cols` columns and each vector `cols` values.
                unsafe {
                    let at = w.add(((pack + s) * cols + c) * PACK);
                    let v = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(at as *const _))));
                    for (sum, x) in sums.iter_mut().zip(&x) {
                        *sum = _mm512_fmadd_ps(v, _mm512_set1_ps(*x.add(c)), *sum);
                    }
                }
            }
        }
        for (s, sums) in acc.iter().enumerate() {
            for (i, &sum) in sums.iter().enumerate() {
                // SAFETY: the caller checked that `out` holds `per` ≥ `packs × 16` values per vector.
                unsafe { _mm512_storeu_ps(out.add(i * per + (pack + s) * PACK), sum) };
            }
        }
        pack += S;
    }
    pack
}

/// `bf16_single`: the vectors by 12, 6, 3, 2 or 1, with enough packs of rows at once for at
/// least four sums to advance together (see `single_avx512`); the packs left over go one by one.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn bf16_single_avx512(w: &[u16], xs: &[&[f32]], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let cols = first.len();
    let per = out.len() / xs.len();
    assert!(out.len() == per * xs.len() && per % PACK == 0 && w.len() >= per * cols && xs.iter().all(|x| x.len() == cols));
    let packs = per / PACK;
    let (w, mut i) = (w.as_ptr(), 0);
    while i < xs.len() {
        // SAFETY: sizes checked by the assertion above; `M` vectors are left from `i` on.
        unsafe {
            let o = out.as_mut_ptr().add(i * per);
            i += match xs.len() - i {
                12.. => {
                    let at = single_avx512::<2, 12>(w, cols, 0, packs, &xs[i..], o, per);
                    single_avx512::<1, 12>(w, cols, at, packs, &xs[i..], o, per);
                    12
                }
                6.. => {
                    let at = single_avx512::<2, 6>(w, cols, 0, packs, &xs[i..], o, per);
                    single_avx512::<1, 6>(w, cols, at, packs, &xs[i..], o, per);
                    6
                }
                3.. => {
                    let at = single_avx512::<2, 3>(w, cols, 0, packs, &xs[i..], o, per);
                    single_avx512::<1, 3>(w, cols, at, packs, &xs[i..], o, per);
                    3
                }
                2 => {
                    let at = single_avx512::<4, 2>(w, cols, 0, packs, &xs[i..], o, per);
                    single_avx512::<1, 2>(w, cols, at, packs, &xs[i..], o, per);
                    2
                }
                _ => {
                    let at = single_avx512::<4, 1>(w, cols, 0, packs, &xs[i..], o, per);
                    single_avx512::<1, 1>(w, cols, at, packs, &xs[i..], o, per);
                    1
                }
            };
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn rank1_avx512(w: &mut [f32], x: &[f32], e: &[f32]) {
    assert!(w.len() == x.len() * e.len() && e.len() % PACK == 0);
    for (pack, e) in w.chunks_exact_mut(x.len() * PACK).zip(e.chunks_exact(PACK)) {
        // SAFETY: `pack` holds `x.len()` columns of 16 floats, `e` holds 16.
        unsafe {
            let e = _mm512_loadu_ps(e.as_ptr());
            for (c, &v) in x.iter().enumerate() {
                let at = pack.as_mut_ptr().add(c * PACK);
                _mm512_storeu_ps(at, _mm512_add_ps(_mm512_loadu_ps(at), _mm512_mul_ps(_mm512_set1_ps(v), e)));
            }
        }
    }
}

impl MatMul for Avx512 {
    fn name(&self) -> &'static str {
        "AVX-512"
    }

    fn rank1(&self, w: &mut [f32], x: &[f32], e: &[f32]) {
        unsafe { rank1_avx512(w, x, e) }
    }

    // SAFETY (all of them): an `Avx512` exists only if `detect` saw the instructions.
    fn q8(&self, q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]) {
        unsafe { q8_avx512(q, d, xq, xd, out) }
    }

    fn q4k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q4k_avx512(raw, xq, xs, xd, out) }
    }

    fn q40(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q40_avx512(raw, xq, xs, xd, out) }
    }

    fn q5k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q5k_avx512(raw, xq, xs, xd, out) }
    }

    fn q6k(&self, raw: &[u8], xq: &[i8], _xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q6k_avx512(raw, xq, xd, out) }
    }

    fn iq4xs(&self, raw: &[u8], xq: &[i8], _xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { iq4xs_avx512(raw, xq, xd, out) }
    }

    fn mxfp4(&self, raw: &[u8], xq: &[i8], xd: &[f32], out: &mut [f32]) {
        unsafe { mxfp4_avx512(raw, xq, xd, out) }
    }

    fn f32(&self, w: &[f32], x: &[f64], out: &mut [f32]) {
        unsafe { float_avx512::<false>(w.as_ptr() as *const u8, w.len() * 4, x, out) }
    }

    fn bf16(&self, w: &[u16], x: &[f64], out: &mut [f32]) {
        unsafe { float_avx512::<true>(w.as_ptr() as *const u8, w.len() * 2, x, out) }
    }

    fn q4k_many(&self, raw: &[u8], xs: &[(&[i8], &[i16], &[f32])], out: &mut [f32]) {
        unsafe { q4ks_avx512(raw, xs, out) }
    }

    fn q8_many(&self, q: &[i8], d: &[u16], xs: &[(&[u8], &[f32])], out: &mut [f32]) {
        unsafe { q8s_avx512(q, d, xs, out) }
    }

    fn f32_many(&self, w: &[f32], xs: &[&[f64]], out: &mut [f32]) {
        unsafe { floats_avx512::<false>(w.as_ptr() as *const u8, w.len() * 4, xs, out) }
    }

    fn bf16_many(&self, w: &[u16], xs: &[&[f64]], out: &mut [f32]) {
        unsafe { floats_avx512::<true>(w.as_ptr() as *const u8, w.len() * 2, xs, out) }
    }

    fn bf16_single(&self, w: &[u16], xs: &[&[f32]], out: &mut [f32]) {
        unsafe { bf16_single_avx512(w, xs, out) }
    }
}

/// The AVX2 kernel (with FMA and F16C), for processors without AVX-512. It has no instruction for
/// the 8-bit integer products: they go through `maddubs` (pairs of products, on 16 bits) then
/// `madd`. That stays exact as long as no pair can reach the 16-bit limit; the bound is written
/// at each use. Registers hold 8 rows, so a pack of 16 rows takes two.
pub struct Avx2(());

impl Avx2 {
    /// Returns the kernel if the processor has what it takes.
    pub fn detect() -> Option<Avx2> {
        let ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        ok.then_some(Avx2(()))
    }
}

/// The sum of the 8 integers of a register.
#[inline]
#[target_feature(enable = "avx2")]
fn sum8(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)))
}

/// Packs 16 double-precision sums (4 registers of 4) into 16 floats, rounded as `as f32` does.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store16_avx2(acc: &[__m256d], out: *mut f32) {
    for (i, &v) in acc[..4].iter().enumerate() {
        unsafe { _mm_storeu_ps(out.add(i * 4), _mm256_cvtpd_ps(v)) };
    }
}

/// The 32 weights × 32 activations of a Q8_0 block for 16 rows: 8 rows in each register returned.
/// `x` points to the 32 activations as signed bytes when `flip` is zero, shifted by 128 when
/// `flip` is 0x80 in every byte.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q8_block_avx2(at: *const i8, x: *const u8, flip: __m256i) -> (__m256i, __m256i) {
    let ones = _mm256_set1_epi16(1);
    let (mut lo, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    for g in 0..8 {
        // SAFETY: the caller guarantees 512 bytes at `at` and 32 at `x`.
        unsafe {
            let v = _mm256_xor_si256(_mm256_set1_epi32((x.add(g * 4) as *const i32).read_unaligned()), flip);
            let a = _mm256_loadu_si256(at.add(g * 64) as *const _);
            let b = _mm256_loadu_si256(at.add(g * 64 + 32) as *const _);
            // One side must be unsigned: |weight|, and the sign moves to the activation.
            // |weight| ≤ 128 and |activation| ≤ 127: a pair is at most 32 512, below 32 767.
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(v, a)), ones));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(b), _mm256_sign_epi8(v, b)), ones));
        }
    }
    (lo, hi)
}

/// Adds to the 16 sums of a pack (4 registers of 4) the products of a Q8_0 block by their scales.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q8_add_avx2(acc: &mut [__m256d], dot: (__m256i, __m256i), scales: *const u16, xd: f32) {
    // SAFETY: the caller guarantees 16 scales at `scales`.
    unsafe {
        let xd = _mm256_set1_ps(xd);
        let lo = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(scales as *const _)), xd);
        let hi = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(scales.add(8) as *const _)), xd);
        acc[0] = _mm256_add_pd(acc[0], _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(dot.0)), _mm256_cvtps_pd(_mm256_castps256_ps128(lo))));
        acc[1] = _mm256_add_pd(acc[1], _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(dot.0)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(lo))));
        acc[2] = _mm256_add_pd(acc[2], _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(dot.1)), _mm256_cvtps_pd(_mm256_castps256_ps128(hi))));
        acc[3] = _mm256_add_pd(acc[3], _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(dot.1)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(hi))));
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_avx2(q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(q.len() >= out.len() / PACK * nb * 512 && d.len() >= out.len() / PACK * nb * PACK && xq.len() >= nb * 32);
    for (pack, o) in out.chunks_exact_mut(PACK).enumerate() {
        let mut acc = [_mm256_setzero_pd(); 4];
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let dot = q8_block_avx2(q.as_ptr().add((pack * nb + k) * 512), xq.as_ptr().add(k * 32) as *const u8, _mm256_setzero_si256());
                q8_add_avx2(&mut acc, dot, d.as_ptr().add((pack * nb + k) * PACK), xd[k]);
            }
        }
        unsafe { store16_avx2(&acc, o.as_mut_ptr()) };
    }
}

/// Q8_0, several vectors at once: the activations arrive shifted by 128 and are shifted back, then
/// it is the `q8_avx2` computation, block after block, two vectors sharing each pass over the
/// weights. The same bits.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8s_avx2(q: &[i8], d: &[u16], xs: &[(&[u8], &[f32])], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let nb = first.1.len();
    let per = out.len() / xs.len();
    assert!(out.len() == per * xs.len() && per % PACK == 0 && q.len() >= per / PACK * nb * 512 && d.len() >= per / PACK * nb * PACK);
    assert!(xs.iter().all(|x| x.0.len() >= nb * 32 && x.1.len() == nb));
    let flip = _mm256_set1_epi8(-128);
    for pack in 0..per / PACK {
        for (g, group) in xs.chunks(2).enumerate() {
            let mut acc = [_mm256_setzero_pd(); 8];
            for k in 0..nb {
                for (i, (xu, xd)) in group.iter().enumerate() {
                    // SAFETY: the sizes are checked by the assertions above.
                    unsafe {
                        let dot = q8_block_avx2(q.as_ptr().add((pack * nb + k) * 512), xu.as_ptr().add(k * 32), flip);
                        q8_add_avx2(&mut acc[4 * i..], dot, d.as_ptr().add((pack * nb + k) * PACK), *xd.get_unchecked(k));
                    }
                }
            }
            for i in 0..group.len() {
                unsafe { store16_avx2(&acc[4 * i..], out.as_mut_ptr().add((g * 2 + i) * per + pack * PACK)) };
            }
        }
    }
}

/// A Q4_K block unpacked for the products: the nibbles of its 4 groups of 32 bytes (low, high)
/// and the multiplier of each of its 8 sub-blocks, repeated across a register.
struct Q4kBlock {
    lows: [__m256i; 4],
    highs: [__m256i; 4],
    m_low: [__m256i; 4],
    m_high: [__m256i; 4],
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4k_unpack_avx2(b: *const u8, sc: u64) -> Q4kBlock {
    let low4 = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut block = Q4kBlock { lows: [zero; 4], highs: [zero; 4], m_low: [zero; 4], m_high: [zero; 4] };
    for c in 0..4 {
        // SAFETY: the caller guarantees a whole block (144 bytes) at `b`.
        let bytes = unsafe { _mm256_loadu_si256(b.add(16 + c * 32) as *const _) };
        block.lows[c] = _mm256_and_si256(bytes, low4);
        block.highs[c] = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), low4);
        // group c carries sub-block 2c in its low nibbles and 2c + 1 in its high nibbles
        block.m_low[c] = _mm256_set1_epi16((sc >> (16 * c) & 0xFF) as i16);
        block.m_high[c] = _mm256_set1_epi16((sc >> (16 * c + 8) & 0xFF) as i16);
    }
    block
}

/// The integer part of a Q4_K block against 256 activations: the sum, over the 8 sub-blocks,
/// of (nibbles × activations) × multiplier.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4k_dots_avx2(block: &Q4kBlock, x: *const i8) -> i32 {
    let mut acc = _mm256_setzero_si256();
    for c in 0..4 {
        // SAFETY: the caller guarantees 256 activations at `x`.
        unsafe {
            let x_low = _mm256_loadu_si256(x.add(SLOT[2 * c] * 32) as *const _);
            let x_high = _mm256_loadu_si256(x.add(SLOT[2 * c + 1] * 32) as *const _);
            // nibble ≤ 15 and |activation| ≤ 128: a pair is at most 3 840; times a multiplier ≤ 63,
            // two pairs make at most 483 840 per 32-bit integer.
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(block.lows[c], x_low), block.m_low[c]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(block.highs[c], x_high), block.m_high[c]));
        }
    }
    sum8(acc)
}

/// The offset part of a Q4_K block: the sum, over the 8 sub-blocks, of (sum of the activations) × offset.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4k_offs_avx2(xs: *const i16, mn: __m128i) -> i32 {
    // SAFETY: the caller guarantees 8 sums at `xs`.
    let off = _mm_madd_epi16(unsafe { _mm_loadu_si128(xs as *const _) }, mn);
    let off = _mm_add_epi32(off, _mm_shuffle_epi32::<0b01_00_11_10>(off));
    _mm_cvtsi128_si32(_mm_add_epi32(off, _mm_shuffle_epi32::<0b10_11_00_01>(off)))
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k_avx2(raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * Q4K_BLOCK && xq.len() >= nb * 256 && xs.len() >= nb * 8);
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * Q4K_BLOCK);
                let head = std::slice::from_raw_parts(b, 16);
                let d = f16(u16::from_le_bytes([head[0], head[1]]));
                let dmin = f16(u16::from_le_bytes([head[2], head[3]]));
                let (sc, mn) = q4k_scales(&head[4..]);
                let dots = q4k_dots_avx2(&q4k_unpack_avx2(b, sc), xq.as_ptr().add(k * 256));
                let offs = q4k_offs_avx2(xs.as_ptr().add(k * 8), _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn as i64)));
                sum += (d * xd[k]) as f64 * dots as f64 - (dmin * xd[k]) as f64 * offs as f64;
            }
        }
        *o = sum as f32;
    }
}

/// Q4_K, several vectors at once: each weight block is unpacked once and serves 16 vectors.
/// For each row and each vector it is the `q4k_avx2` computation, block after block: the same bits.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4ks_avx2(raw: &[u8], xs: &[(&[i8], &[i16], &[f32])], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let nb = first.2.len();
    let rows = out.len() / xs.len();
    assert!(out.len() == rows * xs.len() && raw.len() >= rows * nb * Q4K_BLOCK);
    assert!(xs.iter().all(|x| x.0.len() >= nb * 256 && x.1.len() >= nb * 8 && x.2.len() == nb));
    for (g, group) in xs.chunks(16).enumerate() {
        for r in 0..rows {
            let mut sums = [0f64; 16];
            for k in 0..nb {
                // SAFETY: the sizes are checked by the assertions above.
                unsafe {
                    let b = raw.as_ptr().add((r * nb + k) * Q4K_BLOCK);
                    let head = std::slice::from_raw_parts(b, 16);
                    let d = f16(u16::from_le_bytes([head[0], head[1]]));
                    let dmin = f16(u16::from_le_bytes([head[2], head[3]]));
                    let (sc, mn) = q4k_scales(&head[4..]);
                    let block = q4k_unpack_avx2(b, sc);
                    let mn = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn as i64));
                    for (i, (xq, xsum, xd)) in group.iter().enumerate() {
                        let dots = q4k_dots_avx2(&block, xq.as_ptr().add(k * 256));
                        let offs = q4k_offs_avx2(xsum.as_ptr().add(k * 8), mn);
                        let xd = *xd.get_unchecked(k);
                        sums[i] += (d * xd) as f64 * dots as f64 - (dmin * xd) as f64 * offs as f64;
                    }
                }
            }
            for (i, &sum) in sums[..group.len()].iter().enumerate() {
                unsafe { *out.get_unchecked_mut((g * 16 + i) * rows + r) = sum as f32 };
            }
        }
    }
}

/// Q4_0: the computation of `MatMul::q40`, one group of 256 weights at a time, as `q40_avx512` does.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q40_avx2(raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
    let nb = xd.len();
    assert!(raw.len() >= out.len() * nb * Q4K_BLOCK && xq.len() >= nb * 256 && xs.len() >= nb * 8);
    let low4 = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f64;
        for k in 0..nb {
            // SAFETY: the sizes are checked by the assertion above.
            unsafe {
                let b = raw.as_ptr().add((r * nb + k) * Q4K_BLOCK);
                let x = xq.as_ptr().add(k * 256);
                let mut scales = [0u16; 8];
                let mut part = [_mm_setzero_si128(); 8];
                for j in 0..8 {
                    let sub = b.add(j * 18);
                    scales[j] = u16::from_le_bytes([*sub, *sub.add(1)]);
                    let bytes = _mm_loadu_si128(sub.add(2) as *const _);
                    let highs = _mm_and_si128(_mm_srli_epi16::<4>(bytes), low4);
                    let w = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_and_si128(bytes, low4)), highs);
                    // nibble ≤ 15 and |activation| ≤ 128: a pair is at most 3 840
                    let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_loadu_si256(x.add(SLOT[j] * 32) as *const _)), ones);
                    part[j] = _mm_add_epi32(_mm256_castsi256_si128(dot), _mm256_extracti128_si256::<1>(dot));
                }
                // the 8 integer products side by side, 4 and 4
                let lo = _mm_hadd_epi32(_mm_hadd_epi32(part[0], part[1]), _mm_hadd_epi32(part[2], part[3]));
                let hi = _mm_hadd_epi32(_mm_hadd_epi32(part[4], part[5]), _mm_hadd_epi32(part[6], part[7]));
                let offs = _mm256_slli_epi32::<3>(_mm256_cvtepi16_epi32(_mm_loadu_si128(xs.as_ptr().add(k * 8) as *const _)));
                let dots_lo = _mm256_cvtepi32_pd(_mm_sub_epi32(lo, _mm256_castsi256_si128(offs)));
                let dots_hi = _mm256_cvtepi32_pd(_mm_sub_epi32(hi, _mm256_extracti128_si256::<1>(offs)));
                let d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(scales.as_ptr() as *const _)), _mm256_set1_ps(xd[k]));
                let p_lo = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(d)), dots_lo);
                let p_hi = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(d)), dots_hi);
                // (p0 + p1) + (p2 + p3), then (p4 + p5) + (p6 + p7), then their sum
                let pairs = _mm256_hadd_pd(p_lo, p_hi);
                let two = _mm_add_pd(_mm256_castpd256_pd128(pairs), _mm256_extractf128_pd::<1>(pairs));
                sum += _mm_cvtsd_f64(_mm_add_sd(two, _mm_unpackhi_pd(two, two)));
            }
        }
        *o = sum as f32;
    }
}

/// 16 weights of a column (one per row), in double precision: 4 registers of 4.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn widen16_avx2<const BF16: bool>(at: *const u8) -> [__m256d; 4] {
    // SAFETY: the caller guarantees 16 weights at `at`.
    unsafe {
        let (lo, hi) = if BF16 {
            let v = _mm256_loadu_si256(at as *const _);
            (
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)))),
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(v)))),
            )
        } else {
            (_mm256_loadu_ps(at as *const f32), _mm256_loadu_ps((at as *const f32).add(8)))
        };
        [
            _mm256_cvtps_pd(_mm256_castps256_ps128(lo)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(lo)),
            _mm256_cvtps_pd(_mm256_castps256_ps128(hi)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(hi)),
        ]
    }
}

/// Floats: each row adds its products in column order, in double precision, as `float_avx512`
/// does (product and sum in one instruction, exact for the same reason, and a sum that starts
/// from −0). Two packs advance together: 8 independent sums.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_avx2<const BF16: bool>(w: *const u8, len: usize, x: &[f64], out: &mut [f32]) {
    let cols = x.len();
    let size = if BF16 { 2 } else { 4 };
    assert!(len >= out.len() * cols * size);
    let start = _mm256_set1_pd(-0.0);
    let packs = out.len() / PACK;
    let mut pack = 0;
    while pack + 2 <= packs {
        let mut acc = [start; 8];
        for (c, &v) in x.iter().enumerate() {
            let v = _mm256_set1_pd(v);
            // SAFETY: the sizes are checked by the assertion above.
            let (a, b) = unsafe { (widen16_avx2::<BF16>(w.add((pack * cols + c) * PACK * size)), widen16_avx2::<BF16>(w.add(((pack + 1) * cols + c) * PACK * size))) };
            for i in 0..4 {
                acc[i] = _mm256_fmadd_pd(a[i], v, acc[i]);
                acc[4 + i] = _mm256_fmadd_pd(b[i], v, acc[4 + i]);
            }
        }
        unsafe {
            store16_avx2(&acc, out.as_mut_ptr().add(pack * PACK));
            store16_avx2(&acc[4..], out.as_mut_ptr().add((pack + 1) * PACK));
        }
        pack += 2;
    }
    if pack < packs {
        let mut acc = [start; 4];
        for (c, &v) in x.iter().enumerate() {
            let v = _mm256_set1_pd(v);
            let a = unsafe { widen16_avx2::<BF16>(w.add((pack * cols + c) * PACK * size)) };
            for i in 0..4 {
                acc[i] = _mm256_fmadd_pd(a[i], v, acc[i]);
            }
        }
        unsafe { store16_avx2(&acc, out.as_mut_ptr().add(pack * PACK)) };
    }
}

/// Floats, several vectors at once: the 16 weights of a column are widened once and serve
/// 2 vectors, each with its 4 sums. For each row and each vector it is the `float_avx2`
/// computation, in the same order: the same bits.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn floats_avx2<const BF16: bool>(w: *const u8, len: usize, xs: &[&[f64]], out: &mut [f32]) {
    let Some(first) = xs.first() else { return };
    let cols = first.len();
    let size = if BF16 { 2 } else { 4 };
    let per = out.len() / xs.len();
    assert!(out.len() == per * xs.len() && per % PACK == 0 && len >= per * cols * size && xs.iter().all(|x| x.len() == cols));
    let start = _mm256_set1_pd(-0.0);
    for pack in 0..per / PACK {
        for (g, group) in xs.chunks(2).enumerate() {
            let mut acc = [start; 8];
            for c in 0..cols {
                // SAFETY: the sizes are checked by the assertion above.
                let a = unsafe { widen16_avx2::<BF16>(w.add((pack * cols + c) * PACK * size)) };
                for (i, x) in group.iter().enumerate() {
                    let v = _mm256_set1_pd(unsafe { *x.get_unchecked(c) });
                    for j in 0..4 {
                        acc[4 * i + j] = _mm256_fmadd_pd(a[j], v, acc[4 * i + j]);
                    }
                }
            }
            for i in 0..group.len() {
                unsafe { store16_avx2(&acc[4 * i..], out.as_mut_ptr().add((g * 2 + i) * per + pack * PACK)) };
            }
        }
    }
}

/// Product then sum, in single precision, as two separate instructions: the function does not
/// enable `fma`, so the two cannot be merged into one rounding.
#[target_feature(enable = "avx2")]
unsafe fn rank1_avx2(w: &mut [f32], x: &[f32], e: &[f32]) {
    assert!(w.len() == x.len() * e.len() && e.len() % PACK == 0);
    for (pack, e) in w.chunks_exact_mut(x.len() * PACK).zip(e.chunks_exact(PACK)) {
        // SAFETY: `pack` holds `x.len()` columns of 16 floats, `e` holds 16.
        unsafe {
            let (e_lo, e_hi) = (_mm256_loadu_ps(e.as_ptr()), _mm256_loadu_ps(e.as_ptr().add(8)));
            for (c, &v) in x.iter().enumerate() {
                let at = pack.as_mut_ptr().add(c * PACK);
                let v = _mm256_set1_ps(v);
                _mm256_storeu_ps(at, _mm256_add_ps(_mm256_loadu_ps(at), _mm256_mul_ps(v, e_lo)));
                _mm256_storeu_ps(at.add(8), _mm256_add_ps(_mm256_loadu_ps(at.add(8)), _mm256_mul_ps(v, e_hi)));
            }
        }
    }
}

impl MatMul for Avx2 {
    fn name(&self) -> &'static str {
        "AVX2"
    }

    // SAFETY (all): an `Avx2` exists only if `detect` saw the instructions.
    fn rank1(&self, w: &mut [f32], x: &[f32], e: &[f32]) {
        unsafe { rank1_avx2(w, x, e) }
    }

    fn q8(&self, q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]) {
        unsafe { q8_avx2(q, d, xq, xd, out) }
    }

    fn q4k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q4k_avx2(raw, xq, xs, xd, out) }
    }

    fn q40(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q40_avx2(raw, xq, xs, xd, out) }
    }

    fn f32(&self, w: &[f32], x: &[f64], out: &mut [f32]) {
        unsafe { float_avx2::<false>(w.as_ptr() as *const u8, w.len() * 4, x, out) }
    }

    fn bf16(&self, w: &[u16], x: &[f64], out: &mut [f32]) {
        unsafe { float_avx2::<true>(w.as_ptr() as *const u8, w.len() * 2, x, out) }
    }

    fn q4k_many(&self, raw: &[u8], xs: &[(&[i8], &[i16], &[f32])], out: &mut [f32]) {
        unsafe { q4ks_avx2(raw, xs, out) }
    }

    fn q8_many(&self, q: &[i8], d: &[u16], xs: &[(&[u8], &[f32])], out: &mut [f32]) {
        unsafe { q8s_avx2(q, d, xs, out) }
    }

    fn f32_many(&self, w: &[f32], xs: &[&[f64]], out: &mut [f32]) {
        unsafe { floats_avx2::<false>(w.as_ptr() as *const u8, w.len() * 4, xs, out) }
    }

    fn bf16_many(&self, w: &[u16], xs: &[&[f64]], out: &mut [f32]) {
        unsafe { floats_avx2::<true>(w.as_ptr() as *const u8, w.len() * 2, xs, out) }
    }
}

/// The kernel asked for with `--kernel`: 0 the fastest this processor can run, 1 the simple
/// kernel, 2 the AVX2 kernel even where AVX-512 is available.
pub static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// For a row of signs: in each of the three column groups (`masks`, three times the
/// row length), the number of columns where the sign of the weight opposes `sign`.
pub fn against(row: &[u64], sign: &[u64], masks: &[u64]) -> [u32; 3] {
    let n = row.len();
    let mut out = [0u32; 3];
    for i in 0..n {
        let x = row[i] ^ sign[i];
        out[0] += (x & masks[i]).count_ones();
        out[1] += (x & masks[n + i]).count_ones();
        out[2] += (x & masks[2 * n + i]).count_ones();
    }
    out
}

/// True if `against_fast` can be used on this processor (and no other kernel was asked for).
pub fn can_count() -> bool {
    FORCED.load(std::sync::atomic::Ordering::Relaxed) == 0 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq")
}

/// `against` by 512-bit words: the same numbers. Row length a multiple of 8.
///
/// # Safety
/// Only if `can_count()` is true.
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
pub unsafe fn against_fast(row: &[u64], sign: &[u64], masks: &[u64]) -> [u32; 3] {
    let n = row.len();
    assert!(n % 8 == 0 && sign.len() >= n && masks.len() >= 3 * n);
    let mut acc = [_mm512_setzero_si512(); 3];
    for i in (0..n).step_by(8) {
        // SAFETY: the sizes are checked by the assertion above.
        unsafe {
            let x = _mm512_xor_si512(_mm512_loadu_si512(row.as_ptr().add(i) as *const _), _mm512_loadu_si512(sign.as_ptr().add(i) as *const _));
            for g in 0..3 {
                let m = _mm512_loadu_si512(masks.as_ptr().add(g * n + i) as *const _);
                acc[g] = _mm512_add_epi64(acc[g], _mm512_popcnt_epi64(_mm512_and_si512(x, m)));
            }
        }
    }
    [0, 1, 2].map(|g| _mm512_reduce_add_epi64(acc[g]) as u32)
}

/// The kernel in use: the fastest this processor can run, unless `--kernel` asked for another.
pub fn kernel() -> &'static dyn MatMul {
    static WIDE: std::sync::OnceLock<Option<Avx512>> = std::sync::OnceLock::new();
    static HALF: std::sync::OnceLock<Option<Avx2>> = std::sync::OnceLock::new();
    let forced = FORCED.load(std::sync::atomic::Ordering::Relaxed);
    if forced == 1 {
        return &Simple;
    }
    if forced == 0 {
        if let Some(k) = WIDE.get_or_init(Avx512::detect) {
            return k;
        }
    }
    match HALF.get_or_init(Avx2::detect) {
        Some(k) => k,
        None => &Simple,
    }
}

/// Q4_K three ways on the same weights and the same vector: the simple kernel, the AVX-512
/// kernel one row at a time, the AVX-512 kernel 8 rows at a time. Row counts on both sides of
/// a multiple of 8, weights and activations at their bounds one time in two. Returns how many
/// results were compared with the simple kernel and how many differ. The `Avx512` is the proof
/// that the processor has the instructions.
fn q4k_three_ways(_seen: &Avx512, next: &mut dyn FnMut() -> u64) -> (u64, u64) {
    let half = |r: u64| (r as u16 & 0x8000) | ((r >> 16) as u16 % 0x7C00);
    let (mut tried, mut wrong) = (0u64, 0u64);
    for rows in [1usize, 7, 8, 9, 16, 37] {
        for nb in [1usize, 3, 8] {
            for edge in [false, true] {
                let mut raw: Vec<u8> = (0..rows * nb * Q4K_BLOCK).map(|_| if edge { 0xFF } else { next() as u8 }).collect();
                for b in raw.chunks_exact_mut(Q4K_BLOCK) {
                    let (d, dmin) = (half(next()), half(next()));
                    b[..4].copy_from_slice(&[d as u8, (d >> 8) as u8, dmin as u8, (dmin >> 8) as u8]);
                }
                let xq: Vec<i8> = (0..nb * 256).map(|_| if edge { [127i8, -128][next() as usize % 2] } else { next() as i8 }).collect();
                let xs: Vec<i16> = (0..nb * 8).map(|_| if edge { 4064 } else { (next() % 8129) as i16 - 4064 }).collect();
                let xd: Vec<f32> = (0..nb).map(|_| f16(half(next()))).collect();
                let (mut a, mut b, mut c) = (vec![0f32; rows], vec![1f32; rows], vec![2f32; rows]);
                Simple.q4k(&raw, &xq, &xs, &xd, &mut a);
                // SAFETY: an `Avx512` exists only if `detect` saw the instructions.
                unsafe {
                    q4k_avx512(&raw, &xq, &xs, &xd, &mut b);
                    q4k8_avx512(&raw, &xq, &xs, &xd, &mut c);
                }
                tried += 2 * rows as u64;
                wrong += a.iter().zip(&b).chain(a.iter().zip(&c)).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as u64;
            }
        }
    }
    (tried, wrong)
}

/// Q4_K on weights that are not in the processor's caches, as the engine meets an expert:
/// `raw` holds many matrices of 512 rows (far more than the caches hold), each visited once, in
/// a scattered order, the threads sharing them out. Returns the seconds spent one row at a
/// time, then 8 rows at a time, the two taking turns.
fn q4k_cold(_seen: &Avx512, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], threads: usize) -> [f64; 2] {
    let per = 512 * xd.len() * Q4K_BLOCK;
    let count = raw.len() / per;
    let mut secs = [0f64; 2];
    for turn in 0..6 {
        let eight = turn % 2 == 1;
        let start = std::time::Instant::now();
        std::thread::scope(|s| {
            for t in 0..threads {
                s.spawn(move || {
                    let mut out = vec![0f32; 512];
                    for i in (0..count).filter(|i| i % threads == t) {
                        let one = &raw[(i * 97 % count) * per..][..per];
                        // SAFETY: an `Avx512` exists only if `detect` saw the instructions.
                        unsafe {
                            if eight {
                                q4k8_avx512(one, xq, xs, xd, &mut out)
                            } else {
                                q4k_avx512(one, xq, xs, xd, &mut out)
                            }
                        }
                        std::hint::black_box(&out);
                    }
                });
            }
        });
        secs[eight as usize] += start.elapsed().as_secs_f64();
    }
    secs
}

/// `qk kernels`: has the simple kernel and each fast kernel this processor can run compute the
/// same products, on weights and activations drawn at random. The results must be bit-for-bit
/// identical. Also reports the speed of each on a single thread.
pub fn check() -> std::io::Result<()> {
    let (wide, half) = (Avx512::detect(), Avx2::detect());
    let mut fast: Vec<&dyn MatMul> = Vec::new();
    if let Some(k) = &wide {
        fast.push(k);
    }
    if let Some(k) = &half {
        fast.push(k);
    }
    if fast.is_empty() {
        println!("this processor has neither AVX-512 with VNNI nor AVX2: only the simple kernel is used, nothing to compare");
        return Ok(());
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // a plausible 16-bit scale: neither infinite nor NaN
    let half = |r: u64| (r as u16 & 0x8000) | ((r >> 16) as u16 % 0x7C00);
    let (mut wrong, mut tried) = (0u64, 0u64);
    let mut speed = [[0f64; 3]; 14];
    let mut weights = [0f64; 14];
    let mut compare = |what: usize, n: usize, run: &dyn Fn(&dyn MatMul, &mut [f32])| {
        let mut a = vec![0f32; n];
        let start = std::time::Instant::now();
        run(&Simple, &mut a);
        speed[what][0] += start.elapsed().as_secs_f64();
        for (i, &k) in fast.iter().enumerate() {
            let mut b = vec![1f32; n];
            let start = std::time::Instant::now();
            run(k, &mut b);
            speed[what][1 + i] += start.elapsed().as_secs_f64();
            tried += n as u64;
            wrong += a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as u64;
        }
    };
    for round in 0..40 {
        // extreme cases one round in four: weights and activations at the bounds
        let edge = round % 4 == 3;
        let (packs, nb) = (1 + round % 5, [64usize, 8, 128, 16][round % 4]);
        let q: Vec<i8> = (0..packs * nb * 512).map(|_| if edge { [-128i8, 127, -127, 0][next() as usize % 4] } else { next() as i8 }).collect();
        let d: Vec<u16> = (0..packs * nb * PACK).map(|_| half(next())).collect();
        let xq: Vec<i8> = (0..nb * 32).map(|_| if edge { [127i8, -127][next() as usize % 2] } else { (next() % 255) as i8 - 127 }).collect();
        let xd: Vec<f32> = (0..nb).map(|_| f16(half(next()))).collect();
        weights[0] += (packs * nb * 512) as f64;
        compare(0, packs * PACK, &|k, out| k.q8(&q, &d, &xq, &xd, out));
        // several vectors at once: from 1 to 11, to go through the full groups and the remainders
        let many: Vec<(Vec<u8>, Vec<f32>)> = (0..1 + round % 11)
            .map(|_| {
                let q = (0..nb * 32).map(|_| if edge { [255u8, 1][next() as usize % 2] } else { (next() % 255) as u8 + 1 }).collect();
                (q, (0..nb).map(|_| f16(half(next()))).collect())
            })
            .collect();
        let xs: Vec<(&[u8], &[f32])> = many.iter().map(|x| (&x.0[..], &x.1[..])).collect();
        weights[7] += (packs * nb * 512 * xs.len()) as f64;
        compare(7, packs * PACK * xs.len(), &|k, out| k.q8_many(&q, &d, &xs, out));

        let (rows, nb) = (1 + round * 13 % 97, [8usize, 2, 1, 4][round % 4]);
        let mut raw: Vec<u8> = (0..rows * nb * Q4K_BLOCK).map(|_| if edge { 0xFF } else { next() as u8 }).collect();
        for b in raw.chunks_exact_mut(Q4K_BLOCK) {
            let (d, dmin) = (half(next()), half(next()));
            b[..4].copy_from_slice(&[d as u8, (d >> 8) as u8, dmin as u8, (dmin >> 8) as u8]);
        }
        let xq: Vec<i8> = (0..nb * 256).map(|_| if edge { [127i8, -128][next() as usize % 2] } else { next() as i8 }).collect();
        let xs: Vec<i16> = (0..nb * 8).map(|_| if edge { 4064 } else { (next() % 8129) as i16 - 4064 }).collect();
        let xd: Vec<f32> = (0..nb).map(|_| f16(half(next()))).collect();
        weights[1] += (rows * nb * 256) as f64;
        compare(1, rows, &|k, out| k.q4k(&raw, &xq, &xs, &xd, out));
        // the same bytes read as Q4_0: a plausible scale at the head of each block of 32
        let mut plain = raw.clone();
        for b in plain.chunks_exact_mut(18) {
            let d = half(next());
            b[..2].copy_from_slice(&[d as u8, (d >> 8) as u8]);
        }
        weights[9] += (rows * nb * 256) as f64;
        compare(9, rows, &|k, out| k.q40(&plain, &xq, &xs, &xd, out));
        // the other expert formats: random bytes, a plausible scale where each format keeps its own
        for (what, kind, scale_at) in [(10, Packed::Q5K, [0usize, 2]), (11, Packed::Q6K, [208, 208]), (12, Packed::Iq4Xs, [0, 0])] {
            let mut bytes: Vec<u8> = (0..rows * nb * kind.block()).map(|_| if edge { [0xFFu8, 0x80, 0x7F, 0][next() as usize % 4] } else { next() as u8 }).collect();
            for b in bytes.chunks_exact_mut(kind.block()) {
                for at in scale_at {
                    let d = half(next());
                    b[at..at + 2].copy_from_slice(&[d as u8, (d >> 8) as u8]);
                }
            }
            weights[what] += (rows * nb * 256) as f64;
            compare(what, rows, &|k, out| match kind {
                Packed::Q5K => k.q5k(&bytes, &xq, &xs, &xd, out),
                Packed::Q6K => k.q6k(&bytes, &xq, &xs, &xd, out),
                _ => k.iq4xs(&bytes, &xq, &xs, &xd, out),
            });
        }
        // MXFP4: random nibbles, a plausible exponent at the head of each block of 32; its
        // activations are in Q8_0, a scale per block of 32
        let mut fp4: Vec<u8> = (0..rows * nb * Packed::Mxfp4.block()).map(|_| if edge { [0xFFu8, 0x77, 0xF7, 0x7F][next() as usize % 4] } else { next() as u8 }).collect();
        fp4.chunks_exact_mut(17).for_each(|b| b[0] = if edge { [0u8, 1, 2, 126][next() as usize % 4] } else { 96 + (next() % 40) as u8 });
        let (x8, d8): (Vec<i8>, Vec<f32>) = ((0..nb * 256).map(|_| if edge { [127i8, -127][next() as usize % 2] } else { (next() % 255) as i8 - 127 }).collect(), (0..nb * 8).map(|_| f16(half(next()))).collect());
        weights[13] += (rows * nb * 256) as f64;
        compare(13, rows, &|k, out| k.mxfp4(&fp4, &x8, &d8, out));
        // several vectors at once: from 1 to 19, to go through the full groups and the remainders
        let many: Vec<(Vec<i8>, Vec<i16>, Vec<f32>)> = (0..1 + round % 19)
            .map(|_| {
                let q = (0..nb * 256).map(|_| if edge { [127i8, -128][next() as usize % 2] } else { next() as i8 }).collect();
                let s = (0..nb * 8).map(|_| if edge { 4064 } else { (next() % 8129) as i16 - 4064 }).collect();
                (q, s, (0..nb).map(|_| f16(half(next()))).collect())
            })
            .collect();
        let all: Vec<(&[i8], &[i16], &[f32])> = many.iter().map(|x| (&x.0[..], &x.1[..], &x.2[..])).collect();
        weights[8] += (rows * nb * 256 * all.len()) as f64;
        compare(8, rows * all.len(), &|k, out| k.q4k_many(&raw, &all, out));

        let (packs, cols) = (1 + round % 5, [2048usize, 256, 8192, 33][round % 4]);
        let real = |r: u64| (r as u32 as f32 / u32::MAX as f32 - 0.5) * f32::from_bits(0x3000_0000 + ((r >> 32) as u32 % 0x2000_0000));
        let w: Vec<f32> = (0..packs * cols * PACK).map(|_| if edge { -real(next()).abs() } else { real(next()) }).collect();
        let w16: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        // one round in four, weights all negative and activations all zero: all
        // the products are −0, and the zero returned must have the same sign on both sides
        let x: Vec<f64> = (0..cols).map(|_| if edge { 0.0 } else { real(next()) as f64 }).collect();
        weights[2] += (packs * cols * PACK) as f64;
        weights[3] += (packs * cols * PACK) as f64;
        compare(2, packs * PACK, &|k, out| k.f32(&w, &x, out));
        // the update: the matrix is compared afterwards, through a product
        let (x32, e): (Vec<f32>, Vec<f32>) = ((0..cols).map(|_| real(next())).collect(), (0..packs * PACK).map(|_| real(next())).collect());
        weights[4] += (packs * cols * PACK) as f64;
        compare(4, packs * cols * PACK, &|k, out| {
            out.copy_from_slice(&w);
            k.rank1(out, &x32, &e);
        });
        compare(3, packs * PACK, &|k, out| k.bf16(&w16, &x, out));
        // several vectors at once: from 1 to 11, to go through the full groups and the remainders
        let many: Vec<Vec<f64>> = (0..1 + round % 11).map(|_| (0..cols).map(|_| if edge { 0.0 } else { real(next()) as f64 }).collect()).collect();
        let xs: Vec<&[f64]> = many.iter().map(|x| &x[..]).collect();
        weights[5] += (packs * cols * PACK * xs.len()) as f64;
        weights[6] += (packs * cols * PACK * xs.len()) as f64;
        compare(5, packs * PACK * xs.len(), &|k, out| k.f32_many(&w, &xs, out));
        compare(6, packs * PACK * xs.len(), &|k, out| k.bf16_many(&w16, &xs, out));
    }
    for (i, name) in ["Q8_0", "Q4_K", "F32", "BF16", "update", "F32 by 8", "BF16 by 8", "Q8_0 by 8", "Q4_K by 16", "Q4_0", "Q5_K", "Q6_K", "IQ4_XS", "MXFP4"].iter().enumerate() {
        let rate = |secs: f64| weights[i] / secs / 1e9;
        let others: String = fast.iter().enumerate().map(|(j, k)| format!(", {} {:6.2}", k.name(), rate(speed[i][1 + j]))).collect();
        println!("  {name:11} simple {:6.2} billion weights per second{others}", rate(speed[i][0]));
    }
    // Q4_K 8 rows at a time: the same bits three ways, then its speed against the kernel one
    // row at a time, on a matrix the size of an expert's (it does not fit the small caches)
    if let Some(seen) = &wide {
        let (more, bad) = q4k_three_ways(seen, &mut next);
        tried += more;
        wrong += bad;
        let (rows, nb) = (4096usize, 8usize);
        let mut raw: Vec<u8> = (0..rows * nb * Q4K_BLOCK).map(|_| next() as u8).collect();
        for b in raw.chunks_exact_mut(Q4K_BLOCK) {
            let (d, dmin) = (half(next()), half(next()));
            b[..4].copy_from_slice(&[d as u8, (d >> 8) as u8, dmin as u8, (dmin >> 8) as u8]);
        }
        let xq: Vec<i8> = (0..nb * 256).map(|_| next() as i8).collect();
        let xs: Vec<i16> = (0..nb * 8).map(|_| (next() % 8129) as i16 - 4064).collect();
        let xd: Vec<f32> = (0..nb).map(|_| f16(half(next()))).collect();
        let (mut one, mut eight) = (vec![0f32; rows], vec![1f32; rows]);
        let mut secs = [0f64; 2];
        for _ in 0..12 {
            // SAFETY: an `Avx512` exists only if `detect` saw the instructions.
            let start = std::time::Instant::now();
            unsafe { q4k_avx512(&raw, &xq, &xs, &xd, &mut one) };
            secs[0] += start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            unsafe { q4k8_avx512(&raw, &xq, &xs, &xd, &mut eight) };
            secs[1] += start.elapsed().as_secs_f64();
        }
        tried += rows as u64;
        wrong += one.iter().zip(&eight).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as u64;
        let rate = |secs: f64| (12 * rows * nb * 256) as f64 / secs / 1e9;
        println!("  Q4_K, {rows} rows of {}: one row at a time {:6.2}, 8 rows at a time {:6.2} billion weights per second", nb * 256, rate(secs[0]), rate(secs[1]));
        // the same on weights out of the caches: 256 matrices of 512 rows of 2048, 151 MB
        let mut cold = vec![0u8; 256 * 512 * nb * Q4K_BLOCK];
        cold.chunks_exact_mut(8).for_each(|c| c.copy_from_slice(&next().to_le_bytes()));
        for b in cold.chunks_exact_mut(Q4K_BLOCK) {
            let (d, dmin) = (half(next()), half(next()));
            b[..4].copy_from_slice(&[d as u8, (d >> 8) as u8, dmin as u8, (dmin >> 8) as u8]);
        }
        for threads in [1usize, 6, 12] {
            let secs = q4k_cold(seen, &cold, &xq, &xs, &xd, threads);
            let rate = |secs: f64| (3 * cold.len() / Q4K_BLOCK * 256) as f64 / secs / 1e9;
            println!("  Q4_K, weights out of the caches, {threads:2} thread(s): one row at a time {:6.2}, 8 rows at a time {:6.2} billion weights per second", rate(secs[0]), rate(secs[1]));
        }
    }
    // the count of opposite signs (shortened notes of the vocabulary): integers, compared separately
    if can_count() {
        for round in 0..200 {
            let n = 8 * (1 + round % 6);
            let row: Vec<u64> = (0..n).map(|_| next()).collect();
            let sign: Vec<u64> = (0..n).map(|_| next()).collect();
            let masks: Vec<u64> = (0..3 * n).map(|_| if round % 4 == 3 { u64::MAX } else { next() }).collect();
            // SAFETY: `can_count` just said yes.
            let (a, b) = (against(&row, &sign, &masks), unsafe { against_fast(&row, &sign, &masks) });
            tried += 3;
            wrong += a.iter().zip(&b).filter(|(x, y)| x != y).count() as u64;
        }
    }
    println!("{tried} results compared, {wrong} different");
    if wrong > 0 {
        return Err(std::io::Error::other("a fast kernel does not return the same bits as the simple kernel"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every fast kernel gives the same bits as the simple one, for every kind of product
    /// (`check`, the computation behind `qk kernels`).
    #[test]
    fn fast_kernels_agree_with_the_simple_one() {
        check().unwrap();
    }

    /// Q4_K gives the same bits three ways: the simple kernel, the AVX-512 kernel one row at a
    /// time and the AVX-512 kernel 8 rows at a time, on several seeds.
    #[test]
    fn q4k_scalar_current_and_eight_rows_give_the_same_bits() {
        let Some(fast) = Avx512::detect() else { return };
        for start in [0x9E37_79B9_7F4A_7C15u64, 0x0123_4567_89AB_CDEF, 0xDEAD_BEEF_CAFE_F00D, 1] {
            let mut seed = start;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let (tried, wrong) = q4k_three_ways(&fast, &mut next);
            assert_eq!(tried, 2 * 6 * (1 + 7 + 8 + 9 + 16 + 37));
            assert_eq!(wrong, 0);
        }
    }

    /// The single-precision product gives the same bits with the simple kernel and with the
    /// AVX-512 one, for every way the vectors and the packs of rows are grouped.
    #[test]
    fn single_precision_products_agree() {
        let Some(fast) = Avx512::detect() else { return };
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..60 {
            let (packs, cols, vectors) = (1 + round % 11, [7usize, 64, 33, 128][round % 4], 1 + round * 7 % 29);
            // weights and activations between −2 and 2, a few zeros
            let w: Vec<u16> = (0..packs * cols * PACK).map(|_| ((next() % 4000) as f32 / 1000.0 - 2.0).to_bits().wrapping_shr(16) as u16).collect();
            let xs: Vec<Vec<f32>> = (0..vectors).map(|_| (0..cols).map(|_| (next() % 4000) as f32 / 1000.0 - 2.0).collect()).collect();
            let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
            let (mut a, mut b) = (vec![0f32; vectors * packs * PACK], vec![1f32; vectors * packs * PACK]);
            Simple.bf16_single(&w, &xs, &mut a);
            fast.bf16_single(&w, &xs, &mut b);
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "round {round}: {packs} packs, {cols} columns, {vectors} vectors");
        }
    }
}
