//! The compute kernels: the product of a weight matrix by a vector of activations,
//! for each file format. They sit behind a single interface, `MatMul`.
//!
//! `Simple` is the reference: the phase 1 computation, written to be read. `Avx512` does the
//! same thing faster and must return **exactly the same bits** (`qk kernels` checks this).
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
//! The experts (Q4_K) stay as they are in the file, row by row.

use crate::weights::f16;
use std::arch::x86_64::*;

/// Number of rows in a pack.
pub const PACK: usize = 16;

/// Bytes in a Q4_K block of 256 weights.
pub const Q4K_BLOCK: usize = 144;

/// Order of the 8 sub-blocks of 32 activations in a Q8_K block prepared for the experts: a
/// group of 64 bytes of the file carries two sub-blocks in its low nibbles (0 and 2, then
/// 4 and 6) and two in its high nibbles (1 and 3, then 5 and 7).
pub const SLOT: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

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

    /// Update of a float matrix stored in packs: to each weight (row, column),
    /// `x[colonne] × e[ligne]` is added, in single precision, product then sum.
    fn rank1(&self, w: &mut [f32], x: &[f32], e: &[f32]);
}

/// The 8 multipliers and the 8 offsets (6 bits each) of a Q4_K block, packed into 12
/// bytes (`get_scale_min_k4`). Returned as 8 bytes each, sub-block 0 in the low byte.
#[inline(always)]
fn q4k_scales(s: &[u8]) -> (u64, u64) {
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

    // SAFETY (all four): an `Avx512` exists only if `detect` saw the instructions.
    fn q8(&self, q: &[i8], d: &[u16], xq: &[i8], xd: &[f32], out: &mut [f32]) {
        unsafe { q8_avx512(q, d, xq, xd, out) }
    }

    fn q4k(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q4k_avx512(raw, xq, xs, xd, out) }
    }

    fn q40(&self, raw: &[u8], xq: &[i8], xs: &[i16], xd: &[f32], out: &mut [f32]) {
        unsafe { q40_avx512(raw, xq, xs, xd, out) }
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
}

/// True: stick with the simple kernel (option `--kernel simple`).
pub static FORCE_SIMPLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The kernel in use: the fastest this processor can run.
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

/// True if `against_fast` can be used on this processor.
pub fn can_count() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq")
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

pub fn kernel() -> &'static dyn MatMul {
    static FAST: std::sync::OnceLock<Option<Avx512>> = std::sync::OnceLock::new();
    match FAST.get_or_init(Avx512::detect) {
        Some(k) if !FORCE_SIMPLE.load(std::sync::atomic::Ordering::Relaxed) => k,
        _ => &Simple,
    }
}

/// `qk kernels`: has the simple kernel and the fast kernel compute the same products, on weights and
/// activations drawn at random. The results must be bit-for-bit identical.
/// Also reports the speed of each on a single thread.
pub fn check() -> std::io::Result<()> {
    let Some(fast) = Avx512::detect() else {
        println!("this processor lacks AVX-512 with VNNI: only the simple kernel is used, nothing to compare");
        return Ok(());
    };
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
    let mut speed = [[0f64; 2]; 10];
    let mut weights = [0f64; 10];
    let mut compare = |what: usize, n: usize, run: &dyn Fn(&dyn MatMul, &mut [f32])| {
        let (mut a, mut b) = (vec![0f32; n], vec![1f32; n]);
        let start = std::time::Instant::now();
        run(&Simple, &mut a);
        speed[what][0] += start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        run(&fast, &mut b);
        speed[what][1] += start.elapsed().as_secs_f64();
        tried += n as u64;
        wrong += a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as u64;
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
    for (i, name) in ["Q8_0", "Q4_K", "F32", "BF16", "update", "F32 by 8", "BF16 by 8", "Q8_0 by 8", "Q4_K by 16", "Q4_0"].iter().enumerate() {
        let rate = |secs: f64| weights[i] / secs / 1e9;
        println!("  {name:11} simple {:6.2} billion weights per second, {} {:6.2}", rate(speed[i][0]), fast.name(), rate(speed[i][1]));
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
        return Err(std::io::Error::other("the fast kernel does not return the same bits as the simple kernel"));
    }
    Ok(())
}
