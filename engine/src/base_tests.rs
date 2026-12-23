//! The base proves itself without any model. Small made-up tables, around the four things an
//! MoE engine does: compute, choose the experts, keep them in a cache, read them from the disk.
//!
//! Each product is compared with the same product written plainly here, in double precision,
//! from the definition of its format (llama.cpp's `dequantize_row_*` and `quantize_row_*`).
//! No model file is read: the only files are a few kilobytes written in the temporary folder.
//! That every fast kernel gives the bits of the simple one is the test in `kernels.rs`.

use crate::ahead::{Ahead, Job};
use crate::cache::Cache;
use crate::calc::{self, Mat, PackedMat, Q80, Q8K};
use crate::gguf::Gguf;
use crate::kernels::{kernel, Packed, FP4, PACK};
use crate::weights::{self, Expert, WeightStore, IQ4NL};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Made-up numbers, the same at every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value between −`range` and `range`.
    fn float(&mut self, range: f32) -> f32 {
        ((self.next() % 20001) as f32 / 10000.0 - 1.0) * range
    }

    fn floats(&mut self, n: usize, range: f32) -> Vec<f32> {
        (0..n).map(|_| self.float(range)).collect()
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 24) as u8).collect()
    }

    /// A small scale, as the 2 bytes of a 16-bit float.
    fn scale(&mut self) -> [u8; 2] {
        calc::to_f16(self.float(0.02)).to_le_bytes()
    }
}

/// The plain product of `w` (rows of `x.len()` weights) by `x`: per row, the sum and the sum
/// of the magnitudes, which gives the size against which a gap is judged.
fn plain(w: &[f32], x: &[f64]) -> Vec<(f64, f64)> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).fold((0.0, 0.0), |(sum, size), (&w, &a)| (sum + w as f64 * a, size + (w as f64 * a).abs()))).collect()
}

/// `got` against what `plain` expects, each output within `tol` of the size of its sum.
fn close(got: &[f32], want: &[(f64, f64)], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: number of outputs");
    for (i, (&g, &(w, size))) in got.iter().zip(want).enumerate() {
        assert!((g as f64 - w).abs() <= tol * size.max(1e-30), "{what}: output {i} is {g}, {w} expected");
    }
}

fn same_bits(a: &[f32], b: &[f32], what: &str) {
    assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: not the same bits");
}

/// Activations as `quantize_row_q8_K` leaves them: per block of 256, the value of largest
/// magnitude becomes −127 and the others are rounded on its scale.
fn as_q8k(x: &[f32]) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks_exact(256) {
        let top = b.iter().fold(0f32, |m, &a| if a.abs() > m.abs() { a } else { m });
        let iscale = if top != 0.0 { -127.0 / top } else { 0.0 };
        let d = if top != 0.0 { 1.0 / iscale } else { 0.0 };
        out.extend(b.iter().map(|&a| ((iscale * a).round_ties_even() as i32).min(127) as f64 * d as f64));
    }
    out
}

/// Activations as `quantize_row_q8_0` leaves them: per block of 32, integers on a scale (the
/// largest magnitude / 127) kept on 16 bits.
fn as_q80(x: &[f32]) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks_exact(32) {
        let max = b.iter().fold(0f32, |m, a| m.max(a.abs()));
        let id = if max != 0.0 { 127.0 / max } else { 0.0 };
        let d = weights::f16(calc::to_f16(max / 127.0)) as f64;
        out.extend(b.iter().map(|&a| (a * id).round_ties_even() as i32 as f64 * d));
    }
    out
}

/// A float rounded to its high 16 bits, to nearest, ties to even (`GGML_FP32_TO_BF16`).
fn as_bf16(a: f32) -> f32 {
    let bits = a.to_bits();
    f32::from_bits(((bits + 0x7FFF + (bits >> 16 & 1)) >> 16) << 16)
}

/// The multiplier and the offset (6 bits each) of sub-block `j` of a Q4_K or Q5_K block
/// (`get_scale_min_k4`).
fn scale_min(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

/// The weights of rows of blocks of 256, decoded from the definition of their format.
fn decoded(kind: Packed, raw: &[u8]) -> Vec<f32> {
    let half = |b: &[u8]| weights::f16(u16::from_le_bytes([b[0], b[1]]));
    let mut out = Vec::new();
    for b in raw.chunks_exact(kind.block()) {
        let mut w = [0f32; 256];
        match kind {
            // d, dmin, 12 bytes of multipliers and offsets, then the nibbles: two sub-blocks share 32 bytes
            Packed::Q4K => {
                let (d, dmin) = (half(b), half(&b[2..]));
                for j in 0..8 {
                    let (sc, mn) = scale_min(&b[4..16], j);
                    for i in 0..32 {
                        let q = b[16 + j / 2 * 32 + i] >> (j % 2 * 4) & 0xF;
                        w[j * 32 + i] = d * sc as f32 * q as f32 - dmin * mn as f32;
                    }
                }
            }
            // the low 4 bits of 128 weights, then their 2 high bits, 16 signed multipliers, d
            Packed::Q6K => {
                let d = half(&b[208..]);
                for part in 0..2 {
                    let (ql, qh, sc) = (&b[part * 64..], &b[128 + part * 32..], &b[192 + part * 8..]);
                    for l in 0..32 {
                        let q = [
                            (ql[l] & 0xF) | ((qh[l] & 3) << 4),
                            (ql[l + 32] & 0xF) | ((qh[l] >> 2 & 3) << 4),
                            (ql[l] >> 4) | ((qh[l] >> 4 & 3) << 4),
                            (ql[l + 32] >> 4) | ((qh[l] >> 6) << 4),
                        ];
                        for (k, q) in q.into_iter().enumerate() {
                            w[part * 128 + k * 32 + l] = d * sc[l / 16 + 2 * k] as i8 as f32 * (q as i32 - 32) as f32;
                        }
                    }
                }
            }
            // d, the 2 high bits of the 8 multipliers, their 4 low bits, then nibbles read through a table
            Packed::Iq4Xs => {
                let (d, high) = (half(b), u16::from_le_bytes([b[2], b[3]]));
                for ib in 0..8 {
                    let ls = (b[4 + ib / 2] >> (4 * (ib % 2)) & 0xF) as i32 | ((high >> (2 * ib) & 3) as i32) << 4;
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        let q = b[8 + ib * 16 + j];
                        w[ib * 32 + j] = dl * IQ4NL[(q & 0xF) as usize] as f32;
                        w[ib * 32 + j + 16] = dl * IQ4NL[(q >> 4) as usize] as f32;
                    }
                }
            }
            // 8 blocks of 17 bytes: a power of two, then nibbles read through a table
            Packed::Mxfp4 => {
                for (k, s) in b.chunks_exact(17).enumerate() {
                    let scale = 2f64.powi(s[0] as i32 - 128) as f32;
                    for j in 0..16 {
                        w[k * 32 + j] = scale * FP4[(s[1 + j] & 0xF) as usize] as f32;
                        w[k * 32 + j + 16] = scale * FP4[(s[1 + j] >> 4) as usize] as f32;
                    }
                }
            }
            // these three have a decoder of their own in the engine, written apart from the kernels
            Packed::Q40 => weights::decode("Q4_0", b, &mut w).unwrap(),
            Packed::Q5K => weights::decode("Q5_K", b, &mut w).unwrap(),
            Packed::Bf16 => weights::decode("BF16", b, &mut w).unwrap(),
        }
        out.extend(w);
    }
    out
}

/// `blocks` made-up blocks of 256 weights in the format `kind`: random bytes, sensible scales.
fn made(kind: Packed, blocks: usize, rng: &mut Rng) -> Vec<u8> {
    let mut raw = rng.bytes(blocks * kind.block());
    for b in raw.chunks_exact_mut(kind.block()) {
        match kind {
            Packed::Q4K | Packed::Q5K => {
                b[..2].copy_from_slice(&rng.scale());
                b[2..4].copy_from_slice(&rng.scale());
            }
            Packed::Q6K => b[208..].copy_from_slice(&rng.scale()),
            Packed::Iq4Xs => b[..2].copy_from_slice(&rng.scale()),
            Packed::Q40 => b.chunks_exact_mut(18).for_each(|s| s[..2].copy_from_slice(&rng.scale())),
            Packed::Mxfp4 => b.chunks_exact_mut(17).for_each(|s| s[0] = 118 + (rng.next() % 15) as u8),
            Packed::Bf16 => b.chunks_exact_mut(2).for_each(|s| s.copy_from_slice(&((rng.float(1.0).to_bits() >> 16) as u16).to_le_bytes())),
        }
    }
    raw
}

// ---------------------------------------------------------------------------------------------
// Compute
// ---------------------------------------------------------------------------------------------

/// The product of an expert matrix, in each of the formats an expert can have in a file, is
/// the one its format defines; a part of the outputs and several vectors at once give the same bits.
#[test]
fn expert_products_follow_their_format() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let (cols, rows) = (512, 5);
    for kind in [Packed::Q4K, Packed::Q40, Packed::Q5K, Packed::Q6K, Packed::Iq4Xs, Packed::Mxfp4, Packed::Bf16] {
        for round in 0..8 {
            let raw = made(kind, rows * cols / 256, &mut rng);
            let w = decoded(kind, &raw);
            let x = rng.floats(cols, 3.0);
            let m = PackedMat { cols, raw: &raw, kind };
            let what = format!("{kind:?}, round {round}");
            assert_eq!(m.rows(), rows, "{what}");
            match kind {
                Packed::Mxfp4 => {
                    let got = m.mul_q80(&Q80::of(&x), 0, rows);
                    close(&got, &plain(&w, &as_q80(&x)), 1e-4, &what);
                    same_bits(&m.mul_q80(&Q80::of(&x), 1, 4), &got[1..4], &what);
                }
                Packed::Bf16 => {
                    let exact: Vec<f64> = x.iter().map(|&a| a as f64).collect();
                    close(&m.mul_bf16(&x), &plain(&w, &exact), 1e-4, &what);
                }
                _ => {
                    let got = m.mul(&Q8K::of(&x), 0, rows);
                    close(&got, &plain(&w, &as_q8k(&x)), 1e-4, &what);
                    same_bits(&m.mul(&Q8K::of(&x), 1, 4), &got[1..4], &what);
                    // several vectors at once: each one's outputs, end to end
                    let xs: Vec<Vec<f32>> = (0..[1, 2, 16, 19][round % 4]).map(|_| rng.floats(cols, 3.0)).collect();
                    let qs: Vec<Q8K> = xs.iter().map(|x| Q8K::of(x)).collect();
                    let one_by_one: Vec<f32> = qs.iter().flat_map(|q| m.mul(q, 0, rows)).collect();
                    same_bits(&m.mul_many(&qs.iter().collect::<Vec<_>>(), 0, rows), &one_by_one, &what);
                }
            }
        }
    }
}

/// A dense matrix filled from the bytes of a file (in two pieces, as a large tensor arrives).
fn dense(kind: &str, cols: usize, raw: &[u8]) -> Mat {
    let unit = match kind {
        "F32" => 4,
        "BF16" => 2,
        "Q8_0" => 34,
        _ => 18,
    };
    let mut m = Mat::empty(kind, cols, raw.len()).unwrap();
    let cut = raw.len() / unit / 3 * unit;
    m.push(&raw[..cut]);
    m.push(&raw[cut..]);
    m
}

/// The bytes of `n` made-up dense weights in the format `kind`.
fn made_dense(kind: &str, n: usize, rng: &mut Rng) -> Vec<u8> {
    match kind {
        "F32" => rng.floats(n, 1.0).iter().flat_map(|v| v.to_le_bytes()).collect(),
        "BF16" => made(Packed::Bf16, n / 256, rng),
        "Q8_0" => (0..n / 32).flat_map(|_| [rng.scale().to_vec(), rng.bytes(32)].concat()).collect(),
        _ => (0..n / 32).flat_map(|_| [rng.scale().to_vec(), rng.bytes(16)].concat()).collect(),
    }
}

/// The product of a dense matrix, in each format and each way of using it (activations rounded
/// as llama.cpp does, taken as they are, single-precision sums, weights rounded to 8 or 4 bits
/// when loaded), is the one its format defines, whatever the number of vectors.
#[test]
fn dense_products_follow_their_format() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // 48 rows: three packs of 16; then 37, whose last pack is not full
    let cols = 64;
    for rows in [48, 37] {
        for (kind, way) in [("F32", ""), ("BF16", ""), ("BF16", "exact"), ("BF16", "single"), ("BF16", "8 bits"), ("BF16", "4 bits"), ("Q8_0", ""), ("Q4_0", "")] {
            // BF16 is made by blocks of 256 weights: 37 rows of 64 are not a whole number of them
            let raw = match kind {
                "BF16" => made_dense(kind, 48 * cols, &mut rng)[..rows * cols * 2].to_vec(),
                _ => made_dense(kind, rows * cols, &mut rng),
            };
            let mut w = vec![0f32; rows * cols];
            weights::decode(kind, &raw, &mut w).unwrap();
            let m = dense(kind, cols, &raw);
            let m = match way {
                "exact" => m.exact(),
                "single" => m.single(),
                "8 bits" => m.rounded(8),
                "4 bits" => m.rounded(4),
                _ => m,
            };
            // weights rounded when loaded: per block of 32 of a row, as `q8_0` and `q4_0` round it
            if way.ends_with("bits") {
                for block in w.chunks_exact_mut(32) {
                    let b: [f32; 32] = block.try_into().unwrap();
                    let (d, q) = if way == "4 bits" { calc::q4_0(&b) } else { calc::q8_0(&b) };
                    block.iter_mut().zip(q).for_each(|(w, q)| *w = weights::f16(d) * q as f32);
                }
            }
            assert_eq!((m.rows(), m.cols()), (rows, cols));
            for n in [1, 2, 3, 25, 33, 70] {
                let x = rng.floats(n * cols, 2.0);
                let got = m.mul(&x);
                assert_eq!(got.len(), n * rows);
                let what = format!("{kind} {way}, {rows} rows, {n} vectors");
                for (i, (x, got)) in x.chunks_exact(cols).zip(got.chunks_exact(rows)).enumerate() {
                    let seen: Vec<f64> = match (kind, way) {
                        ("Q8_0", _) | ("Q4_0", _) | (_, "8 bits") | (_, "4 bits") => as_q80(x),
                        ("BF16", "") => x.iter().map(|&a| as_bf16(a) as f64).collect(),
                        _ => x.iter().map(|&a| a as f64).collect(),
                    };
                    let tol = if way == "single" { 1e-4 } else { 1e-5 };
                    close(got, &plain(&w, &seen), tol, &format!("{what}, vector {i}"));
                }
                // a vector alone gives the bits it gives among others
                same_bits(&m.mul(&x[..cols]), &got[..rows], &what);
            }
            // a few rows only: the bits of the whole product (not written for the single-precision sums)
            if way == "single" {
                continue;
            }
            let x = rng.floats(cols, 2.0);
            let (all, some) = (m.mul(&x), [rows as u32 - 1, 0, 17, 16, 5, 5]);
            let picked: Vec<f32> = some.iter().map(|&r| all[r as usize]).collect();
            same_bits(&m.mul_rows(&x, &some), &picked, &format!("{kind} {way}: a few rows"));
        }
    }
}

/// The sketch of a matrix (the sign of each weight and the norm of each row) and the update of
/// a matrix in place (`rank1`) are what their definitions say.
#[test]
fn sketch_and_update_follow_their_definition() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let (cols, rows) = (64, 37);
    let raw = made_dense("Q8_0", rows * cols, &mut rng);
    let mut w = vec![0f32; rows * cols];
    weights::decode("Q8_0", &raw, &mut w).unwrap();
    let (signs, norms) = dense("Q8_0", cols, &raw).sketch();
    for (r, row) in w.chunks_exact(cols).enumerate() {
        let norm = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        assert!((norms[r] as f64 - norm).abs() <= 1e-5 * norm, "row {r}: norm {} for {norm}", norms[r]);
        for (c, &v) in row.iter().enumerate().filter(|(_, &v)| v != 0.0) {
            assert_eq!(signs[r] >> c & 1 == 1, v < 0.0, "row {r}, column {c}");
        }
    }

    // to each weight (row, column), x[column] × e[row] is added: product, then sum, in single precision
    let (cols, packs) = (33, 3);
    let (mut w, x, e) = (rng.floats(packs * cols * PACK, 1.0), rng.floats(cols, 1.0), rng.floats(packs * PACK, 1.0));
    let mut want = w.clone();
    for (i, v) in want.iter_mut().enumerate() {
        let (pack, column, line) = (i / (cols * PACK), i / PACK % cols, i % PACK);
        *v += x[column] * e[pack * PACK + line];
    }
    kernel().rank1(&mut w, &x, &e);
    same_bits(&w, &want, "update");
}

/// The small operations: 16-bit floats, normalizations, activations, dot products, and the
/// split of a computation over the cores, which changes neither the order nor the results.
#[test]
fn small_operations_follow_their_definition() {
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    // 16-bit floats: known values, ties to the even neighbour, and every one of them there and back
    for (x, bits) in [(0.0f32, 0u16), (1.0, 0x3C00), (-2.0, 0xC000), (0.5, 0x3800), (65504.0, 0x7BFF), (5.960_464_5e-8, 0x0001), (f32::INFINITY, 0x7C00)] {
        assert_eq!(calc::to_f16(x), bits, "{x} on 16 bits");
        assert_eq!(weights::f16(bits), x, "{bits:#06x} back to a float");
    }
    assert_eq!(calc::to_f16(1.0 + 1.0 / 2048.0), 0x3C00);
    assert_eq!(calc::to_f16(1.0 + 3.0 / 2048.0), 0x3C02);
    for bits in 0..=0xFFFFu16 {
        let x = weights::f16(bits);
        assert!(x.is_nan() || calc::to_f16(x) == bits, "{bits:#06x} there and back");
    }
    for x in rng.floats(2000, 50.0) {
        assert_eq!(calc::round_bf16(x).to_bits(), as_bf16(x).to_bits(), "{x} rounded to its high 16 bits");
        assert_eq!(calc::round_f16(x).to_bits(), weights::f16(calc::to_f16(x)).to_bits(), "{x} rounded to a 16-bit float");
    }
    // the two roundings of a block of 32 weights: a block already on the grid comes back as it is
    let grid: [f32; 32] = std::array::from_fn(|i| if i == 0 { 127.0 } else { (i as f32 - 16.0) * 3.0 });
    assert_eq!(calc::q8_0(&grid), (calc::to_f16(1.0), grid.map(|v| v as i8)));
    let grid: [f32; 32] = std::array::from_fn(|i| if i == 0 { -8.0 } else { (i % 15) as f32 - 7.0 });
    assert_eq!(calc::q4_0(&grid), (calc::to_f16(1.0), grid.map(|v| v as i8)));

    // normalizations, over groups of 12 values
    let x = rng.floats(60, 4.0);
    let (mut rms, mut l2) = (x.clone(), x.clone());
    calc::rms_norm(&mut rms, 12, 1e-6);
    calc::l2_norm(&mut l2, 12, 1e-6);
    for (g, group) in x.chunks_exact(12).enumerate() {
        let squares: f64 = group.iter().map(|&a| (a as f64).powi(2)).sum();
        for (i, &a) in group.iter().enumerate() {
            let (want_rms, want_l2) = (a as f64 / (squares / 12.0 + 1e-6).sqrt(), a as f64 / (squares + 1e-6).sqrt());
            assert!((rms[g * 12 + i] as f64 - want_rms).abs() < 1e-5, "rms_norm");
            assert!((l2[g * 12 + i] as f64 - want_l2).abs() < 1e-5, "l2_norm");
        }
    }
    // activations
    for x in rng.floats(500, 30.0) {
        let z = x as f64;
        assert!((calc::sigmoid(x) as f64 - 1.0 / (1.0 + (-z).exp())).abs() < 1e-6, "sigmoid({x})");
        assert!((calc::silu(x) as f64 - z / (1.0 + (-z).exp())).abs() < 1e-5, "silu({x})");
        assert!((calc::softplus(x) as f64 - z.exp().ln_1p()).abs() < 1e-5, "softplus({x})");
    }
    assert_eq!((calc::sigmoid(0.0), calc::silu(0.0), calc::softplus(0.0)), (0.5, 0.0, 2f32.ln()));

    // dot products: each row adds its products in order, in double precision
    let (n, a) = (50, rng.floats(8 * 50, 2.0));
    let rows: Vec<Vec<f32>> = (0..11).map(|_| rng.floats(n, 2.0)).collect();
    let in_order = |a: &[f32], r: &[f32]| a.iter().zip(r).fold(-0.0f64, |s, (&x, &y)| s + x as f64 * y as f64) as f32;
    let mut got = vec![9.0];
    calc::dots(&a[..n], rows.iter().map(|r| &r[..]), &mut got);
    let want: Vec<f32> = std::iter::once(9.0).chain(rows.iter().map(|r| in_order(&a[..n], r))).collect();
    same_bits(&got, &want, "dots");
    let want: Vec<f32> = rows.iter().flat_map(|r| (0..8).map(|l| in_order(&a[l * n..(l + 1) * n], r)).collect::<Vec<_>>()).collect();
    same_bits(&calc::dots8(&a, n, rows.iter().map(|r| &r[..])), &want, "dots8");

    // over the cores: results in order, each value through the same computation
    assert_eq!(calc::par_map(1000, |i| i * i), (0..1000).map(|i| i * i).collect::<Vec<_>>());
    assert_eq!(calc::par(100, |i| vec![i as f32; i % 4]), (0..100).flat_map(|i| vec![i as f32; i % 4]).collect::<Vec<_>>());
    for len in [0, 100, 1023, 1024, 50_000] {
        let v = rng.floats(len, 1.0);
        let mut got = v.clone();
        calc::each(&mut got, |i, x| x * 3.0 + i as f32);
        same_bits(&got, &v.iter().enumerate().map(|(i, x)| x * 3.0 + i as f32).collect::<Vec<_>>(), "each");
        let mut got = v.clone();
        calc::each_chunk(&mut got, 7, |p, chunk| chunk.iter_mut().for_each(|x| *x += p as f32));
        same_bits(&got, &v.iter().enumerate().map(|(i, x)| x + (i / 7) as f32).collect::<Vec<_>>(), "each_chunk");
    }
}

/// Every job handed to the compute threads or to the reading threads runs exactly once.
#[test]
fn every_job_runs_exactly_once() {
    let counters = |n: usize| (0..n).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
    let once = |seen: &[AtomicUsize]| seen.iter().all(|s| s.load(Relaxed) == 1);
    for n in [0, 1, 2, 7, 1000] {
        let seen = counters(n);
        crate::threads::run(n, &|i| {
            seen[i].fetch_add(1, Relaxed);
        });
        assert!(once(&seen), "{n} jobs on the compute threads");
        let seen = counters(n);
        let answer = crate::threads::aside(
            n,
            &|i| {
                seen[i].fetch_add(1, Relaxed);
            },
            |_pending| 7,
        );
        assert!(answer == 7 && once(&seen), "{n} jobs on the reading threads");
    }
    // a job that splits its own work
    let seen = counters(40 * 25);
    crate::threads::run(40, &|i| {
        crate::threads::run(25, &|j| {
            seen[i * 25 + j].fetch_add(1, Relaxed);
        })
    });
    assert!(once(&seen), "jobs inside jobs");
}

// ---------------------------------------------------------------------------------------------
// Choose the experts
// ---------------------------------------------------------------------------------------------

/// The experts kept are those with the highest scores, from the highest to the lowest; at equal
/// score, the lowest number first.
#[test]
fn the_best_experts_are_chosen() {
    let rank = [0.1f32, 0.9, 0.5, 0.9, -1.0, 0.5, f32::NEG_INFINITY, 2.0];
    assert_eq!(calc::best((0..8).collect(), 4, |e| rank[e]), [7, 1, 3, 2]);
    // among a few only (the experts of the groups kept), and more asked for than there are
    assert_eq!(calc::best(vec![6, 5, 4, 2], 10, |e| rank[e]), [2, 5, 4, 6]);
    assert!(calc::best(Vec::new(), 3, |_| 0.0).is_empty());
    assert!(calc::best((0..8).collect(), 0, |e| rank[e]).is_empty());

    // 512 experts, 10 kept, scores with many ties: against the definition
    let mut rng = Rng(0x94D0_49BB_1331_11EB);
    for _ in 0..50 {
        let rank: Vec<f32> = (0..512).map(|_| (rng.next() % 40) as f32 / 40.0).collect();
        let kept = calc::best((0..512).collect(), 10, |e| rank[e]);
        assert_eq!(kept.len(), 10);
        // in order: a higher score first, or the same score and a lower number
        assert!(kept.windows(2).all(|p| rank[p[0]] > rank[p[1]] || (rank[p[0]] == rank[p[1]] && p[0] < p[1])));
        // nothing left out deserved the last place
        let last = kept[9];
        assert!((0..512).filter(|e| !kept.contains(e)).all(|e| rank[e] < rank[last] || (rank[e] == rank[last] && e > last)));
    }
}

// ---------------------------------------------------------------------------------------------
// Keep the experts in a cache
// ---------------------------------------------------------------------------------------------

/// Asks the cache for `keys` and "reads" the missing ones. Returns those that had to be read.
fn ask(cache: &mut Cache, keys: &[u32]) -> Vec<u32> {
    let (misses, awaited) = cache.claim(keys, 0..100).unwrap();
    assert!(awaited.is_empty());
    let read = misses.iter().map(|m| m.key).collect();
    misses.into_iter().for_each(|m| cache.store(m, true));
    read
}

/// The cache keeps the experts used last, never gives away those of the current call, frees
/// the slot of a read that failed, and refuses a call larger than itself.
#[test]
fn the_cache_keeps_the_experts_used_last() {
    let sizes = [64, 64, 64];
    let mut c = Cache::new(3, sizes);
    assert_eq!(c.cap(), 3);
    assert_eq!(ask(&mut c, &[1, 2, 3]), [1, 2, 3]);
    assert!(ask(&mut c, &[1, 2]).is_empty());
    // 3 is the one used longest ago: it gives its slot to 4
    assert_eq!(ask(&mut c, &[4]), [4]);
    assert!(c.get(3).is_none() && c.get(1).is_some() && c.get(2).is_some() && c.get(4).is_some());
    assert_eq!((c.stats.hits, c.stats.misses), (2, 4));
    // 2 is asked for with a newcomer: the newcomer takes the slot of 1, not of 2
    assert_eq!(ask(&mut c, &[2, 4]), [] as [u32; 0]);
    assert_eq!(ask(&mut c, &[2, 9]), [9]);
    assert!(c.get(1).is_none() && c.get(2).is_some() && c.get(4).is_some() && c.get(9).is_some());

    // a read that failed: the expert is not there, and is read again when asked for
    let mut c = Cache::new(2, sizes);
    let (mut misses, _) = c.claim(&[5], 0..100).unwrap();
    c.store(misses.pop().unwrap(), false);
    assert!(c.get(5).is_none());
    assert_eq!(ask(&mut c, &[5]), [5]);
    assert!(c.get(5).is_some());

    // more experts in one call than there are slots
    assert!(Cache::new(3, sizes).claim(&[5, 6, 7, 8], 0..100).is_err());
}

/// Reading ahead on a guess: a guess never takes the slot of an expert of the current call; an
/// expert still being read when its layer comes is waited for, not read twice; a wrong guess
/// is the first to give up its slot.
#[test]
fn the_cache_handles_the_experts_read_ahead() {
    let sizes = [64, 64, 64];
    // layer 0 has the keys 0 to 99, layer 1 the keys 100 to 199
    let mut c = Cache::new(3, sizes);
    ask(&mut c, &[10, 11]);
    let mut guesses = c.reserve(&[100, 101]);
    assert_eq!(guesses.iter().map(|m| m.key).collect::<Vec<_>>(), [100], "one free slot, one guess");
    assert!(c.flying(100) && !c.flying(101) && c.get(100).is_none());
    let (misses, awaited) = c.claim(&[100], 100..200).unwrap();
    assert!(misses.is_empty());
    assert_eq!(awaited, [100]);
    c.land(guesses.pop().unwrap(), true);
    assert!(!c.flying(100) && c.get(100).is_some());
    assert_eq!((c.stats.ahead, c.stats.ahead_used, c.stats.ahead_late), (1, 1, 1));

    // a wrong guess: when its layer comes and asks for another expert, it leaves before the older ones
    let mut c = Cache::new(3, sizes);
    ask(&mut c, &[10]);
    ask(&mut c, &[11]);
    let mut guesses = c.reserve(&[100]);
    c.land(guesses.pop().unwrap(), true);
    assert!(c.get(100).is_some());
    let (misses, _) = c.claim(&[101], 100..200).unwrap();
    misses.into_iter().for_each(|m| c.store(m, true));
    assert!(c.get(100).is_none() && c.get(10).is_some() && c.get(11).is_some() && c.get(101).is_some());
    assert_eq!((c.stats.ahead, c.stats.ahead_used), (1, 0));

    // a guess whose read failed is forgotten
    let mut c = Cache::new(3, sizes);
    let mut guesses = c.reserve(&[100]);
    c.land(guesses.pop().unwrap(), false);
    assert!(!c.flying(100) && c.get(100).is_none());
    assert_eq!(ask(&mut c, &[100]), [100]);
}

// ---------------------------------------------------------------------------------------------
// Read the experts from the disk
// ---------------------------------------------------------------------------------------------

/// A tensor of a made-up file: its name, its sizes, the number of its format, its bytes.
struct Tensor {
    name: &'static str,
    dims: Vec<u64>,
    kind: u32,
    bytes: Vec<u8>,
}

fn text(t: &str) -> Vec<u8> {
    [&(t.len() as u64).to_le_bytes()[..], t.as_bytes()].concat()
}

/// A whole number, as a GGUF value (type 4, 32 bits).
fn number(v: u32) -> Vec<u8> {
    [4u32.to_le_bytes(), v.to_le_bytes()].concat()
}

/// Writes a GGUF file (version `version`): the header, then the tensors, each on a multiple of 32 bytes.
fn write_gguf(path: &Path, magic: &[u8; 4], version: u32, meta: &[(&str, Vec<u8>)], tensors: &[Tensor]) {
    let mut out = [&magic[..], &version.to_le_bytes(), &(tensors.len() as u64).to_le_bytes(), &(meta.len() as u64).to_le_bytes()].concat();
    for (key, value) in meta {
        out.extend(text(key));
        out.extend(value);
    }
    let mut at = 0u64;
    for t in tensors {
        out.extend(text(t.name));
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(t.kind.to_le_bytes());
        out.extend(at.to_le_bytes());
        at += (t.bytes.len() as u64).next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    for t in tensors {
        out.extend(&t.bytes);
        out.resize(out.len().next_multiple_of(32), 0);
    }
    std::fs::write(path, out).unwrap();
}

/// A tiny model in two shards is written, then read as the models are: its header, its dense
/// tensors, the rows of a table, and each expert of each layer by the three ways the engine
/// reads experts (one matrix at a time, as planned chunks on the reading threads, ahead on a
/// guess through the cache). What is read is byte for byte what was written, and computes.
#[test]
fn experts_are_read_from_a_file_as_they_were_written() {
    let mut rng = Rng(0xBF58_476D_1CE4_E5B9);
    let dir = std::env::temp_dir().join(format!("qk-base-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (first, second) = (dir.join("tiny-00001-of-00002.gguf"), dir.join("tiny-00002-of-00002.gguf"));

    // 8 experts per layer. Layer 0: gate, up and down in Q4_K (4, 4 and 3 outputs for 256 inputs).
    // Layer 1, in the second shard: no gate, up in Q6_K, down in MXFP4.
    let v = rng.floats(7, 1.0);
    let dense_bytes = made_dense("Q8_0", 5 * 64, &mut rng);
    let table = made_dense("Q8_0", 10 * 32, &mut rng);
    let layer0 = [made(Packed::Q4K, 8 * 4, &mut rng), made(Packed::Q4K, 8 * 4, &mut rng), made(Packed::Q4K, 8 * 3, &mut rng)];
    let layer1 = [Vec::new(), made(Packed::Q6K, 8 * 4, &mut rng), made(Packed::Mxfp4, 8 * 3, &mut rng)];
    let list = [&9u32.to_le_bytes()[..], &4u32.to_le_bytes(), &3u64.to_le_bytes(), &[0u8; 12]].concat();
    let meta = [("general.name", [&8u32.to_le_bytes()[..], &text("tiny")].concat()), ("split.count", number(2)), ("general.alignment", number(32)), ("some.list", list)];
    write_gguf(
        &first,
        b"GGUF",
        3,
        &meta,
        &[
            Tensor { name: "v", dims: vec![7], kind: 0, bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect() },
            Tensor { name: "dense.weight", dims: vec![64, 5], kind: 8, bytes: dense_bytes.clone() },
            // written with four sizes, the unused ones at 1, as some files do
            Tensor { name: "table.weight", dims: vec![32, 10, 1, 1], kind: 8, bytes: table.clone() },
            Tensor { name: "blk.0.ffn_gate_exps.weight", dims: vec![256, 4, 8], kind: 12, bytes: layer0[0].clone() },
            Tensor { name: "blk.0.ffn_up_exps.weight", dims: vec![256, 4, 8], kind: 12, bytes: layer0[1].clone() },
            Tensor { name: "blk.0.ffn_down_exps.weight", dims: vec![256, 3, 8], kind: 12, bytes: layer0[2].clone() },
        ],
    );
    write_gguf(
        &second,
        b"GGUF",
        3,
        &meta[1..3],
        &[
            Tensor { name: "blk.1.ffn_up_exps.weight", dims: vec![256, 4, 8], kind: 14, bytes: layer1[1].clone() },
            Tensor { name: "blk.1.ffn_down_exps.weight", dims: vec![256, 3, 8], kind: 39, bytes: layer1[2].clone() },
        ],
    );
    let layers = [(&layer0, [Packed::Q4K; 3]), (&layer1, [Packed::Q4K, Packed::Q6K, Packed::Mxfp4])];
    // expert `e` of layer `il` holds, matrix by matrix, its share of the bytes written
    let check = |ex: &Expert, il: usize, e: usize| {
        for i in 0..3 {
            let (all, part) = (&layers[il].0[i], ex.part(i));
            let per = all.len() / 8;
            assert!(part.raw == &all[e * per..(e + 1) * per], "layer {il}, expert {e}, matrix {i}: not the bytes written");
            assert!(all.is_empty() || (part.cols == 256 && part.kind == layers[il].1[i]), "layer {il}, expert {e}, matrix {i}: format");
        }
    };

    // the header
    let ws = WeightStore::open(&first, None).unwrap();
    assert_eq!(ws.g.files, [first.clone(), second.clone()]);
    assert_eq!((ws.g.str("general.name").unwrap(), ws.g.u64("split.count").unwrap(), ws.g.arr("some.list").unwrap().len()), ("tiny", 2, 3));
    assert_eq!(ws.tensor("table.weight").unwrap().dims, [32, 10]);
    assert_eq!(ws.tensor("blk.1.ffn_up_exps.weight").unwrap().file, 1);
    assert!(ws.tensor("absent").is_err());
    let sizes = ws.expert_bytes().unwrap();
    assert_eq!(sizes, [4 * 144, 4 * 210, 3 * 144]);

    // the dense tensors and the rows of a table
    assert_eq!(ws.vec("v").unwrap(), v);
    let x = rng.floats(64, 2.0);
    same_bits(&ws.mat("dense.weight").unwrap().mul(&x), &dense("Q8_0", 64, &dense_bytes).mul(&x), "a dense matrix read from the file");
    let mut rows = vec![0f32; 10 * 32];
    weights::decode("Q8_0", &table, &mut rows).unwrap();
    let want: Vec<f32> = [9, 0, 3].iter().flat_map(|&r| rows[r * 32..(r + 1) * 32].to_vec()).collect();
    assert_eq!(ws.rows("table.weight", &[9, 0, 3]).unwrap(), want);
    assert!(ws.rows("table.weight", &[10]).is_err());

    // each expert, one matrix at a time, then as planned chunks on the reading threads
    let disk = ws.reader(2).unwrap();
    for il in 0..2 {
        for e in 0..8 {
            let mut ex = Expert::new(sizes);
            let spans = ws.expert_spans(il, e, &mut ex).unwrap();
            for (i, span) in spans.iter().enumerate() {
                let mut buf = ex.lend(i);
                span.read(&disk, &mut buf).unwrap();
                ex.take_back(i, buf);
            }
            check(&ex, il, e);

            let mut ex = Expert::new(sizes);
            {
                let mut plan = Vec::new();
                ws.expert(il, e, &mut ex, &mut plan).unwrap();
                crate::threads::aside(plan.len(), &|i| ws.fetch(&plan[i]).unwrap(), |_| ());
            }
            check(&ex, il, e);
        }
    }
    let mut ex = Expert::new(sizes);
    assert!(ws.expert_spans(0, 8, &mut ex).is_err(), "an expert past the last one");
    assert!(ws.expert_spans(2, 0, &mut ex).is_err(), "a layer past the last one");

    // ahead on a guess, through the cache (the key of an expert: layer × 8 + its number)
    let mut cache = Cache::new(4, sizes);
    let ahead = Ahead::start(ws.reader(2).unwrap(), 2);
    let keys = [8 + 3, 8 + 6, 5];
    let jobs = |cache: &mut Cache, keys: &[u32]| -> Vec<Job> {
        let made = cache.reserve(keys).into_iter().map(|mut miss| {
            let spans = ws.expert_spans(miss.key as usize / 8, miss.key as usize % 8, &mut miss.expert).unwrap();
            Job { miss, spans }
        });
        made.collect()
    };
    ahead.send(jobs(&mut cache, &keys[..2]));
    // held back while a layer waits for its own reads, then let go
    ahead.hold();
    ahead.send(jobs(&mut cache, &keys[2..]));
    ahead.release();
    ahead.wait_for(&mut cache, &keys);
    for k in keys {
        check(cache.get(k).expect("an expert read ahead has landed"), k as usize / 8, k as usize % 8);
    }

    // and what was read computes: expert 5 of layer 0, its second matrix
    let x = rng.floats(256, 3.0);
    let up = cache.get(5).unwrap().part(1);
    close(&up.mul(&Q8K::of(&x), 0, 4), &plain(&decoded(Packed::Q4K, up.raw), &as_q8k(&x)), 1e-4, "an expert read from the file");

    // files that are not what they say
    let bad = dir.join("bad.gguf");
    write_gguf(&bad, b"GGUX", 3, &[], &[]);
    assert!(Gguf::open(&bad).is_err(), "not a GGUF file");
    write_gguf(&bad, b"GGUF", 2, &[], &[]);
    assert!(Gguf::open(&bad).is_err(), "a version that is not read");
    write_gguf(&bad, b"GGUF", 3, &meta[1..3], &[]);
    assert!(Gguf::open(&bad).is_err(), "two shards announced, and a name that is not the first shard's");
    drop(ws);
    let _ = std::fs::remove_dir_all(&dir);
}
