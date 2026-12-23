//! `qk probe`: what this machine can do, measured without any model.
//!
//! Two questions. How fast can memory deliver bytes to the cores, from 1 thread to 12? And how
//! fast does each compute kernel go through its weights: when they fit in the memory close to a
//! core (the kernel alone is the limit), then on a stream too large for any cache (memory joins
//! in)? Writing a token is, for the most part, passing gigabytes of weights through these
//! kernels: the first number is the ceiling, the others say how far each kernel is from it.
//!
//! Every rate is in GB of weights per second (1 GB = 10^9 bytes). Nothing here checks a result:
//! `qk kernels` does that.

use crate::kernels::{kernel, Packed, PACK, Q4K_BLOCK};
use std::arch::x86_64::*;
use std::sync::Barrier;
use std::time::Instant;

/// Weights that fit in the memory close to one core (its 1 MB cache), per thread.
const NEAR: usize = 256 << 10;
/// A stream too large for any cache: at least 1 GB, as gate U0 asks.
const STREAM: usize = 2 << 30;
/// A kernel is handed this many bytes of weights at a time, as the engine's tiles do.
const TILE: usize = 2 << 20;
/// Columns of the matrices measured, and so blocks of 256 weights per row.
const COLS: usize = 2048;
const NB: usize = COLS / 256;

/// Has `threads` threads go through `units` units of `unit_bytes` bytes, each its own share, over
/// and over for `secs` seconds: `run(from, to)` goes through the units `from..to`. Returns the
/// bytes gone through per second, all threads together, in GB.
fn rate(units: usize, unit_bytes: usize, threads: usize, secs: f64, run: &(dyn Fn(usize, usize) + Sync)) -> f64 {
    let barrier = Barrier::new(threads);
    let tile = (TILE / unit_bytes).max(1);
    let rates: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads)
            .map(|t| {
                let barrier = &barrier;
                s.spawn(move || {
                    let (from, to) = (units * t / threads, units * (t + 1) / threads);
                    barrier.wait();
                    let start = Instant::now();
                    let mut done = 0usize;
                    loop {
                        let mut at = from;
                        while at < to {
                            let end = (at + tile).min(to);
                            run(at, end);
                            at = end;
                        }
                        done += to - from;
                        if start.elapsed().as_secs_f64() >= secs {
                            break;
                        }
                    }
                    (done * unit_bytes) as f64 / start.elapsed().as_secs_f64()
                })
            })
            .collect();
        all.into_iter().map(|h| h.join().expect("a probe thread failed")).collect()
    });
    rates.iter().sum::<f64>() / 1e9
}

/// Reads `v` and adds it up, 64 bytes per register: the cheapest thing a core can do with bytes.
#[target_feature(enable = "avx512f")]
unsafe fn read_avx512(v: &[u64]) -> u64 {
    let mut acc = [_mm512_setzero_si512(); 4];
    let mut chunks = v.chunks_exact(32);
    for c in &mut chunks {
        // SAFETY: `c` holds 32 words, 256 bytes.
        unsafe {
            for (i, a) in acc.iter_mut().enumerate() {
                *a = _mm512_add_epi64(*a, _mm512_loadu_si512(c.as_ptr().add(i * 8) as *const _));
            }
        }
    }
    let sum = _mm512_add_epi64(_mm512_add_epi64(acc[0], acc[1]), _mm512_add_epi64(acc[2], acc[3]));
    (_mm512_reduce_add_epi64(sum) as u64).wrapping_add(chunks.remainder().iter().sum::<u64>())
}

fn read(v: &[u64]) -> u64 {
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: the processor has the instructions.
        unsafe { read_avx512(v) }
    } else {
        v.iter().fold(0u64, |s, &x| s.wrapping_add(x))
    }
}

/// A cheap generator: good enough to fill weights no result depends on.
struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A plausible 16-bit scale: neither infinite nor NaN.
    fn half(&mut self) -> u16 {
        let r = self.next();
        (r as u16 & 0x8000) | ((r >> 16) as u16 % 0x7C00)
    }
}

/// The activations of one token, in every form a kernel wants them.
struct Acts {
    /// Q8_K (`q4k` and its relatives): integers, sums per sub-block, scale per block.
    q: Vec<i8>,
    sums: Vec<i16>,
    d: Vec<f32>,
    /// Q8_0 (`q8`, `mxfp4`): integers from −127 to 127, the same shifted by 128, scale per block of 32.
    q8: Vec<i8>,
    up: Vec<u8>,
    d8: Vec<f32>,
    /// Floats.
    f: Vec<f64>,
}

impl Acts {
    fn new(r: &mut Rand) -> Acts {
        let q: Vec<i8> = (0..COLS).map(|_| r.next() as i8).collect();
        let sums = q.chunks_exact(32).map(|s| s.iter().map(|&v| v as i16).sum()).collect();
        let q8: Vec<i8> = (0..COLS).map(|_| (r.next() % 255) as i8 - 127).collect();
        let up = q8.iter().map(|&v| v as u8 ^ 0x80).collect();
        Acts { q, sums, d: vec![0.01; NB], q8, up, d8: vec![0.01; COLS / 32], f: (0..COLS).map(|_| (r.next() as i32 as f64) * 1e-9).collect() }
    }
}

/// The kernels measured: name, bytes of weights in a unit (a row, or a pack of 16 rows), and
/// what goes through the units `from..to` of the weights `w`.
type Case = (&'static str, usize, Box<dyn Fn(&[u8], usize, usize) + Sync>);

fn cases(acts: &'static [Acts]) -> Vec<Case> {
    let one = &acts[0];
    let packed = |name: &'static str, kind: Packed| -> Case {
        let unit = NB * kind.block();
        (
            name,
            unit,
            Box::new(move |w: &[u8], from: usize, to: usize| {
                let mut out = vec![0f32; to - from];
                let raw = &w[from * unit..to * unit];
                match kind {
                    Packed::Q4K => kernel().q4k(raw, &one.q, &one.sums, &one.d, &mut out),
                    Packed::Q40 => kernel().q40(raw, &one.q, &one.sums, &one.d, &mut out),
                    Packed::Q5K => kernel().q5k(raw, &one.q, &one.sums, &one.d, &mut out),
                    Packed::Q6K => kernel().q6k(raw, &one.q, &one.sums, &one.d, &mut out),
                    Packed::Iq4Xs => kernel().iq4xs(raw, &one.q, &one.sums, &one.d, &mut out),
                    Packed::Mxfp4 => kernel().mxfp4(raw, &one.q8, &one.d8, &mut out),
                    Packed::Bf16 => unreachable!("the probe measures BF16 as a dense matrix"),
                }
                std::hint::black_box(&out);
            }),
        )
    };
    // Q8_0: a pack holds 512 bytes of integers per block of 32 columns; its scales are apart.
    let q8_pack = COLS / 32 * 512;
    let scales: &'static [u16] = Box::leak(vec![0x3C00u16; STREAM / q8_pack * (COLS / 32) * PACK].into_boxed_slice());
    fn ints(w: &[u8], from: usize, to: usize) -> &[i8] {
        let pack = COLS / 32 * 512;
        let w = &w[from * pack..to * pack];
        // SAFETY: bytes read as signed bytes.
        unsafe { std::slice::from_raw_parts(w.as_ptr() as *const i8, w.len()) }
    }
    let per = COLS / 32 * PACK;
    let float_pack = COLS * PACK * 4;
    vec![
        packed("Q4_K", Packed::Q4K),
        (
            "Q4_K by 16",
            NB * Q4K_BLOCK,
            Box::new(move |w: &[u8], from: usize, to: usize| {
                let unit = NB * Q4K_BLOCK;
                let mut out = vec![0f32; (to - from) * acts.len()];
                let xs: Vec<(&[i8], &[i16], &[f32])> = acts.iter().map(|a| (&a.q[..], &a.sums[..], &a.d[..])).collect();
                kernel().q4k_many(&w[from * unit..to * unit], &xs, &mut out);
                std::hint::black_box(&out);
            }),
        ),
        packed("MXFP4", Packed::Mxfp4),
        packed("Q5_K", Packed::Q5K),
        packed("Q6_K", Packed::Q6K),
        packed("IQ4_XS", Packed::Iq4Xs),
        packed("Q4_0", Packed::Q40),
        (
            "Q8_0",
            q8_pack,
            Box::new(move |w: &[u8], from: usize, to: usize| {
                let mut out = vec![0f32; (to - from) * PACK];
                kernel().q8(ints(w, from, to), &scales[from * per..to * per], &one.q8, &one.d8, &mut out);
                std::hint::black_box(&out);
            }),
        ),
        (
            "Q8_0 by 8",
            q8_pack,
            Box::new(move |w: &[u8], from: usize, to: usize| {
                let mut out = vec![0f32; (to - from) * PACK * 8];
                let xs: Vec<(&[u8], &[f32])> = acts[..8].iter().map(|a| (&a.up[..], &a.d8[..])).collect();
                kernel().q8_many(ints(w, from, to), &scales[from * per..to * per], &xs, &mut out);
                std::hint::black_box(&out);
            }),
        ),
        (
            "F32",
            float_pack,
            Box::new(move |w: &[u8], from: usize, to: usize| {
                let mut out = vec![0f32; (to - from) * PACK];
                let w = &w[from * float_pack..to * float_pack];
                // SAFETY: the buffer is aligned to 8 bytes and holds floats (see `run`).
                let w = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const f32, w.len() / 4) };
                kernel().f32(w, &one.f, &mut out);
                std::hint::black_box(&out);
            }),
        ),
        (
            "BF16",
            float_pack / 2,
            Box::new(move |w: &[u8], from: usize, to: usize| {
                let mut out = vec![0f32; (to - from) * PACK];
                let w = &w[from * float_pack / 2..to * float_pack / 2];
                // SAFETY: the buffer is aligned to 8 bytes; any 16 bits make a bf16 weight.
                let w = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u16, w.len() / 2) };
                kernel().bf16(w, &one.f, &mut out);
                std::hint::black_box(&out);
            }),
        ),
    ]
}

/// Gives the weights in `w` plausible scales where format `name` keeps its own: a scale that is
/// infinite or not a number would not slow a kernel down, but it would not be a real matrix either.
fn dress(name: &str, w: &mut [u8], r: &mut Rand) {
    let mut put = |block: usize, at: &[usize]| {
        for b in w.chunks_exact_mut(block) {
            for &a in at {
                let d = r.half();
                b[a..a + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
    };
    match name {
        "Q4_K" | "Q4_K by 16" => put(Q4K_BLOCK, &[0, 2]),
        "Q5_K" => put(176, &[0, 2]),
        "Q6_K" => put(210, &[208]),
        "IQ4_XS" => put(136, &[0]),
        "Q4_0" => put(18, &[0]),
        "MXFP4" => w.chunks_exact_mut(17).for_each(|b| b[0] = 96 + (b[0] % 40)),
        "F32" => {
            for b in w.chunks_exact_mut(4) {
                let v = (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32) * 1e-9;
                b.copy_from_slice(&v.to_le_bytes());
            }
        }
        "BF16" => {
            // sign and exponent of a number near one, random fraction
            for b in w.chunks_exact_mut(2) {
                b[1] = b[1] & 0x80 | 0x3F;
            }
        }
        _ => {}
    }
}

pub fn run() -> std::io::Result<()> {
    let mut r = Rand(0x9E37_79B9_7F4A_7C15);
    // one buffer for everything, aligned to 8 bytes
    let mut store: Vec<u64> = (0..STREAM / 8).map(|_| r.next()).collect();

    println!("memory: bytes read per second from a buffer of {:.1} GB, each thread its own share (GB/s)", STREAM as f64 / 1e9);
    let mut top = 0f64;
    for threads in [1, 2, 3, 4, 5, 6, 8, 10, 12] {
        let words = 4096 / 8;
        // the best of three: another program running for a moment only ever lowers a rate
        let best = (0..3).map(|_| rate(store.len() / words, 4096, threads, 1.0, &|from, to| {
            std::hint::black_box(read(&store[from * words..to * words]));
        })).fold(0f64, f64::max);
        top = top.max(best);
        println!("  {threads:2} threads {best:6.1}");
    }
    println!("  highest {top:.1}");

    let acts: &'static [Acts] = Box::leak((0..16).map(|_| Acts::new(&mut r)).collect::<Vec<_>>().into_boxed_slice());
    let cores = crate::threads::count();
    println!("kernels ({}): weights gone through per second (GB/s); near = {} KB per thread, in the cache close to its core; stream = {:.1} GB shared out", kernel().name(), NEAR >> 10, STREAM as f64 / 1e9);
    println!("  {:11} {:>8} {:>10} {:>10} {:>12} {:>12}", "", "near x1", format!("near x{cores}"), "stream x1", format!("stream x{cores}"), format!("stream x{}", 2 * cores));
    for (name, unit, go) in cases(acts) {
        // SAFETY: a buffer of words seen as bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(store.as_mut_ptr() as *mut u8, store.len() * 8) };
        dress(name, bytes, &mut r);
        let w: &[u8] = bytes;
        let run = |from: usize, to: usize| go(w, from, to);
        let measure = |units: usize, threads: usize, secs: f64| (0..3).map(|_| rate(units, unit, threads, secs, &run)).fold(0f64, f64::max);
        let near = |threads: usize| measure((NEAR / unit).max(1) * threads, threads, 0.3);
        let stream = |threads: usize| measure(STREAM / unit, threads, 1.0);
        println!("  {name:11} {:8.1} {:10.1} {:10.1} {:12.1} {:12.1}", near(1), near(cores), stream(1), stream(cores), stream(2 * cores));
    }
    Ok(())
}
