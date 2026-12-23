//! The voice of Ming (its "Talker"): a program apart from the model that listens. It receives
//! the text of the response and renders speech, a slice of 80 ms of sound per step:
//!
//! 1. a small language model of the Qwen2 family reads the instruction and the text, then
//!    advances one step per slice;
//! 2. from its state, a diffusion head makes the 64 numbers that describe the slice;
//! 3. an aggregator turns those 64 numbers into the language model's next input;
//! 4. a sound decoder turns the slices into a wave.
//!
//! `speak` chains the four, from a text (cut and wrapped by `voice_text`) to a wave.
//! Formulas: `talker/inference.py` and `talker/talker_module/` of the official program, the
//! Qwen2 model of the transformers library and the rotation of the x-transformers library.

use crate::calc::{each_chunk, par_map, rms_norm, silu, Mat, timed};
use crate::gguf::Val;
use crate::tok::Tokenizer;
use crate::voice_text;
use crate::weights::WeightStore;
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

/// True if the file is a voice of Ming converted by `qk convert`.
pub fn is(store: &WeightStore) -> bool {
    store.g.meta.get("general.architecture").and_then(Val::as_str) == Some("ming-voice")
}

/// A decoder of the Qwen2 family: normalization, attention with rotated positions where a few
/// key/value heads serve all the query heads, then a gated feed-forward.
pub struct Qwen {
    /// What its tensor names start with.
    prefix: String,
    pub layers: usize,
    pub n: usize,
    heads: usize,
    kv_heads: usize,
    theta: f32,
    eps: f32,
    /// How many positions a position sees, itself included (0: all those before it).
    window: usize,
}

/// What a Qwen decoder keeps of the positions already read.
#[derive(Default, Clone)]
pub struct QwenMem {
    /// Per layer, the keys (already rotated) and the values of every position read.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pub len: usize,
}

/// A stack of blocks of the "DiT" family, as the diffusion head and the aggregator use it:
/// normalization, attention where every position sees all the others, then a feed-forward.
pub struct Dit {
    prefix: String,
    blocks: usize,
    n: usize,
    heads: usize,
}

pub struct Voice {
    pub store: WeightStore,
    mats: Mutex<HashMap<String, Arc<Mat>>>,
    vecs: Mutex<HashMap<String, Arc<Vec<f32>>>>,
    /// The small language model.
    pub llm: Qwen,
    /// The diffusion head and the aggregator.
    flow: Dit,
    agg: Dit,
    /// How many times the diffusion head refines a slice, and how hard the language model's
    /// state steers it.
    pub steps: usize,
    cfg: f32,
    /// How many numbers describe a slice of sound.
    pub latent: usize,
    /// The sound decoder: its transformer, how many of its positions a slice becomes, how
    /// many samples a position gives, and how many samples a second holds.
    dec: Qwen,
    up: usize,
    hop: usize,
    pub rate: usize,
}

/// The noise the diffusion head starts from: numbers drawn around zero (normal law), replayable
/// from a seed. Not the official program's draw: same seed, another voice of the same sentence.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Noise {
        Noise(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// A number between 0 and 1, never 0 (xorshift64*).
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        ((-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()) as f32
    }
}

/// One frame of sound from its spectrum (inverse real Fourier transform of `2 × (re.len() − 1)`
/// samples, scaled by their number). Any size, so no fast transform: a sample and its mirror
/// share their sums, and a table gives every cosine and sine.
fn frame(re: &[f32], im: &[f32], cos: &[f64], sin: &[f64]) -> Vec<f32> {
    let half = re.len() - 1;
    let size = 2 * half;
    let mut out = vec![0f32; size];
    for n in 0..=half {
        let (mut a, mut b, mut at) = (0f64, 0f64, 0);
        for k in 1..half {
            at += n;
            if at >= size {
                at -= size;
            }
            a += re[k] as f64 * cos[at];
            b += im[k] as f64 * sin[at];
        }
        let ends = re[0] as f64 + if n % 2 == 0 { re[half] as f64 } else { -(re[half] as f64) };
        out[n] = ((ends + 2.0 * (a - b)) / size as f64) as f32;
        if n > 0 && n < half {
            out[size - n] = ((ends + 2.0 * (a + b)) / size as f64) as f32;
        }
    }
    out
}

/// Cuts the silence at the end of a piece of speech, as the official program does
/// (`silence_holder`): the sound is looked at in tenths of a second, and kept up to the last
/// one that is not silent, plus three tenths.
pub fn trim(wave: &[f32], rate: usize) -> &[f32] {
    let (tenth, tail) = (rate / 10, rate * 3 / 10);
    if wave.len() < tenth {
        return &wave[..wave.len().min(tail)];
    }
    let whole = wave.len() / tenth * tenth;
    let loud = |f: &&[f32]| f.iter().map(|x| x.abs() as f64).sum::<f64>() / tenth as f64 > 1e-3;
    match wave[..whole].chunks_exact(tenth).rposition(|f| loud(&f)) {
        Some(last) => &wave[..whole.min((last + 1) * tenth + tail)],
        None => &wave[..wave.len().min(tail)],
    }
}

/// e to the power `x`, right to a few ten-millionths of its value, without calling the system's
/// function: only additions and multiplications, so the compiler does sixteen values at once.
/// x = k × ln 2 + r with k whole: e^r is a short polynomial, 2^k is written straight into the
/// bits of the result.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    // the nearest whole number, by adding and removing a number so large it has no fraction left
    const WHOLE: f32 = 12_582_912.0;
    let k = (x * std::f32::consts::LOG2_E + WHOLE) - WHOLE;
    let r = x - k * 0.693_359_4 + k * 2.121_944_4e-4;
    let e = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    e * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

/// The activation of the DiT feed-forward (GELU, "tanh" form), on a whole row. Written as
/// x / (1 + e^−2u): the same function as 0.5 x (1 + tanh u).
fn gelu(row: &mut [f32]) {
    let c = 2.0 * (2.0 / std::f32::consts::PI).sqrt();
    row.iter_mut().for_each(|x| *x /= 1.0 + exp(-c * (*x + 0.044715 * *x * *x * *x)));
}

/// The rows `rows` of `x` [n per row], end to end.
fn pick(x: &[f32], n: usize, rows: &[usize]) -> Vec<f32> {
    rows.iter().flat_map(|&r| &x[r * n..][..n]).copied().collect()
}

/// The instants of the diffusion, from 0 (noise) to 1 (sound): the official grid
/// (`get_epss_timesteps`), then tightened towards the start ("sway", coefficient −1).
pub fn times(steps: usize) -> Vec<f32> {
    let grid: &[u32] = match steps {
        5 => &[0, 2, 4, 8, 16, 32],
        6 => &[0, 2, 4, 6, 8, 16, 32],
        7 => &[0, 2, 4, 6, 8, 16, 24, 32],
        10 => &[0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
        12 => &[0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        16 => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        _ => &[],
    };
    let t: Vec<f32> = match grid.is_empty() {
        true => (0..=steps).map(|i| i as f32 / steps as f32).collect(),
        false => grid.iter().map(|&g| g as f32 / 32.0).collect(),
    };
    t.iter().map(|&t| t - ((std::f32::consts::FRAC_PI_2 * t).cos() - 1.0 + t)).collect()
}

/// Rotates the positions into queries or keys [heads × d per position], as the transformers
/// library does: the two halves of a head are the two coordinates of the rotated pairs.
fn rotate(x: &mut [f32], width: usize, d: usize, first: usize, theta: f32) {
    let half = d / 2;
    let inv: Vec<f32> = (0..half).map(|i| 1.0 / theta.powf(2.0 * i as f32 / d as f32)).collect();
    each_chunk(x, width, |t, row| {
        let at = (first + t) as f32;
        for head in row.chunks_exact_mut(d) {
            for i in 0..half {
                let (sin, cos) = (at * inv[i]).sin_cos();
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * cos - b * sin;
                head[i + half] = b * cos + a * sin;
            }
        }
    });
}

impl Voice {
    pub fn open(store: WeightStore) -> io::Result<Voice> {
        if !is(&store) {
            return Err(io::Error::other("this file is not a voice of Ming (convert its talker directory with qk convert)"));
        }
        let int = |key: &str| store.g.u64(key).map(|v| v as usize);
        let float = |key: &str| store.g.meta.get(key).and_then(Val::as_f64).map(|v| v as f32).ok_or_else(|| io::Error::other(format!("{key} is missing")));
        let llm = Qwen {
            prefix: "model.".into(),
            layers: int("voice.llm.block_count")?,
            n: int("voice.llm.embedding_length")?,
            heads: int("voice.llm.head_count")?,
            kv_heads: int("voice.llm.head_count_kv")?,
            theta: float("voice.llm.rope_theta")?,
            eps: float("voice.llm.rms_eps")?,
            window: 0,
        };
        let dec = Qwen {
            prefix: "vae.decoder.decoder.".into(),
            layers: int("voice.decoder.block_count")?,
            n: int("voice.decoder.embedding_length")?,
            heads: int("voice.decoder.head_count")?,
            kv_heads: int("voice.decoder.head_count_kv")?,
            theta: float("voice.decoder.rope_theta")?,
            eps: float("voice.decoder.rms_eps")?,
            window: int("voice.decoder.window")?,
        };
        let (up, hop, rate) = (int("voice.decoder.patch_size")?, int("voice.decoder.hop_length")?, int("voice.sample_rate")?);
        let dit = |prefix: &str, key: &str| -> io::Result<Dit> {
            Ok(Dit { prefix: prefix.into(), blocks: int(&format!("{key}.block_count"))?, n: int(&format!("{key}.embedding_length"))?, heads: int(&format!("{key}.head_count"))? })
        };
        let (flow, agg) = (dit("cfm.model.", "voice.flow")?, dit("aggregator.", "voice.aggregator")?);
        let (steps, cfg, latent) = (int("voice.steps")?, float("voice.cfg_strength")?, int("voice.latent_length")?);
        Ok(Voice { store, mats: Mutex::default(), vecs: Mutex::default(), llm, flow, agg, steps, cfg, latent, dec, up, hop, rate })
    }

    /// A matrix, read from the file the first time and kept: the voice runs its layers at every step.
    fn mat(&self, name: &str) -> io::Result<Arc<Mat>> {
        if let Some(m) = self.mats.lock().unwrap().get(name) {
            return Ok(m.clone());
        }
        // QK_VOICE_EXACT=1: the sums in double precision, twice slower, to compare number for number
        static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // QK_VOICE_BITS: the weights of a file kept in 16 bits are rounded when loaded. "8" (the
        // default: half the memory to go through, the same sound to the ear), "16" (as they
        // are), "4", or brick by brick among llm, flow, agg, dec: "8,flow=4,agg=4".
        static BITS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let bits = BITS.get_or_init(|| std::env::var("QK_VOICE_BITS").unwrap_or_default());
        let brick = match name {
            _ if name.starts_with("model.") => "llm",
            _ if name.starts_with("cfm.") => "flow",
            _ if name.starts_with("aggregator.") => "agg",
            _ if name.starts_with("vae.") => "dec",
            _ => "",
        };
        let mut wanted = "8";
        for part in bits.split(',').filter(|p| !p.is_empty()) {
            match part.split_once('=') {
                Some((b, n)) if b == brick => wanted = n,
                None => wanted = part,
                _ => {}
            }
        }
        let m = self.store.mat(name)?;
        let m = Arc::new(match wanted {
            _ if *EXACT.get_or_init(|| std::env::var_os("QK_VOICE_EXACT").is_some()) => m.exact(),
            "16" => m.single(),
            "4" => m.rounded(4),
            _ => m.rounded(8).single(),
        });
        self.mats.lock().unwrap().insert(name.to_string(), m.clone());
        Ok(m)
    }

    fn vec(&self, name: &str) -> io::Result<Arc<Vec<f32>>> {
        if let Some(v) = self.vecs.lock().unwrap().get(name) {
            return Ok(v.clone());
        }
        let v = Arc::new(self.store.vec(name)?);
        self.vecs.lock().unwrap().insert(name.to_string(), v.clone());
        Ok(v)
    }

    fn linear(&self, name: &str, x: &[f32], bias: bool) -> io::Result<Vec<f32>> {
        let mut y = self.mat(&format!("{name}.weight"))?.mul(x);
        if bias {
            let b = self.vec(&format!("{name}.bias"))?;
            y.chunks_exact_mut(b.len()).for_each(|v| v.iter_mut().zip(b.iter()).for_each(|(a, b)| *a += b));
        }
        Ok(y)
    }

    fn norm(&self, gain: &str, x: &[f32], n: usize, eps: f32) -> io::Result<Vec<f32>> {
        let g = self.vec(gain)?;
        let mut out = x.to_vec();
        each_chunk(&mut out, n, |_, tok| {
            rms_norm(tok, n, eps);
            tok.iter_mut().zip(g.iter()).for_each(|(a, g)| *a *= g);
        });
        Ok(out)
    }

    /// The language model's embedding of each token. [n × tokens]
    pub fn embed(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let rows: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        self.store.rows("model.embed_tokens.weight", &rows)
    }

    /// Reads new positions, given by their input states `x` [n per position], after those
    /// already in `mem`; returns their normalized final states. `seen(l, x)` receives the
    /// states after layer `l` (0: the input).
    pub fn qwen_read(&self, q: &Qwen, mem: &mut QwenMem, mut x: Vec<f32>, seen: &dyn Fn(usize, &[f32])) -> io::Result<Vec<f32>> {
        let (n, d) = (q.n, q.n / q.heads);
        let (t, past, kw, group) = (x.len() / n, mem.len, q.kv_heads * d, q.heads / q.kv_heads);
        let scale = (d as f32).powf(-0.5);
        mem.keys.resize_with(q.layers, Vec::new);
        mem.values.resize_with(q.layers, Vec::new);
        seen(0, &x);
        for il in 0..q.layers {
            let p = format!("{}layers.{il}", q.prefix);
            let h = self.norm(&format!("{p}.input_layernorm.weight"), &x, n, q.eps)?;
            let mut queries = self.linear(&format!("{p}.self_attn.q_proj"), &h, true)?;
            let mut keys = self.linear(&format!("{p}.self_attn.k_proj"), &h, true)?;
            rotate(&mut queries, n, d, past, q.theta);
            rotate(&mut keys, kw, d, past, q.theta);
            mem.keys[il].extend_from_slice(&keys);
            mem.values[il].extend(self.linear(&format!("{p}.self_attn.v_proj"), &h, true)?);
            let (keys, values) = (&mem.keys[il], &mem.values[il]);
            // each new position looks at itself and at what is before it (all of it, or a window)
            let mixed = par_map(t, |i| {
                let count = past + i + 1;
                let from = if q.window > 0 { count.saturating_sub(q.window) } else { 0 };
                let (mut out, mut score) = (vec![0f32; n], vec![0f32; count - from]);
                for head in 0..q.heads {
                    let at = (head / group) * d;
                    let query = &queries[i * n + head * d..][..d];
                    for (j, s) in score.iter_mut().enumerate() {
                        *s = query.iter().zip(&keys[(from + j) * kw + at..][..d]).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    let top = score.iter().fold(f32::MIN, |a, &b| a.max(b));
                    let mut total = 0f32;
                    score.iter_mut().for_each(|s| {
                        *s = (*s - top).exp();
                        total += *s;
                    });
                    for (j, &s) in score.iter().enumerate() {
                        let w = s / total;
                        out[head * d..][..d].iter_mut().zip(&values[(from + j) * kw + at..][..d]).for_each(|(o, v)| *o += w * v);
                    }
                }
                out
            });
            let attended = self.linear(&format!("{p}.self_attn.o_proj"), &mixed.concat(), false)?;
            x.iter_mut().zip(&attended).for_each(|(a, b)| *a += b);

            let h = self.norm(&format!("{p}.post_attention_layernorm.weight"), &x, n, q.eps)?;
            let mut gate = self.linear(&format!("{p}.mlp.gate_proj"), &h, false)?;
            let up = self.linear(&format!("{p}.mlp.up_proj"), &h, false)?;
            gate.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
            let fed = self.linear(&format!("{p}.mlp.down_proj"), &gate, false)?;
            x.iter_mut().zip(&fed).for_each(|(a, b)| *a += b);
            seen(il + 1, &x);
        }
        mem.len += t;
        self.norm(&format!("{}norm.weight", q.prefix), &x, n, q.eps)
    }

    /// Runs a stack of DiT blocks, then its final layer, over `seqs` independent sequences
    /// laid end to end in `x` [n per position]; returns the output of position `keep` of each
    /// sequence, the only one its callers read. Positions are rotated into the queries and
    /// the keys, pair of neighbours by pair of neighbours.
    fn dit(&self, d: &Dit, mut x: Vec<f32>, seqs: usize, keep: usize) -> io::Result<Vec<f32>> {
        let (n, hd) = (d.n, d.n / d.heads);
        let t = x.len() / n / seqs;
        let inv = self.vec(&format!("{}rotary_embed.inv_freq", d.prefix))?;
        let scale = (hd as f32).powf(-0.5);
        // the sine and cosine of every rotation, once: [position][pair]
        let table: Vec<(f32, f32)> = (0..t).flat_map(|at| inv.iter().map(move |f| (at as f32 * f).sin_cos())).collect();
        let turn = |v: &mut [f32], rows: &[usize]| {
            for (row, at) in v.chunks_exact_mut(n).zip(rows) {
                let angles = &table[at % t * inv.len()..][..inv.len()];
                for head in row.chunks_exact_mut(hd) {
                    for (pair, &(sin, cos)) in head.chunks_exact_mut(2).zip(angles) {
                        let (a, b) = (pair[0], pair[1]);
                        pair[0] = a * cos - b * sin;
                        pair[1] = b * cos + a * sin;
                    }
                }
            }
        };
        let all: Vec<usize> = (0..seqs * t).collect();
        let kept: Vec<usize> = (0..seqs).map(|s| s * t + keep).collect();
        for ib in 0..d.blocks {
            let p = format!("{}blocks.{ib}", d.prefix);
            // the last block only serves the position that is kept: the others are not worked out
            let last = ib + 1 == d.blocks;
            let rows = if last { &kept } else { &all };
            let h = self.norm(&format!("{p}.norm1.weight"), &x, n, 1e-6)?;
            let mut queries = self.linear(&format!("{p}.attn.to_q"), &pick(&h, n, rows), true)?;
            let mut keys = self.linear(&format!("{p}.attn.to_k"), &h, true)?;
            let values = self.linear(&format!("{p}.attn.to_v"), &h, true)?;
            turn(&mut queries, rows);
            turn(&mut keys, &all);
            let mut mixed = vec![0f32; rows.len() * n];
            let mut score = vec![0f32; t];
            for ((out, query), row) in mixed.chunks_exact_mut(n).zip(queries.chunks_exact(n)).zip(rows) {
                let first = row / t * t;
                for head in 0..d.heads {
                    let at = head * hd;
                    let query = &query[at..][..hd];
                    for (j, s) in score.iter_mut().enumerate() {
                        *s = query.iter().zip(&keys[(first + j) * n + at..][..hd]).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    let top = score.iter().fold(f32::MIN, |a, &b| a.max(b));
                    let total: f32 = score.iter_mut().map(|s| {
                        *s = (*s - top).exp();
                        *s
                    }).sum();
                    for (j, &s) in score.iter().enumerate() {
                        let w = s / total;
                        out[at..][..hd].iter_mut().zip(&values[(first + j) * n + at..][..hd]).for_each(|(o, v)| *o += w * v);
                    }
                }
            }
            let attended = self.linear(&format!("{p}.attn.to_out.0"), &mixed, true)?;
            if last {
                x = pick(&x, n, rows);
            }
            x.iter_mut().zip(&attended).for_each(|(a, b)| *a += b);

            let h = self.norm(&format!("{p}.norm2.weight"), &x, n, 1e-6)?;
            let mut wide = self.linear(&format!("{p}.mlp.ff.0.0"), &h, true)?;
            let width = wide.len() / rows.len();
            each_chunk(&mut wide, width, |_, row| gelu(row));
            let fed = self.linear(&format!("{p}.mlp.ff.2"), &wide, true)?;
            x.iter_mut().zip(&fed).for_each(|(a, b)| *a += b);
        }
        let h = self.norm(&format!("{}final_layer.norm_final.weight", d.prefix), &x, n, 1e-6)?;
        self.linear(&format!("{}final_layer.linear", d.prefix), &h, true)
    }

    /// What the diffusion head receives of an instant: sines and cosines of it, then two layers.
    fn instant(&self, t: f32) -> io::Result<Vec<f32>> {
        let first = self.mat("cfm.model.t_embedder.time_mlp.0.weight")?;
        let half = first.cols() / 2;
        let step = 10000f32.ln() / (half - 1) as f32;
        let mut waves = vec![0f32; 2 * half];
        for i in 0..half {
            let (sin, cos) = (1000.0 * t * (i as f32 * -step).exp()).sin_cos();
            (waves[i], waves[half + i]) = (sin, cos);
        }
        let mut h = self.linear("cfm.model.t_embedder.time_mlp.0", &waves, true)?;
        h.iter_mut().for_each(|a| *a = silu(*a));
        self.linear("cfm.model.t_embedder.time_mlp.2", &h, true)
    }

    /// The diffusion head: from the language model's `state`, the slices just before
    /// (`history`) and a `noise` of the size of the slices to make, the numbers of those
    /// slices. At each of its steps the head is asked twice which way to move the noise, with
    /// the state and without it, and the gap between the two answers is amplified (`cfg`).
    /// No noise is added on the way: the official program's default (temperature 0).
    pub fn slice(&self, state: &[f32], history: &[f32], noise: &[f32]) -> io::Result<Vec<f32>> {
        let with = self.linear("cfm.model.c_embedder.cond_embedder", state, true)?;
        let without = self.vec("cfm.model.c_embedder.cond_embedder.bias")?;
        let past = self.linear("cfm.model.x_embedder", history, true)?;
        let times = times(self.steps);
        let mut y = noise.to_vec();
        for step in 0..self.steps {
            let instant = self.instant(times[step])?;
            let now = self.linear("cfm.model.x_embedder", &y, true)?;
            let mut x = Vec::with_capacity(2 * (instant.len() + past.len() + now.len()));
            for steer in [&with[..], &without[..]] {
                x.extend(instant.iter().zip(steer).map(|(t, c)| t + c));
                x.extend_from_slice(&past);
                x.extend_from_slice(&now);
            }
            let moves = self.dit(&self.flow, x, 2, 2)?;
            let (steered, free) = moves.split_at(y.len());
            let dt = times[step + 1] - times[step];
            for ((y, &a), &b) in y.iter_mut().zip(steered).zip(free) {
                *y += (a + (a - b) * self.cfg) * dt;
            }
        }
        Ok(y)
    }

    /// The aggregator: turns the slices just made into the language model's next input.
    pub fn aggregate(&self, slices: &[f32]) -> io::Result<Vec<f32>> {
        let mut x = self.vec("aggregator.word_embedder.weight")?.to_vec();
        x.extend(self.linear("aggregator.x_embedder", slices, true)?);
        self.dit(&self.agg, x, 1, 0)
    }

    /// True if the language model's `state` says the sentence is over.
    pub fn stops(&self, state: &[f32]) -> io::Result<bool> {
        let odds = self.linear("stop_head", state, true)?;
        Ok(odds[1] > odds[0])
    }

    /// The sound decoder: the slices of a piece of speech [latent per slice] become a wave.
    /// Each slice is stretched into several positions (straight lines between slices), a
    /// transformer where a position sees the few before it reads them, and each position
    /// gives the spectrum of a frame of sound (loudness and phase per frequency); the frames,
    /// four times longer than their spacing, are added where they overlap.
    pub fn decode(&self, slices: &[f32]) -> io::Result<Vec<f32>> {
        let n = self.dec.n;
        let coarse = self.linear("vae.decoder.fc1", slices, true)?;
        let count = coarse.len() / n;
        // linear stretch, as torch's `Upsample(mode="linear", align_corners=False)`
        let mut x = vec![0f32; count * self.up * n];
        for (i, row) in x.chunks_exact_mut(n).enumerate() {
            let at = ((i as f32 + 0.5) / self.up as f32 - 0.5).max(0.0);
            let first = at as usize;
            let (next, part) = ((first + 1).min(count - 1), at - first as f32);
            let (a, b) = (&coarse[first * n..][..n], &coarse[next * n..][..n]);
            row.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (a, b))| *o = (1.0 - part) * a + part * b);
        }
        let h = timed(|| "voice 4a: decoder transformer".into(), || self.qwen_read(&self.dec, &mut QwenMem::default(), x, &|_, _| ()))?;
        let spectra = self.linear("vae.decoder.head.out", &h, true)?;
        let window = self.vec("vae.decoder.head.istft.window")?;
        let (size, frames) = (window.len(), count * self.up);
        let bins = size / 2 + 1;
        let turn = |i: usize| std::f64::consts::TAU * i as f64 / size as f64;
        let (cos, sin): (Vec<f64>, Vec<f64>) = ((0..size).map(|i| turn(i).cos()).collect(), (0..size).map(|i| turn(i).sin()).collect());
        let waves = timed(|| "voice 4b: frames of sound".into(), || par_map(frames, |f| {
            let (loud, phase) = spectra[f * 2 * bins..][..2 * bins].split_at(bins);
            let loud: Vec<f32> = loud.iter().map(|m| m.exp().min(100.0)).collect();
            let re: Vec<f32> = loud.iter().zip(phase).map(|(m, p)| m * p.cos()).collect();
            let im: Vec<f32> = loud.iter().zip(phase).map(|(m, p)| m * p.sin()).collect();
            frame(&re, &im, &cos, &sin)
        }));
        // overlap and add, then undo the weight the windows put on each sample
        let mut sum = vec![0f32; (frames - 1) * self.hop + size];
        let mut weight = vec![0f32; sum.len()];
        for (f, wave) in waves.iter().enumerate() {
            for (i, (x, w)) in wave.iter().zip(window.iter()).enumerate() {
                sum[f * self.hop + i] += x * w;
                weight[f * self.hop + i] += w * w;
            }
        }
        let pad = (size - self.hop) / 2;
        Ok(sum[pad..sum.len() - pad].iter().zip(&weight[pad..]).map(|(y, w)| y / w).collect())
    }

    /// Says a text: cut into pieces, each piece read by the language model, then slice after
    /// slice until the stop head says the piece is over (never before the fifth slice, as
    /// the official program), decoded, and cut at its last silence. `said` is given each piece
    /// once it is done: its text, its sound.
    ///
    /// A piece that does not stop is a failed draw: it happens on texts the voice did not
    /// learn on (see `voice_text::spoken`), and the official program lets it run for a
    /// thousand slices. Here, past three times the length its text calls for, the piece is
    /// said again with the draws that follow, and cut short if it fails twice.
    pub fn speak(&self, tok: &Tokenizer, text: &str, language: Option<&str>, voice: &str, seed: u64, said: &mut dyn FnMut(&str, &[f32])) -> io::Result<Vec<f32>> {
        let (mut noise, mut wave) = (Noise::new(seed), Vec::new());
        for piece in voice_text::pieces(voice_text::unlabelled(text)) {
            let tokens = voice_text::prompt(tok, &piece, language, voice);
            let most = voice_text::most_slices(&piece);
            let mut slices = Vec::new();
            for again in [false, true] {
                let mut mem = QwenMem::default();
                let read = timed(|| "voice 1: language model".into(), || self.qwen_read(&self.llm, &mut mem, self.embed(&tokens)?, &|_, _| ()))?;
                let (mut state, mut history, mut over) = (read[read.len() - self.llm.n..].to_vec(), vec![0f32; self.latent], false);
                slices.clear();
                for step in 0..most {
                    let start: Vec<f32> = (0..self.latent).map(|_| noise.normal()).collect();
                    let slice = timed(|| "voice 2: diffusion head".into(), || self.slice(&state, &history, &start))?;
                    slices.extend_from_slice(&slice);
                    over = step > 3 && self.stops(&state)?;
                    if over {
                        break;
                    }
                    let next = timed(|| "voice 3: aggregator".into(), || self.aggregate(&slice))?;
                    state = timed(|| "voice 1: language model".into(), || self.qwen_read(&self.llm, &mut mem, next, &|_, _| ()))?;
                    history = slice;
                }
                if over {
                    break;
                }
                if std::env::var_os("QK_PROFILE").is_some() {
                    eprintln!("[a piece did not stop, {}: {piece:?}]", if again { "cut short" } else { "said again" });
                }
                if again {
                    slices.truncate(most / 3 * self.latent);
                }
            }
            let sound = timed(|| "voice 4: sound decoder".into(), || self.decode(&slices))?;
            let kept = trim(&sound, self.rate);
            said(&piece, kept);
            wave.extend_from_slice(kept);
        }
        Ok(wave)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// The quick exponential and the activation built on it stay within a millionth of the exact ones.
    #[test]
    fn the_quick_exponential_follows_the_exact_one() {
        for i in -800..=800 {
            let x = i as f32 / 10.0;
            assert!((exp(x) as f64 / (x as f64).exp() - 1.0).abs() < 1e-6, "exp({x}) = {}", exp(x));
        }
        let xs: Vec<f32> = (-600..=600).map(|i| i as f32 / 100.0).collect();
        let mut got = xs.clone();
        gelu(&mut got);
        for (&x, &g) in xs.iter().zip(&got) {
            let z = x as f64;
            let want = 0.5 * z * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (z + 0.044715 * z * z * z)).tanh());
            assert!((g as f64 - want).abs() < 2e-6, "gelu({x}) = {g} for {want}");
        }
    }

    /// One frame of sound from its spectrum is the inverse Fourier transform written plainly.
    #[test]
    fn a_frame_is_the_inverse_transform() {
        let (half, size) = (12, 24);
        let (cos, sin): (Vec<f64>, Vec<f64>) = (0..size).map(|j| (TAU * j as f64 / size as f64).cos()).zip((0..size).map(|j| (TAU * j as f64 / size as f64).sin())).unzip();
        let re: Vec<f32> = (0..=half).map(|k| ((k * 37 % 11) as f32 - 5.0) / 3.0).collect();
        let mut im: Vec<f32> = (0..=half).map(|k| ((k * 53 % 13) as f32 - 6.0) / 4.0).collect();
        (im[0], im[half]) = (0.0, 0.0);
        let got = frame(&re, &im, &cos, &sin);
        assert_eq!(got.len(), size);
        for n in 0..size {
            // the spectrum of a real signal: the second half mirrors the first
            let mut sum = re[0] as f64 + if n % 2 == 0 { re[half] as f64 } else { -(re[half] as f64) };
            for k in 1..half {
                let angle = TAU * (k * n) as f64 / size as f64;
                sum += 2.0 * (re[k] as f64 * angle.cos() - im[k] as f64 * angle.sin());
            }
            assert!((got[n] as f64 - sum / size as f64).abs() < 1e-6, "sample {n}: {} for {}", got[n], sum / size as f64);
        }
    }

    /// The silence at the end of a piece of speech is cut three tenths of a second after the last sound.
    #[test]
    fn the_silence_at_the_end_is_cut() {
        let mut wave = vec![0.5f32; 500];
        wave.extend([0.0; 1500]);
        assert_eq!(trim(&wave, 1000).len(), 800);
        assert_eq!(trim(&[0.0; 2000], 1000).len(), 300);
        assert_eq!(trim(&[0.5; 50], 1000).len(), 50);
        assert_eq!(trim(&[0.5; 2000], 1000).len(), 2000);
    }

    /// The rows picked from a table, the instants of the diffusion, and the rotation of the positions.
    #[test]
    fn rows_instants_and_rotation_follow_their_definition() {
        let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(pick(&x, 3, &[3, 0]), [9.0, 10.0, 11.0, 0.0, 1.0, 2.0]);

        // without an official grid: evenly spaced, then tightened towards the start (1 − cos(π t / 2))
        let t = times(4);
        for (i, want) in [0.0, 0.076_120_47, 0.292_893_2, 0.617_316_6, 1.0].into_iter().enumerate() {
            assert!((t[i] - want as f32).abs() < 1e-6, "instant {i}: {}", t[i]);
        }
        for steps in [5, 6, 7, 10, 12, 16] {
            let t = times(steps);
            assert!(t.len() == steps + 1 && t[0] == 0.0 && (t[steps] - 1.0).abs() < 1e-6 && t.windows(2).all(|p| p[0] < p[1]), "{steps} steps");
        }
        assert!((times(5)[1] - (1.0 - (std::f32::consts::FRAC_PI_2 / 16.0).cos())).abs() < 1e-6);

        // one head of 4 values per position; the second row is position 3
        let mut x = vec![0.3f32, -0.2, 0.9, 0.4, 1.0, 0.0, 0.0, 1.0];
        let before = x.clone();
        rotate(&mut x, 4, 4, 2, 10000.0);
        let want = [3f32.cos(), -(0.03f32.sin()), 3f32.sin(), 0.03f32.cos()];
        assert!(x[4..].iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{:?}", &x[4..]);
        // a rotation keeps the length of each pair
        for i in 0..2 {
            assert!((x[i].hypot(x[i + 2]) - before[i].hypot(before[i + 2])).abs() < 1e-6);
        }
    }
}
