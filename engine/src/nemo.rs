//! The NemoChonk model computation (Mistral), step by step, in llama.cpp's order
//! (`nemochonk.cpp`, tag b13526). Each recorded value is named after the llama.cpp tensor its
//! output is compared against.
//!
//! Forty layers work on three residual streams. A layer reads a weighted sum of the streams,
//! passes it through a mixer with a memory (delta rule, 32 layers) or through an attention over
//! the tokens already read (8 layers), and writes the result back into the streams. It then does
//! the same with a feed-forward part: dense (4 layers), experts (28 layers) or nothing (8 layers).

use crate::cache::{Cache, Stats};
use crate::calc::{best, dots, each, each_chunk, l2_norm, par, par_map, rms_norm, round_bf16, round_f16, sigmoid, silu, softplus, timed, Mat, Q80};
use crate::gguf::Val;
use crate::kernels::{self, PACK};
use crate::model::{output_stats, Trace};
use crate::weights::{Expert, WeightStore};
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// True if the file is a NemoChonk model.
pub fn is(store: &WeightStore) -> bool {
    store.g.meta.get("general.architecture").and_then(Val::as_str) == Some("nemochonk")
}

/// Number of residual streams (`hyper_connection.count`): the code is written for three.
const HC: usize = 3;
/// Updates of a mixer's memory per token (`ssm_householder_count` in llama.cpp, not in the file).
const STEPS: usize = 3;
/// The feed-forward activation is bounded before being squared (`relu_clamp`, not in the file).
const CLAMP: f32 = 16.0;
/// Tokens whose experts are computed together: bounds the memory of the intermediate values.
const MOE_BATCH: usize = 64;

/// Over the batches of several tokens: the picks made, and the distinct experts they fell on.
/// The gap between the two is what grouping the tokens of a batch by expert can share.
static PICKS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The picks made in batches of several tokens, and the distinct experts they fell on.
pub fn shared_picks() -> (u64, u64) {
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    (PICKS[0].load(relaxed), PICKS[1].load(relaxed))
}

/// What a layer is made of.
#[derive(Clone, Copy)]
struct Kind {
    /// Mixer with a memory (true) or attention over the tokens read (false).
    mixer: bool,
    /// A feed-forward part, and whether it is made of experts.
    ffn: bool,
    moe: bool,
}

pub struct Nemo {
    pub store: WeightStore,
    pub n_layer: usize,
    pub n_embd: usize,
    /// Small numbers added under the square root: RMS normalization, mean-variance normalization.
    eps: f32,
    eps_norm: f32,
    kinds: Vec<Kind>,
    /// Mixers: heads, key size, value size per head, width of the convolution.
    mix: (usize, usize, usize, usize),
    /// Attention: query heads and their size; the indexer's heads, their size, and how many
    /// tokens it keeps.
    heads: usize,
    head_dim: usize,
    idx_heads: usize,
    idx_dim: usize,
    top_k: usize,
    /// Experts per layer, experts consulted per token, scale of their weights.
    n_expert: usize,
    n_used: usize,
    w_scale: f32,
    w_norm: bool,
    bias_on_logits: bool,
    /// The dense weights, read once and kept in memory. The input table stays on the SSD.
    mats: Mutex<HashMap<String, Arc<Mat>>>,
    vecs: Mutex<HashMap<String, Arc<Vec<f32>>>>,
    /// Experts read from the SSD, held in fixed-size memory.
    cache: Mutex<Cache>,
    /// Seconds spent in the mixers and attention, in the feed-forward parts, in the output.
    clock: Mutex<[f64; 3]>,
}

/// What a layer keeps of the text already read.
#[derive(Default, Clone)]
pub struct LayerMem {
    /// Mixer: the convolution inputs of the last 3 tokens, and the memory of each head
    /// (`value size` rows of `key size` columns, in packs of 16 rows).
    conv: Vec<f32>,
    mem: Vec<f32>,
    /// Attention: key and value of every token read (16-bit), and its indexer key.
    k: Vec<f32>,
    v: Vec<f32>,
    idx: Vec<f32>,
}

/// What the engine keeps of the text already read, to read what follows without recomputing everything.
#[derive(Default)]
pub struct Memory {
    pub tokens: Vec<u32>,
    /// "result_norm" of the last token read: the next token is produced from it.
    pub last: Vec<f32>,
    layers: Vec<LayerMem>,
    /// The state at the last marker (`mark`).
    point: Option<Box<Marker>>,
}

/// What it takes to come back to a point of the text: per layer, a copy of the mixer's state
/// (convolution inputs, memory of the heads) and the lengths of the attention's three lists,
/// which only ever grow.
struct Marker {
    tokens: usize,
    last: Vec<f32>,
    layers: Vec<([Vec<f32>; 2], [usize; 3])>,
}

impl Memory {
    /// Sets a marker here (it replaces the previous one).
    pub fn mark(&mut self) {
        let layers = self.layers.iter().map(|c| ([c.conv.clone(), c.mem.clone()], [c.k.len(), c.v.len(), c.idx.len()])).collect();
        self.point = Some(Box::new(Marker { tokens: self.tokens.len(), last: self.last.clone(), layers }));
    }

    /// Number of tokens read at the time of the marker, if there is one.
    pub fn marked(&self) -> Option<usize> {
        self.point.as_ref().map(|p| p.tokens)
    }

    /// Returns to the marker: the memory becomes, bit for bit, what it was when the marker was
    /// set. The marker stays in place. Returns false if there is none.
    pub fn back(&mut self) -> bool {
        let Some(p) = self.point.take() else { return false };
        self.tokens.truncate(p.tokens);
        self.last.clone_from(&p.last);
        self.layers.truncate(p.layers.len());
        for (c, (copies, lens)) in self.layers.iter_mut().zip(&p.layers) {
            c.conv.clone_from(&copies[0]);
            c.mem.clone_from(&copies[1]);
            c.k.truncate(lens[0]);
            c.v.truncate(lens[1]);
            c.idx.truncate(lens[2]);
        }
        self.point = Some(p);
        true
    }
}

/// What the router decided for a chunk of tokens: per token, the experts chosen and their
/// weights, and the narrow projection ("latent") the experts work on.
struct Routing {
    picks: Vec<usize>,
    weights: Vec<f32>,
    latent: Vec<f32>,
}

/// Normalization to zero mean and unit variance, over groups of `n` values (`ggml_norm`).
fn layer_norm(x: &mut [f32], n: usize, eps: f32) {
    for g in x.chunks_exact_mut(n) {
        let mean = (g.iter().map(|&a| a as f64).sum::<f64>() / n as f64) as f32;
        g.iter_mut().for_each(|a| *a -= mean);
        let var = (g.iter().map(|&a| (a * a) as f64).sum::<f64>() / n as f64) as f32;
        let scale = 1.0 / (var + eps).sqrt();
        g.iter_mut().for_each(|a| *a *= scale);
    }
}

/// The feed-forward activation (`build_relu_clamp` then `ggml_sqr`): bounded, cut below zero, squared.
fn bounded_relu(v: f32) -> f32 {
    ((v * (1.0 / CLAMP)).tanh() * CLAMP).max(0.0)
}

impl Nemo {
    fn mat(&self, name: &str) -> io::Result<Arc<Mat>> {
        if let Some(m) = self.mats.lock().unwrap().get(name) {
            return Ok(m.clone());
        }
        let m = Arc::new(self.store.mat(name)?);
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

    /// `cache_gb`: memory given to the expert cache, in GB. It needs at least one slot per
    /// expert of a layer, so that a chunk of tokens can always be read.
    pub fn open(store: WeightStore, cache_gb: f64) -> io::Result<Nemo> {
        let g = &store.g;
        let key = |k: &str| format!("nemochonk.{k}");
        let num = |k: &str| g.u64(&key(k)).map(|v| v as usize);
        let float = |k: &str| g.meta.get(&key(k)).and_then(Val::as_f64).map(|v| v as f32).ok_or_else(|| bad(format!("missing metadata: {k}")));
        let n_layer = num("block_count")?;
        let kv_heads: Vec<usize> = g.arr(&key("attention.head_count_kv"))?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
        let (heads, d, inner, width) = (num("ssm.group_count")?, num("ssm.state_size")?, num("ssm.inner_size")?, num("ssm.conv_kernel")?);
        let gating = num("expert_gating_func")?;
        let bias = g.str(&key("router_bias_space"))?;
        if num("hyper_connection.count")? != HC || kv_heads.len() < n_layer || heads == 0 || inner % heads != 0 || (inner / heads) % PACK != 0 || d % PACK != 0 {
            return Err(bad("NemoChonk settings this engine is not written for"));
        }
        if gating != 2 || num("expert_shared_count")? != 1 || !matches!(bias, "score" | "logit") {
            return Err(bad("NemoChonk router settings this engine is not written for"));
        }
        let has = |name: String| store.tensor(&name).is_ok();
        let kinds = (0..n_layer)
            .map(|il| Kind { mixer: kv_heads[il] == 0, ffn: has(format!("blk.{il}.ffn_norm.weight")), moe: has(format!("blk.{il}.hc_moe_read.weight")) })
            .collect();
        let bytes = store.expert_bytes()?;
        let n_expert = num("expert_count")?;
        let places = ((cache_gb * 1e9) as usize / Expert::footprint(bytes)).max(n_expert);
        Ok(Nemo {
            n_layer,
            n_embd: num("embedding_length")?,
            eps: float("attention.layer_norm_rms_epsilon")?,
            eps_norm: float("attention.layer_norm_epsilon")?,
            kinds,
            mix: (heads, d, inner / heads, width),
            heads: num("attention.head_count")?,
            head_dim: num("attention.key_length")?,
            idx_heads: num("attention.indexer.head_count")?,
            idx_dim: num("attention.indexer.key_length")?,
            top_k: num("attention.indexer.top_k")?,
            n_expert,
            n_used: num("expert_used_count")?,
            w_scale: float("expert_weights_scale")?,
            w_norm: matches!(g.meta.get(&key("expert_weights_norm")), Some(Val::B(true))),
            bias_on_logits: bias == "logit",
            mats: Mutex::default(),
            vecs: Mutex::default(),
            cache: Mutex::new(Cache::new(places, bytes)),
            clock: Mutex::default(),
            store,
        })
    }

    /// Seconds spent since the start in: mixers and attention; the feed-forward parts (SSD
    /// reads included); the output (one score per vocabulary token).
    pub fn spent(&self) -> [f64; 3] {
        *self.clock.lock().unwrap()
    }

    fn clocked<T>(&self, part: usize, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.clock.lock().unwrap()[part] += start.elapsed().as_secs_f64();
        out
    }

    /// Number of slots in the expert cache, and what has passed through it since the start.
    pub fn cache_stats(&self) -> (usize, Stats) {
        let c = self.cache.lock().unwrap();
        (c.cap(), c.stats)
    }

    /// The starting streams: the embedding-table row of each token, copied on every stream.
    /// [streams × n_embd × tokens]
    pub fn start(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let rows: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        let embd = self.store.rows("token_embd.weight", &rows)?;
        Ok(embd.iter().flat_map(|&e| [e; HC]).collect())
    }

    /// What a block reads from the streams: their weighted sum, normalized. `label`: the name
    /// llama.cpp gives the normalized value ("norm-3", or "norm" for the output).
    fn read(&self, streams: &[f32], weights: &str, norm: &str, label: String, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let n = self.n_embd;
        let w = self.vec(weights)?;
        let mut out: Vec<f32> = streams.chunks_exact(HC).map(|s| s.iter().zip(w.iter()).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32).collect();
        each_chunk(&mut out, n, |_, tok| rms_norm(tok, n, self.eps));
        tr.put_as(label, &mut out);
        let gain = self.vec(norm)?;
        each_chunk(&mut out, n, |_, tok| tok.iter_mut().zip(gain.iter()).for_each(|(a, g)| *a *= g));
        Ok(out)
    }

    /// What a block writes into the streams: they are mixed together (weights in bf16, so
    /// llama.cpp rounds the streams to bf16 first), then each receives its share of `update`.
    fn write(&self, streams: &mut [f32], mix: &str, weights: &str, update: &[f32]) -> io::Result<()> {
        let n = self.n_embd;
        let (mix, w) = (self.vec(mix)?, self.vec(weights)?);
        let m: Vec<f64> = mix.iter().map(|&v| v as f64).collect();
        each_chunk(streams, HC * n, |t, tok| {
            for (s, &u) in tok.chunks_exact_mut(HC).zip(&update[t * n..(t + 1) * n]) {
                let old = [round_bf16(s[0]) as f64, round_bf16(s[1]) as f64, round_bf16(s[2]) as f64];
                for (i, v) in s.iter_mut().enumerate() {
                    *v = (m[HC * i] * old[0] + m[HC * i + 1] * old[1] + m[HC * i + 2] * old[2]) as f32 + w[i] * u;
                }
            }
        });
        Ok(())
    }

    /// The mixer (`build_gdp`). Each head keeps a memory: a matrix whose row j predicts value j
    /// from a key. For each token, the memory fades a little, then is corrected three times
    /// (delta rule) with three keys and three values, and is finally read with a query.
    fn mixer(&self, x: &[f32], il: usize, st: &mut LayerMem, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let (h, d, v, width) = self.mix;
        let name = |what: &str| format!("blk.{il}.{what}");
        let n_tok = x.len() / self.n_embd;
        let (nq, nk, nv) = (h * d, h * d * STEPS, h * v * STEPS);
        let ch = nq + nk + nv;

        // Queries, keys and values of all heads and steps, end to end for each token.
        let (q, k, val) = (self.mat(&name("attn_q.weight"))?.mul(x), self.mat(&name("attn_k.weight"))?.mul(x), self.mat(&name("attn_v.weight"))?.mul(x));
        let mut qkv = Vec::with_capacity(n_tok * ch);
        for t in 0..n_tok {
            qkv.extend_from_slice(&q[t * nq..(t + 1) * nq]);
            qkv.extend_from_slice(&k[t * nk..(t + 1) * nk]);
            qkv.extend_from_slice(&val[t * nv..(t + 1) * nv]);
        }
        drop((q, k, val));

        // Causal convolution: each channel mixes the current token and the 3 previous ones.
        let kernel = self.vec(&name("ssm_conv1d.weight"))?;
        if kernel.len() != ch * width {
            return Err(bad(format!("layer {il}: convolution of {} weights for {ch} channels", kernel.len())));
        }
        // `past`: the inputs of the tokens already read (3 at most), then those of the new ones.
        let hist = st.conv.len() / ch;
        let mut past = std::mem::take(&mut st.conv);
        past.extend_from_slice(&qkv);
        drop(qkv);
        let mut mixed = vec![0f32; n_tok * ch];
        each_chunk(&mut mixed, ch, |t, out| {
            for (c, o) in out.iter_mut().enumerate() {
                let mut sum = 0f32;
                for i in 0..width {
                    // token t − (width − 1) + i; before the start of the text, zero
                    if hist + t + i + 1 >= width {
                        sum += past[(hist + t + i + 1 - width) * ch + c] * kernel[c * width + i];
                    }
                }
                *o = silu(sum);
            }
            // queries and keys are brought to unit length, head by head and step by step
            l2_norm(&mut out[..nq + nk], d, 1e-6);
        });
        st.conv = past[past.len().saturating_sub((width - 1) * ch)..].to_vec();
        drop(past);

        // Per head and per step: beta scales the correction. Per head: gate, the fading.
        let mut beta = self.mat(&name("ssm_beta.weight"))?.mul(x);
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        let (dt, a) = (self.vec(&name("ssm_dt.bias"))?, self.vec(&name("ssm_a.weight"))?);
        let mut gate = self.mat(&name("ssm_alpha.weight"))?.mul(x);
        gate.iter_mut().enumerate().for_each(|(i, g)| *g = softplus(*g + dt[i % h]) * a[i % h]);

        // The delta rule. llama.cpp works on a square memory whose rows beyond the value size
        // stay at zero: only the first `v` rows are kept here.
        let scale = 1.0 / (d as f32).sqrt();
        if st.mem.is_empty() {
            st.mem = vec![0f32; h * v * d];
        }
        let heads: Vec<Mutex<&mut [f32]>> = st.mem.chunks_exact_mut(v * d).map(Mutex::new).collect();
        let per_head = par(h, |hd| {
            let mut mem = heads[hd].lock().unwrap();
            let mut o = vec![0f32; n_tok * v];
            let (mut key, mut err) = (vec![0f64; d], vec![0f32; v]);
            for t in 0..n_tok {
                let tok = &mixed[t * ch..(t + 1) * ch];
                let forget = gate[t * h + hd].exp();
                mem.iter_mut().for_each(|m| *m *= forget);
                for s in 0..STEPS {
                    let key32 = &tok[nq + s * nq + hd * d..][..d];
                    key.iter_mut().zip(key32).for_each(|(o, &a)| *o = a as f64);
                    // the error between the wanted value and the one the memory would return for this key
                    kernels::kernel().f32(&mem, &key, &mut err);
                    let (want, b) = (&tok[nq + nk + s * h * v + hd * v..][..v], beta[(t * STEPS + s) * h + hd]);
                    err.iter_mut().zip(want).for_each(|(e, &w)| *e = (w - *e) * b);
                    kernels::kernel().rank1(&mut mem, key32, &err);
                }
                key.iter_mut().zip(&tok[hd * d..][..d]).for_each(|(o, &a)| *o = a as f64);
                let now = &mut o[t * v..(t + 1) * v];
                kernels::kernel().f32(&mem, &key, now);
                now.iter_mut().for_each(|a| *a *= scale);
            }
            o
        });
        drop(heads);
        let mut out = vec![0f32; n_tok * h * v];
        for (hd, head) in per_head.chunks_exact(n_tok * v).enumerate() {
            for t in 0..n_tok {
                out[(t * h + hd) * v..][..v].copy_from_slice(&head[t * v..(t + 1) * v]);
            }
        }
        if !tr.off {
            // llama.cpp's shapes: the read of every step (zero before the last), on the square size
            let at = |t: usize, hd: usize| ((t * STEPS + STEPS - 1) * h + hd) * d;
            let mut full = vec![0f32; n_tok * STEPS * h * d];
            (0..n_tok * h).for_each(|i| full[at(i / h, i % h)..][..v].copy_from_slice(&out[i * v..(i + 1) * v]));
            tr.put("attn_output", il, &mut full);
            (0..n_tok * h).for_each(|i| out[i * v..(i + 1) * v].copy_from_slice(&full[at(i / h, i % h)..][..v]));
            let packed = |hd: usize, j: usize, c: usize| hd * v * d + (j / PACK * d + c) * PACK + j % PACK;
            let mut state = vec![0f32; h * d * d];
            for (hd, j, c) in (0..h * v * d).map(|i| (i / (v * d), i / d % v, i % d)) {
                state[(hd * d + j) * d + c] = st.mem[packed(hd, j, c)];
            }
            tr.put("new_state", il, &mut state);
            for (hd, j, c) in (0..h * v * d).map(|i| (i / (v * d), i / d % v, i % d)) {
                st.mem[packed(hd, j, c)] = state[(hd * d + j) * d + c];
            }
        }

        // The output gate, the per-head normalization and its gains, then the output projection.
        let gate_out = self.mat(&name("attn_gate.weight"))?.mul(x);
        out.iter_mut().zip(&gate_out).for_each(|(o, &g)| *o *= silu(g));
        rms_norm(&mut out, v, self.eps);
        let gain = self.vec(&name("ssm_norm.weight"))?;
        each(&mut out, |i, o| o * gain[i % (h * v)]);
        Ok(self.mat(&name("attn_output.weight"))?.mul(&out))
    }

    /// The indexer (`build_indexer_mask`): for each new token, the tokens it may look at. As
    /// long as the text holds `top_k` tokens or fewer, all of them (`None`). Beyond that, each
    /// token scores every token before it and keeps the `top_k` best.
    fn indexer(&self, x: &[f32], il: usize, st: &mut LayerMem, tr: &mut Trace) -> io::Result<Vec<Option<Vec<u32>>>> {
        let (dim, nh, n) = (self.idx_dim, self.idx_heads, self.n_embd);
        let name = |what: &str| format!("blk.{il}.indexer.{what}");
        let n_tok = x.len() / n;
        let n_past = st.idx.len() / dim;

        // The key of each new token joins those of the tokens already read (kept in 16 bits).
        let mut key = self.mat(&name("attn_k.weight"))?.mul(x);
        layer_norm(&mut key, dim, self.eps_norm);
        tr.put("norm", il, &mut key);
        let (gain, bias) = (self.vec(&name("k_norm.weight"))?, self.vec(&name("k_norm.bias"))?);
        key.iter_mut().enumerate().for_each(|(i, k)| *k *= gain[i % dim]);
        tr.put("norm_w", il, &mut key);
        st.idx.extend(key.iter().enumerate().map(|(i, &k)| round_f16(k + bias[i % dim])));

        let mut chosen = vec![None; n_tok];
        if n_past + n_tok <= self.top_k {
            return Ok(chosen);
        }
        // Only the tokens that see more than `top_k` tokens have to choose.
        let first = self.top_k.saturating_sub(n_past).min(n_tok);
        let late = &x[first * n..];
        let mut qn = late.to_vec();
        layer_norm(&mut qn, n, self.eps_norm);
        let (gain, bias) = (self.vec(&name("q_norm.weight"))?, self.vec(&name("q_norm.bias"))?);
        qn.iter_mut().enumerate().for_each(|(i, q)| *q = *q * gain[i % n] + bias[i % n]);
        let q = self.mat(&name("attn_q_b.weight"))?.mul(&qn);
        let mut weight = self.mat(&name("proj.weight"))?.mul(late);
        let scale = 1.0 / ((dim * nh) as f32).sqrt();
        weight.iter_mut().for_each(|w| *w *= scale);
        let keys = &st.idx;
        let picked = par_map(n_tok - first, |i| {
            let seen = n_past + first + i + 1;
            let mut score = vec![0f32; seen];
            let mut qk = Vec::with_capacity(seen);
            for hd in 0..nh {
                qk.clear();
                dots(&q[(i * nh + hd) * dim..][..dim], keys[..seen * dim].chunks_exact(dim), &mut qk);
                score.iter_mut().zip(&qk).for_each(|(s, &v)| *s += v.max(0.0) * weight[i * nh + hd]);
            }
            let mut order: Vec<u32> = (0..seen as u32).collect();
            if seen > self.top_k {
                order.select_nth_unstable_by(self.top_k - 1, |&a, &b| score[b as usize].total_cmp(&score[a as usize]).then(a.cmp(&b)));
                order.truncate(self.top_k);
                order.sort_unstable();
            }
            order
        });
        if !tr.off {
            let all = |t: usize| (0..(n_past + t + 1) as u32).collect::<Vec<u32>>();
            tr.picks.push((il, (0..n_tok).map(|t| if t < first { all(t) } else { picked[t - first].clone() }).collect()));
        }
        picked.into_iter().enumerate().for_each(|(i, list)| chosen[first + i] = Some(list));
        Ok(chosen)
    }

    /// The attention (`build_mqa`): every query head of a token weighs the keys of the tokens
    /// it may look at (one key and one value per token, shared by all heads) and returns the
    /// weighted mean of their values.
    fn attention(&self, x: &[f32], il: usize, st: &mut LayerMem, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let (hd, nh) = (self.head_dim, self.heads);
        let name = |what: &str| format!("blk.{il}.{what}.weight");
        let n_tok = x.len() / self.n_embd;
        let n_past = st.k.len() / hd;
        let q = self.mat(&name("attn_q"))?.mul(x);
        let k = self.mat(&name("attn_k"))?.mul(x);
        let v = self.mat(&name("attn_v"))?.mul(x);
        let chosen = self.indexer(x, il, st, tr)?;
        // llama.cpp's cache keeps keys and values in 16 bits
        st.k.extend(k.iter().map(|&x| round_f16(x)));
        st.v.extend(v.iter().map(|&x| round_f16(x)));
        let (k, v) = (&st.k, &st.v);
        let everyone: Vec<u32> = (0..(n_past + n_tok) as u32).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = par(n_tok * nh, |i| {
            let t = i / nh;
            let cells = chosen[t].as_deref().unwrap_or(&everyone[..n_past + t + 1]);
            let mut s = Vec::with_capacity(cells.len());
            dots(&q[i * hd..(i + 1) * hd], cells.iter().map(|&c| &k[c as usize * hd..][..hd]), &mut s);
            s.iter_mut().for_each(|x| *x *= scale);
            let max = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            let w: Vec<f32> = s.iter().map(|&x| (x - max).exp()).collect();
            let inv = 1.0 / w.iter().sum::<f32>();
            let mut o = vec![0f32; hd];
            for (&c, &wt) in cells.iter().zip(&w) {
                o.iter_mut().zip(&v[c as usize * hd..][..hd]).for_each(|(o, &x)| *o += x * wt);
            }
            o.iter_mut().for_each(|o| *o *= inv);
            o
        });
        tr.put("kqv_out", il, &mut out);
        Ok(self.mat(&name("attn_output"))?.mul(&out))
    }

    /// A dense feed-forward part (`build_ffn`, squared ReLU): `up`, activation, `down`.
    fn dense(&self, x: &[f32], up: &str, down: &str, il: usize, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let mut a = self.mat(&format!("blk.{il}.{up}.weight"))?.mul(x);
        tr.put("ffn_up", il, &mut a);
        each(&mut a, |_, v| bounded_relu(v));
        tr.put("ffn_relu", il, &mut a);
        each(&mut a, |_, v| v * v);
        tr.put("ffn_sqr(relu)", il, &mut a);
        Ok(self.mat(&format!("blk.{il}.{down}.weight"))?.mul(&a))
    }

    /// The router of the experts (`build_moe`, first half): it scores the layer's 512 experts
    /// from `routed` and keeps 10 per token, from most to least probable. `routed` is read from
    /// the streams before the mixer writes to them: the experts of a layer are therefore known
    /// before its mixer runs, and can be fetched from the SSD in the meantime.
    fn route(&self, routed: &[f32], il: usize, tr: &mut Trace) -> io::Result<Routing> {
        let (used, n_exp) = (self.n_used, self.n_expert);
        let name = |what: &str| format!("blk.{il}.{what}");
        let n_tok = routed.len() / self.n_embd;
        let logits = self.mat(&name("ffn_gate_inp.weight"))?.mul(routed);
        let latent = self.mat(&name("ffn_latent_down.weight"))?.mul(routed);
        let mut probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        tr.put("ffn_moe_probs", il, &mut probs);
        let mut rank = if self.bias_on_logits { logits } else { probs.clone() };
        if let Ok(bias) = self.vec(&name("exp_probs_b.bias")) {
            rank.iter_mut().enumerate().for_each(|(i, r)| *r += bias[i % n_exp]);
            tr.put("ffn_moe_probs_biased", il, &mut rank);
        }
        let best = par_map(n_tok, |t| {
            let r = &rank[t * n_exp..(t + 1) * n_exp];
            best((0..n_exp).collect(), used, |e| r[e])
        });
        let picks: Vec<usize> = best.into_iter().flatten().collect();
        let mut weights: Vec<f32> = picks.iter().enumerate().map(|(i, &e)| probs[i / used * n_exp + e]).collect();
        tr.put("ffn_moe_weights", il, &mut weights);
        if self.w_norm {
            let mut sums: Vec<f32> = weights.chunks_exact(used).map(|w| w.iter().map(|&v| v as f64).sum::<f64>() as f32).collect();
            tr.put("ffn_moe_weights_sum", il, &mut sums);
            sums.iter_mut().for_each(|s| *s = s.max(6.103515625e-5));
            tr.put("ffn_moe_weights_sum_clamped", il, &mut sums);
            weights.chunks_exact_mut(used).zip(&sums).for_each(|(w, &s)| w.iter_mut().for_each(|v| *v /= s));
            tr.put("ffn_moe_weights_norm", il, &mut weights);
        }
        weights.iter_mut().for_each(|w| *w *= self.w_scale);
        tr.put("ffn_moe_weights_scaled", il, &mut weights);
        tr.experts.push((il, picks.iter().map(|&e| e as u32).collect()));
        Ok(Routing { picks, weights, latent })
    }

    /// The experts (`build_moe`, second half), all present in `cache`. Each selected expert
    /// works on the "latent", a narrow projection of what the router read: latent → wide,
    /// activation, wide → latent, times its weight. The results of a token are added in the
    /// router's order, brought back to full width, and added to `shared`, the output of the
    /// shared expert. Output: [n_embd × tokens].
    fn experts(&self, r: &Routing, cache: &Cache, shared: &[f32], il: usize, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let (used, n_exp) = (self.n_used, self.n_expert);
        let n_tok = r.picks.len() / used;
        let lat = r.latent.len() / n_tok;
        let part = |i: usize, which: usize| cache.get((il * n_exp + r.picks[i]) as u32).expect("expert announced").part(which);
        let mut sum = vec![0f32; n_tok * lat];
        let batch = if tr.off { MOE_BATCH } else { n_tok };
        for from in (0..n_tok).step_by(batch) {
            let to = (from + batch).min(n_tok);
            if to - from > 1 {
                let mut distinct = r.picks[from * used..to * used].to_vec();
                distinct.sort_unstable();
                distinct.dedup();
                PICKS[0].fetch_add(((to - from) * used) as u64, std::sync::atomic::Ordering::Relaxed);
                PICKS[1].fetch_add(distinct.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let acts = par_map(to - from, |t| Q80::of(&r.latent[(from + t) * lat..][..lat]));
            let mut wide = timed(|| "experts: input (1 MXFP4 product per choice)".into(), || {
                par((to - from) * used, |i| {
                    let up = part(from * used + i, 1);
                    up.mul_q80(&acts[i / used], 0, up.rows())
                })
            });
            tr.put("ffn_moe_up", il, &mut wide);
            each(&mut wide, |_, v| bounded_relu(v).powi(2));
            tr.put("ffn_moe_relu_sqr", il, &mut wide);
            let ff = wide.len() / ((to - from) * used);
            let mut back = timed(|| "experts: output (1 MXFP4 product per choice)".into(), || {
                par((to - from) * used, |i| {
                    let down = part(from * used + i, 2);
                    down.mul_q80(&Q80::of(&wide[i * ff..(i + 1) * ff]), 0, down.rows())
                })
            });
            tr.put("ffn_moe_down", il, &mut back);
            back.chunks_exact_mut(lat).zip(&r.weights[from * used..]).for_each(|(o, &w)| o.iter_mut().for_each(|v| *v *= w));
            tr.put("ffn_moe_weighted", il, &mut back);
            for (t, tok) in back.chunks_exact(lat * used).enumerate() {
                let s = &mut sum[(from + t) * lat..][..lat];
                s.copy_from_slice(&tok[..lat]);
                tok[lat..].chunks_exact(lat).for_each(|e| s.iter_mut().zip(e).for_each(|(s, &v)| *s += v));
            }
        }
        tr.put("ffn_moe_out", il, &mut sum);
        rms_norm(&mut sum, lat, self.eps);
        tr.put("norm", il, &mut sum);
        let gain = self.vec(&format!("blk.{il}.ffn_routed_norm.weight"))?;
        sum.iter_mut().enumerate().for_each(|(i, s)| *s *= gain[i % lat]);
        let mut out = self.mat(&format!("blk.{il}.ffn_latent_up.weight"))?.mul(&sum);
        out.iter_mut().zip(shared).for_each(|(o, &s)| *o = s + *o);
        Ok(out)
    }

    /// A whole layer, on the streams [streams × n_embd × tokens].
    pub fn layer(&self, streams: &mut [f32], il: usize, st: &mut LayerMem, tr: &mut Trace) -> io::Result<()> {
        let kind = self.kinds[il];
        let name = |what: &str| format!("blk.{il}.{what}.weight");
        let label = || format!("norm-{il}");
        let begun = Instant::now();
        let mut cur = self.read(streams, &name("hc_attn_read"), &name("attn_norm"), label(), tr)?;
        // what the router reads is taken from the streams before the mixer writes to them
        let routed = if kind.moe { Some(self.read(streams, &name("hc_moe_read"), &name("ffn_pre_exp_norm"), label(), tr)?) } else { None };
        tr.put("attn_norm", il, &mut cur);
        // The first half: mixer or attention, written back into the streams. Returns its duration.
        let mut first_half = |streams: &mut [f32], tr: &mut Trace| -> io::Result<f64> {
            let start = Instant::now();
            let out = if kind.mixer {
                timed(|| "block: mixer".into(), || self.mixer(&cur, il, st, tr))?
            } else {
                timed(|| "block: attention".into(), || self.attention(&cur, il, st, tr))?
            };
            self.write(streams, &name("hc_attn_mix"), &name("hc_attn_write"), &out)?;
            Ok(start.elapsed().as_secs_f64())
        };
        let Some(routed) = routed else {
            let mixing = first_half(streams, tr)?;
            if kind.ffn {
                let cur = self.read(streams, &name("hc_ffn_read"), &name("ffn_norm"), label(), tr)?;
                let out = timed(|| "block: dense feed-forward".into(), || self.dense(&cur, "ffn_up", "ffn_down", il, tr))?;
                self.write(streams, &name("hc_ffn_mix"), &name("hc_ffn_write"), &out)?;
            }
            let mut clock = self.clock.lock().unwrap();
            clock[0] += mixing;
            clock[1] += begun.elapsed().as_secs_f64() - mixing;
            tr.put("l_out", il, streams);
            return Ok(());
        };

        // The router runs first: the experts it asks for and that the cache does not hold are read
        // from the SSD while the mixer and the shared expert are computed.
        let routing = timed(|| "experts: router".into(), || self.route(&routed, il, tr))?;
        let key = |e: usize| (il * self.n_expert + e) as u32;
        let mut wanted: Vec<u32> = routing.picks.iter().map(|&e| key(e)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let mut cache = self.cache.lock().unwrap();
        let (mut misses, _) = cache.claim(&wanted, key(0)..key(self.n_expert))?;
        let mut pieces = Vec::new();
        let planned = misses.iter_mut().try_for_each(|m| self.store.expert(il, m.key as usize - il * self.n_expert, &mut m.expert, &mut pieces));
        let failed = Mutex::new(planned.err());
        let disk_s = Mutex::new(0f64);
        let fetch = |i: usize| {
            let start = Instant::now();
            let done = self.store.fetch(&pieces[i]);
            *disk_s.lock().unwrap() += start.elapsed().as_secs_f64();
            if let Err(e) = done {
                failed.lock().unwrap().get_or_insert(e);
            }
        };
        let to_read = if failed.lock().unwrap().is_some() { 0 } else { pieces.len() };
        let mut waiting = Instant::now();
        let meanwhile = crate::threads::aside(to_read, &fetch, |_| -> io::Result<(f64, Vec<f32>)> {
            let mixing = first_half(streams, tr)?;
            let cur = self.read(streams, &name("hc_ffn_read"), &name("ffn_norm"), label(), tr)?;
            let shared = timed(|| "experts: shared expert".into(), || self.dense(&cur, "ffn_up_shexp", "ffn_down_shexp", il, tr))?;
            waiting = Instant::now();
            Ok((mixing, shared))
        });
        let waited = waiting.elapsed().as_secs_f64();
        drop(pieces);
        let failed = failed.into_inner().unwrap();
        if !misses.is_empty() {
            cache.stats.wait_s += waited;
            cache.stats.disk_s += disk_s.into_inner().unwrap();
        }
        for miss in misses {
            cache.store(miss, failed.is_none());
        }
        if let Some(e) = failed {
            return Err(e);
        }
        let (mixing, shared) = meanwhile?;
        let out = timed(|| "experts: the 10 chosen".into(), || self.experts(&routing, &cache, &shared, il, tr))?;
        drop(cache);
        self.write(streams, &name("hc_ffn_mix"), &name("hc_ffn_write"), &out)?;
        {
            let mut clock = self.clock.lock().unwrap();
            clock[0] += mixing;
            clock[1] += begun.elapsed().as_secs_f64() - mixing;
        }
        tr.put("l_out", il, streams);
        Ok(())
    }

    /// "result_norm": what the output reads from the streams after the last layer. [n_embd × tokens]
    pub fn head(&self, streams: &[f32], tr: &mut Trace) -> io::Result<Vec<f32>> {
        let mut h = self.read(streams, "hc_head_read.weight", "output_norm.weight", "norm".into(), tr)?;
        tr.put_as("result_norm".into(), &mut h);
        Ok(h)
    }

    /// Reads `tokens` after the text already in `mem`; returns their "result_norm".
    pub fn read_more(&self, mem: &mut Memory, tokens: &[u32], progress: impl Fn(usize)) -> io::Result<Vec<f32>> {
        mem.layers.resize_with(self.n_layer, LayerMem::default);
        let mut tr = Trace::quiet();
        let mut streams = self.start(tokens)?;
        for il in 0..self.n_layer {
            progress(il);
            self.layer(&mut streams, il, &mut mem.layers[il], &mut tr)?;
        }
        let h = self.head(&streams, &mut tr)?;
        mem.tokens.extend_from_slice(tokens);
        mem.last = h[h.len() - self.n_embd..].to_vec();
        Ok(h)
    }

    /// The whole model over a text read from the start, in chunks of `step` tokens (0: all
    /// at once). Returns, per position, the preferred token, its lead over the second, and — if the
    /// position has a next token — the logarithm of the probability given to that next token.
    pub fn run(&self, tokens: &[u32], step: usize, progress: impl Fn(usize, usize)) -> io::Result<Vec<(u32, f32, f32)>> {
        let mut mem = Memory::default();
        let mut h = Vec::with_capacity(tokens.len() * self.n_embd);
        for chunk in tokens.chunks(if step == 0 { tokens.len().max(1) } else { step }) {
            let done = mem.tokens.len() + chunk.len();
            h.extend(self.read_more(&mut mem, chunk, |il| progress(done, il))?);
        }
        self.output(&h, tokens)
    }

    /// The scores of all vocabulary tokens for one position, from its "result_norm".
    pub fn logits(&self, h: &[f32]) -> io::Result<Vec<f32>> {
        let out = self.mat("output.weight")?;
        Ok(self.clocked(2, || out.mul(h)))
    }

    /// The output: from "result_norm" [n_embd × tokens], per position, the preferred token,
    /// its lead over the second and the logarithm of the probability of the true next token.
    pub fn output(&self, h: &[f32], tokens: &[u32]) -> io::Result<Vec<(u32, f32, f32)>> {
        let out = self.mat("output.weight")?;
        let n = self.n_embd;
        // in chunks of 64 positions: the scores of the whole vocabulary weigh 1 MB per position
        let mut stats = Vec::with_capacity(tokens.len() * 3);
        self.clocked(2, || {
            for (c, chunk) in h.chunks(64 * n).enumerate() {
                stats.extend(output_stats(&out.mul(chunk), out.rows(), tokens, c * 64));
            }
        });
        Ok(stats.chunks_exact(3).map(|s| (s[0] as u32, s[1], s[2])).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After the normalization, each group has a zero mean and a variance of one.
    #[test]
    fn the_layer_norm_centres_and_scales() {
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0, -5.0, 0.0, 5.0, 10.0];
        layer_norm(&mut x, 4, 0.0);
        for g in x.chunks_exact(4) {
            let mean = g.iter().sum::<f32>() / 4.0;
            let var = g.iter().map(|a| a * a).sum::<f32>() / 4.0;
            assert!(mean.abs() < 1e-6 && (var - 1.0).abs() < 1e-5, "mean {mean}, variance {var}");
        }
        // the first group has a mean of 2.5 and a variance of 1.25
        assert!((x[0] + 1.5 / 1.25f32.sqrt()).abs() < 1e-6);
    }

    /// The feed-forward activation: nothing below zero, the value itself near zero, never above the bound.
    #[test]
    fn the_bounded_relu_is_cut_and_bounded() {
        assert_eq!((bounded_relu(-3.0), bounded_relu(0.0)), (0.0, 0.0));
        assert!((bounded_relu(CLAMP * 1e-3) - CLAMP * 1e-3).abs() < CLAMP * 1e-8);
        assert!((bounded_relu(1.0) - (1.0 / CLAMP).tanh() * CLAMP).abs() < 1e-6);
        assert!(bounded_relu(1e9) <= CLAMP && bounded_relu(1e9) > CLAMP * 0.999);
    }
}
