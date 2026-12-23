//! The Ming model computation (inclusionAI, "BailingMoeV3"), written from its authors' public
//! Python code (`modeling_bailing_moe_v3.py`) and read from a file made by `qk convert`.
//!
//! One residual stream. A layer normalizes it, passes it through a mixer with a memory (delta
//! rule, most layers) or through an attention over the tokens already read (one layer in
//! `layer_group_size`, with keys and values squeezed through a narrow projection), and adds the
//! result. It then does the same with a feed-forward part: dense in the first layers, experts
//! everywhere else (a router keeps 8 of them per token, a shared expert always runs).

use crate::cache::{Cache, Stats};
use crate::calc::{best, dots, each, each_chunk, par, par_map, rms_norm, sigmoid, silu, timed, Mat, Q8K};
use crate::gguf::Val;
use crate::kernels::{self, Packed, PACK};
use crate::model::output_stats;
use crate::weights::{Expert, WeightStore};
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// True if the file is a Ming model.
pub fn is(store: &WeightStore) -> bool {
    store.g.meta.get("general.architecture").and_then(Val::as_str) == Some("ming")
}

/// The small number under the square root of the normalizations inside the attention (the
/// Python default, which the model's settings do not change).
const EPS_INNER: f32 = 1e-6;

pub struct Ming {
    pub store: WeightStore,
    pub n_layer: usize,
    pub n_embd: usize,
    eps: f32,
    /// Heads and their size, for the mixers and for the attention's values.
    heads: usize,
    head_dim: usize,
    /// One layer in `group` is an attention; the first `first_dense` layers have no experts.
    group: usize,
    first_dense: usize,
    /// Experts per layer, experts kept per token, groups of experts, groups kept, scale of the weights.
    n_expert: usize,
    n_used: usize,
    n_group: usize,
    top_group: usize,
    w_scale: f32,
    /// Attention: width of the squeezed queries (0: not squeezed) and of the squeezed keys and
    /// values; per head, the part of a key that ignores the position, the part that is rotated
    /// by it, and the value.
    q_rank: usize,
    kv_rank: usize,
    nope: usize,
    rope: usize,
    v_dim: usize,
    theta: f32,
    /// Whether the attention rotates its keys by the position, as the formula of the official
    /// code says: on by default. The official program, loaded as its own example loads it, was
    /// seen leaving the rotation frequencies uninitialized (zeros in practice), so it does not
    /// rotate: `QK_MING_ROTATE=0` reproduces that, to compare with it. Measured on 3,740 tokens:
    /// perplexity 5.68 with the rotation, 6.30 without.
    rotate: bool,
    /// Mixers: width of the convolution, and how far a memory may fade per token (a logarithm).
    width: usize,
    lower: f32,
    /// Per layer, the bound on the activations of the experts and of the shared expert (0: none).
    limits: [Vec<f32>; 2],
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
    /// Mixer: the convolution inputs of the last tokens, and the memory of each head
    /// (`head_dim` rows of `head_dim` columns, in packs of 16 rows).
    conv: Vec<f32>,
    mem: Vec<f32>,
    /// Attention, for every token read: per head the part of its key that ignores the position,
    /// the rotated part (shared by the heads), and per head its value.
    k: Vec<f32>,
    rot: Vec<f32>,
    v: Vec<f32>,
}

/// What the engine keeps of the text already read, to read what follows without recomputing everything.
#[derive(Default, Clone)]
pub struct Memory {
    pub tokens: Vec<u32>,
    /// The normalized state of the last token read: the next token is produced from it.
    pub last: Vec<f32>,
    layers: Vec<LayerMem>,
}

/// How far two lists of values are apart: the size of their difference over the size of the second.
fn gap(ours: &[f32], theirs: &[f32]) -> f64 {
    let (mut diff, mut size) = (0f64, 0f64);
    for (&a, &b) in ours.iter().zip(theirs) {
        diff += (a as f64 - b as f64).powi(2);
        size += (b as f64).powi(2);
    }
    if ours.len() != theirs.len() { f64::NAN } else { (diff / size.max(1e-30)).sqrt() }
}

impl Ming {
    fn mat(&self, name: &str) -> io::Result<Arc<Mat>> {
        if let Some(m) = self.mats.lock().unwrap().get(name) {
            return Ok(m.clone());
        }
        let m = Arc::new(self.store.mat(name)?.exact());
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
    pub fn open(store: WeightStore, cache_gb: f64) -> io::Result<Ming> {
        let g = &store.g;
        let num = |k: &str| g.u64(&format!("ming.{k}")).map(|v| v as usize);
        let float = |k: &str| g.meta.get(&format!("ming.{k}")).and_then(Val::as_f64).map(|v| v as f32).ok_or_else(|| bad(format!("missing metadata: {k}")));
        let list = |k: &str| -> Vec<f32> { g.arr(&format!("ming.{k}")).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default() };
        let (n_embd, heads, head_dim) = (num("embedding_length")?, num("head_count")?, num("head_dim")?);
        let (n_expert, n_group) = (num("expert_count")?, num("expert_group_count")?);
        let (nope, rope, v_dim) = (num("qk_nope_head_dim")?, num("qk_rope_head_dim")?, num("v_head_dim")?);
        if head_dim % PACK != 0 || n_group == 0 || n_expert % n_group != 0 || rope % 2 != 0 || n_embd % 256 != 0 {
            return Err(bad("Ming settings this engine is not written for"));
        }
        let bytes = store.expert_bytes()?;
        let places = ((cache_gb * 1e9) as usize / Expert::footprint(bytes)).max(n_expert);
        Ok(Ming {
            n_layer: num("block_count")?,
            n_embd,
            eps: float("rms_eps")?,
            heads,
            head_dim,
            group: num("layer_group_size")?.max(1),
            first_dense: num("first_k_dense")?,
            n_expert,
            n_used: num("expert_used_count")?,
            n_group,
            top_group: num("expert_group_used")?,
            w_scale: float("expert_weights_scale")?,
            q_rank: num("q_lora_rank")?,
            kv_rank: num("kv_lora_rank")?,
            nope,
            rope,
            v_dim,
            theta: float("rope_theta")?,
            rotate: std::env::var_os("QK_MING_ROTATE").is_none_or(|v| v != "0"),
            width: num("conv_kernel")?,
            lower: float("kda_lower_bound")?,
            limits: [list("expert_limits"), list("shared_expert_limits")],
            mats: Mutex::default(),
            vecs: Mutex::default(),
            cache: Mutex::new(Cache::new(places, bytes)),
            clock: Mutex::default(),
            store,
        })
    }

    /// Seconds spent since the start in: mixers and attention; the feed-forward parts (SSD
    /// reads included); the output (one score per vocabulary token).
    #[allow(dead_code)] // for the chat path, wired with the listening gate
    pub fn spent(&self) -> [f64; 3] {
        *self.clock.lock().unwrap()
    }

    /// Number of slots in the expert cache, and what has passed through it since the start.
    pub fn cache_stats(&self) -> (usize, Stats) {
        let c = self.cache.lock().unwrap();
        (c.cap(), c.stats)
    }

    /// True if layer `il` is an attention over the tokens read; otherwise it is a mixer.
    fn is_attention(&self, il: usize) -> bool {
        (il + 1) % self.group == 0 || il >= self.n_layer / self.group * self.group
    }

    /// The starting state: the embedding-table row of each token. [n_embd × tokens]
    pub fn start(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let rows: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        self.store.rows("model.word_embeddings.weight", &rows)
    }

    /// `x` normalized over groups of `n` values, then scaled by the gains `gain`.
    fn norm(&self, x: &[f32], gain: &str, n: usize, eps: f32) -> io::Result<Vec<f32>> {
        let g = self.vec(gain)?;
        let mut out = x.to_vec();
        each_chunk(&mut out, n, |_, tok| {
            rms_norm(tok, n, eps);
            tok.iter_mut().zip(g.iter()).for_each(|(a, g)| *a *= g);
        });
        Ok(out)
    }

    /// The mixer ("Kimi delta attention"). Each head keeps a memory: a matrix whose row j
    /// predicts value j from a key. For each token, every column of the memory fades by its own
    /// factor, the memory is corrected once (delta rule) with the token's key and value, and is
    /// then read with its query.
    fn mixer(&self, x: &[f32], il: usize, st: &mut LayerMem) -> io::Result<Vec<f32>> {
        let (h, d, width) = (self.heads, self.head_dim, self.width);
        let name = |what: &str| format!("model.layers.{il}.attention.{what}");
        let n_tok = x.len() / self.n_embd;
        let (hd, ch) = (h * d, 3 * h * d);

        // Queries, keys and values of all heads, end to end for each token.
        let (q, k, v) = (self.mat(&name("q_proj.weight"))?.mul(x), self.mat(&name("k_proj.weight"))?.mul(x), self.mat(&name("v_proj.weight"))?.mul(x));
        // Causal convolution: each channel mixes the current token and the `width − 1` previous ones.
        let mut kernel = Vec::with_capacity(ch * width);
        for what in ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"] {
            kernel.extend_from_slice(&self.vec(&name(what))?);
        }
        if kernel.len() != ch * width {
            return Err(bad(format!("layer {il}: convolution of {} weights for {ch} channels", kernel.len())));
        }
        // `past`: the inputs of the tokens already read (`width − 1` at most), then those of the new ones.
        let hist = st.conv.len() / ch;
        let mut past = std::mem::take(&mut st.conv);
        for t in 0..n_tok {
            past.extend_from_slice(&q[t * hd..(t + 1) * hd]);
            past.extend_from_slice(&k[t * hd..(t + 1) * hd]);
            past.extend_from_slice(&v[t * hd..(t + 1) * hd]);
        }
        drop((q, k, v));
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
            // queries and keys are brought to unit length, head by head
            for g in out[..2 * hd].chunks_exact_mut(d) {
                let scale = 1.0 / (g.iter().map(|&a| (a * a) as f64).sum::<f64>() as f32 + 1e-6).sqrt();
                g.iter_mut().for_each(|a| *a *= scale);
            }
        });
        st.conv = past[past.len().saturating_sub((width - 1) * ch)..].to_vec();
        drop(past);

        // Per head: beta scales the correction. Per head and per column: the fading, a factor
        // between exp(lower) and 1.
        let mut beta = self.mat(&name("b_proj.weight"))?.mul(x);
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        let (a_log, dt) = (self.vec(&name("A_log"))?, self.vec(&name("dt_bias"))?);
        let mut fade = self.mat(&name("f_proj.weight"))?.mul(x);
        let lower = self.lower;
        each(&mut fade, |i, g| (lower * sigmoid(a_log[i % hd / d].exp() * (g + dt[i % hd]))).exp());

        let scale = 1.0 / (d as f32).sqrt();
        if st.mem.is_empty() {
            st.mem = vec![0f32; h * d * d];
        }
        let heads: Vec<Mutex<&mut [f32]>> = st.mem.chunks_exact_mut(d * d).map(Mutex::new).collect();
        let per_head = par(h, |head| {
            let mut mem = heads[head].lock().unwrap();
            let mut o = vec![0f32; n_tok * d];
            let (mut key, mut err) = (vec![0f64; d], vec![0f32; d]);
            for t in 0..n_tok {
                let tok = &mixed[t * ch..(t + 1) * ch];
                // column c of the memory fades by its own factor
                let f = &fade[t * hd + head * d..][..d];
                for pack in mem.chunks_exact_mut(d * PACK) {
                    pack.chunks_exact_mut(PACK).zip(f).for_each(|(col, &f)| col.iter_mut().for_each(|m| *m *= f));
                }
                let key32 = &tok[hd + head * d..][..d];
                key.iter_mut().zip(key32).for_each(|(o, &a)| *o = a as f64);
                // the error between the wanted value and the one the memory would return for this key
                kernels::kernel().f32(&mem, &key, &mut err);
                let (want, b) = (&tok[2 * hd + head * d..][..d], beta[t * h + head]);
                err.iter_mut().zip(want).for_each(|(e, &w)| *e = (w - *e) * b);
                kernels::kernel().rank1(&mut mem, key32, &err);
                key.iter_mut().zip(&tok[head * d..][..d]).for_each(|(o, &a)| *o = a as f64);
                let now = &mut o[t * d..(t + 1) * d];
                kernels::kernel().f32(&mem, &key, now);
                now.iter_mut().for_each(|a| *a *= scale);
            }
            o
        });
        drop(heads);
        let mut out = vec![0f32; n_tok * hd];
        for (head, o) in per_head.chunks_exact(n_tok * d).enumerate() {
            for t in 0..n_tok {
                out[t * hd + head * d..][..d].copy_from_slice(&o[t * d..(t + 1) * d]);
            }
        }

        // The per-head normalization, its gains and the output gate, then the output projection.
        let gate = self.mat(&name("g_proj.weight"))?.mul(x);
        let gain = self.vec(&name("o_norm.weight"))?;
        rms_norm(&mut out, d, self.eps);
        each(&mut out, |i, o| o * gain[i % d] * sigmoid(gate[i]));
        Ok(self.mat(&name("o_proj.weight"))?.mul(&out))
    }

    /// The attention ("multi-latent attention"). Keys and values of a token come from one narrow
    /// projection of it. A key has a part that ignores the position, one per head, and a part
    /// rotated by the position, shared by the heads. Every head of a new token weighs the keys of
    /// all tokens read so far and returns the weighted mean of their values, times its gate.
    fn attention(&self, x: &[f32], il: usize, st: &mut LayerMem) -> io::Result<Vec<f32>> {
        let (nh, nope, rope, vd, rank) = (self.heads, self.nope, self.rope, self.v_dim, self.kv_rank);
        let name = |what: &str| format!("model.layers.{il}.attention.{what}");
        let n_tok = x.len() / self.n_embd;
        let n_past = st.rot.len() / rope;
        let qd = nope + rope;

        let mut q = if self.q_rank == 0 {
            self.mat(&name("q_proj.weight"))?.mul(x)
        } else {
            let narrow = self.mat(&name("q_a_proj.weight"))?.mul(x);
            self.mat(&name("q_b_proj.weight"))?.mul(&self.norm(&narrow, &name("q_a_layernorm.weight"), self.q_rank, EPS_INNER)?)
        };
        let squeezed = self.mat(&name("kv_a_proj_with_mqa.weight"))?.mul(x);
        let (mut narrow, mut rot) = (Vec::with_capacity(n_tok * rank), Vec::with_capacity(n_tok * rope));
        for tok in squeezed.chunks_exact(rank + rope) {
            narrow.extend_from_slice(&tok[..rank]);
            rot.extend_from_slice(&tok[rank..]);
        }
        let kv = self.mat(&name("kv_b_proj.weight"))?.mul(&self.norm(&narrow, &name("kv_a_layernorm.weight"), rank, EPS_INNER)?);

        // The rotation: values taken in pairs (2i, 2i + 1), turned by position × theta^(−2i / rope).
        let step: Vec<f32> = (0..rope / 2).map(|i| if self.rotate { 1.0 / self.theta.powf(2.0 * i as f32 / rope as f32) } else { 0.0 }).collect();
        let turn = |v: &mut [f32], pos: usize| {
            for (pair, &f) in v.chunks_exact_mut(2).zip(&step) {
                let (s, c) = (pos as f32 * f).sin_cos();
                (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[1] * c + pair[0] * s);
            }
        };
        for (t, tok) in q.chunks_exact_mut(nh * qd).enumerate() {
            tok.chunks_exact_mut(qd).for_each(|head| turn(&mut head[nope..], n_past + t));
        }
        rot.chunks_exact_mut(rope).enumerate().for_each(|(t, r)| turn(r, n_past + t));
        st.rot.extend_from_slice(&rot);
        for head in kv.chunks_exact(nope + vd) {
            st.k.extend_from_slice(&head[..nope]);
            st.v.extend_from_slice(&head[nope..]);
        }

        let (k, r, v) = (&st.k, &st.rot, &st.v);
        let gate = self.mat(&name("g_proj.weight"))?.mul(x);
        let scale = 1.0 / (qd as f32).sqrt();
        let out = par(n_tok * nh, |i| {
            let (t, head) = (i / nh, i % nh);
            let seen = n_past + t + 1;
            let query = &q[i * qd..(i + 1) * qd];
            let (mut s, mut turned) = (Vec::with_capacity(seen), Vec::with_capacity(seen));
            dots(&query[..nope], (0..seen).map(|c| &k[(c * nh + head) * nope..][..nope]), &mut s);
            dots(&query[nope..], r[..seen * rope].chunks_exact(rope), &mut turned);
            s.iter_mut().zip(&turned).for_each(|(a, &b)| *a = (*a + b) * scale);
            let max = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            let w: Vec<f32> = s.iter().map(|&x| (x - max).exp()).collect();
            let inv = sigmoid(gate[i]) / w.iter().sum::<f32>();
            let mut o = vec![0f32; vd];
            for (c, &wt) in w.iter().enumerate() {
                o.iter_mut().zip(&v[(c * nh + head) * vd..][..vd]).for_each(|(o, &x)| *o += x * wt);
            }
            o.iter_mut().for_each(|o| *o *= inv);
            o
        });
        Ok(self.mat(&name("dense.weight"))?.mul(&out))
    }

    /// A dense feed-forward part: `down(silu(gate(x)) × up(x))`, with the activations bounded
    /// by `limit` if it is not zero.
    fn dense(&self, x: &[f32], prefix: &str, limit: f32) -> io::Result<Vec<f32>> {
        let mut a = self.mat(&format!("{prefix}.gate_proj.weight"))?.mul(x);
        let up = self.mat(&format!("{prefix}.up_proj.weight"))?.mul(x);
        each(&mut a, |i, g| swiglu(g, up[i], limit));
        Ok(self.mat(&format!("{prefix}.down_proj.weight"))?.mul(&a))
    }

    /// The router of the experts: it scores the layer's experts for each token (a sigmoid each),
    /// adds each expert's bias, keeps the best groups of experts (a group is worth the sum of its
    /// two best scores), then the best experts of those groups. Returns, per token, the experts
    /// kept and their weights: their scores without the bias, brought to a sum of `w_scale`.
    fn route(&self, x: &[f32], il: usize) -> io::Result<(Vec<usize>, Vec<f32>)> {
        let (used, n_exp, per) = (self.n_used, self.n_expert, self.n_expert / self.n_group);
        let logits = self.mat(&format!("model.layers.{il}.mlp.gate.weight"))?.mul(x);
        let bias = self.vec(&format!("model.layers.{il}.mlp.gate.expert_bias"))?;
        let n_tok = logits.len() / n_exp;
        let chosen = par_map(n_tok, |t| {
            let score: Vec<f32> = logits[t * n_exp..(t + 1) * n_exp].iter().map(|&v| sigmoid(v)).collect();
            let rank: Vec<f32> = score.iter().zip(bias.iter()).map(|(&s, &b)| s + b).collect();
            let worth: Vec<f32> = rank
                .chunks_exact(per)
                .map(|g| {
                    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                    for &v in g {
                        if v > a {
                            (a, b) = (v, a);
                        } else if v > b {
                            b = v;
                        }
                    }
                    a + if per > 1 { b } else { 0.0 }
                })
                .collect();
            let groups = best((0..self.n_group).collect(), self.top_group, |g| worth[g]);
            let order = best(groups.iter().flat_map(|&g| g * per..(g + 1) * per).collect(), used, |e| rank[e]);
            let sum = order.iter().map(|&e| score[e]).sum::<f32>() + 1e-20;
            let weights: Vec<f32> = order.iter().map(|&e| if used > 1 { score[e] / sum } else { score[e] } * self.w_scale).collect();
            (order, weights)
        });
        let mut picks = Vec::with_capacity(n_tok * used);
        let mut weights = Vec::with_capacity(n_tok * used);
        for (p, w) in chosen {
            picks.extend(p);
            weights.extend(w);
        }
        Ok((picks, weights))
    }

    /// The experts kept by the router, all present in `cache`: each computes
    /// `down(silu(gate(x)) × up(x))`, times its weight; the results of a token are added.
    fn experts(&self, x: &[f32], picks: &[usize], weights: &[f32], cache: &Cache, il: usize) -> Vec<f32> {
        let (used, n) = (self.n_used, self.n_embd);
        let n_tok = x.len() / n;
        let limit = self.limits[0].get(il).copied().unwrap_or(0.0);
        let expert = |i: usize| cache.get((il * self.n_expert + picks[i]) as u32).expect("expert announced");
        let plain = expert(0).part(1).kind == Packed::Bf16;
        // 4-bit experts take activations rounded to 8 bits, as llama.cpp does for these formats
        let acts = if plain { Vec::new() } else { par_map(n_tok, |t| Q8K::of(&x[t * n..(t + 1) * n])) };
        let each_out = par(n_tok * used, |i| {
            let (t, e) = (i / used, expert(i));
            let (gate, up, down) = (e.part(0), e.part(1), e.part(2));
            let tok = &x[t * n..(t + 1) * n];
            let (mut a, b) = if plain { (gate.mul_bf16(tok), up.mul_bf16(tok)) } else { (gate.mul(&acts[t], 0, gate.rows()), up.mul(&acts[t], 0, up.rows())) };
            a.iter_mut().zip(&b).for_each(|(g, &u)| *g = swiglu(*g, u, limit));
            let mut o = if plain { down.mul_bf16(&a) } else { down.mul(&Q8K::of(&a), 0, down.rows()) };
            o.iter_mut().for_each(|v| *v *= weights[i]);
            o
        });
        let mut sum = vec![0f32; n_tok * n];
        for (tok, s) in each_out.chunks_exact(n * used).zip(sum.chunks_exact_mut(n)) {
            tok.chunks_exact(n).for_each(|e| s.iter_mut().zip(e).for_each(|(s, &v)| *s += v));
        }
        sum
    }

    /// The feed-forward part of layer `il`, from the normalized state.
    fn feed(&self, cur: &[f32], il: usize) -> io::Result<Vec<f32>> {
        let prefix = format!("model.layers.{il}.mlp");
        if il < self.first_dense {
            return timed(|| "block: dense feed-forward".into(), || self.dense(cur, &prefix, 0.0));
        }
        let (picks, weights) = timed(|| "experts: router".into(), || self.route(cur, il))?;
        // The experts the cache does not hold are read from the SSD while the shared expert is computed.
        let key = |e: usize| (il * self.n_expert + e) as u32;
        let mut wanted: Vec<u32> = picks.iter().map(|&e| key(e)).collect();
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
        let shared_limit = self.limits[1].get(il).copied().unwrap_or(0.0);
        let shared = crate::threads::aside(to_read, &fetch, |_| {
            let shared = timed(|| "experts: shared expert".into(), || self.dense(cur, &format!("{prefix}.shared_experts"), shared_limit));
            waiting = Instant::now();
            shared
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
        let mut out = timed(|| "experts: the chosen ones".into(), || self.experts(cur, &picks, &weights, &cache, il));
        out.iter_mut().zip(&shared?).for_each(|(o, &s)| *o += s);
        Ok(out)
    }

    /// The first half of layer `il`, from the normalized state: mixer or attention.
    fn mix(&self, cur: &[f32], il: usize, st: &mut LayerMem) -> io::Result<Vec<f32>> {
        if self.is_attention(il) {
            timed(|| "block: attention".into(), || self.attention(cur, il, st))
        } else {
            timed(|| "block: mixer".into(), || self.mixer(cur, il, st))
        }
    }

    /// A whole layer, on the state [n_embd × tokens].
    pub fn layer(&self, x: &mut [f32], il: usize, st: &mut LayerMem) -> io::Result<()> {
        let name = |what: &str| format!("model.layers.{il}.{what}.weight");
        let begun = Instant::now();
        let cur = self.norm(x, &name("input_layernorm"), self.n_embd, self.eps)?;
        let mixed = self.mix(&cur, il, st)?;
        x.iter_mut().zip(&mixed).for_each(|(a, &b)| *a += b);
        let mixing = begun.elapsed().as_secs_f64();
        let cur = self.norm(x, &name("post_attention_layernorm"), self.n_embd, self.eps)?;
        let fed = self.feed(&cur, il)?;
        x.iter_mut().zip(&fed).for_each(|(a, &b)| *a += b);
        let mut clock = self.clock.lock().unwrap();
        clock[0] += mixing;
        clock[1] += begun.elapsed().as_secs_f64() - mixing;
        Ok(())
    }

    /// The weights file, for the parts that are not the text model (the ear).
    pub fn store(&self) -> &WeightStore {
        &self.store
    }

    /// Reads `tokens` after the text already in `mem`; returns their normalized final state.
    pub fn read_more(&self, mem: &mut Memory, tokens: &[u32], progress: impl Fn(usize)) -> io::Result<Vec<f32>> {
        self.read_from(mem, self.start(tokens)?, tokens, progress)
    }

    /// The same from starting states given by the caller [n_embd × tokens]: those of `start`,
    /// where the places of a sound have received what the ear heard.
    pub fn read_from(&self, mem: &mut Memory, mut x: Vec<f32>, tokens: &[u32], progress: impl Fn(usize)) -> io::Result<Vec<f32>> {
        mem.layers.resize_with(self.n_layer, LayerMem::default);
        for il in 0..self.n_layer {
            progress(il);
            self.layer(&mut x, il, &mut mem.layers[il])?;
        }
        let h = self.norm(&x, "model.norm.weight", self.n_embd, self.eps)?;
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

    /// The scores of all vocabulary tokens for one position, from its normalized final state.
    pub fn logits(&self, h: &[f32]) -> io::Result<Vec<f32>> {
        let out = self.mat("lm_head.weight")?;
        let start = Instant::now();
        let scores = out.mul(h);
        self.clock.lock().unwrap()[2] += start.elapsed().as_secs_f64();
        Ok(scores)
    }

    /// The output: from the normalized final state [n_embd × tokens], per position, the preferred
    /// token, its lead over the second and the logarithm of the probability of the true next token.
    pub fn output(&self, h: &[f32], tokens: &[u32]) -> io::Result<Vec<(u32, f32, f32)>> {
        let out = self.mat("lm_head.weight")?;
        let n = self.n_embd;
        let start = Instant::now();
        // in chunks of 64 positions: the scores of the whole vocabulary weigh 0.6 MB per position
        let mut stats = Vec::with_capacity(tokens.len() * 3);
        for (c, chunk) in h.chunks(64 * n).enumerate() {
            stats.extend(output_stats(&out.mul(chunk), out.rows(), tokens, c * 64));
        }
        self.clock.lock().unwrap()[2] += start.elapsed().as_secs_f64();
        Ok(stats.chunks_exact(3).map(|s| (s[0] as u32, s[1], s[2])).collect())
    }

    /// Compares each brick with the official program's dump (`gates/m1_reference.py`): `theirs`
    /// gives a recorded value by name. Each brick is computed from the official program's own
    /// input, so its gap is its own alone; the last column follows our computation from the
    /// start of the text, where the gaps add up.
    pub fn check(&self, tokens: &[u32], theirs: &dyn Fn(&str) -> Option<Vec<f32>>) -> io::Result<()> {
        let need = |name: String| theirs(&name).ok_or_else(|| bad(format!("the dump lacks {name}")));
        let mut ours = self.start(tokens)?;
        let mut input = need("entree-0".into())?;
        println!("input table: gap {:.5}", gap(&ours, &input));
        println!("layer  kind       first half  feed-forward  our whole computation so far");
        for il in 0..self.n_layer {
            let name = |what: &str| format!("model.layers.{il}.{what}.weight");
            let mixed = self.mix(&self.norm(&input, &name("input_layernorm"), self.n_embd, self.eps)?, il, &mut LayerMem::default())?;
            let their_mix = need(format!("attention-{il}"))?;
            let half: Vec<f32> = input.iter().zip(&their_mix).map(|(&a, &b)| a + b).collect();
            let fed = self.feed(&self.norm(&half, &name("post_attention_layernorm"), self.n_embd, self.eps)?, il)?;
            let their_out = need(format!("couche-{il}"))?;
            self.layer(&mut ours, il, &mut LayerMem::default())?;
            println!(
                "{il:5}  {:9}  {:10.5}  {:12.5}  {:.5}",
                if self.is_attention(il) { "attention" } else { "mixer" },
                gap(&mixed, &their_mix),
                gap(&fed, &need(format!("experts-{il}"))?),
                gap(&ours, &their_out)
            );
            input = their_out;
        }
        let h = self.norm(&ours, "model.norm.weight", self.n_embd, self.eps)?;
        println!("final state: gap {:.5}", gap(&h, &need("norme-0".into())?));
        Ok(())
    }
}

/// The experts' activation: `silu(gate) × up`, both bounded by `limit` if it is not zero.
fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    if limit > 0.0 { silu(gate).min(limit) * up.clamp(-limit, limit) } else { silu(gate) * up }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The experts' activation: `silu(gate) × up`, each bounded when a bound is given.
    #[test]
    fn the_experts_activation_is_bounded() {
        assert_eq!(swiglu(1.5, -2.0, 0.0), silu(1.5) * -2.0);
        assert_eq!(swiglu(1.5, -2.0, 7.0), silu(1.5) * -2.0);
        assert_eq!(swiglu(10.0, -5.0, 2.0), -4.0);
        assert_eq!(swiglu(-10.0, 5.0, 2.0), silu(-10.0) * 2.0);
    }
}
