//! The Qwen4-35B-A3B model computation, step by step, in llama.cpp's order
//! (`qwen4exp.cpp`). Each function is named after the llama.cpp tensor its
//! output is compared against.

use crate::ahead::{Ahead, Job};
use crate::cache::{Cache, Stats};
use crate::calc::{best, dots, dots8, each, each_chunk, l2_norm, lap, par, par_map, rms_norm, round_f16, sigmoid, silu, softplus, timed, Mat, Q8K};
use crate::gguf::Val;
use crate::kernels::{self, PACK};
use crate::weights::{Expert, WeightStore};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Settings of the Engram table ("PLE" in llama.cpp): rows selected by a hash of
/// the current token and the preceding tokens.
pub struct Engram {
    /// Length of the longest hashed token group (3: the token and its two predecessors).
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub eos: i64,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_sizes: Vec<u64>,
    /// Layers where the table is injected into the residual (layer 1 only for this model).
    pub layers: Vec<usize>,
}

/// Settings of the sparse attention (one layer in four) and of its indexer.
pub struct Attn {
    /// Query heads, key/value heads (shared), head size.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Indexer: number of heads, head size, maximum number of tokens kept.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    /// Per layer: size of the token blocks that the indexer summarizes with a single key.
    pub ratios: Vec<usize>,
    /// Per layer: true for linear attention, false for sparse attention.
    pub recurrent: Vec<bool>,
    /// Position encoding: number of rotated values per head, frequency base.
    pub rope_dims: usize,
    pub rope_base: f32,
}

/// Intermediate values kept to compare them with llama.cpp's, under the same
/// name as in its graph ("name-layer").
#[derive(Default)]
pub struct Trace {
    pub vals: Vec<(String, Vec<f32>)>,
    /// "Forced" mode: llama.cpp's values, by name and size, in capture order. Each
    /// computed value is recorded and then replaced by llama.cpp's: the next operation
    /// therefore starts from the same input as llama.cpp, and its error is its own alone.
    pub force: HashMap<(String, usize), VecDeque<Vec<f32>>>,
    /// Per sparse-attention layer: for each token, the blocks selected by the indexer.
    pub picks: Vec<(usize, Vec<Vec<u32>>)>,
    /// Per layer: the experts selected by the router, `n_expert_used` per token.
    pub experts: Vec<(usize, Vec<u32>)>,
    pub(crate) off: bool,
}

impl Trace {
    /// True: keep nothing (full computation, where the copies would cost gigabytes).
    pub fn quiet() -> Trace {
        Trace { off: true, ..Trace::default() }
    }

    pub(crate) fn put(&mut self, name: &str, il: usize, v: &mut [f32]) {
        self.put_as(format!("{name}-{il}"), v)
    }

    pub(crate) fn put_as(&mut self, name: String, v: &mut [f32]) {
        if self.off {
            return;
        }
        self.vals.push((name.clone(), v.to_vec()));
        if let Some(r) = self.force.get_mut(&(name, v.len())).and_then(VecDeque::pop_front) {
            v.copy_from_slice(&r);
        }
    }
}

pub struct Model {
    pub store: WeightStore,
    pub n_layer: usize,
    pub n_embd: usize,
    /// Small epsilon added under the square root in the normalizations.
    pub eps: f32,
    /// Number of parallel residual streams ("hyper-connections").
    pub n_hc: usize,
    /// Linear attention: head size, number of key heads, number of value heads.
    pub gdn: (usize, usize, usize),
    /// Number of experts per layer, and number consulted per token.
    pub n_expert: u64,
    pub n_expert_used: usize,
    pub attn: Attn,
    pub engram: Engram,
    /// The layer index of the MTP module, if it is attached to the model: the layer after the
    /// last one of the trunk. It proposes the token after the next token (`mtp_block`).
    pub mtp: Option<usize>,
    /// The weights of the dense layers and of the output, read once and kept in memory. The two
    /// large tables stay on the SSD, read row by row.
    mats: Mutex<HashMap<String, Arc<Mat>>>,
    vecs: Mutex<HashMap<String, Arc<Vec<f32>>>>,
    /// Experts read from the SSD, held in fixed-size memory.
    cache: Mutex<Cache>,
    /// The threads that read ahead, started at the first use.
    ahead: std::sync::OnceLock<Option<Ahead>>,
    /// True if the cache has a slot for every expert: nothing is ever read twice, reading ahead is pointless.
    whole: bool,
    /// Per layer: the running mean of the gates its stream mixing gave before the experts
    /// (`hc_mix_at`), kept only to guess the experts of a layer ahead of time (`guess_next`).
    gates: Mutex<Vec<Vec<f32>>>,
    /// Seconds spent in attention, in the experts and in the output (see `spent`).
    clock: Mutex<[f64; 3]>,
    /// Sketch of the output table (`Mat::sketch`), built at the first draft.
    sketch: std::sync::OnceLock<(Vec<u64>, Vec<f32>)>,
}

/// Reading ahead (option `--lookahead`): number of experts guessed per token for the next
/// layer and fetched from the SSD before it asks for them. 0: no reading ahead.
pub static LOOKAHEAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Reads ahead in flight at once, and the most tokens a pass may hold for its experts to be guessed.
const AHEAD_LANES: usize = 12;
const AHEAD_TOKENS: usize = 4;

/// Routing toward the cache (option `--prefer-cached`, in thousandths): bonus added to the
/// router's score of an expert already in memory (0: none). It changes which experts answer, so
/// the answers are no longer those of the reference computation; off by default.
pub static PREFER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Number of tokens whose score `shortlist` actually computes.
pub static SHORT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(256);

/// Number of tokens read once the chunk `chunk` (a slice of `tokens`) is finished.
fn mem_len(tokens: &[u32], chunk: &[u32]) -> usize {
    (chunk.as_ptr() as usize - tokens.as_ptr() as usize) / 4 + chunk.len()
}

/// What the engine keeps of the text already read, to read what follows without recomputing everything.
#[derive(Default)]
pub struct Memory {
    /// The tokens already read.
    pub tokens: Vec<u32>,
    /// "result_norm" of the last token read: the next token is produced from it.
    pub last: Vec<f32>,
    /// With the MTP module: the residuals [n_embd × n_hc] of the last tokens read, not yet passed
    /// through the module. The last one waits to know the next token; those before it have theirs
    /// in `wait` and will go through with it, in a single call. Empty: nothing is waiting.
    h: Vec<f32>,
    /// The next token of each residual in `h`, except the last.
    wait: Vec<u32>,
    /// One memory per trunk layer, then that of the MTP module if present.
    layers: Vec<LayerState>,
    /// The last trial read (`read_trial`): its tokens, their residuals, their "result_norm".
    trial: (Vec<u32>, Vec<f32>, Vec<f32>),
    /// State of the MTP module before its chained drafts (`draft_more`), to return to it.
    mark: Option<(usize, usize, Vec<f32>)>,
    /// A marker set by `mark`: enough to return to this point in the conversation without rereading.
    point: Option<Box<Marker>>,
}

/// The state of the memory at a point in the conversation. The sparse-attention keys and values
/// only ever grow: their length is enough. The rest is copied (2 MB per linear-attention
/// layer).
struct Marker {
    tokens: usize,
    last: Vec<f32>,
    h: Vec<f32>,
    wait: Vec<u32>,
    /// Per layer: convolution, memory, Engram, open block; lengths of `k`, `v`, `blocks`.
    layers: Vec<([Vec<f32>; 4], [usize; 3])>,
}

impl Memory {
    /// Sets a marker here (it replaces the previous one).
    pub fn mark(&mut self) {
        let layers = self
            .layers
            .iter()
            .map(|c| {
                let (conv, mem) = c.linear();
                ([conv, mem, c.ple.clone(), c.open.clone()], [c.k.len(), c.v.len(), c.blocks.len()])
            })
            .collect();
        self.point = Some(Box::new(Marker { tokens: self.tokens.len(), last: self.last.clone(), h: self.h.clone(), wait: self.wait.clone(), layers }));
    }

    /// Number of tokens read at the time of the marker, if there is one.
    pub fn marked(&self) -> Option<usize> {
        self.point.as_ref().map(|p| p.tokens)
    }

    /// Returns to the marker: the memory becomes, bit for bit, what it was when the marker was set.
    /// The marker stays in place. Returns false if there is none.
    pub fn back(&mut self) -> bool {
        let Some(p) = self.point.take() else { return false };
        self.tokens.truncate(p.tokens);
        self.last.clone_from(&p.last);
        self.h.clone_from(&p.h);
        self.wait.clone_from(&p.wait);
        self.layers.truncate(p.layers.len());
        for (c, (copies, lens)) in self.layers.iter_mut().zip(&p.layers) {
            c.card = 0;
            c.conv.clone_from(&copies[0]);
            c.mem.clone_from(&copies[1]);
            c.ple.clone_from(&copies[2]);
            c.open.clone_from(&copies[3]);
            c.k.truncate(lens[0]);
            c.v.truncate(lens[1]);
            c.blocks.truncate(lens[2]);
        }
        (self.trial, self.mark) = Default::default();
        self.point = Some(p);
        true
    }

    /// A copy of the MTP module's memory, to try a continuation without keeping it.
    pub fn draft_state(&self) -> LayerState {
        self.layers.last().cloned().unwrap_or_default()
    }

    /// The memory of each layer, to save it to disk (`saved`).
    pub fn layers(&self) -> &[LayerState] {
        &self.layers
    }

    /// A memory rebuilt from what was saved: the tokens read, the "result_norm" of the
    /// last one, the MTP module's residuals and pending tokens, the memory of each layer.
    pub fn rebuilt(tokens: Vec<u32>, last: Vec<f32>, h: Vec<f32>, wait: Vec<u32>, layers: Vec<LayerState>) -> Memory {
        Memory { tokens, last, h, wait, layers, ..Memory::default() }
    }
}

/// What a read records at a point in the text (`Model::read_layers`) so that it can be returned
/// to later without rereading. The first number: how many of this read's tokens have been read.
pub enum Note<'a> {
    /// The memory of the layer with this index at this point.
    Layer(usize, usize, &'a LayerState),
    /// After all the layers: the MTP module's residuals and pending tokens, then the
    /// "result_norm" of the last token read.
    End(usize, &'a [f32], &'a [u32], &'a [f32]),
}

/// The memory of one layer. Depending on the kind of layer, only part of it is used.
#[derive(Default)]
pub struct LayerState {
    /// Not 0: the linear attention's memory (`conv`, `mem`) is on the graphics card under this
    /// tag, and the two vectors below are out of date (`linear` gives the current values).
    card: u64,
    /// Linear attention: the convolution inputs for the last 3 tokens, and the square
    /// memory of each head.
    conv: Vec<f32>,
    mem: Vec<f32>,
    /// Sparse attention: keys and values of all tokens read (16-bit), summarized key of each
    /// complete block, raw keys of the tokens in the current block.
    k: Vec<f32>,
    v: Vec<f32>,
    blocks: Vec<f32>,
    open: Vec<f32>,
    /// Engram injection: the inputs of its convolution for the last 9 tokens.
    ple: Vec<f32>,
    /// True during a trial read: the layer records in `undo` what is needed to remove tokens.
    trial: bool,
    undo: Undo,
}

/// What is needed to remove the last tokens of a chunk read as a trial (`LayerState::rewind`). Each kind
/// of layer records what it needs there, as it reads.
#[derive(Default, Clone)]
struct Undo {
    /// Number of tokens in the chunk.
    n: usize,
    /// Linear attention: the convolution inputs from before the chunk, then those of the chunk,
    /// the size of one input, the number of inputs a layer keeps.
    conv: Vec<f32>,
    conv_row: usize,
    conv_keep: usize,
    /// Linear attention: the memory of all heads after each token of the chunk, except the last.
    mems: Vec<Vec<f32>>,
    /// Engram table: like `conv`.
    ple: Vec<f32>,
    ple_row: usize,
    ple_keep: usize,
    /// Sparse attention: size of `k` (and `v`) before the chunk, values per token; size of
    /// `blocks` before the chunk; raw keys of the open block then of the chunk, size of one key,
    /// tokens per block.
    kv_len: usize,
    kv_row: usize,
    blocks_len: usize,
    raw: Vec<f32>,
    raw_row: usize,
    kpool: usize,
}

impl Clone for LayerState {
    /// The copy holds the current memory itself, fetched from the card if it is there.
    fn clone(&self) -> LayerState {
        let (conv, mem) = self.linear();
        LayerState { card: 0, conv, mem, k: self.k.clone(), v: self.v.clone(), blocks: self.blocks.clone(), open: self.open.clone(), ple: self.ple.clone(), trial: self.trial, undo: self.undo.clone() }
    }
}

impl LayerState {
    /// The linear attention's memory as it is now: convolution inputs, square memories.
    fn linear(&self) -> (Vec<f32>, Vec<f32>) {
        if self.card == 0 {
            return (self.conv.clone(), self.mem.clone());
        }
        let (conv, mem, d) = crate::gpu::linear_state(self.card).expect("the graphics card no longer holds this layer's memory");
        (conv, repack(&mem, d, true))
    }

    /// Brings the linear attention's memory back from the card, if it is there.
    fn settle(&mut self) {
        if self.card != 0 {
            (self.conv, self.mem) = self.linear();
            self.card = 0;
        }
    }

    /// What is copied to return to a point: convolution, square memory, Engram, open
    /// block. Then what only grows: keys, values, block keys.
    pub fn parts(&self) -> ([&Vec<f32>; 4], [&Vec<f32>; 3]) {
        assert!(self.card == 0, "a layer's memory is asked for while it is on the graphics card");
        ([&self.conv, &self.mem, &self.ple, &self.open], [&self.k, &self.v, &self.blocks])
    }

    /// The layer rebuilt from its parts, in the order of `parts`.
    pub fn rebuilt([conv, mem, ple, open]: [Vec<f32>; 4], [k, v, blocks]: [Vec<f32>; 3]) -> LayerState {
        LayerState { conv, mem, ple, open, k, v, blocks, ..LayerState::default() }
    }

    /// After a trial read of a chunk: keeps only its first `kept` tokens. The state
    /// becomes, bit for bit, what reading just those tokens would have left.
    fn rewind(&mut self, kept: usize) {
        let mut u = std::mem::take(&mut self.undo);
        let gone = u.n.saturating_sub(kept);
        if gone > 0 {
            if u.conv_row > 0 {
                let rows = u.conv.len() / u.conv_row - gone;
                self.conv = u.conv[rows.saturating_sub(u.conv_keep) * u.conv_row..rows * u.conv_row].to_vec();
                std::mem::swap(&mut self.mem, &mut u.mems[kept - 1]);
            }
            if u.ple_row > 0 {
                let rows = u.ple.len() / u.ple_row - gone;
                self.ple = u.ple[rows.saturating_sub(u.ple_keep) * u.ple_row..rows * u.ple_row].to_vec();
            }
            if u.kv_row > 0 {
                self.k.truncate(u.kv_len + kept * u.kv_row);
                self.v.truncate(u.kv_len + kept * u.kv_row);
                // the complete blocks among the kept tokens have the same key as when read alone
                let rows = u.raw.len() / u.raw_row - gone;
                let full = rows / u.kpool;
                self.blocks.truncate(u.blocks_len + full * u.raw_row);
                self.open = u.raw[full * u.kpool * u.raw_row..rows * u.raw_row].to_vec();
            }
        }
        // the buffers stay for the next trial read
        (u.n, u.conv_row, u.ple_row, u.kv_row) = (0, 0, 0, 0);
        self.undo = u;
    }
}

impl Model {
    fn mat(&self, name: &str) -> io::Result<Arc<Mat>> {
        if let Some(m) = self.mats.lock().unwrap().get(name) {
            return Ok(m.clone());
        }
        let mut m = self.store.mat(name)?;
        // the shared expert's matrices are small, but the experts half stays whole on the card
        m.to_card(if name.contains("_shexp") && crate::gpu::whole() { 0 } else { crate::gpu::smallest() });
        let m = Arc::new(m);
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
    pub fn open(store: WeightStore, cache_gb: f64) -> io::Result<Model> {
        let g = &store.g;
        let bytes = store.expert_bytes()?;
        let places = ((cache_gb * 1e9) as usize / Expert::footprint(bytes)).max(g.u64("qwen4exp.expert_count")? as usize);
        let cache = Mutex::new(Cache::new(places, bytes));
        let whole = places as u64 >= (g.u64("qwen4exp.block_count")? + 1) * g.u64("qwen4exp.expert_count")?;
        let list = |key: &str| -> io::Result<Vec<u64>> {
            g.arr(key)?.iter().map(|v| v.as_u64().ok_or_else(|| bad(format!("{key}: integer expected")))).collect()
        };
        let engram = Engram {
            ngram: g.u64("qwen4exp.ple.ngram_size")? as usize,
            heads_per_ngram: g.u64("qwen4exp.ple.heads_per_ngram")? as usize,
            eos: g.meta.get("qwen4exp.ple.eos_token_id").and_then(Val::as_i64).ok_or_else(|| bad("ple.eos_token_id missing"))?,
            multipliers: list("qwen4exp.ple.layer_multipliers")?,
            head_offsets: list("qwen4exp.ple.head_offsets")?,
            head_sizes: list("qwen4exp.ple.head_vocab_sizes")?,
            layers: list("qwen4exp.ple.layers")?.iter().map(|&l| l as usize).collect(),
        };
        // The MTP module's file describes one more layer: its per-layer lists take precedence.
        let per_layer = |key: &str| -> io::Result<&[Val]> {
            g.side.get(key).or_else(|| g.meta.get(key)).and_then(Val::as_arr).ok_or_else(|| bad(format!("missing metadata: {key}")))
        };
        // a file that carries its own MTP layer counts it among its blocks: the trunk is the rest
        let own = g.meta.get("qwen4exp.nextn_predict_layers").and_then(Val::as_u64).unwrap_or(0);
        let n_layer = (g.u64("qwen4exp.block_count")? - own) as usize;
        let mtp = store.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_ok().then_some(n_layer);
        let n_heads = (engram.ngram - 1) * engram.heads_per_ngram;
        if engram.multipliers.len() < engram.ngram || engram.head_offsets.len() < n_heads || engram.head_sizes.len() < n_heads {
            return Err(bad("inconsistent Engram table settings"));
        }
        let m = Model {
            n_layer,
            mtp,
            n_embd: g.u64("qwen4exp.embedding_length")? as usize,
            eps: g.meta.get("qwen4exp.attention.layer_norm_rms_epsilon").and_then(Val::as_f64).ok_or_else(|| bad("epsilon missing"))? as f32,
            n_hc: g.u64("qwen4exp.hyper_connection.count")? as usize,
            gdn: (
                g.u64("qwen4exp.ssm.state_size")? as usize,
                g.u64("qwen4exp.ssm.group_count")? as usize,
                g.u64("qwen4exp.ssm.time_step_rank")? as usize,
            ),
            n_expert: g.u64("qwen4exp.expert_count")?,
            n_expert_used: g.u64("qwen4exp.expert_used_count")? as usize,
            attn: Attn {
                heads: g.u64("qwen4exp.attention.head_count")? as usize,
                kv_heads: g.u64("qwen4exp.attention.head_count_kv")? as usize,
                head_dim: g.u64("qwen4exp.attention.key_length")? as usize,
                idx_heads: g.u64("qwen4exp.attention.indexer.head_count")? as usize,
                idx_dim: g.u64("qwen4exp.attention.indexer.key_length")? as usize,
                top_k: g.u64("qwen4exp.attention.indexer.top_k")? as usize,
                ratios: per_layer("qwen4exp.attention.compress_ratios")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
                recurrent: per_layer("qwen4exp.attention.recurrent_layers")?.iter().map(|v| matches!(v, Val::B(true))).collect(),
                rope_dims: g.u64("qwen4exp.rope.dimension_count")? as usize,
                rope_base: g.meta.get("qwen4exp.rope.freq_base").and_then(Val::as_f64).ok_or_else(|| bad("rope.freq_base missing"))? as f32,
            },
            engram,
            store,
            mats: Mutex::default(),
            vecs: Mutex::default(),
            cache,
            ahead: std::sync::OnceLock::new(),
            whole,
            gates: Mutex::default(),
            clock: Mutex::default(),
            sketch: std::sync::OnceLock::new(),
        };
        // With an NVIDIA card that can hold them, the experts of the trunk go to its memory.
        crate::gpu::load_experts(&m.store, m.n_layer)?;
        Ok(m)
    }

    /// Seconds spent since the start in: attention and stream mixing; the
    /// experts (SSD reads included); the output (one score per vocabulary token).
    pub fn spent(&self) -> [f64; 3] {
        *self.clock.lock().unwrap()
    }

    fn timed<T>(&self, part: usize, f: impl FnOnce() -> T) -> T {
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

    /// "model.input_embed": the embedding-table row for each token. [n_embd × tokens]
    pub fn input_embed(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let rows: Vec<u64> = tokens.iter().map(|&t| t as u64).collect();
        self.store.rows("token_embd.weight", &rows)
    }

    /// "hc_init": the initial residual, n_hc copies of each token's input. [n_embd × n_hc × tokens]
    pub fn hc_init(&self, embed: &[f32]) -> Vec<f32> {
        embed.chunks_exact(self.n_embd).flat_map(|e| e.repeat(self.n_hc)).collect()
    }

    /// Stream mixing before a block (`build_hc_mix`). The residual has `n_hc` streams per token;
    /// the block receives only one. Returns this mixed stream [n_embd × tokens] and the
    /// "inject" weights [n_hc × tokens] used to redistribute the block's output.
    ///
    /// `part`: "attn" (before attention) or "ffn" (before the experts).
    pub fn hc_mix(&self, x: &[f32], il: usize, part: &str, tr: &mut Trace) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let learn = (part == "ffn" && tr.off && il < self.n_layer && self.lookahead() > 0).then_some(il);
        self.hc_mix_at(x, &format!("blk.{il}.hc_{part}"), &format!("-{il}"), tr, learn)
    }

    /// The final mix, before the output: same computation, without "inject" weights ("result_norm").
    pub fn head(&self, x: &[f32], tr: &mut Trace) -> io::Result<Vec<f32>> {
        Ok(self.hc_mix_at(x, "output_hc", "", tr, None)?.0)
    }

    /// `prefix`: start of the weight names; `tag`: suffix of llama.cpp's names ("-3" or nothing).
    /// `learn`: the layer whose running mean of gates these gates update (`guess_next`).
    fn hc_mix_at(&self, x: &[f32], prefix: &str, tag: &str, tr: &mut Trace, learn: Option<usize>) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let (n, hc) = (self.n_embd, self.n_hc);
        let name = |what: &str| format!("{prefix}_{what}.weight");
        let label = |what: &str| format!("{what}{tag}");

        // One token while writing, on a machine with a card: the whole mixing stays on the card.
        let mut on_card = None;
        if tr.off && learn.is_none() && x.len() == n * hc && crate::gpu::whole() {
            on_card = self.hc_mix_card(x, prefix);
            if !crate::gpu::checking() {
                if let Some(done) = on_card.take() {
                    return Ok(done);
                }
            }
        }

        // Each stream is normalized on its own, then weighted.
        // (token by token across all threads: each value goes through the same computation as in serial)
        let mut xn = x.to_vec();
        each_chunk(&mut xn, n * hc, |_, tok| rms_norm(tok, n, self.eps));
        tr.put_as(label("norm"), &mut xn);
        let gamma = self.vec(&name("norm"))?;
        each_chunk(&mut xn, n * hc, |_, tok| tok.iter_mut().zip(gamma.iter()).for_each(|(a, g)| *a *= g));
        tr.put_as(label("hc_norm"), &mut xn);

        // A narrow projection: its last outputs are the "inject" weights.
        let with_inject = self.store.tensor(&name("down_inject")).is_ok();
        let down = self.mat(&name(if with_inject { "down_inject" } else { "down" }))?;
        let n_lo = down.rows() - if with_inject { hc } else { 0 };
        let (low, rows) = (down.mul(&xn), down.rows());
        let lo = par(low.len() / rows, |t| low[t * rows..][..n_lo].iter().map(|&a| silu(a * (1.0 / hc as f32))).collect());
        let mut inject = Vec::new();
        for tok in low.chunks_exact(rows) {
            inject.extend(tok[n_lo..].iter().map(|&a| a * (1.0 / hc as f32)));
        }
        if with_inject {
            tr.put_as(label("hc_inject"), &mut inject);
        }

        // One gate per value, then the mean of the streams.
        let mut gate = self.mat(&name("up"))?.mul(&lo);
        tr.put_as(label("hc_gate"), &mut gate);
        each(&mut gate, |_, g| sigmoid(g));
        if let Some(l) = learn {
            // the mean over this call's tokens enters the running mean for a tenth
            let mut gates = self.gates.lock().unwrap();
            gates.resize(self.n_layer, Vec::new());
            let (mean, share) = (&mut gates[l], 1.0 / (gate.len() / (n * hc)) as f32);
            let fresh = mean.is_empty();
            mean.resize(n * hc, 0.0);
            for (i, m) in mean.iter_mut().enumerate() {
                let now = gate.iter().skip(i).step_by(n * hc).sum::<f32>() * share;
                *m = if fresh { now } else { 0.9 * *m + 0.1 * now };
            }
        }
        let mut mixed = par(x.len() / (n * hc), |t| {
            let (tok, g) = (&xn[t * n * hc..][..n * hc], &gate[t * n * hc..][..n * hc]);
            (0..n).map(|e| (0..hc).fold(0f32, |acc, s| acc + tok[s * n + e] * g[s * n + e]) * (1.0 / hc as f32)).collect()
        });
        tr.put_as(label(if tag.is_empty() { "result_norm" } else { "hc_mixed" }), &mut mixed);
        if let Some((m, i)) = on_card {
            crate::gpu::same("stream mixing", &m, &mixed);
            crate::gpu::same("stream mixing, inject", &i, &inject);
        }
        Ok((mixed, inject))
    }

    /// `hc_mix_at` for one token, whole on the card. None if the card cannot do it (a matrix
    /// that is not there, an unexpected shape): the processor then does it.
    fn hc_mix_card(&self, x: &[f32], prefix: &str) -> Option<(Vec<f32>, Vec<f32>)> {
        let (n, hc) = (self.n_embd, self.n_hc);
        let name = |what: &str| format!("{prefix}_{what}.weight");
        let with_inject = self.store.tensor(&name("down_inject")).is_ok();
        let gamma_name = name("norm");
        let (gamma, down, up) = (self.vec(&gamma_name).ok()?, self.mat(&name(if with_inject { "down_inject" } else { "down" })).ok()?, self.mat(&name("up")).ok()?);
        let n_lo = down.rows() - if with_inject { hc } else { 0 };
        match crate::gpu::mix(x, (&gamma_name, &gamma), down.dense()?, up.dense()?, n, hc, n_lo, self.eps) {
            Ok((mixed, low)) => Some((mixed, low[n_lo..].iter().map(|&a| a * (1.0 / hc as f32)).collect())),
            Err(e) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| eprintln!("{e}: the stream mixing stays on the processor"));
                None
            }
        }
    }

    /// Redistributes a block's output over the residual's streams (`build_hc_combine`):
    /// each stream receives the same output, weighted by its "inject" weight.
    pub fn hc_combine(&self, res: &mut [f32], block: &[f32], inject: &[f32], il: usize, label: &str, tr: &mut Trace) {
        let (n, hc) = (self.n_embd, self.n_hc);
        for ((tok, b), w) in res.chunks_exact_mut(n * hc).zip(block.chunks_exact(n)).zip(inject.chunks_exact(hc)) {
            for (stream, &w) in tok.chunks_exact_mut(n).zip(w) {
                let w = sigmoid(w) * 2.0;
                stream.iter_mut().zip(b).for_each(|(r, &v)| *r += v * w);
            }
        }
        tr.put(label, il, res);
    }

    /// Linear attention (`build_layer_attn_linear`), over the tokens that follow those already read.
    ///
    /// Instead of comparing each token with all the previous ones, each head keeps a
    /// square memory that it corrects at each token (the "delta rule") and then queries.
    /// Input and output: [n_embd × tokens].
    pub fn attn_linear(&self, x: &[f32], il: usize, st: &mut LayerState, tr: &mut Trace) -> io::Result<Vec<f32>> {
        // One token while writing, on a machine with a card: the whole layer stays on the card,
        // its memory included.
        if tr.off && !st.trial && x.len() == self.n_embd && crate::gpu::whole() {
            let twin = crate::gpu::checking().then(|| st.clone());
            if let Some(res) = self.attn_linear_card(x, il, st)? {
                if let Some(mut twin) = twin {
                    let want = self.attn_linear_cpu(x, il, &mut twin, tr)?;
                    crate::gpu::same("linear attention", &res, &want);
                    let (conv, mem) = st.linear();
                    crate::gpu::same("linear attention, memory", &mem, &twin.mem);
                    crate::gpu::same("linear attention, convolution inputs", &conv, &twin.conv);
                }
                return Ok(res);
            }
        }
        st.settle();
        self.attn_linear_cpu(x, il, st, tr)
    }

    /// `attn_linear` for one token, whole on the card. None if the card cannot take it.
    fn attn_linear_card(&self, x: &[f32], il: usize, st: &mut LayerState) -> io::Result<Option<Vec<f32>>> {
        let (d, hk, hv) = self.gdn;
        let name = |what: &str| format!("blk.{il}.{what}");
        let (qkv, out) = (self.mat(&name("attn_qkv_gate.weight"))?, self.mat(&name("ssm_out.weight"))?);
        let (Some(qkv), Some(out)) = (qkv.dense(), out.dense()) else { return Ok(None) };
        let (kernel_name, norm_name) = (name("ssm_conv1d.weight"), name("ssm_norm.weight"));
        let (kernel, norm) = (self.vec(&kernel_name)?, self.vec(&norm_name)?);
        // beta and the forgetting factor of each value head: 64 values, on the processor
        let ba = self.mat(&name("ssm_beta_alpha.weight"))?.mul(x);
        let (dt, a) = (self.vec(&name("ssm_dt.bias"))?, self.vec(&name("ssm_a"))?);
        if ba.len() != 2 * hv || d % PACK != 0 {
            return Ok(None);
        }
        let mut bg = vec![0f32; 2 * hv];
        for h in 0..hv {
            bg[h] = sigmoid(ba[h]);
            bg[hv + h] = (softplus(ba[hv + h] + dt[h]) * a[h]).exp();
        }
        let job = crate::gpu::LinearIn { il, tag: st.card, x, bg: &bg, qkv, out, kernel: (&kernel_name, &kernel), norm: (&norm_name, &norm), dims: (d, hk, hv), eps: self.eps };
        if !crate::gpu::linear_fits(&job) {
            return Ok(None);
        }
        let (res, tag) = crate::gpu::linear(&job, || (st.conv.clone(), if st.mem.is_empty() { vec![0f32; hv * d * d] } else { repack(&st.mem, d, false) }))?;
        st.card = tag;
        Ok(Some(res))
    }

    fn attn_linear_cpu(&self, x: &[f32], il: usize, st: &mut LayerState, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let (d, hk, hv) = self.gdn; // 128, 16, 32
        let (n_qk, n_v) = (d * hk, d * hv);
        let n_conv = 2 * n_qk + n_v;
        let name = |what: &str| format!("blk.{il}.{what}");
        let n_tok = x.len() / self.n_embd;

        // A single projection gives the queries, keys and values (qkv) and the output gate (z).
        let mut clock = std::time::Instant::now();
        let mut qkvz = self.mat(&name("attn_qkv_gate.weight"))?.mul(x);
        lap("linear: input projection", &mut clock);
        tr.put("linear_attn_qkvz", il, &mut qkvz);
        let (mut qkv, mut z) = (Vec::new(), Vec::new());
        for tok in qkvz.chunks_exact(n_conv + n_v) {
            qkv.extend_from_slice(&tok[..n_conv]);
            z.extend_from_slice(&tok[n_conv..]);
        }
        tr.put("linear_attn_qkv_mixed", il, &mut qkv);
        tr.put("z", il, &mut z);

        // Per value head and per token: beta scales the correction, gate the forgetting.
        let mut ba = self.mat(&name("ssm_beta_alpha.weight"))?.mul(x);
        tr.put("beta_alpha", il, &mut ba);
        let (dt, a) = (self.vec(&name("ssm_dt.bias"))?, self.vec(&name("ssm_a"))?);
        let (mut beta, mut alpha, mut gate) = (Vec::new(), Vec::new(), Vec::new());
        for tok in ba.chunks_exact(2 * hv) {
            beta.extend_from_slice(&tok[..hv]);
            alpha.extend_from_slice(&tok[hv..]);
        }
        tr.put("beta", il, &mut beta);
        tr.put("alpha", il, &mut alpha);
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        tr.put("beta_sigmoid", il, &mut beta);
        let mut soft: Vec<f32> = alpha.iter().enumerate().map(|(i, &v)| softplus(v + dt[i % hv])).collect();
        tr.put("a_softplus", il, &mut soft);
        gate.extend(soft.iter().enumerate().map(|(i, &v)| v * a[i % hv]));
        tr.put("gate", il, &mut gate);

        // Causal convolution: each channel mixes the current token and the 3 previous ones.
        let kernel = self.vec(&name("ssm_conv1d.weight"))?;
        let width = kernel.len() / n_conv;
        // `past`: the inputs of the tokens already read (3 at most), then those of the new ones.
        let hist = st.conv.len() / n_conv;
        let mut past = std::mem::take(&mut st.conv);
        past.extend_from_slice(&qkv);
        if st.trial {
            st.undo.n = n_tok;
            st.undo.conv.clone_from(&past);
            (st.undo.conv_row, st.undo.conv_keep) = (n_conv, width - 1);
        }
        let mut conv = vec![0f32; qkv.len()];
        each_chunk(&mut conv, n_conv, |t, out| {
            for (c, o) in out.iter_mut().enumerate() {
                let mut sum = 0f32;
                for k in 0..width {
                    // token t − (width − 1) + k; before the start of the text, zero
                    if hist + t + k + 1 >= width {
                        sum += past[(hist + t + k + 1 - width) * n_conv + c] * kernel[c * width + k];
                    }
                }
                *o = sum;
            }
        });
        st.conv = past[past.len().saturating_sub((width - 1) * n_conv)..].to_vec();
        tr.put("conv_output_raw", il, &mut conv);
        each(&mut conv, |_, v| silu(v));
        tr.put("conv_output_silu", il, &mut conv);

        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for tok in conv.chunks_exact(n_conv) {
            q.extend_from_slice(&tok[..n_qk]);
            k.extend_from_slice(&tok[n_qk..2 * n_qk]);
            v.extend_from_slice(&tok[2 * n_qk..]);
        }
        tr.put("q_conv", il, &mut q);
        tr.put("k_conv", il, &mut k);
        tr.put("v_conv", il, &mut v);
        l2_norm(&mut q, d, self.eps);
        l2_norm(&mut k, d, self.eps);
        tr.put("q_conv_predelta", il, &mut q);
        tr.put("k_conv_predelta", il, &mut k);
        tr.put("v_conv_predelta", il, &mut v);

        // The delta rule. A head's memory is a square matrix: its row j predicts value j from
        // a key. It is stored in blocks of 16 rows, like a weight matrix (kernels.rs), so that its
        // rows advance together in the compute kernel.
        let scale = 1.0 / (d as f32).sqrt();
        assert!(d % PACK == 0, "heads of {d} values: a multiple of {PACK} expected");
        if st.mem.is_empty() {
            st.mem = vec![0f32; hv * d * d];
        }
        lap("linear: before the delta rule", &mut clock);
        // In trial mode: each head's memory is copied after each token, except the last.
        let mut copies: Vec<Vec<&mut [f32]>> = (0..hv).map(|_| Vec::new()).collect();
        if st.trial {
            st.undo.mems.resize_with(n_tok - 1, Vec::new);
            for snap in &mut st.undo.mems {
                snap.resize(hv * d * d, 0.0);
                snap.chunks_exact_mut(d * d).zip(&mut copies).for_each(|(head, list)| list.push(head));
            }
        }
        let copies: Vec<Mutex<Vec<&mut [f32]>>> = copies.into_iter().map(Mutex::new).collect();
        let heads: Vec<Mutex<&mut [f32]>> = st.mem.chunks_exact_mut(d * d).map(Mutex::new).collect();
        let per_head = par(hv, |h| {
            let mut mem = heads[h].lock().unwrap();
            let mut copies = copies[h].lock().unwrap();
            let mut o = vec![0f32; n_tok * d];
            let hq = h % hk; // two value heads share one key head
            let (mut key, mut query, mut err) = (vec![0f64; d], vec![0f64; d], vec![0f32; d]);
            for t in 0..n_tok {
                let key32 = &k[t * n_qk + hq * d..][..d];
                key.iter_mut().zip(key32).for_each(|(o, &a)| *o = a as f64);
                query.iter_mut().zip(&q[t * n_qk + hq * d..][..d]).for_each(|(o, &a)| *o = a as f64);
                let forget = gate[t * hv + h].exp();
                mem.iter_mut().for_each(|m| *m *= forget);
                // the error between the wanted value and the one the memory would return for this key
                kernels::kernel().f32(&mem, &key, &mut err);
                err.iter_mut().zip(&v[t * n_v + h * d..][..d]).for_each(|(e, &want)| *e = (want - *e) * beta[t * hv + h]);
                kernels::kernel().rank1(&mut mem, key32, &err);
                let now = &mut o[t * d..(t + 1) * d];
                kernels::kernel().f32(&mem, &query, now);
                now.iter_mut().for_each(|a| *a *= scale);
                if let Some(copy) = copies.get_mut(t) {
                    copy.copy_from_slice(&mem);
                }
            }
            o
        });
        drop(heads);
        drop(copies);
        lap("linear: delta rule", &mut clock);
        let mut out = vec![0f32; n_tok * n_v];
        for (h, head) in per_head.chunks_exact(n_tok * d).enumerate() {
            for t in 0..n_tok {
                out[t * n_v + h * d..][..d].copy_from_slice(&head[t * d..(t + 1) * d]);
            }
        }
        tr.put("attn_output", il, &mut out);
        if !tr.off {
            // the trace wants the memory row by row
            let mut state = repack(&st.mem, d, false);
            tr.put("new_state", il, &mut state);
            st.mem = repack(&state, d, true);
        }

        // Per-head normalization, weighted, then the output gate.
        rms_norm(&mut out, d, self.eps);
        let w = self.vec(&name("ssm_norm.weight"))?;
        each(&mut out, |i, o| o * w[i % d] * sigmoid(z[i]));
        tr.put("final_output", il, &mut out);
        lap("linear: before the output", &mut clock);
        let mut res = self.mat(&name("ssm_out.weight"))?.mul(&out);
        lap("linear: output projection", &mut clock);
        tr.put("linear_attn_out", il, &mut res);
        Ok(res)
    }

    /// Rotary position encoding (`ggml_rope_multi`, interleaved variant, text only).
    /// `x`: vectors of `dim` values, `per_pos` vectors per position. In each
    /// vector, the first `rope_dims` values are rotated in pairs (i, i + rope_dims/2)
    /// by an angle that depends on the position; the others do not move.
    fn rope(&self, x: &mut [f32], dim: usize, per_pos: usize, pos: &[u32]) {
        let half = self.attn.rope_dims / 2;
        let step = self.attn.rope_base.powf(-2.0 / self.attn.rope_dims as f32);
        for (group, &p) in x.chunks_exact_mut(dim * per_pos).zip(pos) {
            let mut theta = p as f32;
            let mut rot = Vec::with_capacity(half);
            for _ in 0..half {
                rot.push((theta.cos(), theta.sin()));
                theta *= step;
            }
            for v in group.chunks_exact_mut(dim) {
                for (i, &(c, s)) in rot.iter().enumerate() {
                    let (a, b) = (v[i], v[i + half]);
                    v[i] = a * c - b * s;
                    v[i + half] = a * s + b * c;
                }
            }
        }
    }

    /// The sparse-attention indexer (`build_qsa_sel`, `build_qsa_mask`). Returns, for each
    /// token, the list of tokens it is allowed to look at.
    ///
    /// Past tokens are grouped in blocks of `kpool`. Each complete block is summarized by
    /// a key; the current token scores all the blocks and keeps only the best-scored
    /// (`top_k` tokens at most), plus the tokens of the current block.
    fn indexer(&self, x: &[f32], il: usize, pos: &[u32], st: &mut LayerState, tr: &mut Trace) -> io::Result<Vec<Vec<u32>>> {
        let a = &self.attn;
        let (d, nh, kpool) = (a.idx_dim, a.idx_heads, a.ratios[il]);
        let name = |what: &str| format!("blk.{il}.indexer.{what}.weight");
        let (n_past, n_tok) = (pos[0] as usize, pos.len());

        // Block key: mean of its tokens' keys (reread from the 16-bit cache), normalized,
        // rotated to the position of its first token, then stored in the 16-bit cache.
        // New tokens finish the block left open, then fill others.
        let mut k_raw = self.mat(&name("k_proj"))?.mul(x);
        tr.put("indexer_k_raw", il, &mut k_raw);
        let mut raw = std::mem::take(&mut st.open);
        raw.extend(k_raw.iter().map(|&v| round_f16(v)));
        if st.trial {
            st.undo.n = n_tok;
            st.undo.raw.clone_from(&raw);
            (st.undo.raw_row, st.undo.kpool, st.undo.blocks_len) = (d, kpool, st.blocks.len());
        }
        let full = raw.len() / (kpool * d) * (kpool * d);
        let mut pooled = Vec::with_capacity(full / kpool);
        for block in raw[..full].chunks_exact(kpool * d) {
            for j in 0..d {
                let sum = (0..kpool).fold(0f32, |acc, m| acc + block[m * d + j]);
                pooled.push(sum * (1.0 / kpool as f32));
            }
        }
        st.open = raw[full..].to_vec();
        rms_norm(&mut pooled, d, self.eps);
        let w = self.vec(&name("k_norm"))?;
        pooled.iter_mut().enumerate().for_each(|(i, v)| *v *= w[i % d]);
        let old = st.blocks.len() / d;
        let first: Vec<u32> = (old..old + pooled.len() / d).map(|b| (b * kpool) as u32).collect();
        self.rope(&mut pooled, d, 1, &first);
        tr.put("indexer_pool_k_new", il, &mut pooled);
        pooled.iter_mut().for_each(|v| *v = round_f16(*v));
        tr.put("indexer_k", il, &mut pooled);
        st.blocks.extend_from_slice(&pooled);
        let (pooled, n_blk) = (&st.blocks, st.blocks.len() / d);

        // Queries of the current token: `nh` heads.
        let mut q = self.mat(&name("q_proj"))?.mul(x);
        rms_norm(&mut q, d, self.eps);
        let w = self.vec(&name("q_norm"))?;
        q.iter_mut().enumerate().for_each(|(i, v)| *v *= w[i % d]);
        self.rope(&mut q, d, nh, pos);
        tr.put("indexer_q", il, &mut q);

        // Block score: sum over the heads of the query × key products, negatives counted as
        // zero. A block exists for a token only once it is complete.
        let weight = 1.0 / (d as f32).sqrt();
        let n_top = a.top_k / kpool;
        let mut score = vec![f32::NEG_INFINITY; n_blk * n_tok];
        // Each token scores its blocks independently of the other tokens: one token per task.
        let per_tok = par_map(n_tok, |t| {
            let p = n_past + t; // position of the token in the text
            let n_vis = (p + 1) / kpool;
            let mut row = vec![0f32; n_vis];
            let mut one = Vec::with_capacity(n_vis);
            for h in 0..nh {
                one.clear();
                dots(&q[(t * nh + h) * d..][..d], pooled.chunks_exact(d).take(n_vis), &mut one);
                row.iter_mut().zip(&one).for_each(|(acc, &s)| *acc += s.max(0.0) * weight);
            }
            let mut blocks: Vec<usize> = (0..n_vis).collect();
            if n_vis > n_top {
                // best-scored first; on equal score, the oldest block
                blocks.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
                blocks.truncate(n_top);
                blocks.sort_unstable();
            }
            let mut cells: Vec<u32> = blocks.iter().flat_map(|&b| (b * kpool..(b + 1) * kpool).map(|c| c as u32)).collect();
            cells.extend((n_vis * kpool..=p).map(|c| c as u32));
            (row, cells, blocks.iter().map(|&b| b as u32).collect::<Vec<u32>>())
        });
        let (mut visible, mut picks) = (Vec::with_capacity(n_tok), Vec::with_capacity(n_tok));
        for (t, (row, cells, blocks)) in per_tok.into_iter().enumerate() {
            score[t * n_blk..][..row.len()].copy_from_slice(&row);
            visible.push(cells);
            picks.push(blocks);
        }
        tr.picks.push((il, picks));
        tr.put("indexer_score", il, &mut score);
        Ok(visible)
    }

    /// Sparse attention (`build_layer_attn`): each token looks at the tokens the indexer
    /// left it. Each query head also carries a gate that scales its output.
    /// Input and output: [n_embd × tokens].
    pub fn attn_sparse(&self, x: &[f32], il: usize, st: &mut LayerState, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let a = &self.attn;
        let (hd, nh, nkv) = (a.head_dim, a.heads, a.kv_heads);
        let name = |what: &str| format!("blk.{il}.{what}.weight");
        let n_tok = x.len() / self.n_embd;
        let n_past = st.k.len() / (nkv * hd); // tokens already read
        let pos: Vec<u32> = (n_past as u32..(n_past + n_tok) as u32).collect();
        let visible = self.indexer(x, il, &pos, st, tr)?;

        // Per-head normalization, weighted, then position encoding.
        let prepare = |v: &mut [f32], per_pos: usize, what: &str, label: &str, tr: &mut Trace| -> io::Result<()> {
            rms_norm(v, hd, self.eps);
            tr.put("norm", il, v);
            let w = self.vec(&name(what))?;
            v.iter_mut().enumerate().for_each(|(i, x)| *x *= w[i % hd]);
            tr.put(label, il, v);
            self.rope(v, hd, per_pos, &pos);
            Ok(())
        };

        // Each query head outputs 2 × hd values: the query, then its gate.
        let mut q_full = self.mat(&name("attn_q"))?.mul(x);
        tr.put("Qcur_full", il, &mut q_full);
        let (mut q, mut gate) = (Vec::new(), Vec::new());
        for head in q_full.chunks_exact(2 * hd) {
            q.extend_from_slice(&head[..hd]);
            gate.extend_from_slice(&head[hd..]);
        }
        tr.put("Qcur_reshaped", il, &mut q);
        prepare(&mut q, nh, "attn_q_norm", "Qcur_normed", tr)?;
        tr.put("Qcur", il, &mut q);

        let mut v = self.mat(&name("attn_v"))?.mul(x);
        tr.put("Vcur", il, &mut v);
        tr.put("Vcur", il, &mut v);
        let mut k = self.mat(&name("attn_k"))?.mul(x);
        tr.put("Kcur", il, &mut k);
        prepare(&mut k, nkv, "attn_k_norm", "Kcur_normed", tr)?;
        tr.put("Kcur", il, &mut k);
        tr.put("gate_reshaped", il, &mut gate);

        // llama.cpp's cache keeps keys and values in 16 bits; those of the new tokens
        // join those of the tokens already read.
        if st.trial {
            (st.undo.kv_len, st.undo.kv_row) = (st.k.len(), nkv * hd);
        }
        st.k.extend(k.iter().map(|&x| round_f16(x)));
        st.v.extend(v.iter().map(|&x| round_f16(x)));
        let (k, v) = (&st.k, &st.v);

        let scale = 1.0 / (hd as f32).sqrt();
        let share = nh / nkv; // query heads per key head
        // One task per (token, head): during generation there is only one token, and its heads occupy all
        // the threads. Each head does exactly the same computation as before, in the same order.
        // Scores first. When 8 query heads share a key head, each key is
        // read once for all 8: one task per (token, key head, chunk of tokens looked at).
        const PIECE: usize = 256;
        let mut tasks = Vec::new();
        let mut first = Vec::with_capacity(n_tok * nkv);
        for (t, cells) in visible.iter().enumerate() {
            for kv in 0..nkv {
                first.push(tasks.len());
                tasks.extend((0..cells.len()).step_by(PIECE).map(|from| (t, kv, from, (from + PIECE).min(cells.len()))));
            }
        }
        let key = |c: u32, kv: usize| &k[(c as usize * nkv + kv) * hd..][..hd];
        let shared = if share == 8 {
            par_map(tasks.len(), |i| {
                let (t, kv, from, to) = tasks[i];
                dots8(&q[(t * nh + kv * share) * hd..][..share * hd], hd, visible[t][from..to].iter().map(|&c| key(c, kv)))
            })
        } else {
            Vec::new()
        };
        let mut out = par(n_tok * nh, |i| {
            let (t, h) = (i / nh, i % nh);
            let cells = &visible[t];
            let mut o = vec![0f32; hd];
            let kv = h / share;
            let mut s = Vec::with_capacity(cells.len());
            if shared.is_empty() {
                dots(&q[(t * nh + h) * hd..][..hd], cells.iter().map(|&c| key(c, kv)), &mut s);
            } else {
                let pieces = &shared[first[t * nkv + kv]..];
                s.extend((0..cells.len()).map(|c| pieces[c / PIECE][c % PIECE * share + h % share]));
            }
            s.iter_mut().for_each(|x| *x *= scale);
            let max = s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            let w: Vec<f32> = s.iter().map(|&x| (x - max).exp()).collect();
            let inv = 1.0 / w.iter().sum::<f32>();
            for (&c, &wt) in cells.iter().zip(&w) {
                let val = &v[(c as usize * nkv + kv) * hd..][..hd];
                o.iter_mut().zip(val).for_each(|(o, &x)| *o += x * wt);
            }
            o.iter_mut().for_each(|o| *o *= inv);
            o
        });
        tr.put("attn_pregate", il, &mut out);
        each(&mut gate, |_, g| sigmoid(g));
        tr.put("gate_sigmoid", il, &mut gate);
        out.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= g);
        tr.put("attn_gated", il, &mut out);
        let mut res = self.mat(&name("attn_output"))?.mul(&out);
        tr.put("attn_output", il, &mut res);
        Ok(res)
    }

    /// The "attention" half of a layer: stream mixing, linear or sparse attention
    /// depending on the layer, redistribution over the streams. `res`: the residual [n_embd × n_hc × tokens].
    pub fn layer_attn(&self, res: &mut [f32], il: usize, st: &mut LayerState, tr: &mut Trace) -> io::Result<()> {
        let (mixed, inject) = timed(|| "block: stream mixing".into(), || self.hc_mix(res, il, "attn", tr))?;
        let out = if self.attn.recurrent[il] {
            timed(|| "block: linear attention".into(), || self.attn_linear(&mixed, il, st, tr))?
        } else {
            timed(|| "block: sparse attention".into(), || self.attn_sparse(&mixed, il, st, tr))?
        };
        timed(|| "block: redistribution".into(), || self.hc_combine(res, &out, &inject, il, "hc_combine", tr));
        Ok(())
    }

    /// The experts (`build_layer_ffn`, `build_moe_ffn`). A router scores the layer's 256 experts for
    /// each token and keeps 8; only those are read and computed. A "shared"
    /// expert is added for all tokens. Input and output: [n_embd × tokens].
    ///
    /// `guess`: the experts the next layer will probably pick (`guess_next`), to read ahead.
    pub fn ffn(&self, x: &[f32], il: usize, tr: &mut Trace, guess: &[u32]) -> io::Result<Vec<f32>> {
        let (n, used) = (self.n_embd, self.n_expert_used);
        let name = |what: &str| format!("blk.{il}.{what}.weight");
        let n_tok = x.len() / n;

        // One token while writing, on a machine whose card holds the experts: the card starts
        // on what does not depend on the router while the processor routes.
        let begun = if tr.off && n_tok == 1 && crate::gpu::whole() && crate::gpu::has_experts(il) { self.ffn_begin(x, il)? } else { None };

        // The router: one score per expert, converted to probabilities.
        let mut clock = Instant::now();
        let mut probs = self.mat(&name("ffn_gate_inp"))?.mul(x);
        tr.put("ffn_moe_logits", il, &mut probs);
        let n_exp = probs.len() / n_tok;
        each_chunk(&mut probs, n_exp, |_, p| {
            let max = p.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            p.iter_mut().for_each(|v| *v = (*v - max).exp());
            let inv = (1.0 / p.iter().map(|&v| v as f64).sum::<f64>()) as f32;
            p.iter_mut().for_each(|v| *v *= inv);
        });
        tr.put("ffn_moe_probs", il, &mut probs);

        let key = |e: usize| (il * n_exp + e) as u32;
        let mut cache = self.cache.lock().unwrap();
        let ahead = if tr.off { self.ahead() } else { None };
        if let Some(a) = ahead {
            a.absorb(&mut cache);
        }
        // Routing toward the cache, if asked for: an expert already in memory has its score raised.
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        let prefer = if tr.off { PREFER.load(relaxed) as f32 / 1000.0 } else { 0.0 };
        let boost: Vec<f32> = if prefer > 0.0 { (0..n_exp).map(|e| if cache.get(key(e)).is_some() { prefer.exp() } else { 1.0 }).collect() } else { Vec::new() };
        let rank = |p: &[f32], e: usize| if boost.is_empty() { p[e] } else { p[e] * boost[e] };

        // The best `used` experts, from most to least probable; their weights rescaled to sum to 1.
        let (mut picks, mut weights) = (Vec::with_capacity(n_tok * used), Vec::with_capacity(n_tok * used));
        let best = par_map(n_tok, |t| {
            let p = &probs[t * n_exp..(t + 1) * n_exp];
            best((0..n_exp).collect(), used, |e| rank(p, e))
        });
        for (order, p) in best.iter().zip(probs.chunks_exact(n_exp)) {
            picks.extend_from_slice(order);
            weights.extend(order.iter().map(|&e| p[e]));
        }
        tr.put("ffn_moe_weights", il, &mut weights);
        let mut sums: Vec<f32> = weights.chunks_exact(used).map(|w| w.iter().map(|&v| v as f64).sum::<f64>() as f32).collect();
        tr.put("ffn_moe_weights_sum", il, &mut sums);
        sums.iter_mut().for_each(|s| *s = s.max(6.103515625e-5));
        tr.put("ffn_moe_weights_sum_clamped", il, &mut sums);
        weights.chunks_exact_mut(used).zip(&sums).for_each(|(w, &s)| w.iter_mut().for_each(|v| *v /= s));
        tr.put("ffn_moe_weights_norm", il, &mut weights);
        // Each selected expert: two projections to 512 values, combined, then back to n_embd.
        let mut wanted: Vec<u32> = picks.iter().map(|&e| key(e)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        tr.experts.push((il, picks.iter().map(|&e| e as u32).collect()));
        lap("experts: router and selection", &mut clock);
        if tr.off && crate::gpu::has_experts(il) {
            drop(cache);
            if let Some(begun) = begun {
                if let Some(out) = self.ffn_finish(begun, x, il, &picks, &weights)? {
                    lap("experts: whole on the card", &mut clock);
                    if crate::gpu::checking() {
                        crate::gpu::same("experts", &out, &self.ffn_card(x, il, &picks, &weights, tr)?);
                    }
                    return Ok(out);
                }
            }
            return self.ffn_card(x, il, &picks, &weights, tr);
        }
        let (misses, awaited) = cache.claim(&wanted, key(0)..key(n_exp))?;
        lap("experts: cache slots", &mut clock);
        // Each token's activations, rounded once for all of its experts.
        let acts = par_map(n_tok, |t| Q8K::of(&x[t * n..(t + 1) * n]));
        // The two input projections of the picks in `list`, computed expert by expert so that
        // its weights stay in the memory close to the cores. Returns, per pick, the two end to end.
        // The picks sorted expert by expert: `order` gives them in that order, `runs` the bounds
        // of each expert in `order`.
        let by_expert = |list: &[usize]| {
            let mut order = list.to_vec();
            order.sort_by_key(|&i| (picks[i], i));
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for (at, &i) in order.iter().enumerate() {
                match runs.last_mut() {
                    Some(run) if picks[order[run.0]] == picks[i] => run.1 = at + 1,
                    _ => runs.push((at, at + 1)),
                }
            }
            (order, runs)
        };
        let enter = |c: &Cache, list: &[usize]| {
            let (order, runs) = by_expert(list);
            // one task per (expert, projection): all the tokens that picked it go through together
            let done = par_map(runs.len() * 2, |k| {
                let (from, to) = runs[k / 2];
                let part = c.get(key(picks[order[from]])).expect("expert announced").part(k % 2);
                let xs: Vec<&Q8K> = order[from..to].iter().map(|&i| &acts[i / used]).collect();
                part.mul_many(&xs, 0, part.rows())
            });
            let mut out: Vec<Vec<f32>> = vec![Vec::new(); list.len()];
            let place: Vec<usize> = order.iter().map(|i| list.binary_search(i).expect("choice from the list")).collect();
            for (run, pair) in runs.iter().zip(done.chunks_exact(2)) {
                let rows = pair[0].len() / (run.1 - run.0);
                for (n, at) in (run.0..run.1).enumerate() {
                    out[place[at]] = [&pair[0][n * rows..(n + 1) * rows], &pair[1][n * rows..(n + 1) * rows]].concat();
                }
            }
            out
        };
        // The return of the picks in `list` from their two input projections `ins` (gate then
        // up, end to end): combination, rounding, then the product, split into two halves of
        // rows to occupy all the threads.
        let back = |c: &Cache, list: &[usize], ins: &[Vec<f32>]| -> Vec<Vec<f32>> {
            let backs = par_map(list.len(), |k| {
                let (g, u) = ins[k].split_at(ins[k].len() / 2);
                let act: Vec<f32> = g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect();
                Q8K::of(&act)
            });
            // expert by expert, like the input; each product split into two halves of rows
            let (order, runs) = by_expert(list);
            let place: Vec<usize> = order.iter().map(|i| list.binary_search(i).expect("choice from the list")).collect();
            let done = par_map(runs.len() * 2, |k| {
                let (from, to) = runs[k / 2];
                let part = c.get(key(picks[order[from]])).expect("expert announced").part(2);
                let half = part.rows() / 2;
                let xs: Vec<&Q8K> = place[from..to].iter().map(|&p| &backs[p]).collect();
                part.mul_many(&xs, k % 2 * half, if k % 2 == 0 { half } else { part.rows() })
            });
            let mut out: Vec<Vec<f32>> = vec![Vec::new(); list.len()];
            for (run, pair) in runs.iter().zip(done.chunks_exact(2)) {
                let (first, second) = (pair[0].len() / (run.1 - run.0), pair[1].len() / (run.1 - run.0));
                for (n, at) in (run.0..run.1).enumerate() {
                    out[place[at]] = [&pair[0][n * first..(n + 1) * first], &pair[1][n * second..(n + 1) * second]].concat();
                }
            }
            out
        };
        // The shared expert, scaled by a gate: a single value per token.
        let shared = |tr: &mut Trace| -> io::Result<Vec<f32>> {
            let mut sg = self.mat(&name("ffn_gate_shexp"))?.mul(x);
            tr.put("ffn_gate", il, &mut sg);
            let mut su = self.mat(&name("ffn_up_shexp"))?.mul(x);
            tr.put("ffn_up", il, &mut su);
            let mut sa: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| silu(g) * u).collect();
            tr.put("ffn_swiglu", il, &mut sa);
            let mut shared = self.mat(&name("ffn_down_shexp"))?.mul(&sa);
            tr.put("ffn_shexp", il, &mut shared);
            let mut dose = self.mat(&name("ffn_gate_inp_shexp"))?.mul(x);
            tr.put("shared_expert_gate", il, &mut dose);
            dose.iter_mut().for_each(|g| *g = sigmoid(*g));
            tr.put("shared_expert_gate_sigmoid", il, &mut dose);
            shared.chunks_exact_mut(n).zip(&dose).for_each(|(s, &g)| s.iter_mut().for_each(|v| *v *= g));
            tr.put("ffn_shexp_gated", il, &mut shared);
            Ok(shared)
        };
        // The missing experts are read from the SSD while the ones already present are computed, along with
        // the shared expert (unless the trace of the computation is kept: it wants its values in order).
        let here: Vec<usize> = (0..picks.len()).filter(|&i| cache.get(key(picks[i])).is_some()).collect();
        lap("experts: rounding the activations", &mut clock);
        let mut misses = misses;
        let mut pieces = Vec::new();
        let planned = misses.iter_mut().try_for_each(|m| self.store.expert(il, m.key as usize - il * n_exp, &mut m.expert, &mut pieces));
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
        if let (Some(a), true) = (ahead, to_read > 0) {
            a.hold();
        }
        let (early, shared_early, early_down) = crate::threads::aside(to_read, &fetch, |pending| {
            // The reads this layer waits for have left: those of the next layer's guess can follow.
            if let Some(a) = ahead {
                self.read_ahead(a, &mut cache, il + 1, guess);
            }
            let early = timed(|| "experts: input (2 Q4_K products per choice)".into(), || enter(&cache, &here));
            let shared_early = if tr.off { Some(shared(tr)) } else { None };
            // The return of the experts already present does not wait for the missing ones: it is computed here too.
            let early_down = if tr.off { timed(|| "experts: output (1 Q4_K product per choice)".into(), || back(&cache, &here, &early)) } else { Vec::new() };
            waiting = Instant::now();
            // While the SSD is still reading, the computation has nothing left to do and memory is free:
            // we bring the matrices at the start of the next layer closer to the cores.
            if tr.off && pending() {
                let mut done = 0;
                'warm: for m in self.next_mats(il).unwrap_or_default() {
                    for step in 0..m.touch_steps() {
                        if !pending() || done >= WARM_MOST {
                            break 'warm;
                        }
                        done += m.touch(step);
                    }
                }
            }
            (early, shared_early, early_down)
        });
        let waited = waiting.elapsed().as_secs_f64();
        if let Some(a) = ahead {
            a.release();
        }
        drop(pieces);
        lap("experts: SSD read, input of those present, shared expert", &mut clock);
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
        // The experts of this layer that were being read ahead: they are waited for here.
        if let (Some(a), false) = (ahead, awaited.is_empty()) {
            let start = Instant::now();
            a.wait_for(&mut cache, &awaited);
            cache.stats.wait_s += start.elapsed().as_secs_f64();
            cache.stats.ahead_wait_s += start.elapsed().as_secs_f64();
            if awaited.iter().any(|&k| cache.get(k).is_none()) {
                return Err(io::Error::other("an expert read ahead could not be read"));
            }
        }
        let late: Vec<usize> = (0..picks.len()).filter(|i| here.binary_search(i).is_err()).collect();
        let late_done = timed(|| "experts: input (2 Q4_K products per choice)".into(), || enter(&cache, &late));
        // Without the trace, the return of the missing ones follows immediately and each pick returns to its place.
        let quick = if tr.off {
            let late_down = timed(|| "experts: output (1 Q4_K product per choice)".into(), || back(&cache, &late, &late_done));
            let mut by_pick: Vec<Vec<f32>> = vec![Vec::new(); picks.len()];
            for (i, v) in here.iter().zip(early_down).chain(late.iter().zip(late_down)) {
                by_pick[*i] = v;
            }
            Some(by_pick.concat())
        } else {
            None
        };
        // With the trace, we keep the original path: it wants each value in order.
        let mut down = match quick {
            Some(done) => done,
            None => {
                let mut by_pick: Vec<Vec<f32>> = vec![Vec::new(); picks.len()];
                for (i, v) in here.iter().zip(early).chain(late.iter().zip(late_done)) {
                    by_pick[*i] = v;
                }
                let both = by_pick.concat();
                let n_ff = both.len() / (2 * picks.len());
                let (mut gate, mut up) = (Vec::with_capacity(both.len() / 2), Vec::with_capacity(both.len() / 2));
                for pair in both.chunks_exact(2 * n_ff) {
                    gate.extend_from_slice(&pair[..n_ff]);
                    up.extend_from_slice(&pair[n_ff..]);
                }
                tr.put("ffn_moe_gate", il, &mut gate);
                tr.put("ffn_moe_up", il, &mut up);
                let mut act = gate;
                each(&mut act, |i, g| silu(g) * up[i]);
                tr.put("ffn_moe_swiglu", il, &mut act);
                lap("experts: input of those missing, combination", &mut clock);
                let down = timed(
                    || "experts: output (1 Q4_K product per choice)".into(),
                    || {
                        // the return of each pick, split into two halves of rows to occupy all the threads
                        let backs = par_map(picks.len(), |i| Q8K::of(&act[i * n_ff..(i + 1) * n_ff]));
                        par(picks.len() * 2, |k| {
                            let part = cache.get(key(picks[k / 2])).expect("expert announced").part(2);
                            let half = part.rows() / 2;
                            part.mul(&backs[k / 2], k % 2 * half, if k % 2 == 0 { half } else { part.rows() })
                        })
                    },
                );
                down
            }
        };
        drop(cache);
        lap("experts: output", &mut clock);
        tr.put("ffn_moe_down", il, &mut down);
        each_chunk(&mut down, n, |i, d| d.iter_mut().for_each(|v| *v *= weights[i]));
        tr.put("ffn_moe_weighted", il, &mut down);
        let mut out = vec![0f32; x.len()];
        each_chunk(&mut out, n, |t, o| {
            for e in down[t * n * used..(t + 1) * n * used].chunks_exact(n) {
                o.iter_mut().zip(e).for_each(|(o, &v)| *o += v);
            }
        });
        tr.put("ffn_moe_out", il, &mut out);
        lap("experts: weighted sum", &mut clock);

        let shared = match shared_early {
            Some(done) => done?,
            None => shared(tr)?,
        };
        out.iter_mut().zip(&shared).for_each(|(o, &s)| *o += s);
        lap("experts: shared expert", &mut clock);
        tr.put("ffn_out", il, &mut out);
        Ok(out)
    }

    /// The experts of layer `il` computed on the graphics card (`gpu::load_experts`), for the picks
    /// and the weights the router gave: the same products as in `ffn`, hence the same bits, in
    /// two round trips (the two input projections of every pick, then their output projection).
    /// The three matrices of the shared expert of layer `il`.
    fn shexp(&self, il: usize) -> io::Result<[Arc<Mat>; 3]> {
        let name = |what: &str| format!("blk.{il}.{what}.weight");
        Ok([self.mat(&name("ffn_gate_shexp"))?, self.mat(&name("ffn_up_shexp"))?, self.mat(&name("ffn_down_shexp"))?])
    }

    /// Starts the experts half of one token on the card (`gpu::experts_begin`). None: the card
    /// cannot take this layer whole.
    fn ffn_begin(&self, x: &[f32], il: usize) -> io::Result<Option<u64>> {
        let [g, u, d] = self.shexp(il)?;
        let (Some(g), Some(u), Some(d)) = (g.dense(), u.dense(), d.dense()) else { return Ok(None) };
        crate::gpu::experts_begin(il, x, [g, u, d], self.n_expert_used)
    }

    /// Ends what `ffn_begin` started, now that the router has picked.
    fn ffn_finish(&self, begun: u64, x: &[f32], il: usize, picks: &[usize], weights: &[f32]) -> io::Result<Option<Vec<f32>>> {
        let [g, u, d] = self.shexp(il)?;
        let (Some(g), Some(u), Some(d)) = (g.dense(), u.dense(), d.dense()) else { return Ok(None) };
        let dose = sigmoid(self.mat(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?.mul(x)[0]);
        crate::gpu::experts_finish(begun, il, x.len(), [g, u, d], picks, weights, dose)
    }

    fn ffn_card(&self, x: &[f32], il: usize, picks: &[usize], weights: &[f32], tr: &mut Trace) -> io::Result<Vec<f32>> {
        let (n, used) = (self.n_embd, self.n_expert_used);
        let n_tok = x.len() / n;
        let mut clock = Instant::now();
        let acts = if n_tok == 1 { vec![Q8K::of(x)] } else { par_map(n_tok, |t| Q8K::of(&x[t * n..(t + 1) * n])) };
        lap("experts: rounding the activations", &mut clock);
        let (gate, up) = crate::gpu::expert_in(il, picks, used, &acts)?;
        lap("experts: input on the card", &mut clock);
        let n_ff = gate.len() / picks.len();
        let backs = par_map(picks.len(), |i| {
            let (g, u) = (&gate[i * n_ff..(i + 1) * n_ff], &up[i * n_ff..(i + 1) * n_ff]);
            let act: Vec<f32> = g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect();
            Q8K::of(&act)
        });
        lap("experts: combination", &mut clock);
        let mut down = crate::gpu::expert_out(il, picks, &backs)?;
        lap("experts: output on the card", &mut clock);
        each_chunk(&mut down, n, |i, d| d.iter_mut().for_each(|v| *v *= weights[i]));
        let mut out = vec![0f32; x.len()];
        each_chunk(&mut out, n, |t, o| {
            for e in down[t * n * used..(t + 1) * n * used].chunks_exact(n) {
                o.iter_mut().zip(e).for_each(|(o, &v)| *o += v);
            }
        });
        lap("experts: weighted sum", &mut clock);
        let shared = self.shared_expert(x, il, tr)?;
        out.iter_mut().zip(&shared).for_each(|(o, &s)| *o += s);
        lap("experts: shared expert", &mut clock);
        Ok(out)
    }

    /// The shared expert of layer `il`, scaled by its gate (one value per token): as in `ffn`.
    fn shared_expert(&self, x: &[f32], il: usize, tr: &mut Trace) -> io::Result<Vec<f32>> {
        let n = self.n_embd;
        let name = |what: &str| format!("blk.{il}.{what}.weight");
        let mut sg = self.mat(&name("ffn_gate_shexp"))?.mul(x);
        tr.put("ffn_gate", il, &mut sg);
        let mut su = self.mat(&name("ffn_up_shexp"))?.mul(x);
        tr.put("ffn_up", il, &mut su);
        let mut sa: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| silu(g) * u).collect();
        tr.put("ffn_swiglu", il, &mut sa);
        let mut shared = self.mat(&name("ffn_down_shexp"))?.mul(&sa);
        tr.put("ffn_shexp", il, &mut shared);
        let mut dose = self.mat(&name("ffn_gate_inp_shexp"))?.mul(x);
        tr.put("shared_expert_gate", il, &mut dose);
        dose.iter_mut().for_each(|g| *g = sigmoid(*g));
        tr.put("shared_expert_gate_sigmoid", il, &mut dose);
        shared.chunks_exact_mut(n).zip(&dose).for_each(|(s, &g)| s.iter_mut().for_each(|v| *v *= g));
        tr.put("ffn_shexp_gated", il, &mut shared);
        Ok(shared)
    }

    /// The "experts" half of a layer: stream mixing, experts, redistribution.
    pub fn layer_ffn(&self, res: &mut [f32], il: usize, tr: &mut Trace) -> io::Result<()> {
        let guess = if tr.off { timed(|| "experts: guess of the next layer".into(), || self.guess_next(res, il + 1))? } else { Vec::new() };
        let (mixed, inject) = timed(|| "block: stream mixing".into(), || self.hc_mix(res, il, "ffn", tr))?;
        let out = timed(|| "block: experts".into(), || self.ffn(&mixed, il, tr, &guess))?;
        timed(|| "block: redistribution".into(), || self.hc_combine(res, &out, &inject, il, "l_last", tr));
        Ok(())
    }

    /// Injection of the Engram table into the residual (`build_ple`). `emb`: "ple_embd".
    ///
    /// One gate per stream, derived from the agreement between the residual and a key read from the table,
    /// scales a value read from the same table; a convolution over the previous tokens
    /// (every third token, four steps back) completes it.
    pub fn ple(&self, res: &mut [f32], emb: &[f32], il: usize, st: &mut LayerState, tr: &mut Trace) -> io::Result<()> {
        let (n, hc) = (self.n_embd, self.n_hc);
        let width = n * hc;
        let name = |what: &str| format!("blk.{il}.ple_{what}.weight");
        // per-stream normalization, weighted
        let grouped = |v: &mut [f32], what: &str| -> io::Result<()> {
            rms_norm(v, n, self.eps);
            let w = self.vec(&name(what))?;
            v.chunks_exact_mut(width).for_each(|tok| tok.iter_mut().zip(w.iter()).for_each(|(a, g)| *a *= g));
            Ok(())
        };
        let mut key = self.mat(&name("key"))?.mul(emb);
        let value = self.mat(&name("value"))?.mul(emb);
        grouped(&mut key, "norm_key")?;
        let mut query = res.to_vec();
        grouped(&mut query, "norm_query")?;

        let scale = 1.0 / (n as f32).sqrt();
        let mut gate: Vec<f32> = key
            .chunks_exact(n)
            .zip(query.chunks_exact(n))
            .map(|(k, q)| {
                let s = k.iter().zip(q).map(|(&a, &b)| (a * b) as f64).sum::<f64>() as f32 * scale;
                // signed square root, then a gate between 0 and 1
                let sign = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
                sigmoid(sign * s.abs().max(1e-6).sqrt())
            })
            .collect();
        tr.put("ple_gate", il, &mut gate);
        let mut gated = Vec::with_capacity(res.len());
        for (v, g) in value.chunks_exact(n).zip(gate.chunks_exact(hc)) {
            g.iter().for_each(|&g| gated.extend(v.iter().map(|&x| x * g)));
        }
        tr.put("ple_gated_value", il, &mut gated);

        let mut norm = gated.clone();
        grouped(&mut norm, "norm_conv")?;
        let w = self.vec(&name("conv1d"))?;
        let (kern, dil) = (w.len() / width, self.engram.ngram);
        // `past`: the inputs of the tokens already read (9 at most), then those of the new ones.
        let hist = st.ple.len() / width;
        let mut past = std::mem::take(&mut st.ple);
        past.extend_from_slice(&norm);
        if st.trial {
            st.undo.n = norm.len() / width;
            st.undo.ple.clone_from(&past);
            (st.undo.ple_row, st.undo.ple_keep) = (width, (kern - 1) * dil);
        }
        let mut conv = vec![0f32; res.len()];
        for (t, out) in conv.chunks_exact_mut(width).enumerate() {
            for (c, o) in out.iter_mut().enumerate() {
                let mut sum = 0f32;
                for k in 0..kern {
                    let back = (kern - 1 - k) * dil; // before the start of the text: zero
                    if hist + t >= back {
                        sum += w[c * kern + k] * past[(hist + t - back) * width + c];
                    }
                }
                *o = silu(sum);
            }
        }
        st.ple = past[past.len().saturating_sub((kern - 1) * dil * width)..].to_vec();
        tr.put("ple_conv_out", il, &mut conv);
        res.iter_mut().zip(gated.iter().zip(&conv)).for_each(|(r, (&g, &c))| *r += g + c);
        Ok(())
    }

    /// The matrices the computation will use right after the experts of layer `il`, in
    /// order: the stream mixing and attention of the next layer, or the model's output.
    fn next_mats(&self, il: usize) -> io::Result<Vec<Arc<Mat>>> {
        let l = il + 1;
        if l > self.n_layer {
            return Ok(Vec::new()); // the MTP module's layer has no next layer
        }
        let mix = |prefix: String| {
            let with_inject = self.store.tensor(&format!("{prefix}_down_inject.weight")).is_ok();
            [format!("{prefix}_down{}.weight", if with_inject { "_inject" } else { "" }), format!("{prefix}_up.weight")]
        };
        let names: Vec<String> = if l == self.n_layer {
            mix("output_hc".into()).into_iter().chain(["output.weight".into()]).collect()
        } else if self.attn.recurrent[l] {
            mix(format!("blk.{l}.hc_attn")).into_iter().chain(["attn_qkv_gate", "ssm_out"].map(|w| format!("blk.{l}.{w}.weight"))).collect()
        } else {
            let attn = ["indexer.k_proj", "indexer.q_proj", "attn_q", "attn_v", "attn_k", "attn_output"];
            mix(format!("blk.{l}.hc_attn")).into_iter().chain(attn.map(|w| format!("blk.{l}.{w}.weight"))).collect()
        };
        names.iter().map(|name| self.mat(name)).collect()
    }

    /// Number of experts guessed per token for the next layer (`--lookahead`); 0: no reading ahead.
    fn lookahead(&self) -> usize {
        if self.whole || crate::gpu::has_experts(0) { 0 } else { LOOKAHEAD.load(std::sync::atomic::Ordering::Relaxed) }
    }

    /// The threads that read ahead, if the option is on.
    fn ahead(&self) -> Option<&Ahead> {
        if self.lookahead() == 0 {
            return None;
        }
        self.ahead
.get_or_init(|| self.store.reader(AHEAD_LANES).ok().map(|disk| Ahead::start(disk, AHEAD_LANES))).as_ref()
    }

    /// Guesses the experts layer `l` will pick, from the residual `res` of the layer before it,
    /// taken before its experts: the keys of the `--lookahead` likeliest per token. It is the
    /// router of layer `l` on a stream mixed like `hc_mix_at` does, except that the gates are
    /// not computed: the running mean of those the layer gave the previous tokens stands in
    /// for them. Measured on December 20: 73 % of these guesses are asked for by the layer,
    /// 75 % with the real gates, which cost two more products per guess.
    fn guess_next(&self, res: &[f32], l: usize) -> io::Result<Vec<u32>> {
        let (n, hc) = (self.n_embd, self.n_hc);
        let width = self.lookahead();
        if width == 0 || l >= self.n_layer || res.len() > AHEAD_TOKENS * n * hc {
            return Ok(Vec::new());
        }
        let gamma = self.vec(&format!("blk.{l}.hc_ffn_norm.weight"))?;
        let mut mixed = Vec::with_capacity(res.len() / hc);
        {
            let gates = self.gates.lock().unwrap();
            let Some(mean) = gates.get(l).filter(|m| !m.is_empty()) else { return Ok(Vec::new()) };
            let mut xn = res.to_vec();
            rms_norm(&mut xn, n, self.eps);
            for tok in xn.chunks_exact(n * hc) {
                mixed.extend((0..n).map(|e| (0..hc).fold(0f32, |acc, s| acc + tok[s * n + e] * gamma[s * n + e] * mean[s * n + e]) * (1.0 / hc as f32)));
            }
        }
        let scores = self.mat(&format!("blk.{l}.ffn_gate_inp.weight"))?.mul(&mixed);
        let n_exp = scores.len() / (mixed.len() / n);
        let mut keys = Vec::new();
        for p in scores.chunks_exact(n_exp) {
            keys.extend(best((0..n_exp).collect(), width, |e| p[e]).iter().map(|&e| (l * n_exp + e) as u32));
        }
        keys.sort_unstable();
        keys.dedup();
        Ok(keys)
    }

    /// Has the experts of layer `l` in `keys` (a guess) read ahead, those missing from the
    /// cache. A wrong guess costs a read and, for a moment, a slot of the cache; it changes no
    /// result.
    fn read_ahead(&self, a: &Ahead, cache: &mut Cache, l: usize, keys: &[u32]) {
        let n_exp = self.n_expert as usize;
        let mut jobs = Vec::new();
        for mut miss in cache.reserve(keys) {
            match self.store.expert_spans(l, miss.key as usize - l * n_exp, &mut miss.expert) {
                Ok(spans) => jobs.push(Job { miss, spans }),
                Err(_) => cache.land(miss, false),
            }
        }
        a.send(jobs);
    }

    /// A whole layer, from its input residual to its output residual ("l_last").
    pub fn layer(&self, res: &mut [f32], ple: &[f32], il: usize, st: &mut LayerState, tr: &mut Trace) -> io::Result<()> {
        if self.engram.layers.contains(&il) {
            self.ple(res, ple, il, st, tr)?;
        }
        self.timed(0, || self.layer_attn(res, il, st, tr))?;
        self.timed(1, || self.layer_ffn(res, il, tr))
    }

    /// Reads `tokens` after what `mem` has already read, through the 40 layers. Returns
    /// "result_norm" for these tokens [n_embd × tokens]; the last one's stays in `mem.last`.
    pub fn read(&self, mem: &mut Memory, tokens: &[u32], progress: impl Fn(usize)) -> io::Result<Vec<f32>> {
        let mut tr = Trace::quiet();
        mem.layers.resize(self.n_layer + self.mtp.is_some() as usize, LayerState::default());
        mem.tokens.extend_from_slice(tokens);
        // A token's Engram rows depend on its two predecessors, so they are supplied again.
        let per = (self.engram.ngram - 1) * self.engram.heads_per_ngram;
        let from = mem.tokens.len() - (tokens.len() + self.engram.ngram - 1).min(mem.tokens.len());
        let rows = self.engram_rows(&mem.tokens[from..]);
        let ple = self.store.rows("per_layer_token_embd.weight", &rows[rows.len() - tokens.len() * per..])?;
        let mut res = self.hc_init(&self.input_embed(tokens)?);
        for il in 0..self.n_layer {
            self.layer(&mut res, &ple, il, &mut mem.layers[il], &mut tr)?;
            progress(il);
        }
        self.mtp_follow(mem, &res, tokens)?;
        let h = self.head(&res, &mut tr)?;
        mem.last = h[h.len() - self.n_embd..].to_vec();
        Ok(h)
    }

    /// Scores of all vocabulary tokens for what follows a "result_norm".
    /// Reads a long run of tokens layer by layer: all tokens go through layer 0, then
    /// layer 1, and so on. Within each layer they advance in chunks of `step`, in
    /// order, and the layer's state is updated as when reading chunk by chunk: the
    /// result is the same bit for bit. But each layer is visited only once, and its
    /// experts are requested from the SSD once per prompt instead of once per chunk.
    ///
    /// `cuts`: positions in `tokens` (counts of tokens read, ascending) where the read records
    /// the memory state by calling `note`, layer after layer: it is, bit for bit, the state
    /// that a read stopped there would have left.
    pub fn read_layers(&self, mem: &mut Memory, tokens: &[u32], step: usize, cuts: &[usize], note: &mut dyn FnMut(Note)) -> io::Result<()> {
        if tokens.len() <= step && cuts.is_empty() {
            return self.read(mem, tokens, |_| {}).map(|_| ());
        }
        let mut tr = Trace::quiet();
        mem.layers.resize(self.n_layer + self.mtp.is_some() as usize, LayerState::default());
        mem.tokens.extend_from_slice(tokens);
        let per = (self.engram.ngram - 1) * self.engram.heads_per_ngram;
        let from = mem.tokens.len() - (tokens.len() + self.engram.ngram - 1).min(mem.tokens.len());
        let rows = self.engram_rows(&mem.tokens[from..]);
        let ple = self.store.rows("per_layer_token_embd.weight", &rows[rows.len() - tokens.len() * per..])?;
        let mut res = self.hc_init(&self.input_embed(tokens)?);
        let (one, ple_one) = (res.len() / tokens.len(), ple.len() / tokens.len());
        // the chunk bounds: every `step` tokens, and at each cut
        let mut bounds: Vec<usize> = (step..tokens.len()).step_by(step).chain(cuts.iter().copied()).chain([tokens.len()]).collect();
        bounds.sort_unstable();
        bounds.dedup();
        for il in 0..self.n_layer {
            let mut from = 0;
            for &to in &bounds {
                self.layer(&mut res[from * one..to * one], &ple[from * ple_one..to * ple_one], il, &mut mem.layers[il], &mut tr)?;
                if cuts.contains(&to) {
                    note(Note::Layer(to, il, &mem.layers[il]));
                }
                from = to;
            }
        }
        // the MTP module follows, cut after cut; only the last token is used to generate the continuation
        let mut from = 0;
        for &to in bounds.iter().filter(|&&b| b == tokens.len() || cuts.contains(&b)) {
            self.mtp_follow(mem, &res[from * one..to * one], &tokens[from..to])?;
            mem.last = self.head(&res[(to - 1) * one..to * one], &mut tr)?;
            from = to;
            if cuts.contains(&to) {
                if let Some(il) = self.mtp {
                    note(Note::Layer(to, il, &mem.layers[il]));
                }
                note(Note::End(to, &mem.h, &mem.wait, &mem.last));
            }
        }
        Ok(())
    }

    /// The MTP module block (llama.cpp's `graph_mtp`) for consecutive positions. At
    /// each position it receives the trunk residual `h` [n_embd × n_hc] and the token `next` that follows
    /// that position; it has its own attention over the positions already seen (`st`). Returns its
    /// output residual: the output (`mtp_head`) derives the token after that from it, and it serves as `h` for the
    /// next position when drafts are chained.
    pub fn mtp_block(&self, st: &mut LayerState, next: &[u32], h: &[f32]) -> io::Result<Vec<f32>> {
        let il = self.mtp.ok_or_else(|| bad("MTP module missing: option --mtp <file>"))?;
        let (n, hc) = (self.n_embd, self.n_hc);
        let name = |what: &str| format!("blk.{il}.nextn.{what}.weight");
        // The next token and the residual, each normalized its own way: the residual as a whole.
        let mut e = self.input_embed(next)?;
        rms_norm(&mut e, n, self.eps);
        let gamma = self.vec(&name("enorm"))?;
        e.iter_mut().enumerate().for_each(|(i, v)| *v *= gamma[i % n]);
        let mut hn = h.to_vec();
        rms_norm(&mut hn, n * hc, self.eps);
        let gamma = self.vec(&name("hnorm"))?;
        hn.iter_mut().enumerate().for_each(|(i, v)| *v *= gamma[i % (n * hc)]);
        // One projection per stream, from [token; stream] to the block's starting residual.
        let mut both = Vec::with_capacity(2 * hn.len());
        for (e, h) in e.chunks_exact(n).zip(hn.chunks_exact(n * hc)) {
            for stream in h.chunks_exact(n) {
                both.extend_from_slice(e);
                both.extend_from_slice(stream);
            }
        }
        let mut res = self.mat(&name("eh_proj"))?.mul(&both);
        self.layer(&mut res, &[], il, st, &mut Trace::quiet())?;
        Ok(res)
    }

    /// "result_norm" of the MTP module from its block's residual: `logits` derives the scores from it.
    pub fn mtp_head(&self, res: &[f32]) -> io::Result<Vec<f32>> {
        let il = self.mtp.ok_or_else(|| bad("MTP module missing: option --mtp <file>"))?;
        Ok(self.hc_mix_at(res, &format!("blk.{il}.nextn.hc_head"), "", &mut Trace::quiet(), None)?.0)
    }

    /// The MTP module follows the trunk's read: each position passes it its residual with the token
    /// that follows it. `res`: the residuals of the tokens `tokens` just read. The last one
    /// waits for its next token in `mem.h`.
    fn mtp_follow(&self, mem: &mut Memory, res: &[f32], tokens: &[u32]) -> io::Result<()> {
        self.mtp_queue(mem, res, tokens);
        self.mtp_flush(mem, &[]).map(|_| ())
    }

    /// Queues the residuals `res` of the tokens `tokens` just read, without calling
    /// the module: they will go through at the next `mtp_flush`.
    fn mtp_queue(&self, mem: &mut Memory, res: &[f32], tokens: &[u32]) {
        if self.mtp.is_none() {
            return;
        }
        // with no residual waiting, the first token has no position before it
        let skip = mem.h.is_empty() as usize;
        mem.wait.extend_from_slice(&tokens[skip..]);
        mem.h.extend_from_slice(res);
    }

    /// Passes through the MTP module the waiting positions whose next token is known, then the
    /// last one if `next` gives its next token. Returns the block's residual at the last position
    /// passed (empty if nothing is passed).
    fn mtp_flush(&self, mem: &mut Memory, next: &[u32]) -> io::Result<Vec<f32>> {
        let Some(il) = self.mtp else { return Ok(Vec::new()) };
        let wide = self.n_embd * self.n_hc;
        let mut tokens = std::mem::take(&mut mem.wait);
        tokens.extend_from_slice(next);
        let h = std::mem::take(&mut mem.h);
        let mut out = Vec::new();
        for (h, next) in h.chunks(wide * 128).zip(tokens.chunks(128)) {
            out = self.mtp_block(&mut mem.layers[il], next, h)?;
        }
        mem.h = h[tokens.len() * wide..].to_vec();
        out.drain(..out.len().saturating_sub(wide));
        Ok(out)
    }

    /// Reads `tokens` like `read`, but as a trial: `keep` will then say how many of these tokens remain.
    /// Used to verify in a single pass a certain token followed by tokens proposed by the MTP module. Returns
    /// "result_norm" of each token.
    pub fn read_trial(&self, mem: &mut Memory, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let mut tr = Trace::quiet();
        mem.layers.resize(self.n_layer + self.mtp.is_some() as usize, LayerState::default());
        mem.tokens.extend_from_slice(tokens);
        let per = (self.engram.ngram - 1) * self.engram.heads_per_ngram;
        let from = mem.tokens.len() - (tokens.len() + self.engram.ngram - 1).min(mem.tokens.len());
        let rows = self.engram_rows(&mem.tokens[from..]);
        let ple = self.store.rows("per_layer_token_embd.weight", &rows[rows.len() - tokens.len() * per..])?;
        let mut res = self.hc_init(&self.input_embed(tokens)?);
        for il in 0..self.n_layer {
            mem.layers[il].trial = tokens.len() > 1;
            let done = self.layer(&mut res, &ple, il, &mut mem.layers[il], &mut tr);
            mem.layers[il].trial = false;
            done?;
        }
        let norms = self.head(&res, &mut tr)?;
        mem.trial = (tokens.to_vec(), res, norms.clone());
        Ok(norms)
    }

    /// After `read_trial`: keeps the first `kept` tokens of the chunk (at least one) and removes the
    /// others. The MTP module forgets its chained drafts and receives the kept positions.
    pub fn keep(&self, mem: &mut Memory, kept: usize) -> io::Result<()> {
        let (tokens, res, norms) = std::mem::take(&mut mem.trial);
        let gone = tokens.len() - kept;
        if gone > 0 {
            mem.layers[..self.n_layer].iter_mut().for_each(|c| c.rewind(kept));
            mem.tokens.truncate(mem.tokens.len() - gone);
        }
        if let (Some(il), Some((kv, blocks, open))) = (self.mtp, mem.mark.take()) {
            let st = &mut mem.layers[il];
            st.k.truncate(kv);
            st.v.truncate(kv);
            st.blocks.truncate(blocks);
            st.open = open;
        }
        mem.last = norms[(kept - 1) * self.n_embd..kept * self.n_embd].to_vec();
        // the kept positions wait for the next draft (`draft`): a single call of the
        // module for them and for it. With no draft coming, they go through in chunks.
        self.mtp_queue(mem, &res[..kept * self.n_embd * self.n_hc], &tokens[..kept]);
        if mem.wait.len() >= 32 {
            self.mtp_flush(mem, &[])?;
        }
        Ok(())
    }

    /// Chains a draft: the MTP module receives its own residual `h` and the token `next`
    /// it has just proposed, and returns the residual from which the next draft comes. These
    /// positions are only bets: `keep` removes them from its memory.
    pub fn draft_more(&self, mem: &mut Memory, next: u32, h: &[f32]) -> io::Result<Vec<f32>> {
        let il = self.mtp.ok_or_else(|| bad("MTP module missing: option --mtp <file>"))?;
        let st = &mut mem.layers[il];
        if mem.mark.is_none() {
            mem.mark = Some((st.k.len(), st.blocks.len(), st.open.clone()));
        }
        self.mtp_block(st, &[next], h)
    }

    /// The token `next` has just been chosen and is not yet read: passes the waiting position
    /// to the MTP module and returns its block's residual, from which a draft for the token
    /// after that comes. The trunk's read of `next` will not pass it again.
    pub fn draft(&self, mem: &mut Memory, next: u32) -> io::Result<Vec<f32>> {
        self.mtp.ok_or_else(|| bad("MTP module missing: option --mtp <file>"))?;
        if mem.h.is_empty() {
            return Err(bad("MTP module: no pending position"));
        }
        self.mtp_flush(mem, &[next])
    }

    /// The tokens an MTP module draft can sample, and their scores, without reading the whole
    /// output table: a sketch (the signs of the weights, 64 MB) gives an approximate score to
    /// each token, and only the `SHORT` best placed receive their true score, the same as with
    /// `logits`. Returns their ids, in ascending order, and these scores. A missed draft does not
    /// change the text, it only costs a verification.
    pub fn shortlist(&self, h: &[f32]) -> io::Result<(Vec<u32>, Vec<f32>)> {
        let keep = SHORT.load(std::sync::atomic::Ordering::Relaxed);
        if keep == 0 {
            let notes = self.logits(h)?;
            return Ok(((0..notes.len() as u32).collect(), notes));
        }
        self.timed(2, || {
            let out = self.mat("output.weight")?;
            let (bits, norms) = self.sketch.get_or_init(|| out.sketch());
            let words = self.n_embd / 64;
            // The activations in three size groups: the largest quarter, the next quarter,
            // the rest; each group counts for its mean size.
            let mut sizes: Vec<f32> = h.iter().map(|a| a.abs()).collect();
            sizes.sort_unstable_by(|a, b| b.total_cmp(a));
            let cuts = [sizes[h.len() / 4], sizes[h.len() / 2]];
            let group = |a: f32| if a.abs() >= cuts[0] { 0 } else if a.abs() >= cuts[1] { 1 } else { 2 };
            let (mut masks, mut sign) = (vec![0u64; 3 * words], vec![0u64; words]);
            let (mut mean, mut count) = ([0f32; 3], [0f32; 3]);
            for (c, &a) in h.iter().enumerate() {
                let g = group(a);
                masks[g * words + c / 64] |= 1 << (c % 64);
                mean[g] += a.abs();
                count[g] += 1.0;
                if a < 0.0 {
                    sign[c / 64] |= 1 << (c % 64);
                }
            }
            (0..3).for_each(|g| mean[g] /= count[g].max(1.0));
            let all: f32 = (0..3).map(|g| mean[g] * count[g]).sum();
            // Approximate score of a row: its norm × the sum of the activations, counted positively
            // where the signs agree and negatively where they oppose. Each thread keeps
            // the best placed of its slice; the best placed overall are among them.
            let n_rows = norms.len();
            let keep = keep.min(n_rows);
            const STEP: usize = 8192;
            let fast = kernels::can_count() && words % 8 == 0;
            let first = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            let parts = par_map(n_rows.div_ceil(STEP), |c| {
                let mut rough: Vec<(f32, u32)> = (c * STEP..((c + 1) * STEP).min(n_rows))
                    .map(|r| {
                        let row = &bits[r * words..(r + 1) * words];
                        // SAFETY: `fast` says the CPU can count with 512-bit vectors.
                        let against = if fast { unsafe { kernels::against_fast(row, &sign, &masks) } } else { kernels::against(row, &sign, &masks) };
                        (norms[r] * (all - 2.0 * (0..3).map(|g| mean[g] * against[g] as f32).sum::<f32>()), r as u32)
                    })
                    .collect();
                if rough.len() > keep {
                    rough.select_nth_unstable_by(keep - 1, first);
                    rough.truncate(keep);
                }
                rough
            });
            let mut best: Vec<(f32, u32)> = parts.into_iter().flatten().collect();
            if best.len() > keep {
                best.select_nth_unstable_by(keep - 1, first);
                best.truncate(keep);
            }
            let mut ids: Vec<u32> = best.into_iter().map(|b| b.1).collect();
            ids.sort_unstable();
            let notes = out.mul_rows(h, &ids);
            Ok((ids, notes))
        })
    }

    pub fn logits(&self, h: &[f32]) -> io::Result<Vec<f32>> {
        self.timed(2, || Ok(self.mat("output.weight")?.mul(h)))
    }

    /// The whole model over a text read from the start, in chunks of `step` tokens (0: all
    /// at once). Returns, per position, the preferred token, its lead over the second, and — if the
    /// position has a next token — the logarithm of the probability given to that next token.
    pub fn run(&self, tokens: &[u32], step: usize, progress: impl Fn(usize, usize)) -> io::Result<Vec<(u32, f32, f32)>> {
        let mut mem = Memory::default();
        let mut h = Vec::with_capacity(tokens.len() * self.n_embd);
        for chunk in tokens.chunks(if step == 0 { tokens.len().max(1) } else { step }) {
            h.extend(self.read(&mut mem, chunk, |il| progress(mem_len(tokens, chunk), il))?);
        }
        self.output(&h, tokens)
    }

    /// The output: from "result_norm" [n_embd × tokens], per position, the preferred token,
    /// its lead over the second and the logarithm of the probability of the true next token.
    pub fn output(&self, h: &[f32], tokens: &[u32]) -> io::Result<Vec<(u32, f32, f32)>> {
        // The scores of all vocabulary tokens, position by position; only three numbers are kept.
        let out = self.mat("output.weight")?;
        let n = self.n_embd;
        // in chunks of 64 positions: the scores of the whole vocabulary weigh 1 MB per position
        let mut stats = Vec::with_capacity(tokens.len() * 3);
        for (c, chunk) in h.chunks(64 * n).enumerate() {
            stats.extend(output_stats(&out.mul(chunk), out.rows(), tokens, c * 64));
        }
        Ok(stats.chunks_exact(3).map(|s| (s[0] as u32, s[1], s[2])).collect())
    }

    /// The model's input: token table, Engram table, starting residual (returned).
    pub fn forward(&self, tokens: &[u32], tr: &mut Trace) -> io::Result<Vec<f32>> {
        let embed = self.input_embed(tokens)?;
        tr.vals.push(("model.input_embed".into(), embed.clone()));
        tr.vals.push(("ple_embd".into(), self.ple_embd(tokens)?));
        let res = self.hc_init(&embed);
        tr.vals.push(("hc_init".into(), res.clone()));
        Ok(res)
    }

    /// Engram table row indices for each token (16 per token).
    ///
    /// For each group size n (2, then 3), the token and its n−1 predecessors are mixed,
    /// then each head reduces this mix to a row of its zone.
    /// An end token (or the start of the text) cuts the context: everything
    /// before it is read as an end token.
    pub fn engram_rows(&self, tokens: &[u32]) -> Vec<u64> {
        let e = &self.engram;
        let mut rows = Vec::with_capacity(tokens.len() * (e.ngram - 1) * e.heads_per_ngram);
        let mut ctx = vec![0i64; e.ngram];
        for i in 0..tokens.len() {
            ctx[0] = tokens[i] as i64;
            let mut cut = false;
            for s in 1..e.ngram {
                let t = if cut || s > i { -1 } else { tokens[i - s] as i64 };
                cut = cut || t < 0 || t == e.eos;
                ctx[s] = if cut { e.eos } else { t };
            }
            for n in 2..=e.ngram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(e.multipliers[0]);
                for j in 1..n {
                    mixed ^= (ctx[j] as u64).wrapping_mul(e.multipliers[j]);
                }
                for g in 0..e.heads_per_ngram {
                    let h = (n - 2) * e.heads_per_ngram + g;
                    rows.push(mixed % e.head_sizes[h] + e.head_offsets[h]);
                }
            }
        }
        rows
    }

    /// "ple_embd": each token's Engram rows, laid end to end. [16 × 128 × tokens]
    pub fn ple_embd(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        self.store.rows("per_layer_token_embd.weight", &self.engram_rows(tokens))
    }
}

/// The three numbers of `Model::output` for the positions from `first`: `all` holds
/// their scores, `per` per position.
pub(crate) fn output_stats(all: &[f32], per: usize, tokens: &[u32], first: usize) -> Vec<f32> {
    par(all.len() / per, |i| {
        let t = first + i;
        let logits = &all[i * per..(i + 1) * per];
        let best = (0..logits.len()).fold(0, |b, j| if logits[j] > logits[b] { j } else { b });
        let second = logits.iter().enumerate().filter(|&(j, _)| j != best).fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
        let logp = tokens.get(t + 1).map_or(0.0, |&next| {
            let sum: f64 = logits.iter().map(|&v| ((v - logits[best]) as f64).exp()).sum();
            (logits[next as usize] - logits[best]) as f64 - sum.ln()
        });
        vec![best as f32, logits[best] - second, logp as f32]
    })
}

/// At most this many bytes of weights are brought closer to the cores during an SSD wait: enough to fit
/// in the processor's shared cache (32 MB on the reference machine) without evicting
/// what was just put there.
const WARM_MOST: usize = 24 << 20;

/// Changes the layout of the linear-attention memories (square matrices of side `d`):
/// from row by row to the kernel's packs of 16 rows (`to_packs`), or the reverse.
fn repack(mem: &[f32], d: usize, to_packs: bool) -> Vec<f32> {
    let mut out = vec![0f32; mem.len()];
    for (from, to) in mem.chunks_exact(d * d).zip(out.chunks_exact_mut(d * d)) {
        for j in 0..d {
            for c in 0..d {
                let (plain, packs) = (j * d + c, (j / PACK * d + c) * PACK + j % PACK);
                if to_packs { to[packs] = from[plain] } else { to[plain] = from[packs] }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number of tokens read at the end of a chunk is where the chunk ends in the text.
    #[test]
    fn a_chunk_knows_where_it_ends() {
        let tokens: Vec<u32> = (0..10).collect();
        assert_eq!(mem_len(&tokens, &tokens[2..5]), 5);
        assert_eq!(mem_len(&tokens, &tokens[..0]), 0);
        assert_eq!(mem_len(&tokens, &tokens[7..]), 10);
    }

    /// The memories of linear attention go to the kernel's packs of 16 rows and back unchanged,
    /// and a value lands where the kernel expects it.
    #[test]
    fn the_memories_change_layout_and_back() {
        let d = 32;
        let mem: Vec<f32> = (0..2 * d * d).map(|i| i as f32).collect();
        let packs = repack(&mem, d, true);
        assert_eq!(repack(&packs, d, false), mem);
        // second matrix, row 17, column 3: second pack, column 3, line 1
        assert_eq!(packs[d * d + (d + 3) * PACK + 1], mem[d * d + 17 * d + 3]);
        let mut sorted = packs.clone();
        sorted.sort_by(f32::total_cmp);
        assert_eq!(sorted, mem, "every value is kept, once");
    }
}
