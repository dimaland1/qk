//! `qk convert`: turns a Ming model as its authors publish it (safetensors shards, 16-bit floats)
//! into the single file this engine reads (GGUF layout).
//!
//! The dense tensors keep their name and their 16-bit floats. The experts of a layer, one
//! small tensor each in the source, are stacked into three tensors [inputs × outputs × experts]:
//! an expert is then one contiguous block on the SSD, which is what the expert cache reads.
//! They are rounded to 4 bits (Q4_0) unless `bf16` asks to keep them as they are.
//!
//! The voice of Ming (its `talker` directory) is converted too: the tensors of `model.safetensors`
//! keep their names, those of the sound decoder (`vae/model.safetensors`) get the prefix `vae.`,
//! and the vocabulary of its small language model (`llm/`) is written like the main one.
//!
//! The output is written in place, tensor by tensor, as the shards are read one after the
//! other: a shard can be converted alone, without the others being on the disk at that time.

use crate::calc::{par_map, q8_0, to_f16};
use crate::json::J;
use crate::weights::decode;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// A tensor of a source shard: where its bytes are.
struct Src {
    name: String,
    /// As written in the source: outputs first for a matrix.
    shape: Vec<u64>,
    dtype: String,
    file: usize,
    at: u64,
    len: u64,
}

/// A tensor of the output file.
struct Out {
    name: String,
    /// In file order: the first size varies fastest.
    dims: Vec<u64>,
    kind: u32,
    bytes: u64,
    /// Position from the start of the data area.
    offset: u64,
}

const BF16: u32 = 30;
const Q4_0: u32 = 2;
const Q8_0: u32 = 8;

/// The tensors a shard announces in its header.
fn shard(path: &Path, file: usize, into: &mut Vec<Src>) -> io::Result<()> {
    let mut f = File::open(path)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n);
    if n > 256 << 20 {
        return Err(bad(format!("{}: not a safetensors file", path.display())));
    }
    let mut text = vec![0u8; n as usize];
    f.read_exact(&mut text)?;
    let J::Obj(fields) = J::parse(std::str::from_utf8(&text).map_err(|_| bad("safetensors header: not UTF-8"))?)? else {
        return Err(bad("safetensors header: an object was expected"));
    };
    for (name, v) in fields.into_iter().filter(|(k, _)| k != "__metadata__") {
        let nums = |key: &str| -> Vec<u64> { v.get(key).arr().iter().filter_map(|x| x.num()).map(|x| x as u64).collect() };
        let (shape, span) = (nums("shape"), nums("data_offsets"));
        let dtype = v.get("dtype").str().unwrap_or_default().to_string();
        if span.len() != 2 || span[1] < span[0] {
            return Err(bad(format!("{name}: no position in its shard")));
        }
        into.push(Src { name, shape, dtype, file, at: 8 + n + span[0], len: span[1] - span[0] });
    }
    Ok(())
}

/// `model.layers.7.mlp.experts.12.up_proj.weight` → (7, 12, 1): layer, expert, which matrix.
fn expert_of(name: &str) -> Option<(usize, usize, usize)> {
    let p: Vec<&str> = name.split('.').collect();
    if p.len() != 8 || p[0] != "model" || p[1] != "layers" || p[3] != "mlp" || p[4] != "experts" || p[7] != "weight" {
        return None;
    }
    let part = ["gate_proj", "up_proj", "down_proj"].iter().position(|&w| w == p[6])?;
    Some((p[2].parse().ok()?, p[5].parse().ok()?, part))
}

/// Rounds floats to Q8_0 (`calc::q8_0`): per block of 32 weights, 34 bytes.
fn to_q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks_exact(32) {
        let (d, q) = q8_0(b.try_into().unwrap());
        out.extend(d.to_le_bytes());
        out.extend(q.map(|v| v as u8));
    }
    out
}

/// Rounds floats to Q4_0, as `quantize_row_q4_0` does: per block of 32 weights, the weight of
/// largest magnitude becomes −8 and gives the scale; the others are rounded to −8 … 7.
fn to_q4_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for b in x.chunks_exact(32) {
        let top = b.iter().fold(0f32, |m, &a| if a.abs() > m.abs() { a } else { m });
        let d = top / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend(to_f16(d).to_le_bytes());
        let q = |a: f32| ((a * id + 8.5) as i32).clamp(0, 15) as u8;
        out.extend((0..16).map(|j| q(b[j]) | q(b[j + 16]) << 4));
    }
    out
}

fn read_at(f: &File, mut at: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = f.seek_read(buf, at)?;
        if n == 0 {
            return Err(bad("unexpected end of a source shard"));
        }
        at += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

fn write_at(f: &File, mut at: u64, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = f.seek_write(buf, at)?;
        at += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

/// The file's key-value header, written as it goes.
#[derive(Default)]
struct Meta {
    raw: Vec<u8>,
    count: u64,
}

impl Meta {
    fn key(&mut self, key: &str, ty: u32) {
        text(&mut self.raw, key);
        self.raw.extend(ty.to_le_bytes());
        self.count += 1;
    }
    fn str(&mut self, key: &str, v: &str) {
        self.key(key, 8);
        text(&mut self.raw, v);
    }
    fn u32(&mut self, key: &str, v: u32) {
        self.key(key, 4);
        self.raw.extend(v.to_le_bytes());
    }
    fn f32(&mut self, key: &str, v: f32) {
        self.key(key, 6);
        self.raw.extend(v.to_le_bytes());
    }
    fn i32s(&mut self, key: &str, v: &[i32]) {
        self.key(key, 9);
        self.raw.extend(5u32.to_le_bytes());
        self.raw.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| self.raw.extend(x.to_le_bytes()));
    }
    fn strs(&mut self, key: &str, v: &[String]) {
        self.key(key, 9);
        self.raw.extend(8u32.to_le_bytes());
        self.raw.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| text(&mut self.raw, x));
    }
    fn f32s(&mut self, key: &str, v: &[f32]) {
        self.key(key, 9);
        self.raw.extend(6u32.to_le_bytes());
        self.raw.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| self.raw.extend(x.to_le_bytes()));
    }
}

fn text(raw: &mut Vec<u8>, s: &str) {
    raw.extend((s.len() as u64).to_le_bytes());
    raw.extend(s.as_bytes());
}

/// The model's settings (`config.json`), under the names this engine reads them by.
fn settings(config: &J, experts: &str) -> io::Result<Meta> {
    let (t, a) = (config.get("text_config"), config.get("audio_config"));
    let mut m = Meta::default();
    m.str("general.architecture", "ming");
    m.str("general.name", config.get("architectures").arr().first().and_then(J::str).unwrap_or("Ming"));
    m.str("ming.expert_format", experts);
    let int = |from: &J, key: &str| from.get(key).num().map(|v| v as u32);
    let need = |from: &J, key: &str| int(from, key).ok_or_else(|| bad(format!("config.json: {key} is missing")));
    for (name, key) in [
        ("block_count", "num_hidden_layers"),
        ("embedding_length", "hidden_size"),
        ("vocab_size", "vocab_size"),
        ("head_count", "num_attention_heads"),
        ("head_dim", "head_dim"),
        ("layer_group_size", "layer_group_size"),
        ("first_k_dense", "first_k_dense_replace"),
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_group_count", "n_group"),
        ("expert_group_used", "topk_group"),
        ("kv_lora_rank", "kv_lora_rank"),
        ("qk_nope_head_dim", "qk_nope_head_dim"),
        ("qk_rope_head_dim", "qk_rope_head_dim"),
        ("v_head_dim", "v_head_dim"),
        ("conv_kernel", "short_conv_kernel_size"),
        ("mtp_layers", "num_nextn_predict_layers"),
    ] {
        m.u32(&format!("ming.{name}"), need(t, key)?);
    }
    // absent in the big model: its queries are not compressed
    m.u32("ming.q_lora_rank", int(t, "q_lora_rank").unwrap_or(0));
    m.u32("ming.audio_token_id", need(config, "audio_token_id")?);
    for (name, key) in [("block_count", "n_audio_layer"), ("embedding_length", "n_audio_state"), ("head_count", "n_audio_head"), ("mel_count", "n_mels"), ("context_length", "n_audio_ctx")] {
        m.u32(&format!("ming.audio.{name}"), need(a, key)?);
    }
    let float = |key: &str| t.get(key).num().map(|v| v as f32).ok_or_else(|| bad(format!("config.json: {key} is missing")));
    m.f32("ming.expert_weights_scale", float("routed_scaling_factor")?);
    m.f32("ming.rope_theta", float("rope_theta")?);
    m.f32("ming.rms_eps", float("rms_norm_eps")?);
    m.f32("ming.kda_lower_bound", float("kda_lower_bound")?);
    // per layer, the bound put on the experts' activations; 0: none
    for (name, key) in [("expert_limits", "expert_swiglu_limit_list"), ("shared_expert_limits", "share_expert_swiglu_limit_list")] {
        let list: Vec<f32> = t.get(key).arr().iter().map(|v| v.num().unwrap_or(0.0) as f32).collect();
        m.f32s(&format!("ming.{name}"), &list);
    }
    Ok(m)
}

/// The vocabulary (`tokenizer.json`), under the names GGUF files give it: the tokens in the
/// order of their ids, their kind (1 ordinary, 3 control, 4 added but written like text), the
/// merges as "left right", and the two tokens that end a response.
fn vocabulary(dir: &Path, m: &mut Meta) -> io::Result<()> {
    vocabulary_as(dir, m, "ming.end_token_ids")
}

fn vocabulary_as(dir: &Path, m: &mut Meta, ends_key: &str) -> io::Result<()> {
    let t = J::parse(&std::fs::read_to_string(dir.join("tokenizer.json"))?)?;
    let model = t.get("model");
    if model.get("type").str() != Some("BPE") {
        return Err(bad("tokenizer.json: a BPE vocabulary was expected"));
    }
    let J::Obj(vocab) = model.get("vocab") else {
        return Err(bad("tokenizer.json: no vocabulary"));
    };
    let added = t.get("added_tokens").arr();
    let id_of = |v: &J| v.num().map(|x| x as usize).ok_or_else(|| bad("tokenizer.json: a token without an id"));
    let mut count = 0;
    for (_, id) in vocab {
        count = count.max(id_of(id)? + 1);
    }
    for a in added {
        count = count.max(id_of(a.get("id"))? + 1);
    }
    let (mut tokens, mut kinds) = (vec![String::new(); count], vec![1i32; count]);
    for (piece, id) in vocab {
        tokens[id_of(id)?] = piece.clone();
    }
    for a in added {
        let id = id_of(a.get("id"))?;
        tokens[id] = a.get("content").str().unwrap_or_default().to_string();
        kinds[id] = if matches!(a.get("special"), J::Bool(true)) { 3 } else { 4 };
    }
    let mut merges = Vec::new();
    for pair in model.get("merges").arr() {
        merges.push(match (pair.arr(), pair.str()) {
            ([l, r], _) => format!("{} {}", l.str().unwrap_or_default(), r.str().unwrap_or_default()),
            (_, Some(both)) => both.to_string(),
            _ => return Err(bad("tokenizer.json: a merge is neither a pair nor a text")),
        });
    }
    m.str("tokenizer.ggml.model", "gpt2");
    m.str("tokenizer.ggml.pre", "ming");
    m.strs("tokenizer.ggml.tokens", &tokens);
    m.i32s("tokenizer.ggml.token_type", &kinds);
    m.strs("tokenizer.ggml.merges", &merges);
    let ends = J::parse(&std::fs::read_to_string(dir.join("generation_config.json"))?)?;
    let ends: Vec<i32> = ends.get("eos_token_id").arr().iter().filter_map(|v| v.num()).map(|v| v as i32).collect();
    m.i32s(ends_key, &ends);
    // greedy, as the official example answers
    m.f32("general.sampling.temp", 0.0);
    Ok(())
}

/// The settings of the voice (`talker/config.json`, `llm/config.json`, `vae/config.json`).
fn voice_settings(dir: &Path, config: &J) -> io::Result<Meta> {
    let read = |name: &str| -> io::Result<J> { J::parse(&std::fs::read_to_string(dir.join(name))?) };
    let (llm, vae) = (read("llm/config.json")?, read("vae/config.json")?);
    let mut m = Meta::default();
    m.str("general.architecture", "ming-voice");
    m.str("general.name", config.get("architectures").arr().first().and_then(J::str).unwrap_or("MingTalker"));
    let mut int = |name: &str, from: &J, key: &str| -> io::Result<()> {
        m.u32(name, from.get(key).num().ok_or_else(|| bad(format!("the voice's settings: {key} is missing")))? as u32);
        Ok(())
    };
    let dec = vae.get("dec_kwargs");
    for (to, from) in [("voice.llm", &llm), ("voice.decoder", dec.get("backbone"))] {
        for (name, key) in [("block_count", "num_hidden_layers"), ("embedding_length", "hidden_size"), ("feed_forward_length", "intermediate_size"), ("head_count", "num_attention_heads"), ("head_count_kv", "num_key_value_heads")] {
            int(&format!("{to}.{name}"), from, key)?;
        }
    }
    int("voice.decoder.window", dec.get("backbone"), "sliding_window")?;
    int("voice.decoder.hop_length", dec, "output_dim")?;
    int("voice.latent_length", dec, "latent_dim")?;
    int("voice.decoder.patch_size", &vae, "patch_size")?;
    int("voice.sample_rate", &vae, "sample_rate")?;
    for (to, key) in [("voice.flow", "flowmodel"), ("voice.aggregator", "aggregator")] {
        let from = config.get(key);
        for (name, key) in [("block_count", "depth"), ("embedding_length", "hidden_size"), ("head_count", "num_heads"), ("mlp_ratio", "mlp_ratio")] {
            int(&format!("{to}.{name}"), from, key)?;
        }
    }
    for key in ["steps", "patch_size", "history_patch_size"] {
        int(&format!("voice.{key}"), config, key)?;
    }
    let float = |from: &J, key: &str, or: f64| from.get(key).num().unwrap_or(or) as f32;
    m.f32("voice.cfg_strength", float(config, "cfg_strength", 2.0));
    m.f32("voice.llm.rope_theta", float(&llm, "rope_theta", 1e6));
    m.f32("voice.llm.rms_eps", float(&llm, "rms_norm_eps", 1e-6));
    m.f32("voice.decoder.rope_theta", float(dec.get("backbone"), "rope_theta", 1e6));
    m.f32("voice.decoder.rms_eps", float(dec.get("backbone"), "rms_norm_eps", 1e-6));
    vocabulary_as(&dir.join("llm"), &mut m, "voice.end_token_ids")?;
    Ok(m)
}

/// `qk convert <model directory> <output.gguf> [bf16]`
pub fn run(dir: &Path, output: &Path, option: Option<&str>) -> io::Result<()> {
    // `bf16`: the experts stay as they are. `q8`, `q4`: the matrices of a voice are rounded to
    // 8 bits, to 4 bits.
    let (keep_bf16, voice_bits) = match option {
        None => (false, 16),
        Some("bf16") => (true, 16),
        Some("q8") => (false, 8),
        Some("q4") => (false, 4),
        Some(other) => return Err(bad(format!("{other}: bf16, q8 or q4 expected"))),
    };
    let start = Instant::now();
    let config = J::parse(&std::fs::read_to_string(dir.join("config.json"))?)?;
    // the voice: a `talker` directory, recognized by its flow model
    let voice = config.has("flowmodel");
    let n_expert = match voice {
        true => 0,
        false => config.get("text_config").get("num_experts").num().ok_or_else(|| bad("config.json: num_experts is missing"))? as u64,
    };
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
    shards.sort();
    let mut srcs = Vec::new();
    for (i, p) in shards.iter().enumerate() {
        shard(p, i, &mut srcs)?;
    }
    if voice {
        let vae = dir.join("vae").join("model.safetensors");
        let first = srcs.len();
        shard(&vae, shards.len(), &mut srcs)?;
        shards.push(vae);
        srcs[first..].iter_mut().for_each(|s| s.name = format!("vae.{}", s.name));
    }
    if srcs.is_empty() {
        return Err(bad(format!("{}: no safetensors shard", dir.display())));
    }

    // The plan of the output: each source tensor gets a place (an output tensor, and a position in it).
    let mut outs: Vec<Out> = Vec::new();
    let mut stacks: BTreeMap<String, usize> = BTreeMap::new();
    let mut place = Vec::with_capacity(srcs.len());
    let (mut order, mut seen): (Vec<usize>, u64) = ((0..srcs.len()).collect(), 0);
    order.sort_by(|&a, &b| srcs[a].name.cmp(&srcs[b].name));
    for &i in &order {
        let s = &srcs[i];
        let items: u64 = s.shape.iter().product();
        // floats as they are: 16 bits for nearly everything, 32 for a few small vectors
        let (kind, size) = match s.dtype.as_str() {
            "BF16" => (BF16, 2),
            "F16" => (1, 2),
            "F32" => (0, 4),
            other => return Err(bad(format!("{}: {other} values are not written yet", s.name))),
        };
        if s.len != items * size {
            return Err(bad(format!("{}: {} bytes for {items} {} values", s.name, s.len, s.dtype)));
        }
        let Some((il, e, part)) = expert_of(&s.name).filter(|_| kind == BF16 && !voice) else {
            let dims = if s.shape.is_empty() { vec![1] } else { s.shape.iter().rev().copied().collect() };
            // the matrices of a voice in 8 or 4 bits: those a layer multiplies by, not the tables
            // read row by row or whole (the vocabulary, the aggregator's first position)
            let matrix = matches!(s.shape[..], [_, c] if c % 32 == 0) && s.name.ends_with(".weight") && !s.name.contains("embed_tokens") && !s.name.contains("word_embedder");
            let (kind, bytes) = match voice_bits {
                8 if voice && kind == BF16 && matrix => (Q8_0, items / 32 * 34),
                4 if voice && kind == BF16 && matrix => (Q4_0, items / 32 * 18),
                _ => (kind, s.len),
            };
            outs.push(Out { name: s.name.clone(), dims, kind, bytes, offset: 0 });
            place.push((i, outs.len() - 1, 0u64));
            continue;
        };
        let (rows, cols) = match s.shape[..] {
            [r, c] if c % 256 == 0 && (e as u64) < n_expert => (r, c),
            _ => return Err(bad(format!("{}: an expert matrix with a multiple of 256 inputs was expected", s.name))),
        };
        let per = if keep_bf16 { s.len } else { rows * cols / 32 * 18 };
        let name = format!("blk.{il}.ffn_{}_exps.weight", ["gate", "up", "down"][part]);
        let at = *stacks.entry(name.clone()).or_insert_with(|| {
            outs.push(Out { name, dims: vec![cols, rows, n_expert], kind: if keep_bf16 { BF16 } else { Q4_0 }, bytes: per * n_expert, offset: 0 });
            outs.len() - 1
        });
        if outs[at].dims[..2] != [cols, rows] {
            return Err(bad(format!("{}: experts of different sizes in one layer", s.name)));
        }
        seen += 1;
        place.push((i, at, e as u64 * per));
    }
    if seen != stacks.len() as u64 * n_expert {
        return Err(bad(format!("{seen} expert matrices for {} stacks of {n_expert}: some are missing", stacks.len())));
    }
    let mut end = 0u64;
    for o in &mut outs {
        o.offset = end.next_multiple_of(32);
        end = o.offset + o.bytes;
    }

    // The header: settings, then the list of tensors; the data area starts on a multiple of 32.
    let meta = match voice {
        true => voice_settings(dir, &config)?,
        false => {
            let mut meta = settings(&config, if keep_bf16 { "BF16" } else { "Q4_0" })?;
            vocabulary(dir, &mut meta)?;
            meta
        }
    };
    let mut head = Vec::new();
    head.extend(b"GGUF");
    head.extend(3u32.to_le_bytes());
    head.extend((outs.len() as u64).to_le_bytes());
    head.extend(meta.count.to_le_bytes());
    head.extend(&meta.raw);
    for o in &outs {
        text(&mut head, &o.name);
        head.extend((o.dims.len() as u32).to_le_bytes());
        o.dims.iter().for_each(|d| head.extend(d.to_le_bytes()));
        head.extend(o.kind.to_le_bytes());
        head.extend(o.offset.to_le_bytes());
    }
    head.resize(head.len().next_multiple_of(32), 0);
    let data = head.len() as u64;
    let mut file = File::create(output)?;
    file.write_all(&head)?;
    file.set_len(data + end)?;
    println!("{} source tensors in {} shards → {} tensors, {:.2} GB ({} stacks of {n_expert} experts in {})", srcs.len(), shards.len(), outs.len(), (data + end) as f64 / 1e9, stacks.len(), if keep_bf16 { "BF16" } else { "Q4_0" });

    // The data, shard after shard, in the order the shard holds them; a few hundred MB at a time.
    place.sort_by_key(|&(i, _, _)| (srcs[i].file, srcs[i].at));
    let (mut done, total) = (0u64, srcs.iter().map(|s| s.len).sum::<u64>());
    let mut from = 0;
    while from < place.len() {
        let file_no = srcs[place[from].0].file;
        let (mut to, mut bytes) = (from, 0u64);
        while to < place.len() && srcs[place[to].0].file == file_no && (to == from || bytes + srcs[place[to].0].len <= 256 << 20) {
            bytes += srcs[place[to].0].len;
            to += 1;
        }
        let source = File::open(&shards[file_no])?;
        let mut raws = Vec::with_capacity(to - from);
        for &(i, _, _) in &place[from..to] {
            let mut raw = vec![0u8; srcs[i].len as usize];
            read_at(&source, srcs[i].at, &mut raw)?;
            raws.push(raw);
        }
        let ready: Vec<io::Result<Vec<u8>>> = par_map(to - from, |k| {
            let kind = outs[place[from + k].1].kind;
            if kind != Q4_0 && kind != Q8_0 {
                return Ok(Vec::new()); // written as it is
            }
            let mut x = vec![0f32; raws[k].len() / 2];
            decode("BF16", &raws[k], &mut x)?;
            Ok(if kind == Q4_0 { to_q4_0(&x) } else { to_q8_0(&x) })
        });
        for (k, (r, raw)) in ready.into_iter().zip(&raws).enumerate() {
            let (_, at, inside) = place[from + k];
            let r = r?;
            write_at(&file, data + outs[at].offset + inside, if r.is_empty() { raw } else { &r })?;
        }
        done += bytes;
        eprint!("\r{:5.1} % converted ", 100.0 * done as f64 / total as f64);
        from = to;
    }
    file.flush()?;
    file.sync_all()?;
    eprintln!();
    println!("written: {} in {:.0} s", output.display(), start.elapsed().as_secs_f64());
    Ok(())
}
