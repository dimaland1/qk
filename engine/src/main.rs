//! qk — inference engine for Qwen4-35B-A3B. Phase 2: under 8 GB.

mod ahead;
mod aloud;
mod cache;
#[cfg(test)]
mod base_tests;
mod calc;
mod convert;
mod dialogue;
mod gguf;
mod gpu;
mod json;
mod kernels;
mod audio;
mod ming;
mod ming_talk;
mod mistral;
mod model;
mod nemo;
mod probe;
mod saved;
mod server;
mod sys;
mod threads;
mod tok;
mod unicode_data;
mod voice;
mod voice_text;
mod weights;

use aloud::{option, voice_steps, Cut, Speaker, ALOUD};
use gguf::{Gguf, Val};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::sync::OnceLock;

/// Memory given to the expert cache, in GB (option `--cache`, accepted by all commands).
static CACHE_GB: OnceLock<f64> = OnceLock::new();

/// The MTP module file to attach to the model (option `--mtp`).
static MTP: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Opens the model with the requested expert cache (4 GB if nothing is specified).
fn open(model: &Path) -> std::io::Result<model::Model> {
    model::Model::open(weights::WeightStore::open(model, MTP.get().map(|p| p.as_path()))?, *CACHE_GB.get().unwrap_or(&4.0))
}

fn short(v: &Val) -> String {
    match v {
        Val::U(x) => x.to_string(),
        Val::I(x) => x.to_string(),
        Val::F(x) => x.to_string(),
        Val::B(x) => x.to_string(),
        Val::S(s) => {
            let cut: String = s.chars().take(70).collect();
            format!("{:?}{}", cut, if s.chars().count() > 70 { "…" } else { "" })
        }
        Val::A(a) => {
            let head: Vec<String> = a.iter().take(4).map(short).collect();
            format!("[{} items] {}{}", a.len(), head.join(", "), if a.len() > 4 { ", …" } else { "" })
        }
    }
}

/// `qk info <model.gguf> [tensors]`: metadata and tensors.
fn info(path: &Path, list: bool) -> std::io::Result<()> {
    let g = Gguf::open(path)?;
    println!("{} shard(s), {} metadata entries, {} tensors", g.files.len(), g.meta.len(), g.tensors.len());
    for (k, v) in &g.meta {
        println!("  {k} = {}", short(v));
    }
    let mut by_kind: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for t in &g.tensors {
        let e = by_kind.entry(t.kind.name).or_default();
        e.0 += 1;
        e.1 += t.bytes();
    }
    println!("tensors by format:");
    let mut total = 0;
    for (name, (n, bytes)) in &by_kind {
        println!("  {name:7} {n:5} tensors {:9.3} GB", *bytes as f64 / 1e9);
        total += bytes;
    }
    println!("  total   {:5} tensors {:9.3} GB", g.tensors.len(), total as f64 / 1e9);
    if list {
        for t in &g.tensors {
            println!("{} {:?} {} shard {} offset {} size {}", t.name, t.dims, t.kind.name, t.file + 1, t.offset, t.bytes());
        }
    }
    Ok(())
}

/// `qk tok <model.gguf> <corpus> <output> [special]`: tokenizes each text of the corpus.
///
/// Corpus: a sequence of records "length on 4 bytes, then the text".
/// Output: one line per text, the token ids separated by spaces.
fn tok(model: &Path, corpus: &Path, out: &Path, parse_special: bool) -> std::io::Result<()> {
    let t = tok::Tokenizer::load(&Gguf::open(model)?)?;
    let data = std::fs::read(corpus)?;
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let (mut at, mut texts, mut words) = (0, 0, 0);
    while at + 4 <= data.len() {
        let len = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let ids = t.encode(&data[at + 4..at + 4 + len], parse_special);
        let line: Vec<String> = ids.iter().map(u32::to_string).collect();
        writeln!(w, "{}", line.join(" "))?;
        at += 4 + len;
        texts += 1;
        words += ids.len();
    }
    println!("{texts} texts, {words} tokens, vocabulary of {}", t.tokens.len());
    Ok(())
}

/// A tensor recorded by `p1_dump`: name, dimensions, raw values on 4 bytes.
struct Record {
    name: String,
    dims: [i64; 4],
    data: Vec<[u8; 4]>,
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (head, tail) = rest.split_at(n);
    *rest = tail;
    head
}

fn read_dump(path: &Path) -> std::io::Result<Vec<Record>> {
    let raw = std::fs::read(path)?;
    let mut rest = &raw[..];
    let mut out = Vec::new();
    while !rest.is_empty() {
        let len = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap()) as usize;
        let name = String::from_utf8_lossy(take(&mut rest, len)).into_owned();
        take(&mut rest, 4); // type: the comparing function knows which one to expect
        let mut dims = [0i64; 4];
        for d in &mut dims {
            *d = i64::from_le_bytes(take(&mut rest, 8).try_into().unwrap());
        }
        let n = dims.iter().product::<i64>() as usize;
        let data = take(&mut rest, n * 4).chunks_exact(4).map(|b| b.try_into().unwrap()).collect();
        out.push(Record { name, dims, data });
    }
    Ok(out)
}

/// `qk verify <model.gguf> <llama.cpp values> [force]`: recomputes each known tensor
/// and measures the gap with llama.cpp. With `force`, fails above 0.1 % (gate P1.2).
fn verify(model: &Path, dump: &Path, force: bool) -> std::io::Result<()> {
    let store = weights::WeightStore::open(model, MTP.get().map(|p| p.as_path()))?;
    let cache_gb = *CACHE_GB.get().unwrap_or(&4.0);
    if nemo::is(&store) {
        return verify_nemo(nemo::Nemo::open(store, cache_gb)?, dump, force);
    }
    let m = model::Model::open(store, cache_gb)?;
    let records = read_dump(dump)?;
    let tokens: Vec<u32> = records[0].data.iter().map(|b| u32::from_le_bytes(*b)).collect();
    println!("{} tokens; gap = norm of the difference / norm of the reference", tokens.len());
    let mut trace = model::Trace::default();
    if force {
        println!("forced mode: each operation starts from llama.cpp's value");
        for r in &records[1..] {
            let v = r.data.iter().map(|b| f32::from_le_bytes(*b)).collect();
            trace.force.entry((r.name.clone(), r.data.len())).or_default().push_back(v);
        }
    }
    let has = |name: String| records.iter().any(|x| x.name == name);
    let mut res = m.forward(&tokens, &mut trace)?;
    let ple = m.ple_embd(&tokens)?;
    // Each layer is checked on a text read from the start: empty memory each time.
    let fresh = model::LayerState::default;
    if has("hc_mixed-0".into()) {
        m.layer_attn(&mut res, 0, &mut fresh(), &mut trace)?;
        if has("ffn_out-0".into()) {
            m.layer_ffn(&mut res, 0, &mut trace)?;
        }
    }
    // Isolated layers: if the dump gives a layer's input residual and its internal values,
    // we compute it from that residual. An error therefore does not propagate from one layer
    // to the next: each kind of layer is judged on its own (gate P1.2).
    for r in &records[1..] {
        let Some(il) = r.name.strip_prefix("l_last-").and_then(|n| n.parse::<usize>().ok()).map(|n| n + 1) else { continue };
        if !has(format!("hc_mixed-{il}")) {
            continue;
        }
        let mut res: Vec<f32> = r.data.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let mut st = fresh();
        if m.engram.layers.contains(&il) {
            m.ple(&mut res, &ple, il, &mut st, &mut trace)?;
        }
        m.layer_attn(&mut res, il, &mut st, &mut trace)?;
        if has(format!("ffn_out-{il}")) {
            m.layer_ffn(&mut res, il, &mut trace)?;
        }
    }
    // The final mix, from the residual llama.cpp outputs from the last layer.
    if let (true, Some(last)) = (has("result_norm".into()), records.iter().find(|r| r.name == format!("l_last-{}", m.n_layer - 1))) {
        let res: Vec<f32> = last.data.iter().map(|b| f32::from_le_bytes(*b)).collect();
        m.head(&res, &mut trace)?;
    }
    compare(&records, &trace, m.n_embd, &|h| m.output(h, &tokens), force)
}

/// `verify` for a NemoChonk model: the layers are computed one after the other on a text read
/// from the start. In forced mode each recorded value is replaced by llama.cpp's, so each
/// operation, and each layer, starts from the same input as llama.cpp.
fn verify_nemo(m: nemo::Nemo, dump: &Path, force: bool) -> std::io::Result<()> {
    let records = read_dump(dump)?;
    let tokens: Vec<u32> = records[0].data.iter().map(|b| u32::from_le_bytes(*b)).collect();
    println!("{} tokens; gap = norm of the difference / norm of the reference", tokens.len());
    let mut trace = model::Trace::default();
    if force {
        println!("forced mode: each operation starts from llama.cpp's value");
        for r in &records[1..] {
            let v = r.data.iter().map(|b| f32::from_le_bytes(*b)).collect();
            trace.force.entry((r.name.clone(), r.data.len())).or_default().push_back(v);
        }
    }
    let mut streams = m.start(&tokens)?;
    for il in 0..m.n_layer {
        m.layer(&mut streams, il, &mut nemo::LayerMem::default(), &mut trace)?;
    }
    m.head(&streams, &mut trace)?;
    compare(&records, &trace, m.n_embd, &|h| m.output(h, &tokens), force)
}

/// Compares what qk recorded (`trace`) with llama.cpp's values (`records`), name by name.
/// `output`: the output of the model from a "result_norm".
fn compare(records: &[Record], trace: &model::Trace, n_embd: usize, output: &dyn Fn(&[f32]) -> std::io::Result<Vec<(u32, f32, f32)>>, force: bool) -> std::io::Result<()> {
    let n_tokens = records[0].data.len();
    // The output, from llama.cpp's "result_norm": same preferred token, same probability?
    let part = |name: &str| -> Vec<[u8; 4]> { records.iter().filter(|r| r.name == name).flat_map(|r| r.data.iter().copied()).collect() };
    let (h, top, logp) = (part("result_norm"), part("top1"), part("logp"));
    let mut out_err = 0f64;
    if h.len() == n_tokens * n_embd && top.len() == n_tokens {
        let h: Vec<f32> = h.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let ours = output(&h)?;
        let wrong = ours.iter().zip(&top).filter(|(o, t)| o.0 != u32::from_le_bytes(**t)).count();
        let gap = ours.iter().zip(&logp).map(|(o, l)| (o.2 - f32::from_le_bytes(*l)).abs()).fold(0f32, f32::max);
        println!("  output: {} positions, {wrong} top tokens different from llama.cpp, largest log-probability gap {gap:.2e}", ours.len());
        out_err = if wrong > 0 { 1.0 } else { (gap as f64 / 100.0).min(1.0) };
    }
    let mut used = vec![false; trace.vals.len()];
    let (mut worst, mut missing) = (out_err, Vec::new());
    for r in &records[1..] {
        if r.name.starts_with("l_last-") && !trace.vals.iter().any(|t| t.0 == r.name) {
            continue; // serves as input, not for comparison
        }
        if r.name.starts_with("ffn_moe_topk-") || r.name.starts_with("ffn_moe_argsort-") {
            continue; // expert ids, compared further down
        }
        // The same name can appear several times: we pair them in order, at equal size.
        // llama.cpp pads the indexer's arrays with empty slots: for those only,
        // we accept a shorter array and compare the common part.
        let free = |i: &usize| !used[*i] && trace.vals[*i].0 == r.name;
        let found = (0..used.len()).filter(free).find(|&i| trace.vals[i].1.len() == r.data.len());
        let found = found.or_else(|| (0..used.len()).filter(free).find(|_| r.name.starts_with("indexer_")));
        let Some(i) = found else {
            missing.push(r.name.as_str());
            continue;
        };
        used[i] = true;
        let ours = &trace.vals[i].1;
        // Position, in llama.cpp's array, of our value number j.
        let (d0, total) = (r.dims[0] as usize, r.data.len());
        let rest = total / d0;
        let at: Box<dyn Fn(usize) -> usize> = if ours.len() == total || ours.len() % d0 == 0 {
            Box::new(|j| j)
        } else if ours.len() % rest == 0 {
            let mine = ours.len() / rest; // first dimension is shorter on our side
            Box::new(move |j| j / mine * d0 + j % mine)
        } else {
            println!("  {:24} incompatible sizes: {} against {:?}", r.name, ours.len(), r.dims);
            worst = f64::INFINITY;
            continue;
        };
        let (mut diff2, mut ref2, mut max, mut same) = (0f64, 0f64, 0f64, 0usize);
        for (j, a) in ours.iter().enumerate() {
            let b = f32::from_le_bytes(r.data[at(j)]);
            same += (a.to_bits() == b.to_bits()) as usize;
            // two "minus infinity" values (invisible block) count as equal
            let d = if *a == b { 0.0 } else { (*a as f64 - b as f64).abs() };
            if b.is_finite() {
                ref2 += b as f64 * b as f64;
            }
            diff2 += d * d;
            max = max.max(d);
        }
        let rel = if ref2 > 0.0 { (diff2 / ref2).sqrt() } else { diff2.sqrt() };
        worst = if rel.is_nan() { f64::INFINITY } else { worst.max(rel) };
        let part = if ours.len() == total { String::new() } else { format!(" (common part: {} of {})", ours.len(), total) };
        println!("  {:24} {:?} gap {:.3e}, largest gap {:.3e}, {} / {} values identical bit for bit{}", r.name, &r.dims[..3], rel, max, same, ours.len(), part);
    }
    // The indexer's selection: same blocks kept as llama.cpp, token by token? Its list also
    // contains padding blocks, invisible to the token (score "minus infinity"): we drop them.
    for (il, picks) in &trace.picks {
        let find = |name: &str| records.iter().find(|r| r.name == format!("{name}-{il}"));
        let (Some(top), Some(score)) = (find("indexer_top_k"), find("indexer_score")) else { continue };
        let (n_top, n_pool) = (top.dims[0] as usize, score.dims[0] as usize);
        let (mut differ, mut sorted, mut kept, mut wrong) = (0usize, 0usize, 0usize, 0usize);
        for (t, ours) in picks.iter().enumerate() {
            let visible = |b: &u32| f32::from_le_bytes(score.data[t * n_pool + *b as usize]).is_finite();
            let mut theirs: Vec<u32> = top.data[t * n_top..(t + 1) * n_top].iter().map(|b| u32::from_le_bytes(*b)).filter(visible).collect();
            theirs.sort_unstable();
            let n_vis = (0..n_pool as u32).filter(visible).count();
            sorted += (n_vis > theirs.len()) as usize;
            kept += theirs.len();
            let bad = ours.iter().filter(|b| theirs.binary_search(b).is_err()).count();
            wrong += bad;
            differ += (bad > 0 || ours.len() != theirs.len()) as usize;
        }
        println!("  indexer sort, layer {il}: {} tokens out of {} had to drop blocks; choice different from llama.cpp for {differ} tokens ({wrong} blocks out of {kept})", sorted, picks.len());
        if differ > 0 {
            // in forced read, a single differing block fails the gate
            worst = worst.max(if force { 1.0 } else { wrong as f64 / kept as f64 });
        }
    }
    // The router: same experts as llama.cpp, in the same order?
    for (il, ours) in &trace.experts {
        let Some(top) = records.iter().find(|r| r.name == format!("ffn_moe_topk-{il}")) else { continue };
        let wrong = ours.iter().zip(&top.data).filter(|(a, b)| **a != u32::from_le_bytes(**b)).count();
        println!("  router, layer {il}: {} experts chosen, {wrong} different from llama.cpp", ours.len());
        if wrong > 0 {
            // in forced read, a single differing expert fails the gate
            worst = worst.max(if force { 1.0 } else { wrong as f64 / ours.len() as f64 });
        }
    }
    if !missing.is_empty() {
        // llama.cpp's unnamed nodes ("node_12", views, copies) are not computation steps
        missing.retain(|n| !n.starts_with("node_") && !n.contains('(') && !n.starts_with("cache_") && !n.starts_with("rs_") && !n.is_empty());
        println!("  {} named llama.cpp values with no equivalent in qk: {}", missing.len(), missing.iter().take(40).copied().collect::<Vec<_>>().join(" "));
    }
    // Gate P1.2: in forced read, each operation within 0.1 %, same experts, same blocks.
    // The free read is given for information: chained, a layer departs from llama.cpp as much
    // as llama.cpp departs from itself (measured by comparing two llama.cpp runs).
    let limit = 1e-3;
    if !force {
        println!("  largest gap: {worst:.3e} (free run, for information: the gate is judged in forced mode)");
        return Ok(());
    }
    if worst > limit {
        return Err(std::io::Error::other(format!("gap of {worst:.3e}, above the threshold of {limit:.0e}")));
    }
    println!("  largest gap: {worst:.3e} (threshold {limit:.0e})");
    Ok(())
}

/// `qk chain <model.gguf> <llama.cpp dump>`: qk computes the whole model on its own, never
/// restarting from a llama.cpp value, and at the output of each layer we measure how far its
/// residual has drifted from llama.cpp's. To be read next to the same curve for llama.cpp
/// against itself (p1_bruit.py): that curve tells what a normal gap is.
fn chain(model: &Path, dump: &Path) -> std::io::Result<()> {
    let m = open(model)?;
    let records = read_dump(dump)?;
    let tokens: Vec<u32> = records[0].data.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let gap = |name: &str, ours: &[f32]| {
        let Some(r) = records.iter().find(|r| r.name == name && r.data.len() == ours.len()) else { return };
        let (mut diff, mut norm) = (0f64, 0f64);
        for (o, b) in ours.iter().zip(&r.data) {
            let l = f32::from_le_bytes(*b) as f64;
            diff += (*o as f64 - l).powi(2);
            norm += l * l;
        }
        println!("  {name:<12} gap {:.3e}", (diff / norm).sqrt());
    };
    let mut tr = model::Trace::quiet();
    let ple = m.ple_embd(&tokens)?;
    let mut res = m.forward(&tokens, &mut tr)?;
    for il in 0..m.n_layer {
        m.layer(&mut res, &ple, il, &mut model::LayerState::default(), &mut tr)?;
        gap(&format!("l_last-{il}"), &res);
    }
    gap("result_norm", &m.head(&res, &mut tr)?);
    Ok(())
}

/// `qk agree <model.gguf> <llama.cpp dump> [output] [chunk]`: has qk read the same text
/// from one end of the model to the other (in one go, or in chunks of tokens if `paquet` is given), and compares position by position the preferred token and the probability given
/// to the true next token (gate P1.3).
fn agreement(model: &Path, dump: &Path, save: Option<&String>, step: usize) -> std::io::Result<()> {
    let store = weights::WeightStore::open(model, MTP.get().map(|p| p.as_path()))?;
    let cache_gb = *CACHE_GB.get().unwrap_or(&4.0);
    if ming::is(&store) {
        return agreement_ming(ming::Ming::open(store, cache_gb)?, dump, step);
    }
    // the two models read a text the same way: `run` gives, per position, top token, lead and log-probability
    let (nemo, qwen) = if nemo::is(&store) { (Some(nemo::Nemo::open(store, cache_gb)?), None) } else { (None, Some(model::Model::open(store, cache_gb)?)) };
    let n_layer = nemo.as_ref().map_or_else(|| qwen.as_ref().map_or(0, |m| m.n_layer), |m| m.n_layer);
    let records = read_dump(dump)?;
    // a dump made in small chunks contains several pieces with the same name: we stitch them back together
    let all = |name: &str| -> Vec<[u8; 4]> { records.iter().filter(|r| r.name == name).flat_map(|r| r.data.iter().copied()).collect() };
    let tokens: Vec<u32> = all("tokens").iter().map(|b| u32::from_le_bytes(*b)).collect();
    let top: Vec<u32> = all("top1").iter().map(|b| u32::from_le_bytes(*b)).collect();
    let logp: Vec<f32> = all("logp").iter().map(|b| f32::from_le_bytes(*b)).collect();
    if top.len() != tokens.len() || logp.len() != tokens.len() {
        return Err(std::io::Error::other("the dump does not give the top token at each position (QK_TOUT=1)"));
    }
    if std::env::var_os("QK_PROFILE").is_some() {
        calc::profile_on();
    }
    let start = std::time::Instant::now();
    let progress = |done: usize, il: usize| eprint!("\rtoken {done} of {}, layer {} of {n_layer} ", tokens.len(), il + 1);
    let ours = match (&nemo, &qwen) {
        (Some(m), _) => m.run(&tokens, step, progress)?,
        (_, Some(m)) => m.run(&tokens, step, progress)?,
        _ => unreachable!(),
    };
    let secs = start.elapsed().as_secs_f64();
    eprintln!("\r{} tokens read by qk in {:.0} s", tokens.len(), secs);
    println!(
        "read at {:.1} tokens/s; {:.3} GB of weights went through the products per token read (the output scores included)",
        tokens.len() as f64 / secs,
        calc::weight_bytes() as f64 / 1e9 / tokens.len().max(1) as f64
    );
    if nemo.is_some() {
        let (picks, distinct) = nemo::shared_picks();
        println!(
            "experts, batches of several tokens: {picks} picks fell on {distinct} distinct experts; {:.1} % of the picks fell on an expert another token of the batch had also picked",
            100.0 * (picks - distinct) as f64 / picks.max(1) as f64
        );
    }
    // With QK_PROFILE=1: the time of each operation, per token read (the "blocks" contain the "products").
    let mut ops = calc::profile();
    ops.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, secs, _) in ops {
        println!("  {:7.2} ms per token read: {name}", 1000.0 * secs / tokens.len().max(1) as f64);
    }
    // Same format as llama.cpp's dumps, to compare them with p1_bruit.py.
    if let Some(path) = save {
        let mut out = Vec::new();
        let mut record = |name: &str, kind: u32, data: Vec<[u8; 4]>| {
            out.extend((name.len() as u32).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(kind.to_le_bytes());
            [data.len() as i64, 1, 1, 1].iter().for_each(|d| out.extend(d.to_le_bytes()));
            data.iter().for_each(|d| out.extend(d));
        };
        record("tokens", 1, tokens.iter().map(|t| t.to_le_bytes()).collect());
        record("top1", 1, ours.iter().map(|o| o.0.to_le_bytes()).collect());
        record("marge", 0, ours.iter().map(|o| o.1.to_le_bytes()).collect());
        record("logp", 0, ours.iter().map(|o| o.2.to_le_bytes()).collect());
        std::fs::write(path, out)?;
    }
    let n = tokens.len();
    let same = ours.iter().zip(&top).filter(|(o, t)| o.0 == **t).count();
    println!("{n} positions; top token identical to llama.cpp: {same} ({:.2} %)", 100.0 * same as f64 / n as f64);
    // perplexity: exp(− mean of the logarithms) over the positions that have a next token
    let mean = |v: &mut dyn Iterator<Item = f32>| v.take(n - 1).map(|x| x as f64).sum::<f64>() / (n - 1) as f64;
    let (a, b) = (mean(&mut ours.iter().map(|o| o.2)), mean(&mut logp.iter().copied()));
    println!("perplexity on the true next token: qk {:.4}, llama.cpp {:.4} (gap {:+.2} %)", (-a).exp(), (-b).exp(), 100.0 * ((b - a).exp() - 1.0));
    Ok(())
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

/// `qk hear`: a Ming model listens to a sound and answers; every step is compared with the
/// official program's dump (`gates/m2_reference.py`), which also gives the question's tokens.
fn hear(model: &Path, sound: &Path, dump: &Path, most: Option<usize>) -> std::io::Result<()> {
    let store = weights::WeightStore::open(model, None)?;
    if !ming::is(&store) {
        return Err(std::io::Error::other("qk hear is written for Ming models"));
    }
    let audio_token = store.g.u64("ming.audio_token_id")? as u32;
    let m = ming::Ming::open(store, *CACHE_GB.get().unwrap_or(&4.0))?;
    let records = read_dump(dump)?;
    let ints = |name: &str| -> Vec<u32> { records.iter().filter(|r| r.name == name).flat_map(|r| r.data.iter().map(|b| u32::from_le_bytes(*b))).collect() };
    let floats = |name: &str| -> Option<Vec<f32>> { records.iter().find(|r| r.name == name).map(|r| r.data.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
    let seen = |name: &str, ours: &[f32]| match floats(name) {
        Some(theirs) => println!("{name:<10} {} values, gap with the official program {:.5}", ours.len(), gap(ours, &theirs)),
        None if name.starts_with("audio-bloc") || name == "audio-conv1" || name == "audio-entree" => {}
        None => println!("{name:<10} {} values", ours.len()),
    };
    let (tokens, answer, margins) = (ints("tokens"), ints("reponse"), floats("marge").unwrap_or_default());
    if tokens.is_empty() || answer.is_empty() {
        return Err(std::io::Error::other("the dump gives neither the question's tokens nor the official answer"));
    }

    let start = std::time::Instant::now();
    let (wave, rate) = audio::load_wav(sound)?;
    let wave = audio::resample(&wave, rate, audio::RATE);
    seen("onde", &wave);
    // the gate compares number for number: the ear as the official program computes it
    let mut ear = audio::Ear::open(m.store())?;
    ear.exact = true;
    let mel = audio::log_mel(&wave, ear.n_mels)?;
    seen("mel", &mel);
    let heard = ear.hear(&mel, &seen)?;
    let listening = start.elapsed().as_secs_f64();

    // the states heard take the places the question keeps for the sound
    let n = m.n_embd;
    let places: Vec<usize> = (0..tokens.len()).filter(|&i| tokens[i] == audio_token).collect();
    if places.len() * n != heard.len() {
        return Err(std::io::Error::other(format!("the question keeps {} places for the sound, the ear gives {} states", places.len(), heard.len() / n)));
    }
    let mut x = m.start(&tokens)?;
    for (state, &i) in heard.chunks_exact(n).zip(&places) {
        x[i * n..(i + 1) * n].copy_from_slice(state);
    }
    let start = std::time::Instant::now();
    let mut mem = ming::Memory::default();
    let h = m.read_from(&mut mem, x, &tokens, |_| {})?;
    let reading = start.elapsed().as_secs_f64();
    let last = h[h.len() - n..].to_vec();
    let best = |scores: &[f32]| (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b }) as u32;

    // 1. guided: at each step the engine reads the official answer so far and says what it would have put
    let (mut guided, mut state, mut same) = (mem.clone(), last.clone(), 0);
    for (i, &want) in answer.iter().enumerate() {
        let ours = best(&m.logits(&state)?);
        if ours == want {
            same += 1;
        } else {
            println!("  step {i}: the engine prefers {ours}, the official program {want} (official lead {:.3})", margins.get(i).copied().unwrap_or(f32::NAN));
        }
        if i + 1 < answer.len() {
            state = m.read_more(&mut guided, &[want], |_| {})?;
        }
    }
    println!("guided answer: {same} tokens out of {} identical to the official program", answer.len());

    // 2. free: the engine answers alone, until a token that ends an answer
    let ends = if ints("fins").is_empty() { answer[answer.len() - 1..].to_vec() } else { ints("fins") };
    let (mut free, mut state) = (Vec::new(), last);
    let start = std::time::Instant::now();
    while free.len() < most.unwrap_or(answer.len() + 16) {
        let ours = best(&m.logits(&state)?);
        free.push(ours);
        if ends.contains(&ours) {
            break;
        }
        state = m.read_more(&mut mem, &[ours], |_| {})?;
    }
    let writing = start.elapsed().as_secs_f64();
    println!("free answer: {}", if free == answer { "identical to the official program, token for token" } else { "different from the official program" });
    println!("tokens: {}", free.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    println!("listening {listening:.1} s ({:.1} s of sound, {} states); question of {} tokens read in {reading:.1} s; answer of {} tokens in {writing:.1} s ({:.1} tokens/s)", wave.len() as f64 / audio::RATE as f64, places.len(), tokens.len(), free.len(), free.len() as f64 / writing.max(1e-9));
    Ok(())
}

/// `qk agree` for a Ming model: the dump is the official program's (`gates/m1_reference.py`).
/// If it holds the state after each brick, each brick is first compared on its own.
fn agreement_ming(m: ming::Ming, dump: &Path, step: usize) -> std::io::Result<()> {
    let records = read_dump(dump)?;
    let ints = |name: &str| -> Vec<u32> { records.iter().filter(|r| r.name == name).flat_map(|r| r.data.iter().map(|b| u32::from_le_bytes(*b))).collect() };
    let floats = |name: &str| -> Option<Vec<f32>> { records.iter().find(|r| r.name == name).map(|r| r.data.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
    let (tokens, top) = (ints("tokens"), ints("top1"));
    let logp = floats("logp").unwrap_or_default();
    if tokens.is_empty() || top.len() != tokens.len() || logp.len() != tokens.len() {
        return Err(std::io::Error::other("the dump does not give the tokens and the top token at each position"));
    }
    if floats("entree-0").is_some() {
        m.check(&tokens, &floats)?;
    }
    let start = std::time::Instant::now();
    let ours = m.run(&tokens, step, |done, il| eprint!("\rtoken {done} of {}, layer {} of {} ", tokens.len(), il + 1, m.n_layer))?;
    let secs = start.elapsed().as_secs_f64();
    eprintln!("\r{} tokens read by qk in {:.1} s", tokens.len(), secs);
    let n = tokens.len();
    println!("read at {:.1} tokens/s; {:.3} GB of weights went through the products per token read", n as f64 / secs, calc::weight_bytes() as f64 / 1e9 / n as f64);
    let (places, stats) = m.cache_stats();
    println!("expert cache: {places} slots, {} found, {} read from the SSD ({:.1} s waited)", stats.hits, stats.misses, stats.wait_s);
    let same = ours.iter().zip(&top).filter(|(o, t)| o.0 == **t).count();
    println!("{n} positions; top token identical to the official program: {same} ({:.2} %)", 100.0 * same as f64 / n as f64);
    let mean = |v: &mut dyn Iterator<Item = f32>| v.take(n - 1).map(|x| x as f64).sum::<f64>() / (n - 1) as f64;
    let (a, b) = (mean(&mut ours.iter().map(|o| o.2)), mean(&mut logp.iter().copied()));
    println!("perplexity on the true next token: qk {:.4}, official {:.4} (gap {:+.2} %)", (-a).exp(), (-b).exp(), 100.0 * ((b - a).exp() - 1.0));
    Ok(())
}

/// Reads the options common to `chat` and `serve`; returns the remaining arguments.
fn options(args: &[String], r: &mut dialogue::Settings, port: &mut u16, system: &mut Option<String>) -> std::io::Result<Vec<String>> {
    let bad = |msg: String| std::io::Error::other(msg);
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            rest.push(a.clone());
            continue;
        }
        let v = it.next().ok_or_else(|| bad(format!("{a}: missing value")))?;
        let num = || v.parse::<f64>().map_err(|_| bad(format!("{a}: number expected, got '{v}'")));
        match a.as_str() {
            "--reasoning" => r.effort = v.clone(),
            "--temp" => r.temp = num()? as f32,
            "--top-k" => r.top_k = num()? as usize,
            "--top-p" => r.top_p = num()? as f32,
            "--seed" => r.seed = dialogue::seed_from(num()? as u64),
            "--max" => r.max = num()? as usize,
            "--port" => *port = num()? as u16,
            "--system" => *system = Some(v.clone()),
            _ => return Err(bad(format!("unknown option: {a}"))),
        }
    }
    Ok(rest)
}

/// With a model that listens (Ming), a line that is the path of a sound file, alone or followed
/// by text, is listened to first.
/// `qk chat <model.gguf> [question]`: chats in the terminal. With a question, answers
/// and stops; without one, waits for your messages (empty line to quit).
/// `qk serve <model.gguf>`: opens the local OpenAI-compatible API.
fn talk(model: &Path, args: &[String], serve: bool) -> std::io::Result<()> {
    let store = weights::WeightStore::open(model, MTP.get().map(|p| p.as_path()))?;
    let cache_gb = *CACHE_GB.get().unwrap_or(&4.0);
    if nemo::is(&store) {
        talk_with(&nemo::Nemo::open(store, cache_gb)?, model, args, serve)
    } else if ming::is(&store) {
        talk_with(&ming::Ming::open(store, cache_gb)?, model, args, serve)
    } else {
        talk_with(&model::Model::open(store, cache_gb)?, model, args, serve)
    }
}

/// A line of the chat that gives a sound: the path of a sound file, alone or followed by text
/// (a path with spaces between quotes, as a terminal writes a file dropped into it).
fn sound_of(line: &str) -> (Option<std::path::PathBuf>, String) {
    let is_sound = |p: &str| {
        let kinds = ["wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "webm"];
        Path::new(p).extension().and_then(|e| e.to_str()).is_some_and(|e| kinds.iter().any(|k| e.eq_ignore_ascii_case(k))) && Path::new(p).is_file()
    };
    let line = line.trim();
    let line = line.strip_prefix("& ").unwrap_or(line);
    let whole = line.trim_matches(|c| c == '"' || c == '\'');
    if is_sound(whole) {
        return (Some(whole.into()), String::new());
    }
    for quote in ['"', '\''] {
        if let Some((path, text)) = line.strip_prefix(quote).and_then(|rest| rest.split_once(quote)) {
            if is_sound(path) {
                return (Some(path.into()), text.trim().to_string());
            }
        }
    }
    match line.split_once(' ') {
        Some((path, text)) if is_sound(path) => (Some(path.into()), text.trim().to_string()),
        _ => (None, line.to_string()),
    }
}

/// `qk voice <voice.gguf> <official dump> [slices.bin] [sound.wav]`: compares the voice of Ming with a dump of the
/// official program (`gates/vm2_reference.py`), piece of text by piece of text.
///
/// Brick by brick, each one on what the official program gave its own: the language model on
/// the instruction then on the inputs of every step; the diffusion head on the official
/// states and noises; the aggregator on the official slices; the stop head on the states;
/// the sound decoder on the official slices of the whole piece.
/// Then all together: from the instruction alone, with the official noises, the engine makes
/// every slice with its own bricks, and must stop on the same step. There the rounding gaps
/// of one slice feed the next and grow: the slices are written to `slices.bin` (same layout as
/// the dump), and decoded by the engine into `sound.wav`, each piece cut at its last silence.
fn voice_check(model: &Path, dump: &Path, out: Option<&Path>, sound: Option<&Path>) -> std::io::Result<()> {
    use std::time::Instant;
    let v = voice::Voice::open(weights::WeightStore::open(model, None)?)?;
    let records = read_dump(dump)?;
    let floats = |name: &str| -> Option<Vec<f32>> { records.iter().find(|r| r.name == name).map(|r| r.data.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
    let n = v.llm.n;
    let (mut pieces, mut steps, mut worst, mut wrong_stops) = (0, 0, [0f64; 5], 0);
    let (mut spent, mut written, mut heard, mut seconds, mut whole) = ([0f64; 4], Vec::new(), Vec::new(), 0f64, 0f64);
    while let Some(r) = records.iter().find(|r| r.name == format!("f{pieces}.tokens")) {
        let k = pieces;
        let tokens: Vec<u32> = r.data.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let x = v.embed(&tokens)?;
        let gaps = std::cell::Cell::new([0f64; 5]);
        let note = |which: usize, ours: &[f32], theirs: &[f32]| {
            let mut g = gaps.get();
            g[which] = g[which].max(gap(ours, theirs));
            gaps.set(g);
        };
        if let Some(theirs) = floats(&format!("f{k}.s0.entree")) {
            note(0, &x, &theirs);
        }
        // the language model alone; the official list of states ends with the normalized one
        let layers = std::cell::Cell::new(0f64);
        let mut mem = voice::QwenMem::default();
        let start = Instant::now();
        let first = v.qwen_read(&v.llm, &mut mem, x, &|l, state| {
            if let Some(theirs) = floats(&format!("f{k}.couche{l}")).filter(|_| l < v.llm.layers) {
                layers.set(layers.get().max(gap(state, &theirs)));
            }
        })?;
        if let Some(theirs) = floats(&format!("f{k}.couche{}", v.llm.layers)) {
            note(0, &first, &theirs);
        }
        whole += start.elapsed().as_secs_f64();
        let read = mem.clone();
        let mut count = 1;
        while let (Some(input), Some(theirs)) = (floats(&format!("f{k}.s{count}.entree")), floats(&format!("f{k}.s{count}.etat"))) {
            let start = Instant::now();
            let h = v.qwen_read(&v.llm, &mut mem, input, &|_, _| ())?;
            spent[0] += start.elapsed().as_secs_f64();
            note(0, &h, &theirs);
            count += 1;
        }
        // the diffusion head, the aggregator and the stop head alone
        for i in 0..count {
            let name = format!("f{k}.s{i}");
            let (Some(state), Some(history), Some(noise), Some(theirs)) = (floats(&format!("{name}.etat")), floats(&format!("{name}.histoire")), floats(&format!("{name}.bruit")), floats(&format!("{name}.latent"))) else {
                return Err(std::io::Error::other(format!("the dump lacks a record of {name}")));
            };
            let start = Instant::now();
            note(1, &v.slice(&state, &history, &noise)?, &theirs);
            spent[1] += start.elapsed().as_secs_f64();
            if let Some(next) = floats(&format!("f{k}.s{}.entree", i + 1)) {
                let start = Instant::now();
                note(2, &v.aggregate(&theirs)?, &next);
                spent[2] += start.elapsed().as_secs_f64();
            }
            // the official program stops on the first step after the fourth where the head says so
            if i > 3 && v.stops(&state)? != (i + 1 == count) {
                wrong_stops += 1;
            }
        }
        if let (Some(slices), Some(theirs)) = (floats(&format!("f{k}.latents")), floats(&format!("f{k}.onde"))) {
            let start = Instant::now();
            note(4, &v.decode(&slices)?, &theirs);
            spent[3] += start.elapsed().as_secs_f64();
            seconds += theirs.len() as f64 / v.rate as f64;
        }
        // all together, from the instruction and the official noises
        let (mut mem, mut state, mut history) = (read, first[first.len() - n..].to_vec(), vec![0f32; v.latent]);
        let (mut made, mut exact, mut all) = (0, 0, Vec::new());
        let start = Instant::now();
        while let Some(noise) = floats(&format!("f{k}.s{made}.bruit")) {
            let slice = v.slice(&state, &history, &noise)?;
            if let Some(theirs) = floats(&format!("f{k}.s{made}.latent")) {
                note(3, &slice, &theirs);
                if exact == made && gap(&slice, &theirs) < 1e-3 {
                    exact += 1;
                }
            }
            made += 1;
            all.extend_from_slice(&slice);
            if made > 4 && v.stops(&state)? {
                break;
            }
            state = v.qwen_read(&v.llm, &mut mem, v.aggregate(&slice)?, &|_, _| ())?;
            history = slice;
        }
        if made != count || !v.stops(&state)? {
            wrong_stops += 1;
        }
        let mut gaps = gaps.get();
        gaps[0] = gaps[0].max(layers.get());
        println!("piece {k}: {} tokens, {count} slices; gaps: language model {:.6}, diffusion head {:.6}, aggregator {:.6}, sound decoder {:.6}; all together {:.6}, {made} slices of which the first {exact} within a thousandth", tokens.len(), gaps[0], gaps[1], gaps[2], gaps[4], gaps[3]);
        let chained = start.elapsed().as_secs_f64();
        if sound.is_some() {
            let start = Instant::now();
            heard.extend_from_slice(voice::trim(&v.decode(&all)?, v.rate));
            whole += chained + start.elapsed().as_secs_f64();
        }
        let name = format!("f{k}.latents");
        written.extend((name.len() as u32).to_le_bytes());
        written.extend(name.as_bytes());
        written.extend(0u32.to_le_bytes());
        [made as i64, v.latent as i64, 1, 1].iter().for_each(|d| written.extend(d.to_le_bytes()));
        all.iter().for_each(|x| written.extend(x.to_le_bytes()));
        (0..5).for_each(|i| worst[i] = worst[i].max(gaps[i]));
        steps += count;
        pieces += 1;
    }
    if pieces == 0 {
        return Err(std::io::Error::other("the dump holds no piece of text (f0.tokens)"));
    }
    if let Some(out) = out {
        std::fs::write(out, &written)?;
    }
    if let Some(sound) = sound {
        audio::save_wav(sound, &heard, v.rate)?;
        let length = heard.len() as f64 / v.rate as f64;
        println!("{length:.2} s of sound written to {}, made in {whole:.1} s ({:.2} s per second of sound, comparisons included)", sound.display(), whole / length.max(1e-9));
    }
    let per = |s: f64, count: usize| count as f64 / s.max(1e-9);
    println!("speed, brick by brick: language model {:.1} steps/s, diffusion head {:.2} slices/s, aggregator {:.1} slices/s, sound decoder {:.2} s per second of sound", per(spent[0], steps - pieces), per(spent[1], steps), per(spent[2], steps - pieces), spent[3] / seconds.max(1e-9));
    println!("voice: {steps} slices over {pieces} pieces of text; largest gaps with the official program: language model {:.6}, diffusion head {:.6}, aggregator {:.6}, sound decoder {:.6}, all together {:.6}; wrong stops {wrong_stops}", worst[0], worst[1], worst[2], worst[4], worst[3]);
    Ok(())
}

/// `qk speak <voice.gguf> <sound.wav> <text> [--language fr] [--voice name] [--seed N] [--steps N] [--play] [--raw]`:
/// says a text with the voice of Ming and writes the sound to a WAV file (`--play`: and plays it).
/// The text is first made speakable (list marks dropped, numbers in words); `--raw` says it as it is written.
fn speak(model: &Path, sound: &Path, mut rest: Vec<String>) -> std::io::Result<()> {
    use std::time::Instant;
    let language = option(&mut rest, "--language");
    let name = option(&mut rest, "--voice").unwrap_or_else(|| voice_text::VOICE.into());
    let seed = match option(&mut rest, "--seed") {
        Some(seed) => seed.parse().map_err(|_| std::io::Error::other("--seed expects a whole number"))?,
        None => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64 % 1_000_000),
    };
    let play = rest.iter().position(|a| a == "--play").map(|at| rest.remove(at)).is_some();
    let raw = rest.iter().position(|a| a == "--raw").map(|at| rest.remove(at)).is_some();
    let mut v = voice::Voice::open(weights::WeightStore::open(model, None)?)?;
    voice_steps(&mut rest, &mut v)?;
    let text = rest.join(" ");
    let text = if raw { text } else { voice_text::spoken(&text, language.as_deref()) };
    let tok = tok::Tokenizer::load(&v.store.g)?;
    // With QK_PROFILE=1: the time of each brick and of each kind of product (the bricks contain the products).
    if std::env::var_os("QK_PROFILE").is_some() {
        calc::profile_on();
    }
    let start = Instant::now();
    let mut last = Instant::now();
    let wave = v.speak(&tok, &text, language.as_deref(), &name, seed, &mut |piece, sound| {
        eprintln!("[{:5.2} s of sound in {:5.1} s] {piece}", sound.len() as f64 / v.rate as f64, last.elapsed().as_secs_f64());
        last = Instant::now();
    })?;
    if wave.is_empty() {
        return Err(std::io::Error::other("nothing to say in this text"));
    }
    audio::save_wav(sound, &wave, v.rate)?;
    let (length, spent) = (wave.len() as f64 / v.rate as f64, start.elapsed().as_secs_f64());
    println!("{length:.2} s of sound in {spent:.1} s ({:.2} s per second of sound), seed {seed} → {}", spent / length, sound.display());
    let mut profile = calc::profile();
    profile.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, seconds, calls) in profile {
        println!("{seconds:8.2} s  {:6.3} s per second of sound  {calls:7} calls  {name}", seconds / length);
    }
    if play && !audio::play(sound) {
        eprintln!("the sound could not be played on this machine");
    }
    Ok(())
}

/// `qk voice-prompt <voice.gguf> <corpus> <out.txt> [language] [voice]`: for each text of the
/// corpus, a line with what the voice's language model would read: the tokens of each piece,
/// the pieces separated by `;`. Compared with the official program by `gates/vm5_voix.py`.
fn voice_prompt(model: &Path, corpus: &Path, out: &Path, language: Option<&str>, name: &str) -> std::io::Result<()> {
    let t = tok::Tokenizer::load(&Gguf::open(model)?)?;
    let data = std::fs::read(corpus)?;
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let (mut at, mut texts, mut made) = (0, 0, 0);
    while at + 4 <= data.len() {
        let len = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let text = String::from_utf8_lossy(&data[at + 4..at + 4 + len]);
        let pieces: Vec<String> = voice_text::pieces(voice_text::unlabelled(&text))
            .iter()
            .map(|piece| voice_text::prompt(&t, piece, language, name).iter().map(u32::to_string).collect::<Vec<_>>().join(" "))
            .collect();
        writeln!(w, "{}", pieces.join(";"))?;
        at += 4 + len;
        texts += 1;
        made += pieces.len();
    }
    println!("{texts} texts, {made} pieces");
    Ok(())
}

/// `talk`, for a model of the family `F`.
fn talk_with<F: dialogue::Family>(m: &F, model: &Path, args: &[String], serve: bool) -> std::io::Result<()> {
    let tok = tok::Tokenizer::load(m.gguf())?;
    let mut r = dialogue::Settings::of(m.gguf());
    r.effort = F::EFFORT.into();
    let (mut port, mut system) = (8080, None);
    let mut args = args.to_vec();
    let speaker = Speaker::of(&mut args)?;
    // --mic: each question is spoken into the microphone, between two presses of Enter
    let mic = args.iter().position(|a| a == "--mic").map(|at| args.remove(at)).is_some();
    let rest = options(&args, &mut r, &mut port, &mut system)?;
    // A question spoken into the microphone is presented as the official example presents a
    // spoken question: its system prompt (which asks not to repeat the request) and reasoning
    // on. Without them the small model often writes the question back instead of answering.
    // One line is added, since the answer is meant to be said aloud.
    if mic {
        if system.is_none() {
            system = Some(format!("{}\n{ALOUD}", ming_talk::LISTEN));
        }
        if !args.iter().any(|a| a == "--reasoning") && F::EFFORTS.contains(&"high") {
            r.effort = "high".into();
        }
    }
    if !F::EFFORTS.contains(&r.effort.as_str()) {
        return Err(std::io::Error::other(format!("--reasoning: this model knows {}", F::EFFORTS.join(", "))));
    }
    if serve {
        if F::SAVES {
            // without an explicit setting, the server keeps its saved reads next to the model
            let kept = saved::DIR.get_or_init(|| model.parent().map(|d| d.join("qk-saved")));
            match kept {
                Some(dir) => eprintln!("saved reads kept in {}", dir.display()),
                None => eprintln!("saved reads off"),
            }
        }
        return server::serve(m, &tok, &r, port);
    }
    let mut messages: Vec<dialogue::Message> = Vec::new();
    if let Some(text) = system {
        messages.push(dialogue::Message::text("system", text, String::new()));
    }
    let mut mem = F::Mem::default();
    let once = rest.first().cloned();
    let mut warmed = false;
    loop {
        let question = match &once {
            Some(q) => q.clone(),
            None if mic => {
                // before the first question: the ear, the start of the prompt and the voice
                // are made ready while the user gets ready and speaks
                let mut warm = || {
                    let with = |text: &str| {
                        let mut all = messages.clone();
                        all.push(dialogue::Message::text("user", text.into(), String::new()));
                        dialogue::tokens(&tok, &F::render(&all, &[], &r.effort))
                    };
                    let (a, b) = (with("a"), with("b"));
                    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
                    let ready = m.prepare(&mut mem, &a[..same]).and_then(|_| speaker.as_ref().map_or(Ok(()), Speaker::warm));
                    if let Err(e) = ready {
                        eprintln!("nothing could be made ready in advance: {e}");
                    }
                };
                let first = std::mem::replace(&mut warmed, true);
                match aloud::question(&mut if first { None } else { Some(&mut warm) })? {
                    Some(file) => file,
                    None => return Ok(()),
                }
            }
            None => {
                eprint!("\n> ");
                let mut line = String::new();
                std::io::stdin().read_line(&mut line)?;
                line.trim().to_string()
            }
        };
        if question.is_empty() {
            return Ok(());
        }
        let asked = std::time::Instant::now();
        // a sound file given as the question (or before it) is listened to first
        let (sound, question) = sound_of(&question);
        let mut message = dialogue::Message::text("user", question, String::new());
        if let Some(path) = sound {
            let start = std::time::Instant::now();
            match m.hear(&mut mem, &path) {
                Ok(states) => {
                    eprintln!("[sound heard in {:.1} s: {states} states]", start.elapsed().as_secs_f64());
                    message.sounds.push(states);
                }
                Err(e) if once.is_none() => {
                    eprintln!("{}: {e}", path.display());
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        messages.push(message);
        let prompt = dialogue::tokens(&tok, &F::render(&messages, &[], &r.effort));
        let (mut answer, mut thought, mut was_thinking) = (String::new(), String::new(), false);
        let (seed, queued) = (r.seed, std::sync::atomic::AtomicUsize::new(0));
        std::thread::scope(|s| -> std::io::Result<()> {
            // The voice says the answer while it is still being written: each text that ends
            // with a sentence goes to it. The writing then waits until the voice has taken that
            // text, so it stays one text ahead and leaves the processor to the voice the rest
            // of the time.
            let (to_voice, texts) = std::sync::mpsc::channel::<String>();
            let speaking = speaker.as_ref().map(|speaker| {
                let queued = &queued;
                s.spawn(move || speaker.say(texts, queued, seed, asked))
            });
            let hand = |text: String| {
                let Some(voice) = &speaking else { return };
                if text.trim().is_empty() {
                    return;
                }
                queued.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let _ = to_voice.send(text);
                while queued.load(std::sync::atomic::Ordering::Relaxed) > 0 && !voice.is_finished() {
                    std::thread::sleep(std::time::Duration::from_millis(4));
                }
            };
            let mut cut = Cut::default();
            let report = m.write(&tok, &mut mem, &prompt, &mut r, |text, thinking| {
                // reasoning is displayed in grey, the response normally
                let mut out = std::io::stdout();
                if thinking != was_thinking {
                    let _ = write!(out, "{}", if thinking { "\x1b[90m" } else { "\x1b[0m\n" });
                    was_thinking = thinking;
                }
                if thinking { thought.push_str(text) } else { answer.push_str(text) }
                let _ = write!(out, "{text}");
                let shown = out.flush().is_ok();
                if !thinking {
                    if let Some(ready) = cut.push(text) {
                        hand(ready);
                    }
                }
                shown
            });
            hand(cut.rest());
            drop(to_voice);
            println!("{}", if was_thinking { "\x1b[0m" } else { "" });
            if let Ok(report) = &report {
                eprintln!(
                    "[{} prompt tokens, {} read in {:.1} s; {} tokens written in {:.1} s, {:.2} tokens/s; {:.0} % of experts already in memory{}]",
                    report.prompt,
                    report.read,
                    report.read_s,
                    report.written,
                    report.write_s,
                    report.written as f64 / report.write_s.max(1e-9),
                    100.0 * report.cache.hits as f64 / (report.cache.hits + report.cache.misses).max(1) as f64,
                    if report.finish == "length" { "; stopped by the --max limit" } else { "" }
                );
            }
            let said = speaking.map_or(Ok(()), |voice| voice.join().expect("the voice stopped by itself"));
            report.map(|_| ())?;
            said
        })?;
        if once.is_some() {
            return Ok(());
        }
        messages.push(dialogue::Message::text("assistant", answer, thought));
    }
}

/// `qk bench <model.gguf> <questions.txt> [tokens per question]`: the speed measurement of
/// phase 0, redone with qk. Same questions, same presentation to the model, same sampling
/// settings as for llama.cpp (`p0_trace.cpp`); each question starts from an empty memory.
/// Also says where the time goes: compute, SSD reads, SSD wait.
fn measure(model: &Path, file: &Path, words: usize) -> std::io::Result<()> {
    use dialogue::Part::{Ctl, Txt};
    let start = std::time::Instant::now();
    let store = weights::WeightStore::open(model, MTP.get().map(|p| p.as_path()))?;
    let cache_gb = *CACHE_GB.get().unwrap_or(&4.0);
    if nemo::is(&store) {
        return measure_nemo(nemo::Nemo::open(store, cache_gb)?, file, words, start);
    }
    let m = model::Model::open(store, cache_gb)?;
    let tok = tok::Tokenizer::load(&m.store.g)?;
    let text = std::fs::read_to_string(file)?;
    if std::env::var_os("QK_PROFILE").is_some() {
        calc::profile_on();
    }
    let questions: Vec<(&str, String)> = text
        .split("=====")
        .filter_map(|b| b.trim().split_once('\n').map(|(kind, q)| (kind.trim(), q.trim().to_string())))
        .collect();
    let mut r = dialogue::Settings { temp: 1.0, top_k: 20, top_p: 0.95, seed: 1234, max: words, effort: "high".into(), ahead: dialogue::mtp().0, sure: dialogue::mtp().1 };
    println!("expert cache: {} slots; opened in {:.1} s", m.cache_stats().0, start.elapsed().as_secs_f64());
    let (mut written, mut secs, mut read) = (0, 0.0, 0);
    let mut all = cache::Stats::default();
    let mut clock = [0f64; 3];
    let (mut passes, mut tried, mut right) = (0, 0, 0);
    let (mut copied, mut copied_right) = (0, 0);
    let mut bytes = [0u64; 2];
    for (i, (kind, q)) in questions.iter().enumerate() {
        let parts = [Ctl("<|im_start|>"), Txt(format!("user\n{q}\n")), Ctl("<|im_end|>"), Txt("\n".into()), Ctl("<|im_start|>"), Txt("assistant\n".into()), Ctl("<think>")];
        let prompt = dialogue::tokens(&tok, &parts);
        let mut answer = String::new();
        let before = m.spent();
        let mut mem = model::Memory::default();
        let b = dialogue::write(&m, &tok, &mut mem, &prompt, &mut r, |t, _| {
            answer.push_str(t);
            true
        })?;
        // the fingerprint of the tokens written: two identical responses have the same one
        let print = mem.tokens[prompt.len()..].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x0100_0000_01b3));
        (passes, tried, right) = (passes + b.passes, tried + b.tried, right + b.right);
        (copied, copied_right) = (copied + b.copied, copied_right + b.copied_right);
        bytes = [bytes[0] + b.bytes[0], bytes[1] + b.bytes[1]];
        let c = b.cache;
        println!(
            "[{}/{}] {kind:<5} question {:4} tokens, answer {:4} tokens, {:.2} tokens/s | experts found {:.1} %",
            i + 1,
            questions.len(),
            b.prompt,
            b.written,
            b.written as f64 / b.write_s.max(1e-9),
            100.0 * c.hits as f64 / (c.hits + c.misses).max(1) as f64
        );
        println!("        fingerprint {print:016x}");
        println!("        start: {}", answer.chars().take(160).map(|ch| if ch == '\n' || ch == '\r' { ' ' } else { ch }).collect::<String>());
        // reading the question counts in these three durations, not in the generation speed
        (0..3).for_each(|k| clock[k] += m.spent()[k] - before[k]);
        written += b.written;
        read += b.prompt;
        secs += b.write_s;
        all = all + c;
    }
    let per = |s: f64| 1000.0 * s / written.max(1) as f64;
    println!("{read} tokens read, {written} tokens generated | generation {:.2} tokens/s", written as f64 / secs.max(1e-9));
    println!(
        "experts found in the cache: {:.1} %; {:.1} read from the SSD per token",
        100.0 * all.hits as f64 / (all.hits + all.misses).max(1) as f64,
        all.misses as f64 / written.max(1) as f64
    );
    println!(
        "per token: {:.1} ms in all, of which {:.1} ms waiting for the SSD; the SSD read for {:.1} ms (reads added up)",
        per(secs),
        per(all.wait_s),
        per(all.disk_s)
    );
    println!(
        "weights gone through the products: {:.3} GB per token written, {:.3} GB per token read",
        bytes[1] as f64 / 1e9 / written.max(1) as f64,
        bytes[0] as f64 / 1e9 / read.max(1) as f64
    );
    if all.ahead > 0 {
        println!(
            "read ahead: {:.1} experts per token, {:.1} % of them asked for by their layer; {:.1} per token not landed in time, {:.1} ms waited for them",
            all.ahead as f64 / written.max(1) as f64,
            100.0 * all.ahead_used as f64 / all.ahead as f64,
            all.ahead_late as f64 / written.max(1) as f64,
            per(all.ahead_wait_s)
        );
    }
    if copied > 0 {
        println!(
            "copied from the conversation: {copied} tokens proposed, {copied_right} right ({:.1} %); {:.2} tokens per pass ({passes} passes)",
            100.0 * copied_right as f64 / copied as f64,
            written as f64 / passes.max(1) as f64
        );
    }
    if m.mtp.is_some() {
        println!(
            "MTP module: {:.2} tokens per pass ({passes} passes), {tried} tokens proposed, {right} right ({:.1} %)",
            written as f64 / passes.max(1) as f64,
            100.0 * right as f64 / tried.max(1) as f64
        );
    }
    let total: f64 = clock.iter().sum();
    println!(
        "compute, reading the questions included: attention {:.0} %, experts {:.0} %, output {:.0} %",
        100.0 * clock[0] / total,
        100.0 * clock[1] / total,
        100.0 * clock[2] / total
    );
    // With QK_PROFILE=1: the time of each operation, including reading the questions. The
    // "blocks" contain the "products": the lines do not add up.
    let mut ops = calc::profile();
    ops.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, secs, calls) in ops {
        println!("  {:7.1} ms per token, {:6.0} calls per token: {name}", per(secs), calls as f64 / written.max(1) as f64);
    }
    Ok(())
}

/// `bench` for a NemoChonk model: same questions, same sampling settings, same report. Each
/// question is presented as Mistral's chat template does, and starts from an empty memory.
fn measure_nemo(m: nemo::Nemo, file: &Path, words: usize, start: std::time::Instant) -> std::io::Result<()> {
    let tok = tok::Tokenizer::load(&m.store.g)?;
    let text = std::fs::read_to_string(file)?;
    if std::env::var_os("QK_PROFILE").is_some() {
        calc::profile_on();
    }
    let questions: Vec<(&str, String)> = text
        .split("=====")
        .filter_map(|b| b.trim().split_once('\n').map(|(kind, q)| (kind.trim(), q.trim().to_string())))
        .collect();
    let mut r = dialogue::Settings { temp: 1.0, top_k: 20, top_p: 0.95, seed: 1234, max: words, effort: "high".into(), ahead: 0, sure: 0.0 };
    let eos = m.store.g.u64("tokenizer.ggml.eos_token_id")? as u32;
    println!("expert cache: {} slots; opened in {:.1} s", m.cache_stats().0, start.elapsed().as_secs_f64());
    let (mut written, mut secs, mut read, mut read_s) = (0, 0.0, 0, 0.0);
    let mut bytes = [0u64; 2];
    let mut all = cache::Stats::default();
    let mut clock = [0f64; 3];
    for (i, (kind, q)) in questions.iter().enumerate() {
        let prompt = dialogue::tokens(&tok, &mistral::render(&[dialogue::Message::text("user", q.clone(), String::new())], &[], "high"));
        let before = m.spent();
        let mut mem = nemo::Memory::default();
        let (reading, bytes_start) = (std::time::Instant::now(), calc::weight_bytes());
        m.read_more(&mut mem, &prompt, |_| ())?;
        read_s += reading.elapsed().as_secs_f64();
        let bytes_read = calc::weight_bytes();
        let (writing, cache_before) = (std::time::Instant::now(), m.cache_stats().1);
        let mut answer = Vec::new();
        let mut n = 0;
        while n < r.max {
            let id = r.pick(&m.logits(&mem.last)?);
            if id == eos {
                break;
            }
            answer.extend(tok.piece(id));
            m.read_more(&mut mem, &[id], |_| ())?;
            n += 1;
        }
        let (write_s, c) = (writing.elapsed().as_secs_f64(), m.cache_stats().1 - cache_before);
        bytes = [bytes[0] + bytes_read - bytes_start, bytes[1] + calc::weight_bytes() - bytes_read];
        // the fingerprint of the tokens written: two identical responses have the same one
        let print = mem.tokens[prompt.len()..].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x0100_0000_01b3));
        println!(
            "[{}/{}] {kind:<5} question {:4} tokens, answer {n:4} tokens, {:.2} tokens/s | experts found {:.1} %",
            i + 1,
            questions.len(),
            prompt.len(),
            n as f64 / write_s.max(1e-9),
            100.0 * c.hits as f64 / (c.hits + c.misses).max(1) as f64
        );
        println!("        fingerprint {print:016x}");
        println!("        start: {}", String::from_utf8_lossy(&answer).chars().take(160).map(|ch| if ch == '\n' || ch == '\r' { ' ' } else { ch }).collect::<String>());
        // reading the question counts in these three durations, not in the generation speed
        (0..3).for_each(|k| clock[k] += m.spent()[k] - before[k]);
        written += n;
        read += prompt.len();
        secs += write_s;
        all = all + c;
    }
    let per = |s: f64| 1000.0 * s / written.max(1) as f64;
    println!("{read} tokens read, {written} tokens generated | generation {:.2} tokens/s", written as f64 / secs.max(1e-9));
    println!("questions read at {:.1} tokens/s", read as f64 / read_s.max(1e-9));
    println!(
        "experts found in the cache: {:.1} %; {:.1} read from the SSD per token",
        100.0 * all.hits as f64 / (all.hits + all.misses).max(1) as f64,
        all.misses as f64 / written.max(1) as f64
    );
    println!(
        "per token: {:.1} ms in all, of which {:.1} ms waiting for the SSD; the SSD read for {:.1} ms (reads added up)",
        per(secs),
        per(all.wait_s),
        per(all.disk_s)
    );
    println!(
        "weights gone through the products: {:.3} GB per token written, {:.3} GB per token read",
        bytes[1] as f64 / 1e9 / written.max(1) as f64,
        bytes[0] as f64 / 1e9 / read.max(1) as f64
    );
    let total: f64 = clock.iter().sum();
    println!(
        "compute, reading the questions included: mixers and attention {:.0} %, feed-forward {:.0} %, output {:.0} %",
        100.0 * clock[0] / total,
        100.0 * clock[1] / total,
        100.0 * clock[2] / total
    );
    let mut ops = calc::profile();
    ops.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, secs, calls) in ops {
        println!("  {:7.1} ms per token, {:6.0} calls per token: {name}", per(secs), calls as f64 / written.max(1) as f64);
    }
    Ok(())
}

/// Probability that sampling (top 20, without the `top_p` cut) gives to `id`, and the preferred token.
fn chance(logits: &[f32], id: u32, temp: f32) -> (f32, u32) {
    let mut best: Vec<u32> = (0..logits.len() as u32).collect();
    let by_note = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    best.select_nth_unstable_by(19, by_note);
    best.truncate(20);
    best.sort_unstable_by(by_note);
    let top = logits[best[0] as usize];
    let w = |i: u32| ((logits[i as usize] - top) / temp.max(1e-3)).exp();
    let total: f32 = best.iter().map(|&i| w(i)).sum();
    (if best.contains(&id) { w(id) / total } else { 0.0 }, best[0])
}

/// `qk --mtp <module.gguf> bets <model.gguf> <questions> [tokens] [temperature]`: writes the
/// responses token by token, like `bench`, and at each token asks the MTP module for its drafts
/// for the next two tokens. Counts how many are right: that figure tells whether
/// verifying several tokens per pass can save time. Nothing is accelerated here.
fn bet_stats(model: &Path, file: &Path, words: usize, temp: f32) -> std::io::Result<()> {
    use dialogue::Part::{Ctl, Txt};
    let m = open(model)?;
    let tok = tok::Tokenizer::load(&m.store.g)?;
    let text = std::fs::read_to_string(file)?;
    let questions: Vec<(&str, String)> = text
        .split("=====")
        .filter_map(|b| b.trim().split_once('\n').map(|(kind, q)| (kind.trim(), q.trim().to_string())))
        .collect();
    let mut r = dialogue::Settings { temp, top_k: 20, top_p: 0.95, seed: 1234, max: words, effort: "high".into(), ahead: 0, sure: 0.0 };
    let ends = [tok.id("<|im_end|>"), tok.id("<|endoftext|>")];
    // Per draft: (depth, sampled with the same randomness as the main model, the module's preferred,
    // probability the module gave to its sample, index of the targeted token).
    struct Bet {
        depth: usize,
        drawn: u32,
        liked: u32,
        sure: f32,
        at: usize,
    }
    // [depth]: drafts judged, sample right, preferred right; depth 2 judged
    // only when the depth-1 draft was right.
    let mut score = [[0usize; 3]; 2];
    let bounds = [0.0f32, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99];
    let mut by_sure = vec![[0usize; 2]; bounds.len()];
    let (mut block_s, mut out_s, mut steps, mut total) = (0f64, 0f64, 0usize, 0usize);
    let (mut short_s, mut same, mut sure_same) = (0f64, 0usize, [[0usize; 2]; 2]);
    for (kind, q) in &questions {
        let parts = [Ctl("<|im_start|>"), Txt(format!("user\n{q}\n")), Ctl("<|im_end|>"), Txt("\n".into()), Ctl("<|im_start|>"), Txt("assistant\n".into()), Ctl("<think>")];
        let prompt = dialogue::tokens(&tok, &parts);
        let mut mem = model::Memory::default();
        m.read_layers(&mut mem, &prompt, 128, &[], &mut |_| {})?;
        let mut bets: Vec<Bet> = Vec::new();
        // was draft 1 for the previous token right? and the one for this token?
        let (mut before_ok, mut this_ok) = (false, false);
        let mut local = [[0usize; 3]; 2];
        for n in 0..words {
            let id = r.pick(&m.logits(&mem.last)?);
            // the drafts that targeted this token
            bets.retain(|b| {
                if b.at != n {
                    return true;
                }
                if b.depth == 0 || before_ok {
                    local[b.depth][0] += 1;
                    local[b.depth][1] += (b.drawn == id) as usize;
                    local[b.depth][2] += (b.liked == id) as usize;
                }
                if b.depth == 0 {
                    this_ok = b.drawn == id;
                    for (k, &min) in bounds.iter().enumerate() {
                        if b.sure >= min {
                            by_sure[k][0] += 1;
                            by_sure[k][1] += (b.drawn == id) as usize;
                        }
                    }
                }
                false
            });
            before_ok = this_ok;
            if ends.contains(&Some(id)) {
                break;
            }
            total += 1;
            // The module drafts token n + 1, sampled with the randomness the main model will use for it.
            let clock = std::time::Instant::now();
            let res = m.draft(&mut mem, id)?;
            let norm = m.mtp_head(&res)?;
            block_s += clock.elapsed().as_secs_f64();
            let clock = std::time::Instant::now();
            let notes = m.logits(&norm)?;
            out_s += clock.elapsed().as_secs_f64();
            steps += 1;
            // the same draft from the shortlisted scores: does it land on the same token?
            let clock = std::time::Instant::now();
            let (ids, brief) = m.shortlist(&norm)?;
            short_s += clock.elapsed().as_secs_f64();
            let (full, short) = (r.clone().pick_sure(&notes), r.clone().pick_sure(&brief));
            let short = (ids[short.0 as usize], short.1);
            same += (full.0 == short.0) as usize;
            let in_short = |min: f32| full.1 >= min;
            (0..2).for_each(|k| {
                if in_short([0.0, 0.7][k]) {
                    sure_same[k][0] += 1;
                    sure_same[k][1] += (full.0 == short.0 && short.1 >= [0.0, 0.7][k]) as usize;
                }
            });
            let mut ahead = r.clone();
            let drawn = ahead.pick(&notes);
            let (sure, liked) = chance(&notes, drawn, temp);
            bets.push(Bet { depth: 0, drawn, liked, sure, at: n + 1 });
            // Then token n + 2, from its own draft, on a copy of its memory.
            let mut st = mem.draft_state();
            let res2 = m.mtp_block(&mut st, &[drawn], &res)?;
            let notes2 = m.logits(&m.mtp_head(&res2)?)?;
            let drawn2 = ahead.pick(&notes2);
            let (sure2, liked2) = chance(&notes2, drawn2, temp);
            bets.push(Bet { depth: 1, drawn: drawn2, liked: liked2, sure: sure2, at: n + 2 });
            m.read(&mut mem, &[id], |_| {})?;
        }
        println!(
            "{kind:<5}: token after next right {:.1} % ({} of {}), the one after that {:.1} % ({} of {})",
            100.0 * local[0][1] as f64 / local[0][0].max(1) as f64,
            local[0][1],
            local[0][0],
            100.0 * local[1][1] as f64 / local[1][0].max(1) as f64,
            local[1][1],
            local[1][0]
        );
        (0..2).for_each(|d| (0..3).for_each(|k| score[d][k] += local[d][k]));
    }
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!("{total} tokens written, temperature {temp}");
    println!("proposal 1 (drawn with the main model's randomness): right {:.1} % ({} of {})", pct(score[0][1], score[0][0]), score[0][1], score[0][0]);
    println!("proposal 1 (the module's top token)                : right {:.1} %", pct(score[0][2], score[0][0]));
    println!("proposal 2, when proposal 1 is right               : right {:.1} % ({} of {}); top token {:.1} %", pct(score[1][1], score[1][0]), score[1][1], score[1][0], pct(score[1][2], score[1][0]));
    println!("by the probability the module gave to its proposal 1:");
    for (k, &min) in bounds.iter().enumerate() {
        println!("  at least {:4.2}: {:5.1} % of tokens, right {:.1} %", min, pct(by_sure[k][0], score[0][0]), pct(by_sure[k][1], by_sure[k][0]));
    }
    println!(
        "shortlisted scores: same proposal {:.1} %; among proposals sure at 0.7, still sure {:.1} %; {:.2} ms instead of {:.2}",
        pct(same, steps),
        pct(sure_same[1][1], sure_same[1][0]),
        1000.0 * short_s / steps.max(1) as f64,
        1000.0 * out_s / steps.max(1) as f64
    );
    println!("cost per token: module block {:.1} ms, vocabulary scores {:.1} ms", 1000.0 * block_s / steps.max(1) as f64, 1000.0 * out_s / steps.max(1) as f64);
    Ok(())
}

/// `qk template <model.gguf> <conversation.json> [effort]`: prints the text presented to the model
/// for a conversation, and its token ids. Used to compare our hand-written chat template
/// with the file's. The conversation is a list of messages, or an object
/// `{"messages": [...], "tools": [...]}`.
fn template(model: &Path, file: &Path, effort: &str) -> std::io::Result<()> {
    let g = Gguf::open(model)?;
    let tok = tok::Tokenizer::load(&g)?;
    let conv = json::J::parse(&std::fs::read_to_string(file)?)?;
    let list = if conv.has("messages") { conv.get("messages") } else { &conv };
    let messages = list.arr().iter().map(dialogue::Message::of).collect::<Result<Vec<_>, _>>().map_err(std::io::Error::other)?;
    let tools = dialogue::tool_specs(conv.get("tools")).map_err(std::io::Error::other)?;
    let parts = match g.meta.get("general.architecture").and_then(Val::as_str) {
        Some("nemochonk") => mistral::render(&messages, &tools, effort),
        Some("ming") => ming_talk::render(&messages, &tools, effort),
        _ => dialogue::render(&messages, &tools, effort),
    };
    let mut out = std::io::stdout();
    for p in &parts {
        match p {
            dialogue::Part::Ctl(s) => out.write_all(s.as_bytes())?,
            dialogue::Part::Txt(s) => out.write_all(s.as_bytes())?,
            dialogue::Part::Raw(_) => {}
        }
    }
    writeln!(out, "\n--- tokens ---\n{:?}", dialogue::tokens(&tok, &parts))
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--cache") {
        match args.get(i + 1).and_then(|v| v.parse::<f64>().ok()) {
            Some(gb) if gb >= 0.0 => drop(CACHE_GB.set(gb)),
            _ => {
                eprintln!("error: --cache expects a size in GB, for example --cache 4");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    if let Some(i) = args.iter().position(|a| a == "--mtp") {
        match args.get(i + 1) {
            Some(file) => drop(MTP.set(file.into())),
            None => {
                eprintln!("error: --mtp expects the MTP module file");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    for (name, store, scale) in [("--ahead", &dialogue::AHEAD, 1.0), ("--sure", &dialogue::SURE, 1000.0), ("--shortlist", &model::SHORT, 1.0), ("--lookahead", &model::LOOKAHEAD, 1.0), ("--prefer-cached", &model::PREFER, 1000.0), ("--lookup", &dialogue::LOOKUP, 1.0)] {
        if let Some(i) = args.iter().position(|a| a == name) {
            match args.get(i + 1).and_then(|v| v.parse::<f64>().ok()) {
                Some(v) if v >= 0.0 => store.store((v * scale).round() as usize, std::sync::atomic::Ordering::Relaxed),
                _ => {
                    eprintln!("error: {name} expects a number (--ahead 2: two tokens proposed per pass; --sure 0.7: only proposals at least 70 % sure; --shortlist 256: the module scores its 256 best tokens, 0: the whole vocabulary; --lookahead 6: the 6 likeliest experts of the next layer are read ahead, 0: none; --prefer-cached 0.25: experts already in memory have their router score raised by 0.25, which changes the answers, 0: no; --lookup 16: up to 16 tokens per pass are copied from the conversation when it repeats itself, then checked by the model, 0: none)");
                    return ExitCode::from(2);
                }
            }
            args.drain(i..i + 2);
        }
    }
    if let Some(i) = args.iter().position(|a| a == "--keep-reasoning") {
        args.remove(i);
        server::KEEP.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(i) = args.iter().position(|a| a == "--saved") {
        match args.get(i + 1).map(String::as_str) {
            Some("off") => drop(saved::DIR.set(None)),
            Some(dir) => drop(saved::DIR.set(Some(dir.into()))),
            None => {
                eprintln!("error: --saved expects a directory for the saved reads, or 'off' to save none");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    if let Some(i) = args.iter().position(|a| a == "--kernel") {
        match args.get(i + 1).map(String::as_str) {
            Some("simple") => kernels::FORCED.store(1, std::sync::atomic::Ordering::Relaxed),
            Some("avx2") if kernels::Avx2::detect().is_some() => kernels::FORCED.store(2, std::sync::atomic::Ordering::Relaxed),
            Some("avx2") => {
                eprintln!("error: --kernel avx2: this processor lacks AVX2, FMA or F16C");
                return ExitCode::from(2);
            }
            Some("fast") => {}
            _ => {
                eprintln!("error: --kernel expects simple, fast or avx2");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    if let Some(i) = args.iter().position(|a| a == "--key") {
        match args.get(i + 1) {
            Some(key) if !key.is_empty() => drop(server::KEY.set(key.clone())),
            _ => {
                eprintln!("error: --key expects the secret the requests must carry");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    } else if let Ok(key) = std::env::var("QK_KEY") {
        if !key.is_empty() {
            drop(server::KEY.set(key));
        }
    }
    if let Some(i) = args.iter().position(|a| a == "--public") {
        server::PUBLIC.store(true, std::sync::atomic::Ordering::Relaxed);
        args.remove(i);
    }
    if let Some(i) = args.iter().position(|a| a == "--device") {
        match args.get(i + 1).map(String::as_str) {
            Some("auto") => {}
            Some("cpu") => gpu::WANT.store(1, std::sync::atomic::Ordering::Relaxed),
            Some("gpu") => gpu::WANT.store(2, std::sync::atomic::Ordering::Relaxed),
            _ => {
                eprintln!("error: --device expects auto (an NVIDIA card if there is one), cpu or gpu");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    if let Some(i) = args.iter().position(|a| a == "--threads") {
        match args.get(i + 1).and_then(|v| v.parse::<usize>().ok()) {
            Some(n) if n >= 1 => threads::WANTED.store(n, std::sync::atomic::Ordering::Relaxed),
            _ => {
                eprintln!("error: --threads expects a number of compute threads, for example --threads 6");
                return ExitCode::from(2);
            }
        }
        args.drain(i..i + 2);
    }
    let run = match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("kernels"), None) => kernels::check(),
        (Some("card"), None) => gpu::check(false),
        (Some("card"), Some(what)) if what == "exp" => gpu::check(true),
        (Some("probe"), None) => probe::run(),
        (Some("convert"), Some(dir)) if args.len() >= 4 => convert::run(Path::new(dir), Path::new(&args[3]), args.get(4).map(String::as_str)),
        (Some("speak"), Some(model)) if args.len() >= 5 => speak(Path::new(model), Path::new(&args[3]), args[4..].to_vec()),
        (Some("voice-prompt"), Some(model)) if args.len() >= 5 => {
            voice_prompt(Path::new(model), Path::new(&args[3]), Path::new(&args[4]), args.get(5).map(String::as_str).filter(|l| *l != "-"), args.get(6).map_or(voice_text::VOICE, String::as_str))
        }
        (Some("voice"), Some(model)) if args.len() >= 4 => voice_check(Path::new(model), Path::new(&args[3]), args.get(4).map(Path::new), args.get(5).map(Path::new)),
        (Some("hear"), Some(model)) if args.len() >= 5 => hear(Path::new(model), Path::new(&args[3]), Path::new(&args[4]), args.get(5).and_then(|s| s.parse().ok())),
        (Some("info"), Some(model)) => info(Path::new(model), args.len() > 3),
        (Some("tok"), Some(model)) if args.len() >= 5 => {
            tok(Path::new(model), Path::new(&args[3]), Path::new(&args[4]), args.get(5).is_some_and(|a| a == "special"))
        }
        (Some("verify"), Some(model)) if args.len() >= 4 => verify(Path::new(model), Path::new(&args[3]), args.get(4).is_some_and(|a| a == "force")),
        (Some("chain"), Some(model)) if args.len() >= 4 => chain(Path::new(model), Path::new(&args[3])),
        (Some("agree"), Some(model)) if args.len() >= 4 => {
            agreement(Path::new(model), Path::new(&args[3]), args.get(4), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0))
        }
        (Some("template"), Some(model)) if args.len() >= 4 => template(Path::new(model), Path::new(&args[3]), args.get(4).map_or("high", String::as_str)),
        (Some("bench"), Some(model)) if args.len() >= 4 => measure(Path::new(model), Path::new(&args[3]), args.get(4).and_then(|s| s.parse().ok()).unwrap_or(600)),
        (Some("bets"), Some(model)) if args.len() >= 4 => {
            bet_stats(Path::new(model), Path::new(&args[3]), args.get(4).and_then(|s| s.parse().ok()).unwrap_or(300), args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1.0))
        }
        (Some(cmd @ ("chat" | "serve")), Some(model)) => talk(Path::new(model), &args[3..], cmd == "serve"),
        _ => {
            eprintln!("usage: qk chat <model.gguf> [question] [--reasoning off|low|high|xhigh] [--temp T] [--max N] [--seed N] [--system text] [--mic] [--speak voice.gguf [--language fr] [--steps N] [--sound answer.wav] [--silent]]\n       qk speak <voice.gguf> <sound.wav> <text> [--language fr] [--voice name] [--seed N] [--steps N] [--play] [--raw]\n       qk serve <model.gguf> [--port 8080] [same options]\n       qk info <model.gguf> [tensors]\n       qk tok <model.gguf> <corpus> <output> [special]\n       qk verify <model.gguf> <llama.cpp values> [force]\n       qk chain <model.gguf> <llama.cpp dump>\n       qk agree <model.gguf> <llama.cpp dump> [output] [tokens per chunk]\n       qk bench <model.gguf> <questions.txt> [tokens per question]\n       qk kernels\n       qk probe\n       qk convert <Ming model directory> <output.gguf> [bf16]\n       qk hear <Ming model.gguf> <sound.wav> <official dump> [tokens at most]\ncommon options: --cache <GB> for the expert cache memory (4 by default), --threads <N> for the number of compute threads (one per core by default), --mtp <module.gguf> to join the MTP module, --saved <dir>|off for the reads saved to disk, --keep-reasoning for the server to put its past responses back as it wrote them, --kernel simple for the reference computation, --kernel avx2 for the AVX2 kernel where AVX-512 is available, --device auto|cpu|gpu for where the products are computed (an NVIDIA card if there is one, by default; qk card checks it), --key <secret> for the server to answer only the requests that carry it, --public for the server to listen beyond this machine (needs a key)");
            return ExitCode::from(2);
        }
    };
    match run {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
