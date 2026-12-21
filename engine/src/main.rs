//! qk — inference engine for Qwen4-35B-A3B. Phase 2: under 8 GB.

mod ahead;
mod cache;
mod calc;
mod dialogue;
mod gguf;
mod json;
mod kernels;
mod mistral;
mod model;
mod nemo;
mod saved;
mod server;
mod threads;
mod tok;
mod unicode_data;
mod weights;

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
    eprintln!("\r{} tokens read by qk in {:.0} s", tokens.len(), start.elapsed().as_secs_f64());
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

/// `qk chat <model.gguf> [question]`: chats in the terminal. With a question, answers
/// and stops; without one, waits for your messages (empty line to quit).
/// `qk serve <model.gguf>`: opens the local OpenAI-compatible API.
fn talk(model: &Path, args: &[String], serve: bool) -> std::io::Result<()> {
    let store = weights::WeightStore::open(model, MTP.get().map(|p| p.as_path()))?;
    let cache_gb = *CACHE_GB.get().unwrap_or(&4.0);
    if nemo::is(&store) {
        talk_with(&nemo::Nemo::open(store, cache_gb)?, model, args, serve)
    } else {
        talk_with(&model::Model::open(store, cache_gb)?, model, args, serve)
    }
}

/// `talk`, for a model of the family `F`.
fn talk_with<F: dialogue::Family>(m: &F, model: &Path, args: &[String], serve: bool) -> std::io::Result<()> {
    let tok = tok::Tokenizer::load(m.gguf())?;
    let mut r = dialogue::Settings::of(m.gguf());
    let (mut port, mut system) = (8080, None);
    let rest = options(args, &mut r, &mut port, &mut system)?;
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
    loop {
        let question = match &once {
            Some(q) => q.clone(),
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
        messages.push(dialogue::Message::text("user", question, String::new()));
        let prompt = dialogue::tokens(&tok, &F::render(&messages, &[], &r.effort));
        let (mut answer, mut thought, mut was_thinking) = (String::new(), String::new(), false);
        let report = m.write(&tok, &mut mem, &prompt, &mut r, |text, thinking| {
            // reasoning is displayed in grey, the response normally
            let mut out = std::io::stdout();
            if thinking != was_thinking {
                let _ = write!(out, "{}", if thinking { "\x1b[90m" } else { "\x1b[0m\n" });
                was_thinking = thinking;
            }
            if thinking { thought.push_str(text) } else { answer.push_str(text) }
            let _ = write!(out, "{text}");
            out.flush().is_ok()
        })?;
        println!("{}", if was_thinking { "\x1b[0m" } else { "" });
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
    let mut all = cache::Stats::default();
    let mut clock = [0f64; 3];
    for (i, (kind, q)) in questions.iter().enumerate() {
        let prompt = dialogue::tokens(&tok, &mistral::render(&[dialogue::Message::text("user", q.clone(), String::new())], &[], "high"));
        let before = m.spent();
        let mut mem = nemo::Memory::default();
        let reading = std::time::Instant::now();
        m.read_more(&mut mem, &prompt, |_| ())?;
        read_s += reading.elapsed().as_secs_f64();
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
    let nemo = g.meta.get("general.architecture").and_then(Val::as_str) == Some("nemochonk");
    let parts = if nemo { mistral::render(&messages, &tools, effort) } else { dialogue::render(&messages, &tools, effort) };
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
            eprintln!("usage: qk chat <model.gguf> [question] [--reasoning off|low|high|xhigh] [--temp T] [--max N] [--seed N] [--system text]\n       qk serve <model.gguf> [--port 8080] [same options]\n       qk info <model.gguf> [tensors]\n       qk tok <model.gguf> <corpus> <output> [special]\n       qk verify <model.gguf> <llama.cpp values> [force]\n       qk chain <model.gguf> <llama.cpp dump>\n       qk agree <model.gguf> <llama.cpp dump> [output] [tokens per chunk]\n       qk bench <model.gguf> <questions.txt> [tokens per question]\n       qk kernels\ncommon options: --cache <GB> for the expert cache memory (4 by default), --threads <N> for the number of compute threads (one per core by default), --mtp <module.gguf> to join the MTP module, --saved <dir>|off for the reads saved to disk, --keep-reasoning for the server to put its past responses back as it wrote them, --kernel simple for the reference computation, --kernel avx2 for the AVX2 kernel where AVX-512 is available");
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
