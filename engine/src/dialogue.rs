//! Writing a response: the model's chat template, sampling of the next token, and the loop
//! that chains tokens together.

use crate::cache::Stats;
use crate::calc::timed;
use crate::saved;
use crate::gguf::{Gguf, Val};
use crate::json::J;
use crate::model::{Memory, Model};
use crate::tok::Tokenizer;
use std::io;
use std::time::Instant;

/// A message in the conversation. `role`: system, user, assistant or tool.
#[derive(Default, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// The reasoning of a past assistant response, if the client sends it back.
    pub reasoning: String,
    /// The tool calls of a past assistant response.
    pub calls: Vec<Call>,
    /// For a tool result: the call it answers.
    pub call_id: Option<String>,
    /// For a past assistant response the engine remembers (`--keep-reasoning`): the tokens the
    /// model wrote, from `<think>` on. They take the place of the text sent back by the client.
    pub raw: Option<Vec<u32>>,
    /// For a user message, the sounds given with it, before its text: for each, the number of
    /// states the ear gave (models that listen; see `Family::hear`).
    pub sounds: Vec<usize>,
}

/// A tool call: its name and its arguments (a JSON object, or `Null` for no arguments).
#[derive(Clone)]
pub struct Call {
    pub id: Option<String>,
    pub name: String,
    pub args: J,
    /// The arguments as the client wrote them, when it sent them as text.
    pub text: Option<String>,
}

impl Message {
    pub fn text(role: &str, content: String, reasoning: String) -> Message {
        Message { role: role.into(), content, reasoning, ..Message::default() }
    }

    /// A message from the OpenAI API. The content is a string or a list of text parts.
    pub fn of(msg: &J) -> Result<Message, String> {
        let role = msg.get("role").str().unwrap_or("");
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(format!("unknown message role: '{role}'"));
        }
        let reasoning = if msg.get("reasoning_content") != &J::Null { msg.get("reasoning_content") } else { msg.get("reasoning") };
        let mut calls = Vec::new();
        for call in msg.get("tool_calls").arr() {
            let f = if call.has("function") { call.get("function") } else { call };
            let text = f.get("arguments").str().filter(|s| !s.trim().is_empty()).map(String::from);
            let args = match f.get("arguments") {
                J::Str(s) if s.trim().is_empty() => J::Null,
                J::Str(s) => J::parse(s).map_err(|e| format!("unreadable tool call arguments: {e}"))?,
                other => other.clone(),
            };
            if !matches!(args, J::Null | J::Obj(_)) {
                return Err("tool call arguments must be an object".into());
            }
            calls.push(Call { id: call.get("id").str().map(String::from), name: f.get("name").str().unwrap_or("").into(), args, text });
        }
        Ok(Message { role: role.into(), content: text_of(msg.get("content"))?, reasoning: text_of(reasoning)?, calls, call_id: msg.get("tool_call_id").str().map(String::from), raw: None, sounds: Vec::new() })
    }
}

/// The text of a message: a string, or a list of parts whose text is kept.
fn text_of(v: &J) -> Result<String, String> {
    match v {
        J::Str(s) => Ok(s.clone()),
        J::Null => Ok(String::new()),
        J::Arr(parts) => parts
            .iter()
            .map(|p| match (p.str(), p.get("type").str()) {
                (Some(s), _) => Ok(s.to_string()),
                (None, Some("text")) => Ok(p.get("text").str().unwrap_or("").to_string()),
                (None, kind) => Err(format!("content of type '{}' not supported (text only)", kind.unwrap_or("?"))),
            })
            .collect(),
        _ => Err("unreadable message content".into()),
    }
}

/// The tools of a request, put in the form the chat template presents to the model:
/// `{"type": "function", "function": {…}}`.
pub fn tool_specs(tools: &J) -> Result<Vec<J>, String> {
    tools
        .arr()
        .iter()
        .map(|t| match t {
            J::Obj(_) if t.get("type").str() == Some("function") && t.has("function") => Ok(t.clone()),
            J::Obj(_) => Ok(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), if t.has("function") { t.get("function").clone() } else { t.clone() })])),
            _ => Err("unreadable tool: an object describing a function is expected".into()),
        })
        .collect()
}

/// The messages in the order the chat template presents them: a run of tool results is put
/// back in the order of the calls of the response that precedes it, if each one says which call
/// it answers.
fn ordered(messages: &[Message]) -> Vec<&Message> {
    fn flush<'a>(run: &mut Vec<(Option<usize>, &'a Message)>, out: &mut Vec<&'a Message>) {
        if run.iter().all(|r| r.0.is_some()) {
            run.sort_by_key(|r| r.0);
        }
        out.extend(run.drain(..).map(|r| r.1));
    }
    let (mut out, mut run, mut ids) = (Vec::new(), Vec::new(), Vec::new());
    for m in messages {
        if m.role == "tool" {
            run.push((m.call_id.as_deref().and_then(|c| ids.iter().position(|i| *i == c)), m));
        } else {
            flush(&mut run, &mut out);
            if m.role == "assistant" {
                ids = m.calls.iter().filter_map(|c| c.id.as_deref()).collect();
            }
            out.push(m);
        }
    }
    flush(&mut run, &mut out);
    out
}

/// What the chat, the API and the `template` command need from a family of models (Qwen4,
/// NemoChonk): its chat template, the form of its tool calls, and how it writes a response.
pub trait Family {
    /// What the family keeps of a conversation already read.
    type Mem: Default;
    /// The name `/v1/models` gives.
    const NAME: &'static str;
    /// In the text the model writes, what opens a tool call.
    const CALL: &'static str;
    /// The reasoning efforts its chat template knows (`--reasoning`).
    const EFFORTS: &'static [&'static str];
    /// The reasoning effort when none is asked for.
    const EFFORT: &'static str = "high";
    /// True if its reads are saved to disk (`saved`).
    const SAVES: bool;
    fn gguf(&self) -> &Gguf;
    /// The chat template: the conversation as the model reads it, up to the opening of the response.
    fn render(messages: &[Message], tools: &[J], effort: &str) -> Vec<Part>;
    /// The complete tool calls in `text`: for each, the function name and its arguments as JSON.
    fn parse_calls(text: &str, tools: &[J]) -> Vec<(String, String)>;
    /// Writes the continuation of `prompt` (see `write`).
    fn write(&self, tok: &Tokenizer, mem: &mut Self::Mem, prompt: &[u32], r: &mut Settings, emit: impl FnMut(&str, bool) -> bool) -> io::Result<Report>;
    /// The tokens in memory: the text read, then the text written.
    fn read(mem: &Self::Mem) -> &[u32];
    /// Where, in a prompt, the response begins as the model's memory holds it (`--keep-reasoning`).
    fn opening(tok: &Tokenizer, prompt: &[u32]) -> Option<usize>;
    /// Listens to a sound file for the next user message: returns the number of states heard,
    /// to be put in the message's `sounds`. Only the models that have an ear answer.
    fn hear(&self, _mem: &mut Self::Mem, _sound: &std::path::Path) -> io::Result<usize> {
        Err(io::Error::other("this model does not listen to sounds"))
    }
    /// Gets ready for a first spoken question while the user is still speaking: brings the
    /// ear's weights into memory and reads `prefix`, the start every first prompt will have.
    fn prepare(&self, _mem: &mut Self::Mem, _prefix: &[u32]) -> io::Result<()> {
        Ok(())
    }
}

impl Family for Model {
    type Mem = Memory;
    const NAME: &'static str = "qwen4-35b-a3b";
    const CALL: &'static str = "<tool_call>";
    const EFFORTS: &'static [&'static str] = &["off", "low", "high", "xhigh"];
    const SAVES: bool = true;

    fn gguf(&self) -> &Gguf {
        &self.store.g
    }

    fn render(messages: &[Message], tools: &[J], effort: &str) -> Vec<Part> {
        render(messages, tools, effort)
    }

    fn parse_calls(text: &str, tools: &[J]) -> Vec<(String, String)> {
        crate::server::parse_calls(text, tools)
    }

    fn write(&self, tok: &Tokenizer, mem: &mut Memory, prompt: &[u32], r: &mut Settings, emit: impl FnMut(&str, bool) -> bool) -> io::Result<Report> {
        write(self, tok, mem, prompt, r, emit)
    }

    fn read(mem: &Memory) -> &[u32] {
        &mem.tokens
    }

    /// The chat template opens the reasoning itself: the response begins at the last `<think>`.
    fn opening(tok: &Tokenizer, prompt: &[u32]) -> Option<usize> {
        tok.id("<think>").and_then(|id| prompt.iter().rposition(|&t| t == id))
    }
}

/// A part of the text presented to the model: a special token (`<|im_start|>`...) or plain text.
pub enum Part {
    Ctl(&'static str),
    Txt(String),
    /// Tokens given as they are: a past response, exactly as the model wrote it.
    Raw(Vec<u32>),
}

/// The Qwen4 chat template (`tokenizer.chat_template` of the file), written by hand for text
/// and tools (no images). `tools`: the tools offered to the model, already passed through
/// `tool_specs`. `effort`: xhigh, high, low or off (no reasoning).
pub fn render(messages: &[Message], tools: &[J], effort: &str) -> Vec<Part> {
    use Part::{Ctl, Txt};
    let mut out = vec![Ctl("<|im_start|>"), Txt(format!("system\nReasoning effort is set to {effort}."))];
    if !tools.is_empty() {
        let list: String = tools.iter().map(|t| t.dump() + "\n").collect();
        out.extend([
            Txt(format!("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{list}</tools>\n\nIf you choose to call a function, use exactly this format:\n")),
            Ctl("<tool_call>"),
            Txt("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n".into()),
            Ctl("</tool_call>"),
        ]);
    }
    out.extend([Ctl("<|im_end|>"), Txt("\n".into())]);
    for m in ordered(messages) {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        out.push(Ctl("<|im_start|>"));
        match role {
            "assistant" if m.raw.is_some() => out.extend([Txt("assistant\n".into()), Part::Raw(m.raw.clone().unwrap_or_default())]),
            "assistant" => {
                // a past response: its reasoning (if any), then its text
                out.extend([Txt("assistant\n".into()), Ctl("<think>"), Txt(m.reasoning.trim().into()), Ctl("</think>"), Txt(m.content.trim().into())]);
                for call in &m.calls {
                    out.extend([Ctl("<tool_call>"), Txt(format!("\n<function={}>\n", call.name))]);
                    if let J::Obj(args) = &call.args {
                        for (name, value) in args {
                            let value = value.str().map_or_else(|| value.dump(), String::from);
                            out.push(Txt(format!("<parameter={name}>\n{value}\n</parameter>\n")));
                        }
                    }
                    out.extend([Txt("</function>\n".into()), Ctl("</tool_call>")]);
                }
            }
            "tool" => out.push(Txt(format!("tool\n{}\n", m.content))),
            _ => out.push(Txt(format!("{role}\n{}", m.content))),
        }
        out.extend([Ctl("<|im_end|>"), Txt("\n".into())]);
    }
    // the opening of the response to be written
    out.extend([Ctl("<|im_start|>"), Txt("assistant\n".into()), Ctl("<think>")]);
    if effort == "off" {
        out.push(Ctl("</think>"));
    }
    out
}

/// Parts → token ids. Special tokens come from the chat template only: in the text of a
/// message, `<|im_end|>` stays ordinary text and cannot cut the conversation short.
pub fn tokens(tok: &Tokenizer, parts: &[Part]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut text = String::new();
    for p in parts {
        match p {
            Part::Txt(t) => text.push_str(t),
            Part::Ctl(name) => match tok.id(name) {
                Some(id) => {
                    out.extend(tok.encode(text.as_bytes(), false));
                    text.clear();
                    out.push(id);
                }
                None => text.push_str(name),
            },
            Part::Raw(ids) => {
                out.extend(tok.encode(text.as_bytes(), false));
                text.clear();
                out.extend(ids);
            }
        }
    }
    out.extend(tok.encode(text.as_bytes(), false));
    out
}

/// Settings for a response.
#[derive(Clone)]
pub struct Settings {
    /// Temperature: 0 always takes the preferred token; higher means more variety.
    pub temp: f32,
    /// Sampling only draws among the `top_k` highest-scoring tokens...
    pub top_k: usize,
    /// ... and among the first of those whose probabilities add up to this value.
    pub top_p: f32,
    pub seed: u64,
    /// Maximum number of tokens written.
    pub max: usize,
    pub effort: String,
    /// With the MTP module: maximum number of tokens drafted ahead per pass (0: none).
    pub ahead: usize,
    /// ... and the probability the module must give a draft token for it to be tried.
    pub sure: f32,
}

/// MTP module settings given on the command line (`--ahead`, `--sure`): the value of
/// `--sure` is kept in thousandths.
pub static AHEAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(2);
pub static SURE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(700);

/// Copying from the conversation (option `--lookup`): when the tokens being written already
/// appear earlier in the conversation, followed by something, that something is proposed and
/// the model checks it in the same pass, exactly as it checks the MTP module's drafts. This is
/// the most tokens proposed in a pass (0: no copying).
pub static LOOKUP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A copy is proposed only if at least this many tokens match, the one being written included:
/// the first number without the MTP module, the second with it (the module's own drafts are
/// right four times out of five: a copy takes their place only when it is a surer bet).
const COPY_KEY: [usize; 2] = [3, 8];

/// The tokens that followed, earlier in `known`, the tokens it ends with plus `first` (the token
/// chosen but not read yet): at most `most` of them, from the place where the longest run
/// matches (the latest of them if several do); empty if no run is `key` long.
fn copy(known: &[u32], first: u32, most: usize, key: usize) -> Vec<u32> {
    let n = known.len();
    let (mut best, mut at) = (0, 0);
    for p in (0..n).rev().filter(|&p| known[p] == first) {
        let mut run = 1;
        while run < 32 && run <= p && known[p - run] == known[n - run] {
            run += 1;
        }
        if run > best {
            (best, at) = (run, p + 1);
        }
        if best == 32 {
            break;
        }
    }
    let mut out: Vec<u32> = Vec::new();
    if best >= key {
        // the continuation may run into the tokens being written: a text that repeats itself
        for i in at..at + most {
            out.push(if i < n { known[i] } else if i == n { first } else { out[i - n - 1] });
        }
    }
    out
}

/// The MTP module settings currently in effect.
pub fn mtp() -> (usize, f32) {
    use std::sync::atomic::Ordering::Relaxed;
    (AHEAD.load(Relaxed), SURE.load(Relaxed) as f32 / 1000.0)
}

/// The seed requested by the user, made usable by `pick`. Its generator forces the seed to be
/// odd: without care, 2 and 3 would give the same sampling. An even seed is therefore mixed;
/// odd seeds keep exactly the sampling they had.
pub fn seed_from(seed: u64) -> u64 {
    if seed % 2 == 1 {
        return seed;
    }
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) | 1
}

impl Settings {
    /// The settings recommended by the model file (`general.sampling.*`).
    pub fn of(g: &Gguf) -> Settings {
        let num = |key: &str, or: f64| g.meta.get(key).and_then(Val::as_f64).unwrap_or(or);
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Settings {
            temp: num("general.sampling.temp", 1.0) as f32,
            top_k: g.u64("general.sampling.top_k").unwrap_or(20) as usize,
            top_p: num("general.sampling.top_p", 0.95) as f32,
            seed,
            max: 2048,
            effort: "high".into(),
            ahead: mtp().0,
            sure: mtp().1,
        }
    }

    /// Picks the next token from the scores of the whole vocabulary, in the order llama.cpp
    /// uses: the `top_k` best, the `top_p` cut, the temperature, then sampling.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        self.pick_sure(logits).0
    }

    /// `pick`, with the probability that sampling gave to the returned token.
    pub fn pick_sure(&mut self, logits: &[f32]) -> (u32, f32) {
        let k = self.top_k.clamp(1, logits.len());
        let mut best: Vec<u32> = (0..logits.len() as u32).collect();
        let by_note = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
        best.select_nth_unstable_by(k - 1, by_note);
        best.truncate(k);
        best.sort_unstable_by(by_note);
        let top = logits[best[0] as usize];
        let probs: Vec<f32> = best.iter().map(|&i| (logits[i as usize] - top).exp()).collect();
        let total: f32 = probs.iter().sum();
        if self.temp <= 0.0 {
            return (best[0], probs[0] / total);
        }
        let mut keep = 0;
        let mut seen = 0.0;
        while keep < k && seen < self.top_p {
            seen += probs[keep] / total;
            keep += 1;
        }
        let weights: Vec<f32> = best[..keep].iter().map(|&i| ((logits[i as usize] - top) / self.temp).exp()).collect();
        // xorshift generator: good enough to sample a token, and replayable with the same seed
        self.seed |= 1;
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        let sum = weights.iter().sum::<f32>();
        let mut r = (self.seed >> 40) as f32 / (1u64 << 24) as f32 * sum;
        for (i, w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return (best[i], w / sum);
            }
        }
        (best[keep - 1], weights[keep - 1] / sum)
    }
}

/// The report of a response.
pub struct Report {
    /// Tokens of the prompt, and how many had to be read (the others were already in memory).
    pub prompt: usize,
    pub read: usize,
    /// The fingerprint of the memory at the end of the read, from which generation starts.
    pub state: u64,
    pub written: usize,
    /// "stop": the model is done; "length": token limit reached.
    pub finish: &'static str,
    pub read_s: f64,
    pub write_s: f64,
    /// What the expert cache saw go through during generation.
    pub cache: Stats,
    /// True if the model ended its response itself (its end token), not the limit or the client.
    pub ended: bool,
    /// MTP module: passes of the main model, tokens drafted, correct drafts.
    pub passes: usize,
    pub tried: usize,
    pub right: usize,
    /// Copying from the conversation: tokens proposed, and those the model would have written itself.
    pub copied: usize,
    pub copied_right: usize,
    /// Bytes of weights the products went through (`calc::weight_bytes`): while reading the
    /// prompt, then while writing.
    pub bytes: [u64; 2],
}

/// Number of prompt tokens that go through a layer together: enough to be fast, few enough
/// that the working memory stays small whatever the prompt.
const READ_STEP: usize = 128;

/// Number of tokens read in a single layer-by-layer pass (`Model::read_layers`): their residual
/// stays in memory from one layer to the next, 32 KB per token.
const READ_MOST: usize = 4096;

/// The places in `prompt` where a saved read puts its checkpoints, after the `from` tokens
/// already in memory: every `saved::EVERY` tokens; where this prompt leaves an already saved
/// read (`fork`); at the end of the leading messages that have the same role as the first (an
/// agent's instructions and tools), which the next conversation will resume as they are;
/// at the end.
fn cuts(tok: &Tokenizer, prompt: &[u32], from: usize, fork: usize) -> Vec<usize> {
    let start = tok.id("<|im_start|>");
    // the first message whose role (the token after "<|im_start|>") is no longer the first one's
    let talk = (1..prompt.len()).find(|&i| Some(prompt[i]) == start && prompt.get(i + 1) != prompt.get(1)).unwrap_or(0);
    let mut cuts: Vec<usize> = (saved::EVERY..prompt.len()).step_by(saved::EVERY).chain([fork, talk, prompt.len()]).filter(|&c| c > from && c <= prompt.len()).collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Writes the continuation of `prompt`, token by token. `emit(text, reasoning)` receives each
/// piece of text as soon as it is complete and returns false to stop (client gone). While a
/// long prompt is being read, it receives an empty text after each chunk read: a keep-alive to
/// pass on to the client, and a chance to stop if the client has gone.
///
/// With `--lookup`, a pass may also read tokens copied from the conversation (`copy`); the model
/// checks them the same way, so the text is the same with or without.
///
/// `mem` keeps what has been read: if the new prompt extends the old one, only the rest is read.
/// A marker is left at the end of each prompt: when the client sends the previous response back
/// in another form (reasoning removed, whitespace trimmed), reading resumes from that marker
/// instead of re-reading everything. A new conversation resumes, if it can, from a read saved
/// on disk (`saved`); and if it has a lot to read, its read is saved in turn.
pub fn write(
    m: &Model,
    tok: &Tokenizer,
    mem: &mut Memory,
    prompt: &[u32],
    r: &mut Settings,
    mut emit: impl FnMut(&str, bool) -> bool,
) -> io::Result<Report> {
    let start = Instant::now();
    let mut trace = crate::cache::Trace::start(|| m.cache_stats().1);
    let bytes_at_start = crate::calc::weight_bytes();
    let known = mem.tokens.len();
    // `fresh`: the read does not extend the conversation in memory; `fork`: where this prompt
    // leaves the saved read it resumes from.
    let (mut fresh, mut fork) = (false, 0);
    if mem.last.is_empty() || known > prompt.len() || mem.tokens[..] != prompt[..known] {
        let at = mem.marked().filter(|&n| n <= prompt.len() && mem.tokens[..n] == prompt[..n]);
        if at.is_none() || !mem.back() {
            *mem = Memory::default();
            fresh = true;
            if let Some((path, at, common)) = saved::find(m, prompt) {
                match saved::load(m, &path, at) {
                    Ok(kept) => {
                        eprintln!("read resumed from disk: {at} tokens already read ({:.1} s)", start.elapsed().as_secs_f64());
                        (*mem, fork) = (kept, common);
                    }
                    Err(e) => eprintln!("saved read unreadable ({}): {e}", path.display()),
                }
            }
        }
    }
    let from = mem.tokens.len();
    let tail = &prompt[from..];
    // it is worth saving if there is a lot to read, or if the resume had to start far before
    // the place where this prompt leaves the saved read: the next one will start from there
    let mut recorder = if fresh && (tail.len() >= saved::WORTH || fork.saturating_sub(from) >= saved::LOST) { saved::Recorder::open(m) } else { None };
    let cuts = if recorder.is_some() { cuts(tok, prompt, from, fork) } else { Vec::new() };
    let mut gone = false;
    for part in tail.chunks(READ_MOST) {
        let base = mem.tokens.len();
        let here: Vec<usize> = cuts.iter().filter(|&&c| c > base && c <= base + part.len()).map(|c| c - base).collect();
        m.read_layers(mem, part, READ_STEP, &here, &mut |note| {
            if let Some(p) = recorder.as_mut() {
                p.note(base, note)
            }
        })?;
        if mem.tokens.len() < prompt.len() && !emit("", false) {
            gone = true; // what has been read stays in memory: the same request, sent again, resumes from here
            break;
        }
    }
    if !gone {
        mem.mark();
        if let Some(p) = recorder.take() {
            match p.close(mem) {
                Ok((points, bytes)) => eprintln!("read saved to disk: {} tokens, {points} checkpoints, {:.0} MB", mem.tokens.len(), bytes as f64 / 1e6),
                Err(e) => eprintln!("read not saved: {e}"),
            }
        }
    }
    let read_s = start.elapsed().as_secs_f64();
    // the fingerprint of the state generation starts from: two reads that leave the same memory have the same one
    let state = mem.last.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01b3));
    let before = m.cache_stats().1;
    trace.read(mem.tokens.len() - from, || before);

    let ends = [tok.id("<|im_end|>"), tok.id("<|endoftext|>"), g_eos(m)];
    let think_end = tok.id("</think>");
    let mut thinking = r.effort != "off";
    let bytes_read = crate::calc::weight_bytes();
    let mut report = Report { prompt: prompt.len(), read: mem.tokens.len() - from, state, written: 0, finish: "length", read_s, write_s: 0.0, cache: before, ended: false, passes: 0, tried: 0, right: 0, copied: 0, copied_right: 0, bytes: [bytes_read - bytes_at_start, 0] };
    if gone {
        report.finish = "stop";
        return Ok(report);
    }
    let mut pending = Vec::new(); // bytes of a character not yet complete
    let marks = ["<tool_call>", "</tool_call>"];
    // Gives the client the text of a written token; returns false if the client has gone.
    let mut show = |id: u32| -> bool {
        if Some(id) == think_end {
            thinking = false;
            return true;
        }
        let mut piece = tok.piece(id);
        if piece.is_empty() {
            // the tool-call tags are special tokens: they are rendered as literal text
            piece = marks.iter().find(|name| tok.id(name) == Some(id)).map_or(Vec::new(), |name| name.as_bytes().to_vec());
        }
        pending.extend(piece);
        let ready = match std::str::from_utf8(&pending) {
            Ok(_) => pending.len(),
            Err(e) => e.valid_up_to(),
        };
        if ready == 0 {
            return true;
        }
        let text: Vec<u8> = pending.drain(..ready).collect();
        emit(std::str::from_utf8(&text).unwrap_or(""), thinking)
    };
    let start = Instant::now();
    let ahead = if m.mtp.is_some() { r.ahead } else { 0 };
    // Copying: two tokens proposed at first, twice as many after each copy that was right to the
    // end, two again after one that was not.
    let lookup = LOOKUP.load(std::sync::atomic::Ordering::Relaxed);
    let mut reach = 2;
    // The token `id` is chosen but not yet read. Each pass reads it, followed by the tokens the
    // MTP module drafts; the main model then says, token by token, whether it would have chosen
    // the same ones. Sampling happens in the same order as when writing one token per pass: the
    // text is the same, with or without the module.
    let mut id = if r.max > 0 { Some(r.pick(&m.logits(&mem.last)?)) } else { None };
    while let Some(first) = id.take() {
        if ends.contains(&Some(first)) {
            report.finish = "stop";
            report.ended = true;
            break;
        }
        report.written += 1;
        let mut batch = vec![first];
        if lookup > 0 && report.written < r.max {
            // a copy that was right to the end goes on, whatever the length of the match
            let key = if reach > 2 { COPY_KEY[0] } else { COPY_KEY[(ahead > 0) as usize] };
            let draft = copy(&mem.tokens, first, reach.min(lookup).min(r.max - report.written), key);
            batch.extend(draft.iter().take_while(|&&t| !ends.contains(&Some(t))));
        }
        let copied = batch.len() > 1;
        if !copied && ahead > 0 && report.written < r.max {
            // the drafts are sampled with the random numbers the main model will use
            let mut dice = r.clone();
            let mut res = timed(|| "writing: module, block".into(), || m.draft(mem, first))?;
            loop {
                // sampling is done among the tokens the module actually scores
                let (ids, brief) = timed(|| "writing: module, shortlisted scores".into(), || m.shortlist(&m.mtp_head(&res)?))?;
                let (rank, sure) = dice.pick_sure(&brief);
                let word = ids[rank as usize];
                if sure < r.sure || ends.contains(&Some(word)) {
                    break;
                }
                batch.push(word);
                if batch.len() > ahead || report.written + batch.len() > r.max {
                    break;
                }
                res = timed(|| "writing: module, block".into(), || m.draft_more(mem, word, &res))?;
            }
        }
        let norms = timed(|| "writing: main model pass".into(), || m.read_trial(mem, &batch))?;
        let mut on = show(first);
        let notes = if on { timed(|| "writing: main model scores".into(), || m.logits(&norms))? } else { Vec::new() };
        let vocab = notes.len() / batch.len();
        let mut kept = 1;
        while on && report.written < r.max {
            let next = timed(|| "writing: main model sampling".into(), || r.pick(&notes[(kept - 1) * vocab..kept * vocab]));
            if kept < batch.len() && next == batch[kept] {
                report.written += 1;
                kept += 1;
                on = show(next);
            } else {
                id = Some(next);
                break;
            }
        }
        if copied {
            report.copied += batch.len() - 1;
            report.copied_right += kept - 1;
            reach = if kept == batch.len() { (2 * reach).min(lookup.max(2)) } else { 2 };
        } else {
            report.tried += batch.len() - 1;
            report.right += kept - 1;
        }
        report.passes += 1;
        timed(|| "writing: rewind".into(), || m.keep(mem, kept))?;
        trace.written(report.written, false, || m.cache_stats().1);
        if !on {
            report.finish = "stop";
        }
    }
    report.write_s = start.elapsed().as_secs_f64();
    report.bytes[1] = crate::calc::weight_bytes() - bytes_read;
    let after = m.cache_stats().1;
    report.cache = after - before;
    trace.written(report.written, true, || after);
    Ok(report)
}

/// The end-of-sequence token declared by the file.
fn g_eos(m: &Model) -> Option<u32> {
    m.store.g.u64("tokenizer.ggml.eos_token_id").ok().map(|t| t as u32)
}
