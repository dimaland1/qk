//! Talking with a NemoChonk model: Mistral's chat template, the form of its tool calls, and
//! the loop that writes a response.

use crate::dialogue::{Family, Message, Part, Report, Settings};
use crate::gguf::Gguf;
use crate::json::J;
use crate::nemo::{Memory, Nemo};
use crate::tok::Tokenizer;
use std::io;
use std::time::Instant;

/// The reasoning effort as the chat template names it: low, high or max. The template has no
/// way to switch reasoning off: "off" asks for the lowest effort.
fn effort_name(effort: &str) -> &'static str {
    match effort {
        "off" | "low" => "low",
        "xhigh" | "max" => "max",
        _ => "high",
    }
}

/// The NemoChonk chat template (`tokenizer.chat_template` of the file), written by hand for
/// text and tools (no images, no imposed JSON schema). `tools`: the tools offered to the model,
/// already passed through `tool_specs`.
pub fn render(messages: &[Message], tools: &[J], effort: &str) -> Vec<Part> {
    use Part::{Ctl, Txt};
    fn role(m: &Message) -> &str {
        if m.role == "developer" { "system" } else { m.role.as_str() }
    }
    // The text of a message. Inside a run of messages of the same role, a blank line separates
    // it from the text before it (`text`: some text was already written in this run).
    let put = |out: &mut Vec<Part>, content: &str, text: &mut bool| {
        if !content.is_empty() {
            out.push(Txt(format!("{}{content}", if *text { "\n\n" } else { "" })));
            *text = true;
        }
    };
    let mut out = vec![Ctl("<s>")];
    let (mut first_user, mut text) = (true, false);
    // the calls of the run of responses being read, and the tool results that follow it
    let mut calls = Vec::new();
    let mut results: Vec<&Message> = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&messages[i - 1]) != r;
        let last = i + 1 == messages.len() || role(&messages[i + 1]) != r;
        if first || r == "system" {
            text = false;
        }
        match r {
            "system" => {
                out.push(Ctl("[SYSTEM_PROMPT]"));
                put(&mut out, &m.content, &mut text);
                out.push(Ctl("[/SYSTEM_PROMPT]"));
            }
            "user" => {
                // the tools and the settings come once, just before the first user message
                if std::mem::take(&mut first_user) {
                    if !tools.is_empty() {
                        let specs: Vec<String> = tools
                            .iter()
                            .map(|t| {
                                let f = t.get("function");
                                let description = f.get("description").str().filter(|d| !d.is_empty()).map_or(J::Str(String::new()), |d| J::Str(d.into()));
                                let parameters = match f.get("parameters") {
                                    J::Obj(p) if !p.is_empty() => J::Obj(p.clone()),
                                    _ => J::Obj(Vec::new()),
                                };
                                let spec = J::Obj(vec![("name".into(), f.get("name").clone()), ("description".into(), description), ("parameters".into(), parameters)]);
                                J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), spec)]).dump()
                            })
                            .collect();
                        out.extend([Ctl("[AVAILABLE_TOOLS]"), Txt(format!("[{}]", specs.join(", "))), Ctl("[/AVAILABLE_TOOLS]")]);
                    }
                    out.extend([Ctl("[MODEL_SETTINGS]"), Txt(format!("{{\"reasoning_effort\": \"{}\"}}", effort_name(effort))), Ctl("[/MODEL_SETTINGS]")]);
                }
                if first {
                    out.push(Ctl("[INST]"));
                }
                put(&mut out, &m.content, &mut text);
                if last {
                    out.push(Ctl("[/INST]"));
                }
            }
            "assistant" => {
                if first {
                    calls.clear();
                }
                calls.extend(m.calls.iter());
                if let Some(raw) = &m.raw {
                    // a past response exactly as the model wrote it, its reasoning and calls included
                    out.push(Part::Raw(raw.clone()));
                    text = false;
                    if last {
                        out.push(Ctl("</s>"));
                    }
                    continue;
                }
                if !m.reasoning.is_empty() {
                    out.extend([Ctl("[THINK]"), Txt(m.reasoning.clone()), Ctl("[/THINK]")]);
                    text = false;
                }
                put(&mut out, &m.content, &mut text);
                if last {
                    for call in &calls {
                        let args = match (&call.text, &call.args) {
                            (Some(text), _) => text.clone(),
                            (None, J::Null) => "{}".into(),
                            (None, args) => args.dump(),
                        };
                        out.extend([Ctl("[TOOL_CALLS]"), Txt(call.name.clone()), Ctl("[ARGS]"), Txt(args)]);
                    }
                    out.push(Ctl("</s>"));
                }
            }
            _ => {
                // tool results: those that answer a call, in the order of the calls, then the others
                results.push(m);
                if last {
                    let ids: Vec<&str> = calls.iter().filter_map(|c| c.id.as_deref()).filter(|id| !id.is_empty()).collect();
                    let answers = ids.iter().flat_map(|id| results.iter().filter(move |r| r.call_id.as_deref() == Some(*id)));
                    let others = results.iter().filter(|r| r.call_id.as_deref().is_none_or(|id| id.is_empty() || !ids.contains(&id)));
                    for result in answers.chain(others) {
                        out.push(Ctl("[TOOL_RESULTS]"));
                        put(&mut out, &result.content, &mut false);
                        out.push(Ctl("[/TOOL_RESULTS]"));
                    }
                    results.clear();
                    calls.clear();
                }
            }
        }
    }
    out
}

/// The tool calls written by the model, in its chat template's format:
/// `[TOOL_CALLS]name[ARGS]{"key": value}`, one after the other. Returns, for each complete
/// call, the function name and its arguments as JSON.
pub fn parse_calls(text: &str, _tools: &[J]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for call in text.split("[TOOL_CALLS]").skip(1) {
        let Some((name, args)) = call.split_once("[ARGS]") else { break };
        let args = args.trim();
        // arguments that are not a JSON object: the call is incomplete, the text stays text
        if !matches!(J::parse(args), Ok(J::Obj(_))) {
            break;
        }
        out.push((name.trim().to_string(), args.to_string()));
    }
    out
}

/// Number of prompt tokens read together. A chunk makes every layer consult most of its
/// experts, read from the SSD each time: long chunks keep that rare. Their working memory is
/// what bounds them (about 0.2 MB per token).
const READ_MOST: usize = 1024;

/// Writes the continuation of `prompt`, token by token (see `dialogue::write`, which does the
/// same for Qwen4). `mem` keeps what has been read: if the new prompt extends the old one, only
/// the rest is read. A marker is left at the end of each prompt: when the client sends the
/// previous response back in another form, reading resumes from that marker.
pub fn write(m: &Nemo, tok: &Tokenizer, mem: &mut Memory, prompt: &[u32], r: &mut Settings, mut emit: impl FnMut(&str, bool) -> bool) -> io::Result<Report> {
    let start = Instant::now();
    let mut trace = crate::cache::Trace::start(|| m.cache_stats().1);
    let bytes_at_start = crate::calc::weight_bytes();
    let known = mem.tokens.len();
    if mem.last.is_empty() || known > prompt.len() || mem.tokens[..] != prompt[..known] {
        let at = mem.marked().filter(|&n| n <= prompt.len() && mem.tokens[..n] == prompt[..n]);
        if at.is_none() || !mem.back() {
            *mem = Memory::default();
        }
    }
    let from = mem.tokens.len();
    let mut gone = false;
    for part in prompt[from..].chunks(READ_MOST) {
        m.read_more(mem, part, |_| ())?;
        if mem.tokens.len() < prompt.len() && !emit("", false) {
            gone = true; // what has been read stays in memory: the same request, sent again, resumes from here
            break;
        }
    }
    if !gone {
        mem.mark();
    }
    let read_s = start.elapsed().as_secs_f64();
    let state = mem.last.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01b3));
    let before = m.cache_stats().1;
    trace.read(mem.tokens.len() - from, || before);
    let bytes_read = crate::calc::weight_bytes();
    let mut report = Report { prompt: prompt.len(), read: mem.tokens.len() - from, state, written: 0, finish: "length", read_s, write_s: 0.0, cache: before, ended: false, passes: 0, tried: 0, right: 0, copied: 0, copied_right: 0, bytes: [bytes_read - bytes_at_start, 0] };
    if gone {
        report.finish = "stop";
        return Ok(report);
    }

    let end = m.store.g.u64("tokenizer.ggml.eos_token_id").ok().map(|t| t as u32);
    let (think, think_end) = (tok.id("[THINK]"), tok.id("[/THINK]"));
    let marks = ["[TOOL_CALLS]", "[ARGS]"];
    let mut thinking = false;
    let mut pending = Vec::new(); // bytes of a character not yet complete
    let start = Instant::now();
    while report.written < r.max {
        let id = r.pick(&m.logits(&mem.last)?);
        if Some(id) == end {
            report.finish = "stop";
            report.ended = true;
            break;
        }
        m.read_more(mem, &[id], |_| ())?;
        report.written += 1;
        report.passes += 1;
        trace.written(report.written, false, || m.cache_stats().1);
        // the model opens and closes its reasoning itself
        if Some(id) == think || Some(id) == think_end {
            thinking = Some(id) == think;
            continue;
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
            continue;
        }
        let text: Vec<u8> = pending.drain(..ready).collect();
        if !emit(std::str::from_utf8(&text).unwrap_or(""), thinking) {
            report.finish = "stop";
            break;
        }
    }
    report.write_s = start.elapsed().as_secs_f64();
    report.bytes[1] = crate::calc::weight_bytes() - bytes_read;
    report.cache = m.cache_stats().1 - before;
    trace.written(report.written, true, || m.cache_stats().1);
    Ok(report)
}

impl Family for Nemo {
    type Mem = Memory;
    const NAME: &'static str = "nemochonk-nano-95b-a7b";
    const CALL: &'static str = "[TOOL_CALLS]";
    const EFFORTS: &'static [&'static str] = &["low", "high", "max"];
    const SAVES: bool = false;

    fn gguf(&self) -> &Gguf {
        &self.store.g
    }

    fn render(messages: &[Message], tools: &[J], effort: &str) -> Vec<Part> {
        render(messages, tools, effort)
    }

    fn parse_calls(text: &str, tools: &[J]) -> Vec<(String, String)> {
        parse_calls(text, tools)
    }

    fn write(&self, tok: &Tokenizer, mem: &mut Memory, prompt: &[u32], r: &mut Settings, emit: impl FnMut(&str, bool) -> bool) -> io::Result<Report> {
        write(self, tok, mem, prompt, r, emit)
    }

    fn read(mem: &Memory) -> &[u32] {
        &mem.tokens
    }

    /// The model writes its whole response itself, reasoning included: it begins where the prompt ends.
    fn opening(_tok: &Tokenizer, prompt: &[u32]) -> Option<usize> {
        Some(prompt.len())
    }
}
