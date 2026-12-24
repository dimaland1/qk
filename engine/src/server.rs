//! The local OpenAI-compatible API: `/v1/chat/completions` (answered in one piece or streamed)
//! and `/v1/models`. Listens on this machine only, one request at a time; with `--public` and a
//! key (`--key`, or `QK_KEY` in the environment) it listens on every address of the machine and
//! answers only the requests that carry the key (`Authorization: Bearer <key>`).

use crate::dialogue::{tokens, tool_specs, Family, Message, Settings};
use crate::json::{quote, J};
use crate::tok::Tokenizer;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Option `--keep-reasoning`: a response the client sends back is put back in the conversation
/// exactly as the model wrote it, reasoning included, instead of as the client rewrote it
/// (reasoning removed, whitespace trimmed). The conversation then extends what is in memory:
/// only the new messages are read. Off by default: the model then sees its past responses
/// without their reasoning, as the chat template presents them.
pub static KEEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A response written by this server: its place among the messages, its text and its calls as
/// sent to the client, and the tokens the model wrote, from the opening of its reasoning on.
struct Kept {
    at: usize,
    content: String,
    calls: String,
    body: Vec<u32>,
}

/// The responses remembered, the latest last (at most `KEPT_MOST`).
static KEPT: std::sync::Mutex<Vec<Kept>> = std::sync::Mutex::new(Vec::new());
const KEPT_MOST: usize = 2048;

/// The calls of a response in one string, the same for the calls as the model wrote them and as
/// the client sends them back.
fn signature<'a>(calls: impl Iterator<Item = (&'a str, &'a J)>) -> String {
    calls.map(|(name, args)| format!("{name}\u{1}{}\u{2}", args.dump())).collect()
}
/// Option `--key`: the secret every request must carry. Without it, no check (and no `--public`).
pub static KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
/// Option `--public`: listen on every address of the machine instead of this machine only.
pub static PUBLIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// True if `given` is the key, compared without stopping at the first difference.
fn right_key(given: &str, key: &str) -> bool {
    given.len() == key.len() && given.bytes().zip(key.bytes()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0
}

/// Maximum request size: enough for a very long prompt, no more.
const MAX_BODY: usize = 16 << 20;

pub fn serve<F: Family>(m: &F, tok: &Tokenizer, base: &Settings, port: u16) -> io::Result<()> {
    let public = PUBLIC.load(std::sync::atomic::Ordering::Relaxed);
    if public && KEY.get().is_none_or(|k| k.len() < 16) {
        return Err(io::Error::other("--public needs a key of at least 16 characters (--key, or QK_KEY in the environment)"));
    }
    let host = if public { "0.0.0.0" } else { "127.0.0.1" };
    let listener = TcpListener::bind((host, port))?;
    eprintln!("qk listening on http://{host}:{port}/v1 (model '{}'{}, Ctrl+C to stop)", F::NAME, if KEY.get().is_some() { ", key required" } else { "" });
    let mut mem = F::Mem::default();
    for (n, stream) in listener.incoming().enumerate() {
        let Ok(mut s) = stream else { continue };
        if let Err(e) = handle(&mut s, m, tok, base, &mut mem, n) {
            eprintln!("request dropped: {e}");
        }
    }
    Ok(())
}

/// Sends a complete response and closes.
fn send(s: &mut TcpStream, status: &str, body: &str) -> io::Result<()> {
    write!(s, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
}

fn fail(s: &mut TcpStream, status: &str, msg: &str) -> io::Result<()> {
    send(s, status, &format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}", quote(msg)))
}

fn handle<F: Family>(s: &mut TcpStream, m: &F, tok: &Tokenizer, base: &Settings, mem: &mut F::Mem, n: usize) -> io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    // The header up to the blank line, then the body whose size Content-Length announces.
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p + 4;
        }
        let got = s.read(&mut chunk)?;
        if got == 0 || buf.len() > 65536 {
            return fail(s, "400 Bad Request", "unreadable request header");
        }
        buf.extend_from_slice(&chunk[..got]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut first = head.lines().next().unwrap_or("").split(' ');
    let (method, path) = (first.next().unwrap_or(""), first.next().unwrap_or(""));
    let path = path.split('?').next().unwrap_or("");
    let length = head
        .lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if let Some(key) = KEY.get() {
        let given = head.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case("authorization")).map_or("", |(_, v)| v.trim());
        if !right_key(given.strip_prefix("Bearer ").unwrap_or(""), key) {
            return fail(s, "401 Unauthorized", "missing or wrong key");
        }
    }
    if length > MAX_BODY {
        return fail(s, "413 Payload Too Large", "request too large");
    }
    while buf.len() < head_end + length {
        let got = s.read(&mut chunk)?;
        if got == 0 {
            return fail(s, "400 Bad Request", "incomplete request body");
        }
        buf.extend_from_slice(&chunk[..got]);
    }
    let body = String::from_utf8_lossy(&buf[head_end..head_end + length]).into_owned();

    match (method, path.trim_end_matches('/')) {
        ("GET", "/v1/models" | "/models") => {
            send(s, "200 OK", &format!("{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":0,\"owned_by\":\"qk\"}}]}}", F::NAME))
        }
        ("GET", "" | "/health" | "/v1") => send(s, "200 OK", "{\"status\":\"ok\"}"),
        ("POST", "/v1/chat/completions" | "/chat/completions") => match J::parse(&body) {
            Ok(req) => chat(s, m, tok, base, mem, &req, n),
            Err(e) => fail(s, "400 Bad Request", &e.to_string()),
        },
        _ => fail(s, "404 Not Found", &format!("{method} {path}: unknown endpoint")),
    }
}

/// The tool calls written by Qwen4, in its chat template's format:
/// `<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>`.
/// Returns, for each complete call, the function name and its arguments as JSON. A value is a
/// string if the tool declares that parameter as a string, or if it is not valid JSON.
pub(crate) fn parse_calls(text: &str, tools: &[J]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(p) = rest.find("<function=") {
        rest = &rest[p + 10..];
        let Some(gt) = rest.find('>') else { break };
        let name = rest[..gt].trim().to_string();
        rest = &rest[gt + 1..];
        let props = tools.iter().map(|t| t.get("function")).find(|f| f.get("name").str() == Some(&name)).map_or(&J::Null, |f| f.get("parameters").get("properties"));
        let mut args = Vec::new();
        // parameters are read one after the other: a value may contain "</function>"
        while let Some(after) = rest.trim_start().strip_prefix("<parameter=") {
            let Some(gt) = after.find('>') else { return out };
            let key = after[..gt].trim();
            let value = &after[gt + 1..];
            let Some(end) = value.find("</parameter>") else { return out };
            rest = &value[end + 12..];
            let value = &value[..end];
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let kind = props.get(key).get("type");
            let texts = kind.str() == Some("string") || kind.arr().iter().any(|k| k.str() == Some("string"));
            let json = match J::parse(value.trim()) {
                Ok(v) if !texts && !matches!(v, J::Str(_)) => v.dump(),
                Ok(J::Null) if kind.arr().iter().any(|k| k.str() == Some("null")) => "null".into(),
                _ => quote(value),
            };
            args.push(format!("{}: {json}", quote(key)));
        }
        if !rest.trim_start().starts_with("</function>") {
            return out;
        }
        out.push((name, format!("{{{}}}", args.join(", "))));
    }
    out
}

/// Length of the tail of `text` that could be the start of one of the sequences in `marks`.
fn held_back(text: &str, marks: &[&str]) -> usize {
    let one = |mark: &str| (1..mark.len()).rev().find(|&k| mark.is_char_boundary(k) && text.ends_with(&mark[..k])).unwrap_or(0);
    marks.iter().map(|mark| one(mark)).max().unwrap_or(0)
}

fn chat<F: Family>(s: &mut TcpStream, m: &F, tok: &Tokenizer, base: &Settings, mem: &mut F::Mem, req: &J, n: usize) -> io::Result<()> {
    let mut messages = Vec::new();
    for msg in req.get("messages").arr() {
        match Message::of(msg) {
            Ok(message) => messages.push(message),
            Err(e) => return fail(s, "400 Bad Request", &e),
        }
    }
    if messages.is_empty() {
        return fail(s, "400 Bad Request", "'messages' needs at least one message");
    }
    let keep = KEEP.load(std::sync::atomic::Ordering::Relaxed);
    if keep {
        let kept = KEPT.lock().unwrap();
        for (i, msg) in messages.iter_mut().enumerate().filter(|(_, msg)| msg.role == "assistant") {
            let calls = signature(msg.calls.iter().map(|c| (c.name.as_str(), &c.args)));
            msg.raw = kept.iter().rev().find(|k| k.at == i && k.content == msg.content.trim() && k.calls == calls).map(|k| k.body.clone());
        }
    }
    // "tool_choice: none": the tools are not shown to the model. Other choices (a forced
    // tool) are not enforced: the model decides.
    let tools = match tool_specs(req.get("tools")) {
        Ok(_) if req.get("tool_choice").str() == Some("none") => Vec::new(),
        Ok(tools) => tools,
        Err(e) => return fail(s, "400 Bad Request", &e),
    };

    // The request's settings take precedence over those given at launch.
    let mut r = base.clone();
    if let Some(t) = req.get("temperature").num() {
        r.temp = t as f32;
    }
    if let Some(p) = req.get("top_p").num() {
        r.top_p = p as f32;
    }
    if let Some(k) = req.get("top_k").num() {
        r.top_k = k as usize;
    }
    if let Some(seed) = req.get("seed").num() {
        r.seed = crate::dialogue::seed_from(seed as u64);
    }
    if let Some(max) = req.get("max_completion_tokens").num().or(req.get("max_tokens").num()) {
        r.max = max as usize;
    }
    match req.get("reasoning_effort").str() {
        Some("none" | "minimal" | "off") => r.effort = "off".into(),
        Some("low") => r.effort = "low".into(),
        Some("medium" | "high") => r.effort = "high".into(),
        Some("xhigh") => r.effort = "xhigh".into(),
        Some(other) => return fail(s, "400 Bad Request", &format!("unknown reasoning_effort: '{other}'")),
        None => {}
    }
    // The stop sequences ("stop"): the response ends just before the first one encountered.
    let stops: Vec<&str> = match req.get("stop") {
        J::Str(one) => vec![one.as_str()],
        list => list.arr().iter().filter_map(J::str).collect(),
    };
    let stops: Vec<&str> = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
    let mut marks = stops.clone();
    if !tools.is_empty() {
        marks.push(F::CALL);
    }
    let mut stopped = false;
    let stream = req.get("stream") == &J::Bool(true);
    let usage_wanted = req.get("stream_options").get("include_usage") == &J::Bool(true);
    let model = quote(req.get("model").str().unwrap_or(F::NAME));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let prompt = tokens(tok, &F::render(&messages, &tools, &r.effort));
    let back = messages.iter().filter(|msg| msg.raw.is_some()).count();
    let back = if back > 0 { format!(", {back} past responses put back as the model wrote them") } else { String::new() };
    eprintln!("request {n}: received, {} messages, {} tools, {} prompt tokens{back}", messages.len(), tools.len(), prompt.len());

    // One chunk of a streamed response: `delta` is the content of the "delta" object.
    let event = |delta: &str, finish: &str| {
        format!("data: {{\"id\":\"chatcmpl-{n}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model},\"choices\":[{{\"index\":0,\"delta\":{{{delta}}},\"finish_reason\":{finish}}}]}}\n\n")
    };
    if stream {
        write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        s.write_all(event("\"role\":\"assistant\",\"content\":\"\"", "null").as_bytes())?;
        s.flush()?;
    }
    // `content`: the response text; `held`: its tail not yet sent to the client (possibly the
    // start of a tool call or of a stop sequence); `calls`: everything after the first
    // "<tool_call>".
    let (mut content, mut reasoning, mut held, mut calls) = (String::new(), String::new(), String::new(), String::new());
    let report = m.write(tok, mem, &prompt, &mut r, |text, thinking| {
        if text.is_empty() {
            // reading a long prompt: an SSE comment, which clients ignore, keeps the connection open
            return !stream || s.write_all(b": reading the prompt\n\n").and_then(|_| s.flush()).is_ok();
        }
        if thinking {
            reasoning.push_str(text);
            return !stream || s.write_all(event(&format!("\"reasoning_content\":{}", quote(text)), "null").as_bytes()).and_then(|_| s.flush()).is_ok();
        }
        if !calls.is_empty() {
            calls.push_str(text);
            return true;
        }
        held.push_str(text);
        let call_at = if tools.is_empty() { None } else { held.find(F::CALL) };
        let stop_at = stops.iter().filter_map(|stop| held.find(stop)).min();
        match (stop_at, call_at) {
            (Some(p), call) if call.is_none_or(|c| p < c) => {
                held.truncate(p);
                stopped = true;
            }
            (_, Some(c)) => calls = held.split_off(c),
            _ => {}
        }
        let keep = if stopped || !calls.is_empty() { 0 } else { held_back(&held, &marks) };
        let ready: String = held.drain(..held.len() - keep).collect();
        content.push_str(&ready);
        let sent = !stream || ready.is_empty() || s.write_all(event(&format!("\"content\":{}", quote(&ready)), "null").as_bytes()).and_then(|_| s.flush()).is_ok();
        sent && !stopped
    })?;
    // Complete calls: the response ends with them. Otherwise this text is part of the response.
    let found = F::parse_calls(&calls, &tools);
    let tail = if found.is_empty() { held + &calls } else { held };
    content.push_str(&tail);
    let finish = if !found.is_empty() { "tool_calls" } else if stopped { "stop" } else { report.finish };
    let call = |i: usize, (name, args): &(String, String)| {
        format!("{{\"index\":{i},\"id\":\"call_{n}_{i}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}", quote(name), quote(args))
    };
    let call_list = found.iter().enumerate().map(|(i, c)| call(i, c)).collect::<Vec<_>>().join(",");
    // The response is remembered as the model wrote it, if it ended by itself and is whole in memory.
    if let (true, true, false, Some(open)) = (keep, report.ended, stopped, F::opening(tok, &prompt)) {
        let all = F::read(mem);
        if let Some(written) = all.get(prompt.len()..).filter(|_| all.starts_with(&prompt)) {
            let args: Vec<J> = found.iter().map(|(_, args)| J::parse(args).unwrap_or(J::Null)).collect();
            let calls = signature(found.iter().zip(&args).map(|((name, _), args)| (name.as_str(), args)));
            let text = if found.is_empty() { content.trim() } else { content.trim_end().trim() };
            let mut kept = KEPT.lock().unwrap();
            if kept.len() >= KEPT_MOST {
                kept.remove(0);
            }
            kept.push(Kept { at: messages.len(), content: text.to_string(), calls, body: [&prompt[open..], written].concat() });
        }
    }
    eprintln!(
        "request {n}: {} prompt tokens, {} read in {:.1} s (fingerprint {:016x}); {} tokens written in {:.1} s ({:.2} tokens/s)",
        report.prompt,
        report.read,
        report.read_s,
        report.state,
        report.written,
        report.write_s,
        report.written as f64 / report.write_s.max(1e-9)
    );
    let usage = format!("{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}", report.prompt, report.written, report.prompt + report.written);
    if stream {
        if !tail.is_empty() {
            s.write_all(event(&format!("\"content\":{}", quote(&tail)), "null").as_bytes())?;
        }
        if !found.is_empty() {
            s.write_all(event(&format!("\"tool_calls\":[{call_list}]"), "null").as_bytes())?;
        }
        s.write_all(event("", &quote(finish)).as_bytes())?;
        if usage_wanted {
            write!(s, "data: {{\"id\":\"chatcmpl-{n}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model},\"choices\":[],\"usage\":{usage}}}\n\n")?;
        }
        s.write_all(b"data: [DONE]\n\n")?;
        return s.flush();
    }
    let mut think = if reasoning.is_empty() { String::new() } else { format!(",\"reasoning_content\":{}", quote(&reasoning)) };
    if !found.is_empty() {
        think += &format!(",\"tool_calls\":[{call_list}]");
    }
    let content = if found.is_empty() { content } else { content.trim_end().to_string() };
    send(
        s,
        "200 OK",
        &format!(
            "{{\"id\":\"chatcmpl-{n}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":{model},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{think}}},\"finish_reason\":{}}}],\"usage\":{usage}}}",
            if content.is_empty() && !found.is_empty() { "null".into() } else { quote(&content) },
            quote(finish)
        ),
    )
}
