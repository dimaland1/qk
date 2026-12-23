//! Talking with a Ming model: its chat template (text and sounds) and the loop that writes a
//! response. Tools are not written yet: the template's tool section is left out.

use crate::audio;
use crate::dialogue::{Family, Message, Part, Report, Settings};
use crate::gguf::{Gguf, Val};
use crate::json::J;
use crate::ming::{Memory, Ming};
use crate::tok::Tokenizer;
use std::io;
use std::path::Path;
use std::time::Instant;

/// The system prompt of the official example for a spoken question: used when a sound comes
/// alone, without text and without a system prompt.
pub const LISTEN: &str = "You are a helpful assistant.\nListen to the user's audio and respond to their question or request.\nAnswer the question or carry out the requested task. For lists, provide several concrete examples; for why/how questions, explain the main reason or method. Follow the user's explicit instructions, including any requirements for format, wording, and length. Answer directly and keep your response concise but complete. Do not repeat or transcribe the request unless asked to do so. Before responding, silently check that your answer satisfies the requested constraints.";

/// Number of prompt tokens that go through a layer together.
const READ_MOST: usize = 256;

/// What the engine keeps of a conversation with Ming.
#[derive(Default)]
pub struct Talk {
    mem: Memory,
    /// The memory as it was once the last prompt was read, before the response: the next prompt
    /// usually continues it (the response comes back as text, not always cut into the same tokens).
    mark: Option<Memory>,
    /// What the ear heard of each sound given so far, in the order they came [n_embd × states].
    sounds: Vec<f32>,
}

/// Ming's chat template (`chat_template.jinja`), for text and sounds. `effort`: "off" or "high".
pub fn render(messages: &[Message], _tools: &[J], effort: &str) -> Vec<Part> {
    use Part::{Ctl, Txt};
    let thinking = effort != "off";
    let role = |out: &mut Vec<Part>, name: &str| out.extend([Ctl("<role>"), Txt(name.into()), Ctl("</role>")]);
    let mut out = Vec::new();
    role(&mut out, "SYSTEM");
    let alone = messages.iter().any(|m| m.role == "user" && !m.sounds.is_empty() && m.content.is_empty());
    let system = match messages.first() {
        Some(m) if m.role == "system" => m.content.as_str(),
        _ if alone => LISTEN,
        _ => "",
    };
    out.push(Txt(system.into()));
    if !system.contains("detailed thinking on") && !system.contains("detailed thinking off") {
        if !system.is_empty() && !system.ends_with('\n') {
            out.push(Txt("\n".into()));
        }
        out.push(Txt(format!("detailed thinking {}", if thinking { "on" } else { "off" })));
    }
    out.push(Ctl("<|role_end|>"));
    for (i, m) in messages.iter().enumerate() {
        match m.role.as_str() {
            "system" if i == 0 => continue,
            "user" => {
                role(&mut out, "HUMAN");
                // a sound keeps one place per state the ear gave for it
                for &states in &m.sounds {
                    out.push(Ctl("<|audio_start|>"));
                    out.extend((0..states).map(|_| Ctl("<|audio_pad|>")));
                    out.push(Ctl("<|audio_end|>"));
                }
                out.push(Txt(m.content.clone()));
            }
            "assistant" => {
                role(&mut out, "ASSISTANT");
                out.extend([Txt("\n".into()), Ctl("<think>")]);
                if m.reasoning.is_empty() {
                    out.extend([Ctl("</think>"), Txt(m.content.clone())]);
                } else {
                    out.extend([Txt(m.reasoning.trim_matches('\n').into()), Ctl("</think>"), Txt(m.content.trim_start_matches('\n').into())]);
                }
            }
            "system" => {
                role(&mut out, "SYSTEM");
                out.push(Txt(m.content.clone()));
            }
            other => {
                role(&mut out, other);
                out.push(Txt(m.content.clone()));
            }
        }
        out.push(Ctl("<|role_end|>"));
    }
    role(&mut out, "ASSISTANT");
    out.extend([Txt("\n".into()), Ctl("<think>")]);
    if !thinking {
        out.push(Ctl("</think>"));
    }
    out
}

/// Writes the continuation of `prompt`: reads what `t` has not read yet (the places of a sound
/// receive what the ear heard), then picks token after token until the model ends its turn.
pub fn write(m: &Ming, tok: &Tokenizer, t: &mut Talk, prompt: &[u32], r: &mut Settings, mut emit: impl FnMut(&str, bool) -> bool) -> io::Result<Report> {
    let start = Instant::now();
    let bytes_at_start = crate::calc::weight_bytes();
    let continues = |mem: &Memory| !mem.last.is_empty() && mem.tokens.len() <= prompt.len() && mem.tokens[..] == prompt[..mem.tokens.len()];
    if !continues(&t.mem) {
        t.mem = t.mark.take().filter(continues).unwrap_or_default();
    }
    let (from, n) = (t.mem.tokens.len(), m.n_embd);
    let place = tok.id("<|audio_pad|>");
    let mut heard = prompt[..from].iter().filter(|&&id| Some(id) == place).count();
    let mut gone = false;
    for part in prompt[from..].chunks(READ_MOST) {
        let mut x = m.start(part)?;
        for (i, _) in part.iter().enumerate().filter(|&(_, &id)| Some(id) == place) {
            let state = t.sounds.get(heard * n..(heard + 1) * n).ok_or_else(|| io::Error::other("the conversation keeps more places for sounds than the ear filled"))?;
            x[i * n..(i + 1) * n].copy_from_slice(state);
            heard += 1;
        }
        m.read_from(&mut t.mem, x, part, |_| ())?;
        if t.mem.tokens.len() < prompt.len() && !emit("", false) {
            gone = true; // what has been read stays in memory
            break;
        }
    }
    if !gone {
        t.mark = Some(t.mem.clone());
    }
    let read_s = start.elapsed().as_secs_f64();
    let state = t.mem.last.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01b3));
    let before = m.cache_stats().1;
    let bytes_read = crate::calc::weight_bytes();
    let mut report = Report { prompt: prompt.len(), read: t.mem.tokens.len() - from, state, written: 0, finish: "length", read_s, write_s: 0.0, cache: before, ended: false, passes: 0, tried: 0, right: 0, copied: 0, copied_right: 0, bytes: [bytes_read - bytes_at_start, 0] };
    if gone {
        report.finish = "stop";
        return Ok(report);
    }

    let mut ends: Vec<u32> = m.store.g.arr("ming.end_token_ids").map(|a| a.iter().filter_map(Val::as_i64).map(|v| v as u32).collect()).unwrap_or_default();
    ends.extend(tok.id("<|role_end|>"));
    let (think, think_end) = (tok.id("<think>"), tok.id("</think>"));
    let mut thinking = prompt.last().copied() == think && think.is_some();
    let mut pending = Vec::new(); // bytes of a character not yet complete
    let start = Instant::now();
    while report.written < r.max {
        let id = r.pick(&m.logits(&t.mem.last)?);
        if ends.contains(&id) {
            report.finish = "stop";
            report.ended = true;
            break;
        }
        m.read_more(&mut t.mem, &[id], |_| ())?;
        report.written += 1;
        report.passes += 1;
        if Some(id) == think || Some(id) == think_end {
            thinking = Some(id) == think;
            continue;
        }
        pending.extend(tok.piece(id));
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
    Ok(report)
}

impl Family for Ming {
    type Mem = Talk;
    const NAME: &'static str = "ming-3.0-audio";
    const CALL: &'static str = "<tool_call>";
    const EFFORTS: &'static [&'static str] = &["off", "high"];
    const EFFORT: &'static str = "off";
    const SAVES: bool = false;

    fn gguf(&self) -> &Gguf {
        &self.store.g
    }

    fn render(messages: &[Message], tools: &[J], effort: &str) -> Vec<Part> {
        render(messages, tools, effort)
    }

    /// Tools are not written yet for Ming.
    fn parse_calls(_text: &str, _tools: &[J]) -> Vec<(String, String)> {
        Vec::new()
    }

    fn write(&self, tok: &Tokenizer, mem: &mut Talk, prompt: &[u32], r: &mut Settings, emit: impl FnMut(&str, bool) -> bool) -> io::Result<Report> {
        write(self, tok, mem, prompt, r, emit)
    }

    fn read(mem: &Talk) -> &[u32] {
        &mem.mem.tokens
    }

    fn opening(_tok: &Tokenizer, _prompt: &[u32]) -> Option<usize> {
        None
    }

    fn prepare(&self, t: &mut Talk, prefix: &[u32]) -> io::Result<()> {
        // the ear's weights come into memory by listening to half a second of silence
        let ear = audio::Ear::open(&self.store)?;
        ear.hear(&audio::log_mel(&vec![0f32; audio::RATE as usize / 2], ear.n_mels)?, &|_, _| ())?;
        if t.mem.tokens.is_empty() && !prefix.is_empty() {
            for part in prefix.chunks(READ_MOST) {
                let x = self.start(part)?;
                self.read_from(&mut t.mem, x, part, |_| ())?;
            }
            t.mark = Some(t.mem.clone());
        }
        Ok(())
    }

    /// The ear listens to the sound; what it heard waits in `mem` for the places the next prompt keeps for it.
    fn hear(&self, mem: &mut Talk, sound: &Path) -> io::Result<usize> {
        let (wave, rate) = audio::load(sound)?;
        let wave = audio::resample(&wave, rate, audio::RATE);
        let ear = audio::Ear::open(&self.store)?;
        let heard = ear.hear(&audio::log_mel(&wave, ear.n_mels)?, &|_, _| ())?;
        mem.sounds.extend_from_slice(&heard);
        Ok(heard.len() / self.n_embd)
    }
}
