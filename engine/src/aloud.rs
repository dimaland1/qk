//! The spoken conversation: a question taken from the microphone, the answer cut into
//! sentences as it is written, and those sentences said by the voice while the rest is still
//! being written. The chat itself (`talk_with` in `main.rs`) only hands the texts over.

use crate::{audio, tok, voice, voice_text, weights};
use std::path::Path;

/// Added to the system prompt of a spoken conversation: the answer is going to be said.
pub const ALOUD: &str = "Your answer will be read aloud: reply in the language the user speaks, in plain spoken sentences, with no bullet points, no headings and no symbols.";

/// A question spoken into the microphone: Enter starts the recording, Enter ends it. Returns
/// the sound file it was written to (in the temporary directory, replaced at each question),
/// or nothing when the user asks to leave.
pub fn question(warm: &mut Option<&mut dyn FnMut()>) -> std::io::Result<Option<String>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    const RATE: usize = 16000;
    loop {
        eprint!("\n[Enter, then speak; Enter again when you are done. q then Enter to leave] ");
        // The keyboard and the microphone have their own thread: `warm`, what can be made
        // ready before the first question, runs here in the meantime.
        let wave = std::thread::scope(|s| {
            let taken = s.spawn(|| -> std::io::Result<Option<Vec<f32>>> {
                let mut line = String::new();
                if std::io::stdin().read_line(&mut line)? == 0 || line.trim().eq_ignore_ascii_case("q") {
                    return Ok(None);
                }
                eprint!("[listening... Enter when you are done] ");
                let stop = AtomicBool::new(false);
                std::thread::scope(|s| {
                    let recording = s.spawn(|| audio::record(RATE, &stop));
                    let _ = std::io::stdin().read_line(&mut line);
                    stop.store(true, Ordering::Relaxed);
                    recording.join().expect("the recording stopped by itself")
                })
                .map(Some)
            });
            if let Some(warm) = warm.take() {
                warm();
            }
            taken.join().expect("the microphone stopped by itself")
        })?;
        let Some(wave) = wave else { return Ok(None) };
        let loudest = wave.iter().fold(0f32, |top, x| top.max(x.abs()));
        if wave.len() < RATE / 2 || loudest < 0.01 {
            eprintln!("[nothing heard: {:.1} s recorded, loudest sample {loudest:.3}; is the microphone the default recording device?]", wave.len() as f64 / RATE as f64);
            continue;
        }
        let file = std::env::temp_dir().join("qk-question.wav");
        audio::save_wav(&file, &wave, RATE)?;
        return Ok(Some(file.display().to_string()));
    }
}

/// The voice of the chat (`--speak <voice.gguf>`): after each answer, its text goes through
/// the voice, the sound is written to a file and played.
pub struct Speaker {
    voice: voice::Voice,
    tok: tok::Tokenizer,
    language: Option<String>,
    sound: std::path::PathBuf,
    silent: bool,
}

impl Speaker {
    /// Takes `--speak`, `--language`, `--steps`, `--sound` and `--silent` out of the arguments.
    pub fn of(args: &mut Vec<String>) -> std::io::Result<Option<Speaker>> {
        let (language, sound) = (option(args, "--language"), option(args, "--sound"));
        let silent = args.iter().position(|a| a == "--silent").map(|at| args.remove(at)).is_some();
        let Some(file) = option(args, "--speak") else {
            return Ok(None);
        };
        let store = weights::WeightStore::open(Path::new(&file), None)?;
        if !voice::is(&store) {
            return Err(std::io::Error::other("--speak expects the file of a voice (qk convert of a talker directory)"));
        }
        let mut voice = voice::Voice::open(store)?;
        voice_steps(args, &mut voice)?;
        let tok = tok::Tokenizer::load(&voice.store.g)?;
        let sound = sound.map_or_else(|| std::env::temp_dir().join("qk-answer.wav"), Into::into);
        Ok(Some(Speaker { voice, tok, language, sound, silent }))
    }

    /// Brings the voice's weights into memory by making it say one word, thrown away.
    pub fn warm(&self) -> std::io::Result<()> {
        self.voice.speak(&self.tok, "Bonjour.", self.language.as_deref(), voice_text::VOICE, 1, &mut |_, _| {}).map(|_| ())
    }

    /// Says an answer as its text arrives on `texts`, a few sentences at a time. Each piece of
    /// sound is played as soon as it is made, while the next one is being made; the whole
    /// sound is also written to the file. `queued` counts the texts sent and not taken yet,
    /// `asked` is when the question ended.
    pub fn say(&self, texts: std::sync::mpsc::Receiver<String>, queued: &std::sync::atomic::AtomicUsize, seed: u64, asked: std::time::Instant) -> std::io::Result<()> {
        let (to_player, pieces) = std::sync::mpsc::channel::<Vec<f32>>();
        let (rate, silent) = (self.voice.rate, self.silent);
        let start = std::time::Instant::now();
        let (wave, first, hole) = std::thread::scope(|s| {
            // the player: one piece after the other, each from its own small file
            s.spawn(move || {
                let file = std::env::temp_dir().join(format!("qk-piece-{}.wav", std::process::id()));
                for piece in pieces {
                    if audio::save_wav(&file, &piece, rate).is_err() || !audio::play(&file) {
                        eprintln!("the sound could not be played on this machine");
                        break;
                    }
                }
                let _ = std::fs::remove_file(file);
            });
            // `free_at`: when the sound made so far ends, played without a pause; a piece that
            // is ready later than that leaves a silence (`hole`: the longest one)
            let (mut wave, mut first, mut free_at, mut hole) = (Vec::new(), None, 0f64, 0f64);
            let mut failed = None;
            for (i, text) in texts.iter().enumerate() {
                queued.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                if failed.is_some() {
                    continue; // the texts are still taken, so that whoever writes them is not held
                }
                // said as someone would say it: no layout marks, the numbers in words
                let text = voice_text::spoken(&text, self.language.as_deref());
                let made = self.voice.speak(&self.tok, &text, self.language.as_deref(), voice_text::VOICE, seed + i as u64, &mut |piece, sound| {
                    let now = asked.elapsed().as_secs_f64();
                    if std::env::var_os("QK_PROFILE").is_some() {
                        eprintln!("[said, text {i}, seed {}: {:.1} s of sound] {piece:?}", seed + i as u64, sound.len() as f64 / rate as f64);
                    }
                    if first.is_some() && now > free_at {
                        hole = hole.max(now - free_at);
                    }
                    first.get_or_insert(now);
                    free_at = now.max(free_at) + sound.len() as f64 / rate as f64;
                    if !silent {
                        let _ = to_player.send(sound.to_vec());
                    }
                });
                match made {
                    Ok(sound) => wave.extend(sound),
                    Err(e) => failed = Some(e),
                }
            }
            drop(to_player);
            match failed {
                Some(e) => Err(e),
                None => Ok((wave, first, hole)),
            }
        })?;
        if wave.is_empty() {
            return Ok(());
        }
        audio::save_wav(&self.sound, &wave, rate)?;
        eprintln!(
            "[answer said: {:.1} s of sound made in {:.1} s; first sound {:.1} s after the question; longest silence between two pieces {:.1} s → {}]",
            wave.len() as f64 / rate as f64,
            start.elapsed().as_secs_f64(),
            first.unwrap_or(0.0),
            hole,
            self.sound.display()
        );
        Ok(())
    }
}

/// Cuts an answer that is being written into texts to say: a text ends with a sentence. The
/// first one is short, so that the voice starts early; the next ones are longer.
#[derive(Default)]
pub struct Cut {
    held: String,
    sent: usize,
}

impl Cut {
    /// Adds what was just written; returns a text to say when one is complete.
    pub fn push(&mut self, text: &str) -> Option<String> {
        self.held.push_str(text);
        let least = if self.sent == 0 { 24 } else { 80 };
        let chars: Vec<(usize, char)> = self.held.char_indices().collect();
        let at = (0..chars.len().saturating_sub(1)).find_map(|w| {
            let (i, c) = chars[w];
            // a full stop after a digit numbers a list: it ends nothing
            let numbered = c == '.' && w > 0 && chars[w - 1].1.is_ascii_digit();
            let end = matches!(c, '。' | '！' | '？' | '\n') || (matches!(c, '.' | '!' | '?') && chars[w + 1].1.is_whitespace() && !numbered);
            (end && w + 1 >= least).then_some(i + c.len_utf8())
        })?;
        self.sent += 1;
        Some(self.held.drain(..at).collect())
    }

    /// What is left when the answer ends: the last text to say.
    pub fn rest(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// `--steps N` taken out of the arguments and given to the voice: how many times its diffusion
/// head refines each slice of sound. The official program knows 5, 6, 7, 10 (its setting),
/// 12 and 16; fewer steps is faster and rougher.
pub fn voice_steps(args: &mut Vec<String>, v: &mut voice::Voice) -> std::io::Result<()> {
    if let Some(steps) = option(args, "--steps") {
        v.steps = steps.parse().ok().filter(|s| [5, 6, 7, 10, 12, 16].contains(s)).ok_or_else(|| std::io::Error::other("--steps expects 5, 6, 7, 10, 12 or 16"))?;
    }
    Ok(())
}

/// The value that follows `name` in the arguments, taken out of them with it.
pub fn option(args: &mut Vec<String>, name: &str) -> Option<String> {
    let at = args.iter().position(|a| a == name).filter(|&at| at + 1 < args.len())?;
    args.remove(at);
    Some(args.remove(at))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_is_cut_at_the_end_of_a_sentence() {
        let mut cut = Cut::default();
        // too short to start the voice: held
        assert_eq!(cut.push("Bonjour. "), None);
        // the first text ends with the first sentence that brings it to 24 characters
        assert_eq!(cut.push("Je suis là pour vous aider aujourd'hui. Et ensuite").as_deref(), Some("Bonjour. Je suis là pour vous aider aujourd'hui."));
        // the next ones are longer: a sentence that ends before 80 characters is held
        assert_eq!(cut.push(" vient la suite. "), None);
        assert_eq!(cut.rest(), " Et ensuite vient la suite. ");
        assert_eq!(cut.rest(), "");
    }

    #[test]
    fn a_numbered_list_a_line_and_a_last_character_are_read_right() {
        // the full stop of « 1. » numbers a list, it ends nothing
        let mut cut = Cut::default();
        assert_eq!(cut.push("Voici les étapes de la recette : 1. Préchauffez le four. Ensuite").as_deref(), Some("Voici les étapes de la recette : 1. Préchauffez le four."));
        // a new line ends a text
        let mut cut = Cut::default();
        assert_eq!(cut.push("Une première ligne assez longue\nla suite").as_deref(), Some("Une première ligne assez longue\n"));
        // a full stop is an end only once what follows it is known
        let mut cut = Cut::default();
        assert_eq!(cut.push("Ceci est une phrase entière et finie."), None);
        assert_eq!(cut.push(" ").as_deref(), Some("Ceci est une phrase entière et finie."));
        // the wide punctuation ends a text by itself
        let mut cut = Cut::default();
        assert_eq!(cut.push("天空是蓝色的因为大气散射了阳光中的蓝色光线的缘故。然后").as_deref(), Some("天空是蓝色的因为大气散射了阳光中的蓝色光线的缘故。"));
    }

    #[test]
    fn an_option_is_taken_out_of_the_arguments_with_its_value() {
        let mut args: Vec<String> = ["a", "--seed", "7", "b", "--sound"].iter().map(|s| s.to_string()).collect();
        assert_eq!(option(&mut args, "--seed").as_deref(), Some("7"));
        assert_eq!(args, ["a", "b", "--sound"]);
        // a name with nothing after it, or absent, takes nothing
        assert_eq!(option(&mut args, "--sound"), None);
        assert_eq!(option(&mut args, "--voice"), None);
        assert_eq!(args, ["a", "b", "--sound"]);
    }
}
