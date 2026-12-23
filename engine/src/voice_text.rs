//! The text side of Ming's voice: how a text becomes what its small language model reads.
//!
//! A text is cut into pieces of at most about fifty words, at the ends of sentences and at
//! commas, and the voice says the pieces one after the other. Each piece is wrapped in an
//! instruction: a fixed request, the language to speak, the text, and a description of the
//! voice. Both follow the official program to the letter, quirks included, because the model
//! was trained on texts cut and wrapped that way: `text_fragments` and `input_embeddings` in
//! `talker/inference.py`, `talker/front/text_segment_cut.py`, `talker/front/toolkit.py` and
//! `talker/tts_prompt.py`.
//!
//! The official program also spells out the numbers and cleans the punctuation of Chinese and
//! English texts, with tables this engine does not read. `spoken` does that work its own way,
//! for French and English: a text is handed to the voice as someone would say it.

use crate::tok::{letter_or_number, Tokenizer};

/// The voice of the official example.
pub const VOICE: &str = "灵小柔";
const REQUEST: &str = "Please generate speech based on the following description.\n";
/// What stands for a dot that does not end a sentence (3.14, U.S.) while the text is cut.
const DOT: &str = "##DOT##";
const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
const SPACES: &str = " \t\n\r\x0b\x0c";

fn ideograph(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// The ideographs that count as a word each (a slightly shorter range, as in the official code).
fn counted(c: char) -> bool {
    ('\u{4e00}'..='\u{9fa5}').contains(&c)
}

/// A digit of any script. Slightly wider than the official test, which leaves out the numbers
/// that are not digits (², ½): a dot between two of those is kept from ending a sentence.
fn digit(c: char) -> bool {
    c.is_numeric()
}

/// A space as Python sees one: the Unicode spaces and four old separators.
fn space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// The length the cut reasons with: one per ideograph, one per run of unaccented letters.
fn length(text: &str) -> usize {
    let (mut n, mut inside) = (0, false);
    for c in text.chars() {
        let letter = c.is_ascii_alphabetic();
        n += (counted(c) || (letter && !inside)) as usize;
        inside = letter;
    }
    n
}

/// True if the text holds something else than punctuation and spaces.
fn valid(text: &str) -> bool {
    text.chars().any(|c| !PUNCTUATION.contains(c) && !SPACES.contains(c))
}

fn ends_a_sentence(text: &str) -> bool {
    text.ends_with(['。', '！', '？'])
}

/// Adds a clause to the pieces: glued to the last one while both fit in `most`.
fn append(pieces: &mut Vec<String>, new: &str, most: usize, tail: usize) {
    let new = new.trim_start_matches(|c| "，,:;".contains(c) || SPACES.contains(c));
    if !valid(new) {
        return;
    }
    let n = length(new);
    match pieces.last_mut() {
        Some(last) if length(last) + n <= most && !(ends_a_sentence(last) && n < tail) => {
            if !last.ends_with(' ') && new.starts_with(|c: char| c.is_ascii_alphanumeric()) {
                last.push(' ');
            }
            last.push_str(new);
        }
        _ => pieces.push(new.to_string()),
    }
}

/// Protects the dots between two characters of a kind: `1.5` becomes `1##DOT##5`.
fn protect(text: &str, kind: fn(char) -> bool) -> String {
    let c: Vec<char> = text.chars().collect();
    let (mut out, mut i) = (String::new(), 0);
    while i < c.len() {
        out.push(c[i]);
        if i + 2 < c.len() && kind(c[i]) && c[i + 1] == '.' && kind(c[i + 2]) {
            out.push_str(DOT);
            out.push(c[i + 2]);
            i += 2;
        }
        i += 1;
    }
    out
}

/// Last resort for a clause longer than `most` with no punctuation: cut between words.
fn by_word(text: &str, most: usize) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let (mut out, mut current, mut i) = (Vec::new(), String::new(), 0);
    while i < c.len() {
        let start = i;
        let run = |i: &mut usize, keep: &dyn Fn(char) -> bool| {
            while *i < c.len() && keep(c[*i]) {
                *i += 1;
            }
        };
        if space(c[i]) {
            run(&mut i, &space);
        } else if "，、；。！？,;!?".contains(c[i]) || counted(c[i]) {
            i += 1;
        } else if c[i].is_ascii_alphabetic() {
            run(&mut i, &|c| c.is_ascii_alphabetic());
        } else {
            run(&mut i, &|c| !c.is_ascii_alphabetic() && !counted(c));
        }
        let word: String = c[start..i].iter().collect();
        if length(&current) + length(&word) <= most {
            current.push_str(&word);
            continue;
        }
        if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
        match length(&word) > most {
            true => out.push(word),
            false => current = word,
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Cuts a clause longer than `most` at its punctuation (and at the dashes of a list).
fn split_long(text: &str, most: usize) -> Vec<String> {
    if length(text) <= most {
        return vec![text.to_string()];
    }
    let c: Vec<char> = text.chars().collect();
    let (mut clauses, mut current, mut i): (Vec<String>, String, usize) = (Vec::new(), String::new(), 0);
    while i < c.len() {
        let mark = if "，、；。！？,;!?".contains(c[i]) {
            1
        } else if space(c[i]) {
            let spaces = c[i..].iter().take_while(|&&c| space(c)).count();
            if c.get(i + spaces).is_some_and(|&c| "-•·".contains(c)) { spaces + 1 } else { 0 }
        } else {
            0
        };
        if mark == 0 {
            current.push(c[i]);
            i += 1;
            continue;
        }
        if !current.is_empty() {
            clauses.push(std::mem::take(&mut current));
        }
        let mark_text: String = c[i..i + mark].iter().collect();
        match clauses.last_mut() {
            Some(last) => last.push_str(&mark_text),
            None => clauses.push(mark_text),
        }
        i += mark;
    }
    if !current.is_empty() {
        clauses.push(current);
    }
    let (mut out, mut current) = (Vec::new(), String::new());
    for clause in clauses {
        let n = length(&clause);
        if n > most {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            out.extend(by_word(&clause, most));
        } else if length(&current) + n <= most {
            current.push_str(&clause);
        } else {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            current = clause;
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Cuts a text into pieces of at most `most` words (`cut_text_by_semantic_length`): sentence
/// by sentence, clause by clause, a clause of less than `tail` words going with the next one.
/// A text that had to be cut comes back with the Chinese forms of `. ! ? ,`.
fn cut(text: &str, most: usize, tail: usize) -> Vec<String> {
    if !valid(text) {
        return Vec::new();
    }
    let mut t = protect(text, digit);
    for _ in 0..3 {
        t = protect(&t, |c| c.is_ascii_uppercase());
    }
    let t = t.replace('\n', " ").replace("。，", "。");
    if length(&t) <= most {
        return vec![t.replace(DOT, ".")];
    }
    let wide = |c| match c {
        '.' => '。',
        '!' => '！',
        '?' => '？',
        ',' => '，',
        c => c,
    };
    let (mut sentences, mut current): (Vec<String>, String) = (Vec::new(), String::new());
    for c in t.chars().map(wide) {
        current.push(c);
        if "。！？".contains(c) {
            if !current.trim_matches(space).is_empty() {
                sentences.push(current.trim_matches(space).to_string());
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        let rest = current.trim_matches(space);
        sentences.push(format!("{rest}{}", if ends_a_sentence(rest) { "" } else { "。" }));
    }
    let mut out = Vec::new();
    for sentence in &sentences {
        let (mut clauses, mut current): (Vec<String>, String) = (Vec::new(), String::new());
        let close = |current: &mut String, clauses: &mut Vec<String>| {
            let clause = current.trim_matches(space);
            if valid(clause) {
                clauses.push(clause.to_string());
            } else if let Some(last) = clauses.last_mut() {
                last.push_str(clause);
            }
            current.clear();
        };
        for c in sentence.chars() {
            current.push(c);
            if "，;；".contains(c) {
                close(&mut current, &mut clauses);
            }
        }
        if !current.is_empty() {
            close(&mut current, &mut clauses);
        }
        let mut i = 0;
        while i < clauses.len() {
            let n = length(&clauses[i]);
            if n < tail && i + 1 < clauses.len() {
                let both = format!("{}{}", clauses[i], clauses[i + 1]);
                if length(&both) <= most {
                    append(&mut out, &both, most, tail);
                    i += 2;
                    continue;
                }
            }
            if n > most {
                split_long(&clauses[i], most).iter().for_each(|part| append(&mut out, part, most, tail));
            } else {
                append(&mut out, &clauses[i], most, tail);
            }
            i += 1;
        }
    }
    out.iter().map(|piece| piece.replace(DOT, ".")).collect()
}

/// Ends a text that has no final punctuation (`add_period`).
fn add_period(text: &str) -> String {
    let s = text.trim_end_matches(space);
    let Some(last) = s.chars().last() else {
        return ".".into();
    };
    if "，,、;；".contains(last) {
        return format!("{}{}", &s[..s.len() - last.len_utf8()], if s.chars().any(ideograph) { '。' } else { '.' });
    }
    if !letter_or_number(last) {
        return s.to_string();
    }
    format!("{s}{}", if ideograph(last) || ('\u{3400}'..='\u{4dbf}').contains(&last) { '。' } else { '.' })
}

/// The pieces the voice says one after the other (`text_fragments`). The text is read
/// character by character; what was read is cut and handed over at the end of a sentence once
/// it holds 12 characters (8 after the first pieces), or at a comma once it holds 36.
pub fn pieces(text: &str) -> Vec<String> {
    let (mut held, mut out): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    let enough = |held: &Vec<String>, made: usize| held.len() >= 12 || (made > 0 && held.len() >= 8);
    let last = |held: &Vec<String>| held.last().and_then(|s| s.chars().last());
    for c in text.chars() {
        let hand_over = match c {
            '！' | '？' | '。' | '!' | '?' if enough(&held, out.len()) => true,
            '，' | ',' if held.len() >= 36 => true,
            '.' if enough(&held, out.len()) && !last(&held).is_some_and(|c| c.is_ascii_digit()) => true,
            '\n' => {
                // a line break ends nothing by itself: a comma in a Chinese text, nothing otherwise
                if !held.is_empty() {
                    if !held.concat().chars().any(ideograph) {
                        held.push(String::new());
                    } else if last(&held).is_some_and(ideograph) {
                        held.push("，".into());
                    }
                }
                if !enough(&held, out.len()) {
                    continue;
                }
                out.extend(cut(&held.concat().replace('`', ""), 50, 5));
                held.clear();
                continue;
            }
            _ => false,
        };
        held.push(c.to_string());
        if hand_over {
            out.extend(cut(&held.concat().replace('`', ""), 50, 5));
            held.clear();
        }
    }
    let rest = held.concat();
    if rest.chars().any(|c| c.is_ascii_alphabetic() || ideograph(c) || ('1'..='9').contains(&c)) {
        out.extend(cut(&add_period(&rest.replace('`', "")), 50, 5));
    }
    out
}

/// The text as the official program takes it: a leading label followed by a tab is dropped.
pub fn unlabelled(text: &str) -> &str {
    match text.split_once('\t') {
        Some((label, rest)) if (1..=16).contains(&label.len()) && label.chars().all(|c| c.is_ascii_alphabetic()) => rest,
        _ => text,
    }
}

/// The slices a piece may take before it is held to be a failed draw: three times what its
/// text calls for (about one slice per letter, three per ideograph, at 12.5 slices a second),
/// and never more than the thousand of the official program.
pub fn most_slices(piece: &str) -> usize {
    let wanted: usize = piece.chars().filter(|c| !space(*c)).map(|c| if ideograph(c) { 10 } else { 3 }).sum();
    (25 + wanted).min(1000)
}

/// The line that names the language to speak, empty for Chinese, English or no language
/// (`append_optional_target_language`).
fn target(language: Option<&str>) -> String {
    let Some(language) = language.map(str::trim).filter(|l| !l.is_empty()) else {
        return String::new();
    };
    let key = language.to_lowercase().replace('_', "-");
    let name = match key.as_str() {
        "zh" | "zh-cn" | "chinese" | "en" | "en-us" | "en-gb" | "english" => return String::new(),
        "ja" | "japanese" => "Japanese",
        "ko" | "korean" => "Korean",
        "de" | "german" => "German",
        "fr" | "french" => "French",
        "es" | "spanish" => "Spanish",
        "yue" | "zh-yue" | "cantonese" => "Chinese",
        _ => language,
    };
    format!("Target language: {name}.\n")
}

/// The description of a named voice, as the model saw it in training
/// (`build_task_instruction("IP", ip=...)`).
fn description(voice: &str) -> String {
    let name = voice.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "{{\"audio_sequence\": [{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": null, \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, \"BGM\": {{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, \"IP\": \"{name}\"}}]}}"
    )
}

/// What the voice's language model reads to say one piece (`input_embeddings`). The parts are
/// split into tokens one by one, as the official program does.
pub fn prompt(tok: &Tokenizer, piece: &str, language: Option<&str>, voice: &str) -> Vec<u32> {
    let (request, description) = (format!("{REQUEST}{}", target(language)), description(voice));
    let parts = [
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        "<|im_start|>user\n",
        &request,
        " Text input:\n",
        piece,
        "<|im_end|>\n",
        "<|im_start|>assistant\n",
        &description,
        "<|im_end|>",
        "<audio>",
    ];
    parts.iter().flat_map(|part| tok.encode(part.as_bytes(), true)).collect()
}

/// The language a text is made speakable in: numbers are spelled out in French or in English,
/// and left as digits in any other language.
#[derive(Clone, Copy, PartialEq)]
enum Tongue {
    French,
    English,
    Other,
}

fn tongue(text: &str, language: Option<&str>) -> Tongue {
    match language.map(|l| l.trim().to_lowercase()).as_deref() {
        Some("fr" | "french") => Tongue::French,
        Some("en" | "en-us" | "en-gb" | "en_us" | "en_gb" | "english") => Tongue::English,
        None | Some("") if !text.chars().any(ideograph) => Tongue::English,
        _ => Tongue::Other,
    }
}

/// A whole number below a thousand million million, in French words.
fn french(n: u64) -> String {
    const SMALL: [&str; 17] = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize"];
    const TENS: [&str; 7] = ["", "dix", "vingt", "trente", "quarante", "cinquante", "soixante"];
    fn below_100(n: u64) -> String {
        match n {
            0..=16 => SMALL[n as usize].into(),
            17..=19 => format!("dix-{}", SMALL[n as usize - 10]),
            20..=69 => match n % 10 {
                0 => TENS[n as usize / 10].into(),
                1 => format!("{} et un", TENS[n as usize / 10]),
                u => format!("{}-{}", TENS[n as usize / 10], SMALL[u as usize]),
            },
            71 => "soixante et onze".into(),
            70..=79 => format!("soixante-{}", below_100(n - 60)),
            80 => "quatre-vingts".into(),
            _ => format!("quatre-vingt-{}", below_100(n - 80)),
        }
    }
    fn below_1000(n: u64) -> String {
        match (n / 100, n % 100) {
            (0, r) => below_100(r),
            (1, 0) => "cent".into(),
            (1, r) => format!("cent {}", below_100(r)),
            (h, 0) => format!("{} cents", SMALL[h as usize]),
            (h, r) => format!("{} cent {}", SMALL[h as usize], below_100(r)),
        }
    }
    if n == 0 {
        return "zéro".into();
    }
    let mut parts = Vec::new();
    for (size, name) in [(1_000_000_000_000u64, "billion"), (1_000_000_000, "milliard"), (1_000_000, "million")] {
        let k = n / size % 1000;
        if k > 0 {
            parts.push(format!("{} {name}{}", below_1000(k), if k > 1 { "s" } else { "" }));
        }
    }
    match n / 1000 % 1000 {
        0 => {}
        1 => parts.push("mille".into()),
        // "quatre-vingt mille", "deux cent mille": no plural mark before "mille"
        k => parts.push(format!("{} mille", below_1000(k).trim_end_matches('s'))),
    }
    if n % 1000 > 0 {
        parts.push(below_1000(n % 1000));
    }
    parts.join(" ")
}

/// A whole number below a thousand million million, in English words.
fn english(n: u64) -> String {
    const SMALL: [&str; 20] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
    const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    fn below_1000(n: u64) -> String {
        let below_100 = |n: u64| match (n, n % 10) {
            (0..=19, _) => SMALL[n as usize].to_string(),
            (_, 0) => TENS[n as usize / 10].to_string(),
            (_, u) => format!("{}-{}", TENS[n as usize / 10], SMALL[u as usize]),
        };
        match (n / 100, n % 100) {
            (0, r) => below_100(r),
            (h, 0) => format!("{} hundred", SMALL[h as usize]),
            (h, r) => format!("{} hundred {}", SMALL[h as usize], below_100(r)),
        }
    }
    if n == 0 {
        return "zero".into();
    }
    let mut parts = Vec::new();
    for (size, name) in [(1_000_000_000_000u64, " trillion"), (1_000_000_000, " billion"), (1_000_000, " million"), (1000, " thousand"), (1, "")] {
        let k = n / size % 1000;
        if k > 0 {
            parts.push(format!("{}{name}", below_1000(k)));
        }
    }
    parts.join(" ")
}

/// A run of digits in words: a number, or digit after digit when it is not one that is read
/// as a number (a leading zero, more than fifteen digits).
fn digits_said(digits: &str, t: Tongue) -> String {
    let say = |n: u64| if t == Tongue::French { french(n) } else { english(n) };
    match digits.parse::<u64>() {
        Ok(n) if digits.len() <= 15 && (digits.len() == 1 || !digits.starts_with('0')) => say(n),
        _ => digits.chars().filter_map(|c| c.to_digit(10)).map(|d| say(d as u64)).collect::<Vec<_>>().join(" "),
    }
}

/// The word of a unit written after a number (`g`, `kg`, `ml`, `cm`, `min`...), one or several.
fn unit(short: &str, several: bool, t: Tongue) -> Option<String> {
    let (fr, en) = match short {
        "g" => ("gramme", "gram"),
        "kg" => ("kilogramme", "kilogram"),
        "mg" => ("milligramme", "milligram"),
        "l" | "L" => ("litre", "liter"),
        "ml" | "mL" => ("millilitre", "milliliter"),
        "cl" | "cL" => ("centilitre", "centiliter"),
        "m" => ("mètre", "meter"),
        "cm" => ("centimètre", "centimeter"),
        "mm" => ("millimètre", "millimeter"),
        "km" => ("kilomètre", "kilometer"),
        "min" => ("minute", "minute"),
        "h" => ("heure", "hour"),
        _ => return None,
    };
    Some(format!("{}{}", if t == Tongue::French { fr } else { en }, if several { "s" } else { "" }))
}

/// A pictogram or an arrow: nothing the voice can say.
fn pictogram(c: char) -> bool {
    matches!(c, '\u{1f000}'..='\u{1faff}' | '\u{2600}'..='\u{27bf}' | '\u{2190}'..='\u{21ff}' | '\u{fe0f}' | '\u{200d}')
}

/// One line made speakable (see `spoken`); empty if nothing is left to say.
fn line_spoken(line: &str, t: Tongue) -> String {
    // the mark that opens a title, a quotation, an item of a list ("- ", "3. ", "2) ")
    let mut rest = line.trim();
    loop {
        let numbered = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        let after = if let Some(r) = rest.strip_prefix(['-', '*', '+', '•', '–', '—', '>']) {
            r
        } else if rest.starts_with('#') {
            rest.trim_start_matches('#')
        } else if numbered.len() < rest.len() && numbered.starts_with(['.', ')']) {
            &numbered[1..]
        } else {
            break;
        };
        // a mark is followed by a space: "-5 degrees", "3.5 litres" and "*emphasis*" are not marks
        if !after.starts_with(space) && !after.is_empty() && !rest.starts_with('#') {
            break;
        }
        rest = after.trim_start();
    }
    let chars: Vec<char> = rest.chars().filter(|&c| !matches!(c, '*' | '`' | '~' | '#') && !pictogram(c)).collect();
    let (mut out, mut i) = (String::new(), 0);
    let letter = |i: usize| chars.get(i).is_some_and(|c| c.is_alphabetic());
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        match c {
            '(' | '[' | '{' => out.push_str(", "),
            ')' | ']' | '}' => out.push(','),
            '_' if chars.get(i) == Some(&'_') || out.ends_with('_') => {}
            '%' if t != Tongue::Other => out.push_str(if t == Tongue::French { " pour cent" } else { " percent" }),
            '°' if t != Tongue::Other => {
                i += matches!(chars.get(i), Some('C' | 'F')) as usize;
                out.push_str(if t == Tongue::French { " degrés" } else { " degrees" });
            }
            '&' if t != Tongue::Other => out.push_str(if t == Tongue::French { " et " } else { " and " }),
            // a number, unless it is glued to a word before it (H2O, b13) or to letters after it (2e, 1st)
            _ if c.is_ascii_digit() && t != Tongue::Other && !(i >= 2 && chars[i - 2].is_alphabetic()) => {
                let mut whole = String::from(c);
                loop {
                    while chars.get(i).is_some_and(char::is_ascii_digit) {
                        whole.push(chars[i]);
                        i += 1;
                    }
                    // a separator of thousands: a narrow or no-break space, or an English comma
                    let three = (1..=3).all(|k| chars.get(i + k).is_some_and(char::is_ascii_digit)) && !chars.get(i + 4).is_some_and(char::is_ascii_digit);
                    match chars.get(i) {
                        Some('\u{a0}' | '\u{202f}') if three => i += 1,
                        Some(',') if three && t == Tongue::English => i += 1,
                        _ => break,
                    }
                }
                // the part after the decimal mark, said digit by digit past two digits
                let mut part = String::new();
                if matches!(chars.get(i), Some('.' | ',')) && chars.get(i + 1).is_some_and(char::is_ascii_digit) {
                    let mut j = i + 1;
                    while chars.get(j).is_some_and(char::is_ascii_digit) {
                        part.push(chars[j]);
                        j += 1;
                    }
                    i = j;
                }
                let glued = i;
                let after = i + chars.get(i).is_some_and(|&c| c == ' ') as usize;
                let mut end = after;
                while letter(end) {
                    end += 1;
                }
                let word: String = chars[after..end].iter().collect();
                let several = whole.parse::<u64>().map_or(true, |n| n > 1) || !part.is_empty();
                let named = if chars.get(end) == Some(&'\'') || chars.get(end) == Some(&'’') { None } else { unit(&word, several, t) };
                if letter(glued) && named.is_none() {
                    // "2e", "1st", "3D": left as written
                    out.push_str(&whole);
                    if !part.is_empty() {
                        out.push('.');
                        out.push_str(&part);
                    }
                    continue;
                }
                // "une heure", "une minute": the two units that are feminine in French
                let one = whole == "1" && part.is_empty() && t == Tongue::French && named.as_deref().is_some_and(|n| n == "heure" || n == "minute");
                out.push_str(&if one { "une".into() } else { digits_said(&whole, t) });
                if !part.is_empty() {
                    out.push_str(if t == Tongue::French { " virgule " } else { " point " });
                    let as_digits = part.len() > 2 || part.starts_with('0');
                    out.push_str(&if as_digits { part.chars().map(|d| digits_said(&d.to_string(), t)).collect::<Vec<_>>().join(" ") } else { digits_said(&part, t) });
                }
                if let Some(name) = named {
                    out.push(' ');
                    out.push_str(&name);
                    i = end;
                }
            }
            _ => out.push(c),
        }
    }
    // the spaces and the commas the changes left behind
    let mut s = out.split_whitespace().collect::<Vec<_>>().join(" ");
    loop {
        let before = s.len();
        for (from, to) in [(" ,", ","), (",,", ","), (", .", "."), (",.", "."), (", :", " :"), (",:", ":"), (", ;", " ;"), (",;", ";"), (", !", " !"), (",!", "!"), (", ?", " ?"), (",?", "?"), (" .", ".")] {
            s = s.replace(from, to);
        }
        if s.len() == before {
            break;
        }
    }
    let s = s.trim_start_matches([',', ' ', '.', ':', ';']).trim_end_matches([',', ' ']);
    match s.chars().last() {
        None => String::new(),
        Some(last) if letter_or_number(last) => format!("{s}."),
        Some(_) => s.to_string(),
    }
}

/// A text made speakable, for a text that was written to be read: the voice learned on plain
/// sentences, and a list dash, a digit or a parenthesis can give a piece of sound that does
/// not stop. Line by line: the marks of a list or of a title go, the emphasis marks and the
/// pictograms too, what is between parentheses goes between commas, the numbers and a few
/// units and signs are spelled out (in French for `fr`, in English for `en` or no language,
/// left as they are otherwise), and a line that ends on a word gets its full stop.
pub fn spoken(text: &str, language: Option<&str>) -> String {
    let t = tongue(text, language);
    text.lines().map(|line| line_spoken(line, t)).filter(|l| valid(l)).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod spoken_tests {
    use super::*;

    #[test]
    fn a_recipe_is_made_speakable() {
        let fr = |t: &str| spoken(t, Some("fr"));
        assert_eq!(fr("- 1 œuf (pour le glaçage)"), "un œuf, pour le glaçage.");
        assert_eq!(fr("**Ingrédients :**"), "Ingrédients :");
        assert_eq!(fr("1. Préchauffez le four à 180°C."), "Préchauffez le four à cent quatre-vingts degrés.");
        assert_eq!(fr("- 4 à 5 pommes\n- 200 g de farine"), "quatre à cinq pommes.\ndeux cents grammes de farine.");
        assert_eq!(fr("5. Enfournez pendant 25 à 30 minutes."), "Enfournez pendant vingt-cinq à trente minutes.");
        assert_eq!(fr("Il fait 3,5 km en 1 h."), "Il fait trois virgule cinq kilomètres en une heure.");
        assert_eq!(fr("Le ciel est bleu à cause de la diffusion de Rayleigh."), "Le ciel est bleu à cause de la diffusion de Rayleigh.");
        assert_eq!(fr("## Titre\n\n> cité 😀"), "Titre.\ncité.");
        assert_eq!(fr("Le 2e étage, la 3D, H2O et 50 % de l'eau."), "Le 2e étage, la 3D, H2O et cinquante pour cent de l'eau.");
    }

    #[test]
    fn numbers_are_spelled_out() {
        for (n, words) in [(0, "zéro"), (21, "vingt et un"), (71, "soixante et onze"), (80, "quatre-vingts"), (81, "quatre-vingt-un"), (99, "quatre-vingt-dix-neuf"), (200, "deux cents"), (201, "deux cent un"), (1000, "mille"), (80_000, "quatre-vingt mille"), (1_234_567, "un million deux cent trente-quatre mille cinq cent soixante-sept"), (2026, "deux mille vingt-six")] {
            assert_eq!(french(n), words);
        }
        for (n, words) in [(0, "zero"), (13, "thirteen"), (40, "forty"), (99, "ninety-nine"), (100, "one hundred"), (2026, "two thousand twenty-six"), (1_000_001, "one million one")] {
            assert_eq!(english(n), words);
        }
        assert_eq!(spoken("Bake at 350°F for 1,200 seconds (or 20 min).", None), "Bake at three hundred fifty degrees for one thousand two hundred seconds, or twenty minutes.");
        assert_eq!(spoken("Call 0612 now. 3.14 is pi.", Some("en")), "Call zero six one two now. three point fourteen is pi.");
        assert_eq!(spoken("Er hat 3 Hunde.", Some("de")), "Er hat 3 Hunde.");
    }
}
