//! Tokenization of text into vocabulary tokens, faithful to llama.cpp (b13435 for Qwen4,
//! b13526 for NemoChonk): BPE vocabulary of type "gpt2", pre-tokenization "qwen4", "tekken-num3" or "ming"
//! (Ming's own vocabulary file gives the same rules as Qwen4's, except that an accent written apart
//! from its letter is punctuation, not a letter).
//!
//! Four steps, in llama.cpp's order:
//! 1. isolate the special tokens (`<|im_start|>`…) that appear verbatim in the text;
//! 2. pre-tokenize each remaining piece with the `split_qwen` or `split_tekken` automaton;
//! 3. rewrite each byte as a visible character (GPT-2 convention);
//! 4. merge the characters pairwise according to merge rank.
//!
//! llama.cpp's quirks are reproduced as they are: it is the reference.

use crate::gguf::{Gguf, Val};
use crate::unicode_data::{RANGES, WHITESPACE};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io;

const NUMBER: u16 = 0x0002;
const LETTER: u16 = 0x0004;
const ACCENT: u16 = 0x0010;
const SPACE: u16 = 0x0100;

/// Token types in the GGUF file.
const TYPE_UNKNOWN: i64 = 2;
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Categories of a code point (never 0 for a real code point).
fn flags(cpt: u32) -> u16 {
    let i = RANGES.partition_point(|r| r.0 <= cpt);
    let f = if i == 0 || cpt >= 0x110000 { 0x0001 } else { RANGES[i - 1].1 };
    if WHITESPACE.binary_search(&cpt).is_ok() { f | SPACE } else { f }
}

/// True for a letter or a number of any script, and for nothing else (no accent mark).
pub fn letter_or_number(c: char) -> bool {
    flags(c as u32) & (LETTER | NUMBER) != 0
}

/// Decodes UTF-8 as llama.cpp does: an invalid byte becomes U+FFFD and we advance by one byte.
fn decode(text: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let b = |k: usize| text[i + k] as u32;
        let cont = |k: usize| i + k < text.len() && text[i + k] & 0xC0 == 0x80;
        let (cpt, len) = match text[i] {
            0x00..=0x7F => (b(0), 1),
            0xC0..=0xDF if cont(1) => ((b(0) & 0x1F) << 6 | (b(1) & 0x3F), 2),
            0xE0..=0xEF if cont(1) && cont(2) => ((b(0) & 0x0F) << 12 | (b(1) & 0x3F) << 6 | (b(2) & 0x3F), 3),
            0xF0..=0xF7 if cont(1) && cont(2) && cont(3) => {
                ((b(0) & 0x07) << 18 | (b(1) & 0x3F) << 12 | (b(2) & 0x3F) << 6 | (b(3) & 0x3F), 4)
            }
            _ => (0, 0),
        };
        // Too-long forms and values outside Unicode are rejected, as in llama.cpp.
        let ok = match len {
            1 => true,
            2 => cpt >= 0x80,
            3 => cpt >= 0x800,
            4 => (0x10000..=0x10FFFF).contains(&cpt),
            _ => false,
        };
        if ok {
            out.push(cpt);
            i += len;
        } else {
            out.push(0xFFFD);
            i += 1;
        }
    }
    out
}

/// Encodes a code point as UTF-8 (including values that Rust would reject in a `char`).
fn encode(cpt: u32, out: &mut Vec<u8>) {
    match cpt {
        0..=0x7F => out.push(cpt as u8),
        0x80..=0x7FF => out.extend([0xC0 | (cpt >> 6) as u8, 0x80 | (cpt & 0x3F) as u8]),
        0x800..=0xFFFF => out.extend([0xE0 | (cpt >> 12) as u8, 0x80 | (cpt >> 6 & 0x3F) as u8, 0x80 | (cpt & 0x3F) as u8]),
        _ => out.extend([
            0xF0 | (cpt >> 18) as u8,
            0x80 | (cpt >> 12 & 0x3F) as u8,
            0x80 | (cpt >> 6 & 0x3F) as u8,
            0x80 | (cpt & 0x3F) as u8,
        ]),
    }
}

/// llama.cpp's "qwen35" pre-tokenization (`unicode_regex_split_custom_qwen35`).
/// Returns the length, in code points, of each piece.
///
/// Original expression:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_qwen(cpts: &[u32], accents: bool) -> Vec<usize> {
    // Ming: `\p{M}` is absent from its expression, an accent alone is punctuation
    let letter = if accents { LETTER | ACCENT } else { LETTER };
    const OUT: u32 = u32::MAX;
    const CR: u32 = '\r' as u32;
    const LF: u32 = '\n' as u32;
    let fl: Vec<u16> = cpts.iter().map(|&c| flags(c)).collect();
    let end = cpts.len();
    let cpt_at = |p: usize| if p < end { cpts[p] } else { OUT };
    let fl_at = |p: usize| if p < end { fl[p] } else { 0 };
    let lower = |c: u32| if (b'A' as u32..=b'Z' as u32).contains(&c) { c + 32 } else { c };
    let is = |c: u32, s: &str| s.bytes().any(|b| b as u32 == c);

    let mut out = Vec::new();
    let mut pos = 0;
    while pos < end {
        let start = pos;
        let cpt = cpts[pos];
        let f = fl[pos];
        'rule: {
            // 's 't 'm 'd 're 've 'll, uppercase included
            if cpt == '\'' as u32 && pos + 1 < end {
                let a = lower(cpts[pos + 1]);
                if is(a, "stmd") {
                    pos += 2;
                    break 'rule;
                }
                if pos + 2 < end {
                    let b = lower(cpts[pos + 2]);
                    if (a == 'r' as u32 && b == 'e' as u32) || (a == 'v' as u32 && b == 'e' as u32) || (a == 'l' as u32 && b == 'l' as u32) {
                        pos += 3;
                        break 'rule;
                    }
                }
            }
            // an optional character, then letters and accents
            if !(cpt == CR || cpt == LF || f & NUMBER != 0) && (f | fl_at(pos + 1)) & letter != 0 {
                pos += 1;
                while fl_at(pos) & letter != 0 {
                    pos += 1;
                }
                break 'rule;
            }
            // a single digit
            if f & NUMBER != 0 {
                pos += 1;
                break 'rule;
            }
            // an optional space, then punctuation, then line endings
            let word = SPACE | letter | NUMBER;
            let mut f2 = if cpt == ' ' as u32 { fl_at(pos + 1) } else { f };
            if f2 & word == 0 {
                pos += (cpt == ' ' as u32) as usize;
                while f2 & word == 0 && f2 != 0 {
                    pos += 1;
                    f2 = fl_at(pos);
                }
                while cpt_at(pos) == CR || cpt_at(pos) == LF {
                    pos += 1;
                }
                break 'rule;
            }
            // whitespace
            let mut n = 0;
            let mut after_newline = 0;
            while fl_at(pos + n) & SPACE != 0 {
                if cpts[pos + n] == CR || cpts[pos + n] == LF {
                    after_newline = pos + n + 1;
                }
                n += 1;
            }
            if after_newline > 0 {
                pos = after_newline; // whitespace up to the last line ending
            } else if n > 1 && pos + n < end {
                pos += n - 1; // the last space stays attached to the next word
            } else if n > 0 {
                pos += n;
            } else {
                pos += 1; // nothing matches: a single character
            }
        }
        out.push(pos - start);
    }
    out
}

/// Mistral's "tekken-num3" pre-tokenization. Returns the length, in code points, of each piece.
///
/// Original expression, the alternatives tried in this order at each position:
/// `[^\r\n\p{L}\p{N}]?U*W+|[^\r\n\p{L}\p{N}]?U+W*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// where `U` is a letter or an accent other than a to z, and `W` one other than A to Z: only
/// the ASCII letters have a case. Numbers are cut in groups of 3 digits from the right.
fn split_tekken(cpts: &[u32]) -> Vec<usize> {
    const CR: u32 = '\r' as u32;
    const LF: u32 = '\n' as u32;
    let fl: Vec<u16> = cpts.iter().map(|&c| flags(c)).collect();
    let end = cpts.len();
    let cpt_at = |p: usize| if p < end { cpts[p] } else { u32::MAX };
    let fl_at = |p: usize| if p < end { fl[p] } else { 0 };
    let word = |p: usize| fl_at(p) & (LETTER | ACCENT) != 0;
    let upper = |p: usize| word(p) && !(b'a' as u32..=b'z' as u32).contains(&cpts[p]);
    let lower = |p: usize| word(p) && !(b'A' as u32..=b'Z' as u32).contains(&cpts[p]);
    // `U*W+` from `s`: the longest run of U that still leaves a W behind it, then all the W.
    let mixed = |s: usize| -> Option<usize> {
        let mut u = s;
        while upper(u) {
            u += 1;
        }
        (s..=u).rev().find(|&k| lower(k)).map(|mut k| {
            while lower(k) {
                k += 1;
            }
            k
        })
    };
    // `U+W*` from `s`.
    let capitals = |s: usize| -> Option<usize> {
        let mut k = s;
        while upper(k) {
            k += 1;
        }
        (k > s).then(|| {
            while lower(k) {
                k += 1;
            }
            k
        })
    };

    let mut out = Vec::new();
    let mut pos = 0;
    while pos < end {
        let start = pos;
        let (cpt, f) = (cpts[pos], fl[pos]);
        'rule: {
            // a word, after an optional character that is neither a letter, a digit nor a line ending
            let prefix = !(cpt == CR || cpt == LF || f & (LETTER | NUMBER) != 0);
            let found = [prefix.then(|| mixed(pos + 1)).flatten(), mixed(pos), prefix.then(|| capitals(pos + 1)).flatten(), capitals(pos)];
            if let Some(to) = found.into_iter().flatten().next() {
                pos = to;
                break 'rule;
            }
            // digits: what is left once the rest of the number is cut in threes
            if f & NUMBER != 0 {
                let mut run = 1;
                while fl_at(pos + run) & NUMBER != 0 {
                    run += 1;
                }
                pos += if run % 3 == 0 { 3 } else { run % 3 };
                break 'rule;
            }
            // an optional space, then punctuation, then line endings and slashes
            let other = |p: usize| p < end && fl[p] & (SPACE | LETTER | NUMBER) == 0;
            let from = pos + (cpt == ' ' as u32 && other(pos + 1)) as usize;
            if other(from) {
                pos = from;
                while other(pos) {
                    pos += 1;
                }
                while cpt_at(pos) == CR || cpt_at(pos) == LF || cpt_at(pos) == '/' as u32 {
                    pos += 1;
                }
                break 'rule;
            }
            // whitespace
            let mut n = 0;
            let mut after_newline = 0;
            while fl_at(pos + n) & SPACE != 0 {
                if cpts[pos + n] == CR || cpts[pos + n] == LF {
                    after_newline = pos + n + 1;
                }
                n += 1;
            }
            if after_newline > 0 {
                pos = after_newline; // whitespace up to the last line ending
            } else if n > 1 && pos + n < end {
                pos += n - 1; // the last space stays attached to the next word
            } else if n > 0 {
                pos += n;
            } else {
                pos += 1; // nothing matches: a single character
            }
        }
        out.push(pos - start);
    }
    out
}

pub struct Tokenizer {
    /// Text of each vocabulary token, in GPT-2 spelling (one character per byte).
    pub tokens: Vec<Box<[u8]>>,
    ids: HashMap<Box<[u8]>, u32>,
    /// "left right" → merge rank (the lowest goes first).
    ranks: HashMap<Box<[u8]>, u32>,
    /// Special tokens, from longest to shortest: (id, recognized only if requested).
    special: Vec<(u32, bool)>,
    /// Visible character that replaces each byte.
    byte_cpt: [u32; 256],
    /// True for control tokens (`<|im_end|>`…): they are not displayed.
    control: Vec<bool>,
    /// True: Mistral's pre-tokenization ("tekken-num3") instead of Qwen4's.
    tekken: bool,
    /// False for Ming: an accent written apart from its letter is punctuation, and a word is
    /// always built by its merges.
    accents: bool,
}

enum Frag {
    Raw(usize, usize),
    Tok(u32),
}

struct Sym {
    start: usize,
    n: usize,
    prev: i32,
    next: i32,
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> io::Result<Tokenizer> {
        // Frozen scope: only one vocabulary type is supported.
        let pre = g.str("tokenizer.ggml.pre")?;
        if g.str("tokenizer.ggml.model")? != "gpt2" || !matches!(pre, "qwen4" | "tekken-num3" | "ming") {
            return Err(bad("unsupported vocabulary (expected: gpt2 with qwen4, tekken-num3 or ming)"));
        }
        let tekken = pre == "tekken-num3";
        let accents = pre != "ming";
        let wants_bos = matches!(g.meta.get("tokenizer.ggml.add_bos_token"), Some(Val::B(true)));
        // Mistral's chat template writes the opening token itself: nothing is added here
        if wants_bos && !tekken {
            return Err(bad("automatic BOS token not supported"));
        }
        let text = |v: &Val| v.as_str().map(|s| s.as_bytes().into()).ok_or_else(|| bad("vocabulary: string expected"));
        let tokens = g.arr("tokenizer.ggml.tokens")?.iter().map(text).collect::<io::Result<Vec<Box<[u8]>>>>()?;
        let types = g.arr("tokenizer.ggml.token_type")?;
        if types.len() != tokens.len() {
            return Err(bad("vocabulary: inconsistent sizes"));
        }

        let mut ids = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            ids.insert(t.clone(), i as u32); // on duplicates, the last wins
        }
        let merges = g.arr("tokenizer.ggml.merges")?;
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            ranks.entry(text(m)?).or_insert(i as u32); // on duplicates, the first wins
        }

        let mut special = Vec::new();
        let control = types.iter().map(|ty| ty.as_i64() == Some(TYPE_CONTROL)).collect();
        for (i, ty) in types.iter().enumerate() {
            let ty = ty.as_i64().unwrap_or(0);
            if matches!(ty, TYPE_UNKNOWN | TYPE_CONTROL | TYPE_USER_DEFINED) && !tokens[i].is_empty() {
                special.push((i as u32, ty != TYPE_USER_DEFINED));
            }
        }
        // llama.cpp sorts by decreasing length without fixing the order of ties.
        special.sort_by_key(|&(id, _)| Reverse(tokens[id as usize].len()));

        // GPT-2 convention: printable bytes represent themselves, the others
        // take the code points starting at 256.
        let mut byte_cpt = [0u32; 256];
        let mut extra = 256;
        for (b, c) in byte_cpt.iter_mut().enumerate() {
            if matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
                *c = b as u32;
            } else {
                *c = extra;
                extra += 1;
            }
        }
        Ok(Tokenizer { tokens, ids, ranks, special, byte_cpt, control, tekken, accents })
    }

    /// Id of a token written exactly like this in the vocabulary (for special tokens).
    pub fn id(&self, text: &str) -> Option<u32> {
        self.ids.get(text.as_bytes()).copied()
    }

    /// Token id → the bytes of its text. A control token yields nothing. A token may
    /// stop in the middle of a character: it is up to the caller to glue the bytes back together.
    pub fn piece(&self, id: u32) -> Vec<u8> {
        let mut out = Vec::new();
        if self.control.get(id as usize) != Some(&false) {
            return out;
        }
        for cpt in decode(&self.tokens[id as usize]) {
            // the inverse of the GPT-2 convention: a visible character becomes its byte again
            match self.byte_cpt.iter().position(|&c| c == cpt) {
                Some(b) => out.push(b as u8),
                None => encode(cpt, &mut out),
            }
        }
        out
    }

    /// Text → token ids. `parse_special`: also recognize control tokens.
    pub fn encode(&self, text: &[u8], parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        for frag in self.partition(text, parse_special) {
            match frag {
                Frag::Tok(id) => out.push(id),
                Frag::Raw(a, b) => self.encode_raw(&text[a..b], &mut out),
            }
        }
        out
    }

    /// Splits the text around the special tokens that appear in it verbatim.
    fn partition(&self, text: &[u8], parse_special: bool) -> Vec<Frag> {
        let mut frags = Vec::new();
        if !text.is_empty() {
            frags.push(Frag::Raw(0, text.len()));
        }
        for &(id, control) in &self.special {
            if control && !parse_special {
                continue;
            }
            let needle = &*self.tokens[id as usize];
            if !frags.iter().any(|f| matches!(f, Frag::Raw(a, b) if b - a >= needle.len())) {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for frag in frags {
                let Frag::Raw(mut a, b) = frag else {
                    next.push(frag);
                    continue;
                };
                while let Some(at) = find(&text[a..b], needle) {
                    if at > 0 {
                        next.push(Frag::Raw(a, a + at));
                    }
                    next.push(Frag::Tok(id));
                    a += at + needle.len();
                }
                if a < b {
                    next.push(Frag::Raw(a, b));
                }
            }
            frags = next;
        }
        frags
    }

    /// Splits a piece of text that contains no special token.
    fn encode_raw(&self, text: &[u8], out: &mut Vec<u32>) {
        let cpts = decode(text);
        let (mut word, mut utf8, mut key) = (Vec::new(), Vec::new(), Vec::new());
        let mut start = 0;
        for len in if self.tekken { split_tekken(&cpts) } else { split_qwen(&cpts, self.accents) } {
            // Rewriting of the word: each byte becomes a visible character.
            utf8.clear();
            word.clear();
            for &c in &cpts[start..start + len] {
                encode(c, &mut utf8);
            }
            for &b in &utf8 {
                encode(self.byte_cpt[b as usize], &mut word);
            }
            start += len;
            self.bpe(&word, &mut key, out);
        }
    }

    fn rank(&self, word: &[u8], l: &Sym, r: &Sym, key: &mut Vec<u8>) -> Option<u32> {
        key.clear();
        key.extend_from_slice(&word[l.start..l.start + l.n]);
        key.push(b' ');
        key.extend_from_slice(&word[r.start..r.start + r.n]);
        self.ranks.get(&key[..]).copied()
    }

    /// BPE merges of a word, in rank order.
    fn bpe(&self, word: &[u8], key: &mut Vec<u8>, out: &mut Vec<u32>) {
        // Qwen4 and NemoChonk: a whole word present in the vocabulary is taken as is. Ming's
        // vocabulary file asks for the merges alone (`ignore_merges` is false).
        if let Some(&id) = self.ids.get(word).filter(|_| self.accents) {
            out.push(id);
            return;
        }
        let mut syms: Vec<Sym> = Vec::new();
        let mut at = 0;
        while at < word.len() {
            let n = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4][(word[at] >> 4) as usize].min(word.len() - at);
            let i = syms.len() as i32;
            syms.push(Sym { start: at, n, prev: i - 1, next: i + 1 });
            at += n;
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        // Queue of possible merges: (rank, left, right, size when added).
        let mut queue = BinaryHeap::new();
        let push = |syms: &[Sym], l: i32, r: i32, key: &mut Vec<u8>, queue: &mut BinaryHeap<_>| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (&syms[l as usize], &syms[r as usize]);
            if let Some(rank) = self.rank(word, a, b, key) {
                queue.push(Reverse((rank, l, r, a.n + b.n)));
            }
        };
        for i in 1..syms.len() as i32 {
            push(&syms, i - 1, i, key, &mut queue);
        }
        while let Some(Reverse((_, l, r, size))) = queue.pop() {
            let (ln, rn) = (syms[l as usize].n, syms[r as usize].n);
            if ln == 0 || rn == 0 || ln + rn != size {
                continue; // stale merge: one of the two sides has already changed
            }
            let after = syms[r as usize].next;
            syms[l as usize].n += rn;
            syms[l as usize].next = after;
            syms[r as usize].n = 0;
            if after >= 0 {
                syms[after as usize].prev = l;
            }
            let before = syms[l as usize].prev;
            push(&syms, before, l, key, &mut queue);
            push(&syms, l, after, key, &mut queue);
        }

        for s in syms.iter().filter(|s| s.n > 0) {
            let piece = &word[s.start..s.start + s.n];
            match self.ids.get(piece) {
                Some(&id) => out.push(id),
                // Absent from the vocabulary: llama.cpp then looks up byte by byte.
                None => out.extend(piece.iter().filter_map(|&b| self.ids.get(&[b][..]))),
            }
        }
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).find(|&i| hay[i] == needle[0] && &hay[i..i + needle.len()] == needle)
}
