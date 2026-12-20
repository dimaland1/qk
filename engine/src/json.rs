//! JSON, just what the API needs: reading a request, writing a string or a value.

use std::io;

#[derive(Debug, Clone, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    /// A number written without a decimal point or exponent; the others are `Num`.
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("JSON: {msg}"))
}

impl J {
    pub fn parse(text: &str) -> io::Result<J> {
        let mut p = Parser { s: text.as_bytes(), i: 0 };
        let v = p.value(0)?;
        p.space();
        if p.i == p.s.len() { Ok(v) } else { Err(bad("trailing text after the value")) }
    }

    /// Field of an object; `Null` if it is missing or if it is not an object.
    pub fn get(&self, key: &str) -> &J {
        match self {
            J::Obj(fields) => fields.iter().find(|(k, _)| k == key).map_or(&J::Null, |(_, v)| v),
            _ => &J::Null,
        }
    }

    pub fn str(&self) -> Option<&str> {
        if let J::Str(s) = self { Some(s) } else { None }
    }

    pub fn num(&self) -> Option<f64> {
        match self {
            J::Num(n) => Some(*n),
            J::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    /// True if it is an object that has this field, even if empty.
    pub fn has(&self, key: &str) -> bool {
        matches!(self, J::Obj(fields) if fields.iter().any(|(k, _)| k == key))
    }

    /// The value rewritten as JSON, like Python's `json.dumps(…, ensure_ascii=False)`: this is
    /// how the model's chat template presents the tools ("tojson").
    pub fn dump(&self) -> String {
        match self {
            J::Null => "null".into(),
            J::Bool(b) => b.to_string(),
            J::Int(n) => n.to_string(),
            J::Num(n) if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e16 => format!("{n:.1}"),
            J::Num(n) => n.to_string(),
            J::Str(s) => quote(s),
            J::Arr(items) => format!("[{}]", items.iter().map(J::dump).collect::<Vec<_>>().join(", ")),
            J::Obj(fields) => format!("{{{}}}", fields.iter().map(|(k, v)| format!("{}: {}", quote(k), v.dump())).collect::<Vec<_>>().join(", ")),
        }
    }

    pub fn arr(&self) -> &[J] {
        if let J::Arr(a) = self { a } else { &[] }
    }
}

/// A quoted string, ready to be placed in JSON.
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn eat(&mut self, word: &str) -> bool {
        let ok = self.s[self.i..].starts_with(word.as_bytes());
        if ok {
            self.i += word.len();
        }
        ok
    }

    fn value(&mut self, depth: usize) -> io::Result<J> {
        if depth > 64 {
            return Err(bad("nesting too deep"));
        }
        self.space();
        match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let mut fields = Vec::new();
                loop {
                    self.space();
                    if self.eat("}") {
                        return Ok(J::Obj(fields));
                    }
                    if !fields.is_empty() && !self.eat(",") {
                        return Err(bad("comma expected in an object"));
                    }
                    self.space();
                    let key = self.string()?;
                    self.space();
                    if !self.eat(":") {
                        return Err(bad("colon expected"));
                    }
                    fields.push((key, self.value(depth + 1)?));
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.space();
                    if self.eat("]") {
                        return Ok(J::Arr(items));
                    }
                    if !items.is_empty() && !self.eat(",") {
                        return Err(bad("comma expected in an array"));
                    }
                    items.push(self.value(depth + 1)?);
                }
            }
            Some(b'"') => Ok(J::Str(self.string()?)),
            Some(_) if self.eat("true") => Ok(J::Bool(true)),
            Some(_) if self.eat("false") => Ok(J::Bool(false)),
            Some(_) if self.eat("null") => Ok(J::Null),
            Some(_) => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                let text = std::str::from_utf8(&self.s[start..self.i]).unwrap_or("");
                match text.parse::<i64>() {
                    Ok(n) => Ok(J::Int(n)),
                    Err(_) => text.parse().map(J::Num).map_err(|_| bad("unexpected value")),
                }
            }
            None => Err(bad("unexpected end")),
        }
    }

    fn hex4(&mut self) -> io::Result<u32> {
        let h = self.s.get(self.i..self.i + 4).and_then(|h| std::str::from_utf8(h).ok()).ok_or_else(|| bad("incomplete \\u"))?;
        self.i += 4;
        u32::from_str_radix(h, 16).map_err(|_| bad("invalid \\u"))
    }

    fn string(&mut self) -> io::Result<String> {
        if !self.eat("\"") {
            return Err(bad("string expected"));
        }
        let mut out = Vec::new();
        loop {
            let c = *self.s.get(self.i).ok_or_else(|| bad("unterminated string"))?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|_| bad("badly encoded string")),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or_else(|| bad("unterminated string"))?;
                    self.i += 1;
                    let ch = match e {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'u' => {
                            let mut cp = self.hex4()?;
                            // the two halves (characters outside the Basic Multilingual Plane)
                            if (0xD800..0xDC00).contains(&cp) && self.eat("\\u") {
                                let low = self.hex4()?;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            char::from_u32(cp).unwrap_or('\u{FFFD}')
                        }
                        other => other as char, // "\"", "\\", "\/"
                    };
                    out.extend(ch.encode_utf8(&mut [0; 4]).as_bytes());
                }
                c => out.push(c),
            }
        }
    }
}
