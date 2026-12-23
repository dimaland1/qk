//! Ming's ear: a sound becomes a few states placed in the text, where the model reads them
//! like words.
//!
//! The chain, as the official program does it: the wave at 16 kHz; its spectrum on 128 mel
//! bands, one column every 10 ms (Whisper's recipe); a 32-layer encoder (Whisper's, without its
//! padding to 30 seconds); three convolutions that keep one state out of eight; one last matrix;
//! and each state brought to length 1. A second of sound ends up as about 6 states.
//!
//! The encoder's weights (1.3 GB) are read from the file for the time of a sound and released.

use crate::calc::{each_chunk, par_map, Mat};
use crate::weights::WeightStore;
use std::f64::consts::PI;
use std::io;
use std::path::Path;

/// The sample rate the model listens at.
pub const RATE: u32 = 16000;
/// Spectrum: windows of 400 samples, one every 160.
const WINDOW: usize = 400;
const HOP: usize = 160;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// A WAV file as one channel of samples in [-1, 1] (the mean of its channels), and its rate.
/// Read: whole-number samples of 16, 24 or 32 bits, and 32-bit floats.
/// A sound file as samples and their rate. A WAV file is read here; for any other format the
/// engine asks `ffmpeg`, if the machine has it, for a WAV copy (reading MP3 itself is not written yet).
pub fn load(path: &Path) -> io::Result<(Vec<f32>, u32)> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
        return load_wav(path);
    }
    let copy = std::env::temp_dir().join(format!("qk-sound-{}.wav", std::process::id()));
    let done = std::process::Command::new("ffmpeg").args(["-v", "error", "-y", "-i"]).arg(path).args(["-ac", "1", "-c:a", "pcm_s16le"]).arg(&copy).status();
    let sound = match done {
        Ok(s) if s.success() => load_wav(&copy),
        Ok(_) => Err(io::Error::other("ffmpeg could not read this sound")),
        Err(_) => Err(io::Error::other("qk reads WAV files; for another format it asks ffmpeg, which was not found")),
    };
    let _ = std::fs::remove_file(&copy);
    sound
}

pub fn load_wav(path: &Path) -> io::Result<(Vec<f32>, u32)> {
    let b = std::fs::read(path)?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(bad("not a WAV file (convert the sound to WAV first)"));
    }
    let (mut at, mut fmt, mut data) = (12, None, None);
    while at + 8 <= b.len() {
        let size = u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &b[at + 8..(at + 8 + size).min(b.len())];
        match &b[at..at + 4] {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        at += 8 + size + (size & 1);
    }
    let (fmt, data) = (fmt.ok_or_else(|| bad("WAV without a format"))?, data.ok_or_else(|| bad("WAV without samples"))?);
    if fmt.len() < 16 {
        return Err(bad("WAV format too short"));
    }
    let short = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]) as usize;
    let (mut code, channels, bits) = (short(0), short(2), short(14));
    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
    if code == 0xFFFE && fmt.len() >= 26 {
        code = short(24); // "extensible" header: the real code opens its sub-format
    }
    let sample: fn(&[u8]) -> f32 = match (code, bits) {
        (1, 16) => |s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
        (1, 24) => |s| (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8388608.0,
        (1, 32) => |s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2147483648.0,
        (3, 32) => |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        _ => return Err(bad(format!("WAV samples of kind {code} on {bits} bits: not read yet"))),
    };
    if channels == 0 || rate == 0 {
        return Err(bad("WAV without channels or without a rate"));
    }
    let width = bits / 8;
    let wave = data.chunks_exact(width * channels).map(|frame| frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32).collect();
    Ok((wave, rate))
}

/// The wave at another rate, by the method of the official program (torchaudio's default: each
/// new sample is a sum of 2 × 6 zero crossings of a cardinal sine under a Hann window).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = gcd(from, to);
    let (orig, new) = ((from / g) as usize, (to / g) as usize);
    let (crossings, rolloff) = (6.0f64, 0.99f64);
    let base = orig.min(new) as f64 * rolloff;
    let width = (crossings * orig as f64 / base).ceil() as usize;
    let len = 2 * width + orig;
    // one filter per new sample of a period: `new` filters of `len` weights
    let mut filters = vec![0f32; new * len];
    for (i, filter) in filters.chunks_exact_mut(len).enumerate() {
        for (j, w) in filter.iter_mut().enumerate() {
            let t = ((j as f64 - width as f64) / orig as f64 - i as f64 / new as f64) * base;
            let t = t.clamp(-crossings, crossings);
            let window = (t * PI / crossings / 2.0).cos().powi(2);
            let t = t * PI;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            *w = (sinc * window * base / orig as f64) as f32;
        }
    }
    let at = |p: isize| if p >= 0 && (p as usize) < x.len() { x[p as usize] } else { 0.0 };
    let target = (new * x.len()).div_ceil(orig);
    (0..target)
        .map(|o| {
            let (period, i) = (o / new, o % new);
            let filter = &filters[i * len..(i + 1) * len];
            filter.iter().enumerate().map(|(j, &w)| w * at((period * orig + j) as isize - width as isize)).sum()
        })
        .collect()
}

/// The triangular filters that gather the 201 frequencies of a window into `n_mels` bands
/// (the "Slaney" mel scale: linear up to 1 kHz, logarithmic above; each filter of area 1).
fn mel_filters(n_mels: usize) -> Vec<f64> {
    let step = 6.4f64.ln() / 27.0;
    let to_mel = |f: f64| if f < 1000.0 { f * 3.0 / 200.0 } else { 15.0 + (f / 1000.0).ln() / step };
    let to_hz = |m: f64| if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((m - 15.0) * step).exp() };
    let top = to_mel(RATE as f64 / 2.0);
    let edge: Vec<f64> = (0..n_mels + 2).map(|i| to_hz(top * i as f64 / (n_mels + 1) as f64)).collect();
    let bins = WINDOW / 2 + 1;
    let mut filters = vec![0f64; n_mels * bins];
    for m in 0..n_mels {
        for k in 0..bins {
            let f = k as f64 * RATE as f64 / WINDOW as f64;
            let rise = (f - edge[m]) / (edge[m + 1] - edge[m]);
            let fall = (edge[m + 2] - f) / (edge[m + 2] - edge[m + 1]);
            filters[m * bins + k] = rise.min(fall).max(0.0) * 2.0 / (edge[m + 2] - edge[m]);
        }
    }
    filters
}

/// The spectrum the encoder reads: [n_mels × columns], one column per 10 ms of a wave at 16 kHz.
/// Whisper's recipe: energy per frequency of each window, gathered in mel bands, in decimal
/// logarithm, kept within 8 of the loudest value, then brought around [-1, 1].
pub fn log_mel(x: &[f32], n_mels: usize) -> io::Result<Vec<f32>> {
    if x.len() <= WINDOW / 2 {
        return Err(bad("sound too short to be listened to"));
    }
    let n = x.len() as isize;
    // the wave is mirrored at both ends over half a window
    let at = |p: isize| x[(if p < 0 { -p } else if p >= n { 2 * (n - 1) - p } else { p }) as usize] as f64;
    let window: Vec<f64> = (0..WINDOW).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / WINDOW as f64).cos()).collect();
    let turn: Vec<(f64, f64)> = (0..WINDOW).map(|i| (2.0 * PI * i as f64 / WINDOW as f64).sin_cos()).collect();
    let (bins, filters) = (WINDOW / 2 + 1, mel_filters(n_mels));
    let columns = x.len() / HOP;
    let mut mel: Vec<f32> = par_map(columns, |t| {
        let frame: Vec<f64> = (0..WINDOW).map(|i| window[i] * at((t * HOP + i) as isize - (WINDOW / 2) as isize)).collect();
        let power: Vec<f64> = (0..bins)
            .map(|k| {
                let (mut re, mut im) = (0f64, 0f64);
                for (i, &v) in frame.iter().enumerate() {
                    let (sin, cos) = turn[k * i % WINDOW];
                    re += v * cos;
                    im -= v * sin;
                }
                re * re + im * im
            })
            .collect();
        filters.chunks_exact(bins).map(|f| f.iter().zip(&power).map(|(a, b)| a * b).sum::<f64>().max(1e-10).log10() as f32).collect::<Vec<f32>>()
    })
    .into_iter()
    .flatten()
    .collect();
    let floor = mel.iter().fold(f32::MIN, |a, &b| a.max(b)) - 8.0;
    mel.iter_mut().for_each(|v| *v = (v.max(floor) + 4.0) / 4.0);
    Ok(mel)
}

/// The share of a bell curve below `x`, times `x`: the encoder's activation (exact GELU).
fn gelu(x: f32) -> f32 {
    let z = x as f64 / std::f64::consts::SQRT_2;
    // far from zero: the tail of the bell, by its expansion; near zero: the series of its integral
    let tail = |z: f64| {
        let q = 1.0 / (z * z);
        (-z * z).exp() / (z * PI.sqrt()) * (1.0 - q / 2.0 + 0.75 * q * q - 1.875 * q * q * q + 6.5625 * q * q * q * q)
    };
    let below = if z <= -3.0 {
        0.5 * tail(-z)
    } else if z >= 3.0 {
        1.0 - 0.5 * tail(z)
    } else {
        let (mut sum, mut term, mut n) = (z, z, 0f64);
        while term.abs() > 1e-17 * sum.abs().max(1e-300) && n < 200.0 {
            n += 1.0;
            term *= -z * z / n;
            sum += term / (2.0 * n + 1.0);
        }
        0.5 + sum / PI.sqrt()
    };
    (x as f64 * below) as f32
}

/// The same activation, quickly: the error function by a polynomial (Abramowitz and Stegun
/// 7.1.26, within 0.0000002 of the exact one).
fn gelu_quick(x: f32) -> f32 {
    let z = (x * std::f32::consts::FRAC_1_SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = 1.0 - poly * (-z * z).exp();
    0.5 * x * (1.0 + if x < 0.0 { -erf } else { erf })
}

/// The encoder and the projector of a model file.
pub struct Ear<'a> {
    store: &'a WeightStore,
    pub n_mels: usize,
    n_state: usize,
    heads: usize,
    layers: usize,
    /// Columns of spectrum encoded at once (30 seconds): a longer sound is cut in pieces.
    chunk: usize,
    /// True: every matrix is read again from the file and its products add up in double
    /// precision, to compare number for number with the official program. False (the usual
    /// way): the matrices stay in memory from one sound to the next, and their products add
    /// up in single precision.
    pub exact: bool,
}

impl<'a> Ear<'a> {
    pub fn open(store: &'a WeightStore) -> io::Result<Ear<'a>> {
        let num = |k: &str| store.g.u64(&format!("ming.audio.{k}")).map(|v| v as usize);
        let ear = Ear { store, n_mels: num("mel_count")?, n_state: num("embedding_length")?, heads: num("head_count")?, layers: num("block_count")?, exact: false, chunk: num("context_length")? };
        if ear.heads == 0 || ear.n_state % ear.heads != 0 || ear.chunk == 0 {
            return Err(bad("audio settings this engine is not written for"));
        }
        Ok(ear)
    }

    /// A matrix of the ear (see `exact`). QK_EAR_BITS=8 rounds the kept ones to 8 bits.
    fn mat(&self, name: &str) -> io::Result<std::sync::Arc<Mat>> {
        use std::sync::{Arc, Mutex, OnceLock};
        if self.exact {
            return Ok(Arc::new(self.store.mat(name)?.exact()));
        }
        static KEPT: OnceLock<Mutex<std::collections::HashMap<String, Arc<Mat>>>> = OnceLock::new();
        let kept = KEPT.get_or_init(Default::default);
        if let Some(m) = kept.lock().unwrap().get(name) {
            return Ok(m.clone());
        }
        let m = self.store.mat(name)?;
        let m = Arc::new(if std::env::var("QK_EAR_BITS").is_ok_and(|b| b == "8") { m.rounded(8) } else { m.single() });
        kept.lock().unwrap().insert(name.to_string(), m.clone());
        Ok(m)
    }

    /// The activation on every value: the exact one, value after value, to compare with the
    /// official program; otherwise the quick one, on all the cores.
    fn gelu(&self, v: &mut [f32]) {
        match self.exact {
            true => v.iter_mut().for_each(|a| *a = gelu(*a)),
            false => each_chunk(v, 8192, |_, part| part.iter_mut().for_each(|a| *a = gelu_quick(*a))),
        }
    }

    /// `y = W·x + bias` on vectors laid end to end (no bias if the file has none).
    fn linear(&self, name: &str, x: &[f32], bias: bool) -> io::Result<Vec<f32>> {
        let mut y = self.mat(&format!("{name}.weight"))?.mul(x);
        if bias {
            let b = self.store.vec(&format!("{name}.bias"))?;
            y.chunks_exact_mut(b.len()).for_each(|v| v.iter_mut().zip(&b).for_each(|(a, b)| *a += b));
        }
        Ok(y)
    }

    /// A convolution of width 3 over time: each output state reads three neighbouring input
    /// states (zeros beyond the ends), one output every `stride` inputs. Before the activation.
    fn conv(&self, name: &str, x: &[f32], n_in: usize, stride: usize) -> io::Result<Vec<f32>> {
        // in the file: [output][input][3]; for the product: one row per output, the three inputs end to end
        let raw = self.store.vec(&format!("{name}.weight"))?;
        let n_out = raw.len() / (3 * n_in);
        let mut m = Mat::empty("F32", 3 * n_in, raw.len() * 4)?;
        let mut row = vec![0u8; 3 * n_in * 4];
        for w in raw.chunks_exact(3 * n_in) {
            for (i, v) in w.iter().enumerate() {
                let at = (i % 3 * n_in + i / 3) * 4;
                row[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
            m.push(&row);
        }
        let t = x.len() / n_in;
        let t_out = (t + 2 - 3) / stride + 1;
        let mut windows = vec![0f32; t_out * 3 * n_in];
        for (o, win) in windows.chunks_exact_mut(3 * n_in).enumerate() {
            for k in 0..3 {
                if let Some(p) = (o * stride + k).checked_sub(1).filter(|&p| p < t) {
                    win[k * n_in..(k + 1) * n_in].copy_from_slice(&x[p * n_in..(p + 1) * n_in]);
                }
            }
        }
        let mut y = m.mul(&windows);
        let b = self.store.vec(&format!("{name}.bias"))?;
        y.chunks_exact_mut(n_out).for_each(|v| v.iter_mut().zip(&b).for_each(|(a, b)| *a += b));
        Ok(y)
    }

    /// Each state centred, brought to variance 1, then scaled and shifted by the file's values.
    fn layer_norm(&self, name: &str, x: &[f32]) -> io::Result<Vec<f32>> {
        let (w, b) = (self.store.vec(&format!("{name}.weight"))?, self.store.vec(&format!("{name}.bias"))?);
        let mut y = x.to_vec();
        for v in y.chunks_exact_mut(w.len()) {
            let mean = v.iter().map(|&a| a as f64).sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / v.len() as f64;
            let scale = 1.0 / (var + 1e-5).sqrt();
            v.iter_mut().zip(w.iter().zip(&b)).for_each(|(a, (w, b))| *a = ((*a as f64 - mean) * scale) as f32 * w + b);
        }
        Ok(y)
    }

    /// The encoder's attention: every state looks at all the others, before and after.
    fn attention(&self, name: &str, x: &[f32]) -> io::Result<Vec<f32>> {
        let (n, heads) = (self.n_state, self.heads);
        let (d, t) = (n / heads, x.len() / n);
        let q = self.linear(&format!("{name}.query"), x, true)?;
        let k = self.linear(&format!("{name}.key"), x, false)?;
        let v = self.linear(&format!("{name}.value"), x, true)?;
        let scale = (d as f32).powf(-0.5);
        let rows = par_map(t, |i| {
            let mut out = vec![0f32; n];
            let mut score = vec![0f32; t];
            for h in 0..heads {
                let qh = &q[i * n + h * d..i * n + (h + 1) * d];
                for (j, s) in score.iter_mut().enumerate() {
                    *s = qh.iter().zip(&k[j * n + h * d..j * n + (h + 1) * d]).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let top = score.iter().fold(f32::MIN, |a, &b| a.max(b));
                let mut total = 0f32;
                score.iter_mut().for_each(|s| {
                    *s = (*s - top).exp();
                    total += *s;
                });
                for (j, &s) in score.iter().enumerate() {
                    let w = s / total;
                    out[h * d..(h + 1) * d].iter_mut().zip(&v[j * n + h * d..j * n + (h + 1) * d]).for_each(|(o, v)| *o += w * v);
                }
            }
            out
        });
        self.linear(&format!("{name}.out"), &rows.concat(), true)
    }

    /// One piece of spectrum [n_mels × columns] → the encoder's states [n_state × columns / 2].
    fn encode(&self, mel: &[f32], seen: &dyn Fn(&str, &[f32])) -> io::Result<Vec<f32>> {
        let n = self.n_state;
        let mut x = self.conv("model.audio.conv1", mel, self.n_mels, 1)?;
        seen("audio-conv1", &x);
        self.gelu(&mut x);
        let mut x = self.conv("model.audio.conv2", &x, n, 2)?;
        self.gelu(&mut x);
        let t = x.len() / n;
        let place = self.store.rows("model.audio.positional_embedding", &(0..t as u64).collect::<Vec<_>>())?;
        x.iter_mut().zip(&place).for_each(|(a, b)| *a += b);
        seen("audio-entree", &x);
        for il in 0..self.layers {
            let name = format!("model.audio.blocks.{il}");
            let looked = self.attention(&format!("{name}.attn"), &self.layer_norm(&format!("{name}.attn_ln"), &x)?)?;
            x.iter_mut().zip(&looked).for_each(|(a, b)| *a += b);
            let mut wide = self.linear(&format!("{name}.mlp.0"), &self.layer_norm(&format!("{name}.mlp_ln"), &x)?, true)?;
            self.gelu(&mut wide);
            let fed = self.linear(&format!("{name}.mlp.2"), &wide, true)?;
            x.iter_mut().zip(&fed).for_each(|(a, b)| *a += b);
            seen(&format!("audio-bloc-{il}"), &x);
        }
        self.layer_norm("model.audio.ln_post", &x)
    }

    /// The whole ear: a spectrum [n_mels × columns] becomes the states to place in the text,
    /// each of length 1. `seen(name, values)` receives the intermediate results, to compare them.
    pub fn hear(&self, mel: &[f32], seen: &dyn Fn(&str, &[f32])) -> io::Result<Vec<f32>> {
        // Pieces of 30 seconds. The official program encodes them together, the last one filled
        // with zeros up to the length of the first, and then drops the states of that filling:
        // the same is done here, since the filling changes what the encoder says of the piece.
        let halve = |t: usize| (t + 2 - 3) / 2 + 1;
        let longest = mel.len().min(self.chunk * self.n_mels);
        let quiet = |_: &str, _: &[f32]| {};
        let mut states = Vec::new();
        for (i, piece) in mel.chunks(self.chunk * self.n_mels).enumerate() {
            let mut filled = piece.to_vec();
            filled.resize(longest, 0.0);
            let enc = self.encode(&filled, if i == 0 { seen } else { &quiet })?;
            if i == 0 {
                seen("audio-enc", &enc);
            }
            let (mut x, mut n) = (enc, self.n_state);
            for name in ["linear_proj_audio.0", "linear_proj_audio.2", "linear_proj_audio.4"] {
                let t_out = halve(x.len() / n);
                x = self.conv(name, &x, n, 2)?;
                self.gelu(&mut x);
                n = x.len() / t_out;
            }
            let keep = halve(halve(halve(halve(piece.len() / self.n_mels))));
            states.extend_from_slice(&self.linear("linear_proj_audio.7", &x, true)?[..keep * n]);
        }
        let n = self.store.tensor("linear_proj_audio.7.bias")?.items() as usize;
        for v in states.chunks_exact_mut(n) {
            let len = v.iter().map(|&a| a as f64 * a as f64).sum::<f64>().sqrt().max(1e-12);
            v.iter_mut().for_each(|a| *a = (*a as f64 / len) as f32);
        }
        seen("audio-emb", &states);
        Ok(states)
    }
}

/// Writes a mono WAV file, 16 bits per sample.
pub fn save_wav(path: &Path, wave: &[f32], rate: usize) -> io::Result<()> {
    let bytes = 2 * wave.len() as u32;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // whole numbers
    out.extend(1u16.to_le_bytes()); // one channel
    out.extend((rate as u32).to_le_bytes());
    out.extend((2 * rate as u32).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    wave.iter().for_each(|x| out.extend(((x * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()));
    std::fs::write(path, out)
}

/// Plays a WAV file on the default sound output and waits for its end. Windows only (the
/// system's own player, `PlaySoundW`); elsewhere nothing is played and `false` is returned.
pub fn play(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "winmm")]
        unsafe extern "system" {
            fn PlaySoundW(name: *const u16, module: *mut std::ffi::c_void, flags: u32) -> i32;
        }
        const FROM_A_FILE: u32 = 0x0002_0000;
        const NO_DEFAULT_BEEP: u32 = 0x0002;
        let name: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `name` is a zero-ended UTF-16 string that lives through the call
        unsafe { PlaySoundW(name.as_ptr(), std::ptr::null_mut(), FROM_A_FILE | NO_DEFAULT_BEEP) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

/// Records the default microphone, one channel, `rate` samples per second, until `stop`
/// becomes true (two minutes at most). Windows only (the system's own recorder, `waveIn`).
#[cfg(windows)]
pub fn record(rate: usize, stop: &std::sync::atomic::AtomicBool) -> io::Result<Vec<f32>> {
    use std::ffi::c_void;
    use std::ptr::{null_mut, read_volatile};
    #[repr(C)]
    struct Format {
        tag: u16,
        channels: u16,
        rate: u32,
        bytes_per_second: u32,
        block: u16,
        bits: u16,
        extra: u16,
    }
    #[repr(C)]
    struct Header {
        data: *mut u8,
        length: u32,
        recorded: u32,
        user: usize,
        flags: u32,
        loops: u32,
        next: *mut c_void,
        reserved: usize,
    }
    #[link(name = "winmm")]
    unsafe extern "system" {
        fn waveInOpen(handle: *mut *mut c_void, device: u32, format: *const Format, callback: usize, instance: usize, flags: u32) -> u32;
        fn waveInPrepareHeader(handle: *mut c_void, header: *mut Header, size: u32) -> u32;
        fn waveInAddBuffer(handle: *mut c_void, header: *mut Header, size: u32) -> u32;
        fn waveInStart(handle: *mut c_void) -> u32;
        fn waveInReset(handle: *mut c_void) -> u32;
        fn waveInUnprepareHeader(handle: *mut c_void, header: *mut Header, size: u32) -> u32;
        fn waveInClose(handle: *mut c_void) -> u32;
    }
    const DONE: u32 = 1;
    const DEFAULT_DEVICE: u32 = u32::MAX;
    // 16-bit samples, which the system converts from whatever the microphone gives
    let format = Format { tag: 1, channels: 1, rate: rate as u32, bytes_per_second: 2 * rate as u32, block: 2, bits: 16, extra: 0 };
    let mut handle = null_mut();
    // SAFETY: `format` lives through the call, `handle` receives the device.
    let code = unsafe { waveInOpen(&mut handle, DEFAULT_DEVICE, &format, 0, 0, 0) };
    if code != 0 {
        return Err(io::Error::other(format!("no microphone could be opened (system code {code})")));
    }
    // four buffers of a quarter of a second take turns: the system fills them in order
    let size = rate / 4 * 2;
    let mut buffers: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; size]).collect();
    let mut headers: Vec<Header> =
        buffers.iter_mut().map(|b| Header { data: b.as_mut_ptr(), length: size as u32, recorded: 0, user: 0, flags: 0, loops: 0, next: null_mut(), reserved: 0 }).collect();
    let each = size_of::<Header>() as u32;
    let mut wave = Vec::new();
    // SAFETY: the headers and their buffers stay where they are until `waveInClose`; the system
    // writes `flags` and `recorded` from its own thread, so they are read as volatile.
    unsafe {
        let take = |h: *mut Header, wave: &mut Vec<f32>| {
            let bytes = std::slice::from_raw_parts((*h).data, read_volatile(&raw const (*h).recorded) as usize);
            wave.extend(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0));
        };
        for h in headers.iter_mut() {
            waveInPrepareHeader(handle, h, each);
            waveInAddBuffer(handle, h, each);
        }
        waveInStart(handle);
        let mut next = 0;
        while !stop.load(std::sync::atomic::Ordering::Relaxed) && wave.len() < 120 * rate {
            let h = headers.as_mut_ptr().add(next);
            if read_volatile(&raw const (*h).flags) & DONE == 0 {
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
            take(h, &mut wave);
            waveInAddBuffer(handle, h, each);
            next = (next + 1) % headers.len();
        }
        // stopping hands back every buffer, the one being filled with what it holds
        waveInReset(handle);
        for i in 0..headers.len() {
            let h = headers.as_mut_ptr().add((next + i) % headers.len());
            if read_volatile(&raw const (*h).flags) & DONE != 0 {
                take(h, &mut wave);
            }
            waveInUnprepareHeader(handle, h, each);
        }
        waveInClose(handle);
    }
    Ok(wave)
}

#[cfg(not(windows))]
pub fn record(_rate: usize, _stop: &std::sync::atomic::AtomicBool) -> io::Result<Vec<f32>> {
    Err(io::Error::other("the microphone is only written for Windows"))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    fn tone(hz: f64, rate: u32, samples: usize) -> Vec<f32> {
        (0..samples).map(|i| (TAU * hz * i as f64 / rate as f64).sin() as f32).collect()
    }

    /// A tone recorded at 48 kHz and brought to 16 kHz is the same tone sampled at 16 kHz; a
    /// wave already at the right rate is left as it is.
    #[test]
    fn a_wave_changes_rate_and_keeps_its_tone() {
        let wave = tone(440.0, 48000, 4800);
        assert_eq!(super::resample(&wave, 16000, 16000), wave);
        let (got, want) = (super::resample(&wave, 48000, 16000), tone(440.0, 16000, 1600));
        assert_eq!(got.len(), want.len());
        // away from both ends, where the wave is taken as silent beyond its edges
        for i in 50..1550 {
            assert!((got[i] - want[i]).abs() < 0.02, "sample {i}: {} for {}", got[i], want[i]);
        }
        let up = super::resample(&tone(440.0, 8000, 800), 8000, 16000);
        assert_eq!(up.len(), 1600);
        assert!((50..1550).all(|i| (up[i] - want[i]).abs() < 0.02));
    }

    /// The mel filters: none negative, each band higher than the one before, and the wide
    /// ones (above 1 kHz) of area 1.
    #[test]
    fn the_mel_filters_are_ordered_bands() {
        let (n, bins) = (80, super::WINDOW / 2 + 1);
        let filters = super::mel_filters(n);
        assert_eq!(filters.len(), n * bins);
        assert!(filters.iter().all(|&v| v >= 0.0));
        let hz = super::RATE as f64 / super::WINDOW as f64;
        let mut before = 0.0;
        for (m, f) in filters.chunks_exact(bins).enumerate().filter(|(_, f)| f.iter().sum::<f64>() > 0.0) {
            let area: f64 = f.iter().sum::<f64>() * hz;
            let centre = f.iter().enumerate().map(|(k, &v)| k as f64 * hz * v).sum::<f64>() * hz / area;
            assert!(centre > before, "band {m} is centred at {centre} Hz, the one before at {before}");
            assert!(m < 40 || (area - 1.0).abs() < 0.1, "band {m}: area {area}");
            before = centre;
        }
        assert!(before < 8000.0);
    }

    /// The spectrum of a pure tone of 1 kHz: one column per 10 ms, the loudest band is the one
    /// that holds 1 kHz, and nothing is more than 2 below the loudest. Too short a sound is refused.
    #[test]
    fn a_tone_lights_its_band() {
        let n = 80;
        let mel = super::log_mel(&tone(1000.0, 16000, 16000), n).unwrap();
        assert_eq!(mel.len(), 100 * n);
        let top = mel.iter().fold(f32::MIN, |a, &b| a.max(b));
        assert!(mel.iter().all(|&v| v >= top - 2.0));
        for column in mel.chunks_exact(n).skip(2).take(96) {
            let loudest = (0..n).max_by(|&a, &b| column[a].total_cmp(&column[b])).unwrap();
            assert!(loudest == 25 || loudest == 26, "loudest band: {loudest}");
        }
        // silence: every band at the floor
        assert!(super::log_mel(&[0.0; 1600], n).unwrap().iter().all(|&v| v == -1.5));
        assert!(super::log_mel(&[0.0; 200], n).is_err());
    }

    /// The encoder's activation, known values; and the quick one stays within two millionths of the exact one.
    #[test]
    fn the_quick_activation_follows_the_exact_one() {
        for (x, want) in [(0.0f32, 0.0f32), (1.0, 0.841_344_75), (-1.0, -0.158_655_25), (3.0, 2.995_950_3), (-6.0, -5.919_6e-9)] {
            assert!((super::gelu(x) - want).abs() < 1e-6, "gelu({x}) = {}", super::gelu(x));
        }
        for i in -900..=900 {
            let x = i as f32 / 100.0;
            assert!((super::gelu_quick(x) - super::gelu(x)).abs() < 2e-6, "{x}: {} for {}", super::gelu_quick(x), super::gelu(x));
        }
    }

    /// The system accepts to play a file written by `save_wav` (a tenth of a second of silence).
    #[test]
    #[cfg(windows)]
    fn a_written_sound_is_played() {
        let path = std::env::temp_dir().join("qk-test-silence.wav");
        super::save_wav(&path, &[0.0; 4410], 44100).unwrap();
        assert!(super::play(&path));
        let _ = std::fs::remove_file(path);
    }

    /// The microphone gives about as many samples as the time it was open (a third of a
    /// second, thrown away at once). Skipped on a machine without a microphone.
    #[test]
    #[cfg(windows)]
    fn the_microphone_gives_samples() {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let wave = std::thread::scope(|s| {
            let recording = s.spawn(|| super::record(16000, &stop));
            std::thread::sleep(std::time::Duration::from_millis(330));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            recording.join().unwrap()
        });
        if let Ok(wave) = wave {
            assert!((3000..12000).contains(&wave.len()), "{} samples", wave.len());
        }
    }
}
