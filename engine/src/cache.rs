//! The expert cache: a fixed size, decided at the start. When it is full, the expert that
//! has gone unused the longest gives up its slot (the "least recently used" rule
//! simulated in phase 0).
//!
//! An expert can also be read ahead, on a guess (`ahead.rs`): its slot is reserved, the read
//! goes on elsewhere, and the expert lands later. If its layer does not ask for it after all,
//! it becomes the first to give up its slot.

use crate::weights::Expert;
use std::collections::HashMap;
use std::io;
use std::ops::Range;

/// What the cache has seen go by, to know where the time goes.
#[derive(Default, Clone, Copy)]
pub struct Stats {
    /// Experts requested and already present or on their way; experts that had to be read from the SSD on the spot.
    pub hits: u64,
    pub misses: u64,
    /// Duration of SSD reads, summed (they overlap).
    pub disk_s: f64,
    /// Time the computation had to wait for a read.
    pub wait_s: f64,
    /// Experts read ahead on a guess, and those of them their layer then asked for.
    pub ahead: u64,
    pub ahead_used: u64,
    /// Experts read ahead that had not landed when their layer came, and the time waited for them.
    pub ahead_late: u64,
    pub ahead_wait_s: f64,
}

impl std::ops::Sub for Stats {
    type Output = Stats;
    fn sub(self, b: Stats) -> Stats {
        Stats { hits: self.hits - b.hits, misses: self.misses - b.misses, disk_s: self.disk_s - b.disk_s, wait_s: self.wait_s - b.wait_s, ahead: self.ahead - b.ahead, ahead_used: self.ahead_used - b.ahead_used, ahead_late: self.ahead_late - b.ahead_late, ahead_wait_s: self.ahead_wait_s - b.ahead_wait_s }
    }
}

impl std::ops::Add for Stats {
    type Output = Stats;
    fn add(self, b: Stats) -> Stats {
        Stats { hits: self.hits + b.hits, misses: self.misses + b.misses, disk_s: self.disk_s + b.disk_s, wait_s: self.wait_s + b.wait_s, ahead: self.ahead + b.ahead, ahead_used: self.ahead_used + b.ahead_used, ahead_late: self.ahead_late + b.ahead_late, ahead_wait_s: self.ahead_wait_s + b.ahead_wait_s }
    }
}

/// With `QK_CACHE_TRACE=<file>`: what the cache saw while a prompt was read, then while its
/// answer was written, added to that file. One line after the read, one every 25 tokens
/// written, one at the end; each gives what it counts (`read` or `written`), the tokens so
/// far, then the experts found in the cache and the experts read from the SSD since the start
/// of that read or of that writing. Without the variable, nothing is done.
pub struct Trace {
    file: Option<std::fs::File>,
    since: Stats,
    lines: usize,
}

impl Trace {
    /// At the start of an answer, before its prompt is read.
    pub fn start(now: impl Fn() -> Stats) -> Trace {
        let file = std::env::var_os("QK_CACHE_TRACE").and_then(|path| std::fs::OpenOptions::new().create(true).append(true).open(path).ok());
        let since = if file.is_some() { now() } else { Stats::default() };
        Trace { file, since, lines: 0 }
    }

    fn line(&mut self, what: &str, tokens: usize, now: Stats) {
        let seen = now - self.since;
        if let Some(file) = &mut self.file {
            use std::io::Write;
            let _ = writeln!(file, "{what}\t{tokens}\t{}\t{}", seen.hits, seen.misses);
        }
    }

    /// Once the prompt is read: `tokens` had to be read. The writing is counted from here.
    pub fn read(&mut self, tokens: usize, now: impl Fn() -> Stats) {
        if self.file.is_some() {
            let now = now();
            self.line("read", tokens, now);
            self.since = now;
        }
    }

    /// After each pass of the writing: `tokens` written so far. `end`: the answer is over.
    pub fn written(&mut self, tokens: usize, end: bool, now: impl Fn() -> Stats) {
        if self.file.is_some() && (end || tokens / 25 > self.lines) {
            self.lines = tokens / 25;
            self.line("written", tokens, now());
        }
    }
}

struct Slot {
    key: Option<u32>,
    /// Last call in which the expert was used.
    used: u64,
    /// Absent for the duration of a read: the buffer is then in the reader's hands.
    expert: Option<Expert>,
}

/// A slot reserved for an expert to be read: `expert` is the buffer to fill.
pub struct Miss {
    pub key: u32,
    slot: usize,
    pub expert: Expert,
}

pub struct Cache {
    /// Number of slots, and size in the file of an expert matrix.
    cap: usize,
    bytes: [usize; 3],
    slots: Vec<Slot>,
    index: HashMap<u32, usize>,
    /// Experts being read ahead: not yet in `index`, their slot is on loan.
    flying: HashMap<u32, usize>,
    /// Experts read ahead, landed or not, whose layer has not come yet.
    guessed: HashMap<u32, usize>,
    clock: u64,
    pub stats: Stats,
}

impl Cache {
    pub fn new(cap: usize, bytes: [usize; 3]) -> Cache {
        Cache { cap, bytes, slots: Vec::new(), index: HashMap::new(), flying: HashMap::new(), guessed: HashMap::new(), clock: 0, stats: Stats::default() }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// A slot for a new expert: a free one, or the one of the least recently used expert —
    /// never an expert of the current call, nor a slot on loan.
    fn place(&mut self) -> Option<usize> {
        if self.slots.len() < self.cap {
            self.slots.push(Slot { key: None, used: 0, expert: Some(Expert::new(self.bytes)) });
            return Some(self.slots.len() - 1);
        }
        let now = self.clock;
        let s = (0..self.slots.len()).filter(|&s| self.slots[s].used < now && self.slots[s].expert.is_some()).min_by_key(|&s| self.slots[s].used)?;
        if let Some(old) = self.slots[s].key.take() {
            self.index.remove(&old);
            self.guessed.remove(&old);
        }
        Some(s)
    }

    /// Announces the experts the computation needs right now (sorted, no duplicates), all in
    /// the key range `layer`. Those already present are marked as used; those being read ahead
    /// are returned second, to be waited for; for each of the others, returns a slot to fill.
    pub fn claim(&mut self, keys: &[u32], layer: Range<u32>) -> io::Result<(Vec<Miss>, Vec<u32>)> {
        self.clock += 1;
        let now = self.clock;
        // The guesses made for this layer are settled: a wrong one is the first to give up its slot.
        let settled: Vec<(u32, usize)> = self.guessed.iter().filter(|(k, _)| layer.contains(k)).map(|(&k, &s)| (k, s)).collect();
        for (k, s) in settled {
            self.guessed.remove(&k);
            if keys.binary_search(&k).is_ok() {
                self.stats.ahead_used += 1;
            } else {
                self.slots[s].used = 0;
            }
        }
        let mut awaited = Vec::new();
        for k in keys {
            if let Some(&s) = self.index.get(k) {
                self.slots[s].used = now;
                self.stats.hits += 1;
            } else if let Some(&s) = self.flying.get(k) {
                self.slots[s].used = now;
                self.stats.hits += 1;
                self.stats.ahead_late += 1;
                awaited.push(*k);
            }
        }
        let mut misses = Vec::new();
        for &key in keys {
            if self.index.contains_key(&key) || self.flying.contains_key(&key) {
                continue;
            }
            let slot = self.place().ok_or_else(|| io::Error::other(format!("cache too small: {} experts requested at once for {} slots", keys.len(), self.cap)))?;
            self.slots[slot].used = now;
            let expert = self.slots[slot].expert.take().expect("slot already lent");
            misses.push(Miss { key, slot, expert });
            self.stats.misses += 1;
        }
        Ok((misses, awaited))
    }

    /// Reserves slots for experts to read ahead (absent and not being read), as long as slots
    /// can be found without touching the experts of the current call.
    pub fn reserve(&mut self, keys: &[u32]) -> Vec<Miss> {
        let mut out = Vec::new();
        for &key in keys {
            if self.index.contains_key(&key) || self.flying.contains_key(&key) {
                continue;
            }
            let Some(slot) = self.place() else { break };
            self.slots[slot].used = self.clock;
            let expert = self.slots[slot].expert.take().expect("slot already lent");
            self.flying.insert(key, slot);
            self.guessed.insert(key, slot);
            self.stats.ahead += 1;
            out.push(Miss { key, slot, expert });
        }
        out
    }

    /// Stores an expert that was read. `ok` false: the read failed, the slot becomes free again.
    pub fn store(&mut self, miss: Miss, ok: bool) {
        self.slots[miss.slot].expert = Some(miss.expert);
        if ok {
            self.slots[miss.slot].key = Some(miss.key);
            self.index.insert(miss.key, miss.slot);
        } else {
            self.slots[miss.slot].used = 0;
        }
    }

    /// Stores an expert that was read ahead (`reserve`).
    pub fn land(&mut self, miss: Miss, ok: bool) {
        self.flying.remove(&miss.key);
        if !ok {
            self.guessed.remove(&miss.key);
        }
        self.store(miss, ok);
    }

    /// True while `key` is being read ahead.
    pub fn flying(&self, key: u32) -> bool {
        self.flying.contains_key(&key)
    }

    pub fn get(&self, key: u32) -> Option<&Expert> {
        self.index.get(&key).and_then(|&s| self.slots[s].expert.as_ref())
    }
}
