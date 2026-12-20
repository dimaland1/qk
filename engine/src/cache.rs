//! The expert cache: a fixed size, decided at the start. When it is full, the expert that
//! has gone unused the longest gives up its slot (the "least recently used" rule
//! simulated in phase 0).

use crate::weights::Expert;
use std::collections::HashMap;
use std::io;

/// What the cache has seen go by, to know where the time goes.
#[derive(Default, Clone, Copy)]
pub struct Stats {
    /// Experts requested and already present; experts that had to be read from the SSD.
    pub hits: u64,
    pub misses: u64,
    /// Duration of SSD reads, summed (they overlap).
    pub disk_s: f64,
    /// Time the computation had to wait for a read.
    pub wait_s: f64,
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
    bytes: usize,
    slots: Vec<Slot>,
    index: HashMap<u32, usize>,
    clock: u64,
    pub stats: Stats,
}

impl Cache {
    pub fn new(cap: usize, bytes: usize) -> Cache {
        Cache { cap, bytes, slots: Vec::new(), index: HashMap::new(), clock: 0, stats: Stats::default() }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Announces the experts the computation needs right now (no duplicates). Those already present
    /// are marked as used; for each of the others, returns a slot to fill, taken if
    /// necessary from the least recently used expert — never from an expert in this announcement.
    pub fn claim(&mut self, keys: &[u32]) -> io::Result<Vec<Miss>> {
        self.clock += 1;
        let now = self.clock;
        for k in keys {
            if let Some(&s) = self.index.get(k) {
                self.slots[s].used = now;
                self.stats.hits += 1;
            }
        }
        let mut misses = Vec::new();
        for &key in keys {
            if self.index.contains_key(&key) {
                continue;
            }
            let slot = if self.slots.len() < self.cap {
                self.slots.push(Slot { key: None, used: 0, expert: Some(Expert::new(self.bytes)) });
                self.slots.len() - 1
            } else {
                let oldest = (0..self.slots.len()).filter(|&s| self.slots[s].used < now).min_by_key(|&s| self.slots[s].used);
                let s = oldest.ok_or_else(|| io::Error::other(format!("cache too small: {} experts requested at once for {} slots", keys.len(), self.cap)))?;
                if let Some(old) = self.slots[s].key.take() {
                    self.index.remove(&old);
                }
                s
            };
            self.slots[slot].used = now;
            let expert = self.slots[slot].expert.take().expect("slot already lent");
            misses.push(Miss { key, slot, expert });
            self.stats.misses += 1;
        }
        Ok(misses)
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

    pub fn get(&self, key: u32) -> Option<&Expert> {
        self.index.get(&key).and_then(|&s| self.slots[s].expert.as_ref())
    }
}
