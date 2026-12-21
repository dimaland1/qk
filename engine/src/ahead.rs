//! Reading ahead. While a layer computes, the SSD is often idle; its reading threads then
//! fetch the experts the next layer will probably ask for (`Model::guess_next` guesses them).
//! A guess only changes what is in the cache when the layer arrives, never what is computed.
//!
//! These threads have their own file handles and their own queue, and they give way: while a
//! layer waits for its own reads (`hold`), no read ahead starts. The SSD has only so much
//! throughput, and a read that is waited for must not share it with a guess.

use crate::cache::{Cache, Miss};
use crate::weights::{BlockReader, Buf, Span};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// An expert to read ahead: its slot in the cache, and where its three matrices are.
pub struct Job {
    pub miss: Miss,
    pub spans: [Span; 3],
}

/// One matrix of an expert to read: its buffer travels with it.
struct Piece {
    key: u32,
    part: usize,
    buf: Buf,
    span: Span,
}

#[derive(Default)]
struct Shared {
    /// The matrices to read, and true while a layer waits for its own reads.
    held: Mutex<bool>,
    queue: Mutex<VecDeque<Piece>>,
    wake: Condvar,
    /// The experts whose matrices are being read: how many are still away, and whether the
    /// reads have all succeeded so far.
    partial: Mutex<HashMap<u32, (Miss, usize, bool)>>,
    /// The experts read (true) or not (false), until the cache takes them back, and the time the reads took.
    landed: Mutex<(Vec<(Miss, bool)>, f64)>,
    arrived: Condvar,
}

pub struct Ahead {
    shared: Arc<Shared>,
}

impl Ahead {
    /// Starts `workers` reading threads on `disk`.
    pub fn start(disk: BlockReader, workers: usize) -> Ahead {
        let shared = Arc::new(Shared::default());
        let disk = Arc::new(disk);
        for _ in 0..workers {
            let (shared, disk) = (shared.clone(), disk.clone());
            std::thread::spawn(move || loop {
                let mut piece = {
                    let mut queue = shared.queue.lock().unwrap();
                    loop {
                        let held = *shared.held.lock().unwrap();
                        match if held { None } else { queue.pop_front() } {
                            Some(piece) => break piece,
                            None => queue = shared.wake.wait(queue).unwrap(),
                        }
                    }
                };
                let start = Instant::now();
                let ok = piece.span.read(&disk, &mut piece.buf).is_ok();
                let secs = start.elapsed().as_secs_f64();
                // The matrix goes back into its expert; with the last one, the expert has landed.
                let whole = {
                    let mut partial = shared.partial.lock().unwrap();
                    let (miss, away, fine) = partial.get_mut(&piece.key).expect("expert being read");
                    miss.expert.take_back(piece.part, piece.buf);
                    *away -= 1;
                    *fine &= ok;
                    if *away == 0 { partial.remove(&piece.key) } else { None }
                };
                let mut landed = shared.landed.lock().unwrap();
                landed.1 += secs;
                if let Some((miss, _, fine)) = whole {
                    landed.0.push((miss, fine));
                    shared.arrived.notify_all();
                }
            });
        }
        Ahead { shared }
    }

    /// Has the three matrices of each expert read, at the same time.
    pub fn send(&self, jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        let mut pieces = Vec::with_capacity(3 * jobs.len());
        {
            let mut partial = self.shared.partial.lock().unwrap();
            for Job { mut miss, spans } in jobs {
                for (part, &span) in spans.iter().enumerate() {
                    pieces.push(Piece { key: miss.key, part, buf: miss.expert.lend(part), span });
                }
                partial.insert(miss.key, (miss, 3, true));
            }
        }
        let n = pieces.len();
        self.shared.queue.lock().unwrap().extend(pieces);
        (0..n).for_each(|_| self.shared.wake.notify_one());
    }

    /// From now until `release`, no read ahead starts: a layer is waiting for its own reads.
    pub fn hold(&self) {
        *self.shared.held.lock().unwrap() = true;
    }

    pub fn release(&self) {
        // under the queue's lock, so that no thread misses the wake-up between its check and its wait
        let _queue = self.shared.queue.lock().unwrap();
        *self.shared.held.lock().unwrap() = false;
        self.shared.wake.notify_all();
    }

    /// Gives back to the cache the experts read since the last call, without waiting.
    pub fn absorb(&self, cache: &mut Cache) {
        let mut landed = self.shared.landed.lock().unwrap();
        cache.stats.disk_s += std::mem::take(&mut landed.1);
        for (miss, ok) in landed.0.drain(..) {
            cache.land(miss, ok);
        }
    }

    /// Waits until none of `keys` is still being read.
    pub fn wait_for(&self, cache: &mut Cache, keys: &[u32]) {
        while keys.iter().any(|&k| cache.flying(k)) {
            let mut landed = self.shared.landed.lock().unwrap();
            while landed.0.is_empty() {
                landed = self.shared.arrived.wait(landed).unwrap();
            }
            cache.stats.disk_s += std::mem::take(&mut landed.1);
            for (miss, ok) in landed.0.drain(..) {
                cache.land(miss, ok);
            }
        }
    }
}
