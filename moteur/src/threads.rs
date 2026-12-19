//! Threads. They are started once and stay alive: creating twelve at every
//! operation cost more than the computation itself (measured).
//!
//! Two groups. The compute threads: `run(n, f)` has all of them compute `f(0)` … `f(n − 1)`,
//! the caller included, and returns only when everything is done. The SSD reading
//! threads: `aside(n, f, meanwhile)` hands them `f(0)` … `f(n − 1)` and runs `meanwhile`
//! here in the meantime. One job at a time per group.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Number of compute threads requested (option `--threads`); 0: one per core.
pub static WANTED: AtomicUsize = AtomicUsize::new(0);

/// Number of compute threads. By default one per core, not one per processor thread: compute
/// is limited by memory throughput, and two threads on the same core get in each other's way (measured on
/// December 18: 9.1 tokens per second with 6 threads, 8.4 with 12).
pub fn count() -> usize {
    match WANTED.load(Ordering::Relaxed) {
        0 => {
            static CORES: OnceLock<usize> = OnceLock::new();
            *CORES.get_or_init(|| (std::thread::available_parallelism().map_or(1, |t| t.get()) / threads_per_core()).max(1))
        }
        n => n,
    }
}

/// Number of threads the processor exposes per core (2 with hyper-threading), read from
/// CPUID leaf 0xB. 1 if the processor does not report it.
fn threads_per_core() -> usize {
    use std::arch::x86_64::__cpuid_count;
    if __cpuid_count(0, 0).eax < 0xB {
        return 1;
    }
    let smt = __cpuid_count(0xB, 0);
    // ECX bits 8 to 15: the level type, 1 for the threads of one core.
    if smt.ecx >> 8 & 0xFF == 1 { (smt.ebx & 0xFFFF).max(1) as usize } else { 1 }
}

type Job<'a> = dyn Fn(usize) + Sync + 'a;

struct Task {
    /// The function to call. Its lifetime is erased: whoever publishes the job waits for
    /// all calls to finish before returning, and no call starts any more once
    /// `next` ≥ `n`.
    f: *const Job<'static>,
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    failed: AtomicBool,
}

unsafe impl Send for Task {}
unsafe impl Sync for Task {}

impl Task {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            // SAFETY: `i < n`, so whoever published the job is still waiting; the function still exists.
            let f = unsafe { &*self.f };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i))).is_err() {
                self.failed.store(true, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::Release);
        }
    }

    /// Waits for all calls to finish. The waiting thread has nothing else to do.
    fn wait(&self) {
        while self.done.load(Ordering::Acquire) < self.n {
            std::hint::spin_loop();
        }
    }
}

struct Pool {
    /// Number of the last published job, and that job while it is running.
    slot: Mutex<(u64, Option<Arc<Task>>)>,
    wake: Condvar,
    /// Copy of the number, readable without a lock: threads watch it for a moment before sleeping.
    serial: AtomicU64,
    /// One job at a time.
    busy: Mutex<()>,
    workers: usize,
}

thread_local! {
    /// True in a compute thread, and in the thread that has a computation in progress.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

impl Pool {
    /// Starts `workers` threads that wait for work. `spins`: rounds of busy-waiting before
    /// going to sleep.
    fn start(workers: usize, spins: u32) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool { slot: Mutex::new((0, None)), wake: Condvar::new(), serial: AtomicU64::new(0), busy: Mutex::new(()), workers }));
        for _ in 0..workers {
            std::thread::spawn(move || {
                INSIDE.with(|c| c.set(true));
                let mut seen = 0;
                loop {
                    let mut turns = 0;
                    while pool.serial.load(Ordering::Acquire) == seen && turns < spins {
                        std::hint::spin_loop();
                        turns += 1;
                    }
                    let task = {
                        let mut slot = pool.slot.lock().unwrap();
                        while slot.0 == seen {
                            slot = pool.wake.wait(slot).unwrap();
                        }
                        seen = slot.0;
                        slot.1.clone()
                    };
                    if let Some(task) = task {
                        task.work();
                    }
                }
            });
        }
        pool
    }

    /// Gives `f(0)` … `f(n − 1)` to the threads of the group. The caller must wait for the end
    /// (`Task::wait`) before letting `f` disappear, then call `close`.
    fn publish(&self, n: usize, f: &Job, wake: usize) -> Arc<Task> {
        // SAFETY: we erase the lifetime of `f`; see `Task::f`.
        let f: *const Job<'static> = unsafe { std::mem::transmute(f) };
        let task = Arc::new(Task { f, n, next: AtomicUsize::new(0), done: AtomicUsize::new(0), failed: AtomicBool::new(false) });
        let mut slot = self.slot.lock().unwrap();
        slot.0 += 1;
        slot.1 = Some(task.clone());
        self.serial.store(slot.0, Ordering::Release);
        drop(slot);
        // Only the useful threads are woken: each wake-up costs a system call.
        if wake >= self.workers {
            self.wake.notify_all();
        } else {
            (0..wake).for_each(|_| self.wake.notify_one());
        }
        task
    }

    fn close(&self, task: &Task, what: &str) {
        self.slot.lock().unwrap().1 = None;
        assert!(!task.failed.load(Ordering::Relaxed), "a {what} thread failed");
    }
}

/// The compute threads, minus the caller. While a text is being generated
/// jobs follow one another; the threads therefore watch for the next one for about 0.1 ms before sleeping.
fn calc() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::start(count() - 1, 20_000))
}

/// The SSD reading threads: one per read lane (`weights::LANES`). They spend their time
/// waiting for the disk and go to sleep quickly, to leave the cores to compute.
fn disk() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::start(crate::weights::LANES, 500))
}

/// Has `f(0)` … `f(n − 1)` computed, each exactly once, spread over the compute threads.
pub fn run(n: usize, f: &Job) {
    let serial = |f: &Job| (0..n).for_each(f);
    if n <= 1 || count() <= 1 || INSIDE.with(|c| c.get()) {
        return serial(f);
    }
    let pool = calc();
    let Ok(_turn) = pool.busy.try_lock() else { return serial(f) };
    let task = pool.publish(n, f, n - 1);
    INSIDE.with(|c| c.set(true));
    task.work();
    INSIDE.with(|c| c.set(false));
    task.wait();
    pool.close(&task, "compute");
}

/// Hands `f(0)` … `f(n − 1)` to the reading threads and runs `meanwhile` here in the
/// meantime; `meanwhile` receives a way to ask whether reads are still in progress. Returns its
/// result once all reads are finished.
pub fn aside<T>(n: usize, f: &Job, meanwhile: impl FnOnce(&dyn Fn() -> bool) -> T) -> T {
    if n == 0 {
        return meanwhile(&|| false);
    }
    let pool = disk();
    let _turn = pool.busy.lock().unwrap();
    let task = pool.publish(n, f, n);
    let pending = || task.done.load(Ordering::Acquire) < n;
    // Even if `meanwhile` fails, we return only once the reads are finished.
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| meanwhile(&pending)));
    task.work();
    task.wait();
    pool.close(&task, "read");
    out.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}
