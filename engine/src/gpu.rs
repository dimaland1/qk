//! The graphics card: the same products as the processor kernels, on an NVIDIA card.
//!
//! Nothing is linked: at the first use the program looks for the driver the card's owner has
//! already installed (`libcuda.so.1`, `nvcuda.dll`). Found, and a card answers: the dense
//! matrices and the experts go to the card's memory and their products are computed there.
//! Not found (no NVIDIA card, another brand, no driver): everything stays on the processor, as
//! before. `--device cpu` and `--device gpu` force one or the other.
//!
//! The functions run on the card are in `gpu.cu`, carried here as text (`gpu.ptx`) that the
//! driver compiles for the card it finds. They return the same bits as the processor kernels:
//! the answers do not depend on where the products were computed.

use crate::calc::{Mat, PackedMat, Q80, Q8K};
use crate::kernels::{Packed, PACK};
use crate::weights::WeightStore;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::io;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What `--device` asked for: 0 the card if there is one, 1 the processor, 2 the card or nothing.
pub static WANT: AtomicU8 = AtomicU8::new(0);

/// The functions of `gpu.cu`, compiled to PTX (see the command at the top of that file).
const PTX: &str = include_str!("gpu.ptx");

/// An address in the card's memory.
type Ptr = u64;
type Code = c_int;
type Handle = *mut c_void;

/// Threads per block of a launch: one thread computes one row.
const BLOCK: usize = 256;

/// The functions of the NVIDIA driver the engine calls (`cuda.h`, the "driver API").
struct Api {
    init: unsafe extern "system" fn(c_uint) -> Code,
    device_get: unsafe extern "system" fn(*mut c_int, c_int) -> Code,
    device_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Code,
    ctx_create: unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> Code,
    ctx_set: unsafe extern "system" fn(Handle) -> Code,
    module_load: unsafe extern "system" fn(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> Code,
    function: unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> Code,
    alloc: unsafe extern "system" fn(*mut Ptr, usize) -> Code,
    free: unsafe extern "system" fn(Ptr) -> Code,
    to_card: unsafe extern "system" fn(Ptr, *const c_void, usize) -> Code,
    from_card: unsafe extern "system" fn(*mut c_void, Ptr, usize) -> Code,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "system" fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> Code,
    mem_info: unsafe extern "system" fn(*mut usize, *mut usize) -> Code,
}

#[cfg(unix)]
mod lib {
    use std::ffi::{c_char, c_int, c_void, CString};
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: [&str; 2] = ["libcuda.so.1", "libcuda.so"];
    pub fn open(name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap();
        // 2: RTLD_NOW
        unsafe { dlopen(name.as_ptr(), 2) }
    }
    pub fn find(lib: *mut c_void, name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap();
        unsafe { dlsym(lib, name.as_ptr()) }
    }
}

#[cfg(windows)]
mod lib {
    use std::ffi::{c_char, c_void, CString};
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: [&str; 1] = ["nvcuda.dll"];
    pub fn open(name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap();
        unsafe { LoadLibraryA(name.as_ptr()) }
    }
    pub fn find(lib: *mut c_void, name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap();
        unsafe { GetProcAddress(lib, name.as_ptr()) }
    }
}

fn err(what: &str) -> io::Error {
    io::Error::other(format!("graphics card: {what}"))
}

fn ok(code: Code, what: &str) -> io::Result<()> {
    if code == 0 { Ok(()) } else { Err(err(&format!("{what} failed (driver code {code})"))) }
}

impl Api {
    /// The driver's functions, or the name of what is missing.
    fn load() -> Result<Api, String> {
        let lib = lib::NAMES.iter().map(|n| lib::open(n)).find(|l| !l.is_null()).ok_or("no NVIDIA driver on this machine")?;
        // A function of the driver by its name. Each type below is the one `cuda.h` declares.
        macro_rules! get {
            ($name:literal) => {{
                let p = lib::find(lib, $name);
                if p.is_null() {
                    return Err(format!("the NVIDIA driver has no {}", $name));
                }
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        Ok(Api {
            init: get!("cuInit"),
            device_get: get!("cuDeviceGet"),
            device_name: get!("cuDeviceGetName"),
            ctx_create: get!("cuCtxCreate_v2"),
            ctx_set: get!("cuCtxSetCurrent"),
            module_load: get!("cuModuleLoadDataEx"),
            function: get!("cuModuleGetFunction"),
            alloc: get!("cuMemAlloc_v2"),
            free: get!("cuMemFree_v2"),
            to_card: get!("cuMemcpyHtoD_v2"),
            from_card: get!("cuMemcpyDtoH_v2"),
            launch: get!("cuLaunchKernel"),
            mem_info: get!("cuMemGetInfo_v2"),
        })
    }
}

/// The names of the functions of `gpu.cu`, in the order of `Card::f`.
const FUNCTIONS: [&str; 18] = ["q8", "q8_1", "q8_8", "ex_q4k", "ex_q5k", "ex_q6k", "ex_iq4xs", "exp_test", "mix_a", "mix_b", "mix_c", "lin_a", "lin_b", "q8k", "q80", "sh_mid", "ex_mid", "ex_sum"];
const Q8K_F: usize = 13;
const Q80_F: usize = 14;
const SH_MID: usize = 15;
const EX_MID: usize = 16;
const EX_SUM: usize = 17;
const LIN_A: usize = 11;
const LIN_B: usize = 12;
const EXP_TEST: usize = 7;
const MIX_A: usize = 8;
const MIX_B: usize = 9;
const MIX_C: usize = 10;

/// An argument of a function of the card: an address, an integer or a float.
#[derive(Clone, Copy)]
enum A {
    P(Ptr),
    I(usize),
    F(f32),
}
use A::{F, I, P};

/// Size of the card memory where a whole computation keeps its intermediate values.
const PAD: usize = 16 << 20;

/// Memory of the card reused from one product to the next: what goes in, what comes out.
struct Work {
    inp: Ptr,
    inp_len: usize,
    out: Ptr,
    out_len: usize,
    stage: Vec<u8>,
    /// Intermediate values of the computations that stay on the card (`PAD` bytes, made at the first use).
    pad: Ptr,
    /// Not 0: the first part of an experts half (`experts_begin`) is in `pad`, under this number.
    begun: u64,
}

/// One of the three matrices of a layer's experts, whole on the card: `[inputs × outputs × experts]`.
#[derive(Clone, Copy)]
struct Part {
    at: Ptr,
    kind: Packed,
    cols: usize,
    rows: usize,
    /// Bytes of one expert.
    per: usize,
}

/// The memory of a linear-attention layer on the card.
#[derive(Clone, Copy)]
struct Slot {
    /// [head][row][column]
    mem: Ptr,
    /// The convolution's inputs for the 3 previous tokens, a ring whose oldest row is `pos`.
    hist: Ptr,
    /// Which state of which conversation this is (0: none).
    tag: u64,
    pos: usize,
    /// How many of the 3 rows are tokens of the text (the others are zeros).
    rows: usize,
    d: usize,
    heads: usize,
    n_conv: usize,
}

/// The memories of the linear-attention layers that live on the card.
#[derive(Default)]
struct Linear {
    /// Per layer.
    slots: Vec<Option<Slot>>,
    /// Memories brought back because another conversation needed their place: tag,
    /// convolution inputs, memory, head size.
    parked: Vec<(u64, Vec<f32>, Vec<f32>, usize)>,
    next: u64,
}

pub struct Card {
    api: Api,
    /// The driver's context and functions, kept as numbers: they are only ever passed back to it.
    ctx: usize,
    f: [usize; FUNCTIONS.len()],
    pub name: String,
    /// The model's small vectors already copied to the card, by name.
    vectors: Mutex<std::collections::HashMap<String, Ptr>>,
    linear: Mutex<Linear>,
    work: Mutex<Work>,
    /// Per layer, its three expert matrices, if the experts are on the card.
    experts: OnceLock<Vec<[Part; 3]>>,
}

static CARD: OnceLock<Option<Card>> = OnceLock::new();

/// The card, if the program computes on one. Decided once, at the first call.
pub fn card() -> Option<&'static Card> {
    CARD.get_or_init(|| {
        let want = WANT.load(Ordering::Relaxed);
        if want == 1 {
            return None;
        }
        match Card::open() {
            Ok(c) => {
                eprintln!("computing on the graphics card: {} ({:.1} GB free)", c.name, c.free_bytes() as f64 / 1e9);
                Some(c)
            }
            Err(why) => {
                // No driver at all is the ordinary case of a machine without an NVIDIA card: nothing to say.
                if want == 2 || !why.starts_with("no NVIDIA driver") {
                    eprintln!("graphics card not used ({why}): computing on the processor");
                }
                None
            }
        }
    })
    .as_ref()
}

impl Card {
    fn open() -> Result<Card, String> {
        let api = Api::load()?;
        let step = |code: Code, what: &str| if code == 0 { Ok(()) } else { Err(format!("{what} failed, driver code {code}")) };
        unsafe {
            step((api.init)(0), "cuInit")?;
            let mut device = 0;
            step((api.device_get)(&mut device, 0), "cuDeviceGet")?;
            let mut name = [0 as c_char; 128];
            step((api.device_name)(name.as_mut_ptr(), 127, device), "cuDeviceGetName")?;
            let name = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut ctx: Handle = std::ptr::null_mut();
            // 1: CU_CTX_SCHED_SPIN — the thread that waits for a result does not sleep: the
            // products are short and there are hundreds per token.
            step((api.ctx_create)(&mut ctx, 1, device), "cuCtxCreate")?;
            // The functions, compiled by the driver; its messages are kept in case it refuses.
            let image = CString::new(PTX).map_err(|_| "gpu.ptx holds a zero byte".to_string())?;
            let mut log = vec![0u8; 8192];
            // 5: CU_JIT_ERROR_LOG_BUFFER, 6: CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            let mut options = [5 as c_int, 6];
            let mut values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
            let mut module: Handle = std::ptr::null_mut();
            let code = (api.module_load)(&mut module, image.as_ptr() as *const c_void, 2, options.as_mut_ptr(), values.as_mut_ptr());
            if code != 0 {
                let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
                return Err(format!("the driver refused the functions (code {code}): {}", String::from_utf8_lossy(&log[..end]).trim()));
            }
            let mut f = [0usize; FUNCTIONS.len()];
            for (slot, name) in f.iter_mut().zip(FUNCTIONS) {
                let mut h: Handle = std::ptr::null_mut();
                let c_name = CString::new(name).unwrap();
                step((api.function)(&mut h, module, c_name.as_ptr()), name)?;
                *slot = h as usize;
            }
            let work = Mutex::new(Work { inp: 0, inp_len: 0, out: 0, out_len: 0, stage: Vec::new(), pad: 0, begun: 0 });
            Ok(Card { api, ctx: ctx as usize, f, name, vectors: Mutex::new(Default::default()), linear: Mutex::new(Linear::default()), work, experts: OnceLock::new() })
        }
    }

    /// Makes the card's context the one of the calling thread: the driver wants it before any call.
    fn enter(&self) -> io::Result<()> {
        ok(unsafe { (self.api.ctx_set)(self.ctx as Handle) }, "cuCtxSetCurrent")
    }

    /// Free memory on the card, in bytes.
    pub fn free_bytes(&self) -> usize {
        let _held = self.work.lock().unwrap();
        let (mut free, mut total) = (0usize, 0usize);
        if self.enter().is_err() || unsafe { (self.api.mem_info)(&mut free, &mut total) } != 0 {
            return 0;
        }
        free
    }

    fn alloc(&self, bytes: usize) -> io::Result<Ptr> {
        let mut p: Ptr = 0;
        ok(unsafe { (self.api.alloc)(&mut p, bytes.max(4)) }, "allocating memory on the card")?;
        Ok(p)
    }

    fn send(&self, to: Ptr, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        ok(unsafe { (self.api.to_card)(to, bytes.as_ptr() as *const c_void, bytes.len()) }, "copying to the card")
    }

    /// Bytes copied to a new place on the card, which keeps them until the program ends.
    pub fn keep(&self, bytes: &[u8]) -> io::Result<Ptr> {
        let _held = self.work.lock().unwrap();
        self.enter()?;
        let at = self.alloc(bytes.len())?;
        self.send(at, bytes)?;
        Ok(at)
    }

    /// Makes room for `inp` bytes going in and `out` bytes coming out.
    fn room(&self, w: &mut Work, inp: usize, out: usize) -> io::Result<()> {
        let grow = |have: &mut Ptr, len: &mut usize, need: usize| -> io::Result<()> {
            if need > *len {
                if *have != 0 {
                    ok(unsafe { (self.api.free)(*have) }, "freeing memory on the card")?;
                    (*have, *len) = (0, 0);
                }
                let size = need.next_power_of_two().max(1 << 20);
                *have = self.alloc(size)?;
                *len = size;
            }
            Ok(())
        };
        grow(&mut w.inp, &mut w.inp_len, inp)?;
        grow(&mut w.out, &mut w.out_len, out)
    }

    /// Starts function `f` on a grid of `x × y` blocks of `threads` threads, each block with a
    /// double of shared memory per thread and per `shares`; the card computes while the program
    /// goes on.
    fn launch(&self, f: usize, x: usize, y: usize, threads: usize, shares: usize, params: &mut [*mut c_void]) -> io::Result<()> {
        let (stream, extra) = (std::ptr::null_mut(), std::ptr::null_mut());
        let shared = (threads * shares * 8) as c_uint;
        ok(unsafe { (self.api.launch)(self.f[f] as Handle, x as c_uint, y as c_uint, 1, threads as c_uint, 1, 1, shared, stream, params.as_mut_ptr(), extra) }, FUNCTIONS[f])
    }

    /// `launch` with the arguments given by value. `shared`: bytes of shared memory per block.
    fn run(&self, f: usize, grid: (usize, usize), threads: usize, shared: usize, args: &[A]) -> io::Result<()> {
        let mut values = [0u64; 16];
        for (v, a) in values.iter_mut().zip(args) {
            *v = match *a {
                P(p) => p,
                I(i) => i as u32 as u64,
                F(x) => x.to_bits() as u64,
            };
        }
        // each argument is read from the low bytes of its slot
        let mut params = [std::ptr::null_mut::<c_void>(); 16];
        for (p, v) in params.iter_mut().zip(values.iter_mut()) {
            *p = v as *mut u64 as *mut c_void;
        }
        let (stream, extra) = (std::ptr::null_mut(), std::ptr::null_mut());
        ok(unsafe { (self.api.launch)(self.f[f] as Handle, grid.0 as c_uint, grid.1 as c_uint, 1, threads as c_uint, 1, 1, shared as c_uint, stream, params.as_mut_ptr(), extra) }, FUNCTIONS[f])
    }

    /// Starts the product of matrix `m` by one rounded vector already on the card (`x` its
    /// integers, `xd` its scales); the outputs go to `out`.
    fn product(&self, m: &Dense, x: Ptr, xd: Ptr, out: Ptr) -> io::Result<()> {
        let nb = m.cols / 32;
        if m.wide {
            self.run(0, (m.rows, 1), nb, nb * 8, &[P(m.w), P(m.d), P(x), P(xd), P(out), I(m.rows), I(nb), I(1)])
        } else {
            self.run(1, (m.rows.div_ceil(ROW_BLOCK), 1), ROW_BLOCK, 0, &[P(m.w), P(m.d), P(x), P(xd), P(out), I(m.rows), I(nb)])
        }
    }

    /// The place on the card of a vector of the model, copied there the first time.
    fn vector(&self, name: &str, values: &[f32]) -> io::Result<Ptr> {
        if let Some(&at) = self.vectors.lock().unwrap().get(name) {
            return Ok(at);
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = self.keep(&bytes)?;
        self.vectors.lock().unwrap().insert(name.to_string(), at);
        Ok(at)
    }

    /// With `QK_CARD_STEPS=1`: waits for the card and adds the time since `clock` to the
    /// profile under `what`, so that each step of a whole computation can be read apart.
    fn step(&self, clock: &mut Instant, what: &str, at: Ptr) {
        static ON: OnceLock<bool> = OnceLock::new();
        if *ON.get_or_init(|| std::env::var("QK_CARD_STEPS").is_ok_and(|v| v == "1")) {
            let _ = self.fetch_at(at, 1);
            crate::calc::lap(what, clock);
        }
    }

    /// The memory for intermediate values. Whoever asks for it writes over what was there.
    fn pad(&self, w: &mut Work) -> io::Result<Ptr> {
        w.begun = 0;
        if w.pad == 0 {
            w.pad = self.alloc(PAD)?;
        }
        Ok(w.pad)
    }

    /// Waits for the launches and brings back `n` floats from `at`.
    fn fetch_at(&self, at: Ptr, n: usize) -> io::Result<Vec<f32>> {
        let mut out = vec![0f32; n];
        ok(unsafe { (self.api.from_card)(out.as_mut_ptr() as *mut c_void, at, n * 4) }, "copying from the card")?;
        Ok(out)
    }

    /// Waits for the launches and brings back `n` floats from the output area.
    fn fetch(&self, w: &Work, n: usize) -> io::Result<Vec<f32>> {
        let mut out = vec![0f32; n];
        ok(unsafe { (self.api.from_card)(out.as_mut_ptr() as *mut c_void, w.out, n * 4) }, "copying from the card")?;
        Ok(out)
    }

    /// Several groups of expert products in one round trip. Each group: a format, the rows of its
    /// matrices, and its jobs (where a matrix starts on the card, which vector of `xs` it
    /// meets). All matrices take vectors of `cols` values. Returns, per group, the outputs of
    /// its jobs end to end.
    fn experts(&self, groups: &[(Packed, usize, Vec<(Ptr, usize)>)], xs: &[&Q8K], cols: usize) -> io::Result<Vec<Vec<f32>>> {
        let nb = cols / 256;
        let jobs: usize = groups.iter().map(|g| g.2.len()).sum();
        let floats: usize = groups.iter().map(|g| g.2.len() * g.1).sum();
        let mut guard = self.work.lock().unwrap();
        let w = &mut *guard;
        self.enter()?;
        // what goes in: the jobs, then the vectors (integers, sums, scales)
        let mut stage = std::mem::take(&mut w.stage);
        stage.clear();
        for (at, x) in groups.iter().flat_map(|g| &g.2) {
            stage.extend(at.to_le_bytes());
            stage.extend((*x as u32).to_le_bytes());
            stage.extend(0u32.to_le_bytes());
        }
        let xq_at = stage.len();
        for x in xs {
            let (_, q, _) = x.parts();
            stage.extend(q.iter().map(|&v| v as u8));
        }
        let xs_at = stage.len();
        for x in xs {
            let (_, _, sums) = x.parts();
            sums.iter().for_each(|s| stage.extend(s.to_le_bytes()));
        }
        let xd_at = stage.len();
        for x in xs {
            let (d, _, _) = x.parts();
            d.iter().for_each(|v| stage.extend(v.to_le_bytes()));
        }
        self.room(w, stage.len(), floats * 4)?;
        self.send(w.inp, &stage)?;
        w.stage = stage;
        let (mut job_at, mut out_at) = (0usize, 0usize);
        for (kind, rows, list) in groups {
            if list.is_empty() {
                continue;
            }
            let f = match kind {
                Packed::Q4K => 3,
                Packed::Q5K => 4,
                Packed::Q6K => 5,
                Packed::Iq4Xs => 6,
                _ => return Err(err("this expert format is not written for the card")),
            };
            let (mut p_jobs, mut p_xq, mut p_xs, mut p_xd, mut p_out) = (w.inp + job_at as u64 * 16, w.inp + xq_at as u64, w.inp + xs_at as u64, w.inp + xd_at as u64, w.out + out_at as u64 * 4);
            let (mut rows_c, mut nb_c) = (*rows as c_int, nb as c_int);
            let mut params = [
                &mut p_jobs as *mut Ptr as *mut c_void,
                &mut p_xq as *mut Ptr as *mut c_void,
                &mut p_xs as *mut Ptr as *mut c_void,
                &mut p_xd as *mut Ptr as *mut c_void,
                &mut p_out as *mut Ptr as *mut c_void,
                &mut rows_c as *mut c_int as *mut c_void,
                &mut nb_c as *mut c_int as *mut c_void,
            ];
            // `per` rows per block of threads, a thread per (row, block of 256 weights)
            let per = (BLOCK / nb).max(1);
            self.launch(f, rows.div_ceil(per), list.len(), per * nb, 1, &mut params)?;
            job_at += list.len();
            out_at += list.len() * rows;
        }
        debug_assert_eq!(job_at, jobs);
        let all = self.fetch(w, floats)?;
        let mut at = 0;
        Ok(groups
            .iter()
            .map(|g| {
                let n = g.2.len() * g.1;
                at += n;
                all[at - n..at].to_vec()
            })
            .collect())
    }
}

impl Card {
    /// `qk card exp`: the card's exponential against the processor's, on every float there is.
    fn check_exp(&self) -> io::Result<()> {
        const CHUNK: usize = 1 << 24;
        let start = Instant::now();
        let bad = self.keep(&[0u8; 128])?;
        let mut guard = self.work.lock().unwrap();
        let w = &mut *guard;
        self.enter()?;
        self.room(w, CHUNK * 4, 4)?;
        for chunk in 0..256usize {
            let first = (chunk * CHUNK) as u32;
            let want = crate::calc::par(256, |i| {
                let from = first + (i * (CHUNK / 256)) as u32;
                (0..(CHUNK / 256) as u32).map(|j| f32::from_bits(f32::from_bits(from + j).exp().to_bits())).collect()
            });
            self.send(w.inp, unsafe { std::slice::from_raw_parts(want.as_ptr() as *const u8, CHUNK * 4) })?;
            self.run(EXP_TEST, (CHUNK / 256, 1), 256, 0, &[P(w.inp), P(bad), I(first as usize)])?;
        }
        let counts = self.fetch_at(bad, 32)?;
        let counts: Vec<u32> = counts.iter().map(|v| v.to_bits()).collect();
        println!("the card's exponential against the processor's, on the 4 294 967 296 floats ({:.0} s):", start.elapsed().as_secs_f64());
        for (fl, n) in counts.iter().enumerate() {
            println!("  merging {fl:2}: {n} different{}", if fl == exp_kind() { "   <- the one in use" } else { "" });
        }
        if counts[exp_kind()] != 0 {
            return Err(err("the card's exponential is not the processor's"));
        }
        Ok(())
    }
}

/// A dense Q8_0 matrix on the card.
pub struct Dense {
    w: Ptr,
    d: Ptr,
    rows: usize,
    cols: usize,
    /// Few rows: stored row after row, a block of threads per row. Otherwise stored column
    /// group after column group, a thread per row.
    wide: bool,
}

/// Up to how many rows a matrix is stored row after row (`QK_CARD_WIDE` changes it).
fn widest() -> usize {
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| std::env::var("QK_CARD_WIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
}

/// Threads per block where a thread computes a whole row.
const ROW_BLOCK: usize = 128;

impl Dense {
    /// Copies to the card a matrix stored in packs of 16 rows (`calc::Mat`): `q` its integers,
    /// `d` its scales. None if there is no card, or no room left on it: the matrix then stays on
    /// the processor.
    pub fn new(rows: usize, cols: usize, d: &[u16], q: &[i8]) -> Option<Dense> {
        let c = card()?;
        let made = (|| -> io::Result<Dense> {
            let nb = cols / 32;
            let _held = c.work.lock().unwrap();
            c.enter()?;
            let wide = rows <= widest() && (8..=512).contains(&nb);
            let m = Dense { w: c.alloc(rows * cols)?, d: c.alloc(rows * nb * 2)?, rows, cols, wide };
            let mut scales = vec![0u8; rows * nb * 2];
            if wide {
                // row after row, a few dozen megabytes at a time
                let step = ((32 << 20) / cols).max(1);
                let mut buf = vec![0u8; step.min(rows) * cols];
                for r0 in (0..rows).step_by(step) {
                    let buf = &mut buf[..(rows - r0).min(step) * cols];
                    let parts: Vec<Mutex<&mut [u8]>> = buf.chunks_mut(cols * 64).map(Mutex::new).collect();
                    crate::threads::run(parts.len(), &|i| {
                        let mut part = parts[i].lock().unwrap();
                        for (r, line) in part.chunks_exact_mut(cols).enumerate() {
                            let row = r0 + i * 64 + r;
                            for (kg, four) in line.chunks_exact_mut(4).enumerate() {
                                let at = (row / PACK * nb * 8 + kg) * 64 + row % PACK * 4;
                                four.iter_mut().zip(&q[at..at + 4]).for_each(|(o, &v)| *o = v as u8);
                            }
                        }
                    });
                    drop(parts);
                    c.send(m.w + (r0 * cols) as u64, buf)?;
                }
                for (i, two) in scales.chunks_exact_mut(2).enumerate() {
                    let (row, k) = (i / nb, i % nb);
                    two.copy_from_slice(&d[(row / PACK * nb + k) * PACK + row % PACK].to_le_bytes());
                }
            } else {
                // one word per (group of 4 columns, row), a few dozen megabytes at a time
                let groups = cols / 4;
                let step = ((32 << 20) / (rows * 4)).max(1);
                let mut buf = vec![0u8; step.min(groups) * rows * 4];
                for g0 in (0..groups).step_by(step) {
                    let buf = &mut buf[..(groups - g0).min(step) * rows * 4];
                    let parts: Vec<Mutex<&mut [u8]>> = buf.chunks_mut(rows * 4).map(Mutex::new).collect();
                    crate::threads::run(parts.len(), &|i| {
                        let mut part = parts[i].lock().unwrap();
                        let (k, g) = ((g0 + i) / 8, (g0 + i) % 8);
                        for (row, four) in part.chunks_exact_mut(4).enumerate() {
                            let at = ((row / PACK * nb + k) * 8 + g) * 64 + row % PACK * 4;
                            four.iter_mut().zip(&q[at..at + 4]).for_each(|(o, &v)| *o = v as u8);
                        }
                    });
                    drop(parts);
                    c.send(m.w + (g0 * rows * 4) as u64, buf)?;
                }
                for (i, two) in scales.chunks_exact_mut(2).enumerate() {
                    let (k, row) = (i / rows, i % rows);
                    two.copy_from_slice(&d[(row / PACK * nb + k) * PACK + row % PACK].to_le_bytes());
                }
            }
            c.send(m.d, &scales)?;
            Ok(m)
        })();
        match made {
            Ok(m) => Some(m),
            Err(e) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| eprintln!("{e}: the matrices that do not fit stay on the processor"));
                None
            }
        }
    }

    /// The product by each of the vectors `acts` (already rounded): their outputs end to end.
    pub fn mul(&self, acts: &[Q80]) -> io::Result<Vec<f32>> {
        let c = card().ok_or_else(|| err("no card"))?;
        let (rows, cols, nb, n) = (self.rows, self.cols, self.cols / 32, acts.len());
        let mut guard = c.work.lock().unwrap();
        let w = &mut *guard;
        c.enter()?;
        let mut stage = std::mem::take(&mut w.stage);
        stage.clear();
        if self.wide {
            // the vectors end to end: their integers, then their scales
            for a in acts {
                stage.extend(a.q.iter().map(|&v| v as u8));
            }
            for a in acts {
                a.d.iter().for_each(|v| stage.extend(v.to_le_bytes()));
            }
            c.room(w, stage.len(), n * rows * 4)?;
            c.send(w.inp, &stage)?;
            w.stage = stage;
            let (mut p_w, mut p_d, mut p_x, mut p_xd, mut p_out) = (self.w, self.d, w.inp, w.inp + (cols * n) as u64, w.out);
            let (mut rows_c, mut nb_c, mut nv_c) = (rows as c_int, nb as c_int, n as c_int);
            let mut params = [
                &mut p_w as *mut Ptr as *mut c_void,
                &mut p_d as *mut Ptr as *mut c_void,
                &mut p_x as *mut Ptr as *mut c_void,
                &mut p_xd as *mut Ptr as *mut c_void,
                &mut p_out as *mut Ptr as *mut c_void,
                &mut rows_c as *mut c_int as *mut c_void,
                &mut nb_c as *mut c_int as *mut c_void,
                &mut nv_c as *mut c_int as *mut c_void,
            ];
            // a block of threads per row and per 8 vectors, a thread per block of 32 columns
            c.launch(0, rows, n.div_ceil(8), nb, n.min(8), &mut params)?;
            return c.fetch(w, n * rows);
        }
        // the vectors side by side, padded with zeros to a multiple of 8 (a single one: as it is)
        let nvp = if n == 1 { 1 } else { n.next_multiple_of(8) };
        if n == 1 {
            stage.extend(acts[0].q.iter().map(|&v| v as u8));
            acts[0].d.iter().for_each(|v| stage.extend(v.to_le_bytes()));
        } else {
            stage.resize(cols * nvp + nb * nvp * 4, 0);
            let (ints, scales) = stage.split_at_mut(cols * nvp);
            for (v, a) in acts.iter().enumerate() {
                for (g, four) in a.q.chunks_exact(4).enumerate() {
                    ints[(g * nvp + v) * 4..][..4].iter_mut().zip(four).for_each(|(o, &x)| *o = x as u8);
                }
                for (k, d) in a.d.iter().enumerate() {
                    scales[(k * nvp + v) * 4..][..4].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
        c.room(w, stage.len(), n * rows * 4)?;
        c.send(w.inp, &stage)?;
        w.stage = stage;
        let (mut p_w, mut p_d, mut p_x, mut p_xd, mut p_out) = (self.w, self.d, w.inp, w.inp + (cols * nvp) as u64, w.out);
        let (mut rows_c, mut nb_c, mut nv_c, mut nvp_c) = (rows as c_int, nb as c_int, n as c_int, nvp as c_int);
        let mut params = [
            &mut p_w as *mut Ptr as *mut c_void,
            &mut p_d as *mut Ptr as *mut c_void,
            &mut p_x as *mut Ptr as *mut c_void,
            &mut p_xd as *mut Ptr as *mut c_void,
            &mut p_out as *mut Ptr as *mut c_void,
            &mut rows_c as *mut c_int as *mut c_void,
            &mut nb_c as *mut c_int as *mut c_void,
            &mut nv_c as *mut c_int as *mut c_void,
            &mut nvp_c as *mut c_int as *mut c_void,
        ];
        if n == 1 {
            c.launch(1, rows.div_ceil(ROW_BLOCK), 1, ROW_BLOCK, 0, &mut params[..7])?;
        } else {
            c.launch(2, rows.div_ceil(ROW_BLOCK), nvp / 8, ROW_BLOCK, 0, &mut params)?;
        }
        c.fetch(w, n * rows)
    }
}

impl Drop for Dense {
    fn drop(&mut self) {
        if let Some(c) = card() {
            let _held = c.work.lock().unwrap();
            if c.enter().is_ok() {
                unsafe {
                    (c.api.free)(self.w);
                    (c.api.free)(self.d);
                }
            }
        }
    }
}

/// Which products the system's exponential merges with the sum that follows (`exp_sys` in
/// gpu.cu). 31: all of them, what glibc does on x86-64 processors with fused multiply-add;
/// `qk card exp` checks it on every float. `QK_CARD_EXP` changes it.
fn exp_kind() -> usize {
    static KIND: OnceLock<usize> = OnceLock::new();
    *KIND.get_or_init(|| std::env::var("QK_CARD_EXP").ok().and_then(|v| v.parse().ok()).unwrap_or(31))
}

/// True if whole computations may stay on the card (`QK_CARD_WHOLE=0` keeps only the products there).
pub fn whole() -> bool {
    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| card().is_some() && !std::env::var("QK_CARD_WHOLE").is_ok_and(|v| v == "0"))
}

/// True if each whole computation on the card is also made on the processor and compared (`QK_CARD_CHECK=1`).
pub fn checking() -> bool {
    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| std::env::var("QK_CARD_CHECK").is_ok_and(|v| v == "1"))
}

/// In checking mode: says where the card (`got`) and the processor (`want`) differ, a few times.
pub fn same(what: &str, got: &[f32], want: &[f32]) {
    static SAID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    let diff = got.iter().zip(want).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + got.len().abs_diff(want.len());
    if diff > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 12 {
        let first = got.iter().zip(want).position(|(x, y)| x.to_bits() != y.to_bits()).unwrap_or(0);
        eprintln!("check: {what}: {diff} of {} differ, first at {first}: card {:e}, processor {:e}", want.len(), got.get(first).copied().unwrap_or(0.0), want.get(first).copied().unwrap_or(0.0));
    }
    if seen % 20000 == 0 {
        eprintln!("check: {seen} computations compared, {} with a difference", SAID.load(Ordering::Relaxed));
    }
}

/// One token's stream mixing, whole on the card (model.rs, `hc_mix_at`): `x` the residual
/// [hc × n], `gamma` the weights of the normalization (and their name), `down` and `up` the two
/// projections. Returns the mixed stream [n] and all the outputs of `down`.
#[allow(clippy::too_many_arguments)]
pub fn mix(x: &[f32], gamma: (&str, &[f32]), down: &Dense, up: &Dense, n: usize, hc: usize, n_lo: usize, eps: f32) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let c = card().ok_or_else(|| err("no card"))?;
    let wide = n * hc;
    if x.len() != wide || gamma.1.len() != wide || down.cols != wide || up.cols != n_lo || up.rows != wide || n % 32 != 0 || n_lo % 32 != 0 || n_lo > down.rows || hc > 16 {
        return Err(err("stream mixing of an unexpected shape"));
    }
    let gamma = c.vector(gamma.0, gamma.1)?;
    let mut guard = c.work.lock().unwrap();
    let w = &mut *guard;
    c.enter()?;
    let pad = c.pad(w)?;
    // the intermediate values, one after the other
    let mut at = pad;
    let mut take = |bytes: usize| {
        let here = at;
        at += bytes.next_multiple_of(8) as u64;
        here
    };
    let (res, xn, x1, xd1) = (take((wide + hc) * 4), take(wide * 4), take(wide), take(wide / 8));
    let (out, x2, xd2, gate) = (take((n + down.rows) * 4), take(n_lo), take(n_lo / 8), take(wide * 4));
    let (mixed, low) = (out, out + (n * 4) as u64);
    let (share, fl) = (1.0 / hc as f32, exp_kind());
    // what goes in: the residual, then the factor of each stream (calc.rs, `rms_norm`), the
    // streams advancing together
    let mut stage = std::mem::take(&mut w.stage);
    stage.clear();
    stage.extend_from_slice(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, wide * 4) });
    let mut sums = [0f64; 16];
    for i in 0..n {
        for (s, sum) in sums[..hc].iter_mut().enumerate() {
            let a = x[s * n + i];
            *sum += (a * a) as f64;
        }
    }
    for sum in &sums[..hc] {
        stage.extend((1.0 / ((sum / n as f64) as f32 + eps).sqrt()).to_le_bytes());
    }
    let mut clock = Instant::now();
    c.send(res, &stage)?;
    w.stage = stage;
    c.step(&mut clock, "card: mixing, sending", pad);
    c.run(MIX_A, ((wide / 32).div_ceil(64), 1), 64, 0, &[P(res), P(res + (wide * 4) as u64), P(gamma), P(xn), P(x1), P(xd1), I(n), I(wide)])?;
    c.step(&mut clock, "card: mixing, normalization and rounding", pad);
    c.product(down, x1, xd1, low)?;
    c.step(&mut clock, "card: mixing, narrow projection", pad);
    c.run(MIX_B, (n_lo / 32, 1), 32, 0, &[P(low), P(x2), P(xd2), F(share), I(fl)])?;
    c.step(&mut clock, "card: mixing, silu and rounding", pad);
    c.product(up, x2, xd2, gate)?;
    c.step(&mut clock, "card: mixing, wide projection", pad);
    c.run(MIX_C, (n.div_ceil(BLOCK), 1), BLOCK, 0, &[P(xn), P(gate), P(mixed), I(n), I(hc), F(share), I(fl)])?;
    c.step(&mut clock, "card: mixing, gates and mean", pad);
    let mut all = c.fetch_at(out, n + down.rows)?;
    c.step(&mut clock, "card: mixing, bringing back", pad);
    let low = all.split_off(n);
    Ok((all, low))
}

fn bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

impl Card {
    /// What a slot holds, brought back: the convolution's inputs that are tokens of the text
    /// (oldest first), and the memory [head][row][column].
    fn pull(&self, s: &Slot) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let ring = self.fetch_at(s.hist, 3 * s.n_conv)?;
        let mut hist = Vec::with_capacity(s.rows * s.n_conv);
        for i in 3 - s.rows..3 {
            let r = (s.pos + i) % 3;
            hist.extend_from_slice(&ring[r * s.n_conv..(r + 1) * s.n_conv]);
        }
        Ok((hist, self.fetch_at(s.mem, s.heads * s.d * s.d)?))
    }
}

/// The memory a linear-attention layer left on the card under `tag`: the convolution's
/// inputs (oldest first), the memory [head][row][column], the head size. None if the card no
/// longer has it.
pub fn linear_state(tag: u64) -> Option<(Vec<f32>, Vec<f32>, usize)> {
    let c = card()?;
    let _held = c.work.lock().unwrap();
    c.enter().ok()?;
    let lin = c.linear.lock().unwrap();
    if let Some(s) = lin.slots.iter().flatten().find(|s| s.tag == tag) {
        let (hist, mem) = c.pull(s).ok()?;
        return Some((hist, mem, s.d));
    }
    lin.parked.iter().find(|p| p.0 == tag).map(|p| (p.1.clone(), p.2.clone(), p.3))
}

/// One token through a linear-attention layer (model.rs, `attn_linear`).
pub struct LinearIn<'a> {
    pub il: usize,
    /// The tag the layer's memory carries (0: it is with the processor, `state` gives it).
    pub tag: u64,
    /// The layer's input [n_embd].
    pub x: &'a [f32],
    /// beta per value head, then the forgetting factor per value head.
    pub bg: &'a [f32],
    pub qkv: &'a Dense,
    pub out: &'a Dense,
    /// The convolution's weights and the normalization's, with their names.
    pub kernel: (&'a str, &'a [f32]),
    pub norm: (&'a str, &'a [f32]),
    /// Head size, key heads, value heads.
    pub dims: (usize, usize, usize),
    pub eps: f32,
}

/// True if the card can take this layer whole.
pub fn linear_fits(job: &LinearIn) -> bool {
    let (d, hk, hv) = job.dims;
    let (n_conv, n_v) = ((2 * hk + hv) * d, hv * d);
    job.x.len() % 32 == 0 && job.qkv.cols == job.x.len() && job.qkv.rows == n_conv + n_v && job.out.cols == n_v && d % 32 == 0 && d <= 256 && job.kernel.1.len() == n_conv * 4 && job.norm.1.len() >= d && job.bg.len() == 2 * hv
}

/// The layer's output for this token, and the new tag of its memory, which stays on the card.
/// `state`: the memory as the processor holds it (convolution inputs oldest first, memory
/// [head][row][column]), asked for only when the card does not have it under `job.tag`.
pub fn linear(job: &LinearIn, state: impl FnOnce() -> (Vec<f32>, Vec<f32>)) -> io::Result<(Vec<f32>, u64)> {
    let c = card().ok_or_else(|| err("no card"))?;
    let (d, hk, hv) = job.dims;
    let (n_conv, n_v, cols) = ((2 * hk + hv) * d, hv * d, job.x.len());
    let (ker, norm) = (c.vector(job.kernel.0, job.kernel.1)?, c.vector(job.norm.0, job.norm.1)?);
    let x = Q80::of(job.x);
    let mut guard = c.work.lock().unwrap();
    let w = &mut *guard;
    c.enter()?;
    let pad = c.pad(w)?;
    let mut lin = c.linear.lock().unwrap();
    if lin.slots.len() <= job.il {
        lin.slots.resize_with(job.il + 1, || None);
    }
    if lin.slots[job.il].is_none() {
        lin.slots[job.il] = Some(Slot { mem: c.alloc(hv * d * d * 4)?, hist: c.alloc(3 * n_conv * 4)?, tag: 0, pos: 0, rows: 0, d, heads: hv, n_conv });
    }
    let mut s = lin.slots[job.il].unwrap();
    if job.tag == 0 || s.tag != job.tag {
        // another state sits there: it is kept aside, in case its conversation comes back
        if s.tag != 0 {
            let (hist, mem) = c.pull(&s)?;
            lin.parked.push((s.tag, hist, mem, s.d));
            if lin.parked.len() > 80 {
                lin.parked.remove(0);
            }
        }
        let (hist, mem) = state();
        let rows = hist.len() / n_conv;
        if mem.len() != hv * d * d || hist.len() != rows * n_conv || rows > 3 {
            return Err(err("a linear-attention memory of an unexpected shape"));
        }
        let mut ring = vec![0f32; 3 * n_conv];
        ring[(3 - rows) * n_conv..].copy_from_slice(&hist);
        c.send(s.hist, bytes(&ring))?;
        c.send(s.mem, bytes(&mem))?;
        (s.pos, s.rows, s.tag) = (0, rows, 0);
        lin.slots[job.il] = Some(s);
    }
    let mut at = pad;
    let mut take = |bytes: usize| {
        let here = at;
        at += bytes.next_multiple_of(8) as u64;
        here
    };
    let inp = take(cols + cols / 8 + job.bg.len() * 4);
    let (qkvz, conv, x2, xd2, res) = (take((n_conv + n_v) * 4), take(n_conv * 4), take(n_v), take(n_v / 8), take(job.out.rows * 4));
    // what goes in: the input's integers, its scales, beta and the forgetting factors
    let mut stage = std::mem::take(&mut w.stage);
    stage.clear();
    stage.extend(x.q.iter().map(|&v| v as u8));
    stage.extend_from_slice(bytes(&x.d));
    stage.extend_from_slice(bytes(job.bg));
    let mut clock = Instant::now();
    c.send(inp, &stage)?;
    w.stage = stage;
    let (xd, bg) = (inp + cols as u64, inp + (cols + cols / 8) as u64);
    let (k, fl) = (1.0 / (d as f32).sqrt(), exp_kind());
    c.step(&mut clock, "card: linear, sending", pad);
    c.product(job.qkv, inp, xd, qkvz)?;
    c.step(&mut clock, "card: linear, input projection", pad);
    c.run(LIN_A, (n_conv / d, 1), d, 0, &[P(qkvz), P(s.hist), P(ker), P(conv), I(n_conv), I(2 * hk * d), I(s.pos), F(job.eps / d as f32), F(k), I(fl)])?;
    c.step(&mut clock, "card: linear, convolution", pad);
    c.run(LIN_B, (hv, 1), d, 0, &[P(s.mem), P(conv), P(qkvz + (n_conv * 4) as u64), P(bg), P(norm), P(x2), P(xd2), I(hk), F(k), F(job.eps), I(fl)])?;
    c.step(&mut clock, "card: linear, delta rule", pad);
    c.product(job.out, x2, xd2, res)?;
    c.step(&mut clock, "card: linear, output projection", pad);
    let out = c.fetch_at(res, job.out.rows)?;
    c.step(&mut clock, "card: linear, bringing back", pad);
    lin.next += 1;
    (s.tag, s.pos, s.rows) = (lin.next, (s.pos + 1) % 3, (s.rows + 1).min(3));
    lin.slots[job.il] = Some(s);
    Ok((out, s.tag))
}

/// Where the values of an experts half sit in the card's intermediate memory.
struct ExpertPad {
    x: Ptr,
    xq: Ptr,
    xs: Ptr,
    xd: Ptr,
    x80: Ptr,
    xd80: Ptr,
    sg: Ptr,
    su: Ptr,
    x3: Ptr,
    xd3: Ptr,
    shared: Ptr,
    jobs: Ptr,
    weights: Ptr,
    gu: Ptr,
    xq2: Ptr,
    xs2: Ptr,
    xd2: Ptr,
    down: Ptr,
    out: Ptr,
}

/// `n`: values of the layer's input; `sh`: width of the shared expert; `n_ff`: width of a
/// picked expert; `used`: picks per token.
fn expert_pad(pad: Ptr, n: usize, sh: usize, n_ff: usize, used: usize) -> ExpertPad {
    let mut at = pad;
    let mut take = |bytes: usize| {
        let here = at;
        at += bytes.next_multiple_of(8) as u64;
        here
    };
    ExpertPad {
        x: take(n * 4),
        xq: take(n),
        xs: take(n / 16),
        xd: take(n / 64),
        x80: take(n),
        xd80: take(n / 8),
        sg: take(sh * 4),
        su: take(sh * 4),
        x3: take(sh),
        xd3: take(sh / 8),
        shared: take(n * 4),
        jobs: take(3 * used * 16),
        weights: take(used * 4),
        gu: take(2 * used * n_ff * 4),
        xq2: take(used * n_ff),
        xs2: take(used * n_ff / 16),
        xd2: take(used * n_ff / 64),
        down: take(used * n * 4),
        out: take(n * 4),
    }
}

/// The shapes the experts half needs to stay whole on the card, or None.
fn expert_shape(c: &Card, il: usize, n: usize, shexp: [&Dense; 3]) -> Option<(usize, usize)> {
    let [gate, up, down] = *c.experts.get()?.get(il)?;
    let [sg, su, sd] = shexp;
    let (n_ff, sh) = (gate.rows, sg.rows);
    let fits = gate.cols == n && up.cols == n && up.rows == n_ff && down.cols == n_ff && down.rows == n && n % 256 == 0 && n_ff % 256 == 0 && sg.cols == n && su.cols == n && su.rows == sh && sd.cols == sh && sd.rows == n && sh % 32 == 0;
    fits.then_some((n_ff, sh))
}

/// The experts half of layer `il` for one token, first part: sends the input `x` and starts
/// what does not depend on the router — the roundings of `x` and the shared expert (`shexp`:
/// its gate, up and down projections). The card computes while the processor routes. Returns
/// the number to give `experts_finish`, or None if this layer cannot stay whole on the card.
pub fn experts_begin(il: usize, x: &[f32], shexp: [&Dense; 3], used: usize) -> io::Result<Option<u64>> {
    let Some(c) = card() else { return Ok(None) };
    let n = x.len();
    let Some((n_ff, sh)) = expert_shape(c, il, n, shexp) else { return Ok(None) };
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let mut guard = c.work.lock().unwrap();
    let w = &mut *guard;
    c.enter()?;
    let pad = c.pad(w)?;
    let p = expert_pad(pad, n, sh, n_ff, used);
    let fl = exp_kind();
    let mut clock = Instant::now();
    c.send(p.x, bytes(x))?;
    c.step(&mut clock, "card: experts, sending", pad);
    c.run(Q8K_F, (n / 256, 1), 256, 0, &[P(p.x), P(p.xq), P(p.xs), P(p.xd)])?;
    c.run(Q80_F, ((n / 32).div_ceil(64), 1), 64, 0, &[P(p.x), P(p.x80), P(p.xd80), I(n)])?;
    c.step(&mut clock, "card: experts, rounding the input", pad);
    c.product(shexp[0], p.x80, p.xd80, p.sg)?;
    c.product(shexp[1], p.x80, p.xd80, p.su)?;
    c.run(SH_MID, (sh / 32, 1), 32, 0, &[P(p.sg), P(p.su), P(p.x3), P(p.xd3), I(fl)])?;
    c.product(shexp[2], p.x3, p.xd3, p.shared)?;
    c.step(&mut clock, "card: experts, shared expert", pad);
    w.begun = NEXT.fetch_add(1, Ordering::Relaxed);
    Ok(Some(w.begun))
}

/// Second part: the picked experts `picks` with their shares `weights`, and the shared
/// expert's gate `dose`. Returns the half's output [n], or None if what `experts_begin` left
/// on the card is no longer there (the processor then does the whole half).
pub fn experts_finish(begun: u64, il: usize, n: usize, shexp: [&Dense; 3], picks: &[usize], weights: &[f32], dose: f32) -> io::Result<Option<Vec<f32>>> {
    let Some(c) = card() else { return Ok(None) };
    let Some((n_ff, sh)) = expert_shape(c, il, n, shexp) else { return Ok(None) };
    let [gate, up, down] = c.experts.get().unwrap()[il];
    let used = picks.len();
    let mut guard = c.work.lock().unwrap();
    let w = &mut *guard;
    if w.begun != begun || weights.len() != used {
        return Ok(None);
    }
    c.enter()?;
    let pad = w.pad;
    w.begun = 0;
    let p = expert_pad(pad, n, sh, n_ff, used);
    // what goes in: the jobs (which expert, which vector) of the three projections, the shares
    let mut stage = std::mem::take(&mut w.stage);
    stage.clear();
    for (part, per_pick) in [(gate, false), (up, false), (down, true)] {
        for (i, &e) in picks.iter().enumerate() {
            stage.extend((part.at + (e * part.per) as u64).to_le_bytes());
            stage.extend((if per_pick { i as u32 } else { 0 }).to_le_bytes());
            stage.extend(0u32.to_le_bytes());
        }
    }
    stage.extend_from_slice(bytes(weights));
    let mut clock = Instant::now();
    c.send(p.jobs, &stage)?;
    w.stage = stage;
    c.step(&mut clock, "card: experts, sending the picks", pad);
    let launch = |part: Part, jobs: Ptr, xq: Ptr, xs: Ptr, xd: Ptr, out: Ptr| -> io::Result<()> {
        let f = match part.kind {
            Packed::Q4K => 3,
            Packed::Q5K => 4,
            Packed::Q6K => 5,
            Packed::Iq4Xs => 6,
            _ => return Err(err("this expert format is not written for the card")),
        };
        let nb = part.cols / 256;
        let per = (BLOCK / nb).max(1);
        c.run(f, (part.rows.div_ceil(per), used), per * nb, per * nb * 8, &[P(jobs), P(xq), P(xs), P(xd), P(out), I(part.rows), I(nb)])
    };
    let fl = exp_kind();
    launch(gate, p.jobs, p.xq, p.xs, p.xd, p.gu)?;
    launch(up, p.jobs + (used * 16) as u64, p.xq, p.xs, p.xd, p.gu + (used * n_ff * 4) as u64)?;
    c.step(&mut clock, "card: experts, input projections", pad);
    c.run(EX_MID, (used * n_ff / 256, 1), 256, 0, &[P(p.gu), P(p.gu + (used * n_ff * 4) as u64), P(p.xq2), P(p.xs2), P(p.xd2), I(fl)])?;
    c.step(&mut clock, "card: experts, combination", pad);
    launch(down, p.jobs + (2 * used * 16) as u64, p.xq2, p.xs2, p.xd2, p.down)?;
    c.step(&mut clock, "card: experts, output projection", pad);
    c.run(EX_SUM, (n.div_ceil(BLOCK), 1), BLOCK, 0, &[P(p.down), P(p.weights), P(p.shared), P(p.out), I(n), I(used), F(dose)])?;
    let out = c.fetch_at(p.out, n)?;
    c.step(&mut clock, "card: experts, sum and bringing back", pad);
    Ok(Some(out))
}

/// The smallest dense matrix sent to the card, in weights: below, the trip costs more than the
/// product on the processor. `QK_CARD_MIN` changes it.
pub fn smallest() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| std::env::var("QK_CARD_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2 << 20))
}

/// Memory left free on the card when the experts are copied to it, for the dense matrices
/// (loaded as the computation meets them) and for what goes in and out of the products.
const KEPT_FREE: usize = 3_200_000_000;

const EXPERT_PARTS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

/// Copies all the experts of the first `layers` layers to the card, if they fit whole with the
/// rest: nothing is then read from the SSD while writing. Otherwise they stay where they were
/// (the cache in memory, fed from the SSD) and only the dense matrices use the card.
pub fn load_experts(store: &WeightStore, layers: usize) -> io::Result<bool> {
    let Some(c) = card() else { return Ok(false) };
    if std::env::var("QK_CARD_EXPERTS").is_ok_and(|v| v == "0") {
        return Ok(false);
    }
    let mut found = Vec::with_capacity(layers * 3);
    for il in 0..layers {
        for what in EXPERT_PARTS {
            let Ok(t) = store.tensor(&format!("blk.{il}.{what}.weight")) else { return Ok(false) };
            let kind = Packed::of(t.kind.name).filter(|k| matches!(k, Packed::Q4K | Packed::Q5K | Packed::Q6K | Packed::Iq4Xs));
            let (Some(kind), 3) = (kind, t.dims.len()) else { return Ok(false) };
            found.push((t, kind));
        }
    }
    let (total, free) = (found.iter().map(|(t, _)| t.bytes() as usize).sum::<usize>(), c.free_bytes());
    if total + KEPT_FREE > free {
        eprintln!("the experts ({:.1} GB) do not fit on the card with the rest: they stay in memory", total as f64 / 1e9);
        return Ok(false);
    }
    let start = Instant::now();
    let mut parts = Vec::with_capacity(found.len());
    for (t, kind) in found {
        let bytes = t.bytes() as usize;
        let at = {
            let _held = c.work.lock().unwrap();
            c.enter()?;
            c.alloc(bytes)?
        };
        let mut done = 0u64;
        store.pieces(t, |piece| {
            let _held = c.work.lock().unwrap();
            c.enter()?;
            c.send(at + done, piece)?;
            done += piece.len() as u64;
            Ok(())
        })?;
        parts.push(Part { at, kind, cols: t.dims[0] as usize, rows: t.dims[1] as usize, per: bytes / t.dims[2] as usize });
    }
    let table: Vec<[Part; 3]> = parts.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    eprintln!("experts on the card: {:.1} GB in {:.0} s", total as f64 / 1e9, start.elapsed().as_secs_f64());
    Ok(c.experts.set(table).is_ok())
}

/// True if the experts of layer `il` are on the card.
pub fn has_experts(il: usize) -> bool {
    CARD.get().and_then(|c| c.as_ref()).and_then(|c| c.experts.get()).is_some_and(|e| il < e.len())
}

/// The two input projections of the picks of layer `il`: pick `i` is expert `picks[i]` for
/// token `i / used`, whose rounded activations are `acts[i / used]`. Returns the outputs of the
/// first projection for all picks, then those of the second.
pub fn expert_in(il: usize, picks: &[usize], used: usize, acts: &[Q8K]) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let c = card().ok_or_else(|| err("no card"))?;
    let [gate, up, _] = c.experts.get().ok_or_else(|| err("no experts on the card"))?[il];
    let jobs = |p: Part| (p.kind, p.rows, picks.iter().enumerate().map(|(i, &e)| (p.at + (e * p.per) as u64, i / used)).collect::<Vec<_>>());
    let xs: Vec<&Q8K> = acts.iter().collect();
    let mut out = c.experts(&[jobs(gate), jobs(up)], &xs, gate.cols)?;
    let second = out.pop().unwrap();
    Ok((out.pop().unwrap(), second))
}

/// The output projection of the picks of layer `il`: pick `i` meets `backs[i]`.
pub fn expert_out(il: usize, picks: &[usize], backs: &[Q8K]) -> io::Result<Vec<f32>> {
    let c = card().ok_or_else(|| err("no card"))?;
    let down = c.experts.get().ok_or_else(|| err("no experts on the card"))?[il][2];
    let jobs = picks.iter().enumerate().map(|(i, &e)| (down.at + (e * down.per) as u64, i)).collect();
    let xs: Vec<&Q8K> = backs.iter().collect();
    Ok(c.experts(&[(down.kind, down.rows, jobs)], &xs, down.cols)?.pop().unwrap())
}

/// A small generator of numbers that look random (splitmix64), for `check`.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n + 8);
        while out.len() < n {
            out.extend(self.next().to_le_bytes());
        }
        out.truncate(n);
        out
    }

    /// A 16-bit float of ordinary size, either sign.
    fn scale(&mut self) -> [u8; 2] {
        let r = self.next();
        ((0x2C00 + (r % 0x1000) as u16) | ((r >> 20) as u16 & 0x8000)).to_le_bytes()
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| ((self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 3.0).collect()
    }
}

/// `qk card`: checks that the card returns the bits of the processor for every product it
/// computes, then measures what it delivers. For the gate of the graphics-card worksite.
pub fn check(exp: bool) -> io::Result<()> {
    let Some(c) = card() else {
        println!("no graphics card in use: nothing to check");
        return Ok(());
    };
    if exp {
        return c.check_exp();
    }
    println!("card: {} — {:.2} GB free", c.name, c.free_bytes() as f64 / 1e9);
    println!("processor kernel: {}", crate::kernels::kernel().name());
    let mut dice = Dice(0x5EED);
    let (mut compared, mut different) = (0u64, 0u64);
    // how many values of `a` and `b` differ by a bit; says where the first one is
    let compare = |what: &str, a: &[f32], b: &[f32]| -> (u64, u64) {
        let diff = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len());
        if diff > 0 {
            let at = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()).unwrap_or(0);
            println!("  DIFFERENT {what}: {diff} of {}; first at {at}: processor {:e}, card {:e}", a.len(), a.get(at).unwrap_or(&0.0), b.get(at).unwrap_or(&0.0));
        }
        (a.len() as u64, diff as u64)
    };
    // a dense Q8_0 matrix as a file holds it: per block of 32 weights, a scale then 32 integers
    let dense = |dice: &mut Dice, rows: usize, cols: usize| -> io::Result<Mat> {
        let mut raw = dice.bytes(rows * cols / 32 * 34);
        for b in raw.chunks_exact_mut(34) {
            b[..2].copy_from_slice(&dice.scale());
        }
        let mut m = Mat::empty("Q8_0", cols, raw.len())?;
        m.push(&raw);
        Ok(m)
    };
    for (rows, cols) in [(64, 2048), (512, 2048), (260, 8192), (8192, 256), (12288, 2048), (2048, 4096)] {
        let mut m = dense(&mut dice, rows, cols)?;
        let xs: Vec<Vec<f32>> = [1, 2, 8, 19].iter().map(|&n| dice.floats(n * cols)).collect();
        let on_processor: Vec<Vec<f32>> = xs.iter().map(|x| m.mul(x)).collect();
        m.to_card(0);
        if !m.on_card() {
            return Err(err("the matrix did not go to the card"));
        }
        for (x, cpu) in xs.iter().zip(&on_processor) {
            let (n, diff) = compare(&format!("Q8_0 {rows} x {cols}, {} vectors", x.len() / cols), cpu, &m.mul(x));
            (compared, different) = (compared + n, different + diff);
        }
    }
    println!("dense Q8_0: {compared} values compared, {different} different");
    // experts: random blocks of each format, with scales of ordinary size
    for kind in [Packed::Q4K, Packed::Q5K, Packed::Q6K, Packed::Iq4Xs] {
        let before = (compared, different);
        for (cols, rows) in [(2048, 512), (512, 2048)] {
            let (size, nb) = (kind.block(), cols / 256);
            let mut raw = dice.bytes(rows * nb * size);
            for b in raw.chunks_exact_mut(size) {
                match kind {
                    Packed::Q6K => b[208..210].copy_from_slice(&dice.scale()),
                    Packed::Iq4Xs => b[..2].copy_from_slice(&dice.scale()),
                    _ => {
                        b[..2].copy_from_slice(&dice.scale());
                        b[2..4].copy_from_slice(&dice.scale());
                    }
                }
            }
            let xs: Vec<Q8K> = (0..3).map(|_| Q8K::of(&dice.floats(cols))).collect();
            let m = PackedMat { cols, raw: &raw, kind };
            let cpu: Vec<f32> = xs.iter().flat_map(|x| m.mul(x, 0, rows)).collect();
            let at = c.keep(&raw)?;
            let refs: Vec<&Q8K> = xs.iter().collect();
            let got = c.experts(&[(kind, rows, (0..3).map(|i| (at, i)).collect())], &refs, cols)?.pop().unwrap();
            let (n, diff) = compare(&format!("{kind:?} {rows} x {cols}"), &cpu, &got);
            (compared, different) = (compared + n, different + diff);
        }
        println!("experts {kind:?}: {} values compared, {} different", compared - before.0, different - before.1);
    }
    println!("in all: {compared} values compared, {different} different");

    {
        // The same product when the program does something else between two of them, as the engine
        // does: 150 µs of waiting, of work on one thread, or of work on every thread.
        let mut gap = |what: &str, rows: usize, cols: usize, kind: usize| -> io::Result<()> {
            let mut m = dense(&mut dice, rows, cols)?;
            m.to_card(0);
            let x = dice.floats(cols);
            m.mul(&x);
            let mut spent = 0f64;
            let times = 400;
            for _ in 0..times {
                let pause = Instant::now();
                match kind {
                    0 => {
                        while pause.elapsed().as_micros() < 150 {
                            std::hint::spin_loop();
                        }
                    }
                    1 => {
                        let mut v = 1.0f32;
                        while pause.elapsed().as_micros() < 150 {
                            v = std::hint::black_box(v * 1.000001 + 0.1).sqrt();
                        }
                    }
                    _ => {
                        crate::calc::par_map(64, |i| {
                            let mut v = i as f32 + 1.0;
                            for _ in 0..2000 {
                                v = std::hint::black_box(v * 1.000001 + 0.1).sqrt();
                            }
                            v
                        });
                    }
                }
                let start = Instant::now();
                std::hint::black_box(m.mul(&x));
                spent += start.elapsed().as_secs_f64();
            }
            println!("  {what}: Q8_0 {rows} x {cols}: {:.1} µs per product", 1e6 * spent / times as f64);
            Ok(())
        };
        println!("speed after a pause of the card:");
        for (kind, name) in ["after 150 µs of waiting", "after 150 µs of work on one thread", "after work on every thread"].iter().enumerate() {
            gap(name, 12288, 2048, kind)?;
            gap(name, 260, 8192, kind)?;
        }
    }

    // What the card delivers. Each product is a round trip: the vector goes, the outputs come back.
    let mut time = |what: &str, rows: usize, cols: usize, n: usize, times: usize| -> io::Result<()> {
        let mut m = dense(&mut dice, rows, cols)?;
        m.to_card(0);
        let x = dice.floats(n * cols);
        m.mul(&x);
        let start = Instant::now();
        for _ in 0..times {
            std::hint::black_box(m.mul(&x));
        }
        let secs = start.elapsed().as_secs_f64();
        let bytes = (rows * cols + rows * cols / 16) as f64;
        println!("  {what}: Q8_0 {rows} x {cols}, {n} vector(s): {:.1} µs per product, {:.1} GB of weights per second", 1e6 * secs / times as f64, bytes * times as f64 / secs / 1e9);
        Ok(())
    };
    // What a launch costs by itself: a function that returns at once, started several times
    // in a row, then one wait for the card.
    {
        let guard = c.work.lock().unwrap();
        c.enter()?;
        let at = c.alloc(4096)?;
        for n in [1usize, 2, 5, 20] {
            let times = 2000;
            let start = Instant::now();
            for _ in 0..times {
                for _ in 0..n {
                    c.run(MIX_C, (1, 1), 32, 0, &[P(at), P(at), P(at), I(0), I(0), F(0.0), I(0)])?;
                }
                std::hint::black_box(c.fetch_at(at, 1)?);
            }
            println!("  {n} empty launch(es), then one wait: {:.1} µs", 1e6 * start.elapsed().as_secs_f64() / times as f64);
        }
        let times = 2000;
        let start = Instant::now();
        for _ in 0..times {
            std::hint::black_box(c.fetch_at(at, 1)?);
        }
        println!("  one wait alone: {:.1} µs", 1e6 * start.elapsed().as_secs_f64() / times as f64);
        let data = vec![0u8; 32768];
        let start = Instant::now();
        for _ in 0..times {
            c.send(at, &data[..4096])?;
        }
        println!("  sending 4 KB: {:.1} µs", 1e6 * start.elapsed().as_secs_f64() / times as f64);
        drop(guard);
    }
    println!("speed, round trips included:");
    time("round trip alone", 64, 2048, 1, 3000)?;
    time("stream mixing", 260, 8192, 1, 2000)?;
    time("attention output", 2048, 4096, 1, 2000)?;
    time("sparse attention", 8192, 2048, 1, 1000)?;
    time("attention input", 12288, 2048, 1, 500)?;
    time("output", 248320, 2048, 1, 20)?;
    time("reading, 128 tokens", 12288, 2048, 128, 20)?;
    for kind in [Packed::Q4K, Packed::Q5K, Packed::Q6K, Packed::Iq4Xs] {
        let (cols, rows, picks) = (2048, 512, 16);
        let per = rows * cols / 256 * kind.block();
        let mut raw = dice.bytes(per * picks);
        for b in raw.chunks_exact_mut(kind.block()) {
            match kind {
                Packed::Q6K => b[208..210].copy_from_slice(&dice.scale()),
                _ => {
                    b[..2].copy_from_slice(&dice.scale());
                    b[2..4].copy_from_slice(&dice.scale());
                }
            }
        }
        let at = c.keep(&raw)?;
        let x = Q8K::of(&dice.floats(cols));
        let jobs: Vec<(Ptr, usize)> = (0..picks).map(|i| (at + (i * per) as u64, 0)).collect();
        let times = 500;
        let start = Instant::now();
        for _ in 0..times {
            std::hint::black_box(c.experts(&[(kind, rows, jobs.clone())], &[&x], cols)?);
        }
        let secs = start.elapsed().as_secs_f64();
        println!("  experts {kind:?}: 16 input projections: {:.1} µs per round trip, {:.1} GB of weights per second", 1e6 * secs / times as f64, (per * picks * times) as f64 / secs / 1e9);
    }
    if different > 0 {
        return Err(err("the card and the processor disagree"));
    }
    Ok(())
}
