//! The neural worker thread: runs LLVC off the audio thread.
//!
//! The audio side ([`crate::neural::path::NeuralPath`]) pushes whole 16 kHz
//! input chunks into an SPSC ring and `unpark`s the worker; the worker
//! converts them and pushes output chunks back through a second ring. Every
//! chunk carries a key (`gen << 32 | seq`) so the audio side can tell stale or
//! late chunks apart without any shared lock. Model loads/swaps arrive over an
//! mpsc channel from the control thread and are applied between chunks.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};
use std::time::Instant;

use super::llvc::{CHUNK, Llvc};
use super::model_path;

/// Chunks of slack in each ring (≥ 4 required; ~208 ms here).
pub(crate) const RING_CHUNKS: usize = 16;
/// Re-check interval of the test stall hook.
#[cfg(test)]
const PARK: std::time::Duration = std::time::Duration::from_millis(2);

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeuralState {
    Missing,
    Loading,
    Ready,
    Error,
}

impl NeuralState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => NeuralState::Loading,
            2 => NeuralState::Ready,
            3 => NeuralState::Error,
            _ => NeuralState::Missing,
        }
    }
}

pub struct WorkerShared {
    pub state: AtomicU8,
    /// Starvation events (output had to fade to silence).
    pub late: AtomicU64,
    /// Worst `Llvc::process` time seen, in µs.
    pub chunk_us_max: AtomicU32,
    /// Worker got SCHED_FIFO.
    pub rt: AtomicBool,
    /// Last load error. Only touched by the worker and control threads.
    pub error: Mutex<String>,
    /// Key of the chunk the audio side needs next; older chunks are stale.
    pub(crate) need: AtomicU64,
    /// A model is installed (and stays until a successful swap).
    pub(crate) has_model: AtomicBool,
    /// A load is pending or the worker is catching up after one; starvation
    /// then is not counted as `late`.
    pub(crate) loading: AtomicBool,
    /// Id of the latest load command; only changed with `error` locked.
    req: AtomicU64,
    /// Test hook: model resets done by the worker.
    #[cfg(test)]
    pub resets: AtomicU64,
    /// Test hook: the worker does not process while set.
    #[cfg(test)]
    pub stall: AtomicBool,
    /// Test hook: key + 1 of the last chunk the worker handled.
    #[cfg(test)]
    pub handled: AtomicU64,
}

impl WorkerShared {
    pub(crate) fn new(state: NeuralState) -> Self {
        WorkerShared {
            state: AtomicU8::new(state as u8),
            late: AtomicU64::new(0),
            chunk_us_max: AtomicU32::new(0),
            rt: AtomicBool::new(false),
            error: Mutex::new(String::new()),
            need: AtomicU64::new(0),
            has_model: AtomicBool::new(false),
            loading: AtomicBool::new(false),
            req: AtomicU64::new(0),
            #[cfg(test)]
            resets: AtomicU64::new(0),
            #[cfg(test)]
            stall: AtomicBool::new(false),
            #[cfg(test)]
            handled: AtomicU64::new(0),
        }
    }

    pub fn state(&self) -> NeuralState {
        NeuralState::from_u8(self.state.load(Ordering::Acquire))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, String> {
        self.error.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Control thread: a new load command; the state stays `Loading` until
    /// the latest one has finished.
    fn begin(&self) -> u64 {
        let mut e = self.lock();
        let id = self.req.fetch_add(1, Ordering::AcqRel) + 1;
        e.clear();
        self.loading.store(true, Ordering::Release);
        self.state
            .store(NeuralState::Loading as u8, Ordering::Release);
        id
    }

    /// Worker: the result of command `id`, dropped if a newer one is queued.
    fn finish(&self, id: u64, s: NeuralState, err: &str) {
        let mut e = self.lock();
        if self.req.load(Ordering::Acquire) == id {
            *e = err.to_string();
            self.state.store(s as u8, Ordering::Release);
        }
    }

    /// Worker, idle and caught up: the load gap is over once every command
    /// up to the latest has been applied.
    fn caught_up(&self, done: u64) {
        if self.loading.load(Ordering::Acquire) {
            let _e = self.lock();
            if self.req.load(Ordering::Acquire) == done {
                self.loading.store(false, Ordering::Release);
            }
        }
    }
}

/// One 16 kHz chunk travelling through a ring.
pub(crate) struct Chunk {
    pub key: u64,
    pub data: [f32; CHUNK],
}

/// What converts a chunk: the real model, or (tests) a pass-through.
pub(crate) enum Model {
    Llvc(Box<Llvc>),
    #[cfg(test)]
    Identity,
}

impl Model {
    pub fn reset(&mut self) {
        match self {
            Model::Llvc(m) => m.reset(),
            #[cfg(test)]
            Model::Identity => {}
        }
    }

    pub fn process(&mut self, x: &[f32; CHUNK], y: &mut [f32; CHUNK]) {
        match self {
            Model::Llvc(m) => m.process(x, y),
            #[cfg(test)]
            Model::Identity => y.copy_from_slice(x),
        }
    }
}

enum Cmd {
    Load(u64, PathBuf),
    #[cfg(test)]
    Identity(u64),
}

/// Control-thread handle. Dropping it stops and joins the thread.
pub struct Worker {
    cmd: Option<Sender<Cmd>>,
    handle: Option<JoinHandle<()>>,
    shared: Arc<WorkerShared>,
}

/// The audio thread's ends of the worker rings (see `NeuralPath::worker`).
pub struct WorkerEnds {
    pub(crate) tx: rtrb::Producer<Chunk>,
    pub(crate) rx: rtrb::Consumer<Chunk>,
    pub(crate) thread: Thread,
    pub(crate) shared: Arc<WorkerShared>,
}

impl Worker {
    pub fn spawn() -> (Worker, WorkerEnds) {
        let shared = Arc::new(WorkerShared::new(NeuralState::Missing));
        let (in_tx, in_rx) = rtrb::RingBuffer::new(RING_CHUNKS);
        let (out_tx, out_rx) = rtrb::RingBuffer::new(RING_CHUNKS);
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let sh = shared.clone();
        let handle = thread::Builder::new()
            .name("neural-worker".into())
            .spawn(move || run(sh, cmd_rx, in_rx, out_tx))
            .expect("spawn neural worker");
        let ends = WorkerEnds {
            tx: in_tx,
            rx: out_rx,
            thread: handle.thread().clone(),
            shared: shared.clone(),
        };
        let w = Worker {
            cmd: Some(cmd_tx),
            handle: Some(handle),
            shared,
        };
        (w, ends)
    }

    /// Loads `model_path(name)` on the worker thread (asynchronous; watch
    /// `shared().state`).
    /// A failed load keeps the previous model running (state Missing or
    /// Error with the message in `error`; `NeuralPath::ready` stays true).
    pub fn load(&self, name: &str) {
        let id = self.shared.begin();
        self.send(Cmd::Load(id, model_path(name)));
    }

    /// Test: a pass-through model (no weights needed).
    #[cfg(test)]
    pub(crate) fn load_identity(&self) {
        let id = self.shared.begin();
        self.send(Cmd::Identity(id));
    }

    pub fn shared(&self) -> Arc<WorkerShared> {
        self.shared.clone()
    }

    fn send(&self, c: Cmd) {
        if let (Some(tx), Some(h)) = (&self.cmd, &self.handle) {
            let _ = tx.send(c);
            h.thread().unpark();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        #[cfg(test)]
        self.shared.stall.store(false, Ordering::Release);
        self.cmd = None; // disconnects the channel: the worker exits
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

#[repr(C)]
struct SchedParam {
    sched_priority: std::ffi::c_int,
}

unsafe extern "C" {
    fn pthread_self() -> std::ffi::c_ulong;
    fn pthread_setschedparam(
        thread: std::ffi::c_ulong,
        policy: std::ffi::c_int,
        param: *const SchedParam,
    ) -> std::ffi::c_int;
}

const SCHED_FIFO: std::ffi::c_int = 1;

/// `struct sched_attr` (linux/sched/types.h, version 1: 56 bytes).
#[repr(C)]
struct SchedAttr {
    size: u32,
    policy: u32,
    flags: u64,
    nice: i32,
    priority: u32,
    runtime: u64,
    deadline: u64,
    period: u64,
    util_min: u32,
    util_max: u32,
}

unsafe extern "C" {
    fn syscall(n: std::ffi::c_long, ...) -> std::ffi::c_long;
}

#[cfg(target_arch = "aarch64")]
const SYS_SCHED_SETATTR: std::ffi::c_long = 274;
#[cfg(target_arch = "x86_64")]
const SYS_SCHED_SETATTR: std::ffi::c_long = 314;

/// Without real-time priority the scheduler sees a thread busy ~30 % of
/// the time: it keeps it on an efficiency core or a low clock, where one
/// chunk takes 6–9 ms instead of ~3.4 ms and the output starves (measured
/// on an M2 under Asahi). A utilisation clamp of 1024 (allowed without
/// privileges) asks for a big core at full clock while the worker runs.
/// Returns true if the kernel took it.
fn boost_clock() -> bool {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        const KEEP_POLICY_PARAMS: u64 = 0x08 | 0x10;
        const UTIL_CLAMP_MIN: u64 = 0x20;
        let a = SchedAttr {
            size: std::mem::size_of::<SchedAttr>() as u32,
            policy: 0,
            flags: KEEP_POLICY_PARAMS | UTIL_CLAMP_MIN,
            nice: 0,
            priority: 0,
            runtime: 0,
            deadline: 0,
            period: 0,
            util_min: 1024,
            util_max: 1024,
        };
        // SAFETY: sched_setattr(pid 0 = this thread, &attr, flags 0) with a
        // fully initialised attr whose size field matches.
        unsafe {
            syscall(
                SYS_SCHED_SETATTR,
                0 as std::ffi::c_long,
                &a as *const SchedAttr,
                0 as std::ffi::c_long,
            ) == 0
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    false
}

fn try_rt(shared: &WorkerShared) {
    let p = SchedParam { sched_priority: 10 };
    // SAFETY: plain libc calls on the current thread with a valid param.
    let r = unsafe { pthread_setschedparam(pthread_self(), SCHED_FIFO, &p) };
    shared.rt.store(r == 0, Ordering::Relaxed);
    if r != 0 {
        eprintln!("neural worker: no real-time priority (error {r}), running at normal priority");
    }
}

/// Applies a load; returns its id. The old model stays unless the new one
/// loaded.
fn apply(c: Cmd, model: &mut Option<Model>, prev: &mut Option<u64>, shared: &WorkerShared) -> u64 {
    let (id, new) = match c {
        Cmd::Load(id, path) => {
            if !path.exists() {
                let msg = format!("model not found: {}", path.display());
                shared.finish(id, NeuralState::Missing, &msg);
                return id;
            }
            match Llvc::load(&path) {
                Ok(m) => (id, Model::Llvc(Box::new(m))),
                Err(e) => {
                    shared.finish(id, NeuralState::Error, &e);
                    return id;
                }
            }
        }
        #[cfg(test)]
        Cmd::Identity(id) => (id, Model::Identity),
    };
    *model = Some(new);
    *prev = None; // reset before the first chunk
    shared.has_model.store(true, Ordering::Release);
    shared.finish(id, NeuralState::Ready, "");
    id
}

fn run(
    shared: Arc<WorkerShared>,
    cmds: Receiver<Cmd>,
    mut rx: rtrb::Consumer<Chunk>,
    mut tx: rtrb::Producer<Chunk>,
) {
    let mut model: Option<Model> = None;
    // Priority is raised at the first model load, so a worker that never
    // runs a model (Natural mode) stays an ordinary sleeping thread.
    let mut prioritized = false;
    // Key of the last chunk the model processed; any gap resets it.
    let mut prev: Option<u64> = None;
    let mut done = 0u64;
    loop {
        // Test hook: hold everything (commands too).
        #[cfg(test)]
        if shared.stall.load(Ordering::Acquire) {
            thread::park_timeout(PARK);
            continue;
        }
        // Commands are applied between chunks.
        loop {
            match cmds.try_recv() {
                Ok(c) => {
                    done = apply(c, &mut model, &mut prev, &shared);
                    if model.is_some() && !prioritized {
                        prioritized = true;
                        try_rt(&shared);
                        if !shared.rt.load(Ordering::Relaxed) && !boost_clock() {
                            eprintln!("neural worker: no CPU boost (utilisation clamp refused)");
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }
        let Ok(c) = rx.pop() else {
            shared.caught_up(done);
            // no timed wake: every push, command and Drop unparks us, and
            // the park token is never lost
            thread::park();
            continue;
        };
        // Stale (the audio side has moved past it) or no model: drop.
        if let (Some(m), true) = (&mut model, c.key >= shared.need.load(Ordering::Acquire)) {
            // Skipped chunks, a new epoch or a new model: don't splice
            // LLVC context across the gap.
            if prev.map(|p| p + 1) != Some(c.key) {
                m.reset();
                #[cfg(test)]
                shared.resets.fetch_add(1, Ordering::Relaxed);
            }
            prev = Some(c.key);
            let mut out = Chunk {
                key: c.key,
                data: [0.0; CHUNK],
            };
            let t = Instant::now();
            m.process(&c.data, &mut out.data);
            let us = t.elapsed().as_micros().min(u32::MAX as u128) as u32;
            shared.chunk_us_max.fetch_max(us, Ordering::Relaxed);
            let _ = tx.push(out); // full: the audio side is not reading
        }
        #[cfg(test)]
        shared.handled.store(c.key + 1, Ordering::Release);
    }
}
