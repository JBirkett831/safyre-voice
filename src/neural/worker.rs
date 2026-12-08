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
use std::time::{Duration, Instant};

use super::llvc::{CHUNK, Llvc};
use super::model_path;

/// Chunks of slack in each ring (≥ 4 required; ~208 ms here).
pub(crate) const RING_CHUNKS: usize = 16;
/// Re-check interval of the test stall hook.
#[cfg(test)]
const PARK: Duration = Duration::from_millis(2);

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
    /// Worker runs real-time (SCHED_FIFO directly or SCHED_RR via rtkit).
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
    /// Audio quantum (48 kHz frames) the output margin is sized for; grows
    /// when the graph runs larger blocks than asked for.
    pub margin_quantum: AtomicU32,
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
            margin_quantum: AtomicU32::new(0),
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

/// Real-time priority asked for (direct and through rtkit).
const RT_PRIO: u32 = 10;
/// rtkit only serves processes whose RLIMIT_RTTIME is at most its
/// `RTTimeUSecMax` (200 ms by default). We set soft = hard, so an RT thread
/// that runs this long without blocking gets SIGKILL: the whole program
/// (and the virtual mic) vanishes. Hence [`release_rt`] around model loads
/// and [`YieldCheck`], which makes the worker block at least every
/// ~[`YIELD_CHECK`]·2 even when it is behind and never runs dry.
const RTTIME_US: u64 = 200_000;
/// How often the worker checks that it has blocked since the last check
/// (well under [`RTTIME_US`]: worst case ≈ 2 × this + one chunk).
const YIELD_CHECK: Duration = Duration::from_millis(50);
/// A real sleep (resets the kernel's RT runtime count; a `park()` with a
/// pending token returns without blocking).
const YIELD_SLEEP: Duration = Duration::from_millis(1);

/// Decides when a worker that never ran dry must sleep: every
/// [`YIELD_CHECK`], if the thread made no voluntary context switch (= never
/// blocked) since the previous check.
struct YieldCheck {
    at: Instant,
    switches: u64,
}

impl YieldCheck {
    fn new(now: Instant, switches: u64) -> Self {
        YieldCheck { at: now, switches }
    }

    /// Due for a check (cheap: no syscall).
    fn due(&self, now: Instant) -> bool {
        now.duration_since(self.at) >= YIELD_CHECK
    }

    /// The check: true if the thread has not blocked since the last one
    /// (`switches` = voluntary context switches now). The caller sleeps
    /// and then calls [`YieldCheck::reset`].
    fn must_yield(&self, switches: u64) -> bool {
        switches == self.switches
    }

    fn reset(&mut self, now: Instant, switches: u64) {
        *self = Self::new(now, switches);
    }
}

#[repr(C)]
struct Rusage {
    /// ru_utime, ru_stime (2 × timeval), then 14 longs; ru_nvcsw is the
    /// 13th of those.
    f: [i64; 18],
}

unsafe extern "C" {
    fn getrusage(who: std::ffi::c_int, usage: *mut Rusage) -> std::ffi::c_int;
}

/// Voluntary context switches (= times blocked) of the calling thread.
/// On failure returns 0 every time, so [`YieldCheck`] always sleeps.
fn voluntary_switches() -> u64 {
    const RUSAGE_THREAD: std::ffi::c_int = 1;
    let mut r = Rusage { f: [0; 18] };
    // SAFETY: getrusage with a valid pointer to a buffer the size of
    // `struct rusage` on 64-bit Linux (144 bytes).
    if unsafe { getrusage(RUSAGE_THREAD, &mut r) } != 0 {
        return 0;
    }
    r.f[16] as u64
}
/// Longest wait for `busctl`.
#[cfg(not(test))]
const RTKIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

const SCHED_OTHER: std::ffi::c_int = 0;
const SCHED_RR: std::ffi::c_int = 2;
const SCHED_RESET_ON_FORK: std::ffi::c_int = 0x4000_0000;
#[cfg(not(test))]
const RLIMIT_RTTIME: std::ffi::c_int = 15;

#[cfg(not(test))]
#[repr(C)]
struct Rlimit {
    cur: u64,
    max: u64,
}

#[cfg(not(test))]
unsafe extern "C" {
    fn gettid() -> std::ffi::c_int;
    fn getrlimit(resource: std::ffi::c_int, r: *mut Rlimit) -> std::ffi::c_int;
    fn setrlimit(resource: std::ffi::c_int, r: *const Rlimit) -> std::ffi::c_int;
}

unsafe extern "C" {
    fn sched_getscheduler(pid: std::ffi::c_int) -> std::ffi::c_int;
    fn sched_setscheduler(
        pid: std::ffi::c_int,
        policy: std::ffi::c_int,
        param: *const SchedParam,
    ) -> std::ffi::c_int;
}

/// The RLIMIT_RTTIME (soft = hard) to set before asking rtkit: its cap, or
/// lower if the process already has a lower hard limit (a hard limit can
/// only be lowered).
fn rttime_limit(current_max: u64) -> u64 {
    current_max.min(RTTIME_US)
}

/// `busctl` arguments for rtkit's MakeThreadRealtimeWithPID.
fn rtkit_args(pid: u32, tid: u32, prio: u32) -> Vec<String> {
    [
        "call",
        "--system",
        "org.freedesktop.RealtimeKit1",
        "/org/freedesktop/RealtimeKit1",
        "org.freedesktop.RealtimeKit1",
        "MakeThreadRealtimeWithPID",
        "ttu",
    ]
    .iter()
    .map(|s| s.to_string())
    .chain([pid.to_string(), tid.to_string(), prio.to_string()])
    .collect()
}

/// The calling thread's policy without the reset-on-fork flag.
fn policy() -> std::ffi::c_int {
    // SAFETY: plain syscall wrapper; pid 0 = the calling thread.
    unsafe { sched_getscheduler(0) & !SCHED_RESET_ON_FORK }
}

fn is_rt() -> bool {
    matches!(policy(), SCHED_FIFO | SCHED_RR)
}

/// Asks rtkit (system bus, via `busctl`) to make the calling thread
/// SCHED_RR. Sets RLIMIT_RTTIME first, as rtkit requires.
#[cfg(not(test))]
fn rtkit() -> Result<(), String> {
    use std::process::{Command, Stdio};
    let mut lim = Rlimit { cur: 0, max: 0 };
    // SAFETY: getrlimit/setrlimit with valid pointers to a repr(C) struct
    // matching `struct rlimit` (two rlim_t = u64 on 64-bit Linux).
    unsafe {
        if getrlimit(RLIMIT_RTTIME, &mut lim) != 0 {
            return Err("getrlimit failed".into());
        }
        let v = rttime_limit(lim.max);
        if (lim.cur != v || lim.max != v)
            && setrlimit(RLIMIT_RTTIME, &Rlimit { cur: v, max: v }) != 0
        {
            return Err("setrlimit RTTIME failed".into());
        }
    }
    // SAFETY: gettid has no preconditions.
    let tid = unsafe { gettid() } as u32;
    let mut child = Command::new("busctl")
        .args(rtkit_args(std::process::id(), tid, RT_PRIO))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("busctl: {e}"))?;
    let t = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if t.elapsed() < RTKIT_TIMEOUT => {
                thread::sleep(std::time::Duration::from_millis(10))
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("busctl timed out".into());
            }
            Err(e) => return Err(format!("busctl: {e}")),
        }
    };
    if !status.success() {
        return Err(format!("rtkit refused ({status})"));
    }
    if is_rt() {
        Ok(())
    } else {
        Err("rtkit answered but policy unchanged".into())
    }
}

/// Tests never touch the system bus or the process limits.
#[cfg(test)]
fn rtkit() -> Result<(), String> {
    Err("not in tests".into())
}

/// Real-time priority for the calling thread: SCHED_FIFO directly (needs
/// an rtprio limit), else SCHED_RR through rtkit.
fn acquire_rt() -> Result<(), String> {
    let p = SchedParam {
        sched_priority: RT_PRIO as std::ffi::c_int,
    };
    // SAFETY: plain libc call on the current thread with a valid param.
    let r = unsafe { pthread_setschedparam(pthread_self(), SCHED_FIFO, &p) };
    if r == 0 {
        return Ok(());
    }
    rtkit().map_err(|e| format!("error {r}; {e}"))
}

/// Back to SCHED_OTHER (an unprivileged thread may always lower its
/// policy; rtkit's reset-on-fork flag cannot be cleared, so it is kept).
fn release_rt() {
    // SAFETY: plain syscall wrappers on the calling thread (pid 0) with a
    // valid param.
    unsafe {
        let cur = sched_getscheduler(0);
        if cur < 0 || cur & !SCHED_RESET_ON_FORK == SCHED_OTHER {
            return;
        }
        let p = SchedParam { sched_priority: 0 };
        sched_setscheduler(0, SCHED_OTHER | (cur & SCHED_RESET_ON_FORK), &p);
    }
}

/// Raises the worker after a model (re)load. `first`: say once in the log
/// what we got.
fn raise(shared: &WorkerShared, first: bool) {
    match acquire_rt() {
        Ok(()) => shared.rt.store(true, Ordering::Relaxed),
        Err(e) => {
            shared.rt.store(false, Ordering::Relaxed);
            let boosted = boost_clock();
            if first {
                eprintln!("neural worker: no real-time priority ({e}), running at normal priority");
                if !boosted {
                    eprintln!("neural worker: no CPU boost (utilisation clamp refused)");
                }
            }
        }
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
    let mut yc = YieldCheck::new(Instant::now(), voluntary_switches());
    loop {
        // A worker that is behind never runs dry and never parks; with
        // RLIMIT_RTTIME (rtkit) that ends in SIGKILL. Sleep briefly if it
        // has not blocked since the last check; the chunks it misses
        // meanwhile show up as `late`.
        let now = Instant::now();
        if yc.due(now) {
            if yc.must_yield(voluntary_switches()) {
                thread::sleep(YIELD_SLEEP);
            }
            yc.reset(Instant::now(), voluntary_switches());
        }
        // Test hook: hold everything (commands too).
        #[cfg(test)]
        if shared.stall.load(Ordering::Acquire) {
            thread::park_timeout(PARK);
            continue;
        }
        // Commands are applied between chunks. A load can take far longer
        // than the RT CPU budget (RLIMIT_RTTIME: SIGKILL), so it runs at normal priority
        // and real-time priority is asked for again afterwards.
        let mut applied = false;
        loop {
            match cmds.try_recv() {
                Ok(c) => {
                    if !applied {
                        applied = true;
                        release_rt();
                    }
                    done = apply(c, &mut model, &mut prev, &shared);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }
        if applied && model.is_some() {
            raise(&shared, !prioritized);
            prioritized = true;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtkit_call_arguments() {
        assert_eq!(
            rtkit_args(1234, 1240, 10).join(" "),
            "call --system org.freedesktop.RealtimeKit1 /org/freedesktop/RealtimeKit1 \
             org.freedesktop.RealtimeKit1 MakeThreadRealtimeWithPID ttu 1234 1240 10"
        );
    }

    #[test]
    fn rttime_limit_never_raises_the_hard_limit() {
        assert_eq!(rttime_limit(u64::MAX), RTTIME_US);
        assert_eq!(rttime_limit(RTTIME_US + 1), RTTIME_US);
        assert_eq!(rttime_limit(50_000), 50_000);
    }

    #[test]
    fn yield_check_sleeps_only_without_a_block() {
        let t0 = Instant::now();
        let mut y = YieldCheck::new(t0, 7);
        assert!(!y.due(t0 + YIELD_CHECK / 2));
        let t1 = t0 + YIELD_CHECK;
        assert!(y.due(t1));
        // blocked since the last check: no sleep needed
        assert!(!y.must_yield(8));
        // never blocked (always busy): must sleep
        assert!(y.must_yield(7));
        y.reset(t1, 9);
        assert!(!y.due(t1 + YIELD_CHECK / 2));
        assert!(y.must_yield(9));
        // worst case without a block stays far below the RT time limit
        assert!(2 * YIELD_CHECK.as_micros() + 20_000 < RTTIME_US as u128);
    }

    #[test]
    fn voluntary_switches_count_sleeps() {
        let a = voluntary_switches();
        thread::sleep(YIELD_SLEEP);
        assert!(voluntary_switches() > a);
    }

    #[test]
    fn release_on_a_normal_thread_keeps_it_normal() {
        thread::spawn(|| {
            assert!(!is_rt());
            release_rt();
            assert_eq!(policy(), SCHED_OTHER);
        })
        .join()
        .unwrap();
    }
}
