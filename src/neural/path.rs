//! The audio-thread side of neural conversion.
//!
//! 48 kHz in → `Down3` → 208-sample chunks → model (inline, or the worker
//! thread over SPSC rings) → `Up3` → 48 kHz out.
//!
//! Output runs on a fixed schedule: output 16 kHz chunk `s` is needed
//! `PRIME` 48 kHz samples after input chunk `s` started, i.e. one chunk
//! (624) plus `MARGIN_MS`. So the delay x→y is always exactly
//! [`NeuralPath::latency_samples`], whatever the backend. If a chunk is not
//! there when needed (worker late) the output decays from its last value to
//! silence over `FADE` samples, `late` is counted once, and the late chunk is
//! discarded when it shows up; the next chunk that arrives in time fades back
//! in. Never the dry input.
//!
//! The audio-thread methods (`process`, `stop`, `ready`, `latency_samples`)
//! are wait-free and allocation-free: ring push/pop, atomics and
//! `Thread::unpark` only.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::Thread;

use super::llvc::{CHUNK, Llvc};
use super::resample::{Down3, RESAMPLE_DELAY_48, Up3};
use super::worker::{Chunk, Model, NeuralState, RING_CHUNKS, WorkerEnds, WorkerShared};

/// Scheduling slack on top of one chunk, for worker compute + wakeup.
pub const MARGIN_MS: f32 = 4.0;
/// Starvation fade-out / fade-in length (2 ms at 48 kHz).
const FADE: u32 = 96;

/// Margin in 48 kHz samples, a multiple of 3 so output stays on the 16 kHz grid.
fn margin48() -> u64 {
    3 * (MARGIN_MS * 16.0).round() as u64
}

enum Backend {
    /// Runs the model synchronously; `out` feeds our own `rx`.
    Inline {
        model: Model,
        out: rtrb::Producer<Chunk>,
    },
    Worker {
        tx: rtrb::Producer<Chunk>,
        thread: Thread,
    },
}

pub struct NeuralPath {
    backend: Backend,
    rx: rtrb::Consumer<Chunk>,
    shared: Arc<WorkerShared>,
    down: Down3,
    up: Up3,
    /// 48 kHz samples before the first output sample (chunk + margin).
    prime: u64,
    /// Bumped by `stop`; high half of every chunk key.
    epoch: u32,
    // Input side.
    inbuf: [f32; CHUNK],
    in_len: usize,
    seq: u32,
    // Output side.
    pos: u64,
    cur: [f32; CHUNK],
    have: bool,
    triple: [f32; 3],
    starving: bool,
    ramp: u32,
    from: f32,
    fade_in: u32,
    last: f32,
}

impl NeuralPath {
    pub fn inline(m: Llvc) -> Self {
        Self::with_model(Model::Llvc(Box::new(m)))
    }

    pub(crate) fn with_model(mut model: Model) -> Self {
        model.reset();
        let (out, rx) = rtrb::RingBuffer::new(RING_CHUNKS);
        let shared = Arc::new(WorkerShared::new(NeuralState::Ready));
        Self::new(Backend::Inline { model, out }, rx, shared)
    }

    pub fn worker(e: WorkerEnds) -> Self {
        let b = Backend::Worker {
            tx: e.tx,
            thread: e.thread,
        };
        Self::new(b, e.rx, e.shared)
    }

    fn new(backend: Backend, rx: rtrb::Consumer<Chunk>, shared: Arc<WorkerShared>) -> Self {
        let mut p = NeuralPath {
            backend,
            rx,
            shared,
            down: Down3::new(),
            up: Up3::new(),
            prime: 3 * CHUNK as u64 + margin48(),
            epoch: 0,
            inbuf: [0.0; CHUNK],
            in_len: 0,
            seq: 0,
            pos: 0,
            cur: [0.0; CHUNK],
            have: false,
            triple: [0.0; 3],
            starving: false,
            ramp: 0,
            from: 0.0,
            fade_in: FADE,
            last: 0.0,
        };
        p.restart();
        p
    }

    /// A model is loaded.
    pub fn ready(&self) -> bool {
        self.shared.state() == NeuralState::Ready
    }

    /// 48 kHz in, 48 kHz out (same length). Returns true when every sample
    /// of `y48` is on the neural schedule; false while priming (then `y48`
    /// is zeros, except a block straddling the end of priming, whose tail
    /// already holds the first neural samples).
    pub fn process(&mut self, x48: &[f32], y48: &mut [f32]) -> bool {
        debug_assert_eq!(x48.len(), y48.len());
        let full = self.pos >= self.prime;
        for (&x, y) in x48.iter().zip(y48.iter_mut()) {
            self.feed(x);
            *y = self.emit();
        }
        full
    }

    /// The caller stopped feeding; the next `process` primes from scratch.
    pub fn stop(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        while self.rx.pop().is_ok() {} // bounded by the ring size
        if let Backend::Inline { model, .. } = &mut self.backend {
            model.reset();
        }
        self.restart();
    }

    /// Delay x→y in 48 kHz samples: one chunk + margin + resampler delay.
    pub fn latency_samples(&self) -> f32 {
        (self.prime + RESAMPLE_DELAY_48 as u64) as f32
    }

    fn restart(&mut self) {
        self.down.reset();
        self.up.reset();
        self.in_len = 0;
        self.seq = 0;
        self.pos = 0;
        self.have = false;
        self.triple = [0.0; 3];
        self.starving = false;
        self.ramp = 0;
        self.fade_in = FADE;
        self.last = 0.0;
        self.shared.need.store(self.key(0), Ordering::Release);
    }

    fn key(&self, seq: u32) -> u64 {
        (self.epoch as u64) << 32 | seq as u64
    }

    /// Key of the last chunk handed to the backend in this generation.
    #[cfg(test)]
    fn sent_key(&self) -> Option<u64> {
        self.seq.checked_sub(1).map(|s| self.key(s))
    }

    fn feed(&mut self, x: f32) {
        let Some(d) = self.down.push(x) else { return };
        self.inbuf[self.in_len] = d;
        self.in_len += 1;
        if self.in_len < CHUNK {
            return;
        }
        self.in_len = 0;
        let key = self.key(self.seq);
        self.seq = self.seq.wrapping_add(1);
        match &mut self.backend {
            Backend::Inline { model, out } => {
                let mut c = Chunk {
                    key,
                    data: [0.0; CHUNK],
                };
                model.process(&self.inbuf, &mut c.data);
                let _ = out.push(c);
            }
            Backend::Worker { tx, thread } => {
                // Full ring: that chunk is lost; the output starves on it.
                let _ = tx.push(Chunk {
                    key,
                    data: self.inbuf,
                });
                thread.unpark();
            }
        }
    }

    fn emit(&mut self) -> f32 {
        if self.pos < self.prime {
            self.pos += 1;
            return 0.0;
        }
        let m = self.pos - self.prime;
        self.pos += 1;
        let ph = (m % 3) as usize;
        if ph == 0 {
            let q = m / 3;
            let j = (q % CHUNK as u64) as usize;
            if j == 0 {
                self.next_chunk((q / CHUNK as u64) as u32);
            }
            let s = if self.have { self.cur[j] } else { 0.0 };
            self.triple = self.up.push(s);
        }
        if self.starving {
            // Linear decay from the last output value; exactly 0 at FADE.
            let v = if self.ramp < FADE {
                self.from * ((FADE - 1 - self.ramp) as f32 / FADE as f32)
            } else {
                0.0
            };
            self.ramp = (self.ramp + 1).min(FADE);
            return v;
        }
        let mut v = self.triple[ph];
        if self.fade_in < FADE {
            self.fade_in += 1;
            v *= self.fade_in as f32 / FADE as f32;
        }
        self.last = v;
        v
    }

    /// Output chunk boundary: take chunk `seq`, or start/continue starving.
    fn next_chunk(&mut self, seq: u32) {
        let key = self.key(seq);
        self.shared.need.store(key, Ordering::Release);
        // Drop stale chunks (late ones we already skipped, older generations).
        while self.rx.peek().is_ok_and(|c| c.key < key) {
            let _ = self.rx.pop();
        }
        if self.rx.peek().is_ok_and(|c| c.key == key) {
            if let Ok(c) = self.rx.pop() {
                self.cur = c.data;
            }
            self.have = true;
            if self.starving {
                self.starving = false;
                self.fade_in = 0;
            }
        } else {
            self.have = false;
            if !self.starving {
                self.starving = true;
                self.ramp = 0;
                self.from = self.last;
                self.shared.late.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::llvc::{self, CHUNK};
    use crate::neural::model_path;
    use crate::neural::resample::{Down3, RESAMPLE_DELAY_48, Up3};
    use crate::neural::worker::Worker;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    const BLOCK: usize = 128;

    fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
        let t = Instant::now();
        while !f() {
            assert!(
                t.elapsed() < Duration::from_secs(10),
                "timed out waiting for {what}"
            );
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Blocks until the worker has handled every chunk sent so far.
    fn catch_up(p: &NeuralPath, sh: &WorkerShared) {
        if let Some(k) = p.sent_key() {
            wait_for("worker", || sh.handled.load(Ordering::Acquire) > k);
        }
    }

    fn ident_worker() -> (Worker, NeuralPath, Arc<WorkerShared>) {
        let (w, e) = Worker::spawn();
        w.load_identity();
        let sh = w.shared();
        wait_for("identity", || sh.state() == NeuralState::Ready);
        (w, NeuralPath::worker(e), sh)
    }

    fn load(name: &str) -> Option<Llvc> {
        let p = model_path(name);
        if !p.exists() {
            eprintln!("skipped: {} missing", p.display());
            return None;
        }
        Some(Llvc::load(&p).unwrap())
    }

    /// Runs `x` through `p` in `BLOCK`-sample blocks, calling `between` after
    /// each block. Returns the output and each block's return value.
    fn run(
        p: &mut NeuralPath,
        x: &[f32],
        mut between: impl FnMut(&NeuralPath),
    ) -> (Vec<f32>, Vec<bool>) {
        let mut y = vec![0.0; x.len()];
        let mut flags = Vec::new();
        for (xb, yb) in x.chunks(BLOCK).zip(y.chunks_mut(BLOCK)) {
            flags.push(p.process(xb, yb));
            between(p);
        }
        (y, flags)
    }

    fn sine(f: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * f * i as f32 / 48_000.0).sin())
            .collect()
    }

    fn sentence() -> Vec<f32> {
        crate::synth::vowel(48_000.0, 120.0, &[700.0, 1220.0, 2600.0], 1.0, 0.5)
    }

    fn prime() -> usize {
        3 * CHUNK + 3 * (MARGIN_MS * 16.0).round() as usize
    }

    /// Max |y[n] - x[n - d]| for n in `from..`.
    fn err_at(x: &[f32], y: &[f32], d: usize, from: usize) -> f32 {
        (from..y.len())
            .map(|n| (y[n] - x[n - d]).abs())
            .fold(0.0, f32::max)
    }

    fn assert_delay(x: &[f32], y: &[f32], lat: usize) {
        let from = lat + 300;
        let (e0, em, ep) = (
            err_at(x, y, lat, from),
            err_at(x, y, lat - 1, from),
            err_at(x, y, lat + 1, from),
        );
        assert!(e0 < 2e-3, "err at latency {lat}: {e0}");
        assert!(
            e0 * 10.0 < em.min(ep),
            "not sharpest at {lat}: {em} {e0} {ep}"
        );
    }

    #[test]
    fn latency_value() {
        let p = NeuralPath::with_model(Model::Identity);
        assert_eq!(p.latency_samples(), (prime() + RESAMPLE_DELAY_48) as f32);
        assert_eq!(p.latency_samples(), 624.0 + 192.0 + 64.0);
    }

    #[test]
    fn identity_delay_equals_latency_inline() {
        let mut p = NeuralPath::with_model(Model::Identity);
        let x = sine(1000.0, 24_000);
        let (y, _) = run(&mut p, &x, |_| {});
        assert_delay(&x, &y, p.latency_samples() as usize);
    }

    #[test]
    fn identity_delay_equals_latency_worker() {
        let (_w, mut p, sh) = ident_worker();
        let x = sine(1000.0, 24_000);
        let (y, _) = run(&mut p, &x, |p| catch_up(p, &sh));
        assert_delay(&x, &y, p.latency_samples() as usize);
        assert_eq!(sh.late.load(Ordering::Relaxed), 0);
    }

    fn check_priming(p: &mut NeuralPath, between: &mut dyn FnMut(&NeuralPath)) -> Vec<f32> {
        let x = sine(440.0, 9600);
        let (y, flags) = run(p, &x, |p| between(p));
        let first = flags.iter().position(|&f| f).expect("never primed");
        assert_eq!(first, prime().div_ceil(BLOCK), "{flags:?}");
        assert!(flags[first..].iter().all(|&f| f));
        assert!(
            y[..first.saturating_sub(1) * BLOCK]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(y[first * BLOCK..].iter().any(|&v| v != 0.0));
        y
    }

    #[test]
    fn priming_returns_false_then_true() {
        let mut p = NeuralPath::with_model(Model::Identity);
        let a = check_priming(&mut p, &mut |_| {});
        p.stop();
        let b = check_priming(&mut p, &mut |_| {});
        assert_eq!(a, b, "stop() must re-prime from scratch");

        let (_w, mut q, sh) = ident_worker();
        let c = check_priming(&mut q, &mut |q| catch_up(q, &sh));
        q.stop();
        let d = check_priming(&mut q, &mut |q| catch_up(q, &sh));
        assert_eq!(a, c);
        assert_eq!(a, d);
        assert_eq!(sh.late.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn inline_matches_model() {
        let (Some(a), Some(mut b)) = (load("llvc"), load("llvc")) else {
            return;
        };
        let x = sentence();
        let mut p = NeuralPath::inline(a);
        let (y, _) = run(&mut p, &x, |_| {});

        let mut down = Down3::new();
        let d: Vec<f32> = x.iter().filter_map(|&v| down.push(v)).collect();
        let z = llvc::convert(&mut b, &d);
        let mut up = Up3::new();
        let r: Vec<f32> = z.iter().flat_map(|&v| up.push(v)).collect();

        let shift = p.latency_samples() as usize - RESAMPLE_DELAY_48;
        assert!(y[..shift].iter().all(|&v| v == 0.0));
        let worst = (shift..y.len())
            .map(|n| (y[n] - r[n - shift]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "max diff {worst}");
        assert!(r.iter().any(|v| v.abs() > 1e-3), "model output silent");
    }

    #[test]
    fn worker_matches_inline() {
        let Some(a) = load("llvc") else { return };
        let x = sentence();
        let mut pi = NeuralPath::inline(a);
        let (yi, _) = run(&mut pi, &x, |_| {});

        let (w, e) = Worker::spawn();
        let sh = w.shared();
        w.load("llvc");
        wait_for("llvc", || sh.state() == NeuralState::Ready);
        let mut pw = NeuralPath::worker(e);
        let (yw, _) = run(&mut pw, &x, |p| catch_up(p, &sh));
        assert_eq!(pi.latency_samples(), pw.latency_samples());
        let from = pw.latency_samples() as usize;
        let worst = (from..x.len())
            .map(|n| (yi[n] - yw[n]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "max diff {worst}");
        assert_eq!(sh.late.load(Ordering::Relaxed), 0);
        assert!(sh.chunk_us_max.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn starvation_fades_to_silence() {
        let (_w, mut p, sh) = ident_worker();
        let x = sine(200.0, 48_000);
        let lat = p.latency_samples() as usize;
        let mut y = vec![0.0; x.len()];
        let blocks: Vec<_> = (0..x.len()).step_by(BLOCK).collect();
        let mut i = 0;
        // Steady state.
        while blocks[i] < 14_400 {
            let s = blocks[i];
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            catch_up(&p, &sh);
            i += 1;
        }
        // Stall until the output has run dry and stayed silent a while.
        sh.stall.store(true, Ordering::Release);
        let stall_from = blocks[i];
        let mut late_at = None;
        while late_at.is_none_or(|l| blocks[i] < l + 4800) {
            let s = blocks[i];
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            if late_at.is_none() && sh.late.load(Ordering::Relaxed) == 1 {
                late_at = Some(s);
            }
            i += 1;
        }
        let late_block = late_at.unwrap();
        // Starvation starts on a chunk boundary of the output schedule.
        let b = (late_block..late_block + BLOCK)
            .find(|n| (n - prime()).is_multiple_of(3 * CHUNK))
            .expect("boundary");
        assert!(b > stall_from);
        let last = y[b - 1];
        assert!(last != 0.0);
        let fade_end = b + 96;
        for (n, &v) in y.iter().enumerate().take(fade_end).skip(b) {
            assert!(
                v.abs() <= last.abs() && v.signum() * last.signum() >= 0.0,
                "fade {n}"
            );
        }
        assert!(y[fade_end - 2] != 0.0, "fade too short");
        let stalled_end = blocks[i];
        assert!(
            y[fade_end - 1..stalled_end].iter().all(|&v| v == 0.0),
            "not silent"
        );
        // Never the dry input.
        assert!((b..stalled_end).all(|n| y[n] == 0.0 || y[n] != x[n]));

        // Resume: fades back in, one event in total.
        sh.stall.store(false, Ordering::Release);
        while i < blocks.len() {
            let s = blocks[i];
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            catch_up(&p, &sh);
            i += 1;
        }
        assert_eq!(sh.late.load(Ordering::Relaxed), 1);
        let back = (stalled_end..x.len())
            .find(|&n| y[n] != 0.0)
            .expect("never resumed");
        assert!(
            (back - prime()).is_multiple_of(3 * CHUNK),
            "resume off a chunk boundary"
        );
        assert!(y[back].abs() < 0.05, "no fade-in: {}", y[back]);
        assert!(back < stalled_end + 3 * 3 * CHUNK, "slow resume");
        let from = back + 96 + 200;
        assert!(err_at(&x, &y[..from + 4800], lat, from) < 2e-3);
    }

    #[test]
    fn swap_model_keeps_flowing() {
        if load("llvc").is_none() || load("llvc_nc").is_none() {
            return;
        }
        let (w, e) = Worker::spawn();
        let sh = w.shared();
        w.load("llvc");
        wait_for("llvc", || sh.state() == NeuralState::Ready);
        let mut p = NeuralPath::worker(e);
        let x = crate::synth::vowel(48_000.0, 120.0, &[700.0, 1220.0, 2600.0], 3.0, 0.5);
        let mut y = vec![0.0; x.len()];
        let mut s = 0;
        while s < 19_200 {
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            catch_up(&p, &sh);
            s += BLOCK;
        }
        w.load("llvc_nc");
        let mut worst = Duration::ZERO;
        // Real-time pacing while the worker is busy loading.
        while sh.state() != NeuralState::Ready {
            assert!(s + BLOCK <= x.len(), "load took too long");
            let t = Instant::now();
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            worst = worst.max(t.elapsed());
            s += BLOCK;
            std::thread::sleep(Duration::from_micros(2667));
        }
        let ready_at = s;
        while s + BLOCK <= x.len() {
            let t = Instant::now();
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            worst = worst.max(t.elapsed());
            catch_up(&p, &sh);
            s += BLOCK;
        }
        assert!(
            worst < Duration::from_millis(1),
            "process blocked {worst:?}"
        );
        // Output is flowing again within 50 ms of the new model being ready
        // (and stays flowing).
        let tail = &y[ready_at + 2400..s];
        let silent_run = tail
            .split(|v| *v != 0.0)
            .map(|r| r.len())
            .max()
            .unwrap_or(0);
        assert!(
            silent_run < 96,
            "output stopped after swap ({silent_run} zero samples)"
        );
    }

    #[test]
    fn missing_model_state() {
        let (w, e) = Worker::spawn();
        let sh = w.shared();
        let p = NeuralPath::worker(e);
        w.load("nope");
        wait_for("load", || sh.state() != NeuralState::Loading);
        assert!(matches!(
            sh.state(),
            NeuralState::Missing | NeuralState::Error
        ));
        assert!(!p.ready());
        assert!(!sh.error.lock().unwrap().is_empty());
    }

    #[test]
    fn worker_process_does_not_allocate() {
        let (_w, mut p, sh) = ident_worker();
        let x = sine(300.0, 9600);
        let mut y = [0.0f32; BLOCK];
        for b in x.chunks(BLOCK).take(10) {
            p.process(b, &mut y);
            catch_up(&p, &sh);
        }
        let before = crate::neural::test_alloc::count();
        for b in x.chunks(BLOCK).skip(10) {
            p.process(b, &mut y);
        }
        sh.stall.store(true, Ordering::Release);
        for b in x.chunks(BLOCK) {
            p.process(b, &mut y); // includes starvation
        }
        p.stop();
        for b in x.chunks(BLOCK) {
            p.process(b, &mut y);
        }
        assert_eq!(crate::neural::test_alloc::count() - before, 0);
        assert!(p.ready());
    }
}
