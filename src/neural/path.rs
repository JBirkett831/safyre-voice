//! The audio-thread side of neural conversion.
//!
//! 48 kHz in → `Down3` → 208-sample chunks → model (inline, or the worker
//! thread over SPSC rings) → `Up3` → 48 kHz out.
//!
//! **Fixed schedule, no re-prime after starvation.** Output 16 kHz chunk `s`
//! is needed `624 + margin` 48 kHz samples after input chunk `s` started
//! (margin from [`margin_for_quantum`]), so the delay x→y is always exactly
//! [`NeuralPath::latency_samples`], for both backends and across starvation.
//! If a chunk is not there when needed (worker late) the output decays from
//! its last value to exactly 0 over `FADE` samples, `late` is counted once
//! per event (not while a model load is pending), and the late chunk is
//! discarded when it shows up (the worker resets the model across the gap).
//! The first later chunk that is on time fades back in over `FADE` samples.
//! The schedule itself never shifts, so "re-priming" after a starvation is
//! simply waiting for the next on-time chunk; only `stop()` primes from
//! scratch. Never the dry input.
//!
//! The margin covers one audio quantum. If a block arrives that is larger
//! than the quantum the margin was sized for (the graph runs a bigger
//! quantum than requested; callers that split a callback announce its full
//! length with [`NeuralPath::cover`]), the margin grows to fit it and the path
//! re-primes (the caller's previous source covers meanwhile); the new
//! quantum is published in `WorkerShared::margin_quantum`.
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

/// Worker compute + wakeup slack, the part of the margin that does not
/// depend on the audio quantum. 8 ms: the smallest value with no late
/// chunk in 10-minute runs under a full compile load with the worker
/// real-time via rtkit (6 ms had one; docs/results.md "Neural mode").
pub const MARGIN_MS: f32 = 8.0;
/// Starvation fade-out / fade-in length (2 ms at 48 kHz).
const FADE: u32 = 96;

/// Output margin (48 kHz samples) for an audio quantum: the callback
/// completes a chunk and consumes output within one call, so the worker only
/// gets whole quanta; add one quantum to the compute slack.
pub fn margin_for_quantum(quantum: usize) -> usize {
    quantum + SLACK
}

/// [`MARGIN_MS`] in 48 kHz samples.
const SLACK: usize = (MARGIN_MS * 48.0) as usize;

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
    /// Largest block the margin covers (margin − compute slack).
    quantum: usize,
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
    /// Runs `m` synchronously; `margin` in 48 kHz samples (see
    /// [`margin_for_quantum`]). Same schedule as the worker backend.
    pub fn inline(m: Llvc, margin: usize) -> Self {
        Self::with_model(Model::Llvc(Box::new(m)), margin)
    }

    pub(crate) fn with_model(mut model: Model, margin: usize) -> Self {
        model.reset();
        let (out, rx) = rtrb::RingBuffer::new(RING_CHUNKS);
        let shared = Arc::new(WorkerShared::new(NeuralState::Ready));
        shared.has_model.store(true, Ordering::Release);
        Self::new(Backend::Inline { model, out }, rx, shared, margin)
    }

    /// Talks to the worker thread; `margin` in 48 kHz samples.
    pub fn worker(e: WorkerEnds, margin: usize) -> Self {
        let b = Backend::Worker {
            tx: e.tx,
            thread: e.thread,
        };
        Self::new(b, e.rx, e.shared, margin)
    }

    fn new(
        backend: Backend,
        rx: rtrb::Consumer<Chunk>,
        shared: Arc<WorkerShared>,
        margin: usize,
    ) -> Self {
        let mut p = NeuralPath {
            backend,
            rx,
            shared,
            down: Down3::new(),
            up: Up3::new(),
            prime: (3 * CHUNK + margin) as u64,
            quantum: margin.saturating_sub(SLACK),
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
        p.shared
            .margin_quantum
            .store(p.quantum as u32, Ordering::Relaxed);
        p.restart();
        p
    }

    /// A usable model is installed (a failed swap keeps the old one).
    pub fn ready(&self) -> bool {
        self.shared.has_model.load(Ordering::Acquire)
    }

    /// A model load or swap is pending (or the worker is catching up after
    /// one): the output would be a silent gap. Wait-free.
    pub fn loading(&self) -> bool {
        self.shared.loading.load(Ordering::Acquire)
    }

    /// 48 kHz in, 48 kHz out (same length). Returns true when every sample
    /// of `y48` is neural-path output (including faded silence while
    /// starving); false while priming. A false block is all zeros, except
    /// the one block straddling the end of priming: it returns false but its
    /// tail already holds the first neural samples (priming ends at an exact
    /// sample, not a block edge, to keep the latency exact). Callers keep
    /// their previous source for any block that returned false.
    pub fn process(&mut self, x48: &[f32], y48: &mut [f32]) -> bool {
        debug_assert_eq!(x48.len(), y48.len());
        self.cover(x48.len());
        let full = self.pos >= self.prime;
        for (&x, y) in x48.iter().zip(y48.iter_mut()) {
            self.feed(x);
            *y = self.emit();
        }
        full
    }

    /// The audio callback is `frames` long. A caller that splits a callback
    /// into smaller `process` calls must say so first: the worker only runs
    /// between callbacks, so the margin has to cover the whole callback.
    /// A bigger quantum than the margin covers would starve every chunk:
    /// grow the margin and prime again (field writes only, wait-free).
    pub fn cover(&mut self, frames: usize) {
        if frames > self.quantum {
            self.quantum = frames;
            self.prime = (3 * CHUNK + margin_for_quantum(self.quantum)) as u64;
            self.shared
                .margin_quantum
                .store(self.quantum as u32, Ordering::Relaxed);
            self.stop();
        }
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
    pub(crate) fn sent_key(&self) -> Option<u64> {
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
        // Read before peeking: if no load is pending now, a chunk the worker
        // pushed before clearing the flag is visible to the peek below.
        let loading = self.shared.loading.load(Ordering::Acquire);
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
                // A model swap is not lateness.
                if !loading {
                    self.shared.late.fetch_add(1, Ordering::Relaxed);
                }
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
    /// Margin used by the tests (`margin_for_quantum(BLOCK)`).
    const M: usize = BLOCK + 384;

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
        (w, NeuralPath::worker(e, M), sh)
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
        3 * CHUNK + M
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
        let p = NeuralPath::with_model(Model::Identity, M);
        assert_eq!(p.latency_samples(), (prime() + RESAMPLE_DELAY_48) as f32);
        assert_eq!(p.latency_samples(), 624.0 + 512.0 + 64.0);
        assert_eq!(M, margin_for_quantum(BLOCK));
        // MARGIN_MS 8 = 384 samples on top of one quantum
        assert_eq!(margin_for_quantum(128), 128 + 384);
        assert_eq!(margin_for_quantum(1024), 1024 + 384);
    }

    /// Exact delay for margins that are not multiples of 3 too (all cover
    /// BLOCK, so none re-primes).
    #[test]
    fn identity_delay_equals_latency_any_margin() {
        for m in [M, M + 101, M + 192, 1216] {
            let mut p = NeuralPath::with_model(Model::Identity, m);
            assert_eq!(p.latency_samples(), (624 + m + RESAMPLE_DELAY_48) as f32);
            let x = sine(1000.0, 24_000);
            let (y, _) = run(&mut p, &x, |_| {});
            assert_delay(&x, &y, p.latency_samples() as usize);
        }
    }

    /// Blocks bigger than the quantum the margin was sized for: the path
    /// grows its margin, re-primes, then runs on time at the new margin.
    #[test]
    fn larger_quantum_grows_margin_and_reprimes() {
        const BIG: usize = 1024;
        let x = sine(1000.0, 48_000);
        let check = |p: &mut NeuralPath, sh: &WorkerShared, worker: bool| {
            assert_eq!(sh.margin_quantum.load(Ordering::Relaxed), BLOCK as u32);
            let mut y = vec![0.0; x.len()];
            let mut flags = Vec::new();
            for (xb, yb) in x.chunks(BIG).zip(y.chunks_mut(BIG)) {
                flags.push(p.process(xb, yb));
                if worker {
                    catch_up(p, sh);
                }
            }
            let lat = (3 * CHUNK + margin_for_quantum(BIG) + RESAMPLE_DELAY_48) as f32;
            assert_eq!(p.latency_samples(), lat);
            assert_eq!(sh.margin_quantum.load(Ordering::Relaxed), BIG as u32);
            // primed from scratch at the first big block
            let first = flags.iter().position(|&f| f).expect("never primed");
            assert_eq!(first, (3 * CHUNK + margin_for_quantum(BIG)).div_ceil(BIG));
            assert!(flags[first..].iter().all(|&f| f));
            assert_delay(&x, &y, lat as usize);
            assert_eq!(sh.late.load(Ordering::Relaxed), 0);
        };
        let mut p = NeuralPath::with_model(Model::Identity, M);
        let sh = p.shared.clone();
        check(&mut p, &sh, false);
        // worker: at the old margin every chunk would be due before the
        // worker could see it
        let (_w, mut q, sh) = ident_worker();
        check(&mut q, &sh, true);
        // smaller blocks again: the margin stays
        let mut y = vec![0.0; BLOCK];
        q.process(&x[..BLOCK], &mut y);
        assert_eq!(sh.margin_quantum.load(Ordering::Relaxed), BIG as u32);
    }

    #[test]
    fn identity_delay_equals_latency_inline() {
        let mut p = NeuralPath::with_model(Model::Identity, M);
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
        let mut p = NeuralPath::with_model(Model::Identity, M);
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
        let mut p = NeuralPath::inline(a, M);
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
        let mut pi = NeuralPath::inline(a, M);
        let (yi, _) = run(&mut pi, &x, |_| {});

        let (w, e) = Worker::spawn();
        let sh = w.shared();
        w.load("llvc");
        wait_for("llvc", || sh.state() == NeuralState::Ready);
        let mut pw = NeuralPath::worker(e, M);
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
        let mut p = NeuralPath::worker(e, M);
        let x = crate::synth::vowel(48_000.0, 120.0, &[700.0, 1220.0, 2600.0], 3.0, 0.5);
        let mut y = vec![0.0; x.len()];
        let mut s = 0;
        while s < 19_200 {
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            catch_up(&p, &sh);
            s += BLOCK;
        }
        w.load("llvc_nc");
        let mut times = Vec::new();
        // Real-time pacing while the worker is busy loading.
        while sh.state() != NeuralState::Ready {
            assert!(s + BLOCK <= x.len(), "load took too long");
            let t = Instant::now();
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            times.push(t.elapsed());
            s += BLOCK;
            std::thread::sleep(Duration::from_micros(2667));
        }
        let ready_at = s;
        while s + BLOCK <= x.len() {
            let t = Instant::now();
            p.process(&x[s..s + BLOCK], &mut y[s..s + BLOCK]);
            times.push(t.elapsed());
            catch_up(&p, &sh);
            s += BLOCK;
        }
        // The audio side never waits on the swap. Wall-clock on a normally
        // scheduled test thread: judge the median, allow one preemption.
        times.sort();
        let (median, worst) = (times[times.len() / 2], *times.last().unwrap());
        let slow = times
            .iter()
            .filter(|&&d| d > Duration::from_millis(1))
            .count();
        eprintln!("process: median {median:?}, worst {worst:?}, {slow} > 1 ms");
        assert!(median < Duration::from_micros(200), "median {median:?}");
        assert!(slow <= 1, "{slow} calls > 1 ms (worst {worst:?})");
        assert_eq!(sh.late.load(Ordering::Relaxed), 0, "a swap is not lateness");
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

    /// Feeds `n` blocks of a 1 kHz sine with catch-up; returns (x, y).
    fn flow(p: &mut NeuralPath, sh: &WorkerShared, n: usize) -> (Vec<f32>, Vec<f32>) {
        let x = sine(1000.0, n * BLOCK);
        let (y, _) = run(p, &x, |p| catch_up(p, sh));
        (x, y)
    }

    #[test]
    fn failed_swap_keeps_old_model() {
        let (w, mut p, sh) = ident_worker();
        flow(&mut p, &sh, 40);
        w.load("nope");
        wait_for("load", || sh.state() != NeuralState::Loading);
        assert_eq!(sh.state(), NeuralState::Missing);
        assert!(!sh.error.lock().unwrap().is_empty());
        assert!(p.ready(), "old model must keep running");
        p.stop();
        let (x, y) = flow(&mut p, &sh, 100);
        assert_delay(&x, &y, p.latency_samples() as usize);
        assert_eq!(sh.late.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn back_to_back_loads_end_in_latest_state() {
        let (w, e) = Worker::spawn();
        let sh = w.shared();
        let p = NeuralPath::worker(e, M);
        // Identity then a missing file: ends Missing, identity still usable.
        w.load_identity();
        w.load("nope");
        assert_eq!(sh.state(), NeuralState::Loading);
        wait_for("loads", || sh.state() != NeuralState::Loading);
        assert_eq!(sh.state(), NeuralState::Missing);
        assert!(p.ready());

        // Missing file then identity: never reports the first result.
        let (w, e) = Worker::spawn();
        let sh = w.shared();
        let p = NeuralPath::worker(e, M);
        w.load("nope");
        w.load_identity();
        wait_for("loads", || sh.state() != NeuralState::Loading);
        assert_eq!(sh.state(), NeuralState::Ready);
        assert!(p.ready());
        assert!(sh.error.lock().unwrap().is_empty());
    }

    #[test]
    fn swap_gap_is_not_late() {
        let (w, mut p, sh) = ident_worker();
        flow(&mut p, &sh, 40);
        // The stall hook also holds commands: the load stays pending.
        sh.stall.store(true, Ordering::Release);
        w.load_identity();
        let x = sine(1000.0, 40 * BLOCK);
        let mut y = vec![0.0; BLOCK];
        let mut silent = false;
        for b in x.chunks(BLOCK) {
            p.process(b, &mut y);
            silent |= y.iter().all(|&v| v == 0.0);
        }
        assert!(silent, "the load gap should starve");
        sh.stall.store(false, Ordering::Release);
        wait_for("swap", || sh.state() == NeuralState::Ready);
        let (x, y) = flow(&mut p, &sh, 60);
        assert_delay(&x[..], &y[..], p.latency_samples() as usize);
        assert_eq!(sh.late.load(Ordering::Relaxed), 0, "swap counted as late");
        // A real stall afterwards still counts.
        sh.stall.store(true, Ordering::Release);
        let mut yb = [0.0f32; BLOCK];
        for b in x.chunks(BLOCK) {
            p.process(b, &mut yb);
        }
        assert_eq!(sh.late.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn gap_resets_model() {
        let (_w, mut p, sh) = ident_worker();
        flow(&mut p, &sh, 40);
        let base = sh.resets.load(Ordering::Acquire);
        flow(&mut p, &sh, 40);
        assert_eq!(
            sh.resets.load(Ordering::Acquire),
            base,
            "reset without a gap"
        );
        // Stall long enough for the reader to skip chunks.
        sh.stall.store(true, Ordering::Release);
        let x = sine(1000.0, 40 * BLOCK);
        let mut y = vec![0.0; BLOCK];
        for b in x.chunks(BLOCK) {
            p.process(b, &mut y);
        }
        sh.stall.store(false, Ordering::Release);
        flow(&mut p, &sh, 40);
        assert!(
            sh.resets.load(Ordering::Acquire) > base,
            "no reset after a gap"
        );
        assert_eq!(sh.late.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn missing_model_state() {
        let (w, e) = Worker::spawn();
        let sh = w.shared();
        let p = NeuralPath::worker(e, M);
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
