//! PipeWire engine: mic capture → DSP → virtual microphone (+ monitor).
//!
//! All nodes are streams owned by this process, so PipeWire removes them
//! when the process exits or crashes.

pub mod ffi;
pub mod measure;

use crate::SR;
use crate::dsp::chain::Voice;
use crate::dsp::filters::db_to_lin;
use crate::neural::path::{NeuralPath, margin_for_quantum};
use crate::neural::worker::{NeuralState, Worker};
use crate::params::Params;
use ffi::*;
use std::cell::RefCell;
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

pub const SOURCE_NAME: &str = "safyre_voice";
pub const SOURCE_DESCRIPTION: &str = "Safyre Voice";
const RING: usize = 1 << 14;
/// Tap ring: ~10.9 s at 48 kHz, longer than the calibration recording, so
/// nothing is lost when the window does not repaint (hidden, minimised).
const TAP_RING: usize = 1 << 19;

/// f32 stored in an atomic.
#[derive(Default)]
pub struct Meter(AtomicU32);

impl Meter {
    pub fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Relaxed)
    }
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Relaxed))
    }
}

/// State shared between the audio thread and the UI.
#[derive(Default)]
pub struct Shared {
    params: Mutex<Params>,
    version: AtomicU64,
    pub in_peak: Meter,
    pub out_peak: Meter,
    pub f0_in: Meter,
    pub f0_out: Meter,
    /// Shifter algorithmic latency in samples.
    pub dsp_latency: Meter,
    /// Capture delay reported by PipeWire (device + filters), samples.
    pub capture_delay: AtomicI32,
    /// Frames per cycle seen by the capture stream.
    pub quantum: AtomicU32,
    /// Samples left in the virtual-mic ring after the last read.
    pub ring_fill: AtomicU32,
    pub underruns: AtomicU64,
    pub dropped: AtomicU64,
    pub capture_cycles: AtomicU64,
    pub source_cycles: AtomicU64,
    pub capture_state: AtomicI32,
    pub source_state: AtomicI32,
    pub monitor_state: AtomicI32,
    pub last_error: Mutex<String>,
    /// Copy the dry input to the tap ring (voice calibration).
    pub tap_on: AtomicBool,
    /// The tap ring was full: samples were lost.
    pub tap_overflow: AtomicBool,
    /// Neural output is what's heard (`Meters::neural`).
    pub neural: AtomicBool,
}

impl Shared {
    pub fn set_params(&self, p: &Params) {
        *self.params.lock().unwrap() = p.clone();
        self.version.fetch_add(1, Relaxed);
    }

    pub fn params(&self) -> Params {
        self.params.lock().unwrap().clone()
    }

    /// Ring + DSP + one quantum (the capture device's period; the
    /// triggered virtual mic itself adds none), in milliseconds.
    pub fn latency_ms(&self) -> f32 {
        let q = self.quantum.load(Relaxed) as f32;
        let ring = self.ring_fill.load(Relaxed) as f32;
        (self.dsp_latency.get() + q + ring) / SR * 1000.0
    }
}

struct CapCtx {
    lib: &'static Lib,
    stream: *mut pw_stream,
    voice: Voice,
    shared: Arc<Shared>,
    seen: u64,
    to_source: rtrb::Producer<f32>,
    to_monitor: rtrb::Producer<f32>,
    /// Dry input for the window's voice calibration (while `tap_on`).
    tap: rtrb::Producer<f32>,
    monitor_on: bool,
    monitor_gain: f32,
    monitor_gain_target: f32,
    buf: Vec<f32>,
    /// Copy of the input when PipeWire hands us a misaligned chunk.
    inbuf: Vec<f32>,
    /// The virtual-mic stream, triggered after every capture cycle so it
    /// sends this cycle's output instead of the previous one's (null: the
    /// graph schedules it on its own).
    trigger: *mut pw_stream,
}

struct OutCtx {
    lib: &'static Lib,
    stream: *mut pw_stream,
    from: rtrb::Consumer<f32>,
    shared: Arc<Shared>,
    is_source: bool,
    /// Consecutive reads that left samples queued (virtual mic only).
    residue_cycles: u32,
}

/// The virtual mic is triggered right after each capture cycle, so a read
/// normally empties its ring. Samples still queued after this many reads
/// in a row (left over from start-up or a missed trigger) are pure added
/// latency and are dropped.
const RESIDUE_CYCLES: u32 = 16;

static CAPTURE_EVENTS: pw_stream_events = pw_stream_events {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: Some(on_capture_state),
    control_info: None,
    io_changed: None,
    param_changed: None,
    add_buffer: None,
    remove_buffer: None,
    process: Some(on_capture),
    drained: None,
    command: None,
    trigger_done: None,
};

static OUTPUT_EVENTS: pw_stream_events = pw_stream_events {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: Some(on_output_state),
    control_info: None,
    io_changed: None,
    param_changed: None,
    add_buffer: None,
    remove_buffer: None,
    process: Some(on_output),
    drained: None,
    command: None,
    trigger_done: None,
};

fn note_state(shared: &Shared, slot: &AtomicI32, state: c_int, error: *const c_char) {
    slot.store(state, Relaxed);
    if state == PW_STREAM_STATE_ERROR && !error.is_null() {
        let msg = unsafe { std::ffi::CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned();
        *shared.last_error.lock().unwrap() = msg;
    }
}

// State callbacks run on the main loop while the data thread may hold a
// `&mut` to the same context, so they only touch fields the data thread
// never writes (`shared`, `is_source`), through raw field pointers.

unsafe extern "C" fn on_capture_state(data: *mut c_void, _old: c_int, st: c_int, e: *const c_char) {
    let shared: &Shared = unsafe { &*std::ptr::addr_of!((*(data as *const CapCtx)).shared) };
    note_state(shared, &shared.capture_state, st, e);
}

unsafe extern "C" fn on_output_state(data: *mut c_void, _old: c_int, st: c_int, e: *const c_char) {
    let p = data as *const OutCtx;
    let shared: &Shared = unsafe { &*std::ptr::addr_of!((*p).shared) };
    let slot = if unsafe { std::ptr::addr_of!((*p).is_source).read() } {
        &shared.source_state
    } else {
        &shared.monitor_state
    };
    note_state(shared, slot, st, e);
}

/// First data plane of a dequeued buffer.
unsafe fn plane(b: *mut pw_buffer) -> Option<&'static mut spa_data> {
    unsafe {
        let buf = (*b).buffer;
        if buf.is_null() || (*buf).n_datas == 0 || (*buf).datas.is_null() {
            return None;
        }
        let d = &mut *(*buf).datas;
        if d.data.is_null() || d.chunk.is_null() {
            return None;
        }
        Some(d)
    }
}

unsafe extern "C" fn on_capture(data: *mut c_void) {
    let ctx = unsafe { &mut *(data as *mut CapCtx) };
    if ctx.stream.is_null() {
        return;
    }
    let _ftz = crate::dsp::DenormalGuard::new();
    let b = unsafe { (ctx.lib.pw_stream_dequeue_buffer)(ctx.stream) };
    if !b.is_null() {
        unsafe { capture_buffer(ctx, b) };
    }
    // trigger even without input: the virtual mic then sends silence
    // (underrun) instead of leaving its consumers without a cycle
    if !ctx.trigger.is_null() {
        unsafe { (ctx.lib.pw_stream_trigger_process)(ctx.trigger) };
    }
}

/// Process one dequeued capture buffer and give it back.
unsafe fn capture_buffer(ctx: &mut CapCtx, b: *mut pw_buffer) {
    let lib = ctx.lib;
    if let Some(d) = unsafe { plane(b) } {
        let chunk = unsafe { &*d.chunk };
        let max = d.maxsize as usize;
        let off = (chunk.offset as usize).min(max);
        let size = (chunk.size as usize).min(max - off);
        let n = (size / 4).min(ctx.buf.len());
        let ptr = unsafe { (d.data as *const u8).add(off) };
        if (ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            let input = unsafe { std::slice::from_raw_parts(ptr as *const f32, n) };
            ctx.run(input);
        } else {
            // never build a misaligned &[f32]: copy the bytes (no allocation,
            // `take` leaves an empty Vec behind for the duration)
            let mut tmp = std::mem::take(&mut ctx.inbuf);
            unsafe { std::ptr::copy_nonoverlapping(ptr, tmp.as_mut_ptr() as *mut u8, n * 4) };
            ctx.run(&tmp[..n]);
            ctx.inbuf = tmp;
        }
    }
    let mut t = pw_time::default();
    if unsafe { (lib.pw_stream_get_time_n)(ctx.stream, &mut t, std::mem::size_of::<pw_time>()) }
        == 0
    {
        ctx.shared.capture_delay.store(t.delay as i32, Relaxed);
    }
    unsafe { (lib.pw_stream_queue_buffer)(ctx.stream, b) };
}

impl CapCtx {
    fn run(&mut self, input: &[f32]) {
        let n = input.len();
        let sh = &*self.shared;
        let v = sh.version.load(Relaxed);
        if v != self.seen
            && let Ok(p) = sh.params.try_lock()
        {
            self.voice.set_params(&p);
            self.monitor_on = p.monitor;
            self.monitor_gain_target = db_to_lin(p.monitor_db);
            self.seen = v;
        }
        if sh.tap_on.load(Relaxed) {
            for &s in input {
                if self.tap.push(s).is_err() {
                    sh.tap_overflow.store(true, Relaxed);
                    break;
                }
            }
        }
        let out = &mut self.buf[..n];
        self.voice.process(input, out);
        let mut lost = 0u64;
        for &s in out.iter() {
            if self.to_source.push(s).is_err() {
                lost += 1;
            }
        }
        if self.monitor_on {
            // ~10 ms glide so volume changes don't click
            let k = 1.0 - crate::dsp::filters::coef(SR, 0.01);
            for &s in out.iter() {
                self.monitor_gain += k * (self.monitor_gain_target - self.monitor_gain);
                let _ = self.to_monitor.push(s * self.monitor_gain);
            }
        }
        if lost > 0 {
            sh.dropped.fetch_add(lost, Relaxed);
        }
        let m = self.voice.meters;
        sh.in_peak.set(m.in_peak);
        sh.out_peak.set(m.out_peak);
        sh.f0_in.set(m.f0_in);
        sh.f0_out.set(m.f0_out);
        sh.neural.store(m.neural, Relaxed);
        sh.dsp_latency.set(m.latency);
        sh.quantum.store(n as u32, Relaxed);
        sh.capture_cycles.fetch_add(1, Relaxed);
    }
}

unsafe extern "C" fn on_output(data: *mut c_void) {
    let ctx = unsafe { &mut *(data as *mut OutCtx) };
    if ctx.stream.is_null() {
        return;
    }
    let lib = ctx.lib;
    let b = unsafe { (lib.pw_stream_dequeue_buffer)(ctx.stream) };
    if b.is_null() {
        return;
    }
    if let Some(d) = unsafe { plane(b) }
        && (d.data as usize).is_multiple_of(std::mem::align_of::<f32>())
    {
        let max = d.maxsize as usize / 4;
        let req = unsafe { (*b).requested } as usize;
        let fallback = ctx.shared.quantum.load(Relaxed).max(64) as usize;
        let n = if req > 0 { req } else { fallback }.min(max);
        let out = unsafe { std::slice::from_raw_parts_mut(d.data as *mut f32, n) };
        let sh = &*ctx.shared;
        let mut avail = ctx.from.slots();
        // keep at most ~2.5 quanta queued: drop the oldest beyond that
        if avail > 2 * n + n / 2 {
            let skip = avail - n;
            if let Ok(c) = ctx.from.read_chunk(skip) {
                c.commit_all();
            }
            if ctx.is_source {
                sh.dropped.fetch_add(skip as u64, Relaxed);
            }
            avail = n;
        }
        if ctx.is_source && avail > n {
            ctx.residue_cycles += 1;
            if ctx.residue_cycles >= RESIDUE_CYCLES {
                let skip = avail - n;
                if let Ok(c) = ctx.from.read_chunk(skip) {
                    c.commit_all();
                }
                sh.dropped.fetch_add(skip as u64, Relaxed);
                avail = n;
            }
        } else {
            ctx.residue_cycles = 0;
        }
        let take = avail.min(n);
        if let Ok(c) = ctx.from.read_chunk(take) {
            let (a, bb) = c.as_slices();
            out[..a.len()].copy_from_slice(a);
            out[a.len()..a.len() + bb.len()].copy_from_slice(bb);
            c.commit_all();
        }
        out[take..].fill(0.0);
        if ctx.is_source {
            if take < n && sh.capture_cycles.load(Relaxed) > 0 {
                sh.underruns.fetch_add(1, Relaxed);
            }
            sh.ring_fill.store((avail - take) as u32, Relaxed);
            sh.source_cycles.fetch_add(1, Relaxed);
        }
        let chunk = unsafe { &mut *d.chunk };
        chunk.offset = 0;
        chunk.stride = 4;
        chunk.size = (n * 4) as u32;
    }
    unsafe { (lib.pw_stream_queue_buffer)(ctx.stream, b) };
}

/// Capture stream properties. With an explicit input the stream leaves the
/// link group: WirePlumber ignores link-grouped (filter) streams when it
/// decides to switch Bluetooth headsets (AirPods) to their microphone
/// profile, and the device list never offers our own nodes, so no loop is
/// possible. Following the default source keeps the link group so the
/// session manager can never link the capture to our own virtual mic.
fn capture_props(input: Option<&str>, common: &str, link_group: &str) -> String {
    let route = match input {
        Some(t) => format!("target.object={}", quote(t)),
        None => link_group.to_string(),
    };
    format!(
        "media.type=Audio media.category=Capture node.name=safyre_voice_input \
         node.description={} {route} {common}",
        quote("Safyre Voice input")
    )
}

fn quote(v: &str) -> String {
    format!("\"{}\"", v.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Create and connect a mono F32 stream. Call with the loop locked; set
/// the stream pointer in the callback data before the loop runs callbacks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_stream(
    lib: &'static Lib,
    tl: *mut pw_thread_loop,
    data: *mut c_void,
    name: &str,
    props: &str,
    events: &'static pw_stream_events,
    dir: u32,
    flags: u32,
) -> Result<*mut pw_stream, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let cprops = CString::new(props).map_err(|e| e.to_string())?;
    unsafe {
        let pr = (lib.pw_properties_new_string)(cprops.as_ptr());
        let lp = (lib.pw_thread_loop_get_loop)(tl);
        let s = (lib.pw_stream_new_simple)(lp, cname.as_ptr(), pr, events, data);
        if s.is_null() {
            return Err(format!("cannot create stream {name}"));
        }
        let mut params = [FORMAT_POD.as_ptr() as *const c_void];
        let r = (lib.pw_stream_connect)(s, dir, PW_ID_ANY, flags, params.as_mut_ptr(), 1);
        if r < 0 {
            (lib.pw_stream_destroy)(s);
            return Err(format!("cannot connect stream {name}: {r}"));
        }
        Ok(s)
    }
}

pub(crate) fn quote_value(v: &str) -> String {
    quote(v)
}

/// A connected stream and its callback data. `ctx` comes from
/// `Box::into_raw` and is turned back into a Box only after the stream is
/// destroyed (PipeWire holds the raw pointer until then).
struct Node<T> {
    stream: *mut pw_stream,
    ctx: *mut T,
}

pub struct Engine {
    lib: &'static Lib,
    tl: *mut pw_thread_loop,
    pub shared: Arc<Shared>,
    source: Option<Node<OutCtx>>,
    capture: Option<Node<CapCtx>>,
    monitor: Option<Node<OutCtx>>,
    parked_capture: Option<Box<CapCtx>>,
    parked_monitor: Option<Box<OutCtx>>,
    common: String,
    /// Keeps the session manager from linking our own nodes to each other
    /// (capture following a default source that is our own virtual mic).
    link_group: String,
    /// Requested graph quantum (part of every stream's properties).
    quantum: u32,
    input: Option<String>,
    monitor_target: Option<String>,
    tap: rtrb::Consumer<f32>,
    /// Runs LLVC for the capture `Voice`. The `Voice` (inside the parked or
    /// live `CapCtx`) is built once and kept across capture reconnects, so
    /// one worker serves the engine's whole life.
    worker: Worker,
    neural_on: bool,
    neural_model: String,
    /// Model name of the last load sent to the worker.
    requested: RefCell<Option<String>>,
}

// All PipeWire calls go through the thread-loop lock.
unsafe impl Send for Engine {}

impl Engine {
    /// Start the engine: virtual mic, capture and (if enabled) monitor.
    pub fn start(p: &Params) -> Result<Engine, String> {
        let lib = ffi::lib()?;
        let name = CString::new("safyre-voice").unwrap();
        let tl = unsafe { (lib.pw_thread_loop_new)(name.as_ptr(), std::ptr::null()) };
        if tl.is_null() {
            return Err("pw_thread_loop_new failed".into());
        }
        if unsafe { (lib.pw_thread_loop_start)(tl) } < 0 {
            unsafe { (lib.pw_thread_loop_destroy)(tl) };
            return Err("pw_thread_loop_start failed".into());
        }
        let shared = Arc::new(Shared::default());
        shared.set_params(p);
        let pid = std::process::id();
        let common = format!(
            "node.latency={}/48000 node.group=safyre-voice-{pid} \
             audio.rate=48000 audio.channels=1 audio.position=[MONO]",
            p.quantum
        );
        let link_group = format!("node.link-group=safyre-voice-{pid}");
        let (src_tx, src_rx) = rtrb::RingBuffer::new(RING);
        let (mon_tx, mon_rx) = rtrb::RingBuffer::new(RING);
        let (tap_tx, tap_rx) = rtrb::RingBuffer::new(TAP_RING);
        let (worker, ends) = Worker::spawn();
        let mut voice = Voice::new(SR, p);
        // before any stream exists: the capture callback never sees the
        // path change under it
        voice.attach_neural(NeuralPath::worker(
            ends,
            margin_for_quantum(p.quantum as usize),
        ));
        let mut e = Engine {
            lib,
            tl,
            shared: shared.clone(),
            source: None,
            capture: None,
            monitor: None,
            parked_capture: Some(Box::new(CapCtx {
                lib,
                stream: std::ptr::null_mut(),
                voice,
                shared: shared.clone(),
                seen: u64::MAX,
                to_source: src_tx,
                to_monitor: mon_tx,
                tap: tap_tx,
                monitor_on: false,
                monitor_gain: 0.0,
                monitor_gain_target: 0.0,
                buf: vec![0.0; RING],
                inbuf: vec![0.0; RING],
                trigger: std::ptr::null_mut(),
            })),
            parked_monitor: Some(Box::new(OutCtx {
                lib,
                stream: std::ptr::null_mut(),
                from: mon_rx,
                shared: shared.clone(),
                is_source: false,
                residue_cycles: 0,
            })),
            common,
            link_group,
            quantum: p.quantum,
            input: p.input_device.clone(),
            monitor_target: p.monitor_device.clone(),
            tap: tap_rx,
            worker,
            neural_on: p.neural_on(),
            neural_model: p.neural_model.clone(),
            requested: RefCell::new(None),
        };
        if p.neural_on() {
            e.load_neural(false);
        }
        let source_ctx = Box::new(OutCtx {
            lib,
            stream: std::ptr::null_mut(),
            from: src_rx,
            shared: shared.clone(),
            is_source: true,
            residue_cycles: 0,
        });
        e.lock();
        let r = (|| {
            let props = format!(
                "media.class=Audio/Source node.name={SOURCE_NAME} node.description={} \
                 media.name={} node.virtual=true priority.session=0 priority.driver=0 \
                 device.icon-name=audio-input-microphone {} {}",
                quote(SOURCE_DESCRIPTION),
                quote(SOURCE_DESCRIPTION),
                e.common,
                e.link_group
            );
            e.source = Some(
                e.make(
                    source_ctx,
                    "Safyre Voice",
                    &props,
                    &OUTPUT_EVENTS,
                    SPA_DIRECTION_OUTPUT,
                    PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS | PW_STREAM_FLAG_TRIGGER,
                )
                .map_err(|(_, err)| err)?,
            );
            e.connect_capture()?;
            if p.monitor {
                e.connect_monitor()?;
            }
            Ok::<(), String>(())
        })();
        e.unlock();
        r.map(|_| e)
    }

    fn lock(&self) {
        unsafe { (self.lib.pw_thread_loop_lock)(self.tl) }
    }

    fn unlock(&self) {
        unsafe { (self.lib.pw_thread_loop_unlock)(self.tl) }
    }

    /// Create and connect a stream whose callback data is `ctx`. On failure
    /// the context comes back so it can be parked and reused.
    fn make<T: HasStream>(
        &self,
        ctx: Box<T>,
        name: &str,
        props: &str,
        events: &'static pw_stream_events,
        dir: u32,
        flags: u32,
    ) -> Result<Node<T>, (Box<T>, String)> {
        let raw = Box::into_raw(ctx);
        match create_stream(
            self.lib,
            self.tl,
            raw as *mut c_void,
            name,
            props,
            events,
            dir,
            flags,
        ) {
            Ok(s) => {
                // loop is locked: no callback can run before the stream is set
                unsafe { (*raw).set_stream(s) };
                Ok(Node {
                    stream: s,
                    ctx: raw,
                })
            }
            // create_stream destroyed any half-made stream: nothing refers
            // to the context any more
            Err(e) => Err((unsafe { Box::from_raw(raw) }, e)),
        }
    }

    fn connect_capture(&mut self) -> Result<(), String> {
        let mut ctx = self.parked_capture.take().ok_or("capture busy")?;
        // the source outlives every capture stream (destroyed last)
        ctx.trigger = self
            .source
            .as_ref()
            .map_or(std::ptr::null_mut(), |n| n.stream);
        let props = capture_props(self.input.as_deref(), &self.common, &self.link_group);
        match self.make(
            ctx,
            "Safyre Voice input",
            &props,
            &CAPTURE_EVENTS,
            SPA_DIRECTION_INPUT,
            PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
        ) {
            Ok(n) => {
                self.capture = Some(n);
                Ok(())
            }
            Err((ctx, e)) => {
                self.parked_capture = Some(ctx);
                Err(e)
            }
        }
    }

    fn connect_monitor(&mut self) -> Result<(), String> {
        let ctx = self.parked_monitor.take().ok_or("monitor busy")?;
        let target = match &self.monitor_target {
            Some(t) => format!("target.object={}", quote(t)),
            None => String::new(),
        };
        let props = format!(
            "media.type=Audio media.category=Playback node.name=safyre_voice_monitor \
             node.description={} {target} {} {}",
            quote("Safyre Voice monitor"),
            self.common,
            self.link_group
        );
        match self.make(
            ctx,
            "Safyre Voice monitor",
            &props,
            &OUTPUT_EVENTS,
            SPA_DIRECTION_OUTPUT,
            PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
        ) {
            Ok(n) => {
                self.monitor = Some(n);
                Ok(())
            }
            Err((ctx, e)) => {
                self.parked_monitor = Some(ctx);
                Err(e)
            }
        }
    }

    fn destroy<T: HasStream>(&self, n: Node<T>) -> Box<T> {
        unsafe { (self.lib.pw_stream_destroy)(n.stream) };
        // the stream is gone, so PipeWire no longer holds the pointer
        let mut ctx = unsafe { Box::from_raw(n.ctx) };
        ctx.set_stream(std::ptr::null_mut());
        ctx
    }

    /// Push new settings to the audio thread; reconnects capture/monitor
    /// when their device or the monitor switch changed.
    pub fn update(&mut self, p: &Params) -> Result<(), String> {
        self.shared.set_params(p);
        let model_changed = p.neural_model != self.neural_model;
        let switched_on = p.neural_on() && !self.neural_on;
        self.neural_on = p.neural_on();
        self.neural_model = p.neural_model.clone();
        if p.neural_on() && (model_changed || switched_on) {
            self.load_neural(false);
        }
        let mut r = Ok(());
        self.lock();
        if p.input_device != self.input {
            self.input = p.input_device.clone();
            if let Some(n) = self.capture.take() {
                self.parked_capture = Some(self.destroy(n));
            }
            r = self.connect_capture();
        }
        let want_monitor = p.monitor;
        if p.monitor_device != self.monitor_target || !want_monitor {
            self.monitor_target = p.monitor_device.clone();
            if let Some(n) = self.monitor.take() {
                let mut ctx = self.destroy(n);
                // forget stale monitor audio
                let k = ctx.from.slots();
                if let Ok(c) = ctx.from.read_chunk(k) {
                    c.commit_all();
                }
                self.parked_monitor = Some(ctx);
            }
        }
        if want_monitor && self.monitor.is_none() && r.is_ok() {
            r = self.connect_monitor();
        }
        self.unlock();
        r
    }

    /// The quantum the streams were created with; a different
    /// `Params::quantum` needs a new engine.
    pub fn quantum(&self) -> u32 {
        self.quantum
    }

    /// Start (true) or stop copying the dry microphone signal for
    /// `read_tap`; starting forgets anything left from before.
    pub fn set_tap(&mut self, on: bool) {
        if on {
            let k = self.tap.slots();
            if let Ok(c) = self.tap.read_chunk(k) {
                c.commit_all();
            }
        }
        self.shared.tap_overflow.store(false, Relaxed);
        self.shared.tap_on.store(on, Relaxed);
    }

    /// The tap is recording (false after an engine restart).
    pub fn tap_ok(&self) -> bool {
        self.shared.tap_on.load(Relaxed) && !self.shared.tap_overflow.load(Relaxed)
    }

    /// Tapped samples were lost (the window did not read them in time).
    pub fn tap_overflowed(&self) -> bool {
        self.shared.tap_overflow.load(Relaxed)
    }

    /// Append the tapped input that arrived since the last call.
    pub fn read_tap(&mut self, out: &mut Vec<f32>) {
        let k = self.tap.slots();
        if let Ok(c) = self.tap.read_chunk(k) {
            let (a, b) = c.as_slices();
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            c.commit_all();
        }
    }

    /// Send a load for `neural_model` to the worker unless it is already
    /// loaded or loading (`force`: always). A missing file is only loaded
    /// (to report Missing with its path) when an earlier model is running;
    /// otherwise the state simply stays Missing.
    fn load_neural(&self, force: bool) {
        let name = &self.neural_model;
        let sh = self.worker.shared();
        let mut req = self.requested.borrow_mut();
        let current = req.as_deref() == Some(name.as_str())
            && matches!(sh.state(), NeuralState::Loading | NeuralState::Ready);
        if current && !force {
            return;
        }
        if !crate::neural::model_path(name).exists() && req.is_none() {
            return;
        }
        self.worker.load(name);
        *req = Some(name.clone());
    }

    /// Load the current model again (after a download).
    pub fn reload_neural(&self) {
        self.load_neural(true);
    }

    /// Neural worker status: state, late (starvation) count, real-time
    /// priority, last load error (empty if none).
    pub fn neural_status(&self) -> (NeuralState, u64, bool, String) {
        let sh = self.worker.shared();
        let err = sh.error.lock().unwrap_or_else(|e| e.into_inner()).clone();
        (sh.state(), sh.late.load(Relaxed), sh.rt.load(Relaxed), err)
    }

    /// Audio quantum the neural output margin is sized for: the requested
    /// one, or the larger one the graph actually runs (the path re-primes
    /// with a bigger margin when it sees such blocks).
    pub fn neural_quantum(&self) -> u32 {
        self.worker.shared().margin_quantum.load(Relaxed)
    }

    /// A neural model is installed in the worker or the neural output is
    /// heard: the voice controls do nothing then.
    pub fn neural_in_use(&self) -> bool {
        self.worker.shared().has_model.load(Relaxed) || self.shared.neural.load(Relaxed)
    }

    /// Worst LLVC chunk compute time so far, µs.
    pub fn neural_chunk_us_max(&self) -> u32 {
        self.worker.shared().chunk_us_max.load(Relaxed)
    }

    pub fn source_node_id(&self) -> Option<u32> {
        let n = self.source.as_ref()?;
        self.lock();
        let id = unsafe { (self.lib.pw_stream_get_node_id)(n.stream) };
        self.unlock();
        (id != PW_ID_ANY).then_some(id)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.lock();
        if let Some(n) = self.capture.take() {
            self.destroy(n);
        }
        if let Some(n) = self.monitor.take() {
            self.destroy(n);
        }
        if let Some(n) = self.source.take() {
            self.destroy(n);
        }
        self.unlock();
        unsafe {
            (self.lib.pw_thread_loop_stop)(self.tl);
            (self.lib.pw_thread_loop_destroy)(self.tl);
        }
    }
}

pub(crate) trait HasStream {
    fn set_stream(&mut self, s: *mut pw_stream);
}

impl HasStream for CapCtx {
    fn set_stream(&mut self, s: *mut pw_stream) {
        self.stream = s;
    }
}

impl HasStream for OutCtx {
    fn set_stream(&mut self, s: *mut pw_stream) {
        self.stream = s;
    }
}

#[cfg(test)]
mod tests {
    use super::capture_props;

    const COMMON: &str = "node.latency=128/48000 node.group=safyre-voice-1";
    const GROUP: &str = "node.link-group=safyre-voice-1";

    #[test]
    fn explicit_input_leaves_the_link_group() {
        // WirePlumber only switches a Bluetooth headset to its microphone
        // profile for capture streams without node.link-group
        let p = capture_props(Some("bluez_input.30:7A:D2:74:72:08"), COMMON, GROUP);
        assert!(
            p.contains("target.object=\"bluez_input.30:7A:D2:74:72:08\""),
            "{p}"
        );
        assert!(!p.contains("node.link-group"), "{p}");
        assert!(p.contains("node.group=safyre-voice-1"), "{p}");
    }

    #[test]
    fn default_input_keeps_the_link_group() {
        let p = capture_props(None, COMMON, GROUP);
        assert!(p.contains(GROUP), "{p}");
        assert!(!p.contains("target.object"), "{p}");
    }
}
