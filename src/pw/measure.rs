//! End-to-end latency measurement through the real PipeWire graph.
//!
//! A temporary virtual source ("sv_latency_test_src", priority 0, owned by
//! this process) plays test bursts; the engine captures it, processes and
//! publishes the virtual mic; a recorder stream captures the virtual mic.
//! The time between a burst crossing the threshold in the test source and
//! in the recording is the in-graph latency. Nothing persists afterwards.

use super::ffi::*;
use super::{Engine, create_stream, quote_value};
use crate::SR;
use crate::neural::worker::NeuralState;
use crate::params::Params;
use crate::synth;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TEST_SRC: &str = "sv_latency_test_src";
const THRESH: f32 = 0.08;
const PERIOD: usize = 24000;

struct Common {
    lib: &'static Lib,
    stream: *mut pw_stream,
    t0: Instant,
    /// 0 = noise bursts, 1 = vowel bursts
    kind: Arc<AtomicU32>,
    events: Arc<Mutex<Vec<f64>>>,
}

struct Emitter {
    c: Common,
    pos: usize,
    vowel: Vec<f32>,
    long_vowel: Vec<f32>,
    noise: crate::dsp::noise::Noise,
    armed: bool,
    /// speech stimulus (kind 3): played once, 1 s after the phase starts
    stim: Vec<f32>,
    stim_start: Option<usize>,
    /// time (f64 bits, seconds since t0) the stimulus' first sample is queued
    stim_t: Arc<AtomicU64>,
}

struct Recorder {
    c: Common,
    peak: Arc<AtomicU32>,
    armed: bool,
    quiet: usize,
    /// raw capture (kind 3 only), preallocated so the callback never allocates
    rec: Vec<f32>,
    rec_on: Arc<AtomicBool>,
    rec_t0: Arc<AtomicU64>,
}

static EMIT_EVENTS: pw_stream_events = pw_stream_events {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: None,
    control_info: None,
    io_changed: None,
    param_changed: None,
    add_buffer: None,
    remove_buffer: None,
    process: Some(on_emit),
    drained: None,
    command: None,
    trigger_done: None,
};

static RECORD_EVENTS: pw_stream_events = pw_stream_events {
    process: Some(on_record),
    ..EMIT_EVENTS
};

fn now_s(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64()
}

unsafe extern "C" fn on_emit(data: *mut c_void) {
    let e = unsafe { &mut *(data as *mut Emitter) };
    if e.c.stream.is_null() {
        return;
    }
    let lib = e.c.lib;
    let b = unsafe { (lib.pw_stream_dequeue_buffer)(e.c.stream) };
    if b.is_null() {
        return;
    }
    let t = now_s(e.c.t0);
    unsafe {
        let buf = (*b).buffer;
        if !buf.is_null() && (*buf).n_datas > 0 {
            let d = &mut *(*buf).datas;
            if !d.data.is_null() && !d.chunk.is_null() && (d.data as usize).is_multiple_of(4) {
                let max = d.maxsize as usize / 4;
                let req = (*b).requested as usize;
                let n = if req > 0 { req } else { 128 }.min(max);
                let out = std::slice::from_raw_parts_mut(d.data as *mut f32, n);
                let kind = e.c.kind.load(Relaxed);
                for (i, o) in out.iter_mut().enumerate() {
                    let ph = e.pos % PERIOD;
                    let s = if kind == 0 {
                        if ph < 2400 {
                            0.4 * e.noise.sample()
                        } else {
                            0.0
                        }
                    } else if kind == 3 {
                        if e.stim_start.is_none() {
                            e.stim_start = Some(e.pos + SR as usize);
                            let ts = t + i as f64 / SR as f64 + 1.0;
                            e.stim_t.store(ts.to_bits(), Relaxed);
                        }
                        e.pos
                            .checked_sub(e.stim_start.unwrap())
                            .and_then(|k| e.stim.get(k))
                            .copied()
                            .unwrap_or(0.0)
                    } else if kind == 1 {
                        e.vowel.get(ph).copied().unwrap_or(0.0)
                    } else {
                        // steady vowel, quiet for 150 ms then a level step:
                        // the step travels through established voiced grains
                        let v = e.long_vowel.get(ph).copied().unwrap_or(0.0);
                        if ph < 7200 { v * 0.04 } else { v }
                    };
                    if ph == 0 {
                        e.armed = true;
                    }
                    if e.armed && s.abs() > THRESH {
                        e.armed = false;
                        if let Ok(mut v) = e.c.events.try_lock() {
                            v.push(t + i as f64 / SR as f64);
                        }
                    }
                    *o = s;
                    e.pos += 1;
                }
                let ch = &mut *d.chunk;
                ch.offset = 0;
                ch.stride = 4;
                ch.size = (n * 4) as u32;
            }
        }
        (lib.pw_stream_queue_buffer)(e.c.stream, b);
    }
}

unsafe extern "C" fn on_record(data: *mut c_void) {
    let r = unsafe { &mut *(data as *mut Recorder) };
    if r.c.stream.is_null() {
        return;
    }
    let lib = r.c.lib;
    let b = unsafe { (lib.pw_stream_dequeue_buffer)(r.c.stream) };
    if b.is_null() {
        return;
    }
    let t = now_s(r.c.t0);
    unsafe {
        let buf = (*b).buffer;
        if !buf.is_null() && (*buf).n_datas > 0 {
            let d = &*(*buf).datas;
            if !d.data.is_null() && !d.chunk.is_null() {
                let ch = &*d.chunk;
                let off = (ch.offset as usize).min(d.maxsize as usize);
                let n = (ch.size as usize).min(d.maxsize as usize - off) / 4;
                let ptr = (d.data as *const u8).add(off);
                // a misaligned chunk is skipped (diagnostic tool only)
                let x: &[f32] = if (ptr as usize).is_multiple_of(4) {
                    std::slice::from_raw_parts(ptr as *const f32, n)
                } else {
                    &[]
                };
                if r.rec_on.load(Relaxed) {
                    if r.rec.is_empty() {
                        r.rec_t0.store(t.to_bits(), Relaxed);
                    }
                    let room = r.rec.capacity() - r.rec.len();
                    r.rec.extend_from_slice(&x[..x.len().min(room)]);
                }
                let pk = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let old = f32::from_bits(r.peak.load(Relaxed));
                r.peak.store(pk.max(old).to_bits(), Relaxed);
                for (i, &s) in x.iter().enumerate() {
                    if s.abs() < 0.04 {
                        r.quiet += 1;
                        if r.quiet > 4800 {
                            r.armed = true;
                        }
                    } else {
                        r.quiet = 0;
                    }
                    if r.armed && s.abs() > THRESH {
                        r.armed = false;
                        if let Ok(mut v) = r.c.events.try_lock() {
                            v.push(t + i as f64 / SR as f64);
                        }
                    }
                }
            }
        }
        (lib.pw_stream_queue_buffer)(r.c.stream, b);
    }
}

/// Delay in ms of `a` (recording) relative to `b` (stimulus): the lag in
/// 0..=`max_ms` maximising the cross-correlation of their 1 ms RMS envelopes.
pub fn envelope_lag(a: &[f32], b: &[f32], sr: f32, max_ms: f32) -> f32 {
    let w = ((sr / 1000.0) as usize).max(1);
    let env = |x: &[f32]| -> Vec<f32> {
        x.chunks_exact(w)
            .map(|c| (c.iter().map(|v| v * v).sum::<f32>() / w as f32).sqrt())
            .collect()
    };
    let (ea, eb) = (env(a), env(b));
    let mut best = (f32::MIN, 0usize);
    for lag in 0..=(max_ms as usize) {
        let c: f32 = ea.iter().skip(lag).zip(&eb).map(|(x, y)| x * y).sum();
        if c > best.0 {
            best = (c, lag);
        }
    }
    best.1 as f32 * w as f32 * 1000.0 / sr
}

/// Why `--measure-latency --set neural=true` reports no number.
fn neural_not_heard(state: NeuralState, err: &str, model: &str) -> String {
    let why = match state {
        NeuralState::Missing | NeuralState::Error => format!(
            "the neural model '{model}' is not loaded ({}); download it with \
             `safyre-voice --fetch-model {model}`",
            if err.is_empty() { "not found" } else { err }
        ),
        NeuralState::Loading => "the neural model was still loading".into(),
        NeuralState::Ready => "the neural output was not heard for the whole stimulus".into(),
    };
    format!("no neural latency measured: {why}")
}

/// Run the measurement and print a report. Uses `p` for the voice settings.
pub fn run(p: &Params, stimulus: Option<&Path>) -> Result<(), String> {
    let stim = if p.neural_on() {
        let f = stimulus.ok_or(
            "the neural voice is measured on speech: pass --stimulus FILE.wav (a sentence; \
             `scripts/fetch-corpus.sh` downloads a corpus)",
        )?;
        Some(crate::wav::read_mono(f, SR as u32)?)
    } else {
        None
    };
    let lib = super::ffi::lib()?;
    let name = CString::new("safyre-voice-latency").unwrap();
    let tl = unsafe { (lib.pw_thread_loop_new)(name.as_ptr(), std::ptr::null()) };
    if tl.is_null() {
        return Err("pw_thread_loop_new failed".into());
    }
    unsafe { (lib.pw_thread_loop_start)(tl) };
    let t0 = Instant::now();
    let kind = Arc::new(AtomicU32::new(0));
    let emitted = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let rec_peak = Arc::new(AtomicU32::new(0));
    let stim_t = Arc::new(AtomicU64::new(0));
    let rec_on = Arc::new(AtomicBool::new(false));
    let rec_t0 = Arc::new(AtomicU64::new(0));
    // 1 s silence, the stimulus, 1.5 s tail
    let rec_cap = stim.as_ref().map_or(0, |s| s.len() + 5 * SR as usize);
    let mut vowel = synth::vowel(SR, 110.0, &synth::MALE_A, 0.25, 0.0);
    // sharp onset (no fade-in) so the threshold crossing is well defined
    let fade = (0.02 * SR) as usize;
    let peak = vowel[fade..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    vowel = vowel[fade..].iter().map(|v| v * 0.5 / peak).collect();
    let long_vowel: Vec<f32> = synth::vowel(SR, 110.0, &synth::MALE_A, 0.35, 0.0);
    let mut emitter = Box::new(Emitter {
        c: Common {
            lib,
            stream: std::ptr::null_mut(),
            t0,
            kind: kind.clone(),
            events: emitted.clone(),
        },
        pos: 0,
        vowel,
        long_vowel,
        noise: crate::dsp::noise::Noise::new(11),
        armed: false,
        stim: stim.clone().unwrap_or_default(),
        stim_start: None,
        stim_t: stim_t.clone(),
    });
    let mut recorder = Box::new(Recorder {
        c: Common {
            lib,
            stream: std::ptr::null_mut(),
            t0,
            kind: kind.clone(),
            events: recorded.clone(),
        },
        armed: false,
        quiet: 0,
        rec: Vec::with_capacity(rec_cap),
        rec_on: rec_on.clone(),
        rec_t0: rec_t0.clone(),
        peak: rec_peak.clone(),
    });
    let pid = std::process::id();
    let common = format!(
        "node.latency={}/48000 node.group=safyre-voice-{pid} node.link-group=sv-test-{pid}",
        p.quantum
    );
    unsafe { (lib.pw_thread_loop_lock)(tl) };
    let streams = (|| {
        let es = create_stream(
            lib,
            tl,
            &mut *emitter as *mut Emitter as *mut c_void,
            "sv latency test source",
            &format!(
                "media.class=Audio/Source node.name={TEST_SRC} node.description={} \
                 priority.session=0 priority.driver=0 node.virtual=true {common}",
                quote_value("Safyre Voice latency test")
            ),
            &EMIT_EVENTS,
            SPA_DIRECTION_OUTPUT,
            PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
        )?;
        emitter.c.stream = es;
        Ok::<_, String>(es)
    })();
    unsafe { (lib.pw_thread_loop_unlock)(tl) };
    // set while measuring speech: neural output was not heard at some point
    let mut neural_off = false;
    let mut neural_state = None;
    let result = streams.and_then(|_| {
        // let the session manager register the test source first, otherwise
        // the engine's capture falls back to the default microphone
        std::thread::sleep(Duration::from_millis(600));
        let mut ep = p.clone();
        ep.input_device = Some(TEST_SRC.into());
        ep.monitor = false;
        ep.gate_db = -80.0;
        let mut engine = Engine::start(&ep)?;
        // the recorder needs the virtual mic to exist when it connects
        std::thread::sleep(Duration::from_millis(500));
        unsafe { (lib.pw_thread_loop_lock)(tl) };
        let rs = create_stream(
            lib,
            tl,
            &mut *recorder as *mut Recorder as *mut c_void,
            "sv latency recorder",
            &format!(
                "media.type=Audio media.category=Capture node.name=sv_latency_recorder \
                 target.object={} {}",
                super::SOURCE_NAME,
                // a different link group from the test source, otherwise the
                // session manager sees a loop and links the default mic
                common.replace("node.link-group=sv-test", "node.link-group=sv-rec")
            ),
            &RECORD_EVENTS,
            SPA_DIRECTION_INPUT,
            PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
        );
        if let Ok(rs) = rs {
            recorder.c.stream = rs;
        }
        unsafe { (lib.pw_thread_loop_unlock)(tl) };
        rs?;
        std::thread::sleep(Duration::from_millis(500));
        println!(
            "quantum requested {} frames ({:.2} ms); engine capture sees {} frames",
            p.quantum,
            p.quantum as f32 / SR * 1000.0,
            engine.shared.quantum.load(Relaxed)
        );
        if let Some(s) = &stim {
            ep.enabled = true;
            engine.update(&ep)?;
            // let the worker load the model before recording starts
            std::thread::sleep(Duration::from_millis(2500));
            rec_on.store(true, Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            kind.store(3, Relaxed);
            let secs = s.len() as f32 / SR + 2.5;
            // the number is only the neural path's if it was what was
            // heard for the whole stimulus
            let until = Instant::now() + Duration::from_secs_f32(secs);
            while Instant::now() < until {
                if !engine.shared.neural.load(Relaxed) {
                    neural_off = true;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            neural_state = Some(engine.neural_status());
            rec_on.store(false, Relaxed);
            std::thread::sleep(Duration::from_millis(100));
            println!(
                "underruns {}  dropped samples {}  ring fill {}",
                engine.shared.underruns.load(Relaxed),
                engine.shared.dropped.load(Relaxed),
                engine.shared.ring_fill.load(Relaxed)
            );
            // late chunks = chopped neural voice
            println!(
                "neural late chunks {}  margin sized for {} frames",
                engine.neural_status().1,
                engine.neural_quantum()
            );
            drop(engine);
            return Ok(());
        }
        for (label, enabled, k) in [
            ("bypass (dry path, buffering only)", false, 0),
            ("noise bursts (unvoiced path)", true, 0),
            ("110 Hz vowel onsets", true, 1),
            (
                "level step inside a steady 110 Hz vowel (voiced path)",
                true,
                2,
            ),
        ] {
            ep.enabled = enabled;
            engine.update(&ep)?;
            kind.store(k, Relaxed);
            std::thread::sleep(Duration::from_millis(700));
            emitted.lock().unwrap().clear();
            recorded.lock().unwrap().clear();
            std::thread::sleep(Duration::from_millis(4200));
            let e = emitted.lock().unwrap().clone();
            let r = recorded.lock().unwrap().clone();
            let mut lat: Vec<f64> = e
                .iter()
                .filter_map(|&te| {
                    r.iter()
                        .find(|&&tr| tr > te && tr < te + 0.3)
                        .map(|tr| tr - te)
                })
                .map(|d| d * 1000.0)
                .collect();
            lat.sort_by(|a, b| a.total_cmp(b));
            if lat.is_empty() {
                println!(
                    "{label}: no bursts detected ({} sent, {} seen; engine peaks in {:.3} \
                     out {:.3}; recorder peak {:.3})",
                    e.len(),
                    r.len(),
                    engine.shared.in_peak.get(),
                    engine.shared.out_peak.get(),
                    f32::from_bits(rec_peak.load(Relaxed))
                );
            } else {
                println!(
                    "{label}: median {:.1} ms (min {:.1}, max {:.1}, n={}); dsp estimate {:.1} ms",
                    lat[lat.len() / 2],
                    lat[0],
                    lat[lat.len() - 1],
                    lat.len(),
                    engine.shared.dsp_latency.get() / SR * 1000.0
                );
            }
        }
        println!(
            "underruns {}  dropped samples {}  ring fill {}",
            engine.shared.underruns.load(Relaxed),
            engine.shared.dropped.load(Relaxed),
            engine.shared.ring_fill.load(Relaxed)
        );
        drop(engine);
        Ok(())
    });
    unsafe {
        (lib.pw_thread_loop_lock)(tl);
        if !emitter.c.stream.is_null() {
            (lib.pw_stream_destroy)(emitter.c.stream);
        }
        if !recorder.c.stream.is_null() {
            (lib.pw_stream_destroy)(recorder.c.stream);
        }
        (lib.pw_thread_loop_unlock)(tl);
        (lib.pw_thread_loop_stop)(tl);
        (lib.pw_thread_loop_destroy)(tl);
    }
    result?;
    if let Some(stim) = stim {
        if neural_off {
            let (state, _, _, err) =
                neural_state.unwrap_or((NeuralState::Missing, 0, false, String::new()));
            return Err(neural_not_heard(state, &err, &p.neural_model));
        }
        let t_stim = f64::from_bits(stim_t.load(Relaxed));
        let t_rec = f64::from_bits(rec_t0.load(Relaxed));
        if t_stim == 0.0 || recorder.rec.is_empty() {
            return Err("no recording captured".into());
        }
        // reference: the stimulus placed where it was queued on the
        // recording's timeline
        let off = ((t_stim - t_rec) * SR as f64).round().max(0.0) as usize;
        let mut reference = vec![0.0; off];
        reference.extend_from_slice(&stim);
        let ms = envelope_lag(&recorder.rec, &reference, SR, 100.0);
        println!("neural (speech): {ms:.1} ms");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few vowel syllables with an amplitude envelope, 48 kHz.
    fn sentence() -> Vec<f32> {
        let mut x = vec![0.0; 4800];
        for (f0, len) in [(110.0, 0.30), (120.0, 0.20), (100.0, 0.40)] {
            let v = synth::vowel(SR, f0, &synth::MALE_A, len, 0.0);
            let n = v.len();
            x.extend(v.iter().enumerate().map(|(i, s)| {
                let t = i as f32 / n as f32;
                s * (std::f32::consts::PI * t).sin().powi(2)
            }));
            x.extend(vec![0.0; 3600]);
        }
        x
    }

    fn delayed(x: &[f32], ms: f32) -> Vec<f32> {
        let d = (ms * 48.0) as usize;
        let mut y = vec![0.0; d];
        y.extend_from_slice(x);
        y
    }

    #[test]
    fn envelope_lag_finds_delay() {
        let x = sentence();
        let lag = envelope_lag(&delayed(&x, 28.0), &x, SR, 100.0);
        assert!((lag - 28.0).abs() <= 1.0, "lag {lag}");
    }

    #[test]
    fn neural_not_heard_points_to_fetch() {
        let e = neural_not_heard(NeuralState::Missing, "", "llvc");
        assert!(
            e.contains("not loaded") && e.contains("--fetch-model llvc"),
            "{e}"
        );
        let e = neural_not_heard(NeuralState::Error, "bad file", "llvc_nc");
        assert!(
            e.contains("bad file") && e.contains("--fetch-model llvc_nc"),
            "{e}"
        );
        assert!(neural_not_heard(NeuralState::Ready, "", "llvc").contains("not heard"));
    }

    #[test]
    fn envelope_lag_of_neural_conversion() {
        let p = Params {
            neural: true,
            ..Default::default()
        };
        let m = match crate::neural::load_model_from(&crate::neural::models_dir(), &p.neural_model)
        {
            Ok(m) => m,
            Err(_) => return, // no weights on this machine
        };
        let lat = crate::neural::path::NeuralPath::inline(
            m,
            crate::neural::path::margin_for_quantum(128),
        )
        .latency_samples()
            / 48.0;
        let x = sentence();
        let y = crate::dsp::chain::process_offline(SR, &p, &x, 128).unwrap();
        let lag = envelope_lag(&delayed(&y, 20.0), &x, SR, 100.0);
        assert!(
            (lag - (20.0 + lat)).abs() <= 2.0,
            "lag {lag}, expected {}",
            20.0 + lat
        );
    }
}
