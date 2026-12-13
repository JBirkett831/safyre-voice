use safyre_voice::dsp::chain::{Voice, process_offline};
use safyre_voice::{SR, analysis, params, synth, wav};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
Safyre Voice — live male-to-feminine voice changer

usage:
  safyre-voice                          open the window
  safyre-voice --headless [--masculine] [--preset P] [--input NODE] [--monitor] [--seconds S] [--quiet]
                                        run the engine without a window
  safyre-voice --list-devices           PipeWire inputs/outputs (node names)
  safyre-voice --process IN.wav OUT.wav [--masculine] [--preset P] [--block N] [--set key=value]...
  safyre-voice --analyze FILE.wav...    F0, formants, levels, clicks
  safyre-voice --eval CORPUS [--masculine] [--preset P] [--set key=value]... [--out DIR] [--room SNR,RT60[,LEVEL]] [--calibrate]
                                        female/naturalness metrics on real speech
                                        (corpus from scripts/fetch-corpus.sh); --room
                                        adds pink noise at SNR dB and a synthetic
                                        room response with RT60 seconds (speech
                                        level LEVEL dBFS); --calibrate tunes pitch
                                        target and formants per speaker first
  safyre-voice --metrics FILE.wav...    HNR, jitter, shimmer, roughness, ticks per file
  safyre-voice --synth OUT.wav          male test vowels (110 Hz glottal)
  safyre-voice --fetch-model [llvc|llvc_nc]
                                        download + verify + convert an LLVC checkpoint (default llvc)
  safyre-voice --bench [--set neural=true]
                                        real-time factor of the DSP; with neural=true also
                                        the time per model chunk over 60 s of input
  safyre-voice --measure-latency [--stimulus FILE.wav] [--set neural=true]
                                        end-to-end loopback through PipeWire; the neural
                                        voice is measured on a speech file (--stimulus)
presets: Natural, Soft, Bright, Subtle";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("safyre-voice: {e}");
            ExitCode::FAILURE
        }
    }
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn params_for(args: &[String]) -> Result<params::Params, String> {
    // --masculine: the Masculine direction (its presets, its voice); without
    // it a --preset is a Feminine one and saved settings keep their direction
    let masculine = args.iter().any(|a| a == "--masculine");
    let p = match opt(args, "--preset") {
        Some(n) => {
            let dir = if masculine {
                params::Direction::Masculine
            } else {
                params::Direction::Feminine
            };
            params::preset_for(dir, &n).ok_or(format!("unknown preset {n}"))?
        }
        None => {
            let mut p = params::load();
            if masculine {
                p.switch_direction(params::Direction::Masculine);
            }
            p
        }
    };
    // --set key=value (value parsed as JSON, else taken as a string)
    let mut v = serde_json::to_value(&p).map_err(|e| e.to_string())?;
    for (i, a) in args.iter().enumerate() {
        if a != "--set" {
            continue;
        }
        let kv = args.get(i + 1).ok_or("--set needs key=value")?;
        let (k, val) = kv.split_once('=').ok_or("--set needs key=value")?;
        if v.get(k).is_none() {
            return Err(format!("unknown setting {k}"));
        }
        v[k] = serde_json::from_str(val).unwrap_or(serde_json::Value::String(val.into()));
    }
    let p: params::Params = serde_json::from_value(v).map_err(|e| e.to_string())?;
    Ok(p.sanitized())
}

fn run(args: &[String]) -> Result<(), String> {
    let first = args.first().map(String::as_str).unwrap_or("");
    match first {
        "-h" | "--help" => {
            println!("{USAGE}");
            Ok(())
        }
        "--fetch-model" => {
            use safyre_voice::neural::fetch;
            let name = args.get(1).map(String::as_str).unwrap_or("llvc");
            let mut last = 0;
            let p = fetch::fetch(name, &mut |n, t| {
                let pct = (n * 100 / t.max(1)).min(100);
                if pct != last {
                    last = pct;
                    eprint!("\rdownloading {name}: {:.1} MB ({pct}%)", n as f64 / 1e6);
                }
            })?;
            eprintln!();
            println!("{name}: wrote {}", p.display());
            Ok(())
        }
        "--process" => {
            let (Some(i), Some(o)) = (args.get(1), args.get(2)) else {
                return Err(USAGE.into());
            };
            if let Some(m) = opt(args, "--neural") {
                use safyre_voice::neural::llvc;
                let mut model = llvc::Llvc::load(Path::new(&m))?;
                let x = wav::read_mono(Path::new(i), llvc::SR)?;
                let t0 = std::time::Instant::now();
                let y = llvc::convert(&mut model, &x);
                let secs = t0.elapsed().as_secs_f64();
                if args.iter().any(|a| a == "--native-rate") {
                    wav::write_mono(Path::new(o), llvc::SR, &y)?;
                } else {
                    let y = wav::resample(&y, llvc::SR, SR as u32);
                    wav::write_mono(Path::new(o), SR as u32, &y)?;
                }
                let dur = x.len() as f64 / llvc::SR as f64;
                println!(
                    "{i} -> {o} (LLVC {m}): {:.2} s audio in {secs:.2} s, {:.2} ms per 13 ms chunk, {:.1}x real time",
                    dur,
                    1000.0 * secs / (x.len() as f64 / llvc::CHUNK as f64).ceil(),
                    dur / secs
                );
                return Ok(());
            }
            let p = params_for(args)?;
            let block: usize = opt(args, "--block")
                .map(|b| b.parse().map_err(|_| "bad --block"))
                .transpose()?
                .unwrap_or(128);
            let x = wav::read_mono(Path::new(i), SR as u32)?;
            let y = process_offline(SR, &p, &x, block)?;
            wav::write_mono(Path::new(o), SR as u32, &y)?;
            println!("{} -> {} ({} preset, block {block})", i, o, p.preset);
            Ok(())
        }
        "--analyze" => {
            let mut first: Option<Vec<f32>> = None;
            for f in &args[1..] {
                let x = wav::read_mono(Path::new(f), SR as u32)?;
                print_analysis(f, &x);
                match &first {
                    None => first = Some(x),
                    Some(a) => {
                        let fa = analysis::f0_stats(SR, a).median;
                        let fb = analysis::f0_stats(SR, &x).median;
                        println!(
                            "  vs first: F0 x{:.3} ({:+.1} st)  envelope warp x{:.3}",
                            fb / fa,
                            12.0 * (fb / fa).log2(),
                            analysis::envelope_warp(SR, a, &x).unwrap_or(f32::NAN)
                        );
                    }
                }
            }
            Ok(())
        }
        "--eval" => {
            let dir = args.get(1).ok_or(USAGE)?;
            let p = params_for(args)?;
            let out = opt(args, "--out");
            let room = opt(args, "--room")
                .map(|r| -> Result<_, String> {
                    let v: Vec<f32> = r
                        .split(',')
                        .map(|t| t.parse().map_err(|_| "--room SNR_DB,RT60_S[,LEVEL_DBFS]"))
                        .collect::<Result<_, _>>()?;
                    if !(2..=3).contains(&v.len()) {
                        return Err("--room SNR_DB,RT60_S[,LEVEL_DBFS]".into());
                    }
                    Ok(safyre_voice::eval::Room {
                        snr_db: v[0],
                        rt60: v[1],
                        level_db: v.get(2).copied(),
                    })
                })
                .transpose()?;
            let t = safyre_voice::eval::run(
                Path::new(dir),
                &p,
                out.as_deref().map(Path::new),
                room,
                args.iter().any(|a| a == "--calibrate"),
            )?;
            print!("{t}");
            Ok(())
        }
        "--metrics" => {
            for f in &args[1..] {
                let x = wav::read_mono(Path::new(f), SR as u32)?;
                println!(
                    "{}",
                    safyre_voice::eval::file_line(&safyre_voice::eval::analyze(f, &x))
                );
            }
            Ok(())
        }
        "--synth" => {
            let o = args.get(1).ok_or(USAGE)?;
            let mut x = vec![];
            for (fm, f0) in [
                (synth::MALE_A, 110.0),
                (synth::MALE_I, 110.0),
                (synth::MALE_AE, 110.0),
                (synth::MALE_U, 110.0),
            ] {
                x.extend(synth::vowel(SR, f0, &fm, 1.0, 1.0));
                x.extend(vec![0.0; 9600]);
            }
            wav::write_mono(Path::new(o), SR as u32, &x)
        }
        "--bench" => {
            bench();
            let p = params_for(args)?;
            if p.neural_on() {
                bench_neural(&p)?;
            }
            Ok(())
        }
        "--measure-latency" => {
            let _lock = params::instance_lock()?;
            let stim = opt(args, "--stimulus");
            safyre_voice::pw::measure::run(&params_for(args)?, stim.as_deref().map(Path::new))
        }
        "--list-devices" => {
            let d = safyre_voice::devices::list();
            println!("inputs:");
            for s in d.sources {
                println!("  {:40} {}", s.name, s.description);
            }
            println!("outputs:");
            for s in d.sinks {
                println!("  {:40} {}", s.name, s.description);
            }
            Ok(())
        }
        "--headless" => headless(args),
        "" => {
            let _lock = params::instance_lock()?;
            safyre_voice::gui::run()
        }
        _ => Err(format!("{USAGE}\n(unknown option: {first})")),
    }
}

fn headless(args: &[String]) -> Result<(), String> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut p = params_for(args)?;
    if let Some(i) = opt(args, "--input") {
        p.input_device = Some(i);
    }
    if args.iter().any(|a| a == "--monitor") {
        p.monitor = true;
    }
    let seconds: Option<f64> = opt(args, "--seconds").and_then(|s| s.parse().ok());
    let _lock = params::instance_lock()?;
    // restores the headset's profile on a normal exit (--seconds), declared
    // before the engine so it drops after it
    let mut bt = safyre_voice::bt::BtMic::default();
    if let Err(e) = bt.track(p.input_device.as_deref()) {
        eprintln!("bluetooth: {e}");
    }
    let engine = safyre_voice::pw::Engine::start(&p)?;
    println!(
        "Safyre Voice running ({} preset) — select \"{}\" as the microphone in your apps. Ctrl-C quits.",
        p.preset,
        safyre_voice::pw::SOURCE_DESCRIPTION
    );
    let t0 = std::time::Instant::now();
    let quiet = args.iter().any(|a| a == "--quiet");
    let mut next_neural = std::time::Duration::from_secs(5);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let s = &engine.shared;
        if !quiet {
            let fi = s.f0_in.get();
            let fo = s.f0_out.get();
            let pitch = if fi > 0.0 {
                format!("{fi:5.0} Hz -> {fo:5.0} Hz")
            } else {
                "     --  ->    --   ".into()
            };
            println!(
                "{pitch} | in {:6.1} dB out {:6.1} dB | latency ~{:.1} ms (q {}) | xruns {} drops {}",
                safyre_voice::dsp::filters::lin_to_db(s.in_peak.get()),
                safyre_voice::dsp::filters::lin_to_db(s.out_peak.get()),
                s.latency_ms(),
                s.quantum.load(Relaxed),
                s.underruns.load(Relaxed),
                s.dropped.load(Relaxed)
            );
        }
        if p.neural_on() && t0.elapsed() >= next_neural {
            next_neural += std::time::Duration::from_secs(5);
            let (state, late, rt, nerr) = engine.neural_status();
            println!(
                "neural {state:?} | late {late} | rt {} | chunk max {} us | margin q {} | latency ~{:.1} ms | xruns {} drops {}{}",
                if rt { "yes" } else { "no" },
                engine.neural_chunk_us_max(),
                engine.neural_quantum(),
                s.latency_ms(),
                s.underruns.load(Relaxed),
                s.dropped.load(Relaxed),
                if nerr.is_empty() {
                    String::new()
                } else {
                    format!(" | error: {nerr}")
                }
            );
        }
        let err = s.last_error.lock().unwrap().clone();
        if !err.is_empty() {
            return Err(err);
        }
        if seconds.is_some_and(|l| t0.elapsed().as_secs_f64() >= l) {
            return Ok(());
        }
    }
}

fn print_analysis(name: &str, x: &[f32]) {
    let f0 = analysis::f0_stats(SR, x);
    let fm = analysis::formants(SR, x);
    println!("{name}");
    println!(
        "  duration {:.2} s  peak {:.3}  active level {:.1} dBFS  dc {:.5}",
        x.len() as f32 / SR,
        analysis::peak(x),
        analysis::active_level_db(SR, x),
        analysis::dc(x)
    );
    println!(
        "  F0 median {:.1} Hz  (p10 {:.1}, p90 {:.1})  voiced {:.0} %",
        f0.median,
        f0.p10,
        f0.p90,
        f0.voiced_fraction * 100.0
    );
    match fm {
        Some(f) => println!(
            "  formants (LPC median) F1 {:.0} Hz  F2 {:.0} Hz  ({} frames)",
            f.f1, f.f2, f.frames
        ),
        None => println!("  formants: none"),
    }
    println!(
        "  energy >14 kHz {:.1} dB  >17 kHz {:.1} dB  HF bursts (>17 kHz) {}",
        analysis::hf_ratio_db(SR, x, 14000.0),
        analysis::hf_ratio_db(SR, x, 17000.0),
        analysis::click_count(SR, x, 17000.0)
    );
}

fn bench() {
    let p = params::Params::default();
    let mut x = vec![];
    for _ in 0..5 {
        x.extend(synth::vowel(SR, 110.0, &synth::MALE_A, 1.5, 1.0));
        x.extend(synth::white(SR, 0.5, 3).iter().map(|v| v * 0.2));
    }
    let mut v = Voice::new(SR, &p);
    let mut y = vec![0.0; 128];
    let mut worst = 0f64;
    let t0 = std::time::Instant::now();
    for c in x.chunks(128) {
        let t = std::time::Instant::now();
        v.process(c, &mut y[..c.len()]);
        worst = worst.max(t.elapsed().as_secs_f64());
    }
    let total = t0.elapsed().as_secs_f64();
    let dur = x.len() as f64 / SR as f64;
    println!(
        "{:.1} s of audio in {:.3} s: real-time factor {:.4} ({:.2} % of one core); \
         worst 128-frame block {:.1} us of {:.0} us budget",
        dur,
        total,
        total / dur,
        total / dur * 100.0,
        worst * 1e6,
        128.0 / SR as f64 * 1e6
    );
}

/// Time per model chunk (13 ms of audio) over 60 s of input, inline model.
fn bench_neural(p: &params::Params) -> Result<(), String> {
    use safyre_voice::neural::llvc::CHUNK;
    let mut m = safyre_voice::neural::load_model_from(
        &safyre_voice::neural::models_dir(),
        &p.neural_model,
    )?;
    let mut x = vec![];
    while x.len() < 60 * 16000 {
        x.extend(synth::vowel(16000.0, 110.0, &synth::MALE_A, 1.5, 1.0));
        x.extend(synth::white(16000.0, 0.5, 3).iter().map(|v| v * 0.2));
    }
    let (mut sum, mut max, mut n) = (0f64, 0f64, 0usize);
    let mut y = [0.0f32; CHUNK];
    for c in x.as_chunks::<CHUNK>().0 {
        let t = std::time::Instant::now();
        m.process(c, &mut y);
        let d = t.elapsed().as_secs_f64();
        sum += d;
        max = max.max(d);
        n += 1;
    }
    println!(
        "neural {}: {n} chunks ({:.0} s): mean {:.2} ms, max {:.2} ms per chunk (budget {:.1} ms)",
        p.neural_model,
        n as f64 * CHUNK as f64 / 16000.0,
        sum / n as f64 * 1e3,
        max * 1e3,
        CHUNK as f64 / 16.0
    );
    Ok(())
}
