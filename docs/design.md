# Safyre Voice — design

Live male → feminine voice changer for Linux/PipeWire. Pure DSP (no neural
models), mono 48 kHz, small quantum, CPU-only with large headroom.

## Signal chain

```
mic ─► DC/high-pass 70 Hz ─► noise gate ─► pitch tracker (YIN, 12 kHz)
                                   │                 │
                                   ▼                 ▼
                       pitch-synchronous OLA shifter (TD-PSOLA)
                       · pitch ratio β per grain (intonation map)
                       · formant ratio α by grain resampling
                                   │
          spectral tilt (low shelf cut, high shelf lift) ─► breath noise
                                   │
                      de-esser ─► peak limiter / soft clip ─► virtual mic
                                                              (+ monitor)
```

### Pitch tracker
YIN (cumulative mean normalised difference) on a 1 kHz low-passed, 4×
decimated copy of the input (12 kHz), re-run every 128 input samples on
the last ~27 ms. Search 70–500 Hz, absolute threshold 0.15, parabolic
interpolation, continuity preference against the previous period (octave
error guard), 3-point median smoothing, voicing = aperiodicity < 0.25.
Fast onsets (live shifter only; offline analysis keeps the plain median):
a frame with aperiodicity < 0.1 is accepted alone, and while unvoiced a
second YIN runs on just the newest 5.3 ms + longest lag (~20 ms instead of
~29 ms of signal), so the pitch shift starts ~8 ms earlier in a vowel.

### Shifter (TD-PSOLA with formant warp)
* **Analysis marks**: once voiced, the first mark is put on the largest
  low-passed peak of a period; each next mark is `prev + T` refined by
  maximising normalised cross-correlation (±15 % T) with the previous
  period, so marks sit on equivalent points of each glottal cycle.
* **Synthesis**: output marks are spaced `T/β`, smoothed by a one-pole
  filter over voiced grains (0.8 old + 0.2 new): the analysis periods carry
  the input's cycle-to-cycle jitter plus integer mark placement, which
  would otherwise be passed on (and amplified relative to the shorter
  output period). Only the spacing changes, so no latency is added. Each output mark shows
  the input at a constant delay `h_o + h_a + 0.5·T` behind it and
  crossfades the two analysis grains around that point (`grain_mix`);
  when that point is newer than the newest complete grain, the newest is
  used. Duration is preserved automatically in streaming. The crossfade
  replaces the repeat/skip pattern of whole cycles (period-doubling,
  roughness) with a smooth progression.
* **Grains**: Hann, analysis half-width `h_a = 0.75·T` (`grain_periods`),
  widened so the output half-width `h_o = h_a/α` is never below the hop
  `T/β` (constant overlap). Every voiced grain has its Hann-weighted mean
  removed: a grain shorter than two periods, cut at the same glottal phase
  each time, otherwise carries an offset that repeats at the output rate
  (DC plus a sub-harmonic).
* **Formants**: the grain is resampled by α while being overlap-added,
  which scales the spectral envelope by α independently of β. On top of
  that the F1 region gets an extra lift (`low_boost`, ×1.15 in Natural):
  per grain, FFT (2048) → cepstrally smoothed log envelope E (lifter at
  0.6·T) → gain E(w⁻¹(α f))/E(f), clamped to ±12 dB, with
  w(f) = r(f)·f, r = α·boost below 600 Hz, α above 3 kHz, log-interpolated
  between → inverse FFT. The grain is already complete, so this adds no
  latency (≈1.2 % of a core). Measured on real speech this is what moves
  F1 the way real female voices differ from male ones (F1 +47 %, F2/F3
  +10 % on the same CMU ARCTIC sentences).
* **Unvoiced**: plain 50 %-overlap Hann OLA with fixed 5.3 ms half-width,
  also resampled by α (noise keeps its timing; fricatives get brighter).
* **Gain**: `sqrt(α/β)` for voiced grains (pulse density ×β, pulse energy
  ÷α), 1 for unvoiced. Voiced grains are also scaled toward a one-pole
  smoothed grain RMS (shimmer); jumps beyond ±3.5 dB reset it (real level
  changes pass).
* Latency: about `h_o + h_a + 0.5·T`, ≈ 15.5 ms measured for a 110 Hz
  voice at quantum 128 (in-graph test source); unvoiced ~9 ms.

### Intonation map
`ref` = slow EMA (≈2 s of voiced audio) of input log-F0, seeded at 120 Hz.
Auto mode: `out = log(target_hz) + (1+expand)(log f0 − ref)`.
Fixed mode: `out = ref + semitones + (1+expand)(log f0 − ref)`.
β = exp(out − log f0), clamped to [0.5, 3].

### Noise gate
Before the shifter: opens when the input envelope (2 ms / 50 ms) crosses
the threshold (default −60 dBFS), closes after it has stayed 12 dB below
the threshold for 200 ms, 80 ms release. Tuned on the corpus with
simulated laptop-mic rooms (`--eval --room`): the wide hysteresis and
long hold keep soft word endings and reverb tails.

### Colour
* Tilt: low shelf at 250 Hz (−dB, less chest), high shelf at 3 kHz (+dB).
* Breath: white noise, band-passed 1.5–7 kHz, modulated by a fast envelope
  of the voiced output (so it follows the glottal pulses), mixed by amount.
* De-esser: 5 kHz+ band envelope vs. broadband; excess is subtracted.
* Limiter: 0.5 ms attack peak compressor + tanh soft clip at −1 dBFS
  (no lookahead ⇒ no added latency).

## Audio I/O (PipeWire)
No libpipewire headers/clang on the target machine, so the engine talks to
`libpipewire-0.3.so.0` through a small hand-written FFI loaded with
`libloading` (functions are stable ABI; the one SPA format pod is embedded
as words generated from the real headers).

Three `pw_stream`s in one `pw_thread_loop`, all `RT_PROCESS`, same
`node.group` and `node.link-group` (same driver; never linked to each
other by the session manager):
1. **capture** (`Stream/Input/Audio`, autoconnect, optional `target.object`)
   — runs the DSP inside its process callback, pushes into SPSC rings and
   then calls `pw_stream_trigger_process` on the virtual mic.
2. **virtual mic** (`media.class = Audio/Source`, `node.name =
   safyre_voice`, description "Safyre Voice", `priority.session = 0` so it
   never becomes the default source). Not autoconnected; apps pick it.
   `PW_STREAM_FLAG_TRIGGER`: the graph does not schedule it on its own; the
   capture callback triggers it right after the DSP, so it delivers this
   cycle's samples (the same pattern as module-loopback). Before, it ran
   independently and sent the previous cycle's output: one quantum more.
3. optional **monitor** (`Stream/Output/Audio`, autoconnect to default or
   chosen sink).

All nodes belong to our client, so PipeWire removes them when the process
exits or crashes — nothing to clean up, nothing persistent. Only one
engine runs per user (flock on `$XDG_RUNTIME_DIR/safyre-voice.lock`).
Callback contexts are handed to PipeWire as `Box::into_raw` pointers and
turned back into Boxes only after `pw_stream_destroy`; state callbacks
(main loop) touch only fields the data thread never writes. Capture
callbacks flush denormals to zero for their duration; input samples that
are not finite are zeroed, and a non-finite output resets the DSP state.
The window watches stream states and capture progress and restarts the
engine with back-off (1 → 30 s) after an error or a 2 s stall.
Requested quantum `node.latency = 128/48000` (configurable). Ring drift
control: before a read, if more than two quanta are queued the excess is
dropped; underruns output silence.

## Program modes
* GUI (default): eframe/egui window, light greyscale like the rest of
  Safyre; rows placed inside the ellipse inscribed in the window (a drop's
  worst-case shape), settings in `~/.config/safyre-voice/settings.json`
  (an unreadable file is kept as `settings.json.bad`). Gain, shelf and
  monitor-volume changes glide over ~10 ms.
* `--headless [--preset P]`: engine only, Ctrl-C to quit.
* `--process in.wav out.wav [--preset P]`: offline, same DSP and block size.
* `--analyze file.wav`: F0 median, formant F1/F2 (LPC), RMS, DC, HF/clicks.
* `--eval CORPUS`: objective female/naturalness metrics on real speech
  (CMU ARCTIC via `scripts/fetch-corpus.sh`): converted male vs real
  female vs real male, including a small GMM gender classifier trained on
  other speakers; voicing-onset delay, gate dropouts; `--room` simulates a
  noisy reverberant laptop-mic recording, `--calibrate` applies the voice
  calibration per speaker. `--metrics file.wav...`: per-file HNR, jitter, shimmer,
  roughness, ticks. See docs/results.md.
* GUI *Tune to my voice*: records ~6 s of the dry microphone (a tap ring
  filled by the capture callback while asked), then `calib::calibrate`
  sets the pitch target (200 Hz, raised up to 225 Hz for speakers above
  118 Hz) and the formant shift (1.15, raised up to 1.22 for a longer
  vocal tract estimated from the median F2/F3).
* `--measure-latency`: in-process end-to-end loopback measurement through a
  temporary null sink (removed afterwards).

## Verification
Unit tests per DSP block (tracker accuracy, duration, formant ratio, no
NaN/clipping, click/HF metric, loudness), synthetic glottal vowels and
espeak-ng male speech processed offline and analysed, RTF benchmark, live
loopback through PipeWire with test nodes removed afterwards.
