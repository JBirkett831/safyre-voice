# Safyre Voice — design

Live male → feminine voice changer for Linux/PipeWire. Mono 48 kHz, small
quantum, CPU only. Default engine: pure DSP (below). Optional neural voice:
the LLVC model in a worker thread (see "Neural voice path").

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
Once the speaker's reference F0 has seen 0.5 s of voicing, that onset
YIN only searches down to 6 semitones below it (110 Hz speaker: 78 Hz,
window 18 ms; higher voices gain more): onsets another ~3 ms sooner.
A dip in the last 10 % of that narrowed range is not trusted (a voice
just below it reads short, e.g. 73 Hz as 81 Hz); that frame waits for
the full search.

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
* **Grains**: Hann, half-width `h = 0.6·T` (`grain_periods`), widened so
  it is never below the hop `T/β` (constant overlap). In the older
  resampling mode (`formant_spectral = false`) the output half-width is
  `h_o = h_a/α`. Every voiced grain has its Hann-weighted mean
  removed: a grain shorter than two periods, cut at the same glottal phase
  each time, otherwise carries an offset that repeats at the output rate
  (DC plus a sub-harmonic).
* **Formants** (spectral envelope warp, default): per grain, FFT (2048)
  → cepstrally smoothed log envelope E (lifter at 0.6·T) → gain
  E(w⁻¹(f))/E(f), clamped to ±20 dB, with w(f) = r(f)·f, r = α·boost
  below 600 Hz (`low_boost`, ×1.15 in Natural: the F1 region moves most,
  as between real male and female voices), α above 3 kHz,
  log-interpolated between → inverse FFT. The log gains are smoothed 0.5
  over consecutive voiced grains (the per-grain envelope estimate is
  noisy and would add jitter). The grain keeps its length and harmonic
  fine structure; compared with resampling it by α (the round 1–3
  method, still available) this measured HNR +0.4 dB, female +2 %, and
  allows shorter grains (−0.2 T latency), at +0.13 pp jitter. Its
  F2/F3 read ~5 %/3 % above the real test females on LPC, but that is the
  breath noise pulling the LPC poles: with breath 0 F1/F2/F3 are within
  1.5 % of them (round 5); changing the warp's frequency map instead
  made F2/F3 read higher, not lower. The grain
  is already complete, so the warp adds no latency (≈1.2 % of a core).
  With `formant_spectral = false` the grain is resampled by α while being
  overlap-added and the warp only adds the F1 lift (±12 dB).
  The warped grain's outer 20 % is faded (the envelope filter spreads it).
* **Unvoiced**: plain 50 %-overlap Hann OLA with fixed 5.3 ms half-width,
  also resampled by α (noise keeps its timing; fricatives get brighter).
* **Gain**: `sqrt(1/β)` for voiced grains (pulse density ×β; `sqrt(α/β)`
  in resampling mode, where pulse energy is ÷α), 1 for unvoiced. Voiced grains are also scaled toward a one-pole
  smoothed grain RMS (shimmer); jumps beyond ±3.5 dB reset it (real level
  changes pass).
* Latency: about `2h + 0.5·T` minus up to one quantum (a grain is
  planned in the block where its first output sample falls, from the
  input up to that block's end, so its content is `h_o + h_a − U(0, Q)`
  old: smaller quanta cost up to Q/2 on average, which a real
  microphone's own period more than pays back); see docs/results.md.

### Intonation map
`ref` = slow EMA (≈2 s of voiced audio) of input log-F0, seeded at 120 Hz.
Auto mode: `out = log(target_hz) + (1+expand)(log f0 − ref)`.
Fixed mode: `out = ref + semitones + (1+expand)(log f0 − ref)`.
β = exp(out − log f0), clamped to [0.5, 3].

### Noise gate
Before the shifter: opens when the input envelope (2 ms / 50 ms) crosses
the threshold (default −60 dBFS), closes after it has stayed 12 dB below
the threshold for 200 ms, or once the level has not reached the threshold
for 1 s (so a steady background between the two levels cannot hold it
open; speech must cross the threshold at least once a second to keep it
open), 80 ms release. Tuned on the corpus with
simulated laptop-mic rooms (`--eval --room`): the wide hysteresis and
long hold keep soft word endings and reverb tails.

### Colour
* Tilt: low shelf at 250 Hz (−dB, less chest), high shelf at 3 kHz (+dB).
* Breath: white noise, band-passed 1.5–7 kHz, modulated by a fast envelope
  of the voiced output (so it follows the glottal pulses), mixed by amount.
* De-esser: 5 kHz+ band envelope vs. broadband; excess is subtracted.
* Limiter: 0.5 ms attack peak compressor + tanh soft clip at −1 dBFS
  (no lookahead ⇒ no added latency).

## Neural voice path

With `neural = true` the shifter's output is replaced by LLVC (Koe AI,
MIT; re-implemented in Rust in `src/neural/llvc.rs`, verified against the
PyTorch model, weights downloaded by the user). The input stage (high-pass,
gate) and the whole tone/output stage stay:

```
mic ─► HP 70 Hz ─► gate ─► ↓3 (48→16 kHz) ─► ring ─► [worker: LLVC] ─► ring
                                                                       │
virtual mic ◄─ limiter ◄─ out gain ◄─ wet mix ◄─ de-ess ◄─ breath ◄─ shelves ◄─ post HP ◄─ ↑3
                              ▲
                     dry = gated input (as today)
```

* **Resampling** (`neural/resample.rs`): one 65-tap Kaiser-windowed sinc
  (β 6, cut-off 8.5 kHz) used polyphase for 3:1 down and 1:3 up; linear
  phase, 32 + 32 = 64 samples (1.33 ms) combined group delay.
* **Chunks**: the model runs on 208-sample (13 frames × 16 = 13 ms)
  chunks at 16 kHz, keeping its streaming state between them.
* **Worker** (`neural/worker.rs`): one thread owned by the engine,
  started and stopped from the control thread. The audio callback pushes
  complete input chunks into an SPSC ring and `unpark`s the worker
  (wait-free); the worker converts and pushes the result into a second
  ring; idle, it sleeps. Model loads and Full/Light swaps arrive over a
  channel and are applied between chunks.
* **Priority**: after its first successful model load (so never in
  Natural-only use) the worker asks for SCHED_FIFO 10 directly. That needs
  an rtprio limit and Fedora refuses it by default, so it then asks rtkit
  (`busctl call --system … MakeThreadRealtimeWithPID ttu pid tid 10`,
  2 s timeout; SCHED_RR with reset-on-fork). First it sets RLIMIT_RTTIME
  (soft = hard = 200 ms, or lower if the hard limit already is), which
  rtkit requires. With soft = hard, an RT thread that runs that long
  without blocking gets SIGKILL: the whole app and its virtual mic vanish.
  Two things keep the worker under it. A model load or Full/Light swap can
  take longer, so the worker drops itself to SCHED_OTHER before applying
  load commands (lowering needs no privilege; the reset-on-fork flag is
  kept, since it cannot be cleared) and asks again afterwards. And a worker
  that falls behind never runs dry, so it would never park: every 50 ms it
  checks its voluntary context-switch count (`getrusage(RUSAGE_THREAD)`)
  and, if it has not blocked since the last check, sleeps 1 ms (a real
  sleep; a `park()` with a pending token does not block). So it blocks at
  least every ~100 ms plus one chunk; the chunks it misses show up as
  `late`. If both are refused or
  rtkit is missing, it logs one line and sets a utilisation clamp of 1024
  instead. That keeps it on a big core at full clock (without it a chunk
  took 6–9 ms on an M2 efficiency core instead of ~3.4 ms), but under CPU
  load a normal-priority worker starves often (docs/results.md). After
  Neural is switched off, the loaded worker stays real-time, asleep.
* **Fixed schedule** (`neural/path.rs`): output chunk *s* is played
  `624 + margin` samples (48 kHz) after input chunk *s* started: 624 =
  the chunk itself, `margin = quantum + MARGIN_MS` gives the worker the
  rest of the callback's quantum plus MARGIN_MS of compute and wake-up
  time. End-to-end delay of the path is therefore constant:
  `624 + margin + 64` samples (at quantum 128 and MARGIN_MS 8:
  1200 samples = 25.0 ms), the same for the inline offline model (`--process`) and the
  worker. If the graph runs a bigger quantum than requested
  (`clock.min-quantum`, `force-quantum`, another driver), a block larger
  than the margin's quantum would starve every chunk; instead the path
  sizes the margin for that block and re-primes (the shifter covers
  meanwhile). The headless status line (`margin q`) and the window show
  the quantum in use.
* **Starvation**: if a chunk is not ready when it is due, the output
  decays from its last value to 0 over 2 ms (never to the dry, unconverted
  voice) and `neural_late` counts the event once; the late chunk is
  dropped when it arrives and the worker resets the model across the gap.
  The schedule never shifts, so recovery is just the next on-time chunk,
  faded in over 2 ms. The window shows the count like dropped samples.
* **Switching**: on → the shifter keeps playing until the neural path is
  primed, then a ~20 ms crossfade; off → crossfade back. A model load or
  Full/Light swap crossfades to the shifter too (no silent gap) and back
  once the new model runs. Voice sliders and
  presets are disabled (values kept) while a neural model is loaded; with
  Neural on but no model yet they stay usable and the window offers the
  download. A model file that appears while the window runs (download,
  `--fetch-model`) is loaded right away; `Meters.latency` reports the neural
  path's delay; pitch readouts are hidden.
* Measured (docs/results.md, "Neural mode (LLVC)"): 28 ms end to end at
  quantum 128 (26–27 ms at 64, 30–31 ms at 256), i.e. the path delay +
  ~3 ms of graph buffering. 3.34 ms mean / 3.50 ms max per chunk idle.
  With rtkit priority there were zero starvation events in 10 minutes
  with all 8 cores busy compiling. At normal priority the same load
  starved at every margin tried (up to 26 ms); at margin 4 ms that was
  thousands of events in 10 minutes. MARGIN_MS = 8 is the
  smallest value that was zero-late in both 10-minute load runs.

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
dropped; underruns output silence. The virtual mic is triggered right
after each capture cycle, so a read normally empties its ring: samples
still queued after 16 reads in a row (left from start-up or a missed
trigger; seen once at quantum 64, +1.3 ms for the whole session) are
dropped. The capture callback triggers the virtual mic even when it got
no buffer (consumers get silence instead of a missing cycle).

Real-time rules for the data-thread callbacks (audited round 4): no
allocation (all buffers, FFT tables and the mark queue are sized at
start; the mark queue drops its oldest entry rather than grow), no
blocking locks (settings are taken with `try_lock`; a GUI thread
waiting on that mutex could make the unlock a futex wake, the only
syscall besides PipeWire's own `trigger_process`/`get_time`), no
logging, denormals flushed for the callback, non-finite input zeroed,
non-finite output resets the DSP state.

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
