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

### Shifter (TD-PSOLA with formant warp)
* **Analysis marks**: once voiced, the first mark is put on the largest
  low-passed peak of a period; each next mark is `prev + T` refined by
  maximising normalised cross-correlation (±15 % T) with the previous
  period, so marks sit on equivalent points of each glottal cycle.
* **Synthesis**: output marks are spaced `T/β`. Each output mark takes the
  newest analysis mark whose grain is complete in time (freshest-grain
  policy ⇒ minimal latency, duration preserved automatically in
  streaming).
* **Formants**: the grain (Hann, analysis half-width `h_a`) is resampled by
  α while being overlap-added (output half-width `h_o = h_a/α`), which
  scales the spectral envelope by α independently of β. `h_a = T` unless
  α > β, then `h_a = α·T/β` so grains still overlap.
* **Unvoiced**: plain 50 %-overlap Hann OLA with fixed 5.3 ms half-width,
  also resampled by α (noise keeps its timing; fricatives get brighter).
* **Gain**: `sqrt(α/β)` for voiced grains (pulse density ×β, pulse energy
  ÷α), 1 for unvoiced.
* Latency: `h_o + h_a` + up to one period (choice of freshest mark), i.e.
  ~15–25 ms for a 100–130 Hz voice; unvoiced ~11.5 ms.

### Intonation map
`ref` = slow EMA (≈2 s of voiced audio) of input log-F0, seeded at 120 Hz.
Auto mode: `out = log(target_hz) + (1+expand)(log f0 − ref)`.
Fixed mode: `out = ref + semitones + (1+expand)(log f0 − ref)`.
β = exp(out − log f0), clamped to [0.5, 3].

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
   — runs the DSP inside its process callback and pushes into SPSC rings.
2. **virtual mic** (`media.class = Audio/Source`, `node.name =
   safyre_voice`, description "Safyre Voice", `priority.session = 0` so it
   never becomes the default source). Not autoconnected; apps pick it.
3. optional **monitor** (`Stream/Output/Audio`, autoconnect to default or
   chosen sink).

All nodes belong to our client, so PipeWire removes them when the process
exits or crashes — nothing to clean up, nothing persistent.
Requested quantum `node.latency = 128/48000` (configurable). Ring drift
control: before a read, if more than two quanta are queued the excess is
dropped; underruns output silence.

## Program modes
* GUI (default): eframe/egui window, greyscale, centred column (oval drop
  safe), settings in `~/.config/safyre-voice/settings.json`.
* `--headless [--preset P]`: engine only, Ctrl-C to quit.
* `--process in.wav out.wav [--preset P]`: offline, same DSP and block size.
* `--analyze file.wav`: F0 median, formant F1/F2 (LPC), RMS, DC, HF/clicks.
* `--measure-latency`: in-process end-to-end loopback measurement through a
  temporary null sink (removed afterwards).

## Verification
Unit tests per DSP block (tracker accuracy, duration, formant ratio, no
NaN/clipping, click/HF metric, loudness), synthetic glottal vowels and
espeak-ng male speech processed offline and analysed, RTF benchmark, live
loopback through PipeWire with test nodes removed afterwards.
