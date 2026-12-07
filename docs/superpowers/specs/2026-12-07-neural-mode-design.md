# Neural voice mode (LLVC) — design

Date: 2026-12-07. Status: approved approach (option 1, slider option A,
glitch-free over latency); this document awaits owner approval.

## Why

The owner's verdict on the DSP engine after real use: "robotic and
unrealistic". Five rounds of DSP tuning plateaued on objective proxies. A
listening test of the released LLVC model (Koe AI, MIT) on three CMU ARCTIC
male speakers: the owner preferred both `llvc` and `llvc_nc` over the DSP
Natural preset. Goal: let the owner use that voice live (Discord, OBS, …)
through the existing "Safyre Voice" virtual mic.

## What exists (spike, uncommitted, to be kept)

* `src/neural/llvc.rs` — pure-Rust streaming forward pass of LLVC `Net` in
  eval mode for both released checkpoints. 16 kHz, 208-sample chunks (13
  frames × L = 16), each fed with the previous chunk's last 32 samples, all
  context buffers carried, exactly like `infer.py --stream -n 1`.
  **Verified** against PyTorch (eval mode, the repo's own model.py): max
  |diff| < 1e-6, 114–123 dB SNR on 3 files × 2 models. ~3.4 ms per chunk on
  one Avalanche core (3.8× real time), single-threaded, but it allocates
  per chunk (Vec in encoder/decoder) — fine on a worker thread, still worth
  removing.
* `scripts/llvc-convert.py` — stdlib-only .pth → `.llvc` (flat f32 format,
  documented in the script).
* `--process IN OUT --neural FILE.llvc [--native-rate]` CLI hook.
* Weights: Hugging Face `KoeAI/llvc_models`, MIT,
  `models/checkpoints/{llvc,llvc_nc}/G_500000.pth`, sha256
  `cceb7ab9621f84d62d283725ae3281cacb04f762d6a088fe3e97c1a29d4b8c0e` (llvc),
  `0e034098420b7bec24298b5473423c56d69dfa29546b08b212fc883688a9ae35`
  (llvc_nc), 39 MB each. Target voice: one female speaker ("f_8312"); not
  changeable without GPU retraining. The original GitHub repo KoeAI/LLVC is
  gone (404); code mirror `ishine/LLVC` (MIT, Koe AI copyright).

## Goals

1. A **Neural voice** toggle in the window (and `neural` setting for
   headless/CLI). Off = today's engine, bit-for-bit unchanged behaviour.
2. On = microphone → existing input stage (DC/high-pass, noise gate) →
   LLVC → existing tone/output stage (post high-pass, chest and brightness
   shelves, breath, de-ess, on/off wet mix, output level, limiter) →
   virtual mic and *Hear myself*.
3. Voice sliders (pitch target/semitones, formants, melody, low formants)
   and the preset row are **grayed out** while Neural is on; their values
   are kept. Tone sliders (breath, brightness, chest, de-ess, gate, output)
   keep working. *Tune to my voice* is disabled in Neural mode.
4. Model choice in *More settings*: **Full** (`llvc`, default) / **Light**
   (`llvc_nc`).
5. First use: the window offers "Download neural voice (39 MB from Hugging
   Face)"; one click downloads, verifies the pinned sha256, converts to
   `.llvc` in Rust and stores it in `~/.local/share/safyre-voice/models/`.
   Headless/CLI: `safyre-voice --fetch-model [llvc|llvc_nc]`.
6. **Glitch-free beats low latency** (owner decision 2026-12-07). Target
   ≈ 30 ms end-to-end at quantum 128 (expected 28–32 ms: 13 ms chunk +
   ~3.5 ms compute + 1–2 ms resampling + ~5 ms existing buffering +
   margin), measured with `--measure-latency` and reported, not a hard cap.
   The margin is sized so goal 7 holds; the model chunk stays 13 frames.
   The worker tries real-time priority (rtkit / portal) and falls back to
   normal priority with a note in the log.
7. No dropouts/xruns attributable to Neural mode during a 10-minute run;
   worker lateness is detected and counted, never blocks the audio thread.

## Non-goals

* Choosing or training other target voices; GPU/NPU acceleration.
* Pitch/formant control of the neural voice (owner chose option A).
* Restoring the >8 kHz band lost by the 16 kHz model (possible later).
* Changing presets: presets stay DSP presets and do not touch the toggle.

## Anti-goals (failure even if it "works")

* Any change to Natural-mode sound or latency.
* Allocation, locks, file I/O or thread spawning on the audio thread.
* Executing untrusted pickle content: the .pth reader must interpret only a
  whitelisted subset of pickle opcodes/globals (torch tensor rebuild,
  OrderedDict, storages) and reject anything else. Never shell out to
  Python or torch at runtime.
* Silent failure: if the model is missing, fails to load, or the worker
  falls behind, the window says so.

## Approaches considered

1. **Worker thread with lock-free rings (chosen).** The audio callback
   decimates 48 → 16 kHz, pushes into an SPSC ring (`rtrb`, already a
   dependency), the worker runs LLVC per 208-sample chunk and pushes output
   to a second ring, the callback pulls, interpolates 16 → 48 kHz and runs
   the tone stage. Callback cost stays tiny; latency ≈ chunk 13 ms + compute
   ~3.5 ms + resampler delay + safety margin.
2. Inline on the audio thread with quantum 1024 — rejected: ~35–45 ms,
   forces a large quantum on the whole graph, xrun risk.
3. Model work split across callbacks — rejected: fragile, not needed while
   option 1 stays near 30 ms.

## Design

### Signal path (Neural on)

```
mic ─► HP 70 Hz ─► gate ─► ↓3 (48→16 kHz) ─► ring ─► [worker: LLVC] ─► ring
                                                                       │
virtual mic ◄─ limiter ◄─ out gain ◄─ wet mix ◄─ de-ess ◄─ breath ◄─ shelves ◄─ post HP ◄─ ↑3
                              ▲
                     dry = gated input (as today)
```

* `Voice` gets a neural path next to the shifter; `process_block` picks the
  source of `shifted[]` (shifter or neural). Switching crossfades the two
  over ~20 ms; the shifter only runs while Natural is active or fading.
* Resampling: integer-ratio polyphase FIR (3:1 down, 1:3 up), linear phase,
  pass band to ~7 kHz, stop band ≥ 60 dB from 8 kHz. Exact taps are the
  builder's call; report their group delay in the latency budget.
* Output scheduling: the callback starts reading neural output only after
  the ring holds one chunk plus a fixed margin (builder chooses, start with
  one quantum + measured worst compute). If the ring runs dry, output
  fades to **silence** for that gap (≈2 ms fades, never a click) — never to
  the dry signal, which in Neural mode is the owner's unconverted voice
  (builder-check finding; Claude's call) — and a `neural_late` counter
  increments; the window shows it like the existing dropped-samples message.
* Start-up / toggle: switching Neural **on** keeps the Natural shifter
  output playing until the neural ring is primed, then crossfades shifter →
  neural (~20 ms); switching **off** crossfades neural → shifter. The
  existing power-off wet/dry mix is unchanged (off = own voice, as today).
  If no model is loaded the toggle never leaves Natural.
* `Meters.latency` reports the neural path's algorithmic latency when on.
  Pitch readouts: hide in Neural mode (shifter's tracker isn't running).

### Worker thread

* Owned by the engine (`pw` module), spawned/stopped from the control
  thread, never from the RT callback. Holds the `Llvc` model; receives a new
  model (Box) over a channel when the owner switches Full/Light, applied at
  a chunk boundary with `reset()`.
* Waits on input with a short park/unpark or futex-style wakeup from the
  callback (callback side must be wait-free: `Thread::unpark` is fine,
  mutexes are not). Builder may raise the worker's priority if PipeWire's
  RT portal allows it; not required.
* `Llvc::process` made allocation-free (preallocated scratch).

### Model files

* Rust `.pth` reader (zip "stored" entries + whitelisted pickle subset) →
  verified 2026-12-07 with `pickletools` (no execution) on both released
  checkpoints: the only globals are `collections OrderedDict`,
  `torch FloatStorage`, `torch._utils _rebuild_tensor_v2`; opcodes PROTO,
  MARK, STOP, EMPTY_DICT/LIST/TUPLE, TUPLE/1/2/3, SETITEM(S), APPEND(S),
  BUILD, REDUCE, GLOBAL, BINPERSID, BINPUT/BINGET (+LONG_), BININT/1/2,
  BINFLOAT, BINUNICODE, NONE, NEWFALSE. A strict reader (reject any other
  global or opcode anywhere in the pickle) accepts both files.
  in-memory tensors → written as `.llvc` once; the `.pth` is deleted after
  successful conversion. `scripts/llvc-convert.py` stays as an
  alternative/debug tool.
* Download via the system `curl` (present on Fedora; keeps TLS out of the
  binary), to a temp file in the models dir, sha256 check with the `sha2`
  crate, then convert. Progress and errors shown in the window. No download
  without an explicit click / `--fetch-model`.

### Settings

* `Params.neural: bool` (default false), `Params.neural_model: String`
  ("llvc" | "llvc_nc", default "llvc"). Existing settings files load with
  the defaults (serde default, like earlier migrations).
* If `neural` is true but the model file is missing at start, the engine
  runs Natural and the window shows the download offer.

### Window

* "Neural voice" switch placed directly under the power circle / above the
  presets. When on: preset pills and voice sliders drawn disabled with one
  line "The neural voice sets pitch and formants"; *Tune to my voice*
  disabled; tone sliders unchanged.
* *More settings*: "Neural model: Full / Light".
* Download offer / progress / error line under the switch.

### CLI

* `--process` honours `--set neural=true` (and `neural_model`), running the
  model synchronously (no worker) so offline output equals the live chain
  minus scheduling. `--neural FILE` stays for raw-model checks.
* `--fetch-model [llvc|llvc_nc]`, `--measure-latency` and `--bench` work in
  Neural mode. `--measure-latency` in Neural mode uses a recorded-speech
  stimulus (a CMU ARCTIC male sentence, fetched like the eval corpus or
  passed with `--stimulus FILE`) and reports the delay by cross-correlating
  the output's envelope with an offline conversion of the same sentence
  (Claude's call: synthetic buzz/noise stimuli are not speech, so the
  model's onsets on them mean nothing); `--eval` with `--set neural=true` gives the femininity /
  naturalness numbers for comparison with Natural.

## Testing

* Golden test: a short fixed input through `Llvc` matches a stored output
  (generated from the PyTorch-verified Rust port) — skipped with a message
  when the model file is absent (weights are not in the repo).
* .pth reader: converts the downloaded checkpoint to a `.llvc` byte-identical
  to `scripts/llvc-convert.py`'s; rejects a pickle containing a
  non-whitelisted global.
* Resampler: pass-band ripple, stop-band rejection, group delay.
* Engine: Natural output bit-identical with the toggle compiled in and off;
  toggle on/off mid-stream is click-free; worker starvation (simulated slow
  model) fades to dry and counts `neural_late`.
* Live: `--measure-latency` reported (≈ 30 ms expected) at quantum 128; 10-minute
  headless run with zero `neural_late` and zero dropped samples.

## Credits / licences

README gains a credit: LLVC by Koe AI (MIT), weights from Hugging Face
`KoeAI/llvc_models` (MIT), downloaded by the user, not redistributed.

## Left to the builder

Resampler taps, output margin size, scratch-buffer layout, worker wakeup
mechanism, exact widget styling, whether `Llvc` gets further speed-ups.
