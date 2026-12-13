# Safyre Voice

Live voice changer for Linux (PipeWire), both ways: **Feminine** and
**Masculine**. It shows up as a
microphone called **Safyre Voice** that Discord, OBS, browsers and any other
app can pick. Two engines: **Natural**, pure DSP on the CPU (about 3 % of
one core, about 12 ms from microphone signal to virtual mic for voiced
speech), and an optional **Neural voice** (the LLVC model, one fixed female
voice, about 28 ms; Feminine only; see below). Both figures exclude the microphone's own
buffering.

## Use

```sh
cargo build --release
target/release/safyre-voice                 # window
target/release/safyre-voice --headless --preset natural
```

Then choose **Safyre Voice** as the input device in your app. The engine's
nodes belong to the running process, so the virtual mic disappears when the
program exits or crashes; nothing is left behind and default devices are
never changed (the virtual mic has `priority.session = 0`).

Window: the big circle switches the effect on/off (off = your own voice
passes through, so the virtual mic keeps working). **Tune to my voice**
listens to you read a sentence (~6 s) and sets the pitch target and
formant shift for your voice. Presets **Natural**, **Calm** (Natural
with your own intonation range), **Soft**, **Bright**, **Subtle**; sliders for pitch (target in Hz or
semitones), formants, melody (intonation range), breath, brightness and,
under *More settings*, low formants (extra F1 lift), chest, de-ess, noise
gate and output level. Only one copy runs at a time; if PipeWire restarts
or the microphone disappears the window says so and reconnects. *Hear
myself* sends the result to headphones. Settings are saved to
`~/.config/safyre-voice/settings.json`.

Other modes:

```
safyre-voice --process IN.wav OUT.wav [--preset P] [--set key=value]...
safyre-voice --analyze A.wav [B.wav...]   F0, LPC formants, level, DC, HF; B vs A ratios
safyre-voice --eval CORPUS [--preset P] [--room SNR,RT60[,LEVEL]] [--calibrate]
                                          female/naturalness metrics on real speech
safyre-voice --metrics A.wav...           HNR, jitter, shimmer, roughness, ticks
safyre-voice --list-devices               PipeWire node names for --input / settings
safyre-voice --headless [--input NODE] [--monitor] [--seconds S]
safyre-voice --measure-latency [--stimulus FILE.wav] [--set neural=true]
                                          end-to-end test through the PipeWire graph
                                          (the neural voice is timed on a speech file)
safyre-voice --bench [--set neural=true]  DSP real-time factor (+ time per model chunk)
safyre-voice --fetch-model [llvc|llvc_nc] download, verify and convert the neural model
safyre-voice --synth OUT.wav              synthetic 110 Hz male vowels
```

`scripts/install-user.sh` adds a launcher to `~/.local/share/applications`
pointing at this checkout's release binary (`--remove` undoes it).

## Masculine

The **Feminine | Masculine** choice above the presets picks the direction.
Each side keeps its own voice settings (pitch, formants, melody, tone,
preset); devices, monitor, gate, output and the neural choice are shared.
Settings files from before keep working as Feminine.

* Natural engine only: the neural model is one female voice, so in
  Masculine its switch is greyed out ("Neural voice is feminine only").
* Presets **Natural** (115 Hz, formants −13 %), **Deep** (105 Hz, −16 %),
  **Soft** (125 Hz, −10 %), **Subtle** (135 Hz, −6 %), with more chest and
  less brightness. Sliders: pitch 80–150 Hz (or −14…0 st), formants
  −20…0 %.
* **Tune to my voice** picks a 105–130 Hz target and formants −8…−20 % from
  the speaker's own pitch and formants (against the average woman of the
  test corpus).
* Lowering past an octave works (a 250 Hz voice to 105 Hz): when lowering,
  each pitch grain stays about one input period wide.
* Command line: `--masculine` before `--preset` (e.g. `--process IN OUT
  --masculine --preset Deep`, `--eval CORPUS --masculine`).
* Measurements: `docs/results.md`, "Masculine".

## How it sounds female

* **Pitch**: pitch-synchronous overlap-add (TD-PSOLA). A YIN tracker finds
  the period; analysis marks follow each glottal cycle (cross-correlation);
  output grains are spaced `T/β`. *Target pitch* mode learns your median F0
  within the first half second and moves it to the target (default 200 Hz),
  so a 100 Hz voice gets ~+12 st and a 130 Hz voice ~+7 st.
* **Formants**: each pitch period's grain gets its spectral envelope
  warped upward by α (default 1.15) while its harmonic fine structure
  stays, which moves the vocal-tract resonances up independently of
  pitch: this is what makes it a woman's voice rather than a sped-up
  man's. The first formant region moves a further ×1.15, as in real
  female voices, where F1 differs most.
* **Smoothness**: consecutive output cycles crossfade between neighbouring
  input cycles instead of repeating/skipping them, the output period is
  smoothed (no inherited jitter) and cycle-to-cycle level wobble is evened
  out (less roughness).
* **Colour**: less chest (low shelf), more brightness (high shelf), optional
  aspiration noise that follows the voice envelope, wider intonation,
  de-esser, a zero-latency limiter, input high-pass and noise gate
  (closes when the level stays below its threshold for a second).

See `docs/design.md` for details and `docs/results.md` for measurements.

## Neural voice

The **Neural voice** switch (under the power circle; `--set neural=true`
headless) replaces the pitch shifter with LLVC, a small streaming
voice-conversion network that turns any speaker into **one fixed female
voice** (the model's target speaker; it cannot be tuned to another voice).
It works at 16 kHz, so the voice is wideband speech
(nothing above 8 kHz), and it adds delay: about **28 ms** end to
end at quantum 128 (Natural: about 12 ms), because the model works on
13 ms chunks in its own thread. CPU: about 3.4 ms per 13 ms chunk on one
big core (≈ 26 %).

* **Download on first use**: the weights are not shipped. The window
  offers "Download neural voice" (39 MB from Hugging Face); headless:
  `safyre-voice --fetch-model [llvc|llvc_nc]`. The file is checked
  against a pinned sha256 and converted to `~/.local/share/safyre-voice/models/`.
  Nothing is downloaded without that click / command.
* **Full / Light** (*More settings*): `llvc` (default) and `llvc_nc`, the
  model's smaller variant without the causal convolution prenet.
* While it is on (and the model is loaded), the **tone** sliders (breath, brightness, chest, de-ess,
  gate, output) still work; the **voice** sliders (pitch, formants,
  melody, low formants), the presets and *Tune to my voice* are greyed
  out, their values kept for when you switch back.
* The model thread asks for real-time priority (directly, else through
  rtkit, which PipeWire uses too). With it, a 10-minute test with all
  cores busy compiling had no glitches. Without it (no rtkit), heavy CPU
  load makes the thread fall behind. The output then fades to silence
  for that moment, never to your unconverted voice, and the window
  counts these events.

## Testing

```sh
cargo test                                   # DSP unit tests
scripts/make-samples.sh /tmp/sv              # espeak-ng male speech + vowels
scripts/live-test.sh IN.wav OUT.wav natural  # through PipeWire, no device changes
scripts/neural-headless.sh IN.wav          # neural voice through PipeWire, status line
scripts/fetch-corpus.sh DIR                  # CMU ARCTIC real speech (not in repo)
target/release/safyre-voice --eval DIR       # converted male vs real female
target/release/safyre-voice --measure-latency
```

## Licence

MIT

## Credits

* **LLVC** (Low-latency Low-resource Voice Conversion), © 2023 Koe AI,
  MIT licence, https://github.com/KoeAI/LLVC (the original repository is
  now offline). The network is re-implemented in Rust here.
* **Model weights**: Hugging Face `KoeAI/llvc_models`, MIT licence. They
  are downloaded by the user (`--fetch-model` or the window's button) and
  are not redistributed with this program.
* **CMU ARCTIC** speech databases, © 2003 Carnegie Mellon University,
  used for tests and measurements only (fetched by
  `scripts/fetch-corpus.sh`, not stored in this repository).
