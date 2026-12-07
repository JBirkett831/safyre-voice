# Safyre Voice

Live male → feminine voice changer for Linux (PipeWire). It shows up as a
microphone called **Safyre Voice** that Discord, OBS, browsers and any other
app can pick. Pure DSP on the CPU (about 3 % of one core), no neural
models, about 12 ms from microphone signal to virtual mic for voiced speech
(plus the microphone's own buffering).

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
safyre-voice --measure-latency            end-to-end test through the PipeWire graph
safyre-voice --bench                      DSP real-time factor
safyre-voice --synth OUT.wav              synthetic 110 Hz male vowels
```

`scripts/install-user.sh` adds a launcher to `~/.local/share/applications`
pointing at this checkout's release binary (`--remove` undoes it).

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

## Testing

```sh
cargo test                                   # DSP unit tests
scripts/make-samples.sh /tmp/sv              # espeak-ng male speech + vowels
scripts/live-test.sh IN.wav OUT.wav natural  # through PipeWire, no device changes
scripts/fetch-corpus.sh DIR                  # CMU ARCTIC real speech (not in repo)
target/release/safyre-voice --eval DIR       # converted male vs real female
target/release/safyre-voice --measure-latency
```

## Licence

MIT
