# Masculine mode — design (short)

_2026-12-12. Approved by the owner in conversation._

## Why

Safyre Voice only goes male → feminine. The owner wants a female → masculine
option too, so people who want a deeper, masculine voice (e.g. trans men) can
use it, live, in the same app.

## Goals

- A **Feminine | Masculine** choice above the presets, remembered between runs.
  Each side keeps its own settings (pitch, formants, melody, tone sliders,
  preset), so switching back loses nothing.
- Masculine uses the **Natural** (DSP) engine: pitch moved **down** to a male
  target, formants moved **down**, more chest, less brightness.
- Masculine presets: **Natural, Deep, Soft, Subtle**.
- **Tune to my voice** in Masculine mode listens to a higher voice and picks a
  masculine pitch target (about 105–130 Hz) and formant ratio.
- Sliders in Masculine mode: pitch target 80–150 Hz (semitone mode: shift
  down, 0 to −14 st), formants 0.80–1.0.
- Virtual mic name unchanged ("Safyre Voice").
- Package summary/description, README and Saf Store text cover both directions.

## Non-goals

- **No masculine neural voice** (owner: "we don't have to do a male neural
  voice"). The only neural model is one fixed female voice. In Masculine mode
  the Neural switch is greyed out with "Neural voice is feminine only"; the
  neural setting is kept for Feminine mode.
- Any change to how Feminine mode sounds.

## Anti-goals

- Switching modes changing or losing the other mode's settings.
- Masculine mode sounding like slowed-down audio (pitch down without formants)
  rather than a man's voice.
- Glitches or more delay than Feminine Natural (~12 ms).

## Approaches considered

- **Masculine neural voice** — rejected by the owner (would need training an
  LLVC model on a rented GPU, ~$25–60; no public male checkpoint exists).
- **Natural engine in the other direction (chosen)** — the pitch shifter
  (TD-PSOLA) and spectral-envelope formant warp already take any ratio; today
  only the limits, presets, calibration and GUI assume up.

## Calls made by Claude

- Settings file keeps one shared block (device, monitor, quantum, neural on/off)
  plus a `feminine` and a `masculine` voice block; old settings files load as
  the feminine block with Feminine chosen.
- The masculine "extra F1 lift" (low formants) becomes a lowering (range
  0.85–1.0, default ~0.92), mirroring real male F1.
- Masculine defaults: target 115 Hz, formant 0.87, chest +3 dB, brightness
  −2 dB, breath 0, intonation 0 (Deep: 100 Hz, 0.84; Soft: 125 Hz, 0.90, less
  chest; Subtle: 135 Hz, 0.94). Values tuned by measurement in testing.
- Evaluation: `--eval` gains a masculine direction: real female speech in,
  scored with the same male/female classifier for % male, plus the same
  naturalness and tick measures. Target: majority of utterances classified male
  with tick rates no worse than real speech + Feminine mode's margin.

## Left to the builder

Exact preset values and calibration formula (tuned on CMU ARCTIC female
speakers), GUI layout of the two-way choice in the existing look.
