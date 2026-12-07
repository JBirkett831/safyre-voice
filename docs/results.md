# Measurements (2026-12-07, Apple M2, Fedora Asahi, PipeWire 1.6.12)

## Latency

`safyre-voice --measure-latency` runs the real engine inside the PipeWire
graph: a temporary virtual source plays test signals, the engine captures it,
and a recorder stream records the "Safyre Voice" virtual mic, all in one
driver group. Latency = time between the signal crossing a threshold in the
test source and in the recording (median of 8–9 events).

| quantum | bypass (buffering only) | unvoiced (noise burst) | voiced (level step inside a 110 Hz vowel), before → now |
|--------:|------:|------:|------:|
| 64      | 1.3 ms | 11.4 ms | 20.8 → 17.4 ms |
| 128 (default) | 2.7 ms | 11.4 ms | 20.9 → 18.1 ms |
| 256     | 5.4 ms | 11.4 ms | 22.2 → 18.4 ms |

"Before" is 82a3c78; "now" has 0.75-period grains and the grain crossfade
(see the real-speech section). Algorithmic part: unvoiced grains
`h_o + h_a` = 256 + 294 samples (11.5 ms); voiced grains about
`h_o + h_a + 0.5·T`. Because grains are taken from the newest complete input, a larger
quantum mostly replaces algorithmic delay rather than adding to it.
Not included: microphone hardware/driver latency (PipeWire reports it as
`capture_delay`; the Apple built-in mic path goes through the Asahi DSP
filter chain) and whatever buffering the consuming app adds.

## CPU

* `--bench`: 10 s of speech-like audio in 0.29 s → real-time factor 0.029
  (2.9 % of one core; 1.5 % before the per-grain envelope warp); worst
  128-frame block 240–370 µs of a 2667 µs budget.
* Live headless engine, 128 quantum, processing speech: 3.9 % of one core
  for the whole process (`/proc/PID/stat` utime+stime over 10 s).

## Pitch and formants (offline, Natural preset unless noted)

Samples: espeak-ng male voices at two pitches (`scripts/make-samples.sh`) and
synthetic Rosenberg-pulse vowels /a i æ u/ at 110 Hz with Peterson–Barney
male formants. "Warp" is the spectral-envelope scale factor found by aligning
average LPC envelopes on a log-frequency axis (expected ≈ formant ratio α =
1.15 for Natural; LPC reads slightly differently across very different F0).

| input | in F0 median | out F0 median (p10–p90) | shift | warp |
|---|---:|---:|---:|---:|
| espeak en-us+m3 -p50 | 102.9 | 191.4 (164–225) | +10.7 st | 1.161 |
| espeak en+m1 -p50 | 92.5 | 191.3 (164–221) | +12.6 st | 1.166 |
| espeak en-gb+m4 -p50 | 99.8 | 189.0 (154–222) | +11.0 st | 1.175 |
| espeak en-us+m3 -p30 | 87.4 | 186.9 (153–228) | +13.2 st | 1.159 |
| synthetic vowels 110 Hz | 110.0 | 197.6 (187–212) | +10.1 st | 1.129 |

Presets on espeak en-us+m3 -p50: Soft 180.6 Hz / warp 1.12, Bright 203.9 Hz /
1.21, Subtle 168.2 Hz / 1.08. All outputs are in the typical female range
(165–255 Hz median).

Formant shift alone (pitch unchanged, α = 1.15): warp 1.148 / 1.163 / 1.169
on the three -p50 espeak voices; unit test on synthetic /æ/: F1 and F2 move
by 1.15 ± 0.05.

Unit tests also check: output F0 = input × 2^(st/12) within 1.5 % (95–130 Hz,
0–12 st); formants unchanged when only pitch moves; timing drift < 2 ms over
1.3 s; voiced level step latency 10–23 ms; no NaN/out-of-range on noise,
impulses, 70/499 Hz sines with 1–4096 frame blocks.

## Listen-proxy checks

* Clicks at grain boundaries: synthetic vowels (band-limited to 7 kHz) give 0
  HF bursts above 14 kHz and < −50 dB energy above 14 kHz for (7 st, 1.15),
  (5 st, 1.10), (10 st, 1.20), (4 st, 1.25).
* espeak speech: energy above 17 kHz −70 to −73 dB (input −86 dB). The few
  "HF bursts" counted above 17 kHz come from the output limiter on the
  hottest peaks (espeak peaks at −1.6 dBFS); with 6 dB less output there are
  none.
* DC: |mean| < 5e-5 on all outputs (an 80 Hz high-pass after the shifter
  removes the sub-F0 leakage of formant-warped grains).
* Loudness: active level within 0.5 dB of the input on speech, within 2 dB on
  vowels and noise.

## Live path

`scripts/live-test.sh` (temporary pw-cat virtual source → headless engine →
pw-record on the virtual mic): espeak en-us+m3 -p50 comes out at 190.1 Hz
median, warp 1.160 (offline: 191.4 Hz, 1.161), no underruns, no dropped
samples. Default sink/source metadata identical before and after all tests;
no test nodes left.

## Not tested

* A live human voice through a real microphone (CMU ARCTIC studio
  recordings are real voices, see below, but not a live mic/room).
* Real apps (Discord/OBS/browser) selecting the virtual mic; pw-record did.
* The Apple built-in mic path end to end, and the "hear myself" monitor by ear.
* The window was checked in an offscreen meniscus drop (screenshot), not
  clicked by a person.

## Real speech (CMU ARCTIC), objective female/naturalness metrics

Corpus: `scripts/fetch-corpus.sh DIR` (CMU ARCTIC, free licence, not stored
in the repo). Test: 30 sentences each of 5 male (bdl rms jmk awb ksp) and 2
female (slt clb) speakers. Gender classifier training: 30 *other* sentences
of 3 other male (ahw fem rxr) and 4 other female (eey ljm lnh axb) speakers.
Run: `safyre-voice --eval DIR --preset natural [--set k=v] [--out DIR]`
(~1 min). Columns:

* F0 median and inter-quartile range (semitones) of the YIN track.
* F1–F3: medians of per-frame LPC peaks (order 12 at 12 kHz). LPC reads
  formants toward harmonics at high F0, so compare converted with real
  female (similar F0), not with real male.
* tilt: long-term average spectrum slope 300 Hz–5 kHz over voiced frames.
* HNR: from the normalised autocorrelation at the period lag (40 ms frames).
* jitter/shimmer: local, cycle by cycle (cross-correlation period marks).
* female %: diagonal 8-component GMMs (male vs female) on 12 MFCCs plus
  log F0, and on MFCCs only ("timbre"); % of voiced frames, and % of
  utterances whose mean log-likelihood ratio is female. On the held-out
  real test speakers this classifier is right on 86 % (male) / 90 %
  (female) of frames and 100 % of utterances.
* flux: median positive log-spectral flux between 10 ms voiced frames.
* ticks: 1 ms frames of the >2 kHz band ≥ 8 dB above everything 3–12 ms
  around them (clicks; glottal pulses and plosive bursts don't count);
  per second of active speech, and per voicing on/off edge. *New ticks*:
  output ticks with no input tick at the matching time.
* doubling: % of voiced frames whose correlation at 2T beats T by > 0.02
  (period doubling / alternating grains). SHR: energy at half-harmonics
  vs harmonics (1–4 kHz band, dB; at male F0 the 40 ms window leaks, so
  only converted vs female is meaningful).
* >12 kHz: energy above 12 kHz (the corpus has none: artefacts/limiter).

### Baseline (82a3c78, Natural preset, quantum-128 blocks)

| group | files | F0 med Hz | F0 IQR st | F1 | F2 | F3 | tilt dB/oct | HNR dB | jitter % | shimmer % | female % (F0+MFCC) frames/utts | female % (MFCC only) frames/utts | flux dB | ticks /s | ticks per voicing edge | doubling % | SHR dB | >12 kHz dB | new ticks /s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| real male | 150 | 115 | 4.0 | 378 | 1825 | 2906 | -8.8 | 12.4 | 2.03 | 8.3 | 14 / 0 | 28 / 10 | 2.25 | 1.71 | 0.073 | 3.0 | -12.4 | -76 | – |
| real female | 60 | 185 | 2.5 | 554 | 2005 | 3168 | -10.0 | 18.2 | 1.42 | 5.0 | 90 / 100 | 81 / 100 | 2.37 | 0.93 | 0.063 | 0.6 | -31.1 | -75 | – |
| converted male | 150 | 185 | 3.6 | 435 | 1901 | 3073 | -6.5 | 10.8 | 2.07 | 7.2 | 73 / 100 | 64 / 87 | 2.32 | 0.69 | 0.015 | 1.7 | -21.2 | -58 | 0.16 |

```
converted, per speaker: female % frames F0+MFCC / MFCC only, F0 median
  awb: 81 / 76  F0 188
  bdl: 81 / 74  F0 187
  jmk: 74 / 64  F0 183
  ksp: 67 / 49  F0 187
  rms: 64 / 56  F0 178
```

### After this round (Natural preset)

| group | F0 Hz | F0<140 % | F1 | F2 | F3 | HNR dB | jitter % | shimmer % | female % F0+MFCC frames/utts | female % MFCC-only frames/utts | ticks/s | doubling % | SHR dB | new ticks/s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| real male | 115 | 91.3 | 378 | 1825 | 2906 | 12.4 | 2.03 | 8.3 | 14 / 0 | 28 / 10 | 1.71 | 3.0 | -12.4 | – |
| real female | 185 | 5.0 | 554 | 2005 | 3168 | 18.2 | 1.42 | 5.0 | 90 / 100 | 81 / 100 | 0.93 | 0.6 | -31.1 | – |
| train female (4 other speakers, other text) | 201 | 13.4 | 373 | 1968 | 3017 | 14.4 | 2.00 | 5.8 | 90 / 100 | 88 / 100 | 1.32 | 1.4 | -27.1 | – |
| converted, baseline 82a3c78 | 185 | – | 435 | 1901 | 3073 | 10.8 | 2.07 | 7.2 | 73 / 100 | 64 / 87 | 0.69 | 1.7 | -21.2 | 0.16 |
| **converted, now** | 185 | 7.5 | 537 | 2023 | 3184 | 11.5 | 1.95 | 6.8 | 80 / 100 | 73 / 99 | 0.71 | 1.4 | -22.7 | 0.16 |

Per speaker now (female % F0+MFCC / MFCC only): awb 80/75, bdl 83/79,
jmk 84/77, ksp 80/64, rms 75/70 (baseline 81/76, 81/74, 74/64, 67/49,
64/56). Other presets now: Soft 74/68 % (F0 176 Hz), Bright 87/79 %
(198 Hz), Subtle 53/57 % (163 Hz; meant to be in between).

Formants, LPC tilt and HNR differ a lot between speakers and texts (the
training females read other sentences: their F1 median is 373 Hz), so
the formant comparison that matters is converted vs real female on the
same sentences: F1/F2/F3 now within 3 %/1 %/1 % of it (baseline −21 %,
−5 %, −3 %).

Steps, each measured on the full eval (only kept ones are in the code):

| change | result | kept |
|---|---|---|
| F1-region envelope lift ×1.15 on top of α 1.15 (per-grain cepstral warp) | F1 435→522 Hz, MFCC-only female 64→73 % frames, 87→99 % utterances | yes |
| same with ×1.25, or α 1.20 | F2/F3 overshoot the real female by 2–3 %; classifier a little higher (76–79 %) | no (overfits the classifier) |
| fade the warped grain's outer 20 % | >12 kHz artefact energy back from −50 to −58 dB | yes (part of the warp) |
| grain crossfade at constant delay h_o+h_a+0.5T | HNR +0.9 dB, jitter −0.25, SHR −2.3 dB; latency +0.4 ms | yes |
| crossfade delay 1.0 T / 0.75 T | a little smoother still, but +5 ms / +2 ms latency | no |
| grains 0.75 T (with zero-mean grains) | HNR +0.5 dB, jitter −0.16, shimmer −0.5; voiced latency −2.4 ms | yes |
| grains 1.5 T | HNR 8.8 dB, jitter 2.5 %, +7 ms latency | no |
| brightness 0 dB instead of +3 | tilt closer to the test females but the training females are brighter; female % equal | no (no clear win) |
| breath 0 / 0.35 (old noise path) | female 71 % / 75 % (0.15: 73 %) | default unchanged |
| breath inside the grains (glottal-synchronous, envelope-shaped) | female 71–73 % vs 73 % with the simpler path, HNR lower | no |
| offset: unvoiced path continues from the last voiced grain | more ticks (0.71→0.98/s, new ticks 0.16→0.28/s) | no |
| marks pulled to the energy peak | neutral to slightly worse jitter | no |

Live path with the new chain (`scripts/live-test.sh`, bdl_a0001): F0 194
Hz, HNR 7.9 dB, jitter 1.85 %, same as offline (196 Hz, 8.0 dB, 2.13 %);
no test nodes left.
