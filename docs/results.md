# Measurements (2026-12-07, Apple M2, Fedora Asahi, PipeWire 1.6.12)

## Latency

`safyre-voice --measure-latency` runs the real engine inside the PipeWire
graph: a temporary virtual source plays test signals, the engine captures it,
and a recorder stream records the "Safyre Voice" virtual mic, all in one
driver group. Latency = time between the signal crossing a threshold in the
test source and in the recording (median of 8–9 events).

| quantum | bypass (buffering only) | unvoiced (noise burst) | voiced (level step inside a 110 Hz vowel) |
|--------:|------:|------:|------:|
| 64      | 1.3 → 0.1 ms | 11.4 → 10.1 → 10.2 ms | 20.8 → 17.4 → 15.9 → 12.1–12.4 ms |
| 128 (default) | 2.7 → 0.1 ms | 11.4 → 8.8 → 9.0 ms | 20.9 → 18.1 → 13.8 → 11.9–12.0 ms |
| 256     | 5.4 → 0.1 ms | 11.4 → 6.2 → 6.3 ms | 22.2 → 18.4 → 13.7 → 11.6–11.7 ms |

Voiced column: 82a3c78 → 0e074af (0.75-period grains, grain crossfade) →
2d7b492 (triggered virtual mic, see "Round 3" below) → now (spectral
formant warp with 0.6-period grains, "Round 4"; two runs each; round 5
re-measured 11.6–12.0 ms at 128 and 11.9–12.4 ms at 64, unchanged). Bypass and unvoiced:
0e074af → now. The test source is a virtual node inside the graph, so
these numbers exclude the capture device's own period (≈ one quantum with
a real microphone): with it, 64 / 128 / 256 come to about 13.5 / 14.7 /
17 ms voiced, so 64 or 128 are the sensible settings (128 stays the
default: more headroom against xruns). Algorithmic part: unvoiced grains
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

## Round 3 (2026-12-07): roughness, onsets, latency, rooms, calibration

Same corpus and `--eval` as above (Natural preset). New eval output lines:
*voicing onsets* (input voicing starts with ≥ 53 ms of voice after ≥ 11 ms
of silence; median time until the output tracker reports a pitch above
1.3× the input's, which includes the output tracker's own lag),
*dropouts* (active input frames whose output is > 20 dB quieter, i.e.
speech the gate cut), *pauses out/in*, voicing edges. `--room SNR,RT60[,LEVEL]`
convolves the test files with a synthetic RIR (direct path, exponential
noise tail 4 dB below it) and adds pink noise; `--calibrate` tunes each
test speaker on their first three sentences.

### Before / after

| | F0 Hz | F0 IQR st | F0<140 % | F1 | F2 | F3 | HNR dB | jitter % | shimmer % | SHR dB | doubling % | female % F0+MFCC / MFCC (frames) | ticks/s | onset ms |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| real male | 115 | 4.0 | 91.3 | 378 | 1825 | 2906 | 12.4 | 2.03 | 8.3 | -12.4 | 3.0 | 14 / 28 | 1.71 | – |
| real female | 185 | 2.5 | 5.0 | 554 | 2005 | 3168 | 18.2 | 1.42 | 5.0 | -31.1 | 0.6 | 90 / 81 | 0.93 | – |
| converted, 0e074af | 185 | 3.5 | 7.5 | 537 | 2023 | 3184 | 11.5 | 1.95 | 6.8 | -22.7 | 1.4 | 80 / 73 | 0.71 | 32.0 |
| **converted, now** | 190 | 3.1 | 5.3 | 541 | 2035 | 3192 | 13.2 | 1.45 | 6.2 | -26.4 | 1.3 | 85 / 74 | 0.64 | 24.0 |
| now + "Tune to my voice" per speaker | 192 | 3.5 | 5.0 | 557 | 2057 | 3240 | 12.9 | 1.46 | 6.2 | -26.2 | 1.4 | 86 / 76 | 0.65 | 24.0 |

Utterance-level female stays 100 % (F0+MFCC) / 99 % (MFCC only). Per
speaker now (F0+MFCC / MFCC only): awb 85/77, bdl 86/80, jmk 87/78,
ksp 84/65, rms 78/69; with calibration awb 87/79, bdl 89/83, jmk 87/78,
ksp 84/66, rms 82/74.

### Where the roughness came from (attribution, 0e074af code)

| setting | HNR dB | jitter % | shimmer % |
|---|--:|--:|--:|
| input (real male) | 12.4 | 2.03 | 8.3 |
| identity: 0 st, formant 1, no F1 lift, flat colour, no breath | 12.6 | 2.35 | 9.1 |
| pitch only (formant 1, no lift, flat, no breath) | 13.5 | 2.07 | 6.5 |
| formant only (0 st), Natural colour | 11.0 | 1.85 | 8.8 |
| Natural, no F1 lift | 12.0 | 1.92 | 6.6 |
| Natural, breath 0 | 11.6 | 1.96 | 6.8 |
| Natural, intonation 0 | 12.3 | 1.77 | 6.8 |
| Natural | 11.5 | 1.95 | 6.8 |

The analysis/resynthesis itself is not biased on HNR (identity 12.6 vs
input 12.4) but adds jitter (+0.3) from integer mark spacing. The HNR
deficit vs the real female comes from the formant warp (≈ 1.5 dB from the
grain resampling, 0.5 dB from the per-grain F1 lift) and the intonation
expansion (0.8 dB), not from breath noise. The real female's 18.2 dB is
partly the speakers (the four training females read at 14.4 dB).

### Steps (each measured on the full eval; only kept ones are in the code)

| change | result | kept |
|---|---|---|
| output period smoothing, one-pole 0.5 / 0.7 / **0.8** / 0.85 / 0.9 per grain | HNR 12.4 / 12.8 / **13.2** / 13.5 / 13.9 dB, jitter 1.59 / 1.46 / **1.37** / 1.28 / 1.24 %, SHR −24.7 … −26.5 dB, female 81–83 % | 0.8 (jitter at the real female level; stronger smoothing makes it flatter than a real voice and slows pitch following) |
| hop from the crossfaded cycles' period instead of the newest mark's | identical numbers (the crossfade target is almost always next to the newest mark) | no |
| per-grain envelope (F1 lift) smoothed over grains, 0.5 | no change | no |
| cepstral lifter 0.35 T instead of 0.6 T | HNR −0.3, F1 −35 Hz, female −4 % | no |
| shimmer: grain gain toward a smoothed grain level (k 0.5, strength 1, ±3.5 dB jumps pass) | shimmer 6.7 → 6.3 %, rest unchanged | yes |
| same with k 0.3 | shimmer 6.0 %, HNR −0.2 dB | no |
| fast onset: 2-period NCC check while unvoiced (0.9 / 0.8) | octave errors: F0 175 / 168 Hz, F0<140 9.6 / 16 %, doubling 3.9 / 5.9 % | no |
| fast onset: accept 1 YIN frame with aperiodicity < 0.1 | onset 32 → 29.3 ms, F0<140 −0.3 | (part of the next) |
| + while unvoiced, YIN on the newest 96 / **64** samples (12 kHz) + longest lag, aperiodicity < 0.1 | onset 26.7 / **24.0** ms, F0<140 5.6 / 5.9 %, HNR 13.1 / 12.9, female 83 / 84 % | 64 |
| same, aperiodicity < 0.07 | same as 0.1 | no |
| melody (intonation expansion) 0.2 → **0.1** / 0 | female 85 / 86 %, HNR 13.2 / 13.5, F0 IQR 3.1 / 2.8 st | 0.1 (0 measures best, but CMU females read flatly; the slider is there) |
| triggered virtual mic (`PW_STREAM_FLAG_TRIGGER`, triggered from the capture callback) | one quantum less everywhere (table at the top); no underruns at 64/128/256 | yes |

### Rooms (simulated laptop mic)

`--room SNR,RT60,LEVEL`; "real" rows are the same rooms applied to the
real test speakers.

| room | gate | dropouts % | pauses out/in dB | converted F0 / F0<140 % | doubling % | female % F0+MFCC / MFCC | real female F0+MFCC / MFCC |
|---|---|--:|--:|--:|--:|--:|--:|
| 30 dB, 0.3 s, −35 dBFS | old (−55 dBFS, 6 dB, 80 ms) | 3.27 | −6.6 | 189 / 4.8 | 1.6 | 87 / 79 | 92 / 83 |
| 30 dB, 0.3 s, −35 dBFS | −60, 12 dB, 200 ms | 0.36 | −3.9 | 189 / 4.6 | 1.4 | 87 / 80 | |
| 30 dB, 0.3 s, −35 dBFS | −65, 12 dB, 200 ms | 0.01 | −2.8 | | | | |
| 30 dB, 0.3 s, −45 dBFS | old | 5.66 | −8.4 | | | | |
| 30 dB, 0.3 s, −45 dBFS | **−60, 12 dB, 200 ms (new default)** | 2.06 | −5.1 | 189 / 4.3 | 1.4 | 87 / 80 | |
| 30 dB, 0.3 s, −45 dBFS | −65, 12 dB, 200 ms | 1.78 | −4.9 | | | | |
| 30 dB, 0.3 s, −45 dBFS | off | 0.01 | – | | | | |
| 20 dB, 0.4 s, −35 dBFS | new default | 0.00 | 0.0 (noise above the gate) | 190 / 4.1 | 1.2 | 89 / 82 | 94 / 83 |

No octave errors or chopping from noise/reverb: converted F0<140 % stays
at the real female's level (4–5 %), doubling ≈ the real female's, onsets
are found as fast as in the dry corpus (21–24 ms); ticks 0.01–0.03 /s
(the noise masks them). An adaptive gate (threshold 10 dB above a tracked
noise floor, closing 6 dB above it) cut more speech (4.3–5.0 %) and was
dropped. In a 20 dB SNR room the noise sits above any sensible gate
threshold, so the gate stays open; that is better left to the calling
app's noise suppression than to a gate that would chop speech.

### Calibration ("Tune to my voice")

Rule (src/calib.rs): target 200 Hz × sqrt(F0/118 Hz) within 200–225 Hz;
formant ratio 1.15 × sqrt(vocal-tract factor) within 1.15–1.22, the
factor from median LPC F2/F3 vs the corpus male average. A first version
that also lowered the target (to 185 Hz) and the formant shift (to 1.08)
for some speakers made them less female (overall 79/72 %, jmk 72/68,
rms 71/74): the LPC formant estimate over three sentences is not reliable
enough (jmk reads F2 2426 Hz), and low voices need the full target, so
both are only raised now.

### Other numbers

* Presets now (female % F0+MFCC / MFCC, F0): Soft 79/69 % (181 Hz), Bright
  88/79 % (202 Hz), Subtle 58/58 % (167 Hz).
* `--bench`: real-time factor 0.0295, worst 128-frame block 263 µs.
* Live (`scripts/live-test.sh`, bdl_a0001): F0 202 Hz, HNR 9.8 dB, jitter
  1.90 %, no xruns or drops (offline same file: 204 Hz, 9.3 dB, 2.37 %).
  Defaults unchanged, no test nodes left.
* Window: offscreen meniscus drop screenshot with the new *Tune to my
  voice* button, everything inside the oval.
* Not done: the "voiced-but-unshifted" onset column always reads 0 ms (the
  output tracker only reports voicing once the shifted pitch dominates its
  window), so the onset delay column is the useful one; real microphone
  and real room still untested.

## Round 4 (2026-12-07): spectral formant warp, faster onsets, review fixes

Same corpus and `--eval`; "before" is 2d7b492 (end of round 3) measured
again with the round-4 eval code. Eval changes first (reviewer
findings): *dropouts* now take speech activity from the clean file
(before the simulated room), onsets that never reach the shifted pitch
within 40 frames are reported as "failed" instead of being dropped, and
`--calibrate` scores only sentences it did not tune on (each speaker's
first three are for tuning), with an uncalibrated row on the same files.

### Before / after (Natural preset)

| | F0 Hz | F0 IQR st | F0<140 % | F1 | F2 | F3 | HNR dB | jitter % | shimmer % | SHR dB | doubling % | female % F0+MFCC / MFCC (frames) | ticks/s | onset ms | failed onsets % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| real male | 115 | 4.0 | 91.3 | 378 | 1825 | 2906 | 12.4 | 2.03 | 8.3 | -12.4 | 3.0 | 14 / 28 | 1.71 | – | – |
| real female | 185 | 2.5 | 5.0 | 554 | 2005 | 3168 | 18.2 | 1.42 | 5.0 | -31.1 | 0.6 | 90 / 81 | 0.93 | – | – |
| converted, 2d7b492 | 190 | 3.1 | 5.3 | 541 | 2035 | 3192 | 13.2 | 1.45 | 6.2 | -26.4 | 1.3 | 85 / 74 | 0.64 | 24.0 | 2.4 |
| **converted, now** | 190 | 3.1 | 4.6 | 535 | 2106 | 3266 | 13.6 | 1.55 | 6.1 | -26.4 | 1.2 | 87 / 76 | 0.69 | 21.3 | 1.3 |
| now, Calm (melody 0) | 191 | 2.9 | 4.2 | 537 | 2114 | 3273 | 13.9 | 1.50 | 6.2 | -26.8 | 1.1 | 88 / 76 | 0.69 | 21.3 | 1.5 |
| now + "Tune to my voice" (27 held-out sentences per speaker) | 192 | 3.2 | 4.5 | 548 | 2146 | 3318 | 13.7 | 1.53 | 6.0 | -26.6 | 1.2 | 89 / 78 | 0.64 | 21.3 | 1.5 |
| same 27 sentences without tuning | 190 | 3.1 | 4.6 | 531 | 2102 | 3266 | 13.7 | 1.55 | 6.1 | -26.5 | 1.2 | 87 / 75 | 0.63 | – | – |

Utterance-level female stays 100 % / 99 %. Other presets now (female %
F0+MFCC / MFCC, F0, HNR): Soft 82/74 % (180 Hz, 12.7 dB), Bright 90/79 %
(202 Hz, 13.6 dB), Subtle 59/59 % (167 Hz, 13.3 dB).
Simulated room 30 dB SNR / 0.3 s / −45 dBFS: female 89/81 %, F0<140
3.3 %, dropouts 1.66 %.

Latency (`--measure-latency`, table at the top): voiced 13.8–15.9 →
11.6–12.4 ms; quantum 64 is now within 0.3 ms of 128. Offline voiced
level step (110 Hz vowel, blocks 64/128/256): 14.2/13.6/12.8 →
12.3/11.5/10.3 ms. `--bench`: real-time factor 0.029 (unchanged),
worst 128-frame block 0.19–0.49 ms of 2.67 ms (was 0.22–0.34 ms).
Live (`scripts/live-test.sh`, bdl_a0001): F0 205 Hz, HNR 9.5 dB, jitter
1.42 %, no xruns or drops (offline same file 204 Hz, 9.6 dB, 1.24 %);
default devices unchanged, no test nodes left.

### Steps (each measured on the full eval; only kept ones are in the code)

| change | result | kept |
|---|---|---|
| grains re-checked for completeness after period smoothing; interpolation margin TAPS/2 | reviewer repro: on fast pitch rises grains read up to 85 samples of stale ring audio; now none (test). ticks 0.64 → 0.61 /s, jitter 1.45 → 1.42 % | yes |
| formant shift entirely in the per-grain envelope warp (no resampling), ±12 dB limit, 0.75-period grains | HNR 13.2 → 13.9, but F1 541 → 497, F2 2036 → 2261, jitter 1.42 → 1.68 % | (next rows) |
| same, ±20 dB / ±35 dB limit | F1 531 / 533, F2 2111 / 2095, HNR 13.5 / 13.3, jitter 1.67 % | ±20 dB |
| + 0.65-period grains | HNR 13.7, jitter 1.62, female 87/76 %, −0.1 T latency | (next) |
| + log gain smoothed over grains 0.5 / 0.7 | jitter 1.55 / 1.56 %, HNR 13.6 / 13.4 | 0.5 |
| + 0.6-period grains | same quality (HNR 13.6, jitter 1.55, female 87/76 %), −0.2 T latency vs round 3 | **yes (default)** |
| + period smoothing 0.85 | jitter 1.52 %, HNR 13.8 | no (small, slower intonation) |
| + grain crossfade 0.25 T (latency −0.25 T) | HNR 13.1, jitter 1.78 %, doubling 1.5 % | no |
| resampling mode, crossfade 0.25 T | HNR 12.6, jitter 1.51 % | no |
| spectral with α 1.12–1.13 (to pull F2 back to the real female) | F2 barely moves (2073–2106), F1 drops to 508–532, female 85–86 % | no |
| onset YIN down to 4 / **6** / 8 semitones below the learned F0 | onset 21.3 / **21.3** / 24.0 ms, F0<140 4.5 / **4.7** / 5.3 %, HNR 13.0 / 13.1 / 13.2 | 6 |
| gate: hold counts down whenever below the threshold (reviewer suggestion) | dropouts 30 dB/−45 dBFS room 1.43 → 3.00 %, 20 dB/−45 dBFS 1.20 → 2.62 % (hold 300 ms: 2.69 %), pauses unchanged | no |
| gate: keep the 12 dB hysteresis, close after **1 s** / 0.5 s without crossing the threshold | 1.66 / 2.32 % and 1.37 / 1.95 %; a steady background between the levels no longer holds the gate open (test) | 1 s |
| spectral mode, cepstral lifter 0.75 T / 0.68 T / 0.5 T (default 0.6 T) | HNR 14.4 / 14.2 / 13.0, jitter 1.43 / 1.47 / 1.54 %, but F1 471 / 489 / 519 Hz; on single files F1 falls 20 % (the envelope starts following the harmonics); with boost 1.25 F2 overshoots by 15 % | no |
| grain crossfade 0.35 T / 0.65 T (default 0.5 T, spectral mode) | HNR 13.2 / 13.9, jitter 1.63 / 1.52 %, latency −0.15 T / +0.15 T | no (0.5 kept) |
| Calm preset (Natural, melody 0) | F0 IQR 2.9 st, HNR 13.9, jitter 1.50, female 88/76 % | yes (Natural stays default) |

Trade-off of the spectral warp: HNR +0.4 dB and female +2 % at the same
settings, F0<140 and doubling slightly better, 2 ms less voiced latency;
jitter 1.42 → 1.55 % (real test females 1.42 %, training females
2.00 %), F2/F3 now 5 %/3 % above the real test females (the resampling
path read 1.5 %/0.7 % above), ticks 0.61 → 0.69 /s (real female 0.93).
The resampling path stays available (`--set formant_spectral=false`).

### Latency: why quantum 64 measured more than 128

* Algorithmic: a grain is planned in the block where its first output
  sample falls, from the input up to that block's end, so its content is
  `h_o + h_a − U(0, Q)` old: on average Q/2 less with larger quanta
  (offline 64 vs 128: 0.6 ms). A real microphone adds its own period,
  which more than pays this back.
* Standing ring residue: in one baseline run at 64 one quantum stayed
  queued in the virtual-mic ring for the whole session (ring fill 64,
  +1.3 ms). It is now dropped after 16 reads (not reproduced since, so
  that path is untested live).
* The rest is run-to-run spread of the threshold-crossing measurement
  (≈ ±1 ms between runs at the same quantum).

### Round 3 room numbers with the corrected dropout metric

The round 3 rooms table counted reverb tails and noise in pauses as
speech. With activity from the clean file the round 3 gate (−60 dBFS,
12 dB, 200 ms) cuts 0.18 % (30 dB, 0.3 s, −35 dBFS; was reported 0.36 %),
1.43 % (−45 dBFS; was 2.06 %) and 0.00 % (20 dB, 0.4 s) of the speech
frames; pause levels out/in −0.9, −1.0, −1.7 dB (were −3.9, −5.1, 0.0):
the gate removes little in these rooms because CMU pauses are short and
the noise tail sits near the threshold. The choice of gate settings is
unchanged by this.

### Review fixes (round 3 code review)

* Grains could read input that had not arrived (above, first row).
* The capture callback now triggers the virtual mic even when it got no
  buffer. During a capture reconnect (input device change) nothing
  triggers the virtual mic for that moment; consumers see a short gap.
* "Tune to my voice": the tap ring holds 10.9 s (longer than the 6 s
  recording), overflow and engine restarts end the recording with a
  message, a stalled microphone (< 80 % of the expected samples) is
  reported, analysis runs on a worker thread. Not clicked by a person.
* Eval: dropouts, failed onsets and held-out calibration (above).
* Gate stuck open on a steady background between its levels (above).

### Real-time audit (data-thread callbacks)

No allocation (all buffers, FFT tables and the mark queue are sized at
start; the mark queue now drops its oldest entry instead of growing,
which could not happen in practice), no logging, no blocking locks
(settings via `try_lock`; its unlock can be a futex wake if the GUI is
waiting at that instant), PipeWire calls limited to dequeue/queue,
`get_time` and `trigger_process`. Denormals are flushed per callback,
non-finite input is zeroed, non-finite output resets the DSP state.

### Not done / not verified

* The ring-residue drop has not happened in a test since the fix.
* A real microphone, a real room and a person listening: still untested;
  all quality numbers are objective proxies on CMU ARCTIC.
* The Calm preset row was checked in an offscreen meniscus drop
  (screenshot), not clicked.

## Round 5 (2026-12-07): review fixes, F2/F3 attribution, HNR/jitter attribution, grains 0.55 T

Same corpus and `--eval` (Natural preset). "Before" is c701298 (end of
round 4).

### Before / after (Natural preset)

| | F0 Hz | F0 IQR st | F0<140 % | F1 | F2 | F3 | HNR dB | jitter % | shimmer % | SHR dB | doubling % | female % F0+MFCC / MFCC (frames) | ticks/s | onset ms | failed onsets % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| real male | 115 | 4.0 | 91.3 | 378 | 1825 | 2906 | 12.4 | 2.03 | 8.3 | -12.4 | 3.0 | 14 / 28 | 1.71 | – | – |
| real female | 185 | 2.5 | 5.0 | 554 | 2005 | 3168 | 18.2 | 1.42 | 5.0 | -31.1 | 0.6 | 90 / 81 | 0.93 | – | – |
| converted, c701298 | 190 | 3.1 | 4.6 | 535 | 2106 | 3266 | 13.6 | 1.55 | 6.1 | -26.4 | 1.2 | 87 / 76 | 0.69 | 21.3 | 1.3 |
| **converted, now** | 190 | 3.1 | 4.6 | 536 | 2104 | 3262 | 13.6 | 1.56 | 6.2 | -26.3 | 1.2 | 87 / 76 | 0.66 | 21.3 | 1.7 |
| now, breath 0 (for the formant comparison) | 190 | 3.1 | 4.5 | 546 | 2002 | 3181 | 13.7 | 1.56 | 6.2 | -26.4 | 1.2 | 82 / 72 | 0.72 | – | – |
| now, Calm (melody 0) | 191 | 2.8 | 4.2 | 538 | 2111 | 3267 | 13.8 | 1.47 | 6.2 | -26.8 | 1.1 | 88 / 76 | 0.68 | 21.3 | 1.7 |
| now + "Tune to my voice" (27 held-out sentences per speaker) | 192 | 3.2 | 4.5 | 549 | 2144 | 3317 | 13.7 | 1.54 | 6.1 | -26.6 | 1.2 | 89 / 77 | 0.65 | 21.3 | 1.8 |
| same 27 sentences without tuning | 190 | 3.1 | 4.5 | 532 | 2098 | 3261 | 13.7 | 1.56 | 6.1 | -26.4 | 1.2 | 87 / 75 | 0.62 | – | – |

Only the review fixes changed the code's output (the onset-range fix;
the f64 positions only matter after 5.8 min, which the corpus files
never reach). Utterance-level female stays 100 % / 99 %. Simulated room
30 dB SNR / 0.3 s / −45 dBFS: female 89/81 % (real female in the same
room 92/83 %), F0<140 3.1 %, dropouts 1.68 %, onset 24.0 ms.

Latency (`--measure-latency`, this code): quantum 128 voiced level step
12.0 / 11.7 / 11.6 ms (three runs), vowel onsets 10.5–10.6 ms, unvoiced
8.9 ms, bypass 0.1–0.2 ms; quantum 64 voiced 11.9 / 12.4 ms, onsets
11.1–11.2 ms, unvoiced 10.2–10.3 ms. No underruns, no dropped samples,
ring fill 0; default devices unchanged, no test nodes left. Unchanged
from round 4 (11.9–12.0 / 12.1–12.4 ms). `--bench`: real-time factor
0.029, worst 128-frame block 0.24 ms of 2.67 ms.

### Review fixes (round 4 code review)

* Absolute sample positions were compared in f32 in the grain
  completeness, stale-mark and unvoiced-centre code: past 2^24 samples
  (5.8 min) incomplete grains got through (reviewer: 1.4 samples of
  overread at 5.8 min, 47–90 at 6.2 h, i.e. stale ring audio). Now f64;
  a test starting the shifter at 2^31 samples read 134 samples ahead
  before the fix, none after. The rest of the DSP keeps only relative
  positions in f32.
* Narrowed onset YIN range: a voice just below the range (73 Hz with a
  110 Hz reference) read 81 Hz on its first frame. A dip in the last
  10 % of a narrowed range now waits for the full search (test). Eval:
  onset delay 21.3 ms unchanged, onsets not shifted within 40 frames
  1.3 → 1.7 %, ticks 0.69 → 0.66 /s, jitter 1.55 → 1.56 %.
* Settings from before round 4 (no `formant_spectral`) loaded the
  spectral path with the resampling path's 0.75-period grains; such
  files (and round 4's 0.6 default) now move to the current grain length,
  so an unchanged preset stays that preset (test).
* "Tune to my voice": a tap overflow has its own message; the button
  reads "Analysing…" during the analysis and a press says "Still
  analysing…" (not clicked by a person).
* Docs: the gate closes once the level has not reached the threshold for
  1 s.

### Where the F2/F3 overshoot comes from

The round 4 spectral warp read F2/F3 at 2106/3266 Hz vs the real female
2005/3168. Changing the warp's frequency mapping does not move them the
right way; switching the breath noise off does:

| change (each on the full eval) | F1 | F2 | F3 | HNR | jitter | female % frames F0+MFCC / MFCC (utts) | kept |
|---|--:|--:|--:|--:|--:|--:|---|
| now, with the onset fix (reference) | 536 | 2104 | 3262 | 13.6 | 1.56 | 87 / 76 (100 / 99) | |
| ratio above 3 kHz α·0.96 / α·0.93 (less upper lift) | 527 / 521 | 2113 / 2130 | 3297 / 3343 | 13.7 | 1.54 / 1.55 | 86 / 73, 84 / 70 | no (wrong way) |
| ratio above 3 kHz α·1.03 | 540 | 2116 | 3280 | 13.5 | 1.55 | 88 / 77 | no |
| F1 lift gone by 1.5 kHz (was 3 kHz); same with α·0.96 above | 523 / 509 | 2099 / 2150 | 3244 / 3310 | 13.6 / 13.7 | 1.55 | 86 / 74, 84 / 70 | no |
| F1 lift full to 800 Hz, gone at 1.6 kHz / 900 → 1300 Hz | 531 / 528 | 2091 / 2114 | 3247 / 3257 | 13.6 | 1.55 | 87 / 75, 86 / 74 | no |
| α 1.12 with F1 lift 1.20 | 543 | 2119 | 3299 | 13.5 | 1.57 | 87 / 74 | no |
| **breath 0** | **546** | **2002** | **3181** | 13.7 | 1.56 | 82 / 72 (99 / 84) | no (see below) |
| breath 0.08 (default 0.15) | 541 | 2056 | 3237 | 13.6 | 1.56 | 85 / 73 (99 / 95) | no |
| breath high-pass 3 kHz (was 1.5 kHz), amount 0.15 / 0.25 | 536 / 531 | 2080 / 2133 | 3281 / 3319 | 13.6 / 13.5 | 1.57 | 86 / 73, 88 / 76 | no |
| brightness 0 dB (default +3) | 533 | 2096 | 3271 | 13.8 | 1.55 | 87 / 75 | no (no clear win, as in round 2) |

Without breath noise the converted F1/F2/F3 are within 1.5 %/0.2 %/0.4 %
of the real female: the warp itself puts the formants where they belong,
and the "overshoot" is the 1.5–7 kHz aspiration noise pulling the LPC
poles up (a measurement effect of added noise, not shifted resonances).
Breath stays at 0.15: without it the classifier's female rate drops
87 → 82 % of frames and 99 → 84 % of utterances (MFCC only), and a
breathy component is part of what makes the voice read as female.

### HNR and jitter attribution (spectral warp code, onset fix)

| setting | HNR dB | jitter % | F1 |
|---|--:|--:|--:|
| input (real male) | 12.4 | 2.03 | 378 |
| pitch only (formant 1, no F1 lift; no warp, no FFT) | 14.1 | 1.49 | 382 |
| pitch only, breath 0, melody 0, flat colour | 15.5 | 1.48 | 343 |
| Natural, breath 0 | 13.7 | 1.56 | 546 |
| Natural | 13.6 | 1.56 | 536 |

The formant warp costs 0.5 dB HNR and +0.07 pp jitter; breath, melody
and the colour shelves together 1.4 dB (breath alone 0.1 dB). The
analysis/resynthesis reaches 15.5 dB on these male recordings (input
12.4 dB), so most of the remaining gap to the test females' 18.2 dB is
the speakers (the four training females read at 14.4 dB). Attempts on
the warp's share:

| change | result | kept |
|---|---|---|
| sub-sample analysis marks (parabolic NCC peak, offset carried along the chain, grains read at the fractional mark) | jitter 1.56 → 1.53 %, HNR 13.6 → 13.5, female 87 / 75 % | no (within run noise, HNR lower) |
| warped-grain fade from 0.6 T / 0.9 T of the half-width (default 0.8) | jitter 1.53 / 1.58 %, HNR 13.6 / 13.5, female 85 / 73 vs 88 / 77 %, F0<140 5.2 / 4.8 % | no (trades jitter against female %) |
| grains 0.55 T (was 0.6 T; for ~+10 st the grain is widened to the hop, ≈0.55 T, anyway) | HNR 13.6 → 13.5, jitter 1.56 → 1.53 %, female 87 / 76 → 88 / 76 %, ticks 0.66 → 0.70 /s; live vowel onsets 10.6 / 10.5 → 9.9 / 9.9 ms at quantum 128, level step 12.0 / 11.7 → 11.7 / 11.9 ms (spread); eval onset Natural 21.3 → 21.3 ms but Calm 21.3 → 24.0 ms (one metric step) | no (committed, then reverted: not a clear win) |

### Latency

No safe cut found this round. The one candidate, 0.55-period grains,
saved ~0.6 ms on live vowel onsets but not measurably on the voiced
level step and cost one eval onset step on Calm, so it was reverted.
The voiced path's remaining algorithmic delay is `h_o + h_a + 0.5·T`
(grain half-widths plus the crossfade delay); round 4 measured that
shortening either (crossfade 0.25 / 0.35 T) costs HNR and jitter.

### Not done / not verified

* A real microphone, a real room and a person listening: still untested.
* The breath/F2-F3 finding is an LPC measurement effect on CMU ARCTIC;
  whether 0.15 breath sounds better than less is a listening question.
* The window changes ("Analysing…", overflow message) were built and
  unit-tested only, not clicked.
* The settings migration was tested on synthetic JSON, not on the
  owner's real settings file.
* `--measure-latency` at quantum 256 was not re-run (no DSP change).


## Neural mode (LLVC) (2026-12-07)

The neural voice (`neural = true`, model `llvc`, see design.md "Neural
voice path") measured on the same machine. Every run used a temporary
`XDG_CONFIG_HOME`; default devices unchanged, no test nodes left.

### Latency

`safyre-voice --measure-latency --set neural=true --set quantum=Q
--stimulus bdl_a0001.wav` (CMU ARCTIC male sentence; delay by
cross-correlating the recording's envelope with the stimulus). Path delay
`624 + quantum + MARGIN_MS·48 + 64` samples; the graph adds ~3.3 ms.

| quantum | MARGIN_MS 4 (first build, one run) | **MARGIN_MS 8 (now, two runs)** | path delay now |
|--:|--:|--:|--:|
| 64  | 23.0 ms | 27.0 / 26.0 ms | 23.7 ms |
| 128 (default) | 24.0 ms | **28.0 / 28.0 ms** | 25.0 ms |
| 256 | 27.0 ms | 30.0 / 31.0 ms | 27.7 ms |

Underruns, dropped samples and ring fill 0 in every run. For comparison
Natural is ~12 ms (voiced). Add the microphone's own period for a real
mic.

### 10-minute runs and the margin

Load: a loop of `cargo build --release -j J` of this repo into a
temporary target dir (J = 8: all 8 cores busy, load average 8–9; J = 2:
load average ~2.4), started 20 s before the engine. Engine:
`scripts/neural-headless.sh` (virtual source looping 9 bdl sentences,
headless neural engine, recorder on the virtual mic), quantum 128,
`SV_SECONDS=600` or 120. "late" = starvation events (output faded to
silence for a moment).

| worker priority | MARGIN_MS | load | length | late | chunk max | xruns / drops |
|---|--:|---|--:|--:|--:|--:|
| normal (SCHED_FIFO refused) | 4 | -j8 | 10 min | **8118** | 24.8 ms | 0 / 0 |
| normal | 8 / 14 / 20 / 26 | -j8 | 2 min each | 109 / 38 / 8 / 9 | 19–25 ms | 0 / 0 |
| normal | 4 | -j2 | 10 min | 338 | 16.4 ms | 0 / 0 |
| SCHED_RR 10 via rtkit | 4 / 6 / 8 | -j8 | 2 min each | 0 / 0 / 0 | 6.4 / 4.9 / 5.0 ms | 0 / 0 |
| SCHED_RR 10 via rtkit | 6 | -j8 | 10 min | 1 | 8.7 ms | 0 / 0 |
| SCHED_RR 10 via rtkit | 6 | -j2 | 10 min | 0 | 9.9 ms | 0 / 0 |
| **SCHED_RR 10 via rtkit** | **8** | **-j8** | **10 min** | **0** | 6.3 ms | 0 / 0 |
| **SCHED_RR 10 via rtkit** | **8** | **-j2** | **10 min** | **0** | 9.5 ms | 0 / 0 |

At normal priority the model's 3.3 ms chunk stretched to 16–25 ms
under load, even with 6 of 8 cores free (-j2): a lot of starvation, and
no margin fixed it (26 ms still glitched). The worker asked for
SCHED_FIFO directly, which Fedora refuses without an rtprio limit. It now
falls back to rtkit (the same service PipeWire uses). With SCHED_RR 10 the worst chunk stays
under ~6.5 ms in 2-minute runs with all cores busy, but over 10 minutes
single chunks reached 8.7–9.9 ms. The budget for a chunk is the margin
plus about one quantum (2.67 ms). Margin decision: **MARGIN_MS = 8**
(was 4). At 6 the -j8 run still had one starvation event. At 8 both
10-minute runs had none, for +4 ms over the first build: 28 ms end to
end at quantum 128, within the ≈ 30 ms target (owner decision:
glitch-free beats latency). Headroom is thin: the -j2 run's worst chunk
(9.5 ms) is close to the ≈ 10.7 ms budget at margin 8, so rare late
events under other loads can't be ruled out.
Where rtkit is missing or refuses, the worker runs at normal priority as
before. Lateness under load is then likely, and the window shows the
count.

### Graph quantum larger than requested (2026-12-10)

The engine asks for 128 frames, but another node can make the graph run
1024 or 2048 (here: a `pw-cat --record` on the test source with
`node.force-quantum`). Voice splits callbacks into 512-frame pieces, and
the neural margin used to be sized from the pieces, so every chunk that
completed in a callback was due before the worker could run. Now Voice
tells the neural path the whole callback length first
(`NeuralPath::cover`). `--measure-latency --set neural=true --set
quantum=128`, stimulus an espeak-ng male sentence:

| graph quantum | before: late chunks / margin | after: late chunks / margin | neural latency after |
|--:|--:|--:|--:|
| 1024 | 98 / 512 | 0 / 1024 | 48 ms |
| 2048 | 271 / 512 | 0 / 2048 | 69 ms |

The latency at these quanta is the path delay `624 + quantum + 384 + 64`
samples plus the graph: the margin has to hold one whole callback.

### CPU

`--bench --set neural=true`: 4615 chunks (60 s of input), `llvc` mean
3.34 ms, max 3.50 ms per 13 ms chunk (≈ 26 % of one big core); `llvc_nc`
(Light) mean 3.33 ms, max 5.91 ms, i.e. not faster. DSP RTF unchanged
(0.029).

### Real speech (CMU ARCTIC), Neural vs Natural

`safyre-voice --eval DIR [--set neural=true]`, same corpus and metrics as
the rounds above.

| | F0 Hz | F0 IQR st | F0<140 % | F1 | F2 | F3 | tilt dB/oct | HNR dB | jitter % | shimmer % | SHR dB | doubling % | female % F0+MFCC frames / utts | female % MFCC frames / utts | flux dB | ticks/s | new ticks/s | >12 kHz dB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| real male | 115 | 4.0 | 91.3 | 378 | 1825 | 2906 | -8.8 | 12.4 | 2.03 | 8.3 | -12.4 | 3.0 | 14 / 0 | 28 / 10 | 2.25 | 1.71 | – | -76 |
| real female | 185 | 2.5 | 5.0 | 554 | 2005 | 3168 | -10.0 | 18.2 | 1.42 | 5.0 | -31.1 | 0.6 | 90 / 100 | 81 / 100 | 2.37 | 0.93 | – | -75 |
| Natural | 190 | 3.1 | 4.6 | 536 | 2104 | 3262 | -7.0 | 13.6 | 1.56 | 6.2 | -26.3 | 1.2 | 87 / 100 | 76 / 99 | 2.34 | 0.66 | 0.16 | -59 |
| **Neural** | 225 | 5.7 | 17.4 | 512 | 2687 | 3803 | -10.8 | 13.8 | 2.89 | 6.9 | -24.8 | 1.6 | 86 / 100 | 71 / 97 | 2.25 | 0.63 | 0.26 | -60 |

Per speaker, female % of frames (F0+MFCC / MFCC) and F0 median:

| | awb | bdl | jmk | ksp | rms |
|---|--|--|--|--|--|
| Natural | 89 / 79, 196 Hz | 89 / 82, 191 | 91 / 81, 190 | 87 / 67, 191 | 81 / 69, 183 |
| Neural | 89 / 74, 240 Hz | 83 / 70, 231 | 84 / 72, 209 | 92 / 76, 245 | 78 / 64, 175 |

* The classifier rates the neural voice about as female as Natural on
  F0+MFCC (86 vs 87 % of frames, 100 % of utterances). On timbre alone
  (MFCC) it is lower (71 vs 76 %, 97 vs 99 % of utterances).
* Pitch is the model's: higher and wider than Natural (225 Hz median,
  IQR 5.7 st vs 3.1). It depends on the speaker: rms stays at 175 Hz,
  which accounts for most of the 17 % of frames below 140 Hz.
* F2/F3 read 2687/3803 Hz, far above the real females (2005/3168) and
  Natural. The model's target voice has high upper formants (LPC on
  16 kHz-band audio).
* Jitter 2.89 % is worse than the male input (2.03 %), shimmer 6.9 %.
  HNR is the same as Natural (13.8 dB).
* Shifter-oriented lines: onset 24.0 ms (Natural 21.3), "never shifted
  within 40 frames" 10.9 % (1.7 %), dropouts 4.80 % (0.08 %), pauses
  out/in 0.2 dB (3.3 dB). These compare the output against the input
  frame by frame. The model changes level and timing around
  onsets and in quiet passages, so these are indicative only.
* Bandwidth: nothing above 8 kHz (16 kHz model), and the corpus has no
  energy above ~8 kHz either, so the eval cannot show that loss.

### Not done / not verified

* A real microphone and a person listening: untested (as for Natural).
* The GUI with a browser playing video: replaced by the compile-loop
  loads above (no display access); the GUI's own CPU use is not in them.
* A model swap (Full ↔ Light) while real-time: the drop to SCHED_OTHER
  around loads was tested on a plain thread (unit test) and by hand
  (rtkit RR → OTHER with reset-on-fork kept); the swap itself was not
  exercised live under RT.

## Masculine (2026-12-12): female → masculine, Natural engine

CMU ARCTIC test women (slt, clb; 60 sentences) converted and scored with the same male/female classifier (trained on other speakers). Feminine numbers on this branch are byte-identical to before (`--eval --preset Natural` report diffed against 777e58b).

Bar (plan): Natural ≥ 60 % of utterances classified male (F0+MFCC); new ticks ≤ Feminine Natural's 0.25/s + 20 % (0.30).

| group | files | F0 med Hz | F0 IQR st | F0<140 % | F1 | F2 | F3 | tilt dB/oct | HNR dB | jitter % | shimmer % | female % (F0+MFCC) frames/utts | female % (MFCC only) frames/utts | flux dB | ticks /s | ticks per voicing edge | doubling % | SHR dB | >12 kHz dB | new ticks /s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| converted female, Natural | 60 | 116 | 2.7 | 89.9 | 1499 | 2768 | 3631 | -10.9 | 21.5 | 1.45 | 6.1 | 25 / 0 | 64 / 90 | 2.23 | 0.69 | 0.037 | 2.4 | -16.6 | -75 | 0.29 |
| converted female, Deep | 60 | 106 | 2.7 | 95.0 | 1587 | 2897 | 3641 | -10.8 | 22.2 | 1.43 | 6.4 | 37 / 13 | 61 / 75 | 2.17 | 0.68 | 0.035 | 2.5 | -12.3 | -76 | 0.36 |
| converted female, Soft | 60 | 125 | 2.7 | 81.3 | 1532 | 2934 | 3902 | -9.8 | 20.1 | 1.34 | 5.9 | 17 / 3 | 67 / 92 | 2.25 | 0.66 | 0.036 | 1.8 | -21.0 | -63 | 0.31 |
| converted female, Subtle | 60 | 135 | 2.7 | 62.2 | 816 | 2557 | 3605 | -10.7 | 20.1 | 1.29 | 5.5 | 35 / 15 | 72 / 97 | 2.32 | 0.73 | 0.039 | 1.1 | -25.3 | -73 | 0.29 |
| real female | 60 | 185 | 2.5 | 5.0 | 554 | 2005 | 3168 | -10.0 | 18.2 | 1.42 | 5.0 | 90 / 100 | 81 / 100 | 2.37 | 0.93 | 0.063 | 0.6 | -31.1 | -75 | – |
| real male | 150 | 115 | 4.0 | 91.3 | 378 | 1825 | 2906 | -8.8 | 12.4 | 2.03 | 8.3 | 14 / 0 | 28 / 10 | 2.25 | 1.71 | 0.073 | 3.0 | -12.4 | -76 | – |

- Natural: 75 % of frames, 100 % of utterances classified male (F0+MFCC)
- Deep: 63 % of frames, 87 % of utterances classified male (F0+MFCC)
- Soft: 83 % of frames, 97 % of utterances classified male (F0+MFCC)
- Subtle: 65 % of frames, 85 % of utterances classified male (F0+MFCC)

With *Tune to my voice* (`--calibrate`, Natural): MFCC-only female 58 % frames / 69 % utterances (uncalibrated, same files: 64 / 89); targets clb 113 Hz ×0.836, slt 114 Hz ×0.891.

Notes:
- The LPC F1–F3 columns read high for the converted voice (F1 ≈ 1450): the low-pitched, gapped output confuses the LPC peak picker; `--analyze`'s envelope-warp estimate gives ×0.86 as set.
- Voice colour alone (MFCC only) still reads mostly female; stronger formant lowering (0.80–0.84) did not improve it and added new ticks.
- Deep (105 Hz, ×0.84) and Soft are above the new-tick bar (0.31–0.36/s); converted tick rates stay below real speech (0.7–0.8/s vs 0.93 female, 1.71 male).
- Lowering past an octave needed a DSP change: voiced grains at most 1.3 input periods wide when lowering, with the level scaled by the part of the hop they cover.
