# Measurements (2026-12-07, Apple M2, Fedora Asahi, PipeWire 1.6.12)

## Latency

`safyre-voice --measure-latency` runs the real engine inside the PipeWire
graph: a temporary virtual source plays test signals, the engine captures it,
and a recorder stream records the "Safyre Voice" virtual mic, all in one
driver group. Latency = time between the signal crossing a threshold in the
test source and in the recording (median of 8–9 events).

| quantum | bypass (buffering only) | unvoiced (noise burst) | voiced (level step inside a 110 Hz vowel) |
|--------:|------:|------:|------:|
| 64      | 1.3 → 0.1 ms | 11.4 → 10.1 ms | 20.8 → 17.4 → 15.9 ms |
| 128 (default) | 2.7 → 0.1 ms | 11.4 → 8.8 ms | 20.9 → 18.1 → 13.8 ms |
| 256     | 5.4 → 0.1 ms | 11.4 → 6.2 ms | 22.2 → 18.4 → 13.7 ms |

Voiced column: 82a3c78 → 0e074af (0.75-period grains, grain crossfade) →
now (triggered virtual mic, see "Round 3" below). Bypass and unvoiced:
0e074af → now. The test source is a virtual node inside the graph, so
these numbers exclude the capture device's own period (≈ one quantum with
a real microphone): with it, 64 / 128 / 256 come to about 17 / 16.5 / 19 ms
voiced, so 128 stays the default. Algorithmic part: unvoiced grains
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
