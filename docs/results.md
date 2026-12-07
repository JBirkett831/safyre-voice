# Measurements (2026-12-07, Apple M2, Fedora Asahi, PipeWire 1.6.12)

## Latency

`safyre-voice --measure-latency` runs the real engine inside the PipeWire
graph: a temporary virtual source plays test signals, the engine captures it,
and a recorder stream records the "Safyre Voice" virtual mic, all in one
driver group. Latency = time between the signal crossing a threshold in the
test source and in the recording (median of 8–9 events).

| quantum | bypass (buffering only) | unvoiced (noise burst) | voiced (level step inside a 110 Hz vowel) |
|--------:|------:|------:|------:|
| 64      | 1.3 ms | 11.4 ms | 20.8 ms |
| 128 (default) | 2.7 ms | 11.4 ms | 20.9 ms |
| 256     | 5.4 ms | 11.4 ms | 22.2 ms |

Algorithmic part: unvoiced grains `h_o + h_a` = 256 + 294 samples (11.5 ms);
voiced grains `h_o + h_a` + up to one period (≈ 15–21 ms for a 100–130 Hz
voice). Because grains are taken from the newest complete input, a larger
quantum mostly replaces algorithmic delay rather than adding to it.
Not included: microphone hardware/driver latency (PipeWire reports it as
`capture_delay`; the Apple built-in mic path goes through the Asahi DSP
filter chain) and whatever buffering the consuming app adds.

## CPU

* `--bench`: 10 s of speech-like audio in 0.15 s → real-time factor 0.015
  (1.5 % of one core); worst 128-frame block 115–170 µs of a 2667 µs budget.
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

* A real human voice (only espeak-ng and synthetic vowels).
* Real apps (Discord/OBS/browser) selecting the virtual mic; pw-record did.
* The Apple built-in mic path end to end, and the "hear myself" monitor by ear.
* The window was checked in an offscreen meniscus drop (screenshot), not
  clicked by a person.
