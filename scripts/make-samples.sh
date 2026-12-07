#!/bin/bash
# Generate male test speech (espeak-ng) and synthetic vowels at 48 kHz mono.
# usage: scripts/make-samples.sh OUTDIR
set -euo pipefail
out=${1:?usage: make-samples.sh OUTDIR}
bin=${SV_BIN:-$(dirname "$0")/../target/release/safyre-voice}
mkdir -p "$out"
text="The quick brown fox jumps over the lazy dog. I'm going to the store this afternoon, do you need anything? Seven sisters sang softly by the sea."
# -p 30: deep (~80-90 Hz), -p 50: typical (~100-120 Hz)
for v in en-us+m3 en+m1 en-gb+m4; do
  for p in 30 50; do
    espeak-ng -v "$v" -p "$p" -s 150 -w "$out/raw.wav" "$text"
    ffmpeg -loglevel error -y -i "$out/raw.wav" -ar 48000 -ac 1 "$out/espeak-$v-p$p.wav"
  done
done
rm -f "$out/raw.wav"
"$bin" --synth "$out/vowels-110.wav"
ls -l "$out"
