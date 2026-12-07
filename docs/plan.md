# Safyre Voice — build plan

Each step: tests first, then code, then the gate
`set -o pipefail; cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test`,
then a commit.

1. Skeleton: Cargo, MIT licence, docs (this file + design.md).
2. `dsp::filters` (biquad, one-pole, envelope) + `synth` (glottal vowels)
   + `dsp::pitch` (YIN) with accuracy tests on synthetic signals.
3. `analysis` (LPC formants, F0 stats, HF/click metric, DC, RMS) with tests
   on synthetic vowels with known formants.
4. `dsp::shifter` (PSOLA + formant warp): duration preserved, F0 ratio,
   formant ratio, no NaN, no clicks, loudness.
5. `dsp` chain: gate, tilt, breath, de-esser, limiter, intonation map;
   `params` presets + persistence.
6. CLI: `--process`, `--analyze`, `--synth`, `--bench`; sample generation
   script; offline measurements recorded in docs/results.md.
7. PipeWire FFI engine + `--headless`; live loopback test through null sink
   and `--measure-latency`.
8. egui UI.
9. Packaging: .desktop, icon, README; user .desktop entry.
