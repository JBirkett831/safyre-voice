# Masculine Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Feminine | Masculine choice in Safyre Voice; Masculine moves a higher voice down to a masculine one with the Natural (DSP) engine, with its own presets, tuning and remembered settings.

**Architecture:** `Params` stays the flat set of *active* settings the engine reads (no engine rewrite). It gains `direction` and `other: Option<VoiceSettings>` — the inactive direction's voice fields — and `switch_direction()` swaps them. Presets, calibration, slider ranges and evaluation become direction-aware. The neural switch is effective only in Feminine (`neural_on()`).

**Tech Stack:** Rust 2024, egui (window), PipeWire, serde_json settings; existing TD-PSOLA shifter + spectral formant warp.

**Spec:** `docs/superpowers/specs/2026-12-12-masculine-mode-design.md` (e10cfde).

## Global Constraints

- Never touch `~/safyre-os-mac` or the `mac` branch; packaging changes go on `~/safyre-os` main at ship time.
- Disk is tight: `CARGO_INCREMENTAL=0`, one build at a time, `df -h ~` before builds (stop under 2 GB), `cargo clean` at the end. The CMU ARCTIC corpus goes in the session scratchpad and is deleted after Task 4.
- Don't reboot/log out the owner; don't run VMs; don't change default audio devices.
- Feminine mode must sound exactly as before (all existing tests and `--eval` numbers for Feminine unchanged).
- Copy (exact): choice labels `Feminine` / `Masculine`; neural note `Neural voice is feminine only`; masculine preset names `Natural`, `Deep`, `Soft`, `Subtle`; virtual mic name unchanged `Safyre Voice`.
- Masculine values: target 115 Hz default, slider 80–150 Hz; semitone slider −14…0; formants slider 0.80–1.0, default 0.87; low formants 0.85–1.0, default 0.92; chest +3 dB; brightness −2 dB; breath 0; intonation 0. Deep 100 Hz / 0.84; Soft 125 Hz / 0.90 (chest +1 dB); Subtle 135 Hz / 0.94. (Task 4 may retune by measurement — ledger the change.)
- Calibration (Masculine) target clamp 105–130 Hz.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **An existing settings.json from before** (no `direction`) → loads as Feminine with the user's exact settings; first switch to Masculine gives Masculine Natural defaults.
2. **Switch back and forth several times, editing sliders on each side** → each side shows its own last values; devices, monitor, gate, output, quantum and the neural choice are shared and unchanged.
3. **Neural on, then switch to Masculine** → engine runs Natural (no model loaded, no download offered), neural switch greyed with the note; back to Feminine → neural on again.
4. **Tune to my voice on a low female / high male voice in Masculine** → target stays in 105–130 Hz, formants ≤ 1.0 (never moves up), message says "formants −N %".
5. **Semitone mode in Masculine** → shift is downward (negative), not the Feminine +7 st default.

---

### Task 1: Direction and per-direction voice settings

**Files:** Modify `src/params.rs` (tests in its `mod tests`).

**Interfaces — Produces:**
- `#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)] #[serde(rename_all = "lowercase")] pub enum Direction { #[default] Feminine, Masculine }`
- `#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)] pub struct VoiceSettings` with exactly the fields `apply_preset` overwrites: `pitch_mode, semitones, target_hz, formant, low_boost, formant_spectral, grain_periods, grain_mix, intonation, brightness_db, body_db, breath, deess, preset`.
- `Params` gains `pub direction: Direction` and `pub other: Option<VoiceSettings>` (serde default; `other` = the inactive direction's voice).
- `impl Params { pub fn voice(&self) -> VoiceSettings; pub fn set_voice(&mut self, v: VoiceSettings); pub fn switch_direction(&mut self, d: Direction); pub fn neural_on(&self) -> bool /* neural && direction == Feminine */ }`
- `pub const PRESETS_MASC: [&str; 4] = ["Natural", "Deep", "Soft", "Subtle"];`
- `pub fn presets(d: Direction) -> &'static [&'static str]`; `pub fn preset_for(d: Direction, name: &str) -> Option<Params>` (`preset(name)` stays = `preset_for(Feminine, name)`); `Params::apply_preset` uses `self.direction`.
- `sanitized()` widens: semitones −16…16, target_hz 60…320, formant 0.75…1.4, low_boost 0.8…1.4; default fallbacks follow `direction` (masc defaults from Global Constraints).

- [ ] **Step 1: Failing tests** in `params.rs`:
  - `old_settings_load_as_feminine` — `parse(r#"{"formant":1.2}"#)` → `direction == Feminine`, `formant == 1.2`, `other == None`.
  - `switching_keeps_each_sides_voice` — start Feminine, set `target_hz = 210`, switch to Masculine → `target_hz == 115.0`, `formant == 0.87`, `preset == "Natural"`; set `target_hz = 120`; switch back → `210`; switch again → `120`.
  - `switching_keeps_shared_settings` — `gate_db, output_db, input_device, monitor, quantum, neural` identical across two switches.
  - `neural_only_feminine` — `neural = true`, Masculine → `!neural_on()`, `neural == true`; Feminine → `neural_on()`.
  - `masculine_presets_go_down` — for each of `PRESETS_MASC`: `target_hz <= 150`, `formant < 1.0`, `low_boost <= 1.0`; `Deep` lowest target; `preset_for(Masculine, "Deep")` is Some, `preset_for(Feminine, "Deep")` is None.
  - `masculine_semitones_negative` — Masculine Natural `semitones < 0.0` (−7.0).
  - `settings_round_trip_with_direction` — serialize/parse a Masculine `Params` with `other` → equal.
- [ ] **Step 2:** `CARGO_INCREMENTAL=0 cargo test --lib params` → FAIL (not defined).
- [ ] **Step 3:** Implement. `switch_direction(d)`: if `d == self.direction` no-op; else `let cur = self.voice(); let next = self.other.take().unwrap_or_else(|| preset_for(d, "Natural").unwrap().voice()); self.set_voice(next); self.other = Some(cur); self.direction = d;`.
- [ ] **Step 4:** `cargo test --lib params` → PASS; whole `cargo test --lib` → PASS (Feminine unchanged).
- [ ] **Step 5:** clippy `-D warnings`, fmt; commit "params: Feminine/Masculine direction, each side keeps its own voice".

### Task 2: Engine and command line follow the direction

**Files:** Modify `src/pw/mod.rs`, `src/pw/measure.rs`, `src/main.rs`; test in `src/dsp/shifter.rs` tests.

**Interfaces — Consumes:** `Params::neural_on`, `Direction`, `preset_for`.

- [ ] **Step 1: Failing test** `shifter.rs`: `output_goes_down_for_a_masculine_ratio` — like the existing `output_f0_follows_the_ratio`, a 200 Hz synthetic voiced input with target 115 Hz, `alpha = 0.87`, `low_boost = 0.92`: output median F0 within 3 % of 115; LPC F2 of output lower than input by ≥ 8 % (use `analysis` helpers already used by the formant tests). (If it passes immediately, record that the DSP already supports downward shifts and keep the test as a guard.)
- [ ] **Step 2:** run it; then replace every engine/CLI read of `p.neural` / `m.neural` that decides whether the model runs (`pw/mod.rs` lines ~299, ~541, ~545, ~704; `main.rs` ~211, ~289; `measure.rs` ~247) with `neural_on()`.
- [ ] **Step 3:** CLI: `--masculine` flag (any mode that takes `--preset`/`--set`): `params_for` builds from `preset_for(Masculine, name)` (or `load()` then `switch_direction(Masculine)`) before applying `--set`. USAGE gains `[--masculine]`.
- [ ] **Step 4:** `cargo test --lib` PASS; `target/release/safyre-voice --process <female.wav> /tmp/out.wav --masculine` runs (any female test WAV: `scripts/make-samples.sh` only makes male; use a corpus file after Task 4 fetch or `espeak-ng -v en+f3` into the scratchpad).
- [ ] **Step 5:** commit "engine: neural only in Feminine; --masculine on the command line".

### Task 3: Tune to my voice, masculine

**Files:** Modify `src/calib.rs`.

**Interfaces — Produces:** `pub fn calibrate_for(d: Direction, sr: f32, x: &[f32]) -> Result<Calibration, String>`; `calibrate` = `calibrate_for(Feminine, …)` unchanged.

Masculine rule: `target_hz = (115 * (f0 / REF_F0_F).sqrt()).clamp(105, 130)`; `formant = (0.87 * tract.powf(0.5)).clamp(0.80, 0.92)` with `tract = sqrt((REF_F2_F / f2) * (REF_F3_F / f3))`. `REF_F0_F, REF_F2_F, REF_F3_F` = medians over the CMU ARCTIC `train/female` speakers measured with the same estimator (`--analyze`); put the numbers in constants with a comment citing how they were measured (Task 4 fetches the corpus — do this task's measurement after the fetch, using the scratchpad corpus; until then use 195 / 1950 / 2900 and fix in Task 4).

- [ ] **Step 1: Failing tests** `calib.rs`: `masculine_targets_stay_in_range` (synthetic voices at 160, 200, 260 Hz → targets in 105–130, higher input → higher target, formant ≤ 0.92 and ≥ 0.80), `masculine_never_raises_formants` (formant < 1.0 for every synthetic case), `feminine_unchanged` (existing expectations still pass).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** commit "calibration: masculine target and formants".

### Task 4: Evaluation and tuning on real female speech

**Files:** Modify `src/eval.rs`, `src/main.rs` (`--eval` passes direction), `docs/results.md`.

- [ ] **Step 1:** `df -h ~`; `scripts/fetch-corpus.sh <scratchpad>/corpus` (check its size first; stop if it would leave < 2 GB).
- [ ] **Step 2: Failing test** `eval.rs`: `masculine_run_converts_female_speakers` — with a tiny fake corpus in a tempdir (2 short synthetic WAVs per group, like any existing eval test, or skip-if-none), `run(..., &p_masc, ...)` report contains the group label `"converted female"` and not `"converted male"`.
- [ ] **Step 3:** `run`: when `p.direction == Masculine`, source = `test/female`, calibration speakers = female, compare against real male; label rows `converted female`; the classifier score reported as `% male` for that row (= 100 − female %).
- [ ] **Step 4:** Measure `REF_F0_F/F2_F/F3_F` (Task 3) with `--analyze` on `train/female/*.wav`; update constants + test if needed.
- [ ] **Step 5:** `safyre-voice --eval <corpus> --masculine` for each masculine preset and `--calibrate`. **Pass bar:** Natural ≥ 60 % of utterances classified male (F0+MFCC), ticks/s and new ticks no worse than Feminine Natural's row in `docs/results.md` + 20 %. Tune preset values in small steps if under the bar; ledger every change. Append a "Masculine" section to `docs/results.md` with the table.
- [ ] **Step 6:** Feminine `--eval` (Natural) numbers unchanged vs `docs/results.md`.
- [ ] **Step 7:** commit; delete the corpus.

### Task 5: The window

**Files:** Modify `src/gui.rs`.

- [ ] **Step 1: Failing tests** (`gui.rs` tests, like `neural_ui`'s): `neural_ui` gains a `direction` argument → in Masculine `voice_enabled == true`, `offer_download == false`, `loading == false` and a new field `feminine_only == true`; `pitch_range(Masculine, Target) == 80.0..=150.0`, `pitch_range(Masculine, Semitones) == -14.0..=0.0`, `formant_range(Masculine) == 0.80..=1.0`, low formants `0.85..=1.0`; Feminine ranges unchanged (`150..=260`, `0..=14`, `1.0..=1.3`).
- [ ] **Step 2–3:** FAIL → implement: a two-way pill row `Feminine | Masculine` above the presets (same look as the preset buttons, chosen one highlighted) calling `switch_direction` + `changed()`; preset rows from `presets(direction)`; slider ranges from the new helpers; Tune uses `calibrate_for(direction, …)` and the message says `formants −13 %` for Masculine (sign from `formant − 1`); neural switch disabled in Masculine with the note `Neural voice is feminine only` under it; download button hidden in Masculine.
- [ ] **Step 4:** tests PASS; run the window once in the hidden nested meniscus (`probe-store.sh` pattern from the Saf Store work) and screenshot both directions via settings files (write `direction` into a scratch `XDG_CONFIG_HOME`); check layout.
- [ ] **Step 5:** commit "window: Feminine | Masculine".

### Task 6: Words and shipping

**Files:** `README.md` (intro "male → feminine" → both directions; a Masculine section; neural feminine-only), `Cargo.toml` version `0.2.0`; `~/safyre-os/packages/safyre-voice/safyre-voice.spec` (`%description` both directions, Version 0.2.0, pin, changelog) at ship.

- [ ] README + version; `cargo test --lib`, clippy, fmt; commit "0.2.0: masculine mode"; push `main` (public repo).
- [ ] Ship (top level): pin commit + GitHub archive sha256 in `packages/safyre-voice/fetch-sources.sh`, spec Version/Release/changelog/description, push safyre-os main, `copr-cli build-package safyre --name safyre-voice`; install on this Mac with `pkcon`; `safyre-voice --headless --masculine --seconds 5` runs clean; update `~/TODO.md` and memory.
