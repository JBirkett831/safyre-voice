# Neural voice mode (LLVC) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A "Neural voice" toggle that routes the gated mic through the
LLVC model (worker thread) and then the existing tone/output stage, with
model download, Full/Light choice, CLI support and measured latency.

**Architecture:** `src/neural/` holds the model (`llvc.rs`, already
verified against PyTorch), weights I/O (`weights.rs`, `pth.rs`),
download (`fetch.rs`), 3:1 resamplers (`resample.rs`), a worker thread
(`worker.rs`) and `NeuralPath` (`path.rs`), the RT-safe bridge the audio
callback uses. `Voice` (dsp/chain.rs) owns an optional `NeuralPath` and
crossfades its output with the shifter's; the PipeWire `Engine` owns the
worker. Offline paths run the model inline through the same `NeuralPath`.

**Tech Stack:** Rust 2024, existing crates (rtrb, serde, hound, eframe),
new: `sha2`. System `curl` for downloads. No Python/torch at runtime.

**Spec:** `docs/superpowers/specs/2026-12-07-neural-mode-design.md`

## Global Constraints

- Natural mode (neural off): output bit-identical to today, latency unchanged.
- Audio thread: no allocation, locks, file I/O, thread spawn, channel recv. `Thread::unpark` is allowed.
- Model chunk: 208 samples @ 16 kHz (13 frames × 16); not configurable.
- Glitch-free beats latency: target ≈ 30 ms at quantum 128, reported, not capped; zero `neural_late` over 10 minutes.
- Starvation/start-up never passes the dry (unconverted) voice in Neural mode: fade to silence (~2 ms), or keep the shifter until primed.
- `.pth` reader: only globals `collections OrderedDict`, `torch FloatStorage`, `torch._utils _rebuild_tensor_v2` and the opcodes listed in the spec; anything else → error.
- Weights URLs `https://huggingface.co/KoeAI/llvc_models/resolve/main/models/checkpoints/{llvc,llvc_nc}/G_500000.pth`, sha256 llvc `cceb7ab9621f84d62d283725ae3281cacb04f762d6a088fe3e97c1a29d4b8c0e`, llvc_nc `0e034098420b7bec24298b5473423c56d69dfa29546b08b212fc883688a9ae35`.
- Models dir: `$XDG_DATA_HOME/safyre-voice/models` (fallback `~/.local/share/safyre-voice/models`), files `{name}.llvc`.
- No download without an explicit click or `--fetch-model`.
- Settings: `neural: bool` (default false), `neural_model: String` (`"llvc"` default | `"llvc_nc"`); presets never change them.
- Tests that need weights skip with an `eprintln!("skipped: …")` when the model file is absent (weights are not in the repo).
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Toggling Neural on/off rapidly (several times a second) → no clicks, no dry-voice leak, no stuck silence (Task 6 test `rapid_toggle_no_leak`).
2. Model file present but corrupt/truncated → error state shown, engine keeps running Natural (Task 2 `truncated_llvc_is_error`, Task 7 load-failure handling).
3. Switching Full ↔ Light while speaking → brief fade, never a stall of the worker or audio thread (Task 5 `swap_model_keeps_flowing`).
4. Download interrupted / disk full / wrong checksum → temp file removed, no half-written `.llvc` left that later "loads" (Task 3 `bad_sha_leaves_nothing`).
5. Quantum other than 128 (64, 256, 1024) and non-multiple-of-3 block sizes → resamplers and priming still correct (Task 4 `odd_block_sizes`, Task 6 offline tests with blocks 64/100/1024).

---

### Task 1: Commit the spike; weights module; allocation-free `Llvc`

**Files:**
- Create: `src/neural/weights.rs`, `src/neural/mod.rs` (exists, extend)
- Modify: `src/neural/llvc.rs`, `src/main.rs` (spike `--neural` hook stays)
- Add (already written): `scripts/llvc-convert.py`, design + plan docs

**Interfaces:**
- Produces:
  - `pub struct Tensor { pub name: String, pub shape: Vec<usize>, pub data: Vec<f32> }` (weights.rs)
  - `pub fn read_llvc(path: &Path) -> Result<Vec<Tensor>, String>`, `pub fn write_llvc(path: &Path, t: &[Tensor]) -> Result<(), String>` (format as documented in `scripts/llvc-convert.py`; write to `path.tmp` then rename)
  - `Llvc::from_tensors(t: Vec<Tensor>) -> Result<Llvc, String>`; `Llvc::load(path)` = read_llvc + from_tensors
  - `Llvc::process(&mut self, &[f32; CHUNK], &mut [f32; CHUNK])` — no heap allocation (preallocated scratch in the struct)
  - `neural::models_dir() -> PathBuf`, `neural::model_path(name: &str) -> PathBuf`, `neural::MODEL_NAMES: [&str; 2] = ["llvc", "llvc_nc"]`

- [ ] **Step 1: Commit the spike as is** (`git add src/neural scripts/llvc-convert.py src/lib.rs src/main.rs docs/superpowers`; message "Neural: LLVC forward pass in Rust (verified against PyTorch), converter, design + plan").
- [ ] **Step 2: Write failing tests** in `src/neural/llvc.rs`:
  - `golden_first_chunks`: load `model_path("llvc")` (skip if absent); input = 3 chunks of `0.3 * sin(2π·130·n/16000)` (n from 0); assert output equals a stored fixture `src/neural/golden_llvc.bin` (624 little-endian f32, generated once from the current verified code by `cargo test -- --ignored make_golden`) within 1e-5.
  - `llvc_and_nc_differ`: both models on the same input → outputs differ (guards loading the wrong file).
  - `process_does_not_allocate`: wrap the global allocator in the test binary (counting allocator in a `#[cfg(test)]` module) and assert zero allocations across 10 `process` calls after the first.
  - in `weights.rs`: `roundtrip_llvc` (write → read equal), `truncated_llvc_is_error` (file cut in the middle of a tensor → `Err`).
- [ ] **Step 3: Run** `cargo test neural` → new tests FAIL (no fixture, allocator count > 0, no weights.rs).
- [ ] **Step 4: Implement** weights.rs; move parsing out of llvc.rs; preallocate scratch (`xin`, `e`, `h`, `h2`, `li`, decoder q/k/v/ctx, `frames`) in `Llvc`; generate the golden fixture with the ignored test and commit it.
- [ ] **Step 5: Run** `cargo test neural` → PASS; `target/release/safyre-voice --process IN OUT --neural MODEL` still runs, ms/chunk ≤ spike (3.4 ms).
- [ ] **Step 6: Commit** "Neural: weights module, allocation-free LLVC, golden test".

### Task 2: Safe `.pth` reader

**Files:** Create `src/neural/pth.rs`

**Interfaces:**
- Consumes: `Tensor` (Task 1)
- Produces: `pub fn read_pth(path: &Path) -> Result<Vec<Tensor>, String>` — returns the `model` state dict only, in pickle order.

- [ ] **Step 1: Failing tests:**
  - `matches_python_converter`: if `models_dir()/llvc.pth` and `llvc.llvc` both exist, `read_pth` tensors == `read_llvc` tensors (names, shapes, data exact); else skip.
  - `rejects_foreign_global`: hand-built pickle bytes (protocol 2: `\x80\x02 c os\nsystem\n ...`) inside a minimal stored zip `x/data.pkl` → `Err` containing "os system".
  - `rejects_unknown_opcode`: pickle with `INST` (b'i') → `Err`.
  - `rejects_compressed_entry`: zip entry with method 8 → `Err`.
- [ ] **Step 2: Run** `cargo test pth` → FAIL.
- [ ] **Step 3: Implement.** Zip: read the end-of-central-directory, walk central entries, require method 0, read local headers. Pickle: a stack machine for exactly the spec's opcode list; `GLOBAL` → one of three tokens; `REDUCE` on `_rebuild_tensor_v2(storage, offset, size, stride, …)` builds a tensor ref (require contiguous stride); `BINPERSID` → storage key (`('storage', FloatStorage, key, loc, numel)`); `OrderedDict` REDUCE → empty dict; `BUILD` on it ignored; memo via BINPUT/BINGET. Data bytes from `<prefix>/data/<key>`.
- [ ] **Step 4: Run** `cargo test pth` → PASS (and `matches_python_converter` really ran on this machine: the .pth files are in the models dir).
- [ ] **Step 5: Commit** "Neural: strict .pth reader (whitelisted pickle subset)".

### Task 3: Download + `--fetch-model`

**Files:** Create `src/neural/fetch.rs`; modify `Cargo.toml` (`sha2 = "0.10"`), `src/main.rs` (usage + `--fetch-model`).

**Interfaces:**
- Consumes: `read_pth`, `write_llvc`, `model_path`
- Produces:
  - `pub fn fetch(name: &str, progress: &mut dyn FnMut(u64, u64)) -> Result<PathBuf, String>` (bytes so far, total 39 MB nominal); returns the `.llvc` path
  - `fn fetch_from(url: &str, sha256: &str, dest_llvc: &Path, progress: …) -> Result<(), String>` (private, tested)

- [ ] **Step 1: Failing tests** (use `file://` URLs; curl handles them):
  - `bad_sha_leaves_nothing`: tiny file, wrong sha → `Err` mentioning "checksum"; no `.pth`, `.tmp` or `.llvc` left in the temp dir.
  - `good_file_converts`: if `models_dir()/llvc.pth` exists, `fetch_from("file://…/llvc.pth", LLVC_SHA, tmpdir/llvc.llvc)` → `.llvc` equal to `read_llvc(models_dir()/llvc.llvc)`; else skip.
  - `unknown_model_name`: `fetch("foo", …)` → `Err`.
- [ ] **Step 2: Run** `cargo test fetch` → FAIL.
- [ ] **Step 3: Implement:** `curl --fail --location --silent --show-error -o <dir>/<name>.pth.part <url>` as a child process; poll the part file size every 100 ms for `progress`; sha256 (streamed); `read_pth` → `write_llvc`; delete `.part` on every exit path; keep no `.pth`. Missing `curl` → error "curl not found".
- [ ] **Step 4: Run** `cargo test fetch` → PASS; `target/release/safyre-voice --fetch-model llvc_nc` on the real network prints progress and produces `llvc_nc.llvc` identical to the Python-converted one (cmp).
- [ ] **Step 5: Commit** "Neural: model download with checksum, --fetch-model".

### Task 4: 3:1 resamplers

**Files:** Create `src/neural/resample.rs`

**Interfaces:**
- Produces: `pub struct Down3` with `new() -> Self`, `push(&mut self, x: f32) -> Option<f32>` (one 16 kHz sample per 3 inputs); `pub struct Up3` with `new()`, `push(&mut self, x: f32) -> [f32; 3]`; `pub const RESAMPLE_DELAY_48: usize` (combined group delay of Down3+Up3 in 48 kHz samples); both `reset()`. Fixed-size state, no allocation after `new`.

- [ ] **Step 1: Failing tests:** `passband_flat` (sines 100 Hz–7 kHz through Down3→Up3: gain within ±0.5 dB), `stopband` (10–20 kHz input to Down3: ≤ −60 dB at 16 kHz output), `delay_constant` (impulse through both → peak at `RESAMPLE_DELAY_48` ±0), `odd_block_sizes` (same output whether fed in blocks of 1, 64, 100 or 1024).
- [ ] **Step 2: Run** `cargo test resample` → FAIL.
- [ ] **Step 3: Implement** linear-phase windowed-sinc polyphase FIR (Kaiser/Blackman; tap count your choice within ~1 ms group delay each way).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** "Neural: 48/16 kHz polyphase resamplers".

### Task 5: Worker thread and `NeuralPath`

**Files:** Create `src/neural/worker.rs`, `src/neural/path.rs`

**Interfaces:**
- Consumes: `Llvc`, `Down3`, `Up3`, `model_path`
- Produces:
  - `#[repr(u8)] pub enum NeuralState { Missing, Loading, Ready, Error }`
  - `pub struct WorkerShared { pub state: AtomicU8, pub late: AtomicU64, pub chunk_us_max: AtomicU32, pub rt: AtomicBool, pub error: Mutex<String> }` (Mutex only touched off the audio thread)
  - `pub struct Worker` — `pub fn spawn() -> (Worker, WorkerEnds)`, `pub fn load(&self, name: &str)` (async; worker reads the file, sets state), `pub fn shared(&self) -> Arc<WorkerShared>`; Drop stops and joins the thread.
  - `pub struct WorkerEnds` (opaque: rtrb producer to worker, consumer from worker, `Thread` handle, `Arc<WorkerShared>`)
  - `pub struct NeuralPath` — `inline(m: Llvc) -> Self`, `worker(e: WorkerEnds) -> Self`, `ready(&self) -> bool` (model loaded), `process(&mut self, x48: &[f32], y48: &mut [f32]) -> bool` (true = y is neural output for the whole block; false = still priming, y zeros), `stop(&mut self)` (call when Voice stops feeding; next `process` re-primes), `latency_samples(&self) -> f32` (48 kHz: 624 + margin + RESAMPLE_DELAY_48), `pub const MARGIN_MS: f32 = 4.0` (tuned in Task 10).
  - Starvation: output fades to 0 over ~2 ms, `late += 1` per event, then re-primes and fades in.
  - Worker: rings sized ≥ 4 chunks; loop = apply pending model command (load/swap → `Llvc::load`, `reset`), process every full 208-sample chunk, `park_timeout(2 ms)`; callback `unpark`s after pushing a chunk boundary. Tries `pthread_setschedparam(SCHED_FIFO, 10)` via `extern "C"`; sets `rt` accordingly and prints one line if it fails. (rtkit D-Bus is out of scope.)
- Inline backend: runs the model synchronously when 208 down-samples accumulate; same priming/margin logic so offline output equals live minus scheduling.

- [ ] **Step 1: Failing tests** (path.rs, need weights → skip if absent):
  - `inline_matches_model`: 1 s of a 48 kHz sentence (`synth::vowel` ok) through `NeuralPath::inline` vs `Down3` → `llvc::convert` → `Up3` by hand, aligned by `latency_samples` → max diff < 1e-4.
  - `worker_matches_inline`: same input through `NeuralPath::worker` in 128-sample blocks with a short sleep between blocks to let the worker run → identical samples after priming.
  - `priming_returns_false_then_true`: first blocks return false and zeros; once primed, true.
  - `starvation_fades_to_silence`: worker paused via a test hook (`WorkerShared` flag `#[cfg(test)] stall`) → output fades to exactly 0 within 2 ms, never contains input samples, `late` = 1; resumes with fade-in.
  - `swap_model_keeps_flowing`: `load("llvc_nc")` mid-stream → `process` never blocks (each call < 1 ms) and output resumes within 50 ms.
  - `missing_model_state`: `load("nope")` → state `Missing`/`Error`, `ready()` false.
- [ ] **Step 2: Run** `cargo test neural::path` → FAIL.
- [ ] **Step 3: Implement** worker.rs and path.rs per the interface above.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** "Neural: worker thread and RT-safe NeuralPath".

### Task 6: Settings and `Voice` integration

**Files:** Modify `src/params.rs`, `src/dsp/chain.rs`, callers of `process_offline` (`src/main.rs`, `src/eval.rs`, chain tests).

**Interfaces:**
- Consumes: `NeuralPath`, `Llvc::load`, `model_path`
- Produces:
  - `Params.neural: bool`, `Params.neural_model: String`; `sanitized()` maps unknown model names to `"llvc"`; `apply_preset` leaves both untouched.
  - `Voice::attach_neural(&mut self, n: NeuralPath)` (control thread only)
  - `Meters.neural: bool` (neural output audible, mix > 0.5); `f0_in/f0_out` 0 while neural; `latency` = neural path latency while neural
  - `pub fn process_offline(sr: f32, p: &Params, x: &[f32], block: usize) -> Result<Vec<f32>, String>` — loads `model_path(&p.neural_model)` inline when `p.neural`; error text names `--fetch-model` when missing
- Behaviour in `process_block`: neural fed only while `p.neural && n.ready()`; `mix` glides 0↔1 over 20 ms toward `primed ? 1 : 0`; `shifted[i] = mix·neural + (1−mix)·shifter`; shifter skipped while mix == 1 and target == 1 (reset when it stops); on neural off, `NeuralPath::stop` once mix reaches 0. Rest of the chain unchanged.

- [ ] **Step 1: Failing tests:**
  - params: `old_settings_get_neural_defaults` (JSON without the fields → false/"llvc"), `preset_keeps_neural`, `bad_model_name_sanitized`.
  - chain: `natural_unchanged_with_neural_attached` (skip w/o weights: Voice with inline path attached and `neural=false` == plain Voice, bit-exact, blocks 64/100/1024); `neural_offline_runs` (`process_offline` with `neural=true` → output length = input, finite, F0 median of a male ARCTIC-like synth vowel rises ≥ 4 st); `toggle_is_click_free` (toggle at 0.5 s: max sample-to-sample step within 2× the steady-state max); `rapid_toggle_no_leak` (toggle every 50 ms for 2 s with neural on/off: correlation of output with dry input during neural-on spans < 0.2, no NaN); `missing_model_offline_error` (`XDG_DATA_HOME` → empty dir → `Err` mentioning `--fetch-model`).
- [ ] **Step 2: Run** `cargo test` → new tests FAIL, old ones still pass after the `Result` signature change (`.unwrap()` in tests, `?` in main/eval).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `cargo test` → all PASS (57+ existing + new).
- [ ] **Step 5: Commit** "Neural: settings and Voice crossfade between shifter and neural path".

### Task 7: Engine integration

**Files:** Modify `src/pw/mod.rs`

**Interfaces:**
- Consumes: `Worker`, `WorkerEnds`, `Voice::attach_neural`, `WorkerShared`
- Produces: `Engine::neural_status(&self) -> (NeuralState, u64 /*late*/, bool /*rt*/, String /*error*/)`; `Engine::reload_neural(&self)` (after a download). `Engine::start` spawns the worker and attaches `NeuralPath::worker` to the capture `Voice` before streams connect; loads the model when `p.neural` and the file exists. `Engine::update` loads on `neural` false→true (if not loaded) and on `neural_model` change. A load failure leaves Natural running and sets `Error` with the message.

- [ ] **Step 1: Manual check script** `scripts/neural-headless.sh`: runs `--headless --seconds 20 --set neural=true` against a PipeWire loopback (reuse `scripts/live-test.sh` pattern) and prints `neural_late`, dropped samples, rt flag.
- [ ] **Step 2: Implement**; headless prints a status line every 5 s with neural state, late count and latency.
- [ ] **Step 3: Run** `cargo test` (all pass) and the script → state Ready, late 0, dropped 0.
- [ ] **Step 4: Commit** "Neural: worker owned by the engine, model load/swap".

### Task 8: Window

**Files:** Modify `src/gui.rs`

**Interfaces:** Consumes `Engine::neural_status`, `Engine::reload_neural`, `fetch`, `model_path`.

UI copy (exact):
- Switch label: `Neural voice`
- Disabled note: `The neural voice sets pitch and formants`
- Download button: `Download neural voice (39 MB from Hugging Face)`; progress `Downloading… {mb:.1} / 39 MB`; error `Download failed: {err}`
- More settings row: `Neural model` with pills `Full` (llvc) / `Light` (llvc_nc)
- Late warning (like dropped samples): `Neural voice fell behind {n}× (computer busy)`
- Load error: `Neural voice could not load: {err}`

- [ ] **Step 1: Implement:** switch under the power circle; when on — preset pills, voice sliders (pitch target/semitones, formants, melody, low formants) inside `ui.add_enabled_ui(false, …)` with the note; *Tune to my voice* disabled; pitch readouts hidden while `Meters.neural`. Missing model → button; download on a background thread with progress via `Arc<AtomicU64>`; on success `reload_neural`. Settings saved like other fields.
- [ ] **Step 2: Run** the window (`cargo run --release`), screenshot states: off, on+missing, downloading, on+ready, Light selected. Check tone sliders still change the sound with Neural on.
- [ ] **Step 3: Commit** "Window: Neural voice switch, download, model choice".

### Task 9: CLI — bench and latency measurement

**Files:** Modify `src/main.rs` (`--bench` neural row, usage text), `src/pw/measure.rs`

**Interfaces:** `measure::run(p)` — when `p.neural`: requires `--stimulus FILE` (main passes it through; error text points to `scripts/fetch-corpus.sh`), plays it once after 1 s silence, records the virtual mic, reports `neural (speech): {ms:.1} ms` = lag of the max cross-correlation between 1 ms RMS envelopes of recording and stimulus (search 0–100 ms).

- [ ] **Step 1: Failing test** in measure.rs: `envelope_lag_finds_delay` (pure function `envelope_lag(a, b, sr, max_ms) -> f32` on a sentence vs itself delayed by 28.0 ms → 28 ± 1 ms; vs its offline neural conversion delayed 20 ms → 20 + `latency_samples`/48 ± 2 ms, skip w/o weights).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** `--bench` with neural prints mean and max ms per chunk over 60 s of input.
- [ ] **Step 6: Commit** "Neural: bench row and speech-based latency measurement".

### Task 10: Live acceptance, tuning, docs

**Files:** Modify `src/neural/path.rs` (`MARGIN_MS` if needed), `README.md`, `docs/design.md`, `docs/results.md`

- [ ] **Step 1:** `--measure-latency --set neural=true --stimulus <ARCTIC bdl sentence>` at quanta 64/128/256 → record numbers (expect ≈ 28–32 ms at 128).
- [ ] **Step 2:** 10-minute headless run at 128 with the GUI open and a browser playing video → `neural_late` 0, dropped 0. If not, raise `MARGIN_MS` in 1 ms steps and repeat Step 1–2.
- [ ] **Step 3:** `--eval CORPUS --set neural=true` vs Natural → table in results.md.
- [ ] **Step 4:** README: Neural voice section (what it is, one fixed voice, 16 kHz, ~30 ms, download), credits (LLVC © 2023 Koe AI, MIT; weights KoeAI/llvc_models, MIT, downloaded by the user). design.md: neural signal path.
- [ ] **Step 5: Commit** "Docs: neural voice mode, measured latency and eval".
