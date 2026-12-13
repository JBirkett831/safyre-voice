//! User settings, presets and their persistence.

use crate::dsp::intonation::PitchMode;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    /// false = bypass (dry voice to the virtual mic).
    pub enabled: bool,
    pub pitch_mode: PitchMode,
    /// Shift in semitones (semitone mode).
    pub semitones: f32,
    /// Target median F0 in Hz (target mode).
    pub target_hz: f32,
    /// Formant ratio, 1.15 = vocal tract 15 % shorter.
    pub formant: f32,
    /// Extra formant lift in the F1 region (×, on top of `formant`).
    pub low_boost: f32,
    /// Formant shift by spectral envelope warp instead of grain resampling
    /// (expert setting).
    pub formant_spectral: bool,
    /// Analysis grain half-width in periods (expert setting).
    pub grain_periods: f32,
    /// Grain crossfade delay in periods, 0 = newest grain (expert setting).
    pub grain_mix: f32,
    /// Intonation range expansion, 0 = speaker's own.
    pub intonation: f32,
    /// High shelf at 3 kHz in dB.
    pub brightness_db: f32,
    /// Low shelf at 250 Hz in dB (negative = less chest).
    pub body_db: f32,
    /// Aspiration noise amount 0..1.
    pub breath: f32,
    /// De-esser amount 0..1.
    pub deess: f32,
    /// Noise gate threshold in dBFS, -80 = off.
    pub gate_db: f32,
    pub output_db: f32,
    /// Raise a quiet voice to a normal call level (only ever up).
    pub auto_level: bool,
    pub monitor: bool,
    pub monitor_db: f32,
    /// Last chosen preset name ("Custom" after manual edits).
    pub preset: String,
    /// PipeWire node.name of the microphone, None = default.
    pub input_device: Option<String>,
    /// PipeWire node.name for the monitor, None = default.
    pub monitor_device: Option<String>,
    /// Requested graph quantum in frames.
    pub quantum: u32,
    /// Neural voice (LLVC) instead of the shifter.
    pub neural: bool,
    /// Neural checkpoint: one of `neural::MODEL_NAMES`.
    pub neural_model: String,
    /// Which way the voice goes. Files from before it: Feminine.
    pub direction: Direction,
    /// The other direction's voice settings, kept while this one is used.
    pub other: Option<VoiceSettings>,
}

/// Which way Safyre Voice moves a voice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    /// Male → feminine (higher pitch and formants).
    #[default]
    Feminine,
    /// Higher → masculine (lower pitch and formants).
    Masculine,
}

/// The settings that belong to one direction: what a preset sets. Fields
/// missing from a file are filled from that direction's Natural preset by
/// [`parse`]; `default` is only the last resort.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceSettings {
    pub pitch_mode: PitchMode,
    pub semitones: f32,
    pub target_hz: f32,
    pub formant: f32,
    pub low_boost: f32,
    pub formant_spectral: bool,
    pub grain_periods: f32,
    pub grain_mix: f32,
    pub intonation: f32,
    pub brightness_db: f32,
    pub body_db: f32,
    pub breath: f32,
    pub deess: f32,
    pub preset: String,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Params::default().voice()
    }
}

impl Default for Params {
    fn default() -> Self {
        preset("Natural").unwrap()
    }
}

pub const PRESETS: [&str; 5] = ["Natural", "Calm", "Soft", "Bright", "Subtle"];
pub const PRESETS_MASC: [&str; 4] = ["Natural", "Deep", "Soft", "Subtle"];

/// The presets of a direction, in window order.
pub fn presets(d: Direction) -> &'static [&'static str] {
    match d {
        Direction::Feminine => &PRESETS,
        Direction::Masculine => &PRESETS_MASC,
    }
}

/// A preset of the given direction, by name (any case).
pub fn preset_for(d: Direction, name: &str) -> Option<Params> {
    match d {
        Direction::Feminine => preset(name),
        Direction::Masculine => masculine_preset(name),
    }
}

/// Masculine presets: pitch and formants down, more chest, less brightness.
fn masculine_preset(name: &str) -> Option<Params> {
    let base = Params {
        semitones: -7.0,
        target_hz: 115.0,
        formant: 0.87,
        low_boost: 0.92,
        intonation: 0.0,
        brightness_db: -2.0,
        body_db: 3.0,
        breath: 0.0,
        deess: 0.2,
        preset: "Natural".into(),
        direction: Direction::Masculine,
        ..preset("Natural").expect("Natural")
    };
    let p = match name.to_ascii_lowercase().as_str() {
        "natural" => base,
        "deep" => Params {
            target_hz: 105.0,
            semitones: -9.0,
            formant: 0.84,
            low_boost: 0.9,
            body_db: 4.0,
            preset: "Deep".into(),
            ..base
        },
        "soft" => Params {
            target_hz: 125.0,
            semitones: -6.0,
            formant: 0.9,
            low_boost: 0.94,
            body_db: 1.0,
            brightness_db: -1.0,
            breath: 0.1,
            preset: "Soft".into(),
            ..base
        },
        "subtle" => Params {
            target_hz: 135.0,
            semitones: -4.0,
            formant: 0.94,
            low_boost: 0.96,
            body_db: 1.5,
            brightness_db: -1.0,
            preset: "Subtle".into(),
            ..base
        },
        _ => return None,
    };
    Some(p)
}

pub fn preset(name: &str) -> Option<Params> {
    let base = Params {
        enabled: true,
        pitch_mode: PitchMode::Target,
        semitones: 7.0,
        target_hz: 200.0,
        formant: 1.15,
        low_boost: 1.15,
        formant_spectral: true,
        grain_periods: 0.6,
        grain_mix: 0.5,
        intonation: 0.1,
        brightness_db: 3.0,
        body_db: -3.0,
        breath: 0.15,
        deess: 0.4,
        gate_db: -60.0,
        output_db: 0.0,
        auto_level: true,
        monitor: false,
        monitor_db: -6.0,
        preset: "Natural".into(),
        input_device: None,
        monitor_device: None,
        quantum: 128,
        neural: false,
        neural_model: "llvc".into(),
        direction: Direction::Feminine,
        other: None,
    };
    let p = match name.to_ascii_lowercase().as_str() {
        "natural" => base,
        // Natural with the speaker's own intonation range (melody 0)
        "calm" => Params {
            intonation: 0.0,
            preset: "Calm".into(),
            ..base
        },
        "soft" => Params {
            target_hz: 190.0,
            formant: 1.12,
            low_boost: 1.12,
            intonation: 0.15,
            brightness_db: 1.0,
            body_db: -4.0,
            breath: 0.35,
            deess: 0.5,
            preset: "Soft".into(),
            ..base
        },
        "bright" => Params {
            target_hz: 215.0,
            formant: 1.19,
            intonation: 0.3,
            brightness_db: 5.0,
            body_db: -2.0,
            breath: 0.1,
            deess: 0.6,
            preset: "Bright".into(),
            ..base
        },
        "subtle" => Params {
            target_hz: 175.0,
            formant: 1.09,
            low_boost: 1.08,
            intonation: 0.1,
            brightness_db: 2.0,
            body_db: -2.0,
            breath: 0.1,
            preset: "Subtle".into(),
            ..base
        },
        _ => return None,
    };
    Some(p)
}

impl Params {
    /// Apply a preset's voice settings, keeping devices, monitor, gate and
    /// the neural choice.
    pub fn apply_preset(&mut self, name: &str) -> bool {
        let Some(p) = preset_for(self.direction, name) else {
            return false;
        };
        *self = Params {
            enabled: self.enabled,
            gate_db: self.gate_db,
            output_db: self.output_db,
            auto_level: self.auto_level,
            monitor: self.monitor,
            monitor_db: self.monitor_db,
            input_device: self.input_device.clone(),
            monitor_device: self.monitor_device.clone(),
            quantum: self.quantum,
            neural: self.neural,
            neural_model: self.neural_model.clone(),
            direction: self.direction,
            other: self.other.clone(),
            ..p
        };
        true
    }

    /// This direction's voice settings.
    pub fn voice(&self) -> VoiceSettings {
        VoiceSettings {
            pitch_mode: self.pitch_mode,
            semitones: self.semitones,
            target_hz: self.target_hz,
            formant: self.formant,
            low_boost: self.low_boost,
            formant_spectral: self.formant_spectral,
            grain_periods: self.grain_periods,
            grain_mix: self.grain_mix,
            intonation: self.intonation,
            brightness_db: self.brightness_db,
            body_db: self.body_db,
            breath: self.breath,
            deess: self.deess,
            preset: self.preset.clone(),
        }
    }

    pub fn set_voice(&mut self, v: VoiceSettings) {
        self.pitch_mode = v.pitch_mode;
        self.semitones = v.semitones;
        self.target_hz = v.target_hz;
        self.formant = v.formant;
        self.low_boost = v.low_boost;
        self.formant_spectral = v.formant_spectral;
        self.grain_periods = v.grain_periods;
        self.grain_mix = v.grain_mix;
        self.intonation = v.intonation;
        self.brightness_db = v.brightness_db;
        self.body_db = v.body_db;
        self.breath = v.breath;
        self.deess = v.deess;
        self.preset = v.preset;
    }

    /// Change direction, keeping each side's voice settings: the side left
    /// is stored in `other`, the side chosen comes back from it (or starts
    /// at its Natural preset).
    pub fn switch_direction(&mut self, d: Direction) {
        if d == self.direction {
            return;
        }
        let cur = self.voice();
        let next = self
            .other
            .take()
            .unwrap_or_else(|| preset_for(d, "Natural").expect("Natural").voice());
        self.set_voice(next);
        self.other = Some(cur);
        self.direction = d;
        // A stored side from a hand-edited file: back into range.
        *self = std::mem::take(self).sanitized();
    }

    /// The neural voice runs: switched on, and Feminine (it is one fixed
    /// female voice).
    pub fn neural_on(&self) -> bool {
        self.neural && self.direction == Direction::Feminine
    }

    /// Clamp every field into its supported range.
    pub fn sanitized(mut self) -> Self {
        fn c(v: f32, lo: f32, hi: f32, d: f32) -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { d }
        }
        let d = preset_for(self.direction, "Natural").expect("Natural");
        if self.direction == Direction::Masculine {
            self.formant_spectral = true;
        }
        self.semitones = c(self.semitones, -16.0, 16.0, d.semitones);
        self.target_hz = c(self.target_hz, 60.0, 320.0, d.target_hz);
        self.formant = c(self.formant, 0.75, 1.4, d.formant);
        self.grain_periods = c(self.grain_periods, 0.5, 2.0, 0.6);
        self.grain_mix = c(self.grain_mix, 0.0, 2.0, 0.5);
        self.low_boost = c(self.low_boost, 0.8, 1.4, d.low_boost);
        self.intonation = c(self.intonation, 0.0, 1.0, d.intonation);
        self.brightness_db = c(self.brightness_db, -6.0, 9.0, d.brightness_db);
        self.body_db = c(self.body_db, -12.0, 6.0, d.body_db);
        self.breath = c(self.breath, 0.0, 1.0, d.breath);
        self.deess = c(self.deess, 0.0, 1.0, d.deess);
        self.gate_db = c(self.gate_db, -80.0, -20.0, -60.0);
        self.output_db = c(self.output_db, -20.0, 12.0, 0.0);
        self.monitor_db = c(self.monitor_db, -40.0, 6.0, -6.0);
        self.quantum = self.quantum.clamp(32, 2048).next_power_of_two();
        if !crate::neural::MODEL_NAMES.contains(&self.neural_model.as_str()) {
            self.neural_model = "llvc".into();
        }
        self
    }
}

pub fn config_dir() -> PathBuf {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(x).join("safyre-voice");
    }
    let home = std::env::var_os("HOME").unwrap_or_else(|| ".".into());
    PathBuf::from(home).join(".config").join("safyre-voice")
}

pub fn settings_path() -> PathBuf {
    config_dir().join("settings.json")
}

pub fn load() -> Params {
    load_checked().0
}

/// Load the settings. An unreadable file is moved aside to
/// `settings.json.bad` (so the next save doesn't destroy it) and a notice
/// for the user is returned with the defaults.
pub fn load_checked() -> (Params, Option<String>) {
    let path = settings_path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (Params::default(), None);
    };
    match parse(&text) {
        Ok(p) => (p.sanitized(), None),
        Err(e) => {
            let bad = path.with_extension("json.bad");
            let moved = std::fs::rename(&path, &bad).is_ok();
            let note = if moved {
                format!(
                    "Settings were unreadable ({e}); using defaults. The old file is {}",
                    bad.display()
                )
            } else {
                format!("Settings were unreadable ({e}); using defaults.")
            };
            (Params::default(), Some(note))
        }
    }
}

/// Parse a settings file. Files from before the spectral formant warp
/// (no `formant_spectral`) kept the grain length tuned for the resampling
/// path (0.75 periods); they move to the spectral path with its own tuned
/// length, so an unchanged preset stays that preset.
fn parse(text: &str) -> serde_json::Result<Params> {
    let mut v: serde_json::Value = serde_json::from_str(text)?;
    let old = v.is_object() && v.get("formant_spectral").is_none();
    // the stored other side: what's missing comes from its own Natural
    let masc = v.get("direction").and_then(|d| d.as_str()) == Some("masculine");
    let other_dir = if masc {
        Direction::Feminine
    } else {
        Direction::Masculine
    };
    if let Some(o) = v.get_mut("other").and_then(|o| o.as_object_mut())
        && let Ok(serde_json::Value::Object(d)) =
            serde_json::to_value(preset_for(other_dir, "Natural").expect("Natural").voice())
    {
        for (k, val) in d {
            o.entry(k).or_insert(val);
        }
    }
    let mut p: Params = serde_json::from_value(v)?;
    if old && (p.grain_periods - 0.75).abs() < 1e-6 {
        p.grain_periods = preset("Natural").unwrap().grain_periods;
    }
    Ok(p)
}

/// Held for the life of a process that runs the engine, so a second copy
/// doesn't publish a duplicate "Safyre Voice" microphone.
pub struct InstanceLock(#[allow(dead_code)] std::fs::File);

pub fn instance_lock() -> Result<InstanceLock, String> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    instance_lock_at(&dir.join("safyre-voice.lock"))
}

fn instance_lock_at(path: &std::path::Path) -> Result<InstanceLock, String> {
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    match f.try_lock() {
        Ok(()) => Ok(InstanceLock(f)),
        Err(std::fs::TryLockError::WouldBlock) => Err(
            "Safyre Voice is already running (only one copy can own the virtual microphone)".into(),
        ),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("{}: {e}", path.display())),
    }
}

pub fn save(p: &Params) -> std::io::Result<()> {
    let dir = config_dir();
    std::fs::create_dir_all(&dir)?;
    let tmp = dir.join(format!("settings.json.{}.tmp", std::process::id()));
    std::fs::write(
        &tmp,
        serde_json::to_string_pretty(p).map_err(std::io::Error::other)?,
    )?;
    std::fs::rename(tmp, settings_path())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_instance_lock() {
        let path = std::env::temp_dir().join(format!("sv-lock-{}", std::process::id()));
        let a = instance_lock_at(&path).unwrap();
        assert!(instance_lock_at(&path).is_err());
        drop(a);
        assert!(instance_lock_at(&path).is_ok());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn old_settings_load_as_feminine() {
        let p = parse(r#"{"formant":1.2}"#).unwrap();
        assert_eq!(p.direction, Direction::Feminine);
        assert_eq!(p.formant, 1.2);
        assert_eq!(p.other, None);
    }

    #[test]
    fn switching_keeps_each_sides_voice() {
        let mut p = Params {
            target_hz: 210.0,
            ..Params::default()
        };
        p.switch_direction(Direction::Masculine);
        assert_eq!(p.direction, Direction::Masculine);
        assert_eq!(p.target_hz, 115.0);
        assert_eq!(p.formant, 0.87);
        assert_eq!(p.preset, "Natural");
        p.target_hz = 120.0;
        p.switch_direction(Direction::Feminine);
        assert_eq!(p.target_hz, 210.0);
        p.switch_direction(Direction::Masculine);
        assert_eq!(p.target_hz, 120.0);
        // Same direction again: nothing moves.
        p.switch_direction(Direction::Masculine);
        assert_eq!(p.target_hz, 120.0);
    }

    #[test]
    fn switching_keeps_shared_settings() {
        let mut p = Params {
            gate_db: -45.0,
            output_db: 3.0,
            input_device: Some("mic".into()),
            monitor: true,
            quantum: 256,
            neural: true,
            ..Params::default()
        };
        let before = p.clone();
        p.switch_direction(Direction::Masculine);
        p.switch_direction(Direction::Feminine);
        assert_eq!(p.gate_db, before.gate_db);
        assert_eq!(p.output_db, before.output_db);
        assert_eq!(p.input_device, before.input_device);
        assert_eq!(p.monitor, before.monitor);
        assert_eq!(p.quantum, before.quantum);
        assert_eq!(p.neural, before.neural);
        assert_eq!(p.voice(), before.voice());
    }

    #[test]
    fn neural_only_feminine() {
        let mut p = Params {
            neural: true,
            ..Params::default()
        };
        assert!(p.neural_on());
        p.switch_direction(Direction::Masculine);
        assert!(!p.neural_on());
        assert!(p.neural, "the choice is kept for Feminine");
        p.switch_direction(Direction::Feminine);
        assert!(p.neural_on());
    }

    #[test]
    fn masculine_presets_go_down() {
        let mut lowest = f32::MAX;
        for n in PRESETS_MASC {
            let p = preset_for(Direction::Masculine, n).unwrap();
            assert_eq!(p.direction, Direction::Masculine);
            assert!(p.target_hz <= 150.0, "{n}");
            assert!(p.formant < 1.0, "{n}");
            assert!(p.low_boost <= 1.0, "{n}");
            assert_eq!(p.clone().sanitized(), p, "{n}");
            lowest = lowest.min(p.target_hz);
        }
        assert_eq!(
            preset_for(Direction::Masculine, "Deep").unwrap().target_hz,
            lowest
        );
        assert!(preset_for(Direction::Feminine, "Deep").is_none());
        assert_eq!(presets(Direction::Masculine), &PRESETS_MASC[..]);
        assert_eq!(presets(Direction::Feminine), &PRESETS[..]);
    }

    /// The resampling formant path breaks at masculine pitch ratios
    /// (~0.55): Masculine always uses the spectral warp.
    #[test]
    fn masculine_always_spectral() {
        let mut p = preset_for(Direction::Masculine, "Natural").unwrap();
        p.formant_spectral = false;
        assert!(p.sanitized().formant_spectral);
        let f = Params {
            formant_spectral: false,
            ..Params::default()
        }
        .sanitized();
        assert!(!f.formant_spectral, "Feminine keeps the expert choice");
    }

    #[test]
    fn masculine_semitones_negative() {
        let p = preset_for(Direction::Masculine, "Natural").unwrap();
        assert!(p.semitones < 0.0);
    }

    #[test]
    fn masculine_apply_preset_stays_masculine() {
        let mut p = Params::default();
        p.switch_direction(Direction::Masculine);
        assert!(p.apply_preset("Deep"));
        assert_eq!(p.direction, Direction::Masculine);
        assert!(p.other.is_some(), "the feminine side is kept");
        assert!(!p.apply_preset("Bright"), "a feminine-only preset");
    }

    /// A stored side from an older version (one voice field missing) still
    /// loads, filled in from that side's Natural preset; the file is kept.
    #[test]
    fn other_side_missing_a_field_still_loads() {
        let mut p = Params::default();
        p.switch_direction(Direction::Masculine);
        let mut v = serde_json::to_value(&p).unwrap();
        v["other"].as_object_mut().unwrap().remove("deess");
        let q = parse(&v.to_string()).expect("loads");
        assert_eq!(q.target_hz, p.target_hz);
        let other = q.other.unwrap();
        assert_eq!(other.target_hz, 200.0);
        assert_eq!(other.deess, preset("Natural").unwrap().deess);
        // the other way round: a stored Masculine side gets Masculine values
        let mut p = Params::default();
        p.switch_direction(Direction::Masculine);
        p.switch_direction(Direction::Feminine);
        let mut v = serde_json::to_value(&p).unwrap();
        v["other"].as_object_mut().unwrap().remove("target_hz");
        let q = parse(&v.to_string()).expect("loads");
        assert_eq!(q.other.unwrap().target_hz, 115.0);
    }

    #[test]
    fn settings_round_trip_with_direction() {
        let mut p = Params::default();
        p.switch_direction(Direction::Masculine);
        let s = serde_json::to_string(&p).unwrap();
        assert!(s.contains("\"direction\":\"masculine\""));
        assert_eq!(parse(&s).unwrap(), p);
    }

    #[test]
    fn presets_exist_and_are_sane() {
        for n in PRESETS {
            let p = preset(n).unwrap();
            assert_eq!(p.clone().sanitized(), p);
            assert_eq!(p.preset, n);
        }
        assert!(preset("NATURAL").is_some());
        assert!(preset("nope").is_none());
    }

    #[test]
    fn json_roundtrip_and_partial_files() {
        let mut p = preset("Soft").unwrap();
        p.input_device = Some("alsa_input.x".into());
        let s = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<Params>(&s).unwrap(), p);
        let partial: Params = serde_json::from_str(r#"{"formant": 1.2}"#).unwrap();
        assert_eq!(partial.formant, 1.2);
        assert_eq!(partial.target_hz, 200.0);
        let wild = Params {
            formant: f32::NAN,
            quantum: 100,
            ..Params::default()
        }
        .sanitized();
        assert_eq!(wild.formant, 1.15);
        assert_eq!(wild.quantum, 128);
    }

    #[test]
    fn settings_from_before_the_spectral_warp_migrate() {
        let mut old = serde_json::to_value(preset("Natural").unwrap()).unwrap();
        let o = old.as_object_mut().unwrap();
        o.remove("formant_spectral");
        o.insert("grain_periods".into(), 0.75.into());
        let p = parse(&old.to_string()).unwrap();
        assert_eq!(p, preset("Natural").unwrap());
        // an explicit choice in a current file is kept
        let q = Params {
            formant_spectral: false,
            grain_periods: 0.75,
            ..Params::default()
        };
        assert_eq!(parse(&serde_json::to_string(&q).unwrap()).unwrap(), q);
    }

    #[test]
    fn apply_preset_keeps_devices() {
        let mut p = Params {
            input_device: Some("mic".into()),
            monitor: true,
            ..Params::default()
        };
        assert!(p.apply_preset("bright"));
        assert_eq!(p.input_device.as_deref(), Some("mic"));
        assert!(p.monitor);
        assert_eq!(p.preset, "Bright");
    }

    #[test]
    fn old_settings_get_neural_defaults() {
        let mut old = serde_json::to_value(preset("Soft").unwrap()).unwrap();
        let o = old.as_object_mut().unwrap();
        o.remove("neural");
        o.remove("neural_model");
        let p = parse(&old.to_string()).unwrap();
        assert!(!p.neural);
        assert_eq!(p.neural_model, "llvc");
        assert_eq!(p, preset("Soft").unwrap());
    }

    #[test]
    fn preset_keeps_neural() {
        let mut p = Params {
            neural: true,
            neural_model: "llvc_nc".into(),
            ..Params::default()
        };
        assert!(p.apply_preset("soft"));
        assert!(p.neural);
        assert_eq!(p.neural_model, "llvc_nc");
        assert_eq!(p.preset, "Soft");
    }

    #[test]
    fn bad_model_name_sanitized() {
        for (name, want) in [
            ("llvc", "llvc"),
            ("llvc_nc", "llvc_nc"),
            ("../x", "llvc"),
            ("", "llvc"),
        ] {
            let p = Params {
                neural_model: name.into(),
                ..Params::default()
            }
            .sanitized();
            assert_eq!(p.neural_model, want, "{name}");
        }
    }

    #[test]
    fn save_and_load_use_xdg_config_home() {
        let dir = std::env::temp_dir().join(format!("sv-test-{}", std::process::id()));
        // SAFETY of set_var: this is the only test touching the environment.
        unsafe { std::env::set_var("XDG_CONFIG_HOME", &dir) };
        let p = preset("Bright").unwrap();
        save(&p).unwrap();
        assert_eq!(load(), p);
        // a corrupt file is kept aside, not silently overwritten later
        std::fs::write(settings_path(), "{ nope").unwrap();
        let (q, note) = load_checked();
        assert_eq!(q, Params::default());
        assert!(note.is_some());
        assert!(!settings_path().exists());
        let bad = config_dir().join("settings.json.bad");
        assert_eq!(std::fs::read_to_string(bad).unwrap(), "{ nope");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
