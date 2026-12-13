//! The full voice chain: high-pass, gate, shifter, tilt, breath, de-esser,
//! output gain, limiter, plus a dry/wet crossfade for bypass.

use super::filters::{Biquad, Envelope, coef, db_to_lin};
use super::intonation::{SEED_F0, SEED_F0_HIGH};
use super::noise::Noise;
use super::shifter::{MAX_BLOCK, Shifter};
use crate::neural::path::{NeuralPath, margin_for_quantum};
use crate::params::{Direction, Params};

/// Noise gate: opens when the envelope crosses the threshold, closes only
/// after it has stayed 12 dB below it for 200 ms, or after 1 s without
/// crossing the threshold (a steady background between the two levels
/// would otherwise hold it open for good). The wide hysteresis and long
/// hold keep soft word endings, fricatives and room reverb tails (in
/// simulated laptop-mic recordings it cuts 0.2–1.7 % of the speech
/// frames, see docs/results.md).
struct Gate {
    env: Envelope,
    gain: f32,
    open: bool,
    hold: u32,
    hold_len: u32,
    /// Samples since the envelope was last above the threshold.
    below: u32,
    stuck_len: u32,
    att: f32,
    rel: f32,
    thresh: f32,
}

impl Gate {
    fn new(sr: f32) -> Self {
        Gate {
            env: Envelope::new(sr, 0.002, 0.05),
            gain: 0.0,
            open: false,
            hold: 0,
            hold_len: (0.2 * sr) as u32,
            below: 0,
            stuck_len: sr as u32,
            att: coef(sr, 0.002),
            rel: coef(sr, 0.08),
            thresh: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        if self.thresh <= 0.0 {
            return x;
        }
        let e = self.env.process(x);
        if e > self.thresh {
            self.open = true;
            self.hold = self.hold_len;
            self.below = 0;
        } else {
            self.below = self.below.saturating_add(1);
            if e < self.thresh * 0.25 {
                if self.hold > 0 {
                    self.hold -= 1;
                } else {
                    self.open = false;
                }
            }
            // a steady background between the two levels would otherwise
            // keep the gate open for good
            if self.below > self.stuck_len {
                self.open = false;
            }
        }
        let target = if self.open { 1.0 } else { 0.0 };
        let c = if self.open { self.att } else { self.rel };
        self.gain = target + c * (self.gain - target);
        x * self.gain
    }
}

struct Breath {
    noise: Noise,
    hp: Biquad,
    lp: [Biquad; 2],
    env: Envelope,
    amount: f32,
}

impl Breath {
    #[inline]
    fn process(&mut self, voice: f32) -> f32 {
        if self.amount <= 0.0 {
            return voice;
        }
        let e = self.env.process(voice);
        let n = self.hp.process(self.noise.sample());
        let n = self.lp[0].process(n);
        let n = self.lp[1].process(n);
        voice + self.amount * 0.6 * e * n
    }
}

struct DeEsser {
    hp: Biquad,
    env_hi: Envelope,
    env_all: Envelope,
    amount: f32,
}

impl DeEsser {
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let h = self.hp.process(x);
        let eh = self.env_hi.process(h);
        let ea = self.env_all.process(x);
        if self.amount <= 0.0 {
            return x;
        }
        // sibilance: high band carries more than ~40 % of the envelope
        let ratio = eh / (0.4 * ea).max(1e-9);
        if ratio <= 1.0 {
            return x;
        }
        let g = ratio.powf(-self.amount * 1.5);
        x - (1.0 - g) * h
    }
}

struct Limiter {
    env: Envelope,
    gain: f32,
    rel: f32,
}

/// Gain reduction starts here (instant attack, no lookahead => no latency).
const LIMIT: f32 = 0.85;
/// Soft clip knee for whatever still gets above the threshold.
const KNEE: f32 = 0.92;
const CEILING: f32 = 0.99;

impl Limiter {
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let e = self.env.process(x);
        let target = if e > LIMIT { LIMIT / e } else { 1.0 };
        if target < self.gain {
            self.gain = target;
        } else {
            self.gain = target + self.rel * (self.gain - target);
        }
        let y = x * self.gain;
        let a = y.abs();
        if a <= KNEE {
            y
        } else {
            let k = CEILING - KNEE;
            y.signum() * (KNEE + k * ((a - KNEE) / k).tanh())
        }
    }
}

/// Speech level the auto level aims for (active speech RMS, dBFS): a
/// normal headset microphone level. Call apps treat a much quieter voice as
/// background: their noise suppression and voice detection cut word ends
/// and their own gain pumps the leftovers ("choppy", "compressed").
const LEVEL_TARGET_DB: f32 = -23.0;
/// Most the auto level raises a quiet microphone (it never lowers).
const LEVEL_MAX_DB: f32 = 24.0;
/// Below this the signal is not speech (and leaves the level alone).
const LEVEL_FLOOR_DB: f32 = -55.0;

/// Auto level: measures the speech level (only while someone speaks) and
/// slowly raises the voice to `LEVEL_TARGET_DB`. The gain only moves during
/// speech, so pauses and background are never pumped up.
struct Leveler {
    /// Short envelope (speech detector).
    env: Envelope,
    /// Mean speech power (τ 1.5 s), 0 until speech was heard.
    power: f32,
    power_k: f32,
    gain: f32,
    gain_k: f32,
    on: bool,
}

impl Leveler {
    fn new(sr: f32) -> Self {
        Leveler {
            env: Envelope::new(sr, 0.005, 0.05),
            power: 0.0,
            power_k: coef(sr, 1.5),
            gain: 1.0,
            gain_k: coef(sr, 0.5),
            on: true,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let e = self.env.process(x);
        if e > db_to_lin(LEVEL_FLOOR_DB) {
            let p = x * x;
            self.power = if self.power == 0.0 {
                p.max(1e-9)
            } else {
                p + self.power_k * (self.power - p)
            };
            let target = if self.on {
                (db_to_lin(LEVEL_TARGET_DB) / self.power.sqrt()).clamp(1.0, db_to_lin(LEVEL_MAX_DB))
            } else {
                1.0
            };
            self.gain = target + self.gain_k * (self.gain - target);
        }
        x * self.gain
    }

    fn reset(&mut self) {
        self.env.value = 0.0;
        self.power = 0.0;
        self.gain = 1.0;
    }
}

/// Meter readings of the last block.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meters {
    pub in_peak: f32,
    pub out_peak: f32,
    pub f0_in: f32,
    pub f0_out: f32,
    pub voiced: bool,
    /// Algorithmic latency of the active source (shifter or neural path)
    /// in samples.
    pub latency: f32,
    /// Neural output is what's heard (crossfade past half way).
    pub neural: bool,
}

pub struct Voice {
    sr: f32,
    hp: [Biquad; 2],
    gate: Gate,
    pub shifter: Shifter,
    /// Grains read with a window that is not a whole number of input
    /// periods leak a little DC/sub-F0 energy: removed here.
    post_hp: Biquad,
    low: Biquad,
    high: Biquad,
    /// Settings land here; `low`/`high`/`out_gain` glide towards them so
    /// slider moves don't click (zipper noise).
    low_target: Biquad,
    high_target: Biquad,
    out_gain_target: f32,
    glide: f32,
    breath: Breath,
    deess: DeEsser,
    limiter: Limiter,
    leveler: Leveler,
    out_gain: f32,
    wet: f32,
    wet_target: f32,
    wet_step: f32,
    pre: Vec<f32>,
    shifted: Vec<f32>,
    /// Neural source next to the shifter (None = no model attached).
    neural: Option<NeuralPath>,
    /// Settings ask for the neural voice.
    neural_on: bool,
    /// The neural path is being fed (needs `stop` once we stop feeding).
    neural_fed: bool,
    /// Crossfade shifter (0) → neural (1), glides over 20 ms.
    nmix: f32,
    /// The shifter was skipped (fully neural) and has been reset.
    shifter_idle: bool,
    nbuf: Vec<f32>,
    pub meters: Meters,
}

impl Voice {
    pub fn new(sr: f32, p: &Params) -> Self {
        let mut v = Voice {
            sr,
            hp: [
                Biquad::highpass(sr, 70.0, 0.54),
                Biquad::highpass(sr, 70.0, 1.31),
            ],
            gate: Gate::new(sr),
            shifter: Shifter::new(sr),
            post_hp: Biquad::highpass(sr, 80.0, 0.707),
            low: Biquad::identity(),
            high: Biquad::identity(),
            low_target: Biquad::identity(),
            high_target: Biquad::identity(),
            out_gain_target: 1.0,
            glide: 1.0 - coef(sr, 0.01),
            breath: Breath {
                noise: Noise::new(0x5afe),
                hp: Biquad::highpass(sr, 1500.0, 0.707),
                lp: [
                    Biquad::lowpass(sr, 7000.0, 0.54),
                    Biquad::lowpass(sr, 7000.0, 1.31),
                ],
                env: Envelope::new(sr, 0.0005, 0.004),
                amount: 0.0,
            },
            deess: DeEsser {
                hp: Biquad::highpass(sr, 5000.0, 0.707),
                env_hi: Envelope::new(sr, 0.001, 0.06),
                env_all: Envelope::new(sr, 0.001, 0.06),
                amount: 0.0,
            },
            limiter: Limiter {
                env: Envelope::new(sr, 0.0, 0.1),
                gain: 1.0,
                rel: coef(sr, 0.1),
            },
            leveler: Leveler::new(sr),
            out_gain: 1.0,
            wet: 1.0,
            wet_target: 1.0,
            wet_step: 1.0 / (0.02 * sr),
            pre: vec![0.0; MAX_BLOCK],
            shifted: vec![0.0; MAX_BLOCK],
            neural: None,
            neural_on: false,
            neural_fed: false,
            nmix: 0.0,
            shifter_idle: false,
            nbuf: vec![0.0; MAX_BLOCK],
            meters: Meters::default(),
        };
        v.set_params(p);
        v.wet = v.wet_target;
        v.low = v.low_target;
        v.high = v.high_target;
        v.out_gain = v.out_gain_target;
        v
    }

    /// Update settings. Allocation free (safe on the audio thread).
    pub fn set_params(&mut self, p: &Params) {
        let sr = self.sr;
        let s = &mut self.shifter;
        s.alpha = p.formant;
        s.low_boost = p.low_boost;
        s.spectral = p.formant_spectral;
        s.grain_periods = p.grain_periods;
        s.grain_mix = p.grain_mix;
        s.intonation.mode = p.pitch_mode;
        s.intonation.semitones = p.semitones;
        s.intonation.target_hz = p.target_hz;
        s.intonation.expand = p.intonation;
        s.intonation.set_seed(match p.direction {
            Direction::Feminine => SEED_F0,
            Direction::Masculine => SEED_F0_HIGH,
        });
        self.low_target = Biquad::low_shelf(sr, 250.0, p.body_db);
        self.high_target = Biquad::high_shelf(sr, 3000.0, p.brightness_db);
        self.breath.amount = p.breath;
        self.deess.amount = p.deess;
        self.gate.thresh = if p.gate_db <= -79.9 {
            0.0
        } else {
            db_to_lin(p.gate_db)
        };
        self.out_gain_target = db_to_lin(p.output_db);
        self.leveler.on = p.auto_level;
        self.wet_target = if p.enabled { 1.0 } else { 0.0 };
        self.neural_on = p.neural_on();
    }

    /// Install the neural source (control thread only: drops the old one).
    /// It is used while the settings have `neural` on and it is `ready()`.
    /// The new path starts unprimed; the shifter covers until it is.
    pub fn attach_neural(&mut self, n: NeuralPath) {
        self.neural = Some(n);
        self.neural_fed = false;
        self.nmix = 0.0;
        self.shifter_idle = false;
    }

    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        // the neural margin must cover the whole callback, not one piece
        if let Some(np) = self.neural.as_mut() {
            np.cover(input.len());
        }
        for (i, o) in input.chunks(MAX_BLOCK).zip(output.chunks_mut(MAX_BLOCK)) {
            self.process_block(i, o);
        }
    }

    /// Clear every signal state (after a numerical blow-up). Allocation free.
    pub fn reset(&mut self) {
        for f in self.hp.iter_mut() {
            f.reset();
        }
        self.gate.env.value = 0.0;
        self.gate.gain = 0.0;
        self.shifter.reset();
        for f in [&mut self.post_hp, &mut self.low, &mut self.high] {
            f.reset();
        }
        self.breath.hp.reset();
        for f in self.breath.lp.iter_mut() {
            f.reset();
        }
        self.breath.env.value = 0.0;
        self.deess.hp.reset();
        self.deess.env_hi.value = 0.0;
        self.deess.env_all.value = 0.0;
        self.limiter.env.value = 0.0;
        self.limiter.gain = 1.0;
        self.leveler.reset();
        // the neural path re-primes (shifter covers meanwhile)
        if let Some(np) = self.neural.as_mut() {
            np.stop();
        }
        self.neural_fed = false;
        self.nmix = 0.0;
        self.shifter_idle = false;
    }

    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let n = input.len();
        let mut in_peak = 0.0f32;
        for (i, &x) in input.iter().enumerate() {
            // one NaN/Inf would poison every filter state for good
            let x = if x.is_finite() {
                x.clamp(-4.0, 4.0)
            } else {
                0.0
            };
            in_peak = in_peak.max(x.abs());
            let y = self.hp[0].process(x);
            let y = self.hp[1].process(y);
            self.pre[i] = self.gate.process(y);
        }
        self.run_sources(n);
        let mut out_peak = 0.0f32;
        let mut bad = false;
        for i in 0..n {
            let mut y = self.post_hp.process(self.shifted[i]);
            let k = self.glide;
            self.low.glide_to(&self.low_target, k);
            self.high.glide_to(&self.high_target, k);
            self.out_gain += k * (self.out_gain_target - self.out_gain);
            y = self.high.process(self.low.process(y));
            y = self.breath.process(y);
            y = self.deess.process(y);
            // dry path is the gated input (no shifter latency)
            if self.wet != self.wet_target {
                let d = self.wet_target - self.wet;
                self.wet += d.clamp(-self.wet_step, self.wet_step);
            }
            let mixed = self.wet * y + (1.0 - self.wet) * self.pre[i];
            let o = self
                .limiter
                .process(self.leveler.process(mixed) * self.out_gain);
            out_peak = out_peak.max(o.abs());
            output[i] = if o.is_finite() {
                o
            } else {
                bad = true;
                0.0
            };
        }
        if bad {
            self.reset();
        }
        let s = &self.shifter;
        let neural = self.nmix > 0.5;
        let voiced = s.voiced && !neural;
        self.meters = Meters {
            in_peak,
            out_peak,
            f0_in: if voiced { s.last_f0_in } else { 0.0 },
            f0_out: if voiced { s.last_f0_out } else { 0.0 },
            voiced,
            latency: match (&self.neural, neural) {
                (Some(np), true) => np.latency_samples(),
                _ => s.latency_samples,
            },
            neural,
        };
    }

    /// Fill `shifted[..n]` from `pre[..n]`: the shifter, the neural path,
    /// or a crossfade of the two. With the neural voice off and faded out
    /// this is exactly the shifter (no extra arithmetic).
    fn run_sources(&mut self, n: usize) {
        // during a model swap the shifter covers instead of a silent gap
        let want = self.neural_on
            && self
                .neural
                .as_ref()
                .is_some_and(|p| p.ready() && !p.loading());
        // keep feeding while neural is still audible (fading out)
        let feed = want || self.nmix > 0.0;
        let mut primed = false;
        if let Some(np) = self.neural.as_mut() {
            if feed {
                primed = np.process(&self.pre[..n], &mut self.nbuf[..n]);
                self.neural_fed = true;
            } else if self.neural_fed {
                np.stop();
                self.neural_fed = false;
            }
        }
        // a block that is still priming keeps the shifter
        let target = if want && primed { 1.0 } else { 0.0 };
        if self.nmix == 1.0 && target == 1.0 {
            if !self.shifter_idle {
                self.shifter.reset();
                self.shifter_idle = true;
            }
            self.shifted[..n].copy_from_slice(&self.nbuf[..n]);
            return;
        }
        self.shifter_idle = false;
        self.shifter.process(&self.pre[..n], &mut self.shifted[..n]);
        if self.nmix == 0.0 && target == 0.0 {
            return;
        }
        // same 20 ms glide as the wet mix; lands exactly on 0 / 1
        let step = self.wet_step;
        for i in 0..n {
            let d = target - self.nmix;
            self.nmix = if d.abs() <= step {
                target
            } else {
                self.nmix + step.copysign(d)
            };
            let m = self.nmix;
            self.shifted[i] = m * self.nbuf[i] + (1.0 - m) * self.shifted[i];
        }
    }
}

/// Process a whole buffer offline with a given block size.
pub fn process_offline(sr: f32, p: &Params, x: &[f32], block: usize) -> Result<Vec<f32>, String> {
    process_offline_in(sr, p, x, block, &crate::neural::models_dir())
}

pub fn process_offline_in(
    sr: f32,
    p: &Params,
    x: &[f32],
    block: usize,
    models: &std::path::Path,
) -> Result<Vec<f32>, String> {
    let mut v = Voice::new(sr, p);
    if p.neural_on() {
        if sr != 48000.0 {
            return Err(format!("the neural voice runs at 48 kHz, not {sr} Hz"));
        }
        let m = crate::neural::load_model_from(models, &p.neural_model)?;
        v.attach_neural(NeuralPath::inline(m, margin_for_quantum(block.max(1))));
    }
    let mut y = vec![0.0; x.len()];
    for (i, o) in x.chunks(block.max(1)).zip(y.chunks_mut(block.max(1))) {
        v.process(i, o);
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis;
    use crate::params::{PRESETS, preset};
    use crate::synth;

    const SR: f32 = 48000.0;

    /// The neural voice is one fixed female voice: Masculine never uses it,
    /// whatever the switch says.
    #[test]
    fn neural_switch_ignored_in_masculine() {
        use crate::params::Direction;
        let mut p = Params {
            neural: true,
            ..Params::default()
        };
        let mut c = Voice::new(SR, &p);
        assert!(c.neural_on);
        p.switch_direction(Direction::Masculine);
        c.set_params(&p);
        assert!(!c.neural_on);
    }

    #[test]
    fn masculine_presets_make_a_male_range_voice_from_female_vowels() {
        use crate::params::{Direction, PRESETS_MASC, preset_for};
        let fem = |f: [f32; 3]| [f[0] * 1.17, f[1] * 1.17, f[2] * 1.15];
        let mut x = vec![];
        for (fm, f0) in [
            (fem(synth::MALE_A), 205.0),
            (fem(synth::MALE_I), 215.0),
            (fem(synth::MALE_AE), 200.0),
            (fem(synth::MALE_U), 220.0),
        ] {
            x.extend(synth::vowel(SR, f0, &fm, 1.0, 1.0));
        }
        for name in PRESETS_MASC {
            let p = preset_for(Direction::Masculine, name).unwrap();
            let y = process_offline(SR, &p, &x, 128).unwrap();
            let f0 = analysis::f0_stats(SR, &y[48000..]).median;
            assert!((85.0..=150.0).contains(&f0), "{name}: F0 {f0}");
            assert!(
                (f0 / p.target_hz - 1.0).abs() < 0.08,
                "{name}: F0 {f0} vs {}",
                p.target_hz
            );
            assert!(y.iter().all(|v| v.is_finite() && v.abs() <= CEILING));
            assert!(analysis::dc(&y).abs() < 1e-3);
            let dl = analysis::active_level_db(SR, &y) - analysis::active_level_db(SR, &x);
            assert!(dl.abs() < 3.0, "{name}: level {dl}");
        }
    }

    #[test]
    fn presets_make_a_female_range_voice_from_male_vowels() {
        let mut x = vec![];
        for (fm, f0) in [
            (synth::MALE_A, 105.0),
            (synth::MALE_I, 115.0),
            (synth::MALE_AE, 110.0),
            (synth::MALE_U, 120.0),
        ] {
            x.extend(synth::vowel(SR, f0, &fm, 1.0, 1.0));
        }
        for name in PRESETS {
            let p = preset(name).unwrap();
            let y = process_offline(SR, &p, &x, 128).unwrap();
            let f0 = analysis::f0_stats(SR, &y[48000..]).median;
            assert!((165.0..=255.0).contains(&f0), "{name}: F0 {f0}");
            assert!(y.iter().all(|v| v.is_finite() && v.abs() <= CEILING));
            assert!(analysis::dc(&y).abs() < 1e-3);
            let dl = analysis::active_level_db(SR, &y) - analysis::active_level_db(SR, &x);
            assert!(dl.abs() < 3.0, "{name}: level {dl}");
        }
    }

    #[test]
    fn formant_only_shift_has_no_dc() {
        let mut p = preset("Natural").unwrap();
        p.pitch_mode = crate::dsp::intonation::PitchMode::Semitones;
        p.semitones = 0.0;
        p.intonation = 0.0;
        let x = synth::vowel(SR, 110.0, &synth::MALE_AE, 1.0, 1.0);
        let y = process_offline(SR, &p, &x, 128).unwrap();
        assert!(analysis::dc(&y).abs() < 2e-4, "{}", analysis::dc(&y));
    }

    #[test]
    fn gate_silences_low_noise_and_keeps_speech() {
        let p = preset("Natural").unwrap();
        let mut x: Vec<f32> = synth::white(SR, 0.5, 4).iter().map(|v| v * 0.001).collect();
        x.extend(synth::vowel(SR, 110.0, &synth::MALE_A, 0.5, 0.0));
        let y = process_offline(SR, &p, &x, 128).unwrap();
        assert!(analysis::rms(&y[4800..24000]) < 1e-5);
        assert!(analysis::rms(&y[30000..]) > 0.05);
    }

    #[test]
    fn gate_closes_on_background_between_its_thresholds() {
        // speech, then a steady background (envelope about -66 dBFS): above
        // the close level (12 dB under the -60 dBFS threshold), below the
        // open one
        let p = preset("Natural").unwrap();
        let mut x = synth::vowel(SR, 110.0, &synth::MALE_A, 0.5, 0.0);
        x.extend(synth::white(SR, 3.0, 5).iter().map(|v| v * 8e-4));
        let y = process_offline(SR, &p, &x, 128).unwrap();
        let n = x.len();
        assert!(analysis::rms(&y[n - 48000..]) < 1e-5);
    }

    #[test]
    fn bypass_passes_the_dry_voice_without_latency() {
        let mut p = preset("Natural").unwrap();
        p.enabled = false;
        p.brightness_db = 0.0;
        let x = synth::vowel(SR, 110.0, &synth::MALE_A, 0.5, 0.0);
        let y = process_offline(SR, &p, &x, 128).unwrap();
        // only the gate's 2 ms attack ramp delays the threshold crossing
        let d = analysis::onset_delay(&x, &y, 0.05).unwrap();
        assert!((0..100).contains(&d), "{d}");
        assert!((analysis::f0_stats(SR, &y).median - 110.0).abs() < 1.0);
    }

    #[test]
    fn nan_or_inf_input_does_not_silence_the_output() {
        let p = preset("Natural").unwrap();
        let v = synth::vowel(SR, 110.0, &synth::MALE_A, 1.0, 0.0);
        let clean = process_offline(SR, &p, &v, 128).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = v.clone();
            x[1000] = bad;
            let mut voice = Voice::new(SR, &p);
            let mut y = vec![0.0; x.len()];
            for (i, o) in x.chunks(128).zip(y.chunks_mut(128)) {
                voice.process(i, o);
            }
            assert!(y.iter().all(|s| s.is_finite()));
            let (a, b) = (analysis::rms(&y[24000..]), analysis::rms(&clean[24000..]));
            assert!((a / b - 1.0).abs() < 0.1, "{bad}: {a} vs {b}");
        }
    }

    #[test]
    fn setting_changes_glide_instead_of_jumping() {
        let mut p = preset("Natural").unwrap();
        p.enabled = false;
        p.gate_db = -80.0;
        let x: Vec<f32> = synth::sine(SR, 1000.0, 0.5)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let mut voice = Voice::new(SR, &p);
        let mut y = vec![0.0; x.len()];
        voice.process(&x[..9600], &mut y[..9600]);
        p.output_db = 12.0;
        p.brightness_db = 8.0;
        voice.set_params(&p);
        voice.process(&x[9600..], &mut y[9600..]);
        let before = analysis::peak(&y[9600 - 96..9600]);
        let first = analysis::peak(&y[9600..9600 + 96]);
        let later = analysis::peak(&y[19200..20000]);
        assert!(first < before * 1.5, "{before} -> {first}");
        assert!(later > before * 3.0, "{before} -> {later}");
    }

    /// Active speech level (dBFS) of the last second.
    fn last_second_db(y: &[f32]) -> f32 {
        analysis::active_level_db(SR, &y[y.len() - 48000..])
    }

    fn scaled(x: &[f32], k: f32) -> Vec<f32> {
        x.iter().map(|v| v * k).collect()
    }

    #[test]
    fn auto_level_raises_a_quiet_microphone_to_call_level() {
        let p = preset("Natural").unwrap();
        let v = synth::vowel(SR, 110.0, &synth::MALE_A, 4.0, 1.0);
        let k = db_to_lin(-45.0) / db_to_lin(analysis::active_level_db(SR, &v));
        let x = scaled(&v, k);
        let y = process_offline(SR, &p, &x, 128).unwrap();
        let out = last_second_db(&y);
        assert!((out - LEVEL_TARGET_DB).abs() < 2.0, "{out} dBFS");
    }

    #[test]
    fn auto_level_never_lowers_a_loud_voice_or_works_when_off() {
        let mut p = preset("Natural").unwrap();
        let v = synth::vowel(SR, 110.0, &synth::MALE_A, 3.0, 1.0);
        for (in_db, on) in [(-15.0, true), (-45.0, false)] {
            p.auto_level = on;
            let k = db_to_lin(in_db) / db_to_lin(analysis::active_level_db(SR, &v));
            let x = scaled(&v, k);
            let y = process_offline(SR, &p, &x, 128).unwrap();
            let dl = last_second_db(&y) - in_db;
            assert!(dl.abs() < 2.0, "{in_db} dBFS, auto {on}: {dl} dB");
        }
    }

    #[test]
    fn auto_level_does_not_raise_the_pause_after_speech() {
        // quiet speech, then a long pause with faint room noise under the
        // gate: the pause stays silent
        let p = preset("Natural").unwrap();
        let v = synth::vowel(SR, 110.0, &synth::MALE_A, 2.0, 1.0);
        let k = db_to_lin(-45.0) / db_to_lin(analysis::active_level_db(SR, &v));
        let mut x = scaled(&v, k);
        x.extend(synth::white(SR, 3.0, 4).iter().map(|v| v * 2e-4));
        let y = process_offline(SR, &p, &x, 128).unwrap();
        assert!(analysis::rms(&y[y.len() - 48000..]) < 1e-4);
    }

    #[test]
    fn loud_input_is_limited() {
        let p = preset("Bright").unwrap();
        let x: Vec<f32> = synth::vowel(SR, 110.0, &synth::MALE_A, 0.5, 0.0)
            .iter()
            .map(|v| v * 3.0)
            .collect();
        let y = process_offline(SR, &p, &x, 128).unwrap();
        assert!(analysis::peak(&y) <= CEILING);
    }

    #[test]
    fn deesser_reduces_sibilance() {
        let mut p = preset("Natural").unwrap();
        p.breath = 0.0;
        let hiss: Vec<f32> = {
            let mut hp = Biquad::highpass(SR, 6000.0, 0.707);
            synth::white(SR, 0.5, 8)
                .iter()
                .map(|v| hp.process(*v))
                .collect()
        };
        p.deess = 0.0;
        let a = analysis::rms(&process_offline(SR, &p, &hiss, 128).unwrap()[9600..]);
        p.deess = 1.0;
        let b = analysis::rms(&process_offline(SR, &p, &hiss, 128).unwrap()[9600..]);
        assert!(b < a * 0.7, "{a} {b}");
    }
}

#[cfg(test)]
mod latency_tests {
    use super::*;
    use crate::analysis;
    use crate::params::preset;
    use crate::synth;

    const SR: f32 = 48000.0;

    /// A level step inside an established vowel must come out after the
    /// voiced-path latency (~h_o + h_a + part of a period), not after the
    /// pitch tracker re-acquires voicing.
    #[test]
    fn voiced_level_step_latency() {
        let mut p = preset("Natural").unwrap();
        p.gate_db = -80.0;
        // onsets are found by an absolute threshold: keep the level fixed
        p.auto_level = false;
        let v = synth::vowel(SR, 110.0, &synth::MALE_A, 0.35, 0.0);
        let mut x = vec![];
        for _ in 0..6 {
            for i in 0..24000 {
                let s = v.get(i).copied().unwrap_or(0.0);
                x.push(if i < 7200 { s * 0.04 } else { s });
            }
        }
        let y = process_offline(SR, &p, &x, 128).unwrap();
        for k in 1..6 {
            let a = &x[k * 24000..(k + 1) * 24000];
            let b = &y[k * 24000..(k + 1) * 24000];
            let d = analysis::onset_delay(a, b, 0.08).unwrap() as f32 / SR * 1000.0;
            assert!((7.0..23.0).contains(&d), "cycle {k}: {d} ms");
        }
    }
}

#[cfg(test)]
mod neural_tests {
    use super::*;
    use crate::analysis;
    use crate::neural::llvc::Llvc;
    use crate::neural::path::{NeuralPath, margin_for_quantum};
    use crate::neural::{load_model_from, models_dir};
    use crate::params::preset;
    use crate::synth;

    const SR: f32 = 48000.0;

    fn model() -> Option<Llvc> {
        match load_model_from(&models_dir(), "llvc") {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    /// A male vowel sequence (ARCTIC-like range, ~110 Hz, a little vibrato).
    fn male_speech(seconds: f32) -> Vec<f32> {
        let mut x = vec![];
        let mut k = 0;
        while (x.len() as f32) < seconds * SR {
            let (fm, f0) = [
                (synth::MALE_A, 105.0),
                (synth::MALE_I, 115.0),
                (synth::MALE_AE, 110.0),
                (synth::MALE_U, 120.0),
            ][k % 4];
            x.extend(synth::vowel(SR, f0, &fm, 0.5, 0.5));
            k += 1;
        }
        x.truncate((seconds * SR) as usize);
        x
    }

    /// Run `x` in `block`-sized calls, calling `ctl(voice, sample_pos)`
    /// before each block.
    fn run(
        v: &mut Voice,
        x: &[f32],
        block: usize,
        mut ctl: impl FnMut(&mut Voice, usize),
    ) -> Vec<f32> {
        let mut y = vec![0.0; x.len()];
        let mut pos = 0;
        for (i, o) in x.chunks(block).zip(y.chunks_mut(block)) {
            ctl(v, pos);
            v.process(i, o);
            pos += i.len();
        }
        y
    }

    fn max_step(y: &[f32]) -> f32 {
        y.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn natural_unchanged_with_neural_attached() {
        let Some(m) = model() else { return };
        let p = preset("Natural").unwrap();
        assert!(!p.neural);
        let x = male_speech(1.5);
        let mut m = Some(m);
        for block in [64, 100, 1024] {
            let mut plain = Voice::new(SR, &p);
            let mut with = Voice::new(SR, &p);
            let model = m.take().unwrap_or_else(|| model().unwrap());
            with.attach_neural(NeuralPath::inline(model, margin_for_quantum(block)));
            let a = run(&mut plain, &x, block, |_, _| {});
            let b = run(&mut with, &x, block, |_, _| {});
            assert!(
                a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()),
                "block {block} differs"
            );
            assert!(!with.meters.neural);
        }
    }

    #[test]
    fn neural_offline_runs() {
        if model().is_none() {
            return;
        }
        // the shifter set to leave pitch alone: any rise is the model's
        let mut p = preset("Natural").unwrap();
        p.pitch_mode = crate::dsp::intonation::PitchMode::Semitones;
        p.semitones = 0.0;
        p.intonation = 0.0;
        p.neural = true;
        let x = male_speech(3.0);
        let y = process_offline(SR, &p, &x, 128).unwrap();
        assert_eq!(y.len(), x.len());
        assert!(y.iter().all(|v| v.is_finite()));
        let fi = analysis::f0_stats(SR, &x[SR as usize..]).median;
        let fo = analysis::f0_stats(SR, &y[SR as usize..]).median;
        let st = 12.0 * (fo / fi).log2();
        assert!(st >= 4.0, "F0 {fi} -> {fo} ({st:.1} st)");
    }

    #[test]
    fn toggle_is_click_free() {
        let Some(m) = model() else { return };
        let mut p = preset("Natural").unwrap();
        p.gate_db = -80.0;
        let x = male_speech(3.0);
        let mut v = Voice::new(SR, &p);
        v.attach_neural(NeuralPath::inline(m, margin_for_quantum(128)));
        // block-aligned toggle points
        let on = 24000 / 128 * 128;
        let off = 84000 / 128 * 128;
        let mut seen = false;
        let y = run(&mut v, &x, 128, |v, pos| {
            let want = (on..off).contains(&pos);
            if want != p.neural {
                if !want {
                    seen = v.meters.neural;
                }
                p.neural = want;
                v.set_params(&p);
            }
        });
        assert!(seen, "neural output not audible before switching off");
        assert!(!v.meters.neural);
        assert!(y.iter().all(|s| s.is_finite()));
        let s = SR as usize;
        // steady state: Natural before the toggle, neural well after it,
        // Natural again well after switching back
        let steady = max_step(&y[s / 5..on])
            .max(max_step(&y[on + s / 5..off]))
            .max(max_step(&y[off + s / 5..]));
        let around = max_step(&y[on..on + s / 5]).max(max_step(&y[off..off + s / 5]));
        assert!(
            around <= 2.0 * steady,
            "toggle step {around} vs steady {steady}"
        );
    }

    #[test]
    fn rapid_toggle_no_leak() {
        let Some(m) = model() else { return };
        let mut p = preset("Natural").unwrap();
        p.gate_db = -80.0;
        let x = male_speech(2.0);
        let mut v = Voice::new(SR, &p);
        v.attach_neural(NeuralPath::inline(m, margin_for_quantum(128)));
        let span = (0.05 * SR) as usize;
        let mut on_blocks = 0;
        let y = run(&mut v, &x, 96, |v, pos| {
            on_blocks += v.meters.neural as usize;
            let want = (pos / span).is_multiple_of(2);
            if want != p.neural {
                p.neural = want;
                v.set_params(&p);
            }
        });
        assert!(y.iter().all(|s| s.is_finite()));
        let (mut xy, mut xx, mut yy) = (0.0f64, 0.0f64, 0.0f64);
        for (i, (&a, &b)) in x.iter().zip(&y).enumerate() {
            if (i / span).is_multiple_of(2) {
                xy += a as f64 * b as f64;
                xx += a as f64 * a as f64;
                yy += b as f64 * b as f64;
            }
        }
        assert!(on_blocks > 100, "neural audible in {on_blocks} blocks");
        let r = xy / (xx * yy).sqrt().max(1e-12);
        assert!(r.abs() < 0.2, "dry correlation {r}");
    }

    #[test]
    fn voice_with_neural_is_allocation_free() {
        let Some(m) = model() else { return };
        let mut p = preset("Natural").unwrap();
        p.neural = true;
        let x = male_speech(1.0);
        let mut y = vec![0.0; x.len()];
        let mut v = Voice::new(SR, &p);
        v.attach_neural(NeuralPath::inline(m, margin_for_quantum(128)));
        let before = crate::neural::test_alloc::count();
        for (k, (i, o)) in x.chunks(128).zip(y.chunks_mut(128)).enumerate() {
            // on, off (fade out, stop), on again (re-prime)
            p.neural = !(150..250).contains(&k);
            v.set_params(&p);
            v.process(i, o);
        }
        assert_eq!(crate::neural::test_alloc::count() - before, 0);
    }

    /// A model swap fades to the shifter (audible) instead of a silent
    /// gap, and back to neural once the new model runs.
    #[test]
    fn swap_keeps_shifter_audible() {
        use crate::neural::worker::{NeuralState, Worker};
        use std::sync::atomic::Ordering;
        let (w, e) = Worker::spawn();
        let sh = w.shared();
        w.load_identity();
        let wait = |what: &str, f: &dyn Fn() -> bool| {
            let t = std::time::Instant::now();
            while !f() {
                assert!(t.elapsed().as_secs() < 10, "timed out: {what}");
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        };
        wait("identity", &|| {
            sh.state() == NeuralState::Ready && !sh.loading.load(Ordering::Acquire)
        });
        let mut p = preset("Natural").unwrap();
        p.gate_db = -80.0;
        p.neural = true;
        let mut v = Voice::new(SR, &p);
        v.attach_neural(NeuralPath::worker(e, margin_for_quantum(128)));
        let x = male_speech(2.0);
        let mut y = vec![0.0; 128];
        let mut blocks = x.chunks(128).cycle();
        // paced so the worker keeps up: neural becomes what's heard
        for _ in 0..200 {
            v.process(blocks.next().unwrap(), &mut y);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(v.meters.neural);
        // the load stays pending while the worker is stalled
        sh.stall.store(true, Ordering::Release);
        w.load_identity();
        let mut silent_run = 0usize;
        let mut run_now = 0usize;
        for _ in 0..200 {
            v.process(blocks.next().unwrap(), &mut y);
            if y.iter().all(|&s| s == 0.0) {
                run_now += 1;
                silent_run = silent_run.max(run_now);
            } else {
                run_now = 0;
            }
        }
        assert!(!v.meters.neural, "neural still heard during the swap");
        assert!(silent_run < 3, "{silent_run} silent blocks during the swap");
        sh.stall.store(false, Ordering::Release);
        wait("swap", &|| {
            sh.state() == NeuralState::Ready && !sh.loading.load(Ordering::Acquire)
        });
        for _ in 0..200 {
            v.process(blocks.next().unwrap(), &mut y);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(v.meters.neural, "neural not back after the swap");
        assert_eq!(sh.late.load(Ordering::Relaxed), 0);
    }

    /// The graph runs 1024/2048 frames although 128 was asked for. Voice
    /// splits the callback into MAX_BLOCK pieces, but the worker only gets
    /// the time between callbacks: the margin must cover the whole callback
    /// or every chunk is late (chopped neural voice).
    #[test]
    fn neural_margin_covers_whole_graph_quantum() {
        use crate::neural::worker::{NeuralState, Worker};
        use std::sync::atomic::Ordering;
        let wait = |what: &str, f: &dyn Fn() -> bool| {
            let t = std::time::Instant::now();
            while !f() {
                assert!(t.elapsed().as_secs() < 10, "timed out: {what}");
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        };
        let x = male_speech(3.0);
        for cb in [1024, 2048] {
            let (w, e) = Worker::spawn();
            let sh = w.shared();
            w.load_identity();
            wait("identity", &|| {
                sh.state() == NeuralState::Ready && !sh.loading.load(Ordering::Acquire)
            });
            let mut p = preset("Natural").unwrap();
            p.neural = true;
            let mut v = Voice::new(SR, &p);
            v.attach_neural(NeuralPath::worker(e, margin_for_quantum(128)));
            let mut y = vec![0.0; cb];
            for i in x.chunks_exact(cb) {
                v.process(i, &mut y);
                // the worker runs between callbacks, never inside one
                if let Some(k) = v.neural.as_ref().unwrap().sent_key() {
                    wait("worker", &|| sh.handled.load(Ordering::Acquire) > k);
                }
            }
            assert_eq!(sh.late.load(Ordering::Relaxed), 0, "late chunks at {cb}");
            assert_eq!(sh.margin_quantum.load(Ordering::Relaxed), cb as u32);
            assert!(v.meters.neural, "neural not heard at {cb}");
            let lat = v.neural.as_ref().unwrap().latency_samples();
            assert_eq!(v.meters.latency, lat);
            assert_eq!(lat as usize, 3 * 208 + margin_for_quantum(cb) + 64);
        }
    }

    #[test]
    fn missing_model_offline_error() {
        let dir = std::env::temp_dir().join(format!("sv-nomodel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut p = preset("Natural").unwrap();
        p.neural = true;
        let x = vec![0.0; 4800];
        let Err(e) = process_offline_in(SR, &p, &x, 128, &dir) else {
            panic!("a missing model must be an error");
        };
        assert!(e.contains("--fetch-model"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
