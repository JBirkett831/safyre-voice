//! Maps the input F0 to a pitch ratio: fixed semitone shift or a target
//! median F0, with optional expansion of the intonation range.

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PitchMode {
    /// Shift by a fixed number of semitones.
    Semitones,
    /// Move the running median F0 to a target in Hz.
    Target,
}

#[derive(Clone, Debug)]
pub struct Intonation {
    pub mode: PitchMode,
    pub semitones: f32,
    pub target_hz: f32,
    /// 0 = keep the speaker's intonation range, 0.3 = 30 % wider (in log F0).
    pub expand: f32,
    ref_log: f32,
    tau_s: f32,
    voiced_s: f32,
}

pub const SEED_F0: f32 = 120.0;
/// Starting reference for Masculine (a higher voice comes in).
pub const SEED_F0_HIGH: f32 = 200.0;

impl Intonation {
    pub fn new() -> Self {
        Intonation {
            mode: PitchMode::Target,
            semitones: 7.0,
            target_hz: 200.0,
            expand: 0.0,
            ref_log: SEED_F0.ln(),
            tau_s: 2.0,
            voiced_s: 0.0,
        }
    }

    /// Where the running reference starts; only until the speaker has been
    /// heard (then it follows them).
    pub fn set_seed(&mut self, hz: f32) {
        if self.voiced_s == 0.0 {
            self.ref_log = hz.max(1.0).ln();
        }
    }

    /// Feed one analysed period (voiced) to the running reference.
    pub fn observe(&mut self, f0: f32, period_s: f32) {
        if !(40.0..=800.0).contains(&f0) {
            return;
        }
        // cumulative mean until tau seconds of voicing, then an EMA: the
        // reference settles on the speaker within the first words
        self.voiced_s = (self.voiced_s + period_s).min(self.tau_s);
        let k = (period_s / (self.voiced_s + 0.05)).max(1.0 - (-period_s / self.tau_s).exp());
        self.ref_log += k * (f0.ln() - self.ref_log);
    }

    /// Seconds of voicing the reference has seen (saturates at 2 s).
    pub fn voiced_seconds(&self) -> f32 {
        self.voiced_s
    }

    /// Running reference F0 of the speaker (Hz).
    pub fn reference_hz(&self) -> f32 {
        self.ref_log.exp()
    }

    /// Pitch ratio (output / input) for an input F0.
    pub fn ratio(&self, f0: f32) -> f32 {
        let lf = f0.max(1.0).ln();
        let dev = (1.0 + self.expand) * (lf - self.ref_log);
        let centre = match self.mode {
            PitchMode::Semitones => self.ref_log + self.semitones / 12.0 * std::f32::consts::LN_2,
            PitchMode::Target => self.target_hz.max(1.0).ln(),
        };
        let out = (centre + dev).clamp(60f32.ln(), 600f32.ln());
        // down to 0.35: Masculine takes a 250 Hz voice to ~100 Hz
        (out - lf).exp().clamp(0.35, 3.0)
    }
}

impl Default for Intonation {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semitone_mode_without_expand_is_exact() {
        let mut i = Intonation::new();
        i.mode = PitchMode::Semitones;
        i.semitones = 12.0;
        for f in [90.0, 110.0, 150.0] {
            assert!((i.ratio(f) - 2.0).abs() < 1e-4);
        }
    }

    #[test]
    fn target_mode_converges_to_target_median() {
        let mut i = Intonation::new();
        i.mode = PitchMode::Target;
        i.target_hz = 200.0;
        for _ in 0..2000 {
            i.observe(105.0, 1.0 / 105.0);
        }
        assert!((i.reference_hz() - 105.0).abs() < 1.0);
        assert!((105.0 * i.ratio(105.0) - 200.0).abs() < 2.0);
    }

    #[test]
    fn reference_settles_within_half_a_second() {
        let mut i = Intonation::new();
        for _ in 0..50 {
            i.observe(90.0, 1.0 / 90.0); // ~0.55 s
        }
        assert!(
            (i.reference_hz() - 90.0).abs() < 3.0,
            "{}",
            i.reference_hz()
        );
    }

    #[test]
    fn expand_widens_excursions() {
        let mut i = Intonation::new();
        i.mode = PitchMode::Target;
        i.expand = 0.5;
        for _ in 0..2000 {
            i.observe(110.0, 1.0 / 110.0);
        }
        let hi = 132.0 * i.ratio(132.0); // +20 % above reference
        let expected = 200.0 * 1.2f32.powf(1.5);
        assert!((hi - expected).abs() < 3.0, "{hi} {expected}");
    }

    #[test]
    fn seed_only_before_the_speaker_is_heard() {
        let mut i = Intonation::new();
        i.set_seed(SEED_F0_HIGH);
        assert!((i.reference_hz() - SEED_F0_HIGH).abs() < 0.01);
        for _ in 0..100 {
            i.observe(210.0, 1.0 / 210.0);
        }
        let heard = i.reference_hz();
        i.set_seed(SEED_F0);
        assert_eq!(i.reference_hz(), heard, "a heard speaker isn't reseeded");
    }
}
