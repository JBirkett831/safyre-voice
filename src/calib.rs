//! "Tune to my voice": choose the pitch target and formant shift from a few
//! seconds of the speaker's own (dry) voice.
//!
//! * Pitch: a speaker above the average male F0 gets a higher target
//!   (square root of the ratio, at most 225 Hz); lower voices keep the
//!   200 Hz default (lowering it for them made them sound less female).
//! * Formants: the vocal-tract length is estimated from the median F2 and F3
//!   (LPC, all voiced frames) against the average male speaker of the CMU
//!   ARCTIC test set measured the same way (F2 1825 Hz, F3 2906 Hz). A
//!   longer tract (lower formants) gets a larger shift, damped (power 0.5),
//!   up to 1.22; never less than the presets' 1.15, because the LPC
//!   estimate over a few sentences is not reliable enough to lower it.

use crate::analysis;
use crate::params::Direction;

/// Average male formants of the evaluation corpus (same estimator).
const REF_F2: f32 = 1825.0;
const REF_F3: f32 = 2906.0;
/// Formant ratio the presets use for that average speaker.
const REF_ALPHA: f32 = 1.15;
const REF_F0: f32 = 118.0;
/// Masculine: the average female speaker of the CMU ARCTIC test set (slt,
/// clb), measured the same way (F0 185.6/184.9 Hz, F2 1905/2062 Hz, F3
/// 3163/3153 Hz), and the Masculine presets' pitch target and formant ratio.
const REF_F0_F: f32 = 185.0;
const REF_F2_F: f32 = 1984.0;
const REF_F3_F: f32 = 3158.0;
const REF_TARGET_M: f32 = 115.0;
const REF_ALPHA_M: f32 = 0.87;
/// Voiced speech needed for a usable estimate.
pub const MIN_VOICED_S: f32 = 1.5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    /// Median F0 of the recording (Hz).
    pub f0: f32,
    /// Median F2 / F3 (Hz).
    pub f2: f32,
    pub f3: f32,
    pub target_hz: f32,
    pub formant: f32,
}

/// Analyse `x` (the dry microphone signal). Err with a message for the
/// user when there is not enough voiced speech.
pub fn calibrate(sr: f32, x: &[f32]) -> Result<Calibration, String> {
    calibrate_for(Direction::Feminine, sr, x)
}

/// [`calibrate`] for a direction. Masculine: a higher voice gets a higher
/// target (square root of the ratio to the average woman's 185 Hz, 105–130
/// Hz); a shorter tract (higher F2/F3) moves the formants down further,
/// damped (power 0.5), 0.80–0.92: never up.
pub fn calibrate_for(d: Direction, sr: f32, x: &[f32]) -> Result<Calibration, String> {
    let f0 = analysis::f0_stats(sr, x);
    let voiced_s = f0.voiced_fraction * x.len() as f32 / sr;
    if voiced_s < MIN_VOICED_S || !f0.median.is_finite() {
        return Err("Not enough voice heard — speak a full sentence".into());
    }
    let fr = analysis::formant_frames(sr, x);
    let med = |i: usize| {
        let mut v: Vec<f32> = fr.iter().map(|f| f[i]).filter(|v| *v > 0.0).collect();
        analysis::percentile(&mut v, 0.5)
    };
    let (f2, f3) = (med(1), med(2));
    let measured = f2.is_finite() && f3.is_finite() && f2 > 0.0 && f3 > 0.0;
    let (target_hz, formant) = match d {
        Direction::Feminine => {
            let target = (200.0 * (f0.median / REF_F0).sqrt()).clamp(200.0, 225.0);
            let formant = if measured {
                let tract = ((REF_F2 / f2) * (REF_F3 / f3)).sqrt();
                (REF_ALPHA * tract.powf(0.5)).clamp(REF_ALPHA, 1.22)
            } else {
                REF_ALPHA
            };
            (target, formant)
        }
        Direction::Masculine => {
            let target = (REF_TARGET_M * (f0.median / REF_F0_F).sqrt()).clamp(105.0, 130.0);
            let formant = if measured {
                let tract = ((REF_F2_F / f2) * (REF_F3_F / f3)).sqrt();
                (REF_ALPHA_M * tract.powf(0.5)).clamp(0.80, 0.92)
            } else {
                REF_ALPHA_M
            };
            (target, formant)
        }
    };
    Ok(Calibration {
        f0: f0.median,
        f2,
        f3,
        target_hz,
        formant,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Direction;
    use crate::synth;

    const SR: f32 = 48000.0;

    fn speech(f0: f32, scale: f32) -> Vec<f32> {
        let mut x = vec![];
        for fm in [synth::MALE_A, synth::MALE_I, synth::MALE_AE, synth::MALE_U] {
            let f: Vec<f32> = fm.iter().map(|v| v * scale).collect();
            x.extend(synth::vowel(SR, f0, &f, 0.8, 1.0));
        }
        x
    }

    #[test]
    fn higher_voice_gets_higher_target_and_shorter_tract_less_shift() {
        let low = calibrate(SR, &speech(95.0, 0.95)).unwrap();
        let high = calibrate(SR, &speech(140.0, 1.1)).unwrap();
        assert!((low.f0 - 95.0).abs() < 3.0, "{low:?}");
        assert!(high.target_hz > low.target_hz, "{low:?} {high:?}");
        assert!(
            high.formant <= low.formant && low.formant > 1.15,
            "{low:?} {high:?}"
        );
        for c in [low, high] {
            assert!((200.0..=225.0).contains(&c.target_hz));
            assert!((1.15..=1.22).contains(&c.formant));
        }
    }

    #[test]
    fn masculine_targets_stay_in_range() {
        let low = calibrate_for(Direction::Masculine, SR, &speech(160.0, 1.1)).unwrap();
        let mid = calibrate_for(Direction::Masculine, SR, &speech(200.0, 1.17)).unwrap();
        let high = calibrate_for(Direction::Masculine, SR, &speech(260.0, 1.25)).unwrap();
        assert!(high.target_hz > low.target_hz, "{low:?} {high:?}");
        for c in [low, mid, high] {
            assert!((105.0..=130.0).contains(&c.target_hz), "{c:?}");
            assert!((0.80..=0.92).contains(&c.formant), "{c:?}");
        }
        // shorter tract (higher formants): moved down further
        assert!(high.formant <= low.formant, "{low:?} {high:?}");
    }

    #[test]
    fn masculine_never_raises_formants() {
        // even a low, long-tract voice
        let c = calibrate_for(Direction::Masculine, SR, &speech(120.0, 0.9)).unwrap();
        assert!(c.formant < 1.0, "{c:?}");
    }

    #[test]
    fn feminine_unchanged() {
        let x = speech(110.0, 1.0);
        assert_eq!(
            calibrate_for(Direction::Feminine, SR, &x),
            calibrate(SR, &x)
        );
    }

    #[test]
    fn silence_or_noise_is_rejected() {
        assert!(calibrate(SR, &vec![0.0; 48000 * 3]).is_err());
        assert!(calibrate(SR, &synth::white(SR, 3.0, 2)).is_err());
    }
}
