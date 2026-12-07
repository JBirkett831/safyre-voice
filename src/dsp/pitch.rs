//! YIN pitch tracking on a low-passed, 4x decimated copy of the input.

use super::filters::Biquad;

pub const DECIM: usize = 4;
pub const F0_MIN: f32 = 70.0;
pub const F0_MAX: f32 = 500.0;
const THRESHOLD: f32 = 0.15;
const VOICED_MAX_APERIODICITY: f32 = 0.25;

/// Result of one YIN run: period in samples of the analysed signal and the
/// cumulative-mean-normalised difference at that lag (0 = perfectly periodic).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YinResult {
    pub tau: f32,
    pub aperiodicity: f32,
}

/// Core YIN on `frame` (needs `frame.len() > tau_max`). `scratch` must hold
/// `tau_max + 1` values. `prefer` is a period near which a dip is preferred
/// when it is almost as good (octave-error guard).
pub fn yin(
    frame: &[f32],
    tau_min: usize,
    tau_max: usize,
    prefer: Option<f32>,
    scratch: &mut [f32],
) -> Option<YinResult> {
    if frame.len() <= tau_max + 8 || tau_min < 2 || scratch.len() <= tau_max {
        return None;
    }
    let w = frame.len() - tau_max;
    let d = &mut scratch[..=tau_max];
    d[0] = 1.0;
    let mut running = 0.0f32;
    for tau in 1..=tau_max {
        let a = &frame[..w];
        let b = &frame[tau..tau + w];
        let mut s = 0.0f32;
        for (x, y) in a.iter().zip(b) {
            let e = x - y;
            s += e * e;
        }
        running += s;
        d[tau] = if running > 0.0 {
            s * tau as f32 / running
        } else {
            1.0
        };
    }
    // first dip under the threshold, then walk down to its minimum
    let mut best = None;
    let mut tau = tau_min;
    while tau < tau_max {
        if d[tau] < THRESHOLD {
            while tau + 1 < tau_max && d[tau + 1] < d[tau] {
                tau += 1;
            }
            best = Some(tau);
            break;
        }
        tau += 1;
    }
    let mut best = match best {
        Some(t) => t,
        None => {
            let mut t = tau_min;
            for k in tau_min..tau_max {
                if d[k] < d[t] {
                    t = k;
                }
            }
            t
        }
    };
    if let Some(p) = prefer {
        let lo = ((p * 0.85) as usize).max(tau_min);
        let hi = ((p * 1.15) as usize + 1).min(tau_max - 1);
        let rel = (best as f32 - p).abs() / p;
        if rel > 0.2 && lo < hi {
            let mut t = lo;
            for k in lo..=hi {
                if d[k] < d[t] {
                    t = k;
                }
            }
            let local_min = t > lo && t < hi;
            if local_min && d[t] < d[best] + 0.08 {
                best = t;
            }
        }
    }
    // parabolic interpolation
    let t = best;
    let mut tau_f = t as f32;
    if t > 1 && t < tau_max {
        let (a, b, c) = (d[t - 1], d[t], d[t + 1]);
        let den = a - 2.0 * b + c;
        if den.abs() > 1e-9 {
            let delta = 0.5 * (a - c) / den;
            if delta.abs() < 1.0 {
                tau_f += delta;
            }
        }
    }
    Some(YinResult {
        tau: tau_f,
        aperiodicity: d[t].max(0.0),
    })
}

/// Streaming tracker. Feed every input sample; an estimate is produced every
/// `HOP` input samples for the most recent ~27 ms.
pub struct PitchTracker {
    sr: f32,
    lp: [Biquad; 2],
    phase: usize,
    ring: Vec<f32>,
    ring_pos: usize,
    filled: usize,
    since: usize,
    frame: Vec<f32>,
    scratch: Vec<f32>,
    tau_min: usize,
    tau_max: usize,
    raw: [Option<f32>; 3],
    /// Smoothed period in full-rate samples, None when unvoiced.
    pub period: Option<f32>,
    pub aperiodicity: f32,
    /// Below this frame RMS the input is treated as unvoiced.
    pub energy_floor: f32,
    /// Fast voicing onsets (the live shifter turns this on; offline
    /// analysis keeps the plain 3-frame median): a frame with a very clear
    /// period (aperiodicity < `FAST_APERIODICITY`) is accepted on its own,
    /// and while unvoiced a second YIN runs on only the newest
    /// `FAST_W` + longest-lag samples, so voicing is found ~8 ms earlier.
    pub fast_onset: bool,
    /// Lowest F0 the onset YIN looks for (Hz). The shifter sets it a few
    /// semitones below the speaker's learned F0: the onset window is the
    /// longest lag plus `FAST_W`, so a narrower lag range finds voicing
    /// sooner. `F0_MIN` = full range.
    pub onset_f0_min: f32,
}

const FAST_APERIODICITY: f32 = 0.1;
/// Integration window of the onset YIN (decimated samples, 5.3 ms).
const FAST_W: usize = 64;

pub const HOP: usize = 128;

impl PitchTracker {
    pub fn new(sr: f32) -> Self {
        let dsr = sr / DECIM as f32;
        let tau_min = (dsr / F0_MAX).floor() as usize;
        let tau_max = (dsr / F0_MIN).ceil() as usize;
        let frame_len = tau_max * 2;
        PitchTracker {
            sr,
            lp: [
                Biquad::lowpass(sr, 1000.0, 0.54),
                Biquad::lowpass(sr, 1000.0, 1.31),
            ],
            phase: 0,
            ring: vec![0.0; frame_len],
            ring_pos: 0,
            filled: 0,
            since: 0,
            frame: vec![0.0; frame_len],
            scratch: vec![0.0; tau_max + 1],
            tau_min,
            tau_max,
            raw: [None; 3],
            period: None,
            aperiodicity: 1.0,
            energy_floor: 1e-4,
            fast_onset: false,
            onset_f0_min: F0_MIN,
        }
    }

    /// Clear the signal history.
    pub fn reset(&mut self) {
        for f in self.lp.iter_mut() {
            f.reset();
        }
        self.ring.fill(0.0);
        self.filled = 0;
        self.raw = [None; 3];
        self.period = None;
        self.aperiodicity = 1.0;
    }

    /// Lookback of the analysis window in full-rate samples.
    pub fn window(&self) -> usize {
        self.ring.len() * DECIM
    }

    pub fn f0(&self) -> Option<f32> {
        self.period.map(|p| self.sr / p)
    }

    /// Push samples; returns true when a new estimate was made.
    pub fn push(&mut self, x: &[f32]) -> bool {
        let mut updated = false;
        for &s in x {
            let mut y = s;
            for f in self.lp.iter_mut() {
                y = f.process(y);
            }
            self.phase += 1;
            if self.phase == DECIM {
                self.phase = 0;
                self.ring[self.ring_pos] = y;
                self.ring_pos = (self.ring_pos + 1) % self.ring.len();
                self.filled = (self.filled + 1).min(self.ring.len());
            }
            self.since += 1;
            if self.since >= HOP {
                self.since = 0;
                self.estimate();
                updated = true;
            }
        }
        updated
    }

    fn estimate(&mut self) {
        let raw = if self.filled < self.ring.len() {
            None
        } else {
            let n = self.ring.len();
            for i in 0..n {
                self.frame[i] = self.ring[(self.ring_pos + i) % n];
            }
            let rms = (self.frame.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
            if rms < self.energy_floor {
                self.aperiodicity = 1.0;
                None
            } else {
                let prefer = self.period.map(|p| p / DECIM as f32);
                match yin(
                    &self.frame,
                    self.tau_min,
                    self.tau_max,
                    prefer,
                    &mut self.scratch,
                ) {
                    Some(r) => {
                        self.aperiodicity = r.aperiodicity;
                        if r.aperiodicity < VOICED_MAX_APERIODICITY {
                            Some(r.tau * DECIM as f32)
                        } else {
                            None
                        }
                    }
                    None => None,
                }
            }
        };
        let mut raw = raw;
        let mut fast = self.fast_onset && raw.is_some() && self.aperiodicity < FAST_APERIODICITY;
        if self.fast_onset
            && raw.is_none()
            && self.period.is_none()
            && self.filled >= self.ring.len()
        {
            let n = self.frame.len();
            let dsr = self.sr / DECIM as f32;
            let tau_max = ((dsr / self.onset_f0_min.max(F0_MIN)).ceil() as usize)
                .clamp(self.tau_min + 8, self.tau_max);
            let short = &self.frame[n - (tau_max + FAST_W).min(n)..];
            let rms = (short.iter().map(|v| v * v).sum::<f32>() / short.len() as f32).sqrt();
            if rms >= self.energy_floor
                && let Some(r) = yin(short, self.tau_min, tau_max, None, &mut self.scratch)
                && r.aperiodicity < FAST_APERIODICITY
                // a dip in the last 10 % of a narrowed range is often a
                // longer period beyond it read short (73 Hz with a 110 Hz
                // reference read 81 Hz): wait for the full search
                && (tau_max == self.tau_max || r.tau < 0.9 * tau_max as f32)
            {
                raw = Some(r.tau * DECIM as f32);
                fast = true;
            }
        }
        self.raw = [self.raw[1], self.raw[2], raw];
        // no allocation here: this runs on the audio thread
        let mut voiced = [0.0f32; 3];
        let mut nv = 0;
        for v in self.raw.iter().flatten() {
            voiced[nv] = *v;
            nv += 1;
        }
        self.period = match nv {
            3 => {
                voiced.sort_by(|a, b| a.total_cmp(b));
                Some(voiced[1])
            }
            2 => Some(self.raw[2].unwrap_or(self.raw[1].unwrap_or(voiced[1]))),
            1 if fast => self.raw[2],
            _ => None,
        };
    }
}

/// Offline helper: F0 track (Hz, None = unvoiced) every HOP samples.
pub fn track(sr: f32, x: &[f32]) -> Vec<Option<f32>> {
    let mut t = PitchTracker::new(sr);
    let mut out = Vec::with_capacity(x.len() / HOP + 1);
    for chunk in x.chunks(HOP) {
        if t.push(chunk) {
            out.push(t.f0());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    const SR: f32 = 48000.0;

    fn voiced_f0s(x: &[f32]) -> Vec<f32> {
        track(SR, x).into_iter().flatten().collect()
    }

    #[test]
    fn narrow_onset_range_finds_voicing_sooner_and_right() {
        // silence, then a 110 Hz vowel: samples until the first estimate
        let mut x = vec![0.0; 9600];
        x.extend(synth::vowel(SR, 110.0, &synth::MALE_A, 0.3, 0.0));
        let first = |f0_min: f32| {
            let mut t = PitchTracker::new(SR);
            t.fast_onset = true;
            t.onset_f0_min = f0_min;
            for (i, c) in x.chunks(HOP).enumerate() {
                t.push(c);
                if let Some(f) = t.f0() {
                    return (i * HOP, f);
                }
            }
            panic!("never voiced");
        };
        let (full, f_full) = first(F0_MIN);
        // speaker reference 110 Hz, 6 semitones below
        let (narrow, f_narrow) = first(110.0 * 0.707);
        assert!(narrow < full, "{narrow} vs {full}");
        assert!((f_full - 110.0).abs() < 2.0 && (f_narrow - 110.0).abs() < 2.0);
    }

    #[test]
    fn narrow_onset_range_does_not_read_a_lower_voice_high() {
        // 73 Hz voice, onset range narrowed for a 110 Hz speaker: the
        // first estimate must not come from the edge of the narrowed range
        let mut x = vec![0.0; 9600];
        x.extend(synth::vowel(SR, 73.0, &synth::MALE_A, 0.3, 0.0));
        let mut t = PitchTracker::new(SR);
        t.fast_onset = true;
        t.onset_f0_min = 110.0 * 0.707;
        let first = x
            .chunks(HOP)
            .find_map(|c| {
                t.push(c);
                t.f0()
            })
            .expect("never voiced");
        assert!((first - 73.0).abs() < 2.0, "first estimate {first} Hz");
    }

    #[test]
    fn sines_are_tracked_within_half_a_percent() {
        for f in [80.0, 110.0, 150.0, 220.0, 330.0, 440.0] {
            let x = synth::sine(SR, f, 0.6);
            let f0s = voiced_f0s(&x);
            assert!(f0s.len() > 150, "{f}: only {} voiced", f0s.len());
            let bad = f0s.iter().filter(|&&g| (g - f).abs() / f > 0.005).count();
            assert!(bad * 50 <= f0s.len(), "{f}: {bad} bad of {}", f0s.len());
        }
    }

    #[test]
    fn glottal_vowels_have_no_octave_errors() {
        for formants in [synth::MALE_A, synth::MALE_I, synth::MALE_U, synth::MALE_AE] {
            for f0 in [95.0, 110.0, 130.0] {
                let x = synth::vowel(SR, f0, &formants, 1.0, 0.0);
                let f0s = voiced_f0s(&x);
                assert!(f0s.len() > 300, "{f0} {formants:?}: {}", f0s.len());
                let bad = f0s.iter().filter(|&&g| (g - f0).abs() / f0 > 0.02).count();
                assert!(bad * 100 <= f0s.len(), "{f0} {formants:?}: {bad} bad");
            }
        }
    }

    #[test]
    fn vibrato_is_followed() {
        let x = synth::vowel(SR, 120.0, &synth::MALE_A, 1.0, 1.0);
        let f0s = voiced_f0s(&x);
        let lo = f0s.iter().cloned().fold(f32::MAX, f32::min);
        let hi = f0s.iter().cloned().fold(0.0, f32::max);
        assert!(
            lo < 116.0 && hi > 124.0 && lo > 110.0 && hi < 130.0,
            "{lo} {hi}"
        );
    }

    #[test]
    fn noise_and_silence_are_unvoiced() {
        let n = synth::white(SR, 0.5, 3);
        let voiced = track(SR, &n).iter().filter(|v| v.is_some()).count();
        assert!(voiced <= 2, "noise voiced {voiced}");
        let s = vec![0.0; 24000];
        assert!(track(SR, &s).iter().all(|v| v.is_none()));
    }
}
