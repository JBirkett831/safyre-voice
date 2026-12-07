//! Pitch-synchronous overlap-add pitch shifter (TD-PSOLA) with an
//! independent formant warp done by resampling each grain.
//!
//! Analysis marks sit on equivalent points of consecutive glottal cycles
//! (seeded on an energy peak, then refined by cross-correlation with the
//! previous cycle). Synthesis marks are spaced `T/β`; each one takes the
//! newest analysis grain that is already complete (lowest latency, duration
//! preserved by construction). The grain is read `α` times faster than it is
//! written, which scales the spectral envelope (formants) by `α`.

use super::filters::Biquad;
use super::intonation::Intonation;
use super::pitch::PitchTracker;
use std::collections::VecDeque;

const RING: usize = 1 << 15;
const MASK: usize = RING - 1;
/// Output half-width of unvoiced grains (5.3 ms at 48 kHz).
const UNVOICED_HALF: f32 = 256.0;
/// Cycle-to-cycle correlation needed to keep marking without YIN voicing.
const COAST_NCC: f32 = 0.8;
/// At most this many cycles are marked without YIN voicing.
const COAST_MAX: u32 = 20;
/// Largest block handled in one go (larger blocks are split).
pub const MAX_BLOCK: usize = 512;

#[derive(Clone, Copy, Debug)]
struct Mark {
    pos: i64,
    period: f32,
}

#[derive(Clone, Copy, Debug)]
struct Grain {
    /// analysis centre (input sample position)
    centre: f64,
    /// analysis half-width
    h_a: f32,
    /// output half-width
    h_o: f32,
    gain: f32,
    /// distance to the next synthesis mark
    hop: f32,
    voiced: bool,
    f0_in: f32,
    f0_out: f32,
}

pub struct Shifter {
    sr: f32,
    inp: Vec<f32>,
    energy: Vec<f32>,
    energy_lp: Biquad,
    out: Vec<f32>,
    n_in: i64,
    n_out: i64,
    next_syn: f64,
    pub tracker: PitchTracker,
    marks: VecDeque<Mark>,
    last_mark: Option<i64>,
    last_unvoiced_centre: Option<f64>,
    last_period: f32,
    last_ncc: f32,
    coast: u32,
    /// Formant ratio (1.0 = unchanged, 1.15 = formants 15 % higher).
    pub alpha: f32,
    /// Analysis grain half-width in periods (1.0 = classic 2-period grain).
    pub grain_periods: f32,
    pub intonation: Intonation,
    /// F0 of the last voiced analysis grain and of its output (Hz).
    pub last_f0_in: f32,
    pub last_f0_out: f32,
    pub voiced: bool,
    /// Smoothed algorithmic latency (output position − analysis centre).
    pub latency_samples: f32,
    kernel: Vec<f32>,
}

#[inline]
fn idx(i: i64) -> usize {
    (i as usize) & MASK
}

impl Shifter {
    pub fn new(sr: f32) -> Self {
        Shifter {
            sr,
            inp: vec![0.0; RING],
            energy: vec![0.0; RING],
            energy_lp: Biquad::lowpass(sr, 400.0, 0.707),
            out: vec![0.0; RING],
            n_in: 0,
            n_out: 0,
            next_syn: 0.0,
            tracker: PitchTracker::new(sr),
            marks: VecDeque::with_capacity(256),
            last_mark: None,
            last_unvoiced_centre: None,
            last_period: 0.0,
            last_ncc: 0.0,
            coast: 0,
            alpha: 1.0,
            grain_periods: 1.0,
            intonation: Intonation::new(),
            last_f0_in: 0.0,
            last_f0_out: 0.0,
            voiced: false,
            latency_samples: 0.0,
            kernel: sinc_table(),
        }
    }

    /// Clear all signal state (keeps settings and the speaker reference).
    pub fn reset(&mut self) {
        self.inp.fill(0.0);
        self.energy.fill(0.0);
        self.out.fill(0.0);
        self.energy_lp.reset();
        self.tracker.reset();
        self.marks.clear();
        self.last_mark = None;
        self.last_unvoiced_centre = None;
        self.coast = 0;
        self.voiced = false;
        self.latency_samples = 0.0;
    }

    /// Process a block. `output` gets as many samples as `input` has.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        for (i, o) in input.chunks(MAX_BLOCK).zip(output.chunks_mut(MAX_BLOCK)) {
            self.process_block(i, o);
        }
    }

    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        for &x in input {
            let i = idx(self.n_in);
            self.inp[i] = x;
            self.energy[i] = self.energy_lp.process(x * x);
            self.n_in += 1;
        }
        self.tracker.push(input);
        self.update_marks();
        let block_end = self.n_in as f64;
        if self.next_syn + (UNVOICED_HALF as f64) < self.n_out as f64 {
            self.next_syn = self.n_out as f64;
        }
        loop {
            let g = self.plan_grain();
            if self.next_syn - g.h_o as f64 >= block_end {
                break;
            }
            // a grain must never start in already emitted output (that
            // would cut its window): delay it instead
            let earliest = self.n_out as f64 + g.h_o as f64;
            if self.next_syn < earliest {
                self.next_syn = earliest;
            }
            self.add_grain(self.next_syn, &g);
            self.next_syn += g.hop as f64;
        }
        for o in output.iter_mut() {
            let i = idx(self.n_out);
            *o = self.out[i];
            self.out[i] = 0.0;
            self.n_out += 1;
        }
    }

    fn update_marks(&mut self) {
        // When YIN drops voicing (level steps, brief irregular cycles) keep
        // following the waveform for a while as long as consecutive cycles
        // still correlate well; otherwise stop.
        let (t, coasting) = match self.tracker.period {
            Some(t) => (t, false),
            None if self.last_mark.is_some()
                && self.last_ncc > COAST_NCC
                && self.coast < COAST_MAX =>
            {
                (self.last_period, true)
            }
            None => {
                self.last_mark = None;
                self.voiced = false;
                return;
            }
        };
        if !coasting {
            self.coast = 0;
        }
        self.voiced = true;
        let ti = t.round() as i64;
        let fresh = self.last_mark.is_some_and(|m| m >= self.n_in - 4 * ti);
        if !fresh {
            // seed on the energy peak of one period that is old enough to
            // be refined against
            let hi = self.n_in - (1.7 * t) as i64;
            let lo = hi - ti;
            if lo < 0 {
                return;
            }
            let mut best = hi;
            for p in lo..=hi {
                if self.energy[idx(p)] > self.energy[idx(best)] {
                    best = p;
                }
            }
            self.push_mark(best, t);
            self.last_period = t;
            self.last_ncc = 0.0;
        }
        while let Some(lm) = self.last_mark {
            let search = ((0.15 * t) as i64).max(2);
            let half = ti / 2;
            let cand = lm + ti;
            if cand + search + half + 1 > self.n_in {
                break;
            }
            let mut best_d = 0;
            let mut best_c = f32::MIN;
            for d in -search..=search {
                let c = self.ncc(lm, cand + d, half);
                if c > best_c {
                    best_c = c;
                    best_d = d;
                }
            }
            if coasting {
                if best_c < COAST_NCC || self.coast >= COAST_MAX {
                    self.last_mark = None;
                    self.voiced = false;
                    break;
                }
                self.coast += 1;
            }
            let pos = cand + best_d;
            self.last_ncc = best_c;
            self.last_period = (pos - lm) as f32;
            self.push_mark(pos, (pos - lm) as f32);
        }
        while self
            .marks
            .front()
            .is_some_and(|m| m.pos < self.n_in - (RING as i64) / 4)
        {
            self.marks.pop_front();
        }
    }

    fn push_mark(&mut self, pos: i64, period: f32) {
        self.marks.push_back(Mark { pos, period });
        self.last_mark = Some(pos);
        let f0 = self.sr / period;
        self.intonation.observe(f0, period / self.sr);
    }

    /// Normalised cross-correlation of the segments centred on a and b.
    fn ncc(&self, a: i64, b: i64, half: i64) -> f32 {
        let (mut ab, mut aa, mut bb) = (0.0f32, 0.0f32, 0.0f32);
        for k in -half..half {
            let x = self.inp[idx(a + k)];
            let y = self.inp[idx(b + k)];
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt().max(1e-12)
    }

    fn voiced_dims(&self, period: f32, beta: f32) -> (f32, f32, f32) {
        let alpha = self.alpha;
        let hop = period / beta;
        let mut h_a = period * self.grain_periods;
        let mut h_o = h_a / alpha;
        if h_o < hop {
            h_o = hop;
            h_a = h_o * alpha;
        }
        (h_a, h_o, hop)
    }

    fn plan_grain(&self) -> Grain {
        let avail = self.n_in - 3;
        // newest analysis mark whose grain is complete
        for m in self.marks.iter().rev() {
            let f0 = self.sr / m.period;
            let beta = self.intonation.ratio(f0);
            let (h_a, h_o, hop) = self.voiced_dims(m.period, beta);
            if m.pos as f32 + h_a > avail as f32 {
                continue;
            }
            // stale marks (voicing stopped) are not reused
            if (m.pos as f32) < avail as f32 - h_a - 2.5 * m.period {
                break;
            }
            return Grain {
                centre: m.pos as f64,
                h_a,
                h_o,
                gain: (self.alpha / beta).sqrt(),
                hop,
                voiced: true,
                f0_in: f0,
                f0_out: f0 * beta,
            };
        }
        let h_o = UNVOICED_HALF;
        let h_a = h_o * self.alpha;
        let newest = (avail as f32 - h_a) as f64;
        let centre = match self.last_unvoiced_centre {
            Some(c) => newest.min(c + 1.25 * h_o as f64),
            None => newest,
        };
        Grain {
            centre,
            h_a,
            h_o,
            // Hann at 50 % overlap loses ~1.25 dB of noise power
            gain: 1.1,
            hop: h_o,
            voiced: false,
            f0_in: 0.0,
            f0_out: 0.0,
        }
    }

    fn add_grain(&mut self, t_s: f64, g: &Grain) {
        let ratio = (g.h_a / g.h_o) as f64;
        let j0 = ((t_s - g.h_o as f64).ceil() as i64).max(self.n_out);
        let j1 = (t_s + g.h_o as f64).floor() as i64;
        let inv = std::f64::consts::PI / g.h_o as f64;
        for j in j0..=j1 {
            let d = j as f64 - t_s;
            let w = 0.5 + 0.5 * (d * inv).cos();
            let x = g.centre + d * ratio;
            let s = self.interp(x);
            self.out[idx(j)] += g.gain * w as f32 * s;
        }
        let lat = (t_s - g.centre) as f32;
        self.latency_samples += 0.05 * (lat - self.latency_samples);
        if g.voiced {
            self.last_f0_in = g.f0_in;
            self.last_f0_out = g.f0_out;
            self.last_unvoiced_centre = None;
        } else {
            self.last_unvoiced_centre = Some(g.centre);
        }
    }

    /// Band-limited interpolation of the input at fractional position `x`.
    #[inline]
    fn interp(&self, x: f64) -> f32 {
        let i = x.floor();
        let frac = x - i;
        let i = i as i64;
        let phase = ((frac * PHASES as f64) as usize).min(PHASES - 1);
        let k = &self.kernel[phase * TAPS..(phase + 1) * TAPS];
        let base = i - (TAPS as i64 / 2 - 1);
        let mut acc = 0.0f32;
        for (t, kv) in k.iter().enumerate() {
            acc += kv * self.inp[idx(base + t as i64)];
        }
        acc
    }
}

const TAPS: usize = 16;
const PHASES: usize = 1024;

/// Blackman-windowed sinc table, cutoff 0.9 x Nyquist, rows normalised to
/// unity DC gain. Row `p` interpolates at fraction `p / PHASES`.
fn sinc_table() -> Vec<f32> {
    let mut t = vec![0.0f32; TAPS * PHASES];
    let cutoff = 0.9f64;
    let half = TAPS as f64 / 2.0;
    for p in 0..PHASES {
        let frac = p as f64 / PHASES as f64;
        let row = &mut t[p * TAPS..(p + 1) * TAPS];
        let mut sum = 0.0;
        for (k, v) in row.iter_mut().enumerate() {
            // tap k sits at offset (k - (half-1)) from floor(x)
            let d = (k as f64 - (half - 1.0)) - frac;
            let s = if d.abs() < 1e-9 {
                1.0
            } else {
                let a = std::f64::consts::PI * d * cutoff;
                a.sin() / a
            };
            let u = (d + half) / (2.0 * half);
            let w = if (0.0..=1.0).contains(&u) {
                0.42 - 0.5 * (2.0 * std::f64::consts::PI * u).cos()
                    + 0.08 * (4.0 * std::f64::consts::PI * u).cos()
            } else {
                0.0
            };
            *v = (s * w) as f32;
            sum += s * w;
        }
        for v in row.iter_mut() {
            *v /= sum as f32;
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis;
    use crate::dsp::intonation::PitchMode;
    use crate::synth;

    const SR: f32 = 48000.0;

    fn shifter(semitones: f32, alpha: f32) -> Shifter {
        let mut s = Shifter::new(SR);
        s.intonation.mode = PitchMode::Semitones;
        s.intonation.semitones = semitones;
        s.alpha = alpha;
        s
    }

    fn run(s: &mut Shifter, x: &[f32], block: usize) -> Vec<f32> {
        let mut y = vec![0.0; x.len()];
        for (i, o) in x.chunks(block).zip(y.chunks_mut(block)) {
            s.process(i, o);
        }
        y
    }

    #[test]
    fn output_f0_follows_the_ratio() {
        for (f0, st) in [
            (110.0, 7.0),
            (95.0, 9.0),
            (130.0, 5.0),
            (110.0, 12.0),
            (120.0, 0.0),
        ] {
            let x = synth::vowel(SR, f0, &synth::MALE_A, 1.2, 0.0);
            let y = run(&mut shifter(st, 1.15), &x, 128);
            let want = f0 * 2f32.powf(st / 12.0);
            let got = analysis::f0_stats(SR, &y[9600..]).median;
            assert!(
                (got / want - 1.0).abs() < 0.015,
                "{f0}+{st}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn formants_move_by_alpha_independently_of_pitch() {
        // same pitch, formants x1.15
        let x = synth::vowel(SR, 110.0, &synth::MALE_AE, 1.2, 0.0);
        let y = run(&mut shifter(0.0, 1.15), &x, 128);
        let a = analysis::formants(SR, &x).unwrap();
        let b = analysis::formants(SR, &y).unwrap();
        assert!((b.f1 / a.f1 - 1.15).abs() < 0.05, "F1 {a:?} {b:?}");
        assert!((b.f2 / a.f2 - 1.15).abs() < 0.04, "F2 {a:?} {b:?}");
        // pitch up 7 st, formants unchanged: compare with a vowel synthesised
        // at the output F0 (same LPC harmonic bias)
        let y = run(&mut shifter(7.0, 1.0), &x, 128);
        let reference = synth::vowel(SR, 110.0 * 1.4983, &synth::MALE_AE, 1.2, 0.0);
        let r = analysis::formants(SR, &reference).unwrap();
        let b = analysis::formants(SR, &y).unwrap();
        assert!((b.f1 / r.f1 - 1.0).abs() < 0.06, "F1 {r:?} {b:?}");
        assert!((b.f2 / r.f2 - 1.0).abs() < 0.05, "F2 {r:?} {b:?}");
    }

    #[test]
    fn timing_is_preserved_and_latency_is_small() {
        let v = synth::vowel(SR, 110.0, &synth::MALE_A, 0.3, 0.0);
        let mut x = vec![0.0; 4800];
        x.extend(&v);
        x.extend(vec![0.0; 48000]);
        let second = x.len();
        x.extend(&v);
        x.extend(vec![0.0; 9600]);
        let y = run(&mut shifter(7.0, 1.15), &x, 128);
        assert_eq!(x.len(), y.len());
        let d1 = analysis::onset_delay(&x[..second], &y[..second], 0.05).unwrap();
        let d2 = analysis::onset_delay(&x[second..], &y[second..], 0.05).unwrap();
        assert!((d1 - d2).abs() < 96, "drift {d1} vs {d2}");
        assert!(d1 < (0.03 * SR) as i64, "latency {d1}");
    }

    #[test]
    fn no_clicks_or_dc_and_loudness_kept() {
        let x = synth::vowel(SR, 115.0, &synth::MALE_AE, 2.0, 1.5);
        for (st, a) in [(7.0, 1.15), (5.0, 1.1), (10.0, 1.2), (4.0, 1.25)] {
            let y = run(&mut shifter(st, a), &x, 128);
            let clicks = analysis::click_count(SR, &y, 14000.0);
            let hf = analysis::hf_ratio_db(SR, &y, 14000.0);
            assert!(
                clicks == 0 && hf < -50.0,
                "{st}/{a}: clicks {clicks} hf {hf}"
            );
            assert!(analysis::dc(&y).abs() < 1e-3);
            let dl = analysis::active_level_db(SR, &y) - analysis::active_level_db(SR, &x);
            assert!(dl.abs() < 2.0, "{st}/{a}: level change {dl} dB");
        }
    }

    #[test]
    fn noise_passes_at_the_same_level() {
        let x = synth::white(SR, 1.0, 5);
        let y = run(&mut shifter(7.0, 1.15), &x, 256);
        let dl = analysis::active_level_db(SR, &y[4800..]) - analysis::active_level_db(SR, &x);
        assert!(dl.abs() < 2.0, "{dl}");
    }

    #[test]
    fn finite_and_bounded_on_nasty_input() {
        let mut s = shifter(12.0, 1.3);
        let mut nz = crate::dsp::noise::Noise::new(9);
        let mut x: Vec<f32> = (0..48000).map(|_| nz.sample()).collect();
        for i in (0..x.len()).step_by(997) {
            x[i] = 1.0;
        }
        x.extend(vec![0.0; 4800]);
        x.extend(synth::sine(SR, 70.0, 0.5));
        x.extend(synth::sine(SR, 499.0, 0.5));
        for block in [1, 7, 128, 4096] {
            let y = run(&mut s, &x, block);
            assert!(y.iter().all(|v| v.is_finite() && v.abs() < 4.0));
        }
    }
}
