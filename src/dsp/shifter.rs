//! Pitch-synchronous overlap-add pitch shifter (TD-PSOLA) with an
//! independent formant warp done by resampling each grain.
//!
//! Analysis marks sit on equivalent points of consecutive glottal cycles
//! (seeded on an energy peak, then refined by cross-correlation with the
//! previous cycle). Synthesis marks are spaced `T/β`; each one takes the
//! newest analysis grain that is already complete (lowest latency, duration
//! preserved by construction). The grain is read `α` times faster than it is
//! written, which scales the spectral envelope (formants) by `α`.

use super::fft::Fft;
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
/// FFT size of the per-grain envelope warp (grains up to ~40 ms).
const WN: usize = 2048;
/// The extra low-frequency formant lift is full below this frequency
/// (input Hz) and gone above `WARP_HI`, log-interpolated between.
const WARP_LO: f32 = 600.0;
const WARP_HI: f32 = 3000.0;
/// One-pole smoothing of the output period, per voiced grain (0 = none).
/// 0.8 brings the converted jitter to the real female level (CMU ARCTIC:
/// 1.95 → 1.37 % vs 1.42 %) and follows intonation within a few cycles.
const PERIOD_SMOOTH: f32 = 0.8;
/// Weight of the newest grain in the smoothed grain level (shimmer).
const LEVEL_SMOOTH: f32 = 0.5;
/// Lowering: a voiced grain's half-width is at most this many input periods.
const DOWN_MAX_HALF: f32 = 1.3;
/// Voicing (s) after which the onset YIN range follows the speaker.
const ONSET_LEARN_S: f32 = 0.5;
/// Lowest F0 the onset YIN looks for, relative to the speaker's reference:
/// 6 semitones below. CMU ARCTIC: median onset 24.0 -> 21.3 ms, F0<140
/// 5.5 -> 4.7 % (4 semitones: same delay, HNR -0.2 dB; 8: no gain).
const ONSET_RANGE: f32 = 0.707;
/// Largest envelope correction per bin (natural log of amplitude, ±12 dB).
const WARP_MAX_LN: f32 = 1.4;
/// Same when the warp does the whole formant shift (±20 dB: ±12 dB left
/// F1 15 % low and F2/F3 5 % high on CMU ARCTIC).
const SPECTRAL_MAX_LN: f32 = 2.3;
/// Spectral mode: weight of the previous grain's log gain per bin. The
/// per-grain envelope estimate is noisy; with the whole shift in it that
/// noise shows up as cycle-to-cycle variation (jitter 1.62 % unsmoothed,
/// 1.55 % at 0.5, 1.56 % at 0.7).
const SPECTRAL_GAIN_SMOOTH: f32 = 0.5;

/// Frequency-dependent formant warp of one grain: its cepstrally smoothed
/// spectral envelope E is replaced by E(w⁻¹(α·f)), so that after the grain
/// is resampled by α the output envelope is E(w⁻¹(F)) with
/// w(f) = r(f)·f, r = α·boost at low frequencies and α at high ones.
struct Warp {
    fft: Fft,
    re: Vec<f32>,
    im: Vec<f32>,
    cre: Vec<f32>,
    cim: Vec<f32>,
    /// Source (fractional) bin for every output bin 0..=WN/2.
    src_bin: Vec<f32>,
    /// (alpha, boost, resample) the table was built for.
    key: (f32, f32, bool),
    /// Log gain per bin of the previous grain (spectral mode smoothing).
    prev_gain: Vec<f32>,
}

impl Warp {
    fn new() -> Self {
        Warp {
            fft: Fft::new(WN),
            re: vec![0.0; WN],
            im: vec![0.0; WN],
            cre: vec![0.0; WN],
            cim: vec![0.0; WN],
            src_bin: vec![0.0; WN / 2 + 1],
            key: (0.0, 0.0, false),
            prev_gain: vec![0.0; WN / 2 + 1],
        }
    }

    /// `resample`: the grain is resampled by α afterwards, so the table
    /// maps output frequency α·f; otherwise the warp does the whole shift.
    fn build(&mut self, sr: f32, alpha: f32, boost: f32, resample: bool) {
        if self.key == (alpha, boost, resample) {
            return;
        }
        self.key = (alpha, boost, resample);
        let scale = if resample { alpha } else { 1.0 };
        let r_lo = alpha * boost;
        let r_hi = alpha;
        // r(f) = r_lo (f/LO)^-c between LO and HI  =>  w(f) = K f^(1-c)
        let c = (r_lo / r_hi).ln() / (WARP_HI / WARP_LO).ln();
        let k = r_lo * WARP_LO.powf(c);
        let (w_lo, w_hi) = (r_lo * WARP_LO, r_hi * WARP_HI);
        for (b, src) in self.src_bin.iter_mut().enumerate() {
            let target = scale * b as f32 * sr / WN as f32;
            let f = if target <= w_lo {
                target / r_lo
            } else if target >= w_hi {
                target / r_hi
            } else {
                (target / k).powf(1.0 / (1.0 - c))
            };
            *src = f * WN as f32 / sr;
        }
    }

    /// Window the input around `centre` (half-width `h_a`), warp its
    /// envelope, and leave the result centred at WN/2 in `re`.
    fn grain(
        &mut self,
        inp: &[f32],
        centres: (i64, i64, f32),
        h_a: f32,
        period: f32,
        continuing: bool,
    ) {
        let (c1, c2, mix) = centres;
        let hn = h_a.floor() as i64;
        self.re.fill(0.0);
        self.im.fill(0.0);
        let inv = std::f32::consts::PI / h_a;
        let (mut sw, mut swx) = (0.0f32, 0.0f32);
        for i in -hn..=hn {
            let w = 0.5 + 0.5 * (i as f32 * inv).cos();
            let a = inp[idx(c1 + i)];
            let b = inp[idx(c2 + i)];
            let v = a + mix * (b - a);
            self.re[(WN as i64 / 2 + i) as usize] = w * v;
            sw += w;
            swx += w * v;
        }
        // zero-mean grain (see `Shifter::grain_dc`)
        let m = swx / sw.max(1e-9);
        for i in -hn..=hn {
            let w = 0.5 + 0.5 * (i as f32 * inv).cos();
            self.re[(WN as i64 / 2 + i) as usize] -= w * m;
        }
        self.fft.run(&mut self.re, &mut self.im, false);
        // real cepstrum of the log magnitude, liftered below ~0.6 period
        for k in 0..WN {
            let p = self.re[k] * self.re[k] + self.im[k] * self.im[k];
            self.cre[k] = 0.5 * (p + 1e-12).ln();
            self.cim[k] = 0.0;
        }
        self.fft.run(&mut self.cre, &mut self.cim, true);
        let nc = (0.6 * period).clamp(24.0, (WN / 4) as f32) as usize;
        let taper = nc / 4;
        for q in 0..WN {
            let d = q.min(WN - q);
            let w = if d + taper < nc {
                1.0
            } else if d < nc {
                0.5 + 0.5 * (std::f32::consts::PI * (d + taper - nc) as f32 / taper as f32).cos()
            } else {
                0.0
            };
            self.cre[q] *= w / WN as f32;
            self.cim[q] = 0.0;
        }
        self.fft.run(&mut self.cre, &mut self.cim, false);
        // cre now holds the smooth log envelope per bin
        for b in 0..=WN / 2 {
            let s = self.src_bin[b];
            let i = s.floor() as usize;
            let src = if i < WN / 2 {
                let fr = s - i as f32;
                self.cre[i] * (1.0 - fr) + self.cre[i + 1] * fr
            } else {
                self.cre[WN / 2]
            };
            let (max_ln, smooth) = if self.key.2 {
                (WARP_MAX_LN, 0.0)
            } else {
                (SPECTRAL_MAX_LN, SPECTRAL_GAIN_SMOOTH)
            };
            let mut lg = (src - self.cre[b]).clamp(-max_ln, max_ln);
            if continuing && smooth > 0.0 {
                lg = self.prev_gain[b] + (1.0 - smooth) * (lg - self.prev_gain[b]);
            }
            self.prev_gain[b] = lg;
            let g = lg.exp();
            self.re[b] *= g;
            self.im[b] *= g;
            if b > 0 && b < WN / 2 {
                self.re[WN - b] *= g;
                self.im[WN - b] *= g;
            }
        }
        self.fft.run(&mut self.re, &mut self.im, true);
        let scale = 1.0 / WN as f32;
        for v in self.re.iter_mut() {
            *v *= scale;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    pos: i64,
    period: f32,
}

#[derive(Clone, Copy, Debug)]
struct Grain {
    /// analysis centre (input sample position)
    centre: f64,
    /// second analysis centre mixed in with weight `mix` (voiced only)
    centre2: f64,
    mix: f32,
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
    /// analysis period (samples), 0 for unvoiced grains
    period: f32,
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
    /// Analysis centre of the last voiced grain emitted.
    last_voiced_centre: f64,
    last_period: f32,
    last_ncc: f32,
    coast: u32,
    /// Formant ratio (1.0 = unchanged, 1.15 = formants 15 % higher).
    pub alpha: f32,
    /// Formant shift by the per-grain envelope warp alone (grains keep
    /// their length and fine structure) instead of resampling the grain.
    pub spectral: bool,
    /// Extra formant ratio below ~600 Hz (F1 region) on top of `alpha`,
    /// fading out towards 3 kHz. 1.0 = uniform warp (no FFT work).
    pub low_boost: f32,
    warp: Warp,
    /// Analysis grain half-width in periods (1.0 = classic 2-period grain).
    pub grain_periods: f32,
    /// 0 = newest complete grain; > 0 = constant-delay crossfaded grains
    /// (see `pick_marks`), extra delay in periods.
    pub grain_mix: f32,
    pub intonation: Intonation,
    /// F0 of the last voiced analysis grain and of its output (Hz).
    pub last_f0_in: f32,
    pub last_f0_out: f32,
    pub voiced: bool,
    /// Smoothed algorithmic latency (output position − analysis centre).
    pub latency_samples: f32,
    kernel: Vec<f32>,
    /// Smoothed output period (voiced hop), 0 when not voiced.
    out_period: f32,
    /// Smoothed RMS of the voiced analysis grains, 0 when not voiced.
    level: f32,
    /// Furthest input read by a grain relative to the newest sample.
    #[cfg(test)]
    max_reach: f64,
    /// Voiced grains that replayed an analysis cycle after voicing ended.
    #[cfg(test)]
    frozen: u32,
}

#[inline]
fn idx(i: i64) -> usize {
    (i as usize) & MASK
}

impl Shifter {
    pub fn new(sr: f32) -> Self {
        let mut tracker = PitchTracker::new(sr);
        tracker.fast_onset = true;
        Shifter {
            sr,
            inp: vec![0.0; RING],
            energy: vec![0.0; RING],
            energy_lp: Biquad::lowpass(sr, 400.0, 0.707),
            out: vec![0.0; RING],
            n_in: 0,
            n_out: 0,
            next_syn: 0.0,
            tracker,
            marks: VecDeque::with_capacity(256),
            last_mark: None,
            last_unvoiced_centre: None,
            last_voiced_centre: f64::MIN,
            last_period: 0.0,
            last_ncc: 0.0,
            coast: 0,
            alpha: 1.0,
            low_boost: 1.0,
            spectral: false,
            warp: Warp::new(),
            grain_periods: 0.75,
            grain_mix: 0.5,
            intonation: Intonation::new(),
            last_f0_in: 0.0,
            last_f0_out: 0.0,
            voiced: false,
            latency_samples: 0.0,
            kernel: sinc_table(),
            out_period: 0.0,
            level: 0.0,
            #[cfg(test)]
            max_reach: f64::MIN,
            #[cfg(test)]
            frozen: 0,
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
        self.last_voiced_centre = f64::MIN;
        self.coast = 0;
        self.voiced = false;
        self.latency_samples = 0.0;
        self.out_period = 0.0;
        self.level = 0.0;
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
        // onset YIN: only look a few semitones below the speaker's F0
        // once it is known (shorter window, voicing found sooner)
        self.tracker.onset_f0_min = if self.intonation.voiced_seconds() >= ONSET_LEARN_S {
            self.intonation.reference_hz() * ONSET_RANGE
        } else {
            0.0
        };
        self.tracker.push(input);
        self.update_marks();

        let block_end = self.n_in as f64;
        if self.next_syn + (UNVOICED_HALF as f64) < self.n_out as f64 {
            self.next_syn = self.n_out as f64;
        }
        loop {
            let g = self.plan_grain();
            // the first voiced grain of a word starts as soon as it is
            // ready, not at the unvoiced grains' next slot (up to one
            // unvoiced hop, 5 ms, later)
            if g.voiced && self.out_period == 0.0 {
                self.next_syn = self.next_syn.min(self.n_out as f64 + g.h_o as f64);
            }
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
        // never grow on the audio thread (the old marks are pruned well
        // before this: RING/4 samples hold < 90 periods at 500 Hz)
        if self.marks.len() == self.marks.capacity() {
            self.marks.pop_front();
        }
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

    /// Time compression of voiced grains: α when the formant shift is done
    /// by resampling, 1 when the envelope warp does all of it.
    fn voiced_ratio(&self) -> f32 {
        if self.spectral { 1.0 } else { self.alpha }
    }

    fn voiced_dims(&self, period: f32, beta: f32) -> (f32, f32, f32) {
        let alpha = self.voiced_ratio();
        let hop = period / beta;
        let mut h_a = period * self.grain_periods;
        let mut h_o = h_a / alpha;
        if h_o < hop {
            // lowering: no wider than DOWN_MAX_HALF periods (see plan_grain)
            h_o = if beta < 1.0 {
                hop.min(period * DOWN_MAX_HALF).max(h_o)
            } else {
                hop
            };
            h_a = h_o * alpha;
        }
        (h_a, h_o, hop)
    }

    /// Voiced grains of this half-width go through the envelope warp.
    fn warps(&self, h_a: f32) -> bool {
        let shift = (self.low_boost - 1.0).abs() > 1e-3
            || (self.spectral && (self.alpha - 1.0).abs() > 1e-3);
        shift && h_a < (WN / 2 - TAPS) as f32
    }

    fn plan_grain(&self) -> Grain {
        // newest input a grain may reach: the warp reads whole samples,
        // the band-limited interpolation TAPS/2 beyond its position
        let newest = self.n_in - 1;
        let avail = newest - (TAPS / 2) as i64;
        // newest analysis mark whose grain is complete
        for (ni, m) in self.marks.iter().enumerate().rev() {
            let f0 = self.sr / m.period;
            let beta = self.intonation.ratio(f0);
            let (h_a, h_o, raw_hop) = self.voiced_dims(m.period, beta);
            // positions in f64: f32 loses whole samples after 2^24 (5.8 min)
            let reach = |h_a: f32| if self.warps(h_a) { newest } else { avail } as f64;
            if m.pos as f64 + h_a as f64 > reach(h_a) {
                continue;
            }
            // stale marks (voicing stopped) are not reused
            if (m.pos as f64) < avail as f64 - (h_a + 2.5 * m.period) as f64 {
                break;
            }
            let (centre, centre2, mix) = self.pick_marks(ni, h_a, h_o);
            // Voicing has ended: play the cycles still waiting once, but
            // never one again. Repeating the last cycle turned breathy word
            // ends into a steady buzz at the old level (robotic and
            // "compressed"); the unvoiced grains follow the breath instead.
            if !self.voiced && centre <= self.last_voiced_centre {
                break;
            }
            let period = m.period;
            // Output period: the analysis periods carry the input's
            // cycle-to-cycle jitter (and mark-placement noise); a short
            // causal smoothing of the output period keeps the intonation
            // but not the jitter. No added latency: only the spacing of
            // the output marks changes, the content still follows the
            // input at a constant delay.
            let mut hop = raw_hop;
            if self.out_period > 0.0 {
                hop = self.out_period + (1.0 - PERIOD_SMOOTH) * (hop - self.out_period);
            }
            // keep constant overlap with the smoothed hop; lowering, a grain
            // wider than about one input period would carry the neighbouring
            // cycles too, and past an octave their (input) pitch wins: there
            // the grains stay one period wide and the gaps between them grow
            // (a low voice's quiet closed phase)
            let (h_a, h_o) = if h_o < hop {
                let h = if beta < 1.0 {
                    hop.min(period * DOWN_MAX_HALF)
                } else {
                    hop
                };
                (h * self.voiced_ratio(), h)
            } else {
                (h_a, h_o)
            };
            // the smoothed hop can widen the grain (pitch rising fast):
            // it must still be complete, else take an older mark
            if centre.max(centre2) + h_a as f64 > reach(h_a) {
                continue;
            }
            return Grain {
                centre,
                centre2,
                mix,
                h_a,
                h_o,
                // lowering, grains narrower than the hop leave room between
                // them: the level follows the part of the hop they cover
                gain: (self.voiced_ratio() / beta).sqrt()
                    * if beta < 1.0 {
                        (h_o / hop).min(1.0).sqrt()
                    } else {
                        1.0
                    },
                hop,
                voiced: true,
                f0_in: f0,
                f0_out: f0 * beta,
                period,
            };
        }
        let h_o = UNVOICED_HALF;
        let h_a = h_o * self.alpha;
        let newest = avail as f64 - h_a as f64;
        let centre = match self.last_unvoiced_centre {
            Some(c) => newest.min(c + 1.25 * h_o as f64),
            None => newest,
        };
        Grain {
            centre,
            centre2: centre,
            mix: 0.0,
            h_a,
            h_o,
            // Hann at 50 % overlap loses ~1.25 dB of noise power
            gain: 1.1,
            hop: h_o,
            voiced: false,
            f0_in: 0.0,
            f0_out: 0.0,
            period: 0.0,
        }
    }

    /// Analysis centre(s) for the next voiced output grain. Default: the
    /// newest complete mark (lowest latency). With `grain_mix` > 0 the
    /// output follows the input at a constant delay of h_o + h_a +
    /// grain_mix·T and crossfades the two marks around that point, so
    /// consecutive output cycles change smoothly instead of in a
    /// repeat/skip pattern.
    fn pick_marks(&self, ni: usize, h_a: f32, h_o: f32) -> (f64, f64, f32) {
        let newest = self.marks[ni];
        let c = newest.pos as f64;
        if self.grain_mix <= 0.0 {
            return (c, c, 0.0);
        }
        let target = self.next_syn - (h_o + h_a + self.grain_mix * newest.period) as f64;
        if target >= c {
            return (c, c, 0.0);
        }
        let mut k = ni;
        while k > 0 {
            let (a, b) = (self.marks[k - 1], self.marks[k]);
            if (a.pos as f64) <= target {
                // a gap (new voiced run) between them: no crossfade
                if (b.pos - a.pos) as f32 > 1.6 * b.period {
                    return (b.pos as f64, b.pos as f64, 0.0);
                }
                let phi = (target - a.pos as f64) / (b.pos - a.pos) as f64;
                return (a.pos as f64, b.pos as f64, phi as f32);
            }
            if (b.pos - a.pos) as f32 > 1.6 * b.period {
                return (b.pos as f64, b.pos as f64, 0.0);
            }
            k -= 1;
        }
        let m = self.marks[k].pos as f64;
        (m, m, 0.0)
    }

    fn add_grain(&mut self, t_s: f64, g: &Grain) {
        let ratio = (g.h_a / g.h_o) as f64;
        let j0 = ((t_s - g.h_o as f64).ceil() as i64).max(self.n_out);
        let j1 = (t_s + g.h_o as f64).floor() as i64;
        let inv = std::f64::consts::PI / g.h_o as f64;
        // Shimmer: each voiced grain is scaled toward a smoothed level
        // (one-pole over grains), so cycle-to-cycle amplitude wobble is
        // not passed on; jumps beyond ±3.5 dB are real level changes
        // (onsets, stress) and reset the smoothed level instead.
        let mut gain = g.gain;
        if g.voiced {
            let a = self.grain_rms(g.centre, g.h_a);
            let e = a + g.mix * (self.grain_rms(g.centre2, g.h_a) - a);
            let jump = e > 1.5 * self.level || e < 0.67 * self.level;
            if self.level > 0.0 && !jump {
                self.level += LEVEL_SMOOTH * (e - self.level);
            } else {
                self.level = e;
            }
            if e > 1e-9 {
                gain *= (self.level / e).clamp(0.5, 2.0);
            }
        }
        let warped = g.voiced && self.warps(g.h_a);
        #[cfg(test)]
        {
            // the warp reads whole input samples, `interp` TAPS/2 beyond x
            let reach = if warped {
                g.centre.max(g.centre2) + g.h_a.floor() as f64
            } else {
                g.centre.max(g.centre2) + g.h_a as f64 + (TAPS / 2) as f64
            };
            self.max_reach = self.max_reach.max(reach - (self.n_in - 1) as f64);
            if g.voiced && !self.voiced && g.centre <= self.last_voiced_centre {
                self.frozen += 1;
            }
        }
        if warped {
            self.warp
                .build(self.sr, self.alpha, self.low_boost, !self.spectral);
            self.warp.grain(
                &self.inp,
                (g.centre as i64, g.centre2 as i64, g.mix),
                g.h_a,
                g.period,
                self.out_period > 0.0,
            );
            let mid = (WN / 2) as f64;
            for j in j0..=j1 {
                let d = j as f64 - t_s;
                let s = interp_buf(&self.kernel, &self.warp.re, mid + d * ratio);
                // the envelope filter spreads the grain a little beyond
                // its window: fade the outer 20 % instead of cutting
                let u = (d * inv).abs() / std::f64::consts::PI;
                let t = if u < 0.8 {
                    1.0
                } else {
                    0.5 + 0.5 * ((u - 0.8) * 5.0 * std::f64::consts::PI).cos()
                };
                self.out[idx(j)] += gain * t as f32 * s;
            }
        } else {
            let dc = if g.voiced {
                let a = self.grain_dc(g.centre, g.h_a);
                a + g.mix * (self.grain_dc(g.centre2, g.h_a) - a)
            } else {
                0.0
            };
            for j in j0..=j1 {
                let d = j as f64 - t_s;
                let w = 0.5 + 0.5 * (d * inv).cos();
                let x = g.centre + d * ratio;
                let mut s = self.interp(x);
                if g.mix > 0.0 {
                    let s2 = self.interp(g.centre2 + d * ratio);
                    s += g.mix * (s2 - s);
                }
                self.out[idx(j)] += gain * w as f32 * (s - dc);
            }
        }
        let lat = (t_s - g.centre) as f32;
        self.latency_samples += 0.05 * (lat - self.latency_samples);
        if g.voiced {
            self.last_f0_in = g.f0_in;
            self.last_f0_out = g.f0_out;
            self.last_unvoiced_centre = None;
            self.last_voiced_centre = g.centre;
            self.out_period = g.hop;
        } else {
            self.last_unvoiced_centre = Some(g.centre);
            self.out_period = 0.0;
            self.level = 0.0;
        }
    }

    /// Hann-weighted mean of the analysis grain. A voiced grain shorter
    /// than two periods, always cut at the same glottal phase, has a
    /// consistent offset: repeated at the output rate it adds DC and a
    /// low-frequency pulse train (heard as a thump/sub-harmonic), so it is
    /// removed from every voiced grain.
    fn grain_dc(&self, centre: f64, h_a: f32) -> f32 {
        let c = centre.round() as i64;
        let hn = h_a.floor() as i64;
        let inv = std::f32::consts::PI / h_a;
        let (mut sw, mut swx) = (0.0f32, 0.0f32);
        for i in -hn..=hn {
            let w = 0.5 + 0.5 * (i as f32 * inv).cos();
            sw += w;
            swx += w * self.inp[idx(c + i)];
        }
        swx / sw.max(1e-9)
    }

    /// Hann-weighted RMS of the analysis grain.
    fn grain_rms(&self, centre: f64, h_a: f32) -> f32 {
        let c = centre.round() as i64;
        let hn = h_a.floor() as i64;
        let inv = std::f32::consts::PI / h_a;
        let (mut sw, mut sxx) = (0.0f32, 0.0f32);
        for i in -hn..=hn {
            let w = 0.5 + 0.5 * (i as f32 * inv).cos();
            let v = self.inp[idx(c + i)];
            sw += w;
            sxx += w * v * v;
        }
        (sxx / sw.max(1e-9)).sqrt()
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

/// Band-limited interpolation of a linear buffer (zero outside).
#[inline]
fn interp_buf(kernel: &[f32], buf: &[f32], x: f64) -> f32 {
    let i = x.floor();
    let frac = x - i;
    let i = i as i64;
    let phase = ((frac * PHASES as f64) as usize).min(PHASES - 1);
    let k = &kernel[phase * TAPS..(phase + 1) * TAPS];
    let base = i - (TAPS as i64 / 2 - 1);
    let mut acc = 0.0f32;
    for (t, kv) in k.iter().enumerate() {
        let p = base + t as i64;
        if p >= 0 && (p as usize) < buf.len() {
            acc += kv * buf[p as usize];
        }
    }
    acc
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
    use crate::dsp::intonation::{PitchMode, SEED_F0_HIGH};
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
    fn grains_stay_complete_after_hours_of_audio() {
        // positions past 2^24 samples (5.8 min) lose whole samples in f32
        let off = 1i64 << 31;
        for spectral in [false, true] {
            for (a, b) in [(120.0, 240.0), (110.0, 160.0), (160.0, 90.0)] {
                let mut x = synth::vowel(SR, a, &synth::MALE_A, 0.5, 0.0);
                x.extend(synth::vowel(SR, b, &synth::MALE_A, 0.5, 0.0));
                let mut s = shifter(7.0, 1.15);
                s.spectral = spectral;
                s.low_boost = 1.15;
                s.grain_periods = 0.6;
                s.n_in = off;
                s.n_out = off;
                s.next_syn = off as f64;
                run(&mut s, &x, 128);
                assert!(
                    s.max_reach <= 0.0,
                    "{a}->{b} Hz, spectral {spectral}: read {} samples ahead",
                    s.max_reach
                );
            }
        }
    }

    #[test]
    fn grains_never_read_past_the_newest_input_on_pitch_steps() {
        // abrupt pitch rises: the smoothed hop widens the grain after its
        // completeness check (reviewer repro: 120→240 Hz, 110→160 Hz)
        for (a, b) in [
            (120.0, 240.0),
            (110.0, 160.0),
            (100.0, 200.0),
            (160.0, 90.0),
        ] {
            for (block, boost) in [(64, 1.15), (128, 1.15), (256, 1.15), (128, 1.0)] {
                let mut x = synth::vowel(SR, a, &synth::MALE_A, 0.5, 0.0);
                x.extend(synth::vowel(SR, b, &synth::MALE_A, 0.5, 0.0));
                let mut s = shifter(7.0, 1.15);
                s.low_boost = boost;
                run(&mut s, &x, block);
                assert!(
                    s.max_reach <= 0.0,
                    "{a}->{b} Hz, block {block}, boost {boost}: read {} samples ahead",
                    s.max_reach
                );
            }
        }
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

    /// Masculine: a 210 Hz voice with female formants goes down to the
    /// 115 Hz target and its formants go down (spectral warp, as presets use).
    #[test]
    fn output_goes_down_for_a_masculine_ratio() {
        const FEMALE_AE: [f32; 3] = [860.0, 2050.0, 2850.0];
        let x = synth::vowel(SR, 210.0, &FEMALE_AE, 1.2, 0.0);
        let mut s = Shifter::new(SR);
        s.intonation.mode = PitchMode::Target;
        s.intonation.target_hz = 115.0;
        s.intonation.set_seed(SEED_F0_HIGH);
        s.alpha = 0.87;
        s.low_boost = 0.92;
        s.spectral = true;
        s.grain_periods = 0.6;
        let y = run(&mut s, &x, 128);
        let got = analysis::f0_stats(SR, &y[28800..]).median;
        assert!((got / 115.0 - 1.0).abs() < 0.02, "F0 {got}");
        let a = analysis::formants(SR, &x[28800..]).unwrap();
        let b = analysis::formants(SR, &y[28800..]).unwrap();
        assert!(b.f2 / a.f2 < 0.92, "F2 {a:?} {b:?}");
        assert!(b.f1 / a.f1 < 0.92, "F1 {a:?} {b:?}");
    }

    /// Lowering by more than an octave (a 220 Hz voice to 100 Hz): the
    /// grains stay about one input period wide, so the input's own pitch
    /// doesn't leak through (it did, and won, at ratios <= 0.5).
    #[test]
    fn lowering_past_an_octave_follows_the_target() {
        const FEMALE_AE: [f32; 3] = [860.0, 2050.0, 2850.0];
        for (f0, t) in [
            (220.0, 100.0),
            (250.0, 115.0),
            (210.0, 106.0),
            (200.0, 130.0),
        ] {
            let x = synth::vowel(SR, f0, &FEMALE_AE, 1.2, 0.0);
            let mut s = Shifter::new(SR);
            s.intonation.mode = PitchMode::Target;
            s.intonation.target_hz = t;
            s.intonation.set_seed(SEED_F0_HIGH);
            s.alpha = 0.87;
            s.spectral = true;
            s.grain_periods = 0.6;
            let y = run(&mut s, &x, 128);
            let got = analysis::f0_stats(SR, &y[28800..]).median;
            assert!((got / t - 1.0).abs() < 0.02, "{f0} -> {t}: {got}");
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
    fn spectral_warp_moves_formants_by_alpha_and_keeps_level() {
        let x = synth::vowel(SR, 110.0, &synth::MALE_AE, 1.2, 0.0);
        for st in [0.0, 7.0] {
            let mut s = shifter(st, 1.15);
            s.spectral = true;
            s.grain_periods = 0.6;
            let y = run(&mut s, &x, 128);
            let reference =
                synth::vowel(SR, 110.0 * 2f32.powf(st / 12.0), &synth::MALE_AE, 1.2, 0.0);
            let a = analysis::formants(SR, &reference).unwrap();
            let b = analysis::formants(SR, &y).unwrap();
            assert!((b.f1 / a.f1 - 1.15).abs() < 0.06, "{st}: F1 {a:?} {b:?}");
            assert!((b.f2 / a.f2 - 1.15).abs() < 0.05, "{st}: F2 {a:?} {b:?}");
            assert!(analysis::click_count(SR, &y, 14000.0) == 0);
            let dl = analysis::active_level_db(SR, &y) - analysis::active_level_db(SR, &x);
            assert!(dl.abs() < 2.0, "{st}: level change {dl} dB");
        }
    }

    #[test]
    fn low_formants_move_more_than_high_ones() {
        // α 1.05 everywhere, ×1.25 more below 600 Hz fading out by 3 kHz:
        // /æ/ F1 660 Hz → ×1.295, F2 1720 Hz → ×1.134
        let x = synth::vowel(SR, 110.0, &synth::MALE_AE, 1.2, 0.0);
        let mut s = shifter(0.0, 1.05);
        s.low_boost = 1.25;
        let y = run(&mut s, &x, 128);
        let a = analysis::formants(SR, &x).unwrap();
        let b = analysis::formants(SR, &y).unwrap();
        let (r1, r2) = (b.f1 / a.f1, b.f2 / a.f2);
        assert!((r1 - 1.295).abs() < 0.06, "F1 {a:?} {b:?}");
        assert!((r2 - 1.134).abs() < 0.04, "F2 {a:?} {b:?}");
        assert!(analysis::click_count(SR, &y, 14000.0) == 0);
        let dl = analysis::active_level_db(SR, &y) - analysis::active_level_db(SR, &x);
        assert!(dl.abs() < 2.0, "level change {dl} dB");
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
            assert!(
                analysis::dc(&y).abs() < 1e-3,
                "{st}/{a}: dc {}",
                analysis::dc(&y)
            );
            let dl = analysis::active_level_db(SR, &y) - analysis::active_level_db(SR, &x);
            assert!(dl.abs() < 2.0, "{st}/{a}: level change {dl} dB");
        }
    }

    #[test]
    fn cycle_to_cycle_jitter_is_not_amplified() {
        // pulse train at 110 Hz with ±2 % random cycle lengths through two
        // formant resonators
        let mut nz = crate::dsp::noise::Noise::new(11);
        let mut res = [
            crate::dsp::filters::Biquad::resonator(SR, 700.0, 90.0),
            crate::dsp::filters::Biquad::resonator(SR, 1200.0, 110.0),
        ];
        let mut x = vec![0.0f32; (1.5 * SR) as usize];
        let mut t = 0.0f32;
        while (t as usize) < x.len() {
            x[t as usize] = 1.0;
            t += SR / 110.0 * (1.0 + 0.02 * nz.sample());
        }
        for v in x.iter_mut() {
            *v = res.iter_mut().fold(*v, |a, f| f.process(a));
        }
        let peak = analysis::peak(&x);
        x.iter_mut().for_each(|v| *v *= 0.5 / peak);
        let y = run(&mut shifter(7.0, 1.15), &x, 128);
        let (ji, _) = crate::eval::jitter_shimmer_pct(&x[9600..]);
        let (jo, _) = crate::eval::jitter_shimmer_pct(&y[9600..]);
        assert!(jo < 0.4 * ji, "jitter in {ji} % out {jo} %");
    }

    #[test]
    fn cycle_to_cycle_shimmer_is_reduced() {
        // 110 Hz pulses with ±15 % random amplitudes through two resonators
        let mut nz = crate::dsp::noise::Noise::new(5);
        let mut res = [
            crate::dsp::filters::Biquad::resonator(SR, 700.0, 90.0),
            crate::dsp::filters::Biquad::resonator(SR, 1200.0, 110.0),
        ];
        let mut x = vec![0.0f32; (1.5 * SR) as usize];
        let t = SR / 110.0;
        for k in 0..(x.len() as f32 / t) as usize {
            x[(k as f32 * t) as usize] = 1.0 + 0.15 * nz.sample();
        }
        for v in x.iter_mut() {
            *v = res.iter_mut().fold(*v, |a, f| f.process(a));
        }
        let peak = analysis::peak(&x);
        x.iter_mut().for_each(|v| *v *= 0.5 / peak);
        let y = run(&mut shifter(7.0, 1.15), &x, 128);
        let (_, si) = crate::eval::jitter_shimmer_pct(&x[9600..]);
        let (_, so) = crate::eval::jitter_shimmer_pct(&y[9600..]);
        assert!(so < 0.7 * si, "shimmer in {si} % out {so} %");
    }

    #[test]
    fn fast_onset_finds_voicing_earlier() {
        // ms from the start of a vowel (20 ms fade-in) to the first mark
        let onset = |f0: f32, fast: bool| -> f32 {
            let mut x = vec![0.0; 4800];
            x.extend(synth::vowel(SR, f0, &synth::MALE_A, 0.5, 0.0));
            let mut s = shifter(7.0, 1.15);
            s.tracker.fast_onset = fast;
            let mut out = vec![0.0; 128];
            for (k, c) in x.chunks(128).enumerate() {
                s.process(c, &mut out);
                if s.voiced {
                    return ((k + 1) * 128 - 4800) as f32 / SR * 1000.0;
                }
            }
            f32::INFINITY
        };
        for f0 in [95.0, 120.0, 140.0] {
            let (fast, slow) = (onset(f0, true), onset(f0, false));
            assert!(fast <= slow && fast < 34.0, "{f0} Hz: {fast} vs {slow} ms");
        }
        // low voices gain most (the plain YIN window is sized for 70 Hz)
        assert!(onset(95.0, true) <= onset(95.0, false) - 4.0);
    }

    #[test]
    fn no_frozen_grains_after_voicing_ends() {
        // a vowel that stops into breath: once marking has stopped, no
        // analysis cycle may be played again (a repeated cycle is a
        // steady buzz at the old level: robotic, "compressed" word ends)
        let mut x = synth::vowel(SR, 110.0, &synth::MALE_A, 0.5, 0.0);
        let level = analysis::rms(&x);
        x.extend(synth::white(SR, 0.3, 3).iter().map(|v| v * level * 0.3));
        for block in [64, 128, 1024] {
            let mut s = shifter(7.0, 1.15);
            run(&mut s, &x, block);
            assert_eq!(s.frozen, 0, "block {block}");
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
