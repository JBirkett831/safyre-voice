//! Small IIR building blocks (RBJ cookbook biquads, one-pole smoothers).

use std::f32::consts::PI;

/// Transposed direct form II biquad.
#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
        Self::identity()
    }
}

impl Biquad {
    pub fn identity() -> Self {
        Biquad {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn from_raw(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Biquad {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn w0(sr: f32, f: f32) -> (f64, f64) {
        let w = 2.0 * std::f64::consts::PI * (f as f64) / (sr as f64);
        (w.cos(), w.sin())
    }

    pub fn lowpass(sr: f32, f: f32, q: f32) -> Self {
        let (c, s) = Self::w0(sr, f);
        let al = s / (2.0 * q as f64);
        Self::from_raw(
            (1.0 - c) / 2.0,
            1.0 - c,
            (1.0 - c) / 2.0,
            1.0 + al,
            -2.0 * c,
            1.0 - al,
        )
    }

    pub fn highpass(sr: f32, f: f32, q: f32) -> Self {
        let (c, s) = Self::w0(sr, f);
        let al = s / (2.0 * q as f64);
        Self::from_raw(
            (1.0 + c) / 2.0,
            -(1.0 + c),
            (1.0 + c) / 2.0,
            1.0 + al,
            -2.0 * c,
            1.0 - al,
        )
    }

    /// Constant 0 dB peak gain band-pass.
    pub fn bandpass(sr: f32, f: f32, q: f32) -> Self {
        let (c, s) = Self::w0(sr, f);
        let al = s / (2.0 * q as f64);
        Self::from_raw(al, 0.0, -al, 1.0 + al, -2.0 * c, 1.0 - al)
    }

    pub fn low_shelf(sr: f32, f: f32, gain_db: f32) -> Self {
        let a = 10f64.powf(gain_db as f64 / 40.0);
        let (c, s) = Self::w0(sr, f);
        let al = s / 2.0 * std::f64::consts::SQRT_2; // shelf slope 1
        let sa = 2.0 * a.sqrt() * al;
        Self::from_raw(
            a * ((a + 1.0) - (a - 1.0) * c + sa),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - sa),
            (a + 1.0) + (a - 1.0) * c + sa,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - sa,
        )
    }

    pub fn high_shelf(sr: f32, f: f32, gain_db: f32) -> Self {
        let a = 10f64.powf(gain_db as f64 / 40.0);
        let (c, s) = Self::w0(sr, f);
        let al = s / 2.0 * std::f64::consts::SQRT_2;
        let sa = 2.0 * a.sqrt() * al;
        Self::from_raw(
            a * ((a + 1.0) + (a - 1.0) * c + sa),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - sa),
            (a + 1.0) - (a - 1.0) * c + sa,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - sa,
        )
    }

    /// Two-pole resonator with unity gain at DC (for formant synthesis).
    pub fn resonator(sr: f32, f: f32, bw: f32) -> Self {
        let r = (-PI as f64 * bw as f64 / sr as f64).exp();
        let (c, _) = Self::w0(sr, f);
        let a1 = -2.0 * r * c;
        let a2 = r * r;
        Self::from_raw(1.0 + a1 + a2, 0.0, 0.0, 1.0, a1, a2)
    }

    /// Replace the coefficients, keep the state (for smooth parameter changes).
    pub fn set_coeffs(&mut self, other: &Biquad) {
        self.b0 = other.b0;
        self.b1 = other.b1;
        self.b2 = other.b2;
        self.a1 = other.a1;
        self.a2 = other.a2;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Move the coefficients a fraction `k` towards `t` (per-sample
    /// smoothing of parameter changes, keeps the state).
    #[inline]
    pub fn glide_to(&mut self, t: &Biquad, k: f32) {
        self.b0 += k * (t.b0 - self.b0);
        self.b1 += k * (t.b1 - self.b1);
        self.b2 += k * (t.b2 - self.b2);
        self.a1 += k * (t.a1 - self.a1);
        self.a2 += k * (t.a2 - self.a2);
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Magnitude response at frequency `f`.
    pub fn magnitude(&self, sr: f32, f: f32) -> f32 {
        let w = 2.0 * std::f64::consts::PI * f as f64 / sr as f64;
        let (c1, s1) = (w.cos(), -w.sin());
        let (c2, s2) = ((2.0 * w).cos(), -(2.0 * w).sin());
        let nr = self.b0 as f64 + self.b1 as f64 * c1 + self.b2 as f64 * c2;
        let ni = self.b1 as f64 * s1 + self.b2 as f64 * s2;
        let dr = 1.0 + self.a1 as f64 * c1 + self.a2 as f64 * c2;
        let di = self.a1 as f64 * s1 + self.a2 as f64 * s2;
        ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt() as f32
    }
}

/// One-pole smoother coefficient for a time constant in seconds.
pub fn coef(sr: f32, seconds: f32) -> f32 {
    if seconds <= 0.0 {
        return 0.0;
    }
    (-1.0 / (sr * seconds)).exp()
}

/// Envelope follower with separate attack and release (on |x|).
#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    att: f32,
    rel: f32,
    pub value: f32,
}

impl Envelope {
    pub fn new(sr: f32, attack_s: f32, release_s: f32) -> Self {
        Envelope {
            att: coef(sr, attack_s),
            rel: coef(sr, release_s),
            value: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let a = x.abs();
        let c = if a > self.value { self.att } else { self.rel };
        self.value = a + c * (self.value - a);
        self.value
    }
}

/// DC blocker: y = x - x1 + r*y1.
#[derive(Clone, Copy, Debug)]
pub struct DcBlock {
    r: f32,
    x1: f32,
    y1: f32,
}

impl DcBlock {
    pub fn new(sr: f32, cutoff: f32) -> Self {
        DcBlock {
            r: (-2.0 * PI * cutoff / sr).exp(),
            x1: 0.0,
            y1: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

pub fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

pub fn lin_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-12).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f32 = 48000.0;

    #[test]
    fn lowpass_and_highpass_shapes() {
        let lp = Biquad::lowpass(SR, 1000.0, 0.707);
        assert!((lp.magnitude(SR, 100.0) - 1.0).abs() < 0.01);
        assert!((lp.magnitude(SR, 1000.0) - 0.707).abs() < 0.01);
        assert!(lp.magnitude(SR, 8000.0) < 0.02);
        let hp = Biquad::highpass(SR, 1000.0, 0.707);
        assert!(hp.magnitude(SR, 100.0) < 0.02);
        assert!((hp.magnitude(SR, 10000.0) - 1.0).abs() < 0.01);
    }

    #[test]
    fn shelves_reach_their_gain() {
        let hs = Biquad::high_shelf(SR, 3000.0, 6.0);
        assert!((lin_to_db(hs.magnitude(SR, 15000.0)) - 6.0).abs() < 0.3);
        assert!(lin_to_db(hs.magnitude(SR, 200.0)).abs() < 0.3);
        let ls = Biquad::low_shelf(SR, 250.0, -4.0);
        assert!((lin_to_db(ls.magnitude(SR, 30.0)) + 4.0).abs() < 0.3);
        assert!(lin_to_db(ls.magnitude(SR, 5000.0)).abs() < 0.3);
    }

    #[test]
    fn resonator_peaks_at_its_frequency() {
        let r = Biquad::resonator(SR, 700.0, 80.0);
        let peak = r.magnitude(SR, 700.0);
        assert!(peak > r.magnitude(SR, 600.0) && peak > r.magnitude(SR, 800.0));
        assert!((r.magnitude(SR, 0.0) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn dc_block_removes_offset() {
        let mut d = DcBlock::new(SR, 20.0);
        let mut y = 0.0;
        for _ in 0..48000 {
            y = d.process(0.5);
        }
        assert!(y.abs() < 1e-3);
    }
}
