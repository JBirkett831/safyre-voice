//! 48 kHz <-> 16 kHz resamplers (3:1) for the neural path.
//!
//! One shared linear-phase Kaiser-windowed-sinc FIR (odd length, symmetric),
//! evaluated polyphase. Fixed-size state, no allocation after `new`.

/// FIR length (odd, symmetric => linear phase).
const TAPS: usize = 65;
/// Group delay of one filter pass, in 48 kHz samples.
const HALF: usize = (TAPS - 1) / 2;
/// Combined group delay of `Down3` + `Up3` in 48 kHz samples.
pub const RESAMPLE_DELAY_48: usize = 2 * HALF;
/// Polyphase history length at 16 kHz for `Up3`.
const PHASE_LEN: usize = TAPS.div_ceil(3);

const CUTOFF_HZ: f64 = 8_500.0;
const KAISER_BETA: f64 = 6.0;

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..50 {
        let h = x / (2.0 * k as f64);
        term *= h * h;
        sum += term;
    }
    sum
}

/// Kaiser-windowed sinc low-pass at 48 kHz, unity DC gain.
fn design() -> [f32; TAPS] {
    let fc = CUTOFF_HZ / 48_000.0;
    let mut h = [0.0f64; TAPS];
    let denom = bessel_i0(KAISER_BETA);
    for (i, v) in h.iter_mut().enumerate() {
        let t = i as f64 - HALF as f64;
        let sinc = if t == 0.0 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * t).sin() / (std::f64::consts::PI * t)
        };
        let r = t / HALF as f64;
        *v = sinc * bessel_i0(KAISER_BETA * (1.0 - r * r).max(0.0).sqrt()) / denom;
    }
    let sum: f64 = h.iter().sum();
    let mut out = [0.0f32; TAPS];
    for (o, v) in out.iter_mut().zip(h) {
        *o = (v / sum) as f32;
    }
    out
}

/// 48 kHz -> 16 kHz decimator.
pub struct Down3 {
    h: [f32; TAPS],
    /// Circular history, newest sample at `pos - 1`.
    buf: [f32; TAPS],
    pos: usize,
    phase: u8,
}

impl Default for Down3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Down3 {
    pub fn new() -> Self {
        Down3 {
            h: design(),
            buf: [0.0; TAPS],
            pos: 0,
            phase: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf = [0.0; TAPS];
        self.pos = 0;
        self.phase = 0;
    }

    /// Feed one 48 kHz sample; every third call yields a 16 kHz sample.
    pub fn push(&mut self, x: f32) -> Option<f32> {
        self.buf[self.pos] = x;
        self.pos = (self.pos + 1) % TAPS;
        let emit = self.phase == 0;
        self.phase = (self.phase + 1) % 3;
        if !emit {
            return None;
        }
        // y = sum h[k] * x[n-k]; x[n-k] sits at pos-1-k.
        let mut acc = 0.0;
        let mut idx = self.pos;
        for &c in &self.h {
            idx = if idx == 0 { TAPS - 1 } else { idx - 1 };
            acc += c * self.buf[idx];
        }
        Some(acc)
    }
}

/// 16 kHz -> 48 kHz interpolator (gain 3 for zero-stuffing).
pub struct Up3 {
    /// Polyphase branches: `h[j][m] = 3 * h[3m + j]`.
    ph: [[f32; PHASE_LEN]; 3],
    buf: [f32; PHASE_LEN],
    pos: usize,
}

impl Default for Up3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Up3 {
    pub fn new() -> Self {
        let h = design();
        let mut ph = [[0.0; PHASE_LEN]; 3];
        for (k, &c) in h.iter().enumerate() {
            ph[k % 3][k / 3] = 3.0 * c;
        }
        Up3 {
            ph,
            buf: [0.0; PHASE_LEN],
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf = [0.0; PHASE_LEN];
        self.pos = 0;
    }

    /// Feed one 16 kHz sample; returns three 48 kHz samples.
    pub fn push(&mut self, x: f32) -> [f32; 3] {
        self.buf[self.pos] = x;
        self.pos = (self.pos + 1) % PHASE_LEN;
        let mut out = [0.0; 3];
        for (o, branch) in out.iter_mut().zip(&self.ph) {
            let mut acc = 0.0;
            let mut idx = self.pos;
            for &c in branch {
                idx = if idx == 0 { PHASE_LEN - 1 } else { idx - 1 };
                acc += c * self.buf[idx];
            }
            *o = acc;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                (2.0 * std::f64::consts::PI * f as f64 * i as f64 / 48_000.0 + 0.3).cos() as f32
            })
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    fn roundtrip(x: &[f32]) -> Vec<f32> {
        let (mut d, mut u) = (Down3::new(), Up3::new());
        let mut out = Vec::new();
        for &s in x {
            if let Some(y) = d.push(s) {
                out.extend_from_slice(&u.push(y));
            }
        }
        out
    }

    #[test]
    fn passband_flat() {
        let mut f = 100.0;
        while f <= 7000.0 {
            let x = sine(f, 24_000);
            let y = roundtrip(&x);
            let g = 20.0 * (rms(&y[6000..20_000]) / rms(&x[6000..20_000])).log10();
            assert!(g.abs() <= 0.5, "{f} Hz: {g} dB");
            f += 100.0;
        }
    }

    /// Magnitude response (dB) of the designed FIR at `f` Hz (48 kHz rate).
    fn response_db(h: &[f32], f: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * f / 48_000.0;
        let (mut re, mut im) = (0.0, 0.0);
        for (k, &c) in h.iter().enumerate() {
            re += c as f64 * (w * k as f64).cos();
            im -= c as f64 * (w * k as f64).sin();
        }
        20.0 * re.hypot(im).log10()
    }

    #[test]
    fn stopband_response() {
        let h = design();
        let mut worst = f64::NEG_INFINITY;
        let mut f = 10_000.0;
        while f <= 24_000.0 {
            worst = worst.max(response_db(&h, f));
            f += 5.0;
        }
        assert!(worst <= -60.5, "worst stopband {worst} dB");
        let mut f = 100.0;
        while f <= 7_000.0 {
            assert!(response_db(&h, f).abs() <= 0.1, "passband at {f}");
            f += 10.0;
        }
    }

    #[test]
    fn stopband() {
        // Signal-based check, off-grid frequencies and cosine phase.
        let mut f = 10_037.0;
        while f <= 20_000.0 {
            let x = sine(f, 24_000);
            let mut d = Down3::new();
            let y: Vec<f32> = x.iter().filter_map(|&s| d.push(s)).collect();
            let g = 20.0 * (rms(&y[2000..7000]) / rms(&x[6000..21_000])).log10();
            assert!(g <= -60.0, "{f} Hz: {g} dB");
            f += 211.0;
        }
        // Exactly 16 kHz aliases to DC.
        let x = sine(16_000.0, 24_000);
        let mut d = Down3::new();
        let y: Vec<f32> = x.iter().filter_map(|&s| d.push(s)).collect();
        assert!(y[2000..7000].iter().all(|v| v.abs() < 1e-3 * 1.5));
    }

    #[test]
    fn reset_matches_fresh() {
        let x = sine(1234.0, 3000);
        let want = roundtrip(&x);
        let (mut d, mut u) = (Down3::new(), Up3::new());
        for &s in &x[..777] {
            if let Some(y) = d.push(s) {
                u.push(y);
            }
        }
        d.reset();
        u.reset();
        let mut got = Vec::new();
        for &s in &x {
            if let Some(y) = d.push(s) {
                got.extend_from_slice(&u.push(y));
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn delay_constant() {
        let mut x = vec![0.0f32; 600];
        x[0] = 1.0;
        let y = roundtrip(&x);
        let peak = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(peak, RESAMPLE_DELAY_48);
        const { assert!(RESAMPLE_DELAY_48 <= 96, "over 2 ms combined") };
    }

    #[test]
    fn odd_block_sizes() {
        let x: Vec<f32> = (0..5000)
            .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let want = roundtrip(&x);
        for blk in [1usize, 64, 100, 1024] {
            let (mut d, mut u) = (Down3::new(), Up3::new());
            let mut got = Vec::new();
            for c in x.chunks(blk) {
                for &s in c {
                    if let Some(y) = d.push(s) {
                        got.extend_from_slice(&u.push(y));
                    }
                }
            }
            assert_eq!(got, want, "block {blk}");
        }
    }
}
