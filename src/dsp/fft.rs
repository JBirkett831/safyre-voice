//! Small radix-2 complex FFT with precomputed tables (allocation free after
//! construction, so it can run on the audio thread).

pub struct Fft {
    n: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u32>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4);
        let bits = n.trailing_zeros();
        let (cos, sin) = (0..n / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let rev = (0..n as u32)
            .map(|i| i.reverse_bits() >> (32 - bits))
            .collect();
        Fft { n, cos, sin, rev }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    /// In-place forward transform (inverse when `inverse`, unscaled).
    pub fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);
        for (i, &j) in self.rev.iter().enumerate() {
            let j = j as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sgn = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let c = self.cos[k * step];
                    let s = sgn * self.sin[k * step];
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * c - im[b] * s;
                    let ti = re[b] * s + im[b] * c;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_sine_bin() {
        let n = 256;
        let f = Fft::new(n);
        let x: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 5.0 * i as f32 / n as f32).sin() + 0.25)
            .collect();
        let mut re = x.clone();
        let mut im = vec![0.0; n];
        f.run(&mut re, &mut im, false);
        assert!((re[0] - 0.25 * n as f32).abs() < 1e-3);
        assert!((im[5] + n as f32 / 2.0).abs() < 1e-3, "{}", im[5]);
        assert!(re[7].abs() < 1e-3 && im[7].abs() < 1e-3);
        f.run(&mut re, &mut im, true);
        for (a, b) in re.iter().zip(&x) {
            assert!((a / n as f32 - b).abs() < 1e-5);
        }
    }
}
